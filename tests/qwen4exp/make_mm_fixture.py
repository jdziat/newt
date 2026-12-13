"""Multimodal reference logits for the qwen4exp tiny fixtures (W8): a prompt with an image span, run through the float64 reference with
  - the image tokens' embeddings replaced by given vectors (what the vision tower would return),
  - 3-axis interleaved M-RoPE positions (get_rope_index), the next text continuing at current + max(h, w),
  - the image placeholder id hashed by the n-gram layer (input_ids keep <|image_pad|> there),
  - QSA blocks and n-gram predecessors by SEQUENCE index.
Usage: make_mm_fixture.py FIXTURE_DIR   (a make_fixtures.py output directory, e.g. the q4 and q4s sets of run_qwen4_tests.sh)
Writes FIXTURE_DIR/mm.json: tokens, spans [[start, h, w]], embeds [n, d] (float32 as the C++ test feeds them), logits, and the control logits
(plain positions / EOS instead of the image id / dense attention), each of which must differ from `logits` by far more than the tolerance."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_tiny_checkpoint as mtc  # noqa: E402
import ref_qwen4exp as ref_mod  # noqa: E402

MIN_MARGIN = 1e-3
LAYOUTS = {
    # name: (n_text_before, h, w, n_text_after, extra spans)
    "one":    dict(before=6, spans=[(3, 4)], gaps=[], after=9),            # a 3x4 image between 6 and 9 text tokens
    "two":    dict(before=5, spans=[(2, 3), (3, 2)], gaps=[4], after=7),   # two images, 4 text tokens between them
    # W8d: a video is a run of <|vision_start|><t seconds><|vision_start|> <|video_pad|> * (h*w) <|vision_end|> groups; every group is an M-RoPE
    # span like an image (t = start, h = start + row, w = start + col, then + max(h, w)) whose token id is <|video_pad|>, which the n-gram layer hashes
    "video":  dict(before=5, spans=[(2, 3), (2, 3)], gaps=[4], after=6, kind="video"),
    "mixed":  dict(before=4, spans=[(3, 2), (2, 2)], gaps=[3], after=5, kind="image,video"),   # an image, then a video group
}


def build(layout: dict, rng, vocab: int, img_id: int, eos: int, vid_id: int | None = None):
    toks, spans = [], []
    kinds = layout.get("kind", "image").split(",")
    toks += rng.integers(len(mtc.SPECIALS), vocab, layout["before"]).tolist()
    for k, (h, w) in enumerate(layout["spans"]):
        spans.append((len(toks), h, w))
        kind = kinds[k] if k < len(kinds) else kinds[-1]
        toks += [vid_id if kind == "video" else img_id] * (h * w)
        if k < len(layout["gaps"]):
            toks += rng.integers(len(mtc.SPECIALS), vocab, layout["gaps"][k]).tolist()
    toks += rng.integers(len(mtc.SPECIALS), vocab, layout["after"]).tolist()
    return toks, spans


def main(d: Path):
    ref = ref_mod.Ref(d / "ck")
    img_id = ref.cfg["image_token_id"]
    vid_id = ref.cfg["video_token_id"]
    eos = ref.eos
    out = {"layouts": {}}
    for name, layout in LAYOUTS.items():
        for seed in range(300):
            rng = np.random.default_rng(5000 + seed)
            toks, spans = build(layout, rng, mtc.VOCAB, img_id, eos, vid_id)
            n_img = sum(h * w for _, h, w in spans)
            embeds = (rng.normal(0, 1.0, (n_img, ref.d)) * 0.5).astype(np.float32)
            mm = {"spans": spans, "embeds": embeds.astype(np.float64)}
            r = ref.forward(toks, mm=mm)
            q = [v for k, v in r["margins"] if k == "qsa"]
            e = [v for k, v in r["margins"] if k == "moe"]
            if min(q, default=1.0) > MIN_MARGIN and min(e, default=1.0) > MIN_MARGIN:
                break
        else:
            raise RuntimeError("no robust multimodal prompt")
        lg = r["logits"]
        T = len(toks)
        # controls: each one is a defect this test must be able to see
        ctrl = {}
        ctrl["dense"] = ref.forward(toks, qsa=False, mm=mm)["logits"]
        if img_id in toks:
            ctrl["eos_for_image_id"] = ref.forward([eos if t == img_id else t for t in toks], mm=mm)["logits"]
        else:   # a video-only layout: the same control on the video id
            ctrl["eos_for_video_id"] = ref.forward([eos if t == vid_id else t for t in toks], mm=mm)["logits"]
        if vid_id in toks:
            # the video group hashed as an IMAGE (what the graph did before W8d): every video token reads <|image_pad|>
            ctrl["image_id_for_video"] = ref.forward([img_id if t == vid_id else t for t in toks], mm=mm)["logits"]
        saved = ref.rope_index
        ref.rope_index = lambda T_, sp: np.tile(np.arange(T_), (3, 1))          # plain 1D positions: the image would not be 2D
        ctrl["plain_positions"] = ref.forward(toks, mm=mm)["logits"]
        ref.rope_index = saved
        text_idx = [i for i in range(T) if not any(s <= i < s + h * w for s, h, w in spans)]
        out["layouts"][name] = {
            "seed": seed, "tokens": toks, "spans": [list(s) for s in spans], "span_kinds": [("video" if toks[s[0]] == vid_id else "image") for s in spans], "embeds": embeds.tolist(), "logits": lg.tolist(),
            "text_positions": text_idx, "min_margin_qsa": min(q, default=1.0), "min_margin_moe": min(e, default=1.0),
            "controls": {k: float(np.abs(v - lg).max()) for k, v in ctrl.items()},
        }
        print(name, "T", T, "seed", seed, "controls", out["layouts"][name]["controls"], "margins", min(q, default=1.0), min(e, default=1.0))
    (d / "mm.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
