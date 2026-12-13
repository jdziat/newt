#!/usr/bin/env python3
"""fp32 CPU oracle for the Krea-2 GROUNDED (multimodal) text conditioning path.

The grounded encoder is the text-only one with the reference images added to the
SAME Qwen3-VL-4B forward: the vision tower encodes each reference, its merged
visual tokens are spliced into the chat template, and the same 12 hidden-state
taps (2, 5, ..., 35) feed the DiT's text-fusion refiner. Everything after the
encode is unchanged, so this script is deliberately the image-bearing sibling of
tests/krea2-encoder-parity-ref.py and reuses its fusion implementation verbatim.

Sequence built exactly as the community trainer builds it
(`krea2_edit.py:809-814`, mirrored by the ComfyUI node's KREA2_EDIT_TEMPLATE):

    <|im_start|>system\\n<DEFAULT SYSTEM><|im_end|>\\n<|im_start|>user\\n
    (<|vision_start|><|image_pad|><|vision_end|>) x N  <prompt>
    <|im_end|>\\n<|im_start|>assistant\\n

i.e. N vision blocks back to back in ONE user turn, no separator and no per-image
text, then the prompt. The HF processor expands each `<|image_pad|>` into exactly
n_img_tokens copies (the ComfyUI node instead INSERTS the visual embeddings next
to a surviving `<|image_pad|>`, giving n_img + 1 positions -- that off-by-one is a
ComfyUI-inference-only artifact and is deliberately NOT reproduced here; mtmd
emits n_img too).

The 34-token system-prefix drop is unchanged by the images: the second
`<|im_start|>` sits at index 31 and the drop is 31 + len("user") + len("\\n") = 34,
which is before the first vision block, so every visual token is KEPT in the
conditioning.

Reference images are deterministic 768x768 PNGs written by this script (smoothed
white noise -- structure, not per-pixel noise, so a resampler difference would
show up rather than average out). At the default grounding_px = 768 the longest
side is already 768, so neither the grounding downscale nor the processor's
smart-resize resamples anything: the two sides read identical pixels.

Writes, into <out_dir>:
  grounding_<i>.png                  -- the reference image(s), 768x768 RGB
  meta_<tag>.txt                     -- key-value pairs (kept/rdim/taps/drop/...)
  prompt_<tag>.txt                   -- the prompt, verbatim (no trailing newline)
  tokens_<tag>.txt                   -- "<idx> <id>" for the full expanded stream
  ref_grounded_fused_<tag>.bin       -- float32 [kept, 2560]  <- THE GATED TENSOR
  ref_grounded_taps_<tag>.bin        -- float32 [kept, 12, 2560] (diagnostic)

Note on the text fusion: this dumps the fused text through the BASE txtfusion
weights, with no identity-edit LoRA merged. The adapter is irrelevant to what
this oracle gates (the ENCODER), and both sides must run the same fusion; the
adapter-merged fusion is exercised by the Task 26 in-context oracle instead.

Usage:
  python3 tests/krea2-grounded-parity-ref.py <out_dir> \
      [--te ~/models/qwen3-vl-4b-hf] \
      [--transformer ~/models/krea2-turbo/diffusers/transformer] \
      [--prompt "the same person wearing a red hat"] \
      [--n-images 1] [--grounding-px 768] [--tag g1]
"""

import argparse
import json
import os

import numpy as np
import torch

# The fusion stage is byte-for-byte the text-only oracle's; loading it by path
# (the filename has dashes, so it is not importable) keeps the two gates from
# drifting apart.
import importlib.util as _ilu

_spec = _ilu.spec_from_file_location(
    "krea2_encoder_parity_ref",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "krea2-encoder-parity-ref.py"),
)
_ref = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_ref)

FusionBlock = _ref.FusionBlock
load_txtfusion = _ref.load_txtfusion
write_bin = _ref.write_bin
SELECT_LAYERS = _ref.SELECT_LAYERS
START_IDX = _ref.START_IDX
PROMPT_PREFIX = _ref.PROMPT_PREFIX
PROMPT_SUFFIX = _ref.PROMPT_SUFFIX

VISION_BLOCK = "<|vision_start|><|image_pad|><|vision_end|>"
DEFAULT_PROMPT = "the same person wearing a red hat"
IMAGE_SEED = 2024
GROUNDING_SIDE = 768


def make_reference_png(path, index, side=GROUNDING_SIDE):
    """Deterministic smoothed-noise RGB PNG. Same bytes on every machine."""
    from PIL import Image

    rng = np.random.default_rng(IMAGE_SEED + index)
    a = rng.random((side, side, 3), dtype=np.float64)
    # separable 9-px box blur (wrap-free: cumulative sums with edge clamping)
    k = 9
    pad = k // 2
    for axis in (0, 1):
        p = np.pad(a, [(pad, pad) if i == axis else (0, 0) for i in range(3)], mode="edge")
        c = np.cumsum(p, axis=axis)
        c = np.concatenate(
            [np.zeros_like(np.take(c, [0], axis=axis)), c], axis=axis
        )
        lo = np.take(c, range(0, side), axis=axis)
        hi = np.take(c, range(k, side + k), axis=axis)
        a = (hi - lo) / k
    a = (a - a.min()) / max(a.max() - a.min(), 1e-9)
    img = Image.fromarray(np.round(a * 255.0).astype(np.uint8), mode="RGB")
    img.save(path, format="PNG", optimize=False)
    return img


def area_downscale(img, grounding_px):
    """comfy.utils.common_upscale(..., 'area', 'disabled'), downscale-only."""
    from PIL import Image

    w, h = img.size
    if not grounding_px or max(h, w) <= grounding_px:
        return img
    s = grounding_px / max(h, w)
    return img.resize((round(w * s), round(h * s)), Image.BOX)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--te", default=os.path.expanduser("~/models/qwen3-vl-4b-hf"))
    ap.add_argument(
        "--transformer", default=os.path.expanduser("~/models/krea2-turbo/diffusers/transformer")
    )
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--n-images", type=int, default=1)
    ap.add_argument("--grounding-px", type=int, default=768)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--eps", type=float, default=1e-5)
    args = ap.parse_args()

    tag = args.tag or f"g{args.n_images}"
    os.makedirs(args.out_dir, exist_ok=True)
    torch.set_grad_enabled(False)

    from transformers import AutoProcessor, AutoModelForImageTextToText

    # ---- 1. deterministic reference images ---------------------------------
    pils = []
    for i in range(args.n_images):
        p = os.path.join(args.out_dir, f"grounding_{i}.png")
        img = make_reference_png(p, i)
        print(f"  wrote {p} ({img.size[0]}x{img.size[1]} RGB)")
        pils.append(area_downscale(img, args.grounding_px))

    # ---- 2. the grounded template ------------------------------------------
    text = PROMPT_PREFIX + VISION_BLOCK * args.n_images + args.prompt + PROMPT_SUFFIX

    processor = AutoProcessor.from_pretrained(args.te)
    inputs = processor(text=[text], images=pils, return_tensors="pt")
    input_ids = inputs["input_ids"]
    n_total = input_ids.shape[1]
    grid = inputs["image_grid_thw"]           # [N, 3] = (t, h_patches, w_patches)
    merge = processor.image_processor.merge_size
    per_img = [int(g[0]) * int(g[1]) * int(g[2]) // (merge * merge) for g in grid]
    print(f"grid_thw={grid.tolist()} merge={merge} -> image tokens {per_img}")
    print(f"total ids {n_total} (prefix drop {START_IDX} -> {n_total - START_IDX} kept)")
    assert n_total > START_IDX, "template shorter than the 34-token prefix drop"

    # The drop must still land before the first vision block, or images would be
    # partly dropped from the conditioning.
    ids = input_ids[0].tolist()
    vs_id = processor.tokenizer.convert_tokens_to_ids("<|vision_start|>")
    first_vision = ids.index(vs_id)
    assert first_vision >= START_IDX, (
        f"first <|vision_start|> at {first_vision} < drop {START_IDX}: "
        "the prefix drop would eat part of a reference image"
    )

    # ---- 3. Qwen3-VL forward WITH the vision tower --------------------------
    print(f"loading {args.te} in fp32 (this needs ~16 GB RAM)")
    full = AutoModelForImageTextToText.from_pretrained(args.te, dtype=torch.float32)
    model = full.model
    model.eval()
    # position_ids deliberately NOT supplied: the model's own M-RoPE index builder
    # is the ground truth the llama side has to reproduce.
    out = model(**inputs, output_hidden_states=True)

    hs = torch.stack([out.hidden_states[i] for i in SELECT_LAYERS], dim=2)  # [1,S,taps,dim]
    hs = hs[:, START_IDX:]
    n_taps = hs.shape[2]
    rdim = hs.shape[3]
    kept = hs.shape[1]
    print(f"taps {tuple(hs.shape)}")

    # ---- 4. Krea2TextFusion (base weights, no adapter) ----------------------
    sd = load_txtfusion(args.transformer)
    tcfg = json.load(open(os.path.join(args.transformer, "config.json")))
    heads = tcfg["txtheads"]
    n_layerwise = sum(1 for k in sd if k.endswith("prenorm.scale") and "layerwise_blocks" in k)
    n_refiner = sum(1 for k in sd if k.endswith("prenorm.scale") and "refiner_blocks" in k)
    print(f"txtfusion: {n_layerwise} layerwise + {n_refiner} refiner blocks, heads={heads}, dim={rdim}")

    B, S, L, D = hs.shape
    h = hs.reshape(B * S, L, D)
    for i in range(n_layerwise):
        h = FusionBlock(sd, f"txtfusion.layerwise_blocks.{i}", heads, args.eps)(h.contiguous(), None)
    h = h.reshape(B, S, L, D).permute(0, 1, 3, 2)
    h = torch.nn.functional.linear(h, sd["txtfusion.projector.weight"].float()).squeeze(-1)
    # No PAD anywhere in the grounded (compacted) layout -> no key-padding mask.
    for i in range(n_refiner):
        h = FusionBlock(sd, f"txtfusion.refiner_blocks.{i}", heads, args.eps)(h, None)
    fused = h[0]
    print(f"fused text {tuple(fused.shape)}")

    # ---- 5. dump ------------------------------------------------------------
    write_bin(os.path.join(args.out_dir, f"ref_grounded_fused_{tag}.bin"), fused)
    write_bin(os.path.join(args.out_dir, f"ref_grounded_taps_{tag}.bin"), hs[0])
    with open(os.path.join(args.out_dir, f"prompt_{tag}.txt"), "w") as f:
        f.write(args.prompt)
    with open(os.path.join(args.out_dir, f"tokens_{tag}.txt"), "w") as f:
        for i, t in enumerate(ids):
            f.write(f"{i} {t}\n")
    with open(os.path.join(args.out_dir, f"meta_{tag}.txt"), "w") as f:
        f.write(f"kept {kept}\n")
        f.write(f"total {n_total}\n")
        f.write(f"rdim {rdim}\n")
        f.write(f"taps {n_taps}\n")
        f.write(f"drop {START_IDX}\n")
        f.write(f"images {args.n_images}\n")
        f.write(f"grounding_px {args.grounding_px}\n")
        f.write(f"img_tokens {per_img[0]}\n")
        f.write(f"grid_h {int(grid[0][1]) // merge}\n")
        f.write(f"grid_w {int(grid[0][2]) // merge}\n")
    print("done")


if __name__ == "__main__":
    main()
