"""Reference fixtures of the DSpark draft for tests/test-deepseek4-dspark.cpp.

Usage: make_dspark_fixtures.py OUT_DIR   (OUT_DIR = the DSV4_TEST_GGUF directory written by make_tiny_gguf.py; this adds dspark_fixtures.{json,bin})

Rebuilds the tiny checkpoint like make_tiny_gguf.py (same generator and seed), runs ref_layers.RefDSpark (a port of the HF DSpark classes, itself checked against the
real HF code in test_dspark_ref.py) on the exact-weight control model (`--outtype f32`) and writes, per case = (context end position q, anchor token), the draft
logits / ids / hidden / confidence, the per-stage outputs and the stage rings after the context. Context positions cover a ring that is not yet full (q + 1 < window),
exactly full, and wrapped (q >= window). Anchors are searched so every discrete choice survives float noise (stage routers, the argmax chain), which is what makes
an exact-id comparison meaningful.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "gguf-py"))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import gguf  # noqa: E402
import make_model_fixtures as mmf  # noqa: E402
import make_tiny_checkpoint as mtc  # noqa: E402
import make_tiny_gguf as mtg  # noqa: E402
import ref_layers  # noqa: E402

HID_ROWS = 20                               # rows of the prompt the C++ test compares against the main graph
N_CTX = 48                                  # main prompt length (robust under the exact-weight control model)
QS = [3, 14, 15, 16, 17, 31, 40]            # context end positions: window 16 -> not full, full (q + 1 = 16), wrapped
MARGIN = mmf.MARGIN                         # relative selection margin of every stage router decision
LOGIT_GAP = 1e-2                            # best-vs-runner-up of every drafted row (after the Markov bias)
SIM_FALLBACK = 5e-6                         # the fallback (see robust_anchor)
SIM_GAP = 2e-6                              # float32 vs float64 reference agreement a case must show (a robust case)


def gguf_check(m, ds, gguf_path, sc):
    """the reference weights equal what the loader gets out of the converted GGUF (dequantized through gguf-py)"""
    rd = gguf.GGUFReader(str(gguf_path))
    last = ds.n_stage - 1
    n_main = ds.m.n_layer

    def deq(name):
        t = next(t for t in rd.tensors if t.name == name)
        return torch.from_numpy(gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float32).copy()), gguf.GGMLQuantizationType(t.tensor_type).name
    checks = [(f"blk.{n_main}.dspark.main_proj.weight", ds._main_proj()), (f"blk.{n_main + last}.dspark.markov_w1.weight", ds._f16_matrix("markov_head.markov_w1.weight", last)),
              (f"blk.{n_main + last}.dspark.markov_w2.weight", ds._f16_matrix("markov_head.markov_w2.weight", last)),
              (f"blk.{n_main + last}.dspark.confidence_proj.weight", ds._extra("confidence_head.proj.weight", last)),
              (f"blk.{n_main + 1}.attn_q_a.weight", m.fp8("mtp.1.attn.wq_a")), (f"blk.{n_main + 2}.attn_o_a.weight", m.fp8("mtp.2.attn.wo_a"))]
    worst = 0.0
    for name, ref in checks:
        got, ty = deq(name)
        d = (got.reshape(ref.shape) - ref).abs().max().item()
        print(f"  gguf vs reference {name:42s} {ty:5s} max |diff| {d:.3e}")
        worst = max(worst, d)
    sc["gguf_weight_max_diff"] = worst
    assert worst == 0.0, "the reference weights differ from the converted GGUF"


def robust_anchor(ds, ds64, mh, q, start_seed):
    """a random anchor token whose draft is robust: stage router margins > MARGIN, row logit gaps > LOGIT_GAP, ids identical and values equal between the float32 and the float64
    reference. The first anchor under SIM_GAP wins; failing that, the best anchor under SIM_FALLBACK (the C++ tolerance is 4x that)."""
    gen = torch.Generator().manual_seed(start_seed)
    V = ds.c["vocab_size"]
    best = None
    for cand in torch.randperm(V - 1, generator=gen).tolist():
        r = ds.draft_at(mh, q, cand)
        margin = min(t.min().item() for t in ds.last["moe_margin"])
        top2 = torch.topk(r["logits"], 2, dim=-1)[0]
        gap = (top2[:, 0] - top2[:, 1]).min().item()
        if not (margin > MARGIN and gap > LOGIT_GAP):
            continue
        r64 = ds64.draft_at(mh.double(), q, cand)
        if not torch.equal(r["ids"], r64["ids"]):
            continue
        rel = ((r["logits"].double() - r64["logits"]).abs().max() / r64["logits"].abs().max()).item()
        info = dict(margin=margin, gap=gap, rel=rel, conf_rel=((r["conf"].double() - r64["conf"]).abs().max() / r64["conf"].abs().max()).item())
        if rel <= SIM_GAP:
            return cand, r, info
        if rel <= SIM_FALLBACK and (best is None or rel < best[2]["rel"]):
            best = (cand, r, info)
    if best is None:
        raise RuntimeError(f"no robust anchor at q={q}")
    print(f"  q={q}: no anchor under {SIM_GAP:.0e}, best {best[2]['rel']:.2e}")
    return best


def main():
    out_dir = Path(sys.argv[1])
    mtg.configure()
    with tempfile.TemporaryDirectory() as td:
        ck = Path(td) / "ck"
        mtc.make_checkpoint(ck, hidden=mtg.HIDDEN, vocab=mtg.VOCAB, n_experts=mtg.N_EXPERTS, moe_inter=96)
        mc, mc64 = ref_layers.RefModel(ck, torch.float32, "f32"), ref_layers.RefModel(ck, torch.float64, "f32")
        o, sc = mmf.Out(), {}
        cfg = mc.cfg
        sc["block_size"], sc["window"], sc["n_stage"], sc["noise_token"], sc["markov_rank"] = cfg["dspark_block_size"], cfg["sliding_window"], 3, cfg["dspark_noise_token_id"], cfg["dspark_markov_rank"]
        sc["targets"] = cfg["dspark_target_layer_ids"]
        sc["qs"] = QS
        # the prompt: the first N_CTX tokens of make_model_fixtures' `tok_long` (robust in every discrete choice, and its first 20 tokens are the `tok20` the model-graph tests
        # already match to 6e-7 against this C++ graph). A fresh robust prompt of our own was NOT enough: expert / indexer margins and a float-noise probe of the reference
        # said "stable", yet the C++ graph deviated by 6e-4 at one row (layer 2, deterministic across thread counts and fusion modes), which that fixture's rows had passed.
        # The model fixtures are generated first (ctest fixture dsv4-model-fixtures).
        mf = json.loads((out_dir / "model_fixtures.json").read_text())["tensors"]["tok_long"]
        raw = np.fromfile(out_dir / "model_fixtures.bin", dtype=np.float32)
        base = torch.from_numpy(raw[mf["offset"]:mf["offset"] + mf["shape"][0]].astype(np.int64))[:N_CTX]
        assert base.numel() == N_CTX
        ds_probe = ref_layers.RefDSpark(mc)
        _, outs = mc.forward(base[:HID_ROWS])
        h0 = ds_probe.main_hidden(outs)
        worst = 0.0
        for ns in range(3):
            mc.in_noise = (mmf.SIM_NOISE, 2000 + ns)
            _, outn = mc.forward(base[:HID_ROWS])
            mc.in_noise = None
            worst = max(worst, ((ds_probe.main_hidden(outn) - h0).abs().max() / h0.abs().max()).item())
        print(f"prompt: tok_long[:{N_CTX}], main-hidden noise sensitivity of the first {HID_ROWS} rows {worst:.2e}")
        sc["hid_rows"], sc["hid_noise_sensitivity"] = HID_ROWS, worst
        o.put("tok", base)
        _, outs = mc.forward(base)
        for i in cfg["dspark_target_layer_ids"]:
            o.put(f"layer{i}", outs[i])                       # residual streams [T, hc, dim] (the main graph's target outputs)
        ds_chk = ref_layers.RefDSpark(mc)
        gguf_check(mc, ds_chk, out_dir / "dsv4-tiny-mtp-f32.gguf", sc)
        mh = ds_chk.main_hidden(outs)
        o.put("main_hidden", mh)
        o.put("main_x", _main_x(mc, ds_chk, mh))
        for mode, sim in (("off", False), ("on", True)):
            ds, ds64 = ref_layers.RefDSpark(mc, sim=sim), ref_layers.RefDSpark(mc64, sim=sim)
            for ci, q in enumerate(QS):
                # with the fp8 simulation on, one rounding boundary hit by float noise in a ring row flips it for EVERY anchor: such a context is moved by a few positions
                for dq in range(8):
                    try:
                        anchor, r, st = robust_anchor(ds, ds64, mh, q + dq, 1000 + ci)
                        q += dq
                        break
                    except RuntimeError:
                        continue
                else:
                    raise RuntimeError(f"no robust context near q={q}")
                # robust in the OTHER simulation mode too is not required: each mode searches its own anchor
                k = f"{mode}.c{ci}"
                sc[k + ".q"], sc[k + ".anchor"] = q, anchor
                sc[k + ".margin"], sc[k + ".logit_gap"], sc[k + ".ref_f32_vs_f64_rel"], sc[k + ".conf_f32_vs_f64_rel"] = st["margin"], st["gap"], st["rel"], st["conf_rel"]
                o.put(k + ".ids", r["ids"])
                o.put(k + ".logits", r["logits"])
                o.put(k + ".bias", r["bias"])
                o.put(k + ".hidden", r["hidden"])
                o.put(k + ".conf", r["conf"])
                for s, X in enumerate(r["stages"]):
                    o.put(f"{k}.stage{s}", X)
                for s in range(ds.n_stage):
                    o.put(f"{k}.ring{s}", ds.ring[s])
                # how different the draft is from the one WITHOUT the Markov bias: the bias must matter, or a test that drops it could not fail
                nb = ref_layers.RefDSpark(mc, sim=sim, mutate={"no_markov"}).draft_at(mh, q, anchor)
                sc[k + ".markov_effect_max_abs"] = (nb["logits"] - r["logits"]).abs().max().item()
                sc[k + ".ids_without_markov_differ"] = int((nb["ids"] != r["ids"]).any().item())
                print(f"{k}: q={q} anchor={anchor} ids={r['ids'].tolist()} margin {st['margin']:.2e} gap {st['gap']:.3f} f32-vs-f64 {st['rel']:.2e} "
                      f"markov effect {sc[k + '.markov_effect_max_abs']:.3f} conf {r['conf'].tolist()}")
        o.write(out_dir, sc)
        print("wrote", out_dir / "dspark_fixtures.json")


def _main_x(mc, ds, mh):
    old, ref_layers.ACT_HOOK = ref_layers.ACT_HOOK, mc.act_hook
    try:
        return ds.main_x(mh)
    finally:
        ref_layers.ACT_HOOK = old


if __name__ == "__main__":
    # the shared Out writer names its files model_fixtures.*: this generator owns dspark_fixtures.*
    def write(self, d, scalars):
        (d / "dspark_fixtures.bin").write_bytes(b"".join(self.chunks))
        (d / "dspark_fixtures.json").write_text(json.dumps({"tensors": self.meta, "scalars": scalars}, indent=1))
    mmf.Out.write = write
    main()
