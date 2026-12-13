"""Build the tiny qwen4exp test set: checkpoint -> llama's convert_hf_to_gguf.py -> GGUFs, plus reference logits.

Usage: make_fixtures.py OUT_DIR [--geometry tp|mid|qwen4|qwen4tp]   (tp: the tensor-parallel test geometry, see TP_GEOMETRY; qwen4: Qwen4-35B-A3B ratios, see QWEN4_FIXTURE_GEOMETRY)
Writes OUT_DIR/ck/ (HF checkpoint), OUT_DIR/qwen4exp-tiny-f32.gguf (exact weights), OUT_DIR/qwen4exp-tiny-q8.gguf (q8_0 dense),
and OUT_DIR/fixtures.json:
  tokens          the prompt (40 ids, an EOS at position 19 so the n-gram hash reset is exercised)
  logits          [T, V] reference logits (QSA on), float64 from ref_qwen4exp.py on the HF-layout checkpoint
  logits_dense    [T, V] the same with dense attention: differs from `logits` after position 10, so a graph without QSA fails
  logits_no_ple   [T, V] the same without the PLE layer: a graph that skips the n-gram layer fails
  min_margin_*    the smallest relative margin of any discrete choice of the prompt (MoE top-k, QSA top-k), so a float32
                  implementation cannot flip a choice
The prompt is the first seed whose discrete choices all have a relative margin above MIN_MARGIN.
Run by tests/qwen4exp/run_tests.sh (or by hand); test-qwen4exp-model reads QWEN4EXP_TEST_DIR.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import make_tiny_checkpoint as mtc  # noqa: E402
import ref_qwen4exp as ref_mod  # noqa: E402

T = 40
EOS_AT = 19
MIN_MARGIN = 1e-3


def convert(ck: Path, out: Path, outtype: str):
    r = subprocess.run([sys.executable, "-P", str(ROOT / "convert_hf_to_gguf.py"), str(ck), "--outfile", str(out),
                        "--outtype", outtype], capture_output=True, text=True, cwd=ROOT)
    if r.returncode != 0:
        raise RuntimeError(f"convert failed:\n{r.stdout[-2000:]}\n{r.stderr[-4000:]}")


def rewrite(src: Path, dst: Path, drop_key: str | None = None, set_array: tuple[str, list[int]] | None = None,
            set_scalar: tuple[str, int] | None = None, tensor_fn=None):
    """Copy a GGUF with one metadata key dropped, one int32 array or one scalar replaced, and/or tensors transformed by
    tensor_fn(name, ndarray) -> ndarray (tensors otherwise byte for byte, array subtypes kept)."""
    sys.path.insert(0, str(ROOT / "gguf-py"))
    import gguf
    rd = gguf.GGUFReader(str(src))
    w = gguf.GGUFWriter(str(dst), rd.fields["general.architecture"].contents())
    for name, f in rd.fields.items():
        if name.startswith("GGUF.") or name == "general.architecture" or name == drop_key:
            continue
        val = f.contents()
        if set_array is not None and name == set_array[0]:
            val = set_array[1]
        if set_scalar is not None and name == set_scalar[0]:
            val = set_scalar[1]
        if f.types[0] == gguf.GGUFValueType.ARRAY:
            w.add_key_value(name, val, gguf.GGUFValueType.ARRAY, f.types[-1] if len(f.types) > 1 else None)
        else:
            w.add_key_value(name, val, f.types[0])
    for t in rd.tensors:
        data = np.asarray(t.data)
        if tensor_fn is not None:
            data = tensor_fn(t.name, data)
        w.add_tensor(t.name, data, raw_dtype=t.tensor_type)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def grouped_v_heads(name: str, a: np.ndarray, layer: int = 0) -> np.ndarray:
    """Rewrite layer `layer`'s GDN V-head tensors from the converter's TILED order (v head j uses k head j % K) to the GROUPED order of the HF checkpoint
    (v head j uses k head j // R): the graph repeats q/k tiled, so the relabelled file pairs every V head with the wrong K head. Only meaningful for V:K ratio R > 1."""
    pre = f"blk.{layer}."
    if not name.startswith(pre):
        return a
    K, R, dv = mtc.LIN_K_HEADS, mtc.LIN_V_HEADS // mtc.LIN_K_HEADS, mtc.LIN_V_DIM
    nv = K * R
    order = [m * K + k for k in range(K) for m in range(R)]       # grouped position g = k*R + m holds the tiled head m*K + k
    base = name[len(pre):]
    if base in ("attn_qkv.weight", "ssm_conv1d.weight"):          # rows: q (K heads), k (K heads), v (nv heads of dv)
        v0 = 2 * K * mtc.LIN_K_DIM
        out = a.copy()
        out[v0:] = np.concatenate([a[v0 + h * dv: v0 + (h + 1) * dv] for h in order], axis=0)
        return out
    if base == "attn_gate.weight":
        return np.concatenate([a[h * dv:(h + 1) * dv] for h in order], axis=0)
    if base == "ssm_out.weight":                                  # numpy [n_embd, nv * dv]: columns
        return np.concatenate([a[:, h * dv:(h + 1) * dv] for h in order], axis=1)
    if base in ("ssm_beta.weight", "ssm_alpha.weight", "ssm_a", "ssm_dt.bias"):
        return a[order]
    return a


def write_red_variants(out_dir: Path):
    """Deliberately broken copies of the f32 GGUF at the Qwen4 geometry: test-qwen4exp-model must see each one DIFFER from the reference by far
    more than the tolerance, so the passing run above is not vacuous for the property each variant breaks."""
    f32 = out_dir / "qwen4exp-tiny-f32.gguf"
    rewrite(f32, out_dir / "qwen4exp-tiny-red-top7.gguf", set_scalar=("qwen4exp.expert_used_count", mtc.TOP_K - 1))       # top-8 routing read as top-7
    # the 8th routed expert carries little weight in this fixture (top-7 moves the logits 0.09 against 5e-5 of clean noise): top-4 is the strong form of the same break
    rewrite(f32, out_dir / "qwen4exp-tiny-red-top4.gguf", set_scalar=("qwen4exp.expert_used_count", mtc.TOP_K // 2))
    rewrite(f32, out_dir / "qwen4exp-tiny-red-nrot.gguf", set_scalar=("qwen4exp.rope.dimension_count", 32))              # partial rotary 64 of 256 read as 32
    rewrite(f32, out_dir / "qwen4exp-tiny-red-vk.gguf", tensor_fn=grouped_v_heads)                                         # GDN V:K = 2 in the wrong head order


def robust_prompt(ref, eos_id):
    for seed in range(200):
        rng = np.random.default_rng(1000 + seed)
        toks = rng.integers(len(mtc.SPECIALS), mtc.VOCAB, T).tolist()
        toks[EOS_AT] = eos_id
        out = ref.forward(toks)
        q = [v for k, v in out["margins"] if k == "qsa"]
        e = [v for k, v in out["margins"] if k == "moe"]
        if min(q, default=1.0) > MIN_MARGIN and min(e, default=1.0) > MIN_MARGIN:
            return toks, out, min(q, default=1.0), min(e, default=1.0), seed
    raise RuntimeError("no robust prompt in 200 seeds")


FAMILY = "qwen4exp"   # --geometry qwen4 switches to the Qwen4-35B-A3B layout (see QWEN4_FIXTURE_GEOMETRY)


def main(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    ck = mtc.make_checkpoint(out_dir / "ck", family=FAMILY)
    convert(ck, out_dir / "qwen4exp-tiny-f32.gguf", "f32")
    convert(ck, out_dir / "qwen4exp-tiny-q8.gguf", "q8_0")
    # negatives of the loader: the hash multipliers missing; a compress ratio on a linear-attention layer
    rewrite(out_dir / "qwen4exp-tiny-f32.gguf", out_dir / "qwen4exp-tiny-nomult.gguf", drop_key="qwen4exp.ple.layer_multipliers")
    ratios = [4 if t != "linear_attention" else 0 for t in mtc.LAYER_TYPES]
    ratios[0] = 4
    rewrite(out_dir / "qwen4exp-tiny-f32.gguf", out_dir / "qwen4exp-tiny-badratio.gguf",
            set_array=("qwen4exp.attention.compress_ratios", ratios))
    # the QSA indexer budget: 0 reaches ggml_top_k(..., 0) and 1 is below every compress ratio (top_k / ratio == 0 blocks): the loader must refuse both by name
    rewrite(out_dir / "qwen4exp-tiny-f32.gguf", out_dir / "qwen4exp-tiny-topk0.gguf", set_scalar=("qwen4exp.attention.indexer.top_k", 0))
    rewrite(out_dir / "qwen4exp-tiny-f32.gguf", out_dir / "qwen4exp-tiny-topk1.gguf", set_scalar=("qwen4exp.attention.indexer.top_k", 1))
    if FAMILY == "qwen4":
        write_red_variants(out_dir)
    ref = ref_mod.Ref(ck)
    eos_id = mtc.SPECIALS.index("<|endoftext|>")
    toks, out, mq, me, seed = robust_prompt(ref, eos_id)
    dense = ref.forward(toks, qsa=False)["logits"]
    saved = ref.tc["ple_layer_ids"]
    ref.tc["ple_layer_ids"] = []
    no_ple = ref.forward(toks)["logits"]
    ref.tc["ple_layer_ids"] = saved
    lg = out["logits"]
    fx = {
        "tokens": toks, "seed": seed, "n_vocab": int(lg.shape[1]),
        "logits": lg.tolist(), "logits_dense": dense.tolist(), "logits_no_ple": no_ple.tolist(),
        "min_margin_qsa": mq, "min_margin_moe": me,
        "dense_vs_qsa_max_abs": float(np.abs(dense - lg).max()),
        "no_ple_vs_ple_max_abs": float(np.abs(no_ple - lg).max()),
        "first_sparse_pos": int(next((i for i in range(T) if np.abs(dense[i] - lg[i]).max() > 0), T)),
        "family": FAMILY, "n_experts": mtc.N_EXPERTS, "idx_budget": mtc.IDX_BUDGET,
    }
    (out_dir / "fixtures.json").write_text(json.dumps(fx))
    print(json.dumps({k: v for k, v in fx.items() if not k.startswith("logits")}))


# --geometry tp: a geometry that 3 tensor-parallel ranks can split the way the real model is split (test-qwen4exp-tp):
# 12 query heads over 2 kv heads (2 per kv group per rank, as the real 4), 4 GDN key heads with 3 value heads each (2/1/1 key heads:
# rank 0 runs two key heads, so the tiled local order is exercised; the real model has 6/5/5), expert and shared FF 160 = 5 blocks of
# 32 (64/64/32, uneven as the real 224/224/192). Everything else is the default tiny model.
TP_GEOMETRY = {"N_HEAD": 12, "LIN_K_HEADS": 4, "LIN_V_HEADS": 12, "MOE_INTER": 160, "SHARED_INTER": 160}
# --geometry mid: the real model's per-layer SHAPES at a size a CPU / lavapipe can run (the tiny model hides every shape-dependent kernel choice):
# head_dim 256 (partial rotary 64 = the real [11, 11, 10] mrope sections), GDN key / value dims 128, indexer 4 heads x 128, hidden 256 and expert
# FF 768 (three Q4_K blocks of 256: the experts quantize AND shard over 3 ranks), 64 experts with top-10 and a 2048-token indexer budget (512 blocks: QSA keeps every
# block until the context passes 2048 tokens, as in the real model), 12 query heads over 2 kv heads and 4 : 12 GDN heads (the TP geometry)
ROUTER_STD_MID = float(os.environ.get("Q4X_ROUTER_STD", "0.5"))   # a sharper router (3.0) did NOT reduce the re-chunking floor of the quantized model (measured), so the tiny default stays
MID_GEOMETRY = dict(TP_GEOMETRY, HIDDEN=256, HEAD_DIM=256, LIN_K_DIM=128, LIN_V_DIM=128, N_EXPERTS=64, TOP_K=10, MOE_INTER=768, SHARED_INTER=768,
                    IDX_HEADS=4, IDX_DIM=128, IDX_BUDGET=2048, HC_LOWRANK=32, MROPE_SECTION=[11, 11, 10], ROUTER_STD=ROUTER_STD_MID)


# --geometry qwen4: the Qwen4-35B-A3B file layout and ratios (mtc.QWEN4_GEOMETRY: 40 layers, 16 query / 2 KV heads of 256, GDN 4 : 8 key : value heads of 128,
# indexer 4 x 128 with the real 2048-token budget, mrope [11, 11, 10], top-8) at hidden 64, with the real 256 experts and a sharper router so the top-8 choice has margins
# (256 random experts at std 0.5 tie within 1e-3). The checkpoint is written by make_tiny_checkpoint.py --family qwen4 (tokenizer-compat layout, 1,048,576 context).
QWEN4_FIXTURE_GEOMETRY = dict(N_EXPERTS=256, ROUTER_STD=float(os.environ.get("Q4X_ROUTER_STD", "2.0")))
# --geometry qwen4tp: the same Qwen4 layout, sized for test-qwen4exp-tp (3 loopback ranks): 16 experts of the REAL expert FF 512 (the 256-granule case the plan had to
# fix: 2 units of 256 cannot feed 3 ranks), 16 query heads over 2 KV groups (3/3/2 per group over 3 ranks), 4 GDN key heads (2/1/1) with 2 value heads each
QWEN4TP_FIXTURE_GEOMETRY = dict(N_EXPERTS=16, MOE_INTER=512, SHARED_INTER=512, ROUTER_STD=float(os.environ.get("Q4X_ROUTER_STD", "2.0")))


if __name__ == "__main__":
    args = sys.argv[1:]
    # --budget N: the QSA indexer budget in tokens (default 8 = 2 blocks: a 40-token prompt is sparse). The real model has 2048 with ratio 4
    # = 512 blocks, i.e. the selection keeps EVERY block until the context passes 2048 tokens (top_k with k == the number of blocks)
    gdn_qk_scale = None
    if "--gdn-qk-scale" in args:   # see make_tiny_checkpoint.GDN_QK_SCALE
        i = args.index("--gdn-qk-scale")
        gdn_qk_scale = float(args[i + 1])
        del args[i:i + 2]
    budget = None
    if "--budget" in args:
        i = args.index("--budget")
        budget = int(args[i + 1])
        del args[i:i + 2]
    if len(args) == 3 and args[1] == "--geometry" and args[2] == "tp":
        for k, v in TP_GEOMETRY.items():
            setattr(mtc, k, v)
    elif len(args) == 3 and args[1] == "--geometry" and args[2] == "qwen4":
        FAMILY = "qwen4"
        mtc.use_family("qwen4")
        for k, v in QWEN4_FIXTURE_GEOMETRY.items():
            setattr(mtc, k, v)
    elif len(args) == 3 and args[1] == "--geometry" and args[2] == "qwen4tp":
        FAMILY = "qwen4"
        mtc.use_family("qwen4")
        for k, v in QWEN4TP_FIXTURE_GEOMETRY.items():
            setattr(mtc, k, v)
    elif len(args) == 3 and args[1] == "--geometry" and args[2] == "mid":
        for k, v in MID_GEOMETRY.items():
            setattr(mtc, k, v)
    elif len(args) != 1:
        sys.exit("usage: make_fixtures.py OUT_DIR [--geometry tp|mid|qwen4|qwen4tp] [--budget N] [--gdn-qk-scale X]")
    if gdn_qk_scale is not None:
        mtc.GDN_QK_SCALE = gdn_qk_scale
    if budget is not None:   # after the geometry: use_family("qwen4") would overwrite it with the real 2048
        mtc.IDX_BUDGET = budget
    main(Path(args[0]))
