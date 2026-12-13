"""Tiny DeepSeek-V4-Flash GGUF for the loader tests (tests/test-deepseek4-model.cpp), built end to end:
make_tiny_checkpoint.py (HF-named synthetic checkpoint) -> convert_hf_to_gguf.py (DeepseekV4Model).

6 main layers, per-layer compress ratios [0, 0, 4, 128, 4, 128]; layers 0,1 hash-routed (tid2eid), 2..5 carry gate.bias;
dims divisible by 3 and 4 (hidden 192, 12 heads, 6 experts); 3 mtp / DSpark stages in the checkpoint.
The checkpoint carries a real tiny byte-level BPE tokenizer.json (make_tiny_checkpoint.write_tiny_tokenizer, V4 pre-tokenizer), so the
whole converter vocab path (gpt2 BPE, merges, special tokens, chat template) is exercised and the GGUFs load with a real vocab.

Usage: make_tiny_gguf.py OUT_DIR [--attn-type q4_k|q6_k|q8_0] [--outtype f16|q8_0]
  writes OUT_DIR/dsv4-tiny-g8.gguf / -g8-f32.gguf (16 heads, 8 o-groups, expert ff 160: the TP test-deepseek4-tp thin-rank model)
         OUT_DIR/dsv4-tiny.gguf          (main layers only)
         OUT_DIR/dsv4-tiny-f32.gguf      (main layers, --outtype f32: exact dense weights, the logits control of test-deepseek4-model-graph)
         OUT_DIR/dsv4-tiny-sub-f32.gguf  (--layers 1-2,4,5 --outtype f32: a layer subset, exact dense weights) / dsv4-tiny-sub.gguf (same, q8_0)
         OUT_DIR/dsv4-tiny-f16.gguf      (--outtype f16: the control build of the real-weight runbook)
         OUT_DIR/dsv4-tiny-small-f16.gguf / -small-q8.gguf (--outtype f32 --small-dtype f16 | q8_0: the replicated small matrices stored narrow)
         OUT_DIR/dsv4-tiny-bf16small-f16.gguf / dsv4-tiny-f32-bf16small.gguf (--small-dtype f16 | f32 of the SAME checkpoint: test_f16_small_matches_f32_storage)
         OUT_DIR/dsv4-tiny-mtp-f32.gguf  (--outtype f32 --include-mtp: exact dense weights + the DSpark stages, the control of test-deepseek4-dspark)
         OUT_DIR/dsv4-tiny-sub-mtp.gguf  (--layers 3-5 --include-mtp: the DSpark target layers only; stages at blk.3..5, targets renumbered 0..2)
         OUT_DIR/dsv4-tiny-stages-f32.gguf (--outtype f32 --mtp-only: the stage-only draft GGUF, Task 16C; its draft must equal the one of dsv4-tiny-mtp-f32.gguf bit for bit)
         OUT_DIR/dsv4-tiny-stages.gguf   (--outtype q8_0 --mtp-only)
         OUT_DIR/dsv4-tiny-stages-*.gguf (negatives of the stage-only loader: no markov_w2, no embedding, a main layer tensor, no dspark.only on a stage-only file, ...)
         OUT_DIR/dsv4-tiny-mtp-*.gguf    (negatives of the strict DSpark stage validation: wrong / missing stage extras, inconsistent dspark.* keys; see below)
         OUT_DIR/dsv4-tiny-l43.gguf      (q8_0, the production 43-layer ratio pattern and 3 hash layers: the graph node-count test of the multi-sequence core)
         OUT_DIR/dsv4-tiny-badshape.gguf (main layers, blk.0.attn_o_a transposed: the loader must reject it)
         OUT_DIR/dsv4-tiny-mtp.gguf      (--include-mtp: blk.6..8 present)
         OUT_DIR/dsv4-tiny-nosink.gguf   (main layers, blk.3 attn_sink removed: the loader must reject it)
         OUT_DIR/dsv4-tiny-noyarn.gguf / -nonorm.gguf  (rope.scaling.factor / expert_weights_norm key removed: the loader must reject them)
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "gguf-py"))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import gguf  # noqa: E402
import make_tiny_checkpoint as mtc  # noqa: E402

N_LAYERS = 6
RATIOS = [0, 0, 4, 128, 4, 128]
HASH_LAYERS = 2
SUBSET = "1-2,4,5"     # --layers of the subset GGUFs: original layers 1 (ratio 0, hash), 2 (4), 4 (4), 5 (128) -> blk.0..3, n_hash_layers 1
SUBSET_IDS = [1, 2, 4, 5]
HIDDEN = 192
N_HEADS = 12
HEAD_DIM = 48
N_EXPERTS = 6
VOCAB = 96


_ORIG_MAKE_CONFIG = mtc.make_config


# the production layer count and ratio pattern (43 main layers: 2 window-only, 21 ratio-4, 20 ratio-128; 3 hash-routed), for the graph node-count budget test of the
# multi-sequence batched core (tests/test-deepseek4-multiseq.cpp graph_nodes_43, Task 25B): OUT_DIR/dsv4-tiny-l43.gguf
L43_RATIOS = [0, 0] + [4, 128] * 20 + [4]
L43_HASH_LAYERS = 3


def configure(n_heads=None, o_groups=3, moe_inter=96, o_lora_rank=48, layers=None):
    """Re-shape the tiny-checkpoint generator in place (it parameterises hidden/vocab/experts, the rest are module globals).
    n_heads / o_groups / moe_inter select the shape: the default is the 12-head / 3-group / ff 96 model, the TP test model (--tp8) is 16 heads, 8 groups,
    ff 160 (a 3:3:2 group split over 3 ranks, uneven expert-ff slices of 5 granules of 32: 64/64/32), o_lora_rank 64."""
    n_heads = N_HEADS if n_heads is None else n_heads
    ratios = RATIOS if layers is None else layers[0]
    mtc.N_LAYERS = len(ratios)
    mtc.RATIOS = ratios
    mtc.HASH_LAYERS = HASH_LAYERS if layers is None else layers[1]
    mtc.FP8_EXP = (-7, -3)   # attention / shared-expert outputs of order 0.1, not 1000: the MoE and the attention both reach the logits
    mtc.FP4_EXP = (-9, -4)   # expert pre-activations of order 0.5 (the default range gives std ~35, far from the real model)
    orig = _ORIG_MAKE_CONFIG
    inter = moe_inter

    def make_config(hidden=HIDDEN, vocab=VOCAB, n_experts=N_EXPERTS, moe_inter=inter):
        cfg = orig(hidden, vocab, n_experts, moe_inter)
        cfg.update({"num_attention_heads": n_heads, "head_dim": HEAD_DIM, "qk_rope_head_dim": 12,
                    "index_head_dim": 32, "index_n_heads": 3, "index_topk": 4, "o_groups": o_groups,
                    "o_lora_rank": o_lora_rank, "q_lora_rank": 96, "num_experts_per_tok": 2,
                    "compress_ratios": ratios + [0] * mtc.N_MTP,
                    "dspark_target_layer_ids": [3, 4, 5], "dspark_markov_rank": 24})
        return cfg

    mtc.make_config = make_config


def convert(ck: Path, out: Path, *extra: str):
    r = subprocess.run([sys.executable, "-I", str(ROOT / "convert_hf_to_gguf.py"), str(ck), "--outfile", str(out), *extra],
                       capture_output=True, text=True, cwd=ROOT)
    if r.returncode != 0:
        raise RuntimeError(f"convert failed:\n{r.stdout[-2000:]}\n{r.stderr[-4000:]}")


def rewrite(src: Path, dst: Path, victim: str, replacement: "np.ndarray | None"):
    """Copy a GGUF, dropping `victim` (replacement None) or replacing it with an F32 array."""
    rd = gguf.GGUFReader(str(src))
    arch = rd.fields["general.architecture"].contents()
    w = gguf.GGUFWriter(str(dst), arch)
    for name, f in rd.fields.items():
        if name.startswith("GGUF.") or name == "general.architecture":
            continue
        t = f.types[0]
        if t == gguf.GGUFValueType.ARRAY:
            w.add_array(name, f.contents())
        else:
            w.add_key_value(name, f.contents(), t)
    n = 0
    for t in rd.tensors:
        if t.name == victim:
            n += 1
            if replacement is not None:
                w.add_tensor(t.name, replacement)
            continue
        w.add_tensor(t.name, np.asarray(t.data), raw_dtype=t.tensor_type)
    assert n == 1, victim
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def drop_key(src: Path, dst: Path, key: str):
    """Copy a GGUF without one metadata key (tensors byte for byte)."""
    rd = gguf.GGUFReader(str(src))
    arch = rd.fields["general.architecture"].contents()
    w = gguf.GGUFWriter(str(dst), arch)
    n = 0
    for name, f in rd.fields.items():
        if name.startswith("GGUF.") or name == "general.architecture":
            continue
        if name == key:
            n += 1
            continue
        t = f.types[0]
        if t == gguf.GGUFValueType.ARRAY:
            w.add_array(name, f.contents())
        else:
            w.add_key_value(name, f.contents(), t)
    assert n == 1, key
    for t in rd.tensors:
        w.add_tensor(t.name, np.asarray(t.data), raw_dtype=t.tensor_type)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def set_key(src: Path, dst: Path, key: str, value):
    """Copy a GGUF with one metadata key replaced (array keys take a list of ints, scalar keys an int; the value type is kept)."""
    rd = gguf.GGUFReader(str(src))
    arch = rd.fields["general.architecture"].contents()
    w = gguf.GGUFWriter(str(dst), arch)
    n = 0
    for name, f in rd.fields.items():
        if name.startswith("GGUF.") or name == "general.architecture":
            continue
        t = f.types[0]
        if name == key:
            n += 1
            if t == gguf.GGUFValueType.ARRAY:
                w.add_array(name, list(value))
            else:
                w.add_key_value(name, value, t)
            continue
        if t == gguf.GGUFValueType.ARRAY:
            w.add_array(name, f.contents())
        else:
            w.add_key_value(name, f.contents(), t)
    assert n == 1, key
    for t in rd.tensors:
        w.add_tensor(t.name, np.asarray(t.data), raw_dtype=t.tensor_type)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def drop_tensor(src: Path, dst: Path, victim: str):
    rewrite(src, dst, victim, None)


def add_tensor(src: Path, dst: Path, name: str, data: "np.ndarray"):
    """Copy a GGUF and append one more F32 tensor."""
    rd = gguf.GGUFReader(str(src))
    arch = rd.fields["general.architecture"].contents()
    w = gguf.GGUFWriter(str(dst), arch)
    for fname, f in rd.fields.items():
        if fname.startswith("GGUF.") or fname == "general.architecture":
            continue
        t = f.types[0]
        if t == gguf.GGUFValueType.ARRAY:
            w.add_array(fname, f.contents())
        else:
            w.add_key_value(fname, f.contents(), t)
    for t in rd.tensors:
        w.add_tensor(t.name, np.asarray(t.data), raw_dtype=t.tensor_type)
    w.add_tensor(name, data)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def rd_mtp_f32(out_dir: Path):
    return gguf.GGUFReader(str(out_dir / "dsv4-tiny-mtp-f32.gguf"))


def main():
    args = sys.argv[1:]
    out_dir = Path(args[0])
    extra = args[1:]
    out_dir.mkdir(parents=True, exist_ok=True)
    configure()
    with tempfile.TemporaryDirectory() as td:
        ck = Path(td) / "ck"
        mtc.make_checkpoint(ck, hidden=HIDDEN, vocab=VOCAB, n_experts=N_EXPERTS, moe_inter=96)
        base = out_dir / "dsv4-tiny.gguf"
        mtp = out_dir / "dsv4-tiny-mtp.gguf"
        f32 = out_dir / "dsv4-tiny-f32.gguf"
        convert(ck, f32, "--outtype", "f32", *extra)    # control: every dense weight exact, only the MXFP4 experts quantize
        convert(ck, base, "--outtype", "q8_0", *extra)
        convert(ck, out_dir / "dsv4-tiny-mtp-f32.gguf", "--outtype", "f32", "--include-mtp", *extra)   # exact dense weights + DSpark stages: the draft / speculative tests
        convert(ck, mtp, "--outtype", "q8_0", "--include-mtp", *extra)
        convert(ck, out_dir / "dsv4-tiny-stages-f32.gguf", "--outtype", "f32", "--mtp-only", *extra)   # the stage-only draft GGUF (+ embed / head), exact dense weights
        convert(ck, out_dir / "dsv4-tiny-stages.gguf", "--outtype", "q8_0", "--mtp-only", *extra)
        convert(ck, out_dir / "dsv4-tiny-sub-f32.gguf", "--outtype", "f32", "--layers", SUBSET, *extra)
        convert(ck, out_dir / "dsv4-tiny-sub.gguf", "--outtype", "q8_0", "--layers", SUBSET, *extra)
        convert(ck, out_dir / "dsv4-tiny-sub-mtp.gguf", "--outtype", "q8_0", "--layers", "3-5", "--include-mtp", *extra)
        convert(ck, out_dir / "dsv4-tiny-f16.gguf", "--outtype", "f16", *extra)    # the runbook's control build: F16 attention / embedding / head, small modules F32
        convert(ck, out_dir / "dsv4-tiny-small-f16.gguf", "--outtype", "f32", "--small-dtype", "f16", *extra)
        convert(ck, out_dir / "dsv4-tiny-small-q8.gguf", "--outtype", "f32", "--small-dtype", "q8_0", *extra)
        # test_f16_small_matches_f32_storage (test-deepseek4-model-graph): the SAME tiny checkpoint (bf16-valued small matrices) with the replicated small matrices stored F16 and F32,
        # both through the converter's --small-dtype (f32 is the default; the F32 build equals dsv4-tiny-f32.gguf).
        convert(ck, out_dir / "dsv4-tiny-bf16small-f16.gguf", "--outtype", "f32", "--small-dtype", "f16", *extra)
        convert(ck, out_dir / "dsv4-tiny-f32-bf16small.gguf", "--outtype", "f32", "--small-dtype", "f32", *extra)
    # the TP model: 16 heads, 8 o-groups (3 / 3 / 2 groups on 3 ranks), expert ff 160 (uneven ff slices)
    configure(n_heads=16, o_groups=8, moe_inter=160, o_lora_rank=64)   # o_lora_rank 64: a rank's wo_b slice (2-3 groups) stays a multiple of the Q8_0 block of 32
    with tempfile.TemporaryDirectory() as td:
        ck = Path(td) / "ck"
        mtc.make_checkpoint(ck, hidden=HIDDEN, vocab=VOCAB, n_experts=N_EXPERTS, moe_inter=160)
        convert(ck, out_dir / "dsv4-tiny-g8-f32.gguf", "--outtype", "f32", *extra)
        convert(ck, out_dir / "dsv4-tiny-g8.gguf", "--outtype", "q8_0", *extra)
    configure(layers=(L43_RATIOS, L43_HASH_LAYERS))
    with tempfile.TemporaryDirectory() as td:
        ck = Path(td) / "ck"
        mtc.make_checkpoint(ck, hidden=HIDDEN, vocab=VOCAB, n_experts=N_EXPERTS, moe_inter=96)
        convert(ck, out_dir / "dsv4-tiny-l43.gguf", "--outtype", "q8_0", *extra)
    configure()
    drop_tensor(base, out_dir / "dsv4-tiny-nosink.gguf", "blk.3.attn_sink.weight")
    rng = np.random.default_rng(0)
    # strict DSpark stage validation: every variant below must be REJECTED by the loader, naming the culprit (tests/test-deepseek4-model.cpp 3b).
    # ggml ne = reversed numpy shape; extras are written as F32 (the loader checks shapes, not types)
    rnd = lambda *shape: (rng.standard_normal(shape) * 0.02).astype(np.float32)
    rank = 24
    rewrite(mtp, out_dir / "dsv4-tiny-mtp-narrowproj.gguf", "blk.6.dspark.main_proj.weight", rnd(HIDDEN, 2 * HIDDEN))     # the old provisional [2 * hidden -> hidden]
    rewrite(mtp, out_dir / "dsv4-tiny-mtp-widemarkov.gguf", "blk.8.dspark.markov_w1.weight", rnd(VOCAB, rank + 8))
    rewrite(mtp, out_dir / "dsv4-tiny-mtp-markov2.gguf", "blk.8.dspark.markov_w2.weight", rnd(rank, VOCAB))             # transposed
    rewrite(mtp, out_dir / "dsv4-tiny-mtp-conf.gguf", "blk.8.dspark.confidence_proj.weight", rnd(1, HIDDEN))             # the old provisional [1, hidden]
    drop_tensor(mtp, out_dir / "dsv4-tiny-mtp-noconf.gguf", "blk.8.dspark.confidence_proj.weight")
    drop_tensor(mtp, out_dir / "dsv4-tiny-mtp-noproj.gguf", "blk.6.dspark.main_proj.weight")
    drop_tensor(mtp, out_dir / "dsv4-tiny-mtp-nomarkov.gguf", "blk.8.dspark.markov_w2.weight")
    rewrite(mtp, out_dir / "dsv4-tiny-mtp-stageq.gguf", "blk.7.attn_q_a.weight", rnd(96 + 8, HIDDEN))                    # a stage BLOCK tensor, wrong rows
    # stage-only loader negatives (Task 16C): each must be REJECTED naming the culprit
    st = out_dir / "dsv4-tiny-stages.gguf"
    drop_tensor(st, out_dir / "dsv4-tiny-stages-nomarkov.gguf", "blk.8.dspark.markov_w2.weight")
    drop_tensor(st, out_dir / "dsv4-tiny-stages-noembed.gguf", "token_embd.weight")
    drop_tensor(st, out_dir / "dsv4-tiny-stages-nohead.gguf", "output.weight")
    drop_tensor(st, out_dir / "dsv4-tiny-stages-noq.gguf", "blk.7.attn_q_a.weight")
    lay = np.asarray(next(t for t in rd_mtp_f32(out_dir).tensors if t.name == "blk.0.attn_norm.weight").data).astype(np.float32).copy()
    add_tensor(st, out_dir / "dsv4-tiny-stages-mainlayer.gguf", "blk.0.attn_norm.weight", lay)      # a main layer tensor in a dspark.only file
    drop_key(st, out_dir / "dsv4-tiny-stages-noflag.gguf", "deepseek4.dspark.only")                 # the same file without the flag: the main layers are missing
    set_key(st, out_dir / "dsv4-tiny-stages-targetoob.gguf", "deepseek4.dspark.target_layer_ids", [4, 5, 6])   # target 6 is not a main layer (block_count 6)
    # an extra on the wrong stage: blk.7 (a middle stage) also carries a norm
    rd_mtp = gguf.GGUFReader(str(mtp))
    nrm = np.asarray(next(t for t in rd_mtp.tensors if t.name == "blk.8.dspark.norm.weight").data).astype(np.float32).copy()
    add_tensor(mtp, out_dir / "dsv4-tiny-mtp-midnorm.gguf", "blk.7.dspark.norm.weight", nrm)
    set_key_drop = lambda dst, key: drop_key(mtp, out_dir / dst, key)
    set_key_drop("dsv4-tiny-mtp-nobs.gguf", "deepseek4.dspark.block_size")
    set_key_drop("dsv4-tiny-mtp-notargets.gguf", "deepseek4.dspark.target_layer_ids")
    set_key_drop("dsv4-tiny-mtp-norank.gguf", "deepseek4.dspark.markov_rank")
    set_key(mtp, out_dir / "dsv4-tiny-mtp-targetoob.gguf", "deepseek4.dspark.target_layer_ids", [4, 5, 6])
    set_key(mtp, out_dir / "dsv4-tiny-mtp-noiseoob.gguf", "deepseek4.dspark.noise_token_id", VOCAB)
    ratios = list(rd_mtp.fields["deepseek4.compress_ratios"].contents())
    ratios[7] = 4
    set_key(mtp, out_dir / "dsv4-tiny-mtp-ratio4.gguf", "deepseek4.compress_ratios", ratios)
    # attn_o_a stored as ggml {144, 192} (transposed) instead of {192, 144}
    rewrite(base, out_dir / "dsv4-tiny-badshape.gguf", "blk.0.attn_o_a.weight",
            (rng.standard_normal((192, 144)) * 0.02).astype(np.float32))
    # no YaRN factor: compressed layers would silently run without YaRN; the loader must refuse the file
    drop_key(base, out_dir / "dsv4-tiny-noyarn.gguf", "deepseek4.rope.scaling.factor")
    # no expert_weights_norm: the loader must name the key (a default of "false" would silently drop the top-k renormalisation)
    drop_key(base, out_dir / "dsv4-tiny-nonorm.gguf", "deepseek4.expert_weights_norm")
    for p in (base, f32, mtp, out_dir / "dsv4-tiny-nosink.gguf", out_dir / "dsv4-tiny-badshape.gguf",
              out_dir / "dsv4-tiny-noyarn.gguf", out_dir / "dsv4-tiny-nonorm.gguf"):
        print(p)


if __name__ == "__main__":
    main()
