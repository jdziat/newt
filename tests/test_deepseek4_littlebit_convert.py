"""LittleBit DeepSeek V4 Flash (`deepseek4`) expert-stack conversion & repack tests (scripts/littlebit/deepseek4_moe.py).

No model weights: builds tiny synthetic `deepseek4` GGUFs (attention, compressor, indexer, mHC, router, tid2eid,
shared expert, DSpark, and routed expert stacks) and verifies:
  1. `convert` factors only routed expert stacks (`ffn_{gate,up,down}_exps.weight`), preserving shared experts,
     mHC, compressor, indexer, router, DSpark, and attention verbatim.
  2. `repack` splits fused `gate_up` into `ffn_gate_exps` + `ffn_up_exps` for dual-path (`pri+res`) and single-path
     (`pri`-only) artifacts, accepts `.ffn.experts.` and `.mlp.experts.` names, and preserves mixed per-layer ranks.
  3. `--dense-type` quantizes eligible 2D dense projections while leaving mHC, compressor, indexer, router, tid2eid,
     DSpark, norms, and LittleBit stacks alone.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np
import pytest

pytest.importorskip("gguf")
import gguf

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "littlebit"))
sys.path.insert(0, str(ROOT / "scripts"))
import deepseek4_moe

N_EXPERT = 4


def _write_tiny_dsv4_teacher(path, n_layers=2, n_exp=N_EXPERT, d_ff=32, d_in=64):
    w = gguf.GGUFWriter(str(path), "deepseek4")
    w.add_name("DeepSeek-V4-Flash-tiny-lb-test")
    rng = np.random.default_rng(0)
    w.add_tensor("token_embd.weight", rng.standard_normal((128, d_in)).astype(np.float32))
    w.add_tensor("output_norm.weight", np.ones((d_in,), dtype=np.float32))
    w.add_tensor("hc_head_fn", rng.standard_normal((8, d_in * 2)).astype(np.float32))
    for b in range(n_layers):
        w.add_tensor(f"blk.{b}.ffn_gate_exps.weight", rng.standard_normal((n_exp, d_ff, d_in)).astype(np.float32))
        w.add_tensor(f"blk.{b}.ffn_up_exps.weight", rng.standard_normal((n_exp, d_ff, d_in)).astype(np.float32))
        w.add_tensor(f"blk.{b}.ffn_down_exps.weight", rng.standard_normal((n_exp, d_in, d_ff)).astype(np.float32))
        w.add_tensor(f"blk.{b}.ffn_gate_shexp.weight", rng.standard_normal((d_ff, d_in)).astype(np.float32))
        w.add_tensor(f"blk.{b}.ffn_gate_inp.weight", rng.standard_normal((n_exp, d_in)).astype(np.float32))
        w.add_tensor(f"blk.{b}.ffn_gate_tid2eid.weight", np.arange(n_exp, dtype=np.int32))
        w.add_tensor(f"blk.{b}.attn_q_b.weight", rng.standard_normal((d_in, d_in)).astype(np.float32))
        w.add_tensor(f"blk.{b}.compressor.wkv.weight", rng.standard_normal((d_in, d_in)).astype(np.float32))
        w.add_tensor(f"blk.{b}.indexer.wk.weight", rng.standard_normal((d_in, d_in)).astype(np.float32))
        w.add_tensor(f"blk.{b}.hc_ffn_fn", rng.standard_normal((8, d_in * 2)).astype(np.float32))
        w.add_tensor(f"blk.{b}.attn_norm.weight", np.ones((d_in,), dtype=np.float32))
    w.add_tensor(f"blk.{n_layers}.dspark.main_proj.weight", rng.standard_normal((d_in, d_in)).astype(np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def _write_tiny_artifact(path, layers_ranks, n_exp=N_EXPERT, d_ff=32, d_in=64, paths=("pri", "res"),
                         block_prefix="model.layers", moe_sub="ffn"):
    from safetensors.numpy import save_file

    rng = np.random.default_rng(11)
    tens, stacks = {}, {}
    for layer, (r_gu, r_dn) in layers_ranks.items():
        for kind, do, di, r in (("gate_up", 2 * d_ff, d_in, r_gu), ("down", d_in, d_ff, r_dn)):
            rb = math.ceil(r / 8)
            name = f"{block_prefix}.{layer}.{moe_sub}.experts.{kind}"
            stacks[name] = {"rank": r, "d_out": do, "d_in": di, "experts": n_exp, "paths": list(paths)}
            for p in paths:
                tens[f"{name}.{p}.u_bits"] = rng.integers(0, 256, (n_exp, do, rb), dtype=np.uint8)
                tens[f"{name}.{p}.v_bits"] = rng.integers(0, 256, (n_exp, di, rb), dtype=np.uint8)
                tens[f"{name}.{p}.h"] = rng.standard_normal((n_exp, do)).astype(np.float16)
                tens[f"{name}.{p}.g"] = rng.standard_normal((n_exp, di)).astype(np.float16)
                tens[f"{name}.{p}.l"] = rng.standard_normal((n_exp, r)).astype(np.float16)
    save_file(tens, str(path), metadata={"stacks": json.dumps(stacks), "format": "lb-inkling-experts-v1"})


def test_convert_factors_only_routed_experts(tmp_path):
    src = tmp_path / "dsv4-f32.gguf"
    out = tmp_path / "dsv4-lb.gguf"
    _write_tiny_dsv4_teacher(src, n_layers=2)

    st = deepseek4_moe.convert(str(src), str(out), bpw=2.0, residual=True)
    assert st["n_stacks"] == 6

    r = gguf.GGUFReader(str(out))
    names = {t.name for t in r.tensors}
    assert "blk.0.ffn_gate_shexp.weight" in names
    assert "blk.0.ffn_gate_inp.weight" in names
    assert "blk.0.compressor.wkv.weight" in names
    assert "blk.0.hc_ffn_fn" in names
    assert "blk.2.dspark.main_proj.weight" in names
    assert not any("shexp" in n and ".lb." in n for n in names)
    for b in (0, 1):
        for kind in ("gate", "up", "down"):
            assert f"blk.{b}.ffn_{kind}_exps.weight" not in names
            for leaf in ("u_sign", "v_sign", "h", "g", "l"):
                assert f"blk.{b}.ffn_{kind}_exps.weight.lb.{leaf}" in names
                assert f"blk.{b}.ffn_{kind}_exps.weight.lb_res.{leaf}" in names


def test_repack_mixed_ranks_dual_path(tmp_path):
    art = tmp_path / "artifact.safetensors"
    teacher = tmp_path / "teacher.gguf"
    out = tmp_path / "lb.gguf"
    _write_tiny_dsv4_teacher(teacher, n_layers=2)
    _write_tiny_artifact(art, layers_ranks={0: (24, 16), 1: (16, 8)}, paths=("pri", "res"))

    st = deepseek4_moe.repack(str(art), str(teacher), str(out))
    assert st["layers"] == 2

    r = gguf.GGUFReader(str(out))
    assert int(r.get_field("littlebit.blk.0.ffn_gate_exps.weight.rank").contents()) == 24
    assert int(r.get_field("littlebit.blk.1.ffn_gate_exps.weight.rank").contents()) == 16
    assert int(r.get_field("littlebit.blk.0.ffn_down_exps.weight.rank").contents()) == 16
    assert int(r.get_field("littlebit.blk.1.ffn_down_exps.weight.rank").contents()) == 8


def test_repack_single_path_and_dense_quant_protects_sensitive_tensors(tmp_path):
    art = tmp_path / "artifact_1p.safetensors"
    teacher = tmp_path / "teacher.gguf"
    out = tmp_path / "lb_1p.gguf"
    _write_tiny_dsv4_teacher(teacher, n_layers=1)
    # Top-level blocks.0 without a leading dot exercises the (?:^|\.) stack regex
    _write_tiny_artifact(art, layers_ranks={0: (32, 24)}, paths=("pri",), block_prefix="blocks", moe_sub="mlp")

    src = {t.name: t for t in gguf.GGUFReader(str(teacher)).tensors}
    st = deepseek4_moe.repack(str(art), str(teacher), str(out), dense_type="q8_0")
    assert st["layers"] == 1

    r = gguf.GGUFReader(str(out))
    names = {t.name for t in r.tensors}
    assert not any(".lb_res." in n for n in names)
    assert bool(r.get_field("littlebit.residual").contents()) is False
    by_name = {t.name: t for t in r.tensors}
    # Eligible non-square 2D projections quantized to Q8_0 with exact shape and numerical fidelity
    for qname in ("blk.0.attn_q_b.weight", "blk.0.ffn_gate_shexp.weight"):
        qt = by_name[qname]
        st_src = src[qname]
        assert int(qt.tensor_type) == int(gguf.GGMLQuantizationType.Q8_0), qname
        assert tuple(int(x) for x in qt.shape) == tuple(int(x) for x in st_src.shape), qname
        np_shape = tuple(int(x) for x in reversed(st_src.shape))
        ref = gguf.quants.dequantize(st_src.data, st_src.tensor_type).astype(np.float32).reshape(np_shape)
        deq = gguf.quants.dequantize(qt.data, qt.tensor_type).reshape(np_shape)
        assert np.allclose(deq, ref, atol=0.05), qname
    # Sensitive tensors stayed untouched
    for protected in (
        "hc_head_fn",
        "blk.0.hc_ffn_fn",
        "blk.0.ffn_gate_inp.weight",
        "blk.0.compressor.wkv.weight",
        "blk.0.indexer.wk.weight",
        "blk.0.attn_norm.weight",
        "blk.1.dspark.main_proj.weight",
    ):
        assert int(by_name[protected].tensor_type) == int(gguf.GGMLQuantizationType.F32), protected
    assert int(by_name["blk.0.ffn_gate_tid2eid.weight"].tensor_type) == int(gguf.GGMLQuantizationType.I32)


def test_repack_kquant_respects_256_block_size(tmp_path):
    """K-quants (q6_k, block=256) skip 2D tensors with ne0 divisible by 32 but not 256 instead of crashing."""
    art = tmp_path / "artifact_k.safetensors"
    teacher = tmp_path / "teacher_k.gguf"
    out = tmp_path / "lb_k.gguf"
    rng = np.random.default_rng(13)
    w = gguf.GGUFWriter(str(teacher), "deepseek4")
    w.add_name("DeepSeek-V4-kquant")
    narrow = rng.standard_normal((32, 64)).astype(np.float32)   # ne0=64: %32==0 but %256!=0
    wide = rng.standard_normal((16, 256)).astype(np.float32)    # ne0=256: %256==0
    w.add_tensor("blk.0.attn_q_a.weight", narrow)
    w.add_tensor("blk.0.attn_q_b.weight", wide)
    w.add_tensor("blk.0.ffn_gate_exps.weight", rng.standard_normal((4, 48, 64)).astype(np.float32))
    w.add_tensor("blk.0.ffn_up_exps.weight", rng.standard_normal((4, 48, 64)).astype(np.float32))
    w.add_tensor("blk.0.ffn_down_exps.weight", rng.standard_normal((4, 64, 48)).astype(np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    _write_tiny_artifact(art, layers_ranks={0: (16, 16)}, paths=("pri",))

    deepseek4_moe.repack(str(art), str(teacher), str(out), dense_type="q6_k")
    by_name = {t.name: t for t in gguf.GGUFReader(str(out)).tensors}
    assert int(by_name["blk.0.attn_q_a.weight"].tensor_type) == int(gguf.GGMLQuantizationType.F32)
    qt = by_name["blk.0.attn_q_b.weight"]
    assert int(qt.tensor_type) == int(gguf.GGMLQuantizationType.Q6_K)
    assert tuple(int(x) for x in qt.shape) == (256, 16)
    deq = gguf.quants.dequantize(qt.data, qt.tensor_type).reshape(16, 256)
    assert np.allclose(deq, wide, atol=0.1)


def test_wrong_arch_refused(tmp_path):
    bad = tmp_path / "not_dsv4.gguf"
    w = gguf.GGUFWriter(str(bad), "qwen4exp")
    w.add_name("wrong")
    w.add_tensor("output_norm.weight", np.ones((64,), dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    with pytest.raises(ValueError, match="deepseek4"):
        deepseek4_moe.convert(str(bad), str(tmp_path / "out.gguf"), bpw=2.0)
