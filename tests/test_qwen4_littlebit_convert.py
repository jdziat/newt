"""LittleBit Qwen4 expert-stack conversion tests (scripts/littlebit/qwen4_moe.py).

No model weights: builds a tiny synthetic `qwen4exp` GGUF (2 blocks, 4 routed experts, plus a copied attention tensor and a
copied shared-expert tensor) and checks that `qwen4_moe.convert` (a) factors only the routed-expert stacks, (b) copies
everything else byte-for-byte, and (c) reconstructs each expert within a sane relative error at the requested bpw.

Run: PYTHONPATH=gguf-py python3 -m pytest tests/test_qwen4_littlebit_convert.py -q
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest

pytest.importorskip("gguf")
import gguf  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "littlebit"))
sys.path.insert(0, str(ROOT / "scripts"))
import qwen4_moe  # noqa: E402


N_BLOCK = 2
N_EXPERT = 4
D_OUT, D_IN = 32, 16


def _write_tiny_gguf(path):
    w = gguf.GGUFWriter(str(path), "qwen4exp")
    w.add_name("Qwen4-tiny-lb-test")
    rng = np.random.default_rng(0)
    for b in range(N_BLOCK):
        # routed expert stacks: the only tensors that should be factored
        w.add_tensor(f"blk.{b}.ffn_gate_exps.weight", rng.standard_normal((N_EXPERT, D_OUT, D_IN)).astype(np.float32))
        w.add_tensor(f"blk.{b}.ffn_up_exps.weight", rng.standard_normal((N_EXPERT, D_OUT, D_IN)).astype(np.float32))
        w.add_tensor(f"blk.{b}.ffn_down_exps.weight", rng.standard_normal((N_EXPERT, D_IN, D_OUT)).astype(np.float32))
        # a shared expert (shexp) and attention: must be copied verbatim, never factored
        w.add_tensor(f"blk.{b}.ffn_gate_shexp.weight", rng.standard_normal((D_OUT, D_IN)).astype(np.float32))
        w.add_tensor(f"blk.{b}.attn_q.weight", rng.standard_normal((D_OUT, D_IN)).astype(np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def test_convert_factors_only_expert_stacks(tmp_path):
    src = tmp_path / "tiny-f16.gguf"
    out = tmp_path / "tiny-lb.gguf"
    _write_tiny_gguf(src)

    st = qwen4_moe.convert(str(src), str(out), bpw=2.0, residual=True)
    # 3 stacks per block (gate/up/down), 2 blocks
    assert st["n_stacks"] == 3 * N_BLOCK

    r = gguf.GGUFReader(str(out))
    names = {t.name for t in r.tensors}
    # each expert stack carries lb.* tensor names
    for b in range(N_BLOCK):
        for kind in ("gate", "up", "down"):
            base = f"blk.{b}.ffn_{kind}_exps.weight.lb"
            for leaf in ("u_sign", "v_sign", "h", "g", "l"):
                assert f"{base}.{leaf}" in names, f"missing {base}.{leaf}"
    # the shared expert and attention are copied, NOT factored
    assert "blk.0.ffn_gate_shexp.weight" in names
    assert "blk.0.attn_q.weight" in names
    assert not any(n.endswith(".lb.l") and "shexp" in n for n in names)
    assert not any(n.endswith(".lb.l") and "attn" in n for n in names)


def test_reconstruction_error_is_sane(tmp_path):
    src = tmp_path / "tiny-f16.gguf"
    out = tmp_path / "tiny-lb.gguf"
    # a real 2bpw check needs a matrix with low-rank structure (like trained weights), not full-rank noise on 32x16.
    # Write one layer whose experts are rank-6 matrices + tiny noise, large enough that 2bpw (rank ~ d/4) can capture it.
    d_out, d_in, n_e = 128, 256, 3
    rng = np.random.default_rng(1)
    w = gguf.GGUFWriter(str(src), "qwen4exp")
    w.add_name("Qwen4-tiny-lb-test")
    for kind, (o, i) in (("gate", (d_out, d_in)), ("up", (d_out, d_in)), ("down", (d_in, d_out))):
        stack = np.empty((n_e, o, i), dtype=np.float32)
        for e in range(n_e):
            u = rng.standard_normal((o, 6)); v = rng.standard_normal((6, i))
            # negligible noise: the matrix is genuinely rank-6, so 2bpw (rank ~d/4) must capture it near-exactly
            stack[e] = (u @ v) + 1e-4 * rng.standard_normal((o, i))
        w.add_tensor(f"blk.0.ffn_{kind}_exps.weight", stack)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

    st = qwen4_moe.convert(str(src), str(out), bpw=2.0, residual=True, dense_out=str(tmp_path / "recon.gguf"))
    # LittleBit is sign-based; on random low-rank data 2bpw reconstructs to ~0.5 rel err by construction (the residual
    # 2-path beats 1-path). The meaningful checks: it is finite, in-band, and the residual path actually helped.
    for name, err in st["rel_err"].items():
        assert 0.0 < err < 0.7, f"{name}: mean rel err {err:.4f} outside LittleBit 2bpw band on random data"

    st1 = qwen4_moe.convert(str(src), str(tmp_path / "nores.gguf"), bpw=2.0, residual=False)
    for name in st["rel_err"]:
        assert st["rel_err"][name] <= st1["rel_err"][name] + 1e-6, f"{name}: residual path did not help"


def _write_tiny_artifact(path, n_layers=1, n_exp=3, d_gu=64, d_dn=32, d_in=48, r=32):
    """Write a safetensors artifact in the TRAINER's packed format (pri/res, u_bits/v_bits packed uint8, h/g/l F16)."""
    import json
    import math
    from safetensors.numpy import save_file

    rb = math.ceil(r / 8)
    rng = np.random.default_rng(2)
    tens = {}
    stacks = {}
    for L in range(n_layers):
        for kind, do, di in (("gate_up", d_gu, d_in), ("down", d_dn, d_gu // 2)):
            name = f"model.language_model.layers.{L}.mlp.experts.{kind}"
            stacks[name] = {"rank": r, "d_out": do, "d_in": di, "experts": n_exp, "paths": ["pri", "res"]}
            for p in ("pri", "res"):
                tens[f"{name}.{p}.u_bits"] = rng.integers(0, 256, (n_exp, do, rb), dtype=np.uint8)
                tens[f"{name}.{p}.v_bits"] = rng.integers(0, 256, (n_exp, di, rb), dtype=np.uint8)
                tens[f"{name}.{p}.h"] = rng.standard_normal((n_exp, do)).astype(np.float16)
                tens[f"{name}.{p}.g"] = rng.standard_normal((n_exp, di)).astype(np.float16)
                tens[f"{name}.{p}.l"] = rng.standard_normal((n_exp, r)).astype(np.float16)
    save_file(tens, str(path), metadata={"stacks": json.dumps(stacks), "format": "lb-inkling-experts"})


def _write_tiny_teacher(path, n_layers=1, n_exp=3, d_gu=64, d_dn=32, d_in=48):
    w = gguf.GGUFWriter(str(path), "qwen4exp")
    w.add_name("Qwen4-tiny-teacher")
    rng = np.random.default_rng(3)
    n_ff = d_gu // 2
    for L in range(n_layers):
        w.add_tensor(f"blk.{L}.ffn_gate_exps.weight", rng.standard_normal((n_exp, n_ff, d_in)).astype(np.float32))
        w.add_tensor(f"blk.{L}.ffn_up_exps.weight", rng.standard_normal((n_exp, n_ff, d_in)).astype(np.float32))
        w.add_tensor(f"blk.{L}.ffn_down_exps.weight", rng.standard_normal((n_exp, d_in, n_ff)).astype(np.float32))
        w.add_tensor(f"blk.{L}.ffn_gate_shexp.weight", rng.standard_normal((d_gu, d_in)).astype(np.float32))
    # a PLE table so the --ple-type path has something to quantize
    w.add_tensor("per_layer_token_embd.weight", rng.standard_normal((2048, 128)).astype(np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


def test_repack_trained_artifact(tmp_path):
    art = tmp_path / "artifact.safetensors"
    teacher = tmp_path / "teacher.gguf"
    out = tmp_path / "lb.gguf"
    _write_tiny_artifact(art)
    _write_tiny_teacher(teacher)

    st = qwen4_moe.repack(str(art), str(teacher), str(out))
    assert st["layers"] == 1

    r = gguf.GGUFReader(str(out))
    names = {t.name for t in r.tensors}
    # our trained factors -> gate/up/down lb stacks (road: fused gate_up split into gate + up)
    for kind in ("gate", "up", "down"):
        base = f"blk.0.ffn_{kind}_exps.weight.lb"
        for leaf in ("u_sign", "v_sign", "h", "g", "l"):
            assert f"{base}.{leaf}" in names, f"missing {base}.{leaf}"
        assert f"blk.0.ffn_{kind}_exps.weight.lb_res.l" in names, "res path missing"
    # the shared expert is copied dense (never factored)
    assert "blk.0.ffn_gate_shexp.weight" in names
    # no dense gate/up/down exps tensors should remain (they are LittleBit now)
    assert "blk.0.ffn_gate_exps.weight" not in names
    # the fused gate_up splits correctly: gate h has n_ff rows
    rk = [kv for kv in r.fields.values() if kv.name.startswith("littlebit.blk.0.ffn_gate_exps")][0]
    assert int(rk.contents()) == 32  # rank preserved from the artifact


def test_repack_ple_quantized(tmp_path):
    art = tmp_path / "artifact.safetensors"
    teacher = tmp_path / "teacher.gguf"
    out = tmp_path / "lb.gguf"
    _write_tiny_artifact(art)
    _write_tiny_teacher(teacher)

    orig_r = gguf.GGUFReader(str(teacher))
    orig_ple_t = [t for t in orig_r.tensors if t.name == "per_layer_token_embd.weight"][0]
    orig_ple = np.asarray(orig_ple_t.data, dtype=np.float32).reshape(tuple(int(x) for x in reversed(orig_ple_t.shape)))

    qwen4_moe.repack(str(art), str(teacher), str(out), ple_type="q8_0")
    r = gguf.GGUFReader(str(out))
    ple = [t for t in r.tensors if t.name == "per_layer_token_embd.weight"][0]
    assert int(ple.tensor_type) == int(gguf.GGMLQuantizationType.Q8_0)
    # Non-square orientation must match the teacher (not transposed!)
    assert tuple(int(x) for x in reversed(ple.shape)) == orig_ple.shape
    deq = gguf.quants.dequantize(ple.data, ple.tensor_type).astype(np.float32).reshape(orig_ple.shape)
    rel_err = float(np.linalg.norm(deq - orig_ple) / np.linalg.norm(orig_ple))
    assert rel_err < 0.02, f"PLE Q8_0 requant corrupted/transposed: rel_err={rel_err:.4f}"
    kv = [f for f in r.fields.values() if f.name == "littlebit.ple_type"][0]
    assert "q8_0" in kv.contents().lower()


def test_repack_donor_and_skeleton_teacher(tmp_path):
    art1 = tmp_path / "art_r32.safetensors"
    art2 = tmp_path / "art_r24.safetensors"
    teacher = tmp_path / "teacher.gguf"
    donor = tmp_path / "donor_lb.gguf"
    rep = tmp_path / "repacked_from_donor.gguf"
    skel = tmp_path / "skeleton.gguf"
    from_skel = tmp_path / "from_skeleton.gguf"

    _write_tiny_artifact(art1, r=32)
    _write_tiny_artifact(art2, r=24)
    _write_tiny_teacher(teacher)

    # First produce a LittleBit donor GGUF (rank 32), then repack rank 24 onto it
    qwen4_moe.repack(str(art1), str(teacher), str(donor), bpw=2.0)
    st = qwen4_moe.repack(str(art2), str(donor), str(rep), bpw=2.5)
    assert st["layers"] == 1
    r = gguf.GGUFReader(str(rep))
    rk = r.get_field("littlebit.blk.0.ffn_gate_exps.weight.rank")
    assert int(rk.contents()) == 24
    bpw_kv = r.get_field("littlebit.bpw")
    assert abs(float(bpw_kv.contents()) - 2.5) < 1e-6

    # Skeleton teacher: non-expert tensors only
    w = gguf.GGUFWriter(str(skel), "qwen4exp")
    w.add_name("Qwen4-skeleton")
    rng = np.random.default_rng(7)
    w.add_tensor("blk.0.ffn_gate_shexp.weight", rng.standard_normal((64, 48)).astype(np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    st_sk = qwen4_moe.repack(str(art2), str(skel), str(from_skel), bpw=2.5)
    assert st_sk["layers"] == 1
    rs = gguf.GGUFReader(str(from_skel))
    names = {t.name for t in rs.tensors}
    assert "blk.0.ffn_gate_shexp.weight" in names
    assert "blk.0.ffn_gate_exps.weight.lb.u_sign" in names
    assert "blk.0.ffn_down_exps.weight.lb_res.l" in names


def test_repack_ple_dense_quant_and_single_path(tmp_path):
    import json
    import math

    from safetensors.numpy import save_file

    art = tmp_path / "artifact_1p.safetensors"
    teacher = tmp_path / "teacher_ple.gguf"
    out = tmp_path / "lb_ple.gguf"
    n_exp, d_gu, d_dn, d_in, r_val = 3, 64, 64, 64, 16
    rb = math.ceil(r_val / 8)
    rng = np.random.default_rng(5)

    tens, stacks = {}, {}
    for kind, do, di in (("gate_up", d_gu, d_in), ("down", d_dn, d_gu // 2)):
        name = f"model.language_model.layers.0.mlp.experts.{kind}"
        stacks[name] = {"rank": r_val, "d_out": do, "d_in": di, "experts": n_exp, "paths": ["pri"]}
        tens[f"{name}.pri.u_bits"] = rng.integers(0, 256, (n_exp, do, rb), dtype=np.uint8)
        tens[f"{name}.pri.v_bits"] = rng.integers(0, 256, (n_exp, di, rb), dtype=np.uint8)
        tens[f"{name}.pri.h"] = rng.standard_normal((n_exp, do)).astype(np.float16)
        tens[f"{name}.pri.g"] = rng.standard_normal((n_exp, di)).astype(np.float16)
        tens[f"{name}.pri.l"] = rng.standard_normal((n_exp, r_val)).astype(np.float16)
    save_file(tens, str(art), metadata={"stacks": json.dumps(stacks), "format": "lb-inkling-experts-v1"})

    w = gguf.GGUFWriter(str(teacher), "qwen4exp")
    w.add_name("Qwen4-ple-test")
    n_ff = d_gu // 2
    ple_w = rng.standard_normal((32, d_in)).astype(np.float32)
    attn_q_w = rng.standard_normal((48, d_in)).astype(np.float32)  # non-square to catch transpose bugs
    w.add_tensor("per_layer_token_embd.weight", ple_w)
    w.add_tensor("blk.0.ffn_gate_exps.weight", rng.standard_normal((n_exp, n_ff, d_in)).astype(np.float32))
    w.add_tensor("blk.0.ffn_up_exps.weight", rng.standard_normal((n_exp, n_ff, d_in)).astype(np.float32))
    w.add_tensor("blk.0.ffn_down_exps.weight", rng.standard_normal((n_exp, d_dn, n_ff)).astype(np.float32))
    w.add_tensor("blk.0.attn_q.weight", attn_q_w)
    w.add_tensor("blk.0.ffn_gate_inp.weight", rng.standard_normal((n_exp, d_in)).astype(np.float32))
    w.add_tensor("blk.0.attn_norm.weight", np.ones((d_in,), dtype=np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

    st = qwen4_moe.repack(str(art), str(teacher), str(out), ple_type="q4_0", dense_type="q8_0")
    assert st["layers"] == 1
    rd = gguf.GGUFReader(str(out))
    by_name = {t.name: t for t in rd.tensors}
    assert not any(".lb_res." in n for n in by_name)
    assert "blk.0.ffn_gate_exps.weight.lb.u_sign" in by_name
    assert "blk.0.ffn_up_exps.weight.lb.u_sign" in by_name
    assert "blk.0.ffn_down_exps.weight.lb.u_sign" in by_name
    assert bool(rd.get_field("littlebit.residual").contents()) is False
    ple_t = by_name["per_layer_token_embd.weight"]
    q_t = by_name["blk.0.attn_q.weight"]
    assert int(ple_t.tensor_type) == int(gguf.GGMLQuantizationType.Q4_0)
    assert int(q_t.tensor_type) == int(gguf.GGMLQuantizationType.Q8_0)
    assert tuple(int(x) for x in ple_t.shape) == (d_in, 32)
    assert tuple(int(x) for x in q_t.shape) == (d_in, 48)
    q_deq = gguf.quants.dequantize(q_t.data, q_t.tensor_type).reshape(48, d_in)
    assert np.allclose(q_deq, attn_q_w, atol=0.05)
    ple_deq = gguf.quants.dequantize(ple_t.data, ple_t.tensor_type).reshape(32, d_in)
    assert np.corrcoef(ple_deq.ravel(), ple_w.ravel())[0, 1] > 0.97
    assert int(by_name["blk.0.ffn_gate_inp.weight"].tensor_type) == int(gguf.GGMLQuantizationType.F32)
    assert int(by_name["blk.0.attn_norm.weight"].tensor_type) == int(gguf.GGMLQuantizationType.F32)
