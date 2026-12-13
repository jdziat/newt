"""LittleBit GLM-5.3-Flash (`glm-dsa`) expert-stack conversion & repack tests (scripts/littlebit/glm53_moe.py).

No model weights: builds tiny synthetic `glm-dsa` GGUFs (leading dense block + sparse MoE blocks, shared experts,
mHC hyper-connection tensors, attention) and verifies:
  1. `convert` factors only routed expert stacks (`ffn_{gate,up,down}_exps.weight`), preserving leading dense MLPs,
     shared experts, mHC, routers, and attention verbatim.
  2. `repack` splits fused `gate_up` into `ffn_gate_exps` + `ffn_up_exps` for both 2-path (`pri+res`) and 1-path
     (`pri` only) trained artifacts, preserving mixed per-layer ranks.
  3. `--dense-type` quantizes eligible 2D dense projections while leaving mHC, norms, routers, and LittleBit stacks alone.

Run: PYTHONPATH=gguf-py python3 -m pytest tests/test_glm53_littlebit_convert.py -q
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np
import pytest

pytest.importorskip("gguf")
import gguf  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "littlebit"))
sys.path.insert(0, str(ROOT / "scripts"))
import glm53_moe  # noqa: E402


N_EXPERT = 4
D_OUT, D_IN = 64, 64


def _write_tiny_glm_teacher(path, n_sparse=2, n_exp=N_EXPERT, d_ff=32, d_in=64):
    w = gguf.GGUFWriter(str(path), "glm-dsa")
    w.add_name("GLM-5.3-tiny-lb-test")
    rng = np.random.default_rng(0)
    # Block 0: leading dense MLP (must stay dense)
    w.add_tensor("blk.0.ffn_gate.weight", rng.standard_normal((d_ff * 2, d_in)).astype(np.float32))
    w.add_tensor("blk.0.ffn_up.weight", rng.standard_normal((d_ff * 2, d_in)).astype(np.float32))
    w.add_tensor("blk.0.ffn_down.weight", rng.standard_normal((d_in, d_ff * 2)).astype(np.float32))
    w.add_tensor("blk.0.hc_attn_fn", rng.standard_normal((24, d_in * 4)).astype(np.float32))
    w.add_tensor("blk.0.attn_norm.weight", np.ones((d_in,), dtype=np.float32))
    # Blocks 1..n_sparse: sparse MoE layers
    for b in range(1, 1 + n_sparse):
        w.add_tensor(f"blk.{b}.ffn_gate_exps.weight", rng.standard_normal((n_exp, d_ff, d_in)).astype(np.float32))
        w.add_tensor(f"blk.{b}.ffn_up_exps.weight", rng.standard_normal((n_exp, d_ff, d_in)).astype(np.float32))
        w.add_tensor(f"blk.{b}.ffn_down_exps.weight", rng.standard_normal((n_exp, d_in, d_ff)).astype(np.float32))
        w.add_tensor(f"blk.{b}.ffn_gate_shexp.weight", rng.standard_normal((d_ff, d_in)).astype(np.float32))
        w.add_tensor(f"blk.{b}.ffn_gate_inp.weight", rng.standard_normal((n_exp, d_in)).astype(np.float32))
        w.add_tensor(f"blk.{b}.attn_q.weight", rng.standard_normal((d_in, d_in)).astype(np.float32))
        w.add_tensor(f"blk.{b}.hc_ffn_fn", rng.standard_normal((24, d_in * 4)).astype(np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def _write_tiny_artifact(path, layers_ranks, n_exp=N_EXPERT, d_ff=32, d_in=64, paths=("pri", "res")):
    """layers_ranks: {layer_idx: (r_gu, r_dn)}."""
    from safetensors.numpy import save_file

    rng = np.random.default_rng(7)
    tens, stacks = {}, {}
    for L, (r_gu, r_dn) in layers_ranks.items():
        for kind, do, di, r in (("gate_up", 2 * d_ff, d_in, r_gu), ("down", d_in, d_ff, r_dn)):
            rb = math.ceil(r / 8)
            name = f"model.language_model.layers.{L}.mlp.experts.{kind}"
            stacks[name] = {"rank": r, "d_out": do, "d_in": di, "experts": n_exp, "paths": list(paths)}
            for p in paths:
                tens[f"{name}.{p}.u_bits"] = rng.integers(0, 256, (n_exp, do, rb), dtype=np.uint8)
                tens[f"{name}.{p}.v_bits"] = rng.integers(0, 256, (n_exp, di, rb), dtype=np.uint8)
                tens[f"{name}.{p}.h"] = rng.standard_normal((n_exp, do)).astype(np.float16)
                tens[f"{name}.{p}.g"] = rng.standard_normal((n_exp, di)).astype(np.float16)
                tens[f"{name}.{p}.l"] = rng.standard_normal((n_exp, r)).astype(np.float16)
    save_file(tens, str(path), metadata={"stacks": json.dumps(stacks), "format": "lb-inkling-experts-v1"})


def test_convert_factors_only_routed_experts(tmp_path):
    src = tmp_path / "glm-f32.gguf"
    out = tmp_path / "glm-lb.gguf"
    _write_tiny_glm_teacher(src, n_sparse=2)

    st = glm53_moe.convert(str(src), str(out), bpw=2.0, residual=True)
    assert st["n_stacks"] == 6  # 2 sparse layers x 3 stacks

    r = gguf.GGUFReader(str(out))
    names = {t.name for t in r.tensors}
    # Leading dense MLP, shared experts, routers, mHC, norms untouched
    assert "blk.0.ffn_gate.weight" in names
    assert "blk.0.hc_attn_fn" in names
    assert "blk.1.ffn_gate_shexp.weight" in names
    assert "blk.1.ffn_gate_inp.weight" in names
    assert "blk.1.hc_ffn_fn" in names
    assert not any("shexp" in n and ".lb." in n for n in names)
    for b in (1, 2):
        for kind in ("gate", "up", "down"):
            assert f"blk.{b}.ffn_{kind}_exps.weight" not in names
            for leaf in ("u_sign", "v_sign", "h", "g", "l"):
                assert f"blk.{b}.ffn_{kind}_exps.weight.lb.{leaf}" in names
                assert f"blk.{b}.ffn_{kind}_exps.weight.lb_res.{leaf}" in names


def test_repack_mixed_ranks_dual_path(tmp_path):
    art = tmp_path / "artifact.safetensors"
    teacher = tmp_path / "teacher.gguf"
    out = tmp_path / "lb.gguf"
    _write_tiny_glm_teacher(teacher, n_sparse=2)
    _write_tiny_artifact(art, layers_ranks={1: (24, 16), 2: (16, 8)}, paths=("pri", "res"))

    st = glm53_moe.repack(str(art), str(teacher), str(out))
    assert st["layers"] == 2

    r = gguf.GGUFReader(str(out))
    names = {t.name for t in r.tensors}
    assert "blk.0.ffn_gate.weight" in names
    assert "blk.1.ffn_gate_exps.weight" not in names
    assert "blk.1.ffn_gate_exps.weight.lb.u_sign" in names
    assert "blk.1.ffn_up_exps.weight.lb.u_sign" in names
    assert "blk.1.ffn_down_exps.weight.lb_res.l" in names
    # Verify mixed per-layer ranks preserved
    assert int(r.get_field("littlebit.blk.1.ffn_gate_exps.weight.rank").contents()) == 24
    assert int(r.get_field("littlebit.blk.2.ffn_gate_exps.weight.rank").contents()) == 16
    assert int(r.get_field("littlebit.blk.1.ffn_down_exps.weight.rank").contents()) == 16
    assert int(r.get_field("littlebit.blk.2.ffn_down_exps.weight.rank").contents()) == 8


def test_repack_single_path_and_dense_quant(tmp_path):
    art = tmp_path / "artifact_1p.safetensors"
    teacher = tmp_path / "teacher.gguf"
    out = tmp_path / "lb_1p.gguf"
    _write_tiny_glm_teacher(teacher, n_sparse=1)
    _write_tiny_artifact(art, layers_ranks={1: (32, 24)}, paths=("pri",))

    st = glm53_moe.repack(str(art), str(teacher), str(out), dense_type="q8_0")
    assert st["layers"] == 1

    r = gguf.GGUFReader(str(out))
    names = {t.name for t in r.tensors}
    assert not any(".lb_res." in n for n in names)
    assert bool(r.get_field("littlebit.residual").contents()) is False
    by_name = {t.name: t for t in r.tensors}
    # Eligible 2D dense projections quantized to Q8_0
    assert int(by_name["blk.0.ffn_gate.weight"].tensor_type) == int(gguf.GGMLQuantizationType.Q8_0)
    assert int(by_name["blk.1.attn_q.weight"].tensor_type) == int(gguf.GGMLQuantizationType.Q8_0)
    # mHC, router, norms stayed F32
    assert int(by_name["blk.0.hc_attn_fn"].tensor_type) == int(gguf.GGMLQuantizationType.F32)
    assert int(by_name["blk.1.ffn_gate_inp.weight"].tensor_type) == int(gguf.GGMLQuantizationType.F32)
    assert int(by_name["blk.0.attn_norm.weight"].tensor_type) == int(gguf.GGMLQuantizationType.F32)
