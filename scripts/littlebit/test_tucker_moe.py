#!/usr/bin/env python3
"""Unit tests for 3D (Cross-Expert) and 4D (Cross-Layer x Cross-Expert) Tucker MoE compression."""
from __future__ import annotations

import numpy as np
import torch

from tucker_moe import (
    add_tucker_3d_joint_gu_to_gguf,
    add_tucker_3d_to_gguf,
    add_tucker_4d_group_to_gguf,
    fit_tucker_3d,
    fit_tucker_3d_joint_gu,
    fit_tucker_4d,
    tucker_forward_torch,
)


def _make_correlated_moe(L: int, E: int, d_out: int, d_in: int, true_r: int = 16, seed: int = 42) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    u_out = torch.randn(d_out, true_r, generator=g) / np.sqrt(d_out)
    u_in = torch.randn(d_in, true_r, generator=g) / np.sqrt(d_in)
    base_cores = torch.randn(4, true_r, true_r, generator=g)
    layers = []
    for _l in range(L):
        mix = torch.randn(E, 4, generator=g)
        c_l = torch.einsum("ek,kij->eij", mix, base_cores)
        w_l = torch.einsum("or,erj,kj->eok", u_out, c_l, u_in)
        w_l = w_l + 0.05 * torch.randn(E, d_out, d_in, generator=g) / np.sqrt(d_in)
        w_l[0] = 2.0 * torch.randn(d_out, d_in, generator=g) / np.sqrt(d_in)
        layers.append(w_l)
    return layers


def test_tucker_3d_direct_and_factorized():
    w = _make_correlated_moe(1, 16, 128, 96, true_r=16, seed=1)[0]
    res = fit_tucker_3d(w, r_in=16, r_out=16, exclude_experts=[0], hooi_iters=3, factor_dtype="f16", fold_scale=False)
    assert res.u_in.shape == (16, 96)
    assert res.u_out.shape == (128, 16)
    assert res.core.shape == (16, 16, 16)
    assert res.u_e is None
    assert res.scale[0] == 0.0, "Excluded Super-Expert must have gate=0"
    assert res.explained_var > 0.85, f"Expected >85% explained var on correlated MoE, got {res.explained_var:.3f}"
    assert torch.allclose(res.recon + res.residual, w, atol=1e-5)

    x = torch.randn(5, 96)
    y_ref = x @ res.recon[3].T
    y_tk = tucker_forward_torch(
        x, 3, torch.from_numpy(res.u_in), torch.from_numpy(res.u_out),
        torch.from_numpy(res.core), None, torch.from_numpy(res.scale),
    )
    assert torch.allclose(y_tk, y_ref, atol=1e-4)

    # Folded scale (default): zeroed excluded expert lives in core[0] == 0, scale is all 1.0
    res_folded = fit_tucker_3d(w, r_in=16, r_out=16, exclude_experts=[0], hooi_iters=3, factor_dtype="q8_0", fold_scale=True)
    assert np.allclose(res_folded.scale, 1.0)
    assert np.allclose(res_folded.core[0], 0.0)
    assert torch.allclose(res_folded.recon[0], torch.zeros_like(res_folded.recon[0]))
    assert torch.allclose(res_folded.recon + res_folded.residual, w, atol=1e-5)
    y_ref_folded = x @ res_folded.recon[3].T
    y_tk_folded = tucker_forward_torch(
        x, 3, torch.from_numpy(res_folded.u_in), torch.from_numpy(res_folded.u_out),
        torch.from_numpy(res_folded.core), None, None,
    )
    assert torch.allclose(y_tk_folded, y_ref_folded, atol=1e-4)

    # Mode-3 factorized expert axis (r_e = 4 < 16) with folded scale into u_e
    res_f = fit_tucker_3d(w, r_in=16, r_out=16, r_e=4, exclude_experts=[0], hooi_iters=3, factor_dtype="f16", fold_scale=True)
    assert res_f.core.shape == (4, 16, 16)
    assert res_f.u_e is not None and res_f.u_e.shape == (16, 4)
    assert np.allclose(res_f.scale, 1.0)
    assert np.allclose(res_f.u_e[0], 0.0)
    assert res_f.explained_var > 0.85, f"Factorized r_e=4 explained var too low: {res_f.explained_var:.3f}"
    y_ref_f = x @ res_f.recon[5].T
    y_tk_f = tucker_forward_torch(
        x, 5, torch.from_numpy(res_f.u_in), torch.from_numpy(res_f.u_out),
        torch.from_numpy(res_f.core), torch.from_numpy(res_f.u_e), None,
    )
    assert torch.allclose(y_tk_f, y_ref_f, atol=1e-4)


def test_tucker_3d_joint_gu():
    w_gate = _make_correlated_moe(1, 12, 96, 64, true_r=12, seed=10)[0]
    w_up = _make_correlated_moe(1, 12, 96, 64, true_r=12, seed=11)[0]
    rg, ru = fit_tucker_3d_joint_gu(w_gate, w_up, r_in=16, r_out=16, exclude_experts=[0], factor_dtype="q8_0")
    assert np.array_equal(rg.u_in, ru.u_in), "Joint Gate+Up must produce bit-identical U_in"
    assert torch.allclose(rg.recon + rg.residual, w_gate, atol=1e-5)
    assert torch.allclose(ru.recon + ru.residual, w_up, atol=1e-5)


def test_tucker_4d_shared_basis_and_shared_core():
    layers = _make_correlated_moe(4, 16, 128, 96, true_r=16, seed=2)
    excl = [[0], [0], [0], [0]]

    g_res = fit_tucker_4d(layers, r_in=16, r_out=16, group_id=0, r_e=4, share_core=False, exclude_experts_by_layer=excl, fold_scale=False)
    assert g_res.shared_core is None
    assert g_res.u_in.shape == (16, 96) and g_res.u_out.shape == (128, 16)
    assert g_res.explained_var > 0.85
    for li in range(4):
        assert g_res.layer_cores[li].shape == (4, 16, 16)
        assert g_res.layer_u_e[li].shape == (16, 4)
        assert g_res.layer_scales[li][0] == 0.0
        assert torch.allclose(g_res.layer_recons[li] + g_res.layer_residuals[li], layers[li], atol=1e-5)

    g_full = fit_tucker_4d(layers, r_in=16, r_out=16, group_id=1, r_e=4, share_core=True, exclude_experts_by_layer=excl, fold_scale=True)
    assert g_full.shared_core is not None and g_full.shared_core.shape == (4, 16, 16)
    assert all(c is None for c in g_full.layer_cores)
    assert g_full.explained_var > 0.85
    x = torch.randn(3, 96)
    for li in range(4):
        assert np.allclose(g_full.layer_scales[li], 1.0)
        assert np.allclose(g_full.layer_u_e[li][0], 0.0)
        y_ref = x @ g_full.layer_recons[li][7].T
        y_tk = tucker_forward_torch(
            x, 7, torch.from_numpy(g_full.u_in), torch.from_numpy(g_full.u_out),
            torch.from_numpy(g_full.shared_core), torch.from_numpy(g_full.layer_u_e[li]), None,
        )
        assert torch.allclose(y_tk, y_ref, atol=1e-4)


def test_tucker_gguf_writer_helper():
    class _DummyWriter:
        def __init__(self):
            self.tensors = {}
            self.raw_dtypes = {}
            self.kv = {}

        def add_tensor(self, name, arr, raw_dtype=None):
            self.tensors[name] = arr.shape
            self.raw_dtypes[name] = raw_dtype

        def add_uint32(self, key, val):
            self.kv[key] = int(val)

    layers = _make_correlated_moe(2, 8, 64, 64, true_r=8, seed=3)
    w3 = _DummyWriter()
    r3 = fit_tucker_3d(layers[0], r_in=8, r_out=8, r_e=4, exclude_experts=[0], fold_scale=False)
    n3 = add_tucker_3d_to_gguf(w3, "blk.0.ffn_up_exps.weight", r3)
    assert n3 == 5
    assert w3.tensors["blk.0.ffn_up_exps.weight.tucker.u_in"] == (8, 64)
    assert w3.tensors["blk.0.ffn_up_exps.weight.tucker.u_out"] == (64, 8)
    assert w3.tensors["blk.0.ffn_up_exps.weight.tucker.core"] == (4, 8, 8)
    assert w3.tensors["blk.0.ffn_up_exps.weight.tucker.u_e"] == (8, 4)
    assert w3.tensors["blk.0.ffn_up_exps.weight.tucker.scale"] == (8,)

    # Folded scale omits .tucker.scale completely (4 tensors instead of 5)
    w3f = _DummyWriter()
    r3f = fit_tucker_3d(layers[0], r_in=8, r_out=8, r_e=4, exclude_experts=[0], fold_scale=True)
    n3f = add_tucker_3d_to_gguf(w3f, "blk.0.ffn_up_exps.weight", r3f)
    assert n3f == 4
    assert "blk.0.ffn_up_exps.weight.tucker.scale" not in w3f.tensors

    # Q8_0 zero/near-zero blocks produce zero NaNs and export with real Q8_0 raw_dtype
    layers_zero = layers[0].clone()
    layers_zero[0].zero_()
    layers_zero[1].fill_(1e-9)
    r3q = fit_tucker_3d(layers_zero, r_in=32, r_out=32, exclude_experts=[0], factor_dtype="q8_0", fold_scale=True)
    assert torch.isfinite(r3q.recon).all() and torch.isfinite(r3q.residual).all()
    assert np.isfinite(r3q.core).all() and np.isfinite(r3q.u_in).all() and np.isfinite(r3q.u_out).all()
    wq = _DummyWriter()
    add_tucker_3d_to_gguf(wq, "blk.0.ffn_up_exps.weight", r3q)
    assert wq.raw_dtypes["blk.0.ffn_up_exps.weight.tucker.core"] is not None
    assert wq.raw_dtypes["blk.0.ffn_up_exps.weight.tucker.core"].name == "Q8_0"
    assert wq.tensors["blk.0.ffn_up_exps.weight.tucker.core"] == (8, 32, 34)

    # Joint Gate+Up omits duplicate u_in
    wgu = _DummyWriter()
    rg, ru = fit_tucker_3d_joint_gu(layers[0], layers[1], r_in=8, r_out=8, exclude_experts=[0], fold_scale=True)
    ngu = add_tucker_3d_joint_gu_to_gguf(wgu, 0, rg, ru)
    assert ngu == 5
    assert "blk.0.ffn_gu_exps.weight.tucker.u_in" in wgu.tensors
    assert "blk.0.ffn_gate_exps.weight.tucker.u_in" not in wgu.tensors
    assert "blk.0.ffn_up_exps.weight.tucker.u_in" not in wgu.tensors

    w4 = _DummyWriter()
    r4 = fit_tucker_4d(layers, r_in=8, r_out=8, group_id=0, r_e=4, share_core=True, exclude_experts_by_layer=[[0], [0]], fold_scale=True)
    add_tucker_4d_group_to_gguf(w4, "ffn_gate_exps.weight", [0, 1], r4)
    assert w4.tensors["tucker_group.0.ffn_gate_exps.weight.u_in"] == (8, 64)
    assert w4.tensors["tucker_group.0.ffn_gate_exps.weight.u_out"] == (64, 8)
    assert w4.tensors["tucker_group.0.ffn_gate_exps.weight.core"] == (4, 8, 8)
    assert w4.kv["tucker.group.blk.0.ffn_gate_exps.weight"] == 0
    assert w4.kv["tucker.group.blk.1.ffn_gate_exps.weight"] == 0


if __name__ == "__main__":
    test_tucker_3d_direct_and_factorized()
    test_tucker_3d_joint_gu()
    test_tucker_4d_shared_basis_and_shared_core()
    test_tucker_gguf_writer_helper()
    print("ALL PYTHON TUCKER MOE TESTS PASSED!")
