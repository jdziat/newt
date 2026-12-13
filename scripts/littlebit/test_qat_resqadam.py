"""Unit tests for ResQAdam (arXiv:2611.08924) in qat_opt.LBOpt."""
import math
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qat_opt as qo  # noqa: E402


def _ref_resqadam_step(w, g, state, lr, wd, b1, b2, eps, r, tau):
    """Independent double-precision reference implementation of ResQAdam Eqs. 1-19."""
    w64 = w.detach().double().clone()
    g64 = torch.where(torch.isfinite(g.double()), g.double(), torch.zeros_like(g.double()))
    R, C = w64.shape
    r = min(r, R, C)
    t = state["t"] + 1
    state["t"] = t
    # Eq. 1: BF16 momentum
    m_prev = state["m_bf16"].float().double()
    m_bf16 = (b1 * m_prev + (1.0 - b1) * g64).float().to(torch.bfloat16)
    state["m_bf16"] = m_bf16
    M = m_bf16.float().double()
    if (t - 1) % tau == 0:
        U_full, _, Vh_full = torch.linalg.svd(M, full_matrices=False)
        U_new = U_full[:, :r].clone()
        V_new = Vh_full[:r, :].T.clone()
        idx = V_new.abs().argmax(dim=0, keepdim=True)
        sgn = torch.where(V_new.gather(0, idx) < 0, -1.0, 1.0)
        U_new = U_new * sgn
        V_new = V_new * sgn
        if t > 1:
            P = U_new.T @ state["U"]
            Q = state["V"].T @ V_new
            bc1p = 1.0 - b1 ** (t - 1)
            bc2p = 1.0 - b2 ** (t - 1)
            mh = state["m_proj"] / bc1p
            vh = state["v_proj"] / bc2p
            mh_new = P @ mh @ Q
            var_old = vh - mh * mh
            vh_new = ((P * P) @ var_old @ (Q * Q) + mh_new * mh_new).clamp_min(0.0)
            state["m_proj"] = mh_new * bc1p
            state["v_proj"] = vh_new * bc2p
        state["U"] = U_new
        state["V"] = V_new
    U, V = state["U"], state["V"]
    Gp = U.T @ g64 @ V
    state["m_proj"] = b1 * state["m_proj"] + (1.0 - b1) * Gp
    state["v_proj"] = b2 * state["v_proj"] + (1.0 - b2) * (Gp * Gp)
    mh = state["m_proj"] / (1.0 - b1 ** t)
    vh = state["v_proj"] / (1.0 - b2 ** t)
    Ah = mh / (vh.clamp_min(0.0).sqrt() + eps)
    alpha_r = math.sqrt(R * C) / r
    Delta_par = alpha_r * (U @ Ah @ V.T)
    M_par = U @ (U.T @ M @ V) @ V.T
    M_perp = M - M_par
    norm_M = M.norm()
    rho_par = M_par.norm() / (norm_M + eps)
    rho_perp = M_perp.norm() / (norm_M + eps)
    D_perp = torch.sign(M_perp)
    Delta_perp = Delta_par.norm() * D_perp / (D_perp.norm() + eps)
    Delta = rho_par * Delta_par + rho_perp * Delta_perp
    return w64 * (1.0 - lr * wd) - lr * Delta


class TestResQAdam(unittest.TestCase):
    def test_matches_independent_double_reference_across_refresh(self):
        torch.manual_seed(0)
        R, C, r, tau = 16, 12, 4, 3
        lr, wd, b1, b2, eps = 5e-3, 0.01, 0.9, 0.999, 1e-8
        w0 = torch.randn(R, C, dtype=torch.float32) * 0.2
        p = torch.nn.Parameter(w0.clone())
        opt = qo.LBOpt([dict(params=[p], rule="resqadam", lr=lr, weight_decay=wd, betas=(b1, b2), eps=eps,
                             resqadam_rank=r, resqadam_interval=tau)], seed=7)
        ref_st = dict(t=0, m_bf16=torch.zeros(R, C, dtype=torch.bfloat16),
                      m_proj=torch.zeros(r, r, dtype=torch.float64),
                      v_proj=torch.zeros(r, r, dtype=torch.float64))
        w_ref = w0.double()
        for t in range(6):
            # Well-separated rank-4 singular spectrum + small dispersed residual so subspace iter matches exact SVD
            idx_r = torch.arange(1, R + 1, dtype=torch.float32)[:, None]
            idx_c = torch.arange(1, C + 1, dtype=torch.float32)[None, :]
            g = (2.0 * torch.sin(idx_r + 0.2 * t) @ torch.cos(idx_c)
                 + 1.2 * torch.cos(2 * idx_r) @ torch.sin(2 * idx_c + 0.1 * t)
                 + 0.7 * torch.sin(3 * idx_r + 0.1 * t) @ torch.cos(3 * idx_c)
                 + 0.4 * torch.cos(4 * idx_r) @ torch.sin(4 * idx_c)
                 + 0.02 * torch.randn(R, C))
            p.grad = g.clone()
            opt.step()
            w_ref = _ref_resqadam_step(w_ref, g, ref_st, lr, wd, b1, b2, eps, r, tau)
        traj_err = (p.detach().double() - w_ref).norm() / (w_ref - w0.double()).norm()
        self.assertLess(float(traj_err), 2e-3, f"trajectory error {traj_err:.3g} vs double reference")

    def test_memory_reduction_over_70_percent_and_predict_exact(self):
        # Typical GLM-5.3-Flash 1.5 bpw expert factor [4096, 1512] with r=32
        shape = (4096, 1512)
        adamw_b = qo.predict_state_bytes("adamw", shape)
        rq_b = qo.predict_state_bytes("resqadam", shape, resqadam_rank=32)
        reduction = 1.0 - rq_b / adamw_b
        self.assertGreater(reduction, 0.72, f"expected >72% memory reduction, got {100*reduction:.1f}%")
        # Check predict_state_bytes against real optimizer on 2-D and 3-D shapes
        for sh in ((64, 48), (4, 32, 24)):
            p = torch.nn.Parameter(torch.randn(*sh))
            opt = qo.LBOpt([dict(params=[p], rule="resqadam", lr=1e-3, resqadam_rank=8, resqadam_interval=10)])
            p.grad = torch.randn_like(p)
            opt.step()
            self.assertEqual(opt.state_bytes(), qo.predict_state_bytes("resqadam", sh, resqadam_rank=8))

    def test_3d_expert_stack_idle_expert_and_nonfinite_grad(self):
        torch.manual_seed(11)
        p = torch.nn.Parameter(torch.randn(4, 16, 12))
        w0 = p.detach().clone()
        opt = qo.LBOpt([dict(params=[p], rule="resqadam", lr=3e-3, weight_decay=0.0, resqadam_rank=4, resqadam_interval=2)])
        for _ in range(5):
            g = torch.randn_like(p) * 0.2
            g[1].zero_()          # expert 1: idle
            g[2, 0, 0] = float("nan")
            g[2, 1, 1] = float("inf")
            p.grad = g
            opt.step()
        self.assertTrue(torch.isfinite(p).all())
        torch.testing.assert_close(p[1], w0[1], rtol=0, atol=0)
        self.assertGreater(float((p[0] - w0[0]).abs().max()), 1e-4)

    def test_checkpoint_resume_exact(self):
        torch.manual_seed(23)
        w0 = torch.randn(20, 16)
        grads = [torch.randn(20, 16) * 0.2 for _ in range(8)]
        p1 = torch.nn.Parameter(w0.clone())
        o1 = qo.LBOpt([dict(params=[p1], rule="resqadam", lr=3e-3, resqadam_rank=4, resqadam_interval=3)], seed=5)
        for g in grads:
            p1.grad = g.clone()
            o1.step()

        p2 = torch.nn.Parameter(w0.clone())
        o2 = qo.LBOpt([dict(params=[p2], rule="resqadam", lr=3e-3, resqadam_rank=4, resqadam_interval=3)], seed=5)
        for g in grads[:4]:
            p2.grad = g.clone()
            o2.step()
        snap = o2.state_flat({p2: "w"})
        p3 = torch.nn.Parameter(p2.detach().clone())
        o3 = qo.LBOpt([dict(params=[p3], rule="resqadam", lr=3e-3, resqadam_rank=4, resqadam_interval=3)], seed=5)
        o3.load_state_flat(snap, {"w": p3})
        for g in grads[4:]:
            p3.grad = g.clone()
            o3.step()
        torch.testing.assert_close(p3.detach(), p1.detach(), rtol=0, atol=0)

    def test_bf16_sr_unbiased_for_sub_ulp_updates(self):
        torch.manual_seed(31)
        w0 = torch.ones(64, 64, dtype=torch.float32)
        g = torch.ones(64, 64, dtype=torch.float32) + 0.1 * torch.randn(64, 64)
        pf = torch.nn.Parameter(w0.clone())
        of = qo.LBOpt([dict(params=[pf], rule="resqadam", lr=5e-4, resqadam_rank=8, resqadam_interval=10)], seed=1)
        pf.grad = g.clone()
        of.step()

        pb = torch.nn.Parameter(w0.to(torch.bfloat16))
        ob = qo.LBOpt([dict(params=[pb], rule="resqadam", lr=5e-4, resqadam_rank=8, resqadam_interval=10, sr_bf16=True)], seed=1)
        pb.grad = g.to(torch.bfloat16)
        ob.step()

        upd = float((pf.detach() - 1.0).mean())
        err = float((pb.detach().float() - pf.detach()).mean())
        sigma = (1.0 / 128.0) * 0.5 / math.sqrt(64 * 64)
        self.assertGreater(abs(upd), 5e-5)
        self.assertLess(abs(err), 6 * sigma)

    def test_adamw4bit_zipsr_memory_and_convergence(self):
        torch.manual_seed(41)
        shape = (4096, 1512)
        b_adamw = qo.predict_state_bytes("adamw", shape)
        b_4bit = qo.predict_state_bytes("adamw4bit", shape, block=128)
        self.assertGreater(1.0 - b_4bit / b_adamw, 0.86)

        p = torch.nn.Parameter(torch.randn(32, 32))
        opt = qo.LBOpt([dict(params=[p], rule="adamw4bit", lr=5e-3, cautious=True)], seed=3, block=128)
        p_ref = torch.nn.Parameter(p.detach().clone())
        opt_ref = torch.optim.AdamW([p_ref], lr=5e-3, weight_decay=0.0)
        w0 = p.detach().clone()
        for _ in range(15):
            g = torch.randn_like(p) * 0.2
            p.grad = g.clone()
            p_ref.grad = g.clone()
            opt.step()
            opt_ref.step()
        self.assertEqual(opt.state_bytes(), qo.predict_state_bytes("adamw4bit", (32, 32), block=128))
        cos = torch.nn.functional.cosine_similarity((p.detach() - w0).reshape(-1), (p_ref.detach() - w0).reshape(-1), dim=0)
        self.assertGreater(float(cos), 0.90)

    def test_cautious_masks_opposed_coordinates(self):
        for rule in ("adamw8bit", "adamw4bit"):
            p = torch.nn.Parameter(torch.ones(16, 16))
            opt = qo.LBOpt([dict(params=[p], rule=rule, lr=1e-2, cautious=True)], seed=1, block=128)
            p.grad = torch.ones_like(p)
            opt.step()
            after1 = p.detach().clone()
            g2 = torch.ones_like(p)
            g2[8:] = -0.2  # opposed to positive momentum
            p.grad = g2
            opt.step()
            # Opposed half must not move
            self.assertLess(float((p.detach()[8:] - after1[8:]).abs().max()), 1e-6)
            # Aligned half must move ~2x lr (rescaled by 1 / 0.5)
            self.assertGreater(float((p.detach()[:8] - after1[:8]).abs().mean()), 0.015)


if __name__ == "__main__":
    unittest.main()
