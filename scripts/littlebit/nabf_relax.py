"""NABF null-space binary factorization (AF1, 2026) and RelaxQAT skip-annealing."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from gpu_init import dense_from_factors_gpu, factorize_stack_gpu


def nabf_active_projector(cov_h: torch.Tensor, null_thresh: float = 1e-3) -> torch.Tensor:
    """Compute orthogonal projector P_act = U_act U_act^T onto active covariance span."""
    hf = 0.5 * (cov_h.float() + cov_h.float().T)
    eigvals, eigvecs = torch.linalg.eigh(hf)
    lmax = float(eigvals.max().clamp_min(1e-18).item())
    mask = eigvals > (max(0.0, null_thresh) * lmax)
    if not bool(mask.any()):
        mask[-1] = True
    u_act = eigvecs[:, mask]
    return u_act @ u_act.T


def nabf_project_nullspace(
    weight: torch.Tensor,
    weight_hat: torch.Tensor,
    p_act: torch.Tensor,
) -> torch.Tensor:
    """Project quantization error into the null space of H: W * P_act + W_hat * (I - P_act)."""
    wf = weight.float()
    wh = weight_hat.float()
    return wh + (wf - wh) @ p_act.float()


def nabf_dual_svid(
    weight: torch.Tensor,
    rank: int,
    cov_h: torch.Tensor,
    residual: bool = True,
    null_thresh: float = 1e-3,
    nabf_iters: int = 2,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Iteratively focus Dual-SVID binary factors onto the active calibration span."""
    wf = weight.float()
    p_act = nabf_active_projector(cov_h, null_thresh=null_thresh).to(wf.device)
    target = wf @ p_act
    factors: dict[str, torch.Tensor] = {}
    w_hat = torch.zeros_like(wf)
    for it in range(max(1, nabf_iters)):
        factors = factorize_stack_gpu(target.unsqueeze(0), rank=rank, residual=residual, chunk=1, svd_mode="exact")
        w_hat = dense_from_factors_gpu({
            "u_lat": factors["pri_u"], "v_lat": factors["pri_v"],
            "h": factors["pri_h"], "g": factors["pri_g"], "l": factors["pri_l"],
        })[0].to(wf.device)
        if residual and "res_u" in factors:
            w_hat = w_hat + dense_from_factors_gpu({
                "u_lat": factors["res_u"], "v_lat": factors["res_v"],
                "h": factors["res_h"], "g": factors["res_g"], "l": factors["res_l"],
            })[0].to(wf.device)
        if it + 1 < nabf_iters:
            target = nabf_project_nullspace(wf, w_hat, p_act)
    return factors, w_hat


def relax_qat_alpha(step: int, total_steps: int, alpha_start: float, cutoff: float = 0.5) -> float:
    """Cosine decay from alpha_start to 0 over the first cutoff fraction of steps."""
    if alpha_start <= 0.0 or cutoff <= 0.0:
        return 0.0
    prog = max(0.0, min(1.0, float(step) / float(max(1, total_steps - 1))))
    if prog >= cutoff:
        return 0.0
    u = prog / cutoff
    return float(alpha_start * 0.5 * (1.0 + math.cos(math.pi * u)))


class RelaxQATLinear(nn.Module):
    """Wraps a quantized student linear with a decaying dense residual skip connection."""

    def __init__(self, student_linear: nn.Module, dense_weight: torch.Tensor) -> None:
        super().__init__()
        self.student_linear = student_linear
        self.register_buffer("dense_weight", dense_weight.detach().clone())
        self.relax_alpha: float = 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y_q = self.student_linear(x)
        if self.relax_alpha <= 0.0:
            return y_q
        a = max(0.0, min(1.0, float(self.relax_alpha)))
        y_d = torch.nn.functional.linear(x, self.dense_weight.to(dtype=x.dtype))
        return (1.0 - a) * y_q + a * y_d
