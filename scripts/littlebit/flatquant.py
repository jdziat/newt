"""FlatQuant learnable Kronecker affine transforms (ICML 2025) for outlier flattening."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def kronecker_split(dim: int) -> tuple[int, int]:
    """Return balanced factor pair (d_l, d_r) with d_l * d_r == dim and d_l <= d_r."""
    if dim <= 0:
        raise ValueError("dim must be positive")
    root = math.isqrt(dim)
    for cand in range(root, 0, -1):
        if dim % cand == 0:
            return cand, dim // cand
    return 1, dim


def cayley_orthogonal(param: torch.Tensor) -> torch.Tensor:
    """Map unconstrained square matrix to an orthogonal matrix via Cayley transform."""
    n = param.shape[0]
    skew = 0.5 * (param - param.T)
    eye = torch.eye(n, device=param.device, dtype=param.dtype)
    return torch.linalg.solve(eye + skew, eye - skew)


class KroneckerAffineTransform(nn.Module):
    """Learnable P = P_L (x) P_R transform with O(d^1.5) forward and exact inverse."""

    def __init__(self, dim: int, orthogonal: bool = True) -> None:
        super().__init__()
        self.dim = dim
        self.d_l, self.d_r = kronecker_split(dim)
        self.orthogonal = orthogonal
        self.k_l = nn.Parameter(torch.zeros(self.d_l, self.d_l))
        self.k_r = nn.Parameter(torch.zeros(self.d_r, self.d_r))
        with torch.no_grad():
            idx_l = torch.arange(self.d_l)
            idx_r = torch.arange(self.d_r)
            self.k_l.copy_(0.35 * (((idx_l[:, None] + idx_l[None, :]) % 2) * 2 - 1).float().triu(1))
            self.k_r.copy_(-0.35 * (((idx_r[:, None] + idx_r[None, :]) % 2) * 2 - 1).float().triu(1))
        if not orthogonal:
            self.log_s_l = nn.Parameter(torch.zeros(self.d_l))
            self.log_s_r = nn.Parameter(torch.zeros(self.d_r))
        else:
            self.register_parameter("log_s_l", None)
            self.register_parameter("log_s_r", None)

    def factors(self) -> tuple[torch.Tensor, torch.Tensor]:
        p_l = cayley_orthogonal(self.k_l)
        p_r = cayley_orthogonal(self.k_r)
        if not self.orthogonal and self.log_s_l is not None and self.log_s_r is not None:
            p_l = p_l * self.log_s_l.clamp(-1.5, 1.5).exp().unsqueeze(0)
            p_r = p_r * self.log_s_r.clamp(-1.5, 1.5).exp().unsqueeze(0)
        return p_l, p_r

    def forward(self, x: torch.Tensor, inverse: bool = False) -> torch.Tensor:
        p_l, p_r = self.factors()
        if inverse:
            p_l = p_l.T if self.orthogonal else torch.linalg.inv(p_l)
            p_r = p_r.T if self.orthogonal else torch.linalg.inv(p_r)
        orig_shape = x.shape
        m = x.float().reshape(-1, self.d_l, self.d_r)
        y = torch.einsum("ij,bjk,lk->bil", p_l.float(), m, p_r.float())
        return y.reshape(orig_shape).to(x.dtype)

    @torch.no_grad()
    def rotate_weight_in(self, weight: torch.Tensor) -> torch.Tensor:
        """Return W' = W P^{-1} so that W' (P x) == W x."""
        p_l, p_r = self.factors()
        inv_l_t = p_l if self.orthogonal else torch.linalg.inv(p_l).T
        inv_r_t = p_r if self.orthogonal else torch.linalg.inv(p_r).T
        m = weight.float().reshape(weight.shape[0], self.d_l, self.d_r)
        out = torch.einsum("ij,bjk,lk->bil", inv_l_t.float(), m, inv_r_t.float())
        return out.reshape_as(weight).to(weight.dtype)

    @torch.no_grad()
    def rotate_weight_out(self, weight: torch.Tensor) -> torch.Tensor:
        """Return W' = P W so that W' x == P (W x)."""
        return self.forward(weight.T, inverse=False).T


def kurtosis_loss(x: torch.Tensor) -> torch.Tensor:
    """Mean fourth-moment kurtosis across rows of x [..., dim]."""
    xf = x.float().reshape(-1, x.shape[-1])
    m2 = (xf * xf).mean(dim=-1)
    m4 = (xf * xf * xf * xf).mean(dim=-1)
    return (m4 / (m2 * m2).clamp_min(1e-12)).mean()


def fit_flatquant_kronecker(
    x_calib: torch.Tensor,
    orthogonal: bool = True,
    steps: int = 80,
    lr: float = 0.05,
) -> KroneckerAffineTransform:
    """Fit a learnable FlatQuant Kronecker transform minimizing activation kurtosis."""
    dim = x_calib.shape[-1]
    tr = KroneckerAffineTransform(dim=dim, orthogonal=orthogonal).to(x_calib.device)
    opt = torch.optim.Adam(tr.parameters(), lr=lr)
    xf = x_calib.detach().float()
    for _ in range(steps):
        opt.zero_grad()
        loss = kurtosis_loss(tr(xf))
        loss.backward()
        opt.step()
    return tr


@torch.no_grad()
def fold_flatquant_rmsnorm_pair(
    tr: KroneckerAffineTransform,
    w_next: torch.Tensor,
    rmsnorm_gamma: torch.Tensor,
    w_prev: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Fold RMSNorm gamma and orthogonal FlatQuant Kronecker transform P offline."""
    if not tr.orthogonal:
        raise ValueError("RMSNorm folding requires an orthogonal Kronecker transform")
    w_next_folded = tr.rotate_weight_in(w_next.float() * rmsnorm_gamma.float().unsqueeze(0))
    gamma_new = torch.ones_like(rmsnorm_gamma)
    w_prev_folded = tr.rotate_weight_out(w_prev.float()) if w_prev is not None else None
    return w_next_folded.to(w_next.dtype), gamma_new, (w_prev_folded.to(w_prev.dtype) if w_prev_folded is not None else None)
