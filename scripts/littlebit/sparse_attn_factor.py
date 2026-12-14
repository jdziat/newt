"""BoA attention-aware Hessian, CASP projection sensitivities, and OATS/RS-MoE sparse residual."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from gpu_init import dense_from_factors_gpu, factorize_stack_gpu


@dataclass
class BoAWeights:
    tok_w_qk: torch.Tensor
    tok_w_v: torch.Tensor
    attn_sparsity: float


def boa_attention_weights(
    q: torch.Tensor,
    k: torch.Tensor,
    n_head: int,
    n_head_kv: int,
) -> BoAWeights:
    """Compute BoA attention-aware token curvature weights and CASP attention sparsity.

    q: [T, n_head * head_dim], k: [T, n_head_kv * head_dim].
    """
    seq_len = q.shape[0]
    head_dim = q.shape[1] // n_head
    group = max(1, n_head // n_head_kv)
    qh = q.float().view(seq_len, n_head, head_dim).transpose(0, 1)
    kh = k.float().view(seq_len, n_head_kv, head_dim).transpose(0, 1)
    if group > 1:
        kh = kh.repeat_interleave(group, dim=0)

    scale = head_dim ** -0.5
    logits = torch.matmul(qh, kh.transpose(-2, -1)) * scale
    causal = torch.triu(torch.ones(seq_len, seq_len, device=q.device, dtype=torch.bool), diagonal=1)
    logits = logits.masked_fill(causal, float("-inf"))
    probs = torch.softmax(logits, dim=-1)

    tok_w_v = (probs * probs).sum(dim=1).mean(dim=0)
    sm_var = (probs * (1.0 - probs)).sum(dim=-1)
    key_energy = (kh * kh).mean(dim=-1)
    attended_key_e = torch.matmul(probs, key_energy.unsqueeze(-1)).squeeze(-1)
    tok_w_qk = ((sm_var + 0.05) * (attended_key_e + 1e-4)).mean(dim=0)

    tok_w_v = tok_w_v / tok_w_v.mean().clamp_min(1e-12)
    tok_w_qk = tok_w_qk / tok_w_qk.mean().clamp_min(1e-12)

    if seq_len >= 2:
        ent = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)[:, 1:]
        max_ent = torch.arange(2, seq_len + 1, device=q.device, dtype=torch.float32).log()
        norm_ent = float((ent / max_ent.unsqueeze(0)).mean().item())
    else:
        norm_ent = 1.0
    attn_sparsity = max(0.0, min(1.0, 1.0 - norm_ent))
    return BoAWeights(tok_w_qk=tok_w_qk, tok_w_v=tok_w_v, attn_sparsity=attn_sparsity)


def boa_weighted_covariance(x: torch.Tensor, token_weights: torch.Tensor) -> torch.Tensor:
    """Build attention-weighted input covariance H = (X^T diag(w) X) / sum(w)."""
    xf = x.float()
    wf = token_weights.float().clamp_min(0.0)
    denom = wf.sum().clamp_min(1e-12)
    return (xf.T * wf.unsqueeze(0)) @ xf / denom


def casp_projection_sensitivities(attn_sparsity: float) -> dict[str, float]:
    """CASP attention-sparsity-bounded sensitivity map across attention and FFN projections."""
    sp = max(0.0, min(1.0, float(attn_sparsity)))
    qk = 1.0 - 0.55 * sp
    return {
        "attn_q": qk,
        "attn_k": qk * 0.95,
        "attn_v": 1.25 + 0.25 * sp,
        "attn_output": 1.30 + 0.20 * sp,
        "ffn_gate": 1.00,
        "ffn_up": 1.00,
        "ffn_down": 1.35,
    }


@dataclass
class SparseResidual:
    indices: torch.Tensor
    values: torch.Tensor
    shape: tuple[int, int]

    def to_dense(self, device: torch.device | None = None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        dev = device or self.values.device
        out = torch.zeros(self.shape, device=dev, dtype=dtype)
        if self.values.numel() > 0:
            out[self.indices[0].to(dev), self.indices[1].to(dev)] = self.values.to(device=dev, dtype=dtype)
        return out

    def effective_bpw(self) -> float:
        """Exact CSR export bits per weight: 48 bits/nnz (F16 val + I32 col) + I32 row_ptr."""
        total = max(1, self.shape[0] * self.shape[1])
        bits = 48.0 * float(self.values.numel()) + 32.0 * float(self.shape[0] + 1)
        return bits / float(total)


def extract_sparse_outlier_residual(
    weight: torch.Tensor,
    keep_ratio: float,
    diag_hessian: torch.Tensor | None = None,
) -> tuple[SparseResidual, torch.Tensor]:
    """Extract top keep_ratio entries by w_ij^2 * diag_hessian[j] saliency."""
    wf = weight.float()
    d_out, d_in = wf.shape
    if keep_ratio <= 0.0:
        empty_idx = torch.empty((2, 0), dtype=torch.long, device=wf.device)
        empty_val = torch.empty((0,), dtype=wf.dtype, device=wf.device)
        return SparseResidual(empty_idx, empty_val, (d_out, d_in)), wf.clone()

    total = d_out * d_in
    k = max(1, min(total, round(keep_ratio * total)))
    if diag_hessian is not None:
        saliency = (wf * wf) * diag_hessian.float().clamp_min(1e-12).unsqueeze(0)
    else:
        saliency = wf * wf
    flat_idx = torch.topk(saliency.reshape(-1), k=k, largest=True, sorted=False).indices
    rows = torch.div(flat_idx, d_in, rounding_mode="floor")
    cols = flat_idx % d_in
    vals = wf[rows, cols].clone()
    dense_rem = wf.clone()
    dense_rem[rows, cols] = 0.0
    return SparseResidual(torch.stack([rows, cols], dim=0), vals, (d_out, d_in)), dense_rem


def oats_sparse_dual_svid(
    weight: torch.Tensor,
    rank: int,
    residual: bool = True,
    sparse_ratio: float = 0.01,
    sparse_iters: int = 2,
    diag_hessian: torch.Tensor | None = None,
) -> tuple[dict[str, torch.Tensor], SparseResidual, torch.Tensor]:
    """Alternating OATS/RS-MoE sparse outlier + Dual-SVID decomposition."""
    wf = weight.float()
    sparse, dense_rem = extract_sparse_outlier_residual(wf, sparse_ratio, diag_hessian)
    factors: dict[str, torch.Tensor] = {}
    w_lb = torch.zeros_like(wf)
    for it in range(max(1, sparse_iters)):
        factors = factorize_stack_gpu(dense_rem.unsqueeze(0), rank=rank, residual=residual, chunk=1, svd_mode="exact")
        w_lb = dense_from_factors_gpu({
            "u_lat": factors["pri_u"], "v_lat": factors["pri_v"],
            "h": factors["pri_h"], "g": factors["pri_g"], "l": factors["pri_l"],
        })[0].to(wf.device)
        if residual and "res_u" in factors:
            w_lb = w_lb + dense_from_factors_gpu({
                "u_lat": factors["res_u"], "v_lat": factors["res_v"],
                "h": factors["res_h"], "g": factors["res_g"], "l": factors["res_l"],
            })[0].to(wf.device)
        if it + 1 < sparse_iters and sparse_ratio > 0.0:
            sparse, _ = extract_sparse_outlier_residual(wf - w_lb, sparse_ratio, diag_hessian)
            dense_rem = wf - sparse.to_dense(device=wf.device, dtype=wf.dtype)
    w_hat = w_lb + sparse.to_dense(device=wf.device, dtype=wf.dtype)
    return factors, sparse, w_hat
