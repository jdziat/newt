"""FlatQuant (ICML 2025) + OSTQuant learnable Kronecker affine transforms for outlier flattening."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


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


# ------------------------------------------------------------------------------------------------
# OSTQuant + FlatQuant Joint Affine Flattening (Learnable Kronecker + Pre/Post Diagonal Scaling)
# ------------------------------------------------------------------------------------------------


def _kronecker_apply_weight_inv(
    weight: torch.Tensor,
    p_l: torch.Tensor,
    p_r: torch.Tensor,
    orthogonal: bool,
) -> torch.Tensor:
    """Differentiably compute `W' = W (P_L (x) P_R)^{-1}` so `W' (P x) == W x`."""
    d_l = p_l.shape[0]
    d_r = p_r.shape[0]
    inv_l_t = p_l if orthogonal else torch.linalg.inv(p_l).T
    inv_r_t = p_r if orthogonal else torch.linalg.inv(p_r).T
    m = weight.float().reshape(weight.shape[0], d_l, d_r)
    out = torch.einsum("ij,bjk,lk->bil", inv_l_t.float(), m, inv_r_t.float())
    return out.reshape_as(weight)


class OSTQuantTransform(nn.Module):
    """FlatQuant Kronecker transform `(P_L (x) P_R)` composed with learnable OSTQuant scaling.

    Activation transform:
        x' = diag(s_post) @ (P_L (x) P_R) @ diag(s_pre) @ x

    Exact inverse weight transform (preserving `x' @ W'^T == x @ W^T` before quantization):
        W' = W @ diag(1 / s_pre) @ (P_L (x) P_R)^{-1} @ diag(1 / s_post)
    """

    def __init__(
        self,
        dim: int,
        orthogonal: bool = True,
        use_pre_scale: bool = True,
        scale_clamp: float = 3.0,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.orthogonal = bool(orthogonal)
        self.use_pre_scale = bool(use_pre_scale)
        self.scale_clamp = float(scale_clamp)

        self.kronecker = KroneckerAffineTransform(dim=self.dim, orthogonal=self.orthogonal)
        self.d_l = self.kronecker.d_l
        self.d_r = self.kronecker.d_r

        self.log_s_post = nn.Parameter(torch.zeros(self.dim))
        if self.use_pre_scale:
            self.log_s_pre = nn.Parameter(torch.zeros(self.dim))
        else:
            self.register_parameter("log_s_pre", None)

    def pre_scale(self) -> torch.Tensor:
        if self.log_s_pre is None:
            return torch.ones(self.dim, device=self.log_s_post.device, dtype=torch.float32)
        return self.log_s_pre.float().clamp(-self.scale_clamp, self.scale_clamp).exp()

    def post_scale(self) -> torch.Tensor:
        return self.log_s_post.float().clamp(-self.scale_clamp, self.scale_clamp).exp()

    def factors(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.kronecker.factors()

    def forward(self, x: torch.Tensor, inverse: bool = False) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        s_pre = self.pre_scale()
        s_post = self.post_scale()
        if not inverse:
            if self.use_pre_scale:
                xf = xf * s_pre
            xf = self.kronecker(xf, inverse=False)
            xf = xf * s_post
            return xf.to(orig_dtype)
        xf = xf / s_post
        xf = self.kronecker(xf, inverse=True)
        if self.use_pre_scale:
            xf = xf / s_pre
        return xf.to(orig_dtype)

    def transform_weight(self, weight: torch.Tensor) -> torch.Tensor:
        """Differentiably compute `W' = W diag(1/s_pre) P^{-1} diag(1/s_post)`."""
        wf = weight.float()
        if self.use_pre_scale:
            wf = wf / self.pre_scale().unsqueeze(0)
        p_l, p_r = self.kronecker.factors()
        wf = _kronecker_apply_weight_inv(wf, p_l, p_r, self.orthogonal)
        wf = wf / self.post_scale().unsqueeze(0)
        return wf

    @torch.no_grad()
    def fold_weight(self, weight: torch.Tensor) -> torch.Tensor:
        """Offline folded transformed weight `W'` ready for downstream weight quantization."""
        return self.transform_weight(weight).to(weight.dtype)


def fake_quant_ste(
    x: torch.Tensor,
    bits: int = 4,
    group_size: int | None = None,
    symmetric: bool = True,
) -> torch.Tensor:
    """Simulated 2/3/4/8-bit quantization with Straight-Through Estimator (STE)."""
    if bits not in (2, 3, 4, 8):
        raise ValueError(f"Unsupported bit-width {bits}; expected one of (2, 3, 4, 8)")
    xf = x.float()
    orig_shape = xf.shape
    dim = orig_shape[-1]
    rows = xf.reshape(-1, dim)

    if group_size is not None and group_size > 0 and group_size < dim:
        g = int(group_size)
        pad = (g - (dim % g)) % g
        if pad > 0:
            # Repeat the last valid element so padded slots never introduce a phantom 0.0 into amin/amax.
            pad_fill = rows[:, -1:].expand(-1, pad)
            rows_p = torch.cat([rows, pad_fill], dim=-1)
        else:
            rows_p = rows
        blocks = rows_p.view(-1, g)
    else:
        pad = 0
        blocks = rows

    if symmetric:
        qmax = float((1 << (bits - 1)) - 1) if bits > 2 else 1.5
        amax = blocks.abs().amax(dim=-1, keepdim=True)
        scale = (amax / qmax).clamp_min(1e-12)
        if bits == 2:
            # 2-bit symmetric 4-level grid {-1.5, -0.5, +0.5, +1.5}
            q = (torch.round(blocks / scale - 0.5) + 0.5).clamp(-1.5, 1.5)
        else:
            q = torch.round(blocks / scale).clamp(-qmax, qmax)
        dq = torch.where(amax > 0.0, q * scale, torch.zeros_like(blocks))
    else:
        qmax = float((1 << bits) - 1)
        bmin = blocks.amin(dim=-1, keepdim=True)
        bmax = blocks.amax(dim=-1, keepdim=True)
        span = (bmax - bmin).clamp_min(1e-12)
        scale = span / qmax
        q = torch.round((blocks - bmin) / scale).clamp(0.0, qmax)
        dq = torch.where((bmax - bmin) > 1e-12, bmin + q * scale, bmin.expand_as(blocks))

    if pad > 0:
        dq = dq.view(rows.shape[0], dim + pad)[:, :dim]
    dq = dq.reshape(orig_shape)
    # Straight-Through Estimator: exact quantized value in forward, identity gradient in backward.
    return (xf + (dq - xf).detach()).to(x.dtype)


class FlatQuantOSTLinear(nn.Module):
    """Linear layer equipped with joint FlatQuant Kronecker + OSTQuant scaling."""

    def __init__(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        w_bits: int = 4,
        a_bits: int = 4,
        w_group_size: int | None = None,
        a_group_size: int | None = None,
        orthogonal: bool = True,
        use_pre_scale: bool = True,
    ) -> None:
        super().__init__()
        if weight.ndim != 2:
            raise ValueError(f"weight must be 2D [d_out, d_in], got {tuple(weight.shape)}")
        self.d_out, self.d_in = int(weight.shape[0]), int(weight.shape[1])
        self.register_buffer("weight", weight.detach().float().clone())
        if bias is not None:
            self.register_buffer("bias", bias.detach().float().clone())
        else:
            self.register_buffer("bias", None)
        self.w_bits = int(w_bits)
        self.a_bits = int(a_bits)
        self.w_group_size = w_group_size
        self.a_group_size = a_group_size
        self.transform = OSTQuantTransform(
            dim=self.d_in,
            orthogonal=orthogonal,
            use_pre_scale=use_pre_scale,
        )

    def transformed_weight(self) -> torch.Tensor:
        return self.transform.transform_weight(self.weight)

    def forward(self, x: torch.Tensor, quantize: bool = True) -> torch.Tensor:
        x_t = self.transform(x.float(), inverse=False)
        w_t = self.transform.transform_weight(self.weight)
        if quantize:
            x_t = fake_quant_ste(x_t, bits=self.a_bits, group_size=self.a_group_size)
            w_t = fake_quant_ste(w_t, bits=self.w_bits, group_size=self.w_group_size)
        return F.linear(x_t, w_t, self.bias).to(x.dtype)


def _snr_db(ref: torch.Tensor, approx: torch.Tensor) -> float:
    sig = float(ref.float().pow(2).sum().item())
    err = float((ref.float() - approx.float()).pow(2).sum().item())
    if sig <= 1e-30:
        return 0.0
    if err <= 1e-30:
        return 120.0
    return 10.0 * math.log10(sig / err)


def calibrate_flatquant_ost(
    weight: torch.Tensor,
    x_calib: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    w_bits: int = 4,
    a_bits: int = 4,
    w_group_size: int | None = None,
    a_group_size: int | None = None,
    orthogonal: bool = True,
    use_pre_scale: bool = True,
    steps: int = 120,
    lr: float = 0.05,
    init_smooth_alpha: float = 0.5,
) -> tuple[FlatQuantOSTLinear, dict[str, float]]:
    """Optimize `(P_L, P_R, s_pre, s_post)` via Adam to minimize 2/3/4-bit quantization MSE.

    Minimizes `||W X - Q(W') Q(X')||_F^2` while guaranteeing exact mathematical equivalence
    `W' X' == W X` before quantization.
    """
    wf = weight.detach().float()
    xf = x_calib.detach().float().to(wf.device)
    bf = bias.detach().float().to(wf.device) if bias is not None else None

    module = FlatQuantOSTLinear(
        wf,
        bf,
        w_bits=w_bits,
        a_bits=a_bits,
        w_group_size=w_group_size,
        a_group_size=a_group_size,
        orthogonal=orthogonal,
        use_pre_scale=use_pre_scale,
    ).to(wf.device)

    with torch.no_grad():
        y_ref = F.linear(xf, wf, bf)
        y_naive_q = F.linear(
            fake_quant_ste(xf, bits=a_bits, group_size=a_group_size),
            fake_quant_ste(wf, bits=w_bits, group_size=w_group_size),
            bf,
        )
        mse_before = float((y_ref - y_naive_q).pow(2).mean().item())
        snr_before = _snr_db(y_ref, y_naive_q)

        # Warm-start SmoothQuant-style pre-scale migration when enabled
        if use_pre_scale and module.transform.log_s_pre is not None and init_smooth_alpha > 0.0:
            x_ch_max = xf.abs().reshape(-1, wf.shape[1]).amax(dim=0).clamp_min(1e-6)
            w_ch_max = wf.abs().amax(dim=0).clamp_min(1e-6)
            # s_pre reduces activation outliers and migrates scale to weights:
            # x_pre = x * s_pre, w_pre = w / s_pre => s_pre = (w_max^a / x_max^a)
            s_init = (w_ch_max.pow(init_smooth_alpha) / x_ch_max.pow(init_smooth_alpha)).clamp(0.05, 20.0)
            module.transform.log_s_pre.copy_(s_init.log().clamp(-module.transform.scale_clamp, module.transform.scale_clamp))

    opt = torch.optim.Adam(module.transform.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(steps)), eta_min=lr * 0.05)

    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None

    for _ in range(max(1, int(steps))):
        opt.zero_grad()
        y_q = module(xf, quantize=True)
        loss = (y_ref - y_q).pow(2).mean()
        l_val = float(loss.detach().item())
        if l_val < best_loss:
            best_loss = l_val
            best_state = {k: v.detach().clone() for k, v in module.transform.state_dict().items()}
        loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        y_final = module(xf, quantize=True)
        l_final = float((y_ref - y_final).pow(2).mean().item())
        if l_final < best_loss:
            best_loss = l_final
            best_state = {k: v.detach().clone() for k, v in module.transform.state_dict().items()}

    if best_state is not None:
        module.transform.load_state_dict(best_state)

    with torch.no_grad():
        y_pre_q = module(xf, quantize=False)
        y_after_q = module(xf, quantize=True)
        pre_quant_max_err = float((y_ref - y_pre_q).abs().max().item())
        mse_after = float((y_ref - y_after_q).pow(2).mean().item())
        snr_after = _snr_db(y_ref, y_after_q)

    stats = {
        "mse_before": mse_before,
        "mse_after": mse_after,
        "snr_db_before": snr_before,
        "snr_db_after": snr_after,
        "snr_gain_db": snr_after - snr_before,
        "pre_quant_max_err": pre_quant_max_err,
    }
    return module, stats


@torch.no_grad()
def export_flatquant_ost_tensors(
    base_name: str,
    module: FlatQuantOSTLinear | OSTQuantTransform,
    weight: torch.Tensor | None = None,
    *,
    as_numpy: bool = False,
) -> dict[str, torch.Tensor | np.ndarray]:
    """Export FlatQuant + OSTQuant parameters using Newt's GGUF naming convention.

    Emits:
      - `<base>.fq.pl`: `[d_l, d_l]` F32 (left Kronecker factor `P_L`)
      - `<base>.fq.pr`: `[d_r, d_r]` F32 (right Kronecker factor `P_R`)
      - `<base>.ost.scale`: `[d_in]` F32 (post-rotation OSTQuant per-channel scale `s_post`)
      - `<base>.ost.pre_scale`: `[d_in]` F32 (optional pre-rotation scale `s_pre` if enabled)
      - `<base>.weight`: `[d_out, d_in]` F32 folded transformed weight `W'` ready for
        Q4_K / QTIP / FLUTE / NVFP4 quantization (when `module` is `FlatQuantOSTLinear`
        or `weight` is provided).
    """
    prefix = base_name.rstrip(".")
    w_key = prefix if prefix.endswith(".weight") else f"{prefix}.weight"
    stem = w_key[: -len(".weight")]
    b_src: torch.Tensor | None = None
    if isinstance(module, FlatQuantOSTLinear):
        tr = module.transform
        w_src = module.weight if weight is None else weight
        b_src = module.bias
    else:
        tr = module
        w_src = weight

    p_l, p_r = tr.factors()
    out: dict[str, torch.Tensor] = {
        f"{w_key}.fq.pl": p_l.detach().cpu().to(torch.float32).contiguous(),
        f"{w_key}.fq.pr": p_r.detach().cpu().to(torch.float32).contiguous(),
        f"{w_key}.ost.scale": tr.post_scale().detach().cpu().to(torch.float32).contiguous(),
    }
    if tr.use_pre_scale:
        out[f"{w_key}.ost.pre_scale"] = tr.pre_scale().detach().cpu().to(torch.float32).contiguous()
    if w_src is not None:
        out[w_key] = tr.fold_weight(w_src.to(p_l.device)).detach().cpu().to(torch.float32).contiguous()
    if b_src is not None:
        out[f"{stem}.bias"] = b_src.detach().cpu().to(torch.float32).contiguous()

    if as_numpy:
        return {k: v.numpy() for k, v in out.items()}
    return out


@torch.no_grad()
def apply_exported_flatquant_ost(
    base_name: str,
    tensors: dict[str, torch.Tensor | np.ndarray],
    x: torch.Tensor,
) -> torch.Tensor:
    """Reference forward pass from exported GGUF FlatQuant+OSTQuant tensors (for verification)."""
    prefix = base_name.rstrip(".")
    w_key = prefix if prefix.endswith(".weight") else f"{prefix}.weight"
    stem = w_key[: -len(".weight")]

    def _get(k: str) -> torch.Tensor:
        v = tensors[k]
        return (v if isinstance(v, torch.Tensor) else torch.from_numpy(np.asarray(v))).float().to(x.device)

    p_l = _get(f"{w_key}.fq.pl")
    p_r = _get(f"{w_key}.fq.pr")
    s_post = _get(f"{w_key}.ost.scale")
    w_t = _get(w_key)

    xf = x.float()
    if f"{w_key}.ost.pre_scale" in tensors:
        xf = xf * _get(f"{w_key}.ost.pre_scale")
    d_l, d_r = p_l.shape[0], p_r.shape[0]
    m = xf.reshape(-1, d_l, d_r)
    x_rot = torch.einsum("ij,bjk,lk->bil", p_l, m, p_r).reshape_as(xf)
    x_t = x_rot * s_post
    bias = _get(f"{stem}.bias") if f"{stem}.bias" in tensors else None
    return F.linear(x_t, w_t, bias).to(x.dtype)
