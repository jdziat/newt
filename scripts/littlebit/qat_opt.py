"""Memory-lean optimizers for LittleBit QAT (docs/littlebit/qat.md, section "Optimizers").

Pure PyTorch, one optimizer object (`LBOpt`) with parameter groups. Every group has a `rule`:

    adamw      two F32 states per element (exp_avg, exp_avg_sq)                    8 B/param
    adamw8bit  the same two states, block-wise 8-bit (stochastic rounding)         ~2.03 B/param
    lion       one F32 state (momentum), sign update                               4 B/param
    adafactor  factored second moment (row + column vectors), no momentum         ~0 B/param (>=2D)

Adafactor on an N-D tensor (the stacked per-expert factors of a MoE, [n_expert, rows, cols]) treats
it as a batch of matrices: the row and column statistics are factored over the LAST TWO dims and
kept per leading index (state [E, rows] and [E, cols]), and the update clipping is per matrix, so
each expert evolves exactly as if it were trained alone. A 1-D tensor keeps an unfactored second
moment. The state layout of a 2-D tensor is unchanged (old checkpoints load).

The latent factors U, V (2D) use the selected rule. The scale vectors h, g, l (1D, a few thousand
elements per layer) always use `adamw` in F32: they are negligible in size and quantised, factored
or sign-only rules misbehave on them. Weight decay is decoupled and off by default.

`fused=True` (LOMO / "optimizer in backward" style): the update of a parameter runs inside the
backward pass as soon as its gradient is accumulated and the gradient is freed, so the full F32
gradient set (4 B/param) is never alive at once. Single process only (no gradient all-reduce) and
no global gradient clipping (the norm is not known when the first update runs).

All states are plain tensors keyed by parameter name (`state_flat` / `load_state_flat`), so they
save and load at any world size under DDP. The factored and 8-bit states depend on the layout of
the whole parameter, so they are not supported under FSDP (flat shards): train.py refuses that.
"""
import math

import torch

LATENT_RULES = ("adamw", "adamw8bit", "adamw4bit", "lion", "lion8bit", "lion4bit", "adafactor", "muon", "normuon", "meqmuon", "resqadam")  # train a real-valued latent
RULES = LATENT_RULES + ("ed",)  # ed holds no latent: the parameter IS the sign
BLOCK = 256  # elements per quantisation block of adamw8bit

_DEFAULT_BETAS = {"adamw": (0.9, 0.999), "adamw8bit": (0.9, 0.999), "adamw4bit": (0.9, 0.999),
                  "lion": (0.9, 0.99), "lion8bit": (0.9, 0.99), "lion4bit": (0.9, 0.99), "adafactor": (0.0, 0.0),
                  "ed": (0.0, 0.0), "muon": (0.95, 0.0), "normuon": (0.95, 0.95), "meqmuon": (0.95, 0.0),
                  "resqadam": (0.9, 0.999)}
NS_COEFFS = (3.4445, -4.7750, 2.0315)  # quintic Newton-Schulz (Muon, Jordan et al.), 5 steps
MUON_RHO = 0.2  # MeqMuon update scale rho (arXiv 2609.35701, Algorithm 1)


# ------------------------------------------------------------------------------------------------
# Muon family helpers


def newton_schulz(x, steps=5):
    """Approximate the polar factor U V^T of x (2-D) with the quintic Newton-Schulz iteration of
    Muon (5 steps, coefficients NS_COEFFS). The input is normalised by its Frobenius norm first.
    Batched over leading dims: x [..., m, n]. A zero matrix maps to zero."""
    a, b, c = NS_COEFFS
    transpose = x.shape[-2] > x.shape[-1]
    y = x.transpose(-2, -1) if transpose else x
    y = y / (y.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = y @ y.transpose(-2, -1)
        B = b * A + c * (A @ A)
        y = a * y + B @ y
    return y.transpose(-2, -1) if transpose else y


def _pack_bits(q, bits):
    """Pack integer levels q in [0, 2^bits) (uint8 tensor, flat) into ceil(n*bits/8) bytes."""
    q = q.reshape(-1).to(torch.int64)
    n = q.numel()
    shifts = torch.arange(bits, device=q.device, dtype=torch.int64)
    bitmat = ((q[:, None] >> shifts) & 1).reshape(-1)
    pad = (-bitmat.numel()) % 8
    if pad:
        bitmat = torch.cat([bitmat, bitmat.new_zeros(pad)])
    weights = (1 << torch.arange(8, device=q.device, dtype=torch.int64))
    return (bitmat.reshape(-1, 8) * weights).sum(1).to(torch.uint8), n


def _unpack_bits(packed, n, bits):
    p = packed.reshape(-1).to(torch.int64)
    shifts = torch.arange(8, device=p.device, dtype=torch.int64)
    bitmat = ((p[:, None] >> shifts) & 1).reshape(-1)[: n * bits].reshape(n, bits)
    weights = (1 << torch.arange(bits, device=p.device, dtype=torch.int64))
    return (bitmat * weights).sum(1)


def init_ed_signs(params, dtype=torch.bfloat16):
    """Make every sign factor hold exactly +-1 (x >= 0 -> +1, the packing convention) in `dtype`."""
    with torch.no_grad():
        for p in params:
            p.data = torch.where(p.data >= 0, 1.0, -1.0).to(dtype)


def ed_buffer(opt, p):
    """The ED error buffer of p as F32 values (for tests and diagnostics)."""
    g = next(g for g in opt.param_groups if any(p is q for q in g["params"]))
    st = opt.state[p]
    levels = ed_grid(g["ed_bits"], g["ed_C"]).float()
    return levels[_unpack_bits(st["buf_packed"], p.numel(), g["ed_bits"]).cpu()].reshape(p.shape)


def ed_set_buffer(opt, p, values):
    """Set the buffer to the grid level nearest `values` (tests)."""
    g = next(g for g in opt.param_groups if any(q is p for q in g["params"]))
    bits, C = g["ed_bits"], g["ed_C"]
    idx = torch.round((values.float() + C) / (2 * C) * (2 ** bits - 1)).clamp(0, 2 ** bits - 1).to(torch.int64)
    st = opt.state.setdefault(p, {})
    st["step"] = st.get("step", torch.zeros((), dtype=torch.float32))
    st["buf_packed"], _ = _pack_bits(idx, bits)
    if g["ed_norm"] == "rms" and "gms" not in st:
        st["gms"] = torch.zeros(())


def ed_grid(bits, C=1.0):
    """The 2^bits uniform levels over [-C, C] of the ED buffer (paper Sec. 3)."""
    return torch.linspace(-C, C, 2 ** bits, dtype=torch.float64)


def _cv_nonzero(x):
    """Coefficient of variation (population std / mean) over the nonzero entries of the last dim of x [..., k]."""
    nz = (x > 0).to(x.dtype)
    cnt = nz.sum(-1).clamp_min(1.0)
    mean = x.sum(-1) / cnt
    var = (((x - mean.unsqueeze(-1)) ** 2) * nz).sum(-1) / cnt
    return var.sqrt() / mean.clamp_min(1e-30)


def meq_normalise(U):
    """MeqMuon's equilibration of an orthogonalised update U [..., m, n] (Eq. 7 to 11): rows to unit RMS when the
    row RMS values vary at least as much as the column ones, else columns to unit RMS; per matrix."""
    r = U.pow(2).mean(-1).sqrt()
    c = U.pow(2).mean(-2).sqrt()
    use_rows = (_cv_nonzero(r) >= _cv_nonzero(c)).reshape(*U.shape[:-2], 1, 1)
    Nr = U / torch.where(r > 0, r, torch.ones_like(r)).unsqueeze(-1)
    Nc = U / torch.where(c > 0, c, torch.ones_like(c)).unsqueeze(-2)
    return torch.where(use_rows, Nr, Nc)


def _orth(B):
    return newton_schulz(B, steps=5)


def _shape_scale(p):
    """Muon's shape factor sqrt(max(1, m/n)) of the update, for the last two dims."""
    m_, n_ = p.shape[-2], p.shape[-1]
    return max(1.0, m_ / n_) ** 0.5


# ------------------------------------------------------------------------------------------------
# ResQAdam helpers (arXiv 2611.08924)


def _resqadam_top_r_svd(M, r, gen=None, q_iter=4):
    """Batched top-r singular vectors (U [..., R, r], V [..., C, r]) of M [..., R, C] in F32.
    Uses subspace iteration + QR + Rayleigh-Ritz SVD of the r x r core, so it stays fast and
    memory-light on 3-D MoE stacks and is exact whenever r == min(R, C)."""
    batch = M.shape[:-2]
    R, C = M.shape[-2], M.shape[-1]
    r = min(int(r), R, C)
    if r == min(R, C) and max(R, C) <= 64:
        U_full, _, Vh_full = torch.linalg.svd(M, full_matrices=False)
        U = U_full[..., :, :r].contiguous()
        V = Vh_full[..., :r, :].transpose(-2, -1).contiguous()
    else:
        V_w = torch.empty(*batch, C, r, dtype=torch.float32, device=M.device)
        V_w.uniform_(-1.0, 1.0, generator=gen)
        V_w, _ = torch.linalg.qr(V_w, mode="reduced")
        M_T = M.transpose(-2, -1)
        for _ in range(q_iter):
            U_w, _ = torch.linalg.qr(M @ V_w, mode="reduced")
            V_w, _ = torch.linalg.qr(M_T @ U_w, mode="reduced")
        B = U_w.transpose(-2, -1) @ (M @ V_w)
        W_U, _, W_Vh = torch.linalg.svd(B, full_matrices=False)
        U = (U_w @ W_U).contiguous()
        V = (V_w @ W_Vh.transpose(-2, -1)).contiguous()
    # Canonical sign: make the max-abs entry of each column of V positive (flip matching U column)
    idx = V.abs().argmax(dim=-2, keepdim=True)
    sgn = torch.where(V.gather(-2, idx) < 0, -1.0, 1.0)
    U = U * sgn
    V = V * sgn
    return U, V


def _bf16_sr_write(p, target_f32, gen=None):
    """Unbiased stochastic rounding from FP32 `target_f32` into BF16 parameter `p` in place."""
    bits = target_f32.view(torch.int32)
    is_fin = (bits & 0x7F800000) < 0x7F800000
    rnd = torch.randint(0, 65536, target_f32.shape, dtype=torch.int32, device=target_f32.device, generator=gen)
    rounded = bits + rnd
    no_ovf = (rounded & 0x7F800000) < 0x7F800000
    sr_bf16 = (rounded & ~0xFFFF).view(torch.float32).to(torch.bfloat16)
    rn_bf16 = target_f32.to(torch.bfloat16)
    p.copy_(torch.where(is_fin & no_ovf, sr_bf16, rn_bf16))


# ------------------------------------------------------------------------------------------------
# 4-bit ZIP-SR AdamW (arXiv 2610.12444) and Cautious masking (arXiv 2411.16085)

_NF4_LEVELS = torch.tensor(
    [-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
     -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
     0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
     0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0],
    dtype=torch.float32,
)
_V4_LEVELS = (torch.arange(16, dtype=torch.float32) / 15.0) ** 2


def _pack_u4(q):
    q = q.reshape(-1, 2)
    return ((q[:, 0] & 0xF) | ((q[:, 1] & 0xF) << 4)).to(torch.uint8)


def _unpack_u4(packed):
    lo = (packed & 0xF).to(torch.int64)
    hi = ((packed >> 4) & 0xF).to(torch.int64)
    return torch.stack([lo, hi], dim=1).reshape(-1)


def _cautious_scale(upd, grad, eps=1e-8):
    """Cautious Optimizers (arXiv 2411.16085): mask = I(upd * grad > 0), rescale by 1 / (mean(mask) + eps)."""
    mask = (upd * grad > 0).to(upd.dtype)
    dims = (-2, -1) if upd.ndim >= 2 else None
    return upd * (mask / mask.mean(dim=dims, keepdim=True).clamp_min(eps))


# ------------------------------------------------------------------------------------------------
# 8-bit block-wise states


def _blocks(x, block):
    """Flatten to F32 [n_blocks, block], zero padded."""
    f = x.reshape(-1).float()
    pad = (-f.numel()) % block
    if pad:
        f = torch.cat([f, f.new_zeros(pad)])
    return f.reshape(-1, block)


def quantize(x, block, signed, gen):
    """Block-wise 8-bit code of x with square-root companding and stochastic rounding.

    value = sign * absmax * (q / levels)^2 : the resolution is finest near zero, where the second
    moment of most elements lives. Stochastic rounding keeps the EMA unbiased: with nearest
    rounding an update smaller than half a level (b2 = 0.999 gives 0.1 %) would round back to the
    stored value and the state would go stale. Returns (q, absmax)."""
    b = _blocks(x, block)
    amax = b.abs().amax(1, keepdim=True)
    levels = 127.0 if signed else 255.0
    y = (b.abs() / amax.clamp_min(1e-30)).sqrt() * levels
    q = torch.floor(y + torch.rand(y.shape, generator=gen, device=y.device)).clamp_(0, levels)
    if signed:
        q = torch.where(b < 0, -q, q).to(torch.int8)
    else:
        q = q.to(torch.uint8)
    return q.reshape(-1), amax.reshape(-1)


def dequantize(q, amax, numel, block, signed):
    levels = 127.0 if signed else 255.0
    f = q.reshape(-1, block).float() / levels
    out = torch.sign(f) * f * f * amax.reshape(-1, 1)
    return out.reshape(-1)[:numel]


# ------------------------------------------------------------------------------------------------


class LBOpt(torch.optim.Optimizer):
    def __init__(self, groups, lr=1e-4, seed=0, block=BLOCK, use_triton=False):
        """groups: list of dicts {"params": [...], "rule": one of RULES, optional lr, betas, eps,
        weight_decay}. `seed` makes the stochastic rounding of adamw8bit a pure function of
        (seed, parameter index, step): identical on every rank and after a resume.
        `use_triton=True` dispatches `adamw`, `adamw8bit`, and `adamw4bit` on CUDA/ROCm to single-pass
        fused Triton kernels (triton_opt.py, ~4.6-7.0x faster than eager PyTorch)."""
        defaults = dict(lr=lr, betas=None, eps=1e-8, weight_decay=0.0, rule="adamw", ed_bits=4, ed_C=1.0, ed_cap=0.25,
                        ed_deterministic=False, ed_norm="none", nesterov=False,
                        resqadam_rank=32, resqadam_interval=400, sr_bf16=False, cautious=False)
        super().__init__(groups, defaults)
        for g in self.param_groups:
            if g["rule"] not in RULES:
                raise ValueError(f"unknown rule {g['rule']!r}")
            if g["betas"] is None:
                g["betas"] = _DEFAULT_BETAS[g["rule"]]
            if g["rule"] == "ed":
                if g["ed_C"] != 1.0:
                    raise ValueError("ED threshold must align with the top grid level: ed_C must be 1.0 (threshold "
                                     "alignment, arXiv 2610.34566 Sec. 5.1)")
                if not 2 <= g["ed_bits"] <= 8:
                    raise ValueError("ed_bits must be in 2..8")
                if g["weight_decay"]:
                    raise ValueError("ed has no latent weight to decay: weight_decay must be 0")
        self.seed, self.block = int(seed), int(block)
        self.use_triton = bool(use_triton)
        self._index = {p: i for i, p in enumerate(p for g in self.param_groups for p in g["params"])}
        self._gen = {}
        self._flips, self._flip_n = {}, 0  # ED diagnostics (not state): fired weights / weights seen since last read
        self.fused = False

    # --- one parameter ---------------------------------------------------------------------
    def _generator(self, p, step):
        key = p.device
        if key not in self._gen:
            self._gen[key] = torch.Generator(device=p.device)
        g = self._gen[key]
        g.manual_seed((self.seed * 1000003 + self._index[p] * 7919 + int(step)) & 0x7FFFFFFFFFFFFFFF)
        return g

    @torch.no_grad()
    def step_param(self, group, p):
        grad = p.grad
        if grad is None:
            return
        lr, (b1, b2), eps, wd, rule = group["lr"], group["betas"], group["eps"], group["weight_decay"], group["rule"]
        st = self.state[p]
        cautious = bool(group.get("cautious", False))
        sr_bf16 = bool(group.get("sr_bf16", False))

        # Fast single-pass fused Triton path on CUDA/ROCm when enabled
        if self.use_triton and rule in ("adamw", "adamw8bit", "adamw4bit", "lion", "lion8bit", "lion4bit"):
            import triton_opt as _to
            if _to.triton_can_step(p, self.block):
                n, B = p.numel(), self.block
                if not st:
                    st["step"] = torch.zeros((), dtype=torch.float32, device=p.device)
                    if rule == "adamw":
                        st["exp_avg"] = torch.zeros_like(p)
                        st["exp_avg_sq"] = torch.zeros_like(p)
                    elif rule == "adamw8bit":
                        nb = -(-n // B)
                        st["m_q"] = torch.zeros(nb * B, dtype=torch.int8, device=p.device)
                        st["m_s"] = torch.zeros(nb, dtype=torch.float32, device=p.device)
                        st["v_q"] = torch.zeros(nb * B, dtype=torch.uint8, device=p.device)
                        st["v_s"] = torch.zeros(nb, dtype=torch.float32, device=p.device)
                    elif rule == "adamw4bit":
                        nb = -(-n // B)
                        st["m_q4"] = torch.zeros((nb * B) // 2, dtype=torch.uint8, device=p.device)
                        st["m_s"] = torch.zeros(nb, dtype=torch.float32, device=p.device)
                        st["v_q4"] = torch.zeros((nb * B) // 2, dtype=torch.uint8, device=p.device)
                        st["v_s"] = torch.zeros(nb, dtype=torch.float32, device=p.device)
                    elif rule == "lion":
                        st["exp_avg"] = torch.zeros_like(p)
                    elif rule == "lion8bit":
                        nb = -(-n // B)
                        st["m_q"] = torch.zeros(nb * B, dtype=torch.int8, device=p.device)
                        st["m_s"] = torch.zeros(nb, dtype=torch.float16, device=p.device)
                    elif rule == "lion4bit":
                        nb = -(-n // B)
                        st["m_q4"] = torch.zeros((nb * B) // 2, dtype=torch.uint8, device=p.device)
                        st["m_s"] = torch.zeros(nb, dtype=torch.float16, device=p.device)
                st["step"] += 1
                t = int(st["step"].item())
                p_seed = (self.seed + self._index[p] * 7919) & 0x7FFFFFFF
                if rule == "adamw":
                    _to.triton_step_adamw(
                        p, grad, st["exp_avg"], st["exp_avg_sq"],
                        step=t, lr=lr, b1=b1, b2=b2, eps=eps, wd=wd,
                        cautious=cautious, sr_bf16=sr_bf16, seed=p_seed,
                    )
                elif rule == "adamw8bit":
                    _to.triton_step_adamw8bit(
                        p, grad, st["m_q"], st["m_s"], st["v_q"], st["v_s"],
                        step=t, lr=lr, b1=b1, b2=b2, eps=eps, wd=wd,
                        block=B, cautious=cautious, sr_bf16=sr_bf16, seed=p_seed,
                    )
                elif rule == "adamw4bit":
                    _to.triton_step_adamw4bit(
                        p, grad, st["m_q4"], st["m_s"], st["v_q4"], st["v_s"],
                        step=t, lr=lr, b1=b1, b2=b2, eps=eps, wd=wd,
                        block=B, cautious=cautious, sr_bf16=sr_bf16, seed=p_seed,
                    )
                elif rule == "lion":
                    _to.triton_step_lion(
                        p, grad, st["exp_avg"],
                        step=t, lr=lr, b1=b1, b2=b2, wd=wd,
                        cautious=cautious, sr_bf16=sr_bf16, seed=p_seed,
                    )
                elif rule == "lion8bit":
                    _to.triton_step_lion8bit(
                        p, grad, st["m_q"], st["m_s"],
                        step=t, lr=lr, b1=b1, b2=b2, wd=wd,
                        block=B, cautious=cautious, sr_bf16=sr_bf16, seed=p_seed,
                    )
                elif rule == "lion4bit":
                    _to.triton_step_lion4bit(
                        p, grad, st["m_q4"], st["m_s"],
                        step=t, lr=lr, b1=b1, b2=b2, wd=wd,
                        block=B, cautious=cautious, sr_bf16=sr_bf16, seed=p_seed,
                    )
                return

        grad = grad.float() if grad.dtype != torch.float32 else grad
        if wd and not (rule in ("adamw", "resqadam", "adamw4bit", "adamw8bit", "lion", "lion8bit", "lion4bit") and p.dtype == torch.bfloat16 and sr_bf16):
            p.mul_(1.0 - lr * wd)
        if rule == "adamw":
            if not st:
                st["step"] = torch.zeros((), dtype=torch.float32, device=p.device)
                st["exp_avg"] = torch.zeros_like(p)
                st["exp_avg_sq"] = torch.zeros_like(p)
            st["step"] += 1
            t = float(st["step"])
            m = st["exp_avg"].float().lerp_(grad, 1.0 - b1)
            v = st["exp_avg_sq"].float().mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
            st["exp_avg"].copy_(m.to(st["exp_avg"].dtype))
            st["exp_avg_sq"].copy_(v.to(st["exp_avg_sq"].dtype))
            denom = (v.sqrt() / math.sqrt(1.0 - b2 ** t)).add_(eps)
            upd = (m / (1.0 - b1 ** t)) / denom
            if cautious:
                upd = _cautious_scale(upd, grad, eps=eps)
            if p.dtype == torch.bfloat16 and sr_bf16:
                target = p.float()
                if wd:
                    target.mul_(1.0 - lr * wd)
                target.add_(upd, alpha=-lr)
                _bf16_sr_write(p, target, gen=self._generator(p, int(t) + 1000000007))
            else:
                p.add_(upd.to(p.dtype), alpha=-lr)
        elif rule == "lion":
            if not st:
                st["exp_avg"] = torch.zeros_like(p)
            m = st["exp_avg"].float()
            upd = torch.sign(m * b1 + grad * (1.0 - b1))
            if cautious:
                upd = _cautious_scale(upd, grad, eps=eps)
            if p.dtype == torch.bfloat16 and sr_bf16:
                target = p.float()
                if wd:
                    target.mul_(1.0 - lr * wd)
                target.add_(upd, alpha=-lr)
                _bf16_sr_write(p, target, gen=self._generator(p, 1000000007))
            else:
                p.add_(upd.to(p.dtype), alpha=-lr)
            st["exp_avg"].copy_((m * b2 + grad * (1.0 - b2)).to(st["exp_avg"].dtype))
        elif rule == "lion8bit":
            n, B = p.numel(), self.block
            nb = -(-n // B)
            if not st:
                st["step"] = torch.zeros((), dtype=torch.float32, device=p.device)
                st["m_q"] = torch.zeros(nb * B, dtype=torch.int8, device=p.device)
                st["m_s"] = torch.zeros(nb, dtype=torch.float16, device=p.device)
            st["step"] += 1
            t = int(st["step"].item())
            m_old = dequantize(st["m_q"], st["m_s"].float(), n, B, signed=True).view_as(p)
            upd = torch.sign(m_old * b1 + grad * (1.0 - b1))
            if cautious:
                upd = _cautious_scale(upd, grad, eps=eps)
            if p.dtype == torch.bfloat16 and sr_bf16:
                target = p.float()
                if wd:
                    target.mul_(1.0 - lr * wd)
                target.add_(upd, alpha=-lr)
                _bf16_sr_write(p, target, gen=self._generator(p, t + 1000000007))
            else:
                p.add_(upd.to(p.dtype), alpha=-lr)
            m_new = m_old * b2 + grad * (1.0 - b2)
            mq, ms = quantize(m_new, B, signed=True, gen=self._generator(p, t * 2))
            st["m_q"].copy_(mq.reshape(-1))
            st["m_s"].copy_(ms.to(torch.float16))
        elif rule == "lion4bit":
            n, B = p.numel(), self.block
            nb = -(-n // B)
            nf4 = _NF4_LEVELS.to(p.device)
            if not st:
                st["step"] = torch.zeros((), dtype=torch.float32, device=p.device)
                st["m_q4"] = torch.zeros((nb * B) // 2, dtype=torch.uint8, device=p.device)
                st["m_s"] = torch.zeros(nb, dtype=torch.float16, device=p.device)
            st["step"] += 1
            t = int(st["step"].item())
            mq_i = _unpack_u4(st["m_q4"]).reshape(nb, B)
            m_old = (nf4[mq_i] * st["m_s"].float().unsqueeze(1)).reshape(-1)[:n].view_as(p)
            upd = torch.sign(m_old * b1 + grad * (1.0 - b1))
            if cautious:
                upd = _cautious_scale(upd, grad, eps=eps)
            if p.dtype == torch.bfloat16 and sr_bf16:
                target = p.float()
                if wd:
                    target.mul_(1.0 - lr * wd)
                target.add_(upd, alpha=-lr)
                _bf16_sr_write(p, target, gen=self._generator(p, t + 1000000007))
            else:
                p.add_(upd.to(p.dtype), alpha=-lr)
            m_new = (m_old * b2 + grad * (1.0 - b2)).reshape(-1)
            pad = nb * B - n
            mb = torch.cat([m_new, m_new.new_zeros(pad)]).reshape(nb, B) if pad else m_new.reshape(nb, B)
            ms = mb.abs().amax(dim=1)
            mn = (mb / ms.clamp_min(1e-30).unsqueeze(1)).clamp(-1.0, 1.0)
            idx_hi = torch.bucketize(mn, nf4).clamp(1, 15)
            idx_lo = idx_hi - 1
            m_code = torch.where((mn - nf4[idx_lo]) >= (nf4[idx_hi] - mn), idx_hi, idx_lo).to(torch.uint8)
            m_code = torch.where(ms.unsqueeze(1) <= 1e-30, torch.full_like(m_code, 7), m_code)
            st["m_q4"] = _pack_u4(m_code)
            st["m_s"] = ms.to(torch.float16)
        elif rule == "adafactor":
            if not st:
                st["step"] = torch.zeros((), dtype=torch.float32, device=p.device)
                if p.ndim >= 2:  # [..., rows, cols]: one row and one column vector per leading index
                    st["row"] = torch.zeros(p.shape[:-1], device=p.device)
                    st["col"] = torch.zeros(p.shape[:-2] + p.shape[-1:], device=p.device)
                else:  # 1-D: nothing to factor
                    st["v"] = torch.zeros_like(p)
            st["step"] += 1
            t = float(st["step"])
            beta = 1.0 - t ** -0.8  # Shazeer and Stern: the decay rate rises with the step, no bias correction
            g2 = grad * grad + 1e-30
            if p.ndim >= 2:
                st["row"].mul_(beta).add_(g2.mean(-1), alpha=1.0 - beta)
                st["col"].mul_(beta).add_(g2.mean(-2), alpha=1.0 - beta)
                # col / mean(row) first: an expert no token reached has row, col ~ 1e-30 and their product
                # underflows F32 to 0 (rsqrt -> inf, 0 * inf -> NaN); the quotient stays ~1
                cn = st["col"] / st["row"].mean(-1, keepdim=True).clamp_min(1e-30)
                v = st["row"].unsqueeze(-1) * cn.unsqueeze(-2)
                u = grad * torch.rsqrt(v.clamp_min(1e-30))
                rms = u.pow(2).mean(dim=(-2, -1), keepdim=True).sqrt()  # per matrix (per expert)
            else:
                st["v"].mul_(beta).add_(g2, alpha=1.0 - beta)
                u = grad * torch.rsqrt(st["v"])
                rms = u.pow(2).mean().sqrt()
            u = u / rms.clamp_min(1.0)  # update clipping, threshold d = 1
            p.add_(u, alpha=-lr)
        elif rule == "adamw8bit":
            n, B = p.numel(), self.block
            if not st:
                st["step"] = torch.zeros((), dtype=torch.float32, device=p.device)
                nb = -(-n // B)
                st["m_q"] = torch.zeros(nb * B, dtype=torch.int8, device=p.device)
                st["m_s"] = torch.zeros(nb, device=p.device)
                st["v_q"] = torch.zeros(nb * B, dtype=torch.uint8, device=p.device)
                st["v_s"] = torch.zeros(nb, device=p.device)
            st["step"] += 1
            t = float(st["step"])
            m = dequantize(st["m_q"], st["m_s"], n, B, True).reshape(p.shape).lerp_(grad, 1.0 - b1)
            v = dequantize(st["v_q"], st["v_s"], n, B, False).reshape(p.shape).mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
            gen = self._generator(p, t)
            st["m_q"], st["m_s"] = quantize(m, B, True, gen)
            st["v_q"], st["v_s"] = quantize(v, B, False, gen)
            # a second moment that rounds to the zero level would divide by eps alone: floor it at
            # a quarter of the smallest nonzero level of its block (the scale of the codes just stored,
            # which is the scale of the v used here: v_s is the absmax of this very v)
            floor = (0.5 / 255.0) ** 2 * st["v_s"].repeat_interleave(B)[:n].reshape(p.shape)
            denom = (torch.maximum(v, floor).sqrt() / math.sqrt(1.0 - b2 ** t)).add_(eps)
            upd = (m / (1.0 - b1 ** t)) / denom
            if group.get("cautious", False):
                upd = _cautious_scale(upd, grad, eps=eps)
            if p.dtype == torch.bfloat16 and group.get("sr_bf16", False):
                target = p.float()
                if wd:
                    target.mul_(1.0 - lr * wd)
                target.add_(upd, alpha=-lr)
                _bf16_sr_write(p, target, gen=self._generator(p, int(t) + 1000000007))
            else:
                p.add_(upd, alpha=-lr)
        elif rule == "adamw4bit":
            # ZIP-SR 4-bit AdamW (arXiv 2610.12444): packed 4-bit NF4 first moment + zero-inclusive 4-bit
            # second moment with stochastic rounding in preconditioner space phi(v) = 1 / (sqrt(v/bc2) + eps).
            n, B = p.numel(), self.block
            nb = -(-n // B)
            nf4 = _NF4_LEVELS.to(p.device)
            v4 = _V4_LEVELS.to(p.device)
            if not st:
                st["step"] = torch.zeros((), dtype=torch.float32, device=p.device)
                st["m_q4"] = torch.zeros((nb * B) // 2, dtype=torch.uint8, device=p.device)
                st["m_s"] = torch.zeros(nb, dtype=torch.float32, device=p.device)
                st["v_q4"] = torch.zeros((nb * B) // 2, dtype=torch.uint8, device=p.device)
                st["v_s"] = torch.zeros(nb, dtype=torch.float32, device=p.device)
            st["step"] += 1
            t = float(st["step"])
            mq_i = _unpack_u4(st["m_q4"]).reshape(nb, B)
            vq_i = _unpack_u4(st["v_q4"]).reshape(nb, B)
            m = (nf4[mq_i] * st["m_s"].unsqueeze(1)).reshape(-1)[:n]
            v = (v4[vq_i] * st["v_s"].unsqueeze(1)).reshape(-1)[:n]
            gf = torch.where(torch.isfinite(grad), grad, torch.zeros_like(grad)).reshape(-1)
            m = m.mul(b1).add(gf, alpha=1.0 - b1)
            v = v.mul(b2).addcmul(gf, gf, value=1.0 - b2)
            bc1, bc2 = 1.0 - b1 ** t, 1.0 - b2 ** t
            upd = ((m / bc1) / ((v / bc2).clamp_min(0.0).sqrt() + eps)).reshape(p.shape)
            if group.get("cautious", False):
                upd = _cautious_scale(upd, gf.reshape(p.shape), eps=eps)
            if p.dtype == torch.bfloat16 and group.get("sr_bf16", False):
                target = p.float()
                if wd:
                    target.mul_(1.0 - lr * wd)
                target.add_(upd, alpha=-lr)
                _bf16_sr_write(p, target, gen=self._generator(p, int(t) + 1000000007))
            else:
                p.add_(upd, alpha=-lr)
            # Quantize m -> 4-bit NF4 and v -> 4-bit ZIP-SR
            pad = nb * B - n
            mb = torch.cat([m, m.new_zeros(pad)]).reshape(nb, B) if pad else m.reshape(nb, B)
            ms = mb.abs().amax(dim=1)
            mn = (mb / ms.clamp_min(1e-30).unsqueeze(1)).clamp(-1.0, 1.0)
            idx_hi = torch.bucketize(mn, nf4).clamp(1, 15)
            idx_lo = idx_hi - 1
            m_code = torch.where((mn - nf4[idx_lo]) >= (nf4[idx_hi] - mn), idx_hi, idx_lo).to(torch.uint8)
            m_code = torch.where(ms.unsqueeze(1) <= 1e-30, torch.full_like(m_code, 7), m_code)
            st["m_q4"] = _pack_u4(m_code)
            st["m_s"] = ms
            vb = torch.cat([v, v.new_zeros(pad)]).reshape(nb, B) if pad else v.reshape(nb, B)
            vs = vb.amax(dim=1)
            vn = (vb / vs.clamp_min(1e-30).unsqueeze(1)).clamp(0.0, 1.0)
            k_lo = (vn.sqrt() * 15.0).floor().to(torch.int64).clamp(0, 14)
            k_hi = k_lo + 1
            inv_sbc2 = 1.0 / math.sqrt(bc2)
            phi_lo = 1.0 / ((v4[k_lo] * vs.unsqueeze(1)).sqrt() * inv_sbc2 + eps)
            phi_hi = 1.0 / ((v4[k_hi] * vs.unsqueeze(1)).sqrt() * inv_sbc2 + eps)
            phi_v = 1.0 / (vb.clamp_min(0.0).sqrt() * inv_sbc2 + eps)
            p_hi = ((phi_lo - phi_v) / (phi_lo - phi_hi).clamp_min(1e-30)).clamp(0.0, 1.0)
            u_r = torch.rand(p_hi.shape, generator=self._generator(p, t), device=p.device)
            v_code = torch.where(u_r < p_hi, k_hi, k_lo).to(torch.uint8)
            v_code = torch.where((vb <= 0.0) | (vs.unsqueeze(1) <= 1e-30), torch.zeros_like(v_code), v_code)
            st["v_q4"] = _pack_u4(v_code)
            st["v_s"] = vs
        elif rule == "ed":
            # Error diffusion (arXiv 2610.34566, Algorithm 1). The parameter holds the sign, +-1; the
            # buffer e is b-bit (levels of ed_grid), bit-packed in the state. No latent weight, no moment.
            bits, C, cap = group["ed_bits"], group["ed_C"], group["ed_cap"]
            n = p.numel()
            if "buf_packed" not in st:
                st["step"] = torch.zeros((), dtype=torch.float32, device=p.device)
                # a zero buffer is not on an even grid: round 0 stochastically onto the two central levels
                # (unbiased, E[e] = 0), seeded like every other draw of this optimizer
                pos0 = (2 ** bits - 1) / 2.0
                u0 = torch.rand(n, generator=self._generator(p, 0), device=p.device)
                idx0 = torch.floor(torch.tensor(pos0, device=p.device)) + (u0 < (pos0 - math.floor(pos0))).float()
                st["buf_packed"], _ = _pack_bits(idx0.to(torch.int64), bits)
                if group["ed_norm"] == "rms":
                    st["gms"] = torch.zeros((), device=p.device)
            st["step"] += 1
            t_step = int(st["step"])
            levels = ed_grid(bits, C).to(p.device, torch.float32)
            e = levels[_unpack_bits(st["buf_packed"], n, bits).to(p.device)].reshape(p.shape)
            s = 1.0  # the paper's per-layer scale s is folded into lr (ed_norm = none)
            if group["ed_norm"] == "rms":  # deviation: s = running RMS of this tensor's gradient (bias corrected)
                st["gms"].mul_(0.99).add_(grad.pow(2).mean(), alpha=0.01)
                s = (st["gms"] / (1.0 - 0.99 ** t_step)).sqrt().clamp_min(1e-30)
            u = (-lr * grad / s).clamp(-cap, cap)
            t = e + u
            w = p
            fire = ((torch.sign(t) != torch.where(w >= 0, 1.0, -1.0)) & (t.abs() >= 1.0))
            w_new = torch.where(fire, -w, w)
            resid = (t - 2.0 * fire.to(t.dtype) * torch.sign(t)).clamp(-C, C)
            if group.get("ed_deterministic", False):
                idx = torch.round((resid + C) / (2 * C) * (2 ** bits - 1)).clamp(0, 2 ** bits - 1)
            else:
                gen = self._generator(p, t_step)
                pos = (resid + C) / (2 * C) * (2 ** bits - 1)
                lo = pos.floor()
                frac = pos - lo
                idx = (lo + (torch.rand(pos.shape, generator=gen, device=pos.device) < frac).float()).clamp(0, 2 ** bits - 1)
            st["buf_packed"], _ = _pack_bits(idx.to(torch.int64), bits)
            self._flips[p.device] = self._flips.get(p.device, 0) + fire.sum()
            self._flip_n += n
            p.copy_(w_new)
        elif rule == "muon":
            # Muon (Jordan et al.): B = mu B + G, U = NS5(B), update -lr * sqrt(max(1, m/n)) U.
            # Nesterov off (the pseudocode of arXiv 2609.35701 Eq. 10 without the look-ahead).
            if not st:
                st["momentum"] = torch.zeros_like(p)
            B = st["momentum"]
            B.mul_(b1).add_(grad)
            U = _orth(grad + b1 * B if group["nesterov"] else B)
            p.add_(U * _shape_scale(p), alpha=-lr)
        elif rule == "normuon":
            # NorMuon (arXiv 2510.05491, Algorithm 1): momentum, NS5, neuron-wise second moment of the
            # orthogonalised rows, row normalisation, rescaling to 0.2 * lr * sqrt(mn) / ||.||_F.
            if not st:
                st["momentum"] = torch.zeros_like(p)
                st["v"] = torch.zeros(p.shape[:-1], device=p.device)
            B = st["momentum"]
            B.mul_(b1).add_(grad, alpha=1.0 - b1)
            O = _orth(B)
            st["v"].mul_(b2).add_((O * O).mean(-1), alpha=1.0 - b2)
            Oh = O / (st["v"].sqrt().unsqueeze(-1) + group["eps"])
            m_, n_ = p.shape[-2], p.shape[-1]
            eta_hat = 0.2 * lr * math.sqrt(m_ * n_) / Oh.flatten(-2).norm(dim=-1).clamp_min(1e-30)
            p.add_(Oh * eta_hat.reshape(*eta_hat.shape, 1, 1), alpha=-1.0)
        elif rule == "meqmuon":
            # MeqMuon (arXiv 2609.35701, Algorithm 1, 2-D hidden weights): B = mu B + G (no second moment);
            # U = NS5(B); normalise U by its row RMS (N_r) when the coefficient of variation of the row RMS is
            # at least that of the column RMS (gamma_r >= gamma_c), else by its column RMS (N_c), per matrix
            # (per expert); update -lr * rho * U~ with rho = 0.2.
            if not st:
                st["momentum"] = torch.zeros_like(p)
            B = st["momentum"]
            B.mul_(b1).add_(grad)
            U = _orth(grad + b1 * B if group["nesterov"] else B)
            p.add_(meq_normalise(U), alpha=-lr * MUON_RHO)
        elif rule == "resqadam":
            # ResQAdam (arXiv 2611.08924, Algorithms 1-3 & Appendix A):
            # Dense BF16 momentum M_t (2 B/param) + top-r SVD principal subspace projected Adam +
            # norm-matched residual sign update fused by momentum energy ratios.
            if p.ndim < 2:
                raise ValueError(f"resqadam requires a >=2-D matrix parameter, got shape {tuple(p.shape)}")
            batch = p.shape[:-2]
            R, C = p.shape[-2], p.shape[-1]
            r = min(max(1, int(group["resqadam_rank"])), R, C)
            tau = max(1, int(group["resqadam_interval"]))
            if not st:
                st["step"] = torch.zeros((), dtype=torch.float32, device=p.device)
                st["m_bf16"] = torch.zeros(p.shape, dtype=torch.bfloat16, device=p.device)
                st["u_sub"] = torch.zeros(*batch, R, r, dtype=torch.float32, device=p.device)
                st["v_sub"] = torch.zeros(*batch, C, r, dtype=torch.float32, device=p.device)
                st["m_proj"] = torch.zeros(*batch, r, r, dtype=torch.float32, device=p.device)
                st["v_proj"] = torch.zeros(*batch, r, r, dtype=torch.float32, device=p.device)
            st["step"] += 1
            t_int = int(st["step"])
            grad_fin = torch.where(torch.isfinite(grad), grad, torch.zeros_like(grad))
            # 1. Dense BF16 momentum update (Eq. 1)
            M = st["m_bf16"].float().mul_(b1).add_(grad_fin, alpha=1.0 - b1).to(torch.bfloat16)
            st["m_bf16"].copy_(M)
            M_f32 = M.float()
            # 2. Periodic subspace refresh (every tau steps) + LDAdam transport (Eqs. 9-16)
            if (t_int - 1) % tau == 0:
                gen = self._generator(p, t_int)
                U_new, V_new = _resqadam_top_r_svd(M_f32, r, gen=gen)
                if t_int > 1:
                    U_old, V_old = st["u_sub"], st["v_sub"]
                    P = U_new.transpose(-2, -1) @ U_old
                    Q = V_old.transpose(-2, -1) @ V_new
                    bc1_prev = 1.0 - b1 ** (t_int - 1)
                    bc2_prev = 1.0 - b2 ** (t_int - 1)
                    mh_old = st["m_proj"] / bc1_prev
                    vh_old = st["v_proj"] / bc2_prev
                    mh_new = P @ mh_old @ Q
                    var_old = vh_old - mh_old * mh_old
                    vh_new = ((P * P) @ var_old @ (Q * Q) + mh_new * mh_new).clamp_min_(0.0)
                    st["m_proj"].copy_(mh_new * bc1_prev)
                    st["v_proj"].copy_(vh_new * bc2_prev)
                st["u_sub"].copy_(U_new)
                st["v_sub"].copy_(V_new)
            U, V = st["u_sub"], st["v_sub"]
            # 3. Projected Adam in principal coordinate space (Algorithm 2, Eqs. 17-19)
            G_par = U.transpose(-2, -1) @ (grad_fin @ V)
            st["m_proj"].mul_(b1).add_(G_par, alpha=1.0 - b1)
            st["v_proj"].mul_(b2).addcmul_(G_par, G_par, value=1.0 - b2)
            m_hat = st["m_proj"] / (1.0 - b1 ** t_int)
            v_hat = st["v_proj"] / (1.0 - b2 ** t_int)
            A_hat = m_hat / (v_hat.clamp_min(0.0).sqrt() + eps)
            alpha_r = math.sqrt(R * C) / float(r)
            Delta_par = ((U @ A_hat) @ V.transpose(-2, -1)).mul_(alpha_r)
            # 4. Orthogonal momentum decomposition & energy-aware geometric fusion (Eqs. 3-6)
            C_M = U.transpose(-2, -1) @ (M_f32 @ V)
            M_par = (U @ C_M) @ V.transpose(-2, -1)
            M_perp = M_f32 - M_par
            norm_M = M_f32.flatten(-2).norm(dim=-1)
            norm_Mp = M_par.flatten(-2).norm(dim=-1)
            norm_Mr = M_perp.flatten(-2).norm(dim=-1)
            rho_par = (norm_Mp / (norm_M + eps)).reshape(*batch, 1, 1)
            rho_perp = norm_Mr / (norm_M + eps)
            D_perp = torch.sign(M_perp)
            norm_Dp = Delta_par.flatten(-2).norm(dim=-1)
            norm_D = D_perp.flatten(-2).norm(dim=-1)
            scale_perp = (rho_perp * norm_Dp / (norm_D + eps)).reshape(*batch, 1, 1)
            Delta = Delta_par.mul_(rho_par).addcmul_(D_perp, scale_perp)
            if group.get("cautious", False):
                Delta = _cautious_scale(Delta, grad_fin, eps=eps)
            if p.dtype == torch.bfloat16 and group.get("sr_bf16", False):
                target = p.float()
                if wd:
                    target.mul_(1.0 - lr * wd)
                target.add_(Delta, alpha=-lr)
                _bf16_sr_write(p, target, gen=self._generator(p, t_int + 1000000007))
            else:
                p.add_(Delta, alpha=-lr)
        else:  # pragma: no cover
            raise AssertionError(rule)

    @torch.no_grad()
    def step(self, closure=None):
        if self.fused:  # the updates already ran inside backward
            return None
        loss = closure() if closure is not None else None
        for g in self.param_groups:
            for p in g["params"]:
                self.step_param(g, p)
        return loss

    # --- fused update in backward ----------------------------------------------------------
    def enable_fused(self):
        """Update each parameter inside backward and free its gradient (see the module doc)."""
        group_of = {p: g for g in self.param_groups for p in g["params"]}

        def hook(p):
            self.step_param(group_of[p], p)
            p.grad = None

        self._hooks = [p.register_post_accumulate_grad_hook(hook) for p in group_of]
        self.fused = True

    # --- accounting and checkpoint ---------------------------------------------------------
    def state_bytes(self):
        return state_bytes(self)

    def pop_flip_fraction(self):
        """Fraction of ED sign weights that flipped since the last call (one device sync), or None."""
        if not self._flip_n:
            return None
        f = float(sum(v.float() if torch.is_tensor(v) else v for v in self._flips.values())) / self._flip_n
        self._flips, self._flip_n = {}, 0
        return f

    def state_flat(self, fqn_of):
        """{fqn/key: CPU tensor}, every state tensor with its own dtype."""
        return {f"{fqn_of[p]}/{k}": v.detach().cpu().clone() for p, st in self.state.items() for k, v in st.items()}

    def load_state_flat(self, flat, params_by_fqn):
        by_param = {}
        for k, v in flat.items():
            fqn, _, key = k.rpartition("/")
            by_param.setdefault(fqn, {})[key] = v
        for fqn, p in params_by_fqn.items():
            if fqn not in by_param:
                continue
            self.state[p] = {k: v.to(p.device).clone() for k, v in by_param[fqn].items()}
            if g_rule_is_adafactor(self, p):
                _check_adafactor_state(fqn, self.state[p], p)


def g_rule_is_adafactor(opt, p):
    return any(p is q and g["rule"] == "adafactor" for g in opt.param_groups for q in g["params"])


def _check_adafactor_state(fqn, st, p):
    """A loaded adafactor state must have the layout this parameter's shape needs, else the update
    would broadcast silently (or fail late)."""
    want = ({"row": tuple(p.shape[:-1]), "col": tuple(p.shape[:-2] + p.shape[-1:])} if p.ndim >= 2
            else {"v": tuple(p.shape)})
    got = {k: tuple(st[k].shape) for k in ("row", "col", "v") if k in st}
    if got != want:
        raise ValueError(f"adafactor state of {fqn}: {got} does not fit a parameter of shape {tuple(p.shape)} (expected {want})")


def state_bytes(opt):
    """Bytes held by the optimizer state tensors (any torch optimizer)."""
    return sum(v.numel() * v.element_size() for st in opt.state.values() for v in st.values() if torch.is_tensor(v))


def predict_state_bytes(rule, shape, block=BLOCK, ed_bits=4, resqadam_rank=32):
    """Bytes of the state of one parameter of `shape` under `rule` (the memory model; a test checks
    it against state_bytes of a real optimizer)."""
    n = int(math.prod(shape))
    if rule == "adamw":
        return 8 * n + 4
    if rule == "lion":
        return 4 * n
    if rule == "lion8bit":
        nb = -(-n // block)
        return nb * block + 2 * nb + 4
    if rule == "lion4bit":
        nb = -(-n // block)
        return (nb * block) // 2 + 2 * nb + 4
    if rule == "adafactor":
        if len(shape) < 2:
            return 4 * n + 4
        return 4 * int(math.prod(shape[:-2])) * (shape[-2] + shape[-1]) + 4
    if rule == "adamw8bit":
        nb = -(-n // block)
        return 2 * nb * block + 2 * 4 * nb + 4
    if rule == "adamw4bit":
        nb = -(-n // block)
        return nb * block + 2 * 4 * nb + 4
    if rule == "ed":
        return -(-n * ed_bits // 8) + 4
    if rule == "muon":
        return 4 * n
    if rule == "normuon":
        return 4 * n + 4 * int(math.prod(shape[:-1]))
    if rule == "meqmuon":
        return 4 * n
    if rule == "resqadam":
        R, C = shape[-2], shape[-1]
        L = int(math.prod(shape[:-2]))
        r = min(max(1, int(resqadam_rank)), R, C)
        return 2 * n + 4 * L * (R * r + C * r + 2 * r * r) + 4
    raise ValueError(rule)


def is_scale(name):
    """The scale vectors h, g, l of a factored linear (`pri_h`, `res_g`, ...). In a stack of
    per-expert factors they are [n_expert, d]: 2-D by shape, still vectors per expert."""
    return name.rpartition(".")[2][-2:] in ("_h", "_g", "_l")


def split_groups(named_params, matrix_rule, lr, weight_decay=0.0, betas=None, matrix_lr=None):
    """Groups for LBOpt: the latent factors U, V (2D, or 3D per-expert stacks) with `matrix_rule`,
    everything else (the scale vectors, stacked or not) with adamw."""
    mats = [p for n, p in named_params if p.ndim >= 2 and not is_scale(n)]
    vecs = [p for n, p in named_params if p.ndim < 2 or is_scale(n)]
    groups = []
    if mats:
        groups.append(dict(params=mats, rule=matrix_rule, lr=lr if matrix_lr is None else matrix_lr,
                           weight_decay=weight_decay, betas=betas))
    if vecs:
        groups.append(dict(params=vecs, rule="adamw", lr=lr, weight_decay=0.0, betas=None))
    return groups


def split_groups_ed(named_params, lr, ed_bits=4, ed_C=1.0, ed_cap=0.25):
    """Groups for LBOpt with ED on the sign factors (2-D or 3-D stacks, not scale vectors) and adamw
    on everything else (the scale vectors h, g, l, always F32 AdamW)."""
    mats = [p for n, p in named_params if p.ndim >= 2 and not is_scale(n)]
    vecs = [p for n, p in named_params if p.ndim < 2 or is_scale(n)]
    groups = []
    if mats:
        groups.append(dict(params=mats, rule="ed", lr=lr, ed_bits=ed_bits, ed_C=ed_C, ed_cap=ed_cap))
    if vecs:
        groups.append(dict(params=vecs, rule="adamw", lr=lr, weight_decay=0.0, betas=None))
    return groups


def build_optimizer(name, named_params, lr, weight_decay=0.0, betas=None, fused=False, seed=0, ed_lr=50.0,
                    ed_bits=4, ed_cap=0.25, ed_norm="none", nesterov=False, matrix_lr=None,
                    resqadam_rank=32, resqadam_interval=400, sr_bf16=False, cautious=False,
                    use_triton=False, block=BLOCK, cpu_optim=False):
    """`adamw` without fusion is torch.optim.Adam / AdamW, exactly what qat.py always used. For `ed`, `lr` is
    the AdamW lr of the scale vectors and `ed_lr` the flip learning rate of the sign factors.
    When `cpu_optim=True`, latents use GPU-streamed host-offload exact FP32-master AdamW (offload_opt.py)
    and scales stay on-GPU FP32 AdamW."""
    if cpu_optim:
        import offload_opt as oo
        latents, scales = oo.split_factor_params(named_params)
        mlr = lr if matrix_lr is None else matrix_lr
        groups = []
        if latents:
            groups.append(dict(params=latents, lr=mlr, weight_decay=weight_decay, cpu_state=True,
                               fp32_master=True, bf16_moments=True, sr_write_back=sr_bf16, cautious=cautious))
        if scales:
            groups.append(dict(params=scales, lr=lr, weight_decay=0.0, cpu_state=False,
                               fp32_master=True, sr_write_back=False, cautious=cautious))
        b = betas or _DEFAULT_BETAS["adamw"]
        return oo.OffloadMasterAdamW(groups, lr=lr, betas=b, weight_decay=weight_decay)
    if name not in RULES:
        raise ValueError(f"optimizer {name!r} not in {RULES}")
    params = [p for _, p in named_params]
    if name == "ed":
        groups = split_groups_ed(named_params, lr, ed_bits=ed_bits, ed_cap=ed_cap)
        for g in groups:
            if g["rule"] == "ed":
                g.update(lr=ed_lr, ed_norm=ed_norm)
        opt = LBOpt(groups, lr=lr, seed=seed, block=block)
        if fused:
            opt.enable_fused()
        return opt
    if name == "adamw" and not fused and matrix_lr is None and not cautious and not sr_bf16 and not use_triton:
        b = betas or _DEFAULT_BETAS["adamw"]
        return (torch.optim.AdamW(params, lr=lr, betas=b, weight_decay=weight_decay) if weight_decay
                else torch.optim.Adam(params, lr=lr, betas=b))
    groups = split_groups(named_params, name, lr, weight_decay, betas, matrix_lr=matrix_lr)
    for g in groups:
        if g["rule"] in ("muon", "meqmuon"):
            g["nesterov"] = nesterov
        if g["rule"] == "resqadam":
            g["resqadam_rank"] = int(resqadam_rank)
            g["resqadam_interval"] = int(resqadam_interval)
        g["sr_bf16"] = bool(sr_bf16)
        g["cautious"] = bool(cautious)
    opt = LBOpt(groups, lr=lr, seed=seed, block=block, use_triton=use_triton)
    if fused:
        opt.enable_fused()
    return opt
