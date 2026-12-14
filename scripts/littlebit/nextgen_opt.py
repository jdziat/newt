"""Next-gen memory-efficient optimizers: ADOPT, APOLLO-Mini, Dion, Dion3, MARS-M, Schedule-Free AdamW, CautiousWD, Polar Express."""

from __future__ import annotations

import math

import torch
from torch.optim import Optimizer

# Polar Express (Amsel et al. 2025/2026) 5-step minimax-optimal degree-5 odd polynomial schedule
# on [1e-3, 1] with safety factor 1.01. Bit-identical to ggml_opt_polar_express_coeffs in ggml-opt-step.h.
POLAR_EXPRESS_COEFFS: tuple[tuple[float, float, float], ...] = (
    (8.3864642, -24.3696499, 17.7251165),
    (4.1423074,  -3.0181404,  0.5525975),
    (3.9285941,  -2.8723305,  0.5365259),
    (3.2762506,  -2.4117832,  0.4860086),
    (2.3018249,  -1.6762778,  0.4229524),
)

NS5_EPS: float = 1e-7


def _optimal_quintic(lo: float, hi: float) -> tuple[float, float, float]:
    """Remez minimax odd degree-5 polynomial p(x) = a*x + b*x^3 + c*x^5 approximating 1 on [lo, hi]."""
    x1 = lo + 0.35 * (hi - lo)
    x2 = lo + 0.75 * (hi - lo)
    signs = torch.tensor([-1.0, 1.0, -1.0, 1.0], dtype=torch.float64)
    rhs = torch.ones(4, dtype=torch.float64)
    a = b = c = 0.0
    for _ in range(50):
        pts = torch.tensor([lo, x1, x2, hi], dtype=torch.float64)
        mat = torch.stack([pts, pts ** 3, pts ** 5, -signs], dim=1)
        sol = torch.linalg.solve(mat, rhs)
        a, b, c = float(sol[0]), float(sol[1]), float(sol[2])
        disc = max(0.0, (3.0 * b) ** 2 - 4.0 * (5.0 * c) * a)
        r1 = (-3.0 * b - math.sqrt(disc)) / (10.0 * c)
        r2 = (-3.0 * b + math.sqrt(disc)) / (10.0 * c)
        y1, y2 = sorted([r1, r2])
        x1_n, x2_n = math.sqrt(max(y1, 1e-30)), math.sqrt(max(y2, 1e-30))
        if max(abs(x1_n - x1), abs(x2_n - x2)) < 1e-13:
            x1, x2 = x1_n, x2_n
            break
        x1, x2 = x1_n, x2_n
    pts = torch.tensor([lo, x1, x2, hi], dtype=torch.float64)
    mat = torch.stack([pts, pts ** 3, pts ** 5, -signs], dim=1)
    sol = torch.linalg.solve(mat, rhs)
    return float(sol[0]), float(sol[1]), float(sol[2])


def polar_express_coeffs(
    steps: int = 5,
    l0: float = 1e-3,
    safety: float = 1.01,
) -> list[tuple[float, float, float]]:
    """Return Polar Express minimax degree-5 odd polynomial schedule [(a_k, b_k, c_k), ...]."""
    if steps == 5 and abs(l0 - 1e-3) < 1e-12 and abs(safety - 1.01) < 1e-12:
        return list(POLAR_EXPRESS_COEFFS)
    lo, hi = float(l0), 1.0
    out: list[tuple[float, float, float]] = []
    for k in range(max(1, int(steps))):
        a, b, c = _optimal_quintic(lo, hi)
        s = float(safety) if k < steps - 1 else 1.0
        a_s, b_s, c_s = a / s, b / (s ** 3), c / (s ** 5)
        out.append((a_s, b_s, c_s))
        xs = torch.logspace(math.log10(max(lo, 1e-12)), math.log10(max(hi, 1e-12)), 4096, dtype=torch.float64)
        ys = a_s * xs + b_s * (xs ** 3) + c_s * (xs ** 5)
        lo, hi = float(ys.min().item()), float(ys.max().item())
    return out


def polar_express_ortho(mat: torch.Tensor, eps: float = NS5_EPS) -> torch.Tensor:
    """5-step Polar Express polar decomposition on the thin side of a 2D matrix."""
    x = mat.float()
    transposed = x.shape[0] > x.shape[1]
    y = x.T.contiguous() if transposed else x.clone()
    y = y / (float(y.norm().item()) + eps)
    for ak, bk, ck in POLAR_EXPRESS_COEFFS:
        a_mat = y @ y.T
        b_mat = bk * a_mat + ck * (a_mat @ a_mat)
        y = ak * y + b_mat @ y
    return y.T.contiguous() if transposed else y


def polar_express_gram_ortho(mat: torch.Tensor, eps: float = 1e-8) -> tuple[torch.Tensor, bool]:
    """Polar Express Gram orthogonalization of [N, r] matrix using double-precision r x r Gram matrix G = B0^T B0."""
    x = mat.float()
    nrm = float(x.double().norm().item())
    if nrm <= eps:
        return torch.zeros_like(x), False
    b0 = x / (nrm + NS5_EPS)
    r = b0.shape[1]
    b0_d = b0.double()
    gram = b0_d.T @ b0_d
    t_mat = torch.eye(r, dtype=torch.float64, device=x.device)
    eye = torch.eye(r, dtype=torch.float64, device=x.device)
    for ak, bk, ck in (*POLAR_EXPRESS_COEFFS, (1.875, -1.25, 0.375), (1.875, -1.25, 0.375)):
        g2 = gram @ gram
        w_mat = ak * eye + bk * gram + ck * g2
        t_mat = t_mat @ w_mat
        gram = (w_mat @ gram) @ w_mat
    return b0 @ t_mat.float(), True


class CautiousWD:
    """Cautious Weight Decay (ICLR 2026): apply decoupled WD only where upd * w >= 0."""

    @staticmethod
    def apply(
        p_data: torch.Tensor,
        upd_dir: torch.Tensor,
        lr: float,
        wd: float,
        cautious_wd: bool = True,
    ) -> None:
        if wd == 0.0:
            return
        if cautious_wd:
            if wd > 0.0:
                w = p_data.float()
                mask = (upd_dir.float() * w >= 0.0).to(p_data.dtype)
                p_data.add_(p_data * mask, alpha=-lr * wd)
        else:
            p_data.mul_(1.0 - lr * wd)


def wsds_lr(
    step: int,
    base_lr: float,
    min_lr: float = 0.0,
    warmup_steps: int = 0,
    stable_steps: int = 0,
    decay_steps: int = 0,
    decay_start: int | None = None,
    decay_type: str = "1-sqrt",
) -> float:
    """WSD-S (Warmup-Stable-Decay with checkpointable decay phase) learning-rate helper."""
    if step < 0:
        return 0.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(base_lr * (step + 1) / warmup_steps)
    d_start = int(decay_start) if decay_start is not None and decay_start >= 0 else (max(0, warmup_steps) + max(0, stable_steps))
    if decay_steps <= 0 or step < d_start:
        return float(base_lr)
    p = min(1.0, max(0.0, (step - d_start) / float(decay_steps)))
    if decay_type == "cosine":
        factor = 0.5 * (1.0 + math.cos(math.pi * p))
    elif decay_type == "linear":
        factor = 1.0 - p
    else:
        factor = 1.0 - math.sqrt(p)
    return float(min_lr + (base_lr - min_lr) * factor)


class ADOPT(Optimizer):
    """ADOPT: Modified Adam with decorrelated v_{t-1} denominator and clipped normalized gradient."""

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.9999),
        eps: float = 1e-6,
        weight_decay: float = 0.0,
        cautious: bool = False,
        cautious_wd: bool = False,
    ) -> None:
        defaults = {
            "lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay,
            "cautious": cautious, "cautious_wd": cautious_wd,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            b1, b2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            cautious = group["cautious"]
            cwd = group["cautious_wd"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.float()
                st = self.state[p]
                if len(st) == 0:
                    st["step"] = 0
                    st["m"] = torch.zeros_like(g)
                    st["v"] = torch.zeros_like(g)
                st["step"] += 1
                t = st["step"]
                clip = float(t) ** 0.25
                m, v = st["m"], st["v"]
                if t == 1:
                    v.copy_(g * g)
                    gn = (g / v.sqrt().clamp_min(eps)).clamp(-clip, clip)
                    m.copy_((1.0 - b1) * gn)
                else:
                    gn = (g / v.sqrt().clamp_min(eps)).clamp(-clip, clip)
                    m.mul_(b1).add_(gn, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                bc1 = 1.0 - b1 ** t
                upd = m / max(bc1, eps)
                if cautious:
                    mask = (upd * g > 0.0).float()
                    scale = 1.0 / mask.mean().clamp_min(1e-8)
                    upd = upd * mask * scale
                CautiousWD.apply(p.data, upd, lr, wd, cautious_wd=cwd)
                p.data.add_(upd.to(p.dtype), alpha=-lr)
        return loss


class ApolloMini(Optimizer):
    """APOLLO-Mini: SGD-like state memory via rank-r Rademacher projected Adam scaling."""

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        rank: int = 1,
        update_proj_gap: int = 200,
        seed: int = 42,
        cautious_wd: bool = False,
    ) -> None:
        defaults = {
            "lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay,
            "rank": max(1, int(rank)), "update_proj_gap": max(1, int(update_proj_gap)),
            "seed": int(seed), "cautious_wd": cautious_wd,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            b1, b2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            rank_req = group["rank"]
            gap = group["update_proj_gap"]
            seed = group["seed"]
            cwd = group["cautious_wd"]
            for p_idx, p in enumerate(group["params"]):
                if p.grad is None:
                    continue
                g = p.grad.float()
                orig_shape = g.shape
                if g.ndim < 2:
                    g2 = g.view(1, -1)
                else:
                    g2 = g.reshape(-1, g.shape[-1])
                rows, cols = g2.shape
                r = max(1, min(rank_req, rows))
                st = self.state[p]
                if len(st) == 0:
                    st["step"] = 0
                    st["m_sub"] = torch.zeros((r, cols), dtype=torch.float32, device=g.device)
                    st["v_sub"] = torch.zeros((r, cols), dtype=torch.float32, device=g.device)
                st["step"] += 1
                t = st["step"]
                refresh_id = (t - 1) // gap + 1
                gen = torch.Generator(device="cpu").manual_seed(seed + refresh_id * 9973 + p_idx * 31)
                proj = torch.randint(0, 2, (r, rows), generator=gen, dtype=torch.float32)
                proj = (proj * 2.0 - 1.0).to(g.device) / math.sqrt(float(r))

                g_sub = proj @ g2
                m_sub, v_sub = st["m_sub"], st["v_sub"]
                m_sub.mul_(b1).add_(g_sub, alpha=1.0 - b1)
                v_sub.mul_(b2).addcmul_(g_sub, g_sub, value=1.0 - b2)
                bc1 = 1.0 - b1 ** t
                bc2 = 1.0 - b2 ** t
                u_sub = (m_sub / bc1) / ((v_sub / bc2).sqrt() + eps)

                if r == 1:
                    scale = u_sub.norm() / (g_sub.norm() + eps)
                    upd2 = g2 * scale
                else:
                    col_scale = u_sub.norm(dim=0, keepdim=True) / (g_sub.norm(dim=0, keepdim=True) + eps)
                    upd2 = g2 * col_scale

                upd_view = upd2.view(orig_shape)
                CautiousWD.apply(p.data, upd_view, lr, wd, cautious_wd=cwd)
                p.data.add_(upd_view.to(p.dtype), alpha=-lr)
        return loss


class Dion(Optimizer):
    """Dion: low-rank amortized power-iteration orthonormalized update with error-feedback momentum."""

    def __init__(
        self,
        params,
        lr: float = 1e-2,
        mu: float = 0.95,
        rho: float = 0.2,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        rank: int = 16,
        cautious: bool = False,
        cautious_wd: bool = False,
    ) -> None:
        defaults = {
            "lr": lr, "mu": mu, "rho": rho, "eps": eps, "weight_decay": weight_decay,
            "rank": max(1, int(rank)), "cautious": cautious, "cautious_wd": cautious_wd,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            mu = group["mu"]
            rho = group["rho"]
            eps = group["eps"]
            wd = group["weight_decay"]
            rank_req = group["rank"]
            cautious = group["cautious"]
            cwd = group["cautious_wd"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.float()
                orig_shape = g.shape
                if g.ndim < 2:
                    g2 = g.view(1, -1)
                else:
                    g2 = g.reshape(-1, g.shape[-1])
                rows, cols = g2.shape
                r = max(1, min(rank_req, rows, cols))
                st = self.state[p]
                if len(st) == 0:
                    st["m"] = torch.zeros_like(g2)
                    q0, _ = torch.linalg.qr(torch.randn((cols, r), device=g.device, dtype=torch.float32))
                    st["q"] = q0[:, :r].contiguous()

                m_buf, q = st["m"], st["q"]
                m_buf.add_(g2)
                bq = m_buf @ q
                if float(bq.norm().item()) <= eps:
                    CautiousWD.apply(p.data, torch.zeros_like(p.data), lr, wd, cautious_wd=cwd)
                    continue
                p_mat, _ = torch.linalg.qr(bq)
                p_mat = p_mat[:, :r]
                r_mat = m_buf.T @ p_mat
                m_buf.add_(p_mat @ r_mat.T, alpha=-(1.0 - mu))

                col_norms = r_mat.norm(dim=0, keepdim=True)
                q_next = torch.where(col_norms > eps, r_mat / col_norms.clamp_min(eps), q)
                q.copy_(q_next)

                delta = math.sqrt(float(rows) / float(cols)) * (p_mat @ q.T)
                if cautious:
                    mask = (delta * g2 > 0.0).float()
                    scale = 1.0 / mask.mean().clamp_min(1e-8)
                    delta = delta * mask * scale
                delta_view = delta.view(orig_shape)
                CautiousWD.apply(p.data, delta_view * rho, lr, wd, cautious_wd=cwd)
                p.data.add_(delta_view.to(p.dtype), alpha=-lr * rho)
        return loss


class Dion3(Optimizer):
    """Dion3: Polar Express Gram Newton-Schulz + warm-start low-rank orthonormalization with error-feedback momentum."""

    def __init__(
        self,
        params,
        lr: float = 1e-2,
        mu: float = 0.95,
        rho: float = 0.2,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        rank: int = 16,
        cautious: bool = False,
        cautious_wd: bool = False,
    ) -> None:
        defaults = {
            "lr": lr, "mu": mu, "rho": rho, "eps": eps, "weight_decay": weight_decay,
            "rank": max(1, int(rank)), "cautious": cautious, "cautious_wd": cautious_wd,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            mu = group["mu"]
            rho = group["rho"]
            eps = group["eps"]
            wd = group["weight_decay"]
            rank_req = group["rank"]
            cautious = group["cautious"]
            cwd = group["cautious_wd"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.float()
                orig_shape = g.shape
                if g.ndim < 2:
                    g2 = g.view(1, -1)
                else:
                    g2 = g.reshape(-1, g.shape[-1])
                rows, cols = g2.shape
                r = max(1, min(rank_req, rows, cols))
                st = self.state[p]
                if len(st) == 0:
                    st["m"] = torch.zeros_like(g2)
                    q0, ok = polar_express_gram_ortho(torch.randn((cols, r), device=g.device, dtype=torch.float32), eps=eps)
                    st["q"] = q0 if ok else torch.eye(cols, r, device=g.device, dtype=torch.float32)

                m_buf, q = st["m"], st["q"]
                m_buf.add_(g2)
                p_mat, active = polar_express_gram_ortho(m_buf @ q, eps=eps)
                if not active:
                    CautiousWD.apply(p.data, torch.zeros_like(p.data), lr, wd, cautious_wd=cwd)
                    continue
                r_mat = m_buf.T @ p_mat
                m_buf.add_(p_mat @ r_mat.T, alpha=-(1.0 - mu))

                q_next, q_ok = polar_express_gram_ortho(r_mat, eps=eps)
                if q_ok:
                    q.copy_(q_next)

                delta = math.sqrt(float(rows) / float(cols)) * (p_mat @ q.T)
                if cautious:
                    mask = (delta * g2 > 0.0).float()
                    scale = 1.0 / mask.mean().clamp_min(1e-8)
                    delta = delta * mask * scale
                delta_view = delta.view(orig_shape)
                CautiousWD.apply(p.data, delta_view * rho, lr, wd, cautious_wd=cwd)
                p.data.add_(delta_view.to(p.dtype), alpha=-lr * rho)
        return loss


class MARSM(Optimizer):
    """MARS-M: Variance-reduced AdamW via scaled stochastic recursive momentum."""

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.95, 0.99),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        gamma: float = 0.025,
        cautious: bool = False,
        cautious_wd: bool = False,
    ) -> None:
        defaults = {
            "lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay,
            "gamma": gamma, "cautious": cautious, "cautious_wd": cautious_wd,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            b1, b2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            gamma = group["gamma"]
            cautious = group["cautious"]
            cwd = group["cautious_wd"]
            vr = gamma * (b1 / max(1.0 - b1, 1e-6))
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.float()
                st = self.state[p]
                if len(st) == 0:
                    st["step"] = 0
                    st["m"] = torch.zeros_like(g)
                    st["v"] = torch.zeros_like(g)
                    st["g_prev"] = torch.zeros_like(g)
                st["step"] += 1
                t = st["step"]
                m, v, g_prev = st["m"], st["v"], st["g_prev"]
                if t > 1:
                    lim = 4.0 * torch.maximum(g.abs(), g_prev.abs()) + 1e-6
                    corr = (vr * (g - g_prev)).clamp(-lim, lim)
                    ct = g + corr
                else:
                    ct = g
                g_prev.copy_(g)
                m.mul_(b1).add_(ct, alpha=1.0 - b1)
                v.mul_(b2).addcmul_(ct, ct, value=1.0 - b2)
                bc1 = 1.0 - b1 ** t
                bc2 = 1.0 - b2 ** t
                upd = (m / bc1) / ((v / bc2).sqrt() + eps)
                if cautious:
                    mask = (upd * g > 0.0).float()
                    scale = 1.0 / mask.mean().clamp_min(1e-8)
                    upd = upd * mask * scale
                CautiousWD.apply(p.data, upd, lr, wd, cautious_wd=cwd)
                p.data.add_(upd.to(p.dtype), alpha=-lr)
        return loss


class ScheduleFreeAdamW(Optimizer):
    """Defazio et al. Schedule-Free AdamW with exact train/eval iterate switching and optional CWD."""

    def __init__(
        self,
        params,
        lr: float = 2.5e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        cautious: bool = False,
        cautious_wd: bool = False,
    ) -> None:
        defaults = {
            "lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay,
            "cautious": cautious, "cautious_wd": cautious_wd, "train_mode": True,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def eval(self) -> None:
        for group in self.param_groups:
            if not group["train_mode"]:
                continue
            beta = group["betas"][0]
            for p in group["params"]:
                st = self.state[p]
                if "z" in st:
                    y = p.data.float()
                    x = (y - (1.0 - beta) * st["z"]) / beta
                    p.data.copy_(x.to(p.dtype))
            group["train_mode"] = False

    @torch.no_grad()
    def train(self) -> None:
        for group in self.param_groups:
            if group["train_mode"]:
                continue
            beta = group["betas"][0]
            for p in group["params"]:
                st = self.state[p]
                if "z" in st:
                    x = p.data.float()
                    y = (1.0 - beta) * st["z"] + beta * x
                    p.data.copy_(y.to(p.dtype))
            group["train_mode"] = True

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            if not group["train_mode"]:
                raise RuntimeError("ScheduleFreeAdamW must be in train() mode during step()")
            lr = group["lr"]
            beta, b2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            cautious = group["cautious"]
            cwd = group["cautious_wd"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.float()
                st = self.state[p]
                if len(st) == 0:
                    st["step"] = 0
                    st["z"] = p.data.float().clone()
                    st["v"] = torch.zeros_like(g)
                st["step"] += 1
                t = st["step"]
                ck = 1.0 / float(t)
                z, v = st["z"], st["v"]
                v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                bc2 = 1.0 - b2 ** t
                upd = g / ((v / bc2).sqrt() + eps)
                if cautious:
                    mask = (upd * g > 0.0).float()
                    scale = 1.0 / mask.mean().clamp_min(1e-8)
                    upd = upd * mask * scale
                y = p.data.float()
                if wd != 0.0:
                    if cwd:
                        wd_term = torch.where(upd * y >= 0.0, lr * wd * y, torch.zeros_like(y)) if wd > 0.0 else torch.zeros_like(y)
                    else:
                        wd_term = lr * wd * y
                else:
                    wd_term = torch.zeros_like(y)
                step_u = lr * upd + wd_term
                z_prev = z.clone()
                z.sub_(step_u)
                y_new = (1.0 - ck) * y + ck * z_prev - (1.0 - beta * (1.0 - ck)) * step_u
                p.data.copy_(y_new.to(p.dtype))
        return loss
