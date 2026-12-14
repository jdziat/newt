"""EBSS balanced expert calibration, AGQ affinity covariance, and router-L2 hybrid RCO."""

from __future__ import annotations

import math

import torch


def _solve_continuous_bpw_schedule(
    importance: list[float],
    param_counts: list[float],
    target_bpw: float,
    min_bpw: float,
    max_bpw: float,
    gamma: float = 0.5,
) -> list[float]:
    """Solve min sum_i imp_i * b_i^-gamma s.t. sum_i p_i b_i = target * sum_i p_i, b_i in [min, max]."""
    n = len(importance)
    if n == 0:
        return []
    lo = float(min_bpw)
    hi = float(max_bpw)
    p = [max(1e-12, float(x)) for x in param_counts]
    imp = [max(1e-12, float(x)) for x in importance]
    budget = float(target_bpw) * sum(p)
    inv_exp = 1.0 / (gamma + 1.0)
    scales = [(gamma * imp[i] / p[i]) ** inv_exp for i in range(n)]

    def eval_budget(lam: float) -> tuple[float, list[float]]:
        inv_lam = lam ** (-inv_exp)
        bpw = [max(lo, min(hi, s * inv_lam)) for s in scales]
        return sum(p[i] * bpw[i] for i in range(n)), bpw

    lam_lo, lam_hi = 1e-18, 1e18
    for _ in range(120):
        lam_mid = math.sqrt(lam_lo * lam_hi)
        cur, _ = eval_budget(lam_mid)
        if cur > budget:
            lam_lo = lam_mid
        else:
            lam_hi = lam_mid
    _, bpw = eval_budget(math.sqrt(lam_lo * lam_hi))
    return bpw


def ebss_select_sequences(
    seq_expert_hits: torch.Tensor,
    n_select: int,
) -> tuple[list[int], torch.Tensor, float]:
    """Greedily pick n_select sequences maximizing rarity-weighted expert coverage."""
    if seq_expert_hits.ndim != 2:
        raise ValueError("seq_expert_hits must have shape [n_seq, n_expert]")
    hits = seq_expert_hits.float().clamp_min(0.0).cpu()
    n_seq, n_expert = hits.shape
    k = max(0, min(n_seq, int(n_select)))
    cov = torch.zeros(n_expert, dtype=torch.float64)
    used = torch.zeros(n_seq, dtype=torch.bool)
    selected: list[int] = []

    for _ in range(k):
        cur_min = float(cov.min().item())
        best_s = -1
        best_score = -math.inf
        rarity_w = 1.0 / (1.0 + cov)
        min_boost = torch.where(cov <= cur_min + 1e-9, torch.full_like(cov, 4.0), torch.ones_like(cov))
        weights = min_boost * rarity_w
        log1p_cov = torch.log1p(cov)
        for s in range(n_seq):
            if bool(used[s]):
                continue
            hs = hits[s].double()
            delta = torch.log1p(cov + hs) - log1p_cov
            score = float((weights * delta).sum().item())
            if score > best_score:
                best_score = score
                best_s = s
        if best_s < 0:
            break
        used[best_s] = True
        selected.append(best_s)
        cov = cov + hits[best_s].double()

    min_cov = float(cov.min().item()) if n_expert > 0 else 0.0
    return selected, cov.float(), min_cov


def agq_weighted_covariance(
    x_tokens: torch.Tensor,
    affinities: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute affinity-squared Hessian H_agq = sum_t p_e(t)^2 x_t x_t^T / sum_t p_e(t)^2."""
    if x_tokens.ndim != 2 or affinities.ndim != 1 or x_tokens.shape[0] != affinities.shape[0]:
        raise ValueError("x_tokens [n_tok, d_in] and affinities [n_tok] shape mismatch")
    xf = x_tokens.double()
    w = affinities.double().clamp_min(0.0).pow(2)
    w_sum = float(w.sum().item())
    if w_sum <= 1e-24:
        d_in = x_tokens.shape[1]
        z = torch.zeros((d_in, d_in), dtype=torch.float32, device=x_tokens.device)
        return z, torch.zeros(d_in, dtype=torch.float32, device=x_tokens.device)
    cov_h = (xf.T * w.unsqueeze(0)) @ xf / w_sum
    cov_h = 0.5 * (cov_h + cov_h.T)
    diag_rms = cov_h.diag().clamp_min(0.0).sqrt()
    return cov_h.float(), diag_rms.float()


def router_l2_hybrid_rco(
    sensitivities: list[list[float]],
    router_freq: list[list[float]],
    router_l2: list[list[float]],
    param_counts: list[list[float]],
    target_bpw: float,
    min_bpw: float = 0.3,
    max_bpw: float = 2.0,
    w_freq: float = 0.5,
    w_router: float = 0.5,
    freq_exponent: float = 0.5,
    router_exponent: float = 1.0,
    per_layer: bool = True,
) -> list[list[float]]:
    """Allocate per-expert BPW combining router frequency and router-gate L2 norm."""
    n_layers = len(sensitivities)
    if n_layers == 0 or len(router_freq) != n_layers or len(router_l2) != n_layers or len(param_counts) != n_layers:
        raise ValueError("Mismatched layer counts")
    wf = max(0.0, float(w_freq))
    wr = max(0.0, float(w_router))
    if wf + wr <= 0.0:
        wf = 1.0

    def layer_eff(l_idx: int) -> list[float]:
        sens = sensitivities[l_idx]
        freq = router_freq[l_idx]
        rl2 = router_l2[l_idx]
        if len(freq) != len(sens) or len(rl2) != len(sens) or len(param_counts[l_idx]) != len(sens):
            raise ValueError(f"Mismatched expert counts in layer {l_idx}")
        f_raw = [max(1e-8, float(f)) ** freq_exponent for f in freq]
        r_raw = [max(1e-8, float(r)) ** router_exponent for r in rl2]
        f_mean = max(1e-12, sum(f_raw) / max(1, len(f_raw)))
        r_mean = max(1e-12, sum(r_raw) / max(1, len(r_raw)))
        return [
            max(1e-12, float(sens[e])) * (wf * (f_raw[e] / f_mean) + wr * (r_raw[e] / r_mean))
            for e in range(len(sens))
        ]

    if per_layer:
        return [
            _solve_continuous_bpw_schedule(layer_eff(l_idx), param_counts[l_idx], target_bpw, min_bpw, max_bpw)
            for l_idx in range(n_layers)
        ]

    flat_eff: list[float] = []
    flat_p: list[float] = []
    for l_idx in range(n_layers):
        flat_eff.extend(layer_eff(l_idx))
        flat_p.extend(param_counts[l_idx])
    flat_bpw = _solve_continuous_bpw_schedule(flat_eff, flat_p, target_bpw, min_bpw, max_bpw)
    out: list[list[float]] = []
    pos = 0
    for l_idx in range(n_layers):
        n_e = len(sensitivities[l_idx])
        out.append(flat_bpw[pos : pos + n_e])
        pos += n_e
    return out
