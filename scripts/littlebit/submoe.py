"""Sub-MoE clustered shared bases (K functional expert groups) for LittleBit MoE compression."""

from __future__ import annotations

import torch
from gpu_init import dense_from_factors_gpu, factorize_stack_gpu


def submoe_cluster_experts(
    features: torch.Tensor,
    n_groups: int,
    iters: int = 20,
    seed: int = 1337,
) -> torch.Tensor:
    """Partition experts into n_groups clusters via sign-invariant spherical k-means++."""
    if features.ndim < 2:
        raise ValueError("features must have shape [n_expert, ...]")
    n_expert = features.shape[0]
    k = max(1, min(n_expert, int(n_groups)))
    if k == 1:
        return torch.zeros(n_expert, dtype=torch.int32, device=features.device)
    if k == n_expert:
        return torch.arange(n_expert, dtype=torch.int32, device=features.device)

    flat = features.detach().float().reshape(n_expert, -1)
    norms = flat.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    unit = flat / norms

    centroids = torch.empty((k, unit.shape[1]), dtype=torch.float32, device=unit.device)
    first = int(seed % n_expert)
    centroids[0] = unit[first]
    min_dist = torch.full((n_expert,), 2.0, dtype=torch.float32, device=unit.device)
    for c in range(1, k):
        sim = (unit @ centroids[c - 1]).abs()
        min_dist = torch.minimum(min_dist, (1.0 - sim).clamp_min(0.0))
        best_e = int(min_dist.argmax().item())
        centroids[c] = unit[best_e]

    group_ids = torch.zeros(n_expert, dtype=torch.int32, device=unit.device)
    for _ in range(max(1, iters)):
        sims = (unit @ centroids.T).abs()
        best_sim, new_ids = sims.max(dim=-1)
        new_ids = new_ids.to(torch.int32)
        counts = torch.bincount(new_ids.long(), minlength=k)
        for c in range(k):
            if int(counts[c].item()) == 0:
                eligible = counts[new_ids.long()] > 1
                scores = torch.where(eligible, best_sim, torch.full_like(best_sim, 2.0))
                worst_e = int(scores.argmin().item())
                old_c = int(new_ids[worst_e].item())
                counts[old_c] -= 1
                new_ids[worst_e] = c
                counts[c] = 1
        changed = not bool(torch.equal(new_ids, group_ids))
        group_ids = new_ids
        for c in range(k):
            members = torch.nonzero(group_ids == c, as_tuple=False).squeeze(-1)
            if members.numel() == 0:
                continue
            um = unit[members]
            sgn = torch.where((um @ centroids[c]) >= 0.0, 1.0, -1.0).unsqueeze(-1)
            mean_c = (sgn * um).sum(dim=0)
            nrm = mean_c.norm()
            if float(nrm.item()) > 1e-12:
                centroids[c] = mean_c / nrm
        if not changed:
            break
    return group_ids


def submoe_decompose_experts(
    experts: torch.Tensor,
    n_groups: int,
    rank_shared: int,
    rank_expert: int,
    expert_residual: bool = False,
    seed: int = 1337,
) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
    """Decompose [E, d_out, d_in] into K clustered shared LittleBit bases + per-expert residuals."""
    if experts.ndim != 3:
        raise ValueError("experts must have shape [n_expert, d_out, d_in]")
    n_expert, d_out, d_in = experts.shape
    k = max(1, min(n_expert, int(n_groups)))
    wf = experts.detach().float()
    group_ids = submoe_cluster_experts(wf, n_groups=k, seed=seed)

    bases = torch.zeros((k, d_out, d_in), dtype=torch.float32, device=wf.device)
    alphas = torch.ones(n_expert, dtype=torch.float32, device=wf.device)
    for c in range(k):
        members = torch.nonzero(group_ids == c, as_tuple=False).squeeze(-1)
        if members.numel() == 0:
            continue
        wm = wf[members]
        ref = wm[0]
        dots = (wm * ref.unsqueeze(0)).sum(dim=(1, 2))
        sgns = torch.where(dots >= 0.0, 1.0, -1.0).view(-1, 1, 1)
        b_c = (sgns * wm).mean(dim=0)
        for _ in range(2):
            b2 = float((b_c * b_c).sum().item())
            if b2 <= 1e-24:
                break
            a_m = (wm * b_c.unsqueeze(0)).sum(dim=(1, 2)) / b2
            a2 = float((a_m * a_m).sum().item())
            if a2 > 1e-24:
                b_c = (a_m.view(-1, 1, 1) * wm).sum(dim=0) / a2
        bases[c] = b_c

    shared_factors = factorize_stack_gpu(bases, rank=rank_shared, residual=False, chunk=k, svd_mode="exact")
    b_hat = dense_from_factors_gpu({
        "u_lat": shared_factors["pri_u"], "v_lat": shared_factors["pri_v"],
        "h": shared_factors["pri_h"], "g": shared_factors["pri_g"], "l": shared_factors["pri_l"],
    }).to(wf.device)

    residuals = torch.empty_like(wf)
    for e in range(n_expert):
        c = int(group_ids[e].item())
        bh = b_hat[c]
        bh2 = float((bh * bh).sum().item())
        a_e = float((wf[e] * bh).sum().item()) / bh2 if bh2 > 1e-24 else 0.0
        alphas[e] = a_e
        residuals[e] = wf[e] - a_e * bh

    expert_factors = factorize_stack_gpu(residuals, rank=rank_expert, residual=expert_residual, chunk=n_expert, svd_mode="exact")
    r_hat = dense_from_factors_gpu({
        "u_lat": expert_factors["pri_u"], "v_lat": expert_factors["pri_v"],
        "h": expert_factors["pri_h"], "g": expert_factors["pri_g"], "l": expert_factors["pri_l"],
    }).to(wf.device)
    if expert_residual and "res_u" in expert_factors:
        r_hat = r_hat + dense_from_factors_gpu({
            "u_lat": expert_factors["res_u"], "v_lat": expert_factors["res_v"],
            "h": expert_factors["res_h"], "g": expert_factors["res_g"], "l": expert_factors["res_l"],
        }).to(wf.device)
    w_hat = alphas.view(-1, 1, 1) * b_hat[group_ids.long()] + r_hat

    return {
        "group_ids": group_ids,
        "shared_alpha": alphas,
        "shared_factors": shared_factors,
        "expert_factors": expert_factors,
        "w_hat": w_hat,
    }
