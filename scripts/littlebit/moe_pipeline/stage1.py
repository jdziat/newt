#!/usr/bin/env python3
"""Stage 1: Sequential Error-Compensating Layer-by-Layer EP Joint Dual-SVID + QAT for MoE LittleBit.

Architecture-agnostic driver (supports GLM-5.3-Flash, Qwen4-35B-A3B, and Synthetic test models via
`moe_pipeline/adapters.py`):
  1. Loads ONLY the frozen non-expert backbone (asserting zero missing non-expert keys; OS-mmapping huge
     frozen tables like Qwen4's 41 GB PLE table).
  2. Propagates dual activation streams `(X_teacher, X_student)` across calibration sequences.
  3. For each sparse layer `L`:
     - Streams only Layer `L`'s EP slice `[e0, e1)` of dense/FP8 experts directly onto GPU.
     - Computes exact error-compensating targets `(y_opt, w_tok)` via the adapter (e.g. exact 4-stream
       mHC projection on GLM-5.3, residual delta on Qwen4/standard MoE).
     - Runs pure-GPU batched Dual-SVID init across EP ranks (`gpu_init.factorize_stack_gpu`).
     - Jointly trains all `E` experts via differentiable `ep_all_reduce_sum` using our tournament-winning
       fused Triton cautious optimizer (`c_adamw8bit` default, or `c_zipsr4`, `offload_master`, etc.).
     - Reports per-expert token coverage stats (flagging any starved experts).
     - Atomically saves `packed_L{L:02d}.safetensors` (1-bit uint8 + f16 scales) AND optionally persists
       continuous BF16 latents (`--save-latents-dir`) so Stage 2 Tier 2B resumes true sign margins!
     - Advances `X_student` through the ACTUAL packed 1-bit weights + F16 scales so Layer `L+1`
       compensates for Layer `L`'s quantization error.
  4. Merges all layers into `stage1_artifact.safetensors` (`lb-inkling-experts-v1`), directly consumable
     by `qwen4_moe.py repack` and `glm53_moe.py repack`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.numpy import save_file as np_save_file

_LB_DIR = str(Path(__file__).resolve().parents[1])
if _LB_DIR not in sys.path:
    sys.path.insert(0, _LB_DIR)

import gpu_init as gi  # noqa: E402
import gsq_rco as gr  # noqa: E402
import hybrid_evopress as he  # noqa: E402
import littlebit as lb  # noqa: E402
import qat as Q  # noqa: E402
import quest_hadamard as qh  # noqa: E402
import trismoe_entropy as te  # noqa: E402
from moe_pipeline.adapters import MoEModelAdapter, get_adapter  # noqa: E402
from moe_pipeline.common import (  # noqa: E402
    EPShardedTQ158Experts,
    LocalEPExperts,
    OPTIMIZER_CHOICES,
    PackedEPExperts,
    SE_QUANT_CHOICES,
    apply_outlier_channel_split,
    build_expert_optimizers,
    compute_outlier_split_indices,
    ep_all_reduce_sum,
    expert_coverage_stats,
    gather_and_save_layer,
    gather_packed_across_ep,
    load_layer_from_artifact,
    merge_packed_layers,
    parse_layer_spec,
    q4k_roundtrip_tensor,
    unpack_signs_nd,
    _swiglu,
)

ENTROPY_CODEC_CHOICES = ("none", "golomb_rice", "rans", "nwc")
QUANT_FORMAT_CHOICES = ("littlebit", "tq158", "hybrid")


@torch.no_grad()
def eval_dense_experts_ep(
    gu_local: torch.Tensor,
    dn_local: torch.Tensor,
    e0: int,
    e1: int,
    x_moe_cpu: torch.Tensor,
    topk_idx_cpu: torch.Tensor,
    topk_w_cpu: torch.Tensor,
    swiglu_limit: float | None,
    device: torch.device,
    batch_seqs: int = 8,
) -> torch.Tensor:
    N, T, H = x_moe_cpu.shape
    n_local = e1 - e0
    outs = []
    for s0 in range(0, N, batch_seqs):
        s1 = min(N, s0 + batch_seqs)
        xf = x_moe_cpu[s0:s1].to(device).reshape(-1, H)
        ti = topk_idx_cpu[s0:s1].to(device, torch.int64).reshape(-1, topk_idx_cpu.shape[-1])
        tw = topk_w_cpu[s0:s1].to(device, xf.dtype).reshape(-1, topk_w_cpu.shape[-1])
        out = torch.zeros_like(xf)
        mask = (ti >= e0) & (ti < e1)
        if mask.any():
            tok_ids, slot_ids = torch.nonzero(mask, as_tuple=True)
            le = ti[tok_ids, slot_ids] - e0
            wt = tw[tok_ids, slot_ids]
            order = torch.argsort(le)
            le, tok_ids, wt = le[order], tok_ids[order], wt[order]
            counts = torch.bincount(le, minlength=n_local).tolist()
            xs = xf.index_select(0, tok_ids)
            off = 0
            for e_idx, cnt in enumerate(counts):
                if cnt == 0:
                    continue
                xe = xs[off: off + cnt]
                gu = F.linear(xe, gu_local[e_idx].to(xe.dtype))
                act = _swiglu(gu, swiglu_limit)
                ye = F.linear(act, dn_local[e_idx].to(act.dtype)) * wt[off: off + cnt].unsqueeze(-1)
                out.index_add_(0, tok_ids[off: off + cnt], ye.to(out.dtype))
                off += cnt
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(out, op=dist.ReduceOp.SUM)
        outs.append(out.reshape(s1 - s0, T, H).cpu())
    return torch.cat(outs, 0)


@torch.no_grad()
@torch.no_grad()
def extract_layer_se_and_bias_ep(
    mod: LocalEPExperts,
    gu_local: torch.Tensor,
    dn_local: torch.Tensor,
    e0: int,
    e1: int,
    n_experts: int,
    x_cpu: torch.Tensor,
    idx_cpu: torch.Tensor,
    swiglu_limit: float | None,
    super_experts_k: int,
    fit_bias: bool,
    device: torch.device,
    rank: int,
    world: int,
    max_tokens: int = 65536,
    bias_damping: float = 1.0,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, torch.Tensor | None]:
    """Detect top-K `down_proj` Super Experts and/or fit per-expert KBVQ `lb.bias` across EP ranks.

    Returns on rank 0: `(se_ids [K] int32, se_weights [K, d_out, d_mid] f16, bias_all [E, d_out] f32, bias_loc_gpu)`.
    On non-zero ranks `se_weights` and `bias_all` are `None`; `se_ids` and `bias_loc_gpu` are returned on all ranks
    so `X_student` propagation matches the deployed inference graph bit-for-bit.
    """
    N, T, H = x_cpu.shape
    K_top = idx_cpu.shape[-1]
    n_tot = min(N * T, max_tokens)
    x_flat = x_cpu.reshape(N * T, H)[:n_tot].to(device)
    idx_flat = idx_cpu.reshape(N * T, K_top)[:n_tot].to(device, torch.int64)
    n_local = e1 - e0
    dt = x_flat.dtype

    local_scores = torch.zeros(n_local, dtype=torch.float32, device=device)
    local_bias_sum = torch.zeros((n_local, H), dtype=torch.float32, device=device)
    local_counts = torch.zeros(n_local, dtype=torch.float32, device=device)

    gu_stacks = mod._prep_stacks("gu", True, dt)
    dn_stacks = mod._prep_stacks("dn", True, dt)
    gu_shared = mod._prep_shared("gu", True, dt)
    dn_shared = mod._prep_shared("dn", True, dt)
    hb = mod.hadamard_block

    mask = (idx_flat >= e0) & (idx_flat < e1)
    if mask.any():
        tok_ids, slot_ids = torch.nonzero(mask, as_tuple=True)
        le = idx_flat[tok_ids, slot_ids] - e0
        order = torch.argsort(le)
        le, tok_ids = le[order], tok_ids[order]
        counts = torch.bincount(le, minlength=n_local).tolist()
        xs = x_flat.index_select(0, tok_ids)
        off = 0
        for e_idx, cnt in enumerate(counts):
            if cnt == 0:
                continue
            xe = xs[off: off + cnt]
            off += cnt
            act_t = _swiglu(F.linear(xe, gu_local[e_idx].to(dt)), swiglu_limit)
            yt = F.linear(act_t, dn_local[e_idx].to(dt)).float()
            if super_experts_k > 0:
                local_scores[e_idx] = yt.abs().max()
            if fit_bias:
                xe_in = qh.fwht(xe, block_size=hb) if hb > 0 else xe
                gu_q = mod._apply_from_stacks(xe_in, e_idx, gu_stacks, gu_shared)
                act_q = _swiglu(gu_q, swiglu_limit)
                act_q_in = qh.fwht(act_q, block_size=hb) if hb > 0 else act_q
                yq = mod._apply_from_stacks(act_q_in, e_idx, dn_stacks, dn_shared).float()
                local_bias_sum[e_idx] = (yt - yq).sum(dim=0)
                local_counts[e_idx] = float(cnt)

    se_ids_np: np.ndarray | None = None
    se_weights_np: np.ndarray | None = None
    if super_experts_k > 0:
        if world > 1:
            all_scores = [torch.empty_like(local_scores) for _ in range(world)]
            dist.all_gather(all_scores, local_scores)
            scores_full = torch.cat(all_scores, dim=0)
        else:
            scores_full = local_scores
        k_eff = min(int(super_experts_k), int(n_experts))
        top_ids = torch.topk(scores_full, k=k_eff).indices.sort().values
        se_ids_np = top_ids.cpu().numpy().astype(np.int32)
        loc_se_dict = {}
        for gid in se_ids_np.tolist():
            if e0 <= gid < e1:
                loc_se_dict[gid] = dn_local[gid - e0].detach().to(torch.float16).cpu().numpy()
        if world > 1:
            gathered_se = [None] * world if rank == 0 else None
            dist.gather_object(loc_se_dict, gathered_se, dst=0)
        else:
            gathered_se = [loc_se_dict]
        if rank == 0:
            merged_se = {}
            for gdict in gathered_se:
                merged_se.update(gdict)
            se_weights_np = np.stack([merged_se[gid] for gid in se_ids_np.tolist()], axis=0).astype(np.float16)

    bias_all_np: np.ndarray | None = None
    bias_loc_gpu: torch.Tensor | None = None
    if fit_bias:
        bias_loc_gpu = local_bias_sum / (local_counts.unsqueeze(-1) + float(bias_damping))
        if se_ids_np is not None:
            for gid in se_ids_np.tolist():
                if e0 <= gid < e1:
                    bias_loc_gpu[gid - e0].zero_()
        loc_b_cpu = bias_loc_gpu.cpu().numpy().astype(np.float32)
        if world > 1:
            gathered_b = [None] * world if rank == 0 else None
            dist.gather_object(loc_b_cpu, gathered_b, dst=0)
        else:
            gathered_b = [loc_b_cpu]
        if rank == 0:
            bias_all_np = np.concatenate(gathered_b, axis=0).astype(np.float32)

    return se_ids_np, se_weights_np, bias_all_np, bias_loc_gpu


@torch.no_grad()
def eval_student_packed_with_overlays_ep(
    mod: LocalEPExperts,
    dn_local: torch.Tensor | None,
    se_ids: np.ndarray | None,
    bias_loc_gpu: torch.Tensor | None,
    x_cpu: torch.Tensor,
    idx_cpu: torch.Tensor,
    w_cpu: torch.Tensor,
    device: torch.device,
    batch_seqs: int = 8,
    se_quant: str = "fp16",
) -> torch.Tensor:
    """Evaluate packed student with exact Super-Expert bypass & KBVQ `lb.bias` for `X_student` propagation."""
    if se_ids is None and bias_loc_gpu is None:
        return eval_student_packed_ep(mod, x_cpu, idx_cpu, w_cpu, device, batch_seqs=batch_seqs)
    se_local_set = {int(g - mod.e0) for g in (se_ids.tolist() if se_ids is not None else []) if mod.e0 <= g < mod.e1}
    N, T, H = x_cpu.shape
    K = idx_cpu.shape[-1]
    outs = []
    dt = x_cpu.dtype
    gu_stacks = mod._prep_stacks("gu", True, dt)
    dn_stacks = mod._prep_stacks("dn", True, dt)
    gu_shared = mod._prep_shared("gu", True, dt)
    dn_shared = mod._prep_shared("dn", True, dt)
    hb = mod.hadamard_block
    for s0 in range(0, N, batch_seqs):
        s1 = min(N, s0 + batch_seqs)
        xf = x_cpu[s0:s1].to(device).reshape(-1, H)
        idf = idx_cpu[s0:s1].to(device, torch.int64).reshape(-1, K)
        wf = w_cpu[s0:s1].to(device, dtype=dt).reshape(-1, K)
        out = torch.zeros_like(xf)
        mask = (idf >= mod.e0) & (idf < mod.e1)
        if mask.any():
            tok_ids, slot_ids = torch.nonzero(mask, as_tuple=True)
            le = idf[tok_ids, slot_ids] - mod.e0
            wt = wf[tok_ids, slot_ids]
            order = torch.argsort(le)
            le, tok_ids, wt = le[order], tok_ids[order], wt[order]
            counts = torch.bincount(le, minlength=mod.n_local).tolist()
            xs = xf.index_select(0, tok_ids)
            off = 0
            for e_idx, cnt in enumerate(counts):
                if cnt == 0:
                    continue
                xe = xs[off: off + cnt]
                xe_in = qh.fwht(xe, block_size=hb) if hb > 0 else xe
                gu = mod._apply_from_stacks(xe_in, e_idx, gu_stacks, gu_shared)
                act = _swiglu(gu, mod.swiglu_limit)
                if e_idx in se_local_set and dn_local is not None:
                    w_se = q4k_roundtrip_tensor(dn_local[e_idx]).to(dt) if se_quant == "q4_k" else dn_local[e_idx].to(dt)
                    ye = F.linear(act, w_se)
                else:
                    act_in = qh.fwht(act, block_size=hb) if hb > 0 else act
                    ye = mod._apply_from_stacks(act_in, e_idx, dn_stacks, dn_shared)
                    if bias_loc_gpu is not None:
                        ye = ye + bias_loc_gpu[e_idx].to(dt)
                ye = ye * wt[off: off + cnt].unsqueeze(-1)
                out.index_add_(0, tok_ids[off: off + cnt], ye.to(out.dtype))
                off += cnt
        out = ep_all_reduce_sum(out)
        outs.append(out.reshape(s1 - s0, T, H).cpu())
    return torch.cat(outs, 0)


def eval_student_packed_ep(
    mod: LocalEPExperts | EPShardedTQ158Experts | PackedEPExperts,
    x_moe_cpu: torch.Tensor,
    topk_idx_cpu: torch.Tensor,
    topk_w_cpu: torch.Tensor,
    device: torch.device,
    batch_seqs: int = 8,
    bias_gu: torch.Tensor | None = None,
    bias_dn: torch.Tensor | None = None,
) -> torch.Tensor:
    N, T, H = x_moe_cpu.shape
    outs = []
    is_tq158 = isinstance(mod, EPShardedTQ158Experts)
    use_bias = (not is_tq158) and ((bias_gu is not None) or (bias_dn is not None))
    b_gu_dev = bias_gu.to(device=device) if (use_bias and bias_gu is not None) else None
    b_dn_dev = bias_dn.to(device=device) if (use_bias and bias_dn is not None) else None
    for s0 in range(0, N, batch_seqs):
        s1 = min(N, s0 + batch_seqs)
        xf = x_moe_cpu[s0:s1].to(device).reshape(-1, H)
        ti = topk_idx_cpu[s0:s1].to(device, torch.int64).reshape(-1, topk_idx_cpu.shape[-1])
        tw = topk_w_cpu[s0:s1].to(device, torch.float32).reshape(-1, topk_w_cpu.shape[-1])
        if not use_bias:
            out = mod.forward_local(xf, ti, tw, eval_packed=True)
        else:
            dt = xf.dtype
            out = torch.zeros_like(xf)
            mask = (ti >= mod.e0) & (ti < mod.e1)
            if mask.any():
                tok_ids, slot_ids = torch.nonzero(mask, as_tuple=True)
                le = ti[tok_ids, slot_ids] - mod.e0
                wt = tw[tok_ids, slot_ids].to(dt)
                order = torch.argsort(le)
                le, tok_ids, wt = le[order], tok_ids[order], wt[order]
                counts = torch.bincount(le, minlength=mod.n_local).tolist()
                xs = xf.index_select(0, tok_ids)
                gu_stacks = mod._prep_stacks("gu", True, dt)
                dn_stacks = mod._prep_stacks("dn", True, dt)
                gu_shared = mod._prep_shared("gu", True, dt)
                dn_shared = mod._prep_shared("dn", True, dt)
                hb = mod.hadamard_block
                off = 0
                for e_idx, cnt in enumerate(counts):
                    if cnt == 0:
                        continue
                    xe = xs[off: off + cnt]
                    xe_in = qh.fwht(xe, block_size=hb) if hb > 0 else xe
                    gu = mod._apply_from_stacks(xe_in, e_idx, gu_stacks, shared=gu_shared)
                    if b_gu_dev is not None:
                        gu = gu + b_gu_dev[e_idx].to(dt)
                    act = _swiglu(gu, mod.swiglu_limit)
                    act_in = qh.fwht(act, block_size=hb) if hb > 0 else act
                    ye_raw = mod._apply_from_stacks(act_in, e_idx, dn_stacks, shared=dn_shared)
                    if b_dn_dev is not None:
                        ye_raw = ye_raw + b_dn_dev[e_idx].to(dt)
                    ye = ye_raw * wt[off: off + cnt].unsqueeze(-1)
                    out.index_add_(0, tok_ids[off: off + cnt], ye.to(out.dtype))
                    off += cnt
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(out, op=dist.ReduceOp.SUM)
        outs.append(out.reshape(s1 - s0, T, H).cpu())
    return torch.cat(outs, 0)


# ------------------------------------------------------------------------------------------------
# TriS-MoE Null-Space Projection, Shared Spectral Backbone, KBVQ-MoE Bias & Entropy Codec Helpers
# ------------------------------------------------------------------------------------------------

@torch.no_grad()
def _collect_routed_expert_activations(
    x_moe_cpu: torch.Tensor,
    topk_idx_cpu: torch.Tensor,
    e0: int,
    e1: int,
    *,
    topk_w_cpu: torch.Tensor | None = None,
    gu_local: torch.Tensor | None = None,
    swiglu_limit: float | None = None,
    max_tokens_per_expert: int = 2048,
) -> tuple[list[torch.Tensor], list[torch.Tensor] | None, list[torch.Tensor] | None]:
    """Gather per-expert routed input activations (and optional SwiGLU intermediate activations) on CPU."""
    n_local = e1 - e0
    H = int(x_moe_cpu.shape[-1])
    x_flat = x_moe_cpu.reshape(-1, H).float().cpu()
    idx_flat = topk_idx_cpu.reshape(-1, topk_idx_cpu.shape[-1]).to(torch.int64).cpu()
    w_flat = topk_w_cpu.reshape(-1, topk_w_cpu.shape[-1]).float().cpu() if topk_w_cpu is not None else None

    x_gu_list: list[torch.Tensor] = [torch.empty((0, H), dtype=torch.float32) for _ in range(n_local)]
    w_list: list[torch.Tensor] | None = (
        [torch.empty((0,), dtype=torch.float32) for _ in range(n_local)] if w_flat is not None else None
    )
    x_dn_list: list[torch.Tensor] | None = None
    gu_cpu = gu_local.detach().float().cpu() if gu_local is not None else None
    if gu_cpu is not None:
        d_mid = int(gu_cpu.shape[1]) // 2
        x_dn_list = [torch.empty((0, d_mid), dtype=torch.float32) for _ in range(n_local)]

    mask = (idx_flat >= e0) & (idx_flat < e1)
    if not mask.any():
        return x_gu_list, x_dn_list, w_list

    tok_ids, slot_ids = torch.nonzero(mask, as_tuple=True)
    le = idx_flat[tok_ids, slot_ids] - e0
    order = torch.argsort(le)
    le, tok_ids, slot_ids = le[order], tok_ids[order], slot_ids[order]
    counts = torch.bincount(le, minlength=n_local).tolist()

    off = 0
    for e_idx, cnt in enumerate(counts):
        if cnt == 0:
            continue
        tids = tok_ids[off: off + cnt]
        sids = slot_ids[off: off + cnt]
        if max_tokens_per_expert > 0 and cnt > max_tokens_per_expert:
            step = max(1, cnt // max_tokens_per_expert)
            tids = tids[::step][:max_tokens_per_expert]
            sids = sids[::step][:max_tokens_per_expert]
        xe = x_flat.index_select(0, tids)
        x_gu_list[e_idx] = xe
        if w_list is not None and w_flat is not None:
            w_list[e_idx] = w_flat[tids, sids]
        if x_dn_list is not None and gu_cpu is not None:
            gu_out = F.linear(xe, gu_cpu[e_idx])
            x_dn_list[e_idx] = _swiglu(gu_out, swiglu_limit)
        off += cnt
    return x_gu_list, x_dn_list, w_list


@torch.no_grad()
def reconstruct_local_expert_weights(
    mod: LocalEPExperts,
    tag: str,
    *,
    eval_packed: bool = True,
) -> torch.Tensor:
    """Reconstruct effective FP32 expert weight stack `[n_local, d_out, d_in]` from `LocalEPExperts`."""
    d_out = mod.d_gu_out if tag == "gu" else mod.d_dn_out
    d_in = mod.d_in if tag == "gu" else mod.d_mid
    W = torch.zeros((mod.n_local, d_out, d_in), dtype=torch.float32)
    for pfx in mod.prefixes:
        u = getattr(mod, f"{tag}_{pfx}_u").detach().float().cpu()
        v = getattr(mod, f"{tag}_{pfx}_v").detach().float().cpu()
        h = getattr(mod, f"{tag}_{pfx}_h").detach().float().cpu()
        g = getattr(mod, f"{tag}_{pfx}_g").detach().float().cpu()
        l = getattr(mod, f"{tag}_{pfx}_l").detach().float().cpu()
        su = torch.where(u >= 0.0, 1.0, -1.0)
        sv = torch.where(v >= 0.0, 1.0, -1.0)
        if eval_packed:
            h, g, l = h.half().float(), g.half().float(), l.half().float()
        # W_p[e] = diag(h[e]) @ su[e] @ diag(l[e]) @ sv[e]^T @ diag(g[e])
        W = W + torch.bmm(su * (h.unsqueeze(-1) * l.unsqueeze(1)), sv.transpose(1, 2)) * g.unsqueeze(1)
    if mod.has_shared:
        us = getattr(mod, f"{tag}_shared_u").detach().float().cpu()
        vs = getattr(mod, f"{tag}_shared_v").detach().float().cpu()
        hs = getattr(mod, f"{tag}_shared_h").detach().float().cpu()
        gs = getattr(mod, f"{tag}_shared_g").detach().float().cpu()
        ls = getattr(mod, f"{tag}_shared_l").detach().float().cpu()
        als = getattr(mod, f"{tag}_shared_alpha").detach().float().cpu()
        su_s = torch.where(us >= 0.0, 1.0, -1.0)
        sv_s = torch.where(vs >= 0.0, 1.0, -1.0)
        if eval_packed:
            hs, gs, ls = hs.half().float(), gs.half().float(), ls.half().float()
        gids = getattr(mod, f"{tag}_shared_group_ids", None)
        if gids is not None and su_s.ndim == 3:
            w_grp = torch.bmm(su_s * (hs.unsqueeze(-1) * ls.unsqueeze(1)), sv_s.transpose(1, 2)) * gs.unsqueeze(1)
            W = W + w_grp.index_select(0, gids.detach().cpu().long()) * als.view(-1, 1, 1)
        else:
            w_sh = ((su_s * (hs.unsqueeze(-1) * ls.unsqueeze(0))) @ sv_s.t()) * gs.unsqueeze(0)
            W = W + w_sh.unsqueeze(0) * als.view(-1, 1, 1)
    return W


@torch.no_grad()
def apply_trismoe_nullspace_projection(
    gu_local: torch.Tensor,
    dn_local: torch.Tensor,
    x_moe_cpu: torch.Tensor,
    topk_idx_cpu: torch.Tensor,
    e0: int,
    e1: int,
    *,
    act_rank: int = 32,
    energy_keep: float = 0.99,
    swiglu_limit: float | None = None,
    n_iters: int = 12,
    min_tokens: int = 4,
    quant_fn=None,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Project each local expert's quantization error into the null space of its routed activations.

    Calls `trismoe_entropy.nullspace_project_quant_error` on routed calibration activations for both
    `gate_up` and `down`, and returns active-subspace-projected weight stacks ready for Dual-SVID init
    plus exact activation-weighted error metrics (`err_naive` vs `err_projected`).
    """
    x_gu_list, x_dn_list, _ = _collect_routed_expert_activations(
        x_moe_cpu, topk_idx_cpu, e0, e1, gu_local=gu_local, swiglu_limit=swiglu_limit,
    )
    assert x_dn_list is not None
    gu_out = gu_local.clone()
    dn_out = dn_local.clone()

    def _project_stack(w_stack: torch.Tensor, x_list: list[torch.Tensor], dst: torch.Tensor) -> dict:
        err_naive_sum = 0.0
        err_proj_sum = 0.0
        k_act_sum = 0.0
        energy_sum = 0.0
        n_proj = 0
        for le, xe in enumerate(x_list):
            if xe.shape[0] < min_tokens:
                continue
            we_np = w_stack[le].detach().float().cpu().numpy()
            xe_np = xe.numpy()
            w_ns, m = te.nullspace_project_quant_error(
                we_np,
                xe_np,
                quant_fn=quant_fn,
                energy_thresh=energy_keep,
                max_k_act=act_rank,
                n_iters=n_iters,
            )
            sub = te.build_activation_subspace(xe_np, energy_thresh=energy_keep, max_k_act=act_rank)
            if 0 < sub.k_act < sub.d_in:
                # Project teacher weight onto the active subspace so Dual-SVID allocates 100% of its
                # binary rank budget to active directions while leaving error in P_null.
                w_proj = (we_np.astype(np.float64) @ sub.P_act).astype(np.float32)
            else:
                w_proj = np.asarray(w_ns, dtype=np.float32)
            dst[le] = torch.from_numpy(w_proj).to(device=dst.device, dtype=dst.dtype)
            err_naive_sum += float(m["err_naive"])
            err_proj_sum += float(m["err_projected"])
            k_act_sum += float(m["k_act"])
            energy_sum += float(m["captured_energy"])
            n_proj += 1
        denom = max(1, n_proj)
        err_n = err_naive_sum / denom
        err_p = err_proj_sum / denom
        return {
            "experts_projected": n_proj,
            "err_naive": err_n,
            "err_projected": err_p,
            "rel_err_reduction": (err_n - err_p) / max(err_n, 1e-12) if n_proj > 0 else 0.0,
            "k_act_mean": k_act_sum / denom if n_proj > 0 else 0.0,
            "captured_energy_mean": energy_sum / denom if n_proj > 0 else 0.0,
        }

    m_gu = _project_stack(gu_local, x_gu_list, gu_out)
    m_dn = _project_stack(dn_local, x_dn_list, dn_out)
    return gu_out, dn_out, {"gate_up": m_gu, "down": m_dn}


@torch.no_grad()
def fit_stage1_shared_spectral_backbone(
    gu_local: torch.Tensor,
    dn_local: torch.Tensor,
    r_shared: int,
    *,
    layer_key: str,
    world: int = 1,
    rank: int = 0,
) -> tuple[dict[str, np.ndarray], dict[str, dict], dict]:
    """Extract global unquantized shared spectral backbone `(B_shared, U_shared)` across layer experts."""
    gu_cpu = gu_local.detach().float().cpu().numpy()
    dn_cpu = dn_local.detach().float().cpu().numpy()
    if world > 1:
        g_gu = [None] * world if rank == 0 else None
        g_dn = [None] * world if rank == 0 else None
        dist.gather_object(gu_cpu, g_gu, dst=0)
        dist.gather_object(dn_cpu, g_dn, dst=0)
    else:
        g_gu, g_dn = [gu_cpu], [dn_cpu]

    extra_tensors: dict[str, np.ndarray] = {}
    extra_stack_meta: dict[str, dict] = {}
    metrics: dict = {}
    if rank == 0:
        for sname, parts in (("gate_up", g_gu), ("down", g_dn)):
            w_all = np.concatenate(parts, axis=0)
            bb = te.fit_shared_spectral_backbone(w_all, int(r_shared))
            r_eff = int(bb["B_shared"].shape[0])
            base = f"{layer_key}.{sname}"
            extra_tensors[f"{base}.trismoe.B_shared"] = np.ascontiguousarray(bb["B_shared"], dtype=np.float16)
            extra_tensors[f"{base}.trismoe.U_shared"] = np.ascontiguousarray(bb["U_shared"], dtype=np.float16)
            bb_info = {
                "rank": r_eff,
                "mse_total": float(bb["mse_total"]),
                "backbone_bpw": float(bb["backbone_bpw"]),
                "delta_bpw": float(bb["delta_bpw"]),
                "total_bpw": float(bb["total_bpw"]),
            }
            extra_stack_meta[base] = {"trismoe_shared_backbone": bb_info}
            metrics[sname] = bb_info
    return extra_tensors, extra_stack_meta, metrics


@torch.no_grad()
def detect_layer_super_experts_ep(
    gu_local: torch.Tensor,
    dn_local: torch.Tensor,
    x_moe_cpu: torch.Tensor,
    topk_idx_cpu: torch.Tensor,
    e0: int,
    e1: int,
    *,
    se_topk: int,
    swiglu_limit: float | None = None,
    world: int = 1,
    rank: int = 0,
) -> tuple[list[int], dict]:
    """Detect top-`se_topk` Super Experts per layer from routed `down_proj` activations via `hybrid_evopress.detect_super_experts`."""
    if se_topk <= 0:
        return [], {}
    n_local = e1 - e0
    _, x_dn_list, _ = _collect_routed_expert_activations(
        x_moe_cpu, topk_idx_cpu, e0, e1, gu_local=gu_local, swiglu_limit=swiglu_limit, max_tokens_per_expert=512,
    )
    assert x_dn_list is not None
    dn_cpu = dn_local.detach().float().cpu()

    local_peaks = np.zeros((n_local,), dtype=np.float32)
    down_acts_map: dict[int, torch.Tensor] = {}
    for le in range(n_local):
        act_e = x_dn_list[le]
        if act_e.shape[0] > 0:
            y_dn = F.linear(act_e, dn_cpu[le])
            local_peaks[le] = float(y_dn.abs().max().item())
            if world == 1:
                down_acts_map[e0 + le] = y_dn
        else:
            # Fallback to down_proj weight outlier norm if expert saw 0 calibration tokens
            w_abs = dn_cpu[le].abs()
            score = float(w_abs.max().item() * torch.sqrt(w_abs.pow(2).mean() + 1e-12).item())
            local_peaks[le] = score
            if world == 1:
                down_acts_map[e0 + le] = torch.tensor([score], dtype=torch.float32)

    if world == 1:
        res = he.detect_super_experts(down_acts_map, top_k=int(se_topk), stat="max")
        se_ids = sorted(int(x) for x in res["se_ids"].tolist())
        info = {
            "se_ids": se_ids,
            "median_score": float(res["median_score"]),
            "max_outlier_ratio": float(res["outlier_ratios"].max().item()) if res["outlier_ratios"].numel() > 0 else 1.0,
        }
        return se_ids, info

    gathered = [None] * world if rank == 0 else None
    dist.gather_object(local_peaks, gathered, dst=0)
    bcast_obj = [None, None]
    if rank == 0:
        all_peaks = torch.from_numpy(np.concatenate(gathered, axis=0)).unsqueeze(-1)
        res = he.detect_super_experts(all_peaks, top_k=int(se_topk), stat="max")
        se_ids = sorted(int(x) for x in res["se_ids"].tolist())
        info = {
            "se_ids": se_ids,
            "median_score": float(res["median_score"]),
            "max_outlier_ratio": float(res["outlier_ratios"].max().item()) if res["outlier_ratios"].numel() > 0 else 1.0,
        }
        bcast_obj = [se_ids, info]
    dist.broadcast_object_list(bcast_obj, src=0)
    return bcast_obj[0], bcast_obj[1]


@torch.no_grad()
def fit_stage1_kbvq_biases(
    mod: LocalEPExperts | EPShardedTQ158Experts,
    gu_teacher_local: torch.Tensor,
    dn_teacher_local: torch.Tensor,
    x_moe_cpu: torch.Tensor,
    topk_idx_cpu: torch.Tensor,
    topk_w_cpu: torch.Tensor,
    e0: int,
    e1: int,
    *,
    layer_key: str,
    swiglu_limit: float | None = None,
    world: int = 1,
    rank: int = 0,
) -> tuple[dict[str, np.ndarray], torch.Tensor, torch.Tensor, dict]:
    """Fit exact closed-form KBVQ-MoE channel-wise biases `b_corr = E[(W_e - W_hat_e) x]` per expert.

    Saves tensors under exact repacker keys `<layer_key>.gate_up.lb.bias` and `<layer_key>.down.lb.bias`
    (`[n_expert, d_out]` float32) consumed directly by `glm53_moe.py` and `qwen4_moe.py`.
    """
    n_local = e1 - e0
    x_gu_list, _, w_list = _collect_routed_expert_activations(
        x_moe_cpu, topk_idx_cpu, e0, e1, topk_w_cpu=topk_w_cpu,
    )
    assert w_list is not None
    w_t_gu = gu_teacher_local.detach().float().cpu()
    w_t_dn = dn_teacher_local.detach().float().cpu()
    is_tq158 = isinstance(mod, EPShardedTQ158Experts)
    if is_tq158:
        w_q_gu, b_tq_gu = mod.reconstruct_local_weights("gu", eval_packed=True)
        w_q_dn, b_tq_dn = mod.reconstruct_local_weights("dn", eval_packed=True)
        se_map_gu = getattr(mod, "gu_se_slot_map", None)
        se_map_dn = getattr(mod, "dn_se_slot_map", None)
    else:
        w_q_gu = reconstruct_local_expert_weights(mod, "gu", eval_packed=True)
        w_q_dn = reconstruct_local_expert_weights(mod, "dn", eval_packed=True)
        b_tq_gu = b_tq_dn = None
        se_map_gu = se_map_dn = None

    b_gu_loc = np.zeros((n_local, mod.d_gu_out), dtype=np.float32)
    b_dn_loc = np.zeros((n_local, mod.d_dn_out), dtype=np.float32)

    mse_gu_before = mse_gu_after = 0.0
    mse_dn_before = mse_dn_after = 0.0
    drift_dn_before = drift_dn_after = 0.0
    n_fitted = 0

    for le in range(n_local):
        xe = x_gu_list[le]
        if xe.shape[0] == 0:
            continue
        is_se_gu = (se_map_gu is not None and int(se_map_gu[le].item()) >= 0)
        is_se_dn = (se_map_dn is not None and int(se_map_dn[le].item()) >= 0)
        rw = w_list[le].numpy()
        yt_gu = F.linear(xe, w_t_gu[le]).numpy()
        yq_gu = F.linear(xe, w_q_gu[le]).numpy()
        if b_tq_gu is not None and not is_se_gu:
            yq_gu = yq_gu + b_tq_gu[le].numpy()[None, :]
        if is_se_gu:
            bg = np.zeros((mod.d_gu_out,), dtype=np.float32)
        else:
            bg = np.asarray(te.fit_kbvq_channel_bias(yt_gu, yq_gu, routing_weights=rw), dtype=np.float32)
        b_gu_loc[le] = bg

        wn = np.maximum(0.0, rw.astype(np.float64))
        wn = wn / max(float(wn.sum()), 1e-30)
        mse_gu_before += float(np.sum(wn[:, None] * (yt_gu - yq_gu) ** 2)) / yt_gu.shape[1]
        mse_gu_after += float(np.sum(wn[:, None] * (yt_gu - (yq_gu + bg[None, :])) ** 2)) / yt_gu.shape[1]

        act_t = _swiglu(torch.from_numpy(yt_gu), swiglu_limit)
        act_q = _swiglu(torch.from_numpy(yq_gu + bg[None, :]), swiglu_limit)
        yt_dn = F.linear(act_t, w_t_dn[le]).numpy()
        yq_dn = F.linear(act_q, w_q_dn[le]).numpy()
        if b_tq_dn is not None and not is_se_dn:
            yq_dn = yq_dn + b_tq_dn[le].numpy()[None, :]
        if is_se_dn:
            bd = np.zeros((mod.d_dn_out,), dtype=np.float32)
        else:
            bd = np.asarray(te.fit_kbvq_channel_bias(yt_dn, yq_dn, routing_weights=rw), dtype=np.float32)
        b_dn_loc[le] = bd

        diff_b = yt_dn - yq_dn
        diff_a = yt_dn - (yq_dn + bd[None, :])
        mse_dn_before += float(np.sum(wn[:, None] * diff_b ** 2)) / yt_dn.shape[1]
        mse_dn_after += float(np.sum(wn[:, None] * diff_a ** 2)) / yt_dn.shape[1]
        drift_dn_before += float(np.linalg.norm(np.sum(wn[:, None] * diff_b, axis=0)))
        drift_dn_after += float(np.linalg.norm(np.sum(wn[:, None] * diff_a, axis=0)))
        n_fitted += 1

    if world > 1:
        g_bg = [None] * world if rank == 0 else None
        g_bd = [None] * world if rank == 0 else None
        dist.gather_object(b_gu_loc, g_bg, dst=0)
        dist.gather_object(b_dn_loc, g_bd, dst=0)
    else:
        g_bg, g_bd = [b_gu_loc], [b_dn_loc]

    bias_tensors: dict[str, np.ndarray] = {}
    if rank == 0:
        bias_tensors[f"{layer_key}.gate_up.lb.bias"] = np.ascontiguousarray(np.concatenate(g_bg, axis=0), dtype=np.float32)
        bias_tensors[f"{layer_key}.down.lb.bias"] = np.ascontiguousarray(np.concatenate(g_bd, axis=0), dtype=np.float32)

    denom = max(1, n_fitted)
    metrics = {
        "experts_fitted": n_fitted,
        "gate_up_mse_before": mse_gu_before / denom,
        "gate_up_mse_after": mse_gu_after / denom,
        "down_mse_before": mse_dn_before / denom,
        "down_mse_after": mse_dn_after / denom,
        "down_mean_drift_before": drift_dn_before / denom,
        "down_mean_drift_after": drift_dn_after / denom,
    }
    return bias_tensors, torch.from_numpy(b_gu_loc), torch.from_numpy(b_dn_loc), metrics


def _reconstruct_weights_from_packed_tensors(
    layer_tensors: dict[str, np.ndarray],
    stacks_meta: dict[str, dict],
    layer_key: str,
) -> dict[str, np.ndarray]:
    """Reconstruct FP32 expert weight stacks `[E, d_out, d_in]` from packed `lb-inkling-experts-v1` tensors."""
    out: dict[str, np.ndarray] = {}
    for sname in ("gate_up", "down"):
        base = f"{layer_key}.{sname}"
        st = stacks_meta[base]
        rk = int(st["rank"])
        n_exp = int(st["experts"])
        d_out = int(st["d_out"])
        d_in = int(st["d_in"])
        w = np.zeros((n_exp, d_out, d_in), dtype=np.float32)
        for pfx in st["paths"]:
            su = unpack_signs_nd(layer_tensors[f"{base}.{pfx}.u_bits"], rk).astype(np.float32)
            sv = unpack_signs_nd(layer_tensors[f"{base}.{pfx}.v_bits"], rk).astype(np.float32)
            h = layer_tensors[f"{base}.{pfx}.h"].astype(np.float32)
            g = layer_tensors[f"{base}.{pfx}.g"].astype(np.float32)
            l = layer_tensors[f"{base}.{pfx}.l"].astype(np.float32)
            u_scaled = su * (h[:, :, None] * l[:, None, :])
            w += np.einsum("eor,eir->eoi", u_scaled, sv) * g[:, None, :]
        if st.get("shared_rank", 0) > 0 and f"{base}.shared.u_bits" in layer_tensors:
            rk_s = int(st["shared_rank"])
            su_s = unpack_signs_nd(layer_tensors[f"{base}.shared.u_bits"], rk_s).astype(np.float32)
            sv_s = unpack_signs_nd(layer_tensors[f"{base}.shared.v_bits"], rk_s).astype(np.float32)
            hs = layer_tensors[f"{base}.shared.h"].astype(np.float32)
            gs = layer_tensors[f"{base}.shared.g"].astype(np.float32)
            ls = layer_tensors[f"{base}.shared.l"].astype(np.float32)
            als = layer_tensors[f"{base}.shared.alpha"].astype(np.float32)
            if su_s.ndim == 3 and f"{base}.shared.group_ids" in layer_tensors:
                gids = layer_tensors[f"{base}.shared.group_ids"].astype(np.int64)
                w_grp = np.einsum("gor,gir->goi", su_s * (hs[:, :, None] * ls[:, None, :]), sv_s) * gs[:, None, :]
                w += w_grp[gids] * als[:, None, None]
            else:
                w_sh = ((su_s * (hs[:, None] * ls[None, :])) @ sv_s.T) * gs[None, :]
                w += w_sh[None, :, :] * als[:, None, None]
        out[sname] = w
    return out


def encode_layer_entropy_codec(
    layer_tensors: dict[str, np.ndarray],
    stacks_meta: dict[str, dict],
    *,
    codec: str,
    layer_key: str,
    weights_for_nwc: dict[str, np.ndarray] | None = None,
    nwc_latent_dim: int = 4,
    nwc_latent_bits: int = 3,
    nwc_steps: int = 40,
    block_size_gr: int = 256,
    block_size_rans: int = 8192,
    nwc_block_size: int = 32,
    seed: int = 42,
) -> tuple[bytes, dict]:
    """Encode a layer's packed sign or expert weights with `golomb_rice`, `rans`, or `nwc`.

    Returns `(payload_bytes, layer_summary)` suitable for writing to `<out>.entropy.bin` + `.entropy.json`
    and lossless/verified decoding via `decode_layer_entropy_payload`.
    """
    if codec not in ENTROPY_CODEC_CHOICES or codec == "none":
        raise ValueError(f"Unsupported active entropy codec: {codec!r}")

    chunks = bytearray()
    entries: list[dict] = []
    total_weights = 0
    total_payload_bytes = 0
    total_overhead_bytes = 0

    if codec in ("golomb_rice", "rans"):
        for sname in ("gate_up", "down"):
            base = f"{layer_key}.{sname}"
            st = stacks_meta[base]
            rk = int(st["rank"])
            for pfx in st["paths"]:
                for leaf in ("u_bits", "v_bits"):
                    tname = f"{base}.{pfx}.{leaf}"
                    if tname not in layer_tensors:
                        continue
                    signs = unpack_signs_nd(layer_tensors[tname], rk).astype(np.int16)
                    offset = len(chunks)
                    if codec == "golomb_rice":
                        enc = te.golomb_rice_encode_trits(signs, block_size=block_size_gr)
                        bs = enc["bitstream"]
                        chunks.extend(bs)
                        total_weights += int(enc["total_weights"])
                        total_payload_bytes += len(bs)
                        total_overhead_bytes += 4 * int(enc["block_offsets"].size)
                        entries.append({
                            "name": tname,
                            "shape": list(signs.shape),
                            "total_weights": int(enc["total_weights"]),
                            "block_size": int(enc["block_size"]),
                            "block_offsets": enc["block_offsets"].tolist(),
                            "offset": offset,
                            "nbytes": len(bs),
                            "bpw_payload": float(enc["bpw_payload"]),
                            "bpw_total": float(enc["bpw_total"]),
                        })
                    else:
                        # Map {-1, 0, +1} -> {2, 0, 1} matching C++ llama_trits_to_symbols
                        syms = np.where(signs == 0, 0, np.where(signs > 0, 1, 2)).astype(np.uint16)
                        enc = te.rans_encode_symbols(syms, alphabet_size=3, block_size=block_size_rans)
                        bs = enc["bitstream"]
                        chunks.extend(bs)
                        total_weights += int(enc["total_symbols"])
                        total_payload_bytes += len(bs)
                        total_overhead_bytes += 2 * int(enc["table"].alphabet_size) + 4 * int(enc["block_offsets"].size)
                        entries.append({
                            "name": tname,
                            "shape": list(signs.shape),
                            "total_symbols": int(enc["total_symbols"]),
                            "block_size": int(enc["block_size"]),
                            "alphabet_size": int(enc["table"].alphabet_size),
                            "table_freq": enc["table"].freq.tolist(),
                            "block_offsets": enc["block_offsets"].tolist(),
                            "offset": offset,
                            "nbytes": len(bs),
                            "bpw_payload": float(enc["bpw_payload"]),
                            "bpw_total": float(enc["bpw_total"]),
                        })
        bpw_payload = (8.0 * total_payload_bytes / total_weights) if total_weights > 0 else 0.0
        bpw_total = (8.0 * (total_payload_bytes + total_overhead_bytes) / total_weights) if total_weights > 0 else 0.0
        summary = {
            "layer_key": layer_key,
            "codec": codec,
            "total_weights": total_weights,
            "payload_bytes": total_payload_bytes,
            "bpw_payload": bpw_payload,
            "bpw_total": bpw_total,
            "entries": entries,
        }
        return bytes(chunks), summary

    # NWC shared 2-layer SiLU MLP decoder across all experts per projection
    w_dict = weights_for_nwc if weights_for_nwc is not None else _reconstruct_weights_from_packed_tensors(
        layer_tensors, stacks_meta, layer_key,
    )
    mse_sum = 0.0
    mse_cnt = 0
    for s_idx, sname in enumerate(("gate_up", "down")):
        w_stack = np.asarray(w_dict[sname], dtype=np.float32)
        n_exp = int(w_stack.shape[0])
        mat_elems = int(w_stack[0].size)
        bs = min(int(nwc_block_size), mat_elems)
        hidden_dim = max(16, 4 * int(nwc_latent_dim))
        # Build unit-RMS normalized blocks for shared decoder training (capped for fast Stage-1 training)
        block_list = []
        for e in range(n_exp):
            flat = w_stack[e].ravel()
            rms = float(np.sqrt(np.mean(flat.astype(np.float64) ** 2))) if flat.size > 0 else 1.0
            rms = rms if rms > 1e-12 else 1.0
            nb = (flat.size + bs - 1) // bs
            pad = np.zeros(nb * bs, dtype=np.float32)
            pad[: flat.size] = flat / rms
            block_list.append(pad.reshape(nb, bs))
        all_blocks = np.concatenate(block_list, axis=0)
        if all_blocks.shape[0] > 512:
            stride = max(1, all_blocks.shape[0] // 512)
            train_blocks = all_blocks[::stride][:512]
        else:
            train_blocks = all_blocks

        dec = te.NWCSharedDecoder(
            latent_dim=int(nwc_latent_dim),
            hidden_dim=hidden_dim,
            block_size=bs,
            latent_bits=int(nwc_latent_bits),
            seed=seed + s_idx * 31,
        )
        dec.fit(train_blocks, steps=int(nwc_steps), ste_start=max(1, int(nwc_steps) // 3), seed=seed + s_idx * 31)
        dec_bytes = dec.export_binary()
        dec_offset = len(chunks)
        chunks.extend(dec_bytes)

        enc_experts = []
        exp_entries = []
        stack_mse = 0.0
        for e in range(n_exp):
            enc_e = dec.encode_weights(w_stack[e], gn_iters=6, discrete_passes=1)
            rec_e = dec.decode_expert(enc_e).reshape(w_stack[e].shape)
            stack_mse += float(np.mean((w_stack[e] - rec_e) ** 2))
            enc_experts.append(enc_e)
            pl = enc_e["packed_latents"]
            e_off = len(chunks)
            chunks.extend(pl)
            total_weights += int(enc_e["n_weights"])
            total_payload_bytes += len(pl)
            total_overhead_bytes += 2  # FP16 expert scale
            exp_entries.append({
                "expert": e,
                "n_weights": int(enc_e["n_weights"]),
                "n_blocks": int(enc_e["n_blocks"]),
                "latent_dim": int(enc_e["latent_dim"]),
                "latent_bits": int(enc_e["latent_bits"]),
                "expert_scale": float(enc_e["expert_scale"]),
                "offset": e_off,
                "nbytes": len(pl),
            })
        total_overhead_bytes += dec.param_count * 2  # FP16 shared decoder params
        stack_bpw = float(dec.effective_bpw(enc_experts, decoder_bits_per_param=16))
        stack_mse /= max(1, n_exp)
        mse_sum += stack_mse
        mse_cnt += 1
        entries.append({
            "name": f"{layer_key}.{sname}",
            "shape": list(w_stack.shape),
            "decoder_offset": dec_offset,
            "decoder_nbytes": len(dec_bytes),
            "latent_dim": int(nwc_latent_dim),
            "hidden_dim": hidden_dim,
            "block_size": bs,
            "latent_bits": int(nwc_latent_bits),
            "bpw_total": stack_bpw,
            "recon_mse": stack_mse,
            "experts": exp_entries,
        })

    bpw_payload = (8.0 * total_payload_bytes / total_weights) if total_weights > 0 else 0.0
    bpw_total = (8.0 * (total_payload_bytes + total_overhead_bytes) / total_weights) if total_weights > 0 else 0.0
    summary = {
        "layer_key": layer_key,
        "codec": codec,
        "total_weights": total_weights,
        "payload_bytes": total_payload_bytes,
        "bpw_payload": bpw_payload,
        "bpw_total": bpw_total,
        "recon_mse": mse_sum / max(1, mse_cnt),
        "entries": entries,
    }
    return bytes(chunks), summary


def decode_layer_entropy_payload(payload: bytes, layer_summary: dict) -> dict[str, np.ndarray]:
    """Decode a layer's entropy payload written by `encode_layer_entropy_codec` back into numpy arrays."""
    codec = layer_summary["codec"]
    out: dict[str, np.ndarray] = {}
    if codec == "golomb_rice":
        for ent in layer_summary["entries"]:
            off = int(ent["offset"])
            bs = payload[off: off + int(ent["nbytes"])]
            rec = te.golomb_rice_decode_trits({
                "total_weights": int(ent["total_weights"]),
                "block_size": int(ent["block_size"]),
                "block_offsets": np.asarray(ent["block_offsets"], dtype=np.uint32),
                "bitstream": bs,
            })
            out[ent["name"]] = rec.reshape(ent["shape"])
    elif codec == "rans":
        for ent in layer_summary["entries"]:
            off = int(ent["offset"])
            bs = payload[off: off + int(ent["nbytes"])]
            freq = np.asarray(ent["table_freq"], dtype=np.uint16)
            A = int(ent["alphabet_size"])
            cdf = np.zeros(A, dtype=np.uint16)
            slot_to_sym = np.zeros(te.RANS_M, dtype=np.uint16)
            acc = 0
            for s in range(A):
                f_val = int(freq[s])
                cdf[s] = acc
                if f_val > 0:
                    slot_to_sym[acc: acc + f_val] = s
                acc += f_val
            tbl = te.RANSTable(alphabet_size=A, freq=freq, cdf=cdf, slot_to_sym=slot_to_sym)
            syms = te.rans_decode_symbols({
                "total_symbols": int(ent["total_symbols"]),
                "block_size": int(ent["block_size"]),
                "table": tbl,
                "block_offsets": np.asarray(ent["block_offsets"], dtype=np.uint32),
                "bitstream": bs,
            })
            trits = np.where(syms == 0, 0, np.where(syms == 1, 1, -1)).astype(np.int16)
            out[ent["name"]] = trits.reshape(ent["shape"])
    elif codec == "nwc":
        for ent in layer_summary["entries"]:
            doff = int(ent["decoder_offset"])
            dec = te.NWCSharedDecoder.from_binary(payload[doff: doff + int(ent["decoder_nbytes"])])
            shape = tuple(int(s) for s in ent["shape"])
            w_rec = np.zeros(shape, dtype=np.float32)
            for e_ent in ent["experts"]:
                e_off = int(e_ent["offset"])
                enc_e = {
                    "n_weights": int(e_ent["n_weights"]),
                    "n_blocks": int(e_ent["n_blocks"]),
                    "latent_dim": int(e_ent["latent_dim"]),
                    "latent_bits": int(e_ent["latent_bits"]),
                    "expert_scale": float(e_ent["expert_scale"]),
                    "packed_latents": payload[e_off: e_off + int(e_ent["nbytes"])],
                }
                w_rec[int(e_ent["expert"])] = dec.decode_expert(enc_e).reshape(shape[1:])
            out[ent["name"]] = w_rec
    else:
        raise ValueError(f"Unsupported entropy codec in summary: {codec!r}")
    return out


def decode_entropy_artifact(bin_path: str | Path, json_path: str | Path) -> dict[str, dict[str, np.ndarray]]:
    """Decode a full `.entropy.bin` + `.entropy.json` artifact produced by Stage-1."""
    payload = Path(bin_path).read_bytes()
    meta = json.loads(Path(json_path).read_text())
    out: dict[str, dict[str, np.ndarray]] = {}
    for lkey, lsum in meta["layers"].items():
        out[lkey] = decode_layer_entropy_payload(payload, lsum)
    return out


def augment_packed_layer_safetensors(
    packed_path: Path,
    extra_tensors: dict[str, np.ndarray],
    extra_stack_meta: dict[str, dict] | None = None,
) -> None:
    """Atomically add extra tensors (e.g. `.lb.bias`, `.trismoe.*`) and stack metadata to a packed layer file."""
    with safe_open(str(packed_path), framework="np") as f:
        md = dict(f.metadata() or {})
        tensors = {k: f.get_tensor(k) for k in f.keys()}
    stacks = json.loads(md.get("stacks", "{}"))
    if extra_stack_meta:
        for st_key, st_upd in extra_stack_meta.items():
            if st_key in stacks:
                stacks[st_key].update(st_upd)
    tensors.update(extra_tensors)
    md["stacks"] = json.dumps(stacks)
    tmp = str(packed_path) + ".part"
    np_save_file(tensors, tmp, metadata=md)
    os.replace(tmp, packed_path)


@torch.no_grad()
def apply_trismoe_stage1_hooks(
    mod: LocalEPExperts,
    gu_teacher_local: torch.Tensor | None,
    dn_teacher_local: torch.Tensor | None,
    x_moe_cpu: torch.Tensor,
    topk_idx_cpu: torch.Tensor,
    topk_w_cpu: torch.Tensor,
    e0: int,
    e1: int,
    *,
    layer_key: str,
    packed_path: Path | None = None,
    swiglu_limit: float | None = None,
    trismoe_shared_backbone_rank: int = 0,
    kbvq_bias: bool = False,
    entropy_codec: str = "none",
    nwc_latent_dim: int = 4,
    nwc_latent_bits: int = 3,
    nwc_steps: int = 40,
    world: int = 1,
    rank: int = 0,
    seed: int = 42,
) -> dict:
    """Run post-training Stage-1 TriS-MoE hooks: shared spectral backbone, KBVQ bias, and entropy coding."""
    extra_tensors: dict[str, np.ndarray] = {}
    extra_stack_meta: dict[str, dict] = {}
    metrics: dict = {}
    b_gu_local: torch.Tensor | None = None
    b_dn_local: torch.Tensor | None = None

    if trismoe_shared_backbone_rank > 0:
        if gu_teacher_local is None or dn_teacher_local is None:
            raise ValueError("gu_teacher_local and dn_teacher_local are required for --trismoe-shared-backbone-rank")
        bb_tensors, bb_stack_meta, bb_metrics = fit_stage1_shared_spectral_backbone(
            gu_teacher_local, dn_teacher_local, trismoe_shared_backbone_rank,
            layer_key=layer_key, world=world, rank=rank,
        )
        extra_tensors.update(bb_tensors)
        extra_stack_meta.update(bb_stack_meta)
        metrics["trismoe_shared_backbone"] = bb_metrics

    if kbvq_bias:
        if gu_teacher_local is None or dn_teacher_local is None:
            raise ValueError("gu_teacher_local and dn_teacher_local are required for --kbvq-bias")
        bias_tensors, b_gu_local, b_dn_local, kbvq_metrics = fit_stage1_kbvq_biases(
            mod, gu_teacher_local, dn_teacher_local,
            x_moe_cpu, topk_idx_cpu, topk_w_cpu, e0, e1,
            layer_key=layer_key, swiglu_limit=swiglu_limit, world=world, rank=rank,
        )
        extra_tensors.update(bias_tensors)
        metrics["kbvq_bias"] = kbvq_metrics

    if rank == 0 and packed_path is not None and (extra_tensors or extra_stack_meta):
        augment_packed_layer_safetensors(packed_path, extra_tensors, extra_stack_meta)

    entropy_payload = b""
    entropy_summary: dict | None = None
    if entropy_codec != "none" and rank == 0:
        if packed_path is not None and packed_path.exists():
            with safe_open(str(packed_path), framework="np") as f:
                layer_tensors = {k: f.get_tensor(k) for k in f.keys()}
                stacks_meta = json.loads(f.metadata()["stacks"])
        else:
            local_packed = mod.pack_local_cpu()
            layer_tensors = {}
            stacks_meta = {}
            for sname, d_out, d_in, rk in (
                ("gate_up", mod.d_gu_out, mod.d_in, mod.r_gu),
                ("down", mod.d_dn_out, mod.d_mid, mod.r_dn),
            ):
                base = f"{layer_key}.{sname}"
                for k, v in local_packed[sname].items():
                    layer_tensors[f"{base}.{k}"] = v
                stacks_meta[base] = {
                    "rank": rk, "d_out": d_out, "d_in": d_in,
                    "experts": mod.n_local, "paths": list(mod.prefixes),
                }
        weights_for_nwc = None
        if entropy_codec == "nwc" and world == 1:
            weights_for_nwc = {
                "gate_up": reconstruct_local_expert_weights(mod, "gu", eval_packed=True).numpy(),
                "down": reconstruct_local_expert_weights(mod, "dn", eval_packed=True).numpy(),
            }
        entropy_payload, entropy_summary = encode_layer_entropy_codec(
            layer_tensors, stacks_meta,
            codec=entropy_codec, layer_key=layer_key,
            weights_for_nwc=weights_for_nwc,
            nwc_latent_dim=nwc_latent_dim, nwc_latent_bits=nwc_latent_bits,
            nwc_steps=nwc_steps, seed=seed,
        )
        metrics["entropy_codec"] = {
            "codec": entropy_codec,
            "total_weights": entropy_summary["total_weights"],
            "payload_bytes": entropy_summary["payload_bytes"],
            "bpw_payload": entropy_summary["bpw_payload"],
            "bpw_total": entropy_summary["bpw_total"],
            **({"recon_mse": entropy_summary["recon_mse"]} if "recon_mse" in entropy_summary else {}),
        }

    return {
        "extra_tensors": extra_tensors,
        "extra_stack_meta": extra_stack_meta,
        "b_gu_local": b_gu_local,
        "b_dn_local": b_dn_local,
        "entropy_payload": entropy_payload,
        "entropy_summary": entropy_summary,
        "metrics": metrics,
    }


def train_one_layer_ep(
    mod: LocalEPExperts,
    x_s_cpu: torch.Tensor,
    idx_s_cpu: torch.Tensor,
    w_s_cpu: torch.Tensor,
    y_opt_cpu: torch.Tensor,
    w_tok_cpu: torch.Tensor,
    *,
    opt_name: str = "c_adamw8bit",
    steps: int = 200,
    batch_tokens: int = 16384,
    lr: float = 1.5e-4,
    scale_lr: float = 1.5e-4,
    block: int = 128,
    resqadam_rank: int = 32,
    resqadam_interval: int = 200,
    teacher_gu_dn: tuple[torch.Tensor, torch.Tensor] | None = None,
    per_expert_weight: float = 0.0,
    gsq_anneal: bool = False,
    gsq_k_start: float = 8.0,
    gsq_k_end: float = 48.0,
    gsq_noise_start: float = 0.012,
    gsq_noise_cutoff: float = 0.70,
    trust_radius: float = 0.0,
    device: torch.device,
    seed: int = 0,
) -> dict:
    """Jointly train all E experts of one sparse layer across EP ranks with differentiable `ep_all_reduce_sum`."""
    N_tok_total = x_s_cpu.shape[0] * x_s_cpu.shape[1]
    H = x_s_cpu.shape[-1]
    K = idx_s_cpu.shape[-1]
    x_flat = x_s_cpu.reshape(N_tok_total, H)
    idx_flat = idx_s_cpu.reshape(N_tok_total, K)
    w_flat = w_s_cpu.reshape(N_tok_total, K)
    y_flat = y_opt_cpu.reshape(N_tok_total, H)
    wt_flat = w_tok_cpu.reshape(N_tok_total)

    opt_lat, opt_scales = build_expert_optimizers(
        mod.latent_params(), mod.scale_params(), opt_name, lr=lr, scale_lr=scale_lr,
        block=block, resqadam_rank=resqadam_rank, resqadam_interval=resqadam_interval, seed=seed,
    )

    n_val = min(8192, max(16, N_tok_total // 8))
    xv = x_flat[:n_val].to(device)
    iv = idx_flat[:n_val].to(device, torch.int64)
    wv = w_flat[:n_val].to(device, torch.float32)
    yv = y_flat[:n_val].to(device, torch.float32)
    wtv = wt_flat[:n_val].to(device, torch.float32)
    yv_norm_sq = (wtv.unsqueeze(-1) * yv.pow(2)).sum().clamp_min(1e-8)

    @torch.no_grad()
    def val_packed():
        yp = mod.forward_local(xv, iv, wv, eval_packed=True).float()
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(yp, op=dist.ReduceOp.SUM)
        rel_mse = float((wtv.unsqueeze(-1) * (yp - yv).pow(2)).sum() / yv_norm_sq)
        cos = float(F.cosine_similarity(yp.reshape(-1), yv.reshape(-1), dim=0))
        return cos, rel_mse

    cos0, mse0 = val_packed()
    tr_lo = n_val if N_tok_total > 2 * n_val else 0
    tr_n = N_tok_total - tr_lo

    # Identical RNG seed across EP ranks so every rank samples the EXACT same token batch
    gen = torch.Generator(device="cpu").manual_seed(seed + 777)
    warmup = max(1, int(0.05 * steps))
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        if step <= warmup:
            mult = step / warmup
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
        if opt_lat is not None:
            for pg in opt_lat.param_groups:
                pg["lr"] = lr * mult
            opt_lat.zero_grad(set_to_none=True)
        if opt_scales is not None:
            for pg in opt_scales.param_groups:
                pg["lr"] = scale_lr * mult
            opt_scales.zero_grad(set_to_none=True)

        sel = torch.randint(tr_lo, N_tok_total, (min(batch_tokens, tr_n),), generator=gen)
        xb = x_flat.index_select(0, sel).to(device, non_blocking=True)
        ib = idx_flat.index_select(0, sel).to(device, torch.int64, non_blocking=True)
        wb = w_flat.index_select(0, sel).to(device, torch.float32, non_blocking=True)
        yb = y_flat.index_select(0, sel).to(device, torch.float32, non_blocking=True)
        wtb = wt_flat.index_select(0, sel).to(device, torch.float32, non_blocking=True)

        if gsq_anneal:
            cur_k, cur_noise = gr.gsq_anneal_schedule(
                step, steps,
                k_start=gsq_k_start, k_end=gsq_k_end,
                noise_start=gsq_noise_start, noise_cutoff_frac=gsq_noise_cutoff,
            )
        else:
            cur_k, cur_noise = Q.SMOOTHSIGN_K, 0.0

        use_per_exp = (teacher_gu_dn is not None and per_expert_weight > 0.0)
        if use_per_exp:
            y_loc, per_err, per_ref = mod.forward_local(
                xb, ib, wb, eval_packed=False,
                smooth_k=cur_k, noise_scale=cur_noise, trust_radius=trust_radius, teacher_gu_dn=teacher_gu_dn,
            )
            per_err_tot = ep_all_reduce_sum(per_err)
            per_ref_tot = ep_all_reduce_sum(per_ref).clamp_min(1e-8)
            per_loss = per_err_tot / per_ref_tot
        else:
            y_loc = mod.forward_local(
                xb, ib, wb, eval_packed=False,
                smooth_k=cur_k, noise_scale=cur_noise, trust_radius=trust_radius,
            )
            per_loss = None

        y_tot = ep_all_reduce_sum(y_loc).float()
        loss = (wtb.unsqueeze(-1) * (y_tot - yb).pow(2)).sum() / (wtb.unsqueeze(-1) * yb.pow(2)).sum().clamp_min(1e-8)
        if per_loss is not None:
            loss = loss + per_expert_weight * per_loss
        loss.backward()
        if opt_lat is not None:
            opt_lat.step()
        if opt_scales is not None:
            opt_scales.step()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dt = time.perf_counter() - t0
    cos1, mse1 = val_packed()
    del opt_lat, opt_scales
    return dict(cos0=cos0, rel_mse0=mse0, cos1=cos1, rel_mse1=mse1, train_s=dt, ms_step=1000.0 * dt / max(1, steps))


@torch.no_grad()
def _compute_ep_outlier_split_indices(
    dn_local: torch.Tensor,
    split_ratio: float,
    world: int = 1,
) -> torch.Tensor:
    """Compute consistent intermediate outlier channel split indices across all EP ranks."""
    if split_ratio <= 0.0:
        return torch.empty((0,), dtype=torch.int64, device=dn_local.device)
    d_ff = int(dn_local.shape[-1])
    if d_ff == 0:
        return torch.empty((0,), dtype=torch.int64, device=dn_local.device)
    if world <= 1 or not (dist.is_available() and dist.is_initialized()):
        return compute_outlier_split_indices(dn_local, split_ratio=split_ratio)
    local_peak = dn_local.detach().float().abs().amax(dim=(0, 1))
    dist.all_reduce(local_peak, op=dist.ReduceOp.MAX)
    k = min(d_ff, max(1, int(round(d_ff * float(split_ratio)))))
    return torch.topk(local_peak, k=k, largest=True).indices.sort().values.to(torch.int64)


def run_stage1(
    adapter: MoEModelAdapter,
    *,
    model_dir: str,
    corpus_path: str,
    out_dir: str | Path,
    hf_fp8_dir: str = "",
    quant_format: str = "littlebit",
    tq158_layers: str = "",
    only_scheduled_layers: bool = False,
    skip_layers: str = "",
    q4k_layers: str = "",
    e8_layers: str = "",
    e8_q: int = 4,
    e8_group_size: int = 128,
    bitcos_pack: bool = False,
    outlier_split_ratio: float = 0.0,
    se_quant: str = "fp16",
    ep_staging_dir: str = "",
    tequila_lambda: float = 1e-3,
    als_iters: int = 2,
    se_topk: int = 0,
    spqr_ratio: float = 0.0,
    bpw: float = 1.5,
    residual: bool = True,
    cal_seqs: int = 256,
    steps: int = 200,
    batch_tokens: int = 16384,
    optimizer: str = "c_adamw8bit",
    lr: float = 1.5e-4,
    scale_lr: float = 1.5e-4,
    block: int = 128,
    svd_mode: str = "exact",
    latent_dtype: str = "bf16",
    save_latents_dir: str = "",
    per_expert_weight: float = 0.0,
    refine_hg: int = 0,
    init_whiten: str = "none",
    whiten_alpha: float = 0.5,
    whiten_damp: float = 1e-4,
    gsq_anneal: bool = False,
    gsq_k_start: float = 8.0,
    gsq_k_end: float = 48.0,
    gsq_noise_start: float = 0.012,
    gsq_noise_cutoff: float = 0.70,
    trust_radius: float = 0.0,
    hadamard_block: int = 0,
    shared_rank: int = 0,
    shared_groups: int = 1,
    rco_mask: str = "",
    bpw_schedule: str = "",
    expert_bpw_schedule: str = "",
    trismoe_nullspace: bool = False,
    trismoe_act_rank: int = 32,
    trismoe_energy_keep: float = 0.99,
    trismoe_shared_backbone_rank: int = 0,
    kbvq_bias: bool = False,
    entropy_codec: str = "none",
    nwc_latent_dim: int = 4,
    nwc_latent_bits: int = 3,
    nwc_steps: int = 40,
    super_experts_k: int = 0,
    fit_bias_correction: bool = False,
    start_layer: int | None = None,
    end_layer: int | None = None,
    seed: int = 42,
    device: torch.device | None = None,
    rank: int = 0,
    world: int = 1,
    log=print,
) -> dict:
    """Programmatic entry point for Stage 1 (returns metrics dict + merged artifact path)."""
    if quant_format not in QUANT_FORMAT_CHOICES:
        raise ValueError(f"quant_format must be one of {QUANT_FORMAT_CHOICES}, got {quant_format!r}")
    if entropy_codec not in ENTROPY_CODEC_CHOICES:
        raise ValueError(f"entropy_codec must be one of {ENTROPY_CODEC_CHOICES}, got {entropy_codec!r}")
    if se_quant not in SE_QUANT_CHOICES:
        raise ValueError(f"se_quant must be one of {SE_QUANT_CHOICES}, got {se_quant!r}")
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_p = Path(out_dir)
    if rank == 0:
        out_p.mkdir(parents=True, exist_ok=True)
    if world > 1:
        dist.barrier()

    tq_layer_set = parse_layer_spec(tq158_layers)
    skip_layer_set = parse_layer_spec(skip_layers)
    q4k_layer_set = parse_layer_spec(q4k_layers)
    e8_layer_set = parse_layer_spec(e8_layers)
    staging_p = Path(ep_staging_dir) if ep_staging_dir else None

    ids_all = torch.load(corpus_path, map_location="cpu", weights_only=True)
    ids_cal = ids_all[:cal_seqs].to(torch.long)

    model = adapter.load_non_expert_backbone(model_dir, cache_dir=str(out_p / "ple_cache"), log=log)
    sparse_layers = adapter.sparse_layer_indices(model)
    rco_keep = gr.load_rco_keep_indices(rco_mask, layer_indices=sparse_layers) if rco_mask else None
    if rco_keep is not None:
        n_experts = adapter.apply_rco_mask(model, rco_keep)
        log(f"[Stage1] Applied RCO expert mask ({rco_mask}): kept {n_experts} experts/layer")
    else:
        n_experts = adapter.n_experts(model)
    bpw_sched = gr.load_bpw_schedule(bpw_schedule) if bpw_schedule else {}
    exp_bpw_sched = gr.load_expert_bpw_schedule(expert_bpw_schedule) if expert_bpw_schedule else {}
    assert n_experts % world == 0, f"n_experts={n_experts} must divide EP world={world}"
    per_rank = n_experts // world
    e0, e1 = rank * per_rank, (rank + 1) * per_rank

    lo_l = sparse_layers[0] if start_layer is None else start_layer
    hi_l = sparse_layers[-1] if end_layer is None else end_layer
    target_layers = [L_idx for L_idx in sparse_layers if lo_l <= L_idx <= hi_l]
    scheduled_layers = set(bpw_sched.keys()) | set(exp_bpw_sched.keys()) | tq_layer_set | e8_layer_set
    if only_scheduled_layers and not scheduled_layers:
        raise ValueError(
            "--only-scheduled-layers requires at least one layer in --bpw-schedule, "
            "--expert-bpw-schedule, --tq158-layers, or --e8-layers"
        )

    def _resolve_layer_mode(lid: int) -> str:
        if lid in skip_layer_set:
            return "skip"
        if lid in q4k_layer_set:
            return "q4_k"
        if only_scheduled_layers and lid not in scheduled_layers:
            return "skip"
        if lid in e8_layer_set:
            return "e8"
        if quant_format == "tq158":
            return "tq158" if (not tq_layer_set or lid in tq_layer_set) else "dense"
        return "tq158" if lid in tq_layer_set else "littlebit"

    layer_modes = {L_idx: _resolve_layer_mode(L_idx) for L_idx in target_layers}
    active_quant_layers = [L_idx for L_idx in target_layers if layer_modes[L_idx] in ("tq158", "littlebit", "e8")]
    max_active_layer = max(active_quant_layers) if active_quant_layers else -1
    if only_scheduled_layers or skip_layer_set or q4k_layer_set or e8_layer_set:
        log(
            f"[Stage1] Layer plan ({len(active_quant_layers)}/{len(target_layers)} quantized): "
            f"quant={active_quant_layers} q4k={sorted(L for L in target_layers if layer_modes[L] == 'q4_k')} "
            f"e8={sorted(L for L in target_layers if layer_modes[L] == 'e8')} "
            f"skip={sorted(L for L in target_layers if layer_modes[L] == 'skip')}"
        )

    lat_dt = torch.bfloat16 if latent_dtype == "bf16" else torch.float32
    lat_dir = Path(save_latents_dir) if save_latents_dir else None

    X_teacher, extra_t = adapter.embed_and_leading_dense(model, ids_cal, target_layers[0], device, log=log)
    X_student = X_teacher.clone()
    extra_s = dict(extra_t) if isinstance(extra_t, dict) else extra_t

    lm = adapter.language_model(model)
    layer_metrics = {}
    entropy_bin_chunks = bytearray()
    entropy_layers_meta: dict[str, dict] = {}
    keep_teacher_post = (trismoe_shared_backbone_rank > 0) or kbvq_bias or (super_experts_k > 0) or fit_bias_correction
    se_tensors_all: dict[str, np.ndarray] = {}
    bias_tensors_all: dict[str, np.ndarray] = {}
    loop_start, loop_end, loop_passes = adapter.loop_bounds(model) if hasattr(adapter, "loop_bounds") else (0, 0, 1)
    loop_extra_passes: dict[int, list] = {}
    loop_packed_paths: dict[int, Path] = {}

    def _replay_loop_if_end(cur_l: int, x_t: torch.Tensor, ex_t, x_s: torch.Tensor, ex_s):
        if not (loop_passes > 1 and cur_l == loop_end - 1 and hasattr(adapter, "replay_loop_passes_after_core")):
            return x_t, ex_t, x_s, ex_s

        # Wait for rank 0 to finish writing packed_L*.safetensors before non-zero EP ranks read them
        if world > 1:
            dist.barrier()

        def _eval_teacher_loop(lid, st):
            keep_k = rco_keep[lid] if rco_keep is not None else None
            g_t, d_t = adapter.load_layer_experts_dense(
                model_dir, hf_fp8_dir or None, lid, e0, e1, device, keep_indices=keep_k,
            )
            yt = eval_dense_experts_ep(
                g_t, d_t, e0, e1, st.x_moe, st.topk_idx, st.topk_w, adapter.swiglu_limit, device,
            )
            del g_t, d_t
            return yt

        def _eval_student_loop(lid, st):
            p_path = loop_packed_paths.get(lid)
            if p_path is None:
                cand = out_p / f"packed_L{lid:02d}.safetensors"
                if cand.is_file():
                    p_path = cand
            if p_path is None:
                # Layer was kept dense or excluded from target_layers: evaluate exact dense weights
                return _eval_teacher_loop(lid, st)
            with safe_open(str(p_path), framework="np") as f_chk:
                md_chk = f_chk.metadata() or {}
                st_chk = json.loads(md_chk["stacks"]) if "stacks" in md_chk else {}
                gu_k = f"{adapter.prefix_base}.layers.{lid}.mlp.experts.gate_up"
                dn_k = f"{adapter.prefix_base}.layers.{lid}.mlp.experts.down"
                if gu_k in st_chk and str(st_chk[gu_k].get("format", "")).startswith("nestquant_e8"):
                    import nestquant_flute_export as nqe

                    def _dec_e8(k_base: str) -> torch.Tensor:
                        info_k = st_chk[k_base]
                        codes = np.asarray(f_chk.get_tensor(f"{k_base}.e8.codes"))[e0:e1]
                        scales = np.asarray(f_chk.get_tensor(f"{k_base}.e8.scales"))[e0:e1]
                        pkg = {
                            "codes": codes,
                            "scales": scales,
                            "q": int(info_k["q"]),
                            "group_size": int(info_k["group_size"]),
                            "d_out": int(info_k["d_out"]),
                            "d_in": int(info_k["d_in"]),
                        }
                        return torch.from_numpy(nqe.decode_nestquant_e8(pkg)).to(device=device, dtype=st.x_moe.dtype)

                    gu_dec = _dec_e8(gu_k)
                    dn_dec = _dec_e8(dn_k)
                    ys_e8 = eval_dense_experts_ep(
                        gu_dec, dn_dec, e0, e1, st.x_moe, st.topk_idx, st.topk_w, adapter.swiglu_limit, device,
                    )
                    del gu_dec, dn_dec
                    return ys_e8
            m_l = load_layer_from_artifact(
                p_path, lid, e0, e1, device,
                prefix_base=adapter.prefix_base, swiglu_limit=adapter.swiglu_limit,
                tequila_lambda=tequila_lambda,
            )
            ys = eval_student_packed_ep(m_l, st.x_moe, st.topk_idx, st.topk_w, device)
            del m_l
            return ys

        x_t, ex_t = adapter.replay_loop_passes_after_core(model, x_t, ex_t, _eval_teacher_loop, device)
        x_s, ex_s = adapter.replay_loop_passes_after_core(model, x_s, ex_s, _eval_student_loop, device)
        loop_extra_passes.clear()
        return x_t, ex_t, x_s, ex_s
    for L_idx in target_layers:
        layer_mode = layer_modes[L_idx]
        if layer_mode in ("skip", "q4_k", "dense") and L_idx > max_active_layer:
            layer_metrics[f"L{L_idx:02d}"] = {"format": layer_mode, "skipped_trailing": True}
            log(f"[Stage1 L{L_idx:02d}] format={layer_mode} (trailing unquantized layer, skipped)")
            continue
        if loop_passes > 1 and L_idx == loop_start and hasattr(adapter, "collect_loop_extra_passes"):
            loop_extra_passes = adapter.collect_loop_extra_passes(
                model, X_teacher, extra_t, model_dir, hf_fp8_dir or None, e0, e1, device,
                keep_by_layer=rco_keep, log=log,
            )

        layer = lm.layers[L_idx].to(device)
        t_state, extra_t = adapter.run_pre_mlp(model, L_idx, X_teacher, extra_t, device)
        s_state, extra_s = adapter.run_pre_mlp(model, L_idx, X_student, extra_s, device)
        layer.to("cpu")

        cov = expert_coverage_stats(s_state.topk_idx, n_experts)
        if cov["zero_experts"] > 0:
            log(f"[Stage1 L{L_idx:02d}] WARNING: {cov['zero_experts']}/{n_experts} experts received 0 calibration tokens!")

        keep_l = rco_keep[L_idx] if rco_keep is not None else None
        gu_loc, dn_loc = adapter.load_layer_experts_dense(
            model_dir, hf_fp8_dir or None, L_idx, e0, e1, device, keep_indices=keep_l,
        )
        y_t = eval_dense_experts_ep(
            gu_loc, dn_loc, e0, e1, t_state.x_moe, t_state.topk_idx, t_state.topk_w,
            adapter.swiglu_limit, device,
        )

        if layer_mode in ("dense", "skip", "q4_k"):
            if layer_mode == "q4_k":
                gu_s_eval = q4k_roundtrip_tensor(gu_loc)
                dn_s_eval = q4k_roundtrip_tensor(dn_loc)
            else:
                gu_s_eval, dn_s_eval = gu_loc, dn_loc
            y_s_pass = eval_dense_experts_ep(
                gu_s_eval, dn_s_eval, e0, e1, s_state.x_moe, s_state.topk_idx, s_state.topk_w,
                adapter.swiglu_limit, device,
            )
            X_teacher = adapter.compose_layer_output(t_state, y_t)
            X_student = adapter.compose_layer_output(s_state, y_s_pass)
            layer_metrics[f"L{L_idx:02d}"] = {"format": layer_mode, "coverage": cov}
            log(f"[Stage1 L{L_idx:02d}] format={layer_mode} (skipped LB/TQ1_58 quantization, advanced student stream)")
            del gu_loc, dn_loc, gu_s_eval, dn_s_eval, y_t, y_s_pass
            X_teacher, extra_t, X_student, extra_s = _replay_loop_if_end(L_idx, X_teacher, extra_t, X_student, extra_s)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            continue

        y_opt, w_tok = adapter.compute_error_comp_target(t_state, y_t, s_state)
        # Pool extra loop-pass teacher states into calibration for looped layers (e.g. Inkling L06..L17)
        if L_idx in loop_extra_passes and loop_extra_passes[L_idx]:
            ex = loop_extra_passes[L_idx]
            x_cal = torch.cat([s_state.x_moe] + [p_st.x_moe for p_st, _ in ex], dim=0)
            idx_cal = torch.cat([s_state.topk_idx] + [p_st.topk_idx for p_st, _ in ex], dim=0)
            w_cal = torch.cat([s_state.topk_w] + [p_st.topk_w for p_st, _ in ex], dim=0)
            y_opt_cal = torch.cat([y_opt] + [p_yt for _, p_yt in ex], dim=0)
            w_tok_cal = torch.cat([w_tok] + [torch.ones(p_yt.shape[:2], dtype=torch.float32) for _, p_yt in ex], dim=0)
            cov = expert_coverage_stats(idx_cal, n_experts)
        else:
            x_cal, idx_cal, w_cal, y_opt_cal, w_tok_cal = (
                s_state.x_moe, s_state.topk_idx, s_state.topk_w, y_opt, w_tok,
            )
        layer_key = f"{adapter.prefix_base}.layers.{L_idx}.mlp.experts"
        packed_path = out_p / f"packed_L{L_idx:02d}.safetensors"
        lat_path = (lat_dir / f"latents_L{L_idx:02d}.safetensors") if lat_dir is not None else None

        if layer_mode == "e8":
            import nestquant_flute_export as nqe

            t_e8 = time.perf_counter()
            gu_e8 = nqe.pack_nestquant_e8(gu_loc.detach().float().cpu().numpy(), q=int(e8_q), group_size=int(e8_group_size))
            dn_e8 = nqe.pack_nestquant_e8(dn_loc.detach().float().cpu().numpy(), q=int(e8_q), group_size=int(e8_group_size))
            gu_dec = torch.from_numpy(nqe.decode_nestquant_e8(gu_e8)).to(device=device, dtype=gu_loc.dtype)
            dn_dec = torch.from_numpy(nqe.decode_nestquant_e8(dn_e8)).to(device=device, dtype=dn_loc.dtype)
            y_s_e8 = eval_dense_experts_ep(
                gu_dec, dn_dec, e0, e1, s_state.x_moe, s_state.topk_idx, s_state.topk_w,
                adapter.swiglu_limit, device,
            )
            rel_mse_e8 = float((y_s_e8.float() - y_opt.float()).pow(2).sum() / y_opt.float().pow(2).sum().clamp_min(1e-8))
            cos_e8 = float(F.cosine_similarity(y_s_e8.float().reshape(-1), y_opt.float().reshape(-1), dim=0))

            local_e8 = {
                "gate_up": {"e8.codes": gu_e8["codes"], "e8.scales": gu_e8["scales"]},
                "down": {"e8.codes": dn_e8["codes"], "e8.scales": dn_e8["scales"]},
            }
            gathered_e8 = gather_packed_across_ep(
                local_e8, rank, world, device=device, staging_dir=staging_p, layer_tag=f"L{L_idx:02d}_e8",
            )
            if rank == 0 and gathered_e8 is not None:
                e8_tensors: dict[str, np.ndarray] = {}
                e8_stacks: dict[str, dict] = {}
                for sname, e8_d in (("gate_up", gu_e8), ("down", dn_e8)):
                    base = f"{layer_key}.{sname}"
                    codes_cat = np.concatenate([g[sname]["e8.codes"] for g in gathered_e8], axis=0)
                    scales_cat = np.concatenate([g[sname]["e8.scales"] for g in gathered_e8], axis=0)
                    e8_tensors[f"{base}.e8.codes"] = np.ascontiguousarray(codes_cat)
                    e8_tensors[f"{base}.e8.scales"] = np.ascontiguousarray(scales_cat, dtype=np.float16)
                    e8_stacks[base] = {
                        "format": f"nestquant_e8_q{int(e8_q)}",
                        "q": int(e8_q),
                        "group_size": int(e8_d["group_size"]),
                        "d_out": int(e8_d["d_out"]),
                        "d_in": int(e8_d["d_in"]),
                        "experts": int(codes_cat.shape[0]),
                        "paths": ["e8"],
                    }
                md_e8 = {"format": "lb-inkling-experts-v1", "stacks": json.dumps(e8_stacks)}
                packed_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_e8 = str(packed_path) + ".part"
                np_save_file(e8_tensors, tmp_e8, metadata=md_e8)
                os.replace(tmp_e8, packed_path)
                packed_path.with_suffix(".done").write_text("ok\n")
            if loop_passes > 1 and loop_start <= L_idx < loop_end:
                loop_packed_paths[L_idx] = packed_path
            e8_s = time.perf_counter() - t_e8
            layer_metrics[f"L{L_idx:02d}"] = {
                "format": f"nestquant_e8_q{int(e8_q)}",
                "e8_q": int(e8_q),
                "e8_group_size": int(gu_e8["group_size"]),
                "cos0": cos_e8,
                "cos1": cos_e8,
                "rel_mse0": rel_mse_e8,
                "rel_mse1": rel_mse_e8,
                "init_s": round(e8_s, 2),
                "coverage": cov,
            }
            log(f"[Stage1 L{L_idx:02d}] format=nestquant_e8_q{int(e8_q)} gs={gu_e8['group_size']} "
                f"cos={cos_e8:.4f} relMSE={rel_mse_e8:.4f} ({e8_s:.1f}s)")
            X_teacher = adapter.compose_layer_output(t_state, y_t)
            X_student = adapter.compose_layer_output(s_state, y_s_e8)
            del gu_loc, dn_loc, gu_dec, dn_dec, y_t, y_s_e8, y_opt
            X_teacher, extra_t, X_student, extra_s = _replay_loop_if_end(L_idx, X_teacher, extra_t, X_student, extra_s)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            continue

        split_idx = (
            _compute_ep_outlier_split_indices(dn_loc, outlier_split_ratio, world=world)
            if outlier_split_ratio > 0.0
            else torch.empty((0,), dtype=torch.int64, device=dn_loc.device)
        )

        if layer_mode == "tq158":
            t_init = time.perf_counter()
            se_ids: list[int] = []
            se_info: dict = {}
            if se_topk > 0:
                se_ids, se_info = detect_layer_super_experts_ep(
                    gu_loc, dn_loc, x_cal, idx_cal, e0, e1,
                    se_topk=se_topk, swiglu_limit=adapter.swiglu_limit, world=world, rank=rank,
                )
            gu_for_tq, dn_for_tq = (
                apply_outlier_channel_split(gu_loc, dn_loc, split_idx)
                if split_idx.numel() > 0
                else (gu_loc, dn_loc)
            )
            trismoe_ns_metrics = None
            if trismoe_nullspace:
                gu_for_tq, dn_for_tq, trismoe_ns_metrics = apply_trismoe_nullspace_projection(
                    gu_for_tq, dn_for_tq, x_cal, idx_cal, e0, e1,
                    act_rank=trismoe_act_rank, energy_keep=trismoe_energy_keep,
                    swiglu_limit=adapter.swiglu_limit,
                )
            mod = EPShardedTQ158Experts.from_dense(
                gu_for_tq, dn_for_tq, e0, e1,
                se_ids=se_ids if se_ids else None,
                spqr_ratio=spqr_ratio,
                als_iters=als_iters,
                tequila_lambda=tequila_lambda,
                bias_mode=True,
                live_latents=True,
                kbvq_bias=kbvq_bias,
                train_scales=True,
                train_sparse=(spqr_ratio > 0.0),
                swiglu_limit=adapter.swiglu_limit,
                latent_dtype=lat_dt,
                se_quant=se_quant,
                bitcos_pack=bitcos_pack,
            ).to(device)
            teacher_pair = (gu_loc, dn_loc) if per_expert_weight > 0.0 else None
            if teacher_pair is None and not keep_teacher_post:
                del gu_loc, dn_loc
                gu_loc = dn_loc = None
            init_s = time.perf_counter() - t_init

            m = train_one_layer_ep(
                mod, x_cal, idx_cal, w_cal, y_opt_cal, w_tok_cal,
                opt_name=optimizer, steps=steps, batch_tokens=batch_tokens,
                lr=lr, scale_lr=scale_lr, block=block,
                teacher_gu_dn=teacher_pair, per_expert_weight=per_expert_weight,
                device=device, seed=seed + L_idx * 101,
            )
            m["format"] = "tq158"
            m["tequila_lambda"] = float(tequila_lambda)
            m["als_iters"] = int(als_iters)
            m["spqr_ratio"] = float(spqr_ratio)
            m["se_quant"] = str(se_quant)
            m["bitcos_pack"] = bool(bitcos_pack)
            if split_idx.numel() > 0:
                m["outlier_split_channels"] = int(split_idx.numel())
            m["init_s"] = round(init_s, 2)
            m["coverage"] = cov
            if se_info:
                m["super_experts"] = se_info
            if trismoe_ns_metrics is not None:
                m["trismoe_nullspace"] = trismoe_ns_metrics

            if kbvq_bias:
                assert gu_loc is not None and dn_loc is not None
                gu_kb_ref, dn_kb_ref = (
                    apply_outlier_channel_split(gu_loc, dn_loc, split_idx)
                    if split_idx.numel() > 0
                    else (gu_loc, dn_loc)
                )
                _, b_gu_loc, b_dn_loc, kbvq_metrics = fit_stage1_kbvq_biases(
                    mod, gu_kb_ref, dn_kb_ref,
                    x_cal, idx_cal, w_cal, e0, e1,
                    layer_key=layer_key, swiglu_limit=adapter.swiglu_limit, world=world, rank=rank,
                )
                mod.set_kbvq_bias(b_gu_loc, b_dn_loc)
                m["kbvq_bias"] = kbvq_metrics

            gather_and_save_layer(
                L_idx, mod, packed_path, rank, world, prefix_base=adapter.prefix_base,
                latents_out_path=lat_path, staging_dir=staging_p,
            )
            if loop_passes > 1 and loop_start <= L_idx < loop_end:
                loop_packed_paths[L_idx] = packed_path
            if teacher_pair is not None or keep_teacher_post:
                del teacher_pair, gu_loc, dn_loc

            layer_metrics[f"L{L_idx:02d}"] = m
            extra_log = f" se={se_ids}" if se_ids else ""
            if spqr_ratio > 0.0:
                extra_log += f" spqr={spqr_ratio:g}"
            if trismoe_ns_metrics is not None:
                extra_log += f" ns_red={trismoe_ns_metrics['gate_up']['rel_err_reduction']*100:.1f}%"
            if "kbvq_bias" in m:
                kb = m["kbvq_bias"]
                extra_log += f" kbvq_drift={kb['down_mean_drift_before']:.3e}->{kb['down_mean_drift_after']:.3e}"
            log(f"[Stage1 L{L_idx:02d}] format=tq158 lam={tequila_lambda:g} init={init_s:.1f}s "
                f"cos {m['cos0']:.4f}->{m['cos1']:.4f} relMSE {m['rel_mse0']:.4f}->{m['rel_mse1']:.4f} "
                f"({m['ms_step']:.1f} ms/st, min_exp_tok={cov['min']}){extra_log}")

            y_s_packed = eval_student_packed_ep(
                mod, s_state.x_moe, s_state.topk_idx, s_state.topk_w, device,
            )
            X_teacher = adapter.compose_layer_output(t_state, y_t)
            X_student = adapter.compose_layer_output(s_state, y_s_packed)
            del mod, y_t, y_s_packed, y_opt
            X_teacher, extra_t, X_student, extra_s = _replay_loop_if_end(L_idx, X_teacher, extra_t, X_student, extra_s)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            continue

        gu_src_lb, dn_src_lb = (
            apply_outlier_channel_split(gu_loc, dn_loc, split_idx)
            if split_idx.numel() > 0
            else (gu_loc, dn_loc)
        )
        if L_idx in exp_bpw_sched:
            layer_exp_bpws = exp_bpw_sched[L_idx]
            active_bpws = [b for b in layer_exp_bpws if b > 0.0]
            max_bpw = max(active_bpws) if active_bpws else bpw
            layer_bpw = sum(layer_exp_bpws) / max(1, len(layer_exp_bpws))
            if split_idx.numel() > 0:
                r_gu = lb.rank_for_bpw(max_bpw, int(gu_src_lb.shape[1]), int(gu_src_lb.shape[2]), residual=residual, align=8)
                r_dn = lb.rank_for_bpw(max_bpw, int(dn_src_lb.shape[1]), int(dn_src_lb.shape[2]), residual=residual, align=8)
            else:
                r_gu, r_dn = adapter.ranks_for_bpw(model, max_bpw, residual=residual)
        else:
            layer_exp_bpws = None
            layer_bpw = bpw_sched.get(L_idx, bpw)
            if split_idx.numel() > 0:
                r_gu = lb.rank_for_bpw(layer_bpw, int(gu_src_lb.shape[1]), int(gu_src_lb.shape[2]), residual=residual, align=8)
                r_dn = lb.rank_for_bpw(layer_bpw, int(dn_src_lb.shape[1]), int(dn_src_lb.shape[2]), residual=residual, align=8)
            else:
                r_gu, r_dn = adapter.ranks_for_bpw(model, layer_bpw, residual=residual)

        t_init = time.perf_counter()
        gu_rms = dn_rms = gu_chol = dn_chol = None
        if init_whiten in ("diag", "cholesky"):
            st_gu, st_dn = gi.compute_expert_act_stats(
                x_cal, idx_cal, e0, e1,
                mode=init_whiten, gu_local=gu_src_lb, swiglu_limit=adapter.swiglu_limit,
                damp=whiten_damp, device=device,
            )
            if init_whiten == "diag":
                gu_rms, dn_rms = st_gu, st_dn
            else:
                gu_chol, dn_chol = st_gu, st_dn
        elif init_whiten != "none":
            raise ValueError(f"init_whiten must be 'none', 'diag', or 'cholesky', got {init_whiten!r}")

        gu_for_init = qh.hadamard_rotate_weight_in(gu_src_lb, block_size=hadamard_block) if hadamard_block > 0 else gu_src_lb
        dn_for_init = qh.hadamard_rotate_weight_in(dn_src_lb, block_size=hadamard_block) if hadamard_block > 0 else dn_src_lb

        trismoe_ns_metrics = None
        if trismoe_nullspace:
            gu_for_init, dn_for_init, trismoe_ns_metrics = apply_trismoe_nullspace_projection(
                gu_for_init, dn_for_init, x_cal, idx_cal, e0, e1,
                act_rank=trismoe_act_rank, energy_keep=trismoe_energy_keep,
                swiglu_limit=adapter.swiglu_limit,
            )

        gu_cons = dn_cons = gu_gids = dn_gids = None
        if shared_rank > 0:
            if shared_groups > 1 and world > 1:
                gu_cons, gu_gids = gi.compute_submoe_consensus_ep(
                    gu_for_init, shared_groups, seed=seed + L_idx * 17,
                )
                dn_cons, dn_gids = gi.compute_submoe_consensus_ep(
                    dn_for_init, shared_groups, seed=seed + L_idx * 17 + 1,
                )
            elif shared_groups <= 1 and world > 1:
                gu_cons = gu_for_init.float().mean(dim=0)
                dn_cons = dn_for_init.float().mean(dim=0)
                dist.all_reduce(gu_cons, op=dist.ReduceOp.SUM)
                dist.all_reduce(dn_cons, op=dist.ReduceOp.SUM)
                gu_cons.div_(float(world))
                dn_cons.div_(float(world))

        gu_init = gi.factorize_stack_shared_basis_gpu(
            gu_for_init, r_gu, shared_rank, residual=residual, device=device, svd_mode=svd_mode,
            latent_dtype=lat_dt, refine_hg=refine_hg,
            act_rms=gu_rms, act_alpha=whiten_alpha, whiten_chol=gu_chol,
            shared_consensus=gu_cons, n_groups=shared_groups, shared_group_ids=gu_gids,
            cluster_seed=seed + L_idx * 17,
        )
        dn_init = gi.factorize_stack_shared_basis_gpu(
            dn_for_init, r_dn, shared_rank, residual=residual, device=device, svd_mode=svd_mode,
            latent_dtype=lat_dt, refine_hg=refine_hg,
            act_rms=dn_rms, act_alpha=whiten_alpha, whiten_chol=dn_chol,
            shared_consensus=dn_cons, n_groups=shared_groups, shared_group_ids=dn_gids,
            cluster_seed=seed + L_idx * 17 + 1,
        )
        # Apply per-expert rank masking when --expert-bpw-schedule assigns lower BPW / 0.0 to cold experts
        if layer_exp_bpws is not None:
            for le_i, glob_e in enumerate(range(e0, e1)):
                eb = layer_exp_bpws[glob_e]
                if eb <= 0.0:
                    for sd_t in (gu_init, dn_init):
                        for k_t, v_t in sd_t.items():
                            if k_t.startswith(("pri_", "res_")):
                                v_t[le_i].zero_()
                else:
                    r_gu_e, r_dn_e = adapter.ranks_for_bpw(model, eb, residual=residual)
                    for sd_t, r_e, r_m in ((gu_init, r_gu_e, r_gu), (dn_init, r_dn_e, r_dn)):
                        if r_e < r_m:
                            for pfx in ("pri", "res"):
                                if f"{pfx}_l" in sd_t:
                                    sd_t[f"{pfx}_l"][le_i, r_e:].zero_()
                                    sd_t[f"{pfx}_u"][le_i, :, r_e:].zero_()
                                    sd_t[f"{pfx}_v"][le_i, :, r_e:].zero_()
        need_teacher_after = (per_expert_weight > 0.0) or keep_teacher_post
        teacher_pair = (gu_loc, dn_loc) if per_expert_weight > 0.0 else None
        if not need_teacher_after:
            del gu_loc, dn_loc
            gu_loc = dn_loc = None
        init_s = time.perf_counter() - t_init

        mod = LocalEPExperts(
            gu_init, dn_init, e0, e1, swiglu_limit=adapter.swiglu_limit,
            latent_dtype=lat_dt, hadamard_block=hadamard_block,
        ).to(device)
        m = train_one_layer_ep(
            mod, x_cal, idx_cal, w_cal, y_opt_cal, w_tok_cal,
            opt_name=optimizer, steps=steps, batch_tokens=batch_tokens,
            lr=lr, scale_lr=scale_lr, block=block,
            teacher_gu_dn=teacher_pair, per_expert_weight=per_expert_weight,
            gsq_anneal=gsq_anneal, gsq_k_start=gsq_k_start, gsq_k_end=gsq_k_end,
            gsq_noise_start=gsq_noise_start, gsq_noise_cutoff=gsq_noise_cutoff,
            trust_radius=trust_radius,
            device=device, seed=seed + L_idx * 101,
        )
        m["format"] = "littlebit"
        m["bpw"] = layer_bpw
        m["ranks"] = [r_gu, r_dn]
        if split_idx.numel() > 0:
            m["outlier_split_channels"] = int(split_idx.numel())
        m["init_s"] = round(init_s, 2)
        m["coverage"] = cov
        if trismoe_ns_metrics is not None:
            m["trismoe_nullspace"] = trismoe_ns_metrics

        se_ids_l = None
        bias_loc_l = None
        if super_experts_k > 0 or fit_bias_correction:
            se_ids_l, se_w_l, bias_all_l, bias_loc_l = extract_layer_se_and_bias_ep(
                mod, gu_src_lb, dn_src_lb, e0, e1, n_experts,
                s_state.x_moe, s_state.topk_idx, adapter.swiglu_limit,
                super_experts_k, fit_bias_correction, device, rank, world,
            )
            layer_dn_key = f"{adapter.prefix_base}.layers.{L_idx}.mlp.experts.down"
            if rank == 0:
                if se_ids_l is not None and se_w_l is not None:
                    se_tensors_all[f"{layer_dn_key}.se_ids"] = se_ids_l
                    se_tensors_all[f"{layer_dn_key}.se_weights"] = se_w_l
                    m["super_experts"] = se_ids_l.tolist()
                if bias_all_l is not None:
                    bias_tensors_all[f"{layer_dn_key}.lb.bias"] = bias_all_l.astype(np.float16)

        gather_and_save_layer(
            L_idx, mod, packed_path, rank, world, prefix_base=adapter.prefix_base,
            latents_out_path=lat_path, staging_dir=staging_p,
        )
        if loop_passes > 1 and loop_start <= L_idx < loop_end:
            loop_packed_paths[L_idx] = packed_path

        b_gu_local = b_dn_local = None
        if trismoe_shared_backbone_rank > 0 or kbvq_bias or entropy_codec != "none":
            hook_res = apply_trismoe_stage1_hooks(
                mod, gu_loc, dn_loc, x_cal, idx_cal, w_cal, e0, e1,
                layer_key=layer_key, packed_path=packed_path, swiglu_limit=adapter.swiglu_limit,
                trismoe_shared_backbone_rank=trismoe_shared_backbone_rank,
                kbvq_bias=kbvq_bias, entropy_codec=entropy_codec,
                nwc_latent_dim=nwc_latent_dim, nwc_latent_bits=nwc_latent_bits, nwc_steps=nwc_steps,
                world=world, rank=rank, seed=seed + L_idx * 131,
            )
            m.update(hook_res["metrics"])
            b_gu_local = hook_res["b_gu_local"]
            b_dn_local = hook_res["b_dn_local"]
            if rank == 0 and hook_res["entropy_summary"] is not None:
                base_off = len(entropy_bin_chunks)
                lsum = hook_res["entropy_summary"]
                if lsum["codec"] == "nwc":
                    for ent in lsum["entries"]:
                        ent["decoder_offset"] = int(ent["decoder_offset"]) + base_off
                        for e_ent in ent["experts"]:
                            e_ent["offset"] = int(e_ent["offset"]) + base_off
                else:
                    for ent in lsum["entries"]:
                        ent["offset"] = int(ent["offset"]) + base_off
                entropy_bin_chunks.extend(hook_res["entropy_payload"])
                entropy_layers_meta[f"L{L_idx:02d}"] = lsum

        layer_metrics[f"L{L_idx:02d}"] = m
        extra_log = ""
        if se_ids_l is not None:
            extra_log += f" se={se_ids_l.tolist()}"
        if trismoe_ns_metrics is not None:
            extra_log += f" ns_red={trismoe_ns_metrics['gate_up']['rel_err_reduction']*100:.1f}%"
        if "kbvq_bias" in m:
            kb = m["kbvq_bias"]
            extra_log += f" kbvq_drift={kb['down_mean_drift_before']:.3e}->{kb['down_mean_drift_after']:.3e}"
        if "entropy_codec" in m:
            ec = m["entropy_codec"]
            extra_log += f" {ec['codec']}_bpw={ec['bpw_total']:.3f}"
        log(f"[Stage1 L{L_idx:02d}] bpw={layer_bpw:g} ranks=({r_gu},{r_dn}) init={init_s:.1f}s cos {m['cos0']:.4f}->{m['cos1']:.4f} "
            f"relMSE {m['rel_mse0']:.4f}->{m['rel_mse1']:.4f} ({m['ms_step']:.1f} ms/st, min_exp_tok={cov['min']}){extra_log}")

        # Advance both streams: X_student MUST advance through ACTUAL packed 1-bit + F16 + SE/bias overlays!
        if se_ids_l is not None or bias_loc_l is not None:
            y_s_packed = eval_student_packed_with_overlays_ep(
                mod, dn_src_lb if need_teacher_after else None, se_ids_l, bias_loc_l,
                s_state.x_moe, s_state.topk_idx, s_state.topk_w, device, se_quant=se_quant,
            )
        else:
            y_s_packed = eval_student_packed_ep(
                mod, s_state.x_moe, s_state.topk_idx, s_state.topk_w, device,
                bias_gu=b_gu_local, bias_dn=b_dn_local,
            )
        if need_teacher_after:
            del gu_loc, dn_loc
        if teacher_pair is not None:
            del teacher_pair
        X_teacher = adapter.compose_layer_output(t_state, y_t)
        X_student = adapter.compose_layer_output(s_state, y_s_packed)
        del mod, gu_init, dn_init, y_t, y_s_packed, y_opt
        X_teacher, extra_t, X_student, extra_s = _replay_loop_if_end(L_idx, X_teacher, extra_t, X_student, extra_s)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    artifact_path = out_p / "stage1_artifact.safetensors"
    entropy_bin_path: Path | None = None
    entropy_json_path: Path | None = None
    entropy_overall: dict | None = None
    se_path = out_p / "super_experts.safetensors"
    bias_path = out_p / "bias_correction.safetensors"
    if rank == 0:
        meta = dict(
            adapter=adapter.name, quant_format=quant_format, tq158_layers=tq158_layers,
            only_scheduled_layers=bool(only_scheduled_layers),
            skip_layers=sorted(skip_layer_set),
            q4k_layers=sorted(q4k_layer_set),
            e8_layers=sorted(e8_layer_set),
            e8_q=int(e8_q),
            e8_group_size=int(e8_group_size),
            bitcos_pack=bool(bitcos_pack),
            outlier_split_ratio=float(outlier_split_ratio),
            se_quant=str(se_quant),
            tequila_lambda=float(tequila_lambda), als_iters=int(als_iters),
            se_topk=int(se_topk), spqr_ratio=float(spqr_ratio),
            bpw=bpw, residual=residual, optimizer=optimizer, steps=steps, cal_seqs=cal_seqs,
            gsq_anneal=gsq_anneal, rco_mask=bool(rco_keep), bpw_schedule=bool(bpw_sched),
            shared_rank=shared_rank, shared_groups=shared_groups,
            trismoe_nullspace=bool(trismoe_nullspace),
            trismoe_act_rank=int(trismoe_act_rank),
            trismoe_energy_keep=float(trismoe_energy_keep),
            trismoe_shared_backbone_rank=int(trismoe_shared_backbone_rank),
            kbvq_bias=bool(kbvq_bias),
            entropy_codec=str(entropy_codec),
            super_experts_k=int(super_experts_k),
            fit_bias_correction=bool(fit_bias_correction),
        )
        if active_quant_layers:
            merge_packed_layers(out_p, artifact_path, meta)
        else:
            tmp_empty = str(artifact_path) + ".part"
            np_save_file(
                {"_empty": np.zeros((1,), dtype=np.uint8)},
                tmp_empty,
                metadata={"format": "lb-inkling-experts-v1", "stacks": json.dumps({}), "meta": json.dumps(meta)},
            )
            os.replace(tmp_empty, artifact_path)
        (out_p / "stage1_metrics.json").write_text(json.dumps(layer_metrics, indent=2))
        if se_tensors_all:
            tmp_se = str(se_path) + ".part"
            np_save_file(se_tensors_all, tmp_se, metadata={"format": "lb-super-experts-v1"})
            os.replace(tmp_se, se_path)
            log(f"[Stage1] Saved Super-Expert bypass overlays ({len(se_tensors_all)//2} layers) -> {se_path}")
        if bias_tensors_all:
            tmp_b = str(bias_path) + ".part"
            np_save_file(bias_tensors_all, tmp_b, metadata={"format": "lb-bias-correction-v1"})
            os.replace(tmp_b, bias_path)
            log(f"[Stage1] Saved KBVQ channel bias overlays ({len(bias_tensors_all)} layers) -> {bias_path}")
        if entropy_codec != "none" and entropy_layers_meta:
            entropy_bin_path = artifact_path.with_suffix(".entropy.bin")
            entropy_json_path = artifact_path.with_suffix(".entropy.json")
            tot_w = sum(int(v["total_weights"]) for v in entropy_layers_meta.values())
            tot_pb = sum(int(v["payload_bytes"]) for v in entropy_layers_meta.values())
            avg_bpw_total = (
                sum(float(v["bpw_total"]) * int(v["total_weights"]) for v in entropy_layers_meta.values()) / max(1, tot_w)
            )
            avg_bpw_payload = (8.0 * tot_pb / max(1, tot_w))
            entropy_overall = {
                "codec": entropy_codec,
                "bin_file": entropy_bin_path.name,
                "total_weights": tot_w,
                "payload_bytes": tot_pb,
                "bin_bytes": len(entropy_bin_chunks),
                "bpw_payload": avg_bpw_payload,
                "bpw_total": avg_bpw_total,
                "layers": entropy_layers_meta,
            }
            tmp_eb = str(entropy_bin_path) + ".part"
            Path(tmp_eb).write_bytes(bytes(entropy_bin_chunks))
            os.replace(tmp_eb, entropy_bin_path)
            tmp_ej = str(entropy_json_path) + ".part"
            Path(tmp_ej).write_text(json.dumps(entropy_overall, indent=2))
            os.replace(tmp_ej, entropy_json_path)
            log(f"[Stage1] Wrote {entropy_codec} entropy artifact: {entropy_bin_path.name} "
                f"({len(entropy_bin_chunks)} B, bpw_payload={avg_bpw_payload:.3f}, bpw_total={avg_bpw_total:.3f})")
    if world > 1:
        dist.barrier()
    ret = {
        "artifact": str(artifact_path),
        "super_experts": str(se_path) if se_tensors_all else "",
        "bias_correction": str(bias_path) if bias_tensors_all else "",
        "metrics": layer_metrics,
    }
    if entropy_bin_path is not None and entropy_json_path is not None:
        ret["entropy_bin"] = str(entropy_bin_path)
        ret["entropy_json"] = str(entropy_json_path)
        ret["entropy_summary"] = entropy_overall
    return ret


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter", required=True, choices=["glm53", "qwen4", "inkling2_loop", "synthetic"])
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--hf-fp8-dir", default="")
    ap.add_argument("--corpus", required=True, help="Tokenized train.pt [N_seq, seq]")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--save-latents-dir", default="", help="Optional dir to save continuous Stage-1 BF16 latents for Stage 2 Tier 2B")
    ap.add_argument("--quant-format", choices=list(QUANT_FORMAT_CHOICES), default="littlebit",
                    help="Stage-1 expert quantization format: littlebit, tq158, or hybrid")
    ap.add_argument("--tq158-layers", default="",
                    help="Layer spec for TQ1_58 quantization (e.g. '5-39' or '0-39')")
    ap.add_argument("--only-scheduled-layers", action="store_true",
                    help="Only quantize layers explicitly named in --bpw-schedule/--expert-bpw-schedule/--tq158-layers/--e8-layers")
    ap.add_argument("--skip-layers", default="",
                    help="Layer spec to skip from Stage-1 quantization (e.g. '26,36-39')")
    ap.add_argument("--q4k-layers", default="",
                    help="Layer spec kept in Q4_K (skipped from Stage-1 LB/TQ1_58 quantization and recorded in artifact metadata)")
    ap.add_argument("--e8-layers", default="",
                    help="Layer spec quantized with NestQuant E8 lattice (e.g. '0-2')")
    ap.add_argument("--e8-q", type=int, default=4, choices=[2, 3, 4],
                    help="NestQuant E8 Voronoi lattice quantization level q (2, 3, or 4)")
    ap.add_argument("--e8-group-size", type=int, default=128,
                    help="NestQuant E8 scale group size (multiple of 8)")
    ap.add_argument("--bitcos-pack", action="store_true",
                    help="Attach BITCOS bitmap+sign packed tensors and metadata on TQ1_58 layers")
    ap.add_argument("--outlier-split-ratio", type=float, default=0.0,
                    help="Bit-by-Bit outlier intermediate channel splitting ratio (e.g. 0.01; 0.0 = off)")
    ap.add_argument("--se-quant", choices=list(SE_QUANT_CHOICES), default="fp16",
                    help="Super-Expert precision during Stage-1 QAT/propagation: fp16 or q4_k")
    ap.add_argument("--ep-staging-dir", default="",
                    help="Optional local-NVMe staging dir for EP layer gathers (avoids large NCCL/Gloo gather payloads)")
    ap.add_argument("--tequila-lambda", type=float, default=1e-3,
                    help="Tequila deadzone reactivation coefficient lambda (bias_mode=True)")
    ap.add_argument("--als-iters", type=int, default=2,
                    help="AbsMean + ALS per-row scale refinement iterations for TQ1_58 init")
    ap.add_argument("--se-topk", type=int, default=0,
                    help="Top-K Super Experts per TQ1_58 layer detected via down_proj activations (0 = off)")
    ap.add_argument("--spqr-ratio", type=float, default=0.0,
                    help="SpQR sparse CSR weight outlier ratio extracted before AbsMean/ALS (e.g. 0.001)")
    ap.add_argument("--bpw", type=float, default=1.5)
    ap.add_argument("--no-residual", action="store_true")
    ap.add_argument("--cal-seqs", type=int, default=256)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch-tokens", type=int, default=16384)
    ap.add_argument("--optimizer", default="c_adamw8bit", choices=list(OPTIMIZER_CHOICES))
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--scale-lr", type=float, default=1.5e-4)
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--svd-mode", choices=["exact", "lowrank"], default="exact")
    ap.add_argument("--latent-dtype", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--per-expert-weight", type=float, default=0.0, help="Optional Gate-1 auxiliary per-expert RelMSE weight (e.g. 0.25)")
    ap.add_argument("--refine-hg", type=int, default=0, help="Closed-form (h, g) ALS Dual-SVID refinement iters (e.g. 3)")
    ap.add_argument("--init-whiten", choices=["none", "diag", "cholesky"], default="none",
                    help="Activation-aware Dual-SVID init: none (Frobenius), diag (ASVD/AWQ), cholesky (SVD-LLM/IO-SVD)")
    ap.add_argument("--whiten-alpha", type=float, default=0.5, help="ASVD/AWQ diagonal RMS exponent alpha")
    ap.add_argument("--whiten-damp", type=float, default=1e-4, help="SVD-LLM Cholesky Tikhonov damping")
    ap.add_argument("--gsq-anneal", action="store_true", help="Enable GSQ Gumbel-Softmax logistic noise + temperature-annealed SmoothSign")
    ap.add_argument("--gsq-k-start", type=float, default=8.0)
    ap.add_argument("--gsq-k-end", type=float, default=48.0)
    ap.add_argument("--gsq-noise-start", type=float, default=0.012)
    ap.add_argument("--gsq-noise-cutoff", type=float, default=0.70)
    ap.add_argument("--trust-radius", type=float, default=0.0, help="QuEST trust-region gradient radius (0 = off, e.g. 1.5)")
    ap.add_argument("--hadamard-block", type=int, default=0, help="FWHT Hadamard incoherence block size (0 = off, power of 2)")
    ap.add_argument("--shared-rank", type=int, default=0, help="Cross-expert shared 1-bit basis rank (BitsMoE/MoE-SVD; 0 = off)")
    ap.add_argument("--shared-groups", type=int, default=1, help="Sub-MoE clustered shared basis groups K (e.g. 8..16; 1 = single global basis)")
    ap.add_argument("--rco-mask", default="", help="Optional RCO expert prune mask (.pt [n_layers, n_experts] bool)")
    ap.add_argument("--bpw-schedule", default="", help="Optional RCO per-layer mixed-BPW JSON schedule")
    ap.add_argument("--expert-bpw-schedule", default="", help="Optional frequency-weighted per-expert RCO BPW JSON schedule")
    ap.add_argument("--trismoe-nullspace", action="store_true",
                    help="Project each expert's quantization error into the null space of its routed calibration activations")
    ap.add_argument("--trismoe-act-rank", type=int, default=32,
                    help="Max active activation subspace rank k_act for --trismoe-nullspace")
    ap.add_argument("--trismoe-energy-keep", type=float, default=0.99,
                    help="Cumulative activation variance energy threshold for --trismoe-nullspace")
    ap.add_argument("--trismoe-shared-backbone-rank", type=int, default=0,
                    help="Unquantized shared spectral backbone rank r_shared across layer experts (0 = off)")
    ap.add_argument("--kbvq-bias", action="store_true",
                    help="Fit closed-form KBVQ-MoE channel-wise bias correction and save <name>.lb.bias into safetensors")
    ap.add_argument("--entropy-codec", choices=list(ENTROPY_CODEC_CHOICES), default="none",
                    help="Encode layer packed sign/delta weights with sub-1-bit entropy codec (companion .entropy.bin/.json)")
    ap.add_argument("--nwc-latent-dim", type=int, default=4, help="NWC shared decoder latent dimension")
    ap.add_argument("--nwc-latent-bits", type=int, default=3, help="NWC quantized latent bit-width")
    ap.add_argument("--nwc-steps", type=int, default=40, help="NWC shared decoder training steps")
    ap.add_argument("--super-experts-k", type=int, default=0, help="Detect and export top-K down_proj Super Experts per layer in F16 (e.g. 4)")
    ap.add_argument("--fit-bias-correction", action="store_true", help="Fit and export per-expert KBVQ channel-wise affine bias correction (*.lb.bias)")
    ap.add_argument("--start-layer", type=int, default=None)
    ap.add_argument("--end-layer", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    return ap


def main(argv=None):
    ap = build_arg_parser()
    a = ap.parse_args(argv)

    if "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
        rank, world = dist.get_rank(), dist.get_world_size()
        lr_id = int(os.environ.get("LOCAL_RANK", rank))
        device = torch.device(f"cuda:{lr_id}") if torch.cuda.is_available() else torch.device("cpu")
        if device.type == "cuda":
            torch.cuda.set_device(device)
    else:
        rank, world = 0, 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    log = print if rank == 0 else (lambda *x, **kw: None)
    adapter = get_adapter(a.adapter)
    run_stage1(
        adapter, model_dir=a.model_dir, corpus_path=a.corpus, out_dir=a.out_dir, hf_fp8_dir=a.hf_fp8_dir,
        quant_format=a.quant_format, tq158_layers=a.tq158_layers,
        only_scheduled_layers=a.only_scheduled_layers,
        skip_layers=a.skip_layers, q4k_layers=a.q4k_layers,
        e8_layers=a.e8_layers, e8_q=a.e8_q, e8_group_size=a.e8_group_size,
        bitcos_pack=a.bitcos_pack, outlier_split_ratio=a.outlier_split_ratio,
        se_quant=a.se_quant, ep_staging_dir=a.ep_staging_dir,
        tequila_lambda=a.tequila_lambda, als_iters=a.als_iters,
        se_topk=a.se_topk, spqr_ratio=a.spqr_ratio,
        bpw=a.bpw, residual=not a.no_residual, cal_seqs=a.cal_seqs, steps=a.steps, batch_tokens=a.batch_tokens,
        optimizer=a.optimizer, lr=a.lr, scale_lr=a.scale_lr, block=a.block, svd_mode=a.svd_mode,
        latent_dtype=a.latent_dtype, save_latents_dir=a.save_latents_dir,
        per_expert_weight=a.per_expert_weight, refine_hg=a.refine_hg,
        init_whiten=a.init_whiten, whiten_alpha=a.whiten_alpha, whiten_damp=a.whiten_damp,
        gsq_anneal=a.gsq_anneal, gsq_k_start=a.gsq_k_start, gsq_k_end=a.gsq_k_end,
        gsq_noise_start=a.gsq_noise_start, gsq_noise_cutoff=a.gsq_noise_cutoff,
        trust_radius=a.trust_radius, hadamard_block=a.hadamard_block, shared_rank=a.shared_rank,
        shared_groups=a.shared_groups,
        rco_mask=a.rco_mask, bpw_schedule=a.bpw_schedule, expert_bpw_schedule=a.expert_bpw_schedule,
        trismoe_nullspace=a.trismoe_nullspace, trismoe_act_rank=a.trismoe_act_rank,
        trismoe_energy_keep=a.trismoe_energy_keep,
        trismoe_shared_backbone_rank=a.trismoe_shared_backbone_rank,
        kbvq_bias=a.kbvq_bias, entropy_codec=a.entropy_codec,
        nwc_latent_dim=a.nwc_latent_dim, nwc_latent_bits=a.nwc_latent_bits, nwc_steps=a.nwc_steps,
        super_experts_k=a.super_experts_k, fit_bias_correction=a.fit_bias_correction,
        start_layer=a.start_layer, end_layer=a.end_layer, seed=a.seed, device=device, rank=rank, world=world, log=log,
    )
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
