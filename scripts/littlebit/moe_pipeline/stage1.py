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

import torch
import torch.distributed as dist
import torch.nn.functional as F

_LB_DIR = str(Path(__file__).resolve().parents[1])
if _LB_DIR not in sys.path:
    sys.path.insert(0, _LB_DIR)

import gpu_init as gi  # noqa: E402
import gsq_rco as gr  # noqa: E402
import qat as Q  # noqa: E402
import quest_hadamard as qh  # noqa: E402
from moe_pipeline.adapters import MoEModelAdapter, get_adapter  # noqa: E402
from moe_pipeline.common import (  # noqa: E402
    LocalEPExperts,
    OPTIMIZER_CHOICES,
    build_expert_optimizers,
    ep_all_reduce_sum,
    expert_coverage_stats,
    gather_and_save_layer,
    merge_packed_layers,
    _swiglu,
)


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
def eval_student_packed_ep(
    mod: LocalEPExperts,
    x_moe_cpu: torch.Tensor,
    topk_idx_cpu: torch.Tensor,
    topk_w_cpu: torch.Tensor,
    device: torch.device,
    batch_seqs: int = 8,
) -> torch.Tensor:
    N, T, H = x_moe_cpu.shape
    outs = []
    for s0 in range(0, N, batch_seqs):
        s1 = min(N, s0 + batch_seqs)
        xf = x_moe_cpu[s0:s1].to(device).reshape(-1, H)
        ti = topk_idx_cpu[s0:s1].to(device, torch.int64).reshape(-1, topk_idx_cpu.shape[-1])
        tw = topk_w_cpu[s0:s1].to(device, torch.float32).reshape(-1, topk_w_cpu.shape[-1])
        out = mod.forward_local(xf, ti, tw, eval_packed=True)
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(out, op=dist.ReduceOp.SUM)
        outs.append(out.reshape(s1 - s0, T, H).cpu())
    return torch.cat(outs, 0)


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


def run_stage1(
    adapter: MoEModelAdapter,
    *,
    model_dir: str,
    corpus_path: str,
    out_dir: str | Path,
    hf_fp8_dir: str = "",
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
    rco_mask: str = "",
    bpw_schedule: str = "",
    expert_bpw_schedule: str = "",
    start_layer: int | None = None,
    end_layer: int | None = None,
    seed: int = 42,
    device: torch.device | None = None,
    rank: int = 0,
    world: int = 1,
    log=print,
) -> dict:
    """Programmatic entry point for Stage 1 (returns metrics dict + merged artifact path)."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_p = Path(out_dir)
    if rank == 0:
        out_p.mkdir(parents=True, exist_ok=True)
    if world > 1:
        dist.barrier()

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
    lat_dt = torch.bfloat16 if latent_dtype == "bf16" else torch.float32
    lat_dir = Path(save_latents_dir) if save_latents_dir else None

    X_teacher, extra_t = adapter.embed_and_leading_dense(model, ids_cal, target_layers[0], device, log=log)
    X_student = X_teacher.clone()
    extra_s = dict(extra_t) if isinstance(extra_t, dict) else extra_t

    lm = adapter.language_model(model)
    layer_metrics = {}
    for L_idx in target_layers:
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
        y_opt, w_tok = adapter.compute_error_comp_target(t_state, y_t, s_state)

        if L_idx in exp_bpw_sched:
            layer_exp_bpws = exp_bpw_sched[L_idx]
            active_bpws = [b for b in layer_exp_bpws if b > 0.0]
            max_bpw = max(active_bpws) if active_bpws else bpw
            layer_bpw = sum(layer_exp_bpws) / max(1, len(layer_exp_bpws))
            r_gu, r_dn = adapter.ranks_for_bpw(model, max_bpw, residual=residual)
        else:
            layer_exp_bpws = None
            layer_bpw = bpw_sched.get(L_idx, bpw)
            r_gu, r_dn = adapter.ranks_for_bpw(model, layer_bpw, residual=residual)

        t_init = time.perf_counter()
        gu_rms = dn_rms = gu_chol = dn_chol = None
        if init_whiten in ("diag", "cholesky"):
            st_gu, st_dn = gi.compute_expert_act_stats(
                s_state.x_moe, s_state.topk_idx, e0, e1,
                mode=init_whiten, gu_local=gu_loc, swiglu_limit=adapter.swiglu_limit,
                damp=whiten_damp, device=device,
            )
            if init_whiten == "diag":
                gu_rms, dn_rms = st_gu, st_dn
            else:
                gu_chol, dn_chol = st_gu, st_dn
        elif init_whiten != "none":
            raise ValueError(f"init_whiten must be 'none', 'diag', or 'cholesky', got {init_whiten!r}")

        gu_for_init = qh.hadamard_rotate_weight_in(gu_loc, block_size=hadamard_block) if hadamard_block > 0 else gu_loc
        dn_for_init = qh.hadamard_rotate_weight_in(dn_loc, block_size=hadamard_block) if hadamard_block > 0 else dn_loc

        gu_cons = dn_cons = None
        if shared_rank > 0 and world > 1:
            gu_cons = gu_for_init.float().mean(dim=0)
            dn_cons = dn_for_init.float().mean(dim=0)
            dist.all_reduce(gu_cons, op=dist.ReduceOp.SUM)
            dist.all_reduce(dn_cons, op=dist.ReduceOp.SUM)
            gu_cons.div_(float(world))
            dn_cons.div_(float(world))

        gu_init = gi.factorize_stack_shared_basis_gpu(
            gu_for_init, r_gu, shared_rank, residual=residual, device=device, svd_mode=svd_mode,
            latent_dtype=lat_dt, refine_hg=refine_hg,
            act_rms=gu_rms, act_alpha=whiten_alpha, whiten_chol=gu_chol, shared_consensus=gu_cons,
        )
        dn_init = gi.factorize_stack_shared_basis_gpu(
            dn_for_init, r_dn, shared_rank, residual=residual, device=device, svd_mode=svd_mode,
            latent_dtype=lat_dt, refine_hg=refine_hg,
            act_rms=dn_rms, act_alpha=whiten_alpha, whiten_chol=dn_chol, shared_consensus=dn_cons,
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
        teacher_pair = (gu_loc, dn_loc) if per_expert_weight > 0.0 else None
        if teacher_pair is None:
            del gu_loc, dn_loc
        init_s = time.perf_counter() - t_init

        mod = LocalEPExperts(
            gu_init, dn_init, e0, e1, swiglu_limit=adapter.swiglu_limit,
            latent_dtype=lat_dt, hadamard_block=hadamard_block,
        ).to(device)
        m = train_one_layer_ep(
            mod, s_state.x_moe, s_state.topk_idx, s_state.topk_w, y_opt, w_tok,
            opt_name=optimizer, steps=steps, batch_tokens=batch_tokens,
            lr=lr, scale_lr=scale_lr, block=block,
            teacher_gu_dn=teacher_pair, per_expert_weight=per_expert_weight,
            gsq_anneal=gsq_anneal, gsq_k_start=gsq_k_start, gsq_k_end=gsq_k_end,
            gsq_noise_start=gsq_noise_start, gsq_noise_cutoff=gsq_noise_cutoff,
            trust_radius=trust_radius,
            device=device, seed=seed + L_idx * 101,
        )
        if teacher_pair is not None:
            del teacher_pair, gu_loc, dn_loc
        m["bpw"] = layer_bpw
        m["ranks"] = [r_gu, r_dn]
        m["init_s"] = round(init_s, 2)
        m["coverage"] = cov
        layer_metrics[f"L{L_idx:02d}"] = m
        log(f"[Stage1 L{L_idx:02d}] bpw={layer_bpw:g} ranks=({r_gu},{r_dn}) init={init_s:.1f}s cos {m['cos0']:.4f}->{m['cos1']:.4f} "
            f"relMSE {m['rel_mse0']:.4f}->{m['rel_mse1']:.4f} ({m['ms_step']:.1f} ms/st, min_exp_tok={cov['min']})")

        packed_path = out_p / f"packed_L{L_idx:02d}.safetensors"
        lat_path = (lat_dir / f"latents_L{L_idx:02d}.safetensors") if lat_dir is not None else None
        gather_and_save_layer(
            L_idx, mod, packed_path, rank, world, prefix_base=adapter.prefix_base, latents_out_path=lat_path,
        )

        # Advance both streams: X_student MUST advance through ACTUAL packed 1-bit + F16 weights!
        y_s_packed = eval_student_packed_ep(mod, s_state.x_moe, s_state.topk_idx, s_state.topk_w, device)
        X_teacher = adapter.compose_layer_output(t_state, y_t)
        X_student = adapter.compose_layer_output(s_state, y_s_packed)
        del mod, gu_init, dn_init, y_t, y_s_packed, y_opt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    artifact_path = out_p / "stage1_artifact.safetensors"
    if rank == 0:
        meta = dict(
            adapter=adapter.name, bpw=bpw, residual=residual, optimizer=optimizer, steps=steps, cal_seqs=cal_seqs,
            gsq_anneal=gsq_anneal, rco_mask=bool(rco_keep), bpw_schedule=bool(bpw_sched),
        )
        merge_packed_layers(out_p, artifact_path, meta)
        (out_p / "stage1_metrics.json").write_text(json.dumps(layer_metrics, indent=2))
    if world > 1:
        dist.barrier()
    return {"artifact": str(artifact_path), "metrics": layer_metrics}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter", required=True, choices=["glm53", "qwen4", "synthetic"])
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--hf-fp8-dir", default="")
    ap.add_argument("--corpus", required=True, help="Tokenized train.pt [N_seq, seq]")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--save-latents-dir", default="", help="Optional dir to save continuous Stage-1 BF16 latents for Stage 2 Tier 2B")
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
    ap.add_argument("--rco-mask", default="", help="Optional RCO expert prune mask (.pt [n_layers, n_experts] bool)")
    ap.add_argument("--bpw-schedule", default="", help="Optional RCO per-layer mixed-BPW JSON schedule")
    ap.add_argument("--expert-bpw-schedule", default="", help="Optional frequency-weighted per-expert RCO BPW JSON schedule")
    ap.add_argument("--start-layer", type=int, default=None)
    ap.add_argument("--end-layer", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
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
        bpw=a.bpw, residual=not a.no_residual, cal_seqs=a.cal_seqs, steps=a.steps, batch_tokens=a.batch_tokens,
        optimizer=a.optimizer, lr=a.lr, scale_lr=a.scale_lr, block=a.block, svd_mode=a.svd_mode,
        latent_dtype=a.latent_dtype, save_latents_dir=a.save_latents_dir,
        per_expert_weight=a.per_expert_weight, refine_hg=a.refine_hg,
        init_whiten=a.init_whiten, whiten_alpha=a.whiten_alpha, whiten_damp=a.whiten_damp,
        gsq_anneal=a.gsq_anneal, gsq_k_start=a.gsq_k_start, gsq_k_end=a.gsq_k_end,
        gsq_noise_start=a.gsq_noise_start, gsq_noise_cutoff=a.gsq_noise_cutoff,
        trust_radius=a.trust_radius, hadamard_block=a.hadamard_block, shared_rank=a.shared_rank,
        rco_mask=a.rco_mask, bpw_schedule=a.bpw_schedule, expert_bpw_schedule=a.expert_bpw_schedule,
        start_layer=a.start_layer, end_layer=a.end_layer, seed=a.seed, device=device, rank=rank, world=world, log=log,
    )
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
