#!/usr/bin/env python3
"""Stage 2: Offline Top-K Teacher Logit-Cached End-to-End KL Distillation for MoE LittleBit.

Three composable, architecture-agnostic modes (EP=W native, zero live teacher in VRAM during training):
  1. `--mode cache-teacher`:
       Loads frozen non-expert backbone + EP-sharded dense/FP8 teacher experts, scores per-domain held-out
       NLL, and caches sharded Top-K (default K=64) exact teacher log-probs + indices.
  2. `--mode eval-student`:
       Evaluates a packed LittleBit artifact using ACTUAL packed 1-bit signs + F16 scales on `eval_by_domain.pt`.
  3. `--mode train-e2e`:
       Loads all sparse layers' packed 1-bit signs into EP VRAM.
       - Tier 2A (`--window-start -1`): keeps ALL layers packed 1-bit and trains ALL layers' FP32 scales
         `(h, g, l)` end-to-end on tail-preserving Top-K KL + small CE anchor.
       - Tier 2B (`--window-start L0 --window-end L1`): promotes layers `[L0..L1]` to live BF16/FP32 latents
         (loading continuous Stage-1 BF16 latents from `--latents-dir` when available to preserve true sign
         margins, falling back to Dual-SVID magnitude restoration `sign * h * sqrt(l)` otherwise) and trains
         with fused Triton `c_zipsr4` / `c_adamw8bit` or `offload_master`.
"""
from __future__ import annotations

import argparse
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

import act_offload as ao  # noqa: E402
import fused_losses as fl  # noqa: E402
import gsq_rco as gr  # noqa: E402
from moe_pipeline.adapters import MoEModelAdapter, get_adapter  # noqa: E402
from moe_pipeline.common import (  # noqa: E402
    ActiveWindowEPExperts,
    OPTIMIZER_CHOICES,
    PackedEPExperts,
    build_expert_optimizers,
    load_continuous_latents_slice,
    topk_tail_kl_loss,
    unpack_signs_nd,
)


@torch.no_grad()
def eval_per_domain_nll(
    model,
    eval_by_domain: dict[str, torch.Tensor],
    device: torch.device,
    max_seqs_per_domain: int = 32,
    batch_seqs: int = 2,
) -> dict[str, float]:
    model.eval()
    results = {}
    tot_nll, tot_tok = 0.0, 0
    for dom, seqs in eval_by_domain.items():
        seqs = seqs[:max_seqs_per_domain]
        dom_nll, dom_tok = 0.0, 0
        for s0 in range(0, seqs.shape[0], batch_seqs):
            ids = seqs[s0: s0 + batch_seqs].to(device, torch.long)
            logits = model(input_ids=ids, use_cache=False).logits[:, :-1, :].float()
            targets = ids[:, 1:]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum")
            dom_nll += float(loss.item())
            dom_tok += int(targets.numel())
        nll = dom_nll / max(1, dom_tok)
        results[dom] = round(nll, 5)
        tot_nll += dom_nll
        tot_tok += dom_tok
    results["overall_nll"] = round(tot_nll / max(1, tot_tok), 5)
    results["overall_ppl"] = round(math.exp(min(20.0, tot_nll / max(1, tot_tok))), 4)
    return results


def attach_artifact_to_model(
    adapter: MoEModelAdapter,
    model,
    artifact_path: str,
    e0: int,
    e1: int,
    device: torch.device,
    *,
    window_start: int = -1,
    window_end: int = -1,
    train_scales_only: bool = False,
    latent_dtype: torch.dtype = torch.bfloat16,
    latents_dir: str = "",
    world: int = 1,
    rank: int = 0,
    log=print,
):
    """Attach packed LittleBit experts (and optional active Tier 2B latent window) to `model`."""
    for p in model.parameters():
        p.requires_grad_(False)

    lat_p = Path(latents_dir) if latents_dir else None
    sparse = adapter.sparse_layer_indices(model)
    active_mods = []
    with safe_open(artifact_path, framework="np") as f:
        stacks = json.loads(f.metadata()["stacks"])
        for L_idx in sparse:
            layer_key = f"{adapter.prefix_base}.layers.{L_idx}.mlp.experts"
            gu_info = stacks[f"{layer_key}.gate_up"]
            dn_info = stacks[f"{layer_key}.down"]
            r_gu, r_dn = gu_info["rank"], dn_info["rank"]
            layer_pack = {}
            for sname in ("gate_up", "down"):
                st_info = stacks[f"{layer_key}.{sname}"]
                d = {}
                for pfx in st_info["paths"]:
                    base = f"{layer_key}.{sname}.{pfx}"
                    for leaf in ("u_bits", "v_bits", "h", "g", "l"):
                        d[f"{pfx}.{leaf}"] = f.get_tensor(f"{base}.{leaf}")
                if st_info.get("shared_rank", 0) > 0:
                    sbase = f"{layer_key}.{sname}.shared"
                    for leaf in ("u_bits", "v_bits", "h", "g", "l", "alpha"):
                        d[f"shared.{leaf}"] = f.get_tensor(f"{sbase}.{leaf}")
                layer_pack[sname] = d

            in_window = (window_start <= L_idx <= window_end)
            if in_window:
                prefixes = tuple(stacks[f"{layer_key}.gate_up"]["paths"])
                inits = None
                if lat_p is not None:
                    inits = load_continuous_latents_slice(lat_p, L_idx, e0, e1, world, rank, prefixes)
                    if inits is not None:
                        log(f"[Stage2 L{L_idx:02d}] Loaded continuous Stage-1 BF16 latents from {lat_p}")
                if inits is None:
                    inits = {}
                    for sname, rk in (("gate_up", r_gu), ("down", r_dn)):
                        d = layer_pack[sname]
                        init_d = {}
                        for pfx in prefixes:
                            su = torch.from_numpy(unpack_signs_nd(d[f"{pfx}.u_bits"][e0:e1], rk)).float()
                            sv = torch.from_numpy(unpack_signs_nd(d[f"{pfx}.v_bits"][e0:e1], rk)).float()
                            h_t = torch.from_numpy(d[f"{pfx}.h"][e0:e1].astype(np.float32))
                            g_t = torch.from_numpy(d[f"{pfx}.g"][e0:e1].astype(np.float32))
                            l_t = torch.from_numpy(d[f"{pfx}.l"][e0:e1].astype(np.float32))
                            sl = l_t.abs().clamp_min(1e-8).sqrt()
                            init_d[f"{pfx}_u"] = su * (h_t.abs().clamp_min(1e-5).unsqueeze(-1) * sl.unsqueeze(1))
                            init_d[f"{pfx}_v"] = sv * (g_t.abs().clamp_min(1e-5).unsqueeze(-1) * sl.unsqueeze(1))
                            init_d[f"{pfx}_h"] = h_t
                            init_d[f"{pfx}_g"] = g_t
                            init_d[f"{pfx}_l"] = l_t
                        if "shared.u_bits" in d:
                            rk_s = int(d["shared.l"].shape[0])
                            su_s = torch.from_numpy(unpack_signs_nd(d["shared.u_bits"], rk_s)).float()
                            sv_s = torch.from_numpy(unpack_signs_nd(d["shared.v_bits"], rk_s)).float()
                            hs = torch.from_numpy(d["shared.h"].astype(np.float32))
                            gs = torch.from_numpy(d["shared.g"].astype(np.float32))
                            ls = torch.from_numpy(d["shared.l"].astype(np.float32))
                            sls = ls.abs().clamp_min(1e-8).sqrt()
                            init_d["shared_u"] = su_s * (hs.abs().clamp_min(1e-5).unsqueeze(-1) * sls.unsqueeze(0))
                            init_d["shared_v"] = sv_s * (gs.abs().clamp_min(1e-5).unsqueeze(-1) * sls.unsqueeze(0))
                            init_d["shared_h"] = hs
                            init_d["shared_g"] = gs
                            init_d["shared_l"] = ls
                            init_d["shared_alpha"] = torch.from_numpy(d["shared.alpha"][e0:e1].astype(np.float32))
                        inits[sname] = init_d
                mod = ActiveWindowEPExperts(
                    inits["gate_up"], inits["down"], e0, e1,
                    swiglu_limit=adapter.swiglu_limit, latent_dtype=latent_dtype,
                )
                active_mods.append((L_idx, mod))
            else:
                mod = PackedEPExperts(
                    layer_pack, e0, e1, r_gu, r_dn,
                    swiglu_limit=adapter.swiglu_limit, train_scales=train_scales_only,
                )
            adapter.set_layer_experts(model, L_idx, mod)
    model.to(device)
    return active_mods


def export_full_artifact(
    adapter: MoEModelAdapter,
    model,
    out_path: Path,
    rank: int,
    world: int,
    meta: dict,
) -> None:
    all_tensors = {}
    all_stacks = {}
    for L_idx in adapter.sparse_layer_indices(model):
        mod = adapter.get_layer_experts(model, L_idx)
        local_packed = mod.pack_local_cpu()
        if world > 1:
            gathered = [None] * world if rank == 0 else None
            dist.gather_object(local_packed, gathered, dst=0)
        else:
            gathered = [local_packed]
        if rank == 0:
            layer_key = f"{adapter.prefix_base}.layers.{L_idx}.mlp.experts"
            for sname, d_out, d_in, rk, rk_s in (
                ("gate_up", mod.d_gu_out, mod.d_in, mod.r_gu, getattr(mod, "r_gu_shared", 0)),
                ("down", mod.d_dn_out, mod.d_mid, mod.r_dn, getattr(mod, "r_dn_shared", 0)),
            ):
                for k in gathered[0][sname]:
                    if k.startswith("shared.") and k != "shared.alpha":
                        all_tensors[f"{layer_key}.{sname}.{k}"] = gathered[0][sname][k]
                    else:
                        all_tensors[f"{layer_key}.{sname}.{k}"] = np.concatenate([g[sname][k] for g in gathered], axis=0)
                n_exp = int(all_tensors[f"{layer_key}.{sname}.pri.h"].shape[0])
                st_meta = {
                    "rank": rk, "d_out": d_out, "d_in": d_in, "experts": n_exp, "paths": list(mod.prefixes),
                }
                if rk_s > 0:
                    st_meta["shared_rank"] = rk_s
                all_stacks[f"{layer_key}.{sname}"] = st_meta
    if rank == 0:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = str(out_path) + ".part"
        np_save_file(all_tensors, tmp, metadata={
            "format": "lb-inkling-experts-v1",
            "stacks": json.dumps(all_stacks),
            "meta": json.dumps(meta),
        })
        os.replace(tmp, out_path)


def run_cache_teacher(
    adapter: MoEModelAdapter,
    *,
    model_dir: str,
    hf_fp8_dir: str = "",
    corpus_path: str = "",
    eval_corpus_path: str = "",
    out_dir: str | Path,
    topk: int = 64,
    n_seqs: int = 4000,
    shard_sz: int = 500,
    cache_router_logits: bool = False,
    device: torch.device,
    rank: int = 0,
    world: int = 1,
    log=print,
) -> dict:
    model = adapter.load_non_expert_backbone(model_dir, cache_dir=str(Path(out_dir) / "ple_cache"), log=log)
    n_exp = adapter.n_experts(model)
    per_rank = n_exp // world
    e0, e1 = rank * per_rank, (rank + 1) * per_rank

    for L_idx in adapter.sparse_layer_indices(model):
        mod = adapter.build_teacher_experts_module(model_dir, hf_fp8_dir or None, L_idx, e0, e1, device)
        adapter.set_layer_experts(model, L_idx, mod)
    model.to(device).eval()

    out_p = Path(out_dir)
    if rank == 0:
        out_p.mkdir(parents=True, exist_ok=True)
    if world > 1:
        dist.barrier()

    t_ev = {}
    if eval_corpus_path:
        ev = torch.load(eval_corpus_path, map_location="cpu", weights_only=True)
        t_ev = eval_per_domain_nll(model, ev, device)
        if rank == 0:
            (out_p / "teacher_eval.json").write_text(json.dumps(t_ev, indent=2))
        log(f"[Stage2:cache-teacher] held-out NLL: {json.dumps(t_ev)}")

    n_shards = 0
    if corpus_path:
        seqs = torch.load(corpus_path, map_location="cpu", weights_only=True)[:n_seqs]
        N, T = seqs.shape
        K = min(topk, int(adapter.text_config(model).vocab_size))
        for sh_id, s0 in enumerate(range(0, N, shard_sz)):
            s1 = min(N, s0 + shard_sz)
            sh_path = out_p / f"topk_shard_{sh_id:03d}.pt"
            n_shards += 1
            if sh_path.exists():
                continue
            idx_buf = torch.empty((s1 - s0, T - 1, K), dtype=torch.int32)
            lp_buf = torch.empty((s1 - s0, T - 1, K), dtype=torch.float16)
            sparse_l = adapter.sparse_layer_indices(model)
            router_bufs = (
                {lid: torch.empty((s1 - s0, T, n_exp), dtype=torch.float16) for lid in sparse_l}
                if cache_router_logits else None
            )
            rcap = ao.RouterLogitCapture(model, sparse_l) if cache_router_logits else None
            with torch.no_grad():
                for i in range(0, s1 - s0, 2):
                    b_ids = seqs[s0 + i: min(s1, s0 + i + 2)].to(device, torch.long)
                    if rcap is not None:
                        rcap.clear()
                    logits = model(input_ids=b_ids, use_cache=False).logits[:, :-1, :].float()
                    logp = F.log_softmax(logits, dim=-1)
                    vals, inds = torch.topk(logp, k=K, dim=-1)
                    idx_buf[i: i + b_ids.shape[0]] = inds.to(torch.int32).cpu()
                    lp_buf[i: i + b_ids.shape[0]] = vals.to(torch.float16).cpu()
                    if rcap is not None and router_bufs is not None:
                        for lid, rt in rcap.captured.items():
                            router_bufs[lid][i: i + b_ids.shape[0]] = rt.detach().reshape(b_ids.shape[0], T, -1).to(torch.float16).cpu()
            if rcap is not None:
                rcap.remove()
            if rank == 0:
                tmp = str(sh_path) + ".part"
                payload = {"seq_start": s0, "seq_end": s1, "ids": seqs[s0:s1], "idx": idx_buf, "logp": lp_buf}
                if router_bufs is not None:
                    payload["router_logits"] = router_bufs
                torch.save(payload, tmp)
                os.replace(tmp, sh_path)
            if world > 1:
                dist.barrier()
    return {"teacher_eval": t_ev, "n_shards": n_shards}


def run_train_e2e(
    adapter: MoEModelAdapter,
    *,
    model_dir: str,
    artifact_path: str,
    topk_dir: str,
    out_path: str | Path,
    eval_corpus_path: str = "",
    latents_dir: str = "",
    window_start: int = -1,
    window_end: int = -1,
    steps: int = 100,
    grad_accum: int = 4,
    micro_batch: int = 1,
    optimizer: str = "c_zipsr4",
    lr: float = 1e-4,
    scale_lr: float = 5e-5,
    ce_weight: float = 0.05,
    loss_type: str = "kl",
    jsd_beta: float = 0.5,
    skew_alpha: float = 0.1,
    chunked_lm_head: bool = True,
    lm_head_chunk_size: int = 1024,
    block: int = 128,
    latent_dtype: str = "bf16",
    grad_ckpt: bool = True,
    gsq_anneal: bool = False,
    gsq_k_start: float = 8.0,
    gsq_k_end: float = 48.0,
    gsq_noise_start: float = 0.012,
    gsq_noise_cutoff: float = 0.70,
    trust_radius: float = 0.0,
    rco_mask: str = "",
    offload_activations: bool = False,
    offload_min_mb: float = 1.0,
    router_kl_weight: float = 0.0,
    seed: int = 42,
    device: torch.device,
    rank: int = 0,
    world: int = 1,
    log=print,
) -> dict:
    model = adapter.load_non_expert_backbone(model_dir, cache_dir=str(Path(out_path).parent / "ple_cache"), log=log)
    sparse_layers = adapter.sparse_layer_indices(model)
    rco_keep = gr.load_rco_keep_indices(rco_mask, layer_indices=sparse_layers) if rco_mask else None
    if rco_keep is not None:
        n_exp = adapter.apply_rco_mask(model, rco_keep)
        log(f"[Stage2:train-e2e] Applied RCO expert mask ({rco_mask}): kept {n_exp} experts/layer")
    else:
        n_exp = adapter.n_experts(model)
    per_rank = n_exp // world
    e0, e1 = rank * per_rank, (rank + 1) * per_rank

    scales_only = (window_start < 0)
    lat_dt = torch.bfloat16 if latent_dtype == "bf16" else torch.float32
    active_mods = attach_artifact_to_model(
        adapter, model, artifact_path, e0, e1, device,
        window_start=window_start, window_end=window_end,
        train_scales_only=scales_only, latent_dtype=lat_dt,
        latents_dir=latents_dir, world=world, rank=rank, log=log,
    )
    if trust_radius > 0.0:
        for _, amod in active_mods:
            amod.trust_radius = float(trust_radius)
    if grad_ckpt and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except Exception:
            pass

    opt_lat_params, opt_scale_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.endswith(("_u", "_v")):
            opt_lat_params.append(p)
        else:
            opt_scale_params.append(p)
    opt_lat, opt_scales = build_expert_optimizers(
        opt_lat_params, opt_scale_params, optimizer, lr=lr, scale_lr=scale_lr, block=block, seed=seed,
    )

    shards = sorted(Path(topk_dir).glob("topk_shard_*.pt"))
    if not shards:
        raise RuntimeError(f"No topk_shard_*.pt found in {topk_dir}")

    ev = torch.load(eval_corpus_path, map_location="cpu", weights_only=True) if eval_corpus_path else None
    eval0 = eval_per_domain_nll(model, ev, device, max_seqs_per_domain=16) if ev is not None else {}

    model.train()
    warmup = max(1, int(0.05 * steps))
    cur_shard_idx = (seed % len(shards)) - 1
    cur_shard = None
    seq_cursor = 0
    t0 = time.perf_counter()
    kl_last, ce_last = 0.0, 0.0

    for step in range(1, steps + 1):
        mult = (step / warmup) if step <= warmup else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))))
        if gsq_anneal and active_mods:
            cur_k, cur_noise = gr.gsq_anneal_schedule(
                step, steps,
                k_start=gsq_k_start, k_end=gsq_k_end,
                noise_start=gsq_noise_start, noise_cutoff_frac=gsq_noise_cutoff,
            )
            for _, amod in active_mods:
                amod.smooth_k = cur_k
                amod.noise_scale = cur_noise
        if opt_lat is not None:
            for pg in opt_lat.param_groups:
                pg["lr"] = lr * mult
            opt_lat.zero_grad(set_to_none=True)
        if opt_scales is not None:
            for pg in opt_scales.param_groups:
                pg["lr"] = scale_lr * mult
            opt_scales.zero_grad(set_to_none=True)

        lm_head = fl.get_lm_head(model) if chunked_lm_head else None
        rcap_s = ao.RouterLogitCapture(model, sparse_layers) if router_kl_weight > 0.0 else None
        kl_sum, ce_sum, rkl_sum = 0.0, 0.0, 0.0
        for _ in range(grad_accum):
            if cur_shard is None or seq_cursor + micro_batch > cur_shard["ids"].shape[0]:
                cur_shard_idx = (cur_shard_idx + 1) % len(shards)
                cur_shard = torch.load(shards[cur_shard_idx], map_location="cpu", weights_only=True)
                seq_cursor = 0
            b_ids = cur_shard["ids"][seq_cursor: seq_cursor + micro_batch].to(device, torch.long)
            b_idx = cur_shard["idx"][seq_cursor: seq_cursor + micro_batch].to(device)
            b_lp = cur_shard["logp"][seq_cursor: seq_cursor + micro_batch].to(device)
            b_rlog = None
            if router_kl_weight > 0.0 and "router_logits" in cur_shard:
                b_rlog = {
                    int(lid): t[seq_cursor: seq_cursor + micro_batch].to(device)
                    for lid, t in cur_shard["router_logits"].items()
                }
                if rco_keep is not None:
                    b_rlog = {
                        lid: t.index_select(-1, rco_keep[lid].to(device)) if lid in rco_keep else t
                        for lid, t in b_rlog.items()
                    }
            seq_cursor += micro_batch

            if rcap_s is not None:
                rcap_s.clear()
            act_ctx = ao.ActivationOffloadContext.for_model(
                model, enabled=offload_activations, min_bytes=int(offload_min_mb * 1024 * 1024),
            )
            with act_ctx:
                hid = fl.forward_final_hidden_states(model, b_ids) if lm_head is not None else None
                if hid is not None and lm_head is not None:
                    h_flat = hid[:, :-1, :].reshape(-1, hid.shape[-1])
                    idx_flat = b_idx.reshape(-1, b_idx.shape[-1])
                    lp_flat = b_lp.reshape(-1, b_lp.shape[-1])
                    tgt_flat = b_ids[:, 1:].reshape(-1) if ce_weight > 0.0 else None
                    tot_l, div_l, ce_l = fl.chunked_lm_head_topk_loss(
                        h_flat, lm_head.weight, idx_flat, lp_flat,
                        targets=tgt_flat, lm_head_bias=lm_head.bias,
                        ce_weight=ce_weight, loss_type=loss_type,
                        jsd_beta=jsd_beta, skew_alpha=skew_alpha,
                        chunk_size=lm_head_chunk_size,
                    )
                    loss = tot_l / grad_accum
                    kl_sum += float(div_l.item()) / grad_accum
                    ce_sum += float(ce_l.item()) / grad_accum
                else:
                    logits = model(input_ids=b_ids, use_cache=False).logits[:, :-1, :]
                    kl = fl.topk_divergence_loss(
                        logits.reshape(-1, logits.shape[-1]),
                        b_idx.reshape(-1, b_idx.shape[-1]),
                        b_lp.reshape(-1, b_lp.shape[-1]),
                        loss_type=loss_type, jsd_beta=jsd_beta, skew_alpha=skew_alpha,
                    )
                    if ce_weight > 0.0:
                        ce = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), b_ids[:, 1:].reshape(-1))
                        loss = ((1.0 - ce_weight) * kl + ce_weight * ce) / grad_accum
                        ce_sum += float(ce.item()) / grad_accum
                    else:
                        loss = kl / grad_accum
                    kl_sum += float(kl.item()) / grad_accum
                if rcap_s is not None and b_rlog is not None:
                    rkl = ao.router_logit_preservation_loss(rcap_s.captured, b_rlog)
                    loss = loss + (router_kl_weight * rkl) / grad_accum
                    rkl_sum += float(rkl.detach().item()) / grad_accum
            loss.backward()
        if rcap_s is not None:
            rcap_s.remove()

        if opt_scale_params:
            torch.nn.utils.clip_grad_norm_(opt_scale_params, 1.0)
        if opt_lat is not None:
            opt_lat.step()
        if opt_scales is not None:
            opt_scales.step()
        kl_last, ce_last = kl_sum, ce_sum
        if step == 1 or step % 10 == 0 or step == steps:
            log(f"[Stage2:train-e2e] step {step:4d}/{steps} kl={kl_sum:.4f} ce={ce_sum:.4f} ({(time.perf_counter()-t0)/step:.2f}s/st)")

    eval1 = eval_per_domain_nll(model, ev, device, max_seqs_per_domain=32) if ev is not None else {}
    out_p = Path(out_path)
    meta = dict(
        adapter=adapter.name, window=[window_start, window_end], steps=steps, optimizer=optimizer,
        gsq_anneal=gsq_anneal, rco_mask=bool(rco_keep),
    )
    export_full_artifact(adapter, model, out_p, rank, world, meta=meta)
    if rank == 0 and eval1:
        out_p.with_suffix(".eval.json").write_text(json.dumps(eval1, indent=2))
    return {"artifact": str(out_p), "eval0": eval0, "eval1": eval1, "kl_last": kl_last, "ce_last": ce_last}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter", required=True, choices=["glm53", "qwen4", "synthetic"])
    ap.add_argument("--mode", required=True, choices=["cache-teacher", "eval-student", "train-e2e"])
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--hf-fp8-dir", default="")
    ap.add_argument("--corpus", default="")
    ap.add_argument("--eval-corpus", default="")
    ap.add_argument("--artifact", default="")
    ap.add_argument("--latents-dir", default="", help="Optional Stage-1 continuous BF16 latents dir for Tier 2B")
    ap.add_argument("--topk-dir", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--topk", type=int, default=64)
    ap.add_argument("--n-seqs", type=int, default=4000)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--micro-batch", type=int, default=1)
    ap.add_argument("--optimizer", default="c_zipsr4", choices=list(OPTIMIZER_CHOICES))
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--scale-lr", type=float, default=5e-5)
    ap.add_argument("--ce-weight", type=float, default=0.05)
    ap.add_argument("--loss-type", default="kl", choices=list(fl.LOSS_TYPES),
                    help="Distillation divergence: kl (forward), rkl (reverse), jsd (generalized JSD), skew_fkl, skew_rkl")
    ap.add_argument("--jsd-beta", type=float, default=0.5, help="Mixing beta for Generalized JSD")
    ap.add_argument("--skew-alpha", type=float, default=0.1, help="Skew alpha for skew_fkl / skew_rkl")
    ap.add_argument("--no-chunked-lm-head", action="store_true",
                    help="Disable fused chunked lm_head projection (default: enabled to avoid [B,T,V] VRAM spikes)")
    ap.add_argument("--lm-head-chunk-size", type=int, default=1024, help="Tokens per chunk for fused lm_head loss")
    ap.add_argument("--window-start", type=int, default=-1)
    ap.add_argument("--window-end", type=int, default=-1)
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--latent-dtype", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--gsq-anneal", action="store_true", help="Enable GSQ logistic noise + temperature-annealed SmoothSign on active Tier 2B layers")
    ap.add_argument("--gsq-k-start", type=float, default=8.0)
    ap.add_argument("--gsq-k-end", type=float, default=48.0)
    ap.add_argument("--gsq-noise-start", type=float, default=0.012)
    ap.add_argument("--gsq-noise-cutoff", type=float, default=0.70)
    ap.add_argument("--trust-radius", type=float, default=0.0, help="QuEST trust-region gradient radius (0 = off, e.g. 1.5)")
    ap.add_argument("--rco-mask", default="", help="Optional RCO expert prune mask (.pt [n_layers, n_experts] bool)")
    ap.add_argument("--offload-activations", action="store_true",
                    help="Async offload saved checkpointed activations to pinned host RAM (saved_tensors_hooks)")
    ap.add_argument("--offload-min-mb", type=float, default=1.0, help="Min activation tensor size (MiB) to offload")
    ap.add_argument("--cache-router-logits", action="store_true",
                    help="cache-teacher: also cache FP16 per-layer teacher router logits for router KL preservation")
    ap.add_argument("--router-kl-weight", type=float, default=0.0,
                    help="train-e2e: weight of router-logit preservation KL loss (requires --cache-router-logits shards)")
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

    if a.mode == "cache-teacher":
        run_cache_teacher(
            adapter, model_dir=a.model_dir, hf_fp8_dir=a.hf_fp8_dir, corpus_path=a.corpus,
            eval_corpus_path=a.eval_corpus, out_dir=a.out, topk=a.topk, n_seqs=a.n_seqs,
            cache_router_logits=a.cache_router_logits,
            device=device, rank=rank, world=world, log=log,
        )
    elif a.mode == "eval-student":
        model = adapter.load_non_expert_backbone(a.model_dir, log=log)
        sparse_layers = adapter.sparse_layer_indices(model)
        if a.rco_mask:
            rco_keep = gr.load_rco_keep_indices(a.rco_mask, layer_indices=sparse_layers)
            n_exp = adapter.apply_rco_mask(model, rco_keep)
            log(f"[Stage2:eval-student] Applied RCO expert mask ({a.rco_mask}): kept {n_exp} experts/layer")
        else:
            n_exp = adapter.n_experts(model)
        per_rank = n_exp // world
        attach_artifact_to_model(adapter, model, a.artifact, rank * per_rank, (rank + 1) * per_rank, device, log=log)
        ev = torch.load(a.eval_corpus, map_location="cpu", weights_only=True)
        res = eval_per_domain_nll(model, ev, device)
        log(f"[Stage2:eval-student] {json.dumps(res)}")
        if rank == 0:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps({"artifact": a.artifact, **res}, indent=2))
    elif a.mode == "train-e2e":
        run_train_e2e(
            adapter, model_dir=a.model_dir, artifact_path=a.artifact, topk_dir=a.topk_dir,
            out_path=a.out, eval_corpus_path=a.eval_corpus, latents_dir=a.latents_dir,
            window_start=a.window_start, window_end=a.window_end, steps=a.steps,
            grad_accum=a.grad_accum, micro_batch=a.micro_batch, optimizer=a.optimizer,
            lr=a.lr, scale_lr=a.scale_lr, ce_weight=a.ce_weight,
            loss_type=a.loss_type, jsd_beta=a.jsd_beta, skew_alpha=a.skew_alpha,
            chunked_lm_head=not a.no_chunked_lm_head, lm_head_chunk_size=a.lm_head_chunk_size,
            block=a.block,
            latent_dtype=a.latent_dtype, grad_ckpt=not a.no_grad_ckpt,
            gsq_anneal=a.gsq_anneal, gsq_k_start=a.gsq_k_start, gsq_k_end=a.gsq_k_end,
            gsq_noise_start=a.gsq_noise_start, gsq_noise_cutoff=a.gsq_noise_cutoff,
            trust_radius=a.trust_radius,
            rco_mask=a.rco_mask,
            offload_activations=a.offload_activations, offload_min_mb=a.offload_min_mb,
            router_kl_weight=a.router_kl_weight, seed=a.seed,
            device=device, rank=rank, world=world, log=log,
        )
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
