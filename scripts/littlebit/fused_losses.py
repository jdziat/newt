"""Fused chunked lm_head projection + divergence losses (CCE/Liger pattern + JSD / Skewed KL / RKL).

Eliminates full `[B, T, V]` logit tensor materialization (saving 4-16 GiB/GPU at V=150k-250k, seq=4k-8k)
by computing `logits_c = hidden_c @ lm_head.T` and its exact loss + backward gradient per token chunk.

Supported divergence losses (both from cached Top-K teacher log-probs with exact tail-bucket accounting
and from full teacher logits):
  - `kl`       : Forward KL(p_T || p_S) (mean-seeking; classic KD default)
  - `rkl`      : Reverse KL(p_S || p_T) (mode-seeking; sharpens code/reasoning)
  - `jsd`      : Generalized Jensen-Shannon Divergence `beta * KL(p_T || m) + (1 - beta) * KL(p_S || m)`
                 where `m = beta * p_T + (1 - beta) * p_S` (MiniLLM / GKD)
  - `skew_fkl` : Skewed Forward KL `KL(p_T || (1 - alpha) * p_S + alpha * p_T)` (DistiLLM / BitDistiller)
  - `skew_rkl` : Skewed Reverse KL `KL(p_S || (1 - alpha) * p_T + alpha * p_S)` (DistiLLM)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

LOSS_TYPES = ("kl", "rkl", "jsd", "skew_fkl", "skew_rkl")


def _divergence_from_probs(
    p_t: torch.Tensor,
    logp_t: torch.Tensor,
    p_s: torch.Tensor,
    logp_s: torch.Tensor,
    loss_type: str,
    jsd_beta: float = 0.5,
    skew_alpha: float = 0.1,
) -> torch.Tensor:
    """Compute per-token divergence `[N]` from aligned probability/log-probability tensors `[N, C]`."""
    eps = 1e-12
    if loss_type == "kl":
        # Safe when p_t == 0: 0 * log(0) = 0
        return torch.where(p_t > 1e-12, p_t * (logp_t - logp_s), torch.zeros_like(p_t)).sum(dim=-1)
    if loss_type == "rkl":
        logp_t_safe = torch.log(p_t.clamp_min(eps))
        return torch.where(p_s > 1e-12, p_s * (logp_s - logp_t_safe), torch.zeros_like(p_s)).sum(dim=-1)
    if loss_type == "jsd":
        beta = float(jsd_beta)
        m = (beta * p_t + (1.0 - beta) * p_s).clamp_min(eps)
        log_m = torch.log(m)
        kl_t = torch.where(p_t > 1e-12, p_t * (logp_t - log_m), torch.zeros_like(p_t)).sum(dim=-1)
        kl_s = torch.where(p_s > 1e-12, p_s * (logp_s - log_m), torch.zeros_like(p_s)).sum(dim=-1)
        return beta * kl_t + (1.0 - beta) * kl_s
    if loss_type == "skew_fkl":
        a = float(skew_alpha)
        m = ((1.0 - a) * p_s + a * p_t).clamp_min(eps)
        log_m = torch.log(m)
        return torch.where(p_t > 1e-12, p_t * (logp_t - log_m), torch.zeros_like(p_t)).sum(dim=-1)
    if loss_type == "skew_rkl":
        a = float(skew_alpha)
        m = ((1.0 - a) * p_t + a * p_s).clamp_min(eps)
        log_m = torch.log(m)
        return torch.where(p_s > 1e-12, p_s * (logp_s - log_m), torch.zeros_like(p_s)).sum(dim=-1)
    raise ValueError(f"unknown loss_type {loss_type!r}; choose from {LOSS_TYPES}")


def topk_divergence_loss(
    student_logits: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_logp_t: torch.Tensor,
    *,
    loss_type: str = "kl",
    temperature: float = 1.0,
    jsd_beta: float = 0.5,
    skew_alpha: float = 0.1,
) -> torch.Tensor:
    """Exact tail-preserving divergence from cached Top-K teacher log-probabilities (`kl|rkl|jsd|skew_fkl|skew_rkl`).

    Args:
      student_logits: `[N, V]` student logits
      topk_idx:       `[N, K]` int32/int64 teacher top-K token ids
      topk_logp_t:    `[N, K]` teacher log_softmax values at `topk_idx`
    """
    z = student_logits.float()
    if temperature != 1.0:
        z = z / temperature
    logp_s_full = F.log_softmax(z, dim=-1)
    logp_s_top = logp_s_full.gather(-1, topk_idx.to(torch.int64))
    p_s_top = logp_s_top.exp()
    p_s_tail = (1.0 - p_s_top.sum(dim=-1, keepdim=True)).clamp(min=1e-7)
    logp_s_tail = torch.log(p_s_tail)

    logp_t_top = topk_logp_t.float()
    p_t_top = logp_t_top.exp()
    p_t_tail = (1.0 - p_t_top.sum(dim=-1, keepdim=True)).clamp(min=0.0)
    logp_t_tail = torch.log(p_t_tail.clamp(min=1e-12))

    # Concatenate Top-K + 1 exact tail bucket -> [N, K + 1]
    p_t = torch.cat([p_t_top, p_t_tail], dim=-1)
    logp_t = torch.cat([logp_t_top, logp_t_tail], dim=-1)
    p_s = torch.cat([p_s_top, p_s_tail], dim=-1)
    logp_s = torch.cat([logp_s_top, logp_s_tail], dim=-1)

    div = _divergence_from_probs(p_t, logp_t, p_s, logp_s, loss_type, jsd_beta=jsd_beta, skew_alpha=skew_alpha).mean()
    if temperature != 1.0:
        div = div * (temperature * temperature)
    return div


def full_vocab_divergence_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    loss_type: str = "kl",
    temperature: float = 1.0,
    jsd_beta: float = 0.5,
    skew_alpha: float = 0.1,
    reduction: str = "mean",
) -> torch.Tensor:
    """Full-vocabulary divergence (`kl|rkl|jsd|skew_fkl|skew_rkl`) for dense/live-teacher distillation."""
    zs = student_logits.float()
    zt = teacher_logits.float()
    if temperature != 1.0:
        zs = zs / temperature
        zt = zt / temperature
    logp_s = F.log_softmax(zs, dim=-1)
    logp_t = F.log_softmax(zt, dim=-1)
    p_s = logp_s.exp()
    p_t = logp_t.exp()
    div_tok = _divergence_from_probs(p_t, logp_t, p_s, logp_s, loss_type, jsd_beta=jsd_beta, skew_alpha=skew_alpha)
    if reduction == "batchmean":
        # Sum over tokens in each sequence, average over batch (matches F.kl_div(..., reduction="batchmean"))
        bsz = max(1, student_logits.shape[0]) if student_logits.ndim >= 3 else 1
        out = div_tok.sum() / float(bsz)
    else:
        out = div_tok.mean()
    if temperature != 1.0:
        out = out * (temperature * temperature)
    return out


class _ChunkedLMHeadTopKLossFn(torch.autograd.Function):
    """Fused chunked `lm_head` + Top-K divergence (+ optional CE) with ZERO `[N, V]` VRAM materialization."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        topk_idx: torch.Tensor,
        topk_logp_t: torch.Tensor,
        targets: torch.Tensor | None,
        ce_weight: float,
        loss_type: str,
        temperature: float,
        jsd_beta: float,
        skew_alpha: float,
        chunk_size: int,
        logit_softcap: float = 0.0,
    ):
        N = hidden.shape[0]
        need_h = hidden.requires_grad
        need_w = weight.requires_grad
        need_b = (bias is not None and bias.requires_grad)

        grad_h = torch.zeros_like(hidden) if need_h else None
        grad_w = torch.zeros_like(weight, dtype=torch.float32) if need_w else None
        grad_b = torch.zeros_like(bias, dtype=torch.float32) if need_b else None

        tot_loss = 0.0
        tot_div = 0.0
        tot_ce = 0.0
        w_f32 = weight.detach().float()
        b_f32 = bias.detach().float() if bias is not None else None

        for c0 in range(0, N, chunk_size):
            c1 = min(N, c0 + chunk_size)
            frac = float(c1 - c0) / float(max(1, N))
            h_c = hidden[c0:c1].detach().float().requires_grad_(need_h)
            w_c = w_f32.requires_grad_(need_w)
            b_c = b_f32.requires_grad_(need_b) if b_f32 is not None else None

            with torch.enable_grad():
                logits_c = F.linear(h_c, w_c, b_c)
                if logit_softcap > 0.0:
                    logits_c = torch.tanh(logits_c / logit_softcap) * logit_softcap
                div_c = topk_divergence_loss(
                    logits_c, topk_idx[c0:c1], topk_logp_t[c0:c1],
                    loss_type=loss_type, temperature=temperature,
                    jsd_beta=jsd_beta, skew_alpha=skew_alpha,
                )
                if ce_weight > 0.0 and targets is not None:
                    ce_c = F.cross_entropy(logits_c, targets[c0:c1].to(torch.long))
                    loss_c = ((1.0 - ce_weight) * div_c + ce_weight * ce_c) * frac
                    tot_ce += float(ce_c.detach().item()) * frac
                else:
                    loss_c = div_c * frac

                tot_div += float(div_c.detach().item()) * frac
                tot_loss += float(loss_c.detach().item())

                req = []
                if need_h:
                    req.append(h_c)
                if need_w:
                    req.append(w_c)
                if need_b:
                    req.append(b_c)
                if req:
                    grads = torch.autograd.grad(loss_c, req, retain_graph=False, create_graph=False)
                    gi = 0
                    if need_h:
                        grad_h[c0:c1] = grads[gi].to(hidden.dtype)
                        gi += 1
                    if need_w:
                        grad_w.add_(grads[gi])
                        gi += 1
                    if need_b:
                        grad_b.add_(grads[gi])

        ctx.save_for_backward(
            grad_h if grad_h is not None else torch.empty(0),
            grad_w.to(weight.dtype) if grad_w is not None else torch.empty(0),
            grad_b.to(bias.dtype) if grad_b is not None else torch.empty(0),
        )
        ctx.flags = (need_h, need_w, need_b)
        dev = hidden.device
        return (
            torch.tensor(tot_loss, dtype=torch.float32, device=dev),
            torch.tensor(tot_div, dtype=torch.float32, device=dev),
            torch.tensor(tot_ce, dtype=torch.float32, device=dev),
        )

    @staticmethod
    def backward(ctx, grad_loss, _grad_div, _grad_ce):
        gh, gw, gb = ctx.saved_tensors
        need_h, need_w, need_b = ctx.flags
        scale = grad_loss.float()
        out_h = (gh * scale.to(gh.dtype)) if need_h else None
        out_w = (gw * scale.to(gw.dtype)) if need_w else None
        out_b = (gb * scale.to(gb.dtype)) if need_b else None
        return out_h, out_w, out_b, None, None, None, None, None, None, None, None, None, None


def chunked_lm_head_topk_loss(
    hidden_flat: torch.Tensor,
    lm_head_weight: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_logp_t: torch.Tensor,
    *,
    targets: torch.Tensor | None = None,
    lm_head_bias: torch.Tensor | None = None,
    ce_weight: float = 0.0,
    loss_type: str = "kl",
    temperature: float = 1.0,
    jsd_beta: float = 0.5,
    skew_alpha: float = 0.1,
    chunk_size: int = 1024,
    logit_softcap: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused chunked `lm_head` projection + Top-K divergence (+ optional CE) without materializing `[N, V]` logits.

    Returns `(total_loss, div_loss_detached, ce_loss_detached)`.
    """
    return _ChunkedLMHeadTopKLossFn.apply(
        hidden_flat, lm_head_weight, lm_head_bias,
        topk_idx, topk_logp_t, targets,
        float(ce_weight), str(loss_type), float(temperature),
        float(jsd_beta), float(skew_alpha), int(max(1, chunk_size)),
        float(logit_softcap),
    )


def get_lm_head(model: nn.Module) -> nn.Linear | None:
    """Locate the output projection (`lm_head`) on standard HF CausalLM / ConditionalGeneration / synthetic models."""
    if hasattr(model, "lm_head") and isinstance(model.lm_head, nn.Linear):
        return model.lm_head
    if hasattr(model, "get_output_embeddings"):
        out_emb = model.get_output_embeddings()
        if isinstance(out_emb, nn.Linear):
            return out_emb
    return None


def forward_final_hidden_states(model: nn.Module, input_ids: torch.Tensor) -> torch.Tensor | None:
    """Run the transformer backbone WITHOUT `lm_head` to obtain normalized final hidden states `[B, T, H]`.

    Returns `None` if the model does not expose a standard backbone (caller falls back to `model(input_ids).logits`).
    """
    # SyntheticMoEModel & HF CausalLM/ConditionalGeneration models
    if hasattr(model, "forward_hidden") and callable(model.forward_hidden):
        return model.forward_hidden(input_ids)
    backbone = None
    if hasattr(model, "model"):
        if hasattr(model.model, "language_model"):
            backbone = model.model.language_model
        else:
            backbone = model.model
    if backbone is None:
        return None
    # Check if backbone is callable directly (HF PreTrainedModel.model / language_model)
    if type(backbone) is not nn.Module:
        out = backbone(input_ids=input_ids, use_cache=False)
        return out[0] if isinstance(out, tuple) else out.last_hidden_state
    # SyntheticMoEModel stores plain nn.Module with embed_tokens + layers + norm
    if hasattr(backbone, "embed_tokens") and hasattr(backbone, "layers") and hasattr(backbone, "norm"):
        x = backbone.embed_tokens(input_ids)
        for layer in backbone.layers:
            x = layer(x)
        return backbone.norm(x)
    return None
