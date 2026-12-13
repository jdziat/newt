"""Pure PyTorch (CPU, float32) stand-ins for the DeepSeek-V4-Flash-0731 reference ops.

Source of truth: HF deepseek-ai/DeepSeek-V4-Flash-0731 inference/model.py ("model.py") and
inference/kernel.py ("kernel.py"), downloaded by fetch_config.py into tests/deepseek4/hf/.
Line ranges cited below refer to those files as downloaded on 2026-11-20.
The tilelang kernels (sparse_attn, hc_split_sinkhorn, fp4/fp8 gemm) are re-implemented
from their loop bodies; nothing from the reference is imported or executed.
"""
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

# model.py:/convert.py FP4_TABLE (convert.py lines 13-16): e2m1 nibble -> value. Code 8 is -0.0.
FP4_TABLE = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                          -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float32)


def hc_split_sinkhorn(mixes: torch.Tensor, hc_mult: int = 4, iters: int = 20, eps: float = 1e-6,
                      hc_scale: Optional[torch.Tensor] = None,
                      hc_base: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """kernel.py:371-439 (hc_split_sinkhorn_kernel). mixes [..., (2+hc)*hc] -> pre [...,hc], post [...,hc], comb [...,hc,hc].

    hc_scale [3] and hc_base [(2+hc)*hc] are extra inputs of the real kernel (kernel.py:378-385); the brief's
    signature omits them, so they are optional keywords here (default scale=1, base=0).
    """
    hc = hc_mult
    mix_hc = (2 + hc) * hc
    mixes = mixes.float()
    if hc_scale is None:
        hc_scale = torch.ones(3)
    if hc_base is None:
        hc_base = torch.zeros(mix_hc)
    hc_scale = hc_scale.float()
    hc_base = hc_base.float()
    # kernel.py:391-396
    pre = torch.sigmoid(mixes[..., :hc] * hc_scale[0] + hc_base[:hc]) + eps
    post = 2 * torch.sigmoid(mixes[..., hc:2 * hc] * hc_scale[1] + hc_base[hc:2 * hc])
    comb = mixes[..., 2 * hc:].reshape(*mixes.shape[:-1], hc, hc) * hc_scale[2] + hc_base[2 * hc:].view(hc, hc)
    # kernel.py:402-413: row softmax + eps, then one column normalisation
    comb = comb.softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    # kernel.py:415-423: iters-1 further (row, column) normalisation rounds
    for _ in range(iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb


SPARSE_CHUNK = 512   # queries per step of sparse_attn (a no-op for sequences up to 512)


def sparse_attn(q: torch.Tensor, kv: torch.Tensor, window_idx: torch.Tensor, topk_idx: torch.Tensor,
                sink: torch.Tensor, scale: float) -> torch.Tensor:
    """kernel.py:276-368 (sparse_attn_kernel). q [b,s,h,d], kv [b,n,d] (one shared KV head),
    window_idx [b,s,w] and topk_idx [b,s,k] int (-1 = skip), sink [h]. Returns [b,s,h,d].

    The caller concatenates window and compressed top-k indices (model.py:520), so they are
    concatenated here. softmax runs over the gathered keys plus one extra sink logit per head
    (kernel.py:340-342: sum_exp += exp(sink - max)); the sink adds no value vector.
    """
    q, kv, sink = q.float(), kv.float(), sink.float()
    if q.size(1) > SPARSE_CHUNK:   # queries are independent: a long prompt would gather [s, k, d] keys at once (6 GB at 4608 x 640 x 512)
        return torch.cat([sparse_attn(q[:, a:a + SPARSE_CHUNK], kv, window_idx[:, a:a + SPARSE_CHUNK], topk_idx[:, a:a + SPARSE_CHUNK], sink, scale)
                          for a in range(0, q.size(1), SPARSE_CHUNK)], dim=1)
    idx = torch.cat([window_idx, topk_idx], dim=-1).long()  # model.py:520
    valid = idx != -1
    b, s, h, d = q.shape
    safe = idx.clamp(min=0)
    gathered = torch.gather(kv.unsqueeze(1).expand(b, s, kv.size(1), d), 2, safe.unsqueeze(-1).expand(b, s, idx.size(-1), d))
    gathered = gathered * valid.unsqueeze(-1)  # kernel.py:322 zero-fills invalid rows
    sc = torch.einsum("bshd,bskd->bshk", q, gathered) * scale
    sc = sc.masked_fill(~valid.unsqueeze(2), float("-inf"))  # kernel.py:324
    m = torch.maximum(sc.amax(-1), sink.view(1, 1, h)).unsqueeze(-1)  # running max covers keys; sink joins the sum
    p = torch.exp(sc - m)
    denom = p.sum(-1, keepdim=True) + torch.exp(sink.view(1, 1, h, 1) - m)
    return torch.einsum("bshk,bskd->bshd", p / denom, gathered)


def compressor(x: torch.Tensor, wkv: torch.Tensor, wgate: torch.Tensor, ape: torch.Tensor,
               ratio: int, overlap: bool) -> torch.Tensor:
    """model.py:285-383 prefill path (start_pos == 0), before norm/rope/quant. Returns pooled kv [b, s//ratio, d].

    x [b,s,dim]; wkv/wgate [coff*d, dim] (coff = 2 if overlap else 1); ape [ratio, coff*d].
    Trailing s % ratio tokens are dropped (model.py:333-342 stash them in decode state).
    overlap (ratio 4): first d channels of block i-1 and last d channels of block i are pooled together
    under one softmax over 2*ratio rows; block 0 sees zeros/-inf for the previous half (model.py:313-320).
    """
    x = x.float()
    b, s, _ = x.shape
    kv = x @ wkv.float().T  # model.py:329
    score = x @ wgate.float().T  # model.py:330
    cutoff = s - s % ratio  # model.py:334
    kv = kv[:, :cutoff].unflatten(1, (-1, ratio))  # model.py:343
    score = score[:, :cutoff].unflatten(1, (-1, ratio)) + ape.float()  # model.py:344
    if overlap:  # model.py:345-347 via overlap_transform (313-320)
        d = kv.size(-1) // 2

        def ot(t, value):
            bb, ss, r, _ = t.shape
            out = t.new_full((bb, ss, 2 * r, d), value)
            out[:, :, r:] = t[:, :, :, d:]
            out[:, 1:, :r] = t[:, :-1, :, :d]
            return out
        kv = ot(kv, 0.0)
        score = ot(score, float("-inf"))
    return (kv * score.softmax(dim=2)).sum(dim=2)  # model.py:348


def indexer_scores(q: torch.Tensor, k: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """model.py:426-427. q [b,s,h,d], k [b,t,d], w [b,s,h] (already scaled by softmax_scale * h**-0.5, model.py:424).
    scores[b,s,t] = sum_h relu(q.k) * w. Hadamard rotation and fp4 simulation of q/k (model.py:420-422) are not applied here."""
    s = torch.einsum("bshd,btd->bsht", q.float(), k.float())
    return (s.relu() * w.float().unsqueeze(-1)).sum(dim=2)


def moe_gate(x: torch.Tensor, w: torch.Tensor, bias: Optional[torch.Tensor], scoring: str, route_scale: float,
             topk: int, tid2eid: Optional[torch.Tensor] = None, tok: Optional[torch.Tensor] = None):
    """model.py:569-589 (Gate.forward). x [n,dim], w [E,dim]. Returns (weights [n,topk], indices [n,topk]).
    bias shifts selection only (model.py:577-580); hash layers take indices from tid2eid[tok] (582);
    non-softmax scoring renormalises the selected weights (586-587) then multiplies route_scale (588)."""
    scores = x.float() @ w.float().T
    if scoring == "softmax":
        scores = scores.softmax(-1)
    elif scoring == "sigmoid":
        scores = scores.sigmoid()
    else:  # sqrtsoftplus, model.py:576
        scores = F.softplus(scores).sqrt()
    original = scores
    if bias is not None:
        scores = scores + bias.float()
    if tid2eid is not None:
        indices = tid2eid[tok].long()
    else:
        indices = scores.topk(topk, dim=-1)[1]
    weights = original.gather(1, indices)
    if scoring != "softmax":
        weights = weights / weights.sum(dim=-1, keepdim=True)
    return weights * route_scale, indices


def dequant_fp4(packed: torch.Tensor, scales: torch.Tensor, block: int = 32,
                scale_is_ue8m0: bool = False) -> torch.Tensor:
    """Linear fp4 weight layout (model.py:137-143, convert.py:34-37): packed [out, in/2] bytes, low nibble = element 2k,
    high nibble = element 2k+1, e2m1 values from FP4_TABLE; one scale per `block` (32) elements along K, scales [out, in/block].
    scale_is_ue8m0: scales are raw e8m0 bytes, value 2**(byte-127)."""
    u = packed.view(torch.uint8) if packed.dtype == torch.int8 else packed
    lo, hi = u & 0x0F, (u >> 4) & 0x0F
    vals = torch.stack([FP4_TABLE[lo.long()], FP4_TABLE[hi.long()]], dim=-1).flatten(-2)
    sc = scales
    if hasattr(torch, "float8_e8m0fnu") and sc.dtype == torch.float8_e8m0fnu:
        sc = sc.float()  # the dtype already decodes to 2**(byte-127)
    elif scale_is_ue8m0:
        sc = torch.pow(2.0, sc.to(torch.int32).float() - 127.0)
    return vals * sc.float().repeat_interleave(block, dim=-1)


def dequant_fp8(w: torch.Tensor, scale_blocks: torch.Tensor, block: int = 128) -> torch.Tensor:
    """Linear fp8 weight layout (model.py:144-148): w [out, in] (e4m3 values, already cast to float), scale
    [ceil(out/block), ceil(in/block)]; each block x block tile is multiplied by its scale."""
    out, inn = w.shape
    sc = scale_blocks.float().repeat_interleave(block, 0).repeat_interleave(block, 1)[:out, :inn]
    return w.float() * sc
