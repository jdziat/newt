"""Layer-level float32 references for DeepSeek-V4-Flash-0731 (built on tests/deepseek4/ref_ops.py).

Source of truth: HF inference/model.py "Attention.forward" (lines 490-548), RMSNorm (189-202), precompute_freqs_cis /
apply_rotary_emb (205-250), get_window_topk_idxs (260-271) and kernel.py act_quant_kernel (inplace branch). Read as text only.
"""
import math
import torch

from ref_ops import sparse_attn  # run with the tests/deepseek4 directory first on sys.path (the fixture generator does that)

FP8_MAX = 448.0

# Activation rounding the C++ CPU matmul applies in front of a quantized weight (Q8_0: blocks of 32 along K; F16: half). None = exact
# (every earlier fixture). ref_model installs it; `_act(t, w)` is called on the INPUT of every weight multiplication, w being the weight tensor
# object (the hook looks up its storage type by identity).
ACT_HOOK = None


def _act(t, w):
    return t if ACT_HOOK is None else ACT_HOOK(t, w)


def rms_norm(x, weight, eps):
    """model.py:197-202 (float32)."""
    x = x.float()
    return weight.float() * (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps))


def rope_freqs(rd, seqlen, base, dtype=torch.float32):
    """model.py:205-235 with original_seq_len == 0 (no YaRN): complex exponentials [seqlen, rd/2]."""
    freqs = 1.0 / (base ** (torch.arange(0, rd, 2, dtype=dtype) / rd))
    t = torch.arange(seqlen, dtype=dtype)
    f = torch.outer(t, freqs)
    return torch.polar(torch.ones_like(f), f)


def apply_rope(x, freqs_cis, inverse=False):
    """model.py:238-250, out of place. x [..., s, (h,) d]; adjacent pairs (2i, 2i+1) are the complex pairs."""
    xc = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)).contiguous())
    if inverse:
        freqs_cis = freqs_cis.conj()
    if xc.ndim == 3:   # [b, s, d/2]
        fc = freqs_cis.view(1, xc.size(1), xc.size(-1))
    else:              # [b, s, h, d/2]
        fc = freqs_cis.view(1, xc.size(1), 1, xc.size(-1))
    return torch.view_as_real(xc * fc).flatten(-2)


def _pow2_ceil_f32(x):
    """kernel.py:25-37 fast_round_scale: 2^ceil(log2(x)) from the float32 bits (x a normal float32 >= 2^-126), exactly what the kernel computes."""
    bits = x.to(torch.float32).contiguous().view(torch.int32)
    k = ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    return ((k + 127) << 23).view(torch.float32)


def _block_amax(xb, floor):
    """per-block max(|x|) over the FINITE elements (the policy of ggml_dsv4_actq: a NaN / Inf neither poisons nor sets the scale), at least `floor`"""
    a = xb.abs()
    return torch.where(torch.isfinite(a), a, torch.zeros_like(a)).amax(-1, keepdim=True).clamp(min=floor)


def act_quant_sim(x, block=64, round_scale=True):
    """kernel.py:41-102 act_quant_kernel, inplace=True branch, in float32 exactly as the kernel computes it. Per block of `block` values along the last dim:
    amax = max(amax, 1e-4); s = amax * fp8_max_inv (float32 1/448); round_scale: s = fast_round_scale (2^ceil(log2 s) from the bits, kernel.py:30-37);
    y = e4m3(clamp(x / s, -448, 448)) * s. e4m3 rounding via torch.float8_e4m3fn (round to nearest even).
    The kernel rounds the scale when scale_fmt is not None. model.py:20 defaults scale_fmt to None, but Transformer.__init__ (model.py:885)
    overrides it with args.scale_fmt, which is "ue8m0" by default (model.py:41) and in hf/config.json:40, so the real runtime uses
    round_scale=True (the default here); round_scale=False is the non-rounded variant, kept only for comparison.
    The kernel reads bf16 and writes bf16; those in/out roundings are not modelled. Non-finite elements pass through (policy of ggml_dsv4_actq)."""
    shp = x.shape
    if shp[-1] % block:
        block = math.gcd(shp[-1], block)   # a tiny test model whose non-rope width is not a multiple of 64 (the real 448 = 7 x 64 is)
    xb = x.float().reshape(-1, shp[-1] // block, block)
    s = _block_amax(xb, 1e-4) * torch.tensor(1.0 / FP8_MAX, dtype=torch.float32)
    if round_scale:
        s = _pow2_ceil_f32(s)
    fin = torch.isfinite(xb)
    q = (torch.where(fin, xb, torch.zeros_like(xb)) / s).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).float()
    q = torch.copysign(q, xb)   # a negative zero stays negative
    return torch.where(fin, q * s, xb).reshape(shp)


def window_topk_idxs(win, seqlen, start_pos):
    """model.py:260-271 (single batch), -1 = invalid."""
    import torch.nn.functional as F
    if start_pos >= win - 1:
        sp = start_pos % win
        m = torch.cat([torch.arange(sp + 1, win), torch.arange(0, sp + 1)], dim=0)
    elif start_pos > 0:
        m = F.pad(torch.arange(start_pos + 1), (0, win - start_pos - 1), value=-1)
    else:
        base = torch.arange(seqlen).unsqueeze(1)
        m = (base - win + 1).clamp(0) + torch.arange(min(seqlen, win))
        m = torch.where(m > base, -1, m)
    return m.int().unsqueeze(0)  # [1, (s,) w] -> expand later


def ref_attn_ratio0(x, weights, cfg, start_pos, state, fp8_sim_kv=False, fp8_round_scale=True):
    """Attention.forward for a ratio-0 layer, batch 1. x [1, s, dim].

    weights: wq_a [q_lora, dim], q_norm [q_lora], wq_b [n_head*hd, q_lora], wkv [hd, dim], kv_norm [hd], attn_sink [n_head],
             wo_a [o_groups*o_lora, n_head*hd/o_groups], wo_b [dim, o_groups*o_lora]   (torch [out, in] layout)
    cfg:     dim n_head head_dim rope_dim q_lora o_groups o_lora window eps rope_theta
    state:   dict, holds the ring "kv_cache" [window, hd]; created on the first call. The reference only supports start_pos == 0
             prefill (any seqlen) and single-token decode (seqlen == 1, start_pos > 0), like model.py.
    """
    n_head, hd, rd, win, eps = cfg["n_head"], cfg["head_dim"], cfg["rope_dim"], cfg["window"], cfg["eps"]
    bsz, seqlen, _ = x.shape
    assert bsz == 1
    assert start_pos == 0 or seqlen == 1, "reference: prefill only at start_pos 0, decode is 1 token"
    if "kv_cache" not in state:
        state["kv_cache"] = torch.zeros(1, win, hd)
    freqs = rope_freqs(rd, start_pos + seqlen, cfg["rope_theta"])[start_pos:start_pos + seqlen]
    x = x.float()
    lin = lambda t, w: _act(t, w) @ w.float().T
    # q (model.py:502-505)
    q = rms_norm(lin(x, weights["wq_a"]), weights["q_norm"], eps)
    q = lin(q, weights["wq_b"]).unflatten(-1, (n_head, hd))
    q = q * torch.rsqrt(q.square().mean(-1, keepdim=True) + eps)
    q = torch.cat([q[..., :-rd], apply_rope(q[..., -rd:], freqs)], dim=-1)
    # kv (model.py:508-512)
    kv = rms_norm(lin(x, weights["wkv"]), weights["kv_norm"], eps)
    kv = torch.cat([kv[..., :-rd], apply_rope(kv[..., -rd:], freqs)], dim=-1)
    if fp8_sim_kv:
        kv = torch.cat([act_quant_sim(kv[..., :-rd], 64, fp8_round_scale), kv[..., -rd:]], dim=-1)
    topk = window_topk_idxs(win, seqlen, start_pos).expand(1, -1, -1) if start_pos > 0 else window_topk_idxs(win, seqlen, 0)
    topk = topk.reshape(1, seqlen, -1)
    empty = torch.zeros(1, seqlen, 0, dtype=torch.int32)
    scale = hd ** -0.5
    if start_pos == 0:  # model.py:523-533
        if seqlen <= win:
            state["kv_cache"][:, :seqlen] = kv
        else:
            cutoff = seqlen % win
            state["kv_cache"][:, cutoff:win], state["kv_cache"][:, :cutoff] = kv[:, -win:].split([win - cutoff, cutoff], dim=1)
        o = sparse_attn(q, kv, topk, empty, weights["attn_sink"], scale)
    else:               # model.py:534-538
        state["kv_cache"][:, start_pos % win] = kv.squeeze(1)
        o = sparse_attn(q, state["kv_cache"], topk, empty, weights["attn_sink"], scale)
    o = torch.cat([o[..., :-rd], apply_rope(o[..., -rd:], freqs, inverse=True)], dim=-1)
    # o (model.py:541-547)
    G = cfg["o_groups"]
    o = o.reshape(bsz, seqlen, G, -1)
    wo_a = weights["wo_a"].float().view(G, cfg["o_lora"], -1)
    o = torch.einsum("bsgd,grd->bsgr", _act(o, weights["wo_a"]), wo_a)
    return lin(o.flatten(2), weights["wo_b"])


def ref_attn_ratio0_f64(x, weights, cfg, start_pos, state, fp8_sim_kv=False):
    """The same computation in float64 (measures the float32 reference gap used for the C++ test tolerance). No fp8 sim."""
    assert not fp8_sim_kv
    return ref_attn_ratio0_generic(x.double(), {k: v.double() for k, v in weights.items()}, cfg, start_pos, state)


def _sparse_attn_f64(q, kv, window_idx, topk_idx, sink, scale):
    if q.size(1) > ref_ops.SPARSE_CHUNK:
        return torch.cat([_sparse_attn_f64(q[:, a:a + ref_ops.SPARSE_CHUNK], kv, window_idx[:, a:a + ref_ops.SPARSE_CHUNK], topk_idx[:, a:a + ref_ops.SPARSE_CHUNK],
                                           sink, scale) for a in range(0, q.size(1), ref_ops.SPARSE_CHUNK)], dim=1)
    idx = torch.cat([window_idx, topk_idx], dim=-1).long()
    valid = idx != -1
    b, s, h, d = q.shape
    safe = idx.clamp(min=0)
    g = torch.gather(kv.unsqueeze(1).expand(b, s, kv.size(1), d), 2, safe.unsqueeze(-1).expand(b, s, idx.size(-1), d)) * valid.unsqueeze(-1)
    sc = torch.einsum("bshd,bskd->bshk", q, g) * scale
    sc = sc.masked_fill(~valid.unsqueeze(2), float("-inf"))
    m = torch.maximum(sc.amax(-1), sink.view(1, 1, h)).unsqueeze(-1)
    p = torch.exp(sc - m)
    denom = p.sum(-1, keepdim=True) + torch.exp(sink.view(1, 1, h, 1) - m)
    return torch.einsum("bshk,bskd->bshd", p / denom, g)


def ref_attn_ratio0_generic(x, weights, cfg, start_pos, state, fp8_sim_kv=False):
    """float64 clone of ref_attn_ratio0 (same steps, no .float() casts)."""
    n_head, hd, rd, win, eps = cfg["n_head"], cfg["head_dim"], cfg["rope_dim"], cfg["window"], cfg["eps"]
    bsz, seqlen, _ = x.shape
    if "kv_cache" not in state:
        state["kv_cache"] = torch.zeros(1, win, hd, dtype=torch.float64)
    base = cfg["rope_theta"]
    fr = 1.0 / (base ** (torch.arange(0, rd, 2, dtype=torch.float64) / rd))
    freqs = torch.polar(torch.ones(start_pos + seqlen, rd // 2, dtype=torch.float64),
                        torch.outer(torch.arange(start_pos + seqlen, dtype=torch.float64), fr))[start_pos:start_pos + seqlen]

    def rope(t, inv=False):
        xc = torch.view_as_complex(t.unflatten(-1, (-1, 2)).contiguous())
        f = freqs.conj() if inv else freqs
        f = f.view(1, xc.size(1), xc.size(-1)) if xc.ndim == 3 else f.view(1, xc.size(1), 1, xc.size(-1))
        return torch.view_as_real(xc * f).flatten(-2)

    def rn(t, w):
        return w * (t * torch.rsqrt(t.square().mean(-1, keepdim=True) + eps))

    q = rn(_act(x, weights["wq_a"]) @ weights["wq_a"].T, weights["q_norm"])
    q = (_act(q, weights["wq_b"]) @ weights["wq_b"].T).unflatten(-1, (n_head, hd))
    q = q * torch.rsqrt(q.square().mean(-1, keepdim=True) + eps)
    q = torch.cat([q[..., :-rd], rope(q[..., -rd:])], dim=-1)
    kv = rn(_act(x, weights["wkv"]) @ weights["wkv"].T, weights["kv_norm"])
    kv = torch.cat([kv[..., :-rd], rope(kv[..., -rd:])], dim=-1)
    if fp8_sim_kv:   # the kernel works in float32: the float64 clone rounds its input to float32 there, like the real runtime reads bf16
        kv = torch.cat([act_quant_sim(kv[..., :-rd], 64).to(kv.dtype), kv[..., -rd:]], dim=-1)
    topk = window_topk_idxs(win, seqlen, start_pos).expand(1, -1, -1).reshape(1, seqlen, -1) if start_pos > 0 else window_topk_idxs(win, seqlen, 0).reshape(1, seqlen, -1)
    empty = torch.zeros(1, seqlen, 0, dtype=torch.int32)
    scale = hd ** -0.5
    if start_pos == 0:
        if seqlen <= win:
            state["kv_cache"][:, :seqlen] = kv
        else:
            cutoff = seqlen % win
            state["kv_cache"][:, cutoff:win], state["kv_cache"][:, :cutoff] = kv[:, -win:].split([win - cutoff, cutoff], dim=1)
        o = _sparse_attn_f64(q, kv, topk, empty, weights["attn_sink"], scale)
    else:
        state["kv_cache"][:, start_pos % win] = kv.squeeze(1)
        o = _sparse_attn_f64(q, state["kv_cache"], topk, empty, weights["attn_sink"], scale)
    o = torch.cat([o[..., :-rd], rope(o[..., -rd:], True)], dim=-1)
    G = cfg["o_groups"]
    o = o.reshape(bsz, seqlen, G, -1)
    o = torch.einsum("bsgd,grd->bsgr", _act(o, weights["wo_a"]), weights["wo_a"].view(G, cfg["o_lora"], -1))
    return _act(o.flatten(2), weights["wo_b"]) @ weights["wo_b"].T


# ======================================================================================================================================
# Compressed layers (ratio 4 and ratio 128): Compressor, Indexer, Attention.forward for compress_ratio > 0.
# Source: HF inference/model.py Compressor (285-383), Indexer (386-439), Attention.forward (490-548), get_compress_topk_idxs (275-282),
# rotate_activation (253-257), precompute_freqs_cis (205-235). Everything below is dtype generic (float32 reference, float64 for the
# tolerance measurement): the dtype of x decides. Batch 1. FP8 simulation of the KV non-rope dims stays OFF (task 6 ruling); the indexer's
# fp4 simulation is OFF by default (`fp4=True` turns it on, used only to measure its effect on the selected top-k set).
#
# Like model.py this reference supports prefill at start_pos 0 (any seqlen, including seqlen < ratio) and 1-token decode. A multi-token
# chunk at start_pos > 0 is not defined by model.py; the C++ test checks that ANY chunking of the prefill gives the reference output.
# ======================================================================================================================================
import math


def freqs_cis_table(rd, seqlen, base, yarn=None, dtype=torch.float32):
    """model.py:205-235. yarn: None or dict(orig, factor, beta_fast, beta_slow); applied only when orig > 0."""
    def corr_dim(n_rot):
        return rd * math.log(yarn["orig"] / (n_rot * 2 * math.pi)) / (2 * math.log(base))
    freqs = 1.0 / (base ** (torch.arange(0, rd, 2, dtype=dtype) / rd))
    if yarn is not None and yarn["orig"] > 0:
        low = max(math.floor(corr_dim(yarn["beta_fast"])), 0)
        high = min(math.ceil(corr_dim(yarn["beta_slow"])), rd - 1)
        mx = high + 0.001 if low == high else high
        ramp = torch.clamp((torch.arange(rd // 2, dtype=dtype) - low) / (mx - low), 0, 1)
        smooth = 1 - ramp
        freqs = freqs / yarn["factor"] * (1 - smooth) + freqs * smooth
    f = torch.outer(torch.arange(seqlen, dtype=dtype), freqs)
    return torch.polar(torch.ones_like(f), f)


def _rn(x, w, eps):
    return w * (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps))


def _rope(x, fc, inverse=False):
    """model.py:238-250 out of place, dtype generic. x [1, s, (h,) d]; fc [s, d/2]."""
    xc = torch.view_as_complex(x.unflatten(-1, (-1, 2)).contiguous())
    if inverse:
        fc = fc.conj()
    fc = fc.view(1, xc.size(1), xc.size(-1)) if xc.ndim == 3 else fc.view(1, xc.size(1), 1, xc.size(-1))
    return torch.view_as_real(xc * fc).flatten(-2)


def _rope_tail(x, fc, rd, inverse=False):
    return torch.cat([x[..., :-rd], _rope(x[..., -rd:], fc, inverse)], dim=-1)


def hadamard_matrix(n, dtype=torch.float32):
    """Sylvester (natural order) Hadamard matrix, H_2n = [[H, H], [H, -H]] (the fast_hadamard_transform / scipy.linalg.hadamard order)."""
    assert n & (n - 1) == 0
    h = torch.ones(1, 1, dtype=dtype)
    while h.size(0) < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h


def rotate_activation(x):
    """model.py:253-257: hadamard_transform(x, scale = d ** -0.5) over the last dim (an orthogonal transform: dot products are unchanged)."""
    return x @ hadamard_matrix(x.size(-1), x.dtype) * (x.size(-1) ** -0.5)


_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


def fp4_sim(x, block=32):
    """kernel.py:105-165 fp4_quant_kernel (inplace branch), float32: per 32-block, amax = max(amax, 6*2**-126); s = fast_round_scale(amax * (1/6 as float32));
    y = e2m1(clamp(x / s, +-6)) * s, e2m1 rounding to nearest with ties to the even code. Non-finite elements pass through (policy of ggml_dsv4_actq)."""
    shp = x.shape
    xb = x.reshape(-1, shp[-1] // block, block).float()
    s = _pow2_ceil_f32(_block_amax(xb, 6 * 2.0 ** -126) * torch.tensor(1.0 / 6.0, dtype=torch.float32))
    fin = torch.isfinite(xb)
    v = (torch.where(fin, xb, torch.zeros_like(xb)) / s).clamp(-6.0, 6.0)
    a = v.abs()
    thr = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32)
    up_on_tie = torch.tensor([False, True, False, True, False, True, False])
    code = ((a.unsqueeze(-1) > thr).sum(-1) + ((a.unsqueeze(-1) == thr) & up_on_tie).sum(-1)).long()
    q = torch.copysign(_E2M1[code], v)
    return torch.where(fin, q * s, xb).reshape(shp).to(x.dtype)


class RefCompressor:
    """model.py:285-383 including the decode-time incremental state (kv_state / score_state)."""

    def __init__(self, w, ratio, d, rd, eps, freqs, rotate, dt, n_max, fp4=False, fp8=False):
        self.w, self.ratio, self.d, self.rd, self.eps, self.freqs, self.rotate, self.fp4 = w, ratio, d, rd, eps, freqs, rotate, fp4
        self.fp8 = fp8   # model.py:371-372: the non-indexer compressor output gets the fp8 simulation of its non-rope dims
        self.overlap = ratio == 4
        coff = 1 + self.overlap
        self.kv_state = torch.zeros(1, coff * ratio, coff * d, dtype=dt)
        self.score_state = torch.full((1, coff * ratio, coff * d), float("-inf"), dtype=dt)
        self.kv_cache = torch.zeros(1, n_max, d, dtype=dt)

    def overlap_transform(self, t, value=0):
        b, s, _, _ = t.size()
        ratio, d = self.ratio, self.d
        new = t.new_full((b, s, 2 * ratio, d), value)
        new[:, :, ratio:] = t[:, :, :, d:]
        new[:, 1:, :ratio] = t[:, :-1, :, :d]
        return new

    def forward(self, x, start_pos):
        ratio, overlap, d, rd, w = self.ratio, self.overlap, self.d, self.rd, self.w
        bsz, seqlen, _ = x.size()
        kv = _act(x, w["wkv"]) @ w["wkv"].T
        score = _act(x, w["wgate"]) @ w["wgate"].T
        ape = w["ape"]
        if start_pos == 0:
            should_compress = seqlen >= ratio
            remainder = seqlen % ratio
            cutoff = seqlen - remainder
            offset = ratio if overlap else 0
            if overlap and cutoff >= ratio:
                self.kv_state[:bsz, :ratio] = kv[:, cutoff - ratio:cutoff]
                self.score_state[:bsz, :ratio] = score[:, cutoff - ratio:cutoff] + ape
            if remainder > 0:
                self.kv_state[:bsz, offset:offset + remainder] = kv[:, cutoff:]
                self.score_state[:bsz, offset:offset + remainder] = score[:, cutoff:] + ape[:remainder]
                kv, score = kv[:, :cutoff], score[:, :cutoff]
            if should_compress:
                kv = kv.unflatten(1, (-1, ratio))
                score = score.unflatten(1, (-1, ratio)) + ape
                if overlap:
                    kv = self.overlap_transform(kv, 0)
                    score = self.overlap_transform(score, float("-inf"))
                kv = (kv * score.softmax(dim=2)).sum(dim=2)
        else:
            should_compress = (start_pos + 1) % ratio == 0
            score = score + ape[start_pos % ratio]
            if overlap:
                self.kv_state[:bsz, ratio + start_pos % ratio] = kv.squeeze(1)
                self.score_state[:bsz, ratio + start_pos % ratio] = score.squeeze(1)
                if should_compress:
                    kv_state = torch.cat([self.kv_state[:bsz, :ratio, :d], self.kv_state[:bsz, ratio:, d:]], dim=1)
                    score_state = torch.cat([self.score_state[:bsz, :ratio, :d], self.score_state[:bsz, ratio:, d:]], dim=1)
                    kv = (kv_state * score_state.softmax(dim=1)).sum(dim=1, keepdim=True)
                    self.kv_state[:bsz, :ratio] = self.kv_state[:bsz, ratio:].clone()
                    self.score_state[:bsz, :ratio] = self.score_state[:bsz, ratio:].clone()
            else:
                self.kv_state[:bsz, start_pos % ratio] = kv.squeeze(1)
                self.score_state[:bsz, start_pos % ratio] = score.squeeze(1)
                if should_compress:
                    kv = (self.kv_state[:bsz] * self.score_state[:bsz].softmax(dim=1)).sum(dim=1, keepdim=True)
        if not should_compress:
            return None
        kv = _rn(kv, w["norm"], self.eps)
        fc = self.freqs[:cutoff:ratio] if start_pos == 0 else self.freqs[start_pos + 1 - ratio].unsqueeze(0)
        kv = _rope_tail(kv, fc, rd)
        if self.rotate:
            kv = rotate_activation(kv)
            if self.fp4:
                kv = fp4_sim(kv)
        elif self.fp8:
            kv = torch.cat([act_quant_sim(kv[..., :-rd], 64).to(kv.dtype), kv[..., -rd:]], dim=-1)
        if start_pos == 0:
            self.kv_cache[:bsz, :seqlen // ratio] = kv
        else:
            self.kv_cache[:bsz, start_pos // ratio] = kv.squeeze(1)
        return kv


class RefIndexer:
    """model.py:386-439 (world_size 1). Keeps the last masked score matrix in `last_score` for the tests."""

    def __init__(self, w, cfg, freqs, dt, n_max, fp4=False):
        self.w, self.cfg, self.freqs, self.fp4 = w, cfg, freqs, fp4
        self.comp = RefCompressor(w["comp"], 4, cfg["idx_dim"], cfg["rope_dim"], cfg["eps"], freqs, True, dt, n_max, fp4)
        self.last_score = None

    def forward(self, x, qr, start_pos, offset):
        c, w = self.cfg, self.w
        bsz, seqlen, _ = x.size()
        ratio, rd, nh, dh = 4, c["rope_dim"], c["idx_heads"], c["idx_dim"]
        end_pos = start_pos + seqlen
        q = (_act(qr, w["wq_b"]) @ w["wq_b"].T).unflatten(-1, (nh, dh))
        q = _rope_tail(q, self.freqs[start_pos:start_pos + seqlen], rd)
        q = rotate_activation(q)
        if self.fp4:
            q = fp4_sim(q)
        self.comp.forward(x, start_pos)
        weights = (_act(x, w["weights_proj"]) @ w["weights_proj"].T) * (dh ** -0.5 * nh ** -0.5)
        index_score = torch.einsum("bshd,btd->bsht", q, self.comp.kv_cache[:bsz, :end_pos // ratio])
        index_score = (index_score.relu() * weights.unsqueeze(-1)).sum(dim=2)
        if start_pos == 0:
            mask = torch.arange(seqlen // ratio).repeat(seqlen, 1) >= torch.arange(1, seqlen + 1).unsqueeze(1) // ratio
            index_score = index_score + torch.where(mask, float("-inf"), 0.0).to(index_score.dtype)
        self.last_score = index_score
        topk_idxs = index_score.topk(min(c["idx_topk"], end_pos // ratio), dim=-1)[1]
        self.last_topk = topk_idxs
        if start_pos == 0:
            mask = topk_idxs >= torch.arange(1, seqlen + 1).unsqueeze(1) // ratio
            topk_idxs = torch.where(mask, -1, topk_idxs + offset)
        else:
            topk_idxs = topk_idxs + offset
        return topk_idxs


def compress_topk_idxs(ratio, seqlen, start_pos, offset):
    """model.py:275-282 (single batch)."""
    if start_pos > 0:
        m = torch.arange(0, (start_pos + 1) // ratio) + offset
    else:
        m = torch.arange(seqlen // ratio).repeat(seqlen, 1)
        mask = m >= torch.arange(1, seqlen + 1).unsqueeze(1) // ratio
        m = torch.where(mask, -1, m + offset)
    return m.int().unsqueeze(0)


def _sparse_attn_generic(q, kv, window_idx, topk_idx, sink, scale):
    return _sparse_attn_f64(q, kv, window_idx, topk_idx, sink, scale)


def ref_attn_compressed(x, weights, cfg, start_pos, state, fp4=False, fp8_sim_kv=False):
    """Attention.forward for a compress_ratio 4 or 128 layer, batch 1. x [1, s, dim] (any float dtype).

    weights: the ratio-0 weights plus comp{wkv, wgate [coff*hd, dim], ape [ratio, coff*hd], norm [hd]} and, for ratio 4,
             idx{wq_b [idx_heads*idx_dim, q_lora], weights_proj [idx_heads, dim], comp{wkv, wgate [2*idx_dim, dim], ape [4, 2*idx_dim], norm [idx_dim]}}
    cfg:     ratio0 keys + ratio, rope_theta (= compress_rope_theta), yarn {orig, factor, beta_fast, beta_slow}, max_seq, idx_heads, idx_dim, idx_topk
    state:   dict carrying kv_cache [1, win + max_seq // ratio, hd], the Compressor and the Indexer.
    """
    n_head, hd, rd, win, eps, ratio = cfg["n_head"], cfg["head_dim"], cfg["rope_dim"], cfg["window"], cfg["eps"], cfg["ratio"]
    bsz, seqlen, _ = x.shape
    assert bsz == 1 and (start_pos == 0 or seqlen == 1)
    dt = x.dtype
    if "kv_cache" not in state:
        n_max = cfg["max_seq"] // ratio
        state["kv_cache"] = torch.zeros(1, win + n_max, hd, dtype=dt)
        state["freqs"] = freqs_cis_table(rd, cfg["max_seq"], cfg["rope_theta"], cfg.get("yarn"), dt)
        state["comp"] = RefCompressor(weights["comp"], ratio, hd, rd, eps, state["freqs"], False, dt, n_max, fp8=fp8_sim_kv)
        state["comp"].kv_cache = state["kv_cache"][:, win:]
        state["indexer"] = RefIndexer(weights["idx"], cfg, state["freqs"], dt, n_max, fp4) if ratio == 4 else None
    freqs = state["freqs"][start_pos:start_pos + seqlen]
    lin = lambda t, w: _act(t, w) @ w.T
    qr = q = _rn(lin(x, weights["wq_a"]), weights["q_norm"], eps)
    q = lin(q, weights["wq_b"]).unflatten(-1, (n_head, hd))
    q = q * torch.rsqrt(q.square().mean(-1, keepdim=True) + eps)
    q = _rope_tail(q, freqs, rd)
    kv = _rn(lin(x, weights["wkv"]), weights["kv_norm"], eps)
    kv = _rope_tail(kv, freqs, rd)
    if fp8_sim_kv:
        kv = torch.cat([act_quant_sim(kv[..., :-rd], 64).to(kv.dtype), kv[..., -rd:]], dim=-1)
    wtop = window_topk_idxs(win, seqlen, start_pos)
    wtop = wtop.expand(1, -1, -1).reshape(1, seqlen, -1) if start_pos > 0 else wtop.reshape(1, seqlen, -1)
    offset = kv.size(1) if start_pos == 0 else win
    if state["indexer"] is not None:
        ctop = state["indexer"].forward(x, qr, start_pos, offset).int()
    else:
        ctop = compress_topk_idxs(ratio, seqlen, start_pos, offset)
    ctop = ctop.reshape(1, seqlen, -1)
    scale = hd ** -0.5
    kvc = state["kv_cache"]
    if start_pos == 0:
        if seqlen <= win:
            kvc[:, :seqlen] = kv
        else:
            cutoff = seqlen % win
            kvc[:, cutoff:win], kvc[:, :cutoff] = kv[:, -win:].split([win - cutoff, cutoff], dim=1)
        kvx = kv
        kc = state["comp"].forward(x, start_pos)
        if kc is not None:
            kvx = torch.cat([kv, kc], dim=1)
    else:
        kvc[:, start_pos % win] = kv.squeeze(1)
        state["comp"].forward(x, start_pos)
        kvx = kvc
    sp = _sparse_attn_generic if dt == torch.float64 else sparse_attn
    o = sp(q, kvx, wtop, ctop, weights["attn_sink"], scale)
    o = _rope_tail(o, freqs, rd, inverse=True)
    G = cfg["o_groups"]
    o = o.reshape(bsz, seqlen, G, -1)
    o = torch.einsum("bsgd,grd->bsgr", _act(o, weights["wo_a"]), weights["wo_a"].view(G, cfg["o_lora"], -1))
    return lin(o.flatten(2), weights["wo_b"])


def ref_attn_ratio0_yarn(x, weights, cfg, n):
    """Window-only attention (prefill of n tokens from position 0) with the freqs table of cfg (compress theta + YaRN): what a compressed
    layer must reduce to while it holds no compressed entry. Float dtype of x."""
    n_head, hd, rd, win, eps = cfg["n_head"], cfg["head_dim"], cfg["rope_dim"], cfg["window"], cfg["eps"]
    freqs = freqs_cis_table(rd, n, cfg["rope_theta"], cfg.get("yarn"), x.dtype)
    lin = lambda t, w: t @ w.T
    q = _rn(lin(x, weights["wq_a"]), weights["q_norm"], eps)
    q = lin(q, weights["wq_b"]).unflatten(-1, (n_head, hd))
    q = _rope_tail(q * torch.rsqrt(q.square().mean(-1, keepdim=True) + eps), freqs, rd)
    kv = _rope_tail(_rn(lin(x, weights["wkv"]), weights["kv_norm"], eps), freqs, rd)
    wtop = window_topk_idxs(win, n, 0).reshape(1, n, -1)
    o = _rope_tail(_sparse_attn_generic(q, kv, wtop, torch.zeros(1, n, 0, dtype=torch.int32), weights["attn_sink"], hd ** -0.5), freqs, rd, True)
    G = cfg["o_groups"]
    o = torch.einsum("bsgd,grd->bsgr", o.reshape(1, n, G, -1), weights["wo_a"].view(G, cfg["o_lora"], -1))
    return lin(o.flatten(2), weights["wo_b"])


def compressed_stream(ref_fn, x, w, cfg, n_pre, n_dec, **kw):
    """prefill x[:n_pre] at start_pos 0, then one decode per remaining token. Returns (out [n_pre+n_dec, dim], state)."""
    st = {}
    outs = [ref_fn(x[None, :n_pre], w, cfg, 0, st, **kw)[0]]
    for t in range(n_pre, n_pre + n_dec):
        outs.append(ref_fn(x[None, t:t + 1], w, cfg, t, st, **kw)[0])
    return torch.cat(outs, 0), st


# ======================================================================================================================================
# Full model (Task 8): embed -> hc_mult copies -> N x Block -> hc_head -> norm -> head, from the tiny SAFETENSORS checkpoint (HF names).
# Source: HF inference/model.py Gate (551-589), Expert (592-612), MoE (614-649), Block (652-717), ParallelHead (719-745), Transformer (877-927).
#
# Quantization-aware: the C++ model is loaded from the GGUF the converter wrote, so every FP8 attention / shared-expert weight and the embedding /
# head are Q8_0 (F16 when the row length is not a multiple of 32), and the routed experts are MXFP4. The reference dequantizes the checkpoint with
# ref_ops (independently of the converter), then rounds the weights through the SAME gguf-py Q8_0 / F16 codec the converter uses, and models what
# ggml's CPU matmul does with the ACTIVATION: it is quantized to Q8_0 (blocks of 32 along K; F16 for an F16 weight) before the integer dot, so
# every quantized-weight multiplication reads round-trip activations (ACT_HOOK). MXFP4 values are exactly the dequantized fp4 * 2^k (no rounding).
# Deviations from model.py that do not change the math: the routing weight multiplies the expert OUTPUT (after w2, as the C++ graph does) instead
# of its input; sinkhorn / hc / gate are dtype generic so a float64 clone exists (tolerance measurement).
# ======================================================================================================================================
import json
import struct
from pathlib import Path

import torch.nn.functional as F

import ref_ops


def read_safetensors(path):
    raw = Path(path).read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + n])
    base = 8 + n
    out = {}
    for k, v in header.items():
        if k == "__metadata__":
            continue
        a, b = v["data_offsets"]
        buf = bytearray(raw[base + a:base + b])
        shape, dt = v["shape"], v["dtype"]
        if dt == "BF16":
            t = torch.frombuffer(buf, dtype=torch.bfloat16)
        elif dt == "F32":
            t = torch.frombuffer(buf, dtype=torch.float32)
        elif dt == "I32":
            t = torch.frombuffer(buf, dtype=torch.int32)
        elif dt == "I8":
            t = torch.frombuffer(buf, dtype=torch.int8)
        elif dt == "F8_E4M3":
            t = torch.frombuffer(buf, dtype=torch.float8_e4m3fn)
        elif dt == "F8_E8M0":
            t = torch.frombuffer(buf, dtype=torch.uint8)    # raw ue8m0 byte
        else:
            raise ValueError(dt)
        out[k] = (dt, t.reshape(shape))
    return out


def load_checkpoint(ckpt_dir):
    ck = {}
    for p in sorted(Path(ckpt_dir).glob("*.safetensors")):
        ck.update(read_safetensors(p))
    return ck


def _q8_round(w):
    """gguf-py Q8_0 round trip (the converter's codec) of a float32 [rows, cols] tensor."""
    import gguf
    a = gguf.quants.quantize(w.contiguous().numpy(), gguf.GGMLQuantizationType.Q8_0)
    return torch.from_numpy(gguf.quants.dequantize(a, gguf.GGMLQuantizationType.Q8_0).copy())


def q8_act(t):
    """quantize_row_q8_0: per 32 values d = amax / 127, q = round(x / d), value = q * fp16(d)."""
    shp = t.shape
    x = t.reshape(-1, shp[-1] // 32, 32)
    d = x.abs().amax(-1, keepdim=True) / 127
    idv = torch.where(d != 0, 1 / d, torch.zeros_like(d))
    return (torch.round(x * idv) * d.half().to(t.dtype)).reshape(shp)


def sinkhorn_generic(mixes, scale, base, hc, iters, eps):
    """ref_ops.hc_split_sinkhorn without its float32 casts."""
    pre = torch.sigmoid(mixes[..., :hc] * scale[0] + base[:hc]) + eps
    post = 2 * torch.sigmoid(mixes[..., hc:2 * hc] * scale[1] + base[hc:2 * hc])
    comb = mixes[..., 2 * hc:].reshape(*mixes.shape[:-1], hc, hc) * scale[2] + base[2 * hc:].view(hc, hc)
    comb = comb.softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb


def route_bias(ov, ck_bias):
    """The selection bias of a gate: the override when given (even if the checkpoint layer has no gate.bias), else the checkpoint's."""
    return ov["bias"] if "bias" in ov else ck_bias


def ref_gate(x, w, bias, tid2eid, tok, route_scale, topk):
    """model.py:569-589 (sqrtsoftplus), dtype generic. x [n, dim]. Returns (weights [n, topk], indices [n, topk], margin [n]).
    margin: per row, the gap between the last selected and the first rejected score relative to the largest score (inf for hash rows):
    how much numerical noise the choice survives."""
    scores = F.softplus(x @ w.T).sqrt()
    sel = scores + bias if bias is not None else scores
    indices = tid2eid[tok].long() if tid2eid is not None else sel.topk(topk, dim=-1)[1]
    weights = scores.gather(1, indices)
    weights = weights / weights.sum(dim=-1, keepdim=True)
    top2 = sel.topk(min(topk + 1, sel.size(-1)), dim=-1)[0]
    margin = (top2[:, topk - 1] - top2[:, topk]) / top2[:, 0].abs() if top2.size(-1) > topk else torch.full((x.size(0),), float("inf"), dtype=x.dtype)
    if tid2eid is not None:
        margin = torch.full_like(margin, float("inf"))
    ref_gate.last = dict(scores=scores, sel=sel)   # side channel for the per-layer diff driver (router score gaps)
    return weights * route_scale, indices, margin


def ref_expert(x, w1, w3, w2, limit, w=None):
    """model.py:592-612 with the routing weight after w2."""
    gate, up = _act(x, w1) @ w1.T, _act(x, w3) @ w3.T
    if limit > 0:
        up = torch.clamp(up, min=-limit, max=limit)
        gate = torch.clamp(gate, max=limit)
    y = _act(F.silu(gate) * up, w2) @ w2.T
    return y * w if w is not None else y


class LazyExperts:
    """Sequence of (w1, w3, w2) experts made on access; release() forgets the activation-kind registrations of a finished expert (kinds is keyed by id(),
    and a freed tensor's id can be reused by a different weight)."""

    def __init__(self, n, get, kinds):
        self.n, self.get, self.kinds = n, get, kinds

    def __len__(self):
        return self.n

    def __getitem__(self, e):
        return self.get(e)

    def release(self, t):
        for w in t:
            self.kinds.pop(id(w), None)


class RefModel:
    """Weights of the tiny checkpoint as the C++ graph sees them (dequantized + Q8_0 / F16 round trip), float32 or float64."""

    def __init__(self, ckpt_dir, dtype=torch.float32, quant="gguf", ck=None, stream_experts=False):
        """quant: "gguf"  = the GGUF of `--outtype q8_0` (Q8_0 / F16 weights, Q8_0 activations in front of them, MXFP4 experts);
                  "f32"   = the GGUF of `--outtype f32` (every dense weight F32: exact; only the MXFP4 experts quantize their activations);
                  "f16"   = the GGUF of `--outtype f16` (FP8-origin weights, embedding and head rounded to F16, F16 round trip of the activation in front of
                            them; small modules exact; MXFP4 experts as in "f32");
                  "none"  = nothing quantized (measures the quantization effect)."""
        assert quant in ("gguf", "f32", "f16", "none")
        self.ck = ck if ck is not None else load_checkpoint(ckpt_dir)   # ck: any mapping name -> (dtype, tensor) (real_layer_diff.LazyCkpt reads on demand)
        self.stream_experts = stream_experts   # do not cache dequantized experts (256 per layer): moe() dequantizes the routed ones one at a time
        self.in_noise = None                  # see forward()
        self.sims = (False, False)            # (fp8 KV simulation, fp4 indexer simulation) used by layer_forward / forward unless the call says otherwise
        self.expert_swap = None                # [(layer, e1, e2), ...]: swap w2 of the two experts of each pair (the corrupted reference of the RED half of real_layer_diff)
        self.cfg = json.loads((Path(ckpt_dir) / "config.json").read_text())
        self.dt, self.quant = dtype, quant
        self.kinds = {}
        self.cache = {}
        c = self.cfg
        self.n_layer = c["num_hidden_layers"]
        self.hc, self.dim = c["hc_mult"], c["hidden_size"]
        self.rs = c["rope_scaling"]

    # ---- weights
    def _t(self, name):
        return self.ck[name][1]

    def _plain(self, name):
        key = ("p", name)
        if key not in self.cache:
            self.cache[key] = self._t(name).float().to(self.dt)
        return self.cache[key]

    def _quantized(self, name, w32):
        """round-trip a [rows, cols] float32 weight like the converter (Q8_0, or F16 when cols % 32 != 0) and register its activation kind."""
        key = ("q", name)
        if key not in self.cache:
            if self.quant == "gguf":
                if w32.shape[1] % 32 == 0:
                    r, kind = _q8_round(w32), "q8"
                else:
                    r, kind = w32.half().float(), "f16"
            elif self.quant == "f16":
                r, kind = w32.half().float(), "f16"
            else:
                r, kind = w32, None
            r = r.to(self.dt)
            if kind:
                self.kinds[id(r)] = kind
            self.cache[key] = r
        return self.cache[key]

    def fp8(self, prefix):
        w = self._t(prefix + ".weight").float()
        sdt, s = self.ck[prefix + ".scale"]
        s = torch.pow(2.0, s.float() - 127.0) if sdt == "F8_E8M0" else s.float()
        return self._quantized(prefix, ref_ops.dequant_fp8(w, s))

    def fp4(self, prefix):
        key = ("e", prefix)
        if key not in self.cache:
            _, p = self.ck[prefix + ".weight"]
            _, s = self.ck[prefix + ".scale"]
            r = ref_ops.dequant_fp4(p, s, scale_is_ue8m0=True).to(self.dt)   # MXFP4 holds these values exactly
            if self.quant != "none":
                self.kinds[id(r)] = "q8"
            if self.stream_experts:
                return r
            self.cache[key] = r
        return self.cache[key]

    def release_layer(self, il):
        """drop every cached weight of layer il (streaming a checkpoint layer by layer keeps one layer's weights alive)"""
        tag = f"layers.{il}."
        for key in [k for k in self.cache if tag in k[1]]:
            self.kinds.pop(id(self.cache[key]), None)
            del self.cache[key]

    def embed(self):
        return self._quantized("embed", self._t("embed.weight").float())

    def head(self):
        return self._quantized("head", self._t("head.weight").float())

    def act_hook(self, t, w):
        k = self.kinds.get(id(w))
        if k is None:
            return t
        return t.half().to(t.dtype) if k == "f16" else q8_act(t)

    # ---- one layer's pieces
    def attn_weights(self, il, ratio):
        p = f"layers.{il}."
        w = dict(wq_a=self.fp8(p + "attn.wq_a"), q_norm=self._plain(p + "attn.q_norm.weight"), wq_b=self.fp8(p + "attn.wq_b"),
                 wkv=self.fp8(p + "attn.wkv"), kv_norm=self._plain(p + "attn.kv_norm.weight"), attn_sink=self._plain(p + "attn.attn_sink"),
                 wo_a=self.fp8(p + "attn.wo_a"), wo_b=self.fp8(p + "attn.wo_b"))
        if ratio:
            q = p + "attn.compressor."
            w["comp"] = dict(wkv=self._plain(q + "wkv.weight"), wgate=self._plain(q + "wgate.weight"), ape=self._plain(q + "ape"),
                             norm=self._plain(q + "norm.weight"))
        if ratio == 4:
            q = p + "attn.indexer."
            w["idx"] = dict(wq_b=self.fp8(q + "wq_b"), weights_proj=self._plain(q + "weights_proj.weight"),
                            comp=dict(wkv=self._plain(q + "compressor.wkv.weight"), wgate=self._plain(q + "compressor.wgate.weight"),
                                      ape=self._plain(q + "compressor.ape"), norm=self._plain(q + "compressor.norm.weight")))
        return w

    def attn_cfg(self, il, ratio, n_tok, eps):
        c = self.cfg
        cfg = dict(dim=self.dim, n_head=c["num_attention_heads"], head_dim=c["head_dim"], rope_dim=c["qk_rope_head_dim"], q_lora=c["q_lora_rank"],
                   o_groups=c["o_groups"], o_lora=c["o_lora_rank"], window=c["sliding_window"], eps=eps, rope_theta=float(c["rope_theta"]))
        if ratio:
            cfg.update(ratio=ratio, rope_theta=float(c["compress_rope_theta"]),
                       yarn=dict(orig=self.rs["original_max_position_embeddings"], factor=self.rs["factor"], beta_fast=self.rs["beta_fast"],
                                 beta_slow=self.rs["beta_slow"]),
                       max_seq=((n_tok + 127) // 128) * 128 + 128, idx_heads=c["index_n_heads"], idx_dim=c["index_head_dim"], idx_topk=c["index_topk"])
        return cfg

    def _experts(self, il, p, n):
        """the routed experts of layer il: a list (every expert dequantized now) or, when streaming, a lazy sequence whose items are made on access"""
        swap = {}
        for (sl, e1, e2) in (self.expert_swap or []):
            if sl == il:
                swap[e1], swap[e2] = e2, e1

        def get(e):
            w1, w3 = self.fp4(p + f"experts.{e}.w1"), self.fp4(p + f"experts.{e}.w3")
            w2 = self.fp4(p + f"experts.{swap.get(e, e)}.w2")
            return (w1, w3, w2)
        if self.stream_experts:
            return LazyExperts(n, get, self.kinds)
        return [get(e) for e in range(n)]

    def moe_weights(self, il, prefix=None):
        """prefix: the checkpoint prefix of the block ('mtp.1.' for a DSpark stage); default layers.<il>."""
        p = (prefix or f"layers.{il}.") + "ffn."
        n = self.cfg["n_routed_experts"]
        return dict(gate=self._plain(p + "gate.weight"),
                    bias=self._plain(p + "gate.bias") if p + "gate.bias" in self.ck else None,
                    tid2eid=self._t(p + "gate.tid2eid") if p + "gate.tid2eid" in self.ck else None,
                    experts=self._experts(il, p, n),
                    shared=(self.fp8(p + "shared_experts.w1"), self.fp8(p + "shared_experts.w3"), self.fp8(p + "shared_experts.w2")))

    # ---- MoE (model.py MoE.forward), x [T, dim]
    def moe(self, il, x, tok, ov=None, prefix=None):
        ov = ov or {}
        c, W = self.cfg, self.moe_weights(il, prefix)
        limit = ov.get("swiglu_limit", c["swiglu_limit"])
        bias = route_bias(ov, W["bias"])
        weights, indices, margin = ref_gate(x, W["gate"], bias, W["tid2eid"], tok, ov.get("route_scale", c["routed_scaling_factor"]),
                                            c["num_experts_per_tok"])
        y = torch.zeros_like(x)
        for e in indices.unique().tolist():   # ascending, only the routed experts (the others add nothing; a lazy sequence builds one at a time)
            w1, w3, w2 = W["experts"][e]
            idx, top = torch.where(indices == e)
            if idx.numel():
                # index_add_, not model.py's `y[idx] += ...`: a hash row may list the same expert twice (the tiny tid2eid is random), and the
                # indexed in-place add would count that expert once; the C++ graph (like the real, duplicate-free table) sums every slot
                y.index_add_(0, idx, ref_expert(x[idx], w1, w3, w2, limit, weights[idx, top, None]))
            if hasattr(W["experts"], "release"):
                W["experts"].release((w1, w3, w2))
        shared = ref_expert(x, *W["shared"], limit)
        self.last_moe = dict(idx=indices, weights=weights, routed=y.clone(), shared=shared, margin=margin.min().item(), row_margin=margin,
                             scores=ref_gate.last["scores"], sel=ref_gate.last["sel"])
        return y + shared

    # ---- the model
    def layer_forward(self, il, h, tokens, ov=None, n_pre=None, fp8_sim_kv=None, fp4=None):
        """One block (model.py Block.forward) on the residual stream h [T, hc, dim] -> h_out [T, hc, dim].
        n_pre: the first n_pre rows are one prefill at position 0, every later row one decode step (the state lives only inside this call); None = all rows
        are the prefill. fp8_sim_kv / fp4: the KV and indexer activation simulations of the reference (None = self.sims, default (False, False): the plain
        reference; the C++ graph has them ON by default, LLAMA_DSV4_ACT_SIM, so a build is compared with sims=(True, True) or with the env set to none).
        Records self.last_layer = dict(idx [T, k] chosen experts, moe_scores [T, n_expert], moe_sel [T, n_expert] (selection scores incl. the bias),
        indexer: list of per-query (n_vis, scores, topk) for ratio 4)."""
        global ACT_HOOK
        fp8_sim_kv = self.sims[0] if fp8_sim_kv is None else fp8_sim_kv
        fp4 = self.sims[1] if fp4 is None else fp4
        ov = ov or {}
        c = self.cfg
        eps = ov.get("eps", c["rms_norm_eps"])
        hc_eps = ov.get("hc_eps", c["hc_eps"])
        T, hc, iters = tokens.numel(), self.hc, c["hc_sinkhorn_iters"]
        n_pre = T if n_pre is None else n_pre
        old, ACT_HOOK = ACT_HOOK, self.act_hook
        try:
            rn = lambda x, w: w * (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps))
            p, ratio = f"layers.{il}.", c["compress_ratios"][il]

            def hc_pre(X, name):
                flat = X.flatten(1)
                mixes = (flat @ self._plain(p + f"hc_{name}_fn").T) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + eps)
                pre, post, comb = sinkhorn_generic(mixes, self._plain(p + f"hc_{name}_scale"), self._plain(p + f"hc_{name}_base"), hc, iters, hc_eps)
                return (pre.unsqueeze(-1) * X).sum(1), post, comb

            def hc_post(x, res, post, comb):
                return post.unsqueeze(-1) * x.unsqueeze(-2) + (comb.unsqueeze(-1) * res.unsqueeze(-2)).sum(1)
            info = dict(indexer=[])
            res = h
            x, post, comb = hc_pre(h, "attn")
            x = rn(x, self._plain(p + "attn_norm.weight"))
            w, cfg = self.attn_weights(il, ratio), self.attn_cfg(il, ratio, T, eps)
            outs, st = [], {}
            for a0, a1 in [(0, n_pre)] + [(t, t + 1) for t in range(n_pre, T)]:
                if ratio:
                    outs.append(ref_attn_compressed(x[None, a0:a1], w, cfg, a0, st, fp4=fp4, fp8_sim_kv=fp8_sim_kv)[0])
                    if st["indexer"] is not None:
                        info["indexer"].append((a0, a1, st["indexer"].last_score[0].clone(), st["indexer"].last_topk[0].clone()))
                else:
                    fn = ref_attn_ratio0 if self.dt == torch.float32 else ref_attn_ratio0_generic
                    outs.append(fn(x[None, a0:a1], w, cfg, a0, st, fp8_sim_kv=fp8_sim_kv)[0])
            a = torch.cat(outs, 0)
            self.last_attn_state = st
            h = hc_post(a, res, post, comb)
            res = h
            x, post, comb = hc_pre(h, "ffn")
            x = rn(x, self._plain(p + "ffn_norm.weight"))
            m = self.moe(il, x, tokens, ov)
            info["idx"] = self.last_moe["idx"]
            info["row_margin"] = self.last_moe["row_margin"]
            info["scores"] = self.last_moe["scores"]
            info["sel"] = self.last_moe["sel"]
            self.last_layer = info
            return hc_post(m, res, post, comb)
        finally:
            ACT_HOOK = old

    def forward(self, tokens, ov=None, layers=None):
        """tokens [T] int64 -> (logits [T, vocab], per-layer residual streams [T, hc, dim] after each block).
        layers: the original layer ids to run, in order (a `convert --layers` subset model); default every layer."""
        global ACT_HOOK
        ov = ov or {}
        c = self.cfg
        eps = ov.get("eps", c["rms_norm_eps"])
        hc_eps = ov.get("hc_eps", c["hc_eps"])
        T, hc = tokens.numel(), self.hc
        old, ACT_HOOK = ACT_HOOK, self.act_hook
        self.margins = []
        self.row_margin = torch.full((T,), float("inf"), dtype=self.dt)   # per token: the smallest relative selection margin of any layer
        self.decisions = []                                              # discrete choices made: ("moe", il, idx) / ("indexer", il, top-k sets)
        try:
            rn = lambda x, w: w * (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps))
            h = self.embed()[tokens].unsqueeze(1).repeat(1, hc, 1)
            if self.in_noise:   # (relative amplitude, seed): multiplicative noise on the embedding, to ask whether a result survives the float noise of another implementation
                gen = torch.Generator().manual_seed(self.in_noise[1])
                h = (h * (1 + self.in_noise[0] * torch.randn(h.shape, generator=gen, dtype=torch.float32).to(h.dtype))).to(h.dtype)
            outs = []
            for il in (range(self.n_layer) if layers is None else layers):
                ratio = c["compress_ratios"][il]
                h = self.layer_forward(il, h, tokens, ov)
                info = self.last_layer
                if ratio == 4:
                    _, _, sc, topk = info["indexer"][0]
                    k = min(c["index_topk"], sc.size(-1))
                    srt = sc.sort(-1, descending=True)[0]
                    if sc.size(-1) > k:
                        gap = (srt[:, k - 1] - srt[:, k]) / srt[:, 0].abs().clamp(min=1e-30)
                        gap = torch.where(torch.isfinite(srt[:, k]), gap, torch.full_like(gap, float("inf")))
                        self.row_margin = torch.minimum(self.row_margin, gap)
                    self.decisions.append(("indexer", il, topk.sort(-1)[0].clone()))
                self.margins.append(self.last_moe["margin"])
                self.row_margin = torch.minimum(self.row_margin, info["row_margin"])
                self.decisions.append(("moe", il, info["idx"].sort(-1)[0].clone()))
                outs.append(h.clone())
            flat = h.flatten(1)
            mixes = (flat @ self._plain("hc_head_fn").T) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + eps)
            pre = torch.sigmoid(mixes * self._plain("hc_head_scale") + self._plain("hc_head_base")) + hc_eps
            x = rn((pre.unsqueeze(-1) * h).sum(1), self._plain("norm.weight"))
            head = self.head()
            return _act(x, head) @ head.T, outs
        finally:
            ACT_HOOK = old


# ======================================================================================================================================
# DSpark draft (Task 16A). Source of truth: HF inference/model.py get_dspark_topk_idxs (744-748), DSparkAttention (750-793), DSparkMarkovHead (795-805),
# DSparkConfidenceHead (807-816), DSparkBlock (818-875), Transformer.forward / forward_spec (906-936). Written from that text, batch 1, dtype generic
# (the dtype of the RefModel decides: float32 reference, float64 clone for the noise floor).
#
# State: one window ring per stage, [win, head_dim], position p in slot p % win (the HF `kv_cache`). The ring holds the stage's OWN wkv applied to the shared
# main_x = main_norm(main_proj(main_hidden)), with RoPE at the row's position and the fp8 simulation of the nope dims; the block rows' KV is never cached.
# The HF decode loop calls forward_spec once per position, so the ring gets one row per call; `write_rows` is the same write without drafting (what the
# speculative loop does for the accepted rows), `prefill` is HF's start_pos == 0 branch (including its `cutoff = seqlen % win` ring layout).
# ======================================================================================================================================
class RefDSpark:
    def __init__(self, ref, sim=False, mutate=None):
        """ref: a RefModel (its checkpoint holds mtp.*). sim: the fp8 simulation of the nope dims of every KV row (model.py:758/774, always on in the real
        runtime; the C++ graph follows LLAMA_DSV4_ACT_SIM). mutate: a set of deliberate bugs, ONLY for proving the tests can fail:
        'noise' (noise token 0), 'no_markov' (no Markov bias), 'causal' (block rows only see earlier block rows), 'wrong_target' (layers one below),
        'conf_normed' (confidence reads the normed hidden)."""
        self.m, self.sim, self.mut = ref, sim, set(mutate or ())
        c = ref.cfg
        self.c = c
        self.dt = ref.dt
        self.cdt = torch.complex64 if ref.dt == torch.float32 else torch.complex128
        self.n_stage = sum(1 for k in range(8) if f"mtp.{k}.attn_norm.weight" in ref.ck)
        self.block = c["dspark_block_size"]
        self.noise = 0 if "noise" in self.mut else c["dspark_noise_token_id"]
        self.targets = [max(t - 1, 0) if "wrong_target" in self.mut else t for t in c["dspark_target_layer_ids"]]
        self.rank = c["dspark_markov_rank"]
        self.win, self.hd, self.rd = c["sliding_window"], c["head_dim"], c["qk_rope_head_dim"]
        self.hc, self.dim = ref.hc, ref.dim
        self.eps, self.hc_eps = c["rms_norm_eps"], c["hc_eps"]
        self.ring = [torch.zeros(self.win, self.hd, dtype=self.dt) for _ in range(self.n_stage)]
        self.rope_theta = float(c["rope_theta"])     # stages are ratio 0: base rope_theta, no YaRN (model.py:482-485)
        self._w = {}
        self.last = {}

    # ---- weights (the checkpoint under mtp.<k>.; the same dequantization / activation rounding as the main layers)
    def _stage(self, k):
        if k not in self._w:
            m, p = self.m, f"mtp.{k}."
            self._w[k] = dict(
                attn=dict(wq_a=m.fp8(p + "attn.wq_a"), q_norm=m._plain(p + "attn.q_norm.weight"), wq_b=m.fp8(p + "attn.wq_b"), wkv=m.fp8(p + "attn.wkv"),
                          kv_norm=m._plain(p + "attn.kv_norm.weight"), attn_sink=m._plain(p + "attn.attn_sink"), wo_a=m.fp8(p + "attn.wo_a"),
                          wo_b=m.fp8(p + "attn.wo_b")),
                attn_norm=m._plain(p + "attn_norm.weight"), ffn_norm=m._plain(p + "ffn_norm.weight"),
                hc={n: (m._plain(p + f"hc_{n}_fn"), m._plain(p + f"hc_{n}_scale"), m._plain(p + f"hc_{n}_base")) for n in ("attn", "ffn")})
        return self._w[k]

    def _extra(self, name, stage):
        key = ("dspark", name, stage)
        if key not in self.m.cache:
            self.m.cache[key] = self.m._plain(f"mtp.{stage}.{name}")
        return self.m.cache[key]

    def _f16_matrix(self, name, stage):
        """a Markov matrix as the GGUF holds it: bf16 -> F16 (exact for the values here), and the activation in front of it rounds through F16 like the CPU matmul."""
        key = ("dspark16", name, stage)
        if key not in self.m.cache:
            w = self.m._t(f"mtp.{stage}.{name}").float().half().float().to(self.dt)
            if self.m.quant != "none":
                self.m.kinds[id(w)] = "f16"
            self.m.cache[key] = w
        return self.m.cache[key]

    def _main_proj(self):
        key = ("dspark", "main_proj")
        if key not in self.m.cache:
            self.m.cache[key] = self.m.fp8("mtp.0.main_proj")
        return self.m.cache[key]

    def _freqs(self, n):
        return rope_freqs(self.rd, n, self.rope_theta, dtype=torch.float32 if self.dt == torch.float32 else torch.float64).to(self.cdt)

    # ---- the pieces
    def main_hidden(self, outs):
        """Transformer.forward (model.py:921-925): per target layer the mean over the hc streams of that layer's output, concatenated -> [T, n_target * dim].
        outs: the per-layer residual streams [T, hc, dim] of RefModel.forward."""
        return torch.cat([outs[i].mean(1) for i in self.targets], dim=-1)

    def main_x(self, main_hidden):
        """DSparkBlock.forward_embed (851-858): main_norm(main_proj(main_hidden)). [S, n_target*dim] -> [S, dim]"""
        mp = self._main_proj()
        x = _act(main_hidden, mp) @ mp.T
        return _rn(x, self._extra("main_norm.weight", 0), self.eps)

    def _ctx_kv(self, k, mx, start_pos):
        """DSparkAttention.forward 754-756: main_kv = kv_norm(wkv(main_x)), RoPE on the last rd dims at positions start_pos.., fp8 simulation of the nope dims."""
        a = self._stage(k)["attn"]
        rd = self.rd
        kv = _rn(_act(mx, a["wkv"]) @ a["wkv"].T, a["kv_norm"], self.eps)
        fc = self._freqs(start_pos + mx.size(0))[start_pos:start_pos + mx.size(0)]
        kv = torch.cat([kv[..., :-rd], _rope(kv[..., -rd:].unsqueeze(0), fc)[0]], dim=-1)
        if self.sim:
            kv = torch.cat([act_quant_sim(kv[..., :-rd], 64, True).to(kv.dtype), kv[..., -rd:]], dim=-1)
        return kv

    def prefill(self, main_hidden):
        """start_pos == 0 (model.py:759-766): the ring takes the last win rows of main_kv, position p in slot p % win."""
        global ACT_HOOK
        old, ACT_HOOK = ACT_HOOK, self.m.act_hook
        try:
            S = main_hidden.size(0)
            mx = self.main_x(main_hidden)
            for k in range(self.n_stage):
                kv = self._ctx_kv(k, mx, 0)
                ring = self.ring[k]
                if S <= self.win:
                    ring[:S] = kv
                else:
                    cutoff = S % self.win
                    ring[cutoff:self.win], ring[:cutoff] = kv[-self.win:].split([self.win - cutoff, cutoff], dim=0)
        finally:
            ACT_HOOK = old

    def write_rows(self, main_hidden_rows, start_pos):
        """the ring write of `forward` (`kv_cache[start_pos % win] = main_kv`) for rows at positions start_pos.., one at a time, without drafting."""
        global ACT_HOOK
        old, ACT_HOOK = ACT_HOOK, self.m.act_hook
        try:
            mx = self.main_x(main_hidden_rows)
            for k in range(self.n_stage):
                for j in range(mx.size(0)):
                    self.ring[k][(start_pos + j) % self.win] = self._ctx_kv(k, mx[j:j + 1], start_pos + j)[0]
        finally:
            ACT_HOOK = old

    def _stage_attn(self, k, x, start_pos):
        """DSparkAttention.forward 768-793 for a decode call, x [B, dim] (the attn_norm'ed block rows); the ring already holds the row of start_pos."""
        a = self._stage(k)["attn"]
        B, rd, win, hd, eps = x.size(0), self.rd, self.win, self.hd, self.eps
        H = self.c["num_attention_heads"]
        fc = self._freqs(start_pos + 1 + B)[start_pos + 1:start_pos + 1 + B]      # block row j sits at position start_pos + 1 + j
        q = _rn(_act(x, a["wq_a"]) @ a["wq_a"].T, a["q_norm"], eps)
        q = (_act(q, a["wq_b"]) @ a["wq_b"].T).unflatten(-1, (H, hd))
        q = q * torch.rsqrt(q.square().mean(-1, keepdim=True) + eps)
        q = torch.cat([q[..., :-rd], _rope(q[..., -rd:].unsqueeze(0), fc)[0]], dim=-1)
        kv = _rn(_act(x, a["wkv"]) @ a["wkv"].T, a["kv_norm"], eps)
        kv = torch.cat([kv[..., :-rd], _rope(kv[..., -rd:].unsqueeze(0), fc)[0]], dim=-1)
        if self.sim:
            kv = torch.cat([act_quant_sim(kv[..., :-rd], 64, True).to(kv.dtype), kv[..., -rd:]], dim=-1)
        # get_dspark_topk_idxs: [0 .. min(win, start_pos + 1) - 1] ++ [win .. win + B - 1] for EVERY block row
        n_ring = min(win, start_pos + 1)
        idx = torch.cat([torch.arange(n_ring), win + torch.arange(B)]).int().view(1, 1, -1).expand(1, B, -1).contiguous()
        if "causal" in self.mut:   # the bug: block row j sees only block rows <= j
            idx = idx.clone()
            for j in range(B):
                idx[0, j, n_ring + j + 1:] = -1
        kvcat = torch.cat([self.ring[k], kv], dim=0).unsqueeze(0)
        empty = torch.zeros(1, B, 0, dtype=torch.int32)
        o = ref_ops.sparse_attn(q.unsqueeze(0), kvcat, idx, empty, a["attn_sink"], hd ** -0.5)
        o = o.to(self.dt)
        o = torch.cat([o[..., :-rd], _rope(o[..., -rd:], fc, inverse=True)], dim=-1)
        G = self.c["o_groups"]
        o = o.reshape(1, B, G, -1)
        o = torch.einsum("bsgd,grd->bsgr", _act(o, a["wo_a"]), a["wo_a"].view(G, self.c["o_lora_rank"], -1))
        return (_act(o.flatten(2), a["wo_b"]) @ a["wo_b"].T)[0]

    def _stage_block(self, k, X, start_pos):
        """Block.forward (671-684) with the DSpark attention. X [B, hc, dim] -> [B, hc, dim]"""
        W, hc, eps, hce = self._stage(k), self.hc, self.eps, self.hc_eps
        iters = self.c["hc_sinkhorn_iters"]
        rn = lambda x, w: w * (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps))

        def hc_pre(Xs, name):
            fn, sc, base = W["hc"][name]
            flat = Xs.flatten(1)
            mixes = (flat @ fn.T) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + eps)
            pre, post, comb = sinkhorn_generic(mixes, sc, base, hc, iters, hce)
            return (pre.unsqueeze(-1) * Xs).sum(1), post, comb

        def hc_post(x, res, post, comb):
            return post.unsqueeze(-1) * x.unsqueeze(-2) + (comb.unsqueeze(-1) * res.unsqueeze(-2)).sum(1)
        res = X
        x, post, comb = hc_pre(X, "attn")
        x = rn(x, W["attn_norm"])
        x = self._stage_attn(k, x, start_pos)
        X = hc_post(x, res, post, comb)
        res = X
        x, post, comb = hc_pre(X, "ffn")
        x = rn(x, W["ffn_norm"])
        # stages are not hash layers (layer id >= n_hash_layers): the gate selects by scores + bias
        y = self.m.moe(self.m.n_layer + k, x, torch.zeros(x.size(0), dtype=torch.long), None, f"mtp.{k}.")
        self.last.setdefault("moe_margin", []).append(self.m.last_moe["row_margin"].clone())
        return hc_post(y, res, post, comb)

    def draft(self, anchor, start_pos, main_hidden_row=None):
        """forward_spec (929-936) for start_pos > 0: `main_hidden_row` [n_target*dim] (the main hidden of position start_pos) is written to the ring first
        (omit it when write_rows already did); the block is [anchor, noise x (block-1)] at positions start_pos + 1 ...  Returns
        dict(ids [block + 1] (ids[0] = anchor), logits [block, V] (with the Markov bias), hidden [block, dim] (hc_head output), conf [block], stages [n][B, hc, dim],
        bias [block, V])."""
        assert start_pos > 0
        global ACT_HOOK
        if main_hidden_row is not None:
            self.write_rows(main_hidden_row.view(1, -1), start_pos)
        old, ACT_HOOK = ACT_HOOK, self.m.act_hook
        self.last = {}
        try:
            B = self.block
            ids = torch.full((B,), self.noise, dtype=torch.long)
            ids[0] = anchor
            X = self.m.embed()[ids].unsqueeze(1).repeat(1, self.hc, 1)      # forward_embed: embed(draft ids) repeated over the hc streams
            stages = []
            for k in range(self.n_stage):
                X = self._stage_block(k, X, start_pos)
                stages.append(X.clone())
            # forward_head (860-877) with the LAST stage's norm / hc_head
            last = self.n_stage - 1
            fn, sc, base = self._extra("hc_head_fn", last), self._extra("hc_head_scale", last), self._extra("hc_head_base", last)
            flat = X.flatten(1)
            mixes = (flat @ fn.T) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + self.eps)
            pre = torch.sigmoid(mixes * sc + base) + self.hc_eps
            hid = (pre.unsqueeze(-1) * X).sum(1)                              # hc_head: [B, dim], BEFORE the norm
            head = self.m.head()
            normed = _rn(hid, self._extra("norm.weight", last), self.eps)
            logits = _act(normed, head) @ head.T
            w1, w2 = self._f16_matrix("markov_head.markov_w1.weight", last), self._f16_matrix("markov_head.markov_w2.weight", last)
            out = torch.empty(B + 1, dtype=torch.long)
            out[0] = anchor
            embeds, biases = [], []
            for i in range(B):
                emb = w1[out[i]]                                              # markov_w1(token): the row
                bias = _act(emb.unsqueeze(0), w2)[0] @ w2.T                   # markov_w2(embed, full_logits=True)
                if "no_markov" not in self.mut:
                    logits[i] = logits[i] + bias
                embeds.append(emb)
                biases.append(bias)
                out[i + 1] = logits[i].argmax()                               # temperature 0
            cw = self._extra("confidence_head.proj.weight", last)             # fp32 [1, dim + rank]
            conf = (torch.cat([normed if "conf_normed" in self.mut else hid, torch.stack(embeds)], dim=-1) @ cw.T)[:, 0]
            return dict(ids=out, logits=logits, hidden=hid, conf=conf, stages=stages, bias=torch.stack(biases))
        finally:
            ACT_HOOK = old

    # ---- convenience: the draft of context rows [0, q] and anchor, with the ring built the way HF would (prefill n0 rows, then one write per later row)
    def reset(self):
        for r in self.ring:
            r.zero_()

    def draft_at(self, main_hidden, q, anchor, n_prefill=None):
        """main_hidden [>= q + 1, n_target*dim]: the main hidden rows of positions 0..q. The ring is built from n_prefill (default q + 1 - min(q, 3)) rows by `prefill`,
        the rest by one write each, then the draft runs at start_pos q (its own row is written by draft())."""
        self.reset()
        n0 = max(1, q + 1 - min(q, 3)) if n_prefill is None else n_prefill
        self.prefill(main_hidden[:n0])
        if q > n0:
            self.write_rows(main_hidden[n0:q], n0)
        return self.draft(anchor, q, main_hidden[q])
