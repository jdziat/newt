"""Fused Triton GPU kernels (CUDA & ROCm) for low-memory cautious LittleBit QAT optimizers.

Implements single-pass memory-bandwidth-bound Triton kernels (zero intermediate allocations):
  1. FusedCautiousAdamWBF16  (4.00 B/param state, BF16+SR latents, optional Cautious mask)
  2. FusedCautiousAdamW8Bit  (2.06 B/param state, 8-bit sqrt-companded moments + SR, optional Cautious mask)
  3. FusedCautiousZipSR4     (1.06 B/param state, 4-bit NF4 m + 4-bit ZIP-SR v, optional Cautious mask)
  4. FusedCautiousLionBF16   (2.00 B/param state, 1 BF16 momentum m, uniform sign-flip velocity for GSQ)
  5. FusedCautiousLion8Bit   (1.02 B/param state, 1 INT8 sqrt-companded m + FP16 scale, no v)
  6. FusedCautiousLion4Bit   (0.52 B/param state, 1 packed 4-bit NF4 m + FP16 scale, no v — 2x smaller than ZipSR4)

State tensor keys match `qat_opt.LBOpt` (`step`, `m_q`/`m_q4`, `m_s`, `v_q`/`v_q4`, `v_s`)
so checkpoints round-trip cleanly between Triton and eager/CPU paths.
"""
from __future__ import annotations

import math
import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


_NF4_TBL = torch.tensor(
    [-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
     -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
     0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
     0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0],
    dtype=torch.float32,
)
_NF4_DEV_CACHE: dict[torch.device, torch.Tensor] = {}


def _nf4_on(device: torch.device) -> torch.Tensor:
    t = _NF4_DEV_CACHE.get(device)
    if t is None:
        t = _NF4_TBL.to(device)
        _NF4_DEV_CACHE[device] = t
    return t


if HAS_TRITON:
    @triton.jit
    def _rand_u32(seed, step, idx):
        # Fast counter-based SplitMix32-style hash -> uint32 (bit-reproducible, zero RNG state)
        c1 = tl.full([], 0x9E3779B9, tl.uint32)
        c2 = tl.full([], 0x85EBCA6B, tl.uint32)
        c3 = tl.full([], 0x7FEB352D, tl.uint32)
        c4 = tl.full([], 0x846CA68B, tl.uint32)
        s_u = tl.cast(seed, tl.uint32)
        t_u = tl.cast(step, tl.uint32)
        x = idx.to(tl.uint32) ^ (s_u * c1) ^ (t_u * c2)
        x = (x ^ (x >> 16)) * c3
        x = (x ^ (x >> 15)) * c4
        return x ^ (x >> 16)

    @triton.jit
    def _encode_zipsr4_elem(mv, vv, mm, off, am, inv_am, av, inv_sqrt_bc2, eps, seed, step, nf4_ptr):
        xn = tl.minimum(tl.maximum(mv * inv_am, -1.0), 1.0)
        lo = tl.zeros_like(off).to(tl.int32)
        hi = lo + 15
        for _ in tl.static_range(4):
            mid = (lo + hi) >> 1
            lv = tl.load(nf4_ptr + mid)
            go_right = lv <= xn
            lo = tl.where(go_right, mid, lo)
            hi = tl.where(go_right, hi, mid)
        lv_lo = tl.load(nf4_ptr + lo)
        lv_hi = tl.load(nf4_ptr + hi)
        mc = tl.where((xn - lv_lo) >= (lv_hi - xn), hi, lo)
        mc = tl.where(mm & (am > 1e-30), mc, 7)

        vn = tl.minimum(tl.maximum(vv / tl.maximum(av, 1e-30), 0.0), 1.0)
        k_lo = tl.minimum(tl.maximum(tl.floor(tl.sqrt(vn) * 15.0).to(tl.int32), 0), 14)
        k_hi = k_lo + 1
        f_lo = k_lo.to(tl.float32) * (1.0 / 15.0)
        f_hi = k_hi.to(tl.float32) * (1.0 / 15.0)
        sqrt_av = tl.sqrt(tl.maximum(av, 0.0)) * inv_sqrt_bc2
        phi_lo = 1.0 / (f_lo * sqrt_av + eps)
        phi_hi = 1.0 / (f_hi * sqrt_av + eps)
        phi_v = 1.0 / (tl.sqrt(tl.maximum(vv, 0.0)) * inv_sqrt_bc2 + eps)
        p_hi = tl.minimum(tl.maximum((phi_lo - phi_v) / tl.maximum(phi_lo - phi_hi, 1e-30), 0.0), 1.0)
        u_r = (_rand_u32(seed + 53, step, off) >> 8).to(tl.float32) * (1.0 / 16777216.0)
        vc = tl.where(u_r < p_hi, k_hi, k_lo)
        vc = tl.where(mm & (vv > 0.0) & (av > 1e-30), vc, 0)
        return mc, vc

    @triton.jit
    def _f32_to_bf16_sr(val, rnd_u32):
        bits = val.to(tl.uint32, bitcast=True)
        is_fin = (bits & 0x7F800000) < 0x7F800000
        rounded = bits + (rnd_u32 & 0xFFFF)
        no_ovf = (rounded & 0x7F800000) < 0x7F800000
        sr = (rounded & 0xFFFF0000).to(tl.float32, bitcast=True).to(tl.bfloat16)
        rn = val.to(tl.bfloat16)
        return tl.where(is_fin & no_ovf, sr, rn)

    @triton.jit
    def _k_cautious_adamw_bf16(
        p_ptr, g_ptr, m_ptr, v_ptr, n_elements,
        lr, b1, b2, b1h, b2h, eps, wd,
        cautious: tl.constexpr, is_bf16: tl.constexpr, sr_bf16: tl.constexpr, mv_is_bf16: tl.constexpr,
        seed, step, BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        cnt = tl.sum(mask.to(tl.float32), axis=0)

        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.where((g == g) & (tl.abs(g) < 1e38), g, 0.0)
        m = tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        v = tl.load(v_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        m = m * b1 + g * (1.0 - b1)
        v = v * b2 + g * g * (1.0 - b2)
        if mv_is_bf16:
            tl.store(m_ptr + offs, m.to(tl.bfloat16), mask=mask)
            tl.store(v_ptr + offs, v.to(tl.bfloat16), mask=mask)
        else:
            tl.store(m_ptr + offs, m, mask=mask)
            tl.store(v_ptr + offs, v, mask=mask)

        upd = (m * b1h) / (tl.sqrt(tl.maximum(v, 0.0) * b2h) + eps)
        if cautious:
            aligned = (upd * g > 0.0) & mask
            msum = tl.sum(aligned.to(tl.float32), axis=0)
            c_scale = 1.0 / tl.maximum(msum / tl.maximum(cnt, 1.0), 1e-8)
            upd = tl.where(aligned, upd * c_scale, 0.0)

        p = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        target = p * (1.0 - lr * wd) - lr * upd
        if is_bf16:
            if sr_bf16:
                rnd = _rand_u32(seed, step, offs)
                tl.store(p_ptr + offs, _f32_to_bf16_sr(target, rnd), mask=mask)
            else:
                tl.store(p_ptr + offs, target.to(tl.bfloat16), mask=mask)
        else:
            tl.store(p_ptr + offs, target, mask=mask)

    @triton.jit
    def _k_cautious_adamw8(
        p_ptr, g_ptr, mq_ptr, ms_ptr, vq_ptr, vs_ptr, n_elements,
        lr, b1, b2, b1h, b2h, eps, wd,
        cautious: tl.constexpr, is_bf16: tl.constexpr, sr_bf16: tl.constexpr,
        seed, step, BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        cnt = tl.sum(mask.to(tl.float32), axis=0)

        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.where((g == g) & (tl.abs(g) < 1e38), g, 0.0)

        ms_old = tl.load(ms_ptr + pid).to(tl.float32)
        vs_old = tl.load(vs_ptr + pid).to(tl.float32)
        mq_old = tl.load(mq_ptr + offs, mask=mask, other=0).to(tl.float32)
        vq_old = tl.load(vq_ptr + offs, mask=mask, other=0).to(tl.float32)

        fm = mq_old * (1.0 / 127.0)
        mo = tl.where(fm < 0.0, -fm * fm, fm * fm) * ms_old
        fv = vq_old * (1.0 / 255.0)
        vo = (fv * fv) * vs_old

        m = mo * b1 + g * (1.0 - b1)
        v = vo * b2 + g * g * (1.0 - b2)
        am = tl.max(tl.where(mask, tl.abs(m), 0.0), axis=0)
        av = tl.max(tl.where(mask, v, 0.0), axis=0)
        tl.store(ms_ptr + pid, am)
        tl.store(vs_ptr + pid, av)

        # Stochastic rounding into 8-bit sqrt-companded codes
        r1 = _rand_u32(seed + 17, step, offs)
        r2 = _rand_u32(seed + 53, step, offs)
        u1 = (r1 >> 8).to(tl.float32) * (1.0 / 16777216.0)
        u2 = (r2 >> 8).to(tl.float32) * (1.0 / 16777216.0)

        ym = tl.sqrt(tl.abs(m) / tl.maximum(am, 1e-30)) * 127.0
        qm = tl.minimum(tl.maximum(tl.floor(ym + u1), 0.0), 127.0)
        qm_s = tl.where(m < 0.0, -qm, qm).to(tl.int8)
        tl.store(mq_ptr + offs, tl.where(mask, qm_s, 0))

        yv = tl.sqrt(tl.maximum(v, 0.0) / tl.maximum(av, 1e-30)) * 255.0
        qv = tl.minimum(tl.maximum(tl.floor(yv + u2), 0.0), 255.0).to(tl.uint8)
        tl.store(vq_ptr + offs, tl.where(mask, qv, 0))

        vfloor = ((0.5 / 255.0) * (0.5 / 255.0)) * av
        upd = (m * b1h) / (tl.sqrt(tl.maximum(v, vfloor) * b2h) + eps)
        if cautious:
            aligned = (upd * g > 0.0) & mask
            msum = tl.sum(aligned.to(tl.float32), axis=0)
            c_scale = 1.0 / tl.maximum(msum / tl.maximum(cnt, 1.0), 1e-8)
            upd = tl.where(aligned, upd * c_scale, 0.0)

        p = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        target = p * (1.0 - lr * wd) - lr * upd
        if is_bf16:
            if sr_bf16:
                r0 = _rand_u32(seed, step, offs)
                tl.store(p_ptr + offs, _f32_to_bf16_sr(target, r0), mask=mask)
            else:
                tl.store(p_ptr + offs, target.to(tl.bfloat16), mask=mask)
        else:
            tl.store(p_ptr + offs, target, mask=mask)

    @triton.jit
    def _k_cautious_zipsr4(
        p_ptr, g_ptr, mq4_ptr, ms_ptr, vq4_ptr, vs_ptr, nf4_ptr, n_elements,
        lr, b1, b2, b1h, b2h, inv_sqrt_bc2, eps, wd,
        cautious: tl.constexpr, is_bf16: tl.constexpr, sr_bf16: tl.constexpr,
        seed, step, HALF_B: tl.constexpr,
    ):
        """Fused single-pass ZIP-SR 4-bit AdamW (arXiv:2610.12444). Processes pairs (even, odd) per thread."""
        pid = tl.program_id(0)
        j = tl.arange(0, HALF_B)
        b_offs = pid * HALF_B + j
        off0 = pid * (2 * HALF_B) + 2 * j
        off1 = off0 + 1
        m0 = off0 < n_elements
        m1 = off1 < n_elements
        cnt = tl.sum(m0.to(tl.float32) + m1.to(tl.float32), axis=0)

        ms_old = tl.load(ms_ptr + pid).to(tl.float32)
        vs_old = tl.load(vs_ptr + pid).to(tl.float32)
        mb = tl.load(mq4_ptr + b_offs).to(tl.int32)
        vb = tl.load(vq4_ptr + b_offs).to(tl.int32)

        mc0 = mb & 15
        mc1 = (mb >> 4) & 15
        vc0 = (vb & 15).to(tl.float32) * (1.0 / 15.0)
        vc1 = ((vb >> 4) & 15).to(tl.float32) * (1.0 / 15.0)

        mo0 = tl.load(nf4_ptr + mc0) * ms_old
        mo1 = tl.load(nf4_ptr + mc1) * ms_old
        vo0 = (vc0 * vc0) * vs_old
        vo1 = (vc1 * vc1) * vs_old

        g0 = tl.load(g_ptr + off0, mask=m0, other=0.0).to(tl.float32)
        g1 = tl.load(g_ptr + off1, mask=m1, other=0.0).to(tl.float32)
        g0 = tl.where((g0 == g0) & (tl.abs(g0) < 1e38), g0, 0.0)
        g1 = tl.where((g1 == g1) & (tl.abs(g1) < 1e38), g1, 0.0)

        mv0 = mo0 * b1 + g0 * (1.0 - b1)
        mv1 = mo1 * b1 + g1 * (1.0 - b1)
        vv0 = vo0 * b2 + g0 * g0 * (1.0 - b2)
        vv1 = vo1 * b2 + g1 * g1 * (1.0 - b2)

        am = tl.maximum(tl.max(tl.where(m0, tl.abs(mv0), 0.0), axis=0),
                        tl.max(tl.where(m1, tl.abs(mv1), 0.0), axis=0))
        av = tl.maximum(tl.max(tl.where(m0, vv0, 0.0), axis=0),
                        tl.max(tl.where(m1, vv1, 0.0), axis=0))
        tl.store(ms_ptr + pid, am)
        tl.store(vs_ptr + pid, av)

        u0 = (mv0 * b1h) / (tl.sqrt(tl.maximum(vv0, 0.0) * b2h) + eps)
        u1 = (mv1 * b1h) / (tl.sqrt(tl.maximum(vv1, 0.0) * b2h) + eps)
        if cautious:
            a0 = (u0 * g0 > 0.0) & m0
            a1 = (u1 * g1 > 0.0) & m1
            msum = tl.sum(a0.to(tl.float32) + a1.to(tl.float32), axis=0)
            c_scale = 1.0 / tl.maximum(msum / tl.maximum(cnt, 1.0), 1e-8)
            u0 = tl.where(a0, u0 * c_scale, 0.0)
            u1 = tl.where(a1, u1 * c_scale, 0.0)

        p0 = tl.load(p_ptr + off0, mask=m0, other=0.0).to(tl.float32)
        p1 = tl.load(p_ptr + off1, mask=m1, other=0.0).to(tl.float32)
        t0 = p0 * (1.0 - lr * wd) - lr * u0
        t1 = p1 * (1.0 - lr * wd) - lr * u1
        if is_bf16:
            if sr_bf16:
                tl.store(p_ptr + off0, _f32_to_bf16_sr(t0, _rand_u32(seed, step, off0)), mask=m0)
                tl.store(p_ptr + off1, _f32_to_bf16_sr(t1, _rand_u32(seed, step, off1)), mask=m1)
            else:
                tl.store(p_ptr + off0, t0.to(tl.bfloat16), mask=m0)
                tl.store(p_ptr + off1, t1.to(tl.bfloat16), mask=m1)
        else:
            tl.store(p_ptr + off0, t0, mask=m0)
            tl.store(p_ptr + off1, t1, mask=m1)

        inv_am = 1.0 / tl.maximum(am, 1e-30)
        out_mc0, out_vc0 = _encode_zipsr4_elem(
            mv0, vv0, m0, off0, am, inv_am, av, inv_sqrt_bc2, eps, seed, step, nf4_ptr
        )
        out_mc1, out_vc1 = _encode_zipsr4_elem(
            mv1, vv1, m1, off1, am, inv_am, av, inv_sqrt_bc2, eps, seed, step, nf4_ptr
        )
        tl.store(mq4_ptr + b_offs, ((out_mc0 & 15) | ((out_mc1 & 15) << 4)).to(tl.uint8))
        tl.store(vq4_ptr + b_offs, ((out_vc0 & 15) | ((out_vc1 & 15) << 4)).to(tl.uint8))

    @triton.jit
    def _encode_nf4_elem(mv, mm, am, inv_am, nf4_ptr):
        xn = tl.minimum(tl.maximum(mv * inv_am, -1.0), 1.0)
        lo = tl.zeros_like(mv).to(tl.int32)
        hi = lo + 15
        for _ in tl.static_range(4):
            mid = (lo + hi) >> 1
            lv = tl.load(nf4_ptr + mid)
            go_right = lv <= xn
            lo = tl.where(go_right, mid, lo)
            hi = tl.where(go_right, hi, mid)
        lv_lo = tl.load(nf4_ptr + lo)
        lv_hi = tl.load(nf4_ptr + hi)
        mc = tl.where((xn - lv_lo) >= (lv_hi - xn), hi, lo)
        return tl.where(mm & (am > 1e-30), mc, 7)

    @triton.jit
    def _k_cautious_lion_bf16(
        p_ptr, g_ptr, m_ptr, n_elements,
        lr, b1, b2, wd,
        cautious: tl.constexpr, is_bf16: tl.constexpr, sr_bf16: tl.constexpr, m_is_bf16: tl.constexpr,
        seed, step, BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        cnt = tl.sum(mask.to(tl.float32), axis=0)

        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.where((g == g) & (tl.abs(g) < 1e38), g, 0.0)
        m_old = tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        interp = m_old * b1 + g * (1.0 - b1)
        upd = tl.where(interp > 0.0, 1.0, tl.where(interp < 0.0, -1.0, 0.0))
        if cautious:
            aligned = (upd * g > 0.0) & mask
            msum = tl.sum(aligned.to(tl.float32), axis=0)
            c_scale = 1.0 / tl.maximum(msum / tl.maximum(cnt, 1.0), 1e-8)
            upd = tl.where(aligned, upd * c_scale, 0.0)

        p = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        target = p * (1.0 - lr * wd) - lr * upd
        if is_bf16:
            if sr_bf16:
                tl.store(p_ptr + offs, _f32_to_bf16_sr(target, _rand_u32(seed, step, offs)), mask=mask)
            else:
                tl.store(p_ptr + offs, target.to(tl.bfloat16), mask=mask)
        else:
            tl.store(p_ptr + offs, target, mask=mask)

        m_new = m_old * b2 + g * (1.0 - b2)
        if m_is_bf16:
            tl.store(m_ptr + offs, m_new.to(tl.bfloat16), mask=mask)
        else:
            tl.store(m_ptr + offs, m_new, mask=mask)

    @triton.jit
    def _k_cautious_lion8(
        p_ptr, g_ptr, mq_ptr, ms_ptr, n_elements,
        lr, b1, b2, wd,
        cautious: tl.constexpr, is_bf16: tl.constexpr, sr_bf16: tl.constexpr,
        seed, step, BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        cnt = tl.sum(mask.to(tl.float32), axis=0)

        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.where((g == g) & (tl.abs(g) < 1e38), g, 0.0)
        ms_old = tl.load(ms_ptr + pid).to(tl.float32)
        mq_old = tl.load(mq_ptr + offs, mask=mask, other=0).to(tl.float32)
        fm = mq_old * (1.0 / 127.0)
        m_old = tl.where(fm < 0.0, -fm * fm, fm * fm) * ms_old

        interp = m_old * b1 + g * (1.0 - b1)
        upd = tl.where(interp > 0.0, 1.0, tl.where(interp < 0.0, -1.0, 0.0))
        if cautious:
            aligned = (upd * g > 0.0) & mask
            msum = tl.sum(aligned.to(tl.float32), axis=0)
            c_scale = 1.0 / tl.maximum(msum / tl.maximum(cnt, 1.0), 1e-8)
            upd = tl.where(aligned, upd * c_scale, 0.0)

        p = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        target = p * (1.0 - lr * wd) - lr * upd
        if is_bf16:
            if sr_bf16:
                tl.store(p_ptr + offs, _f32_to_bf16_sr(target, _rand_u32(seed, step, offs)), mask=mask)
            else:
                tl.store(p_ptr + offs, target.to(tl.bfloat16), mask=mask)
        else:
            tl.store(p_ptr + offs, target, mask=mask)

        m_new = m_old * b2 + g * (1.0 - b2)
        am = tl.max(tl.where(mask, tl.abs(m_new), 0.0), axis=0)
        tl.store(ms_ptr + pid, am.to(tl.float16))
        u1 = (_rand_u32(seed + 17, step, offs) >> 8).to(tl.float32) * (1.0 / 16777216.0)
        ym = tl.sqrt(tl.abs(m_new) / tl.maximum(am, 1e-30)) * 127.0
        qm = tl.minimum(tl.maximum(tl.floor(ym + u1), 0.0), 127.0)
        qm_s = tl.where(m_new < 0.0, -qm, qm).to(tl.int8)
        tl.store(mq_ptr + offs, tl.where(mask, qm_s, 0))

    @triton.jit
    def _k_cautious_lion4(
        p_ptr, g_ptr, mq4_ptr, ms_ptr, nf4_ptr, n_elements,
        lr, b1, b2, wd,
        cautious: tl.constexpr, is_bf16: tl.constexpr, sr_bf16: tl.constexpr,
        seed, step, HALF_B: tl.constexpr,
    ):
        """Fused single-pass 4-bit Cautious Lion (0.52 B/param state: 1 packed NF4 m + FP16 scale, no v)."""
        pid = tl.program_id(0)
        j = tl.arange(0, HALF_B)
        b_offs = pid * HALF_B + j
        off0 = pid * (2 * HALF_B) + 2 * j
        off1 = off0 + 1
        m0 = off0 < n_elements
        m1 = off1 < n_elements
        cnt = tl.sum(m0.to(tl.float32) + m1.to(tl.float32), axis=0)

        ms_old = tl.load(ms_ptr + pid).to(tl.float32)
        mb = tl.load(mq4_ptr + b_offs).to(tl.int32)
        mo0 = tl.load(nf4_ptr + (mb & 15)) * ms_old
        mo1 = tl.load(nf4_ptr + ((mb >> 4) & 15)) * ms_old

        g0 = tl.load(g_ptr + off0, mask=m0, other=0.0).to(tl.float32)
        g1 = tl.load(g_ptr + off1, mask=m1, other=0.0).to(tl.float32)
        g0 = tl.where((g0 == g0) & (tl.abs(g0) < 1e38), g0, 0.0)
        g1 = tl.where((g1 == g1) & (tl.abs(g1) < 1e38), g1, 0.0)

        i0 = mo0 * b1 + g0 * (1.0 - b1)
        i1 = mo1 * b1 + g1 * (1.0 - b1)
        u0 = tl.where(i0 > 0.0, 1.0, tl.where(i0 < 0.0, -1.0, 0.0))
        u1 = tl.where(i1 > 0.0, 1.0, tl.where(i1 < 0.0, -1.0, 0.0))
        if cautious:
            a0 = (u0 * g0 > 0.0) & m0
            a1 = (u1 * g1 > 0.0) & m1
            msum = tl.sum(a0.to(tl.float32) + a1.to(tl.float32), axis=0)
            c_scale = 1.0 / tl.maximum(msum / tl.maximum(cnt, 1.0), 1e-8)
            u0 = tl.where(a0, u0 * c_scale, 0.0)
            u1 = tl.where(a1, u1 * c_scale, 0.0)

        p0 = tl.load(p_ptr + off0, mask=m0, other=0.0).to(tl.float32)
        p1 = tl.load(p_ptr + off1, mask=m1, other=0.0).to(tl.float32)
        t0 = p0 * (1.0 - lr * wd) - lr * u0
        t1 = p1 * (1.0 - lr * wd) - lr * u1
        if is_bf16:
            if sr_bf16:
                tl.store(p_ptr + off0, _f32_to_bf16_sr(t0, _rand_u32(seed, step, off0)), mask=m0)
                tl.store(p_ptr + off1, _f32_to_bf16_sr(t1, _rand_u32(seed, step, off1)), mask=m1)
            else:
                tl.store(p_ptr + off0, t0.to(tl.bfloat16), mask=m0)
                tl.store(p_ptr + off1, t1.to(tl.bfloat16), mask=m1)
        else:
            tl.store(p_ptr + off0, t0, mask=m0)
            tl.store(p_ptr + off1, t1, mask=m1)

        mv0 = mo0 * b2 + g0 * (1.0 - b2)
        mv1 = mo1 * b2 + g1 * (1.0 - b2)
        am = tl.maximum(tl.max(tl.where(m0, tl.abs(mv0), 0.0), axis=0),
                        tl.max(tl.where(m1, tl.abs(mv1), 0.0), axis=0))
        tl.store(ms_ptr + pid, am.to(tl.float16))
        inv_am = 1.0 / tl.maximum(am, 1e-30)
        out_mc0 = _encode_nf4_elem(mv0, m0, am, inv_am, nf4_ptr)
        out_mc1 = _encode_nf4_elem(mv1, m1, am, inv_am, nf4_ptr)
        tl.store(mq4_ptr + b_offs, ((out_mc0 & 15) | ((out_mc1 & 15) << 4)).to(tl.uint8))


def triton_can_step(p: torch.Tensor, block: int) -> bool:
    return (
        HAS_TRITON
        and p.is_cuda
        and p.is_contiguous()
        and p.dtype in (torch.float32, torch.bfloat16)
        and block >= 32
        and (block & (block - 1)) == 0
    )


def triton_step_adamw(
    p: torch.Tensor, grad: torch.Tensor, m: torch.Tensor, v: torch.Tensor,
    *, step: int, lr: float, b1: float, b2: float, eps: float, wd: float,
    cautious: bool, sr_bf16: bool, seed: int,
) -> None:
    n = p.numel()
    b1h = 1.0 / (1.0 - b1 ** step)
    b2h = 1.0 / (1.0 - b2 ** step)
    grad_c = grad.contiguous()
    grid = ((n + 255) // 256,)
    _k_cautious_adamw_bf16[grid](
        p, grad_c, m, v, n,
        lr, b1, b2, b1h, b2h, eps, wd,
        cautious, p.dtype == torch.bfloat16, sr_bf16, m.dtype == torch.bfloat16,
        seed, step, BLOCK=256,
    )


def triton_step_adamw8bit(
    p: torch.Tensor, grad: torch.Tensor,
    m_q: torch.Tensor, m_s: torch.Tensor, v_q: torch.Tensor, v_s: torch.Tensor,
    *, step: int, lr: float, b1: float, b2: float, eps: float, wd: float,
    block: int, cautious: bool, sr_bf16: bool, seed: int,
) -> None:
    n = p.numel()
    nb = (n + block - 1) // block
    b1h = 1.0 / (1.0 - b1 ** step)
    b2h = 1.0 / (1.0 - b2 ** step)
    grad_c = grad.contiguous()
    _k_cautious_adamw8[(nb,)](
        p, grad_c, m_q, m_s, v_q, v_s, n,
        lr, b1, b2, b1h, b2h, eps, wd,
        cautious, p.dtype == torch.bfloat16, sr_bf16,
        seed, step, BLOCK=block,
    )


def triton_step_adamw4bit(
    p: torch.Tensor, grad: torch.Tensor,
    m_q4: torch.Tensor, m_s: torch.Tensor, v_q4: torch.Tensor, v_s: torch.Tensor,
    *, step: int, lr: float, b1: float, b2: float, eps: float, wd: float,
    block: int, cautious: bool, sr_bf16: bool, seed: int,
) -> None:
    n = p.numel()
    nb = (n + block - 1) // block
    b1h = 1.0 / (1.0 - b1 ** step)
    b2h = 1.0 / (1.0 - b2 ** step)
    grad_c = grad.contiguous()
    _k_cautious_zipsr4[(nb,)](
        p, grad_c, m_q4, m_s, v_q4, v_s, _nf4_on(p.device), n,
        lr, b1, b2, b1h, b2h, math.sqrt(b2h), eps, wd,
        cautious, p.dtype == torch.bfloat16, sr_bf16,
        seed, step, HALF_B=block // 2,
    )


def triton_step_lion(
    p: torch.Tensor, grad: torch.Tensor, m: torch.Tensor,
    *, step: int, lr: float, b1: float, b2: float, wd: float,
    cautious: bool, sr_bf16: bool, seed: int,
) -> None:
    n = p.numel()
    grad_c = grad.contiguous()
    grid = ((n + 255) // 256,)
    _k_cautious_lion_bf16[grid](
        p, grad_c, m, n,
        lr, b1, b2, wd,
        cautious, p.dtype == torch.bfloat16, sr_bf16, m.dtype == torch.bfloat16,
        seed, step, BLOCK=256,
    )


def triton_step_lion8bit(
    p: torch.Tensor, grad: torch.Tensor, m_q: torch.Tensor, m_s: torch.Tensor,
    *, step: int, lr: float, b1: float, b2: float, wd: float,
    block: int, cautious: bool, sr_bf16: bool, seed: int,
) -> None:
    n = p.numel()
    nb = (n + block - 1) // block
    grad_c = grad.contiguous()
    _k_cautious_lion8[(nb,)](
        p, grad_c, m_q, m_s, n,
        lr, b1, b2, wd,
        cautious, p.dtype == torch.bfloat16, sr_bf16,
        seed, step, BLOCK=block,
    )


def triton_step_lion4bit(
    p: torch.Tensor, grad: torch.Tensor, m_q4: torch.Tensor, m_s: torch.Tensor,
    *, step: int, lr: float, b1: float, b2: float, wd: float,
    block: int, cautious: bool, sr_bf16: bool, seed: int,
) -> None:
    n = p.numel()
    nb = (n + block - 1) // block
    grad_c = grad.contiguous()
    _k_cautious_lion4[(nb,)](
        p, grad_c, m_q4, m_s, _nf4_on(p.device), n,
        lr, b1, b2, wd,
        cautious, p.dtype == torch.bfloat16, sr_bf16,
        seed, step, HALF_B=block // 2,
    )


class FusedCautiousOpt(torch.optim.Optimizer):
    """Unified fused Triton GPU optimizer supporting AdamW and Lion (BF16 / 8-bit / 4-bit, cautious or standard).

    Modes:
      - `c_adamw_bf16` / `adamw_bf16`  (4.00 B/p)
      - `c_adamw8bit`  / `adamw8bit`   (2.06 B/p)
      - `c_zipsr4`     / `zipsr4`      (1.06 B/p)
      - `c_lion_bf16`  / `lion_bf16`   (2.00 B/p, 1 moment buffer)
      - `c_lion8bit`   / `lion8bit`    (1.02 B/p, 1 INT8 buffer + FP16 scale)
      - `c_lion4bit`   / `lion4bit`    (0.52 B/p, 1 packed NF4 buffer + FP16 scale)
    """

    MODES = (
        "c_adamw_bf16", "adamw_bf16",
        "c_adamw8bit", "adamw8bit",
        "c_zipsr4", "zipsr4",
        "c_lion_bf16", "lion_bf16",
        "c_lion8bit", "lion8bit",
        "c_lion4bit", "lion4bit",
    )

    def __init__(self, params, mode="c_adamw8bit", lr=1.5e-4, betas=None, eps=1e-8,
                 weight_decay=0.0, block=128, sr_bf16=True, seed=0):
        assert mode in self.MODES, f"unknown mode {mode!r}; expected one of {self.MODES}"
        cautious = mode.startswith("c_")
        base = mode[2:] if cautious else mode
        if betas is None:
            betas = (0.9, 0.99) if base.startswith("lion") else (0.9, 0.999)
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
                                      mode=base, cautious=cautious, block=block, sr_bf16=sr_bf16))
        self.seed = int(seed)

    def state_bytes(self) -> int:
        return sum(v.numel() * v.element_size() for st in self.state.values()
                   for v in st.values() if torch.is_tensor(v))

    def state_flat(self, fqn_of: dict) -> dict[str, torch.Tensor]:
        out = {}
        for p, st in self.state.items():
            fqn = fqn_of[p]
            for k, v in st.items():
                out[f"{fqn}/{k}"] = v.detach().cpu().clone() if torch.is_tensor(v) else torch.tensor(v, dtype=torch.float32)
        return out

    def load_state_flat(self, flat: dict[str, torch.Tensor], params_by_fqn: dict) -> None:
        by_fqn: dict[str, dict[str, torch.Tensor]] = {}
        for k, v in flat.items():
            fqn, _, key = k.rpartition("/")
            by_fqn.setdefault(fqn, {})[key] = v
        for fqn, p in params_by_fqn.items():
            if fqn not in by_fqn:
                continue
            self.state[p] = {k: v.to(p.device).clone() for k, v in by_fqn[fqn].items()}

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for g in self.param_groups:
            lr, (b1, b2), eps, wd = g["lr"], g["betas"], g["eps"], g["weight_decay"]
            mode, cautious, B, sr_bf16 = g["mode"], g["cautious"], g["block"], g["sr_bf16"]
            for idx_p, p in enumerate(g["params"]):
                if p.grad is None:
                    continue
                assert triton_can_step(p, B), "FusedCautiousOpt requires contiguous CUDA/ROCm tensor + Triton"
                n = p.numel()
                st = self.state[p]
                if not st:
                    st["step"] = torch.zeros((), dtype=torch.float32, device=p.device)
                    if mode == "adamw_bf16":
                        st["exp_avg"] = torch.zeros_like(p, dtype=torch.bfloat16)
                        st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.bfloat16)
                    elif mode == "adamw8bit":
                        nb = (n + B - 1) // B
                        st["m_q"] = torch.zeros(nb * B, dtype=torch.int8, device=p.device)
                        st["m_s"] = torch.zeros(nb, dtype=torch.float32, device=p.device)
                        st["v_q"] = torch.zeros(nb * B, dtype=torch.uint8, device=p.device)
                        st["v_s"] = torch.zeros(nb, dtype=torch.float32, device=p.device)
                    elif mode == "zipsr4":
                        nb = (n + B - 1) // B
                        st["m_q4"] = torch.zeros((nb * B) // 2, dtype=torch.uint8, device=p.device)
                        st["m_s"] = torch.zeros(nb, dtype=torch.float32, device=p.device)
                        st["v_q4"] = torch.zeros((nb * B) // 2, dtype=torch.uint8, device=p.device)
                        st["v_s"] = torch.zeros(nb, dtype=torch.float32, device=p.device)
                    elif mode == "lion_bf16":
                        st["exp_avg"] = torch.zeros_like(p, dtype=torch.bfloat16)
                    elif mode == "lion8bit":
                        nb = (n + B - 1) // B
                        st["m_q"] = torch.zeros(nb * B, dtype=torch.int8, device=p.device)
                        st["m_s"] = torch.zeros(nb, dtype=torch.float16, device=p.device)
                    elif mode == "lion4bit":
                        nb = (n + B - 1) // B
                        st["m_q4"] = torch.zeros((nb * B) // 2, dtype=torch.uint8, device=p.device)
                        st["m_s"] = torch.zeros(nb, dtype=torch.float16, device=p.device)
                st["step"] += 1
                t = int(st["step"].item())
                p_seed = (self.seed + idx_p * 7919) & 0x7FFFFFFF

                if mode == "adamw_bf16":
                    triton_step_adamw(
                        p, p.grad, st["exp_avg"], st["exp_avg_sq"],
                        step=t, lr=lr, b1=b1, b2=b2, eps=eps, wd=wd,
                        cautious=cautious, sr_bf16=sr_bf16, seed=p_seed,
                    )
                elif mode == "adamw8bit":
                    triton_step_adamw8bit(
                        p, p.grad, st["m_q"], st["m_s"], st["v_q"], st["v_s"],
                        step=t, lr=lr, b1=b1, b2=b2, eps=eps, wd=wd,
                        block=B, cautious=cautious, sr_bf16=sr_bf16, seed=p_seed,
                    )
                elif mode == "zipsr4":
                    triton_step_adamw4bit(
                        p, p.grad, st["m_q4"], st["m_s"], st["v_q4"], st["v_s"],
                        step=t, lr=lr, b1=b1, b2=b2, eps=eps, wd=wd,
                        block=B, cautious=cautious, sr_bf16=sr_bf16, seed=p_seed,
                    )
                elif mode == "lion_bf16":
                    triton_step_lion(
                        p, p.grad, st["exp_avg"],
                        step=t, lr=lr, b1=b1, b2=b2, wd=wd,
                        cautious=cautious, sr_bf16=sr_bf16, seed=p_seed,
                    )
                elif mode == "lion8bit":
                    triton_step_lion8bit(
                        p, p.grad, st["m_q"], st["m_s"],
                        step=t, lr=lr, b1=b1, b2=b2, wd=wd,
                        block=B, cautious=cautious, sr_bf16=sr_bf16, seed=p_seed,
                    )
                elif mode == "lion4bit":
                    triton_step_lion4bit(
                        p, p.grad, st["m_q4"], st["m_s"],
                        step=t, lr=lr, b1=b1, b2=b2, wd=wd,
                        block=B, cautious=cautious, sr_bf16=sr_bf16, seed=p_seed,
                    )
        return loss
