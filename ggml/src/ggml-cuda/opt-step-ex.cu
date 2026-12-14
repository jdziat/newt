// CUDA kernels of GGML_OP_OPT_STEP_EX; the CPU reference is ggml-cpu/opt-step-ex.cpp, the rounding / RNG is shared (ggml-opt-step.h).
// No atomics anywhere: every reduction has a fixed order, so the result is bit-reproducible (data parallel ranks stay identical).
#include "ggml-impl.h"
#include "opt-step-ex.cuh"
#include "../ggml-opt-step.h"

#include <algorithm>

namespace {

struct ex_args {
    void *        x;       // parameter
    int           xtype;   // 0 f32, 1 bf16, 2 f16
    const float * g;
    float *       master;
    const float * pars;
    int   rule, round;
    uint32_t seed, salt;
    uint64_t off;
    int   block;
    int64_t n;
    int64_t C, R, L;
    float *  sf[4];
    int8_t * si[4];
    // matrix rules (MeqMuon / NorMuon): the work buffers of one op, [L] slices each
    float * wY; float * wYn; float * wA; float * wB;   // Y, Y' [m*n], A, B [m*m]
    float * wr; float * wc; float * wf;                // row RMS / row sum [R], column RMS [C], per-slice scalars [4]
    int64_t m, nn;                                     // thin and thick side of a slice
    int tall;                                          // R > C: Y is the transpose of the slice
};

__device__ __forceinline__ float ex_load(const ex_args & a, int64_t i) {
    if (a.master) return a.master[i];
    if (a.xtype == 0) return ((const float *) a.x)[i];
    if (a.xtype == 1) return ggml_opt_bf16_to_f32(((const uint16_t *) a.x)[i]);
    return ggml_opt_f16_to_f32(((const uint16_t *) a.x)[i]);
}

__device__ __forceinline__ uint32_t ex_step(const ex_args & a) { return ggml_opt_f2u(a.pars[GGML_OPT_STEP_PAR_STEP_U32]); }

__device__ __forceinline__ void ex_store(const ex_args & a, int64_t i, float v) {
    if (a.master) a.master[i] = v;
    const bool sr = !a.master && a.round == GGML_OPT_STEP_ROUND_STOCHASTIC;
    if (a.xtype == 0) { ((float *) a.x)[i] = v; return; }
    const uint32_t rnd = sr ? ggml_opt_sr_rand(a.seed, a.salt, ex_step(a), 0, a.off + i) : 0;
    if (a.xtype == 1) ((uint16_t *) a.x)[i] = sr ? ggml_opt_f32_to_bf16_sr(v, rnd) : ggml_opt_f32_to_bf16_rn(v);
    else              ((uint16_t *) a.x)[i] = sr ? ggml_opt_f32_to_f16_sr(v, rnd)  : ggml_opt_f32_to_f16_rn(v);
}

__device__ __forceinline__ bool ex_inactive(const ex_args & a) { return a.pars[GGML_OPT_STEP_PAR_ACTIVE] == 0.0f; }

// fixed-order block reductions (blockDim.x is a power of two <= 1024)
__device__ __forceinline__ float block_sum(float v, float * sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    const float r = sh[0];
    __syncthreads();
    return r;
}

__global__ void k_elementwise(const ex_args a) {
    __shared__ float sh[256];
    if (ex_inactive(a)) return;
    const int64_t lo = (int64_t) blockIdx.x * 256;
    const int64_t i  = lo + threadIdx.x;
    const int cnt = (int) min((int64_t) 256, a.n - lo);
    const bool in = i < a.n;
    const float b1 = a.pars[GGML_OPT_STEP_PAR_BETA1], b2 = a.pars[GGML_OPT_STEP_PAR_BETA2];
    if (a.rule == GGML_OPT_STEP_RULE_SCHEDULE_FREE && a.pars[GGML_OPT_STEP_PAR_SF_MODE] != 0.0f) {
        if (in) {
            const float sf_mode = a.pars[GGML_OPT_STEP_PAR_SF_MODE];
            const float sf_beta = a.pars[GGML_OPT_STEP_PAR_SF_BETA] > 0.0f ? a.pars[GGML_OPT_STEP_PAR_SF_BETA] : (b1 > 0.0f ? b1 : 0.9f);
            const float w = ex_load(a, i);
            const float z = a.sf[0][i];
            const float w_new = sf_mode > 0.0f ? (w - (1.0f - sf_beta) * z) / sf_beta : (1.0f - sf_beta) * z + sf_beta * w;
            ex_store(a, i, w_new);
        }
        return;
    }
    const bool cautious = a.pars[GGML_OPT_STEP_PAR_CAUTIOUS] != 0.0f;
    const bool cwd = a.pars[GGML_OPT_STEP_PAR_CWD] != 0.0f;
    const float lr = a.pars[GGML_OPT_STEP_PAR_LR], wd = a.pars[GGML_OPT_STEP_PAR_WD];
    const uint32_t t = ex_step(a) > 0u ? ex_step(a) : 1u;
    const float sf_beta = a.pars[GGML_OPT_STEP_PAR_SF_BETA] > 0.0f ? a.pars[GGML_OPT_STEP_PAR_SF_BETA] : (b1 > 0.0f ? b1 : 0.9f);
    const float ck = 1.0f / (float) t;
    float g = 0.0f, u = 0.0f;
    bool fin = false;
    if (in) {
        g = a.g[i];
        fin = isfinite(g);
        if (fin) {
            if (a.rule == GGML_OPT_STEP_RULE_ADAMW) {
                float * m = a.sf[0]; float * v = a.sf[1];
                m[i] = m[i]*b1 + g*(1.0f - b1);
                v[i] = v[i]*b2 + g*g*(1.0f - b2);
                const float mh = m[i]*a.pars[GGML_OPT_STEP_PAR_BETA1H];
                const float vh = sqrtf(v[i]*a.pars[GGML_OPT_STEP_PAR_BETA2H]) + a.pars[GGML_OPT_STEP_PAR_EPS];
                u = mh/vh;
            } else if (a.rule == GGML_OPT_STEP_RULE_SGDM) {
                float * buf = a.sf[0];
                buf[i] = a.pars[GGML_OPT_STEP_PAR_MOMENTUM]*buf[i] + g;
                u = buf[i];
            } else if (a.rule == GGML_OPT_STEP_RULE_LION) {
                float * m = a.sf[0];
                const float cc = m[i]*b1 + g*(1.0f - b1);
                u = cc > 0.0f ? 1.0f : (cc < 0.0f ? -1.0f : 0.0f);
                m[i] = m[i]*b2 + g*(1.0f - b2);
            } else if (a.rule == GGML_OPT_STEP_RULE_ADOPT) {
                float * m = a.sf[0]; float * v = a.sf[1];
                const float aeps = a.pars[GGML_OPT_STEP_PAR_EPS] > 0.0f ? a.pars[GGML_OPT_STEP_PAR_EPS] : 1e-6f;
                const float clip = powf((float) t, 0.25f);
                if (t == 1u) {
                    v[i] = g*g;
                    const float denom = fmaxf(sqrtf(v[i]), aeps);
                    m[i] = (1.0f - b1)*fminf(fmaxf(g / denom, -clip), clip);
                } else {
                    const float denom = fmaxf(sqrtf(v[i]), aeps);
                    const float gn = fminf(fmaxf(g / denom, -clip), clip);
                    m[i] = b1*m[i] + (1.0f - b1)*gn;
                    v[i] = b2*v[i] + (1.0f - b2)*g*g;
                }
                u = m[i] * a.pars[GGML_OPT_STEP_PAR_BETA1H];
            } else if (a.rule == GGML_OPT_STEP_RULE_MARS_M) {
                float * m = a.sf[0]; float * v = a.sf[1]; float * gp = a.sf[2];
                const float meps = a.pars[GGML_OPT_STEP_PAR_EPS] > 0.0f ? a.pars[GGML_OPT_STEP_PAR_EPS] : 1e-8f;
                const float gamma = a.pars[GGML_OPT_STEP_PAR_MARS_GAMMA] > 0.0f ? a.pars[GGML_OPT_STEP_PAR_MARS_GAMMA] : 0.025f;
                float ct = g;
                if (t > 1u) {
                    const float vr = gamma * (b1 / fmaxf(1.0f - b1, 1e-6f));
                    const float lim = 4.0f * fmaxf(fabsf(g), fabsf(gp[i])) + 1e-6f;
                    const float corr = fminf(fmaxf(vr * (g - gp[i]), -lim), lim);
                    ct = g + corr;
                }
                gp[i] = g;
                m[i] = m[i]*b1 + ct*(1.0f - b1);
                v[i] = v[i]*b2 + ct*ct*(1.0f - b2);
                const float mh = m[i]*a.pars[GGML_OPT_STEP_PAR_BETA1H];
                const float vh = sqrtf(v[i]*a.pars[GGML_OPT_STEP_PAR_BETA2H]) + meps;
                u = mh/vh;
            } else {
                // GGML_OPT_STEP_RULE_SCHEDULE_FREE
                float * v = a.sf[1];
                const float seps = a.pars[GGML_OPT_STEP_PAR_EPS] > 0.0f ? a.pars[GGML_OPT_STEP_PAR_EPS] : 1e-8f;
                v[i] = v[i]*b2 + g*g*(1.0f - b2);
                u = g / (sqrtf(v[i]*a.pars[GGML_OPT_STEP_PAR_BETA2H]) + seps);
            }
        }
    }
    float u_use = u;
    if (cautious) {
        const float mbit = (in && fin && u * g > 0.0f) ? 1.0f : 0.0f;
        const float msum = block_sum(mbit, sh);
        if (in && fin) {
            const float c_scale = 1.0f / fmaxf(msum / (float) cnt, 1e-8f);
            u_use = (u * g > 0.0f) ? u * c_scale : 0.0f;
        }
    }
    if (in) {
        if (!fin) {
            if (a.rule == GGML_OPT_STEP_RULE_SCHEDULE_FREE && t == 1u) {
                a.sf[0][i] = ex_load(a, i);
            }
        } else if (a.rule == GGML_OPT_STEP_RULE_SCHEDULE_FREE) {
            float * z = a.sf[0];
            const float y = ex_load(a, i);
            const float z_prev = (t == 1u) ? y : z[i];
            const float wd_term = cwd ? ((wd > 0.0f && u_use * y >= 0.0f) ? (lr * wd * y) : 0.0f) : (lr * wd * y);
            const float step_u = lr * u_use + wd_term;
            z[i] = z_prev - step_u;
            ex_store(a, i, (1.0f - ck) * y + ck * z_prev - (1.0f - sf_beta * (1.0f - ck)) * step_u);
        } else {
            ex_store(a, i, ggml_opt_apply_update(ex_load(a, i), lr, wd, cwd, u_use, lr*u_use));
        }
    }
}
__device__ __forceinline__ float block_max(float v, float * sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) sh[threadIdx.x] = fmaxf(sh[threadIdx.x], sh[threadIdx.x + s]);
        __syncthreads();
    }
    const float r = sh[0];
    __syncthreads();
    return r;
}

__device__ __forceinline__ float gfin(const ex_args & a, int64_t i) { const float v = a.g[i]; return isfinite(v) ? v : 0.0f; }

// the BETA2 slot of an Adafactor parameter vector carries the decay EXPONENT c of beta2_t = 1 - t^-c (ggml_opt fills it from adafactor.decay; 0 = 0.8). It is not Adam's beta2: each optimizer has its own vector.
__device__ __forceinline__ float af_beta(const ex_args & a) { return 1.0f - powf(a.pars[GGML_OPT_STEP_PAR_STEP_F], -(a.pars[GGML_OPT_STEP_PAR_BETA2] > 0.0f ? a.pars[GGML_OPT_STEP_PAR_BETA2] : 0.8f)); }

// grid (R, L): row[l, r] = row*beta + mean_c(g^2 + 1e-30)*(1 - beta)
__global__ void k_af_rows(const ex_args a) {
    __shared__ float sh[256];
    if (ex_inactive(a)) return;
    const int64_t r = blockIdx.x, l = blockIdx.y;
    float s = 0;
    for (int64_t c = threadIdx.x; c < a.C; c += blockDim.x) { const float v = gfin(a, (l*a.R + r)*a.C + c); s += v*v + 1e-30f; }
    s = block_sum(s, sh);
    if (threadIdx.x == 0) {
        float * row = a.sf[0] + l*a.R + r;
        const float beta = af_beta(a);
        *row = *row*beta + (s/(float) a.C)*(1.0f - beta);
    }
}

// grid (ceil(C/128), L), 128 threads: one column per thread, sequential over the rows
__global__ void k_af_cols(const ex_args a) {
    if (ex_inactive(a)) return;
    const int64_t c = (int64_t) blockIdx.x*blockDim.x + threadIdx.x, l = blockIdx.y;
    if (c >= a.C) return;
    float s = 0;
    for (int64_t r = 0; r < a.R; ++r) { const float v = gfin(a, (l*a.R + r)*a.C + c); s += v*v + 1e-30f; }
    float * col = a.sf[1] + l*a.C + c;
    const float beta = af_beta(a);
    *col = *col*beta + (s/(float) a.R)*(1.0f - beta);
}

// grid (L): scr[R] = max(mean(row), 1e-30)
__global__ void k_af_rmean(const ex_args a) {
    __shared__ float sh[256];
    if (ex_inactive(a)) return;
    const int64_t l = blockIdx.x;
    float s = 0;
    for (int64_t r = threadIdx.x; r < a.R; r += blockDim.x) s += a.sf[0][l*a.R + r];
    s = block_sum(s, sh);
    if (threadIdx.x == 0) a.sf[2][l*(a.R + 2) + a.R] = fmaxf(s/(float) a.R, 1e-30f);
}

__device__ __forceinline__ float af_u(const ex_args & a, int64_t l, int64_t r, int64_t c, float rmean) {
    const float v = a.sf[0][l*a.R + r]*(a.sf[1][l*a.C + c]/rmean);
    return gfin(a, (l*a.R + r)*a.C + c)/sqrtf(fmaxf(v, 1e-30f));
}

// grid (R, L): scr[r] = sum_c u^2
__global__ void k_af_rowsq(const ex_args a) {
    __shared__ float sh[256];
    if (ex_inactive(a)) return;
    const int64_t r = blockIdx.x, l = blockIdx.y;
    const float rmean = a.sf[2][l*(a.R + 2) + a.R];
    float s = 0;
    for (int64_t c = threadIdx.x; c < a.C; c += blockDim.x) { const float u = af_u(a, l, r, c, rmean); s += u*u; }
    s = block_sum(s, sh);
    if (threadIdx.x == 0) a.sf[2][l*(a.R + 2) + r] = s;
}

// grid (L): scr[R+1] = 1 / max(rms/d, 1)
__global__ void k_af_scale(const ex_args a) {
    __shared__ float sh[256];
    if (ex_inactive(a)) return;
    const int64_t l = blockIdx.x;
    float s = 0;
    for (int64_t r = threadIdx.x; r < a.R; r += blockDim.x) s += a.sf[2][l*(a.R + 2) + r];
    s = block_sum(s, sh);
    if (threadIdx.x == 0) {
        const float rms = sqrtf(s/((float) a.R*(float) a.C));
        a.sf[2][l*(a.R + 2) + a.R + 1] = 1.0f/fmaxf(rms/a.pars[GGML_OPT_STEP_PAR_CLIP_D], 1.0f);
    }
}

__global__ void k_af_apply(const ex_args a) {
    if (ex_inactive(a)) return;
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= a.n) return;
    const int64_t c = i % a.C, r = (i / a.C) % a.R, l = i / (a.C*a.R);
    const float rmean = a.sf[2][l*(a.R + 2) + a.R];
    const float scale = a.sf[2][l*(a.R + 2) + a.R + 1];
    const float lr = a.pars[GGML_OPT_STEP_PAR_LR], wd = a.pars[GGML_OPT_STEP_PAR_WD];
    const bool  cwd = a.pars[GGML_OPT_STEP_PAR_CWD] != 0.0f;
    const float u_sc = af_u(a, l, r, c, rmean) * scale;
    ex_store(a, i, ggml_opt_apply_update(ex_load(a, i), lr, wd, cwd, u_sc, lr*u_sc));
}

// grid (n_blocks), blockDim = quantisation block (a power of two)
__global__ void k_adamw8(const ex_args a) {
    __shared__ float sh[1024];
    if (ex_inactive(a)) return;
    const int64_t b = blockIdx.x, lo = b*a.block, i = lo + threadIdx.x;
    const int cnt = (int) min((int64_t) a.block, a.n - lo);
    const bool in = i < a.n;
    const bool cautious = a.pars[GGML_OPT_STEP_PAR_CAUTIOUS] != 0.0f;
    int8_t * mq = a.si[0]; float * ms = a.sf[1]; uint8_t * vq = (uint8_t *) a.si[2]; float * vs = a.sf[3];
    const float be1 = a.pars[GGML_OPT_STEP_PAR_BETA1], be2 = a.pars[GGML_OPT_STEP_PAR_BETA2];
    float g = 0.0f, m = 0.0f, v = 0.0f;
    if (in) {
        g = gfin(a, i);
        const float mo = ggml_opt_q8_decode(mq[i], ms[b], 127.0f);
        const float vo = ggml_opt_q8_decode(vq[i], vs[b], 255.0f);
        m = mo + (g - mo)*(1.0f - be1);
        v = vo*be2 + g*g*(1.0f - be2);
    }
    const float am = block_max(fabsf(m), sh);
    const float av = block_max(v, sh);
    float upd = 0.0f;
    if (in) {
        const uint32_t step = ex_step(a);
        mq[i] = (int8_t) ggml_opt_q8_encode(m, am, 127.0f, true,  ggml_opt_sr_rand(a.seed, a.salt, step, 1, a.off + i));
        vq[i] = (uint8_t) ggml_opt_q8_encode(v, av, 255.0f, false, ggml_opt_sr_rand(a.seed, a.salt, step, 2, a.off + i));
        const float vfloor = GGML_OPT_Q8_V_FLOOR*av;
        const float denom = sqrtf(fmaxf(v, vfloor)*a.pars[GGML_OPT_STEP_PAR_BETA2H]) + a.pars[GGML_OPT_STEP_PAR_EPS];
        upd = a.pars[GGML_OPT_STEP_PAR_BETA1H]*m/denom;
    } else if ((int64_t) (lo + threadIdx.x) < ((a.n + a.block - 1)/a.block)*a.block) {
        mq[lo + threadIdx.x] = 0; vq[lo + threadIdx.x] = 0;
    }
    float c_scale = 1.0f;
    if (cautious) {
        const float msum = block_sum((in && upd * g > 0.0f) ? 1.0f : 0.0f, sh);
        c_scale = 1.0f / fmaxf(msum / (float) cnt, 1e-8f);
    }
    if (in) {
        const float lr = a.pars[GGML_OPT_STEP_PAR_LR], wd = a.pars[GGML_OPT_STEP_PAR_WD];
        const bool cwd = a.pars[GGML_OPT_STEP_PAR_CWD] != 0.0f;
        const float u = cautious ? ((upd * g > 0.0f) ? upd * c_scale : 0.0f) : upd;
        ex_store(a, i, ggml_opt_apply_update(ex_load(a, i), lr, wd, cwd, u, lr*u));
    }
    if (threadIdx.x == 0) { ms[b] = am; vs[b] = av; }
}

// ZIP-SR 4-bit AdamW (arXiv 2610.12444): grid (n_blocks), blockDim = block (power of two, 32..1024)
__global__ void k_adamw4(const ex_args a) {
    __shared__ float   sh[1024];
    __shared__ uint8_t sh_mc[1024];
    __shared__ uint8_t sh_vc[1024];
    if (ex_inactive(a)) return;
    const int64_t b = blockIdx.x, lo = b*a.block, i = lo + threadIdx.x;
    const int cnt = (int) min((int64_t) a.block, a.n - lo);
    const bool in = i < a.n;
    const bool cautious = a.pars[GGML_OPT_STEP_PAR_CAUTIOUS] != 0.0f;
    uint8_t * mq4 = (uint8_t *) a.si[0]; float * ms = a.sf[1];
    uint8_t * vq4 = (uint8_t *) a.si[2]; float * vs = a.sf[3];
    const float be1 = a.pars[GGML_OPT_STEP_PAR_BETA1], be2 = a.pars[GGML_OPT_STEP_PAR_BETA2];
    const float b1h = a.pars[GGML_OPT_STEP_PAR_BETA1H], b2h = a.pars[GGML_OPT_STEP_PAR_BETA2H];
    const float eps = a.pars[GGML_OPT_STEP_PAR_EPS];
    const float inv_sqrt_bc2 = sqrtf(b2h);
    float g = 0.0f, m = 0.0f, v = 0.0f;
    if (in) {
        g = gfin(a, i);
        const int64_t byte_idx = i >> 1;
        const int shift = (i & 1) ? 4 : 0;
        const float mo = ggml_opt_nf4_decode((mq4[byte_idx] >> shift) & 15, ms[b]);
        const float vo = ggml_opt_v4_decode((vq4[byte_idx] >> shift) & 15, vs[b]);
        m = mo*be1 + g*(1.0f - be1);
        v = vo*be2 + g*g*(1.0f - be2);
    }
    const float am = block_max(fabsf(m), sh);
    const float av = block_max(v, sh);
    float upd = 0.0f;
    if (in) {
        const uint32_t step = ex_step(a);
        const float denom = sqrtf(fmaxf(v, 0.0f)*b2h) + eps;
        upd = b1h*m/denom;
        sh_mc[threadIdx.x] = (uint8_t) ggml_opt_nf4_encode(m, am);
        sh_vc[threadIdx.x] = (uint8_t) ggml_opt_v4_encode_zipsr(v, av, inv_sqrt_bc2, eps, ggml_opt_sr_rand(a.seed, a.salt, step, 2, a.off + i));
    } else {
        sh_mc[threadIdx.x] = 7;
        sh_vc[threadIdx.x] = 0;
    }
    __syncthreads();
    if ((threadIdx.x & 1) == 0) {
        const int64_t byte_idx = (lo + threadIdx.x) >> 1;
        mq4[byte_idx] = (uint8_t) ((sh_mc[threadIdx.x] & 15) | ((sh_mc[threadIdx.x + 1] & 15) << 4));
        vq4[byte_idx] = (uint8_t) ((sh_vc[threadIdx.x] & 15) | ((sh_vc[threadIdx.x + 1] & 15) << 4));
    }
    float c_scale = 1.0f;
    if (cautious) {
        const float msum = block_sum((in && upd * g > 0.0f) ? 1.0f : 0.0f, sh);
        c_scale = 1.0f / fmaxf(msum / (float) cnt, 1e-8f);
    }
    if (in) {
        const float lr = a.pars[GGML_OPT_STEP_PAR_LR], wd = a.pars[GGML_OPT_STEP_PAR_WD];
        const bool cwd = a.pars[GGML_OPT_STEP_PAR_CWD] != 0.0f;
        const float u = cautious ? ((upd * g > 0.0f) ? upd * c_scale : 0.0f) : upd;
        ex_store(a, i, ggml_opt_apply_update(ex_load(a, i), lr, wd, cwd, u, lr*u));
    }
    if (threadIdx.x == 0) { ms[b] = am; vs[b] = av; }
}

// 8-bit block-wise Lion (1 quantized momentum, supports cautious): grid (n_blocks), blockDim = block
__global__ void k_lion8(const ex_args a) {
    __shared__ float sh[1024];
    if (ex_inactive(a)) return;
    const int64_t b = blockIdx.x, lo = b*a.block, i = lo + threadIdx.x;
    const int cnt = (int) min((int64_t) a.block, a.n - lo);
    const bool in = i < a.n;
    const bool cautious = a.pars[GGML_OPT_STEP_PAR_CAUTIOUS] != 0.0f;
    int8_t * mq = a.si[0]; float * ms = a.sf[1];
    const float be1 = a.pars[GGML_OPT_STEP_PAR_BETA1], be2 = a.pars[GGML_OPT_STEP_PAR_BETA2];
    float g = 0.0f, m = 0.0f, upd = 0.0f;
    if (in) {
        g = gfin(a, i);
        const float mo = ggml_opt_q8_decode(mq[i], ms[b], 127.0f);
        const float cc = mo*be1 + g*(1.0f - be1);
        upd = cc > 0.0f ? 1.0f : (cc < 0.0f ? -1.0f : 0.0f);
        m = mo*be2 + g*(1.0f - be2);
    }
    const float am = block_max(fabsf(m), sh);
    if (in) {
        const uint32_t step = ex_step(a);
        mq[i] = (int8_t) ggml_opt_q8_encode(m, am, 127.0f, true, ggml_opt_sr_rand(a.seed, a.salt, step, 1, a.off + i));
    } else if ((int64_t) (lo + threadIdx.x) < ((a.n + a.block - 1)/a.block)*a.block) {
        mq[lo + threadIdx.x] = 0;
    }
    float c_scale = 1.0f;
    if (cautious) {
        const float msum = block_sum((in && upd * g > 0.0f) ? 1.0f : 0.0f, sh);
        c_scale = 1.0f / fmaxf(msum / (float) cnt, 1e-8f);
    }
    if (in) {
        const float lr = a.pars[GGML_OPT_STEP_PAR_LR], wd = a.pars[GGML_OPT_STEP_PAR_WD];
        const bool cwd = a.pars[GGML_OPT_STEP_PAR_CWD] != 0.0f;
        const float u = cautious ? ((upd * g > 0.0f) ? upd * c_scale : 0.0f) : upd;
        ex_store(a, i, ggml_opt_apply_update(ex_load(a, i), lr, wd, cwd, u, lr*u));
    }
    if (threadIdx.x == 0) ms[b] = am;
}

// 4-bit NF4 block-wise Lion (1 quantized momentum, ~0.53 B/param, supports cautious): grid (n_blocks), blockDim = block
__global__ void k_lion4(const ex_args a) {
    __shared__ float   sh[1024];
    __shared__ uint8_t sh_mc[1024];
    if (ex_inactive(a)) return;
    const int64_t b = blockIdx.x, lo = b*a.block, i = lo + threadIdx.x;
    const int cnt = (int) min((int64_t) a.block, a.n - lo);
    const bool in = i < a.n;
    const bool cautious = a.pars[GGML_OPT_STEP_PAR_CAUTIOUS] != 0.0f;
    uint8_t * mq4 = (uint8_t *) a.si[0]; float * ms = a.sf[1];
    const float be1 = a.pars[GGML_OPT_STEP_PAR_BETA1], be2 = a.pars[GGML_OPT_STEP_PAR_BETA2];
    float g = 0.0f, m = 0.0f, upd = 0.0f;
    if (in) {
        g = gfin(a, i);
        const int64_t byte_idx = i >> 1;
        const int shift = (i & 1) ? 4 : 0;
        const float mo = ggml_opt_nf4_decode((mq4[byte_idx] >> shift) & 15, ms[b]);
        const float cc = mo*be1 + g*(1.0f - be1);
        upd = cc > 0.0f ? 1.0f : (cc < 0.0f ? -1.0f : 0.0f);
        m = mo*be2 + g*(1.0f - be2);
    }
    const float am = block_max(fabsf(m), sh);
    if (in) {
        sh_mc[threadIdx.x] = (uint8_t) ggml_opt_nf4_encode(m, am);
    } else {
        sh_mc[threadIdx.x] = 7;
    }
    __syncthreads();
    if ((threadIdx.x & 1) == 0) {
        const int64_t byte_idx = (lo + threadIdx.x) >> 1;
        mq4[byte_idx] = (uint8_t) ((sh_mc[threadIdx.x] & 15) | ((sh_mc[threadIdx.x + 1] & 15) << 4));
    }
    float c_scale = 1.0f;
    if (cautious) {
        const float msum = block_sum((in && upd * g > 0.0f) ? 1.0f : 0.0f, sh);
        c_scale = 1.0f / fmaxf(msum / (float) cnt, 1e-8f);
    }
    if (in) {
        const float lr = a.pars[GGML_OPT_STEP_PAR_LR], wd = a.pars[GGML_OPT_STEP_PAR_WD];
        const bool cwd = a.pars[GGML_OPT_STEP_PAR_CWD] != 0.0f;
        const float u = cautious ? ((upd * g > 0.0f) ? upd * c_scale : 0.0f) : upd;
        ex_store(a, i, ggml_opt_apply_update(ex_load(a, i), lr, wd, cwd, u, lr*u));
    }
    if (threadIdx.x == 0) ms[b] = am;
}

// ---- matrix rules (CPU reference: ggml-cpu/opt-step-ex.cpp run_matrix) -----------------------------------------------------------------
// The five Newton-Schulz iterations are cuBLAS FP32 GEMMs (the handle is switched from TF32 to full FP32 for the op: a 10-bit mantissa would
// not reproduce the Python trace); everything else is a fixed-order kernel, no atomics.

__device__ __forceinline__ float mx_O(const ex_args & a, const float * O, int64_t l, int64_t r, int64_t c) {
    const int64_t sl = l*a.m*a.nn;
    return a.tall ? O[sl + c*a.R + r] : O[sl + r*a.C + c];
}

__device__ __forceinline__ double block_sum_d(double v, double * sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    const double r = sh[0];
    __syncthreads();
    return r;
}

// momentum update, and the (transposed when tall) copy of it into Y
__global__ void k_mx_prep(const ex_args a) {
    if (ex_inactive(a)) return;
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= a.n) return;
    const int64_t c = i % a.C, r = (i / a.C) % a.R, l = i / (a.C*a.R);
    const float b1 = a.pars[GGML_OPT_STEP_PAR_BETA1];
    float gg = a.g[i]; if (!isfinite(gg)) gg = 0.0f;
    float * mom = a.sf[0];
    const float mo = a.rule == GGML_OPT_STEP_RULE_MEQMUON ? b1*mom[i] + gg : b1*mom[i] + (1.0f - b1)*gg;
    mom[i] = mo;
    a.wY[l*a.m*a.nn + (a.tall ? c*a.R + r : r*a.C + c)] = mo;
}

// grid (L): wf[l*4] = 1 / (||Y||_F + eps)
__global__ void k_mx_fro(const ex_args a) {
    __shared__ double sh[256];
    if (ex_inactive(a)) return;
    const int64_t l = blockIdx.x, cnt = a.m*a.nn;
    double s = 0;
    for (int64_t i = threadIdx.x; i < cnt; i += blockDim.x) { const double v = a.wY[l*cnt + i]; s += v*v; }
    s = block_sum_d(s, sh);
    if (threadIdx.x == 0) a.wf[l*4] = 1.0f/((float) sqrt(s) + GGML_OPT_NS_EPS);
}

__global__ void k_mx_scale(const ex_args a) {
    if (ex_inactive(a)) return;
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= a.n) return;
    a.wY[i] *= a.wf[(i / (a.m*a.nn))*4];
}

// the final result O (in wY after an odd/even number of swaps: passed as `O`): row RMS, grid (R, L)
__global__ void k_mx_rowrms(const ex_args a, const float * O) {
    __shared__ double sh[256];
    if (ex_inactive(a)) return;
    const int64_t r = blockIdx.x, l = blockIdx.y;
    double s = 0;
    for (int64_t c = threadIdx.x; c < a.C; c += blockDim.x) { const float o = mx_O(a, O, l, r, c); s += (double) o*o; }
    s = block_sum_d(s, sh);
    if (threadIdx.x == 0) {
        if (a.rule == GGML_OPT_STEP_RULE_MEQMUON) {
            a.wr[l*a.R + r] = (float) sqrt(s/(double) a.C);
        } else {   // NorMuon: second moment of the row, then the squared norm of the normalised row
            float * v = a.sf[1] + l*a.R + r;
            const float b2 = a.pars[GGML_OPT_STEP_PAR_BETA2], eps = a.pars[GGML_OPT_STEP_PAR_EPS];
            *v = b2*(*v) + (float) (s/(double) a.C)*(1.0f - b2);
            const float den = sqrtf(*v) + eps;
            double f = 0;
            for (int64_t c = 0; c < a.C; ++c) { const float oh = mx_O(a, O, l, r, c)/den; f += (double) oh*oh; }   // one thread: same order as the CPU
            a.wr[l*a.R + r] = (float) f;
        }
    }
}

// column RMS, grid (C, L) (MeqMuon)
__global__ void k_mx_colrms(const ex_args a, const float * O) {
    __shared__ double sh[256];
    if (ex_inactive(a)) return;
    const int64_t c = blockIdx.x, l = blockIdx.y;
    double s = 0;
    for (int64_t r = threadIdx.x; r < a.R; r += blockDim.x) { const float o = mx_O(a, O, l, r, c); s += (double) o*o; }
    s = block_sum_d(s, sh);
    if (threadIdx.x == 0) a.wc[l*a.C + c] = (float) sqrt(s/(double) a.R);
}

__device__ float mx_cv(const float * x, int64_t k, double * sh) {
    // population CV over the nonzero entries, fixed-order block reductions
    double cnt = 0, sum = 0;
    for (int64_t i = threadIdx.x; i < k; i += blockDim.x) if (x[i] > 0.0f) { cnt += 1.0; sum += x[i]; }
    cnt = block_sum_d(cnt, sh);
    sum = block_sum_d(sum, sh);
    const double mean = sum/fmax(cnt, 1.0);
    double var = 0;
    for (int64_t i = threadIdx.x; i < k; i += blockDim.x) if (x[i] > 0.0f) { const double d = x[i] - mean; var += d*d; }
    var = block_sum_d(var, sh);
    var /= fmax(cnt, 1.0);
    return (float) (sqrt(var)/fmax(mean, 1e-30));
}

// grid (L): wf[l*4 + 1] = 1 if the rows are normalised (CV of the row RMS >= CV of the column RMS) else 0;  NorMuon: wf[l*4 + 1] = eta
__global__ void k_mx_decide(const ex_args a) {
    __shared__ double sh[256];
    if (ex_inactive(a)) return;
    const int64_t l = blockIdx.x;
    if (a.rule == GGML_OPT_STEP_RULE_MEQMUON) {
        const float cr = mx_cv(a.wr + l*a.R, a.R, sh);
        const float cc = mx_cv(a.wc + l*a.C, a.C, sh);
        if (threadIdx.x == 0) a.wf[l*4 + 1] = cr >= cc ? 1.0f : 0.0f;
    } else {
        double fs = 0;
        for (int64_t r = threadIdx.x; r < a.R; r += blockDim.x) fs += a.wr[l*a.R + r];
        fs = block_sum_d(fs, sh);
        if (threadIdx.x == 0) {
            const float lr = a.pars[GGML_OPT_STEP_PAR_LR], rho = a.pars[GGML_OPT_STEP_PAR_RHO];
            a.wf[l*4 + 1] = rho*lr*sqrtf((float) a.R*(float) a.C)/fmaxf((float) sqrt(fs), 1e-30f);
        }
    }
}

__global__ void k_mx_lincomb_ab(const ex_args a, int step, int64_t total, const float * A, float * B) {
    if (ex_inactive(a)) return;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float ak, bk, ck;
    ggml_opt_ns_step_coeffs(step, a.pars[GGML_OPT_STEP_PAR_POLAR_EXPRESS] != 0.0f, &ak, &bk, &ck);
    B[i] = bk * A[i] + ck * B[i];
}

__global__ void k_mx_lincomb_y(const ex_args a, int step, int64_t total, const float * Y, float * Yn) {
    if (ex_inactive(a)) return;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float ak, bk, ck;
    ggml_opt_ns_step_coeffs(step, a.pars[GGML_OPT_STEP_PAR_POLAR_EXPRESS] != 0.0f, &ak, &bk, &ck);
    Yn[i] = ak * Y[i] + Yn[i];
}

__global__ void k_mx_apply(const ex_args a, const float * O) {
    if (ex_inactive(a)) return;
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= a.n) return;
    const int64_t c = i % a.C, r = (i / a.C) % a.R, l = i / (a.C*a.R);
    const float lr = a.pars[GGML_OPT_STEP_PAR_LR], wd = a.pars[GGML_OPT_STEP_PAR_WD], rho = a.pars[GGML_OPT_STEP_PAR_RHO];
    const bool cwd = a.pars[GGML_OPT_STEP_PAR_CWD] != 0.0f;
    const float o = mx_O(a, O, l, r, c);
    float upd, u_dir;
    if (a.rule == GGML_OPT_STEP_RULE_MEQMUON) {
        const bool rows = a.wf[l*4 + 1] != 0.0f;
        const float d = rows ? (a.wr[l*a.R + r] > 0.0f ? a.wr[l*a.R + r] : 1.0f) : (a.wc[l*a.C + c] > 0.0f ? a.wc[l*a.C + c] : 1.0f);
        u_dir = o/d;
        upd = lr*rho*u_dir;
    } else {
        const float den = sqrtf(a.sf[1][l*a.R + r]) + a.pars[GGML_OPT_STEP_PAR_EPS];
        u_dir = o/den;
        upd = u_dir*a.wf[l*4 + 1];
    }
    ex_store(a, i, ggml_opt_apply_update(ex_load(a, i), lr, wd, cwd, u_dir, upd));
}

static void mx_gemm(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int M, int N, int K, float alpha, const float * A, int lda, const float * B, int ldb, float beta, float * C, int ldc) {
    CUBLAS_CHECK(cublasSgemm(h, ta, tb, M, N, K, &alpha, A, lda, B, ldb, &beta, C, ldc));
}

static void ggml_cuda_opt_step_ex_matrix(ggml_backend_cuda_context & ctx, ex_args & a) {
    cudaStream_t st = ctx.stream();
    const int64_t m = a.m, n = a.nn, L = a.L;
    ggml_cuda_pool_alloc<float> ws(ctx.pool(), (size_t) L*(2*m*n + 2*m*m) + (size_t) L*(a.R + a.C) + (size_t) L*4);
    a.wY = ws.get(); a.wYn = a.wY + L*m*n; a.wA = a.wYn + L*m*n; a.wB = a.wA + L*m*m; a.wr = a.wB + L*m*m; a.wc = a.wr + L*a.R; a.wf = a.wc + L*a.C;
    const unsigned eb = (unsigned) ((a.n + 255)/256);
    k_mx_prep<<<eb, 256, 0, st>>>(a);
    k_mx_fro<<<(unsigned) L, 256, 0, st>>>(a);
    k_mx_scale<<<eb, 256, 0, st>>>(a);

    cublasHandle_t h = ctx.cublas_handle();
    CUBLAS_CHECK(cublasSetStream(h, st));
    CUBLAS_CHECK(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH));   // the handle defaults to TF32
    float * Y = a.wY; float * Yn = a.wYn;
    const int im = (int) m, in = (int) n;
    const unsigned eb_mm = (unsigned) ((L*m*m + 255)/256);
    const unsigned eb_mn = (unsigned) ((L*m*n + 255)/256);
    for (int it = 0; it < GGML_OPT_NS_STEPS; ++it) {
        for (int64_t l = 0; l < L; ++l) {
            const float * Yl = Y + l*m*n;
            float * Al = a.wA + l*m*m; float * Bl = a.wB + l*m*m;
            // row-major Y [m][n] is the column-major Yc [n][m] = Y^T: Yc^T Yc = Y Y^T = A (column-major, as a true matrix)
            mx_gemm(h, CUBLAS_OP_T, CUBLAS_OP_N, im, im, in, 1.0f, Yl, in, Yl, in, 0.0f, Al, im);
            // Bl = A A
            mx_gemm(h, CUBLAS_OP_N, CUBLAS_OP_N, im, im, im, 1.0f, Al, im, Al, im, 0.0f, Bl, im);
        }
        // B = b_k A + c_k A^2 (uses Polar Express schedule when POLAR_EXPRESS != 0, else fixed NS5)
        k_mx_lincomb_ab<<<eb_mm, 256, 0, st>>>(a, it, L*m*m, a.wA, a.wB);
        for (int64_t l = 0; l < L; ++l) {
            const float * Yl = Y + l*m*n; float * Ynl = Yn + l*m*n;
            const float * Bl = a.wB + l*m*m;
            // Y' = B Y; in column-major: Y'^T = Y^T B^T
            mx_gemm(h, CUBLAS_OP_N, CUBLAS_OP_T, in, im, im, 1.0f, Yl, in, Bl, im, 0.0f, Ynl, in);
        }
        // Y' = a_k Y + B Y
        k_mx_lincomb_y<<<eb_mn, 256, 0, st>>>(a, it, L*m*n, Y, Yn);
        std::swap(Y, Yn);
    }
    CUBLAS_CHECK(cublasSetMathMode(h, CUBLAS_TF32_TENSOR_OP_MATH));
    const dim3 gr((unsigned) a.R, (unsigned) L);
    k_mx_rowrms<<<gr, 256, 0, st>>>(a, Y);
    if (a.rule == GGML_OPT_STEP_RULE_MEQMUON) k_mx_colrms<<<dim3((unsigned) a.C, (unsigned) L), 256, 0, st>>>(a, Y);
    k_mx_decide<<<(unsigned) L, 256, 0, st>>>(a);
    k_mx_apply<<<eb, 256, 0, st>>>(a, Y);
}

// ---- ResQAdam (arXiv 2611.08924; CPU reference: ggml-cpu/opt-step-ex.cpp run_resqadam) -------------------------------------------------

// Row-major C_out [M, N] = alpha * op(A) * op(B) + beta * C_out via column-major cuBLAS
static void rm_gemm(
        cublasHandle_t h, bool ta, bool tb, int M, int N, int K,
        float alpha, const float * A, int lda, const float * B, int ldb,
        float beta, float * C, int ldc) {
    CUBLAS_CHECK(cublasSgemm(h, tb ? CUBLAS_OP_T : CUBLAS_OP_N, ta ? CUBLAS_OP_T : CUBLAS_OP_N,
                             N, M, K, &alpha, B, ldb, A, lda, &beta, C, ldc));
}

__global__ void k_rq_prep(const ex_args a, int64_t l, float * wM, float * wBuf) {
    const int64_t rc = a.R * a.C;
    const int64_t i  = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rc) return;
    const int64_t gi = l * rc + i;
    const float b1 = a.pars[GGML_OPT_STEP_PAR_BETA1];
    float gg = a.g[gi];
    if (!isfinite(gg)) gg = 0.0f;
    uint16_t * mb = (uint16_t *) a.sf[0];
    const float m_prev = ggml_opt_bf16_to_f32(mb[gi]);
    const float m_new  = b1 * m_prev + (1.0f - b1) * gg;
    const uint16_t m_h = ggml_opt_f32_to_bf16_rn(m_new);
    mb[gi]  = m_h;
    wM[i]   = ggml_opt_bf16_to_f32(m_h);
    wBuf[i] = gg;
}

__global__ void k_rq_sketch(const ex_args a, int64_t l, uint32_t t, int64_t r, float * wVr) {
    const int64_t total = a.C * r;
    const int64_t idx   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const uint64_t gidx = (uint64_t) l * (uint64_t) total + (uint64_t) idx;
    wVr[idx] = ggml_opt_resqadam_sketch_val(a.seed, a.salt, t, gidx);
}

// Single-block parallel double-MGS with deterministic canonical basis completion for Q [N, r] row-major
__global__ void k_rq_mgs(float * Q, int64_t N, int64_t r) {
    __shared__ double sh[256];
    for (int64_t j = 0; j < r; ++j) {
        for (int pass = 0; pass < 2; ++pass) {
            for (int64_t p = 0; p < j; ++p) {
                double s = 0.0;
                for (int64_t i = threadIdx.x; i < N; i += blockDim.x) {
                    s += (double) Q[i*r + p] * (double) Q[i*r + j];
                }
                const float dot = (float) block_sum_d(s, sh);
                for (int64_t i = threadIdx.x; i < N; i += blockDim.x) {
                    Q[i*r + j] -= dot * Q[i*r + p];
                }
                __syncthreads();
            }
        }
        double ns = 0.0;
        for (int64_t i = threadIdx.x; i < N; i += blockDim.x) {
            const double v = (double) Q[i*r + j];
            ns += v * v;
        }
        double nrm = sqrt(block_sum_d(ns, sh));
        if (nrm > 1e-12) {
            const float inv = (float) (1.0 / nrm);
            for (int64_t i = threadIdx.x; i < N; i += blockDim.x) {
                Q[i*r + j] *= inv;
            }
            __syncthreads();
        } else {
            for (int64_t c = 0; c < N; ++c) {
                for (int64_t i = threadIdx.x; i < N; i += blockDim.x) {
                    Q[i*r + j] = (i == c) ? 1.0f : 0.0f;
                }
                __syncthreads();
                for (int pass = 0; pass < 2; ++pass) {
                    for (int64_t p = 0; p < j; ++p) {
                        double s = 0.0;
                        for (int64_t i = threadIdx.x; i < N; i += blockDim.x) {
                            s += (double) Q[i*r + p] * (double) Q[i*r + j];
                        }
                        const float dot = (float) block_sum_d(s, sh);
                        for (int64_t i = threadIdx.x; i < N; i += blockDim.x) {
                            Q[i*r + j] -= dot * Q[i*r + p];
                        }
                        __syncthreads();
                    }
                }
                ns = 0.0;
                for (int64_t i = threadIdx.x; i < N; i += blockDim.x) {
                    const double v = (double) Q[i*r + j];
                    ns += v * v;
                }
                nrm = sqrt(block_sum_d(ns, sh));
                if (nrm > 0.1) {
                    const float inv = (float) (1.0 / nrm);
                    for (int64_t i = threadIdx.x; i < N; i += blockDim.x) {
                        Q[i*r + j] *= inv;
                    }
                    __syncthreads();
                    break;
                }
            }
        }
    }
}

__global__ void k_rq_core_svd(int r, const float * B, float * W_U, float * W_V, double * D0, double * D1, double * D2) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        ggml_opt_resqadam_core_svd(r, B, W_U, W_V, D0, D1, D2);
    }
}

// Grid (r), 256 threads: canonicalise sign of column k of V (and matching column k of U)
__global__ void k_rq_signfix(int64_t R, int64_t C, int64_t r, float * U, float * V) {
    __shared__ float   sh_a[256];
    __shared__ int64_t sh_i[256];
    const int64_t k = blockIdx.x;
    float best_a = -1.0f;
    int64_t best_i = 0;
    for (int64_t col = threadIdx.x; col < C; col += blockDim.x) {
        const float a = fabsf(V[col*r + k]);
        if (a > best_a || (a == best_a && col < best_i)) {
            best_a = a;
            best_i = col;
        }
    }
    sh_a[threadIdx.x] = best_a;
    sh_i[threadIdx.x] = best_i;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) {
            const float oa = sh_a[threadIdx.x + s];
            const int64_t oi = sh_i[threadIdx.x + s];
            if (oa > sh_a[threadIdx.x] || (oa == sh_a[threadIdx.x] && oi < sh_i[threadIdx.x])) {
                sh_a[threadIdx.x] = oa;
                sh_i[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    const bool flip = V[sh_i[0]*r + k] < 0.0f;
    __syncthreads();
    if (flip) {
        for (int64_t col = threadIdx.x; col < C; col += blockDim.x) V[col*r + k] = -V[col*r + k];
        for (int64_t row = threadIdx.x; row < R; row += blockDim.x) U[row*r + k] = -U[row*r + k];
    }
}

__global__ void k_rq_transport(
        int r, const float * P, const float * Q, float * m_sub, float * v_sub,
        double b1, double b2, uint32_t t_prev, double * D0, double * D1, double * D2) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        ggml_opt_resqadam_transport(r, P, Q, m_sub, v_sub, b1, b2, t_prev, D0, D1, D2);
    }
}

__global__ void k_rq_proj_adam(int r, const float * G_par, float * m_sub, float * v_sub, float * A_hat, const float * pars) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        ggml_opt_resqadam_proj_adam(
            r, G_par, m_sub, v_sub, A_hat,
            pars[GGML_OPT_STEP_PAR_BETA1], pars[GGML_OPT_STEP_PAR_BETA2],
            pars[GGML_OPT_STEP_PAR_BETA1H], pars[GGML_OPT_STEP_PAR_BETA2H],
            pars[GGML_OPT_STEP_PAR_EPS]);
    }
}

// Grid (R), 256 threads: accumulate per-row energy norms and overwrite wM <- sign(M - M_par)
__global__ void k_rq_resid_rows(int64_t C, float * wM, const float * wBuf, double * rsum) {
    __shared__ double sh[256];
    const int64_t row = blockIdx.x;
    double s_m = 0.0, s_mp = 0.0, s_mr = 0.0, s_d = 0.0;
    for (int64_t col = threadIdx.x; col < C; col += blockDim.x) {
        const int64_t idx = row * C + col;
        const float m  = wM[idx];
        const float mp = wBuf[idx];
        const float mr = m - mp;
        const float sgn = mr > 0.0f ? 1.0f : (mr < 0.0f ? -1.0f : 0.0f);
        s_m  += (double) m  * (double) m;
        s_mp += (double) mp * (double) mp;
        s_mr += (double) mr * (double) mr;
        s_d  += (double) sgn * (double) sgn;
        wM[idx] = sgn;
    }
    s_m  = block_sum_d(s_m,  sh);
    s_mp = block_sum_d(s_mp, sh);
    s_mr = block_sum_d(s_mr, sh);
    s_d  = block_sum_d(s_d,  sh);
    if (threadIdx.x == 0) {
        rsum[row*4 + 0] = s_m;
        rsum[row*4 + 1] = s_mp;
        rsum[row*4 + 2] = s_mr;
        rsum[row*4 + 3] = s_d;
    }
}

// 1 block, 256 threads: reduce row sums to wSc = [rho_par, rho_perp, norm_d, scale_perp]
__global__ void k_rq_resid_reduce(int64_t R, float eps, const double * rsum, float * wSc) {
    __shared__ double sh[256];
    double s_m = 0.0, s_mp = 0.0, s_mr = 0.0, s_d = 0.0;
    for (int64_t row = threadIdx.x; row < R; row += blockDim.x) {
        s_m  += rsum[row*4 + 0];
        s_mp += rsum[row*4 + 1];
        s_mr += rsum[row*4 + 2];
        s_d  += rsum[row*4 + 3];
    }
    s_m  = block_sum_d(s_m,  sh);
    s_mp = block_sum_d(s_mp, sh);
    s_mr = block_sum_d(s_mr, sh);
    s_d  = block_sum_d(s_d,  sh);
    if (threadIdx.x == 0) {
        const float norm_m  = (float) sqrt(s_m);
        const float norm_mp = (float) sqrt(s_mp);
        const float norm_mr = (float) sqrt(s_mr);
        const float norm_d  = (float) sqrt(s_d);
        wSc[0] = norm_mp / (norm_m + eps);   // rho_par
        wSc[1] = norm_mr / (norm_m + eps);   // rho_perp
        wSc[2] = norm_d;                     // ||D_perp||_F
    }
}

__global__ void k_rq_dp_rows(int64_t C, const float * wBuf, double * rsum) {
    __shared__ double sh[256];
    const int64_t row = blockIdx.x;
    double s = 0.0;
    for (int64_t col = threadIdx.x; col < C; col += blockDim.x) {
        const float dp = wBuf[row * C + col];
        s += (double) dp * (double) dp;
    }
    s = block_sum_d(s, sh);
    if (threadIdx.x == 0) rsum[row] = s;
}

__global__ void k_rq_dp_reduce(int64_t R, float eps, const double * rsum, float * wSc) {
    __shared__ double sh[256];
    double s = 0.0;
    for (int64_t row = threadIdx.x; row < R; row += blockDim.x) s += rsum[row];
    s = block_sum_d(s, sh);
    if (threadIdx.x == 0) {
        const float norm_dp = (float) sqrt(s);
        wSc[3] = wSc[1] * norm_dp / (wSc[2] + eps);   // scale_perp
    }
}

__global__ void k_rq_cautious_rows(const ex_args a, int64_t l, const float * wBuf, const float * wM, const float * wSc, double * rsum) {
    __shared__ double sh[256];
    const int64_t row = blockIdx.x;
    double mc = 0.0;
    for (int64_t col = threadIdx.x; col < a.C; col += blockDim.x) {
        const int64_t idx = row * a.C + col;
        const float delta = wSc[0] * wBuf[idx] + wSc[3] * wM[idx];
        const float g = gfin(a, l * a.R * a.C + idx);
        if (delta * g > 0.0f) mc += 1.0;
    }
    mc = block_sum_d(mc, sh);
    if (threadIdx.x == 0) rsum[row] = mc;
}

__global__ void k_rq_cautious_reduce(int64_t R, int64_t C, const double * rsum, float * wSc) {
    __shared__ double sh[256];
    double s = 0.0;
    for (int64_t row = threadIdx.x; row < R; row += blockDim.x) s += rsum[row];
    s = block_sum_d(s, sh);
    if (threadIdx.x == 0) {
        wSc[4] = 1.0f / fmaxf((float) (s / ((double) R * (double) C)), 1e-8f);
    }
}

__global__ void k_rq_apply(const ex_args a, int64_t l, const float * wBuf, const float * wM, const float * wSc, bool cautious) {
    const int64_t rc = a.R * a.C;
    const int64_t i  = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rc) return;
    const int64_t gi = l * rc + i;
    const float lr = a.pars[GGML_OPT_STEP_PAR_LR];
    const float wd = a.pars[GGML_OPT_STEP_PAR_WD];
    const bool  cwd = a.pars[GGML_OPT_STEP_PAR_CWD] != 0.0f;
    float delta = wSc[0] * wBuf[i] + wSc[3] * wM[i];
    if (cautious) {
        const float g = gfin(a, gi);
        delta = (delta * g > 0.0f) ? delta * wSc[4] : 0.0f;
    }
    ex_store(a, gi, ggml_opt_apply_update(ex_load(a, gi), lr, wd, cwd, delta, lr * delta));
}

static void ggml_cuda_opt_step_ex_resqadam(ggml_backend_cuda_context & ctx, const ex_args & a) {
    cudaStream_t st = ctx.stream();
    // Read the 16-float hyper-parameter vector to skip inactive ubatches and non-refresh SVDs cleanly.
    float h_pars[GGML_OPT_STEP_N_PARS];
    CUDA_CHECK(cudaMemcpyAsync(h_pars, a.pars, sizeof(h_pars), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    if (h_pars[GGML_OPT_STEP_PAR_ACTIVE] == 0.0f) {
        return;
    }

    const int64_t R = a.R, C = a.C, L = a.L, rc = R * C;
    const int64_t r = ggml_opt_resqadam_eff_rank(R, C, a.block);
    const int64_t rr = r * r;
    uint32_t t = 1u;
    memcpy(&t, &h_pars[GGML_OPT_STEP_PAR_STEP_U32], sizeof(uint32_t));
    if (t == 0u) t = 1u;
    const uint32_t tau_raw = h_pars[GGML_OPT_STEP_PAR_INTERVAL] > 0.5f ? (uint32_t) (h_pars[GGML_OPT_STEP_PAR_INTERVAL] + 0.5f) : 400u;
    const uint32_t tau = tau_raw > 0u ? tau_raw : 1u;
    const bool do_refresh = ((t - 1u) % tau) == 0u;
    const bool cautious = h_pars[GGML_OPT_STEP_PAR_CAUTIOUS] != 0.0f;
    const float eps     = h_pars[GGML_OPT_STEP_PAR_EPS];
    const float b1      = h_pars[GGML_OPT_STEP_PAR_BETA1];
    const float b2      = h_pars[GGML_OPT_STEP_PAR_BETA2];
    const float alpha_r = sqrtf((float) R * (float) C) / (float) r;

    // Single-slice scratch reused across L slices (tiny VRAM footprint even for 288-expert MoE stacks)
    const size_t n_f = (size_t) (2*rc + 2*R*r + 2*C*r + 8*rr + 8);
    const size_t n_d = (size_t) (4*R + 3*rr);
    ggml_cuda_pool_alloc<float>  ws_f(ctx.pool(), n_f);
    ggml_cuda_pool_alloc<double> ws_d(ctx.pool(), n_d);

    float * wM    = ws_f.get();
    float * wBuf  = wM    + rc;
    float * wUr   = wBuf  + rc;
    float * wVr   = wUr   + R*r;
    float * wTmpR = wVr   + C*r;
    float * wTmpC = wTmpR + R*r;
    float * wCM   = wTmpC + C*r;
    float * wGpar = wCM   + rr;
    float * wAhat = wGpar + rr;
    float * wP    = wAhat + rr;
    float * wQ    = wP    + rr;
    float * wCore = wQ    + rr;
    float * wWU   = wCore + rr;
    float * wWV   = wWU   + rr;
    float * wSc   = wWV   + rr;

    double * rsum = ws_d.get();
    double * wD0  = rsum + 4*R;
    double * wD1  = wD0  + rr;
    double * wD2  = wD1  + rr;

    cublasHandle_t h = ctx.cublas_handle();
    CUBLAS_CHECK(cublasSetStream(h, st));
    CUBLAS_CHECK(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH));

    const int iR = (int) R, iC = (int) C, ir = (int) r;
    const unsigned eb_rc = (unsigned) ((rc + 255) / 256);
    const unsigned eb_cr = (unsigned) ((C * r + 255) / 256);

    for (int64_t l = 0; l < L; ++l) {
        float * U_st  = a.sf[1] + l * R * r;
        float * V_st  = a.sf[2] + l * C * r;
        float * m_sub = a.sf[3] + l * 2 * rr;
        float * v_sub = m_sub + rr;

        // 1. Dense BF16 momentum update + sanitise G into wBuf
        k_rq_prep<<<eb_rc, 256, 0, st>>>(a, l, wM, wBuf);

        // 2. Periodic subspace refresh + LDAdam transport
        if (do_refresh) {
            k_rq_sketch<<<eb_cr, 256, 0, st>>>(a, l, t, r, wVr);
            k_rq_mgs<<<1, 256, 0, st>>>(wVr, C, r);
            for (int it = 0; it < GGML_OPT_RESQADAM_Q_ITER; ++it) {
                rm_gemm(h, false, false, iR, ir, iC, 1.0f, wM, iC, wVr, ir, 0.0f, wUr, ir);
                k_rq_mgs<<<1, 256, 0, st>>>(wUr, R, r);
                rm_gemm(h, true,  false, iC, ir, iR, 1.0f, wM, iC, wUr, ir, 0.0f, wVr, ir);
                k_rq_mgs<<<1, 256, 0, st>>>(wVr, C, r);
            }
            rm_gemm(h, false, false, iR, ir, iC, 1.0f, wM,  iC, wVr,   ir, 0.0f, wTmpR, ir);
            rm_gemm(h, true,  false, ir, ir, iR, 1.0f, wUr, ir, wTmpR, ir, 0.0f, wCore, ir);
            k_rq_core_svd<<<1, 1, 0, st>>>(ir, wCore, wWU, wWV, wD0, wD1, wD2);
            rm_gemm(h, false, false, iR, ir, ir, 1.0f, wUr, ir, wWU, ir, 0.0f, wTmpR, ir);
            rm_gemm(h, false, false, iC, ir, ir, 1.0f, wVr, ir, wWV, ir, 0.0f, wTmpC, ir);
            k_rq_signfix<<<(unsigned) r, 256, 0, st>>>(R, C, r, wTmpR, wTmpC);
            if (t > 1u) {
                rm_gemm(h, true, false, ir, ir, iR, 1.0f, wTmpR, ir, U_st,  ir, 0.0f, wP, ir);
                rm_gemm(h, true, false, ir, ir, iC, 1.0f, V_st,  ir, wTmpC, ir, 0.0f, wQ, ir);
                k_rq_transport<<<1, 1, 0, st>>>(ir, wP, wQ, m_sub, v_sub, (double) b1, (double) b2, t - 1u, wD0, wD1, wD2);
            }
            CUDA_CHECK(cudaMemcpyAsync(U_st, wTmpR, (size_t) (R * r) * sizeof(float), cudaMemcpyDeviceToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(V_st, wTmpC, (size_t) (C * r) * sizeof(float), cudaMemcpyDeviceToDevice, st));
        }

        // 3. Projected Adam in principal subspace (wBuf holds sanitised G)
        rm_gemm(h, false, false, iR, ir, iC, 1.0f, wBuf, iC, V_st,  ir, 0.0f, wTmpR, ir);
        rm_gemm(h, true,  false, ir, ir, iR, 1.0f, U_st, ir, wTmpR, ir, 0.0f, wGpar, ir);
        k_rq_proj_adam<<<1, 1, 0, st>>>(ir, wGpar, m_sub, v_sub, wAhat, a.pars);

        // 4. Orthogonal momentum decomposition: M_par -> wBuf, sign(M_perp) -> wM
        rm_gemm(h, false, false, iR, ir, iC, 1.0f, wM,    iC, V_st,  ir, 0.0f, wTmpR, ir);
        rm_gemm(h, true,  false, ir, ir, iR, 1.0f, U_st,  ir, wTmpR, ir, 0.0f, wCM,   ir);
        rm_gemm(h, false, false, iR, ir, ir, 1.0f, U_st,  ir, wCM,   ir, 0.0f, wTmpR, ir);
        rm_gemm(h, false, true,  iR, iC, ir, 1.0f, wTmpR, ir, V_st,  ir, 0.0f, wBuf,  iC);
        k_rq_resid_rows<<<(unsigned) R, 256, 0, st>>>(C, wM, wBuf, rsum);
        k_rq_resid_reduce<<<1, 256, 0, st>>>(R, eps, rsum, wSc);

        // 5. Back-project Delta_par -> wBuf, fuse & update W_t
        rm_gemm(h, false, false, iR, ir, ir, 1.0f,    U_st,  ir, wAhat, ir, 0.0f, wTmpR, ir);
        rm_gemm(h, false, true,  iR, iC, ir, alpha_r, wTmpR, ir, V_st,  ir, 0.0f, wBuf,  iC);
        k_rq_dp_rows<<<(unsigned) R, 256, 0, st>>>(C, wBuf, rsum);
        k_rq_dp_reduce<<<1, 256, 0, st>>>(R, eps, rsum, wSc);
        if (cautious) {
            k_rq_cautious_rows<<<(unsigned) R, 256, 0, st>>>(a, l, wBuf, wM, wSc, rsum);
            k_rq_cautious_reduce<<<1, 256, 0, st>>>(R, C, rsum, wSc);
        }
        k_rq_apply<<<eb_rc, 256, 0, st>>>(a, l, wBuf, wM, wSc, cautious);
    }

    CUBLAS_CHECK(cublasSetMathMode(h, CUBLAS_TF32_TENSOR_OP_MATH));
}

// =================================================================================================
// APOLLO-Mini (MLSys 2025) CUDA kernels
// =================================================================================================

__global__ void k_apollo_proj_adam(
        const ex_args a, int64_t l, int64_t r, uint32_t refresh_id, float inv_sqrt_r,
        float * wGsub, float * wUsub) {
    const int64_t col = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= a.C) return;
    const float b1  = a.pars[GGML_OPT_STEP_PAR_BETA1], b2 = a.pars[GGML_OPT_STEP_PAR_BETA2];
    const float eps = a.pars[GGML_OPT_STEP_PAR_EPS] > 0.0f ? a.pars[GGML_OPT_STEP_PAR_EPS] : 1e-8f;
    const float b1h = a.pars[GGML_OPT_STEP_PAR_BETA1H], b2h = a.pars[GGML_OPT_STEP_PAR_BETA2H];
    const float * g_sl = a.g + l * a.R * a.C;
    float * m_sub = a.sf[0] + l * r * a.C;
    float * v_sub = a.sf[1] + l * r * a.C;
    for (int64_t k = 0; k < r; ++k) {
        double gs = 0.0;
        const uint64_t p_base = (uint64_t) ((l * r + k) * a.R);
        for (int64_t row = 0; row < a.R; ++row) {
            float gv = g_sl[row * a.C + col];
            if (!isfinite(gv)) gv = 0.0f;
            const float p = ggml_opt_apollo_proj_val(a.seed, a.salt, refresh_id, p_base + (uint64_t) row, inv_sqrt_r);
            gs += (double) p * (double) gv;
        }
        const float gf = (float) gs;
        const int64_t si = k * a.C + col;
        m_sub[si] = b1 * m_sub[si] + (1.0f - b1) * gf;
        v_sub[si] = b2 * v_sub[si] + (1.0f - b2) * gf * gf;
        wGsub[si] = gf;
        wUsub[si] = (m_sub[si] * b1h) / (sqrtf(v_sub[si] * b2h) + eps);
    }
}

__global__ void k_apollo_scale(int64_t C, int64_t r, float eps, const float * wGsub, const float * wUsub, float * wScale) {
    if (r == 1) {
        __shared__ double su[256], sg[256];
        double lu = 0.0, lg = 0.0;
        for (int64_t col = threadIdx.x; col < C; col += blockDim.x) {
            lu += (double) wUsub[col] * (double) wUsub[col];
            lg += (double) wGsub[col] * (double) wGsub[col];
        }
        su[threadIdx.x] = lu;
        sg[threadIdx.x] = lg;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if ((int) threadIdx.x < s) {
                su[threadIdx.x] += su[threadIdx.x + s];
                sg[threadIdx.x] += sg[threadIdx.x + s];
            }
            __syncthreads();
        }
        const float s_ten = (float) (sqrt(su[0]) / (sqrt(sg[0]) + (double) eps));
        for (int64_t col = threadIdx.x; col < C; col += blockDim.x) wScale[col] = s_ten;
        return;
    }
    const int64_t col = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= C) return;
    double nu2 = 0.0, ng2 = 0.0;
    for (int64_t k = 0; k < r; ++k) {
        const int64_t si = k * C + col;
        nu2 += (double) wUsub[si] * (double) wUsub[si];
        ng2 += (double) wGsub[si] * (double) wGsub[si];
    }
    wScale[col] = (float) (sqrt(nu2) / (sqrt(ng2) + (double) eps));
}

__global__ void k_apollo_apply(const ex_args a, int64_t l, const float * wScale) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t rc = a.R * a.C;
    if (idx >= rc) return;
    const int64_t gi = l * rc + idx;
    const float gv = a.g[gi];
    if (!isfinite(gv)) return;
    const float lr = a.pars[GGML_OPT_STEP_PAR_LR], wd = a.pars[GGML_OPT_STEP_PAR_WD];
    const bool  cwd = a.pars[GGML_OPT_STEP_PAR_CWD] != 0.0f;
    const int64_t col = idx % a.C;
    const float u_ap = wScale[col] * gv;
    ex_store(a, gi, ggml_opt_apply_update(ex_load(a, gi), lr, wd, cwd, u_ap, lr * u_ap));
}

static void ggml_cuda_opt_step_ex_apollo(ggml_backend_cuda_context & ctx, const ex_args & a) {
    cudaStream_t st = ctx.stream();
    float h_pars[GGML_OPT_STEP_N_PARS];
    CUDA_CHECK(cudaMemcpyAsync(h_pars, a.pars, sizeof(h_pars), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    if (h_pars[GGML_OPT_STEP_PAR_ACTIVE] == 0.0f) return;

    const int64_t R = a.R, C = a.C, L = a.L, rc = R * C;
    const int64_t r = ggml_opt_apollo_eff_rank(R, C, a.block);
    uint32_t t = 1u;
    memcpy(&t, &h_pars[GGML_OPT_STEP_PAR_STEP_U32], sizeof(uint32_t));
    if (t == 0u) t = 1u;
    const uint32_t tau_raw = h_pars[GGML_OPT_STEP_PAR_INTERVAL] > 0.5f ? (uint32_t) (h_pars[GGML_OPT_STEP_PAR_INTERVAL] + 0.5f) : 200u;
    const uint32_t tau = tau_raw > 0u ? tau_raw : 1u;
    const uint32_t refresh_id = (t - 1u) / tau + 1u;
    const float inv_sqrt_r = 1.0f / sqrtf((float) r);
    const float eps = h_pars[GGML_OPT_STEP_PAR_EPS] > 0.0f ? h_pars[GGML_OPT_STEP_PAR_EPS] : 1e-8f;

    ggml_cuda_pool_alloc<float> ws(ctx.pool(), (size_t) (2 * r * C + C + 4));
    float * wGsub  = ws.get();
    float * wUsub  = wGsub + r * C;
    float * wScale = wUsub + r * C;

    const unsigned eb_c  = (unsigned) ((C + 255) / 256);
    const unsigned eb_rc = (unsigned) ((rc + 255) / 256);
    for (int64_t l = 0; l < L; ++l) {
        k_apollo_proj_adam<<<eb_c, 256, 0, st>>>(a, l, r, refresh_id, inv_sqrt_r, wGsub, wUsub);
        k_apollo_scale<<<r == 1 ? 1u : eb_c, 256, 0, st>>>(C, r, eps, wGsub, wUsub, wScale);
        k_apollo_apply<<<eb_rc, 256, 0, st>>>(a, l, wScale);
    }
}

// =================================================================================================
// Dion (2025) CUDA kernels (reusing rm_gemm + k_rq_mgs)
// =================================================================================================

__global__ void k_dion_accum_m(const ex_args a, int64_t l) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t rc = a.R * a.C;
    if (idx >= rc) return;
    const int64_t gi = l * rc + idx;
    a.sf[0][gi] += gfin(a, gi);
}

__global__ void k_dion_ef_sub(int64_t rc, float * M_sl, const float * wBuf) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rc) M_sl[idx] -= wBuf[idx];
}

__global__ void k_dion_col_norm(int64_t C, int64_t r, float eps, const float * wRm, float * Q_sl) {
    const int64_t k = blockIdx.x;
    if (k >= r) return;
    __shared__ double sh[256];
    double s = 0.0;
    for (int64_t col = threadIdx.x; col < C; col += blockDim.x) {
        const double v = (double) wRm[col * r + k];
        s += v * v;
    }
    sh[threadIdx.x] = s;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if ((int) threadIdx.x < step) sh[threadIdx.x] += sh[threadIdx.x + step];
        __syncthreads();
    }
    const double nrm = sqrt(sh[0]);
    if (nrm > (double) eps) {
        const float inv = (float) (1.0 / nrm);
        for (int64_t col = threadIdx.x; col < C; col += blockDim.x) Q_sl[col * r + k] = wRm[col * r + k] * inv;
    }
}

__global__ void k_dion_check_p_zero(int64_t n, float eps, float * wP, float * wSc) {
    __shared__ double sh[256];
    double s = 0.0;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
        const double v = (double) wP[i];
        s += v * v;
    }
    sh[threadIdx.x] = s;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if ((int) threadIdx.x < step) sh[threadIdx.x] += sh[threadIdx.x + step];
        __syncthreads();
    }
    const bool active = sh[0] > (double) eps * (double) eps;
    if (threadIdx.x == 0) wSc[1] = active ? 1.0f : 0.0f;
    if (!active) {
        for (int64_t i = threadIdx.x; i < n; i += blockDim.x) wP[i] = 0.0f;
    }
}

__global__ void k_dion_zero_p_if_inactive(int64_t n, float * wP, const float * wSc) {
    if (wSc[1] != 0.0f) return;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) wP[idx] = 0.0f;
}

__global__ void k_dion_cautious_rows(const ex_args a, int64_t l, const float * wBuf, double * rsum) {
    const int64_t row = blockIdx.x;
    __shared__ double sh[256];
    double mc = 0.0;
    for (int64_t col = threadIdx.x; col < a.C; col += blockDim.x) {
        const int64_t idx = row * a.C + col;
        if (wBuf[idx] * gfin(a, l * a.R * a.C + idx) > 0.0f) mc += 1.0;
    }
    sh[threadIdx.x] = mc;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) rsum[row] = sh[0];
}

__global__ void k_dion_cautious_reduce(int64_t R, int64_t C, const double * rsum, float * wSc) {
    __shared__ double sh[256];
    double s = 0.0;
    for (int64_t r = threadIdx.x; r < R; r += blockDim.x) s += rsum[r];
    sh[threadIdx.x] = s;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if ((int) threadIdx.x < step) sh[threadIdx.x] += sh[threadIdx.x + step];
        __syncthreads();
    }
    if (threadIdx.x == 0) wSc[0] = 1.0f / fmaxf((float) (sh[0] / ((double) R * (double) C)), 1e-8f);
}

__global__ void k_dion_apply(const ex_args a, int64_t l, float rho, const float * wBuf, const float * wSc, bool cautious) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t rc = a.R * a.C;
    if (idx >= rc) return;
    const int64_t gi = l * rc + idx;
    const float lr = a.pars[GGML_OPT_STEP_PAR_LR], wd = a.pars[GGML_OPT_STEP_PAR_WD];
    const bool cwd = a.pars[GGML_OPT_STEP_PAR_CWD] != 0.0f;
    float d = rho * wBuf[idx];
    if (cautious) {
        const float g = gfin(a, gi);
        d = (wBuf[idx] * g > 0.0f) ? (d * wSc[0]) : 0.0f;
    }
    ex_store(a, gi, ggml_opt_apply_update(ex_load(a, gi), lr, wd, cwd, d, lr * d));
}

static void ggml_cuda_opt_step_ex_dion(ggml_backend_cuda_context & ctx, const ex_args & a) {
    cudaStream_t st = ctx.stream();
    float h_pars[GGML_OPT_STEP_N_PARS];
    CUDA_CHECK(cudaMemcpyAsync(h_pars, a.pars, sizeof(h_pars), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    if (h_pars[GGML_OPT_STEP_PAR_ACTIVE] == 0.0f) return;

    const int64_t R = a.R, C = a.C, L = a.L, rc = R * C;
    const int64_t r = ggml_opt_dion_eff_rank(R, C, a.block);
    uint32_t t = 1u;
    memcpy(&t, &h_pars[GGML_OPT_STEP_PAR_STEP_U32], sizeof(uint32_t));
    if (t == 0u) t = 1u;
    const float mu  = h_pars[GGML_OPT_STEP_PAR_BETA1] != 0.0f ? h_pars[GGML_OPT_STEP_PAR_BETA1] : 0.95f;
    const float rho = h_pars[GGML_OPT_STEP_PAR_RHO] > 0.0f ? h_pars[GGML_OPT_STEP_PAR_RHO] : 0.2f;
    const float eps = h_pars[GGML_OPT_STEP_PAR_EPS] > 0.0f ? h_pars[GGML_OPT_STEP_PAR_EPS] : 1e-8f;
    const bool cautious = h_pars[GGML_OPT_STEP_PAR_CAUTIOUS] != 0.0f;
    const float scale_rc = sqrtf((float) R / (float) C);

    ggml_cuda_pool_alloc<float>  ws_f(ctx.pool(), (size_t) (rc + R * r + C * r + 4));
    ggml_cuda_pool_alloc<double> ws_d(ctx.pool(), (size_t) (R + 4));
    float * wBuf = ws_f.get();
    float * wP   = wBuf + rc;
    float * wRm  = wP + R * r;
    float * wSc  = wRm + C * r;
    double * rsum = ws_d.get();

    cublasHandle_t h = ctx.cublas_handle();
    CUBLAS_CHECK(cublasSetStream(h, st));
    CUBLAS_CHECK(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH));

    const int iR = (int) R, iC = (int) C, ir = (int) r;
    const unsigned eb_rc = (unsigned) ((rc + 255) / 256);
    const unsigned eb_cr = (unsigned) ((C * r + 255) / 256);

    for (int64_t l = 0; l < L; ++l) {
        float * M_sl = a.sf[0] + l * rc;
        float * Q_sl = a.sf[1] + l * C * r;

        k_dion_accum_m<<<eb_rc, 256, 0, st>>>(a, l);
        if (t == 1u) {
            k_rq_sketch<<<eb_cr, 256, 0, st>>>(a, l, 1u, r, Q_sl);
            k_rq_mgs<<<1, 256, 0, st>>>(Q_sl, C, r);
        }
        rm_gemm(h, false, false, iR, ir, iC, 1.0f, M_sl, iC, Q_sl, ir, 0.0f, wP, ir);
        k_dion_check_p_zero<<<1, 256, 0, st>>>(R * r, eps, wP, wSc);
        k_rq_mgs<<<1, 256, 0, st>>>(wP, R, r);
        k_dion_zero_p_if_inactive<<<(unsigned) ((R * r + 255) / 256), 256, 0, st>>>(R * r, wP, wSc);
        rm_gemm(h, true,  false, iC, ir, iR, 1.0f, M_sl, iC, wP,   ir, 0.0f, wRm, ir);
        rm_gemm(h, false, true,  iR, iC, ir, 1.0f - mu, wP, ir, wRm, ir, 0.0f, wBuf, iC);
        k_dion_ef_sub<<<eb_rc, 256, 0, st>>>(rc, M_sl, wBuf);
        k_dion_col_norm<<<(unsigned) r, 256, 0, st>>>(C, r, eps, wRm, Q_sl);
        rm_gemm(h, false, true,  iR, iC, ir, scale_rc, wP, ir, Q_sl, ir, 0.0f, wBuf, iC);
        if (cautious) {
            k_dion_cautious_rows<<<(unsigned) R, 256, 0, st>>>(a, l, wBuf, rsum);
            k_dion_cautious_reduce<<<1, 256, 0, st>>>(R, C, rsum, wSc);
        }
        k_dion_apply<<<eb_rc, 256, 0, st>>>(a, l, rho, wBuf, wSc, cautious);
    }

    CUBLAS_CHECK(cublasSetMathMode(h, CUBLAS_TF32_TENSOR_OP_MATH));
}

// =================================================================================================
// Dion3 (2025/2026) CUDA kernels: Polar Express Gram Newton-Schulz on small r x r Gram matrix
// =================================================================================================

__global__ void k_dion3_fro_norm(int64_t n, float eps, const float * B, float * wSc) {
    __shared__ double sh[256];
    double s = 0.0;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
        const double v = (double) B[i];
        s += v * v;
    }
    s = block_sum_d(s, sh);
    if (threadIdx.x == 0) {
        const bool active = s > (double) eps * (double) eps;
        wSc[1] = active ? 1.0f : 0.0f;
        wSc[2] = active ? (1.0f / ((float) sqrt(s) + GGML_OPT_NS_EPS)) : 0.0f;
    }
}

__global__ void k_dion3_scale_b0(int64_t n, const float * B, float * wB0, const float * wSc) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) wB0[i] = B[i] * wSc[2];
}

// Grid (r, r), 256 threads: double-precision Gram matrix G = B0^T B0 [r, r] and identity T = I_r
__global__ void k_dion3_gram_f64(int64_t N, int64_t r, const float * wB0, double * wG, double * wT) {
    __shared__ double sh[256];
    const int64_t i = blockIdx.x, j = blockIdx.y;
    double s = 0.0;
    for (int64_t row = threadIdx.x; row < N; row += blockDim.x) {
        s += (double) wB0[row * r + i] * (double) wB0[row * r + j];
    }
    s = block_sum_d(s, sh);
    if (threadIdx.x == 0) {
        wG[i * r + j] = s;
        wT[i * r + j] = (i == j) ? 1.0 : 0.0;
    }
}

// Single-block 256-thread parallel double-precision 5-step Polar Express on r x r Gram matrix G -> float wTf
__global__ void k_dion3_gram_polar_f64(
        int64_t r, double * wG, double * wG2, double * wW, double * wT, double * wT2, float * wTf) {
    const int64_t rr = r * r;
    double * curT = wT;
    double * nxtT = wT2;
    for (int it = 0; it < GGML_OPT_DION3_GRAM_STEPS; ++it) {
        float ak_f, bk_f, ck_f;
        ggml_opt_polar_express_coeffs(it, &ak_f, &bk_f, &ck_f);
        const double ak = (double) ak_f, bk = (double) bk_f, ck = (double) ck_f;
        for (int64_t idx = threadIdx.x; idx < rr; idx += blockDim.x) {
            const int64_t i = idx / r, j = idx % r;
            double s = 0.0;
            for (int64_t k = 0; k < r; ++k) s += wG[i * r + k] * wG[k * r + j];
            wG2[idx] = s;
        }
        __syncthreads();
        for (int64_t idx = threadIdx.x; idx < rr; idx += blockDim.x) {
            const int64_t i = idx / r, j = idx % r;
            wW[idx] = (i == j ? ak : 0.0) + bk * wG[idx] + ck * wG2[idx];
        }
        __syncthreads();
        for (int64_t idx = threadIdx.x; idx < rr; idx += blockDim.x) {
            const int64_t i = idx / r, j = idx % r;
            double st = 0.0, sg = 0.0;
            for (int64_t k = 0; k < r; ++k) {
                st += curT[i * r + k] * wW[k * r + j];
                sg += wW[i * r + k]   * wG[k * r + j];
            }
            nxtT[idx] = st;
            wG2[idx]  = sg;
        }
        __syncthreads();
        for (int64_t idx = threadIdx.x; idx < rr; idx += blockDim.x) {
            const int64_t i = idx / r, j = idx % r;
            double s = 0.0;
            for (int64_t k = 0; k < r; ++k) s += wG2[i * r + k] * wW[k * r + j];
            wG[idx] = s;
        }
        __syncthreads();
        double * tmp = curT; curT = nxtT; nxtT = tmp;
    }
    for (int64_t idx = threadIdx.x; idx < rr; idx += blockDim.x) {
        wTf[idx] = (float) curT[idx];
    }
}

__global__ void k_dion3_copy_if_active(int64_t n, const float * src, float * dst, const float * wSc) {
    if (wSc[1] == 0.0f) return;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

static void cuda_dion3_polar_gram_ortho(
        cublasHandle_t h, cudaStream_t st, const float * B, float * U, int64_t N, int64_t r, float eps,
        float * wB0, float * wTf, double * wG, double * wG2, double * wW, double * wT, double * wT2, float * wSc) {
    const int iN = (int) N, ir = (int) r;
    const int64_t nr = N * r;
    const unsigned eb_nr = (unsigned) ((nr + 255) / 256);
    k_dion3_fro_norm<<<1, 256, 0, st>>>(nr, eps, B, wSc);
    k_dion3_scale_b0<<<eb_nr, 256, 0, st>>>(nr, B, wB0, wSc);
    k_dion3_gram_f64<<<dim3((unsigned) r, (unsigned) r), 256, 0, st>>>(N, r, wB0, wG, wT);
    k_dion3_gram_polar_f64<<<1, 256, 0, st>>>(r, wG, wG2, wW, wT, wT2, wTf);
    rm_gemm(h, false, false, iN, ir, ir, 1.0f, wB0, ir, wTf, ir, 0.0f, U, ir);
}

static void ggml_cuda_opt_step_ex_dion3(ggml_backend_cuda_context & ctx, const ex_args & a) {
    cudaStream_t st = ctx.stream();
    float h_pars[GGML_OPT_STEP_N_PARS];
    CUDA_CHECK(cudaMemcpyAsync(h_pars, a.pars, sizeof(h_pars), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    if (h_pars[GGML_OPT_STEP_PAR_ACTIVE] == 0.0f) return;

    const int64_t R = a.R, C = a.C, L = a.L, rc = R * C;
    const int64_t r = ggml_opt_dion_eff_rank(R, C, a.block);
    const int64_t rr = r * r;
    const int64_t max_rc = std::max(R, C);
    uint32_t t = 1u;
    memcpy(&t, &h_pars[GGML_OPT_STEP_PAR_STEP_U32], sizeof(uint32_t));
    if (t == 0u) t = 1u;
    const float mu  = h_pars[GGML_OPT_STEP_PAR_BETA1] != 0.0f ? h_pars[GGML_OPT_STEP_PAR_BETA1] : 0.95f;
    const float rho = h_pars[GGML_OPT_STEP_PAR_RHO] > 0.0f ? h_pars[GGML_OPT_STEP_PAR_RHO] : 0.2f;
    const float eps = h_pars[GGML_OPT_STEP_PAR_EPS] > 0.0f ? h_pars[GGML_OPT_STEP_PAR_EPS] : 1e-8f;
    const bool cautious = h_pars[GGML_OPT_STEP_PAR_CAUTIOUS] != 0.0f;
    const float scale_rc = sqrtf((float) R / (float) C);

    ggml_cuda_pool_alloc<float>  ws_f(ctx.pool(), (size_t) (rc + R * r + C * r + max_rc * r + rr + 8));
    ggml_cuda_pool_alloc<double> ws_d(ctx.pool(), (size_t) (R + 5 * rr + 4));
    float * wBuf = ws_f.get();
    float * wP   = wBuf + rc;
    float * wRm  = wP   + R * r;
    float * wB0  = wRm  + C * r;
    float * wTf  = wB0  + max_rc * r;
    float * wSc  = wTf  + rr;
    double * rsum = ws_d.get();
    double * wG   = rsum + R;
    double * wG2  = wG   + rr;
    double * wW   = wG2  + rr;
    double * wT   = wW   + rr;
    double * wT2  = wT   + rr;

    cublasHandle_t h = ctx.cublas_handle();
    CUBLAS_CHECK(cublasSetStream(h, st));
    CUBLAS_CHECK(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH));

    const int iR = (int) R, iC = (int) C, ir = (int) r;
    const unsigned eb_rc = (unsigned) ((rc + 255) / 256);
    const unsigned eb_cr = (unsigned) ((C * r + 255) / 256);

    for (int64_t l = 0; l < L; ++l) {
        float * M_sl = a.sf[0] + l * rc;
        float * Q_sl = a.sf[1] + l * C * r;

        k_dion_accum_m<<<eb_rc, 256, 0, st>>>(a, l);
        if (t == 1u) {
            k_rq_sketch<<<eb_cr, 256, 0, st>>>(a, l, 1u, r, Q_sl);
            cuda_dion3_polar_gram_ortho(h, st, Q_sl, Q_sl, C, r, eps, wB0, wTf, wG, wG2, wW, wT, wT2, wSc);
        }
        rm_gemm(h, false, false, iR, ir, iC, 1.0f, M_sl, iC, Q_sl, ir, 0.0f, wP, ir);
        cuda_dion3_polar_gram_ortho(h, st, wP, wP, R, r, eps, wB0, wTf, wG, wG2, wW, wT, wT2, wSc);
        rm_gemm(h, true,  false, iC, ir, iR, 1.0f, M_sl, iC, wP,   ir, 0.0f, wRm, ir);
        rm_gemm(h, false, true,  iR, iC, ir, 1.0f - mu, wP, ir, wRm, ir, 0.0f, wBuf, iC);
        k_dion_ef_sub<<<eb_rc, 256, 0, st>>>(rc, M_sl, wBuf);
        cuda_dion3_polar_gram_ortho(h, st, wRm, wRm, C, r, eps, wB0, wTf, wG, wG2, wW, wT, wT2, wSc);
        k_dion3_copy_if_active<<<eb_cr, 256, 0, st>>>(C * r, wRm, Q_sl, wSc);
        rm_gemm(h, false, true,  iR, iC, ir, scale_rc, wP, ir, Q_sl, ir, 0.0f, wBuf, iC);
        if (cautious) {
            k_dion_cautious_rows<<<(unsigned) R, 256, 0, st>>>(a, l, wBuf, rsum);
            k_dion_cautious_reduce<<<1, 256, 0, st>>>(R, C, rsum, wSc);
        }
        k_dion_apply<<<eb_rc, 256, 0, st>>>(a, l, rho, wBuf, wSc, cautious);
    }

    CUBLAS_CHECK(cublasSetMathMode(h, CUBLAS_TF32_TENSOR_OP_MATH));
}

} // namespace

bool ggml_cuda_opt_step_ex_supported(const ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    if (x->type != GGML_TYPE_F32 && x->type != GGML_TYPE_BF16 && x->type != GGML_TYPE_F16) return false;
    if (dst->src[1]->type != GGML_TYPE_F32) return false;
    if (!ggml_is_contiguous(x) || !ggml_is_contiguous(dst->src[1])) return false;
    int32_t op[8]; memcpy(op, dst->op_params, sizeof(op));
    if (op[GGML_OPT_STEP_OP_RULE] == GGML_OPT_STEP_RULE_ADAMW8BIT || op[GGML_OPT_STEP_OP_RULE] == GGML_OPT_STEP_RULE_ADAMW4BIT ||
        op[GGML_OPT_STEP_OP_RULE] == GGML_OPT_STEP_RULE_LION8BIT  || op[GGML_OPT_STEP_OP_RULE] == GGML_OPT_STEP_RULE_LION4BIT) {
        const int B = op[GGML_OPT_STEP_OP_BLOCK];
        if (B < 32 || B > 1024 || (B & (B - 1))) return false;
    }
    if (op[GGML_OPT_STEP_OP_RULE] == GGML_OPT_STEP_RULE_RESQADAM || op[GGML_OPT_STEP_OP_RULE] == GGML_OPT_STEP_RULE_DION ||
        op[GGML_OPT_STEP_OP_RULE] == GGML_OPT_STEP_RULE_DION3) {
        const int r = op[GGML_OPT_STEP_OP_BLOCK];
        if (r < 1 || r > 1024) return false;
    }
    if (op[GGML_OPT_STEP_OP_RULE] == GGML_OPT_STEP_RULE_APOLLO) {
        const int r = op[GGML_OPT_STEP_OP_BLOCK];
        if (r < 0 || r > 1024) return false;
    }
    return true;
}

void ggml_cuda_opt_step_ex(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ex_args a = {};
    const ggml_tensor * x = dst->src[0];
    a.x = x->data;
    a.xtype = x->type == GGML_TYPE_F32 ? 0 : (x->type == GGML_TYPE_BF16 ? 1 : 2);
    a.g = (const float *) dst->src[1]->data;
    a.pars = (const float *) dst->src[2]->data;
    a.master = dst->src[3] ? (float *) dst->src[3]->data : nullptr;
    int32_t op[8]; memcpy(op, dst->op_params, sizeof(op));
    a.rule = op[GGML_OPT_STEP_OP_RULE]; a.round = op[GGML_OPT_STEP_OP_ROUND];
    a.seed = (uint32_t) op[GGML_OPT_STEP_OP_SEED]; a.salt = (uint32_t) op[GGML_OPT_STEP_OP_SALT];
    a.off  = (uint64_t) (uint32_t) op[GGML_OPT_STEP_OP_OFF_LO] | ((uint64_t) (uint32_t) op[GGML_OPT_STEP_OP_OFF_HI] << 32);
    a.block = op[GGML_OPT_STEP_OP_BLOCK];
    a.n = ggml_nelements(x);
    a.C = x->ne[0]; a.R = x->ne[1]; a.L = x->ne[2]*x->ne[3];
    for (int k = 0; k < 4; ++k) {
        const ggml_tensor * s = dst->src[4 + k];
        a.sf[k] = s ? (float *) s->data : nullptr;
        a.si[k] = s ? (int8_t *) s->data : nullptr;
    }
    a.m = std::min(a.R, a.C); a.nn = std::max(a.R, a.C); a.tall = a.R > a.C;
    cudaStream_t st = ctx.stream();
    switch (a.rule) {
        case GGML_OPT_STEP_RULE_ADAMW:
        case GGML_OPT_STEP_RULE_SGDM:
        case GGML_OPT_STEP_RULE_LION:
        case GGML_OPT_STEP_RULE_ADOPT:
        case GGML_OPT_STEP_RULE_MARS_M:
        case GGML_OPT_STEP_RULE_SCHEDULE_FREE:
            k_elementwise<<<(unsigned) ((a.n + 255)/256), 256, 0, st>>>(a);
            break;
        case GGML_OPT_STEP_RULE_ADAFACTOR: {
            const dim3 gr((unsigned) a.R, (unsigned) a.L);
            k_af_rows<<<gr, 256, 0, st>>>(a);
            k_af_cols<<<dim3((unsigned) ((a.C + 127)/128), (unsigned) a.L), 128, 0, st>>>(a);
            k_af_rmean<<<(unsigned) a.L, 256, 0, st>>>(a);
            k_af_rowsq<<<gr, 256, 0, st>>>(a);
            k_af_scale<<<(unsigned) a.L, 256, 0, st>>>(a);
            k_af_apply<<<(unsigned) ((a.n + 255)/256), 256, 0, st>>>(a);
        } break;
        case GGML_OPT_STEP_RULE_MEQMUON:
        case GGML_OPT_STEP_RULE_NORMUON:
            ggml_cuda_opt_step_ex_matrix(ctx, a);
            break;
        case GGML_OPT_STEP_RULE_RESQADAM:
            ggml_cuda_opt_step_ex_resqadam(ctx, a);
            break;
        case GGML_OPT_STEP_RULE_ADAMW8BIT:
            k_adamw8<<<(unsigned) ((a.n + a.block - 1)/a.block), a.block, 0, st>>>(a);
            break;
        case GGML_OPT_STEP_RULE_ADAMW4BIT:
            k_adamw4<<<(unsigned) ((a.n + a.block - 1)/a.block), a.block, 0, st>>>(a);
            break;
        case GGML_OPT_STEP_RULE_LION8BIT:
            k_lion8<<<(unsigned) ((a.n + a.block - 1)/a.block), a.block, 0, st>>>(a);
            break;
        case GGML_OPT_STEP_RULE_LION4BIT:
            k_lion4<<<(unsigned) ((a.n + a.block - 1)/a.block), a.block, 0, st>>>(a);
            break;
        case GGML_OPT_STEP_RULE_APOLLO:
            ggml_cuda_opt_step_ex_apollo(ctx, a);
            break;
        case GGML_OPT_STEP_RULE_DION:
            ggml_cuda_opt_step_ex_dion(ctx, a);
            break;
        case GGML_OPT_STEP_RULE_DION3:
            ggml_cuda_opt_step_ex_dion3(ctx, a);
            break;
        default: GGML_ABORT("opt_step_ex: unknown rule");
    }
}
