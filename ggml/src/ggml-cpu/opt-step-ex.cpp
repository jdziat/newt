// CPU reference of GGML_OP_OPT_STEP_EX (see ggml/src/ggml-opt-step.h). The CUDA kernels must agree with this file.
#include "ggml-cpu.h"
#include "ggml-impl.h"
#include "ggml-opt-step.h"
#include "ops.h"
#include "common.h"
#include "vec.h"
#include "ggml-cpu-impl.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace {

struct step_ctx {
    ggml_tensor * dst;
    ggml_tensor * x;        // parameter
    const float * g;
    float       * master;   // or nullptr
    const float * pars;
    int   rule, round;
    uint32_t seed, salt, step;
    uint64_t off;
    int   block;
    float * st_f[4];
    int8_t * st_i[4];
};

inline float load_x(const step_ctx & c, int64_t i) {
    if (c.master) return c.master[i];
    switch (c.x->type) {
        case GGML_TYPE_F32:  return ((const float *) c.x->data)[i];
        case GGML_TYPE_BF16: return ggml_opt_bf16_to_f32(((const uint16_t *) c.x->data)[i]);
        default:             return ggml_opt_f16_to_f32(((const uint16_t *) c.x->data)[i]);
    }
}

// write the new value of element i: the master copy keeps x exactly; the parameter gets round-to-nearest (master) or the configured rounding
inline void store_x(const step_ctx & c, int64_t i, float v) {
    if (c.master) c.master[i] = v;
    const bool sr = !c.master && c.round == GGML_OPT_STEP_ROUND_STOCHASTIC;
    switch (c.x->type) {
        case GGML_TYPE_F32:  ((float *) c.x->data)[i] = v; break;
        case GGML_TYPE_BF16: ((uint16_t *) c.x->data)[i] = sr ? ggml_opt_f32_to_bf16_sr(v, ggml_opt_sr_rand(c.seed, c.salt, c.step, 0, c.off + i)) : ggml_opt_f32_to_bf16_rn(v); break;
        default:             ((uint16_t *) c.x->data)[i] = sr ? ggml_opt_f32_to_f16_sr(v, ggml_opt_sr_rand(c.seed, c.salt, c.step, 0, c.off + i)) : ggml_opt_f32_to_f16_rn(v); break;
    }
}

void run_elementwise(const step_ctx & c, int64_t i0, int64_t i1) {
    const float lr = c.pars[GGML_OPT_STEP_PAR_LR], wd = c.pars[GGML_OPT_STEP_PAR_WD];
    const float b1 = c.pars[GGML_OPT_STEP_PAR_BETA1], b2 = c.pars[GGML_OPT_STEP_PAR_BETA2];
    const float keep = 1.0f - lr*wd;
    for (int64_t i = i0; i < i1; ++i) {
        const float g = c.g[i];
        if (!std::isfinite(g)) continue;
        float x = load_x(c, i);
        switch (c.rule) {
            case GGML_OPT_STEP_RULE_ADAMW: {
                float * m = c.st_f[0]; float * v = c.st_f[1];
                m[i] = m[i]*b1 + g*(1.0f - b1);
                v[i] = v[i]*b2 + g*g*(1.0f - b2);
                const float mh = m[i]*c.pars[GGML_OPT_STEP_PAR_BETA1H];
                const float vh = sqrtf(v[i]*c.pars[GGML_OPT_STEP_PAR_BETA2H]) + c.pars[GGML_OPT_STEP_PAR_EPS];
                x = x*keep - lr*mh/vh;
            } break;
            case GGML_OPT_STEP_RULE_SGDM: {
                float * buf = c.st_f[0];
                buf[i] = c.pars[GGML_OPT_STEP_PAR_MOMENTUM]*buf[i] + g;
                x = x*keep - lr*buf[i];
            } break;
            case GGML_OPT_STEP_RULE_LION: {
                float * m = c.st_f[0];
                const float cc = m[i]*b1 + g*(1.0f - b1);
                const float s  = cc > 0.0f ? 1.0f : (cc < 0.0f ? -1.0f : 0.0f);
                x = x*keep - lr*s;
                m[i] = m[i]*b2 + g*(1.0f - b2);
            } break;
            default: GGML_ABORT("opt_step_ex: not an elementwise rule");
        }
        store_x(c, i, x);
    }
}

void run_elementwise_cautious(const step_ctx & c, int64_t n, int64_t b0, int64_t b1_) {
    const float lr = c.pars[GGML_OPT_STEP_PAR_LR], wd = c.pars[GGML_OPT_STEP_PAR_WD];
    const float b1 = c.pars[GGML_OPT_STEP_PAR_BETA1], b2 = c.pars[GGML_OPT_STEP_PAR_BETA2];
    const float eps = c.pars[GGML_OPT_STEP_PAR_EPS];
    const float keep = 1.0f - lr*wd;
    float upd[256], gv[256];
    bool fin[256];
    for (int64_t b = b0; b < b1_; ++b) {
        const int64_t lo = b*256, hi = std::min<int64_t>(n, lo + 256);
        const int cnt = (int) (hi - lo);
        float msum = 0.0f;
        for (int j = 0; j < cnt; ++j) {
            const int64_t i = lo + j;
            const float g = c.g[i];
            fin[j] = std::isfinite(g);
            gv[j] = fin[j] ? g : 0.0f;
            float u = 0.0f;
            if (fin[j]) {
                switch (c.rule) {
                    case GGML_OPT_STEP_RULE_ADAMW: {
                        float * m = c.st_f[0]; float * v = c.st_f[1];
                        m[i] = m[i]*b1 + g*(1.0f - b1);
                        v[i] = v[i]*b2 + g*g*(1.0f - b2);
                        const float mh = m[i]*c.pars[GGML_OPT_STEP_PAR_BETA1H];
                        const float vh = sqrtf(v[i]*c.pars[GGML_OPT_STEP_PAR_BETA2H]) + eps;
                        u = mh/vh;
                    } break;
                    case GGML_OPT_STEP_RULE_SGDM: {
                        float * buf = c.st_f[0];
                        buf[i] = c.pars[GGML_OPT_STEP_PAR_MOMENTUM]*buf[i] + g;
                        u = buf[i];
                    } break;
                    case GGML_OPT_STEP_RULE_LION: {
                        float * m = c.st_f[0];
                        const float cc = m[i]*b1 + g*(1.0f - b1);
                        u = cc > 0.0f ? 1.0f : (cc < 0.0f ? -1.0f : 0.0f);
                        m[i] = m[i]*b2 + g*(1.0f - b2);
                    } break;
                    default: GGML_ABORT("opt_step_ex: not an elementwise rule");
                }
            }
            upd[j] = u;
            if (u * gv[j] > 0.0f) msum += 1.0f;
        }
        const float c_scale = 1.0f / std::max(msum / (float) cnt, 1e-8f);
        for (int j = 0; j < cnt; ++j) {
            if (!fin[j]) continue;
            const int64_t i = lo + j;
            const float u = (upd[j] * gv[j] > 0.0f) ? upd[j] * c_scale : 0.0f;
            store_x(c, i, load_x(c, i)*keep - lr*u);
        }
    }
}

void run_adafactor(const step_ctx & c, int64_t C, int64_t R, int64_t L) {
    const float lr = c.pars[GGML_OPT_STEP_PAR_LR], wd = c.pars[GGML_OPT_STEP_PAR_WD];
    const float d  = c.pars[GGML_OPT_STEP_PAR_CLIP_D];
    // the BETA2 slot of an Adafactor vector is the decay exponent c (adafactor.decay, 0 = 0.8), not Adam's beta2
    const float decay = c.pars[GGML_OPT_STEP_PAR_BETA2] > 0.0f ? c.pars[GGML_OPT_STEP_PAR_BETA2] : 0.8f;
    const float beta = 1.0f - powf(c.pars[GGML_OPT_STEP_PAR_STEP_F], -decay);
    const float keep = 1.0f - lr*wd;
    for (int64_t l = 0; l < L; ++l) {
        const float * g = c.g + l*R*C;
        float * row = c.st_f[0] + l*R;
        float * col = c.st_f[1] + l*C;
        float * scr = c.st_f[2] + l*(R + 2);
        auto G = [&](int64_t r, int64_t cc) { const float v = g[r*C + cc]; return std::isfinite(v) ? v : 0.0f; };
        for (int64_t r = 0; r < R; ++r) {
            double s = 0;
            for (int64_t cc = 0; cc < C; ++cc) { const float v = G(r, cc); s += v*v + 1e-30f; }
            row[r] = row[r]*beta + (float) (s/C)*(1.0f - beta);
        }
        for (int64_t cc = 0; cc < C; ++cc) {
            double s = 0;
            for (int64_t r = 0; r < R; ++r) { const float v = G(r, cc); s += v*v + 1e-30f; }
            col[cc] = col[cc]*beta + (float) (s/R)*(1.0f - beta);
        }
        double rs = 0;
        for (int64_t r = 0; r < R; ++r) rs += row[r];
        const float rmean = std::max((float) (rs/R), 1e-30f);
        scr[R] = rmean;
        // col / mean(row) first (an expert no token reached has row, col ~ 1e-30: the product underflows, the quotient does not)
        double sq = 0;
        for (int64_t r = 0; r < R; ++r) {
            double s = 0;
            for (int64_t cc = 0; cc < C; ++cc) {
                const float v = row[r]*(col[cc]/rmean);
                const float u = G(r, cc)/sqrtf(std::max(v, 1e-30f));
                s += (double) u*u;
            }
            scr[r] = (float) s;
            sq += s;
        }
        const float rms = (float) sqrt(sq/((double) R*C));
        const float scale = 1.0f/std::max(rms/d, 1.0f);
        scr[R + 1] = scale;
        for (int64_t r = 0; r < R; ++r) {
            for (int64_t cc = 0; cc < C; ++cc) {
                const int64_t i = l*R*C + r*C + cc;
                const float v = row[r]*(col[cc]/rmean);
                const float u = G(r, cc)/sqrtf(std::max(v, 1e-30f));
                store_x(c, i, load_x(c, i)*keep - lr*u*scale);
            }
        }
    }
}

void run_adamw8(const step_ctx & c, int64_t n, int64_t b0, int64_t b1_) {
    const float lr = c.pars[GGML_OPT_STEP_PAR_LR], wd = c.pars[GGML_OPT_STEP_PAR_WD];
    const float be1 = c.pars[GGML_OPT_STEP_PAR_BETA1], be2 = c.pars[GGML_OPT_STEP_PAR_BETA2];
    const float eps = c.pars[GGML_OPT_STEP_PAR_EPS];
    const bool cautious = c.pars[GGML_OPT_STEP_PAR_CAUTIOUS] != 0.0f;
    const float keep = 1.0f - lr*wd;
    const int B = c.block;
    int8_t * mq = c.st_i[0]; float * ms = c.st_f[1]; uint8_t * vq = (uint8_t *) c.st_i[2]; float * vs = c.st_f[3];
    std::vector<float> m(B), v(B), gv(B), upd(B);
    for (int64_t b = b0; b < b1_; ++b) {
        const int64_t lo = b*B, hi = std::min<int64_t>(n, lo + B);
        const int cnt = (int) (hi - lo);
        float am = 0, av = 0;
        for (int64_t i = lo; i < hi; ++i) {
            float g = c.g[i]; if (!std::isfinite(g)) g = 0.0f;
            gv[i - lo] = g;
            const float mo = ggml_opt_q8_decode(mq[i], ms[b], 127.0f);
            const float vo = ggml_opt_q8_decode(vq[i], vs[b], 255.0f);
            m[i - lo] = mo + (g - mo)*(1.0f - be1);
            v[i - lo] = vo*be2 + g*g*(1.0f - be2);
            am = std::max(am, fabsf(m[i - lo]));
            av = std::max(av, v[i - lo]);
        }
        const float vfloor = GGML_OPT_Q8_V_FLOOR*av;
        float msum = 0.0f;
        for (int64_t i = lo; i < hi; ++i) {
            const int j = (int) (i - lo);
            mq[i] = (int8_t) ggml_opt_q8_encode(m[j], am, 127.0f, true,  ggml_opt_sr_rand(c.seed, c.salt, c.step, 1, c.off + i));
            vq[i] = (uint8_t) ggml_opt_q8_encode(v[j], av, 255.0f, false, ggml_opt_sr_rand(c.seed, c.salt, c.step, 2, c.off + i));
            const float denom = sqrtf(std::max(v[j], vfloor)*c.pars[GGML_OPT_STEP_PAR_BETA2H]) + eps;
            const float u = c.pars[GGML_OPT_STEP_PAR_BETA1H]*m[j]/denom;
            upd[j] = u;
            if (cautious && u * gv[j] > 0.0f) msum += 1.0f;
        }
        const float c_scale = cautious ? (1.0f / std::max(msum / (float) cnt, 1e-8f)) : 1.0f;
        for (int64_t i = lo; i < hi; ++i) {
            const int j = (int) (i - lo);
            const float u = cautious ? ((upd[j] * gv[j] > 0.0f) ? upd[j] * c_scale : 0.0f) : upd[j];
            store_x(c, i, load_x(c, i)*keep - lr*u);
        }
        ms[b] = am; vs[b] = av;
        for (int64_t i = hi; i < lo + B; ++i) { mq[i] = 0; vq[i] = 0; }   // padding codes
    }
}

// ZIP-SR 4-bit AdamW (arXiv 2610.12444): NF4 first moment + zero-inclusive 4-bit second moment with preconditioner-space SR
void run_adamw4(const step_ctx & c, int64_t n, int64_t b0, int64_t b1_) {
    const float lr = c.pars[GGML_OPT_STEP_PAR_LR], wd = c.pars[GGML_OPT_STEP_PAR_WD];
    const float be1 = c.pars[GGML_OPT_STEP_PAR_BETA1], be2 = c.pars[GGML_OPT_STEP_PAR_BETA2];
    const float eps = c.pars[GGML_OPT_STEP_PAR_EPS];
    const float b1h = c.pars[GGML_OPT_STEP_PAR_BETA1H], b2h = c.pars[GGML_OPT_STEP_PAR_BETA2H];
    const float inv_sqrt_bc2 = sqrtf(b2h);
    const bool cautious = c.pars[GGML_OPT_STEP_PAR_CAUTIOUS] != 0.0f;
    const float keep = 1.0f - lr*wd;
    const int B = c.block;
    uint8_t * mq4 = (uint8_t *) c.st_i[0]; float * ms = c.st_f[1];
    uint8_t * vq4 = (uint8_t *) c.st_i[2]; float * vs = c.st_f[3];
    std::vector<float> m(B), v(B), gv(B), upd(B);
    std::vector<uint8_t> mc(B), vc(B);
    for (int64_t b = b0; b < b1_; ++b) {
        const int64_t lo = b*B, hi = std::min<int64_t>(n, lo + B);
        const int cnt = (int) (hi - lo);
        float am = 0.0f, av = 0.0f;
        for (int j = 0; j < cnt; ++j) {
            const int64_t i = lo + j;
            float g = c.g[i]; if (!std::isfinite(g)) g = 0.0f;
            gv[j] = g;
            const int64_t byte_idx = i >> 1;
            const int shift = (i & 1) ? 4 : 0;
            const int mcode = (mq4[byte_idx] >> shift) & 15;
            const int vcode = (vq4[byte_idx] >> shift) & 15;
            const float mo = ggml_opt_nf4_decode(mcode, ms[b]);
            const float vo = ggml_opt_v4_decode(vcode, vs[b]);
            m[j] = mo*be1 + g*(1.0f - be1);
            v[j] = vo*be2 + g*g*(1.0f - be2);
            am = std::max(am, fabsf(m[j]));
            av = std::max(av, v[j]);
        }
        float msum = 0.0f;
        for (int j = 0; j < cnt; ++j) {
            const int64_t i = lo + j;
            const float denom = sqrtf(std::max(v[j], 0.0f)*b2h) + eps;
            const float u = b1h*m[j]/denom;
            upd[j] = u;
            if (cautious && u * gv[j] > 0.0f) msum += 1.0f;
            mc[j] = (uint8_t) ggml_opt_nf4_encode(m[j], am);
            vc[j] = (uint8_t) ggml_opt_v4_encode_zipsr(v[j], av, inv_sqrt_bc2, eps, ggml_opt_sr_rand(c.seed, c.salt, c.step, 2, c.off + i));
        }
        for (int j = cnt; j < B; ++j) { mc[j] = 7; vc[j] = 0; }
        const float c_scale = cautious ? (1.0f / std::max(msum / (float) cnt, 1e-8f)) : 1.0f;
        for (int j = 0; j < cnt; ++j) {
            const int64_t i = lo + j;
            const float u = cautious ? ((upd[j] * gv[j] > 0.0f) ? upd[j] * c_scale : 0.0f) : upd[j];
            store_x(c, i, load_x(c, i)*keep - lr*u);
        }
        for (int j = 0; j < B; j += 2) {
            const int64_t byte_idx = (lo + j) >> 1;
            mq4[byte_idx] = (uint8_t) ((mc[j] & 15) | ((mc[j + 1] & 15) << 4));
            vq4[byte_idx] = (uint8_t) ((vc[j] & 15) | ((vc[j + 1] & 15) << 4));
        }
        ms[b] = am; vs[b] = av;
    }
}

void run_lion8(const step_ctx & c, int64_t n, int64_t b0, int64_t b1_) {
    const float lr = c.pars[GGML_OPT_STEP_PAR_LR], wd = c.pars[GGML_OPT_STEP_PAR_WD];
    const float be1 = c.pars[GGML_OPT_STEP_PAR_BETA1], be2 = c.pars[GGML_OPT_STEP_PAR_BETA2];
    const bool cautious = c.pars[GGML_OPT_STEP_PAR_CAUTIOUS] != 0.0f;
    const float keep = 1.0f - lr*wd;
    const int B = c.block;
    int8_t * mq = c.st_i[0]; float * ms = c.st_f[1];
    std::vector<float> m(B), gv(B), upd(B);
    for (int64_t b = b0; b < b1_; ++b) {
        const int64_t lo = b*B, hi = std::min<int64_t>(n, lo + B);
        const int cnt = (int) (hi - lo);
        float am = 0.0f, msum = 0.0f;
        for (int j = 0; j < cnt; ++j) {
            const int64_t i = lo + j;
            float g = c.g[i]; if (!std::isfinite(g)) g = 0.0f;
            gv[j] = g;
            const float mo = ggml_opt_q8_decode(mq[i], ms[b], 127.0f);
            const float cc = mo*be1 + g*(1.0f - be1);
            const float u  = cc > 0.0f ? 1.0f : (cc < 0.0f ? -1.0f : 0.0f);
            upd[j] = u;
            if (cautious && u * g > 0.0f) msum += 1.0f;
            m[j] = mo*be2 + g*(1.0f - be2);
            am = std::max(am, fabsf(m[j]));
        }
        const float c_scale = cautious ? (1.0f / std::max(msum / (float) cnt, 1e-8f)) : 1.0f;
        for (int j = 0; j < cnt; ++j) {
            const int64_t i = lo + j;
            mq[i] = (int8_t) ggml_opt_q8_encode(m[j], am, 127.0f, true, ggml_opt_sr_rand(c.seed, c.salt, c.step, 1, c.off + i));
            const float u = cautious ? ((upd[j] * gv[j] > 0.0f) ? upd[j] * c_scale : 0.0f) : upd[j];
            store_x(c, i, load_x(c, i)*keep - lr*u);
        }
        ms[b] = am;
        for (int64_t i = hi; i < lo + B; ++i) mq[i] = 0;
    }
}

void run_lion4(const step_ctx & c, int64_t n, int64_t b0, int64_t b1_) {
    const float lr = c.pars[GGML_OPT_STEP_PAR_LR], wd = c.pars[GGML_OPT_STEP_PAR_WD];
    const float be1 = c.pars[GGML_OPT_STEP_PAR_BETA1], be2 = c.pars[GGML_OPT_STEP_PAR_BETA2];
    const bool cautious = c.pars[GGML_OPT_STEP_PAR_CAUTIOUS] != 0.0f;
    const float keep = 1.0f - lr*wd;
    const int B = c.block;
    uint8_t * mq4 = (uint8_t *) c.st_i[0]; float * ms = c.st_f[1];
    std::vector<float> m(B), gv(B), upd(B);
    std::vector<uint8_t> mc(B);
    for (int64_t b = b0; b < b1_; ++b) {
        const int64_t lo = b*B, hi = std::min<int64_t>(n, lo + B);
        const int cnt = (int) (hi - lo);
        float am = 0.0f, msum = 0.0f;
        for (int j = 0; j < cnt; ++j) {
            const int64_t i = lo + j;
            float g = c.g[i]; if (!std::isfinite(g)) g = 0.0f;
            gv[j] = g;
            const int64_t byte_idx = i >> 1;
            const int shift = (i & 1) ? 4 : 0;
            const float mo = ggml_opt_nf4_decode((mq4[byte_idx] >> shift) & 15, ms[b]);
            const float cc = mo*be1 + g*(1.0f - be1);
            const float u  = cc > 0.0f ? 1.0f : (cc < 0.0f ? -1.0f : 0.0f);
            upd[j] = u;
            if (cautious && u * g > 0.0f) msum += 1.0f;
            m[j] = mo*be2 + g*(1.0f - be2);
            am = std::max(am, fabsf(m[j]));
        }
        for (int j = 0; j < cnt; ++j) mc[j] = (uint8_t) ggml_opt_nf4_encode(m[j], am);
        for (int j = cnt; j < B; ++j) mc[j] = 7;
        const float c_scale = cautious ? (1.0f / std::max(msum / (float) cnt, 1e-8f)) : 1.0f;
        for (int j = 0; j < cnt; ++j) {
            const int64_t i = lo + j;
            const float u = cautious ? ((upd[j] * gv[j] > 0.0f) ? upd[j] * c_scale : 0.0f) : upd[j];
            store_x(c, i, load_x(c, i)*keep - lr*u);
        }
        for (int j = 0; j < B; j += 2) {
            const int64_t byte_idx = (lo + j) >> 1;
            mq4[byte_idx] = (uint8_t) ((mc[j] & 15) | ((mc[j + 1] & 15) << 4));
        }
        ms[b] = am;
    }
}

// ---- matrix rules: MeqMuon / NorMuon (docs/littlebit/qat.md "Muon family"; reference scripts/littlebit/qat_opt.py) -----------------------
// One [R, C] slice per leading index. All threads cooperate on one slice at a time through the work buffer (ggml_opt_step_ex_work_floats):
// every output element of every GEMM is one fixed-order dot / axpy chain owned by one thread, so the bits do not depend on the thread count.
// Reductions over a whole matrix run redundantly on every thread in a fixed order (they are O(R*C), the GEMMs are O(m^2 n)).
struct mat_ws {
    float * Y; float * Yn; float * A; float * B; float * rr; float * cc;
};

// the Newton-Schulz iteration on Y [m, n] (m <= n) in place (Y is swapped with Yn: returns the buffer that holds the result)
float * ns5(const ggml_compute_params * params, mat_ws & w, int64_t m, int64_t n, int64_t i0, int64_t i1) {
    float * Y = w.Y; float * Yn = w.Yn;
    // Frobenius normalisation, the same double sum on every thread
    double ss = 0;
    for (int64_t i = 0; i < m*n; ++i) ss += (double) Y[i]*Y[i];
    const float inv = 1.0f/((float) sqrt(ss) + GGML_OPT_NS_EPS);
    ggml_barrier(params->threadpool);   // everyone has read Y
    for (int64_t i = i0; i < i1; ++i) for (int64_t j = 0; j < n; ++j) Y[i*n + j] *= inv;
    ggml_barrier(params->threadpool);
    for (int it = 0; it < GGML_OPT_NS_STEPS; ++it) {
        for (int64_t i = i0; i < i1; ++i) for (int64_t j = 0; j < m; ++j) ggml_vec_dot_f32((int) n, &w.A[i*m + j], 0, Y + i*n, 0, Y + j*n, 0, 1);
        ggml_barrier(params->threadpool);
        for (int64_t i = i0; i < i1; ++i) {
            for (int64_t j = 0; j < m; ++j) {
                float a2; ggml_vec_dot_f32((int) m, &a2, 0, w.A + i*m, 0, w.A + j*m, 0, 1);   // A is symmetric: row j == column j
                w.B[i*m + j] = GGML_OPT_NS_B*w.A[i*m + j] + GGML_OPT_NS_C*a2;
            }
        }
        ggml_barrier(params->threadpool);
        for (int64_t i = i0; i < i1; ++i) {
            float * out = Yn + i*n;
            for (int64_t j = 0; j < n; ++j) out[j] = GGML_OPT_NS_A*Y[i*n + j];
            for (int64_t k = 0; k < m; ++k) ggml_vec_mad_f32((int) n, out, Y + k*n, w.B[i*m + k]);
        }
        ggml_barrier(params->threadpool);
        std::swap(Y, Yn);
    }
    return Y;
}

float cv_nonzero(const float * x, int64_t k) {
    int64_t cnt = 0; double sum = 0;
    for (int64_t i = 0; i < k; ++i) if (x[i] > 0.0f) { ++cnt; sum += x[i]; }
    const double mean = sum/(double) std::max<int64_t>(cnt, 1);
    double var = 0;
    for (int64_t i = 0; i < k; ++i) if (x[i] > 0.0f) { const double d = x[i] - mean; var += d*d; }
    var /= (double) std::max<int64_t>(cnt, 1);
    return (float) (sqrt(var)/std::max(mean, 1e-30));
}

void run_matrix(const step_ctx & c, const ggml_compute_params * params, int64_t C, int64_t R, int64_t L) {
    const int ith = params->ith, nth = params->nth;
    const float lr = c.pars[GGML_OPT_STEP_PAR_LR], wd = c.pars[GGML_OPT_STEP_PAR_WD];
    const float b1 = c.pars[GGML_OPT_STEP_PAR_BETA1], b2 = c.pars[GGML_OPT_STEP_PAR_BETA2];
    const float eps = c.pars[GGML_OPT_STEP_PAR_EPS], rho = c.pars[GGML_OPT_STEP_PAR_RHO];
    const float keep = 1.0f - lr*wd;
    const bool meq = c.rule == GGML_OPT_STEP_RULE_MEQMUON;
    const bool tall = R > C;                     // NS5 works on the thin side: Y is C x R then
    const int64_t m = std::min(R, C), n = std::max(R, C);
    mat_ws w;
    float * wd_ = (float *) params->wdata;
    w.Y = wd_; w.Yn = w.Y + m*n; w.A = w.Yn + m*n; w.B = w.A + m*m; w.rr = w.B + m*m; w.cc = w.rr + R;
    auto rows = [&](int64_t total, int64_t & i0, int64_t & i1) { const int64_t per = (total + nth - 1)/nth; i0 = std::min(total, per*ith); i1 = std::min(total, per*(ith + 1)); };
    int64_t r0, r1, m0, m1, c0, c1;
    rows(R, r0, r1); rows(m, m0, m1); rows(C, c0, c1);
    for (int64_t l = 0; l < L; ++l) {
        const float * g = c.g + l*R*C;
        float * mom = c.st_f[0] + l*R*C;
        // 1. momentum, written into Y (transposed when the matrix is tall)
        for (int64_t r = r0; r < r1; ++r) {
            for (int64_t cc = 0; cc < C; ++cc) {
                float gg = g[r*C + cc]; if (!std::isfinite(gg)) gg = 0.0f;
                const float mo = meq ? b1*mom[r*C + cc] + gg : b1*mom[r*C + cc] + (1.0f - b1)*gg;
                mom[r*C + cc] = mo;
                (tall ? w.Y[cc*R + r] : w.Y[r*C + cc]) = mo;
            }
        }
        ggml_barrier(params->threadpool);
        const float * O = ns5(params, w, m, n, m0, m1);   // O is [m, n]; the matrix element (r, cc) is O[tall ? cc*R + r : r*C + cc]
        auto Oat = [&](int64_t r, int64_t cc) { return tall ? O[cc*R + r] : O[r*C + cc]; };
        if (meq) {
            for (int64_t r = r0; r < r1; ++r) { double s = 0; for (int64_t cc = 0; cc < C; ++cc) { const float o = Oat(r, cc); s += (double) o*o; } w.rr[r] = (float) sqrt(s/(double) C); }
            for (int64_t cc = c0; cc < c1; ++cc) { double s = 0; for (int64_t r = 0; r < R; ++r) { const float o = Oat(r, cc); s += (double) o*o; } w.cc[cc] = (float) sqrt(s/(double) R); }
            ggml_barrier(params->threadpool);
            const bool use_rows = cv_nonzero(w.rr, R) >= cv_nonzero(w.cc, C);
            for (int64_t r = r0; r < r1; ++r) {
                for (int64_t cc = 0; cc < C; ++cc) {
                    const float d = use_rows ? (w.rr[r] > 0.0f ? w.rr[r] : 1.0f) : (w.cc[cc] > 0.0f ? w.cc[cc] : 1.0f);
                    const int64_t i = l*R*C + r*C + cc;
                    store_x(c, i, load_x(c, i)*keep - lr*rho*(Oat(r, cc)/d));
                }
            }
        } else {
            float * v = c.st_f[1] + l*R;
            for (int64_t r = r0; r < r1; ++r) {
                double s = 0; for (int64_t cc = 0; cc < C; ++cc) { const float o = Oat(r, cc); s += (double) o*o; }
                v[r] = b2*v[r] + (float) (s/(double) C)*(1.0f - b2);
                const float den = sqrtf(v[r]) + eps;
                double f = 0; for (int64_t cc = 0; cc < C; ++cc) { const float oh = Oat(r, cc)/den; f += (double) oh*oh; }
                w.rr[r] = (float) f;
            }
            ggml_barrier(params->threadpool);
            double fs = 0; for (int64_t r = 0; r < R; ++r) fs += w.rr[r];
            const float eta = rho*lr*sqrtf((float) R*(float) C)/std::max((float) sqrt(fs), 1e-30f);
            for (int64_t r = r0; r < r1; ++r) {
                const float den = sqrtf(v[r]) + eps;
                for (int64_t cc = 0; cc < C; ++cc) {
                    const int64_t i = l*R*C + r*C + cc;
                    store_x(c, i, load_x(c, i)*keep - (Oat(r, cc)/den)*eta);
                }
            }
        }
        ggml_barrier(params->threadpool);   // the work buffer is reused by the next slice
    }
}

// ---- ResQAdam (arXiv 2611.08924, Algorithms 1-3 & Appendix A) ---------------------------------------------------------------------------
// Persistent state per [R, C] slice (L leading slices):
//   st[0] (BF16 [L*R*C]):   dense momentum M_t
//   st[1] (F32  [L*R*r]):   left singular basis U_t (row-major [R, r])
//   st[2] (F32  [L*C*r]):   right singular basis V_t (row-major [C, r])
//   st[3] (F32  [2*L*r*r]): projected Adam moments [m_sub, v_sub] ([r, r] each)
// Every reduction uses per-row sums or fixed-order loops so 1-thread and N-thread runs are bit-identical.

static void rq_mgs_orthonormalise(float * Q, int64_t N, int64_t r) {
    for (int64_t j = 0; j < r; ++j) {
        for (int pass = 0; pass < 2; ++pass) {
            for (int64_t p = 0; p < j; ++p) {
                double dot = 0.0;
                for (int64_t i = 0; i < N; ++i) dot += (double) Q[i*r + p] * (double) Q[i*r + j];
                const float d = (float) dot;
                for (int64_t i = 0; i < N; ++i) Q[i*r + j] -= d * Q[i*r + p];
            }
        }
        double nrm = 0.0;
        for (int64_t i = 0; i < N; ++i) nrm += (double) Q[i*r + j] * (double) Q[i*r + j];
        nrm = sqrt(nrm);
        if (nrm > 1e-12) {
            const float inv = (float) (1.0 / nrm);
            for (int64_t i = 0; i < N; ++i) Q[i*r + j] *= inv;
        } else {
            // Rank-deficient / zero slice: deterministically complete with an orthonormal canonical basis vector
            for (int64_t c = 0; c < N; ++c) {
                for (int64_t i = 0; i < N; ++i) Q[i*r + j] = (i == c) ? 1.0f : 0.0f;
                for (int pass = 0; pass < 2; ++pass) {
                    for (int64_t p = 0; p < j; ++p) {
                        double dot = 0.0;
                        for (int64_t i = 0; i < N; ++i) dot += (double) Q[i*r + p] * (double) Q[i*r + j];
                        const float d = (float) dot;
                        for (int64_t i = 0; i < N; ++i) Q[i*r + j] -= d * Q[i*r + p];
                    }
                }
                nrm = 0.0;
                for (int64_t i = 0; i < N; ++i) nrm += (double) Q[i*r + j] * (double) Q[i*r + j];
                nrm = sqrt(nrm);
                if (nrm > 0.1) {
                    const float inv = (float) (1.0 / nrm);
                    for (int64_t i = 0; i < N; ++i) Q[i*r + j] *= inv;
                    break;
                }
            }
        }
    }
}

// Row-major C_out [M, N] = A [M, K] * B [K, N], parallel over rows [i0, i1)
static void rq_gemm_nn(const float * A, const float * B, float * Out, int64_t M, int64_t N, int64_t K, int64_t i0, int64_t i1) {
    GGML_UNUSED(M);
    for (int64_t i = i0; i < i1; ++i) {
        float * o = Out + i*N;
        for (int64_t j = 0; j < N; ++j) o[j] = 0.0f;
        const float * a = A + i*K;
        for (int64_t k = 0; k < K; ++k) {
            ggml_vec_mad_f32((int) N, o, B + k*N, a[k]);
        }
    }
}

// Row-major C_out [M, N] = A [M, K] * B^T [N, K], parallel over rows [i0, i1)
static void rq_gemm_nt(const float * A, const float * B, float * Out, int64_t M, int64_t N, int64_t K, float scale, int64_t i0, int64_t i1) {
    GGML_UNUSED(M);
    for (int64_t i = i0; i < i1; ++i) {
        const float * a = A + i*K;
        for (int64_t j = 0; j < N; ++j) {
            float dot;
            ggml_vec_dot_f32((int) K, &dot, 0, a, 0, B + j*K, 0, 1);
            Out[i*N + j] = scale * dot;
        }
    }
}

// Row-major C_out [M, N] = A^T [K, M] * B [K, N], parallel over rows [i0, i1) of Out (M)
static void rq_gemm_tn(const float * A, const float * B, float * Out, int64_t M, int64_t N, int64_t K, int64_t i0, int64_t i1) {
    for (int64_t i = i0; i < i1; ++i) {
        float * o = Out + i*N;
        for (int64_t j = 0; j < N; ++j) o[j] = 0.0f;
        for (int64_t k = 0; k < K; ++k) {
            const float aik = A[k*M + i];
            ggml_vec_mad_f32((int) N, o, B + k*N, aik);
        }
    }
}

void run_resqadam(const step_ctx & c, const ggml_compute_params * params, int64_t C, int64_t R, int64_t L) {
    const int ith = params->ith, nth = params->nth;
    const int64_t r = ggml_opt_resqadam_eff_rank(R, C, c.block);
    const int64_t rr = r * r;
    const float lr = c.pars[GGML_OPT_STEP_PAR_LR], wd = c.pars[GGML_OPT_STEP_PAR_WD];
    const float b1 = c.pars[GGML_OPT_STEP_PAR_BETA1], b2 = c.pars[GGML_OPT_STEP_PAR_BETA2];
    const float eps = c.pars[GGML_OPT_STEP_PAR_EPS];
    const float b1h = c.pars[GGML_OPT_STEP_PAR_BETA1H], b2h = c.pars[GGML_OPT_STEP_PAR_BETA2H];
    const float keep = 1.0f - lr*wd;
    const uint32_t tau_raw = c.pars[GGML_OPT_STEP_PAR_INTERVAL] > 0.5f ? (uint32_t) (c.pars[GGML_OPT_STEP_PAR_INTERVAL] + 0.5f) : 400u;
    const uint32_t tau = tau_raw > 0u ? tau_raw : 1u;
    const uint32_t t = c.step > 0u ? c.step : 1u;
    const bool do_refresh = ((t - 1u) % tau) == 0u;
    const float alpha_r = sqrtf((float) R * (float) C) / (float) r;

    // Partition work buffer (aligned for doubles)
    float * wd_ = (float *) params->wdata;
    float * wM    = wd_;
    float * wBuf  = wM    + R*C;
    float * wUr   = wBuf  + R*C;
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
    float * wRsum = wWV   + rr;                 // aligned to 8 bytes -> 4*R doubles + 3*r*r doubles
    double * rsum = (double *) (((uintptr_t) wRsum + 7u) & ~(uintptr_t) 7u);
    double * wD0  = rsum + 4*R;
    double * wD1  = wD0 + rr;
    double * wD2  = wD1 + rr;

    auto split = [&](int64_t total, int64_t & i0, int64_t & i1) {
        const int64_t per = (total + nth - 1)/nth;
        i0 = std::min(total, per*ith);
        i1 = std::min(total, per*(ith + 1));
    };
    int64_t r0, r1, c0, c1, k0, k1;
    split(R, r0, r1); split(C, c0, c1); split(r, k0, k1);

    uint16_t * m_bf16_all = (uint16_t *) c.st_f[0];

    for (int64_t l = 0; l < L; ++l) {
        const float * g_sl   = c.g + l*R*C;
        uint16_t    * mb_sl  = m_bf16_all + l*R*C;
        float       * U_st   = c.st_f[1] + l*R*r;
        float       * V_st   = c.st_f[2] + l*C*r;
        float       * m_sub  = c.st_f[3] + l*2*rr;
        float       * v_sub  = m_sub + rr;

        // 1. Dense BF16 momentum update (Eq. 1): M_t = b1 * M_{t-1} + (1 - b1) * G_t
        //    Store rounded BF16 to state and dequantised F32 to wM; store sanitised G_t to wBuf.
        for (int64_t row = r0; row < r1; ++row) {
            for (int64_t col = 0; col < C; ++col) {
                const int64_t idx = row*C + col;
                float gg = g_sl[idx];
                if (!std::isfinite(gg)) gg = 0.0f;
                const float m_prev = ggml_opt_bf16_to_f32(mb_sl[idx]);
                const float m_new  = b1*m_prev + (1.0f - b1)*gg;
                const uint16_t m_h = ggml_opt_f32_to_bf16_rn(m_new);
                mb_sl[idx] = m_h;
                wM[idx]    = ggml_opt_bf16_to_f32(m_h);
                wBuf[idx]  = gg;
            }
        }
        ggml_barrier(params->threadpool);

        // 2. Periodic subspace refresh (every tau steps, starting at t = 1) + LDAdam transport (t > 1)
        if (do_refresh) {
            // Deterministic initial sketch V_w [C, r]
            for (int64_t col = c0; col < c1; ++col) {
                for (int64_t k = 0; k < r; ++k) {
                    const uint64_t gidx = (uint64_t) l * (uint64_t) C * (uint64_t) r + (uint64_t) col * (uint64_t) r + (uint64_t) k;
                    wVr[col*r + k] = ggml_opt_resqadam_sketch_val(c.seed, c.salt, t, gidx);
                }
            }
            ggml_barrier(params->threadpool);
            if (ith == 0) rq_mgs_orthonormalise(wVr, C, r);
            ggml_barrier(params->threadpool);

            for (int it = 0; it < GGML_OPT_RESQADAM_Q_ITER; ++it) {
                rq_gemm_nn(wM, wVr, wUr, R, r, C, r0, r1);           // U_w = M * V_w
                ggml_barrier(params->threadpool);
                if (ith == 0) rq_mgs_orthonormalise(wUr, R, r);
                ggml_barrier(params->threadpool);
                rq_gemm_tn(wM, wUr, wVr, C, r, R, c0, c1);           // V_w = M^T * U_w
                ggml_barrier(params->threadpool);
                if (ith == 0) rq_mgs_orthonormalise(wVr, C, r);
                ggml_barrier(params->threadpool);
            }
            // Rayleigh-Ritz core B = U_w^T * (M * V_w)
            rq_gemm_nn(wM, wVr, wTmpR, R, r, C, r0, r1);
            ggml_barrier(params->threadpool);
            rq_gemm_tn(wUr, wTmpR, wCore, r, r, R, k0, k1);
            ggml_barrier(params->threadpool);
            if (ith == 0) {
                ggml_opt_resqadam_core_svd((int) r, wCore, wWU, wWV, wD0, wD1, wD2);
            }
            ggml_barrier(params->threadpool);
            // U_new = U_w * W_U -> wTmpR [R, r]; V_new = V_w * W_V -> wTmpC [C, r]
            rq_gemm_nn(wUr, wWU, wTmpR, R, r, r, r0, r1);
            rq_gemm_nn(wVr, wWV, wTmpC, C, r, r, c0, c1);
            ggml_barrier(params->threadpool);

            // Canonical sign fix: make max-abs entry of each column of V_new positive (flip matching U_new column too)
            if (ith == 0) {
                for (int64_t k = 0; k < r; ++k) {
                    int64_t best = 0;
                    float best_a = fabsf(wTmpC[k]);
                    for (int64_t col = 1; col < C; ++col) {
                        const float a = fabsf(wTmpC[col*r + k]);
                        if (a > best_a) { best_a = a; best = col; }
                    }
                    if (wTmpC[best*r + k] < 0.0f) {
                        for (int64_t col = 0; col < C; ++col) wTmpC[col*r + k] = -wTmpC[col*r + k];
                        for (int64_t row = 0; row < R; ++row) wTmpR[row*r + k] = -wTmpR[row*r + k];
                    }
                }
            }
            ggml_barrier(params->threadpool);

            if (t > 1u) {
                // P = U_new^T * U_old, Q = V_old^T * V_new (Eq. 9)
                rq_gemm_tn(wTmpR, U_st, wP, r, r, R, k0, k1);
                rq_gemm_tn(V_st, wTmpC, wQ, r, r, C, k0, k1);
                ggml_barrier(params->threadpool);
                if (ith == 0) {
                    ggml_opt_resqadam_transport((int) r, wP, wQ, m_sub, v_sub, (double) b1, (double) b2, t - 1u, wD0, wD1, wD2);
                }
                ggml_barrier(params->threadpool);
            }
            // Persist U_new, V_new
            for (int64_t row = r0; row < r1; ++row) {
                memcpy(U_st + row*r, wTmpR + row*r, (size_t) r * sizeof(float));
            }
            for (int64_t col = c0; col < c1; ++col) {
                memcpy(V_st + col*r, wTmpC + col*r, (size_t) r * sizeof(float));
            }
            ggml_barrier(params->threadpool);
        }

        // 3. Projected Adam in principal subspace (Algorithm 2, Eqs. 17-19): while wBuf holds sanitised G_t
        rq_gemm_nn(wBuf, V_st, wTmpR, R, r, C, r0, r1);              // TmpR = G * V
        ggml_barrier(params->threadpool);
        rq_gemm_tn(U_st, wTmpR, wGpar, r, r, R, k0, k1);             // G_par = U^T * TmpR
        ggml_barrier(params->threadpool);
        if (ith == 0) {
            ggml_opt_resqadam_proj_adam((int) r, wGpar, m_sub, v_sub, wAhat, b1, b2, b1h, b2h, eps);
        }
        ggml_barrier(params->threadpool);

        // 4. Orthogonal momentum decomposition: M_par = U (U^T M V) V^T -> wBuf; M_perp = M - M_par
        rq_gemm_nn(wM, V_st, wTmpR, R, r, C, r0, r1);                // TmpR = M * V
        ggml_barrier(params->threadpool);
        rq_gemm_tn(U_st, wTmpR, wCM, r, r, R, k0, k1);               // C_M = U^T * M * V
        ggml_barrier(params->threadpool);
        rq_gemm_nn(U_st, wCM, wTmpR, R, r, r, r0, r1);               // TmpR = U * C_M
        ggml_barrier(params->threadpool);
        rq_gemm_nt(wTmpR, V_st, wBuf, R, C, r, 1.0f, r0, r1);        // wBuf = M_par = (U C_M) V^T
        ggml_barrier(params->threadpool);

        // Per-row energy sums + in-place overwrite wM <- D_perp = sign(M_perp)
        for (int64_t row = r0; row < r1; ++row) {
            double s_m = 0.0, s_mp = 0.0, s_mr = 0.0, s_d = 0.0;
            for (int64_t col = 0; col < C; ++col) {
                const int64_t idx = row*C + col;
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
            rsum[row*4 + 0] = s_m;
            rsum[row*4 + 1] = s_mp;
            rsum[row*4 + 2] = s_mr;
            rsum[row*4 + 3] = s_d;
        }
        ggml_barrier(params->threadpool);
        double ss_m = 0.0, ss_mp = 0.0, ss_mr = 0.0, ss_d = 0.0;
        for (int64_t row = 0; row < R; ++row) {
            ss_m  += rsum[row*4 + 0];
            ss_mp += rsum[row*4 + 1];
            ss_mr += rsum[row*4 + 2];
            ss_d  += rsum[row*4 + 3];
        }
        const float norm_m  = (float) sqrt(ss_m);
        const float norm_mp = (float) sqrt(ss_mp);
        const float norm_mr = (float) sqrt(ss_mr);
        const float norm_d  = (float) sqrt(ss_d);
        const float rho_par  = norm_mp / (norm_m + eps);
        const float rho_perp = norm_mr / (norm_m + eps);
        ggml_barrier(params->threadpool);

        // 5. Back-project Delta_par = alpha_r * U * A_hat * V^T -> wBuf, fuse & update W_t (Eqs. 2, 3, 6, 7)
        rq_gemm_nn(U_st, wAhat, wTmpR, R, r, r, r0, r1);             // TmpR = U * A_hat
        ggml_barrier(params->threadpool);
        rq_gemm_nt(wTmpR, V_st, wBuf, R, C, r, alpha_r, r0, r1);     // wBuf = Delta_par
        ggml_barrier(params->threadpool);

        for (int64_t row = r0; row < r1; ++row) {
            double s_dp = 0.0;
            for (int64_t col = 0; col < C; ++col) {
                const float dp = wBuf[row*C + col];
                s_dp += (double) dp * (double) dp;
            }
            rsum[row] = s_dp;
        }
        ggml_barrier(params->threadpool);
        double ss_dp = 0.0;
        for (int64_t row = 0; row < R; ++row) ss_dp += rsum[row];
        const float norm_dp    = (float) sqrt(ss_dp);
        const float scale_perp = rho_perp * norm_dp / (norm_d + eps);
        const bool cautious    = c.pars[GGML_OPT_STEP_PAR_CAUTIOUS] != 0.0f;

        if (cautious) {
            for (int64_t row = r0; row < r1; ++row) {
                double mc = 0.0;
                for (int64_t col = 0; col < C; ++col) {
                    const int64_t idx = row*C + col;
                    const float delta = rho_par * wBuf[idx] + scale_perp * wM[idx];
                    float gg = g_sl[idx]; if (!std::isfinite(gg)) gg = 0.0f;
                    if (delta * gg > 0.0f) mc += 1.0;
                }
                rsum[row] = mc;
            }
            ggml_barrier(params->threadpool);
            double msum = 0.0;
            for (int64_t row = 0; row < R; ++row) msum += rsum[row];
            const float c_scale = 1.0f / std::max((float) (msum / ((double) R * (double) C)), 1e-8f);
            for (int64_t row = r0; row < r1; ++row) {
                for (int64_t col = 0; col < C; ++col) {
                    const int64_t idx = row*C + col;
                    float delta = rho_par * wBuf[idx] + scale_perp * wM[idx];
                    float gg = g_sl[idx]; if (!std::isfinite(gg)) gg = 0.0f;
                    delta = (delta * gg > 0.0f) ? delta * c_scale : 0.0f;
                    const int64_t gi = l*R*C + idx;
                    store_x(c, gi, load_x(c, gi)*keep - lr*delta);
                }
            }
        } else {
            for (int64_t row = r0; row < r1; ++row) {
                for (int64_t col = 0; col < C; ++col) {
                    const int64_t idx = row*C + col;
                    const float delta = rho_par * wBuf[idx] + scale_perp * wM[idx];
                    const int64_t gi  = l*R*C + idx;
                    store_x(c, gi, load_x(c, gi)*keep - lr*delta);
                }
            }
        }
        ggml_barrier(params->threadpool);
    }
}

} // namespace

// floats of work buffer the matrix rules need for a parameter [C, R, ...] (0 for the other rules)
size_t ggml_opt_step_ex_work_floats(int rule, const int64_t ne[4], int block) {
    const int64_t R = ne[1], C = ne[0];
    if (rule == GGML_OPT_STEP_RULE_MEQMUON || rule == GGML_OPT_STEP_RULE_NORMUON) {
        const int64_t m = std::min(R, C), n = std::max(R, C);
        return (size_t) (2*m*n + 2*m*m + R + C + 16);
    }
    if (rule == GGML_OPT_STEP_RULE_RESQADAM) {
        const int64_t r = ggml_opt_resqadam_eff_rank(R, C, block);
        return (size_t) (2*R*C + 2*R*r + 2*C*r + 14*r*r + 8*R + 32);
    }
    return 0;
}

void ggml_compute_forward_opt_step_ex(const ggml_compute_params * params, ggml_tensor * dst) {
    step_ctx c;
    c.dst = dst;
    c.x   = dst->src[0];
    ggml_tensor * grad = dst->src[1];
    const ggml_tensor * pars = dst->src[2];
    GGML_ASSERT(ggml_is_contiguous(c.x) && ggml_is_contiguous(grad));
    c.g      = (const float *) grad->data;
    c.pars   = (const float *) pars->data;
    c.master = dst->src[3] ? (float *) dst->src[3]->data : nullptr;
    int32_t op[8]; memcpy(op, dst->op_params, sizeof(op));
    c.rule = op[GGML_OPT_STEP_OP_RULE]; c.round = op[GGML_OPT_STEP_OP_ROUND];
    c.seed = (uint32_t) op[GGML_OPT_STEP_OP_SEED]; c.salt = (uint32_t) op[GGML_OPT_STEP_OP_SALT];
    c.off  = (uint64_t) (uint32_t) op[GGML_OPT_STEP_OP_OFF_LO] | ((uint64_t) (uint32_t) op[GGML_OPT_STEP_OP_OFF_HI] << 32);
    c.block = op[GGML_OPT_STEP_OP_BLOCK];
    memcpy(&c.step, &c.pars[GGML_OPT_STEP_PAR_STEP_U32], sizeof(uint32_t));
    for (int k = 0; k < 4; ++k) {
        ggml_tensor * s = dst->src[4 + k];
        c.st_f[k] = s ? (float *) s->data : nullptr;
        c.st_i[k] = s ? (int8_t *) s->data : nullptr;
    }
    if (c.pars[GGML_OPT_STEP_PAR_ACTIVE] == 0.0f) {
        return;
    }
    const int ith = params->ith, nth = params->nth;
    const int64_t n = ggml_nelements(c.x);
    switch (c.rule) {
        case GGML_OPT_STEP_RULE_ADAMW:
        case GGML_OPT_STEP_RULE_SGDM:
        case GGML_OPT_STEP_RULE_LION: {
            if (c.pars[GGML_OPT_STEP_PAR_CAUTIOUS] != 0.0f) {
                const int64_t nb = (n + 255)/256;
                const int64_t per = (nb + nth - 1)/nth;
                run_elementwise_cautious(c, n, std::min<int64_t>(nb, per*ith), std::min<int64_t>(nb, per*(ith + 1)));
            } else {
                const int64_t per = (n + nth - 1)/nth;
                run_elementwise(c, std::min<int64_t>(n, per*ith), std::min<int64_t>(n, per*(ith + 1)));
            }
        } break;
        case GGML_OPT_STEP_RULE_ADAFACTOR:
            if (ith == 0) run_adafactor(c, c.x->ne[0], c.x->ne[1], c.x->ne[2]*c.x->ne[3]);
            break;
        case GGML_OPT_STEP_RULE_MEQMUON:
        case GGML_OPT_STEP_RULE_NORMUON:
            run_matrix(c, params, c.x->ne[0], c.x->ne[1], c.x->ne[2]*c.x->ne[3]);   // every thread, in lockstep (barriers inside)
            break;
        case GGML_OPT_STEP_RULE_RESQADAM:
            run_resqadam(c, params, c.x->ne[0], c.x->ne[1], c.x->ne[2]*c.x->ne[3]); // every thread, in lockstep (barriers inside)
            break;
        case GGML_OPT_STEP_RULE_ADAMW8BIT: {
            const int64_t nb = (n + c.block - 1)/c.block;
            const int64_t per = (nb + nth - 1)/nth;
            run_adamw8(c, n, std::min<int64_t>(nb, per*ith), std::min<int64_t>(nb, per*(ith + 1)));
        } break;
        case GGML_OPT_STEP_RULE_ADAMW4BIT: {
            const int64_t nb = (n + c.block - 1)/c.block;
            const int64_t per = (nb + nth - 1)/nth;
            run_adamw4(c, n, std::min<int64_t>(nb, per*ith), std::min<int64_t>(nb, per*(ith + 1)));
        } break;
        case GGML_OPT_STEP_RULE_LION8BIT: {
            const int64_t nb = (n + c.block - 1)/c.block;
            const int64_t per = (nb + nth - 1)/nth;
            run_lion8(c, n, std::min<int64_t>(nb, per*ith), std::min<int64_t>(nb, per*(ith + 1)));
        } break;
        case GGML_OPT_STEP_RULE_LION4BIT: {
            const int64_t nb = (n + c.block - 1)/c.block;
            const int64_t per = (nb + nth - 1)/nth;
            run_lion4(c, n, std::min<int64_t>(nb, per*ith), std::min<int64_t>(nb, per*(ith + 1)));
        } break;
        default: GGML_ABORT("opt_step_ex: unknown rule");
    }
}
