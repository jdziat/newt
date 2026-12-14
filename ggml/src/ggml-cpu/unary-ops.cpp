#include "unary-ops.h"
#include "../ggml-mxfp4-eden.h"

static inline float op_abs(float x) {
    return fabsf(x);
}

static inline float op_sgn(float x) {
    return (x > 0.f) ? 1.f : ((x < 0.f) ? -1.f : 0.f);
}

static inline float op_neg(float x) {
    return -x;
}

static inline float op_step(float x) {
    return (x > 0.f) ? 1.f : 0.f;
}

static inline float op_tanh(float x) {
    return tanhf(x);
}

static inline float op_elu(float x) {
    return (x > 0.f) ? x : expm1f(x);
}

static inline float op_relu(float x) {
    return (x > 0.f) ? x : 0.f;
}

static inline float op_sigmoid(float x) {
    return 1.f / (1.f + expf(-x));
}

static inline float op_hardsigmoid(float x) {
    return fminf(1.0f, fmaxf(0.0f, (x + 3.0f) / 6.0f));
}

static inline float op_exp(float x) {
    return expf(x);
}

static inline float op_hardswish(float x) {
    return x * fminf(1.0f, fmaxf(0.0f, (x + 3.0f) / 6.0f));
}

static inline float op_sqr(float x) {
    return x * x;
}

static inline float op_sqrt(float x) {
    return sqrtf(x);
}

static inline float op_xielu(float x, float alpha_n, float alpha_p, float beta, float eps) {
    if (x > 0.0f) {
        return alpha_p * x * x + beta * x;
    } else {
        const float min_x_eps = fminf(x, eps);
        return (expm1f(min_x_eps) - x) * alpha_n + beta * x;
    }
}

static inline float op_sin(float x) {
    return sinf(x);
}

static inline float op_cos(float x) {
    return cosf(x);
}

static inline float op_log(float x) {
    return logf(x);
}

static inline float op_expm1(float x) {
    return expf(x) - 1.0f;
}

// Task 24: for x < -16 the float expression log(1 + exp(x)) has lost the whole answer (1 + exp(x) rounds to 1 or to 1 + one ulp: the result is 0 below -16.6 and off by up to 2x
// above it). softplus(x) is exp(x) to float precision there (the next term is exp(2x) / 2 < 6e-8 relative). x >= -16 keeps the original expression, bit for bit.
static inline float op_softplus(float x) {
    return (x > 20.0f) ? x : (x < -16.0f) ? expf(x) : logf(1.0f + expf(x));
}

static inline float op_floor(float x) {
    return floorf(x);
}

static inline float op_ceil(float x) {
    return ceilf(x);
}

static inline float op_round(float x) {
    return roundf(x);
}

static inline float op_sign_ste(float x) {
    return x >= 0.0f ? 1.0f : -1.0f;   // sign(0) = +1: the packing convention of littlebit.pack_signs
}

static inline float op_trunc(float x) {
    return truncf(x);
}

template <float (*op)(float), typename src0_t, typename dst_t>
static inline void vec_unary_op(int64_t n, dst_t * y, const src0_t * x) {
    constexpr auto src0_to_f32 = type_conversion_table<src0_t>::to_f32;
    constexpr auto f32_to_dst  = type_conversion_table<dst_t >::from_f32;

    for (int i = 0; i < n; i++) {
        y[i] = f32_to_dst(op(src0_to_f32(x[i])));
    }
}

template <float (*op)(float), typename src0_t, typename dst_t>
static void apply_unary_op(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_is_contiguous_rows(src0) && ggml_is_contiguous_rows(dst) && ggml_are_same_shape(src0, dst));

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT( nb0 == sizeof(dst_t));
    GGML_ASSERT(nb00 == sizeof(src0_t));

    const auto [ir0, ir1] = get_thread_range(params, src0);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne02*ne01);
        const int64_t i02 = (ir - i03*ne02*ne01)/ne01;
        const int64_t i01 = (ir - i03*ne02*ne01 - i02*ne01);

        dst_t        * dst_ptr  = (dst_t  *)       ((char *)       dst->data  + i03*nb3  + i02*nb2  + i01*nb1 );
        const src0_t * src0_ptr = (const src0_t *) ((const char *) src0->data + i03*nb03 + i02*nb02 + i01*nb01);

        vec_unary_op<op>(ne0, dst_ptr, src0_ptr);
    }
}

// TODO: Use the 'traits' lookup table (for type conversion fns), instead of a mass of 'if' conditions with long templates
template <float (*op)(float)>
static void unary_op(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    /*  */ if (src0->type == GGML_TYPE_F32  && dst->type == GGML_TYPE_F32) { // all f32
        apply_unary_op<op, float, float>(params, dst);
    } else if (src0->type == GGML_TYPE_F16  && dst->type == GGML_TYPE_F16) { // all f16
        apply_unary_op<op, ggml_fp16_t, ggml_fp16_t>(params, dst);
    } else if (src0->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16) { // all bf16
        apply_unary_op<op, ggml_bf16_t, ggml_bf16_t>(params, dst);
    } else if (src0->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_F32) {
        apply_unary_op<op, ggml_bf16_t, float>(params, dst);
    } else if (src0->type == GGML_TYPE_F16  && dst->type == GGML_TYPE_F32) {
        apply_unary_op<op, ggml_fp16_t, float>(params, dst);
    } else {
        fprintf(stderr, "%s: unsupported types: dst: %s, src0: %s\n", __func__,
            ggml_type_name(dst->type), ggml_type_name(src0->type));
        GGML_ABORT("fatal error");
    }
}

template <float (*op)(float, ggml_tensor *)>
static void unary_op_params(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    /*  */ if (src0->type == GGML_TYPE_F32  && dst->type == GGML_TYPE_F32) { // all f32
        apply_unary_op<op, float, float>(params, dst);
    } else if (src0->type == GGML_TYPE_F16  && dst->type == GGML_TYPE_F16) { // all f16
        apply_unary_op<op, ggml_fp16_t, ggml_fp16_t>(params, dst);
    } else if (src0->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16) { // all bf16
        apply_unary_op<op, ggml_bf16_t, ggml_bf16_t>(params, dst);
    } else if (src0->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_F32) {
        apply_unary_op<op, ggml_bf16_t, float>(params, dst);
    } else if (src0->type == GGML_TYPE_F16  && dst->type == GGML_TYPE_F32) {
        apply_unary_op<op, ggml_fp16_t, float>(params, dst);
    } else {
        fprintf(stderr, "%s: unsupported types: dst: %s, src0: %s\n", __func__,
            ggml_type_name(dst->type), ggml_type_name(src0->type));
        GGML_ABORT("fatal error");
    }
}

// Extend vec_unary_op to support functors
template <typename Op, typename src0_t, typename dst_t>
static inline void vec_unary_op_functor(int64_t n, dst_t * y, const src0_t * x, Op op) {
    constexpr auto src0_to_f32 = type_conversion_table<src0_t>::to_f32;
    constexpr auto f32_to_dst  = type_conversion_table<dst_t >::from_f32;

    for (int i = 0; i < n; i++) {
        y[i] = f32_to_dst(op(src0_to_f32(x[i])));
    }
}

// Extend apply_unary_op to support functors
template <typename Op, typename src0_t, typename dst_t>
static void apply_unary_op_functor(const ggml_compute_params * params, ggml_tensor * dst, Op op) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(ggml_is_contiguous_1(src0) && ggml_is_contiguous_1(dst) && ggml_are_same_shape(src0, dst));

    GGML_TENSOR_UNARY_OP_LOCALS

    GGML_ASSERT( nb0 == sizeof(dst_t));
    GGML_ASSERT(nb00 == sizeof(src0_t));

    const auto [ir0, ir1] = get_thread_range(params, src0);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne02*ne01);
        const int64_t i02 = (ir - i03*ne02*ne01)/ne01;
        const int64_t i01 = (ir - i03*ne02*ne01 - i02*ne01);

        dst_t        * dst_ptr  = (dst_t  *)       ((char *)       dst->data  + i03*nb3  + i02*nb2  + i01*nb1 );
        const src0_t * src0_ptr = (const src0_t *) ((const char *) src0->data + i03*nb03 + i02*nb02 + i01*nb01);

        vec_unary_op_functor(ne0, dst_ptr, src0_ptr, op);
    }
}

// Generic dispatcher for functors
template <typename Op>
static void unary_op_functor(const ggml_compute_params * params, ggml_tensor * dst, Op op) {
    const ggml_tensor * src0 = dst->src[0];

    /*  */ if (src0->type == GGML_TYPE_F32  && dst->type == GGML_TYPE_F32) { // all f32
        apply_unary_op_functor<Op, float, float>(params, dst, op);
    } else if (src0->type == GGML_TYPE_F16  && dst->type == GGML_TYPE_F16) { // all f16
        apply_unary_op_functor<Op, ggml_fp16_t, ggml_fp16_t>(params, dst, op);
    } else if (src0->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16) { // all bf16
        apply_unary_op_functor<Op, ggml_bf16_t, ggml_bf16_t>(params, dst, op);
    } else if (src0->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_F32) {
        apply_unary_op_functor<Op, ggml_bf16_t, float>(params, dst, op);
    } else if (src0->type == GGML_TYPE_F16  && dst->type == GGML_TYPE_F32) {
        apply_unary_op_functor<Op, ggml_fp16_t, float>(params, dst, op);
    } else {
        fprintf(stderr, "%s: unsupported types: dst: %s, src0: %s\n", __func__,
            ggml_type_name(dst->type), ggml_type_name(src0->type));
        GGML_ABORT("fatal error");
    }
}

void ggml_compute_forward_abs(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_abs>(params, dst);
}

void ggml_compute_forward_sgn(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_sgn>(params, dst);
}

void ggml_compute_forward_neg(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_neg>(params, dst);
}

void ggml_compute_forward_step(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_step>(params, dst);
}

void ggml_compute_forward_tanh(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_tanh>(params, dst);
}

void ggml_compute_forward_elu(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_elu>(params, dst);
}

void ggml_compute_forward_relu(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_relu>(params, dst);
}

void ggml_compute_forward_sigmoid(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_sigmoid>(params, dst);
}

void ggml_compute_forward_hardsigmoid(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_hardsigmoid>(params, dst);
}

void ggml_compute_forward_exp(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_exp>(params, dst);
}

void ggml_compute_forward_hardswish(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_hardswish>(params, dst);
}

void ggml_compute_forward_sqr(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_sqr>(params, dst);
}

void ggml_compute_forward_sqrt(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_sqrt>(params, dst);
}

void ggml_compute_forward_sin(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_sin>(params, dst);
}

void ggml_compute_forward_cos(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_cos>(params, dst);
}

void ggml_compute_forward_log(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_log>(params, dst);
}

void ggml_compute_forward_expm1(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_expm1>(params, dst);
}

void ggml_compute_forward_softplus(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_softplus>(params, dst);
}

void ggml_compute_forward_floor(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_floor>(params, dst);
}

void ggml_compute_forward_ceil(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_ceil>(params, dst);
}

void ggml_compute_forward_round(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_round>(params, dst);
}

static inline float op_sign_ste_gsq_logistic(uint32_t seed, uint64_t idx) {
    uint64_t z = ((uint64_t) seed << 32) ^ idx ^ 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    float u = (float) ((z >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
    if (u < 1e-6f) u = 1e-6f;
    if (u > 1.0f - 1e-6f) u = 1.0f - 1e-6f;
    return logf(u / (1.0f - u));
}

void ggml_compute_forward_sign_ste(const ggml_compute_params * params, ggml_tensor * dst) {
    const float noise_scale = ggml_get_op_params_f32(dst, 2);
    if (noise_scale <= 0.0f) {
        unary_op<op_sign_ste>(params, dst);
        return;
    }
    const uint32_t seed = (uint32_t) ggml_get_op_params_i32(dst, 3);
    const ggml_tensor * src0 = dst->src[0];
    GGML_ASSERT(ggml_is_contiguous(src0) && ggml_is_contiguous(dst) && ggml_are_same_shape(src0, dst));
    const int64_t n = ggml_nelements(src0);
    const int ith = params->ith, nth = params->nth;
    const int64_t per = (n + nth - 1) / nth;
    const int64_t i0 = std::min(n, per * ith);
    const int64_t i1 = std::min(n, per * (ith + 1));
    if (src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
        const float * x = (const float *) src0->data;
        float * y = (float *) dst->data;
        for (int64_t i = i0; i < i1; ++i) {
            const float v = x[i] + noise_scale * op_sign_ste_gsq_logistic(seed, (uint64_t) i);
            y[i] = v >= 0.0f ? 1.0f : -1.0f;
        }
    } else if (src0->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F16) {
        const ggml_fp16_t * x = (const ggml_fp16_t *) src0->data;
        ggml_fp16_t * y = (ggml_fp16_t *) dst->data;
        for (int64_t i = i0; i < i1; ++i) {
            const float v = type_conversion_table<ggml_fp16_t>::to_f32(x[i]) + noise_scale * op_sign_ste_gsq_logistic(seed, (uint64_t) i);
            y[i] = type_conversion_table<ggml_fp16_t>::from_f32(v >= 0.0f ? 1.0f : -1.0f);
        }
    } else if (src0->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16) {
        const ggml_bf16_t * x = (const ggml_bf16_t *) src0->data;
        ggml_bf16_t * y = (ggml_bf16_t *) dst->data;
        for (int64_t i = i0; i < i1; ++i) {
            const float v = type_conversion_table<ggml_bf16_t>::to_f32(x[i]) + noise_scale * op_sign_ste_gsq_logistic(seed, (uint64_t) i);
            y[i] = type_conversion_table<ggml_bf16_t>::from_f32(v >= 0.0f ? 1.0f : -1.0f);
        }
    } else {
        GGML_ABORT("ggml_compute_forward_sign_ste: unsupported type with noise_scale > 0");
    }
}

void ggml_compute_forward_trunc(const ggml_compute_params * params, ggml_tensor * dst) {
    unary_op<op_trunc>(params, dst);
}

void ggml_compute_forward_mxfp4_eden_ste(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    GGML_ASSERT(ggml_is_contiguous(src0) && ggml_is_contiguous(dst) && ggml_are_same_shape(src0, dst));
    const int B = ggml_get_op_params_i32(dst, 1) <= 16 ? 16 : 32;
    const uint32_t seed = (uint32_t) ggml_get_op_params_i32(dst, 2);
    const int use_had = ggml_get_op_params_i32(dst, 3);
    const int64_t n = ggml_nelements(src0);
    const int64_t nb = (n + B - 1) / B;
    const int ith = params->ith, nth = params->nth;
    const int64_t per = (nb + nth - 1) / nth;
    const int64_t b0 = std::min(nb, per * ith);
    const int64_t b1 = std::min(nb, per * (ith + 1));

    float in_buf[32], out_buf[32];
    if (src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
        const float * x = (const float *) src0->data;
        float * y = (float *) dst->data;
        for (int64_t b = b0; b < b1; ++b) {
            const int64_t off = b * B;
            const int cnt = (int) std::min<int64_t>(B, n - off);
            ggml_mxfp4_eden_quant_block(x + off, y + off, cnt, B, seed, (uint64_t) b, use_had);
        }
    } else if (src0->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F16) {
        const ggml_fp16_t * x = (const ggml_fp16_t *) src0->data;
        ggml_fp16_t * y = (ggml_fp16_t *) dst->data;
        for (int64_t b = b0; b < b1; ++b) {
            const int64_t off = b * B;
            const int cnt = (int) std::min<int64_t>(B, n - off);
            for (int i = 0; i < cnt; ++i) in_buf[i] = type_conversion_table<ggml_fp16_t>::to_f32(x[off + i]);
            ggml_mxfp4_eden_quant_block(in_buf, out_buf, cnt, B, seed, (uint64_t) b, use_had);
            for (int i = 0; i < cnt; ++i) y[off + i] = type_conversion_table<ggml_fp16_t>::from_f32(out_buf[i]);
        }
    } else if (src0->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16) {
        const ggml_bf16_t * x = (const ggml_bf16_t *) src0->data;
        ggml_bf16_t * y = (ggml_bf16_t *) dst->data;
        for (int64_t b = b0; b < b1; ++b) {
            const int64_t off = b * B;
            const int cnt = (int) std::min<int64_t>(B, n - off);
            for (int i = 0; i < cnt; ++i) in_buf[i] = type_conversion_table<ggml_bf16_t>::to_f32(x[off + i]);
            ggml_mxfp4_eden_quant_block(in_buf, out_buf, cnt, B, seed, (uint64_t) b, use_had);
            for (int i = 0; i < cnt; ++i) y[off + i] = type_conversion_table<ggml_bf16_t>::from_f32(out_buf[i]);
        }
    } else {
        GGML_ABORT("ggml_compute_forward_mxfp4_eden_ste: unsupported tensor type");
    }
}

void ggml_compute_forward_xielu(const ggml_compute_params * params, ggml_tensor * dst) {
    const float alpha_n = ggml_get_op_params_f32(dst, 1);
    const float alpha_p = ggml_get_op_params_f32(dst, 2);
    const float beta = ggml_get_op_params_f32(dst, 3);
    const float eps = ggml_get_op_params_f32(dst, 4);

    const auto xielu_op_params = [alpha_n, alpha_p, beta, eps](float f) {
        return op_xielu(f, alpha_n, alpha_p, beta, eps);
    };

    unary_op_functor(params, dst, xielu_op_params);
}

