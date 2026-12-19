#include "monomoe.cuh"
#include "common-reduce.cuh"
#include "common-float.cuh"
#include "common-math.cuh"
#include "common-arch.cuh"
#include "quantize.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <cstdint>
#include <cstdlib>
#include <cstring>

static inline bool monomoe_is_disabled() {
    const char * env = std::getenv("LLAMA_MONOMOE_DISABLE");
    return env != nullptr && env[0] != '\0' &&
           std::strcmp(env, "0") != 0 &&
           std::strcmp(env, "false") != 0 &&
           std::strcmp(env, "off") != 0;
}

// Obtain cached or freshly-quantized Q8_1 activations for `src1` (reusing ctx.q8_1_cache across
// router / shared-expert / gate+up matmuls so zero redundant quantizations occur per layer).
static const block_q8_1 * monomoe_get_q8_1(
        ggml_backend_cuda_context  & ctx,
        const ggml_tensor          * src1,
        ggml_type                    wtype,
        ggml_cuda_pool_alloc<char> & fallback_alloc,
        int64_t                    & out_s11) {
    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];
    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const size_t  nbytes_q8_1 = (size_t) (ne13 * ne12 * ne11 * ne10_padded) * sizeof(block_q8_1) / QK8_1;

    const int64_t s11_in = src1->nb[1] / sizeof(float);
    const int64_t s12_in = src1->nb[2] / sizeof(float);
    const int64_t s13_in = src1->nb[3] / sizeof(float);
    const float * src1_d = (const float *) src1->data;

    void * q8_1_ptr = ctx.get_q8_1_cache_buf(nbytes_q8_1);
    if (q8_1_ptr != nullptr) {
        const auto & ck = ctx.q8_1_cache;
        const bool hit = ck.valid && ck.mode == 0 && ck.src1_data == (const void *) src1_d &&
            ck.ne10 == ne10 && ck.ne11 == ne11 && ck.ne12 == ne12 && ck.ne13 == ne13 &&
            ck.s11 == s11_in && ck.s12 == s12_in && ck.s13 == s13_in;
        if (!hit) {
            quantize_row_q8_1_cuda(src1_d, nullptr, q8_1_ptr, wtype, ne10, s11_in, s12_in, s13_in,
                                   ne10_padded, ne11, ne12, ne13, ctx.stream());
            const ggml_tensor * base = src1->view_src ? src1->view_src : src1;
            ctx.q8_1_cache.valid      = true;
            ctx.q8_1_cache.src1_data  = (const void *) src1_d;
            ctx.q8_1_cache.base_start = (uintptr_t) base->data;
            ctx.q8_1_cache.base_end   = ctx.q8_1_cache.base_start + ggml_nbytes(base);
            ctx.q8_1_cache.ne10       = ne10;
            ctx.q8_1_cache.ne11       = ne11;
            ctx.q8_1_cache.ne12       = ne12;
            ctx.q8_1_cache.ne13       = ne13;
            ctx.q8_1_cache.s11        = s11_in;
            ctx.q8_1_cache.s12        = s12_in;
            ctx.q8_1_cache.s13        = s13_in;
            ctx.q8_1_cache.mode       = 0;
        }
    } else {
        fallback_alloc.alloc(nbytes_q8_1);
        q8_1_ptr = fallback_alloc.get();
        quantize_row_q8_1_cuda(src1_d, nullptr, q8_1_ptr, wtype, ne10, s11_in, s12_in, s13_in,
                               ne10_padded, ne11, ne12, ne13, ctx.stream());
    }
    out_s11 = ne10_padded / QK8_1;
    return (const block_q8_1 *) q8_1_ptr;
}

// ============================================================================
// Kernel 1: Fused MonoMoE Gate + Up + SwiGLU (Q4_K / Q8_0, L1/L2 Q8_1 cache)
// ============================================================================

template <ggml_type WTYPE, int NWARPS, int ROWS_PER_WARP>
__launch_bounds__(NWARPS * 32, 4)
static __global__ void monomoe_gate_up_swiglu_kernel(
        const char       * __restrict__ w_gate,
        const char       * __restrict__ w_up,
        const block_q8_1 * __restrict__ x_q8,
        const char       * __restrict__ ids,
        char             * __restrict__ dst,
        const int                       d_in,
        const int                       n_ff,
        const int                       n_expert,
        const int                       n_x1,
        const int                       s11,
        const size_t                    nb_gate_row,
        const size_t                    nb_gate_exp,
        const size_t                    nb_up_row,
        const size_t                    nb_up_exp,
        const size_t                    nb_ids1,
        const size_t                    nb_dst1,
        const size_t                    nb_dst2) {
    constexpr int ROWS_PER_BLOCK = NWARPS * ROWS_PER_WARP;

    const int tid     = (int) threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int u       = (int) blockIdx.y;
    const int tok     = (int) blockIdx.z;

    const int32_t exp_id = *(const int32_t *) (ids + (size_t) tok * nb_ids1 + (size_t) u * sizeof(int32_t));
    float * dst_row = (float *) (dst + (size_t) tok * nb_dst2 + (size_t) u * nb_dst1);

    const int r0 = (int) blockIdx.x * ROWS_PER_BLOCK + warp_id * ROWS_PER_WARP;
    if (r0 >= n_ff) {
        return;
    }
    const bool has_r1 = (ROWS_PER_WARP >= 2) && ((r0 + 1) < n_ff);

    if (exp_id < 0 || exp_id >= n_expert) {
        if (lane == 0) {
            dst_row[r0] = 0.0f;
            if (has_r1) {
                dst_row[r0 + 1] = 0.0f;
            }
        }
        return;
    }

    const int x_u = (n_x1 == 1) ? 0 : u;
    const block_q8_1 * x_row = x_q8 + ((size_t) tok * (size_t) n_x1 + (size_t) x_u) * (size_t) s11;

    const char * wg_exp = w_gate + (size_t) exp_id * nb_gate_exp;
    const char * wu_exp = w_up   + (size_t) exp_id * nb_up_exp;
    const void * wg0    = wg_exp + (size_t) r0 * nb_gate_row;
    const void * wu0    = wu_exp + (size_t) r0 * nb_up_row;
    const void * wg1    = has_r1 ? (wg_exp + (size_t) (r0 + 1) * nb_gate_row) : wg0;
    const void * wu1    = has_r1 ? (wu_exp + (size_t) (r0 + 1) * nb_up_row)   : wu0;

    float g0 = 0.0f, u0 = 0.0f;
    float g1 = 0.0f, u1 = 0.0f;

    if constexpr (WTYPE == GGML_TYPE_Q4_K) {
        const int n_w_blocks = d_in / QK_K;
        const int iqs = (lane & 15) * 2;
        for (int kbx = (lane >> 4); kbx < n_w_blocks; kbx += 2) {
            const block_q8_1 * bx = x_row + kbx * (QK_K / QK8_1);
            g0 += vec_dot_q4_K_q8_1(wg0, bx, kbx, iqs);
            u0 += vec_dot_q4_K_q8_1(wu0, bx, kbx, iqs);
            if (has_r1) {
                g1 += vec_dot_q4_K_q8_1(wg1, bx, kbx, iqs);
                u1 += vec_dot_q4_K_q8_1(wu1, bx, kbx, iqs);
            }
        }
    } else {
        const int n_w_blocks = d_in / QK8_0;
        const int iqs = (lane & 3) * 2;
        for (int kbx = (lane >> 2); kbx < n_w_blocks; kbx += 8) {
            const block_q8_1 * bx = x_row + kbx;
            g0 += vec_dot_q8_0_q8_1(wg0, bx, kbx, iqs);
            u0 += vec_dot_q8_0_q8_1(wu0, bx, kbx, iqs);
            if (has_r1) {
                g1 += vec_dot_q8_0_q8_1(wg1, bx, kbx, iqs);
                u1 += vec_dot_q8_0_q8_1(wu1, bx, kbx, iqs);
            }
        }
    }

    g0 = warp_reduce_sum<32>(g0);
    u0 = warp_reduce_sum<32>(u0);
    if (has_r1) {
        g1 = warp_reduce_sum<32>(g1);
        u1 = warp_reduce_sum<32>(u1);
    }

    if (lane == 0) {
        dst_row[r0] = ggml_cuda_op_silu_single(g0) * u0;
        if (has_r1) {
            dst_row[r0 + 1] = ggml_cuda_op_silu_single(g1) * u1;
        }
    }
}

// ============================================================================
// Kernel 2: Fused MonoMoE Down Projection + Weighted Expert Reduction (Q4_K / Q8_0)
// ============================================================================

template <ggml_type WTYPE, int NWARPS, int ROWS_PER_WARP>
__launch_bounds__(NWARPS * 32, 4)
static __global__ void monomoe_down_wsum_kernel(
        const char       * __restrict__ w_down,
        const block_q8_1 * __restrict__ h_q8,
        const char       * __restrict__ ids,
        const float      * __restrict__ weights,
        float            * __restrict__ dst,
        const int                       n_ff,
        const int                       d_out,
        const int                       n_expert,
        const int                       n_used,
        const int                       n_h_rows,
        const int                       s11,
        const size_t                    nb_w_row,
        const size_t                    nb_w_exp,
        const size_t                    nb_ids1) {
    constexpr int ROWS_PER_BLOCK = NWARPS * ROWS_PER_WARP;

    const int tid     = (int) threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int tok     = (int) blockIdx.y;

    __shared__ int32_t s_ids[16];
    __shared__ float   s_w[16];

    if (tid < n_used) {
        s_ids[tid] = *(const int32_t *) (ids + (size_t) tok * nb_ids1 + (size_t) tid * sizeof(int32_t));
        s_w[tid]   = weights[(size_t) tok * (size_t) n_used + (size_t) tid];
    }
    __syncthreads();

    const int r0 = (int) blockIdx.x * ROWS_PER_BLOCK + warp_id * ROWS_PER_WARP;
    if (r0 >= d_out) {
        return;
    }
    const bool has_r1 = (ROWS_PER_WARP >= 2) && ((r0 + 1) < d_out);

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    const int n_w_blocks = (WTYPE == GGML_TYPE_Q4_K) ? (n_ff / QK_K) : (n_ff / QK8_0);
    const block_q8_1 * h_tok = h_q8 + (size_t) tok * (size_t) n_h_rows * (size_t) s11;

    for (int u = 0; u < n_used; ++u) {
        const int32_t exp_id = s_ids[u];
        const float   wu     = s_w[u];
        if (exp_id < 0 || exp_id >= n_expert || wu == 0.0f) {
            continue;
        }
        const block_q8_1 * h_row = h_tok + ((n_h_rows == 1) ? 0 : (size_t) u) * (size_t) s11;
        const char * w_exp = w_down + (size_t) exp_id * nb_w_exp;
        const void * wr0   = w_exp + (size_t) r0 * nb_w_row;
        const void * wr1   = has_r1 ? (w_exp + (size_t) (r0 + 1) * nb_w_row) : wr0;

        float d0 = 0.0f;
        float d1 = 0.0f;

        if constexpr (WTYPE == GGML_TYPE_Q4_K) {
            const int iqs = (lane & 15) * 2;
            for (int kbx = (lane >> 4); kbx < n_w_blocks; kbx += 2) {
                const block_q8_1 * bh = h_row + kbx * (QK_K / QK8_1);
                d0 += vec_dot_q4_K_q8_1(wr0, bh, kbx, iqs);
                if (has_r1) {
                    d1 += vec_dot_q4_K_q8_1(wr1, bh, kbx, iqs);
                }
            }
        } else {
            const int iqs = (lane & 3) * 2;
            for (int kbx = (lane >> 2); kbx < n_w_blocks; kbx += 8) {
                const block_q8_1 * bh = h_row + kbx;
                d0 += vec_dot_q8_0_q8_1(wr0, bh, kbx, iqs);
                if (has_r1) {
                    d1 += vec_dot_q8_0_q8_1(wr1, bh, kbx, iqs);
                }
            }
        }

        acc0 += wu * d0;
        if (has_r1) {
            acc1 += wu * d1;
        }
    }

    acc0 = warp_reduce_sum<32>(acc0);
    if (has_r1) {
        acc1 = warp_reduce_sum<32>(acc1);
    }

    if (lane == 0) {
        float * dst_tok = dst + (size_t) tok * (size_t) d_out;
        dst_tok[r0] = acc0;
        if (has_r1) {
            dst_tok[r0 + 1] = acc1;
        }
    }
}

// ============================================================================
// Host Dispatch Entry Points
// ============================================================================

bool ggml_cuda_op_monomoe_gate_up_swiglu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * gate_node,
        const ggml_tensor         * up_node,
        ggml_tensor               * glu_dst) {
    if (monomoe_is_disabled()) {
        return false;
    }
    if (!gate_node || !up_node || !glu_dst) {
        return false;
    }
    if (gate_node->op != GGML_OP_MUL_MAT_ID || up_node->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }

    const ggml_tensor * w_gate = gate_node->src[0];
    const ggml_tensor * w_up   = up_node->src[0];
    const ggml_tensor * x      = gate_node->src[1];
    const ggml_tensor * ids    = gate_node->src[2];

    if (!w_gate || !w_up || !x || !ids) {
        return false;
    }
    if (up_node->src[1] != x || up_node->src[2] != ids) {
        return false;
    }

    const ggml_type wtype = w_gate->type;
    if (w_up->type != wtype || (wtype != GGML_TYPE_Q4_K && wtype != GGML_TYPE_Q8_0)) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 || glu_dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_are_same_shape(w_gate, w_up)) {
        return false;
    }
    if (w_gate->ne[3] != 1 || w_up->ne[3] != 1 || x->ne[3] != 1 ||
        ids->ne[2] != 1 || ids->ne[3] != 1 || glu_dst->ne[3] != 1) {
        return false;
    }

    const int64_t d_in     = w_gate->ne[0];
    const int64_t n_ff     = w_gate->ne[1];
    const int64_t n_expert = w_gate->ne[2];
    const int64_t n_used   = ids->ne[0];
    const int64_t n_tok    = ids->ne[1];

    if (d_in <= 0 || d_in > 8192 || n_ff <= 0 || n_expert <= 0 || n_used <= 0) {
        return false;
    }
    if (n_tok < 1 || n_tok > 4) {
        return false;
    }
    const int64_t qk = (wtype == GGML_TYPE_Q4_K) ? QK_K : QK8_0;
    if ((d_in % qk) != 0) {
        return false;
    }
    if (x->ne[0] != d_in || (x->ne[1] != 1 && x->ne[1] != n_used) || x->ne[2] != n_tok) {
        return false;
    }
    if (glu_dst->ne[0] != n_ff || glu_dst->ne[1] != n_used || glu_dst->ne[2] != n_tok) {
        return false;
    }

    const size_t tsz = ggml_type_size(wtype);
    if (w_gate->nb[0] != tsz || w_up->nb[0] != tsz ||
        x->nb[0] != sizeof(float) || ids->nb[0] != sizeof(int32_t) ||
        !ggml_is_contiguous(glu_dst)) {
        return false;
    }

    constexpr int NWARPS        = 2;
    constexpr int ROWS_PER_WARP = 1;
    constexpr int ROWS_PER_BLK  = NWARPS * ROWS_PER_WARP;

    ggml_cuda_pool_alloc<char> q8_fallback(ctx.pool());
    int64_t s11 = 0;
    const block_q8_1 * x_q8 = monomoe_get_q8_1(ctx, x, wtype, q8_fallback, s11);

    const dim3 grid((unsigned) ((n_ff + ROWS_PER_BLK - 1) / ROWS_PER_BLK), (unsigned) n_used, (unsigned) n_tok);
    const dim3 block(NWARPS * 32, 1, 1);

    if (wtype == GGML_TYPE_Q4_K) {
        monomoe_gate_up_swiglu_kernel<GGML_TYPE_Q4_K, NWARPS, ROWS_PER_WARP>
            <<<grid, block, 0, ctx.stream()>>>(
                (const char *) w_gate->data,
                (const char *) w_up->data,
                x_q8,
                (const char *) ids->data,
                (char *) glu_dst->data,
                (int) d_in,
                (int) n_ff,
                (int) n_expert,
                (int) x->ne[1],
                (int) s11,
                w_gate->nb[1],
                w_gate->nb[2],
                w_up->nb[1],
                w_up->nb[2],
                ids->nb[1],
                glu_dst->nb[1],
                glu_dst->nb[2]);
    } else {
        monomoe_gate_up_swiglu_kernel<GGML_TYPE_Q8_0, NWARPS, ROWS_PER_WARP>
            <<<grid, block, 0, ctx.stream()>>>(
                (const char *) w_gate->data,
                (const char *) w_up->data,
                x_q8,
                (const char *) ids->data,
                (char *) glu_dst->data,
                (int) d_in,
                (int) n_ff,
                (int) n_expert,
                (int) x->ne[1],
                (int) s11,
                w_gate->nb[1],
                w_gate->nb[2],
                w_up->nb[1],
                w_up->nb[2],
                ids->nb[1],
                glu_dst->nb[1],
                glu_dst->nb[2]);
    }

    return true;
}

bool ggml_cuda_op_monomoe_down_wsum(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * down_node,
        const ggml_tensor         * weights,
        ggml_tensor               * dst) {
    if (monomoe_is_disabled()) {
        return false;
    }
    if (!down_node || !weights || !dst) {
        return false;
    }
    if (down_node->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }

    const ggml_tensor * w_down = down_node->src[0];
    const ggml_tensor * h      = down_node->src[1];
    const ggml_tensor * ids    = down_node->src[2];

    if (!w_down || !h || !ids) {
        return false;
    }

    const ggml_type wtype = w_down->type;
    if (wtype != GGML_TYPE_Q4_K && wtype != GGML_TYPE_Q8_0) {
        return false;
    }
    if (h->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
        weights->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (w_down->ne[3] != 1 || h->ne[3] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        weights->ne[3] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }

    const int64_t n_ff     = w_down->ne[0];
    const int64_t d_out    = w_down->ne[1];
    const int64_t n_expert = w_down->ne[2];
    const int64_t n_used   = ids->ne[0];
    const int64_t n_tok    = ids->ne[1];

    if (n_ff <= 0 || n_ff > 2048 || d_out <= 0 || n_expert <= 0 || n_used < 1 || n_used > 16) {
        return false;
    }
    if (n_tok < 1 || n_tok > 4) {
        return false;
    }
    const int64_t qk = (wtype == GGML_TYPE_Q4_K) ? QK_K : QK8_0;
    if ((n_ff % qk) != 0) {
        return false;
    }
    if (h->ne[0] != n_ff || (h->ne[1] != 1 && h->ne[1] != n_used) || h->ne[2] != n_tok) {
        return false;
    }
    if (weights->ne[0] != 1 || weights->ne[1] != n_used || weights->ne[2] != n_tok) {
        return false;
    }
    if (dst->ne[0] != d_out || dst->ne[1] != n_tok) {
        return false;
    }

    const size_t tsz = ggml_type_size(wtype);
    if (w_down->nb[0] != tsz || h->nb[0] != sizeof(float) || ids->nb[0] != sizeof(int32_t) ||
        !ggml_is_contiguous(weights) || !ggml_is_contiguous(dst)) {
        return false;
    }

    const int64_t n_h_rows = (h->ne[1] == 1) ? 1 : n_used;

    ggml_cuda_pool_alloc<char> q8_fallback(ctx.pool());
    int64_t s11 = 0;
    const block_q8_1 * h_q8 = monomoe_get_q8_1(ctx, h, wtype, q8_fallback, s11);

    constexpr int NWARPS        = 2;
    constexpr int ROWS_PER_WARP = 1;
    constexpr int ROWS_PER_BLK  = NWARPS * ROWS_PER_WARP;

    const dim3 grid((unsigned) ((d_out + ROWS_PER_BLK - 1) / ROWS_PER_BLK), (unsigned) n_tok, 1);
    const dim3 block(NWARPS * 32, 1, 1);

    if (wtype == GGML_TYPE_Q4_K) {
        monomoe_down_wsum_kernel<GGML_TYPE_Q4_K, NWARPS, ROWS_PER_WARP>
            <<<grid, block, 0, ctx.stream()>>>(
                (const char *) w_down->data,
                h_q8,
                (const char *) ids->data,
                (const float *) weights->data,
                (float *) dst->data,
                (int) n_ff,
                (int) d_out,
                (int) n_expert,
                (int) n_used,
                (int) n_h_rows,
                (int) s11,
                w_down->nb[1],
                w_down->nb[2],
                ids->nb[1]);
    } else {
        monomoe_down_wsum_kernel<GGML_TYPE_Q8_0, NWARPS, ROWS_PER_WARP>
            <<<grid, block, 0, ctx.stream()>>>(
                (const char *) w_down->data,
                h_q8,
                (const char *) ids->data,
                (const float *) weights->data,
                (float *) dst->data,
                (int) n_ff,
                (int) d_out,
                (int) n_expert,
                (int) n_used,
                (int) n_h_rows,
                (int) s11,
                w_down->nb[1],
                w_down->nb[2],
                ids->nb[1]);
    }

    return true;
}
