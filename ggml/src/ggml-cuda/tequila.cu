#include "tequila.cuh"
#include "mma.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
#include "common-float.cuh"
#include "common-arch.cuh"
#include "common-launch.cuh"

#include <cstring>

// ------------------------------------------------------------------------------------------------
// Compile-time 256 x 8 5-trit lookup table (TQ1_58 base-3 encoding, bytes 0..242 valid, 243..255 = 0).
// Padded to 8 bytes per entry for fast aligned access.
// ------------------------------------------------------------------------------------------------

#define TQ158_ENTRY(b) \
    (int8_t)(((b) % 3) - 1), \
    (int8_t)((((b) / 3) % 3) - 1), \
    (int8_t)((((b) / 9) % 3) - 1), \
    (int8_t)((((b) / 27) % 3) - 1), \
    (int8_t)((((b) / 81) % 3) - 1), \
    (int8_t)0, (int8_t)0, (int8_t)0

#define TQ158_ENTRY9(base) \
    TQ158_ENTRY((base) + 0), TQ158_ENTRY((base) + 1), TQ158_ENTRY((base) + 2), \
    TQ158_ENTRY((base) + 3), TQ158_ENTRY((base) + 4), TQ158_ENTRY((base) + 5), \
    TQ158_ENTRY((base) + 6), TQ158_ENTRY((base) + 7), TQ158_ENTRY((base) + 8)

#define TQ158_ENTRY27(base) \
    TQ158_ENTRY9((base) + 0), TQ158_ENTRY9((base) + 9), TQ158_ENTRY9((base) + 18)

#define TQ158_ENTRY81(base) \
    TQ158_ENTRY27((base) + 0), TQ158_ENTRY27((base) + 27), TQ158_ENTRY27((base) + 54)

#define TQ158_ZERO \
    (int8_t)0, (int8_t)0, (int8_t)0, (int8_t)0, (int8_t)0, (int8_t)0, (int8_t)0, (int8_t)0

static const __device__ int8_t c_tq158_lut[256 * 8] = {
    TQ158_ENTRY81(0),
    TQ158_ENTRY81(81),
    TQ158_ENTRY81(162),
    TQ158_ZERO, TQ158_ZERO, TQ158_ZERO, TQ158_ZERO, TQ158_ZERO,
    TQ158_ZERO, TQ158_ZERO, TQ158_ZERO, TQ158_ZERO, TQ158_ZERO,
    TQ158_ZERO, TQ158_ZERO, TQ158_ZERO
};

#undef TQ158_ZERO
#undef TQ158_ENTRY81
#undef TQ158_ENTRY27
#undef TQ158_ENTRY9
#undef TQ158_ENTRY

static __device__ __forceinline__ float tq_load_f16_or_f32(const char * base, int64_t idx, bool is_f16) {
    if (is_f16) {
        return __half2float(((const half *) base)[idx]);
    }
    return ((const float *) base)[idx];
}

// ------------------------------------------------------------------------------------------------
// GGML_OP_TEQUILA_MUL_MAT
// ------------------------------------------------------------------------------------------------

static constexpr int TQ_BLOCK_SIZE = 256;
static constexpr int TQ_NWARPS     = TQ_BLOCK_SIZE / WARP_SIZE;

static __global__ void k_tequila_mul_mat_f32(
        const char * __restrict__ packed,
        const char * __restrict__ scales,
        const char * __restrict__ bias,
        const char * __restrict__ x,
        char       * __restrict__ dst,
        const int64_t d_in,
        const int64_t d_out,
        const int64_t n_tok,
        const int64_t packed_cols,
        const size_t  p_nb1,
        const size_t  x_nb1,
        const size_t  dst_nb1,
        const bool    per_row_s,
        const bool    scales_f16,
        const bool    bias_f16) {
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int64_t wid = (int64_t) blockIdx.x * TQ_NWARPS + warp_id;
    if (wid >= d_out * n_tok) {
        return;
    }

    const int64_t tok = wid / d_out;
    const int64_t r   = wid - tok * d_out;

    const uint8_t * p_row = (const uint8_t *) (packed + (size_t) r * p_nb1);
    const float   * x_col = (const float   *) (x + (size_t) tok * x_nb1);

    float acc = 0.0f;
    for (int64_t b = lane_id; b < packed_cols; b += WARP_SIZE) {
        const int byte = (int) p_row[b];
        const int8_t * tr = &c_tq158_lut[byte * 8];
        const int64_t col = b * 5;
        if (col + 4 < d_in) {
            acc += (float) tr[0] * x_col[col + 0]
                 + (float) tr[1] * x_col[col + 1]
                 + (float) tr[2] * x_col[col + 2]
                 + (float) tr[3] * x_col[col + 3]
                 + (float) tr[4] * x_col[col + 4];
        } else {
            const int rem = (int) (d_in - col);
            for (int m = 0; m < rem; ++m) {
                acc += (float) tr[m] * x_col[col + m];
            }
        }
    }

    acc = warp_reduce_sum(acc);

    if (lane_id == 0) {
        const float sc = tq_load_f16_or_f32(scales, per_row_s ? r : 0, scales_f16);
        const float bv = bias ? tq_load_f16_or_f32(bias, r, bias_f16) : 0.0f;
        ((float *) (dst + (size_t) tok * dst_nb1))[r] = sc * acc + bv;
    }
}

bool ggml_cuda_tequila_mul_mat_supported(const ggml_tensor * op) {
    int32_t d_in = 0;
    memcpy(&d_in, op->op_params, sizeof(d_in));
    if (!(d_in > 0 && op->ne[0] > 0 && op->type == GGML_TYPE_F32 && op->nb[0] == sizeof(float) &&
          op->ne[2] == 1 && op->ne[3] == 1 &&
          op->src[0]->type == GGML_TYPE_I8 &&
          (op->src[1]->type == GGML_TYPE_F16 || op->src[1]->type == GGML_TYPE_F32) &&
          op->src[2]->type == GGML_TYPE_F32 &&
          op->src[0]->ne[0] == ((int64_t) d_in + 4) / 5 && op->src[0]->ne[1] == op->ne[0] &&
          (op->src[1]->ne[0] == 1 || op->src[1]->ne[0] == op->ne[0]) &&
          op->src[2]->ne[0] == d_in && op->src[2]->ne[1] == op->ne[1] &&
          op->src[2]->ne[2] == 1 && op->src[2]->ne[3] == 1 &&
          op->src[2]->nb[0] == sizeof(float) &&
          ggml_is_contiguous_rows(op->src[0]) && ggml_is_contiguous(op->src[1]))) {
        return false;
    }
    if (op->src[3] != nullptr) {
        return (op->src[3]->type == GGML_TYPE_F32 || op->src[3]->type == GGML_TYPE_F16) &&
               op->src[3]->ne[0] == op->ne[0] && ggml_is_contiguous(op->src[3]);
    }
    return true;
}

void ggml_cuda_op_tequila_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_tequila_mul_mat_supported(dst));
    const ggml_tensor * packed = dst->src[0];
    const ggml_tensor * scales = dst->src[1];
    const ggml_tensor * x      = dst->src[2];
    const ggml_tensor * bias   = dst->src[3];

    int32_t d_in_i32 = 0;
    memcpy(&d_in_i32, dst->op_params, sizeof(d_in_i32));
    const int64_t d_in        = d_in_i32;
    const int64_t d_out       = dst->ne[0];
    const int64_t n_tok       = dst->ne[1];
    const int64_t packed_cols = packed->ne[0];
    const int64_t total_warps = d_out * n_tok;
    if (total_warps <= 0) {
        return;
    }

    const int64_t grid_x = (total_warps + TQ_NWARPS - 1) / TQ_NWARPS;
    k_tequila_mul_mat_f32<<<(unsigned int) grid_x, TQ_BLOCK_SIZE, 0, ctx.stream()>>>(
        (const char *) packed->data,
        (const char *) scales->data,
        bias ? (const char *) bias->data : nullptr,
        (const char *) x->data,
        (char *) dst->data,
        d_in, d_out, n_tok, packed_cols,
        packed->nb[1], x->nb[1], dst->nb[1],
        scales->ne[0] == d_out,
        scales->type == GGML_TYPE_F16,
        bias != nullptr && bias->type == GGML_TYPE_F16);
}

// ------------------------------------------------------------------------------------------------
// GGML_OP_TEQUILA_MUL_MAT_ID
// ------------------------------------------------------------------------------------------------

static __global__ void k_tequila_mul_mat_id_f32(
        const char * __restrict__ packed,
        const char * __restrict__ scales,
        const char * __restrict__ bias,
        const char * __restrict__ x,
        const char * __restrict__ ids,
        char       * __restrict__ dst,
        const int64_t d_in,
        const int64_t d_out,
        const int64_t n_used,
        const int64_t n_tok,
        const int64_t n_x,
        const int64_t n_expert,
        const int64_t packed_cols,
        const size_t  p_nb1,
        const size_t  p_nb2,
        const size_t  s_nb1,
        const size_t  b_nb1,
        const size_t  x_nb1,
        const size_t  x_nb2,
        const size_t  ids_nb0,
        const size_t  ids_nb1,
        const size_t  dst_nb1,
        const size_t  dst_nb2,
        const bool    per_row_s,
        const bool    scales_f16,
        const bool    bias_f16) {
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int64_t wid = (int64_t) blockIdx.x * TQ_NWARPS + warp_id;
    const int64_t total_warps = d_out * n_used * n_tok;
    if (wid >= total_warps) {
        return;
    }

    const int64_t pair = wid / d_out;
    const int64_t r    = wid - pair * d_out;
    const int64_t s    = pair % n_used;
    const int64_t t    = pair / n_used;

    const int32_t e = *(const int32_t *) (ids + (size_t) s * ids_nb0 + (size_t) t * ids_nb1);
    if (e < 0 || e >= n_expert) {
        if (lane_id == 0) {
            ((float *) (dst + (size_t) s * dst_nb1 + (size_t) t * dst_nb2))[r] = 0.0f;
        }
        return;
    }

    const int64_t ix1     = s % n_x;
    const float   * x_col = (const float   *) (x + (size_t) ix1 * x_nb1 + (size_t) t * x_nb2);
    const uint8_t * p_row = (const uint8_t *) (packed + (size_t) r * p_nb1 + (size_t) e * p_nb2);

    float acc = 0.0f;
    for (int64_t b = lane_id; b < packed_cols; b += WARP_SIZE) {
        const int byte = (int) p_row[b];
        const int8_t * tr = &c_tq158_lut[byte * 8];
        const int64_t col = b * 5;
        if (col + 4 < d_in) {
            acc += (float) tr[0] * x_col[col + 0]
                 + (float) tr[1] * x_col[col + 1]
                 + (float) tr[2] * x_col[col + 2]
                 + (float) tr[3] * x_col[col + 3]
                 + (float) tr[4] * x_col[col + 4];
        } else {
            const int rem = (int) (d_in - col);
            for (int m = 0; m < rem; ++m) {
                acc += (float) tr[m] * x_col[col + m];
            }
        }
    }

    acc = warp_reduce_sum(acc);

    if (lane_id == 0) {
        const float sc = tq_load_f16_or_f32(scales + (size_t) e * s_nb1, per_row_s ? r : 0, scales_f16);
        const float bv = bias ? tq_load_f16_or_f32(bias + (size_t) e * b_nb1, r, bias_f16) : 0.0f;
        ((float *) (dst + (size_t) s * dst_nb1 + (size_t) t * dst_nb2))[r] = sc * acc + bv;
    }
}

bool ggml_cuda_tequila_mul_mat_id_supported(const ggml_tensor * op) {
    int32_t d_in = 0;
    memcpy(&d_in, op->op_params, sizeof(d_in));
    if (!(d_in > 0 && op->ne[0] > 0 && op->type == GGML_TYPE_F32 && op->nb[0] == sizeof(float) &&
          op->ne[3] == 1 &&
          op->src[0]->type == GGML_TYPE_I8 &&
          (op->src[1]->type == GGML_TYPE_F16 || op->src[1]->type == GGML_TYPE_F32) &&
          op->src[2]->type == GGML_TYPE_F32 &&
          op->src[3] != nullptr && op->src[3]->type == GGML_TYPE_I32 &&
          op->src[0]->ne[0] == ((int64_t) d_in + 4) / 5 && op->src[0]->ne[1] == op->ne[0] && op->src[0]->ne[2] > 0 &&
          (op->src[1]->ne[0] == 1 || op->src[1]->ne[0] == op->ne[0]) && op->src[1]->ne[1] == op->src[0]->ne[2] &&
          op->src[2]->ne[0] == d_in && op->src[2]->ne[2] == op->ne[2] && op->src[2]->ne[3] == 1 &&
          op->src[2]->ne[1] > 0 && op->src[3]->ne[0] == op->ne[1] && op->src[3]->ne[1] == op->ne[2] &&
          op->src[3]->ne[0] % op->src[2]->ne[1] == 0 &&
          op->src[2]->nb[0] == sizeof(float) &&
          ggml_is_contiguous_rows(op->src[0]) && ggml_is_contiguous_rows(op->src[1]))) {
        return false;
    }
    if (op->src[4] != nullptr) {
        return (op->src[4]->type == GGML_TYPE_F32 || op->src[4]->type == GGML_TYPE_F16) &&
               op->src[4]->ne[0] == op->ne[0] && op->src[4]->ne[1] == op->src[0]->ne[2] &&
               ggml_is_contiguous_rows(op->src[4]);
    }
    return true;
}

void ggml_cuda_op_tequila_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_tequila_mul_mat_id_supported(dst));
    const ggml_tensor * packed = dst->src[0];
    const ggml_tensor * scales = dst->src[1];
    const ggml_tensor * x      = dst->src[2];
    const ggml_tensor * ids    = dst->src[3];
    const ggml_tensor * bias   = dst->src[4];

    int32_t d_in_i32 = 0;
    memcpy(&d_in_i32, dst->op_params, sizeof(d_in_i32));
    const int64_t d_in        = d_in_i32;
    const int64_t d_out       = dst->ne[0];
    const int64_t n_used      = dst->ne[1];
    const int64_t n_tok       = dst->ne[2];
    const int64_t n_x         = x->ne[1];
    const int64_t n_expert    = packed->ne[2];
    const int64_t packed_cols = packed->ne[0];
    const int64_t total_warps = d_out * n_used * n_tok;
    if (total_warps <= 0) {
        return;
    }

    const int64_t grid_x = (total_warps + TQ_NWARPS - 1) / TQ_NWARPS;
    k_tequila_mul_mat_id_f32<<<(unsigned int) grid_x, TQ_BLOCK_SIZE, 0, ctx.stream()>>>(
        (const char *) packed->data,
        (const char *) scales->data,
        bias ? (const char *) bias->data : nullptr,
        (const char *) x->data,
        (const char *) ids->data,
        (char *) dst->data,
        d_in, d_out, n_used, n_tok, n_x, n_expert, packed_cols,
        packed->nb[1], packed->nb[2],
        scales->nb[1],
        bias ? bias->nb[1] : 0,
        x->nb[1], x->nb[2],
        ids->nb[0], ids->nb[1],
        dst->nb[1], dst->nb[2],
        scales->ne[0] == d_out,
        scales->type == GGML_TYPE_F16,
        bias != nullptr && bias->type == GGML_TYPE_F16);
}

// ------------------------------------------------------------------------------------------------
// GGML_OP_SPARSE_CSR_MUL_MAT
// ------------------------------------------------------------------------------------------------

static __global__ void k_sparse_csr_mul_mat_f32(
        const int32_t * __restrict__ row_ptr,
        const int32_t * __restrict__ col_idx,
        const char    * __restrict__ val,
        const char    * __restrict__ x,
        char          * __restrict__ dst,
        const int64_t d_out,
        const int64_t n_tok,
        const size_t  x_nb1,
        const size_t  dst_nb1,
        const bool    val_f16) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = d_out * n_tok;
    if (idx >= total) {
        return;
    }

    const int64_t tok = idx / d_out;
    const int64_t r   = idx - tok * d_out;
    const int32_t p0  = row_ptr[r];
    const int32_t p1  = row_ptr[r + 1];
    const float * x_col = (const float *) (x + (size_t) tok * x_nb1);

    float acc = 0.0f;
    for (int32_t p = p0; p < p1; ++p) {
        const int32_t c = col_idx[p];
        const float   v = tq_load_f16_or_f32(val, p, val_f16);
        acc += v * x_col[c];
    }
    ((float *) (dst + (size_t) tok * dst_nb1))[r] = acc;
}

bool ggml_cuda_sparse_csr_mul_mat_supported(const ggml_tensor * op) {
    return op->ne[0] > 0 && op->type == GGML_TYPE_F32 && op->nb[0] == sizeof(float) &&
           op->ne[2] == 1 && op->ne[3] == 1 &&
           op->src[0]->type == GGML_TYPE_I32 && op->src[1]->type == GGML_TYPE_I32 &&
           (op->src[2]->type == GGML_TYPE_F16 || op->src[2]->type == GGML_TYPE_F32) &&
           op->src[3]->type == GGML_TYPE_F32 && op->src[3]->ne[0] > 0 &&
           op->src[3]->ne[1] == op->ne[1] && op->src[3]->ne[2] == 1 && op->src[3]->ne[3] == 1 &&
           op->src[0]->ne[0] == op->ne[0] + 1 && op->src[1]->ne[0] == op->src[2]->ne[0] &&
           op->src[3]->nb[0] == sizeof(float) &&
           ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op->src[2]);
}

void ggml_cuda_op_sparse_csr_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_sparse_csr_mul_mat_supported(dst));
    const ggml_tensor * row_ptr = dst->src[0];
    const ggml_tensor * col_idx = dst->src[1];
    const ggml_tensor * val     = dst->src[2];
    const ggml_tensor * x       = dst->src[3];

    const int64_t d_out = dst->ne[0];
    const int64_t n_tok = dst->ne[1];
    const int64_t total = d_out * n_tok;
    if (total <= 0) {
        return;
    }

    const int block = (total <= 4096) ? 64 : 256;
    const int64_t grid = (total + block - 1) / block;
    k_sparse_csr_mul_mat_f32<<<(unsigned int) grid, block, 0, ctx.stream()>>>(
        (const int32_t *) row_ptr->data,
        (const int32_t *) col_idx->data,
        (const char    *) val->data,
        (const char    *) x->data,
        (char          *) dst->data,
        d_out, n_tok,
        x->nb[1], dst->nb[1],
        val->type == GGML_TYPE_F16);
}

// ------------------------------------------------------------------------------------------------
// GGML_OP_SPARSE_CSR_MUL_MAT_ID
// ------------------------------------------------------------------------------------------------

static __global__ void k_sparse_csr_mul_mat_id_f32(
        const int32_t * __restrict__ row_ptr,
        const int32_t * __restrict__ col_idx,
        const char    * __restrict__ val,
        const char    * __restrict__ x,
        const char    * __restrict__ ids,
        char          * __restrict__ dst,
        const int64_t d_out,
        const int64_t n_used,
        const int64_t n_tok,
        const int64_t n_x,
        const int64_t n_expert,
        const size_t  x_nb1,
        const size_t  x_nb2,
        const size_t  ids_nb0,
        const size_t  ids_nb1,
        const size_t  dst_nb1,
        const size_t  dst_nb2,
        const bool    val_f16) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = d_out * n_used * n_tok;
    if (idx >= total) {
        return;
    }

    const int64_t pair = idx / d_out;
    const int64_t r    = idx - pair * d_out;
    const int64_t s    = pair % n_used;
    const int64_t t    = pair / n_used;

    const int32_t e = *(const int32_t *) (ids + (size_t) s * ids_nb0 + (size_t) t * ids_nb1);
    if (e < 0 || e >= n_expert) {
        ((float *) (dst + (size_t) s * dst_nb1 + (size_t) t * dst_nb2))[r] = 0.0f;
        return;
    }

    const int64_t gr = (int64_t) e * d_out + r;
    const int32_t p0 = row_ptr[gr];
    const int32_t p1 = row_ptr[gr + 1];
    const int64_t ix1 = s % n_x;
    const float * x_col = (const float *) (x + (size_t) ix1 * x_nb1 + (size_t) t * x_nb2);

    float acc = 0.0f;
    for (int32_t p = p0; p < p1; ++p) {
        const int32_t c = col_idx[p];
        const float   v = tq_load_f16_or_f32(val, p, val_f16);
        acc += v * x_col[c];
    }
    ((float *) (dst + (size_t) s * dst_nb1 + (size_t) t * dst_nb2))[r] = acc;
}

bool ggml_cuda_sparse_csr_mul_mat_id_supported(const ggml_tensor * op) {
    return op->ne[0] > 0 && op->type == GGML_TYPE_F32 && op->nb[0] == sizeof(float) &&
           op->ne[3] == 1 &&
           op->src[0]->type == GGML_TYPE_I32 && op->src[1]->type == GGML_TYPE_I32 &&
           (op->src[2]->type == GGML_TYPE_F16 || op->src[2]->type == GGML_TYPE_F32) &&
           op->src[3]->type == GGML_TYPE_F32 && op->src[3]->ne[0] > 0 &&
           op->src[3]->ne[2] == op->ne[2] && op->src[3]->ne[3] == 1 &&
           op->src[4] != nullptr && op->src[4]->type == GGML_TYPE_I32 &&
           op->src[4]->ne[0] == op->ne[1] && op->src[4]->ne[1] == op->ne[2] &&
           op->src[0]->ne[0] >= op->ne[0] + 1 && (op->src[0]->ne[0] - 1) % op->ne[0] == 0 &&
           op->src[1]->ne[0] == op->src[2]->ne[0] &&
           op->src[3]->nb[0] == sizeof(float) && op->src[3]->ne[1] > 0 && op->src[4]->ne[0] % op->src[3]->ne[1] == 0 &&
           ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op->src[2]);
}

void ggml_cuda_op_sparse_csr_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_sparse_csr_mul_mat_id_supported(dst));
    const ggml_tensor * row_ptr = dst->src[0];
    const ggml_tensor * col_idx = dst->src[1];
    const ggml_tensor * val     = dst->src[2];
    const ggml_tensor * x       = dst->src[3];
    const ggml_tensor * ids     = dst->src[4];

    const int64_t d_out    = dst->ne[0];
    const int64_t n_used   = dst->ne[1];
    const int64_t n_tok    = dst->ne[2];
    const int64_t n_x      = x->ne[1];
    const int64_t n_expert = (row_ptr->ne[0] - 1) / d_out;
    const int64_t total    = d_out * n_used * n_tok;
    if (total <= 0) {
        return;
    }

    const int block = (total <= 4096) ? 64 : 256;
    const int64_t grid = (total + block - 1) / block;
    k_sparse_csr_mul_mat_id_f32<<<(unsigned int) grid, block, 0, ctx.stream()>>>(
        (const int32_t *) row_ptr->data,
        (const int32_t *) col_idx->data,
        (const char    *) val->data,
        (const char    *) x->data,
        (const char    *) ids->data,
        (char          *) dst->data,
        d_out, n_used, n_tok, n_x, n_expert,
        x->nb[1], x->nb[2],
        ids->nb[0], ids->nb[1],
        dst->nb[1], dst->nb[2],
        val->type == GGML_TYPE_F16);
}

// ------------------------------------------------------------------------------------------------
// GGML_OP_SUPER_EXPERT_ROUTE
// ------------------------------------------------------------------------------------------------

static __global__ void k_super_expert_route(
        const char    * __restrict__ ids,
        const int32_t * __restrict__ se_ids,
        char          * __restrict__ dst,
        const int64_t n_used,
        const int64_t n_tok,
        const int64_t n_se,
        const size_t  ids_nb0,
        const size_t  ids_nb1,
        const size_t  dst_nb0,
        const size_t  dst_nb1,
        const size_t  dst_nb2,
        const int32_t mode) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = n_used * n_tok;
    if (idx >= total) {
        return;
    }

    const int64_t s = idx % n_used;
    const int64_t t = idx / n_used;
    const int32_t e = *(const int32_t *) (ids + (size_t) s * ids_nb0 + (size_t) t * ids_nb1);

    int32_t match = -1;
    for (int64_t k = 0; k < n_se; ++k) {
        if (se_ids[k] == e) {
            match = (int32_t) k;
            break;
        }
    }

    if (mode == 0) {
        *(int32_t *) (dst + (size_t) s * dst_nb0 + (size_t) t * dst_nb1) = (match >= 0) ? match : -1;
    } else {
        *(float *) (dst + (size_t) s * dst_nb1 + (size_t) t * dst_nb2) = (match >= 0) ? 1.0f : 0.0f;
    }
}

bool ggml_cuda_super_expert_route_supported(const ggml_tensor * op) {
    int32_t mode = 0;
    memcpy(&mode, op->op_params, sizeof(mode));
    return op->src[0]->type == GGML_TYPE_I32 && op->src[1]->type == GGML_TYPE_I32 &&
           ggml_is_contiguous(op->src[1]) &&
           ((mode == 0 && op->type == GGML_TYPE_I32 &&
             op->ne[0] == op->src[0]->ne[0] && op->ne[1] == op->src[0]->ne[1] && op->ne[2] == 1 && op->ne[3] == 1) ||
            (mode == 1 && op->type == GGML_TYPE_F32 &&
             op->ne[0] == 1 && op->ne[1] == op->src[0]->ne[0] && op->ne[2] == op->src[0]->ne[1] && op->ne[3] == 1));
}

void ggml_cuda_op_super_expert_route(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_super_expert_route_supported(dst));
    const ggml_tensor * ids    = dst->src[0];
    const ggml_tensor * se_ids = dst->src[1];

    int32_t mode = 0;
    memcpy(&mode, dst->op_params, sizeof(mode));

    const int64_t n_used = ids->ne[0];
    const int64_t n_tok  = ids->ne[1];
    const int64_t n_se   = se_ids->ne[0];
    const int64_t total  = n_used * n_tok;
    if (total <= 0) {
        return;
    }

    const int block = (total <= 4096) ? 64 : 256;
    const int64_t grid = (total + block - 1) / block;
    k_super_expert_route<<<(unsigned int) grid, block, 0, ctx.stream()>>>(
        (const char    *) ids->data,
        (const int32_t *) se_ids->data,
        (char          *) dst->data,
        n_used, n_tok, n_se,
        ids->nb[0], ids->nb[1],
        dst->nb[0], dst->nb[1], dst->nb[2],
        mode);
}

// ------------------------------------------------------------------------------------------------
// Fused Super-Expert route-mask + blend: dst[r, s, t] = (ids[s, t] in se_ids) ? y_se : y_low
// ------------------------------------------------------------------------------------------------

static __global__ void k_super_expert_blend_f32(
        const char    * __restrict__ ids,
        const int32_t * __restrict__ se_ids,
        const char    * __restrict__ y_low,
        const char    * __restrict__ y_se,
        char          * __restrict__ dst,
        const int64_t d_out,
        const int64_t n_used,
        const int64_t n_se,
        const size_t  ids_nb0,
        const size_t  ids_nb1,
        const size_t  low_nb1,
        const size_t  low_nb2,
        const size_t  se_nb1,
        const size_t  se_nb2,
        const size_t  dst_nb1,
        const size_t  dst_nb2) {
    const int64_t pair = (int64_t) blockIdx.y;
    const int64_t s    = pair % n_used;
    const int64_t t    = pair / n_used;
    const int32_t e    = *(const int32_t *) (ids + (size_t) s * ids_nb0 + (size_t) t * ids_nb1);

    bool hit = false;
    for (int64_t k = 0; k < n_se; ++k) {
        if (se_ids[k] == e) {
            hit = true;
            break;
        }
    }

    const float * src_row = hit
        ? (const float *) (y_se  + (size_t) s * se_nb1  + (size_t) t * se_nb2)
        : (const float *) (y_low + (size_t) s * low_nb1 + (size_t) t * low_nb2);
    float * dst_row = (float *) (dst + (size_t) s * dst_nb1 + (size_t) t * dst_nb2);

    const int64_t idx4 = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx4 + 3 < d_out) {
        const bool aligned = ((((uintptr_t) src_row) & 15) == 0) && ((((uintptr_t) dst_row) & 15) == 0);
        if (aligned) {
            *(float4 *) (dst_row + idx4) = *(const float4 *) (src_row + idx4);
        } else {
            dst_row[idx4 + 0] = src_row[idx4 + 0];
            dst_row[idx4 + 1] = src_row[idx4 + 1];
            dst_row[idx4 + 2] = src_row[idx4 + 2];
            dst_row[idx4 + 3] = src_row[idx4 + 3];
        }
    } else {
        for (int64_t r = idx4; r < d_out; ++r) {
            dst_row[r] = src_row[r];
        }
    }
}

void ggml_cuda_op_super_expert_blend(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * ids,
        const ggml_tensor         * se_ids,
        const ggml_tensor         * y_low,
        const ggml_tensor         * y_se,
        ggml_tensor               * dst) {
    const int64_t d_out  = dst->ne[0];
    const int64_t n_used = dst->ne[1];
    const int64_t n_tok  = dst->ne[2];
    const int64_t n_se   = se_ids->ne[0];
    const int64_t n_pairs = n_used * n_tok;
    if (d_out <= 0 || n_pairs <= 0) {
        return;
    }

    const int64_t n_vec4 = (d_out + 3) / 4;
    const int     block  = (n_vec4 <= 256) ? 64 : 128;
    const dim3    grid((unsigned) ((n_vec4 + block - 1) / block), (unsigned) n_pairs);
    k_super_expert_blend_f32<<<grid, block, 0, ctx.stream()>>>(
        (const char    *) ids->data,
        (const int32_t *) se_ids->data,
        (const char    *) y_low->data,
        (const char    *) y_se->data,
        (char          *) dst->data,
        d_out, n_used, n_se,
        ids->nb[0], ids->nb[1],
        y_low->nb[1], y_low->nb[2],
        y_se->nb[1], y_se->nb[2],
        dst->nb[1], dst->nb[2]);
    CUDA_CHECK(cudaGetLastError());
}

// ------------------------------------------------------------------------------------------------
// Fused affine residual blend: dst = (h + h_bias) * h_scale + (r + r_bias) * r_scale
// ------------------------------------------------------------------------------------------------

static __global__ void k_affine_res_blend_f32(
        const float * __restrict__ h,
        const float * __restrict__ hb,
        const float * __restrict__ hs,
        const float * __restrict__ r,
        const float * __restrict__ rb,
        const float * __restrict__ rs,
        float       * __restrict__ dst,
        const int64_t ne0,
        const int64_t nrows,
        const bool    hb_scalar,
        const bool    hs_scalar,
        const bool    rb_scalar,
        const bool    rs_scalar) {
    const int64_t total = ne0 * nrows;
    const int64_t idx   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (!hb_scalar && !hs_scalar && !rb_scalar && !rs_scalar && (ne0 & 3) == 0) {
        const int64_t total4 = total >> 2;
        if (idx >= total4) {
            return;
        }
        const int64_t ne0_4 = ne0 >> 2;
        const int64_t col4  = idx % ne0_4;
        const float4 vh  = ((const float4 *) h )[idx];
        const float4 vhb = hb ? ((const float4 *) hb)[col4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 vhs = ((const float4 *) hs)[col4];
        const float4 vr  = ((const float4 *) r )[idx];
        const float4 vrb = ((const float4 *) rb)[col4];
        const float4 vrs = ((const float4 *) rs)[col4];
        float4 vo;
        vo.x = (vh.x + vhb.x) * vhs.x + (vr.x + vrb.x) * vrs.x;
        vo.y = (vh.y + vhb.y) * vhs.y + (vr.y + vrb.y) * vrs.y;
        vo.z = (vh.z + vhb.z) * vhs.z + (vr.z + vrb.z) * vrs.z;
        vo.w = (vh.w + vhb.w) * vhs.w + (vr.w + vrb.w) * vrs.w;
        ((float4 *) dst)[idx] = vo;
        return;
    }
    if (idx >= total) {
        return;
    }
    const int64_t col = idx % ne0;
    const float vh  = h[idx];
    const float vhb = hb ? hb[hb_scalar ? 0 : col] : 0.0f;
    const float vhs = hs[hs_scalar ? 0 : col];
    const float vr  = r[idx];
    const float vrb = rb[rb_scalar ? 0 : col];
    const float vrs = rs[rs_scalar ? 0 : col];
    dst[idx] = (vh + vhb) * vhs + (vr + vrb) * vrs;
}

void ggml_cuda_op_affine_res_blend(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * h,
        const ggml_tensor         * h_bias,
        const ggml_tensor         * h_scale,
        const ggml_tensor         * r,
        const ggml_tensor         * r_bias,
        const ggml_tensor         * r_scale,
        ggml_tensor               * dst) {
    const int64_t ne0   = dst->ne[0];
    const int64_t nrows = ggml_nrows(dst);
    const int64_t total = ne0 * nrows;
    if (total <= 0) {
        return;
    }
    const bool hb_null   = (h_bias == nullptr);
    const bool hb_scalar = (!hb_null && h_bias->ne[0] == 1);
    const bool hs_scalar = (h_scale->ne[0] == 1);
    const bool rb_scalar = (r_bias->ne[0]  == 1);
    const bool rs_scalar = (r_scale->ne[0] == 1);
    const bool vec4_ok   = !hb_scalar && !hs_scalar && !rb_scalar && !rs_scalar &&
                           ((ne0 & 3) == 0) &&
                           ((((uintptr_t) h->data)       & 15) == 0) &&
                           (hb_null || ((((uintptr_t) h_bias->data) & 15) == 0)) &&
                           ((((uintptr_t) h_scale->data) & 15) == 0) &&
                           ((((uintptr_t) r->data)       & 15) == 0) &&
                           ((((uintptr_t) r_bias->data)  & 15) == 0) &&
                           ((((uintptr_t) r_scale->data) & 15) == 0) &&
                           ((((uintptr_t) dst->data)     & 15) == 0);
    const int64_t n_work = vec4_ok ? (total >> 2) : total;
    const int     block  = (n_work <= 512) ? 64 : 256;
    const int64_t grid   = (n_work + block - 1) / block;
    k_affine_res_blend_f32<<<(unsigned) grid, block, 0, ctx.stream()>>>(
        (const float *) h->data,
        hb_null ? nullptr : (const float *) h_bias->data,
        (const float *) h_scale->data,
        (const float *) r->data,
        (const float *) r_bias->data,
        (const float *) r_scale->data,
        (float       *) dst->data,
        ne0, nrows,
        hb_scalar, hs_scalar, rb_scalar, rs_scalar);
    CUDA_CHECK(cudaGetLastError());
}

static bool zaya_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b || !a->data || !b->data) {
        return false;
    }
    const uintptr_t a0 = (uintptr_t) a->data;
    const uintptr_t a1 = a0 + ggml_nbytes(a);
    const uintptr_t b0 = (uintptr_t) b->data;
    const uintptr_t b1 = b0 + ggml_nbytes(b);
    return a0 < b1 && b0 < a1;
}

// ------------------------------------------------------------------------------------------------
// Fused ZAYA FFN RMSNorm + Router Down-Projection (2 outputs: out_norm + out_rh, bs=1):
//   out_norm = rms_norm(x, eps) * norm_w
//   out_rh   = out_norm @ w^T + bias [+ prev_h * eda_scale]
// Eliminates 40 rms_norm_f32_vec4 kernel launches + barriers per token.
// ------------------------------------------------------------------------------------------------

// Dynamic LDS s_xn (8 KiB for d_in=2048 instead of 16 KiB static) + 2-row/block (128 blocks = 2 blocks/CU
// on R9700, 128 threads = 4 warps/block = 8 waves/CU) with 2x unrolled float4 dot loop.
static __global__ void k_zaya_norm_router_down_f32_bs1(
        const float * __restrict__ x,
        const float * __restrict__ norm_w,
        const float                eps,
        const float * __restrict__ w,
        const float * __restrict__ bias,
        const float * __restrict__ prev_h,
        const float * __restrict__ eda_scale,
        float       * __restrict__ out_norm,
        float       * __restrict__ out_rh,
        const int64_t              d_in,
        const int64_t              d_out,
        const bool                 eda_scalar) {
    constexpr int BLOCK_THREADS = 128;
    constexpr int N_WARPS       = BLOCK_THREADS / WARP_SIZE;
    constexpr int ROWS_PER_BLK  = 2;
    constexpr int THREADS_ROW   = BLOCK_THREADS / ROWS_PER_BLK; // 64 threads/row
    constexpr int WARPS_ROW     = THREADS_ROW / WARP_SIZE;      // 2 warps/row on wave32, 1 on wave64
    extern __shared__ float s_xn[];                             // dynamic d_in floats (8 KiB for d_in=2048)
    __shared__ float s_red[N_WARPS];

    const int     tid     = (int) threadIdx.x;
    const int     warp_id = tid / WARP_SIZE;
    const int     lane    = tid & (WARP_SIZE - 1);
    const int64_t r_base  = (int64_t) blockIdx.x * ROWS_PER_BLK;

    const float4 * x4  = (const float4 *) x;
    const float4 * nw4 = (const float4 *) norm_w;
    const int64_t  d4  = d_in >> 2;

    // 1. Load x once into registers (for d_in <= 2048 -> 4 float4s/thread!), compute inv_rms
    float4 x_reg[4];
    const bool use_reg = (d4 <= 4 * BLOCK_THREADS);
    float ss = 0.0f;
    if (use_reg) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int64_t k = (int64_t) i * BLOCK_THREADS + tid;
            if (k < d4) {
                const float4 xv = x4[k];
                x_reg[i] = xv;
                ss = fmaf(xv.x, xv.x, ss);
                ss = fmaf(xv.y, xv.y, ss);
                ss = fmaf(xv.z, xv.z, ss);
                ss = fmaf(xv.w, xv.w, ss);
            }
        }
    } else {
        for (int64_t k = tid; k < d4; k += BLOCK_THREADS) {
            const float4 xv = x4[k];
            ss = fmaf(xv.x, xv.x, ss);
            ss = fmaf(xv.y, xv.y, ss);
            ss = fmaf(xv.z, xv.z, ss);
            ss = fmaf(xv.w, xv.w, ss);
        }
    }
    ss = warp_reduce_sum<WARP_SIZE>(ss);
    if (lane == 0) {
        s_red[warp_id] = ss;
    }
    __syncthreads();
    if (warp_id == 0) {
        float sum = (lane < N_WARPS) ? s_red[lane] : 0.0f;
        sum = warp_reduce_sum<WARP_SIZE>(sum);
        if (lane == 0) {
            s_red[0] = rsqrtf(sum / (float) d_in + eps);
        }
    }
    __syncthreads();
    const float inv_rms = s_red[0];

    // 2. Write normalized x into LDS s_xn (and global out_norm from block 0)
    float4 * s_xn4     = (float4 *) s_xn;
    float4 * out_norm4 = (blockIdx.x == 0) ? (float4 *) out_norm : nullptr;
    if (use_reg) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int64_t k = (int64_t) i * BLOCK_THREADS + tid;
            if (k < d4) {
                const float4 xv = x_reg[i];
                const float4 nv = nw4[k];
                const float4 xn = make_float4(
                    xv.x * inv_rms * nv.x,
                    xv.y * inv_rms * nv.y,
                    xv.z * inv_rms * nv.z,
                    xv.w * inv_rms * nv.w);
                s_xn4[k] = xn;
                if (out_norm4 != nullptr) {
                    out_norm4[k] = xn;
                }
            }
        }
    } else {
        for (int64_t k = tid; k < d4; k += BLOCK_THREADS) {
            const float4 xv = x4[k];
            const float4 nv = nw4[k];
            const float4 xn = make_float4(
                xv.x * inv_rms * nv.x,
                xv.y * inv_rms * nv.y,
                xv.z * inv_rms * nv.z,
                xv.w * inv_rms * nv.w);
            s_xn4[k] = xn;
            if (out_norm4 != nullptr) {
                out_norm4[k] = xn;
            }
        }
    }
    __syncthreads();

    // 3. 2 rows/block, 64 threads/row reading s_xn from LDS and w coalesced from GDDR6
    const int     row_local = tid / THREADS_ROW;
    const int     row_tid   = tid & (THREADS_ROW - 1);
    const int64_t r         = r_base + row_local;
    float acc = 0.0f;
    if (r < d_out) {
        const float4 * w4 = (const float4 *) (w + r * d_in);
        #pragma unroll 2
        for (int64_t k = row_tid; k < d4; k += THREADS_ROW) {
            const float4 wv = w4[k];
            const float4 xn = s_xn4[k];
            acc = fmaf(wv.x, xn.x, fmaf(wv.y, xn.y, fmaf(wv.z, xn.z, fmaf(wv.w, xn.w, acc))));
        }
    }
    acc = warp_reduce_sum<WARP_SIZE>(acc);
    if (lane == 0) {
        s_red[warp_id] = acc;
    }
    __syncthreads();
    if (tid < ROWS_PER_BLK) {
        const int64_t rr = r_base + tid;
        if (rr < d_out) {
            float sum = 0.0f;
            #pragma unroll
            for (int wi = 0; wi < WARPS_ROW; ++wi) {
                sum += s_red[tid * WARPS_ROW + wi];
            }
            float out = sum + (bias ? bias[rr] : 0.0f);
            if (prev_h != nullptr && eda_scale != nullptr) {
                const float e_val = eda_scalar ? eda_scale[0] : eda_scale[rr];
                out = fmaf(prev_h[rr], e_val, out);
            }
            out_rh[rr] = out;
        }
    }
}

bool ggml_cuda_op_zaya_norm_router_down(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * x,
        const ggml_tensor         * norm_w,
        float                       eps,
        const ggml_tensor         * w,
        const ggml_tensor         * bias,
        const ggml_tensor         * prev_h,
        const ggml_tensor         * eda_scale,
        ggml_tensor               * out_norm,
        ggml_tensor               * out_rh) {
    if (!x || !norm_w || !w || !out_norm || !out_rh) {
        return false;
    }
    const int64_t d_in  = w->ne[0];
    const int64_t d_out = w->ne[1];
    const int64_t n_tok = x->ne[1];
    if (n_tok != 1 || d_in <= 0 || d_in > 4096 || d_out <= 0 || (d_in & 3) != 0 ||
        x->type != GGML_TYPE_F32 || norm_w->type != GGML_TYPE_F32 ||
        w->type != GGML_TYPE_F32 || out_norm->type != GGML_TYPE_F32 || out_rh->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(x) || !ggml_is_contiguous(norm_w) || !ggml_is_contiguous(w) ||
        !ggml_is_contiguous(out_norm) || !ggml_is_contiguous(out_rh)) {
        return false;
    }
    if (bias && (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias))) {
        return false;
    }
    if (prev_h && (prev_h->type != GGML_TYPE_F32 || !ggml_is_contiguous(prev_h))) {
        return false;
    }
    if (eda_scale && (eda_scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(eda_scale))) {
        return false;
    }
    if (zaya_tensors_overlap(out_norm, x) || zaya_tensors_overlap(out_rh, x) ||
        zaya_tensors_overlap(out_norm, out_rh) || zaya_tensors_overlap(out_norm, prev_h) ||
        (prev_h && out_rh->data != prev_h->data && zaya_tensors_overlap(out_rh, prev_h))) {
        return false;
    }
    const bool eda_scalar = (eda_scale != nullptr && eda_scale->ne[0] == 1);
    const unsigned grid = (unsigned) ((d_out + 1) / 2);
    const size_t shmem = (size_t) d_in * sizeof(float);
    k_zaya_norm_router_down_f32_bs1<<<grid, 128, shmem, ctx.stream()>>>(
        (const float *) x->data, (const float *) norm_w->data, eps,
        (const float *) w->data,
        bias ? (const float *) bias->data : nullptr,
        prev_h ? (const float *) prev_h->data : nullptr,
        eda_scale ? (const float *) eda_scale->data : nullptr,
        (float *) out_norm->data, (float *) out_rh->data,
        d_in, d_out, eda_scalar);
    CUDA_CHECK(cudaGetLastError());
    return true;
}


// ------------------------------------------------------------------------------------------------
// Fused ZAYA Attention Q8_0 DP4A Kernels:
//   1. k_zaya_norm_qkv_q8_0_f32: RMSNorm + 4x Q8_0 matvec (wq, wk, wv_cur, wv_del) in 1 kernel
//   2. k_zaya_wo_res_q8_0_f32:   Q8_0 matvec (wo) + 5-op affine residual blend in 1 kernel
// Quantizes normalized/attention activations on-the-fly into Q8_0 LDS blocks and uses hardware
// dp4a (v_dot4_i32_i8 on RDNA4 / __dp4a on CUDA) with 8-lanes-per-block coalesced weight reads.
// ------------------------------------------------------------------------------------------------

static __device__ __forceinline__ int zaya_get_int_b2(const void * p, int i32) {
    const uint16_t * p16 = (const uint16_t *) p;
    return ((int) p16[2 * i32 + 0]) | (((int) p16[2 * i32 + 1]) << 16);
}

static __device__ __forceinline__ int zaya_pack_i8x4(float a, float b, float c, float d, float id) {
    const int q0 = __float2int_rn(a * id) & 0xFF;
    const int q1 = __float2int_rn(b * id) & 0xFF;
    const int q2 = __float2int_rn(c * id) & 0xFF;
    const int q3 = __float2int_rn(d * id) & 0xFF;
    return q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
}

static __global__ void k_zaya_norm_qkv_q8_0_f32(
        const float * __restrict__ x,
        const float * __restrict__ norm_w,
        const float                eps,
        const char  * __restrict__ wq,     const size_t wq_nb1,
        const char  * __restrict__ wk,     const size_t wk_nb1,
        const char  * __restrict__ wv_cur, const size_t wvc_nb1,
        const char  * __restrict__ wv_del, const size_t wvd_nb1,
        float       * __restrict__ out_q,
        float       * __restrict__ out_k,
        float       * __restrict__ out_vc,
        float       * __restrict__ out_vd,
        const int64_t              d_in,
        const int64_t              n_q,
        const int64_t              n_k,
        const int64_t              n_vc,
        const int64_t              n_vd) {
    constexpr int BLOCK_THREADS = 256;
    constexpr int N_WARPS       = BLOCK_THREADS / WARP_SIZE;
    constexpr int B_STEP        = WARP_SIZE >> 3; // 4 on wave32/CUDA, 8 on wave64
    __shared__ int   s_xq[1024]; // up to d_in = 4096 (4 KiB)
    __shared__ float s_xd[128];  // up to 128 Q8_0 blocks (512 B)
    __shared__ float s_red[N_WARPS];

    const int     tid     = (int) threadIdx.x;
    const int     warp_id = tid / WARP_SIZE;
    const int     lane    = tid & (WARP_SIZE - 1);
    const int64_t tok     = (int64_t) blockIdx.y;
    const int64_t r0      = ((int64_t) blockIdx.x * N_WARPS + (int64_t) warp_id) * 2;
    const int64_t total_r = n_q + n_k + n_vc + n_vd;

    const float4 * x4    = (const float4 *) (x + tok * d_in);
    const float4 * nw4   = (const float4 *) norm_w;
    const int      d4    = (int) (d_in >> 2);
    const int      n_blk = (int) (d_in / QK8_0);

    // 1. RMSNorm sum of squares (register-cache x for d_in == 2048 -> 2 float4s/thread, single load!)
    const int grp = tid >> 2;
    const int sub = tid & 3;
    const bool single_pass = (n_blk <= (BLOCK_THREADS >> 2)); // true for d_in <= 2048!
    float4 x_c0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 x_c1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float ss = 0.0f;
    if (single_pass) {
        if (grp < n_blk) {
            const int idx0 = grp * 8 + sub * 2;
            x_c0 = x4[idx0 + 0];
            x_c1 = x4[idx0 + 1];
            ss = fmaf(x_c0.x, x_c0.x, fmaf(x_c0.y, x_c0.y, fmaf(x_c0.z, x_c0.z, x_c0.w * x_c0.w)));
            ss = fmaf(x_c1.x, x_c1.x, fmaf(x_c1.y, x_c1.y, fmaf(x_c1.z, x_c1.z, fmaf(x_c1.w, x_c1.w, ss))));
        }
    } else {
        for (int k = tid; k < d4; k += BLOCK_THREADS) {
            const float4 xv = x4[k];
            ss = fmaf(xv.x, xv.x, ss);
            ss = fmaf(xv.y, xv.y, ss);
            ss = fmaf(xv.z, xv.z, ss);
            ss = fmaf(xv.w, xv.w, ss);
        }
    }
    ss = warp_reduce_sum<WARP_SIZE>(ss);
    if (lane == 0) {
        s_red[warp_id] = ss;
    }
    __syncthreads();
    if (warp_id == 0) {
        float sum = (lane < N_WARPS) ? s_red[lane] : 0.0f;
        sum = warp_reduce_sum<WARP_SIZE>(sum);
        if (lane == 0) {
            s_red[0] = rsqrtf(sum / (float) d_in + eps);
        }
    }
    __syncthreads();
    const float inv_rms = s_red[0];

    // 2. Multiply by norm_w and quantize directly into Q8_0 LDS blocks (192 blocks = 2x less L2 traffic!)
    if (single_pass) {
        if (grp < n_blk) {
            const int idx0 = grp * 8 + sub * 2;
            const float4 nv0 = nw4[idx0 + 0];
            const float4 nv1 = nw4[idx0 + 1];
            const float v0 = x_c0.x * inv_rms * nv0.x;
            const float v1 = x_c0.y * inv_rms * nv0.y;
            const float v2 = x_c0.z * inv_rms * nv0.z;
            const float v3 = x_c0.w * inv_rms * nv0.w;
            const float v4 = x_c1.x * inv_rms * nv1.x;
            const float v5 = x_c1.y * inv_rms * nv1.y;
            const float v6 = x_c1.z * inv_rms * nv1.z;
            const float v7 = x_c1.w * inv_rms * nv1.w;

            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
            amax = fmaxf(amax, __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, amax, 2));

            const float d  = amax * (1.0f / 127.0f);
            const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            s_xq[idx0 + 0] = zaya_pack_i8x4(v0, v1, v2, v3, id);
            s_xq[idx0 + 1] = zaya_pack_i8x4(v4, v5, v6, v7, id);
            if (sub == 0) {
                s_xd[grp] = d;
            }
        }
    } else {
        for (int b = grp; b < n_blk; b += (BLOCK_THREADS >> 2)) {
            const int idx0 = b * 8 + sub * 2;
            const float4 xv0 = x4[idx0 + 0];
            const float4 xv1 = x4[idx0 + 1];
            const float4 nv0 = nw4[idx0 + 0];
            const float4 nv1 = nw4[idx0 + 1];
            const float v0 = xv0.x * inv_rms * nv0.x;
            const float v1 = xv0.y * inv_rms * nv0.y;
            const float v2 = xv0.z * inv_rms * nv0.z;
            const float v3 = xv0.w * inv_rms * nv0.w;
            const float v4 = xv1.x * inv_rms * nv1.x;
            const float v5 = xv1.y * inv_rms * nv1.y;
            const float v6 = xv1.z * inv_rms * nv1.z;
            const float v7 = xv1.w * inv_rms * nv1.w;

            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
            amax = fmaxf(amax, __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, amax, 2));

            const float d  = amax * (1.0f / 127.0f);
            const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            s_xq[idx0 + 0] = zaya_pack_i8x4(v0, v1, v2, v3, id);
            s_xq[idx0 + 1] = zaya_pack_i8x4(v4, v5, v6, v7, id);
            if (sub == 0) {
                s_xd[b] = d;
            }
        }
    }
    __syncthreads();

    if (r0 >= total_r) {
        return;
    }

    // 3. Dispatch 2 rows per warp (192 blocks = 3 blocks/CU on RDNA4):
    // cuts redundant RMSNorm + Q8_0 quantization passes 2x and reuses s_xq/s_xd across 2 rows.
    auto resolve_row = [&](int64_t rr, const block_q8_0 *& w_row, float *& dst_p) {
        if (rr < n_q) {
            w_row = (const block_q8_0 *) (wq + (size_t) rr * wq_nb1);
            dst_p = out_q + tok * n_q + rr;
        } else if (rr < n_q + n_k) {
            const int64_t lr = rr - n_q;
            w_row = (const block_q8_0 *) (wk + (size_t) lr * wk_nb1);
            dst_p = out_k + tok * n_k + lr;
        } else if (rr < n_q + n_k + n_vc) {
            const int64_t lr = rr - n_q - n_k;
            w_row = (const block_q8_0 *) (wv_cur + (size_t) lr * wvc_nb1);
            dst_p = out_vc + tok * n_vc + lr;
        } else {
            const int64_t lr = rr - n_q - n_k - n_vc;
            w_row = (const block_q8_0 *) (wv_del + (size_t) lr * wvd_nb1);
            dst_p = out_vd + tok * n_vd + lr;
        }
    };

    const bool has1 = (r0 + 1 < total_r);
    const block_q8_0 * w_row0 = nullptr;
    const block_q8_0 * w_row1 = nullptr;
    float            * dst_p0 = nullptr;
    float            * dst_p1 = nullptr;
    resolve_row(r0, w_row0, dst_p0);
    if (has1) {
        resolve_row(r0 + 1, w_row1, dst_p1);
    }

    const int b_lane = lane >> 3;
    const int j      = lane & 7;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = b_lane; b < n_blk; b += B_STEP) {
        const int   xq4 = s_xq[b * 8 + j];
        const float xd  = s_xd[b];
        const block_q8_0 & blk0 = w_row0[b];
        acc0 = fmaf(__half2float(blk0.d) * xd, (float) ggml_cuda_dp4a(zaya_get_int_b2(blk0.qs, j), xq4, 0), acc0);
        if (has1) {
            const block_q8_0 & blk1 = w_row1[b];
            acc1 = fmaf(__half2float(blk1.d) * xd, (float) ggml_cuda_dp4a(zaya_get_int_b2(blk1.qs, j), xq4, 0), acc1);
        }
    }
    acc0 = warp_reduce_sum<WARP_SIZE>(acc0);
    if (has1) {
        acc1 = warp_reduce_sum<WARP_SIZE>(acc1);
    }
    if (lane == 0) {
        *dst_p0 = acc0;
        if (has1) {
            *dst_p1 = acc1;
        }
    }
}

bool ggml_cuda_op_zaya_norm_qkv_q8_0(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * x,
        const ggml_tensor         * norm_w,
        float                       eps,
        const ggml_tensor         * wq,
        const ggml_tensor         * wk,
        const ggml_tensor         * wv_cur,
        const ggml_tensor         * wv_del,
        ggml_tensor               * out_q,
        ggml_tensor               * out_k,
        ggml_tensor               * out_vc,
        ggml_tensor               * out_vd) {
    if (!x || !norm_w || !wq || !wk || !wv_cur || !wv_del || !out_q || !out_k || !out_vc || !out_vd) {
        return false;
    }
    const int64_t d_in  = x->ne[0];
    const int64_t n_tok = x->ne[1];
    if (n_tok <= 0 || n_tok > 8 || d_in <= 0 || d_in > 4096 || (d_in % QK8_0) != 0 ||
        x->type != GGML_TYPE_F32 || norm_w->type != GGML_TYPE_F32 ||
        wq->type != GGML_TYPE_Q8_0 || wk->type != GGML_TYPE_Q8_0 ||
        wv_cur->type != GGML_TYPE_Q8_0 || wv_del->type != GGML_TYPE_Q8_0 ||
        out_q->type != GGML_TYPE_F32 || out_k->type != GGML_TYPE_F32 ||
        out_vc->type != GGML_TYPE_F32 || out_vd->type != GGML_TYPE_F32 ||
        x->ne[2] != 1 || x->ne[3] != 1 || norm_w->ne[0] != d_in ||
        wq->ne[0] != d_in || wk->ne[0] != d_in || wv_cur->ne[0] != d_in || wv_del->ne[0] != d_in ||
        wq->ne[2] != 1 || wk->ne[2] != 1 || wv_cur->ne[2] != 1 || wv_del->ne[2] != 1 ||
        !ggml_is_contiguous(x) || !ggml_is_contiguous(norm_w) ||
        !ggml_is_contiguous(out_q) || !ggml_is_contiguous(out_k) ||
        !ggml_is_contiguous(out_vc) || !ggml_is_contiguous(out_vd)) {
        return false;
    }
    if (zaya_tensors_overlap(out_q, x) || zaya_tensors_overlap(out_k, x) ||
        zaya_tensors_overlap(out_vc, x) || zaya_tensors_overlap(out_vd, x) ||
        zaya_tensors_overlap(out_q, out_k) || zaya_tensors_overlap(out_q, out_vc) ||
        zaya_tensors_overlap(out_q, out_vd) || zaya_tensors_overlap(out_k, out_vc) ||
        zaya_tensors_overlap(out_k, out_vd) || zaya_tensors_overlap(out_vc, out_vd)) {
        return false;
    }
    const int64_t n_q     = wq->ne[1];
    const int64_t n_k     = wk->ne[1];
    const int64_t n_vc    = wv_cur->ne[1];
    const int64_t n_vd    = wv_del->ne[1];
    const int64_t total_r = n_q + n_k + n_vc + n_vd;
    constexpr int BLOCK_THREADS  = 256;
    constexpr int N_WARPS        = BLOCK_THREADS / WARP_SIZE;
    constexpr int ROWS_PER_BLOCK = N_WARPS * 2;
    const dim3 grid((unsigned) ((total_r + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK), (unsigned) n_tok);

    k_zaya_norm_qkv_q8_0_f32<<<grid, BLOCK_THREADS, 0, ctx.stream()>>>(
        (const float *) x->data, (const float *) norm_w->data, eps,
        (const char *) wq->data, wq->nb[1],
        (const char *) wk->data, wk->nb[1],
        (const char *) wv_cur->data, wv_cur->nb[1],
        (const char *) wv_del->data, wv_del->nb[1],
        (float *) out_q->data, (float *) out_k->data,
        (float *) out_vc->data, (float *) out_vd->data,
        d_in, n_q, n_k, n_vc, n_vd);
    CUDA_CHECK(cudaGetLastError());
    return true;
}


static __global__ void k_zaya_wo_res_q8_0_f32(
        const char  * __restrict__ wo, const size_t wo_nb1,
        const float * __restrict__ x,
        const float * __restrict__ hb, const bool hb_vec,
        const float * __restrict__ hs, const bool hs_vec,
        const float * __restrict__ res,
        const float * __restrict__ rb, const bool rb_vec,
        const float * __restrict__ rs, const bool rs_vec,
        float       * __restrict__ dst,
        const int64_t              d_in,
        const int64_t              d_out) {
    constexpr int BLOCK_THREADS = 256;
    constexpr int N_WARPS       = BLOCK_THREADS / WARP_SIZE;
    constexpr int B_STEP        = WARP_SIZE >> 3;
    __shared__ int   s_xq[1024]; // up to d_in = 4096
    __shared__ float s_xd[128];

    const int     tid     = (int) threadIdx.x;
    const int     warp_id = tid / WARP_SIZE;
    const int     lane    = tid & (WARP_SIZE - 1);
    const int64_t tok     = (int64_t) blockIdx.y;
    const int64_t r0      = ((int64_t) blockIdx.x * N_WARPS + (int64_t) warp_id) * 2;

    const float4 * x4    = (const float4 *) (x + tok * d_in);
    const int      n_blk = (int) (d_in / QK8_0);

    // 1. Quantize attn_out into Q8_0 LDS blocks (256 threads = 64 blocks in 1 pass for d_in=2048!)
    const int grp = tid >> 2;
    const int sub = tid & 3;
    for (int b = grp; b < n_blk; b += (BLOCK_THREADS >> 2)) {
        const int idx0 = b * 8 + sub * 2;
        const float4 xv0 = x4[idx0 + 0];
        const float4 xv1 = x4[idx0 + 1];
        float amax = fmaxf(fmaxf(fabsf(xv0.x), fabsf(xv0.y)), fmaxf(fabsf(xv0.z), fabsf(xv0.w)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(xv1.x), fabsf(xv1.y)), fmaxf(fabsf(xv1.z), fabsf(xv1.w))));
        amax = fmaxf(amax, __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, amax, 2));

        const float d  = amax * (1.0f / 127.0f);
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        s_xq[idx0 + 0] = zaya_pack_i8x4(xv0.x, xv0.y, xv0.z, xv0.w, id);
        s_xq[idx0 + 1] = zaya_pack_i8x4(xv1.x, xv1.y, xv1.z, xv1.w, id);
        if (sub == 0) {
            s_xd[b] = d;
        }
    }
    __syncthreads();

    if (r0 >= d_out) {
        return;
    }

    // 2. Coalesced 2-row Q8_0 DP4A matvec (reuses s_xq/s_xd across 2 rows per warp) + affine residual blend
    const bool has1 = (r0 + 1 < d_out);
    const block_q8_0 * w0 = (const block_q8_0 *) (wo + (size_t) r0 * wo_nb1);
    const block_q8_0 * w1 = has1 ? (const block_q8_0 *) (wo + (size_t) (r0 + 1) * wo_nb1) : w0;
    const int b_lane = lane >> 3;
    const int j      = lane & 7;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = b_lane; b < n_blk; b += B_STEP) {
        const int   xq4 = s_xq[b * 8 + j];
        const float xd  = s_xd[b];
        const block_q8_0 & blk0 = w0[b];
        acc0 = fmaf(__half2float(blk0.d) * xd, (float) ggml_cuda_dp4a(zaya_get_int_b2(blk0.qs, j), xq4, 0), acc0);
        if (has1) {
            const block_q8_0 & blk1 = w1[b];
            acc1 = fmaf(__half2float(blk1.d) * xd, (float) ggml_cuda_dp4a(zaya_get_int_b2(blk1.qs, j), xq4, 0), acc1);
        }
    }
    acc0 = warp_reduce_sum<WARP_SIZE>(acc0);
    if (has1) {
        acc1 = warp_reduce_sum<WARP_SIZE>(acc1);
    }
    if (lane == 0) {
        auto write_row = [&](int64_t r, float acc) {
            const float hb_v = hb ? (hb_vec ? hb[r] : hb[0]) : 0.0f;
            const float hs_v = hs_vec ? hs[r] : hs[0];
            const float rb_v = rb_vec ? rb[r] : rb[0];
            const float rs_v = rs_vec ? rs[r] : rs[0];
            const int64_t idx = tok * d_out + r;
            dst[idx] = fmaf(acc + hb_v, hs_v, (res[idx] + rb_v) * rs_v);
        };
        write_row(r0, acc0);
        if (has1) {
            write_row(r0 + 1, acc1);
        }
    }
}

bool ggml_cuda_op_zaya_wo_res_q8_0(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * wo,
        const ggml_tensor         * attn_out,
        const ggml_tensor         * hb,
        const ggml_tensor         * hs,
        const ggml_tensor         * res,
        const ggml_tensor         * rb,
        const ggml_tensor         * rs,
        ggml_tensor               * dst) {
    if (!wo || !attn_out || !hs || !res || !rb || !rs || !dst) {
        return false;
    }
    const int64_t d_in  = wo->ne[0];
    const int64_t d_out = wo->ne[1];
    const int64_t n_tok = attn_out->ne[1];
    if (n_tok <= 0 || n_tok > 8 || d_in <= 0 || d_in > 4096 || (d_in % QK8_0) != 0 || d_out <= 0 ||
        wo->type != GGML_TYPE_Q8_0 || attn_out->type != GGML_TYPE_F32 ||
        res->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        wo->ne[2] != 1 || wo->ne[3] != 1 || attn_out->ne[0] != d_in || attn_out->ne[2] != 1 || attn_out->ne[3] != 1 ||
        res->ne[0] != d_out || res->ne[1] != n_tok || dst->ne[0] != d_out || dst->ne[1] != n_tok ||
        !ggml_is_contiguous(attn_out) || !ggml_is_contiguous(res) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (zaya_tensors_overlap(dst, attn_out) ||
        (dst->data != res->data && zaya_tensors_overlap(dst, res))) {
        return false;
    }
    constexpr int BLOCK_THREADS  = 256;
    constexpr int N_WARPS        = BLOCK_THREADS / WARP_SIZE;
    constexpr int ROWS_PER_BLOCK = N_WARPS * 2;
    const dim3 grid((unsigned) ((d_out + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK), (unsigned) n_tok);
    const bool hb_vec = (hb != nullptr && hb->ne[0] > 1);
    const bool hs_vec = (hs->ne[0] > 1);
    const bool rb_vec = (rb->ne[0] > 1);
    const bool rs_vec = (rs->ne[0] > 1);

    k_zaya_wo_res_q8_0_f32<<<grid, BLOCK_THREADS, 0, ctx.stream()>>>(
        (const char *) wo->data, wo->nb[1],
        (const float *) attn_out->data,
        hb ? (const float *) hb->data : nullptr, hb_vec,
        (const float *) hs->data, hs_vec,
        (const float *) res->data,
        (const float *) rb->data, rb_vec,
        (const float *) rs->data, rs_vec,
        (float *) dst->data, d_in, d_out);
    CUDA_CHECK(cudaGetLastError());
    return true;
}


// ------------------------------------------------------------------------------------------------
// Fused ZAYA Router Down-Projection: dst[r, t] = dot(W[r], X[t]) + bias[r] [+ prev_h[r, t] * eda[r]]
// ------------------------------------------------------------------------------------------------

template <int T_TILE>
static __global__ void k_zaya_router_down_f32(
        const float * __restrict__ w,
        const float * __restrict__ x,
        const float * __restrict__ bias,
        const float * __restrict__ prev_h,
        const float * __restrict__ eda_scale,
        float       * __restrict__ dst,
        const int64_t              d_in,
        const int64_t              d_out,
        const int64_t              n_tok,
        const bool                 eda_scalar) {
    constexpr int WARPS_PER_BLOCK = 4;
    const int     warp_id         = (int) threadIdx.x / WARP_SIZE;
    const int     lane            = (int) threadIdx.x & (WARP_SIZE - 1);
    const int64_t r               = (int64_t) blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (r >= d_out) {
        return;
    }

    const int64_t t0    = (int64_t) blockIdx.y * T_TILE;
    const int64_t d_in4 = d_in >> 2;
    const float4 * w4   = (const float4 *) (w + r * d_in);

    float acc[T_TILE];
    #pragma unroll
    for (int ti = 0; ti < T_TILE; ++ti) {
        acc[ti] = 0.0f;
    }

    const float4 * x4[T_TILE];
    #pragma unroll
    for (int ti = 0; ti < T_TILE; ++ti) {
        const int64_t t = t0 + ti;
        x4[ti] = (t < n_tok) ? (const float4 *) (x + t * d_in) : nullptr;
    }

    for (int64_t k = lane; k < d_in4; k += WARP_SIZE) {
        const float4 wv = w4[k];
        #pragma unroll
        for (int ti = 0; ti < T_TILE; ++ti) {
            if (x4[ti] != nullptr) {
                const float4 xv = x4[ti][k];
                acc[ti] = fmaf(wv.x, xv.x, acc[ti]);
                acc[ti] = fmaf(wv.y, xv.y, acc[ti]);
                acc[ti] = fmaf(wv.z, xv.z, acc[ti]);
                acc[ti] = fmaf(wv.w, xv.w, acc[ti]);
            }
        }
    }

    const float b_val = bias ? bias[r] : 0.0f;
    const float e_val = (prev_h && eda_scale) ? (eda_scalar ? eda_scale[0] : eda_scale[r]) : 0.0f;

    #pragma unroll
    for (int ti = 0; ti < T_TILE; ++ti) {
        const int64_t t = t0 + ti;
        if (t < n_tok) {
            float sum = warp_reduce_sum<WARP_SIZE>(acc[ti]);
            if (lane == 0) {
                float out = sum + b_val;
                if (prev_h != nullptr) {
                    out = fmaf(prev_h[t * d_out + r], e_val, out);
                }
                dst[t * d_out + r] = out;
            }
        }
    }
}

static __global__ void k_zaya_router_down_f32_bs1(
        const float * __restrict__ w,
        const float * __restrict__ x,
        const float * __restrict__ bias,
        const float * __restrict__ prev_h,
        const float * __restrict__ eda_scale,
        float       * __restrict__ dst,
        const int64_t              d_in,
        const int64_t              d_out,
        const bool                 eda_scalar) {
    constexpr int BLOCK_THREADS = 128;
    constexpr int N_WARPS       = BLOCK_THREADS / WARP_SIZE;
    __shared__ float s_red[N_WARPS];

    const int     tid     = (int) threadIdx.x;
    const int     warp_id = tid / WARP_SIZE;
    const int     lane    = tid & (WARP_SIZE - 1);
    const int64_t r       = (int64_t) blockIdx.x;
    if (r >= d_out) {
        return;
    }

    const float *  wr   = w + r * d_in;
    const float4 * w4   = (const float4 *) wr;
    const float4 * x4   = (const float4 *) x;
    const int64_t  d4   = d_in >> 2;
    float          acc  = 0.0f;

    for (int64_t k = tid; k < d4; k += BLOCK_THREADS) {
        const float4 wv = w4[k];
        const float4 xv = x4[k];
        acc = fmaf(wv.x, xv.x, acc);
        acc = fmaf(wv.y, xv.y, acc);
        acc = fmaf(wv.z, xv.z, acc);
        acc = fmaf(wv.w, xv.w, acc);
    }
    const int64_t tail = d4 << 2;
    for (int64_t k = tail + tid; k < d_in; k += BLOCK_THREADS) {
        acc = fmaf(wr[k], x[k], acc);
    }

    acc = warp_reduce_sum<WARP_SIZE>(acc);
    if (lane == 0) {
        s_red[warp_id] = acc;
    }
    __syncthreads();
    if (warp_id == 0) {
        float sum = (lane < N_WARPS) ? s_red[lane] : 0.0f;
        sum = warp_reduce_sum<WARP_SIZE>(sum);
        if (lane == 0) {
            float out = sum + (bias ? bias[r] : 0.0f);
            if (prev_h != nullptr && eda_scale != nullptr) {
                const float e_val = eda_scalar ? eda_scale[0] : eda_scale[r];
                out = fmaf(prev_h[r], e_val, out);
            }
            dst[r] = out;
        }
    }
}

// Tiled 32x32 FP32 GEMM + fused bias + EDA residual for prefill (n_tok >= 32, d_in % 16 == 0).
// Replaces slow hipBLASLt MT8x8x16 on skinny [2048, 256] x [2048, n_tok] F32 router gate_down (~10x faster).
static __global__ void k_zaya_router_down_tiled_f32(
        const float * __restrict__ w,
        const float * __restrict__ x,
        const float * __restrict__ bias,
        const float * __restrict__ prev_h,
        const float * __restrict__ eda_scale,
        float       * __restrict__ dst,
        const int64_t              d_in,
        const int64_t              d_out,
        const int64_t              n_tok,
        const bool                 eda_scalar) {
    __shared__ float s_W[32][17]; // 2.18 KiB, stride 17 -> zero bank conflicts
    __shared__ float s_X[32][17]; // 2.18 KiB, stride 17 -> zero bank conflicts

    const int     tid = (int) threadIdx.x; // 0..63 (8x8 threads, 4x4 outputs/thread)
    const int     tr  = tid >> 3;          // 0..7
    const int     tc  = tid & 7;           // 0..7
    const int64_t r0  = (int64_t) blockIdx.x * 32;
    const int64_t t0  = (int64_t) blockIdx.y * 32;

    float acc[4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni] = 0.0f;
        }
    }

    for (int64_t kb = 0; kb < d_in; kb += 16) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int     idx  = tid + i * 64; // 0..127
            const int     row  = idx >> 2;     // 0..31
            const int     col4 = idx & 3;      // 0..3 -> k_off = col4 * 4
            const int     koff = col4 << 2;
            const int64_t rg   = r0 + row;
            if (rg < d_out) {
                const float4 wv = ((const float4 *) (w + rg * d_in + kb))[col4];
                s_W[row][koff + 0] = wv.x;
                s_W[row][koff + 1] = wv.y;
                s_W[row][koff + 2] = wv.z;
                s_W[row][koff + 3] = wv.w;
            } else {
                s_W[row][koff + 0] = 0.0f;
                s_W[row][koff + 1] = 0.0f;
                s_W[row][koff + 2] = 0.0f;
                s_W[row][koff + 3] = 0.0f;
            }
            const int64_t tg = t0 + row;
            if (tg < n_tok) {
                const float4 xv = ((const float4 *) (x + tg * d_in + kb))[col4];
                s_X[row][koff + 0] = xv.x;
                s_X[row][koff + 1] = xv.y;
                s_X[row][koff + 2] = xv.z;
                s_X[row][koff + 3] = xv.w;
            } else {
                s_X[row][koff + 0] = 0.0f;
                s_X[row][koff + 1] = 0.0f;
                s_X[row][koff + 2] = 0.0f;
                s_X[row][koff + 3] = 0.0f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const float w0 = s_W[tr +  0][kk];
            const float w1 = s_W[tr +  8][kk];
            const float w2 = s_W[tr + 16][kk];
            const float w3 = s_W[tr + 24][kk];
            const float x0 = s_X[tc +  0][kk];
            const float x1 = s_X[tc +  8][kk];
            const float x2 = s_X[tc + 16][kk];
            const float x3 = s_X[tc + 24][kk];
            acc[0][0] = fmaf(w0, x0, acc[0][0]); acc[0][1] = fmaf(w0, x1, acc[0][1]);
            acc[0][2] = fmaf(w0, x2, acc[0][2]); acc[0][3] = fmaf(w0, x3, acc[0][3]);
            acc[1][0] = fmaf(w1, x0, acc[1][0]); acc[1][1] = fmaf(w1, x1, acc[1][1]);
            acc[1][2] = fmaf(w1, x2, acc[1][2]); acc[1][3] = fmaf(w1, x3, acc[1][3]);
            acc[2][0] = fmaf(w2, x0, acc[2][0]); acc[2][1] = fmaf(w2, x1, acc[2][1]);
            acc[2][2] = fmaf(w2, x2, acc[2][2]); acc[2][3] = fmaf(w2, x3, acc[2][3]);
            acc[3][0] = fmaf(w3, x0, acc[3][0]); acc[3][1] = fmaf(w3, x1, acc[3][1]);
            acc[3][2] = fmaf(w3, x2, acc[3][2]); acc[3][3] = fmaf(w3, x3, acc[3][3]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int64_t r = r0 + tr + mi * 8;
        if (r >= d_out) {
            continue;
        }
        const float b_val = bias ? bias[r] : 0.0f;
        const float e_val = (prev_h && eda_scale) ? (eda_scalar ? eda_scale[0] : eda_scale[r]) : 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int64_t t = t0 + tc + ni * 8;
            if (t < n_tok) {
                float out = acc[mi][ni] + b_val;
                if (prev_h != nullptr) {
                    out = fmaf(prev_h[t * d_out + r], e_val, out);
                }
                dst[t * d_out + r] = out;
            }
        }
    }
}

void ggml_cuda_op_zaya_router_down(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * w,
        const ggml_tensor         * x,
        const ggml_tensor         * bias,
        const ggml_tensor         * prev_h,
        const ggml_tensor         * eda_scale,
        ggml_tensor               * dst) {
    const int64_t d_in  = w->ne[0];
    const int64_t d_out = w->ne[1];
    const int64_t n_tok = x->ne[1];
    if (d_out <= 0 || n_tok <= 0) {
        return;
    }
    const bool eda_scalar = (eda_scale != nullptr && eda_scale->ne[0] == 1);

    if (n_tok >= 32 && (d_in & 15) == 0) {
        const dim3 grid((unsigned) ((d_out + 31) / 32), (unsigned) ((n_tok + 31) / 32));
        k_zaya_router_down_tiled_f32<<<grid, 64, 0, ctx.stream()>>>(
            (const float *) w->data, (const float *) x->data,
            bias ? (const float *) bias->data : nullptr,
            prev_h ? (const float *) prev_h->data : nullptr,
            eda_scale ? (const float *) eda_scale->data : nullptr,
            (float *) dst->data, d_in, d_out, n_tok, eda_scalar);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (n_tok == 1 && (d_in & 3) == 0) {
        k_zaya_router_down_f32_bs1<<<(unsigned) d_out, 128, 0, ctx.stream()>>>(
            (const float *) w->data, (const float *) x->data,
            bias ? (const float *) bias->data : nullptr,
            prev_h ? (const float *) prev_h->data : nullptr,
            eda_scale ? (const float *) eda_scale->data : nullptr,
            (float *) dst->data, d_in, d_out, eda_scalar);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    constexpr int WARPS_PER_BLOCK = 4;
    const int block_threads = WARPS_PER_BLOCK * WARP_SIZE;
    const unsigned grid_x = (unsigned) ((d_out + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);

    if (n_tok == 1) {
        k_zaya_router_down_f32<1><<<dim3(grid_x, 1), block_threads, 0, ctx.stream()>>>(
            (const float *) w->data, (const float *) x->data,
            bias ? (const float *) bias->data : nullptr,
            prev_h ? (const float *) prev_h->data : nullptr,
            eda_scale ? (const float *) eda_scale->data : nullptr,
            (float *) dst->data, d_in, d_out, n_tok, eda_scalar);
    } else if (n_tok <= 4) {
        constexpr int T_TILE = 4;
        const unsigned grid_y = (unsigned) ((n_tok + T_TILE - 1) / T_TILE);
        k_zaya_router_down_f32<T_TILE><<<dim3(grid_x, grid_y), block_threads, 0, ctx.stream()>>>(
            (const float *) w->data, (const float *) x->data,
            bias ? (const float *) bias->data : nullptr,
            prev_h ? (const float *) prev_h->data : nullptr,
            eda_scale ? (const float *) eda_scale->data : nullptr,
            (float *) dst->data, d_in, d_out, n_tok, eda_scalar);
    } else {
        constexpr int T_TILE = 8;
        const unsigned grid_y = (unsigned) ((n_tok + T_TILE - 1) / T_TILE);
        k_zaya_router_down_f32<T_TILE><<<dim3(grid_x, grid_y), block_threads, 0, ctx.stream()>>>(
            (const float *) w->data, (const float *) x->data,
            bias ? (const float *) bias->data : nullptr,
            prev_h ? (const float *) prev_h->data : nullptr,
            eda_scale ? (const float *) eda_scale->data : nullptr,
            (float *) dst->data, d_in, d_out, n_tok, eda_scalar);
    }
    CUDA_CHECK(cudaGetLastError());
}

// ------------------------------------------------------------------------------------------------
// Fused ZAYA Router MLP:
//   h0 = rms_norm(x, norm_w, eps)
//   h1 = gelu_erf(fc1 @ h0 + fc1_b)
//   h2 = gelu_erf(fc2 @ h1 + fc2_b)
//   dst = out_w @ h2
// Coalesced warp-per-row float4 loads with input vector hoisted into registers.
// ------------------------------------------------------------------------------------------------

static __device__ __forceinline__ float zaya_gelu_erf_f32(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

// Coalesced 8-lane subwarp matvec helper for D=256 (8 float4s = 128B cache line per subwarp).
// 64 subwarps in 512 threads -> only 4 rows per subwarp, fully unrolled with 3-step subwarp reduction
// and parallel bias+GELU across all D threads (zero serial erff, zero uncoalesced stride-1024B loads).
template <int D, int BLOCK_THREADS>
static __device__ __forceinline__ void zaya_router_linear_gelu_f32(
        const float * __restrict__ s_in,
        const float * __restrict__ w,
        const float * __restrict__ b,
        float       * __restrict__ s_out,
        const int                  tid) {
    constexpr int SUB_WARP = 8;
    constexpr int N_SUB    = BLOCK_THREADS / SUB_WARP;
    constexpr int D4       = D >> 2;
    constexpr int K_ITERS  = D4 / SUB_WARP; // 8 for D=256, 4 for D=128, 16 for D=512
    const int sub_id   = tid / SUB_WARP;
    const int sub_lane = tid & (SUB_WARP - 1);

    const float4 * h4 = (const float4 *) s_in;
    float4 h_reg[K_ITERS];
    #pragma unroll
    for (int ki = 0; ki < K_ITERS; ++ki) {
        h_reg[ki] = h4[ki * SUB_WARP + sub_lane];
    }

    for (int r = sub_id; r < D; r += N_SUB) {
        const float4 * wr = (const float4 *) (w + (int64_t) r * D);
        float acc = 0.0f;
        #pragma unroll
        for (int ki = 0; ki < K_ITERS; ++ki) {
            const float4 wv = wr[ki * SUB_WARP + sub_lane];
            const float4 hv = h_reg[ki];
            acc = fmaf(wv.x, hv.x, acc);
            acc = fmaf(wv.y, hv.y, acc);
            acc = fmaf(wv.z, hv.z, acc);
            acc = fmaf(wv.w, hv.w, acc);
        }
        acc = warp_reduce_sum<SUB_WARP>(acc);
        if (sub_lane == 0) {
            s_out[r] = zaya_gelu_erf_f32(acc + b[r]);
        }
    }
    __syncthreads();
}

template <int D, int BLOCK_THREADS>
static __global__ void k_zaya_router_mlp_f32(
        const float * __restrict__ x,
        const float * __restrict__ norm_w,
        const float                eps,
        const float * __restrict__ fc1,
        const float * __restrict__ fc1_b,
        const float * __restrict__ fc2,
        const float * __restrict__ fc2_b,
        const float * __restrict__ out_w,
        float       * __restrict__ dst,
        const int64_t              n_out) {
    constexpr int N_WARPS  = BLOCK_THREADS / WARP_SIZE;
    constexpr int SUB_WARP = 8;
    constexpr int N_SUB    = BLOCK_THREADS / SUB_WARP;
    constexpr int D4       = D >> 2;
    constexpr int K_ITERS  = D4 / SUB_WARP;
    __shared__ float s_h[D];
    __shared__ float s_tmp[D];
    __shared__ float s_red[N_WARPS];

    const int     tid     = (int) threadIdx.x;
    const int     warp_id = tid / WARP_SIZE;
    const int     lane    = tid & (WARP_SIZE - 1);
    const int64_t tok     = (int64_t) blockIdx.x;

    // 1. RMSNorm + norm_w
    const float xv = (tid < D) ? x[tok * D + tid] : 0.0f;
    float ss = warp_reduce_sum<WARP_SIZE>(xv * xv);
    if (lane == 0) {
        s_red[warp_id] = ss;
    }
    __syncthreads();
    if (warp_id == 0) {
        float t = (lane < N_WARPS) ? s_red[lane] : 0.0f;
        t = warp_reduce_sum<WARP_SIZE>(t);
        if (lane == 0) {
            s_red[0] = rsqrtf(t / (float) D + eps);
        }
    }
    __syncthreads();
    if (tid < D) {
        s_h[tid] = xv * s_red[0] * norm_w[tid];
    }
    __syncthreads();

    // 2. fc1 + bias + gelu_erf
    zaya_router_linear_gelu_f32<D, BLOCK_THREADS>(s_h, fc1, fc1_b, s_tmp, tid);

    // 3. fc2 + bias + gelu_erf
    zaya_router_linear_gelu_f32<D, BLOCK_THREADS>(s_tmp, fc2, fc2_b, s_h, tid);

    // 4. out_w projection (8-lane coalesced subwarps)
    {
        const int sub_id   = tid / SUB_WARP;
        const int sub_lane = tid & (SUB_WARP - 1);
        const float4 * h4 = (const float4 *) s_h;
        for (int r = sub_id; r < (int) n_out; r += N_SUB) {
            const float4 * wo = (const float4 *) (out_w + (int64_t) r * D);
            float acc = 0.0f;
            #pragma unroll
            for (int ki = 0; ki < K_ITERS; ++ki) {
                const float4 wv = wo[ki * SUB_WARP + sub_lane];
                const float4 hv = h4[ki * SUB_WARP + sub_lane];
                acc = fmaf(wv.x, hv.x, acc);
                acc = fmaf(wv.y, hv.y, acc);
                acc = fmaf(wv.z, hv.z, acc);
                acc = fmaf(wv.w, hv.w, acc);
            }
            acc = warp_reduce_sum<SUB_WARP>(acc);
            if (sub_lane == 0) {
                dst[tok * n_out + r] = acc;
            }
        }
    }
}

void ggml_cuda_op_zaya_router_mlp(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * x,
        const ggml_tensor         * norm_w,
        float                       eps,
        const ggml_tensor         * fc1,
        const ggml_tensor         * fc1_b,
        const ggml_tensor         * fc2,
        const ggml_tensor         * fc2_b,
        const ggml_tensor         * out_w,
        ggml_tensor               * dst) {
    const int64_t d     = x->ne[0];
    const int64_t n_tok = x->ne[1];
    const int64_t n_out = out_w->ne[1];
    if (n_tok <= 0 || n_out <= 0) {
        return;
    }
    if (d == 256) {
        k_zaya_router_mlp_f32<256, 512><<<(unsigned) n_tok, 512, 0, ctx.stream()>>>(
            (const float *) x->data, (const float *) norm_w->data, eps,
            (const float *) fc1->data, (const float *) fc1_b->data,
            (const float *) fc2->data, (const float *) fc2_b->data,
            (const float *) out_w->data, (float *) dst->data, n_out);
    } else if (d == 128) {
        k_zaya_router_mlp_f32<128, 256><<<(unsigned) n_tok, 256, 0, ctx.stream()>>>(
            (const float *) x->data, (const float *) norm_w->data, eps,
            (const float *) fc1->data, (const float *) fc1_b->data,
            (const float *) fc2->data, (const float *) fc2_b->data,
            (const float *) out_w->data, (float *) dst->data, n_out);
    } else if (d == 512) {
        k_zaya_router_mlp_f32<512, 512><<<(unsigned) n_tok, 512, 0, ctx.stream()>>>(
            (const float *) x->data, (const float *) norm_w->data, eps,
            (const float *) fc1->data, (const float *) fc1_b->data,
            (const float *) fc2->data, (const float *) fc2_b->data,
            (const float *) out_w->data, (float *) dst->data, n_out);
    }
    CUDA_CHECK(cudaGetLastError());
}

// ------------------------------------------------------------------------------------------------
// Fused ZAYA Router MLP + Softmax + BalBias + TopK(k=1) + Trailing Skip-Expert Mask
// Eliminates 10 trailing router kernels per layer (400 launches/step).
// 8-lane coalesced subwarps (128B cache line) + parallel GELU across all D threads.
// ------------------------------------------------------------------------------------------------

template <int D, int BLOCK_THREADS>
static __global__ void k_zaya_router_mlp_topk1_f32(
        const float * __restrict__ x,
        const float * __restrict__ norm_w,
        const float                eps,
        const float * __restrict__ fc1,
        const float * __restrict__ fc1_b,
        const float * __restrict__ fc2,
        const float * __restrict__ fc2_b,
        const float * __restrict__ out_w,
        const float * __restrict__ bal_bias,
        float       * __restrict__ out_weights,
        int32_t     * __restrict__ out_safe_idx,
        const int64_t              n_out,
        const int32_t              skip_idx_val) {
    constexpr int N_WARPS  = BLOCK_THREADS / WARP_SIZE;
    constexpr int SUB_WARP = 8;
    constexpr int N_SUB    = BLOCK_THREADS / SUB_WARP;
    constexpr int D4       = D >> 2;
    constexpr int K_ITERS  = D4 / SUB_WARP;
    __shared__ float s_h[D];
    __shared__ float s_tmp[D];
    __shared__ float s_red[N_WARPS];

    const int     tid     = (int) threadIdx.x;
    const int     warp_id = tid / WARP_SIZE;
    const int     lane    = tid & (WARP_SIZE - 1);
    const int64_t tok     = (int64_t) blockIdx.x;

    // 1. RMSNorm + norm_w
    const float xv = (tid < D) ? x[tok * D + tid] : 0.0f;
    float ss = warp_reduce_sum<WARP_SIZE>(xv * xv);
    if (lane == 0) {
        s_red[warp_id] = ss;
    }
    __syncthreads();
    if (warp_id == 0) {
        float t = (lane < N_WARPS) ? s_red[lane] : 0.0f;
        t = warp_reduce_sum<WARP_SIZE>(t);
        if (lane == 0) {
            s_red[0] = rsqrtf(t / (float) D + eps);
        }
    }
    __syncthreads();
    if (tid < D) {
        s_h[tid] = xv * s_red[0] * norm_w[tid];
    }
    __syncthreads();

    // 2. fc1 + bias + gelu_erf
    zaya_router_linear_gelu_f32<D, BLOCK_THREADS>(s_h, fc1, fc1_b, s_tmp, tid);

    // 3. fc2 + bias + gelu_erf
    zaya_router_linear_gelu_f32<D, BLOCK_THREADS>(s_tmp, fc2, fc2_b, s_h, tid);

    // 4. out_w projection across 8-lane subwarps -> s_tmp[0..n_out-1]
    {
        const int sub_id   = tid / SUB_WARP;
        const int sub_lane = tid & (SUB_WARP - 1);
        const float4 * h4 = (const float4 *) s_h;
        for (int r = sub_id; r < (int) n_out; r += N_SUB) {
            const float4 * wo = (const float4 *) (out_w + (int64_t) r * D);
            float acc = 0.0f;
            #pragma unroll
            for (int ki = 0; ki < K_ITERS; ++ki) {
                const float4 wv = wo[ki * SUB_WARP + sub_lane];
                const float4 hv = h4[ki * SUB_WARP + sub_lane];
                acc = fmaf(wv.x, hv.x, acc);
                acc = fmaf(wv.y, hv.y, acc);
                acc = fmaf(wv.z, hv.z, acc);
                acc = fmaf(wv.w, hv.w, acc);
            }
            acc = warp_reduce_sum<SUB_WARP>(acc);
            if (sub_lane == 0) {
                s_tmp[r] = acc;
            }
        }
        __syncthreads();
    }

    // 5. Warp-0 Softmax + BalBias + TopK(k=1) + Trailing Skip-Expert Mask
    if (warp_id == 0) {
        const float logit = (lane < n_out) ? s_tmp[lane] : -INFINITY;
        float max_l = logit;
        #pragma unroll
        for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
            max_l = fmaxf(max_l, __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, max_l, mask));
        }
        const float ex   = (lane < n_out) ? __expf(logit - max_l) : 0.0f;
        const float sum  = warp_reduce_sum<WARP_SIZE>(ex);
        const float prob = (lane < n_out) ? (ex / sum) : 0.0f;

        float best_v = (lane < n_out) ? (prob + bal_bias[lane]) : -INFINITY;
        int   best_i = lane;
        #pragma unroll
        for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
            const float ov = __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, best_v, mask);
            const int   oi = __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, best_i, mask);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        const float win_prob = __shfl_sync(GGML_CUDA_FULL_THREAD_MASK, prob, best_i);
        if (lane == 0) {
            const int32_t n_exp   = (int32_t) n_out - 1;
            const bool    is_skip = (best_i >= n_exp);
            out_weights[tok]      = is_skip ? 0.0f : win_prob;
            out_safe_idx[tok]     = is_skip ? skip_idx_val : (int32_t) best_i;
        }
    }
}

void ggml_cuda_op_zaya_router_mlp_topk1(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * x,
        const ggml_tensor         * norm_w,
        float                       eps,
        const ggml_tensor         * fc1,
        const ggml_tensor         * fc1_b,
        const ggml_tensor         * fc2,
        const ggml_tensor         * fc2_b,
        const ggml_tensor         * out_w,
        const ggml_tensor         * bal_bias,
        ggml_tensor               * out_weights,
        ggml_tensor               * out_safe_idx,
        bool                        skip_sentinel_neg1) {
    const int64_t d     = x->ne[0];
    const int64_t n_tok = x->ne[1];
    const int64_t n_out = out_w->ne[1];
    if (n_tok <= 0 || n_out <= 1 || n_out > WARP_SIZE) {
        return;
    }
    const int32_t skip_idx_val = skip_sentinel_neg1 ? -1 : ((int32_t) n_out - 2);
    if (d == 256) {
        k_zaya_router_mlp_topk1_f32<256, 512><<<(unsigned) n_tok, 512, 0, ctx.stream()>>>(
            (const float *) x->data, (const float *) norm_w->data, eps,
            (const float *) fc1->data, (const float *) fc1_b->data,
            (const float *) fc2->data, (const float *) fc2_b->data,
            (const float *) out_w->data, (const float *) bal_bias->data,
            (float *) out_weights->data, (int32_t *) out_safe_idx->data, n_out, skip_idx_val);
    } else if (d == 128) {
        k_zaya_router_mlp_topk1_f32<128, 256><<<(unsigned) n_tok, 256, 0, ctx.stream()>>>(
            (const float *) x->data, (const float *) norm_w->data, eps,
            (const float *) fc1->data, (const float *) fc1_b->data,
            (const float *) fc2->data, (const float *) fc2_b->data,
            (const float *) out_w->data, (const float *) bal_bias->data,
            (float *) out_weights->data, (int32_t *) out_safe_idx->data, n_out, skip_idx_val);
    } else if (d == 512) {
        k_zaya_router_mlp_topk1_f32<512, 512><<<(unsigned) n_tok, 512, 0, ctx.stream()>>>(
            (const float *) x->data, (const float *) norm_w->data, eps,
            (const float *) fc1->data, (const float *) fc1_b->data,
            (const float *) fc2->data, (const float *) fc2_b->data,
            (const float *) out_w->data, (const float *) bal_bias->data,
            (float *) out_weights->data, (int32_t *) out_safe_idx->data, n_out, skip_idx_val);
    }
    CUDA_CHECK(cudaGetLastError());
}

// ------------------------------------------------------------------------------------------------
// Fused ZAYA CCA Grouped Temporal Conv1d (g_k = 2, F16 weights, F32 activations + bias)
// Eliminates permute/cont/F32<->F16 casts and 2x batched tiny GEMM calls per layer.
// ------------------------------------------------------------------------------------------------

template <int HD>
static __global__ void k_zaya_cca_conv_grp_f16_k2(
        const float * __restrict__ h_dw,
        const half  * __restrict__ w_grp,
        const float * __restrict__ bias,
        float       * __restrict__ dst,
        const int64_t              n_grp,
        const int64_t              l_mid,
        const int64_t              slice_tok,
        const size_t               w_nb1,
        const size_t               w_nb2,
        const size_t               w_nb3) {
    __shared__ float s_h0[HD];
    __shared__ float s_h1[HD];

    const int     o     = (int) threadIdx.x;
    const int64_t g     = (int64_t) blockIdx.x;
    const int64_t ts    = (int64_t) blockIdx.y;
    const int64_t seq   = ts / slice_tok;
    const int64_t t     = ts - seq * slice_tok;
    const int64_t ch    = n_grp * HD;
    const int64_t g_off = g * HD;

    const float * h_base = h_dw + (seq * l_mid + t) * ch + g_off;
    s_h0[o] = h_base[o];
    s_h1[o] = h_base[ch + o];
    __syncthreads();

    const char *   w_base = (const char *) w_grp + (size_t) g * w_nb2 + (size_t) o * w_nb1;
    const half2 *  w0     = (const half2 *) w_base;
    const half2 *  w1     = (const half2 *) (w_base + w_nb3);
    const float2 * x0     = (const float2 *) s_h0;
    const float2 * x1     = (const float2 *) s_h1;

    float acc = 0.0f;
    #pragma unroll 8
    for (int k = 0; k < (HD >> 1); ++k) {
        const float2 fw0 = __half22float2(w0[k]);
        const float2 fw1 = __half22float2(w1[k]);
        const float2 xv0 = x0[k];
        const float2 xv1 = x1[k];
        acc = fmaf(fw0.x, xv0.x, acc);
        acc = fmaf(fw0.y, xv0.y, acc);
        acc = fmaf(fw1.x, xv1.x, acc);
        acc = fmaf(fw1.y, xv1.y, acc);
    }

    if (bias != nullptr) {
        acc += bias[g_off + o];
    }
    dst[ts * ch + g_off + o] = acc;
}

void ggml_cuda_op_zaya_cca_conv_grp(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * h_dw,
        const ggml_tensor         * w_grp,
        const ggml_tensor         * bias,
        int64_t                     head_dim,
        int64_t                     n_grp,
        int64_t                     slice_tok,
        ggml_tensor               * dst) {
    const int64_t l_mid   = h_dw->ne[1];
    const int64_t n_seqs  = h_dw->ne[2];
    const int64_t n_total = slice_tok * n_seqs;
    if (n_grp <= 0 || n_total <= 0) {
        return;
    }
    const dim3 grid((unsigned) n_grp, (unsigned) n_total);
    if (head_dim == 128) {
        k_zaya_cca_conv_grp_f16_k2<128><<<grid, 128, 0, ctx.stream()>>>(
            (const float *) h_dw->data, (const half *) w_grp->data,
            bias ? (const float *) bias->data : nullptr, (float *) dst->data,
            n_grp, l_mid, slice_tok, w_grp->nb[1], w_grp->nb[2], w_grp->nb[3]);
    } else if (head_dim == 64) {
        k_zaya_cca_conv_grp_f16_k2<64><<<grid, 64, 0, ctx.stream()>>>(
            (const float *) h_dw->data, (const half *) w_grp->data,
            bias ? (const float *) bias->data : nullptr, (float *) dst->data,
            n_grp, l_mid, slice_tok, w_grp->nb[1], w_grp->nb[2], w_grp->nb[3]);
    }
    CUDA_CHECK(cudaGetLastError());
}

// ------------------------------------------------------------------------------------------------
// Fused ZAYA CCA Depthwise (d_k = 2, F16) + Grouped (g_k = 2, F16) Temporal Conv1d
// Eliminates F16->F32 cast, transpose, 2x mul, 2x add, and intermediate h_dw buffer per call.
// ------------------------------------------------------------------------------------------------

template <int HD>
static __global__ void k_zaya_cca_conv_dw_grp_f16_k2(
        const float * __restrict__ pad_in,
        const half2 * __restrict__ w_dw,
        const float * __restrict__ dw_bias,
        const half  * __restrict__ w_grp,
        const float * __restrict__ grp_bias,
        float       * __restrict__ dst,
        const int64_t              n_grp,
        const int64_t              pad_len,
        const int64_t              slice_tok,
        const size_t               w_nb1,
        const size_t               w_nb2,
        const size_t               w_nb3) {
    __shared__ float s_h0[HD];
    __shared__ float s_h1[HD];

    const int     o      = (int) threadIdx.x;
    const int64_t g      = (int64_t) blockIdx.x;
    const int64_t ts     = (int64_t) blockIdx.y;
    const int64_t seq    = ts / slice_tok;
    const int64_t t      = ts - seq * slice_tok;
    const int64_t ch     = n_grp * HD;
    const int64_t g_off  = g * HD;
    const int64_t ch_idx = g_off + o;

    const float2  dw     = __half22float2(w_dw[ch_idx]);
    const float   dwb    = dw_bias ? dw_bias[ch_idx] : 0.0f;
    const float * p_base = pad_in + (seq * pad_len + t) * ch + ch_idx;
    const float   p0     = p_base[0];
    const float   p1     = p_base[ch];
    const float   p2     = p_base[2 * ch];
    s_h0[o] = fmaf(dw.y, p1, fmaf(dw.x, p0, dwb));
    s_h1[o] = fmaf(dw.y, p2, fmaf(dw.x, p1, dwb));
    __syncthreads();

    const char *   w_base = (const char *) w_grp + (size_t) g * w_nb2 + (size_t) o * w_nb1;
    const half2 *  w0     = (const half2 *) w_base;
    const half2 *  w1     = (const half2 *) (w_base + w_nb3);
    const float2 * x0     = (const float2 *) s_h0;
    const float2 * x1     = (const float2 *) s_h1;

    float acc = 0.0f;
    #pragma unroll 8
    for (int k = 0; k < (HD >> 1); ++k) {
        const float2 fw0 = __half22float2(w0[k]);
        const float2 fw1 = __half22float2(w1[k]);
        const float2 xv0 = x0[k];
        const float2 xv1 = x1[k];
        acc = fmaf(fw0.x, xv0.x, acc);
        acc = fmaf(fw0.y, xv0.y, acc);
        acc = fmaf(fw1.x, xv1.x, acc);
        acc = fmaf(fw1.y, xv1.y, acc);
    }

    if (grp_bias != nullptr) {
        acc += grp_bias[ch_idx];
    }
    dst[ts * ch + ch_idx] = acc;
}

// Tensor-Core MMA tiled kernel for ZAYA CCA depthwise (d_k=2, F16) + grouped (g_k=2, F16) conv1d.
// Tiles T_TILE=32 tokens per CTA across HD=128 channels -> 32x reduction in w_grp global bandwidth
// and ~20x faster prefill than per-token scalar FMA. Fits in 43.5 KB SMEM (<= 48 KB default).
static __global__ __launch_bounds__(256, 2) void k_zaya_cca_conv_dw_grp_f16_k2_mma_128(
        const float * __restrict__ pad_in,
        const half2 * __restrict__ w_dw,
        const float * __restrict__ dw_bias,
        const half  * __restrict__ w_grp,
        const float * __restrict__ grp_bias,
        float       * __restrict__ dst,
        const int64_t              n_grp,
        const int64_t              pad_len,
        const int64_t              slice_tok,
        const int64_t              n_total,
        const size_t               w_nb1,
        const size_t               w_nb2,
        const size_t               w_nb3) {
#if !defined(TURING_MMA_AVAILABLE)
    (void) pad_in; (void) w_dw; (void) dw_bias; (void) w_grp; (void) grp_bias; (void) dst;
    (void) n_grp; (void) pad_len; (void) slice_tok; (void) n_total;
    (void) w_nb1; (void) w_nb2; (void) w_nb3;
#else
    constexpr int HD       = 128;
    constexpr int T_TILE   = 32;
    constexpr int S_STRIDE = HD + 8; // 136 halfs -> conflict-free ldmatrix

    __shared__ __align__(16) half s_w[HD * S_STRIDE];      // 34,816 B
    __shared__ __align__(16) half s_x[T_TILE * S_STRIDE];  //  8,704 B

    const int     lane    = (int) threadIdx.x;
    const int     warp_id = (int) threadIdx.y; // 0..7
    const int     tid     = warp_id * 32 + lane;
    const int     warp_m  = warp_id & 3;       // 4 M-warps x 32 rows = 128 rows
    const int     warp_n  = warp_id >> 2;      // 2 N-warps x 16 toks = 32 toks
    const int64_t g       = (int64_t) blockIdx.x;
    const int64_t ts0     = (int64_t) blockIdx.y * T_TILE;
    const int64_t ch      = n_grp * HD;
    const int64_t g_off   = g * HD;

    const int     k_ch    = tid & 127;         // 0..127 (coalesced across 128 threads)
    const int     ti_init = tid >> 7;          // 0 or 1
    const int64_t ch_idx  = g_off + k_ch;
    const float2  dw      = __half22float2(w_dw[ch_idx]);
    const float   dwb     = dw_bias ? dw_bias[ch_idx] : 0.0f;

    const char * w_grp_g  = (const char *) w_grp + (size_t) g * w_nb2;
    const bool   w_u4_ok  = ((((uintptr_t) w_grp_g) & 15u) == 0u) && ((w_nb1 & 15u) == 0u) && ((w_nb3 & 15u) == 0u);
    const int    w_row0   = tid >> 4;          // 0..15
    const int    w_c8     = (tid & 15) * 8;    // 0, 8, ..., 120

    using namespace ggml_cuda_mma;
    tile<16, 8, float> D[2][2];

    #pragma unroll
    for (int tap = 0; tap < 2; ++tap) {
        // 1. Load W_tap[128, 128] into s_w (16B coalesced uint4 loads when 16B-aligned).
        const char * w_tap = w_grp_g + (size_t) tap * w_nb3;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int    o     = w_row0 + p * 16;
            const char * src_o = w_tap + (size_t) o * w_nb1;
            half       * dst_o = s_w + o * S_STRIDE + w_c8;
            if (w_u4_ok) {
                *(uint4 *) dst_o = *(const uint4 *) (src_o + w_c8 * 2);
            } else {
                const half2 * sh2 = (const half2 *) (src_o + w_c8 * 2);
                half2       * dh2 = (half2 *) dst_o;
                dh2[0] = sh2[0]; dh2[1] = sh2[1]; dh2[2] = sh2[2]; dh2[3] = sh2[3];
            }
        }

        // 2. Compute h_tap[32, 128] = dw.x * pad[t+tap] + dw.y * pad[t+tap+1] + dwb -> FP16 in s_x.
        #pragma unroll
        for (int ti = ti_init; ti < T_TILE; ti += 2) {
            const int64_t ts = ts0 + ti;
            if (ts < n_total) {
                const int64_t seq    = ts / slice_tok;
                const int64_t t      = ts - seq * slice_tok;
                const float * p_base = pad_in + (seq * pad_len + t) * ch + ch_idx;
                const float   pa     = p_base[(int64_t) tap * ch];
                const float   pb     = p_base[(int64_t) (tap + 1) * ch];
                s_x[ti * S_STRIDE + k_ch] = __float2half_rn(fmaf(dw.y, pb, fmaf(dw.x, pa, dwb)));
            } else {
                s_x[ti * S_STRIDE + k_ch] = __float2half(0.0f);
            }
        }

        __syncthreads();

        // 3. Tensor-Core m16n8k16 GEMM: 8 k-halves x (2 M-tiles x 2 N-tiles) per warp.
        #pragma unroll
        for (int k_half = 0; k_half < 8; ++k_half) {
            tile<16, 8, half2> A0, A1;
            load_ldmatrix(A0, (const half2 *) &s_w[(warp_m * 32 +  0) * S_STRIDE + k_half * 16], S_STRIDE / 2);
            load_ldmatrix(A1, (const half2 *) &s_w[(warp_m * 32 + 16) * S_STRIDE + k_half * 16], S_STRIDE / 2);
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                tile<8, 8, half2> B;
                load_ldmatrix(B, (const half2 *) &s_x[(warp_n * 16 + nt * 8) * S_STRIDE + k_half * 16], S_STRIDE / 2);
                mma(D[0][nt], A0, B);
                mma(D[1][nt], A1, B);
            }
        }

        if (tap == 0) {
            __syncthreads();
        }
    }

    // 4. Write-back with optional grp_bias in FP32.
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            #pragma unroll
            for (int l = 0; l < D[mt][nt].ne; ++l) {
                const int     o  = warp_m * 32 + mt * 16 + D[mt][nt].get_i(l);
                const int64_t ts = ts0 + warp_n * 16 + nt * 8 + D[mt][nt].get_j(l);
                if (ts < n_total) {
                    float val = D[mt][nt].x[l];
                    if (grp_bias != nullptr) {
                        val += grp_bias[g_off + o];
                    }
                    dst[ts * ch + g_off + o] = val;
                }
            }
        }
    }
#endif
}

void ggml_cuda_op_zaya_cca_conv_dw_grp(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * pad_in,
        const ggml_tensor         * w_dw,
        const ggml_tensor         * dw_bias,
        const ggml_tensor         * w_grp,
        const ggml_tensor         * grp_bias,
        int64_t                     head_dim,
        int64_t                     n_grp,
        int64_t                     slice_tok,
        ggml_tensor               * dst) {
    const int64_t pad_len = pad_in->ne[1];
    const int64_t n_seqs  = pad_in->ne[2];
    const int64_t n_total = slice_tok * n_seqs;
    if (n_grp <= 0 || n_total <= 0) {
        return;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (head_dim == 128 && n_total >= 8 && turing_mma_available(cc)) {
        const dim3 grid((unsigned) n_grp, (unsigned) ((n_total + 31) / 32));
        const dim3 block(32, 8);
        k_zaya_cca_conv_dw_grp_f16_k2_mma_128<<<grid, block, 0, ctx.stream()>>>(
            (const float *) pad_in->data, (const half2 *) w_dw->data,
            dw_bias ? (const float *) dw_bias->data : nullptr,
            (const half *) w_grp->data,
            grp_bias ? (const float *) grp_bias->data : nullptr,
            (float *) dst->data, n_grp, pad_len, slice_tok, n_total,
            w_grp->nb[1], w_grp->nb[2], w_grp->nb[3]);
    } else if (head_dim == 128) {
        const dim3 grid((unsigned) n_grp, (unsigned) n_total);
        k_zaya_cca_conv_dw_grp_f16_k2<128><<<grid, 128, 0, ctx.stream()>>>(
            (const float *) pad_in->data, (const half2 *) w_dw->data,
            dw_bias ? (const float *) dw_bias->data : nullptr,
            (const half *) w_grp->data,
            grp_bias ? (const float *) grp_bias->data : nullptr,
            (float *) dst->data, n_grp, pad_len, slice_tok,
            w_grp->nb[1], w_grp->nb[2], w_grp->nb[3]);
    } else if (head_dim == 64) {
        const dim3 grid((unsigned) n_grp, (unsigned) n_total);
        k_zaya_cca_conv_dw_grp_f16_k2<64><<<grid, 64, 0, ctx.stream()>>>(
            (const float *) pad_in->data, (const half2 *) w_dw->data,
            dw_bias ? (const float *) dw_bias->data : nullptr,
            (const half *) w_grp->data,
            grp_bias ? (const float *) grp_bias->data : nullptr,
            (float *) dst->data, n_grp, pad_len, slice_tok,
            w_grp->nb[1], w_grp->nb[2], w_grp->nb[3]);
    }
    CUDA_CHECK(cudaGetLastError());
}

// ------------------------------------------------------------------------------------------------
// Fused ZAYA CCA QK Residual Averaging + Conv Add + L2 QK RMSNorm + per-KV-head qk_temp
// Eliminates 10 kernels per layer (400 launches/step): add, scale, permute, cont, mean,
// q_conv/k_conv cont, 2x add, 2x rms_norm, mul(qk_temp).
// ------------------------------------------------------------------------------------------------

template <int HD>
static __global__ void k_zaya_cca_qk_norm_f32(
        const float * __restrict__ q_proj,
        const float * __restrict__ k_proj,
        const float * __restrict__ h_grp,
        const float * __restrict__ qk_temp,
        float       * __restrict__ out_q,
        float       * __restrict__ out_k,
        const int64_t              n_head_q,
        const int64_t              n_head_kv,
        const int64_t              n_kv_grp,
        const float                eps) {
    constexpr int N_WARPS = HD / WARP_SIZE;
    __shared__ float s_red[N_WARPS];

    const int     d       = (int) threadIdx.x;
    const int     warp_id = d / WARP_SIZE;
    const int     lane    = d & (WARP_SIZE - 1);
    const int64_t kv      = (int64_t) blockIdx.x;
    const int64_t tok     = (int64_t) blockIdx.y;

    const int64_t n_embd_q = n_head_q  * HD;
    const int64_t n_embd_k = n_head_kv * HD;
    const int64_t conv_ch  = n_embd_q + n_embd_k;

    const float   kp      = k_proj[(tok * n_head_kv + kv) * HD + d];
    const float * q_tok   = q_proj + tok * n_embd_q;
    const float * h_tok   = h_grp  + tok * conv_ch;
    float       * oq_tok  = out_q  + tok * n_embd_q;

    auto block_rms_inv = [&](float val) -> float {
        float ss = warp_reduce_sum<WARP_SIZE>(val * val);
        if (lane == 0) {
            s_red[warp_id] = ss;
        }
        __syncthreads();
        if (warp_id == 0) {
            float t = (lane < N_WARPS) ? s_red[lane] : 0.0f;
            t = warp_reduce_sum<WARP_SIZE>(t);
            if (lane == 0) {
                s_red[0] = rsqrtf(t / (float) HD + eps);
            }
        }
        __syncthreads();
        const float inv = s_red[0];
        __syncthreads();
        return inv;
    };

    float k_res_sum = 0.0f;
    for (int64_t g = 0; g < n_kv_grp; ++g) {
        const int64_t h      = kv * n_kv_grp + g;
        const float   q_res  = 0.5f * (q_tok[h * HD + d] + kp);
        k_res_sum += q_res;
        const float   q_val  = q_res + h_tok[h * HD + d];
        const float   q_inv  = block_rms_inv(q_val);
        oq_tok[h * HD + d]   = q_val * q_inv;
    }

    const float k_res = k_res_sum * (1.0f / (float) n_kv_grp);
    const float k_val = k_res + h_tok[n_embd_q + kv * HD + d];
    const float k_inv = block_rms_inv(k_val);
    out_k[(tok * n_head_kv + kv) * HD + d] = k_val * k_inv * qk_temp[kv];
}

void ggml_cuda_op_zaya_cca_qk_norm(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * q_proj,
        const ggml_tensor         * k_proj,
        const ggml_tensor         * h_grp,
        const ggml_tensor         * qk_temp,
        float                       eps,
        ggml_tensor               * out_q,
        ggml_tensor               * out_k) {
    const int64_t hd        = out_q->ne[0];
    const int64_t n_head_q  = out_q->ne[1];
    const int64_t n_head_kv = out_k->ne[1];
    const int64_t n_tok     = out_q->ne[2];
    if (n_head_kv <= 0 || n_tok <= 0 || n_head_q % n_head_kv != 0) {
        return;
    }
    const int64_t n_kv_grp = n_head_q / n_head_kv;
    const dim3 grid((unsigned) n_head_kv, (unsigned) n_tok);
    if (hd == 128) {
        k_zaya_cca_qk_norm_f32<128><<<grid, 128, 0, ctx.stream()>>>(
            (const float *) q_proj->data, (const float *) k_proj->data,
            (const float *) h_grp->data, (const float *) qk_temp->data,
            (float *) out_q->data, (float *) out_k->data,
            n_head_q, n_head_kv, n_kv_grp, eps);
    } else if (hd == 64) {
        k_zaya_cca_qk_norm_f32<64><<<grid, 64, 0, ctx.stream()>>>(
            (const float *) q_proj->data, (const float *) k_proj->data,
            (const float *) h_grp->data, (const float *) qk_temp->data,
            (float *) out_q->data, (float *) out_k->data,
            n_head_q, n_head_kv, n_kv_grp, eps);
    }
    CUDA_CHECK(cudaGetLastError());
}

// ------------------------------------------------------------------------------------------------
// Fused bs=1 ZAYA CCA QK Mega-Kernel (51 graph nodes -> 1 kernel):
//   conv_state read + in-place update + DW/Grp F16 Conv1d (coalesced 8-lane subwarps)
//   + QK residual averaging + L2 QK RMSNorm + per-KV-head qk_temp + Partial NeoX Q RoPE.
// ------------------------------------------------------------------------------------------------

template <int HD, int BLOCK_THREADS>
static __global__ void k_zaya_cca_qk_bs1_f32(
        const char    * __restrict__ conv_states,
        const size_t                 cs_nb1,
        const int32_t * __restrict__ s_copy_main,
        const float   * __restrict__ q_proj,
        const float   * __restrict__ k_proj,
        const half2   * __restrict__ w_dw,
        const float   * __restrict__ dw_bias,
        const half    * __restrict__ w_grp,
        const size_t                 w_nb1,
        const size_t                 w_nb2,
        const size_t                 w_nb3,
        const float   * __restrict__ grp_bias,
        const float   * __restrict__ qk_temp,
        const int32_t * __restrict__ inp_pos,
        float         * __restrict__ dst_conv,
        float         * __restrict__ out_q,
        float         * __restrict__ out_k,
        const int64_t                n_head_q,
        const int64_t                n_head_kv,
        const int64_t                n_kv_grp,
        const float                  eps,
        const int                    n_rot,
        const float                  theta_scale,
        const float                  freq_scale) {
    constexpr int SUB_WARP = 8;
    constexpr int N_SUB    = BLOCK_THREADS / SUB_WARP;
    constexpr int HD2      = HD >> 1;
    constexpr int HD_WARPS = HD / WARP_SIZE;
    __shared__ float s_h0[HD];
    __shared__ float s_h1[HD];
    __shared__ float s_val[HD];
    __shared__ float s_red[HD_WARPS];

    const int     tid   = (int) threadIdx.x;
    const int64_t g     = (int64_t) blockIdx.x; // 0..n_head_q-1 (Q), n_head_q..n_head_q+n_head_kv-1 (K)
    const int64_t n_grp = n_head_q + n_head_kv;
    const int64_t ch    = n_grp * HD;
    const int64_t g_off = g * HD;

    // 1. Read prev_conv[0..1] + cur Q/K, compute DW conv into LDS, and update conv_state in-place
    float p1_reg = 0.0f;
    float p2_reg = 0.0f;
    if (tid < HD) {
        const int64_t ch_idx   = g_off + tid;
        const int32_t src_row  = s_copy_main[0];
        const float * prev_row = (const float *) (conv_states + (size_t) src_row * cs_nb1);
        const float   p0       = prev_row[ch_idx];
        p1_reg                 = prev_row[ch + ch_idx];
        p2_reg                 = (g < n_head_q) ? q_proj[g * HD + tid] : k_proj[(g - n_head_q) * HD + tid];

        const float2 dw  = __half22float2(w_dw[ch_idx]);
        const float  dwb = dw_bias ? dw_bias[ch_idx] : 0.0f;
        s_h0[tid] = fmaf(dw.y, p1_reg, fmaf(dw.x, p0, dwb));
        s_h1[tid] = fmaf(dw.y, p2_reg, fmaf(dw.x, p1_reg, dwb));
    }
    __syncthreads();
    // Safe to overwrite dst_conv even when dst_conv aliases conv_states[src_row] (disjoint per block g)
    if (tid < HD) {
        const int64_t ch_idx = g_off + tid;
        dst_conv[ch_idx]      = p1_reg;
        dst_conv[ch + ch_idx] = p2_reg;
    }

    // 2. Coalesced 8-lane subwarp grouped F16 Conv1d (g_k = 2) across all BLOCK_THREADS
    {
        const int      sub_id   = tid / SUB_WARP;
        const int      sub_lane = tid & (SUB_WARP - 1);
        const float2 * x0       = (const float2 *) s_h0;
        const float2 * x1       = (const float2 *) s_h1;
        const char   * wg_base  = (const char *) w_grp + (size_t) g * w_nb2;

        for (int o = sub_id; o < HD; o += N_SUB) {
            const char  * row_b = wg_base + (size_t) o * w_nb1;
            const half2 * w0    = (const half2 *) row_b;
            const half2 * w1    = (const half2 *) (row_b + w_nb3);
            float acc = 0.0f;
            #pragma unroll
            for (int k = sub_lane; k < HD2; k += SUB_WARP) {
                const float2 fw0 = __half22float2(w0[k]);
                const float2 fw1 = __half22float2(w1[k]);
                const float2 xv0 = x0[k];
                const float2 xv1 = x1[k];
                acc = fmaf(fw0.x, xv0.x, acc);
                acc = fmaf(fw0.y, xv0.y, acc);
                acc = fmaf(fw1.x, xv1.x, acc);
                acc = fmaf(fw1.y, xv1.y, acc);
            }
            acc = warp_reduce_sum<SUB_WARP>(acc);
            if (sub_lane == 0) {
                s_val[o] = acc + (grp_bias ? grp_bias[g_off + o] : 0.0f);
            }
        }
    }
    __syncthreads();

    // 3. QK residual average + conv add + RMSNorm + qk_temp (K) or NeoX RoPE (Q)
    // All __syncthreads() are outside divergent branches so all BLOCK_THREADS threads participate safely.
    float val = 0.0f;
    const int warp_id = tid / WARP_SIZE;
    const int lane    = tid & (WARP_SIZE - 1);
    if (tid < HD) {
        float res = 0.0f;
        if (g < n_head_q) {
            const int64_t kv = g / n_kv_grp;
            res = 0.5f * (q_proj[g * HD + tid] + k_proj[kv * HD + tid]);
        } else {
            const int64_t kv = g - n_head_q;
            float q_sum = 0.0f;
            for (int64_t qi = 0; qi < n_kv_grp; ++qi) {
                q_sum += q_proj[(kv * n_kv_grp + qi) * HD + tid];
            }
            res = 0.5f * (q_sum * (1.0f / (float) n_kv_grp) + k_proj[kv * HD + tid]);
        }
        val = res + s_val[tid];
        float ss = warp_reduce_sum<WARP_SIZE>(val * val);
        if (lane == 0) {
            s_red[warp_id] = ss;
        }
    }
    __syncthreads();
    if (warp_id == 0) {
        float t = (lane < HD_WARPS) ? s_red[lane] : 0.0f;
        t = warp_reduce_sum<WARP_SIZE>(t);
        if (lane == 0) {
            s_red[0] = rsqrtf(t / (float) HD + eps);
        }
    }
    __syncthreads();
    if (tid < HD) {
        const float normed = val * s_red[0];
        if (g >= n_head_q) {
            const int64_t kv = g - n_head_q;
            out_k[kv * HD + tid] = normed * qk_temp[kv];
        } else {
            s_val[tid] = normed;
        }
    }
    __syncthreads();
    if (g < n_head_q && tid < HD) {
        const int half_rot = n_rot >> 1;
        if (tid < half_rot) {
            const float theta = (float) inp_pos[0] * powf(theta_scale, (float) tid) * freq_scale;
            float s_th, c_th;
            sincosf(theta, &s_th, &c_th);
            const float x0 = s_val[tid];
            const float x1 = s_val[tid + half_rot];
            out_q[g * HD + tid]            = x0 * c_th - x1 * s_th;
            out_q[g * HD + tid + half_rot] = x0 * s_th + x1 * c_th;
        } else if (tid >= n_rot) {
            out_q[g * HD + tid] = s_val[tid];
        }
    }
}

bool ggml_cuda_op_zaya_cca_qk_bs1(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * conv_states,
        const ggml_tensor         * s_copy_main,
        const ggml_tensor         * q_proj,
        const ggml_tensor         * k_proj,
        const ggml_tensor         * w_dw,
        const ggml_tensor         * dw_bias,
        const ggml_tensor         * w_grp,
        const ggml_tensor         * grp_bias,
        const ggml_tensor         * qk_temp,
        const ggml_tensor         * inp_pos,
        float                       eps,
        int                         n_rot,
        float                       freq_base,
        float                       freq_scale,
        ggml_tensor               * dst_conv,
        ggml_tensor               * out_q,
        ggml_tensor               * out_k) {
    if (!conv_states || !s_copy_main || !q_proj || !k_proj || !w_dw || !w_grp || !qk_temp || !inp_pos ||
        !dst_conv || !out_q || !out_k) {
        return false;
    }
    const int64_t hd        = out_q->ne[0];
    const int64_t n_head_q  = out_q->ne[1];
    const int64_t n_head_kv = out_k->ne[1];
    const int64_t n_grp     = n_head_q + n_head_kv;
    if ((hd != 128 && hd != 64) || n_head_kv <= 0 || n_head_q % n_head_kv != 0 ||
        out_q->ne[2] != 1 || out_k->ne[2] != 1 || n_rot <= 0 || n_rot > hd || (n_rot & 1) != 0) {
        return false;
    }
    if (zaya_tensors_overlap(out_q, q_proj) || zaya_tensors_overlap(out_q, k_proj) ||
        zaya_tensors_overlap(out_k, q_proj) || zaya_tensors_overlap(out_k, k_proj) ||
        zaya_tensors_overlap(out_q, out_k) ||
        zaya_tensors_overlap(out_q, conv_states) || zaya_tensors_overlap(out_k, conv_states) ||
        zaya_tensors_overlap(out_q, dst_conv) || zaya_tensors_overlap(out_k, dst_conv) ||
        zaya_tensors_overlap(dst_conv, q_proj) || zaya_tensors_overlap(dst_conv, k_proj) ||
        zaya_tensors_overlap(out_q, inp_pos) || zaya_tensors_overlap(out_k, inp_pos) ||
        zaya_tensors_overlap(out_q, s_copy_main) || zaya_tensors_overlap(out_k, s_copy_main)) {
        return false;
    }
    const int64_t n_kv_grp    = n_head_q / n_head_kv;
    const float   theta_scale = powf(freq_base, -2.0f / (float) n_rot);

    if (hd == 128) {
        k_zaya_cca_qk_bs1_f32<128, 512><<<(unsigned) n_grp, 512, 0, ctx.stream()>>>(
            (const char *) conv_states->data, conv_states->nb[1],
            (const int32_t *) s_copy_main->data,
            (const float *) q_proj->data, (const float *) k_proj->data,
            (const half2 *) w_dw->data, dw_bias ? (const float *) dw_bias->data : nullptr,
            (const half *) w_grp->data, w_grp->nb[1], w_grp->nb[2], w_grp->nb[3],
            grp_bias ? (const float *) grp_bias->data : nullptr,
            (const float *) qk_temp->data, (const int32_t *) inp_pos->data,
            (float *) dst_conv->data, (float *) out_q->data, (float *) out_k->data,
            n_head_q, n_head_kv, n_kv_grp, eps, n_rot, theta_scale, freq_scale);
    } else {
        k_zaya_cca_qk_bs1_f32<64, 256><<<(unsigned) n_grp, 256, 0, ctx.stream()>>>(
            (const char *) conv_states->data, conv_states->nb[1],
            (const int32_t *) s_copy_main->data,
            (const float *) q_proj->data, (const float *) k_proj->data,
            (const half2 *) w_dw->data, dw_bias ? (const float *) dw_bias->data : nullptr,
            (const half *) w_grp->data, w_grp->nb[1], w_grp->nb[2], w_grp->nb[3],
            grp_bias ? (const float *) grp_bias->data : nullptr,
            (const float *) qk_temp->data, (const int32_t *) inp_pos->data,
            (float *) dst_conv->data, (float *) out_q->data, (float *) out_k->data,
            n_head_q, n_head_kv, n_kv_grp, eps, n_rot, theta_scale, freq_scale);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}


// ------------------------------------------------------------------------------------------------
// Fused bs=1 ZAYA CCA Delayed-V State Read + In-Place Update + Concat (8 nodes -> 1 kernel)
// ------------------------------------------------------------------------------------------------

static __global__ void k_zaya_cca_v_bs1_f32(
        const char    * __restrict__ v_states,
        const size_t                 vs_nb1,
        const int32_t * __restrict__ s_copy_main,
        const float   * __restrict__ v_cur,
        const float   * __restrict__ v_del,
        float         * __restrict__ dst_v_state,
        float         * __restrict__ out_v_full,
        const int64_t                v_half) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + (int64_t) threadIdx.x;
    const bool valid = (i < v_half);
    float vp = 0.0f, vc = 0.0f, vd = 0.0f;
    if (valid) {
        const int32_t src_row  = s_copy_main[0];
        const float * prev_row = (const float *) (v_states + (size_t) src_row * vs_nb1);
        vp = prev_row[i];
        vc = v_cur[i];
        vd = v_del[i];
    }
    // Single-block barrier makes in-place aliasing of out_v_full with v_cur/v_del 100% safe.
    __syncthreads();
    if (valid) {
        dst_v_state[i]         = vd;
        out_v_full[i]          = vc;
        out_v_full[v_half + i] = vp;
    }
}

bool ggml_cuda_op_zaya_cca_v_bs1(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * v_states,
        const ggml_tensor         * s_copy_main,
        const ggml_tensor         * v_cur,
        const ggml_tensor         * v_del,
        ggml_tensor               * dst_v_state,
        ggml_tensor               * out_v_full) {
    if (!v_states || !s_copy_main || !v_cur || !v_del || !dst_v_state || !out_v_full) {
        return false;
    }
    const int64_t v_half = v_cur->ne[0];
    if (v_half <= 0 || v_cur->ne[1] != 1 || v_del->ne[0] != v_half || v_del->ne[1] != 1 ||
        out_v_full->ne[0] != 2 * v_half || out_v_full->ne[1] != 1 ||
        v_states->type != GGML_TYPE_F32 || s_copy_main->type != GGML_TYPE_I32 ||
        v_cur->type != GGML_TYPE_F32 || v_del->type != GGML_TYPE_F32 ||
        dst_v_state->type != GGML_TYPE_F32 || out_v_full->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(v_cur) || !ggml_is_contiguous(v_del) ||
        !ggml_is_contiguous(dst_v_state) || !ggml_is_contiguous(out_v_full)) {
        return false;
    }
    const int threads = 256;
    if (v_half > threads) {
        if (zaya_tensors_overlap(out_v_full, v_cur) || zaya_tensors_overlap(out_v_full, v_del) ||
            zaya_tensors_overlap(out_v_full, v_states) || zaya_tensors_overlap(out_v_full, dst_v_state) ||
            zaya_tensors_overlap(dst_v_state, v_cur) || zaya_tensors_overlap(dst_v_state, v_del)) {
            return false;
        }
    }
    const unsigned grid = (unsigned) ((v_half + threads - 1) / threads);
    k_zaya_cca_v_bs1_f32<<<grid, threads, 0, ctx.stream()>>>(
        (const char *) v_states->data, v_states->nb[1],
        (const int32_t *) s_copy_main->data,
        (const float *) v_cur->data, (const float *) v_del->data,
        (float *) dst_v_state->data, (float *) out_v_full->data,
        v_half);
    CUDA_CHECK(cudaGetLastError());
    return true;
}


// ------------------------------------------------------------------------------------------------
// BITCOS Zero-Density Ternary Packing (~1.48 bpw) — Portable CUDA/HIP Device Helper & Matvec
// ------------------------------------------------------------------------------------------------

static constexpr int64_t BITCOS_SMEM_MAX_DIN  = 4096;
static constexpr int     BITCOS_ROWS_PER_WARP = 4;
static constexpr int     BITCOS_SW_BLOCK_SIZE = 128;
static constexpr int     BITCOS_GRP_TILE_T    = 8;
static constexpr int     BITCOS_GRP_K_TILE    = 512;
static constexpr int     BITCOS_GRP_MAX_EXP   = 512;

template <int SW>
static __device__ __forceinline__ int bitcos_subwarp_prefix_inclusive_sum(int val, int sub_lane) {
    #pragma unroll
    for (int off = 1; off < SW; off <<= 1) {
        const int up = __shfl_up_sync(GGML_CUDA_FULL_THREAD_MASK, val, off, SW);
        if (sub_lane >= off) {
            val += up;
        }
    }
    return val;
}

template <int SW>
static __device__ __forceinline__ float bitcos_subwarp_reduce_sum(float val) {
    #pragma unroll
    for (int off = SW >> 1; off > 0; off >>= 1) {
        val += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, val, off, SW);
    }
    return val;
}

template <int SW>
static __device__ __forceinline__ float bitcos_subwarp_reduce_max(float val) {
    #pragma unroll
    for (int off = SW >> 1; off > 0; off >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, val, off, SW));
    }
    return val;
}

static __device__ __forceinline__ float bitcos_flip_sign(float v, uint32_t s_bit) {
    return __uint_as_float(__float_as_uint(v) ^ (((s_bit & 1u) ^ 1u) << 31));
}

static __device__ __forceinline__ uint32_t bitcos_load_bm_word(
        const uint8_t * __restrict__ bm_row,
        int64_t word_idx,
        int64_t bm_row_bytes,
        int64_t d_in) {
    const int64_t b0 = word_idx * 4;
    if (b0 >= bm_row_bytes) {
        return 0u;
    }
    uint32_t w = 0u;
    if (b0 + 4 <= bm_row_bytes && ((((uintptr_t) bm_row) & 3u) == 0u)) {
        w = *(const uint32_t *) (bm_row + b0);
    } else {
        const int rem_bytes = (int) ((bm_row_bytes - b0) < 4 ? (bm_row_bytes - b0) : 4);
        for (int i = 0; i < rem_bytes; ++i) {
            w |= ((uint32_t) bm_row[b0 + i]) << (8 * i);
        }
    }
    const int64_t col0 = word_idx * 32;
    const int64_t rem_bits = d_in - col0;
    if (rem_bits < 32) {
        if (rem_bits <= 0) {
            return 0u;
        }
        w &= ((1u << (uint32_t) rem_bits) - 1u);
    }
    return w;
}

// Load up to 32 consecutive LSB-first sign bits starting at bit index `nz_pos` into a single uint32_t register.
static __device__ __forceinline__ uint32_t bitcos_load_sign_bits(
        const uint8_t * __restrict__ signs,
        size_t                       signs_nbytes,
        uint32_t                     nz_pos,
        int                          cnt) {
    if (!signs || cnt <= 0) {
        return 0u;
    }
    const size_t   byte_off = (size_t) (nz_pos >> 3);
    const uint32_t bit_off  = nz_pos & 7u;
    const size_t   w_idx    = byte_off >> 2;
    if (signs_nbytes > 0 && (w_idx + 2) * 4 <= signs_nbytes && ((((uintptr_t) signs) & 3u) == 0u)) {
        const uint32_t * s32 = (const uint32_t *) signs;
        const uint32_t   lo  = s32[w_idx];
        const uint32_t   hi  = s32[w_idx + 1];
        const uint32_t   sh  = (((uint32_t) (byte_off & 3u)) << 3) | bit_off;
        const uint64_t   u64 = (uint64_t) lo | ((uint64_t) hi << 32);
        return (uint32_t) (u64 >> sh);
    }
    // Tail / unaligned / unknown-size fallback: read only the exact bytes needed for `cnt` bits.
    const int n_bytes = (cnt + (int) bit_off + 7) >> 3;
    uint64_t u64 = 0ull;
    for (int i = 0; i < n_bytes && (signs_nbytes == 0 || (byte_off + (size_t) i) < signs_nbytes); ++i) {
        u64 |= ((uint64_t) signs[byte_off + (size_t) i]) << (8 * i);
    }
    return (uint32_t) (u64 >> bit_off);
}

// Warp-cooperative BITCOS ternary dot product using hardware __popc + warp prefix sum + __ffs.
// Loads all <=32 sign bits per lane in a single aligned 64-bit register load and reads activations
// from shared memory (LDS) when cached by the calling kernel.
// Portable across NVIDIA CUDA (WARP_SIZE=32) and AMD ROCm HIP (WARP_SIZE=32/64).
static __device__ __forceinline__ float bitcos_dot_word_ffs(
        uint32_t                     mask,
        uint32_t                     s_bits,
        const float * __restrict__   xw) {
    uint32_t m_lo = mask & 0xFFFFu;
    uint32_t m_hi = mask >> 16;
    uint32_t s_lo = s_bits;
    uint32_t s_hi = s_bits >> __popc(m_lo);
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    while ((m_lo | m_hi) != 0u) {
        if (m_lo != 0u) {
            const int b0 = __ffs((int) m_lo) - 1;
            m_lo &= (m_lo - 1u);
            acc0 += bitcos_flip_sign(xw[b0], s_lo);
            s_lo >>= 1;
        }
        if (m_hi != 0u) {
            const int b1 = __ffs((int) m_hi) - 1;
            m_hi &= (m_hi - 1u);
            acc1 += bitcos_flip_sign(xw[16 + b1], s_hi);
            s_hi >>= 1;
        }
    }
    return acc0 + acc1;
}

template <int SW, bool USE_SMEM_SWIZZLE = false>
static __device__ __forceinline__ float bitcos_dot_row_subwarp(
        const uint8_t * __restrict__ bm_row,
        const uint8_t * __restrict__ signs,
        size_t                       signs_nbytes,
        uint32_t                     row_nz_start,
        const float   * __restrict__ x_col,
        int64_t                      d_in,
        int64_t                      bm_row_bytes,
        int                          sub_lane) {
    const int64_t n_words = (d_in + 31) / 32;
    uint32_t nz_base = row_nz_start;
    float acc = 0.0f;

    for (int64_t w_base = 0; w_base < n_words; w_base += SW) {
        const int64_t w = w_base + sub_lane;
        const uint32_t mask = (w < n_words) ? bitcos_load_bm_word(bm_row, w, bm_row_bytes, d_in) : 0u;
        const int cnt     = (int) __popc(mask);
        const int incl    = bitcos_subwarp_prefix_inclusive_sum<SW>(cnt, sub_lane);
        const int excl    = incl - cnt;
        const int sw_nz   = __shfl_sync(GGML_CUDA_FULL_THREAD_MASK, incl, SW - 1, SW);

        if (mask != 0u) {
            const uint32_t s_bits = bitcos_load_sign_bits(signs, signs_nbytes, nz_base + (uint32_t) excl, cnt);
            const float * xw = USE_SMEM_SWIZZLE ? (x_col + w * 33) : (x_col + w * 32);
            acc += bitcos_dot_word_ffs(mask, s_bits, xw);
        }
        nz_base += (uint32_t) sw_nz;
    }

    return bitcos_subwarp_reduce_sum<SW>(acc);
}

template <bool USE_SMEM_SWIZZLE = false>
static __device__ __forceinline__ float bitcos_dot_row_warp(
        const uint8_t * __restrict__ bm_row,
        const uint8_t * __restrict__ signs,
        size_t                       signs_nbytes,
        uint32_t                     row_nz_start,
        const float   * __restrict__ x_col,
        int64_t                      d_in,
        int64_t                      bm_row_bytes,
        int                          lane_id) {
    return bitcos_dot_row_subwarp<WARP_SIZE, USE_SMEM_SWIZZLE>(
        bm_row, signs, signs_nbytes, row_nz_start, x_col, d_in, bm_row_bytes, lane_id);
}

static __global__ void k_bitcos_matvec_f32(
        const uint8_t  * __restrict__ bitmap,
        const uint8_t  * __restrict__ signs,
        const uint32_t * __restrict__ row_nz_off,
        const float    * __restrict__ scales,
        const float    * __restrict__ bias,
        const float    * __restrict__ x,
        float          * __restrict__ y,
        const int64_t d_in,
        const int64_t d_out,
        const int64_t n_tok,
        const int64_t bm_row_bytes,
        const size_t  signs_nbytes,
        const bool    per_row_scale) {
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int64_t wid = (int64_t) blockIdx.x * TQ_NWARPS + warp_id;
    if (wid >= d_out * n_tok) {
        return;
    }

    const int64_t tok = wid / d_out;
    const int64_t r   = wid - tok * d_out;

    const uint8_t * bm_row = bitmap + (size_t) r * (size_t) bm_row_bytes;
    const float   * x_col  = x + (size_t) tok * (size_t) d_in;
    const float     dot    = bitcos_dot_row_warp(bm_row, signs, signs_nbytes, row_nz_off[r], x_col, d_in, bm_row_bytes, lane_id);

    if (lane_id == 0) {
        const float sc = scales ? scales[per_row_scale ? r : 0] : 1.0f;
        const float bv = bias ? bias[r] : 0.0f;
        y[(size_t) tok * (size_t) d_out + (size_t) r] = sc * dot + bv;
    }
}

extern "C" GGML_BACKEND_API int ggml_cuda_bitcos_matvec_f32(
        const uint8_t  * bitmap,
        const uint8_t  * signs,
        const uint32_t * row_nz_off,
        const float    * scales,
        const float    * bias,
        const float    * x,
        float          * y,
        int64_t          d_in,
        int64_t          d_out,
        int64_t          n_tok,
        bool             per_row_scale,
        void           * stream) {
    if (!bitmap || !row_nz_off || !x || !y || d_in <= 0 || d_out <= 0 || n_tok <= 0) {
        return -1;
    }
    const int64_t bm_row_bytes = (d_in + 7) / 8;
    const int64_t total_warps  = d_out * n_tok;
    const int64_t grid_x       = (total_warps + TQ_NWARPS - 1) / TQ_NWARPS;
    cudaStream_t cu_stream     = (cudaStream_t) stream;

    // Pass 0 so bitcos_load_sign_bits reads only the exact bytes needed for `cnt` bits (caller does not supply signs_nbytes).
    k_bitcos_matvec_f32<<<(unsigned int) grid_x, TQ_BLOCK_SIZE, 0, cu_stream>>>(
        bitmap, signs, row_nz_off, scales, bias, x, y,
        d_in, d_out, n_tok, bm_row_bytes, (size_t) 0, per_row_scale);

    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int) err;
}

// ------------------------------------------------------------------------------------------------
// GGML_OP_BITCOS_MUL_MAT
// ------------------------------------------------------------------------------------------------

template <bool USE_SMEM>
static __global__ void k_bitcos_mul_mat_f32(
        const char    * __restrict__ bitmap,
        const uint8_t * __restrict__ signs,
        const int32_t * __restrict__ row_nz_off,
        const char    * __restrict__ scales,
        const char    * __restrict__ bias,
        const char    * __restrict__ x,
        char          * __restrict__ dst,
        const int64_t d_in,
        const int64_t d_out,
        const int64_t n_tok,
        const int64_t bm_row_bytes,
        const size_t  signs_nbytes,
        const size_t  bm_nb1,
        const size_t  x_nb1,
        const size_t  dst_nb1,
        const bool    per_row_s,
        const bool    scales_f16,
        const bool    bias_f16) {
    extern __shared__ float s_x[];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int64_t tok = blockIdx.y;
    if (tok >= n_tok) {
        return;
    }

    const float * x_src = (const float *) (x + (size_t) tok * x_nb1);
    const float * x_col = x_src;
    if constexpr (USE_SMEM) {
        for (int64_t i = threadIdx.x; i < d_in; i += TQ_BLOCK_SIZE) {
            s_x[(i >> 5) * 33 + (i & 31)] = x_src[i];
        }
        __syncthreads();
        x_col = s_x;
    }

    const int64_t r_base = ((int64_t) blockIdx.x * TQ_NWARPS + warp_id) * BITCOS_ROWS_PER_WARP;
    float * dst_col = (float *) (dst + (size_t) tok * dst_nb1);

    #pragma unroll
    for (int ri = 0; ri < BITCOS_ROWS_PER_WARP; ++ri) {
        const int64_t r = r_base + ri;
        if (r >= d_out) {
            break;
        }
        const uint32_t s0 = (uint32_t) row_nz_off[r];
        const uint32_t s1 = (uint32_t) row_nz_off[r + 1];
        float dot = 0.0f;
        if (s0 != s1) {
            const uint8_t * bm_row = (const uint8_t *) (bitmap + (size_t) r * bm_nb1);
            dot = bitcos_dot_row_warp<USE_SMEM>(bm_row, signs, signs_nbytes, s0, x_col, d_in, bm_row_bytes, lane_id);
        }
        if (lane_id == 0) {
            const float sc = tq_load_f16_or_f32(scales, per_row_s ? r : 0, scales_f16);
            const float bv = bias ? tq_load_f16_or_f32(bias, r, bias_f16) : 0.0f;
            dst_col[r] = sc * dot + bv;
        }
    }
}

bool ggml_cuda_bitcos_mul_mat_supported(const ggml_tensor * op) {
    int32_t params[2] = { 0, 0 };
    memcpy(params, op->op_params, sizeof(params));
    const int32_t d_in = params[0];
    const ggml_tensor * bitmap     = op->src[0];
    const ggml_tensor * signs      = op->src[1];
    const ggml_tensor * row_nz_off = op->src[2];
    const ggml_tensor * scales     = op->src[3];
    const ggml_tensor * x          = op->src[4];
    const ggml_tensor * bias       = op->src[5];
    if (!(bitmap && signs && row_nz_off && scales && x &&
          d_in > 0 && op->ne[0] > 0 && op->ne[1] <= 65535 &&
          op->type == GGML_TYPE_F32 && op->nb[0] == sizeof(float) &&
          op->ne[2] == 1 && op->ne[3] == 1 &&
          bitmap->type == GGML_TYPE_I8 &&
          bitmap->ne[0] == ((int64_t) d_in + 7) / 8 && bitmap->ne[1] == op->ne[0] &&
          bitmap->ne[2] == 1 && bitmap->ne[3] == 1 &&
          signs->type == GGML_TYPE_I8 && signs->ne[0] >= 1 &&
          signs->ne[1] == 1 && signs->ne[2] == 1 && signs->ne[3] == 1 &&
          row_nz_off->type == GGML_TYPE_I32 && row_nz_off->ne[0] == op->ne[0] + 1 &&
          row_nz_off->ne[1] == 1 && row_nz_off->ne[2] == 1 && row_nz_off->ne[3] == 1 &&
          (scales->type == GGML_TYPE_F16 || scales->type == GGML_TYPE_F32) &&
          (scales->ne[0] == 1 || scales->ne[0] == op->ne[0]) &&
          scales->ne[1] == 1 && scales->ne[2] == 1 && scales->ne[3] == 1 &&
          x->type == GGML_TYPE_F32 && x->ne[0] == d_in && x->ne[1] == op->ne[1] &&
          x->ne[2] == 1 && x->ne[3] == 1 && x->nb[0] == sizeof(float) &&
          ggml_is_contiguous_rows(bitmap) && ggml_is_contiguous(signs) &&
          ggml_is_contiguous(row_nz_off) && ggml_is_contiguous(scales))) {
        return false;
    }
    if (bias != nullptr) {
        return (bias->type == GGML_TYPE_F32 || bias->type == GGML_TYPE_F16) &&
               bias->ne[0] == op->ne[0] && bias->ne[1] == 1 && bias->ne[2] == 1 && bias->ne[3] == 1 &&
               ggml_is_contiguous(bias);
    }
    return true;
}

void ggml_cuda_op_bitcos_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_bitcos_mul_mat_supported(dst));
    const ggml_tensor * bitmap     = dst->src[0];
    const ggml_tensor * signs      = dst->src[1];
    const ggml_tensor * row_nz_off = dst->src[2];
    const ggml_tensor * scales     = dst->src[3];
    const ggml_tensor * x          = dst->src[4];
    const ggml_tensor * bias       = dst->src[5];

    int32_t params[2] = { 0, 0 };
    memcpy(params, dst->op_params, sizeof(params));
    const int64_t d_in         = params[0];
    const int64_t d_out        = dst->ne[0];
    const int64_t n_tok        = dst->ne[1];
    const int64_t bm_row_bytes = bitmap->ne[0];
    const size_t  signs_nbytes = (size_t) signs->ne[0];
    if (d_out <= 0 || n_tok <= 0) {
        return;
    }

    const int64_t rows_per_block = (int64_t) TQ_NWARPS * BITCOS_ROWS_PER_WARP;
    const dim3 grid((unsigned int) ((d_out + rows_per_block - 1) / rows_per_block), (unsigned int) n_tok, 1u);
    if (d_in <= BITCOS_SMEM_MAX_DIN) {
        const size_t smem_bytes = (size_t) ((d_in + 31) / 32) * 33 * sizeof(float);
        k_bitcos_mul_mat_f32<true><<<grid, TQ_BLOCK_SIZE, smem_bytes, ctx.stream()>>>(
            (const char    *) bitmap->data,
            (const uint8_t *) signs->data,
            (const int32_t *) row_nz_off->data,
            (const char    *) scales->data,
            bias ? (const char *) bias->data : nullptr,
            (const char    *) x->data,
            (char          *) dst->data,
            d_in, d_out, n_tok, bm_row_bytes, signs_nbytes,
            bitmap->nb[1], x->nb[1], dst->nb[1],
            scales->ne[0] == d_out,
            scales->type == GGML_TYPE_F16,
            bias != nullptr && bias->type == GGML_TYPE_F16);
    } else {
        k_bitcos_mul_mat_f32<false><<<grid, TQ_BLOCK_SIZE, 0, ctx.stream()>>>(
            (const char    *) bitmap->data,
            (const uint8_t *) signs->data,
            (const int32_t *) row_nz_off->data,
            (const char    *) scales->data,
            bias ? (const char *) bias->data : nullptr,
            (const char    *) x->data,
            (char          *) dst->data,
            d_in, d_out, n_tok, bm_row_bytes, signs_nbytes,
            bitmap->nb[1], x->nb[1], dst->nb[1],
            scales->ne[0] == d_out,
            scales->type == GGML_TYPE_F16,
            bias != nullptr && bias->type == GGML_TYPE_F16);
    }
    CUDA_CHECK(cudaGetLastError());
}

// ------------------------------------------------------------------------------------------------
// GGML_OP_BITCOS_MUL_MAT_ID
// ------------------------------------------------------------------------------------------------

template <bool USE_SMEM>
static __global__ void k_bitcos_mul_mat_id_f32(
        const char    * __restrict__ bitmap,
        const uint8_t * __restrict__ signs,
        const int32_t * __restrict__ row_nz_off,
        const char    * __restrict__ scales,
        const char    * __restrict__ bias,
        const char    * __restrict__ x,
        const char    * __restrict__ ids,
        char          * __restrict__ dst,
        const int64_t d_in,
        const int64_t d_out,
        const int64_t n_used,
        const int64_t n_tok,
        const int64_t n_x,
        const int64_t n_expert,
        const int64_t bm_row_bytes,
        const size_t  signs_nbytes,
        const size_t  bm_nb1,
        const size_t  bm_nb2,
        const size_t  s_nb1,
        const size_t  b_nb1,
        const size_t  x_nb1,
        const size_t  x_nb2,
        const size_t  ids_nb0,
        const size_t  ids_nb1,
        const size_t  dst_nb1,
        const size_t  dst_nb2,
        const bool    per_row_s,
        const bool    scales_f16,
        const bool    bias_f16) {
    extern __shared__ float s_x[];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int64_t s = blockIdx.y;
    const int64_t t = blockIdx.z;
    if (s >= n_used || t >= n_tok) {
        return;
    }

    const int64_t r_base = ((int64_t) blockIdx.x * TQ_NWARPS + warp_id) * BITCOS_ROWS_PER_WARP;
    float * dst_col = (float *) (dst + (size_t) s * dst_nb1 + (size_t) t * dst_nb2);

    const int32_t e = *(const int32_t *) (ids + (size_t) s * ids_nb0 + (size_t) t * ids_nb1);
    if (e < 0 || e >= n_expert) {
        if (lane_id == 0) {
            #pragma unroll
            for (int ri = 0; ri < BITCOS_ROWS_PER_WARP; ++ri) {
                const int64_t r = r_base + ri;
                if (r < d_out) {
                    dst_col[r] = 0.0f;
                }
            }
        }
        return;
    }

    const int64_t ix1   = s % n_x;
    const float * x_src = (const float *) (x + (size_t) ix1 * x_nb1 + (size_t) t * x_nb2);
    const float * x_col = x_src;
    if constexpr (USE_SMEM) {
        for (int64_t i = threadIdx.x; i < d_in; i += TQ_BLOCK_SIZE) {
            s_x[(i >> 5) * 33 + (i & 31)] = x_src[i];
        }
        __syncthreads();
        x_col = s_x;
    }

    const char * bm_exp = bitmap + (size_t) e * bm_nb2;
    const char * sc_exp = scales + (size_t) e * s_nb1;
    const char * bi_exp = bias ? (bias + (size_t) e * b_nb1) : nullptr;
    const int64_t row_off_base = (int64_t) e * d_out;

    #pragma unroll
    for (int ri = 0; ri < BITCOS_ROWS_PER_WARP; ++ri) {
        const int64_t r = r_base + ri;
        if (r >= d_out) {
            break;
        }
        const int64_t  row_idx = row_off_base + r;
        const uint32_t s0      = (uint32_t) row_nz_off[row_idx];
        const uint32_t s1      = (uint32_t) row_nz_off[row_idx + 1];
        float dot = 0.0f;
        if (s0 != s1) {
            const uint8_t * bm_row = (const uint8_t *) (bm_exp + (size_t) r * bm_nb1);
            dot = bitcos_dot_row_warp<USE_SMEM>(bm_row, signs, signs_nbytes, s0, x_col, d_in, bm_row_bytes, lane_id);
        }
        if (lane_id == 0) {
            const float sc = tq_load_f16_or_f32(sc_exp, per_row_s ? r : 0, scales_f16);
            const float bv = bi_exp ? tq_load_f16_or_f32(bi_exp, r, bias_f16) : 0.0f;
            dst_col[r] = sc * dot + bv;
        }
    }
}

bool ggml_cuda_bitcos_mul_mat_id_supported(const ggml_tensor * op) {
    int32_t params[2] = { 0, 0 };
    memcpy(params, op->op_params, sizeof(params));
    const int32_t d_in = params[0];
    const ggml_tensor * bitmap     = op->src[0];
    const ggml_tensor * signs      = op->src[1];
    const ggml_tensor * row_nz_off = op->src[2];
    const ggml_tensor * scales     = op->src[3];
    const ggml_tensor * x          = op->src[4];
    const ggml_tensor * ids        = op->src[5];
    const ggml_tensor * bias       = op->src[6];
    if (!(bitmap && signs && row_nz_off && scales && x && ids &&
          d_in > 0 && op->ne[0] > 0 && op->ne[1] <= 65535 && op->ne[2] <= 65535 &&
          op->type == GGML_TYPE_F32 && op->nb[0] == sizeof(float) &&
          op->ne[3] == 1 &&
          bitmap->type == GGML_TYPE_I8 &&
          bitmap->ne[0] == ((int64_t) d_in + 7) / 8 && bitmap->ne[1] == op->ne[0] &&
          bitmap->ne[2] > 0 && bitmap->ne[3] == 1 &&
          signs->type == GGML_TYPE_I8 && signs->ne[0] >= 1 &&
          signs->ne[1] == 1 && signs->ne[2] == 1 && signs->ne[3] == 1 &&
          row_nz_off->type == GGML_TYPE_I32 &&
          row_nz_off->ne[0] == op->ne[0] * bitmap->ne[2] + 1 &&
          row_nz_off->ne[1] == 1 && row_nz_off->ne[2] == 1 && row_nz_off->ne[3] == 1 &&
          (scales->type == GGML_TYPE_F16 || scales->type == GGML_TYPE_F32) &&
          (scales->ne[0] == 1 || scales->ne[0] == op->ne[0]) &&
          scales->ne[1] == bitmap->ne[2] && scales->ne[2] == 1 && scales->ne[3] == 1 &&
          x->type == GGML_TYPE_F32 && x->ne[0] == d_in && x->ne[1] > 0 &&
          x->ne[2] == op->ne[2] && x->ne[3] == 1 && x->nb[0] == sizeof(float) &&
          ids->type == GGML_TYPE_I32 && ids->ne[0] == op->ne[1] && ids->ne[1] == op->ne[2] &&
          ids->ne[2] == 1 && ids->ne[3] == 1 && ids->ne[0] % x->ne[1] == 0 &&
          ggml_is_contiguous_rows(bitmap) && ggml_is_contiguous(signs) &&
          ggml_is_contiguous(row_nz_off) && ggml_is_contiguous_rows(scales))) {
        return false;
    }
    if (bias != nullptr) {
        return (bias->type == GGML_TYPE_F32 || bias->type == GGML_TYPE_F16) &&
               bias->ne[0] == op->ne[0] && bias->ne[1] == bitmap->ne[2] &&
               bias->ne[2] == 1 && bias->ne[3] == 1 &&
               ggml_is_contiguous_rows(bias);
    }
    return true;
}

void ggml_cuda_op_bitcos_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_bitcos_mul_mat_id_supported(dst));
    const ggml_tensor * bitmap     = dst->src[0];
    const ggml_tensor * signs      = dst->src[1];
    const ggml_tensor * row_nz_off = dst->src[2];
    const ggml_tensor * scales     = dst->src[3];
    const ggml_tensor * x          = dst->src[4];
    const ggml_tensor * ids        = dst->src[5];
    const ggml_tensor * bias       = dst->src[6];

    int32_t params[2] = { 0, 0 };
    memcpy(params, dst->op_params, sizeof(params));
    const int64_t d_in         = params[0];
    const int64_t d_out        = dst->ne[0];
    const int64_t n_used       = dst->ne[1];
    const int64_t n_tok        = dst->ne[2];
    const int64_t n_x          = x->ne[1];
    const int64_t n_expert     = bitmap->ne[2];
    const int64_t bm_row_bytes = bitmap->ne[0];
    const size_t  signs_nbytes = (size_t) signs->ne[0];
    if (d_out <= 0 || n_used <= 0 || n_tok <= 0) {
        return;
    }
    GGML_ASSERT(n_used <= 65535 && n_tok <= 65535);

    const int64_t rows_per_block = (int64_t) TQ_NWARPS * BITCOS_ROWS_PER_WARP;
    const dim3 grid(
        (unsigned int) ((d_out + rows_per_block - 1) / rows_per_block),
        (unsigned int) n_used,
        (unsigned int) n_tok);

    if (d_in <= BITCOS_SMEM_MAX_DIN) {
        const size_t smem_bytes = (size_t) ((d_in + 31) / 32) * 33 * sizeof(float);
        k_bitcos_mul_mat_id_f32<true><<<grid, TQ_BLOCK_SIZE, smem_bytes, ctx.stream()>>>(
            (const char    *) bitmap->data,
            (const uint8_t *) signs->data,
            (const int32_t *) row_nz_off->data,
            (const char    *) scales->data,
            bias ? (const char *) bias->data : nullptr,
            (const char    *) x->data,
            (const char    *) ids->data,
            (char          *) dst->data,
            d_in, d_out, n_used, n_tok, n_x, n_expert, bm_row_bytes, signs_nbytes,
            bitmap->nb[1], bitmap->nb[2],
            scales->nb[1],
            bias ? bias->nb[1] : 0,
            x->nb[1], x->nb[2],
            ids->nb[0], ids->nb[1],
            dst->nb[1], dst->nb[2],
            scales->ne[0] == d_out,
            scales->type == GGML_TYPE_F16,
            bias != nullptr && bias->type == GGML_TYPE_F16);
    } else {
        k_bitcos_mul_mat_id_f32<false><<<grid, TQ_BLOCK_SIZE, 0, ctx.stream()>>>(
            (const char    *) bitmap->data,
            (const uint8_t *) signs->data,
            (const int32_t *) row_nz_off->data,
            (const char    *) scales->data,
            bias ? (const char *) bias->data : nullptr,
            (const char    *) x->data,
            (const char    *) ids->data,
            (char          *) dst->data,
            d_in, d_out, n_used, n_tok, n_x, n_expert, bm_row_bytes, signs_nbytes,
            bitmap->nb[1], bitmap->nb[2],
            scales->nb[1],
            bias ? bias->nb[1] : 0,
            x->nb[1], x->nb[2],
            ids->nb[0], ids->nb[1],
            dst->nb[1], dst->nb[2],
            scales->ne[0] == d_out,
            scales->type == GGML_TYPE_F16,
            bias != nullptr && bias->type == GGML_TYPE_F16);
    }
    CUDA_CHECK(cudaGetLastError());
}

// ------------------------------------------------------------------------------------------------
// Fused BITCOS_MUL_MAT_ID + optional Sparse CSR + optional Super-Expert dense bypass
// ------------------------------------------------------------------------------------------------

template <int SW>
static __device__ __forceinline__ float bitcos_dense_dot_row_subwarp(
        const char  * __restrict__ se_row,
        const float * __restrict__ x_src,
        int64_t                    d_in,
        int                        se_w_type,
        int                        sub_lane) {
    float acc = 0.0f;
    if (se_w_type == 1) {
        if ((d_in & 7) == 0 && ((((uintptr_t) se_row) & 15u) == 0u) && ((((uintptr_t) x_src) & 15u) == 0u)) {
            const uint4  * w8 = (const uint4  *) se_row;
            const float4 * x4 = (const float4 *) x_src;
            const int64_t ncols8 = d_in >> 3;
            for (int64_t c8 = sub_lane; c8 < ncols8; c8 += SW) {
                const uint4 w = w8[c8];
                __half2 h01, h23, h45, h67;
                memcpy(&h01, &w.x, sizeof(h01));
                memcpy(&h23, &w.y, sizeof(h23));
                memcpy(&h45, &w.z, sizeof(h45));
                memcpy(&h67, &w.w, sizeof(h67));
                const float2 f01 = __half22float2(h01);
                const float2 f23 = __half22float2(h23);
                const float2 f45 = __half22float2(h45);
                const float2 f67 = __half22float2(h67);
                const float4 x0 = x4[c8 * 2 + 0];
                const float4 x1 = x4[c8 * 2 + 1];
                acc = fmaf(f01.x, x0.x, acc);
                acc = fmaf(f01.y, x0.y, acc);
                acc = fmaf(f23.x, x0.z, acc);
                acc = fmaf(f23.y, x0.w, acc);
                acc = fmaf(f45.x, x1.x, acc);
                acc = fmaf(f45.y, x1.y, acc);
                acc = fmaf(f67.x, x1.z, acc);
                acc = fmaf(f67.y, x1.w, acc);
            }
        } else {
            const half * wh = (const half *) se_row;
            for (int64_t c = sub_lane; c < d_in; c += SW) {
                acc = fmaf(__half2float(wh[c]), x_src[c], acc);
            }
        }
    } else if (se_w_type == 2) {
        if ((d_in & 7) == 0 && ((((uintptr_t) se_row) & 15u) == 0u) && ((((uintptr_t) x_src) & 15u) == 0u)) {
            const uint4  * w8 = (const uint4  *) se_row;
            const float4 * x4 = (const float4 *) x_src;
            const int64_t ncols8 = d_in >> 3;
            for (int64_t c8 = sub_lane; c8 < ncols8; c8 += SW) {
                const uint4 w = w8[c8];
                const float4 x0 = x4[c8 * 2 + 0];
                const float4 x1 = x4[c8 * 2 + 1];
                acc = fmaf(__uint_as_float(w.x << 16),          x0.x, acc);
                acc = fmaf(__uint_as_float(w.x & 0xFFFF0000u),  x0.y, acc);
                acc = fmaf(__uint_as_float(w.y << 16),          x0.z, acc);
                acc = fmaf(__uint_as_float(w.y & 0xFFFF0000u),  x0.w, acc);
                acc = fmaf(__uint_as_float(w.z << 16),          x1.x, acc);
                acc = fmaf(__uint_as_float(w.z & 0xFFFF0000u),  x1.y, acc);
                acc = fmaf(__uint_as_float(w.w << 16),          x1.z, acc);
                acc = fmaf(__uint_as_float(w.w & 0xFFFF0000u),  x1.w, acc);
            }
        } else {
            const nv_bfloat16 * wb = (const nv_bfloat16 *) se_row;
            for (int64_t c = sub_lane; c < d_in; c += SW) {
                acc = fmaf(__bfloat162float(wb[c]), x_src[c], acc);
            }
        }
    } else {
        const float * wf = (const float *) se_row;
        for (int64_t c = sub_lane; c < d_in; c += SW) {
            acc = fmaf(wf[c], x_src[c], acc);
        }
    }
    return bitcos_subwarp_reduce_sum<SW>(acc);
}

// Compile-time 2 KiB 4-bit ternary LUT in constant/L1 cache: (mask4 << 4) | sign4 -> 4 x FP16 ({-1, 0, +1}).
// Eliminates per-block LDS LUT rebuilds and LDS bank conflicts with half the L1 cache footprint of FP32 LUT.
struct BitcosLutH4 {
    uint2 v[256];
    constexpr BitcosLutH4() : v{} {
        for (int idx = 0; idx < 256; ++idx) {
            const uint32_t m  = (uint32_t) (idx >> 4);
            const uint32_t sb = (uint32_t) (idx & 15);
            uint16_t hbits[4] = { 0, 0, 0, 0 };
            int k = 0;
            for (int j = 0; j < 4; ++j) {
                if ((m >> j) & 1u) {
                    hbits[j] = ((sb >> k) & 1u) ? 0x3C00u : 0xBC00u;
                    ++k;
                }
            }
            v[idx] = uint2{
                (uint32_t) hbits[0] | ((uint32_t) hbits[1] << 16),
                (uint32_t) hbits[2] | ((uint32_t) hbits[3] << 16),
            };
        }
    }
};
static __device__ __constant__ BitcosLutH4 c_bitcos_lut_h4;

template <int SW, bool USE_SMEM>
static __global__ void k_bitcos_mul_mat_id_fused_sw_f32(
        const char    * __restrict__ bitmap,
        const uint8_t * __restrict__ signs,
        const int32_t * __restrict__ row_nz_off,
        const char    * __restrict__ scales,
        const char    * __restrict__ bias,
        const char    * __restrict__ x,
        const char    * __restrict__ ids,
        const int32_t * __restrict__ csr_row_ptr,
        const int32_t * __restrict__ csr_col_idx,
        const char    * __restrict__ csr_val,
        const int32_t * __restrict__ se_ids,
        const char    * __restrict__ se_w,
        char          * __restrict__ dst,
        const int64_t d_in,
        const int64_t d_out,
        const int64_t n_used,
        const int64_t n_tok,
        const int64_t n_x,
        const int64_t n_expert,
        const int64_t bm_row_bytes,
        const size_t  signs_nbytes,
        const size_t  bm_nb1,
        const size_t  bm_nb2,
        const size_t  s_nb1,
        const size_t  b_nb1,
        const size_t  x_nb1,
        const size_t  x_nb2,
        const size_t  ids_nb0,
        const size_t  ids_nb1,
        const size_t  dst_nb1,
        const size_t  dst_nb2,
        const int32_t n_se,
        const int     se_w_type,
        const size_t  se_nb1,
        const size_t  se_nb2,
        const bool    per_row_s,
        const bool    scales_f16,
        const bool    bias_f16,
        const bool    csr_val_f16) {
    extern __shared__ float4 s_x4[];
    constexpr int ROWS_PER_BLOCK = BITCOS_SW_BLOCK_SIZE / SW;
    const int sub_row = threadIdx.x / SW;
    const int sub_lane = threadIdx.x & (SW - 1);
    const int64_t s = blockIdx.y;
    const int64_t t = blockIdx.z;
    if (s >= n_used || t >= n_tok) {
        return;
    }

    const int64_t r = (int64_t) blockIdx.x * ROWS_PER_BLOCK + sub_row;
    float * dst_col = (float *) (dst + (size_t) s * dst_nb1 + (size_t) t * dst_nb2);

    const int32_t e = *(const int32_t *) (ids + (size_t) s * ids_nb0 + (size_t) t * ids_nb1);
    if (e < 0 || e >= n_expert) {
        if (sub_lane == 0 && r < d_out) {
            dst_col[r] = 0.0f;
        }
        return;
    }

    const int64_t ix1   = s % n_x;
    const float * x_src = (const float *) (x + (size_t) ix1 * x_nb1 + (size_t) t * x_nb2);

    // Uniform block-level check: if routed expert is a Super-Expert, bypass BITCOS + CSR completely.
    if (se_ids != nullptr && se_w != nullptr) {
        int se_slot = -1;
        for (int k = 0; k < n_se; ++k) {
            if (se_ids[k] == e) {
                se_slot = k;
                break;
            }
        }
        if (se_slot >= 0) {
            if (r < d_out) {
                const char * se_exp = se_w + (size_t) se_slot * se_nb2;
                const float val = bitcos_dense_dot_row_subwarp<SW>(se_exp + (size_t) r * se_nb1, x_src, d_in, se_w_type, sub_lane);
                if (sub_lane == 0) {
                    dst_col[r] = val;
                }
            }
            return;
        }
    }

    if constexpr (USE_SMEM) {
        // Populate bank-conflict-free stride-9 float4 activation cache in LDS (zero-pad trailing slots of last word).
        const int64_t n_words_pad = (d_in + 31) >> 5;
        if ((d_in & 3) == 0 && ((((uintptr_t) x_src) & 15u) == 0u)) {
            const float4 * x4 = (const float4 *) x_src;
            const int64_t  n4 = d_in >> 2;
            for (int64_t i4 = threadIdx.x; i4 < n_words_pad * 8; i4 += BITCOS_SW_BLOCK_SIZE) {
                s_x4[(i4 >> 3) * 9 + (i4 & 7)] = (i4 < n4) ? x4[i4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        } else {
            float * s_xf = (float *) s_x4;
            for (int64_t i = threadIdx.x; i < n_words_pad * 32; i += BITCOS_SW_BLOCK_SIZE) {
                s_xf[(i >> 5) * 36 + (i & 31)] = (i < d_in) ? x_src[i] : 0.0f;
            }
        }
        __syncthreads();
    }

    if (r >= d_out) {
        return;
    }

    const char * bm_exp = bitmap + (size_t) e * bm_nb2;
    const char * sc_exp = scales + (size_t) e * s_nb1;
    const char * bi_exp = bias ? (bias + (size_t) e * b_nb1) : nullptr;
    const int64_t  row_idx = (int64_t) e * d_out + r;
    const uint32_t s0      = (uint32_t) row_nz_off[row_idx];
    const uint32_t s1      = (uint32_t) row_nz_off[row_idx + 1];
    float dot = 0.0f;
    if (s0 != s1) {
        const uint8_t * bm_row = (const uint8_t *) (bm_exp + (size_t) r * bm_nb1);
        if constexpr (USE_SMEM) {
            const int64_t n_words = (d_in + 31) >> 5;
            uint32_t nz_base = s0;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            for (int64_t w_base = 0; w_base < n_words; w_base += SW) {
                const int64_t  w     = w_base + sub_lane;
                const uint32_t mask  = (w < n_words) ? bitcos_load_bm_word(bm_row, w, bm_row_bytes, d_in) : 0u;
                const int      cnt   = (int) __popc(mask);
                const int      incl  = bitcos_subwarp_prefix_inclusive_sum<SW>(cnt, sub_lane);
                const int      excl  = incl - cnt;
                const int      sw_nz = __shfl_sync(GGML_CUDA_FULL_THREAD_MASK, incl, SW - 1, SW);
                if (mask != 0u) {
                    uint32_t s_bits = bitcos_load_sign_bits(signs, signs_nbytes, nz_base + (uint32_t) excl, cnt);
                    const float4 * xw4 = &s_x4[w * 9];
                    #pragma unroll
                    for (int nib = 0; nib < 8; ++nib) {
                        const uint32_t m4 = (mask >> (nib * 4)) & 15u;
                        const uint2    wh = c_bitcos_lut_h4.v[(m4 << 4) | (s_bits & 15u)];
                        s_bits >>= __popc(m4);
                        __half2 h01, h23;
                        memcpy(&h01, &wh.x, sizeof(h01));
                        memcpy(&h23, &wh.y, sizeof(h23));
                        const float2 w01 = __half22float2(h01);
                        const float2 w23 = __half22float2(h23);
                        const float4 xv  = xw4[nib];
                        acc0 = fmaf(w01.x, xv.x, acc0);
                        acc1 = fmaf(w01.y, xv.y, acc1);
                        acc2 = fmaf(w23.x, xv.z, acc2);
                        acc3 = fmaf(w23.y, xv.w, acc3);
                    }
                }
                nz_base += (uint32_t) sw_nz;
            }
            dot = bitcos_subwarp_reduce_sum<SW>((acc0 + acc1) + (acc2 + acc3));
        } else {
            dot = bitcos_dot_row_subwarp<SW, false>(bm_row, signs, signs_nbytes, s0, x_src, d_in, bm_row_bytes, sub_lane);
        }
    }
    float csr_acc = 0.0f;
    if (csr_row_ptr != nullptr) {
        const int32_t p0 = csr_row_ptr[row_idx];
        const int32_t p1 = csr_row_ptr[row_idx + 1];
        if (p0 < p1) {
            const float * s_xf = (const float *) s_x4;
            for (int32_t p = p0 + sub_lane; p < p1; p += SW) {
                const int32_t c = csr_col_idx[p];
                const float   v = tq_load_f16_or_f32(csr_val, p, csr_val_f16);
                const float  xv = USE_SMEM ? s_xf[(c >> 5) * 36 + (c & 31)] : x_src[c];
                csr_acc = fmaf(v, xv, csr_acc);
            }
            csr_acc = bitcos_subwarp_reduce_sum<SW>(csr_acc);
        }
    }
    if (sub_lane == 0) {
        const float sc = tq_load_f16_or_f32(sc_exp, per_row_s ? r : 0, scales_f16);
        const float bv = bi_exp ? tq_load_f16_or_f32(bi_exp, r, bias_f16) : 0.0f;
        dst_col[r] = sc * dot + bv + csr_acc;
    }
}

// ------------------------------------------------------------------------------------------------
// Grouped Multi-Token BITCOS+CSR+SE GEMM (TILE_T = 8 tokens/tile):
// Buckets (s, t) pairs by expert id on GPU (zero host sync) and decodes each expert's bitmap+signs
// once for up to 8 tokens simultaneously, eliminating ~8x redundant weight reads & bit decoding on pp.
// ------------------------------------------------------------------------------------------------

template <int TILE_T>
static __global__ void k_bitcos_group_tokens(
        const char    * __restrict__ ids,
        int32_t       * __restrict__ sorted_pairs,
        int32_t       * __restrict__ tile_e,
        int32_t       * __restrict__ tile_start,
        int32_t       * __restrict__ tile_len,
        int32_t       * __restrict__ n_tiles_out,
        const int64_t n_used,
        const int64_t n_tok,
        const int64_t n_expert,
        const size_t  ids_nb0,
        const size_t  ids_nb1) {
    __shared__ int32_t s_counts[BITCOS_GRP_MAX_EXP + 1];
    __shared__ int32_t s_cursor[BITCOS_GRP_MAX_EXP + 1];

    const int tid = threadIdx.x;
    const int n_buckets = (int) n_expert + 1;
    for (int i = tid; i < n_buckets; i += blockDim.x) {
        s_counts[i] = 0;
    }
    __syncthreads();

    const int64_t n_pairs = n_used * n_tok;
    for (int64_t p = tid; p < n_pairs; p += blockDim.x) {
        const int64_t t = p / n_used;
        const int64_t s = p - t * n_used;
        const int32_t e = *(const int32_t *) (ids + (size_t) s * ids_nb0 + (size_t) t * ids_nb1);
        const int bucket = (e >= 0 && e < (int32_t) n_expert) ? (int) e : (int) n_expert;
        atomicAdd(&s_counts[bucket], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int32_t off = 0;
        int32_t nt  = 0;
        for (int b = 0; b < n_buckets; ++b) {
            const int32_t cnt = s_counts[b];
            s_cursor[b] = off;
            if (cnt > 0) {
                const int32_t exp_id = (b < (int) n_expert) ? b : -1;
                for (int32_t k = 0; k < cnt; k += TILE_T) {
                    const int32_t len = (cnt - k < TILE_T) ? (cnt - k) : TILE_T;
                    tile_e[nt]     = exp_id;
                    tile_start[nt] = off + k;
                    tile_len[nt]   = len;
                    ++nt;
                }
                off += cnt;
            }
        }
        *n_tiles_out = nt;
    }
    __syncthreads();

    for (int64_t p = tid; p < n_pairs; p += blockDim.x) {
        const int64_t t = p / n_used;
        const int64_t s = p - t * n_used;
        const int32_t e = *(const int32_t *) (ids + (size_t) s * ids_nb0 + (size_t) t * ids_nb1);
        const int bucket = (e >= 0 && e < (int32_t) n_expert) ? (int) e : (int) n_expert;
        const int32_t dst_idx = atomicAdd(&s_cursor[bucket], 1);
        sorted_pairs[dst_idx] = (int32_t) p;
    }
}

#if defined(GGML_USE_HIP)
// RDNA4 WMMA grouped BITCOS+CSR+SE GEMM (TILE_T = 64 tokens, 64 output rows/block, K_TILE = 64):
// Decodes 64x64 ternary {-1, 0, +1} weights into exact FP16 via a 2 KiB branchless 4-bit LUT
// (zero __ffs, zero warp divergence) and runs __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12
// across up to 64 tokens per block, then applies FP32 scale + bias + sparse CSR residual.
static __global__ void k_bitcos_grouped_gemm_wmma_gfx12_f32(
        const char    * __restrict__ bitmap,
        const uint8_t * __restrict__ signs,
        const int32_t * __restrict__ row_nz_off,
        const char    * __restrict__ scales,
        const char    * __restrict__ bias,
        const char    * __restrict__ x,
        const int32_t * __restrict__ csr_row_ptr,
        const int32_t * __restrict__ csr_col_idx,
        const char    * __restrict__ csr_val,
        const int32_t * __restrict__ se_ids,
        const char    * __restrict__ se_w,
        const int32_t * __restrict__ sorted_pairs,
        const int32_t * __restrict__ tile_e,
        const int32_t * __restrict__ tile_start,
        const int32_t * __restrict__ tile_len,
        const int32_t * __restrict__ n_tiles_d,
        char          * __restrict__ dst,
        const int64_t d_in,
        const int64_t d_out,
        const int64_t n_used,
        const int64_t n_x,
        const int64_t bm_row_bytes,
        const size_t  signs_nbytes,
        const size_t  bm_nb1,
        const size_t  bm_nb2,
        const size_t  s_nb1,
        const size_t  b_nb1,
        const size_t  x_nb1,
        const size_t  x_nb2,
        const size_t  dst_nb1,
        const size_t  dst_nb2,
        const int32_t n_se,
        const int     se_w_type,
        const size_t  se_nb1,
        const size_t  se_nb2,
        const bool    per_row_s,
        const bool    scales_f16,
        const bool    bias_f16,
        const bool    csr_val_f16) {
#if defined(RDNA4)
    if ((int32_t) blockIdx.y >= *n_tiles_d) {
        return;
    }

    using halfx8_t  = __attribute__((ext_vector_type(8))) _Float16;
    using floatx8_t = __attribute__((ext_vector_type(8))) float;

    constexpr int BLOCK_THREADS = 128; // 4 warps -> 64 output rows/block (16 rows/warp)
    const int     tid     = (int) threadIdx.x;
    const int     warp_id = tid >> 5;
    const int     lane    = tid & 31;
    const int     n_local = lane & 15;
    const int     half_id = lane >> 4;
    const int64_t m_block = (int64_t) blockIdx.x * 64;
    const int64_t m_warp  = m_block + (int64_t) warp_id * 16;
    const int64_t r_base  = m_warp  + (int64_t) half_id * 8;
    const int     r_loc0  = warp_id * 16 + half_id * 8;
    const int     r_deq   = tid >> 1; // 0..63
    const int     half_k  = tid & 1;  // 0..1 (32 weights per thread)

    const int32_t e  = tile_e[blockIdx.y];
    const int32_t p0 = tile_start[blockIdx.y];
    const int32_t mt = tile_len[blockIdx.y];

    const bool has_n1 = (mt > 16);
    const bool has_n2 = (mt > 32);
    const bool has_n3 = (mt > 48);

    int32_t       s_tok[4] = { 0, 0, 0, 0 };
    int32_t       t_tok[4] = { 0, 0, 0, 0 };
    const float * x_ptr[4] = { nullptr, nullptr, nullptr, nullptr };
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int32_t idx = ni * 16 + n_local;
        if (idx < mt) {
            const int32_t pair = sorted_pairs[p0 + idx];
            const int64_t t    = pair / n_used;
            const int64_t s    = pair - t * n_used;
            s_tok[ni] = (int32_t) s;
            t_tok[ni] = (int32_t) t;
            const int64_t ix1 = (n_x == 1) ? 0 : (s % n_x);
            x_ptr[ni] = (const float *) (x + (size_t) ix1 * x_nb1 + (size_t) t * x_nb2);
        }
    }

    if (e < 0) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            if (x_ptr[ni] != nullptr) {
                float * dst_p = (float *) (dst + (size_t) s_tok[ni] * dst_nb1 + (size_t) t_tok[ni] * dst_nb2);
                #pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int64_t r = r_base + l;
                    if (r < d_out) {
                        dst_p[r] = 0.0f;
                    }
                }
            }
        }
        return;
    }

    alignas(16) __shared__ half  s_W[64][72];    // 9 KiB (stride 72 halfs = 144B, bank-conflict-free ds_read_b128)
    alignas(16) __shared__ uint2 s_lut_h4[256];  // 2 KiB (4-bit mask + 4-bit signs -> 4 x half)
    __shared__ float             s_sc[64];
    __shared__ float             s_bv[64];

    // Check Super-Expert dense bypass (uniform across entire block).
    int se_slot = -1;
    if (se_ids != nullptr && se_w != nullptr) {
        for (int k = 0; k < n_se; ++k) {
            if (se_ids[k] == e) {
                se_slot = k;
                break;
            }
        }
    }

    const int64_t r_deq_glob = m_block + r_deq;
    const bool    valid_deq  = (r_deq_glob < d_out);

    floatx8_t acc0 = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
    floatx8_t acc1 = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
    floatx8_t acc2 = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
    floatx8_t acc3 = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };

    if (se_slot >= 0) {
        const char * se_row = valid_deq
            ? (se_w + (size_t) se_slot * se_nb2 + (size_t) r_deq_glob * se_nb1)
            : nullptr;

        for (int64_t kb = 0; kb < d_in; kb += 64) {
            uint4 * dst_w4 = (uint4 *) &s_W[r_deq][half_k * 32];
            if (se_row != nullptr) {
                const int64_t c0 = kb + half_k * 32;
                if (se_w_type == 1 && ((((uintptr_t) se_row) & 15u) == 0u)) {
                    const uint4 * src4 = (const uint4 *) (se_row + (size_t) c0 * sizeof(half));
                    dst_w4[0] = src4[0];
                    dst_w4[1] = src4[1];
                    dst_w4[2] = src4[2];
                    dst_w4[3] = src4[3];
                } else {
                    half * dst_h = &s_W[r_deq][half_k * 32];
                    for (int j = 0; j < 32; ++j) {
                        if (se_w_type == 1) {
                            dst_h[j] = ((const half *) se_row)[c0 + j];
                        } else if (se_w_type == 2) {
                            dst_h[j] = __float2half(__bfloat162float(((const nv_bfloat16 *) se_row)[c0 + j]));
                        } else {
                            dst_h[j] = __float2half(((const float *) se_row)[c0 + j]);
                        }
                    }
                }
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                dst_w4[0] = z; dst_w4[1] = z; dst_w4[2] = z; dst_w4[3] = z;
            }
            __syncthreads();

            const int64_t g_kbase = kb + (int64_t) half_id * 8;
            #pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                const uint4 a_u4 = *(const uint4 *) &s_W[warp_id * 16 + n_local][ks + half_id * 8];
                halfx8_t a;
                memcpy(&a, &a_u4, sizeof(a));

                const int64_t k_off = g_kbase + ks;
                halfx8_t b0 = { 0, 0, 0, 0, 0, 0, 0, 0 };
                if (x_ptr[0] != nullptr) {
                    const float4 x0 = ((const float4 *) (x_ptr[0] + k_off))[0];
                    const float4 x1 = ((const float4 *) (x_ptr[0] + k_off))[1];
                    b0 = { (_Float16) x0.x, (_Float16) x0.y, (_Float16) x0.z, (_Float16) x0.w,
                           (_Float16) x1.x, (_Float16) x1.y, (_Float16) x1.z, (_Float16) x1.w };
                }
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b0, acc0);

                if (has_n1) {
                    halfx8_t b1 = { 0, 0, 0, 0, 0, 0, 0, 0 };
                    if (x_ptr[1] != nullptr) {
                        const float4 x0 = ((const float4 *) (x_ptr[1] + k_off))[0];
                        const float4 x1 = ((const float4 *) (x_ptr[1] + k_off))[1];
                        b1 = { (_Float16) x0.x, (_Float16) x0.y, (_Float16) x0.z, (_Float16) x0.w,
                               (_Float16) x1.x, (_Float16) x1.y, (_Float16) x1.z, (_Float16) x1.w };
                    }
                    acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b1, acc1);
                }
                if (has_n2) {
                    halfx8_t b2 = { 0, 0, 0, 0, 0, 0, 0, 0 };
                    if (x_ptr[2] != nullptr) {
                        const float4 x0 = ((const float4 *) (x_ptr[2] + k_off))[0];
                        const float4 x1 = ((const float4 *) (x_ptr[2] + k_off))[1];
                        b2 = { (_Float16) x0.x, (_Float16) x0.y, (_Float16) x0.z, (_Float16) x0.w,
                               (_Float16) x1.x, (_Float16) x1.y, (_Float16) x1.z, (_Float16) x1.w };
                    }
                    acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b2, acc2);
                }
                if (has_n3) {
                    halfx8_t b3 = { 0, 0, 0, 0, 0, 0, 0, 0 };
                    if (x_ptr[3] != nullptr) {
                        const float4 x0 = ((const float4 *) (x_ptr[3] + k_off))[0];
                        const float4 x1 = ((const float4 *) (x_ptr[3] + k_off))[1];
                        b3 = { (_Float16) x0.x, (_Float16) x0.y, (_Float16) x0.z, (_Float16) x0.w,
                               (_Float16) x1.x, (_Float16) x1.y, (_Float16) x1.z, (_Float16) x1.w };
                    }
                    acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b3, acc3);
                }
            }
            __syncthreads();
        }

        auto store_se = [&](int ni, const floatx8_t & res) {
            if (x_ptr[ni] == nullptr) {
                return;
            }
            float * dst_p = (float *) (dst + (size_t) s_tok[ni] * dst_nb1 + (size_t) t_tok[ni] * dst_nb2);
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int64_t r = r_base + l;
                if (r < d_out) {
                    dst_p[r] = res[l];
                }
            }
        };
        store_se(0, acc0);
        if (has_n1) { store_se(1, acc1); }
        if (has_n2) { store_se(2, acc2); }
        if (has_n3) { store_se(3, acc3); }
        return;
    }

    // Build 256-entry 4-bit ternary LUT once in LDS (2 iterations per thread).
    for (int idx = tid; idx < 256; idx += BLOCK_THREADS) {
        const uint32_t m  = (uint32_t) (idx >> 4);
        const uint32_t sb = (uint32_t) (idx & 15);
        uint16_t hbits[4];
        int k = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if ((m >> j) & 1u) {
                hbits[j] = ((sb >> k) & 1u) ? 0x3C00u : 0xBC00u; // exact +1.0h / -1.0h
                ++k;
            } else {
                hbits[j] = 0x0000u; // exact 0.0h
            }
        }
        uint2 packed;
        packed.x = (uint32_t) hbits[0] | ((uint32_t) hbits[1] << 16);
        packed.y = (uint32_t) hbits[2] | ((uint32_t) hbits[3] << 16);
        s_lut_h4[idx] = packed;
    }
    if (tid < 64) {
        const int64_t r_glob = m_block + tid;
        if (r_glob < d_out) {
            const char * sc_exp = scales + (size_t) e * s_nb1;
            const char * bi_exp = bias ? (bias + (size_t) e * b_nb1) : nullptr;
            s_sc[tid] = tq_load_f16_or_f32(sc_exp, per_row_s ? r_glob : 0, scales_f16);
            s_bv[tid] = bi_exp ? tq_load_f16_or_f32(bi_exp, r_glob, bias_f16) : 0.0f;
        } else {
            s_sc[tid] = 0.0f;
            s_bv[tid] = 0.0f;
        }
    }
    __syncthreads();

    const int64_t  row_idx_deq = (int64_t) e * d_out + r_deq_glob;
    uint32_t       nz_base     = valid_deq ? (uint32_t) row_nz_off[row_idx_deq]     : 0u;
    const uint32_t s1_deq      = valid_deq ? (uint32_t) row_nz_off[row_idx_deq + 1] : 0u;
    const bool     has_nz_deq  = valid_deq && (nz_base != s1_deq);
    const uint8_t * bm_row_deq = valid_deq
        ? (const uint8_t *) (bitmap + (size_t) e * bm_nb2 + (size_t) r_deq_glob * bm_nb1)
        : nullptr;

    for (int64_t kb = 0; kb < d_in; kb += 64) {
        const int64_t  w         = (kb >> 5) + half_k;
        const uint32_t mask      = has_nz_deq ? bitcos_load_bm_word(bm_row_deq, w, bm_row_bytes, d_in) : 0u;
        const int      cnt       = (int) __popc(mask);
        const int      other_cnt = __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, cnt, 1);
        const uint32_t my_nz_off = nz_base + (half_k ? (uint32_t) other_cnt : 0u);
        nz_base += (uint32_t) (cnt + other_cnt);

        uint32_t s_bits = (mask != 0u) ? bitcos_load_sign_bits(signs, signs_nbytes, my_nz_off, cnt) : 0u;
        uint2 *  dst_u2 = (uint2 *) &s_W[r_deq][half_k * 32];
        #pragma unroll
        for (int nib = 0; nib < 8; ++nib) {
            const uint32_t m4 = (mask >> (nib * 4)) & 15u;
            dst_u2[nib] = s_lut_h4[(m4 << 4) | (s_bits & 15u)];
            s_bits >>= __popc(m4);
        }
        __syncthreads();

        const int64_t g_kbase = kb + (int64_t) half_id * 8;
        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const uint4 a_u4 = *(const uint4 *) &s_W[warp_id * 16 + n_local][ks + half_id * 8];
            halfx8_t a;
            memcpy(&a, &a_u4, sizeof(a));

            const int64_t k_off = g_kbase + ks;
            halfx8_t b0 = { 0, 0, 0, 0, 0, 0, 0, 0 };
            if (x_ptr[0] != nullptr) {
                const float4 x0 = ((const float4 *) (x_ptr[0] + k_off))[0];
                const float4 x1 = ((const float4 *) (x_ptr[0] + k_off))[1];
                b0 = { (_Float16) x0.x, (_Float16) x0.y, (_Float16) x0.z, (_Float16) x0.w,
                       (_Float16) x1.x, (_Float16) x1.y, (_Float16) x1.z, (_Float16) x1.w };
            }
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b0, acc0);

            if (has_n1) {
                halfx8_t b1 = { 0, 0, 0, 0, 0, 0, 0, 0 };
                if (x_ptr[1] != nullptr) {
                    const float4 x0 = ((const float4 *) (x_ptr[1] + k_off))[0];
                    const float4 x1 = ((const float4 *) (x_ptr[1] + k_off))[1];
                    b1 = { (_Float16) x0.x, (_Float16) x0.y, (_Float16) x0.z, (_Float16) x0.w,
                           (_Float16) x1.x, (_Float16) x1.y, (_Float16) x1.z, (_Float16) x1.w };
                }
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b1, acc1);
            }
            if (has_n2) {
                halfx8_t b2 = { 0, 0, 0, 0, 0, 0, 0, 0 };
                if (x_ptr[2] != nullptr) {
                    const float4 x0 = ((const float4 *) (x_ptr[2] + k_off))[0];
                    const float4 x1 = ((const float4 *) (x_ptr[2] + k_off))[1];
                    b2 = { (_Float16) x0.x, (_Float16) x0.y, (_Float16) x0.z, (_Float16) x0.w,
                           (_Float16) x1.x, (_Float16) x1.y, (_Float16) x1.z, (_Float16) x1.w };
                }
                acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b2, acc2);
            }
            if (has_n3) {
                halfx8_t b3 = { 0, 0, 0, 0, 0, 0, 0, 0 };
                if (x_ptr[3] != nullptr) {
                    const float4 x0 = ((const float4 *) (x_ptr[3] + k_off))[0];
                    const float4 x1 = ((const float4 *) (x_ptr[3] + k_off))[1];
                    b3 = { (_Float16) x0.x, (_Float16) x0.y, (_Float16) x0.z, (_Float16) x0.w,
                           (_Float16) x1.x, (_Float16) x1.y, (_Float16) x1.z, (_Float16) x1.w };
                }
                acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b3, acc3);
            }
        }
        __syncthreads();
    }

    auto store_tile = [&](int ni, const floatx8_t & res) {
        const float * xp = x_ptr[ni];
        if (xp == nullptr) {
            return;
        }
        float * dst_p = (float *) (dst + (size_t) s_tok[ni] * dst_nb1 + (size_t) t_tok[ni] * dst_nb2);
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int64_t r = r_base + l;
            if (r < d_out) {
                float v = fmaf(s_sc[r_loc0 + l], res[l], s_bv[r_loc0 + l]);
                if (csr_row_ptr != nullptr) {
                    const int64_t gr = (int64_t) e * d_out + r;
                    const int32_t cp0 = csr_row_ptr[gr];
                    const int32_t cp1 = csr_row_ptr[gr + 1];
                    for (int32_t p = cp0; p < cp1; ++p) {
                        const int32_t c = csr_col_idx[p];
                        const float   cv = tq_load_f16_or_f32(csr_val, p, csr_val_f16);
                        v = fmaf(cv, xp[c], v);
                    }
                }
                dst_p[r] = v;
            }
        }
    };
    store_tile(0, acc0);
    if (has_n1) { store_tile(1, acc1); }
    if (has_n2) { store_tile(2, acc2); }
    if (has_n3) { store_tile(3, acc3); }
#else
    GGML_UNUSED_VARS(bitmap, signs, row_nz_off, scales, bias, x,
        csr_row_ptr, csr_col_idx, csr_val, se_ids, se_w,
        sorted_pairs, tile_e, tile_start, tile_len, n_tiles_d, dst,
        d_in, d_out, n_used, n_x, bm_row_bytes, signs_nbytes,
        bm_nb1, bm_nb2, s_nb1, b_nb1, x_nb1, x_nb2, dst_nb1, dst_nb2,
        n_se, se_w_type, se_nb1, se_nb2, per_row_s, scales_f16, bias_f16, csr_val_f16);
#endif // defined(RDNA4)
}
#endif // defined(GGML_USE_HIP)

template <int SW>
static __global__ void k_bitcos_grouped_gemm_f32(
        const char    * __restrict__ bitmap,
        const uint8_t * __restrict__ signs,
        const int32_t * __restrict__ row_nz_off,
        const char    * __restrict__ scales,
        const char    * __restrict__ bias,
        const char    * __restrict__ x,
        const int32_t * __restrict__ csr_row_ptr,
        const int32_t * __restrict__ csr_col_idx,
        const char    * __restrict__ csr_val,
        const int32_t * __restrict__ se_ids,
        const char    * __restrict__ se_w,
        const int32_t * __restrict__ sorted_pairs,
        const int32_t * __restrict__ tile_e,
        const int32_t * __restrict__ tile_start,
        const int32_t * __restrict__ tile_len,
        const int32_t * __restrict__ n_tiles_d,
        char          * __restrict__ dst,
        const int64_t d_in,
        const int64_t d_out,
        const int64_t n_used,
        const int64_t n_x,
        const int64_t bm_row_bytes,
        const size_t  signs_nbytes,
        const size_t  bm_nb1,
        const size_t  bm_nb2,
        const size_t  s_nb1,
        const size_t  b_nb1,
        const size_t  x_nb1,
        const size_t  x_nb2,
        const size_t  dst_nb1,
        const size_t  dst_nb2,
        const int32_t n_se,
        const int     se_w_type,
        const size_t  se_nb1,
        const size_t  se_nb2,
        const bool    per_row_s,
        const bool    scales_f16,
        const bool    bias_f16,
        const bool    csr_val_f16) {
    if ((int32_t) blockIdx.y >= *n_tiles_d) {
        return;
    }

    constexpr int ROWS_PER_BLOCK = BITCOS_SW_BLOCK_SIZE / SW;
    const int tid      = threadIdx.x;
    const int sub_row  = tid / SW;
    const int sub_lane = tid & (SW - 1);
    const int64_t r    = (int64_t) blockIdx.x * ROWS_PER_BLOCK + sub_row;

    const int32_t e  = tile_e[blockIdx.y];
    const int32_t p0 = tile_start[blockIdx.y];
    const int32_t nt = tile_len[blockIdx.y];

    __shared__ const float * s_xptr[BITCOS_GRP_TILE_T];
    __shared__ float       * s_dptr[BITCOS_GRP_TILE_T];
    __shared__ float         s_x[BITCOS_GRP_K_TILE * BITCOS_GRP_TILE_T];

    if (tid < nt) {
        const int32_t pair = sorted_pairs[p0 + tid];
        const int64_t t    = pair / n_used;
        const int64_t s    = pair - t * n_used;
        const int64_t ix1  = s % n_x;
        s_xptr[tid] = (const float *) (x   + (size_t) ix1 * x_nb1   + (size_t) t * x_nb2);
        s_dptr[tid] = (float       *) (dst + (size_t) s   * dst_nb1 + (size_t) t * dst_nb2);
    }
    __syncthreads();

    if (e < 0) {
        if (sub_lane == 0 && r < d_out) {
            for (int k = 0; k < nt; ++k) {
                s_dptr[k][r] = 0.0f;
            }
        }
        return;
    }

    // Super-Expert dense bypass: read se_w once across all nt tokens in this tile.
    if (se_ids != nullptr && se_w != nullptr) {
        int se_slot = -1;
        for (int k = 0; k < n_se; ++k) {
            if (se_ids[k] == e) {
                se_slot = k;
                break;
            }
        }
        if (se_slot >= 0) {
            if (r < d_out) {
                const char * se_row = se_w + (size_t) se_slot * se_nb2 + (size_t) r * se_nb1;
                float acc[BITCOS_GRP_TILE_T];
                #pragma unroll
                for (int k = 0; k < BITCOS_GRP_TILE_T; ++k) {
                    acc[k] = 0.0f;
                }
                if (se_w_type == 1 && (d_in & 7) == 0 && ((((uintptr_t) se_row) & 15u) == 0u)) {
                    const uint4 * w8 = (const uint4 *) se_row;
                    const int64_t ncols8 = d_in >> 3;
                    for (int64_t c8 = sub_lane; c8 < ncols8; c8 += SW) {
                        const uint4 w = w8[c8];
                        __half2 h01, h23, h45, h67;
                        memcpy(&h01, &w.x, sizeof(h01));
                        memcpy(&h23, &w.y, sizeof(h23));
                        memcpy(&h45, &w.z, sizeof(h45));
                        memcpy(&h67, &w.w, sizeof(h67));
                        const float2 f01 = __half22float2(h01);
                        const float2 f23 = __half22float2(h23);
                        const float2 f45 = __half22float2(h45);
                        const float2 f67 = __half22float2(h67);
                        for (int k = 0; k < nt; ++k) {
                            const float * xk = s_xptr[k] + (c8 << 3);
                            acc[k] = fmaf(f01.x, xk[0], acc[k]);
                            acc[k] = fmaf(f01.y, xk[1], acc[k]);
                            acc[k] = fmaf(f23.x, xk[2], acc[k]);
                            acc[k] = fmaf(f23.y, xk[3], acc[k]);
                            acc[k] = fmaf(f45.x, xk[4], acc[k]);
                            acc[k] = fmaf(f45.y, xk[5], acc[k]);
                            acc[k] = fmaf(f67.x, xk[6], acc[k]);
                            acc[k] = fmaf(f67.y, xk[7], acc[k]);
                        }
                    }
                } else {
                    for (int64_t c = sub_lane; c < d_in; c += SW) {
                        float wv;
                        if (se_w_type == 1) {
                            wv = __half2float(((const half *) se_row)[c]);
                        } else if (se_w_type == 2) {
                            wv = __bfloat162float(((const nv_bfloat16 *) se_row)[c]);
                        } else {
                            wv = ((const float *) se_row)[c];
                        }
                        for (int k = 0; k < nt; ++k) {
                            acc[k] = fmaf(wv, s_xptr[k][c], acc[k]);
                        }
                    }
                }
                for (int k = 0; k < nt; ++k) {
                    const float tot = bitcos_subwarp_reduce_sum<SW>(acc[k]);
                    if (sub_lane == 0) {
                        s_dptr[k][r] = tot;
                    }
                }
            }
            return;
        }
    }

    const int64_t  row_idx = (int64_t) e * d_out + r;
    const uint32_t s0      = (r < d_out) ? (uint32_t) row_nz_off[row_idx]     : 0u;
    const uint32_t s1      = (r < d_out) ? (uint32_t) row_nz_off[row_idx + 1] : 0u;
    const bool     has_nz  = (r < d_out) && (s0 != s1);
    const uint8_t * bm_row = (const uint8_t *) (bitmap + (size_t) e * bm_nb2 + (size_t) r * bm_nb1);
    const int64_t  n_words = (d_in + 31) / 32;

    float4 acc_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 acc_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    uint32_t nz_base = s0;

    for (int64_t col_base = 0; col_base < d_in; col_base += BITCOS_GRP_K_TILE) {
        const int64_t chunk_cols = ((d_in - col_base) < BITCOS_GRP_K_TILE) ? (d_in - col_base) : BITCOS_GRP_K_TILE;
        const int64_t total_el   = chunk_cols * BITCOS_GRP_TILE_T;
        for (int64_t idx = tid; idx < total_el; idx += BITCOS_SW_BLOCK_SIZE) {
            const int64_t c_loc  = idx >> 3;
            const int     k      = (int) (idx & 7);
            const int64_t c_swiz = c_loc ^ ((c_loc >> 5) & 3);
            s_x[c_swiz * BITCOS_GRP_TILE_T + k] = (k < nt) ? s_xptr[k][col_base + c_loc] : 0.0f;
        }
        __syncthreads();

        if (has_nz) {
            const int64_t w_start = col_base >> 5;
            const int64_t w_end   = (col_base + chunk_cols + 31) >> 5;
            for (int64_t w_base = w_start; w_base < w_end; w_base += SW) {
                const int64_t w     = w_base + sub_lane;
                uint32_t      mask  = (w < w_end && w < n_words) ? bitcos_load_bm_word(bm_row, w, bm_row_bytes, d_in) : 0u;
                const int     cnt   = (int) __popc(mask);
                const int     incl  = bitcos_subwarp_prefix_inclusive_sum<SW>(cnt, sub_lane);
                const int     excl  = incl - cnt;
                const int     sw_nz = __shfl_sync(GGML_CUDA_FULL_THREAD_MASK, incl, SW - 1, SW);

                if (mask != 0u) {
                    uint32_t s_bits = bitcos_load_sign_bits(signs, signs_nbytes, nz_base + (uint32_t) excl, cnt);
                    const int64_t c_word_off = (w - w_start) << 5;
                    while (mask != 0u) {
                        const int      bit    = __ffs((int) mask) - 1;
                        mask                 &= (mask - 1u);
                        const uint32_t s_xor  = (((s_bits & 1u) ^ 1u) << 31);
                        s_bits              >>= 1;
                        const int64_t  c_loc  = c_word_off + bit;
                        const int64_t  c_swiz = c_loc ^ ((c_loc >> 5) & 3);
                        const float4 * xp4    = (const float4 *) &s_x[c_swiz * BITCOS_GRP_TILE_T];
                        const float4   x0     = xp4[0];
                        const float4   x1     = xp4[1];
                        acc_lo.x += __uint_as_float(__float_as_uint(x0.x) ^ s_xor);
                        acc_lo.y += __uint_as_float(__float_as_uint(x0.y) ^ s_xor);
                        acc_lo.z += __uint_as_float(__float_as_uint(x0.z) ^ s_xor);
                        acc_lo.w += __uint_as_float(__float_as_uint(x0.w) ^ s_xor);
                        if (nt > 4) {
                            acc_hi.x += __uint_as_float(__float_as_uint(x1.x) ^ s_xor);
                            acc_hi.y += __uint_as_float(__float_as_uint(x1.y) ^ s_xor);
                            acc_hi.z += __uint_as_float(__float_as_uint(x1.z) ^ s_xor);
                            acc_hi.w += __uint_as_float(__float_as_uint(x1.w) ^ s_xor);
                        }
                    }
                }
                nz_base += (uint32_t) sw_nz;
            }
        }
        __syncthreads();
    }

    if (r >= d_out) {
        return;
    }

    float dots[BITCOS_GRP_TILE_T] = {
        acc_lo.x, acc_lo.y, acc_lo.z, acc_lo.w,
        acc_hi.x, acc_hi.y, acc_hi.z, acc_hi.w,
    };
    float csr_acc[BITCOS_GRP_TILE_T];
    #pragma unroll
    for (int k = 0; k < BITCOS_GRP_TILE_T; ++k) {
        csr_acc[k] = 0.0f;
    }
    if (csr_row_ptr != nullptr) {
        const int32_t cp0 = csr_row_ptr[row_idx];
        const int32_t cp1 = csr_row_ptr[row_idx + 1];
        if (cp0 < cp1) {
            for (int32_t p = cp0 + sub_lane; p < cp1; p += SW) {
                const int32_t c = csr_col_idx[p];
                const float   v = tq_load_f16_or_f32(csr_val, p, csr_val_f16);
                for (int k = 0; k < nt; ++k) {
                    csr_acc[k] = fmaf(v, s_xptr[k][c], csr_acc[k]);
                }
            }
        }
    }

    const char * sc_exp = scales + (size_t) e * s_nb1;
    const char * bi_exp = bias ? (bias + (size_t) e * b_nb1) : nullptr;
    const float sc = (sub_lane == 0) ? tq_load_f16_or_f32(sc_exp, per_row_s ? r : 0, scales_f16) : 0.0f;
    const float bv = (sub_lane == 0 && bi_exp) ? tq_load_f16_or_f32(bi_exp, r, bias_f16) : 0.0f;
    for (int k = 0; k < nt; ++k) {
        const float d_tot = bitcos_subwarp_reduce_sum<SW>(dots[k]);
        const float c_tot = (csr_row_ptr != nullptr) ? bitcos_subwarp_reduce_sum<SW>(csr_acc[k]) : 0.0f;
        if (sub_lane == 0) {
            s_dptr[k][r] = sc * d_tot + bv + c_tot;
        }
    }
}

bool ggml_cuda_op_bitcos_mul_mat_id_fused(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * bitcos,
        const ggml_tensor         * csr,
        ggml_tensor               * dst,
        const ggml_tensor         * se_ids,
        const ggml_tensor         * se_w) {
    if (!bitcos || !dst || !ggml_cuda_bitcos_mul_mat_id_supported(bitcos)) {
        return false;
    }
    if (!ggml_are_same_shape(bitcos, dst) || dst->type != GGML_TYPE_F32 || dst->nb[0] != sizeof(float)) {
        return false;
    }

    const ggml_tensor * bitmap     = bitcos->src[0];
    const ggml_tensor * signs      = bitcos->src[1];
    const ggml_tensor * row_nz_off = bitcos->src[2];
    const ggml_tensor * scales     = bitcos->src[3];
    const ggml_tensor * x          = bitcos->src[4];
    const ggml_tensor * ids        = bitcos->src[5];
    const ggml_tensor * bias       = bitcos->src[6];

    int32_t params[2] = { 0, 0 };
    memcpy(params, bitcos->op_params, sizeof(params));
    const int64_t d_in         = params[0];
    const int64_t d_out        = dst->ne[0];
    const int64_t n_used       = dst->ne[1];
    const int64_t n_tok        = dst->ne[2];
    const int64_t n_x          = x->ne[1];
    const int64_t n_expert     = bitmap->ne[2];
    const int64_t bm_row_bytes = bitmap->ne[0];
    const size_t  signs_nbytes = (size_t) signs->ne[0];
    if (d_out <= 0 || n_used <= 0 || n_tok <= 0 || n_used > 65535 || n_tok > 65535) {
        return false;
    }

    const int32_t * csr_row_ptr_d = nullptr;
    const int32_t * csr_col_idx_d = nullptr;
    const char    * csr_val_d     = nullptr;
    bool            csr_val_f16   = false;
    if (csr != nullptr) {
        if (!ggml_cuda_sparse_csr_mul_mat_id_supported(csr) ||
            !ggml_are_same_shape(csr, dst) ||
            csr->src[3] != x || csr->src[4] != ids ||
            csr->src[0]->ne[0] != d_out * n_expert + 1) {
            return false;
        }
        csr_row_ptr_d = (const int32_t *) csr->src[0]->data;
        csr_col_idx_d = (const int32_t *) csr->src[1]->data;
        csr_val_d     = (const char    *) csr->src[2]->data;
        csr_val_f16   = (csr->src[2]->type == GGML_TYPE_F16);
    }

    const int32_t * se_ids_d  = nullptr;
    const char    * se_w_d    = nullptr;
    int32_t         n_se      = 0;
    int             se_w_type = 0;
    size_t          se_nb1    = 0;
    size_t          se_nb2    = 0;
    if (se_ids != nullptr || se_w != nullptr) {
        if (!se_ids || !se_w ||
            se_ids->type != GGML_TYPE_I32 || !ggml_is_contiguous(se_ids) ||
            se_ids->ne[0] <= 0 || se_ids->ne[1] != 1 || se_ids->ne[2] != 1 || se_ids->ne[3] != 1 ||
            se_w->ne[0] != d_in || se_w->ne[1] != d_out || se_w->ne[2] != se_ids->ne[0] || se_w->ne[3] != 1 ||
            !ggml_is_contiguous_rows(se_w)) {
            return false;
        }
        if (se_w->type == GGML_TYPE_F32) {
            se_w_type = 0;
        } else if (se_w->type == GGML_TYPE_F16) {
            se_w_type = 1;
        } else if (se_w->type == GGML_TYPE_BF16) {
            se_w_type = 2;
        } else {
            return false;
        }
        se_ids_d = (const int32_t *) se_ids->data;
        se_w_d   = (const char    *) se_w->data;
        n_se     = (int32_t) se_ids->ne[0];
        se_nb1   = se_w->nb[1];
        se_nb2   = se_w->nb[2];
    }

    const int64_t n_words = (d_in + 31) / 32;
    const int64_t n_pairs = n_used * n_tok;

#if defined(GGML_USE_HIP)
    {
        const int  cc       = ggml_cuda_info().devices[ctx.device].cc;
        const bool is_rdna4 = GGML_CUDA_CC_IS_RDNA4(cc);
        const bool x_aligned16 = ((((uintptr_t) x->data) & 15u) == 0u) &&
                                 ((x->nb[1] & 15u) == 0u) &&
                                 ((x->nb[2] & 15u) == 0u);
        const int64_t max_tiles_wmma = n_expert + 1 + (n_pairs + 63) / 64;
        if (is_rdna4 && n_tok >= 8 && (d_in % 64) == 0 && x_aligned16 &&
            n_expert <= BITCOS_GRP_MAX_EXP && max_tiles_wmma <= 65535 && n_pairs <= INT32_MAX) {
            ggml_cuda_pool_alloc<int32_t> scratch(ctx.pool(), (size_t) (n_pairs + 3 * max_tiles_wmma + 1));
            int32_t * sorted_pairs_d = scratch.ptr;
            int32_t * tile_e_d       = sorted_pairs_d + n_pairs;
            int32_t * tile_start_d   = tile_e_d       + max_tiles_wmma;
            int32_t * tile_len_d     = tile_start_d   + max_tiles_wmma;
            int32_t * n_tiles_d      = tile_len_d     + max_tiles_wmma;

            k_bitcos_group_tokens<64><<<1, 256, 0, ctx.stream()>>>(
                (const char *) ids->data,
                sorted_pairs_d, tile_e_d, tile_start_d, tile_len_d, n_tiles_d,
                n_used, n_tok, n_expert, ids->nb[0], ids->nb[1]);

            const dim3 grid((unsigned int) ((d_out + 63) / 64), (unsigned int) max_tiles_wmma, 1u);
            k_bitcos_grouped_gemm_wmma_gfx12_f32<<<grid, 128, 0, ctx.stream()>>>(
                (const char    *) bitmap->data,
                (const uint8_t *) signs->data,
                (const int32_t *) row_nz_off->data,
                (const char    *) scales->data,
                bias ? (const char *) bias->data : nullptr,
                (const char    *) x->data,
                csr_row_ptr_d, csr_col_idx_d, csr_val_d,
                se_ids_d, se_w_d,
                sorted_pairs_d, tile_e_d, tile_start_d, tile_len_d, n_tiles_d,
                (char          *) dst->data,
                d_in, d_out, n_used, n_x, bm_row_bytes, signs_nbytes,
                bitmap->nb[1], bitmap->nb[2],
                scales->nb[1],
                bias ? bias->nb[1] : 0,
                x->nb[1], x->nb[2],
                dst->nb[1], dst->nb[2],
                n_se, se_w_type, se_nb1, se_nb2,
                scales->ne[0] == d_out,
                scales->type == GGML_TYPE_F16,
                bias != nullptr && bias->type == GGML_TYPE_F16,
                csr_val_f16);
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
    }
#endif

    const int64_t max_tiles = n_expert + 1 + (n_pairs + BITCOS_GRP_TILE_T - 1) / BITCOS_GRP_TILE_T;

    // Multi-token grouped BITCOS GEMM for prompt prefill & large verify batches (n_tok >= 8).
    if (n_tok >= 8 && n_expert <= BITCOS_GRP_MAX_EXP && max_tiles <= 65535 && n_pairs <= INT32_MAX) {
        ggml_cuda_pool_alloc<int32_t> scratch(ctx.pool(), (size_t) (n_pairs + 3 * max_tiles + 1));
        int32_t * sorted_pairs_d = scratch.ptr;
        int32_t * tile_e_d       = sorted_pairs_d + n_pairs;
        int32_t * tile_start_d   = tile_e_d       + max_tiles;
        int32_t * tile_len_d     = tile_start_d   + max_tiles;
        int32_t * n_tiles_d      = tile_len_d     + max_tiles;

        k_bitcos_group_tokens<BITCOS_GRP_TILE_T><<<1, 256, 0, ctx.stream()>>>(
            (const char *) ids->data,
            sorted_pairs_d, tile_e_d, tile_start_d, tile_len_d, n_tiles_d,
            n_used, n_tok, n_expert, ids->nb[0], ids->nb[1]);

        auto launch_grouped = [&](auto sw_tag) {
            constexpr int SW = decltype(sw_tag)::value;
            constexpr int RPB = BITCOS_SW_BLOCK_SIZE / SW;
            const dim3 grid((unsigned int) ((d_out + RPB - 1) / RPB), (unsigned int) max_tiles, 1u);
            k_bitcos_grouped_gemm_f32<SW><<<grid, BITCOS_SW_BLOCK_SIZE, 0, ctx.stream()>>>(
                (const char    *) bitmap->data,
                (const uint8_t *) signs->data,
                (const int32_t *) row_nz_off->data,
                (const char    *) scales->data,
                bias ? (const char *) bias->data : nullptr,
                (const char    *) x->data,
                csr_row_ptr_d, csr_col_idx_d, csr_val_d,
                se_ids_d, se_w_d,
                sorted_pairs_d, tile_e_d, tile_start_d, tile_len_d, n_tiles_d,
                (char          *) dst->data,
                d_in, d_out, n_used, n_x, bm_row_bytes, signs_nbytes,
                bitmap->nb[1], bitmap->nb[2],
                scales->nb[1],
                bias ? bias->nb[1] : 0,
                x->nb[1], x->nb[2],
                dst->nb[1], dst->nb[2],
                n_se, se_w_type, se_nb1, se_nb2,
                scales->ne[0] == d_out,
                scales->type == GGML_TYPE_F16,
                bias != nullptr && bias->type == GGML_TYPE_F16,
                csr_val_f16);
        };
        if ((n_words & 7) == 0) {
            launch_grouped(std::integral_constant<int, 8>{});
        } else if ((n_words & 3) == 0) {
            launch_grouped(std::integral_constant<int, 4>{});
        } else {
            launch_grouped(std::integral_constant<int, 8>{});
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    // Low-latency sub-warp path for decode & small verify batches (n_tok < 8): zero dead lanes.
    auto launch_sw = [&](auto sw_tag) {
        constexpr int SW = decltype(sw_tag)::value;
        constexpr int RPB = BITCOS_SW_BLOCK_SIZE / SW;
        const dim3 grid(
            (unsigned int) ((d_out + RPB - 1) / RPB),
            (unsigned int) n_used,
            (unsigned int) n_tok);
        if (d_in <= BITCOS_SMEM_MAX_DIN) {
            const size_t smem_bytes = (size_t) n_words * 9 * sizeof(float4);
            k_bitcos_mul_mat_id_fused_sw_f32<SW, true><<<grid, BITCOS_SW_BLOCK_SIZE, smem_bytes, ctx.stream()>>>(
                (const char    *) bitmap->data,
                (const uint8_t *) signs->data,
                (const int32_t *) row_nz_off->data,
                (const char    *) scales->data,
                bias ? (const char *) bias->data : nullptr,
                (const char    *) x->data,
                (const char    *) ids->data,
                csr_row_ptr_d, csr_col_idx_d, csr_val_d,
                se_ids_d, se_w_d,
                (char          *) dst->data,
                d_in, d_out, n_used, n_tok, n_x, n_expert, bm_row_bytes, signs_nbytes,
                bitmap->nb[1], bitmap->nb[2],
                scales->nb[1],
                bias ? bias->nb[1] : 0,
                x->nb[1], x->nb[2],
                ids->nb[0], ids->nb[1],
                dst->nb[1], dst->nb[2],
                n_se, se_w_type, se_nb1, se_nb2,
                scales->ne[0] == d_out,
                scales->type == GGML_TYPE_F16,
                bias != nullptr && bias->type == GGML_TYPE_F16,
                csr_val_f16);
        } else {
            k_bitcos_mul_mat_id_fused_sw_f32<SW, false><<<grid, BITCOS_SW_BLOCK_SIZE, 0, ctx.stream()>>>(
                (const char    *) bitmap->data,
                (const uint8_t *) signs->data,
                (const int32_t *) row_nz_off->data,
                (const char    *) scales->data,
                bias ? (const char *) bias->data : nullptr,
                (const char    *) x->data,
                (const char    *) ids->data,
                csr_row_ptr_d, csr_col_idx_d, csr_val_d,
                se_ids_d, se_w_d,
                (char          *) dst->data,
                d_in, d_out, n_used, n_tok, n_x, n_expert, bm_row_bytes, signs_nbytes,
                bitmap->nb[1], bitmap->nb[2],
                scales->nb[1],
                bias ? bias->nb[1] : 0,
                x->nb[1], x->nb[2],
                ids->nb[0], ids->nb[1],
                dst->nb[1], dst->nb[2],
                n_se, se_w_type, se_nb1, se_nb2,
                scales->ne[0] == d_out,
                scales->type == GGML_TYPE_F16,
                bias != nullptr && bias->type == GGML_TYPE_F16,
                csr_val_f16);
        }
    };

    if ((n_words & 7) == 0) {
        launch_sw(std::integral_constant<int, 8>{});
    } else if ((n_words & 3) == 0) {
        launch_sw(std::integral_constant<int, 4>{});
    } else {
        launch_sw(std::integral_constant<int, WARP_SIZE>{});
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}


// ------------------------------------------------------------------------------------------------
// Inkling-2-Loop Fused Micro-Op Kernels (L2Clip, Dual RMSNorm+Concat0, MessageGate, Static ShortConv)
// ------------------------------------------------------------------------------------------------

static __global__ void k_l2_clip_f32(
        const float * __restrict__ x,
        const char  * __restrict__ w,
        float       * __restrict__ dst,
        const int64_t ne0,
        const int64_t ne1,
        const int64_t ne2,
        const int64_t n_rows,
        const int64_t w_ne0,
        const int64_t w_ne1,
        const int64_t w_ne2,
        const int64_t w_ne3,
        const size_t  w_nb0,
        const size_t  w_nb1,
        const size_t  w_nb2,
        const size_t  w_nb3,
        const float   sc,
        const float   sb,
        const float   cmin,
        const float   cmax) {
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int64_t row = (int64_t) blockIdx.x * (blockDim.x / WARP_SIZE) + warp_id;
    if (row >= n_rows) {
        return;
    }

    const float * x_row = x + row * ne0;
    float       * y_row = dst + row * ne0;

    const char * w_row = nullptr;
    if (w != nullptr) {
        const int64_t i1  = row % ne1;
        const int64_t r12 = row / ne1;
        const int64_t i2  = r12 % ne2;
        const int64_t i3  = r12 / ne2;
        w_row = w + (size_t) (i1 % w_ne1) * w_nb1
                  + (size_t) (i2 % w_ne2) * w_nb2
                  + (size_t) (i3 % w_ne3) * w_nb3;
    }

    // Fast 1-pass register path for common head_dim <= 4*WARP_SIZE (e.g. d=16, d=128)
    if (ne0 <= 4 * WARP_SIZE && (ne0 & 3) == 0 &&
        ((((uintptr_t) x_row) & 15u) == 0u) && ((((uintptr_t) y_row) & 15u) == 0u) &&
        (w_row == nullptr || ((w_ne0 == ne0 || w_ne0 == 1) && w_nb0 == sizeof(float) && (w_ne0 == 1 || ((((uintptr_t) w_row) & 15u) == 0u))))) {
        const int64_t n4 = ne0 >> 2;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float sum = 0.0f;
        if (lane_id < n4) {
            v = ((const float4 *) x_row)[lane_id];
            if (w_row != nullptr) {
                if (w_ne0 == 1) {
                    const float ws = *(const float *) w_row;
                    v.x *= ws; v.y *= ws; v.z *= ws; v.w *= ws;
                } else {
                    const float4 wv = ((const float4 *) w_row)[lane_id];
                    v.x *= wv.x; v.y *= wv.y; v.z *= wv.z; v.w *= wv.w;
                }
            }
            sum = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        sum = warp_reduce_sum(sum);
        float denom = sqrtf(sum) * sc + sb;
        denom = fminf(fmaxf(denom, cmin), cmax);
        const float inv = 1.0f / denom;
        if (lane_id < n4) {
            v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
            ((float4 *) y_row)[lane_id] = v;
        }
        return;
    }

    float sum = 0.0f;
    for (int64_t i0 = lane_id; i0 < ne0; i0 += WARP_SIZE) {
        float val = x_row[i0];
        if (w_row != nullptr) {
            val *= *(const float *) (w_row + (size_t) (i0 % w_ne0) * w_nb0);
        }
        sum = fmaf(val, val, sum);
    }
    sum = warp_reduce_sum(sum);
    float denom = sqrtf(sum) * sc + sb;
    denom = fminf(fmaxf(denom, cmin), cmax);
    const float inv = 1.0f / denom;
    for (int64_t i0 = lane_id; i0 < ne0; i0 += WARP_SIZE) {
        float val = x_row[i0];
        if (w_row != nullptr) {
            val *= *(const float *) (w_row + (size_t) (i0 % w_ne0) * w_nb0);
        }
        y_row[i0] = val * inv;
    }
}

bool ggml_cuda_op_l2_clip(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * x,
        const ggml_tensor         * mul_w,
        float                       sc,
        float                       sb,
        float                       cmin,
        float                       cmax,
        ggml_tensor               * dst) {
    if (!x || !dst || x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(x) || !ggml_is_contiguous(dst) || !ggml_are_same_shape(x, dst)) {
        return false;
    }
    if (mul_w != nullptr) {
        if (mul_w->type != GGML_TYPE_F32 || !ggml_can_repeat(mul_w, x)) {
            return false;
        }
    }
    const int64_t ne0    = x->ne[0];
    const int64_t n_rows = x->ne[1] * x->ne[2] * x->ne[3];
    if (ne0 <= 0 || n_rows <= 0) {
        return false;
    }
    constexpr int block_size = 256;
    constexpr int rows_per_block = block_size / WARP_SIZE;
    const int64_t grid = (n_rows + rows_per_block - 1) / rows_per_block;
    k_l2_clip_f32<<<(unsigned int) grid, block_size, 0, ctx.stream()>>>(
        (const float *) x->data,
        mul_w ? (const char *) mul_w->data : nullptr,
        (float *) dst->data,
        ne0, x->ne[1], x->ne[2], n_rows,
        mul_w ? mul_w->ne[0] : 1,
        mul_w ? mul_w->ne[1] : 1,
        mul_w ? mul_w->ne[2] : 1,
        mul_w ? mul_w->ne[3] : 1,
        mul_w ? mul_w->nb[0] : 0,
        mul_w ? mul_w->nb[1] : 0,
        mul_w ? mul_w->nb[2] : 0,
        mul_w ? mul_w->nb[3] : 0,
        sc, sb, cmin, cmax);
    CUDA_CHECK(cudaGetLastError());
    return true;
}


static __global__ void k_dual_rms_norm_concat0_f32(
        const float * __restrict__ a,
        const float * __restrict__ b,
        float       * __restrict__ dst,
        const int64_t da,
        const int64_t db,
        const float   eps_a,
        const float   eps_b) {
    const int64_t row = blockIdx.y;
    const bool    is_b = (blockIdx.x != 0);
    const int64_t D    = is_b ? db : da;
    const float   eps  = is_b ? eps_b : eps_a;
    const float * src  = is_b ? (b + row * db) : (a + row * da);
    float       * out  = dst + row * (da + db) + (is_b ? da : 0);

    const int tid = threadIdx.x;
    float sum = 0.0f;
    if ((D & 3) == 0 && ((((uintptr_t) src) & 15u) == 0u) && ((((uintptr_t) out) & 15u) == 0u)) {
        const int64_t d4 = D >> 2;
        const float4 * s4 = (const float4 *) src;
        for (int64_t i = tid; i < d4; i += blockDim.x) {
            const float4 v = s4[i];
            sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (int64_t i = tid; i < D; i += blockDim.x) {
            const float v = src[i];
            sum = fmaf(v, v, sum);
        }
    }

    sum = warp_reduce_sum(sum);
    __shared__ float s_sum[TQ_NWARPS];
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    if (lane_id == 0) {
        s_sum[warp_id] = sum;
    }
    __syncthreads();
    float total = 0.0f;
    if (tid < TQ_NWARPS) {
        total = s_sum[tid];
    }
    total = warp_reduce_sum(total);
    if (tid == 0) {
        s_sum[0] = rsqrtf(total / (float) D + eps);
    }
    __syncthreads();
    const float scale = s_sum[0];

    if ((D & 3) == 0 && ((((uintptr_t) src) & 15u) == 0u) && ((((uintptr_t) out) & 15u) == 0u)) {
        const int64_t d4 = D >> 2;
        const float4 * s4 = (const float4 *) src;
        float4       * o4 = (float4       *) out;
        for (int64_t i = tid; i < d4; i += blockDim.x) {
            const float4 v = s4[i];
            o4[i] = make_float4(v.x * scale, v.y * scale, v.z * scale, v.w * scale);
        }
    } else {
        for (int64_t i = tid; i < D; i += blockDim.x) {
            out[i] = src[i] * scale;
        }
    }
}

bool ggml_cuda_op_dual_rms_norm_concat0(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * a,
        float                       eps_a,
        const ggml_tensor         * b,
        float                       eps_b,
        ggml_tensor               * dst) {
    if (!a || !b || !dst ||
        a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(a) || !ggml_is_contiguous(b) || !ggml_is_contiguous(dst) ||
        a->ne[1] != b->ne[1] || a->ne[2] != b->ne[2] || a->ne[3] != b->ne[3] ||
        dst->ne[0] != a->ne[0] + b->ne[0] || dst->ne[1] != a->ne[1] ||
        dst->ne[2] != a->ne[2] || dst->ne[3] != a->ne[3]) {
        return false;
    }
    const int64_t n_rows = a->ne[1] * a->ne[2] * a->ne[3];
    if (a->ne[0] <= 0 || b->ne[0] <= 0 || n_rows <= 0 || n_rows > 65535) {
        return false;
    }
    const dim3 grid(2u, (unsigned int) n_rows, 1u);
    k_dual_rms_norm_concat0_f32<<<grid, TQ_BLOCK_SIZE, 0, ctx.stream()>>>(
        (const float *) a->data,
        (const float *) b->data,
        (float *) dst->data,
        a->ne[0], b->ne[0], eps_a, eps_b);
    CUDA_CHECK(cudaGetLastError());
    return true;
}


static __global__ void k_inkling_msg_gate_f32(
        const float * __restrict__ h,
        const float * __restrict__ msg,
        const float * __restrict__ fg_raw,
        const float * __restrict__ mg_raw,
        float       * __restrict__ dst,
        const int64_t n) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    const float hv = h[idx];
    const float mv = msg[idx];
    const float fg = tanhf(fg_raw[idx]);
    const float mg = tanhf(mg_raw[idx]);
    dst[idx] = (hv - fg * hv) + mg * mv;
}

static __global__ void k_inkling_msg_gate_f32_vec4(
        const float4 * __restrict__ h,
        const float4 * __restrict__ msg,
        const float4 * __restrict__ fg_raw,
        const float4 * __restrict__ mg_raw,
        float4       * __restrict__ dst,
        const int64_t n4) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n4) {
        return;
    }
    const float4 hv = h[idx];
    const float4 mv = msg[idx];
    const float4 fg = fg_raw[idx];
    const float4 mg = mg_raw[idx];
    dst[idx] = make_float4(
        (hv.x - tanhf(fg.x) * hv.x) + tanhf(mg.x) * mv.x,
        (hv.y - tanhf(fg.y) * hv.y) + tanhf(mg.y) * mv.y,
        (hv.z - tanhf(fg.z) * hv.z) + tanhf(mg.z) * mv.z,
        (hv.w - tanhf(fg.w) * hv.w) + tanhf(mg.w) * mv.w);
}

bool ggml_cuda_op_inkling_msg_gate(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * h,
        const ggml_tensor         * msg,
        const ggml_tensor         * fg_raw,
        const ggml_tensor         * mg_raw,
        ggml_tensor               * dst) {
    if (!h || !msg || !fg_raw || !mg_raw || !dst ||
        h->type != GGML_TYPE_F32 || msg->type != GGML_TYPE_F32 ||
        fg_raw->type != GGML_TYPE_F32 || mg_raw->type != GGML_TYPE_F32 ||
        dst->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(h) || !ggml_is_contiguous(msg) ||
        !ggml_is_contiguous(fg_raw) || !ggml_is_contiguous(mg_raw) ||
        !ggml_is_contiguous(dst) ||
        !ggml_are_same_shape(h, dst) || !ggml_are_same_shape(msg, dst) ||
        !ggml_are_same_shape(fg_raw, dst) || !ggml_are_same_shape(mg_raw, dst)) {
        return false;
    }
    const int64_t n = ggml_nelements(dst);
    if (n <= 0) {
        return false;
    }
    const bool aligned4 = ((n & 3) == 0) &&
        ((((uintptr_t) h->data) & 15u) == 0u) &&
        ((((uintptr_t) msg->data) & 15u) == 0u) &&
        ((((uintptr_t) fg_raw->data) & 15u) == 0u) &&
        ((((uintptr_t) mg_raw->data) & 15u) == 0u) &&
        ((((uintptr_t) dst->data) & 15u) == 0u);
    if (aligned4) {
        const int64_t n4   = n >> 2;
        const int     blk  = 256;
        const int64_t grid = (n4 + blk - 1) / blk;
        k_inkling_msg_gate_f32_vec4<<<(unsigned int) grid, blk, 0, ctx.stream()>>>(
            (const float4 *) h->data,
            (const float4 *) msg->data,
            (const float4 *) fg_raw->data,
            (const float4 *) mg_raw->data,
            (float4       *) dst->data,
            n4);
    } else {
        const int     blk  = 256;
        const int64_t grid = (n + blk - 1) / blk;
        k_inkling_msg_gate_f32<<<(unsigned int) grid, blk, 0, ctx.stream()>>>(
            (const float *) h->data,
            (const float *) msg->data,
            (const float *) fg_raw->data,
            (const float *) mg_raw->data,
            (float       *) dst->data,
            n);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}


static __global__ void k_inkling_static_sconv_bs1_k4_f32(
        const char  * __restrict__ conv_prev,
        const float * __restrict__ x,
        const char  * __restrict__ conv_w,
        const float * __restrict__ add_res,
        char        * __restrict__ dst_slice,
        float       * __restrict__ dst_out,
        const int64_t C,
        const int64_t n_seqs,
        const size_t  prev_nb1,
        const size_t  prev_nb2,
        const size_t  w_nb1,
        const size_t  dst_s_nb1,
        const size_t  dst_s_nb2,
        const float   res_scale) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C * n_seqs) {
        return;
    }
    const int64_t seq = idx / C;
    const int64_t c   = idx - seq * C;

    const float * p  = (const float *) (conv_prev + (size_t) c * prev_nb1 + (size_t) seq * prev_nb2);
    const float   p0 = p[0];
    const float   p1 = p[1];
    const float   p2 = p[2];
    const float   xc = x[idx];

    const float * w  = (const float *) (conv_w + (size_t) c * w_nb1);
    const float   w0 = w[0];
    const float   w1 = w[1];
    const float   w2 = w[2];
    const float   w3 = w[3];

    float * ds = (float *) (dst_slice + (size_t) c * dst_s_nb1 + (size_t) seq * dst_s_nb2);
    ds[0] = p1;
    ds[1] = p2;
    ds[2] = xc;

    const float conv = fmaf(p0, w0, fmaf(p1, w1, fmaf(p2, w2, xc * w3)));
    const float val  = (conv + xc) * res_scale;
    dst_out[idx] = add_res ? (val + add_res[idx]) : val;
}

static __global__ void k_inkling_static_sconv_gen_f32(
        const char  * __restrict__ conv_prev,
        const float * __restrict__ x,
        const char  * __restrict__ conv_w,
        const float * __restrict__ add_res,
        char        * __restrict__ dst_slice,
        float       * __restrict__ dst_out,
        char        * __restrict__ snap_base,
        const int64_t C,
        const int64_t n_seq_tokens,
        const int64_t n_seqs,
        const int     d_conv,
        const size_t  prev_nb1,
        const size_t  prev_nb2,
        const size_t  w_nb1,
        const size_t  dst_s_nb1,
        const size_t  dst_s_nb2,
        const size_t  snap_row_stride,
        const size_t  snap_c_stride,
        const float   res_scale) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C * n_seqs) {
        return;
    }
    const int64_t seq = idx / C;
    const int64_t c   = idx - seq * C;

    const float * p = (const float *) (conv_prev + (size_t) c * prev_nb1 + (size_t) seq * prev_nb2);
    const float * w = (const float *) (conv_w + (size_t) c * w_nb1);

    float win[8];
    float wk[9];
    for (int k = 0; k < d_conv; ++k) {
        win[k] = p[k];
        wk[k]  = w[k];
    }
    wk[d_conv] = w[d_conv];

    const int64_t tok_base = seq * n_seq_tokens;
    for (int64_t t = 0; t < n_seq_tokens; ++t) {
        const int64_t off = (tok_base + t) * C + c;
        const float   xt  = x[off];
        float dot = xt * wk[d_conv];
        for (int k = 0; k < d_conv; ++k) {
            dot = fmaf(win[k], wk[k], dot);
        }
        const float val = (dot + xt) * res_scale;
        dst_out[off] = add_res ? (val + add_res[off]) : val;
        for (int k = 0; k + 1 < d_conv; ++k) {
            win[k] = win[k + 1];
        }
        win[d_conv - 1] = xt;
        if (snap_base != nullptr && t + 1 < n_seq_tokens) {
            float * sp = (float *) (snap_base + (size_t) t * snap_row_stride + (size_t) c * snap_c_stride);
            for (int k = 0; k < d_conv; ++k) {
                sp[k] = win[k];
            }
        }
    }

    float * ds = (float *) (dst_slice + (size_t) c * dst_s_nb1 + (size_t) seq * dst_s_nb2);
    for (int k = 0; k < d_conv; ++k) {
        ds[k] = win[k];
    }
}

bool ggml_cuda_op_inkling_static_sconv(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * conv_prev,
        const ggml_tensor         * x,
        const ggml_tensor         * conv_w,
        float                       res_scale,
        ggml_tensor               * dst_slice,
        ggml_tensor               * dst_out,
        ggml_tensor               * snap_dst0,
        size_t                      snap_row_stride,
        const ggml_tensor         * add_res) {
    if (!conv_prev || !x || !conv_w || !dst_slice || !dst_out ||
        conv_prev->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 ||
        conv_w->type != GGML_TYPE_F32 || dst_slice->type != GGML_TYPE_F32 ||
        dst_out->type != GGML_TYPE_F32 ||
        conv_prev->nb[0] != sizeof(float) || conv_w->nb[0] != sizeof(float) ||
        dst_slice->nb[0] != sizeof(float) ||
        !ggml_is_contiguous(x) || !ggml_is_contiguous(dst_out) ||
        !ggml_are_same_shape(x, dst_out)) {
        return false;
    }
    if (add_res != nullptr &&
        (add_res->type != GGML_TYPE_F32 || !ggml_is_contiguous(add_res) || !ggml_are_same_shape(add_res, dst_out))) {
        return false;
    }
    const int64_t d_conv = conv_prev->ne[0];
    const int64_t C      = conv_prev->ne[1];
    const int64_t n_seqs = conv_prev->ne[2];
    if (d_conv < 1 || d_conv > 8 || C <= 0 || n_seqs <= 0 ||
        conv_prev->ne[3] != 1 ||
        conv_w->ne[0] != d_conv + 1 || conv_w->ne[1] != C || conv_w->ne[2] != 1 || conv_w->ne[3] != 1 ||
        dst_slice->ne[0] != d_conv || dst_slice->ne[1] != C || dst_slice->ne[2] != n_seqs || dst_slice->ne[3] != 1 ||
        x->ne[0] != C || x->ne[2] != 1 || x->ne[3] != 1 || x->ne[1] <= 0 || (x->ne[1] % n_seqs) != 0) {
        return false;
    }
    if (snap_dst0 != nullptr &&
        (n_seqs != 1 || snap_dst0->type != GGML_TYPE_F32 || snap_dst0->nb[0] != sizeof(float) ||
         snap_dst0->ne[0] != d_conv || snap_dst0->ne[1] != C)) {
        return false;
    }
    const int64_t n_seq_tokens = x->ne[1] / n_seqs;
    const int64_t total        = C * n_seqs;
    const int     blk          = 256;
    const int64_t grid         = (total + blk - 1) / blk;
    const float * add_res_d    = add_res ? (const float *) add_res->data : nullptr;
    if (n_seq_tokens == 1 && d_conv == 3 && snap_dst0 == nullptr) {
        k_inkling_static_sconv_bs1_k4_f32<<<(unsigned int) grid, blk, 0, ctx.stream()>>>(
            (const char  *) conv_prev->data,
            (const float *) x->data,
            (const char  *) conv_w->data,
            add_res_d,
            (char        *) dst_slice->data,
            (float       *) dst_out->data,
            C, n_seqs,
            conv_prev->nb[1], conv_prev->nb[2],
            conv_w->nb[1],
            dst_slice->nb[1], dst_slice->nb[2],
            res_scale);
    } else {
        k_inkling_static_sconv_gen_f32<<<(unsigned int) grid, blk, 0, ctx.stream()>>>(
            (const char  *) conv_prev->data,
            (const float *) x->data,
            (const char  *) conv_w->data,
            add_res_d,
            (char        *) dst_slice->data,
            (float       *) dst_out->data,
            snap_dst0 ? (char *) snap_dst0->data : nullptr,
            C, n_seq_tokens, n_seqs, (int) d_conv,
            conv_prev->nb[1], conv_prev->nb[2],
            conv_w->nb[1],
            dst_slice->nb[1], dst_slice->nb[2],
            snap_row_stride,
            snap_dst0 ? snap_dst0->nb[1] : 0,
            res_scale);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}


static __global__ void k_inkling_dynamic_sconv_f32(
        const char  * __restrict__ conv_prev,
        const float * __restrict__ x,
        const char  * __restrict__ static_w,
        const float * __restrict__ dyn_w,
        char        * __restrict__ dst_slice,
        float       * __restrict__ dst_out,
        char        * __restrict__ snap_base,
        const int64_t nh_kv,
        const int64_t hd,
        const int64_t C,
        const int64_t n_seq_tokens,
        const int64_t n_seqs,
        const int     d_conv,
        const size_t  prev_nb1,
        const size_t  prev_nb2,
        const size_t  sw_nb1,
        const size_t  dst_s_nb1,
        const size_t  dst_s_nb2,
        const size_t  snap_row_stride,
        const size_t  snap_c_stride,
        const float   res_scale) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C * n_seqs) {
        return;
    }
    const int64_t seq = idx / C;
    const int64_t c   = idx - seq * C;
    const int64_t h   = c / hd;
    const int     sconv_k = d_conv + 1;

    const float * p = (const float *) (conv_prev + (size_t) c * prev_nb1 + (size_t) seq * prev_nb2);
    float win[8];
    float ws[9];
    for (int k = 0; k < d_conv; ++k) {
        win[k] = p[k];
    }
    for (int lag = 0; lag < sconv_k; ++lag) {
        ws[lag] = ((const float *) (static_w + (size_t) lag * sw_nb1))[c];
    }

    const int64_t tok_base = seq * n_seq_tokens;
    for (int64_t t = 0; t < n_seq_tokens; ++t) {
        const int64_t tok = tok_base + t;
        const int64_t off = tok * C + c;
        const float   xt  = x[off];
        const float * dw  = dyn_w + (tok * nh_kv + h) * sconv_k;
        float dot = xt * (ws[0] + dw[0]);
        for (int lag = 1; lag < sconv_k; ++lag) {
            dot = fmaf(win[d_conv - lag], ws[lag] + dw[lag], dot);
        }
        dst_out[off] = (dot + xt) * res_scale;
        for (int k = 0; k + 1 < d_conv; ++k) {
            win[k] = win[k + 1];
        }
        win[d_conv - 1] = xt;
        if (snap_base != nullptr && t + 1 < n_seq_tokens) {
            float * sp = (float *) (snap_base + (size_t) t * snap_row_stride + (size_t) c * snap_c_stride);
            for (int k = 0; k < d_conv; ++k) {
                sp[k] = win[k];
            }
        }
    }

    float * ds = (float *) (dst_slice + (size_t) c * dst_s_nb1 + (size_t) seq * dst_s_nb2);
    for (int k = 0; k < d_conv; ++k) {
        ds[k] = win[k];
    }
}

bool ggml_cuda_op_inkling_dynamic_sconv(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * conv_prev,
        const ggml_tensor         * x,
        const ggml_tensor         * static_w,
        const ggml_tensor         * dyn_w,
        int64_t                     nh_kv,
        int64_t                     hd,
        float                       res_scale,
        ggml_tensor               * dst_slice,
        ggml_tensor               * dst_out,
        ggml_tensor               * snap_dst0,
        size_t                      snap_row_stride) {
    if (!conv_prev || !x || !static_w || !dyn_w || !dst_slice || !dst_out ||
        conv_prev->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 ||
        static_w->type != GGML_TYPE_F32 || dyn_w->type != GGML_TYPE_F32 ||
        dst_slice->type != GGML_TYPE_F32 || dst_out->type != GGML_TYPE_F32 ||
        conv_prev->nb[0] != sizeof(float) || static_w->nb[0] != sizeof(float) ||
        dst_slice->nb[0] != sizeof(float) ||
        !ggml_is_contiguous(x) || !ggml_is_contiguous(dyn_w) || !ggml_is_contiguous(dst_out) ||
        !ggml_are_same_shape(x, dst_out)) {
        return false;
    }
    const int64_t d_conv  = conv_prev->ne[0];
    const int64_t C       = conv_prev->ne[1];
    const int64_t n_seqs  = conv_prev->ne[2];
    const int64_t sconv_k = d_conv + 1;
    if (d_conv < 1 || d_conv > 8 || nh_kv <= 0 || hd <= 0 || C != nh_kv * hd || n_seqs <= 0 ||
        conv_prev->ne[3] != 1 ||
        static_w->ne[0] != C || static_w->ne[1] != sconv_k || static_w->ne[2] != 1 || static_w->ne[3] != 1 ||
        dst_slice->ne[0] != d_conv || dst_slice->ne[1] != C || dst_slice->ne[2] != n_seqs || dst_slice->ne[3] != 1 ||
        x->ne[0] != C || x->ne[2] != 1 || x->ne[3] != 1 || x->ne[1] <= 0 || (x->ne[1] % n_seqs) != 0 ||
        dyn_w->ne[0] != sconv_k || dyn_w->ne[1] != nh_kv || dyn_w->ne[2] != x->ne[1] || dyn_w->ne[3] != 1) {
        return false;
    }
    if (snap_dst0 != nullptr &&
        (n_seqs != 1 || snap_dst0->type != GGML_TYPE_F32 || snap_dst0->nb[0] != sizeof(float) ||
         snap_dst0->ne[0] != d_conv || snap_dst0->ne[1] != C)) {
        return false;
    }
    const int64_t n_seq_tokens = x->ne[1] / n_seqs;
    const int64_t total        = C * n_seqs;
    const int     blk          = 256;
    const int64_t grid         = (total + blk - 1) / blk;
    k_inkling_dynamic_sconv_f32<<<(unsigned int) grid, blk, 0, ctx.stream()>>>(
        (const char  *) conv_prev->data,
        (const float *) x->data,
        (const char  *) static_w->data,
        (const float *) dyn_w->data,
        (char        *) dst_slice->data,
        (float       *) dst_out->data,
        snap_dst0 ? (char *) snap_dst0->data : nullptr,
        nh_kv, hd, C, n_seq_tokens, n_seqs, (int) d_conv,
        conv_prev->nb[1], conv_prev->nb[2],
        static_w->nb[1],
        dst_slice->nb[1], dst_slice->nb[2],
        snap_row_stride,
        snap_dst0 ? snap_dst0->nb[1] : 0,
        res_scale);
    CUDA_CHECK(cudaGetLastError());
    return true;
}



template <int BLOCK_SIZE>
static __global__ void k_inkling_relpos_sink_softmax_f32(
        const float   * __restrict__ kq_raw,
        const float   * __restrict__ rel_logits,
        const int32_t * __restrict__ rel_idx,
        const float   * __restrict__ rel_valid,
        const char    * __restrict__ kq_mask,
        const float   * __restrict__ sink_raw,
        float         * __restrict__ probs,
        const int64_t n_kv,
        const int64_t n_tps,
        const int64_t nh,
        const int64_t rel_ext,
        const int64_t m_ne0,
        const int64_t m_ne1,
        const int64_t m_ne2,
        const int64_t m_ne3,
        const size_t  m_nb0,
        const size_t  m_nb1,
        const size_t  m_nb2,
        const size_t  m_nb3,
        const bool    mask_f16,
        const float   kq_scale) {
    constexpr int NWARPS = BLOCK_SIZE / WARP_SIZE;
    const int tid     = threadIdx.x;
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;

    const int64_t row    = blockIdx.x;
    const int64_t t      = row % n_tps;
    const int64_t r1     = row / n_tps;
    const int64_t h      = r1 % nh;
    const int64_t stream = r1 / nh;
    const int64_t tok    = stream * n_tps + t;

    const float   * kq_row  = kq_raw     + row * n_kv;
    float         * p_row   = probs      + row * n_kv;
    const int32_t * ridx    = rel_idx    + tok * n_kv;
    const float   * rval    = rel_valid  + tok * n_kv;
    const float   * rlog    = rel_logits + (tok * nh + h) * rel_ext;
    const char    * m_row   = kq_mask    + (size_t) (t % m_ne1) * m_nb1
                                         + (size_t) (h % m_ne2) * m_nb2
                                         + (size_t) (stream % m_ne3) * m_nb3;
    const float sink_val = sink_raw[tok * nh + h];

    __shared__ float s_red[NWARPS];
    __shared__ float s_max;
    __shared__ float s_inv;

    auto load_score = [&](int64_t j) -> float {
        const float rv = rval[j];
        const float pb = (rv != 0.0f) ? (rlog[ridx[j]] * rv) : 0.0f;
        const int64_t mj = j % m_ne0;
        const float mv = mask_f16
                ? __half2float(*(const half *) (m_row + (size_t) mj * m_nb0))
                : *(const float *) (m_row + (size_t) mj * m_nb0);
        return kq_row[j] * kq_scale + pb + mv;
    };

    // Fast 1-pass register path for n_kv <= 4 * BLOCK_SIZE (covers up to 1024 KV tokens without re-reading!)
    if (n_kv <= 4 * BLOCK_SIZE) {
        float regs[4];
        float local_max = (tid == 0) ? sink_val : -INFINITY;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int64_t j = (int64_t) k * BLOCK_SIZE + tid;
            if (j < n_kv) {
                const float s = load_score(j);
                regs[k] = s;
                local_max = fmaxf(local_max, s);
            }
        }
        float wmax = warp_reduce_max(local_max);
        if (lane_id == 0) {
            s_red[warp_id] = wmax;
        }
        __syncthreads();
        if (warp_id == 0) {
            float bmax = (tid < NWARPS) ? s_red[tid] : -INFINITY;
            bmax = warp_reduce_max(bmax);
            if (tid == 0) {
                s_max = bmax;
            }
        }
        __syncthreads();
        const float max_val = s_max;

        float local_sum = (tid == 0) ? expf(sink_val - max_val) : 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int64_t j = (int64_t) k * BLOCK_SIZE + tid;
            if (j < n_kv) {
                const float e = expf(regs[k] - max_val);
                regs[k] = e;
                local_sum += e;
            }
        }
        float wsum = warp_reduce_sum(local_sum);
        if (lane_id == 0) {
            s_red[warp_id] = wsum;
        }
        __syncthreads();
        if (warp_id == 0) {
            float bsum = (tid < NWARPS) ? s_red[tid] : 0.0f;
            bsum = warp_reduce_sum(bsum);
            if (tid == 0) {
                s_inv = 1.0f / bsum;
            }
        }
        __syncthreads();
        const float inv_sum = s_inv;

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int64_t j = (int64_t) k * BLOCK_SIZE + tid;
            if (j < n_kv) {
                p_row[j] = regs[k] * inv_sum;
            }
        }
        return;
    }

    // General long-context path (n_kv > 1024): Pass 1 max, Pass 2 exp & sum, Pass 3 normalize.
    float local_max = (tid == 0) ? sink_val : -INFINITY;
    for (int64_t j = tid; j < n_kv; j += BLOCK_SIZE) {
        local_max = fmaxf(local_max, load_score(j));
    }
    float wmax = warp_reduce_max(local_max);
    if (lane_id == 0) {
        s_red[warp_id] = wmax;
    }
    __syncthreads();
    if (warp_id == 0) {
        float bmax = (tid < NWARPS) ? s_red[tid] : -INFINITY;
        bmax = warp_reduce_max(bmax);
        if (tid == 0) {
            s_max = bmax;
        }
    }
    __syncthreads();
    const float max_val = s_max;

    float local_sum = (tid == 0) ? expf(sink_val - max_val) : 0.0f;
    for (int64_t j = tid; j < n_kv; j += BLOCK_SIZE) {
        const float e = expf(load_score(j) - max_val);
        p_row[j] = e;
        local_sum += e;
    }
    float wsum = warp_reduce_sum(local_sum);
    if (lane_id == 0) {
        s_red[warp_id] = wsum;
    }
    __syncthreads();
    if (warp_id == 0) {
        float bsum = (tid < NWARPS) ? s_red[tid] : 0.0f;
        bsum = warp_reduce_sum(bsum);
        if (tid == 0) {
            s_inv = 1.0f / bsum;
        }
    }
    __syncthreads();
    const float inv_sum = s_inv;

    for (int64_t j = tid; j < n_kv; j += BLOCK_SIZE) {
        p_row[j] *= inv_sum;
    }
}

bool ggml_cuda_op_inkling_relpos_sink_softmax(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * kq_raw,
        float                       kq_scale,
        const ggml_tensor         * rel_logits,
        const ggml_tensor         * rel_idx,
        const ggml_tensor         * rel_valid,
        const ggml_tensor         * kq_mask,
        const ggml_tensor         * sink_raw,
        ggml_tensor               * probs) {
    if (!kq_raw || !rel_logits || !rel_idx || !rel_valid || !kq_mask || !sink_raw || !probs ||
        kq_raw->type != GGML_TYPE_F32 || rel_logits->type != GGML_TYPE_F32 ||
        rel_idx->type != GGML_TYPE_I32 || rel_valid->type != GGML_TYPE_F32 ||
        (kq_mask->type != GGML_TYPE_F32 && kq_mask->type != GGML_TYPE_F16) ||
        sink_raw->type != GGML_TYPE_F32 || probs->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(kq_raw) || !ggml_is_contiguous(rel_logits) ||
        !ggml_is_contiguous(rel_idx) || !ggml_is_contiguous(rel_valid) ||
        !ggml_is_contiguous(sink_raw) || !ggml_is_contiguous(probs) ||
        !ggml_are_same_shape(kq_raw, probs) || !ggml_can_repeat(kq_mask, kq_raw)) {
        return false;
    }
    const int64_t n_kv     = kq_raw->ne[0];
    const int64_t n_tps    = kq_raw->ne[1];
    const int64_t nh       = kq_raw->ne[2];
    const int64_t n_stream = kq_raw->ne[3];
    const int64_t n_tokens = n_tps * n_stream;
    const int64_t rel_ext  = rel_logits->ne[0];
    if (n_kv <= 0 || n_tps <= 0 || nh <= 0 || n_stream <= 0 || rel_ext <= 0 ||
        rel_logits->ne[1] != nh || rel_logits->ne[2] != n_tokens || rel_logits->ne[3] != 1 ||
        rel_idx->ne[0] != n_kv || rel_idx->ne[1] != n_tokens || rel_idx->ne[2] != 1 || rel_idx->ne[3] != 1 ||
        ggml_nelements(rel_valid) != n_kv * n_tokens ||
        sink_raw->ne[0] != nh || sink_raw->ne[1] != n_tokens || sink_raw->ne[2] != 1 || sink_raw->ne[3] != 1) {
        return false;
    }
    const int64_t n_rows = n_tps * nh * n_stream;
    if (n_rows <= 0 || n_rows > 65535) {
        return false;
    }
    const bool need_stage =
        (zaya_tensors_overlap(probs, kq_raw) && probs->data != kq_raw->data) ||
        zaya_tensors_overlap(probs, rel_logits) ||
        zaya_tensors_overlap(probs, rel_idx) ||
        zaya_tensors_overlap(probs, rel_valid) ||
        zaya_tensors_overlap(probs, kq_mask) ||
        zaya_tensors_overlap(probs, sink_raw);
    const size_t n_el = (size_t) n_rows * (size_t) n_kv;
    ggml_cuda_pool_alloc<float> staged_probs(ctx.pool(), need_stage ? n_el : 0u);
    float * out_ptr = need_stage ? staged_probs.ptr : (float *) probs->data;
    if (n_kv <= 128) {
        k_inkling_relpos_sink_softmax_f32<64><<<(unsigned int) n_rows, 64, 0, ctx.stream()>>>(
            (const float   *) kq_raw->data,
            (const float   *) rel_logits->data,
            (const int32_t *) rel_idx->data,
            (const float   *) rel_valid->data,
            (const char    *) kq_mask->data,
            (const float   *) sink_raw->data,
            out_ptr,
            n_kv, n_tps, nh, rel_ext,
            kq_mask->ne[0], kq_mask->ne[1], kq_mask->ne[2], kq_mask->ne[3],
            kq_mask->nb[0], kq_mask->nb[1], kq_mask->nb[2], kq_mask->nb[3],
            kq_mask->type == GGML_TYPE_F16,
            kq_scale);
    } else {
        k_inkling_relpos_sink_softmax_f32<256><<<(unsigned int) n_rows, 256, 0, ctx.stream()>>>(
            (const float   *) kq_raw->data,
            (const float   *) rel_logits->data,
            (const int32_t *) rel_idx->data,
            (const float   *) rel_valid->data,
            (const char    *) kq_mask->data,
            (const float   *) sink_raw->data,
            out_ptr,
            n_kv, n_tps, nh, rel_ext,
            kq_mask->ne[0], kq_mask->ne[1], kq_mask->ne[2], kq_mask->ne[3],
            kq_mask->nb[0], kq_mask->nb[1], kq_mask->nb[2], kq_mask->nb[3],
            kq_mask->type == GGML_TYPE_F16,
            kq_scale);
    }
    if (need_stage) {
        CUDA_CHECK(cudaMemcpyAsync(probs->data, out_ptr, n_el * sizeof(float), cudaMemcpyDeviceToDevice, ctx.stream()));
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// ------------------------------------------------------------------------------------------------
// Fused Inkling BlockAttentionResidual / MessageAttentionResidual:
//   p_norm = rms_norm(partial, eps)
//   stacked = concat(blocks_norm, p_norm, dim=1)       // [n_embd, B + 1, n_tokens]
//   w = softmax(scale * (query_w^T @ stacked), dim=0)  // [B + 1, n_q, n_tokens]
//   dst = stacked @ w                                  // [n_embd, n_q, n_tokens]
// ------------------------------------------------------------------------------------------------

static constexpr int INKLING_ATTN_RES_MAX_BLOCKS = 64;
static constexpr int INKLING_ATTN_RES_Q_TILE     = 4;

template <int BLOCK_SIZE>
static __global__ void k_inkling_attn_res_f32(
        const float * __restrict__ blocks_norm,
        const float * __restrict__ partial,
        const float * __restrict__ query_w,
        const float * __restrict__ norm_w,
        float       * __restrict__ dst,
        const int64_t n_embd,
        const int64_t n_blocks,
        const int64_t n_q,
        const float   eps,
        const float   scale,
        const float   norm_eps) {
    extern __shared__ float s_pnorm[];
    constexpr int NWARPS = BLOCK_SIZE / WARP_SIZE;
    __shared__ float s_red[NWARPS * INKLING_ATTN_RES_Q_TILE];
    __shared__ float s_w[INKLING_ATTN_RES_Q_TILE][INKLING_ATTN_RES_MAX_BLOCKS];
    __shared__ float s_inv_rms;

    const int     tid     = (int) threadIdx.x;
    const int     warp_id = tid / WARP_SIZE;
    const int     lane_id = tid % WARP_SIZE;
    const int64_t q0      = (int64_t) blockIdx.x * INKLING_ATTN_RES_Q_TILE;
    const int     q_cnt   = (int) ((n_q - q0 < INKLING_ATTN_RES_Q_TILE) ? (n_q - q0) : INKLING_ATTN_RES_Q_TILE);
    const int64_t t       = (int64_t) blockIdx.y;
    const int     total_b = (int) n_blocks + 1;

    const float * p_row = partial + (size_t) t * (size_t) n_embd;
    const bool    vec4  = ((n_embd & 3) == 0) &&
                          ((((uintptr_t) partial) & 15u) == 0u) &&
                          ((((uintptr_t) query_w) & 15u) == 0u) &&
                          ((((uintptr_t) dst)     & 15u) == 0u) &&
                          (blocks_norm == nullptr || ((((uintptr_t) blocks_norm) & 15u) == 0u));

    // Step 1: RMSNorm(partial[:, t]) -> s_pnorm[0..n_embd-1]
    float sq = 0.0f;
    if (vec4) {
        const float4 * p4 = (const float4 *) p_row;
        const int64_t  n4 = n_embd >> 2;
        for (int64_t i = tid; i < n4; i += BLOCK_SIZE) {
            const float4 v = p4[i];
            sq = fmaf(v.x, v.x, sq);
            sq = fmaf(v.y, v.y, sq);
            sq = fmaf(v.z, v.z, sq);
            sq = fmaf(v.w, v.w, sq);
        }
    } else {
        for (int64_t i = tid; i < n_embd; i += BLOCK_SIZE) {
            const float v = p_row[i];
            sq = fmaf(v, v, sq);
        }
    }
    sq = warp_reduce_sum(sq);
    if (lane_id == 0) {
        s_red[warp_id] = sq;
    }
    __syncthreads();
    if (warp_id == 0) {
        float bsq = (tid < NWARPS) ? s_red[tid] : 0.0f;
        bsq = warp_reduce_sum(bsq);
        if (tid == 0) {
            s_inv_rms = rsqrtf(bsq / (float) n_embd + eps);
        }
    }
    __syncthreads();
    const float inv_rms = s_inv_rms;

    if (vec4) {
        const float4 * p4  = (const float4 *) p_row;
        float4       * sp4 = (float4 *) s_pnorm;
        const int64_t  n4  = n_embd >> 2;
        for (int64_t i = tid; i < n4; i += BLOCK_SIZE) {
            const float4 v = p4[i];
            sp4[i] = make_float4(v.x * inv_rms, v.y * inv_rms, v.z * inv_rms, v.w * inv_rms);
        }
    } else {
        for (int64_t i = tid; i < n_embd; i += BLOCK_SIZE) {
            s_pnorm[i] = p_row[i] * inv_rms;
        }
    }
    __syncthreads();

    // Step 2: Score every block b in [0, total_b) against q_cnt queries simultaneously
    const float * b_base = (blocks_norm != nullptr) ? (blocks_norm + (size_t) t * (size_t) n_blocks * (size_t) n_embd) : nullptr;
    const float * q_ptrs[INKLING_ATTN_RES_Q_TILE];
    #pragma unroll
    for (int ql = 0; ql < INKLING_ATTN_RES_Q_TILE; ++ql) {
        q_ptrs[ql] = (ql < q_cnt) ? (query_w + (size_t) (q0 + ql) * (size_t) n_embd) : nullptr;
    }

    for (int b = 0; b < total_b; ++b) {
        const float * vb = (b < (int) n_blocks) ? (b_base + (size_t) b * (size_t) n_embd) : s_pnorm;
        float dot[INKLING_ATTN_RES_Q_TILE] = { 0.0f, 0.0f, 0.0f, 0.0f };
        if (vec4) {
            const float4 * vb4 = (const float4 *) vb;
            const int64_t  n4  = n_embd >> 2;
            for (int64_t i = tid; i < n4; i += BLOCK_SIZE) {
                const float4 vv = vb4[i];
                #pragma unroll
                for (int ql = 0; ql < INKLING_ATTN_RES_Q_TILE; ++ql) {
                    if (ql < q_cnt) {
                        const float4 qv = ((const float4 *) q_ptrs[ql])[i];
                        dot[ql] = fmaf(vv.x, qv.x, dot[ql]);
                        dot[ql] = fmaf(vv.y, qv.y, dot[ql]);
                        dot[ql] = fmaf(vv.z, qv.z, dot[ql]);
                        dot[ql] = fmaf(vv.w, qv.w, dot[ql]);
                    }
                }
            }
        } else {
            for (int64_t i = tid; i < n_embd; i += BLOCK_SIZE) {
                const float vv = vb[i];
                #pragma unroll
                for (int ql = 0; ql < INKLING_ATTN_RES_Q_TILE; ++ql) {
                    if (ql < q_cnt) {
                        dot[ql] = fmaf(vv, q_ptrs[ql][i], dot[ql]);
                    }
                }
            }
        }
        #pragma unroll
        for (int ql = 0; ql < INKLING_ATTN_RES_Q_TILE; ++ql) {
            if (ql < q_cnt) {
                const float wdot = warp_reduce_sum(dot[ql]);
                if (lane_id == 0) {
                    s_red[ql * NWARPS + warp_id] = wdot;
                }
            }
        }
        __syncthreads();
        if (warp_id == 0) {
            #pragma unroll
            for (int ql = 0; ql < INKLING_ATTN_RES_Q_TILE; ++ql) {
                if (ql < q_cnt) {
                    float bdot = (tid < NWARPS) ? s_red[ql * NWARPS + tid] : 0.0f;
                    bdot = warp_reduce_sum(bdot);
                    if (tid == 0) {
                        s_w[ql][b] = bdot * scale;
                    }
                }
            }
        }
        __syncthreads();
    }

    // Step 3: Softmax over total_b blocks per query (total_b <= 64)
    if (tid < q_cnt) {
        float m = s_w[tid][0];
        for (int b = 1; b < total_b; ++b) {
            m = fmaxf(m, s_w[tid][b]);
        }
        float sum_e = 0.0f;
        for (int b = 0; b < total_b; ++b) {
            const float e = expf(s_w[tid][b] - m);
            s_w[tid][b] = e;
            sum_e += e;
        }
        const float inv_e = 1.0f / sum_e;
        for (int b = 0; b < total_b; ++b) {
            s_w[tid][b] *= inv_e;
        }
    }
    __syncthreads();

    // Step 4: Weighted sum over all blocks -> dst[:, q0..q0+q_cnt-1, t]
    float * d_ptrs[INKLING_ATTN_RES_Q_TILE];
    #pragma unroll
    for (int ql = 0; ql < INKLING_ATTN_RES_Q_TILE; ++ql) {
        d_ptrs[ql] = (ql < q_cnt) ? (dst + ((size_t) t * (size_t) n_q + (size_t) (q0 + ql)) * (size_t) n_embd) : nullptr;
    }

    if (norm_w != nullptr && q_cnt == 1) {
        // Fused trailing weighted RMSNorm(out, norm_eps) * norm_w reusing s_pnorm in-place!
        float sq_out = 0.0f;
        if (vec4 && ((((uintptr_t) norm_w) & 15u) == 0u)) {
            const int64_t n4 = n_embd >> 2;
            float4 * sp4 = (float4 *) s_pnorm;
            for (int64_t i = tid; i < n4; i += BLOCK_SIZE) {
                float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (int b = 0; b < total_b; ++b) {
                    const float4 * vb4 = (const float4 *) ((b < (int) n_blocks) ? (b_base + (size_t) b * (size_t) n_embd) : s_pnorm);
                    const float4   vv  = vb4[i];
                    const float    w   = s_w[0][b];
                    o.x = fmaf(w, vv.x, o.x);
                    o.y = fmaf(w, vv.y, o.y);
                    o.z = fmaf(w, vv.z, o.z);
                    o.w = fmaf(w, vv.w, o.w);
                }
                sp4[i] = o;
                sq_out = fmaf(o.x, o.x, sq_out);
                sq_out = fmaf(o.y, o.y, sq_out);
                sq_out = fmaf(o.z, o.z, sq_out);
                sq_out = fmaf(o.w, o.w, sq_out);
            }
        } else {
            for (int64_t i = tid; i < n_embd; i += BLOCK_SIZE) {
                float o = 0.0f;
                for (int b = 0; b < total_b; ++b) {
                    const float * vb = (b < (int) n_blocks) ? (b_base + (size_t) b * (size_t) n_embd) : s_pnorm;
                    o = fmaf(s_w[0][b], vb[i], o);
                }
                s_pnorm[i] = o;
                sq_out = fmaf(o, o, sq_out);
            }
        }
        sq_out = warp_reduce_sum(sq_out);
        if (lane_id == 0) {
            s_red[warp_id] = sq_out;
        }
        __syncthreads();
        if (warp_id == 0) {
            float bsq = (tid < NWARPS) ? s_red[tid] : 0.0f;
            bsq = warp_reduce_sum(bsq);
            if (tid == 0) {
                s_inv_rms = rsqrtf(bsq / (float) n_embd + norm_eps);
            }
        }
        __syncthreads();
        const float inv_out = s_inv_rms;
        if (vec4 && ((((uintptr_t) norm_w) & 15u) == 0u)) {
            const int64_t  n4  = n_embd >> 2;
            const float4 * sp4 = (const float4 *) s_pnorm;
            const float4 * nw4 = (const float4 *) norm_w;
            float4       * d4  = (float4 *) d_ptrs[0];
            for (int64_t i = tid; i < n4; i += BLOCK_SIZE) {
                const float4 o = sp4[i];
                const float4 g = nw4[i];
                d4[i] = make_float4(o.x * inv_out * g.x, o.y * inv_out * g.y, o.z * inv_out * g.z, o.w * inv_out * g.w);
            }
        } else {
            for (int64_t i = tid; i < n_embd; i += BLOCK_SIZE) {
                d_ptrs[0][i] = s_pnorm[i] * inv_out * norm_w[i];
            }
        }
        return;
    }

    if (vec4) {
        const int64_t n4 = n_embd >> 2;
        for (int64_t i = tid; i < n4; i += BLOCK_SIZE) {
            float4 out[INKLING_ATTN_RES_Q_TILE];
            #pragma unroll
            for (int ql = 0; ql < INKLING_ATTN_RES_Q_TILE; ++ql) {
                out[ql] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            for (int b = 0; b < total_b; ++b) {
                const float4 * vb4 = (const float4 *) ((b < (int) n_blocks) ? (b_base + (size_t) b * (size_t) n_embd) : s_pnorm);
                const float4   vv  = vb4[i];
                #pragma unroll
                for (int ql = 0; ql < INKLING_ATTN_RES_Q_TILE; ++ql) {
                    if (ql < q_cnt) {
                        const float w = s_w[ql][b];
                        out[ql].x = fmaf(w, vv.x, out[ql].x);
                        out[ql].y = fmaf(w, vv.y, out[ql].y);
                        out[ql].z = fmaf(w, vv.z, out[ql].z);
                        out[ql].w = fmaf(w, vv.w, out[ql].w);
                    }
                }
            }
            #pragma unroll
            for (int ql = 0; ql < INKLING_ATTN_RES_Q_TILE; ++ql) {
                if (ql < q_cnt) {
                    ((float4 *) d_ptrs[ql])[i] = out[ql];
                }
            }
        }
    } else {
        for (int64_t i = tid; i < n_embd; i += BLOCK_SIZE) {
            float out[INKLING_ATTN_RES_Q_TILE] = { 0.0f, 0.0f, 0.0f, 0.0f };
            for (int b = 0; b < total_b; ++b) {
                const float * vb = (b < (int) n_blocks) ? (b_base + (size_t) b * (size_t) n_embd) : s_pnorm;
                const float   vv = vb[i];
                #pragma unroll
                for (int ql = 0; ql < INKLING_ATTN_RES_Q_TILE; ++ql) {
                    if (ql < q_cnt) {
                        out[ql] = fmaf(s_w[ql][b], vv, out[ql]);
                    }
                }
            }
            #pragma unroll
            for (int ql = 0; ql < INKLING_ATTN_RES_Q_TILE; ++ql) {
                if (ql < q_cnt) {
                    d_ptrs[ql][i] = out[ql];
                }
            }
        }
    }
}

bool ggml_cuda_op_inkling_attn_res(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * blocks_norm,
        const ggml_tensor         * partial,
        const ggml_tensor         * query_w,
        float                       eps,
        float                       scale,
        ggml_tensor               * dst,
        const ggml_tensor         * norm_w,
        float                       norm_eps) {
    if (!partial || !query_w || !dst ||
        partial->type != GGML_TYPE_F32 || query_w->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(partial) || !ggml_is_contiguous(query_w) || !ggml_is_contiguous(dst)) {
        return false;
    }
    const int64_t n_embd   = partial->ne[0];
    const int64_t n_tokens = partial->ne[1];
    const int64_t n_q      = query_w->ne[1];
    if (norm_w != nullptr &&
        (n_q != 1 || norm_w->type != GGML_TYPE_F32 || !ggml_is_contiguous(norm_w) ||
         norm_w->ne[0] != n_embd || norm_w->ne[1] != 1 || norm_w->ne[2] != 1 || norm_w->ne[3] != 1)) {
        return false;
    }
    int64_t       n_blocks = 0;
    if (blocks_norm != nullptr) {
        if (blocks_norm->type != GGML_TYPE_F32 || !ggml_is_contiguous(blocks_norm) ||
            blocks_norm->ne[0] != n_embd || blocks_norm->ne[2] != n_tokens || blocks_norm->ne[3] != 1) {
            return false;
        }
        n_blocks = blocks_norm->ne[1];
    }
    if (n_embd <= 0 || n_embd > 4096 || n_tokens <= 0 || n_tokens > 65535 ||
        n_q <= 0 || query_w->ne[0] != n_embd || query_w->ne[2] != 1 || query_w->ne[3] != 1 ||
        partial->ne[2] != 1 || partial->ne[3] != 1 ||
        n_blocks < 0 || n_blocks + 1 > INKLING_ATTN_RES_MAX_BLOCKS) {
        return false;
    }
    const bool shape_ok =
        (n_q == 1 && dst->ne[0] == n_embd && dst->ne[1] == n_tokens && dst->ne[2] == 1 && dst->ne[3] == 1) ||
        (dst->ne[0] == n_embd && dst->ne[1] == n_q && dst->ne[2] == n_tokens && dst->ne[3] == 1);
    if (!shape_ok) {
        return false;
    }
    const int64_t q_tiles = (n_q + INKLING_ATTN_RES_Q_TILE - 1) / INKLING_ATTN_RES_Q_TILE;
    if (q_tiles > 65535) {
        return false;
    }

    // Guard against ggml buffer reuse aliasing dst with inputs across blocks/tokens.
    if (blocks_norm != nullptr && zaya_tensors_overlap(dst, blocks_norm)) {
        return false;
    }
    const float * partial_ptr = (const float *) partial->data;
    ggml_cuda_pool_alloc<float> partial_copy;
    if (zaya_tensors_overlap(dst, partial)) {
        // Exact same-base in-place for n_q == 1 is race-free (each token block caches partial[:, t]
        // in s_pnorm and __syncthreads() before writing dst[:, t]). Otherwise stage partial safely.
        const bool safe_inplace = (n_q == 1 && dst->data == partial->data);
        if (!safe_inplace) {
            const size_t n_el = (size_t) n_embd * (size_t) n_tokens;
            partial_copy.alloc(ctx.pool(), n_el);
            CUDA_CHECK(cudaMemcpyAsync(partial_copy.ptr, partial->data, n_el * sizeof(float), cudaMemcpyDeviceToDevice, ctx.stream()));
            partial_ptr = partial_copy.ptr;
        }
    }

    const dim3   grid((unsigned int) q_tiles, (unsigned int) n_tokens);
    const size_t smem_bytes = (size_t) n_embd * sizeof(float);
    k_inkling_attn_res_f32<256><<<grid, 256, smem_bytes, ctx.stream()>>>(
        blocks_norm ? (const float *) blocks_norm->data : nullptr,
        partial_ptr,
        (const float *) query_w->data,
        norm_w ? (const float *) norm_w->data : nullptr,
        (float       *) dst->data,
        n_embd, n_blocks, n_q, eps, scale, norm_eps);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// ------------------------------------------------------------------------------------------------
// Fused MoE Gate + Up (BITCOS + CSR + SE) + Inkling Softcapped SwiGLU:
//   dst = (g_cap * tanh(gate * inv_g_cap) * sigmoid(gate)) * (u_cap * tanh(up * inv_u_cap))
// Shares activation cache (s_x4), 4-bit ternary LUT (s_lut_h4), and activation LDS reads across
// both projections, eliminating 2 intermediate [d_out, n_used] buffers and 5 micro-kernels/layer.
// ------------------------------------------------------------------------------------------------

template <int SW>
static __device__ __forceinline__ float bitcos_dense_dot_row_subwarp_smem(
        const char   * __restrict__ se_row,
        const float4 * __restrict__ s_x4,
        const float  * __restrict__ x_src,
        int64_t                     d_in,
        int                         se_w_type,
        int                         sub_lane) {
    float acc = 0.0f;
    if (se_w_type == 1 && (d_in & 7) == 0 && ((((uintptr_t) se_row) & 15u) == 0u)) {
        const uint4 * w8 = (const uint4 *) se_row;
        const int64_t ncols8 = d_in >> 3;
        for (int64_t c8 = sub_lane; c8 < ncols8; c8 += SW) {
            const uint4 w = w8[c8];
            __half2 h01, h23, h45, h67;
            memcpy(&h01, &w.x, sizeof(h01));
            memcpy(&h23, &w.y, sizeof(h23));
            memcpy(&h45, &w.z, sizeof(h45));
            memcpy(&h67, &w.w, sizeof(h67));
            const float2 f01 = __half22float2(h01);
            const float2 f23 = __half22float2(h23);
            const float2 f45 = __half22float2(h45);
            const float2 f67 = __half22float2(h67);
            const int64_t w_idx = c8 >> 2;
            const int     nib0  = (int) ((c8 & 3) << 1);
            const float4  x0    = s_x4[w_idx * 9 + nib0 + 0];
            const float4  x1    = s_x4[w_idx * 9 + nib0 + 1];
            acc = fmaf(f01.x, x0.x, acc);
            acc = fmaf(f01.y, x0.y, acc);
            acc = fmaf(f23.x, x0.z, acc);
            acc = fmaf(f23.y, x0.w, acc);
            acc = fmaf(f45.x, x1.x, acc);
            acc = fmaf(f45.y, x1.y, acc);
            acc = fmaf(f67.x, x1.z, acc);
            acc = fmaf(f67.y, x1.w, acc);
        }
        return bitcos_subwarp_reduce_sum<SW>(acc);
    }
    return bitcos_dense_dot_row_subwarp<SW>(se_row, x_src, d_in, se_w_type, sub_lane);
}

static __global__ void k_inkling_softcap_swiglu_f32(
        const float * __restrict__ gate,
        const float * __restrict__ up,
        float       * __restrict__ dst,
        const int64_t n,
        const float   inv_g_cap,
        const float   g_cap,
        const float   inv_u_cap,
        const float   u_cap) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const float gv = gate[i];
    const float uv = up[i];
    const float g_sig = 1.0f / (1.0f + expf(-gv));
    const float gc    = g_cap * tanhf(gv * inv_g_cap);
    const float uc    = u_cap * tanhf(uv * inv_u_cap);
    dst[i] = (gc * g_sig) * uc;
}

template <int SW>
static __global__ void k_bitcos_gate_up_swiglu_sw_f32(
        // Shared
        const char    * __restrict__ x,
        const char    * __restrict__ ids,
        char          * __restrict__ dst,
        const int64_t d_in,
        const int64_t d_out,
        const int64_t n_used,
        const int64_t n_tok,
        const int64_t n_x,
        const int64_t n_expert,
        const size_t  x_nb1,
        const size_t  x_nb2,
        const size_t  ids_nb0,
        const size_t  ids_nb1,
        const size_t  dst_nb1,
        const size_t  dst_nb2,
        // Gate projection
        const char    * __restrict__ g_bitmap,
        const uint8_t * __restrict__ g_signs,
        const int32_t * __restrict__ g_row_nz_off,
        const char    * __restrict__ g_scales,
        const char    * __restrict__ g_bias,
        const int32_t * __restrict__ g_csr_row_ptr,
        const int32_t * __restrict__ g_csr_col_idx,
        const char    * __restrict__ g_csr_val,
        const int32_t * __restrict__ g_se_ids,
        const char    * __restrict__ g_se_w,
        const int64_t g_bm_row_bytes,
        const size_t  g_signs_nbytes,
        const size_t  g_bm_nb1,
        const size_t  g_bm_nb2,
        const size_t  g_s_nb1,
        const size_t  g_b_nb1,
        const int32_t g_n_se,
        const int     g_se_w_type,
        const size_t  g_se_nb1,
        const size_t  g_se_nb2,
        const bool    g_per_row_s,
        const bool    g_scales_f16,
        const bool    g_bias_f16,
        const bool    g_csr_val_f16,
        // Up projection
        const char    * __restrict__ u_bitmap,
        const uint8_t * __restrict__ u_signs,
        const int32_t * __restrict__ u_row_nz_off,
        const char    * __restrict__ u_scales,
        const char    * __restrict__ u_bias,
        const int32_t * __restrict__ u_csr_row_ptr,
        const int32_t * __restrict__ u_csr_col_idx,
        const char    * __restrict__ u_csr_val,
        const int32_t * __restrict__ u_se_ids,
        const char    * __restrict__ u_se_w,
        const int64_t u_bm_row_bytes,
        const size_t  u_signs_nbytes,
        const size_t  u_bm_nb1,
        const size_t  u_bm_nb2,
        const size_t  u_s_nb1,
        const size_t  u_b_nb1,
        const int32_t u_n_se,
        const int     u_se_w_type,
        const size_t  u_se_nb1,
        const size_t  u_se_nb2,
        const bool    u_per_row_s,
        const bool    u_scales_f16,
        const bool    u_bias_f16,
        const bool    u_csr_val_f16,
        // Softcap parameters
        const float   inv_g_cap,
        const float   g_cap,
        const float   inv_u_cap,
        const float   u_cap) {
    extern __shared__ float4 s_x4[];
    constexpr int ROWS_PER_BLOCK = BITCOS_SW_BLOCK_SIZE / SW;
    const int sub_row  = threadIdx.x / SW;
    const int sub_lane = threadIdx.x & (SW - 1);
    const int64_t s = blockIdx.y;
    const int64_t t = blockIdx.z;
    if (s >= n_used || t >= n_tok) {
        return;
    }

    const int64_t r = (int64_t) blockIdx.x * ROWS_PER_BLOCK + sub_row;
    float * dst_col = (float *) (dst + (size_t) s * dst_nb1 + (size_t) t * dst_nb2);

    const int32_t e = *(const int32_t *) (ids + (size_t) s * ids_nb0 + (size_t) t * ids_nb1);
    if (e < 0 || e >= n_expert) {
        if (sub_lane == 0 && r < d_out) {
            dst_col[r] = 0.0f;
        }
        return;
    }

    const int64_t ix1   = s % n_x;
    const float * x_src = (const float *) (x + (size_t) ix1 * x_nb1 + (size_t) t * x_nb2);

    int g_se_slot = -1;
    if (g_se_ids != nullptr && g_se_w != nullptr) {
        for (int k = 0; k < g_n_se; ++k) {
            if (g_se_ids[k] == e) {
                g_se_slot = k;
                break;
            }
        }
    }
    int u_se_slot = -1;
    if (u_se_ids != nullptr && u_se_w != nullptr) {
        for (int k = 0; k < u_n_se; ++k) {
            if (u_se_ids[k] == e) {
                u_se_slot = k;
                break;
            }
        }
    }

    // Load activation vector into bank-conflict-free stride-9 float4 LDS ONCE for both projections (zero-pad last word).
    const int64_t n_words_pad = (d_in + 31) >> 5;
    if ((d_in & 3) == 0 && ((((uintptr_t) x_src) & 15u) == 0u)) {
        const float4 * x4 = (const float4 *) x_src;
        const int64_t  n4 = d_in >> 2;
        for (int64_t i4 = threadIdx.x; i4 < n_words_pad * 8; i4 += BITCOS_SW_BLOCK_SIZE) {
            s_x4[(i4 >> 3) * 9 + (i4 & 7)] = (i4 < n4) ? x4[i4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    } else {
        float * s_xf = (float *) s_x4;
        for (int64_t i = threadIdx.x; i < n_words_pad * 32; i += BITCOS_SW_BLOCK_SIZE) {
            s_xf[(i >> 5) * 36 + (i & 31)] = (i < d_in) ? x_src[i] : 0.0f;
        }
    }
    __syncthreads();

    if (r >= d_out) {
        return;
    }

    const int64_t row_idx = (int64_t) e * d_out + r;
    const int64_t n_words = (d_in + 31) >> 5;
    const float * s_xf    = (const float *) s_x4;

    float g_val = 0.0f;
    float u_val = 0.0f;

    if (g_se_slot < 0 && u_se_slot < 0) {
        // Common fast path: both Gate and Up are BITCOS — read each xw4[nib] ONCE for both projections!
        const uint32_t gs0 = (uint32_t) g_row_nz_off[row_idx];
        const uint32_t gs1 = (uint32_t) g_row_nz_off[row_idx + 1];
        const uint32_t us0 = (uint32_t) u_row_nz_off[row_idx];
        const uint32_t us1 = (uint32_t) u_row_nz_off[row_idx + 1];
        const bool g_nz = (gs0 != gs1);
        const bool u_nz = (us0 != us1);
        const uint8_t * g_bm_row = (const uint8_t *) (g_bitmap + (size_t) e * g_bm_nb2 + (size_t) r * g_bm_nb1);
        const uint8_t * u_bm_row = (const uint8_t *) (u_bitmap + (size_t) e * u_bm_nb2 + (size_t) r * u_bm_nb1);

        uint32_t g_nz_base = gs0;
        uint32_t u_nz_base = us0;
        float g_acc0 = 0.0f, g_acc1 = 0.0f, g_acc2 = 0.0f, g_acc3 = 0.0f;
        float u_acc0 = 0.0f, u_acc1 = 0.0f, u_acc2 = 0.0f, u_acc3 = 0.0f;

        for (int64_t w_base = 0; w_base < n_words; w_base += SW) {
            const int64_t w = w_base + sub_lane;
            const uint32_t g_mask = (g_nz && w < n_words) ? bitcos_load_bm_word(g_bm_row, w, g_bm_row_bytes, d_in) : 0u;
            const uint32_t u_mask = (u_nz && w < n_words) ? bitcos_load_bm_word(u_bm_row, w, u_bm_row_bytes, d_in) : 0u;

            const int g_cnt   = (int) __popc(g_mask);
            const int g_incl  = bitcos_subwarp_prefix_inclusive_sum<SW>(g_cnt, sub_lane);
            const int g_excl  = g_incl - g_cnt;
            const int g_sw_nz = __shfl_sync(GGML_CUDA_FULL_THREAD_MASK, g_incl, SW - 1, SW);

            const int u_cnt   = (int) __popc(u_mask);
            const int u_incl  = bitcos_subwarp_prefix_inclusive_sum<SW>(u_cnt, sub_lane);
            const int u_excl  = u_incl - u_cnt;
            const int u_sw_nz = __shfl_sync(GGML_CUDA_FULL_THREAD_MASK, u_incl, SW - 1, SW);

            uint32_t g_sbits = (g_mask != 0u) ? bitcos_load_sign_bits(g_signs, g_signs_nbytes, g_nz_base + (uint32_t) g_excl, g_cnt) : 0u;
            uint32_t u_sbits = (u_mask != 0u) ? bitcos_load_sign_bits(u_signs, u_signs_nbytes, u_nz_base + (uint32_t) u_excl, u_cnt) : 0u;

            if (w < n_words && ((g_mask | u_mask) != 0u)) {
                const float4 * xw4 = &s_x4[w * 9];
                #pragma unroll
                for (int nib = 0; nib < 8; ++nib) {
                    const float4 xv = xw4[nib];

                    const uint32_t gm4 = (g_mask >> (nib * 4)) & 15u;
                    const uint2    gwh = c_bitcos_lut_h4.v[(gm4 << 4) | (g_sbits & 15u)];
                    g_sbits >>= __popc(gm4);
                    __half2 gh01, gh23;
                    memcpy(&gh01, &gwh.x, sizeof(gh01));
                    memcpy(&gh23, &gwh.y, sizeof(gh23));
                    const float2 gw01 = __half22float2(gh01);
                    const float2 gw23 = __half22float2(gh23);
                    g_acc0 = fmaf(gw01.x, xv.x, g_acc0);
                    g_acc1 = fmaf(gw01.y, xv.y, g_acc1);
                    g_acc2 = fmaf(gw23.x, xv.z, g_acc2);
                    g_acc3 = fmaf(gw23.y, xv.w, g_acc3);

                    const uint32_t um4 = (u_mask >> (nib * 4)) & 15u;
                    const uint2    uwh = c_bitcos_lut_h4.v[(um4 << 4) | (u_sbits & 15u)];
                    u_sbits >>= __popc(um4);
                    __half2 uh01, uh23;
                    memcpy(&uh01, &uwh.x, sizeof(uh01));
                    memcpy(&uh23, &uwh.y, sizeof(uh23));
                    const float2 uw01 = __half22float2(uh01);
                    const float2 uw23 = __half22float2(uh23);
                    u_acc0 = fmaf(uw01.x, xv.x, u_acc0);
                    u_acc1 = fmaf(uw01.y, xv.y, u_acc1);
                    u_acc2 = fmaf(uw23.x, xv.z, u_acc2);
                    u_acc3 = fmaf(uw23.y, xv.w, u_acc3);
                }
            }
            g_nz_base += (uint32_t) g_sw_nz;
            u_nz_base += (uint32_t) u_sw_nz;
        }

        const float g_dot = bitcos_subwarp_reduce_sum<SW>((g_acc0 + g_acc1) + (g_acc2 + g_acc3));
        const float u_dot = bitcos_subwarp_reduce_sum<SW>((u_acc0 + u_acc1) + (u_acc2 + u_acc3));

        float g_csr = 0.0f;
        if (g_csr_row_ptr != nullptr) {
            const int32_t p0 = g_csr_row_ptr[row_idx];
            const int32_t p1 = g_csr_row_ptr[row_idx + 1];
            if (p0 < p1) {
                for (int32_t p = p0 + sub_lane; p < p1; p += SW) {
                    const int32_t c = g_csr_col_idx[p];
                    g_csr = fmaf(tq_load_f16_or_f32(g_csr_val, p, g_csr_val_f16), s_xf[(c >> 5) * 36 + (c & 31)], g_csr);
                }
                g_csr = bitcos_subwarp_reduce_sum<SW>(g_csr);
            }
        }
        float u_csr = 0.0f;
        if (u_csr_row_ptr != nullptr) {
            const int32_t p0 = u_csr_row_ptr[row_idx];
            const int32_t p1 = u_csr_row_ptr[row_idx + 1];
            if (p0 < p1) {
                for (int32_t p = p0 + sub_lane; p < p1; p += SW) {
                    const int32_t c = u_csr_col_idx[p];
                    u_csr = fmaf(tq_load_f16_or_f32(u_csr_val, p, u_csr_val_f16), s_xf[(c >> 5) * 36 + (c & 31)], u_csr);
                }
                u_csr = bitcos_subwarp_reduce_sum<SW>(u_csr);
            }
        }
        if (sub_lane == 0) {
            const char * g_sc_exp = g_scales + (size_t) e * g_s_nb1;
            const char * g_bi_exp = g_bias ? (g_bias + (size_t) e * g_b_nb1) : nullptr;
            const float g_sc = tq_load_f16_or_f32(g_sc_exp, g_per_row_s ? r : 0, g_scales_f16);
            const float g_bv = g_bi_exp ? tq_load_f16_or_f32(g_bi_exp, r, g_bias_f16) : 0.0f;
            g_val = g_sc * g_dot + g_bv + g_csr;

            const char * u_sc_exp = u_scales + (size_t) e * u_s_nb1;
            const char * u_bi_exp = u_bias ? (u_bias + (size_t) e * u_b_nb1) : nullptr;
            const float u_sc = tq_load_f16_or_f32(u_sc_exp, u_per_row_s ? r : 0, u_scales_f16);
            const float u_bv = u_bi_exp ? tq_load_f16_or_f32(u_bi_exp, r, u_bias_f16) : 0.0f;
            u_val = u_sc * u_dot + u_bv + u_csr;
        }
    } else if (g_se_slot >= 0 && u_se_slot >= 0 && g_se_w_type == 1 && u_se_w_type == 1 && (d_in & 7) == 0) {
        // Dual Super-Expert F16 fast path: read each s_x4 pair ONCE for both Gate and Up!
        const char * g_se_row = g_se_w + (size_t) g_se_slot * g_se_nb2 + (size_t) r * g_se_nb1;
        const char * u_se_row = u_se_w + (size_t) u_se_slot * u_se_nb2 + (size_t) r * u_se_nb1;
        if ((((uintptr_t) g_se_row) & 15u) == 0u && ((((uintptr_t) u_se_row) & 15u) == 0u)) {
            const uint4 * gw8 = (const uint4 *) g_se_row;
            const uint4 * uw8 = (const uint4 *) u_se_row;
            const int64_t ncols8 = d_in >> 3;
            float ga = 0.0f, ua = 0.0f;
            for (int64_t c8 = sub_lane; c8 < ncols8; c8 += SW) {
                const uint4 gw = gw8[c8];
                const uint4 uw = uw8[c8];
                const int64_t w_idx = c8 >> 2;
                const int     nib0  = (int) ((c8 & 3) << 1);
                const float4  x0    = s_x4[w_idx * 9 + nib0 + 0];
                const float4  x1    = s_x4[w_idx * 9 + nib0 + 1];
                __half2 gh01, gh23, gh45, gh67, uh01, uh23, uh45, uh67;
                memcpy(&gh01, &gw.x, sizeof(gh01)); memcpy(&gh23, &gw.y, sizeof(gh23));
                memcpy(&gh45, &gw.z, sizeof(gh45)); memcpy(&gh67, &gw.w, sizeof(gh67));
                memcpy(&uh01, &uw.x, sizeof(uh01)); memcpy(&uh23, &uw.y, sizeof(uh23));
                memcpy(&uh45, &uw.z, sizeof(uh45)); memcpy(&uh67, &uw.w, sizeof(uh67));
                const float2 gf01 = __half22float2(gh01), gf23 = __half22float2(gh23);
                const float2 gf45 = __half22float2(gh45), gf67 = __half22float2(gh67);
                const float2 uf01 = __half22float2(uh01), uf23 = __half22float2(uh23);
                const float2 uf45 = __half22float2(uh45), uf67 = __half22float2(uh67);
                ga = fmaf(gf01.x, x0.x, ga); ga = fmaf(gf01.y, x0.y, ga);
                ga = fmaf(gf23.x, x0.z, ga); ga = fmaf(gf23.y, x0.w, ga);
                ga = fmaf(gf45.x, x1.x, ga); ga = fmaf(gf45.y, x1.y, ga);
                ga = fmaf(gf67.x, x1.z, ga); ga = fmaf(gf67.y, x1.w, ga);
                ua = fmaf(uf01.x, x0.x, ua); ua = fmaf(uf01.y, x0.y, ua);
                ua = fmaf(uf23.x, x0.z, ua); ua = fmaf(uf23.y, x0.w, ua);
                ua = fmaf(uf45.x, x1.x, ua); ua = fmaf(uf45.y, x1.y, ua);
                ua = fmaf(uf67.x, x1.z, ua); ua = fmaf(uf67.y, x1.w, ua);
            }
            g_val = bitcos_subwarp_reduce_sum<SW>(ga);
            u_val = bitcos_subwarp_reduce_sum<SW>(ua);
        } else {
            g_val = bitcos_dense_dot_row_subwarp<SW>(g_se_row, x_src, d_in, g_se_w_type, sub_lane);
            u_val = bitcos_dense_dot_row_subwarp<SW>(u_se_row, x_src, d_in, u_se_w_type, sub_lane);
        }
    } else {
        // At least one side is a Super-Expert: compute each side cleanly using shared s_x4 LDS cache.
        auto eval_side = [&](
                int se_slot, const char * se_w, int se_w_type, size_t se_nb1, size_t se_nb2,
                const char * bitmap, const uint8_t * signs, const int32_t * row_nz_off,
                const char * scales, const char * bias,
                const int32_t * csr_rp, const int32_t * csr_ci, const char * csr_v,
                int64_t bm_rb, size_t s_nbytes, size_t bm_nb1, size_t bm_nb2, size_t s_nb1, size_t b_nb1,
                bool per_row_s, bool sc_f16, bool bi_f16, bool cv_f16) -> float {
            if (se_slot >= 0) {
                const char * se_row = se_w + (size_t) se_slot * se_nb2 + (size_t) r * se_nb1;
                return bitcos_dense_dot_row_subwarp_smem<SW>(se_row, s_x4, x_src, d_in, se_w_type, sub_lane);
            }
            const uint32_t s0 = (uint32_t) row_nz_off[row_idx];
            const uint32_t s1 = (uint32_t) row_nz_off[row_idx + 1];
            float dot = 0.0f;
            if (s0 != s1) {
                const uint8_t * bm_row = (const uint8_t *) (bitmap + (size_t) e * bm_nb2 + (size_t) r * bm_nb1);
                uint32_t nz_base = s0;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (int64_t w_base = 0; w_base < n_words; w_base += SW) {
                    const int64_t  w     = w_base + sub_lane;
                    const uint32_t mask  = (w < n_words) ? bitcos_load_bm_word(bm_row, w, bm_rb, d_in) : 0u;
                    const int      cnt   = (int) __popc(mask);
                    const int      incl  = bitcos_subwarp_prefix_inclusive_sum<SW>(cnt, sub_lane);
                    const int      excl  = incl - cnt;
                    const int      sw_nz = __shfl_sync(GGML_CUDA_FULL_THREAD_MASK, incl, SW - 1, SW);
                    if (mask != 0u) {
                        uint32_t sb = bitcos_load_sign_bits(signs, s_nbytes, nz_base + (uint32_t) excl, cnt);
                        const float4 * xw4 = &s_x4[w * 9];
                        #pragma unroll
                        for (int nib = 0; nib < 8; ++nib) {
                            const uint32_t m4 = (mask >> (nib * 4)) & 15u;
                            const uint2    wh = c_bitcos_lut_h4.v[(m4 << 4) | (sb & 15u)];
                            sb >>= __popc(m4);
                            __half2 h01, h23;
                            memcpy(&h01, &wh.x, sizeof(h01));
                            memcpy(&h23, &wh.y, sizeof(h23));
                            const float2 w01 = __half22float2(h01);
                            const float2 w23 = __half22float2(h23);
                            const float4 xv  = xw4[nib];
                            a0 = fmaf(w01.x, xv.x, a0);
                            a1 = fmaf(w01.y, xv.y, a1);
                            a2 = fmaf(w23.x, xv.z, a2);
                            a3 = fmaf(w23.y, xv.w, a3);
                        }
                    }
                    nz_base += (uint32_t) sw_nz;
                }
                dot = bitcos_subwarp_reduce_sum<SW>((a0 + a1) + (a2 + a3));
            }
            float csr_acc = 0.0f;
            if (csr_rp != nullptr) {
                const int32_t p0 = csr_rp[row_idx];
                const int32_t p1 = csr_rp[row_idx + 1];
                if (p0 < p1) {
                    for (int32_t p = p0 + sub_lane; p < p1; p += SW) {
                        const int32_t c = csr_ci[p];
                        csr_acc = fmaf(tq_load_f16_or_f32(csr_v, p, cv_f16), s_xf[(c >> 5) * 36 + (c & 31)], csr_acc);
                    }
                    csr_acc = bitcos_subwarp_reduce_sum<SW>(csr_acc);
                }
            }
            if (sub_lane == 0) {
                const char * sc_exp = scales + (size_t) e * s_nb1;
                const char * bi_exp = bias ? (bias + (size_t) e * b_nb1) : nullptr;
                const float sc = tq_load_f16_or_f32(sc_exp, per_row_s ? r : 0, sc_f16);
                const float bv = bi_exp ? tq_load_f16_or_f32(bi_exp, r, bi_f16) : 0.0f;
                return sc * dot + bv + csr_acc;
            }
            return 0.0f;
        };
        g_val = eval_side(
            g_se_slot, g_se_w, g_se_w_type, g_se_nb1, g_se_nb2,
            g_bitmap, g_signs, g_row_nz_off, g_scales, g_bias,
            g_csr_row_ptr, g_csr_col_idx, g_csr_val,
            g_bm_row_bytes, g_signs_nbytes, g_bm_nb1, g_bm_nb2, g_s_nb1, g_b_nb1,
            g_per_row_s, g_scales_f16, g_bias_f16, g_csr_val_f16);
        u_val = eval_side(
            u_se_slot, u_se_w, u_se_w_type, u_se_nb1, u_se_nb2,
            u_bitmap, u_signs, u_row_nz_off, u_scales, u_bias,
            u_csr_row_ptr, u_csr_col_idx, u_csr_val,
            u_bm_row_bytes, u_signs_nbytes, u_bm_nb1, u_bm_nb2, u_s_nb1, u_b_nb1,
            u_per_row_s, u_scales_f16, u_bias_f16, u_csr_val_f16);
    }

    if (sub_lane == 0) {
        const float g_sig = 1.0f / (1.0f + expf(-g_val));
        const float gc    = g_cap * tanhf(g_val * inv_g_cap);
        const float uc    = u_cap * tanhf(u_val * inv_u_cap);
        dst_col[r] = (gc * g_sig) * uc;
    }
}

bool ggml_cuda_op_bitcos_gate_up_swiglu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * g_bitcos,
        const ggml_tensor         * g_csr,
        const ggml_tensor         * g_se_ids,
        const ggml_tensor         * g_se_w,
        float                       inv_g_cap,
        float                       g_cap,
        const ggml_tensor         * u_bitcos,
        const ggml_tensor         * u_csr,
        const ggml_tensor         * u_se_ids,
        const ggml_tensor         * u_se_w,
        float                       inv_u_cap,
        float                       u_cap,
        ggml_tensor               * dst) {
    if (!g_bitcos || !u_bitcos || !dst ||
        !ggml_cuda_bitcos_mul_mat_id_supported(g_bitcos) ||
        !ggml_cuda_bitcos_mul_mat_id_supported(u_bitcos) ||
        !ggml_are_same_shape(g_bitcos, dst) || !ggml_are_same_shape(u_bitcos, dst) ||
        dst->type != GGML_TYPE_F32 || dst->nb[0] != sizeof(float) ||
        !ggml_is_contiguous(dst)) {
        return false;
    }
    const ggml_tensor * x   = g_bitcos->src[4];
    const ggml_tensor * ids = g_bitcos->src[5];
    if (u_bitcos->src[4] != x || u_bitcos->src[5] != ids) {
        return false;
    }
    int32_t g_params[2] = { 0, 0 }, u_params[2] = { 0, 0 };
    memcpy(g_params, g_bitcos->op_params, sizeof(g_params));
    memcpy(u_params, u_bitcos->op_params, sizeof(u_params));
    const int64_t d_in     = g_params[0];
    const int64_t d_out    = dst->ne[0];
    const int64_t n_used   = dst->ne[1];
    const int64_t n_tok    = dst->ne[2];
    const int64_t n_x      = x->ne[1];
    const int64_t n_expert = g_bitcos->src[0]->ne[2];
    if (u_params[0] != d_in || u_bitcos->src[0]->ne[2] != n_expert ||
        d_in <= 0 || d_out <= 0 || n_used <= 0 || n_tok <= 0 || n_used > 65535 || n_tok > 65535) {
        return false;
    }

    // For multi-token prefill/verify (n_tok >= 8), use RDNA4 WMMA / grouped GEMM + fused softcap SwiGLU tail!
    if (n_tok >= 8 || d_in > BITCOS_SMEM_MAX_DIN) {
        const size_t n_el = (size_t) d_out * (size_t) n_used * (size_t) n_tok;
        ggml_cuda_pool_alloc<float> tmp_buf(ctx.pool(), 2 * n_el);
        ggml_tensor g_tmp = *dst;
        ggml_tensor u_tmp = *dst;
        g_tmp.data = tmp_buf.ptr;
        u_tmp.data = tmp_buf.ptr + n_el;
        if (!ggml_cuda_op_bitcos_mul_mat_id_fused(ctx, g_bitcos, g_csr, &g_tmp, g_se_ids, g_se_w) ||
            !ggml_cuda_op_bitcos_mul_mat_id_fused(ctx, u_bitcos, u_csr, &u_tmp, u_se_ids, u_se_w)) {
            return false;
        }
        const int block = 256;
        const int64_t grid = ((int64_t) n_el + block - 1) / block;
        k_inkling_softcap_swiglu_f32<<<(unsigned int) grid, block, 0, ctx.stream()>>>(
            tmp_buf.ptr, tmp_buf.ptr + n_el, (float *) dst->data,
            (int64_t) n_el, inv_g_cap, g_cap, inv_u_cap, u_cap);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    auto validate_csr = [&](const ggml_tensor * csr, const int32_t * & rp, const int32_t * & ci, const char * & val, bool & f16) -> bool {
        rp = nullptr; ci = nullptr; val = nullptr; f16 = false;
        if (csr == nullptr) {
            return true;
        }
        if (!ggml_cuda_sparse_csr_mul_mat_id_supported(csr) ||
            !ggml_are_same_shape(csr, dst) ||
            csr->src[3] != x || csr->src[4] != ids ||
            csr->src[0]->ne[0] != d_out * n_expert + 1) {
            return false;
        }
        rp  = (const int32_t *) csr->src[0]->data;
        ci  = (const int32_t *) csr->src[1]->data;
        val = (const char    *) csr->src[2]->data;
        f16 = (csr->src[2]->type == GGML_TYPE_F16);
        return true;
    };
    auto validate_se = [&](const ggml_tensor * se_ids, const ggml_tensor * se_w,
                           const int32_t * & ids_d, const char * & w_d, int32_t & n_se, int & w_type, size_t & nb1, size_t & nb2) -> bool {
        ids_d = nullptr; w_d = nullptr; n_se = 0; w_type = 0; nb1 = 0; nb2 = 0;
        if (se_ids == nullptr && se_w == nullptr) {
            return true;
        }
        if (!se_ids || !se_w ||
            se_ids->type != GGML_TYPE_I32 || !ggml_is_contiguous(se_ids) ||
            se_ids->ne[0] <= 0 || se_ids->ne[1] != 1 || se_ids->ne[2] != 1 || se_ids->ne[3] != 1 ||
            se_w->ne[0] != d_in || se_w->ne[1] != d_out || se_w->ne[2] != se_ids->ne[0] || se_w->ne[3] != 1 ||
            !ggml_is_contiguous_rows(se_w)) {
            return false;
        }
        if (se_w->type == GGML_TYPE_F32)      { w_type = 0; }
        else if (se_w->type == GGML_TYPE_F16) { w_type = 1; }
        else if (se_w->type == GGML_TYPE_BF16){ w_type = 2; }
        else { return false; }
        ids_d = (const int32_t *) se_ids->data;
        w_d   = (const char    *) se_w->data;
        n_se  = (int32_t) se_ids->ne[0];
        nb1   = se_w->nb[1];
        nb2   = se_w->nb[2];
        return true;
    };

    const int32_t * g_csr_rp, * g_csr_ci, * u_csr_rp, * u_csr_ci;
    const char    * g_csr_v,  * u_csr_v;
    bool            g_csr_f16,  u_csr_f16;
    const int32_t * g_se_ids_d, * u_se_ids_d;
    const char    * g_se_w_d,   * u_se_w_d;
    int32_t         g_n_se, u_n_se;
    int             g_se_wt, u_se_wt;
    size_t          g_se_nb1, g_se_nb2, u_se_nb1, u_se_nb2;

    if (!validate_csr(g_csr, g_csr_rp, g_csr_ci, g_csr_v, g_csr_f16) ||
        !validate_csr(u_csr, u_csr_rp, u_csr_ci, u_csr_v, u_csr_f16) ||
        !validate_se(g_se_ids, g_se_w, g_se_ids_d, g_se_w_d, g_n_se, g_se_wt, g_se_nb1, g_se_nb2) ||
        !validate_se(u_se_ids, u_se_w, u_se_ids_d, u_se_w_d, u_n_se, u_se_wt, u_se_nb1, u_se_nb2)) {
        return false;
    }

    const ggml_tensor * g_bm = g_bitcos->src[0];
    const ggml_tensor * g_sg = g_bitcos->src[1];
    const ggml_tensor * g_nz = g_bitcos->src[2];
    const ggml_tensor * g_sc = g_bitcos->src[3];
    const ggml_tensor * g_bi = g_bitcos->src[6];

    const ggml_tensor * u_bm = u_bitcos->src[0];
    const ggml_tensor * u_sg = u_bitcos->src[1];
    const ggml_tensor * u_nz = u_bitcos->src[2];
    const ggml_tensor * u_sc = u_bitcos->src[3];
    const ggml_tensor * u_bi = u_bitcos->src[6];

    const int64_t n_words    = (d_in + 31) / 32;
    const size_t  smem_bytes = (size_t) n_words * 9 * sizeof(float4);

    auto launch = [&](auto sw_tag) {
        constexpr int SW  = decltype(sw_tag)::value;
        constexpr int RPB = BITCOS_SW_BLOCK_SIZE / SW;
        const dim3 grid((unsigned int) ((d_out + RPB - 1) / RPB), (unsigned int) n_used, (unsigned int) n_tok);
        k_bitcos_gate_up_swiglu_sw_f32<SW><<<grid, BITCOS_SW_BLOCK_SIZE, smem_bytes, ctx.stream()>>>(
            (const char *) x->data, (const char *) ids->data, (char *) dst->data,
            d_in, d_out, n_used, n_tok, n_x, n_expert,
            x->nb[1], x->nb[2], ids->nb[0], ids->nb[1], dst->nb[1], dst->nb[2],
            (const char *) g_bm->data, (const uint8_t *) g_sg->data, (const int32_t *) g_nz->data,
            (const char *) g_sc->data, g_bi ? (const char *) g_bi->data : nullptr,
            g_csr_rp, g_csr_ci, g_csr_v, g_se_ids_d, g_se_w_d,
            g_bm->ne[0], (size_t) g_sg->ne[0], g_bm->nb[1], g_bm->nb[2], g_sc->nb[1], g_bi ? g_bi->nb[1] : 0,
            g_n_se, g_se_wt, g_se_nb1, g_se_nb2,
            g_sc->ne[0] == d_out, g_sc->type == GGML_TYPE_F16, g_bi != nullptr && g_bi->type == GGML_TYPE_F16, g_csr_f16,
            (const char *) u_bm->data, (const uint8_t *) u_sg->data, (const int32_t *) u_nz->data,
            (const char *) u_sc->data, u_bi ? (const char *) u_bi->data : nullptr,
            u_csr_rp, u_csr_ci, u_csr_v, u_se_ids_d, u_se_w_d,
            u_bm->ne[0], (size_t) u_sg->ne[0], u_bm->nb[1], u_bm->nb[2], u_sc->nb[1], u_bi ? u_bi->nb[1] : 0,
            u_n_se, u_se_wt, u_se_nb1, u_se_nb2,
            u_sc->ne[0] == d_out, u_sc->type == GGML_TYPE_F16, u_bi != nullptr && u_bi->type == GGML_TYPE_F16, u_csr_f16,
            inv_g_cap, g_cap, inv_u_cap, u_cap);
    };
    if ((n_words & 7) == 0) {
        launch(std::integral_constant<int, 8>{});
    } else if ((n_words & 3) == 0) {
        launch(std::integral_constant<int, 4>{});
    } else {
        launch(std::integral_constant<int, 8>{});
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// ------------------------------------------------------------------------------------------------
// Fused Inkling2LoopMessageGate M1: w_down @ concat(rms_norm(h), rms_norm(msg), dim=0) -> low
// ------------------------------------------------------------------------------------------------

template <int BLOCK_SIZE>
static __global__ void k_inkling_msg_down_f32(
        const float * __restrict__ h,
        const float * __restrict__ msg,
        const float * __restrict__ w_down,
        float       * __restrict__ dst,
        const int64_t n_embd,
        const int64_t rank,
        const float   eps_h,
        const float   eps_m) {
    constexpr int NWARPS = BLOCK_SIZE / WARP_SIZE;
    __shared__ float s_red[NWARPS * 2];
    __shared__ float s_inv_h;
    __shared__ float s_inv_m;

    const int     tid     = (int) threadIdx.x;
    const int     warp_id = tid / WARP_SIZE;
    const int     lane_id = tid % WARP_SIZE;
    const int64_t r       = (int64_t) blockIdx.x;
    const int64_t t       = (int64_t) blockIdx.y;
    if (r >= rank) {
        return;
    }

    const float4 * h4   = (const float4 *) (h   + (size_t) t * (size_t) n_embd);
    const float4 * m4   = (const float4 *) (msg + (size_t) t * (size_t) n_embd);
    const int64_t  n4   = n_embd >> 2;
    const float4 * w4_h = (const float4 *) (w_down + (size_t) r * (size_t) (2 * n_embd));
    const float4 * w4_m = w4_h + n4;

    // Single pass: compute sum_sq(h), sum_sq(msg), AND dot(w_h, h), dot(w_m, msg) simultaneously!
    // Since RMSNorm scales uniformly by inv_rms_h / inv_rms_m, dot(w_h, h*inv_rms_h) == dot(w_h, h)*inv_rms_h!
    float sq_h = 0.0f, sq_m = 0.0f;
    float dp_h = 0.0f, dp_m = 0.0f;
    for (int64_t i = tid; i < n4; i += BLOCK_SIZE) {
        const float4 hv = h4[i];
        const float4 mv = m4[i];
        const float4 wh = w4_h[i];
        const float4 wm = w4_m[i];
        sq_h = fmaf(hv.x, hv.x, sq_h); sq_h = fmaf(hv.y, hv.y, sq_h);
        sq_h = fmaf(hv.z, hv.z, sq_h); sq_h = fmaf(hv.w, hv.w, sq_h);
        sq_m = fmaf(mv.x, mv.x, sq_m); sq_m = fmaf(mv.y, mv.y, sq_m);
        sq_m = fmaf(mv.z, mv.z, sq_m); sq_m = fmaf(mv.w, mv.w, sq_m);
        dp_h = fmaf(wh.x, hv.x, dp_h); dp_h = fmaf(wh.y, hv.y, dp_h);
        dp_h = fmaf(wh.z, hv.z, dp_h); dp_h = fmaf(wh.w, hv.w, dp_h);
        dp_m = fmaf(wm.x, mv.x, dp_m); dp_m = fmaf(wm.y, mv.y, dp_m);
        dp_m = fmaf(wm.z, mv.z, dp_m); dp_m = fmaf(wm.w, mv.w, dp_m);
    }

    sq_h = warp_reduce_sum(sq_h);
    sq_m = warp_reduce_sum(sq_m);
    if (lane_id == 0) {
        s_red[warp_id]          = sq_h;
        s_red[NWARPS + warp_id] = sq_m;
    }
    __syncthreads();
    if (warp_id == 0) {
        float bh = (tid < NWARPS) ? s_red[tid]          : 0.0f;
        float bm = (tid < NWARPS) ? s_red[NWARPS + tid] : 0.0f;
        bh = warp_reduce_sum(bh);
        bm = warp_reduce_sum(bm);
        if (tid == 0) {
            s_inv_h = rsqrtf(bh / (float) n_embd + eps_h);
            s_inv_m = rsqrtf(bm / (float) n_embd + eps_m);
        }
    }
    __syncthreads();

    const float tot = dp_h * s_inv_h + dp_m * s_inv_m;
    float wtot = warp_reduce_sum(tot);
    if (lane_id == 0) {
        s_red[warp_id] = wtot;
    }
    __syncthreads();
    if (warp_id == 0) {
        float btot = (tid < NWARPS) ? s_red[tid] : 0.0f;
        btot = warp_reduce_sum(btot);
        if (tid == 0) {
            dst[(size_t) t * (size_t) rank + (size_t) r] = btot;
        }
    }
}

bool ggml_cuda_op_inkling_msg_down(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * h,
        float                       eps_h,
        const ggml_tensor         * msg,
        float                       eps_m,
        const ggml_tensor         * w_down,
        ggml_tensor               * dst) {
    if (!h || !msg || !w_down || !dst ||
        h->type != GGML_TYPE_F32 || msg->type != GGML_TYPE_F32 ||
        w_down->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(h) || !ggml_is_contiguous(msg) ||
        !ggml_is_contiguous(w_down) || !ggml_is_contiguous(dst)) {
        return false;
    }
    const int64_t n_embd   = h->ne[0];
    const int64_t n_tokens = h->ne[1];
    const int64_t rank     = w_down->ne[1];
    if (n_tokens <= 0 || n_tokens > 8 || n_embd <= 0 || (n_embd & 3) != 0 ||
        rank <= 0 || rank > 65535 ||
        msg->ne[0] != n_embd || msg->ne[1] != n_tokens ||
        h->ne[2] != 1 || h->ne[3] != 1 || msg->ne[2] != 1 || msg->ne[3] != 1 ||
        w_down->ne[0] != 2 * n_embd || w_down->ne[2] != 1 || w_down->ne[3] != 1 ||
        dst->ne[0] != rank || dst->ne[1] != n_tokens || dst->ne[2] != 1 || dst->ne[3] != 1 ||
        ((((uintptr_t) h->data)      & 15u) != 0u) ||
        ((((uintptr_t) msg->data)    & 15u) != 0u) ||
        ((((uintptr_t) w_down->data) & 15u) != 0u) ||
        zaya_tensors_overlap(dst, h) || zaya_tensors_overlap(dst, msg)) {
        return false;
    }
    const dim3 grid((unsigned int) rank, (unsigned int) n_tokens);
    k_inkling_msg_down_f32<256><<<grid, 256, 0, ctx.stream()>>>(
        (const float *) h->data,
        (const float *) msg->data,
        (const float *) w_down->data,
        (float       *) dst->data,
        n_embd, rank, eps_h, eps_m);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// ------------------------------------------------------------------------------------------------
// Fused Inkling2LoopMessageGate M2: (h - tanh(w_fg @ low) * h) + tanh(w_mg @ low) * msg
// ------------------------------------------------------------------------------------------------

template <int SW>
static __global__ void k_inkling_msg_gate_proj_f32(
        const float * __restrict__ h,
        const float * __restrict__ msg,
        const float * __restrict__ low,
        const float * __restrict__ w_fg,
        const float * __restrict__ w_mg,
        float       * __restrict__ dst,
        const int64_t n_embd,
        const int64_t rank) {
    extern __shared__ float4 s_low4[];
    constexpr int BLOCK_SIZE = 256;
    constexpr int RPB        = BLOCK_SIZE / SW;
    const int     tid        = (int) threadIdx.x;
    const int     sub_row    = tid / SW;
    const int     sub_lane   = tid & (SW - 1);
    const int64_t r          = (int64_t) blockIdx.x * RPB + sub_row;
    const int64_t t          = (int64_t) blockIdx.y;

    const int64_t  rank4 = rank >> 2;
    const float4 * l4    = (const float4 *) (low + (size_t) t * (size_t) rank);
    for (int64_t i = tid; i < rank4; i += BLOCK_SIZE) {
        s_low4[i] = l4[i];
    }
    __syncthreads();

    if (r >= n_embd) {
        return;
    }

    const float4 * wf4 = (const float4 *) (w_fg + (size_t) r * (size_t) rank);
    const float4 * wm4 = (const float4 *) (w_mg + (size_t) r * (size_t) rank);
    float fg_acc = 0.0f;
    float mg_acc = 0.0f;
    for (int64_t i = sub_lane; i < rank4; i += SW) {
        const float4 lv = s_low4[i];
        const float4 fv = wf4[i];
        const float4 mv = wm4[i];
        fg_acc = fmaf(fv.x, lv.x, fg_acc); fg_acc = fmaf(fv.y, lv.y, fg_acc);
        fg_acc = fmaf(fv.z, lv.z, fg_acc); fg_acc = fmaf(fv.w, lv.w, fg_acc);
        mg_acc = fmaf(mv.x, lv.x, mg_acc); mg_acc = fmaf(mv.y, lv.y, mg_acc);
        mg_acc = fmaf(mv.z, lv.z, mg_acc); mg_acc = fmaf(mv.w, lv.w, mg_acc);
    }
    fg_acc = bitcos_subwarp_reduce_sum<SW>(fg_acc);
    mg_acc = bitcos_subwarp_reduce_sum<SW>(mg_acc);

    if (sub_lane == 0) {
        const size_t idx = (size_t) t * (size_t) n_embd + (size_t) r;
        const float hv = h[idx];
        const float mv = msg[idx];
        dst[idx] = (hv - tanhf(fg_acc) * hv) + tanhf(mg_acc) * mv;
    }
}

bool ggml_cuda_op_inkling_msg_gate_proj(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * h,
        const ggml_tensor         * msg,
        const ggml_tensor         * low,
        const ggml_tensor         * w_fg,
        const ggml_tensor         * w_mg,
        ggml_tensor               * dst) {
    if (!h || !msg || !low || !w_fg || !w_mg || !dst ||
        h->type != GGML_TYPE_F32 || msg->type != GGML_TYPE_F32 || low->type != GGML_TYPE_F32 ||
        w_fg->type != GGML_TYPE_F32 || w_mg->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(h) || !ggml_is_contiguous(msg) || !ggml_is_contiguous(low) ||
        !ggml_is_contiguous(w_fg) || !ggml_is_contiguous(w_mg) || !ggml_is_contiguous(dst) ||
        !ggml_are_same_shape(h, msg) || !ggml_are_same_shape(h, dst)) {
        return false;
    }
    const int64_t n_embd   = h->ne[0];
    const int64_t n_tokens = h->ne[1];
    const int64_t rank     = low->ne[0];
    if (n_tokens <= 0 || n_tokens > 8 || n_embd <= 0 || rank <= 0 || rank > 1024 || (rank & 3) != 0 ||
        h->ne[2] != 1 || h->ne[3] != 1 ||
        low->ne[1] != n_tokens || low->ne[2] != 1 || low->ne[3] != 1 ||
        w_fg->ne[0] != rank || w_fg->ne[1] != n_embd || w_fg->ne[2] != 1 || w_fg->ne[3] != 1 ||
        w_mg->ne[0] != rank || w_mg->ne[1] != n_embd || w_mg->ne[2] != 1 || w_mg->ne[3] != 1 ||
        ((((uintptr_t) low->data)  & 15u) != 0u) ||
        ((((uintptr_t) w_fg->data) & 15u) != 0u) ||
        ((((uintptr_t) w_mg->data) & 15u) != 0u) ||
        zaya_tensors_overlap(dst, low) ||
        (zaya_tensors_overlap(dst, h) && dst->data != h->data) ||
        (zaya_tensors_overlap(dst, msg) && dst->data != msg->data)) {
        return false;
    }
    const size_t smem_bytes = (size_t) rank * sizeof(float);
    const int64_t rank4 = rank >> 2;
    if (rank4 >= 16) {
        constexpr int SW = 16;
        constexpr int RPB = 256 / SW;
        const dim3 grid((unsigned int) ((n_embd + RPB - 1) / RPB), (unsigned int) n_tokens);
        k_inkling_msg_gate_proj_f32<SW><<<grid, 256, smem_bytes, ctx.stream()>>>(
            (const float *) h->data, (const float *) msg->data, (const float *) low->data,
            (const float *) w_fg->data, (const float *) w_mg->data, (float *) dst->data,
            n_embd, rank);
    } else {
        constexpr int SW = 8;
        constexpr int RPB = 256 / SW;
        const dim3 grid((unsigned int) ((n_embd + RPB - 1) / RPB), (unsigned int) n_tokens);
        k_inkling_msg_gate_proj_f32<SW><<<grid, 256, smem_bytes, ctx.stream()>>>(
            (const float *) h->data, (const float *) msg->data, (const float *) low->data,
            (const float *) w_fg->data, (const float *) w_mg->data, (float *) dst->data,
            n_embd, rank);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// ------------------------------------------------------------------------------------------------
// Fused Inkling bs=1 Flash-Attention Decode (hd == 128, F16 KV, transposed V_p):
//   QK^T + rel_proj @ rel_states + relpos gather/valid + mask + per-token sink online softmax + V@P
// Uses 16-lane coalesced half2 V_p loads (1 full 64B cache line per half-warp, zero stride waste)
// and Split-KV parallelism across all CUs when n_kv > 128.
// ------------------------------------------------------------------------------------------------

template <bool SPLIT_KV, int GQA>
static __global__ void k_inkling_flash_attn_bs1_f32(
        const char    * __restrict__ K_p,
        const char    * __restrict__ Q_p,
        const char    * __restrict__ V_p,
        const float   * __restrict__ rel_proj,
        const float   * __restrict__ rel_states,
        const int32_t * __restrict__ rel_idx,
        const float   * __restrict__ rel_valid,
        const char    * __restrict__ kq_mask,
        const float   * __restrict__ sink_raw,
        float         * __restrict__ attn_out,
        float         * __restrict__ split_buf,
        const int64_t n_kv,
        const int64_t nh,
        const int64_t nh_kv,
        const int64_t d_rel,
        const int64_t rel_ext,
        const int     n_splits,
        const size_t  k_nb1,
        const size_t  k_nb2,
        const size_t  q_nb2,
        const size_t  v_nb1,
        const size_t  v_nb2,
        const int64_t m_ne0,
        const int64_t m_ne2,
        const size_t  m_nb0,
        const size_t  m_nb2,
        const bool    m_f16,
        const float   kq_scale) {
    constexpr int HD     = 128;
    constexpr int TILE_J = 32;
    constexpr int NWARPS = HD / WARP_SIZE;

    const int grp     = (int) blockIdx.x;
    const int sp_id   = SPLIT_KV ? (int) blockIdx.y : 0;
    const int tid     = (int) threadIdx.x; // 0..127
    const int wid     = tid / WARP_SIZE;
    const int lane    = tid % WARP_SIZE;
    const int hw_id   = tid >> 4;          // 0..7 (8 half-warps of 16 lanes)
    const int hlane   = tid & 15;          // 0..15
    const int sub32_id   = tid >> 5;       // 0..3 (32-lane subwarps for portable softmax)
    const int sub32_lane = tid & 31;       // 0..31

    const int h0   = (GQA > 1) ? (grp * GQA) : grp;
    const int kv_h = (GQA > 1) ? grp : (int) ((int64_t) grp * nh_kv / nh);
    if (h0 + GQA > nh) {
        return;
    }

    __shared__ float s_q[GQA][HD];
    __shared__ float s_rel[GQA][32];
    __shared__ float s_scores[GQA][TILE_J];
    __shared__ float s_mask[TILE_J];
    __shared__ float s_p[GQA][TILE_J];
    __shared__ float s_alpha[GQA];
    __shared__ float s_m_cur[GQA];
    __shared__ float s_l_cur[GQA];
    __shared__ int   s_any_valid;

    // Each thread (hw_id, hlane) owns scalar accumulator for d = hw_id * 16 + hlane == tid (ZERO scratch spills!)
    float acc_r[GQA];
    #pragma unroll
    for (int g = 0; g < GQA; ++g) {
        const int h = h0 + g;
        const float * q_row = (const float *) (Q_p + (size_t) h * q_nb2);
        s_q[g][tid] = q_row[tid];
        if (tid < d_rel) {
            s_rel[g][tid] = rel_states[(size_t) h * (size_t) d_rel + (size_t) tid];
        }
        if (tid == 0) {
            s_m_cur[g] = (sp_id == 0) ? sink_raw[h] : -INFINITY;
            s_l_cur[g] = (sp_id == 0) ? 1.0f        : 0.0f;
        }
        acc_r[g] = 0.0f;
    }
    __syncthreads();

    const int64_t n_tiles_total = (n_kv + TILE_J - 1) / TILE_J;
    const int64_t t_per_split   = SPLIT_KV ? ((n_tiles_total + n_splits - 1) / n_splits) : n_tiles_total;
    const int64_t j_begin       = (int64_t) sp_id * t_per_split * TILE_J;
    const int64_t j_end_raw     = j_begin + t_per_split * TILE_J;
    const int64_t j_end         = (j_end_raw < n_kv) ? j_end_raw : n_kv;

    const char * k_head = K_p + (size_t) kv_h * k_nb2;
    const char * v_head = V_p + (size_t) kv_h * v_nb2;
    const char * m_head = kq_mask + (size_t) (h0 % m_ne2) * m_nb2;

    for (int64_t j0 = j_begin; j0 < j_end; j0 += TILE_J) {
        const int tile_cnt = (int) ((j_end - j0 < TILE_J) ? (j_end - j0) : TILE_J);

        // Pre-screen kq_mask for this 32-element tile: skip all-masked (-INF) padding/SWA tiles
        // without touching K_p, V_p, or rel_proj!
        if (tid == 0) {
            s_any_valid = 0;
        }
        __syncthreads();
        if (tid < tile_cnt) {
            const int64_t j  = j0 + tid;
            const char  * mp = m_head + (size_t) (j % m_ne0) * m_nb0;
            const float   mv = m_f16 ? __half2float(*(const half *) mp) : *(const float *) mp;
            s_mask[tid] = mv;
            if (mv > -1e30f) {
                s_any_valid = 1;
            }
        }
        __syncthreads();
        if (!s_any_valid) {
            continue;
        }

        // Step A: load K_p & rel_proj ONCE per KV head and dot against all GQA Q-heads
        for (int jj = wid; jj < tile_cnt; jj += NWARPS) {
            const float mv = s_mask[jj];
            if (mv <= -1e30f) {
                if (lane == 0) {
                    #pragma unroll
                    for (int g = 0; g < GQA; ++g) {
                        s_scores[g][jj] = -INFINITY;
                    }
                }
                continue;
            }
            const int64_t j = j0 + jj;
            const half * k_row = (const half *) (k_head + (size_t) j * k_nb1);
            float kq_dot[GQA];
            #pragma unroll
            for (int g = 0; g < GQA; ++g) {
                kq_dot[g] = 0.0f;
            }
            if ((((uintptr_t) k_row) & 7u) == 0u) {
                const uint2 * k4 = (const uint2 *) k_row;
                for (int c4 = lane; c4 < 32; c4 += WARP_SIZE) {
                    const uint2 kv = k4[c4];
                    __half2 h01, h23;
                    memcpy(&h01, &kv.x, sizeof(h01));
                    memcpy(&h23, &kv.y, sizeof(h23));
                    const float2 f01 = __half22float2(h01);
                    const float2 f23 = __half22float2(h23);
                    const int d0 = c4 << 2;
                    #pragma unroll
                    for (int g = 0; g < GQA; ++g) {
                        kq_dot[g] = fmaf(f01.x, s_q[g][d0 + 0], kq_dot[g]);
                        kq_dot[g] = fmaf(f01.y, s_q[g][d0 + 1], kq_dot[g]);
                        kq_dot[g] = fmaf(f23.x, s_q[g][d0 + 2], kq_dot[g]);
                        kq_dot[g] = fmaf(f23.y, s_q[g][d0 + 3], kq_dot[g]);
                    }
                }
            } else {
                for (int d = lane; d < HD; d += WARP_SIZE) {
                    const float kv = __half2float(k_row[d]);
                    #pragma unroll
                    for (int g = 0; g < GQA; ++g) {
                        kq_dot[g] = fmaf(kv, s_q[g][d], kq_dot[g]);
                    }
                }
            }

            const int32_t ridx = rel_idx[j];
            const float   rv   = rel_valid[j];
            const float   rp_v = (ridx >= 0 && ridx < rel_ext && lane < d_rel)
                    ? rel_proj[(size_t) ridx * (size_t) d_rel + (size_t) lane] : 0.0f;
            #pragma unroll
            for (int g = 0; g < GQA; ++g) {
                const float kd = warp_reduce_sum(kq_dot[g]);
                const float rd = warp_reduce_sum((lane < d_rel) ? (rp_v * s_rel[g][lane]) : 0.0f);
                if (lane == 0) {
                    s_scores[g][jj] = kq_scale * kd + rv * rd + mv;
                }
            }
        }
        __syncthreads();

        // Step B: 32-lane parallel online softmax across all GQA Q-heads simultaneously
        if (sub32_id < GQA) {
            const int   g      = sub32_id;
            const float score  = (sub32_lane < tile_cnt) ? s_scores[g][sub32_lane] : -INFINITY;
            const float m_tile = bitcos_subwarp_reduce_max<32>(score);
            const float m_old  = s_m_cur[g];
            const float l_old  = s_l_cur[g];
            const float m_new  = fmaxf(m_old, m_tile);
            const float alpha  = (l_old > 0.0f && m_new > -1e30f) ? expf(m_old - m_new) : 0.0f;
            const float p      = (sub32_lane < tile_cnt && score > -1e30f) ? expf(score - m_new) : 0.0f;
            s_p[g][sub32_lane] = p;
            const float sum_p  = bitcos_subwarp_reduce_sum<32>(p);
            if (sub32_lane == 0) {
                s_alpha[g] = alpha;
                s_m_cur[g] = m_new;
                s_l_cur[g] = l_old * alpha + sum_p;
            }
        }
        __syncthreads();

        // Step C: 16-lane coalesced half2 V_p loaded ONCE per KV head; lane hlane owns d = hw_id*16 + hlane == tid
        float alpha_g[GQA], p0_g[GQA], p1_g[GQA];
        #pragma unroll
        for (int g = 0; g < GQA; ++g) {
            alpha_g[g] = s_alpha[g];
            p0_g[g]    = s_p[g][hlane * 2 + 0];
            p1_g[g]    = s_p[g][hlane * 2 + 1];
        }
        const bool full_tile = (tile_cnt == TILE_J);
        #pragma unroll 4
        for (int d_it = 0; d_it < 16; ++d_it) {
            const int d = hw_id * 16 + d_it;
            const half * v_row = ((const half *) (v_head + (size_t) d * v_nb1)) + j0;
            float v0 = 0.0f, v1 = 0.0f;
            if (full_tile && ((((uintptr_t) v_row) & 3u) == 0u)) {
                const __half2 h2 = ((const __half2 *) v_row)[hlane];
                const float2  f2 = __half22float2(h2);
                v0 = f2.x;
                v1 = f2.y;
            } else {
                const int j_a = hlane * 2 + 0;
                const int j_b = hlane * 2 + 1;
                if (j_a < tile_cnt) { v0 = __half2float(v_row[j_a]); }
                if (j_b < tile_cnt) { v1 = __half2float(v_row[j_b]); }
            }
            #pragma unroll
            for (int g = 0; g < GQA; ++g) {
                float v_dot = fmaf(v0, p0_g[g], v1 * p1_g[g]);
                v_dot = bitcos_subwarp_reduce_sum<16>(v_dot);
                if (hlane == d_it) {
                    acc_r[g] = fmaf(acc_r[g], alpha_g[g], v_dot);
                }
            }
        }
    }

    if constexpr (SPLIT_KV) {
        #pragma unroll
        for (int g = 0; g < GQA; ++g) {
            float * slot = split_buf + (size_t) ((h0 + g) * n_splits + sp_id) * 130u;
            if (tid == 0) {
                slot[0] = s_m_cur[g];
                slot[1] = s_l_cur[g];
            }
            slot[2 + tid] = acc_r[g];
        }
    } else {
        #pragma unroll
        for (int g = 0; g < GQA; ++g) {
            const float inv_l = 1.0f / s_l_cur[g];
            attn_out[(size_t) (h0 + g) * HD + (size_t) tid] = acc_r[g] * inv_l;
        }
    }
}

static __global__ void k_inkling_flash_attn_reduce_f32(
        const float * __restrict__ split_buf,
        float       * __restrict__ attn_out,
        const int64_t nh,
        const int     n_splits) {
    constexpr int HD = 128;
    const int h   = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    if (h >= nh) {
        return;
    }

    __shared__ float s_w[32];
    __shared__ float s_inv_l;

    if (tid < 32) {
        const float * slot = (tid < n_splits) ? (split_buf + (size_t) (h * n_splits + tid) * 130u) : nullptr;
        const float   ls   = (slot != nullptr) ? slot[1] : 0.0f;
        const float   ms   = (ls > 0.0f) ? slot[0] : -INFINITY;
        const float   m_max = bitcos_subwarp_reduce_max<32>(ms);
        const float   ws    = (ls > 0.0f) ? expf(ms - m_max) : 0.0f;
        s_w[tid] = ws;
        const float l_tot = bitcos_subwarp_reduce_sum<32>(ls * ws);
        if (tid == 0) {
            s_inv_l = 1.0f / l_tot;
        }
    }
    __syncthreads();

    float acc = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float ws = s_w[s];
        if (ws != 0.0f) {
            const float * slot = split_buf + (size_t) (h * n_splits + s) * 130u;
            acc = fmaf(ws, slot[2 + tid], acc);
        }
    }
    attn_out[(size_t) h * HD + (size_t) tid] = acc * s_inv_l;
}

bool ggml_cuda_op_inkling_flash_attn_bs1(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * K_p,
        const ggml_tensor         * Q_p,
        const ggml_tensor         * V_p,
        float                       kq_scale,
        const ggml_tensor         * rel_proj,
        const ggml_tensor         * rel_states,
        const ggml_tensor         * rel_idx,
        const ggml_tensor         * rel_valid,
        const ggml_tensor         * kq_mask,
        const ggml_tensor         * sink_raw,
        ggml_tensor               * attn_out) {
    if (!K_p || !Q_p || !V_p || !rel_proj || !rel_states || !rel_idx || !rel_valid || !kq_mask || !sink_raw || !attn_out ||
        K_p->type != GGML_TYPE_F16 || Q_p->type != GGML_TYPE_F32 || V_p->type != GGML_TYPE_F16 ||
        rel_proj->type != GGML_TYPE_F32 || rel_states->type != GGML_TYPE_F32 ||
        rel_idx->type != GGML_TYPE_I32 || rel_valid->type != GGML_TYPE_F32 ||
        (kq_mask->type != GGML_TYPE_F32 && kq_mask->type != GGML_TYPE_F16) ||
        sink_raw->type != GGML_TYPE_F32 || attn_out->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t hd      = Q_p->ne[0];
    const int64_t n_tps   = Q_p->ne[1];
    const int64_t nh      = Q_p->ne[2];
    const int64_t n_str   = Q_p->ne[3];
    const int64_t n_kv    = K_p->ne[1];
    const int64_t nh_kv   = K_p->ne[2];
    const int64_t d_rel   = rel_proj->ne[0];
    const int64_t rel_ext = rel_proj->ne[1];
    if (hd != 128 || n_tps != 1 || n_str != 1 || n_kv <= 0 || nh <= 0 || nh_kv <= 0 || (nh % nh_kv) != 0 ||
        d_rel <= 0 || d_rel > 32 || rel_ext <= 0 ||
        K_p->ne[0] != hd || K_p->ne[3] != 1 || K_p->nb[0] != sizeof(half) ||
        Q_p->nb[0] != sizeof(float) ||
        V_p->ne[0] != n_kv || V_p->ne[1] != hd || V_p->ne[2] != nh_kv || V_p->ne[3] != 1 || V_p->nb[0] != sizeof(half) ||
        !ggml_is_contiguous(rel_proj) || !ggml_is_contiguous(rel_states) ||
        !ggml_is_contiguous(rel_idx) || !ggml_is_contiguous(rel_valid) ||
        !ggml_is_contiguous(sink_raw) || !ggml_is_contiguous(attn_out) ||
        rel_states->ne[0] != d_rel || rel_states->ne[1] != nh || rel_states->ne[2] != 1 || rel_states->ne[3] != 1 ||
        rel_idx->ne[0] != n_kv || rel_idx->ne[1] != 1 ||
        ggml_nelements(rel_valid) != n_kv ||
        sink_raw->ne[0] != nh || sink_raw->ne[1] != 1 ||
        attn_out->ne[0] != hd * nh || attn_out->ne[1] != 1 || attn_out->ne[2] != 1 || attn_out->ne[3] != 1) {
        return false;
    }

    const bool use_gqa3 = ((nh / nh_kv) == 3) && (kq_mask->ne[2] == 1);
    const int  n_splits = (n_kv <= 256) ? 1 : (n_kv <= 1024 ? 8 : (n_kv <= 4096 ? 16 : 32));
    const bool need_stage = (n_splits == 1) && (
        (zaya_tensors_overlap(attn_out, Q_p) && attn_out->data != Q_p->data) ||
        zaya_tensors_overlap(attn_out, rel_states) ||
        zaya_tensors_overlap(attn_out, sink_raw));
    ggml_cuda_pool_alloc<float> staged_out(ctx.pool(), need_stage ? (size_t) (hd * nh) : 0u);
    float * out_ptr = need_stage ? staged_out.ptr : (float *) attn_out->data;
    if (n_splits == 1) {
        k_inkling_flash_attn_bs1_f32<false, 1><<<(unsigned int) nh, 128, 0, ctx.stream()>>>(
            (const char    *) K_p->data,
            (const char    *) Q_p->data,
            (const char    *) V_p->data,
            (const float   *) rel_proj->data,
            (const float   *) rel_states->data,
            (const int32_t *) rel_idx->data,
            (const float   *) rel_valid->data,
            (const char    *) kq_mask->data,
            (const float   *) sink_raw->data,
            out_ptr,
            nullptr,
            n_kv, nh, nh_kv, d_rel, rel_ext, 1,
            K_p->nb[1], K_p->nb[2], Q_p->nb[2], V_p->nb[1], V_p->nb[2],
            kq_mask->ne[0], kq_mask->ne[2], kq_mask->nb[0], kq_mask->nb[2],
            kq_mask->type == GGML_TYPE_F16, kq_scale);
        if (need_stage) {
            CUDA_CHECK(cudaMemcpyAsync(attn_out->data, out_ptr, (size_t) (hd * nh) * sizeof(float), cudaMemcpyDeviceToDevice, ctx.stream()));
        }
    } else {
        ggml_cuda_pool_alloc<float> split_buf(ctx.pool(), (size_t) nh * (size_t) n_splits * 130u);
        if (use_gqa3) {
            const dim3 grid((unsigned int) nh_kv, (unsigned int) n_splits);
            k_inkling_flash_attn_bs1_f32<true, 3><<<grid, 128, 0, ctx.stream()>>>(
                (const char    *) K_p->data,
                (const char    *) Q_p->data,
                (const char    *) V_p->data,
                (const float   *) rel_proj->data,
                (const float   *) rel_states->data,
                (const int32_t *) rel_idx->data,
                (const float   *) rel_valid->data,
                (const char    *) kq_mask->data,
                (const float   *) sink_raw->data,
                (float         *) attn_out->data,
                split_buf.ptr,
                n_kv, nh, nh_kv, d_rel, rel_ext, n_splits,
                K_p->nb[1], K_p->nb[2], Q_p->nb[2], V_p->nb[1], V_p->nb[2],
                kq_mask->ne[0], kq_mask->ne[2], kq_mask->nb[0], kq_mask->nb[2],
                kq_mask->type == GGML_TYPE_F16, kq_scale);
        } else {
            const dim3 grid((unsigned int) nh, (unsigned int) n_splits);
            k_inkling_flash_attn_bs1_f32<true, 1><<<grid, 128, 0, ctx.stream()>>>(
                (const char    *) K_p->data,
                (const char    *) Q_p->data,
                (const char    *) V_p->data,
                (const float   *) rel_proj->data,
                (const float   *) rel_states->data,
                (const int32_t *) rel_idx->data,
                (const float   *) rel_valid->data,
                (const char    *) kq_mask->data,
                (const float   *) sink_raw->data,
                (float         *) attn_out->data,
                split_buf.ptr,
                n_kv, nh, nh_kv, d_rel, rel_ext, n_splits,
                K_p->nb[1], K_p->nb[2], Q_p->nb[2], V_p->nb[1], V_p->nb[2],
                kq_mask->ne[0], kq_mask->ne[2], kq_mask->nb[0], kq_mask->nb[2],
                kq_mask->type == GGML_TYPE_F16, kq_scale);
        }
        k_inkling_flash_attn_reduce_f32<<<(unsigned int) nh, 128, 0, ctx.stream()>>>(
            split_buf.ptr, (float *) attn_out->data, nh, n_splits);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// ------------------------------------------------------------------------------------------------
// Fused BF16 MatVec + Sigmoid + Elementwise Mul: dst[r, t] = other[r, t] * sigmoid(W_bf16[r] @ x[t])
// ------------------------------------------------------------------------------------------------

template <int ROWS_PER_BLOCK>
static __global__ void k_bf16_matvec_sigmoid_mul_f32(
        const nv_bfloat16 * __restrict__ w,
        const float       * __restrict__ x,
        const float       * __restrict__ other,
        float             * __restrict__ dst,
        const int64_t ncols,
        const int64_t nrows) {
    const int     warp_id = (int) (threadIdx.x / WARP_SIZE);
    const int     lane_id = (int) (threadIdx.x % WARP_SIZE);
    const int64_t row     = (int64_t) blockIdx.x * ROWS_PER_BLOCK + warp_id;
    const int64_t t       = (int64_t) blockIdx.y;
    if (row >= nrows) {
        return;
    }

    const uint4  * w8 = (const uint4  *) (w + (size_t) row * (size_t) ncols);
    const float4 * x4 = (const float4 *) (x + (size_t) t   * (size_t) ncols);
    const int64_t  n8 = ncols >> 3;

    float acc = 0.0f;
    int64_t c8 = lane_id;
    for (; c8 + WARP_SIZE < n8; c8 += 2 * WARP_SIZE) {
        const uint4  wv0 = w8[c8];
        const uint4  wv1 = w8[c8 + WARP_SIZE];
        const float4 x00 = x4[c8 * 2 + 0];
        const float4 x01 = x4[c8 * 2 + 1];
        const float4 x10 = x4[(c8 + WARP_SIZE) * 2 + 0];
        const float4 x11 = x4[(c8 + WARP_SIZE) * 2 + 1];
        acc = fmaf(__uint_as_float(wv0.x << 16),         x00.x, acc);
        acc = fmaf(__uint_as_float(wv0.x & 0xFFFF0000u), x00.y, acc);
        acc = fmaf(__uint_as_float(wv0.y << 16),         x00.z, acc);
        acc = fmaf(__uint_as_float(wv0.y & 0xFFFF0000u), x00.w, acc);
        acc = fmaf(__uint_as_float(wv0.z << 16),         x01.x, acc);
        acc = fmaf(__uint_as_float(wv0.z & 0xFFFF0000u), x01.y, acc);
        acc = fmaf(__uint_as_float(wv0.w << 16),         x01.z, acc);
        acc = fmaf(__uint_as_float(wv0.w & 0xFFFF0000u), x01.w, acc);
        acc = fmaf(__uint_as_float(wv1.x << 16),         x10.x, acc);
        acc = fmaf(__uint_as_float(wv1.x & 0xFFFF0000u), x10.y, acc);
        acc = fmaf(__uint_as_float(wv1.y << 16),         x10.z, acc);
        acc = fmaf(__uint_as_float(wv1.y & 0xFFFF0000u), x10.w, acc);
        acc = fmaf(__uint_as_float(wv1.z << 16),         x11.x, acc);
        acc = fmaf(__uint_as_float(wv1.z & 0xFFFF0000u), x11.y, acc);
        acc = fmaf(__uint_as_float(wv1.w << 16),         x11.z, acc);
        acc = fmaf(__uint_as_float(wv1.w & 0xFFFF0000u), x11.w, acc);
    }
    if (c8 < n8) {
        const uint4  wv = w8[c8];
        const float4 x0 = x4[c8 * 2 + 0];
        const float4 x1 = x4[c8 * 2 + 1];
        acc = fmaf(__uint_as_float(wv.x << 16),         x0.x, acc);
        acc = fmaf(__uint_as_float(wv.x & 0xFFFF0000u), x0.y, acc);
        acc = fmaf(__uint_as_float(wv.y << 16),         x0.z, acc);
        acc = fmaf(__uint_as_float(wv.y & 0xFFFF0000u), x0.w, acc);
        acc = fmaf(__uint_as_float(wv.z << 16),         x1.x, acc);
        acc = fmaf(__uint_as_float(wv.z & 0xFFFF0000u), x1.y, acc);
        acc = fmaf(__uint_as_float(wv.w << 16),         x1.z, acc);
        acc = fmaf(__uint_as_float(wv.w & 0xFFFF0000u), x1.w, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane_id == 0) {
        const size_t idx = (size_t) t * (size_t) nrows + (size_t) row;
        const float sig = 1.0f / (1.0f + expf(-acc));
        dst[idx] = other[idx] * sig;
    }
}

bool ggml_cuda_op_bf16_matvec_sigmoid_mul(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * w_bf16,
        const ggml_tensor         * x,
        const ggml_tensor         * other,
        ggml_tensor               * dst) {
    if (!w_bf16 || !x || !other || !dst ||
        w_bf16->type != GGML_TYPE_BF16 || x->type != GGML_TYPE_F32 ||
        other->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(w_bf16) || !ggml_is_contiguous(x) ||
        !ggml_is_contiguous(other) || !ggml_is_contiguous(dst) ||
        !ggml_are_same_shape(other, dst)) {
        return false;
    }
    const int64_t ncols    = w_bf16->ne[0];
    const int64_t nrows    = w_bf16->ne[1];
    const int64_t n_tokens = x->ne[1];
    if (n_tokens <= 0 || n_tokens > 8 || ncols <= 0 || (ncols & 7) != 0 || nrows <= 0 ||
        w_bf16->ne[2] != 1 || w_bf16->ne[3] != 1 ||
        x->ne[0] != ncols || x->ne[2] != 1 || x->ne[3] != 1 ||
        dst->ne[0] != nrows || dst->ne[1] != n_tokens || dst->ne[2] != 1 || dst->ne[3] != 1 ||
        ((((uintptr_t) w_bf16->data) & 15u) != 0u) ||
        ((((uintptr_t) x->data)      & 15u) != 0u)) {
        return false;
    }
    constexpr int RPB = 4;
    const dim3 grid((unsigned int) ((nrows + RPB - 1) / RPB), (unsigned int) n_tokens);
    k_bf16_matvec_sigmoid_mul_f32<RPB><<<grid, RPB * WARP_SIZE, 0, ctx.stream()>>>(
        (const nv_bfloat16 *) w_bf16->data,
        (const float       *) x->data,
        (const float       *) other->data,
        (float             *) dst->data,
        ncols, nrows);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// ------------------------------------------------------------------------------------------------
// Fused Shared-Input Multi-Output MatVec (2..5 BF16/F32 weight matrices sharing F32 input x)
// Eliminates redundant kernel launches and keeps x hot in L1/L2 across Q+Rel+Sink (+K+V).
// ------------------------------------------------------------------------------------------------

static constexpr int MULTI_MATVEC_MAX_PROJ = 5;

struct MultiMatVecArgs {
    const char * w[MULTI_MATVEC_MAX_PROJ];
    float      * dst[MULTI_MATVEC_MAX_PROJ];
    int64_t      nrows[MULTI_MATVEC_MAX_PROJ];
    int64_t      row_off[MULTI_MATVEC_MAX_PROJ + 1];
    int          is_f32[MULTI_MATVEC_MAX_PROJ];
    int          n_proj;
};

template <int ROWS_PER_BLOCK>
static __global__ void k_bf16_multi_matvec_f32(
        const float * __restrict__ x,
        const int64_t              ncols,
        const MultiMatVecArgs      args) {
    const int     warp_id = (int) (threadIdx.x / WARP_SIZE);
    const int     lane_id = (int) (threadIdx.x % WARP_SIZE);
    const int64_t g_row   = (int64_t) blockIdx.x * ROWS_PER_BLOCK + warp_id;
    const int64_t t       = (int64_t) blockIdx.y;
    if (g_row >= args.row_off[args.n_proj]) {
        return;
    }

    int p = 0;
    #pragma unroll
    for (int k = 1; k < MULTI_MATVEC_MAX_PROJ; ++k) {
        if (k < args.n_proj && g_row >= args.row_off[k]) {
            p = k;
        }
    }
    const int64_t row = g_row - args.row_off[p];
    const float4 * x4 = (const float4 *) (x + (size_t) t * (size_t) ncols);
    float acc = 0.0f;

    if (args.is_f32[p]) {
        const float4 * w4 = (const float4 *) (args.w[p] + (size_t) row * (size_t) ncols * sizeof(float));
        const int64_t  n4 = ncols >> 2;
        int64_t c4 = lane_id;
        for (; c4 + WARP_SIZE < n4; c4 += 2 * WARP_SIZE) {
            const float4 wv0 = w4[c4];
            const float4 wv1 = w4[c4 + WARP_SIZE];
            const float4 x0  = x4[c4];
            const float4 x1  = x4[c4 + WARP_SIZE];
            acc = fmaf(wv0.x, x0.x, acc); acc = fmaf(wv0.y, x0.y, acc);
            acc = fmaf(wv0.z, x0.z, acc); acc = fmaf(wv0.w, x0.w, acc);
            acc = fmaf(wv1.x, x1.x, acc); acc = fmaf(wv1.y, x1.y, acc);
            acc = fmaf(wv1.z, x1.z, acc); acc = fmaf(wv1.w, x1.w, acc);
        }
        if (c4 < n4) {
            const float4 wv = w4[c4];
            const float4 xv = x4[c4];
            acc = fmaf(wv.x, xv.x, acc); acc = fmaf(wv.y, xv.y, acc);
            acc = fmaf(wv.z, xv.z, acc); acc = fmaf(wv.w, xv.w, acc);
        }
    } else {
        const uint4 * w8 = (const uint4 *) (args.w[p] + (size_t) row * (size_t) ncols * sizeof(nv_bfloat16));
        const int64_t n8 = ncols >> 3;
        int64_t c8 = lane_id;
        for (; c8 + WARP_SIZE < n8; c8 += 2 * WARP_SIZE) {
            const uint4  wv0 = w8[c8];
            const uint4  wv1 = w8[c8 + WARP_SIZE];
            const float4 x00 = x4[c8 * 2 + 0];
            const float4 x01 = x4[c8 * 2 + 1];
            const float4 x10 = x4[(c8 + WARP_SIZE) * 2 + 0];
            const float4 x11 = x4[(c8 + WARP_SIZE) * 2 + 1];
            acc = fmaf(__uint_as_float(wv0.x << 16),         x00.x, acc);
            acc = fmaf(__uint_as_float(wv0.x & 0xFFFF0000u), x00.y, acc);
            acc = fmaf(__uint_as_float(wv0.y << 16),         x00.z, acc);
            acc = fmaf(__uint_as_float(wv0.y & 0xFFFF0000u), x00.w, acc);
            acc = fmaf(__uint_as_float(wv0.z << 16),         x01.x, acc);
            acc = fmaf(__uint_as_float(wv0.z & 0xFFFF0000u), x01.y, acc);
            acc = fmaf(__uint_as_float(wv0.w << 16),         x01.z, acc);
            acc = fmaf(__uint_as_float(wv0.w & 0xFFFF0000u), x01.w, acc);
            acc = fmaf(__uint_as_float(wv1.x << 16),         x10.x, acc);
            acc = fmaf(__uint_as_float(wv1.x & 0xFFFF0000u), x10.y, acc);
            acc = fmaf(__uint_as_float(wv1.y << 16),         x10.z, acc);
            acc = fmaf(__uint_as_float(wv1.y & 0xFFFF0000u), x10.w, acc);
            acc = fmaf(__uint_as_float(wv1.z << 16),         x11.x, acc);
            acc = fmaf(__uint_as_float(wv1.z & 0xFFFF0000u), x11.y, acc);
            acc = fmaf(__uint_as_float(wv1.w << 16),         x11.z, acc);
            acc = fmaf(__uint_as_float(wv1.w & 0xFFFF0000u), x11.w, acc);
        }
        if (c8 < n8) {
            const uint4  wv = w8[c8];
            const float4 x0 = x4[c8 * 2 + 0];
            const float4 x1 = x4[c8 * 2 + 1];
            acc = fmaf(__uint_as_float(wv.x << 16),         x0.x, acc);
            acc = fmaf(__uint_as_float(wv.x & 0xFFFF0000u), x0.y, acc);
            acc = fmaf(__uint_as_float(wv.y << 16),         x0.z, acc);
            acc = fmaf(__uint_as_float(wv.y & 0xFFFF0000u), x0.w, acc);
            acc = fmaf(__uint_as_float(wv.z << 16),         x1.x, acc);
            acc = fmaf(__uint_as_float(wv.z & 0xFFFF0000u), x1.y, acc);
            acc = fmaf(__uint_as_float(wv.w << 16),         x1.z, acc);
            acc = fmaf(__uint_as_float(wv.w & 0xFFFF0000u), x1.w, acc);
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane_id == 0) {
        args.dst[p][(size_t) t * (size_t) args.nrows[p] + (size_t) row] = acc;
    }
}

bool ggml_cuda_op_bf16_multi_matvec(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * x,
        const ggml_tensor * const * weights,
        ggml_tensor       * const * dsts,
        int                         n_proj) {
    if (!x || !weights || !dsts || n_proj < 2 || n_proj > MULTI_MATVEC_MAX_PROJ ||
        x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) ||
        x->ne[2] != 1 || x->ne[3] != 1 || ((((uintptr_t) x->data) & 15u) != 0u)) {
        return false;
    }
    const int64_t ncols    = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    if (n_tokens <= 0 || n_tokens > 8 || ncols <= 0 || (ncols & 7) != 0) {
        return false;
    }
    MultiMatVecArgs args{};
    args.n_proj     = n_proj;
    args.row_off[0] = 0;
    for (int p = 0; p < n_proj; ++p) {
        const ggml_tensor * w = weights[p];
        ggml_tensor       * d = dsts[p];
        if (!w || !d ||
            (w->type != GGML_TYPE_BF16 && w->type != GGML_TYPE_F32) ||
            d->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(w) || !ggml_is_contiguous(d) ||
            w->ne[0] != ncols || w->ne[1] <= 0 || w->ne[2] != 1 || w->ne[3] != 1 ||
            d->ne[0] != w->ne[1] || d->ne[1] != n_tokens || d->ne[2] != 1 || d->ne[3] != 1 ||
            ((((uintptr_t) w->data) & 15u) != 0u) ||
            zaya_tensors_overlap(d, x)) {
            return false;
        }
        args.w[p]           = (const char *) w->data;
        args.dst[p]         = (float *) d->data;
        args.nrows[p]       = w->ne[1];
        args.is_f32[p]      = (w->type == GGML_TYPE_F32) ? 1 : 0;
        args.row_off[p + 1] = args.row_off[p] + w->ne[1];
    }
    const int64_t total_rows = args.row_off[n_proj];
    constexpr int RPB = 4;
    const int64_t gx  = (total_rows + RPB - 1) / RPB;
    if (gx <= 0 || gx > 65535) {
        return false;
    }
    const dim3 grid((unsigned int) gx, (unsigned int) n_tokens);
    k_bf16_multi_matvec_f32<RPB><<<grid, RPB * WARP_SIZE, 0, ctx.stream()>>>(
        (const float *) x->data, ncols, args);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// ------------------------------------------------------------------------------------------------
// Fused Inkling bs=1 post-projection Q / rel_states / K->cache / V->cache prep:
//   Blocks [0, nh)                 : Qcur[h]       = l2_clip(Qlin[h] * q_scale[h]) [* q_log_scale]
//   Blocks [nh, nh + nh_kv)        : K_cache[row]  = f16(l2_clip(Kconv[h]))
//   Blocks [nh + nh_kv, nh+2*nh_kv): V_cache[idx]  = f16(rms_norm(Vconv[h]))
//   Blocks [nh + 2*nh_kv, 2*nh+2*nh_kv): rel_states[h] = l2_clip(rel_lin[h] * rel_scale[h]) [* r_log_scale]
// ------------------------------------------------------------------------------------------------

static __device__ __forceinline__ float inkling_block_reduce_sum_128(float val, int tid) {
    constexpr int NWARPS = 128 / WARP_SIZE;
    __shared__ float s_wsum[4];
    const int wid  = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    float ws = warp_reduce_sum(val);
    if (lane == 0) {
        s_wsum[wid] = ws;
    }
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < NWARPS) ? s_wsum[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) {
            s_wsum[0] = tot;
        }
    }
    __syncthreads();
    return s_wsum[0];
}

static __global__ void k_inkling_qkv_prep_bs1_f32(
        const float * __restrict__ Qlin,
        const float * __restrict__ q_scale,
        const int64_t q_scale_ne1,
        const float   q_sc,
        const float   q_sb,
        const float   q_cmin,
        const float   q_cmax,
        const float * __restrict__ q_log_scale,
        float       * __restrict__ Qcur,
        const float * __restrict__ rel_lin,
        const float * __restrict__ rel_scale,
        const int64_t rel_scale_ne1,
        const float   r_sc,
        const float   r_sb,
        const float   r_cmin,
        const float   r_cmax,
        const float * __restrict__ r_log_scale,
        float       * __restrict__ rel_states,
        const float * __restrict__ Kconv,
        const float   k_sc,
        const float   k_sb,
        const float   k_cmin,
        const float   k_cmax,
        const char  * __restrict__ k_idxs,
        const bool    k_idx_i64,
        char        * __restrict__ k_cache,
        const size_t  k_nb1,
        const float * __restrict__ Vconv,
        const float   v_rms_eps,
        const char  * __restrict__ v_idxs,
        const bool    v_idx_i64,
        const bool    v_trans,
        char        * __restrict__ v_cache,
        const size_t  v_nb1,
        const int64_t nh,
        const int64_t nh_kv,
        const int64_t d_rel) {
    constexpr int HD = 128;
    const int bid = (int) blockIdx.x;
    const int tid = (int) threadIdx.x; // 0..127

    if (bid < nh) {
        const int64_t h   = bid;
        const int64_t off = h * HD + tid;
        const int64_t s_h = (q_scale_ne1 > 1) ? h : 0;
        const float   v   = Qlin[off] * q_scale[s_h * HD + tid];
        const float   ss  = inkling_block_reduce_sum_128(v * v, tid);
        const float   den = fminf(fmaxf(sqrtf(ss) * q_sc + q_sb, q_cmin), q_cmax);
        float out = v / den;
        if (q_log_scale != nullptr) {
            out *= q_log_scale[0];
        }
        Qcur[off] = out;
        return;
    }

    if (bid < nh + nh_kv) {
        const int64_t h     = bid - nh;
        const int64_t off   = h * HD + tid;
        const float   v     = Kconv[off];
        const float   ss    = inkling_block_reduce_sum_128(v * v, tid);
        const float   den   = fminf(fmaxf(sqrtf(ss) * k_sc + k_sb, k_cmin), k_cmax);
        const int64_t row_k = k_idx_i64 ? ((const int64_t *) k_idxs)[0] : (int64_t) ((const int32_t *) k_idxs)[0];
        ((half *) (k_cache + (size_t) row_k * k_nb1))[off] = __float2half(v / den);
        return;
    }

    if (bid < nh + 2 * nh_kv) {
        const int64_t h   = bid - nh - nh_kv;
        const int64_t off = h * HD + tid;
        const float   v   = Vconv[off];
        const float   ss  = inkling_block_reduce_sum_128(v * v, tid);
        const float   out = v * rsqrtf(ss * (1.0f / (float) HD) + v_rms_eps);
        if (v_trans) {
            const int64_t dst_row = v_idx_i64 ? ((const int64_t *) v_idxs)[off] : (int64_t) ((const int32_t *) v_idxs)[off];
            *(half *) (v_cache + (size_t) dst_row * v_nb1) = __float2half(out);
        } else {
            const int64_t dst_row = v_idx_i64 ? ((const int64_t *) v_idxs)[0] : (int64_t) ((const int32_t *) v_idxs)[0];
            ((half *) (v_cache + (size_t) dst_row * v_nb1))[off] = __float2half(out);
        }
        return;
    }

    const int64_t h = bid - nh - 2 * nh_kv;
    if (h < nh && tid < 32) {
        const int64_t s_h = (rel_scale_ne1 > 1) ? h : 0;
        const float   v   = (tid < d_rel) ? (rel_lin[h * d_rel + tid] * rel_scale[s_h * d_rel + tid]) : 0.0f;
        const float   ss  = bitcos_subwarp_reduce_sum<32>(v * v);
        const float   den = fminf(fmaxf(sqrtf(ss) * r_sc + r_sb, r_cmin), r_cmax);
        if (tid < d_rel) {
            float out = v / den;
            if (r_log_scale != nullptr) {
                out *= r_log_scale[0];
            }
            rel_states[h * d_rel + tid] = out;
        }
    }
}

bool ggml_cuda_op_inkling_qkv_prep_bs1(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * Qlin,
        const ggml_tensor         * q_scale,
        float                       q_sc,
        float                       q_sb,
        float                       q_cmin,
        float                       q_cmax,
        const ggml_tensor         * q_log_scale,
        ggml_tensor               * Qcur,
        const ggml_tensor         * rel_lin,
        const ggml_tensor         * rel_scale,
        float                       r_sc,
        float                       r_sb,
        float                       r_cmin,
        float                       r_cmax,
        const ggml_tensor         * r_log_scale,
        ggml_tensor               * rel_states,
        const ggml_tensor         * Kconv,
        float                       k_sc,
        float                       k_sb,
        float                       k_cmin,
        float                       k_cmax,
        const ggml_tensor         * k_idxs,
        ggml_tensor               * k_cache,
        const ggml_tensor         * Vconv,
        float                       v_rms_eps,
        const ggml_tensor         * v_idxs,
        ggml_tensor               * v_cache) {
    if (!Qlin || !q_scale || !Qcur || !rel_lin || !rel_scale || !rel_states ||
        !Kconv || !k_idxs || !k_cache || !Vconv || !v_idxs || !v_cache) {
        return false;
    }
    if (Qlin->type != GGML_TYPE_F32 || q_scale->type != GGML_TYPE_F32 || Qcur->type != GGML_TYPE_F32 ||
        rel_lin->type != GGML_TYPE_F32 || rel_scale->type != GGML_TYPE_F32 || rel_states->type != GGML_TYPE_F32 ||
        Kconv->type != GGML_TYPE_F32 || Vconv->type != GGML_TYPE_F32 ||
        k_cache->type != GGML_TYPE_F16 || v_cache->type != GGML_TYPE_F16 ||
        (k_idxs->type != GGML_TYPE_I64 && k_idxs->type != GGML_TYPE_I32) ||
        (v_idxs->type != GGML_TYPE_I64 && v_idxs->type != GGML_TYPE_I32)) {
        return false;
    }
    if (!ggml_is_contiguous(Qlin) || !ggml_is_contiguous(q_scale) || !ggml_is_contiguous(Qcur) ||
        !ggml_is_contiguous(rel_lin) || !ggml_is_contiguous(rel_scale) || !ggml_is_contiguous(rel_states) ||
        !ggml_is_contiguous(Kconv) || !ggml_is_contiguous(Vconv) ||
        !ggml_is_contiguous(k_idxs) || !ggml_is_contiguous(v_idxs) ||
        k_cache->nb[0] != sizeof(half) || v_cache->nb[0] != sizeof(half)) {
        return false;
    }
    const int64_t hd    = Qcur->ne[0];
    const int64_t nh    = Qcur->ne[1];
    const int64_t d_rel = rel_states->ne[0];
    if (hd != 128 || nh <= 0 || Qcur->ne[2] != 1 || Qcur->ne[3] != 1 ||
        d_rel <= 0 || d_rel > 32 || rel_states->ne[1] != nh || rel_states->ne[2] != 1 || rel_states->ne[3] != 1 ||
        ggml_nelements(Qlin) != hd * nh || ggml_nelements(rel_lin) != d_rel * nh ||
        q_scale->ne[0] != hd || (q_scale->ne[1] != nh && q_scale->ne[1] != 1) || q_scale->ne[2] != 1 || q_scale->ne[3] != 1 ||
        rel_scale->ne[0] != d_rel || (rel_scale->ne[1] != nh && rel_scale->ne[1] != 1) || rel_scale->ne[2] != 1 || rel_scale->ne[3] != 1) {
        return false;
    }
    if (Kconv->ne[1] != 1 || Kconv->ne[2] != 1 || Kconv->ne[3] != 1 || (Kconv->ne[0] % hd) != 0 ||
        Vconv->ne[0] != Kconv->ne[0] || Vconv->ne[1] != 1 || Vconv->ne[2] != 1 || Vconv->ne[3] != 1) {
        return false;
    }
    const int64_t nh_kv      = Kconv->ne[0] / hd;
    const int64_t n_embd_gqa = hd * nh_kv;
    if (nh_kv <= 0 || k_cache->ne[0] != n_embd_gqa || ggml_nelements(k_idxs) != 1) {
        return false;
    }
    const bool v_trans = (v_cache->ne[0] == 1);
    if (v_trans) {
        if (ggml_nelements(v_idxs) != n_embd_gqa) {
            return false;
        }
    } else {
        if (v_cache->ne[0] != n_embd_gqa || ggml_nelements(v_idxs) != 1) {
            return false;
        }
    }
    if (q_log_scale != nullptr && (q_log_scale->type != GGML_TYPE_F32 || ggml_nelements(q_log_scale) != 1)) {
        return false;
    }
    if (r_log_scale != nullptr && (r_log_scale->type != GGML_TYPE_F32 || ggml_nelements(r_log_scale) != 1)) {
        return false;
    }
    // Guard against cross-block races if ggml_gallocr aliases outputs with live inputs of sibling blocks
    if ((zaya_tensors_overlap(Qcur, Qlin) && Qcur->data != Qlin->data) ||
        zaya_tensors_overlap(Qcur, rel_lin) || zaya_tensors_overlap(Qcur, Kconv) || zaya_tensors_overlap(Qcur, Vconv) ||
        zaya_tensors_overlap(Qcur, rel_states) ||
        (zaya_tensors_overlap(rel_states, rel_lin) && rel_states->data != rel_lin->data) ||
        zaya_tensors_overlap(rel_states, Qlin) || zaya_tensors_overlap(rel_states, Kconv) || zaya_tensors_overlap(rel_states, Vconv)) {
        return false;
    }
    const int64_t n_blocks = 2 * nh + 2 * nh_kv;
    if (n_blocks <= 0 || n_blocks > 65535) {
        return false;
    }
    k_inkling_qkv_prep_bs1_f32<<<(unsigned int) n_blocks, 128, 0, ctx.stream()>>>(
        (const float *) Qlin->data,
        (const float *) q_scale->data, q_scale->ne[1], q_sc, q_sb, q_cmin, q_cmax,
        q_log_scale ? (const float *) q_log_scale->data : nullptr,
        (float *) Qcur->data,
        (const float *) rel_lin->data,
        (const float *) rel_scale->data, rel_scale->ne[1], r_sc, r_sb, r_cmin, r_cmax,
        r_log_scale ? (const float *) r_log_scale->data : nullptr,
        (float *) rel_states->data,
        (const float *) Kconv->data, k_sc, k_sb, k_cmin, k_cmax,
        (const char *) k_idxs->data, k_idxs->type == GGML_TYPE_I64,
        (char *) k_cache->data, k_cache->nb[1],
        (const float *) Vconv->data, v_rms_eps,
        (const char *) v_idxs->data, v_idxs->type == GGML_TYPE_I64, v_trans,
        (char *) v_cache->data, v_cache->nb[1],
        nh, nh_kv, d_rel);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// ------------------------------------------------------------------------------------------------
// Fused Inkling bs=1 MoE weighted expert sum + static causal ShortConv (k=4) + optional residual add
// ------------------------------------------------------------------------------------------------

static __global__ void k_inkling_moe_wsum_sconv_bs1_k4_f32(
        const char  * __restrict__ experts,
        const float * __restrict__ weights,
        const char  * __restrict__ conv_prev,
        const char  * __restrict__ conv_w,
        const float * __restrict__ add_res,
        char        * __restrict__ dst_slice,
        float       * __restrict__ dst_out,
        const int64_t C,
        const int     n_used,
        const size_t  exp_nb1,
        const size_t  prev_nb1,
        const size_t  w_nb1,
        const size_t  dst_s_nb1,
        const float   res_scale) {
    const int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) {
        return;
    }

    float xc = 0.0f;
    for (int e = 0; e < n_used; ++e) {
        const float * exp_row = (const float *) (experts + (size_t) e * exp_nb1);
        xc = fmaf(exp_row[c], weights[e], xc);
    }

    const float * p = (const float *) (conv_prev + (size_t) c * prev_nb1);
    const float   p0 = p[0];
    const float   p1 = p[1];
    const float   p2 = p[2];

    const float * w = (const float *) (conv_w + (size_t) c * w_nb1);
    const float   w0 = w[0];
    const float   w1 = w[1];
    const float   w2 = w[2];
    const float   w3 = w[3];

    float * ds = (float *) (dst_slice + (size_t) c * dst_s_nb1);
    ds[0] = p1;
    ds[1] = p2;
    ds[2] = xc;

    const float conv = fmaf(p0, w0, fmaf(p1, w1, fmaf(p2, w2, xc * w3)));
    const float val  = (conv + xc) * res_scale;
    dst_out[c] = add_res ? (val + add_res[c]) : val;
}

bool ggml_cuda_op_inkling_moe_wsum_sconv_bs1(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * experts,
        const ggml_tensor         * weights,
        const ggml_tensor         * conv_prev,
        const ggml_tensor         * conv_w,
        float                       res_scale,
        ggml_tensor               * dst_slice,
        ggml_tensor               * dst_out,
        const ggml_tensor         * add_res) {
    if (!experts || !weights || !conv_prev || !conv_w || !dst_slice || !dst_out ||
        experts->type != GGML_TYPE_F32 || weights->type != GGML_TYPE_F32 ||
        conv_prev->type != GGML_TYPE_F32 || conv_w->type != GGML_TYPE_F32 ||
        dst_slice->type != GGML_TYPE_F32 || dst_out->type != GGML_TYPE_F32 ||
        experts->nb[0] != sizeof(float) || conv_prev->nb[0] != sizeof(float) ||
        conv_w->nb[0] != sizeof(float) || dst_slice->nb[0] != sizeof(float) ||
        !ggml_is_contiguous(weights) || !ggml_is_contiguous(dst_out)) {
        return false;
    }
    const int64_t C      = experts->ne[0];
    const int64_t n_used = experts->ne[1];
    if (C <= 0 || n_used < 2 || n_used > 16 ||
        experts->ne[2] != 1 || experts->ne[3] != 1 ||
        ggml_nelements(weights) != n_used ||
        conv_prev->ne[0] != 3 || conv_prev->ne[1] != C || conv_prev->ne[2] != 1 || conv_prev->ne[3] != 1 ||
        conv_w->ne[0] != 4 || conv_w->ne[1] != C || conv_w->ne[2] != 1 || conv_w->ne[3] != 1 ||
        dst_slice->ne[0] != 3 || dst_slice->ne[1] != C || dst_slice->ne[2] != 1 || dst_slice->ne[3] != 1 ||
        dst_out->ne[0] != C || dst_out->ne[1] != 1 || dst_out->ne[2] != 1 || dst_out->ne[3] != 1) {
        return false;
    }
    if (add_res != nullptr &&
        (add_res->type != GGML_TYPE_F32 || !ggml_is_contiguous(add_res) || !ggml_are_same_shape(add_res, dst_out))) {
        return false;
    }
    if (zaya_tensors_overlap(dst_out, weights) ||
        zaya_tensors_overlap(dst_out, conv_prev) ||
        zaya_tensors_overlap(dst_out, conv_w) ||
        (zaya_tensors_overlap(dst_out, experts) &&
         (((uintptr_t) dst_out->data - (uintptr_t) experts->data) % experts->nb[1]) != 0) ||
        (add_res != nullptr && zaya_tensors_overlap(dst_out, add_res) && dst_out->data != add_res->data)) {
        return false;
    }
    const int     blk  = 256;
    const int64_t grid = (C + blk - 1) / blk;
    if (grid <= 0 || grid > 65535) {
        return false;
    }
    k_inkling_moe_wsum_sconv_bs1_k4_f32<<<(unsigned int) grid, blk, 0, ctx.stream()>>>(
        (const char  *) experts->data,
        (const float *) weights->data,
        (const char  *) conv_prev->data,
        (const char  *) conv_w->data,
        add_res ? (const float *) add_res->data : nullptr,
        (char        *) dst_slice->data,
        (float       *) dst_out->data,
        C, (int) n_used,
        experts->nb[1],
        conv_prev->nb[1],
        conv_w->nb[1],
        dst_slice->nb[1],
        res_scale);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static __global__ void k_add_scale_f32(
        const float * __restrict__ a,
        const float * __restrict__ b,
        float       * __restrict__ dst,
        const int64_t              n,
        const float                scale,
        const float                bias) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    dst[i] = (a[i] + b[i]) * scale + bias;
}

void ggml_cuda_op_add_scale(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * a,
        const ggml_tensor         * b,
        float                       scale,
        float                       bias,
        ggml_tensor               * dst) {
    const int64_t n = ggml_nelements(dst);
    if (n <= 0) {
        return;
    }
    k_add_scale_f32<<<(unsigned int) ((n + 255) / 256), 256u, 0, ctx.stream()>>>(
        (const float *) a->data, (const float *) b->data,
        (float *) dst->data, n, scale, bias);
    CUDA_CHECK(cudaGetLastError());
}

static __global__ void k_flatquant_ost_f32(
        const float * __restrict__ x,
        const float * __restrict__ pr,
        const float * __restrict__ pl,
        const float * __restrict__ pre_scale,
        const float * __restrict__ ost_scale,
        float       * __restrict__ dst,
        const int                  d_l,
        const int                  d_r) {
    constexpr int BLOCK_THREADS = 256;
    const int tid  = (int) threadIdx.x;
    const int t    = (int) blockIdx.x;
    const int d_in = d_l * d_r;

    const float * xt = x   + (size_t) t * (size_t) d_in;
    float       * yt = dst + (size_t) t * (size_t) d_in;

    extern __shared__ float smem[];
    float * s_x   = smem;
    float * s_mat = smem + d_in;

    // Cooperatively load x[t] (applying optional pre_scale) into s_x[d_l * d_r]
    if ((((uintptr_t) xt) & 15) == 0 && (d_in & 3) == 0 &&
        (pre_scale == nullptr || (((uintptr_t) pre_scale) & 15) == 0)) {
        const float4 * x4  = (const float4 *) xt;
        float4       * sx4 = (float4 *) s_x;
        const int      n4  = d_in >> 2;
        if (pre_scale != nullptr) {
            const float4 * ps4 = (const float4 *) pre_scale;
            for (int i = tid; i < n4; i += BLOCK_THREADS) {
                const float4 xv = x4[i];
                const float4 pv = ps4[i];
                sx4[i] = make_float4(xv.x * pv.x, xv.y * pv.y, xv.z * pv.z, xv.w * pv.w);
            }
        } else {
            for (int i = tid; i < n4; i += BLOCK_THREADS) {
                sx4[i] = x4[i];
            }
        }
    } else {
        if (pre_scale != nullptr) {
            for (int i = tid; i < d_in; i += BLOCK_THREADS) {
                s_x[i] = xt[i] * pre_scale[i];
            }
        } else {
            for (int i = tid; i < d_in; i += BLOCK_THREADS) {
                s_x[i] = xt[i];
            }
        }
    }

    // Load P_R transposed into s_mat[k * d_r + j] = pr[j * d_r + k] for unit-stride Step 1 reads
    const int pr_n = d_r * d_r;
    for (int idx = tid; idx < pr_n; idx += BLOCK_THREADS) {
        const int j = idx / d_r;
        const int k = idx - j * d_r;
        s_mat[k * d_r + j] = pr[idx];
    }
    __syncthreads();

#if WARP_SIZE == 32
    if ((d_r == 32 || d_r == 64) && d_l <= 64) {
        const int wid  = tid >> 5;
        const int lane = tid & 31;
        constexpr int N_WARPS = BLOCK_THREADS / 32; // 8

        float r0[8];
        float r1[8];
        int n_rows = 0;
        for (int row = wid; row < d_l; row += N_WARPS) {
            r0[n_rows] = 0.0f;
            r1[n_rows] = 0.0f;
            ++n_rows;
        }

        // Step 1: tmp[row, j] = sum_k s_x[row, k] * s_mat[k, j]
        if (d_r == 32) {
            for (int k = 0; k < 32; ++k) {
                const float p0 = s_mat[k * 32 + lane];
                #pragma unroll
                for (int ri = 0; ri < 8; ++ri) {
                    if (ri < n_rows) {
                        r0[ri] = fmaf(s_x[(wid + ri * N_WARPS) * 32 + k], p0, r0[ri]);
                    }
                }
            }
        } else {
            for (int k = 0; k < 64; ++k) {
                const float p0 = s_mat[k * 64 + lane];
                const float p1 = s_mat[k * 64 + lane + 32];
                #pragma unroll
                for (int ri = 0; ri < 8; ++ri) {
                    if (ri < n_rows) {
                        const float xv = s_x[(wid + ri * N_WARPS) * 64 + k];
                        r0[ri] = fmaf(xv, p0, r0[ri]);
                        r1[ri] = fmaf(xv, p1, r1[ri]);
                    }
                }
            }
        }
        __syncthreads();

        // Store tmp into s_x and load P_L (row-major) into s_mat
        if (d_r == 32) {
            for (int ri = 0; ri < n_rows; ++ri) {
                s_x[(wid + ri * N_WARPS) * 32 + lane] = r0[ri];
            }
        } else {
            for (int ri = 0; ri < n_rows; ++ri) {
                const int base = (wid + ri * N_WARPS) * 64;
                s_x[base + lane]      = r0[ri];
                s_x[base + lane + 32] = r1[ri];
            }
        }
        const int pl_n = d_l * d_l;
        if ((((uintptr_t) pl) & 15) == 0 && (pl_n & 3) == 0) {
            const float4 * pl4 = (const float4 *) pl;
            float4       * sm4 = (float4 *) s_mat;
            for (int i = tid; i < (pl_n >> 2); i += BLOCK_THREADS) {
                sm4[i] = pl4[i];
            }
        } else {
            for (int i = tid; i < pl_n; i += BLOCK_THREADS) {
                s_mat[i] = pl[i];
            }
        }
        __syncthreads();

        // Step 2: y[row, j] = (sum_m s_mat[row, m] * s_x[m, j]) * ost_scale[row, j]
        #pragma unroll
        for (int ri = 0; ri < 8; ++ri) {
            r0[ri] = 0.0f;
            r1[ri] = 0.0f;
        }
        if (d_r == 32) {
            for (int m = 0; m < d_l; ++m) {
                const float t0 = s_x[m * 32 + lane];
                #pragma unroll
                for (int ri = 0; ri < 8; ++ri) {
                    if (ri < n_rows) {
                        r0[ri] = fmaf(s_mat[(wid + ri * N_WARPS) * d_l + m], t0, r0[ri]);
                    }
                }
            }
            for (int ri = 0; ri < n_rows; ++ri) {
                const int idx = (wid + ri * N_WARPS) * 32 + lane;
                float v0 = r0[ri];
                if (ost_scale != nullptr) {
                    v0 *= ost_scale[idx];
                }
                yt[idx] = v0;
            }
        } else {
            for (int m = 0; m < d_l; ++m) {
                const float t0 = s_x[m * 64 + lane];
                const float t1 = s_x[m * 64 + lane + 32];
                #pragma unroll
                for (int ri = 0; ri < 8; ++ri) {
                    if (ri < n_rows) {
                        const float lv = s_mat[(wid + ri * N_WARPS) * d_l + m];
                        r0[ri] = fmaf(lv, t0, r0[ri]);
                        r1[ri] = fmaf(lv, t1, r1[ri]);
                    }
                }
            }
            for (int ri = 0; ri < n_rows; ++ri) {
                const int base = (wid + ri * N_WARPS) * 64;
                float v0 = r0[ri];
                float v1 = r1[ri];
                if (ost_scale != nullptr) {
                    v0 *= ost_scale[base + lane];
                    v1 *= ost_scale[base + lane + 32];
                }
                yt[base + lane]      = v0;
                yt[base + lane + 32] = v1;
            }
        }
        return;
    }
#endif

    // General path for arbitrary d_l, d_r <= 64 (d_l * d_r <= 4096 -> <= 16 outputs/thread)
    float reg[16];
    int n_out = 0;
    for (int idx = tid; idx < d_in; idx += BLOCK_THREADS) {
        const int i = idx / d_r;
        const int j = idx - i * d_r;
        const float * xi = s_x + i * d_r;
        float acc = 0.0f;
        for (int k = 0; k < d_r; ++k) {
            acc = fmaf(xi[k], s_mat[k * d_r + j], acc);
        }
        reg[n_out++] = acc;
    }
    __syncthreads();

    n_out = 0;
    for (int idx = tid; idx < d_in; idx += BLOCK_THREADS) {
        s_x[idx] = reg[n_out++];
    }
    const int pl_n = d_l * d_l;
    for (int i = tid; i < pl_n; i += BLOCK_THREADS) {
        s_mat[i] = pl[i];
    }
    __syncthreads();

    for (int idx = tid; idx < d_in; idx += BLOCK_THREADS) {
        const int i = idx / d_r;
        const int j = idx - i * d_r;
        const float * li = s_mat + i * d_l;
        float acc = 0.0f;
        for (int m = 0; m < d_l; ++m) {
            acc = fmaf(li[m], s_x[m * d_r + j], acc);
        }
        if (ost_scale != nullptr) {
            acc *= ost_scale[idx];
        }
        yt[idx] = acc;
    }
}

// Small-batch (n_batch <= 8) multi-CU FlatQuant Kronecker OST kernel:
// Exploits associativity Y[i, :] = (P_L[i, :] @ X) @ P_R^T so output rows i are 100% independent.
// Launches (d_l / 2) blocks per token (32 CUs active at T=1 for d_l=64) with 100% coalesced global reads.
template <int D_R>
static __global__ void k_flatquant_ost_small_t_f32(
        const float * __restrict__ x,
        const float * __restrict__ pr,
        const float * __restrict__ pl,
        const float * __restrict__ pre_scale,
        const float * __restrict__ ost_scale,
        float       * __restrict__ dst,
        const int                  d_l) {
    constexpr int BLOCK_THREADS = 256;
    constexpr int ROWS_PER_BLK  = 2;
    const int tid  = (int) threadIdx.x;
    const int r0   = (int) blockIdx.x * ROWS_PER_BLK;
    const int t    = (int) blockIdx.y;
    const int d_in = d_l * D_R;

    const float * xt = x   + (size_t) t * (size_t) d_in;
    float       * yt = dst + (size_t) t * (size_t) d_in;

    extern __shared__ float smem[];
    float * s_x = smem;               // [d_l * D_R]
    float * s_v = smem + d_in;        // [ROWS_PER_BLK * D_R]

    // Cooperatively load X[t] * pre_scale into s_x (coalesced float4)
    if ((((uintptr_t) xt) & 15) == 0 && (d_in & 3) == 0 &&
        (pre_scale == nullptr || (((uintptr_t) pre_scale) & 15) == 0)) {
        const float4 * x4  = (const float4 *) xt;
        float4       * sx4 = (float4 *) s_x;
        const int      n4  = d_in >> 2;
        if (pre_scale != nullptr) {
            const float4 * ps4 = (const float4 *) pre_scale;
            for (int i = tid; i < n4; i += BLOCK_THREADS) {
                const float4 xv = x4[i];
                const float4 pv = ps4[i];
                sx4[i] = make_float4(xv.x * pv.x, xv.y * pv.y, xv.z * pv.z, xv.w * pv.w);
            }
        } else {
            for (int i = tid; i < n4; i += BLOCK_THREADS) {
                sx4[i] = x4[i];
            }
        }
    } else {
        if (pre_scale != nullptr) {
            for (int i = tid; i < d_in; i += BLOCK_THREADS) {
                s_x[i] = xt[i] * pre_scale[i];
            }
        } else {
            for (int i = tid; i < d_in; i += BLOCK_THREADS) {
                s_x[i] = xt[i];
            }
        }
    }
    __syncthreads();

    // Step A: v[ri, k] = sum_m P_L[r0 + ri, m] * s_x[m, k]
    // 2 * D_R <= 128 threads compute all outputs directly (1 thread per (ri, k), unit-stride s_x reads)
    if (tid < ROWS_PER_BLK * D_R) {
        const int ri = tid / D_R;
        const int k  = tid - ri * D_R;
        const int r  = r0 + ri;
        if (r < d_l) {
            const float * pl_row = pl + (size_t) r * (size_t) d_l;
            float acc = 0.0f;
            for (int m = 0; m < d_l; ++m) {
                acc = fmaf(pl_row[m], s_x[m * D_R + k], acc);
            }
            s_v[tid] = acc;
        }
    }
    __syncthreads();

    // Step B: y[r0 + ri, j] = (sum_k s_v[ri, k] * P_R[j, k]) * ost_scale[r0 + ri, j]
    // Each Wave32 warp computes 1 column j at a time with 100% coalesced reads of P_R[j, :]
    const int wid    = tid / WARP_SIZE;
    const int lane   = tid & (WARP_SIZE - 1);
    const int n_warp = BLOCK_THREADS / WARP_SIZE;

    for (int j = wid; j < D_R; j += n_warp) {
        const float * pr_row = pr + (size_t) j * (size_t) D_R;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (int k = lane; k < D_R; k += WARP_SIZE) {
            const float pv = pr_row[k];
            acc0 = fmaf(s_v[k], pv, acc0);
            if (r0 + 1 < d_l) {
                acc1 = fmaf(s_v[D_R + k], pv, acc1);
            }
        }
        acc0 = warp_reduce_sum<WARP_SIZE>(acc0);
        if (r0 + 1 < d_l) {
            acc1 = warp_reduce_sum<WARP_SIZE>(acc1);
        }
        if (lane == 0) {
            const int idx0 = r0 * D_R + j;
            yt[idx0] = ost_scale ? (acc0 * ost_scale[idx0]) : acc0;
            if (r0 + 1 < d_l) {
                const int idx1 = (r0 + 1) * D_R + j;
                yt[idx1] = ost_scale ? (acc1 * ost_scale[idx1]) : acc1;
            }
        }
    }
}

bool ggml_cuda_op_flatquant_ost(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * x,
        const ggml_tensor         * pr,
        const ggml_tensor         * pl,
        const ggml_tensor         * pre_scale,
        const ggml_tensor         * ost_scale,
        ggml_tensor               * dst) {
    if (!x || !pr || !pl || !dst ||
        x->type != GGML_TYPE_F32 || pr->type != GGML_TYPE_F32 ||
        pl->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(x) || !ggml_is_contiguous(pr) ||
        !ggml_is_contiguous(pl) || !ggml_is_contiguous(dst)) {
        return false;
    }
    const int64_t d_r  = pr->ne[0];
    const int64_t d_l  = pl->ne[0];
    const int64_t d_in = d_l * d_r;
    if (d_r <= 0 || d_l <= 0 || d_r > 64 || d_l > 64 || d_in > 4096 ||
        pr->ne[1] != d_r || pl->ne[1] != d_l) {
        return false;
    }
    const int64_t n_elems = ggml_nelements(dst);
    if (n_elems <= 0 || (n_elems % d_in) != 0 || ggml_nelements(x) != n_elems) {
        return false;
    }
    const int64_t n_batch = n_elems / d_in;
    if (n_batch > 65535) {
        return false;
    }
    const size_t smpb = ggml_cuda_info().devices[ctx.device].smpb;
    if (n_batch <= 8 && dst->data != x->data && (d_r == 32 || d_r == 64)) {
        const size_t shmem_sm = ((size_t) d_in + (size_t) (2 * d_r)) * sizeof(float);
        if (shmem_sm <= smpb) {
            const dim3 grid((unsigned int) ((d_l + 1) / 2), (unsigned int) n_batch, 1u);
            if (d_r == 64) {
                k_flatquant_ost_small_t_f32<64><<<grid, 256u, shmem_sm, ctx.stream()>>>(
                    (const float *) x->data, (const float *) pr->data, (const float *) pl->data,
                    pre_scale ? (const float *) pre_scale->data : nullptr,
                    ost_scale ? (const float *) ost_scale->data : nullptr,
                    (float *) dst->data, (int) d_l);
            } else {
                k_flatquant_ost_small_t_f32<32><<<grid, 256u, shmem_sm, ctx.stream()>>>(
                    (const float *) x->data, (const float *) pr->data, (const float *) pl->data,
                    pre_scale ? (const float *) pre_scale->data : nullptr,
                    ost_scale ? (const float *) ost_scale->data : nullptr,
                    (float *) dst->data, (int) d_l);
            }
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
    }
    const size_t mat_elems = (size_t) std::max<int64_t>(d_r * d_r, d_l * d_l);
    const size_t shmem     = ((size_t) d_in + mat_elems) * sizeof(float);
    if (shmem > smpb) {
        return false;
    }
    k_flatquant_ost_f32<<<(unsigned int) n_batch, 256u, shmem, ctx.stream()>>>(
        (const float *) x->data,
        (const float *) pr->data,
        (const float *) pl->data,
        pre_scale ? (const float *) pre_scale->data : nullptr,
        ost_scale ? (const float *) ost_scale->data : nullptr,
        (float *) dst->data,
        (int) d_l,
        (int) d_r);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
