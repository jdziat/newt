#include "tequila.cuh"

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

    const int block = 256;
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

    const int block = 256;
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

    const int block = 256;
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
// BITCOS Zero-Density Ternary Packing (~1.48 bpw) — Portable CUDA/HIP Device Helper & Matvec
// ------------------------------------------------------------------------------------------------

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
    const int rem_bytes = (int) ((bm_row_bytes - b0) < 4 ? (bm_row_bytes - b0) : 4);
    for (int i = 0; i < rem_bytes; ++i) {
        w |= ((uint32_t) bm_row[b0 + i]) << (8 * i);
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

// Warp-cooperative BITCOS ternary dot product using hardware __popc + warp prefix sum + __ffs.
// Portable across NVIDIA CUDA (WARP_SIZE=32) and AMD ROCm HIP (WARP_SIZE=32/64).
static __device__ __forceinline__ float bitcos_dot_row_warp(
        const uint8_t * __restrict__ bm_row,
        const uint8_t * __restrict__ signs,
        uint32_t                     row_nz_start,
        const float   * __restrict__ x_col,
        int64_t                      d_in,
        int64_t                      bm_row_bytes,
        int                          lane_id) {
    const int64_t n_words = (d_in + 31) / 32;
    uint32_t nz_base = row_nz_start;
    float acc = 0.0f;

    for (int64_t w_base = 0; w_base < n_words; w_base += WARP_SIZE) {
        const int64_t w = w_base + lane_id;
        uint32_t mask = (w < n_words) ? bitcos_load_bm_word(bm_row, w, bm_row_bytes, d_in) : 0u;
        const int cnt     = (int) __popc(mask);
        const int incl    = warp_prefix_inclusive_sum(cnt);
        const int excl    = incl - cnt;
        const int warp_nz = warp_reduce_sum(cnt);

        uint32_t nz_pos = nz_base + (uint32_t) excl;
        const int64_t col0 = w * 32;
        while (mask != 0u) {
            const int bit = __ffs((int) mask) - 1;
            mask &= (mask - 1u);
            const uint32_t sbit = signs ? (((uint32_t) signs[(size_t) (nz_pos >> 3)] >> (nz_pos & 7u)) & 1u) : 0u;
            ++nz_pos;
            const float xv = x_col[col0 + bit];
            acc += sbit ? xv : -xv;
        }
        nz_base += (uint32_t) warp_nz;
    }

    return warp_reduce_sum(acc);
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
    const float     dot    = bitcos_dot_row_warp(bm_row, signs, row_nz_off[r], x_col, d_in, bm_row_bytes, lane_id);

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

    k_bitcos_matvec_f32<<<(unsigned int) grid_x, TQ_BLOCK_SIZE, 0, cu_stream>>>(
        bitmap, signs, row_nz_off, scales, bias, x, y,
        d_in, d_out, n_tok, bm_row_bytes, per_row_scale);

    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : (int) err;
}

// ------------------------------------------------------------------------------------------------
// GGML_OP_BITCOS_MUL_MAT
// ------------------------------------------------------------------------------------------------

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
        const size_t  bm_nb1,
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

    const uint32_t s0 = (uint32_t) row_nz_off[r];
    const uint32_t s1 = (uint32_t) row_nz_off[r + 1];
    float dot = 0.0f;
    if (s0 != s1) {
        const uint8_t * bm_row = (const uint8_t *) (bitmap + (size_t) r * bm_nb1);
        const float   * x_col  = (const float   *) (x + (size_t) tok * x_nb1);
        dot = bitcos_dot_row_warp(bm_row, signs, s0, x_col, d_in, bm_row_bytes, lane_id);
    }

    if (lane_id == 0) {
        const float sc = tq_load_f16_or_f32(scales, per_row_s ? r : 0, scales_f16);
        const float bv = bias ? tq_load_f16_or_f32(bias, r, bias_f16) : 0.0f;
        ((float *) (dst + (size_t) tok * dst_nb1))[r] = sc * dot + bv;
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
          d_in > 0 && op->ne[0] > 0 && op->type == GGML_TYPE_F32 && op->nb[0] == sizeof(float) &&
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
    const int64_t total_warps  = d_out * n_tok;
    if (total_warps <= 0) {
        return;
    }

    const int64_t grid_x = (total_warps + TQ_NWARPS - 1) / TQ_NWARPS;
    k_bitcos_mul_mat_f32<<<(unsigned int) grid_x, TQ_BLOCK_SIZE, 0, ctx.stream()>>>(
        (const char    *) bitmap->data,
        (const uint8_t *) signs->data,
        (const int32_t *) row_nz_off->data,
        (const char    *) scales->data,
        bias ? (const char *) bias->data : nullptr,
        (const char    *) x->data,
        (char          *) dst->data,
        d_in, d_out, n_tok, bm_row_bytes,
        bitmap->nb[1], x->nb[1], dst->nb[1],
        scales->ne[0] == d_out,
        scales->type == GGML_TYPE_F16,
        bias != nullptr && bias->type == GGML_TYPE_F16);
}

// ------------------------------------------------------------------------------------------------
// GGML_OP_BITCOS_MUL_MAT_ID
// ------------------------------------------------------------------------------------------------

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

    const int64_t  row_idx = (int64_t) e * d_out + r;
    const uint32_t s0      = (uint32_t) row_nz_off[row_idx];
    const uint32_t s1      = (uint32_t) row_nz_off[row_idx + 1];
    float dot = 0.0f;
    if (s0 != s1) {
        const int64_t   ix1    = s % n_x;
        const float   * x_col  = (const float   *) (x + (size_t) ix1 * x_nb1 + (size_t) t * x_nb2);
        const uint8_t * bm_row = (const uint8_t *) (bitmap + (size_t) r * bm_nb1 + (size_t) e * bm_nb2);
        dot = bitcos_dot_row_warp(bm_row, signs, s0, x_col, d_in, bm_row_bytes, lane_id);
    }

    if (lane_id == 0) {
        const float sc = tq_load_f16_or_f32(scales + (size_t) e * s_nb1, per_row_s ? r : 0, scales_f16);
        const float bv = bias ? tq_load_f16_or_f32(bias + (size_t) e * b_nb1, r, bias_f16) : 0.0f;
        ((float *) (dst + (size_t) s * dst_nb1 + (size_t) t * dst_nb2))[r] = sc * dot + bv;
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
          d_in > 0 && op->ne[0] > 0 && op->type == GGML_TYPE_F32 && op->nb[0] == sizeof(float) &&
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
    const int64_t total_warps  = d_out * n_used * n_tok;
    if (total_warps <= 0) {
        return;
    }

    const int64_t grid_x = (total_warps + TQ_NWARPS - 1) / TQ_NWARPS;
    k_bitcos_mul_mat_id_f32<<<(unsigned int) grid_x, TQ_BLOCK_SIZE, 0, ctx.stream()>>>(
        (const char    *) bitmap->data,
        (const uint8_t *) signs->data,
        (const int32_t *) row_nz_off->data,
        (const char    *) scales->data,
        bias ? (const char *) bias->data : nullptr,
        (const char    *) x->data,
        (const char    *) ids->data,
        (char          *) dst->data,
        d_in, d_out, n_used, n_tok, n_x, n_expert, bm_row_bytes,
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
