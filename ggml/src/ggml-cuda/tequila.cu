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

// 64 blocks (4 rows/block, 2 warps/row on wave32 = 256 threads/block):
// Cuts redundant residual+norm_w L2 reads 4x (64 blocks vs 256) while saturating all 64 CUs.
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
    constexpr int BLOCK_THREADS = 256;
    constexpr int N_WARPS       = BLOCK_THREADS / WARP_SIZE;
    constexpr int ROWS_PER_BLK  = 4;
    constexpr int THREADS_ROW   = BLOCK_THREADS / ROWS_PER_BLK; // 64 threads/row
    constexpr int WARPS_ROW     = THREADS_ROW / WARP_SIZE;      // 2 warps/row on wave32, 1 on wave64
    __shared__ float s_xn[4096]; // normalized x (up to d_in = 4096 -> 16 KiB, zero re-reads!)
    __shared__ float s_red[N_WARPS];

    const int     tid     = (int) threadIdx.x;
    const int     warp_id = tid / WARP_SIZE;
    const int     lane    = tid & (WARP_SIZE - 1);
    const int64_t r_base  = (int64_t) blockIdx.x * ROWS_PER_BLK;

    const float4 * x4  = (const float4 *) x;
    const float4 * nw4 = (const float4 *) norm_w;
    const int64_t  d4  = d_in >> 2;

    // 1. Load x once into registers (for d_in <= 2048 -> 2 float4s/thread!), compute inv_rms
    float4 x_reg[2];
    const bool use_reg = (d4 <= 2 * BLOCK_THREADS);
    float ss = 0.0f;
    if (use_reg) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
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
        for (int i = 0; i < 2; ++i) {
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

    // 3. 4 rows/block, 64 threads/row reading s_xn from LDS and w coalesced from GDDR6
    const int     row_local = tid / THREADS_ROW;
    const int     row_tid   = tid & (THREADS_ROW - 1);
    const int64_t r         = r_base + row_local;
    float acc = 0.0f;
    if (r < d_out) {
        const float4 * w4 = (const float4 *) (w + r * d_in);
        for (int64_t k = row_tid; k < d4; k += THREADS_ROW) {
            const float4 wv = w4[k];
            const float4 xn = s_xn4[k];
            acc = fmaf(wv.x, xn.x, acc);
            acc = fmaf(wv.y, xn.y, acc);
            acc = fmaf(wv.z, xn.z, acc);
            acc = fmaf(wv.w, xn.w, acc);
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
    const unsigned grid = (unsigned) ((d_out + 3) / 4);
    k_zaya_norm_router_down_f32_bs1<<<grid, 256, 0, ctx.stream()>>>(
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
    const int64_t r       = (int64_t) blockIdx.x * N_WARPS + (int64_t) warp_id;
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
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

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
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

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

    if (r >= total_r) {
        return;
    }

    // 3. Dispatch 1 row per warp (384 blocks = 6 blocks/CU on RDNA4) and execute coalesced Q8_0 DP4A matvec
    const block_q8_0 * w_row = nullptr;
    float            * dst_p = nullptr;
    if (r < n_q) {
        w_row = (const block_q8_0 *) (wq + (size_t) r * wq_nb1);
        dst_p = out_q + tok * n_q + r;
    } else if (r < n_q + n_k) {
        const int64_t lr = r - n_q;
        w_row = (const block_q8_0 *) (wk + (size_t) lr * wk_nb1);
        dst_p = out_k + tok * n_k + lr;
    } else if (r < n_q + n_k + n_vc) {
        const int64_t lr = r - n_q - n_k;
        w_row = (const block_q8_0 *) (wv_cur + (size_t) lr * wvc_nb1);
        dst_p = out_vc + tok * n_vc + lr;
    } else {
        const int64_t lr = r - n_q - n_k - n_vc;
        w_row = (const block_q8_0 *) (wv_del + (size_t) lr * wvd_nb1);
        dst_p = out_vd + tok * n_vd + lr;
    }

    const int b_lane = lane >> 3;
    const int j      = lane & 7;
    float acc = 0.0f;
    for (int b = b_lane; b < n_blk; b += B_STEP) {
        const block_q8_0 & blk = w_row[b];
        const int wq4 = zaya_get_int_b2(blk.qs, j);
        const int xq4 = s_xq[b * 8 + j];
        const int dot = ggml_cuda_dp4a(wq4, xq4, 0);
        acc = fmaf(__half2float(blk.d) * s_xd[b], (float) dot, acc);
    }
    acc = warp_reduce_sum<WARP_SIZE>(acc);
    if (lane == 0) {
        *dst_p = acc;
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
    constexpr int BLOCK_THREADS = 256;
    constexpr int N_WARPS       = BLOCK_THREADS / WARP_SIZE;
    const dim3 grid((unsigned) ((total_r + N_WARPS - 1) / N_WARPS), (unsigned) n_tok);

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
    constexpr int BLOCK_THREADS = 128;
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

    // 1. Quantize attn_out into Q8_0 LDS blocks (4 consecutive threads / 32-elem block)
    const int grp = tid >> 2;
    const int sub = tid & 3;
    for (int b = grp; b < n_blk; b += (BLOCK_THREADS >> 2)) {
        const int idx0 = b * 8 + sub * 2;
        const float4 xv0 = x4[idx0 + 0];
        const float4 xv1 = x4[idx0 + 1];
        float amax = fmaxf(fmaxf(fabsf(xv0.x), fabsf(xv0.y)), fmaxf(fabsf(xv0.z), fabsf(xv0.w)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(xv1.x), fabsf(xv1.y)), fmaxf(fabsf(xv1.z), fabsf(xv1.w))));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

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
    constexpr int BLOCK_THREADS  = 128;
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
            s_out[r] = acc;
        }
    }
    __syncthreads();
    if (tid < D) {
        s_out[tid] = zaya_gelu_erf_f32(s_out[tid] + b[tid]);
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
            max_l = fmaxf(max_l, __shfl_xor_sync(0xFFFFFFFFu, max_l, mask));
        }
        const float ex   = (lane < n_out) ? expf(logit - max_l) : 0.0f;
        const float sum  = warp_reduce_sum<WARP_SIZE>(ex);
        const float prob = (lane < n_out) ? (ex / sum) : 0.0f;

        float best_v = (lane < n_out) ? (prob + bal_bias[lane]) : -INFINITY;
        int   best_i = lane;
        #pragma unroll
        for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, mask);
            const int   oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, mask);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        const float win_prob = __shfl_sync(0xFFFFFFFFu, prob, best_i);
        if (lane == 0) {
            const int32_t n_exp   = (int32_t) n_out - 1;
            const bool    is_skip = (best_i >= n_exp);
            out_weights[tok]      = is_skip ? 0.0f : win_prob;
            out_safe_idx[tok]     = is_skip ? (n_exp - 1) : (int32_t) best_i;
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
        ggml_tensor               * out_safe_idx) {
    const int64_t d     = x->ne[0];
    const int64_t n_tok = x->ne[1];
    const int64_t n_out = out_w->ne[1];
    if (n_tok <= 0 || n_out <= 1 || n_out > WARP_SIZE) {
        return;
    }
    if (d == 256) {
        k_zaya_router_mlp_topk1_f32<256, 512><<<(unsigned) n_tok, 512, 0, ctx.stream()>>>(
            (const float *) x->data, (const float *) norm_w->data, eps,
            (const float *) fc1->data, (const float *) fc1_b->data,
            (const float *) fc2->data, (const float *) fc2_b->data,
            (const float *) out_w->data, (const float *) bal_bias->data,
            (float *) out_weights->data, (int32_t *) out_safe_idx->data, n_out);
    } else if (d == 128) {
        k_zaya_router_mlp_topk1_f32<128, 256><<<(unsigned) n_tok, 256, 0, ctx.stream()>>>(
            (const float *) x->data, (const float *) norm_w->data, eps,
            (const float *) fc1->data, (const float *) fc1_b->data,
            (const float *) fc2->data, (const float *) fc2_b->data,
            (const float *) out_w->data, (const float *) bal_bias->data,
            (float *) out_weights->data, (int32_t *) out_safe_idx->data, n_out);
    } else if (d == 512) {
        k_zaya_router_mlp_topk1_f32<512, 512><<<(unsigned) n_tok, 512, 0, ctx.stream()>>>(
            (const float *) x->data, (const float *) norm_w->data, eps,
            (const float *) fc1->data, (const float *) fc1_b->data,
            (const float *) fc2->data, (const float *) fc2_b->data,
            (const float *) out_w->data, (const float *) bal_bias->data,
            (float *) out_weights->data, (int32_t *) out_safe_idx->data, n_out);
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
    const dim3 grid((unsigned) n_grp, (unsigned) n_total);
    if (head_dim == 128) {
        k_zaya_cca_conv_dw_grp_f16_k2<128><<<grid, 128, 0, ctx.stream()>>>(
            (const float *) pad_in->data, (const half2 *) w_dw->data,
            dw_bias ? (const float *) dw_bias->data : nullptr,
            (const half *) w_grp->data,
            grp_bias ? (const float *) grp_bias->data : nullptr,
            (float *) dst->data, n_grp, pad_len, slice_tok,
            w_grp->nb[1], w_grp->nb[2], w_grp->nb[3]);
    } else if (head_dim == 64) {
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
