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
// 1 block (D threads) per token; weights stay hot in L2/L3 cache across all tokens & layers.
// ------------------------------------------------------------------------------------------------

static __device__ __forceinline__ float zaya_gelu_erf_f32(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

template <int D>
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
    constexpr int N_WARPS = D / WARP_SIZE;
    __shared__ float s_h[D];
    __shared__ float s_red[N_WARPS];

    const int     tid     = (int) threadIdx.x;
    const int     warp_id = tid / WARP_SIZE;
    const int     lane    = tid & (WARP_SIZE - 1);
    const int64_t tok     = (int64_t) blockIdx.x;

    // 1. RMSNorm + norm_w
    const float xv = x[tok * D + tid];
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
    s_h[tid] = xv * s_red[0] * norm_w[tid];
    __syncthreads();

    constexpr int D4 = D >> 2;
    const float4 * h4 = (const float4 *) s_h;

    // 2. fc1 + bias + gelu_erf
    {
        const float4 * w1 = (const float4 *) (fc1 + (int64_t) tid * D);
        float acc = 0.0f;
        #pragma unroll 8
        for (int k = 0; k < D4; ++k) {
            const float4 wv = w1[k];
            const float4 hv = h4[k];
            acc = fmaf(wv.x, hv.x, acc);
            acc = fmaf(wv.y, hv.y, acc);
            acc = fmaf(wv.z, hv.z, acc);
            acc = fmaf(wv.w, hv.w, acc);
        }
        const float y1 = zaya_gelu_erf_f32(acc + fc1_b[tid]);
        __syncthreads();
        s_h[tid] = y1;
        __syncthreads();
    }

    // 3. fc2 + bias + gelu_erf
    {
        const float4 * w2 = (const float4 *) (fc2 + (int64_t) tid * D);
        float acc = 0.0f;
        #pragma unroll 8
        for (int k = 0; k < D4; ++k) {
            const float4 wv = w2[k];
            const float4 hv = h4[k];
            acc = fmaf(wv.x, hv.x, acc);
            acc = fmaf(wv.y, hv.y, acc);
            acc = fmaf(wv.z, hv.z, acc);
            acc = fmaf(wv.w, hv.w, acc);
        }
        const float y2 = zaya_gelu_erf_f32(acc + fc2_b[tid]);
        __syncthreads();
        s_h[tid] = y2;
        __syncthreads();
    }

    // 4. out_w projection
    if (tid < n_out) {
        const float4 * wo = (const float4 *) (out_w + (int64_t) tid * D);
        float acc = 0.0f;
        #pragma unroll 8
        for (int k = 0; k < D4; ++k) {
            const float4 wv = wo[k];
            const float4 hv = h4[k];
            acc = fmaf(wv.x, hv.x, acc);
            acc = fmaf(wv.y, hv.y, acc);
            acc = fmaf(wv.z, hv.z, acc);
            acc = fmaf(wv.w, hv.w, acc);
        }
        dst[tok * n_out + tid] = acc;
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
        k_zaya_router_mlp_f32<256><<<(unsigned) n_tok, 256, 0, ctx.stream()>>>(
            (const float *) x->data, (const float *) norm_w->data, eps,
            (const float *) fc1->data, (const float *) fc1_b->data,
            (const float *) fc2->data, (const float *) fc2_b->data,
            (const float *) out_w->data, (float *) dst->data, n_out);
    } else if (d == 128) {
        k_zaya_router_mlp_f32<128><<<(unsigned) n_tok, 128, 0, ctx.stream()>>>(
            (const float *) x->data, (const float *) norm_w->data, eps,
            (const float *) fc1->data, (const float *) fc1_b->data,
            (const float *) fc2->data, (const float *) fc2_b->data,
            (const float *) out_w->data, (float *) dst->data, n_out);
    } else if (d == 512) {
        k_zaya_router_mlp_f32<512><<<(unsigned) n_tok, 512, 0, ctx.stream()>>>(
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
// ------------------------------------------------------------------------------------------------

template <int D>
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
    constexpr int N_WARPS = D / WARP_SIZE;
    __shared__ float s_h[D];
    __shared__ float s_red[N_WARPS];

    const int     tid     = (int) threadIdx.x;
    const int     warp_id = tid / WARP_SIZE;
    const int     lane    = tid & (WARP_SIZE - 1);
    const int64_t tok     = (int64_t) blockIdx.x;

    // 1. RMSNorm + norm_w
    const float xv = x[tok * D + tid];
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
    s_h[tid] = xv * s_red[0] * norm_w[tid];
    __syncthreads();

    constexpr int D4 = D >> 2;
    const float4 * h4 = (const float4 *) s_h;

    // 2. fc1 + bias + gelu_erf
    {
        const float4 * w1 = (const float4 *) (fc1 + (int64_t) tid * D);
        float acc = 0.0f;
        #pragma unroll 8
        for (int k = 0; k < D4; ++k) {
            const float4 wv = w1[k];
            const float4 hv = h4[k];
            acc = fmaf(wv.x, hv.x, acc);
            acc = fmaf(wv.y, hv.y, acc);
            acc = fmaf(wv.z, hv.z, acc);
            acc = fmaf(wv.w, hv.w, acc);
        }
        const float y1 = zaya_gelu_erf_f32(acc + fc1_b[tid]);
        __syncthreads();
        s_h[tid] = y1;
        __syncthreads();
    }

    // 3. fc2 + bias + gelu_erf
    {
        const float4 * w2 = (const float4 *) (fc2 + (int64_t) tid * D);
        float acc = 0.0f;
        #pragma unroll 8
        for (int k = 0; k < D4; ++k) {
            const float4 wv = w2[k];
            const float4 hv = h4[k];
            acc = fmaf(wv.x, hv.x, acc);
            acc = fmaf(wv.y, hv.y, acc);
            acc = fmaf(wv.z, hv.z, acc);
            acc = fmaf(wv.w, hv.w, acc);
        }
        const float y2 = zaya_gelu_erf_f32(acc + fc2_b[tid]);
        __syncthreads();
        s_h[tid] = y2;
        __syncthreads();
    }

    // 4. out_w projection + warp-0 Softmax + BalBias + TopK(k=1) + Trailing Skip-Expert Mask
    if (warp_id == 0) {
        float logit = -INFINITY;
        if (lane < n_out) {
            const float4 * wo = (const float4 *) (out_w + (int64_t) lane * D);
            float acc = 0.0f;
            #pragma unroll 8
            for (int k = 0; k < D4; ++k) {
                const float4 wv = wo[k];
                const float4 hv = h4[k];
                acc = fmaf(wv.x, hv.x, acc);
                acc = fmaf(wv.y, hv.y, acc);
                acc = fmaf(wv.z, hv.z, acc);
                acc = fmaf(wv.w, hv.w, acc);
            }
            logit = acc;
        }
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
        k_zaya_router_mlp_topk1_f32<256><<<(unsigned) n_tok, 256, 0, ctx.stream()>>>(
            (const float *) x->data, (const float *) norm_w->data, eps,
            (const float *) fc1->data, (const float *) fc1_b->data,
            (const float *) fc2->data, (const float *) fc2_b->data,
            (const float *) out_w->data, (const float *) bal_bias->data,
            (float *) out_weights->data, (int32_t *) out_safe_idx->data, n_out);
    } else if (d == 128) {
        k_zaya_router_mlp_topk1_f32<128><<<(unsigned) n_tok, 128, 0, ctx.stream()>>>(
            (const float *) x->data, (const float *) norm_w->data, eps,
            (const float *) fc1->data, (const float *) fc1_b->data,
            (const float *) fc2->data, (const float *) fc2_b->data,
            (const float *) out_w->data, (const float *) bal_bias->data,
            (float *) out_weights->data, (int32_t *) out_safe_idx->data, n_out);
    } else if (d == 512) {
        k_zaya_router_mlp_topk1_f32<512><<<(unsigned) n_tok, 512, 0, ctx.stream()>>>(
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
        return s_red[0];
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
