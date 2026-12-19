#pragma once

#include <algorithm>

struct ggml_cuda_mm_id_tile_spec {
    int32_t expert;
    int32_t col_low;
    int32_t col_high;

    int32_t padding;
};
static_assert(sizeof(ggml_cuda_mm_id_tile_spec) == 16, "bad ggml_cuda_mm_id_tile_spec size");

// The min picks the one-tile-per-column layout when it uses no more tiles than seam + expert tiles, see mm_ids_helper.
static inline int64_t ggml_cuda_mm_ids_n_tiles(const int64_t n_experts, const int64_t ne_get_rows, const int64_t tile_width) {
    return std::min(ne_get_rows, (ne_get_rows + tile_width - 1) / tile_width + n_experts);
}

static inline bool ggml_cuda_mm_ids_tiles_by_col(const int64_t n_experts, const int64_t ne_get_rows, const int64_t tile_width) {
    return ggml_cuda_mm_ids_n_tiles(n_experts, ne_get_rows, tile_width) == ne_get_rows;
}

// dst has the type type_dst, the dst strides are in units of its values
void ggml_cuda_launch_mm_ids_helper(
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int n_experts, const int n_tokens, const int n_expert_used, const int nchannels_y, const int tile_width,
        const int si1, const int sis1, const bool write_inverse,
        void * __restrict__ dst, const int nrows, const int64_t stride_channel_dst, const int64_t stride_col_dst, const ggml_type type_dst,
        cudaStream_t stream);

// Legacy expert-bounds overload used by LittleBit tile MoE path.
void ggml_cuda_launch_mm_ids_helper(
        const int32_t * ids, int32_t * ids_src1, int32_t * ids_dst, int32_t * expert_bounds,
        int n_experts, int n_tokens, int n_expert_used, int nchannels_y, int si1, int sis1, cudaStream_t stream);

// MUL_MAT_ID contract for the sort-and-compact expert-parallel layout: a (token, slot) pair whose id is NEGATIVE is skipped (no matmul, no gradient) and its
// output row is exactly zero. The matmul kernels never write the rows of skipped pairs, so this zeroes them: for every pair p (token p / n_used, slot p % n_used)
// with ids[p] < 0 it writes row_len floats of zeros at out + slot*nb_out0 + token*nb_out1 (bytes). Rows of live pairs are not touched, so it may run in any order
// relative to the matmul. No host synchronisation (CUDA-graph capturable).
void ggml_cuda_mmid_zero_skipped(
        const char * ids, int64_t ids_nb0, int64_t ids_nb1, int64_t n_used, int64_t n_pairs,
        char * out, int64_t nb_out0, int64_t nb_out1, int64_t row_len, cudaStream_t stream);
