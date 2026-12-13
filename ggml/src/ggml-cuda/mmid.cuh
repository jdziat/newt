#pragma once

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
