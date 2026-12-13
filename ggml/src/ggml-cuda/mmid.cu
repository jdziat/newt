#include "common.cuh"
#include "mmid.cuh"

// Helper function for mul_mat_id, converts ids to a more convenient format.
// ids_src1 describes how to permute the flattened column indices of src1 in order to get a compact src1 tensor sorted by expert.
// ids_dst describes the same mapping but for the dst tensor.
// The upper and lower bounds for the ith expert in the compact src1 tensor are stored in expert_bounds[i:i+1].
//
// One block (one warp) per expert. EVERY (token, slot) pair routed to the expert gets its own compact row, in ascending (token, slot) order. The previous version kept at most one
// slot per (token, expert): a token listing the same expert in two slots lost a row while the expert's row count (and so every later expert's offset) still counted both, which
// gave wrong results and out-of-bounds accesses (a top-k router never repeats an expert in a token, but the MUL_MAT_ID backward and hash routing tables can). It also needed
// n_tokens * 4 bytes of shared memory and 22 bits for the token index; this version needs neither.
template <int n_expert_used_template>
__launch_bounds__(ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mm_ids_helper(
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, int32_t * __restrict__ expert_bounds,
        const int n_tokens, const int n_expert_used_var, const int nchannels_y, const int si1, const int sis1) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int n_expert_used = n_expert_used_template == 0 ? n_expert_used_var : n_expert_used_template;
    const int expert = blockIdx.x;
    const int n_pairs = n_tokens*n_expert_used;

    // pass 1: pairs routed to experts with a lower index = this expert's offset in the compact tensor
    int nex_prev = 0;
    for (int p = threadIdx.x; p < n_pairs; p += warp_size) {
        const int it  = p / n_expert_used;
        const int iex = p - it*n_expert_used;
        const int id = ids[it*si1 + iex];
        nex_prev += id >= 0 && id < expert;   // a negative id is a skipped pair: it belongs to no expert, so it must not shift the offsets
    }
    nex_prev = warp_reduce_sum<warp_size>(nex_prev);

    // pass 2: write the pairs of this expert, warp_size pairs at a time, positions from an inclusive scan of the match flags
    int n_mine = 0;
    for (int p0 = 0; p0 < n_pairs; p0 += warp_size) {
        const int p = p0 + threadIdx.x;
        int it = 0, iex = 0, match = 0;
        if (p < n_pairs) {
            it    = p / n_expert_used;
            iex   = p - it*n_expert_used;
            match = ids[it*si1 + iex] == expert;
        }
        int incl = match;
#pragma unroll
        for (int offset = 1; offset < warp_size; offset *= 2) {
            const int tmp = __shfl_up_sync(0xFFFFFFFF, incl, offset, warp_size);
            if (threadIdx.x >= static_cast<unsigned int>(offset)) {
                incl += tmp;
            }
        }
        if (match) {
            const int pos = nex_prev + n_mine + incl - 1;
            ids_src1[pos] = it*sis1          + iex % nchannels_y;
            ids_dst [pos] = it*n_expert_used + iex;
        }
        n_mine += __shfl_sync(0xFFFFFFFF, incl, warp_size - 1, warp_size);
    }

    if (expert == static_cast<int>(gridDim.x) - 1) {
        // skipped pairs (negative ids) own no compact row: point the unused tail at row 0 so the kernels that walk all n_pairs rows (src1 quantisation) read valid memory
        for (int i = nex_prev + n_mine + threadIdx.x; i < n_pairs; i += warp_size) {
            ids_src1[i] = 0;
            ids_dst [i] = 0;
        }
    }

    if (threadIdx.x != 0) {
        return;
    }

    expert_bounds[expert] = nex_prev;

    if (expert < static_cast<int>(gridDim.x) - 1) {
        return;
    }

    expert_bounds[gridDim.x] = nex_prev + n_mine;
}

template <int n_expert_used_template>
static void launch_mm_ids_helper(
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, int32_t * __restrict__ expert_bounds,
        const int n_experts, const int n_tokens, const int n_expert_used_var, const int nchannels_y, const int si1, const int sis1, cudaStream_t stream) {

    const int id = ggml_cuda_get_device();
    const int warp_size = ggml_cuda_info().devices[id].warp_size;

    const dim3 num_blocks(n_experts, 1, 1);
    const dim3 block_size(warp_size, 1, 1);
    mm_ids_helper<n_expert_used_template><<<num_blocks, block_size, 0, stream>>>
        (ids, ids_src1, ids_dst, expert_bounds, n_tokens, n_expert_used_var, nchannels_y, si1, sis1);
}

void ggml_cuda_launch_mm_ids_helper(
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, int32_t * __restrict__ expert_bounds,
        const int n_experts, const int n_tokens, const int n_expert_used, const int nchannels_y, const int si1, const int sis1, cudaStream_t stream) {
    switch (n_expert_used) {
        case  2:
            launch_mm_ids_helper< 2>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, stream);
            break;
        case  4:
            launch_mm_ids_helper< 4>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, stream);
            break;
        case  6:
            launch_mm_ids_helper< 6>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, stream);
            break;
        case  8:
            launch_mm_ids_helper< 8>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, stream);
            break;
        case 16:
            launch_mm_ids_helper<16>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, stream);
            break;
        case 32:
            launch_mm_ids_helper<32>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, stream);
            break;
        default:
            launch_mm_ids_helper< 0>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, stream);
            break;
    }
}

static __global__ void mmid_zero_skipped_kernel(
        const char * ids, const int64_t ids_nb0, const int64_t ids_nb1, const int64_t n_used,
        char * out, const int64_t nb_out0, const int64_t nb_out1, const int64_t row_len) {
    const int64_t p = blockIdx.x;
    if (*(const int32_t *) (ids + (p % n_used)*ids_nb0 + (p / n_used)*ids_nb1) >= 0) {
        return;
    }
    float * row = (float *) (out + (p % n_used)*nb_out0 + (p / n_used)*nb_out1);
    for (int64_t i = threadIdx.x; i < row_len; i += blockDim.x) {
        row[i] = 0.0f;
    }
}

void ggml_cuda_mmid_zero_skipped(
        const char * ids, int64_t ids_nb0, int64_t ids_nb1, int64_t n_used, int64_t n_pairs,
        char * out, int64_t nb_out0, int64_t nb_out1, int64_t row_len, cudaStream_t stream) {
    GGML_ASSERT(n_pairs < (1ll << 31));
    if (n_pairs == 0) {
        return;
    }
    mmid_zero_skipped_kernel<<<(unsigned) n_pairs, 128, 0, stream>>>(ids, ids_nb0, ids_nb1, n_used, out, nb_out0, nb_out1, row_len);
    CUDA_CHECK(cudaGetLastError());
}
