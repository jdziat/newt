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
template <int n_expert_used_template, int nwarps>
__launch_bounds__(nwarps * ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mm_ids_helper(
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, int32_t * __restrict__ expert_bounds,
        const int n_tokens, const int n_expert_used_var, const int nchannels_y, const int si1, const int sis1) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int block_threads = nwarps * warp_size;
    const int n_expert_used = n_expert_used_template == 0 ? n_expert_used_var : n_expert_used_template;
    const int expert  = blockIdx.x;
    const int n_pairs = n_tokens * n_expert_used;
    const int lane    = threadIdx.x;
    const int warp    = threadIdx.y;
    const int tid     = warp * warp_size + lane;
    const bool ids_contiguous = (si1 == n_expert_used);

    __shared__ int s_warp[nwarps > 1 ? nwarps : 1];

    // Pass 1: pairs routed to experts with a lower index = this expert's offset in the compact tensor
    int nex_prev = 0;
    if (ids_contiguous) {
        for (int p = tid; p < n_pairs; p += block_threads) {
            const int id = ids[p];
            nex_prev += (id >= 0 && id < expert);
        }
    } else {
        for (int p = tid; p < n_pairs; p += block_threads) {
            const int it  = p / n_expert_used;
            const int iex = p - it * n_expert_used;
            const int id  = ids[it * si1 + iex];
            nex_prev += (id >= 0 && id < expert);
        }
    }
    nex_prev = warp_reduce_sum<warp_size>(nex_prev);
    if constexpr (nwarps > 1) {
        if (lane == 0) {
            s_warp[warp] = nex_prev;
        }
        __syncthreads();
        nex_prev = 0;
#pragma unroll
        for (int w = 0; w < nwarps; ++w) {
            nex_prev += s_warp[w];
        }
        __syncthreads();
    }

    // Pass 2: write the pairs of this expert in ascending (token, slot) order using hardware ballot + popcount.
    int n_mine = 0;
    for (int p0 = 0; p0 < n_pairs; p0 += block_threads) {
        const int p = p0 + tid;
        int it = 0, iex = 0, match = 0;
        if (p < n_pairs) {
            it    = p / n_expert_used;
            iex   = p - it * n_expert_used;
            const int id = ids_contiguous ? ids[p] : ids[it * si1 + iex];
            match = (id == expert);
        }

#if defined(GGML_USE_HIP)
        const uint64_t mask      = __ballot(match);
        const uint64_t lane_mask = (1ULL << lane) - 1ULL;
        const int      rank      = __popcll(mask & lane_mask);
        const int      w_cnt     = __popcll(mask);
#else
        const uint32_t mask      = __ballot_sync(0xFFFFFFFF, match);
        const uint32_t lane_mask = (1u << lane) - 1u;
        const int      rank      = __popc(mask & lane_mask);
        const int      w_cnt     = __popc(mask);
#endif

        int w_off = 0;
        int chunk_cnt = w_cnt;
        if constexpr (nwarps > 1) {
            if (lane == 0) {
                s_warp[warp] = w_cnt;
            }
            __syncthreads();
            chunk_cnt = 0;
#pragma unroll
            for (int w = 0; w < nwarps; ++w) {
                if (w < warp) {
                    w_off += s_warp[w];
                }
                chunk_cnt += s_warp[w];
            }
            __syncthreads();
        }

        if (match) {
            const int pos = nex_prev + n_mine + w_off + rank;
            ids_src1[pos] = it * sis1 + (nchannels_y == 1 ? 0 : (iex % nchannels_y));
            ids_dst [pos] = it * n_expert_used + iex;
        }
        n_mine += chunk_cnt;
    }

    if (expert == static_cast<int>(gridDim.x) - 1) {
        // skipped pairs (negative ids) own no compact row: point the unused tail at row 0 so the kernels that walk all n_pairs rows (src1 quantisation) read valid memory
        for (int i = nex_prev + n_mine + tid; i < n_pairs; i += block_threads) {
            ids_src1[i] = 0;
            ids_dst [i] = 0;
        }
    }

    if (tid != 0) {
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
    const int n_pairs = n_tokens * (n_expert_used_template == 0 ? n_expert_used_var : n_expert_used_template);

    const dim3 num_blocks(n_experts, 1, 1);
    if (n_pairs >= 256) {
        const dim3 block_size(warp_size, 4, 1);
        mm_ids_helper<n_expert_used_template, 4><<<num_blocks, block_size, 0, stream>>>
            (ids, ids_src1, ids_dst, expert_bounds, n_tokens, n_expert_used_var, nchannels_y, si1, sis1);
    } else {
        const dim3 block_size(warp_size, 1, 1);
        mm_ids_helper<n_expert_used_template, 1><<<num_blocks, block_size, 0, stream>>>
            (ids, ids_src1, ids_dst, expert_bounds, n_tokens, n_expert_used_var, nchannels_y, si1, sis1);
    }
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
        const char * __restrict__ ids, const int64_t ids_nb0, const int64_t ids_nb1,
        const int64_t n_used, const int64_t n_pairs,
        char * __restrict__ out, const int64_t nb_out0, const int64_t nb_out1, const int64_t row_len) {
    const int64_t idx4 = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) * 4;
    for (int64_t p = (int64_t) blockIdx.y; p < n_pairs; p += (int64_t) gridDim.y) {
        const int64_t slot = p % n_used;
        const int64_t tok  = p / n_used;
        if (*(const int32_t *) (ids + slot * ids_nb0 + tok * ids_nb1) >= 0) {
            continue;
        }
        float * row = (float *) (out + slot * nb_out0 + tok * nb_out1);
        if (idx4 + 3 < row_len && ((((uintptr_t) row) & 15) == 0)) {
            *(float4 *) (row + idx4) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        } else {
            for (int64_t i = idx4; i < idx4 + 4 && i < row_len; ++i) {
                row[i] = 0.0f;
            }
        }
    }
}

void ggml_cuda_mmid_zero_skipped(
        const char * ids, int64_t ids_nb0, int64_t ids_nb1, int64_t n_used, int64_t n_pairs,
        char * out, int64_t nb_out0, int64_t nb_out1, int64_t row_len, cudaStream_t stream) {
    GGML_ASSERT(n_pairs < (1ll << 31));
    if (n_pairs == 0 || row_len <= 0) {
        return;
    }
    const int64_t n_vec4 = (row_len + 3) / 4;
    constexpr int block_size = 128;
    const unsigned int grid_y = (unsigned int) (n_pairs < 65535 ? n_pairs : 65535);
    const dim3 grid((unsigned int) ((n_vec4 + block_size - 1) / block_size), grid_y);
    mmid_zero_skipped_kernel<<<grid, block_size, 0, stream>>>(
        ids, ids_nb0, ids_nb1, n_used, n_pairs, out, nb_out0, nb_out1, row_len);
    CUDA_CHECK(cudaGetLastError());
}
