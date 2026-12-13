#include "top-k-mask.cuh"

// Order-preserving float ↔ uint32 mapping for radix selection.
// Positive floats map to [0x80000000, 0xFFFFFFFF] (preserving order).
// Negative floats map to [0x00000000, 0x7FFFFFFF] (preserving order).
static __device__ __forceinline__ unsigned int float_to_sortable(float f) {
    unsigned int u = __float_as_uint(f);
    unsigned int mask = (u >> 31) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

static __device__ __forceinline__ float sortable_to_float(unsigned int u) {
    unsigned int mask = (u >> 31) ? 0x80000000u : 0xFFFFFFFFu;
    return __uint_as_float(u ^ mask);
}

// Per-row top-K mask via radix selection.
//
// One block per row. Threads cooperate to find the K-th largest value using
// 32-pass radix selection (MSB to LSB on order-preserving uint representation),
// then mask all values below the threshold to -INF.
//
// Tie handling: exactly K values are retained. Among ties at the threshold,
// the first (lowest-index) ties encountered by thread scheduling are kept.
// This is non-deterministic across runs but always retains exactly K values.
static __global__ void k_top_k_mask_f32(
        float * data,
        const int64_t ncols,
        const int k) {

    const int64_t row = blockIdx.x;
    float * row_data = data + row * ncols;

    extern __shared__ char smem_raw[];
    int * smem_count = (int *) smem_raw;

    // Shared state for radix selection
    __shared__ unsigned int s_select_bits;
    __shared__ int          s_remaining_k;

    if (threadIdx.x == 0) {
        s_select_bits = 0;
        s_remaining_k = k;
    }
    __syncthreads();

    // Radix selection: from MSB (bit 31) to LSB (bit 0), determine each bit
    // of the K-th largest value's sortable representation.
    for (int bit = 31; bit >= 0; --bit) {
        const unsigned int bit_mask  = 1u << bit;
        const unsigned int test_mask = s_select_bits | bit_mask;
        // The bits we've selected so far, plus this bit set to 1
        const unsigned int test_bits = s_select_bits | bit_mask;
        // The mask of all bits determined so far, plus this bit
        const unsigned int full_mask = 0xFFFFFFFFu << bit;  // all bits >= current bit
        // Actually we need: match all previously determined bits AND have this bit = 1
        // Previously determined bits are bits 31...(bit+1), stored in s_select_bits
        // with the mask being all bits above `bit`.
        const unsigned int prev_mask = 0xFFFFFFFFu << (bit + 1);

        // Count values that match all previously selected bits AND have this bit = 1
        int count = 0;
        for (int64_t j = threadIdx.x; j < ncols; j += blockDim.x) {
            unsigned int su = float_to_sortable(row_data[j]);
            if ((su & prev_mask) == (s_select_bits & prev_mask) && (su & bit_mask)) {
                count++;
            }
        }

        // Parallel reduction
        smem_count[threadIdx.x] = count;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                smem_count[threadIdx.x] += smem_count[threadIdx.x + s];
            }
            __syncthreads();
        }
        int total_with_bit = smem_count[0];

        if (threadIdx.x == 0) {
            if (total_with_bit >= s_remaining_k) {
                // K-th largest has this bit = 1
                s_select_bits |= bit_mask;
            } else {
                // K-th largest has this bit = 0; exclude the 1-bit group
                s_remaining_k -= total_with_bit;
            }
        }
        __syncthreads();
    }

    // s_select_bits now holds the sortable representation of the threshold
    const float threshold = sortable_to_float(s_select_bits);

    // Count values strictly greater than threshold (for tie handling)
    int n_gt = 0;
    for (int64_t j = threadIdx.x; j < ncols; j += blockDim.x) {
        if (row_data[j] > threshold) {
            n_gt++;
        }
    }
    smem_count[threadIdx.x] = n_gt;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            smem_count[threadIdx.x] += smem_count[threadIdx.x + s];
        }
        __syncthreads();
    }
    const int total_gt = smem_count[0];
    const int ties_to_keep = k - total_gt;

    // Apply mask: keep values > threshold, keep first `ties_to_keep` ties, mask rest
    __shared__ int s_ties_kept;
    if (threadIdx.x == 0) {
        s_ties_kept = 0;
    }
    __syncthreads();

    for (int64_t j = threadIdx.x; j < ncols; j += blockDim.x) {
        const float v = row_data[j];
        if (v > threshold) {
            continue;  // keep
        }
        if (v == threshold) {
            const int my_slot = atomicAdd(&s_ties_kept, 1);
            if (my_slot < ties_to_keep) {
                continue;  // keep
            }
        }
        row_data[j] = -INFINITY;
    }
}

void ggml_cuda_op_top_k_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    const int k = dst->op_params[0];
    const int64_t ncols = dst->ne[0];
    const int64_t nrows = ggml_nrows(dst);

    if (k >= ncols) {
        return;  // no-op: keeping all values
    }

    float * dst_d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    const int block_size = 256;
    const size_t shared_mem = block_size * sizeof(int);

    k_top_k_mask_f32<<<nrows, block_size, shared_mem, stream>>>(dst_d, ncols, k);
}
