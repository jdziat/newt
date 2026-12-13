#include "fwht.cuh"

// Full-vector FWHT kernel using shared memory for arbitrary power-of-2 block sizes.
// Each CUDA thread block handles one FWHT block of `bsz` elements.
// For bsz <= 32: uses warp shuffles (fast). For bsz > 32: uses shared memory.
// norm = 1 / sqrt(bsz), computed on the host exactly as the CPU kernel does (1.0f / sqrtf(n)): the device rsqrtf under -use_fast_math is not
// the same float, and GGML_OP_FWHT must be bit-identical to the CPU butterfly.
static __global__ void fwht_kernel(const float * __restrict__ src, float * __restrict__ dst,
                                    const int64_t n, const int bsz, const float norm) {
    extern __shared__ float smem[];

    const int64_t block_start = (int64_t)blockIdx.x * bsz;
    const int tid = threadIdx.x;

    // Load into shared memory (multiple elements per thread if bsz > blockDim.x)
    for (int j = tid; j < bsz; j += blockDim.x) {
        const int64_t idx = block_start + j;
        smem[j] = (idx < n) ? src[idx] : 0.0f;
    }
    __syncthreads();

    // Butterfly stages
    for (int s = 1; s < bsz; s <<= 1) {
        for (int j = tid; j < bsz / 2; j += blockDim.x) {
            const int i = (j / s) * (2 * s) + (j % s);
            const float a = smem[i], b = smem[i + s];
            smem[i]     = a + b;
            smem[i + s] = a - b;
        }
        __syncthreads();
    }

    // Normalize and write back
    for (int j = tid; j < bsz; j += blockDim.x) {
        const int64_t idx = block_start + j;
        if (idx < n) {
            dst[idx] = smem[j] * norm;
        }
    }
}

// Largest power-of-2 factor of n
static int64_t largest_pow2_factor(int64_t n) {
    return n & (-n);
}

void ggml_cuda_op_fwht(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_cuda_fwht_supported(dst));

    const int64_t n = ggml_nelements(src0);
    const int64_t ne0 = src0->ne[0];

    int32_t block_size_param = 0;
    memcpy(&block_size_param, dst->op_params, sizeof(int32_t));
    const int bsz = (block_size_param > 0) ? block_size_param : (int)largest_pow2_factor(ne0);

    GGML_ASSERT(bsz >= 32);

    const int64_t n_blocks = n / bsz;
    if (n_blocks == 0) {
        return;
    }
    const int threads = (bsz <= 1024) ? bsz : 1024;
    const int smem_size = bsz * sizeof(float);

    fwht_kernel<<<(unsigned) n_blocks, threads, smem_size, stream>>>(src0_d, dst_d, n, bsz, 1.0f / sqrtf((float) bsz));
}

bool ggml_cuda_fwht_supported(const ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    int32_t bp = 0;
    memcpy(&bp, op->op_params, sizeof(bp));
    const int64_t bsz = bp > 0 ? bp : largest_pow2_factor(src0->ne[0]);
    // the block lives in shared memory: up to 8192 floats (32 KiB)
    return src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous(src0) && ggml_is_contiguous(op) &&
           bsz >= 32 && bsz <= 8192 && (bsz & (bsz - 1)) == 0 && src0->ne[0] % bsz == 0 && ggml_nelements(src0) / bsz <= UINT_MAX;
}

// Specialized 128-element FWHT with STATIC shared memory (CUDA graph compatible)
static __global__ void fwht_128_kernel(float * __restrict__ data, const int64_t n) {
    __shared__ float smem[128]; // static — no dynamic allocation
    const int64_t block_start = (int64_t)blockIdx.x * 128;
    const int tid = threadIdx.x;

    if (block_start + tid < n) smem[tid] = data[block_start + tid];
    else smem[tid] = 0.0f;
    __syncthreads();

    for (int s = 1; s < 128; s <<= 1) {
        if (tid < 64) {
            const int i = (tid / s) * (2 * s) + (tid % s);
            const float a = smem[i], b = smem[i + s];
            smem[i] = a + b; smem[i + s] = a - b;
        }
        __syncthreads();
    }

    if (block_start + tid < n) data[block_start + tid] = smem[tid] * 0.088388347648318f; // 1/sqrt(128)
}

// Raw FWHT: in-place, CUDA graph compatible for bsz=128
void ggml_cuda_fwht_raw(float * data, int64_t n, int bsz, cudaStream_t stream) {
    GGML_ASSERT(n % bsz == 0);
    if (bsz == 128) {
        fwht_128_kernel<<<(int)(n / 128), 128, 0, stream>>>(data, n);
    } else {
        GGML_ASSERT(bsz >= 32);
        const int n_blocks = (int)(n / bsz);
        const int threads = (bsz <= 1024) ? bsz : 1024;
        const int smem_size = bsz * sizeof(float);
        fwht_kernel<<<n_blocks, threads, smem_size, stream>>>(data, data, n, bsz, 1.0f / sqrtf((float) bsz));
    }
}
