#include "common.cuh"
#include "vecdotq.cuh"
#include "common-context.cuh"
#include "common-math.cuh"
#include "common-float.cuh"
#include "common-arch.cuh"
#include "quantize.cuh"
#include "fwht.cuh"
#include "mma.cuh"
#include "cp-async.cuh"
#include <algorithm>

// PQ4_0 mat-vec kernel. Nibble-packed weights in rotated domain.
// Activation: FWHT-rotated (128-elem blocks) -> Q8_1 quantized -> dp4a with PQ4_0 weights.
// One warp per row, 16 rows per CUDA block.
// PQ4_0 is binary-compatible with TQ4_0: dr(FP16) + qs[16] = 18 bytes per 32 elements.

#define PQ4_WARP_ROWS 16
#define PQ4_BLK 32

// Single-token version: one warp per output row.
// ids != nullptr: MoE expert selection. blockIdx.y = expert slot, ids[slot] = expert index.
// ids == nullptr: non-MoE. blockIdx.y = 0.
static __global__ void mul_mat_vec_pq4_0_dp4a(
        const void * __restrict__ vx,
        const void * __restrict__ vy_q8,
        float * __restrict__ dst,
        const int32_t * __restrict__ ids,
        const int ncols, const int nrows,
        const int64_t stride_expert_bytes,
        const int64_t stride_col_dst) {

    const int expert_col = blockIdx.y;
    const int expert_id  = ids ? ids[expert_col] : 0;

    const int row = blockIdx.x * PQ4_WARP_ROWS + threadIdx.y;
    if (row >= nrows) return;

    const int lane = threadIdx.x;
    const int n_blocks = ncols / PQ4_BLK;
    const block_pq4_0 * x_expert = (const block_pq4_0 *)((const char *)vx + expert_id * stride_expert_bytes);
    const block_pq4_0 * x_row = x_expert + (int64_t)row * n_blocks;
    const block_q8_1 * y_q8 = (const block_q8_1 *)vy_q8;

    float sumf = 0.0f;

    for (int ib = lane; ib < n_blocks; ib += 32) {
        const block_pq4_0 * blk = x_row + ib;
        const float dr = __half2float(blk->dr);
        const block_q8_1 * bq8 = y_q8 + ib;
        const float d_q8 = __low2float(bq8->ds);

        int32_t isum = 0;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const int qs4 = get_int_b2(blk->qs, j);
            const int2 v = get_int_from_table_16(qs4, kvalues_tq4);
            const int w_seq0 = __byte_perm(v.x, v.y, 0x5140);
            const int w_seq1 = __byte_perm(v.x, v.y, 0x7362);
            const int a0 = ((const int *)bq8->qs)[2*j + 0];
            const int a1 = ((const int *)bq8->qs)[2*j + 1];
            isum = ggml_cuda_dp4a(w_seq0, a0, isum);
            isum = ggml_cuda_dp4a(w_seq1, a1, isum);
        }
        sumf += dr * d_q8 * (float)isum;
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        sumf += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, sumf, offset);

    if (lane == 0) dst[expert_col * stride_col_dst + row] = sumf;
}

// ============================================================================
// Tiled GEMM kernel for PQ4_0 x Q8_1 -> FP32
//
// Computes C[nrows, ntokens] = W_pq4[nrows, ncols] . A_q8[ncols, ntokens]
// where W is PQ4_0 quantized weights (in FWHT-rotated domain) and A is
// Q8_1 quantized activations (pre-FWHT-rotated by the dispatch function).
//
// Tile sizes:
//   TILE_M = 64  output rows per block
//   TILE_N = 32  tokens per block
//   TILE_K = 32  matches QK=32 (one PQ4_0/Q8_1 block per K tile)
//
// Thread block: 256 threads = 8 warps
//   Warp layout: 4 warps along M (16 rows each), 2 warps along N (16 tokens each)
//   Each thread computes a 2x2 sub-tile of the output (2 rows x 2 tokens)
//   -> Each warp covers 16 rows x 16 tokens via 8x16 thread arrangement
//
// Shared memory layout per K tile:
//   W_smem: [TILE_M][TILE_K] = [64][32] int8_t = 2048 bytes (decoded weights)
//   A_smem: [TILE_N][TILE_K] = [32][32] int8_t = 1024 bytes (Q8_1 quants)
//   W_scale: [TILE_M] = 64 floats = 256 bytes (PQ4_0 dr scales)
//   A_scale: [TILE_N] = 32 floats = 128 bytes (Q8_1 d scales)
//   Total: ~3.5 KB per tile iteration (fits easily in shared memory)
// ============================================================================

#define TGEMM_TILE_M  64
#define TGEMM_TILE_N  32
#define TGEMM_TILE_K  32
#define TGEMM_NTHREADS 256

// Thread mapping: 256 threads -> 16x16 grid (tid_m = tid%16, tid_n = tid/16)
// Each thread computes THREAD_M x THREAD_N = 4 rows x 2 tokens
// -> 16*4 = 64 rows (TILE_M), 16*2 = 32 tokens (TILE_N) per block
// Inner loop: TILE_K=32 / 4 bytes per dp4a = 8 dp4a calls per (row, token) pair
#define TGEMM_THREAD_M 4
#define TGEMM_THREAD_N 2

static __global__ void mul_mat_tgemm_pq4_0_q8_1(
        const void * __restrict__ vx,         // PQ4_0 weight matrix [nrows, ncols]
        const char * __restrict__ vy_q8_base,  // Q8_1 activation [ntokens, ncols] (row-major per token)
        float * __restrict__ dst,              // output [ntokens, nrows] (column-major: dst[row + token*dst_stride])
        const int ncols,
        const int nrows,
        const int ntokens,
        const int64_t q8_stride,  // bytes between consecutive tokens in Q8_1 buffer
        const int64_t dst_stride) {

    const int n_blocks_k = ncols / PQ4_BLK;  // number of K blocks (each 32 elements)

    // Block-level output tile position
    const int block_m = blockIdx.x * TGEMM_TILE_M;  // first output row for this block
    const int block_n = blockIdx.y * TGEMM_TILE_N;  // first token for this block

    // Thread position within the 16x16 thread grid
    const int tid = threadIdx.x;
    const int tid_m = tid % 16;   // 0..15 along M
    const int tid_n = tid / 16;   // 0..15 along N

    // Each thread's output region
    const int thread_row_base = block_m + tid_m * TGEMM_THREAD_M;  // base row
    const int thread_tok_base = block_n + tid_n * TGEMM_THREAD_N;  // base token

    // Accumulator registers: THREAD_M rows x THREAD_N tokens
    float acc[TGEMM_THREAD_M][TGEMM_THREAD_N];
    #pragma unroll
    for (int m = 0; m < TGEMM_THREAD_M; m++) {
        #pragma unroll
        for (int n = 0; n < TGEMM_THREAD_N; n++) {
            acc[m][n] = 0.0f;
        }
    }

    // Shared memory for one K tile
    // Weight tile: decoded INT8 values [TILE_M][TILE_K]
    // Activation tile: Q8_1 quants [TILE_N][TILE_K]
    // Scale arrays: float[TILE_M] for weights, float[TILE_N] for activations
    __shared__ int8_t  w_smem[TGEMM_TILE_M][TGEMM_TILE_K];
    __shared__ int8_t  a_smem[TGEMM_TILE_N][TGEMM_TILE_K];
    __shared__ float   w_scale[TGEMM_TILE_M];
    __shared__ float   a_scale[TGEMM_TILE_N];

    // Iterate over K dimension in tiles of TILE_K=32 (one PQ4_0/Q8_1 block)
    for (int kb = 0; kb < n_blocks_k; kb++) {
        // === Load weight tile: decode PQ4_0 nibbles to INT8 ===
        // Each PQ4_0 block has 16 bytes of nibble-packed data = 32 INT8 values
        // We need TILE_M=64 rows, each row has one block at position kb.
        // 256 threads, 64 rows -> 4 threads per row to load 32 bytes
        // But we also need to decode nibbles via the lookup table.
        //
        // Strategy: each thread loads one row's data (if it has a row assignment)
        // 256 threads / 32 bytes per row = 8 rows per "wave", need 64/8=8 waves...
        // Better: 256 threads, each loads/decodes a portion.
        //
        // Simplest: 256 threads, assign 4 threads per row (64 rows * 4 = 256 threads exactly)
        // Each thread decodes 8 INT8 values (one nibble-packed 32-bit word = 4 bytes = 8 nibbles)
        {
            const int load_row = tid / 4;       // 0..63: row within tile
            const int load_j   = tid % 4;       // 0..3: which 32-bit nibble word (j in 0..3)
            const int abs_row  = block_m + load_row;

            if (abs_row < nrows) {
                const block_pq4_0 * blk = (const block_pq4_0 *)vx + (int64_t)abs_row * n_blocks_k + kb;

                // Load scale for this row (only one thread per row needs to do it)
                if (load_j == 0) {
                    w_scale[load_row] = __half2float(blk->dr);
                }

                // Decode nibbles: get_int_b2 reads 4 bytes (8 nibbles), get_int_from_table_16
                // converts to INT8 via kvalues_tq4 table, then __byte_perm interleaves
                const int qs4 = get_int_b2(blk->qs, load_j);
                const int2 v = get_int_from_table_16(qs4, kvalues_tq4);
                // v.x has even-indexed bytes, v.y has odd-indexed bytes
                // Interleave to sequential order: bytes 0,1,2,3 then 4,5,6,7
                const int w_seq0 = __byte_perm(v.x, v.y, 0x5140);  // bytes at positions 0,1,2,3
                const int w_seq1 = __byte_perm(v.x, v.y, 0x7362);  // bytes at positions 4,5,6,7

                // Store 8 INT8 values to shared memory
                *((int *)&w_smem[load_row][load_j * 8 + 0]) = w_seq0;
                *((int *)&w_smem[load_row][load_j * 8 + 4]) = w_seq1;
            } else {
                // Padding: zero out weights for rows beyond nrows
                if (load_j == 0) {
                    w_scale[load_row] = 0.0f;
                }
                *((int *)&w_smem[load_row][load_j * 8 + 0]) = 0;
                *((int *)&w_smem[load_row][load_j * 8 + 4]) = 0;
            }
        }

        // === Load activation tile: copy Q8_1 quants to shared memory ===
        // Each Q8_1 block has 32 INT8 quants + half2 ds (scale, sum)
        // We need TILE_N=32 tokens, each has one Q8_1 block at position kb.
        // 256 threads for 32 tokens * 32 bytes = 1024 bytes = 256 int32 loads
        // -> exactly 1 int32 per thread
        {
            // 32 tokens * 8 int32 words per token = 256 words total = 256 threads
            const int load_tok = tid / 8;   // 0..31: token within tile
            const int load_w   = tid % 8;   // 0..7: which int32 word of qs[32]
            const int abs_tok  = block_n + load_tok;

            if (abs_tok < ntokens) {
                const block_q8_1 * bq8 = (const block_q8_1 *)(vy_q8_base + (int64_t)abs_tok * q8_stride) + kb;

                // Load scale (only first thread per token)
                if (load_w == 0) {
                    a_scale[load_tok] = __low2float(bq8->ds);
                }

                // Copy 4 INT8 values (one int32 word) to shared memory
                *((int *)&a_smem[load_tok][load_w * 4]) = ((const int *)bq8->qs)[load_w];
            } else {
                // Padding: zero out for tokens beyond ntokens
                if (load_w == 0) {
                    a_scale[load_tok] = 0.0f;
                }
                *((int *)&a_smem[load_tok][load_w * 4]) = 0;
            }
        }

        __syncthreads();

        // === Compute dp4a partial products ===
        // Each thread computes THREAD_M x THREAD_N output elements
        // using K=32 elements via 8 dp4a calls per (row, token) pair
        #pragma unroll
        for (int m = 0; m < TGEMM_THREAD_M; m++) {
            const int row_idx = tid_m * TGEMM_THREAD_M + m;
            const float w_dr = w_scale[row_idx];

            // Load weight row from shared memory into registers (32 bytes = 8 int32)
            int w_reg[8];
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                w_reg[k] = *((const int *)&w_smem[row_idx][k * 4]);
            }

            #pragma unroll
            for (int n = 0; n < TGEMM_THREAD_N; n++) {
                const int tok_idx = tid_n * TGEMM_THREAD_N + n;
                const float a_d = a_scale[tok_idx];

                int32_t isum = 0;
                #pragma unroll
                for (int k = 0; k < 8; k++) {
                    const int a_val = *((const int *)&a_smem[tok_idx][k * 4]);
                    isum = ggml_cuda_dp4a(w_reg[k], a_val, isum);
                }

                acc[m][n] += w_dr * a_d * (float)isum;
            }
        }

        __syncthreads();
    }

    // === Write results ===
    // dst layout: dst[row + token * dst_stride]
    #pragma unroll
    for (int m = 0; m < TGEMM_THREAD_M; m++) {
        const int out_row = thread_row_base + m;
        if (out_row >= nrows) continue;

        #pragma unroll
        for (int n = 0; n < TGEMM_THREAD_N; n++) {
            const int out_tok = thread_tok_base + n;
            if (out_tok >= ntokens) continue;

            dst[out_tok * dst_stride + out_row] = acc[m][n];
        }
    }
}

// ============================================================================
// Fused PQ4_0 FP16 MMA tiled GEMM kernel
//
// Dequants PQ4_0 weights to FP16 in shared memory, loads FP32 activations
// (converting to FP16 in-kernel), then feeds FP16 MMA tensor cores.
//
// C[nrows, ntokens] = W_pq4[nrows, ncols] . A_f32[ncols, ntokens]
//
// Tile: TILE_M=128 rows, TILE_N=64 tokens, TILE_K=32 (one PQ4_0 block)
// Warps: 16 warps, dim3(32, 16) block.
//   Warp layout: 8 along M (16 rows each), 2 along N (32 tokens each).
//   Each warp: 4 MMA N-tiles (8 tokens each) × 2 K halves = 8 MMA calls.
//
// MMA: mma.sync.m16n8k16.row.col.f32.f16.f16.f32
// CRITICAL: Block must be dim3(32, N_WARPS). mma.cuh uses threadIdx.x as lane ID.
//
// Shared memory (~30 KB):
//   w_smem[TILE_M][TILE_K + PAD] half = 128×40×2 = 10,240 bytes
//   a_smem[TILE_N][TILE_K + PAD] half = 64×40×2  =  5,120 bytes
//   PAD=8 halfs → stride 40 halfs = 80 bytes (20 banks, no power-of-2 conflict)
//
// Requires sm_75+ (Turing). Pre-Turing falls back to dp4a TGEMM.
// ============================================================================

#define MMA_TILE_M  128
#define MMA_TILE_N  64
#define MMA_TILE_K  32
#define MMA_PAD     8
#define MMA_NWARPS  16

// Fused FWHT + FP32→FP16 conversion.
// Reads FP32 activations with stride, applies 128-element FWHT in shared memory,
// writes FP16 output. Eliminates the intermediate FP32 FWHT buffer for the MMA path.
static __global__ void pq4_fwht_128_strided_to_f16(
        const float * __restrict__ src,
        half * __restrict__ dst,
        const int ncols,
        const int ntokens,
        const int64_t src_stride,   // floats between consecutive tokens in source
        const int64_t dst_stride) { // halfs between consecutive tokens in destination
    __shared__ float smem[128];

    const int blocks_per_token = ncols / 128;
    const int tok = blockIdx.x / blocks_per_token;
    const int blk = blockIdx.x % blocks_per_token;
    const int tid = threadIdx.x;
    const int elem = blk * 128 + tid;

    // Load FP32 from strided source
    smem[tid] = (tok < ntokens && elem < ncols)
        ? src[(int64_t)tok * src_stride + elem] : 0.0f;
    __syncthreads();

    // FWHT butterfly stages
    #pragma unroll
    for (int s = 1; s < 128; s <<= 1) {
        if (tid < 64) {
            const int i = (tid / s) * (2 * s) + (tid % s);
            const float a = smem[i], b = smem[i + s];
            smem[i] = a + b;
            smem[i + s] = a - b;
        }
        __syncthreads();
    }

    // Write FP16 to destination with stride
    if (tok < ntokens && elem < ncols) {
        dst[(int64_t)tok * dst_stride + elem] = __float2half(smem[tid] * 0.088388347648318f);
    }
}

// Fully fused single-token PQ4_0 matmul: FWHT + dequant + dot product in one kernel.
// No intermediate buffers, no pool allocations → CUDA graph compatible.
// Block: 128 threads = 4 warps, each warp processes 1 output row.
// Grid: (ceil(nrows / 4), n_expert_used) blocks.
// For each 128-element FWHT group:
//   1. All 128 threads cooperatively load + FWHT in shared memory
//   2. Each warp does FP32 dot product with its row's dequantized PQ4_0 weights
// Bandwidth-limited (not compute), so FP32 dot product matches dp4a throughput.
// kvalues_tq4[i] = i - 8 (verified in vecdotq.cuh:335, mmq.cuh:942).
#define FUSED_WARPS_PER_BLOCK 4

static __global__ void __launch_bounds__(128, 2)
mul_mat_vec_pq4_0_fused(
        const void * __restrict__ vx,
        const float * __restrict__ src,
        float * __restrict__ dst,
        const int32_t * __restrict__ ids,
        const int ncols,
        const int nrows,
        const int64_t stride_expert_bytes,
        const int64_t stride_col_dst) {

    const int expert_col = blockIdx.y;
    const int expert_id  = ids ? ids[expert_col] : 0;

    const int warp_id = threadIdx.x / 32;
    const int lane    = threadIdx.x % 32;
    const int row     = blockIdx.x * FUSED_WARPS_PER_BLOCK + warp_id;

    __shared__ float fwht_smem[128];

    const int n_blocks = ncols / PQ4_BLK;
    const block_pq4_0 * x_expert = (const block_pq4_0 *)((const char *)vx + expert_id * stride_expert_bytes);
    const block_pq4_0 * x_row = (row < nrows) ? x_expert + (int64_t)row * n_blocks : nullptr;

    float sumf = 0.0f;

    for (int k_base = 0; k_base < ncols; k_base += 128) {
        // Step 1: Cooperative FWHT — all 128 threads load 1 element each
        fwht_smem[threadIdx.x] = src[k_base + threadIdx.x];
        __syncthreads();

        // FWHT butterfly (64 active threads for 128 elements)
        #pragma unroll
        for (int s = 1; s < 128; s <<= 1) {
            if (threadIdx.x < 64) {
                const int i = (threadIdx.x / s) * (2 * s) + (threadIdx.x % s);
                const float a = fwht_smem[i];
                const float b = fwht_smem[i + s];
                fwht_smem[i]     = a + b;
                fwht_smem[i + s] = a - b;
            }
            __syncthreads();
        }

        if (row >= nrows) {
            __syncthreads();
            continue;
        }

        // Step 2: Per-warp FP32 dot product — 4 PQ4_0 blocks per FWHT group
        #pragma unroll
        for (int q = 0; q < 4; q++) {
            const block_pq4_0 * blk = x_row + (k_base / PQ4_BLK + q);
            const float dr = __half2float(blk->dr);

            // FWHT-rotated activation, normalized by 1/sqrt(128)
            const float act = fwht_smem[q * 32 + lane] * 0.088388347648318f;

            // Dequant weight: nibble → signed int → FP32
            const int nibble_byte = lane / 2;
            const int nibble_shift = (lane % 2) * 4;
            const int nibble_val = (blk->qs[nibble_byte] >> nibble_shift) & 0xF;
            const float w = dr * (float)(nibble_val - 8);

            sumf += w * act;
        }

        __syncthreads();
    }

    // Warp reduce
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sumf += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, sumf, offset);
    }

    if (lane == 0 && row < nrows) {
        dst[expert_col * stride_col_dst + row] = sumf;
    }
}

// Fused FWHT + Q8_1 quantization for single-token PQ4_0 dispatch.
// Reads FP32 activations directly from src1, applies 128-element FWHT
// in shared memory, quantizes each 32-element block to standard block_q8_1.
// Replaces 3 kernel launches (D2D copy + FWHT + quantize) with 1.
// Grid: ncols/128 blocks, 128 threads each.
static __global__ void pq4_fwht_128_to_q8_1(
        const float * __restrict__ src,
        void * __restrict__ vy,
        const int ncols,
        const int64_t src_stride) {
    __shared__ float smem[128];

    const int blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int elem = blk * 128 + tid;

    smem[tid] = (elem < ncols) ? src[elem] : 0.0f;
    __syncthreads();

    #pragma unroll
    for (int s = 1; s < 128; s <<= 1) {
        if (tid < 64) {
            const int i = (tid / s) * (2 * s) + (tid % s);
            const float a = smem[i], b = smem[i + s];
            smem[i] = a + b;
            smem[i + s] = a - b;
        }
        __syncthreads();
    }

    const float val = smem[tid] * 0.088388347648318f;

    const int q8_blk = tid / 32;
    const int lane = tid % 32;

    float amax = fabsf(val);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, amax, offset));
    }

    const float d = amax / 127.0f;
    const float d_inv = (d != 0.0f) ? 1.0f / d : 0.0f;
    const int8_t q = (int8_t)roundf(val * d_inv);

    float qsum = (float)q;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        qsum += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, qsum, offset);
    }

    const int q8_idx = blk * 4 + q8_blk;
    block_q8_1 * out = (block_q8_1 *)vy + q8_idx;
    out->qs[lane] = q;
    if (lane == 0) {
        out->ds = __halves2half2(__float2half(d), __float2half(d * qsum));
    }
}

static __global__ __launch_bounds__(32 * MMA_NWARPS, 2)
void mul_mat_tgemm_pq4_0_f16_mma(
        const void * __restrict__ vx,          // PQ4_0 weight matrix [nrows, ncols]
        const half * __restrict__ vy_f16,      // FP16 activations [ntokens, act_stride] (FWHT-rotated)
        float * __restrict__ dst,              // output [ntokens, nrows]
        const int ncols,
        const int nrows,
        const int ntokens,
        const int64_t act_stride,              // halfs between tokens in activation buffer
        const int64_t dst_stride) {
#if !defined(TURING_MMA_AVAILABLE)
    (void) vx; (void) vy_f16; (void) dst; (void) ncols; (void) nrows;
    (void) ntokens; (void) act_stride; (void) dst_stride;
#else
    const int n_blocks_k = ncols / PQ4_BLK;

    const int block_m = blockIdx.x * MMA_TILE_M;
    const int block_n = blockIdx.y * MMA_TILE_N;

    const int tid     = threadIdx.y * 32 + threadIdx.x;
    const int warp_id = threadIdx.y;
    const int warp_m  = warp_id % 8;
    const int warp_n  = warp_id / 8;

    constexpr int w_stride = MMA_TILE_K + MMA_PAD;  // 40 halfs
    constexpr int a_stride = MMA_TILE_K + MMA_PAD;  // 40 halfs

    __shared__ half w_smem[MMA_TILE_M][w_stride];   // 10 KB
    __shared__ half a_smem[MMA_TILE_N][a_stride];    // 5 KB

    using namespace ggml_cuda_mma;
    tile<16, 8, float> D[4];

    // Weight load: 512 threads, 4 per row, 128 rows
    const int w_load_row = tid / 4;
    const int w_load_j   = tid % 4;
    const int w_abs_row  = block_m + w_load_row;
    const bool w_valid   = w_abs_row < nrows;

    const block_pq4_0 * w_row_base = w_valid
        ? (const block_pq4_0 *)vx + (int64_t)w_abs_row * n_blocks_k
        : nullptr;

    // Activation load: 512 threads load 64 tokens × 32 halfs = 2048 halfs
    // 512 threads / 4 = 128 groups (but only 64 tokens × 2 groups needed = 128)
    // Use: 4 threads per token-group, 8 halfs per group via half2×2 (but we need 16B = cp.async unit)
    // Simpler: each thread loads 4 halfs (8 bytes) = half2 × 2
    const int a_load_tok  = tid / 8;        // 0..63
    const int a_load_k    = (tid % 8) * 4;  // 0,4,8,...,28
    const int a_abs_tok   = block_n + a_load_tok;
    const bool a_valid    = a_abs_tok < ntokens;

    const half2 h2_zero = __float2half2_rn(0.0f);

    for (int kb = 0; kb < n_blocks_k; kb++) {
        // === Dequant weight tile: PQ4_0 → FP16 in shared memory ===
        if (w_valid) {
            const block_pq4_0 * blk = w_row_base + kb;
            const float dr = __half2float(blk->dr);
            const int qs4 = get_int_b2(blk->qs, w_load_j);
            const int even_i8 = __vsubss4(qs4 & 0x0F0F0F0F, 0x08080808);
            const int odd_i8  = __vsubss4((qs4 >> 4) & 0x0F0F0F0F, 0x08080808);
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                const float f_even = dr * (float)(int8_t)((even_i8 >> (i*8)) & 0xFF);
                const float f_odd  = dr * (float)(int8_t)((odd_i8  >> (i*8)) & 0xFF);
                *((half2 *)&w_smem[w_load_row][w_load_j*8 + 2*i]) =
                    __float22half2_rn(make_float2(f_even, f_odd));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                *((half2 *)&w_smem[w_load_row][w_load_j*8 + 2*i]) = h2_zero;
            }
        }

        // === Load activation tile: FP16 directly from pre-converted buffer ===
        if (a_valid) {
            const half * src = vy_f16 + (int64_t)a_abs_tok * act_stride + kb * 32 + a_load_k;
            *((half2 *)&a_smem[a_load_tok][a_load_k + 0]) = *((const half2 *)(src + 0));
            *((half2 *)&a_smem[a_load_tok][a_load_k + 2]) = *((const half2 *)(src + 2));
        } else {
            *((half2 *)&a_smem[a_load_tok][a_load_k + 0]) = h2_zero;
            *((half2 *)&a_smem[a_load_tok][a_load_k + 2]) = h2_zero;
        }

        __syncthreads();

        // === MMA compute ===
        #pragma unroll
        for (int k_half = 0; k_half < 2; k_half++) {
            tile<16, 8, half2> A_tile;
            load_ldmatrix(A_tile, (const half2 *)&w_smem[warp_m*16][k_half*16], w_stride/2);

            #pragma unroll
            for (int n_tile = 0; n_tile < 4; n_tile++) {
                tile<8, 8, half2> B_tile;
                load_ldmatrix(B_tile, (const half2 *)&a_smem[(warp_n*4 + n_tile)*8][k_half*16], a_stride/2);
                mma(D[n_tile], A_tile, B_tile);
            }
        }

        __syncthreads();
    }

    // === Write-back ===
    #pragma unroll
    for (int n_tile = 0; n_tile < 4; n_tile++) {
        #pragma unroll
        for (int l = 0; l < D[n_tile].ne; l++) {
            const int out_row = block_m + warp_m*16 + D[n_tile].get_i(l);
            const int out_tok = block_n + warp_n*32 + n_tile*8 + D[n_tile].get_j(l);
            if (out_row < nrows && out_tok < ntokens) {
                dst[out_tok * dst_stride + out_row] = D[n_tile].x[l];
            }
        }
    }
#endif
}

void ggml_cuda_mul_mat_vec_pq4_0(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * dst) {

    GGML_ASSERT(src0->type == GGML_TYPE_PQ4_0);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);

    const int64_t ncols = src0->ne[0];
    const int64_t nrows = src0->ne[1];
    const int64_t ntokens = src1->ne[1];
    GGML_ASSERT(ncols % 128 == 0);

    // MoE: ids selects which experts to use; all share the same activation.
    // Only supported for single-token TG (multi-token MoE uses per-expert sort path).
    GGML_ASSERT(!ids || ntokens == 1);
    const int64_t n_expert_used = ids ? ids->ne[0] : 1;
    const int64_t stride_expert_bytes = ids ? src0->nb[2] : 0;
    const int64_t stride_col_dst_moe = dst->nb[1] / sizeof(float);

    const void    * src0_d = src0->data;
    const float   * src1_d = (const float *)src1->data;
    float         * dst_d  = (float *)dst->data;
    const int32_t * ids_d  = ids ? (const int32_t *)ids->data : nullptr;
    cudaStream_t    stream = ctx.stream();
    const int id = ggml_cuda_get_device();

    const int64_t ne0_padded = GGML_PAD(ncols, MATRIX_ROW_PADDING);
    const int64_t src1_stride = src1->nb[1] / sizeof(float);
    const int64_t dst_stride  = dst->nb[1] / sizeof(float);

    const int cc = ggml_cuda_info().devices[id].cc;
    const bool use_mma = ntokens > 1 && turing_mma_available(cc);

    if (use_mma) {
        // Multi-token MMA path: fused FWHT→FP16 + FP16 MMA tensor cores
        // Reads FP32 activations directly from src1, applies FWHT and converts to FP16
        // in a single kernel pass — eliminates the intermediate FP32 FWHT buffer entirely.
        const int64_t f16_n = ne0_padded * ntokens;
        ggml_cuda_pool_alloc<half> f16_buf(ctx.pool(id), f16_n);

        // Zero FP16 padding columns if needed
        if (ne0_padded > ncols) {
            for (int64_t t = 0; t < ntokens; t++) {
                cudaMemsetAsync(f16_buf.get() + t * ne0_padded + ncols, 0,
                                (ne0_padded - ncols) * sizeof(half), stream);
            }
        }

        // Fused FWHT + FP32→FP16: read src1 with stride, FWHT in smem, write FP16
        const int n_fwht_blocks = (int)((ncols / 128) * ntokens);
        pq4_fwht_128_strided_to_f16<<<n_fwht_blocks, 128, 0, stream>>>(
            src1_d, f16_buf.get(), (int)ncols, (int)ntokens,
            src1_stride, (int64_t)ne0_padded);

        const dim3 grid(
            (nrows   + MMA_TILE_M - 1) / MMA_TILE_M,
            (ntokens + MMA_TILE_N - 1) / MMA_TILE_N
        );
        const dim3 block(32, MMA_NWARPS);
        mul_mat_tgemm_pq4_0_f16_mma<<<grid, block, 0, stream>>>(
            src0_d, f16_buf.get(), dst_d,
            (int)ncols, (int)nrows, (int)ntokens,
            (int64_t)ne0_padded, dst_stride);
    } else if (ntokens == 1) {
        // Single-token: fused FWHT→Q8_1 + dp4a mat-vec.
        // Persistent scratch buffer sized once on first call — never freed/resized
        // during CUDA graph capture (cudaFree mid-capture creates dangling pointers).
        static void * s_q8_scratch = nullptr;
        if (s_q8_scratch == nullptr) {
            // 256KB covers ncols up to ~230K (any model). Allocated once, never freed.
            CUDA_CHECK(cudaMalloc(&s_q8_scratch, 256 * 1024));
        }
        GGML_ASSERT((ncols / QK8_1) * (int64_t)sizeof(block_q8_1) <= 256 * 1024);

        // The activation buffer is reused across decode steps, so a matching
        // pointer does not imply matching contents. Rotate every call: a stale
        // rotation silently corrupts the logits produced downstream.
        const int n_fwht_blocks = (int)(ncols / 128);
        pq4_fwht_128_to_q8_1<<<n_fwht_blocks, 128, 0, stream>>>(
            src1_d, s_q8_scratch, (int)ncols, src1_stride);

        const dim3 grid((nrows + PQ4_WARP_ROWS - 1) / PQ4_WARP_ROWS, (int)n_expert_used);
        const dim3 block(32, PQ4_WARP_ROWS);
        mul_mat_vec_pq4_0_dp4a<<<grid, block, 0, stream>>>(
            src0_d, s_q8_scratch, dst_d, ids_d,
            (int)ncols, (int)nrows, stride_expert_bytes, stride_col_dst_moe);
    } else {
        // Multi-token on pre-Turing: FP32 FWHT + Q8_1 + dp4a TGEMM
        ggml_cuda_pool_alloc<float> fwht_buf(ctx.pool(id), ne0_padded * ntokens);

        if (src1_stride == ncols) {
            // Tokens are already contiguous in src1, so the whole batch is one
            // flat copy.
            cudaMemcpyAsync(fwht_buf.get(), src1_d, ncols * ntokens * sizeof(float),
                            cudaMemcpyDeviceToDevice, stream);
        } else {
            // Strided source: gather each token to the contiguous layout.
            for (int64_t t = 0; t < ntokens; t++) {
                cudaMemcpyAsync(fwht_buf.get() + t * ncols, src1_d + t * src1_stride,
                                ncols * sizeof(float), cudaMemcpyDeviceToDevice, stream);
            }
        }
        // The flat FWHT below operates on the compact ncols*ntokens buffer, and
        // the Q8_1 quantize is invoked with input stride s01 = ncols while its
        // output is padded to ne0_padded. Both therefore require the activation
        // buffer to be packed contiguously at stride ncols. Padding the input
        // rows to ne0_padded (as an earlier revision did) both corrupted the
        // next token's activations and made the FWHT span token boundaries; the
        // quantize kernel zero-fills the i0 >= ncols output columns itself.

        ggml_cuda_fwht_raw(fwht_buf.get(), ncols * ntokens, 128, stream);

        const size_t q8_size_per_token = ne0_padded * sizeof(block_q8_1) / QK8_1;
        ggml_cuda_pool_alloc<char> q8_buf(ctx.pool(id), q8_size_per_token * ntokens);
        quantize_row_q8_1_cuda(fwht_buf.get(), nullptr, q8_buf.get(), GGML_TYPE_F32,
                               ncols, ncols, 0, 0, ne0_padded, ntokens, 1, 1, stream);

        const dim3 grid(
            (nrows   + TGEMM_TILE_M - 1) / TGEMM_TILE_M,
            (ntokens + TGEMM_TILE_N - 1) / TGEMM_TILE_N
        );
        const dim3 block(TGEMM_NTHREADS);
        mul_mat_tgemm_pq4_0_q8_1<<<grid, block, 0, stream>>>(
            src0_d, q8_buf.get(), dst_d,
            (int)ncols, (int)nrows, (int)ntokens,
            (int64_t)q8_size_per_token, dst_stride);
    }
}
