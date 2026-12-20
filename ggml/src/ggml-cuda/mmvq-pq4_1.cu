#include "common.cuh"
#include "vecdotq.cuh"
#include "common-context.cuh"
#include "common-math.cuh"
#include "common-arch.cuh"
#include "quantize.cuh"
#include "fwht.cuh"
#include "mma.cuh"
#include "cp-async.cuh"
#include "unary.cuh"
#include <algorithm>

// PQ4_1 custom CUDA kernels for matmul.
// QK=128: one PQ4_1 block = 128 elements = 66 bytes (2 FP16 dr + 64 nibble bytes).
// Nibble packing: first-half/second-half:
//   qs[j] = elem[j] | (elem[j+64] << 4) for j=0..63
//   Elements 0-63: low nibbles of qs[0..63]
//   Elements 64-127: high nibbles of qs[0..63]
// Dequant: val[i] = dr * (nibble(i) - 8)
//
// Debug / diagnostic environment variables handled by ggml_cuda_mul_mat_pq4_1:
//   GGML_PQ41_TRACE=1      Print one line per dispatch with shape and path
//                           (wmma / mma / dp4a-vec / dp4a-loop).  Handy when
//                           bisecting which kernel a problem is coming from.
//   GGML_PQ41_NO_WMMA=1    Force the HIP fallback path (dp4a-loop) even when
//                           hardware supports WMMA.  Lets you diff WMMA vs
//                           dp4a output directly for correctness regressions.
// Both checks are in the dispatcher (once per matmul) — negligible runtime cost.

#define PQ4_1_BLK  128
#define PQ4_1_WARP_ROWS 16
#define PQ4_1_FUSED_WARPS 4

// ============================================================================
// Single-token dp4a mat-vec with pre-quantized Q8_1 activations.
// One warp per output row, 16 rows per CUDA block.
// Each warp iterates over all PQ4_1 blocks (128 elements each = 4 Q8_1 blocks).
// ids != nullptr: MoE expert selection.
// ============================================================================
// Unified dp4a mat-vec for PQ4_1.
//   blockIdx.y — column index.
//   When `ids` is non-null, blockIdx.y selects the expert (MoE path) and
//   y_q8 points to a single shared activation row.
//   Otherwise, blockIdx.y selects the activation token and y_q8 is offset
//   by (blockIdx.y * y_stride_tokens_blocks) — this is how small-batch
//   speculative decoding avoids the per-token kernel-launch overhead.
static __global__ void mul_mat_vec_pq4_1_dp4a(
        const void * __restrict__ vx,
        const void * __restrict__ vy_q8,
        float * __restrict__ dst,
        const int32_t * __restrict__ ids,
        const int ncols, const int nrows,
        const int64_t stride_expert_bytes,
        const int64_t stride_col_dst,
        const int64_t y_stride_tokens_blocks) {

    const int expert_col = blockIdx.y;
    const int expert_id  = ids ? ids[expert_col] : 0;

    const int row = blockIdx.x * PQ4_1_WARP_ROWS + threadIdx.y;
    if (row >= nrows) return;

    const int lane = threadIdx.x;
    const int n_blocks = ncols / PQ4_1_BLK;
    const block_pq4_1 * x_expert = (const block_pq4_1 *)((const char *)vx + expert_id * stride_expert_bytes);
    const block_pq4_1 * x_row = x_expert + (int64_t)row * n_blocks;
    // Non-MoE multi-token path: advance y_q8 by `expert_col` tokens' worth
    // of Q8_1 blocks. When y_stride_tokens_blocks==0 we retain the single-
    // activation behavior used by MoE and single-token callers.
    const int64_t y_base_blocks = ids ? 0 : (int64_t) expert_col * y_stride_tokens_blocks;
    const block_q8_1 * y_q8 = ((const block_q8_1 *)vy_q8) + y_base_blocks;

    float sumf = 0.0f;

    for (int ib = lane; ib < n_blocks; ib += 32) {
        const block_pq4_1 * blk = x_row + ib;
        const float dr = __half2float(blk->dr);

        // One PQ4_1 block = 4 Q8_1 sub-blocks (128 elements / 32 per Q8_1 block)
        // Sub-group g: elements g*32..(g+1)*32-1
        //   g=0: elements 0-31  = low nibbles of qs[0..31]
        //   g=1: elements 32-63 = low nibbles of qs[32..63]
        //   g=2: elements 64-95 = high nibbles of qs[0..31]
        //   g=3: elements 96-127 = high nibbles of qs[32..63]
        #pragma unroll
        for (int g = 0; g < 4; g++) {
            const block_q8_1 * bq8 = y_q8 + ib*4 + g;
            const float d_q8 = __low2float(bq8->ds);

            int32_t isum = 0;
            // 8 dp4a calls per sub-group (32 elements / 4 per dp4a)
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                // Compute qs byte offset and shift for this sub-group
                const int qs_word_idx = (g < 2) ? (g*8 + j) : ((g-2)*8 + j);
                const int qs4 = get_int_b2(blk->qs, qs_word_idx);
                const int shift = (g < 2) ? 0 : 4;
                const int nibbles = (qs4 >> shift) & 0x0F0F0F0F;
                // Convert nibbles to signed INT8: subtract 8 from each byte
                const int weights = __vsubss4(nibbles, 0x08080808);
                const int q8_vals = ((const int *)bq8->qs)[j];
                isum = ggml_cuda_dp4a(weights, q8_vals, isum);
            }
            sumf += dr * d_q8 * (float)isum;
        }
    }

    // Warp reduction
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        sumf += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, sumf, offset);

    if (lane == 0) dst[expert_col * stride_col_dst + row] = sumf;
}

// ============================================================================
// Fused triple dp4a mat-vec for PQ4_1.  Three matmuls share one Q8_1
// activation buffer; blockIdx.y ∈ {0,1,2} selects weight/dst.  Safe under
// out-of-order dispatch because the graph allocator's pinning pass marks the
// three output tensors with GGML_TENSOR_FLAG_OUTPUT (see ggml-alloc.c:
// ggml_gallocr_pin_fusion_candidates).
// ============================================================================
static __global__ void mul_mat_vec_pq4_1_dp4a_qkv(
        const void * __restrict__ vx_q,
        const void * __restrict__ vx_k,
        const void * __restrict__ vx_v,
        const void * __restrict__ vy_q8,
        float * __restrict__ dst_q,
        float * __restrict__ dst_k,
        float * __restrict__ dst_v,
        const int ncols,
        const int nrows_q,
        const int nrows_k,
        const int nrows_v) {
    const void * vx;
    float * dst;
    int nrows;
    switch (blockIdx.y) {
        case 0: vx = vx_q; dst = dst_q; nrows = nrows_q; break;
        case 1: vx = vx_k; dst = dst_k; nrows = nrows_k; break;
        default: vx = vx_v; dst = dst_v; nrows = nrows_v; break;
    }

    const int row = blockIdx.x * PQ4_1_WARP_ROWS + threadIdx.y;
    if (row >= nrows) return;

    const int lane     = threadIdx.x;
    const int n_blocks = ncols / PQ4_1_BLK;
    const block_pq4_1 * x_row = (const block_pq4_1 *)vx + (int64_t)row * n_blocks;
    const block_q8_1  * y_q8  = (const block_q8_1 *)vy_q8;

    float sumf = 0.0f;
    for (int ib = lane; ib < n_blocks; ib += 32) {
        const block_pq4_1 * blk = x_row + ib;
        const float dr = __half2float(blk->dr);
        #pragma unroll
        for (int g = 0; g < 4; g++) {
            const block_q8_1 * bq8 = y_q8 + ib*4 + g;
            const float d_q8 = __low2float(bq8->ds);
            int32_t isum = 0;
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                const int qs_word_idx = (g < 2) ? (g*8 + j) : ((g-2)*8 + j);
                const int qs4 = get_int_b2(blk->qs, qs_word_idx);
                const int shift = (g < 2) ? 0 : 4;
                const int nibbles = (qs4 >> shift) & 0x0F0F0F0F;
                const int weights = __vsubss4(nibbles, 0x08080808);
                const int q8_vals = ((const int *)bq8->qs)[j];
                isum = ggml_cuda_dp4a(weights, q8_vals, isum);
            }
            sumf += dr * d_q8 * (float)isum;
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        sumf += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, sumf, offset);
    if (lane == 0) dst[row] = sumf;
}

// ============================================================================
// Fused FFN+GEGLU dp4a mat-vec for PQ4_1.
//
// Computes two matmuls sharing the same Q8_1 activation (ffn_gate and
// ffn_up) and applies the GEGLU epilogue `gelu(gate) * up` in the same
// kernel, writing directly to the GLU output buffer.  Replaces three
// separate launches (gate mm, up mm, GLU) with one.
//
// Each warp handles one output row: the 32 lanes cooperate on the reduction
// across ncols, computing both gate_dot and up_dot in lockstep so we only
// touch the Q8_1 activation bytes once per (row, ib) pair.
// ============================================================================
static __global__ void mul_mat_vec_pq4_1_dp4a_ffn_geglu(
        const void * __restrict__ vx_gate,
        const void * __restrict__ vx_up,
        const void * __restrict__ vy_q8,
        float * __restrict__ dst,
        const int ncols,
        const int nrows) {

    const int row = blockIdx.x * PQ4_1_WARP_ROWS + threadIdx.y;
    if (row >= nrows) return;

    const int lane = threadIdx.x;
    const int n_blocks = ncols / PQ4_1_BLK;
    const block_pq4_1 * x_row_gate = (const block_pq4_1 *)vx_gate + (int64_t)row * n_blocks;
    const block_pq4_1 * x_row_up   = (const block_pq4_1 *)vx_up   + (int64_t)row * n_blocks;
    const block_q8_1  * y_q8       = (const block_q8_1 *)vy_q8;

    float sum_gate = 0.0f;
    float sum_up   = 0.0f;

    for (int ib = lane; ib < n_blocks; ib += 32) {
        const block_pq4_1 * blk_gate = x_row_gate + ib;
        const block_pq4_1 * blk_up   = x_row_up   + ib;
        const float dr_gate = __half2float(blk_gate->dr);
        const float dr_up   = __half2float(blk_up->dr);

        #pragma unroll
        for (int g = 0; g < 4; g++) {
            const block_q8_1 * bq8 = y_q8 + ib*4 + g;
            const float d_q8 = __low2float(bq8->ds);
            int32_t isum_gate = 0;
            int32_t isum_up   = 0;
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                const int qs_word_idx = (g < 2) ? (g*8 + j) : ((g-2)*8 + j);
                const int shift = (g < 2) ? 0 : 4;

                const int qs4_g      = get_int_b2(blk_gate->qs, qs_word_idx);
                const int nibbles_g  = (qs4_g >> shift) & 0x0F0F0F0F;
                const int weights_g  = __vsubss4(nibbles_g, 0x08080808);

                const int qs4_u      = get_int_b2(blk_up->qs,   qs_word_idx);
                const int nibbles_u  = (qs4_u >> shift) & 0x0F0F0F0F;
                const int weights_u  = __vsubss4(nibbles_u, 0x08080808);

                const int q8_vals = ((const int *)bq8->qs)[j];
                isum_gate = ggml_cuda_dp4a(weights_g, q8_vals, isum_gate);
                isum_up   = ggml_cuda_dp4a(weights_u, q8_vals, isum_up);
            }
            sum_gate += dr_gate * d_q8 * (float)isum_gate;
            sum_up   += dr_up   * d_q8 * (float)isum_up;
        }
    }

    // Warp reduction
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_gate += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, sum_gate, offset);
        sum_up   += __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, sum_up,   offset);
    }

    if (lane == 0) {
        dst[row] = ggml_cuda_op_gelu_single(sum_gate) * sum_up;
    }
}

// ============================================================================
// dp4a TGEMM batch kernel for PQ4_1 x Q8_1 -> FP32
//
// C[nrows, ntokens] = W_pq4_1[nrows, ncols] . A_q8[ncols, ntokens]
//
// Tile: TILE_M=64, TILE_N=32, TILE_K=128 (one PQ4_1 block per K tile)
// 256 threads: 16x16 grid, each thread computes 4 rows x 2 tokens
// Shared memory:
//   W_smem: [64][128] int8_t = 8 KB (decoded weights)
//   A_smem: [32][128] int8_t = 4 KB (Q8_1 quants)
//   W_scale: [64] float = 256 bytes (PQ4_1 dr scales)
//   A_scale: [32][4] float = 512 bytes (Q8_1 d per 32-element sub-block)
//   Total: ~13 KB
// ============================================================================

#define TGEMM1_TILE_M  64
#define TGEMM1_TILE_N  32
#define TGEMM1_TILE_K  128
#define TGEMM1_NTHREADS 256
#define TGEMM1_THREAD_M 4
#define TGEMM1_THREAD_N 2

static __global__ void mul_mat_tgemm_pq4_1_q8_1(
        const void * __restrict__ vx,
        const char * __restrict__ vy_q8_base,
        float * __restrict__ dst,
        const int ncols,
        const int nrows,
        const int ntokens,
        const int64_t q8_stride,
        const int64_t dst_stride) {

    const int n_blocks_k = ncols / PQ4_1_BLK;

    const int block_m = blockIdx.x * TGEMM1_TILE_M;
    const int block_n = blockIdx.y * TGEMM1_TILE_N;

    const int tid = threadIdx.x;
    const int tid_m = tid % 16;
    const int tid_n = tid / 16;

    const int thread_row_base = block_m + tid_m * TGEMM1_THREAD_M;
    const int thread_tok_base = block_n + tid_n * TGEMM1_THREAD_N;

    float acc[TGEMM1_THREAD_M][TGEMM1_THREAD_N];
    #pragma unroll
    for (int m = 0; m < TGEMM1_THREAD_M; m++) {
        #pragma unroll
        for (int n = 0; n < TGEMM1_THREAD_N; n++) {
            acc[m][n] = 0.0f;
        }
    }

    // Shared memory for one K tile (128 elements = one PQ4_1 block)
    __shared__ int8_t  w_smem[TGEMM1_TILE_M][TGEMM1_TILE_K];
    __shared__ int8_t  a_smem[TGEMM1_TILE_N][TGEMM1_TILE_K];
    __shared__ float   w_scale[TGEMM1_TILE_M];
    __shared__ float   a_scale[TGEMM1_TILE_N][4]; // 4 Q8_1 sub-blocks per PQ4_1 block

    for (int kb = 0; kb < n_blocks_k; kb++) {
        // === Load weight tile: decode PQ4_1 nibbles to INT8 ===
        // 256 threads, 64 rows, each thread handles 2 bytes (4 elements via low+high nibble)
        // Strategy: 256 threads / 64 rows = 4 threads per row, each loads 32 elements
        // Thread's 32 elements: 16 low nibbles + 16 high nibbles from 16 qs bytes
        {
            const int load_row = tid / 4;       // 0..63: row within tile
            const int load_j   = tid % 4;       // 0..3: which 16-byte region
            const int abs_row  = block_m + load_row;

            if (abs_row < nrows) {
                const block_pq4_1 * blk = (const block_pq4_1 *)vx + (int64_t)abs_row * n_blocks_k + kb;

                if (load_j == 0) {
                    w_scale[load_row] = __half2float(blk->dr);
                }

                // Each thread decodes 16 bytes of qs → 32 INT8 values
                // load_j 0: qs[0..15]  → elements 0-15 (low) and 64-79 (high)
                // load_j 1: qs[16..31] → elements 16-31 (low) and 80-95 (high)
                // load_j 2: qs[32..47] → elements 32-47 (low) and 96-111 (high)
                // load_j 3: qs[48..63] → elements 48-63 (low) and 112-127 (high)
                const int qs_base = load_j * 16;
                #pragma unroll
                for (int i = 0; i < 16; i++) {
                    const uint8_t byte_val = blk->qs[qs_base + i];
                    // Low nibble → element qs_base + i (in range 0..63)
                    w_smem[load_row][qs_base + i]      = (int8_t)((byte_val & 0x0F) - 8);
                    // High nibble → element qs_base + i + 64 (in range 64..127)
                    w_smem[load_row][qs_base + i + 64]  = (int8_t)(((byte_val >> 4) & 0x0F) - 8);
                }
            } else {
                if (load_j == 0) {
                    w_scale[load_row] = 0.0f;
                }
                const int qs_base = load_j * 16;
                #pragma unroll
                for (int i = 0; i < 16; i++) {
                    w_smem[load_row][qs_base + i]      = 0;
                    w_smem[load_row][qs_base + i + 64]  = 0;
                }
            }
        }

        // === Load activation tile: copy Q8_1 quants to shared memory ===
        // Each token has 4 Q8_1 blocks for this K tile (128 elements / 32 per Q8_1)
        // 256 threads for 32 tokens × 128 bytes = 4096 bytes
        // 256 threads / 32 tokens = 8 threads per token, each loads 16 bytes (4 int32)
        {
            const int load_tok = tid / 8;   // 0..31: token within tile
            const int load_w   = tid % 8;   // 0..7: which 16-byte chunk
            const int abs_tok  = block_n + load_tok;

            if (abs_tok < ntokens) {
                // 4 Q8_1 blocks per PQ4_1 block
                const int sub_blk = load_w / 2;    // 0..3: which Q8_1 sub-block
                const int word_in = load_w % 2;    // 0..1: which half of Q8_1 qs (16 bytes each)
                const block_q8_1 * bq8 = (const block_q8_1 *)(vy_q8_base + (int64_t)abs_tok * q8_stride) + kb*4 + sub_blk;

                // Load scale (only first thread per token per sub-block)
                if (word_in == 0 && sub_blk < 4) {
                    a_scale[load_tok][sub_blk] = __low2float(bq8->ds);
                }

                // Copy 16 INT8 values (4 int32 words)
                const int elem_off = sub_blk * 32 + word_in * 16;
                #pragma unroll
                for (int w = 0; w < 4; w++) {
                    *((int *)&a_smem[load_tok][elem_off + w*4]) = ((const int *)bq8->qs)[word_in*4 + w];
                }
            } else {
                const int sub_blk = load_w / 2;
                const int word_in = load_w % 2;
                if (word_in == 0) {
                    a_scale[load_tok][sub_blk] = 0.0f;
                }
                const int elem_off = sub_blk * 32 + word_in * 16;
                #pragma unroll
                for (int w = 0; w < 4; w++) {
                    *((int *)&a_smem[load_tok][elem_off + w*4]) = 0;
                }
            }
        }

        __syncthreads();

        // === Compute dp4a partial products ===
        // Process 4 sub-groups of 32 elements each (matching Q8_1 sub-blocks)
        #pragma unroll
        for (int m = 0; m < TGEMM1_THREAD_M; m++) {
            const int row_idx = tid_m * TGEMM1_THREAD_M + m;
            const float w_dr = w_scale[row_idx];

            #pragma unroll
            for (int n = 0; n < TGEMM1_THREAD_N; n++) {
                const int tok_idx = tid_n * TGEMM1_THREAD_N + n;

                // Iterate over 4 Q8_1 sub-blocks
                #pragma unroll
                for (int g = 0; g < 4; g++) {
                    const float a_d = a_scale[tok_idx][g];
                    int32_t isum = 0;

                    #pragma unroll
                    for (int k = 0; k < 8; k++) {
                        const int w_val = *((const int *)&w_smem[row_idx][g*32 + k*4]);
                        const int a_val = *((const int *)&a_smem[tok_idx][g*32 + k*4]);
                        isum = ggml_cuda_dp4a(w_val, a_val, isum);
                    }

                    acc[m][n] += w_dr * a_d * (float)isum;
                }
            }
        }

        __syncthreads();
    }

    // === Write results ===
    #pragma unroll
    for (int m = 0; m < TGEMM1_THREAD_M; m++) {
        const int out_row = thread_row_base + m;
        if (out_row >= nrows) continue;

        #pragma unroll
        for (int n = 0; n < TGEMM1_THREAD_N; n++) {
            const int out_tok = thread_tok_base + n;
            if (out_tok >= ntokens) continue;

            dst[out_tok * dst_stride + out_row] = acc[m][n];
        }
    }
}

// ============================================================================
// Fused FWHT + FP32→FP16 conversion for MMA path.
// Reads FP32 activations with stride, applies 128-element FWHT in shared memory,
// writes FP16 output. Identical to PQ4_0's version — operates on activations only.
// ============================================================================
static __global__ void pq4_1_fwht_128_strided_to_f16(
        const float * __restrict__ src,
        half * __restrict__ dst,
        const int ncols,
        const int ntokens,
        const int64_t src_stride,
        const int64_t dst_stride) {
    __shared__ float smem[128];

    const int blocks_per_token = ncols / 128;
    const int tok = blockIdx.x / blocks_per_token;
    const int blk = blockIdx.x % blocks_per_token;
    const int tid = threadIdx.x;
    const int elem = blk * 128 + tid;

    smem[tid] = (tok < ntokens && elem < ncols)
        ? src[(int64_t)tok * src_stride + elem] : 0.0f;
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

    if (tok < ntokens && elem < ncols) {
        dst[(int64_t)tok * dst_stride + elem] = __float2half(smem[tid] * 0.088388347648318f);
    }
}

// ============================================================================
// Fully fused single-token PQ4_1 matmul: FWHT + dequant + dot product.
// Block: 128 threads = 4 warps, each warp processes 1 output row.
// Grid: (ceil(nrows / 4), n_expert_used).
// For each 128-element FWHT group (= 1 PQ4_1 block):
//   1. All 128 threads cooperatively load + FWHT in shared memory
//   2. Each warp does FP32 dot product with its row's dequantized PQ4_1 weights
// ============================================================================
static __global__ void __launch_bounds__(128, 2)
mul_mat_vec_pq4_1_fused(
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
    const int row     = blockIdx.x * PQ4_1_FUSED_WARPS + warp_id;

    __shared__ float fwht_smem[128];

    const int n_blocks = ncols / PQ4_1_BLK;
    const block_pq4_1 * x_expert = (const block_pq4_1 *)((const char *)vx + expert_id * stride_expert_bytes);
    const block_pq4_1 * x_row = (row < nrows) ? x_expert + (int64_t)row * n_blocks : nullptr;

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

        // Step 2: Per-warp FP32 dot product — 1 PQ4_1 block per FWHT group
        const int blk_idx = k_base / PQ4_1_BLK;
        const block_pq4_1 * blk = x_row + blk_idx;
        const float dr = __half2float(blk->dr);

        // Each warp (32 lanes) iterates 4 times to cover 128 elements
        #pragma unroll
        for (int q = 0; q < 4; q++) {
            const int elem_idx = q * 32 + lane; // 0..127 over 4 iterations

            // FWHT-rotated activation, normalized by 1/sqrt(128)
            const float act = fwht_smem[elem_idx] * 0.088388347648318f;

            // Dequant weight: first-half/second-half nibble packing
            const int byte_idx = elem_idx % 64;
            const int shift = (elem_idx / 64) * 4;
            const int nibble_val = (blk->qs[byte_idx] >> shift) & 0xF;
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

// ============================================================================
// Fused FWHT + Q8_1 quantization for single-token dispatch.
// Reads FP32 activations, applies 128-element FWHT in shared memory,
// quantizes each 32-element block to standard block_q8_1.
// Identical to PQ4_0's version — operates on activations only.
// Grid: ncols/128 blocks, 128 threads each.
// ============================================================================
static __global__ void pq4_1_fwht_128_to_q8_1(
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
    const int q8_lane = tid % 32;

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
    out->qs[q8_lane] = q;
    if (q8_lane == 0) {
        out->ds = __halves2half2(__float2half(d), __float2half(d * qsum));
    }
}

// ============================================================================
// FP16 MMA tiled GEMM kernel for PQ4_1.
//
// C[nrows, ntokens] = W_pq4_1[nrows, ncols] . A_f16[ncols, ntokens]
//
// Tile: TILE_M=128, TILE_N=64, TILE_K=128 (one PQ4_1 block per K tile)
// Warps: 16, dim3(32, 16).
//   8 along M (16 rows each), 2 along N (32 tokens each).
//   Each warp: 4 MMA N-tiles × 8 K halves = 32 MMA calls.
//
// Shared memory:
//   w_smem[128][128+8] half ~ 34 KB
//   a_smem[64][128+8] half  ~ 17 KB
//   Total ~ 51 KB
//
// Requires sm_75+ (Turing).
// ============================================================================

#define MMA1_TILE_M  128
#define MMA1_TILE_N  64
#define MMA1_TILE_K  128
#define MMA1_PAD     8
#define MMA1_NWARPS  16

// WMMA tile constants (used in dispatch even when AMD_WMMA_AVAILABLE is not set)
#define WMMA1_TILE_M  128
#define WMMA1_TILE_N  64
#define WMMA1_TILE_K  128
#define WMMA1_PAD     8
#define WMMA1_NWARPS  16

static __global__ __launch_bounds__(32 * MMA1_NWARPS, 1)
void mul_mat_tgemm_pq4_1_f16_mma(
        const void * __restrict__ vx,
        const half * __restrict__ vy_f16,
        float * __restrict__ dst,
        const int ncols,
        const int nrows,
        const int ntokens,
        const int64_t act_stride,
        const int64_t dst_stride) {
#if !defined(TURING_MMA_AVAILABLE)
    (void) vx; (void) vy_f16; (void) dst; (void) ncols; (void) nrows;
    (void) ntokens; (void) act_stride; (void) dst_stride;
#else
    const int n_blocks_k = ncols / PQ4_1_BLK;

    const int block_m = blockIdx.x * MMA1_TILE_M;
    const int block_n = blockIdx.y * MMA1_TILE_N;

    const int tid     = threadIdx.y * 32 + threadIdx.x;
    const int warp_id = threadIdx.y;
    const int warp_m  = warp_id % 8;
    const int warp_n  = warp_id / 8;

    constexpr int w_stride = MMA1_TILE_K + MMA1_PAD;  // 136 halfs
    constexpr int a_stride = MMA1_TILE_K + MMA1_PAD;  // 136 halfs

    // Dynamic shared memory to avoid exceeding static limits
    extern __shared__ half shared_mem[];
    half * w_smem_flat = shared_mem;                               // [128][136]
    half * a_smem_flat = shared_mem + MMA1_TILE_M * w_stride;      // [64][136]

    #define W_SMEM(r, c) w_smem_flat[(r) * w_stride + (c)]
    #define A_SMEM(r, c) a_smem_flat[(r) * a_stride + (c)]

    using namespace ggml_cuda_mma;
    tile<16, 8, float> D[4];

    // Weight load: 512 threads, 4 per row, 128 rows
    const int w_load_row = tid / 4;
    const int w_load_j   = tid % 4;  // 0..3: which 32-element chunk
    const int w_abs_row  = block_m + w_load_row;
    const bool w_valid   = w_abs_row < nrows;

    const block_pq4_1 * w_row_base = w_valid
        ? (const block_pq4_1 *)vx + (int64_t)w_abs_row * n_blocks_k
        : nullptr;

    // Activation load: 512 threads, 8 per token, 64 tokens
    const int a_load_tok  = tid / 8;        // 0..63
    const int a_load_k    = (tid % 8) * 16; // 0,16,32,...,112
    const int a_abs_tok   = block_n + a_load_tok;
    const bool a_valid    = a_abs_tok < ntokens;

    const half2 h2_zero = __float2half2_rn(0.0f);

    for (int kb = 0; kb < n_blocks_k; kb++) {
        // === Dequant weight tile: PQ4_1 → FP16 in shared memory ===
        // Each thread decodes 32 elements (16 bytes → 16 low + 16 high nibbles)
        if (w_valid) {
            const block_pq4_1 * blk = w_row_base + kb;
            const float dr = __half2float(blk->dr);

            // w_load_j selects which 16-byte chunk of qs[64]
            const int qs_base = w_load_j * 16;
            #pragma unroll
            for (int i = 0; i < 16; i++) {
                const uint8_t byte_val = blk->qs[qs_base + i];
                const int lo = (byte_val & 0x0F) - 8;
                const int hi = ((byte_val >> 4) & 0x0F) - 8;
                // Low nibble → element qs_base + i (0..63)
                W_SMEM(w_load_row, qs_base + i) = __float2half(dr * (float)lo);
                // High nibble → element qs_base + i + 64 (64..127)
                W_SMEM(w_load_row, qs_base + i + 64) = __float2half(dr * (float)hi);
            }
        } else {
            const int qs_base = w_load_j * 16;
            #pragma unroll
            for (int i = 0; i < 16; i++) {
                W_SMEM(w_load_row, qs_base + i) = __float2half(0.0f);
                W_SMEM(w_load_row, qs_base + i + 64) = __float2half(0.0f);
            }
        }

        // === Load activation tile: FP16 directly from pre-converted buffer ===
        if (a_valid) {
            const half * act_src = vy_f16 + (int64_t)a_abs_tok * act_stride + kb * PQ4_1_BLK + a_load_k;
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                *((half2 *)&A_SMEM(a_load_tok, a_load_k + 2*i)) = *((const half2 *)(act_src + 2*i));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                *((half2 *)&A_SMEM(a_load_tok, a_load_k + 2*i)) = h2_zero;
            }
        }

        __syncthreads();

        // === MMA compute: 8 k-halves × 4 n-tiles ===
        #pragma unroll
        for (int k_half = 0; k_half < 8; k_half++) {
            tile<16, 8, half2> A_tile;
            load_ldmatrix(A_tile, (const half2 *)&W_SMEM(warp_m*16, k_half*16), w_stride/2);

            #pragma unroll
            for (int n_tile = 0; n_tile < 4; n_tile++) {
                tile<8, 8, half2> B_tile;
                load_ldmatrix(B_tile, (const half2 *)&A_SMEM((warp_n*4 + n_tile)*8, k_half*16), a_stride/2);
                mma(D[n_tile], A_tile, B_tile);
            }
        }

        __syncthreads();
    }

    #undef W_SMEM
    #undef A_SMEM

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

// ============================================================================
// PQ4_1 TGEMM MMA kernel — narrow tile (TILE_N=16) for mid batches.
//
// Why: the wide kernel above uses TILE_N=64. For speculation batches of
// 8–31 tokens, 33 to 87% of the N axis is padded-slot work that never
// contributes to any real output. This variant shrinks the N tile to 16
// so that batches of 8–31 tokens are only 50-6% wasted.
//
// Geometry:
//   TILE_M=128, TILE_N=16, TILE_K=128
//   8 warps, arranged as 8 (M) × 1 (N) — each warp owns 16 rows × 16 tokens.
//   Per warp: 8 K-halves × 2 N-subtiles of 8 = 16 MMA m16n8k16 calls.
//
// Shared memory (dynamic):
//   w_smem[128][128+8] half ~ 34 KB   (same as wide kernel)
//   a_smem[16][128+8]  half ~  4.3 KB (vs 17 KB for TILE_N=64)
//   Total ~ 38 KB.
//
// Requires sm_75+ (Turing).
// ============================================================================

#define MMA2_TILE_M  128
#define MMA2_TILE_N  16
#define MMA2_TILE_K  128
#define MMA2_PAD     8
#define MMA2_NWARPS  16   // 8 M × 2 N, matching the wide kernel's occupancy

static __global__ __launch_bounds__(32 * MMA2_NWARPS, 1)
void mul_mat_tgemm_pq4_1_f16_mma_narrow(
        const void * __restrict__ vx,
        const half * __restrict__ vy_f16,
        float * __restrict__ dst,
        const int ncols,
        const int nrows,
        const int ntokens,
        const int64_t act_stride,
        const int64_t dst_stride) {
#if !defined(TURING_MMA_AVAILABLE)
    (void) vx; (void) vy_f16; (void) dst; (void) ncols; (void) nrows;
    (void) ntokens; (void) act_stride; (void) dst_stride;
#else
    const int n_blocks_k = ncols / PQ4_1_BLK;

    const int block_m = blockIdx.x * MMA2_TILE_M;
    const int block_n = blockIdx.y * MMA2_TILE_N;

    const int tid     = threadIdx.y * 32 + threadIdx.x;
    const int warp_id = threadIdx.y;         // 0..15
    const int warp_m  = warp_id % 8;         // 8 M-warps
    const int warp_n  = warp_id / 8;         // 2 N-warps

    constexpr int w_stride = MMA2_TILE_K + MMA2_PAD;  // 136 halfs
    constexpr int a_stride = MMA2_TILE_K + MMA2_PAD;  // 136 halfs

    // Dynamic shared memory.
    extern __shared__ half shared_mem[];
    half * w_smem_flat = shared_mem;                                // [128][136]
    half * a_smem_flat = shared_mem + MMA2_TILE_M * w_stride;       // [16][136]

    #define W_SMEM(r, c) w_smem_flat[(r) * w_stride + (c)]
    #define A_SMEM(r, c) a_smem_flat[(r) * a_stride + (c)]

    using namespace ggml_cuda_mma;
    // 1 N-subtile per warp (2 warp_n × 8 tokens each = 16 total).
    tile<16, 8, float> D;

    // Weight load: 512 threads, 4 per row, 128 rows (same layout as wide
    // kernel — each thread decodes one 16-byte chunk of qs[64]).
    const int w_load_row = tid / 4;
    const int w_load_j   = tid % 4;
    const int w_abs_row  = block_m + w_load_row;
    const bool w_valid   = w_abs_row < nrows;

    const block_pq4_1 * w_row_base = w_valid
        ? (const block_pq4_1 *)vx + (int64_t)w_abs_row * n_blocks_k
        : nullptr;

    // Activation load: 512 threads for 16 tokens × 128 K halfs.
    // 32 threads per token, 4 halfs per thread = 2 half2.
    const int a_load_tok  = tid / 32;         // 0..15
    const int a_load_k    = (tid % 32) * 4;   // 0, 4, 8, ..., 124
    const int a_abs_tok   = block_n + a_load_tok;
    const bool a_valid    = a_abs_tok < ntokens;

    const half2 h2_zero = __float2half2_rn(0.0f);

    for (int kb = 0; kb < n_blocks_k; kb++) {
        // === Dequant weight tile: PQ4_1 → FP16 in shared memory ===
        if (w_valid) {
            const block_pq4_1 * blk = w_row_base + kb;
            const float dr = __half2float(blk->dr);

            const int qs_base = w_load_j * 16;
            #pragma unroll
            for (int i = 0; i < 16; i++) {
                const uint8_t byte_val = blk->qs[qs_base + i];
                const int lo = (byte_val & 0x0F) - 8;
                const int hi = ((byte_val >> 4) & 0x0F) - 8;
                W_SMEM(w_load_row, qs_base + i)      = __float2half(dr * (float)lo);
                W_SMEM(w_load_row, qs_base + i + 64) = __float2half(dr * (float)hi);
            }
        } else {
            const int qs_base = w_load_j * 16;
            #pragma unroll
            for (int i = 0; i < 16; i++) {
                W_SMEM(w_load_row, qs_base + i)      = __float2half(0.0f);
                W_SMEM(w_load_row, qs_base + i + 64) = __float2half(0.0f);
            }
        }

        // === Load activation tile: FP16 directly from pre-converted buffer ===
        if (a_valid) {
            const half * act_src = vy_f16 + (int64_t)a_abs_tok * act_stride
                                 + kb * PQ4_1_BLK + a_load_k;
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                *((half2 *)&A_SMEM(a_load_tok, a_load_k + 2*i)) = *((const half2 *)(act_src + 2*i));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                *((half2 *)&A_SMEM(a_load_tok, a_load_k + 2*i)) = h2_zero;
            }
        }

        __syncthreads();

        // === MMA compute: 8 k-halves × 1 n-tile per warp ===
        #pragma unroll
        for (int k_half = 0; k_half < 8; k_half++) {
            tile<16, 8, half2> A_tile;
            load_ldmatrix(A_tile, (const half2 *)&W_SMEM(warp_m*16, k_half*16), w_stride/2);

            tile<8, 8, half2> B_tile;
            load_ldmatrix(B_tile, (const half2 *)&A_SMEM(warp_n*8, k_half*16), a_stride/2);
            mma(D, A_tile, B_tile);
        }

        __syncthreads();
    }

    #undef W_SMEM
    #undef A_SMEM

    // === Write-back ===
    #pragma unroll
    for (int l = 0; l < D.ne; l++) {
        const int out_row = block_m + warp_m*16 + D.get_i(l);
        const int out_tok = block_n + warp_n*8 + D.get_j(l);
        if (out_row < nrows && out_tok < ntokens) {
            dst[out_tok * dst_stride + out_row] = D.x[l];
        }
    }
#endif
}

// ============================================================================
// WMMA PQ4_1 TGEMM for RDNA3/RDNA4:
//   Dequant PQ4_1 → FP16 in shared memory, WMMA 16×16×16 FP16 accumulation.
//   Same tile geometry as the CUDA MMA kernel, but uses load_generic() instead
//   of load_ldmatrix(). The mma.cuh tile system handles RDNA3/RDNA4 differences.
//
// Shared memory layout (dynamic allocation):
//   w_smem[128][128+8] half ~ 34 KB
//   a_smem[64][128+8] half  ~ 17 KB
//   Total ~ 51 KB (fits RDNA3 64 KB LDS)
//
// NOTE: gated by GGML_USE_HIP (not AMD_WMMA_AVAILABLE) so the kernel symbol
// exists on the host side of the dispatcher. On non-RDNA3/4 device targets
// the body is a no-op (the runtime amd_wmma_available(cc) check never lets
// the dispatcher launch it there anyway).
// ============================================================================

#if defined(GGML_USE_HIP)
static __global__ __launch_bounds__(32 * WMMA1_NWARPS, 1)
void mul_mat_tgemm_pq4_1_f16_wmma(
        const void * __restrict__ vx,
        const half * __restrict__ vy_f16,
        float * __restrict__ dst,
        const int ncols,
        const int nrows,
        const int ntokens,
        const int64_t act_stride,
        const int64_t dst_stride) {
#if !defined(AMD_WMMA_AVAILABLE)
    // Non-RDNA3/4 device targets: no-op stub. Runtime dispatcher never launches
    // this kernel on unsupported hardware.
    (void)vx; (void)vy_f16; (void)dst; (void)ncols; (void)nrows;
    (void)ntokens; (void)act_stride; (void)dst_stride;
#else
    const int n_blocks_k = ncols / PQ4_1_BLK;

    const int block_m = blockIdx.x * WMMA1_TILE_M;
    const int block_n = blockIdx.y * WMMA1_TILE_N;

    const int tid     = threadIdx.y * 32 + threadIdx.x;
    const int warp_id = threadIdx.y;
    const int warp_m  = warp_id % 8;
    const int warp_n  = warp_id / 8;

    // w_smem: [output_row][K]  — WMMA A layout: lane L holds row (L%16) of A.
    // a_smem: [token][K]       — WMMA B layout: per AMD RDNA3 ISA, B's lane L
    //                            holds COLUMN (L%16) of B with all K values.
    //                            With B stored column-major in memory, that
    //                            means rows = tokens (the N dimension), and
    //                            lane L reads 16 K-values starting at row
    //                            (N-index) = L%16.
    constexpr int w_stride = WMMA1_TILE_K + WMMA1_PAD;  // 136 halfs
    constexpr int a_stride = WMMA1_TILE_K + WMMA1_PAD;  // 136 halfs

    extern __shared__ half shared_mem[];
    half * w_smem_flat = shared_mem;                               // [128][136]
    half * a_smem_flat = shared_mem + WMMA1_TILE_M * w_stride;     // [64][136]

    #define W_SMEM_WMMA(r, c) w_smem_flat[(r) * w_stride + (c)]
    #define A_SMEM_WMMA(t, k) a_smem_flat[(t) * a_stride + (k)]

    using namespace ggml_cuda_mma;

    // WMMA m16n16k16 produces 16×16 FP32 output tiles.  Each warp owns
    // 16 rows × 32 tokens → two 16×16 tiles per warp.
    //
    // IMPORTANT: A/B tiles must use DATA_LAYOUT_I_MAJOR_MIRRORED on RDNA3 so
    // each thread's fragment is 16 halfs (= 8 half2), matching halfx16_t in
    // the __builtin_amdgcn_wmma_f32_16x16x16_f16_w32 intrinsic.  With the
    // default I_MAJOR layout each thread would only hold 8 halfs and the
    // reinterpret_cast in mma() reads past the end → HSA 0x1016 hardware
    // exception (what the original kernel hit on every run — only stayed
    // hidden because the host-side dispatcher never actually called this
    // kernel).
    //
    // D (output accumulator) uses DATA_LAYOUT_J_MAJOR — per mma.cuh this is
    // the correct layout for int/float matrix C on RDNA3.  With J_MAJOR,
    // get_i(l) = 2*l + tid/16 and get_j(l) = tid%16, which matches the
    // actual hardware output distribution of
    // __builtin_amdgcn_wmma_f32_16x16x16_f16_w32.  Using I_MAJOR here silently
    // transposes the output → garbage tokens.
    tile<16, 16, float, DATA_LAYOUT_J_MAJOR> D[2];

    // Weight load: 512 threads, 4 per row, 128 rows
    const int w_load_row = tid / 4;
    const int w_load_j   = tid % 4;  // 0..3: which 32-element chunk
    const int w_abs_row  = block_m + w_load_row;
    const bool w_valid   = w_abs_row < nrows;

    const block_pq4_1 * w_row_base = w_valid
        ? (const block_pq4_1 *)vx + (int64_t)w_abs_row * n_blocks_k
        : nullptr;

    // Activation load: 512 threads, 8 per token, 64 tokens
    const int a_load_tok  = tid / 8;        // 0..63
    const int a_load_k    = (tid % 8) * 16; // 0,16,32,...,112
    const int a_abs_tok   = block_n + a_load_tok;
    const bool a_valid    = a_abs_tok < ntokens;

    const half2 h2_zero = __float2half2_rn(0.0f);

    for (int kb = 0; kb < n_blocks_k; kb++) {
        // === Dequant weight tile: PQ4_1 → FP16 in shared memory ===
        if (w_valid) {
            const block_pq4_1 * blk = w_row_base + kb;
            const float dr = __half2float(blk->dr);

            const int qs_base = w_load_j * 16;
            #pragma unroll
            for (int i = 0; i < 16; i++) {
                const uint8_t byte_val = blk->qs[qs_base + i];
                const int lo = (byte_val & 0x0F) - 8;
                const int hi = ((byte_val >> 4) & 0x0F) - 8;
                W_SMEM_WMMA(w_load_row, qs_base + i) = __float2half(dr * (float)lo);
                W_SMEM_WMMA(w_load_row, qs_base + i + 64) = __float2half(dr * (float)hi);
            }
        } else {
            const int qs_base = w_load_j * 16;
            #pragma unroll
            for (int i = 0; i < 16; i++) {
                W_SMEM_WMMA(w_load_row, qs_base + i) = __float2half(0.0f);
                W_SMEM_WMMA(w_load_row, qs_base + i + 64) = __float2half(0.0f);
            }
        }

        // === Load activation tile: a_smem[token][K] — coalesced in K ===
        if (a_valid) {
            const half * act_src = vy_f16 + (int64_t)a_abs_tok * act_stride + kb * PQ4_1_BLK + a_load_k;
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                *((half2 *)&A_SMEM_WMMA(a_load_tok, a_load_k + 2*i)) = *((const half2 *)(act_src + 2*i));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                *((half2 *)&A_SMEM_WMMA(a_load_tok, a_load_k + 2*i)) = h2_zero;
            }
        }

        __syncthreads();

        // === WMMA compute: 8 k-steps × 2 n-tiles ===
        // Each WMMA op consumes K=16 halfs per (warp, K-step) so the 128-wide
        // K tile becomes 8 outer iterations. Per iteration, each warp produces
        // two 16×16 output tiles (N = 32 tokens / 16 = 2).
        // Per AMD RDNA3 ISA WMMA: B lane L holds column (L%16) of B.
        // a_smem is [token][K]; lane reading "row L%16" of a_smem gets 16
        // K-values for token (L%16) — which the hardware interprets as
        // the L%16-th column of B.
        #pragma unroll
        for (int k_step = 0; k_step < 8; k_step++) {
            tile<16, 8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED> A_tile;
            load_generic(A_tile, (const half2 *)&W_SMEM_WMMA(warp_m*16, k_step*16), w_stride/2);

            #pragma unroll
            for (int n_tile = 0; n_tile < 2; n_tile++) {
                tile<16, 8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED> B_tile;
                load_generic(B_tile, (const half2 *)&A_SMEM_WMMA(warp_n*32 + n_tile*16, k_step*16), a_stride/2);
                mma(D[n_tile], A_tile, B_tile);
            }
        }

        __syncthreads();
    }

    #undef W_SMEM_WMMA
    #undef A_SMEM_WMMA

    // === Write-back === two 16×16 tiles per warp.
    // With J_MAJOR D tile: get_i returns the M index (output row),
    //                       get_j returns the N index (token).
    #pragma unroll
    for (int n_tile = 0; n_tile < 2; n_tile++) {
        #pragma unroll
        for (int l = 0; l < D[n_tile].ne; l++) {
            const int out_row = block_m + warp_m*16 + D[n_tile].get_i(l);
            const int out_tok = block_n + warp_n*32 + n_tile*16 + D[n_tile].get_j(l);
            if (out_row < nrows && out_tok < ntokens) {
                dst[out_tok * dst_stride + out_row] = D[n_tile].x[l];
            }
        }
    }
#endif  // AMD_WMMA_AVAILABLE
}
#endif  // GGML_USE_HIP

// ============================================================================
// Dispatch function: routes to appropriate kernel based on token count and CC.
// ============================================================================
void ggml_cuda_mul_mat_pq4_1(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * dst) {

    GGML_ASSERT(src0->type == GGML_TYPE_PQ4_1);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);

    const int64_t ncols = src0->ne[0];
    const int64_t nrows = src0->ne[1];
    const int64_t ntokens = src1->ne[1];
    GGML_ASSERT(ncols % 128 == 0);

    // ids != nullptr: single-token MoE (from mul_mat_id intercept).
    // Multi-token MoE goes through per-expert fallback, never reaches here.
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

    // Token-count dispatch for PQ4_1 matmul:
    //   ntokens == 1        → dp4a-vec (single-token mat-vec with Q8_1)
    //   ntokens ∈ [2, 7]    → dp4a-loop (grid.y = ntokens, weights read N× but
    //                          no MMA tile waste) — memory-bound sweet spot
    //   ntokens ∈ [8, 31]   → MMA narrow (TILE_N=16, <50% tile waste)
    //   ntokens ≥ 32        → MMA wide (TILE_N=64, tile saturates)
    //
    // The narrow MMA reads weights (ntokens/16) times per matmul, so it
    // crosses over with the wide MMA around batch 32 where the wide tile
    // starts to be worth its weight-amortisation advantage.
    // Sweep on Blackwell (RTX PRO 6000) shows the kernel crossover points:
    //   ntokens 2-7:  dp4a-loop wins (narrow MMA still has >50% tile waste)
    //   ntokens 8-31: narrow MMA wins (wide MMA has >50% tile waste)
    //   ntokens 32+:  wide MMA wins (tile saturates)
    const bool use_mma_narrow = !ids && ntokens >= 8 && ntokens < 32
                             && turing_mma_available(cc);
    const bool use_dp4a_loop  = !ids && ntokens >= 2 && !use_mma_narrow
                             && turing_mma_available(cc);
    const bool use_mma  = ntokens > 1 && !use_dp4a_loop && !use_mma_narrow
                       && turing_mma_available(cc);
#if defined(GGML_USE_HIP)
    // Runtime check: the WMMA kernel body is only compiled with real logic on
    // RDNA3/RDNA4 device targets (guarded by AMD_WMMA_AVAILABLE inside).
    // amd_wmma_available(cc) is a host-side probe of the actual device.
    // GGML_PQ41_NO_WMMA=1 forces the dp4a-loop fallback for diff/bisect.
    const bool use_wmma = ntokens > 1 && amd_wmma_available(cc)
                        && getenv("GGML_PQ41_NO_WMMA") == nullptr;
#else
    const bool use_wmma = false;
#endif

    if (getenv("GGML_PQ41_TRACE")) {
        const char * path;
        if (use_wmma)                  path = "wmma";
        else if (use_mma_narrow)       path = "mma-narrow";
        else if (use_mma)              path = "mma";
        else if (ntokens == 1)         path = "dp4a-vec";
        else if (use_dp4a_loop)        path = "dp4a-loop-small";
        else                           path = "dp4a-loop";
        fprintf(stderr, "pq4_1: path=%s ncols=%lld nrows=%lld ntokens=%lld\n",
                path, (long long)ncols, (long long)nrows, (long long)ntokens);
    }

    if (use_dp4a_loop) {
        // Small-batch dp4a multi-token mat-vec. One batched Q8_1 quantize
        // + one kernel launch with grid.y = ntokens. Each block's y axis
        // offsets into the per-token Q8_1 blocks via the y_stride_blocks
        // parameter. This keeps the memory-bound matmul at one launch per
        // PQ4_1 op (vs the 128x64 MMA tile that wastes 95%+ of compute
        // for ntokens < 8) while avoiding the N-launch overhead of the
        // simple per-token loop.
        const size_t q8_size_per_token = ne0_padded * sizeof(block_q8_1) / QK8_1;
        ggml_cuda_pool_alloc<char> q8_buf(ctx.pool(id), q8_size_per_token * ntokens);

        quantize_row_q8_1_cuda(src1_d, nullptr, q8_buf.get(), GGML_TYPE_PQ4_1,
                               ncols, src1_stride, 0, 0,
                               ne0_padded, ntokens, 1, 1, stream);

        const int64_t y_stride_blocks = ne0_padded / QK8_1;

        const dim3 grid((nrows + PQ4_1_WARP_ROWS - 1) / PQ4_1_WARP_ROWS, (int) ntokens);
        const dim3 block_dim(32, PQ4_1_WARP_ROWS);
        mul_mat_vec_pq4_1_dp4a<<<grid, block_dim, 0, stream>>>(
            src0_d, q8_buf.get(), dst_d, nullptr,
            (int)ncols, (int)nrows, 0, dst_stride, y_stride_blocks);
        return;
    }

    if (use_mma_narrow) {
        // Narrow-tile MMA path (TILE_N=16). Wins at 8 ≤ ntokens < 32
        // because the wide (TILE_N=64) kernel wastes >50% of the tile
        // for these batch sizes.
        const int64_t f16_n = ne0_padded * ntokens;
        ggml_cuda_pool_alloc<half> f16_buf(ctx.pool(id), f16_n);

        if (ne0_padded > ncols) {
            for (int64_t t = 0; t < ntokens; t++) {
                cudaMemsetAsync(f16_buf.get() + t * ne0_padded + ncols, 0,
                                (ne0_padded - ncols) * sizeof(half), stream);
            }
        }

        const int n_fwht_blocks = (int)((ncols / 128) * ntokens);
        pq4_1_fwht_128_strided_to_f16<<<n_fwht_blocks, 128, 0, stream>>>(
            src1_d, f16_buf.get(), (int)ncols, (int)ntokens,
            src1_stride, (int64_t)ne0_padded);

        const dim3 grid(
            (nrows   + MMA2_TILE_M - 1) / MMA2_TILE_M,
            (ntokens + MMA2_TILE_N - 1) / MMA2_TILE_N
        );
        const dim3 block(32, MMA2_NWARPS);
        const size_t smem_size = (MMA2_TILE_M * (MMA2_TILE_K + MMA2_PAD) +
                                  MMA2_TILE_N * (MMA2_TILE_K + MMA2_PAD)) * sizeof(half);
        CUDA_SET_SHARED_MEMORY_LIMIT(mul_mat_tgemm_pq4_1_f16_mma_narrow, smem_size);
        mul_mat_tgemm_pq4_1_f16_mma_narrow<<<grid, block, smem_size, stream>>>(
            src0_d, f16_buf.get(), dst_d,
            (int)ncols, (int)nrows, (int)ntokens,
            (int64_t)ne0_padded, dst_stride);
    } else if (use_mma) {
        // Wide-tile MMA path (TILE_N=64). Saturates at ntokens ≥ 32.
        const int64_t f16_n = ne0_padded * ntokens;
        ggml_cuda_pool_alloc<half> f16_buf(ctx.pool(id), f16_n);

        if (ne0_padded > ncols) {
            for (int64_t t = 0; t < ntokens; t++) {
                cudaMemsetAsync(f16_buf.get() + t * ne0_padded + ncols, 0,
                                (ne0_padded - ncols) * sizeof(half), stream);
            }
        }

        const int n_fwht_blocks = (int)((ncols / 128) * ntokens);
        pq4_1_fwht_128_strided_to_f16<<<n_fwht_blocks, 128, 0, stream>>>(
            src1_d, f16_buf.get(), (int)ncols, (int)ntokens,
            src1_stride, (int64_t)ne0_padded);

        const dim3 grid(
            (nrows   + MMA1_TILE_M - 1) / MMA1_TILE_M,
            (ntokens + MMA1_TILE_N - 1) / MMA1_TILE_N
        );
        const dim3 block(32, MMA1_NWARPS);
        // Dynamic shared memory: w_smem + a_smem (~51 KB, exceeds 48 KB default)
        const size_t smem_size = (MMA1_TILE_M * (MMA1_TILE_K + MMA1_PAD) +
                                  MMA1_TILE_N * (MMA1_TILE_K + MMA1_PAD)) * sizeof(half);
        CUDA_SET_SHARED_MEMORY_LIMIT(mul_mat_tgemm_pq4_1_f16_mma, smem_size);
        mul_mat_tgemm_pq4_1_f16_mma<<<grid, block, smem_size, stream>>>(
            src0_d, f16_buf.get(), dst_d,
            (int)ncols, (int)nrows, (int)ntokens,
            (int64_t)ne0_padded, dst_stride);
#if defined(GGML_USE_HIP)
    } else if (use_wmma) {
        // Multi-token WMMA path: fused FWHT→FP16 + WMMA tensor cores (RDNA3/RDNA4)
        const int64_t f16_n = ne0_padded * ntokens;
        ggml_cuda_pool_alloc<half> f16_buf(ctx.pool(id), f16_n);

        if (ne0_padded > ncols) {
            for (int64_t t = 0; t < ntokens; t++) {
                cudaMemsetAsync(f16_buf.get() + t * ne0_padded + ncols, 0,
                                (ne0_padded - ncols) * sizeof(half), stream);
            }
        }

        const int n_fwht_blocks = (int)((ncols / 128) * ntokens);
        pq4_1_fwht_128_strided_to_f16<<<n_fwht_blocks, 128, 0, stream>>>(
            src1_d, f16_buf.get(), (int)ncols, (int)ntokens,
            src1_stride, (int64_t)ne0_padded);

        const dim3 grid(
            (nrows   + WMMA1_TILE_M - 1) / WMMA1_TILE_M,
            (ntokens + WMMA1_TILE_N - 1) / WMMA1_TILE_N
        );
        const dim3 block(32, WMMA1_NWARPS);
        // Dynamic shared memory: w_smem + a_smem (~51 KB, exceeds 48 KB default)
        const size_t smem_size = (WMMA1_TILE_M * (WMMA1_TILE_K + WMMA1_PAD) +
                                  WMMA1_TILE_N * (WMMA1_TILE_K + WMMA1_PAD)) * sizeof(half);
        mul_mat_tgemm_pq4_1_f16_wmma<<<grid, block, smem_size, stream>>>(
            src0_d, f16_buf.get(), dst_d,
            (int)ncols, (int)nrows, (int)ntokens,
            (int64_t)ne0_padded, dst_stride);
#endif // GGML_USE_HIP
    } else if (ntokens == 1) {
        // Single-token: fused FWHT→Q8_1 quantize + dp4a mat-vec
        const size_t q8_size = ne0_padded * sizeof(block_q8_1) / QK8_1;
        ggml_cuda_pool_alloc<char> q8_buf(ctx.pool(id), q8_size);
        // GGML_TYPE_PQ4_1 → needs_fwht_quantize() == true → uses fused FWHT+Q8_1 kernel
        quantize_row_q8_1_cuda(src1_d, nullptr, q8_buf.get(), GGML_TYPE_PQ4_1,
                               ncols, src1_stride, 0, 0, ne0_padded, 1, 1, 1, stream);

        const dim3 grid((nrows + PQ4_1_WARP_ROWS - 1) / PQ4_1_WARP_ROWS, (int)n_expert_used);
        const dim3 block_dim(32, PQ4_1_WARP_ROWS);
        mul_mat_vec_pq4_1_dp4a<<<grid, block_dim, 0, stream>>>(
            src0_d, q8_buf.get(), dst_d, ids_d,
            (int)ncols, (int)nrows, stride_expert_bytes, stride_col_dst_moe,
            /*y_stride_tokens_blocks=*/ 0);
    } else {
#if defined(GGML_USE_HIP)
        // HIP fallback: dp4a TGEMM hangs on RDNA — process tokens one at a time
        // via the working single-token dp4a mat-vec path.
        const size_t q8_size = ne0_padded * sizeof(block_q8_1) / QK8_1;
        ggml_cuda_pool_alloc<char> q8_buf(ctx.pool(id), q8_size);

        for (int64_t t = 0; t < ntokens; t++) {
            const float * src1_tok = src1_d + t * src1_stride;
            float       * dst_tok  = dst_d  + t * dst_stride;

            quantize_row_q8_1_cuda(src1_tok, nullptr, q8_buf.get(), GGML_TYPE_PQ4_1,
                                   ncols, src1_stride, 0, 0, ne0_padded, 1, 1, 1, stream);

            const dim3 grid((nrows + PQ4_1_WARP_ROWS - 1) / PQ4_1_WARP_ROWS, 1);
            const dim3 block_dim(32, PQ4_1_WARP_ROWS);
            mul_mat_vec_pq4_1_dp4a<<<grid, block_dim, 0, stream>>>(
                src0_d, q8_buf.get(), dst_tok, nullptr,
                (int)ncols, (int)nrows, 0, 0, /*y_stride_tokens_blocks=*/ 0);
        }
#else
        // Multi-token on pre-Turing: FP32 FWHT + Q8_1 + dp4a TGEMM
        ggml_cuda_pool_alloc<float> fwht_buf(ctx.pool(id), ne0_padded * ntokens);

        if (src1_stride == ncols) {
            cudaMemcpyAsync(fwht_buf.get(), src1_d, ncols * ntokens * sizeof(float),
                            cudaMemcpyDeviceToDevice, stream);
        } else {
            // Strided source: gather each token to the contiguous layout.
            for (int64_t t = 0; t < ntokens; t++) {
                cudaMemcpyAsync(fwht_buf.get() + t * ncols, src1_d + t * src1_stride,
                                ncols * sizeof(float), cudaMemcpyDeviceToDevice, stream);
            }
        }
        // The flat FWHT and the Q8_1 quantize (input stride ncols) both need the
        // activations packed at stride ncols; the quantize kernel zero-fills the
        // padded output columns itself.

        ggml_cuda_fwht_raw(fwht_buf.get(), ncols * ntokens, 128, stream);

        const size_t q8_size_per_token = ne0_padded * sizeof(block_q8_1) / QK8_1;
        ggml_cuda_pool_alloc<char> q8_buf(ctx.pool(id), q8_size_per_token * ntokens);
        quantize_row_q8_1_cuda(fwht_buf.get(), nullptr, q8_buf.get(), GGML_TYPE_F32,
                               ncols, ncols, 0, 0, ne0_padded, ntokens, 1, 1, stream);

        const dim3 grid(
            (nrows   + TGEMM1_TILE_M - 1) / TGEMM1_TILE_M,
            (ntokens + TGEMM1_TILE_N - 1) / TGEMM1_TILE_N
        );
        const dim3 block_dim(TGEMM1_NTHREADS);
        mul_mat_tgemm_pq4_1_q8_1<<<grid, block_dim, 0, stream>>>(
            src0_d, q8_buf.get(), dst_d,
            (int)ncols, (int)nrows, (int)ntokens,
            (int64_t)q8_size_per_token, dst_stride);
#endif
    }
}

// ============================================================================
// Fused QKV dispatcher.  The allocator pins Q/K/V matmul output buffers
// (ggml-alloc.c: ggml_gallocr_pin_fusion_candidates) so we can safely
// dispatch all three at the first node's graph position.
// ============================================================================
bool ggml_cuda_mul_mat_pq4_1_qkv(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm_q,
        const ggml_tensor * mm_k,
        const ggml_tensor * mm_v) {
    if (!mm_q || !mm_k) return false;
    if (mm_q->op != GGML_OP_MUL_MAT || mm_k->op != GGML_OP_MUL_MAT) return false;
    if (mm_v && mm_v->op != GGML_OP_MUL_MAT) return false;

    const ggml_tensor * w_q = mm_q->src[0], * w_k = mm_k->src[0];
    const ggml_tensor * w_v = mm_v ? mm_v->src[0] : nullptr;
    const ggml_tensor * src1 = mm_q->src[1];
    if (src1 != mm_k->src[1])                                     return false;
    if (mm_v && src1 != mm_v->src[1])                             return false;
    if (w_q->type != GGML_TYPE_PQ4_1 || w_k->type != GGML_TYPE_PQ4_1) return false;
    if (w_v && w_v->type != GGML_TYPE_PQ4_1)                      return false;
    if (src1->type != GGML_TYPE_F32 || src1->ne[1] != 1)          return false;

    const int64_t ncols = w_q->ne[0];
    if (w_k->ne[0] != ncols || ncols % 128 != 0)                  return false;
    if (w_v && w_v->ne[0] != ncols)                               return false;

    const int64_t nrows_q = w_q->ne[1], nrows_k = w_k->ne[1];
    const int64_t nrows_v = w_v ? w_v->ne[1] : 0;
    const int n_mm = mm_v ? 3 : 2;
    cudaStream_t stream = ctx.stream();

    const int id = ggml_cuda_get_device();
    const int64_t ne0_padded  = GGML_PAD(ncols, MATRIX_ROW_PADDING);
    const int64_t src1_stride = src1->nb[1] / sizeof(float);
    const float * src1_d      = (const float *)src1->data;

    // Pool-allocated Q8_1 buffer for the shared activation, matching the
    // allocation pattern used by ggml_cuda_mul_mat_pq4_1.  A persistent
    // cudaMalloc'd buffer turned out to interact badly with the scheduler.
    const size_t q8_size = ne0_padded * sizeof(block_q8_1) / QK8_1;
    ggml_cuda_pool_alloc<char> q8_buf(ctx.pool(id), q8_size);
    quantize_row_q8_1_cuda(src1_d, nullptr, q8_buf.get(), GGML_TYPE_PQ4_1,
                           ncols, src1_stride, 0, 0, ne0_padded, 1, 1, 1, stream);

    const int max_nrows = (int)std::max({nrows_q, nrows_k, nrows_v});
    const dim3 grid((max_nrows + PQ4_1_WARP_ROWS - 1) / PQ4_1_WARP_ROWS, n_mm);
    const dim3 block_dim(32, PQ4_1_WARP_ROWS);
    mul_mat_vec_pq4_1_dp4a_qkv<<<grid, block_dim, 0, stream>>>(
        w_q->data,
        w_k->data,
        mm_v ? mm_v->src[0]->data : w_k->data,  // dummy
        q8_buf.get(),
        (float *)mm_q->data,
        (float *)mm_k->data,
        mm_v ? (float *)mm_v->data : (float *)mm_k->data,  // dummy
        (int)ncols, (int)nrows_q, (int)nrows_k, mm_v ? (int)nrows_v : 0);
    return true;
}

// ============================================================================
// Fused FFN+GEGLU dispatcher.  Caller (the graph walker) must call this at
// a position where `glu->data` is valid — e.g. the GLU node's own graph
// position, after a pre-pass has marked the two upstream matmuls as
// consumed.  The kernel writes only to `glu->data`; the matmul output
// buffers are never touched, so no allocator pinning is required.
// ============================================================================
bool ggml_cuda_mul_mat_pq4_1_ffn_geglu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm_gate,
        const ggml_tensor * mm_up,
        const ggml_tensor * glu) {
    if (!mm_gate || !mm_up || !glu)                                 return false;
    if (mm_gate->op != GGML_OP_MUL_MAT || mm_up->op != GGML_OP_MUL_MAT) return false;
    if (glu->op != GGML_OP_GLU)                                     return false;
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_GEGLU)                  return false;
    if (ggml_get_op_params_i32(glu, 1))                             return false;  // swapped not supported

    const ggml_tensor * w_gate = mm_gate->src[0];
    const ggml_tensor * w_up   = mm_up->src[0];
    const ggml_tensor * src1   = mm_gate->src[1];
    if (!w_gate || !w_up || !src1)                                  return false;
    if (src1 != mm_up->src[1])                                      return false;
    if (w_gate->type != GGML_TYPE_PQ4_1)                            return false;
    if (w_up->type   != GGML_TYPE_PQ4_1)                            return false;
    if (src1->type != GGML_TYPE_F32 || src1->ne[1] != 1)            return false;
    if (glu->type != GGML_TYPE_F32)                                 return false;

    const int64_t ncols = w_gate->ne[0];
    if (w_up->ne[0] != ncols || ncols % 128 != 0)                   return false;

    const int64_t nrows_gate = w_gate->ne[1];
    const int64_t nrows_up   = w_up->ne[1];
    if (nrows_gate != nrows_up)                                     return false;

    // glu output shape must match (gate_out dim 0 = up_out dim 0 = nrows)
    if (glu->ne[0] != nrows_gate || glu->ne[1] != 1)                return false;

    cudaStream_t stream = ctx.stream();
    const int id = ggml_cuda_get_device();
    const int64_t ne0_padded  = GGML_PAD(ncols, MATRIX_ROW_PADDING);
    const int64_t src1_stride = src1->nb[1] / sizeof(float);
    const float * src1_d      = (const float *)src1->data;

    // Quantize src1 → Q8_1 (with the PQ4_1 FWHT rotation applied once).
    const size_t q8_size = ne0_padded * sizeof(block_q8_1) / QK8_1;
    ggml_cuda_pool_alloc<char> q8_buf(ctx.pool(id), q8_size);
    quantize_row_q8_1_cuda(src1_d, nullptr, q8_buf.get(), GGML_TYPE_PQ4_1,
                           ncols, src1_stride, 0, 0, ne0_padded, 1, 1, 1, stream);

    const dim3 grid((nrows_gate + PQ4_1_WARP_ROWS - 1) / PQ4_1_WARP_ROWS);
    const dim3 block_dim(32, PQ4_1_WARP_ROWS);
    mul_mat_vec_pq4_1_dp4a_ffn_geglu<<<grid, block_dim, 0, stream>>>(
        w_gate->data,
        w_up->data,
        q8_buf.get(),
        (float *)glu->data,
        (int)ncols, (int)nrows_gate);
    return true;
}
