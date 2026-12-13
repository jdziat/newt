#pragma once

// XOR-based shared memory address swizzling (Swizzle<3,4,3> = 128B pattern).
//
// Eliminates bank conflicts for transposed ldmatrix access patterns.
// XORs byte-address bits [6:4] with bits [9:7], which in half2 (4-byte) index
// space translates to XORing bits [4:2] with bits [7:5].
//
// The swizzle preserves 16-byte alignment (bits [1:0] untouched in half2 space,
// equivalent to bits [3:2] in byte space), so ldmatrix reads within a 16-byte
// line remain contiguous.  This also means cp.async 16-byte copies can be
// swizzled by applying the XOR to the 4-aligned half2 base index.

#include "mma.cuh"

using namespace ggml_cuda_mma;

// Swizzle a flat half2 index within a shared memory tile.
static __device__ __forceinline__ int swizzle_h2(int h2_idx) {
    return h2_idx ^ ((h2_idx >> 3) & 0x1C);
}

// Swizzle a 2D (row, col) half2 index with the given stride.
static __device__ __forceinline__ int swizzle_h2_2d(int row, int col, int stride) {
    return swizzle_h2(row * stride + col);
}

// Load tile<16,8,half2> from swizzled shared memory using ldmatrix.trans.
// Applies the XOR swizzle to each thread's source address before issuing ldmatrix.
template <typename T>
static __device__ __forceinline__ void load_ldmatrix_trans_swizzled(
        tile<16, 8, T> & t, const T * __restrict__ tile_base, int row, int col, int stride) {
#ifdef TURING_MMA_AVAILABLE
    // Standard ldmatrix_trans address: each of 32 threads picks a row in the 16x(8 half) tile.
    // Thread lane -> shared memory row within the 16-row tile.
    const int lane_row = threadIdx.x % 16;
    const int lane_col = (threadIdx.x / 16) * (8 / 2);  // 0 or 4 (in int32 = half2 units)
    // Compute the flat half2 index, then swizzle.
    const int flat_h2 = (row + lane_row) * stride + col + lane_col;
    const int swiz_h2 = swizzle_h2(flat_h2);
    const int * xs = (const int *)(tile_base + swiz_h2);

    int * xi = (int *)t.x;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(xi[0]), "=r"(xi[2]), "=r"(xi[1]), "=r"(xi[3])
        : "l"(xs));
#else
    GGML_UNUSED_VARS(t, tile_base, row, col, stride);
    NO_DEVICE_CODE;
#endif
}

// Load tile<16,8,half2> from swizzled shared memory using non-transposed ldmatrix.
template <typename T>
static __device__ __forceinline__ void load_ldmatrix_swizzled(
        tile<16, 8, T> & t, const T * __restrict__ tile_base, int row, int col, int stride) {
#ifdef TURING_MMA_AVAILABLE
    const int lane_row = threadIdx.x % 16;
    const int lane_col = (threadIdx.x / 16) * (8 / 2);
    const int flat_h2 = (row + lane_row) * stride + col + lane_col;
    const int swiz_h2 = swizzle_h2(flat_h2);
    const int * xs = (const int *)(tile_base + swiz_h2);

    int * xi = (int *)t.x;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(xi[0]), "=r"(xi[1]), "=r"(xi[2]), "=r"(xi[3])
        : "l"(xs));
#else
    GGML_UNUSED_VARS(t, tile_base, row, col, stride);
    NO_DEVICE_CODE;
#endif
}

// Load FP8 A-tile (16x32 E4M3, row-major) from swizzled half2 shared memory.
static __device__ __forceinline__ void load_fp8_A_from_h2_swizzled(
        tile<16, 8, int> & t, const half2 * __restrict__ tile_base, int row, int col, int stride) {
#ifdef FP8_MMA_AVAILABLE
    const int lane = threadIdx.x % WARP_SIZE;
    const int r0 = lane / 4;
    const int r1 = r0 + 8;
    const int kcol = (lane % 4) * 4;

    const int base0 = swizzle_h2((row + r0) * stride + col + kcol);
    const int base1 = swizzle_h2((row + r1) * stride + col + kcol);
    t.x[0] = half4_to_fp8x4_e4m3(tile_base[base0 + 0], tile_base[base0 + 1]);
    t.x[1] = half4_to_fp8x4_e4m3(tile_base[base0 + 2], tile_base[base0 + 3]);
    t.x[2] = half4_to_fp8x4_e4m3(tile_base[base1 + 0], tile_base[base1 + 1]);
    t.x[3] = half4_to_fp8x4_e4m3(tile_base[base1 + 2], tile_base[base1 + 3]);
#else
    GGML_UNUSED_VARS(t, tile_base, row, col, stride);
    NO_DEVICE_CODE;
#endif
}

// Load FP8 B-tile (32x8 E4M3, col-major) from swizzled half2 shared memory.
static __device__ __forceinline__ void load_fp8_B_from_h2_swizzled(
        tile<8, 8, int> & t, const half2 * __restrict__ tile_base, int row, int col, int stride) {
#ifdef FP8_MMA_AVAILABLE
    const int lane = threadIdx.x % WARP_SIZE;
    const int c = lane / 4;
    const int krow = (lane % 4) * 4;

    const int base = swizzle_h2((row + c) * stride + col + krow);
    t.x[0] = half4_to_fp8x4_e4m3(tile_base[base + 0], tile_base[base + 1]);
    t.x[1] = half4_to_fp8x4_e4m3(tile_base[base + 2], tile_base[base + 3]);
#else
    GGML_UNUSED_VARS(t, tile_base, row, col, stride);
    NO_DEVICE_CODE;
#endif
}
