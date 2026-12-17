#pragma once

// NVFP4 (IEEE / NVIDIA Blackwell E2M1 + FP8 E4M3FN Block-16) ScaleSearch Codec
//
// Exact block-16 layout (9 bytes / 16 elements = 4.5 bits/weight):
//   - 1 byte  FP8 E4M3FN unsigned block scale (`scale_e4m3`, max finite = 448.0)
//   - 8 bytes packed E2M1 nibbles (`qs[0..7]`, low nibble = even index, high nibble = odd index)
//   - 1 FP32  global tensor scale (`scale_global`) per tensor
//
// ScaleSearch (arXiv:2605.12464): searches candidate scale multipliers `alpha in [alpha_min, alpha_max]`
// (default [0.75, 1.05]) per 16-element block to minimize exact L2 quantization error
// `||w - dequant(quant(w, s))||_2^2`, reducing MSE by ~15-30% vs naive absmax with zero
// inference overhead.

#ifndef LLAMA_NVFP4_STANDALONE
#    include "llama.h"
#else
#    include <stddef.h>
#    include <stdint.h>
#    include <stdbool.h>
#    ifndef LLAMA_API
#        define LLAMA_API
#    endif
#endif

#define LLAMA_NVFP4_BLOCK_SIZE 16
#define LLAMA_NVFP4_E2M1_MAX   6.0f
#define LLAMA_NVFP4_E4M3_MAX   448.0f

#ifdef __cplusplus
extern "C" {
#endif

// Packed NVFP4 block of 16 elements = 9 bytes (4.5 bpw).
typedef struct llama_block_nvfp4 {
    uint8_t scale_e4m3;                            // Unsigned FP8 E4M3FN block scale (0x00..0x7E)
    uint8_t qs[LLAMA_NVFP4_BLOCK_SIZE / 2];   // 8 bytes packed E2M1 nibbles (lo=2i, hi=2i+1)
} llama_block_nvfp4;

// Number of NVFP4 blocks required for `n` elements (ceil(n / 16)).
static inline size_t llama_nvfp4_n_blocks(size_t n) {
    return (n + LLAMA_NVFP4_BLOCK_SIZE - 1) / LLAMA_NVFP4_BLOCK_SIZE;
}

// Encode non-negative FP32 scalar to nearest unsigned FP8 E4M3FN code (0x00..0x7E, tie-to-even).
LLAMA_API uint8_t llama_fp32_to_e4m3_unsigned(float val);

// Decode unsigned FP8 E4M3FN code (0x00..0x7E) to exact FP32 value.
LLAMA_API float llama_e4m3_to_fp32_unsigned(uint8_t code);

// Encode FP32 scalar to IEEE/Blackwell E2M1 4-bit nibble (bit 3 = sign, tie-to-even).
LLAMA_API uint8_t llama_fp32_to_e2m1(float val);

// Decode E2M1 4-bit nibble to exact FP32 value in +/- {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}.
LLAMA_API float llama_e2m1_to_fp32(uint8_t nibble);

// Naive absmax NVFP4 block-16 quantization.
// Writes `llama_nvfp4_n_blocks(n)` blocks into `dst` and returns the FP32 global tensor scale.
LLAMA_API float llama_nvfp4_quantize_naive(
    const float            * src,
    llama_block_nvfp4 * dst,
    size_t                   n);

// MSE-optimal ScaleSearch NVFP4 block-16 quantization (arXiv:2605.12464).
// Searches `n_steps` candidate multipliers `alpha in [alpha_min, alpha_max]` per block of 16.
// Passing non-positive values uses defaults: alpha_min = 0.75f, alpha_max = 1.05f, n_steps = 31.
// Writes `llama_nvfp4_n_blocks(n)` blocks into `dst` and returns the FP32 global tensor scale.
LLAMA_API float llama_nvfp4_quantize_scalesearch(
    const float            * src,
    llama_block_nvfp4 * dst,
    size_t                   n,
    float                    alpha_min,
    float                    alpha_max,
    int                      n_steps);

// Dequantize NVFP4 block-16 stream back to `n` FP32 values.
LLAMA_API void llama_nvfp4_dequantize(
    const llama_block_nvfp4 * src,
    float                          scale_global,
    float                        * dst,
    size_t                         n);

// Reference CPU dot product: sum_{i=0}^{n-1} dequant(x[i]) * y[i].
LLAMA_API float llama_nvfp4_dot_f32(
    const llama_block_nvfp4 * x,
    float                          scale_global,
    const float                  * y,
    size_t                         n);

// Compute exact MSE between `ref[0..n)` and an NVFP4 tensor without extra allocations.
LLAMA_API double llama_nvfp4_eval_mse(
    const float                  * ref,
    const llama_block_nvfp4 * blocks,
    float                          scale_global,
    size_t                         n);

#ifdef __cplusplus
} // extern "C"

#include <vector>

static_assert(sizeof(llama_block_nvfp4) == 9, "llama_block_nvfp4 must be exactly 9 bytes (4.5 bpw)");

// Convenience C++ container for an NVFP4 quantized tensor (header-only inline wrappers over C ABI).
struct llama_nvfp4_tensor {
    std::vector<llama_block_nvfp4> blocks;
    float                               scale_global = 1.0f;
    size_t                              n_elems      = 0;

    size_t payload_bytes() const {
        return blocks.size() * sizeof(llama_block_nvfp4) + sizeof(float);
    }

    double bpw() const {
        return n_elems > 0 ? (8.0 * static_cast<double>(blocks.size() * sizeof(llama_block_nvfp4))) / static_cast<double>(n_elems) : 0.0;
    }
};

// Quantize a float span/vector into a `llama_nvfp4_tensor` using ScaleSearch or naive absmax.
inline llama_nvfp4_tensor llama_nvfp4_quantize_vec(
    const float * src,
    size_t        n,
    bool          use_scalesearch = true,
    float         alpha_min       = 0.75f,
    float         alpha_max       = 1.05f,
    int           n_steps         = 31) {
    llama_nvfp4_tensor out;
    out.n_elems = n;
    out.blocks.resize(llama_nvfp4_n_blocks(n));
    if (n == 0 || src == nullptr) {
        out.scale_global = 1.0f;
        return out;
    }
    if (use_scalesearch) {
        out.scale_global = llama_nvfp4_quantize_scalesearch(
            src, out.blocks.data(), n, alpha_min, alpha_max, n_steps);
    } else {
        out.scale_global = llama_nvfp4_quantize_naive(src, out.blocks.data(), n);
    }
    return out;
}

// Dequantize a `llama_nvfp4_tensor` to a freshly allocated `std::vector<float>`.
inline std::vector<float> llama_nvfp4_dequantize_vec(const llama_nvfp4_tensor & tensor) {
    std::vector<float> out(tensor.n_elems, 0.0f);
    if (tensor.n_elems > 0 && !tensor.blocks.empty()) {
        llama_nvfp4_dequantize(tensor.blocks.data(), tensor.scale_global, out.data(), tensor.n_elems);
    }
    return out;
}

#endif // __cplusplus
