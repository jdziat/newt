#pragma once

// Host utilities for Quartet II / MS-EDEN MXFP4 (B=32, E8M0) and NVFP4 (B=16, E4M3)
// unbiased low-precision quantization and naive E2M1 stochastic-rounding baselines.

#include "../ggml/src/ggml-mxfp4-eden.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

inline std::vector<float> llama_mxfp4_eden_quantize(
        const float * x,
        int64_t n,
        int block_size = 16,
        uint32_t seed = 1337u,
        bool use_hadamard = true) {
    if (!x || n <= 0) {
        throw std::invalid_argument("llama_mxfp4_eden_quantize: invalid input");
    }
    const int B = (block_size <= 16) ? 16 : 32;
    std::vector<float> out((size_t) n, 0.0f);
    const int64_t n_blocks = (n + B - 1) / B;
    for (int64_t b = 0; b < n_blocks; ++b) {
        const int64_t off = b * B;
        const int cnt = (int) std::min<int64_t>(B, n - off);
        ggml_mxfp4_eden_quant_block(x + off, out.data() + off, cnt, B, seed, (uint64_t) b, use_hadamard ? 1 : 0);
    }
    return out;
}

// Baseline: naive per-element E2M1 stochastic rounding with OCP block scale (FP8 E4M3 for B=16, E8M0 for B=32).
inline std::vector<float> llama_mxfp4_naive_sr_quantize(
        const float * x,
        int64_t n,
        int block_size = 16,
        uint32_t seed = 1337u) {
    if (!x || n <= 0) {
        throw std::invalid_argument("llama_mxfp4_naive_sr_quantize: invalid input");
    }
    const int B = (block_size <= 16) ? 16 : 32;
    std::vector<float> out((size_t) n, 0.0f);
    const int64_t n_blocks = (n + B - 1) / B;
    for (int64_t b = 0; b < n_blocks; ++b) {
        const int64_t off = b * B;
        const int cnt = (int) std::min<int64_t>(B, n - off);
        float amax = 0.0f;
        for (int i = 0; i < cnt; ++i) amax = std::max(amax, std::fabs(x[off + i]));
        if (amax <= 1e-30f) continue;
        float s0 = amax / 6.0f;
        if (B > 16) {
            int e = 0;
            const float m = std::frexp(s0, &e);
            s0 = (m > 0.5f) ? std::ldexp(1.0f, e) : std::ldexp(0.5f, e);
        }
        const float inv_s0 = 1.0f / s0;
        for (int i = 0; i < cnt; ++i) {
            const float u01 = ggml_mxfp4_u01(seed, (uint64_t) (off + i), 2u);
            out[(size_t) (off + i)] = s0 * ggml_e2m1_sr(x[off + i] * inv_s0, u01);
        }
    }
    return out;
}
