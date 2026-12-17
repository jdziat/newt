#include "llama-nvfp4-scalesearch.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {

constexpr float kE2M1FullTable[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

// Build exact 127-entry unsigned FP8 E4M3FN decode table (codes 0x00..0x7E, max = 448.0f).
std::array<float, 127> build_e4m3_unsigned_table() {
    std::array<float, 127> tbl{};
    for (int code = 0; code < 127; ++code) {
        const int exp  = (code >> 3) & 0xF;
        const int mant = code & 0x7;
        if (exp == 0) {
            tbl[static_cast<size_t>(code)] = static_cast<float>(mant) * (1.0f / 512.0f);
        } else {
            const float scale = std::ldexp(1.0f, exp - 7);
            tbl[static_cast<size_t>(code)] = (1.0f + static_cast<float>(mant) * 0.125f) * scale;
        }
    }
    return tbl;
}

const std::array<float, 127> & e4m3_unsigned_table() {
    static const std::array<float, 127> kTable = build_e4m3_unsigned_table();
    return kTable;
}

inline uint8_t encode_e2m1_inline(float v) {
    const bool neg = (v < 0.0f);
    const float a  = neg ? -v : v;

    // Exact tie-to-even midpoints for {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
    uint8_t mag = 0;
    if (a > 5.00f) {
        mag = 7;
    } else if (a >= 3.50f) {
        mag = 6;
    } else if (a > 2.50f) {
        mag = 5;
    } else if (a >= 1.75f) {
        mag = 4;
    } else if (a > 1.25f) {
        mag = 3;
    } else if (a >= 0.75f) {
        mag = 2;
    } else if (a > 0.25f) {
        mag = 1;
    } else {
        mag = 0;
    }

    return static_cast<uint8_t>(mag | ((neg && mag != 0) ? 0x08u : 0x00u));
}

inline uint8_t encode_e4m3_unsigned_inline(float val) {
    if (!(val > 0.0f)) {
        return 0u;
    }
    if (val >= LLAMA_NVFP4_E4M3_MAX) {
        return 126u; // 0x7E = 448.0f
    }
    const auto & tbl = e4m3_unsigned_table();
    auto it = std::lower_bound(tbl.begin(), tbl.end(), val);
    const size_t idx_hi = static_cast<size_t>(it - tbl.begin());
    if (idx_hi == 0) {
        return 0u;
    }
    if (idx_hi >= tbl.size()) {
        return 126u;
    }
    const size_t idx_lo = idx_hi - 1;
    const float d_lo    = val - tbl[idx_lo];
    const float d_hi    = tbl[idx_hi] - val;
    if (d_hi < d_lo || (d_hi == d_lo && (idx_hi & 1u) == 0u)) {
        return static_cast<uint8_t>(idx_hi);
    }
    return static_cast<uint8_t>(idx_lo);
}

inline void pack_block16(
    const float              vals[LLAMA_NVFP4_BLOCK_SIZE],
    uint8_t                  scale_code,
    float                    scale_eff,
    llama_block_nvfp4 * out_block) {
    out_block->scale_e4m3 = scale_code;
    if (scale_eff <= 1e-30f) {
        std::memset(out_block->qs, 0, sizeof(out_block->qs));
        return;
    }
    const float inv_s = 1.0f / scale_eff;
    for (int i = 0; i < LLAMA_NVFP4_BLOCK_SIZE / 2; ++i) {
        const uint8_t lo = encode_e2m1_inline(vals[2 * i] * inv_s);
        const uint8_t hi = encode_e2m1_inline(vals[2 * i + 1] * inv_s);
        out_block->qs[i] = static_cast<uint8_t>((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
    }
}

inline float eval_block_sse(
    const float vals[LLAMA_NVFP4_BLOCK_SIZE],
    int         active_len,
    float       scale_eff) {
    if (scale_eff <= 1e-30f) {
        float sse = 0.0f;
        for (int i = 0; i < active_len; ++i) {
            sse += vals[i] * vals[i];
        }
        return sse;
    }
    const float inv_s = 1.0f / scale_eff;
    float sse = 0.0f;
    for (int i = 0; i < active_len; ++i) {
        const uint8_t nib = encode_e2m1_inline(vals[i] * inv_s);
        const float dq    = kE2M1FullTable[nib] * scale_eff;
        const float diff  = vals[i] - dq;
        sse += diff * diff;
    }
    return sse;
}

} // namespace

extern "C" {

uint8_t llama_fp32_to_e4m3_unsigned(float val) {
    return encode_e4m3_unsigned_inline(val);
}

float llama_e4m3_to_fp32_unsigned(uint8_t code) {
    const uint8_t clamped = code < 127u ? code : 126u;
    return e4m3_unsigned_table()[static_cast<size_t>(clamped)];
}

uint8_t llama_fp32_to_e2m1(float val) {
    return encode_e2m1_inline(val);
}

float llama_e2m1_to_fp32(uint8_t nibble) {
    return kE2M1FullTable[nibble & 0x0Fu];
}

float llama_nvfp4_quantize_naive(
    const float            * src,
    llama_block_nvfp4 * dst,
    size_t                   n) {
    if (n == 0 || src == nullptr || dst == nullptr) {
        return 1.0f;
    }

    float tensor_amax = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float a = std::fabs(src[i]);
        if (a > tensor_amax) {
            tensor_amax = a;
        }
    }

    const size_t nb = llama_nvfp4_n_blocks(n);
    if (tensor_amax <= 1e-30f) {
        std::memset(dst, 0, nb * sizeof(llama_block_nvfp4));
        return 1.0f;
    }

    const float scale_global = tensor_amax / (LLAMA_NVFP4_E2M1_MAX * LLAMA_NVFP4_E4M3_MAX);
    const auto & e4m3_tbl    = e4m3_unsigned_table();

    for (size_t b = 0; b < nb; ++b) {
        float buf[LLAMA_NVFP4_BLOCK_SIZE] = {0.0f};
        const size_t base   = b * LLAMA_NVFP4_BLOCK_SIZE;
        const size_t remain = n - base;
        const int active    = static_cast<int>(remain < LLAMA_NVFP4_BLOCK_SIZE ? remain : LLAMA_NVFP4_BLOCK_SIZE);

        float b_amax = 0.0f;
        for (int i = 0; i < active; ++i) {
            buf[i] = src[base + static_cast<size_t>(i)];
            const float a = std::fabs(buf[i]);
            if (a > b_amax) {
                b_amax = a;
            }
        }

        const float raw_scale  = b_amax / (LLAMA_NVFP4_E2M1_MAX * scale_global);
        const uint8_t s_code   = encode_e4m3_unsigned_inline(raw_scale);
        const float scale_eff  = e4m3_tbl[static_cast<size_t>(s_code)] * scale_global;
        pack_block16(buf, s_code, scale_eff, &dst[b]);
    }

    return scale_global;
}

float llama_nvfp4_quantize_scalesearch(
    const float            * src,
    llama_block_nvfp4 * dst,
    size_t                   n,
    float                    alpha_min,
    float                    alpha_max,
    int                      n_steps) {
    if (n == 0 || src == nullptr || dst == nullptr) {
        return 1.0f;
    }

    if (!std::isfinite(alpha_min) || alpha_min <= 0.0f) {
        alpha_min = 0.75f;
    }
    if (!std::isfinite(alpha_max) || alpha_max <= 0.0f) {
        alpha_max = std::max(1.05f, alpha_min);
    }
    if (alpha_max < alpha_min) {
        alpha_max = alpha_min;
    }
    if (n_steps <= 1) {
        n_steps = 31;
    }

    float tensor_amax = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float a = std::fabs(src[i]);
        if (a > tensor_amax) {
            tensor_amax = a;
        }
    }

    const size_t nb = llama_nvfp4_n_blocks(n);
    if (tensor_amax <= 1e-30f) {
        std::memset(dst, 0, nb * sizeof(llama_block_nvfp4));
        return 1.0f;
    }

    const float headroom     = alpha_max > 1.0f ? alpha_max : 1.0f;
    const float scale_global = (tensor_amax * headroom) / (LLAMA_NVFP4_E2M1_MAX * LLAMA_NVFP4_E4M3_MAX);
    const auto & e4m3_tbl    = e4m3_unsigned_table();
    const float step         = (alpha_max - alpha_min) / static_cast<float>(n_steps - 1);

    for (size_t b = 0; b < nb; ++b) {
        float buf[LLAMA_NVFP4_BLOCK_SIZE] = {0.0f};
        const size_t base   = b * LLAMA_NVFP4_BLOCK_SIZE;
        const size_t remain = n - base;
        const int active    = static_cast<int>(remain < LLAMA_NVFP4_BLOCK_SIZE ? remain : LLAMA_NVFP4_BLOCK_SIZE);

        float b_amax = 0.0f;
        for (int i = 0; i < active; ++i) {
            buf[i] = src[base + static_cast<size_t>(i)];
            const float a = std::fabs(buf[i]);
            if (a > b_amax) {
                b_amax = a;
            }
        }

        if (b_amax <= 1e-30f) {
            std::memset(&dst[b], 0, sizeof(llama_block_nvfp4));
            continue;
        }

        const float base_raw = b_amax / (LLAMA_NVFP4_E2M1_MAX * scale_global);

        uint8_t best_code = encode_e4m3_unsigned_inline(base_raw);
        float best_sse    = std::numeric_limits<float>::infinity();
        uint8_t prev_code = 255u;

        for (int s = 0; s < n_steps; ++s) {
            const float alpha    = alpha_min + step * static_cast<float>(s);
            const uint8_t cand   = encode_e4m3_unsigned_inline(base_raw * alpha);
            if (cand == prev_code) {
                continue;
            }
            prev_code = cand;
            const float eff = e4m3_tbl[static_cast<size_t>(cand)] * scale_global;
            const float sse = eval_block_sse(buf, active, eff);
            if (sse < best_sse) {
                best_sse  = sse;
                best_code = cand;
            }
        }

        const float best_eff = e4m3_tbl[static_cast<size_t>(best_code)] * scale_global;
        pack_block16(buf, best_code, best_eff, &dst[b]);
    }

    return scale_global;
}

void llama_nvfp4_dequantize(
    const llama_block_nvfp4 * src,
    float                          scale_global,
    float                        * dst,
    size_t                         n) {
    if (n == 0 || src == nullptr || dst == nullptr) {
        return;
    }
    const size_t nb       = llama_nvfp4_n_blocks(n);
    const auto & e4m3_tbl = e4m3_unsigned_table();

    for (size_t b = 0; b < nb; ++b) {
        const uint8_t sc    = src[b].scale_e4m3 < 127u ? src[b].scale_e4m3 : 126u;
        const float s_eff   = e4m3_tbl[static_cast<size_t>(sc)] * scale_global;
        const size_t base   = b * LLAMA_NVFP4_BLOCK_SIZE;
        const size_t remain = n - base;
        const size_t active = remain < LLAMA_NVFP4_BLOCK_SIZE ? remain : LLAMA_NVFP4_BLOCK_SIZE;

        for (size_t i = 0; i < active; ++i) {
            const uint8_t byte = src[b].qs[i >> 1];
            const uint8_t nib  = (i & 1u) == 0u ? (byte & 0x0Fu) : ((byte >> 4) & 0x0Fu);
            dst[base + i]      = kE2M1FullTable[nib] * s_eff;
        }
    }
}

float llama_nvfp4_dot_f32(
    const llama_block_nvfp4 * x,
    float                          scale_global,
    const float                  * y,
    size_t                         n) {
    if (n == 0 || x == nullptr || y == nullptr) {
        return 0.0f;
    }
    const size_t nb       = llama_nvfp4_n_blocks(n);
    const auto & e4m3_tbl = e4m3_unsigned_table();
    double sum            = 0.0;

    for (size_t b = 0; b < nb; ++b) {
        const uint8_t sc    = x[b].scale_e4m3 < 127u ? x[b].scale_e4m3 : 126u;
        const float s_eff   = e4m3_tbl[static_cast<size_t>(sc)] * scale_global;
        const size_t base   = b * LLAMA_NVFP4_BLOCK_SIZE;
        const size_t remain = n - base;
        const size_t active = remain < LLAMA_NVFP4_BLOCK_SIZE ? remain : LLAMA_NVFP4_BLOCK_SIZE;

        float block_acc = 0.0f;
        for (size_t i = 0; i < active; ++i) {
            const uint8_t byte = x[b].qs[i >> 1];
            const uint8_t nib  = (i & 1u) == 0u ? (byte & 0x0Fu) : ((byte >> 4) & 0x0Fu);
            block_acc += kE2M1FullTable[nib] * y[base + i];
        }
        sum += static_cast<double>(block_acc) * static_cast<double>(s_eff);
    }

    return static_cast<float>(sum);
}

} // extern "C"

extern "C" double llama_nvfp4_eval_mse(
    const float                  * ref,
    const llama_block_nvfp4 * blocks,
    float                          scale_global,
    size_t                         n) {
    if (n == 0 || ref == nullptr || blocks == nullptr) {
        return 0.0;
    }
    const size_t nb       = llama_nvfp4_n_blocks(n);
    const auto & e4m3_tbl = e4m3_unsigned_table();
    double sse            = 0.0;

    for (size_t b = 0; b < nb; ++b) {
        const uint8_t sc    = blocks[b].scale_e4m3 < 127u ? blocks[b].scale_e4m3 : 126u;
        const float s_eff   = e4m3_tbl[static_cast<size_t>(sc)] * scale_global;
        const size_t base   = b * LLAMA_NVFP4_BLOCK_SIZE;
        const size_t remain = n - base;
        const size_t active = remain < LLAMA_NVFP4_BLOCK_SIZE ? remain : LLAMA_NVFP4_BLOCK_SIZE;

        for (size_t i = 0; i < active; ++i) {
            const uint8_t byte = blocks[b].qs[i >> 1];
            const uint8_t nib  = (i & 1u) == 0u ? (byte & 0x0Fu) : ((byte >> 4) & 0x0Fu);
            const double diff  = static_cast<double>(ref[base + i]) - static_cast<double>(kE2M1FullTable[nib] * s_eff);
            sse += diff * diff;
        }
    }
    return sse / static_cast<double>(n);
}
