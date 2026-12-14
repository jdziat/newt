#pragma once

// Unified Native C++ MoE QAT Pipeline (Recommendation #8):
//   1. FP8 E4M3FN Live Stage-1 Latent Checkpoints (`llama_fp8_e4m3_pack_latents` / `unpack`):
//        Bit-exact OCP FP8 E4M3 (1 sign, 4 exp bias 7, 3 mant, max 448.0, 1 byte/elem = 2x smaller
//        than BF16 and 4x smaller than F32) with per-row/tensor optimal absmax scale and
//        100% exact sign preservation for every nonzero finite float (including tiny ~1e-5 residuals).
//   2. FP32-Merged Healing LoRA (`llama_healing_lora` / `llama_healing_lora_merge_fp32`):
//        Low-rank FP32 adapters `A [r, d_in], B [d_out, r]` wrapping dense attention / router /
//        shared-expert projections (`y = W_dense x + scale * B (A x)`) with exact FP32 merge
//        `W_healed = W_dense + scale * B @ A` before Q8_0 export.
//   3. OS-mmapped Host PLE / Frozen Embedding Offload (`llama_mmap_embedding`):
//        Read-only POSIX `mmap` backed lookup table for huge frozen n-gram / PLE tables
//        (0 GPU VRAM, zero-copy gather directly into F32 token activations).
//   4. MoE Expert-Stack QAT Layer (`llama_lb_moe_layer`):
//        Supports `E` routed experts (top-k routing, gate/up/down SwiGLU), optional shared expert
//        (with optional Healing LoRA), and Sub-MoE `K` Clustered Shared Bases (`group_ids[E]`,
//        `K` shared LittleBit bases + per-expert scalar `alpha[E]` + per-expert binary sign
//        residuals initialized via `llama_submoe_decompose`), with differentiable ggml
//        forward/backward graph via `ggml_mul_mat_id`.
//   5. Sequential Error-Compensating Layerwise Stage 1 (`llama_lb_moe_stage1_step`):
//        Supports `X_teacher` / `X_student` dual activation streams, EBSS sequence curation +
//        AGQ Cholesky whitening init, combined routed-output RelMSE + per-expert anchor RelMSE,
//        and advancing `X_student` through actual bit-packed 1-bit + F16-scale weights so Layer L+1
//        compensates for Layer L's quantization error.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include "llama-lbqat.h"
#include "llama-lbqat-init.h"
#include "llama-moe-calib.h"
#include "llama-submoe.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#define LLAMA_HAS_POSIX_MMAP 1
#else
#define LLAMA_HAS_POSIX_MMAP 0
#endif

// =================================================================================================
// 1. FP8 E4M3FN Live Stage-1 Latent Checkpoints (100% Exact Sign Preservation)
// =================================================================================================

static constexpr float LLAMA_FP8_E4M3_MAX = 448.0f;

// Exact OCP FP8 E4M3FN decode (1 sign, 4 exp bias 7, 3 mant; 0x7F/0xFF = NaN, no Inf; max = 448.0).
static inline float llama_fp8_e4m3_to_f32(uint8_t code) {
    const uint8_t sign = (code >> 7) & 1u;
    const uint8_t exp  = (code >> 3) & 0x0Fu;
    const uint8_t mant = code & 0x07u;
    if (exp == 0x0Fu && mant == 0x07u) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    const float mag = (exp == 0u)
        ? std::ldexp((float) mant, -9)
        : std::ldexp(1.0f + (float) mant * 0.125f, (int) exp - 7);
    return sign ? -mag : mag;
}

// Monotonically sorted lookup table of all 127 finite nonnegative OCP FP8 E4M3FN magnitudes (0x00..0x7E).
static inline const float * llama_fp8_e4m3_mag_lut() {
    static float lut[127];
    static bool  inited = false;
    if (!inited) {
        for (int c = 0; c < 127; ++c) {
            lut[c] = llama_fp8_e4m3_to_f32((uint8_t) c);
        }
        inited = true;
    }
    return lut;
}

// Bit-exact round-to-nearest-even F32 -> FP8 E4M3FN.
// When `preserve_nonzero_sign == true`, any nonzero input whose magnitude would underflow to 0x00
// is clamped to the smallest subnormal 0x01 (2^-9) with the input's sign bit, guaranteeing
// `sign(decode(encode(x))) == sign(x)` for every nonzero finite float!
static inline uint8_t llama_f32_to_fp8_e4m3(float x, bool preserve_nonzero_sign = true) {
    if (std::isnan(x)) {
        return 0x7Fu;
    }
    if (x == 0.0f) {
        return 0x00u;
    }
    const uint8_t sign_bit = (x < 0.0f) ? 0x80u : 0x00u;
    const float ax = std::fabs(x);
    if (ax >= LLAMA_FP8_E4M3_MAX) {
        return (uint8_t) (sign_bit | 0x7Eu);
    }

    const float * lut = llama_fp8_e4m3_mag_lut();
    // Binary search in [0, 126] for first lut[hi] >= ax.
    int lo = 0, hi = 126;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (lut[mid] < ax) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    int best = lo;
    if (lo > 0) {
        const float d_hi = lut[lo] - ax;
        const float d_lo = ax - lut[lo - 1];
        if (d_lo < d_hi || (d_lo == d_hi && (((lo - 1) & 1) == 0))) {
            best = lo - 1;
        }
    }
    if (preserve_nonzero_sign && best == 0) {
        best = 1; // smallest positive subnormal 2^-9, preserving exact nonzero sign
    }
    return (uint8_t) (sign_bit | (uint8_t) best);
}

struct llama_fp8_latent_tensor {
    int64_t              rows    = 0;
    int64_t              cols    = 0;
    bool                 per_row = true;
    std::vector<uint8_t> data;   // [rows * cols], 1 byte per element
    std::vector<float>   scales; // [per_row ? rows : 1], strictly positive FP32 scales

    size_t payload_bytes() const { return data.size(); }
    size_t total_bytes()   const { return data.size() + scales.size() * sizeof(float); }
};

// Pack live Stage-1 F32 latent matrix `src [rows, cols]` into FP8 E4M3FN with per-row (or per-tensor)
// absmax scale + optional MSE-optimal scale refinement (guaranteed strictly positive, 0 extra bytes).
// Guarantees 100% exact sign preservation for every nonzero entry in `src`.
inline llama_fp8_latent_tensor llama_fp8_e4m3_pack_latents(
        const float * src,
        int64_t rows,
        int64_t cols,
        bool per_row = true,
        bool optimize_scale = true) {
    if (!src && (rows > 0 && cols > 0)) {
        throw std::invalid_argument("llama_fp8_e4m3_pack_latents: null input");
    }
    if (rows < 0 || cols < 0) {
        throw std::invalid_argument("llama_fp8_e4m3_pack_latents: negative shape");
    }

    llama_fp8_latent_tensor out;
    out.rows    = rows;
    out.cols    = cols;
    out.per_row = per_row;
    const int64_t total = rows * cols;
    out.data.assign((size_t) total, 0u);
    const int64_t n_groups  = per_row ? rows : (total > 0 ? 1 : 0);
    const int64_t group_len = per_row ? cols : total;
    out.scales.assign((size_t) n_groups, 1.0f);

    // Candidate target maxes in [256, 448]: all exact E4M3 values <= 448 so amax never clips while
    // shifting other entries across the 3-bit mantissa grid to minimize row MSE.
    static constexpr float k_targets_opt[7] = { 448.0f, 416.0f, 384.0f, 352.0f, 320.0f, 288.0f, 256.0f };
    const int n_cand = optimize_scale ? 7 : 1;

    std::vector<uint8_t> cand_codes((size_t) group_len);
    std::vector<uint8_t> best_codes((size_t) group_len);

    for (int64_t g = 0; g < n_groups; ++g) {
        const float * row = src + (size_t) (g * group_len);
        float amax = 0.0f;
        for (int64_t j = 0; j < group_len; ++j) {
            const float ax = std::fabs(row[j]);
            if (ax > amax) amax = ax;
        }
        if (amax <= 0.0f || !std::isfinite(amax)) {
            out.scales[(size_t) g] = 1.0f;
            std::fill(out.data.begin() + (size_t) (g * group_len),
                      out.data.begin() + (size_t) ((g + 1) * group_len), 0u);
            continue;
        }

        double best_mse   = std::numeric_limits<double>::infinity();
        float  best_scale = amax / LLAMA_FP8_E4M3_MAX;

        for (int ci = 0; ci < n_cand; ++ci) {
            const float s_cand = amax / k_targets_opt[ci];
            const float inv_s  = (s_cand > 0.0f) ? (1.0f / s_cand) : 1.0f;
            double dot_xq = 0.0;
            double dot_qq = 0.0;
            for (int64_t j = 0; j < group_len; ++j) {
                const uint8_t c = llama_f32_to_fp8_e4m3(row[j] * inv_s, /*preserve_nonzero_sign=*/true);
                cand_codes[(size_t) j] = c;
                const double q = (double) llama_fp8_e4m3_to_f32(c);
                dot_xq += (double) row[j] * q;
                dot_qq += q * q;
            }
            // Because sign(q_j) == sign(row[j]) for every j, dot_xq > 0 strictly whenever amax > 0.
            float s_use = s_cand;
            if (optimize_scale && dot_qq > 1e-30 && dot_xq > 0.0) {
                const double s_ls = dot_xq / dot_qq;
                if (s_ls > 1e-30 && std::isfinite(s_ls)) {
                    s_use = (float) s_ls;
                }
            }
            double mse = 0.0;
            for (int64_t j = 0; j < group_len; ++j) {
                const double q = (double) llama_fp8_e4m3_to_f32(cand_codes[(size_t) j]) * (double) s_use;
                const double d = (double) row[j] - q;
                mse += d * d;
            }
            if (mse < best_mse) {
                best_mse   = mse;
                best_scale = s_use;
                best_codes.swap(cand_codes);
            }
        }

        out.scales[(size_t) g] = best_scale;
        std::memcpy(out.data.data() + (size_t) (g * group_len), best_codes.data(), (size_t) group_len);
    }

    return out;
}

// Unpack FP8 E4M3FN latent checkpoint back to F32 [rows, cols] row-major.
inline std::vector<float> llama_fp8_e4m3_unpack_latents(const llama_fp8_latent_tensor & packed) {
    const int64_t total = packed.rows * packed.cols;
    std::vector<float> out((size_t) total, 0.0f);
    if (total == 0) {
        return out;
    }
    if (packed.per_row) {
        for (int64_t r = 0; r < packed.rows; ++r) {
            const float sc = packed.scales[(size_t) r];
            const uint8_t * src = packed.data.data() + (size_t) (r * packed.cols);
            float * dst = out.data() + (size_t) (r * packed.cols);
            for (int64_t c = 0; c < packed.cols; ++c) {
                dst[c] = llama_fp8_e4m3_to_f32(src[c]) * sc;
            }
        }
    } else {
        const float sc = packed.scales[0];
        for (int64_t i = 0; i < total; ++i) {
            out[(size_t) i] = llama_fp8_e4m3_to_f32(packed.data[(size_t) i]) * sc;
        }
    }
    return out;
}

// =================================================================================================
// 2. FP32-Merged Healing LoRA (Attention / Router / Shared-Expert Dense Projections)
// =================================================================================================

struct llama_healing_lora {
    int64_t            d_out = 0;
    int64_t            d_in  = 0;
    int64_t            rank  = 0;
    float              alpha = 0.0f;
    float              scale = 0.0f; // alpha / rank
    std::vector<float> A;            // [rank, d_in]  row-major (ggml ne = [d_in, rank])
    std::vector<float> B;            // [d_out, rank] row-major (ggml ne = [rank, d_out])
};

// Initialize Healing LoRA with Kaiming-uniform A and exact-zero B (identity at step 0).
inline llama_healing_lora llama_healing_lora_init(
        int64_t d_out,
        int64_t d_in,
        int64_t rank,
        float alpha,
        uint64_t seed = 1337) {
    if (d_out <= 0 || d_in <= 0 || rank <= 0) {
        throw std::invalid_argument("llama_healing_lora_init: invalid dimensions");
    }
    llama_healing_lora lora;
    lora.d_out = d_out;
    lora.d_in  = d_in;
    lora.rank  = rank;
    lora.alpha = alpha;
    lora.scale = alpha / (float) rank;
    lora.A.resize((size_t) (rank * d_in));
    lora.B.assign((size_t) (d_out * rank), 0.0f);

    std::mt19937_64 rng(seed);
    const float bound = 1.0f / std::sqrt((float) d_in);
    std::uniform_real_distribution<float> ud(-bound, bound);
    for (float & v : lora.A) {
        v = ud(rng);
    }
    return lora;
}

struct llama_healing_lora_ggml {
    ggml_tensor * A     = nullptr; // F32 [d_in, rank]
    ggml_tensor * B     = nullptr; // F32 [rank, d_out]
    float         scale = 1.0f;
};

// Differentiable ggml forward: y = W_dense x + scale * B (A x).
//   w_dense: [d_in, d_out], x: F32 [d_in, T], returns F32 [d_out, T].
static inline ggml_tensor * llama_healing_lora_forward(
        ggml_context * ctx,
        ggml_tensor * w_dense,
        const llama_healing_lora_ggml & lora,
        ggml_tensor * x) {
    ggml_tensor * y_base = ggml_mul_mat(ctx, w_dense, x);
    ggml_mul_mat_set_prec(y_base, GGML_PREC_F32);
    if (!lora.A || !lora.B || lora.scale == 0.0f) {
        return y_base;
    }
    ggml_tensor * ax  = ggml_mul_mat(ctx, lora.A, x);
    ggml_tensor * bax = ggml_mul_mat(ctx, lora.B, ax);
    ggml_mul_mat_set_prec(ax,  GGML_PREC_F32);
    ggml_mul_mat_set_prec(bax, GGML_PREC_F32);
    ggml_tensor * delta = (lora.scale == 1.0f) ? bax : ggml_scale(ctx, bax, lora.scale);
    return ggml_add(ctx, y_base, delta);
}

// Host reference forward: y[t] = W_dense x[t] + scale * B (A x[t]), X [n_tok, d_in] -> Y [n_tok, d_out].
inline std::vector<float> llama_healing_lora_forward_host(
        const float * w_dense,
        const llama_healing_lora & lora,
        const float * X,
        int64_t n_tok) {
    const int64_t d_out = lora.d_out;
    const int64_t d_in  = lora.d_in;
    const int64_t r     = lora.rank;
    std::vector<float> Y((size_t) (n_tok * d_out), 0.0f);
    std::vector<double> ax((size_t) r, 0.0);
    for (int64_t t = 0; t < n_tok; ++t) {
        const float * xt = X + (size_t) (t * d_in);
        for (int64_t k = 0; k < r; ++k) {
            double s = 0.0;
            const float * ak = lora.A.data() + (size_t) (k * d_in);
            for (int64_t i = 0; i < d_in; ++i) s += (double) ak[i] * (double) xt[i];
            ax[(size_t) k] = s;
        }
        float * yt = Y.data() + (size_t) (t * d_out);
        for (int64_t o = 0; o < d_out; ++o) {
            double base = 0.0;
            const float * wo = w_dense + (size_t) (o * d_in);
            for (int64_t i = 0; i < d_in; ++i) base += (double) wo[i] * (double) xt[i];
            double delta = 0.0;
            const float * bo = lora.B.data() + (size_t) (o * r);
            for (int64_t k = 0; k < r; ++k) delta += (double) bo[k] * ax[(size_t) k];
            yt[o] = (float) (base + (double) lora.scale * delta);
        }
    }
    return Y;
}

// Exact FP32 merge: W_healed = W_dense + scale * (B @ A) before Q8_0 export.
//   w_dense: [d_out, d_in] row-major, returns W_healed [d_out, d_in] F32 row-major.
inline std::vector<float> llama_healing_lora_merge_fp32(
        const float * w_dense,
        const llama_healing_lora & lora) {
    if (!w_dense) {
        throw std::invalid_argument("llama_healing_lora_merge_fp32: null base weight");
    }
    const int64_t d_out = lora.d_out;
    const int64_t d_in  = lora.d_in;
    const int64_t r     = lora.rank;
    std::vector<float> merged((size_t) (d_out * d_in));
    for (int64_t o = 0; o < d_out; ++o) {
        const float * bo = lora.B.data() + (size_t) (o * r);
        const float * wo = w_dense + (size_t) (o * d_in);
        float       * mo = merged.data() + (size_t) (o * d_in);
        for (int64_t i = 0; i < d_in; ++i) {
            double delta = 0.0;
            for (int64_t k = 0; k < r; ++k) {
                delta += (double) bo[k] * (double) lora.A[(size_t) (k * d_in + i)];
            }
            mo[i] = (float) ((double) wo[i] + (double) lora.scale * delta);
        }
    }
    return merged;
}

// =================================================================================================
// 3. OS-mmapped Host PLE / Frozen Embedding Offload (0 GPU VRAM, Zero-Copy Gather)
// =================================================================================================

class llama_mmap_embedding {
public:
    llama_mmap_embedding() = default;
    ~llama_mmap_embedding() { close_mapping(); }

    llama_mmap_embedding(const llama_mmap_embedding &) = delete;
    llama_mmap_embedding & operator=(const llama_mmap_embedding &) = delete;

    llama_mmap_embedding(llama_mmap_embedding && other) noexcept {
        move_from(std::move(other));
    }
    llama_mmap_embedding & operator=(llama_mmap_embedding && other) noexcept {
        if (this != &other) {
            close_mapping();
            move_from(std::move(other));
        }
        return *this;
    }

    static size_t elem_size_bytes(ggml_type dtype) {
        switch (dtype) {
            case GGML_TYPE_F32:  return sizeof(float);
            case GGML_TYPE_F16:  return sizeof(ggml_fp16_t);
            case GGML_TYPE_BF16: return sizeof(ggml_bf16_t);
            default:
                throw std::invalid_argument("llama_mmap_embedding: supported dtypes are F32, F16, BF16");
        }
    }

    // Write a frozen PLE/embedding table `[n_vocab, dim]` to a flat file (optionally preceded by header_pad_bytes).
    static void write_table_file(
            const std::string & path,
            const float * table,
            int64_t n_vocab,
            int64_t dim,
            ggml_type dtype = GGML_TYPE_F32,
            size_t header_pad_bytes = 0) {
        if (!table || n_vocab <= 0 || dim <= 0) {
            throw std::invalid_argument("llama_mmap_embedding::write_table_file: invalid arguments");
        }
        FILE * f = std::fopen(path.c_str(), "wb");
        if (!f) {
            throw std::runtime_error("llama_mmap_embedding: failed to open for write: " + path);
        }
        if (header_pad_bytes > 0) {
            std::vector<uint8_t> pad(header_pad_bytes, 0u);
            if (std::fwrite(pad.data(), 1, pad.size(), f) != pad.size()) {
                std::fclose(f);
                throw std::runtime_error("llama_mmap_embedding: short header write: " + path);
            }
        }
        const int64_t total = n_vocab * dim;
        if (dtype == GGML_TYPE_F32) {
            if (std::fwrite(table, sizeof(float), (size_t) total, f) != (size_t) total) {
                std::fclose(f);
                throw std::runtime_error("llama_mmap_embedding: short F32 write: " + path);
            }
        } else if (dtype == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> buf((size_t) dim);
            for (int64_t r = 0; r < n_vocab; ++r) {
                ggml_fp32_to_fp16_row(table + (size_t) (r * dim), buf.data(), dim);
                if (std::fwrite(buf.data(), sizeof(ggml_fp16_t), (size_t) dim, f) != (size_t) dim) {
                    std::fclose(f);
                    throw std::runtime_error("llama_mmap_embedding: short F16 write: " + path);
                }
            }
        } else if (dtype == GGML_TYPE_BF16) {
            std::vector<ggml_bf16_t> buf((size_t) dim);
            for (int64_t r = 0; r < n_vocab; ++r) {
                ggml_fp32_to_bf16_row(table + (size_t) (r * dim), buf.data(), dim);
                if (std::fwrite(buf.data(), sizeof(ggml_bf16_t), (size_t) dim, f) != (size_t) dim) {
                    std::fclose(f);
                    throw std::runtime_error("llama_mmap_embedding: short BF16 write: " + path);
                }
            }
        } else {
            std::fclose(f);
            throw std::invalid_argument("llama_mmap_embedding: unsupported dtype");
        }
        std::fclose(f);
    }

    // Open a read-only POSIX mmap over `[file_offset, file_offset + n_vocab * dim * sizeof(dtype))`.
    static llama_mmap_embedding open(
            const std::string & path,
            int64_t n_vocab,
            int64_t dim,
            ggml_type dtype = GGML_TYPE_F32,
            size_t file_offset = 0) {
        if (n_vocab <= 0 || dim <= 0) {
            throw std::invalid_argument("llama_mmap_embedding::open: invalid shape");
        }
        const size_t esz        = elem_size_bytes(dtype);
        const size_t row_bytes  = (size_t) dim * esz;
        const size_t table_size = (size_t) n_vocab * row_bytes;

        llama_mmap_embedding emb;
        emb.n_vocab_   = n_vocab;
        emb.dim_       = dim;
        emb.dtype_     = dtype;
        emb.row_bytes_ = row_bytes;

#if LLAMA_HAS_POSIX_MMAP
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            throw std::runtime_error("llama_mmap_embedding: cannot open " + path);
        }
        struct stat st {};
        if (::fstat(fd, &st) != 0) {
            ::close(fd);
            throw std::runtime_error("llama_mmap_embedding: fstat failed on " + path);
        }
        if ((size_t) st.st_size < file_offset + table_size) {
            ::close(fd);
            throw std::runtime_error("llama_mmap_embedding: file too small for requested table");
        }
        const long page_sz_l = ::sysconf(_SC_PAGESIZE);
        const size_t page_sz = (page_sz_l > 0) ? (size_t) page_sz_l : 4096u;
        const size_t aligned_off = (file_offset / page_sz) * page_sz;
        const size_t page_delta  = file_offset - aligned_off;
        const size_t map_len     = page_delta + table_size;

        void * base = ::mmap(nullptr, map_len, PROT_READ, MAP_SHARED, fd, (off_t) aligned_off);
        if (base == MAP_FAILED) {
            ::close(fd);
            throw std::runtime_error("llama_mmap_embedding: mmap failed on " + path);
        }
#ifdef MADV_RANDOM
        ::madvise(base, map_len, MADV_RANDOM);
#endif
        emb.fd_          = fd;
        emb.mapped_base_ = base;
        emb.mapped_size_ = map_len;
        emb.data_        = static_cast<const uint8_t *>(base) + page_delta;
        return emb;
#else
        FILE * f = std::fopen(path.c_str(), "rb");
        if (!f) {
            throw std::runtime_error("llama_mmap_embedding: cannot open " + path);
        }
        if (std::fseek(f, (long) file_offset, SEEK_SET) != 0) {
            std::fclose(f);
            throw std::runtime_error("llama_mmap_embedding: fseek failed on " + path);
        }
        emb.fallback_buf_.resize(table_size);
        if (std::fread(emb.fallback_buf_.data(), 1, table_size, f) != table_size) {
            std::fclose(f);
            throw std::runtime_error("llama_mmap_embedding: short read on " + path);
        }
        std::fclose(f);
        emb.data_ = emb.fallback_buf_.data();
        return emb;
#endif
    }

    bool      is_open()        const { return data_ != nullptr; }
    int64_t   n_vocab()        const { return n_vocab_; }
    int64_t   dim()            const { return dim_; }
    ggml_type dtype()          const { return dtype_; }
    size_t    row_bytes()      const { return row_bytes_; }
    size_t    table_bytes()    const { return (size_t) n_vocab_ * row_bytes_; }
    size_t    gpu_vram_bytes() const { return 0u; } // 100% host OS page-cache resident!

    // Zero-copy pointer directly into the OS-mmapped page cache for row `id`.
    const void * row_ptr(int64_t id) const {
        if (!data_ || id < 0 || id >= n_vocab_) {
            throw std::out_of_range("llama_mmap_embedding::row_ptr: token id out of range");
        }
        return data_ + (size_t) id * row_bytes_;
    }

    // Zero-copy gather of `n_tokens` rows from mmapped storage directly into F32 `out [n_tokens, dim]`.
    // When `allow_neg1_pad == true`, token ID `-1` produces an all-zero row.
    void gather_f32(const int32_t * token_ids, int64_t n_tokens, float * out, bool allow_neg1_pad = false) const {
        if (!data_) {
            throw std::runtime_error("llama_mmap_embedding::gather_f32: mapping not open");
        }
        if (n_tokens <= 0) return;
        if (!token_ids || !out) {
            throw std::invalid_argument("llama_mmap_embedding::gather_f32: null pointer");
        }
        for (int64_t t = 0; t < n_tokens; ++t) {
            const int32_t id = token_ids[t];
            float * dst = out + (size_t) (t * dim_);
            if (allow_neg1_pad && id == -1) {
                std::memset(dst, 0, (size_t) dim_ * sizeof(float));
                continue;
            }
            if (id < 0 || id >= n_vocab_) {
                throw std::out_of_range("llama_mmap_embedding::gather_f32: token id out of range");
            }
            const uint8_t * src = data_ + (size_t) id * row_bytes_;
            if (dtype_ == GGML_TYPE_F32) {
                std::memcpy(dst, src, row_bytes_);
            } else if (dtype_ == GGML_TYPE_F16) {
                ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(src), dst, dim_);
            } else if (dtype_ == GGML_TYPE_BF16) {
                ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(src), dst, dim_);
            }
        }
    }

    // Gather directly into a ggml activation tensor `dst [dim, n_tokens]` F32 (transfers only the batch!).
    void gather_to_ggml_tensor(const int32_t * token_ids, int64_t n_tokens, ggml_tensor * dst, bool allow_neg1_pad = false) const {
        if (!dst || dst->type != GGML_TYPE_F32 || dst->ne[0] != dim_ || dst->ne[1] != n_tokens) {
            throw std::invalid_argument("llama_mmap_embedding::gather_to_ggml_tensor: shape/type mismatch");
        }
        std::vector<float> tmp((size_t) (n_tokens * dim_));
        gather_f32(token_ids, n_tokens, tmp.data(), allow_neg1_pad);
        ggml_backend_tensor_set(dst, tmp.data(), 0, tmp.size() * sizeof(float));
    }

private:
    void close_mapping() {
#if LLAMA_HAS_POSIX_MMAP
        if (mapped_base_ && mapped_base_ != MAP_FAILED) {
            ::munmap(mapped_base_, mapped_size_);
        }
        if (fd_ >= 0) {
            ::close(fd_);
        }
        mapped_base_ = nullptr;
        mapped_size_ = 0;
        fd_          = -1;
#else
        fallback_buf_.clear();
#endif
        data_      = nullptr;
        n_vocab_   = 0;
        dim_       = 0;
        row_bytes_ = 0;
    }

    void move_from(llama_mmap_embedding && o) noexcept {
        mapped_base_  = o.mapped_base_;
        mapped_size_  = o.mapped_size_;
        data_         = o.data_;
        n_vocab_      = o.n_vocab_;
        dim_          = o.dim_;
        dtype_        = o.dtype_;
        row_bytes_    = o.row_bytes_;
        fd_           = o.fd_;
        fallback_buf_ = std::move(o.fallback_buf_);

        o.mapped_base_ = nullptr;
        o.mapped_size_ = 0;
        o.data_        = nullptr;
        o.n_vocab_     = 0;
        o.dim_         = 0;
        o.row_bytes_   = 0;
        o.fd_          = -1;
    }

    void *               mapped_base_ = nullptr;
    size_t               mapped_size_ = 0;
    const uint8_t *      data_        = nullptr;
    int64_t              n_vocab_     = 0;
    int64_t              dim_         = 0;
    ggml_type            dtype_       = GGML_TYPE_F32;
    size_t               row_bytes_   = 0;
    int                  fd_          = -1;
    std::vector<uint8_t> fallback_buf_;
};

// =================================================================================================
// 4. Bit-Packed 1-Bit + F16-Scale Host Evaluation & MoE Expert-Stack Structures
// =================================================================================================

struct llama_lb_packed_path {
    int64_t                  d_out = 0;
    int64_t                  d_in  = 0;
    int64_t                  r     = 0;
    int64_t                  rb    = 0; // (r + 7) / 8 packed sign bytes per row
    std::vector<uint8_t>     u_bits;    // [d_out * rb], bit (k & 7) of byte (k >> 3) is 1 iff u >= 0
    std::vector<uint8_t>     v_bits;    // [d_in  * rb]
    std::vector<ggml_fp16_t> h_f16;     // [d_out]
    std::vector<ggml_fp16_t> g_f16;     // [d_in]
    std::vector<ggml_fp16_t> l_f16;     // [r]

    static llama_lb_packed_path pack(const llama_lb_path_host & p) {
        llama_lb_packed_path out;
        out.d_out = p.d_out;
        out.d_in  = p.d_in;
        out.r     = p.r;
        out.rb    = (p.r + 7) / 8;
        out.u_bits.assign((size_t) (p.d_out * out.rb), 0u);
        out.v_bits.assign((size_t) (p.d_in  * out.rb), 0u);
        for (int64_t i = 0; i < p.d_out; ++i) {
            uint8_t * dst = out.u_bits.data() + (size_t) (i * out.rb);
            for (int64_t k = 0; k < p.r; ++k) {
                if (p.u[(size_t) (i * p.r + k)] >= 0.0f) {
                    dst[k >> 3] |= (uint8_t) (1u << (k & 7));
                }
            }
        }
        for (int64_t j = 0; j < p.d_in; ++j) {
            uint8_t * dst = out.v_bits.data() + (size_t) (j * out.rb);
            for (int64_t k = 0; k < p.r; ++k) {
                if (p.v[(size_t) (j * p.r + k)] >= 0.0f) {
                    dst[k >> 3] |= (uint8_t) (1u << (k & 7));
                }
            }
        }
        out.h_f16.resize((size_t) p.d_out);
        out.g_f16.resize((size_t) p.d_in);
        out.l_f16.resize((size_t) p.r);
        ggml_fp32_to_fp16_row(p.h.data(), out.h_f16.data(), p.d_out);
        ggml_fp32_to_fp16_row(p.g.data(), out.g_f16.data(), p.d_in);
        ggml_fp32_to_fp16_row(p.l.data(), out.l_f16.data(), p.r);
        return out;
    }

    // Exact packed 1-bit + F16-scale matrix-vector product: y = (((x * g) sign(V)) * l) sign(U)^T * h.
    void matvec_add(const float * x, float scale_mul, float * y_accum) const {
        std::vector<double> mid((size_t) r, 0.0);
        for (int64_t j = 0; j < d_in; ++j) {
            const double xgj = (double) x[j] * (double) ggml_fp16_to_fp32(g_f16[(size_t) j]);
            const uint8_t * vb = v_bits.data() + (size_t) (j * rb);
            for (int64_t k = 0; k < r; ++k) {
                const double sv = ((vb[k >> 3] >> (k & 7)) & 1u) ? 1.0 : -1.0;
                mid[(size_t) k] += xgj * sv;
            }
        }
        for (int64_t k = 0; k < r; ++k) {
            mid[(size_t) k] *= (double) ggml_fp16_to_fp32(l_f16[(size_t) k]);
        }
        for (int64_t i = 0; i < d_out; ++i) {
            const uint8_t * ub = u_bits.data() + (size_t) (i * rb);
            double acc = 0.0;
            for (int64_t k = 0; k < r; ++k) {
                const double su = ((ub[k >> 3] >> (k & 7)) & 1u) ? 1.0 : -1.0;
                acc += mid[(size_t) k] * su;
            }
            const double hi = (double) ggml_fp16_to_fp32(h_f16[(size_t) i]);
            y_accum[i] += (float) ((double) scale_mul * acc * hi);
        }
    }
};

struct llama_lb_moe_proj_packed {
    int64_t                                      n_expert = 0;
    int64_t                                      d_out    = 0;
    int64_t                                      d_in     = 0;
    int64_t                                      n_groups = 0;
    std::vector<int32_t>                         group_ids;    // [n_expert] when n_groups > 0
    std::vector<llama_lb_packed_path>       shared_paths; // [n_groups]
    std::vector<float>                           shared_alpha; // [n_expert]
    std::vector<std::vector<llama_lb_packed_path>> expert_paths; // [n_expert][n_paths]

    void eval_expert(int64_t e, const float * x, float * y_out) const {
        std::memset(y_out, 0, (size_t) d_out * sizeof(float));
        if (n_groups > 0) {
            const int32_t c = group_ids[(size_t) e];
            shared_paths[(size_t) c].matvec_add(x, shared_alpha[(size_t) e], y_out);
        }
        for (const auto & p : expert_paths[(size_t) e]) {
            p.matvec_add(x, 1.0f, y_out);
        }
    }
};

struct llama_lb_moe_proj_host {
    int64_t                                         n_expert = 0;
    int64_t                                         d_out    = 0;
    int64_t                                         d_in     = 0;
    int64_t                                         n_groups = 0; // 0 = independent, >0 = Sub-MoE K clusters
    std::vector<int32_t>                            group_ids;    // [n_expert]
    std::vector<llama_lb_path_host>            shared_paths; // [n_groups]
    std::vector<float>                              shared_alpha; // [n_expert]
    std::vector<std::vector<llama_lb_path_host>> expert_paths; // [n_expert][n_paths]

    int64_t n_expert_paths() const {
        return expert_paths.empty() ? 0 : (int64_t) expert_paths[0].size();
    }
    int64_t rank_shared() const {
        return shared_paths.empty() ? 0 : shared_paths[0].r;
    }
    int64_t rank_expert() const {
        return (expert_paths.empty() || expert_paths[0].empty()) ? 0 : expert_paths[0][0].r;
    }

    llama_lb_moe_proj_packed pack() const {
        llama_lb_moe_proj_packed pk;
        pk.n_expert     = n_expert;
        pk.d_out        = d_out;
        pk.d_in         = d_in;
        pk.n_groups     = n_groups;
        pk.group_ids    = group_ids;
        pk.shared_alpha = shared_alpha;
        pk.shared_paths.reserve(shared_paths.size());
        for (const auto & sp : shared_paths) {
            pk.shared_paths.push_back(llama_lb_packed_path::pack(sp));
        }
        pk.expert_paths.resize(expert_paths.size());
        for (size_t e = 0; e < expert_paths.size(); ++e) {
            pk.expert_paths[e].reserve(expert_paths[e].size());
            for (const auto & ep : expert_paths[e]) {
                pk.expert_paths[e].push_back(llama_lb_packed_path::pack(ep));
            }
        }
        return pk;
    }
};

struct llama_lb_moe_layer_packed {
    int64_t                       d_model      = 0;
    int64_t                       d_ff         = 0;
    int64_t                       n_expert     = 0;
    int64_t                       top_k        = 0;
    float                         swiglu_limit = 0.0f;
    llama_lb_moe_proj_packed gate_proj;
    llama_lb_moe_proj_packed up_proj;
    llama_lb_moe_proj_packed down_proj;

    // Evaluate actual packed 1-bit + F16-scale routed experts on `X [n_tok, d_model]`.
    // Populates `y_routed [n_tok, d_model]` and optionally `slots_out [n_tok, top_k, d_model]`.
    void eval_routed(
            const float * X,
            const int32_t * topk_ids,
            const float * topk_w,
            int64_t n_tok,
            std::vector<float> & y_routed,
            std::vector<float> * slots_out = nullptr) const {
        y_routed.assign((size_t) (n_tok * d_model), 0.0f);
        if (slots_out) {
            slots_out->assign((size_t) (n_tok * top_k * d_model), 0.0f);
        }
        std::vector<float> g_buf((size_t) d_ff), u_buf((size_t) d_ff), act((size_t) d_ff), d_buf((size_t) d_model);
        for (int64_t t = 0; t < n_tok; ++t) {
            const float * xt = X + (size_t) (t * d_model);
            float * yt = y_routed.data() + (size_t) (t * d_model);
            for (int64_t s = 0; s < top_k; ++s) {
                const int32_t e = topk_ids[(size_t) (t * top_k + s)];
                const float   w = topk_w[(size_t) (t * top_k + s)];
                gate_proj.eval_expert(e, xt, g_buf.data());
                up_proj.eval_expert(e, xt, u_buf.data());
                for (int64_t j = 0; j < d_ff; ++j) {
                    float gv = g_buf[(size_t) j];
                    float uv = u_buf[(size_t) j];
                    if (swiglu_limit > 0.0f) {
                        gv = std::min(gv, swiglu_limit);
                        uv = std::max(-swiglu_limit, std::min(swiglu_limit, uv));
                    }
                    const float silu_g = gv / (1.0f + std::exp(-gv));
                    act[(size_t) j] = silu_g * uv;
                }
                down_proj.eval_expert(e, act.data(), d_buf.data());
                if (slots_out) {
                    std::memcpy(slots_out->data() + (size_t) ((t * top_k + s) * d_model),
                                d_buf.data(), (size_t) d_model * sizeof(float));
                }
                for (int64_t j = 0; j < d_model; ++j) {
                    yt[j] += w * d_buf[(size_t) j];
                }
            }
        }
    }
};

struct llama_lb_moe_layer {
    int64_t                     d_model      = 0;
    int64_t                     d_ff         = 0;
    int64_t                     n_expert     = 0;
    int64_t                     top_k        = 0;
    int64_t                     n_groups     = 0; // Sub-MoE K shared basis clusters (0 = disabled)
    float                       swiglu_limit = 0.0f;
    std::vector<float>          router_w;    // [n_expert, d_model]
    llama_lb_moe_proj_host gate_proj;   // [d_ff, d_model]
    llama_lb_moe_proj_host up_proj;     // [d_ff, d_model]
    llama_lb_moe_proj_host down_proj;   // [d_model, d_ff]

    // Optional dense shared expert (kept in high precision, optionally healed via FP32 LoRA).
    bool                    has_shared_expert = false;
    int64_t                 d_ff_shared       = 0;
    std::vector<float>      shared_gate_w; // [d_ff_shared, d_model]
    std::vector<float>      shared_up_w;   // [d_ff_shared, d_model]
    std::vector<float>      shared_down_w; // [d_model, d_ff_shared]
    bool                    has_shared_lora = false;
    llama_healing_lora shared_gate_lora;
    llama_healing_lora shared_up_lora;
    llama_healing_lora shared_down_lora;

    llama_lb_moe_layer_packed pack() const {
        llama_lb_moe_layer_packed pk;
        pk.d_model      = d_model;
        pk.d_ff         = d_ff;
        pk.n_expert     = n_expert;
        pk.top_k        = top_k;
        pk.swiglu_limit = swiglu_limit;
        pk.gate_proj    = gate_proj.pack();
        pk.up_proj      = up_proj.pack();
        pk.down_proj    = down_proj.pack();
        return pk;
    }
};

// =================================================================================================
// 5. Differentiable ggml Graph Builders for MoE Expert-Stack & Sub-MoE Shared Bases
// =================================================================================================

struct llama_lb_stack_path_ggml {
    ggml_tensor * u = nullptr; // F32 [r, d_out, N_stack]
    ggml_tensor * v = nullptr; // F32 [r, d_in,  N_stack]
    ggml_tensor * h = nullptr; // F32 [d_out, N_stack]
    ggml_tensor * g = nullptr; // F32 [d_in,  N_stack]
    ggml_tensor * l = nullptr; // F32 [r,     N_stack]
};

struct llama_lb_moe_proj_ggml {
    bool                                       use_submoe   = false;
    ggml_tensor *                              group_ids    = nullptr; // I32 [E] (non-param)
    ggml_tensor *                              shared_alpha = nullptr; // F32 [1, E] (trainable param)
    llama_lb_stack_path_ggml              shared_path;            // N_stack = K
    std::vector<llama_lb_stack_path_ggml> expert_paths;           // N_stack = E
};

struct llama_lb_moe_layer_ggml {
    int64_t                     d_model      = 0;
    int64_t                     d_ff         = 0;
    int64_t                     n_expert     = 0;
    int64_t                     top_k        = 0;
    float                       swiglu_limit = 0.0f;
    ggml_tensor *               router_w     = nullptr; // optional F32 [d_model, E]
    llama_lb_moe_proj_ggml gate_proj;
    llama_lb_moe_proj_ggml up_proj;
    llama_lb_moe_proj_ggml down_proj;

    // Optional dense shared expert (+ optional Healing LoRA).
    ggml_tensor *                shared_gate_w = nullptr; // [d_model, d_ff_shared]
    ggml_tensor *                shared_up_w   = nullptr; // [d_model, d_ff_shared]
    ggml_tensor *                shared_down_w = nullptr; // [d_ff_shared, d_model]
    llama_healing_lora_ggml shared_gate_lora;
    llama_healing_lora_ggml shared_up_lora;
    llama_healing_lora_ggml shared_down_lora;
};

struct llama_lb_moe_forward_out {
    ggml_tensor * y_total       = nullptr; // F32 [d_model, T] (routed + optional shared)
    ggml_tensor * y_routed      = nullptr; // F32 [d_model, T]
    ggml_tensor * y_shared      = nullptr; // F32 [d_model, T] (nullptr if no shared expert)
    ggml_tensor * expert_slots  = nullptr; // F32 [d_model, top_k, T] (unweighted per-slot outputs for anchor loss)
    ggml_tensor * router_logits = nullptr; // F32 [E, T] (populated when routed internally)
};

// Differentiable stacked LittleBit linear over routed expert/group IDs via `ggml_mul_mat_id`:
//   x_3d: F32 [d_in, n_x, T] where n_x is 1 (broadcast across top_k) or top_k
//   ids:  I32 [top_k, T]
//   returns F32 [d_out, top_k, T].
static inline ggml_tensor * llama_lb_stack_linear_train(
        ggml_context * ctx,
        const std::vector<llama_lb_stack_path_ggml> & paths,
        ggml_tensor * x_3d,
        ggml_tensor * ids,
        const llama_lb_ste_cfg & ste,
        uint32_t layer_salt = 0u) {
    const int64_t d_in  = x_3d->ne[0];
    const int64_t top_k = ids->ne[0];
    const int64_t T     = ids->ne[1];
    ggml_tensor * ids_c    = ggml_is_contiguous(ids) ? ids : ggml_cont(ctx, ids);
    ggml_tensor * ids_flat = ggml_reshape_1d(ctx, ids_c, top_k * T);

    ggml_tensor * y = nullptr;
    for (size_t pi = 0; pi < paths.size(); ++pi) {
        const auto & p = paths[pi];
        const int64_t r     = p.l->ne[0];
        const int64_t d_out = p.h->ne[0];

        const uint32_t sv_seed = ste.seed ^ (layer_salt * 2654435761u) ^ (uint32_t) (pi * 2u + 1u);
        const uint32_t su_seed = ste.seed ^ (layer_salt * 2654435761u) ^ (uint32_t) (pi * 2u + 2u);
        ggml_tensor * sv_raw = (ste.noise_scale > 0.0f || ste.trust_radius > 0.0f)
            ? ggml_sign_ste_ex(ctx, p.v, ste.k, ste.noise_scale, sv_seed, ste.trust_radius)
            : ggml_sign_ste(ctx, p.v, ste.k);
        ggml_tensor * su = (ste.noise_scale > 0.0f || ste.trust_radius > 0.0f)
            ? ggml_sign_ste_ex(ctx, p.u, ste.k, ste.noise_scale, su_seed, ste.trust_radius)
            : ggml_sign_ste(ctx, p.u, ste.k);

        ggml_tensor * sv = ggml_cont(ctx, ggml_transpose(ctx, sv_raw)); // [d_in, r, N_stack]

        ggml_tensor * g_sel = ggml_reshape_3d(ctx, ggml_get_rows(ctx, p.g, ids_flat), d_in,  top_k, T);
        ggml_tensor * l_sel = ggml_reshape_3d(ctx, ggml_get_rows(ctx, p.l, ids_flat), r,     top_k, T);
        ggml_tensor * h_sel = ggml_reshape_3d(ctx, ggml_get_rows(ctx, p.h, ids_flat), d_out, top_k, T);

        ggml_tensor * xg = ggml_mul(ctx, g_sel, x_3d);          // [d_in, top_k, T]
        ggml_tensor * a  = ggml_mul_mat_id(ctx, sv, xg, ids_c); // [r, top_k, T]
        ggml_tensor * al = ggml_mul(ctx, a, l_sel);             // [r, top_k, T]
        ggml_tensor * b  = ggml_mul_mat_id(ctx, su, al, ids_c); // [d_out, top_k, T]
        if (ste.exact_f32) {
            ggml_mul_mat_set_exact(a, true);
            ggml_mul_mat_set_exact(b, true);
        }
        ggml_tensor * yp = ggml_mul(ctx, b, h_sel);             // [d_out, top_k, T]
        y = y ? ggml_add(ctx, y, yp) : yp;
    }
    return y;
}

// Differentiable MoE projection with optional Sub-MoE K clustered shared bases:
//   y[s, t] = alpha[e] * LB_shared[group_ids[e]](x) + LB_expert[e](x).
static inline ggml_tensor * llama_lb_moe_proj_forward(
        ggml_context * ctx,
        const llama_lb_moe_proj_ggml & proj,
        ggml_tensor * x_3d,
        ggml_tensor * ids,
        const llama_lb_ste_cfg & ste,
        uint32_t layer_salt = 0u) {
    ggml_tensor * y = llama_lb_stack_linear_train(ctx, proj.expert_paths, x_3d, ids, ste, layer_salt);
    if (proj.use_submoe && proj.shared_path.u && proj.group_ids && proj.shared_alpha) {
        const int64_t top_k = ids->ne[0];
        const int64_t T     = ids->ne[1];
        ggml_tensor * ids_c     = ggml_is_contiguous(ids) ? ids : ggml_cont(ctx, ids);
        ggml_tensor * ids_flat  = ggml_reshape_1d(ctx, ids_c, top_k * T);
        ggml_tensor * gmap_2d   = ggml_reshape_2d(ctx, proj.group_ids, 1, proj.group_ids->ne[0]);
        ggml_tensor * gids      = ggml_reshape_2d(ctx, ggml_get_rows(ctx, gmap_2d, ids_flat), top_k, T);
        ggml_tensor * y_sh      = llama_lb_stack_linear_train(ctx, { proj.shared_path }, x_3d, gids, ste, layer_salt ^ 0x9E3779B9u);
        ggml_tensor * alpha_sel = ggml_reshape_3d(ctx, ggml_get_rows(ctx, proj.shared_alpha, ids_flat), 1, top_k, T);
        y = ggml_add(ctx, ggml_mul(ctx, y_sh, alpha_sel), y);
    }
    return y;
}

// Differentiable MoE layer forward in ggml:
//   x: F32 [d_model, T]
//   topk_ids / topk_w: optional precomputed I32 [top_k, T] and F32 [top_k, T]; if nullptr, routed via `layer.router_w`.
static inline llama_lb_moe_forward_out llama_lb_moe_forward(
        ggml_context * ctx,
        const llama_lb_moe_layer_ggml & layer,
        ggml_tensor * x,
        ggml_tensor * topk_ids,
        ggml_tensor * topk_w,
        const llama_lb_ste_cfg & ste,
        uint32_t layer_salt = 0u) {
    const int64_t d_model = x->ne[0];
    const int64_t T       = x->ne[1];
    llama_lb_moe_forward_out out;

    if (!topk_ids || !topk_w) {
        if (!layer.router_w) {
            throw std::invalid_argument("llama_lb_moe_forward: topk_ids/topk_w or router_w required");
        }
        ggml_tensor * r_logits = ggml_mul_mat(ctx, layer.router_w, x); // [E, T]
        ggml_mul_mat_set_prec(r_logits, GGML_PREC_F32);
        out.router_logits = r_logits;
        ggml_tensor * probs = ggml_soft_max(ctx, r_logits); // [E, T]
        topk_ids = ggml_cont(ctx, ggml_argsort_top_k(ctx, probs, (int) layer.top_k)); // I32 [top_k, T]
        ggml_tensor * probs_3d = ggml_reshape_3d(ctx, probs, 1, layer.n_expert, T);
        ggml_tensor * raw_w    = ggml_reshape_2d(ctx, ggml_get_rows(ctx, probs_3d, topk_ids), layer.top_k, T);
        ggml_tensor * w_sum    = ggml_clamp(ctx, ggml_sum_rows(ctx, raw_w), 1e-7f, 1e30f); // [1, T]
        topk_w = ggml_div(ctx, raw_w, w_sum); // [top_k, T]
    }

    ggml_tensor * x_c  = ggml_is_contiguous(x) ? x : ggml_cont(ctx, x);
    ggml_tensor * x_3d = ggml_reshape_3d(ctx, x_c, d_model, 1, T);
    ggml_tensor * gate = llama_lb_moe_proj_forward(ctx, layer.gate_proj, x_3d, topk_ids, ste, layer_salt + 1u);
    ggml_tensor * up   = llama_lb_moe_proj_forward(ctx, layer.up_proj,   x_3d, topk_ids, ste, layer_salt + 2u);
    if (layer.swiglu_limit > 0.0f) {
        gate = ggml_clamp(ctx, gate, -1e30f, layer.swiglu_limit);
        up   = ggml_clamp(ctx, up,   -layer.swiglu_limit, layer.swiglu_limit);
    }
    ggml_tensor * act  = ggml_mul(ctx, ggml_silu(ctx, gate), up); // [d_ff, top_k, T]
    ggml_tensor * dn   = llama_lb_moe_proj_forward(ctx, layer.down_proj, act, topk_ids, ste, layer_salt + 3u);
    out.expert_slots   = dn; // [d_model, top_k, T]

    ggml_tensor * tw_c  = ggml_is_contiguous(topk_w) ? topk_w : ggml_cont(ctx, topk_w);
    ggml_tensor * tw_3d = ggml_reshape_3d(ctx, tw_c, 1, layer.top_k, T);
    ggml_tensor * dn_w  = ggml_mul(ctx, dn, tw_3d);                               // [d_model, top_k, T]
    ggml_tensor * dn_p  = ggml_cont(ctx, ggml_permute(ctx, dn_w, 1, 0, 2, 3));    // [top_k, d_model, T]
    out.y_routed        = ggml_reshape_2d(ctx, ggml_sum_rows(ctx, dn_p), d_model, T);

    if (layer.shared_gate_w && layer.shared_up_w && layer.shared_down_w) {
        ggml_tensor * sg = llama_healing_lora_forward(ctx, layer.shared_gate_w, layer.shared_gate_lora, x);
        ggml_tensor * su = llama_healing_lora_forward(ctx, layer.shared_up_w,   layer.shared_up_lora,   x);
        ggml_tensor * sa = ggml_mul(ctx, ggml_silu(ctx, sg), su);
        out.y_shared     = llama_healing_lora_forward(ctx, layer.shared_down_w, layer.shared_down_lora, sa);
        out.y_total      = ggml_add(ctx, out.y_routed, out.y_shared);
    } else {
        out.y_total = out.y_routed;
    }
    return out;
}

// =================================================================================================
// 6. Dense Teacher Helpers, EBSS + AGQ Cholesky / Sub-MoE Init, and Sequential Stage-1 Trainer
// =================================================================================================

struct llama_lb_moe_dense_teacher {
    int64_t            d_model      = 0;
    int64_t            d_ff         = 0;
    int64_t            n_expert     = 0;
    int64_t            top_k        = 0;
    float              swiglu_limit = 0.0f;
    std::vector<float> router_w; // [n_expert, d_model]
    std::vector<float> W_gate;   // [n_expert, d_ff, d_model]
    std::vector<float> W_up;     // [n_expert, d_ff, d_model]
    std::vector<float> W_down;   // [n_expert, d_model, d_ff]

    bool               has_shared_expert = false;
    int64_t            d_ff_shared       = 0;
    std::vector<float> shared_gate_w; // [d_ff_shared, d_model]
    std::vector<float> shared_up_w;   // [d_ff_shared, d_model]
    std::vector<float> shared_down_w; // [d_model, d_ff_shared]
};

struct llama_moe_routing {
    std::vector<int32_t> topk_ids; // [n_tok, top_k]
    std::vector<float>   topk_w;   // [n_tok, top_k]
};

// Host top-k softmax router with renormalization.
inline llama_moe_routing llama_moe_route_host(
        const float * X,
        const float * router_w,
        int64_t n_tok,
        int64_t d_model,
        int64_t n_expert,
        int64_t top_k) {
    llama_moe_routing r;
    r.topk_ids.resize((size_t) (n_tok * top_k));
    r.topk_w.resize((size_t) (n_tok * top_k));

    std::vector<double> logits((size_t) n_expert);
    std::vector<double> probs((size_t) n_expert);
    std::vector<int32_t> ord((size_t) n_expert);

    for (int64_t t = 0; t < n_tok; ++t) {
        const float * xt = X + (size_t) (t * d_model);
        double max_l = -1e30;
        for (int64_t e = 0; e < n_expert; ++e) {
            const float * re = router_w + (size_t) (e * d_model);
            double s = 0.0;
            for (int64_t j = 0; j < d_model; ++j) s += (double) re[j] * (double) xt[j];
            logits[(size_t) e] = s;
            if (s > max_l) max_l = s;
        }
        double z = 0.0;
        for (int64_t e = 0; e < n_expert; ++e) {
            probs[(size_t) e] = std::exp(logits[(size_t) e] - max_l);
            z += probs[(size_t) e];
        }
        const double inv_z = 1.0 / std::max(z, 1e-30);
        for (int64_t e = 0; e < n_expert; ++e) probs[(size_t) e] *= inv_z;

        std::iota(ord.begin(), ord.end(), 0);
        std::partial_sort(ord.begin(), ord.begin() + top_k, ord.end(), [&](int32_t a, int32_t b) {
            if (probs[(size_t) a] != probs[(size_t) b]) return probs[(size_t) a] > probs[(size_t) b];
            return a < b;
        });

        double w_sum = 0.0;
        for (int64_t s = 0; s < top_k; ++s) w_sum += probs[(size_t) ord[(size_t) s]];
        const double inv_w = 1.0 / std::max(w_sum, 1e-12);
        for (int64_t s = 0; s < top_k; ++s) {
            r.topk_ids[(size_t) (t * top_k + s)] = ord[(size_t) s];
            r.topk_w[(size_t) (t * top_k + s)]   = (float) (probs[(size_t) ord[(size_t) s]] * inv_w);
        }
    }
    return r;
}

// Host dense teacher MoE evaluation (routed + optional shared expert + per-slot outputs).
inline void llama_moe_eval_dense_teacher_host(
        const llama_lb_moe_dense_teacher & teacher,
        const float * X,
        const int32_t * topk_ids,
        const float * topk_w,
        int64_t n_tok,
        std::vector<float> & y_routed,
        std::vector<float> * slots_out = nullptr,
        std::vector<float> * y_shared_out = nullptr) {
    const int64_t d_model = teacher.d_model;
    const int64_t d_ff    = teacher.d_ff;
    const int64_t top_k   = teacher.top_k;
    y_routed.assign((size_t) (n_tok * d_model), 0.0f);
    if (slots_out) {
        slots_out->assign((size_t) (n_tok * top_k * d_model), 0.0f);
    }
    if (y_shared_out) {
        y_shared_out->assign((size_t) (n_tok * d_model), 0.0f);
    }

    std::vector<float> act((size_t) d_ff);
    std::vector<float> dn((size_t) d_model);
    for (int64_t t = 0; t < n_tok; ++t) {
        const float * xt = X + (size_t) (t * d_model);
        float * yt = y_routed.data() + (size_t) (t * d_model);
        for (int64_t s = 0; s < top_k; ++s) {
            const int32_t e = topk_ids[(size_t) (t * top_k + s)];
            const float   w = topk_w[(size_t) (t * top_k + s)];
            const float * wg = teacher.W_gate.data() + (size_t) (e * d_ff * d_model);
            const float * wu = teacher.W_up.data()   + (size_t) (e * d_ff * d_model);
            const float * wd = teacher.W_down.data() + (size_t) (e * d_model * d_ff);
            for (int64_t j = 0; j < d_ff; ++j) {
                double gv = 0.0, uv = 0.0;
                for (int64_t i = 0; i < d_model; ++i) {
                    gv += (double) wg[(size_t) (j * d_model + i)] * (double) xt[i];
                    uv += (double) wu[(size_t) (j * d_model + i)] * (double) xt[i];
                }
                float g = (float) gv, u = (float) uv;
                if (teacher.swiglu_limit > 0.0f) {
                    g = std::min(g, teacher.swiglu_limit);
                    u = std::max(-teacher.swiglu_limit, std::min(teacher.swiglu_limit, u));
                }
                act[(size_t) j] = (g / (1.0f + std::exp(-g))) * u;
            }
            for (int64_t o = 0; o < d_model; ++o) {
                double acc = 0.0;
                for (int64_t j = 0; j < d_ff; ++j) acc += (double) wd[(size_t) (o * d_ff + j)] * (double) act[(size_t) j];
                dn[(size_t) o] = (float) acc;
                yt[o] += w * (float) acc;
            }
            if (slots_out) {
                std::memcpy(slots_out->data() + (size_t) ((t * top_k + s) * d_model),
                            dn.data(), (size_t) d_model * sizeof(float));
            }
        }
        if (y_shared_out && teacher.has_shared_expert && teacher.d_ff_shared > 0) {
            const int64_t dfs = teacher.d_ff_shared;
            std::vector<float> sact((size_t) dfs);
            for (int64_t j = 0; j < dfs; ++j) {
                double gv = 0.0, uv = 0.0;
                for (int64_t i = 0; i < d_model; ++i) {
                    gv += (double) teacher.shared_gate_w[(size_t) (j * d_model + i)] * (double) xt[i];
                    uv += (double) teacher.shared_up_w[(size_t) (j * d_model + i)]   * (double) xt[i];
                }
                const float g = (float) gv;
                sact[(size_t) j] = (g / (1.0f + std::exp(-g))) * (float) uv;
            }
            float * ys = y_shared_out->data() + (size_t) (t * d_model);
            for (int64_t o = 0; o < d_model; ++o) {
                double acc = 0.0;
                for (int64_t j = 0; j < dfs; ++j) acc += (double) teacher.shared_down_w[(size_t) (o * dfs + j)] * (double) sact[(size_t) j];
                ys[o] = (float) acc;
            }
        }
    }
}

struct llama_lb_moe_init_cfg {
    int64_t  rank_expert      = 4;
    int64_t  rank_shared      = 4;     // Sub-MoE shared cluster basis rank (used when n_groups > 0)
    int64_t  n_groups         = 0;     // 0 = independent experts, > 0 = Sub-MoE K clustered shared bases
    bool     residual         = false; // 2-path (primary + residual) per expert
    bool     use_agq_cholesky = true;  // AGQ affinity-squared Cholesky whitening init
    int      refine_hg        = 2;     // Hessian-weighted (h, g) ALS iterations
    int64_t  ebss_seq_len     = 0;     // >0 enables EBSS sequence curation over n_tok / ebss_seq_len sequences
    int64_t  ebss_n_select    = 0;     // number of sequences EBSS selects for calibration
    uint64_t seed             = 1337;
};

// Initialize a `llama_lb_moe_layer` from a dense teacher using:
//   - Optional EBSS balanced sequence selection (`llama_ebss_select_sequences`),
//   - Sub-MoE K clustered shared bases (`llama_submoe_decompose`) when `cfg.n_groups > 0`, OR
//   - Per-expert AGQ affinity-squared Cholesky Whitened Dual-SVID (`llama_agq_weighted_covariance`
//     + `llama_whitened_dual_svid(..., LB_WHITEN_CHOLESKY)`).
inline llama_lb_moe_layer llama_lb_moe_init_from_teacher(
        const llama_lb_moe_dense_teacher & teacher,
        const float * X_cal,
        int64_t n_tok_cal,
        const llama_lb_moe_init_cfg & cfg) {
    const int64_t d_model  = teacher.d_model;
    const int64_t d_ff     = teacher.d_ff;
    const int64_t n_expert = teacher.n_expert;
    const int64_t top_k    = teacher.top_k;

    llama_lb_moe_layer layer;
    layer.d_model      = d_model;
    layer.d_ff         = d_ff;
    layer.n_expert     = n_expert;
    layer.top_k        = top_k;
    layer.n_groups     = std::min(cfg.n_groups, n_expert);
    layer.swiglu_limit = teacher.swiglu_limit;
    layer.router_w     = teacher.router_w;

    if (teacher.has_shared_expert) {
        layer.has_shared_expert = true;
        layer.d_ff_shared       = teacher.d_ff_shared;
        layer.shared_gate_w     = teacher.shared_gate_w;
        layer.shared_up_w       = teacher.shared_up_w;
        layer.shared_down_w     = teacher.shared_down_w;
    }

    // Optional EBSS calibration curation to maximize rare-expert coverage.
    std::vector<float> X_selected;
    const float * X_use = X_cal;
    int64_t n_use = n_tok_cal;
    llama_moe_routing routing;
    if (X_cal && n_tok_cal > 0) {
        routing = llama_moe_route_host(X_cal, teacher.router_w.data(), n_tok_cal, d_model, n_expert, top_k);
        if (cfg.ebss_seq_len > 0 && cfg.ebss_n_select > 0 && n_tok_cal >= cfg.ebss_seq_len) {
            const int64_t n_seq = n_tok_cal / cfg.ebss_seq_len;
            if (n_seq > cfg.ebss_n_select) {
                std::vector<double> hits((size_t) (n_seq * n_expert), 0.0);
                for (int64_t s = 0; s < n_seq; ++s) {
                    for (int64_t t = 0; t < cfg.ebss_seq_len; ++t) {
                        const int64_t tok = s * cfg.ebss_seq_len + t;
                        for (int64_t k = 0; k < top_k; ++k) {
                            const int32_t e = routing.topk_ids[(size_t) (tok * top_k + k)];
                            hits[(size_t) (s * n_expert + e)] += 1.0;
                        }
                    }
                }
                const auto ebss = llama_ebss_select_sequences(hits.data(), n_seq, n_expert, cfg.ebss_n_select);
                n_use = (int64_t) ebss.selected_indices.size() * cfg.ebss_seq_len;
                X_selected.resize((size_t) (n_use * d_model));
                for (size_t bi = 0; bi < ebss.selected_indices.size(); ++bi) {
                    const int64_t src_seq = ebss.selected_indices[bi];
                    std::memcpy(X_selected.data() + bi * (size_t) (cfg.ebss_seq_len * d_model),
                                X_cal + (size_t) (src_seq * cfg.ebss_seq_len * d_model),
                                (size_t) (cfg.ebss_seq_len * d_model) * sizeof(float));
                }
                X_use   = X_selected.data();
                routing = llama_moe_route_host(X_use, teacher.router_w.data(), n_use, d_model, n_expert, top_k);
            }
        }
    }

    // Build per-expert AGQ weighted covariances for input (gate/up) and SwiGLU hidden (down).
    std::vector<bool>               has_cov_in((size_t) n_expert, false);
    std::vector<llama_agq_cov> cov_in((size_t) n_expert);
    std::vector<llama_agq_cov> cov_mid((size_t) n_expert);
    if (cfg.use_agq_cholesky && X_use && n_use > 0) {
        std::vector<std::vector<float>> e_x((size_t) n_expert), e_mid((size_t) n_expert), e_aff((size_t) n_expert);
        for (int64_t t = 0; t < n_use; ++t) {
            const float * xt = X_use + (size_t) (t * d_model);
            for (int64_t s = 0; s < top_k; ++s) {
                const int32_t e = routing.topk_ids[(size_t) (t * top_k + s)];
                const float   w = routing.topk_w[(size_t) (t * top_k + s)];
                e_aff[(size_t) e].push_back(w);
                e_x[(size_t) e].insert(e_x[(size_t) e].end(), xt, xt + d_model);

                const float * wg = teacher.W_gate.data() + (size_t) (e * d_ff * d_model);
                const float * wu = teacher.W_up.data()   + (size_t) (e * d_ff * d_model);
                auto & mid_dst = e_mid[(size_t) e];
                const size_t base = mid_dst.size();
                mid_dst.resize(base + (size_t) d_ff);
                for (int64_t j = 0; j < d_ff; ++j) {
                    double gv = 0.0, uv = 0.0;
                    for (int64_t i = 0; i < d_model; ++i) {
                        gv += (double) wg[(size_t) (j * d_model + i)] * (double) xt[i];
                        uv += (double) wu[(size_t) (j * d_model + i)] * (double) xt[i];
                    }
                    const float g = (float) gv;
                    mid_dst[base + (size_t) j] = (g / (1.0f + std::exp(-g))) * (float) uv;
                }
            }
        }
        for (int64_t e = 0; e < n_expert; ++e) {
            const int64_t cnt = (int64_t) e_aff[(size_t) e].size();
            if (cnt > 0) {
                cov_in[(size_t) e]  = llama_agq_weighted_covariance(e_x[(size_t) e].data(),   e_aff[(size_t) e].data(), cnt, d_model);
                cov_mid[(size_t) e] = llama_agq_weighted_covariance(e_mid[(size_t) e].data(), e_aff[(size_t) e].data(), cnt, d_ff);
                has_cov_in[(size_t) e] = (cov_in[(size_t) e].weight_sum > 1e-12);
            }
        }
    }

    auto init_proj = [&](const std::vector<float> & W_stack, int64_t d_out, int64_t d_in,
                         const std::vector<llama_agq_cov> & covs, uint64_t salt) -> llama_lb_moe_proj_host {
        llama_lb_moe_proj_host proj;
        proj.n_expert = n_expert;
        proj.d_out    = d_out;
        proj.d_in     = d_in;
        proj.n_groups = layer.n_groups;

        if (layer.n_groups > 0) {
            const auto sub = llama_submoe_decompose(
                W_stack.data(), n_expert, d_out, d_in,
                layer.n_groups, cfg.rank_shared, cfg.rank_expert,
                cfg.residual, cfg.seed + salt);
            proj.group_ids    = sub.group_ids;
            proj.shared_paths = sub.shared_paths;
            proj.shared_alpha = sub.shared_alpha;
            proj.expert_paths = sub.expert_paths;
            // Optional AGQ Hessian refinement on per-expert residual scales (h, g)
            if (cfg.use_agq_cholesky && cfg.refine_hg > 0) {
                for (int64_t e = 0; e < n_expert; ++e) {
                    if (!has_cov_in[(size_t) e] || proj.expert_paths[(size_t) e].empty()) continue;
                    const int32_t c = proj.group_ids[(size_t) e];
                    const auto B_hat = proj.shared_paths[(size_t) c].reconstruct();
                    const float a = proj.shared_alpha[(size_t) e];
                    const float * we = W_stack.data() + (size_t) (e * d_out * d_in);
                    std::vector<float> R((size_t) (d_out * d_in));
                    for (size_t i = 0; i < R.size(); ++i) R[i] = we[i] - a * B_hat[i];
                    llama_refine_hg_hessian(proj.expert_paths[(size_t) e][0], R.data(), &covs[(size_t) e].cov_H, cfg.refine_hg);
                }
            }
        } else {
            proj.expert_paths.resize((size_t) n_expert);
            for (int64_t e = 0; e < n_expert; ++e) {
                const float * we = W_stack.data() + (size_t) (e * d_out * d_in);
                const bool use_chol = cfg.use_agq_cholesky && has_cov_in[(size_t) e];
                proj.expert_paths[(size_t) e] = llama_whitened_dual_svid(
                    we, d_out, d_in, cfg.rank_expert, cfg.residual,
                    use_chol ? LB_WHITEN_CHOLESKY : LB_WHITEN_NONE,
                    nullptr,
                    use_chol ? &covs[(size_t) e].cov_H : nullptr,
                    0.5, cfg.refine_hg, cfg.seed + salt + (uint64_t) e * 37u);
            }
        }
        return proj;
    };

    layer.gate_proj = init_proj(teacher.W_gate, d_ff,    d_model, cov_in,  101u);
    layer.up_proj   = init_proj(teacher.W_up,   d_ff,    d_model, cov_in,  211u);
    layer.down_proj = init_proj(teacher.W_down, d_model, d_ff,    cov_mid, 307u);
    return layer;
}

// =================================================================================================
// 7. Sequential Error-Compensating Layerwise Stage 1 Trainer (`llama_lb_moe_stage1_step`)
// =================================================================================================

struct llama_lb_moe_stage1_cfg {
    int                   steps               = 25;
    float                 lr                  = 1.5e-2f;
    float                 scale_lr            = 1.5e-2f;
    float                 weight_decay        = 0.0f;
    float                 warmup_frac         = 0.10f;
    float                 anchor_weight       = 0.25f; // per-expert slot RelMSE weight
    bool                  residual_connection = true;  // X_next = X + Y
    bool                  error_compensate    = true;  // target = X_teacher_next - X_student - y_shared
    float                 comp_weight         = 1.0f;  // 1.0 = full upstream error compensation
    bool                  gsq_anneal          = true;
    float                 gsq_k_start         = 8.0f;
    float                 gsq_k_end           = 48.0f;
    float                 gsq_noise_start     = 0.0f;
    llama_lb_ste_cfg ste;
};

struct llama_lb_moe_stage1_result {
    std::vector<float>             X_teacher_next; // [n_tok, d_model]
    std::vector<float>             X_student_next; // [n_tok, d_model] advanced via ACTUAL packed 1-bit weights
    llama_lb_moe_layer_packed packed_layer;
    double                         rel_mse_before     = 0.0;
    double                         rel_mse_after      = 0.0;
    double                         anchor_mse_before  = 0.0;
    double                         anchor_mse_after   = 0.0;
    double                         cos_before         = 0.0;
    double                         cos_after          = 0.0;
    double                         cum_rel_err_before = 0.0; // ||X_student_next_init - X_teacher_next|| / ||X_teacher_next||
    double                         cum_rel_err_after  = 0.0; // ||X_student_next_trained - X_teacher_next|| / ||X_teacher_next||
    double                         loss_first         = 0.0;
    double                         loss_last          = 0.0;
};

namespace llama_moe_detail {

struct adamw_param_slot {
    ggml_tensor *      tensor = nullptr;
    std::vector<float> host;
    std::vector<float> m;
    std::vector<float> v;
    bool               is_scale = false;
};

inline void pack_stack_to_host(
        const std::vector<llama_lb_path_host> & stack,
        std::vector<float> & u_buf,
        std::vector<float> & v_buf,
        std::vector<float> & h_buf,
        std::vector<float> & g_buf,
        std::vector<float> & l_buf) {
    const int64_t N = (int64_t) stack.size();
    const int64_t d_out = stack[0].d_out, d_in = stack[0].d_in, r = stack[0].r;
    u_buf.resize((size_t) (N * d_out * r));
    v_buf.resize((size_t) (N * d_in  * r));
    h_buf.resize((size_t) (N * d_out));
    g_buf.resize((size_t) (N * d_in));
    l_buf.resize((size_t) (N * r));
    for (int64_t i = 0; i < N; ++i) {
        std::memcpy(u_buf.data() + (size_t) (i * d_out * r), stack[(size_t) i].u.data(), (size_t) (d_out * r) * sizeof(float));
        std::memcpy(v_buf.data() + (size_t) (i * d_in  * r), stack[(size_t) i].v.data(), (size_t) (d_in  * r) * sizeof(float));
        std::memcpy(h_buf.data() + (size_t) (i * d_out),     stack[(size_t) i].h.data(), (size_t) d_out       * sizeof(float));
        std::memcpy(g_buf.data() + (size_t) (i * d_in),      stack[(size_t) i].g.data(), (size_t) d_in        * sizeof(float));
        std::memcpy(l_buf.data() + (size_t) (i * r),         stack[(size_t) i].l.data(), (size_t) r           * sizeof(float));
    }
}

inline void unpack_host_to_stack(
        const std::vector<float> & u_buf,
        const std::vector<float> & v_buf,
        const std::vector<float> & h_buf,
        const std::vector<float> & g_buf,
        const std::vector<float> & l_buf,
        std::vector<llama_lb_path_host> & stack) {
    const int64_t N = (int64_t) stack.size();
    const int64_t d_out = stack[0].d_out, d_in = stack[0].d_in, r = stack[0].r;
    for (int64_t i = 0; i < N; ++i) {
        std::memcpy(stack[(size_t) i].u.data(), u_buf.data() + (size_t) (i * d_out * r), (size_t) (d_out * r) * sizeof(float));
        std::memcpy(stack[(size_t) i].v.data(), v_buf.data() + (size_t) (i * d_in  * r), (size_t) (d_in  * r) * sizeof(float));
        std::memcpy(stack[(size_t) i].h.data(), h_buf.data() + (size_t) (i * d_out),     (size_t) d_out       * sizeof(float));
        std::memcpy(stack[(size_t) i].g.data(), g_buf.data() + (size_t) (i * d_in),      (size_t) d_in        * sizeof(float));
        std::memcpy(stack[(size_t) i].l.data(), l_buf.data() + (size_t) (i * r),         (size_t) r           * sizeof(float));
    }
}

inline double rel_mse_vec(const std::vector<float> & a, const std::vector<float> & b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - (double) b[i];
        num += d * d;
        den += (double) b[i] * (double) b[i];
    }
    return num / std::max(den, 1e-12);
}

inline double cosine_vec(const std::vector<float> & a, const std::vector<float> & b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double) a[i] * (double) b[i];
        na  += (double) a[i] * (double) a[i];
        nb  += (double) b[i] * (double) b[i];
    }
    return dot / std::sqrt(std::max(na * nb, 1e-24));
}

} // namespace llama_moe_detail

// Sequential error-compensating Stage-1 layerwise QAT step for one MoE layer:
//   1. Advances `X_teacher -> X_teacher_next` through the dense teacher.
//   2. Routes `X_student`, computes the error-compensating target `y_target_routed` + per-expert
//      slot anchors `dn_target_slots`.
//   3. Optimizes all LittleBit latents + scales (and Sub-MoE shared bases + `shared_alpha` when active)
//      via differentiable ggml forward/backward + AdamW.
//   4. Packs the trained layer into actual 1-bit bytes + F16 scales and advances `X_student -> X_student_next`
//      through the ACTUAL packed 1-bit weights so Layer L+1 compensates for Layer L's quantization drift!
inline llama_lb_moe_stage1_result llama_lb_moe_stage1_step(
        llama_lb_moe_layer & layer,
        const llama_lb_moe_dense_teacher & teacher,
        const float * X_teacher,
        const float * X_student,
        int64_t n_tok,
        const llama_lb_moe_stage1_cfg & cfg,
        ggml_backend_t backend = nullptr) {
    if (!X_teacher || !X_student || n_tok <= 0) {
        throw std::invalid_argument("llama_lb_moe_stage1_step: invalid inputs");
    }
    const int64_t d_model = layer.d_model;
    const int64_t top_k   = layer.top_k;
    const size_t  x_sz    = (size_t) (n_tok * d_model);

    llama_lb_moe_stage1_result res;
    res.X_teacher_next.resize(x_sz);
    res.X_student_next.resize(x_sz);

    // 1. Advance X_teacher through exact dense teacher.
    const auto route_t = llama_moe_route_host(X_teacher, teacher.router_w.data(), n_tok, d_model, teacher.n_expert, top_k);
    std::vector<float> yt_routed, yt_shared;
    llama_moe_eval_dense_teacher_host(teacher, X_teacher, route_t.topk_ids.data(), route_t.topk_w.data(),
                                           n_tok, yt_routed, nullptr, &yt_shared);
    for (size_t i = 0; i < x_sz; ++i) {
        res.X_teacher_next[i] = (cfg.residual_connection ? X_teacher[i] : 0.0f) + yt_routed[i] + yt_shared[i];
    }

    // 2. Route X_student and build error-compensating routed target + per-expert slot anchors.
    const auto route_s = llama_moe_route_host(X_student, teacher.router_w.data(), n_tok, d_model, teacher.n_expert, top_k);
    std::vector<float> ys_teacher_routed, dn_target_slots, ys_shared;
    llama_moe_eval_dense_teacher_host(teacher, X_student, route_s.topk_ids.data(), route_s.topk_w.data(),
                                           n_tok, ys_teacher_routed, &dn_target_slots, &ys_shared);

    std::vector<float> y_target_routed(x_sz);
    if (cfg.error_compensate && !cfg.residual_connection) {
        std::fprintf(stderr, "llama-lbqat-moe: warning: error_compensate=true has no effect when residual_connection=false\n");
    }
    const float cw = (cfg.error_compensate && cfg.residual_connection) ? std::max(0.0f, std::min(1.0f, cfg.comp_weight)) : 0.0f;
    for (size_t i = 0; i < x_sz; ++i) {
        const float y_comp = res.X_teacher_next[i] - X_student[i] - ys_shared[i];
        y_target_routed[i] = cw * y_comp + (1.0f - cw) * ys_teacher_routed[i];
    }

    // 3. Measure initial packed 1-bit student error before QAT.
    {
        const auto pk0 = layer.pack();
        std::vector<float> y_pk0, slots_pk0;
        pk0.eval_routed(X_student, route_s.topk_ids.data(), route_s.topk_w.data(), n_tok, y_pk0, &slots_pk0);
        res.rel_mse_before    = llama_moe_detail::rel_mse_vec(y_pk0, y_target_routed);
        res.anchor_mse_before = llama_moe_detail::rel_mse_vec(slots_pk0, dn_target_slots);
        res.cos_before        = llama_moe_detail::cosine_vec(y_pk0, y_target_routed);
        std::vector<float> xs_next0(x_sz);
        for (size_t i = 0; i < x_sz; ++i) {
            xs_next0[i] = (cfg.residual_connection ? X_student[i] : 0.0f) + y_pk0[i] + ys_shared[i];
        }
        res.cum_rel_err_before = std::sqrt(llama_moe_detail::rel_mse_vec(xs_next0, res.X_teacher_next));
    }

    // 4. Differentiable ggml QAT optimization on backend (CPU or GPU).
    const bool owns_be = (backend == nullptr);
    ggml_backend_t be  = owns_be ? ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr) : backend;
    ggml_backend_t cpu = ggml_backend_is_cpu(be) ? nullptr : ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);

    std::vector<ggml_backend_t> bks = { be };
    if (cpu) bks.push_back(cpu);

    // Allocate persistent parameter tensors in `pctx` on `be`.
    ggml_context * pctx = ggml_init({ 256 * ggml_tensor_overhead() + 4096, nullptr, true });
    std::vector<llama_moe_detail::adamw_param_slot> params;
    std::vector<std::pair<ggml_tensor *, std::vector<int32_t>>> static_i32s;

    auto add_param = [&](ggml_tensor * t, std::vector<float> init_val, bool is_scale) {
        ggml_set_param(t);
        llama_moe_detail::adamw_param_slot slot;
        slot.tensor   = t;
        slot.host     = std::move(init_val);
        slot.m.assign(slot.host.size(), 0.0f);
        slot.v.assign(slot.host.size(), 0.0f);
        slot.is_scale = is_scale;
        params.push_back(std::move(slot));
    };

    struct proj_param_map {
        llama_lb_moe_proj_host * host_proj = nullptr;
        llama_lb_moe_proj_ggml * ggml_proj = nullptr;
        size_t shared_slot_base = 0;
        size_t alpha_slot       = 0;
        std::vector<size_t> expert_slot_bases;
    };

    llama_lb_moe_layer_ggml g_layer;
    g_layer.d_model      = layer.d_model;
    g_layer.d_ff         = layer.d_ff;
    g_layer.n_expert     = layer.n_expert;
    g_layer.top_k        = layer.top_k;
    g_layer.swiglu_limit = layer.swiglu_limit;

    std::vector<proj_param_map> pmaps;
    auto bind_proj = [&](llama_lb_moe_proj_host & hp, llama_lb_moe_proj_ggml & gp) {
        proj_param_map pm;
        pm.host_proj = &hp;
        pm.ggml_proj = &gp;
        gp.use_submoe = (hp.n_groups > 0);
        if (gp.use_submoe) {
            gp.group_ids = ggml_new_tensor_1d(pctx, GGML_TYPE_I32, hp.n_expert);
            static_i32s.push_back({ gp.group_ids, hp.group_ids });

            pm.alpha_slot = params.size();
            gp.shared_alpha = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, 1, hp.n_expert);
            add_param(gp.shared_alpha, hp.shared_alpha, true);

            const int64_t K  = hp.n_groups;
            const int64_t rs = hp.rank_shared();
            std::vector<float> ub, vb, hb, gb, lb;
            llama_moe_detail::pack_stack_to_host(hp.shared_paths, ub, vb, hb, gb, lb);
            pm.shared_slot_base = params.size();
            gp.shared_path.u = ggml_new_tensor_3d(pctx, GGML_TYPE_F32, rs, hp.d_out, K);
            gp.shared_path.v = ggml_new_tensor_3d(pctx, GGML_TYPE_F32, rs, hp.d_in,  K);
            gp.shared_path.h = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, hp.d_out, K);
            gp.shared_path.g = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, hp.d_in,  K);
            gp.shared_path.l = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, rs,       K);
            add_param(gp.shared_path.u, std::move(ub), false);
            add_param(gp.shared_path.v, std::move(vb), false);
            add_param(gp.shared_path.h, std::move(hb), true);
            add_param(gp.shared_path.g, std::move(gb), true);
            add_param(gp.shared_path.l, std::move(lb), true);
        }

        const int64_t n_paths = hp.n_expert_paths();
        const int64_t re      = hp.rank_expert();
        for (int64_t e = 0; e < hp.n_expert; ++e) {
            GGML_ASSERT((int64_t) hp.expert_paths[(size_t) e].size() == n_paths);
            for (int64_t pi = 0; pi < n_paths; ++pi) {
                GGML_ASSERT(hp.expert_paths[(size_t) e][(size_t) pi].r == re);
            }
        }
        gp.expert_paths.resize((size_t) n_paths);
        for (int64_t pi = 0; pi < n_paths; ++pi) {
            std::vector<llama_lb_path_host> slice((size_t) hp.n_expert);
            for (int64_t e = 0; e < hp.n_expert; ++e) slice[(size_t) e] = hp.expert_paths[(size_t) e][(size_t) pi];
            std::vector<float> ub, vb, hb, gb, lb;
            llama_moe_detail::pack_stack_to_host(slice, ub, vb, hb, gb, lb);
            pm.expert_slot_bases.push_back(params.size());
            auto & sp = gp.expert_paths[(size_t) pi];
            sp.u = ggml_new_tensor_3d(pctx, GGML_TYPE_F32, re, hp.d_out, hp.n_expert);
            sp.v = ggml_new_tensor_3d(pctx, GGML_TYPE_F32, re, hp.d_in,  hp.n_expert);
            sp.h = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, hp.d_out, hp.n_expert);
            sp.g = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, hp.d_in,  hp.n_expert);
            sp.l = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, re,       hp.n_expert);
            add_param(sp.u, std::move(ub), false);
            add_param(sp.v, std::move(vb), false);
            add_param(sp.h, std::move(hb), true);
            add_param(sp.g, std::move(gb), true);
            add_param(sp.l, std::move(lb), true);
        }
        pmaps.push_back(std::move(pm));
    };

    bind_proj(layer.gate_proj, g_layer.gate_proj);
    bind_proj(layer.up_proj,   g_layer.up_proj);
    bind_proj(layer.down_proj, g_layer.down_proj);

    ggml_backend_buffer_t pbuf = ggml_backend_alloc_ctx_tensors(pctx, be);
    if (!pbuf) {
        ggml_free(pctx);
        if (cpu) ggml_backend_free(cpu);
        if (owns_be) ggml_backend_free(be);
        throw std::runtime_error("llama_lb_moe_stage1_step: failed to allocate parameter buffer");
    }
    for (const auto & kv : static_i32s) {
        ggml_backend_tensor_set(kv.first, kv.second.data(), 0, kv.second.size() * sizeof(int32_t));
    }
    for (const auto & slot : params) {
        ggml_backend_tensor_set(slot.tensor, slot.host.data(), 0, slot.host.size() * sizeof(float));
    }

    // Precompute denominators for numerically stable RelMSE losses.
    double y_norm2 = 0.0, s_norm2 = 0.0;
    for (float v : y_target_routed) y_norm2 += (double) v * (double) v;
    for (float v : dn_target_slots) s_norm2 += (double) v * (double) v;
    const float inv_y_norm2 = (float) (1.0 / std::max(y_norm2, 1e-8));
    const float inv_s_norm2 = (float) (1.0 / std::max(s_norm2, 1e-8));

    const float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f;
    const int n_steps = std::max(0, cfg.steps);
    std::vector<float> grad_buf;

    for (int step = 0; step < n_steps; ++step) {
        llama_lb_ste_cfg ste = cfg.ste;
        if (cfg.gsq_anneal) {
            ste.k           = llama_lb_gsq_k_at(step, std::max(1, n_steps), cfg.gsq_k_start, cfg.gsq_k_end);
            ste.noise_scale = llama_lb_gsq_noise_at(step, std::max(1, n_steps), cfg.gsq_noise_start);
        }
        ste.seed = cfg.ste.seed + (uint32_t) step * 1009u;

        const size_t max_nodes = 4096;
        ggml_context * gctx = ggml_init({ 4096 * ggml_tensor_overhead() + 2 * ggml_graph_overhead_custom(max_nodes, true) + 65536, nullptr, true });

        ggml_tensor * gx      = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, d_model, n_tok);        ggml_set_input(gx);
        ggml_tensor * g_ids   = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, top_k,   n_tok);        ggml_set_input(g_ids);
        ggml_tensor * g_w     = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, top_k,   n_tok);        ggml_set_input(g_w);
        ggml_tensor * g_ytgt  = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, d_model, n_tok);        ggml_set_input(g_ytgt);
        ggml_tensor * g_stgt  = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, d_model, top_k, n_tok); ggml_set_input(g_stgt);

        const auto fwd = llama_lb_moe_forward(gctx, g_layer, gx, g_ids, g_w, ste, (uint32_t) step * 13u);
        ggml_tensor * l_routed = ggml_scale(gctx, ggml_sum(gctx, ggml_sqr(gctx, ggml_sub(gctx, fwd.y_routed, g_ytgt))), inv_y_norm2);
        ggml_tensor * loss     = l_routed;
        if (cfg.anchor_weight > 0.0f) {
            ggml_tensor * l_anchor = ggml_scale(gctx, ggml_sum(gctx, ggml_sqr(gctx, ggml_sub(gctx, fwd.expert_slots, g_stgt))), inv_s_norm2);
            loss = ggml_add(gctx, l_routed, ggml_scale(gctx, l_anchor, cfg.anchor_weight));
        }
        ggml_set_output(loss);
        ggml_set_loss(loss);

        ggml_cgraph * gf = ggml_new_graph_custom(gctx, max_nodes, true);
        ggml_build_forward_expand(gf, loss);
        ggml_cgraph * gb = ggml_graph_dup(gctx, gf, false);
        ggml_build_backward_expand(gctx, gb, nullptr, GGML_TYPE_F32, nullptr);

        ggml_backend_sched_t sched = ggml_backend_sched_new(bks.data(), nullptr, (int) bks.size(), max_nodes, false, false);
        if (!ggml_backend_sched_alloc_graph(sched, gb)) {
            ggml_backend_sched_free(sched);
            ggml_free(gctx);
            ggml_backend_buffer_free(pbuf);
            ggml_free(pctx);
            if (cpu) ggml_backend_free(cpu);
            if (owns_be) ggml_backend_free(be);
            throw std::runtime_error("llama_lb_moe_stage1_step: graph alloc failed");
        }

        ggml_backend_tensor_set(gx,     X_student,              0, x_sz * sizeof(float));
        ggml_backend_tensor_set(g_ids,  route_s.topk_ids.data(), 0, route_s.topk_ids.size() * sizeof(int32_t));
        ggml_backend_tensor_set(g_w,    route_s.topk_w.data(),   0, route_s.topk_w.size()   * sizeof(float));
        ggml_backend_tensor_set(g_ytgt, y_target_routed.data(),  0, y_target_routed.size()  * sizeof(float));
        ggml_backend_tensor_set(g_stgt, dn_target_slots.data(),  0, dn_target_slots.size()  * sizeof(float));
        const float one = 1.0f;
        ggml_backend_tensor_set(ggml_graph_get_grad(gb, loss), &one, 0, sizeof(float));

        const ggml_status st = ggml_backend_sched_graph_compute(sched, gb);
        if (st != GGML_STATUS_SUCCESS) {
            ggml_backend_sched_free(sched);
            ggml_free(gctx);
            ggml_backend_buffer_free(pbuf);
            ggml_free(pctx);
            if (cpu) ggml_backend_free(cpu);
            if (owns_be) ggml_backend_free(be);
            throw std::runtime_error("llama_lb_moe_stage1_step: graph compute failed");
        }

        float loss_val = 0.0f;
        ggml_backend_tensor_get(loss, &loss_val, 0, sizeof(float));
        if (step == 0) res.loss_first = (double) loss_val;
        res.loss_last = (double) loss_val;

        // AdamW parameter update with cosine schedule + linear warmup.
        const float lr_lat = llama_lb_lr_at(step, std::max(1, n_steps), cfg.lr,       cfg.warmup_frac);
        const float lr_sc  = llama_lb_lr_at(step, std::max(1, n_steps), cfg.scale_lr, cfg.warmup_frac);
        const float bc1    = 1.0f - std::pow(beta1, (float) (step + 1));
        const float bc2    = 1.0f - std::pow(beta2, (float) (step + 1));

        for (auto & slot : params) {
            ggml_tensor * g = ggml_graph_get_grad(gb, slot.tensor);
            if (!g) continue;
            const size_t n = slot.host.size();
            grad_buf.resize(n);
            ggml_backend_tensor_get(g, grad_buf.data(), 0, n * sizeof(float));
            const float lr_now = slot.is_scale ? lr_sc : lr_lat;
            for (size_t i = 0; i < n; ++i) {
                const float gi = grad_buf[i];
                if (!std::isfinite(gi)) continue;
                slot.m[i] = beta1 * slot.m[i] + (1.0f - beta1) * gi;
                slot.v[i] = beta2 * slot.v[i] + (1.0f - beta2) * gi * gi;
                const float mh = slot.m[i] / bc1;
                const float vh = slot.v[i] / bc2;
                if (cfg.weight_decay > 0.0f) {
                    slot.host[i] *= (1.0f - lr_now * cfg.weight_decay);
                }
                slot.host[i] -= lr_now * mh / (std::sqrt(vh) + eps);
            }
            ggml_backend_tensor_set(slot.tensor, slot.host.data(), 0, n * sizeof(float));
        }

        ggml_backend_sched_free(sched);
        ggml_free(gctx);
    }

    // 5. Write trained parameters back to `layer`.
    for (const auto & pm : pmaps) {
        auto & hp = *pm.host_proj;
        if (hp.n_groups > 0) {
            hp.shared_alpha = params[pm.alpha_slot].host;
            llama_moe_detail::unpack_host_to_stack(
                params[pm.shared_slot_base + 0].host,
                params[pm.shared_slot_base + 1].host,
                params[pm.shared_slot_base + 2].host,
                params[pm.shared_slot_base + 3].host,
                params[pm.shared_slot_base + 4].host,
                hp.shared_paths);
        }
        for (size_t pi = 0; pi < pm.expert_slot_bases.size(); ++pi) {
            const size_t b = pm.expert_slot_bases[pi];
            std::vector<llama_lb_path_host> slice((size_t) hp.n_expert);
            for (int64_t e = 0; e < hp.n_expert; ++e) slice[(size_t) e] = hp.expert_paths[(size_t) e][pi];
            llama_moe_detail::unpack_host_to_stack(
                params[b + 0].host, params[b + 1].host, params[b + 2].host, params[b + 3].host, params[b + 4].host,
                slice);
            for (int64_t e = 0; e < hp.n_expert; ++e) hp.expert_paths[(size_t) e][pi] = std::move(slice[(size_t) e]);
        }
    }

    ggml_backend_buffer_free(pbuf);
    ggml_free(pctx);
    if (cpu) ggml_backend_free(cpu);
    if (owns_be) ggml_backend_free(be);

    // 6. Pack trained layer into actual 1-bit + F16-scale weights and advance X_student through them!
    res.packed_layer = layer.pack();
    std::vector<float> y_pk1, slots_pk1;
    res.packed_layer.eval_routed(X_student, route_s.topk_ids.data(), route_s.topk_w.data(), n_tok, y_pk1, &slots_pk1);
    res.rel_mse_after    = llama_moe_detail::rel_mse_vec(y_pk1, y_target_routed);
    res.anchor_mse_after = llama_moe_detail::rel_mse_vec(slots_pk1, dn_target_slots);
    res.cos_after        = llama_moe_detail::cosine_vec(y_pk1, y_target_routed);
    for (size_t i = 0; i < x_sz; ++i) {
        res.X_student_next[i] = (cfg.residual_connection ? X_student[i] : 0.0f) + y_pk1[i] + ys_shared[i];
    }
    res.cum_rel_err_after = std::sqrt(llama_moe_detail::rel_mse_vec(res.X_student_next, res.X_teacher_next));
    return res;
}
