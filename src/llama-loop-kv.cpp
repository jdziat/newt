#include "llama-loop-kv.h"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>

namespace {

static inline uint32_t sanitize_group_size(uint32_t g) {
    if (g < 4u) {
        return 4u;
    }
    return (g + 3u) & ~3u;
}

static inline size_t residual_group_bytes(size_t m) {
    return 2u * sizeof(uint16_t) + (m + 3u) / 4u;
}

static inline void encode_residual_group_f32(
        const float * delta,
        size_t        m,
        uint8_t *     out_grp) {
    float dmin = delta[0];
    float dmax = delta[0];
    for (size_t i = 1; i < m; ++i) {
        const float v = delta[i];
        if (v < dmin) dmin = v;
        if (v > dmax) dmax = v;
    }

    const float range   = dmax - dmin;
    const float scale   = (range > 1e-12f) ? (range / 3.0f) : 0.0f;
    const ggml_fp16_t scale_h = ggml_fp32_to_fp16(scale);
    const ggml_fp16_t min_h   = ggml_fp32_to_fp16(dmin);

    std::memcpy(out_grp + 0, &scale_h, sizeof(uint16_t));
    std::memcpy(out_grp + 2, &min_h,   sizeof(uint16_t));

    const float s_q   = ggml_fp16_to_fp32(scale_h);
    const float mn_q  = ggml_fp16_to_fp32(min_h);
    const float inv_s = (s_q > 1e-12f) ? (1.0f / s_q) : 0.0f;

    uint8_t * codes = out_grp + 4;
    const size_t n_code_bytes = (m + 3u) / 4u;
    std::memset(codes, 0, n_code_bytes);

    for (size_t i = 0; i < m; ++i) {
        int q = 0;
        if (inv_s > 0.0f) {
            const float u = (delta[i] - mn_q) * inv_s;
            q = (int) std::lrintf(u);
            if (q < 0) q = 0;
            if (q > 3) q = 3;
        }
        codes[i >> 2] |= (uint8_t) ((uint32_t) q << ((i & 3u) * 2u));
    }
}

static inline void decode_residual_group_f32(
        const float *   anchor,
        const uint8_t * in_grp,
        size_t          m,
        float *         dst) {
    ggml_fp16_t scale_h = 0;
    ggml_fp16_t min_h   = 0;
    std::memcpy(&scale_h, in_grp + 0, sizeof(uint16_t));
    std::memcpy(&min_h,   in_grp + 2, sizeof(uint16_t));

    const float s_q  = ggml_fp16_to_fp32(scale_h);
    const float mn_q = ggml_fp16_to_fp32(min_h);
    const uint8_t * codes = in_grp + 4;

    size_t i = 0;
    for (; i + 3u < m; i += 4u) {
        const uint8_t byte = codes[i >> 2];
        dst[i + 0] = anchor[i + 0] + mn_q + s_q * (float) ((byte >> 0) & 0x3u);
        dst[i + 1] = anchor[i + 1] + mn_q + s_q * (float) ((byte >> 2) & 0x3u);
        dst[i + 2] = anchor[i + 2] + mn_q + s_q * (float) ((byte >> 4) & 0x3u);
        dst[i + 3] = anchor[i + 3] + mn_q + s_q * (float) ((byte >> 6) & 0x3u);
    }
    for (; i < m; ++i) {
        const uint8_t byte = codes[i >> 2];
        const uint32_t q = ((uint32_t) byte >> ((i & 3u) * 2u)) & 0x3u;
        dst[i] = anchor[i] + mn_q + s_q * (float) q;
    }
}

static inline void pack_vq_codes(
        const uint8_t * codes,
        size_t          n_vecs,
        uint32_t        bits_per_code,
        uint8_t *       dst) {
    if (bits_per_code == 8u) {
        std::memcpy(dst, codes, n_vecs);
        return;
    }
    // Tight 6-bit packing (4 codes -> 3 bytes)
    const size_t n_bytes = (n_vecs * 6u + 7u) / 8u;
    std::memset(dst, 0, n_bytes);
    size_t bit_pos = 0;
    for (size_t i = 0; i < n_vecs; ++i) {
        const uint32_t val = (uint32_t) (codes[i] & 0x3Fu);
        const size_t byte_idx = bit_pos >> 3;
        const size_t bit_off  = bit_pos & 7u;
        dst[byte_idx] |= (uint8_t) ((val << bit_off) & 0xFFu);
        if (bit_off > 2u) {
            dst[byte_idx + 1] |= (uint8_t) (val >> (8u - bit_off));
        }
        bit_pos += 6u;
    }
}

static inline void unpack_vq_codes(
        const uint8_t * src,
        size_t          n_vecs,
        uint32_t        bits_per_code,
        uint8_t *       codes) {
    if (bits_per_code == 8u) {
        std::memcpy(codes, src, n_vecs);
        return;
    }
    size_t bit_pos = 0;
    for (size_t i = 0; i < n_vecs; ++i) {
        const size_t byte_idx = bit_pos >> 3;
        const size_t bit_off  = bit_pos & 7u;
        uint32_t val = (uint32_t) src[byte_idx] >> bit_off;
        if (bit_off > 2u) {
            val |= (uint32_t) src[byte_idx + 1] << (8u - bit_off);
        }
        codes[i] = (uint8_t) (val & 0x3Fu);
        bit_pos += 6u;
    }
}

static inline void extract_token_vq_vec(
        const float * multi_pass_kv,
        size_t        tok,
        size_t        vec_idx,
        uint32_t      n_passes,
        uint32_t      group_channels,
        size_t        n_embd_kv,
        float *       out_vec) {
    const size_t c0 = vec_idx * (size_t) group_channels;
    for (uint32_t p = 0; p < n_passes; ++p) {
        const float * row = multi_pass_kv + ((tok * (size_t) n_passes + (size_t) p) * n_embd_kv);
        float * dst = out_vec + (size_t) p * (size_t) group_channels;
        for (uint32_t j = 0; j < group_channels; ++j) {
            const size_t c = c0 + (size_t) j;
            dst[j] = (c < n_embd_kv) ? row[c] : 0.0f;
        }
    }
}

} // namespace

// =================================================================================================
// Metrics
// =================================================================================================

llama_loop_kv_metrics llama_loop_kv_eval_metrics(
        const float * ref,
        const float * recon,
        size_t        n_elems,
        size_t        compressed_bytes) {
    llama_loop_kv_metrics m;
    m.n_elems                 = n_elems;
    m.compressed_bytes        = compressed_bytes;
    m.uncompressed_fp16_bytes = n_elems * sizeof(uint16_t);
    m.uncompressed_fp32_bytes = n_elems * sizeof(float);

    if (n_elems > 0) {
        m.bpw = (8.0 * (double) compressed_bytes) / (double) n_elems;
    }
    if (compressed_bytes > 0) {
        m.ratio_vs_fp16 = (double) m.uncompressed_fp16_bytes / (double) compressed_bytes;
        m.ratio_vs_fp32 = (double) m.uncompressed_fp32_bytes / (double) compressed_bytes;
    }

    if (!ref || !recon || n_elems == 0) {
        return m;
    }

    double sum_err2 = 0.0;
    double sum_ref2 = 0.0;
    double sum_rec2 = 0.0;
    double sum_dot  = 0.0;
    for (size_t i = 0; i < n_elems; ++i) {
        const double r = (double) ref[i];
        const double q = (double) recon[i];
        const double d = q - r;
        sum_err2 += d * d;
        sum_ref2 += r * r;
        sum_rec2 += q * q;
        sum_dot  += r * q;
    }

    m.mse = sum_err2 / (double) n_elems;
    if (sum_err2 <= 1e-30) {
        m.snr_db = 120.0;
    } else if (sum_ref2 > 1e-30) {
        m.snr_db = 10.0 * std::log10(sum_ref2 / sum_err2);
    } else {
        m.snr_db = 0.0;
    }

    const double denom = std::sqrt(sum_ref2 * sum_rec2);
    m.cosine_sim = (denom > 1e-30) ? (sum_dot / denom) : 1.0;
    return m;
}

// =================================================================================================
// 1. ResidualQuant
// =================================================================================================

llama_loop_kv_residual_quant::llama_loop_kv_residual_quant(uint32_t group_size)
    : group_size_(sanitize_group_size(group_size)) {}

size_t llama_loop_kv_residual_quant::encoded_bytes(size_t n_embd_kv) const {
    if (n_embd_kv == 0) {
        return 0;
    }
    const size_t G = (size_t) group_size_;
    const size_t n_full = n_embd_kv / G;
    const size_t rem    = n_embd_kv % G;
    size_t total = n_full * residual_group_bytes(G);
    if (rem > 0) {
        total += residual_group_bytes(rem);
    }
    return total;
}

double llama_loop_kv_residual_quant::effective_bpw(size_t n_embd_kv) const {
    if (n_embd_kv == 0) {
        return 0.0;
    }
    return (8.0 * (double) encoded_bytes(n_embd_kv)) / (double) n_embd_kv;
}

double llama_loop_kv_residual_quant::multipass_ratio_vs_fp32(size_t n_embd_kv, uint32_t n_passes) const {
    if (n_embd_kv == 0 || n_passes == 0) {
        return 0.0;
    }
    const double uncomp = (double) n_passes * (double) n_embd_kv * (double) sizeof(float);
    const double anchor = (double) n_embd_kv * (double) sizeof(uint16_t);
    const double resid  = (double) (n_passes > 1u ? (n_passes - 1u) : 0u) * (double) encoded_bytes(n_embd_kv);
    return uncomp / (anchor + resid);
}

double llama_loop_kv_residual_quant::multipass_ratio_vs_fp16(size_t n_embd_kv, uint32_t n_passes) const {
    if (n_embd_kv == 0 || n_passes == 0) {
        return 0.0;
    }
    const double uncomp = (double) n_passes * (double) n_embd_kv * (double) sizeof(uint16_t);
    const double anchor = (double) n_embd_kv * (double) sizeof(uint16_t);
    const double resid  = (double) (n_passes > 1u ? (n_passes - 1u) : 0u) * (double) encoded_bytes(n_embd_kv);
    return uncomp / (anchor + resid);
}

size_t llama_loop_kv_residual_quant::encode(
        const float * anchor,
        const float * target,
        size_t        n_embd_kv,
        uint8_t *     dst,
        size_t        dst_cap) const {
    if (!anchor || !target || !dst || n_embd_kv == 0) {
        return 0;
    }
    const size_t req = encoded_bytes(n_embd_kv);
    if (dst_cap < req) {
        return 0;
    }

    const size_t G = (size_t) group_size_;
    std::vector<float> delta_buf(G);
    size_t out_off = 0;

    for (size_t off = 0; off < n_embd_kv; off += G) {
        const size_t m = std::min(G, n_embd_kv - off);
        for (size_t i = 0; i < m; ++i) {
            delta_buf[i] = target[off + i] - anchor[off + i];
        }
        encode_residual_group_f32(delta_buf.data(), m, dst + out_off);
        out_off += residual_group_bytes(m);
    }
    return out_off;
}

bool llama_loop_kv_residual_quant::decode(
        const float *   anchor,
        const uint8_t * src,
        size_t          src_bytes,
        size_t          n_embd_kv,
        float *         dst) const {
    if (!anchor || !src || !dst || n_embd_kv == 0) {
        return false;
    }
    if (src_bytes < encoded_bytes(n_embd_kv)) {
        return false;
    }

    const size_t G = (size_t) group_size_;
    size_t in_off = 0;
    for (size_t off = 0; off < n_embd_kv; off += G) {
        const size_t m = std::min(G, n_embd_kv - off);
        decode_residual_group_f32(anchor + off, src + in_off, m, dst + off);
        in_off += residual_group_bytes(m);
    }
    return true;
}

size_t llama_loop_kv_residual_quant::encode_f16(
        const ggml_fp16_t * anchor,
        const ggml_fp16_t * target,
        size_t              n_embd_kv,
        uint8_t *           dst,
        size_t              dst_cap) const {
    if (!anchor || !target || !dst || n_embd_kv == 0) {
        return 0;
    }
    const size_t req = encoded_bytes(n_embd_kv);
    if (dst_cap < req) {
        return 0;
    }

    const size_t G = (size_t) group_size_;
    std::vector<float> delta_buf(G);
    size_t out_off = 0;

    for (size_t off = 0; off < n_embd_kv; off += G) {
        const size_t m = std::min(G, n_embd_kv - off);
        for (size_t i = 0; i < m; ++i) {
            delta_buf[i] = ggml_fp16_to_fp32(target[off + i]) - ggml_fp16_to_fp32(anchor[off + i]);
        }
        encode_residual_group_f32(delta_buf.data(), m, dst + out_off);
        out_off += residual_group_bytes(m);
    }
    return out_off;
}

bool llama_loop_kv_residual_quant::decode_f16(
        const ggml_fp16_t * anchor,
        const uint8_t *     src,
        size_t              src_bytes,
        size_t              n_embd_kv,
        ggml_fp16_t *       dst) const {
    if (!anchor || !src || !dst || n_embd_kv == 0) {
        return false;
    }
    if (src_bytes < encoded_bytes(n_embd_kv)) {
        return false;
    }

    const size_t G = (size_t) group_size_;
    std::vector<float> a_buf(G);
    std::vector<float> out_buf(G);
    size_t in_off = 0;

    for (size_t off = 0; off < n_embd_kv; off += G) {
        const size_t m = std::min(G, n_embd_kv - off);
        for (size_t i = 0; i < m; ++i) {
            a_buf[i] = ggml_fp16_to_fp32(anchor[off + i]);
        }
        decode_residual_group_f32(a_buf.data(), src + in_off, m, out_buf.data());
        for (size_t i = 0; i < m; ++i) {
            dst[off + i] = ggml_fp32_to_fp16(out_buf[i]);
        }
        in_off += residual_group_bytes(m);
    }
    return true;
}

size_t llama_loop_kv_residual_quant::encode_batch(
        const float * anchors,
        const float * targets,
        size_t        n_tokens,
        size_t        n_embd_kv,
        uint8_t *     dst,
        size_t        dst_cap) const {
    if (!anchors || !targets || !dst || n_tokens == 0 || n_embd_kv == 0) {
        return 0;
    }
    const size_t per_tok = encoded_bytes(n_embd_kv);
    if (dst_cap < n_tokens * per_tok) {
        return 0;
    }
    for (size_t t = 0; t < n_tokens; ++t) {
        const size_t wrote = encode(
                anchors + t * n_embd_kv,
                targets + t * n_embd_kv,
                n_embd_kv,
                dst + t * per_tok,
                per_tok);
        if (wrote != per_tok) {
            return 0;
        }
    }
    return n_tokens * per_tok;
}

bool llama_loop_kv_residual_quant::decode_batch(
        const float *   anchors,
        const uint8_t * src,
        size_t          src_bytes,
        size_t          n_tokens,
        size_t          n_embd_kv,
        float *         dst) const {
    if (!anchors || !src || !dst || n_tokens == 0 || n_embd_kv == 0) {
        return false;
    }
    const size_t per_tok = encoded_bytes(n_embd_kv);
    if (src_bytes < n_tokens * per_tok) {
        return false;
    }
    for (size_t t = 0; t < n_tokens; ++t) {
        if (!decode(
                anchors + t * n_embd_kv,
                src + t * per_tok,
                per_tok,
                n_embd_kv,
                dst + t * n_embd_kv)) {
            return false;
        }
    }
    return true;
}

size_t llama_loop_kv_residual_quant::encode_batch_f16(
        const ggml_fp16_t * anchors,
        const ggml_fp16_t * targets,
        size_t              n_tokens,
        size_t              n_embd_kv,
        uint8_t *           dst,
        size_t              dst_cap) const {
    if (!anchors || !targets || !dst || n_tokens == 0 || n_embd_kv == 0) {
        return 0;
    }
    const size_t per_tok = encoded_bytes(n_embd_kv);
    if (dst_cap < n_tokens * per_tok) {
        return 0;
    }
    for (size_t t = 0; t < n_tokens; ++t) {
        const size_t wrote = encode_f16(
                anchors + t * n_embd_kv,
                targets + t * n_embd_kv,
                n_embd_kv,
                dst + t * per_tok,
                per_tok);
        if (wrote != per_tok) {
            return 0;
        }
    }
    return n_tokens * per_tok;
}

bool llama_loop_kv_residual_quant::decode_batch_f16(
        const ggml_fp16_t * anchors,
        const uint8_t *     src,
        size_t              src_bytes,
        size_t              n_tokens,
        size_t              n_embd_kv,
        ggml_fp16_t *       dst) const {
    if (!anchors || !src || !dst || n_tokens == 0 || n_embd_kv == 0) {
        return false;
    }
    const size_t per_tok = encoded_bytes(n_embd_kv);
    if (src_bytes < n_tokens * per_tok) {
        return false;
    }
    for (size_t t = 0; t < n_tokens; ++t) {
        if (!decode_f16(
                anchors + t * n_embd_kv,
                src + t * per_tok,
                per_tok,
                n_embd_kv,
                dst + t * n_embd_kv)) {
            return false;
        }
    }
    return true;
}

llama_loop_kv_metrics llama_loop_kv_residual_quant::measure(
        const float * anchors,
        const float * targets,
        size_t        n_tokens,
        size_t        n_embd_kv) const {
    const size_t per_tok = encoded_bytes(n_embd_kv);
    std::vector<uint8_t> buf(n_tokens * per_tok);
    std::vector<float>   rec(n_tokens * n_embd_kv);
    const size_t wrote = encode_batch(anchors, targets, n_tokens, n_embd_kv, buf.data(), buf.size());
    if (wrote == 0 || !decode_batch(anchors, buf.data(), wrote, n_tokens, n_embd_kv, rec.data())) {
        return {};
    }
    return llama_loop_kv_eval_metrics(targets, rec.data(), n_tokens * n_embd_kv, wrote);
}

// =================================================================================================
// 2. LoopVQ
// =================================================================================================

llama_loop_kv_vq::llama_loop_kv_vq(const llama_loop_kv_vq_config & cfg) : cfg_(cfg) {
    if (cfg_.n_passes == 0)       cfg_.n_passes = 3;
    if (cfg_.group_channels == 0) cfg_.group_channels = 4;
    if (cfg_.codebook_size < 2)   cfg_.codebook_size = 2;
    if (cfg_.codebook_size > 256) cfg_.codebook_size = 256;
    if (cfg_.block_vecs == 0)     cfg_.block_vecs = 32;
    if (cfg_.kmeans_iters == 0)   cfg_.kmeans_iters = 1;
}

bool llama_loop_kv_vq::set_codebook(const float * centroids, size_t n_centroids, size_t d_vec) {
    if (!centroids || n_centroids != (size_t) cfg_.codebook_size || d_vec != (size_t) vec_dim()) {
        return false;
    }
    codebook_.assign(centroids, centroids + n_centroids * d_vec);
    return true;
}

size_t llama_loop_kv_vq::encoded_bytes_per_token(size_t n_embd_kv) const {
    if (n_embd_kv == 0) {
        return 0;
    }
    const size_t C = (size_t) cfg_.group_channels;
    const size_t n_vecs = (n_embd_kv + C - 1u) / C;
    const size_t n_blocks = (n_vecs + (size_t) cfg_.block_vecs - 1u) / (size_t) cfg_.block_vecs;
    const size_t scale_bytes = n_blocks * sizeof(uint16_t);
    const size_t sign_bytes = (n_vecs + 7u) / 8u;
    const size_t code_bytes = (bits_per_code() == 8u) ? n_vecs : ((n_vecs * 6u + 7u) / 8u);
    return scale_bytes + sign_bytes + code_bytes;
}

double llama_loop_kv_vq::effective_bpw(size_t n_embd_kv) const {
    const size_t total_elems = (size_t) cfg_.n_passes * n_embd_kv;
    if (total_elems == 0) {
        return 0.0;
    }
    return (8.0 * (double) encoded_bytes_per_token(n_embd_kv)) / (double) total_elems;
}

bool llama_loop_kv_vq::fit_codebook(
        const float * samples,
        size_t        n_tokens,
        size_t        n_embd_kv) {
    if (!samples || n_tokens == 0 || n_embd_kv == 0) {
        return false;
    }
    const size_t C      = (size_t) cfg_.group_channels;
    const size_t P      = (size_t) cfg_.n_passes;
    const size_t d_vec  = C * P;
    const size_t n_vecs = (n_embd_kv + C - 1u) / C;
    const size_t B      = (size_t) cfg_.block_vecs;
    const size_t K      = (size_t) cfg_.codebook_size;
    const size_t total_vecs = n_tokens * n_vecs;

    // Extract block-normalized training vectors folded into the canonical half-space (antipodal VQ)
    std::vector<float> norm_vecs(total_vecs * d_vec, 0.0f);
    std::vector<float> tmp_vec(d_vec, 0.0f);

    for (size_t t = 0; t < n_tokens; ++t) {
        for (size_t v0 = 0; v0 < n_vecs; v0 += B) {
            const size_t v1 = std::min(n_vecs, v0 + B);
            double sq_sum = 0.0;
            size_t count = 0;
            for (size_t v = v0; v < v1; ++v) {
                extract_token_vq_vec(samples, t, v, cfg_.n_passes, cfg_.group_channels, n_embd_kv, tmp_vec.data());
                float * dst = norm_vecs.data() + (t * n_vecs + v) * d_vec;
                for (size_t d = 0; d < d_vec; ++d) {
                    dst[d] = tmp_vec[d];
                    sq_sum += (double) tmp_vec[d] * (double) tmp_vec[d];
                    ++count;
                }
            }
            const float rms = (count > 0) ? (float) std::sqrt(sq_sum / (double) count) : 1.0f;
            const ggml_fp16_t s_h = ggml_fp32_to_fp16(std::max(rms, 1e-6f));
            const float s_q = std::max(ggml_fp16_to_fp32(s_h), 1e-6f);
            const float inv_s = 1.0f / s_q;
            for (size_t v = v0; v < v1; ++v) {
                float * dst = norm_vecs.data() + (t * n_vecs + v) * d_vec;
                float ssum = 0.0f;
                for (size_t d = 0; d < d_vec; ++d) {
                    dst[d] *= inv_s;
                    ssum += dst[d];
                }
                if (ssum < 0.0f) {
                    for (size_t d = 0; d < d_vec; ++d) {
                        dst[d] = -dst[d];
                    }
                }
            }
        }
    }

    // Antipodal distance: min(||a - b||^2, ||a + b||^2) with sign alignment
    auto antipodal_dist2 = [d_vec](const float * a, const float * b, float & out_sign) -> float {
        float dp = 0.0f;
        float dm = 0.0f;
        for (size_t d = 0; d < d_vec; ++d) {
            const float diff_p = a[d] - b[d];
            const float diff_m = a[d] + b[d];
            dp += diff_p * diff_p;
            dm += diff_m * diff_m;
        }
        if (dm < dp) {
            out_sign = -1.0f;
            return dm;
        }
        out_sign = 1.0f;
        return dp;
    };

    // K-means++ initialization (deterministic, antipodal metric)
    codebook_.assign(K * d_vec, 0.0f);
    std::mt19937 rng(cfg_.seed);
    std::vector<float> min_dist2(total_vecs, std::numeric_limits<float>::max());

    const size_t first_idx = (size_t) (rng() % total_vecs);
    std::memcpy(codebook_.data(), norm_vecs.data() + first_idx * d_vec, d_vec * sizeof(float));

    for (size_t k = 1; k < K; ++k) {
        const float * prev_c = codebook_.data() + (k - 1u) * d_vec;
        double dist_sum = 0.0;
        for (size_t i = 0; i < total_vecs; ++i) {
            float sgn = 1.0f;
            const float d2 = antipodal_dist2(norm_vecs.data() + i * d_vec, prev_c, sgn);
            if (d2 < min_dist2[i]) {
                min_dist2[i] = d2;
            }
            dist_sum += (double) min_dist2[i];
        }

        size_t chosen = k % total_vecs;
        if (dist_sum > 1e-18) {
            std::uniform_real_distribution<double> udist(0.0, dist_sum);
            const double target = udist(rng);
            double acc = 0.0;
            for (size_t i = 0; i < total_vecs; ++i) {
                acc += (double) min_dist2[i];
                if (acc >= target) {
                    chosen = i;
                    break;
                }
            }
        }
        std::memcpy(codebook_.data() + k * d_vec, norm_vecs.data() + chosen * d_vec, d_vec * sizeof(float));
    }

    // Lloyd's antipodal k-means refinement (doubles effective codebook via 1-bit sign folding)
    std::vector<uint32_t> assign(total_vecs, 0);
    std::vector<float>    err2(total_vecs, 0.0f);
    std::vector<double>   sums(K * d_vec, 0.0);
    std::vector<size_t>   counts(K, 0);

    for (uint32_t iter = 0; iter < cfg_.kmeans_iters; ++iter) {
        std::fill(sums.begin(), sums.end(), 0.0);
        std::fill(counts.begin(), counts.end(), 0);

        for (size_t i = 0; i < total_vecs; ++i) {
            const float * vi = norm_vecs.data() + i * d_vec;
            uint32_t best_k = 0;
            float best_sgn = 1.0f;
            float best_d2 = antipodal_dist2(vi, codebook_.data(), best_sgn);
            for (size_t k = 1; k < K; ++k) {
                float sgn = 1.0f;
                const float d2 = antipodal_dist2(vi, codebook_.data() + k * d_vec, sgn);
                if (d2 < best_d2) {
                    best_d2  = d2;
                    best_k   = (uint32_t) k;
                    best_sgn = sgn;
                }
            }
            assign[i] = best_k;
            err2[i]   = best_d2;
            counts[best_k] += 1;
            double * sk = sums.data() + (size_t) best_k * d_vec;
            const double dsgn = (double) best_sgn;
            for (size_t d = 0; d < d_vec; ++d) {
                sk[d] += dsgn * (double) vi[d];
            }
        }

        for (size_t k = 0; k < K; ++k) {
            if (counts[k] > 0) {
                const double inv_c = 1.0 / (double) counts[k];
                const double * sk = sums.data() + k * d_vec;
                float * ck = codebook_.data() + k * d_vec;
                for (size_t d = 0; d < d_vec; ++d) {
                    ck[d] = (float) (sk[d] * inv_c);
                }
            } else {
                // Re-seed empty cluster at highest-error sample
                size_t worst_i = 0;
                float worst_e = -1.0f;
                for (size_t i = 0; i < total_vecs; ++i) {
                    if (err2[i] > worst_e) {
                        worst_e = err2[i];
                        worst_i = i;
                    }
                }
                std::memcpy(codebook_.data() + k * d_vec, norm_vecs.data() + worst_i * d_vec, d_vec * sizeof(float));
                err2[worst_i] = 0.0f;
            }
        }
    }

    return true;
}

size_t llama_loop_kv_vq::encode(
        const float * multi_pass_kv,
        size_t        n_tokens,
        size_t        n_embd_kv,
        uint8_t *     dst,
        size_t        dst_cap) const {
    if (!is_fitted() || !multi_pass_kv || !dst || n_tokens == 0 || n_embd_kv == 0) {
        return 0;
    }
    const size_t per_tok = encoded_bytes_per_token(n_embd_kv);
    if (dst_cap < n_tokens * per_tok) {
        return 0;
    }

    const size_t C          = (size_t) cfg_.group_channels;
    const size_t P          = (size_t) cfg_.n_passes;
    const size_t d_vec      = C * P;
    const size_t n_vecs     = (n_embd_kv + C - 1u) / C;
    const size_t B          = (size_t) cfg_.block_vecs;
    const size_t n_blocks   = (n_vecs + B - 1u) / B;
    const size_t sign_bytes = (n_vecs + 7u) / 8u;
    const size_t K          = (size_t) cfg_.codebook_size;

    std::vector<float>   blk_vecs(B * d_vec, 0.0f);
    std::vector<uint8_t> tok_codes(n_vecs, 0u);

    for (size_t t = 0; t < n_tokens; ++t) {
        uint8_t * tok_out   = dst + t * per_tok;
        uint8_t * scale_out = tok_out;
        uint8_t * sign_out  = tok_out + n_blocks * sizeof(uint16_t);
        uint8_t * code_out  = sign_out + sign_bytes;
        std::memset(sign_out, 0, sign_bytes);

        for (size_t blk = 0; blk < n_blocks; ++blk) {
            const size_t v0 = blk * B;
            const size_t v1 = std::min(n_vecs, v0 + B);
            const size_t m  = v1 - v0;

            double sq_sum = 0.0;
            for (size_t j = 0; j < m; ++j) {
                float * vj = blk_vecs.data() + j * d_vec;
                extract_token_vq_vec(multi_pass_kv, t, v0 + j, cfg_.n_passes, cfg_.group_channels, n_embd_kv, vj);
                for (size_t d = 0; d < d_vec; ++d) {
                    sq_sum += (double) vj[d] * (double) vj[d];
                }
            }
            const float rms = (m > 0) ? (float) std::sqrt(sq_sum / (double) (m * d_vec)) : 1.0f;
            const ggml_fp16_t s_h = ggml_fp32_to_fp16(std::max(rms, 1e-6f));
            std::memcpy(scale_out + blk * sizeof(uint16_t), &s_h, sizeof(uint16_t));

            const float s_q = std::max(ggml_fp16_to_fp32(s_h), 1e-6f);
            const float inv_s = 1.0f / s_q;

            for (size_t j = 0; j < m; ++j) {
                float * vj = blk_vecs.data() + j * d_vec;
                for (size_t d = 0; d < d_vec; ++d) {
                    vj[d] *= inv_s;
                }
                uint8_t best_k = 0;
                bool best_neg = false;
                float best_d2 = std::numeric_limits<float>::max();
                for (size_t k = 0; k < K; ++k) {
                    const float * ck = codebook_.data() + k * d_vec;
                    float dp = 0.0f;
                    float dm = 0.0f;
                    for (size_t d = 0; d < d_vec; ++d) {
                        const float diff_p = vj[d] - ck[d];
                        const float diff_m = vj[d] + ck[d];
                        dp += diff_p * diff_p;
                        dm += diff_m * diff_m;
                    }
                    if (dp < best_d2) {
                        best_d2  = dp;
                        best_k   = (uint8_t) k;
                        best_neg = false;
                    }
                    if (dm < best_d2) {
                        best_d2  = dm;
                        best_k   = (uint8_t) k;
                        best_neg = true;
                    }
                }
                const size_t vi = v0 + j;
                tok_codes[vi] = best_k;
                if (best_neg) {
                    sign_out[vi >> 3] |= (uint8_t) (1u << (vi & 7u));
                }
            }
        }

        pack_vq_codes(tok_codes.data(), n_vecs, bits_per_code(), code_out);
    }

    return n_tokens * per_tok;
}

bool llama_loop_kv_vq::decode(
        const uint8_t * src,
        size_t          src_bytes,
        size_t          n_tokens,
        size_t          n_embd_kv,
        float *         dst) const {
    if (!is_fitted() || !src || !dst || n_tokens == 0 || n_embd_kv == 0) {
        return false;
    }
    const size_t per_tok = encoded_bytes_per_token(n_embd_kv);
    if (src_bytes < n_tokens * per_tok) {
        return false;
    }

    const size_t C          = (size_t) cfg_.group_channels;
    const size_t P          = (size_t) cfg_.n_passes;
    const size_t d_vec      = C * P;
    const size_t n_vecs     = (n_embd_kv + C - 1u) / C;
    const size_t B          = (size_t) cfg_.block_vecs;
    const size_t n_blocks   = (n_vecs + B - 1u) / B;
    const size_t sign_bytes = (n_vecs + 7u) / 8u;
    const size_t K          = (size_t) cfg_.codebook_size;

    std::vector<uint8_t> tok_codes(n_vecs, 0u);

    for (size_t t = 0; t < n_tokens; ++t) {
        const uint8_t * tok_in   = src + t * per_tok;
        const uint8_t * scale_in = tok_in;
        const uint8_t * sign_in  = tok_in + n_blocks * sizeof(uint16_t);
        const uint8_t * code_in  = sign_in + sign_bytes;

        unpack_vq_codes(code_in, n_vecs, bits_per_code(), tok_codes.data());

        for (size_t blk = 0; blk < n_blocks; ++blk) {
            ggml_fp16_t s_h = 0;
            std::memcpy(&s_h, scale_in + blk * sizeof(uint16_t), sizeof(uint16_t));
            const float s_q = ggml_fp16_to_fp32(s_h);

            const size_t v0 = blk * B;
            const size_t v1 = std::min(n_vecs, v0 + B);
            for (size_t v = v0; v < v1; ++v) {
                const size_t k = std::min<size_t>((size_t) tok_codes[v], K - 1u);
                const float * ck = codebook_.data() + k * d_vec;
                const bool is_neg = ((sign_in[v >> 3] >> (v & 7u)) & 1u) != 0u;
                const float signed_s = is_neg ? -s_q : s_q;
                const size_t c0 = v * C;

                for (size_t p = 0; p < P; ++p) {
                    float * out_row = dst + ((t * P + p) * n_embd_kv);
                    const float * src_p = ck + p * C;
                    for (size_t j = 0; j < C; ++j) {
                        const size_t c = c0 + j;
                        if (c < n_embd_kv) {
                            out_row[c] = signed_s * src_p[j];
                        }
                    }
                }
            }
        }
    }

    return true;
}

llama_loop_kv_metrics llama_loop_kv_vq::measure(
        const float * multi_pass_kv,
        size_t        n_tokens,
        size_t        n_embd_kv) const {
    const size_t per_tok = encoded_bytes_per_token(n_embd_kv);
    const size_t total_elems = n_tokens * (size_t) cfg_.n_passes * n_embd_kv;
    std::vector<uint8_t> buf(n_tokens * per_tok);
    std::vector<float>   rec(total_elems);
    const size_t wrote = encode(multi_pass_kv, n_tokens, n_embd_kv, buf.data(), buf.size());
    if (wrote == 0 || !decode(buf.data(), wrote, n_tokens, n_embd_kv, rec.data())) {
        return {};
    }
    return llama_loop_kv_eval_metrics(multi_pass_kv, rec.data(), total_elems, wrote);
}
