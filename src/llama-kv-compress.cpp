#include "../include/llama-kv-compress.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace {

inline bool is_power_of_two(int32_t d) {
    return d >= 2 && (d & (d - 1)) == 0;
}

inline uint16_t fp32_to_fp16(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));

    const uint16_t sign = (uint16_t) ((bits >> 16) & 0x8000U);
    const uint32_t exp  = (bits >> 23) & 0xFFU;
    const uint32_t mant = bits & 0x007FFFFFU;

    if (exp == 255U) {
        if (mant == 0U) {
            return (uint16_t) (sign | 0x7C00U);
        }
        return (uint16_t) (sign | 0x7E00U | (uint16_t) (mant >> 13));
    }

    const int32_t new_exp = (int32_t) exp - 127 + 15;
    if (new_exp >= 31) {
        return (uint16_t) (sign | 0x7BFFU);
    }
    if (new_exp <= 0) {
        if (new_exp < -10) {
            return sign;
        }
        const uint32_t full_mant = mant | 0x00800000U;
        const uint32_t shift     = (uint32_t) (14 - new_exp);
        const uint32_t half_lsb  = 1U << (shift - 1U);
        const uint32_t mask      = (1U << shift) - 1U;
        const uint32_t rem       = full_mant & mask;
        uint32_t res = full_mant >> shift;
        if (rem > half_lsb || (rem == half_lsb && (res & 1U))) {
            ++res;
        }
        return (uint16_t) (sign | (uint16_t) res);
    }

    uint32_t res_mant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFU;
    if (rem > 0x1000U || (rem == 0x1000U && (res_mant & 1U))) {
        ++res_mant;
        if (res_mant == 0x0400U) {
            res_mant = 0;
            if (new_exp + 1 >= 31) {
                return (uint16_t) (sign | 0x7BFFU);
            }
            return (uint16_t) (sign | (uint16_t) ((new_exp + 1) << 10));
        }
    }
    return (uint16_t) (sign | (uint16_t) (new_exp << 10) | (uint16_t) res_mant);
}

inline float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000U) << 16;
    const uint32_t exp  = (h >> 10) & 0x1FU;
    const uint32_t mant = h & 0x03FFU;

    uint32_t bits = 0;
    if (exp == 0U) {
        if (mant == 0U) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400U) == 0U) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFU;
            bits = sign | ((uint32_t) (e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31U) {
        bits = sign | 0x7F800000U | (mant << 13);
    } else {
        bits = sign | ((exp + (127U - 15U)) << 23) | (mant << 13);
    }

    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline void write_u16_le(uint8_t * dst, uint16_t v) {
    dst[0] = (uint8_t) (v & 0xFFU);
    dst[1] = (uint8_t) ((v >> 8) & 0xFFU);
}

inline uint16_t read_u16_le(const uint8_t * src) {
    return (uint16_t) ((uint16_t) src[0] | ((uint16_t) src[1] << 8));
}

inline void fwht_inplace_double(double * x, int32_t d) {
    for (int32_t len = 1; len < d; len <<= 1) {
        const int32_t step = len << 1;
        for (int32_t i = 0; i < d; i += step) {
            for (int32_t j = 0; j < len; ++j) {
                const double a = x[i + j];
                const double b = x[i + j + len];
                x[i + j]       = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
}

} // namespace

// =================================================================================================
// 1. OSCAR (ICLR 2026)
// =================================================================================================

size_t llama_oscar_vec_bytes(int32_t d) {
    if (d <= 0 || d > 256 || (d & 3) != 0) {
        return 0;
    }
    return 4U + (size_t) (d / 4);
}

bool llama_oscar_fit_rotation(
        const float * samples,
        int32_t       n_samples,
        int32_t       d,
        float       * out_rot_rowmajor) {
    if (!out_rot_rowmajor || d <= 0 || d > 256 || (d & 3) != 0) {
        return false;
    }

    // Start with U = I_d (columns of U will hold eigenvectors of Sigma = (1/N) X^T X).
    std::vector<double> U((size_t) d * (size_t) d, 0.0);
    for (int32_t i = 0; i < d; ++i) {
        U[(size_t) i * (size_t) d + (size_t) i] = 1.0;
    }

    if (samples != nullptr && n_samples > 0) {
        // Compute empirical second-moment matrix A = (1/N) X^T X (symmetric PSD).
        std::vector<double> A((size_t) d * (size_t) d, 0.0);
        const double inv_n = 1.0 / (double) n_samples;
        for (int32_t s = 0; s < n_samples; ++s) {
            const float * xs = samples + (size_t) s * (size_t) d;
            for (int32_t i = 0; i < d; ++i) {
                const double xi = (double) xs[i] * inv_n;
                double * ai = A.data() + (size_t) i * (size_t) d;
                for (int32_t j = i; j < d; ++j) {
                    ai[j] += xi * (double) xs[j];
                }
            }
        }
        for (int32_t i = 0; i < d; ++i) {
            for (int32_t j = 0; j < i; ++j) {
                A[(size_t) i * (size_t) d + (size_t) j] = A[(size_t) j * (size_t) d + (size_t) i];
            }
        }

        // Cyclic Jacobi symmetric eigendecomposition (converges quadratically in <= 12 sweeps).
        constexpr int kMaxSweeps = 12;
        for (int sweep = 0; sweep < kMaxSweeps; ++sweep) {
            double off_norm = 0.0;
            for (int32_t p = 0; p < d - 1; ++p) {
                for (int32_t q = p + 1; q < d; ++q) {
                    const double apq = A[(size_t) p * (size_t) d + (size_t) q];
                    off_norm += apq * apq;
                    if (std::fabs(apq) < 1e-12) {
                        continue;
                    }
                    const double app = A[(size_t) p * (size_t) d + (size_t) p];
                    const double aqq = A[(size_t) q * (size_t) d + (size_t) q];
                    const double tau = (aqq - app) / (2.0 * apq);
                    const double t   = (tau >= 0.0)
                        ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                        : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                    const double c   = 1.0 / std::sqrt(1.0 + t * t);
                    const double s   = t * c;

                    A[(size_t) p * (size_t) d + (size_t) p] = app - t * apq;
                    A[(size_t) q * (size_t) d + (size_t) q] = aqq + t * apq;
                    A[(size_t) p * (size_t) d + (size_t) q] = 0.0;
                    A[(size_t) q * (size_t) d + (size_t) p] = 0.0;

                    for (int32_t r = 0; r < d; ++r) {
                        if (r == p || r == q) continue;
                        const double arp = A[(size_t) r * (size_t) d + (size_t) p];
                        const double arq = A[(size_t) r * (size_t) d + (size_t) q];
                        const double nrp = c * arp - s * arq;
                        const double nrq = s * arp + c * arq;
                        A[(size_t) r * (size_t) d + (size_t) p] = nrp;
                        A[(size_t) p * (size_t) d + (size_t) r] = nrp;
                        A[(size_t) r * (size_t) d + (size_t) q] = nrq;
                        A[(size_t) q * (size_t) d + (size_t) r] = nrq;
                    }
                    for (int32_t r = 0; r < d; ++r) {
                        const double urp = U[(size_t) r * (size_t) d + (size_t) p];
                        const double urq = U[(size_t) r * (size_t) d + (size_t) q];
                        U[(size_t) r * (size_t) d + (size_t) p] = c * urp - s * urq;
                        U[(size_t) r * (size_t) d + (size_t) q] = s * urp + c * urq;
                    }
                }
            }
            if (off_norm < 1e-18) {
                break;
            }
        }
    }

    // Form R = H_d * U^T (power-of-two d) so every rotated coordinate has equalized variance
    // while keeping R strictly orthogonal (R^T R = I). For non-power-of-two d, use U^T.
    std::vector<double> R((size_t) d * (size_t) d, 0.0);
    for (int32_t r = 0; r < d; ++r) {
        for (int32_t c = 0; c < d; ++c) {
            R[(size_t) r * (size_t) d + (size_t) c] = U[(size_t) c * (size_t) d + (size_t) r];
        }
    }

    if (is_power_of_two(d)) {
        const double inv_sqrt_d = 1.0 / std::sqrt((double) d);
        std::vector<double> col((size_t) d);
        for (int32_t c = 0; c < d; ++c) {
            for (int32_t r = 0; r < d; ++r) {
                col[(size_t) r] = R[(size_t) r * (size_t) d + (size_t) c];
            }
            fwht_inplace_double(col.data(), d);
            for (int32_t r = 0; r < d; ++r) {
                R[(size_t) r * (size_t) d + (size_t) c] = col[(size_t) r] * inv_sqrt_d;
            }
        }
    }

    for (size_t i = 0; i < (size_t) d * (size_t) d; ++i) {
        out_rot_rowmajor[i] = (float) R[i];
    }
    return true;
}

bool llama_oscar_pack_vec_f32(
        const float * x,
        const float * rot_rowmajor,
        int32_t       d,
        float         clip_sigma,
        uint8_t     * dst,
        size_t        dst_bytes) {
    const size_t req = llama_oscar_vec_bytes(d);
    if (!x || !dst || req == 0 || dst_bytes < req) {
        return false;
    }

    float y[256] = {};
    if (rot_rowmajor) {
        for (int32_t r = 0; r < d; ++r) {
            double acc = 0.0;
            const float * row = rot_rowmajor + (size_t) r * (size_t) d;
            for (int32_t c = 0; c < d; ++c) {
                acc += (double) row[c] * (double) x[c];
            }
            y[r] = (float) acc;
        }
    } else {
        std::memcpy(y, x, (size_t) d * sizeof(float));
    }

    float lo = y[0];
    float hi = y[0];
    if (clip_sigma > 0.0f) {
        double sum  = 0.0;
        double sum2 = 0.0;
        for (int32_t i = 0; i < d; ++i) {
            sum  += (double) y[i];
            sum2 += (double) y[i] * (double) y[i];
        }
        const double mean = sum / (double) d;
        const double var  = sum2 / (double) d - mean * mean;
        const float  sd   = (var > 0.0) ? (float) std::sqrt(var) : 0.0f;
        lo = (float) mean - clip_sigma * sd;
        hi = (float) mean + clip_sigma * sd;
    } else {
        for (int32_t i = 1; i < d; ++i) {
            lo = std::min(lo, y[i]);
            hi = std::max(hi, y[i]);
        }
    }

    const float    scale   = (hi > lo) ? (hi - lo) * (1.0f / 3.0f) : 0.0f;
    const uint16_t h_scale = fp32_to_fp16(scale);
    const uint16_t h_zero  = fp32_to_fp16(lo);
    write_u16_le(dst + 0, h_scale);
    write_u16_le(dst + 2, h_zero);

    const float r_scale = fp16_to_fp32(h_scale);
    const float r_zero  = fp16_to_fp32(h_zero);
    const float inv_s   = (r_scale > 1e-30f) ? (1.0f / r_scale) : 0.0f;
    uint8_t * qdst = dst + 4;
    for (int32_t i = 0; i < d; i += 4) {
        uint8_t p = 0;
        for (int32_t k = 0; k < 4; ++k) {
            const float fq = (y[i + k] - r_zero) * inv_s;
            int qi = (int) std::lrintf(fq);
            if (qi < 0) qi = 0;
            if (qi > 3) qi = 3;
            p |= (uint8_t) ((uint32_t) qi << (k * 2));
        }
        qdst[i / 4] = p;
    }
    return true;
}

bool llama_oscar_decode_vec_f32(
        const uint8_t * src,
        const float   * rot_rowmajor,
        int32_t         d,
        float         * out_x) {
    if (!src || !out_x || llama_oscar_vec_bytes(d) == 0) {
        return false;
    }
    const float sc = fp16_to_fp32(read_u16_le(src + 0));
    const float zr = fp16_to_fp32(read_u16_le(src + 2));
    const uint8_t * qsrc = src + 4;
    float y[256] = {};
    for (int32_t i = 0; i < d; i += 4) {
        const uint8_t p = qsrc[i / 4];
        y[i + 0] = zr + (float) ((p >> 0) & 3U) * sc;
        y[i + 1] = zr + (float) ((p >> 2) & 3U) * sc;
        y[i + 2] = zr + (float) ((p >> 4) & 3U) * sc;
        y[i + 3] = zr + (float) ((p >> 6) & 3U) * sc;
    }
    if (rot_rowmajor) {
        for (int32_t c = 0; c < d; ++c) {
            double acc = 0.0;
            for (int32_t r = 0; r < d; ++r) {
                acc += (double) rot_rowmajor[(size_t) r * (size_t) d + (size_t) c] * (double) y[r];
            }
            out_x[c] = (float) acc;
        }
    } else {
        std::memcpy(out_x, y, (size_t) d * sizeof(float));
    }
    return true;
}

bool llama_oscar_fattn_decode_cpu(
        const float    * q,
        const uint8_t  * k_packed,
        const uint8_t  * v_packed,
        const float    * rot_k,
        const float    * rot_v,
        const uint16_t * k_exact_fp16,
        const uint16_t * v_exact_fp16,
        float          * out,
        int32_t          n_head_q,
        int32_t          n_head_kv,
        int32_t          n_kv,
        int32_t          d,
        float            scale,
        int32_t          n_sink,
        int32_t          n_recent) {
    const size_t stride = llama_oscar_vec_bytes(d);
    if (!q || !k_packed || !v_packed || !out || stride == 0 ||
        n_head_q <= 0 || n_head_kv <= 0 || (n_head_q % n_head_kv) != 0 || n_kv < 0) {
        return false;
    }
    if (n_kv == 0) {
        std::memset(out, 0, (size_t) n_head_q * (size_t) d * sizeof(float));
        return true;
    }

    const int32_t gqa = n_head_q / n_head_kv;
    const bool has_exact = (k_exact_fp16 != nullptr && v_exact_fp16 != nullptr);
    const int32_t recent_start = (n_recent > 0 && n_kv > n_recent) ? (n_kv - n_recent) : n_kv;

    for (int32_t hq = 0; hq < n_head_q; ++hq) {
        const int32_t hkv = hq / gqa;
        const float * qh  = q + (size_t) hq * (size_t) d;
        const float * rk  = rot_k ? (rot_k + (size_t) hkv * (size_t) d * (size_t) d) : nullptr;
        const float * rv  = rot_v ? (rot_v + (size_t) hkv * (size_t) d * (size_t) d) : nullptr;

        float q_rot[256];
        if (rk) {
            for (int32_t r = 0; r < d; ++r) {
                double acc = 0.0;
                const float * row = rk + (size_t) r * (size_t) d;
                for (int32_t c = 0; c < d; ++c) {
                    acc += (double) row[c] * (double) qh[c];
                }
                q_rot[r] = (float) acc;
            }
        } else {
            std::memcpy(q_rot, qh, (size_t) d * sizeof(float));
        }

        float m_max = -std::numeric_limits<float>::infinity();
        float l_sum = 0.0f;
        float acc_rot[256]   = {};
        float acc_exact[256] = {};

        for (int32_t t = 0; t < n_kv; ++t) {
            const bool is_exact = has_exact && (t < n_sink || t >= recent_start);
            float score = 0.0f;
            if (is_exact) {
                const uint16_t * ke = k_exact_fp16 + ((size_t) hkv * (size_t) n_kv + (size_t) t) * (size_t) d;
                float dot = 0.0f;
                for (int32_t i = 0; i < d; ++i) {
                    dot += qh[i] * fp16_to_fp32(ke[i]);
                }
                score = dot * scale;
            } else {
                const uint8_t * kp = k_packed + ((size_t) hkv * (size_t) n_kv + (size_t) t) * stride;
                const float ks = fp16_to_fp32(read_u16_le(kp + 0));
                const float kz = fp16_to_fp32(read_u16_le(kp + 2));
                const uint8_t * kq = kp + 4;
                float dot = 0.0f;
                for (int32_t i = 0; i < d; i += 4) {
                    const uint8_t p = kq[i / 4];
                    dot += q_rot[i + 0] * (kz + (float) ((p >> 0) & 3U) * ks)
                         + q_rot[i + 1] * (kz + (float) ((p >> 2) & 3U) * ks)
                         + q_rot[i + 2] * (kz + (float) ((p >> 4) & 3U) * ks)
                         + q_rot[i + 3] * (kz + (float) ((p >> 6) & 3U) * ks);
                }
                score = dot * scale;
            }

            const float m_new = std::max(m_max, score);
            const float alpha = (l_sum > 0.0f) ? std::exp(m_max - m_new) : 0.0f;
            const float w     = std::exp(score - m_new);
            l_sum = l_sum * alpha + w;
            m_max = m_new;
            for (int32_t i = 0; i < d; ++i) {
                acc_rot[i]   *= alpha;
                acc_exact[i] *= alpha;
            }

            if (is_exact) {
                const uint16_t * ve = v_exact_fp16 + ((size_t) hkv * (size_t) n_kv + (size_t) t) * (size_t) d;
                for (int32_t i = 0; i < d; ++i) {
                    acc_exact[i] += w * fp16_to_fp32(ve[i]);
                }
            } else {
                const uint8_t * vp = v_packed + ((size_t) hkv * (size_t) n_kv + (size_t) t) * stride;
                const float vs = fp16_to_fp32(read_u16_le(vp + 0));
                const float vz = fp16_to_fp32(read_u16_le(vp + 2));
                const uint8_t * vq = vp + 4;
                for (int32_t i = 0; i < d; i += 4) {
                    const uint8_t p = vq[i / 4];
                    acc_rot[i + 0] += w * (vz + (float) ((p >> 0) & 3U) * vs);
                    acc_rot[i + 1] += w * (vz + (float) ((p >> 2) & 3U) * vs);
                    acc_rot[i + 2] += w * (vz + (float) ((p >> 4) & 3U) * vs);
                    acc_rot[i + 3] += w * (vz + (float) ((p >> 6) & 3U) * vs);
                }
            }
        }

        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        float * oh = out + (size_t) hq * (size_t) d;
        for (int32_t c = 0; c < d; ++c) {
            double v_unrot = 0.0;
            if (rv) {
                for (int32_t r = 0; r < d; ++r) {
                    v_unrot += (double) rv[(size_t) r * (size_t) d + (size_t) c] * (double) acc_rot[r];
                }
            } else {
                v_unrot = (double) acc_rot[c];
            }
            oh[c] = (acc_exact[c] + (float) v_unrot) * inv_l;
        }
    }
    return true;
}

// =================================================================================================
// 2. The 2KB Token / KVBits (Dec 2026)
// =================================================================================================

size_t llama_2kb_token_bytes(int32_t d_lat) {
    if (d_lat <= 0 || (d_lat & 31) != 0) {
        return 0;
    }
    return (size_t) (d_lat / 32) * 18U;
}

double llama_2kb_compression_ratio(
        int32_t n_layers,
        int32_t n_head_kv,
        int32_t d_head,
        int32_t d_lat) {
    const size_t code_bytes = llama_2kb_token_bytes(d_lat);
    if (code_bytes == 0 || n_layers <= 0 || n_head_kv <= 0 || d_head <= 0) {
        return 0.0;
    }
    const double fp16_bytes = (double) n_layers * 2.0 * (double) n_head_kv * (double) d_head * 2.0;
    return fp16_bytes / (double) code_bytes;
}

int32_t llama_2kb_layer_sector_offset(
        int32_t layer_idx,
        int32_t n_layers,
        int32_t n_lat_blocks) {
    if (n_layers <= 0 || n_lat_blocks <= 0) {
        return 0;
    }
    const int32_t l = ((layer_idx % n_layers) + n_layers) % n_layers;
    return (int32_t) (((int64_t) l * (int64_t) n_lat_blocks) / (int64_t) n_layers);
}

bool llama_2kb_encode_cpu(
        const float * z_lat,
        int32_t       d_lat,
        uint8_t     * dst,
        size_t        dst_bytes) {
    const size_t req = llama_2kb_token_bytes(d_lat);
    if (!z_lat || !dst || req == 0 || dst_bytes < req) {
        return false;
    }
    const int32_t nb = d_lat / 32;
    for (int32_t b = 0; b < nb; ++b) {
        const float * zb = z_lat + (size_t) b * 32U;
        uint8_t * db = dst + (size_t) b * 18U;
        float amax = 0.0f;
        for (int32_t k = 0; k < 32; ++k) {
            amax = std::max(amax, std::fabs(zb[k]));
        }
        const float    d_blk = amax * (1.0f / 7.0f);
        const uint16_t hd    = fp32_to_fp16(d_blk);
        write_u16_le(db, hd);
        const float rd    = fp16_to_fp32(hd);
        const float inv_d = (rd > 1e-30f) ? (1.0f / rd) : 0.0f;
        for (int32_t k = 0; k < 16; ++k) {
            int q0 = (int) std::lrintf(zb[k] * inv_d) + 8;
            int q1 = (int) std::lrintf(zb[k + 16] * inv_d) + 8;
            q0 = std::max(0, std::min(15, q0));
            q1 = std::max(0, std::min(15, q1));
            db[2 + k] = (uint8_t) ((uint32_t) q0 | ((uint32_t) q1 << 4));
        }
    }
    return true;
}

bool llama_2kb_decode_cpu(
        const uint8_t * src,
        int32_t         d_lat,
        float         * out_z) {
    if (!src || !out_z || llama_2kb_token_bytes(d_lat) == 0) {
        return false;
    }
    const int32_t nb = d_lat / 32;
    for (int32_t b = 0; b < nb; ++b) {
        const uint8_t * sb = src + (size_t) b * 18U;
        float * ob = out_z + (size_t) b * 32U;
        const float sc = fp16_to_fp32(read_u16_le(sb));
        for (int32_t k = 0; k < 16; ++k) {
            const uint8_t p = sb[2 + k];
            ob[k]      = (float) ((int) (p & 0x0FU) - 8) * sc;
            ob[k + 16] = (float) ((int) ((p >> 4) & 0x0FU) - 8) * sc;
        }
    }
    return true;
}

bool llama_2kb_fattn_decode_cpu(
        const float    * q,
        const uint8_t  * codes_packed,
        const float    * wk_dec,
        const float    * wv_dec,
        const uint16_t * k_exact_fp16,
        const uint16_t * v_exact_fp16,
        float          * out,
        int32_t          n_head_q,
        int32_t          n_head_kv,
        int32_t          n_kv,
        int32_t          d_head,
        int32_t          d_lat,
        int32_t          slice_block_off,
        int32_t          slice_blocks,
        float            scale,
        int32_t          n_sink,
        int32_t          n_recent) {
    if (!q || !codes_packed || !wk_dec || !wv_dec || !out ||
        n_head_q <= 0 || n_head_kv <= 0 || (n_head_q % n_head_kv) != 0 ||
        n_kv < 0 || d_head <= 0 || d_head > 256 ||
        llama_2kb_token_bytes(d_lat) == 0 ||
        slice_blocks <= 0 || slice_blocks > d_lat / 32) {
        return false;
    }
    if (n_kv == 0) {
        std::memset(out, 0, (size_t) n_head_q * (size_t) d_head * sizeof(float));
        return true;
    }

    const int32_t n_lat_blocks = d_lat / 32;
    const int32_t off_mod      = ((slice_block_off % n_lat_blocks) + n_lat_blocks) % n_lat_blocks;
    const int32_t d_slice      = slice_blocks * 32;
    const size_t  tok_stride   = (size_t) n_lat_blocks * 18U;
    const int32_t gqa          = n_head_q / n_head_kv;
    const bool    has_exact    = (k_exact_fp16 != nullptr && v_exact_fp16 != nullptr);
    const int32_t recent_start = (n_recent > 0 && n_kv > n_recent) ? (n_kv - n_recent) : n_kv;

    std::vector<float> q_code((size_t) d_slice);
    std::vector<float> z_code((size_t) d_slice);
    float acc_exact[256];

    for (int32_t hq = 0; hq < n_head_q; ++hq) {
        const int32_t hkv = hq / gqa;
        const float * qh  = q + (size_t) hq * (size_t) d_head;
        const float * wkh = wk_dec + (size_t) hkv * (size_t) d_head * (size_t) d_slice;
        const float * wvh = wv_dec + (size_t) hkv * (size_t) d_head * (size_t) d_slice;

        // 1) Fold query into shared latent code space ONCE: q_code[j] = sum_i q[i] * wk[i, j]
        for (int32_t j = 0; j < d_slice; ++j) {
            double acc = 0.0;
            for (int32_t i = 0; i < d_head; ++i) {
                acc += (double) qh[i] * (double) wkh[(size_t) i * (size_t) d_slice + (size_t) j];
            }
            q_code[(size_t) j] = (float) acc;
            z_code[(size_t) j] = 0.0f;
        }
        std::memset(acc_exact, 0, (size_t) d_head * sizeof(float));

        float m_max = -std::numeric_limits<float>::infinity();
        float l_sum = 0.0f;

        // 2) Attend directly over cyclic-sharded INT4 latent blocks (ZERO BF16 KV unpacking!)
        for (int32_t t = 0; t < n_kv; ++t) {
            const bool is_exact = has_exact && (t < n_sink || t >= recent_start);
            float score = 0.0f;
            if (is_exact) {
                const uint16_t * ke = k_exact_fp16 + ((size_t) hkv * (size_t) n_kv + (size_t) t) * (size_t) d_head;
                float dot = 0.0f;
                for (int32_t i = 0; i < d_head; ++i) {
                    dot += qh[i] * fp16_to_fp32(ke[i]);
                }
                score = dot * scale;
            } else {
                const uint8_t * ct = codes_packed + (size_t) t * tok_stride;
                float dot = 0.0f;
                for (int32_t b = 0; b < slice_blocks; ++b) {
                    const int32_t blk_idx = (off_mod + b) % n_lat_blocks;
                    const uint8_t * sb = ct + (size_t) blk_idx * 18U;
                    const float sc = fp16_to_fp32(read_u16_le(sb));
                    const float * qc = q_code.data() + (size_t) b * 32U;
                    float bdot = 0.0f;
                    for (int32_t k = 0; k < 16; ++k) {
                        const uint8_t p = sb[2 + k];
                        bdot += qc[k]      * (float) ((int) (p & 0x0FU) - 8)
                              + qc[k + 16] * (float) ((int) ((p >> 4) & 0x0FU) - 8);
                    }
                    dot += bdot * sc;
                }
                score = dot * scale;
            }

            const float m_new = std::max(m_max, score);
            const float alpha = (l_sum > 0.0f) ? std::exp(m_max - m_new) : 0.0f;
            const float w     = std::exp(score - m_new);
            l_sum = l_sum * alpha + w;
            m_max = m_new;
            for (int32_t j = 0; j < d_slice; ++j) {
                z_code[(size_t) j] *= alpha;
            }
            for (int32_t i = 0; i < d_head; ++i) {
                acc_exact[i] *= alpha;
            }

            if (is_exact) {
                const uint16_t * ve = v_exact_fp16 + ((size_t) hkv * (size_t) n_kv + (size_t) t) * (size_t) d_head;
                for (int32_t i = 0; i < d_head; ++i) {
                    acc_exact[i] += w * fp16_to_fp32(ve[i]);
                }
            } else {
                const uint8_t * ct = codes_packed + (size_t) t * tok_stride;
                for (int32_t b = 0; b < slice_blocks; ++b) {
                    const int32_t blk_idx = (off_mod + b) % n_lat_blocks;
                    const uint8_t * sb = ct + (size_t) blk_idx * 18U;
                    const float ws = w * fp16_to_fp32(read_u16_le(sb));
                    float * zc = z_code.data() + (size_t) b * 32U;
                    for (int32_t k = 0; k < 16; ++k) {
                        const uint8_t p = sb[2 + k];
                        zc[k]      += ws * (float) ((int) (p & 0x0FU) - 8);
                        zc[k + 16] += ws * (float) ((int) ((p >> 4) & 0x0FU) - 8);
                    }
                }
            }
        }

        // 3) Single final value projection out of latent code space: out = (acc_exact + wv @ z_code) / l_sum
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        float * oh = out + (size_t) hq * (size_t) d_head;
        for (int32_t i = 0; i < d_head; ++i) {
            double acc = (double) acc_exact[i];
            const float * wrow = wvh + (size_t) i * (size_t) d_slice;
            for (int32_t j = 0; j < d_slice; ++j) {
                acc += (double) wrow[j] * (double) z_code[(size_t) j];
            }
            oh[i] = (float) acc * inv_l;
        }
    }
    return true;
}
