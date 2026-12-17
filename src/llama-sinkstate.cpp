#include "llama-sinkstate.h"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

namespace {

constexpr size_t SINKSTATE_HEAD_META_BYTES = 8u; // uint16 rank + uint16 reserved + float scale

// =================================================================================================
// Little-Endian Serialization & IEEE 802.3 CRC-32 Helpers
// =================================================================================================

inline void write_u16_le(uint8_t * dst, uint16_t v) {
    dst[0] = (uint8_t) (v & 0xFFu);
    dst[1] = (uint8_t) ((v >> 8) & 0xFFu);
}

inline void write_u32_le(uint8_t * dst, uint32_t v) {
    dst[0] = (uint8_t) (v & 0xFFu);
    dst[1] = (uint8_t) ((v >> 8) & 0xFFu);
    dst[2] = (uint8_t) ((v >> 16) & 0xFFu);
    dst[3] = (uint8_t) ((v >> 24) & 0xFFu);
}

inline void write_f32_le(uint8_t * dst, float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    write_u32_le(dst, bits);
}

inline uint16_t read_u16_le(const uint8_t * src) {
    return (uint16_t) src[0] | ((uint16_t) src[1] << 8);
}

inline uint32_t read_u32_le(const uint8_t * src) {
    return (uint32_t) src[0]
        | ((uint32_t) src[1] << 8)
        | ((uint32_t) src[2] << 16)
        | ((uint32_t) src[3] << 24);
}

inline float read_f32_le(const uint8_t * src) {
    const uint32_t bits = read_u32_le(src);
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

struct crc32_table_t {
    uint32_t table[256];

    crc32_table_t() {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int b = 0; b < 8; ++b) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            table[i] = c;
        }
    }
};

inline uint32_t crc32_update(uint32_t crc, const uint8_t * data, size_t len) {
    static const crc32_table_t lut;
    uint32_t c = crc;
    for (size_t i = 0; i < len; ++i) {
        c = lut.table[(c ^ data[i]) & 0xFFu] ^ (c >> 8);
    }
    return c;
}

inline uint32_t compute_blob_crc32(const uint8_t * header_24, const uint8_t * payload, size_t payload_bytes) {
    uint32_t c = 0xFFFFFFFFu;
    c = crc32_update(c, header_24, 24u);
    if (payload_bytes > 0) {
        c = crc32_update(c, payload, payload_bytes);
    }
    return c ^ 0xFFFFFFFFu;
}

inline bool safe_mul_size(size_t a, size_t b, size_t & out) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

inline bool safe_add_size(size_t a, size_t b, size_t & out) {
    if (b > std::numeric_limits<size_t>::max() - a) {
        return false;
    }
    out = a + b;
    return true;
}

// =================================================================================================
// Deterministic PRNG (SplitMix64 + Box-Muller Standard Normal)
// =================================================================================================

struct splitmix64_rng {
    uint64_t state;

    explicit splitmix64_rng(uint64_t seed) : state(seed) {}

    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    // Uniform in (0, 1]
    double next_u01() {
        return ((double) (next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    }

    void fill_gaussian(double * dst, size_t n) {
        size_t i = 0;
        constexpr double two_pi = 6.28318530717958647692;
        while (i + 1 < n) {
            const double u1 = std::max(1e-15, next_u01());
            const double u2 = next_u01();
            const double r  = std::sqrt(-2.0 * std::log(u1));
            const double th = two_pi * u2;
            dst[i + 0] = r * std::cos(th);
            dst[i + 1] = r * std::sin(th);
            i += 2;
        }
        if (i < n) {
            const double u1 = std::max(1e-15, next_u01());
            const double u2 = next_u01();
            dst[i] = std::sqrt(-2.0 * std::log(u1)) * std::cos(two_pi * u2);
        }
    }
};

// =================================================================================================
// Portable Linear Algebra Kernels (Column-Major QR + Cyclic Jacobi Symmetric Eigensolver)
// =================================================================================================

// Two-pass Modified Gram-Schmidt orthonormalization of column-major matrix A [rows, cols].
// Drops near-null columns (norm <= eps), compacting orthonormal columns into the leading `q`
// columns of A and returning `q` in [0, min(rows, cols)].
int32_t orthonormalize_cols_mgs2(double * A, int32_t rows, int32_t cols) {
    const int32_t max_q = std::min(rows, cols);
    int32_t q = 0;

    for (int32_t c = 0; c < cols && q < max_q; ++c) {
        double * col = A + (size_t) c * (size_t) rows;
        double * dst = A + (size_t) q * (size_t) rows;
        if (dst != col) {
            std::memcpy(dst, col, (size_t) rows * sizeof(double));
        }

        // Two orthogonalization sweeps guarantee orthogonality close to machine epsilon.
        for (int pass = 0; pass < 2; ++pass) {
            for (int32_t j = 0; j < q; ++j) {
                const double * prev = A + (size_t) j * (size_t) rows;
                double dot = 0.0;
                for (int32_t i = 0; i < rows; ++i) {
                    dot += prev[i] * dst[i];
                }
                for (int32_t i = 0; i < rows; ++i) {
                    dst[i] -= dot * prev[i];
                }
            }
        }

        double norm2 = 0.0;
        for (int32_t i = 0; i < rows; ++i) {
            norm2 += dst[i] * dst[i];
        }
        if (norm2 > 1e-24 && std::isfinite(norm2)) {
            const double inv_norm = 1.0 / std::sqrt(norm2);
            for (int32_t i = 0; i < rows; ++i) {
                dst[i] *= inv_norm;
            }
            q++;
        }
    }
    return q;
}

// Cyclic Jacobi eigendecomposition for symmetric matrix G [n, n] (row-major).
// Overwrites G's diagonal with unsorted eigenvalues and writes orthonormal eigenvectors
// as columns of V_col [n, n] (column-major: column k is V_col + k * n).
void jacobi_symmetric_eigen(double * G, double * V_col, int32_t n) {
    std::memset(V_col, 0, (size_t) n * (size_t) n * sizeof(double));
    for (int32_t i = 0; i < n; ++i) {
        V_col[(size_t) i * (size_t) n + (size_t) i] = 1.0;
    }
    if (n <= 1) {
        return;
    }

    constexpr int max_sweeps = 60;
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        double max_off = 0.0;
        double diag_sum = 0.0;
        for (int32_t i = 0; i < n; ++i) {
            diag_sum += std::fabs(G[(size_t) i * (size_t) n + (size_t) i]);
        }
        const double tol = 1e-13 * std::max(1.0, diag_sum / (double) n);

        for (int32_t p = 0; p < n - 1; ++p) {
            for (int32_t q = p + 1; q < n; ++q) {
                const double g_pq = G[(size_t) p * (size_t) n + (size_t) q];
                const double abs_pq = std::fabs(g_pq);
                if (abs_pq > max_off) {
                    max_off = abs_pq;
                }
                if (abs_pq <= tol) {
                    continue;
                }

                const double g_pp = G[(size_t) p * (size_t) n + (size_t) p];
                const double g_qq = G[(size_t) q * (size_t) n + (size_t) q];
                const double tau  = (g_qq - g_pp) / (2.0 * g_pq);
                const double t    = (tau >= 0.0)
                    ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                    : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;

                G[(size_t) p * (size_t) n + (size_t) p] = g_pp - t * g_pq;
                G[(size_t) q * (size_t) n + (size_t) q] = g_qq + t * g_pq;
                G[(size_t) p * (size_t) n + (size_t) q] = 0.0;
                G[(size_t) q * (size_t) n + (size_t) p] = 0.0;

                for (int32_t k = 0; k < n; ++k) {
                    if (k == p || k == q) {
                        continue;
                    }
                    const double g_kp = G[(size_t) k * (size_t) n + (size_t) p];
                    const double g_kq = G[(size_t) k * (size_t) n + (size_t) q];
                    const double new_kp = c * g_kp - s * g_kq;
                    const double new_kq = s * g_kp + c * g_kq;
                    G[(size_t) k * (size_t) n + (size_t) p] = new_kp;
                    G[(size_t) p * (size_t) n + (size_t) k] = new_kp;
                    G[(size_t) k * (size_t) n + (size_t) q] = new_kq;
                    G[(size_t) q * (size_t) n + (size_t) k] = new_kq;
                }

                double * vp = V_col + (size_t) p * (size_t) n;
                double * vq = V_col + (size_t) q * (size_t) n;
                for (int32_t k = 0; k < n; ++k) {
                    const double a = vp[k];
                    const double b = vq[k];
                    vp[k] = c * a - s * b;
                    vq[k] = s * a + c * b;
                }
            }
        }

        if (max_off <= tol) {
            break;
        }
    }
}

struct head_factors {
    uint16_t                 rank  = 0;
    float                    scale = 0.0f;
    std::vector<ggml_fp16_t> U_f16; // [d_k, rank] row-major
    std::vector<ggml_fp16_t> V_f16; // [d_v, rank] row-major
};

struct svd_workspace {
    std::vector<double> Omega;   // [d_v, ell] col-major
    std::vector<double> Q;       // [d_k, ell] col-major
    std::vector<double> Z;       // [d_v, ell] col-major
    std::vector<double> B;       // [ell, d_v] row-major
    std::vector<double> G;       // [ell, ell] row-major
    std::vector<double> W_col;   // [ell, ell] col-major
    std::vector<double> u_tmp;   // [d_k]
    std::vector<double> v_tmp;   // [d_v]
    std::vector<float>  U_f32;   // [d_k, max_r] row-major
    std::vector<float>  V_f32;   // [d_v, max_r] row-major
};

struct normalized_params {
    bool     adaptive        = false;
    int32_t  target_rank     = 16;
    int32_t  min_rank        = 4;
    int32_t  max_rank        = 32;
    float    energy_thresh   = 0.0f;
    int32_t  n_power_iters   = 2;
    int32_t  oversample      = 4;
    uint64_t seed            = 0x514B5354ULL;
};

normalized_params normalize_params(
        const llama_sinkstate_params * raw,
        int32_t d_k,
        int32_t d_v) {
    const llama_sinkstate_params src = raw ? *raw : llama_sinkstate_default_params();
    const int32_t max_possible = std::min(d_k, d_v);

    normalized_params p;
    p.adaptive = (src.energy_threshold > 0.0f && src.energy_threshold < 1.0f);
    if (p.adaptive) {
        p.max_rank      = std::clamp(src.max_rank > 0 ? src.max_rank : max_possible, 1, max_possible);
        p.min_rank      = std::clamp(src.min_rank > 0 ? src.min_rank : 1, 1, p.max_rank);
        p.target_rank   = p.max_rank;
        p.energy_thresh = src.energy_threshold;
    } else {
        p.target_rank   = std::clamp(src.target_rank > 0 ? src.target_rank : std::min<int32_t>(16, max_possible), 1, max_possible);
        p.min_rank      = p.target_rank;
        p.max_rank      = p.target_rank;
        p.energy_thresh = 0.0f;
    }
    p.n_power_iters = std::clamp(src.n_power_iters, 0, 8);
    p.oversample    = std::clamp(src.oversample, 0, 32);
    p.seed          = src.seed;
    return p;
}

// Compute balanced FP16 low-rank factors (and optionally FP32 factors / reconstruction) for one head.
// Returns false iff input contains non-finite values.
bool factorize_head(
        const float             * S_h,
        int32_t                   head_idx,
        int32_t                   d_k,
        int32_t                   d_v,
        const normalized_params & cfg,
        svd_workspace           & ws,
        head_factors            & out,
        bool                      fill_f32_factors) {
    const size_t n_elems = (size_t) d_k * (size_t) d_v;
    double total_energy = 0.0;
    for (size_t i = 0; i < n_elems; ++i) {
        const float val = S_h[i];
        if (!std::isfinite(val)) {
            return false;
        }
        total_energy += (double) val * (double) val;
    }

    out.rank  = 0;
    out.scale = 0.0f;
    out.U_f16.clear();
    out.V_f16.clear();

    if (total_energy <= 1e-30) {
        return true;
    }

    const int32_t max_possible = std::min(d_k, d_v);
    const int32_t r_cap = cfg.adaptive ? cfg.max_rank : cfg.target_rank;
    const int32_t ell   = std::min(max_possible, r_cap + cfg.oversample);

    ws.Q.resize((size_t) d_k * (size_t) ell);
    int32_t q = 0;

    if (ell == max_possible && d_k <= d_v) {
        // Exact full row-space basis Q = I_{d_k}: skip random projection and power iterations.
        std::memset(ws.Q.data(), 0, (size_t) d_k * (size_t) d_k * sizeof(double));
        for (int32_t i = 0; i < d_k; ++i) {
            ws.Q[(size_t) i * (size_t) d_k + (size_t) i] = 1.0;
        }
        q = d_k;
    } else if (ell == max_possible && d_v < d_k) {
        // Exact column-space basis from S_h itself (col-major copy of S_h).
        for (int32_t j = 0; j < d_v; ++j) {
            double * q_col = ws.Q.data() + (size_t) j * (size_t) d_k;
            for (int32_t i = 0; i < d_k; ++i) {
                q_col[i] = (double) S_h[(size_t) i * (size_t) d_v + (size_t) j];
            }
        }
        q = orthonormalize_cols_mgs2(ws.Q.data(), d_k, d_v);
    } else {
        // Deterministic randomized subspace iteration (Halko-Martinsson-Tropp).
        ws.Omega.resize((size_t) d_v * (size_t) ell);
        const uint64_t head_seed = cfg.seed ^ ((uint64_t) (head_idx + 1) * 0x9E3779B97F4A7C15ULL);
        splitmix64_rng rng(head_seed);
        rng.fill_gaussian(ws.Omega.data(), ws.Omega.size());

        // Y = S_h @ Omega -> stored col-major in ws.Q [d_k, ell]
        for (int32_t c = 0; c < ell; ++c) {
            const double * om_col = ws.Omega.data() + (size_t) c * (size_t) d_v;
            double * y_col = ws.Q.data() + (size_t) c * (size_t) d_k;
            for (int32_t i = 0; i < d_k; ++i) {
                const float * s_row = S_h + (size_t) i * (size_t) d_v;
                double acc = 0.0;
                for (int32_t j = 0; j < d_v; ++j) {
                    acc += (double) s_row[j] * om_col[j];
                }
                y_col[i] = acc;
            }
        }
        q = orthonormalize_cols_mgs2(ws.Q.data(), d_k, ell);

        if (q > 0 && cfg.n_power_iters > 0) {
            ws.Z.resize((size_t) d_v * (size_t) q);
            for (int32_t it = 0; it < cfg.n_power_iters && q > 0; ++it) {
                // Z = S_h^T @ Q -> col-major [d_v, q]
                std::memset(ws.Z.data(), 0, (size_t) d_v * (size_t) q * sizeof(double));
                for (int32_t c = 0; c < q; ++c) {
                    const double * q_col = ws.Q.data() + (size_t) c * (size_t) d_k;
                    double * z_col = ws.Z.data() + (size_t) c * (size_t) d_v;
                    for (int32_t i = 0; i < d_k; ++i) {
                        const double qv = q_col[i];
                        const float * s_row = S_h + (size_t) i * (size_t) d_v;
                        for (int32_t j = 0; j < d_v; ++j) {
                            z_col[j] += qv * (double) s_row[j];
                        }
                    }
                }
                const int32_t qz = orthonormalize_cols_mgs2(ws.Z.data(), d_v, q);
                if (qz == 0) {
                    q = 0;
                    break;
                }

                // Y = S_h @ Z -> col-major [d_k, qz]
                for (int32_t c = 0; c < qz; ++c) {
                    const double * z_col = ws.Z.data() + (size_t) c * (size_t) d_v;
                    double * y_col = ws.Q.data() + (size_t) c * (size_t) d_k;
                    for (int32_t i = 0; i < d_k; ++i) {
                        const float * s_row = S_h + (size_t) i * (size_t) d_v;
                        double acc = 0.0;
                        for (int32_t j = 0; j < d_v; ++j) {
                            acc += (double) s_row[j] * z_col[j];
                        }
                        y_col[i] = acc;
                    }
                }
                q = orthonormalize_cols_mgs2(ws.Q.data(), d_k, qz);
            }
        }
    }

    if (q <= 0) {
        return true;
    }

    // Form projected core B = Q^T @ S_h [q, d_v] (row-major).
    ws.B.assign((size_t) q * (size_t) d_v, 0.0);
    for (int32_t r = 0; r < q; ++r) {
        const double * q_col = ws.Q.data() + (size_t) r * (size_t) d_k;
        double * b_row = ws.B.data() + (size_t) r * (size_t) d_v;
        for (int32_t i = 0; i < d_k; ++i) {
            const double qv = q_col[i];
            const float * s_row = S_h + (size_t) i * (size_t) d_v;
            for (int32_t j = 0; j < d_v; ++j) {
                b_row[j] += qv * (double) s_row[j];
            }
        }
    }

    // Form tiny symmetric Gram matrix G = B @ B^T [q, q].
    ws.G.assign((size_t) q * (size_t) q, 0.0);
    for (int32_t a = 0; a < q; ++a) {
        const double * ba = ws.B.data() + (size_t) a * (size_t) d_v;
        for (int32_t b = a; b < q; ++b) {
            const double * bb = ws.B.data() + (size_t) b * (size_t) d_v;
            double dot = 0.0;
            for (int32_t j = 0; j < d_v; ++j) {
                dot += ba[j] * bb[j];
            }
            ws.G[(size_t) a * (size_t) q + (size_t) b] = dot;
            ws.G[(size_t) b * (size_t) q + (size_t) a] = dot;
        }
    }

    ws.W_col.resize((size_t) q * (size_t) q);
    jacobi_symmetric_eigen(ws.G.data(), ws.W_col.data(), q);

    struct eigen_pair {
        double  sigma;
        double  lambda;
        int32_t col;
    };
    std::vector<eigen_pair> eig((size_t) q);
    for (int32_t k = 0; k < q; ++k) {
        const double lam = std::max(0.0, ws.G[(size_t) k * (size_t) q + (size_t) k]);
        eig[(size_t) k] = eigen_pair{ std::sqrt(lam), lam, k };
    }
    std::sort(eig.begin(), eig.end(), [](const eigen_pair & a, const eigen_pair & b) {
        return a.lambda > b.lambda;
    });

    const double sigma_max = eig[0].sigma;
    if (sigma_max <= 1e-15 || !std::isfinite(sigma_max)) {
        return true;
    }

    // Count numerically nonzero singular values.
    int32_t q_nz = 0;
    const double sigma_floor = sigma_max * 1e-7;
    for (int32_t k = 0; k < q; ++k) {
        if (eig[(size_t) k].sigma > sigma_floor) {
            q_nz++;
        } else {
            break;
        }
    }
    if (q_nz == 0) {
        return true;
    }

    int32_t r_sel = 0;
    if (cfg.adaptive) {
        const int32_t r_hi = std::min(cfg.max_rank, q_nz);
        const int32_t r_lo = std::min(cfg.min_rank, r_hi);
        const double target_energy = (double) cfg.energy_thresh * total_energy;
        double cum_energy = 0.0;
        r_sel = r_hi;
        for (int32_t k = 0; k < r_hi; ++k) {
            cum_energy += eig[(size_t) k].lambda;
            if (k + 1 >= r_lo && cum_energy >= target_energy) {
                r_sel = k + 1;
                break;
            }
        }
    } else {
        r_sel = std::min(cfg.target_rank, q_nz);
    }

    if (r_sel <= 0 || r_sel > 65535) {
        return r_sel == 0;
    }

    const float head_scale = (float) sigma_max;
    if (!std::isfinite(head_scale) || head_scale <= 0.0f) {
        return false;
    }
    out.rank  = (uint16_t) r_sel;
    out.scale = head_scale;
    out.U_f16.resize((size_t) d_k * (size_t) r_sel);
    out.V_f16.resize((size_t) d_v * (size_t) r_sel);

    if (fill_f32_factors) {
        ws.U_f32.resize((size_t) d_k * (size_t) r_sel);
        ws.V_f32.resize((size_t) d_v * (size_t) r_sel);
    }

    ws.u_tmp.resize((size_t) d_k);
    ws.v_tmp.resize((size_t) d_v);

    for (int32_t k = 0; k < r_sel; ++k) {
        const double sigma_k = eig[(size_t) k].sigma;
        const double * w_col = ws.W_col.data() + (size_t) eig[(size_t) k].col * (size_t) q;

        // u_k = Q @ w_k [d_k]
        std::fill(ws.u_tmp.begin(), ws.u_tmp.end(), 0.0);
        for (int32_t c = 0; c < q; ++c) {
            const double wc = w_col[c];
            const double * q_col = ws.Q.data() + (size_t) c * (size_t) d_k;
            for (int32_t i = 0; i < d_k; ++i) {
                ws.u_tmp[(size_t) i] += wc * q_col[i];
            }
        }

        // v_k = (B^T @ w_k) / sigma_k [d_v]
        std::fill(ws.v_tmp.begin(), ws.v_tmp.end(), 0.0);
        for (int32_t c = 0; c < q; ++c) {
            const double wc = w_col[c];
            const double * b_row = ws.B.data() + (size_t) c * (size_t) d_v;
            for (int32_t j = 0; j < d_v; ++j) {
                ws.v_tmp[(size_t) j] += wc * b_row[j];
            }
        }
        const double inv_sigma = 1.0 / sigma_k;
        for (int32_t j = 0; j < d_v; ++j) {
            ws.v_tmp[(size_t) j] *= inv_sigma;
        }

        // Fold sqrt(sigma_k / head_scale) into both U and V so entries stay in [-1, 1].
        const double balanced = std::sqrt(sigma_k / (double) head_scale);
        for (int32_t i = 0; i < d_k; ++i) {
            const float u_val = (float) (ws.u_tmp[(size_t) i] * balanced);
            const ggml_fp16_t u16 = ggml_fp32_to_fp16(u_val);
            out.U_f16[(size_t) i * (size_t) r_sel + (size_t) k] = u16;
            if (fill_f32_factors) {
                ws.U_f32[(size_t) i * (size_t) r_sel + (size_t) k] = ggml_fp16_to_fp32(u16);
            }
        }
        for (int32_t j = 0; j < d_v; ++j) {
            const float v_val = (float) (ws.v_tmp[(size_t) j] * balanced);
            const ggml_fp16_t v16 = ggml_fp32_to_fp16(v_val);
            out.V_f16[(size_t) j * (size_t) r_sel + (size_t) k] = v16;
            if (fill_f32_factors) {
                ws.V_f32[(size_t) j * (size_t) r_sel + (size_t) k] = ggml_fp16_to_fp32(v16);
            }
        }
    }

    return true;
}

void reconstruct_head_from_f32_factors(
        const float * U_f32,
        const float * V_f32,
        int32_t       d_k,
        int32_t       d_v,
        int32_t       r,
        float         scale,
        float       * dst_h) {
    if (r <= 0 || scale == 0.0f) {
        std::memset(dst_h, 0, (size_t) d_k * (size_t) d_v * sizeof(float));
        return;
    }
    for (int32_t i = 0; i < d_k; ++i) {
        const float * u_row = U_f32 + (size_t) i * (size_t) r;
        float * out_row = dst_h + (size_t) i * (size_t) d_v;
        for (int32_t j = 0; j < d_v; ++j) {
            const float * v_row = V_f32 + (size_t) j * (size_t) r;
            float acc = 0.0f;
            for (int32_t k = 0; k < r; ++k) {
                acc += u_row[k] * v_row[k];
            }
            out_row[j] = scale * acc;
        }
    }
}

void finalize_error_stats(
        double norm_ref2,
        double norm_rec2,
        double diff2,
        double dot,
        llama_sinkstate_stats & st) {
    if (norm_ref2 > 1e-30) {
        st.frobenius_rel_err = std::sqrt(std::max(0.0, diff2) / norm_ref2);
        st.energy_retained   = std::max(0.0, 1.0 - (diff2 / norm_ref2));
    } else {
        st.frobenius_rel_err = (diff2 > 1e-30) ? 1.0 : 0.0;
        st.energy_retained   = (diff2 > 1e-30) ? 0.0 : 1.0;
    }

    if (norm_ref2 > 1e-30 && norm_rec2 > 1e-30) {
        const double denom = std::sqrt(norm_ref2) * std::sqrt(norm_rec2);
        st.cosine_sim = std::clamp(dot / denom, -1.0, 1.0);
    } else if (norm_ref2 <= 1e-30 && norm_rec2 <= 1e-30) {
        st.cosine_sim = 1.0;
    } else {
        st.cosine_sim = 0.0;
    }
}

} // namespace

// =================================================================================================
// Public C API Implementation
// =================================================================================================

struct llama_sinkstate_params llama_sinkstate_default_params(void) {
    struct llama_sinkstate_params p;
    p.target_rank      = 16;
    p.min_rank         = 4;
    p.max_rank         = 32;
    p.energy_threshold = 0.0f;
    p.n_power_iters    = 2;
    p.oversample       = 4;
    p.seed             = 0x514B5354ULL;
    return p;
}

size_t llama_sinkstate_max_compressed_bytes(
        int32_t n_heads,
        int32_t d_k,
        int32_t d_v,
        int32_t max_rank) {
    if (n_heads <= 0 || d_k <= 0 || d_v <= 0) {
        return 0;
    }
    const int32_t max_possible = std::min(d_k, d_v);
    const int32_t r_bound = std::clamp(max_rank > 0 ? max_rank : max_possible, 1, max_possible);

    size_t head_meta_total = 0;
    size_t uv_dim          = 0;
    size_t per_head_elems  = 0;
    size_t per_head_bytes  = 0;
    size_t all_head_bytes  = 0;
    size_t payload_bytes   = 0;
    size_t total_bytes     = 0;

    if (!safe_mul_size((size_t) n_heads, SINKSTATE_HEAD_META_BYTES, head_meta_total) ||
        !safe_add_size((size_t) d_k, (size_t) d_v, uv_dim) ||
        !safe_mul_size(uv_dim, (size_t) r_bound, per_head_elems) ||
        !safe_mul_size(per_head_elems, sizeof(ggml_fp16_t), per_head_bytes) ||
        !safe_mul_size(per_head_bytes, (size_t) n_heads, all_head_bytes) ||
        !safe_add_size(head_meta_total, all_head_bytes, payload_bytes) ||
        !safe_add_size(LLAMA_SINKSTATE_HEADER_BYTES, payload_bytes, total_bytes)) {
        return 0;
    }
    if (payload_bytes > (size_t) std::numeric_limits<uint32_t>::max()) {
        return 0;
    }
    return total_bytes;
}

size_t llama_sinkstate_compress(
        const float                              * state_f32,
        int32_t                                    n_heads,
        int32_t                                    d_k,
        int32_t                                    d_v,
        const struct llama_sinkstate_params * params,
        uint8_t                                  * dst_blob,
        size_t                                     dst_cap,
        struct llama_sinkstate_stats        * out_stats) {
    if (!state_f32 || !dst_blob || n_heads <= 0 || d_k <= 0 || d_v <= 0) {
        return 0;
    }
    size_t head_elems = 0;
    size_t total_elems = 0;
    size_t raw_bytes = 0;
    if (!safe_mul_size((size_t) d_k, (size_t) d_v, head_elems) ||
        !safe_mul_size(head_elems, (size_t) n_heads, total_elems) ||
        !safe_mul_size(total_elems, sizeof(float), raw_bytes)) {
        return 0;
    }

    const normalized_params cfg = normalize_params(params, d_k, d_v);
    std::vector<head_factors> heads((size_t) n_heads);
    svd_workspace ws;

    double norm_ref2 = 0.0;
    double norm_rec2 = 0.0;
    double diff2     = 0.0;
    double dot       = 0.0;
    std::vector<float> recon_head;
    if (out_stats) {
        recon_head.resize(head_elems);
    }

    size_t factor_bytes = 0;
    int32_t min_r = std::numeric_limits<int32_t>::max();
    int32_t max_r = 0;
    uint64_t sum_r = 0;

    for (int32_t h = 0; h < n_heads; ++h) {
        const float * S_h = state_f32 + (size_t) h * head_elems;
        if (!factorize_head(S_h, h, d_k, d_v, cfg, ws, heads[(size_t) h], out_stats != nullptr)) {
            return 0;
        }
        const int32_t rh = (int32_t) heads[(size_t) h].rank;
        min_r = std::min(min_r, rh);
        max_r = std::max(max_r, rh);
        sum_r += (uint64_t) rh;

        size_t hf_bytes = 0;
        if (!safe_mul_size(heads[(size_t) h].U_f16.size() + heads[(size_t) h].V_f16.size(), sizeof(ggml_fp16_t), hf_bytes) ||
            !safe_add_size(factor_bytes, hf_bytes, factor_bytes)) {
            return 0;
        }

        if (out_stats) {
            reconstruct_head_from_f32_factors(
                ws.U_f32.data(), ws.V_f32.data(), d_k, d_v, rh, heads[(size_t) h].scale, recon_head.data());
            for (size_t i = 0; i < head_elems; ++i) {
                const double a = (double) S_h[i];
                const double b = (double) recon_head[i];
                const double d = a - b;
                norm_ref2 += a * a;
                norm_rec2 += b * b;
                diff2     += d * d;
                dot       += a * b;
            }
        }
    }

    size_t head_meta_total = 0;
    size_t payload_bytes   = 0;
    size_t total_bytes     = 0;
    if (!safe_mul_size((size_t) n_heads, SINKSTATE_HEAD_META_BYTES, head_meta_total) ||
        !safe_add_size(head_meta_total, factor_bytes, payload_bytes) ||
        !safe_add_size(LLAMA_SINKSTATE_HEADER_BYTES, payload_bytes, total_bytes) ||
        payload_bytes > (size_t) std::numeric_limits<uint32_t>::max() ||
        total_bytes > dst_cap) {
        return 0;
    }

    // Write fixed 32-byte little-endian header.
    write_u32_le(dst_blob + 0,  LLAMA_SINKSTATE_MAGIC);
    write_u16_le(dst_blob + 4,  (uint16_t) LLAMA_SINKSTATE_VERSION);
    write_u16_le(dst_blob + 6,  0u); // flags (0 = FP16 factors)
    write_u32_le(dst_blob + 8,  (uint32_t) n_heads);
    write_u32_le(dst_blob + 12, (uint32_t) d_k);
    write_u32_le(dst_blob + 16, (uint32_t) d_v);
    write_u32_le(dst_blob + 20, (uint32_t) payload_bytes);
    write_u32_le(dst_blob + 28, 0u); // reserved

    // Write head metadata table.
    uint8_t * ptr = dst_blob + LLAMA_SINKSTATE_HEADER_BYTES;
    for (int32_t h = 0; h < n_heads; ++h) {
        write_u16_le(ptr + 0, heads[(size_t) h].rank);
        write_u16_le(ptr + 2, 0u);
        write_f32_le(ptr + 4, heads[(size_t) h].scale);
        ptr += SINKSTATE_HEAD_META_BYTES;
    }

    // Write factor payloads sequentially: U_h [d_k, r_h], V_h [d_v, r_h].
    for (int32_t h = 0; h < n_heads; ++h) {
        const auto & hf = heads[(size_t) h];
        for (size_t i = 0; i < hf.U_f16.size(); ++i) {
            write_u16_le(ptr, (uint16_t) hf.U_f16[i]);
            ptr += sizeof(uint16_t);
        }
        for (size_t i = 0; i < hf.V_f16.size(); ++i) {
            write_u16_le(ptr, (uint16_t) hf.V_f16[i]);
            ptr += sizeof(uint16_t);
        }
    }

    const uint32_t crc = compute_blob_crc32(
        dst_blob, dst_blob + LLAMA_SINKSTATE_HEADER_BYTES, payload_bytes);
    write_u32_le(dst_blob + 24, crc);

    if (out_stats) {
        llama_sinkstate_stats st{};
        st.n_heads           = n_heads;
        st.d_k               = d_k;
        st.d_v               = d_v;
        st.min_rank_used     = (min_r == std::numeric_limits<int32_t>::max()) ? 0 : min_r;
        st.max_rank_used     = max_r;
        st.avg_rank_used     = (double) sum_r / (double) n_heads;
        st.raw_bytes         = raw_bytes;
        st.compressed_bytes  = total_bytes;
        st.compression_ratio = (total_bytes > 0) ? ((double) raw_bytes / (double) total_bytes) : 0.0;
        finalize_error_stats(norm_ref2, norm_rec2, diff2, dot, st);
        *out_stats = st;
    }

    return total_bytes;
}

bool llama_sinkstate_validate(
        const uint8_t                           * blob,
        size_t                                    blob_bytes,
        struct llama_sinkstate_header_info * out_info) {
    if (!blob || blob_bytes < LLAMA_SINKSTATE_HEADER_BYTES) {
        return false;
    }

    const uint32_t magic         = read_u32_le(blob + 0);
    const uint16_t version       = read_u16_le(blob + 4);
    const uint16_t flags         = read_u16_le(blob + 6);
    const uint32_t n_heads_u32   = read_u32_le(blob + 8);
    const uint32_t d_k_u32       = read_u32_le(blob + 12);
    const uint32_t d_v_u32       = read_u32_le(blob + 16);
    const uint32_t payload_bytes = read_u32_le(blob + 20);
    const uint32_t stored_crc    = read_u32_le(blob + 24);
    const uint32_t reserved      = read_u32_le(blob + 28);

    if (magic != LLAMA_SINKSTATE_MAGIC ||
        version != LLAMA_SINKSTATE_VERSION ||
        flags != 0u ||
        reserved != 0u) {
        return false;
    }
    if (n_heads_u32 == 0u || d_k_u32 == 0u || d_v_u32 == 0u ||
        n_heads_u32 > (uint32_t) std::numeric_limits<int32_t>::max() ||
        d_k_u32 > (uint32_t) std::numeric_limits<int32_t>::max() ||
        d_v_u32 > (uint32_t) std::numeric_limits<int32_t>::max()) {
        return false;
    }

    size_t expected_total = 0;
    if (!safe_add_size(LLAMA_SINKSTATE_HEADER_BYTES, (size_t) payload_bytes, expected_total) ||
        expected_total != blob_bytes) {
        return false;
    }

    const uint32_t computed_crc = compute_blob_crc32(
        blob, blob + LLAMA_SINKSTATE_HEADER_BYTES, (size_t) payload_bytes);
    if (computed_crc != stored_crc) {
        return false;
    }

    size_t head_elems  = 0;
    size_t total_elems = 0;
    size_t raw_bytes   = 0;
    size_t meta_bytes  = 0;
    if (!safe_mul_size((size_t) d_k_u32, (size_t) d_v_u32, head_elems) ||
        !safe_mul_size(head_elems, (size_t) n_heads_u32, total_elems) ||
        !safe_mul_size(total_elems, sizeof(float), raw_bytes) ||
        !safe_mul_size((size_t) n_heads_u32, SINKSTATE_HEAD_META_BYTES, meta_bytes) ||
        meta_bytes > (size_t) payload_bytes) {
        return false;
    }

    const uint32_t max_rank_allowed = std::min(d_k_u32, d_v_u32);
    size_t uv_dim = 0;
    if (!safe_add_size((size_t) d_k_u32, (size_t) d_v_u32, uv_dim)) {
        return false;
    }

    const uint8_t * meta_ptr = blob + LLAMA_SINKSTATE_HEADER_BYTES;
    size_t expected_factors = 0;
    int32_t min_r = std::numeric_limits<int32_t>::max();
    int32_t max_r = 0;
    uint64_t sum_r = 0;

    for (uint32_t h = 0; h < n_heads_u32; ++h) {
        const uint16_t rh   = read_u16_le(meta_ptr + 0);
        const uint16_t rsv  = read_u16_le(meta_ptr + 2);
        const float    sc   = read_f32_le(meta_ptr + 4);
        meta_ptr += SINKSTATE_HEAD_META_BYTES;

        if (rsv != 0u || (uint32_t) rh > max_rank_allowed || !std::isfinite(sc) || sc < 0.0f) {
            return false;
        }
        size_t h_elems = 0;
        size_t h_bytes = 0;
        if (!safe_mul_size(uv_dim, (size_t) rh, h_elems) ||
            !safe_mul_size(h_elems, sizeof(uint16_t), h_bytes) ||
            !safe_add_size(expected_factors, h_bytes, expected_factors)) {
            return false;
        }
        min_r = std::min(min_r, (int32_t) rh);
        max_r = std::max(max_r, (int32_t) rh);
        sum_r += (uint64_t) rh;
    }

    size_t expected_payload = 0;
    if (!safe_add_size(meta_bytes, expected_factors, expected_payload) ||
        expected_payload != (size_t) payload_bytes) {
        return false;
    }

    if (out_info) {
        llama_sinkstate_header_info info{};
        info.version          = version;
        info.n_heads          = (int32_t) n_heads_u32;
        info.d_k              = (int32_t) d_k_u32;
        info.d_v              = (int32_t) d_v_u32;
        info.min_rank         = (min_r == std::numeric_limits<int32_t>::max()) ? 0 : min_r;
        info.max_rank         = max_r;
        info.avg_rank         = (double) sum_r / (double) n_heads_u32;
        info.raw_bytes        = raw_bytes;
        info.compressed_bytes = blob_bytes;
        *out_info = info;
    }
    return true;
}

bool llama_sinkstate_decompress(
        const uint8_t * blob,
        size_t          blob_bytes,
        float         * dst_f32,
        size_t          dst_elems) {
    if (!dst_f32) {
        return false;
    }
    llama_sinkstate_header_info info{};
    if (!llama_sinkstate_validate(blob, blob_bytes, &info)) {
        return false;
    }

    const size_t head_elems  = (size_t) info.d_k * (size_t) info.d_v;
    const size_t total_elems = (size_t) info.n_heads * head_elems;
    if (dst_elems < total_elems) {
        return false;
    }

    const uint8_t * meta_ptr   = blob + LLAMA_SINKSTATE_HEADER_BYTES;
    const uint8_t * factor_ptr = meta_ptr + (size_t) info.n_heads * SINKSTATE_HEAD_META_BYTES;

    std::vector<float> U_f32;
    std::vector<float> V_f32;

    for (int32_t h = 0; h < info.n_heads; ++h) {
        const uint16_t rh    = read_u16_le(meta_ptr + 0);
        const float    scale = read_f32_le(meta_ptr + 4);
        meta_ptr += SINKSTATE_HEAD_META_BYTES;

        float * dst_h = dst_f32 + (size_t) h * head_elems;
        if (rh == 0u || scale == 0.0f) {
            std::memset(dst_h, 0, head_elems * sizeof(float));
            factor_ptr += ((size_t) info.d_k + (size_t) info.d_v) * (size_t) rh * sizeof(uint16_t);
            continue;
        }

        const size_t u_elems = (size_t) info.d_k * (size_t) rh;
        const size_t v_elems = (size_t) info.d_v * (size_t) rh;
        U_f32.resize(u_elems);
        V_f32.resize(v_elems);

        for (size_t i = 0; i < u_elems; ++i) {
            const ggml_fp16_t hval = (ggml_fp16_t) read_u16_le(factor_ptr);
            factor_ptr += sizeof(uint16_t);
            U_f32[i] = ggml_fp16_to_fp32(hval);
        }
        for (size_t i = 0; i < v_elems; ++i) {
            const ggml_fp16_t hval = (ggml_fp16_t) read_u16_le(factor_ptr);
            factor_ptr += sizeof(uint16_t);
            V_f32[i] = ggml_fp16_to_fp32(hval);
        }

        reconstruct_head_from_f32_factors(
            U_f32.data(), V_f32.data(), info.d_k, info.d_v, (int32_t) rh, scale, dst_h);
    }

    return true;
}

bool llama_sinkstate_project_inplace(
        float                                    * state_f32,
        int32_t                                    n_heads,
        int32_t                                    d_k,
        int32_t                                    d_v,
        const struct llama_sinkstate_params * params,
        struct llama_sinkstate_stats        * out_stats) {
    if (!state_f32 || n_heads <= 0 || d_k <= 0 || d_v <= 0) {
        return false;
    }
    size_t head_elems  = 0;
    size_t total_elems = 0;
    size_t raw_bytes   = 0;
    if (!safe_mul_size((size_t) d_k, (size_t) d_v, head_elems) ||
        !safe_mul_size(head_elems, (size_t) n_heads, total_elems) ||
        !safe_mul_size(total_elems, sizeof(float), raw_bytes)) {
        return false;
    }
    for (size_t i = 0; i < total_elems; ++i) {
        if (!std::isfinite(state_f32[i])) {
            return false;
        }
    }

    const normalized_params cfg = normalize_params(params, d_k, d_v);
    svd_workspace ws;
    head_factors hf;
    std::vector<float> proj_head(head_elems);

    double norm_ref2 = 0.0;
    double norm_rec2 = 0.0;
    double diff2     = 0.0;
    double dot       = 0.0;

    int32_t min_r = std::numeric_limits<int32_t>::max();
    int32_t max_r = 0;
    uint64_t sum_r = 0;
    size_t factor_bytes = 0;

    for (int32_t h = 0; h < n_heads; ++h) {
        float * S_h = state_f32 + (size_t) h * head_elems;
        if (!factorize_head(S_h, h, d_k, d_v, cfg, ws, hf, true)) {
            return false;
        }
        const int32_t rh = (int32_t) hf.rank;
        min_r = std::min(min_r, rh);
        max_r = std::max(max_r, rh);
        sum_r += (uint64_t) rh;
        factor_bytes += (hf.U_f16.size() + hf.V_f16.size()) * sizeof(ggml_fp16_t);

        reconstruct_head_from_f32_factors(
            ws.U_f32.data(), ws.V_f32.data(), d_k, d_v, rh, hf.scale, proj_head.data());

        if (out_stats) {
            for (size_t i = 0; i < head_elems; ++i) {
                const double a = (double) S_h[i];
                const double b = (double) proj_head[i];
                const double d = a - b;
                norm_ref2 += a * a;
                norm_rec2 += b * b;
                diff2     += d * d;
                dot       += a * b;
            }
        }
        std::memcpy(S_h, proj_head.data(), head_elems * sizeof(float));
    }

    if (out_stats) {
        const size_t compressed_bytes = LLAMA_SINKSTATE_HEADER_BYTES
            + (size_t) n_heads * SINKSTATE_HEAD_META_BYTES
            + factor_bytes;
        llama_sinkstate_stats st{};
        st.n_heads           = n_heads;
        st.d_k               = d_k;
        st.d_v               = d_v;
        st.min_rank_used     = (min_r == std::numeric_limits<int32_t>::max()) ? 0 : min_r;
        st.max_rank_used     = max_r;
        st.avg_rank_used     = (double) sum_r / (double) n_heads;
        st.raw_bytes         = raw_bytes;
        st.compressed_bytes  = compressed_bytes;
        st.compression_ratio = (compressed_bytes > 0) ? ((double) raw_bytes / (double) compressed_bytes) : 0.0;
        finalize_error_stats(norm_ref2, norm_rec2, diff2, dot, st);
        *out_stats = st;
    }

    return true;
}

bool llama_sinkstate_eval_stats(
        const float                       * ref_f32,
        const float                       * recon_f32,
        int32_t                             n_heads,
        int32_t                             d_k,
        int32_t                             d_v,
        size_t                              compressed_bytes,
        struct llama_sinkstate_stats * out_stats) {
    if (!ref_f32 || !recon_f32 || !out_stats || n_heads <= 0 || d_k <= 0 || d_v <= 0) {
        return false;
    }
    size_t head_elems  = 0;
    size_t total_elems = 0;
    size_t raw_bytes   = 0;
    if (!safe_mul_size((size_t) d_k, (size_t) d_v, head_elems) ||
        !safe_mul_size(head_elems, (size_t) n_heads, total_elems) ||
        !safe_mul_size(total_elems, sizeof(float), raw_bytes)) {
        return false;
    }

    double norm_ref2 = 0.0;
    double norm_rec2 = 0.0;
    double diff2     = 0.0;
    double dot       = 0.0;
    for (size_t i = 0; i < total_elems; ++i) {
        const double a = (double) ref_f32[i];
        const double b = (double) recon_f32[i];
        if (!std::isfinite(a) || !std::isfinite(b)) {
            return false;
        }
        const double d = a - b;
        norm_ref2 += a * a;
        norm_rec2 += b * b;
        diff2     += d * d;
        dot       += a * b;
    }

    llama_sinkstate_stats st{};
    st.n_heads           = n_heads;
    st.d_k               = d_k;
    st.d_v               = d_v;
    st.raw_bytes         = raw_bytes;
    st.compressed_bytes  = compressed_bytes;
    st.compression_ratio = (compressed_bytes > 0) ? ((double) raw_bytes / (double) compressed_bytes) : 0.0;
    finalize_error_stats(norm_ref2, norm_rec2, diff2, dot, st);
    *out_stats = st;
    return true;
}
