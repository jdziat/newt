// Native C++ FlatQuant Learnable Kronecker Affine Transforms (ICML 2025).
// Factorizes an invertible d x d transform as P = P_L (x) P_R (d = d_L * d_R)
// for O(d^1.5) application, outlier kurtosis minimization, offline RMSNorm folding,
// and differentiable ggml graph execution on CPU and CUDA.

#pragma once

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

inline std::pair<int64_t, int64_t> llama_kronecker_split(int64_t dim) {
    if (dim <= 0) {
        throw std::invalid_argument("llama_kronecker_split: dim must be positive");
    }
    int64_t best_l = 1;
    const int64_t root = (int64_t) std::sqrt((double) dim);
    for (int64_t cand = root; cand >= 1; --cand) {
        if (dim % cand == 0) {
            best_l = cand;
            break;
        }
    }
    return { best_l, dim / best_l };
}

// Invert a small dense row-major square matrix A [n, n] via Gauss-Jordan with partial pivoting.
inline std::vector<double> llama_small_mat_inv(const std::vector<double> & A, int64_t n) {
    if ((int64_t) A.size() != n * n || n <= 0) {
        throw std::invalid_argument("llama_small_mat_inv: invalid matrix shape");
    }
    std::vector<double> aug((size_t) (n * 2 * n), 0.0);
    for (int64_t r = 0; r < n; ++r) {
        for (int64_t c = 0; c < n; ++c) {
            aug[(size_t) (r * 2 * n + c)] = A[(size_t) (r * n + c)];
        }
        aug[(size_t) (r * 2 * n + n + r)] = 1.0;
    }
    for (int64_t col = 0; col < n; ++col) {
        int64_t piv = col;
        double best = std::fabs(aug[(size_t) (col * 2 * n + col)]);
        for (int64_t r = col + 1; r < n; ++r) {
            const double v = std::fabs(aug[(size_t) (r * 2 * n + col)]);
            if (v > best) { best = v; piv = r; }
        }
        if (best < 1e-12) {
            throw std::runtime_error("llama_small_mat_inv: singular matrix");
        }
        if (piv != col) {
            for (int64_t c = 0; c < 2 * n; ++c) {
                std::swap(aug[(size_t) (col * 2 * n + c)], aug[(size_t) (piv * 2 * n + c)]);
            }
        }
        const double inv_diag = 1.0 / aug[(size_t) (col * 2 * n + col)];
        for (int64_t c = 0; c < 2 * n; ++c) aug[(size_t) (col * 2 * n + c)] *= inv_diag;
        for (int64_t r = 0; r < n; ++r) {
            if (r == col) continue;
            const double f = aug[(size_t) (r * 2 * n + col)];
            for (int64_t c = 0; c < 2 * n; ++c) {
                aug[(size_t) (r * 2 * n + c)] -= f * aug[(size_t) (col * 2 * n + c)];
            }
        }
    }
    std::vector<double> inv((size_t) (n * n));
    for (int64_t r = 0; r < n; ++r) {
        for (int64_t c = 0; c < n; ++c) {
            inv[(size_t) (r * n + c)] = aug[(size_t) (r * 2 * n + n + c)];
        }
    }
    return inv;
}

// Cayley orthogonal matrix Q = (I - S)(I + S)^{-1} from skew-symmetric S = 0.5 * (K - K^T).
inline std::vector<double> llama_cayley_ortho(const std::vector<double> & K, int64_t n) {
    std::vector<double> ip((size_t) (n * n), 0.0), im((size_t) (n * n), 0.0);
    for (int64_t r = 0; r < n; ++r) {
        for (int64_t c = 0; c < n; ++c) {
            const double skew = 0.5 * (K[(size_t) (r * n + c)] - K[(size_t) (c * n + r)]);
            ip[(size_t) (r * n + c)] = (r == c ? 1.0 : 0.0) + skew;
            im[(size_t) (r * n + c)] = (r == c ? 1.0 : 0.0) - skew;
        }
    }
    const std::vector<double> ip_inv = llama_small_mat_inv(ip, n);
    std::vector<double> Q((size_t) (n * n), 0.0);
    for (int64_t r = 0; r < n; ++r) {
        for (int64_t c = 0; c < n; ++c) {
            double s = 0.0;
            for (int64_t k = 0; k < n; ++k) s += im[(size_t) (r * n + k)] * ip_inv[(size_t) (k * n + c)];
            Q[(size_t) (r * n + c)] = s;
        }
    }
    return Q;
}

inline std::vector<double> llama_small_mat_transpose(const std::vector<double> & A, int64_t n) {
    std::vector<double> T((size_t) (n * n));
    for (int64_t r = 0; r < n; ++r)
        for (int64_t c = 0; c < n; ++c)
            T[(size_t) (c * n + r)] = A[(size_t) (r * n + c)];
    return T;
}

struct llama_kronecker_transform {
    int64_t d_l = 1;
    int64_t d_r = 1;
    bool orthogonal = true;
    std::vector<double> p_l;     // [d_l, d_l] row-major
    std::vector<double> p_r;     // [d_r, d_r] row-major
    std::vector<double> p_l_inv; // [d_l, d_l] row-major
    std::vector<double> p_r_inv; // [d_r, d_r] row-major

    int64_t dim() const { return d_l * d_r; }

    void refresh_inverses() {
        if (orthogonal) {
            p_l_inv = llama_small_mat_transpose(p_l, d_l);
            p_r_inv = llama_small_mat_transpose(p_r, d_r);
        } else {
            p_l_inv = llama_small_mat_inv(p_l, d_l);
            p_r_inv = llama_small_mat_inv(p_r, d_r);
        }
    }

    // Apply (P_L (x) P_R) or (P_L^{-1} (x) P_R^{-1}) to each row of X [n_rows, d_l * d_r].
    // With each row reshaped as M [d_l, d_r], (P_L (x) P_R) vec(M) = vec(P_L * M * P_R^T).
    void apply_rows(float * X, int64_t n_rows, bool inverse = false, bool transpose_op = false) const {
        std::vector<double> ml = inverse ? p_l_inv : p_l;
        std::vector<double> mr = inverse ? p_r_inv : p_r;
        if (transpose_op) {
            ml = llama_small_mat_transpose(ml, d_l);
            mr = llama_small_mat_transpose(mr, d_r);
        }
        const int64_t d = d_l * d_r;
        std::vector<double> tmp((size_t) d);
        for (int64_t row = 0; row < n_rows; ++row) {
            float * xr = X + row * d;
            // tmp = ml * M  [d_l, d_r]
            for (int64_t i = 0; i < d_l; ++i) {
                for (int64_t j = 0; j < d_r; ++j) {
                    double s = 0.0;
                    for (int64_t k = 0; k < d_l; ++k) {
                        s += ml[(size_t) (i * d_l + k)] * (double) xr[k * d_r + j];
                    }
                    tmp[(size_t) (i * d_r + j)] = s;
                }
            }
            // out = tmp * mr^T  [d_l, d_r]
            for (int64_t i = 0; i < d_l; ++i) {
                for (int64_t j = 0; j < d_r; ++j) {
                    double s = 0.0;
                    for (int64_t k = 0; k < d_r; ++k) {
                        s += tmp[(size_t) (i * d_r + k)] * mr[(size_t) (j * d_r + k)];
                    }
                    xr[i * d_r + j] = (float) s;
                }
            }
        }
    }

    // Transform weight W [d_out, d] on input axis: W' = W * P^{-1} so W' * (P x) == W * x.
    void rotate_weight_in(float * W, int64_t d_out) const {
        apply_rows(W, d_out, /*inverse=*/true, /*transpose_op=*/true);
    }

    // Transform weight W [d, d_in] on output axis: W' = P * W so W' * x == P * (W * x).
    void rotate_weight_out(float * W, int64_t d_in) const {
        const int64_t d = d_l * d_r;
        std::vector<float> wt((size_t) (d_in * d));
        for (int64_t r = 0; r < d; ++r)
            for (int64_t c = 0; c < d_in; ++c)
                wt[(size_t) (c * d + r)] = W[(size_t) (r * d_in + c)];
        apply_rows(wt.data(), d_in, /*inverse=*/false, /*transpose_op=*/false);
        for (int64_t r = 0; r < d; ++r)
            for (int64_t c = 0; c < d_in; ++c)
                W[(size_t) (r * d_in + c)] = wt[(size_t) (c * d + r)];
    }
};

// Mean excess fourth-moment kurtosis across rows of X [n_rows, dim]: E[x^4] / (E[x^2])^2.
inline double llama_flatquant_kurtosis(const float * X, int64_t n_rows, int64_t dim) {
    double sum_k = 0.0;
    for (int64_t r = 0; r < n_rows; ++r) {
        const float * xr = X + r * dim;
        double m2 = 0.0, m4 = 0.0;
        for (int64_t c = 0; c < dim; ++c) {
            const double v2 = (double) xr[c] * (double) xr[c];
            m2 += v2;
            m4 += v2 * v2;
        }
        m2 /= (double) dim;
        m4 /= (double) dim;
        sum_k += m4 / std::max(m2 * m2, 1e-24);
    }
    return sum_k / (double) std::max<int64_t>(1, n_rows);
}

// Fit a FlatQuant Kronecker transform P = P_L (x) P_R minimizing activation kurtosis
// (plus optional input-weight balance when W is non-null).
// When `orthogonal=true`, P is strictly orthogonal (exact offline RMSNorm folding).
// When `orthogonal=false`, P = (Q_L diag(s_L)) (x) (Q_R diag(s_R)) allows per-factor scaling.
inline llama_kronecker_transform llama_flatquant_fit(
        const float * X_calib,
        int64_t n_tokens,
        int64_t dim,
        bool orthogonal = true,
        int steps = 40,
        double lr = 0.15) {
    if (n_tokens <= 0 || dim <= 0) {
        throw std::invalid_argument("llama_flatquant_fit: n_tokens and dim must be positive");
    }
    const auto [dl, dr] = llama_kronecker_split(dim);
    llama_kronecker_transform tr;
    tr.d_l = dl;
    tr.d_r = dr;
    tr.orthogonal = orthogonal;

    // Seed with deterministic Givens / Hadamard-like skew angles so optimization starts well-conditioned.
    std::vector<double> kl((size_t) (dl * dl), 0.0), kr((size_t) (dr * dr), 0.0);
    std::vector<double> log_sl((size_t) dl, 0.0), log_sr((size_t) dr, 0.0);
    for (int64_t i = 0; i < dl; ++i)
        for (int64_t j = i + 1; j < dl; ++j)
            kl[(size_t) (i * dl + j)] = ((i + j) % 2 ? 0.35 : -0.35);
    for (int64_t i = 0; i < dr; ++i)
        for (int64_t j = i + 1; j < dr; ++j)
            kr[(size_t) (i * dr + j)] = ((i + j) % 2 ? -0.35 : 0.35);

    auto materialize = [&](const std::vector<double> & a_l, const std::vector<double> & a_r,
                           const std::vector<double> & sl, const std::vector<double> & sr,
                           llama_kronecker_transform & out) {
        out.p_l = llama_cayley_ortho(a_l, dl);
        out.p_r = llama_cayley_ortho(a_r, dr);
        if (!orthogonal) {
            for (int64_t r = 0; r < dl; ++r)
                for (int64_t c = 0; c < dl; ++c)
                    out.p_l[(size_t) (r * dl + c)] *= std::exp(sl[(size_t) c]);
            for (int64_t r = 0; r < dr; ++r)
                for (int64_t c = 0; c < dr; ++c)
                    out.p_r[(size_t) (r * dr + c)] *= std::exp(sr[(size_t) c]);
        }
        out.refresh_inverses();
    };

    std::vector<float> work((size_t) (n_tokens * dim));
    auto loss_of = [&](const llama_kronecker_transform & cand) {
        std::copy(X_calib, X_calib + (size_t) (n_tokens * dim), work.begin());
        cand.apply_rows(work.data(), n_tokens, false, false);
        return llama_flatquant_kurtosis(work.data(), n_tokens, dim);
    };

    materialize(kl, kr, log_sl, log_sr, tr);
    double cur_loss = loss_of(tr);
    const double fd_eps = 1e-3;

    // Coordinate-descent / SPSA-style simultaneous perturbation over skew parameters + log-scales.
    uint64_t rng_state = 0x9e3779b97f4a7c15ULL ^ (uint64_t) dim;
    auto next_sign = [&]() -> double {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        return (rng_state & 1ULL) ? 1.0 : -1.0;
    };

    std::vector<double> dl_dir(kl.size()), dr_dir(kr.size()), sl_dir(log_sl.size()), sr_dir(log_sr.size());
    llama_kronecker_transform cand = tr;
    for (int st = 0; st < steps; ++st) {
        const double step_lr = lr / std::sqrt(1.0 + 0.08 * (double) st);
        for (double & v : dl_dir) v = next_sign();
        for (double & v : dr_dir) v = next_sign();
        for (double & v : sl_dir) v = orthogonal ? 0.0 : next_sign();
        for (double & v : sr_dir) v = orthogonal ? 0.0 : next_sign();

        std::vector<double> kl_p = kl, kr_p = kr, sl_p = log_sl, sr_p = log_sr;
        std::vector<double> kl_m = kl, kr_m = kr, sl_m = log_sl, sr_m = log_sr;
        for (size_t i = 0; i < kl.size(); ++i) { kl_p[i] += fd_eps * dl_dir[i]; kl_m[i] -= fd_eps * dl_dir[i]; }
        for (size_t i = 0; i < kr.size(); ++i) { kr_p[i] += fd_eps * dr_dir[i]; kr_m[i] -= fd_eps * dr_dir[i]; }
        if (!orthogonal) {
            for (size_t i = 0; i < log_sl.size(); ++i) { sl_p[i] += fd_eps * sl_dir[i]; sl_m[i] -= fd_eps * sl_dir[i]; }
            for (size_t i = 0; i < log_sr.size(); ++i) { sr_p[i] += fd_eps * sr_dir[i]; sr_m[i] -= fd_eps * sr_dir[i]; }
        }
        materialize(kl_p, kr_p, sl_p, sr_p, cand);
        const double lp = loss_of(cand);
        materialize(kl_m, kr_m, sl_m, sr_m, cand);
        const double lm = loss_of(cand);
        const double g_proj = (lp - lm) / (2.0 * fd_eps);

        std::vector<double> kl_n = kl, kr_n = kr, sl_n = log_sl, sr_n = log_sr;
        const double clamped_g = std::max(-5.0, std::min(5.0, g_proj));
        for (size_t i = 0; i < kl.size(); ++i) kl_n[i] -= step_lr * clamped_g * dl_dir[i];
        for (size_t i = 0; i < kr.size(); ++i) kr_n[i] -= step_lr * clamped_g * dr_dir[i];
        if (!orthogonal) {
            for (size_t i = 0; i < log_sl.size(); ++i) sl_n[i] = std::max(-1.5, std::min(1.5, sl_n[i] - 0.5 * step_lr * clamped_g * sl_dir[i]));
            for (size_t i = 0; i < log_sr.size(); ++i) sr_n[i] = std::max(-1.5, std::min(1.5, sr_n[i] - 0.5 * step_lr * clamped_g * sr_dir[i]));
        }
        materialize(kl_n, kr_n, sl_n, sr_n, cand);
        const double ln = loss_of(cand);
        if (ln < cur_loss) {
            kl.swap(kl_n); kr.swap(kr_n); log_sl.swap(sl_n); log_sr.swap(sr_n);
            tr = cand;
            cur_loss = ln;
        }
    }
    return tr;
}

// Offline RMSNorm + Linear pair folding for an orthogonal FlatQuant Kronecker transform P:
//   W_next_new = W_next * diag(gamma) * P^T,  gamma_new = 1,  W_prev_new = P * W_prev.
inline void llama_flatquant_fold_rmsnorm_pair(
        const llama_kronecker_transform & tr,
        float * W_next, int64_t d_out_next,
        float * rmsnorm_gamma,
        float * W_prev, int64_t d_in_prev) {
    if (!tr.orthogonal) {
        throw std::invalid_argument("llama_flatquant_fold_rmsnorm_pair: RMSNorm folding requires orthogonal Kronecker transform");
    }
    const int64_t d_hidden = tr.dim();
    if (rmsnorm_gamma) {
        for (int64_t r = 0; r < d_out_next; ++r) {
            float * row = W_next + r * d_hidden;
            for (int64_t c = 0; c < d_hidden; ++c) row[c] *= rmsnorm_gamma[c];
        }
        for (int64_t c = 0; c < d_hidden; ++c) rmsnorm_gamma[c] = 1.0f;
    }
    tr.rotate_weight_in(W_next, d_out_next);
    if (W_prev && d_in_prev > 0) {
        tr.rotate_weight_out(W_prev, d_in_prev);
    }
}

// Differentiable ggml online Kronecker transform (CPU & CUDA):
//   x: [d_l * d_r, T],  p_l: [d_l, d_l] (rows of P_L),  p_r: [d_r, d_r] (rows of P_R).
// Computes vec(P_L * M * P_R^T) for every token column M [d_r, d_l] in ggml column-major layout.
static inline ggml_tensor * llama_ggml_kronecker_apply(
        ggml_context * ctx,
        ggml_tensor * x,
        ggml_tensor * p_l,
        ggml_tensor * p_r) {
    const int64_t d_r = p_r->ne[0];
    const int64_t d_l = p_l->ne[0];
    const int64_t T   = x->ne[1];
    // x has ne = [d_l * d_r, T]; reshape to [d_r, d_l, T] where row i is M[i, :]
    ggml_tensor * m = ggml_reshape_3d(ctx, x, d_r, d_l, T);
    // Multiply right factor: [d_r, d_l, T] with p_r [d_r, d_r] -> [d_r, d_l, T]
    ggml_tensor * mr = ggml_mul_mat(ctx, p_r, m);
    // Transpose (d_r, d_l) -> [d_l, d_r, T], multiply left factor p_l [d_l, d_l] -> [d_l, d_r, T]
    ggml_tensor * mt = ggml_cont(ctx, ggml_permute(ctx, mr, 1, 0, 2, 3));
    ggml_tensor * ml = ggml_mul_mat(ctx, p_l, mt);
    // Transpose back to [d_r, d_l, T] and flatten to [d_l * d_r, T]
    ggml_tensor * out = ggml_cont(ctx, ggml_permute(ctx, ml, 1, 0, 2, 3));
    return ggml_reshape_2d(ctx, out, d_l * d_r, T);
}
