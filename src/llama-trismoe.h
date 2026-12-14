// Native C++17 TriS-MoE + BitsMoE + KBVQ-MoE Ultra-Low-Bit MoE Quantization Primitives:
//   1. Null-Space Quantization Error Projection (TriS-MoE):
//      - FP64 cyclic Jacobi symmetric eigensolver for routed activation covariance H = X^T X / N
//      - Active-subspace projector P_act = V_act V_act^T and null-space projector P_null = I - P_act
//      - Exact null-space error projection W_adj = W + (W_hat - W) P_null
//      - Iterative null-space-projected quantization (error-feedback + alternating projection)
//      - Compact rank-r active-subspace residual compensation W_eff = W_hat + L R
//   2. Unquantized Shared Spectral Backbone (BitsMoE / TriS-MoE):
//      - Globally optimal shared FP16/FP32 spectral basis B_shared [r_shared, d_in] from pooled Gram
//        matrix G = sum_e W_e^T W_e + per-expert projections U_shared [E, d_out, r_shared]
//      - Ultra-low-bit quantized per-expert deltas with exact bit/byte budget accounting
//   3. Channel-Wise Affine Bias Correction (KBVQ-MoE):
//      - Exact closed-form channel-wise bias b_corr [d_out] from teacher/student outputs or mean
//        activation vector mu_x [d_in]: b_corr = (W_e - W_hat_e) mu_x
//      - Exact closed-form channel-wise affine (scale, bias) correction
//      - Cancels systematic mean drift when top_k = 8 quantized experts are summed

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

// =================================================================================================
// 0. Linear Algebra Utilities (FP64 Jacobi Symmetric Eigensolver & Built-In Low-Bit Quantizers)
// =================================================================================================

// Cyclic Jacobi symmetric eigensolver in FP64.
// Input:  A [n, n] row-major symmetric matrix (symmetrized internally).
// Output: eigvals [n] sorted descending,
//         eigvecs [n, n] row-major whose column c is the orthonormal eigenvector for eigvals[c].
inline void llama_trismoe_sym_eigen_jacobi(
        const std::vector<double> & A,
        int64_t n,
        std::vector<double> & eigvals,
        std::vector<double> & eigvecs,
        int max_sweeps = 100,
        double tol = 1e-12) {
    if (n <= 0 || (int64_t) A.size() != n * n) {
        throw std::invalid_argument("llama_trismoe_sym_eigen_jacobi: invalid matrix shape");
    }
    const size_t N = (size_t) n;
    std::vector<double> D(N * N, 0.0);
    for (size_t i = 0; i < N; ++i) {
        D[i * N + i] = A[i * N + i];
        for (size_t j = i + 1; j < N; ++j) {
            const double sym = 0.5 * (A[i * N + j] + A[j * N + i]);
            D[i * N + j] = sym;
            D[j * N + i] = sym;
        }
    }

    std::vector<double> V(N * N, 0.0);
    for (size_t i = 0; i < N; ++i) {
        V[i * N + i] = 1.0;
    }

    if (N > 1) {
        double scale = 0.0;
        for (double v : D) {
            scale = std::max(scale, std::fabs(v));
        }
        const double abs_tol = tol * std::max(1.0, scale);

        for (int sweep = 0; sweep < max_sweeps; ++sweep) {
            double max_off = 0.0;
            for (size_t p = 0; p < N; ++p) {
                for (size_t q = p + 1; q < N; ++q) {
                    const double apq = std::fabs(D[p * N + q]);
                    if (apq > max_off) {
                        max_off = apq;
                    }
                }
            }
            if (max_off <= abs_tol) {
                break;
            }

            const double sweep_thresh = (sweep < 3) ? (0.2 * max_off / (double) (N * N)) : 0.0;
            for (size_t p = 0; p < N; ++p) {
                for (size_t q = p + 1; q < N; ++q) {
                    const double apq = D[p * N + q];
                    if (std::fabs(apq) <= sweep_thresh || std::fabs(apq) <= 1e-30 * std::max(1.0, scale)) {
                        continue;
                    }
                    const double app = D[p * N + p];
                    const double aqq = D[q * N + q];
                    const double tau = (aqq - app) / (2.0 * apq);
                    const double t = (tau >= 0.0)
                        ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                        : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                    const double c = 1.0 / std::sqrt(1.0 + t * t);
                    const double s = t * c;

                    D[p * N + p] = app - t * apq;
                    D[q * N + q] = aqq + t * apq;
                    D[p * N + q] = 0.0;
                    D[q * N + p] = 0.0;

                    for (size_t r = 0; r < N; ++r) {
                        if (r == p || r == q) {
                            continue;
                        }
                        const double arp = D[r * N + p];
                        const double arq = D[r * N + q];
                        const double nrp = c * arp - s * arq;
                        const double nrq = s * arp + c * arq;
                        D[r * N + p] = nrp;
                        D[p * N + r] = nrp;
                        D[r * N + q] = nrq;
                        D[q * N + r] = nrq;
                    }
                    for (size_t r = 0; r < N; ++r) {
                        const double vrp = V[r * N + p];
                        const double vrq = V[r * N + q];
                        V[r * N + p] = c * vrp - s * vrq;
                        V[r * N + q] = s * vrp + c * vrq;
                    }
                }
            }
        }
    }

    std::vector<size_t> order(N);
    std::iota(order.begin(), order.end(), (size_t) 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return D[a * N + a] > D[b * N + b];
    });

    eigvals.resize(N);
    eigvecs.assign(N * N, 0.0);
    for (size_t c = 0; c < N; ++c) {
        const size_t src = order[c];
        eigvals[c] = D[src * N + src];
        double norm2 = 0.0;
        for (size_t r = 0; r < N; ++r) {
            const double val = V[r * N + src];
            eigvecs[r * N + c] = val;
            norm2 += val * val;
        }
        if (norm2 > 1e-30) {
            const double inv_n = 1.0 / std::sqrt(norm2);
            for (size_t r = 0; r < N; ++r) {
                eigvecs[r * N + c] *= inv_n;
            }
        }
    }
}

// Built-in 1-bit row-wise sign * mean-abs quantizer (Dual-SVID rank-1 base).
inline std::vector<float> llama_trismoe_quant_1bit_rowwise(
        const float * W,
        int64_t d_out,
        int64_t d_in) {
    std::vector<float> out((size_t) (d_out * d_in), 0.0f);
    for (int64_t r = 0; r < d_out; ++r) {
        const float * row = W + r * d_in;
        double sum_abs = 0.0;
        for (int64_t c = 0; c < d_in; ++c) {
            sum_abs += std::fabs((double) row[c]);
        }
        const float scale = (d_in > 0) ? (float) (sum_abs / (double) d_in) : 0.0f;
        float * dst = out.data() + r * d_in;
        for (int64_t c = 0; c < d_in; ++c) {
            dst[c] = (row[c] >= 0.0f) ? scale : -scale;
        }
    }
    return out;
}

// Built-in ternary (TQ1_58 / BitNet b1.58) row-wise quantizer {-alpha, 0, +alpha}.
// Uses optimal threshold delta = 0.7 * mean(|w|) and closed-form LS scale over nonzero support.
inline std::vector<float> llama_trismoe_quant_ternary_rowwise(
        const float * W,
        int64_t d_out,
        int64_t d_in,
        float deadzone_factor = 0.7f) {
    std::vector<float> out((size_t) (d_out * d_in), 0.0f);
    for (int64_t r = 0; r < d_out; ++r) {
        const float * row = W + r * d_in;
        double mean_abs = 0.0;
        for (int64_t c = 0; c < d_in; ++c) {
            mean_abs += std::fabs((double) row[c]);
        }
        mean_abs = (d_in > 0) ? (mean_abs / (double) d_in) : 0.0;
        const double thresh = (double) deadzone_factor * mean_abs;

        double nz_abs = 0.0;
        int64_t nz_cnt = 0;
        for (int64_t c = 0; c < d_in; ++c) {
            const double a = std::fabs((double) row[c]);
            if (a > thresh) {
                nz_abs += a;
                nz_cnt++;
            }
        }
        const float alpha = (nz_cnt > 0) ? (float) (nz_abs / (double) nz_cnt) : 0.0f;
        float * dst = out.data() + r * d_in;
        for (int64_t c = 0; c < d_in; ++c) {
            const double v = (double) row[c];
            if (v > thresh) {
                dst[c] = alpha;
            } else if (v < -thresh) {
                dst[c] = -alpha;
            } else {
                dst[c] = 0.0f;
            }
        }
    }
    return out;
}

// Built-in k-bit symmetric uniform row-wise scalar quantizer (for equal-budget baselines).
inline std::vector<float> llama_trismoe_quant_uniform_rowwise(
        const float * W,
        int64_t d_out,
        int64_t d_in,
        int bits) {
    if (bits <= 1) {
        return llama_trismoe_quant_1bit_rowwise(W, d_out, d_in);
    }
    const int levels = (1 << bits) - 1;
    const double half = 0.5 * (double) levels;
    std::vector<float> out((size_t) (d_out * d_in), 0.0f);
    for (int64_t r = 0; r < d_out; ++r) {
        const float * row = W + r * d_in;
        double max_abs = 0.0;
        for (int64_t c = 0; c < d_in; ++c) {
            max_abs = std::max(max_abs, std::fabs((double) row[c]));
        }
        if (max_abs <= 1e-30) {
            continue;
        }
        const double step = max_abs / half;
        const double inv_step = 1.0 / step;
        float * dst = out.data() + r * d_in;
        for (int64_t c = 0; c < d_in; ++c) {
            const double q = std::round(((double) row[c] + max_abs) * inv_step);
            const double qc = std::max(0.0, std::min((double) levels, q));
            dst[c] = (float) (qc * step - max_abs);
        }
    }
    return out;
}

// =================================================================================================
// 1. TriS-MoE Null-Space Quantization Error Projection
// =================================================================================================

struct llama_trismoe_subspace {
    int64_t d_in = 0;
    int64_t k_act = 0;
    double  captured_energy = 0.0;
    std::vector<double> H;       // [d_in, d_in] routed activation covariance X^T X / N
    std::vector<double> eigvals; // [d_in] descending (clamped >= 0)
    std::vector<double> V_act;   // [d_in, k_act] orthonormal active basis columns
    std::vector<double> P_act;   // [d_in, d_in] = V_act V_act^T
    std::vector<double> P_null;  // [d_in, d_in] = I - P_act
};

// Compute routed activation covariance H = (1 / n_tok) X^T X in FP64 from X [n_tok, d_in].
inline std::vector<double> llama_trismoe_activation_cov(
        const float * X,
        int64_t n_tok,
        int64_t d_in) {
    if (n_tok <= 0 || d_in <= 0 || X == nullptr) {
        throw std::invalid_argument("llama_trismoe_activation_cov: invalid shape or null X");
    }
    const size_t D = (size_t) d_in;
    std::vector<double> H(D * D, 0.0);
    const double inv_n = 1.0 / (double) n_tok;
    for (int64_t t = 0; t < n_tok; ++t) {
        const float * xt = X + t * d_in;
        for (size_t i = 0; i < D; ++i) {
            const double xi = (double) xt[i];
            for (size_t j = i; j < D; ++j) {
                H[i * D + j] += xi * (double) xt[j];
            }
        }
    }
    for (size_t i = 0; i < D; ++i) {
        H[i * D + i] *= inv_n;
        for (size_t j = i + 1; j < D; ++j) {
            const double v = H[i * D + j] * inv_n;
            H[i * D + j] = v;
            H[j * D + i] = v;
        }
    }
    return H;
}

// Build active/null subspace projectors from covariance H [d_in, d_in] capturing energy_thresh of variance.
inline llama_trismoe_subspace llama_trismoe_build_subspace(
        const std::vector<double> & H,
        int64_t d_in,
        double energy_thresh = 0.99,
        int64_t max_k_act = -1) {
    if (d_in <= 0 || (int64_t) H.size() != d_in * d_in) {
        throw std::invalid_argument("llama_trismoe_build_subspace: invalid covariance shape");
    }
    llama_trismoe_subspace sub;
    sub.d_in = d_in;
    sub.H = H;

    std::vector<double> eigvecs;
    llama_trismoe_sym_eigen_jacobi(H, d_in, sub.eigvals, eigvecs);

    double total_energy = 0.0;
    for (double & ev : sub.eigvals) {
        if (ev < 0.0) {
            ev = 0.0;
        }
        total_energy += ev;
    }

    const int64_t k_cap = (max_k_act > 0 && max_k_act < d_in) ? max_k_act : d_in;
    const double clamped_thresh = std::max(0.0, std::min(1.0, energy_thresh));
    int64_t k_act = 0;
    double accum = 0.0;
    if (total_energy > 1e-30) {
        for (int64_t i = 0; i < k_cap; ++i) {
            accum += sub.eigvals[(size_t) i];
            k_act = i + 1;
            if (accum / total_energy >= clamped_thresh) {
                break;
            }
        }
        sub.captured_energy = accum / total_energy;
    } else {
        sub.captured_energy = 0.0;
    }
    sub.k_act = k_act;

    const size_t D = (size_t) d_in;
    const size_t K = (size_t) k_act;
    sub.V_act.assign(D * K, 0.0);
    for (size_t r = 0; r < D; ++r) {
        for (size_t c = 0; c < K; ++c) {
            sub.V_act[r * K + c] = eigvecs[r * D + c];
        }
    }

    sub.P_act.assign(D * D, 0.0);
    for (size_t i = 0; i < D; ++i) {
        for (size_t j = i; j < D; ++j) {
            double s = 0.0;
            for (size_t c = 0; c < K; ++c) {
                s += sub.V_act[i * K + c] * sub.V_act[j * K + c];
            }
            sub.P_act[i * D + j] = s;
            sub.P_act[j * D + i] = s;
        }
    }

    sub.P_null.assign(D * D, 0.0);
    for (size_t i = 0; i < D; ++i) {
        for (size_t j = 0; j < D; ++j) {
            sub.P_null[i * D + j] = (i == j ? 1.0 : 0.0) - sub.P_act[i * D + j];
        }
    }
    return sub;
}

// Convenience overload building subspace directly from routed activations X [n_tok, d_in].
inline llama_trismoe_subspace llama_trismoe_build_subspace_from_activations(
        const float * X,
        int64_t n_tok,
        int64_t d_in,
        double energy_thresh = 0.99,
        int64_t max_k_act = -1) {
    const std::vector<double> H = llama_trismoe_activation_cov(X, n_tok, d_in);
    return llama_trismoe_build_subspace(H, d_in, energy_thresh, max_k_act);
}

// Compute exact activation-weighted Frobenius error ||(W - W_hat) H^{1/2}||_F = sqrt(tr(E H E^T)).
inline double llama_trismoe_weighted_error(
        const float * W,
        const float * W_hat,
        int64_t d_out,
        int64_t d_in,
        const std::vector<double> & H) {
    const size_t D = (size_t) d_in;
    double err2 = 0.0;
    std::vector<double> e(D), eh(D);
    for (int64_t r = 0; r < d_out; ++r) {
        const float * wr = W + r * d_in;
        const float * qr = W_hat + r * d_in;
        for (size_t i = 0; i < D; ++i) {
            e[i] = (double) wr[i] - (double) qr[i];
        }
        for (size_t i = 0; i < D; ++i) {
            double s = 0.0;
            const double * hrow = H.data() + i * D;
            for (size_t j = 0; j < D; ++j) {
                s += hrow[j] * e[j];
            }
            eh[i] = s;
        }
        for (size_t i = 0; i < D; ++i) {
            err2 += e[i] * eh[i];
        }
    }
    return std::sqrt(std::max(0.0, err2));
}

// Right-multiply row-major matrix A [d_out, d_in] by P [d_in, d_in] -> float [d_out, d_in].
inline std::vector<float> llama_trismoe_right_project(
        const float * A,
        int64_t d_out,
        int64_t d_in,
        const std::vector<double> & P) {
    const size_t D = (size_t) d_in;
    std::vector<float> out((size_t) (d_out * d_in), 0.0f);
    for (int64_t r = 0; r < d_out; ++r) {
        const float * ar = A + r * d_in;
        float * dst = out.data() + r * d_in;
        for (size_t j = 0; j < D; ++j) {
            double s = 0.0;
            for (size_t k = 0; k < D; ++k) {
                s += (double) ar[k] * P[k * D + j];
            }
            dst[j] = (float) s;
        }
    }
    return out;
}

// Exact null-space error projection:
//   W_adj = W + (W_hat - W) P_null = W_hat + (W - W_hat) P_act.
// Satisfies W_adj P_act == W P_act (zero error in active subspace) while matching W_hat in P_null.
inline std::vector<float> llama_trismoe_nullspace_project(
        const float * W,
        const float * W_hat,
        int64_t d_out,
        int64_t d_in,
        const llama_trismoe_subspace & sub) {
    if (d_in != sub.d_in) {
        throw std::invalid_argument("llama_trismoe_nullspace_project: d_in mismatch");
    }
    const size_t D = (size_t) d_in;
    std::vector<float> W_adj((size_t) (d_out * d_in), 0.0f);
    std::vector<double> diff(D);
    for (int64_t r = 0; r < d_out; ++r) {
        const float * wr = W + r * d_in;
        const float * qr = W_hat + r * d_in;
        for (size_t k = 0; k < D; ++k) {
            diff[k] = (double) qr[k] - (double) wr[k];
        }
        float * dst = W_adj.data() + r * d_in;
        for (size_t j = 0; j < D; ++j) {
            double proj = 0.0;
            for (size_t k = 0; k < D; ++k) {
                proj += diff[k] * sub.P_null[k * D + j];
            }
            dst[j] = (float) ((double) wr[j] + proj);
        }
    }
    return W_adj;
}

// Rank-r active-subspace residual compensation:
// Approximates (W - W_hat) P_act as L [d_out, r] * R [r, d_in] using top-r right active eigenmodes
// so W_eff = W_hat + L R cancels residual quantization error in the active subspace.
struct llama_trismoe_residual_comp {
    int64_t d_out = 0;
    int64_t d_in  = 0;
    int64_t rank  = 0;
    std::vector<float> L; // [d_out, rank]
    std::vector<float> R; // [rank, d_in]
};

inline llama_trismoe_residual_comp llama_trismoe_active_residual_comp(
        const float * W,
        const float * W_hat,
        int64_t d_out,
        int64_t d_in,
        const llama_trismoe_subspace & sub,
        int64_t rank) {
    if (d_in != sub.d_in) {
        throw std::invalid_argument("llama_trismoe_active_residual_comp: d_in mismatch");
    }
    const int64_t r_eff = std::max<int64_t>(0, std::min<int64_t>(rank, sub.k_act));
    llama_trismoe_residual_comp comp;
    comp.d_out = d_out;
    comp.d_in  = d_in;
    comp.rank  = r_eff;
    if (r_eff == 0) {
        return comp;
    }

    const size_t D = (size_t) d_in;
    const size_t K = (size_t) sub.k_act;
    const size_t R = (size_t) r_eff;

    // E_v = (W - W_hat) V_act [d_out, k_act]
    std::vector<double> Ev((size_t) d_out * K, 0.0);
    for (int64_t i = 0; i < d_out; ++i) {
        const float * wr = W + i * d_in;
        const float * qr = W_hat + i * d_in;
        for (size_t c = 0; c < K; ++c) {
            double s = 0.0;
            for (size_t j = 0; j < D; ++j) {
                s += ((double) wr[j] - (double) qr[j]) * sub.V_act[j * K + c];
            }
            Ev[(size_t) i * K + c] = s;
        }
    }

    // Weight columns by sqrt(eigval) so SVD prioritizes high-variance activation directions.
    std::vector<double> w_sqrt(K, 1.0);
    for (size_t c = 0; c < K; ++c) {
        w_sqrt[c] = std::sqrt(std::max(1e-12, sub.eigvals[c]));
    }
    std::vector<double> G(K * K, 0.0);
    for (size_t a = 0; a < K; ++a) {
        for (size_t b = a; b < K; ++b) {
            double s = 0.0;
            for (int64_t i = 0; i < d_out; ++i) {
                s += Ev[(size_t) i * K + a] * Ev[(size_t) i * K + b];
            }
            s *= w_sqrt[a] * w_sqrt[b];
            G[a * K + b] = s;
            G[b * K + a] = s;
        }
    }

    std::vector<double> gvals, gvecs;
    llama_trismoe_sym_eigen_jacobi(G, (int64_t) K, gvals, gvecs);

    // Right factor in V_act coordinates: Q_r [K, R] = diag(1/w_sqrt) * gvecs[:, :R]
    // Orthonormalize columns of Q_r via modified Gram-Schmidt in V_act space for exact projection.
    std::vector<double> Q(K * R, 0.0);
    for (size_t m = 0; m < R; ++m) {
        for (size_t c = 0; c < K; ++c) {
            Q[c * R + m] = gvecs[c * K + m] / w_sqrt[c];
        }
        for (size_t prev = 0; prev < m; ++prev) {
            double dot = 0.0;
            for (size_t c = 0; c < K; ++c) {
                dot += Q[c * R + m] * Q[c * R + prev];
            }
            for (size_t c = 0; c < K; ++c) {
                Q[c * R + m] -= dot * Q[c * R + prev];
            }
        }
        double n2 = 0.0;
        for (size_t c = 0; c < K; ++c) {
            n2 += Q[c * R + m] * Q[c * R + m];
        }
        const double inv_n = (n2 > 1e-30) ? (1.0 / std::sqrt(n2)) : 0.0;
        for (size_t c = 0; c < K; ++c) {
            Q[c * R + m] *= inv_n;
        }
    }

    // R [rank, d_in] = Q^T V_act^T, L [d_out, rank] = Ev * Q
    comp.R.assign(R * D, 0.0f);
    for (size_t m = 0; m < R; ++m) {
        for (size_t j = 0; j < D; ++j) {
            double s = 0.0;
            for (size_t c = 0; c < K; ++c) {
                s += Q[c * R + m] * sub.V_act[j * K + c];
            }
            comp.R[m * D + j] = (float) s;
        }
    }
    comp.L.assign((size_t) d_out * R, 0.0f);
    for (int64_t i = 0; i < d_out; ++i) {
        for (size_t m = 0; m < R; ++m) {
            double s = 0.0;
            for (size_t c = 0; c < K; ++c) {
                s += Ev[(size_t) i * K + c] * Q[c * R + m];
            }
            comp.L[(size_t) i * R + m] = (float) s;
        }
    }
    return comp;
}

inline std::vector<float> llama_trismoe_apply_residual_comp(
        const float * W_hat,
        const llama_trismoe_residual_comp & comp) {
    std::vector<float> out(W_hat, W_hat + (size_t) (comp.d_out * comp.d_in));
    for (int64_t i = 0; i < comp.d_out; ++i) {
        for (int64_t j = 0; j < comp.d_in; ++j) {
            double s = (double) out[(size_t) (i * comp.d_in + j)];
            for (int64_t m = 0; m < comp.rank; ++m) {
                s += (double) comp.L[(size_t) (i * comp.rank + m)]
                   * (double) comp.R[(size_t) (m * comp.d_in + j)];
            }
            out[(size_t) (i * comp.d_in + j)] = (float) s;
        }
    }
    return out;
}

struct llama_trismoe_quant_opts {
    int    n_iters         = 24;
    double step_size       = 0.7;
    bool   refit_row_scale = true; // optional H-optimal row scale refit on quantized pattern
};

struct llama_trismoe_quant_result {
    std::vector<float> W_hat;
    double err_naive     = 0.0;
    double err_projected = 0.0;
    int    best_iter     = 0;
};

// Iterative null-space-projected quantization:
// Finds a quantized matrix W_hat = Q(Z) whose quantization error E = W - W_hat lies primarily in
// P_null = I - P_act, minimizing exact activation-weighted error ||(W - W_hat) H^{1/2}||_F.
// Combines active-subspace error feedback Z <- Z + eta * (W - W_hat) P_act with exact alternating
// projection W_adj = W + (W_hat - W) P_null and optional H-optimal row-wise scale refitting.
inline llama_trismoe_quant_result llama_trismoe_quantize_nullspace(
        const float * W,
        int64_t d_out,
        int64_t d_in,
        const llama_trismoe_subspace & sub,
        const std::function<std::vector<float>(const float *, int64_t, int64_t)> & quant_fn,
        const llama_trismoe_quant_opts & opts = {}) {
    if (W == nullptr || d_out <= 0 || d_in <= 0 || d_in != sub.d_in) {
        throw std::invalid_argument("llama_trismoe_quantize_nullspace: invalid arguments");
    }
    const size_t D = (size_t) d_in;
    const size_t total = (size_t) (d_out * d_in);

    // Optional exact H-norm row-wise scale refit: alpha_r = (w_r H q_r^T) / (q_r H q_r^T).
    auto maybe_refit = [&](std::vector<float> & Qw) {
        if (!opts.refit_row_scale) {
            return;
        }
        std::vector<double> Hq(D);
        for (int64_t r = 0; r < d_out; ++r) {
            const float * wr = W + r * d_in;
            float * qr = Qw.data() + r * d_in;
            for (size_t i = 0; i < D; ++i) {
                double s = 0.0;
                const double * hrow = sub.H.data() + i * D;
                for (size_t j = 0; j < D; ++j) {
                    s += hrow[j] * (double) qr[j];
                }
                Hq[i] = s;
            }
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < D; ++i) {
                num += (double) wr[i] * Hq[i];
                den += (double) qr[i] * Hq[i];
            }
            if (den > 1e-24 && num > 0.0) {
                const float alpha = (float) (num / den);
                for (size_t i = 0; i < D; ++i) {
                    qr[i] *= alpha;
                }
            }
        }
    };

    llama_trismoe_quant_result res;
    std::vector<float> W_naive = quant_fn(W, d_out, d_in);
    res.err_naive = llama_trismoe_weighted_error(W, W_naive.data(), d_out, d_in, sub.H);
    res.W_hat = W_naive;
    res.err_projected = res.err_naive;
    res.best_iter = -1;

    // Candidate 0: direct refit on naive quantization
    if (opts.refit_row_scale) {
        std::vector<float> cand = W_naive;
        maybe_refit(cand);
        const double e = llama_trismoe_weighted_error(W, cand.data(), d_out, d_in, sub.H);
        if (e < res.err_projected) {
            res.err_projected = e;
            res.W_hat = std::move(cand);
            res.best_iter = 0;
        }
    }

    // Initialize latent pre-quantization matrix Z = W P_act (removes null-space noise before Q).
    std::vector<float> Z = llama_trismoe_right_project(W, d_out, d_in, sub.P_act);
    std::vector<double> diff(D);

    const int n_iters = std::max(1, opts.n_iters);
    for (int it = 0; it < n_iters; ++it) {
        std::vector<float> Qz = quant_fn(Z.data(), d_out, d_in);
        std::vector<float> Qz_eval = Qz;
        maybe_refit(Qz_eval);
        const double e_qz = llama_trismoe_weighted_error(W, Qz_eval.data(), d_out, d_in, sub.H);
        if (e_qz < res.err_projected) {
            res.err_projected = e_qz;
            res.W_hat = Qz_eval;
            res.best_iter = it + 1;
        }

        // Also evaluate exact alternating projection W_adj = W + (Qz - W) P_null.
        std::vector<float> W_adj = llama_trismoe_nullspace_project(W, Qz_eval.data(), d_out, d_in, sub);
        std::vector<float> Q_adj = quant_fn(W_adj.data(), d_out, d_in);
        maybe_refit(Q_adj);
        const double e_adj = llama_trismoe_weighted_error(W, Q_adj.data(), d_out, d_in, sub.H);
        if (e_adj < res.err_projected) {
            res.err_projected = e_adj;
            res.W_hat = std::move(Q_adj);
            res.best_iter = it + 1;
        }

        // Active-subspace error feedback: Z <- Z + eta * (W - Qz_eval) P_act
        // Accumulates active-subspace residual in Z while leaving null-space error unpenalized.
        const double eta = opts.step_size * (1.0 - 0.5 * (double) it / (double) n_iters);
        for (int64_t r = 0; r < d_out; ++r) {
            const float * wr = W + r * d_in;
            const float * qr = Qz_eval.data() + r * d_in;
            for (size_t k = 0; k < D; ++k) {
                diff[k] = (double) wr[k] - (double) qr[k];
            }
            float * zr = Z.data() + r * d_in;
            for (size_t j = 0; j < D; ++j) {
                double proj = 0.0;
                for (size_t k = 0; k < D; ++k) {
                    proj += diff[k] * sub.P_act[k * D + j];
                }
                zr[j] = (float) ((double) zr[j] + eta * proj);
            }
        }
    }

    // Suppress unused variable warning on total if needed.
    (void) total;
    return res;
}

// =================================================================================================
// 2. Unquantized Shared Spectral Backbone + Ultra-Low-Bit Per-Expert Deltas
// =================================================================================================

struct llama_trismoe_shared_backbone_result {
    int64_t n_experts = 0;
    int64_t d_out     = 0;
    int64_t d_in      = 0;
    int64_t r_shared  = 0;

    std::vector<float> B_shared;    // [r_shared, d_in] orthonormal shared right spectral basis
    std::vector<float> U_shared;    // [n_experts, d_out, r_shared] per-expert basis coefficients
    std::vector<float> W_deltas_q;  // [n_experts, d_out, d_in] quantized per-expert deltas
    std::vector<float> W_recon;     // [n_experts, d_out, d_in] = U_shared * B_shared + W_deltas_q

    double mse_total      = 0.0;
    double backbone_bpw   = 0.0; // assuming FP16 storage for B_shared & U_shared
    double delta_bpw      = 0.0; // user-declared bits/weight of delta quantizer + FP16 row scale
    double total_bpw      = 0.0;
};

// Estimate total bytes of the unquantized FP16 shared spectral backbone across a full MoE model
// (e.g. 42 layers x 3 projections x 288 experts at d_out=2048, d_in=4096, r_shared=16 -> ~2.38 GiB < 4 GiB).
inline uint64_t llama_trismoe_estimate_backbone_bytes(
        int64_t n_layers,
        int64_t n_experts,
        int64_t n_projs_per_layer,
        int64_t d_out,
        int64_t d_in,
        int64_t r_shared,
        int bytes_per_elem = 2) {
    const uint64_t b_elems = (uint64_t) r_shared * (uint64_t) d_in;
    const uint64_t u_elems = (uint64_t) n_experts * (uint64_t) d_out * (uint64_t) r_shared;
    return (uint64_t) n_layers * (uint64_t) n_projs_per_layer * (b_elems + u_elems) * (uint64_t) bytes_per_elem;
}

// Extract shared spectral backbone B_shared [r_shared, d_in] + U_shared [E, d_out, r_shared]
// across E experts W_stack [E, d_out, d_in] and quantize the per-expert residuals Delta_e.
inline llama_trismoe_shared_backbone_result llama_trismoe_shared_backbone(
        const float * W_stack,
        int64_t n_experts,
        int64_t d_out,
        int64_t d_in,
        int64_t r_shared,
        const std::function<std::vector<float>(const float *, int64_t, int64_t)> & delta_quant_fn = nullptr,
        double delta_bits_per_weight = 1.0,
        int backbone_bits_per_elem = 16) {
    if (W_stack == nullptr || n_experts <= 0 || d_out <= 0 || d_in <= 0 || r_shared < 0) {
        throw std::invalid_argument("llama_trismoe_shared_backbone: invalid arguments");
    }
    const int64_t r_eff = std::min<int64_t>(r_shared, d_in);
    const size_t D = (size_t) d_in;
    const size_t R = (size_t) r_eff;
    const size_t mat_elems = (size_t) (d_out * d_in);

    llama_trismoe_shared_backbone_result res;
    res.n_experts = n_experts;
    res.d_out     = d_out;
    res.d_in      = d_in;
    res.r_shared  = r_eff;

    // Pooled Gram matrix G = sum_{e=0}^{E-1} W_e^T W_e [d_in, d_in] in FP64.
    if (r_eff > 0) {
        std::vector<double> G(D * D, 0.0);
        for (int64_t e = 0; e < n_experts; ++e) {
            const float * We = W_stack + (size_t) e * mat_elems;
            for (int64_t row = 0; row < d_out; ++row) {
                const float * wr = We + row * d_in;
                for (size_t i = 0; i < D; ++i) {
                    const double wi = (double) wr[i];
                    for (size_t j = i; j < D; ++j) {
                        G[i * D + j] += wi * (double) wr[j];
                    }
                }
            }
        }
        for (size_t i = 0; i < D; ++i) {
            for (size_t j = i + 1; j < D; ++j) {
                G[j * D + i] = G[i * D + j];
            }
        }

        std::vector<double> eigvals, eigvecs;
        llama_trismoe_sym_eigen_jacobi(G, d_in, eigvals, eigvecs);

        res.B_shared.assign(R * D, 0.0f);
        for (size_t k = 0; k < R; ++k) {
            for (size_t j = 0; j < D; ++j) {
                res.B_shared[k * D + j] = (float) eigvecs[j * D + k];
            }
        }
    }

    res.U_shared.assign((size_t) n_experts * (size_t) d_out * R, 0.0f);
    res.W_deltas_q.assign((size_t) n_experts * mat_elems, 0.0f);
    res.W_recon.assign((size_t) n_experts * mat_elems, 0.0f);

    auto qfn = delta_quant_fn
        ? delta_quant_fn
        : std::function<std::vector<float>(const float *, int64_t, int64_t)>(llama_trismoe_quant_1bit_rowwise);

    double sq_err = 0.0;
    std::vector<float> delta_e(mat_elems, 0.0f);
    std::vector<float> shared_e(mat_elems, 0.0f);

    for (int64_t e = 0; e < n_experts; ++e) {
        const float * We = W_stack + (size_t) e * mat_elems;
        float * Ue = res.U_shared.data() + (size_t) e * (size_t) d_out * R;

        // U_e = W_e @ B_shared^T [d_out, r_eff]
        for (int64_t i = 0; i < d_out; ++i) {
            const float * wr = We + i * d_in;
            for (size_t k = 0; k < R; ++k) {
                const float * bk = res.B_shared.data() + k * D;
                double s = 0.0;
                for (size_t j = 0; j < D; ++j) {
                    s += (double) wr[j] * (double) bk[j];
                }
                Ue[(size_t) i * R + k] = (float) s;
            }
        }

        // shared_e = U_e @ B_shared [d_out, d_in], delta_e = W_e - shared_e
        for (int64_t i = 0; i < d_out; ++i) {
            const float * wr = We + i * d_in;
            for (size_t j = 0; j < D; ++j) {
                double s = 0.0;
                for (size_t k = 0; k < R; ++k) {
                    s += (double) Ue[(size_t) i * R + k] * (double) res.B_shared[k * D + j];
                }
                shared_e[(size_t) i * D + j] = (float) s;
                delta_e[(size_t) i * D + j]  = (float) ((double) wr[j] - s);
            }
        }

        const std::vector<float> dq = qfn(delta_e.data(), d_out, d_in);
        float * dst_dq = res.W_deltas_q.data() + (size_t) e * mat_elems;
        float * dst_rc = res.W_recon.data() + (size_t) e * mat_elems;
        for (size_t idx = 0; idx < mat_elems; ++idx) {
            dst_dq[idx] = dq[idx];
            dst_rc[idx] = shared_e[idx] + dq[idx];
            const double diff = (double) We[idx] - (double) dst_rc[idx];
            sq_err += diff * diff;
        }
    }

    const double total_weights = (double) n_experts * (double) d_out * (double) d_in;
    const double backbone_bits = (double) (R * D + (size_t) n_experts * (size_t) d_out * R) * (double) backbone_bits_per_elem;
    const double row_scale_bpw = 16.0 / (double) d_in; // FP16 row scale for quantized deltas
    res.mse_total    = sq_err / total_weights;
    res.backbone_bpw = backbone_bits / total_weights;
    res.delta_bpw    = delta_bits_per_weight + row_scale_bpw;
    res.total_bpw    = res.backbone_bpw + res.delta_bpw;
    return res;
}

// =================================================================================================
// 3. KBVQ-MoE Channel-Wise Affine & Bias Correction
// =================================================================================================

// Closed-form channel-wise bias b_corr [d_out] minimizing weighted MSE between teacher Y_t and
// quantized Y_q [n_tok, d_out]:
//   b_corr[j] = sum_t w_t * (Y_t[t, j] - Y_q[t, j]) / sum_t w_t.
inline std::vector<float> llama_kbvq_fit_channel_bias(
        const float * Y_t,
        const float * Y_q,
        int64_t n_tok,
        int64_t d_out,
        const float * routing_weights = nullptr) {
    if (Y_t == nullptr || Y_q == nullptr || n_tok <= 0 || d_out <= 0) {
        throw std::invalid_argument("llama_kbvq_fit_channel_bias: invalid arguments");
    }
    std::vector<double> sum_diff((size_t) d_out, 0.0);
    double sum_w = 0.0;
    for (int64_t t = 0; t < n_tok; ++t) {
        const double wt = routing_weights ? (double) routing_weights[t] : 1.0;
        if (wt <= 0.0) {
            continue;
        }
        sum_w += wt;
        const float * yt = Y_t + t * d_out;
        const float * yq = Y_q + t * d_out;
        for (int64_t j = 0; j < d_out; ++j) {
            sum_diff[(size_t) j] += wt * ((double) yt[j] - (double) yq[j]);
        }
    }
    std::vector<float> b_corr((size_t) d_out, 0.0f);
    if (sum_w > 1e-30) {
        const double inv_w = 1.0 / sum_w;
        for (int64_t j = 0; j < d_out; ++j) {
            b_corr[(size_t) j] = (float) (sum_diff[(size_t) j] * inv_w);
        }
    }
    return b_corr;
}

// Closed-form channel-wise bias directly from weight error and mean routed activation mu_x [d_in]:
//   b_corr = (W_e - W_hat_e) * mu_x.
inline std::vector<float> llama_kbvq_fit_channel_bias_from_mean(
        const float * W,
        const float * W_hat,
        const float * mu_x,
        int64_t d_out,
        int64_t d_in) {
    if (W == nullptr || W_hat == nullptr || mu_x == nullptr || d_out <= 0 || d_in <= 0) {
        throw std::invalid_argument("llama_kbvq_fit_channel_bias_from_mean: invalid arguments");
    }
    std::vector<float> b_corr((size_t) d_out, 0.0f);
    for (int64_t r = 0; r < d_out; ++r) {
        const float * wr = W + r * d_in;
        const float * qr = W_hat + r * d_in;
        double s = 0.0;
        for (int64_t c = 0; c < d_in; ++c) {
            s += ((double) wr[c] - (double) qr[c]) * (double) mu_x[c];
        }
        b_corr[(size_t) r] = (float) s;
    }
    return b_corr;
}

struct llama_kbvq_channel_affine {
    std::vector<float> scale; // [d_out]
    std::vector<float> bias;  // [d_out]
};

// Closed-form channel-wise affine calibration Y_corr[:, j] = scale[j] * Y_q[:, j] + bias[j]
// minimizing weighted MSE against Y_t [n_tok, d_out].
inline llama_kbvq_channel_affine llama_kbvq_fit_channel_affine(
        const float * Y_t,
        const float * Y_q,
        int64_t n_tok,
        int64_t d_out,
        const float * routing_weights = nullptr,
        double ridge = 1e-12) {
    if (Y_t == nullptr || Y_q == nullptr || n_tok <= 0 || d_out <= 0) {
        throw std::invalid_argument("llama_kbvq_fit_channel_affine: invalid arguments");
    }
    const size_t D = (size_t) d_out;
    std::vector<double> mean_t(D, 0.0), mean_q(D, 0.0);
    double sum_w = 0.0;
    for (int64_t t = 0; t < n_tok; ++t) {
        const double wt = routing_weights ? (double) routing_weights[t] : 1.0;
        if (wt <= 0.0) {
            continue;
        }
        sum_w += wt;
        const float * yt = Y_t + t * d_out;
        const float * yq = Y_q + t * d_out;
        for (size_t j = 0; j < D; ++j) {
            mean_t[j] += wt * (double) yt[j];
            mean_q[j] += wt * (double) yq[j];
        }
    }
    llama_kbvq_channel_affine res;
    res.scale.assign(D, 1.0f);
    res.bias.assign(D, 0.0f);
    if (sum_w <= 1e-30) {
        return res;
    }
    const double inv_w = 1.0 / sum_w;
    for (size_t j = 0; j < D; ++j) {
        mean_t[j] *= inv_w;
        mean_q[j] *= inv_w;
    }

    std::vector<double> cov_tq(D, 0.0), var_q(D, 0.0);
    for (int64_t t = 0; t < n_tok; ++t) {
        const double wt = routing_weights ? (double) routing_weights[t] : 1.0;
        if (wt <= 0.0) {
            continue;
        }
        const float * yt = Y_t + t * d_out;
        const float * yq = Y_q + t * d_out;
        for (size_t j = 0; j < D; ++j) {
            const double dt = (double) yt[j] - mean_t[j];
            const double dq = (double) yq[j] - mean_q[j];
            cov_tq[j] += wt * dt * dq;
            var_q[j]  += wt * dq * dq;
        }
    }
    for (size_t j = 0; j < D; ++j) {
        const double vq = var_q[j] * inv_w;
        const double ctq = cov_tq[j] * inv_w;
        const double a = (vq > ridge) ? (ctq / (vq + ridge)) : 1.0;
        const double b = mean_t[j] - a * mean_q[j];
        res.scale[j] = (float) a;
        res.bias[j]  = (float) b;
    }
    return res;
}

inline void llama_kbvq_apply_channel_bias(
        float * Y_q,
        int64_t n_tok,
        int64_t d_out,
        const float * b_corr) {
    for (int64_t t = 0; t < n_tok; ++t) {
        float * yq = Y_q + t * d_out;
        for (int64_t j = 0; j < d_out; ++j) {
            yq[j] += b_corr[j];
        }
    }
}

inline void llama_kbvq_apply_channel_affine(
        float * Y_q,
        int64_t n_tok,
        int64_t d_out,
        const llama_kbvq_channel_affine & aff) {
    for (int64_t t = 0; t < n_tok; ++t) {
        float * yq = Y_q + t * d_out;
        for (int64_t j = 0; j < d_out; ++j) {
            yq[j] = aff.scale[(size_t) j] * yq[j] + aff.bias[(size_t) j];
        }
    }
}
