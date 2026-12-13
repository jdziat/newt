// Native C++ Activation-Aware / Whitened Dual-SVID Initialization for LittleBit QAT.
//
// Supports:
//   - LB_WHITEN_NONE:     standard Dual-SVID minimizing ||W - W_hat||_F
//   - LB_WHITEN_DIAG:     ASVD / AWQ diagonal activation scaling S = diag(RMS(x)^alpha),
//                         folding S^{-1} into LittleBit's existing input scale `g` (0 extra ops/bytes)
//   - LB_WHITEN_CHOLESKY: SVD-LLM / IO-SVD full activation covariance whitening H = X X^T = L L^T,
//                         Dual-SVID on W_tilde = W L, unwhitening V_eff = L^{-T} V_tilde, and
//                         exact Hessian-weighted alternating least squares refinement on (h, g)
//   - Optional FWHT Hadamard incoherence preprocessing (llama-quest-hadamard.h)
//   - Optional RCO per-layer BPW schedule (llama-gsq-rco.h)
//   - Full native GGUF latent writer producing latents readable by `llama-lbqat train --init-from`

#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include "llama-lbqat-model.h"
#include "llama-lbqat-train.h"
#include "llama-gsq-rco.h"
#include "llama-quest-hadamard.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

enum llama_lb_whiten_mode {
    LB_WHITEN_NONE     = 0,
    LB_WHITEN_DIAG     = 1, // ASVD / AWQ diagonal RMS(x)^alpha
    LB_WHITEN_CHOLESKY = 2, // SVD-LLM / IO-SVD Cholesky H = L L^T
};

static inline llama_lb_whiten_mode llama_lb_whiten_from_name(const std::string & s) {
    if (s.empty() || s == "none") return LB_WHITEN_NONE;
    if (s == "diag" || s == "asvd") return LB_WHITEN_DIAG;
    if (s == "cholesky" || s == "svdllm") return LB_WHITEN_CHOLESKY;
    throw std::runtime_error("lbqat: unknown --init-whiten '" + s + "' (expected none, diag, cholesky)");
}

// LittleBit rank chooser matching scripts/littlebit/littlebit.py:
//   Each path stores (d_out + d_in) * r bits of signs + 16*(d_out + d_in + r) bits of F16 scales.
//   With residual (2 paths of rank r), bit cost per weight is ~ 2 * (d_out + d_in) * r / (d_out * d_in).
inline int64_t llama_lb_choose_rank(int64_t d_out, int64_t d_in, double bpw, bool residual) {
    const int n_paths = residual ? 2 : 1;
    const double scale_bits = (double) n_paths * 16.0 * (double) (d_out + d_in);
    const double avail_bits = std::max(0.0, bpw * (double) d_out * (double) d_in - scale_bits);
    const double bits_per_rank = (double) n_paths * ((double) (d_out + d_in) + 16.0);
    int64_t r = (int64_t) std::llround(avail_bits / std::max(bits_per_rank, 1.0));
    r = ((r + 4) / 8) * 8;
    r = std::max<int64_t>(8, std::min<int64_t>(r, std::min(d_out, d_in)));
    // Keep multiple of 8 when min(d_out, d_in) >= 8
    if (r >= 8) r = (r / 8) * 8;
    return std::max<int64_t>(1, r);
}

// =================================================================================================
// 1. Dense Linear Algebra Primitives (Jacobi SymEig, Randomized/Exact Thin SVD, Cholesky)
// =================================================================================================

// Cyclic Jacobi symmetric eigendecomposition of `A [n, n]` (row-major, destroyed).
// Returns eigenvalues sorted descending and corresponding eigenvector columns in `V [n, n]` (`V[row*n + col]`).
inline void llama_sym_eig_jacobi(std::vector<double> & A, int64_t n, std::vector<double> & eigvals, std::vector<double> & V, int max_sweeps = 60) {
    V.assign((size_t) (n * n), 0.0);
    for (int64_t i = 0; i < n; ++i) V[(size_t) (i * n + i)] = 1.0;
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        double off = 0.0;
        for (int64_t p = 0; p < n; ++p)
            for (int64_t q = p + 1; q < n; ++q)
                off += std::fabs(A[(size_t) (p * n + q)]);
        if (off < 1e-13 * (double) (n * n)) break;
        for (int64_t p = 0; p < n; ++p) {
            for (int64_t q = p + 1; q < n; ++q) {
                const double apq = A[(size_t) (p * n + q)];
                if (std::fabs(apq) < 1e-15) continue;
                const double app = A[(size_t) (p * n + p)];
                const double aqq = A[(size_t) (q * n + q)];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t   = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                                : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double c   = 1.0 / std::sqrt(1.0 + t * t);
                const double s   = t * c;
                A[(size_t) (p * n + p)] = app - t * apq;
                A[(size_t) (q * n + q)] = aqq + t * apq;
                A[(size_t) (p * n + q)] = 0.0;
                A[(size_t) (q * n + p)] = 0.0;
                for (int64_t r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    const double arp = A[(size_t) (r * n + p)];
                    const double arq = A[(size_t) (r * n + q)];
                    A[(size_t) (r * n + p)] = A[(size_t) (p * n + r)] = c * arp - s * arq;
                    A[(size_t) (r * n + q)] = A[(size_t) (q * n + r)] = s * arp + c * arq;
                }
                for (int64_t r = 0; r < n; ++r) {
                    const double vrp = V[(size_t) (r * n + p)];
                    const double vrq = V[(size_t) (r * n + q)];
                    V[(size_t) (r * n + p)] = c * vrp - s * vrq;
                    V[(size_t) (r * n + q)] = s * vrp + c * vrq;
                }
            }
        }
    }
    std::vector<int64_t> ord((size_t) n);
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](int64_t a, int64_t b) {
        return A[(size_t) (a * n + a)] > A[(size_t) (b * n + b)];
    });
    eigvals.resize((size_t) n);
    std::vector<double> Vs((size_t) (n * n));
    for (int64_t j = 0; j < n; ++j) {
        eigvals[(size_t) j] = A[(size_t) (ord[(size_t) j] * n + ord[(size_t) j])];
        for (int64_t i = 0; i < n; ++i) Vs[(size_t) (i * n + j)] = V[(size_t) (i * n + ord[(size_t) j])];
    }
    V.swap(Vs);
}

// Thin SVD of `M [m, n]` (row-major) keeping top `r <= min(m, n)` components:
//   M ≈ U * diag(S) * V^T, with U [m, r], S [r], V [n, r] (all row-major).
// Uses exact Gram eigendecomposition when min(m, n) <= 128, or randomized range finder with subspace iteration otherwise.
inline void llama_thin_svd(
        const float * M, int64_t m, int64_t n, int64_t r,
        std::vector<float> & U_out, std::vector<float> & S_out, std::vector<float> & V_out,
        uint64_t seed = 1337) {
    r = std::min(r, std::min(m, n));
    U_out.assign((size_t) (m * r), 0.0f);
    S_out.assign((size_t) r, 0.0f);
    V_out.assign((size_t) (n * r), 0.0f);

    if (std::min(m, n) <= 128) {
        if (m <= n) {
            std::vector<double> G((size_t) (m * m), 0.0);
            for (int64_t i = 0; i < m; ++i) {
                for (int64_t j = i; j < m; ++j) {
                    double dot = 0.0;
                    for (int64_t k = 0; k < n; ++k) dot += (double) M[i * n + k] * (double) M[j * n + k];
                    G[(size_t) (i * m + j)] = G[(size_t) (j * m + i)] = dot;
                }
            }
            std::vector<double> ev, Ufull;
            llama_sym_eig_jacobi(G, m, ev, Ufull);
            for (int64_t j = 0; j < r; ++j) {
                const double s = std::sqrt(std::max(0.0, ev[(size_t) j]));
                S_out[(size_t) j] = (float) s;
                for (int64_t i = 0; i < m; ++i) U_out[(size_t) (i * r + j)] = (float) Ufull[(size_t) (i * m + j)];
                if (s > 1e-12) {
                    for (int64_t k = 0; k < n; ++k) {
                        double v = 0.0;
                        for (int64_t i = 0; i < m; ++i) v += (double) M[i * n + k] * Ufull[(size_t) (i * m + j)];
                        V_out[(size_t) (k * r + j)] = (float) (v / s);
                    }
                }
            }
        } else {
            std::vector<double> G((size_t) (n * n), 0.0);
            for (int64_t i = 0; i < n; ++i) {
                for (int64_t j = i; j < n; ++j) {
                    double dot = 0.0;
                    for (int64_t k = 0; k < m; ++k) dot += (double) M[k * n + i] * (double) M[k * n + j];
                    G[(size_t) (i * n + j)] = G[(size_t) (j * n + i)] = dot;
                }
            }
            std::vector<double> ev, Vfull;
            llama_sym_eig_jacobi(G, n, ev, Vfull);
            for (int64_t j = 0; j < r; ++j) {
                const double s = std::sqrt(std::max(0.0, ev[(size_t) j]));
                S_out[(size_t) j] = (float) s;
                for (int64_t i = 0; i < n; ++i) V_out[(size_t) (i * r + j)] = (float) Vfull[(size_t) (i * n + j)];
                if (s > 1e-12) {
                    for (int64_t k = 0; k < m; ++k) {
                        double u = 0.0;
                        for (int64_t i = 0; i < n; ++i) u += (double) M[k * n + i] * Vfull[(size_t) (i * n + j)];
                        U_out[(size_t) (k * r + j)] = (float) (u / s);
                    }
                }
            }
        }
        return;
    }

    // Randomized range finder (Halko-Martinsson-Tropp) with 2 power iterations for larger matrices
    const int64_t k = std::min(std::min(m, n), r + 8);
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<double> Q((size_t) (m * k), 0.0), Z((size_t) (n * k), 0.0);
    for (int64_t i = 0; i < n * k; ++i) Z[(size_t) i] = nd(rng);

    auto mgs = [](std::vector<double> & A, int64_t rows, int64_t cols) {
        for (int64_t j = 0; j < cols; ++j) {
            for (int pass = 0; pass < 2; ++pass) {
                for (int64_t p = 0; p < j; ++p) {
                    double dot = 0.0;
                    for (int64_t i = 0; i < rows; ++i) dot += A[(size_t) (i * cols + p)] * A[(size_t) (i * cols + j)];
                    for (int64_t i = 0; i < rows; ++i) A[(size_t) (i * cols + j)] -= dot * A[(size_t) (i * cols + p)];
                }
            }
            double nrm = 0.0;
            for (int64_t i = 0; i < rows; ++i) nrm += A[(size_t) (i * cols + j)] * A[(size_t) (i * cols + j)];
            nrm = std::sqrt(nrm);
            if (nrm > 1e-12) {
                for (int64_t i = 0; i < rows; ++i) A[(size_t) (i * cols + j)] /= nrm;
            }
        }
    };

    for (int it = 0; it < 3; ++it) {
        std::fill(Q.begin(), Q.end(), 0.0);
        for (int64_t i = 0; i < m; ++i)
            for (int64_t c = 0; c < n; ++c) {
                const double mv = M[i * n + c];
                for (int64_t j = 0; j < k; ++j) Q[(size_t) (i * k + j)] += mv * Z[(size_t) (c * k + j)];
            }
        mgs(Q, m, k);
        if (it < 2) {
            std::fill(Z.begin(), Z.end(), 0.0);
            for (int64_t i = 0; i < m; ++i)
                for (int64_t c = 0; c < n; ++c) {
                    const double mv = M[i * n + c];
                    for (int64_t j = 0; j < k; ++j) Z[(size_t) (c * k + j)] += mv * Q[(size_t) (i * k + j)];
                }
            mgs(Z, n, k);
        }
    }
    // B = Q^T M [k, n], Gram = B B^T [k, k]
    std::vector<double> B((size_t) (k * n), 0.0);
    for (int64_t i = 0; i < m; ++i)
        for (int64_t j = 0; j < k; ++j) {
            const double q = Q[(size_t) (i * k + j)];
            for (int64_t c = 0; c < n; ++c) B[(size_t) (j * n + c)] += q * (double) M[i * n + c];
        }
    std::vector<double> G((size_t) (k * k), 0.0);
    for (int64_t i = 0; i < k; ++i)
        for (int64_t j = i; j < k; ++j) {
            double dot = 0.0;
            for (int64_t c = 0; c < n; ++c) dot += B[(size_t) (i * n + c)] * B[(size_t) (j * n + c)];
            G[(size_t) (i * k + j)] = G[(size_t) (j * k + i)] = dot;
        }
    std::vector<double> ev, Ub;
    llama_sym_eig_jacobi(G, k, ev, Ub);
    for (int64_t j = 0; j < r; ++j) {
        const double s = std::sqrt(std::max(0.0, ev[(size_t) j]));
        S_out[(size_t) j] = (float) s;
        for (int64_t i = 0; i < m; ++i) {
            double u = 0.0;
            for (int64_t p = 0; p < k; ++p) u += Q[(size_t) (i * k + p)] * Ub[(size_t) (p * k + j)];
            U_out[(size_t) (i * r + j)] = (float) u;
        }
        if (s > 1e-12) {
            for (int64_t c = 0; c < n; ++c) {
                double v = 0.0;
                for (int64_t p = 0; p < k; ++p) v += B[(size_t) (p * n + c)] * Ub[(size_t) (p * k + j)];
                V_out[(size_t) (c * r + j)] = (float) (v / s);
            }
        }
    }
}

// Damped lower-triangular Cholesky decomposition: H + damp*tr(H)/n * I = L L^T.
// Auto-escalates ridge damping if H is near-singular. Returns L [n, n] row-major (lower triangular).
inline std::vector<double> llama_cholesky_damped(const std::vector<double> & H, int64_t n, double base_damp = 1e-4) {
    double tr = 0.0;
    for (int64_t i = 0; i < n; ++i) tr += std::max(0.0, H[(size_t) (i * n + i)]);
    const double mean_diag = std::max(tr / std::max<int64_t>(1, n), 1e-12);
    std::vector<double> L((size_t) (n * n), 0.0);
    for (int attempt = 0; attempt < 8; ++attempt) {
        const double damp = base_damp * std::pow(10.0, (double) attempt) * mean_diag;
        std::fill(L.begin(), L.end(), 0.0);
        bool ok = true;
        for (int64_t i = 0; i < n && ok; ++i) {
            for (int64_t j = 0; j <= i; ++j) {
                double sum = H[(size_t) (i * n + j)] + (i == j ? damp : 0.0);
                for (int64_t k = 0; k < j; ++k) sum -= L[(size_t) (i * n + k)] * L[(size_t) (j * n + k)];
                if (i == j) {
                    if (sum <= 1e-15) { ok = false; break; }
                    L[(size_t) (i * n + j)] = std::sqrt(sum);
                } else {
                    L[(size_t) (i * n + j)] = sum / L[(size_t) (j * n + j)];
                }
            }
        }
        if (ok) return L;
    }
    // Fallback: diagonal sqrt
    std::fill(L.begin(), L.end(), 0.0);
    for (int64_t i = 0; i < n; ++i) L[(size_t) (i * n + i)] = std::sqrt(std::max(H[(size_t) (i * n + i)], mean_diag * 1e-4));
    return L;
}

// Solve L^T * X = B for X [n, r] given lower-triangular L [n, n] and B [n, r] (row-major).
inline std::vector<float> llama_solve_LT(const std::vector<double> & L, int64_t n, const std::vector<float> & B, int64_t r) {
    std::vector<double> X((size_t) (n * r), 0.0);
    for (int64_t i = n - 1; i >= 0; --i) {
        const double diag = std::max(L[(size_t) (i * n + i)], 1e-12);
        for (int64_t j = 0; j < r; ++j) {
            double s = (double) B[(size_t) (i * r + j)];
            for (int64_t k = i + 1; k < n; ++k) s -= L[(size_t) (k * n + i)] * X[(size_t) (k * r + j)];
            X[(size_t) (i * r + j)] = s / diag;
        }
    }
    std::vector<float> out((size_t) (n * r));
    for (size_t i = 0; i < out.size(); ++i) out[i] = (float) X[i];
    return out;
}

// =================================================================================================
// 2. Dual-SVID & Whitened Dual-SVID (ASVD diag + SVD-LLM Cholesky + Hessian-weighted (h,g) ALS)
// =================================================================================================

struct llama_lb_path_host {
    std::vector<float> u; // [d_out, r] row-major (ggml ne = [r, d_out])
    std::vector<float> v; // [d_in,  r] row-major (ggml ne = [r, d_in])
    std::vector<float> h; // [d_out]
    std::vector<float> g; // [d_in]
    std::vector<float> l; // [r]
    int64_t d_out = 0, d_in = 0, r = 0;

    // Reconstruct W_hat [d_out, d_in] = diag(h) * sign(u) * diag(l) * sign(v)^T * diag(g)
    std::vector<float> reconstruct() const {
        std::vector<float> out((size_t) (d_out * d_in), 0.0f);
        for (int64_t i = 0; i < d_out; ++i) {
            const float hi = h[(size_t) i];
            for (int64_t j = 0; j < d_in; ++j) {
                double s = 0.0;
                for (int64_t k = 0; k < r; ++k) {
                    const float su = u[(size_t) (i * r + k)] >= 0.0f ? 1.0f : -1.0f;
                    const float sv = v[(size_t) (j * r + k)] >= 0.0f ? 1.0f : -1.0f;
                    s += (double) (su * l[(size_t) k] * sv);
                }
                out[(size_t) (i * d_in + j)] = (float) s * hi * g[(size_t) j];
            }
        }
        return out;
    }
};

// Rank-1 nonnegative approximation of |M [m, n]| ≈ a [m] * b [n]^T via power iteration.
inline void llama_rank1_abs_factor(const float * M, int64_t m, int64_t n, std::vector<float> & a, std::vector<float> & b, int iters = 15) {
    a.assign((size_t) m, 1.0f);
    b.assign((size_t) n, 0.0f);
    for (int64_t j = 0; j < n; ++j) {
        double s = 0.0;
        for (int64_t i = 0; i < m; ++i) s += std::fabs((double) M[i * n + j]);
        b[(size_t) j] = (float) std::max(s / (double) m, 1e-6);
    }
    for (int it = 0; it < iters; ++it) {
        double na = 0.0;
        for (int64_t i = 0; i < m; ++i) {
            double s = 0.0;
            for (int64_t j = 0; j < n; ++j) s += std::fabs((double) M[i * n + j]) * (double) b[(size_t) j];
            a[(size_t) i] = (float) std::max(s, 1e-12);
            na += (double) a[(size_t) i] * (double) a[(size_t) i];
        }
        na = std::sqrt(std::max(na, 1e-24));
        for (int64_t i = 0; i < m; ++i) a[(size_t) i] = (float) (a[(size_t) i] / na);
        for (int64_t j = 0; j < n; ++j) {
            double s = 0.0;
            for (int64_t i = 0; i < m; ++i) s += std::fabs((double) M[i * n + j]) * (double) a[(size_t) i];
            b[(size_t) j] = (float) std::max(s, 1e-12);
        }
    }
    // Balance scales so rms(a) ≈ rms(b)
    double sa = 0.0, sb = 0.0;
    for (float v : a) sa += (double) v * v;
    for (float v : b) sb += (double) v * v;
    const double ra = std::sqrt(sa / (double) m), rb = std::sqrt(sb / (double) n);
    const double g = std::sqrt(std::max(rb / std::max(ra, 1e-12), 1e-12));
    for (float & v : a) v = (float) std::max((double) v * g, 1e-6);
    for (float & v : b) v = (float) std::max((double) v / g, 1e-6);
}

// Single-path Dual-SVID of W [d_out, d_in] at rank r.
inline llama_lb_path_host llama_dual_svid_single(const float * W, int64_t d_out, int64_t d_in, int64_t r, uint64_t seed = 1337) {
    llama_lb_path_host p;
    p.d_out = d_out; p.d_in = d_in; p.r = r;
    std::vector<float> U, S, V;
    llama_thin_svd(W, d_out, d_in, r, U, S, V, seed);

    // Factor |U| ≈ h_u * lu^T and |V| ≈ g_v * lv^T (Dual-SVID, LittleBit Sec. 3.1)
    std::vector<float> lu, lv;
    llama_rank1_abs_factor(U.data(), d_out, r, p.h, lu);
    llama_rank1_abs_factor(V.data(), d_in,  r, p.g, lv);
    p.u = std::move(U);
    p.v = std::move(V);
    p.l.resize((size_t) r);
    for (int64_t k = 0; k < r; ++k) p.l[(size_t) k] = S[(size_t) k] * lu[(size_t) k] * lv[(size_t) k];
    return p;
}

// Exact Hessian-weighted alternating least squares refinement on (h, g) for a single path:
//   Minimizes ||(W - diag(h) * M * diag(g)) * L||_F^2 where M = sign(u) * diag(l) * sign(v)^T, H = L L^T.
inline void llama_refine_hg_hessian(
        llama_lb_path_host & p,
        const float * W,
        const std::vector<double> * H_opt, // [d_in, d_in] or nullptr for identity
        int iters) {
    if (iters <= 0) return;
    const int64_t d_out = p.d_out, d_in = p.d_in, r = p.r;
    // Build M [d_out, d_in] = sign(u) * diag(l) * sign(v)^T
    std::vector<double> M((size_t) (d_out * d_in), 0.0);
    for (int64_t i = 0; i < d_out; ++i) {
        for (int64_t j = 0; j < d_in; ++j) {
            double s = 0.0;
            for (int64_t k = 0; k < r; ++k) {
                const double su = p.u[(size_t) (i * r + k)] >= 0.0f ? 1.0 : -1.0;
                const double sv = p.v[(size_t) (j * r + k)] >= 0.0f ? 1.0 : -1.0;
                s += su * (double) p.l[(size_t) k] * sv;
            }
            M[(size_t) (i * d_in + j)] = s;
        }
    }
    // Precompute W_H = W * H [d_out, d_in] if H provided
    std::vector<double> WH((size_t) (d_out * d_in), 0.0);
    if (H_opt) {
        const auto & H = *H_opt;
        for (int64_t i = 0; i < d_out; ++i)
            for (int64_t j = 0; j < d_in; ++j) {
                double s = 0.0;
                for (int64_t k = 0; k < d_in; ++k) s += (double) W[i * d_in + k] * H[(size_t) (k * d_in + j)];
                WH[(size_t) (i * d_in + j)] = s;
            }
    } else {
        for (size_t idx = 0; idx < WH.size(); ++idx) WH[idx] = (double) W[idx];
    }

    std::vector<double> MgH((size_t) d_in);
    for (int it = 0; it < iters; ++it) {
        // 1. Optimal h_i given g: h_i = (w_i H (m_i .* g)^T) / ((m_i .* g) H (m_i .* g)^T)
        for (int64_t i = 0; i < d_out; ++i) {
            double num = 0.0, den = 0.0;
            if (H_opt) {
                const auto & H = *H_opt;
                for (int64_t j = 0; j < d_in; ++j) {
                    const double mg_j = M[(size_t) (i * d_in + j)] * (double) p.g[(size_t) j];
                    num += WH[(size_t) (i * d_in + j)] * mg_j;
                    double s = 0.0;
                    for (int64_t k = 0; k < d_in; ++k) s += H[(size_t) (j * d_in + k)] * M[(size_t) (i * d_in + k)] * (double) p.g[(size_t) k];
                    den += mg_j * s;
                }
            } else {
                for (int64_t j = 0; j < d_in; ++j) {
                    const double mg_j = M[(size_t) (i * d_in + j)] * (double) p.g[(size_t) j];
                    num += (double) W[i * d_in + j] * mg_j;
                    den += mg_j * mg_j;
                }
            }
            if (den > 1e-18) p.h[(size_t) i] = (float) (num / den);
        }
        // 2. Coordinate-wise / diagonal-exact update for g given h:
        //    For diag/identity H: exact closed form g_j = sum_i h_i M_ij W_ij / sum_i (h_i M_ij)^2.
        //    For full H: 1 pass of Gauss-Seidel on the SPD system A * g = rhs where
        //      A_{j,k} = H_{j,k} * sum_i h_i^2 M_{i,j} M_{i,k}, rhs_j = sum_i h_i M_{i,j} (W H)_{i,j}.
        if (!H_opt) {
            for (int64_t j = 0; j < d_in; ++j) {
                double num = 0.0, den = 0.0;
                for (int64_t i = 0; i < d_out; ++i) {
                    const double hm = (double) p.h[(size_t) i] * M[(size_t) (i * d_in + j)];
                    num += hm * (double) W[i * d_in + j];
                    den += hm * hm;
                }
                if (den > 1e-18) p.g[(size_t) j] = (float) (num / den);
            }
        } else {
            const auto & H = *H_opt;
            // Compute per-column hM^T hM diagonal and update g with exact Gauss-Seidel (damped for stability)
            std::vector<double> cur_resid((size_t) (d_out * d_in));
            for (int64_t i = 0; i < d_out; ++i)
                for (int64_t j = 0; j < d_in; ++j)
                    cur_resid[(size_t) (i * d_in + j)] = (double) p.h[(size_t) i] * M[(size_t) (i * d_in + j)] * (double) p.g[(size_t) j];
            for (int64_t j = 0; j < d_in; ++j) {
                double num = 0.0, den = 0.0;
                const double hjj = std::max(H[(size_t) (j * d_in + j)], 1e-12);
                for (int64_t i = 0; i < d_out; ++i) {
                    const double hm = (double) p.h[(size_t) i] * M[(size_t) (i * d_in + j)];
                    // Contribution of all columns k != j to (W_hat * H)_{i, j}
                    double other = 0.0;
                    for (int64_t k = 0; k < d_in; ++k) {
                        if (k != j) other += cur_resid[(size_t) (i * d_in + k)] * H[(size_t) (k * d_in + j)];
                    }
                    num += hm * (WH[(size_t) (i * d_in + j)] - other);
                    den += hm * hm * hjj;
                }
                if (den > 1e-18) {
                    const double g_new = num / den;
                    p.g[(size_t) j] = (float) g_new;
                    for (int64_t i = 0; i < d_out; ++i) {
                        cur_resid[(size_t) (i * d_in + j)] = (double) p.h[(size_t) i] * M[(size_t) (i * d_in + j)] * g_new;
                    }
                }
            }
        }
    }
}

// Activation-Aware / Whitened Dual-SVID (primary + optional residual path):
//   - mode == LB_WHITEN_NONE:     standard Dual-SVID on W
//   - mode == LB_WHITEN_DIAG:     scales W_tilde = W * diag(s) where s_j = rms_j^alpha, runs Dual-SVID, folds s^{-1} into g
//   - mode == LB_WHITEN_CHOLESKY: computes H = L L^T, W_tilde = W L, Dual-SVID on W_tilde, unwhitens V = L^{-T} V_tilde,
//                                 then refines (h, g) by `refine_hg` passes of exact Hessian-weighted ALS!
inline std::vector<llama_lb_path_host> llama_whitened_dual_svid(
        const float * W, int64_t d_out, int64_t d_in, int64_t r, bool residual,
        llama_lb_whiten_mode mode = LB_WHITEN_NONE,
        const std::vector<double> * diag_rms = nullptr, // length d_in (for DIAG)
        const std::vector<double> * cov_H    = nullptr, // [d_in, d_in] row-major (for CHOLESKY)
        double whiten_alpha = 0.5,
        int refine_hg = 2,
        uint64_t seed = 1337) {
    const int n_paths = residual ? 2 : 1;
    std::vector<llama_lb_path_host> paths;
    paths.reserve((size_t) n_paths);

    // Prepare whitening transforms
    std::vector<float> s_diag;
    std::vector<double> L_chol;
    if (mode == LB_WHITEN_DIAG && diag_rms && (int64_t) diag_rms->size() == d_in) {
        s_diag.resize((size_t) d_in);
        double mean_s = 0.0;
        for (int64_t j = 0; j < d_in; ++j) {
            s_diag[(size_t) j] = (float) std::pow(std::max((*diag_rms)[(size_t) j], 1e-6), whiten_alpha);
            mean_s += s_diag[(size_t) j];
        }
        mean_s = std::max(mean_s / (double) d_in, 1e-6);
        for (float & v : s_diag) v = (float) std::max((double) v / mean_s, 1e-4);
    } else if (mode == LB_WHITEN_CHOLESKY && cov_H && (int64_t) cov_H->size() == d_in * d_in) {
        L_chol = llama_cholesky_damped(*cov_H, d_in, 1e-4);
    } else {
        mode = LB_WHITEN_NONE;
    }

    std::vector<float> rem(W, W + (size_t) (d_out * d_in));
    for (int pi = 0; pi < n_paths; ++pi) {
        llama_lb_path_host path;
        if (mode == LB_WHITEN_NONE) {
            path = llama_dual_svid_single(rem.data(), d_out, d_in, r, seed + (uint64_t) pi * 97u);
            if (refine_hg > 0) llama_refine_hg_hessian(path, rem.data(), nullptr, refine_hg);
        } else if (mode == LB_WHITEN_DIAG) {
            std::vector<float> Wt((size_t) (d_out * d_in));
            for (int64_t i = 0; i < d_out; ++i)
                for (int64_t j = 0; j < d_in; ++j)
                    Wt[(size_t) (i * d_in + j)] = rem[(size_t) (i * d_in + j)] * s_diag[(size_t) j];
            path = llama_dual_svid_single(Wt.data(), d_out, d_in, r, seed + (uint64_t) pi * 97u);
            // Fold S^{-1} directly into LittleBit's existing input scale `g` (0 extra runtime ops/bytes!)
            for (int64_t j = 0; j < d_in; ++j) path.g[(size_t) j] /= s_diag[(size_t) j];
            if (refine_hg > 0) {
                std::vector<double> H_diag((size_t) (d_in * d_in), 0.0);
                for (int64_t j = 0; j < d_in; ++j) H_diag[(size_t) (j * d_in + j)] = (double) s_diag[(size_t) j] * (double) s_diag[(size_t) j];
                llama_refine_hg_hessian(path, rem.data(), &H_diag, refine_hg);
            }
        } else {
            // LB_WHITEN_CHOLESKY (SVD-LLM / IO-SVD): W_tilde = rem * L (L is lower-triangular)
            std::vector<float> Wt((size_t) (d_out * d_in), 0.0f);
            for (int64_t i = 0; i < d_out; ++i) {
                for (int64_t j = 0; j < d_in; ++j) {
                    double s = 0.0;
                    for (int64_t k = j; k < d_in; ++k) s += (double) rem[(size_t) (i * d_in + k)] * L_chol[(size_t) (k * d_in + j)];
                    Wt[(size_t) (i * d_in + j)] = (float) s;
                }
            }
            // Thin SVD on whitened W_tilde = U_t * diag(S_t) * V_t^T, then unwhiten V_eff = L^{-T} * V_t
            std::vector<float> Ut, St, Vt;
            llama_thin_svd(Wt.data(), d_out, d_in, r, Ut, St, Vt, seed + (uint64_t) pi * 97u);
            std::vector<float> Veff = llama_solve_LT(L_chol, d_in, Vt, r);
            std::vector<float> lu, lv;
            llama_rank1_abs_factor(Ut.data(),   d_out, r, path.h, lu);
            llama_rank1_abs_factor(Veff.data(), d_in,  r, path.g, lv);
            path.d_out = d_out; path.d_in = d_in; path.r = r;
            path.u = std::move(Ut);
            path.v = std::move(Veff);
            path.l.resize((size_t) r);
            for (int64_t k = 0; k < r; ++k) path.l[(size_t) k] = St[(size_t) k] * lu[(size_t) k] * lv[(size_t) k];
            llama_refine_hg_hessian(path, rem.data(), cov_H, std::max(1, refine_hg));
        }

        if (pi + 1 < n_paths) {
            const std::vector<float> w_hat = path.reconstruct();
            for (size_t idx = 0; idx < rem.size(); ++idx) rem[idx] -= w_hat[idx];
        }
        paths.push_back(std::move(path));
    }
    return paths;
}

// =================================================================================================
// 3. Calibration Activation Collector & Native `llama-lbqat init` GGUF Writer
// =================================================================================================

struct lbq_calib_stats {
    // One entry per [layer][linear]: either diag_rms [d_in] or full cov_H [d_in * d_in]
    std::vector<std::vector<std::vector<double>>> diag_rms;
    std::vector<std::vector<std::vector<double>>> cov_H;
    int64_t n_tokens = 0;
};

// Collect real calibration activation statistics from the dense teacher model on `calib_ids`.
inline lbq_calib_stats lbq_collect_calib_stats(
        const lbq_dense & d,
        const std::vector<int32_t> & calib_ids,
        int seq, int n_seqs, bool full_cov,
        const std::vector<ggml_backend_t> & backends,
        bool softmax_attn = false, bool kv_f16 = false) {
    const lbq_hparams & hp = d.hp;
    const int64_t avail = (int64_t) calib_ids.size() / seq;
    const int64_t run_seqs = std::max<int64_t>(1, std::min<int64_t>(avail, n_seqs));

    lbq_calib_stats st;
    st.diag_rms.assign((size_t) hp.n_layer, std::vector<std::vector<double>>(LBQ_N_LIN));
    st.cov_H.assign((size_t) hp.n_layer, std::vector<std::vector<double>>(LBQ_N_LIN));
    for (int il = 0; il < hp.n_layer; ++il) {
        for (int k = 0; k < LBQ_N_LIN; ++k) {
            const int64_t din = hp.d_in(k);
            st.diag_rms[(size_t) il][(size_t) k].assign((size_t) din, 0.0);
            if (full_cov) st.cov_H[(size_t) il][(size_t) k].assign((size_t) (din * din), 0.0);
        }
    }

    const size_t nodes = 16384 + 1200 * (size_t) hp.n_layer;
    ggml_context * ctx = ggml_init({ nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(nodes, false) + 4096, nullptr, true });
    ggml_tensor * tok = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, seq); ggml_set_input(tok);
    ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, seq); ggml_set_input(pos);
    int64_t rows = 0;
    std::vector<ggml_fp16_t> md = lbq_causal_mask(seq, &rows);
    ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, seq, rows); ggml_set_input(mask);

    std::vector<std::vector<ggml_tensor *>> captured((size_t) hp.n_layer, std::vector<ggml_tensor *>(LBQ_N_LIN, nullptr));
    lbq_graph_in in = { tok, pos, mask };
    lbq_graph_out out = lbq_forward(ctx, d, in, [&](int il, int w, ggml_tensor * h) {
        ggml_set_output(h);
        captured[(size_t) il][(size_t) w] = h;
        ggml_tensor * y = ggml_mul_mat(ctx, d.layer[(size_t) il].lin[w], h);
        ggml_mul_mat_set_prec(y, GGML_PREC_F32);
        return y;
    }, false, kv_f16, softmax_attn, /*skip_lm_head=*/true);

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, nodes, false);
    ggml_build_forward_expand(gf, out.final_hidden);

    std::vector<ggml_backend_buffer_type_t> bufts;
    for (auto b : backends) bufts.push_back(ggml_backend_get_default_buffer_type(b));
    ggml_backend_sched_t sched = ggml_backend_sched_new(const_cast<ggml_backend_t *>(backends.data()), bufts.data(), (int) backends.size(), nodes, false, false);
    if (!ggml_backend_sched_alloc_graph(sched, gf)) {
        ggml_backend_sched_free(sched); ggml_free(ctx);
        throw std::runtime_error("lbqat: calib graph allocation failed");
    }

    std::vector<int32_t> pd((size_t) seq);
    std::iota(pd.begin(), pd.end(), 0);
    std::vector<float> buf;
    for (int64_t s = 0; s < run_seqs; ++s) {
        ggml_backend_tensor_set(tok, calib_ids.data() + (size_t) (s * seq), 0, (size_t) seq * 4);
        ggml_backend_tensor_set(pos, pd.data(), 0, (size_t) seq * 4);
        ggml_backend_tensor_set(mask, md.data(), 0, md.size() * sizeof(ggml_fp16_t));
        if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) {
            ggml_backend_sched_free(sched); ggml_free(ctx);
            throw std::runtime_error("lbqat: calib compute failed");
        }
        for (int il = 0; il < hp.n_layer; ++il) {
            for (int k = 0; k < LBQ_N_LIN; ++k) {
                // Q, K, V share the exact same input tensor `h`; GATE and UP share `f`!
                if ((k == LBQ_K || k == LBQ_V) && captured[(size_t) il][(size_t) k] == captured[(size_t) il][LBQ_Q]) continue;
                if (k == LBQ_UP && captured[(size_t) il][(size_t) k] == captured[(size_t) il][LBQ_GATE]) continue;
                ggml_tensor * ht = captured[(size_t) il][(size_t) k];
                const int64_t din = ht->ne[0], T = ht->ne[1];
                buf.resize((size_t) (din * T));
                ggml_backend_tensor_get(ht, buf.data(), 0, buf.size() * sizeof(float));
                auto & dr = st.diag_rms[(size_t) il][(size_t) k];
                for (int64_t t = 0; t < T; ++t) {
                    const float * xt = buf.data() + t * din;
                    for (int64_t j = 0; j < din; ++j) dr[(size_t) j] += (double) xt[j] * (double) xt[j];
                    if (full_cov) {
                        auto & H = st.cov_H[(size_t) il][(size_t) k];
                        for (int64_t j = 0; j < din; ++j) {
                            const double xj = xt[j];
                            for (int64_t c = j; c < din; ++c) H[(size_t) (j * din + c)] += xj * (double) xt[c];
                        }
                    }
                }
            }
        }
        st.n_tokens += seq;
    }

    const double inv_tok = 1.0 / (double) std::max<int64_t>(1, st.n_tokens);
    for (int il = 0; il < hp.n_layer; ++il) {
        for (int k = 0; k < LBQ_N_LIN; ++k) {
            if (k == LBQ_K || k == LBQ_V) {
                st.diag_rms[(size_t) il][(size_t) k] = st.diag_rms[(size_t) il][LBQ_Q];
                if (full_cov) st.cov_H[(size_t) il][(size_t) k] = st.cov_H[(size_t) il][LBQ_Q];
                continue;
            }
            if (k == LBQ_UP) {
                st.diag_rms[(size_t) il][(size_t) k] = st.diag_rms[(size_t) il][LBQ_GATE];
                if (full_cov) st.cov_H[(size_t) il][(size_t) k] = st.cov_H[(size_t) il][LBQ_GATE];
                continue;
            }
            const int64_t din = hp.d_in(k);
            auto & dr = st.diag_rms[(size_t) il][(size_t) k];
            for (int64_t j = 0; j < din; ++j) dr[(size_t) j] = std::sqrt(dr[(size_t) j] * inv_tok);
            if (full_cov) {
                auto & H = st.cov_H[(size_t) il][(size_t) k];
                for (int64_t j = 0; j < din; ++j) {
                    for (int64_t c = j; c < din; ++c) {
                        const double v = H[(size_t) (j * din + c)] * inv_tok;
                        H[(size_t) (j * din + c)] = H[(size_t) (c * din + j)] = v;
                    }
                }
            }
        }
    }

    ggml_backend_sched_free(sched);
    ggml_free(ctx);
    return st;
}

struct lbq_init_opts {
    double bpw = 1.0;
    bool   residual = true;
    llama_lb_whiten_mode whiten = LB_WHITEN_NONE;
    double whiten_alpha = 0.5;
    int    refine_hg = 2;
    int    calib_seqs = 8;
    int    seq = 128;
    int    hadamard_block = 0; // > 0: apply FWHT input-side rotation before Dual-SVID (experimental)
    std::vector<double> layer_bpw; // optional per-layer BPW schedule from RCO
    uint64_t seed = 1337;
    bool   quiet = false;
};

// Initialize F32 LittleBit latents natively in C++ from `dense` and write a GGUF readable by `llama-lbqat train --init-from`.
inline void lbq_init_latents_gguf(
        const lbq_dense & dense,
        const lbq_init_opts & o,
        const std::vector<int32_t> & calib_ids,
        const std::string & out_path,
        const std::vector<ggml_backend_t> & backends,
        bool softmax_attn = false, bool kv_f16 = false) {
    const lbq_hparams & hp = dense.hp;
    lbq_calib_stats calib;
    const bool need_calib = (o.whiten != LB_WHITEN_NONE) && !calib_ids.empty();
    if (need_calib) {
        calib = lbq_collect_calib_stats(dense, calib_ids, o.seq, o.calib_seqs, o.whiten == LB_WHITEN_CHOLESKY, backends, softmax_attn, kv_f16);
    }

    gguf_context * g = gguf_init_empty();
    gguf_set_val_f32(g, "lbqat.bpw", (float) o.bpw);
    gguf_set_val_bool(g, "lbqat.residual", o.residual);
    gguf_set_val_str(g, "lbqat.whiten", o.whiten == LB_WHITEN_CHOLESKY ? "cholesky" : (o.whiten == LB_WHITEN_DIAG ? "diag" : "none"));

    const size_t max_t = (size_t) hp.n_layer * LBQ_N_LIN * 10 + 16;
    ggml_context * tctx = ggml_init({ max_t * ggml_tensor_overhead() + 4096, nullptr, true });
    std::vector<std::vector<float>> keep;
    keep.reserve(max_t);

    auto add_1d = [&](const std::string & name, std::vector<float> data) {
        ggml_tensor * t = ggml_new_tensor_1d(tctx, GGML_TYPE_F32, (int64_t) data.size());
        ggml_set_name(t, name.c_str());
        keep.push_back(std::move(data));
        t->data = keep.back().data();
        gguf_add_tensor(g, t);
    };
    auto add_2d = [&](const std::string & name, int64_t ne0, int64_t ne1, std::vector<float> data) {
        ggml_tensor * t = ggml_new_tensor_2d(tctx, GGML_TYPE_F32, ne0, ne1);
        ggml_set_name(t, name.c_str());
        keep.push_back(std::move(data));
        t->data = keep.back().data();
        gguf_add_tensor(g, t);
    };

    const char * pths[2] = { "pri", "res" };
    for (int il = 0; il < hp.n_layer; ++il) {
        const double l_bpw = (il < (int) o.layer_bpw.size()) ? o.layer_bpw[(size_t) il] : o.bpw;
        for (int k = 0; k < LBQ_N_LIN; ++k) {
            const int64_t d_out = hp.d_out(k), d_in = hp.d_in(k);
            const int64_t r = llama_lb_choose_rank(d_out, d_in, l_bpw, o.residual);
            std::vector<float> W = lbq_tensor_f32(dense.layer[(size_t) il].lin[k]);
            if (o.hadamard_block > 0) {
                llama_hadamard_rotate_weight_in(W.data(), d_out, d_in, o.hadamard_block, nullptr);
            }
            const std::vector<double> * dr = need_calib ? &calib.diag_rms[(size_t) il][(size_t) k] : nullptr;
            const std::vector<double> * ch = (need_calib && o.whiten == LB_WHITEN_CHOLESKY) ? &calib.cov_H[(size_t) il][(size_t) k] : nullptr;
            auto paths = llama_whitened_dual_svid(W.data(), d_out, d_in, r, o.residual,
                                                       need_calib ? o.whiten : LB_WHITEN_NONE,
                                                       dr, ch, o.whiten_alpha, o.refine_hg,
                                                       o.seed + (uint64_t) (il * LBQ_N_LIN + k) * 131u);
            for (size_t pi = 0; pi < paths.size(); ++pi) {
                add_2d(lbq_pname(il, k, pths[pi], "u"), r, d_out, std::move(paths[pi].u));
                add_2d(lbq_pname(il, k, pths[pi], "v"), r, d_in,  std::move(paths[pi].v));
                add_1d(lbq_pname(il, k, pths[pi], "h"), std::move(paths[pi].h));
                add_1d(lbq_pname(il, k, pths[pi], "g"), std::move(paths[pi].g));
                add_1d(lbq_pname(il, k, pths[pi], "l"), std::move(paths[pi].l));
            }
        }
        if (!o.quiet) {
            fprintf(stderr, "init layer %d/%lld (bpw %.3f, whiten %s)\n", il + 1, (long long) hp.n_layer, l_bpw,
                    need_calib ? (o.whiten == LB_WHITEN_CHOLESKY ? "cholesky" : "diag") : "none");
        }
    }
    lbq_atomic_write(g, out_path);
    gguf_free(g);
    ggml_free(tctx);
}
