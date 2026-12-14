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
#include "llama-sparse-residual.h"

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
    LB_WHITEN_NONE         = 0,
    LB_WHITEN_DIAG         = 1, // ASVD / AWQ diagonal RMS(x)^alpha
    LB_WHITEN_CHOLESKY     = 2, // SVD-LLM / IO-SVD Cholesky H = L L^T
    LB_WHITEN_ATTN_HESSIAN = 3, // BoA attention-aware Hessian calibration
};

static inline llama_lb_whiten_mode llama_lb_whiten_from_name(const std::string & s) {
    if (s.empty() || s == "none") return LB_WHITEN_NONE;
    if (s == "diag" || s == "asvd") return LB_WHITEN_DIAG;
    if (s == "cholesky" || s == "svdllm") return LB_WHITEN_CHOLESKY;
    if (s == "attn-hessian" || s == "boa") return LB_WHITEN_ATTN_HESSIAN;
    throw std::runtime_error("lbqat: unknown --init-whiten '" + s + "' (expected none, diag, cholesky, attn-hessian)");
}

// Rank formula from LittleBit Prop. 1 accounting for 1-bit sign factors plus F16 scale vectors.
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
    } else if ((mode == LB_WHITEN_CHOLESKY || mode == LB_WHITEN_ATTN_HESSIAN) && cov_H && (int64_t) cov_H->size() == d_in * d_in) {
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
// 2b. BoA Attention-Aware Hessian, CASP Projection Sensitivity, & OATS Sparse Residual
// =================================================================================================

struct llama_boa_weights {
    std::vector<double> tok_w_qk; // length T: softmax Jacobian variance * key energy per query/key token
    std::vector<double> tok_w_v;  // length T: column-squared attention mass sum_{t>=s} A_{t,s}^2 per value token
    double attn_sparsity = 0.0;   // in [0, 1]: 1 - normalized attention entropy (higher = sparser attention)
};

// Compute BoA (ICML 2025) attention-aware token curvature weights and CASP attention sparsity
// from causal Q [n_head * head_dim, T] and K [n_head_kv * head_dim, T] (token-major rows).
inline llama_boa_weights llama_boa_attention_weights(
        const float * Q,
        const float * K,
        int64_t n_head,
        int64_t n_head_kv,
        int64_t head_dim,
        int64_t T) {
    llama_boa_weights res;
    res.tok_w_qk.assign((size_t) T, 0.0);
    res.tok_w_v.assign((size_t) T, 0.0);
    if (T <= 0 || n_head <= 0 || n_head_kv <= 0 || head_dim <= 0) {
        return res;
    }
    const int64_t q_stride = n_head * head_dim;
    const int64_t k_stride = n_head_kv * head_dim;
    const int64_t group    = std::max<int64_t>(1, n_head / n_head_kv);
    const double  inv_sq   = 1.0 / std::sqrt((double) head_dim);

    std::vector<double> scores((size_t) T);
    std::vector<double> probs((size_t) T);
    double ent_sum = 0.0;
    int64_t ent_cnt = 0;

    for (int64_t h = 0; h < n_head; ++h) {
        const int64_t hk = h / group;
        for (int64_t t = 0; t < T; ++t) {
            const float * qt = Q + t * q_stride + h * head_dim;
            double max_s = -1e30;
            for (int64_t s = 0; s <= t; ++s) {
                const float * ks = K + s * k_stride + hk * head_dim;
                double dot = 0.0;
                for (int64_t d = 0; d < head_dim; ++d) dot += (double) qt[d] * (double) ks[d];
                scores[(size_t) s] = dot * inv_sq;
                if (scores[(size_t) s] > max_s) max_s = scores[(size_t) s];
            }
            double z = 0.0;
            for (int64_t s = 0; s <= t; ++s) {
                probs[(size_t) s] = std::exp(scores[(size_t) s] - max_s);
                z += probs[(size_t) s];
            }
            const double inv_z = 1.0 / std::max(z, 1e-30);
            double sm_var = 0.0;
            double ent = 0.0;
            double key_e = 0.0;
            for (int64_t s = 0; s <= t; ++s) {
                const double p = probs[(size_t) s] * inv_z;
                probs[(size_t) s] = p;
                res.tok_w_v[(size_t) s] += p * p;
                sm_var += p * (1.0 - p);
                if (p > 1e-12) ent -= p * std::log(p);
                const float * ks = K + s * k_stride + hk * head_dim;
                double kn2 = 0.0;
                for (int64_t d = 0; d < head_dim; ++d) kn2 += (double) ks[d] * (double) ks[d];
                key_e += p * kn2;
            }
            res.tok_w_qk[(size_t) t] += (sm_var + 0.05) * (key_e / (double) head_dim + 1e-4);
            if (t >= 1) {
                ent_sum += ent / std::log((double) (t + 1));
                ++ent_cnt;
            }
        }
    }

    auto normalize_mean = [](std::vector<double> & v) {
        double mean = 0.0;
        for (double x : v) mean += x;
        mean = std::max(mean / (double) std::max<size_t>(1, v.size()), 1e-12);
        for (double & x : v) x /= mean;
    };
    normalize_mean(res.tok_w_qk);
    normalize_mean(res.tok_w_v);
    const double norm_ent = (ent_cnt > 0) ? (ent_sum / (double) ent_cnt) : 1.0;
    res.attn_sparsity = std::max(0.0, std::min(1.0, 1.0 - norm_ent));
    return res;
}

// CASP (2025): attention-sparsity-bounded sensitivities for the 7 projections
// [Q, K, V, O, GATE, UP, DOWN]. Higher attention sparsity lets Q/K use fewer bits
// while shifting rank budget to V, O, and FFN down_proj.
inline std::vector<double> llama_casp_proj_sensitivities(double attn_sparsity) {
    const double sp = std::max(0.0, std::min(1.0, attn_sparsity));
    const double qk_factor = 1.0 - 0.55 * sp;
    return {
        qk_factor,          // LBQ_Q
        qk_factor * 0.95,   // LBQ_K
        1.25 + 0.25 * sp,   // LBQ_V
        1.30 + 0.20 * sp,   // LBQ_O
        1.00,               // LBQ_GATE
        1.00,               // LBQ_UP
        1.35                // LBQ_DOWN
    };
}

struct llama_oats_decomp {
    std::vector<llama_lb_path_host> paths;
    llama_csr_matrix                sparse;

    std::vector<float> reconstruct() const {
        std::vector<float> out = llama_csr_to_dense(sparse);
        for (const auto & p : paths) {
            const auto wp = p.reconstruct();
            for (size_t i = 0; i < out.size(); ++i) out[i] += wp[i];
        }
        return out;
    }
};

// Alternating OATS / RS-MoE sparse-outlier + whitened Dual-SVID decomposition.
inline llama_oats_decomp llama_oats_sparse_dual_svid(
        const float * W,
        int64_t d_out,
        int64_t d_in,
        int64_t rank,
        bool residual,
        double sparse_ratio,
        int sparse_iters = 2,
        llama_lb_whiten_mode whiten = LB_WHITEN_NONE,
        const std::vector<double> * diag_rms = nullptr,
        const std::vector<double> * cov_H = nullptr,
        double whiten_alpha = 0.5,
        int refine_hg = 2,
        uint64_t seed = 1337) {
    const int64_t total = d_out * d_in;
    std::vector<double> diag_h;
    const std::vector<double> * diag_h_ptr = nullptr;
    if (cov_H && (int64_t) cov_H->size() == d_in * d_in) {
        diag_h.resize((size_t) d_in);
        for (int64_t j = 0; j < d_in; ++j) diag_h[(size_t) j] = std::max((*cov_H)[(size_t) (j * d_in + j)], 1e-12);
        diag_h_ptr = &diag_h;
    } else if (diag_rms && (int64_t) diag_rms->size() == d_in) {
        diag_h.resize((size_t) d_in);
        for (int64_t j = 0; j < d_in; ++j) diag_h[(size_t) j] = std::max((*diag_rms)[(size_t) j] * (*diag_rms)[(size_t) j], 1e-12);
        diag_h_ptr = &diag_h;
    }

    llama_oats_decomp out;
    std::vector<float> dense_rem(W, W + (size_t) total);
    out.sparse = llama_extract_sparse_outliers(W, d_out, d_in, sparse_ratio, diag_h_ptr, dense_rem);

    const int n_iters = std::max(1, sparse_iters);
    for (int it = 0; it < n_iters; ++it) {
        out.paths = llama_whitened_dual_svid(
            dense_rem.data(), d_out, d_in, rank, residual,
            whiten, diag_rms, cov_H, whiten_alpha, refine_hg,
            seed + (uint64_t) it * 257u);
        if (it + 1 < n_iters && sparse_ratio > 0.0) {
            std::vector<float> resid(W, W + (size_t) total);
            for (const auto & p : out.paths) {
                const auto wp = p.reconstruct();
                for (int64_t i = 0; i < total; ++i) resid[(size_t) i] -= wp[(size_t) i];
            }
            std::vector<float> unused_rem;
            out.sparse = llama_extract_sparse_outliers(resid.data(), d_out, d_in, sparse_ratio, diag_h_ptr, unused_rem);
            const std::vector<float> s_dense = llama_csr_to_dense(out.sparse);
            for (int64_t i = 0; i < total; ++i) dense_rem[(size_t) i] = W[i] - s_dense[(size_t) i];
        }
    }
    return out;
}

// =================================================================================================
// 2c. NABF: Null-Space-Aware Binary Factorization (AF1, 2026)
// =================================================================================================

// Build active-subspace projector P_act = U_act U_act^T from covariance H [d_in, d_in],
// retaining eigenvectors with lambda_i > null_thresh * lambda_max.
inline std::vector<double> llama_nabf_active_projector(
        const std::vector<double> & cov_H,
        int64_t d_in,
        double null_thresh = 1e-3,
        int64_t * active_rank_out = nullptr) {
    if ((int64_t) cov_H.size() != d_in * d_in || d_in <= 0) {
        throw std::invalid_argument("llama_nabf_active_projector: invalid covariance shape");
    }
    std::vector<double> H_copy = cov_H;
    std::vector<double> ev, V;
    llama_sym_eig_jacobi(H_copy, d_in, ev, V);
    const double lmax = std::max(ev[0], 1e-18);
    const double cutoff = std::max(0.0, null_thresh) * lmax;
    int64_t r_act = 0;
    for (int64_t j = 0; j < d_in; ++j) {
        if (ev[(size_t) j] > cutoff) ++r_act;
    }
    r_act = std::max<int64_t>(1, r_act);
    if (active_rank_out) *active_rank_out = r_act;

    std::vector<double> P_act((size_t) (d_in * d_in), 0.0);
    for (int64_t i = 0; i < d_in; ++i) {
        for (int64_t j = i; j < d_in; ++j) {
            double s = 0.0;
            for (int64_t k = 0; k < r_act; ++k) {
                s += V[(size_t) (i * d_in + k)] * V[(size_t) (j * d_in + k)];
            }
            P_act[(size_t) (i * d_in + j)] = P_act[(size_t) (j * d_in + i)] = s;
        }
    }
    return P_act;
}

// Project W_hat error into the approximate null space of H:
//   W_proj = W * P_act + W_hat * (I - P_act), so (W_proj - W) * P_act == 0 identically.
inline std::vector<float> llama_nabf_project_nullspace(
        const float * W,
        const float * W_hat,
        const std::vector<double> & P_act,
        int64_t d_out,
        int64_t d_in) {
    std::vector<float> out((size_t) (d_out * d_in));
    for (int64_t i = 0; i < d_out; ++i) {
        for (int64_t j = 0; j < d_in; ++j) {
            double diff_p = 0.0;
            for (int64_t k = 0; k < d_in; ++k) {
                diff_p += ((double) W[i * d_in + k] - (double) W_hat[i * d_in + k]) * P_act[(size_t) (k * d_in + j)];
            }
            out[(size_t) (i * d_in + j)] = (float) ((double) W_hat[i * d_in + j] + diff_p);
        }
    }
    return out;
}

// Alternating Null-Space-Aware Binary Factorization: iteratively projects Dual-SVID targets
// onto W * P_act + W_hat * P_null so 1-bit sign capacity focuses exclusively on active directions.
inline std::vector<llama_lb_path_host> llama_nabf_dual_svid(
        const float * W,
        int64_t d_out,
        int64_t d_in,
        int64_t rank,
        bool residual,
        const std::vector<double> & cov_H,
        double null_thresh = 1e-3,
        int nabf_iters = 2,
        int refine_hg = 2,
        uint64_t seed = 1337) {
    const std::vector<double> P_act = llama_nabf_active_projector(cov_H, d_in, null_thresh);
    // Start by factoring W * P_act directly so initial binary subspace lives purely in active span
    std::vector<float> target((size_t) (d_out * d_in), 0.0f);
    for (int64_t i = 0; i < d_out; ++i) {
        for (int64_t j = 0; j < d_in; ++j) {
            double s = 0.0;
            for (int64_t k = 0; k < d_in; ++k) s += (double) W[i * d_in + k] * P_act[(size_t) (k * d_in + j)];
            target[(size_t) (i * d_in + j)] = (float) s;
        }
    }
    std::vector<llama_lb_path_host> paths;
    const int iters = std::max(1, nabf_iters);
    for (int it = 0; it < iters; ++it) {
        paths = llama_whitened_dual_svid(
            target.data(), d_out, d_in, rank, residual,
            LB_WHITEN_NONE, nullptr, nullptr, 0.5, 0, seed + (uint64_t) it * 313u);
        if (refine_hg > 0) {
            std::vector<float> rem(W, W + (size_t) (d_out * d_in));
            for (auto & p : paths) {
                llama_refine_hg_hessian(p, rem.data(), &cov_H, refine_hg);
                const auto wp = p.reconstruct();
                for (size_t i = 0; i < rem.size(); ++i) rem[i] -= wp[i];
            }
        }
        if (it + 1 < iters) {
            std::vector<float> w_hat((size_t) (d_out * d_in), 0.0f);
            for (const auto & p : paths) {
                const auto wp = p.reconstruct();
                for (size_t i = 0; i < w_hat.size(); ++i) w_hat[i] += wp[i];
            }
            target = llama_nabf_project_nullspace(W, w_hat.data(), P_act, d_out, d_in);
        }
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
    std::vector<double> layer_attn_sparsity;
    int64_t n_tokens = 0;
};

// Collect real calibration activation statistics from the dense teacher model on `calib_ids`.
inline lbq_calib_stats lbq_collect_calib_stats(
        const lbq_dense & d,
        const std::vector<int32_t> & calib_ids,
        int seq, int n_seqs, bool full_cov,
        const std::vector<ggml_backend_t> & backends,
        bool softmax_attn = false, bool kv_f16 = false,
        bool attn_hessian = false) {
    const lbq_hparams & hp = d.hp;
    const int64_t avail = (int64_t) calib_ids.size() / seq;
    const int64_t run_seqs = std::max<int64_t>(1, std::min<int64_t>(avail, n_seqs));

    lbq_calib_stats st;
    st.diag_rms.assign((size_t) hp.n_layer, std::vector<std::vector<double>>(LBQ_N_LIN));
    st.cov_H.assign((size_t) hp.n_layer, std::vector<std::vector<double>>(LBQ_N_LIN));
    st.layer_attn_sparsity.assign((size_t) hp.n_layer, 0.0);
    for (int il = 0; il < hp.n_layer; ++il) {
        for (int k = 0; k < LBQ_N_LIN; ++k) {
            const int64_t din = hp.d_in(k);
            st.diag_rms[(size_t) il][(size_t) k].assign((size_t) din, 0.0);
            if (full_cov || attn_hessian) st.cov_H[(size_t) il][(size_t) k].assign((size_t) (din * din), 0.0);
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
    std::vector<ggml_tensor *> cap_q((size_t) hp.n_layer, nullptr);
    std::vector<ggml_tensor *> cap_k((size_t) hp.n_layer, nullptr);
    lbq_graph_in in = { tok, pos, mask };
    lbq_graph_out out = lbq_forward(ctx, d, in, [&](int il, int w, ggml_tensor * h) {
        ggml_set_output(h);
        captured[(size_t) il][(size_t) w] = h;
        ggml_tensor * y = ggml_mul_mat(ctx, d.layer[(size_t) il].lin[w], h);
        ggml_mul_mat_set_prec(y, GGML_PREC_F32);
        if (attn_hessian && (w == LBQ_Q || w == LBQ_K)) {
            ggml_set_output(y);
            if (w == LBQ_Q) cap_q[(size_t) il] = y; else cap_k[(size_t) il] = y;
        }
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
    std::vector<float> buf, q_buf, k_buf;
    const bool need_full = full_cov || attn_hessian;
    for (int64_t s = 0; s < run_seqs; ++s) {
        ggml_backend_tensor_set(tok, calib_ids.data() + (size_t) (s * seq), 0, (size_t) seq * 4);
        ggml_backend_tensor_set(pos, pd.data(), 0, (size_t) seq * 4);
        ggml_backend_tensor_set(mask, md.data(), 0, md.size() * sizeof(ggml_fp16_t));
        if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) {
            ggml_backend_sched_free(sched); ggml_free(ctx);
            throw std::runtime_error("lbqat: calib compute failed");
        }
        for (int il = 0; il < hp.n_layer; ++il) {
            llama_boa_weights boa;
            if (attn_hessian && cap_q[(size_t) il] && cap_k[(size_t) il]) {
                q_buf.resize((size_t) ggml_nelements(cap_q[(size_t) il]));
                k_buf.resize((size_t) ggml_nelements(cap_k[(size_t) il]));
                ggml_backend_tensor_get(cap_q[(size_t) il], q_buf.data(), 0, q_buf.size() * sizeof(float));
                ggml_backend_tensor_get(cap_k[(size_t) il], k_buf.data(), 0, k_buf.size() * sizeof(float));
                boa = llama_boa_attention_weights(q_buf.data(), k_buf.data(), hp.n_head, hp.n_head_kv, hp.head_dim, seq);
                st.layer_attn_sparsity[(size_t) il] += boa.attn_sparsity / (double) run_seqs;
            }
            for (int k = 0; k < LBQ_N_LIN; ++k) {
                if (!attn_hessian && (k == LBQ_K || k == LBQ_V) && captured[(size_t) il][(size_t) k] == captured[(size_t) il][LBQ_Q]) continue;
                if (attn_hessian && k == LBQ_K && captured[(size_t) il][LBQ_K] == captured[(size_t) il][LBQ_Q]) continue;
                if (k == LBQ_UP && captured[(size_t) il][(size_t) k] == captured[(size_t) il][LBQ_GATE]) continue;
                ggml_tensor * ht = captured[(size_t) il][(size_t) k];
                const int64_t din = ht->ne[0], T = ht->ne[1];
                buf.resize((size_t) (din * T));
                ggml_backend_tensor_get(ht, buf.data(), 0, buf.size() * sizeof(float));
                auto & dr = st.diag_rms[(size_t) il][(size_t) k];
                for (int64_t t = 0; t < T; ++t) {
                    const double tw = (attn_hessian && k == LBQ_Q && !boa.tok_w_qk.empty()) ? boa.tok_w_qk[(size_t) t]
                                    : (attn_hessian && k == LBQ_V && !boa.tok_w_v.empty())  ? boa.tok_w_v[(size_t) t]
                                    : 1.0;
                    const float * xt = buf.data() + t * din;
                    for (int64_t j = 0; j < din; ++j) dr[(size_t) j] += tw * (double) xt[j] * (double) xt[j];
                    if (need_full) {
                        auto & H = st.cov_H[(size_t) il][(size_t) k];
                        for (int64_t j = 0; j < din; ++j) {
                            const double xj = tw * (double) xt[j];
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
            if (k == LBQ_K || (!attn_hessian && k == LBQ_V)) {
                st.diag_rms[(size_t) il][(size_t) k] = st.diag_rms[(size_t) il][LBQ_Q];
                if (need_full) st.cov_H[(size_t) il][(size_t) k] = st.cov_H[(size_t) il][LBQ_Q];
                continue;
            }
            if (k == LBQ_UP) {
                st.diag_rms[(size_t) il][(size_t) k] = st.diag_rms[(size_t) il][LBQ_GATE];
                if (need_full) st.cov_H[(size_t) il][(size_t) k] = st.cov_H[(size_t) il][LBQ_GATE];
                continue;
            }
            const int64_t din = hp.d_in(k);
            auto & dr = st.diag_rms[(size_t) il][(size_t) k];
            for (int64_t j = 0; j < din; ++j) dr[(size_t) j] = std::sqrt(dr[(size_t) j] * inv_tok);
            if (need_full) {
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
    int    hadamard_block = 0;
    double sparse_ratio = 0.0; // > 0: OATS / RS-MoE sparse outlier residual ratio (e.g. 0.01)
    int    sparse_iters = 2;
    bool   init_nabf = false;  // NABF null-space-aware binary factorization on active H span
    double nabf_thresh = 1e-3;
    std::vector<double> layer_bpw;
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
    if (o.init_nabf) {
        if (calib_ids.empty()) {
            throw std::invalid_argument("lbqat init: --init-nabf requires --train-ids calibration data");
        }
        if (o.sparse_ratio > 0.0) {
            throw std::invalid_argument("lbqat init: --init-nabf cannot be combined with --sparse-ratio > 0");
        }
        if (o.whiten != LB_WHITEN_NONE) {
            throw std::invalid_argument("lbqat init: --init-nabf cannot be combined with --init-whiten");
        }
    }
    lbq_calib_stats calib;
    const bool need_calib = (o.whiten != LB_WHITEN_NONE || o.init_nabf) && !calib_ids.empty();
    if (need_calib) {
        calib = lbq_collect_calib_stats(dense, calib_ids, o.seq, o.calib_seqs,
                                        o.whiten == LB_WHITEN_CHOLESKY || o.init_nabf, backends,
                                        softmax_attn, kv_f16, o.whiten == LB_WHITEN_ATTN_HESSIAN);
    }

    gguf_context * g = gguf_init_empty();
    gguf_set_val_f32(g, "lbqat.bpw", (float) o.bpw);
    gguf_set_val_bool(g, "lbqat.residual", o.residual);
    const char * wname = o.whiten == LB_WHITEN_ATTN_HESSIAN ? "attn-hessian"
                       : (o.whiten == LB_WHITEN_CHOLESKY ? "cholesky"
                       : (o.whiten == LB_WHITEN_DIAG ? "diag" : "none"));
    gguf_set_val_str(g, "lbqat.whiten", wname);
    if (o.init_nabf) {
        gguf_set_val_bool(g, "lbqat.init_nabf", true);
        gguf_set_val_f32(g, "lbqat.nabf_thresh", (float) o.nabf_thresh);
    }
    if (o.sparse_ratio > 0.0) {
        gguf_set_val_f32(g, "lbqat.sparse_ratio", (float) o.sparse_ratio);
    }

    const size_t max_t = (size_t) hp.n_layer * LBQ_N_LIN * 13 + 16;
    ggml_context * tctx = ggml_init({ max_t * ggml_tensor_overhead() + 4096, nullptr, true });
    std::vector<std::vector<float>> keep_f32;
    std::vector<std::vector<int32_t>> keep_i32;
    keep_f32.reserve(max_t);
    keep_i32.reserve(max_t);

    auto add_1d = [&](const std::string & name, std::vector<float> vals) {
        ggml_tensor * t = ggml_new_tensor_1d(tctx, GGML_TYPE_F32, (int64_t) vals.size());
        ggml_set_name(t, name.c_str());
        keep_f32.push_back(std::move(vals));
        t->data = keep_f32.back().data();
        gguf_add_tensor(g, t);
    };
    auto add_1d_i32 = [&](const std::string & name, std::vector<int32_t> vals) {
        ggml_tensor * t = ggml_new_tensor_1d(tctx, GGML_TYPE_I32, (int64_t) vals.size());
        ggml_set_name(t, name.c_str());
        keep_i32.push_back(std::move(vals));
        t->data = keep_i32.back().data();
        gguf_add_tensor(g, t);
    };
    auto add_2d = [&](const std::string & name, int64_t ne0, int64_t ne1, std::vector<float> vals) {
        ggml_tensor * t = ggml_new_tensor_2d(tctx, GGML_TYPE_F32, ne0, ne1);
        ggml_set_name(t, name.c_str());
        keep_f32.push_back(std::move(vals));
        t->data = keep_f32.back().data();
        gguf_add_tensor(g, t);
    };

    const char * pths[2] = { "pri", "res" };
    for (int il = 0; il < hp.n_layer; ++il) {
        const double l_bpw = (il < (int) o.layer_bpw.size()) ? o.layer_bpw[(size_t) il] : o.bpw;
        // When BoA attention Hessian is active, allocate per-projection BPW via CASP + RCO
        // using the layer's measured attention sparsity while preserving the layer's exact bit budget.
        std::vector<double> proj_bpw(LBQ_N_LIN, l_bpw);
        if (need_calib && o.whiten == LB_WHITEN_ATTN_HESSIAN && il < (int) calib.layer_attn_sparsity.size()) {
            const std::vector<double> psens = llama_casp_proj_sensitivities(calib.layer_attn_sparsity[(size_t) il]);
            std::vector<double> pcnts(LBQ_N_LIN);
            for (int k = 0; k < LBQ_N_LIN; ++k) pcnts[(size_t) k] = (double) hp.d_out(k) * (double) hp.d_in(k);
            const double lo_b = std::max(0.4, l_bpw * 0.5);
            const double hi_b = std::min(2.5, l_bpw * 1.5);
            proj_bpw = llama_rco_solve_bpw_schedule(psens, pcnts, l_bpw, lo_b, hi_b);
        }
        for (int k = 0; k < LBQ_N_LIN; ++k) {
            const int64_t d_out = hp.d_out(k), d_in = hp.d_in(k);
            const double sparse_bpw = o.sparse_ratio > 0.0 ? (48.0 * o.sparse_ratio + 32.0 / (double) std::max<int64_t>(1, d_in)) : 0.0;
            const double lb_bpw = std::max(0.25, proj_bpw[(size_t) k] - sparse_bpw);
            const int64_t r = llama_lb_choose_rank(d_out, d_in, lb_bpw, o.residual);
            std::vector<float> W = lbq_tensor_f32(dense.layer[(size_t) il].lin[k]);
            if (o.hadamard_block > 0) {
                llama_hadamard_rotate_weight_in(W.data(), d_out, d_in, o.hadamard_block, nullptr);
            }
            const std::vector<double> * dr = need_calib ? &calib.diag_rms[(size_t) il][(size_t) k] : nullptr;
            const std::vector<double> * ch = (need_calib && (o.whiten == LB_WHITEN_CHOLESKY || o.whiten == LB_WHITEN_ATTN_HESSIAN || o.init_nabf))
                ? &calib.cov_H[(size_t) il][(size_t) k] : nullptr;
            std::vector<llama_lb_path_host> paths;
            if (o.sparse_ratio > 0.0) {
                auto dec = llama_oats_sparse_dual_svid(
                    W.data(), d_out, d_in, r, o.residual, o.sparse_ratio, o.sparse_iters,
                    need_calib ? o.whiten : LB_WHITEN_NONE, dr, ch, o.whiten_alpha, o.refine_hg,
                    o.seed + (uint64_t) (il * LBQ_N_LIN + k) * 131u);
                paths = std::move(dec.paths);
                const std::string sbase = lbq_tn(il, lbq_lin_names[k]) + ".lb_sparse";
                add_1d_i32(sbase + ".row_ptr", std::move(dec.sparse.row_ptr));
                add_1d_i32(sbase + ".col_idx", std::move(dec.sparse.col_idx));
                add_1d(sbase + ".val", std::move(dec.sparse.values));
            } else if (o.init_nabf && ch) {
                paths = llama_nabf_dual_svid(
                    W.data(), d_out, d_in, r, o.residual, *ch, o.nabf_thresh, 2, o.refine_hg,
                    o.seed + (uint64_t) (il * LBQ_N_LIN + k) * 131u);
            } else {
                paths = llama_whitened_dual_svid(
                    W.data(), d_out, d_in, r, o.residual,
                    need_calib ? o.whiten : LB_WHITEN_NONE, dr, ch, o.whiten_alpha, o.refine_hg,
                    o.seed + (uint64_t) (il * LBQ_N_LIN + k) * 131u);
            }
            for (size_t pi = 0; pi < paths.size(); ++pi) {
                add_2d(lbq_pname(il, k, pths[pi], "u"), r, d_out, std::move(paths[pi].u));
                add_2d(lbq_pname(il, k, pths[pi], "v"), r, d_in,  std::move(paths[pi].v));
                add_1d(lbq_pname(il, k, pths[pi], "h"), std::move(paths[pi].h));
                add_1d(lbq_pname(il, k, pths[pi], "g"), std::move(paths[pi].g));
                add_1d(lbq_pname(il, k, pths[pi], "l"), std::move(paths[pi].l));
            }
        }
        if (!o.quiet) {
            fprintf(stderr, "init layer %d/%lld (bpw %.3f, whiten %s%s%s)\n", il + 1, (long long) hp.n_layer, l_bpw,
                    need_calib ? wname : "none", o.init_nabf ? "+nabf" : "", o.sparse_ratio > 0.0 ? "+sparse" : "");
        }
    }
    lbq_atomic_write(g, out_path);
    gguf_free(g);
    ggml_free(tctx);
}
