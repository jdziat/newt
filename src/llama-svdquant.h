#pragma once

// ============================================================================
// Llama SVDQuant / Nunchaku Hybrid Low-Bit + FP16 Low-Rank Outlier Branch
//
// Header-only C++17 implementation:
//   1. Exact top-r truncated SVD via deterministic subspace iteration with
//      modified Gram-Schmidt orthonormalization and cyclic Jacobi symmetric
//      eigendecomposition in FP64.
//   2. Balanced FP16 low-rank outlier factorization:
//        L1 = U_r * Sigma_r^{1/2}  [d_out, r] (IEEE-754 FP16)
//        L2 = Sigma_r^{1/2} * V_r^T [r, d_in] (IEEE-754 FP16)
//      absorbing extreme channel/weight outliers BEFORE quantizing the smooth
//      residual R = W - L1_f16 @ L2_f16 to low-bit:
//        - LLAMA_SVDQ_TQ1_58 (1.58-bit ternary {-1, 0, +1}, FLUTE-compatible)
//        - LLAMA_SVDQ_INT2   (2-bit FLUTE Lloyd-Max LUT)
//        - LLAMA_SVDQ_E8_2B  (2-bit NestQuant E8/4E8 nested lattice)
//        - LLAMA_SVDQ_INT4   (4-bit FLUTE Lloyd-Max LUT)
//   3. Zero-materialization fused CPU reference:
//        Y = X @ R_q^T + (X @ L2^T) @ L1^T
//      in FP64 accumulation (both matvec N=1 and batched matmul N>=1).
// ============================================================================

#include "llama-nestquant-qtip.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

enum llama_svdquant_residual_type {
    LLAMA_SVDQ_TQ1_58 = 0, // 1.58-bit ternary {-1, 0, +1} per-group (packed in FLUTE LUT format)
    LLAMA_SVDQ_INT2   = 1, // 2-bit Gaussian Lloyd-Max FLUTE LUT per-group
    LLAMA_SVDQ_E8_2B  = 2, // 2-bit NestQuant E8 / 4E8 nested lattice per-group
    LLAMA_SVDQ_INT4   = 3, // 4-bit Gaussian Lloyd-Max FLUTE LUT per-group
};

namespace llama_svdq_detail {

// Modified Gram-Schmidt orthonormalization of column-major matrix A [rows x cols]
// stored row-major as A[r * cols + c]. Returns effective rank (nonzero cols).
static inline void mgs_orthonormalize(std::vector<double> & A, int rows, int cols) {
    // Re-orthogonalize twice (classical + modified GS2) for machine-precision orthogonality.
    for (int c = 0; c < cols; ++c) {
        for (int pass = 0; pass < 2; ++pass) {
            for (int prev = 0; prev < c; ++prev) {
                double dot = 0.0;
                for (int r = 0; r < rows; ++r) {
                    dot += A[(size_t) r * (size_t) cols + (size_t) prev] *
                           A[(size_t) r * (size_t) cols + (size_t) c];
                }
                for (int r = 0; r < rows; ++r) {
                    A[(size_t) r * (size_t) cols + (size_t) c] -=
                        dot * A[(size_t) r * (size_t) cols + (size_t) prev];
                }
            }
        }
        double norm2 = 0.0;
        for (int r = 0; r < rows; ++r) {
            const double v = A[(size_t) r * (size_t) cols + (size_t) c];
            norm2 += v * v;
        }
        if (norm2 > 1e-28) {
            const double inv_norm = 1.0 / std::sqrt(norm2);
            for (int r = 0; r < rows; ++r) {
                A[(size_t) r * (size_t) cols + (size_t) c] *= inv_norm;
            }
        } else {
            for (int r = 0; r < rows; ++r) {
                A[(size_t) r * (size_t) cols + (size_t) c] = 0.0;
            }
        }
    }
}

// Exact symmetric cyclic Jacobi eigendecomposition of G [k x k] (row-major):
//   G = V * diag(evals) * V^T, columns of V are eigenvectors (stored row-major V[i * k + j]).
static inline void jacobi_sym_eigen(
        std::vector<double> & G,
        int                   k,
        std::vector<double> & evals,
        std::vector<double> & V) {
    V.assign((size_t) k * (size_t) k, 0.0);
    for (int i = 0; i < k; ++i) {
        V[(size_t) i * (size_t) k + (size_t) i] = 1.0;
    }

    constexpr int max_sweeps = 64;
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        double max_off = 0.0;
        for (int p = 0; p < k; ++p) {
            for (int q = p + 1; q < k; ++q) {
                max_off = std::max(max_off, std::fabs(G[(size_t) p * (size_t) k + (size_t) q]));
            }
        }
        if (max_off < 1e-14) {
            break;
        }

        for (int p = 0; p < k; ++p) {
            for (int q = p + 1; q < k; ++q) {
                const double gpq = G[(size_t) p * (size_t) k + (size_t) q];
                if (std::fabs(gpq) < 1e-16) continue;

                const double gpp = G[(size_t) p * (size_t) k + (size_t) p];
                const double gqq = G[(size_t) q * (size_t) k + (size_t) q];
                const double tau = (gqq - gpp) / (2.0 * gpq);
                const double t   = (tau >= 0.0)
                    ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                    : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;

                G[(size_t) p * (size_t) k + (size_t) p] = gpp - t * gpq;
                G[(size_t) q * (size_t) k + (size_t) q] = gqq + t * gpq;
                G[(size_t) p * (size_t) k + (size_t) q] = 0.0;
                G[(size_t) q * (size_t) k + (size_t) p] = 0.0;

                for (int r = 0; r < k; ++r) {
                    if (r == p || r == q) continue;
                    const double grp = G[(size_t) r * (size_t) k + (size_t) p];
                    const double grq = G[(size_t) r * (size_t) k + (size_t) q];
                    const double nrp = c * grp - s * grq;
                    const double nrq = s * grp + c * grq;
                    G[(size_t) r * (size_t) k + (size_t) p] = nrp;
                    G[(size_t) p * (size_t) k + (size_t) r] = nrp;
                    G[(size_t) r * (size_t) k + (size_t) q] = nrq;
                    G[(size_t) q * (size_t) k + (size_t) r] = nrq;
                }

                for (int r = 0; r < k; ++r) {
                    const double vrp = V[(size_t) r * (size_t) k + (size_t) p];
                    const double vrq = V[(size_t) r * (size_t) k + (size_t) q];
                    V[(size_t) r * (size_t) k + (size_t) p] = c * vrp - s * vrq;
                    V[(size_t) r * (size_t) k + (size_t) q] = s * vrp + c * vrq;
                }
            }
        }
    }

    evals.resize((size_t) k);
    for (int i = 0; i < k; ++i) {
        evals[(size_t) i] = G[(size_t) i * (size_t) k + (size_t) i];
    }
}

// Compute top-rank truncated SVD of W [d_out, d_in]:
//   W ~= U_r [d_out, r] * diag(S_r) * Vt_r [r, d_in]
// Uses deterministic subspace iteration (oversampling +16, 5 power iterations)
// with FP64 MGS and exact cyclic Jacobi eigendecomposition of the small Gram matrix.
static inline void truncated_svd(
        const float *         W,
        int                   d_out,
        int                   d_in,
        int                   rank,
        uint64_t              seed,
        std::vector<double> & U_r,
        std::vector<double> & S_r,
        std::vector<double> & Vt_r) {
    const int min_dim = std::min(d_out, d_in);
    const int r_eff   = std::max(0, std::min(rank, min_dim));
    U_r.assign((size_t) d_out * (size_t) r_eff, 0.0);
    S_r.assign((size_t) r_eff, 0.0);
    Vt_r.assign((size_t) r_eff * (size_t) d_in, 0.0);
    if (r_eff == 0) return;

    const int k = std::min(min_dim, r_eff + 16);

    // Deterministic standard normal test matrix Omega [d_in, k] via Box-Muller.
    std::vector<double> Z((size_t) d_in * (size_t) k);
    uint64_t st = seed ^ 0x5356445155414E54ULL;
    for (size_t i = 0; i < Z.size(); ++i) {
        const double u1 = std::max(((double) (llama_nq_detail::splitmix64(st) >> 11) + 0.5) * (1.0 / 9007199254740992.0), 1e-15);
        const double u2 = ((double) (llama_nq_detail::splitmix64(st) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        Z[i] = std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
    }

    std::vector<double> Q((size_t) d_out * (size_t) k, 0.0);

    auto mul_W_Z = [&](const std::vector<double> & in_Z, std::vector<double> & out_Q) {
        std::fill(out_Q.begin(), out_Q.end(), 0.0);
        for (int m = 0; m < d_out; ++m) {
            const float * w_row = W + (size_t) m * (size_t) d_in;
            double *      q_row = out_Q.data() + (size_t) m * (size_t) k;
            for (int n = 0; n < d_in; ++n) {
                const double wmn = (double) w_row[n];
                const double * z_row = in_Z.data() + (size_t) n * (size_t) k;
                for (int j = 0; j < k; ++j) {
                    q_row[j] += wmn * z_row[j];
                }
            }
        }
    };

    auto mul_Wt_Q = [&](const std::vector<double> & in_Q, std::vector<double> & out_Z) {
        std::fill(out_Z.begin(), out_Z.end(), 0.0);
        for (int m = 0; m < d_out; ++m) {
            const float *  w_row = W + (size_t) m * (size_t) d_in;
            const double * q_row = in_Q.data() + (size_t) m * (size_t) k;
            for (int n = 0; n < d_in; ++n) {
                const double wmn = (double) w_row[n];
                double * z_row = out_Z.data() + (size_t) n * (size_t) k;
                for (int j = 0; j < k; ++j) {
                    z_row[j] += wmn * q_row[j];
                }
            }
        }
    };

    // Subspace iteration: Q = orth(W * Z), then 5 steps of Z = orth(W^T * Q), Q = orth(W * Z).
    mul_W_Z(Z, Q);
    mgs_orthonormalize(Q, d_out, k);

    constexpr int n_power_iters = 5;
    for (int it = 0; it < n_power_iters; ++it) {
        mul_Wt_Q(Q, Z);
        mgs_orthonormalize(Z, d_in, k);
        mul_W_Z(Z, Q);
        mgs_orthonormalize(Q, d_out, k);
    }

    // Project B = Q^T * W [k, d_in]
    std::vector<double> B((size_t) k * (size_t) d_in, 0.0);
    for (int m = 0; m < d_out; ++m) {
        const double * q_row = Q.data() + (size_t) m * (size_t) k;
        const float *  w_row = W + (size_t) m * (size_t) d_in;
        for (int j = 0; j < k; ++j) {
            const double qmj = q_row[j];
            double * b_row = B.data() + (size_t) j * (size_t) d_in;
            for (int n = 0; n < d_in; ++n) {
                b_row[n] += qmj * (double) w_row[n];
            }
        }
    }

    // Small Gram matrix G = B * B^T [k, k]
    std::vector<double> G((size_t) k * (size_t) k, 0.0);
    for (int i = 0; i < k; ++i) {
        const double * bi = B.data() + (size_t) i * (size_t) d_in;
        for (int j = i; j < k; ++j) {
            const double * bj = B.data() + (size_t) j * (size_t) d_in;
            double s = 0.0;
            for (int n = 0; n < d_in; ++n) {
                s += bi[n] * bj[n];
            }
            G[(size_t) i * (size_t) k + (size_t) j] = s;
            G[(size_t) j * (size_t) k + (size_t) i] = s;
        }
    }

    std::vector<double> evals, U_B;
    jacobi_sym_eigen(G, k, evals, U_B);

    // Sort eigenpairs by descending eigenvalue.
    std::vector<int> order((size_t) k);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return evals[(size_t) a] > evals[(size_t) b];
    });

    for (int r = 0; r < r_eff; ++r) {
        const int    col = order[(size_t) r];
        const double ev  = evals[(size_t) col];
        const double sig = (ev > 1e-24) ? std::sqrt(ev) : 0.0;
        S_r[(size_t) r]  = sig;
        if (sig <= 0.0) continue;

        // U_r[:, r] = Q * U_B[:, col]
        for (int m = 0; m < d_out; ++m) {
            const double * q_row = Q.data() + (size_t) m * (size_t) k;
            double s = 0.0;
            for (int j = 0; j < k; ++j) {
                s += q_row[j] * U_B[(size_t) j * (size_t) k + (size_t) col];
            }
            U_r[(size_t) m * (size_t) r_eff + (size_t) r] = s;
        }

        // Vt_r[r, :] = (1 / sig) * U_B[:, col]^T * B
        const double inv_sig = 1.0 / sig;
        double * vt_row = Vt_r.data() + (size_t) r * (size_t) d_in;
        for (int j = 0; j < k; ++j) {
            const double coeff = U_B[(size_t) j * (size_t) k + (size_t) col] * inv_sig;
            const double * b_row = B.data() + (size_t) j * (size_t) d_in;
            for (int n = 0; n < d_in; ++n) {
                vt_row[n] += coeff * b_row[n];
            }
        }
    }
}

} // namespace llama_svdq_detail

// ============================================================================
// SVDQuant Hybrid Layer Representation & Decomposition
// ============================================================================

struct llama_svdquant_layer {
    int                               d_out         = 0;
    int                               d_in          = 0;
    int                               rank          = 0;
    int                               group_size    = 128;
    llama_svdquant_residual_type residual_type = LLAMA_SVDQ_INT2;

    // Balanced FP16 low-rank outlier branch: W_lr = L1_f16 @ L2_f16
    std::vector<uint16_t> L1_f16;          // [d_out, rank] row-major FP16
    std::vector<uint16_t> L2_f16;          // [rank, d_in]  row-major FP16
    std::vector<float>    singular_values; // [rank] top singular values

    // Smooth low-bit quantized residual R_q ~= W - L1_f16 @ L2_f16
    llama_flute_packed        residual_flute; // used for TQ1_58, INT2, INT4
    llama_nestquant_e8_packed residual_e8;    // used for E8_2B

    double bits_per_weight_effective() const {
        const double n_w = (double) d_out * (double) d_in;
        if (n_w <= 0.0) return 0.0;
        const double lr_bits = 16.0 * (double) rank * (double) (d_out + d_in);
        double res_bits = 0.0;
        if (residual_type == LLAMA_SVDQ_E8_2B) {
            res_bits = residual_e8.bits_per_weight_effective() * n_w;
        } else if (residual_type == LLAMA_SVDQ_TQ1_58) {
            // Theoretical ternary entropy log2(3) ~= 1.585 bpw + FP16 group scale
            res_bits = (1.5849625 + 16.0 / (double) group_size) * n_w;
        } else {
            res_bits = ((double) residual_flute.bits + 16.0 / (double) group_size) * n_w;
        }
        return (lr_bits + res_bits) / n_w;
    }
};

// Decompose W [d_out, d_in] into balanced FP16 low-rank outlier branch (L1, L2)
// of rank `rank` + low-bit quantized smooth residual R_q.
static inline llama_svdquant_layer llama_svdquant_decompose(
        const float *                     W,
        int                               d_out,
        int                               d_in,
        int                               rank,
        llama_svdquant_residual_type residual_type,
        int                               group_size = 128,
        uint64_t                          seed       = 0x53564451ULL) {
    llama_svdquant_layer layer;
    layer.d_out         = d_out;
    layer.d_in          = d_in;
    layer.rank          = std::max(0, std::min(rank, std::min(d_out, d_in)));
    layer.group_size    = group_size;
    layer.residual_type = residual_type;

    if (d_out <= 0 || d_in <= 0) {
        return layer;
    }

    const int r = layer.rank;
    std::vector<float> R(W, W + (size_t) d_out * (size_t) d_in);

    if (r > 0) {
        std::vector<double> U_r, S_r, Vt_r;
        llama_svdq_detail::truncated_svd(W, d_out, d_in, r, seed, U_r, S_r, Vt_r);

        layer.L1_f16.resize((size_t) d_out * (size_t) r);
        layer.L2_f16.resize((size_t) r * (size_t) d_in);
        layer.singular_values.resize((size_t) r);

        std::vector<float> L1_f32((size_t) d_out * (size_t) r);
        std::vector<float> L2_f32((size_t) r * (size_t) d_in);

        for (int j = 0; j < r; ++j) {
            const double sig      = S_r[(size_t) j];
            const double sqrt_sig = (sig > 0.0) ? std::sqrt(sig) : 0.0;
            layer.singular_values[(size_t) j] = (float) sig;

            for (int m = 0; m < d_out; ++m) {
                const uint16_t h = llama_nq_fp32_to_fp16((float) (U_r[(size_t) m * (size_t) r + (size_t) j] * sqrt_sig));
                layer.L1_f16[(size_t) m * (size_t) r + (size_t) j] = h;
                L1_f32[(size_t) m * (size_t) r + (size_t) j]       = llama_nq_fp16_to_fp32(h);
            }
            for (int n = 0; n < d_in; ++n) {
                const uint16_t h = llama_nq_fp32_to_fp16((float) (sqrt_sig * Vt_r[(size_t) j * (size_t) d_in + (size_t) n]));
                layer.L2_f16[(size_t) j * (size_t) d_in + (size_t) n] = h;
                L2_f32[(size_t) j * (size_t) d_in + (size_t) n]       = llama_nq_fp16_to_fp32(h);
            }
        }

        // Subtract the exact FP16-rounded low-rank branch so FP16 rounding error
        // is also absorbed into the smooth residual R before quantization.
        for (int m = 0; m < d_out; ++m) {
            float *       r_row  = R.data() + (size_t) m * (size_t) d_in;
            const float * l1_row = L1_f32.data() + (size_t) m * (size_t) r;
            for (int j = 0; j < r; ++j) {
                const double l1mj = (double) l1_row[j];
                const float * l2_row = L2_f32.data() + (size_t) j * (size_t) d_in;
                for (int n = 0; n < d_in; ++n) {
                    r_row[n] = (float) ((double) r_row[n] - l1mj * (double) l2_row[n]);
                }
            }
        }
    }

    // Quantize smooth residual R into the selected low-bit format.
    switch (residual_type) {
        case LLAMA_SVDQ_TQ1_58: {
            // 1.58-bit ternary codebook {-1, 0, +1} packed in FLUTE 2-bit LUT container
            // so it executes directly on the FLUTE SRAM-LUT CUDA kernel as well.
            static constexpr float ternary_lut[4] = { -1.0f, 0.0f, 1.0f, 0.0f };
            layer.residual_flute = llama_flute_pack_lut_weights(
                R.data(), d_out, d_in, /*bits=*/2, group_size, ternary_lut);
            break;
        }
        case LLAMA_SVDQ_INT2: {
            layer.residual_flute = llama_flute_pack_lut_weights(
                R.data(), d_out, d_in, /*bits=*/2, group_size, nullptr);
            break;
        }
        case LLAMA_SVDQ_E8_2B: {
            layer.residual_e8 = llama_nestquant_e8_pack(
                R.data(), d_out, d_in, /*q=*/4, group_size, /*hadamard_dim=*/0);
            break;
        }
        case LLAMA_SVDQ_INT4: {
            layer.residual_flute = llama_flute_pack_lut_weights(
                R.data(), d_out, d_in, /*bits=*/4, group_size, nullptr);
            break;
        }
    }

    return layer;
}

// Convenience overload accepting integer bit-width:
//   quant_bits == 1 -> LLAMA_SVDQ_TQ1_58 (1.58-bit ternary)
//   quant_bits == 2 -> LLAMA_SVDQ_INT2   (2-bit FLUTE LUT)
//   quant_bits == 4 -> LLAMA_SVDQ_INT4   (4-bit FLUTE LUT)
static inline llama_svdquant_layer llama_svdquant_decompose(
        const float * W,
        int           d_out,
        int           d_in,
        int           rank,
        int           quant_bits,
        int           group_size = 128) {
    llama_svdquant_residual_type rtype = LLAMA_SVDQ_INT2;
    if (quant_bits <= 1)      rtype = LLAMA_SVDQ_TQ1_58;
    else if (quant_bits == 2) rtype = LLAMA_SVDQ_INT2;
    else                      rtype = LLAMA_SVDQ_INT4;
    return llama_svdquant_decompose(W, d_out, d_in, rank, rtype, group_size);
}

// Reconstruct full dequantized weight matrix W_hat = R_q + L1_f16 @ L2_f16
// (for weight-space MSE analysis and verification).
static inline void llama_svdquant_dequant(
        const llama_svdquant_layer & layer,
        float *                           W_out) {
    if (layer.residual_type == LLAMA_SVDQ_E8_2B) {
        llama_nestquant_e8_dequant(layer.residual_e8, W_out, /*invert_hadamard=*/true);
    } else {
        llama_flute_dequant(layer.residual_flute, W_out);
    }

    if (layer.rank <= 0) return;

    const int d_out = layer.d_out;
    const int d_in  = layer.d_in;
    const int r     = layer.rank;

    std::vector<float> L2_f32((size_t) r * (size_t) d_in);
    for (size_t i = 0; i < L2_f32.size(); ++i) {
        L2_f32[i] = llama_nq_fp16_to_fp32(layer.L2_f16[i]);
    }

    for (int m = 0; m < d_out; ++m) {
        float * dst = W_out + (size_t) m * (size_t) d_in;
        for (int j = 0; j < r; ++j) {
            const double l1mj = (double) llama_nq_fp16_to_fp32(layer.L1_f16[(size_t) m * (size_t) r + (size_t) j]);
            const float * l2_row = L2_f32.data() + (size_t) j * (size_t) d_in;
            for (int n = 0; n < d_in; ++n) {
                dst[n] = (float) ((double) dst[n] + l1mj * (double) l2_row[n]);
            }
        }
    }
}

// Fused zero-materialization CPU FP64 reference GEMM:
//   Y[N, d_out] = X[N, d_in] @ R_q^T + (X[N, d_in] @ L2^T) @ L1^T
static inline void llama_svdquant_matmul_ref(
        const llama_svdquant_layer & layer,
        const float *                     X,
        int                               N,
        double *                          Y_f64) {
    const int d_out = layer.d_out;
    const int d_in  = layer.d_in;
    const int r     = layer.rank;

    // 1. Low-bit residual matmul: Y = X @ R_q^T
    if (layer.residual_type == LLAMA_SVDQ_E8_2B) {
        llama_nestquant_e8_matmul_ref(layer.residual_e8, X, N, Y_f64, /*already_rotated=*/false);
    } else {
        llama_flute_matmul_ref(layer.residual_flute, X, N, Y_f64);
    }

    if (r <= 0) return;

    // 2. Low-rank projection: Z[N, r] = X[N, d_in] @ L2[r, d_in]^T
    std::vector<double> Z((size_t) N * (size_t) r, 0.0);
    for (int n = 0; n < N; ++n) {
        const float * x_row = X + (size_t) n * (size_t) d_in;
        for (int j = 0; j < r; ++j) {
            const uint16_t * l2_row = layer.L2_f16.data() + (size_t) j * (size_t) d_in;
            double acc = 0.0;
            for (int k = 0; k < d_in; ++k) {
                acc += (double) x_row[k] * (double) llama_nq_fp16_to_fp32(l2_row[k]);
            }
            Z[(size_t) n * (size_t) r + (size_t) j] = acc;
        }
    }

    // 3. Low-rank epilogue: Y[N, d_out] += Z[N, r] @ L1[d_out, r]^T
    for (int n = 0; n < N; ++n) {
        const double * z_row = Z.data() + (size_t) n * (size_t) r;
        double *       y_row = Y_f64 + (size_t) n * (size_t) d_out;
        for (int m = 0; m < d_out; ++m) {
            const uint16_t * l1_row = layer.L1_f16.data() + (size_t) m * (size_t) r;
            double acc = 0.0;
            for (int j = 0; j < r; ++j) {
                acc += z_row[j] * (double) llama_nq_fp16_to_fp32(l1_row[j]);
            }
            y_row[m] += acc;
        }
    }
}

// Single-token decode matvec convenience wrapper (FP64 internal accumulation -> FP32 output):
//   y[d_out] = R_q @ x + L1 @ (L2 @ x)
static inline void llama_svdquant_matvec_ref(
        const llama_svdquant_layer & layer,
        const float *                     x,
        float *                           y_out) {
    std::vector<double> y_f64((size_t) layer.d_out, 0.0);
    llama_svdquant_matmul_ref(layer, x, /*N=*/1, y_f64.data());
    for (int m = 0; m < layer.d_out; ++m) {
        y_out[m] = (float) y_f64[(size_t) m];
    }
}
