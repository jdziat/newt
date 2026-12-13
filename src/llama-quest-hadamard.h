// Native C++ Fast Walsh-Hadamard Transform (FWHT) & SpinQuant / QuaRot RMSNorm offline folding
// for QuEST / incoherence preprocessing (IST-DASLab/QuEST, SpinQuant, QuaRot).
//
// Properties:
//   - Orthonormal block-diagonal Walsh-Hadamard transform H_b (b power of 2, H_b = H_b^T = H_b^{-1}).
//   - Optional deterministic Rademacher sign flip D = diag(+-1) for randomized Hadamard H_b D.
//   - Offline RMSNorm + Linear folding: for y = W (gamma * rmsnorm(x)), rotating input coordinates
//     by orthogonal Q = H_b D leaves ||x||_2 invariant, so RMSNorm(Q x) = Q RMSNorm(x) and
//     W' = W diag(gamma) Q^T gives W' RMSNorm(Q x) == W (gamma * RMSNorm(x)) identically!

#pragma once

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

inline bool llama_is_pow2(int64_t n) {
    return n > 0 && (n & (n - 1)) == 0;
}

inline int64_t llama_largest_pow2_divisor(int64_t n, int64_t max_block) {
    if (n <= 0) return 1;
    int64_t b = 1;
    while (b * 2 <= max_block && (n % (b * 2)) == 0) b *= 2;
    return b;
}

// Deterministic Rademacher +-1 vector of length `dim` using SplitMix64 (matches CUDA/CPU RNG style).
inline std::vector<float> llama_rademacher_signs(int64_t dim, uint64_t seed) {
    std::vector<float> s((size_t) dim);
    for (int64_t i = 0; i < dim; ++i) {
        uint64_t z = seed ^ ((uint64_t) i * 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        z = z ^ (z >> 31);
        s[(size_t) i] = (z & 1ULL) ? 1.0f : -1.0f;
    }
    return s;
}

// In-place orthonormal Walsh-Hadamard transform on a single contiguous block of power-of-2 length `n`.
inline void llama_fwht_block_inplace(float * x, int64_t n) {
    if (!llama_is_pow2(n)) {
        throw std::invalid_argument("llama_fwht_block_inplace: block size must be power of 2");
    }
    for (int64_t h = 1; h < n; h <<= 1) {
        for (int64_t i = 0; i < n; i += (h << 1)) {
            for (int64_t j = i; j < i + h; ++j) {
                const float u = x[j];
                const float v = x[j + h];
                x[j]     = u + v;
                x[j + h] = u - v;
            }
        }
    }
    const float inv_sqrt = 1.0f / std::sqrt((float) n);
    for (int64_t i = 0; i < n; ++i) x[i] *= inv_sqrt;
}

// In-place block-diagonal orthonormal FWHT along the last dimension `d` of row-major `[rows, d]`.
// If `block_size <= 0` or doesn't divide `d`, uses the largest power-of-2 divisor <= `block_size` (or <= `d`).
inline int64_t llama_fwht_rows_inplace(float * data, int64_t rows, int64_t d, int64_t block_size = 0) {
    const int64_t eff_block = (block_size > 0 && llama_is_pow2(block_size) && (d % block_size) == 0)
        ? block_size
        : llama_largest_pow2_divisor(d, block_size > 0 ? block_size : d);
    if (eff_block <= 1) return 1;
    for (int64_t r = 0; r < rows; ++r) {
        float * row = data + r * d;
        for (int64_t off = 0; off < d; off += eff_block) {
            llama_fwht_block_inplace(row + off, eff_block);
        }
    }
    return eff_block;
}

// Apply Q = H_b D (forward) or Q^T = D H_b (inverse) to every row of `data [rows, d]`.
// If `signs` is non-null, it has length `d` with entries in {-1, +1}.
inline int64_t llama_hadamard_apply_rows(float * data, int64_t rows, int64_t d, int64_t block_size,
                                              const float * signs, bool inverse = false) {
    if (!inverse) {
        if (signs) {
            for (int64_t r = 0; r < rows; ++r) {
                float * row = data + r * d;
                for (int64_t c = 0; c < d; ++c) row[c] *= signs[c];
            }
        }
        return llama_fwht_rows_inplace(data, rows, d, block_size);
    } else {
        const int64_t b = llama_fwht_rows_inplace(data, rows, d, block_size);
        if (signs) {
            for (int64_t r = 0; r < rows; ++r) {
                float * row = data + r * d;
                for (int64_t c = 0; c < d; ++c) row[c] *= signs[c];
            }
        }
        return b;
    }
}

// Rotate weight matrix W [d_out, d_in] on input columns: W_rot = W * Q^T = (W * D) * H_b^T = (W * D) * H_b
// so that W_rot * (Q x) == W * x for every input x.
inline int64_t llama_hadamard_rotate_weight_in(float * W, int64_t d_out, int64_t d_in, int64_t block_size,
                                                    const float * signs = nullptr) {
    // Each row w_i^T of W becomes w_i^T Q^T = (Q w_i)^T = (H_b D w_i)^T.
    return llama_hadamard_apply_rows(W, d_out, d_in, block_size, signs, /*inverse=*/false);
}

// Rotate weight matrix W [d_out, d_in] on output rows: W_rot = Q * W = H_b * D * W
// so that W_rot * x == Q * (W * x).
inline int64_t llama_hadamard_rotate_weight_out(float * W, int64_t d_out, int64_t d_in, int64_t block_size,
                                                     const float * signs = nullptr) {
    // Transpose to [d_in, d_out], apply Q to rows, transpose back.
    std::vector<float> Wt((size_t) d_in * (size_t) d_out);
    for (int64_t r = 0; r < d_out; ++r)
        for (int64_t c = 0; c < d_in; ++c)
            Wt[(size_t) c * d_out + r] = W[(size_t) r * d_in + c];
    const int64_t b = llama_hadamard_apply_rows(Wt.data(), d_in, d_out, block_size, signs, /*inverse=*/false);
    for (int64_t r = 0; r < d_out; ++r)
        for (int64_t c = 0; c < d_in; ++c)
            W[(size_t) r * d_in + c] = Wt[(size_t) c * d_out + r];
    return b;
}

// SpinQuant / QuaRot offline RMSNorm + Linear pair folding:
//   Given y = W_next * (gamma .* RMSNorm(x)) where x = W_prev * h:
//   1. Absorb gamma into W_next: W_next_folded = W_next * diag(gamma), gamma_new = ones.
//   2. Rotate residual stream by orthogonal Q = H_b D:
//        W_prev_new = Q * W_prev   (if W_prev != nullptr)
//        W_next_new = W_next_folded * Q^T
//   Because Q is orthogonal, ||Q x||_2 == ||x||_2, so RMSNorm(Q x) = Q RMSNorm(x) and
//   W_next_new * (1 .* RMSNorm(W_prev_new * h)) == W_next * (gamma .* RMSNorm(W_prev * h)) identically!
inline int64_t llama_fold_hadamard_rmsnorm_pair(
        float * W_next, int64_t d_out_next, int64_t d_hidden,
        float * rmsnorm_gamma,
        float * W_prev, int64_t d_in_prev,
        int64_t block_size, const float * signs = nullptr) {
    if (rmsnorm_gamma) {
        for (int64_t r = 0; r < d_out_next; ++r) {
            float * row = W_next + r * d_hidden;
            for (int64_t c = 0; c < d_hidden; ++c) row[c] *= rmsnorm_gamma[c];
        }
        for (int64_t c = 0; c < d_hidden; ++c) rmsnorm_gamma[c] = 1.0f;
    }
    const int64_t b = llama_hadamard_rotate_weight_in(W_next, d_out_next, d_hidden, block_size, signs);
    if (W_prev && d_in_prev > 0) {
        llama_hadamard_rotate_weight_out(W_prev, d_hidden, d_in_prev, b, signs);
    }
    return b;
}
