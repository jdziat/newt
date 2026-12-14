// Native C++ OATS / RS-MoE Sparse Outlier Residual CSR primitives.
// Extracts top-k Hessian-saliency entries (w_ij^2 * H_jj) into compact CSR format
// for W ~= S_sparse + LB(W - S_sparse) factorization.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

struct llama_csr_matrix {
    int64_t d_out = 0;
    int64_t d_in  = 0;
    std::vector<int32_t> row_ptr;
    std::vector<int32_t> col_idx;
    std::vector<float>   values;

    int64_t nnz() const { return (int64_t) values.size(); }

    // Exact exported storage cost: FP16 value (16b) + I32 col_idx (32b) = 48 bits/nnz, plus I32 row_ptr.
    double effective_bpw() const {
        const double denom = (double) std::max<int64_t>(1, d_out * d_in);
        const double bits  = 48.0 * (double) nnz() + 32.0 * (double) row_ptr.size();
        return bits / denom;
    }
};

// Extract the top `keep_ratio` entries of W [d_out, d_in] ranked by saliency w_ij^2 * diag_h[j].
// Writes (W - S) into `dense_rem` and returns S in CSR format.
inline llama_csr_matrix llama_extract_sparse_outliers(
        const float * W,
        int64_t d_out,
        int64_t d_in,
        double keep_ratio,
        const std::vector<double> * diag_h,
        std::vector<float> & dense_rem) {
    if (d_out <= 0 || d_in <= 0) {
        throw std::invalid_argument("llama_extract_sparse_outliers: dimensions must be positive");
    }
    const int64_t total = d_out * d_in;
    dense_rem.assign(W, W + (size_t) total);

    llama_csr_matrix csr;
    csr.d_out = d_out;
    csr.d_in  = d_in;
    csr.row_ptr.assign((size_t) (d_out + 1), 0);

    if (keep_ratio <= 0.0) {
        return csr;
    }
    const int64_t k = std::max<int64_t>(1, std::min<int64_t>(total, (int64_t) std::llround(keep_ratio * (double) total)));

    std::vector<double> saliency((size_t) total);
    if (diag_h && (int64_t) diag_h->size() != d_in) {
        throw std::invalid_argument("llama_extract_sparse_outliers: diag_h length must equal d_in");
    }
    const bool use_h = diag_h != nullptr;
    for (int64_t r = 0; r < d_out; ++r) {
        for (int64_t c = 0; c < d_in; ++c) {
            const size_t idx = (size_t) (r * d_in + c);
            const double wv  = (double) W[idx];
            const double hj  = use_h ? std::max((*diag_h)[(size_t) c], 1e-12) : 1.0;
            saliency[idx] = wv * wv * hj;
        }
    }

    std::vector<int64_t> order((size_t) total);
    std::iota(order.begin(), order.end(), 0);
    const int64_t pivot = total - k;
    std::nth_element(order.begin(), order.begin() + (ptrdiff_t) pivot, order.end(),
                     [&](int64_t a, int64_t b) { return saliency[(size_t) a] < saliency[(size_t) b]; });

    std::vector<uint8_t> selected((size_t) total, 0);
    for (int64_t idx = pivot; idx < total; ++idx) {
        selected[(size_t) order[(size_t) idx]] = 1;
    }

    csr.col_idx.reserve((size_t) k);
    csr.values.reserve((size_t) k);
    for (int64_t r = 0; r < d_out; ++r) {
        csr.row_ptr[(size_t) r] = (int32_t) csr.values.size();
        for (int64_t c = 0; c < d_in; ++c) {
            const size_t idx = (size_t) (r * d_in + c);
            if (selected[idx]) {
                csr.col_idx.push_back((int32_t) c);
                csr.values.push_back(W[idx]);
                dense_rem[idx] = 0.0f;
            }
        }
    }
    csr.row_ptr[(size_t) d_out] = (int32_t) csr.values.size();
    return csr;
}

// Accumulate Y += S * X where X is [d_in, n_tokens] (token-major rows X[t * d_in + c]).
inline void llama_csr_spmm_add(
        const llama_csr_matrix & csr,
        const float * X,
        float * Y,
        int64_t n_tokens) {
    for (int64_t t = 0; t < n_tokens; ++t) {
        const float * xt = X + t * csr.d_in;
        float       * yt = Y + t * csr.d_out;
        for (int64_t r = 0; r < csr.d_out; ++r) {
            const int32_t p0 = csr.row_ptr[(size_t) r];
            const int32_t p1 = csr.row_ptr[(size_t) (r + 1)];
            double acc = 0.0;
            for (int32_t p = p0; p < p1; ++p) {
                acc += (double) csr.values[(size_t) p] * (double) xt[csr.col_idx[(size_t) p]];
            }
            yt[r] += (float) acc;
        }
    }
}

inline void llama_csr_validate(const llama_csr_matrix & csr) {
    if (csr.d_out <= 0 || csr.d_in <= 0) {
        throw std::invalid_argument("llama_csr_validate: dimensions must be positive");
    }
    if ((int64_t) csr.row_ptr.size() != csr.d_out + 1) {
        throw std::invalid_argument("llama_csr_validate: row_ptr length must be d_out + 1");
    }
    if (csr.col_idx.size() != csr.values.size()) {
        throw std::invalid_argument("llama_csr_validate: col_idx and values length mismatch");
    }
    const int32_t nnz = (int32_t) csr.values.size();
    if (csr.row_ptr[0] != 0 || csr.row_ptr[(size_t) csr.d_out] != nnz) {
        throw std::invalid_argument("llama_csr_validate: row_ptr endpoints must be 0 and nnz");
    }
    for (int64_t r = 0; r < csr.d_out; ++r) {
        if (csr.row_ptr[(size_t) r] < 0 || csr.row_ptr[(size_t) r] > csr.row_ptr[(size_t) (r + 1)]) {
            throw std::invalid_argument("llama_csr_validate: row_ptr must be non-decreasing");
        }
    }
    for (int32_t p = 0; p < nnz; ++p) {
        if (csr.col_idx[(size_t) p] < 0 || csr.col_idx[(size_t) p] >= csr.d_in) {
            throw std::invalid_argument("llama_csr_validate: col_idx out of range");
        }
    }
}

inline std::vector<float> llama_csr_to_dense(const llama_csr_matrix & csr) {
    llama_csr_validate(csr);
    std::vector<float> out((size_t) (csr.d_out * csr.d_in), 0.0f);
    for (int64_t r = 0; r < csr.d_out; ++r) {
        const int32_t p0 = csr.row_ptr[(size_t) r];
        const int32_t p1 = csr.row_ptr[(size_t) (r + 1)];
        for (int32_t p = p0; p < p1; ++p) {
            out[(size_t) (r * csr.d_in + csr.col_idx[(size_t) p])] = csr.values[(size_t) p];
        }
    }
    return out;
}
