#pragma once

// MoE calibration data curation and affinity-guided Hessian weighting:
//   - EBSS (Expert-Balanced Self-Sampling): greedy sequence selection maximizing
//     minimum per-expert token coverage so rare specialist experts get full calibration data.
//   - AGQ (Affinity-Guided Quantization): router-affinity-squared Hessian
//     H_agq = (1 / sum_t p_e(x_t)^2) * sum_t p_e(x_t)^2 * x_t * x_t^T.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

struct llama_ebss_result {
    std::vector<int64_t> selected_indices; // length n_select, distinct indices in [0, n_seq)
    std::vector<double>  expert_coverage;  // total routed hits per expert [n_expert]
    double               min_coverage = 0.0;
    double               entropy = 0.0;    // normalized Shannon entropy in [0, 1]
};

// Select `n_select` sequences from `n_seq` candidates with routing hit matrix
// `seq_expert_hits` [n_seq, n_expert] (row-major, non-negative).
// At each step, picks the unselected sequence maximizing concave rarity-weighted gain:
//   score(s) = sum_e (log(1 + cov[e] + h[s, e]) - log(1 + cov[e])) / (1 + cov[e])
// with an explicit priority bonus for raising the global minimum expert count.
inline llama_ebss_result llama_ebss_select_sequences(
        const double * seq_expert_hits,
        int64_t n_seq,
        int64_t n_expert,
        int64_t n_select) {
    if (!seq_expert_hits || n_seq <= 0 || n_expert <= 0) {
        throw std::invalid_argument("llama_ebss_select_sequences: invalid shape or null input");
    }
    const int64_t k = std::max<int64_t>(0, std::min<int64_t>(n_seq, n_select));
    llama_ebss_result res;
    res.expert_coverage.assign((size_t) n_expert, 0.0);
    if (k == 0) return res;

    std::vector<uint8_t> used((size_t) n_seq, 0);
    res.selected_indices.reserve((size_t) k);

    for (int64_t step = 0; step < k; ++step) {
        double cur_min = std::numeric_limits<double>::infinity();
        for (int64_t e = 0; e < n_expert; ++e) {
            cur_min = std::min(cur_min, res.expert_coverage[(size_t) e]);
        }

        int64_t best_s = -1;
        double best_score = -std::numeric_limits<double>::infinity();
        for (int64_t s = 0; s < n_seq; ++s) {
            if (used[(size_t) s]) continue;
            const double * h = seq_expert_hits + (size_t) (s * n_expert);
            double score = 0.0;
            for (int64_t e = 0; e < n_expert; ++e) {
                const double he = std::max(0.0, h[e]);
                if (he <= 0.0) continue;
                const double ce = res.expert_coverage[(size_t) e];
                const double delta = std::log(1.0 + ce + he) - std::log(1.0 + ce);
                const double rarity_w = 1.0 / (1.0 + ce);
                const double min_boost = (ce <= cur_min + 1e-9) ? 4.0 : 1.0;
                score += min_boost * rarity_w * delta;
            }
            if (score > best_score) {
                best_score = score;
                best_s = s;
            }
        }
        if (best_s < 0) break;
        used[(size_t) best_s] = 1;
        res.selected_indices.push_back(best_s);
        const double * h = seq_expert_hits + (size_t) (best_s * n_expert);
        for (int64_t e = 0; e < n_expert; ++e) {
            res.expert_coverage[(size_t) e] += std::max(0.0, h[e]);
        }
    }

    res.min_coverage = std::numeric_limits<double>::infinity();
    double total = 0.0;
    for (int64_t e = 0; e < n_expert; ++e) {
        res.min_coverage = std::min(res.min_coverage, res.expert_coverage[(size_t) e]);
        total += res.expert_coverage[(size_t) e];
    }
    if (total > 0.0 && n_expert > 1) {
        double ent = 0.0;
        for (int64_t e = 0; e < n_expert; ++e) {
            const double p = res.expert_coverage[(size_t) e] / total;
            if (p > 0.0) ent -= p * std::log(p);
        }
        res.entropy = ent / std::log((double) n_expert);
    } else if (n_expert == 1 && total > 0.0) {
        res.entropy = 1.0;
    }
    return res;
}

struct llama_agq_cov {
    std::vector<double> cov_H;     // [d_in, d_in] symmetric PSD affinity-squared covariance
    std::vector<double> diag_rms;  // [d_in] sqrt(diag(cov_H))
    double              weight_sum = 0.0;
};

// Build Affinity-Guided Quantization (AGQ) covariance for an expert given routed token
// activations `X` [n_tok, d_in] (row-major: token t at X + t * d_in) and router affinities
// `affinities` [n_tok]. Because an MoE layer adds p_e(x_t) * W_e x_t, squared layer error is
// tr((W_e - W_hat_e) H_agq (W_e - W_hat_e)^T) with weight p_e(x_t)^2.
inline llama_agq_cov llama_agq_weighted_covariance(
        const float * X,
        const float * affinities,
        int64_t n_tok,
        int64_t d_in) {
    if (!X || !affinities || n_tok <= 0 || d_in <= 0) {
        throw std::invalid_argument("llama_agq_weighted_covariance: invalid input");
    }
    llama_agq_cov out;
    out.cov_H.assign((size_t) (d_in * d_in), 0.0);
    out.diag_rms.assign((size_t) d_in, 0.0);

    double w_sum = 0.0;
    for (int64_t t = 0; t < n_tok; ++t) {
        const double p = std::max(0.0, (double) affinities[t]);
        const double w = p * p;
        if (w <= 0.0) continue;
        w_sum += w;
        const float * xt = X + (size_t) (t * d_in);
        for (int64_t j = 0; j < d_in; ++j) {
            const double w_xj = w * (double) xt[j];
            for (int64_t k = j; k < d_in; ++k) {
                out.cov_H[(size_t) (j * d_in + k)] += w_xj * (double) xt[k];
            }
        }
    }
    out.weight_sum = w_sum;
    const double inv_w = w_sum > 1e-24 ? (1.0 / w_sum) : 0.0;
    for (int64_t j = 0; j < d_in; ++j) {
        for (int64_t k = j; k < d_in; ++k) {
            const double v = out.cov_H[(size_t) (j * d_in + k)] * inv_w;
            out.cov_H[(size_t) (j * d_in + k)] = out.cov_H[(size_t) (k * d_in + j)] = v;
        }
        out.diag_rms[(size_t) j] = std::sqrt(std::max(0.0, out.cov_H[(size_t) (j * d_in + j)]));
    }
    return out;
}
