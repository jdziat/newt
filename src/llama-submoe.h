#pragma once

// Sub-MoE Clustered Shared Bases (K functional expert groups):
//   1. Spherical k-means++ partitions E experts into K functional clusters using
//      weight (or router/activation) subspace similarity.
//   2. Each cluster c in [0, K) owns a shared LittleBit 1-bit basis B_c; each expert
//      e in cluster c stores a scalar projection alpha[e] plus a compact per-expert
//      1-bit residual R_e ~= W_e - alpha[e] * B_hat_c.
//   3. At inference, `build_littlebit_mm_id` maps routed expert ids through
//      `shared_group_ids[ids]` to dispatch each token to its cluster's shared basis.

#include "llama-lbqat-init.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

// Deterministic spherical k-means++ on `n_expert` feature vectors of length `dim`.
// Returns cluster assignments `group_ids[n_expert]` in [0, K - 1].
inline std::vector<int32_t> llama_submoe_cluster_experts(
        const float * features,
        int64_t n_expert,
        int64_t dim,
        int64_t n_groups,
        int iters = 20,
        uint64_t seed = 1337) {
    if (!features || n_expert <= 0 || dim <= 0 || n_groups <= 0) {
        throw std::invalid_argument("llama_submoe_cluster_experts: invalid arguments");
    }
    const int64_t K = std::min<int64_t>(n_groups, n_expert);
    std::vector<int32_t> group_ids((size_t) n_expert, 0);
    if (K == 1) return group_ids;
    if (K == n_expert) {
        for (int64_t e = 0; e < n_expert; ++e) group_ids[(size_t) e] = (int32_t) e;
        return group_ids;
    }

    // L2-normalize each expert vector onto the unit sphere
    std::vector<double> unit((size_t) (n_expert * dim), 0.0);
    for (int64_t e = 0; e < n_expert; ++e) {
        const float * src = features + (size_t) (e * dim);
        double n2 = 0.0;
        for (int64_t j = 0; j < dim; ++j) n2 += (double) src[j] * (double) src[j];
        const double inv = n2 > 1e-24 ? (1.0 / std::sqrt(n2)) : 0.0;
        double * dst = unit.data() + (size_t) (e * dim);
        for (int64_t j = 0; j < dim; ++j) dst[j] = (double) src[j] * inv;
    }

    auto dot_u = [&](const double * a, const double * b) {
        double s = 0.0;
        for (int64_t j = 0; j < dim; ++j) s += a[j] * b[j];
        return s;
    };

    // Farthest-point / k-means++ deterministic seeding using cosine distance (1 - |cos|)
    std::vector<double> centroids((size_t) (K * dim), 0.0);
    std::vector<double> min_dist((size_t) n_expert, 2.0);
    const int64_t first = (int64_t) (seed % (uint64_t) n_expert);
    std::copy(unit.data() + (size_t) (first * dim), unit.data() + (size_t) ((first + 1) * dim), centroids.data());
    for (int64_t c = 1; c < K; ++c) {
        const double * prev_c = centroids.data() + (size_t) ((c - 1) * dim);
        int64_t best_e = 0;
        double best_d = -1.0;
        for (int64_t e = 0; e < n_expert; ++e) {
            const double cos_sim = std::fabs(dot_u(unit.data() + (size_t) (e * dim), prev_c));
            const double d = std::max(0.0, 1.0 - cos_sim);
            min_dist[(size_t) e] = std::min(min_dist[(size_t) e], d);
            if (min_dist[(size_t) e] > best_d) {
                best_d = min_dist[(size_t) e];
                best_e = e;
            }
        }
        std::copy(unit.data() + (size_t) (best_e * dim), unit.data() + (size_t) ((best_e + 1) * dim),
                  centroids.data() + (size_t) (c * dim));
    }

    // Lloyd iterations on the projective sphere (sign-invariant subspace clustering)
    for (int it = 0; it < std::max(1, iters); ++it) {
        bool changed = false;
        std::vector<int64_t> counts((size_t) K, 0);
        std::vector<double> best_sim((size_t) n_expert, -1.0);
        for (int64_t e = 0; e < n_expert; ++e) {
            const double * ue = unit.data() + (size_t) (e * dim);
            int32_t best_c = 0;
            double bs = -1.0;
            for (int64_t c = 0; c < K; ++c) {
                const double sim = std::fabs(dot_u(ue, centroids.data() + (size_t) (c * dim)));
                if (sim > bs) { bs = sim; best_c = (int32_t) c; }
            }
            if (group_ids[(size_t) e] != best_c) { group_ids[(size_t) e] = best_c; changed = true; }
            best_sim[(size_t) e] = bs;
            counts[(size_t) best_c]++;
        }

        // Re-seed any empty cluster with the worst-fit expert
        for (int64_t c = 0; c < K; ++c) {
            if (counts[(size_t) c] > 0) continue;
            int64_t worst_e = 0;
            double worst_s = 2.0;
            for (int64_t e = 0; e < n_expert; ++e) {
                if (counts[(size_t) group_ids[(size_t) e]] > 1 && best_sim[(size_t) e] < worst_s) {
                    worst_s = best_sim[(size_t) e];
                    worst_e = e;
                }
            }
            counts[(size_t) group_ids[(size_t) worst_e]]--;
            group_ids[(size_t) worst_e] = (int32_t) c;
            counts[(size_t) c] = 1;
            changed = true;
        }

        // Recompute sign-aligned centroids
        std::vector<double> next_c((size_t) (K * dim), 0.0);
        for (int64_t e = 0; e < n_expert; ++e) {
            const int32_t c = group_ids[(size_t) e];
            const double * ue = unit.data() + (size_t) (e * dim);
            const double sgn = dot_u(ue, centroids.data() + (size_t) (c * dim)) >= 0.0 ? 1.0 : -1.0;
            double * dst = next_c.data() + (size_t) (c * dim);
            for (int64_t j = 0; j < dim; ++j) dst[j] += sgn * ue[j];
        }
        for (int64_t c = 0; c < K; ++c) {
            double * dst = next_c.data() + (size_t) (c * dim);
            double n2 = 0.0;
            for (int64_t j = 0; j < dim; ++j) n2 += dst[j] * dst[j];
            if (n2 > 1e-24) {
                const double inv = 1.0 / std::sqrt(n2);
                for (int64_t j = 0; j < dim; ++j) centroids[(size_t) (c * dim + j)] = dst[j] * inv;
            }
        }
        if (!changed) break;
    }
    return group_ids;
}

struct llama_submoe_result {
    int64_t n_expert = 0;
    int64_t n_groups = 0;
    int64_t d_out = 0;
    int64_t d_in = 0;
    std::vector<int32_t> group_ids;                         // [n_expert] in [0, n_groups)
    std::vector<llama_lb_path_host> shared_paths;      // [n_groups] 1-bit shared basis per cluster
    std::vector<float> shared_alpha;                        // [n_expert] per-expert scalar gate
    std::vector<std::vector<llama_lb_path_host>> expert_paths; // [n_expert] per-expert residual paths

    std::vector<float> reconstruct_expert(int64_t e) const {
        const int32_t c = group_ids[(size_t) e];
        std::vector<float> sh = shared_paths[(size_t) c].reconstruct();
        const float a = shared_alpha[(size_t) e];
        std::vector<float> out(sh.size());
        for (size_t i = 0; i < out.size(); ++i) out[i] = a * sh[i];
        for (const auto & p : expert_paths[(size_t) e]) {
            const auto wp = p.reconstruct();
            for (size_t i = 0; i < out.size(); ++i) out[i] += wp[i];
        }
        return out;
    }
};

// Decompose an MoE expert stack `experts` [n_expert, d_out, d_in] into `n_groups` clustered
// shared LittleBit bases + per-expert scalar projection `alpha[e]` + per-expert 1-bit residuals.
inline llama_submoe_result llama_submoe_decompose(
        const float * experts,
        int64_t n_expert,
        int64_t d_out,
        int64_t d_in,
        int64_t n_groups,
        int64_t rank_shared,
        int64_t rank_expert,
        bool expert_residual = false,
        uint64_t seed = 1337) {
    if (!experts || n_expert <= 0 || d_out <= 0 || d_in <= 0 || n_groups <= 0 || rank_shared <= 0 || rank_expert <= 0) {
        throw std::invalid_argument("llama_submoe_decompose: invalid arguments");
    }
    const int64_t mat_sz = d_out * d_in;
    const int64_t K = std::min<int64_t>(n_groups, n_expert);

    llama_submoe_result res;
    res.n_expert = n_expert;
    res.n_groups = K;
    res.d_out = d_out;
    res.d_in = d_in;
    res.group_ids = llama_submoe_cluster_experts(experts, n_expert, mat_sz, K, 20, seed);
    res.shared_paths.resize((size_t) K);
    res.shared_alpha.assign((size_t) n_expert, 1.0f);
    res.expert_paths.resize((size_t) n_expert);

    // Per-cluster shared basis estimation with sign-aligned consensus + optimal alpha refit
    for (int64_t c = 0; c < K; ++c) {
        std::vector<int64_t> members;
        for (int64_t e = 0; e < n_expert; ++e) {
            if (res.group_ids[(size_t) e] == c) members.push_back(e);
        }
        if (members.empty()) {
            std::vector<float> zero((size_t) mat_sz, 0.0f);
            res.shared_paths[(size_t) c] = llama_whitened_dual_svid(
                zero.data(), d_out, d_in, rank_shared, false, LB_WHITEN_NONE, nullptr, nullptr, 0.5, 0, seed + (uint64_t) c * 17u)[0];
            continue;
        }
        // Initialize consensus basis B_c from sign-aligned mean of cluster members
        std::vector<float> B((size_t) mat_sz, 0.0f);
        const float * ref = experts + (size_t) (members[0] * mat_sz);
        for (int64_t e : members) {
            const float * we = experts + (size_t) (e * mat_sz);
            double dot = 0.0;
            for (int64_t i = 0; i < mat_sz; ++i) dot += (double) we[i] * (double) ref[i];
            const float sgn = dot >= 0.0 ? 1.0f : -1.0f;
            for (int64_t i = 0; i < mat_sz; ++i) B[(size_t) i] += sgn * we[i];
        }
        const float inv_m = 1.0f / (float) members.size();
        for (float & v : B) v *= inv_m;

        // 2 alternating updates of (alpha, B) to align with dominant rank-1 cluster subspace
        for (int alt = 0; alt < 2; ++alt) {
            double b2 = 0.0;
            for (int64_t i = 0; i < mat_sz; ++i) b2 += (double) B[(size_t) i] * (double) B[(size_t) i];
            const double inv_b2 = b2 > 1e-24 ? (1.0 / b2) : 0.0;
            std::vector<float> B_next((size_t) mat_sz, 0.0f);
            double a2_sum = 0.0;
            for (int64_t e : members) {
                const float * we = experts + (size_t) (e * mat_sz);
                double dot = 0.0;
                for (int64_t i = 0; i < mat_sz; ++i) dot += (double) we[i] * (double) B[(size_t) i];
                const double a = dot * inv_b2;
                res.shared_alpha[(size_t) e] = (float) a;
                a2_sum += a * a;
                for (int64_t i = 0; i < mat_sz; ++i) B_next[(size_t) i] += (float) (a * (double) we[i]);
            }
            if (a2_sum > 1e-24) {
                const float inv_a2 = (float) (1.0 / a2_sum);
                for (int64_t i = 0; i < mat_sz; ++i) B[(size_t) i] = B_next[(size_t) i] * inv_a2;
            }
        }

        // Factorize cluster basis B_c into a 1-bit LittleBit path and refit alpha[e] against quantized B_hat_c
        res.shared_paths[(size_t) c] = llama_whitened_dual_svid(
            B.data(), d_out, d_in, rank_shared, false, LB_WHITEN_NONE, nullptr, nullptr, 0.5, 0, seed + (uint64_t) c * 79u)[0];
        const std::vector<float> B_hat = res.shared_paths[(size_t) c].reconstruct();
        double bh2 = 0.0;
        for (int64_t i = 0; i < mat_sz; ++i) bh2 += (double) B_hat[(size_t) i] * (double) B_hat[(size_t) i];
        const double inv_bh2 = bh2 > 1e-24 ? (1.0 / bh2) : 0.0;

        std::vector<float> R((size_t) mat_sz);
        for (int64_t e : members) {
            const float * we = experts + (size_t) (e * mat_sz);
            double dot = 0.0;
            for (int64_t i = 0; i < mat_sz; ++i) dot += (double) we[i] * (double) B_hat[(size_t) i];
            const float a = (float) (dot * inv_bh2);
            res.shared_alpha[(size_t) e] = a;
            for (int64_t i = 0; i < mat_sz; ++i) R[(size_t) i] = we[i] - a * B_hat[(size_t) i];
            res.expert_paths[(size_t) e] = llama_whitened_dual_svid(
                R.data(), d_out, d_in, rank_expert, expert_residual, LB_WHITEN_NONE, nullptr, nullptr, 0.5, 0,
                seed + (uint64_t) (e + 1) * 197u);
        }
    }
    return res;
}
