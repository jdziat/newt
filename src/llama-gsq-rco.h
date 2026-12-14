// Native C++ RCO (Riemannian Constrained Optimization) exact-budget manifold allocator
// and GSQ (Gumbel-Softmax Quantization, arXiv:2604.18556) scalar group quantizer.
//
// Features:
//   - Exact Euclidean projection / retraction onto { x : c^T x = B, lo <= x <= hi } via bisection
//   - Riemannian tangent-space gradient projection d = g - ((g^T c) / ||c||^2) c
//   - Layer-wise BPW schedule solver (llama_rco_solve_bpw_schedule)
//   - Per-layer MoE expert pruning mask solver (llama_rco_solve_expert_mask)
//   - Item 7: Frequency-weighted per-expert RCO allocator (global & block-separable per-layer)
//   - Minimal zero-dependency JSON read/write for BPW schedules
//   - GSQ scalar group quantizer with annealed Gumbel-Softmax & optional Hessian X^T X objective

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// =================================================================================================
// 1. RCO Exact-Budget Riemannian Manifold Operations
// =================================================================================================

// Exact Euclidean projection onto { x : sum_i costs[i] * x[i] = budget, lo[i] <= x[i] <= hi[i] }.
// Solves sum_i costs[i] * clip(x[i] + lambda * costs[i], lo[i], hi[i]) = budget by bisection.
inline std::vector<double> llama_rco_retract_exact_budget(
        const std::vector<double> & x,
        const std::vector<double> & costs,
        double budget,
        const std::vector<double> & lo,
        const std::vector<double> & hi,
        int max_iter = 80) {
    const size_t n = x.size();
    if (costs.size() != n || lo.size() != n || hi.size() != n || n == 0) {
        throw std::invalid_argument("llama_rco_retract_exact_budget: size mismatch or empty");
    }
    double min_b = 0.0, max_b = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (costs[i] < 0.0) throw std::invalid_argument("llama_rco_retract_exact_budget: costs must be >= 0");
        min_b += costs[i] * lo[i];
        max_b += costs[i] * hi[i];
    }
    const double target = std::max(min_b, std::min(max_b, budget));
    auto eval = [&](double lam, std::vector<double> * out = nullptr) {
        double s = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double v = std::max(lo[i], std::min(hi[i], x[i] + lam * costs[i]));
            if (out) (*out)[i] = v;
            s += costs[i] * v;
        }
        return s;
    };
    double l_lo = -1.0, l_hi = 1.0;
    for (int k = 0; k < 60 && eval(l_lo) > target; ++k) l_lo *= 2.0;
    for (int k = 0; k < 60 && eval(l_hi) < target; ++k) l_hi *= 2.0;
    for (int it = 0; it < max_iter; ++it) {
        const double mid = 0.5 * (l_lo + l_hi);
        if (eval(mid) < target) l_lo = mid; else l_hi = mid;
    }
    std::vector<double> out(n);
    eval(0.5 * (l_lo + l_hi), &out);
    return out;
}

// Project Euclidean gradient `grad` onto the budget hyperplane tangent space { d : costs^T d = 0 }.
inline std::vector<double> llama_rco_project_grad(
        const std::vector<double> & grad,
        const std::vector<double> & costs) {
    const size_t n = grad.size();
    double dot = 0.0, norm2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot   += grad[i] * costs[i];
        norm2 += costs[i] * costs[i];
    }
    std::vector<double> out(n);
    const double alpha = (norm2 > 1e-30) ? (dot / norm2) : 0.0;
    for (size_t i = 0; i < n; ++i) out[i] = grad[i] - alpha * costs[i];
    return out;
}

// Generic Riemannian Adam solver on the exact-budget manifold minimizing a user objective f(x).
struct llama_rco_opts {
    int    steps = 300;
    double lr    = 0.05;
    double beta1 = 0.9;
    double beta2 = 0.999;
    double eps   = 1e-8;
};

inline std::vector<double> llama_rco_solve_allocation(
        const std::vector<double> & init_x,
        const std::vector<double> & costs,
        double budget,
        const std::vector<double> & lo,
        const std::vector<double> & hi,
        const std::function<void(const std::vector<double> &, std::vector<double> &)> & grad_fn,
        const llama_rco_opts & opt = {}) {
    const size_t n = init_x.size();
    std::vector<double> x = llama_rco_retract_exact_budget(init_x, costs, budget, lo, hi);
    std::vector<double> m(n, 0.0), v(n, 0.0), g(n, 0.0);
    for (int t = 1; t <= opt.steps; ++t) {
        grad_fn(x, g);
        std::vector<double> rg = llama_rco_project_grad(g, costs);
        const double bc1 = 1.0 - std::pow(opt.beta1, (double) t);
        const double bc2 = 1.0 - std::pow(opt.beta2, (double) t);
        const double lr_t = opt.lr * (0.5 * (1.0 + std::cos(3.14159265358979323846 * (double) (t - 1) / std::max(1, opt.steps))));
        for (size_t i = 0; i < n; ++i) {
            m[i] = opt.beta1 * m[i] + (1.0 - opt.beta1) * rg[i];
            v[i] = opt.beta2 * v[i] + (1.0 - opt.beta2) * rg[i] * rg[i];
            const double mh = m[i] / bc1;
            const double vh = std::sqrt(v[i] / bc2) + opt.eps;
            x[i] -= lr_t * (mh / vh);
        }
        x = llama_rco_retract_exact_budget(x, costs, budget, lo, hi);
    }
    return x;
}

// =================================================================================================
// 2. Layer-Wise BPW Allocation, Expert Pruning Mask, & Frequency-Weighted Per-Expert RCO (Item 7)
// =================================================================================================

// Rate-distortion model: err_i(b_i) = weight_i * 2^(-2 * gamma * b_i),
// derivative d err_i / d b_i = -2 * gamma * ln(2) * weight_i * 2^(-2 * gamma * b_i).
// Minimizing sum_i weight_i * 2^(-2*gamma*b_i) subject to sum_i c_i * b_i = target_bpw * sum_i c_i
// allocates higher BPW to higher-sensitivity / higher-frequency blocks while matching the exact budget!
inline std::vector<double> llama_rco_solve_bpw_schedule(
        const std::vector<double> & sensitivities,
        const std::vector<double> & param_counts,
        double target_bpw,
        double min_bpw = 0.5,
        double max_bpw = 2.0,
        double gamma = 0.5,
        const llama_rco_opts & opt = {}) {
    const size_t n = sensitivities.size();
    if (param_counts.size() != n || n == 0) {
        throw std::invalid_argument("llama_rco_solve_bpw_schedule: mismatched or empty inputs");
    }
    double total_p = 0.0, max_s = 1e-12;
    for (size_t i = 0; i < n; ++i) {
        total_p += std::max(0.0, param_counts[i]);
        max_s = std::max(max_s, std::max(0.0, sensitivities[i]));
    }
    std::vector<double> costs(n), weights(n), init_x(n, target_bpw), lo(n, min_bpw), hi(n, max_bpw);
    for (size_t i = 0; i < n; ++i) {
        costs[i]   = param_counts[i] / std::max(total_p, 1e-30);
        weights[i] = std::max(1e-12, sensitivities[i]) / max_s;
    }
    const double decay = 2.0 * gamma * std::log(2.0);
    return llama_rco_solve_allocation(init_x, costs, target_bpw, lo, hi,
        [&](const std::vector<double> & b, std::vector<double> & grad) {
            for (size_t i = 0; i < n; ++i) {
                grad[i] = -decay * weights[i] * std::exp(-decay * b[i]);
            }
        }, opt);
}

// Per-layer MoE expert pruning mask via exact-budget RCO relaxation + exact top-K rounding.
// Returns `mask[l][e] in {0, 1}` with sum_e mask[l][e] == keep_per_layer for every layer l.
inline std::vector<std::vector<int>> llama_rco_solve_expert_mask(
        const std::vector<std::vector<double>> & importance,
        int keep_per_layer,
        const llama_rco_opts & opt = {}) {
    const size_t L = importance.size();
    std::vector<std::vector<int>> masks(L);
    for (size_t l = 0; l < L; ++l) {
        const size_t E = importance[l].size();
        const int K = std::max(0, std::min((int) E, keep_per_layer));
        std::vector<double> costs(E, 1.0), lo(E, 0.0), hi(E, 1.0), init_x(E, (double) K / std::max<size_t>(1, E));
        double max_imp = 1e-12;
        for (double v : importance[l]) max_imp = std::max(max_imp, std::max(0.0, v));
        std::vector<double> w(E);
        for (size_t e = 0; e < E; ++e) w[e] = std::max(0.0, importance[l][e]) / max_imp;
        // Minimize sum_e w_e * (1 - z_e)^2 subject to sum_e z_e = K, z_e in [0, 1]
        std::vector<double> z = llama_rco_solve_allocation(init_x, costs, (double) K, lo, hi,
            [&](const std::vector<double> & x, std::vector<double> & grad) {
                for (size_t e = 0; e < E; ++e) grad[e] = -2.0 * w[e] * (1.0 - x[e]);
            }, opt);
        std::vector<size_t> idx(E);
        std::iota(idx.begin(), idx.end(), 0);
        std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
            if (std::fabs(z[a] - z[b]) > 1e-9) return z[a] > z[b];
            return w[a] > w[b];
        });
        masks[l].assign(E, 0);
        for (int k = 0; k < K; ++k) masks[l][idx[(size_t) k]] = 1;
    }
    return masks;
}

// Item 7: Expert-Frequency-Weighted Per-Expert RCO (global or block-separable per-layer exact budget).
// Takes `sensitivities[l][e]`, `router_freq[l][e]`, and `param_counts[l][e]` and returns `bpw[l][e]`.
// Effective importance is `sensitivities[l][e] * (max(router_freq[l][e], 1e-8) ^ freq_exponent)`.
inline std::vector<std::vector<double>> llama_rco_solve_per_expert_bpw(
        const std::vector<std::vector<double>> & sensitivities,
        const std::vector<std::vector<double>> & router_freq,
        const std::vector<std::vector<double>> & param_counts,
        double target_bpw,
        double min_bpw = 0.3,
        double max_bpw = 2.0,
        double freq_exponent = 1.0,
        bool per_layer = true,
        double gamma = 0.5,
        const llama_rco_opts & opt = {}) {
    const size_t L = sensitivities.size();
    if (router_freq.size() != L || param_counts.size() != L || L == 0) {
        throw std::invalid_argument("llama_rco_solve_per_expert_bpw: mismatched layer counts");
    }
    std::vector<std::vector<double>> out(L);
    if (per_layer) {
        for (size_t l = 0; l < L; ++l) {
            const size_t E = sensitivities[l].size();
            if (router_freq[l].size() != E || param_counts[l].size() != E) {
                throw std::invalid_argument("llama_rco_solve_per_expert_bpw: mismatched expert counts");
            }
            std::vector<double> eff(E);
            for (size_t e = 0; e < E; ++e) {
                const double f = std::max(1e-8, router_freq[l][e]);
                eff[e] = std::max(1e-12, sensitivities[l][e]) * std::pow(f, freq_exponent);
            }
            out[l] = llama_rco_solve_bpw_schedule(eff, param_counts[l], target_bpw, min_bpw, max_bpw, gamma, opt);
        }
        return out;
    }
    // Global across all (l, e)
    std::vector<double> flat_eff, flat_p;
    for (size_t l = 0; l < L; ++l) {
        const size_t E = sensitivities[l].size();
        for (size_t e = 0; e < E; ++e) {
            const double f = std::max(1e-8, router_freq[l][e]);
            flat_eff.push_back(std::max(1e-12, sensitivities[l][e]) * std::pow(f, freq_exponent));
            flat_p.push_back(param_counts[l][e]);
        }
    }
    std::vector<double> flat_bpw = llama_rco_solve_bpw_schedule(flat_eff, flat_p, target_bpw, min_bpw, max_bpw, gamma, opt);
    size_t pos = 0;
    for (size_t l = 0; l < L; ++l) {
        const size_t E = sensitivities[l].size();
        out[l].assign(flat_bpw.begin() + (ptrdiff_t) pos, flat_bpw.begin() + (ptrdiff_t) (pos + E));
        pos += E;
    }
    return out;
}

// Hybrid Per-Expert RCO combining empirical router frequency and router-gate L2 norm
// (protects rare domain-specialist experts that have low calibration frequency but high router L2 norm).
inline std::vector<std::vector<double>> llama_rco_solve_hybrid_expert_bpw(
        const std::vector<std::vector<double>> & sensitivities,
        const std::vector<std::vector<double>> & router_freq,
        const std::vector<std::vector<double>> & router_l2,
        const std::vector<std::vector<double>> & param_counts,
        double target_bpw,
        double min_bpw = 0.3,
        double max_bpw = 2.0,
        double w_freq = 0.5,
        double w_router = 0.5,
        double freq_exponent = 0.5,
        double router_exponent = 1.0,
        bool per_layer = true,
        double gamma = 0.5,
        const llama_rco_opts & opt = {}) {
    const size_t L = sensitivities.size();
    if (router_freq.size() != L || router_l2.size() != L || param_counts.size() != L || L == 0) {
        throw std::invalid_argument("llama_rco_solve_hybrid_expert_bpw: mismatched layer counts");
    }
    double wf = std::max(0.0, w_freq);
    double wr = std::max(0.0, w_router);
    if (wf + wr <= 0.0) wf = 1.0;

    auto compute_layer_eff = [&](size_t l) -> std::vector<double> {
        const size_t E = sensitivities[l].size();
        if (router_freq[l].size() != E || router_l2[l].size() != E || param_counts[l].size() != E) {
            throw std::invalid_argument("llama_rco_solve_hybrid_expert_bpw: mismatched expert counts");
        }
        std::vector<double> f_raw(E), r_raw(E);
        double f_sum = 0.0, r_sum = 0.0;
        for (size_t e = 0; e < E; ++e) {
            f_raw[e] = std::pow(std::max(1e-8, router_freq[l][e]), freq_exponent);
            r_raw[e] = std::pow(std::max(1e-8, router_l2[l][e]), router_exponent);
            f_sum += f_raw[e];
            r_sum += r_raw[e];
        }
        const double f_mean = std::max(1e-12, f_sum / (double) std::max<size_t>(1, E));
        const double r_mean = std::max(1e-12, r_sum / (double) std::max<size_t>(1, E));
        std::vector<double> eff(E);
        for (size_t e = 0; e < E; ++e) {
            const double blend = wf * (f_raw[e] / f_mean) + wr * (r_raw[e] / r_mean);
            eff[e] = std::max(1e-12, sensitivities[l][e]) * std::max(1e-12, blend);
        }
        return eff;
    };

    std::vector<std::vector<double>> out(L);
    if (per_layer) {
        for (size_t l = 0; l < L; ++l) {
            const std::vector<double> eff = compute_layer_eff(l);
            out[l] = llama_rco_solve_bpw_schedule(eff, param_counts[l], target_bpw, min_bpw, max_bpw, gamma, opt);
        }
        return out;
    }
    std::vector<double> flat_eff, flat_p;
    for (size_t l = 0; l < L; ++l) {
        const std::vector<double> eff = compute_layer_eff(l);
        flat_eff.insert(flat_eff.end(), eff.begin(), eff.end());
        flat_p.insert(flat_p.end(), param_counts[l].begin(), param_counts[l].end());
    }
    std::vector<double> flat_bpw = llama_rco_solve_bpw_schedule(flat_eff, flat_p, target_bpw, min_bpw, max_bpw, gamma, opt);
    size_t pos = 0;
    for (size_t l = 0; l < L; ++l) {
        const size_t E = sensitivities[l].size();
        out[l].assign(flat_bpw.begin() + (ptrdiff_t) pos, flat_bpw.begin() + (ptrdiff_t) (pos + E));
        pos += E;
    }
    return out;
}

// Writes `{"target_bpw": ..., "bpw": [b0, b1, ...]}` for `llama-lbqat init --bpw-schedule`.
inline void llama_rco_write_bpw_json(const std::string & path, const std::vector<double> & bpw, double target_bpw) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("rco: cannot open " + path + " for writing");
    fprintf(f, "{\n  \"target_bpw\": %.6f,\n  \"bpw\": [", target_bpw);
    for (size_t i = 0; i < bpw.size(); ++i) {
        fprintf(f, "%s%.6f", i ? ", " : "", bpw[i]);
    }
    fprintf(f, "]\n}\n");
    fclose(f);
}

inline std::vector<double> llama_rco_read_bpw_json(const std::string & path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("rco: cannot open " + path);
    std::stringstream ss;
    ss << ifs.rdbuf();
    const std::string s = ss.str();
    const size_t lb = s.find('[');
    const size_t rb = (lb == std::string::npos) ? std::string::npos : s.find(']', lb);
    if (lb == std::string::npos || rb == std::string::npos) {
        throw std::runtime_error("rco: cannot find JSON array in " + path);
    }
    std::vector<double> out;
    std::string inner = s.substr(lb + 1, rb - lb - 1);
    std::stringstream is(inner);
    std::string tok;
    while (std::getline(is, tok, ',')) {
        char * end = nullptr;
        const double v = std::strtod(tok.c_str(), &end);
        if (end && end != tok.c_str()) out.push_back(v);
    }
    if (out.empty()) throw std::runtime_error("rco: empty BPW schedule in " + path);
    return out;
}

// =================================================================================================
// 3. GSQ Scalar Group Quantizer (arXiv:2604.18556)
// =================================================================================================

struct llama_gsq_scalar_result {
    std::vector<float>  w_hat;   // dequantized weights [rows, cols]
    std::vector<int8_t> codes;   // integer grid indices in [0, 2^bits - 1], [rows, cols]
    std::vector<float>  scales;  // per-group scale [rows * n_groups]
    double              mse = 0.0;
};

// Optimize symmetric `bits`-bit scalar quantization codes & group scales using Gumbel-Softmax
// relaxation (GSQ, arXiv:2604.18556). If `hessian` [cols, cols] is provided (non-null), minimizes
// output-error tr((W - W_hat) H (W - W_hat)^T); otherwise minimizes Frobenius ||W - W_hat||_F^2.
inline llama_gsq_scalar_result llama_gsq_scalar_quantize(
        const float * W, int64_t rows, int64_t cols,
        int bits = 2, int group_size = 32,
        int steps = 200, float lr = 0.1f,
        float tau_start = 1.0f, float tau_end = 0.05f,
        const float * hessian = nullptr,
        uint64_t seed = 42) {
    if (bits < 1 || bits > 4) throw std::invalid_argument("llama_gsq_scalar_quantize: bits must be in [1, 4]");
    const int n_levels = 1 << bits;
    std::vector<float> grid((size_t) n_levels);
    // Symmetric centered grid normalized to [-1, 1]: 2-bit gives {-1, -1/3, +1/3, +1}, 1-bit gives {-1, +1}.
    const float half = 0.5f * (float) (n_levels - 1);
    for (int k = 0; k < n_levels; ++k) grid[(size_t) k] = ((float) k - half) / std::max(half, 1.0f);

    const int64_t gsz = std::max<int64_t>(1, std::min<int64_t>(group_size, cols));
    const int64_t n_groups = (cols + gsz - 1) / gsz;
    const size_t N = (size_t) rows * (size_t) cols;
    const size_t G = (size_t) rows * (size_t) n_groups;

    // Initialize scales to group absmax (with mild shrinkage 0.9 for better dynamic range) and logits from RTN
    std::vector<float> scales(G, 1e-6f);
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t g = 0; g < n_groups; ++g) {
            const int64_t c0 = g * gsz, c1 = std::min(cols, c0 + gsz);
            float am = 1e-6f;
            for (int64_t c = c0; c < c1; ++c) am = std::max(am, std::fabs(W[r * cols + c]));
            scales[(size_t) (r * n_groups + g)] = am;
        }
    }

    std::vector<float> logits(N * (size_t) n_levels, 0.0f);
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            const float sc = scales[(size_t) (r * n_groups + c / gsz)];
            const float wn = W[r * cols + c] / sc;
            for (int k = 0; k < n_levels; ++k) {
                const float d = wn - grid[(size_t) k];
                logits[((size_t) (r * cols + c)) * (size_t) n_levels + (size_t) k] = -4.0f * d * d;
            }
        }
    }

    std::vector<float> m_l(logits.size(), 0.0f), v_l(logits.size(), 0.0f);
    std::vector<float> m_s(scales.size(), 0.0f), v_s(scales.size(), 0.0f);
    std::vector<float> probs(logits.size()), w_soft(N), grad_w(N), grad_s(scales.size());
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> ud(1e-6f, 1.0f - 1e-6f);

    for (int st = 0; st < steps; ++st) {
        const double prog = (double) st / (double) std::max(1, steps - 1);
        const float tau = tau_start * (float) std::pow((double) tau_end / (double) tau_start, prog);
        const float noise_w = (prog < 0.75) ? (float) (0.25 * (1.0 - prog / 0.75)) : 0.0f;

        // Forward: soft expectation over Gumbel-Softmax probabilities
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < cols; ++c) {
                const size_t idx = (size_t) (r * cols + c);
                const float sc = scales[(size_t) (r * n_groups + c / gsz)];
                float max_z = -1e30f;
                float z_buf[16];
                for (int k = 0; k < n_levels; ++k) {
                    const float gumb = noise_w > 0.0f ? (-std::log(-std::log(ud(rng))) * noise_w) : 0.0f;
                    z_buf[k] = (logits[idx * (size_t) n_levels + (size_t) k] + gumb) / tau;
                    max_z = std::max(max_z, z_buf[k]);
                }
                float sum_e = 0.0f;
                for (int k = 0; k < n_levels; ++k) { z_buf[k] = std::exp(z_buf[k] - max_z); sum_e += z_buf[k]; }
                float q_val = 0.0f;
                for (int k = 0; k < n_levels; ++k) {
                    const float p = z_buf[k] / sum_e;
                    probs[idx * (size_t) n_levels + (size_t) k] = p;
                    q_val += p * grid[(size_t) k];
                }
                w_soft[idx] = sc * q_val;
            }
        }

        // Loss gradient dL / dw_soft: either 2 * (w_soft - W) * H or 2 * (w_soft - W)
        const float inv_n = 2.0f / (float) N;
        if (hessian) {
            for (int64_t r = 0; r < rows; ++r) {
                for (int64_t c = 0; c < cols; ++c) {
                    double s = 0.0;
                    for (int64_t j = 0; j < cols; ++j) {
                        s += (double) (w_soft[(size_t) (r * cols + j)] - W[r * cols + j]) * (double) hessian[j * cols + c];
                    }
                    grad_w[(size_t) (r * cols + c)] = (float) (s * (double) inv_n);
                }
            }
        } else {
            for (size_t i = 0; i < N; ++i) grad_w[i] = (w_soft[i] - W[i]) * inv_n;
        }

        // Backprop to logits & scales + Adam update
        std::fill(grad_s.begin(), grad_s.end(), 0.0f);
        const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
        const float bc1 = 1.0f - std::pow(b1, (float) (st + 1));
        const float bc2 = 1.0f - std::pow(b2, (float) (st + 1));
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < cols; ++c) {
                const size_t idx = (size_t) (r * cols + c);
                const size_t gi  = (size_t) (r * n_groups + c / gsz);
                const float sc   = scales[gi];
                const float gw   = grad_w[idx];
                float q_val = 0.0f;
                for (int k = 0; k < n_levels; ++k) q_val += probs[idx * (size_t) n_levels + (size_t) k] * grid[(size_t) k];
                grad_s[gi] += gw * q_val;
                for (int k = 0; k < n_levels; ++k) {
                    const size_t li = idx * (size_t) n_levels + (size_t) k;
                    const float p   = probs[li];
                    const float gl  = gw * sc * p * (grid[(size_t) k] - q_val) / tau;
                    m_l[li] = b1 * m_l[li] + (1.0f - b1) * gl;
                    v_l[li] = b2 * v_l[li] + (1.0f - b2) * gl * gl;
                    logits[li] -= lr * (m_l[li] / bc1) / (std::sqrt(v_l[li] / bc2) + eps);
                }
            }
        }
        for (size_t gi = 0; gi < G; ++gi) {
            m_s[gi] = b1 * m_s[gi] + (1.0f - b1) * grad_s[gi];
            v_s[gi] = b2 * v_s[gi] + (1.0f - b2) * grad_s[gi] * grad_s[gi];
            scales[gi] = std::max(1e-6f, scales[gi] - (lr * 0.1f) * (m_s[gi] / bc1) / (std::sqrt(v_s[gi] / bc2) + eps));
        }
    }

    // Hard argmax assignment + exact least-squares scale polish per group
    llama_gsq_scalar_result res;
    res.codes.resize(N);
    res.w_hat.resize(N);
    res.scales = scales;
    double err2 = 0.0;
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t g = 0; g < n_groups; ++g) {
            const int64_t c0 = g * gsz, c1 = std::min(cols, c0 + gsz);
            const size_t gi = (size_t) (r * n_groups + g);
            double num = 0.0, den = 0.0;
            for (int64_t c = c0; c < c1; ++c) {
                const size_t idx = (size_t) (r * cols + c);
                int best = 0;
                float best_l = logits[idx * (size_t) n_levels];
                for (int k = 1; k < n_levels; ++k) {
                    const float lv = logits[idx * (size_t) n_levels + (size_t) k];
                    if (lv > best_l) { best_l = lv; best = k; }
                }
                res.codes[idx] = (int8_t) best;
                const float q = grid[(size_t) best];
                num += (double) W[idx] * (double) q;
                den += (double) q * (double) q;
            }
            const float sc_opt = (den > 1e-12 && num > 0.0) ? (float) (num / den) : res.scales[gi];
            res.scales[gi] = std::max(1e-6f, sc_opt);
            for (int64_t c = c0; c < c1; ++c) {
                const size_t idx = (size_t) (r * cols + c);
                const float wh = res.scales[gi] * grid[(size_t) res.codes[idx]];
                res.w_hat[idx] = wh;
                const double d = (double) (wh - W[idx]);
                err2 += d * d;
            }
        }
    }
    res.mse = err2 / (double) N;
    return res;
}
