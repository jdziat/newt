#include "llama-spec-escalate.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <queue>
#include <utility>

namespace {

static inline int32_t argmax_f32(const float * logits, int32_t n_vocab) {
    if (!logits || n_vocab <= 0) {
        return -1;
    }
    int32_t best_tok = 0;
    float   best_val = logits[0];
    for (int32_t v = 1; v < n_vocab; ++v) {
        if (logits[v] > best_val) {
            best_val = logits[v];
            best_tok = v;
        }
    }
    return best_tok;
}

static inline float compute_kl_f64(
        const std::vector<double> & p_ver,
        const std::vector<double> & p_draft) {
    if (p_ver.size() != p_draft.size()) {
        return 0.0f;
    }
    double kl = 0.0;
    for (size_t v = 0; v < p_ver.size(); ++v) {
        const double pv = p_ver[v];
        if (pv > 1e-30) {
            const double pd = std::max<double>(p_draft[v], 1e-30);
            kl += pv * std::log(pv / pd);
        }
    }
    return (float) std::max<double>(0.0, kl);
}

// Build a SpecInfer / Leviathan i.i.d. stochastic draft tree where every child of an expanded
// node `u` is drawn i.i.d. from `draft_probs_flat[u * n_vocab .. (u + 1) * n_vocab)`.
static bool build_stochastic_iid_tree(
        llama_spec_tree &                tree,
        int32_t                               root_token,
        int32_t                               n_past,
        int32_t                               n_vocab,
        int32_t                               max_depth,
        int32_t                               beam_width,
        int32_t                               max_nodes,
        float                                 draft_temp,
        const llama_spec_draft_step_fn & draft_step_fn,
        std::mt19937_64 &                     rng,
        std::vector<std::vector<float>> &     out_node_logits,
        std::vector<float> &                  out_draft_probs_flat,
        int32_t &                             out_draft_steps) {
    tree.reset(root_token);
    out_node_logits.clear();
    out_draft_probs_flat.clear();
    out_draft_steps = 0;

    if (n_vocab <= 0 || max_depth <= 0 || max_nodes <= 1 || !draft_step_fn) {
        out_node_logits.resize(1);
        return true;
    }

    const int32_t eff_beam = std::max<int32_t>(1, beam_width);
    const float   eff_temp = (draft_temp > 0.0f) ? draft_temp : 1.0f;

    std::queue<int32_t>             bfs;
    std::vector<std::vector<float>> row_probs;
    std::vector<double>             q_f64;
    std::vector<double>             q_exact((size_t) n_vocab, 0.0);

    bfs.push(0);

    while (!bfs.empty() && tree.n_nodes() < max_nodes) {
        const int32_t u = bfs.front();
        bfs.pop();

        if (tree.positions[(size_t) u] >= max_depth) {
            continue;
        }

        std::vector<float> logits;
        out_draft_steps++;
        if (!draft_step_fn(tree, u, n_past, logits) || (int32_t) logits.size() != n_vocab) {
            continue;
        }

        if ((size_t) u >= out_node_logits.size()) {
            out_node_logits.resize((size_t) u + 1);
        }
        out_node_logits[(size_t) u] = logits;

        llama_spec_detail::compute_softmax_f64(logits.data(), n_vocab, eff_temp, q_f64);

        // Quantize q to float and sample from the exact float-represented distribution so
        // `draft_probs` passed to `llama_spec_tree_verify` matches sampling probabilities.
        std::vector<float> q_f32((size_t) n_vocab, 0.0f);
        double             sum_f32 = 0.0;
        for (int32_t v = 0; v < n_vocab; ++v) {
            const float fv = std::max<float>(0.0f, (float) q_f64[(size_t) v]);
            q_f32[(size_t) v] = fv;
            sum_f32 += (double) fv;
        }
        if (sum_f32 > 0.0) {
            const double inv_s = 1.0 / sum_f32;
            for (int32_t v = 0; v < n_vocab; ++v) {
                const float nv = (float) ((double) q_f32[(size_t) v] * inv_s);
                q_f32[(size_t) v]   = nv;
                q_exact[(size_t) v] = (double) nv;
            }
            // Renormalize q_exact strictly to 1.0 in double for exact categorical CDF.
            double exact_sum = 0.0;
            for (int32_t v = 0; v < n_vocab; ++v) {
                exact_sum += q_exact[(size_t) v];
            }
            if (exact_sum > 0.0) {
                const double inv_e = 1.0 / exact_sum;
                for (int32_t v = 0; v < n_vocab; ++v) {
                    q_exact[(size_t) v] *= inv_e;
                }
            }
        } else {
            const double unif = 1.0 / (double) n_vocab;
            for (int32_t v = 0; v < n_vocab; ++v) {
                q_f32[(size_t) v]   = (float) unif;
                q_exact[(size_t) v] = unif;
            }
        }

        if ((size_t) u >= row_probs.size()) {
            row_probs.resize((size_t) u + 1);
        }
        row_probs[(size_t) u] = std::move(q_f32);

        for (int32_t b = 0; b < eff_beam && tree.n_nodes() < max_nodes; ++b) {
            const int32_t tok = llama_spec_detail::sample_categorical(q_exact, rng);
            if (tok < 0 || tok >= n_vocab) {
                continue;
            }
            const float   lp = (float) std::log(std::max<double>(q_exact[(size_t) tok], 1e-30));
            const int32_t c  = tree.add_node(u, tok, lp);
            if (c >= 0 && tree.positions[(size_t) c] < max_depth) {
                bfs.push(c);
            }
        }
    }

    const int32_t N = tree.n_nodes();
    if (out_node_logits.size() < (size_t) N) {
        out_node_logits.resize((size_t) N);
    }

    out_draft_probs_flat.assign((size_t) N * (size_t) n_vocab, 0.0f);
    for (size_t u = 0; u < row_probs.size() && u < (size_t) N; ++u) {
        if ((int32_t) row_probs[u].size() == n_vocab) {
            std::copy(
                    row_probs[u].begin(),
                    row_probs[u].end(),
                    out_draft_probs_flat.begin() + static_cast<std::ptrdiff_t>(u * (size_t) n_vocab));
        }
    }

    return N >= 1;
}

} // namespace

// ---------------------------------------------------------------------------------------------------------------------
// Tree Builder Helper
// ---------------------------------------------------------------------------------------------------------------------

bool llama_spec_tree_build_greedy_topk(
        llama_spec_tree &                tree,
        int32_t                               root_token,
        int32_t                               n_past,
        int32_t                               max_depth,
        int32_t                               beam_width,
        int32_t                               max_nodes,
        float                                 draft_temp,
        float                                 min_cum_logprob,
        const llama_spec_draft_step_fn & draft_step_fn,
        std::vector<std::vector<float>> *     out_node_logits,
        int32_t *                             out_draft_steps) {
    if (out_draft_steps) {
        *out_draft_steps = 0;
    }

    if (max_depth <= 0 || max_nodes <= 1 || !draft_step_fn) {
        tree.reset(root_token);
        if (out_node_logits) {
            out_node_logits->assign(1, {});
        }
        return true;
    }

    llama_spec_tree_config tcfg;
    tcfg.max_nodes       = std::max<int32_t>(1, max_nodes);
    tcfg.max_depth       = std::max<int32_t>(0, max_depth);
    tcfg.top_k           = std::max<int32_t>(1, beam_width);
    tcfg.min_cum_logprob = min_cum_logprob;
    tcfg.draft_temp      = (draft_temp > 0.0f) ? draft_temp : 1.0f;

    if (out_node_logits) {
        out_node_logits->clear();
    }

    int32_t steps = 0;
    tree.expand(root_token, tcfg, [&](const llama_spec_tree & t, int32_t node_idx, std::vector<float> & out) {
        std::vector<float> logits;
        steps++;
        if (!draft_step_fn(t, node_idx, n_past, logits) || logits.empty()) {
            out.clear();
            return;
        }
        if (out_node_logits) {
            if ((size_t) node_idx >= out_node_logits->size()) {
                out_node_logits->resize((size_t) node_idx + 1);
            }
            (*out_node_logits)[(size_t) node_idx] = logits;
        }
        out = std::move(logits);
    });

    if (out_node_logits && out_node_logits->size() < (size_t) tree.n_nodes()) {
        out_node_logits->resize((size_t) tree.n_nodes());
    }
    if (out_draft_steps) {
        *out_draft_steps = steps;
    }

    return tree.is_valid();
}

// ---------------------------------------------------------------------------------------------------------------------
// Adaptive Draft-Depth Controller (AIMD / EWMA + Latency Ratio Alpha)
// ---------------------------------------------------------------------------------------------------------------------

llama_spec_depth_controller::llama_spec_depth_controller(const llama_spec_depth_config & cfg) {
    reset(cfg);
}

void llama_spec_depth_controller::reset(const llama_spec_depth_config & cfg) {
    cfg_ = cfg;
    cfg_.k_min                 = std::max<int32_t>(0, cfg_.k_min);
    cfg_.k_max                 = std::max<int32_t>(cfg_.k_min, cfg_.k_max);
    cfg_.k_init                = std::max<int32_t>(cfg_.k_min, std::min<int32_t>(cfg_.k_max, cfg_.k_init));
    cfg_.ewma_beta             = std::max<double>(1e-3, std::min<double>(1.0, cfg_.ewma_beta));
    cfg_.aimd_inc              = std::max<double>(1.0, cfg_.aimd_inc);
    cfg_.aimd_dec              = std::max<double>(0.1, std::min<double>(0.95, cfg_.aimd_dec));
    cfg_.latency_ratio_alpha   = std::max<double>(0.25, cfg_.latency_ratio_alpha);
    cfg_.verify_batch_overhead = std::max<double>(0.0, cfg_.verify_batch_overhead);
    reset();
}

void llama_spec_depth_controller::reset() {
    current_k_   = cfg_.k_init;
    ewma_num_    = 0.0;
    ewma_den_    = 0.0;
    ewma_acc_    = 0.5;
    alpha_       = cfg_.latency_ratio_alpha;
    initialized_ = false;
}

void llama_spec_depth_controller::set_latency_ratio_alpha(double alpha) {
    alpha_ = std::max<double>(0.25, alpha);
}

int32_t llama_spec_depth_controller::optimal_k(double accept_rate, double alpha) const {
    const double p = std::max<double>(0.0, std::min<double>(1.0, accept_rate));
    const double a = std::max<double>(0.25, alpha);

    int32_t best_k   = cfg_.k_min;
    double  best_tps = -1.0;

    for (int32_t k = cfg_.k_min; k <= cfg_.k_max; ++k) {
        double expected_tokens = 1.0;
        if (k > 0) {
            if (1.0 - p < 1e-9) {
                expected_tokens = (double) (k + 1);
            } else {
                expected_tokens = (1.0 - std::pow(p, (double) (k + 1))) / (1.0 - p);
            }
        }
        const double cost = (double) k + a * (1.0 + cfg_.verify_batch_overhead * (double) k);
        const double tps  = expected_tokens / std::max<double>(cost, 1e-9);
        if (tps > best_tps + 1e-12) {
            best_tps = tps;
            best_k   = k;
        }
    }
    return best_k;
}

int32_t llama_spec_depth_controller::observe(
        int32_t n_accepted,
        int32_t k_used,
        double  t_draft_step_us,
        double  t_verify_us) {
    if (k_used <= 0) {
        return current_k_;
    }

    const int32_t acc    = std::max<int32_t>(0, std::min<int32_t>(k_used, n_accepted));
    // Exact Wald geometric trial count: `acc` successes + 1 rejection (capped at `k_used`).
    const int32_t trials = std::min<int32_t>(k_used, acc + 1);

    if (!initialized_) {
        ewma_num_    = (double) acc;
        ewma_den_    = (double) trials;
        initialized_ = true;
    } else {
        const double b = cfg_.ewma_beta;
        ewma_num_ = (1.0 - b) * ewma_num_ + b * (double) acc;
        ewma_den_ = (1.0 - b) * ewma_den_ + b * (double) trials;
    }

    ewma_acc_ = (ewma_den_ > 1e-12)
            ? std::max<double>(0.0, std::min<double>(1.0, ewma_num_ / ewma_den_))
            : 0.0;

    if (cfg_.auto_measure_alpha && t_draft_step_us > 1e-6 && t_verify_us > 1e-6) {
        const double obs_alpha = std::max<double>(0.25, std::min<double>(128.0, t_verify_us / t_draft_step_us));
        alpha_ = (1.0 - cfg_.ewma_beta) * alpha_ + cfg_.ewma_beta * obs_alpha;
    }

    if (!cfg_.enabled) {
        return current_k_;
    }

    const int32_t k_opt = optimal_k(ewma_acc_, alpha_);
    if (k_opt > current_k_) {
        const int32_t inc = std::max<int32_t>(1, (int32_t) std::llround(cfg_.aimd_inc));
        current_k_ = std::min<int32_t>(cfg_.k_max, std::min<int32_t>(k_opt, current_k_ + inc));
    } else if (k_opt < current_k_) {
        int32_t dec_k = (int32_t) std::floor((double) current_k_ * cfg_.aimd_dec);
        dec_k = std::min<int32_t>(current_k_ - 1, dec_k);
        current_k_ = std::max<int32_t>(cfg_.k_min, std::max<int32_t>(k_opt, dec_k));
    }

    return current_k_;
}

// ---------------------------------------------------------------------------------------------------------------------
// Cross-Precision Speculative Escalation Engine
// ---------------------------------------------------------------------------------------------------------------------

llama_spec_escalate_engine::llama_spec_escalate_engine(
        const llama_spec_escalate_config &    cfg,
        const llama_spec_escalate_callbacks & cbs)
    : cfg_(cfg), cbs_(cbs), depth_ctrl_(cfg.depth_cfg), rng_(cfg.seed) {
    stats_.current_draft_depth = depth_ctrl_.current_k();
}

void llama_spec_escalate_engine::reset(int32_t n_past, uint64_t seed_override, bool use_seed_override) {
    n_past_ = std::max<int32_t>(0, n_past);
    depth_ctrl_.reset(cfg_.depth_cfg);
    stats_ = llama_spec_escalate_stats{};
    stats_.current_draft_depth = depth_ctrl_.current_k();
    rng_.seed(use_seed_override ? seed_override : cfg_.seed);
}

void llama_spec_escalate_engine::set_latency_ratio_alpha(double alpha) {
    depth_ctrl_.set_latency_ratio_alpha(alpha);
}

llama_spec_step_result llama_spec_escalate_engine::step(
        int32_t anchor_token,
        int32_t max_tokens_this_step,
        int32_t eos_token) {
    using clock_t = std::chrono::steady_clock;

    llama_spec_step_result out;
    if (cfg_.n_vocab <= 0 || !cbs_.verify_batch_fn) {
        return out;
    }

    int32_t eff_depth = std::max<int32_t>(0, depth_ctrl_.current_k());
    if (max_tokens_this_step > 0) {
        eff_depth = std::min<int32_t>(eff_depth, max_tokens_this_step - 1);
    }
    if (!cbs_.draft_step_fn) {
        eff_depth = 0;
    }

    const bool    greedy           = (cfg_.temperature <= 0.0f);
    const bool    use_residual_iid = (!greedy && cfg_.verify_mode == LLAMA_SPEC_VERIFY_RESIDUAL_IID);
    const float   eff_draft_temp   = (cfg_.draft_temperature > 0.0f)
            ? cfg_.draft_temperature
            : (greedy ? 1.0f : cfg_.temperature);
    const int32_t eff_beam         = std::max<int32_t>(1, cfg_.beam_width);
    const int32_t eff_max_nodes    = std::max<int32_t>(1, cfg_.max_tree_nodes);

    // 1. Draft tier: build linear chain or branching EAGLE-3 / SpecInfer draft tree
    llama_spec_tree            tree;
    std::vector<std::vector<float>> node_draft_logits;
    std::vector<float>              draft_probs_flat;
    int32_t                         draft_steps = 0;

    const auto t_draft_0 = clock_t::now();
    bool draft_ok = false;
    if (eff_depth == 0 || eff_max_nodes <= 1) {
        tree.reset(anchor_token);
        node_draft_logits.resize(1);
        draft_ok = true;
    } else if (use_residual_iid) {
        draft_ok = build_stochastic_iid_tree(
                tree,
                anchor_token,
                n_past_,
                cfg_.n_vocab,
                eff_depth,
                eff_beam,
                eff_max_nodes,
                eff_draft_temp,
                cbs_.draft_step_fn,
                rng_,
                node_draft_logits,
                draft_probs_flat,
                draft_steps);
    } else {
        draft_ok = llama_spec_tree_build_greedy_topk(
                tree,
                anchor_token,
                n_past_,
                eff_depth,
                eff_beam,
                eff_max_nodes,
                eff_draft_temp,
                cfg_.min_cum_logprob,
                cbs_.draft_step_fn,
                &node_draft_logits,
                &draft_steps);
    }
    const auto t_draft_1 = clock_t::now();
    const double t_draft_us = std::chrono::duration<double, std::micro>(t_draft_1 - t_draft_0).count();

    if (!draft_ok || tree.empty()) {
        return out;
    }

    // 2. Causal ancestor tree-attention mask [N, n_past + N]
    std::vector<float> mask_f32;
    tree.build_attention_mask_f32(mask_f32, n_past_);

    // 3. High-precision verifier tier: ONE single batched forward pass over all N tree nodes
    std::vector<float> verifier_logits;
    const auto t_ver_0 = clock_t::now();
    const bool ver_ok  = cbs_.verify_batch_fn(tree, mask_f32, n_past_, verifier_logits);
    const auto t_ver_1 = clock_t::now();
    const double t_verify_us = std::chrono::duration<double, std::micro>(t_ver_1 - t_ver_0).count();

    const size_t expected_logits = (size_t) tree.n_nodes() * (size_t) cfg_.n_vocab;
    if (!ver_ok || verifier_logits.size() != expected_logits) {
        return out;
    }

    // 4. Lossless verification reusing `llama_spec_tree_verify`
    llama_spec_verify_params vparams;
    vparams.temperature = cfg_.temperature;
    vparams.draft_probs = (use_residual_iid && !draft_probs_flat.empty()) ? draft_probs_flat.data() : nullptr;

    llama_spec_verify_result vres = llama_spec_tree_verify(
            tree, verifier_logits.data(), cfg_.n_vocab, vparams, rng_);

    if (vres.accepted_tokens.empty() || vres.accepted_nodes.empty() ||
        vres.accepted_tokens.size() != vres.accepted_nodes.size()) {
        return out;
    }

    // 5. Precision-escalation divergence telemetry (live Silver Bullet / OPDVR collector)
    int32_t step_divergences = 0;
    const size_t n_path = vres.accepted_nodes.size();
    const float  eval_temp = (cfg_.temperature > 0.0f) ? cfg_.temperature : 1.0f;
    std::vector<double> p_ver;
    std::vector<double> p_draft;

    for (size_t i = 0; i < n_path; ++i) {
        const int32_t u       = vres.accepted_nodes[i];
        const int32_t ver_tok = vres.accepted_tokens[i];
        const auto    kids    = tree.children_of(u);
        if (kids.empty()) {
            // Unexpanded leaf node (free bonus token after full depth acceptance): no draft prediction existed here.
            continue;
        }

        // Primary draft prediction at node `u`:
        //   - Deterministic / top-k tree: highest-logprob child (equals argmax of draft logits at `u`).
        //   - i.i.d. residual tree: first drafted child `kids[0]`.
        int32_t draft_primary_tok = tree.token_ids[(size_t) kids[0]];
        if (!use_residual_iid) {
            float best_lp = tree.logprobs[(size_t) kids[0]];
            for (size_t k = 1; k < kids.size(); ++k) {
                const int32_t c  = kids[k];
                const float   lp = tree.logprobs[(size_t) c];
                if (lp > best_lp || (lp == best_lp && tree.token_ids[(size_t) c] < draft_primary_tok)) {
                    best_lp           = lp;
                    draft_primary_tok = tree.token_ids[(size_t) c];
                }
            }
        }

        const bool rejected = (i + 1 == n_path);
        if (rejected) {
            stats_.rejection_events++;
        }

        if (draft_primary_tok != ver_tok) {
            stats_.divergence_events++;
            step_divergences++;

            const bool caught_by_branch = !rejected;
            if (caught_by_branch) {
                stats_.tree_rescued_divergences++;
            }

            if (cbs_.on_divergence_fn || cfg_.record_divergence_log) {
                const float * v_row = verifier_logits.data() + (size_t) u * (size_t) cfg_.n_vocab;

                llama_spec_divergence_event ev;
                ev.position            = n_past_ + tree.positions[(size_t) u];
                ev.node_depth          = tree.positions[(size_t) u];
                ev.draft_token         = draft_primary_tok;
                ev.verifier_token      = ver_tok;
                ev.verifier_argmax     = argmax_f32(v_row, cfg_.n_vocab);
                ev.accepted_via_branch = caught_by_branch;

                llama_spec_detail::compute_softmax_f64(v_row, cfg_.n_vocab, eval_temp, p_ver);
                if (ver_tok >= 0 && ver_tok < cfg_.n_vocab) {
                    ev.verifier_prob_at_ver = (float) p_ver[(size_t) ver_tok];
                }
                if ((size_t) u < node_draft_logits.size() &&
                    (int32_t) node_draft_logits[(size_t) u].size() == cfg_.n_vocab) {
                    llama_spec_detail::compute_softmax_f64(
                            node_draft_logits[(size_t) u].data(), cfg_.n_vocab, eff_draft_temp, p_draft);
                    if (ver_tok >= 0 && ver_tok < cfg_.n_vocab) {
                        ev.draft_prob_at_ver = (float) p_draft[(size_t) ver_tok];
                    }
                    ev.kl_div = compute_kl_f64(p_ver, p_draft);
                }

                if (cfg_.record_divergence_log &&
                    (cfg_.max_divergence_log_size == 0 ||
                     stats_.divergence_log.size() < cfg_.max_divergence_log_size)) {
                    stats_.divergence_log.push_back(ev);
                }
                if (cbs_.on_divergence_fn) {
                    cbs_.on_divergence_fn(ev);
                }
            }
        }
    }

    // 5b. Truncate accepted prefix at max_tokens_this_step and first eos_token BEFORE
    // committing to KV caches so committed context and emitted tokens never diverge.
    {
        size_t keep_n = vres.accepted_tokens.size();
        if (max_tokens_this_step > 0 && keep_n > (size_t) max_tokens_this_step) {
            keep_n = (size_t) max_tokens_this_step;
        }
        if (eos_token >= 0) {
            for (size_t i = 0; i < keep_n; ++i) {
                if (vres.accepted_tokens[i] == eos_token) {
                    keep_n = i + 1;
                    break;
                }
            }
        }
        if (keep_n < vres.accepted_tokens.size()) {
            vres.accepted_tokens.resize(keep_n);
            if (vres.accepted_nodes.size() > keep_n) {
                vres.accepted_nodes.resize(keep_n);
            }
            vres.n_draft_accepted = std::min<int32_t>(
                vres.n_draft_accepted,
                (int32_t) (keep_n > 0 ? keep_n - 1 : 0));
            vres.bonus_token = keep_n > 0 ? vres.accepted_tokens.back() : -1;
        }
    }

    // 6. KV rollback / commit callback on both draft and verifier caches
    const auto t_commit_0 = clock_t::now();
    if (cbs_.commit_nodes_fn) {
        if (!cbs_.commit_nodes_fn(tree, vres.accepted_nodes, vres.accepted_tokens, n_past_)) {
            return out;
        }
    }
    const auto t_commit_1 = clock_t::now();
    const double t_commit_us = std::chrono::duration<double, std::micro>(t_commit_1 - t_commit_0).count();

    n_past_ += (int32_t) vres.accepted_nodes.size();

    // 7. Update telemetry & adaptive draft-depth controller
    const int32_t actual_depth = tree.max_node_depth();
    const int32_t evaluated    = (actual_depth > 0)
            ? std::min<int32_t>(actual_depth, vres.n_draft_accepted + 1)
            : 0;

    stats_.total_tokens              += (uint64_t) vres.accepted_tokens.size();
    stats_.draft_steps               += (uint64_t) draft_steps;
    stats_.verify_calls              += 1;
    stats_.total_draft_accepted      += (uint64_t) vres.n_draft_accepted;
    stats_.total_draft_evaluated     += (uint64_t) evaluated;
    stats_.total_tree_nodes_verified += (uint64_t) tree.n_nodes();
    stats_.total_draft_time_us       += t_draft_us;
    stats_.total_verify_time_us      += t_verify_us;
    stats_.total_commit_time_us      += t_commit_us;
    stats_.last_draft_depth           = actual_depth;

    if (actual_depth > 0) {
        const double per_step_draft_us = (draft_steps > 0) ? (t_draft_us / (double) draft_steps) : 0.0;
        depth_ctrl_.observe(vres.n_draft_accepted, actual_depth, per_step_draft_us, t_verify_us);
    }
    stats_.current_draft_depth = depth_ctrl_.current_k();

    stats_.mean_accepted_per_verify = (stats_.verify_calls > 0)
            ? ((double) stats_.total_tokens / (double) stats_.verify_calls)
            : 0.0;
    stats_.acceptance_rate = (stats_.total_draft_evaluated > 0)
            ? ((double) stats_.total_draft_accepted / (double) stats_.total_draft_evaluated)
            : 0.0;

    const double alpha     = std::max<double>(1e-6, depth_ctrl_.current_alpha());
    const double avg_draft = (stats_.verify_calls > 0)
            ? ((double) stats_.draft_steps / (double) stats_.verify_calls)
            : 0.0;
    stats_.effective_speedup_est = stats_.mean_accepted_per_verify / (1.0 + avg_draft / alpha);

    out.ok               = true;
    out.draft_depth_used = actual_depth;
    out.tree_nodes       = tree.n_nodes();
    out.draft_steps      = draft_steps;
    out.divergences      = step_divergences;
    out.next_anchor      = vres.bonus_token;
    out.verify           = std::move(vres);
    return out;
}

bool llama_spec_escalate_engine::generate(
        int32_t                initial_anchor,
        int32_t                max_new_tokens,
        std::vector<int32_t> & out_tokens,
        int32_t                eos_token) {
    if (max_new_tokens <= 0) {
        return true;
    }

    int32_t anchor    = initial_anchor;
    int32_t generated = 0;

    while (generated < max_new_tokens) {
        const int32_t remaining = max_new_tokens - generated;
        llama_spec_step_result r = step(anchor, remaining, eos_token);
        if (!r.ok || r.verify.accepted_tokens.empty()) {
            return false;
        }

        bool hit_eos = false;
        for (int32_t tok : r.verify.accepted_tokens) {
            out_tokens.push_back(tok);
            generated++;
            if (eos_token >= 0 && tok == eos_token) {
                hit_eos = true;
            }
        }
        if (hit_eos || generated >= max_new_tokens) {
            break;
        }
        anchor = r.next_anchor;
    }

    return true;
}
