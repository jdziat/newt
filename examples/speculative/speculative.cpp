#include "arg.h"
#include "common.h"
#include "fly-verify.h"
#include "sampling.h"
#include "speculative.h"
#include "log.h"
#include "llama.h"

#include <algorithm>
#include <cinttypes>
#include <clocale>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <vector>

#define SPEC_VOCAB_MAX_SIZE_DIFFERENCE  128
#define SPEC_VOCAB_CHECK_START_TOKEN_ID 5

struct seq_draft {
    bool active   = false;
    bool drafting = false;
    bool skip     = false;

    int i_batch_dft = 0;
    std::vector<int> i_batch_tgt;

    std::vector<llama_token> tokens;
    std::vector<std::vector<llama_token_data>> dists;

    struct common_sampler * smpl = nullptr;
};

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_params params;

    // needed to get candidate probs even for temp <= 0.0
    params.sampling.n_probs = 128;

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SPECULATIVE)) {
        return 1;
    }

    if (params.n_predict < -1) {
        LOG_ERR("%s: --n-predict must be >= -1\n", __func__);
        return 1;
    }

    if (params.n_parallel > 1 && !params.kv_unified) {
        LOG_ERR("%s: --kv-unified/-kvu is required when --parallel/-np > 1\n", __func__);
        return 1;
    }

    if (params.speculative.draft.mparams.path.empty()) {
        LOG_ERR("%s: --model-draft is required\n", __func__);
        return 1;
    }

    // max number of parallel drafting sequences (i.e. tree branches)
    const int n_seq_dft = params.n_parallel;

    const int32_t n_draft_out = std::max<int32_t>({
        params.speculative.draft.n_max,
        params.speculative.draft.tree_nodes > 1 ? params.speculative.draft.tree_nodes - 1 : 0,
        params.speculative.suffix.n_max,
    });
    const auto output_limits = common_speculative_get_output_limits(
            params.n_batch, params.n_parallel, n_draft_out);
    params.n_outputs_max = output_limits.total;
    params.n_outputs_max_per_seq = output_limits.per_seq;

    // probability threshold for splitting a draft branch (only for n_seq_dft > 1)
    const float p_draft_split = params.speculative.draft.p_split;

    std::default_random_engine rng(params.sampling.seed == LLAMA_DEFAULT_SEED ? std::random_device()() : params.sampling.seed);
    std::uniform_real_distribution<> u_dist;

    // init llama.cpp
    llama_backend_init();
    llama_numa_init(params.numa);

    llama_model * model_tgt = NULL;
    llama_model * model_dft = NULL;

    llama_context * ctx_tgt = NULL;
    llama_context * ctx_dft = NULL;

    // the draft context is created with the target context as its ctx_other below, --fit counts their compute buffers once
    params.speculative.draft.ctx_paired = true;

    // load the target model
    auto llama_init_tgt = common_init_from_params(params);

    model_tgt = llama_init_tgt->model();
    ctx_tgt   = llama_init_tgt->context();

    if (model_tgt == NULL || ctx_tgt == NULL) {
        LOG_ERR("%s: failed to initialize target model\n", __func__);
        return 1;
    }

    // load the draft model with ctx_other = ctx_tgt (required for DFlash / DFlash2 / Eagle3 / MTP drafters)
    common_params params_dft = common_base_params_to_speculative(params);
    if (params.speculative.draft.cpuparams.n_threads > 0) {
        params_dft.cpuparams.n_threads = params.speculative.draft.cpuparams.n_threads;
    }
    params_dft.cpuparams_batch.n_threads = params.speculative.draft.cpuparams_batch.n_threads;
    params_dft.n_outputs_max             = params.n_parallel;
    params_dft.n_outputs_max_per_seq     = 1;

    auto spec_init = common_speculative_init_from_params(params_dft, model_tgt, ctx_tgt);

    model_dft = spec_init->model();
    ctx_dft   = spec_init->context();

    if (model_dft == NULL || ctx_dft == NULL) {
        LOG_ERR("%s: failed to initialize draft model\n", __func__);
        return 1;
    }

    // DFlash / DFlash2 / DSpark / LiLiCorr / standalone MTP drafters require feature-conditioned drafting;
    // delegate them to the unified common_speculative engine instead of autoregressive tree drafting.
    const enum llama_dflash_variant dflash_variant = llama_model_dflash_variant(model_dft);
    const bool is_mtp_draft = llama_model_is_mtp_only(model_dft) ||
        std::any_of(params.speculative.types.begin(), params.speculative.types.end(),
            [](common_speculative_type t) {
                return t == COMMON_SPECULATIVE_TYPE_DRAFT_MTP;
            });
    if (dflash_variant != LLAMA_DFLASH_VARIANT_NONE || is_mtp_draft) {
        params.speculative.draft.ctx_tgt = ctx_tgt;
        params.speculative.draft.ctx_dft = ctx_dft;

        const bool has_unified_type = std::any_of(
            params.speculative.types.begin(), params.speculative.types.end(),
            [](common_speculative_type t) {
                return t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH  ||
                       t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 ||
                       t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK  ||
                       t == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR ||
                       t == COMMON_SPECULATIVE_TYPE_DRAFT_MTP;
            });
        if (!has_unified_type) {
            common_speculative_type auto_type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;
            if (is_mtp_draft) {
                auto_type = COMMON_SPECULATIVE_TYPE_DRAFT_MTP;
            } else if (dflash_variant == LLAMA_DFLASH_VARIANT_DSPARK) {
                auto_type = COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;
            } else if (dflash_variant == LLAMA_DFLASH_VARIANT_DFLASH2) {
                auto_type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;
            } else if (dflash_variant == LLAMA_DFLASH_VARIANT_LILICORR) {
                auto_type = COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR;
            }
            // Preserve companion drafters such as --spec-type suffix while stripping default NONE
            params.speculative.types.erase(
                    std::remove(params.speculative.types.begin(), params.speculative.types.end(), COMMON_SPECULATIVE_TYPE_NONE),
                    params.speculative.types.end());
            params.speculative.types.push_back(auto_type);
        }

        const llama_vocab * vocab = llama_model_get_vocab(model_tgt);
        const auto ctx_tgt_seq_rm_type = common_context_can_seq_rm(ctx_tgt);
        const bool use_ckpt_tgt = ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
        const bool use_ckpt_dft = ctx_dft && common_context_can_seq_rm(ctx_dft) == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
        const bool use_tree_cfg = params.speculative.draft.tree_nodes >= 2 &&
                                  ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_FULL &&
                                  (ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_RS ||
                                   (int32_t) llama_n_rs_seq(ctx_tgt) + 1 >= params.speculative.draft.tree_nodes);

        std::vector<llama_token> inp = common_tokenize(ctx_tgt, params.prompt, true, true);
        if (inp.empty() || llama_n_ctx(ctx_tgt) < (uint32_t) inp.size() || llama_n_batch(ctx_tgt) < (uint32_t) inp.size()) {
            LOG_ERR("%s: invalid prompt length (%d tokens, ctx %d, batch %d)\n",
                    __func__, (int) inp.size(), llama_n_ctx(ctx_tgt), llama_n_batch(ctx_tgt));
            return 1;
        }

        LOG("\n\n");
        for (auto id : inp) {
            LOG("%s", common_token_to_piece(ctx_tgt, id).c_str());
        }

        const auto t_enc_start = ggml_time_us();
        common_sampler_ptr smpl(common_sampler_init(model_tgt, params.sampling));
        common_fly_verifier fly;
        if (params.speculative.fly.enabled) {
            fly.init_from_vocab(vocab, params.speculative.fly);
            for (llama_token pt : inp) {
                fly.observe_committed(pt);
            }
        }
        struct common_speculative * spec = nullptr;
        try {
            spec = common_speculative_init(params.speculative, 1);
        } catch (const std::exception & e) {
            LOG_ERR("%s: %s\n", __func__, e.what());
        }
        if (spec == nullptr) {
            LOG_ERR("%s: failed to initialize speculative decoding\n", __func__);
            return 1;
        }

        const llama_seq_id seq_id = 0;
        {
            common_batch batch_prompt(ctx_tgt);
            for (size_t i = 0; i + 1 < inp.size(); ++i) {
                batch_prompt.add(inp[i], (llama_pos) i, seq_id, false);
            }
            if (batch_prompt.size() > 0) {
                llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_prompt.get());
                if (!common_speculative_process(spec, batch_prompt)) {
                    LOG_ERR("%s: failed to process speculative prompt\n", __func__);
                    common_speculative_free(spec);
                    return 1;
                }
            }
        }

        llama_token id_last = inp.back();
        llama_tokens prompt_tgt(inp.begin(), inp.end() - 1);
        prompt_tgt.reserve(llama_n_ctx(ctx_tgt));
        int n_past = (int) inp.size() - 1;
        int n_predict = 0, n_drafted = 0, n_accept = 0, n_verify_steps = 0;
        bool has_eos = false;

        common_speculative_begin(spec, seq_id, prompt_tgt);
        common_batch batch_tgt(ctx_tgt);
        llama_tokens draft;
        common_speculative_verify_tree spec_tree;
        common_prompt_checkpoint ckpt;

        const auto t_enc_end = ggml_time_us();
        const auto t_dec_start = ggml_time_us();

        while (true) {
            if (draft.empty() && spec_tree.empty()) {
                ckpt.update_pos(
                    prompt_tgt.size(),
                    llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), seq_id),
                    llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), seq_id));
                if (use_ckpt_dft) {
                    ckpt.update_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                }
                int n_draft_max = (int) llama_n_ctx(ctx_tgt) - n_past - 2;
                if (params.n_predict >= 0) {
                    n_draft_max = std::min(n_draft_max, params.n_predict - n_predict - 1);
                }
                n_draft_max = std::max(n_draft_max, 0);
                common_speculative_get_draft_params(spec, seq_id) = {
                    /* .drafting    = */ true,
                    /* .n_max       = */ n_draft_max,
                    /* .pos0        = */ n_past,
                    /* .id_last     = */ id_last,
                    /* .prompt      = */ &prompt_tgt,
                    /* .result      = */ &draft,
                    /* .result_q    = */ nullptr,
                    /* .result_tree = */ use_tree_cfg ? &spec_tree : nullptr,
                    /* .temp        = */ params.sampling.temp,
                    /* .seed        = */ params.sampling.seed,
                };
                common_speculative_draft(spec);
                if ((!draft.empty() || !spec_tree.empty()) && use_ckpt_tgt) {
                    ckpt.update_tgt(ctx_tgt, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                }
                if (ctx_dft) {
                    if (use_ckpt_dft) {
                        GGML_ASSERT(ckpt.load_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                    }
                    // Cleans BOTH noise block(s) AND ephemeral DFlow KV so zero stale KV leaks
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, ckpt.pos_max + 1, -1);
                }
            }

            // DDTree verification path (--spec-tree-nodes > 0)
            if (!spec_tree.empty()) {
                const size_t n_tree = spec_tree.tokens.size();
                const llama_pos pos0 = n_past;

                batch_tgt.clear();
                std::vector<int32_t> tree_batch_rows(n_tree);
                for (size_t u = 0; u < n_tree; ++u) {
                    tree_batch_rows[u] = batch_tgt.size();
                    batch_tgt.add(spec_tree.tokens[u], pos0 + spec_tree.depths[u], seq_id, true);
                }

                llama_set_spec_tree(ctx_tgt, spec_tree.parents.data(), (int32_t) n_tree);
                const int rc_tgt = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_tgt.get());
                if (rc_tgt != 0) {
                    llama_set_spec_tree(ctx_tgt, nullptr, 0);
                    LOG_ERR("%s: DDTree target llama_process failed rc=%d\n", __func__, rc_tgt);
                    break;
                }

                std::vector<int32_t>     path_nodes = { 0 };
                std::vector<llama_token> ids;
                int32_t cur = 0;

                if (params.speculative.fly.enabled && !common_sampler_has_grammar(smpl.get())) {
                    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
                    common_fly_round_state rs;
                    common_sampler_ptr smpl_confirm_ckpt;

                    while (true) {
                        const int32_t row_cur = tree_batch_rows[(size_t) cur];
                        const llama_token tok = common_sampler_sample(smpl.get(), ctx_tgt, row_cur, true);

                        int32_t next_node = -1;
                        if (!llama_vocab_is_eog(vocab, tok)) {
                            for (size_t c = (size_t) cur + 1; c < n_tree; ++c) {
                                if (spec_tree.parents[c] == cur && spec_tree.tokens[c] == tok) {
                                    next_node = (int32_t) c;
                                    break;
                                }
                            }
                        }
                        if (next_node >= 0) {
                            common_sampler_accept(smpl.get(), tok, true);
                            ids.push_back(tok);
                            fly.on_exact_match(rs, (int32_t) ids.size());
                            smpl_confirm_ckpt.reset();
                            path_nodes.push_back(next_node);
                            cur = next_node;
                            continue;
                        }

                        const float * logits = llama_get_logits_ith(ctx_tgt, row_cur);
                        int32_t best_fly_child = -1;
                        float   best_fly_p     = -1.0f;
                        float   best_fly_kl    = 0.0f;
                        if (logits != nullptr && !fly.is_strict_region()) {
                            const common_fly_dist dist = common_fly_verifier::compute_top64_dist(logits, n_vocab, params.sampling.temp);
                            for (size_t c = (size_t) cur + 1; c < n_tree; ++c) {
                                if (spec_tree.parents[c] != cur) {
                                    continue;
                                }
                                float d_kl = 0.0f, p_d = 0.0f;
                                if (fly.can_accept_relaxed(dist, logits, n_vocab, tok, spec_tree.tokens[c], rs, &d_kl, &p_d)) {
                                    if (p_d > best_fly_p) {
                                        best_fly_p     = p_d;
                                        best_fly_kl    = d_kl;
                                        best_fly_child = (int32_t) c;
                                    }
                                }
                            }
                        }

                        if (best_fly_child >= 0) {
                            if (!rs.has_pending()) {
                                smpl_confirm_ckpt.reset(common_sampler_clone(smpl.get()));
                            }
                            fly.on_tentative_fly(rs, best_fly_kl, tok);
                            const llama_token ctok = spec_tree.tokens[(size_t) best_fly_child];
                            common_sampler_accept(smpl.get(), ctok, true);
                            ids.push_back(ctok);
                            path_nodes.push_back(best_fly_child);
                            cur = best_fly_child;
                            continue;
                        }

                        const llama_token rollback_tok = rs.rollback_tok;
                        const int32_t     last_exact   = rs.last_exact_len;
                        if (fly.finalize_round(rs)) {
                            ids.resize((size_t) last_exact);
                            path_nodes.resize((size_t) last_exact + 1);
                            if (smpl_confirm_ckpt) {
                                common_sampler_copy(smpl_confirm_ckpt.get(), smpl.get());
                            }
                            common_sampler_accept(smpl.get(), rollback_tok, true);
                            ids.push_back(rollback_tok);
                        } else {
                            common_sampler_accept(smpl.get(), tok, true);
                            ids.push_back(tok);
                        }
                        break;
                    }

                    for (llama_token committed : ids) {
                        fly.observe_committed(committed);
                    }
                } else {
                    while (true) {
                        const llama_token tok = common_sampler_sample(smpl.get(), ctx_tgt, tree_batch_rows[(size_t) cur], true);
                        common_sampler_accept(smpl.get(), tok, true);
                        ids.push_back(tok);

                        int32_t next_node = -1;
                        if (!llama_vocab_is_eog(vocab, tok)) {
                            for (size_t c = (size_t) cur + 1; c < n_tree; ++c) {
                                if (spec_tree.parents[c] == cur && spec_tree.tokens[c] == tok) {
                                    next_node = (int32_t) c;
                                    break;
                                }
                            }
                        }
                        if (next_node < 0) {
                            break;
                        }
                        path_nodes.push_back(next_node);
                        cur = next_node;
                    }
                }

                const bool ok_commit = llama_commit_spec_tree(
                        ctx_tgt, seq_id, path_nodes.data(), (int32_t) path_nodes.size(), pos0);
                GGML_ASSERT(ok_commit && "llama_commit_spec_tree failed");

                std::vector<int32_t>   acc_rows;
                std::vector<llama_pos> acc_pos;
                acc_rows.reserve(path_nodes.size());
                acc_pos.reserve(path_nodes.size());
                for (size_t k = 0; k < path_nodes.size(); ++k) {
                    acc_rows.push_back(tree_batch_rows[(size_t) path_nodes[k]]);
                    acc_pos.push_back(pos0 + (llama_pos) k);
                }
                const bool ok_inj = common_speculative_process_rows(spec, seq_id, acc_rows, acc_pos);
                GGML_ASSERT(ok_inj && "common_speculative_process_rows failed");

                if (params.speculative.draft.dflow_enabled && params.speculative.draft.dflow_max_rows > 0) {
                    common_speculative_dflow_relay relay;
                    relay.pos_next = pos0 + (llama_pos) path_nodes.size();
                    relay.rows     = common_speculative_select_dflow_rows(
                            spec_tree, path_nodes, tree_batch_rows, 0, params.speculative.draft.dflow_max_rows);
                    if (!relay.rows.empty()) {
                        common_speculative_relay_rejected(spec, seq_id, relay);
                    }
                }

                const size_t n_accepted = ids.size() - 1;
                common_speculative_accept(spec, seq_id, (uint16_t) n_accepted);

                n_past         += (int) path_nodes.size();
                n_drafted      += (int) (n_tree - 1);
                n_accept       += (int) n_accepted;
                n_verify_steps += 1;
                n_predict      += (int) ids.size();

                for (size_t i = 0; i < ids.size(); ++i) {
                    prompt_tgt.push_back(id_last);
                    id_last = ids[i];
                    if (llama_vocab_is_eog(vocab, id_last)) {
                        has_eos = true;
                        break;
                    }
                    const std::string token_str = common_token_to_piece(ctx_tgt, id_last);
                    if (params.use_color && i + 1 < ids.size()) {
                        LOG("\u001b[36m%s\u001b[37m", token_str.c_str());
                    } else {
                        LOG("%s", token_str.c_str());
                    }
                }

                spec_tree.clear();
                draft.clear();
                if ((params.n_predict >= 0 && n_predict > params.n_predict) || has_eos) {
                    break;
                }
                continue;
            }

            // Linear verification path
            batch_tgt.clear();
            batch_tgt.add(id_last, n_past++, seq_id, true);
            for (size_t i = 0; i < draft.size(); ++i) {
                batch_tgt.add(draft[i], n_past + (llama_pos) i, seq_id, true);
            }
            llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_tgt.get());
            if (!common_speculative_process(spec, batch_tgt)) {
                LOG_ERR("%s: failed to process speculative batch\n", __func__);
                break;
            }

            common_sampler_ptr smpl_save;
            if (use_ckpt_tgt) {
                smpl_save.reset(common_sampler_clone(smpl.get()));
            }
            const size_t n_draft = draft.size();
            auto ids = params.speculative.fly.enabled
                ? common_sampler_sample_and_accept_n_fly(smpl.get(), ctx_tgt, draft, &fly, params.sampling.temp)
                : common_sampler_sample_and_accept_n(smpl.get(), ctx_tgt, draft);
            GGML_ASSERT(!ids.empty());

            if (use_ckpt_tgt && ids.size() - 1 < n_draft) {
                draft = std::move(ids);
                GGML_ASSERT(ckpt.load_tgt(ctx_tgt, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, ckpt.pos_max + 1, -1);
                if (ctx_dft) {
                    GGML_ASSERT(ckpt.load_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, ckpt.pos_max + 1, -1);
                }
                prompt_tgt.resize(ckpt.n_tokens);
                smpl = std::move(smpl_save);
                n_past = (int) prompt_tgt.size();
                continue;
            }

            const size_t n_accepted = ids.size() - 1;
            common_speculative_accept(spec, seq_id, (uint16_t) n_accepted);
            n_past         += (int) n_accepted;
            n_drafted      += (int) n_draft;
            n_accept       += (int) n_accepted;
            n_verify_steps += 1;
            n_predict      += (int) ids.size();

            for (size_t i = 0; i < ids.size(); ++i) {
                prompt_tgt.push_back(id_last);
                id_last = ids[i];
                if (llama_vocab_is_eog(vocab, id_last)) {
                    has_eos = true;
                    break;
                }
                const std::string token_str = common_token_to_piece(ctx_tgt, id_last);
                if (params.use_color && i + 1 < ids.size()) {
                    LOG("\u001b[36m%s\u001b[37m", token_str.c_str());
                } else {
                    LOG("%s", token_str.c_str());
                }
            }

            draft.clear();
            llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, n_past, -1);
            if (ctx_dft) {
                llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, n_past, -1);
            }
            if (params.speculative.draft.dflow_enabled && params.speculative.draft.dflow_max_rows > 0 && n_accepted < n_draft) {
                common_speculative_dflow_relay relay;
                relay.pos_next = n_past;
                const size_t max_r = (size_t) params.speculative.draft.dflow_max_rows;
                for (size_t k = n_accepted + 1; k <= n_draft && relay.rows.size() < max_r; ++k) {
                    relay.rows.push_back((int32_t) k);
                }
                if (!relay.rows.empty()) {
                    common_speculative_relay_rejected(spec, seq_id, relay);
                }
            }
            if ((params.n_predict >= 0 && n_predict > params.n_predict) || has_eos) {
                break;
            }
        }

        const auto t_dec_end = ggml_time_us();
        const double avg_acc_len = n_verify_steps > 0
            ? (double) (n_accept + n_verify_steps) / (double) n_verify_steps
            : 0.0;
        LOG("\n\n");
        LOG_INF("encoded %4zu tokens in %8.3f seconds, speed: %8.3f t/s\n",
                inp.size(), (t_enc_end - t_enc_start) / 1e6f, inp.size() / ((t_enc_end - t_enc_start) / 1e6f));
        LOG_INF("decoded %4d tokens in %8.3f seconds, speed: %8.3f t/s\n",
                n_predict, (t_dec_end - t_dec_start) / 1e6f, n_predict / ((t_dec_end - t_dec_start) / 1e6f));
        LOG_INF("n_draft     = %d\n", params.speculative.draft.n_max);
        LOG_INF("n_predict   = %d\n", n_predict);
        LOG_INF("n_drafted   = %d\n", n_drafted);
        LOG_INF("n_accept    = %d\n", n_accept);
        LOG_INF("accept      = %.3f%%\n", n_drafted > 0 ? 100.0f * n_accept / n_drafted : 0.0f);
        LOG_INF("avg_acc_len = %.3f\n", avg_acc_len);
        if (params.speculative.fly.enabled) {
            LOG_INF("fly_exact_acc   = %" PRIu64 "\n", fly.stats.n_exact_acc);
            LOG_INF("fly_relaxed_acc = %" PRIu64 "\n", fly.stats.n_fly_acc);
            LOG_INF("fly_rolled_back = %" PRIu64 "\n", fly.stats.n_fly_rolled_back);
            LOG_INF("fly_ratio       = %.4f\n", fly.stats.fly_ratio());
            LOG_INF("fly_sum_dkl     = %.4f\n", fly.stats.sum_delta_kl);
        }
        common_speculative_print_stats(spec);
        common_perf_print(ctx_tgt, smpl.get());
        common_speculative_free(spec);
        llama_backend_free();
        return 0;
    }

    const llama_vocab * vocab_tgt = llama_model_get_vocab(model_tgt);
    const llama_vocab * vocab_dft = llama_model_get_vocab(model_dft);

    const bool vocab_type_tgt = llama_vocab_type(vocab_tgt);
    LOG_DBG("vocab_type tgt: %d\n", vocab_type_tgt);

    const bool vocab_type_dft = llama_vocab_type(vocab_dft);
    LOG_DBG("vocab_type dft: %d\n", vocab_type_dft);

    if (vocab_type_tgt != vocab_type_dft) {
        LOG_ERR("%s: draft model vocab type must match target model to use speculation but ", __func__);
        LOG_ERR("vocab_type_dft = %d while vocab_type_tgt = %d\n", vocab_type_dft, vocab_type_tgt);
        return 1;
    }

    if (llama_vocab_get_add_bos(vocab_tgt) != llama_vocab_get_add_bos(vocab_dft) ||
        (llama_vocab_get_add_bos(vocab_tgt) && llama_vocab_bos(vocab_tgt) != llama_vocab_bos(vocab_dft))) {
        LOG_ERR("%s: draft model bos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                __func__,
                llama_vocab_get_add_bos(vocab_tgt), llama_vocab_get_add_bos(vocab_dft),
                llama_vocab_bos(vocab_tgt), llama_vocab_bos(vocab_dft));
        return 1;
    }

    if (llama_vocab_get_add_eos(vocab_tgt) != llama_vocab_get_add_eos(vocab_dft) ||
        (llama_vocab_get_add_eos(vocab_tgt) && llama_vocab_eos(vocab_tgt) != llama_vocab_eos(vocab_dft))) {
        LOG_ERR("%s: draft model eos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                __func__,
                llama_vocab_get_add_eos(vocab_tgt), llama_vocab_get_add_eos(vocab_dft),
                llama_vocab_eos(vocab_tgt), llama_vocab_eos(vocab_dft));
        return 1;
    }

    {
        const int n_vocab_tgt = llama_vocab_n_tokens(vocab_tgt);
        const int n_vocab_dft = llama_vocab_n_tokens(vocab_dft);
        const int vocab_diff  = n_vocab_tgt > n_vocab_dft
            ? n_vocab_tgt - n_vocab_dft
            : n_vocab_dft - n_vocab_tgt;

        if (vocab_diff > SPEC_VOCAB_MAX_SIZE_DIFFERENCE) {
            LOG_ERR("%s: draft model vocab must closely match target model to use speculation but ", __func__);
            LOG_ERR("target vocab size %d does not match draft vocab size %d - difference %d, max allowed %d\n",
                    n_vocab_tgt, llama_vocab_n_tokens(vocab_dft), vocab_diff, SPEC_VOCAB_MAX_SIZE_DIFFERENCE);
            return 1;
        }

        for (int i = SPEC_VOCAB_CHECK_START_TOKEN_ID; i < std::min(n_vocab_tgt, n_vocab_dft); ++i) {
            const char * token_text_tgt = llama_vocab_get_text(vocab_tgt, i);
            const char * token_text_dft = llama_vocab_get_text(vocab_dft, i);

            if (std::strcmp(token_text_tgt, token_text_dft) != 0) {
                LOG_ERR("%s: draft model vocab must match target model to use speculation but ", __func__);
                LOG_ERR("token %d content differs - target '%s', draft '%s'\n", i,
                        common_token_to_piece(vocab_tgt, i).c_str(),
                        common_token_to_piece(vocab_dft, i).c_str());
                return 1;
            }
        }
    }

    auto * mem_tgt = llama_get_memory(ctx_tgt);
    auto * mem_dft = llama_get_memory(ctx_dft);

    // Tokenize the prompt
    std::vector<llama_token> inp;
    inp = common_tokenize(ctx_tgt, params.prompt, true, true);

    const int max_context_size     = llama_n_ctx(ctx_tgt);
    const int max_tokens_list_size = max_context_size - 4;

    if ((int) inp.size() > max_tokens_list_size) {
        LOG_ERR("%s: prompt too long (%d tokens, max %d)\n", __func__, (int) inp.size(), max_tokens_list_size);
        return 1;
    }

    LOG("\n\n");

    for (auto id : inp) {
        LOG("%s", common_token_to_piece(ctx_tgt, id).c_str());
    }

    const int n_input = inp.size();

    const auto t_enc_start = ggml_time_us();

    // eval the prompt with both models
    {
        common_batch batch = common_batch_get_one(ctx_tgt, inp.data(), n_input - 1);
        llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get());

        batch = common_batch_get_one(ctx_tgt, &inp.back(), 1);
        llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get());

        batch = common_batch_get_one(ctx_dft, inp.data(), n_input);
        llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
    }

    const auto t_enc_end = ggml_time_us();

    // the 2 models should have the same vocab
    //GGML_ASSERT(n_vocab == llama_vocab_n_tokens(model_dft));

    // how many tokens to draft each time
    int n_draft = params.speculative.draft.n_max;

    int n_predict = 0;
    int n_drafted = 0;
    int n_accept  = 0;

    int n_past_tgt = inp.size();
    int n_past_dft = inp.size();

    // used to determine end of generation
    bool has_eos = false;

    // target model sampling context (reuse the llama_context's sampling instance)
    struct common_sampler * smpl = common_sampler_init(model_tgt, params.sampling);

    // draft sequence data
    std::vector<seq_draft> drafts(n_seq_dft);

    for (int s = 0; s < n_seq_dft; ++s) {
        // allocate llama_sampler for each draft sequence
        drafts[s].smpl = common_sampler_init(model_dft, params.sampling);
    }

    common_batch batch_dft(ctx_dft);
    common_batch batch_tgt(ctx_tgt);

    const auto t_dec_start = ggml_time_us();

    // sample from the last token of the prompt
    drafts[0].i_batch_tgt.resize(1);
    drafts[0].i_batch_tgt[0] = 0;

    while (true) {
        std::set<int> active_seqs = {};

        // print current draft sequences
        for (int s = 0; s < n_seq_dft; ++s) {
            if (!drafts[s].active) {
                continue;
            }

            active_seqs.insert(s);
            const auto & tokens = drafts[s].tokens;

            LOG_DBG("draft %d: %s\n", s, string_from(ctx_dft, tokens).c_str());
        }

        int i_dft  = 0;
        int s_keep = 0;

        llama_token token_id;
        std::string token_str;

        // loop until we fail to accept a drafted token or we run out of drafted tokens
        while (true) {

            // check if the target token matches any of the drafts
            // for stochastic sampling, attempt to match the token with the drafted tokens
            {
                bool accept = false;
                if (params.sampling.temp > 0 && n_seq_dft == 1) {
                    // stochastic verification
                    common_sampler_sample(smpl, ctx_tgt, drafts[s_keep].i_batch_tgt[i_dft], true);

                    auto & dist_tgt = *common_sampler_get_candidates(smpl, true);

                    float p_tgt = 0.0f;
                    float p_dft = 0.0f;

                    while (active_seqs.size() > 0) {
                        // randomly select a sequence to verify from active sequences
                        std::uniform_int_distribution<unsigned int> u_int_dist(0, active_seqs.size() - 1);
                        int s = *std::next(active_seqs.begin(), u_int_dist(rng));
                        if (i_dft >= (int) drafts[s].tokens.size()) {
                            drafts[s].active = false;
                            active_seqs.erase(s);
                            continue;
                        }
                        if (accept) {
                            // if we already accepted a token, we can skip the rest
                            if (drafts[s].tokens[i_dft] != drafts[s_keep].tokens[i_dft]) {
                                drafts[s].active = false;
                                active_seqs.erase(s);
                            }
                            continue;
                        }

                        LOG_DBG("verifying sequence #%d at pos #%d from %d active sequence(s)\n", s, i_dft, (int) active_seqs.size());
                        float r = u_dist(rng);
                        llama_token_data_array dist_dft = { drafts[s].dists[i_dft].data() , drafts[s].dists[i_dft].size(), LLAMA_TOKEN_NULL, true };

                        //GGML_ASSERT(dist_tgt.size <= dist_dft.size);

                        // acquire the token probabilities assigned by the draft and target models
                        for (size_t i = 0; i < dist_tgt.size; i++) {
                            if (dist_tgt.data[i].id == drafts[s].tokens[i_dft]) {
                                p_tgt = dist_tgt.data[i].p;
                                break;
                            }
                        }
                        for (size_t i = 0; i < dist_dft.size; i++) {
                            if (dist_dft.data[i].id == drafts[s].tokens[i_dft]) {
                                p_dft = dist_dft.data[i].p;
                                break;
                            }
                        }
                        LOG_DBG("r = %f, p_dft = %f, p_tgt = %f\n", r, p_dft, p_tgt);
                        if (r <= p_tgt / p_dft) {
                            s_keep = s;
                            accept = true;
                            token_id = drafts[s].tokens[i_dft];
                            token_str = common_token_to_piece(ctx_tgt, token_id);
                            common_sampler_accept(smpl, token_id, true);

                            LOG_DBG("draft token %d of sequence %d (%d, '%s') accepted\n", i_dft, s, token_id, token_str.c_str());
                            break;
                        } else {
                            LOG_DBG("draft token %d of sequence %d (%d, '%s') rejected\n", i_dft, s, drafts[s].tokens[i_dft], common_token_to_piece(ctx_tgt, drafts[s].tokens[i_dft]).c_str());
                            drafts[s].active = false;

                            // calculate residual probability
                            GGML_ASSERT(dist_tgt.sorted);
                            GGML_ASSERT(dist_dft.sorted);

                            // sort dist by id
                            std::sort(dist_tgt.data, dist_tgt.data + dist_tgt.size, [](const llama_token_data &a, const llama_token_data &b) {
                                return a.id < b.id;
                            });
                            std::sort(dist_dft.data, dist_dft.data + dist_dft.size, [](const llama_token_data &a, const llama_token_data &b) {
                                return a.id < b.id;
                            });

                            float sum_probs = 0.0f;

                            for (size_t i = 0, j = 0; i < dist_tgt.size; i++) {
                                // try to find the current target token id in the draft distribution
                                while (j < dist_dft.size && dist_dft.data[j].id < dist_tgt.data[i].id) {
                                    ++j;
                                }

                                // tokens absent from the draft distribution have zero probability
                                float p_dft = j < dist_dft.size && dist_dft.data[j].id == dist_tgt.data[i].id ?
                                    dist_dft.data[j].p : 0.0f;

                                dist_tgt.data[i].p = std::max(0.0f, dist_tgt.data[i].p - p_dft);
                                sum_probs += dist_tgt.data[i].p;
                            }

                            for (size_t i = 0; i < dist_tgt.size; i++) {
                                dist_tgt.data[i].p /= sum_probs;
                            }

                            // sort dist_tgt by p desc
                            std::sort(dist_tgt.data, dist_tgt.data + dist_tgt.size, [](const llama_token_data &a, const llama_token_data &b) {
                                return a.p > b.p;
                            });
                        }

                        active_seqs.erase(s);
                        for (int i = 0; i < n_seq_dft; i++) {
                            if (i == s) {
                                continue;
                            }
                            if (drafts[i].active && drafts[i].tokens[i_dft] == drafts[s].tokens[i_dft]) {
                                // synchronize active status for sequences with the same drafted token
                                drafts[i].active = drafts[i].active && accept;
                                if (!drafts[i].active) {
                                    active_seqs.erase(i);
                                }
                            }
                        }
                    }

                    if (!accept) {
                        // all drafted tokens were rejected
                        // sample from the target model
                        LOG_DBG("all drafted tokens were rejected, sampling from residual distribution\n");
                        std::vector<float> probs(dist_tgt.size);
                        for (size_t i = 0; i < dist_tgt.size; ++i) {
                            probs[i] = dist_tgt.data[i].p;
                        }

                        std::discrete_distribution<> dist(probs.begin(), probs.end());

                        const int idx = dist(rng);

                        token_id = dist_tgt.data[idx].id;
                        common_sampler_accept(smpl, token_id, true);
                        token_str = common_token_to_piece(ctx_tgt, token_id);
                    }
                } else {
                    // verify drafts by matching tokens sampled from the target

                    // sample from the target model
                    LOG_DBG("sampling target: s_keep = %3d, i_dft = %3d, i_batch_tgt = %3d\n", s_keep, i_dft, drafts[s_keep].i_batch_tgt[i_dft]);
                    token_id = common_sampler_sample(smpl, ctx_tgt, drafts[s_keep].i_batch_tgt[i_dft]);

                    common_sampler_accept(smpl, token_id, true);

                    token_str = common_token_to_piece(ctx_tgt, token_id);

                    for (int s = 0; s < n_seq_dft; ++s) {
                        if (!drafts[s].active) {
                            continue;
                        }

                        if (i_dft < (int) drafts[s].tokens.size() && token_id == drafts[s].tokens[i_dft]) {
                            LOG_DBG("the sampled target token matches the %dth drafted token of sequence %d (%d, '%s') - accepted\n", i_dft, s, token_id, token_str.c_str());

                            s_keep = s;
                            accept = true;
                        } else {
                            drafts[s].active = false;
                        }
                    }
                }

                if (llama_vocab_is_eog(vocab_tgt, token_id)) {
                    has_eos = true;
                }
                ++n_predict;

                if (accept) {
                    ++n_accept;
                    ++n_past_tgt;
                    ++n_past_dft;
                    ++i_dft;
                    if (params.use_color) {
                        // Color token according to its origin sequence
                        LOG("\u001b[%dm%s\u001b[37m", (36 - s_keep % 6), token_str.c_str());
                    } else {
                        LOG("%s", token_str.c_str());
                    }
                    continue;
                } else {
                    LOG("%s", token_str.c_str());
                    break;
                }
            }
        }

        {
            LOG_DBG("the sampled target token (%d, '%s') did not match, or we ran out of drafted tokens\n", token_id, token_str.c_str());

            // TODO: simplify
            {
                LOG_DBG("keeping sequence %d, n_past_tgt = %d, n_past_dft = %d\n", s_keep, n_past_tgt, n_past_dft);

                llama_memory_seq_keep(mem_dft, s_keep);
                llama_memory_seq_cp  (mem_dft, s_keep, 0, -1, -1);
                llama_memory_seq_keep(mem_dft, 0);

                llama_memory_seq_rm  (mem_tgt, s_keep, n_past_tgt, -1);
                llama_memory_seq_keep(mem_tgt, s_keep);
                llama_memory_seq_cp  (mem_tgt, s_keep, 0, -1, -1);
                llama_memory_seq_keep(mem_tgt, 0);
            }

            for (int s = 0; s < n_seq_dft; ++s) {
                drafts[s].active = false;
                drafts[s].tokens.clear();
                drafts[s].i_batch_tgt.clear();
                drafts[s].dists.clear();
            }
            // note: will be erased after the speculation phase
            drafts[0].tokens.push_back(token_id);
            drafts[0].dists.push_back(std::vector<llama_token_data>());
            drafts[0].i_batch_tgt.push_back(0);

            batch_dft.clear();
            batch_dft.add(token_id, n_past_dft, 0, true);

            llama_memory_seq_rm(mem_dft, 0, n_past_dft, -1);
            // LOG_DBG("dft batch: %s\n", LOG_BATCH_TOSTR_PRETTY(ctx_dft, batch_dft).c_str());
            llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_dft.get());

            ++n_past_dft;
        }

        if ((params.n_predict >= 0 && n_predict > params.n_predict) || has_eos) {
            break;
        }

        if (drafts[0].smpl) {
            common_sampler_free(drafts[0].smpl);
        }
        drafts[0].smpl = common_sampler_clone(smpl);

        int n_seq_cur  = 1;
        int n_past_cur = n_past_dft;

        for (int s = 0; s < n_seq_dft; ++s) {
            drafts[s].active   = false;
            drafts[s].drafting = false;
        }
        drafts[0].active      = true;
        drafts[0].drafting    = true;
        drafts[0].i_batch_dft = 0;

        batch_tgt.clear();
        batch_tgt.add(drafts[0].tokens[0], n_past_tgt, 0, true);

        // sample n_draft tokens from the draft model using tree-based sampling
        for (int i = 0; i < n_draft; ++i) {
            batch_dft.clear();

            for (int s = 0; s < n_seq_dft; ++s) {
                drafts[s].skip = false;
            }

            for (int s = 0; s < n_seq_dft; ++s) {
                if (!drafts[s].drafting || drafts[s].skip) {
                    continue;
                }

                const llama_token sampled_token = common_sampler_sample(drafts[s].smpl, ctx_dft, drafts[s].i_batch_dft, true);

                const auto * cur_p = common_sampler_get_candidates(drafts[s].smpl, true);

                for (int k = 0; k < std::min(n_seq_dft + 3, (int) cur_p->size); ++k) {
                    LOG_DBG(" - draft candidate %3d for seq %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            k, s, i, cur_p->data[k].id, cur_p->data[k].p, common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                std::vector<int> sa(1, s);

                // attempt to split the branch if the probability is high enough
                for (int f = 1; f < 8; ++f) {
                    if (n_seq_cur < n_seq_dft && cur_p->data[f].p > p_draft_split) {
                        LOG_DBG("splitting seq %3d into %3d\n", s, n_seq_cur);

                        llama_memory_seq_rm(mem_dft,    n_seq_cur, -1, -1);
                        llama_memory_seq_cp(mem_dft, s, n_seq_cur, -1, -1);

                        // all previous tokens from this branch are now also part of the new branch
                        for (int t : drafts[s].i_batch_tgt) {
                            batch_tgt.add_seq(t, n_seq_cur);
                        }

                        // copy the draft state
                        drafts[n_seq_cur].active   = true;
                        drafts[n_seq_cur].drafting = true;
                        drafts[n_seq_cur].skip     = true;

                        drafts[n_seq_cur].tokens      = drafts[s].tokens;
                        drafts[n_seq_cur].dists       = drafts[s].dists;
                        drafts[n_seq_cur].i_batch_dft = drafts[s].i_batch_dft;
                        drafts[n_seq_cur].i_batch_tgt = drafts[s].i_batch_tgt;

                        if (drafts[n_seq_cur].smpl) {
                            common_sampler_free(drafts[n_seq_cur].smpl);
                        }
                        drafts[n_seq_cur].smpl = common_sampler_clone(drafts[s].smpl);

                        sa.push_back(n_seq_cur);

                        n_seq_cur++;
                    } else {
                        break;
                    }
                }

                // add drafted token for each sequence
                for (int is = 0; is < (int) sa.size(); ++is) {
                    const llama_token id = n_seq_dft == 1 ? sampled_token : cur_p->data[is].id;

                    const int s = sa[is];

                    common_sampler_accept(drafts[s].smpl, id, true);

                    drafts[s].tokens.push_back(id);
                    // save cur_p.data into drafts[s].dists
                    drafts[s].dists.push_back({cur_p->data, cur_p->data + cur_p->size});

                    // add unique drafted tokens to the target batch
                    drafts[s].i_batch_tgt.push_back(batch_tgt.size());

                    batch_tgt.add(id, n_past_tgt + i + 1, s, true);

                    // add the token to the batch for batched decoding with the draft model
                    drafts[s].i_batch_dft = batch_dft.size();

                    batch_dft.add(id, n_past_cur, s, true);

                    if (batch_tgt.size() > n_draft) {
                        drafts[s].drafting = false;
                    }
                }
            }

            // no sequence is drafting anymore
            if (batch_dft.size() == 0) {
                break;
            }

            // evaluate the drafted tokens on the draft model
            llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_dft.get());
            ++n_past_cur;
            ++n_drafted;

            if (batch_tgt.size() > n_draft) {
                break;
            }
        }

        // evaluate the target model on the drafted tokens
        {
            llama_memory_seq_keep(mem_tgt, 0);
            for (int s = 1; s < n_seq_dft; ++s) {
                llama_memory_seq_cp(mem_tgt, 0, s, -1, -1);
            }

            // LOG_DBG("target batch: %s\n", LOG_BATCH_TOSTR_PRETTY(ctx_tgt, batch_tgt).c_str());
            llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_tgt.get());
            ++n_past_tgt;
        }

        // the first token is always proposed by the target model before the speculation loop so we erase it here
        for (int s = 0; s < n_seq_dft; ++s) {
            if (!drafts[s].active) {
                continue;
            }

            drafts[s].tokens.erase(drafts[s].tokens.begin());
            drafts[s].dists.erase(drafts[s].dists.begin());
        }
    }

    auto t_dec_end = ggml_time_us();

    LOG("\n\n");

    LOG_INF("encoded %4d tokens in %8.3f seconds, speed: %8.3f t/s\n", n_input,   (t_enc_end - t_enc_start) / 1e6f, inp.size() / ((t_enc_end - t_enc_start) / 1e6f));
    LOG_INF("decoded %4d tokens in %8.3f seconds, speed: %8.3f t/s\n", n_predict, (t_dec_end - t_dec_start) / 1e6f, n_predict  / ((t_dec_end - t_dec_start) / 1e6f));

    LOG_INF("\n");
    LOG_INF("n_draft   = %d\n", n_draft);
    LOG_INF("n_predict = %d\n", n_predict);
    LOG_INF("n_drafted = %d\n", n_drafted);
    LOG_INF("n_accept  = %d\n", n_accept);
    LOG_INF("accept    = %.3f%%\n", 100.0f * n_accept / n_drafted);

    LOG_INF("\n");
    LOG_INF("draft:\n\n");
    // TODO: print sampling/grammar timings for all drafts
    llama_perf_context_print(ctx_dft);

    LOG_INF("\n");
    LOG_INF("target:\n\n");
    common_perf_print(ctx_tgt, smpl);

    common_sampler_free(smpl);
    for (int s = 0; s < n_seq_dft; ++s) {
        common_sampler_free(drafts[s].smpl);
    }


    llama_backend_free();

    LOG("\n\n");

    return 0;
}
