#include "llama.h"
#include "llama-context.h"
#include "llama-impl.h"
#include "llama-model.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

// Native ZAYA1.5 Diffusion + Rank-R Markov Draft Head runtime.
//
// Exact PyTorch forward (ZayaDiffusionDraftHeads):
//   base[v, i] = (h_i @ diff_output^T)[v]                     (diff_output: [n_embd, n_vocab])
//   e[r]       = diff_markov_w1[r, prev_id]                   (diff_markov_w1: [mr, n_vocab])
//   bias[v]    = sum_r e[r] * diff_markov_w2[v, r]            (diff_markov_w2: [n_vocab, mr])
//   logits[v]  = base[v, i] + bias[v]
//
// Performance design:
//   - w2 is transposed once at init into a persistent [mr, n_vocab] F16 tensor on backend_main.
//   - Base-logits graph (`diff_output @ h_in -> base_buf`) is cached by `n_hidden` and reused
//     across steps without rebuilding or reallocating buffers.
//   - Single-step Markov + GPU argmax (and optional GPU softmax max-prob for `p_min > 0`) graphs
//     are built and allocated ONCE at init using `ggml_get_rows(base_buf, col_in)`.
//   - Per drafted token, only 4 bytes (`tok_id`) or 8 bytes (`tok_id + p_top`) are copied D2H —
//     zero 1 MB logit downloads and zero CPU `std::exp()` loops.

struct zaya_cached_graph {
    std::vector<uint8_t>  gbuf;
    ggml_context        * gctx   = nullptr;
    ggml_cgraph         * gf     = nullptr;
    ggml_gallocr_t        galloc = nullptr;

    ggml_tensor         * h_in    = nullptr; // [n_embd, n_hidden] F32 (base / fast graph)
    ggml_tensor         * col_in  = nullptr; // [1] I32 (step graph)
    ggml_tensor         * tok_in  = nullptr; // [1] I32 (step / fast graph, optional)
    ggml_tensor         * argmax  = nullptr; // [1] I32 (step graph)
    ggml_tensor         * p_top   = nullptr; // [1, 1] F32 (step prob graph)
    ggml_tensor         * out_all = nullptr; // [n_draft] I32 (single-shot fast rollout graph)
    ggml_tensor         * p_all   = nullptr; // [n_draft - 1] F32 (single-shot fast prob rollout graph)

    int32_t               cached_n_hidden = 0;
    int32_t               cached_n_draft  = 0;
    bool                  direct_backend  = false;

    void reset() {
        if (galloc) {
            ggml_gallocr_free(galloc);
            galloc = nullptr;
        }
        if (gctx) {
            ggml_free(gctx);
            gctx = nullptr;
        }
        gf = nullptr;
        h_in = col_in = tok_in = argmax = p_top = out_all = p_all = nullptr;
        cached_n_hidden = 0;
        cached_n_draft  = 0;
        direct_backend = false;
    }

    ~zaya_cached_graph() {
        reset();
    }
};

struct llama_zaya_draft {
    const llama_model * model = nullptr;

    ggml_backend_t            backend_main = nullptr; // dedicated backend instance (avoids thrashing ctx_tgt's CUDA/HIP graph!)
    bool                      owns_main    = false;
    ggml_backend_t            backend_cpu  = nullptr; // non-owning (owned by ctx_tgt)
    ggml_backend_sched_t      sched        = nullptr; // fallback for split-device weights

    // Optional pre-transposed w2_T [mr, n_vocab] F16 for fast ggml_mul_mat(w2_T, e)
    ggml_context *            ctx_w2       = nullptr;
    ggml_backend_buffer_t     buf_w2       = nullptr;
    ggml_tensor *             w2_t         = nullptr;

    // Persistent base-logits buffer [n_vocab, max_n_hidden] on backend_main
    ggml_context *            ctx_base     = nullptr;
    ggml_backend_buffer_t     buf_base     = nullptr;
    ggml_tensor *             base_buf     = nullptr;
    int32_t                   max_n_hidden = 0;

    // Persistent pre-allocated compute graphs (zero per-token rebuilds/allocs;
    // base graph is cached per n_hidden; single-shot rollout graphs for both p_min<=0 (argmax-only)
    // and p_min>0 (fused argmax + top-1 softmax prob) are cached per (n_hidden, n_draft)).
    static constexpr size_t ZAYA_FAST_CACHE_MAX_ENTRIES = 8;

    std::unordered_map<int32_t, std::unique_ptr<zaya_cached_graph>>  gr_base_cache;
    std::vector<int32_t>                                             gr_base_order;
    std::unordered_map<uint64_t, std::unique_ptr<zaya_cached_graph>> gr_fast_cache;
    std::unordered_map<uint64_t, std::unique_ptr<zaya_cached_graph>> gr_fast_prob_cache;
    std::vector<uint64_t>                                            gr_fast_order;
    std::vector<uint64_t>                                            gr_fast_prob_order;
    zaya_cached_graph         gr_step_argmax;
    zaya_cached_graph         gr_step_prob;

    // Optional FR-Spec / VocabTrim vocabulary map: maps draft-local token [0, n_vocab) -> global token [0, n_vocab_full)
    ggml_context *                       ctx_vmap      = nullptr;
    ggml_backend_buffer_t                buf_vmap      = nullptr;
    ggml_tensor *                        vocab_map_f32 = nullptr; // [1, n_vocab] F32 on backend_main (exact for <= 2^24)
    std::vector<int32_t>                 vocab_map;
    std::unordered_map<int32_t, int32_t> global_to_local;
    bool                                 w1_trimmed    = false;
    int32_t                              w1_oov_idx    = 0;

    bool                      weights_on_main = false;
    bool                      is_cpu          = false;

    int64_t                   n_embd       = 0;
    int64_t                   n_vocab      = 0; // draft output vocab (V_draft <= n_vocab_full)
    int64_t                   n_vocab_full = 0; // full model target vocab
    int64_t                   markov_rank  = 0;
    uint32_t                  block_size   = 16;
    int32_t                   mask_token   = 4;
    float                     surv_min     = 0.0f; // SVIP cumulative chain-survival floor (LLAMA_ZAYA_DIFF_SURV_MIN)

    // Reusable scratch buffers for CPU shortlisted Markov rollout (zero per-step heap allocations)
    std::vector<std::pair<float, int32_t>> cpu_cand;
    std::vector<float>                     cpu_cand_logits;
    std::vector<float>                     cpu_e;
    std::vector<float>                     cpu_w_row;

    ~llama_zaya_draft() {
        if (sched) {
            ggml_backend_sched_reset(sched);
        }
        gr_fast_prob_cache.clear();
        gr_fast_prob_order.clear();
        gr_fast_cache.clear();
        gr_fast_order.clear();
        gr_step_prob.reset();
        gr_step_argmax.reset();
        gr_base_cache.clear();
        gr_base_order.clear();
        if (sched) {
            ggml_backend_sched_free(sched);
        }
        if (buf_vmap) {
            ggml_backend_buffer_free(buf_vmap);
        }
        if (ctx_vmap) {
            ggml_free(ctx_vmap);
        }
        if (buf_base) {
            ggml_backend_buffer_free(buf_base);
        }
        if (ctx_base) {
            ggml_free(ctx_base);
        }
        if (buf_w2) {
            ggml_backend_buffer_free(buf_w2);
        }
        if (ctx_w2) {
            ggml_free(ctx_w2);
        }
        if (owns_main && backend_main) {
            ggml_backend_free(backend_main);
        }
    }
};

static bool zaya_tensor_on_backend(const ggml_tensor * t, ggml_backend_t be) {
    if (!t || !t->buffer || !be) {
        return false;
    }
    ggml_backend_dev_t tdev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer));
    ggml_backend_dev_t bdev = ggml_backend_get_device(be);
    return tdev != nullptr && tdev == bdev;
}

static bool zaya_graph_all_supported(ggml_backend_t be, ggml_cgraph * gf) {
    const int n_nodes = ggml_graph_n_nodes(gf);
    for (int i = 0; i < n_nodes; ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (!ggml_backend_supports_op(be, node)) {
            return false;
        }
    }
    return true;
}

static bool zaya_draft_build_step_graph(llama_zaya_draft * d, zaya_cached_graph & gr, bool with_prob) {
    gr.reset();
    if (!d->base_buf) {
        return false;
    }
    const bool has_markov = (d->w2_t != nullptr && d->model->zaya_diff_markov_w1 != nullptr);

    gr.gbuf.resize(ggml_tensor_overhead() * 32 + ggml_graph_overhead());
    ggml_init_params gp{ gr.gbuf.size(), gr.gbuf.data(), true };
    gr.gctx = ggml_init(gp);
    if (!gr.gctx) {
        return false;
    }
    gr.gf = ggml_new_graph(gr.gctx);

    gr.col_in = ggml_new_tensor_1d(gr.gctx, GGML_TYPE_I32, 1);
    ggml_set_input(gr.col_in);

    ggml_tensor * base_col = ggml_get_rows(gr.gctx, d->base_buf, gr.col_in); // [n_vocab, 1] F32
    ggml_tensor * logits   = base_col;

    if (has_markov) {
        gr.tok_in = ggml_new_tensor_1d(gr.gctx, GGML_TYPE_I32, 1);
        ggml_set_input(gr.tok_in);
        ggml_tensor * e    = ggml_get_rows(gr.gctx, d->model->zaya_diff_markov_w1, gr.tok_in); // [mr, 1] F32
        ggml_tensor * bias = ggml_mul_mat(gr.gctx, d->w2_t, e);                                // [n_vocab, 1] F32
        // Put bias first so ggml-cuda fuses mul_mat_vec_q + add_bias into one kernel.
        logits = ggml_add(gr.gctx, bias, base_col);
    }

    gr.argmax = ggml_argmax(gr.gctx, logits); // [1] I32
    ggml_set_output(gr.argmax);
    ggml_build_forward_expand(gr.gf, gr.argmax);

    if (with_prob) {
        ggml_tensor * probs    = ggml_soft_max(gr.gctx, logits);                               // [n_vocab, 1] F32
        ggml_tensor * probs_2d = ggml_reshape_2d(gr.gctx, probs, 1, d->n_vocab);               // [1, n_vocab] F32
        gr.p_top = ggml_get_rows(gr.gctx, probs_2d, gr.argmax);                                // [1, 1] F32
        ggml_set_output(gr.p_top);
        ggml_build_forward_expand(gr.gf, gr.p_top);
    }

    const bool markov_on_main = !has_markov || zaya_tensor_on_backend(d->model->zaya_diff_markov_w1, d->backend_main);
    if (d->weights_on_main && markov_on_main && zaya_graph_all_supported(d->backend_main, gr.gf)) {
        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(d->backend_main);
        gr.galloc = ggml_gallocr_new(buft);
        if (gr.galloc && ggml_gallocr_alloc_graph(gr.galloc, gr.gf)) {
            gr.direct_backend = true;
            return true;
        }
        if (gr.galloc) {
            ggml_gallocr_free(gr.galloc);
            gr.galloc = nullptr;
        }
    }

    gr.direct_backend = false;
    return true;
}

static bool zaya_draft_ensure_base_buf(llama_zaya_draft * d, int32_t n_hidden) {
    if (d->base_buf && d->max_n_hidden >= n_hidden) {
        return true;
    }
    // Rebuilding base_buf invalidates cached graphs that reference base_buf
    if (d->sched) {
        ggml_backend_sched_reset(d->sched);
    }
    d->gr_step_prob.reset();
    d->gr_step_argmax.reset();
    d->gr_base_cache.clear();
    d->gr_base_order.clear();
    d->gr_fast_cache.clear();
    d->gr_fast_order.clear();
    d->gr_fast_prob_cache.clear();
    d->gr_fast_prob_order.clear();

    if (d->buf_base) {
        ggml_backend_buffer_free(d->buf_base);
        d->buf_base = nullptr;
    }
    if (d->ctx_base) {
        ggml_free(d->ctx_base);
        d->ctx_base = nullptr;
    }
    const size_t ctx_size = ggml_tensor_overhead() * 4;
    ggml_init_params ip{ ctx_size, nullptr, true };
    d->ctx_base = ggml_init(ip);
    if (!d->ctx_base) {
        return false;
    }
    d->base_buf = ggml_new_tensor_2d(d->ctx_base, GGML_TYPE_F32, d->n_vocab, n_hidden);
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(d->backend_main);
    d->buf_base = ggml_backend_alloc_ctx_tensors_from_buft(d->ctx_base, buft);
    if (!d->buf_base) {
        ggml_free(d->ctx_base);
        d->ctx_base = nullptr;
        d->base_buf = nullptr;
        return false;
    }
    d->max_n_hidden = n_hidden;

    // Pre-build persistent single-step graphs bound to the new base_buf; roll back base_buf on failure
    // so subsequent calls cannot observe a non-null base_buf paired with null step graphs.
    if (!zaya_draft_build_step_graph(d, d->gr_step_argmax, false) ||
        !zaya_draft_build_step_graph(d, d->gr_step_prob, true)) {
        d->gr_step_argmax.reset();
        d->gr_step_prob.reset();
        ggml_backend_buffer_free(d->buf_base);
        d->buf_base = nullptr;
        ggml_free(d->ctx_base);
        d->ctx_base = nullptr;
        d->base_buf = nullptr;
        d->max_n_hidden = 0;
        return false;
    }
    return true;
}

static zaya_cached_graph * zaya_draft_get_base_graph(llama_zaya_draft * d, int32_t n_hidden) {
    auto it = d->gr_base_cache.find(n_hidden);
    if (it != d->gr_base_cache.end() && it->second && it->second->gf) {
        return it->second.get();
    }
    auto store_base = [&](std::unique_ptr<zaya_cached_graph> g) -> zaya_cached_graph * {
        while (d->gr_base_order.size() >= llama_zaya_draft::ZAYA_FAST_CACHE_MAX_ENTRIES) {
            const int32_t victim = d->gr_base_order.front();
            d->gr_base_order.erase(d->gr_base_order.begin());
            auto vit = d->gr_base_cache.find(victim);
            if (vit != d->gr_base_cache.end()) {
                if (d->sched && vit->second && !vit->second->direct_backend) {
                    ggml_backend_sched_reset(d->sched);
                }
                d->gr_base_cache.erase(vit);
            }
        }
        zaya_cached_graph * ptr = g.get();
        d->gr_base_cache[n_hidden] = std::move(g);
        d->gr_base_order.push_back(n_hidden);
        return ptr;
    };
    auto gr = std::make_unique<zaya_cached_graph>();
    gr->gbuf.resize(ggml_tensor_overhead() * 16 + ggml_graph_overhead());
    ggml_init_params gp{ gr->gbuf.size(), gr->gbuf.data(), true };
    gr->gctx = ggml_init(gp);
    if (!gr->gctx) {
        return nullptr;
    }
    gr->gf = ggml_new_graph(gr->gctx);

    gr->h_in = ggml_new_tensor_2d(gr->gctx, GGML_TYPE_F32, d->n_embd, n_hidden);
    ggml_set_input(gr->h_in);
    ggml_tensor * base = ggml_mul_mat(gr->gctx, d->model->zaya_diff_output, gr->h_in);
    ggml_tensor * dst_view = ggml_view_2d(
            gr->gctx, d->base_buf, d->n_vocab, n_hidden, d->base_buf->nb[1], 0);
    ggml_tensor * cpy = ggml_cpy(gr->gctx, base, dst_view);
    ggml_build_forward_expand(gr->gf, cpy);

    if (d->weights_on_main && zaya_graph_all_supported(d->backend_main, gr->gf)) {
        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(d->backend_main);
        gr->galloc = ggml_gallocr_new(buft);
        if (gr->galloc && ggml_gallocr_alloc_graph(gr->galloc, gr->gf)) {
            gr->direct_backend = true;
            gr->cached_n_hidden = n_hidden;
            return store_base(std::move(gr));
        }
        if (gr->galloc) {
            ggml_gallocr_free(gr->galloc);
            gr->galloc = nullptr;
        }
    }

    gr->direct_backend = false;
    gr->cached_n_hidden = n_hidden;
    return store_base(std::move(gr));
}

static zaya_cached_graph * zaya_draft_get_fast_graph(
        llama_zaya_draft * d,
        int32_t                 n_hidden,
        int32_t                 eff_draft,
        bool                    with_prob) {
    const uint64_t key = ((uint64_t) (uint32_t) n_hidden << 32) | (uint32_t) eff_draft;
    auto & cache = with_prob ? d->gr_fast_prob_cache : d->gr_fast_cache;
    auto & order = with_prob ? d->gr_fast_prob_order : d->gr_fast_order;
    auto it = cache.find(key);
    if (it != cache.end() && it->second && it->second->gf) {
        return it->second.get();
    }

    const bool has_markov = (d->w2_t != nullptr && d->model->zaya_diff_markov_w1 != nullptr);
    if (has_markov && !d->vocab_map.empty() && !d->w1_trimmed && !d->vocab_map_f32) {
        return nullptr;
    }
    const bool map_prev_on_dev = (has_markov && d->vocab_map_f32 != nullptr && !d->w1_trimmed);
    const size_t n_nodes_est = (size_t) (16 + eff_draft * (with_prob ? 18 : 12));

    auto gr = std::make_unique<zaya_cached_graph>();
    gr->gbuf.resize(ggml_tensor_overhead() * (n_nodes_est + 16) + ggml_graph_overhead_custom(n_nodes_est + 16, false));
    ggml_init_params gp{ gr->gbuf.size(), gr->gbuf.data(), true };
    gr->gctx = ggml_init(gp);
    if (!gr->gctx) {
        return nullptr;
    }
    gr->gf = ggml_new_graph_custom(gr->gctx, n_nodes_est + 16, false);

    gr->h_in = ggml_new_tensor_2d(gr->gctx, GGML_TYPE_F32, d->n_embd, n_hidden);
    ggml_set_input(gr->h_in);
    ggml_tensor * base = ggml_mul_mat(gr->gctx, d->model->zaya_diff_output, gr->h_in); // [n_vocab, n_hidden]

    ggml_tensor * prev_tok = nullptr;
    if (has_markov) {
        gr->tok_in = ggml_new_tensor_1d(gr->gctx, GGML_TYPE_I32, 1);
        ggml_set_input(gr->tok_in);
        prev_tok = gr->tok_in;
    }

    ggml_tensor * out_cat  = nullptr;
    ggml_tensor * prob_cat = nullptr;
    for (int32_t i = 0; i < eff_draft; ++i) {
        const int32_t col = std::min(i, n_hidden - 1);
        ggml_tensor * base_i = ggml_view_2d(
                gr->gctx, base, d->n_vocab, 1, base->nb[1], (size_t) col * base->nb[1]);
        ggml_tensor * logits = base_i;
        if (has_markov) {
            ggml_tensor * e    = ggml_get_rows(gr->gctx, d->model->zaya_diff_markov_w1, prev_tok); // [mr, 1]
            ggml_tensor * bias = ggml_mul_mat(gr->gctx, d->w2_t, e);                               // [n_vocab, 1]
            // Put bias first so ggml-cuda fuses mul_mat_vec_q + add_bias into one kernel.
            logits = ggml_add(gr->gctx, bias, base_i);
        }
        ggml_tensor * tok_i = ggml_argmax(gr->gctx, logits); // [1] I32
        ggml_build_forward_expand(gr->gf, tok_i);
        out_cat  = out_cat ? ggml_concat(gr->gctx, out_cat, tok_i, 0) : tok_i;

        // Fused on-device top-1 softmax probability check (no 262K logit D2H copy or CPU exp loop).
        if (with_prob && i > 0) {
            ggml_tensor * probs_i  = ggml_soft_max(gr->gctx, logits);                  // [n_vocab, 1] F32
            ggml_tensor * probs_2d = ggml_reshape_2d(gr->gctx, probs_i, 1, d->n_vocab); // [1, n_vocab] F32
            ggml_tensor * p_i_2d   = ggml_get_rows(gr->gctx, probs_2d, tok_i);         // [1, 1] F32
            ggml_tensor * p_i      = ggml_reshape_1d(gr->gctx, p_i_2d, 1);             // [1] F32
            prob_cat = prob_cat ? ggml_concat(gr->gctx, prob_cat, p_i, 0) : p_i;
        }

        if (map_prev_on_dev && i + 1 < eff_draft) {
            // Map draft-local token id [0, V_draft) -> global token id [0, n_vocab_full) for full-vocab w1 lookup
            ggml_tensor * mapped_2d = ggml_get_rows(gr->gctx, d->vocab_map_f32, tok_i); // [1, 1] F32
            prev_tok = ggml_cast(gr->gctx, ggml_reshape_1d(gr->gctx, mapped_2d, 1), GGML_TYPE_I32);
        } else {
            prev_tok = tok_i;
        }
    }

    gr->out_all = out_cat;
    ggml_set_output(gr->out_all);
    ggml_build_forward_expand(gr->gf, gr->out_all);

    if (prob_cat) {
        gr->p_all = prob_cat;
        ggml_set_output(gr->p_all);
        ggml_build_forward_expand(gr->gf, gr->p_all);
    }

    auto insert_cache = [&](std::unique_ptr<zaya_cached_graph> entry) -> zaya_cached_graph * {
        while (cache.size() >= llama_zaya_draft::ZAYA_FAST_CACHE_MAX_ENTRIES) {
            if (!order.empty()) {
                const uint64_t oldest = order.front();
                order.erase(order.begin());
                auto old_it = cache.find(oldest);
                if (old_it != cache.end()) {
                    if (old_it->second && !old_it->second->direct_backend && d->sched) {
                        ggml_backend_sched_reset(d->sched);
                    }
                    cache.erase(old_it);
                }
            } else {
                if (d->sched) {
                    ggml_backend_sched_reset(d->sched);
                }
                cache.clear();
                break;
            }
        }
        zaya_cached_graph * ptr = entry.get();
        cache[key] = std::move(entry);
        order.push_back(key);
        return ptr;
    };

    const bool markov_on_main = !has_markov || zaya_tensor_on_backend(d->model->zaya_diff_markov_w1, d->backend_main);
    if (d->weights_on_main && markov_on_main && zaya_graph_all_supported(d->backend_main, gr->gf)) {
        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(d->backend_main);
        gr->galloc = ggml_gallocr_new(buft);
        if (gr->galloc && ggml_gallocr_alloc_graph(gr->galloc, gr->gf)) {
            gr->direct_backend  = true;
            gr->cached_n_hidden = n_hidden;
            gr->cached_n_draft  = eff_draft;
            return insert_cache(std::move(gr));
        }
        if (gr->galloc) {
            ggml_gallocr_free(gr->galloc);
            gr->galloc = nullptr;
        }
    }

    gr->direct_backend  = false;
    gr->cached_n_hidden = n_hidden;
    gr->cached_n_draft  = eff_draft;
    return insert_cache(std::move(gr));
}

static bool zaya_draft_build_w2_t(llama_zaya_draft * d) {
    ggml_tensor * w2 = d->model->zaya_diff_markov_w2;
    if (!w2 || !d->model->zaya_diff_markov_w1) {
        return true; // Markov head is optional; diff_output alone still works
    }
    const int64_t n_vocab = w2->ne[0];
    const int64_t mr      = w2->ne[1];
    if (n_vocab != d->n_vocab || mr <= 0) {
        LLAMA_LOG_WARN("%s: unexpected diff_markov_w2 shape [%lld, %lld] (expected [%lld, mr])\n",
                __func__, (long long) n_vocab, (long long) mr, (long long) d->n_vocab);
        return false;
    }

    const size_t ctx_size = ggml_tensor_overhead() * 4;
    ggml_init_params ip{ ctx_size, nullptr, true };
    d->ctx_w2 = ggml_init(ip);
    if (!d->ctx_w2) {
        return false;
    }
    const ggml_type w2_t_type = (mr % 32 == 0) ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
    d->w2_t = ggml_new_tensor_2d(d->ctx_w2, w2_t_type, mr, n_vocab);
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(d->backend_main);
    d->buf_w2 = ggml_backend_alloc_ctx_tensors_from_buft(d->ctx_w2, buft);
    if (!d->buf_w2) {
        return false;
    }

    // One-time transpose: w2 [n_vocab, mr] -> w2_t [mr, n_vocab] Q8_0 (or F16).
    // Quantized w2 (e.g. Q8_0 from --dense-q8) is dequantized on host once at init so it works
    // identically across CUDA/Vulkan/Metal/CPU without relying on quantized GGML_OP_CAST support.
    if (ggml_is_quantized(w2->type)) {
        const auto * traits = ggml_get_type_traits(w2->type);
        if (!traits || !traits->to_float) {
            return false;
        }
        std::vector<uint8_t> raw(ggml_nbytes(w2));
        ggml_backend_tensor_get(w2, raw.data(), 0, raw.size());
        const size_t n_el = (size_t) n_vocab * (size_t) mr;
        std::vector<float> w2_f32(n_el);
        traits->to_float(raw.data(), w2_f32.data(), (int64_t) n_el);
        if (w2_t_type == GGML_TYPE_Q8_0) {
            std::vector<float> w2_t_f32(n_el);
            for (int64_t r = 0; r < mr; ++r) {
                const float * src_row = w2_f32.data() + (size_t) r * (size_t) n_vocab;
                for (int64_t v = 0; v < n_vocab; ++v) {
                    w2_t_f32[(size_t) v * (size_t) mr + (size_t) r] = src_row[v];
                }
            }
            std::vector<uint8_t> qbuf(ggml_nbytes(d->w2_t));
            ggml_quantize_chunk(GGML_TYPE_Q8_0, w2_t_f32.data(), qbuf.data(), 0, n_vocab, mr, nullptr);
            ggml_backend_tensor_set(d->w2_t, qbuf.data(), 0, qbuf.size());
        } else {
            std::vector<ggml_fp16_t> w2_t_f16(n_el);
            for (int64_t r = 0; r < mr; ++r) {
                const float * src_row = w2_f32.data() + (size_t) r * (size_t) n_vocab;
                for (int64_t v = 0; v < n_vocab; ++v) {
                    w2_t_f16[(size_t) v * (size_t) mr + (size_t) r] = ggml_fp32_to_fp16(src_row[v]);
                }
            }
            ggml_backend_tensor_set(d->w2_t, w2_t_f16.data(), 0, w2_t_f16.size() * sizeof(ggml_fp16_t));
        }
        d->markov_rank = mr;
        return true;
    }

    // One-time graph: w2 [n_vocab, mr] -> F32 -> transpose [mr, n_vocab] -> F16 -> copy into w2_t
    std::vector<uint8_t> gbuf(ggml_tensor_overhead() * 16 + ggml_graph_overhead());
    ggml_init_params gp{ gbuf.size(), gbuf.data(), true };
    ggml_context * gctx = ggml_init(gp);
    ggml_cgraph * gf = ggml_new_graph(gctx);

    ggml_tensor * w2_f32 = w2->type == GGML_TYPE_F32 ? w2 : ggml_cast(gctx, w2, GGML_TYPE_F32);
    ggml_tensor * w2_tr  = ggml_cont(gctx, ggml_transpose(gctx, w2_f32));
    ggml_tensor * cpy    = ggml_cpy(gctx, w2_tr, d->w2_t);
    ggml_build_forward_expand(gf, cpy);

    ggml_backend_sched_reset(d->sched);
    if (!ggml_backend_sched_alloc_graph(d->sched, gf)) {
        ggml_backend_sched_reset(d->sched);
        ggml_free(gctx);
        return false;
    }
    const ggml_status st = ggml_backend_sched_graph_compute(d->sched, gf);
    ggml_backend_sched_synchronize(d->sched);
    ggml_backend_sched_reset(d->sched);
    ggml_free(gctx);
    if (st != GGML_STATUS_SUCCESS) {
        return false;
    }
    d->markov_rank = mr;
    return true;
}

extern "C" {

bool llama_model_has_zaya_diff_heads(const struct llama_model * model) {
    return model != nullptr &&
           (model->arch == LLM_ARCH_ZAYA || model->arch == LLM_ARCH_ZAYA1) &&
           model->zaya_diff_output != nullptr;
}

uint32_t llama_model_zaya_diff_block_size(const struct llama_model * model) {
    if (!model) {
        return 0;
    }
    return model->hparams.zaya_diff_block_size > 0 ? model->hparams.zaya_diff_block_size : 16;
}

int32_t llama_model_zaya_diff_mask_token(const struct llama_model * model) {
    if (!model) {
        return -1;
    }
    return (int32_t) model->hparams.zaya_diff_mask_token;
}

struct llama_zaya_draft * llama_zaya_draft_init(struct llama_context * ctx_tgt) {
    if (!ctx_tgt) {
        return nullptr;
    }
    const llama_model & model = ctx_tgt->get_model();
    if (!llama_model_has_zaya_diff_heads(&model)) {
        return nullptr;
    }

    auto d = std::make_unique<llama_zaya_draft>();
    d->model        = &model;
    d->n_embd       = model.zaya_diff_output->ne[0];
    d->n_vocab      = model.zaya_diff_output->ne[1];
    d->n_vocab_full = model.vocab.n_tokens() > 0 ? (int64_t) model.vocab.n_tokens() : d->n_vocab;
    d->block_size   = llama_model_zaya_diff_block_size(&model);
    d->mask_token   = llama_model_zaya_diff_mask_token(&model);
    if (const char * es = std::getenv("LLAMA_ZAYA_DIFF_SURV_MIN")) {
        if (es[0] != '\0') {
            d->surv_min = std::clamp(std::strtof(es, nullptr), 0.0f, 1.0f);
        }
    }

    // Create a dedicated backend instance on diff_output's device so draft-head compute
    // never invalidates or thrashes ctx_tgt's captured CUDA/HIP graph.
    d->backend_cpu = ctx_tgt->get_backend_cpu();
    ggml_backend_t main_be = nullptr;
    bool owns_main = false;
    if (model.zaya_diff_output->buffer) {
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(
                ggml_backend_buffer_get_type(model.zaya_diff_output->buffer));
        if (dev && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            main_be = ggml_backend_dev_init(dev, nullptr);
            if (main_be) {
                owns_main = true;
            }
        }
        if (!main_be && dev) {
            main_be = ctx_tgt->backend_of_device(dev);
        }
    }
    if (!main_be) {
        main_be = d->backend_cpu;
    }
    d->backend_main    = main_be;
    d->owns_main       = owns_main;
    d->weights_on_main = zaya_tensor_on_backend(model.zaya_diff_output, d->backend_main);
    d->is_cpu          = (d->backend_main == nullptr || ggml_backend_is_cpu(d->backend_main));

    std::vector<ggml_backend_t> backends;
    backends.push_back(d->backend_main);
    if (d->backend_cpu && d->backend_cpu != d->backend_main) {
        backends.push_back(d->backend_cpu);
    }
    d->sched = ggml_backend_sched_new(backends.data(), nullptr, (int) backends.size(), 1024, false, true);
    if (!d->sched) {
        return nullptr;
    }

    if (!zaya_draft_build_w2_t(d.get())) {
        LLAMA_LOG_WARN("%s: failed to prepare diff_markov_w2 transpose; falling back to diff_output only\n", __func__);
        if (d->buf_w2) { ggml_backend_buffer_free(d->buf_w2); d->buf_w2 = nullptr; }
        if (d->ctx_w2) { ggml_free(d->ctx_w2); d->ctx_w2 = nullptr; }
        d->w2_t = nullptr;
        d->markov_rank = 0;
    }

    // Optional FR-Spec / VocabTrim diff_vocab_map setup
    if (model.zaya_diff_vocab_map && model.zaya_diff_vocab_map->ne[0] == d->n_vocab &&
        model.zaya_diff_vocab_map->type == GGML_TYPE_I32) {
        d->vocab_map.resize((size_t) d->n_vocab);
        ggml_backend_tensor_get(model.zaya_diff_vocab_map, d->vocab_map.data(), 0, (size_t) d->n_vocab * sizeof(int32_t));
        d->global_to_local.reserve((size_t) d->n_vocab);
        std::vector<float> vmap_f32((size_t) d->n_vocab);
        for (int64_t i = 0; i < d->n_vocab; ++i) {
            const int32_t gid = std::clamp<int32_t>(d->vocab_map[(size_t) i], 0, (int32_t) d->n_vocab_full - 1);
            d->vocab_map[(size_t) i] = gid;
            d->global_to_local.emplace(gid, (int32_t) i);
            vmap_f32[(size_t) i] = (float) gid;
        }
        d->w1_trimmed = (model.zaya_diff_markov_w1 != nullptr && model.zaya_diff_markov_w1->ne[1] == d->n_vocab &&
                         d->n_vocab < d->n_vocab_full);
        if (d->w1_trimmed) {
            auto it_mask = d->global_to_local.find(d->mask_token);
            d->w1_oov_idx = (it_mask != d->global_to_local.end()) ? it_mask->second : 0;
        }
        if (!d->w1_trimmed && d->w2_t != nullptr && model.zaya_diff_markov_w1 != nullptr) {
            const size_t vctx_size = ggml_tensor_overhead() * 4;
            ggml_init_params vip{ vctx_size, nullptr, true };
            d->ctx_vmap = ggml_init(vip);
            if (d->ctx_vmap) {
                d->vocab_map_f32 = ggml_new_tensor_2d(d->ctx_vmap, GGML_TYPE_F32, 1, d->n_vocab);
                ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(d->backend_main);
                d->buf_vmap = ggml_backend_alloc_ctx_tensors_from_buft(d->ctx_vmap, buft);
                if (d->buf_vmap) {
                    ggml_backend_tensor_set(d->vocab_map_f32, vmap_f32.data(), 0, vmap_f32.size() * sizeof(float));
                } else {
                    ggml_free(d->ctx_vmap);
                    d->ctx_vmap = nullptr;
                    d->vocab_map_f32 = nullptr;
                }
            }
        }
    }

    if (!zaya_draft_ensure_base_buf(d.get(), (int32_t) std::max<uint32_t>(1, d->block_size))) {
        return nullptr;
    }

    LLAMA_LOG_INFO("%s: ZAYA1.5 diffusion draft heads ready (n_embd=%lld, n_vocab=%lld/%lld, markov_rank=%lld, block_size=%u, mask_token=%d, surv_min=%.3f, backend=%s, direct=%d)\n",
            __func__, (long long) d->n_embd, (long long) d->n_vocab, (long long) d->n_vocab_full, (long long) d->markov_rank,
            d->block_size, d->mask_token, d->surv_min, ggml_backend_name(d->backend_main),
            d->gr_step_argmax.direct_backend ? 1 : 0);

    return d.release();
}

void llama_zaya_draft_free(struct llama_zaya_draft * draft) {
    delete draft;
}

bool llama_zaya_draft_is_cpu(const struct llama_zaya_draft * draft) {
    return draft != nullptr && draft->is_cpu;
}

static int32_t zaya_draft_cpu_shortlist_k() {
    static const int32_t k = []() -> int32_t {
        const char * env = std::getenv("LLAMA_ZAYA_DIFF_CPU_SHORTLIST");
        if (!env || !env[0]) {
            return 1024;
        }
        char * end = nullptr;
        const long v = std::strtol(env, &end, 10);
        if (end == env || *end != '\0' || v < 0) {
            return 1024;
        }
        return (int32_t) std::min<long>(v, 65536);
    }();
    return k;
}

static bool zaya_draft_read_row_f32(const ggml_tensor * t, int64_t row, float * dst, int64_t n) {
    const char * src = (const char *) t->data + (size_t) row * t->nb[1];
    if (t->type == GGML_TYPE_F32) {
        std::memcpy(dst, src, (size_t) n * sizeof(float));
        return true;
    }
    const auto * traits = ggml_get_type_traits(t->type);
    if (!traits || !traits->to_float) {
        return false;
    }
    traits->to_float(src, dst, n);
    return true;
}

static int32_t zaya_draft_cpu_rollout(
        llama_zaya_draft * draft,
        const float      * hidden,
        int32_t            n_hidden,
        llama_token        id_last,
        int32_t            eff_draft,
        float              p_min,
        int32_t            shortlist_k,
        llama_token      * out_tokens) {
    const int64_t n_embd     = draft->n_embd;
    const int64_t n_vocab    = draft->n_vocab;
    if (n_vocab <= 0) {
        return 0;
    }
    const int64_t w1_vocab   = (draft->model->zaya_diff_markov_w1 != nullptr)
            ? draft->model->zaya_diff_markov_w1->ne[1] : n_vocab;
    const bool    has_vmap   = !draft->vocab_map.empty();
    const bool    has_markov = (draft->w2_t != nullptr && draft->model->zaya_diff_markov_w1 != nullptr);
    const float   surv_min   = draft->surv_min;
    const bool    need_probs = (p_min > 0.0f || surv_min > 0.0f);

    auto to_w1_idx = [&](int32_t global_tok) -> int32_t {
        if (draft->w1_trimmed && has_vmap) {
            auto it = draft->global_to_local.find(global_tok);
            return (it != draft->global_to_local.end()) ? it->second : draft->w1_oov_idx;
        }
        return std::clamp<int32_t>(global_tok, 0, (int32_t) w1_vocab - 1);
    };
    auto to_global_tok = [&](int32_t local_tok) -> llama_token {
        const int32_t idx = std::clamp<int32_t>(local_tok, 0, (int32_t) n_vocab - 1);
        return (llama_token) (has_vmap ? draft->vocab_map[(size_t) idx] : idx);
    };

    const ggml_tensor * w1   = has_markov ? draft->model->zaya_diff_markov_w1 : nullptr;
    const ggml_tensor * w2_t = has_markov ? draft->w2_t : nullptr;
    const int64_t       mr   = draft->markov_rank;

    if (has_markov) {
        const auto * w1_tr = ggml_get_type_traits(w1->type);
        const auto * w2_tr = ggml_get_type_traits(w2_t->type);
        const bool w1_ok = w1->data != nullptr && w1->buffer != nullptr &&
                           ggml_backend_buffer_is_host(w1->buffer) &&
                           w1->ne[0] == mr && w1->ne[1] == w1_vocab &&
                           (w1->type == GGML_TYPE_F32 || (w1_tr && w1_tr->to_float));
        const bool w2_ok = w2_t->data != nullptr && w2_t->buffer != nullptr &&
                           ggml_backend_buffer_is_host(w2_t->buffer) &&
                           w2_t->ne[0] == mr && w2_t->ne[1] == n_vocab &&
                           (w2_t->type == GGML_TYPE_F32 || (w2_tr && w2_tr->to_float));
        if (!w1_ok || !w2_ok) {
            return -1;
        }
    }

    if (!zaya_draft_ensure_base_buf(draft, n_hidden)) {
        return -1;
    }
    if (!draft->base_buf || !draft->base_buf->data || !draft->base_buf->buffer ||
        !ggml_backend_buffer_is_host(draft->base_buf->buffer)) {
        return -1;
    }

    zaya_cached_graph * gb_ptr = zaya_draft_get_base_graph(draft, n_hidden);
    if (!gb_ptr) {
        return -1;
    }
    {
        auto & gb = *gb_ptr;
        if (!gb.direct_backend) {
            ggml_backend_sched_reset(draft->sched);
            if (!ggml_backend_sched_alloc_graph(draft->sched, gb.gf)) {
                return -1;
            }
        }
        ggml_backend_tensor_set(gb.h_in, hidden, 0, (size_t) n_embd * (size_t) n_hidden * sizeof(float));
        const ggml_status st = gb.direct_backend
            ? ggml_backend_graph_compute(draft->backend_main, gb.gf)
            : ggml_backend_sched_graph_compute(draft->sched, gb.gf);
        if (st != GGML_STATUS_SUCCESS) {
            return -1;
        }
    }

    const int32_t cand_limit = (int32_t) std::min<int64_t>((int64_t) shortlist_k, n_vocab);
    if (has_markov) {
        draft->cpu_e.resize((size_t) mr);
        draft->cpu_w_row.resize((size_t) mr);
    }

    auto & cand        = draft->cpu_cand;
    auto & cand_logits = draft->cpu_cand_logits;
    const auto cand_better = [](const std::pair<float, int32_t> & a, const std::pair<float, int32_t> & b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    };

    int32_t cached_col = -1;
    int32_t n_out      = 0;
    int32_t prev       = to_w1_idx(id_last);
    float   cum_surv   = 1.0f;

    for (int32_t i = 0; i < eff_draft; ++i) {
        const int32_t col = std::min(i, n_hidden - 1);
        const float * base_col = (const float *) ((const char *) draft->base_buf->data + (size_t) col * draft->base_buf->nb[1]);

        if (!has_markov) {
            int32_t best_v = 0;
            float   best_l = base_col[0];
            for (int32_t v = 1; v < (int32_t) n_vocab; ++v) {
                if (base_col[v] > best_l) {
                    best_l = base_col[v];
                    best_v = v;
                }
            }
            if (need_probs && i > 0) {
                const float thresh = best_l - 20.0f;
                float sum_exp = 0.0f;
                for (int32_t v = 0; v < (int32_t) n_vocab; ++v) {
                    if (base_col[v] > thresh) {
                        sum_exp += std::exp(base_col[v] - best_l);
                    }
                }
                const float p_top = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
                cum_surv *= p_top;
                if ((p_min > 0.0f && p_top < p_min) || (surv_min > 0.0f && cum_surv < surv_min)) {
                    break;
                }
            }
            const llama_token global_tok = to_global_tok(best_v);
            out_tokens[n_out++] = global_tok;
            prev = to_w1_idx(global_tok);
            continue;
        }

        if (col != cached_col) {
            float max_b = -std::numeric_limits<float>::infinity();
            for (int32_t v = 0; v < (int32_t) n_vocab; ++v) {
                if (base_col[v] > max_b) {
                    max_b = base_col[v];
                }
            }
            cand.clear();
            const float margins[2] = { 10.0f, 20.0f };
            for (float margin : margins) {
                cand.clear();
                const float cutoff = max_b - margin;
                for (int32_t v = 0; v < (int32_t) n_vocab; ++v) {
                    if (base_col[v] >= cutoff) {
                        cand.emplace_back(base_col[v], v);
                    }
                }
                if ((int32_t) cand.size() >= cand_limit) {
                    break;
                }
            }
            if ((int32_t) cand.size() < cand_limit) {
                cand.clear();
                cand.reserve((size_t) n_vocab);
                for (int32_t v = 0; v < (int32_t) n_vocab; ++v) {
                    cand.emplace_back(base_col[v], v);
                }
            }
            if ((int32_t) cand.size() > cand_limit) {
                std::nth_element(cand.begin(), cand.begin() + cand_limit, cand.end(), cand_better);
                cand.resize((size_t) cand_limit);
            }
            cached_col = col;
        }

        if (!zaya_draft_read_row_f32(w1, prev, draft->cpu_e.data(), mr)) {
            return -1;
        }

        const size_t n_cand = cand.size();
        if (n_cand == 0) {
            break;
        }
        cand_logits.resize(n_cand);

        const float * e_ptr  = draft->cpu_e.data();
        float       * wr_ptr = draft->cpu_w_row.data();
        const bool    w2_f32 = (w2_t->type == GGML_TYPE_F32);
        const auto    w2_to_float = w2_f32 ? nullptr : ggml_get_type_traits(w2_t->type)->to_float;

        int32_t best_v = cand[0].second;
        float   best_l = -std::numeric_limits<float>::infinity();

        for (size_t c = 0; c < n_cand; ++c) {
            const int32_t v    = cand[c].second;
            const char  * rowp = (const char *) w2_t->data + (size_t) v * w2_t->nb[1];
            const float * wp   = nullptr;
            if (w2_f32) {
                wp = (const float *) rowp;
            } else {
                w2_to_float(rowp, wr_ptr, mr);
                wp = wr_ptr;
            }
            float dot = 0.0f;
            for (int64_t r = 0; r < mr; ++r) {
                dot += e_ptr[r] * wp[r];
            }
            const float logit = cand[c].first + dot;
            cand_logits[c] = logit;
            if (logit > best_l || (logit == best_l && v < best_v)) {
                best_l = logit;
                best_v = v;
            }
        }

        if (need_probs && i > 0) {
            const float thresh = best_l - 20.0f;
            float sum_exp = 0.0f;
            for (size_t c = 0; c < n_cand; ++c) {
                if (cand_logits[c] > thresh) {
                    sum_exp += std::exp(cand_logits[c] - best_l);
                }
            }
            const float p_top = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
            cum_surv *= p_top;
            if ((p_min > 0.0f && p_top < p_min) || (surv_min > 0.0f && cum_surv < surv_min)) {
                break;
            }
        }

        const llama_token global_tok = to_global_tok(best_v);
        out_tokens[n_out++] = global_tok;
        prev = to_w1_idx(global_tok);
    }

    return n_out;
}

int32_t llama_zaya_draft_step(
        struct llama_zaya_draft * draft,
        const float                  * hidden,
        int32_t                        n_hidden,
        llama_token               id_last,
        int32_t                        n_draft,
        float                          p_min,
        llama_token             * out_tokens) {
    if (!draft || !hidden || !out_tokens || n_hidden <= 0 || n_draft <= 0) {
        return 0;
    }
    const int64_t n_embd     = draft->n_embd;
    const int64_t n_vocab    = draft->n_vocab;
    if (n_vocab <= 0) {
        return 0;
    }
    const int64_t w1_vocab   = (draft->model->zaya_diff_markov_w1 != nullptr)
            ? draft->model->zaya_diff_markov_w1->ne[1] : n_vocab;
    const bool    has_vmap   = !draft->vocab_map.empty();
    const bool    has_markov = (draft->w2_t != nullptr && draft->model->zaya_diff_markov_w1 != nullptr);
    const float   surv_min   = draft->surv_min;
    const bool    need_probs = (p_min > 0.0f || surv_min > 0.0f);
    const int32_t eff_draft  = (!has_markov && n_hidden == 1) ? 1 : n_draft;

    auto to_w1_idx = [&](int32_t global_tok) -> int32_t {
        if (draft->w1_trimmed && has_vmap) {
            auto it = draft->global_to_local.find(global_tok);
            return (it != draft->global_to_local.end()) ? it->second : draft->w1_oov_idx;
        }
        return std::clamp<int32_t>(global_tok, 0, (int32_t) w1_vocab - 1);
    };
    auto to_global_tok = [&](int32_t local_tok) -> llama_token {
        const int32_t idx = std::clamp<int32_t>(local_tok, 0, (int32_t) n_vocab - 1);
        return (llama_token) (has_vmap ? draft->vocab_map[(size_t) idx] : idx);
    };

    // On CPU, scanning the full 262K-row w2_t (71 MB) and full-vocab softmax on every draft token
    // costs >1 GB of DRAM bandwidth per step. Evaluate Markov bias + softmax over the top-K base
    // candidates in L2 cache instead (~250x less memory traffic; set LLAMA_ZAYA_DIFF_CPU_SHORTLIST=0
    // for exact full-vocab evaluation).
    if (draft->is_cpu) {
        const int32_t shortlist_k = zaya_draft_cpu_shortlist_k();
        if (shortlist_k > 0) {
            const int32_t n_cpu = zaya_draft_cpu_rollout(
                    draft, hidden, n_hidden, id_last, eff_draft, p_min, shortlist_k, out_tokens);
            if (n_cpu >= 0) {
                return n_cpu;
            }
        }
    }

    // Single-shot GPU fast path (for both p_min <= 0 argmax-only AND p_min/surv_min > 0 fused argmax + top-1 prob):
    // runs diff_output @ hidden + all eff_draft Markov steps in ONE persistent GPU graph on our
    // dedicated backend_main with zero inter-step host syncs, zero base_buf copy, zero 262K logit D2H copy.
    {
        const bool with_prob_graph = (need_probs && eff_draft > 1);
        zaya_cached_graph * gf_ptr = zaya_draft_get_fast_graph(draft, n_hidden, eff_draft, with_prob_graph);
        if (gf_ptr) {
            auto & gf = *gf_ptr;
            bool alloc_ok = gf.direct_backend;
            if (!alloc_ok) {
                ggml_backend_sched_reset(draft->sched);
                alloc_ok = ggml_backend_sched_alloc_graph(draft->sched, gf.gf);
            }
            if (alloc_ok) {
                ggml_backend_tensor_set(gf.h_in, hidden, 0, (size_t) n_embd * (size_t) n_hidden * sizeof(float));
                if (gf.tok_in) {
                    const int32_t prev0 = to_w1_idx(id_last);
                    ggml_backend_tensor_set(gf.tok_in, &prev0, 0, sizeof(int32_t));
                }

                const ggml_status st = gf.direct_backend
                    ? ggml_backend_graph_compute(draft->backend_main, gf.gf)
                    : ggml_backend_sched_graph_compute(draft->sched, gf.gf);
                if (st == GGML_STATUS_SUCCESS) {
                    std::vector<int32_t> raw_out((size_t) eff_draft, 0);
                    ggml_backend_tensor_get(gf.out_all, raw_out.data(), 0, (size_t) eff_draft * sizeof(int32_t));

                    std::vector<float> raw_probs;
                    if (with_prob_graph && gf.p_all) {
                        raw_probs.resize((size_t) (eff_draft - 1), 0.0f);
                        ggml_backend_tensor_get(gf.p_all, raw_probs.data(), 0, raw_probs.size() * sizeof(float));
                    }

                    int32_t n_out = 0;
                    float cum_surv = 1.0f;
                    for (int32_t i = 0; i < eff_draft; ++i) {
                        if (with_prob_graph && i > 0 && !raw_probs.empty()) {
                            const float p_step = raw_probs[(size_t) (i - 1)];
                            cum_surv *= p_step;
                            if ((p_min > 0.0f && p_step < p_min) || (surv_min > 0.0f && cum_surv < surv_min)) {
                                break;
                            }
                        }
                        out_tokens[n_out++] = to_global_tok(raw_out[(size_t) i]);
                    }
                    return n_out;
                }
            }
        }
    }

    if (!zaya_draft_ensure_base_buf(draft, n_hidden)) {
        return 0;
    }
    zaya_cached_graph * gb_ptr = zaya_draft_get_base_graph(draft, n_hidden);
    if (!gb_ptr) {
        return 0;
    }

    // 1. Compute base diffusion logits: base = diff_output @ hidden [n_vocab, n_hidden]
    {
        auto & gb = *gb_ptr;
        if (!gb.direct_backend) {
            ggml_backend_sched_reset(draft->sched);
            if (!ggml_backend_sched_alloc_graph(draft->sched, gb.gf)) {
                return 0;
            }
        }
        ggml_backend_tensor_set(gb.h_in, hidden, 0, (size_t) n_embd * (size_t) n_hidden * sizeof(float));
        const ggml_status st = gb.direct_backend
            ? ggml_backend_graph_compute(draft->backend_main, gb.gf)
            : ggml_backend_sched_graph_compute(draft->sched, gb.gf);
        if (st != GGML_STATUS_SUCCESS) {
            return 0;
        }
    }

    // 2. Autoregressive Markov chain across draft steps i = 0 .. n_draft - 1 (p_min > 0 path):
    //    logits_i = base[:, min(i, n_hidden - 1)] + w2_T @ w1[prev]
    //    All argmax and optional top-1 softmax probability run 100% on GPU (4 or 8 bytes D2H).

    int32_t n_out    = 0;
    int32_t prev     = to_w1_idx(id_last);
    float   cum_surv = 1.0f;

    for (int32_t i = 0; i < n_draft; ++i) {
        const int32_t col = std::min(i, n_hidden - 1);
        const bool check_prob = (need_probs && i > 0);
        auto & gs = check_prob ? draft->gr_step_prob : draft->gr_step_argmax;

        if (!gs.direct_backend) {
            ggml_backend_sched_reset(draft->sched);
            if (!ggml_backend_sched_alloc_graph(draft->sched, gs.gf)) {
                break;
            }
        }
        ggml_backend_tensor_set(gs.col_in, &col, 0, sizeof(int32_t));
        if (gs.tok_in) {
            ggml_backend_tensor_set(gs.tok_in, &prev, 0, sizeof(int32_t));
        }
        const ggml_status st = gs.direct_backend
            ? ggml_backend_graph_compute(draft->backend_main, gs.gf)
            : ggml_backend_sched_graph_compute(draft->sched, gs.gf);
        if (st != GGML_STATUS_SUCCESS) {
            break;
        }

        int32_t next_tok = 0;
        ggml_backend_tensor_get(gs.argmax, &next_tok, 0, sizeof(int32_t));

        if (check_prob && gs.p_top) {
            float p_top = 0.0f;
            ggml_backend_tensor_get(gs.p_top, &p_top, 0, sizeof(float));
            cum_surv *= p_top;
            if ((p_min > 0.0f && p_top < p_min) || (surv_min > 0.0f && cum_surv < surv_min)) {
                break;
            }
        }

        const llama_token global_tok = to_global_tok(next_tok);
        out_tokens[n_out++] = global_tok;
        prev = to_w1_idx(global_tok);

        // Without Markov conditioning and with a single hidden vector, further steps would repeat identically
        if (!has_markov && n_hidden == 1) {
            break;
        }
    }

    return n_out;
}

} // extern "C"
