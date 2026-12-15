#include "llama.h"
#include "llama-context.h"
#include "llama-impl.h"
#include "llama-model.h"

#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

// Native ZAYA1.5 Diffusion + Rank-R Markov Draft Head runtime.
//
// Exact PyTorch forward (ZayaDiffusionDraftHeads):
//   base[v, i] = (h_i @ diff_output^T)[v]                     (diff_output: [n_embd, n_vocab])
//   e[r]       = diff_markov_w1[r, prev_id]                   (diff_markov_w1: [mr, n_vocab])
//   bias[v]    = sum_r e[r] * diff_markov_w2[v, r]            (diff_markov_w2: [n_vocab, mr])
//   logits[v]  = base[v, i] + bias[v]
//
// To avoid transposing w2 on every token and to support any GGUF quantization of w2,
// w2 is transposed once at init into a persistent [mr, n_vocab] F16 tensor on the same
// backend device as diff_output. Both diff_output and diff_markov_w1 are reused in-place
// from the loaded llama_model (zero weight duplication).

struct llama_zaya_draft {
    const llama_model * model = nullptr;

    ggml_backend_t            backend_main = nullptr; // non-owning (owned by ctx_tgt)
    ggml_backend_t            backend_cpu  = nullptr; // non-owning (owned by ctx_tgt)
    ggml_backend_sched_t      sched        = nullptr;

    // Optional pre-transposed w2_T [mr, n_vocab] F16 for fast ggml_mul_mat(w2_T, e)
    ggml_context *            ctx_w2       = nullptr;
    ggml_backend_buffer_t     buf_w2       = nullptr;
    ggml_tensor *             w2_t         = nullptr;

    // Persistent base-logits buffer [n_vocab, max_n_hidden] on backend_main
    ggml_context *            ctx_base     = nullptr;
    ggml_backend_buffer_t     buf_base     = nullptr;
    ggml_tensor *             base_buf     = nullptr;
    int32_t                   max_n_hidden = 0;

    int64_t                   n_embd       = 0;
    int64_t                   n_vocab      = 0;
    int64_t                   markov_rank  = 0;
    uint32_t                  block_size   = 16;
    int32_t                   mask_token   = 4;

    // Persistent GPU Markov rollout graph (allocated once per need_probs mode, zero per-token realloc)
    std::vector<uint8_t>      step_gbuf;
    ggml_context *            step_gctx    = nullptr;
    ggml_cgraph *             step_gf      = nullptr;
    ggml_tensor *             step_col_in  = nullptr;
    ggml_tensor *             step_tok_in  = nullptr;
    ggml_tensor *             step_argmax  = nullptr;
    ggml_tensor *             step_ptop    = nullptr;
    bool                      step_has_probs = false;
    bool                      step_ready     = false;

    // Persistent single-shot GPU Markov rollout graph (for p_min <= 0):
    // Runs base = diff_output @ h_in + all n_draft Markov steps in ONE graph compute with 0 inter-step syncs.
    std::vector<uint8_t>      fast_gbuf;
    ggml_context *            fast_gctx    = nullptr;
    ggml_cgraph *             fast_gf      = nullptr;
    ggml_tensor *             fast_h_in    = nullptr;
    ggml_tensor *             fast_tok0_in = nullptr;
    ggml_tensor *             fast_out_all = nullptr;
    int32_t                   fast_n_hidden = 0;
    int32_t                   fast_n_draft  = 0;
    bool                      fast_ready    = false;

    void reset_fast_graph() {
        if (sched) {
            ggml_backend_sched_reset(sched);
        }
        if (fast_gctx) {
            ggml_free(fast_gctx);
            fast_gctx = nullptr;
        }
        fast_gf       = nullptr;
        fast_h_in     = nullptr;
        fast_tok0_in  = nullptr;
        fast_out_all  = nullptr;
        fast_n_hidden = 0;
        fast_n_draft  = 0;
        fast_ready    = false;
    }

    void reset_step_graph() {
        if (sched) {
            ggml_backend_sched_reset(sched);
        }
        if (step_gctx) {
            ggml_free(step_gctx);
            step_gctx = nullptr;
        }
        step_gf     = nullptr;
        step_col_in = nullptr;
        step_tok_in = nullptr;
        step_argmax = nullptr;
        step_ptop   = nullptr;
        step_ready  = false;
    }

    ~llama_zaya_draft() {
        reset_fast_graph();
        reset_step_graph();
        if (sched) {
            ggml_backend_sched_free(sched);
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
    }
};

static bool zaya_draft_ensure_base_buf(llama_zaya_draft * d, int32_t n_hidden) {
    if (d->base_buf && d->max_n_hidden >= n_hidden) {
        return true;
    }
    if (d->buf_base) {
        d->reset_step_graph();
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
    return true;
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
        ggml_free(gctx);
        return false;
    }
    const ggml_status st = ggml_backend_sched_graph_compute(d->sched, gf);
    ggml_backend_sched_synchronize(d->sched);
    ggml_free(gctx);
    if (st != GGML_STATUS_SUCCESS) {
        return false;
    }
    d->markov_rank = mr;
    return true;
}

extern "C" {

bool llama_model_has_zaya_diff_heads(const struct llama_model * model) {
    return model != nullptr && model->arch == LLM_ARCH_ZAYA && model->zaya_diff_output != nullptr;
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
    d->model      = &model;
    d->n_embd     = model.zaya_diff_output->ne[0];
    d->n_vocab    = model.zaya_diff_output->ne[1];
    d->block_size = llama_model_zaya_diff_block_size(&model);
    d->mask_token = llama_model_zaya_diff_mask_token(&model);

    // Reuse the target context's backend where diff_output resides, with CPU fallback
    d->backend_cpu = ctx_tgt->get_backend_cpu();
    ggml_backend_t main_be = nullptr;
    if (model.zaya_diff_output->buffer) {
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(
                ggml_backend_buffer_get_type(model.zaya_diff_output->buffer));
        if (dev) {
            main_be = ctx_tgt->backend_of_device(dev);
        }
    }
    if (!main_be) {
        main_be = d->backend_cpu;
    }
    d->backend_main = main_be;

    std::vector<ggml_backend_t> backends;
    backends.push_back(d->backend_main);
    if (d->backend_cpu && d->backend_cpu != d->backend_main) {
        backends.push_back(d->backend_cpu);
    }
    d->sched = ggml_backend_sched_new(backends.data(), nullptr, (int) backends.size(), 256, false, true);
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

    if (!zaya_draft_ensure_base_buf(d.get(), (int32_t) std::max<uint32_t>(1, d->block_size))) {
        return nullptr;
    }

    LLAMA_LOG_INFO("%s: ZAYA1.5 diffusion draft heads ready (n_embd=%lld, n_vocab=%lld, markov_rank=%lld, block_size=%u, mask_token=%d, backend=%s)\n",
            __func__, (long long) d->n_embd, (long long) d->n_vocab, (long long) d->markov_rank,
            d->block_size, d->mask_token, ggml_backend_name(d->backend_main));

    return d.release();
}

void llama_zaya_draft_free(struct llama_zaya_draft * draft) {
    delete draft;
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
    const bool    has_markov = (draft->w2_t != nullptr && draft->model->zaya_diff_markov_w1 != nullptr);
    const bool    need_probs = (p_min > 0.0f);
    const int32_t eff_draft  = (!has_markov && n_hidden == 1) ? 1 : n_draft;

    // Fast path (p_min <= 0): run diff_output @ hidden + all eff_draft Markov steps in ONE persistent
    // GPU graph with zero inter-step host syncs, zero base_buf copy, and automatic CUDA/HIP graph capture.
    if (!need_probs) {
        if (!draft->fast_ready || draft->fast_n_hidden != n_hidden || draft->fast_n_draft != eff_draft) {
            draft->reset_fast_graph();
            const size_t n_nodes_est = (size_t) (16 + eff_draft * 8);
            draft->fast_gbuf.resize(ggml_tensor_overhead() * (n_nodes_est + 16) + ggml_graph_overhead_custom(n_nodes_est + 16, false));
            ggml_init_params gp{ draft->fast_gbuf.size(), draft->fast_gbuf.data(), true };
            draft->fast_gctx = ggml_init(gp);
            draft->fast_gf   = ggml_new_graph_custom(draft->fast_gctx, n_nodes_est + 16, false);

            draft->fast_h_in = ggml_new_tensor_2d(draft->fast_gctx, GGML_TYPE_F32, n_embd, n_hidden);
            ggml_set_input(draft->fast_h_in);
            ggml_tensor * base = ggml_mul_mat(draft->fast_gctx, draft->model->zaya_diff_output, draft->fast_h_in); // [n_vocab, n_hidden]

            ggml_tensor * prev_tok = nullptr;
            if (has_markov) {
                draft->fast_tok0_in = ggml_new_tensor_1d(draft->fast_gctx, GGML_TYPE_I32, 1);
                ggml_set_input(draft->fast_tok0_in);
                prev_tok = draft->fast_tok0_in;
            }

            ggml_tensor * out_cat = nullptr;
            for (int32_t i = 0; i < eff_draft; ++i) {
                const int32_t col = std::min(i, n_hidden - 1);
                ggml_tensor * base_i = ggml_view_2d(
                        draft->fast_gctx, base, n_vocab, 1, base->nb[1], (size_t) col * base->nb[1]);
                ggml_tensor * logits = base_i;
                if (has_markov) {
                    ggml_tensor * e    = ggml_get_rows(draft->fast_gctx, draft->model->zaya_diff_markov_w1, prev_tok); // [mr, 1]
                    ggml_tensor * bias = ggml_mul_mat(draft->fast_gctx, draft->w2_t, e);                               // [n_vocab, 1]
                    // Put bias first so ggml-cuda fuses mul_mat_vec_q + add_bias into one kernel.
                    logits = ggml_add(draft->fast_gctx, bias, base_i);
                }
                ggml_tensor * tok_i = ggml_argmax(draft->fast_gctx, logits); // [1] I32
                prev_tok = tok_i;
                out_cat  = out_cat ? ggml_concat(draft->fast_gctx, out_cat, tok_i, 0) : tok_i;
            }

            draft->fast_out_all = out_cat;
            ggml_set_output(draft->fast_out_all);
            ggml_build_forward_expand(draft->fast_gf, draft->fast_out_all);

            ggml_backend_sched_reset(draft->sched);
            if (!ggml_backend_sched_alloc_graph(draft->sched, draft->fast_gf)) {
                draft->reset_fast_graph();
                return 0;
            }
            draft->fast_n_hidden = n_hidden;
            draft->fast_n_draft  = eff_draft;
            draft->fast_ready    = true;
        }

        ggml_backend_tensor_set(draft->fast_h_in, hidden, 0, (size_t) n_embd * (size_t) n_hidden * sizeof(float));
        if (draft->fast_tok0_in) {
            const int32_t prev0 = std::clamp<int32_t>(id_last, 0, (int32_t) n_vocab - 1);
            ggml_backend_tensor_set(draft->fast_tok0_in, &prev0, 0, sizeof(int32_t));
        }

        const ggml_status st = ggml_backend_sched_graph_compute(draft->sched, draft->fast_gf);
        if (st != GGML_STATUS_SUCCESS) {
            return 0;
        }

        std::vector<int32_t> raw_out((size_t) eff_draft, 0);
        ggml_backend_tensor_get(draft->fast_out_all, raw_out.data(), 0, (size_t) eff_draft * sizeof(int32_t));
        for (int32_t i = 0; i < eff_draft; ++i) {
            out_tokens[i] = (llama_token) std::clamp<int32_t>(raw_out[(size_t) i], 0, (int32_t) n_vocab - 1);
        }
        return eff_draft;
    }

    // Slow/prob-gated path (p_min > 0): invalidates fast_ready since both share draft->sched
    draft->fast_ready = false;
    if (!zaya_draft_ensure_base_buf(draft, n_hidden)) {
        return 0;
    }

    // 1. Compute base diffusion logits: base = diff_output @ hidden [n_vocab, n_hidden]
    {
        std::vector<uint8_t> gbuf(ggml_tensor_overhead() * 16 + ggml_graph_overhead());
        ggml_init_params gp{ gbuf.size(), gbuf.data(), true };
        ggml_context * gctx = ggml_init(gp);
        ggml_cgraph * gf = ggml_new_graph(gctx);

        ggml_tensor * h_in = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_embd, n_hidden);
        ggml_set_input(h_in);
        ggml_tensor * base = ggml_mul_mat(gctx, draft->model->zaya_diff_output, h_in);
        ggml_tensor * dst_view = ggml_view_2d(
                gctx, draft->base_buf, n_vocab, n_hidden, draft->base_buf->nb[1], 0);
        ggml_tensor * cpy = ggml_cpy(gctx, base, dst_view);
        ggml_build_forward_expand(gf, cpy);

        ggml_backend_sched_reset(draft->sched);
        if (!ggml_backend_sched_alloc_graph(draft->sched, gf)) {
            ggml_free(gctx);
            return 0;
        }
        ggml_backend_tensor_set(h_in, hidden, 0, (size_t) n_embd * (size_t) n_hidden * sizeof(float));
        const ggml_status st = ggml_backend_sched_graph_compute(draft->sched, gf);
        ggml_free(gctx);
        if (st != GGML_STATUS_SUCCESS) {
            return 0;
        }
    }

    // 2. Autoregressive Markov chain across draft steps i = 0 .. n_draft - 1 (p_min > 0 path):
    //    logits_i = base[:, min(i, n_hidden - 1)] + w2_T @ w1[prev]
    //    100% GPU-resident persistent graph: zero per-token realloc and zero 262k D2H copy/CPU exp().

    // Build persistent step graph once (rebuilt only if need_probs mode changes or base_buf was resized).
    if (!draft->step_ready || draft->step_has_probs != need_probs) {
        draft->reset_step_graph();
        draft->step_gbuf.resize(ggml_tensor_overhead() * 32 + ggml_graph_overhead());
        ggml_init_params gp{ draft->step_gbuf.size(), draft->step_gbuf.data(), true };
        draft->step_gctx = ggml_init(gp);
        draft->step_gf   = ggml_new_graph(draft->step_gctx);

        draft->step_col_in = ggml_new_tensor_1d(draft->step_gctx, GGML_TYPE_I32, 1);
        ggml_set_input(draft->step_col_in);
        ggml_tensor * base_col = ggml_get_rows(draft->step_gctx, draft->base_buf, draft->step_col_in); // [n_vocab, 1]

        ggml_tensor * logits = base_col;
        if (has_markov) {
            draft->step_tok_in = ggml_new_tensor_1d(draft->step_gctx, GGML_TYPE_I32, 1);
            ggml_set_input(draft->step_tok_in);
            ggml_tensor * e    = ggml_get_rows(draft->step_gctx, draft->model->zaya_diff_markov_w1, draft->step_tok_in); // [mr, 1]
            ggml_tensor * bias = ggml_mul_mat(draft->step_gctx, draft->w2_t, e);                                         // [n_vocab, 1]
            logits = ggml_add(draft->step_gctx, base_col, bias);
        }

        draft->step_argmax = ggml_argmax(draft->step_gctx, logits); // [1] I32
        ggml_build_forward_expand(draft->step_gf, draft->step_argmax);

        if (need_probs) {
            ggml_tensor * probs   = ggml_soft_max(draft->step_gctx, logits); // [n_vocab, 1]
            ggml_tensor * probs2d = ggml_reshape_2d(draft->step_gctx, probs, 1, n_vocab);
            draft->step_ptop      = ggml_get_rows(draft->step_gctx, probs2d, draft->step_argmax); // [1, 1] F32
            ggml_build_forward_expand(draft->step_gf, draft->step_ptop);
        }

        ggml_backend_sched_reset(draft->sched);
        if (!ggml_backend_sched_alloc_graph(draft->sched, draft->step_gf)) {
            draft->reset_step_graph();
            return 0;
        }
        draft->step_has_probs = need_probs;
        draft->step_ready     = true;
    } else {
        // Re-allocate once after the base_buf graph ran on the shared scheduler
        ggml_backend_sched_reset(draft->sched);
        if (!ggml_backend_sched_alloc_graph(draft->sched, draft->step_gf)) {
            return 0;
        }
    }

    int32_t n_out = 0;
    int32_t prev  = std::clamp<int32_t>(id_last, 0, (int32_t) n_vocab - 1);

    for (int32_t i = 0; i < n_draft; ++i) {
        const int32_t col = std::min(i, n_hidden - 1);
        ggml_backend_tensor_set(draft->step_col_in, &col, 0, sizeof(int32_t));
        if (draft->step_tok_in) {
            ggml_backend_tensor_set(draft->step_tok_in, &prev, 0, sizeof(int32_t));
        }

        const ggml_status st = ggml_backend_sched_graph_compute(draft->sched, draft->step_gf);
        if (st != GGML_STATUS_SUCCESS) {
            break;
        }

        int32_t next_tok = 0;
        ggml_backend_tensor_get(draft->step_argmax, &next_tok, 0, sizeof(int32_t));

        if (need_probs && i > 0) {
            float p_top = 0.0f;
            ggml_backend_tensor_get(draft->step_ptop, &p_top, 0, sizeof(float));
            if (p_top < p_min) {
                break;
            }
        }

        next_tok = std::clamp<int32_t>(next_tok, 0, (int32_t) n_vocab - 1);
        out_tokens[n_out++] = (llama_token) next_tok;
        prev = next_tok;

        // Without Markov conditioning and with a single hidden vector, further steps would repeat identically
        if (!has_markov && n_hidden == 1) {
            break;
        }
    }

    return n_out;
}

} // extern "C"
