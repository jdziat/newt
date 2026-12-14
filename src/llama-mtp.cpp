#include "llama-mtp.h"
#include "llama-model.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static_assert(sizeof(llama_token) == sizeof(int32_t), "llama_token must match GGML_TYPE_I32");

struct mtp_resolved_weights {
    ggml_tensor * tok_embd         = nullptr;
    ggml_tensor * output_w         = nullptr;
    ggml_tensor * eh_proj          = nullptr;
    ggml_tensor * enorm            = nullptr;
    ggml_tensor * hnorm            = nullptr;
    ggml_tensor * shared_head_norm = nullptr;
    float         norm_eps         = 1e-5f;
};

struct llama_mtp {
    const llama_model * model = nullptr;
    int mtp_layer_idx = -1;

    int n_embd  = 0;
    int n_vocab = 0;

    // Resolved weights actually bound into graphs (may point to CPU shadow copies when forced to CPU)
    mtp_resolved_weights weights;

    // Optional CPU shadow copies of GPU-resident weights when running CPU-only (LLAMA_MTP_FORCE_CPU=1 / prefer_gpu=false)
    ggml_context *        ctx_cpu_weights = nullptr;
    ggml_backend_buffer_t buf_cpu_weights = nullptr;

    // Backends (GPU primary + optional extra GPU devices holding split weights + CPU fallback)
    std::vector<ggml_backend_t> gpu_backends;
    ggml_backend_t              backend_cpu = nullptr;
    bool                        using_gpu   = false;

    // Persistent device-resident input/output hidden state buffers [n_embd, 1] on primary backend
    ggml_context *        ctx_state        = nullptr;
    ggml_backend_buffer_t buf_state        = nullptr;
    ggml_tensor *         state_inp_h      = nullptr;  // [n_embd, 1] pre-allocated on primary backend
    ggml_tensor *         state_hidden     = nullptr;  // [n_embd, 1] pre-allocated on primary backend
    bool                  has_state_hidden = false;
    bool                  hidden_buf_dirty = false;

    // Single-step evaluation graph + scheduler
    ggml_backend_sched_t sched    = nullptr;
    ggml_context *       ctx_ggml = nullptr;
    ggml_cgraph  *       gf       = nullptr;

    ggml_tensor * inp_token  = nullptr;  // input: token id [1]
    ggml_tensor * out_logits = nullptr;  // output: logits [n_vocab, 1]
    ggml_tensor * out_hidden = nullptr;  // output: hidden after eh_proj [n_embd, 1]

    // Cached unrolled multi-step GPU-resident draft chain graph + scheduler
    ggml_backend_sched_t sched_chain      = nullptr;
    ggml_context *       ctx_chain        = nullptr;
    ggml_cgraph  *       gf_chain         = nullptr;
    int                  chain_n_steps    = 0;
    bool                 chain_want_probs = false;

    ggml_tensor *              chain_inp_token  = nullptr;
    ggml_tensor *              chain_out_hidden = nullptr;
    std::vector<ggml_tensor *> chain_out_tokens;
    std::vector<ggml_tensor *> chain_out_probs;

    // Host output buffers (hidden_buf is lazily synced from state_hidden on demand)
    std::vector<float> logits_buf;
    std::vector<float> hidden_buf;
};

static bool mtp_env_force_cpu() {
    const char * v = std::getenv("LLAMA_MTP_FORCE_CPU");
    if (!v || v[0] == '\0') {
        return false;
    }
    if (std::strcmp(v, "0") == 0 ||
        std::strcmp(v, "false") == 0 ||
        std::strcmp(v, "FALSE") == 0 ||
        std::strcmp(v, "no") == 0 ||
        std::strcmp(v, "NO") == 0) {
        return false;
    }
    return true;
}

static bool mtp_same_layout(const struct ggml_tensor * a, const struct ggml_tensor * b) {
    if (!a || !b || a->type != b->type) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (a->ne[i] != b->ne[i] || a->nb[i] != b->nb[i]) {
            return false;
        }
    }
    return true;
}

static bool resolve_mtp_weights(const llama_mtp * mtp, mtp_resolved_weights & w) {
    if (!mtp || !mtp->model) {
        return false;
    }
    if (mtp->mtp_layer_idx < 0 || (size_t) mtp->mtp_layer_idx >= mtp->model->layers.size()) {
        fprintf(stderr, "%s: invalid mtp_layer_idx=%d (layers.size=%zu)\n",
                __func__, mtp->mtp_layer_idx, mtp->model->layers.size());
        return false;
    }

    const auto & hparams = mtp->model->hparams;
    const auto & nextn   = mtp->model->layers[mtp->mtp_layer_idx].nextn;

    w.tok_embd         = nextn.embed_tokens     ? nextn.embed_tokens     : mtp->model->tok_embd;
    w.output_w         = nextn.shared_head_head ? nextn.shared_head_head : mtp->model->output;
    w.eh_proj          = nextn.eh_proj;
    w.enorm            = nextn.enorm;
    w.hnorm            = nextn.hnorm;
    w.shared_head_norm = nextn.shared_head_norm;
    w.norm_eps         = hparams.f_norm_rms_eps;

    if (!w.eh_proj) {
        fprintf(stderr, "%s: missing required tensor nextn.eh_proj\n", __func__);
        return false;
    }
    if (!w.enorm) {
        fprintf(stderr, "%s: missing required tensor nextn.enorm\n", __func__);
        return false;
    }
    if (!w.hnorm) {
        fprintf(stderr, "%s: missing required tensor nextn.hnorm\n", __func__);
        return false;
    }
    if (!w.tok_embd) {
        fprintf(stderr, "%s: missing embedding tensor (neither nextn.embed_tokens nor model tok_embd)\n", __func__);
        return false;
    }
    if (!w.output_w) {
        fprintf(stderr, "%s: missing output head tensor (neither nextn.shared_head_head nor model output)\n", __func__);
        return false;
    }

    return true;
}

// When running CPU-only (prefer_gpu=false, LLAMA_MTP_FORCE_CPU=1, or GPU fallback),
// any MTP weight tensor stored in a non-host GPU buffer must be mirrored into a CPU buffer
// so ggml_backend_sched (with CPU-only backend) can access it without aborting on pre-allocated GPU leaves.
static bool ensure_cpu_weights(llama_mtp * mtp, mtp_resolved_weights & w) {
    ggml_tensor ** slots[] = {
        &w.tok_embd,
        &w.output_w,
        &w.eh_proj,
        &w.enorm,
        &w.hnorm,
        &w.shared_head_norm,
    };

    std::vector<ggml_tensor *> uniq_nonhost;
    for (ggml_tensor ** slot : slots) {
        ggml_tensor * t = *slot;
        if (!t || !t->buffer || ggml_backend_buffer_is_host(t->buffer)) {
            continue;
        }
        if (std::find(uniq_nonhost.begin(), uniq_nonhost.end(), t) == uniq_nonhost.end()) {
            uniq_nonhost.push_back(t);
        }
    }

    if (uniq_nonhost.empty()) {
        return true;
    }

    if (mtp->buf_cpu_weights) {
        ggml_backend_buffer_free(mtp->buf_cpu_weights);
        mtp->buf_cpu_weights = nullptr;
    }
    if (mtp->ctx_cpu_weights) {
        ggml_free(mtp->ctx_cpu_weights);
        mtp->ctx_cpu_weights = nullptr;
    }

    struct ggml_init_params cp = {
        /*.mem_size   =*/ ggml_tensor_overhead() * (uniq_nonhost.size() + 4) + 256,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    mtp->ctx_cpu_weights = ggml_init(cp);
    if (!mtp->ctx_cpu_weights) {
        fprintf(stderr, "%s: failed to create CPU weight shadow context\n", __func__);
        return false;
    }

    std::vector<ggml_tensor *> clones(uniq_nonhost.size(), nullptr);
    for (size_t i = 0; i < uniq_nonhost.size(); ++i) {
        clones[i] = ggml_dup_tensor(mtp->ctx_cpu_weights, uniq_nonhost[i]);
        ggml_set_name(clones[i], uniq_nonhost[i]->name);
    }

    mtp->buf_cpu_weights = ggml_backend_alloc_ctx_tensors(mtp->ctx_cpu_weights, mtp->backend_cpu);
    if (!mtp->buf_cpu_weights) {
        fprintf(stderr, "%s: failed to allocate CPU weight shadow buffer\n", __func__);
        ggml_free(mtp->ctx_cpu_weights);
        mtp->ctx_cpu_weights = nullptr;
        return false;
    }
    ggml_backend_buffer_set_usage(mtp->buf_cpu_weights, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    for (size_t i = 0; i < uniq_nonhost.size(); ++i) {
        ggml_backend_tensor_copy(uniq_nonhost[i], clones[i]);
    }

    for (ggml_tensor ** slot : slots) {
        for (size_t i = 0; i < uniq_nonhost.size(); ++i) {
            if (*slot == uniq_nonhost[i]) {
                *slot = clones[i];
                break;
            }
        }
    }

    return true;
}

static std::vector<ggml_backend_t> collect_sched_backends(const llama_mtp * mtp) {
    std::vector<ggml_backend_t> backends;
    backends.reserve(mtp->gpu_backends.size() + 1);
    for (ggml_backend_t be : mtp->gpu_backends) {
        if (be) {
            backends.push_back(be);
        }
    }
    if (mtp->backend_cpu) {
        backends.push_back(mtp->backend_cpu);
    }
    return backends;
}

// Build one MTP step:
//   e = RMSNorm(embed_tokens[t_prev]) * enorm
//   h = RMSNorm(h_in)                 * hnorm
//   x = eh_proj(concat(e, h))
//   logits = output_w(shared_head_norm ? RMSNorm(x) * shared_head_norm : x)
static void build_mtp_step_ops(
        ggml_context *               ctx0,
        const mtp_resolved_weights & w,
        int                          n_embd,
        ggml_tensor *                h_in,
        ggml_tensor *                tok_in,
        ggml_tensor **               out_hidden,
        ggml_tensor **               out_logits) {
    ggml_tensor * e = ggml_get_rows(ctx0, w.tok_embd, tok_in);
    e = ggml_rms_norm(ctx0, e, w.norm_eps);
    e = ggml_mul(ctx0, e, w.enorm);

    ggml_tensor * h = ggml_rms_norm(ctx0, h_in, w.norm_eps);
    h = ggml_mul(ctx0, h, w.hnorm);

    e = ggml_reshape_2d(ctx0, e, n_embd, 1);
    h = ggml_reshape_2d(ctx0, h, n_embd, 1);
    ggml_tensor * cat = ggml_concat(ctx0, e, h, 0);

    ggml_tensor * x = ggml_mul_mat(ctx0, w.eh_proj, cat);

    ggml_tensor * logits = nullptr;
    if (w.shared_head_norm) {
        ggml_tensor * normed = ggml_rms_norm(ctx0, x, w.norm_eps);
        normed = ggml_mul(ctx0, normed, w.shared_head_norm);
        logits = ggml_mul_mat(ctx0, w.output_w, normed);
    } else {
        logits = ggml_mul_mat(ctx0, w.output_w, x);
    }

    *out_hidden = x;
    *out_logits = logits;
}

static bool build_mtp_graph(llama_mtp * mtp) {
    if (!mtp || !mtp->state_inp_h) {
        return false;
    }

    struct ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 64 + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx0 = ggml_init(params);
    if (!ctx0) {
        fprintf(stderr, "%s: failed to create ggml context\n", __func__);
        return false;
    }

    ggml_cgraph * gf = ggml_new_graph(ctx0);

    ggml_tensor * token = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1);
    ggml_set_name(token, "token");
    ggml_set_input(token);

    ggml_tensor * x      = nullptr;
    ggml_tensor * logits = nullptr;
    build_mtp_step_ops(ctx0, mtp->weights, mtp->n_embd, mtp->state_inp_h, token, &x, &logits);

    ggml_set_name(x, "mtp_hidden");
    ggml_set_name(logits, "mtp_logits");
    ggml_set_output(logits);
    ggml_set_output(x);

    ggml_build_forward_expand(gf, logits);
    ggml_build_forward_expand(gf, x);

    mtp->ctx_ggml   = ctx0;
    mtp->gf         = gf;
    mtp->inp_token  = token;
    mtp->out_logits = logits;
    mtp->out_hidden = x;

    return true;
}

static void free_chain_resources(llama_mtp * mtp) {
    if (!mtp) {
        return;
    }
    if (mtp->sched_chain) {
        ggml_backend_sched_free(mtp->sched_chain);
        mtp->sched_chain = nullptr;
    }
    if (mtp->ctx_chain) {
        ggml_free(mtp->ctx_chain);
        mtp->ctx_chain = nullptr;
    }
    mtp->gf_chain         = nullptr;
    mtp->chain_inp_token  = nullptr;
    mtp->chain_out_hidden = nullptr;
    mtp->chain_out_tokens.clear();
    mtp->chain_out_probs.clear();
    mtp->chain_n_steps    = 0;
    mtp->chain_want_probs = false;
}

static bool ensure_chain_graph(llama_mtp * mtp, int n_steps, bool want_probs) {
    if (!mtp || !mtp->state_inp_h || n_steps < 1) {
        return false;
    }
    if (mtp->gf_chain && mtp->sched_chain &&
        mtp->chain_n_steps == n_steps && mtp->chain_want_probs == want_probs) {
        return true;
    }

    free_chain_resources(mtp);

    const size_t graph_size = std::max<size_t>(GGML_DEFAULT_GRAPH_SIZE, (size_t) n_steps * 32 + 64);
    const size_t n_tensors  = (size_t) n_steps * 24 + 32;

    struct ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * n_tensors + ggml_graph_overhead_custom(graph_size, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx0 = ggml_init(params);
    if (!ctx0) {
        fprintf(stderr, "%s: failed to create ggml context for chain (n_steps=%d)\n", __func__, n_steps);
        return false;
    }

    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, graph_size, false);

    ggml_tensor * token = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1);
    ggml_set_name(token, "chain_token");
    ggml_set_input(token);

    std::vector<ggml_tensor *> out_tokens((size_t) n_steps, nullptr);
    std::vector<ggml_tensor *> out_probs((size_t) n_steps, nullptr);

    ggml_tensor * h_cur   = mtp->state_inp_h;
    ggml_tensor * tok_cur = token;

    for (int s = 0; s < n_steps; ++s) {
        ggml_tensor * x      = nullptr;
        ggml_tensor * logits = nullptr;
        build_mtp_step_ops(ctx0, mtp->weights, mtp->n_embd, h_cur, tok_cur, &x, &logits);

        // GPU-resident argmax: produces [1] I32 token id without copying [n_vocab] logits to host
        ggml_tensor * tok_next = ggml_argmax(ctx0, logits);
        ggml_set_output(tok_next);
        ggml_build_forward_expand(gf, tok_next);
        out_tokens[(size_t) s] = tok_next;

        if (want_probs) {
            // Compute softmax on device and gather ONLY the single scalar probability at tok_next
            ggml_tensor * probs    = ggml_soft_max(ctx0, logits);
            ggml_tensor * probs_2d = ggml_reshape_2d(ctx0, probs, 1, mtp->n_vocab);
            ggml_tensor * p_next   = ggml_get_rows(ctx0, probs_2d, tok_next);
            ggml_set_output(p_next);
            ggml_build_forward_expand(gf, p_next);
            out_probs[(size_t) s] = p_next;
        }

        h_cur   = x;
        tok_cur = tok_next;
    }

    ggml_set_name(h_cur, "chain_out_hidden");
    ggml_set_output(h_cur);
    ggml_build_forward_expand(gf, h_cur);

    auto backends = collect_sched_backends(mtp);
    ggml_backend_sched_t sched = ggml_backend_sched_new(
            backends.data(), nullptr, (int) backends.size(), graph_size, /*parallel=*/false, /*op_offload=*/true);
    if (!sched) {
        fprintf(stderr, "%s: failed to create backend scheduler for chain\n", __func__);
        ggml_free(ctx0);
        return false;
    }

    if (!ggml_backend_sched_reserve(sched, gf) || !ggml_backend_sched_alloc_graph(sched, gf)) {
        fprintf(stderr, "%s: failed to allocate MTP chain graph (n_steps=%d)\n", __func__, n_steps);
        ggml_backend_sched_free(sched);
        ggml_free(ctx0);
        return false;
    }

    mtp->ctx_chain        = ctx0;
    mtp->gf_chain         = gf;
    mtp->sched_chain      = sched;
    mtp->chain_inp_token  = token;
    mtp->chain_out_hidden = h_cur;
    mtp->chain_out_tokens = std::move(out_tokens);
    mtp->chain_out_probs  = std::move(out_probs);
    mtp->chain_n_steps    = n_steps;
    mtp->chain_want_probs = want_probs;

    return true;
}

static std::vector<ggml_backend_dev_t> detect_mtp_gpu_devices(
        const llama_model *     model,
        const mtp_resolved_weights & w) {
    std::vector<ggml_backend_dev_t> devs;
    const ggml_tensor * probes[] = {
        w.eh_proj,
        w.enorm,
        w.hnorm,
        w.shared_head_norm,
        w.output_w,
        model->output,
        w.tok_embd,
        model->tok_embd,
    };

    for (const ggml_tensor * t : probes) {
        if (!t || !t->buffer) {
            continue;
        }
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
        if (!buft) {
            continue;
        }
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        if (!dev) {
            continue;
        }
        const enum ggml_backend_dev_type dtype = ggml_backend_dev_type(dev);
        if (dtype == GGML_BACKEND_DEVICE_TYPE_GPU || dtype == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            if (std::find(devs.begin(), devs.end(), dev) == devs.end()) {
                devs.push_back(dev);
            }
        }
    }

    return devs;
}

static bool alloc_state_tensors(llama_mtp * mtp, ggml_backend_t primary_be) {
    if (mtp->buf_state) {
        ggml_backend_buffer_free(mtp->buf_state);
        mtp->buf_state = nullptr;
    }
    if (mtp->ctx_state) {
        ggml_free(mtp->ctx_state);
        mtp->ctx_state = nullptr;
    }
    mtp->state_inp_h  = nullptr;
    mtp->state_hidden = nullptr;

    struct ggml_init_params sp = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 4 + 128,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    mtp->ctx_state = ggml_init(sp);
    if (!mtp->ctx_state) {
        return false;
    }

    mtp->state_inp_h  = ggml_new_tensor_2d(mtp->ctx_state, GGML_TYPE_F32, mtp->n_embd, 1);
    mtp->state_hidden = ggml_new_tensor_2d(mtp->ctx_state, GGML_TYPE_F32, mtp->n_embd, 1);
    ggml_set_name(mtp->state_inp_h,  "mtp_state_inp_h");
    ggml_set_name(mtp->state_hidden, "mtp_state_hidden");

    mtp->buf_state = ggml_backend_alloc_ctx_tensors(mtp->ctx_state, primary_be);
    if (!mtp->buf_state) {
        ggml_free(mtp->ctx_state);
        mtp->ctx_state    = nullptr;
        mtp->state_inp_h  = nullptr;
        mtp->state_hidden = nullptr;
        return false;
    }
    return true;
}

bool llama_model_has_mtp(const llama_model * model) {
    return model != nullptr && model->hparams.nextn_predict_layers > 0;
}

bool llama_mtp_is_gpu(const llama_mtp * mtp) {
    return mtp != nullptr && mtp->using_gpu;
}

llama_mtp * llama_mtp_init_ex(const llama_model * model, bool prefer_gpu) {
    if (!llama_model_has_mtp(model)) {
        return nullptr;
    }

    auto * mtp = new llama_mtp;
    mtp->model         = model;
    mtp->n_embd        = (int) model->hparams.n_embd;
    mtp->n_vocab       = (int) model->vocab.n_tokens();
    mtp->mtp_layer_idx = (int) (model->hparams.n_layer - model->hparams.nextn_predict_layers);

    if (!resolve_mtp_weights(mtp, mtp->weights)) {
        delete mtp;
        return nullptr;
    }

    if (mtp->n_embd <= 0 && mtp->weights.hnorm) {
        mtp->n_embd = (int) mtp->weights.hnorm->ne[0];
    }
    if (mtp->n_vocab <= 0 && mtp->weights.output_w) {
        mtp->n_vocab = (int) mtp->weights.output_w->ne[1];
    }
    if (mtp->n_embd <= 0 || mtp->n_vocab <= 0) {
        fprintf(stderr, "%s: invalid dimensions (n_embd=%d, n_vocab=%d)\n",
                __func__, mtp->n_embd, mtp->n_vocab);
        delete mtp;
        return nullptr;
    }

    mtp->logits_buf.resize((size_t) mtp->n_vocab, 0.0f);
    mtp->hidden_buf.resize((size_t) mtp->n_embd,  0.0f);

    mtp->backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!mtp->backend_cpu) {
        fprintf(stderr, "%s: failed to initialize CPU backend\n", __func__);
        llama_mtp_free(mtp);
        return nullptr;
    }

    const bool force_cpu = mtp_env_force_cpu();
    const bool try_gpu   = prefer_gpu && !force_cpu;

    if (try_gpu) {
        const auto weight_gpu_devs = detect_mtp_gpu_devices(model, mtp->weights);
        for (ggml_backend_dev_t dev : weight_gpu_devs) {
            ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
            if (be) {
                mtp->gpu_backends.push_back(be);
            }
        }
        if (mtp->gpu_backends.empty()) {
            ggml_backend_t be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
            if (!be) {
                be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU, nullptr);
            }
            if (be) {
                mtp->gpu_backends.push_back(be);
            }
        }
    }

    mtp->using_gpu = !mtp->gpu_backends.empty();

    // If running CPU-only, mirror any GPU-resident model weights into CPU shadow buffers
    // so ggml_backend_sched never encounters a pre-allocated non-host leaf without a matching backend.
    if (!mtp->using_gpu) {
        if (!ensure_cpu_weights(mtp, mtp->weights)) {
            llama_mtp_free(mtp);
            return nullptr;
        }
    }

    auto setup_state_graph_and_sched = [&]() -> bool {
        auto backends = collect_sched_backends(mtp);
        if (backends.empty()) {
            return false;
        }

        if (!alloc_state_tensors(mtp, backends[0])) {
            return false;
        }

        if (mtp->ctx_ggml) {
            ggml_free(mtp->ctx_ggml);
            mtp->ctx_ggml = nullptr;
            mtp->gf       = nullptr;
        }
        if (!build_mtp_graph(mtp)) {
            return false;
        }

        mtp->sched = ggml_backend_sched_new(
                backends.data(), nullptr, (int) backends.size(), GGML_DEFAULT_GRAPH_SIZE,
                /*parallel=*/false, /*op_offload=*/true);
        if (!mtp->sched) {
            return false;
        }
        if (!ggml_backend_sched_reserve(mtp->sched, mtp->gf) ||
            !ggml_backend_sched_alloc_graph(mtp->sched, mtp->gf)) {
            ggml_backend_sched_free(mtp->sched);
            mtp->sched = nullptr;
            return false;
        }
        return true;
    };

    if (!setup_state_graph_and_sched()) {
        if (mtp->using_gpu) {
            fprintf(stderr, "%s: GPU scheduler allocation failed, falling back to CPU\n", __func__);
            if (mtp->sched) { ggml_backend_sched_free(mtp->sched); mtp->sched = nullptr; }
            if (mtp->ctx_ggml) { ggml_free(mtp->ctx_ggml); mtp->ctx_ggml = nullptr; mtp->gf = nullptr; }
            for (ggml_backend_t be : mtp->gpu_backends) {
                ggml_backend_free(be);
            }
            mtp->gpu_backends.clear();
            mtp->using_gpu = false;

            if (!ensure_cpu_weights(mtp, mtp->weights) || !setup_state_graph_and_sched()) {
                fprintf(stderr, "%s: failed to allocate MTP graph on CPU fallback\n", __func__);
                llama_mtp_free(mtp);
                return nullptr;
            }
        } else {
            fprintf(stderr, "%s: failed to allocate MTP graph\n", __func__);
            llama_mtp_free(mtp);
            return nullptr;
        }
    }

    fprintf(stderr, "%s: MTP module initialized on %s (n_embd=%d, n_vocab=%d, layer=%d%s)\n",
            __func__,
            mtp->using_gpu ? ggml_backend_name(mtp->gpu_backends[0]) : "CPU",
            mtp->n_embd, mtp->n_vocab, mtp->mtp_layer_idx,
            force_cpu ? ", forced CPU via LLAMA_MTP_FORCE_CPU" : "");

    return mtp;
}

llama_mtp * llama_mtp_init(const llama_model * model) {
    return llama_mtp_init_ex(model, /*prefer_gpu=*/true);
}

void llama_mtp_free(llama_mtp * mtp) {
    if (!mtp) {
        return;
    }

    free_chain_resources(mtp);

    if (mtp->sched) {
        ggml_backend_sched_free(mtp->sched);
    }
    if (mtp->ctx_ggml) {
        ggml_free(mtp->ctx_ggml);
    }
    if (mtp->buf_state) {
        ggml_backend_buffer_free(mtp->buf_state);
    }
    if (mtp->ctx_state) {
        ggml_free(mtp->ctx_state);
    }
    if (mtp->buf_cpu_weights) {
        ggml_backend_buffer_free(mtp->buf_cpu_weights);
    }
    if (mtp->ctx_cpu_weights) {
        ggml_free(mtp->ctx_cpu_weights);
    }
    for (ggml_backend_t be : mtp->gpu_backends) {
        if (be) {
            ggml_backend_free(be);
        }
    }
    mtp->gpu_backends.clear();
    if (mtp->backend_cpu) {
        ggml_backend_free(mtp->backend_cpu);
    }

    delete mtp;
}

float * llama_mtp_eval(llama_mtp * mtp, const float * h_last, llama_token t_prev) {
    if (!mtp || !mtp->sched || !mtp->gf || !mtp->state_inp_h) {
        return nullptr;
    }

    if (h_last != nullptr) {
        ggml_backend_tensor_set(mtp->state_inp_h, h_last, 0, (size_t) mtp->n_embd * sizeof(float));
    } else if (mtp->has_state_hidden && mtp->state_hidden) {
        ggml_backend_tensor_copy(mtp->state_hidden, mtp->state_inp_h);
    } else {
        fprintf(stderr, "%s: h_last is nullptr and no prior MTP hidden state exists\n", __func__);
        return nullptr;
    }

    ggml_backend_tensor_set(mtp->inp_token, &t_prev, 0, sizeof(llama_token));

    enum ggml_status status = ggml_backend_sched_graph_compute(mtp->sched, mtp->gf);
    if (status != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "%s: graph computation failed with status %d\n", __func__, (int) status);
        return nullptr;
    }

    ggml_backend_tensor_get(mtp->out_logits, mtp->logits_buf.data(), 0, (size_t) mtp->n_vocab * sizeof(float));

    // Keep hidden state resident on device; host hidden_buf is populated lazily on demand.
    ggml_backend_tensor_copy(mtp->out_hidden, mtp->state_hidden);
    mtp->has_state_hidden = true;
    mtp->hidden_buf_dirty = true;

    return mtp->logits_buf.data();
}

static int llama_mtp_draft_chain_impl(
        llama_mtp     * mtp,
        const float        * h_last_host,
        struct ggml_tensor * h_last_tensor,
        llama_token     seed_token,
        int                  n_steps,
        llama_token   * out_tokens,
        float              * out_probs) {
    if (!mtp || !mtp->state_inp_h || n_steps < 1 || !out_tokens) {
        return 0;
    }
    if (!h_last_host && !h_last_tensor && !mtp->has_state_hidden) {
        fprintf(stderr, "%s: no hidden state provided and no prior device-resident state exists\n", __func__);
        return 0;
    }

    const bool want_probs = (out_probs != nullptr);
    if (!ensure_chain_graph(mtp, n_steps, want_probs)) {
        return 0;
    }

    if (h_last_tensor != nullptr) {
        if (h_last_tensor->type != GGML_TYPE_F32 ||
            ggml_nelements(h_last_tensor) != (int64_t) mtp->n_embd ||
            !ggml_is_contiguous(h_last_tensor)) {
            fprintf(stderr, "%s: h_last_tensor must be contiguous F32 with %d elements\n",
                    __func__, mtp->n_embd);
            return 0;
        }
        if (h_last_tensor->buffer && mtp_same_layout(h_last_tensor, mtp->state_inp_h)) {
            ggml_backend_tensor_copy(h_last_tensor, mtp->state_inp_h);
        } else if (h_last_tensor->buffer) {
            std::vector<float> tmp((size_t) mtp->n_embd);
            ggml_backend_tensor_get(h_last_tensor, tmp.data(), 0, tmp.size() * sizeof(float));
            ggml_backend_tensor_set(mtp->state_inp_h, tmp.data(), 0, tmp.size() * sizeof(float));
        } else if (h_last_tensor->data) {
            ggml_backend_tensor_set(mtp->state_inp_h, h_last_tensor->data, 0,
                                    (size_t) mtp->n_embd * sizeof(float));
        } else {
            fprintf(stderr, "%s: h_last_tensor has neither buffer nor data\n", __func__);
            return 0;
        }
    } else if (h_last_host != nullptr) {
        ggml_backend_tensor_set(mtp->state_inp_h, h_last_host, 0,
                                (size_t) mtp->n_embd * sizeof(float));
    } else {
        ggml_backend_tensor_copy(mtp->state_hidden, mtp->state_inp_h);
    }

    ggml_backend_tensor_set(mtp->chain_inp_token, &seed_token, 0, sizeof(llama_token));

    enum ggml_status status = ggml_backend_sched_graph_compute(mtp->sched_chain, mtp->gf_chain);
    if (status != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "%s: chain graph computation failed with status %d\n", __func__, (int) status);
        return 0;
    }

    for (int s = 0; s < n_steps; ++s) {
        ggml_backend_tensor_get(mtp->chain_out_tokens[(size_t) s], &out_tokens[s], 0, sizeof(llama_token));
        if (want_probs && mtp->chain_out_probs[(size_t) s]) {
            ggml_backend_tensor_get(mtp->chain_out_probs[(size_t) s], &out_probs[s], 0, sizeof(float));
        }
    }

    ggml_backend_tensor_copy(mtp->chain_out_hidden, mtp->state_hidden);
    mtp->has_state_hidden = true;
    mtp->hidden_buf_dirty = true;

    return n_steps;
}

int llama_mtp_draft_chain(
        llama_mtp   * mtp,
        const float      * h_last,
        llama_token   seed_token,
        int                n_steps,
        llama_token * out_tokens,
        float            * out_probs) {
    return llama_mtp_draft_chain_impl(mtp, h_last, nullptr, seed_token, n_steps, out_tokens, out_probs);
}

int llama_mtp_draft_chain_tensor(
        llama_mtp     * mtp,
        struct ggml_tensor * h_last_tensor,
        llama_token     seed_token,
        int                  n_steps,
        llama_token   * out_tokens,
        float              * out_probs) {
    return llama_mtp_draft_chain_impl(mtp, nullptr, h_last_tensor, seed_token, n_steps, out_tokens, out_probs);
}

float * llama_mtp_get_hidden(llama_mtp * mtp) {
    if (!mtp) {
        return nullptr;
    }
    if (mtp->has_state_hidden && mtp->hidden_buf_dirty && mtp->state_hidden) {
        ggml_backend_tensor_get(mtp->state_hidden, mtp->hidden_buf.data(), 0,
                                (size_t) mtp->n_embd * sizeof(float));
        mtp->hidden_buf_dirty = false;
    }
    return mtp->hidden_buf.data();
}

struct ggml_tensor * llama_mtp_get_hidden_tensor(llama_mtp * mtp) {
    if (!mtp || !mtp->has_state_hidden) {
        return nullptr;
    }
    return mtp->state_hidden;
}
