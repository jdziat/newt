#include "llama-mtp.h"
#include "llama-model.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <vector>
#include <cstring>
#include <cstdio>

struct llama_mtp {
    const llama_model * model;
    int mtp_layer_idx;

    int n_embd;
    int n_vocab;

    // GGML resources
    ggml_backend_t backend   = nullptr;
    ggml_gallocr_t alloc     = nullptr;
    ggml_context * ctx_ggml  = nullptr;
    ggml_cgraph  * gf        = nullptr;

    // Input/output tensors (pointers into the graph)
    ggml_tensor * inp_h_last = nullptr;  // input: hidden state [n_embd]
    ggml_tensor * inp_token  = nullptr;  // input: token id [1]
    ggml_tensor * out_logits = nullptr;  // output: logits [n_vocab]
    ggml_tensor * out_hidden = nullptr;  // output: hidden after eh_proj [n_embd]

    // Output buffers
    std::vector<float> logits_buf;
    std::vector<float> hidden_buf;
};

// Build the GGML computation graph for the MTP forward pass.
//
// The MTP layer computes:
//   e = RMSNorm(embed_tokens[t_prev])     using nextn.enorm
//   h = RMSNorm(h_last)                   using nextn.hnorm
//   x = eh_proj(concat(e, h))             linear [2*n_embd] -> [n_embd]
//   logits = output_head(norm(x))          using shared_head_norm + shared_head_head
//
static bool build_mtp_graph(llama_mtp * mtp) {
    const auto & hparams = mtp->model->hparams;
    const auto & layer   = mtp->model->layers[mtp->mtp_layer_idx];
    const auto & nextn   = layer.nextn;
    const int n_embd     = mtp->n_embd;

    // Determine which embedding and head weights to use (with fallbacks)
    ggml_tensor * tok_embd = nextn.embed_tokens ? nextn.embed_tokens : mtp->model->tok_embd;
    ggml_tensor * output_w = nextn.shared_head_head ? nextn.shared_head_head : mtp->model->output;
    float norm_eps         = hparams.f_norm_rms_eps;

    // Validate required tensors
    if (!nextn.eh_proj) {
        fprintf(stderr, "%s: missing required tensor nextn.eh_proj\n", __func__);
        return false;
    }
    if (!nextn.enorm) {
        fprintf(stderr, "%s: missing required tensor nextn.enorm\n", __func__);
        return false;
    }
    if (!nextn.hnorm) {
        fprintf(stderr, "%s: missing required tensor nextn.hnorm\n", __func__);
        return false;
    }
    if (!tok_embd) {
        fprintf(stderr, "%s: missing embedding tensor (neither nextn.embed_tokens nor model tok_embd)\n", __func__);
        return false;
    }
    if (!output_w) {
        fprintf(stderr, "%s: missing output head tensor (neither nextn.shared_head_head nor model output)\n", __func__);
        return false;
    }

    // Create a context with enough overhead for graph nodes.
    // The MTP graph is small: ~20 tensor nodes is more than enough.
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

    // --- Inputs ---
    // h_last: the main model's final hidden state [n_embd]
    ggml_tensor * h_last = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_embd);
    ggml_set_name(h_last, "h_last");
    ggml_set_input(h_last);

    // token: the last sampled token ID [1]
    ggml_tensor * token = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1);
    ggml_set_name(token, "token");
    ggml_set_input(token);

    // --- Step 1: e = enorm(embed_tokens[t_prev]) ---
    // ggml_get_rows: tok_embd [n_embd, n_vocab], token [1] -> [n_embd, 1]
    ggml_tensor * e = ggml_get_rows(ctx0, tok_embd, token);
    e = ggml_rms_norm(ctx0, e, norm_eps);
    e = ggml_mul(ctx0, e, nextn.enorm);

    // --- Step 2: h = hnorm(h_last) ---
    ggml_tensor * h = ggml_rms_norm(ctx0, h_last, norm_eps);
    h = ggml_mul(ctx0, h, nextn.hnorm);

    // --- Step 3: x = eh_proj(concat(e, h)) ---
    // Both e and h are [n_embd, 1] (or [n_embd] reshaped).
    // Reshape to 2D so ggml_concat works along dim 0.
    e = ggml_reshape_2d(ctx0, e, n_embd, 1);
    h = ggml_reshape_2d(ctx0, h, n_embd, 1);
    ggml_tensor * cat = ggml_concat(ctx0, e, h, 0);  // [2*n_embd, 1]

    // ggml_mul_mat: eh_proj [2*n_embd, n_embd], cat [2*n_embd, 1] -> [n_embd, 1]
    ggml_tensor * x = ggml_mul_mat(ctx0, nextn.eh_proj, cat);
    ggml_set_name(x, "mtp_hidden");

    // --- Step 4: logits = head(norm(x)) ---
    ggml_tensor * logits;
    if (nextn.shared_head_norm) {
        ggml_tensor * normed = ggml_rms_norm(ctx0, x, norm_eps);
        normed = ggml_mul(ctx0, normed, nextn.shared_head_norm);
        logits = ggml_mul_mat(ctx0, output_w, normed);
    } else {
        logits = ggml_mul_mat(ctx0, output_w, x);
    }
    ggml_set_name(logits, "mtp_logits");

    // Mark outputs so the allocator knows to keep them
    ggml_set_output(logits);
    ggml_set_output(x);

    ggml_build_forward_expand(gf, logits);

    mtp->ctx_ggml   = ctx0;
    mtp->gf         = gf;
    mtp->inp_h_last = h_last;
    mtp->inp_token  = token;
    mtp->out_logits = logits;
    mtp->out_hidden = x;

    return true;
}

bool llama_model_has_mtp(const llama_model * model) {
    return model != nullptr && model->hparams.nextn_predict_layers > 0;
}

llama_mtp * llama_mtp_init(const llama_model * model) {
    if (!llama_model_has_mtp(model)) {
        return nullptr;
    }

    auto * mtp = new llama_mtp;
    mtp->model         = model;
    mtp->n_embd        = (int)model->hparams.n_embd;
    mtp->n_vocab       = (int)model->vocab.n_tokens();
    mtp->mtp_layer_idx = (int)(model->hparams.n_layer - model->hparams.nextn_predict_layers);

    mtp->logits_buf.resize(mtp->n_vocab);
    mtp->hidden_buf.resize(mtp->n_embd);

    // Build the computation graph
    if (!build_mtp_graph(mtp)) {
        fprintf(stderr, "%s: failed to build MTP graph\n", __func__);
        delete mtp;
        return nullptr;
    }

    // Use CPU backend for the MTP mini-decoder (the graph is trivially small)
    mtp->backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!mtp->backend) {
        fprintf(stderr, "%s: failed to initialize CPU backend\n", __func__);
        ggml_free(mtp->ctx_ggml);
        delete mtp;
        return nullptr;
    }

    // Create graph allocator with the backend's default buffer type
    mtp->alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(mtp->backend));
    if (!mtp->alloc) {
        fprintf(stderr, "%s: failed to create graph allocator\n", __func__);
        ggml_backend_free(mtp->backend);
        ggml_free(mtp->ctx_ggml);
        delete mtp;
        return nullptr;
    }

    // Reserve and allocate memory for the graph
    if (!ggml_gallocr_reserve(mtp->alloc, mtp->gf) ||
        !ggml_gallocr_alloc_graph(mtp->alloc, mtp->gf)) {
        fprintf(stderr, "%s: failed to allocate MTP graph\n", __func__);
        ggml_gallocr_free(mtp->alloc);
        ggml_backend_free(mtp->backend);
        ggml_free(mtp->ctx_ggml);
        delete mtp;
        return nullptr;
    }

    fprintf(stderr, "%s: MTP module initialized (n_embd=%d, n_vocab=%d, layer=%d)\n",
            __func__, mtp->n_embd, mtp->n_vocab, mtp->mtp_layer_idx);

    return mtp;
}

void llama_mtp_free(llama_mtp * mtp) {
    if (!mtp) {
        return;
    }

    if (mtp->alloc) {
        ggml_gallocr_free(mtp->alloc);
    }
    if (mtp->backend) {
        ggml_backend_free(mtp->backend);
    }
    if (mtp->ctx_ggml) {
        ggml_free(mtp->ctx_ggml);
    }

    delete mtp;
}

float * llama_mtp_eval(llama_mtp * mtp, const float * h_last, llama_token t_prev) {
    if (!mtp) {
        return nullptr;
    }

    // Set input data
    ggml_backend_tensor_set(mtp->inp_h_last, h_last, 0, mtp->n_embd * sizeof(float));
    ggml_backend_tensor_set(mtp->inp_token,  &t_prev, 0, sizeof(llama_token));

    // Compute the graph
    enum ggml_status status = ggml_backend_graph_compute(mtp->backend, mtp->gf);
    if (status != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "%s: graph computation failed with status %d\n", __func__, (int)status);
        return nullptr;
    }

    // Extract outputs
    ggml_backend_tensor_get(mtp->out_logits, mtp->logits_buf.data(), 0, mtp->n_vocab * sizeof(float));
    ggml_backend_tensor_get(mtp->out_hidden, mtp->hidden_buf.data(), 0, mtp->n_embd  * sizeof(float));

    return mtp->logits_buf.data();
}

float * llama_mtp_get_hidden(llama_mtp * mtp) {
    if (!mtp) {
        return nullptr;
    }
    return mtp->hidden_buf.data();
}
