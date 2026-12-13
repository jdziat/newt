// VLM training epoch with embedding-mode batches.
//
// This file replicates the essential logic of llama_context::opt_epoch_iter()
// but uses embedding-mode batches (batch.embd) instead of token-mode batches
// (batch.token). This allows vision embeddings to flow through the forward pass
// at image positions, while text token embeddings are pre-looked-up from the
// model's token embedding table.
//
// We need access to private members of llama_context (opt_ctx, memory,
// balloc, gf_res_prev, etc.) because the training loop is deeply coupled to
// these internals. Rather than modifying src/ files, we use the private→public
// accessor pattern — a standard C++ technique for special-purpose tools that
// need deep integration without modifying the original class.
//
// NOTE: This file does NOT modify any files in src/. It only reads internal
// headers and accesses existing functionality.

#include "vlm-training.h"
#include "vlm-dataset.h"

// Access private members of llama_context for training integration.
// This is necessary because the training loop requires access to:
//   - opt_ctx (optimizer context)
//   - memory (KV cache)
//   - balloc (batch allocator)
//   - gf_res_prev (graph result for set_inputs)
//   - sched, backend_ptrs, etc.
// These are all private in llama_context.
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wkeyword-macro"
#endif
#define private public
#define protected public
#include "llama-context.h"
#undef private
#undef protected
#ifdef __clang__
#pragma clang diagnostic pop
#endif

#include "llama-batch.h"
#include "llama-model.h"

// Vision encoder headers for optional vision LoRA backward pass
#include "clip.h"
#include "stb/stb_image.h"

#include "ggml.h"
#include "ggml-opt.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <map>
#include <vector>

// Load an image from file, preprocess it for the clip model, and run
// clip_backward_lora_step to update vision LoRA parameters.
//
// embd_grad: gradient of LLM loss w.r.t. vision embeddings [n_visual_tokens * n_embd]
// Returns true on success.
static bool vlm_vision_backward_step(
        const vlm_vision_training_params & vp,
        const vlm_encoded_sample         & sample,
        const float                      * embd_grad) {

    if (!vp.clip || sample.image_path.empty() || sample.n_visual_tokens <= 0) {
        return false;
    }

    // Load raw image pixels using stb_image
    int nx = 0, ny = 0, nc = 0;
    unsigned char * pixels = stbi_load(sample.image_path.c_str(), &nx, &ny, &nc, 3);
    if (!pixels) {
        fprintf(stderr, "%s: failed to load image: %s\n", __func__, sample.image_path.c_str());
        return false;
    }

    // Build clip_image_u8 from raw pixels
    struct clip_image_u8 * u8_img = clip_image_u8_init();
    clip_build_img_from_pixels(pixels, nx, ny, u8_img);
    stbi_image_free(pixels);

    // Preprocess for the clip model (resize, normalize, etc.)
    struct clip_image_f32_batch * f32_batch = clip_image_f32_batch_init();
    if (!clip_image_preprocess(vp.clip, u8_img, f32_batch)) {
        fprintf(stderr, "%s: failed to preprocess image: %s\n", __func__, sample.image_path.c_str());
        clip_image_u8_free(u8_img);
        clip_image_f32_batch_free(f32_batch);
        return false;
    }
    clip_image_u8_free(u8_img);

    // Get the preprocessed image
    if (clip_image_f32_batch_n_images(f32_batch) == 0) {
        fprintf(stderr, "%s: preprocessing produced no images for: %s\n",
                __func__, sample.image_path.c_str());
        clip_image_f32_batch_free(f32_batch);
        return false;
    }

    struct clip_image_f32 * f32_img = clip_image_f32_get_img(f32_batch, 0);

    // Run clip backward: re-encodes image, builds proxy loss from embd_grad,
    // computes backward, applies optimizer update to vision parameters.
    bool ok;
    if (vp.full_finetune) {
        ok = clip_backward_full_step(
            vp.clip, vp.n_threads, f32_img,
            embd_grad, sample.n_visual_tokens, vp.vision_lr);
    } else {
        ok = clip_backward_lora_step(
            vp.clip, vp.n_threads, f32_img,
            embd_grad, sample.n_visual_tokens, vp.vision_lr);
    }

    clip_image_f32_batch_free(f32_batch);

    return ok;
}

// Process one VLM sample through a training step using embedding-mode batch.
//
// This mirrors llama_context::opt_epoch_iter() but:
//   - Creates an embedding-mode batch (batch.embd set, batch.token NULL)
//   - Fills the batch with pre-computed full embedding sequences
//   - Uses the embedding path (path 1) in build_inp_embd's forward_select
//   - Fills sparse labels from the sample's loss_mask
//   - (Optional) Extracts embedding gradients for vision LoRA backward
//
// The graph building, backward pass, and optimizer step are identical to
// the standard opt_epoch_iter — we're only changing how input data flows.
static void vlm_opt_iter(
        llama_context                   * ctx,
        const vlm_encoded_sample         & sample,
        ggml_opt_result_t                  result,
        ggml_opt_epoch_callback            callback,
        bool                               train,
        int64_t                            idata_in_loop,
        int64_t                            ndata_in_loop,
        int64_t                            t_loop_start,
        const vlm_vision_training_params * vision_params) {

    const int n_tokens = (int)sample.tokens.size();
    const int n_embd   = sample.n_embd;

    if (n_tokens == 0 || n_embd == 0) {
        return;
    }

    // Verify full embedding sequence
    const size_t expected_size = (size_t)n_tokens * n_embd;
    if (sample.embeddings.size() != expected_size) {
        fprintf(stderr, "%s: sample has %zu embedding floats, expected %zu. "
                "Call vlm_compute_full_embeddings() first.\n",
                __func__, sample.embeddings.size(), expected_size);
        return;
    }

    const bool do_vision_backward = train && vision_params && vision_params->clip
                                    && sample.n_visual_tokens > 0
                                    && sample.img_start_pos >= 0;

    const uint32_t n_ctx_train = llama_model_n_ctx_train(&ctx->model);
    const uint32_t n_batch     = std::min(ctx->n_batch(),  n_ctx_train);

    // Guard against samples longer than the batch size
    if ((uint32_t)n_tokens > n_batch) {
        fprintf(stderr, "%s: sample has %d tokens, exceeds n_batch=%u, skipping\n",
                __func__, n_tokens, n_batch);
        return;
    }

    assert(ctx->opt_ctx);

    const uint32_t n_ubatch    = std::min(ctx->n_ubatch(), n_batch);

    // Build labels: teacher-forcing shifted by 1.
    // Position i's label = token at position i+1 (if that position has loss).
    // Padding positions and non-loss positions get label=-1 (ignore).
    std::vector<llama_token> labels_sparse(n_tokens, -1);
    for (int i = 0; i < n_tokens - 1; i++) {
        // The label for position i is the token at position i+1,
        // but only if position i+1 is a completion token (has loss).
        if (sample.loss_mask[i + 1] > 0.0f) {
            labels_sparse[i] = sample.tokens[i + 1];
        }
    }

    // Clear KV cache for this sample
    ctx->memory->clear(true);

    // We process the sample in one batch (no chunking across n_ctx windows).
    // VLM samples are typically shorter than n_ctx.
    {
        // Create embedding-mode batch
        struct llama_batch batch = llama_batch_init(n_batch, n_embd, 1);
        batch.n_tokens = n_batch;

        // Fill embedding data for actual tokens
        memcpy(batch.embd, sample.embeddings.data(),
               (size_t)n_tokens * n_embd * sizeof(float));

        // Zero-fill padding positions
        if ((uint32_t)n_tokens < n_batch) {
            memset(batch.embd + (size_t)n_tokens * n_embd, 0,
                   ((size_t)n_batch - n_tokens) * n_embd * sizeof(float));
        }

        // Fill positions, seq_ids, logits
        for (uint32_t i = 0; i < n_batch; i++) {
            batch.pos[i]       = (llama_pos)i;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]    = 1;  // all positions output (for training)
        }

        // Initialize batch allocator
        const uint32_t batch_n_seq = LLAMA_MAX_SEQ;
        if (!ctx->balloc->init(batch, ctx->model.vocab, nullptr,
                               ctx->model.hparams.n_embd_inp(), batch_n_seq, true)) {
            fprintf(stderr, "%s: failed to initialize batch\n", __func__);
            llama_batch_free(batch);
            return;
        }

        const uint32_t n_tokens_all = ctx->balloc->get_n_tokens();
        ctx->n_queued_tokens += n_tokens_all;
        ctx->embd_seq.clear();

        uint32_t n_outputs_all = n_tokens_all;

        auto mctx = ctx->memory->init_batch(*ctx->balloc, n_ubatch, true);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            fprintf(stderr, "%s: could not initialize batch\n", __func__);
            llama_batch_free(batch);
            return;
        }

        // Reserve output buffer
        if (ctx->output_reserve(n_outputs_all) < n_outputs_all) {
            fprintf(stderr, "%s: could not reserve space for %u outputs\n",
                    __func__, n_outputs_all);
            llama_batch_free(batch);
            return;
        }

        uint32_t pos_batch = 0;
        do {
            const auto & ubatch = mctx->get_ubatch();

            ctx->n_outputs = ubatch.n_tokens;

            if (!mctx->apply()) {
                fprintf(stderr, "%s: failed to update memory context\n", __func__);
                break;
            }

            auto * res = ctx->gf_res_prev.get();

            if (!ctx->opt_graph_cached) {
                // FIRST TIME: build forward + backward graphs, cache for reuse.
                const auto gparams = ctx->graph_params(res, ubatch, mctx.get(), LLM_GRAPH_TYPE_DEFAULT);

                res->reset();

                auto * gf = ctx->model.build_graph(gparams);

                // When vision training is enabled, mark the embedding input
                // tensor as PARAM so the backward pass creates a gradient accumulator
                // for it. This lets us extract ∂L/∂embd after each training step.
                // The Adam optimizer will also create momentum buffers for this
                // tensor and update it, but since we overwrite it fresh each
                // iteration via set_inputs, the Adam update is harmless.
                //
                // For DeepStack models (Qwen3-VL), t_inp_embd is a non-contiguous
                // view [n_embd, n_tokens] into a wider [n_embd_inp, n_tokens] tensor.
                // We must mark the contiguous source tensor as PARAM, not the view,
                // because ggml_acc in the backward pass requires contiguous destinations.
                if (do_vision_backward && res->t_inp_embd) {
                    ggml_tensor * embd_param = res->t_inp_embd;
                    if (embd_param->view_src) {
                        embd_param = embd_param->view_src;
                    }
                    embd_param->flags |= GGML_TENSOR_FLAG_PARAM;
                }

                struct ggml_context * ctx_compute_opt;
                {
                    const int n_nodes = ggml_graph_n_nodes(gf);
                    const int bw_mult = ctx->cparams.gradient_checkpointing ? 4 : 3;
                    const size_t size_bw = n_nodes > 0 ? (size_t)n_nodes * bw_mult : (size_t)ggml_graph_size(gf) * bw_mult;
                    const size_t size_meta = 4*size_bw*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(size_bw, true);
                    struct ggml_init_params params = {
                        /*.mem_size   =*/ size_meta,
                        /*.mem_buffer =*/ nullptr,
                        /*.no_alloc   =*/ true,
                    };
                    ctx_compute_opt = ggml_init(params);
                }
                ggml_opt_prepare_alloc(ctx->opt_ctx, ctx_compute_opt, gf, res->get_inp_tokens(), res->get_logits());

                ggml_opt_set_reuse_graphs(ctx->opt_ctx, true);
                ggml_opt_alloc(ctx->opt_ctx, train);

                if (ggml_opt_alloc_failed(ctx->opt_ctx)) {
                    ggml_free(ctx_compute_opt);
                    ctx->opt_cached_ctx   = nullptr;
                    ctx->opt_graph_cached = false;
                    fprintf(stderr, "%s: training graph allocation failed (GPU OOM)\n", __func__);
                    llama_batch_free(batch);
                    return;
                }

                ctx->opt_cached_ctx   = ctx_compute_opt;
                ctx->opt_graph_cached = true;

                {
                    struct ggml_cgraph * train_graph = ggml_opt_allocated_graph(ctx->opt_ctx);
                    const int n_total = train_graph ? ggml_graph_n_nodes(train_graph) : 0;
                    fprintf(stderr, "%s: built VLM training graph (%d forward nodes, %d total nodes%s)\n",
                            __func__, ggml_graph_n_nodes(gf), n_total,
                            do_vision_backward ? ", vision grad enabled" : "");
                }
            } else {
                // CACHED: reuse backward/optimizer graphs from previous sample.
                const auto gparams = ctx->graph_params(res, ubatch, mctx.get(), LLM_GRAPH_TYPE_DEFAULT);
                for (auto & input : res->inputs) {
                    input->can_reuse(gparams);
                }
                ggml_opt_alloc(ctx->opt_ctx, train);
            }

            // Set input data on the graph tensors
            res->set_inputs(&ubatch);

            // Set labels (sparse cross-entropy)
            {
                struct ggml_tensor * labels = ggml_opt_labels(ctx->opt_ctx);
                const bool sparse_labels = (labels->type == GGML_TYPE_I32);

                if (sparse_labels) {
                    GGML_ASSERT(labels->ne[0] == (int64_t)n_ubatch);
                    std::vector<int32_t> label_buf(n_ubatch, -1);
                    for (uint32_t j = 0; j < n_ubatch; j++) {
                        const uint32_t ilabel = pos_batch + j;
                        if (ilabel < (uint32_t)n_tokens && ilabel < labels_sparse.size()) {
                            const llama_token label = labels_sparse[ilabel];
                            if (label >= 0) {
                                label_buf[j] = (int32_t)label;
                            }
                        }
                    }
                    ggml_backend_tensor_set(labels, label_buf.data(), 0, n_ubatch * sizeof(int32_t));
                } else {
                    GGML_ASSERT(labels->ne[1] == (int64_t)n_ubatch);
                    ggml_set_zero(labels);
                    const float onef = 1.0f;
                    for (uint32_t j = 0; j < n_ubatch; j++) {
                        const uint32_t ilabel = pos_batch + j;
                        if (ilabel < (uint32_t)n_tokens && ilabel < labels_sparse.size()) {
                            const llama_token label = labels_sparse[ilabel];
                            if (label < 0) continue;
                            GGML_ASSERT(label < labels->ne[0]);
                            ggml_backend_tensor_set(labels, &onef,
                                (j * labels->ne[0] + label) * sizeof(float), sizeof(float));
                        }
                    }
                }
            }

            // Forward + backward + optimizer step
            ggml_opt_eval(ctx->opt_ctx, result);
            if (ggml_opt_last_compute_status(ctx->opt_ctx) != GGML_STATUS_SUCCESS) {
                LLAMA_LOG_ERROR("%s: backend compute failed; stopping VLM training\n", __func__);
                llama_batch_free(batch);
                return;
            }

            // --- Vision backward pass ---
            // After the LLM forward+backward+optimizer step, the gradient accumulator
            // for the embedding input contains ∂L/∂embd. Extract the gradient at image
            // positions and propagate it through the vision encoder to update
            // vision parameters (LoRA or full finetune).
            //
            // For DeepStack models, we marked the view_src (contiguous n_embd_inp-wide
            // tensor) as PARAM, so we must look up the grad_acc for that same tensor.
            if (do_vision_backward && res->t_inp_embd) {
                ggml_tensor * embd_param = res->t_inp_embd;
                if (embd_param->view_src) {
                    embd_param = embd_param->view_src;
                }
                struct ggml_tensor * embd_grad_acc = ggml_opt_grad_acc(ctx->opt_ctx, embd_param);
                if (embd_grad_acc) {
                    // Extract gradient for image positions only
                    const int n_mmproj_embd = clip_n_mmproj_embd(vision_params->clip);
                    const int grad_embd_dim = (int)embd_grad_acc->ne[0];
                    const int n_vis = sample.n_visual_tokens;
                    const int img_start = sample.img_start_pos;

                    // The grad_acc has shape [n_embd_inp, n_batch] (contiguous).
                    // We need the gradient at image positions: [img_start, img_start + n_vis).
                    // clip_backward_*_step expects [n_vis * n_mmproj_embd] floats.
                    if (grad_embd_dim >= n_mmproj_embd && img_start >= 0 &&
                        img_start + n_vis <= (int)embd_grad_acc->ne[1]) {

                        std::vector<float> vis_grad(n_vis * n_mmproj_embd);

                        // Read gradient row by row (each row is one token's gradient)
                        // Only read the first n_mmproj_embd elements of each row
                        // (n_embd_inp may be larger due to DeepStack padding)
                        for (int t = 0; t < n_vis; t++) {
                            ggml_backend_tensor_get(
                                embd_grad_acc,
                                vis_grad.data() + t * n_mmproj_embd,
                                (size_t)(img_start + t) * grad_embd_dim * sizeof(float),
                                (size_t)n_mmproj_embd * sizeof(float));
                        }

                        vlm_vision_backward_step(*vision_params, sample, vis_grad.data());
                    }
                }
            }

            if (callback) {
                callback(train, ctx->opt_ctx, nullptr, result,
                         idata_in_loop + 1, ndata_in_loop, t_loop_start);
            }

            pos_batch += ubatch.n_tokens;
        } while (mctx->next());

        llama_batch_free(batch);
    }
}

void vlm_opt_epoch(
        struct llama_context                 * ctx,
        const std::vector<vlm_encoded_sample> & encoded_train,
        const std::vector<vlm_encoded_sample> & encoded_val,
        ggml_opt_result_t                       result_train,
        ggml_opt_result_t                       result_eval,
        ggml_opt_epoch_callback                 callback_train,
        ggml_opt_epoch_callback                 callback_eval,
        const vlm_vision_training_params      * vision_params) {

    const int64_t n_train = (int64_t)encoded_train.size();
    const int64_t n_val   = (int64_t)encoded_val.size();

    fprintf(stderr, "%s: training on %lld samples, validating on %lld samples",
            __func__, (long long)n_train, (long long)n_val);
    if (vision_params && vision_params->clip) {
        fprintf(stderr, " (vision %s lr=%.2e)",
                vision_params->full_finetune ? "full" : "LoRA",
                (double)vision_params->vision_lr);
    }
    fprintf(stderr, "\n");

    // Training pass
    int64_t t_loop_start = ggml_time_us();
    for (int64_t i = 0; i < n_train; i++) {
        vlm_opt_iter(ctx, encoded_train[i], result_train,
                     callback_train, true, i, n_train, t_loop_start,
                     vision_params);
        if (ggml_opt_last_compute_status(ctx->opt_ctx) != GGML_STATUS_SUCCESS) { return; }
    }

    // Validation pass (forward only, no backward — vision_params not passed)
    t_loop_start = ggml_time_us();
    for (int64_t i = 0; i < n_val; i++) {
        vlm_opt_iter(ctx, encoded_val[i], result_eval,
                     callback_eval, false, i, n_val, t_loop_start,
                     nullptr);
        if (ggml_opt_last_compute_status(ctx->opt_ctx) != GGML_STATUS_SUCCESS) { return; }
    }
}

void vlm_opt_epoch_streaming(
        struct llama_context              * ctx,
        const std::vector<vlm_training_sample> & train_samples,
        const std::vector<vlm_training_sample> & val_samples,
        const llama_vocab                 * vocab,
        const llama_model                 * model,
        mtmd_context                           * mtmd_ctx,
        const struct ggml_tensor               * tok_embd,
        ggml_opt_result_t                        result_train,
        ggml_opt_result_t                        result_eval,
        ggml_opt_epoch_callback                  callback_train,
        ggml_opt_epoch_callback                  callback_eval,
        const vlm_vision_training_params       * vision_params) {

    const int64_t n_train = (int64_t)train_samples.size();
    const int64_t n_val   = (int64_t)val_samples.size();

    fprintf(stderr, "%s: training on %lld samples, validating on %lld (streaming mode)",
            __func__, (long long)n_train, (long long)n_val);
    if (vision_params && vision_params->clip) {
        fprintf(stderr, " (vision %s lr=%.2e)",
                vision_params->full_finetune ? "full" : "LoRA",
                (double)vision_params->vision_lr);
    }
    fprintf(stderr, "\n");

    // Training pass — encode each sample on-the-fly
    int64_t t_loop_start = ggml_time_us();
    int n_failed = 0;
    for (int64_t i = 0; i < n_train; i++) {
        vlm_encoded_sample enc = vlm_encode_sample(train_samples[i], vocab, model, mtmd_ctx);
        if (enc.tokens.empty()) {
            n_failed++;
            continue;
        }
        if (!vlm_compute_full_embeddings(enc, tok_embd)) {
            n_failed++;
            continue;
        }

        vlm_opt_iter(ctx, enc, result_train, callback_train, true,
                     i, n_train, t_loop_start, vision_params);
        // enc destroyed here — embeddings freed immediately
    }
    if (n_failed > 0) {
        fprintf(stderr, "%s: %d/%lld training samples failed to encode\n",
                __func__, n_failed, (long long)n_train);
    }

    // Validation pass — encode on-the-fly, forward only
    t_loop_start = ggml_time_us();
    n_failed = 0;
    for (int64_t i = 0; i < n_val; i++) {
        vlm_encoded_sample enc = vlm_encode_sample(val_samples[i], vocab, model, mtmd_ctx);
        if (enc.tokens.empty()) {
            n_failed++;
            continue;
        }
        if (!vlm_compute_full_embeddings(enc, tok_embd)) {
            n_failed++;
            continue;
        }

        vlm_opt_iter(ctx, enc, result_eval, callback_eval, false,
                     i, n_val, t_loop_start, nullptr);
    }
    if (n_failed > 0) {
        fprintf(stderr, "%s: %d/%lld validation samples failed to encode\n",
                __func__, n_failed, (long long)n_val);
    }
}
