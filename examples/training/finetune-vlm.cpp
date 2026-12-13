#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"

#include "mtmd.h"
#include "clip.h"
#include "llama-adapter.h"

#include "vlm-dataset.h"
#include "vlm-training.h"

// Access tok_embd from the internal model struct.
// We do NOT modify llama-model.h -- only read it to access tok_embd.
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wkeyword-macro"
#endif
#define private public
#define protected public
#include "llama-model.h"
#undef private
#undef protected
#ifdef __clang__
#pragma clang diagnostic pop
#endif

#include <cpp-httplib/httplib.h>
#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>

#if defined(_MSC_VER)
#pragma warning(disable: 4244 4267)  // possible loss of data
#endif

// LoRA-only param filter: reject all base model tensors so that only LoRA A/B
// tensors (created by llama_opt_init's internal LoRA marking) are trained.
static bool lora_only_param_filter(const struct ggml_tensor * /*tensor*/, void * /*userdata*/) {
    return false;
}

int main(int argc, char ** argv) {
    common_params params;
    params.escape = false;

    // Parse vision-specific args before common_params_parse, then strip them
    // from argv so that common_params_parse does not reject them as unknown.
    int vision_lora_rank  = 0;
    float vision_lora_alpha = 0.0f;
    std::string vision_lora_out;  // path to save vision LoRA
    std::string vision_lora_in;   // path to load pre-trained vision LoRA
    int llm_lora_rank  = 0;       // rank for creating new LLM LoRA (0 = disabled)
    float llm_lora_alpha = 0.0f;  // alpha for new LLM LoRA (default = rank)
    bool full_finetune = false;
    bool freeze_vision = false;
    int router_port = 0;          // router port for free/restore VRAM (0 = disabled)

    std::vector<char *> filtered_argv;
    filtered_argv.push_back(argv[0]);
    for (int i = 1; i < argc; i++) {
        if ((strcmp(argv[i], "--vision-lora-rank") == 0 ||
             strcmp(argv[i], "--vision-lora-alpha") == 0 ||
             strcmp(argv[i], "--vision-lora-out") == 0 ||
             strcmp(argv[i], "--vision-lora-in") == 0 ||
             strcmp(argv[i], "--lora-rank") == 0 ||
             strcmp(argv[i], "--lora-alpha") == 0 ||
             strcmp(argv[i], "--router-port") == 0) && i + 1 < argc) {
            if (strcmp(argv[i], "--vision-lora-rank") == 0) {
                vision_lora_rank = std::atoi(argv[i + 1]);
            } else if (strcmp(argv[i], "--vision-lora-alpha") == 0) {
                vision_lora_alpha = (float)std::atof(argv[i + 1]);
            } else if (strcmp(argv[i], "--vision-lora-out") == 0) {
                vision_lora_out = argv[i + 1];
            } else if (strcmp(argv[i], "--vision-lora-in") == 0) {
                vision_lora_in = argv[i + 1];
            } else if (strcmp(argv[i], "--lora-rank") == 0) {
                llm_lora_rank = std::atoi(argv[i + 1]);
            } else if (strcmp(argv[i], "--lora-alpha") == 0) {
                llm_lora_alpha = (float)std::atof(argv[i + 1]);
            } else if (strcmp(argv[i], "--router-port") == 0) {
                router_port = std::atoi(argv[i + 1]);
            }
            i++; // skip value
            continue;
        }
        if (strcmp(argv[i], "--full-finetune") == 0) {
            full_finetune = true;
            continue;
        }
        if (strcmp(argv[i], "--freeze-vision") == 0) {
            freeze_vision = true;
            continue;
        }
        filtered_argv.push_back(argv[i]);
    }
    int filtered_argc = (int)filtered_argv.size();

    if (!common_params_parse(filtered_argc, filtered_argv.data(), params, LLAMA_EXAMPLE_FINETUNE)) {
        return 1;
    }

    // --- Validate required arguments ---

    if (params.mmproj.path.empty()) {
        LOG_ERR("%s: --mmproj is required for VLM fine-tuning\n", __func__);
        return 1;
    }

    if (params.prompt_file.empty()) {
        LOG_ERR("%s: -f <dataset.jsonl> is required for VLM fine-tuning\n", __func__);
        return 1;
    }

    // --- Force settings for training ---

    if (params.use_mmap) {
        LOG_INF("%s: force disabling memory mapping because it would result in read-only pointers to the weights\n",
                __func__);
        params.use_mmap = false;
    }

    // When flash attention is disabled, the standard attention backward uses OUT_PROD
    // for dK/dV gradients, which requires F32 on CUDA. Force F32 KV cache in that case.
    if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
        if (params.cache_type_k != GGML_TYPE_F32) {
            LOG_INF("%s: force changing k cache type to f32 (OUT_PROD requires F32 without flash attention)\n", __func__);
            params.cache_type_k = GGML_TYPE_F32;
        }
        if (params.cache_type_v != GGML_TYPE_F32) {
            LOG_INF("%s: force changing v cache type to f32 (OUT_PROD requires F32 without flash attention)\n", __func__);
            params.cache_type_v = GGML_TYPE_F32;
        }
    }

    // --- Free VRAM on router (if requested) ---

    std::vector<std::string> freed_models;
    if (router_port > 0) {
        try {
            httplib::Client cli("127.0.0.1", router_port);
            cli.set_connection_timeout(10, 0);
            cli.set_read_timeout(120, 0);
            auto result = cli.Post("/models/free-vram", "", "application/json");
            if (result && result->status == 200) {
                auto resp = nlohmann::json::parse(result->body);
                for (const auto & m : resp.value("unloaded", nlohmann::json::array())) {
                    freed_models.push_back(m.get<std::string>());
                }
                LOG_INF("%s: freed VRAM by unloading %zu router models\n", __func__, freed_models.size());
            } else {
                LOG_WRN("%s: free-vram request failed (status %d)\n", __func__,
                        result ? result->status : -1);
            }
        } catch (const std::exception & e) {
            LOG_WRN("%s: free-vram request failed: %s\n", __func__, e.what());
        }
    }

    // --- Initialize backends and load model ---

    common_init();
    llama_backend_init();
    llama_numa_init(params.numa);

    auto llama_init = common_init_from_params(params);
    auto * model = llama_init->model();
    auto * ctx   = llama_init->context();

    if (model == NULL) {
        LOG_ERR("%s: unable to load model\n", __func__);
        return 1;
    }

    // print system information
    {
        LOG_INF("\n");
        LOG_INF("%s\n", common_params_get_system_info(params).c_str());
    }

    // --- Initialize mtmd vision context ---

    mtmd_context_params mparams = mtmd_context_params_default();
    // Streaming mode encodes images on-the-fly during training. The clip
    // encoder's ggml_backend_sched and the LLM training's ggml_opt allocator
    // both hold GPU buffers permanently. On unified memory GPUs (e.g., gfx1100)
    // this causes GPU page faults from address space conflicts. Force CPU
    // encoding so the GPU is used exclusively for LLM training.
    mparams.use_gpu   = false;
    mparams.n_threads = params.cpuparams.n_threads;

    mtmd_context * mtmd_ctx = mtmd_init_from_file(
        params.mmproj.path.c_str(), model, mparams);

    if (mtmd_ctx == NULL) {
        LOG_ERR("%s: failed to initialize mtmd context from %s\n",
                __func__, params.mmproj.path.c_str());
        llama_backend_free();
        return 1;
    }

    LOG_INF("%s: loaded vision projector from %s\n", __func__, params.mmproj.path.c_str());

    // --- Create or load vision LoRA adapter (optional) ---
    llama_adapter_lora * vision_lora = nullptr;
    if (!vision_lora_in.empty()) {
        // Load pre-trained vision LoRA from file
        struct clip_ctx * clip = mtmd_get_clip_ctx_v(mtmd_ctx);
        if (!clip) {
            LOG_ERR("%s: failed to get clip context from mtmd\n", __func__);
            mtmd_free(mtmd_ctx);
            llama_backend_free();
            return 1;
        }

        vision_lora = clip_adapter_lora_load(clip, vision_lora_in.c_str(), 1.0f);
        if (!vision_lora) {
            LOG_ERR("%s: failed to load vision LoRA from %s\n", __func__, vision_lora_in.c_str());
            mtmd_free(mtmd_ctx);
            llama_backend_free();
            return 1;
        }
        LOG_INF("%s: loaded vision LoRA from %s (%u weight pairs)\n",
                __func__, vision_lora_in.c_str(), (uint32_t)vision_lora->ab_map.size());
    } else if (vision_lora_rank > 0) {
        // Create new vision LoRA with random initialization
        struct clip_ctx * clip = mtmd_get_clip_ctx_v(mtmd_ctx);
        if (!clip) {
            LOG_ERR("%s: failed to get clip context from mtmd\n", __func__);
            mtmd_free(mtmd_ctx);
            llama_backend_free();
            return 1;
        }

        const char * targets[] = {
            "attn_q", "attn_k", "attn_v", "attn_out",
            "ffn_up", "ffn_gate", "ffn_down",
        };

        float alpha = vision_lora_alpha > 0 ? vision_lora_alpha : (float)vision_lora_rank;
        vision_lora = clip_adapter_lora_create(clip, vision_lora_rank, alpha,
            targets, 7, nullptr);

        if (!vision_lora) {
            LOG_ERR("%s: failed to create vision LoRA adapter\n", __func__);
            mtmd_free(mtmd_ctx);
            llama_backend_free();
            return 1;
        }

        clip_set_lora(clip, vision_lora, 1.0f);
        LOG_INF("%s: created vision LoRA (rank=%d, alpha=%.1f) with %u weight pairs\n",
                __func__, vision_lora_rank, alpha, (uint32_t)vision_lora->ab_map.size());
    }

    // --- Load JSONL dataset ---

    vlm_dataset_config ds_config;
    ds_config.jsonl_path = params.prompt_file;
    ds_config.val_split  = params.val_split;
    ds_config.test_split = 0.0f;  // no test split for training binary
    ds_config.seed       = 42;

    vlm_training_dataset dataset = vlm_dataset_load(ds_config);

    if (dataset.train.empty()) {
        LOG_ERR("%s: no training samples loaded from %s\n",
                __func__, params.prompt_file.c_str());
        mtmd_free(mtmd_ctx);
        llama_backend_free();
        return 1;
    }

    LOG_INF("%s: dataset: %zu train, %zu val samples\n",
            __func__, dataset.train.size(), dataset.val.size());

    // --- Prepare for streaming training ---
    // Samples are encoded on-the-fly during training (one at a time) to avoid
    // loading all embeddings into memory. For 1000 samples with DeepStack
    // (8192-dim embeddings), pre-encoding would require ~100 GB of RAM.

    const llama_vocab * vocab = llama_model_get_vocab(model);

    // Get the token embedding tensor for text embedding lookup during encoding
    const struct ggml_tensor * tok_embd = model->tok_embd;
    if (!tok_embd) {
        LOG_ERR("%s: model has no token embedding tensor (tok_embd)\n", __func__);
        mtmd_free(mtmd_ctx);
        llama_backend_free();
        return 1;
    }

    LOG_INF("%s: token embedding table: type=%s, shape=[%lld, %lld]\n",
            __func__, ggml_type_name(tok_embd->type),
            (long long)tok_embd->ne[0], (long long)tok_embd->ne[1]);

    // Extract clip_ctx for vision backward passes (if needed)
    struct clip_ctx * clip_for_training = nullptr;
    if (vision_lora || (full_finetune && !freeze_vision)) {
        clip_for_training = mtmd_get_clip_ctx_v(mtmd_ctx);
        LOG_INF("%s: keeping vision context alive for vision backward passes\n", __func__);
    }

    // --- Initialize optimizer ---
    // Use LoRA param filter: only train LoRA A/B parameters, not the base model.

    // Verify at least one LoRA adapter (LLM or vision) is configured for training
    if (!full_finetune && params.lora_adapters.empty() && llm_lora_rank <= 0 && !vision_lora) {
        LOG_ERR("%s: no training method configured -- use --lora, --lora-rank, --vision-lora-rank, or --full-finetune\n", __func__);
        llama_backend_free();
        return 1;
    }

    // Create new LLM LoRA adapter when --lora-rank is specified (instead of loading from file)
    llama_adapter_lora * created_llm_lora = nullptr;
    if (llm_lora_rank > 0 && !full_finetune) {
        const char * llm_targets[] = {
            "attn_q", "attn_k", "attn_v", "attn_output",
            "ffn_up", "ffn_gate", "ffn_down",
        };
        float alpha = llm_lora_alpha > 0 ? llm_lora_alpha : (float)llm_lora_rank;
        created_llm_lora = llama_adapter_lora_create(model, llm_lora_rank, alpha,
            llm_targets, 7, nullptr);
        if (!created_llm_lora) {
            LOG_ERR("%s: failed to create LLM LoRA adapter (rank=%d)\n", __func__, llm_lora_rank);
            llama_backend_free();
            return 1;
        }
        llama_set_adapter_lora(ctx, created_llm_lora, 1.0f);
        LOG_INF("%s: created LLM LoRA (rank=%d, alpha=%.1f)\n",
                __func__, llm_lora_rank, (double)alpha);
    }

    // When only vision LoRA is used (no --lora and no --lora-rank), create a minimal
    // rank-1 LLM LoRA so that ggml_opt has at least one PARAM for backward graph construction.
    // The LLM LoRA weights remain near-zero (initialized B=0) and are not saved.
    llama_adapter_lora * dummy_llm_lora = nullptr;
    if (!full_finetune && params.lora_adapters.empty() && !created_llm_lora && vision_lora) {
        LOG_INF("%s: no LLM LoRA -- creating minimal rank-1 LLM LoRA for gradient flow\n", __func__);
        const char * dummy_targets[] = { "attn_q" };
        dummy_llm_lora = llama_adapter_lora_create(model, 1, 1.0f, dummy_targets, 1, nullptr);
        if (!dummy_llm_lora) {
            LOG_ERR("%s: failed to create dummy LLM LoRA\n", __func__);
            llama_backend_free();
            return 1;
        }
        llama_set_adapter_lora(ctx, dummy_llm_lora, 1.0f);
    }

    struct lr_opt & lr = params.lr;
    LOG_INF("-optimizer %s -lr0 %.2g -wd %.2g -lr-min %.2g -min-epochs %.2g -epochs %d -val %.2g\n",
            ggml_opt_optimizer_name(params.optimizer), (double) lr.lr0, (double) lr.wd,
            (double) lr.lr_min, (double) lr.decay_epochs,
            (unsigned) lr.epochs, (double) params.val_split);

    struct llama_opt_params lopt_params{
        /*n_ctx_train     =*/0,
        /*param_filter    =*/full_finetune ? llama_opt_param_filter_all : lora_only_param_filter,
        /*param_filter_ud =*/nullptr,
        /*get_opt_pars    =*/common_opt_lr_pars,
        /*get_opt_pars_ud =*/&params.lr,
        /*optimizer_type  =*/params.optimizer,
        /*gradient_checkpointing =*/params.gradient_checkpointing,
        /*max_grad_norm   =*/1.0f,
        /*n_batch_attn    =*/0,
    };
    llama_opt_init(ctx, model, lopt_params);

    LOG_INF("%s: training on %zu samples, validating on %zu samples (streaming mode)\n",
            __func__, dataset.train.size(), dataset.val.size());

    // --- Training loop ---
    // Uses streaming encoding: each sample's image is encoded through the vision
    // tower on-the-fly, used for one training step, then discarded.

    // Set up optional vision training parameters (LoRA or full finetune)
    vlm_vision_training_params vision_train_params;
    const vlm_vision_training_params * vtp = nullptr;
    if (!freeze_vision && clip_for_training) {
        vision_train_params.clip      = clip_for_training;
        vision_train_params.vision_lr = lr.lr0;
        vision_train_params.n_threads = params.cpuparams.n_threads;
        vision_train_params.full_finetune = full_finetune && !vision_lora;
        vtp = &vision_train_params;
        LOG_INF("%s: vision %s training enabled (lr=%.2e)\n",
                __func__, vision_train_params.full_finetune ? "full" : "LoRA",
                (double)vision_train_params.vision_lr);
    }

    ggml_opt_result_t result_train = ggml_opt_result_init();
    ggml_opt_result_t result_eval  = ggml_opt_result_init();

    for (lr.epoch = 0; lr.epoch < lr.epochs; ++lr.epoch) {
        LOG_INF("%s: === epoch %u / %u ===\n", __func__, lr.epoch + 1, lr.epochs);

        vlm_opt_epoch_streaming(ctx, dataset.train, dataset.val,
                      vocab, model, mtmd_ctx, tok_embd,
                      result_train, result_eval,
                      ggml_opt_epoch_callback_progress_bar,
                      ggml_opt_epoch_callback_progress_bar,
                      vtp);
        fprintf(stderr, "\n");

        // Log epoch results
        {
            double loss_train = 0.0, loss_val = 0.0;
            int64_t ndata_train = 0, ndata_val = 0;
            ggml_opt_result_ndata(result_train, &ndata_train);
            ggml_opt_result_ndata(result_eval,  &ndata_val);
            if (ndata_train > 0) {
                ggml_opt_result_loss(result_train, &loss_train, nullptr);
            }
            if (ndata_val > 0) {
                ggml_opt_result_loss(result_eval, &loss_val, nullptr);
            }
            LOG_INF("%s: epoch %u: train_loss=%.4f, val_loss=%.4f\n",
                    __func__, lr.epoch + 1, loss_train, loss_val);
        }

        // --- Per-epoch checkpoint ---
        {
            auto make_checkpoint_path = [](const std::string & base, int epoch) -> std::string {
                auto dot = base.rfind('.');
                if (dot != std::string::npos) {
                    return base.substr(0, dot) + "-epoch-" + std::to_string(epoch) + base.substr(dot);
                }
                return base + "-epoch-" + std::to_string(epoch);
            };

            const int epoch_num = (int)lr.epoch + 1;

            // Save LLM LoRA or full model checkpoint
            if (created_llm_lora) {
                std::string ckpt = make_checkpoint_path(params.out_file, epoch_num);
                if (llama_adapter_lora_save(created_llm_lora, model, ckpt.c_str())) {
                    LOG_INF("%s: checkpoint: saved LLM LoRA to %s\n", __func__, ckpt.c_str());
                } else {
                    LOG_ERR("%s: checkpoint: failed to save LLM LoRA to %s\n", __func__, ckpt.c_str());
                }
            } else {
                std::string ckpt = make_checkpoint_path(params.out_file, epoch_num);
                llama_model_save_to_file(model, ckpt.c_str());
                LOG_INF("%s: checkpoint: saved model to %s\n", __func__, ckpt.c_str());
            }

            // Save vision LoRA checkpoint
            if (vision_lora && !vision_lora_out.empty()) {
                std::string ckpt = make_checkpoint_path(vision_lora_out, epoch_num);
                struct clip_ctx * clip = mtmd_get_clip_ctx_v(mtmd_ctx);
                if (clip_adapter_lora_save(clip, ckpt.c_str())) {
                    LOG_INF("%s: checkpoint: saved vision LoRA to %s\n", __func__, ckpt.c_str());
                } else {
                    LOG_ERR("%s: checkpoint: failed to save vision LoRA to %s\n", __func__, ckpt.c_str());
                }
            }
        }

        ggml_opt_result_reset(result_train);
        ggml_opt_result_reset(result_eval);
    }

    ggml_opt_result_free(result_train);
    ggml_opt_result_free(result_eval);

    // --- Save model ---

    // Save LLM LoRA adapter if created via --lora-rank
    if (created_llm_lora) {
        LOG_INF("%s: saving LLM LoRA to %s\n", __func__, params.out_file.c_str());
        if (!llama_adapter_lora_save(created_llm_lora, model, params.out_file.c_str())) {
            LOG_ERR("%s: failed to save LLM LoRA to %s\n", __func__, params.out_file.c_str());
        }
    } else {
        LOG_INF("%s: saving model to %s\n", __func__, params.out_file.c_str());
        llama_model_save_to_file(model, params.out_file.c_str());
    }

    // Save vision model if full finetune was used
    if (full_finetune && !freeze_vision && clip_for_training) {
        std::string vision_out = params.out_file;
        auto dot = vision_out.rfind('.');
        if (dot != std::string::npos) {
            vision_out = vision_out.substr(0, dot) + "-mmproj" + vision_out.substr(dot);
        } else {
            vision_out += "-mmproj.gguf";
        }
        // TODO: implement clip_save_to_gguf() for full ViT weight saving
        LOG_INF("%s: vision model weights updated in-memory (save-to-gguf not yet implemented)\n", __func__);
        LOG_INF("%s: would save to: %s\n", __func__, vision_out.c_str());
    }

    // Save vision LoRA if requested
    if (vision_lora && !vision_lora_out.empty()) {
        struct clip_ctx * clip = mtmd_get_clip_ctx_v(mtmd_ctx);
        if (clip_adapter_lora_save(clip, vision_lora_out.c_str())) {
            LOG_INF("%s: vision LoRA saved to %s\n", __func__, vision_lora_out.c_str());
        } else {
            LOG_ERR("%s: failed to save vision LoRA to %s\n", __func__, vision_lora_out.c_str());
        }
    } else if (vision_lora) {
        LOG_WRN("%s: vision LoRA weights not saved (use --vision-lora-out to save)\n", __func__);
    }

    // --- Cleanup ---

    if (vision_lora) {
        // Clear LoRA from clip_ctx before freeing the adapter
        if (clip_for_training) {
            clip_set_lora(clip_for_training, nullptr, 0.0f);
        }
        delete vision_lora;
        vision_lora = nullptr;
    }

    // Free created LLM LoRA
    if (created_llm_lora) {
        llama_rm_adapter_lora(ctx, created_llm_lora);
        delete created_llm_lora;
        created_llm_lora = nullptr;
    }

    // Free dummy LLM LoRA if created for vision-only training
    if (dummy_llm_lora) {
        llama_rm_adapter_lora(ctx, dummy_llm_lora);
        delete dummy_llm_lora;
        dummy_llm_lora = nullptr;
    }

    // Free mtmd context if it was kept alive for vision LoRA training
    if (mtmd_ctx) {
        mtmd_free(mtmd_ctx);
        mtmd_ctx = nullptr;
    }

    llama_opt_cleanup(ctx);

    // --- Restore VRAM on router ---
    if (router_port > 0 && !freed_models.empty()) {
        try {
            nlohmann::json models_list = nlohmann::json::array();
            for (const auto & m : freed_models) {
                models_list.push_back(m);
            }
            nlohmann::json body = {{"models", models_list}};
            httplib::Client cli("127.0.0.1", router_port);
            cli.set_connection_timeout(10, 0);
            cli.set_read_timeout(300, 0);
            auto result = cli.Post("/models/restore-vram", body.dump(), "application/json");
            if (result && result->status == 200) {
                LOG_INF("%s: restored VRAM — reloaded %zu router models\n", __func__, freed_models.size());
            } else {
                LOG_WRN("%s: restore-vram request failed (status %d)\n", __func__,
                        result ? result->status : -1);
            }
        } catch (const std::exception & e) {
            LOG_WRN("%s: restore-vram request failed: %s\n", __func__, e.what());
        }
    }

    llama_backend_free();

    LOG_INF("%s: done\n", __func__);
    return 0;
}
