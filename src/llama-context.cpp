#include "llama-context.h"
#include "llama-model-saver.h"
#include "llama-dp.h"
#include "llama-ep.h"
#include "llama-tp-ops.h"
#include "llama-tp-cmd.h"

#include "llama-arch.h"
#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-memory.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-dsv4.h"
#include "llama-memory-recurrent.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-mmap.h"
#include "llama-model.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

//
// llama_context
//


// Tensor parallelism: calls that would change rank-0-only state (or return shard-partial state) are refused when the lockstep
// command layer is enabled (llama-tp-cmd.h lists them). They log the call's name and return the call's failure value.
#define TP_REFUSE_CTX(ctx, name, retval) \
    do { if (tp_cmd_layer * tp_l_ = tp_cmd_layer_for_context(ctx)) { tp_unsupported(tp_l_, name); return retval; } } while (0)
#define TP_REFUSE_MEM(mem, name, retval) \
    do { if (tp_cmd_layer * tp_l_ = tp_cmd_layer_for_memory(mem)) { tp_unsupported(tp_l_, name); return retval; } } while (0)

llama_context::llama_context(
        const llama_model & model,
              llama_context_params params) :
    model(model),
    balloc(std::make_unique<llama_batch_allocr>(model.hparams.n_pos_per_embd())) {
    // TODO warning when creating llama_context with awkward ctx size that is not a power of 2,
    //     may need to be backend-dependent
    LLAMA_LOG_INFO("%s: constructing llama_context\n", __func__);

    t_start_us = model.t_start_us;
    t_load_us  = model.t_load_us;

    const auto & hparams = model.hparams;

    if (model.arch == LLM_ARCH_DEEPSEEK4 && hparams.dsv4_dspark_only) {
        // a `convert --mtp-only` GGUF has the DSpark stages, the embedding and the head but none of the main layers: it can only be a draft
        throw std::runtime_error("deepseek4: this GGUF is a stage-only DSpark draft (deepseek4.dspark.only: it has no main layers); it cannot serve as a main model, "
                                 "load it as the draft of a full deepseek4 model");
    }

    cparams.gradient_checkpointing = false;   // the training flags are set by opt_init_common (they were read uninitialised before: graphs read cparams.training)
    cparams.training               = false;
    cparams.n_seq_max = std::max(1u, params.n_seq_max);
    if (cparams.n_seq_max > LLAMA_MAX_SEQ) {
        throw std::runtime_error("n_seq_max must be <= " + std::to_string(LLAMA_MAX_SEQ));
    }

    cparams.n_threads        = params.n_threads;
    cparams.n_threads_batch  = params.n_threads_batch;
    cparams.yarn_ext_factor  = params.yarn_ext_factor  >= 0.0f ? params.yarn_ext_factor  : hparams.yarn_ext_factor;
    cparams.yarn_attn_factor = params.yarn_attn_factor >= 0.0f ? params.yarn_attn_factor : hparams.yarn_attn_factor;
    cparams.yarn_beta_fast   = params.yarn_beta_fast   >= 0.0f ? params.yarn_beta_fast   : hparams.yarn_beta_fast;
    cparams.yarn_beta_slow   = params.yarn_beta_slow   >= 0.0f ? params.yarn_beta_slow   : hparams.yarn_beta_slow;
    cparams.embeddings       = params.embeddings;
    cparams.offload_kqv      = params.offload_kqv;
    cparams.no_perf          = params.no_perf;
    cparams.pooling_type     = params.pooling_type;
    cparams.warmup              = false;
    cparams.track_expert_usage  = false;

    cparams.n_ctx            = params.n_ctx           == 0    ? hparams.n_ctx_train           : params.n_ctx;
    cparams.rope_freq_base   = params.rope_freq_base  == 0.0f ? hparams.rope_freq_base_train  : params.rope_freq_base;
    cparams.rope_freq_scale  = params.rope_freq_scale == 0.0f ? hparams.rope_freq_scale_train : params.rope_freq_scale;

    cparams.n_ctx_orig_yarn  = params.yarn_orig_ctx    != 0 ? params.yarn_orig_ctx    :
                               hparams.n_ctx_orig_yarn != 0 ? hparams.n_ctx_orig_yarn :
                                                              hparams.n_ctx_train;

    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;

    // Initialize backend samplers here so they are part of the sampling graph
    // before the reserve passes run later in this function. This avoids a later
    // re-reserve when graph nodes change.
    if (params.samplers != nullptr && params.n_samplers > 0) {
        for (size_t i = 0; i < params.n_samplers; ++i) {
            const auto & config = params.samplers[i];

            if (llama_sampler_chain_get(config.sampler, -1) == nullptr) {
                throw std::runtime_error("the backend samplers must be of type llama_sampler_chain");
            }

            if (set_sampler(config.seq_id, config.sampler)) {
                const int n_samplers = llama_sampler_chain_n(config.sampler);

                LLAMA_LOG_INFO("%s: setting backend sampler for seq_id %d (n = %d)\n", __func__, config.seq_id, n_samplers);
            }
        }
    }

    auto rope_scaling_type = params.rope_scaling_type;
    if (rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED) {
        rope_scaling_type = hparams.rope_scaling_type_train;
    }

    if (rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_NONE) {
        cparams.rope_freq_scale = 1.0f; // never scale if scaling type is none
    }

    if (cparams.yarn_ext_factor < 0.0f) { // negative indicates 'not set'
        cparams.yarn_ext_factor = rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN ? 1.0f : 0.0f;
    }

    if (cparams.yarn_ext_factor != 0) {
        static auto get_mscale = [](float scale, float mscale) {
            return scale <= 1.0f ? 1.0f : (0.1f * mscale * logf(scale) + 1.0f);
        };

        const float factor = 1.0f / cparams.rope_freq_scale;

        // ref: https://github.com/huggingface/transformers/blob/6d00f6b0a5679c36510f203e4226e36f517c3032/src/transformers/modeling_rope_utils.py#L336-L348
        if (hparams.rope_yarn_log_mul != 0.0f) {
            // note: here we assume `mscale == 1.0f`
            // TODO: start reading the actual value of mscale and handle the case where it is not 1.0f
                  float mscale          = 1.0f;
            const float mscale_all_dims = hparams.rope_yarn_log_mul;

            // [TAG_DEEPSEEK2_YARN_LOG_MUL_FIX]
            // special-case DEEPSEEK v2:
            // https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat/blob/main/config.json#L42-L43
            if (model.arch == LLM_ARCH_DEEPSEEK2 && mscale_all_dims != 1.0f) {
                mscale = mscale_all_dims;
            }

            cparams.yarn_attn_factor = get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dims);

            LLAMA_LOG_WARN("%s: setting new yarn_attn_factor = %.4f (mscale == %.1f, mscale_all_dim = %.1f)\n",
                    __func__, cparams.yarn_attn_factor, mscale, mscale_all_dims);
        } else {
            cparams.yarn_attn_factor = get_mscale(factor, 1.0f);
        }

        // when YARN is applied with yarn_ext_factor != 0.0f, we need to cancel this factor:
        // https://github.com/ggml-org/llama.cpp/blob/a81a569577cc38b32558958b048228150be63eae/ggml/src/ggml-cpu/ops.cpp#L5541-L5544
        //
        // ref: https://github.com/ggml-org/llama.cpp/discussions/7416
        //      https://github.com/ggml-org/llama.cpp/pull/17945
        cparams.yarn_attn_factor *= 1.0f / (1.0f + 0.1f * logf(factor));
    }

    cparams.yarn_attn_factor *= hparams.rope_attn_factor;

    if (cparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
        if (hparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
            cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
        } else {
            cparams.pooling_type = hparams.pooling_type;
        }
    }

    if (params.attention_type == LLAMA_ATTENTION_TYPE_UNSPECIFIED) {
        cparams.causal_attn = hparams.causal_attn;
    } else {
        cparams.causal_attn = params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;
    }

    cparams.flash_attn = params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.auto_fa    = params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO;

    // with causal attention, the batch size is limited by the context size
    cparams.n_batch = cparams.causal_attn ? std::min(cparams.n_ctx, params.n_batch) : params.n_batch;

    cparams.n_ubatch = std::min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch);

    cparams.op_offload = params.op_offload;
    cparams.kv_unified = params.kv_unified;

    if (model.arch == LLM_ARCH_GLM_DSA) {
        // glm-dsa: one cell per position of ONE live sequence (the DSA layers read cell index as token position), so a single
        // unified stream; decode() rejects batches that would break that.
        cparams.kv_unified = true;
        if (cparams.n_seq_max > 1) {
            LLAMA_LOG_WARN("%s: glm-dsa: clamping n_seq_max %u to 1 (DSA cache holds one live sequence at a time)\n",
                    __func__, cparams.n_seq_max);
            cparams.n_seq_max = 1;
        }

        // DSA cache = 33.8 KB per token (F32, 11 layers): n_ctx is capped at GLM_DSA_MAX_CTX (1.1 GB). One ubatch materialises
        // attention scores of [n_ctx, n_ubatch, 64] per layer, so n_ubatch * n_ctx is capped too (GLM_DSA_MAX_WINDOW_ELEMS;
        // n_ctx 32768 -> n_ubatch 512, n_ctx 4096 -> n_ubatch 4096). n_batch is not limited: a batch is split into ubatches.
        if (cparams.n_ctx > glm_dsa_max_ctx()) {
            LLAMA_LOG_WARN("%s: glm-dsa: clamping n_ctx %u to %u (DSA cache + attention-score memory; longer contexts need the absorbed-MLA path)\n",
                    __func__, cparams.n_ctx, glm_dsa_max_ctx());
            cparams.n_ctx = glm_dsa_max_ctx();
            cparams.n_batch = std::min(cparams.n_batch, cparams.n_ctx);
            cparams.n_ubatch = std::min(cparams.n_ubatch, cparams.n_batch);
        }
        const uint32_t ctx_padded = GGML_PAD(cparams.n_ctx, 256);
        const uint32_t ub_cap = std::max<uint32_t>(1, (uint32_t) std::min<uint64_t>(glm_dsa_max_window_elems() / ctx_padded, UINT32_MAX));
        if (cparams.n_ubatch > ub_cap) {
            LLAMA_LOG_WARN("%s: glm-dsa: clamping n_ubatch %u to %u (n_ubatch * n_ctx <= %llu bounds the attention-score memory)\n",
                    __func__, cparams.n_ubatch, ub_cap, (unsigned long long) glm_dsa_max_window_elems());
            cparams.n_ubatch = ub_cap;
        }

        // one score tensor [n_ctx, n_head, n_ubatch] F32 must stay below the device's single-tensor limit: above maxStorageBufferRange
        // (4 GiB - 1 on RADV) Vulkan rejects the op and the scheduler moves it to the CPU (15.9 GB Vulkan_Host at -c 131072 -ub 512)
        bool has_vulkan = false;
        for (auto * dev : model.devices) {
            if (std::string(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev))).find("Vulkan") != std::string::npos) {
                has_vulkan = true;
            }
        }
        if (has_vulkan) {
            glm_dsa_set_max_tensor_bytes(4294967295ull);
        }
        if (const uint64_t max_bytes = glm_dsa_max_tensor_bytes(); max_bytes > 0) {
            const uint64_t n_head = std::max<uint32_t>(1, model.hparams.tp_n_head_dsa(0));
            const uint32_t ub_cap_t = (uint32_t) std::max<uint64_t>(1, std::min<uint64_t>(max_bytes / ((uint64_t) ctx_padded * n_head * 4), UINT32_MAX));
            if (cparams.n_ubatch > ub_cap_t) {
                LLAMA_LOG_WARN("%s: glm-dsa: clamping n_ubatch %u to %u (the attention scores [%u, %llu heads, n_ubatch] F32 must stay within the %llu MB single-tensor limit of the device)\n",
                        __func__, cparams.n_ubatch, ub_cap_t, ctx_padded, (unsigned long long) n_head, (unsigned long long) (max_bytes / 1000000));
                cparams.n_ubatch = ub_cap_t;
            }
        }
    }

    if (model.arch == LLM_ARCH_QWEN4EXP && cparams.kv_unified && params.n_seq_max > 1) {
        // qwen4exp: a QSA block is 4 positions of ONE sequence and the n-gram hash reads a token's predecessors in its own sequence, both
        // from the cells of the sequence's KV stream (llama_kv_cache::set_input_q4x_qsa / get_q4x_prev_tokens): one stream per sequence
        LLAMA_LOG_WARN("%s: qwen4exp: kv_unified turned off for %u sequences (QSA blocks and the n-gram history need one KV stream per sequence; "
                "each sequence gets n_ctx / n_seq_max positions)\n", __func__, params.n_seq_max);
        cparams.kv_unified = false;
    }

    cparams.attn_topk_global = params.attn_topk_global;
    cparams.attn_topk_ratio  = params.attn_topk_ratio;
    // glm-dsa: snapshot rows of the recurrent state (8 at most). deepseek4: the rollback capacity R of the window / compressor rings (extra ring slots, see
    // llama-memory-dsv4.h; 0 = the memory's default of 64), bounded by the context.
    cparams.n_spec_rollback  = model.arch == LLM_ARCH_DEEPSEEK4 ? std::min<uint32_t>(params.n_spec_rollback, 4096) : std::min<uint32_t>(params.n_spec_rollback, 32);
    cparams.loop_kv_mode     = params.loop_kv_mode;

    // intialized later
    cparams.pipeline_parallel = false;

    {
        const char * LLAMA_GRAPH_REUSE_DISABLE = getenv("LLAMA_GRAPH_REUSE_DISABLE");
        graph_reuse_disable = LLAMA_GRAPH_REUSE_DISABLE ? (atoi(LLAMA_GRAPH_REUSE_DISABLE) != 0) : graph_reuse_disable;

        if (graph_reuse_disable) {
            LLAMA_LOG_WARN("%s: graph reuse disabled\n", __func__);
        }
    }

    // ref: https://github.com/ggml-org/llama.cpp/pull/17046#discussion_r2503085732
    cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256);

    if (cparams.kv_unified) {
        cparams.n_ctx_seq = cparams.n_ctx;
    } else {
        cparams.n_ctx_seq = cparams.n_ctx / cparams.n_seq_max;
        cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx_seq, 256);

        if (cparams.n_ctx_seq == 0) {
            throw std::runtime_error("n_ctx_seq == 0");
        }

        if (cparams.n_ctx != cparams.n_ctx_seq * cparams.n_seq_max) {
            cparams.n_ctx =  cparams.n_ctx_seq * cparams.n_seq_max;
            LLAMA_LOG_WARN("%s: n_ctx is not divisible by n_seq_max - rounding down to %u\n", __func__, cparams.n_ctx);
        }
    }

    LLAMA_LOG_INFO("%s: n_seq_max     = %u\n",   __func__, cparams.n_seq_max);
    LLAMA_LOG_INFO("%s: n_ctx         = %u\n",   __func__, cparams.n_ctx);
    LLAMA_LOG_INFO("%s: n_ctx_seq     = %u\n",   __func__, cparams.n_ctx_seq);
    LLAMA_LOG_INFO("%s: n_batch       = %u\n",   __func__, cparams.n_batch);
    LLAMA_LOG_INFO("%s: n_ubatch      = %u\n",   __func__, cparams.n_ubatch);
    LLAMA_LOG_INFO("%s: causal_attn   = %d\n",   __func__, cparams.causal_attn);
    LLAMA_LOG_INFO("%s: flash_attn    = %s\n",   __func__, llama_flash_attn_type_name(params.flash_attn_type));
    LLAMA_LOG_INFO("%s: kv_unified    = %s\n",   __func__, cparams.kv_unified ? "true" : "false");
    LLAMA_LOG_INFO("%s: freq_base     = %.1f\n", __func__, cparams.rope_freq_base);
    LLAMA_LOG_INFO("%s: freq_scale    = %g\n",   __func__, cparams.rope_freq_scale);

    if (cparams.n_ctx_seq < hparams.n_ctx_train) {
        LLAMA_LOG_WARN("%s: n_ctx_seq (%u) < n_ctx_train (%u) -- the full capacity of the model will not be utilized\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (cparams.n_ctx_seq > hparams.n_ctx_train) {
        LLAMA_LOG_WARN("%s: n_ctx_seq (%u) > n_ctx_train (%u) -- possible training context overflow\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (!hparams.vocab_only) {
        // GPU backends
        for (auto * dev : model.devices) {
            ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
            if (backend == nullptr) {
                throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev)));
            }
            backends.emplace_back(backend);
        }

        // add ACCEL backends (such as BLAS, NPU)
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add CPU backend
        backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (backend_cpu == nullptr) {
            throw std::runtime_error("failed to initialize CPU backend");
        }
        backends.emplace_back(backend_cpu);

        // create a list of the set_n_threads functions in the backends
        for (auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg) {
                auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
                if (ggml_backend_set_n_threads_fn) {
                    set_n_threads_fns.emplace_back(backend.get(), ggml_backend_set_n_threads_fn);
                }
            }
        }

        llama_set_abort_callback(this, params.abort_callback, params.abort_callback_data);

        // graph outputs buffer
        {
            if (output_reserve(cparams.n_seq_max) < cparams.n_seq_max) {
                throw std::runtime_error("failed to reserve initial output buffer");
            }

            LLAMA_LOG_INFO("%s: %10s  output buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buffer_name    (buf_output.get()),
                    ggml_backend_buffer_get_size(buf_output.get()) / 1024.0 / 1024.0);
        }
    }

    // init the memory module
    if (!hparams.vocab_only) {
        llama_memory_params params_mem = {
            /*.type_k   =*/ params.type_k,
            /*.type_v   =*/ params.type_v,
            /*.swa_full =*/ params.swa_full,
        };

        memory.reset(model.create_memory(params_mem, cparams));
        if (memory && model.tp_state) {
            tp_cmd_register_memory(memory.get(), model.tp_state.get()); // lets the context-less memory API find its command layer
        }
    }

    // init backends
    if (!hparams.vocab_only) {
        LLAMA_LOG_DEBUG("%s: enumerating backends\n", __func__);

        backend_buft.clear();
        backend_ptrs.clear();
        backend_buf_exp_size.clear();

        for (auto & backend : backends) {
            auto * buft = ggml_backend_get_default_buffer_type(backend.get());
            auto backend_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));

            if (backend_type == GGML_BACKEND_DEVICE_TYPE_CPU && !model.devices.empty()) {
                // use the host buffer of the first device CPU for faster transfer of the intermediate state
                auto * dev = model.devices[0];
                auto * host_buft = ggml_backend_dev_host_buffer_type(dev);
                if (host_buft) {
                    buft = host_buft;
                }
            }

            backend_buft.push_back(buft);
            backend_ptrs.push_back(backend.get());
            backend_buf_exp_size.push_back(0);
        }

        // split-ubatch prefill (decided once here from the negotiated parameter; the graph builders read the state, never the environment).
        // The consistency check exchanges hashes over the same sockets from the compute thread, which would interleave with a
        // reduction in flight, so it turns the split off.
        if (model.tp_state && model.tp_state->active()) {
            model.tp_state->split_ubatch = params.tp_split_ubatch && model.tp_state->check_every == 0;
            if (params.tp_split_ubatch && !model.tp_state->split_ubatch) {
                LLAMA_LOG_WARN("%s: tensor parallelism: split-ubatch prefill is off while LLAMA_TP_CHECK is set\n", __func__);
            }
            // Task 25B: several deepseek4 sequences share every collective; a non-finite value of one sequence must not abort the others (n_seq_max is on the wire,
            // so every rank's context sets the same). The F16 / Q8 wires still fail on such values.
            if (model.arch == LLM_ARCH_DEEPSEEK4 && cparams.n_seq_max > 1 && model.tp_state->comm) {
                model.tp_state->comm->set_nonfinite_passthrough(true);
                if (!model.tp_state->comm->wire_f32()) {
                    LLAMA_LOG_WARN("%s: deepseek4 with %u sequences on the %s wire: a non-finite value in one sequence still aborts the group (only the F32 wire passes it)\n",
                                        __func__, cparams.n_seq_max, model.tp_state->comm->wire_q8() ? "Q8" : "F16");
                }
            }
        }

        // tensor parallelism on a Vulkan GPU: keep the all-reduce on the GPU (task 12). Falls back to CPU callbacks by itself.
        if (model.tp_state && model.tp_state->active() && model.n_gpu_layers() > 0) {
            for (auto & backend : backends) {
                auto * bdev = ggml_backend_get_device(backend.get());
                if (ggml_backend_dev_type(bdev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                    // capacity: the context's ubatch (prefill chunks run on the bridge too); 8 tokens minimum (decode + MTP drafts)
                    tp_gpu_enable(model.tp_state.get(), bdev, model.hparams.n_embd, (int) std::min<uint32_t>(1024, std::max<uint32_t>(8, cparams.n_ubatch)));
                    break;
                }
            }
        }

        LLAMA_LOG_DEBUG("%s: backend_ptrs.size() = %zu\n", __func__, backend_ptrs.size());

        // TODO: move these checks to ggml_backend_sched
        // enabling pipeline parallelism in the scheduler increases memory usage, so it is only done when necessary
        bool pipeline_parallel =
            model.n_devices() > 1 &&
            model.n_gpu_layers() > model.hparams.n_layer &&
            model.split_mode() == LLAMA_SPLIT_MODE_LAYER &&
            cparams.offload_kqv &&
            !model.has_tensor_overrides();

        // pipeline parallelism requires support for async compute and events in all devices
        if (pipeline_parallel) {
            for (auto & backend : backends) {
                auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));
                if (dev_type == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    // ignore CPU backend
                    continue;
                }
                auto * dev = ggml_backend_get_device(backend.get());
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(dev, &props);
                if (!props.caps.async || !props.caps.events) {
                    // device does not support async compute or events
                    pipeline_parallel = false;
                    break;
                }
            }
        }

        cparams.pipeline_parallel = pipeline_parallel;

        if (cparams.pipeline_parallel) {
            LLAMA_LOG_INFO("%s: pipeline parallelism enabled\n", __func__);
        }

        sched_reserve();

        if (!cparams.flash_attn) {
            if (ggml_is_quantized(params.type_v)) {
                throw std::runtime_error("quantized V cache was requested, but this requires Flash Attention");
            }
        }
    }

    // Initialize the full vocabulary token ids for backend samplers.
    {
        const int n_vocab = model.vocab.n_tokens();

        sampling.token_ids_full_vocab.resize(n_vocab);
        for (int i = 0; i < n_vocab; ++i) {
            sampling.token_ids_full_vocab[i] = i;
        }
    }
}

llama_context::~llama_context() {
    if (memory && model.tp_state) {
        tp_cmd_unregister_memory(memory.get());
    }
    if (!model.hparams.no_alloc) {
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            ggml_backend_t             backend = backend_ptrs[i];
            ggml_backend_buffer_type_t buft    = backend_buft[i];

            const size_t size_exp = backend_buf_exp_size[i];
            const size_t size_act = ggml_backend_sched_get_buffer_size(sched.get(), backend);
            if (size_exp == size_act) {
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, matches expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else {
                LLAMA_LOG_WARN("%s: %10s compute buffer size of %8.4f MiB, does not match expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            }
        }
    }
    ggml_opt_free(opt_ctx);
}

// LLAMA_GRAPH_OPLIST=<file>: append one line per DISTINCT (op, types, shapes, contiguity) signature of every graph that is built (with its node count and, per backend of the
// scheduler, whether supports_op accepts it), so the ops that fall to another backend (the CPU on a Vulkan build) can be listed for a given ubatch (Task 26A). Diagnostic only.
void llama_context::graph_oplist_dump(const char * path, ggml_cgraph * gf, int64_t n_tokens) {
    struct sig { int count = 0; std::string support; };
    std::map<std::string, sig> sigs;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * n = ggml_graph_node(gf, i);
        if (n->op == GGML_OP_NONE || n->op == GGML_OP_RESHAPE || n->op == GGML_OP_VIEW || n->op == GGML_OP_PERMUTE || n->op == GGML_OP_TRANSPOSE) {
            continue;
        }
        char buf[512];
        int o = snprintf(buf, sizeof(buf), "%s %s [%lld,%lld,%lld,%lld]%s", ggml_op_name(n->op), ggml_type_name(n->type), (long long) n->ne[0], (long long) n->ne[1], (long long) n->ne[2], (long long) n->ne[3],
                         ggml_is_contiguous(n) ? "" : " ncont");
        for (int s = 0; s < GGML_MAX_SRC && n->src[s] && o < 440; ++s) {
            const ggml_tensor * t = n->src[s];
            o += snprintf(buf + o, sizeof(buf) - o, " | %s [%lld,%lld,%lld,%lld]%s%s", ggml_type_name(t->type), (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3],
                          ggml_is_contiguous(t) ? "" : " ncont", ggml_is_transposed(t) ? " T" : "");
        }
        auto & e = sigs[buf];
        if (e.count++ == 0) {
            for (size_t b = 0; b < backend_ptrs.size(); ++b) {
                e.support += std::string(b ? "," : "") + ggml_backend_name(backend_ptrs[b]) + "=" + (ggml_backend_supports_op(backend_ptrs[b], n) ? "1" : "0");
            }
        }
    }
    if (FILE * f = fopen(path, "a")) {
        fprintf(f, "# graph n_tokens=%lld nodes=%d distinct=%zu\n", (long long) n_tokens, ggml_graph_n_nodes(gf), sigs.size());
        for (const auto & kv : sigs) {
            fprintf(f, "%5d x  %s   {%s}\n", kv.second.count, kv.first.c_str(), kv.second.support.c_str());
        }
        fclose(f);
    }
}

void llama_context::sched_reserve() {
    if (!sched_need_reserve) {
        return;
    }

    sched_need_reserve = false;

    LLAMA_LOG_INFO("%s: reserving ...\n", __func__);

    synchronize();

    const int64_t t_start_us = ggml_time_us();

    const uint32_t n_seqs = cparams.n_seq_max;
    const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

    const size_t max_nodes = this->graph_max_nodes(n_tokens);

    LLAMA_LOG_DEBUG("%s: max_nodes = %zu\n", __func__, max_nodes);

    gf_res_prev.reset(new llm_graph_result(max_nodes));
    gf_res_reserve.reset(new llm_graph_result(max_nodes));

    sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), max_nodes, cparams.pipeline_parallel, cparams.op_offload));

    llama_memory_context_ptr mctx;
    if (memory) {
        LLAMA_LOG_DEBUG("%s: reserving full memory module\n", __func__);
        mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }
    }

    // avoid reserving graphs with zero outputs - assume one output per sequence
    const int n_outputs = n_seqs;

    LLAMA_LOG_DEBUG("%s: worst-case: n_tokens = %d, n_seqs = %d, n_outputs = %d\n", __func__, n_tokens, n_seqs, n_outputs);

    // resolve automatic Flash Attention use
    if (cparams.auto_fa) {
        auto * gf = graph_reserve(1, n_seqs, n_outputs, mctx.get(), true);
        if (!gf) {
            throw std::runtime_error("failed to split graph for Flash Attention check");
        }

        const size_t prefix_len = strlen(LLAMA_TENSOR_NAME_FATTN) + 1;
        bool fa_device_mismatch = false;
        for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
            ggml_tensor * n = ggml_graph_node(gf, i);
            if (n->op != GGML_OP_FLASH_ATTN_EXT) {
                continue;
            }
            ggml_backend_dev_t device_fa = ggml_backend_get_device(
                    ggml_backend_sched_get_tensor_backend(sched.get(), n));

            // TODO: instead of the tensor names, use a map to keep track of which (FA) tensors belong to which layer
            GGML_ASSERT(strncmp(n->name, LLAMA_TENSOR_NAME_FATTN "-", prefix_len) == 0);
            const int il = std::stoi(n->name + prefix_len);
            ggml_backend_dev_t device_kv = model.dev_layer(il);
            if (device_fa != device_kv) {
                LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but the Flash Attention tensor "
                        "is assigned to device %s (usually due to missing support)\n",
                        __func__, il, ggml_backend_dev_name(device_kv), ggml_backend_dev_name(device_fa));
                // FIXME: fa_device_mismatch logic is wrong for --no-kv-offload, but this is broken anyways
                fa_device_mismatch = true;
                break;
            }
        }
        if (fa_device_mismatch) {
            cparams.flash_attn = false;
            LLAMA_LOG_WARN("%s: Flash Attention was auto, set to disabled\n", __func__);
        } else {
            cparams.flash_attn = true;
            LLAMA_LOG_INFO("%s: Flash Attention was auto, set to enabled\n", __func__);
        }

        cparams.auto_fa = false;
    }

    // reserve worst-case graph
    int n_splits_pp = -1;
    int n_nodes_pp  = -1;

    int n_splits_tg = -1;
    int n_nodes_tg  = -1;

    // reserve pp (prompt processing) graph first so that buffers are only allocated once
    {
        auto * gf = graph_reserve(n_tokens, n_seqs, n_tokens, mctx.get(),
                model.hparams.no_alloc, model.hparams.no_alloc ? backend_buf_exp_size.data() : nullptr);
        if (!gf) {
            if (cparams.pipeline_parallel) {
                LLAMA_LOG_WARN("%s: compute buffer allocation failed, retrying without pipeline parallelism\n", __func__);
                cparams.pipeline_parallel = false;
                sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), max_nodes, false, cparams.op_offload));
                gf = graph_reserve(n_tokens, n_seqs, n_tokens, mctx.get());
            }
            if (!gf) {
                throw std::runtime_error("failed to allocate compute pp buffers");
            }
        }

        n_splits_pp = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_pp  = ggml_graph_n_nodes(gf);
    }

    // reserve with tg (token generation) graph to get the number of splits and nodes
    {
        auto * gf = graph_reserve(n_seqs, n_seqs, n_seqs, mctx.get(), model.hparams.no_alloc);
        if (!gf) {
            throw std::runtime_error("failed to allocate compute tg buffers");
        }

        n_splits_tg = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_tg  = ggml_graph_n_nodes(gf);
    }

    // reserve again with pp graph to avoid ggml-alloc reallocations during inference
    {
        // TODO: not sure if the following graph would be worster case for multi-stream KV caches:
        //
        // auto * gf = graph_reserve(n_tokens, 1, n_tokens, mctx.get());
        //
        auto * gf = graph_reserve(n_tokens, n_seqs, n_tokens, mctx.get(), model.hparams.no_alloc);
        if (!gf) {
            throw std::runtime_error("failed to allocate compute pp buffers");
        }
    }

    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        ggml_backend_t             backend = backend_ptrs[i];
        ggml_backend_buffer_type_t buft    = backend_buft[i];
        if (!model.hparams.no_alloc) {
            backend_buf_exp_size[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
        if (backend_buf_exp_size[i] > 1) {
            LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buft_name(buft),
                    backend_buf_exp_size[i] / 1024.0 / 1024.0);
        }
    }

    if (n_nodes_pp == n_nodes_tg) {
        LLAMA_LOG_INFO("%s: graph nodes  = %d\n", __func__, n_nodes_pp);
    } else {
        LLAMA_LOG_INFO("%s: graph nodes  = %d (with bs=%d), %d (with bs=1)\n", __func__, n_nodes_pp, n_tokens, n_nodes_tg);
    }

    if (n_splits_pp == n_splits_tg) {
        LLAMA_LOG_INFO("%s: graph splits = %d\n", __func__, n_splits_pp);
    } else {
        LLAMA_LOG_INFO("%s: graph splits = %d (with bs=%d), %d (with bs=1)\n", __func__, n_splits_pp, n_tokens, n_splits_tg);
    }

    const int64_t t_end_us = ggml_time_us();

    LLAMA_LOG_INFO("%s: reserve took %.2f ms, sched copies = %d\n",
            __func__, (t_end_us - t_start_us)/1000.0, ggml_backend_sched_get_n_copies(sched.get()));
}

void llama_context::synchronize() {
    if (!sched) {
        return;
    }

    ggml_backend_sched_synchronize(sched.get());

    // FIXME: if multiple single tokens are evaluated without a synchronization,
    // the stats will be added to the prompt evaluation stats
    // this should only happen when using batch size 1 to evaluate a batch

    // add the evaluation to the stats
    if (n_queued_tokens == 1) {
        if (!cparams.no_perf) {
            t_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_eval++;
    } else if (n_queued_tokens > 1) {
        if (!cparams.no_perf) {
            t_p_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_p_eval += n_queued_tokens;
    }

    // get a more accurate load time, upon first eval
    if (n_queued_tokens > 0 && !has_evaluated_once) {
        t_load_us = ggml_time_us() - t_start_us;
        has_evaluated_once = true;
    }

    n_queued_tokens = 0;
    t_compute_start_us = 0;
}

const llama_model & llama_context::get_model() const {
    return model;
}

const llama_cparams & llama_context::get_cparams() const {
    return cparams;
}

ggml_backend_sched_t llama_context::get_sched() const {
    return sched.get();
}

uint32_t llama_context::n_ctx() const {
    return cparams.n_ctx;
}

uint32_t llama_context::n_ctx_seq() const {
    return cparams.n_ctx_seq;
}

uint32_t llama_context::n_batch() const {
    return cparams.n_batch;
}

uint32_t llama_context::n_ubatch() const {
    return cparams.n_ubatch;
}

uint32_t llama_context::n_seq_max() const {
    return cparams.n_seq_max;
}

uint32_t llama_context::n_threads() const {
    return cparams.n_threads;
}

uint32_t llama_context::n_threads_batch() const {
    return cparams.n_threads_batch;
}

llama_memory_t llama_context::get_memory() const {
    return memory.get();
}

bool llama_context::memory_update(bool optimize) {
    if (!memory) {
        return false;
    }

    {
        const auto mctx = memory->init_update(this, optimize);
        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                    // noop
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    // no updates need to be performed
                    return false;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: failed to prepare memory update\n", __func__);
                    return false;
                }
        }

        // reset the previous graph result to make sure that it won't be reused
        // TODO: change the mctx->apply() to return information if a graph reserve is needed
        //       reset the graph result only if the memory module did reset the scheduler
        gf_res_prev->reset();

        if (!mctx->apply()) {
            LLAMA_LOG_ERROR("%s: failed to apply memory update\n", __func__);
        }
    }

    // if the memory module did any computation, we have to reserve a new worst-case graph
    {
        const auto mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory context");
        }

        const uint32_t n_seqs = cparams.n_seq_max;
        const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

        auto * gf = graph_reserve(n_tokens, n_seqs, n_tokens, mctx.get());
        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to reserve graph after the memory update\n", __func__);
        }
    }

    return true;
}

enum llama_pooling_type llama_context::pooling_type() const {
    return cparams.pooling_type;
}

float * llama_context::get_logits() {
    output_reorder();

    return logits.data;
}

int64_t llama_context::output_resolve_row(int32_t i) const {
    int64_t j = -1;

    // support negative indices (last output row)
    if (i < 0) {
        j = n_outputs + i;
        if (j < 0) {
            throw std::runtime_error(format("negative index out of range [0, %d)", n_outputs));
        }
    } else if ((size_t) i >= output_ids.size()) {
        throw std::runtime_error(format("out of range [0, %zu)", output_ids.size()));
    } else {
        // use output_ids to translate the batch token index into a row number
        // that holds this token's data.
        j = output_ids[i];
    }

    if (j < 0) {
        // the batch token was not configured to output anything
        throw std::runtime_error(format("batch.logits[%d] != true", i));
    }

    if (j >= n_outputs) {
        throw std::runtime_error(format("corrupt output buffer (j=%" PRId64 ", n_outputs=%d)", j, n_outputs));
    }

    return j;
}

float * llama_context::get_logits_ith(int32_t i) {
    int64_t j = -1;

    output_reorder();

    try {
        if (logits.data == nullptr) {
            throw std::runtime_error("no logits");
        }

        // TODO: use output_resolve_row()
        if (i < 0) {
            j = n_outputs + i;
            if (j < 0) {
                throw std::runtime_error(format("negative index out of range [0, %d)", n_outputs));
            }
        } else if ((size_t) i >= output_ids.size()) {
            throw std::runtime_error(format("out of range [0, %zu)", output_ids.size()));
        } else {
            j = output_ids[i];
        }

        if (j < 0) {
            throw std::runtime_error(format("batch.logits[%d] != true", i));
        }
        if (j >= n_outputs) {
            // This should not happen
            throw std::runtime_error(format("corrupt output buffer (j=%" PRId64 ", n_outputs=%d)", j, n_outputs));
        }

        float * result = logits.data + j*model.vocab.n_tokens();
        return result;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings() {
    output_reorder();

    return embd.data;
}

llama_token * llama_context::get_sampled_tokens()  const{
    return sampling.sampled.data;
}

float * llama_context::get_embeddings_ith(int32_t i) {
    int64_t j = -1;

    output_reorder();

    try {
        if (embd.data == nullptr) {
            throw std::runtime_error("no embeddings");
        }

        // TODO: use output_resolve_row()
        if (i < 0) {
            j = n_outputs + i;
            if (j < 0) {
                throw std::runtime_error(format("negative index out of range [0, %d)", n_outputs));
            }
        } else if ((size_t) i >= output_ids.size()) {
            throw std::runtime_error(format("out of range [0, %zu)", output_ids.size()));
        } else {
            j = output_ids[i];
        }

        if (j < 0) {
            throw std::runtime_error(format("batch.logits[%d] != true", i));
        }
        if (j >= n_outputs) {
            // This should not happen
            throw std::runtime_error(format("corrupt output buffer (j=%" PRId64 ", n_outputs=%d)", j, n_outputs));
        }

        const uint32_t n_embd_out = model.hparams.n_embd_out();
        return embd.data + j*n_embd_out;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_seq(llama_seq_id seq_id) {
    auto it = embd_seq.find(seq_id);
    if (it == embd_seq.end()) {
        return nullptr;
    }

    return it->second.data();
}

// Materialise a single row i of t_embd_raw into embd_raw[i*n_embd .. ].
// Much cheaper than copying the entire [n_outputs × n_embd] block when
// the caller only needs one row (Medusa's typical access pattern: one
// hidden at the last-accepted position per iteration).
void llama_context::embd_raw_materialize(int32_t i) {
    if (!embd_raw_pending_tensor || embd_raw_pending_n_tokens <= 0) {
        return;
    }
    ggml_tensor * t = embd_raw_pending_tensor;
    const int64_t n_embd_raw = t->ne[0];
    const int32_t n_rows     = embd_raw_pending_n_tokens;

    if (i < 0 || i >= n_rows) {
        return;
    }

    // Resize once; keep row-sparse mapping via a bitmap so repeat reads
    // of the same row return cached data.
    if ((int32_t) embd_raw.size() != n_embd_raw * n_rows) {
        embd_raw.assign((size_t)(n_embd_raw * n_rows), 0.0f);
        embd_raw_row_valid.assign(n_rows, false);
    }
    embd_raw_n_tokens = n_rows;

    if (embd_raw_row_valid[i]) {
        return;  // already copied this iteration
    }

    // Synchronous single-row copy (~ 5376 × 4 = 21 KB, ~µs).
    ggml_backend_tensor_get(t,
        embd_raw.data() + (int64_t) i * n_embd_raw,
        (size_t)((int64_t) i * n_embd_raw) * sizeof(float),
        (size_t) n_embd_raw * sizeof(float));
    embd_raw_row_valid[i] = true;
}

void llama_context::set_input_hidden(const float * data, int32_t n_tokens) {
    const size_t w = model.arch == LLM_ARCH_QWEN4EXP && model.hparams.nextn_only ? (size_t) model.hparams.n_embd_out() : (size_t) model.hparams.n_embd;
    const size_t n = w * std::max<int32_t>(n_tokens, 0);
    cross.v_hidden.assign(data, data + n);
}

void llama_context::dsv4_hid_store(const llama_ubatch & ubatch, ggml_tensor * t) {
    // The hidden-row ring is keyed by (sequence, position): every row goes to the ring of ITS sequence (first seq id of the row), so several slots never overwrite each
    // other's rows at equal positions. A row without a sequence id belongs to sequence 0.
    const int64_t w = t->ne[0];
    const int64_t n = std::min<int64_t>(t->ne[1], ubatch.n_tokens);
    if (dsv4_hid_width != w) {
        dsv4_hid_width = w;
        dsv4_hid_ring.clear();
        dsv4_hid_pos.clear();
    }
    // the graph computes asynchronously on a device backend (Vulkan on a unified-memory device reads host-visible memory with no wait for the compute queue): without this wait the
    // row read is the previous step's or a half-written one (measured: decode rows uncorrelated with prefill rows). The CPU backend is synchronous, so the CPU tests cannot show it.
    synchronize();
    ggml_backend_t be = ggml_backend_sched_get_tensor_backend(sched.get(), t);
    GGML_ASSERT(be && "deepseek4 DSpark tap: tensor has no backend");
    // a ubatch longer than the ring of one sequence would overwrite its own rows: read everything, store per row (the last write of a slot wins, which is the highest position)
    std::vector<float> buf((size_t) (n * w));
    ggml_backend_tensor_get(t, buf.data(), 0, buf.size() * sizeof(float));
    const int64_t i0 = 0;
    if (const char * dump = getenv("LLAMA_DSV4_HID_DUMP")) {
        // diagnostics: append (int64 pos, int32 ubatch rows, int32 token, float row[w]) per row; LLAMA_DSV4_HID_DUMP_MAX caps the rows written (default 4000)
        static int64_t written = 0;
        const int64_t cap = getenv("LLAMA_DSV4_HID_DUMP_MAX") ? atoll(getenv("LLAMA_DSV4_HID_DUMP_MAX")) : 4000;
        if (FILE * f = fopen(dump, "ab")) {
            for (int64_t i = i0; i < n && written < cap; ++i, ++written) {
                const int64_t p = ubatch.pos[i];
                const int32_t nu = (int32_t) ubatch.n_tokens, tk = ubatch.token ? ubatch.token[i] : -1;
                fwrite(&p, 8, 1, f); fwrite(&nu, 4, 1, f); fwrite(&tk, 4, 1, f);
                fwrite(buf.data() + (i - i0) * w, 4, (size_t) w, f);
            }
            fclose(f);
        }
    }
    for (int64_t i = i0; i < n; ++i) {
        const int64_t p = ubatch.pos[i], slot = ((p % DSV4_HID_SLOTS) + DSV4_HID_SLOTS) % DSV4_HID_SLOTS;
        const int32_t seq = (ubatch.n_seq_id && ubatch.seq_id && ubatch.n_seq_id[i] > 0) ? (int32_t) ubatch.seq_id[i][0] : 0;
        if (seq < 0) {
            continue;
        }
        if ((size_t) seq >= dsv4_hid_ring.size()) {
            dsv4_hid_ring.resize((size_t) seq + 1);
            dsv4_hid_pos.resize((size_t) seq + 1);
        }
        if (dsv4_hid_pos[(size_t) seq].empty()) {
            dsv4_hid_ring[(size_t) seq].assign((size_t) (DSV4_HID_SLOTS * w), 0.0f);
            dsv4_hid_pos[(size_t) seq].assign((size_t) DSV4_HID_SLOTS, -1);
        }
        std::copy(buf.begin() + (i - i0) * w, buf.begin() + (i - i0 + 1) * w, dsv4_hid_ring[(size_t) seq].begin() + slot * w);
        dsv4_hid_pos[(size_t) seq][(size_t) slot] = p;
    }
}

const float * llama_context::dsv4_hid_row(int64_t pos, int32_t seq) const {
    if (dsv4_hid_width <= 0 || pos < 0 || seq < 0 || (size_t) seq >= dsv4_hid_pos.size() || dsv4_hid_pos[(size_t) seq].empty()) {
        return nullptr;
    }
    const int64_t slot = pos % DSV4_HID_SLOTS;
    return dsv4_hid_pos[(size_t) seq][(size_t) slot] == pos ? dsv4_hid_ring[(size_t) seq].data() + slot * dsv4_hid_width : nullptr;
}

float * llama_context::get_embeddings_raw_last() {
    const int32_t n = embd_raw_pending_n_tokens > 0
                      ? embd_raw_pending_n_tokens : embd_raw_n_tokens;
    if (n <= 0) {
        return nullptr;
    }
    return get_embeddings_raw_ith(n - 1);
}

float * llama_context::get_embeddings_raw_ith(int32_t i) {
    const int32_t n = embd_raw_pending_n_tokens > 0
                      ? embd_raw_pending_n_tokens : embd_raw_n_tokens;
    if (i < 0 || i >= n) {
        return nullptr;
    }
    embd_raw_materialize(i);
    if (embd_raw.empty() || embd_raw_n_tokens <= 0) {
        return nullptr;
    }
    const int64_t n_embd = (int64_t) embd_raw.size() / embd_raw_n_tokens;
    return embd_raw.data() + (int64_t) i * n_embd;
}

int32_t llama_context::get_embeddings_raw_n_tokens() const {
    return embd_raw_pending_n_tokens > 0 ? embd_raw_pending_n_tokens : embd_raw_n_tokens;
}

int32_t llama_context::set_layer_output_indices(const int32_t * indices, int32_t n_layers) {
    layer_output_indices.assign(indices, indices + n_layers);

    const int n_embd = model.hparams.n_embd;
    layer_output_bufs.clear();
    for (int32_t i = 0; i < n_layers; i++) {
        layer_output_bufs[indices[i]].resize(n_embd);
    }

    // No sched_need_reserve: the l_out callback will capture tensors during
    // the next graph build (triggered by the first decode). A full re-reserve
    // crashes hybrid/recurrent models because memory->init_full() cannot be
    // safely called twice.

    return 0;
}

// Flush all pending layer-output tensors from device memory to host buffers.
// Done lazily (here, on first read) to keep decode-time async — copying to
// pageable std::vector forces a CUDA sync, so doing it per-decode kills the
// pipeline.  After this, layer_output_pending is consumed and layer_output_bufs
// holds the data.  Caller still needs to ctx->synchronize() to make sure the
// async copies have landed.
void llama_context::flush_layer_output_pending() {
    if (layer_output_pending.empty()) {
        return;
    }
    const int n_embd = model.hparams.n_embd;
    for (auto & [il, t] : layer_output_pending) {
        if (!t) continue;
        const int64_t n_embd_loc = t->ne[0];
        const int64_t n_tok      = t->ne[1];
        ggml_backend_t backend_l = ggml_backend_sched_get_tensor_backend(sched.get(), t);
        if (!backend_l) continue;
        auto & buf = layer_output_bufs[il];
        if (layer_output_all_tokens) {
            buf.resize((size_t)(n_embd_loc * n_tok));
            ggml_backend_tensor_get_async(backend_l, t, buf.data(),
                0, (size_t)(n_embd_loc * n_tok) * sizeof(float));
        } else {
            buf.resize((size_t) n_embd_loc);
            const int64_t last_off = (n_tok - 1) * n_embd_loc * sizeof(float);
            ggml_backend_tensor_get_async(backend_l, t, buf.data(),
                (size_t) last_off, (size_t) n_embd_loc * sizeof(float));
        }
        (void) n_embd;
    }
    layer_output_pending.clear();
}

float * llama_context::get_layer_output(int32_t layer_idx) {
    flush_layer_output_pending();
    auto it = layer_output_bufs.find(layer_idx);
    if (it == layer_output_bufs.end() || it->second.empty()) {
        return nullptr;
    }

    return it->second.data();
}

int32_t llama_context::get_layer_output_n_tokens(int32_t layer_idx) const {
    auto it = layer_output_bufs.find(layer_idx);
    if (it == layer_output_bufs.end() || it->second.empty()) {
        return 0;
    }
    return (int32_t)(it->second.size() / model.hparams.n_embd);
}

llama_token llama_context::get_sampled_token_ith(int32_t idx) {
    output_reorder();

    if (!sampling.sampled.has_data()) {
        return LLAMA_TOKEN_NULL;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        GGML_ASSERT(row < (int64_t) sampling.sampled.size);
        return sampling.sampled.data[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled token id %d, reason: %s\n", __func__, idx, err.what());
        return LLAMA_TOKEN_NULL;
    }
}

float * llama_context::get_sampled_probs_ith(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size() || sampling.probs_count[row] == 0) {
            return nullptr;
        }
        return sampling.probs.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

float * llama_context::get_sampled_logits_ith(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size() || sampling.logits_count[row] == 0) {
            return nullptr;
        }
        return sampling.logits.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

const llama_token * llama_context::get_sampled_candidates_ith(int32_t idx) {
    output_reorder();

    try {
        const int64_t row = output_resolve_row(idx);
        if (sampling.candidates.has_data() &&
            (size_t) row < sampling.candidates_count.size() &&
            sampling.candidates_count[row] > 0) {
            return sampling.candidates.data + row*model.vocab.n_tokens();
        }
    } catch (const std::exception & err) {
        // fallback to full vocab list
    }

    return sampling.token_ids_full_vocab.data();
}

size_t llama_context::get_sampled_candidates_count(int32_t idx) {
    output_reorder();

    if (!sampling.candidates.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.candidates_count.size()) {
            return 0;
        }
        return sampling.candidates_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled candidates count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_logits_count(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return model.vocab.n_tokens();
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size()) {
            return 0;
        }
        return sampling.logits_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_probs_count(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size()) {
            return 0;
        }
        return sampling.probs_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}


void llama_context::attach_threadpool(
           ggml_threadpool_t threadpool,
           ggml_threadpool_t threadpool_batch) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = threadpool;
    this->threadpool_batch = threadpool_batch ? threadpool_batch : threadpool;
}

void llama_context::detach_threadpool() {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = nullptr;
    this->threadpool_batch = nullptr;
}

void llama_context::set_n_threads(int32_t n_threads, int32_t n_threads_batch) {
    LLAMA_LOG_DEBUG("%s: n_threads = %d, n_threads_batch = %d\n", __func__, n_threads, n_threads_batch);

    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads_batch;
}

// Tensor parallelism: a TP custom op cannot return an error, so a failed collective sets tp_graph_state::failed. This
// callback is polled by the CPU backend after every node; returning true makes graph compute return GGML_STATUS_ABORTED
// (llama_decode then returns 2 and rolls the memory back). The user's own abort callback still works.
bool tp_abort_trampoline(void * data) {
    auto * ctx = (llama_context *) data;
    if (ctx->model.tp_state && (ctx->model.tp_state->failed.load() || ctx->model.tp_state->test_local_abort.load() ||
                                ctx->model.tp_state->poll_gpu_error())) {
        return true;
    }
    return ctx->abort_callback && ctx->abort_callback(ctx->abort_callback_data);
}

void llama_context::set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->abort_callback      = abort_callback;
    this->abort_callback_data = abort_callback_data;

    // TP off: the user's callback goes to the backends unchanged
    ggml_abort_callback eff      = this->abort_callback;
    void *              eff_data = this->abort_callback_data;
    if (model.tp_state && model.tp_state->active()) {
        eff      = tp_abort_trampoline;
        eff_data = this;
    }

    for (auto & backend : backends) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
        auto * set_abort_callback_fn = (ggml_backend_set_abort_callback_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_abort_callback");
        if (set_abort_callback_fn) {
            set_abort_callback_fn(backend.get(), eff, eff_data);
        }
    }
}

void llama_context::set_eval_callback(ggml_backend_sched_eval_callback cb_eval, void * cb_eval_user_data) {
    cparams.cb_eval           = cb_eval;
    cparams.cb_eval_user_data = cb_eval_user_data;
}

void llama_context::set_embeddings(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    cparams.embeddings = value;

    // TODO: not sure yet if we want to reserve here
    //sched_need_reserve = true;
}

void llama_context::set_causal_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.causal_attn == value) {
        return;
    }

    cparams.causal_attn = value;

    sched_need_reserve = true;
}

void llama_context::set_warmup(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.warmup == value) {
        return;
    }

    cparams.warmup = value;

    // warmups are usually with small batches, so no need to reserve
    //sched_need_reserve = true;
}

void llama_context::set_expert_tracking(bool enable) {
    cparams.track_expert_usage = enable;
}

bool llama_context::get_expert_tracking() const {
    return cparams.track_expert_usage;
}

std::map<int, std::vector<int64_t>> llama_context::get_expert_usage() const {
    std::lock_guard<std::mutex> lock(expert_usage_mutex);
    return expert_usage;
}

void llama_context::clear_expert_usage() {
    std::lock_guard<std::mutex> lock(expert_usage_mutex);
    expert_usage.clear();
}

bool llama_context::set_sampler(llama_seq_id seq_id, llama_sampler * sampler) {
    if (!sampler && sampling.samplers.count(seq_id) == 0) {
        return true;
    }

    LLAMA_LOG_DEBUG("%s: seq_id = %d, sampler = %p\n", __func__, (int) seq_id, (void *) sampler);

    const bool can_offload =
        sampler &&
        sampler->iface->backend_init &&
        sampler->iface->backend_apply &&
        llama_sampler_chain_n(sampler) > 0;

    if (sampler && can_offload) {
        ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(model.dev_output());
        auto * host_buft = ggml_backend_dev_host_buffer_type(model.dev_output());
        if (host_buft) {
            buft = host_buft;
        }

        sampler->iface->backend_init(sampler, buft);

        sampling.samplers[seq_id] = sampler;

        sched_need_reserve = true;

        return true;
    }

    if (sampler && !can_offload) {
        LLAMA_LOG_WARN("%s: sampler '%s' for seq_id = %d, cannot be offloaded to the backend\n", __func__, llama_sampler_name(sampler), seq_id);

        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }

        sampling.samplers.erase(seq_id);

        return false;
    }

    sampling.samplers.erase(seq_id);

    sched_need_reserve = true;

    return true;
}

void llama_context::set_adapter_lora(
            llama_adapter_lora * adapter,
            float scale) {
    LLAMA_LOG_DEBUG("%s: adapter = %p, scale = %f\n", __func__, (void *) adapter, scale);

    if (auto it = loras.find(adapter); it != loras.end()) {
        if (it->second == scale) {
            return;
        }
    }

    loras[adapter] = scale;

    sched_need_reserve = true;
}

bool llama_context::rm_adapter_lora(
            llama_adapter_lora * adapter) {
    LLAMA_LOG_DEBUG("%s: adapter = %p\n", __func__, (void *) adapter);

    auto it = loras.find(adapter);
    if (it != loras.end()) {
        loras.erase(it);

        sched_need_reserve = true;

        return true;
    }

    return false;
}

void llama_context::clear_adapter_lora() {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    if (loras.empty()) {
        return;
    }

    loras.clear();

    sched_need_reserve = true;
}

bool llama_context::apply_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end) {
    LLAMA_LOG_DEBUG("%s: il_start = %d, il_end = %d\n", __func__, il_start, il_end);

    // TODO: should we reserve?

    return cvec.apply(model, data, len, n_embd, il_start, il_end);
}

llm_graph_result * llama_context::process_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret) {
    // Set LLAMA_PROFILE_UBATCH=1 to get per-stage timing for each
    // process_ubatch call. Used to diagnose speculative-decoding overhead.
    static const bool prof = getenv("LLAMA_PROFILE_UBATCH") != nullptr;
    const int64_t t_prof_start = prof ? ggml_time_us() : 0;

    if (mctx && !mctx->apply()) {
        LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
        ret = GGML_STATUS_FAILED;
        return nullptr;
    }
    const int64_t t_prof_apply = prof ? ggml_time_us() : 0;

    tp_graph_state * tp_st = model.tp_state.get();
    const bool tp_prof = tp_st && tp_st->prof_every > 0;
    const int64_t t_tp0 = tp_prof ? ggml_time_us() : 0;

    auto * res = gf_res_prev.get();
    auto * gf  = res->get_gf();

    // the new graph parameters
    // in order to correctly reuse a graph, it's full topology has to be uniquely determined by these parameters
    current_graph_res = res;
    const auto gparams = graph_params(res, ubatch, mctx, gtype);

    const bool reuse = !graph_reuse_disable && res->can_reuse(gparams);
    const int64_t t_prof_reuse_check = prof ? ggml_time_us() : 0;

    if (reuse) {
        //LLAMA_LOG_DEBUG("%s: reusing previous graph\n", __func__);

        n_reused++;
    } else {
        res->reset();

        ggml_backend_sched_reset(sched.get());

        // Layer output capture is implemented via explicit copy nodes inserted
        // into the graph after build (see "EAGLE3: insert copy nodes" below):
        // each captured l_out gets a ggml_dup -> output tensor, whose buffer
        // is at the end of the graph and isn't reused by the allocator.  The
        // previous eval-callback approach forced a per-node CPU round-trip
        // that disabled CUDA graph replay (5x slower prompt eval on Gemma-4-31B).
        ggml_backend_sched_set_eval_callback(sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);

        //const auto t_start_us = ggml_time_us();

        gf = model.build_graph(gparams);

        //LLAMA_LOG_INFO("graph build time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);

        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to initialize graph\n", __func__);
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }

        // EAGLE3: insert copy nodes for layer output capture.  After
        // model.build_graph the cb stored each captured l_out tensor in
        // res->t_layer_outputs.  Reading those intermediate tensors
        // post-compute returns zeros because the scheduler's allocator
        // reuses their buffers for later layers despite GGML_TENSOR_FLAG_OUTPUT.
        // To get a buffer the allocator can't touch, we insert
        // `ggml_dup(l_out) -> out_copy` after the graph's last node — copies
        // sit at the graph tail with no consumers, so OUTPUT-flag preservation
        // works.  Replace t_layer_outputs[il] with the copy so post-compute
        // reads see real data.
        if (!layer_output_indices.empty() && !res->t_layer_outputs.empty()) {
            ggml_context * ctx_g = res->get_ctx();
            for (auto & [il, t] : res->t_layer_outputs) {
                if (!t || !ctx_g) continue;
                ggml_tensor * t_copy = ggml_dup(ctx_g, t);
                char copy_name[64];
                snprintf(copy_name, sizeof(copy_name), "l_out_capture-%d", il);
                ggml_set_name(t_copy, copy_name);
                ggml_set_output(t_copy);
                ggml_build_forward_expand(gf, t_copy);
                t = t_copy;  // replace map entry so post-compute read uses the copy
            }
        }

        if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
            LLAMA_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            ret = GGML_STATUS_ALLOC_FAILED;
            return nullptr;
        }
        if (const char * oplist = getenv("LLAMA_GRAPH_OPLIST")) {
            graph_oplist_dump(oplist, gf, ubatch.n_tokens);
        }
    }
    const int64_t t_prof_build = prof ? ggml_time_us() : 0;
    const int64_t t_tp1 = tp_prof ? ggml_time_us() : 0;

    // set the input data for the input tensors
    {
        //const auto t_start_us = ggml_time_us();

        res->set_inputs(&ubatch);

        //LLAMA_LOG_INFO("graph set inputs time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);
    }
    const int64_t t_prof_set_inputs = prof ? ggml_time_us() : 0;

    const int64_t t_tp2 = tp_prof ? ggml_time_us() : 0;
    const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1);
    if (tp_prof) {
        synchronize(); // LLAMA_TP_PROF: attribute the async GPU tail to compute instead of to logits readback
        tp_prof_ubatch(tp_st, ggml_backend_sched_get_n_splits(sched.get()), reuse, t_tp1 - t_tp0, t_tp2 - t_tp1, ggml_time_us() - t_tp2);
    }
    const int64_t t_prof_compute = prof ? ggml_time_us() : 0;

    // Extra: measure actual GPU wall time by forcing a synchronize.
    if (prof) {
        synchronize();
    }
    const int64_t t_prof_sync = prof ? ggml_time_us() : 0;

    if (prof) {
        fprintf(stderr, "UBATCH_PROFILE ntok=%u reuse=%d apply=%.2fms reuse_chk=%.2fms build=%.2fms set_inputs=%.2fms compute=%.2fms gpu_sync=%.2fms TOTAL=%.2fms\n",
                ubatch.n_tokens, reuse ? 1 : 0,
                (t_prof_apply - t_prof_start) / 1000.0,
                (t_prof_reuse_check - t_prof_apply) / 1000.0,
                (t_prof_build - t_prof_reuse_check) / 1000.0,
                (t_prof_set_inputs - t_prof_build) / 1000.0,
                (t_prof_compute - t_prof_set_inputs) / 1000.0,
                (t_prof_sync - t_prof_compute) / 1000.0,
                (t_prof_sync - t_prof_start) / 1000.0);
    }
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\n", __func__, status);
        ret = status;
        return nullptr;
    }

    // Debug: dump l_out tensor info including output flag, backend, and data pointer
    if (getenv("LLAMA_DEBUG_LAYERS") && ubatch.n_tokens > 1) {
        ggml_cgraph * gf_dbg = res->get_gf();
        const int n_nodes = ggml_graph_n_nodes(gf_dbg);

        auto fmt8 = [](const float * v) -> std::string {
            char s[256];
            snprintf(s, sizeof(s), "%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f",
                     v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
            return s;
        };

        // First: check the t_layer_outputs tensors directly
        for (auto & [il, t] : res->t_layer_outputs) {
            if (!t) continue;
            ggml_backend_t be = ggml_backend_sched_get_tensor_backend(sched.get(), t);
            bool is_out = (t->flags & GGML_TENSOR_FLAG_OUTPUT) != 0;
            int64_t n_tok = t->ne[1];
            int64_t n_embd_loc = t->ne[0];

            std::vector<float> buf(n_embd_loc * n_tok);
            ggml_backend_tensor_get(t, buf.data(), 0, buf.size() * sizeof(float));

            LLAMA_LOG_INFO("DEBUG t_layer_outputs[%d] ptr=%p backend=%s is_output=%d data=%p [%lld x %lld] tok0=[%s] tok_last=[%s]\n",
                il, (void*)t, be ? ggml_backend_name(be) : "NULL", is_out,
                t->data, (long long)n_embd_loc, (long long)n_tok,
                fmt8(buf.data()).c_str(), fmt8(buf.data() + (n_tok - 1) * n_embd_loc).c_str());
        }

        // Check key tensors to trace data flow: post_moe, l_out, attn_residual, result_norm
        for (int i = 0; i < n_nodes; i++) {
            ggml_tensor * node = ggml_graph_node(gf_dbg, i);
            const char * name = ggml_get_name(node);
            if (!name) continue;

            bool is_l_out     = (strncmp(name, "l_out-", 6) == 0);
            bool is_post_moe  = (strncmp(name, "post_moe-", 9) == 0);
            bool is_attn_res  = (strncmp(name, "attn_residual-", 14) == 0);
            bool is_result    = (strcmp(name, "result_norm") == 0 || strcmp(name, "result_embd_raw") == 0);

            if (!is_l_out && !is_post_moe && !is_attn_res && !is_result) continue;

            int layer_id = -1;
            if (is_l_out)    layer_id = atoi(name + 6);
            if (is_post_moe) layer_id = atoi(name + 9);
            if (is_attn_res) layer_id = atoi(name + 14);

            // Only print our target layers
            if (layer_id >= 0) {
                bool target = false;
                for (const auto & idx : layer_output_indices) {
                    if (idx == layer_id) { target = true; break; }
                }
                if (!target) continue;
            }

            bool is_out = (node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0;
            int64_t n_tok = node->ne[1];
            int64_t n_embd_loc = node->ne[0];

            std::vector<float> buf(n_embd_loc * n_tok);
            ggml_backend_tensor_get(node, buf.data(), 0, buf.size() * sizeof(float));

            LLAMA_LOG_INFO("DEBUG %s ptr=%p is_output=%d data=%p [%lld x %lld] tok0=[%s] tok_last=[%s]\n",
                name, (void*)node, is_out,
                node->data, (long long)n_embd_loc, (long long)n_tok,
                fmt8(buf.data()).c_str(), fmt8(buf.data() + (n_tok - 1) * n_embd_loc).c_str());
        }
    }

    // Task 23A (deepseek4, LLAMA_DSV4_EXPERT_LOG=1): one line per ubatch with the number of DISTINCT routed experts per layer over its rows
    if (model.arch == LLM_ARCH_DEEPSEEK4 && !res->t_moe_topk.empty()) {   // deepseek4 fills t_moe_topk only under LLAMA_DSV4_EXPERT_LOG=1
        std::string line;
        double sum = 0;
        int64_t n_tok = 0;
        for (const auto & [il, t] : res->t_moe_topk) {
            n_tok = t->ne[1];
            std::vector<int32_t> ids(ggml_nelements(t));
            ggml_backend_tensor_get(t, ids.data(), 0, ids.size() * sizeof(int32_t));
            std::sort(ids.begin(), ids.end());
            const int64_t d = std::unique(ids.begin(), ids.end()) - ids.begin();
            sum += d;
            line += " " + std::to_string(d);
        }
        LLAMA_LOG_INFO("DSV4_EXPERTS rows=%lld layers=%zu mean=%.2f per_layer=%s\n", (long long) n_tok, res->t_moe_topk.size(),
                            sum / res->t_moe_topk.size(), line.c_str());
    }

    // read back MoE expert selection tensors and accumulate usage counts
    if (cparams.track_expert_usage && !res->t_moe_topk.empty()) {
        std::lock_guard<std::mutex> lock(expert_usage_mutex);

        for (const auto & [il, t] : res->t_moe_topk) {
            if (!t) {
                continue;
            }

            const int64_t n_expert_used = t->ne[0];
            const int64_t n_tok         = t->ne[1];
            const int64_t n_elem        = n_expert_used * n_tok;

            std::vector<int32_t> indices(n_elem);
            ggml_backend_tensor_get(t, indices.data(), 0, n_elem * sizeof(int32_t));

            auto & counts = expert_usage[il];
            if (counts.empty()) {
                counts.resize(model.hparams.n_expert, 0);
            }

            for (int64_t i = 0; i < n_elem; i++) {
                const int32_t expert_id = indices[i];
                if (expert_id >= 0 && expert_id < (int32_t) counts.size()) {
                    counts[expert_id]++;
                }
            }
        }
    }

    ret = GGML_STATUS_SUCCESS;

    return res;
}

int llama_context::encode(const llama_batch & batch_inp) {
    GGML_ASSERT((!batch_inp.token && batch_inp.embd) || (batch_inp.token && !batch_inp.embd)); // NOLINT

    if (batch_inp.n_tokens == 0) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    const auto & hparams = model.hparams;

    const int64_t n_embd  = hparams.n_embd_inp();
    const int64_t n_vocab = model.vocab.n_tokens();

    // note: during encode, we always pass the full sequence starting from pos = 0
    if (!balloc->init(batch_inp, model.vocab, nullptr, n_embd, cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max, true)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens = balloc->get_n_tokens();

    // [TAG_NO_CACHE_PAD]
    // TODO: add new split mode where we pad the input sequences so that ubatch.equal_seqs == true
    const llama_ubatch ubatch = balloc->split_simple(n_tokens);

    // micro-batching is not possible for non-causal encoding, so we process the batch in a single shot
    GGML_ASSERT(cparams.n_ubatch >= n_tokens && "encoder requires n_ubatch >= n_tokens");

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }

    // TODO: this clear of the buffer can easily be forgotten - need something better
    embd_seq.clear();

    sched_reserve();

    n_queued_tokens += n_tokens;

    // reserve output buffer
    if (output_reserve(n_tokens) < n_tokens) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %u outputs\n", __func__, n_tokens);
        return -2;
    };

    for (uint32_t i = 0; i < n_tokens; ++i) {
        output_ids[i] = i;
    }

    n_outputs = n_tokens;

    const auto causal_attn_org = cparams.causal_attn;

    // always use non-causal attention for encoder graphs
    // TODO: this is a tmp solution until we have a proper way to support enc-dec models
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12181#issuecomment-2730451223
    cparams.causal_attn = false;

    ggml_status status;
    const auto * res = process_ubatch(ubatch, LLM_GRAPH_TYPE_ENCODER, nullptr, status);

    cparams.causal_attn = causal_attn_org;

    if (!res) {
        switch (status) {
            case GGML_STATUS_ABORTED:      return  2;
            case GGML_STATUS_ALLOC_FAILED: return -2;
            case GGML_STATUS_FAILED:       return -3;
            case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
        }
    }

    auto * t_logits = res->get_logits();
    auto * t_embd = res->get_embd_pooled() ? res->get_embd_pooled() : res->get_embd();

    // extract logits
    if (logits.data && t_logits) {
        ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
        GGML_ASSERT(backend_res != nullptr);
        GGML_ASSERT(logits.data != nullptr);

        ggml_backend_tensor_get_async(backend_res, t_logits, logits.data, 0, n_tokens*n_vocab*sizeof(float));
    }

    // extract embeddings
    if (embd.data && t_embd) {
        ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
        GGML_ASSERT(backend_embd != nullptr);

        switch (cparams.pooling_type) {
            case LLAMA_POOLING_TYPE_NONE:
                {
                    // extract token embeddings
                    GGML_ASSERT(embd.data != nullptr);
                    const uint32_t n_embd_out = hparams.n_embd_out();

                    GGML_ASSERT(n_tokens*n_embd_out <= (int64_t) embd.size);
                    ggml_backend_tensor_get_async(backend_embd, t_embd, embd.data, 0, n_tokens*n_embd_out*sizeof(float));
                } break;
            case LLAMA_POOLING_TYPE_MEAN:
            case LLAMA_POOLING_TYPE_CLS:
            case LLAMA_POOLING_TYPE_LAST:
                {
                    // extract sequence embeddings
                    auto & embd_seq_out = embd_seq;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        embd_seq_out[seq_id].resize(n_embd);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd*seq_idx)*sizeof(float), n_embd*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_RANK:
                {
                    // extract the rerank score - n_cls_out floats per sequence
                    auto & embd_seq_out = embd_seq;

                    const uint32_t n_cls_out = hparams.n_cls_out;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        embd_seq_out[seq_id].resize(n_cls_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_UNSPECIFIED:
                {
                    GGML_ABORT("unknown pooling type");
                }
        }
    }

    // extract pre-norm hidden state (used by MTP / Medusa). Copy every
    // position so callers can pick out an arbitrary row — Medusa needs
    // the last-*accepted* row, not just the batch tail.
    {
        auto * t_embd_raw = res->get_embd_raw();
        if (t_embd_raw) {
            const int64_t n_embd = t_embd_raw->ne[0];
            const int64_t n_rows = t_embd_raw->ne[1] > 0 ? t_embd_raw->ne[1] : n_tokens;
            embd_raw.resize((size_t)(n_embd * n_rows));
            embd_raw_n_tokens = (int32_t) n_rows;

            ggml_backend_t backend_raw = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd_raw);
            GGML_ASSERT(backend_raw != nullptr);

            ggml_backend_tensor_get_async(backend_raw, t_embd_raw, embd_raw.data(),
                0, (size_t)(n_embd * n_rows) * sizeof(float));
        } else {
            embd_raw.clear();
            embd_raw_n_tokens = 0;
        }
    }

    // EAGLE3: post-compute layer output read.  The l_out copy tensors
    // (created via ggml_dup in graph build, see "EAGLE3: insert copy nodes")
    // have OUTPUT-preserved buffers that aren't reused.
    if (!layer_output_indices.empty()) {
        bool any = false;
        for (const auto & [il, t] : res->t_layer_outputs) {
            if (!t) continue;
            const int64_t n_embd_loc = t->ne[0];
            const int64_t n_tok      = t->ne[1];
            ggml_backend_t backend_l = ggml_backend_sched_get_tensor_backend(sched.get(), t);
            if (!backend_l) continue;
            auto & buf = layer_output_bufs[il];
            if (layer_output_all_tokens) {
                buf.resize((size_t)(n_embd_loc * n_tok));
                ggml_backend_tensor_get_async(backend_l, t, buf.data(),
                    0, (size_t)(n_embd_loc * n_tok) * sizeof(float));
            } else {
                buf.resize((size_t) n_embd_loc);
                const int64_t last_off = (n_tok - 1) * n_embd_loc * sizeof(float);
                ggml_backend_tensor_get_async(backend_l, t, buf.data(),
                    (size_t) last_off, (size_t) n_embd_loc * sizeof(float));
            }
            any = true;
        }
        if (any) {
            // Sync so user code that reads layer_output_bufs sees a consistent buffer.
            synchronize();
        }
        if (getenv("LLAMA_LAYER_CAPTURE_DEBUG")) {
            for (const auto & [il, buf] : layer_output_bufs) {
                if (buf.empty()) continue;
                float norm = 0.0f;
                int n = (int) std::min<size_t>(64, buf.size());
                for (int i = 0; i < n; ++i) norm += buf[i] * buf[i];
                fprintf(stderr, "CAPTURE_DEBUG: l_out_capture-%d size=%zu norm64=%.4f sample=%.4f,%.4f,%.4f\n",
                        il, buf.size(), sqrtf(norm), buf[0], buf[1], buf[2]);
            }
        }
    }

    // TODO: hacky solution
    if (model.arch == LLM_ARCH_T5 && t_embd) {
        //cross.t_embd = t_embd;

        synchronize();

        cross.n_embd = t_embd->ne[0];
        cross.n_enc  = t_embd->ne[1];
        cross.v_embd.resize(cross.n_embd*cross.n_enc);
        memcpy(cross.v_embd.data(), embd.data, ggml_nbytes(t_embd));

        const auto & batch = balloc->get_batch();

        // remember the sequence ids used during the encoding - needed for cross attention later
        cross.seq_ids_enc.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; i++) {
            cross.seq_ids_enc[i].clear();

            for (int s = 0; s < batch.n_seq_id[i]; s++) {
                const llama_seq_id seq_id = batch.seq_id[i][s];

                cross.seq_ids_enc[i].insert(seq_id);
            }
        }
    }

    return 0;
}

static std::map<llama_seq_id, uint32_t> build_seq_to_output_row(const llama_ubatch & ubatch, uint32_t row_offset) {
    std::map<llama_seq_id, uint32_t> seq_to_row;
    // how many output tokens we have seen so far for this ubatch.
    uint32_t local = 0;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        // skip tokens that are not output.
        if (!ubatch.output[i]) {
            continue;
        }

        const llama_seq_id seq_id = ubatch.seq_id[i][0];
        // row_offset is the number of output tokens before this ubatch.
        seq_to_row[seq_id] = row_offset + local;
        ++local;
    }
    return seq_to_row;
}

static void copy_tensor_async_ints(
    const std::map<llama_seq_id, ggml_tensor*> & tensor_map,
    const buffer_view<llama_token> & sampled,
    const std::map<llama_seq_id, uint32_t> & seq_to_row,
    ggml_backend_sched_t sched) {
    if (!sampled.has_data()) {
        return;
    }

    for (const auto & [seq_id, tensor] : tensor_map) {
        auto it = seq_to_row.find(seq_id);
        if (it == seq_to_row.end()) {
            continue;
        }

        const uint32_t row = it->second;
        GGML_ASSERT(row < sampled.size);

        GGML_ASSERT(ggml_is_contiguous(tensor) && "sampled tokens tensor must be contiguous for async copy");

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        ggml_backend_tensor_get_async(backend, tensor, sampled.data + row, 0, sizeof(sampled.data[row]));
    }
}

static void copy_tensor_async_floats(
    const std::map<llama_seq_id, ggml_tensor*> & tensor_map,
    const buffer_view<float> & dst,
    size_t stride,
    std::vector<uint32_t> & counts,
    const std::map<llama_seq_id, uint32_t> & seq_to_row,
    ggml_backend_sched_t sched) {
    if (!dst.has_data()) {
        return;
    }

    for (const auto & [seq_id, tensor] : tensor_map) {
        auto it = seq_to_row.find(seq_id);
        if (it == seq_to_row.end()) {
            continue;
        }

        const uint32_t row = it->second;
        GGML_ASSERT(row < counts.size());

        GGML_ASSERT(ggml_is_contiguous(tensor) && "logits/probs tensor must be contiguous for async copy");

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        float * row_ptr = dst.data + (size_t) row * stride;
        ggml_backend_tensor_get_async(backend, tensor, row_ptr, 0, ggml_nbytes(tensor));

        // Update the actual number of logits/probabilities that were written for this row.
        counts[row] = ggml_nelements(tensor);
    }
}

static void copy_tensor_async_candidates(
    const std::map<llama_seq_id, ggml_tensor*> & tensor_map,
    const buffer_view<llama_token> & dst,
    size_t stride,
    std::vector<uint32_t> & counts,
    const std::map<llama_seq_id, uint32_t> & seq_to_row,
    ggml_backend_sched_t sched) {
    if (!dst.has_data()) {
        return;
    }

    for (const auto & [seq_id, tensor] : tensor_map) {
        auto it = seq_to_row.find(seq_id);
        if (it == seq_to_row.end()) {
            continue;
        }

        const uint32_t row = it->second;
        GGML_ASSERT(row < counts.size());

        GGML_ASSERT(ggml_is_contiguous(tensor) && "candidates tensor must be contiguous for async copy");

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        llama_token * row_ptr = dst.data + (size_t) row * stride;
        ggml_backend_tensor_get_async(backend, tensor, row_ptr, 0, ggml_nbytes(tensor));

        // Update the actual number of candidates that were written.
        counts[row] = ggml_nelements(tensor);
    }
}

static bool needs_raw_logits(const llama_ubatch & ubatch, const std::map<llama_seq_id, llama_sampler *> & samplers) {
    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
        if (!ubatch.output[i]) {
            continue;
        }

        // Check if the output token has at least one sequence without a backend sampler.
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            llama_seq_id seq_id = ubatch.seq_id[i][j];
            if (samplers.find(seq_id) == samplers.end()) {
                return true;
            }
        }
    }
    return false; // all sequences use backend sampling
}

// ---- LLAMA_BATCH_TRACE=FILE (multi-slot debugging, off unless set) ----------------------------------------------------------------------------
// One line per ubatch (its composition: sequences with their position ranges, the KV length n_kv and the recurrent cell window head / n_rs / rs_z) and,
// at the end of a decode, one line per output row in BATCH order (sequence, position, top-1 token, top-1 minus top-2 logit, the sum of the row). A
// corrupted stream shows up as the first output row whose top-1 / gap differs from the same sequence run alone; the ubatch lines say what shared its
// ubatch. The synchronisation it adds changes the timing (the sum is read back to the host): use it to LOCATE a divergence, not to measure.
static FILE * q4_trace_file() {
    static FILE * f = [] {
        const char * p = getenv("LLAMA_BATCH_TRACE");
        return p && *p ? fopen(p, "a") : nullptr;
    }();
    return f;
}
static uint64_t q4_trace_decode_no = 0;

static void q4_trace_ubatch(FILE * f, uint64_t dno, const llama_ubatch & ub, const llama_memory_context_i * mctx) {
    int64_t n_kv = -1, head = -1, n_rs = -1, rs_z = -2;
    if (const auto * h = dynamic_cast<const llama_memory_hybrid_context *>(mctx)) {
        if (h->get_attn()) n_kv = h->get_attn()->get_n_kv();
        if (h->get_recr()) { head = h->get_recr()->get_head(); n_rs = h->get_recr()->get_n_rs(); rs_z = h->get_recr()->get_rs_z(); }
    }
    fprintf(f, "u d=%" PRIu64 " n_tokens=%u n_seqs=%u n_seq_tokens=%u n_kv=%" PRId64 " rs_head=%" PRId64 " n_rs=%" PRId64 " rs_z=%" PRId64 " seqs=",
            dno, ub.n_tokens, ub.n_seqs, ub.n_seq_tokens, n_kv, head, n_rs, rs_z);
    for (uint32_t s = 0; s < ub.n_seqs; ++s) {
        const uint32_t i0 = s*ub.n_seq_tokens, i1 = i0 + ub.n_seq_tokens - 1;
        fprintf(f, "%s%d:%d-%d", s ? "," : "", (int) ub.seq_id[i0][0], (int) ub.pos[i0], (int) ub.pos[i1]);
    }
    fputc('\n', f);
    fflush(f);
}

int llama_context::decode(const llama_batch & batch_inp) {
    static const bool prof_decode = getenv("LLAMA_PROFILE_DECODE") != nullptr;
    const int64_t t_dec_start = prof_decode ? ggml_time_us() : 0;
    int64_t t_dec_balloc_init = 0, t_dec_sched_reserve = 0, t_dec_mctx_init = 0;
    int64_t t_dec_output_reserve = 0, t_dec_ubatch_loop = 0, t_dec_finalize = 0;

    GGML_ASSERT((!batch_inp.token && batch_inp.embd) || (batch_inp.token && !batch_inp.embd)); // NOLINT

    if (!memory) {
        LLAMA_LOG_DEBUG("%s: cannot decode batches with this context (calling encode() instead)\n", __func__);
        return encode(batch_inp);
    }

    if (batch_inp.n_tokens == 0) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    const auto & vocab   = model.vocab;
    const auto & hparams = model.hparams;

    const int64_t n_vocab = vocab.n_tokens();
    const int64_t n_embd  = hparams.n_embd_inp();

    // when computing embeddings, all tokens are output
    const bool output_all   = cparams.embeddings;
    const bool has_samplers = !sampling.samplers.empty();

    const uint32_t n_seq_max = cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max;

    // TODO: avoid this workaround in the future
    if (has_samplers && batch_inp.logits) {
        std::vector<int32_t> seq_output_count(n_seq_max, 0);

        for (int32_t i = 0; i < batch_inp.n_tokens; ++i) {
            if (batch_inp.logits[i] == 0) {
                continue;
            }

            const int ns = batch_inp.n_seq_id ? batch_inp.n_seq_id[i] : 1;

            for (int32_t s = 0; s < ns; ++s) {
                const llama_seq_id seq_id = batch_inp.seq_id ? batch_inp.seq_id[i][s] : 0;

                seq_output_count[seq_id]++;
                if (seq_output_count[seq_id] > 1) {
                    LLAMA_LOG_ERROR("%s: backend sampling requires at most one output token per sequence (seq_id %d had %d)\n",
                            __func__, seq_id, seq_output_count[seq_id]);
                    return -1;
                }
            }
        }
    }

    if (!balloc->init(batch_inp, vocab, memory.get(), n_embd, n_seq_max, output_all)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }
    if (prof_decode) t_dec_balloc_init = ggml_time_us();

    const uint32_t n_tokens_all  = balloc->get_n_tokens();
    const uint32_t n_outputs_all = balloc->get_n_outputs();

    if (model.arch == LLM_ARCH_GLM_DSA) {
        // The DSA cache holds one live sequence, positions 0..n-1 in cells 0..n-1 (the layers read cell index as position).
        // Everything that would break that is an error code here; the graph builder would otherwise mis-attend silently.
        int n_seq_in_batch = 0;
        llama_seq_id the_seq = -1;
        for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
            if (balloc->seq_pos_max(s) < 0) {
                continue;
            }
            n_seq_in_batch++;
            the_seq = s;
        }
        if (n_seq_in_batch > 1) {
            LLAMA_LOG_ERROR("%s: glm-dsa supports one sequence per batch and one live sequence per context (got %d in the batch)\n", __func__, n_seq_in_batch);
            return -1;
        }
        if (n_tokens_all > cparams.n_batch) {
            // before the generic n_tokens_all <= n_batch assert below, so an over-long batch is an error code, not an abort
            LLAMA_LOG_ERROR("%s: glm-dsa: batch of %u tokens exceeds n_batch = %u\n", __func__, n_tokens_all, cparams.n_batch);
            return -1;
        }
        auto * hyb = dynamic_cast<llama_memory_hybrid *>(memory.get());
        if (the_seq >= 0 && hyb) {
            // continue the sequence exactly where it ends (a fresh one starts at 0) and hold no other sequence's cells
            const llama_pos n_past = hyb->seq_pos_max(the_seq) + 1;
            if (balloc->seq_pos_min(the_seq) != n_past) {
                LLAMA_LOG_ERROR("%s: glm-dsa: seq %d must continue at position %d (the cache holds %d tokens), batch starts at %d\n",
                        __func__, (int) the_seq, (int) n_past, (int) n_past, (int) balloc->seq_pos_min(the_seq));
                return -1;
            }
            if (!hyb->get_mem_attn()->is_dense_prefix(the_seq, n_past)) {
                LLAMA_LOG_ERROR("%s: glm-dsa: the DSA cache does not hold exactly positions 0..%d of seq %d (another sequence is live, or the sequence was edited); clear the memory first\n",
                        __func__, (int) n_past - 1, (int) the_seq);
                return -1;
            }
        }
    }

    if (model.arch == LLM_ARCH_DEEPSEEK4) {
        // The V4 memory holds one slot per sequence (Task 25A): the window ring and the Compressor / Indexer state are per sequence and the entry arrays are position
        // addressed. A token must belong to exactly one sequence (the batch allocator already rejects ids >= n_seq_max and a gap in any sequence's positions against
        // the memory); a batch may carry several sequences, in any token order. The memory's init_batch checks the rest (a poisoned slot, per-sequence context).
        for (int32_t i = 0; i < batch_inp.n_tokens; ++i) {
            if (batch_inp.n_seq_id && batch_inp.n_seq_id[i] != 1) {
                LLAMA_LOG_ERROR("%s: deepseek4: token %d belongs to %d sequences (exactly one is supported)\n", __func__, i, batch_inp.n_seq_id[i]);
                return -1;
            }
        }
        if (n_tokens_all > cparams.n_batch) {
            LLAMA_LOG_ERROR("%s: deepseek4: batch of %u tokens exceeds n_batch = %u\n", __func__, n_tokens_all, cparams.n_batch);
            return -1;
        }
    }

    if (output_all) {
        // require that all tokens are output
        if (n_outputs_all != n_tokens_all) {
            LLAMA_LOG_ERROR("%s: pooled embedding requires that all tokens are output (n_outputs_all = %d, n_tokens_all = %d)\n",
                    __func__, n_outputs_all, n_tokens_all);
            return -1;
        }
    }

    GGML_ASSERT(n_tokens_all <= cparams.n_batch);

    GGML_ASSERT((cparams.causal_attn || cparams.n_ubatch >= n_tokens_all) && "non-causal attention requires n_ubatch >= n_tokens");

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }
    n_queued_tokens += n_tokens_all;

    // TODO: this clear of the buffer can easily be forgotten - need something better
    embd_seq.clear();
    output_swaps.clear();

    sched_reserve();
    if (prof_decode) t_dec_sched_reserve = ggml_time_us();

    bool did_optimize = false;

    // handle any pending shifts/copies
    memory_update(false);

    llama_memory_context_ptr mctx;

    balloc->set_zaya_sf_n_verify(zaya_sf_n_verify);
    while (true) {
        mctx = memory->init_batch(*balloc, cparams.n_ubatch, output_all);
        if (!mctx) {
            return -2;
        }

        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    LLAMA_LOG_ERROR("%s: unexpected memory context status: %d\n", __func__, mctx->get_status());

                    return -2;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
                {
                    if (!did_optimize) {
                        did_optimize = true;

                        if (memory_update(true)) {
                            LLAMA_LOG_DEBUG("%s: retrying batch size %d after cache optimization\n", __func__, balloc->get_n_tokens());

                            continue;
                        }
                    }

                    LLAMA_LOG_WARN("%s: failed to find a memory slot for batch of size %d\n", __func__, balloc->get_n_tokens());

                    return 1;
                }
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: compute failed while preparing batch of size %d\n", __func__, balloc->get_n_tokens());

                    return -2;
                }
        }

        break;
    }
    if (prof_decode) t_dec_mctx_init = ggml_time_us();

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
        return -2;
    };
    if (prof_decode) t_dec_output_reserve = ggml_time_us();

    int64_t n_outputs_prev = 0;

    do {
        const auto & ubatch = mctx->get_ubatch();

        // count the outputs in this ubatch
        {
            int32_t n_outputs_new = 0;

            if (n_outputs_all == n_tokens_all) {
                n_outputs_new = ubatch.n_tokens;
            } else {
                for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
                    n_outputs_new += (int32_t) (ubatch.output[i] != 0);
                }
            }

            // needs to happen before the graph is built
            n_outputs = n_outputs_new;
        }

        const int64_t t_pubatch_pre = prof_decode ? ggml_time_us() : 0;
        ggml_status status;
        const auto * res = process_ubatch(ubatch, LLM_GRAPH_TYPE_DECODER, mctx.get(), status);
        const int64_t t_pubatch_post = prof_decode ? ggml_time_us() : 0;
        if (FILE * tf = q4_trace_file()) {
            q4_trace_ubatch(tf, q4_trace_decode_no, ubatch, mctx.get());   // after process_ubatch: the memory has applied THIS ubatch (head / n_rs / rs_z)
        }

        if (!res) {
            // the last ubatch failed or was aborted -> remove all positions of that ubatch from the memory module
            llama_pos pos_min[LLAMA_MAX_SEQ];
            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                pos_min[s] = std::numeric_limits<llama_pos>::max();
            }

            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                const auto & seq_id = ubatch.seq_id[i][0];

                pos_min[seq_id] = std::min(pos_min[seq_id], ubatch.pos[i]);
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (pos_min[s] == std::numeric_limits<llama_pos>::max()) {
                    continue;
                }

                LLAMA_LOG_WARN("%s: removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", __func__, s, pos_min[s]);

                memory->seq_rm(s, pos_min[s], -1);
            }

            switch (status) {
                case GGML_STATUS_ABORTED:      return  2;
                case GGML_STATUS_ALLOC_FAILED: return -2;
                case GGML_STATUS_FAILED:       return -3;
                case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
            }
        }

        // plot the computation graph in dot format (for debugging purposes)
        //if (n_past%100 == 0) {
        //    ggml_graph_dump_dot(gf, NULL, "llama.dot");
        //}

        const int64_t t_post_a = prof_decode ? ggml_time_us() : 0;

        auto * t_logits = res->get_logits();
        auto * t_embd   = cparams.embeddings ? res->get_embd() : nullptr;

        if (t_embd && res->get_embd_pooled()) {
            t_embd = res->get_embd_pooled();
        }

        // extract logits
        if (logits.data && t_logits && n_outputs > 0 && needs_raw_logits(ubatch, sampling.samplers)) {
            ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
            GGML_ASSERT(backend_res != nullptr);
            GGML_ASSERT(logits.data != nullptr);

            float * logits_out = logits.data + n_outputs_prev*n_vocab;

            if (n_outputs) {
                GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                GGML_ASSERT((n_outputs_prev + n_outputs)*n_vocab <= (int64_t) logits.size);
                ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));
            }
        }
        // extract shortcut hidden states (all heads, cheap)
        for (const auto & [head_idx, t_sh] : res->t_shortcut_hidden) {
            if (t_sh && n_outputs > 0) {
                ggml_backend_t be = ggml_backend_sched_get_tensor_backend(sched.get(), t_sh);
                if (be) {
                    const int64_t n_embd_h = t_sh->ne[0];
                    auto & buf = shortcut_hidden_bufs[head_idx];
                    buf.resize(n_outputs * n_embd_h);
                    ggml_backend_tensor_get_async(be, t_sh, buf.data(), 0,
                                                  n_outputs * n_embd_h * sizeof(float));
                }
            }
        }

        // extract shortcut logits (primary head only)
        for (const auto & [head_idx, t_sc] : res->t_shortcut_logits) {
            if (t_sc && n_outputs > 0) {
                ggml_backend_t backend_sc = ggml_backend_sched_get_tensor_backend(sched.get(), t_sc);
                if (backend_sc) {
                    auto & buf = shortcut_logits_bufs[head_idx];
                    buf.resize(n_outputs * n_vocab);
                    ggml_backend_tensor_get_async(backend_sc, t_sc, buf.data(), 0,
                                                  n_outputs * n_vocab * sizeof(float));
                }
            }
        }

        // extract in-graph shortcut token + confidence (primary head).
        // Read from the LAST output position (for spec-dec, the draft comes
        // from the most recent token in the batch — the one furthest ahead).
        for (const auto & [head_idx, t_tok] : res->t_shortcut_token) {
            if (t_tok && n_outputs > 0) {
                ggml_backend_t be = ggml_backend_sched_get_tensor_backend(sched.get(), t_tok);
                if (be) {
                    int32_t tok = -1;
                    const size_t offset = (n_outputs - 1) * sizeof(int32_t);
                    ggml_backend_tensor_get_async(be, t_tok, &tok, offset, sizeof(int32_t));
                    // Complete the copy before consuming or releasing the stack destination.
                    ggml_backend_synchronize(be);
                    shortcut_token_buf[head_idx] = tok;
                }
            }
        }
        for (const auto & [head_idx, t_conf] : res->t_shortcut_confidence) {
            if (t_conf && n_outputs > 0) {
                ggml_backend_t be = ggml_backend_sched_get_tensor_backend(sched.get(), t_conf);
                if (be) {
                    float conf = 0.0f;
                    const size_t offset = (n_outputs - 1) * sizeof(float);
                    ggml_backend_tensor_get_async(be, t_conf, &conf, offset, sizeof(float));
                    ggml_backend_synchronize(be);
                    shortcut_conf_buf[head_idx] = conf;
                }
            }
        }

        const int64_t t_post_b = prof_decode ? ggml_time_us() : 0;

        // extract embeddings
        if (embd.data && t_embd && n_outputs > 0) {
            ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
            GGML_ASSERT(backend_embd != nullptr);

            switch (cparams.pooling_type) {
                case LLAMA_POOLING_TYPE_NONE:
                    {
                        // extract token embeddings
                        GGML_ASSERT(embd.data != nullptr);
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        float * embd_out = embd.data + n_outputs_prev*n_embd_out;

                        if (n_outputs) {
                            GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                            GGML_ASSERT((n_outputs_prev + n_outputs)*n_embd_out <= (int64_t) embd.size);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_out, 0, n_outputs*n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_MEAN:
                case LLAMA_POOLING_TYPE_CLS:
                case LLAMA_POOLING_TYPE_LAST:
                    {
                        // extract sequence embeddings (cleared before processing each batch)
                        auto & embd_seq_out = embd_seq;

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_embd);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd*seq_idx)*sizeof(float), n_embd*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_RANK:
                    {
                        // extract the rerank score - n_cls_out floats per sequence
                        auto & embd_seq_out = embd_seq;

                        const uint32_t n_cls_out = hparams.n_cls_out;

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_cls_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_UNSPECIFIED:
                    {
                        GGML_ABORT("unknown pooling type");
                    }
            }
        }

        const int64_t t_post_c = prof_decode ? ggml_time_us() : 0;

        // Defer t_embd_raw extraction: record the tensor + output count
        // here; get_embeddings_raw_ith lazily copies ONLY the row the
        // caller asks for (~21 KB instead of the full 9-row × 5 KB/row
        // block that was forcing a synchronous 50 ms copy per iter into
        // a pageable std::vector destination).
        {
            auto * t_embd_raw = res->get_embd_raw();
            if (t_embd_raw && (n_outputs > 0 || t_embd_raw->ne[1] > 0)) {
                embd_raw_pending_tensor   = t_embd_raw;
                embd_raw_pending_n_tokens = (int32_t) (t_embd_raw->ne[1] > 0 ? t_embd_raw->ne[1] : n_outputs);
                // Invalidate any previous materialised copy.
                embd_raw.clear();
                embd_raw_n_tokens = 0;
                embd_raw_row_valid.clear();
            } else {
                embd_raw.clear();
                embd_raw_n_tokens = 0;
                embd_raw_pending_tensor = nullptr;
                embd_raw_pending_n_tokens = 0;
                embd_raw_row_valid.clear();
            }
        }

        // deepseek4 debug dump (LLAMA_DSV4_DUMP_LAYERS; the list is empty unless the variable was set when the graph was built)
        if (!res->t_dsv4_dump.empty()) {
            synchronize();
            dsv4_dump_write(dsv4_dump, res->dsv4_dump_dir, hparams.n_embd, hparams.hc_mult, ubatch.pos[0], ubatch.n_tokens, ubatch.token, res->t_dsv4_dump,
                [&](int il) { return hparams.dsv4_original_layer((uint32_t) il); },
                [&](ggml_tensor * t, void * dst, size_t n) {
                    ggml_backend_t be = ggml_backend_sched_get_tensor_backend(sched.get(), t);
                    GGML_ASSERT(be && "deepseek4 dump: tensor has no backend");
                    ggml_backend_tensor_get(t, dst, 0, n);
                }, (int64_t) cparams.n_ctx, res->dsv4_act_sim);
        }

        // deepseek4 DSpark tap (Task 16D): every row of the ubatch goes to the host ring, so the draft sees the last positions of a prompt whatever its last ubatch size was
        if (res->t_dsv4_hid) {
            dsv4_hid_store(ubatch, res->t_dsv4_hid);
        }

        // EAGLE3: layer output capture is now lazy.  Instead of copying
        // tensors to host buffers post-compute (which forced a D2H sync to
        // pageable std::vector memory and added ~150ms per layer), record
        // the device-side tensor handle here and defer the copy until
        // llama_get_layer_output() is called.  That moves the sync to
        // exactly one point in the consumer's flow.
        if (!layer_output_indices.empty()) {
            layer_output_pending.clear();
            for (const auto & [il, t] : res->t_layer_outputs) {
                if (!t) continue;
                layer_output_pending[il] = t;
            }
        }

        // Copy backend sampling output if this ubatch produced any sampling tensors.
        if (has_samplers && (!res->t_sampled.empty() || !res->t_sampled_probs.empty() || !res->t_sampled_logits.empty())) {
            const auto seq_to_output_row = build_seq_to_output_row(ubatch, n_outputs_prev);
            const auto stride = n_vocab;

            // async copy the sampling data from the backend to the host
            copy_tensor_async_ints(res->t_sampled, sampling.sampled, seq_to_output_row, sched.get());

            copy_tensor_async_floats    (res->t_sampled_logits, sampling.logits,     stride, sampling.logits_count,     seq_to_output_row, sched.get());
            copy_tensor_async_floats    (res->t_sampled_probs,  sampling.probs,      stride, sampling.probs_count,      seq_to_output_row, sched.get());
            copy_tensor_async_candidates(res->t_candidates,     sampling.candidates, stride, sampling.candidates_count, seq_to_output_row, sched.get());
        }

        const int64_t t_post_d = prof_decode ? ggml_time_us() : 0;

        n_outputs_prev += n_outputs;

        if (prof_decode) {
            const int64_t t_post_loop = ggml_time_us();
            fprintf(stderr, "UBATCH_LOOP ntok=%u  process=%.2fms  logits_get=%.2fms  embd_get=%.2fms  embd_raw_get=%.2fms  post_tail=%.2fms\n",
                    ubatch.n_tokens,
                    (t_pubatch_post - t_pubatch_pre) / 1000.0,
                    (t_post_b - t_post_a) / 1000.0,
                    (t_post_c - t_post_b) / 1000.0,
                    (t_post_d - t_post_c) / 1000.0,
                    (t_post_loop - t_post_d) / 1000.0);
        }
    } while (mctx->next());
    if (prof_decode) t_dec_ubatch_loop = ggml_time_us();

    // set to total number of outputs in the batch, for use in llama_get_logits_ith
    n_outputs = n_outputs_all;

    // set output mappings
    if (n_outputs > 0) {
        bool sorted_output = true;

        auto & out_ids = balloc->get_out_ids();

        GGML_ASSERT(out_ids.size() == (size_t) n_outputs);

        for (int64_t i = 0; i < n_outputs; ++i) {
            int64_t out_id = out_ids[i];
            output_ids[out_id] = i;
            if (out_id != i) {
                sorted_output = false;
            }
        }

        // make the outputs have the same order they had in the user-provided batch
        // note: this is mostly relevant for recurrent models atm
        if (!sorted_output && n_outputs > 1) {
            GGML_ASSERT((size_t) n_outputs == out_ids.size());

            // TODO: is there something more efficient which also minimizes swaps?
            // selection sort, to minimize swaps (from https://en.wikipedia.org/wiki/Selection_sort)
            for (uint32_t i = 0; i < n_outputs - 1; ++i) {
                uint32_t j_min = i;
                for (uint32_t j = i + 1; j < n_outputs; ++j) {
                    if (out_ids[j] < out_ids[j_min]) {
                        j_min = j;
                    }
                }
                if (j_min == i) {
                    continue;
                }
                std::swap(out_ids[i], out_ids[j_min]);

                // remember the swaps and apply them lazily upon logits/embeddings access
                output_swaps.push_back({ i, j_min });
            }

            std::fill(output_ids.begin(), output_ids.end(), -1);

            for (uint32_t i = 0; i < n_outputs; ++i) {
                output_ids[out_ids[i]] = i;
            }
        }
    }

    // wait for the computation to finish (automatically done when obtaining the model output)
    //synchronize();

    if (FILE * tf = q4_trace_file()) {
        const uint64_t dno = q4_trace_decode_no++;
        if (n_outputs > 0 && logits.data) {
            synchronize();   // also applies output_swaps: row i of `logits` is now the i-th output in batch order
            const auto & b = balloc->get_batch();
            const int64_t V = model.vocab.n_tokens();
            int64_t row = 0;
            for (int32_t t = 0; t < b.n_tokens; ++t) {
                if (b.logits && !b.logits[t]) continue;
                const float * l = logits.data + row*V;
                int64_t a1 = 0, a2 = -1;
                double sum = 0.0;
                for (int64_t k = 0; k < V; ++k) {
                    sum += l[k];
                    if (l[k] > l[a1]) { a2 = a1; a1 = k; } else if (k != a1 && (a2 < 0 || l[k] > l[a2])) { a2 = k; }
                }
                fprintf(tf, "o d=%" PRIu64 " row=%" PRId64 " seq=%d pos=%d top1=%" PRId64 " gap=%.4f sum=%.6f\n", dno, row,
                        b.seq_id ? (int) b.seq_id[t][0] : 0, b.pos ? (int) b.pos[t] : t, a1, a2 >= 0 ? (double) (l[a1] - l[a2]) : 0.0, sum);
                ++row;
            }
            fflush(tf);
        }
    }

    if (prof_decode) {
        t_dec_finalize = ggml_time_us();
        fprintf(stderr, "DECODE_PROFILE ntok=%u  balloc=%.2fms  sched_res=%.2fms  mctx_init=%.2fms  out_res=%.2fms  ubatch_loop=%.2fms  finalize=%.2fms  TOTAL=%.2fms\n",
                n_tokens_all,
                (t_dec_balloc_init - t_dec_start) / 1000.0,
                (t_dec_sched_reserve - t_dec_balloc_init) / 1000.0,
                (t_dec_mctx_init - t_dec_sched_reserve) / 1000.0,
                (t_dec_output_reserve - t_dec_mctx_init) / 1000.0,
                (t_dec_ubatch_loop - t_dec_output_reserve) / 1000.0,
                (t_dec_finalize - t_dec_ubatch_loop) / 1000.0,
                (t_dec_finalize - t_dec_start) / 1000.0);
    }

    return 0;
}

//
// output
//

uint32_t llama_context::output_reserve(int32_t n_outputs) {

    const auto & hparams = model.hparams;
    const auto & vocab   = model.vocab;

    const int64_t n_outputs_max = std::max<int64_t>(n_outputs, n_seq_max());

    const auto n_batch    = cparams.n_batch;
    const auto n_vocab    = vocab.n_tokens();
    const auto n_embd_out = hparams.n_embd_out();

    bool has_logits = true;
    bool has_embd   = cparams.embeddings;

    // TODO: hacky enc-dec support
    if (model.arch == LLM_ARCH_T5) {
        has_logits = true;
        has_embd   = true;
    }


    size_t backend_float_count = 0;
    size_t backend_token_count = 0;

    logits.size = has_logits ? n_vocab*n_outputs_max : 0;
    embd.size   = has_embd ? n_embd_out*n_outputs_max : 0;

    // Allocate backend sampling output buffers if there are backend samplers configured.
    const bool has_sampling = !sampling.samplers.empty();
    if (has_sampling) {
        backend_float_count = 2 * n_vocab * n_outputs_max;      // logits + probs
        backend_token_count = (1 + n_vocab) * n_outputs_max;    // sampled + candidates
    }

    if (output_ids.empty()) {
        // init, never resized afterwards
        output_ids.resize(n_batch);
    }

    const size_t prev_size = buf_output ? ggml_backend_buffer_get_size(buf_output.get()) : 0;
    const size_t new_size  =
        (logits.size + embd.size + backend_float_count) * sizeof(float) +
        (                          backend_token_count) * sizeof(llama_token);

    // alloc only when more than the current capacity is required
    // TODO: also consider shrinking the buffer
    if (!buf_output || prev_size < new_size) {
        if (buf_output) {
#ifndef NDEBUG
            // This doesn't happen often, but may be annoying in some cases (like the HellaSwag benchmark)
            LLAMA_LOG_DEBUG("%s: reallocating output buffer from size %.02f MiB to %.02f MiB\n", __func__, prev_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
#endif
            synchronize();

            // TODO: not needed?
            buf_output = nullptr;
            logits.data = nullptr;
            embd.data = nullptr;
        }

        auto * buft = ggml_backend_cpu_buffer_type();
        // try to use the host buffer of the device where the output tensor is allocated for faster transfer to system memory
        auto * output_dev = model.dev_output();
        auto * output_dev_host_buft = output_dev ? ggml_backend_dev_host_buffer_type(output_dev) : nullptr;
        if (output_dev_host_buft) {
            buft = output_dev_host_buft;
        }
        buf_output.reset(ggml_backend_buft_alloc_buffer(buft, new_size));
        if (buf_output == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to allocate output buffer of size %.2f MiB\n", __func__, new_size / (1024.0 * 1024.0));
            return 0;
        }
    }

    float * output_base = (float *) ggml_backend_buffer_get_base(buf_output.get());

    size_t offset = 0;
    uint8_t * base = (uint8_t *) output_base;

    logits = has_logits ? buffer_view<float>{output_base, logits.size} : buffer_view<float>{nullptr, 0};
    offset += logits.size * sizeof(float);

    embd = has_embd ? buffer_view<float>{(float *) (base + offset), embd.size} : buffer_view<float>{nullptr, 0};
    offset += embd.size * sizeof(float);

    sampling.logits     = {nullptr, 0};
    sampling.probs      = {nullptr, 0};
    sampling.sampled    = {nullptr, 0};
    sampling.candidates = {nullptr, 0};

    if (has_sampling) {
        sampling.logits = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.logits.size * sizeof(float);

        sampling.probs = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.probs.size * sizeof(float);

        sampling.sampled = {(llama_token *) (base + offset), (size_t)n_outputs_max};
        offset += sampling.sampled.size * sizeof(llama_token);

        sampling.candidates = {(llama_token *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.candidates.size * sizeof(llama_token);

        // The count vectors keep track of the actual number of logits/probs/candidates
        // copied from the backend for each output row.

        sampling.logits_count.resize(n_outputs_max);
        sampling.probs_count.resize(n_outputs_max);
        sampling.candidates_count.resize(n_outputs_max);

        std::fill(sampling.logits_count.begin(),     sampling.logits_count.end(),     0);
        std::fill(sampling.probs_count.begin(),      sampling.probs_count.end(),      0);
        std::fill(sampling.candidates_count.begin(), sampling.candidates_count.end(), 0);

        std::fill_n(sampling.sampled.data, sampling.sampled.size, LLAMA_TOKEN_NULL);
    }

    // set all ids as invalid (negative)
    std::fill(output_ids.begin(), output_ids.end(), -1);

    this->n_outputs = 0;

    return n_outputs_max;
}

void llama_context::output_reorder() {
    const uint64_t n_vocab = model.vocab.n_tokens();
    const uint64_t n_embd  = model.hparams.n_embd;

    for (size_t s = 0; s < output_swaps.size(); ++s) {
        const uint64_t i0 = output_swaps[s].i0;
        const uint64_t i1 = output_swaps[s].i1;

        if (logits.size > 0) {
            for (uint64_t k = 0; k < n_vocab; k++) {
                std::swap(logits.data[i0*n_vocab + k], logits.data[i1*n_vocab + k]);
            }
        }

        if (embd.size > 0) {
            for (uint64_t k = 0; k < n_embd; k++) {
                std::swap(embd.data[i0*n_embd + k], embd.data[i1*n_embd + k]);
            }
        }

        if (sampling.logits.has_data()) {
            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.logits.data[i0*n_vocab + k], sampling.logits.data[i1*n_vocab + k]);
            }
        }

        if (sampling.probs.has_data()) {
            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.probs.data[i0*n_vocab + k], sampling.probs.data[i1*n_vocab + k]);
            }
        }

        if (sampling.candidates.has_data()) {
            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.candidates.data[i0*n_vocab + k], sampling.candidates.data[i1*n_vocab + k]);
            }
        }

        if (sampling.sampled.has_data()) {
            std::swap(sampling.sampled.data[i0], sampling.sampled.data[i1]);
        }

        if (!sampling.logits_count.empty()) {
            std::swap(sampling.logits_count[i0], sampling.logits_count[i1]);
        }

        if (!sampling.probs_count.empty()) {
            std::swap(sampling.probs_count[i0], sampling.probs_count[i1]);
        }

        if (!sampling.candidates_count.empty()) {
            std::swap(sampling.candidates_count[i0], sampling.candidates_count[i1]);
        }
    }

    output_swaps.clear();
}

//
// graph
//

uint32_t llama_context::graph_max_nodes(uint32_t n_tokens) const {
    if (model.arch == LLM_ARCH_QWEN3NEXT || model.arch == LLM_ARCH_KIMI_LINEAR || model.arch == LLM_ARCH_QWEN35 || model.arch == LLM_ARCH_QWEN35MOE || model.arch == LLM_ARCH_QWEN4EXP) {
        return std::max<uint32_t>(n_tokens * 40, 32u * model.n_tensors());
    }
    if (model.arch == LLM_ARCH_INKLING2_LOOP) {
        // 48 effective calls (prelude + 3x 12-layer loop + coda) with shortconvs, rel-pos-bias, and MoE
        return std::max<uint32_t>(24576u, 32u * model.n_tensors());
    }
    if (model.arch == LLM_ARCH_GLM_DSA) {
        return std::max<uint32_t>(glm_dsa_graph_max_nodes(n_tokens), 8u*model.n_tensors());
    }
    uint32_t res = std::max<uint32_t>(1024u, 8u*model.n_tensors());
    if (model.arch == LLM_ARCH_DEEPSEEK4) {
        // the V4 decode graph is ~340 nodes per ratio-4 layer (10743 for the 43-layer model) and does not grow with the
        // tensor count; 8 x n_tensors left the tiny test model within 2 percent of its reserve graph (the debug dump's extra outputs overflowed the scheduler's hash set)
        res = std::max<uint32_t>(res, 1024u + 450u * (model.hparams.n_layer + model.hparams.dsv4_n_mtp) + 64u * model.hparams.dsv4_n_engram_layers);
        // Task 25A: the attention core is unrolled per sequence of a ubatch, up to n_seq_max
        // sequences: every sequence beyond the first adds its own compressor / indexer / sparse-attention nodes to every layer
        // Task 25B: the default core is batched (its node count does not depend on the number of sequences); the unrolled reference (LLAMA_DSV4_MS_UNROLLED=1) still grows
        if (dsv4_ms_unrolled_from_env()) {
            res += (cparams.n_seq_max - 1) * DSV4_NODES_PER_SEQ_LAYER * model.hparams.n_layer;
        } else if (cparams.n_seq_max > 1) {
            res += DSV4_NODES_BATCHED_LAYER * model.hparams.n_layer;
        }
    }
    for (const auto & lora : model.loras) {
        res += lora->get_n_nodes();
    }
    return res;
}

llm_graph_result * llama_context::get_gf_res_reserve() const {
    return static_cast<llm_graph_result *>(gf_res_reserve.get());
}

ggml_cgraph * llama_context::graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only, size_t * sizes) {
    LLAMA_LOG_DEBUG("%s: reserving a graph for ubatch with n_tokens = %4u, n_seqs = %2u, n_outputs = %4u\n", __func__, n_tokens, n_seqs, n_outputs);
    GGML_ASSERT(n_outputs >= 1);

    if (n_tokens % n_seqs != 0) {
        n_tokens = ((n_tokens + (n_seqs - 1)) / n_seqs) * n_seqs; // round to next multiple of n_seqs
        n_outputs = std::max(n_outputs, n_tokens);

        LLAMA_LOG_DEBUG("%s: making n_tokens a multiple of n_seqs - n_tokens = %u, n_seqs = %u, n_outputs = %u\n", __func__, n_tokens, n_seqs, n_outputs);
    }

    ggml_backend_sched_reset(sched.get());

    // when the scheduler is reset, we cannnot reuse the old graph, so we reset the previous graph result to prevent that
    gf_res_prev->reset();

    // store the n_outputs as it is, and restore it afterwards
    // TODO: not sure if needed, might simplify in the future by removing this
    const auto save_n_outputs = this->n_outputs;

    this->n_outputs = n_outputs;

    llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
    llama_ubatch ubatch = balloc.ubatch_reserve(n_tokens/n_seqs, n_seqs);

    // set one output token per sequence in order to activate all backend samplers
    std::vector<llama_seq_id> seq_ids(n_seqs);
    for (uint32_t i = 0; i < n_seqs; ++i) {
        seq_ids[i] = i;
        ubatch.n_seq_id[i] = 1;
        ubatch.seq_id[i] = &seq_ids[i];
        ubatch.output[i] = true;
    }

    auto * res = gf_res_reserve.get();
    current_graph_res = res;

    const auto gparams = graph_params(res, ubatch, mctx, LLM_GRAPH_TYPE_DEFAULT);

    res->reset();

    auto * gf = model.build_graph(gparams);

    this->n_outputs = save_n_outputs;

    // initialize scheduler with the specified graph
    if (split_only) {
        if (sizes) {
            ggml_backend_sched_reserve_size(sched.get(), gf, sizes);
        } else {
            ggml_backend_sched_split_graph(sched.get(), gf);
        }
    } else if (!ggml_backend_sched_reserve(sched.get(), gf)) {
        GGML_ASSERT(!sizes);
        LLAMA_LOG_ERROR("%s: failed to allocate compute buffers\n", __func__);
        return nullptr;
    }

    return gf;
}

llm_graph_params llama_context::graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const {
    return {
        /*.arch        =*/ model.arch,
        /*.hparams     =*/ model.hparams,
        /*.cparams     =*/ cparams,
        /*.ubatch      =*/ ubatch,
        /*.gtype       =*/ gtype,
        /*.sched       =*/ sched.get(),
        /*.backend_cpu =*/ backend_cpu,
        /*.cvec        =*/ &cvec,
        /*.loras       =*/ &loras,
        /*.mctx        =*/ mctx,
        /*.cross       =*/ &cross,
        /*.layers      =*/ &model.layers,
        /*.littlebit   =*/ &model.littlebit,
        /*.samplers    =*/ sampling.samplers,
        /*.n_outputs   =*/ n_outputs,
        /*.cb          =*/ graph_get_cb(),
        /*.res         =*/ res,
        /*.zero3_opt   =*/ zero3_on ? opt_ctx : nullptr,
        /*.zero3_base_model =*/ (zero3_on && zero3_base_on) ? const_cast<llama_model *>(&model) : nullptr,
        /*.tequila     =*/ nullptr,
        /*.dynaexq     =*/ model.dynaexq.get(),
    };
}

ggml_status llama_context::graph_compute(
            ggml_cgraph * gf,
                   bool   batched) {
    int n_threads        = batched ? cparams.n_threads_batch : cparams.n_threads;
    ggml_threadpool_t tp = batched ? threadpool_batch        : threadpool;

    if (backend_cpu != nullptr) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto * set_threadpool_fn = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
        if (set_threadpool_fn) {
            set_threadpool_fn(backend_cpu, tp);
        }
    }

    // set the number of threads for all the backends
    for (const auto & set_n_threads_fn : set_n_threads_fns) {
        set_n_threads_fn.second(set_n_threads_fn.first, n_threads);
    }

    auto status = ggml_backend_sched_graph_compute_async(sched.get(), gf);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async failed with error %d\n", __func__, status);
    }

    // fprintf(stderr, "splits: %d\n", ggml_backend_sched_get_n_splits(sched));

    return status;
}

llm_graph_cb llama_context::graph_get_cb() const {
    return [&](const llama_ubatch & ubatch, ggml_tensor * cur, const char * name, int il) {
        if (il >= 0) {
            ggml_format_name(cur, "%s-%d", name, il);
        } else {
            ggml_set_name(cur, name);
        }

        // norm may be automatically assigned to the backend of the previous layer, increasing data transfer between backends
        // FIXME: fix in ggml_backend_sched
        const bool full_offload = model.n_gpu_layers() > model.hparams.n_layer;
        if (ubatch.n_tokens < 32 || full_offload) {
            if (il != -1 && strcmp(name, "norm") == 0) {
                const auto & dev_layer = model.dev_layer(il);
                for (const auto & backend : backends) {
                    if (ggml_backend_get_device(backend.get()) == dev_layer) {
                        if (ggml_backend_supports_op(backend.get(), cur)) {
                            ggml_backend_sched_set_tensor_backend(sched.get(), cur, backend.get());
                        }
                    }
                }
            }
        }

        // EAGLE3: capture intermediate layer outputs
        if (il >= 0 && strcmp(name, "l_out") == 0 && !layer_output_indices.empty() && current_graph_res) {
            for (const auto & idx : layer_output_indices) {
                if (idx == il) {
                    ggml_set_output(cur);
                    current_graph_res->t_layer_outputs[il] = cur;
                    break;
                }
            }
        }
    };
}

//
// state save/load
//

class llama_io_write_dummy : public llama_io_write_i {
public:
    llama_io_write_dummy() = default;

    void write(const void * /* src */, size_t size) override {
        size_written += size;
    }

    void write_tensor(const ggml_tensor * /* tensor */, size_t /* offset */, size_t size) override {
        size_written += size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    size_t size_written = 0;
};

class llama_io_write_buffer : public llama_io_write_i {
public:
    llama_io_write_buffer(
            uint8_t * p, size_t len) : ptr(p), buf_size(len) {}

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(const ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        ggml_backend_tensor_get(tensor, ptr, offset, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;
};

class llama_io_read_buffer : public llama_io_read_i {
public:
    llama_io_read_buffer(const uint8_t * p, size_t len) : ptr(p), buf_size(len) {}

    const uint8_t * read(size_t size) override {
        const uint8_t * base_ptr = ptr;
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        ptr += size;
        size_read += size;
        buf_size -= size;
        return base_ptr;
    }

    void read_to(void * dst, size_t size) override {
        memcpy(dst, read(size), size);
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;
};

class llama_io_write_file : public llama_io_write_i {
public:
    llama_io_write_file(llama_file * f) : file(f) {}

    void write(const void * src, size_t size) override {
        file->write_raw(src, size);
        size_written += size;
    }

    void write_tensor(const ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        ggml_backend_tensor_get(tensor, temp_buffer.data(), offset, size);
        write(temp_buffer.data(), temp_buffer.size());
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    llama_file * file;
    size_t size_written = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_read_file : public llama_io_read_i {
public:
    llama_io_read_file(llama_file * f) : file(f) {}

    void read_to(void * dst, size_t size) override {
        file->read_raw(dst, size);
        size_read += size;
    }

    const uint8_t * read(size_t size) override {
        temp_buffer.resize(size);
        read_to(temp_buffer.data(), size);
        return temp_buffer.data();
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    llama_file * file;
    size_t size_read = 0;
    std::vector<uint8_t> temp_buffer;
};

size_t llama_context::state_get_size() {
    llama_io_write_dummy io;
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_get_data(uint8_t * dst, size_t size) {
    llama_io_write_buffer io(dst, size);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_set_data(const uint8_t * src, size_t size) {
    llama_io_read_buffer io(src, size);
    try {
        return state_read_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags) {
    llama_io_write_dummy io;
    try {
        return state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    llama_io_write_buffer io(dst, size);
    try {
        return state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags) {
    llama_io_read_buffer io(src, size);
    try {
        return state_seq_read_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        return 0;
    }
}

bool llama_context::state_load_file(const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // sanity checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_SESSION_MAGIC || version != LLAMA_SESSION_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for session file: %08x, %08x\n", __func__, magic, version);
            return false;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in session file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return false;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t n_state_size_cur = file.size() - file.tell();

        llama_io_read_file io( &file);
        const size_t n_read = state_read_data(io);

        if (n_read != n_state_size_cur) {
            LLAMA_LOG_ERROR("%s: did not read all of the session file data! size %zu, got %zu\n", __func__, n_state_size_cur, n_read);
            return false;
        }
    }

    return true;
}

bool llama_context::state_save_file(const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_SESSION_MAGIC);
    file.write_u32(LLAMA_SESSION_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_write_data(io);

    return true;
}

size_t llama_context::state_seq_load_file(llama_seq_id seq_id, const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // version checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_STATE_SEQ_MAGIC || version != LLAMA_STATE_SEQ_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for sequence state file: %08x, %08x\n", __func__, magic, version);
            return 0;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in sequence state file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return 0;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t state_size = file.size() - file.tell();
        llama_io_read_file io(&file);
        const size_t nread = state_seq_read_data(io, seq_id, 0);
        if (!nread) {
            LLAMA_LOG_ERROR("%s: failed to restore sequence state\n", __func__);
            return 0;
        }
        GGML_ASSERT(nread <= state_size);
        GGML_ASSERT(nread + sizeof(uint32_t) * 3 + sizeof(llama_token) * *n_token_count_out == file.tell());
    }

    return file.tell();
}

size_t llama_context::state_seq_save_file(llama_seq_id seq_id, const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_STATE_SEQ_MAGIC);
    file.write_u32(LLAMA_STATE_SEQ_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_seq_write_data(io, seq_id, 0);

    const size_t res = file.tell();
    GGML_ASSERT(res == sizeof(uint32_t) * 3 + sizeof(llama_token) * n_token_count + io.n_bytes());

    return res;
}

size_t llama_context::state_write_data(llama_io_write_i & io) {
    LLAMA_LOG_DEBUG("%s: writing state\n", __func__);

    // write model info
    {
        LLAMA_LOG_DEBUG("%s: - writing model info\n", __func__);

        const std::string arch_str = llm_arch_name(model.arch);
        io.write_string(arch_str);
        // TODO: add more model-specific info which should prevent loading the session file if not identical
    }

    // write output ids
    {
        LLAMA_LOG_DEBUG("%s: - writing output ids\n", __func__);

        const auto n_outputs    = this->n_outputs;
        const auto & output_ids = this->output_ids;

        std::vector<int32_t> w_output_pos;

        w_output_pos.resize(n_outputs);

        // build a more compact representation of the output ids
        for (size_t i = 0; i < n_batch(); ++i) {
            // map an output id to a position in the batch
            int64_t pos = output_ids[i];
            if (pos >= 0) {
                GGML_ASSERT(pos < n_outputs);
                w_output_pos[pos] = i;
            }
        }

        io.write(&n_outputs, sizeof(n_outputs));

        if (n_outputs) {
            io.write(w_output_pos.data(), n_outputs * sizeof(int32_t));
        }
    }

    // [TAG_CONTEXT_STATE_LOGITS]
    // write logits
    {
        LLAMA_LOG_DEBUG("%s: - writing logits\n", __func__);

        const uint64_t logits_size = std::min((uint64_t) this->logits.size, (uint64_t) n_outputs * model.vocab.n_tokens());

        io.write(&logits_size, sizeof(logits_size));

        if (logits_size) {
            io.write(logits.data, logits_size * sizeof(float));
        }
    }

    // write embeddings
    {
        LLAMA_LOG_DEBUG("%s: - writing embeddings\n", __func__);

        const uint64_t embd_size = std::min((uint64_t) this->embd.size, (uint64_t) n_outputs * model.hparams.n_embd);

        io.write(&embd_size, sizeof(embd_size));

        if (embd_size) {
            io.write(embd.data, embd_size * sizeof(float));
        }
    }

    // TODO: handle sampling buffers and samplers state ?
    //       https://github.com/ggml-org/llama.cpp/pull/17004

    if (memory != nullptr) {
        LLAMA_LOG_DEBUG("%s: - writing memory module\n", __func__);
        memory->state_write(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_read_data(llama_io_read_i & io) {
    LLAMA_LOG_DEBUG("%s: reading state\n", __func__);

    // read model info
    {
        LLAMA_LOG_DEBUG("%s: - reading model info\n", __func__);

        const std::string cur_arch_str = llm_arch_name(model.arch);

        std::string arch_str;
        io.read_string(arch_str);
        if (cur_arch_str != arch_str) {
            throw std::runtime_error(format("wrong model arch: '%s' instead of '%s'", arch_str.c_str(), cur_arch_str.c_str()));
        }
        // TODO: add more info which needs to be identical but which is not verified otherwise
    }

    // read output ids
    {
        LLAMA_LOG_DEBUG("%s: - reading output ids\n", __func__);

        auto n_outputs = this->n_outputs;
        io.read_to(&n_outputs, sizeof(n_outputs));

        if (n_outputs > output_reserve(n_outputs)) {
            throw std::runtime_error("could not reserve outputs");
        }

        std::vector<int32_t> output_pos;

        if (n_outputs) {
            output_pos.resize(n_outputs);
            io.read_to(output_pos.data(), n_outputs * sizeof(int32_t));

            for (int32_t i = 0; i < (int32_t) output_pos.size(); ++i) {
                int32_t id = output_pos[i];
                if ((uint32_t) id >= n_batch()) {
                    throw std::runtime_error(format("invalid output id, %d does not fit in batch size of %u", id, n_batch()));
                }
                this->output_ids[id] = i;
            }

            this->n_outputs = n_outputs;
        }
    }

    // read logits
    {
        LLAMA_LOG_DEBUG("%s: - reading logits\n", __func__);

        uint64_t logits_size;
        io.read_to(&logits_size, sizeof(logits_size));

        if (this->logits.size < logits_size) {
            throw std::runtime_error("logits buffer too small");
        }

        if (logits_size) {
            io.read_to(this->logits.data, logits_size * sizeof(float));
        }
    }

    // read embeddings
    {
        LLAMA_LOG_DEBUG("%s: - reading embeddings\n", __func__);

        uint64_t embd_size;
        io.read_to(&embd_size, sizeof(embd_size));

        if (this->embd.size < embd_size) {
            throw std::runtime_error("embeddings buffer too small");
        }

        if (embd_size) {
            io.read_to(this->embd.data, embd_size * sizeof(float));
        }
    }

    // TODO: handle sampling buffers and samplers state ?
    //       https://github.com/ggml-org/llama.cpp/pull/17004

    if (memory) {
        LLAMA_LOG_DEBUG("%s: - reading memory module\n", __func__);

        memory->state_read(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    GGML_UNUSED(seq_id);

    if (memory) {
        memory->state_write(io, seq_id, flags);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_read_data(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    GGML_UNUSED(seq_id);

    if (memory) {
        memory->state_read(io, seq_id, flags);
    }

    return io.n_bytes();
}

//
// perf
//

llama_perf_context_data llama_context::perf_get_data() const {
    llama_perf_context_data data = {};

    data.t_start_ms  = 1e-3 * t_start_us;
    data.t_load_ms   = 1e-3 * t_load_us;
    data.t_p_eval_ms = 1e-3 * t_p_eval_us;
    data.t_eval_ms   = 1e-3 * t_eval_us;
    data.n_p_eval    = std::max(1, n_p_eval);
    data.n_eval      = std::max(1, n_eval);
    data.n_reused    = std::max(0, n_reused);

    return data;
}

void llama_context::perf_reset() {
    t_start_us  = ggml_time_us();
    t_eval_us   = n_eval = 0;
    t_p_eval_us = n_p_eval = 0;
    n_reused    = 0;
}

std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data> llama_context::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data> ret;
    for (const auto & [buft, size] : model.memory_breakdown()) {
        ret[buft].model += size;
    }
    if (memory) {
        for (const auto & [buft, size] : memory->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (model.hparams.no_alloc) {
        for (size_t i = 0; i < backends.size(); ++i) {
            ggml_backend_t             backend = backends[i].get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += backend_buf_exp_size[i];
        }
    } else {
        for (const auto & backend_ptr : backends) {
            ggml_backend_t             backend = backend_ptr.get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
    }
    return ret;
}

//
// training
//

// ---- tensor-parallel training: what the optimizer does with each adapter tensor's gradient (ggml_opt_params::grad_sync) ----
enum class tp_param_class { WHOLE, SUM, SLICE };   // whole gradient on every rank / per-rank part to all-reduce / this rank's slice
struct tp_opt_sync {
    tp_graph_state *                              st = nullptr;
    std::map<const ggml_tensor *, tp_param_class> cls;
    int                                           n_sum = 0;
};

static struct ggml_tensor * opt_tp_grad_sync(struct ggml_context * ctx, struct ggml_tensor * param, struct ggml_tensor * grad, bool * sharded, void * ud) {
    tp_opt_sync * s = (tp_opt_sync *) ud;
    auto it = s->cls.find(param);
    GGML_ASSERT(it != s->cls.end() && "tensor-parallel training: a trainable tensor that is not a classified DeepSeek V4 LoRA tensor");
    switch (it->second) {
        case tp_param_class::WHOLE: *sharded = false; return grad;
        case tp_param_class::SLICE: *sharded = true;  return grad;
        case tp_param_class::SUM:   *sharded = false; return tp_grad_sum(ctx, grad, s->st, s->n_sum++ % TP_MAX_LAYERS);
    }
    return grad;
}

// the sum of squares of this rank's slices -> the sum over the ranks (every rank then clips with the same coefficient)
static struct ggml_tensor * opt_tp_norm_sync(struct ggml_context * ctx, struct ggml_tensor * sq_sum, void * ud) {
    tp_opt_sync * s = (tp_opt_sync *) ud;
    return tp_grad_sum(ctx, sq_sum, s->st, TP_MAX_LAYERS - 1);
}

static void llama_set_param(struct ggml_tensor * tensor, llama_opt_param_filter param_filter, void * userdata, bool low_precision = false, bool allow_token_embd = false) {
    if (!tensor || !(tensor->type == GGML_TYPE_F32 || (low_precision && (tensor->type == GGML_TYPE_BF16 || tensor->type == GGML_TYPE_F16)))) {
        return;
    }
    if (!param_filter(tensor, userdata)) {
        return;
    }
    if (strcmp(tensor->name, "token_embd.weight") == 0 && !allow_token_embd) {
        return; // FIXME (every architecture but qwen4exp, whose full-weight run trains the embedding: W13 M3)
    }
    if (strcmp(tensor->name, "rope_freqs.weight") == 0) {
        return; // FIXME
    }
    ggml_set_param(tensor);
}

// Why llama_opt_init cannot train this model / configuration, or "" when it can. deepseek4 has restrictions (its training graph is the plain, stateless,
// LoRA-only graph of src/models/deepseek4.cpp) and granitehybrid is refused (SSM scan has no backward); every other arch is unchanged. The message names the arch and what to change: it is thrown BEFORE any graph is built
// (the alternative is a GGML_ABORT in the backward expansion, or silently training nothing).
//   n_ubatch_train: the micro-batch the training would run (0: not known yet, skip that check); have_lora: an adapter is (or will be) attached
std::string llama_opt_unsupported_reason(const llama_model & model, const llama_adapter_loras * loras, bool have_lora, uint32_t n_ctx_train,
                                              uint32_t n_ubatch_train, uint32_t n_batch_attn) {
    if (!model.littlebit.empty()) {
        // LittleBit ops (GGML_OP_LITTLEBIT_MUL_MAT / GGML_OP_LITTLEBIT_MUL_MAT_ID) are inference-only packed binary factor kernels with no ggml_compute_backward pass.
        return "native ggml training on a LittleBit-quantized GGUF is not supported: GGML_OP_LITTLEBIT_MUL_MAT{_ID} has no backward pass; use llama-lbqat or the PyTorch LittleBit QAT trainer on dense/FP8 weights and repack";
    }
    if (model.arch == LLM_ARCH_GRANITE_HYBRID) {
        // Granite 4 hybrid runs Mamba-2 layers through GGML_OP_SSM_SCAN (no backward in ggml_compute_backward) on a recurrent-state memory object (no stateless training graph):
        // it would abort in the backward expansion. granitemoe (the Granite 3.x MoE, attention + routed experts) is the supported Granite training architecture.
        return "granitehybrid training is not supported: its Mamba-2 layers (GGML_OP_SSM_SCAN) have no backward and no stateless training graph; train a granitemoe (Granite 3.x MoE) or dense granite model instead";
    }
    if (model.arch == LLM_ARCH_GLM_DSA) {
        // GLM-5.3-Flash runs KDA layers through GGML_OP_KDA_STEP (no backward in ggml_compute_backward) and keeps a stateful DSA cache (no stateless training graph).
        return "glm-dsa native training is not supported: its KDA layers (GGML_OP_KDA_STEP) and stateful DSA cache have no backward or stateless training graph; train GLM-5.3 LittleBit QAT with the PyTorch FSDP trainer and repack via scripts/littlebit/glm53_moe.py";
    }
    if (model.arch == LLM_ARCH_QWEN4EXP) {
        // The training graph is the inference graph read through zeroed memory: the GDN state and the PLE history
        // start at zero, K / V reach attention through the SET_ROWS write result, and the QSA selection is a constant.
        if (model.hparams.nextn_only) {
            return "qwen4exp training: a NextN / MTP head GGUF has no trunk to train";
        }
        if (model.tp_state && model.tp_state->active()) {
            return "qwen4exp training under tensor parallelism is not supported (the all-reduces have no backward); train on one process";
        }
        if (n_batch_attn > 0) {
            return "qwen4exp training: batch-parallel attention windows (n_batch_attn) are not supported";
        }
        if (n_ubatch_train != 0 && n_ubatch_train < n_ctx_train) {
            return "qwen4exp training: the micro-batch (ubatch " + std::to_string(n_ubatch_train) + ") must hold the whole training context (" + std::to_string(n_ctx_train) +
                   " tokens): the recurrent state and the n-gram history do not carry a gradient into a second ubatch, so it would train a truncated window silently. Pass --ubatch-size " +
                   std::to_string(n_ctx_train) + " (or a smaller context)";
        }
        return "";
    }
    if (model.arch != LLM_ARCH_DEEPSEEK4) {
        return "";
    }
    if (model.hparams.dsv4_dspark_only) {
        return "deepseek4 training: a stage-only DSpark GGUF has no main layers to train";
    }
    if (model.tp_state && model.tp_state->active()) {
        // Tensor-parallel training is validated on the CPU backend over the loopback rig (tests/test-deepseek4-tp-train.cpp): 2 and 3 ranks, even and uneven shares, the hub
        // all-reduce, F32 wire. Everything outside that is refused with its own message.
        const std::string why = tp_training_refusal(model.tp_state.get());
        if (!why.empty()) {
            return "deepseek4 training: " + why;
        }
        if (model.n_gpu_layers() > 0 && !getenv("LLAMA_TP_TRAIN_GPU")) {
            return "deepseek4 training under tensor parallelism is validated on the CPU backend only (the model has " + std::to_string(model.n_gpu_layers()) +
                   " GPU layers): load it with -ngl 0, or set LLAMA_TP_TRAIN_GPU=1 to run the unvalidated device path";
        }
    }
    if (!have_lora) {
        return "deepseek4 supports LoRA training only (the routed experts are frozen MXFP4 and the F32 trunk is not trained; LoRA on the experts is supported): create or attach a LoRA adapter on "
               "attn_q_a / attn_q_b / attn_kv / attn_o_b / the shared expert / the routed experts / compressor.wkv / compressor.wgate";
    }
    if (loras) {
        for (const auto & l : *loras) {
            for (const auto & ab : l.first->ab_map) {
                if (!llama_dsv4_lora_target_supported(ab.first)) {
                    return "deepseek4 training: the LoRA targets '" + ab.first + "', which the training graph does not run through a LoRA hook (it would train nothing). Supported: "
                           "attn_q_a, attn_q_b, attn_kv, attn_o_b, ffn_{gate,up,down}_shexp, ffn_{gate,up,down}_exps, compressor.wkv, compressor.wgate";
                }
            }
        }
    }
    if (n_batch_attn > 0) {
        return "deepseek4 training: batch-parallel attention windows (n_batch_attn) are not supported";
    }
    if (n_ubatch_train != 0 && n_ubatch_train < n_ctx_train) {
        return "deepseek4 training: the micro-batch (ubatch " + std::to_string(n_ubatch_train) + ") must hold the whole training context (" + std::to_string(n_ctx_train) +
               " tokens): the training graph has no ring state, a second ubatch would not see the first. Pass --ubatch-size " + std::to_string(n_ctx_train) + " (or a smaller context)";
    }
    return "";
}

void llama_context::opt_init(struct llama_model * model, struct llama_opt_params lopt_params) {
    opt_init_common(model, lopt_params, GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
}

void llama_context::opt_init_common(struct llama_model * model, struct llama_opt_params lopt_params,
        enum ggml_opt_loss_type loss_type) {
    GGML_ASSERT(!opt_ctx);
    {
        const uint32_t n_ctx_train = lopt_params.n_ctx_train > 0 ? lopt_params.n_ctx_train : n_ctx();
        const uint32_t n_ubatch_train = std::min(this->n_ubatch(), n_ctx_train);
        const std::string why = llama_opt_unsupported_reason(*model, &loras, !loras.empty(), n_ctx_train, n_ubatch_train, lopt_params.n_batch_attn);
        if (!why.empty()) {
            throw std::runtime_error(why);
        }
    }
    model->hparams.n_ctx_train = lopt_params.n_ctx_train > 0 ? lopt_params.n_ctx_train : n_ctx();

    // Override n_batch for training: use n_ctx_train so the full context is
    // processed in one outer loop iteration (preserving full-length BPTT).
    // n_ubatch stays at its original value — the backward pass for a single
    // micro-batch of n_ubatch tokens fits comfortably in VRAM, and graph
    // caching (opt_graph_cached) eliminates per-micro-batch rebuild overhead.
    // Setting n_ubatch = n_ctx_train causes OOM (e.g. 122 GB for 16K context).
    saved_n_batch  = cparams.n_batch;
    saved_n_ubatch = cparams.n_ubatch;
    cparams.n_batch  = model->hparams.n_ctx_train;

    const uint32_t n_batch     = std::min(this->n_batch(),  model->hparams.n_ctx_train);
    const uint32_t n_ubatch    = std::min(this->n_ubatch(), n_batch);

    LLAMA_LOG_INFO("%s: training batch sizes: n_batch=%u, n_ubatch=%u (was %u/%u)\n",
        __func__, n_batch, n_ubatch, saved_n_batch, saved_n_ubatch);

    if (model->hparams.n_ctx_train % n_batch != 0) {
        throw std::runtime_error(
            "n_ctx_train (" + std::to_string(model->hparams.n_ctx_train) +
            ") must be divisible by n_batch (" + std::to_string(n_batch) +
            "). Adjust --ctx-size or --batch-size so they divide evenly.");
    }
    if (n_batch % n_ubatch != 0) {
        throw std::runtime_error(
            "n_batch (" + std::to_string(n_batch) +
            ") must be divisible by n_ubatch (" + std::to_string(n_ubatch) +
            "). Adjust --batch-size or --ubatch-size so they divide evenly.");
    }

    // Gradient checkpointing: mark layer outputs so backward can recompute intermediates
    cparams.gradient_checkpointing = lopt_params.gradient_checkpointing;
    cparams.training = true;   // graphs are built for backward (deepseek4: the plain stateless graph); cleared by opt_cleanup

    // Route attention's K/V read through the KV-cache WRITE node so gradients can
    // reach the K and V projections. Without this the read is an independent view
    // of the cache buffer and attn_k / attn_v receive exactly zero gradient (see
    // llama_cparams::kv_grad_passthrough). Training only.
    cparams.kv_grad_passthrough = true;

    // Batch-parallel attention for multi-window training
    cparams.n_batch_attn = lopt_params.n_batch_attn;

    // Conditionally disable flash attention for training.
    // FLASH_ATTN_BACK is needed for training backward pass. It's supported on
    // CPU and CUDA/ROCm/MUSA backends. On backends that don't support it
    // (e.g. Vulkan, Metal), disable flash attention and use the standard
    // attention path instead.
    saved_flash_attn = cparams.flash_attn;
    if (cparams.flash_attn && !model->devices.empty()) {
        bool backend_supports_fa_back = true;
        for (auto * dev : model->devices) {
            auto * reg = ggml_backend_dev_backend_reg(dev);
            const char * reg_name = ggml_backend_reg_name(reg);
            // CUDA/ROCm/MUSA backends all support FLASH_ATTN_BACK
            if (strcmp(reg_name, "CUDA") != 0 &&
                strcmp(reg_name, "ROCm") != 0 &&
                strcmp(reg_name, "MUSA") != 0 &&
                strcmp(reg_name, "CPU")  != 0) {
                backend_supports_fa_back = false;
                break;
            }
        }
        if (!backend_supports_fa_back) {
            LLAMA_LOG_INFO("%s: disabling flash attention for training (backward pass not supported on GPU backend)\n", __func__);
            cparams.flash_attn = false;
        } else {
            LLAMA_LOG_INFO("%s: flash attention enabled for training (backward pass available)\n", __func__);
        }
    }

    // Training builds backward + optimizer graphs that are ~3-4x larger than the
    // inference forward graph. The backend scheduler's hash_set was sized for inference
    // and will GGML_ASSERT if the training graph exceeds its capacity.
    // Recreate the scheduler with enough headroom for training-sized graphs.
    //
    // Also recreate gf_res_prev: it was created during reserve() before LoRA was
    // attached, so its max_nodes doesn't account for LoRA's extra graph nodes.
    // graph_max_nodes() now includes LoRA nodes since the adapter is already attached.
    //
    // Use 8x multiplier: forward(1x) + backward(~3x) + optimizer(~1x) + LoRA overhead.
    // Models with MoE or many LoRA pairs can exceed 4x easily.
    const uint32_t n_tokens_train = std::min(cparams.n_ctx, cparams.n_ubatch);
    const size_t inference_max_nodes = this->graph_max_nodes(n_tokens_train);
    const size_t training_max_nodes  = inference_max_nodes * 8;
    LLAMA_LOG_INFO("%s: resizing backend scheduler for training: %zu -> %zu max nodes\n",
        __func__, inference_max_nodes, training_max_nodes);
    sched.reset(ggml_backend_sched_new(
        backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(),
        training_max_nodes, cparams.pipeline_parallel, cparams.op_offload));
    // the training graph is scheduled here, not in the graph-build path that installs cb_eval: install it too (per-node inspection of a training step)
    ggml_backend_sched_set_eval_callback(sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);

    gf_res_prev.reset(new llm_graph_result(training_max_nodes));

    ggml_opt_params opt_params = ggml_opt_default_params(sched.get(), loss_type);
    opt_params.opt_period      = n_batch / n_ubatch;
    opt_params.get_opt_pars    = lopt_params.get_opt_pars;
    opt_params.get_opt_pars_ud = lopt_params.get_opt_pars_ud;
    opt_params.optimizer       = lopt_params.optimizer_type;
    opt_params.max_graph_size  = training_max_nodes;
    opt_params.max_grad_norm   = lopt_params.max_grad_norm;
    opt_params.master_weights  = lopt_params.master_weights;
    opt_params.sr_seed         = lopt_params.sr_seed;
    opt_params.q8_block        = lopt_params.q8_block;
    opt_params.round_nearest   = lopt_params.round_nearest;
    opt_params.resqadam_rank   = lopt_params.resqadam_rank;
    opt_params.cautious        = lopt_params.cautious;

    // Tensor-parallel DeepSeek V4: the adapters are trained on every rank in lockstep. A replicated tensor whose gradient flows through replicated activations has the whole
    // gradient on every rank; a replicated tensor consumed INSIDE a sharded region (A of a column-parallel target, B of a row-parallel one) holds a per-rank part that is
    // all-reduced; a sliced tensor keeps its slice (and counts once per rank in the global norm). See "training" in llama-tp-ops.h.
    if (model->arch == LLM_ARCH_DEEPSEEK4 && model->tp_state && model->tp_state->active()) {
        auto sync = std::make_shared<tp_opt_sync>();
        sync->st = model->tp_state.get();
        for (const auto & lora_pair : loras) {
            for (auto & ab : lora_pair.first->ab_map) {
                const auto kind = llama_dsv4_lora_tp_kind_of(ab.first);
                sync->cls[ab.second.a] = kind == LLAMA_DSV4_LORA_TP_ROW ? tp_param_class::SLICE : kind == LLAMA_DSV4_LORA_TP_COL ? tp_param_class::SUM : tp_param_class::WHOLE;
                sync->cls[ab.second.b] = kind == LLAMA_DSV4_LORA_TP_COL ? tp_param_class::SLICE : kind == LLAMA_DSV4_LORA_TP_ROW ? tp_param_class::SUM : tp_param_class::WHOLE;
            }
        }
        opt_tp_sync            = sync;
        opt_params.grad_sync   = opt_tp_grad_sync;
        opt_params.norm_sync   = opt_tp_norm_sync;
        opt_params.sync_ud     = sync.get();
    }

    // Chunked cross-entropy now has CUDA forward+backward kernels.
    // No need to force non-chunked mode.

    opt_ctx = ggml_opt_init(opt_params);

    llama_opt_param_filter param_filter = lopt_params.param_filter;
    void * param_filter_ud              = lopt_params.param_filter_ud;

    // deepseek4 trains the LoRA adapter only (llama_opt_unsupported_reason): its F32 trunk tensors (router, norms, hyper-connection mixes, head) are never params
    if (model->arch != LLM_ARCH_DEEPSEEK4) {
      //llama_set_param(model->tok_embd,        param_filter, param_filter_ud); // FIXME
        // qwen4exp (W13 M3): the token embedding trains with the rest of the trunk (a full-weight run). Its gradient is a dense [n_embd, n_vocab] F32 get_rows gradient; a tied head (the same tensor
        // as `output`) is registered once. The PLE n-gram table is never a parameter (frozen, file-mapped under EP).
        if (model->arch == LLM_ARCH_QWEN4EXP && model->tok_embd != model->output) {
            llama_set_param(model->tok_embd, param_filter, param_filter_ud, lopt_params.train_low_precision, /*allow_token_embd=*/true);
        }
        llama_set_param(model->type_embd,       param_filter, param_filter_ud, lopt_params.train_low_precision);
        llama_set_param(model->pos_embd,        param_filter, param_filter_ud, lopt_params.train_low_precision);
        llama_set_param(model->tok_norm,        param_filter, param_filter_ud, lopt_params.train_low_precision);
        llama_set_param(model->tok_norm_b,      param_filter, param_filter_ud, lopt_params.train_low_precision);
        llama_set_param(model->output_norm,     param_filter, param_filter_ud, lopt_params.train_low_precision);
        llama_set_param(model->output_norm_b,   param_filter, param_filter_ud, lopt_params.train_low_precision);
        llama_set_param(model->output,          param_filter, param_filter_ud, lopt_params.train_low_precision);
        llama_set_param(model->output_b,        param_filter, param_filter_ud, lopt_params.train_low_precision);
        llama_set_param(model->output_norm_enc, param_filter, param_filter_ud, lopt_params.train_low_precision);
        llama_set_param(model->cls,             param_filter, param_filter_ud, lopt_params.train_low_precision);
        llama_set_param(model->cls_b,           param_filter, param_filter_ud, lopt_params.train_low_precision);
        llama_set_param(model->cls_out,         param_filter, param_filter_ud, lopt_params.train_low_precision);
        llama_set_param(model->cls_out_b,       param_filter, param_filter_ud, lopt_params.train_low_precision);
        // qwen4exp's final hyper-connection mixer (output_hc_*): a trunk tensor like the per-layer mixes, null for every other architecture. It was never registered, so a full-weight run
        // left it frozen with a zero gradient (found by the HF float64 comparison of W13 M1, test trunk_params)
        llama_set_param(model->q4x_hc_head_norm, param_filter, param_filter_ud, lopt_params.train_low_precision);
        llama_set_param(model->q4x_hc_head_down, param_filter, param_filter_ud, lopt_params.train_low_precision);
        llama_set_param(model->q4x_hc_head_up,   param_filter, param_filter_ud, lopt_params.train_low_precision);

        for (struct llama_layer & layer : model->layers) {
            for (size_t i = 0; i < sizeof(layer)/sizeof(struct ggml_tensor *); ++i) {
                llama_set_param(reinterpret_cast<struct ggml_tensor **>(&layer)[i], param_filter, param_filter_ud, lopt_params.train_low_precision);
            }
        }
    }

    // Also mark LoRA adapter tensors as trainable params.
    // LoRA A/B tensors are F32 and separate from base model weights.
    // When LoRA is attached, the graph includes B@(A@x) as separate nodes —
    // marking them as PARAM lets the backward pass compute their gradients.
    for (const auto & lora_pair : loras) {
        llama_adapter_lora * adapter = lora_pair.first;
        int n_lora_params = 0;
        for (auto & ab : adapter->ab_map) {
            const bool lp = lopt_params.train_low_precision;
            const auto trainable = [lp](const ggml_tensor * t) { return t->type == GGML_TYPE_F32 || (lp && (t->type == GGML_TYPE_BF16 || t->type == GGML_TYPE_F16)); };   // a BF16 / F16 adapter trains through the same optimizer step
            if (ab.second.a && trainable(ab.second.a)) {
                ggml_set_param(ab.second.a);
                n_lora_params++;
            }
            if (ab.second.b && trainable(ab.second.b)) {
                ggml_set_param(ab.second.b);
                n_lora_params++;
            }
        }
        if (n_lora_params > 0) {
            LLAMA_LOG_INFO("%s: marked %d LoRA tensors as trainable params\n", __func__, n_lora_params);
        }
    }
}

void llama_context::opt_cleanup() {
    if (opt_ctx) {
        ggml_opt_free(opt_ctx);
        opt_ctx = nullptr;
    }

    // Free cached graph context from training
    if (opt_cached_ctx) {
        ggml_free(opt_cached_ctx);
        opt_cached_ctx = nullptr;
    }
    opt_graph_cached = false;

    // Reset embedding fine-tuning state (tensors lived in opt_cached_ctx)
    opt_embd_mode    = false;
    opt_embd_normed  = nullptr;
    opt_embd_inputs_ = {};

    // Training-only: attention reads K/V as a view of the cache WRITE so
    // gradients reach the K/V projections, and the KV index tensors are I32.
    // Both must be off again for inference in this same context, or a
    // train-then-serve process would keep building training-shaped graphs.
    cparams.kv_grad_passthrough = false;

    // Restore flash attention setting that was disabled for training.
    if (saved_flash_attn && !cparams.flash_attn) {
        LLAMA_LOG_INFO("%s: restoring flash attention for inference\n", __func__);
        cparams.flash_attn = saved_flash_attn;
    }

    // Restore batch sizes that were overridden for training.
    if (saved_n_ubatch > 0) {
        cparams.n_ubatch = saved_n_ubatch;
        cparams.n_batch  = saved_n_batch;
        saved_n_ubatch = 0;
        saved_n_batch  = 0;
    }

    // Reset batch-parallel attention (training only)
    cparams.n_batch_attn = 0;
    cparams.training = false;

    // Restore the backend scheduler to inference-sized capacity.
    // opt_init enlarged it for training; inference doesn't need the extra headroom.
    const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);
    const size_t inference_max_nodes = this->graph_max_nodes(n_tokens);
    LLAMA_LOG_INFO("%s: restoring backend scheduler for inference: %zu max nodes\n",
        __func__, inference_max_nodes);
    sched.reset(ggml_backend_sched_new(
        backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(),
        inference_max_nodes, cparams.pipeline_parallel, cparams.op_offload));

    // Mark that the scheduler needs to be re-reserved for inference graphs
    sched_need_reserve = true;
    sched_reserve();
}

void llama_context::opt_epoch_iter(
        ggml_opt_dataset_t               dataset,
        ggml_opt_result_t                result,
        const std::vector<llama_token> & tokens,
        const std::vector<llama_token> & labels_sparse,
        llama_batch                    & batch,
        ggml_opt_epoch_callback          callback,
        bool                             train,
        int64_t                          idata_in_loop,
        int64_t                          ndata_in_loop,
        int64_t                          t_loop_start,
        const std::vector<int32_t>     * packed_seq_ids,
        const std::vector<int32_t>     * packed_positions) {
    GGML_ASSERT(opt_ctx);

    // Pin n_kv to the full cache size for the duration of this opt_epoch_iter.
    // gb_opt is built once on the first ubatch and reused for the rest of the
    // period; without pinning, the cached K/V views and KQ-mask shapes are
    // frozen at ubatch-0's n_kv, but the actual cache extent grows by n_ubatch
    // per step.  Mismatched shapes cause SWA queries far enough into a later
    // ubatch to see all-(-inf) mask rows → softmax(0/0) = NaN at FLASH_ATTN.
    // Empty cells beyond used_max_p1 keep getting -inf via cells.is_empty(j)
    // in set_input_kq_mask_impl, so attention math stays correct.
    //
    // Inference graphs do NOT share a KV cache across multiple ubatch shapes,
    // so this pin is gated to opt_epoch_iter only.
    struct kv_pin_guard {
        llama_kv_cache      * base = nullptr;
        llama_kv_cache_iswa * iswa = nullptr;
        ~kv_pin_guard() {
            if (iswa) iswa->set_pin_n_kv(false);
            if (base) base->set_pin_n_kv(false);
        }
    };
    kv_pin_guard kv_pin;
    if (auto * iswa = dynamic_cast<llama_kv_cache_iswa*>(memory.get())) {
        iswa->set_pin_n_kv(true);
        kv_pin.iswa = iswa;
    } else if (auto * base = dynamic_cast<llama_kv_cache*>(memory.get())) {
        base->set_pin_n_kv(true);
        kv_pin.base = base;
    }

    const uint32_t n_ctx    = llama_model_n_ctx_train(&model);
    const uint32_t n_batch  = std::min(this->n_batch(),  n_ctx);
    const uint32_t n_ubatch = std::min(this->n_ubatch(), n_batch);

    memory->clear(true);

    for (uint32_t pos_ctx = 0; pos_ctx < n_ctx; pos_ctx += n_batch) {
        batch.n_tokens = n_batch;
        for (uint32_t pos_batch = 0; pos_batch < n_batch; ++pos_batch) {
            const uint32_t ipos = pos_ctx + pos_batch;
            batch.token   [pos_batch]    = tokens[ipos];
            batch.n_seq_id[pos_batch]    = 1;
            batch.logits  [pos_batch]    = true;

            if (packed_seq_ids && packed_positions) {
                batch.pos   [pos_batch]    = (*packed_positions)[ipos];
                batch.seq_id[pos_batch][0] = (*packed_seq_ids)[ipos];
            } else {
                batch.pos   [pos_batch]    = ipos;
                batch.seq_id[pos_batch][0] = 0;
            }
        }

        // Debug: dump first packed sample's composition
        static bool pack_debug_dumped = false;
        if (!pack_debug_dumped && packed_seq_ids && packed_positions) {
            pack_debug_dumped = true;
            // Count sequences and valid labels in this bin
            std::map<int32_t, int> seq_counts;
            int n_valid_labels = 0;
            int n_ignored_labels = 0;
            for (uint32_t i = 0; i < n_batch && i < n_ctx; ++i) {
                seq_counts[(*packed_seq_ids)[pos_ctx + i]]++;
                if (labels_sparse[pos_ctx + i] >= 0) n_valid_labels++;
                else n_ignored_labels++;
            }
            LLAMA_LOG_INFO("%s: PACK DEBUG first sample: %u tokens, %zu unique seq_ids, %d valid labels, %d ignored labels\n",
                __func__, n_batch, seq_counts.size(), n_valid_labels, n_ignored_labels);
            for (const auto & [sid, cnt] : seq_counts) {
                // Find position range for this seq_id
                int32_t min_pos = INT32_MAX, max_pos = INT32_MIN;
                for (uint32_t i = 0; i < n_batch && i < n_ctx; ++i) {
                    if ((*packed_seq_ids)[pos_ctx + i] == sid) {
                        int32_t p = (*packed_positions)[pos_ctx + i];
                        min_pos = std::min(min_pos, p);
                        max_pos = std::max(max_pos, p);
                    }
                }
                LLAMA_LOG_INFO("%s:   seq_id=%d: %d tokens, positions [%d..%d]\n",
                    __func__, sid, cnt, min_pos, max_pos);
            }
            // Dump first 20 tokens
            LLAMA_LOG_INFO("%s:   first 20 tokens: ", __func__);
            std::string tok_str;
            for (uint32_t i = 0; i < 20 && i < n_batch; ++i) {
                tok_str += std::to_string(tokens[pos_ctx + i]) + "(s" +
                    std::to_string((*packed_seq_ids)[pos_ctx + i]) + "p" +
                    std::to_string((*packed_positions)[pos_ctx + i]) + "l" +
                    std::to_string(labels_sparse[pos_ctx + i]) + ") ";
            }
            LLAMA_LOG_INFO("%s\n", tok_str.c_str());
        }

        // For packed training data (multiple sequences per bin), allow any seq_id < LLAMA_MAX_SEQ.
        // Without this, the batch allocator rejects seq_ids >= n_seq_max (which defaults to n_parallel,
        // often 1 in server mode), causing all packed bins with >1 sequence to silently fail.
        const uint32_t batch_n_seq = (packed_seq_ids != nullptr) ? LLAMA_MAX_SEQ
                                   : (cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max);
        if (!balloc->init(batch, model.vocab, nullptr, model.hparams.n_embd_inp(), batch_n_seq, true)) {
            LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
            return;
        }

        const uint32_t n_tokens_all = balloc->get_n_tokens();

        n_queued_tokens += n_tokens_all;

        embd_seq.clear();

        uint32_t n_outputs_all = n_tokens_all;

        auto mctx = memory->init_batch(*balloc, n_ubatch, true);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: could not initialize batch\n", __func__);
            break;
        }

        // reserve output buffer
        if (output_reserve(n_outputs_all) < n_outputs_all) {
            LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
            break;
        }

        uint32_t pos_batch = 0;
        do {
            const auto & ubatch = mctx->get_ubatch();

            n_outputs = ubatch.n_tokens;

            if (!mctx->apply()) {
                LLAMA_LOG_ERROR("%s: failed to update the memory context\n", __func__);
                break;
            }

            auto * res = gf_res_prev.get();

            // Graph caching: when the graph has been cached from a previous chunk,
            // skip the expensive forward graph build + backward graph construction.
            // The cached graph has identical topology (same n_ubatch, same KV state
            // since memory->clear(true) resets before each chunk). We just set new
            // input data on the cached tensors and recompute.
            if (!opt_graph_cached) {
                // FIRST TIME: build forward + backward graphs, cache for reuse
                const auto gparams = graph_params(res, ubatch, mctx.get(), LLM_GRAPH_TYPE_DEFAULT);

                res->reset();

                auto * gf = model.build_graph(gparams);

                struct ggml_context * ctx_compute_opt;
                {
                    const int n_nodes = ggml_graph_n_nodes(gf);
                    // backward expansion adds ~2-3x nodes; gradient checkpointing adds ~1x more
                    // for recomputed forward tensors, so use 4x when checkpointing is enabled.
                    // Extra headroom (5x) for fused ops like MUL_MAT_LORA whose backward
                    // creates more intermediate tensors than the decomposed equivalent.
                    const int bw_mult = cparams.gradient_checkpointing ? 4 : 3;
                    const size_t size_bw = n_nodes > 0 ? (size_t)n_nodes * bw_mult : (size_t)ggml_graph_size(gf) * bw_mult;
                    // ggml_opt_build makes the backward graph (and its optimizer copy) max(3 * forward nodes, the forward graph's CAPACITY) nodes wide
                    // (capacity = training_max_nodes): a graph with few nodes in a big capacity needs the capacity-sized graph objects, not nodes * 3
                    const size_t size_gb   = std::max(size_bw, (size_t) ggml_graph_size(gf));
                    const size_t size_meta = 5*size_bw*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(size_gb, /*grads = */ true);
                    struct ggml_init_params params = {
                        /*.mem_size   =*/ size_meta,
                        /*.mem_buffer =*/ nullptr,
                        /*.no_alloc   =*/ true,
                    };
                    ctx_compute_opt = ggml_init(params);
                }
                ggml_opt_prepare_alloc(opt_ctx, ctx_compute_opt, gf, res->get_inp_tokens(), res->get_logits());

                // Enable graph reuse BEFORE the first alloc so that ggml_opt_alloc
                // selects gb_opt (the superset graph) on the very first call. This
                // avoids a gb_grad→gb_opt reallocation on the second ubatch.
                ggml_opt_set_reuse_graphs(opt_ctx, true);
                ggml_opt_alloc(opt_ctx, train);

                if (ggml_opt_alloc_failed(opt_ctx)) {
                    ggml_free(ctx_compute_opt);
                    throw std::runtime_error(
                        "Training graph allocation failed (GPU out of memory). "
                        "The backward pass requires more VRAM than is available. "
                        "Try reducing context_length (e.g. 512 or 256).");
                }

                // Fill BF16 shadow tensors with dequanted weight data.
                // The backward expansion creates BF16 leaf tensors (named "bf16_shadow")
                // for frozen quantized weights. Fill them once via backend tensor copy.
                {
                    auto * graph = ggml_opt_allocated_graph(opt_ctx);
                    if (graph) {
                        const int n_nodes = ggml_graph_n_nodes(graph);
                        for (int i = 0; i < n_nodes; i++) {
                            auto * node = ggml_graph_node(graph, i);
                            if (!node || node->type != GGML_TYPE_BF16) continue;
                            if (strncmp(node->name, "bf16_shadow", 11) != 0) continue;

                            // Find the matching quantized weight in the MUL_MAT nodes
                            for (int j = 0; j < n_nodes; j++) {
                                auto * mm = ggml_graph_node(graph, j);
                                if (!mm || mm->op != GGML_OP_MUL_MAT) continue;
                                if (!mm->src[0] || mm->src[0]->type == GGML_TYPE_BF16) continue;
                                if (!ggml_are_same_shape(mm->src[0], node)) continue;

                                // Dequant weight → BF16 shadow (one-time copy)
                                ggml_backend_tensor_copy(mm->src[0], node);
                                break;
                            }
                        }
                    }
                }

                // Cache the graph: keep ctx_compute_opt alive.
                // reuse_graphs was already enabled above before the first alloc.
                opt_cached_ctx   = ctx_compute_opt;
                opt_graph_cached = true;

                {
                    const int n_splits = ggml_backend_sched_get_n_splits(sched.get());
                    struct ggml_cgraph * train_graph = ggml_opt_allocated_graph(opt_ctx);
                    const int n_total = train_graph ? ggml_graph_n_nodes(train_graph) : 0;
                    LLAMA_LOG_INFO("%s: built and cached training graph (%d forward nodes, %d total nodes, %d graph splits)\n",
                        __func__, ggml_graph_n_nodes(gf), n_total, n_splits);

                    // VRAM overflow check: verify compute buffer fits in physical GPU memory.
                    // CUDA VMM can overcommit virtual address space (cudaMalloc succeeds),
                    // but kernel execution hits illegal memory access when physical RAM is exhausted.
                    for (size_t bi = 0; bi < backend_ptrs.size(); ++bi) {
                        ggml_backend_t be = backend_ptrs[bi];
                        if (be == backend_cpu) continue;
                        const size_t compute_buf_size = ggml_backend_sched_get_buffer_size(sched.get(), be);
                        ggml_backend_dev_t dev = ggml_backend_get_device(be);
                        // ACCEL backends may use host memory and report no device
                        // capacity. This check is only valid for GPU-local VRAM.
                        if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) continue;
                        size_t free_mem = 0, total_mem = 0;
                        ggml_backend_dev_memory(dev, &free_mem, &total_mem);
                        if (total_mem == 0) continue; // capacity is unknown
                        const float compute_gib = (float)compute_buf_size / (1024.0f * 1024.0f * 1024.0f);
                        const float total_gib   = (float)total_mem / (1024.0f * 1024.0f * 1024.0f);
                        LLAMA_LOG_INFO("%s: training compute buffer: %.1f GiB on %s (total: %.1f GiB)\n",
                            __func__, compute_gib, ggml_backend_name(be), total_gib);
                        // If compute buffer exceeds total GPU memory, the allocation
                        // used virtual memory overcommit and will crash at runtime.
                        if (compute_buf_size > total_mem) {
                            ggml_free(ctx_compute_opt);
                            opt_cached_ctx   = nullptr;
                            opt_graph_cached = false;
                            char msg[512];
                            snprintf(msg, sizeof(msg),
                                "Training compute buffer (%.1f GiB) exceeds total GPU memory (%.1f GiB) on %s. "
                                "Try reducing context_length, using gradient_checkpointing, or a smaller model.",
                                compute_gib, total_gib, ggml_backend_name(be));
                            throw std::runtime_error(msg);
                        }
                    }

                    // Always log per-backend node distribution and CPU ops for training diagnostics
                    if (train_graph) {
                        std::map<std::string, int> backend_node_counts;
                        std::map<std::string, size_t> backend_compute_bytes;
                        std::map<std::string, int> cpu_ops;
                        int n_cpu = 0;
                        for (int i = 0; i < n_total; i++) {
                            struct ggml_tensor * node = ggml_graph_node(train_graph, i);
                            if (node->op == GGML_OP_NONE) continue;
                            ggml_backend_t be = ggml_backend_sched_get_tensor_backend(sched.get(), node);
                            const char * be_name = be ? ggml_backend_name(be) : "NULL";
                            backend_node_counts[be_name]++;
                            backend_compute_bytes[be_name] += ggml_nbytes(node);

                            if (be == backend_cpu) {
                                n_cpu++;
                                std::string key = std::string(ggml_op_name(node->op));
                                if (node->op == GGML_OP_CPY) {
                                    key += " (" + std::string(ggml_type_name(node->src[0]->type))
                                        + " -> " + std::string(ggml_type_name(node->type)) + ")";
                                }
                                if (node->src[0]) {
                                    key += " [" + std::string(ggml_type_name(node->src[0]->type));
                                    if (node->src[1]) {
                                        key += "," + std::string(ggml_type_name(node->src[1]->type));
                                    }
                                    key += "] ne=(" + std::to_string(node->ne[0]);
                                    for (int d = 1; d < GGML_MAX_DIMS && node->ne[d] > 1; d++) {
                                        key += "," + std::to_string(node->ne[d]);
                                    }
                                    key += ")";
                                }
                                cpu_ops[key]++;
                            }
                        }
                        for (const auto & [be_name, count] : backend_node_counts) {
                            LLAMA_LOG_INFO("%s:   %s: %d nodes, %.1f MiB compute\n",
                                __func__, be_name.c_str(), count, (float)backend_compute_bytes[be_name] / (1024.0f * 1024.0f));
                        }
                        if (n_cpu > 0) {
                            LLAMA_LOG_WARN("%s: %d/%d graph nodes on CPU:\n", __func__, n_cpu, n_total);
                            for (const auto & [op, count] : cpu_ops) {
                                LLAMA_LOG_WARN("%s:   CPU: %s x%d\n", __func__, op.c_str(), count);
                            }
                        }
                    }
                }
            } else {
                // CACHED: reuse backward/optimizer graphs from previous chunk.
                // ggml_opt_alloc hits the fast path (allocated_graph == graph)
                // since reuse_graphs prevents pointer nulling after eval.

                // Update graph input objects with fresh mctx pointer.
                // The cached graph's input objects (e.g. llm_graph_input_attn_kv) hold raw
                // mctx pointers from the previous iteration. Since mctx is a unique_ptr that
                // gets destroyed when opt_epoch_iter returns, these pointers become dangling.
                //
                // CRITICAL: Do NOT use res->can_reuse(gparams) here. With packed training,
                // different bins have different n_seqs_unq values (each bin packs a different
                // number of sequences). This causes allow_reuse() to fail, making can_reuse()
                // return early WITHOUT iterating through input objects — so mctx is never
                // updated. Then set_inputs() dereferences the dangling mctx → SIGSEGV.
                //
                // Instead, iterate inputs directly to ensure mctx is always updated.
                const auto gparams = graph_params(res, ubatch, mctx.get(), LLM_GRAPH_TYPE_DEFAULT);
                for (auto & input : res->inputs) {
                    input->can_reuse(gparams);
                }

                // CRITICAL: Always use the OPT (backward+optimizer) graph when cached.
                // Passing train=false switches to the forward-only graph (gf), which triggers
                // ggml_backend_sched_reset() + ggml_backend_sched_alloc_graph() — a full buffer
                // reallocation. Since gf and gb_opt share tensor objects (via ggml_graph_cpy),
                // this reallocation corrupts data pointers, causing SET_ROWS index tensors to
                // contain garbage (0x7FFFFFFF7FFFFFFF) and crash with illegal memory access.
                // The eval ubatches (train == false) run the same OPT graph, so the backward and
                // optimizer nodes DO execute on them; they are neutralised below by
                // ggml_opt_set_forward_only around ggml_opt_eval (identity optimizer step, no
                // iteration / period advance, zero loss-gradient seed so nothing accumulates).
                // (This comment used to claim the gradients of eval data are zero: they are not,
                // and every eval ubatch stepped the weights at the full learning rate.)
                ggml_opt_alloc(opt_ctx, true);
            }

            // Training step profiling (gated behind env var LLAMA_DEBUG_TRAINING)
            static const bool debug_training = (getenv("LLAMA_DEBUG_TRAINING") != nullptr);
            int64_t t_prof_start = 0, t_prof_inputs = 0, t_prof_labels = 0, t_prof_eval = 0;
            if (debug_training) { t_prof_start = ggml_time_us(); }

            res->set_inputs(&ubatch);
            if (debug_training) { t_prof_inputs = ggml_time_us(); }

            {
                struct ggml_tensor * labels = ggml_opt_labels(opt_ctx);
                const bool sparse_labels = (labels->type == GGML_TYPE_I32);

                if (sparse_labels) {
                    // Chunked cross-entropy: sparse int32 labels [seq_len]
                    GGML_ASSERT(labels->ne[0] == n_ubatch);
                    // Fill with -1 (ignore) first, then overwrite valid positions
                    std::vector<int32_t> label_buf(n_ubatch, -1);
                    for (uint32_t pos_ubatch = 0; pos_ubatch < n_ubatch; ++pos_ubatch) {
                        const uint32_t ilabel = pos_ctx + pos_batch + pos_ubatch;
                        const llama_token label = labels_sparse[ilabel];
                        if (label >= 0) {
                            label_buf[pos_ubatch] = (int32_t)label;
                        }
                    }
                    ggml_backend_tensor_set(labels, label_buf.data(), 0, n_ubatch * sizeof(int32_t));
                } else {
                    // Standard cross-entropy: one-hot float labels [vocab_size, seq_len]
                    GGML_ASSERT(labels->ne[1] == n_ubatch);
                    ggml_set_zero(labels);
                    const float onef = 1.0f;
                    for (uint32_t pos_ubatch = 0; pos_ubatch < n_ubatch; ++pos_ubatch) {
                        const uint32_t ilabel = pos_ctx + pos_batch + pos_ubatch;
                        const llama_token label = labels_sparse[ilabel];

                        // Skip padding/ignored positions (packed sequences) — label row stays all-zeros
                        if (label < 0) {
                            continue;
                        }

                        GGML_ASSERT(label < labels->ne[0]);
                        ggml_backend_tensor_set(labels, &onef, (pos_ubatch*labels->ne[0] + label)*sizeof(float), sizeof(float));
                    }
                }
            }
            if (debug_training) { t_prof_labels = ggml_time_us(); }

            // eval (train == false): a pure loss measurement, see the CACHED comment above. The first ubatch of a context goes through the same path
            // (ggml_opt_set_reuse_graphs selects the OPT graph even for ggml_opt_alloc(false)).
            struct forward_only_guard {
                ggml_opt_context_t c; bool on;
                forward_only_guard(ggml_opt_context_t ctx, bool enable) : c(ctx), on(enable) { if (on) ggml_opt_set_forward_only(c, true); }
                ~forward_only_guard() { if (on) ggml_opt_set_forward_only(c, false); }
            };
            {
                forward_only_guard fo(opt_ctx, !train);
                ggml_opt_eval(opt_ctx, result);
            }
            if (ggml_opt_last_compute_status(opt_ctx) != GGML_STATUS_SUCCESS) {
                LLAMA_LOG_ERROR("%s: optimizer compute failed (%d)\n", __func__,
                        (int) ggml_opt_last_compute_status(opt_ctx));
                return;
            }

            if (debug_training) {
                t_prof_eval = ggml_time_us();
                static int64_t step_count = 0;
                step_count++;
                // Print every 4 steps (one per optimizer step)
                if (step_count % 4 == 0) {
                    const double ms_inputs = (t_prof_inputs - t_prof_start) / 1000.0;
                    const double ms_labels = (t_prof_labels - t_prof_inputs) / 1000.0;
                    const double ms_eval   = (t_prof_eval - t_prof_labels) / 1000.0;
                    const double ms_total  = (t_prof_eval - t_prof_start) / 1000.0;
                    LLAMA_LOG_INFO("%s: step %lld profile: inputs=%.1fms labels=%.1fms eval=%.1fms total=%.1fms\n",
                        __func__, (long long)step_count, ms_inputs, ms_labels, ms_eval, ms_total);
                }
            }
            if (callback) {
                callback(train, opt_ctx, dataset, result, idata_in_loop + (pos_ctx + pos_batch)/n_ubatch + 1, ndata_in_loop, t_loop_start);
            }

            pos_batch += ubatch.n_tokens;
        } while (mctx->next());
    }
}

void llama_context::opt_embd_init(struct llama_model * model, struct llama_opt_params lopt_params,
        struct llama_opt_embd_params embd_params) {
    GGML_ASSERT(embd_params.temperature > 0.0f);
    GGML_ASSERT(embd_params.n_seq_max_bin > 0);
    GGML_ASSERT(embd_params.n_q_max > 0);
    GGML_ASSERT(embd_params.n_c_max > 0);

    // Packed triplet bins put many sequences in one stream; without a unified
    // KV buffer the attention mask gets ne[3] = n_seqs_unq while Q stays at
    // ne[3] = 1, which trips the flash-attention shape check (the LM training
    // path sets kv_unified = true for the same reason, see server-training).
    if (!cparams.kv_unified) {
        throw std::runtime_error(
            "embedding training requires kv_unified = true in the context params "
            "(packed bins carry multiple sequences per stream)");
    }

    // Same optimizer setup as LM training, but the loss is the InfoNCE scalar
    // appended to the forward graph, passed to ggml_opt as `outputs` with SUM.
    opt_init_common(model, lopt_params, GGML_OPT_LOSS_TYPE_SUM);

    // The InfoNCE pooling indices (pool_idx) are flat token indices into the
    // whole bin, and t_embd only covers one ubatch — so the entire bin must be
    // processed as a single ubatch.
    const uint32_t n_ctx_train = model->hparams.n_ctx_train;
    const uint32_t n_batch     = std::min(this->n_batch(),  n_ctx_train);
    const uint32_t n_ubatch    = std::min(this->n_ubatch(), n_batch);
    if (n_batch != n_ctx_train || n_ubatch != n_ctx_train) {
        throw std::runtime_error(
            "embedding training requires the full bin in one ubatch: "
            "n_ubatch (" + std::to_string(n_ubatch) + ") and n_batch (" + std::to_string(n_batch) +
            ") must equal the training bin size (" + std::to_string(n_ctx_train) + ")");
    }

    opt_embd_params_ = embd_params;
    opt_embd_mode    = true;
}

bool llama_context::opt_embd_step(const struct llama_opt_embd_bin * bin, bool train, float * out_loss_sum) {
    GGML_ASSERT(opt_ctx);
    GGML_ASSERT(opt_embd_mode);
    GGML_ASSERT(bin != nullptr);

    const auto & ep = opt_embd_params_;

    // Pin n_kv to the full cache size (see opt_epoch_iter for rationale): the
    // cached training graph's K/V views and KQ-mask shapes must stay stable
    // across bins that reuse it.
    struct kv_pin_guard {
        llama_kv_cache      * base = nullptr;
        llama_kv_cache_iswa * iswa = nullptr;
        ~kv_pin_guard() {
            if (iswa) iswa->set_pin_n_kv(false);
            if (base) base->set_pin_n_kv(false);
        }
    };
    kv_pin_guard kv_pin;
    if (auto * iswa = dynamic_cast<llama_kv_cache_iswa*>(memory.get())) {
        iswa->set_pin_n_kv(true);
        kv_pin.iswa = iswa;
    } else if (auto * base = dynamic_cast<llama_kv_cache*>(memory.get())) {
        base->set_pin_n_kv(true);
        kv_pin.base = base;
    }

    const uint32_t n_ctx    = llama_model_n_ctx_train(&model);
    const uint32_t n_batch  = std::min(this->n_batch(),  n_ctx);
    const uint32_t n_ubatch = std::min(this->n_ubatch(), n_batch);
    GGML_ASSERT(n_batch == n_ctx && n_ubatch == n_ctx); // enforced by opt_embd_init

    memory->clear(true);

    struct llama_batch batch = llama_batch_init(n_batch, 0, 1);
    struct batch_guard {
        llama_batch & b;
        ~batch_guard() { llama_batch_free(b); }
    } batch_free{batch};

    batch.n_tokens = n_batch;
    for (uint32_t i = 0; i < n_batch; ++i) {
        batch.token   [i]    = bin->tokens[i];
        batch.pos     [i]    = bin->positions[i];
        batch.n_seq_id[i]    = 1;
        batch.seq_id  [i][0] = bin->seq_ids[i];
        batch.logits  [i]    = true;
    }

    // Packed bins carry many sequences — allow any seq_id < LLAMA_MAX_SEQ
    // (see the packing n_seq_max fix in opt_epoch_iter).
    if (!balloc->init(batch, model.vocab, nullptr, model.hparams.n_embd_inp(), LLAMA_MAX_SEQ, true)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return false;
    }

    const uint32_t n_tokens_all = balloc->get_n_tokens();
    n_queued_tokens += n_tokens_all;
    embd_seq.clear();

    auto mctx = memory->init_batch(*balloc, n_ubatch, true);
    if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: could not initialize batch\n", __func__);
        return false;
    }

    if (output_reserve(n_tokens_all) < n_tokens_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_tokens_all);
        return false;
    }

    const auto & ubatch = mctx->get_ubatch();

    n_outputs = ubatch.n_tokens;

    if (!mctx->apply()) {
        LLAMA_LOG_ERROR("%s: failed to update the memory context\n", __func__);
        return false;
    }

    // Single-ubatch invariant: pool_idx indexes t_embd rows across the whole bin.
    GGML_ASSERT(ubatch.n_tokens == n_tokens_all);

    auto * res = gf_res_prev.get();

    if (!opt_graph_cached) {
        // FIRST TIME: build forward graph + InfoNCE loss subgraph + backward/optimizer, cache for reuse
        const auto gparams = graph_params(res, ubatch, mctx.get(), LLM_GRAPH_TYPE_DEFAULT);

        res->reset();

        // TODO(perf): embeddings-only gparams to skip the lm_head projection —
        // logits are computed but unused by the InfoNCE loss.
        auto * gf = model.build_graph(gparams);

        ggml_tensor * t_embd = res->get_embd();
        if (t_embd == nullptr) {
            LLAMA_LOG_ERROR("%s: model graph did not produce t_embd (result_norm)\n", __func__);
            return false;
        }

        struct ggml_context * ctx_compute_opt;
        {
            const int n_nodes = ggml_graph_n_nodes(gf);
            const int bw_mult = cparams.gradient_checkpointing ? 4 : 3;
            const size_t size_bw = n_nodes > 0 ? (size_t)n_nodes * bw_mult : (size_t)ggml_graph_size(gf) * bw_mult;
            const size_t size_meta = 5*size_bw*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(size_bw, /*grads = */ true);
            struct ggml_init_params params = {
                /*.mem_size   =*/ size_meta,
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ctx_compute_opt = ggml_init(params);
        }

        // The loss subgraph requires a 2D [n_embd, n_tokens] matrix (get_rows
        // backward only supports 2D). Collapse trailing singleton dims if present.
        if (!ggml_is_matrix(t_embd)) {
            GGML_ASSERT(t_embd->ne[2] == 1 && t_embd->ne[3] == 1);
            t_embd = ggml_reshape_2d(ctx_compute_opt, t_embd, t_embd->ne[0], t_embd->ne[1]);
        }
        GGML_ASSERT(t_embd->ne[1] == (int64_t) n_tokens_all);

        llama_embd_loss_inputs loss_inputs = {};
        ggml_tensor * loss = llama_embd_infonce_loss(ctx_compute_opt, t_embd,
            ep.n_seq_max_bin, ep.n_q_max, ep.n_c_max, ep.temperature, &loss_inputs);
        ggml_build_forward_expand(gf, loss);

        ggml_opt_prepare_alloc(opt_ctx, ctx_compute_opt, gf, res->get_inp_tokens(), loss);

        // Enable graph reuse BEFORE the first alloc so ggml_opt_alloc selects
        // gb_opt (the superset graph) on the very first call.
        ggml_opt_set_reuse_graphs(opt_ctx, true);
        ggml_opt_alloc(opt_ctx, true);

        if (ggml_opt_alloc_failed(opt_ctx)) {
            ggml_free(ctx_compute_opt);
            LLAMA_LOG_ERROR("%s: training graph allocation failed (out of memory)\n", __func__);
            return false;
        }

        // Fill BF16 shadow tensors with dequanted weight data (frozen quantized
        // weights get BF16 leaf copies in the backward expansion).
        {
            auto * graph = ggml_opt_allocated_graph(opt_ctx);
            if (graph) {
                const int n_nodes = ggml_graph_n_nodes(graph);
                for (int i = 0; i < n_nodes; i++) {
                    auto * node = ggml_graph_node(graph, i);
                    if (!node || node->type != GGML_TYPE_BF16) continue;
                    if (strncmp(node->name, "bf16_shadow", 11) != 0) continue;

                    for (int j = 0; j < n_nodes; j++) {
                        auto * mm = ggml_graph_node(graph, j);
                        if (!mm || mm->op != GGML_OP_MUL_MAT) continue;
                        if (!mm->src[0] || mm->src[0]->type == GGML_TYPE_BF16) continue;
                        if (!ggml_are_same_shape(mm->src[0], node)) continue;

                        ggml_backend_tensor_copy(mm->src[0], node);
                        break;
                    }
                }
            }
        }

        // Cache the graph: keep ctx_compute_opt alive.
        opt_cached_ctx   = ctx_compute_opt;
        opt_graph_cached = true;
        opt_embd_inputs_ = loss_inputs;
        opt_embd_normed  = ggml_graph_get_tensor(gf, "embd_normed");
        GGML_ASSERT(opt_embd_normed != nullptr);

        LLAMA_LOG_INFO("%s: built and cached embedding training graph (%d forward nodes, %d graph splits)\n",
            __func__, ggml_graph_n_nodes(gf), ggml_backend_sched_get_n_splits(sched.get()));
    } else {
        // CACHED: update graph input objects with the fresh mctx pointer.
        // Iterate inputs directly instead of res->can_reuse(gparams) — see the
        // dangling-mctx note in opt_epoch_iter.
        const auto gparams = graph_params(res, ubatch, mctx.get(), LLM_GRAPH_TYPE_DEFAULT);
        for (auto & input : res->inputs) {
            input->can_reuse(gparams);
        }

        // Always the OPT graph when cached (graph-identity switches corrupt
        // shared tensor data pointers — see opt_epoch_iter). Forward-only
        // evals are handled below via ggml_opt_set_forward_only.
        ggml_opt_alloc(opt_ctx, true);
    }

    res->set_inputs(&ubatch);

    // Upload the InfoNCE loss input leaves for this bin.
    ggml_backend_tensor_set(opt_embd_inputs_.pool_idx,  bin->pool_idx,  0, ggml_nbytes(opt_embd_inputs_.pool_idx));
    ggml_backend_tensor_set(opt_embd_inputs_.query_idx, bin->query_idx, 0, ggml_nbytes(opt_embd_inputs_.query_idx));
    ggml_backend_tensor_set(opt_embd_inputs_.cand_idx,  bin->cand_idx,  0, ggml_nbytes(opt_embd_inputs_.cand_idx));
    ggml_backend_tensor_set(opt_embd_inputs_.labels,    bin->labels,    0, ggml_nbytes(opt_embd_inputs_.labels));
    ggml_backend_tensor_set(opt_embd_inputs_.sim_mask,  bin->sim_mask,  0, ggml_nbytes(opt_embd_inputs_.sim_mask));

    // Forward-only evals pin the optimizer to identity params and don't advance
    // the accumulation schedule — weights and momenta stay untouched.
    if (!train) {
        ggml_opt_set_forward_only(opt_ctx, true);
    }
    ggml_opt_eval(opt_ctx, nullptr);
    if (!train) {
        ggml_opt_set_forward_only(opt_ctx, false);
    }

    if (ggml_opt_last_compute_status(opt_ctx) != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: optimizer compute failed (%d)\n", __func__,
                (int) ggml_opt_last_compute_status(opt_ctx));
        return false;
    }

    float loss = 0.0f;
    ggml_backend_tensor_get(ggml_opt_loss(opt_ctx), &loss, 0, sizeof(loss));

    if (!std::isfinite(loss)) {
        LLAMA_LOG_ERROR("%s: non-finite loss (%f)\n", __func__, loss);
        return false;
    }

    if (out_loss_sum) {
        // ggml_cross_entropy_loss normalizes by n_q_max (see llama-embed-train.h);
        // multiply back to report the SUM of per-query CE over real queries
        // (padded query columns contribute exactly zero).
        *out_loss_sum = loss * (float) ep.n_q_max;
    }
    return true;
}

bool llama_context::opt_embd_encode(const struct llama_opt_embd_bin * bin, float * out) {
    GGML_ASSERT(out != nullptr);

    float dummy = 0.0f;
    if (!opt_embd_step(bin, /*train =*/ false, &dummy)) {
        return false;
    }

    // opt_embd_step caches the graph on first use, so opt_embd_normed is set.
    GGML_ASSERT(opt_embd_normed != nullptr);
    ggml_backend_tensor_get(opt_embd_normed, out, 0, ggml_nbytes(opt_embd_normed));
    return true;
}

void llama_context::opt_epoch(
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    // Use n_ctx_train (set by opt_init) rather than cparams.n_ctx (model context).
    // These are identical normally, but diverge when OOM retry reduces the training
    // context below the model context (multi-window fallback).
    const uint32_t n_ctx    = llama_model_n_ctx_train(&model);
    const uint32_t n_batch  = std::min(cparams.n_batch,  n_ctx);
    const uint32_t n_ubatch = std::min(cparams.n_ubatch, n_batch);
    const  int64_t ndata    = ggml_opt_dataset_ndata(dataset);

    GGML_ASSERT(idata_split >= 0);
    GGML_ASSERT(idata_split <= ndata);

    const uint32_t ubatch_per_ctx = n_ctx / n_ubatch;

    // Detect packed dataset: ne_datapoint == 3*n_ctx means [tokens, seq_ids, positions]
    const int64_t ne_data = ggml_opt_dataset_data(dataset)->ne[0];
    const bool packed = (ne_data == 3 * (int64_t)n_ctx);

    struct llama_batch batch = llama_batch_init(n_batch, 0, 1);
    std::vector<llama_token>        tokens(n_ctx);
    std::vector<llama_token> labels_sparse(n_ctx);

    // Packed dataset buffers
    std::vector<int32_t> packed_buf;
    std::vector<int32_t> seq_ids;
    std::vector<int32_t> positions;
    if (packed) {
        packed_buf.resize(3 * n_ctx);
        seq_ids.resize(n_ctx);
        positions.resize(n_ctx);
    }

    int64_t idata = std::min<int64_t>(opt_epoch_skip, idata_split);   // a resumed run re-enters its epoch part-way
    opt_epoch_skip = 0;
    const bool part_epoch = opt_epoch_end >= 0;   // the caller bounded this call: no held-out loop (the epoch goes on in the next call, or the windows past the bound are not held-out data)
    const int64_t train_end = opt_epoch_end >= 0 ? std::min<int64_t>(opt_epoch_end, idata_split) : idata_split;
    opt_epoch_end = -1;

    int64_t t_loop_start = ggml_time_us();
    int64_t ndata_in_loop = idata_split*ubatch_per_ctx;
    for (; idata < train_end; ++idata) {
        constexpr bool train = true;
        const int64_t idata_in_loop = idata*ubatch_per_ctx;

        if (packed) {
            ggml_opt_dataset_get_batch_host(dataset, packed_buf.data(), 3*n_ctx*sizeof(int32_t), labels_sparse.data(), idata);
            memcpy(tokens.data(),    packed_buf.data(),             n_ctx * sizeof(int32_t));
            memcpy(seq_ids.data(),   packed_buf.data() + n_ctx,     n_ctx * sizeof(int32_t));
            memcpy(positions.data(), packed_buf.data() + 2 * n_ctx, n_ctx * sizeof(int32_t));
        } else {
            ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        }
        opt_epoch_iter(dataset, result_train, tokens, labels_sparse, batch,
            callback_train, train, idata_in_loop, ndata_in_loop, t_loop_start,
            packed ? &seq_ids : nullptr, packed ? &positions : nullptr);
        if (ggml_opt_last_compute_status(opt_ctx) != GGML_STATUS_SUCCESS) {
            llama_batch_free(batch);
            return;
        }
    }

    if (part_epoch) {
        llama_batch_free(batch);
        return;
    }
    idata = std::max<int64_t>(idata, idata_split);
    t_loop_start = ggml_time_us();
    ndata_in_loop = (ndata - idata_split)*ubatch_per_ctx;
    for (; idata < ndata; ++idata) {
        constexpr bool train = false;
        const int64_t idata_in_loop = (idata - idata_split)*ubatch_per_ctx;

        if (packed) {
            ggml_opt_dataset_get_batch_host(dataset, packed_buf.data(), 3*n_ctx*sizeof(int32_t), labels_sparse.data(), idata);
            memcpy(tokens.data(),    packed_buf.data(),             n_ctx * sizeof(int32_t));
            memcpy(seq_ids.data(),   packed_buf.data() + n_ctx,     n_ctx * sizeof(int32_t));
            memcpy(positions.data(), packed_buf.data() + 2 * n_ctx, n_ctx * sizeof(int32_t));
        } else {
            ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        }
        opt_epoch_iter(dataset, result_eval, tokens, labels_sparse, batch,
            callback_eval, train, idata_in_loop, ndata_in_loop, t_loop_start,
            packed ? &seq_ids : nullptr, packed ? &positions : nullptr);
        if (ggml_opt_last_compute_status(opt_ctx) != GGML_STATUS_SUCCESS) {
            llama_batch_free(batch);
            return;
        }
    }

    llama_batch_free(batch);
}

//
// interface implementation
//

llama_context_params llama_context_default_params() {
    llama_context_params result = {
        /*.n_ctx                       =*/ 512,
        /*.n_batch                     =*/ 2048,
        /*.n_ubatch                    =*/ 512,
        /*.n_seq_max                   =*/ 1,
        /*.n_threads                   =*/ GGML_DEFAULT_N_THREADS, // TODO: better default
        /*.n_threads_batch             =*/ GGML_DEFAULT_N_THREADS,
        /*.rope_scaling_type           =*/ LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED,
        /*.pooling_type                =*/ LLAMA_POOLING_TYPE_UNSPECIFIED,
        /*.attention_type              =*/ LLAMA_ATTENTION_TYPE_UNSPECIFIED,
        /*.flash_attn_type             =*/ LLAMA_FLASH_ATTN_TYPE_AUTO,
        /*.rope_freq_base              =*/ 0.0f,
        /*.rope_freq_scale             =*/ 0.0f,
        /*.yarn_ext_factor             =*/ -1.0f,
        /*.yarn_attn_factor            =*/ -1.0f,
        /*.yarn_beta_fast              =*/ -1.0f,
        /*.yarn_beta_slow              =*/ -1.0f,
        /*.yarn_orig_ctx               =*/ 0,
        /*.defrag_thold                =*/ -1.0f,
        /*.cb_eval                     =*/ nullptr,
        /*.cb_eval_user_data           =*/ nullptr,
        /*.type_k                      =*/ GGML_TYPE_F16,
        /*.type_v                      =*/ GGML_TYPE_F16,
        /*.abort_callback              =*/ nullptr,
        /*.abort_callback_data         =*/ nullptr,
        /*.attn_topk_global            =*/ 0,
        /*.attn_topk_ratio             =*/ 0.0f,
        /*.embeddings                  =*/ false,
        /*.offload_kqv                 =*/ true,
        /*.no_perf                     =*/ true,
        /*.op_offload                  =*/ true,
        /*.swa_full                    =*/ true,
        /*.kv_unified                  =*/ false,
        /*.sampler                     =*/ nullptr,
        /*.n_sampler                   =*/ 0,
        /*.n_spec_rollback             =*/ 0,
        /*.tp_split_ubatch             =*/ false,
        /*.loop_kv_mode                =*/ LLAMA_LOOP_KV_MODE_NONE,
    };

    return result;
}

llama_context * llama_init_from_model(
                 llama_model * model,
        llama_context_params   params) {
    if (!model) {
        LLAMA_LOG_ERROR("%s: model cannot be NULL\n", __func__);
        return nullptr;
    }

    if (params.n_batch == 0 && params.n_ubatch == 0) {
        LLAMA_LOG_ERROR("%s: n_batch and n_ubatch cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.n_ctx == 0 && model->hparams.n_ctx_train == 0) {
        LLAMA_LOG_ERROR("%s: n_ctx and model->hparams.n_ctx_train cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && model->arch == LLM_ARCH_GROK) {
        LLAMA_LOG_WARN("%s: flash_attn is not compatible with Grok - forcing off\n", __func__);
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }

    // Debug escape hatch, matching the DiT-side gate in llama-dit.cpp:
    // LLAMA_NO_FLASH_ATTN=1 forces the manual softmax path for every
    // context, including text-encoder contexts created inside the diffusion
    // loaders that never see the DiT-side env check.
    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && getenv("LLAMA_NO_FLASH_ATTN") != nullptr) {
        LLAMA_LOG_WARN("%s: LLAMA_NO_FLASH_ATTN is set - forcing flash attention off\n", __func__);
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }

    if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO && ggml_is_quantized(params.type_k)) {
        const uint32_t blck_size = ggml_blck_size(params.type_k);
        if (model->hparams.n_embd_head_k % blck_size != 0) {
            LLAMA_LOG_ERROR("%s: K cache type %s with block size %u does not divide n_embd_head_k=%u\n",
                __func__, ggml_type_name(params.type_k), blck_size, model->hparams.n_embd_head_k);
            return nullptr;
        }
    }

    if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO && ggml_is_quantized(params.type_v)) {
        const uint32_t blck_size = ggml_blck_size(params.type_v);
        if (model->hparams.n_embd_head_v % blck_size != 0) {
            LLAMA_LOG_ERROR("%s: V cache type %s with block size %u does not divide n_embd_head_k=%u\n",
                __func__, ggml_type_name(params.type_v), blck_size, model->hparams.n_embd_head_v);
            return nullptr;
        }
    }

    if (ggml_is_quantized(params.type_v) && params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
        LLAMA_LOG_ERROR("%s: V cache quantization requires flash_attn\n", __func__);
        return nullptr;
    }

    if (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED &&
        params.pooling_type != model->hparams.pooling_type) {
        //user-specified pooling-type is different from the model default
        LLAMA_LOG_WARN("%s: model default pooling_type is [%d], but [%d] was specified\n", __func__,
                       model->hparams.pooling_type, params.pooling_type);
    }

    try {
        auto * ctx = new llama_context(*model, params);
        return ctx;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to initialize the context: %s\n", __func__, err.what());
    }

    return nullptr;
}

// deprecated
llama_context * llama_new_context_with_model(
                 llama_model * model,
        llama_context_params   params) {
    return llama_init_from_model(model, params);
}

void llama_free(llama_context * ctx) {
    delete ctx;
}

uint32_t llama_n_ctx(const llama_context * ctx) {
    return ctx->n_ctx();
}

uint32_t llama_n_ctx_seq(const llama_context * ctx) {
    return ctx->n_ctx_seq();
}

uint32_t llama_n_batch(const llama_context * ctx) {
    return ctx->n_batch();
}

uint32_t llama_n_ubatch(const llama_context * ctx) {
    return ctx->n_ubatch();
}

uint32_t llama_n_seq_max(const llama_context * ctx) {
    return ctx->n_seq_max();
}

const llama_model * llama_get_model(const llama_context * ctx) {
    return &ctx->get_model();
}

enum llama_pooling_type llama_pooling_type(const llama_context * ctx) {
    return ctx->pooling_type();
}

void llama_attach_threadpool(
            llama_context * ctx,
        ggml_threadpool_t   threadpool,
        ggml_threadpool_t   threadpool_batch) {
    ctx->attach_threadpool(threadpool, threadpool_batch);
}

void llama_detach_threadpool(llama_context * ctx) {
    ctx->detach_threadpool();
}

void llama_set_n_threads(llama_context * ctx, int32_t n_threads, int32_t n_threads_batch) {
    ctx->set_n_threads(n_threads, n_threads_batch);
}

int32_t llama_n_threads(llama_context * ctx) {
    return ctx->n_threads();
}

int32_t llama_n_threads_batch(llama_context * ctx) {
    return ctx->n_threads_batch();
}

void llama_set_abort_callback(llama_context * ctx, bool (*abort_callback)(void * data), void * abort_callback_data) {
    ctx->set_abort_callback(abort_callback, abort_callback_data);
}

void llama_set_eval_callback(llama_context * ctx, ggml_backend_sched_eval_callback cb_eval, void * cb_eval_user_data) {
    if (!ctx) return;
    ctx->set_eval_callback(cb_eval, cb_eval_user_data);
}

void llama_set_embeddings(llama_context * ctx, bool embeddings) {
    if (embeddings) {
        TP_REFUSE_CTX(ctx, "llama_set_embeddings", ); // embeddings mode changes the graph outputs on rank 0 only
    }
    ctx->set_embeddings(embeddings);
}

void llama_set_causal_attn(llama_context * ctx, bool causal_attn) {
    TP_REFUSE_CTX(ctx, "llama_set_causal_attn", );
    ctx->set_causal_attn(causal_attn);
}

void llama_set_warmup(llama_context * ctx, bool warmup) {
    if (warmup) {
        TP_REFUSE_CTX(ctx, "llama_set_warmup", ); // warmup routes through every expert: a different graph on rank 0 only
    }
    ctx->set_warmup(warmup);
}

void llama_set_expert_tracking(llama_context * ctx, bool enable) {
    ctx->set_expert_tracking(enable);
}

int32_t llama_get_expert_usage(llama_context * ctx, int32_t * layer_ids, int64_t * counts, int32_t * n_expert) {
    auto usage = ctx->get_expert_usage();
    if (usage.empty()) {
        if (n_expert) {
            *n_expert = 0;
        }
        return 0;
    }

    int32_t n_layers = 0;
    int32_t ne = 0;

    for (const auto & [il, layer_counts] : usage) {
        if (ne == 0) {
            ne = (int32_t) layer_counts.size();
        }
        if (layer_ids) {
            layer_ids[n_layers] = il;
        }
        if (counts) {
            memcpy(counts + n_layers * ne, layer_counts.data(), ne * sizeof(int64_t));
        }
        n_layers++;
    }

    if (n_expert) {
        *n_expert = ne;
    }

    return n_layers;
}

void llama_clear_expert_usage(llama_context * ctx) {
    ctx->clear_expert_usage();
}

void llama_synchronize(llama_context * ctx) {
    ctx->synchronize();
}

float * llama_get_logits(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_logits();
}

float * llama_get_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    float * res = nullptr;

    res = ctx->get_sampled_logits_ith(i);

    if (!res) {
        res = ctx->get_logits_ith(i);
    }

    return res;
}

float * llama_get_embeddings(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings();
}

float * llama_get_embeddings_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_ith(i);
}

float * llama_get_embeddings_seq(llama_context * ctx, llama_seq_id seq_id) {
    ctx->synchronize();

    return ctx->get_embeddings_seq(seq_id);
}

float * llama_get_embeddings_last(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings_raw_last();
}

float * llama_get_embeddings_raw_ith(llama_context * ctx, int32_t i) {
    if (!ctx) return nullptr;
    ctx->synchronize();
    return ctx->get_embeddings_raw_ith(i);
}

int32_t llama_get_embeddings_raw_n_tokens(llama_context * ctx) {
    if (!ctx) return 0;
    ctx->synchronize();
    return ctx->get_embeddings_raw_n_tokens();
}

void llama_set_input_hidden(llama_context * ctx, const float * data, int32_t n_tokens) {
    if (!ctx) return;
    TP_REFUSE_CTX(ctx, "llama_set_input_hidden", );
    ctx->set_input_hidden(data, n_tokens);
}

void llama_set_zaya_single_forward(llama_context * ctx, int32_t n_verify) {
    if (!ctx) return;
    ctx->set_zaya_single_forward(n_verify);
}

bool llama_memory_spec_rollback_single_seq(llama_memory_t mem) {
    if (auto * hmem = dynamic_cast<llama_memory_hybrid *>(mem)) {
        return hmem->get_mem_recr()->get_n_spec() > 0;
    }
    if (auto * himem = dynamic_cast<llama_memory_hybrid_iswa *>(mem)) {
        return himem->get_mem_recr()->get_n_spec() > 0;
    }
    if (auto * rmem = dynamic_cast<llama_memory_recurrent *>(mem)) {
        return rmem->get_n_spec() > 0;
    }
    return false;
}

int32_t llama_memory_spec_rollback_max(llama_memory_t mem) {
    if (!mem) {
        return 0;
    }
    if (auto * hmem = dynamic_cast<llama_memory_hybrid *>(mem)) {
        return (int32_t) hmem->get_mem_recr()->get_n_spec();
    }
    if (auto * himem = dynamic_cast<llama_memory_hybrid_iswa *>(mem)) {
        return (int32_t) himem->get_mem_recr()->get_n_spec();
    }
    if (auto * rmem = dynamic_cast<llama_memory_recurrent *>(mem)) {
        return (int32_t) rmem->get_n_spec();
    }
    if (auto * dmem = dynamic_cast<llama_memory_dsv4 *>(mem)) {
        return (int32_t) dmem->rollback();   // deepseek4: seq_rm(seq, p, -1) is exact for any p within the last R tokens (the extra ring slots)
    }
    return 0;
}

int32_t llama_set_layer_output_indices(llama_context * ctx, const int32_t * layer_indices, int32_t n_layers) {
    TP_REFUSE_CTX(ctx, "llama_set_layer_output_indices", -1);
    if (!ctx || !layer_indices || n_layers <= 0) {
        return -1;
    }

    return ctx->set_layer_output_indices(layer_indices, n_layers);
}

float * llama_get_layer_output(llama_context * ctx, int32_t layer_idx) {
    if (!ctx) {
        return nullptr;
    }

    ctx->synchronize();

    return ctx->get_layer_output(layer_idx);
}

int32_t llama_get_layer_output_n_tokens(llama_context * ctx, int32_t layer_idx) {
    if (!ctx) return 0;
    return ctx->get_layer_output_n_tokens(layer_idx);
}

float * llama_get_shortcut_logits(llama_context * ctx) {
    if (!ctx) {
        return nullptr;
    }
    ctx->synchronize();
    return ctx->get_shortcut_logits();
}

float * llama_get_shortcut_hidden_ith(llama_context * ctx, int32_t head_idx) {
    if (!ctx) {
        return nullptr;
    }
    ctx->synchronize();
    return ctx->get_shortcut_hidden_ith(head_idx);
}

float * llama_get_shortcut_logits_ith(llama_context * ctx, int32_t head_idx) {
    if (!ctx) {
        return nullptr;
    }
    ctx->synchronize();
    return ctx->get_shortcut_logits_ith(head_idx);
}

int32_t llama_get_shortcut_token_ith(llama_context * ctx, int32_t head_idx) {
    if (!ctx) {
        return -1;
    }
    ctx->synchronize();
    return ctx->get_shortcut_token_ith(head_idx);
}

float llama_get_shortcut_confidence_ith(llama_context * ctx, int32_t head_idx) {
    if (!ctx) {
        return 0.0f;
    }
    ctx->synchronize();
    return ctx->get_shortcut_confidence_ith(head_idx);
}

void llama_context_invalidate_graph(llama_context * ctx) {
    if (!ctx) {
        return;
    }
    ctx->invalidate_graph();
}

void llama_set_skip_ffn_above(llama_context * ctx, int32_t layer) {
    if (!ctx) return;
    TP_REFUSE_CTX(ctx, "llama_set_skip_ffn_above", );
    ctx->set_skip_ffn_above(layer);
}

void llama_set_layer_output_all_tokens(llama_context * ctx, bool all_tokens) {
    if (!ctx) return;
    TP_REFUSE_CTX(ctx, "llama_set_layer_output_all_tokens", );
    ctx->set_layer_output_all_tokens(all_tokens);
}

bool llama_set_sampler(llama_context * ctx, llama_seq_id seq_id, llama_sampler * smpl) {
    if (smpl) {
        // backend sampling adds sampler nodes to rank 0's graph only and makes rank 0's batch validation differ (rank-asymmetric -1)
        TP_REFUSE_CTX(ctx, "llama_set_sampler", false);
    }
    return ctx->set_sampler(seq_id, smpl);
}

llama_token llama_get_sampled_token_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_token_ith(i);
}

float * llama_get_sampled_probs_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_probs_ith(i);
}

float * llama_get_sampled_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_logits_ith(i);
}

llama_token * llama_get_sampled_candidates_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return const_cast<llama_token *>(ctx->get_sampled_candidates_ith(i));
}

uint32_t llama_get_sampled_candidates_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_candidates_count(i));
}

uint32_t llama_get_sampled_logits_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_logits_count(i));
}

uint32_t llama_get_sampled_probs_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_probs_count(i));
}

// llama adapter API

int32_t llama_set_adapter_lora(
            llama_context * ctx,
            llama_adapter_lora * adapter,
            float scale) {
    TP_REFUSE_CTX(ctx, "llama_set_adapter_lora", -1);
    ctx->set_adapter_lora(adapter, scale);

    return 0;
}

int32_t llama_rm_adapter_lora(
            llama_context * ctx,
            llama_adapter_lora * adapter) {
    TP_REFUSE_CTX(ctx, "llama_rm_adapter_lora", -1);
    bool res = ctx->rm_adapter_lora(adapter);

    return res ? 0 : -1;
}

void llama_clear_adapter_lora(llama_context * ctx) {
    ctx->clear_adapter_lora();
}

int32_t llama_apply_adapter_cvec(
        llama_context * ctx,
                 const float * data,
                      size_t   len,
                     int32_t   n_embd,
                     int32_t   il_start,
                     int32_t   il_end) {
    TP_REFUSE_CTX(ctx, "llama_apply_adapter_cvec", -1);
    bool res = ctx->apply_adapter_cvec(data, len, n_embd, il_start, il_end);

    return res ? 0 : -1;
}

//
// memory
//

llama_memory_t llama_get_memory(const struct llama_context * ctx) {
    return ctx->get_memory();
}

void llama_memory_clear(llama_memory_t mem, bool data) {
    if (!mem) {
        return;
    }
    if (tp_cmd_layer * l = tp_cmd_layer_for_memory(mem)) {
        tp_hub_memory_clear(l, mem, data);
        return;
    }

    mem->clear(data);
}

bool llama_memory_seq_rm(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return true;
    }
    if (tp_cmd_layer * l = tp_cmd_layer_for_memory(mem)) {
        return tp_hub_memory_seq_rm(l, mem, seq_id, p0, p1);
    }

    return mem->seq_rm(seq_id, p0, p1);
}

uint32_t llama_memory_seq_rm_multi(
        llama_memory_t mem,
  const llama_seq_id * seq_id,
     const llama_pos * p0,
     const llama_pos * p1,
                  uint32_t   n) {
    if (!mem || n == 0) {
        return 0;
    }
    if (n > 32) {
        LLAMA_LOG_ERROR("%s: at most 32 entries (got %u)\n", __func__, n);
        return 0;
    }
    if (tp_cmd_layer * l = tp_cmd_layer_for_memory(mem)) {
        return tp_hub_memory_seq_rm_multi(l, mem, seq_id, p0, p1, n);
    }
    uint32_t mask = 0;
    for (uint32_t i = 0; i < n; ++i) {
        mask |= (mem->seq_rm(seq_id[i], p0[i], p1[i]) ? 1u : 0u) << i;
    }
    return mask;
}

void llama_memory_seq_cp(
        llama_memory_t mem,
          llama_seq_id seq_id_src,
          llama_seq_id seq_id_dst,
             llama_pos p0,
             llama_pos p1) {
    TP_REFUSE_MEM(mem, "llama_memory_seq_cp", );
    if (!mem) {
        return;
    }

    mem->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

bool llama_memory_seq_cp_prefix(
        llama_memory_t mem,
          llama_seq_id seq_id_src,
          llama_seq_id seq_id_dst,
             llama_pos p) {
    if (!mem) {
        return false;
    }
    if (tp_cmd_layer * l = tp_cmd_layer_for_memory(mem)) {
        return tp_hub_memory_seq_cp_prefix(l, mem, seq_id_src, seq_id_dst, p);
    }
    return mem->seq_cp_prefix(seq_id_src, seq_id_dst, p);
}

void llama_memory_seq_keep(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    TP_REFUSE_MEM(mem, "llama_memory_seq_keep", );
    if (!mem) {
        return;
    }

    mem->seq_keep(seq_id);
}

void llama_memory_seq_add(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
             llama_pos delta) {
    TP_REFUSE_MEM(mem, "llama_memory_seq_add", );
    if (!mem) {
        return;
    }

    mem->seq_add(seq_id, p0, p1, delta);
}

void llama_memory_seq_div(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
                   int d) {
    TP_REFUSE_MEM(mem, "llama_memory_seq_div", );
    if (!mem) {
        return;
    }

    mem->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_seq_pos_min(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_min(seq_id);
}

llama_pos llama_memory_seq_min_truncate_pos(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return 0;
    }

    return mem->seq_min_truncate_pos(seq_id);
}

llama_pos llama_memory_seq_pos_max(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_max(seq_id);
}

bool llama_memory_can_shift(llama_memory_t mem) {
    if (!mem) {
        return false;
    }

    return mem->get_can_shift();
}

bool llama_memory_supports_checkpoint(llama_memory_t mem) {
    if (tp_cmd_layer_for_memory(mem)) {
        return false; // no checkpoints under tensor parallelism (the recurrent state is sharded): callers fall back to re-decoding
    }
    if (!mem) {
        return false;
    }

    return mem->supports_checkpoint_rollback();
}

// opaque wrapper for checkpoint data
struct llama_memory_checkpoint {
    enum { TYPE_HYBRID, TYPE_HYBRID_ISWA, TYPE_RECURRENT } type;
    llama_memory_hybrid::state_checkpoint      hybrid_cp;
    llama_memory_hybrid_iswa::state_checkpoint hybrid_iswa_cp;
    llama_memory_recurrent::state_checkpoint   recr_cp;
};

void * llama_memory_checkpoint_save(llama_memory_t mem, llama_seq_id seq_id) {
    TP_REFUSE_MEM(mem, "llama_memory_checkpoint_save", nullptr);
    if (!mem) {
        return nullptr;
    }

    auto * hmem = dynamic_cast<llama_memory_hybrid *>(mem);
    if (hmem) {
        auto * cp = new llama_memory_checkpoint();
        cp->type = llama_memory_checkpoint::TYPE_HYBRID;
        cp->hybrid_cp = hmem->checkpoint_seq(seq_id);
        return cp;
    }

    auto * himem = dynamic_cast<llama_memory_hybrid_iswa *>(mem);
    if (himem) {
        auto * cp = new llama_memory_checkpoint();
        cp->type = llama_memory_checkpoint::TYPE_HYBRID_ISWA;
        cp->hybrid_iswa_cp = himem->checkpoint_seq(seq_id);
        return cp;
    }

    auto * rmem = dynamic_cast<llama_memory_recurrent *>(mem);
    if (rmem) {
        auto * cp = new llama_memory_checkpoint();
        cp->type = llama_memory_checkpoint::TYPE_RECURRENT;
        cp->recr_cp = rmem->checkpoint_cell(seq_id);
        return cp;
    }

    return nullptr;
}

void llama_memory_checkpoint_restore(llama_memory_t mem, void * checkpoint) {
    TP_REFUSE_MEM(mem, "llama_memory_checkpoint_restore", );
    if (!mem || !checkpoint) {
        return;
    }

    auto * cp = static_cast<llama_memory_checkpoint *>(checkpoint);

    if (cp->type == llama_memory_checkpoint::TYPE_HYBRID) {
        auto * hmem = dynamic_cast<llama_memory_hybrid *>(mem);
        if (hmem) {
            hmem->restore_seq(cp->hybrid_cp);
        }
    } else if (cp->type == llama_memory_checkpoint::TYPE_HYBRID_ISWA) {
        auto * himem = dynamic_cast<llama_memory_hybrid_iswa *>(mem);
        if (himem) {
            himem->restore_seq(cp->hybrid_iswa_cp);
        }
    } else if (cp->type == llama_memory_checkpoint::TYPE_RECURRENT) {
        auto * rmem = dynamic_cast<llama_memory_recurrent *>(mem);
        if (rmem) {
            rmem->restore_cell(cp->recr_cp);
        }
    }
}

void llama_memory_checkpoint_free(void * checkpoint) {
    if (checkpoint) {
        delete static_cast<llama_memory_checkpoint *>(checkpoint);
    }
}

bool llama_memory_seq_rm_attn_only(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return false;
    }
    if (tp_cmd_layer * l = tp_cmd_layer_for_memory(mem); l && tp_ckpt_enabled()) {
        // rank 0 is the only caller (the server); the workers apply it from the command stream, so no other rank has to make this call
        return tp_hub_memory_seq_rm_attn_only(l, mem, seq_id, p0, p1); // after a checkpoint restore (Task 19)
    }
    TP_REFUSE_MEM(mem, "llama_memory_seq_rm_attn_only", false);

    auto * hmem = dynamic_cast<llama_memory_hybrid *>(mem);
    if (hmem) {
        return hmem->seq_rm_attn_only(seq_id, p0, p1);
    }

    auto * himem = dynamic_cast<llama_memory_hybrid_iswa *>(mem);
    if (himem) {
        return himem->seq_rm_attn_only(seq_id, p0, p1);
    }

    // for pure recurrent models, there's no KV cache to roll back
    return true;
}

// llama state API

// deprecated
size_t llama_get_state_size(llama_context * ctx) {
    return llama_state_get_size(ctx);
}

// deprecated
size_t llama_copy_state_data(llama_context * ctx, uint8_t * dst) {
    return llama_state_get_data(ctx, dst, -1);
}

// deprecated
size_t llama_set_state_data(llama_context * ctx, const uint8_t * src) {
    return llama_state_set_data(ctx, src, -1);
}

// deprecated
bool llama_load_session_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    return llama_state_load_file(ctx, path_session, tokens_out, n_token_capacity, n_token_count_out);
}

// deprecated
bool llama_save_session_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    return llama_state_save_file(ctx, path_session, tokens, n_token_count);
}

// Returns the *actual* size of the state.
// Intended to be used when saving to state to a buffer.
size_t llama_state_get_size(llama_context * ctx) {
    TP_REFUSE_CTX(ctx, "llama_state_get_size", 0);
    return ctx->state_get_size();
}

size_t llama_state_get_data(llama_context * ctx, uint8_t * dst, size_t size) {
    TP_REFUSE_CTX(ctx, "llama_state_get_data", 0);
    ctx->synchronize();

    return ctx->state_get_data(dst, size);
}

// Sets the state reading from the specified source address
size_t llama_state_set_data(llama_context * ctx, const uint8_t * src, size_t size) {
    TP_REFUSE_CTX(ctx, "llama_state_set_data", 0);
    ctx->synchronize();

    return ctx->state_set_data(src, size);
}

bool llama_state_load_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    TP_REFUSE_CTX(ctx, "llama_state_load_file", false);
    ctx->synchronize();

    try {
        return ctx->state_load_file(path_session, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading session file: %s\n", __func__, err.what());
        return false;
    }
}

bool llama_state_save_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    TP_REFUSE_CTX(ctx, "llama_state_save_file", false);
    ctx->synchronize();

    try {
        return ctx->state_save_file(path_session, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving session file: %s\n", __func__, err.what());
        return false;
    }
}

size_t llama_state_seq_get_size(llama_context * ctx, llama_seq_id seq_id) {
    TP_REFUSE_CTX(ctx, "llama_state_seq_get_size", 0);
    return llama_state_seq_get_size_ext(ctx, seq_id, 0);
}

size_t llama_state_seq_get_data(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id) {
    TP_REFUSE_CTX(ctx, "llama_state_seq_get_data", 0);
    return llama_state_seq_get_data_ext(ctx, dst, size, seq_id, 0);
}

size_t llama_state_seq_set_data(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id) {
    TP_REFUSE_CTX(ctx, "llama_state_seq_set_data", 0);
    return llama_state_seq_set_data_ext(ctx, src, size, seq_id, 0);
}

// Tensor parallelism: a PARTIAL_ONLY sequence state (the recurrent shards, no attention cache) is a collective checkpoint
// (llama-tp-cmd.h, LLAMA_TP_CKPT=0 disables); every other state call stays refused.
static bool tp_ckpt_call(llama_context * ctx, llama_state_seq_flags flags, tp_cmd_layer *& layer) {
    layer = nullptr;
    if (!ctx) {
        return false; // the caller then reaches TP_REFUSE_CTX / the plain path, which handle a null ctx as before
    }
    layer = tp_cmd_layer_for_context(ctx); // nullptr for a context without tensor parallelism
    return layer && tp_ckpt_enabled() && flags == LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
}

size_t llama_state_seq_get_size_ext(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (tp_cmd_layer * l = nullptr; tp_ckpt_call(ctx, flags, l)) {
        return tp_hub_state_get_size(l, ctx, seq_id, flags);
    }
    TP_REFUSE_CTX(ctx, "llama_state_seq_get_size_ext", 0);
    return ctx->state_seq_get_size(seq_id, flags);
}

size_t llama_state_seq_get_data_ext(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (tp_cmd_layer * l = nullptr; tp_ckpt_call(ctx, flags, l)) {
        ctx->synchronize(); // the tail of the last decode must have landed before the shards are read
        return tp_hub_state_get_data(l, ctx, dst, size, seq_id, flags);
    }
    TP_REFUSE_CTX(ctx, "llama_state_seq_get_data_ext", 0);
    ctx->synchronize();

    return ctx->state_seq_get_data(seq_id, dst, size, flags);
}

size_t llama_state_seq_set_data_ext(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (tp_cmd_layer * l = nullptr; tp_ckpt_call(ctx, flags, l)) {
        ctx->synchronize(); // no decode may still be writing the live state while it is overwritten
        return tp_hub_state_set_data(l, ctx, src, size, seq_id, flags);
    }
    TP_REFUSE_CTX(ctx, "llama_state_seq_set_data_ext", 0);
    ctx->synchronize();

    return ctx->state_seq_set_data(seq_id, src, size, flags);
}

size_t llama_state_seq_save_file(llama_context * ctx, const char * filepath, llama_seq_id seq_id, const llama_token * tokens, size_t n_token_count) {
    TP_REFUSE_CTX(ctx, "llama_state_seq_save_file", 0);
    ctx->synchronize();

    try {
        return ctx->state_seq_save_file(seq_id, filepath, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_state_seq_load_file(llama_context * ctx, const char * filepath, llama_seq_id dest_seq_id, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    TP_REFUSE_CTX(ctx, "llama_state_seq_load_file", 0);
    ctx->synchronize();

    try {
        return ctx->state_seq_load_file(dest_seq_id, filepath, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

///

int32_t llama_encode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->encode(batch);
    if (ret != 0) {
        LLAMA_LOG_ERROR("%s: failed to encode, ret = %d\n", __func__, ret);
    }

    return ret;
}

int32_t llama_decode_local(
        llama_context * ctx,
          llama_batch   batch) {
    tp_graph_state * prof_st = ctx->get_model().tp_state.get();
    const int64_t    prof_t0 = tp_prof_decode_begin(prof_st);
    int ret = ctx->decode(batch);
    tp_prof_decode_end(prof_st, prof_t0, (int) batch.n_tokens);
    if (prof_st && prof_st->active()) {
        // Task 24: a collective found a non-finite value (every rank failed that same collective, the links are intact): the decode fails with its own code and the
        // group lives on. The sequence state of this rank is polluted: the caller clears the sequence (the server does, on any compute error).
        std::string why;
        if (prof_st->take_nonfinite(&why)) {
            LLAMA_LOG_ERROR("%s: non-finite value in a tensor-parallel reduction, the decode of %d tokens is failed (the group stays up): %s\n", __func__, (int) batch.n_tokens, why.c_str());
            if (ret == 0 || ret == 2) {
                ret = TP_DECODE_NONFINITE;
            }
        }
    }
    if (ret != 0 && ret != 1) {
        LLAMA_LOG_ERROR("%s: failed to decode, ret = %d\n", __func__, ret);
    }
    if (tp_graph_state * st = ctx->get_model().tp_state.get(); st && st->active()) {
        // Which results leave the TP group usable (R10). Symmetric ones that happen BEFORE any collective -- every rank runs the
        // same validation on the same batch and the same memory -- keep it: -1 (invalid batch / usage: n_tokens 0, over-long
        // batch, wrong start position, ...) and +1 (no memory slot: KV full). Everything else means this rank may have left the
        // lockstep inside or around a collective (-2 setup / compute / allocation failure, +2 aborted, -3 failed compute) or a
        // collective already failed (tp_graph_state::fail): break the group NOW so peers blocked in a collective see EOF instead of
        // waiting for the comm timeout. There is no reset path: every rank shuts down.
        const bool survivable = ret == 0 || ret == -1 || ret == 1 || ret == TP_DECODE_NONFINITE;
        if (!survivable || st->failed.load() || st->poll_gpu_error()) {
            st->fail("decode returned " + std::to_string(ret) + " on this rank; the TP group is unusable");
        }
    }

    return ret;
}

int32_t llama_decode(
        llama_context * ctx,
          llama_batch   batch) {
    if (tp_cmd_layer_for_context(ctx)) {
        return tp_hub_decode(ctx, batch); // rank 0 of a TP group: all ranks run this batch in lockstep
    }
    return llama_decode_local(ctx, batch);
}

//
// perf
//

llama_perf_context_data llama_perf_context(const llama_context * ctx) {
    llama_perf_context_data data = {};

    if (ctx == nullptr) {
        return data;
    }

    data = ctx->perf_get_data();

    return data;
}

void llama_perf_context_print(const llama_context * ctx) {
    const auto data = llama_perf_context(ctx);

    const double t_end_ms = 1e-3 * ggml_time_us();

    LLAMA_LOG_INFO("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
    LLAMA_LOG_INFO("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
    LLAMA_LOG_INFO("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
    LLAMA_LOG_INFO("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
    LLAMA_LOG_INFO("%s:    graphs reused = %10d\n", __func__, data.n_reused);
}

void llama_perf_context_reset(llama_context * ctx) {
    ctx->perf_reset();
}

void llama_memory_breakdown_print(const struct llama_context * ctx) {
    const std::vector<ggml_backend_dev_t> & devices = ctx->get_model().devices;

    std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data> memory_breakdown = ctx->memory_breakdown();

    std::vector<std::array<std::string, 9>> table_data;
    table_data.reserve(devices.size());
    const std::string template_header = "%s: | %s | %s   %s    %s   %s   %s   %s    %s |\n";
    const std::string template_gpu    = "%s: | %s | %s = %s + (%s = %s + %s + %s) + %s |\n";
    const std::string template_other  = "%s: | %s | %s   %s    %s = %s + %s + %s    %s |\n";

    table_data.push_back({template_header, "memory breakdown [MiB]", "total", "free", "self", "model", "context", "compute", "unaccounted"});

    constexpr size_t MiB = 1024 * 1024;
    const std::vector<std::string> desc_prefixes_strip = {"NVIDIA ", "GeForce ", "Tesla ", "AMD ", "Radeon ", "Instinct "};

    // track seen buffer types to avoid double counting:
    std::set<ggml_backend_buffer_type_t> seen_buffer_types;

    // accumulative memory breakdown for each device and for host:
    std::vector<llama_memory_breakdown_data> mb_dev(devices.size());
    llama_memory_breakdown_data              mb_host;

    for (const auto & buft_mb : memory_breakdown) {
        ggml_backend_buffer_type_t          buft = buft_mb.first;
        const llama_memory_breakdown_data & mb   = buft_mb.second;
        if (ggml_backend_buft_is_host(buft)) {
            mb_host.model   += mb.model;
            mb_host.context += mb.context;
            mb_host.compute += mb.compute;
            seen_buffer_types.insert(buft);
            continue;
        }
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        if (dev) {
            int i_dev = -1;
            for (size_t i = 0; i < devices.size(); i++) {
                if (devices[i] == dev) {
                    i_dev = i;
                    break;
                }
            }
            if (i_dev != -1) {
                mb_dev[i_dev].model   += mb.model;
                mb_dev[i_dev].context += mb.context;
                mb_dev[i_dev].compute += mb.compute;
                seen_buffer_types.insert(buft);
                continue;
            }
        }
    }

    // print memory breakdown for each device:
    for (size_t i = 0; i < devices.size(); i++) {
        ggml_backend_dev_t          dev = devices[i];
        llama_memory_breakdown_data mb  = mb_dev[i];

        const std::string name = ggml_backend_dev_name(dev);
        std::string desc = ggml_backend_dev_description(dev);
        for (const std::string & prefix : desc_prefixes_strip) {
            if (desc.length() >= prefix.length() && desc.substr(0, prefix.length()) == prefix) {
                desc = desc.substr(prefix.length());
            }
        }

        size_t free, total;
        ggml_backend_dev_memory(dev, &free, &total);

        const size_t self = mb.model + mb.context + mb.compute;
        const size_t unaccounted = total - self - free;

        table_data.push_back({
            template_gpu,
            "  - " + name + " (" + desc + ")",
            std::to_string(total / MiB),
            std::to_string(free / MiB),
            std::to_string(self / MiB),
            std::to_string(mb.model / MiB),
            std::to_string(mb.context / MiB),
            std::to_string(mb.compute / MiB),
            std::to_string(unaccounted / MiB)});
    }

    // print memory breakdown for host:
    {
        const size_t self = mb_host.model + mb_host.context + mb_host.compute;
        table_data.push_back({
            template_other,
            "  - Host",
            "", // total
            "", // free
            std::to_string(self / MiB),
            std::to_string(mb_host.model / MiB),
            std::to_string(mb_host.context / MiB),
            std::to_string(mb_host.compute / MiB),
            ""}); // unaccounted
    }

    // print memory breakdown for all remaining buffer types:
    for (const auto & buft_mb : memory_breakdown) {
        ggml_backend_buffer_type_t          buft = buft_mb.first;
        const llama_memory_breakdown_data & mb   = buft_mb.second;
        if (seen_buffer_types.count(buft) == 1) {
            continue;
        }
        const std::string name = ggml_backend_buft_name(buft);
        const size_t self = mb.model + mb.context + mb.compute;
        table_data.push_back({
            template_other,
            "  - " + name,
            "", // total
            "", // free
            std::to_string(self / MiB),
            std::to_string(mb.model / MiB),
            std::to_string(mb.context / MiB),
            std::to_string(mb.compute / MiB),
            ""}); // unaccounted
        seen_buffer_types.insert(buft);
    }

    for (size_t j = 1; j < table_data[0].size(); j++) {
        size_t max_len = 0;
        for (const auto & td : table_data) {
            max_len = std::max(max_len, td[j].length());
        }
        for (auto & td : table_data) {
            td[j].insert(j == 1 ? td[j].length() : 0, max_len - td[j].length(), ' ');
        }
    }
    for (const auto & td : table_data) {
        LLAMA_LOG_INFO(td[0].c_str(),
            __func__, td[1].c_str(), td[2].c_str(), td[3].c_str(), td[4].c_str(), td[5].c_str(),
            td[6].c_str(), td[7].c_str(), td[8].c_str());
    }
}

//
// training
//

bool llama_opt_param_filter_all(const struct ggml_tensor * tensor, void * userdata) {
    GGML_UNUSED(tensor);
    GGML_UNUSED(userdata);
    return true;
}

void llama_opt_init(struct llama_context * ctx, struct llama_model * model, struct llama_opt_params lopt_params) {
    ctx->opt_init(model, lopt_params);
}

bool llama_opt_supported(const struct llama_context * ctx, uint32_t n_ctx_train, bool use_lora, char * reason, size_t reason_size) {
    const uint32_t n = n_ctx_train > 0 ? n_ctx_train : ctx->n_ctx();
    const std::string why = llama_opt_unsupported_reason(ctx->get_model(), nullptr, use_lora, n, 0, 0);
    if (reason && reason_size > 0) {
        snprintf(reason, reason_size, "%s", why.c_str());
    }
    return why.empty();
}

void llama_opt_cleanup(struct llama_context * ctx) {
    ctx->opt_cleanup();
}

void llama_opt_embd_init(
        struct llama_context         * ctx,
        struct llama_model           * model,
        struct llama_opt_params        lopt_params,
        struct llama_opt_embd_params   embd_params) {
    ctx->opt_embd_init(model, lopt_params, embd_params);
}

bool llama_opt_embd_step(
        struct llama_context            * ctx,
        const struct llama_opt_embd_bin * bin,
        bool                                   train,
        float                                * out_loss_sum) {
    return ctx->opt_embd_step(bin, train, out_loss_sum);
}

bool llama_opt_embd_encode(
        struct llama_context            * ctx,
        const struct llama_opt_embd_bin * bin,
        float                                * out) {
    return ctx->opt_embd_encode(bin, out);
}

ggml_opt_context_t llama_opt_get_context(struct llama_context * ctx) {
    return ctx->get_opt_ctx();
}

// ============================================================================
// Trainable parameter snapshot/restore (for LR finder)
// ============================================================================

struct llama_opt_param_snapshot {
    std::vector<std::pair<ggml_tensor *, std::vector<uint8_t>>> data;
};

llama_opt_param_snapshot * llama_context::opt_snapshot_params() {
    auto * snap = new llama_opt_param_snapshot;
    size_t total_bytes = 0;

    auto save = [&](ggml_tensor * t) {
        if (t && (t->flags & GGML_TENSOR_FLAG_PARAM)) {
            size_t nbytes = ggml_nbytes(t);
            std::vector<uint8_t> buf(nbytes);
            ggml_backend_tensor_get(t, buf.data(), 0, nbytes);
            snap->data.push_back({t, std::move(buf)});
            total_bytes += nbytes;
        }
    };

    // Top-level model tensors
    save(model.tok_embd);
    save(model.type_embd);
    save(model.pos_embd);
    save(model.tok_norm);
    save(model.tok_norm_b);
    save(model.output_norm);
    save(model.output_norm_b);
    save(model.output);
    save(model.output_b);
    save(model.output_norm_enc);
    save(model.cls);
    save(model.cls_b);
    save(model.cls_out);
    save(model.cls_out_b);

    // Layer tensors
    for (const auto & layer : model.layers) {
        const auto * ptrs = reinterpret_cast<ggml_tensor * const *>(&layer);
        for (size_t i = 0; i < sizeof(layer) / sizeof(ggml_tensor *); ++i) {
            save(const_cast<ggml_tensor *>(ptrs[i]));
        }
    }

    // LoRA adapter tensors
    for (const auto & lora_pair : loras) {
        for (auto & [name, ab] : lora_pair.first->ab_map) {
            save(ab.a);
            save(ab.b);
        }
    }

    LLAMA_LOG_INFO("%s: snapshot %zu trainable tensors (%.1f MB)\n",
        __func__, snap->data.size(), total_bytes / (1024.0 * 1024.0));

    return snap;
}

void llama_context::opt_restore_params(llama_opt_param_snapshot * snap) {
    for (auto & [tensor, data] : snap->data) {
        ggml_backend_tensor_set(tensor, data.data(), 0, data.size());
    }
    LLAMA_LOG_INFO("%s: restored %zu trainable tensors\n", __func__, snap->data.size());
}

void llama_context::opt_free_snapshot(llama_opt_param_snapshot * snap) {
    delete snap;
}

struct llama_dp * llama_dp_init(const struct llama_dp_params * p) {
    llama_dp_config c;
    c.rank        = p->rank;
    c.world       = p->world;
    c.hub         = p->hub ? p->hub : "";
    c.listen_port = p->listen_port;
    if (p->timeout_ms > 0)         c.timeout_ms         = p->timeout_ms;
    if (p->connect_timeout_ms > 0) c.connect_timeout_ms = p->connect_timeout_ms;
    if (p->param_sync >= 0)        c.param_sync         = p->param_sync;
    c.generation = p->generation;
    return llama_dp_create(c);
}

void llama_dp_free(struct llama_dp * dp) {
    llama_dp_destroy(dp);
}

bool llama_dp_set_zero_nccl(struct llama_dp * dp, int32_t device, bool allow_tcp_fallback, char * why, size_t why_size) {
    std::string w;
    const bool ok = llama_dp_zero_use_nccl(dp, (int) device, allow_tcp_fallback, &w);
    if (!ok && why && why_size) { snprintf(why, why_size, "%s", w.c_str()); }
    return ok;
}

void llama_opt_set_dp(struct llama_context * ctx, struct llama_dp * dp) {
    GGML_ASSERT(ctx->get_opt_ctx() && "llama_opt_set_dp: call llama_opt_init first");
    GGML_ASSERT(dp);
    ggml_opt_set_data_parallel(ctx->get_opt_ctx(), llama_dp_reduce_grads, dp->cfg.param_sync == LLAMA_DP_SYNC_NONE ? nullptr : llama_dp_post_step, dp);
}

// Architectures whose graph builders were inventoried for base-weight ZeRO-3 (P4a): every read of a trainable weight goes through the model struct slots that
// llm_graph_context::zero3_base_swap replaces. Anything else is refused before a graph is built.
static bool zero3_base_arch_ok(llm_arch arch) { return arch == LLM_ARCH_LLAMA || arch == LLM_ARCH_GRANITE; }

bool llama_opt_set_zero(struct llama_context * ctx, struct llama_dp * dp, int32_t stage, int64_t window_floats, char * why, size_t why_size) {
    auto fail = [&](const std::string & m) { if (why && why_size) { snprintf(why, why_size, "%s", m.c_str()); } return false; };
    if (!ctx->get_opt_ctx()) { return fail("call llama_opt_init first"); }
    if (!dp)                 { return fail("--zero needs the data-parallel group (--dp-world N >= 2)"); }
    if (ctx->get_model().ep_n_ranks > 1) { return fail("--zero cannot be combined with --ep (the expert shards differ by design)"); }
    const enum ggml_opt_optimizer_type opt_t = ggml_opt_context_optimizer_type(ctx->get_opt_ctx());
    if (opt_t == GGML_OPT_OPTIMIZER_TYPE_RESQADAM || opt_t == GGML_OPT_OPTIMIZER_TYPE_MEQMUON || opt_t == GGML_OPT_OPTIMIZER_TYPE_NORMUON) {
        return fail(std::string("--zero is not supported with optimizer ") + ggml_opt_optimizer_name(opt_t) + " (subspace/matrix state cannot be element-sharded)");
    }
    const std::vector<ggml_tensor *> trainable = ctx->opt_trainables();   // metadata only
    std::string bad;
    for (const ggml_tensor * t : trainable) {
        if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_BF16 && t->type != GGML_TYPE_F16) { bad = std::string("trainable tensor ") + t->name + " is not F32/BF16/F16"; break; }
        if (t->view_src)              { bad = std::string("trainable tensor ") + t->name + " is a view (tied storage)"; break; }
        if (!ggml_is_contiguous(t))   { bad = std::string("trainable tensor ") + t->name + " is not contiguous"; break; }
    }
    bool base = false;
    if (stage == 3 && bad.empty()) {
        // stage 3 shards what the graph reads through ggml_opt_zero_param: the adapter factors, and (full fine-tune) the base weights the graph reads through the model slots
        std::set<const ggml_tensor *> adapter;
        for (const auto & lp : ctx->loras_list()) { for (auto & ab : lp.first->ab_map) { adapter.insert(ab.second.a); adapter.insert(ab.second.b); } }
        const ggml_tensor * first_base = nullptr;
        for (const ggml_tensor * t : trainable) { if (!adapter.count(t)) { first_base = t; break; } }
        if (first_base) {
            base = true;
            llama_model & m = const_cast<llama_model &>(ctx->get_model());
            if (!zero3_base_arch_ok(m.arch)) {
                bad = std::string("ZeRO stage 3 of a full fine-tune is implemented for the llama and granite architectures only (the graph builders of the others were not inventoried); the base tensor ") + first_base->name + " is trainable in this model: freeze the base weights, or use stage 1 / 2";
            } else if (m.n_gpu_layers() > 0 && m.zero3_dev.empty() && ggml_opt_zero_test_mutation() != 8) {   // mutation 8 (tests only): let an un-sharded device load through, to measure what it holds
                bad = "ZeRO stage 3 of a full fine-tune on a device needs the model loaded with llama_model_params::zero3_shard_load (--zero 3 sets it): a normal device load uploads every full weight to every rank, which is the memory ZeRO-3 exists to avoid. Load with -ngl 0 or with zero3_shard_load";
            } else if (!adapter.empty()) {
                bad = std::string("ZeRO stage 3 shards either the LoRA adapter (base frozen) or the base weights (no adapter), not both: the base tensor ") + first_base->name + " is trainable next to an adapter";
            } else if (!m.littlebit.empty()) {
                bad = "ZeRO stage 3 of a full fine-tune cannot be combined with LittleBit linears";
            } else {
                std::set<const ggml_tensor *> slots;   // a trainable tensor outside the inventoried slots would be read directly by some graph: refuse it now
                m.for_each_weight_slot([&](ggml_tensor *& t) { if (t) slots.insert(t); });
                for (const ggml_tensor * t : trainable) { if (!slots.count(t)) { bad = std::string("trainable tensor ") + t->name + " is not a model weight slot: its reads are not covered by the base-weight handle"; break; } }
                if (bad.empty()) {   // a weight kept as a host mapping for sharding that the trainer does not train would be computed on the CPU for ever: refuse it by name
                    for (const auto & kv : m.zero3_dev) {
                        if (!(kv.first->flags & GGML_TENSOR_FLAG_PARAM)) { bad = std::string("the weight ") + kv.first->name + " was kept host resident for sharding but is not trained (a BF16 / F16 weight trains only with train_low_precision, a filter may exclude it): load without zero3_shard_load, or train it"; break; }
                    }
                }
            }
        }
    }
    if (!bad.empty()) { return fail("--zero: " + bad); }
    std::string w;
    if (!llama_dp_zero_install(ctx->get_opt_ctx(), dp, stage, window_floats, &w)) { return fail(w); }
    ctx->set_zero3(stage == 3);
    ctx->set_zero3_base(base);
    if (base && !ctx->get_model().zero3_dev.empty()) {
        ggml_opt_zero_set_shard_placement(ctx->get_opt_ctx(), [](const ggml_tensor * w, void * ud) -> ggml_backend_t {
            auto * c = (llama_context *) ud;
            auto it = c->get_model().zero3_dev.find(w);
            if (it == c->get_model().zero3_dev.end()) { return nullptr; }
            return c->backend_of_device(it->second);
        }, ctx);
        ggml_opt_zero_set_shard_loaded(ctx->get_opt_ctx(), [](const ggml_tensor * w, size_t off, size_t len, void * ud) {
            ((llama_context *) ud)->get_model().release_host_pages(w, off, len);
        });
    }
    return true;
}

bool llama_opt_zero_save(struct llama_context * ctx, struct llama_dp * dp, const char * path, bool sharded, char * why, size_t why_size) {
    std::string w;
    const bool ok = llama_dp_zero_save(ctx->get_opt_ctx(), dp, path, sharded, &w);
    if (!ok && why && why_size) { snprintf(why, why_size, "%s", w.c_str()); }
    return ok;
}

bool llama_opt_zero_load(struct llama_context * ctx, struct llama_dp * dp, const char * path, char * why, size_t why_size) {
    std::string w;
    const bool ok = llama_dp_zero_load(ctx->get_opt_ctx(), dp, path, &w);
    if (!ok && why && why_size) { snprintf(why, why_size, "%s", w.c_str()); }
    return ok;
}

bool llama_memory_device_bytes(const struct llama_context * ctx, struct llama_device_memory * out) {
    if (!ctx || !out) { return false; }
    *out = {};
    for (const auto & [buft, d] : ctx->memory_breakdown()) {
        if (ggml_backend_buft_is_host(buft)) { out->host_model += d.model; out->host_context += d.context; out->host_compute += d.compute; }
        else                                 { out->device_model += d.model; out->device_context += d.context; out->device_compute += d.compute; }
    }
    return true;
}

bool llama_opt_zero_stats(struct llama_context * ctx, struct llama_zero_stats * out) {
    ggml_opt_zero_stats st;
    if (!ctx->get_opt_ctx() || !ggml_opt_zero_get_stats(ctx->get_opt_ctx(), &st)) { return false; }
    out->stage = st.stage; out->rank = st.rank; out->world = st.world;
    out->total_elems = st.total_elems; out->lo = st.lo; out->hi = st.hi;
    out->param_bytes = st.param_bytes; out->param_bytes_device = st.param_bytes_device; out->state_bytes = st.state_bytes; out->grad_persistent_bytes = st.grad_persistent; out->grad_step_bytes = st.grad_step_bytes; out->iter = st.iter;
    return true;
}

bool llama_opt_zero_materialize(struct llama_context * ctx, struct llama_dp *) {
    if (!ctx->zero3()) { return true; }
    if (ctx->zero3_base()) { return true; }   // the base weights stay shards (no full copy exists to write into: the model may be a read-only mapping): llama_opt_zero_export_base writes them
    llama_opt_param_snapshot * snap = ctx->opt_snapshot_params();   // the model's own trainable tensors (adapter A / B)
    bool ok = true;
    for (auto & kv : snap->data) {
        ggml_tensor * t = kv.first;
        std::vector<uint8_t> full(ggml_nbytes(t));
        if (!ggml_opt_zero_param_get(ctx->get_opt_ctx(), t, full.data())) { ok = false; continue; }   // collective: every rank walks the same order
        ggml_backend_tensor_set(t, full.data(), 0, full.size());
    }
    llama_context::opt_free_snapshot(snap);
    return ok;
}

// Base-weight ZeRO-3 export (collective): the trained model written as one GGUF by rank 0, tensor by tensor. A trained weight is all-gathered into a buffer of its own size
// on every rank (the collective needs every rank in step), the frozen ones are read from the model; nothing larger than the biggest tensor is held beyond the shards.
bool llama_opt_zero_export_base(struct llama_context * ctx, struct llama_dp * dp, const char * path, char * why, size_t why_size) {
    auto fail = [&](const std::string & m) { if (why && why_size) { snprintf(why, why_size, "%s", m.c_str()); } return false; };
    if (!ctx->zero3_base()) { return fail("not a base-weight ZeRO-3 run"); }
    const llama_model & model = ctx->get_model();
    llama_model_saver ms(model);
    ms.add_kv_from_model();
    ms.add_tensors_from_model();
    const int rank = dp ? dp->cfg.rank : 0;
    bool ok = true;
    std::string e;
    std::vector<uint8_t> scratch;
    // every rank walks the same tensor order: the gather is collective, only rank 0 writes
    std::function<bool(const ggml_tensor *, void *, size_t)> read = [&](const ggml_tensor * t, void * dst, size_t nb) {
        if (t->flags & GGML_TENSOR_FLAG_PARAM) { return ggml_opt_zero_param_get(ctx->get_opt_ctx(), t, dst); }
        ggml_backend_tensor_get(t, dst, 0, nb);
        return true;
    };
    if (rank == 0) {
        ok = ms.save_streamed(path, read, &e);
    } else {
        size_t maxb = 0;
        for (const ggml_tensor * t : ms.added) { maxb = std::max(maxb, ggml_nbytes(t)); }
        scratch.resize(maxb);
        for (const ggml_tensor * t : ms.added) {
            if ((t->flags & GGML_TENSOR_FLAG_PARAM) && !ggml_opt_zero_param_get(ctx->get_opt_ctx(), t, scratch.data())) { ok = false; e = std::string("cannot gather ") + t->name; break; }
        }
    }
    return ok ? true : fail(e.empty() ? "export failed" : e);
}

bool llama_opt_zero_base(struct llama_context * ctx) { return ctx->zero3_base(); }

void llama_opt_zero_set_prefetch(struct llama_context * ctx, int32_t depth, uint64_t max_staged_bytes) {
    if (ctx->get_opt_ctx()) { ggml_opt_zero_set_prefetch(ctx->get_opt_ctx(), depth, (size_t) max_staged_bytes); }
}

bool llama_opt_zero_prefetch_stats(struct llama_context * ctx, struct llama_zero_prefetch_stats * out) {
    ggml_opt_zero_pf_stats st = {};
    if (!ctx->get_opt_ctx() || !ggml_opt_zero_prefetch_stats(ctx->get_opt_ctx(), &st)) { return false; }
    out->gathers = st.gathers; out->prefetched = st.prefetched; out->wait_ns = st.wait_ns; out->comm_ns = st.comm_ns; out->staged_peak_bytes = st.staged_peak_bytes; out->overlap_ns = st.overlap_ns;
    return true;
}

bool llama_ep_attach(struct llama_model * model, struct llama_dp * group, int32_t mode, int64_t cap_rows, char * why, size_t why_size) {
    auto fail = [&](const std::string & m) {
        if (why && why_size) { snprintf(why, why_size, "%s", m.c_str()); }
        return false;
    };
    if (model->ep_n_ranks < 2) {
        return fail("the model was not loaded with expert parallelism (--ep N)");
    }
    if (!group || !group->comm) {
        return fail("expert parallelism needs the connected group (--dp-rank / --dp-world / --dp-port / --dp-hub)");
    }
    if (group->cfg.world != model->ep_n_ranks || group->cfg.rank != model->ep_rank) {
        return fail("the group is rank " + std::to_string(group->cfg.rank) + " of " + std::to_string(group->cfg.world) + " but the experts were loaded for rank " +
                    std::to_string(model->ep_rank) + " of " + std::to_string(model->ep_n_ranks) + " (a DP x EP grid is not available from the command line)");
    }
    if (mode != EP_MODE_A2A && mode != EP_MODE_GATHER) {
        return fail("bad expert-parallel mode");
    }
    const ep_layout lay{ (int64_t) model->hparams.n_expert, model->ep_n_ranks, model->ep_rank, model->ep_interleaved };
    const std::string bad = lay.validate();
    if (!bad.empty()) {
        return fail(bad);
    }
    if (!model->ep) { model->ep = std::make_shared<ep_state>(lay, nullptr); }
    model->ep->layout   = lay;
    model->ep->comm     = group->comm.get();
    model->ep->mode     = (ep_mode) mode;
    model->ep->cap_rows = cap_rows;
    return true;
}

bool llama_ep_export_model(struct llama_context * ctx, struct llama_dp * dp, const char * path, char * why, size_t why_size) {
    auto fail = [&](const std::string & m) { if (why && why_size) { snprintf(why, why_size, "%s", m.c_str()); } return false; };
    const llama_model & model = ctx->get_model();
    if (!model.ep || !dp || !dp->comm) { return fail("not an expert-parallel run"); }
    const ep_layout lay = model.ep->layout;
    std::map<std::string, ggml_tensor *> real;
    const_cast<llama_model &>(model).for_each_weight_slot([&](ggml_tensor *& t) { if (t) { real[t->name] = t; } });
    for (ggml_tensor * t : { model.tok_embd, model.output, model.tok_embd_per_layer }) { if (t) { real[t->name] = t; } }   // frozen tensors outside the trainable slots
    llama_model_saver ms(model);
    ms.add_kv_from_model();
    ms.add_tensors_from_model(lay.n_expert);
    const bool root = dp->cfg.rank == 0;
    std::string e;
    // every rank walks the same tensor order: the gather of an expert stack is collective
    auto fetch = [&](const ggml_tensor * t, void * dst, size_t nb) {
        const bool expert = std::string(t->name).find("_exps.weight") != std::string::npos;
        const ggml_tensor * r = real.at(t->name);
        if (!expert) { if (dst) { ggml_backend_tensor_get(r, dst, 0, nb); } return true; }
        std::vector<uint8_t> shard(ggml_nbytes(r)), full;
        ggml_backend_tensor_get(r, shard.data(), 0, shard.size());
        if (!ep_gather_shards(*dp->comm, lay, shard.data(), nb / (size_t) lay.n_expert, &full)) { return false; }
        if (root && dst) { if (full.size() != nb) { return false; } memcpy(dst, full.data(), nb); }
        return true;
    };
    bool ok = true;
    if (root) {
        // the non-expert tensors are only read on rank 0, so the big ones (the PLE table, 41 GB on Qwen4) are streamed in chunks instead of through one buffer of their own size
        ms.chunk_bytes = 256ull << 20;
        if (const char * c = getenv("LLAMA_EXPORT_CHUNK_BYTES")) { ms.chunk_bytes = (size_t) strtoull(c, nullptr, 10); }   // 0 = off (the test's RED control)
        ms.rangeable   = [&](const ggml_tensor * t) { return std::string(t->name).find("_exps.weight") == std::string::npos; };
        ms.read_range  = [&](const ggml_tensor * t, size_t off, void * dst, size_t n) { ggml_backend_tensor_get(real.at(t->name), dst, off, n); return true; };
        ok = ms.save_streamed(path, fetch, &e);
        fprintf(stderr, "export: largest buffer %zu bytes, largest non-expert buffer %zu bytes (chunk %zu)\n", ms.peak_buffer_bytes, ms.peak_ranged_buffer_bytes, ms.chunk_bytes);
    } else {
        for (const ggml_tensor * t : ms.added) { if (!fetch(t, nullptr, ggml_nbytes(t))) { ok = false; e = std::string("cannot gather ") + t->name; break; } }
    }
    return ok ? true : fail(e.empty() ? "export failed" : e);
}

void llama_opt_set_ep(struct llama_context * ctx, bool verify_params) {
    GGML_ASSERT(ctx->get_opt_ctx() && "llama_opt_set_ep: call llama_opt_init first");
    GGML_ASSERT(ctx->get_model().ep && "llama_opt_set_ep: call llama_ep_attach first");
    ep_state * st = const_cast<llama_model &>(ctx->get_model()).ep.get();
    // full-weight training: a TRAINABLE routed-expert stack holds only this rank's experts, and its gradient already contains every EP rank's tokens (the rows were sent here), so it is
    // expert-LOCAL: no all-reduce over the EP group, scaled by 1/world, and the optimizer state stays on the owner (docs/expert-parallel-training.md section 5). Under LoRA the stacks are
    // frozen and nothing is registered.
    st->local_params.clear();
    for (const llama_layer & l : ctx->get_model().layers) {
        for (ggml_tensor * t : { l.ffn_gate_exps, l.ffn_up_exps, l.ffn_down_exps }) {
            if (t && (t->flags & GGML_TENSOR_FLAG_PARAM)) {
                st->add_local_param(t);
            }
        }
    }
    ep_install_optimizer_hooks(st, ctx->get_opt_ctx(), verify_params);
}

int32_t llama_ep_take_rows(struct llama_model * model, int64_t * rows, int32_t n) {
    if (!model->ep) { return 0; }
    const std::vector<int64_t> r = model->ep->take_rows_per_rank();
    for (int32_t i = 0; i < n && i < (int32_t) r.size(); ++i) { rows[i] = r[i]; }
    return (int32_t) std::min<size_t>((size_t) std::max<int32_t>(n, 0), r.size());   // the number of values written
}

void llama_ep_take_pad_stats(struct llama_model * model, int64_t * live, int64_t * processed) {
    *live = 0; *processed = 0;
    if (model->ep) { model->ep->take_pad_stats(live, processed); }
}

void llama_ep_set_block_rows(struct llama_model * model, int32_t block_rows) {
    if (model->ep) { model->ep->block_rows = std::max<int32_t>(0, block_rows); }
}

bool llama_ep_failed(const struct llama_model * model) {
    return model->ep && model->ep->failed.load();
}

bool llama_dp_check_params(struct llama_context * ctx, struct llama_dp * dp, char * why, size_t why_size) {
    if (ctx->zero3_base()) {   // the ranks hold different shards by construction and no full copy is resident: nothing to compare
        if (why && why_size) { snprintf(why, why_size, "base weights are sharded (ZeRO-3): not comparable"); }
        return true;
    }
    std::vector<ggml_tensor *> ts = ctx->opt_trainables();
    if (ctx->get_model().ep) {   // expert parallelism: the local routed-expert shards differ by design (set by llama_opt_set_ep); everything else must be identical
        const auto & lp = ctx->get_model().ep->local_params;
        ts.erase(std::remove_if(ts.begin(), ts.end(), [&](ggml_tensor * t) { return std::find(lp.begin(), lp.end(), t) != lp.end(); }), ts.end());
    }
    std::string w;
    const bool ok = llama_dp_params_identical(dp, ts.data(), (int) ts.size(), &w);
    if (why && why_size) {
        snprintf(why, why_size, "%s", w.c_str());
    }
    return ok;
}

llama_opt_param_snapshot * llama_opt_snapshot_params(struct llama_context * ctx) {
    return ctx->opt_snapshot_params();
}

void llama_opt_restore_params(struct llama_opt_param_snapshot * snap) {
    llama_context::opt_restore_params(snap);
}

void llama_opt_free_snapshot(struct llama_opt_param_snapshot * snap) {
    llama_context::opt_free_snapshot(snap);
}

// The tensors the optimizer trains (flagged PARAM), in the order of the snapshot. Metadata only: no data is read (a ZeRO-3 base-weight run holds no full copy to read).
std::vector<struct ggml_tensor *> llama_context::opt_trainables() {
    std::vector<struct ggml_tensor *> ts;
    auto add = [&](ggml_tensor * t) { if (t && (t->flags & GGML_TENSOR_FLAG_PARAM)) { ts.push_back(t); } };
    llama_model & m = const_cast<llama_model &>(model);
    m.for_each_weight_slot([&](ggml_tensor *& t) { add(t); });
    for (const auto & lora_pair : loras) {
        for (auto & [name, ab] : lora_pair.first->ab_map) { add(ab.a); add(ab.b); }
    }
    return ts;
}

void llama_model_load_cost(const struct llama_model * model, uint64_t * file_bytes_read, uint64_t * resident_bytes, uint64_t * mapped_bytes) {
    if (file_bytes_read) { *file_bytes_read = model ? model->shard_load.file_bytes_read : 0; }
    if (resident_bytes)  { *resident_bytes  = model ? model->shard_load.resident_bytes  : 0; }
    if (mapped_bytes)    { *mapped_bytes    = model ? model->shard_load.mapped_bytes    : 0; }
}

int llama_opt_trainables(struct llama_context * ctx, struct ggml_tensor ** out, int cap) {
    const std::vector<struct ggml_tensor *> ts = ctx->opt_trainables();
    for (int i = 0; i < (int) ts.size() && i < cap; ++i) {
        out[i] = ts[i];
    }
    return (int) ts.size();
}

void llama_opt_set_epoch_start(struct llama_context * ctx, int64_t idata) {
    ctx->opt_epoch_skip = idata;
}

void llama_opt_set_epoch_end(struct llama_context * ctx, int64_t idata) {
    ctx->opt_epoch_end = idata;
}

void llama_opt_epoch(
        struct llama_context    * ctx,
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    ctx->opt_epoch(
        dataset,
        result_train,
        result_eval,
        idata_split,
        callback_train,
        callback_eval);
}
