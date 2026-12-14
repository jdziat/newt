#pragma once

#include "llama.h"

#include <cstdint>

#define LLAMA_MAX_SEQ 256

struct llama_cparams {
    uint32_t n_ctx;           // context size used during inference
    uint32_t n_ctx_seq;       // context for a single sequence
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    int32_t  n_threads;       // number of threads to use for generation
    int32_t  n_threads_batch; // number of threads to use for batch processing

    float rope_freq_base;
    float rope_freq_scale;

    uint32_t n_ctx_orig_yarn;
    // These hyperparameters are not exposed in GGUF, because all
    // existing YaRN models use the same values for them.
    float yarn_ext_factor;
    float yarn_attn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;

    bool embeddings;
    bool causal_attn;
    bool offload_kqv;
    bool flash_attn;
    bool auto_fa;
    bool no_perf;
    bool warmup;
    bool op_offload;
    bool kv_unified;
    bool pipeline_parallel;
    bool gradient_checkpointing;
    bool training;           // set by llama_opt_init (cleared by llama_opt_cleanup): graphs are built for backward (arch deepseek4: the plain, stateless graph)
    // Training only. Attention normally READS K/V back as a fresh view of the KV
    // cache buffer, while cpy_k/cpy_v WRITE them via ggml_set_rows. Those are two
    // disconnected nodes -- the dependency runs through memory, not the graph --
    // so the backward pass has no edge from attention back to k_cur/v_cur, and
    // the K and V projections (and any LoRA on them) receive exactly zero
    // gradient. When this is set, the read is built as a view of the set_rows
    // RESULT instead of the raw cache tensor, which restores the edge and lets
    // SET_ROWS' existing backward carry gradient to the projections. Shapes,
    // strides, offsets and masks are all unchanged -- only graph topology.
    // Left false for inference: it would add a true-but-useless dependency and
    // change nothing numerically.
    bool kv_grad_passthrough = false;
    bool track_expert_usage; // when true, capture MoE expert selection tensors for profiling

    uint32_t n_batch_attn = 0; // batch-parallel attention: number of equal-length windows
                           // processed as independent batches in ne[3] (0 = disabled)

    int32_t skip_ffn_above = -1;  // early-exit: skip FFN at layers above this index
                                   // -1 = disabled (full forward). Attention always runs
                                   // for KV cache validity. Set via llama_set_skip_ffn_above().

    int32_t attn_topk_global = 0; // Phase 0 oracle: top-k for global (non-SWA) attention
                                  // layers. 0 = disabled. When > 0, the global-layer attention
                                  // path forces explicit softmax and masks all but the top-K
                                  // pre-softmax scores per query to -inf before normalization.
    float attn_topk_ratio    = 0.0f; // adaptive top-K: K_eff = max(attn_topk_global, n_kv * ratio)

    uint32_t n_spec_rollback = 0; // llama_context_params::n_spec_rollback
    int32_t  loop_kv_mode    = 0; // llama_context_params::loop_kv_mode (0=NONE, 1=RESIDUAL_2BIT, 2=LOOP_VQ)

    enum llama_pooling_type pooling_type;

    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;
};
