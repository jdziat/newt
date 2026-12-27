#pragma once

#include "llama.h"

#include <cstdint>
#include <vector>

#define LLAMA_MAX_SEQ 256

struct llama_cparams {
    uint32_t n_ctx;           // context size used during inference
    uint32_t n_ctx_seq;       // context for a single sequence
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    uint32_t n_rs_seq;        // number of recurrent-state snapshots per seq for rollback
    bool     rs_replay;       // roll back by replaying kept tokens instead of keeping n_rs_seq snapshots
    int32_t  inkling_max_passes = 0;
    uint32_t n_outputs_max;   // max outputs supported by the context
    uint32_t n_outputs_max_per_seq;
    int32_t  n_threads;       // number of threads to use for generation
    int32_t  n_threads_batch; // number of threads to use for batch processing

    int32_t  nextn_layer_offset = 0;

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
    bool embeddings_nextn;        // also extract the hidden state before the final output norm
    bool embeddings_nextn_masked; // extract for only rows where batch.logits != 0
    bool causal_attn;
    bool offload_kqv;
    bool flash_attn;
    bool auto_fa;
    bool fused_dsv4_hc_pre;
    bool fused_dsv4_hc_comb;
    bool fused_dsv4_hc_post;
    bool auto_fhc;
    bool fused_top_k_mask;   // use fused top-k sparse attention mask
    bool auto_ftkm;
    bool fused_conv_2d_dw;   // use the direct depthwise conv instead of im2col + mul_mat
    bool auto_fcdw;
    bool fused_kv_rows;      // flash attention over K/V row lists (ggml_flash_attn_ext_rows): per-sequence cells of a unified cache, k-pool selections
    bool auto_fkvr;
    bool no_perf;
    bool op_offload;
    bool kv_unified;
    bool kv_quantized;       // quantized K or V cache: the cache may rotate Q/K/V and the attention output
    bool pipeline_parallel;
    bool gradient_checkpointing;
    bool training;           // set by llama_opt_init (cleared by llama_opt_cleanup): graphs are built for backward (arch deepseek4: the plain, stateless graph)
    bool moe_random_routing; // benchmark only: random expert ids in the MoE GEMMs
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
    bool     tp_split_ubatch = false;

    size_t moe_cache_size;
    float  moe_cache_cpu_share;

    std::vector<bool> embeddings_layer_inp; // [n_layer()] extract input embeddings for layer
    bool embeddings_layer_inp_dev;      // write enabled layer inputs to a device buffer instead of host
    bool embeddings_layer_inp_attn;     // extract the input of the layer's attention instead of the layer input
    bool embeddings_layer_inp_hc_gated; // HyperDFlash: reduce hyper-connection streams via inherited hc_head gate instead of unweighted mean
    bool embeddings_nextn_dev;      // write the unmasked h_nextn rows to a device buffer instead of host, see llama_set_embeddings_nextn_dev()

    enum llama_context_type ctx_type;
    enum llama_rope_scaling_type rope_scaling_type;
    enum llama_pooling_type pooling_type;

    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;

    llama_context * ctx_other;

    // context whose h_nextn device buffer holds the state rows of a batch, see llama_set_ctx_state_src()
    llama_context * ctx_state_src;
};
