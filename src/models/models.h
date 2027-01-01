#pragma once

#include "llama-model.h"
#include "llama-graph.h"
#include "llama-model-loader.h"

// note: almost all graphs require at least sqrtf, so include cmath globally
#include <cmath>
#include <functional>
#include <map>
#include <memory>

class llama_memory_hybrid_idx_context;

// ref: https://github.com/ggml-org/llama.cpp/pull/28068
static inline ggml_tensor * build_gdn_l2_norm(ggml_context * ctx, ggml_tensor * x, float eps) {
    const float n = x->ne[0];

    return ggml_scale(ctx, ggml_rms_norm(ctx, x, eps/n), 1.0f/sqrtf(n));
}

//
// base classes
//

struct llm_build_mamba_base : public llm_graph_context {
    llm_build_mamba_base(const llm_graph_params & params);

    virtual ~llm_build_mamba_base() = default;

    ggml_tensor * build_mamba_layer(llm_graph_input_rs * inp, ggml_tensor * cur, const llama_ubatch & ubatch, int il);
    ggml_tensor * build_mamba2_layer(llm_graph_input_rs * inp, ggml_tensor * cur, const llama_ubatch & ubatch, int il) const;

};

struct llm_build_delta_net_base : public llm_graph_context {
    llm_build_delta_net_base(const llm_graph_params & params);

    virtual ~llm_build_delta_net_base() = default;

    // returns pair of output and new state
    std::pair<ggml_tensor *, ggml_tensor *> build_delta_net(
                ggml_tensor * q,
                ggml_tensor * k,
                ggml_tensor * v,
                ggml_tensor * g,
                ggml_tensor * b,
                ggml_tensor * s);

    // read conv state from cache, concat with qkv_mixed, write back (single slot or per-token)
    // qkv_mixed: (qkv_dim, n_seq_tokens, n_seqs); returns conv_input: (kernel_size + n_seq_tokens - 1, channels, n_seqs)
    ggml_tensor * build_conv_state(
            llm_graph_input_rs * inp,
            ggml_tensor *        conv_states_all,
            ggml_tensor *        qkv_mixed,
            int64_t              conv_kernel_size,
            int64_t              conv_channels,
            int                  il);

    ggml_tensor * build_kda_conv1d(
            llm_graph_input_rs * inp,
            ggml_tensor *        conv_states_all,
            ggml_tensor *        conv_states_seq,
            int64_t              qkv,
            ggml_tensor *        x_proj,
            ggml_tensor *        conv_w,
            int64_t              d_conv,
            int64_t              head_dim,
            int64_t              n_heads,
            int64_t              n_seq_tokens,
            int64_t              n_seqs,
            int                  il);

    // run delta-net attention and write the new recurrent state(s) back to ssm_states_all
    // s: (head_v_dim, head_v_dim, num_v_heads, n_seqs); returns output: (head_v_dim, num_v_heads, n_seq_tokens, n_seqs)
    ggml_tensor * build_recurrent_attn(
            llm_graph_input_rs * inp,
            ggml_tensor *        ssm_states_all,
            ggml_tensor *        q,
            ggml_tensor *        k,
            ggml_tensor *        v,
            ggml_tensor *        g,
            ggml_tensor *        b,
            ggml_tensor *        s,
            int                  il);

    // rs_replay variants: replay the kept pending tokens, then keep or commit the new ones [TAG_RECURRENT_REPLAY]
    // x: [channels, n_seq_tokens, n_seqs] new conv inputs; returns [n_conv + n_seq_tokens, channels, n_seqs]
    // a row of conv_states_all can hold several histories [channels, n_conv + n_pend] one after the other (KDA: q, k, v):
    // blk picks one, and hist_rows are the rows of the ubatch cells (build_rs) shared by the blocks, nullptr gathers them
    ggml_tensor * build_conv_state_replay(
            llm_graph_input_rs * inp,
            ggml_tensor *        conv_states_all,
            ggml_tensor *        x,
            int64_t              n_conv,
            int64_t              channels,
            int                  il,
            ggml_tensor *        hist_rows = nullptr,
            int64_t              blk       = 0);

    ggml_tensor * build_recurrent_attn_replay(
            llm_graph_input_rs * inp,
            ggml_tensor *        ssm_states_all,
            ggml_tensor *        q,
            ggml_tensor *        k,
            ggml_tensor *        v,
            ggml_tensor *        g,
            ggml_tensor *        b,
            ggml_tensor *        s,
            int                  il);
};

struct llm_build_lfm_base : public llm_graph_context {
    llm_build_lfm_base(const llm_graph_params & params);

    virtual ~llm_build_lfm_base() = default;

    ggml_tensor * build_lfm_shortconv(const llama_memory_recurrent_context * mctx_recr,
                                      llm_graph_input_rs * inp_recr,
                                      ggml_tensor * cur,
                                      int il);

    // no recurrent state (decision graphs): causal over the ubatch from a zero state
    ggml_tensor * build_lfm_shortconv(ggml_tensor * cur,
                                      int il);

    ggml_tensor * build_lfm_dense_ffn(ggml_tensor * cur,
                                      int il);

    ggml_tensor * build_lfm_moe_ffn(ggml_tensor * cur,
                                    int il);
};

struct llm_build_rwkv6_base : public llm_graph_context {
    llm_build_rwkv6_base(const llm_graph_params & params);

    virtual ~llm_build_rwkv6_base() = default;

    ggml_tensor * build_rwkv6_channel_mix(const llama_layer * layer,
                                          ggml_tensor *       cur,
                                          ggml_tensor *       x_prev,
                                          llm_arch            arch) const;

    ggml_tensor * build_rwkv6_time_mix(llm_graph_input_rs * inp,
                                       ggml_tensor *        cur,
                                       ggml_tensor *        x_prev,
                                       const llama_ubatch & ubatch,
                                       int                  il) const;
};

// Base class for RWKV7-related models
struct llm_build_rwkv7_base : public llm_graph_context {
    llm_build_rwkv7_base(const llm_graph_params & params);

    virtual ~llm_build_rwkv7_base() = default;

    // RWKV7-specific graph building methods
    ggml_tensor * build_rwkv7_channel_mix(const llama_layer * layer,
                                          ggml_tensor *       cur,
                                          ggml_tensor *       x_prev,
                                          llm_arch            arch) const;
    ggml_tensor * build_rwkv7_time_mix(llm_graph_input_rs * inp,
                                       ggml_tensor *        cur,
                                       ggml_tensor *        x_prev,
                                       ggml_tensor *&       first_layer_value,
                                       const llama_ubatch & ubatch,
                                       int                  il) const;
};

//
// models
//

struct llama_model_llama : public llama_model_base {
    llama_model_llama(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    template <bool embed>
    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_llama4 : public llama_model_base {
    llama_model_llama4(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    template <bool iswa>
    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_llama_embed : public llama_model_llama {
    llama_model_llama_embed(const struct llama_model_params & params) : llama_model_llama(params) {}
    // reuse load_arch_hparams and load_arch_tensors from llama_model_llama

    template <bool embed>
    using graph = llama_model_llama::graph<embed>;

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_maincoder : public llama_model_base {
    llama_model_maincoder(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    llama_rope_params get_rope_params(const llama_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_maion_coder : public llama_model_base {
    llama_model_maion_coder(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_talkie : public llama_model_base {
    llama_model_talkie(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_deci : public llama_model_base {
    llama_model_deci(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_baichuan : public llama_model_base {
    llama_model_baichuan(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_falcon : public llama_model_base {
    llama_model_falcon(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_grok : public llama_model_base {
    llama_model_grok(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_starcoder : public llama_model_base {
    llama_model_starcoder(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_refact : public llama_model_base {
    llama_model_refact(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

// Block-sparse landmark attention variant of Gemma-4 ISWA.  Opt-in via
// LLAMA_LANDMARK_ATTN=1 env var.  Replaces dense attention on the
// 10 global-attention layers with block-sparse landmark scoring (mean-of-K
// per 1024-token block → top-k selection → sparse attend).  SWA layers,
// FFN, PLE, norms, residuals, RoPE, KV store are identical to the base.
struct llm_build_gemma4_iswa_landmark : public llm_graph_context {
    const llama_model & model;
    const int64_t n_embd_ple;
    const int32_t landmark_block_size;  // B, default 1024
    const int32_t landmark_top_k;       // default 8

    llm_build_gemma4_iswa_landmark(const llama_model & model, const llm_graph_params & params);

    ggml_tensor * get_per_layer_inputs();
    ggml_tensor * project_per_layer_inputs(ggml_tensor * inputs_embeds, ggml_tensor * inp_per_layer);
};


struct llama_model_bert : public llama_model_base {
    llama_model_bert(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    llama_memory_i * create_memory(const llama_memory_params &, const llama_cparams &) const override { return nullptr; }

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_jina_bert_v2 : public llama_model_base {
    llama_model_jina_bert_v2(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    llama_memory_i * create_memory(const llama_memory_params &, const llama_cparams &) const override { return nullptr; }

    using graph = llama_model_bert::graph;

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_jina_bert_v3 : public llama_model_base {
    llama_model_jina_bert_v3(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    llama_memory_i * create_memory(const llama_memory_params &, const llama_cparams &) const override { return nullptr; }

    using graph = llama_model_bert::graph;

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_nomic_bert : public llama_model_base {
    llama_model_nomic_bert(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    llama_memory_i * create_memory(const llama_memory_params &, const llama_cparams &) const override { return nullptr; }

    using graph = llama_model_bert::graph;

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_nomic_bert_moe : public llama_model_base {
    llama_model_nomic_bert_moe(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    llama_memory_i * create_memory(const llama_memory_params &, const llama_cparams &) const override { return nullptr; }

    using graph = llama_model_bert::graph;

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_modern_bert : public llama_model_base {
    llama_model_modern_bert(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    llama_memory_i * create_memory(const llama_memory_params &, const llama_cparams &) const override { return nullptr; }

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);

        ggml_tensor * build_decision_head(
                ggml_tensor * inp,
                llm_graph_input_attn_no_cache * inp_attn,
                ggml_tensor * inp_out_ids);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_neo_bert : public llama_model_base {
    llama_model_neo_bert(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    llama_memory_i * create_memory(const llama_memory_params &, const llama_cparams &) const override { return nullptr; }

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_eurobert : public llama_model_base {
    llama_model_eurobert(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    llama_memory_i * create_memory(const llama_memory_params &, const llama_cparams &) const override { return nullptr; }

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_bloom : public llama_model_base {
    llama_model_bloom(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

// Quant-only stub for mmproj GGUFs
// none of these are ever called, they only exist to satisfy the llama_model_base interface
struct llama_model_clip : public llama_model_base {
    llama_model_clip(const struct llama_model_params & params) : llama_model_base(params) {}

    [[noreturn]]
    void load_arch_hparams(llama_model_loader & ml) override;

    [[noreturn]]
    void load_arch_tensors(llama_model_loader & ml) override;

    [[noreturn]]
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_mpt : public llama_model_base {
    llama_model_mpt(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_stablelm : public llama_model_base {
    llama_model_stablelm(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_mellum : public llama_model_base {
    llama_model_mellum(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    template <bool iswa>
    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    template <bool iswa>
    struct graph_mtp : public llm_graph_context {
        graph_mtp(const llm_graph_params & params);
    };

    llama_rope_params get_rope_params(const llama_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_nanbeige : public llama_model_base {
    llama_model_nanbeige(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 32; }

    int  n_loops = 1;
    int  n_layer_phys = 0;
    bool skip_loop_final_norm = false;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_qwen : public llama_model_base {
    llama_model_qwen(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_qwen2 : public llama_model_base {
    llama_model_qwen2(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_dream : public llama_model_base {
    llama_model_dream(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    llama_memory_i * create_memory(const llama_memory_params &, const llama_cparams &) const override { return nullptr; }

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_llada : public llama_model_base {
    llama_model_llada(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    llama_memory_i * create_memory(const llama_memory_params &, const llama_cparams &) const override { return nullptr; }

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    llama_rope_params get_rope_params(const llama_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_llada_moe : public llama_model_base {
    llama_model_llada_moe(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    llama_memory_i * create_memory(const llama_memory_params &, const llama_cparams &) const override { return nullptr; }

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_rnd1 : public llama_model_base {
    llama_model_rnd1(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    llama_memory_i * create_memory(const llama_memory_params &, const llama_cparams &) const override { return nullptr; }

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_qwen2vl : public llama_model_base {
    llama_model_qwen2vl(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_qwen2moe : public llama_model_base {
    llama_model_qwen2moe(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_sensenova_u1 : public llama_model_base {
    llama_model_sensenova_u1(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    float rope_freq_base_spatial = 10000.0f;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_qwen3 : public llama_model_base {
    llama_model_qwen3(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    protected:
        // the helpers alone, a derived graph builds its own body
        struct no_build {};
        graph(const llm_graph_params & params, no_build) : llm_graph_context(params) {}

        // the layers and the final norm: [n_embd, n_outputs]
        ggml_tensor * build_backbone();
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_aion : public llama_model_qwen3 {
    llama_model_aion(const llama_model_params & params) : llama_model_qwen3(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    llama_rope_params get_rope_params(const llama_cparams & cparams, int il) const override;
};

// Qwen3 with the decision head of vllm-sr Decision 2.0: one score per option
struct llama_model_vllm_decision2 : public llama_model_qwen3 {
    llama_model_vllm_decision2(const struct llama_model_params & params) : llama_model_qwen3(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    ggml_tensor * option_norm     = nullptr;
    ggml_tensor * option_norm_b   = nullptr;
    ggml_tensor * query_norm      = nullptr;
    ggml_tensor * query_norm_b    = nullptr;
    ggml_tensor * key             = nullptr;
    ggml_tensor * query           = nullptr;
    ggml_tensor * option_mlp      = nullptr;
    ggml_tensor * option_mlp_b    = nullptr;
    ggml_tensor * query_mlp       = nullptr;
    ggml_tensor * scorer_out      = nullptr;

    class input_decision;

    struct graph : public llama_model_qwen3::graph {
        graph(const llm_graph_params & params);
    private:
        // hidden: [n_embd, n_outputs], returns one score per option: [1, n_options]
        ggml_tensor * build_head(ggml_tensor * hidden, input_decision * inp);

        const llama_model_vllm_decision2 & model;
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_qwen3moe : public llama_model_base {
    llama_model_qwen3moe(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_flint : public llama_model_base {
    llama_model_flint(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    llama_rope_params get_rope_params(const llama_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_qwen3vl : public llama_model_base {
    llama_model_qwen3vl(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_qwen3vlmoe : public llama_model_base {
    llama_model_qwen3vlmoe(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    // if false, the derived model does not use the LM head and builds its own output
    virtual bool has_lm_head() const { return true; }
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_qwen3tts : public llama_model_qwen3vl {
    llama_model_qwen3tts(const struct llama_model_params & params) : llama_model_qwen3vl(params) {}
};

struct llama_model_phi2 : public llama_model_base {
    llama_model_phi2(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_phi3 : public llama_model_base {
    llama_model_phi3(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    template <bool iswa>
    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_phimoe : public llama_model_base {
    llama_model_phimoe(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    template <bool iswa>
    using graph = llama_model_phi3::graph<iswa>;

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_plamo : public llama_model_base {
    llama_model_plamo(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_plamo2 : public llama_model_base {
    llama_model_plamo2(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_build_mamba_base {
        graph(const llm_graph_params & params);
        private:
            ggml_tensor * build_plamo2_mamba_layer(llm_graph_input_rs * inp, ggml_tensor * cur, const llama_ubatch & ubatch, int il);
            ggml_tensor * build_plamo2_attn_layer(llm_graph_input_attn_kv * inp, ggml_tensor * inp_pos, ggml_tensor * cur,
                                                    int il);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_plamo3 : public llama_model_base {
    llama_model_plamo3(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    template <bool iswa>
    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_gpt2 : public llama_model_base {
    llama_model_gpt2(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_pockettts : public llama_model_base {
    llama_model_pockettts(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_moshi : public llama_model_base {
    llama_model_moshi(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    llama_memory_i * create_memory(const llama_memory_params & params, const llama_cparams & cparams) const override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_kokoro : public llama_model_base {
    llama_model_kokoro(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    llama_memory_i * create_memory(const llama_memory_params &, const llama_cparams &) const override { return nullptr; }

    // token + position embeddings are narrower than n_embd, then projected up
    ggml_tensor * tok_embd_proj   = nullptr;
    ggml_tensor * tok_embd_proj_b = nullptr;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_tiny_voca : public llama_model_base {
    llama_model_tiny_voca(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    llama_memory_i * create_memory(const llama_memory_params &, const llama_cparams &) const override { return nullptr; }

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_zonos3 : public llama_model_base {
    llama_model_zonos3(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 32; }
    memory_layers get_memory_layers(const llama_memory_params &, const llama_cparams &) const override { return get_memory_layers_trunk(); }

    struct graph : public llm_build_delta_net_base {
        graph(const llm_graph_params & params);
    private:
        // Full AttnRes bank: embedding + every sublayer output so far, [n_embd, n_src, n_tokens]
        ggml_tensor * bank = nullptr;

        void          attn_res_push(ggml_tensor * cur);
        ggml_tensor * attn_res_route(ggml_tensor * query, int il);

        ggml_tensor * build_layer_attn(llm_graph_input_attn_kv * inp, ggml_tensor * cur, ggml_tensor * inp_pos, int il);
        ggml_tensor * build_layer_gdn(llm_graph_input_rs * inp, ggml_tensor * cur, int il);
        ggml_tensor * build_layer_ffn(ggml_tensor * cur, int il);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_codeshell : public llama_model_base {
    llama_model_codeshell(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_orion : public llama_model_base {
    llama_model_orion(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_internlm2 : public llama_model_base {
    llama_model_internlm2(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_minicpm3 : public llama_model_base {
    llama_model_minicpm3(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_gemma : public llama_model_base {
    llama_model_gemma(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_gemma2 : public llama_model_base {
    llama_model_gemma2(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_gemma3 : public llama_model_base {
    llama_model_gemma3(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    template <bool iswa>
    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_gemma3n : public llama_model_base {
    llama_model_gemma3n(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    memory_layers get_memory_layers(const llama_memory_params & params, const llama_cparams & cparams) const override;

    struct graph : public llm_graph_context {
        const int64_t n_embd_head;
        const int64_t n_embd_altup;
        const int64_t n_altup;
        const int     i_altup_act;
        const int     n_layer_sparsity = 10; // number of layers using activation sparsity
        const float   f_sparsity_std_mul = 1.6448533535003662f; // std_multiplier = normal_dist.icdf(0.95)

        graph(const llm_graph_params & params);
        ggml_tensor * calc_magnitude(ggml_tensor * x);

        // TODO: refactor in common "per-layer" functionality [TAG_PER_LAYER]
        ggml_tensor * build_inp_per_layer();
        ggml_tensor * project_per_layer_inputs(ggml_tensor * inp_batch, ggml_tensor * inp_per_layer);

        ggml_tensor * gaussian_topk(ggml_tensor * x);
        ggml_tensor * altup_compute_router_modalities(ggml_tensor * x, int il);
        ggml_tensor * altup_predict(ggml_tensor * cur, int il);
        ggml_tensor * laurel(ggml_tensor * cur, int il);
        ggml_tensor * altup_correct(ggml_tensor * predictions, ggml_tensor * activated, int il);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_gemma4 : public llama_model_base {
    llama_model_gemma4(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    memory_layers get_memory_layers(const llama_memory_params & params, const llama_cparams & cparams) const override;

    struct graph : public llm_graph_context {
        const int64_t n_embd_per_layer;

        graph(const llm_graph_params & params);

        // TODO: refactor in common "per-layer" functionality [TAG_PER_LAYER]
        ggml_tensor * build_inp_per_layer();
        ggml_tensor * project_per_layer_inputs(ggml_tensor * inp_batch, ggml_tensor * inp_per_layer);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_gemma4_assistant : public llama_model_base {
    llama_model_gemma4_assistant(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    memory_layers get_memory_layers(const llama_memory_params & params, const llama_cparams & cparams) const override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_gemma_embedding : public llama_model_base {
    llama_model_gemma_embedding(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    llama_memory_i * create_memory(const llama_memory_params &, const llama_cparams &) const override { return nullptr; }

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_gemma_embedding2 : public llama_model_base {
    llama_model_gemma_embedding2(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    llama_memory_i * create_memory(const llama_memory_params &, const llama_cparams &) const override { return nullptr; }

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);

        ggml_tensor * build_inp_per_layer(ggml_tensor * inpL);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_starcoder2 : public llama_model_base {
    llama_model_starcoder2(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_mamba : public llama_model_base {
    llama_model_mamba(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_build_mamba_base {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_mamba2 : public llama_model_base {
    llama_model_mamba2(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    using graph = llama_model_mamba::graph;

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_maple : public llama_model_base {
    llama_model_maple(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_jamba : public llama_model_base {
    llama_model_jamba(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_build_mamba_base {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_xverse : public llama_model_base {
    llama_model_xverse(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_command_r : public llama_model_base {
    llama_model_command_r(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_cohere2 : public llama_model_base {
    llama_model_cohere2(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    llama_rope_params get_rope_params(const llama_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_cohere2moe : public llama_model_base {
    llama_model_cohere2moe(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    struct graph_mtp : public llm_graph_context {
        graph_mtp(const llm_graph_params & params);
    };

    llama_rope_params get_rope_params(const llama_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_dbrx : public llama_model_base {
    llama_model_dbrx(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_olmo : public llama_model_base {
    llama_model_olmo(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_olmo2 : public llama_model_base {
    llama_model_olmo2(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    float get_yarn_attn_factor(const llama_cparams & cparams) const override;

    template <bool iswa>
    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    llama_rope_params get_rope_params(const llama_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_olmoe : public llama_model_base {
    llama_model_olmoe(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_muse_spark : public llama_model_base {
    llama_model_muse_spark(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_muse_glimmer : public llama_model_base {
    llama_model_muse_glimmer(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_openelm : public llama_model_base {
    llama_model_openelm(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_gptneox : public llama_model_base {
    llama_model_gptneox(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_arctic : public llama_model_base {
    llama_model_arctic(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_deepseek : public llama_model_base {
    llama_model_deepseek(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_deepseek2 : public llama_model_base {
    llama_model_deepseek2(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    float get_yarn_attn_factor(const llama_cparams & cparams) const override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    struct graph_mtp : public llm_graph_context {
        graph_mtp(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_deepseek32 : public llama_model_base {
    llama_model_deepseek32(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    bool lid_k_hdmd() const override { return true; }
    llama_memory_i * create_memory(const llama_memory_params & params, const llama_cparams & cparams) const override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    struct graph_mtp : public llm_graph_context {
        graph_mtp(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_dots3note : public llama_model_base {
    llama_model_dots3note(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    bool lid_k_hdmd() const override { return true; }
    llama_memory_i * create_memory(const llama_memory_params & params, const llama_cparams & cparams) const override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    llama_rope_params get_rope_params(const llama_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

// YaRN attention factor that cancels ggml's rope mscale (the DeepSeek-V4 reference applies none)
static inline float dsv4_rope_attn_factor(float freq_scale, float ext_factor) {
    if (ext_factor == 0.0f) {
        return 1.0f;
    }

    return 1.0f / (1.0f + 0.1f*logf(1.0f/freq_scale));
}

struct llama_model_deepseek4 : public llama_model_base {
    llama_model_deepseek4(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 32; }
    bool lid_k_hdmd() const override { return true; }
    llama_memory_i * create_memory(const llama_memory_params & params, const llama_cparams & cparams) const override;

    bool is_newt_format = false;

    struct graph : public llm_graph_context {
        struct no_build {};
        graph(const llm_graph_params & params, no_build) : llm_graph_context(params) {}
        graph(const llm_graph_params & params);

        // collapse the hc streams with per-stream weights
        ggml_tensor * build_hc_pre(
                ggml_tensor * x,
                ggml_tensor * weights,
                int il) const;

        // mean over the hyper-connection streams: [n_embd, hc, n_tokens] -> [n_embd, n_tokens]
        ggml_tensor * build_hc_mean(ggml_tensor * x) const;

        // all outputs of the hc mix builders:
        //   build_hc_pre   - cur is the collapsed input, post / comb feed build_hc_post
        //   build_hc_mixes - pre is the pre weights, post / comb feed build_hc_post
        struct hc_pre {
            ggml_tensor * cur;
            ggml_tensor * post;
            ggml_tensor * comb;
        };

        struct hc_mixes {
            ggml_tensor * pre;
            ggml_tensor * post;
            ggml_tensor * comb;
        };

        hc_pre build_hc_pre(
                ggml_tensor * x,
                ggml_tensor * hc_fn,
                ggml_tensor * hc_scale,
                ggml_tensor * hc_base,
                int il) const;

        hc_mixes build_hc_mixes(
                ggml_tensor * x,
                ggml_tensor * hc_fn,
                ggml_tensor * hc_scale,
                ggml_tensor * hc_base,
                int il) const;

        ggml_tensor * build_hc_post(
                ggml_tensor * x,
                ggml_tensor * residual,
                ggml_tensor * post,
                ggml_tensor * comb,
                int il) const;

        ggml_tensor * build_hc_sinkhorn(
                ggml_tensor * comb,
                int il) const;

        ggml_tensor * build_hc_head(
                ggml_tensor * x,
                ggml_tensor * hc_fn,
                ggml_tensor * hc_scale,
                ggml_tensor * hc_base) const;

        ggml_tensor * build_attention(
                llm_graph_input_dsv4 * inp_dsv4,
                ggml_tensor * cur,
                ggml_tensor * inp_pos,
                int il) const;

        ggml_tensor * build_attention(
                llm_graph_input_attn_k_iswa * inp_mtp,
                ggml_tensor * cur,
                ggml_tensor * inp_pos,
                int il) const;

        ggml_tensor * build_attention_impl(
                llm_graph_input_dsv4 * inp_dsv4,
                llm_graph_input_attn_k_iswa * inp_mtp,
                ggml_tensor * cur,
                ggml_tensor * inp_pos,
                int il) const;

        ggml_tensor * build_hca_compressed_kv_from_state(
                ggml_tensor * kv_state,
                ggml_tensor * score_state,
                ggml_tensor * state_read_idxs,
                ggml_tensor * comp_pos,
                ggml_tensor * norm,
                int64_t n_embd_head,
                const char * name,
                int il) const;

        ggml_tensor * build_overlap_compressed_kv_from_state(
                ggml_tensor * kv_state,
                ggml_tensor * score_state,
                ggml_tensor * state_read_idxs,
                ggml_tensor * comp_pos,
                ggml_tensor * norm,
                int64_t ratio,
                int64_t n_embd_head,
                const char * name,
                int il) const;

        ggml_tensor * build_lid_top_k(
                llm_graph_input_dsv4 * inp_dsv4,
                ggml_tensor * qr,
                ggml_tensor * cur,
                ggml_tensor * inp_pos,
                int il) const;

        ggml_tensor * build_top_k_mask(
                ggml_tensor * kq_mask,
                ggml_tensor * top_k,
                const char * name,
                int il) const;

        ggml_tensor * build_csa_lid_attention(
                llm_graph_input_dsv4 * inp_dsv4,
                llm_graph_input_dsv4_raw * inp_attn,
                ggml_tensor * q,
                ggml_tensor * kv,
                ggml_tensor * qr,
                ggml_tensor * cur,
                ggml_tensor * inp_pos,
                ggml_tensor * sinks,
                float kq_scale,
                int il) const;

        ggml_tensor * build_hca_attention(
                llm_graph_input_dsv4 * inp_dsv4,
                llm_graph_input_dsv4_raw * inp_attn,
                ggml_tensor * q,
                ggml_tensor * kv,
                ggml_tensor * sinks,
                float kq_scale,
                int il) const;

        ggml_tensor * build_raw_attention(
                llm_graph_input_dsv4_raw * inp_attn,
                ggml_tensor * q,
                ggml_tensor * kv,
                ggml_tensor * sinks,
                float kq_scale,
                int il) const;

    };

    struct graph_mtp : public graph {
        graph_mtp(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct llama_model_xing4_0 : public llama_model_base {
    llama_model_xing4_0(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 32; }

    struct graph : public llm_graph_context {
        graph(const llama_model & model, const llm_graph_params & params);

        ggml_tensor * build_hc_pre(
                ggml_tensor * x,
                ggml_tensor * hc_fn,
                ggml_tensor * hc_scale,
                ggml_tensor * hc_base,
                ggml_tensor ** post,
                ggml_tensor ** comb,
                int il) const;

        ggml_tensor * build_hc_pre(
                ggml_tensor * x,
                ggml_tensor * weights,
                int il) const;

        ggml_tensor * build_hc_sinkhorn(
                ggml_tensor * comb,
                int il) const;

        ggml_tensor * build_hc_post(
                ggml_tensor * x,
                ggml_tensor * residual,
                ggml_tensor * post,
                ggml_tensor * comb,
                int il) const;
    };

    struct graph_mtp : public llm_graph_context {
        graph_mtp(const llama_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct llama_model_deepseek41 : public llama_model_deepseek4 {
    llama_model_deepseek41(const struct llama_model_params & params) : llama_model_deepseek4(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    bool lid_k_hdmd() const override { return false; }

    // Engram: the hash constants are hparams.ple_* (one module per Engram layer), hashed on the host (ggml has no int64 mul/xor/mod)
    int engram_index(int il) const;

    void engram_hash(int e, const llama_ubatch & ubatch, const std::vector<llama_token> & prev, std::vector<int32_t> & out) const;

    struct graph : public llama_model_deepseek4::graph {
        graph(const llm_graph_params & params);
        // helpers only (no graph built): base of graph_dsv41
        graph(const llm_graph_params & params, no_build) : llama_model_deepseek4::graph(params, no_build{}) {}

        ggml_tensor * build_engram(
                const llama_model_deepseek41 & model,
                ggml_tensor * x,
                ggml_tensor * rows,
                ggml_tensor * keep,
                int il) const;

        ggml_tensor * build_attention41(
                const llama_model_deepseek41 & model,
                llm_graph_input_dsv4 * inp_dsv4,
                ggml_tensor * cur,
                ggml_tensor * inp_pos,
                ggml_tensor * cand_pin,
                int il);

        std::vector<ggml_tensor *> topk_of; // top-k of each index source layer
        std::vector<ggml_tensor *> comp_row_of; // [n_layer] new compressed rows of each kv source (for mirrors)
        ggml_tensor * cand_sel    = nullptr; // candidate blocks of the candidate source layer
        int64_t       cand_n_comp = 0;       // compressed rows the candidate source scored

        // sparse path (LLAMA_DSV41_SPARSE=0 disables): fused indexer, FA bounded to window + top-k, decode gather
        bool sparse = true;
        // gather path, shared by layers with the same top-k: selected K rows per (storage layer, top-k source),
        // the sorted top-k and the mask per top-k source (one input copy per split)
        std::map<std::pair<int32_t, int32_t>, ggml_tensor *> gather_k_of;
        std::map<int32_t, ggml_tensor *> gather_sel_of;
        std::map<int32_t, ggml_tensor *> gather_mask_of;
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_deepseek2ocr : public llama_model_base {
    llama_model_deepseek2ocr(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    using graph = llama_model_deepseek2::graph;

    llama_rope_params get_rope_params(const llama_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_glm_dsa : public llama_model_base {
    llama_model_glm_dsa(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    bool lid_k_hdmd() const override { return true; }
    llama_memory_i * create_memory(const llama_memory_params & params, const llama_cparams & cparams) const override;

    bool is_newt_kda_dsa = false;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    struct graph_mtp : public llm_graph_context {
        graph_mtp(const llm_graph_params & params);
    };

    struct graph_newt : public llm_graph_context {
        graph_newt(const llama_model & model, const llm_graph_params & params);
    };

    llama_rope_params get_rope_params_indexer(const llama_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_eagle3 : public llama_model_base {
    llama_model_eagle3(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    template <bool is_enc>
    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);

        ggml_tensor * build_inp_embd_enc() const;
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_dflash : public llama_model_base {
    llama_model_dflash(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override;
    llama_memory_i * create_memory(const llama_memory_params & params, const llama_cparams & cparams) const override;

    enum variant_type {
        VARIANT_DFLASH,
        VARIANT_DFLASH2,
        VARIANT_DSPARK,
        VARIANT_LILICORR,
    };

    enum backbone_type {
        BACKBONE_BASE,
        BACKBONE_DSV4,
        BACKBONE_DSV41,
        BACKBONE_MISTRAL_LARGE4,
    };

    variant_type  variant  = VARIANT_DFLASH;
    backbone_type backbone = BACKBONE_BASE;

    void load_hparams_lilicorr(llama_model_loader & ml);
    void load_hparams_dsv4(llama_model_loader & ml);
    void load_hparams_mistral_large4(llama_model_loader & ml);
    void load_tensors_dflash2();
    void load_tensors_dflash2_conv();
    void load_tensors_dspark(int64_t n_vocab_draft);
    void load_tensors_lilicorr();
    void load_tensors_layers_base();
    void load_tensors_layers_dsv4();
    void load_tensors_layers_mistral_large4();

    template <bool is_enc>
    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);

        ggml_tensor * build_inp_embd_enc() const;
    };

    // inputs and stages shared by the decoder graphs of the heads
    struct graph_base : public llm_graph_context {
        int64_t n_embd_head;
        bool    use_iswa;
        int     sections[4];

        ggml_tensor * inp_pos;

        llm_graph_input_attn_kv      * inp_attn      = nullptr;
        llm_graph_input_attn_kv_iswa * inp_attn_iswa = nullptr;

        graph_base(const llm_graph_params & params);

        ggml_tensor * build_inject();
        void          build_inject_ctx_mix();
        void          store_inject_kv(ggml_tensor * Kcur, ggml_tensor * Vcur, int il);
        ggml_tensor * build_inp_tokens();
        ggml_tensor * build_layers(ggml_tensor * inp_tokens);
        ggml_tensor * build_logits(ggml_tensor * cur, bool scatter_d2t = true);
        ggml_tensor * build_rope(ggml_tensor * cur, ggml_tensor * pos, int il);
    };

    struct graph_dflash : public graph_base {
        graph_dflash(const llm_graph_params & params);
    };

    struct graph_dflash2 : public graph_base {
        graph_dflash2(const llm_graph_params & params);
    };

    struct graph_dspark : public graph_base {
        graph_dspark(const llm_graph_params & params);
    };

    struct graph_lilicorr : public graph_base {
        graph_lilicorr(const llm_graph_params & params);
    };

    struct graph_dsv4 : public llama_model_deepseek4::graph {
        graph_dsv4(const llm_graph_params & params);
    };

    // DeepSeek-V4.1 DSpark: single-pass mHC (lagged pre-mix, no hc_head), no per-head q norm
    struct graph_dsv41 : public llama_model_deepseek41::graph {
        graph_dsv41(const llm_graph_params & params);
    };

    // Mistral Large 4 DSpark: dense MLA stages, non-causal, rnn markov head
    struct graph_mistral_large4 : public llm_graph_context {
        graph_mistral_large4(const llm_graph_params & params);
    };

    // graph helpers shared by the backbones
    static ggml_tensor * build_inject_inp(llm_graph_context & g, const llama_model & model);
    static ggml_tensor * get_tok_embd(const llm_graph_context & g, const llama_model & model);
    static ggml_tensor * get_lm_head(const llm_graph_context & g, const llama_model & model);

    // DFlash2 local conv, run by the base layers of DFlash2 and LiliCorr drafts
    static ggml_tensor * build_dflash2_conv(llm_graph_context & g, ggml_tensor * hidden, ggml_tensor * dynamic, ggml_tensor * base, int side);

    // DSpark block input from mask_embd, run by the base layers and the Mistral Large 4 graph
    static ggml_tensor * build_dspark_inp_block(const llm_graph_context & g, const llama_model & model, ggml_tensor * inp_tokens);

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_nemochonk : public llama_model_base {
    using llama_model_base::llama_model_base;
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    memory_layers get_memory_layers(const llama_memory_params & params, const llama_cparams & cparams) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;

    struct graph : public llm_build_delta_net_base {
        graph(const llm_graph_params & params);
        ggml_tensor * build_trunk(llm_graph_input_mem_hybrid * inp);
        ggml_tensor * build_mtp(llm_graph_input_mem_hybrid * inp);
        ggml_tensor * build_mqa(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il);
        ggml_tensor * build_moe(ggml_tensor * x, ggml_tensor * routed, int il);
        ggml_tensor * build_indexer_mask(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il);
        ggml_tensor * build_gdp(llm_graph_input_rs * inp, ggml_tensor * x, int il);
    };
};

struct llama_model_mistral_large4 : public llama_model_base {
    llama_model_mistral_large4(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    bool lid_k_hdmd() const override { return true; }
    llama_memory_i * create_memory(const llama_memory_params & params, const llama_cparams & cparams) const override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    llama_rope_params get_rope_params_indexer(const llama_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_mistral4 : public llama_model_deepseek2 {
    llama_model_mistral4(const struct llama_model_params & params) : llama_model_deepseek2(params) {}
    // reuse load_arch_hparams and load_arch_tensors from llama_model_deepseek2

    using graph = llama_model_deepseek2::graph;

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_chatglm : public llama_model_base {
    llama_model_chatglm(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_glm4 : public llama_model_base {
    llama_model_glm4(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_glm4_moe : public llama_model_base {
    llama_model_glm4_moe(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    struct graph_mtp : public llm_graph_context {
        graph_mtp(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_bitnet : public llama_model_base {
    llama_model_bitnet(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_t5 : public llama_model_base {
    llama_model_t5(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    template <bool is_enc>
    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_t5encoder : public llama_model_base {
    llama_model_t5encoder(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    using graph = llama_model_t5::graph<true>;

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_cohere_asr_v2 : public llama_model_base {
    llama_model_cohere_asr_v2(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    template <bool is_enc>
    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_jais : public llama_model_base {
    llama_model_jais(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_jais2 : public llama_model_base {
    llama_model_jais2(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_nemotron : public llama_model_base {
    llama_model_nemotron(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_nemotron_h : public llama_model_base {
    llama_model_nemotron_h(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    memory_layers get_memory_layers(const llama_memory_params & params, const llama_cparams & cparams) const override;

    struct graph : public llm_build_mamba_base {
        graph(const llm_graph_params & params);
        ggml_tensor * build_ffn_layer(ggml_tensor * cur, int il);
        ggml_tensor * build_attention_layer(ggml_tensor * cur, llm_graph_input_attn_kv * inp_attn,
            int64_t n_embd_head, int il);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_nemotron_h_moe : public llama_model_nemotron_h {
    llama_model_nemotron_h_moe(const struct llama_model_params & params) : llama_model_nemotron_h(params) {}
    // reuse load_arch_hparams and load_arch_tensors from llama_model_nemotron_h
    llama_memory_i * create_memory(const llama_memory_params & params, const llama_cparams & cparams) const override;

    using graph = llama_model_nemotron_h::graph;

    struct graph_mtp : public llm_graph_context {
        graph_mtp(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_metis16 : public llama_model_base {
    llama_model_metis16(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 32; }

    uint32_t n_pass       = 1;
    uint32_t n_stream     = 1;
    uint32_t n_mem        = 0;
    uint32_t n_route      = 0;
    uint32_t n_layer_phys = 0;
    float    cont_limit   = 0.0f;

    struct graph : public llm_build_mamba_base {
        graph(const llm_graph_params & params);

        // memory bank of the current forward: keys [n_mem, n_entry, n_tokens], values [n_entry, n_mem, n_tokens]
        ggml_tensor * bank_k  = nullptr;
        ggml_tensor * bank_vt = nullptr;

        ggml_tensor * stream_mean(ggml_tensor * x) const;
        ggml_tensor * hc_read(ggml_tensor * x, ggml_tensor * mix, ggml_tensor * read, ggml_tensor * norm, int p, ggml_tensor ** mixed, int il) const;
        ggml_tensor * hc_write(ggml_tensor * mixed, ggml_tensor * write, ggml_tensor * update, int p) const;
        ggml_tensor * mem_read(const llama_model_metis16 & model, ggml_tensor ** x) const;
        void          mem_write(const llama_model_metis16 & model, ggml_tensor * x, ggml_tensor * summary,
                                ggml_tensor * entropy, ggml_tensor * confidence, ggml_tensor * cont, int entry);
        ggml_tensor * route_features(const llama_model_metis16 & model, ggml_tensor * state, ggml_tensor * summary,
                                     ggml_tensor * diff, ggml_tensor * history) const;
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_exaone : public llama_model_base {
    llama_model_exaone(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_exaone4 : public llama_model_base {
    llama_model_exaone4(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    template <bool iswa>
    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    llama_rope_params get_rope_params(const llama_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_exaone_moe : public llama_model_base {
    llama_model_exaone_moe(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    llama_rope_params get_rope_params(const llama_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_rwkv6 : public llama_model_base {
    llama_model_rwkv6(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_build_rwkv6_base {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_rwkv6qwen2 : public llama_model_base {
    llama_model_rwkv6qwen2(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_build_rwkv6_base {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_rwkv7 : public llama_model_base {
    llama_model_rwkv7(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_build_rwkv7_base {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_arwkv7 : public llama_model_base {
    llama_model_arwkv7(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_build_rwkv7_base {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_granite : public llama_model_base {
    llama_model_granite(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);

    private:
        ggml_tensor * build_attention_layer(
                  ggml_tensor             * cur,
                  ggml_tensor             * inp_pos,
                  llm_graph_input_attn_kv * inp_attn,
            const int64_t                 n_embd_head,
            const int                     il);

        ggml_tensor * build_layer_ffn(
                  ggml_tensor       * cur,
                  ggml_tensor       * inpSA,
            const int                 il);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_granite_moe : public llama_model_base {
    llama_model_granite_moe(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    using graph = llama_model_granite::graph;

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_granite_switch : public llama_model_base {
    llama_model_granite_switch(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    uint32_t n_adapters    = 0;
    uint32_t max_lora_rank = 0;
    float    router_gain   = 15.0f;

    std::unordered_map<llama_token, int32_t>     adapter_token_to_slot;
    std::unordered_map<llama_token, llama_token> adapter_token_to_substitute;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);

    private:
        ggml_tensor * build_switched_lora_delta(
                  ggml_tensor * lora_a,
                  ggml_tensor * lora_b,
                  ggml_tensor * cur,
                  ggml_tensor * ids);

        ggml_tensor * build_switched_lora_mm(
                  ggml_tensor * w,
                  ggml_tensor * lora_a,
                  ggml_tensor * lora_b,
                  ggml_tensor * cur,
                  ggml_tensor * ids);

        ggml_tensor * build_attention_layer(
                  ggml_tensor             * cur,
                  ggml_tensor             * inp_pos,
                  ggml_tensor             * adapter_ids,
                  llm_graph_input_attn_kv * inp_attn,
            const int64_t                 n_embd_head,
            const int                     il);

        ggml_tensor * build_layer_ffn(
                  ggml_tensor       * cur,
                  ggml_tensor       * inpSA,
                  ggml_tensor       * adapter_ids,
            const int                 il);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_minicpm : public llama_model_base {
    llama_model_minicpm(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    using graph = llama_model_granite::graph;

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_granite_hybrid : public llama_model_base {
    llama_model_granite_hybrid(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_build_mamba_base {
        graph(const llm_graph_params & params);
        ggml_tensor * build_layer_ffn(ggml_tensor * cur, ggml_tensor * inpSA, const int il);
        ggml_tensor * build_attention_layer(ggml_tensor * cur, ggml_tensor * inp_pos, llm_graph_input_attn_kv * inp_attn,
            const int64_t n_embd_head, const int il);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_granite_swa : public llama_model_base {
    llama_model_granite_swa(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);

    private:
        ggml_tensor * build_attention_layer(
                  ggml_tensor                  * cur,
                  ggml_tensor                  * inp_pos,
                  llm_graph_input_attn_kv_iswa * inp_attn,
            const int64_t                        n_embd_head,
            const int                            il);

        ggml_tensor * build_layer_ffn(
                  ggml_tensor * cur,
                  ggml_tensor * inpSA,
            const int           il);
    };

    llama_rope_params get_rope_params(const llama_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_chameleon : public llama_model_base {
    llama_model_chameleon(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_wavtokenizer_dec : public llama_model_base {
    llama_model_wavtokenizer_dec(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    llama_memory_i * create_memory(const llama_memory_params &, const llama_cparams &) const override { return nullptr; }

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_plm : public llama_model_base {
    llama_model_plm(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_limite : public llama_model_base {
    llama_model_limite(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    llama_rope_params get_rope_params(const llama_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_hrm_text : public llama_model_base {
    llama_model_hrm_text(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 64; }

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);

        ggml_tensor * build_stack(
                llm_graph_input_attn_kv * inp_attn,
                        ggml_tensor * inp_pos,
                        ggml_tensor * cur,
                                int   slot_base) const;
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_bailingmoe : public llama_model_base {
    llama_model_bailingmoe(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_bailingmoe2 : public llama_model_base {
    llama_model_bailingmoe2(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_bailingmoe3 : public llama_model_base {
    llama_model_bailingmoe3(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 32; }
    llama_memory_i * create_memory(const llama_memory_params & params, const llama_cparams & cparams) const override;

    struct graph : public llm_build_delta_net_base {
        graph(const llm_graph_params & params);

        // causal conv1d over one of Q/K/V, qkv selects which third of the conv state row is used
        ggml_tensor * build_causal_conv1d(llm_graph_input_rs * inp_rs, ggml_tensor * conv_states_all, ggml_tensor * conv_state_all,
                                          int64_t qkv, ggml_tensor * x, ggml_tensor * proj_w, ggml_tensor * conv_w,
                                          int64_t d_conv, int64_t head_dim, int64_t n_head, int64_t n_seq_tokens, int64_t n_seqs, int il);
    };

    struct graph_mtp : public llm_graph_context {
        graph_mtp(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_seed_oss : public llama_model_base {
    llama_model_seed_oss(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_dots1 : public llama_model_base {
    llama_model_dots1(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_arcee : public llama_model_base {
    llama_model_arcee(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_afmoe : public llama_model_base {
    llama_model_afmoe(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_minicpm5_moe : public llama_model_base {
    llama_model_minicpm5_moe(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_ergo : public llama_model_base {
    llama_model_ergo(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_beam : public llama_model_base {
    llama_model_beam(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};


struct llama_model_ricursive : public llama_model_base {
    llama_model_ricursive(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_laguna : public llama_model_base {
    llama_model_laguna(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    llama_rope_params get_rope_params(const llama_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_ernie4_5 : public llama_model_base {
    llama_model_ernie4_5(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_ernie4_5_moe : public llama_model_ernie4_5 {
    llama_model_ernie4_5_moe(const struct llama_model_params & params) : llama_model_ernie4_5(params) {}
    // reuse load_arch_hparams and load_arch_tensors from llama_model_ernie4_5

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_paddleocr : public llama_model_ernie4_5 {
    llama_model_paddleocr(const struct llama_model_params & params) : llama_model_ernie4_5(params) {}
    // reuse load_arch_hparams and load_arch_tensors from llama_model_ernie4_5

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_hunyuan_moe : public llama_model_base {
    llama_model_hunyuan_moe(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    llama_rope_params get_rope_params(const llama_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_hy_v3 : public llama_model_base {
    llama_model_hy_v3(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    struct graph_mtp : public llm_graph_context {
        graph_mtp(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_hy_v4 : public llama_model_base {
    llama_model_hy_v4(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 32; }
    llama_memory_i * create_memory(const llama_memory_params & params, const llama_cparams & cparams) const override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);

        // iHC (independent Hyper-Connections): pre reduces the hc streams to one and returns the
        // per-stream post gates, post writes the sublayer output back into the streams, head
        // collapses the streams before the final norm.
        struct hc_pre {
            ggml_tensor * cur;   // the collapsed stream
            ggml_tensor * post;  // per-stream post gates, feeds build_hc_post
        };

        hc_pre build_hc_pre(
                ggml_tensor * x,
                ggml_tensor * hc_fn,
                ggml_tensor * hc_scale,
                ggml_tensor * hc_base,
                int il) const;

        ggml_tensor * build_hc_post(
                ggml_tensor * x,
                ggml_tensor * residual,
                ggml_tensor * post,
                int il) const;

        ggml_tensor * build_hc_head(
                ggml_tensor * x,
                ggml_tensor * hc_fn,
                ggml_tensor * hc_scale,
                ggml_tensor * hc_base) const;

        ggml_tensor * build_attention(
                llm_graph_input_attn_k * inp_attn,
                ggml_tensor * cur,
                ggml_tensor * inp_pos,
                float kq_scale,
                int il) const;

        // DSA lightning indexer: top-k KV positions for this layer. Only "full" layers compute
        // it, "shared" layers reuse the last preceding full layer result through last_top_k.
        ggml_tensor * build_indexer_top_k(
                llm_graph_input_attn_k_dsa * inp_attn_dsa,
                ggml_tensor * cur,
                ggml_tensor * qr,
                ggml_tensor * inp_pos,
                int il) const;

        // the attention output and the top-k to carry to the following "shared" layers
        struct attn_dsa {
            ggml_tensor * cur;
            ggml_tensor * top_k;
        };

        attn_dsa build_attention_dsa(
                llm_graph_input_attn_k_dsa * inp_attn_dsa,
                ggml_tensor * cur,
                ggml_tensor * inp_pos,
                ggml_tensor * last_top_k,
                float kq_scale,
                int il) const;
    };

    llama_rope_params get_rope_params_indexer(const llama_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

// hy_v4 iHC, gated MLA and sinks, with sparse and sliding-window layers, sandwich norms and latent routed experts
struct llama_model_hy_v4_flash : public llama_model_base {
    llama_model_hy_v4_flash(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    llama_memory_i * create_memory(const llama_memory_params & params, const llama_cparams & cparams) const override;
    uint32_t graph_nodes_per_tensor() const override { return 32; }

    // -1 when the layer has no Engram module, else its index among the Engram layers
    int engram_index(int il) const;

    // n-gram hash of module e: one row id and one validity per (token, column)
    void engram_hash(int e, const llama_ubatch & ubatch, const std::vector<llama_token> & prev,
            std::vector<int32_t> & ids, std::vector<float> & valid) const;

    class llm_graph_input_pool;

    struct graph : public llm_graph_context {
        graph(const llama_model & model, const llm_graph_params & params);

        // iHC, same layout as hy_v4
        struct hc_pre {
            ggml_tensor * cur;
            ggml_tensor * post;
        };

        // reduce the hc streams to one, weighted by the pre gates
        ggml_tensor * build_hc_reduce(
                ggml_tensor * x,
                ggml_tensor * weights,
                int il) const;

        hc_pre build_hc_pre(
                ggml_tensor * x,
                ggml_tensor * hc_fn,
                ggml_tensor * hc_scale,
                ggml_tensor * hc_base,
                int il) const;

        ggml_tensor * build_hc_post(
                ggml_tensor * x,
                ggml_tensor * residual,
                ggml_tensor * post,
                int il) const;

        ggml_tensor * build_hc_head(
                ggml_tensor * x,
                ggml_tensor * hc_fn,
                ggml_tensor * hc_scale,
                ggml_tensor * hc_base) const;

        ggml_tensor * build_attention(
                const llama_model & model,
                llm_graph_input_attn_k_dsa_iswa * inp_attn,
                llm_graph_input_pool * inp_pool,
                ggml_tensor * cur,
                ggml_tensor * inp_pos,
                int il);

        llm_graph_input_pool * build_inp_pool(llm_graph_input_attn_k_dsa_iswa * inp_attn);

        // rotate only the trailing n_rot of each indexer head
        ggml_tensor * build_indexer_rope(ggml_tensor * x, ggml_tensor * pos, int64_t n_idx,
                float freq_base, int il) const;

        // the kq_mask of the sparse layer, opened on the best scored pools plus the token's own pool
        ggml_tensor * build_pool_select(
                ggml_tensor * cur,
                ggml_tensor * qr,
                ggml_tensor * inp_pos,
                float freq_base,
                const llama_layer & layer,
                llm_graph_input_attn_k_dsa_iswa * inp_attn,
                llm_graph_input_pool * inp_pool,
                ggml_tensor * kq_mask,
                int il);

        // routed experts run at n_expert_latent, the router and the shared expert at n_embd
        ggml_tensor * build_latent_moe(
                const llama_model & model,
                ggml_tensor * cur,
                int il) const;

        // Engram adds its delta to the hc streams before the attention
        ggml_tensor * build_engram(
                const llama_model & model,
                ggml_tensor * x,
                ggml_tensor * rows,
                ggml_tensor * valid,
                int il) const;
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_hunyuan_vl : public llama_model_base {
    llama_model_hunyuan_vl(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_hunyuan_dense : public llama_model_hunyuan_vl {
    llama_model_hunyuan_dense(const struct llama_model_params & params) : llama_model_hunyuan_vl(params) {}
    // reuse load_arch_hparams and load_arch_tensors from llama_model_hunyuan_vl

    using graph = llama_model_hunyuan_vl::graph;

    llama_rope_params get_rope_params(const llama_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_smollm3 : public llama_model_base {
    llama_model_smollm3(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_openai_moe : public llama_model_base {
    llama_model_openai_moe(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_falcon_h1 : public llama_model_base {
    llama_model_falcon_h1(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    memory_layers get_memory_layers(const llama_memory_params & params, const llama_cparams & cparams) const override;

    struct graph : public llm_build_mamba_base {
        graph(const llm_graph_params & params);
    };

    llama_rope_params get_rope_params(const llama_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_inkling2 : public llama_model_base {
    llama_model_inkling2(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 32; }
    memory_layers get_memory_layers(const llama_memory_params & params, const llama_cparams & cparams) const override;

    // the layers stored in the file
    virtual int n_layer_phys() const { return hparams.n_layer(); }

    // message controllers of the q, k, v and ffn inputs of a looped layer (inkling2_loop)
    enum { LOOP_CTRL_Q, LOOP_CTRL_K, LOOP_CTRL_V, LOOP_CTRL_FFN, LOOP_CTRL_COUNT };

    struct loop_layer {
        ggml_tensor * msg_query = nullptr;
        ggml_tensor * ctrl_down[LOOP_CTRL_COUNT]   = {};
        ggml_tensor * ctrl_gain[LOOP_CTRL_COUNT]   = {};
        ggml_tensor * ctrl_forget[LOOP_CTRL_COUNT] = {};
    };

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
        ggml_tensor * mix(const std::vector<ggml_tensor *> & blocks, ggml_tensor * cur, ggml_tensor * query);
        ggml_tensor * clip(ggml_tensor * cur, ggml_tensor * scale, float threshold);
        ggml_tensor * convolve(
                ggml_tensor * cur,
                ggml_tensor * weight,
                ggml_tensor * dynamic,
                ggml_tensor * state,
                ggml_tensor * history,
                llm_graph_input_rs * inp,
                int64_t offset);
        ggml_tensor * control(ggml_tensor * cur, ggml_tensor * message, const loop_layer & loop, int ctrl);

    protected:
        // the helpers alone, a derived graph builds its own body
        struct no_build {};
        graph(const llm_graph_params & params, no_build) : llm_graph_context(params) {}

        // the inputs and the token embeddings
        ggml_tensor * build_inputs();
        // cache slot il of physical layer ip; messages [LOOP_CTRL_COUNT, n_embd, n_tokens] are mixed into its inputs
        ggml_tensor * build_layer(int il, int ip, ggml_tensor * cur, std::vector<ggml_tensor *> & blocks,
                ggml_tensor * messages = nullptr, const loop_layer * loop = nullptr);
        void build_output(ggml_tensor * cur, const std::vector<ggml_tensor *> & blocks);

        llm_graph_input_mem_hybrid_iswa_rel * inp  = nullptr;
        llm_graph_input_rs                  * recr = nullptr;

        ggml_tensor * inp_out_ids = nullptr;
        ggml_tensor * tau         = nullptr; // log-scaled positions

        // the normalized state stacks of mix(), keyed by their tensors
        ggml_tensor * mix_stack(const std::vector<ggml_tensor *> & list);
        std::map<std::vector<ggml_tensor *>, ggml_tensor *> mix_stacks;

        std::map<int64_t, ggml_tensor *> zero_sinks; // by head count
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

// the cache slots after the physical layers repeat the core [core_start, core_end) for each later pass
struct llama_model_inkling2_loop : public llama_model_inkling2 {
    llama_model_inkling2_loop(const struct llama_model_params & params) : llama_model_inkling2(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    void post_arch_tensors(llama_model_loader & ml) override;
    memory_layers get_memory_layers(const llama_memory_params & params, const llama_cparams & cparams) const override;

    int n_layer_phys() const override { return n_phys; }
    int layer_phys(int il) const;

    bool     is_newt_format = false;
    int      n_phys         = 0;
    uint32_t core_start     = 0;
    uint32_t core_end       = 0;
    uint32_t n_passes       = 0;
    uint32_t gate_rank      = 0;
    bool     varying        = false; // trained for a varying number of passes

    // indexed by physical layer - core_start
    std::vector<loop_layer> loop_layers;

    struct graph : public llama_model_inkling2::graph {
        graph(const llm_graph_params & params);
    };

    struct graph_newt : public llm_graph_context {
        graph_newt(const llama_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_lfm2 : public llama_model_base {
    llama_model_lfm2(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    llama_memory_i * create_memory(const llama_memory_params & params, const llama_cparams & cparams) const override;

    template <bool iswa>
    struct graph : public llm_build_lfm_base {
        graph(const llm_graph_params & params);
    };

    // non-causal trunk without memory, then the decision head
    struct graph_decision : public llm_graph_context {
        graph_decision(const llm_graph_params & params);

        ggml_tensor * build_decision_head(
                ggml_tensor * inp,
                llm_graph_input_attn_no_cache * inp_attn,
                ggml_tensor * inp_out_ids);
    };

    llama_rope_params get_rope_params(const llama_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_lfm2moe : public llama_model_base {
    llama_model_lfm2moe(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    template <bool iswa>
    using graph = llama_model_lfm2::graph<iswa>;

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_lfm3 : public llama_model_base {
    llama_model_lfm3(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    llama_memory_i * create_memory(const llama_memory_params & params, const llama_cparams & cparams) const override;

    // decision: d1, the prompt read in one batch, no memory
    template <bool decision>
    struct graph : public llm_build_lfm_base {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_zaya1 : public llama_model_base {
    llama_model_zaya1(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    memory_layers get_memory_layers(const llama_memory_params & params, const llama_cparams & cparams) const override;

    struct graph : public llm_graph_context {
        graph(const llama_model & model, const llm_graph_params & params);

        ggml_tensor * build_cca_block(const llama_model & model, ggml_tensor * cur, ggml_tensor * inp_pos,
                llm_graph_input_mem_hybrid * inp, int il);
        ggml_tensor * build_router_moe(const llama_model & model, ggml_tensor * cur, ggml_tensor *& router_state, int il);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_zaya : public llama_model_base {
    llama_model_zaya(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    memory_layers get_memory_layers(const llama_memory_params & params, const llama_cparams & cparams) const override;

    struct graph : public llm_graph_context {
        graph(const llama_model & model, const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_smallthinker : public llama_model_base {
    llama_model_smallthinker(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    template <bool iswa>
    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_grovemoe : public llama_model_base {
    llama_model_grovemoe(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_apertus : public llama_model_base {
    llama_model_apertus(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_minimax_01 : public llama_model_base {
    llama_model_minimax_01(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 32; }
    memory_layers get_memory_layers(const llama_memory_params &, const llama_cparams &) const override { return get_memory_layers_trunk(); }

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_minimax_m2 : public llama_model_base {
    llama_model_minimax_m2(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct msa_params {
    int blk;
    int topk_blocks;
    int local;
};

struct llama_model_minimax_m3 : public llama_model_base {
    llama_model_minimax_m3(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 32; }
    llama_memory_i * create_memory(const llama_memory_params & params, const llama_cparams & cparams) const override;
    msa_params msa_p;
    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);

        ggml_tensor * build_attn_msa_fa(
                ggml_tensor * q_cur,   // [D, HQ, S] f32
                ggml_tensor * k,       // [D, n_keys, 1, C]  C = HKV or HKV*n_stream
                ggml_tensor * v,       // [D, n_keys, 1, C]
                ggml_tensor * mask,    // [n_keys, R, 1, C] f16, R = HQ*T/(Gp*C)
                int64_t Gp, float kq_scale, int il) const;
    };
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_cogvlm : public llama_model_base {
    llama_model_cogvlm(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    llama_rope_params get_rope_params(const llama_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_pangu_embed : public llama_model_base {
    llama_model_pangu_embed(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    llama_rope_params get_rope_params(const llama_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_qwen3next : public llama_model_base {
    llama_model_qwen3next(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 32; }
    llama_memory_i * create_memory(const llama_memory_params & params, const llama_cparams & cparams) const override;
    memory_layers get_memory_layers(const llama_memory_params &, const llama_cparams &) const override { return get_memory_layers_trunk(); }

    struct graph : public llm_build_delta_net_base {
        graph(const llm_graph_params & params);
    private:
        ggml_tensor * build_layer_attn(
        llm_graph_input_attn_kv * inp_attn,
                    ggml_tensor * cur,
                    ggml_tensor * inp_pos,
                            int   il);

        ggml_tensor * build_layer_attn_linear(
             llm_graph_input_rs * inp,
                    ggml_tensor * cur,
                            int   il);

        ggml_tensor * build_layer_ffn(
                    ggml_tensor * cur,
                            int   il);

        ggml_tensor * build_norm_gated(
                    ggml_tensor * input,
                    ggml_tensor * weights,
                    ggml_tensor * gate,
                            int   layer);

        // returns pair of qkv, z
        std::pair<ggml_tensor *, ggml_tensor *> build_qkvz(
                    ggml_tensor * input,
                            int   il);
    };

    struct graph_mtp : public llm_graph_context {
        graph_mtp(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_qwen35 : public llama_model_base {
    llama_model_qwen35(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 32; }
    llama_memory_i * create_memory(const llama_memory_params & params, const llama_cparams & cparams) const override;
    memory_layers get_memory_layers(const llama_memory_params &, const llama_cparams &) const override { return get_memory_layers_trunk(); }

    struct graph : public llm_build_delta_net_base {
        graph(const llm_graph_params & params);
    private:
        ggml_tensor * build_layer_attn(
        llm_graph_input_attn_kv * inp_attn,
                    ggml_tensor * cur,
                    ggml_tensor * inp_pos,
                    ggml_tensor * inp_out_ids,
                            int   il);

        ggml_tensor * build_layer_attn_linear(
             llm_graph_input_rs * inp,
                    ggml_tensor * cur,
                            int   il);

        ggml_tensor * build_layer_ffn(
                    ggml_tensor * cur,
                            int   il);

        ggml_tensor * build_norm_gated(
                    ggml_tensor * input,
                    ggml_tensor * weights,
                    ggml_tensor * gate,
                            int   layer);

        // returns pair of qkv, z
        std::pair<ggml_tensor *, ggml_tensor *> build_qkvz(
                    ggml_tensor * input,
                            int   il);
    };

    struct graph_mtp : public llm_graph_context {
        graph_mtp(const llm_graph_params & params);
    };

    // if false, the derived model does not use the LM head and builds its own output
    virtual bool has_lm_head() const { return true; }
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

// joint decision head of clef, on top of the final hidden states of a backbone evaluated without memory
struct llama_clef_head {
    struct attn {
        ggml_tensor * wq = nullptr;
        ggml_tensor * bq = nullptr;
        ggml_tensor * wk = nullptr;
        ggml_tensor * bk = nullptr;
        ggml_tensor * wv = nullptr;
        ggml_tensor * bv = nullptr;
        ggml_tensor * wo = nullptr;
        ggml_tensor * bo = nullptr;
    };

    struct norm {
        ggml_tensor * w = nullptr;
        ggml_tensor * b = nullptr;
    };

    // the first n_layer_routing blocks have no self attention
    struct head_layer {
        norm self_norm;
        attn self_attn;
        norm cross_norm;
        norm cross_norm_kv; // routing blocks only
        attn cross_attn;
        norm ffn_norm;
        ggml_tensor * ffn_up     = nullptr;
        ggml_tensor * ffn_up_b   = nullptr;
        ggml_tensor * ffn_down   = nullptr;
        ggml_tensor * ffn_down_b = nullptr;
    };

    uint32_t n_layer_routing = 0;
    uint32_t n_layer_joint   = 0;
    uint32_t n_head_decision = 0;

    std::vector<head_layer> head_layers; // routing blocks, then joint blocks

    norm hidden_norm;
    norm option_summary_norm;
    norm field_norm;
    norm option_norm;

    ggml_tensor * proj_memory          = nullptr;
    ggml_tensor * proj_question        = nullptr;
    ggml_tensor * proj_option_question = nullptr;
    ggml_tensor * proj_global          = nullptr;
    ggml_tensor * proj_option_context  = nullptr;
    ggml_tensor * proj_option_lexical  = nullptr;
    ggml_tensor * scales               = nullptr; // prior scale, joint scale, residual gate
    ggml_tensor * type_embd            = nullptr;
    ggml_tensor * scorer               = nullptr;
    ggml_tensor * scorer_b             = nullptr;
    ggml_tensor * scorer_out           = nullptr;
    ggml_tensor * scorer_out_b         = nullptr;
    ggml_tensor * output_lexical       = nullptr;

    class input_decision;

    void load_hparams(llama_model_loader & ml, llama_hparams & hparams);
    void load_tensors(llama_model_loader & ml, llama_model_base & model);

    // causal mask by batch order, for the attention layers of the backbone
    static llm_graph_input_attn_no_cache * build_attn_inp_causal(const llm_graph_context & ctx);

    // hidden: [n_embd, n_tokens]
    // set res->t_embd_span to the score of each span, see llama_batch_ext_set_pool_span_type()
    // returns [1, n_tokens], unused without spans
    ggml_tensor * build(const llm_graph_context & ctx, ggml_tensor * hidden) const;

private:
    ggml_tensor * build_head_norm(const llm_graph_context & ctx, ggml_tensor * cur, const norm & n) const;
    ggml_tensor * build_head_attn(const llm_graph_context & ctx, ggml_tensor * q, ggml_tensor * kv, const attn & a, ggml_tensor * kq_mask = nullptr) const;
    ggml_tensor * build_head_ffn (const llm_graph_context & ctx, ggml_tensor * cur, const head_layer & layer) const;
};

// Qwen3.5 backbone evaluated without memory, with a joint decision head on top of its hidden states
struct llama_model_clef : public llama_model_qwen35 {
    llama_model_clef(const struct llama_model_params & params) : llama_model_qwen35(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    llama_memory_i * create_memory(const llama_memory_params &, const llama_cparams &) const override { return nullptr; }

    llama_clef_head head;

    struct graph : public llm_build_delta_net_base {
        graph(const llm_graph_params & params);
    private:
        ggml_tensor * build_layer_attn(
        llm_graph_input_attn_no_cache * inp_attn,
                    ggml_tensor * cur,
                    ggml_tensor * inp_pos,
                            int   il);

        ggml_tensor * build_layer_attn_linear(
                    ggml_tensor * cur,
                            int   il);

        const llama_model_clef & model;
    };

    bool has_lm_head() const override { return false; }
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

// Qwen3-Omni thinker (Qwen3 MoE) backbone evaluated without memory, with the clef decision head
struct llama_model_clef_omni : public llama_model_qwen3vlmoe {
    llama_model_clef_omni(const struct llama_model_params & params) : llama_model_qwen3vlmoe(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    llama_memory_i * create_memory(const llama_memory_params &, const llama_cparams &) const override { return nullptr; }

    llama_clef_head head;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    bool has_lm_head() const override { return false; }
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_qwen4exp : public llama_model_base {
    llama_model_qwen4exp(const struct llama_model_params & params) : llama_model_base(params) {}

    class llm_graph_input_kpool;

    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 32; }
    bool supports_rs_rollback() const override { return !is_newt_format && llm_arch_supports_rs_rollback(arch); }
    llama_memory_i * create_memory(const llama_memory_params & params, const llama_cparams & cparams) const override;
    memory_layers get_memory_layers(const llama_memory_params & params, const llama_cparams & cparams) const override;

    bool is_newt_format = false;

    struct graph_newt : public llm_graph_context {
        graph_newt(const llama_model & model, const llm_graph_params & params);
    private:
        ggml_tensor * build_hc_mix(ggml_tensor * R, ggml_tensor * w_norm, ggml_tensor * w_down, ggml_tensor * w_up,
                                   ggml_tensor * w_inject, ggml_tensor ** inject, int il);
        ggml_tensor * build_hc_combine(ggml_tensor * R, ggml_tensor * y, ggml_tensor * inject, int il);
        ggml_tensor * build_layer_attn(llm_graph_input_attn_kv * inp, ggml_tensor * cur, ggml_tensor * inp_pos, int * sections, int il);
        ggml_tensor * build_qsa_mask(llm_graph_input_attn_kv * inp, ggml_tensor * cur, ggml_tensor * k_raw, ggml_tensor * inp_pos,
                                     int * sections, int il);
        ggml_tensor * build_layer_attn_linear(llm_graph_input_rs * inp, ggml_tensor * rows, ggml_tensor * cur, ggml_tensor * causal_mask,
                                              ggml_tensor * identity, ggml_tensor * diag_mask, int il);
        ggml_tensor * build_ple(llm_graph_input_rs * inp, ggml_tensor * rows, llm_graph_input_attn_kv * inp_attn, ggml_tensor * R, ggml_tensor * pre_emb, int il);
        ggml_tensor * build_layer_ffn(ggml_tensor * cur, int il);
        void build_mtp(const llama_model & model);
        void store_rs_part(llm_graph_input_rs * inp, ggml_tensor * states_all, ggml_tensor * part, int64_t col0, int64_t len);
        ggml_tensor * build_rs_spec(llm_graph_input_rs * inp, ggml_tensor * states_all, int32_t state_size, int32_t n_seqs);
        int64_t spec_row0(llm_graph_input_rs * inp) const;
        void store_snapshot_part(ggml_tensor * states_all, int64_t row, ggml_tensor * part, int64_t col0, int64_t n_embd_row);
        std::pair<ggml_tensor *, ggml_tensor *> build_delta_net_chunking(ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, ggml_tensor * g,
                ggml_tensor * beta, ggml_tensor * state, ggml_tensor * causal_mask, ggml_tensor * identity, ggml_tensor * diag_mask, int il);
        std::pair<ggml_tensor *, ggml_tensor *> build_delta_net_autoregressive(ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
                ggml_tensor * g, ggml_tensor * beta, ggml_tensor * state, int il);

        ggml_tensor * hc_mean_w_cache = nullptr;
        int64_t       hc_mean_w_nt    = 0;

        struct llm_graph_input_q4x_qsa  * qsa_inp  = nullptr;
        struct llm_graph_input_q4x_tree * tree_inp = nullptr;
        struct tp_graph_state * tp = nullptr;
        int test_skip_ar = 0;
    };

    // if false, the derived model does not use the LM head and builds its own output
    virtual bool has_lm_head() const { return true; }

    struct graph : public llm_build_delta_net_base {
        graph(const llm_graph_params & params);
    protected:
        // the helpers alone, graph_mtp builds its own body
        struct no_build {};
        graph(const llm_graph_params & params, no_build) :
            llm_build_delta_net_base(params) {}

        // HC replaces every layer norm: residual is [n_embd, hc, n_tokens]
        struct hc_mix {
            ggml_tensor * cur;     // the mixed [n_embd, T] stream
            ggml_tensor * inject;  // [hc, T] scatter weights, null when the inject weights are null
        };

        hc_mix build_hc_mix(
                    ggml_tensor * x,
                    ggml_tensor * w_norm,
                    ggml_tensor * w_down,
                    ggml_tensor * w_up,
                    ggml_tensor * w_inject,
                    ggml_tensor * w_down_inject, // [w_down | w_inject] in one weight, can be null
                            int   il);

        ggml_tensor * build_hc_combine(
                    ggml_tensor * residual,
                    ggml_tensor * block_out,
                    ggml_tensor * inject,
                            int   il);

        ggml_tensor * build_layer_attn(
              llm_graph_input_attn_kv * inp_attn,
  const llama_memory_hybrid_idx_context * mctx_hyb,
          llm_graph_input_kpool * inp_kpool,
                    ggml_tensor * cur,
                    ggml_tensor * inp_pos,
                            int   il);

        // dense self-attention over the cells the QSA mask keeps, or over the per-token lists of sel_rows
        ggml_tensor * build_attn_qsa(
        llm_graph_input_attn_kv * inp,
                    ggml_tensor * q_cur,
                    ggml_tensor * k_cur,
                    ggml_tensor * v_cur,
                    ggml_tensor * sel,
                    ggml_tensor * sel_rows,
                        int64_t   n_sel,
                          float   kq_scale,
                            int   il);

        // the QSA layers share one set of k-pool inputs, see llama_memory_hybrid_idx
        llm_graph_input_kpool * build_inp_kpool(const llama_memory_hybrid_idx_context * mctx_hyb);

        // without memory: the ubatch holds the whole sequence, the cells are its tokens
        llm_graph_input_kpool * build_inp_kpool_no_mem();

        // QSA: the additive mask [n_kv, n_tokens] of the top blocks and the tail
        // with inp_kpool->n_group > 0: the selected cells per group of n_group tokens in sel_rows [n_res, n_groups]
        // and each token's mask over its group's list [n_res, n_groups*n_group], the last group padded with -inf rows
        ggml_tensor * build_qsa_sel(
  const llama_memory_hybrid_idx_context * mctx_hyb,
          llm_graph_input_kpool * inp_kpool,
                    ggml_tensor * cur,
                    ggml_tensor * inp_pos,
                    ggml_tensor ** sel_rows,
                            int   il);

        ggml_tensor * build_qsa_sel_no_mem(
          llm_graph_input_kpool * inp_kpool,
                    ggml_tensor * cur,
                    ggml_tensor * inp_pos,
                            int   il);

        ggml_tensor * build_qsa_mask(
          llm_graph_input_kpool * inp_kpool,
                    ggml_tensor * pooled,
                    ggml_tensor * cur,
                    ggml_tensor * inp_pos,
                    ggml_tensor ** sel_rows,
                            int   il);

        ggml_tensor * build_layer_attn_linear(
             llm_graph_input_rs * inp,
                    ggml_tensor * cur,
                            int   il);

        ggml_tensor * build_layer_ffn(
                    ggml_tensor * cur,
                            int   il);

        ggml_tensor * build_norm_gated(
                    ggml_tensor * input,
                    ggml_tensor * weights,
                    ggml_tensor * gate,
                            int   layer);

        // build_rs writes the state tensor in place, so one gather per cache tensor is reused
        std::map<ggml_tensor *, ggml_tensor *> rs_rows;

        // one conv history per cache tensor: delta-net and PLE each have their own
        ggml_tensor * build_conv_state_at(
             llm_graph_input_rs * inp,
                    ggml_tensor * conv_states_all,
                    ggml_tensor * x,
                        int64_t   state_cols,
                        int64_t   channels,
                            int   il);

        ggml_tensor * build_inp_ple(
  const llama_memory_hybrid_idx_context * mctx_hyb);

        ggml_tensor * build_ple(
             llm_graph_input_rs * inp,
                    ggml_tensor * emb,
                    ggml_tensor * hidden,
                            int   il);

        // returns pair of qkv, z
        std::pair<ggml_tensor *, ggml_tensor *> build_qkvz(
                    ggml_tensor * input,
                        int64_t   n_seq_tokens,
                        int64_t   n_seqs,
                            int   il);
    };

    // MTP draft head: one QSA block after the trunk, fed by the trunk's hc-wide residual
    struct graph_mtp : public graph {
        graph_mtp(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

// Qwen4 MoE backbone evaluated without memory, with the clef decision head
struct llama_model_clef2 : public llama_model_qwen4exp {
    llama_model_clef2(const struct llama_model_params & params) : llama_model_qwen4exp(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    llama_memory_i * create_memory(const llama_memory_params &, const llama_cparams &) const override { return nullptr; }

    llama_clef_head head;

    struct graph : public llama_model_qwen4exp::graph {
        graph(const llm_graph_params & params);
    };

    bool has_lm_head() const override { return false; }
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_qwen35moe : public llama_model_base {
    llama_model_qwen35moe(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 32; }
    llama_memory_i * create_memory(const llama_memory_params & params, const llama_cparams & cparams) const override;
    memory_layers get_memory_layers(const llama_memory_params &, const llama_cparams &) const override { return get_memory_layers_trunk(); }

    struct graph : public llm_build_delta_net_base {
        graph(const llm_graph_params & params);
    private:
        ggml_tensor * build_layer_attn(
        llm_graph_input_attn_kv * inp_attn,
                    ggml_tensor * cur,
                    ggml_tensor * inp_pos,
                    ggml_tensor * inp_out_ids,
                            int   il);

        ggml_tensor * build_layer_attn_linear(
             llm_graph_input_rs * inp,
                    ggml_tensor * cur,
                            int   il);

        ggml_tensor * build_layer_ffn(
                    ggml_tensor * cur,
                            int   il);

        ggml_tensor * build_norm_gated(
                    ggml_tensor * input,
                    ggml_tensor * weights,
                    ggml_tensor * gate,
                            int   layer);

        // returns pair of qkv, z
        std::pair<ggml_tensor *, ggml_tensor *> build_qkvz(
                    ggml_tensor * input,
                            int   il);
    };

    struct graph_mtp : public llm_graph_context {
        graph_mtp(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_clover_moe : public llama_model_base {
    llama_model_clover_moe(const llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 32; }
    memory_layers get_memory_layers(const llama_memory_params &, const llama_cparams &) const override { return get_memory_layers_trunk(); }

    struct graph : public llm_build_delta_net_base {
        graph(const llm_graph_params & params);
    private:
        ggml_tensor * build_layer_attn(llm_graph_input_attn_kv * inp_attn, ggml_tensor * cur, ggml_tensor * inp_pos, int il);
        ggml_tensor * build_layer_attn_linear(llm_graph_input_rs * inp, ggml_tensor * cur, int il);
        ggml_tensor * build_layer_ffn(ggml_tensor * cur, int il);
        ggml_tensor * build_norm_gated(ggml_tensor * input, ggml_tensor * weights, ggml_tensor * gate, int il);
        std::pair<ggml_tensor *, ggml_tensor *> build_qkvz(ggml_tensor * input, int il);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_mistral3 : public llama_model_base {
    llama_model_mistral3(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    class input_t_cond; // voxtral realtime: time conditioning of the ada rms norm

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_mimo2 : public llama_model_base {
    llama_model_mimo2(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    struct graph_mtp : public llm_graph_context {
        graph_mtp(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_kimi_k3 : public llama_model_base {
    llama_model_kimi_k3(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 64; }

    struct graph : public llm_build_delta_net_base {
        graph(const llm_graph_params & params);

        // Cross-layer residual attention (K3's `_apply_attn_res`).
        ggml_tensor * resi_stack = nullptr;

        void          res_push(ggml_tensor * cur, int64_t n_embd, int64_t n_tokens);
        ggml_tensor * res_mix(ggml_tensor * cur, ggml_tensor * score_w,
                              int64_t n_tokens, int il);

        ggml_tensor * build_kda_layer(ggml_tensor * cur, const llama_layer & layer,
                                      llm_graph_input_rs * inp_rs,
                                      int64_t d_conv, int64_t head_dim, int64_t n_head_kda,
                                      int64_t d_inner, int64_t n_seq_tokens, int64_t n_seqs, int il);

        ggml_tensor * build_mla_layer(ggml_tensor * cur, const llama_layer & layer,
                                      llm_graph_input_attn_k  * inp_attn_k,
                                      llm_graph_input_attn_kv * inp_attn_kv,
                                      int64_t n_embd_head_k_mla, int64_t n_embd_head_v_mla,
                                      int64_t kv_lora_rank, int64_t n_embd_head_qk_rope,
                                      int64_t n_embd_head_qk_nope, float kq_scale, int il);

        ggml_tensor * build_latent_moe(ggml_tensor * cur, const llama_layer & layer,
                                       int64_t n_embd_latent, int il);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

// Kimi-K3.1: Kimi-K3 with a lightning indexer and top-k sparse attention on the full-attention layers
struct llama_model_kimi_k31 : public llama_model_base {
    llama_model_kimi_k31(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 64; }
    memory_layers get_memory_layers(const llama_memory_params & params, const llama_cparams & cparams) const override;

    struct graph : public llm_build_delta_net_base {
        graph(const llm_graph_params & params);

        // Cross-layer residual attention (kimi-k3's `_apply_attn_res`).
        ggml_tensor * resi_stack = nullptr;

        void          res_push(ggml_tensor * cur, int64_t n_embd, int64_t n_tokens);
        ggml_tensor * res_mix(ggml_tensor * cur, ggml_tensor * score_w,
                              int64_t n_tokens, int il);

        ggml_tensor * build_kda_conv1d(llm_graph_input_rs * inp_rs,
                                       ggml_tensor * conv_states_all, ggml_tensor * conv_state_all,
                                       int64_t qkv, ggml_tensor * x, ggml_tensor * proj_w, ggml_tensor * conv_w,
                                       int64_t d_conv, int64_t head_dim, int64_t n_head_kda,
                                       int64_t n_seq_tokens, int64_t n_seqs, int il);

        ggml_tensor * build_kda_layer(ggml_tensor * cur, const llama_layer & layer,
                                      llm_graph_input_rs * inp_rs,
                                      int64_t d_conv, int64_t head_dim, int64_t n_head_kda,
                                      int64_t d_inner, int64_t n_seq_tokens, int64_t n_seqs, int il);

        struct dsa_out {
            ggml_tensor * out;
            ggml_tensor * sel;
        };

        dsa_out build_dsa_layer(ggml_tensor * cur, const llama_layer & layer,
                                const llama_kv_cache_context * mctx_idx,
                                llm_graph_input_attn_k * inp_attn,
                                ggml_tensor * prev_sel,
                                int64_t n_embd_head_k_mla, int64_t kv_lora_rank,
                                int64_t n_embd_head_qk_rope,
                                int64_t n_embd_head_qk_nope, float kq_scale, int il);

        ggml_tensor * build_latent_moe(ggml_tensor * cur, const llama_layer & layer,
                                       int64_t n_embd_latent, int il);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_raon1_mini : public llama_model_base {
    llama_model_raon1_mini(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 64; }
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;

    struct graph : public llm_build_delta_net_base {
        graph(const llm_graph_params & params);

        ggml_tensor * helmert    = nullptr;
        ggml_tensor * identity   = nullptr;
        ggml_tensor * chart_base = nullptr;

        ggml_tensor * build_hc_pre(ggml_tensor * x, ggml_tensor * fn, ggml_tensor * scale,
                                   ggml_tensor * base, ggml_tensor ** post, ggml_tensor ** comb, int il);

        ggml_tensor * build_hc_post(ggml_tensor * x, ggml_tensor * branch,
                                    ggml_tensor * post, ggml_tensor * comb, int il);

        ggml_tensor * build_rda_gate(ggml_tensor * x, ggml_tensor * ssm_a);

        ggml_tensor * build_rda_layer(ggml_tensor * cur, const llama_layer & layer,
                                      llm_graph_input_rs * inp_rs, int il);

        ggml_tensor * build_mla_layer(ggml_tensor * cur, const llama_layer & layer,
                                      llm_graph_input_attn_k * inp_attn_k, int il);

        ggml_tensor * build_situ_ffn(ggml_tensor * cur, ggml_tensor * up, ggml_tensor * gate,
                                     ggml_tensor * down, int il);
    };
};

struct llama_model_glm5_next : public llama_model_base {
    llama_model_glm5_next(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 64; }
    llama_memory_i * create_memory(const llama_memory_params & params, const llama_cparams & cparams) const override;

    // k-pool indexer inputs on top of the generic hybrid input
    class llm_graph_input_kpool;

    struct graph : public llm_build_delta_net_base {
        graph(const llm_graph_params & params);

        // build the helpers without the trunk, so graph_mtp can reuse them
        struct no_build {};
        graph(const llm_graph_params & params, no_build);

        // collapse the hc streams with per-stream weights
        ggml_tensor * build_hc_pre(
                ggml_tensor * x,
                ggml_tensor * weights,
                int il) const;

        // mean over the hyper-connection streams: [n_embd, hc, n_tokens] -> [n_embd, n_tokens]
        ggml_tensor * build_hc_mean(ggml_tensor * x) const;

        // all outputs of the hc mix builder: cur is the collapsed input, post / comb feed build_hc_post
        struct hc_pre {
            ggml_tensor * cur;
            ggml_tensor * post;
            ggml_tensor * comb;
        };

        hc_pre build_hc_pre(
                ggml_tensor * x,
                ggml_tensor * hc_fn,
                ggml_tensor * hc_scale,
                ggml_tensor * hc_base,
                int il) const;

        ggml_tensor * build_hc_post(
                ggml_tensor * x,
                ggml_tensor * residual,
                ggml_tensor * post,
                ggml_tensor * comb,
                int il) const;

        ggml_tensor * build_hc_sinkhorn(
                ggml_tensor * comb,
                int il) const;

        llm_graph_input_kpool * build_inp_kpool(const llama_memory_hybrid_idx_context * mctx_hyb);

        ggml_tensor * build_kda_layer(ggml_tensor * cur, const llama_layer & layer,
                                      llm_graph_input_rs * inp_rs,
                                      int64_t d_conv, int64_t head_dim, int64_t n_head_kda,
                                      int64_t d_inner, int64_t n_seq_tokens, int64_t n_seqs, int il);

        // causal conv1d over one of Q/K/V, qkv selects which third of the conv state row is used
        ggml_tensor * build_kda_conv1d(llm_graph_input_rs * inp_rs, ggml_tensor * conv_states_all, ggml_tensor * conv_state_all,
                                       int64_t qkv, ggml_tensor * x, ggml_tensor * proj_w, ggml_tensor * conv_w,
                                       int64_t d_conv, int64_t head_dim, int64_t n_head_kda, int64_t n_seq_tokens, int64_t n_seqs, int il);

        ggml_tensor * build_kpool_select(ggml_tensor * cur, ggml_tensor * qr, const llama_layer & layer,
                                         const llama_memory_hybrid_idx_context * mctx_hyb, llm_graph_input_kpool * inp_kpool, int il);

        // attention output (cur) and the selection to carry to the next shared layer (sel)
        struct dsa_out {
            ggml_tensor * cur;
            ggml_tensor * sel;
        };

        dsa_out build_dsa_layer(ggml_tensor * cur, const llama_layer & layer,
                                const llama_memory_hybrid_idx_context * mctx_hyb, llm_graph_input_attn_k * inp_attn,
                                llm_graph_input_kpool * inp_kpool, ggml_tensor * prev_sel, int il);

    };

    // the NextN / MTP draft head: one DSA block appended after the trunk
    struct graph_mtp : public graph {
        graph_mtp(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_kimi_linear : public llama_model_base {
    llama_model_kimi_linear(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 32; }

    struct graph : public llm_build_delta_net_base {
        graph(const llm_graph_params & params);

        std::pair<ggml_tensor *, ggml_tensor *> build_kda_autoregressive(
                    ggml_tensor * q,
                    ggml_tensor * k,
                    ggml_tensor * v,
                    ggml_tensor * gk,
                    ggml_tensor * beta,
                    ggml_tensor * state,
                            int   il);

        std::pair<ggml_tensor *, ggml_tensor *> build_kda_chunking(
                    ggml_tensor * q,
                    ggml_tensor * k,
                    ggml_tensor * v,
                    ggml_tensor * gk,
                    ggml_tensor * beta,
                    ggml_tensor * state,
                    ggml_tensor * causal_mask,
                    ggml_tensor * identity,
                    ggml_tensor * diag_mask,
                            int   il);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_step35 : public llama_model_base {
    llama_model_step35(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    struct graph_mtp : public llm_graph_context {
        graph_mtp(const llm_graph_params & params);
    };

    llama_rope_params get_rope_params(const llama_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_spark2_5 : public llama_model_base {
    llama_model_spark2_5(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_k2_horizon : public llama_model_base {
    llama_model_k2_horizon(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);

        ggml_tensor * build_routed_value(const llama_layer & layer, ggml_tensor * cur, int il) const;
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_bienenelfe1 : public llama_model_base {
    llama_model_bienenelfe1(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_domyn_edge : public llama_model_base {
    llama_model_domyn_edge(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    llama_rope_params get_rope_params(const llama_cparams & cparams, int il) const override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

//
// KDA recurrence shared by kimi-linear and glm-dsa (kimi-linear.cpp). cb(tensor, name, il) is a debug-name callback.
//

using llm_kda_cb = std::function<void(ggml_tensor *, const char *, int)>;

// l2_eps_in_sum: q,k are normalised as x*rsqrt(||x||^2 + eps) (fla / HF) instead of x/max(||x||, eps) (ggml_l2_norm).
// q,k [S_k, H, n_tokens, n_seqs], v [S_v, H, ...], gk [S_k, H, ...] (log decay), beta [H, 1, n_tokens, n_seqs] (raw, sigmoid applied here),
// state [S_v, S_v, H, n_seqs]; returns {output [S_v, H, n_tokens, n_seqs], new_state}
std::pair<ggml_tensor *, ggml_tensor *> llm_kda_chunking(
        ggml_context * ctx0, const llm_kda_cb & cb, float eps_norm,
        ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, ggml_tensor * gk, ggml_tensor * beta, ggml_tensor * state,
        ggml_tensor * causal_mask, ggml_tensor * identity, ggml_tensor * diag_mask, int il,
        bool l2_eps_in_sum = false);

// single-token variant of the above
std::pair<ggml_tensor *, ggml_tensor *> llm_kda_autoregressive(
        ggml_context * ctx0, const llm_kda_cb & cb, float eps_norm,
        ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, ggml_tensor * gk, ggml_tensor * beta, ggml_tensor * state, int il,
        bool l2_eps_in_sum = false,
        bool elide_trivial_cont = false); // transposes that only swap a size-1 dim with another become free reshapes (3 CONT nodes fewer, bit-identical)

// depthwise causal conv1d + SiLU for one of q/k/v (qkv = 0/1/2) with the kimi-linear conv-state layout;
// conv_states_all == nullptr skips the write-back of the new conv state
ggml_tensor * llm_kda_causal_conv1d(ggml_cgraph * gf, ggml_context * ctx0, ggml_tensor * conv_states_all, ggml_tensor * conv_state_all,
        int64_t qkv, ggml_tensor * x, ggml_tensor * proj_w, ggml_tensor * conv_w, int64_t d_conv, int64_t head_dim, int64_t n_head,
        int64_t n_seq_tokens, int64_t n_seqs, int64_t n_tokens, int64_t kv_head,
        ggml_tensor ** conv_x_out = nullptr); // optional: [d_conv - 1 + n_seq_tokens, d_inner, n_seqs] old state ++ new inputs

//
// GLM-5.3 (glm-dsa) block builders (glm-dsa.cpp). Separately callable units: the full graph (DSA attention, mHC) is Tasks 4-5.
//

struct glm_graph_ctx {
    const llama_model & model;
    ggml_context * ctx0;
    ggml_cgraph  * gf;
    // optional: names intermediates (llm_graph_context::cb); the DSA layer reports the selected token ids as "glm_dsa_topk" (TEST HOOK
    // for an eval callback: the tensor is only kept in the graph when this is set)
    const std::function<void(ggml_tensor *, const char *, int)> * cb = nullptr;
    // build_lora_mm_id of the graph context (handles LittleBit expert stacks and LoRA adapters); empty falls back to ggml_mul_mat_id
    std::function<ggml_tensor *(ggml_tensor *, ggml_tensor *, ggml_tensor *)> lora_mm_id;
    // position-only tensors shared by every DSA layer of this graph (visibility masks, tail ids, padding...); built by the first DSA
    // layer, see glm_dsa_shared in glm-dsa.cpp. Mutable: the context is passed by const reference.
    mutable std::shared_ptr<struct glm_dsa_shared> dsa_shared;
    // the caller's memory plumbing allows the split-ubatch prefill (one sequence, no speculative snapshot rows, row-range cache writes)
    bool tp_split_ok = false;
};

// optional intermediates, for tests
struct glm_kda_debug {
    ggml_tensor * qkv_conv = nullptr; // [3*d_inner, n_tokens] q|k|v after depthwise conv + SiLU
    ggml_tensor * g        = nullptr; // [head_dim, n_head, n_tokens] forget gate (log decay)
    ggml_tensor * beta     = nullptr; // [n_head, n_tokens] sigmoid(b_proj)
};

// Recurrent state of one KDA layer in the kimi-linear layout (see llm_build_kimi_linear / memory-recurrent).
// All inputs optional: a default-constructed state means "empty state, discard the new state" (single sequence from scratch).
struct glm_kda_state {
    ggml_tensor * conv_state_in   = nullptr; // [n_embd_r, n_seqs] gathered conv state; nullptr = zeros
    ggml_tensor * ssm_state_in    = nullptr; // [n_embd_s, n_seqs] gathered KDA state;  nullptr = zeros
    ggml_tensor * conv_states_all = nullptr; // write-back target for the new conv state (r_l); nullptr = no write-back
    ggml_tensor * ssm_states_all  = nullptr; // write-back target for the new KDA state (s_l);  nullptr = no write-back
    int64_t       kv_head         = 0;       // first row of the target tensors
    int64_t       n_seqs          = 1;       // sequences in u; n_tokens % n_seqs == 0
    // speculative snapshot rows (llama_memory_recurrent::get_n_spec): >= 0 = the recurrence runs token by token and the state
    // after token t (t < n_tokens - 1) is written to row spec_row0 + t of the target tensors (one sequence only); -1 = off
    int64_t       spec_row0       = -1;
    ggml_tensor * ssm_state_out   = nullptr; // [head_dim, head_dim, n_head, n_seqs] new KDA state (set by the builder)
    // set by the caller: also build conv_state_out (the new conv state in the layout of conv_state_in); needs n_seq_tokens > 8 (not the
    // fused decode conv). Used by the split-ubatch prefill, where the second half-batch starts from the first one's state.
    bool          want_state_out  = false;
    ggml_tensor * conv_state_out  = nullptr; // [n_embd_r, n_seqs]
    glm_kda_debug * dbg           = nullptr;
};

// u: [n_embd, n_tokens] (already normalized). Returns the KDA block output including o_proj: [n_embd, n_tokens].
ggml_tensor * build_glm_kda_layer(const glm_graph_ctx & ctx, int layer_idx, ggml_tensor * u, glm_kda_state * st = nullptr);

struct glm_moe_debug {
    ggml_tensor * router_logits = nullptr; // [n_expert, n_tokens] F32
    ggml_tensor * topk_idx      = nullptr; // [n_expert_used, n_tokens] I32 (sorted by biased score)
    ggml_tensor * topk_w        = nullptr; // [1, n_expert_used, n_tokens] normalised and scaled weights
    ggml_tensor * shared_out    = nullptr; // [n_embd, n_tokens]
};

// sigmoid-scored noaux_tc MoE + shared expert (layers >= n_layer_dense_lead): returns routed + shared [n_embd, n_tokens]
ggml_tensor * build_glm_moe(const glm_graph_ctx & ctx, int layer_idx, ggml_tensor * u, glm_moe_debug * dbg = nullptr);

// dense SwiGLU MLP with the GLM clamps (layers < n_layer_dense_lead): [n_embd, n_tokens]
ggml_tensor * build_glm_dense_mlp(const glm_graph_ctx & ctx, int layer_idx, ggml_tensor * u);

// GLM_DSA_MAX_PREFILL_TOKENS (cap on the UNCACHED DSA prefill window; the cached form is bounded by GLM_DSA_MAX_WINDOW_ELEMS) lives in llama-arch.h; arithmetic in glm-dsa.cpp.

// optional intermediates of the DSA layer, for tests
struct glm_dsa_debug {
    ggml_tensor * qr   = nullptr; // [n_lora_q, n_tokens]  q_a_layernorm(q_a_proj(u))
    ggml_tensor * ckv  = nullptr; // [n_lora_kv, n_tokens] kv_a_layernorm(kv_a_proj(u))  (the latent a KV cache stores)
    ggml_tensor * q    = nullptr; // [head_k, n_head, n_tokens]
    ggml_tensor * k    = nullptr; // [head_k, n_head, n_tokens]
    ggml_tensor * v    = nullptr; // [head_v, n_head, n_tokens]
    ggml_tensor * topk = nullptr; // [index_topk + pool - 1, n_tokens] I32, -1 = invalid
};

// DSA cache plumbing of one DSA layer (see the comment block above build_glm_indexer in glm-dsa.cpp for the layout).
// Passing one makes the layer a cached layer: token t of the call sits at position qpos[t], the cache holds positions 0..n_kv-1 in
// cells 0..n_kv-1 (cell index == position), and the call's own tokens are written to the cache before it is read back.
struct glm_dsa_cache {
    // store the call's [n_lora_kv, n_tokens] latent / [2*D+1, n_tokens] indexer pack; each returns a view [n, n_kv] of the cache AFTER the
    // write (a real graph dependency on the write)
    std::function<ggml_tensor *(ggml_tensor * ckv_cur)>  store_ckv;
    std::function<ggml_tensor *(ggml_tensor * pack_cur)> store_pack;
    // split-ubatch prefill: the same writes for the rows [tok0, tok0 + cur->ne[1]) of the ubatch (the index tensors are sliced); the second
    // half's write is ordered after the first one's by the shared cache tensor. Null = this plumbing cannot be split.
    std::function<ggml_tensor *(ggml_tensor * ckv_cur, int64_t tok0)>  store_ckv_at;
    std::function<ggml_tensor *(ggml_tensor * pack_cur, int64_t tok0)> store_pack_at;
    ggml_tensor * qpos = nullptr; // F32 [n_tokens]: position of each token of this call
    // the pack rows are [ik | gate | valid | pk] (3 * D + 1 wide): the pool key of a pool is stored in the row of its LAST token, so the
    // indexer reads it instead of recomputing every pool each step (glm_dsa_pool_cache_enabled; the caller sizes the cache rows)
    bool          pool_keys = false;
    int64_t       n_kv = 0;       // cells read (>= the highest position + 1; cells past it are zero or stale and never visible)
};
using glm_dsa_cache_fn = std::function<void(int layer_idx, glm_dsa_cache & cache)>;

// TEST HOOK: attention path of a cached DSA layer. 0 = auto (gather the selected latents when n_topk_width * n_tokens < n_kv, else expand
// every cached latent and mask), 1 = always gather, 2 = always expand. Both are the same math.
void glm_dsa_set_attn_mode(int mode);
// TEST HOOK: MLA weight absorption at decode (T <= 8, cached): -1 = environment default (LLAMA_GLM_DSA_ABSORB=0 disables), 0 = off, 1 = on.
void glm_dsa_set_absorb(int mode);
// TEST HOOK: MoE router graph shape: -1 = environment default (LLAMA_GLM_ROUTER_FUSION=0 disables), 0 = the old unfused-pattern graph, 1 = the Vulkan-fusable one.
void glm_set_router_fusion(int mode);
// TEST HOOK: KDA decode graph trims (free reshapes instead of CONT copies of size-1 transposes and of an already contiguous o): -1 = environment
// default (LLAMA_GLM_KDA_ELIDE_CONT=0 disables), 0 = off, 1 = on.
void glm_set_kda_elide_cont(int mode);
// fused single-token KDA step (GGML_OP_KDA_STEP): -1 = LLAMA_GLM_KDA_FUSED env (default on), 0 = graph path, 1 = fused
void glm_set_kda_fused(int mode);
// fused q/k/v causal conv + SiLU + conv state (GGML_OP_KDA_CONV, T <= 8): -1 = LLAMA_GLM_KDA_CONV_FUSED env (default on), 0 = graph path, 1 = fused
void glm_set_kda_conv_fused(int mode);
// TEST HOOK: fused sparse latent attention for cached prefill (GGML_OP_DSA_ATTN): -1 = LLAMA_GLM_DSA_SPARSE_ATTN env (default on above a minimum N,
// device permitting), 0 = dense path, 1 = fused op wherever it builds (any N > width, CPU included)
void glm_set_dsa_sparse_attn(int mode);
int64_t glm_dsa_sparse_attn_built(); // fused GGML_OP_DSA_ATTN nodes built so far (tests)
// TEST HOOK: fused indexer head reduction (GGML_OP_DSA_IDX_REDUCE): -1 = LLAMA_GLM_DSA_IDX_REDUCE env (default on, device permitting), 0 = op chain, 1 = fused op (CPU too)
void glm_set_dsa_idx_reduce(int mode);

// DSA indexer. u: [n_embd, n_tokens] normalized block input, qr: [n_lora_q, n_tokens].
// Returns I32 raw token indices [n_topk + pool - 1, n_tokens]: the selected pools expanded to pool_size tokens each (best pool first),
// then the visible tokens of the query's incomplete pool, then -1 padding. -1 marks an invalid entry and may appear anywhere.
// n_topk = 0 uses hparams.index_topk; a smaller value is a TEST HOOK that shrinks the token budget (pools selected = n_topk / pool_size).
// Single sequence from an empty state (token i has position i).
ggml_tensor * build_glm_indexer(const glm_graph_ctx & ctx, int layer_idx, ggml_tensor * u, ggml_tensor * qr, int64_t n_topk = 0);

// DSA attention block (NoPE MLA expanded to full multi-head, sparse mask from the indexer). Returns [n_embd, n_tokens] including o_proj.
// n_topk: see build_glm_indexer.
// cache: nullptr = uncached (single sequence from position 0, whole prompt in this call); else the cached form (glm_dsa_cache).
ggml_tensor * build_glm_dsa_layer(const glm_graph_ctx & ctx, int layer_idx, ggml_tensor * u, glm_dsa_debug * dbg = nullptr, int64_t n_topk = 0,
        const glm_dsa_cache * cache = nullptr);

// mHC residual (HF Glm5NextTextHyperConnection). X is the hc_mult-stream state [n_embd, hc_mult, n_tokens] (stream-major, as HF's
// [S, hc_mult, hidden]). fn [hc_mult*n_embd, (2+hc_mult)*hc_mult], base [(2+hc_mult)*hc_mult], scale [3] (pre, post, comb).
struct glm_mhc_weights {
    ggml_tensor * u;    // [n_embd, n_tokens] sum_n pre[n] * X[:, n]; the block's own RMSNorm is the CALLER's job (HF applies it after the collapse)
    ggml_tensor * post; // [hc_mult, n_tokens]
    ggml_tensor * pre;  // [hc_mult, n_tokens] collapse weights (exposed for tests)
    ggml_tensor * C;    // [hc_mult (j), hc_mult (i), n_tokens]: element C[i, j] of HF's comb matrix at ne0 = j, ne1 = i. Rows and columns both sum to ~1
    ggml_tensor * packed = nullptr; // fused path only: the GGML_OP_MHC_PRE result (u, then per token pre, post, C), input of ggml_mhc_post
};
// Fused (GGML_OP_MHC_PRE) unless the environment sets LLAMA_GLM_MHC_FUSED=0; read at every call, so one process can build both.
bool glm_mhc_fused_enabled();
// fn_split: optional chunk-major copy of fn (layer.hc_*_fn_split) for the split-K T = 1 mat-vec of the fused path
glm_mhc_weights build_glm_mhc_pre(const glm_graph_ctx & ctx, ggml_tensor * X, ggml_tensor * fn, ggml_tensor * base, ggml_tensor * scale, ggml_tensor * fn_split = nullptr);
// split-K mHC mat-vec: -1 = LLAMA_GLM_MHC_SPLITK env (default 4 chunks), 0 = single mat-vec, 1 = on (when the split weights exist)
void glm_set_mhc_splitk(int mode);
// TEST HOOK: share the position-only DSA indexer tensors across layers (default on; env LLAMA_GLM_DSA_SHARED=0 = off). -1 = env.
void glm_set_dsa_shared(int mode);
// TEST HOOK: fuse the clamped SwiGLU (CLAMP, CLAMP, SILU, MUL) into one GGML_GLU_OP_SWIGLU_LIMIT (default on; env LLAMA_GLM_SWIGLU_FUSED=0). -1 = env.
void glm_set_swiglu_fused(int mode);
// TEST HOOK: fold the KDA forget-gate chain (ADD, MUL, NEG, SIGMOID, SCALE) into the KDA_STEP op (default on; env LLAMA_GLM_KDA_GATE_FUSED=0). -1 = env.
void glm_set_kda_gate_fused(int mode);
// the two explicit forms; the unrolled one is the reference graph of ~230 small ggml ops
glm_mhc_weights build_glm_mhc_pre_unrolled(const glm_graph_ctx & ctx, ggml_tensor * X, ggml_tensor * fn, ggml_tensor * base, ggml_tensor * scale);
glm_mhc_weights build_glm_mhc_pre_fused(const glm_graph_ctx & ctx, ggml_tensor * X, ggml_tensor * fn, ggml_tensor * base, ggml_tensor * scale, ggml_tensor * fn_split = nullptr);

// X'[:, j] = post[j] * a + sum_i C[i, j] * X[:, i]; a: [n_embd, n_tokens] block output. Returns [n_embd, hc_mult, n_tokens].
ggml_tensor * build_glm_mhc_post(const glm_graph_ctx & ctx, ggml_tensor * X, ggml_tensor * a, ggml_tensor * post, ggml_tensor * C);
// same, from build_glm_mhc_pre's result: GGML_OP_MHC_POST when w.packed is set, else the unrolled graph above
ggml_tensor * build_glm_mhc_post(const glm_graph_ctx & ctx, ggml_tensor * X, ggml_tensor * a, const glm_mhc_weights & w);

// hyper-connection head: unweighted mean over the streams -> [n_embd, n_tokens]. The caller applies output_norm and the lm head.
ggml_tensor * build_glm_hc_head(const glm_graph_ctx & ctx, ggml_tensor * X);

// Full GLM-5.3 forward. inp_embd: [n_embd, n_tokens] F32 token embeddings; the function expands them to
// hc_mult identical streams, runs every layer (mHC -> attn_norm -> KDA or DSA block -> mHC, mHC -> ffn_norm -> dense MLP or MoE -> mHC),
// then hc_head (mean over the streams) -> output_norm -> lm head. inp_out_ids (optional, I32) selects the rows that get logits.
// kda_state(il, st) fills the recurrent-state plumbing of KDA layer il (null = empty state, nothing written back).
// Without dsa_cache the DSA layers have no cache: the call must hold the whole sequence from position 0 (GLM_DSA_MAX_PREFILL_TOKENS);
// with it, ubatches continue the sequence (the KDA state is carried by kda_state).
// Returns the logits [n_vocab, n_out]; dbg->hidden is the output_norm result [n_embd, n_out].
struct glm_model_debug {
    ggml_tensor * hidden          = nullptr; // [n_embd, n_out] output_norm(hc_head(streams)), what lm_head consumes
    ggml_tensor * hidden_pre_norm = nullptr; // [n_embd, n_out] hc_head(streams) before output_norm (the MTP head's h input)
};
using glm_kda_state_fn = std::function<void(int layer_idx, glm_kda_state & st)>;
// dsa_cache(il, c) fills the cache plumbing of DSA layer il (null = uncached layers: the whole prompt in one call).
ggml_tensor * build_glm_model_graph(const glm_graph_ctx & ctx, ggml_tensor * inp_embd, ggml_tensor * inp_out_ids,
        const glm_kda_state_fn & kda_state = nullptr, glm_model_debug * dbg = nullptr, const glm_dsa_cache_fn & dsa_cache = nullptr);

// GLM-5.3 MTP head (one NextN layer il): tok_embd = embeddings of t_{i+1} [n_embd, T], h = main-model hidden h_i [n_embd, T] (pre
// output_norm); returns logits of t_{i+2} for the inp_out_ids rows and, in *hidden_out, the block output of those rows (for chaining).
ggml_tensor * build_glm_mtp_head(const glm_graph_ctx & ctx, int il, ggml_tensor * tok_embd, ggml_tensor * h, ggml_tensor * inp_out_ids,
        const glm_dsa_cache * cache, ggml_tensor ** hidden_out = nullptr);

// graph context wiring build_glm_model_graph into the model: token embedding, hybrid memory (recurrent KDA state + DSA cache), outputs.
struct llm_build_glm_dsa : public llm_build_mamba_base {
    llm_build_glm_dsa(const llama_model & model, const llm_graph_params & params);

    const llama_model & model;
};

//
// DeepSeek V4 Flash (deepseek4.cpp) block builders. Separately callable units; the full graph is a later task.
//

// Task 15 fusions: a bit mask, every bit has its own kill switch. LLAMA_DSV4_FUSED=0 turns all of them off (the Task 13 graph);
// LLAMA_DSV4_FUSE_<NAME>=0 turns one off. Read once per graph build, identical on every rank.
enum {
    DSV4_FUSE_SWIGLU   = 1,    // GLU swiglu_limit node instead of clamp / clamp / silu / mul (routed and shared expert)
    DSV4_FUSE_MOESUM   = 2,    // one weighted-sum node over the routed experts instead of mul + n_used views + adds
    DSV4_FUSE_HADAMARD = 4,    // the indexer's Hadamard rotation as ONE GGML_OP_FWHT node instead of the 7-stage butterfly (widths >= 32)
    DSV4_FUSE_VIEWS    = 8,    // no ggml_cont of the strided tail / nope views around the tail RoPE (ROPE and CONCAT read strided rows)
    DSV4_FUSE_IDXSCORE = 16,   // Task 15B: ONE GGML_OP_DSV4_IDX_SCORE node (relu(q.k) head-weighted sum + mask) instead of mul_mat / relu / mul / permute-cont / sum_rows / add over [n_vis, n_head, T]
    DSV4_FUSE_TOPK     = 32,   // Task 15B: ONE GGML_OP_DSV4_TOPK node (sorted, lowest-index ties) instead of the full argsort of the n_vis columns + a view
    DSV4_FUSE_ALL      = 63,
};
const int DSV4_FUSE_COUNT = 6;
const char * const DSV4_FUSE_NAMES[] = { "SWIGLU", "MOESUM", "HADAMARD", "VIEWS", "IDXSCORE", "TOPK" };
// `fused_env` = value of LLAMA_DSV4_FUSED, `item_env(i)` = value of LLAMA_DSV4_FUSE_<name of bit i>; nullptr = unset. "0" disables, anything else keeps.
int dsv4_fuse_parse(const char * fused_env, const char * const * item_env);
// the environment's mask (reads the variables)
int dsv4_fuse_from_env();

struct dsv4_graph_ctx {
    const llama_model & model;
    ggml_context * ctx0;
    ggml_cgraph  * gf;
    // true: one GGML_OP_MHC_PRE / GGML_OP_MHC_POST node pair (shared with glm-dsa) instead of the ~230-node plain graph
    bool fused_mhc = true;
    // tensor parallelism (null = single process): the attention output (row-parallel wo_b) and the MoE sum (routed + shared, split on ff) are partial sums
    // that are all-reduced per layer, and the vocab-split logits are all-gathered to rank 0. Every other op is replicated and runs on every rank.
    struct tp_graph_state * tp = nullptr;
    // expert parallelism (training, src/llama-ep.h; null = every expert is local): the routed experts of the model are this rank's shard, the tokens travel to their owners
    // (all-to-all) and back. Mutually exclusive with `tp`.
    struct ep_state * ep = nullptr;
    // activation-quantization simulation of the reference (model.py applies act_quant / fp4_act_quant IN PLACE to the KV nope dims, the compressed entries and the
    // indexer q / keys; the checkpoint is quantization-aware trained): a DSV4_ACT_SIM_* bit mask. -1 (default) = dsv4_act_sim_from_env(): the model's behaviour is
    // fp8 + fp4 ON; LLAMA_DSV4_ACT_SIM=none|fp8|fp4|fp8+fp4 is the kill switch. Read once per graph build; a pure function of (env, model), identical on every rank.
    int act_sim = -1;
    // DSV4_FUSE_* mask; -1 (default) = dsv4_fuse_from_env(). Resolved once per model graph build (build_dsv4_model_graph).
    int fuse = -1;
    // TEST ONLY (Task 14 sensitivity mutation): 0 = off, 1 / 2 = skip all-reduce #1 (attention) / #2 (MoE) in every layer; -1 (default) = resolved from the environment
    // (dsv4_test_skip_ar_parse). Never set by production code.
    int test_skip_ar = -1;
    // MEASUREMENT ONLY (Task 23A, LLAMA_DSV4_EXPERT_LOG=1 on rank 0): when set, build_dsv4_moe appends each layer's selected-expert ids (a contiguous
    // I32 [n_used, T] copy) so the context can log the distinct experts per layer of every ubatch. Null in production: no extra node.
    std::vector<std::pair<int, ggml_tensor *>> * moe_idx = nullptr;
    // TRAINING (LoRA, Phase 1): the graph is built for backward. Every fused op without a backward is replaced by its plain equivalent (fuse mask 0, fused_mhc off, whatever the
    // environment says), the attention reads no ring state (the whole sequence is one ubatch from position 0: window keys are the ubatch's own rows, compressed entries come from
    // the compressor output directly), the router weights are gathered through a differentiable one-hot, and build_dsv4_model_graph needs only the per-layer INPUT tensors of
    // dsv4_train_make_inputs() in `states`, never a memory object.
    bool training = false;
    // build_lora_mm of the graph context: y = W x + the adapters' B A x for the weight W. Empty: a plain ggml_mul_mat (no adapter attached).
    std::function<ggml_tensor *(ggml_tensor * w, ggml_tensor * x)> lora_mm;
    // build_lora_mm_id of the graph context: y = mul_mat_id(W, x, ids) + the adapters' B A x (an adapter on a routed-expert tensor is shared by all experts). Empty: a plain mul_mat_id.
    std::function<ggml_tensor *(ggml_tensor * w, ggml_tensor * x, ggml_tensor * ids)> lora_mm_id;
};

enum { DSV4_ACT_SIM_FP8 = 1, DSV4_ACT_SIM_FP4 = 2 };
// LLAMA_DSV4_ACT_SIM: unset / "" / "fp8+fp4" -> both (the default); "none" -> 0; "fp8" -> FP8; "fp4" -> FP4 (tests); anything else throws (a typo must not silently
// change the numerics). `value` is the environment value (nullptr = unset).
int dsv4_act_sim_parse(const char * value);
// LLAMA_DSV4_TEST_SKIP_AR (unset / "" / "0" -> 0; "1" / "2" -> that all-reduce is skipped). It is a test-only mutation hook: a value other than 0 is REJECTED (throws) unless
// LLAMA_DSV4_TEST_ONLY is set to a non-empty value (`test_only`), and a value that is not 0 / 1 / 2 throws. Must be identical on every rank (checked at the bring-up).
int dsv4_test_skip_ar_parse(const char * skip, const char * test_only);
int dsv4_test_skip_ar_resolved();   // from this process's environment
int dsv4_act_sim_mode(const dsv4_graph_ctx & g);   // g.act_sim when >= 0, else the environment
const char * dsv4_act_sim_name(int mode);          // the resolved mask as the canonical value: none | fp8 | fp4 | fp8+fp4
// block sizes of the simulations: fp8 over the nope dims (64, or the gcd with 64 when the width is not a multiple of it: tiny test models), fp4 over the indexer rows
constexpr int DSV4_FP4_BLOCK = 32;
int dsv4_fp8_block(int64_t nope_width);

// one mHC mix: fn [hc*n_embd, (2+hc)*hc] (ggml order, ne0 = input), base [(2+hc)*hc] (hc_head: [hc]), scale [3] (hc_head: [1])
struct dsv4_hc_weights {
    ggml_tensor * fn    = nullptr;
    ggml_tensor * base  = nullptr;
    ggml_tensor * scale = nullptr;
};

// result of the collapse. x: [n_embd, n_tokens] (the caller applies attn_norm / ffn_norm), post: [hc, n_tokens],
// comb: [hc (j), hc (i), n_tokens] (element comb[i, j] of the reference at ne0 = j, ne1 = i; columns sum to 1, rows to ~1).
struct dsv4_hc {
    ggml_tensor * x    = nullptr;
    ggml_tensor * pre  = nullptr;   // V4.1 pipelined mHC: [hc, n_tokens] pre mix yielded for the NEXT sublayer
    ggml_tensor * post = nullptr;
    ggml_tensor * comb = nullptr;
    ggml_tensor * packed = nullptr; // fused path only: the GGML_OP_MHC_PRE result, input of ggml_mhc_post
};

// the indexer's Hadamard rotation of x [d, ...] exactly as the graph builds it (one FWHT node when DSV4_FUSE_HADAMARD, else the butterfly); for tests
ggml_tensor * dsv4_hadamard_probe(const dsv4_graph_ctx & g, ggml_tensor * x);

// the RoPE of one layer class (ratio 0: no YaRN, rope_theta; 4 / 128: compress_rope_theta + YaRN) applied to x [n_rot, n_head, n_tokens]; for tests
ggml_tensor * dsv4_rope_probe(ggml_context * ctx0, ggml_tensor * x, ggml_tensor * pos, const llama_hparams & hp, uint32_t ratio);

// X: [n_embd, hc, n_tokens] contiguous F32 residual streams. il is for diagnostics only (the weights come in w).
dsv4_hc build_dsv4_hc_pre(const dsv4_graph_ctx & g, int il, ggml_tensor * X, const dsv4_hc_weights & w);
// returns [n_embd, hc, n_tokens]: post[j] * sub_out + sum_i comb[i, j] * X[:, i]. sub_out: [n_embd, n_tokens]
ggml_tensor * build_dsv4_hc_post(const dsv4_graph_ctx & g, ggml_tensor * sub_out, ggml_tensor * X, const dsv4_hc & h);
// final head mix (no Sinkhorn): fn [hc*n_embd, hc], base [hc], scale [1]. Returns [n_embd, n_tokens]; the caller applies the output norm.
ggml_tensor * build_dsv4_hc_head(const dsv4_graph_ctx & g, ggml_tensor * X, const dsv4_hc_weights & w);
// V4.1 pipelined mHC collapse: sum_n pre_mix[n, t] * X[:, n, t] -> [n_embd, T]. pre_mix == nullptr means initial one-hot [1, 0, ..., 0] (slice 0).
ggml_tensor * build_dsv4_hc_collapse(ggml_context * ctx0, ggml_tensor * X, ggml_tensor * pre_mix);
// V4.1 Engram layer: lookup hash_ids in engram_embed (+ TP mask & allreduce), wkv, normalized dot product + signed-sqrt sigmoid gate + add to X.
ggml_tensor * build_dsv4_engram(const dsv4_graph_ctx & g, int il, ggml_tensor * X, ggml_tensor * hash_ids, ggml_tensor * tp_mask = nullptr);
// x * rsqrt(mean(x^2) + hparams.f_norm_rms_eps) * weight (attn_norm, ffn_norm, q/kv norms, output norm)
ggml_tensor * build_dsv4_norm(const dsv4_graph_ctx & g, ggml_tensor * x, ggml_tensor * weight);

// ---- DeepSeek V4 Compressor / Indexer (compressed layers, ratio 4 and 128) ----
//
// Compressed entry b pools the tokens of block b (positions b*ratio .. b*ratio+ratio-1; ratio 4 also pools the previous block's other channel
// half, "overlap", model.py:285-383). Entries are POSITION ADDRESSED: entry b lives in column b of `out`, so nothing depends on how the
// prompt was cut into ubatches. A block that is still incomplete is held, as its raw rows, in `ring` until its last token arrives.
//
// ring  [2*coff*d, coff*ratio]: slot (p % (coff*ratio)) holds position p's kv (coff*d rows) then its score + ape[p % ratio] (coff*d rows).
//       coff = 2 for ratio 4, else 1. It always holds the last coff*ratio positions (the previous block and the open block for ratio 4).
// out   [d, n_comp_max + 1]: pooled, normed, roped entries; column n_comp_max is a scratch column for the unused block slots of a ubatch.
//       Memory: (n_ctx / ratio + 1) * d * 4 bytes per layer (F32): 128 MiB at 256k context for a ratio-4 main compressor (d = 512), 4 MiB
//       for ratio 128, 16 MiB for the indexer's (d = 128).
// The graph attends the compressed entries it reads from the result of its own set_rows write (a true data dependency, no ordering by luck).
struct dsv4_comp_state {
    int64_t       ratio      = 0;
    int64_t       head_dim   = 0;    // d
    int64_t       n_comp_max = 0;
    ggml_tensor * ring       = nullptr;   // persistent, zero-initialised
    ggml_tensor * out        = nullptr;   // persistent, zero-initialised
    ggml_tensor * written    = nullptr;   // set by build_dsv4_compressor: the set_rows result (a view of `out`) later readers must use
};

// Per-ubatch inputs of a compressed layer (ubatch of n tokens at positions pos0 .. pos0 + n - 1). Shapes only depend on (ratio, n):
// nb = ceil(n / ratio) block slots, rows = coff * ratio. Unused block slots gather ring slot 0 (finite) and write the scratch column.
struct dsv4_comp_inputs {
    ggml_tensor * pos        = nullptr;   // I32 [n]            absolute positions of the ubatch (the layer's `pos`; set by build_dsv4_attn_layer)
    ggml_tensor * ape_idx    = nullptr;   // I32 [n]            p % ratio
    ggml_tensor * gather_idx = nullptr;   // I32 [rows * nb]    row k of block slot j -> column of [ring (rows) ; ubatch (n)]
    ggml_tensor * pool_mask  = nullptr;   // F32 [rows, nb]     additive on the pooling logits: -inf for positions before 0 (block 0 overlap half)
    ggml_tensor * comp_pos   = nullptr;   // I32 [nb]           position of the first token of the block (RoPE of the entry)
    ggml_tensor * write_idx  = nullptr;   // I64 [nb]           entry index b, scratch column for unused slots
    ggml_tensor * ring_idx   = nullptr;   // I64 [min(n, rows)] ring slot of each of the LAST min(n, rows) tokens
    ggml_tensor * vis_mask   = nullptr;   // F32 [n_vis, n]     additive: 0 when entry s is complete at the query's position ((q + 1) / ratio > s), else -inf
    ggml_tensor * vis_len    = nullptr;   // I32 [n]            V4.1 candidate blocks: exact (q + 1) / ratio per query
    int64_t       n_vis      = 0;         // WIDTH of the entry view and of vis_mask: the entries complete after this ubatch, (pos0 + n) / ratio (0: no compressed
                                              // entry exists yet), or the bucket >= that of the graph-shape contract (columns >= the complete entries are -inf in vis_mask)
};

struct dsv4_comp_host_inputs {
    int64_t nb = 0, rows = 0, n_vis = 0, ring_cap = 0;
    int64_t n_pad = 0;   // width of the entry view / vis_mask the graph uses: n_vis, or the bucket the caller asked for (>= n_vis)
    std::vector<int32_t> ape_idx, gather_idx, comp_pos, vis_len;
    std::vector<float>   pool_mask, vis_mask;
    std::vector<int64_t> write_idx, ring_idx;
};
// ring_cap (0: rows): capacity of the Compressor ring, >= rows. Position p lives at slot p % ring_cap, so a ring of rows + R slots keeps the last R
// positions beyond the pooling window (the V4 memory class uses that for exact rollback, see llama-memory-dsv4.h).
// n_pad (0: exact, = the number of complete entries): width of vis_mask and of the entry view the graph reads, a bucket >= n_vis (the extra columns are -inf in
// vis_mask). The model graph passes dsv4_vis_pad() so the shape depends on the bucket, not on pos0 (see below).
dsv4_comp_host_inputs dsv4_comp_make_inputs(int64_t ratio, int64_t n_comp_max, int64_t pos0, int64_t n, int64_t ring_cap = 0, int64_t n_pad = 0);

// ---- graph-shape contract ----
// The shape of the per-ubatch graph is a deterministic function of (n, pos0 only through the buckets below): every TP rank builds the identical graph and a
// backend's command reuse survives until a bucket boundary. The compressed entries a layer reads are padded to
//     dsv4_vis_pad = 0 if n_vis == 0 (no compressed branch), else min(n_comp_max, max(min_bucket, next_pow2(n_vis))),     n_vis = (pos0 + n) / ratio,
// with min_bucket = next_pow2(index_topk) for the ratio-4 class (so the indexer's k = min(topk, width) is the constant min(topk, n_comp_max)) and
// DSV4_VIS_MIN_BUCKET for ratio 128. The padded columns are masked (-inf additive) and hold finite entries, so they contribute exactly 0.
static constexpr int64_t DSV4_VIS_MIN_BUCKET = 16;   // smallest padded width of the ratio-128 class
int64_t dsv4_vis_min_bucket(uint32_t ratio, int64_t n_topk);
int64_t dsv4_vis_pad(int64_t n_vis, int64_t n_comp_max, int64_t min_bucket);
// TEST-ONLY hook (never call it in production code): false = exact legacy shapes (width = n_vis, k = min(topk, n_vis), no compressed branch while n_vis == 0). Default true.
void dsv4_set_vis_padding(bool on);
bool dsv4_vis_padding();
// the shape-determining part of a ubatch's graph: the ubatch size and the padded width of each compressed class (index 0: ratio 4, 1: ratio 128)
struct dsv4_graph_key {
    int64_t n = 0;
    int64_t pad[2] = { 0, 0 };
    bool operator==(const dsv4_graph_key & o) const { return n == o.n && pad[0] == o.pad[0] && pad[1] == o.pad[1]; }
    bool operator!=(const dsv4_graph_key & o) const { return !(*this == o); }
};
// Several sequences in one ubatch (Task 25A): the shape of the graph is the list of (slot, rows, padded entry widths) of its sequences, in row order (the slot is part of it:
// the graph's views of the persistent tensors are at the slot's offset). A one-sequence ubatch of slot 0 is the dsv4_graph_key above and nothing else.
struct dsv4_graph_group_key {
    int32_t slot = 0;
    dsv4_graph_key key;
    bool operator==(const dsv4_graph_group_key & o) const { return slot == o.slot && key == o.key; }
};
// comp_max4 / comp_max128: entry capacity of each class (0: no layer of that class); everything else is a function of (pos0, n)
dsv4_graph_key dsv4_graph_key_of(int64_t pos0, int64_t n, int64_t comp_max4, int64_t comp_max128, int64_t n_topk);

// ---- DeepSeek V4 attention (window-only layers, and compressed layers through the Compressor / Indexer above) ----
//
// State of ONE attention layer across ubatches. The window ring holds K == V of the single KV head (post kv_norm, post RoPE) of the last
// n_window positions at slot (position % n_window): 128 in production, 16 in the tiny tests so it wraps. The graph attends over
// [ring (n_window slots) ; the ubatch's own kv (n_tokens)] under `mask`, then writes the ubatch into the ring with GGML_OP_SET_ROWS.
// The per-ubatch inputs are produced on the host by dsv4_attn_make_inputs() and uploaded by the caller before compute.
// Several sequences in one ubatch, BATCHED attention core (Task 25B, design build tasks B3 / B4; the default for n_seq_max > 1, LLAMA_DSV4_MS_UNROLLED=1 keeps the
// per-sequence unrolled core of Task 25A). The B sequences of the ubatch are padded to Tmax rows each: query / key / value tensors carry a trailing [.., Tmax, B] layout, the
// persistent slabs ([.., cap, n_seq_max], the slot as the last dimension) are read through host-built row indices (slot * cap + row), so the graph's node count does not
// depend on B and the slots of a ubatch need not be adjacent. Every index tensor is a per-ubatch input shared by all layers; one set per ratio class (index 0: ratio 4,
// 1: ratio 128). Padded rows (t >= n of their sequence) read their sequence's first row, attend one key, and are never unpacked or written.
struct dsv4_batch_class_inputs {
    int64_t       ratio = 0;
    int64_t       n_pad = 0;                // padded entry width (the max of the sequences' dsv4_vis_pad); 0 = no compressed branch in this ubatch
    int64_t       nb    = 0;                // block slots of all sequences, sum of ceil(n_s / ratio)
    ggml_tensor * ape_idx     = nullptr;    // I32 [T]                    p % ratio of every packed row
    ggml_tensor * ring_gather = nullptr;    // I32 [cap * B]              row of the flat ring slab [2cd, cap * n_seq_max]: slot_b * cap + r
    ggml_tensor * gather_idx  = nullptr;    // I32 [rows * nb]            row of X = [gathered rings (cap * B) ; packed new rows (T)]
    ggml_tensor * pool_mask   = nullptr;    // F32 [rows, nb]
    ggml_tensor * comp_pos    = nullptr;    // I32 [nb]
    ggml_tensor * write_idx   = nullptr;    // I64 [nb]                   row of the flat entry slab [d, (n_comp_max + 1) * n_seq_max] (slot_b * (n_comp_max + 1) + entry, scratch column per slot)
    ggml_tensor * ring_src    = nullptr;    // I32 [n_ring]               row of X holding each ring write
    ggml_tensor * ring_dst    = nullptr;    // I64 [n_ring]               row of the flat ring slab
    ggml_tensor * vis_mask    = nullptr;    // F32 [n_pad, Tmax * B]      (null when n_pad == 0)
    ggml_tensor * vis_len     = nullptr;    // I32 [Tmax * B]             V4.1 candidate blocks: exact (q + 1) / ratio per padded row
    ggml_tensor * ent_gather  = nullptr;    // I32 [n_pad * B]            row of the flat entry slab: slot_b * (n_comp_max + 1) + j (dense ratio-128 keys; the plain indexer's keys)
    ggml_tensor * ent_off     = nullptr;    // F32 [1, Tmax * B]          slot_b * (n_comp_max + 1) of each padded row (the ratio-4 top-k -> slab row offset)
    ggml_tensor * slots       = nullptr;    // I32 [B]                    slot of each sequence (the batched indexer score op)
};

struct dsv4_batch_inputs {
    int64_t       B = 0, Tmax = 0;
    ggml_tensor * pack_idx   = nullptr;     // I32 [Tmax * B]             packed row of each padded row
    ggml_tensor * unpack_idx = nullptr;     // I32 [T]                    padded row (b * Tmax + t) of each packed row
    ggml_tensor * win_gather = nullptr;     // I32 [W * B]                row of the flat window slab [hd, W * n_seq_max]
    ggml_tensor * win_mask   = nullptr;     // F32 [W + Tmax, Tmax * B]   per sequence, keys [its ring ; its padded rows]
    ggml_tensor * win_src    = nullptr;     // I32 [n_win]                row of the flat keys [hd, (W + Tmax) * B] holding each ring write
    ggml_tensor * win_dst    = nullptr;     // I64 [n_win]                row of the flat window slab
    dsv4_batch_class_inputs cls[2];
};

// Host side of dsv4_batch_inputs for one ubatch: the sequences (row ranges, slots, positions) and the static geometry. Pure function (the graph-shape contract: the shapes
// are a function of B, the row counts and the padded widths only, never of the slots or of the positions inside a bucket).
struct dsv4_batch_class_geo {
    int64_t ratio = 0, n_comp_max = 0, ring_cap = 0, n_topk = 0;
};
struct dsv4_batch_host_class {
    int64_t n_pad = 0, nb = 0, rows = 0;
    std::vector<int32_t> ape_idx, ring_gather, gather_idx, comp_pos, ring_src, ent_gather, slots, vis_len;
    std::vector<float>   pool_mask, vis_mask, ent_off;
    std::vector<int64_t> write_idx, ring_dst;
};
struct dsv4_batch_host_inputs {
    int64_t B = 0, Tmax = 0, T = 0;
    std::vector<int32_t> pack_idx, unpack_idx, win_gather, win_src, pos, neg_pos;
    std::vector<float>   win_mask;
    std::vector<int64_t> win_dst;
    std::vector<dsv4_batch_host_class> cls;   // one per geometry class, same order
};
struct dsv4_seq_group;
dsv4_batch_host_inputs dsv4_batch_make_inputs(const std::vector<dsv4_seq_group> & groups, int64_t win, int64_t win_cap, const std::vector<dsv4_batch_class_geo> & classes);

struct dsv4_attn_state {
    int64_t       n_window = 0;
    ggml_tensor * win_kv   = nullptr;   // [head_dim, n_window] F32, persistent, zero-initialised, written by the graph

    // per-ubatch inputs (n = n_tokens of the ubatch)
    ggml_tensor * pos      = nullptr;   // I32 [n]            absolute positions (RoPE of q and kv)
    ggml_tensor * neg_pos  = nullptr;   // I32 [n]            -pos (inverse RoPE of the attention output)
    ggml_tensor * mask     = nullptr;   // F32 [n_window + n, n]  additive: 0 attend, -inf not (key order: ring slots, then the ubatch)
    ggml_tensor * ring_idx = nullptr;   // I64 [min(n, n_window)] ring slot of each of the LAST min(n, n_window) tokens of the ubatch

    // ---- Compressed layers (ratio 4 / 128); all null / empty for ratio-0 layers ----
    dsv4_comp_inputs comp_in;   // per-ubatch inputs shared by the layer's compressors and the indexer (host: dsv4_comp_make_inputs)
    dsv4_comp_state  comp;      // the layer's Compressor (head_dim rows, attended in addition to the window)
    dsv4_comp_state  idx;       // the Indexer's own Compressor (index_head_dim rows, ratio 4 only)
    int64_t          n_topk = 0;  // Indexer top-k setting (index_topk, 512 in the model); the graph uses min(n_topk, n_vis)
    ggml_tensor *    dbg_topk = nullptr;  // OUT: the indexer's selection of this ubatch (I32 [k, T], best first), set by build_dsv4_attn_layer for a ratio-4 layer that has entries; read only by the dump hook

    // ---- several sequences in one ubatch (Task 25A) ----
    // Empty: the ubatch is ONE sequence and everything above is its state (the single-sequence graph). Otherwise the ubatch's rows are the concatenation of the sequences in
    // `groups` (row ranges): the per-row inputs pos / neg_pos are [T] over all rows, win_kv / comp.* / idx.* above are the persistent tensors of ALL slots (3-D, the slot as the
    // last dimension) and each group reads / writes its own slot through views. Each group has its own mask / ring / compressor inputs (comp_in.pos is unused: the layer
    // slices `pos`). Only the attention core is per sequence; everything row-wise runs on the packed rows.
    struct group_t {
        int32_t       slot = 0;
        int64_t       row0 = 0, n = 0;        // rows [row0, row0 + n) of the ubatch
        ggml_tensor * mask = nullptr;         // F32 [n_window + n, n]
        ggml_tensor * ring_idx = nullptr;     // I64 [min(n, n_window)]
        dsv4_comp_inputs comp_in;             // this sequence's compressor inputs of the layer's class
    };
    std::vector<group_t> groups;
    // non-null: the batched core (Task 25B) over the sequences described there; `groups` is then empty. pos / neg_pos stay the packed per-row inputs.
    const dsv4_batch_inputs * batch = nullptr;
};

// host-side per-ubatch inputs of dsv4_attn_state for tokens at absolute positions pos0 .. pos0 + n - 1 (position p lives in ring slot p % win;
// before this ubatch the ring holds the positions max(0, pos0 - win) .. pos0 - 1). Query q attends the keys with q - win < p <= q.
struct dsv4_attn_host_inputs {
    std::vector<int32_t> pos, neg_pos;
    std::vector<float>   mask;       // [win + n][n], ne0 fastest
    std::vector<int64_t> ring_idx;   // [min(n, win)]
};
// cap (0: win): capacity of the ring (slot of position p = p % cap, cap >= win); the attended window stays `win` (the mask), keys are [cap ring slots ; n].
dsv4_attn_host_inputs dsv4_attn_make_inputs(int64_t win, int64_t pos0, int64_t n, int64_t cap = 0);

// ---- training graph inputs (dsv4_graph_ctx::training) ----
// The training graph is stateless: ONE sequence, positions 0 .. n - 1, the whole sequence in one ubatch. Its per-layer inputs are
//   pos / neg_pos  I32 [n]           RoPE positions and their negatives
//   mask           F32 [n, n]        window attention: query t attends the keys t - win < j <= t (the keys are the ubatch's own rows; there is no ring)
//   comp_in        (compressed layers) the compressor / indexer inputs of dsv4_comp_make_inputs, cut to the n / ratio COMPLETE blocks, gather indices pointing into the
//                  ubatch rows themselves: ape_idx I32 [n], gather_idx I32 [rows * nb], pool_mask F32 [rows, nb], comp_pos I32 [nb], vis_mask F32 [nb, n], n_vis = nb
// All layers of one ratio class share one set (like the inference graph), so this is 4 + 2 * 5 tensors for the model, not per layer.
struct dsv4_train_inputs {
    struct cls_t {
        int64_t       ratio = 0, n_vis = 0;
        ggml_tensor * ape_idx = nullptr, * gather_idx = nullptr, * pool_mask = nullptr, * comp_pos = nullptr, * vis_mask = nullptr;
    };
    ggml_tensor * pos = nullptr, * neg_pos = nullptr, * mask = nullptr;
    cls_t cls[2];   // 0: ratio 4, 1: ratio 128 (ratio == 0: the class has no layer in the model or no complete block in n tokens)
};
struct dsv4_train_host_inputs {
    std::vector<int32_t> pos, neg_pos;
    std::vector<float>   mask;                                    // [n][n]
    struct cls_t {
        int64_t n_vis = 0;
        std::vector<int32_t> ape_idx, gather_idx, comp_pos;
        std::vector<float>   pool_mask, vis_mask;
    } cls[2];
};
dsv4_train_host_inputs dsv4_train_make_host_inputs(const llama_hparams & hp, int64_t n);
// creates the input tensors in ctx0 (marked as inputs) and points states[il] (il < hp.n_layer) at them; states[il].win_kv / comp.ring / comp.out stay null
dsv4_train_inputs dsv4_train_make_inputs(ggml_context * ctx0, const llama_hparams & hp, int64_t n, dsv4_attn_state * states);
// the routed-expert weights picked from the router scores (scores [n_expert, T], idx [n_used, T] I32 -> [n_used, T]); training: a form with a gradient (see the definition)
ggml_tensor * dsv4_router_pick(ggml_context * ctx0, ggml_tensor * scores, ggml_tensor * idx, bool training);
// fills the tensors of dsv4_train_make_inputs (after allocation)
void dsv4_train_upload(const dsv4_train_inputs & in, const llama_hparams & hp, int64_t n);

// u: [n_embd, n_tokens] normed attention input (attn_norm applied by the caller). Returns [n_embd, n_tokens] (the block's attention output,
// before hc_post). Window-only (compress ratio 0) layers: hparams.n_rot RoPE dims at hparams.rope_freq_base_train, no YaRN.
// Also adds the ring write to g.gf (after the returned tensor's subgraph).
struct dsv4_v41_shared_attn;
ggml_tensor * build_dsv4_attn_layer(const dsv4_graph_ctx & g, int il, ggml_tensor * u, dsv4_attn_state * st, dsv4_v41_shared_attn * shared = nullptr);

// Compressor for the layer's tokens u [n_embd, n_tokens]: pools every completed block into st->out (set_rows into the persistent array,
// ring updated as well) and returns the set_rows result (st->written). indexer_branch: the indexer's compressor (weights idx_*, head
// dim index_head_dim, Hadamard rotation of the entries; the reference's fp4 simulation is not applied). `in` are the per-ubatch inputs.
ggml_tensor * build_dsv4_compressor(const dsv4_graph_ctx & g, int il, ggml_tensor * u, dsv4_comp_state * st, const dsv4_comp_inputs & in, bool indexer_branch);

// Indexer (ratio 4): q from the normed q-lora qr [q_lora, n_tokens], keys from the indexer compressor (updated here from u). Returns I32 [k, n_tokens]
// with k = min(n_topk, in.n_vis): the selected entry indices, best first. Slots whose entry is not complete at the query's position hold
// an in-range index (an entry completed later in this ubatch: readable, finite memory, never a -1 sentinel) and are flagged by *valid_mask (F32 [k, n_tokens], 0 valid / -inf invalid, the additive mask of
// the sparse op). scores_out (optional): the masked score matrix [n_vis, n_tokens] (-inf for entries that are not complete yet).
ggml_tensor * build_dsv4_indexer(const dsv4_graph_ctx & g, int il, ggml_tensor * u, ggml_tensor * qr, dsv4_comp_state * st, const dsv4_comp_inputs & in,
                                 int64_t n_topk, ggml_tensor ** valid_mask, ggml_tensor ** scores_out = nullptr);

// Sparse attention over the window keys, the compressed entries and one sink logit per head (no value). q [hd, H, T] (RoPE applied).
//   Kwin [hd, S] with additive mask win_mask [S, T]  (window ring + ubatch keys)
//   compressed entries, either shared: Kc [hd, N] with additive c_mask [N, T] (ratio 128: every complete entry), or gathered per query:
//   Kc [hd, N] rows picked by c_idx [k, T] (I32) with additive c_mask [k, T] (ratio 4: indexer top-k): cost O((S + k) * H) per query.
// Returns the attention output [hd, H, T] (not yet inverse-roped). Kc may be null (window only).
ggml_tensor * build_dsv4_sparse_attn(const dsv4_graph_ctx & g, ggml_tensor * q, ggml_tensor * Kwin, ggml_tensor * win_mask, ggml_tensor * Kc,
                                     ggml_tensor * c_idx, ggml_tensor * c_mask, ggml_tensor * sink, float scale);

// Task 16E: the grouped wo_a projection oa[olr, T, G] = per-group wo_a[:, g] x og[:, :, g], wa [in, olr, G] (view of the weight), og [in, T, G].
// ONE batched ggml_mul_mat with ne12 = G and 2 <= T <= 8 columns cannot take the Vulkan mat-vec path (mat-vec batches only when T == 1) and falls to the
// matrix-matrix path, 6x slower per call than the 1-row decode at T = 6 (the 6-row speculative verify: 187-281 us against 46 us, 42 calls per step). For
// 2 <= T <= 8 (and G > 1) this emits one 2-D mat-mul per group (each is a 6-column mat-vec: the weights are read once) and concatenates the results along
// dim 2; the shape, the values and the following permute are the same. LLAMA_DSV4_WOA_SPLIT=0 keeps the single batched node.
ggml_tensor * build_dsv4_grouped_wo_a(const dsv4_graph_ctx & g, ggml_tensor * wa, ggml_tensor * og);

// ---- DeepSeek V4 MoE and the full model graph ----

// What a MoE layer chose, for the tests (and later the TP router check): idx I32 [n_used, T], weights F32 [1, n_used, T] (normalised, route-scaled),
// routed / shared: the two outputs before they are added.
struct dsv4_moe_debug {
    ggml_tensor * idx     = nullptr;
    ggml_tensor * weights = nullptr;
    ggml_tensor * routed  = nullptr;
    ggml_tensor * shared  = nullptr;
};

// Routed + shared experts of layer il on u [n_embd, T] (ffn_norm applied by the caller). Scoring sqrt(softplus(logits)); the selection bias
// (layers >= n_hash_layers) shifts the top-k choice only; hash layers (il < n_hash_layers) take the experts from tid2eid[tok_ids] (tok_ids: I32 [T],
// may be null for bias-routed layers). The selected scores are renormalised when expert_weights_norm, then times expert_weights_scale. SwiGLU with
// dsv4_swiglu_limit (> 0): up clamped to +-limit, gate clamped above only, for the routed AND the shared expert. Returns [n_embd, T].
ggml_tensor * build_dsv4_moe(const dsv4_graph_ctx & g, int il, ggml_tensor * u, ggml_tensor * tok_ids, dsv4_moe_debug * dbg = nullptr);

// Embedding -> hc_mult copies -> per layer [hc_pre, attn_norm, attention, hc_post, hc_pre, ffn_norm, MoE, hc_post] -> hc_head -> output norm -> head.
// tok_ids: I32 [T] (embedding rows and the hash routing). inp_embd: [n_embd, T] when the caller already looked the embedding up (else get_rows of
// tok_embd). out_ids: I32 [n_out] rows whose logits are wanted (null: every position). states: hparams.n_layer attention states, owned by the caller
// (the per-ubatch input tensors of each one are filled by the caller; the V4 memory class of Task 10 will own them). Returns F32 logits
// [n_vocab, n_out]. layer_out (optional): the residual stream [n_embd, hc, T] after every layer. dump_cfg + dump_out (both or neither;
// src/llama-dsv4-dump.h, LLAMA_DSV4_DUMP_LAYERS): for every layer the config selects, the residual stream and the routed expert ids are marked
// as graph outputs and appended to dump_out; nothing else changes (one extra copy node per dumped layer for the expert ids).
// dspark_taps (optional): resized to hparams.dsv4_dspark_n_target; entry i = the mean over the hc streams of target layer i, [n_embd, T], built right after
// that layer and marked as a graph OUTPUT (Task 16D: a late read of the residual raced on Vulkan). layer_out is never changed by it.
// V4.1 per-ubatch Engram graph inputs: one I32 [n_hash_cols * T] tensor (plus optional F32 [1, n_hash_cols * T] TP ownership mask) per Engram layer.
struct dsv4_v41_engram_inputs {
    std::vector<ggml_tensor *> ids;
    std::vector<ggml_tensor *> mask;
};

// V4.1 shared CSA2 runtime tensors handed down from kv_source / index_source / candidate_source layers to downstream consumers in one graph build.
struct dsv4_v41_shared_attn {
    // Indexed per compression-ratio class (dsv4_ratio_slot(ratio): 1 for ratio 128, 0 otherwise):
    // single-seq and batched modes use `ratio_slot`, while multi-seq unrolled mode uses `group * 2 + ratio_slot`.
    struct slot_t {
        ggml_tensor * compress_kv = nullptr;   // [hd, n_vis] (or flat slab in batched mode)
        ggml_tensor * index_k     = nullptr;   // [idx_dim, n_vis] (or flat slab in batched mode)
        ggml_tensor * topk_idxs   = nullptr;   // I32 [k, T] (or [k, TB] in batched mode)
        ggml_tensor * topk_mask   = nullptr;   // F32 [k, T] (or [k, TB] in batched mode)
        ggml_tensor * candidates  = nullptr;   // F32 [n_vis, T] (0 kept / -inf pruned)
        uint32_t      cand_ratio  = 0;         // compress_ratio of the candidate source layer
        int64_t       comp_n_max  = 0;         // n_comp_max of the kv source (batched mode)
        int64_t       idx_n_max   = 0;         // n_comp_max of the index source (batched mode)
    };
    std::vector<slot_t> slots;
    slot_t & at(size_t idx) { if (slots.size() <= idx) slots.resize(idx + 1); return slots[idx]; }
};

ggml_tensor * build_dsv4_model_graph(const dsv4_graph_ctx & g, ggml_tensor * tok_ids, ggml_tensor * inp_embd, ggml_tensor * out_ids,
                                     dsv4_attn_state * states, std::vector<ggml_tensor *> * layer_out = nullptr,
                                     const dsv4_dump_cfg * dump_cfg = nullptr, std::vector<dsv4_dump_tensor> * dump_out = nullptr,
                                     std::vector<ggml_tensor *> * dspark_taps = nullptr,
                                     const dsv4_v41_engram_inputs * engram_in = nullptr);

// The persistent attention states (hparams.n_layer of them, window ring + Compressor / Indexer tensors, per-ubatch input pointers null) of the V4 memory
// behind params.mctx (llama_memory_dsv4); nullptr when the graph has another memory. llm_build_deepseek4 copies them and adds the per-ubatch inputs.
const dsv4_attn_state * dsv4_graph_states(const llm_graph_params & params);

struct llm_build_deepseek4 : public llm_graph_context {
    llm_build_deepseek4(const llama_model & model, const llm_graph_params & params);
};

// ---- DeepSeek V4 DSpark draft (Task 16A; src/models/deepseek4-dspark.cpp) ----
//
// The shipped DSpark module is the `dsv4_n_mtp` stage blocks (blk.n_layer + k, ratio 0) plus main_proj / main_norm on the first and norm / hc_head / Markov /
// confidence on the last stage (reference: model.py DSparkBlock / DSparkAttention). Three graphs, all small:
//   1. build_dsv4_dspark_hidden: from the main graph's per-layer residuals (build_dsv4_model_graph layer_out), the mean over the hc streams of the target
//      layers, concatenated: main_hidden [n_target * n_embd, T].
//   2. build_dsv4_dspark_ctx_update: main_x = main_norm(main_proj(main_hidden)); per stage its own wkv + kv_norm + RoPE (+ the fp8 simulation of the nope dims)
//      of those rows into the stage's window ring (position p in slot p % window). Only ACCEPTED rows go in, so the ring never needs a rollback.
//   3. build_dsv4_dspark_draft: block [anchor, noise x (block - 1)] at positions q + 1 .. q + block through the stages (attention over [ring ; block rows],
//      every block row sees the whole ring and ALL block rows), hc_head, norm, the main head, then the greedy Markov chain (argmax of logits + markov_w2(markov_w1[prev]))
//      and the confidence head: all in one graph, the chain's argmax feeds the next get_rows on the device.
struct dsv4_dspark_opts {          // TEST ONLY mutations (each is a bug the tests must catch); production = all defaults
    bool     causal_block = false; // block row j only sees block rows <= j
    bool     no_markov    = false; // the chain takes the argmax of the plain head logits
    int64_t  noise_token  = -1;    // < 0: hparams.dsv4_dspark_noise_token
    int      target_shift = 0;     // read the layer t - target_shift instead of t
    bool     conf_normed  = false; // the confidence head reads the normed hidden
};

// persistent state: one window ring per stage, [head_dim, window] F32, position p in slot p % window
struct dsv4_dspark_state {
    int64_t win = 0;
    std::vector<ggml_tensor *> ring;
};
// creates the rings in `ctx` (no_alloc context; the caller allocates a buffer and zeroes it)
// slots 0 = the window; the production draft ring (llama-memory-dsv4-draft.h) uses window + R slots (position p in slot p % slots) so a rollback of <= R rows is exact
dsv4_dspark_state dsv4_dspark_state_new(ggml_context * ctx, const llama_model & model, int64_t slots = 0);

// taps: the dspark_taps of build_dsv4_model_graph (production); null = the mean is built here from layer_out (and always when o.target_shift != 0)
ggml_tensor * build_dsv4_dspark_hidden(const dsv4_graph_ctx & g, const std::vector<ggml_tensor *> & layer_out, const dsv4_dspark_opts & o = {},
                                       const std::vector<ggml_tensor *> * taps = nullptr);

struct dsv4_dspark_ctx_in {
    ggml_tensor * pos      = nullptr;   // I32 [n]            absolute positions of the rows
    ggml_tensor * ring_idx = nullptr;   // I64 [min(n, win)]  slots (position % win) of the LAST min(n, win) rows
};
dsv4_dspark_ctx_in dsv4_dspark_new_ctx_inputs(ggml_context * ctx0, const llama_hparams & hp, int64_t n, int64_t slots = 0);   // marks them as inputs
void dsv4_dspark_set_ctx_inputs(const dsv4_dspark_ctx_in & in, int64_t win, int64_t pos0, int64_t n);           // uploads (win = the ring slot count)
void build_dsv4_dspark_ctx_update(const dsv4_graph_ctx & g, const dsv4_dspark_state & st, ggml_tensor * main_hidden, const dsv4_dspark_ctx_in & in);

struct dsv4_dspark_draft_in {
    ggml_tensor * ids      = nullptr;   // I32 [block]        [anchor, noise, ...]
    ggml_tensor * pos      = nullptr;   // I32 [block]        q + 1 + j
    ggml_tensor * neg_pos  = nullptr;   // I32 [block]
    ggml_tensor * mask     = nullptr;   // F32 [win + block, block]  additive: ring slots >= min(win, q + 1) and (causal) later block rows are -inf
};
struct dsv4_dspark_draft_out {
    std::vector<ggml_tensor *> ids;     // block tensors I32 [1]: the drafted token of block row j (the token at position q + 2 + j)
    ggml_tensor * logits = nullptr;     // F32 [n_vocab, block] with the Markov bias
    ggml_tensor * hidden = nullptr;     // F32 [n_embd, block] hc_head output (before the norm)
    ggml_tensor * conf   = nullptr;     // F32 [1, block] confidence logits
    std::vector<ggml_tensor *> stage_out;   // F32 [n_embd, hc, block] after each stage
};
dsv4_dspark_draft_in dsv4_dspark_new_draft_inputs(ggml_context * ctx0, const llama_hparams & hp, int64_t slots = 0);
void dsv4_dspark_set_draft_inputs(const dsv4_dspark_draft_in & in, const llama_hparams & hp, int64_t q, int32_t anchor, const dsv4_dspark_opts & o = {},
                                  int64_t slots = 0, int64_t known_lo = 0);
dsv4_dspark_draft_out build_dsv4_dspark_draft(const dsv4_graph_ctx & g, const dsv4_dspark_state & st, const dsv4_dspark_draft_in & in, const dsv4_dspark_opts & o = {});
