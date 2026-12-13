#include "llama-eagle3.h"
#include "llama-model.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <vector>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <cmath>

struct llama_eagle3 {
    llama_context * ctx_tgt;

    static constexpr int MAX_FEATURE_LAYERS = 8;
    static constexpr int MAX_DECODER_LAYERS = 8;

    int n_embd, n_vocab, n_head, n_head_kv, head_dim, n_ff;
    int n_draft_vocab; // 0 = same as target vocab
    float norm_eps;
    int n_feature_layers = 3;
    int n_decoder_layers = 1;
    int32_t layer_indices[MAX_FEATURE_LAYERS];

    // Whether QKV input is 2*n_embd (concat of x_norm + h_norm)
    bool has_concat_input = false;

    // Weight tensors (loaded from GGUF, owned by ctx_weights)
    ggml_tensor * fc_w        = nullptr;  // fusion FC [n_embd, n_feature_layers*n_embd]
    ggml_tensor * hidden_norm = nullptr;  // hidden state norm (for concat input)
    ggml_tensor * out_norm    = nullptr;  // output norm before lm_head
    ggml_tensor * lm_head_w   = nullptr;  // own lm_head (draft vocab)
    ggml_tensor * d2t_map     = nullptr;  // draft-to-target token mapping [n_draft_vocab]

    // Per-layer decoder weights
    struct decoder_layer {
        ggml_tensor * attn_norm = nullptr;
        ggml_tensor * attn_q   = nullptr;
        ggml_tensor * attn_k   = nullptr;
        ggml_tensor * attn_v   = nullptr;
        ggml_tensor * attn_out = nullptr;
        ggml_tensor * ffn_norm = nullptr;
        ggml_tensor * ffn_gate = nullptr;
        ggml_tensor * ffn_up   = nullptr;
        ggml_tensor * ffn_down = nullptr;
    };
    decoder_layer layers[MAX_DECODER_LAYERS];

    // Backward compat: direct pointers to layer 0 for old code paths
    ggml_tensor *& attn_norm = layers[0].attn_norm;
    ggml_tensor *& attn_q    = layers[0].attn_q;
    ggml_tensor *& attn_k    = layers[0].attn_k;
    ggml_tensor *& attn_v    = layers[0].attn_v;
    ggml_tensor *& attn_out  = layers[0].attn_out;
    ggml_tensor *& ffn_norm  = layers[0].ffn_norm;
    ggml_tensor *& ffn_gate  = layers[0].ffn_gate;
    ggml_tensor *& ffn_up    = layers[0].ffn_up;
    ggml_tensor *& ffn_down  = layers[0].ffn_down;

    // Weight storage
    ggml_context * ctx_weights = nullptr;
    ggml_backend_buffer_t buf_weights = nullptr;

    // GPU copies of EAGLE3 weights (when target model is on GPU)
    ggml_context * ctx_weights_gpu = nullptr;
    ggml_backend_buffer_t buf_weights_gpu = nullptr;

    // (tok_embd embedding lookup is done on CPU in eval() — no GPU copy needed)

    // FC graph resources (separate small graph for fusion step)
    ggml_backend_t backend_fc = nullptr;
    ggml_gallocr_t alloc_fc   = nullptr;
    ggml_context * ctx_fc     = nullptr;
    ggml_cgraph  * gf_fc      = nullptr;

    // FC I/O tensors
    ggml_tensor * inp_features = nullptr;  // [n_feature_layers*n_embd]
    ggml_tensor * out_fused    = nullptr;  // [n_embd]

    // Decoder graph resources
    ggml_backend_t backend = nullptr;
    ggml_gallocr_t alloc   = nullptr;
    ggml_context * ctx_ggml = nullptr;
    ggml_cgraph  * gf       = nullptr;

    // Decoder I/O tensors
    ggml_tensor * inp_h_prev  = nullptr;  // [n_embd]
    ggml_tensor * inp_tok_emb = nullptr;  // [n_embd] pre-embedded token (computed on CPU)
    ggml_tensor * inp_pos     = nullptr;  // [1] i32 position for RoPE
    int32_t       cur_pos     = 0;        // incremented per draft rollout step; reset by _reset()
    ggml_tensor * out_logits  = nullptr;  // [n_vocab or n_draft_vocab]
    ggml_tensor * out_hidden  = nullptr;  // [n_embd]

    // Persistent KV cache for the decoder layer.  Pre-allocated at init
    // to MAX_ROLLOUT tokens × MAX_CHAINS slots so tree-attention drafting
    // can keep N parallel rollouts (one per chain) — each chain has its
    // own kv_len_chain[c] occupancy and its own contiguous slot.
    //
    // Layout in memory (column-major, ne[0] fastest):
    //   [head_dim, n_head_kv, MAX_ROLLOUT * MAX_CHAINS]
    // where chain c's slot starts at index c * MAX_ROLLOUT along ne[2].
    //
    // cur_chain selects which chain eval() reads/writes.  Default is 0
    // (single-chain mode, identical to the pre-tree behavior).
    static constexpr int MAX_ROLLOUT = 32;
    static constexpr int MAX_CHAINS  = 8;
    ggml_tensor * kv_k = nullptr;   // [head_dim, n_head_kv, MAX_ROLLOUT * MAX_CHAINS]
    ggml_tensor * kv_v = nullptr;
    ggml_context * ctx_kv = nullptr;
    ggml_backend_buffer_t buf_kv = nullptr;
    int kv_len = 0;                 // alias for kv_len_chain[cur_chain] kept in sync
    int cur_chain = 0;              // active chain for eval()
    int kv_len_chain[MAX_CHAINS] = {0}; // per-chain occupancy

    bool first_eval = true;
    std::vector<float> logits_buf;  // [n_vocab] - always target vocab size
    std::vector<float> hidden_buf;
    std::vector<float> fused_buf;
    std::vector<int32_t> d2t_buf;   // draft-to-target mapping

    // Batch eval resources (built lazily on first batch call)
    int batch_n = 0;  // current batch graph size (0 = not built)
    ggml_gallocr_t alloc_batch   = nullptr;
    ggml_context * ctx_batch     = nullptr;
    ggml_cgraph  * gf_batch      = nullptr;
    ggml_tensor * inp_h_batch    = nullptr;  // [n_embd, batch_n]
    ggml_tensor * inp_tok_batch  = nullptr;  // [n_embd, batch_n]
    ggml_tensor * out_logits_batch = nullptr;
    ggml_tensor * out_hidden_batch = nullptr;
    std::vector<float> logits_batch_buf;
    std::vector<float> hidden_batch_buf;

    // Multi-step unrolled graph (N decoder steps in one graph_compute)
    int multistep_n = 0;
    ggml_gallocr_t alloc_multi   = nullptr;
    ggml_context * ctx_multi     = nullptr;
    ggml_cgraph  * gf_multi      = nullptr;
    ggml_tensor * inp_h_multi    = nullptr;  // [n_embd] initial hidden (fused)
    ggml_tensor * inp_tok0_multi = nullptr;  // [n_embd] first token embedding
    ggml_tensor * inp_dummy_multi = nullptr; // [n_embd] dummy token embedding (steps 1+)
    std::vector<ggml_tensor *> out_logits_multi;  // [n_vocab] per step
    std::vector<ggml_tensor *> out_hidden_multi;  // [n_embd] per step
    std::vector<float> logits_multi_buf;
    std::vector<float> hidden_multi_buf;
};

// ---------------------------------------------------------------------------
// Build the FC fusion graph: features [N*n_embd] -> fused [n_embd]
// ---------------------------------------------------------------------------
static bool build_fc_graph(llama_eagle3 * e3) {
    const int n_embd = e3->n_embd;
    const int feat_dim = e3->n_feature_layers * n_embd;

    const size_t graph_size = 16; // small graph
    struct ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 16 + ggml_graph_overhead_custom(graph_size, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx0 = ggml_init(params);
    if (!ctx0) {
        fprintf(stderr, "%s: failed to create ggml context\n", __func__);
        return false;
    }

    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, graph_size, false);

    // Input: concatenated features from N target layers [N*n_embd]
    ggml_tensor * features = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, feat_dim);
    ggml_set_name(features, "features");
    ggml_set_input(features);

    // Reshape to 2D for mul_mat: [N*n_embd, 1]
    ggml_tensor * f2d = ggml_reshape_2d(ctx0, features, feat_dim, 1);

    // FC: fc_w [N*n_embd, n_embd] x f2d [N*n_embd, 1] -> [n_embd, 1]
    ggml_tensor * fused = ggml_mul_mat(ctx0, e3->fc_w, f2d);
    fused = ggml_reshape_1d(ctx0, fused, n_embd);
    ggml_set_name(fused, "fused");
    ggml_set_output(fused);

    ggml_build_forward_expand(gf, fused);

    e3->ctx_fc       = ctx0;
    e3->gf_fc        = gf;
    e3->inp_features = features;
    e3->out_fused    = fused;

    return true;
}

// ---------------------------------------------------------------------------
// Build the decoder graph:
//   h_prev [n_embd] + token [1] -> logits [vocab] + hidden [n_embd]
//
// Architecture (from real EAGLE3 checkpoints):
//   x = embed(token) + fused_features  (on first eval, h_prev = fused)
//   x_norm = attn_norm(x)
//   If has_concat_input:
//     h_norm = hidden_norm(h_prev)
//     qkv_input = concat(x_norm, h_norm) -> [2*n_embd]
//   Else:
//     qkv_input = x_norm -> [n_embd]
//   Q, K, V = projections(qkv_input)
//   attn_out = single-token attention (= V through o_proj)
//   x = x + attn_out  (residual on x, not qkv_input)
//   x_ffn = ffn_norm(x)
//   x = x + FFN(x_ffn)
//   If has out_norm: x_normed = out_norm(x), logits = lm_head(x_normed)
//   Else: logits = target_output_norm + target_lm_head
// ---------------------------------------------------------------------------
static bool build_decoder_graph(llama_eagle3 * e3) {
    const llama_model * model = llama_get_model(e3->ctx_tgt);
    const int n_embd = e3->n_embd;
    const float norm_eps = e3->norm_eps;
    const int qkv_input_dim = e3->has_concat_input ? 2 * n_embd : n_embd;

    // Determine which lm_head / output_norm to use
    ggml_tensor * lm_head_w = e3->lm_head_w;
    ggml_tensor * out_norm_w = e3->out_norm;
    int logits_dim;

    if (lm_head_w) {
        // EAGLE3 has its own lm_head (draft vocab)
        logits_dim = e3->n_draft_vocab > 0 ? e3->n_draft_vocab : e3->n_vocab;
    } else {
        // Use target model's lm_head
        lm_head_w = model->output;
        if (!out_norm_w) {
            out_norm_w = model->output_norm;
        }
        logits_dim = e3->n_vocab;
    }

    // Note: tok_embd is NOT used in the graph — embedding lookup is done on CPU in eval()
    // to avoid CUDA get_rows limitations with quantized types
    if (!lm_head_w) {
        fprintf(stderr, "%s: missing lm_head weights\n", __func__);
        return false;
    }

    // Validate EAGLE3 weights
    if (!e3->attn_norm || !e3->attn_q || !e3->attn_k || !e3->attn_v || !e3->attn_out) {
        fprintf(stderr, "%s: missing attention weights\n", __func__);
        return false;
    }
    if (!e3->ffn_norm || !e3->ffn_gate || !e3->ffn_up || !e3->ffn_down) {
        fprintf(stderr, "%s: missing FFN weights\n", __func__);
        return false;
    }

    // Scale graph node budget with n_decoder_layers — each layer adds ~30
    // attention/FFN nodes, so 1-layer 128 was tight even for v1 and
    // crashes outright at 3 layers.
    const size_t graph_size = (size_t) std::max(128, 128 + e3->n_decoder_layers * 96);
    struct ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * (160 + (size_t) e3->n_decoder_layers * 96) + ggml_graph_overhead_custom(graph_size, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx0 = ggml_init(params);
    if (!ctx0) {
        fprintf(stderr, "%s: failed to create ggml context\n", __func__);
        return false;
    }

    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, graph_size, false);

    // --- Inputs ---
    ggml_tensor * h_prev = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_embd);
    ggml_set_name(h_prev, "h_prev");
    ggml_set_input(h_prev);

    // Pre-embedded token vector (embedding lookup done in eval() on CPU to avoid
    // CUDA get_rows limitations with quantized tok_embd types like q4_K)
    ggml_tensor * tok_emb = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_embd);
    ggml_set_name(tok_emb, "tok_emb");
    ggml_set_input(tok_emb);

    // Position index (int32, shape [1]) for RoPE.  We consume position 0 on
    // the first draft step in a rollout and increment on subsequent steps
    // once a KV cache is plumbed through; for now the calibration tool runs
    // only step 0 per iter so the value is always 0.
    ggml_tensor * pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1);
    ggml_set_name(pos, "pos");
    ggml_set_input(pos);

    // Two architectures coexist in the codebase:
    //   * TW-Eagle3 (concat_input): h_prev contributes via concat(x_norm, h_norm)
    //     fed into QKV at layer 0.  No pre-add: x = tok_emb.
    //   * Llama-trained (additive): training builds x = emb + h_prev
    //     (h_prev = fused features on first eval, hidden carry-over after).
    //     There's no concat path and no hidden_norm.
    // Detect which by looking at has_concat_input — true means TW-style, false
    // means additive.  Without this branch the additive path would leave
    // inp_h_prev unused (no buffer), and the eval-time tensor_set would crash.
    ggml_tensor * x = tok_emb;
    if (!e3->has_concat_input) {
        x = ggml_add(ctx0, tok_emb, h_prev);
    }

    // --- Decoder layers ---
    const int head_dim   = e3->head_dim;
    const int n_head     = e3->n_head;
    const int n_head_kv  = e3->n_head_kv;
    const float kq_scale = 1.0f / sqrtf((float) head_dim);
    const float freq_base = 10000.0f;   // EAGLE3 default rope_theta
    // At position 0 (the common case for acc_0 calibration) RoPE is
    // identity regardless of convention.  Both mode 0 (NORMAL = pair
    // i, i+d/2) and mode 2 (NEOX = pair 2i, 2i+1) produce the same
    // result.  For multi-step rollout at pos > 0, the convention
    // matters and should match the EAGLE3 training setup.  TW-Eagle3
    // uses HF "default" which is NEOX-style, so use mode 2.
    const int   rope_type = 2;          // GGML_ROPE_TYPE_NEOX

    for (int il = 0; il < e3->n_decoder_layers; il++) {
        const auto & layer = e3->layers[il];

        // Pre-norm on x
        ggml_tensor * x_norm = ggml_rms_norm(ctx0, x, norm_eps);
        x_norm = ggml_mul(ctx0, x_norm, layer.attn_norm);

        // Build QKV input.  Concat(x_norm, h_norm) only on layer 0 when the
        // GGUF's q_proj input dim is 2*n_embd.
        ggml_tensor * qkv_input;
        if (il == 0 && e3->has_concat_input && e3->hidden_norm) {
            ggml_tensor * h_norm = ggml_rms_norm(ctx0, h_prev, norm_eps);
            h_norm = ggml_mul(ctx0, h_norm, e3->hidden_norm);
            qkv_input = ggml_concat(ctx0, x_norm, h_norm, 0);
        } else {
            qkv_input = x_norm;
        }

        const int qkv_dim = (il == 0 && e3->has_concat_input) ? qkv_input_dim : n_embd;
        ggml_tensor * qkv_2d = ggml_reshape_2d(ctx0, qkv_input, qkv_dim, 1);

        // Projections: Q → [head_dim*n_head, 1], K/V → [head_dim*n_head_kv, 1]
        ggml_tensor * q_flat = ggml_mul_mat(ctx0, layer.attn_q, qkv_2d);
        ggml_tensor * k_flat = ggml_mul_mat(ctx0, layer.attn_k, qkv_2d);
        ggml_tensor * v_flat = ggml_mul_mat(ctx0, layer.attn_v, qkv_2d);

        // Reshape to [head_dim, n_head, T=1] / [head_dim, n_head_kv, T=1]
        ggml_tensor * q = ggml_reshape_3d(ctx0, q_flat, head_dim, n_head,    1);
        ggml_tensor * k = ggml_reshape_3d(ctx0, k_flat, head_dim, n_head_kv, 1);
        ggml_tensor * v = ggml_reshape_3d(ctx0, v_flat, head_dim, n_head_kv, 1);

        // RoPE on Q and K (V is not rotated).  At position 0 this is
        // identity, but plumbing it in now means multi-step rollout with a
        // KV cache doesn't need further surgery.
        q = ggml_rope_ext(ctx0, q, pos, nullptr,
                          head_dim, rope_type,
                          /* n_ctx_orig */ 0,
                          freq_base,
                          /* freq_scale */ 1.0f,
                          /* ext_factor */ 0.0f, /* attn_factor */ 1.0f,
                          /* beta_fast */ 32.0f, /* beta_slow */ 1.0f);
        k = ggml_rope_ext(ctx0, k, pos, nullptr,
                          head_dim, rope_type,
                          0, freq_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);

        // -----------------------------------------------------------------
        // Attention with persistent KV cache.
        //
        // Current step's K/V (from projection + RoPE) are written into the
        // pre-allocated KV cache at position kv_len.  Then Q attends over
        // ALL cached positions [0, kv_len+1).  On the first eval of a
        // rollout (kv_len=0), this is a single-token attention; on
        // subsequent steps, the query sees the full rollout history.
        // -----------------------------------------------------------------

        // Per-chain slot in the KV cache.  Chain c lives at positions
        // [c * MAX_ROLLOUT, c * MAX_ROLLOUT + MAX_ROLLOUT).  cur_chain
        // selects which chain this eval() reads/writes; eval_batch swaps
        // it across N calls.
        const int cur_chain      = e3->cur_chain;
        const int kv_len         = e3->kv_len_chain[cur_chain];
        const int kv_stride      = head_dim * n_head_kv;  // elements per position
        const int chain_base_pos = cur_chain * llama_eagle3::MAX_ROLLOUT;
        const size_t chain_base_bytes = (size_t) chain_base_pos * kv_stride * sizeof(float);

        // Write current K/V into the cache at position chain_base_pos + kv_len.
        ggml_tensor * k_new_flat = ggml_reshape_1d(ctx0, ggml_cont(ctx0, k), kv_stride);
        ggml_tensor * v_new_flat = ggml_reshape_1d(ctx0, ggml_cont(ctx0, v), kv_stride);

        ggml_tensor * k_dst = ggml_view_1d(ctx0, e3->kv_k,
            kv_stride, chain_base_bytes + (size_t) kv_len * kv_stride * sizeof(float));
        ggml_tensor * v_dst = ggml_view_1d(ctx0, e3->kv_v,
            kv_stride, chain_base_bytes + (size_t) kv_len * kv_stride * sizeof(float));

        // Copy into cache (graph node — executed during compute)
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, k_new_flat, k_dst));
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, v_new_flat, v_dst));

        // View this chain's slot [chain_base, chain_base + kv_len + 1) for attention.
        const int n_kv = kv_len + 1;
        ggml_tensor * k_cache = ggml_view_3d(ctx0, e3->kv_k,
            head_dim, n_head_kv, n_kv,
            head_dim * sizeof(float),
            (int64_t) head_dim * n_head_kv * sizeof(float),
            chain_base_bytes);
        ggml_tensor * v_cache = ggml_view_3d(ctx0, e3->kv_v,
            head_dim, n_head_kv, n_kv,
            head_dim * sizeof(float),
            (int64_t) head_dim * n_head_kv * sizeof(float),
            chain_base_bytes);

        // Standard multi-head attention: Q [D, H, 1] over K/V [D, Hkv, n_kv]
        // Permute for mul_mat: Q → [D, 1, H], K → [D, n_kv, Hkv]
        ggml_tensor * q_perm = ggml_permute(ctx0, q, 0, 2, 1, 3);
        ggml_tensor * k_perm = ggml_permute(ctx0, k_cache, 0, 2, 1, 3);

        ggml_tensor * kq = ggml_mul_mat(ctx0, k_perm, q_perm);  // [n_kv, 1, H] via GQA broadcast
        ggml_mul_mat_set_prec(kq, GGML_PREC_F32);
        kq = ggml_soft_max_ext(ctx0, kq, nullptr, kq_scale, 0.0f);

        // V permuted so T_kv is in axis 0 for reduction: [n_kv, D, Hkv]
        ggml_tensor * v_perm = ggml_cont(ctx0, ggml_permute(ctx0, v_cache, 1, 2, 0, 3));

        ggml_tensor * kqv = ggml_mul_mat(ctx0, v_perm, kq);  // [D, 1, H]
        kqv = ggml_cont(ctx0, ggml_permute(ctx0, kqv, 0, 2, 1, 3));  // [D, H, 1]
        ggml_tensor * attn = ggml_reshape_2d(ctx0, kqv, head_dim * n_head, 1);

        // Output projection + residual (on tok_emb, not on x_norm)
        attn = ggml_mul_mat(ctx0, layer.attn_out, attn);
        attn = ggml_reshape_1d(ctx0, attn, n_embd);
        x = ggml_add(ctx0, x, attn);

        // FFN
        ggml_tensor * x_ffn = ggml_rms_norm(ctx0, x, norm_eps);
        x_ffn = ggml_mul(ctx0, x_ffn, layer.ffn_norm);
        ggml_tensor * x_ffn_2d = ggml_reshape_2d(ctx0, x_ffn, n_embd, 1);

        ggml_tensor * gate = ggml_mul_mat(ctx0, layer.ffn_gate, x_ffn_2d);
        gate = ggml_silu(ctx0, gate);
        ggml_tensor * up = ggml_mul_mat(ctx0, layer.ffn_up, x_ffn_2d);
        gate = ggml_mul(ctx0, gate, up);

        ggml_tensor * ffn_out = ggml_mul_mat(ctx0, layer.ffn_down, gate);
        ffn_out = ggml_reshape_1d(ctx0, ffn_out, n_embd);
        x = ggml_add(ctx0, x, ffn_out);
    } // end decoder layer loop

    ggml_set_name(x, "eagle3_hidden");

    // --- Step 4: LM Head ---
    ggml_tensor * logits;
    if (out_norm_w) {
        ggml_tensor * normed = ggml_rms_norm(ctx0, x, norm_eps);
        normed = ggml_mul(ctx0, normed, out_norm_w);
        normed = ggml_reshape_2d(ctx0, normed, n_embd, 1);
        logits = ggml_mul_mat(ctx0, lm_head_w, normed);
    } else {
        ggml_tensor * x_2d = ggml_reshape_2d(ctx0, x, n_embd, 1);
        logits = ggml_mul_mat(ctx0, lm_head_w, x_2d);
    }
    logits = ggml_reshape_1d(ctx0, logits, logits_dim);
    ggml_set_name(logits, "eagle3_logits");

    // Mark outputs
    ggml_set_output(logits);
    ggml_set_output(x);

    ggml_build_forward_expand(gf, logits);

    e3->ctx_ggml   = ctx0;
    e3->gf         = gf;
    e3->inp_h_prev  = h_prev;
    e3->inp_tok_emb = tok_emb;
    e3->inp_pos     = pos;
    e3->out_logits = logits;
    e3->out_hidden = x;

    return true;
}

// ---------------------------------------------------------------------------
// Load EAGLE3 weights from a GGUF file
// ---------------------------------------------------------------------------
static bool load_eagle3_weights(llama_eagle3 * e3, const char * model_path) {
    // Open the GGUF file to read metadata and tensor info
    struct gguf_init_params gguf_params = {
        /*.no_alloc =*/ true,
        /*.ctx      =*/ nullptr,
    };

    struct gguf_context * gguf_ctx = gguf_init_from_file(model_path, gguf_params);
    if (!gguf_ctx) {
        fprintf(stderr, "%s: failed to open GGUF file: %s\n", __func__, model_path);
        return false;
    }

    // Read metadata: layer indices (stored as int32 array)
    {
        int64_t key_id = gguf_find_key(gguf_ctx, "eagle3.layer_indices");
        if (key_id >= 0) {
            size_t n = gguf_get_arr_n(gguf_ctx, key_id);
            if (n > 0 && n <= (size_t)llama_eagle3::MAX_FEATURE_LAYERS) {
                const int32_t * arr = (const int32_t *)gguf_get_arr_data(gguf_ctx, key_id);
                e3->n_feature_layers = (int)n;
                for (size_t i = 0; i < n; i++) {
                    e3->layer_indices[i] = arr[i];
                }
            }
        }
        // Also check explicit n_feature_layers key (takes precedence)
        key_id = gguf_find_key(gguf_ctx, "eagle3.n_feature_layers");
        if (key_id >= 0) {
            e3->n_feature_layers = (int)gguf_get_val_u32(gguf_ctx, key_id);
        }
    }

    // Read optional hparams from GGUF (fall back to target model)
    {
        const llama_model * model = llama_get_model(e3->ctx_tgt);
        const auto & hp = model->hparams;

        e3->n_embd   = (int)hp.n_embd;
        e3->n_vocab  = (int)model->vocab.n_tokens();
        e3->n_head   = (int)hp.n_head();
        e3->n_head_kv = (int)hp.n_head_kv();
        e3->n_ff     = (int)hp.n_ff();
        e3->head_dim = e3->n_embd / e3->n_head;
        e3->norm_eps = hp.f_norm_rms_eps;
        e3->n_draft_vocab = 0;

        // Override from GGUF if present
        int64_t key_id;
        key_id = gguf_find_key(gguf_ctx, "eagle3.hidden_size");
        if (key_id >= 0) { e3->n_embd = (int)gguf_get_val_u32(gguf_ctx, key_id); }
        key_id = gguf_find_key(gguf_ctx, "eagle3.n_head");
        if (key_id >= 0) { e3->n_head = (int)gguf_get_val_u32(gguf_ctx, key_id); }
        key_id = gguf_find_key(gguf_ctx, "eagle3.n_head_kv");
        if (key_id >= 0) { e3->n_head_kv = (int)gguf_get_val_u32(gguf_ctx, key_id); }
        key_id = gguf_find_key(gguf_ctx, "eagle3.n_ff");
        if (key_id >= 0) { e3->n_ff = (int)gguf_get_val_u32(gguf_ctx, key_id); }
        key_id = gguf_find_key(gguf_ctx, "eagle3.norm_eps");
        if (key_id >= 0) { e3->norm_eps = gguf_get_val_f32(gguf_ctx, key_id); }
        key_id = gguf_find_key(gguf_ctx, "eagle3.draft_vocab_size");
        if (key_id >= 0) { e3->n_draft_vocab = (int)gguf_get_val_u32(gguf_ctx, key_id); }

        e3->head_dim = e3->n_embd / e3->n_head;
    }

    gguf_free(gguf_ctx);

    // Now reopen with tensor allocation
    ggml_context * ctx_data = nullptr;
    struct gguf_init_params gguf_params2 = {
        /*.no_alloc =*/ false,
        /*.ctx      =*/ &ctx_data,
    };

    gguf_ctx = gguf_init_from_file(model_path, gguf_params2);
    if (!gguf_ctx || !ctx_data) {
        fprintf(stderr, "%s: failed to load GGUF tensors from: %s\n", __func__, model_path);
        if (gguf_ctx) { gguf_free(gguf_ctx); }
        return false;
    }

    // Find tensors by name
    const char * func_name = __func__;
    auto find_tensor = [&](const char * name) -> ggml_tensor * {
        ggml_tensor * t = ggml_get_tensor(ctx_data, name);
        if (!t) {
            fprintf(stderr, "%s: warning: tensor '%s' not found in %s\n", func_name, name, model_path);
        }
        return t;
    };

    auto find_tensor_opt = [&](const char * name) -> ggml_tensor * {
        return ggml_get_tensor(ctx_data, name);
    };

    e3->fc_w = find_tensor("eagle3.fc.weight");

    // Detect number of decoder layers
    e3->n_decoder_layers = 1;
    for (int i = 1; i < llama_eagle3::MAX_DECODER_LAYERS; i++) {
        char name[128];
        snprintf(name, sizeof(name), "eagle3.decoder.blk.%d.attn_q.weight", i);
        if (ggml_get_tensor(ctx_data, name)) {
            e3->n_decoder_layers = i + 1;
        } else {
            break;
        }
    }

    // Load per-layer decoder weights
    for (int il = 0; il < e3->n_decoder_layers; il++) {
        char prefix[64];
        snprintf(prefix, sizeof(prefix), "eagle3.decoder.blk.%d", il);
        auto layer_tensor = [&](const char * suffix) -> ggml_tensor * {
            char name[128];
            snprintf(name, sizeof(name), "%s.%s", prefix, suffix);
            return find_tensor(name);
        };
        auto layer_tensor_opt = [&](const char * suffix) -> ggml_tensor * {
            char name[128];
            snprintf(name, sizeof(name), "%s.%s", prefix, suffix);
            return find_tensor_opt(name);
        };
        e3->layers[il].attn_norm = layer_tensor("attn_norm.weight");
        e3->layers[il].attn_q    = layer_tensor("attn_q.weight");
        e3->layers[il].attn_k    = layer_tensor("attn_k.weight");
        e3->layers[il].attn_v    = layer_tensor("attn_v.weight");
        e3->layers[il].attn_out  = layer_tensor("attn_output.weight");
        e3->layers[il].ffn_norm  = layer_tensor("ffn_norm.weight");
        e3->layers[il].ffn_gate  = layer_tensor("ffn_gate.weight");
        e3->layers[il].ffn_up    = layer_tensor("ffn_up.weight");
        e3->layers[il].ffn_down  = layer_tensor("ffn_down.weight");
        (void)layer_tensor_opt;  // available if needed
    }
    e3->hidden_norm = find_tensor_opt("eagle3.decoder.blk.0.hidden_norm.weight");
    e3->out_norm    = find_tensor_opt("eagle3.output_norm.weight");
    e3->lm_head_w   = find_tensor_opt("eagle3.lm_head.weight");
    e3->d2t_map     = find_tensor_opt("eagle3.d2t.weight");

    // Detect concat input mode from Q projection shape
    // If Q weight is [n_embd, 2*n_embd], the decoder uses concat(x_norm, h_norm) input
    if (e3->attn_q) {
        int64_t q_in = e3->attn_q->ne[0]; // input dim (ne[0] = K in [K, N] weight)
        if (q_in == 2 * e3->n_embd) {
            e3->has_concat_input = true;
            fprintf(stderr, "%s: detected concat input mode (QKV input dim = %d = 2*%d)\n",
                    __func__, (int)q_in, e3->n_embd);
        }
    }

    // Load d2t mapping if present
    if (e3->d2t_map) {
        int n_draft = (int)e3->d2t_map->ne[0];
        if (e3->n_draft_vocab == 0) {
            e3->n_draft_vocab = n_draft;
        }
        e3->d2t_buf.resize(n_draft);
        memcpy(e3->d2t_buf.data(), e3->d2t_map->data, n_draft * sizeof(int32_t));
        fprintf(stderr, "%s: loaded d2t mapping (%d draft tokens)\n", __func__, n_draft);
    }

    // If we have a separate lm_head, infer draft vocab from it
    if (e3->lm_head_w && e3->n_draft_vocab == 0) {
        e3->n_draft_vocab = (int)e3->lm_head_w->ne[1]; // [n_embd, n_draft_vocab]
    }

    // Validate required tensors
    if (!e3->fc_w) {
        fprintf(stderr, "%s: missing required tensor eagle3.fc.weight\n", __func__);
        gguf_free(gguf_ctx);
        return false;
    }
    if (!e3->attn_norm || !e3->attn_q || !e3->attn_k || !e3->attn_v || !e3->attn_out) {
        fprintf(stderr, "%s: missing required attention tensors\n", __func__);
        gguf_free(gguf_ctx);
        return false;
    }
    if (!e3->ffn_norm || !e3->ffn_gate || !e3->ffn_up || !e3->ffn_down) {
        fprintf(stderr, "%s: missing required FFN tensors\n", __func__);
        gguf_free(gguf_ctx);
        return false;
    }
    if (e3->has_concat_input && !e3->hidden_norm) {
        fprintf(stderr, "%s: concat input mode requires hidden_norm weight\n", __func__);
        gguf_free(gguf_ctx);
        return false;
    }

    e3->ctx_weights = ctx_data;
    gguf_free(gguf_ctx);
    return true;
}

// ---------------------------------------------------------------------------
// Upload EAGLE3 weights from CPU to GPU
// Creates GPU copies of all weight tensors and updates e3 pointers
// ---------------------------------------------------------------------------
static bool upload_weights_to_gpu(llama_eagle3 * e3, ggml_backend_buffer_type_t buft) {
    // Count tensors in CPU context
    int n_tensors = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(e3->ctx_weights); t; t = ggml_get_next_tensor(e3->ctx_weights, t)) {
        n_tensors++;
    }

    // Create GPU context with matching tensor shells
    size_t ctx_size = (size_t)(n_tensors + 4) * ggml_tensor_overhead();
    ggml_init_params params = { ctx_size, nullptr, true /*no_alloc*/ };
    ggml_context * ctx_gpu = ggml_init(params);
    if (!ctx_gpu) {
        fprintf(stderr, "%s: failed to create GPU weight context\n", __func__);
        return false;
    }

    // Duplicate tensor metadata
    for (ggml_tensor * t = ggml_get_first_tensor(e3->ctx_weights); t; t = ggml_get_next_tensor(e3->ctx_weights, t)) {
        ggml_tensor * t_gpu = ggml_dup_tensor(ctx_gpu, t);
        ggml_set_name(t_gpu, ggml_get_name(t));
    }

    // Allocate all tensors on GPU
    ggml_backend_buffer_t gpu_buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_gpu, buft);
    if (!gpu_buf) {
        fprintf(stderr, "%s: failed to allocate GPU buffer for EAGLE3 weights\n", __func__);
        ggml_free(ctx_gpu);
        return false;
    }

    // Upload data from CPU to GPU
    for (ggml_tensor * t_cpu = ggml_get_first_tensor(e3->ctx_weights); t_cpu;
         t_cpu = ggml_get_next_tensor(e3->ctx_weights, t_cpu)) {
        ggml_tensor * t_gpu = ggml_get_tensor(ctx_gpu, ggml_get_name(t_cpu));
        if (t_gpu && t_cpu->data) {
            ggml_backend_tensor_set(t_gpu, t_cpu->data, 0, ggml_nbytes(t_cpu));
        }
    }

    // Update EAGLE3 weight pointers to GPU versions
    auto remap = [&](ggml_tensor *& ptr) {
        if (ptr) {
            ggml_tensor * gpu_t = ggml_get_tensor(ctx_gpu, ggml_get_name(ptr));
            if (gpu_t) { ptr = gpu_t; }
        }
    };
    remap(e3->fc_w);
    remap(e3->hidden_norm);
    for (int il = 0; il < e3->n_decoder_layers; il++) {
        remap(e3->layers[il].attn_norm);
        remap(e3->layers[il].attn_q);
        remap(e3->layers[il].attn_k);
        remap(e3->layers[il].attn_v);
        remap(e3->layers[il].attn_out);
        remap(e3->layers[il].ffn_norm);
        remap(e3->layers[il].ffn_gate);
        remap(e3->layers[il].ffn_up);
        remap(e3->layers[il].ffn_down);
    }
    remap(e3->out_norm);
    remap(e3->lm_head_w);
    // d2t_map was already copied to d2t_buf, no need to remap

    e3->ctx_weights_gpu = ctx_gpu;
    e3->buf_weights_gpu = gpu_buf;

    size_t gpu_size = ggml_backend_buffer_get_size(gpu_buf);
    fprintf(stderr, "%s: uploaded %d EAGLE3 weight tensors to GPU (%.1f MiB)\n",
            __func__, n_tensors, (float)gpu_size / (1024.0f * 1024.0f));

    return true;
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

llama_eagle3 * llama_eagle3_init(const char * model_path, llama_context * ctx_tgt) {
    if (!model_path || !ctx_tgt) {
        fprintf(stderr, "%s: invalid arguments\n", __func__);
        return nullptr;
    }

    auto * e3 = new llama_eagle3;
    e3->ctx_tgt = ctx_tgt;

    // Default layer indices — computed from target model if not in GGUF
    // EAGLE3 default: [n_layers/4, n_layers/2, 3*n_layers/4]
    {
        const llama_model * model = llama_get_model(ctx_tgt);
        int n_layers = (int)model->hparams.n_layer;
        e3->n_feature_layers = 3;
        e3->layer_indices[0] = n_layers / 4;
        e3->layer_indices[1] = n_layers / 2;
        e3->layer_indices[2] = (3 * n_layers) / 4;
    }

    // Load weights from GGUF
    if (!load_eagle3_weights(e3, model_path)) {
        fprintf(stderr, "%s: failed to load EAGLE3 weights from %s\n", __func__, model_path);
        delete e3;
        return nullptr;
    }

    // Logits buffer is always target vocab size (we remap if draft vocab differs)
    e3->logits_buf.resize(e3->n_vocab, 0.0f);
    e3->hidden_buf.resize(e3->n_embd);
    e3->fused_buf.resize(e3->n_embd);

    // Detect target model's backend device
    // EAGLE3 graphs reference target model tensors (tok_embd, output, output_norm)
    // which may be on GPU — we must run EAGLE3 on the same device
    // Note: tok_embd may be on CPU even when layers are on GPU, so use model->output
    ggml_backend_dev_t eagle3_dev = nullptr;
    ggml_backend_buffer_type_t eagle3_buft = nullptr;
    {
        const llama_model * model = llama_get_model(ctx_tgt);
        // Check output (lm_head) first — it's offloaded to GPU with the output layer
        ggml_tensor * probe = model->output ? model->output : model->tok_embd;
        if (probe && probe->buffer) {
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(probe->buffer);
            ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
            if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                eagle3_dev = dev;
                eagle3_buft = buft;
            }
        }
    }

    // If target model is on GPU, upload EAGLE3 weights and tok_embd to the same device
    // This must happen BEFORE building graphs so weight tensor pointers are correct
    if (eagle3_dev) {
        if (!upload_weights_to_gpu(e3, eagle3_buft)) {
            fprintf(stderr, "%s: failed to upload weights to GPU, falling back to CPU\n", __func__);
            eagle3_dev = nullptr;
            eagle3_buft = nullptr;
        }
        // Note: tok_embd embedding lookup is done on CPU in eval() to avoid
        // CUDA get_rows limitations with quantized types (q4_K, etc.)
    }

    // Build the FC fusion graph
    if (!build_fc_graph(e3)) {
        fprintf(stderr, "%s: failed to build FC graph\n", __func__);
        if (e3->buf_weights_gpu) { ggml_backend_buffer_free(e3->buf_weights_gpu); }
        if (e3->ctx_weights_gpu) { ggml_free(e3->ctx_weights_gpu); }
        if (e3->ctx_weights) { ggml_free(e3->ctx_weights); }
        delete e3;
        return nullptr;
    }

    // Create KV cache TENSORS (metadata only, no data allocation yet —
    // backend hasn't been created).  build_decoder_graph needs the tensor
    // pointers for ggml_view_1d / ggml_view_3d during graph construction.
    // Actual buffer allocation happens after the backend is initialized.
    {
        ggml_init_params kv_params = {
            /*.mem_size =*/ 2 * ggml_tensor_overhead() + 16,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc =*/ true,
        };
        e3->ctx_kv = ggml_init(kv_params);
        if (e3->ctx_kv) {
            e3->kv_k = ggml_new_tensor_3d(e3->ctx_kv, GGML_TYPE_F32,
                e3->head_dim, e3->n_head_kv,
                llama_eagle3::MAX_ROLLOUT * llama_eagle3::MAX_CHAINS);
            e3->kv_v = ggml_new_tensor_3d(e3->ctx_kv, GGML_TYPE_F32,
                e3->head_dim, e3->n_head_kv,
                llama_eagle3::MAX_ROLLOUT * llama_eagle3::MAX_CHAINS);
            ggml_set_name(e3->kv_k, "eagle3_kv_k");
            ggml_set_name(e3->kv_v, "eagle3_kv_v");
        }
        e3->kv_len = 0;
        e3->cur_chain = 0;
        for (int c = 0; c < llama_eagle3::MAX_CHAINS; c++) {
            e3->kv_len_chain[c] = 0;
        }
    }

    // Build the decoder graph (uses kv_k/kv_v tensor metadata for views)
    if (!build_decoder_graph(e3)) {
        fprintf(stderr, "%s: failed to build decoder graph\n", __func__);
        if (e3->ctx_fc) { ggml_free(e3->ctx_fc); }
        if (e3->buf_weights_gpu) { ggml_backend_buffer_free(e3->buf_weights_gpu); }
        if (e3->ctx_weights_gpu) { ggml_free(e3->ctx_weights_gpu); }
        if (e3->ctx_weights) { ggml_free(e3->ctx_weights); }
        delete e3;
        return nullptr;
    }

    // Initialize backends — use GPU if target model is on GPU, else CPU
    const char * func = __func__;
    auto init_backend = [&](const char * label) -> ggml_backend_t {
        ggml_backend_t be = nullptr;
        if (eagle3_dev) {
            be = ggml_backend_dev_init(eagle3_dev, nullptr);
        }
        if (!be) {
            be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        }
        if (!be) {
            fprintf(stderr, "%s: failed to initialize backend for %s\n", func, label);
        }
        return be;
    };

    e3->backend_fc = init_backend("FC");
    if (!e3->backend_fc) {
        if (e3->ctx_ggml) { ggml_free(e3->ctx_ggml); }
        if (e3->ctx_fc) { ggml_free(e3->ctx_fc); }
        if (e3->buf_weights_gpu) { ggml_backend_buffer_free(e3->buf_weights_gpu); }
        if (e3->ctx_weights_gpu) { ggml_free(e3->ctx_weights_gpu); }
        if (e3->ctx_weights) { ggml_free(e3->ctx_weights); }
        delete e3;
        return nullptr;
    }

    e3->alloc_fc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(e3->backend_fc));
    if (!e3->alloc_fc ||
        !ggml_gallocr_reserve(e3->alloc_fc, e3->gf_fc) ||
        !ggml_gallocr_alloc_graph(e3->alloc_fc, e3->gf_fc)) {
        fprintf(stderr, "%s: failed to allocate FC graph\n", __func__);
        if (e3->alloc_fc) { ggml_gallocr_free(e3->alloc_fc); }
        ggml_backend_free(e3->backend_fc);
        if (e3->ctx_ggml) { ggml_free(e3->ctx_ggml); }
        if (e3->ctx_fc) { ggml_free(e3->ctx_fc); }
        if (e3->buf_weights_gpu) { ggml_backend_buffer_free(e3->buf_weights_gpu); }
        if (e3->ctx_weights_gpu) { ggml_free(e3->ctx_weights_gpu); }
        if (e3->ctx_weights) { ggml_free(e3->ctx_weights); }
        delete e3;
        return nullptr;
    }

    e3->backend = init_backend("decoder");
    if (!e3->backend) {
        ggml_gallocr_free(e3->alloc_fc);
        ggml_backend_free(e3->backend_fc);
        if (e3->ctx_ggml) { ggml_free(e3->ctx_ggml); }
        if (e3->ctx_fc) { ggml_free(e3->ctx_fc); }
        if (e3->buf_weights_gpu) { ggml_backend_buffer_free(e3->buf_weights_gpu); }
        if (e3->ctx_weights_gpu) { ggml_free(e3->ctx_weights_gpu); }
        if (e3->ctx_weights) { ggml_free(e3->ctx_weights); }
        delete e3;
        return nullptr;
    }

    // Now that backend exists, allocate the KV cache buffer.
    if (e3->ctx_kv && e3->kv_k && e3->kv_v) {
        e3->buf_kv = ggml_backend_alloc_ctx_tensors(e3->ctx_kv, e3->backend);
        if (e3->buf_kv) {
            ggml_backend_buffer_clear(e3->buf_kv, 0);
            fprintf(stderr, "%s: allocated EAGLE3 KV cache (%d slots/chain × %d chains)\n",
                    __func__, llama_eagle3::MAX_ROLLOUT, llama_eagle3::MAX_CHAINS);
        }
    }

    e3->alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(e3->backend));
    if (!e3->alloc ||
        !ggml_gallocr_reserve(e3->alloc, e3->gf) ||
        !ggml_gallocr_alloc_graph(e3->alloc, e3->gf)) {
        fprintf(stderr, "%s: failed to allocate decoder graph\n", __func__);
        if (e3->alloc) { ggml_gallocr_free(e3->alloc); }
        ggml_backend_free(e3->backend);
        ggml_gallocr_free(e3->alloc_fc);
        ggml_backend_free(e3->backend_fc);
        if (e3->ctx_ggml) { ggml_free(e3->ctx_ggml); }
        if (e3->ctx_fc) { ggml_free(e3->ctx_fc); }
        if (e3->buf_weights_gpu) { ggml_backend_buffer_free(e3->buf_weights_gpu); }
        if (e3->ctx_weights_gpu) { ggml_free(e3->ctx_weights_gpu); }
        if (e3->ctx_weights) { ggml_free(e3->ctx_weights); }
        delete e3;
        return nullptr;
    }

    // KV cache was already allocated above (before build_decoder_graph).

    fprintf(stderr, "%s: EAGLE3 initialized on %s (n_embd=%d, n_vocab=%d, n_head=%d, n_head_kv=%d, n_ff=%d, "
            "draft_vocab=%d, concat_input=%d, n_feature_layers=%d, n_decoder_layers=%d, layers=[",
            __func__, eagle3_dev ? "GPU" : "CPU",
            e3->n_embd, e3->n_vocab, e3->n_head, e3->n_head_kv, e3->n_ff,
            e3->n_draft_vocab, e3->has_concat_input ? 1 : 0, e3->n_feature_layers, e3->n_decoder_layers);
    for (int i = 0; i < e3->n_feature_layers; i++) {
        fprintf(stderr, "%s%d", i ? "," : "", e3->layer_indices[i]);
    }
    fprintf(stderr, "])\n");

    return e3;
}

void llama_eagle3_free(llama_eagle3 * eagle3) {
    if (!eagle3) {
        return;
    }

    if (eagle3->alloc_multi) {
        ggml_gallocr_free(eagle3->alloc_multi);
    }
    if (eagle3->ctx_multi) {
        ggml_free(eagle3->ctx_multi);
    }
    if (eagle3->alloc_batch) {
        ggml_gallocr_free(eagle3->alloc_batch);
    }
    if (eagle3->ctx_batch) {
        ggml_free(eagle3->ctx_batch);
    }
    if (eagle3->buf_kv) {
        ggml_backend_buffer_free(eagle3->buf_kv);
    }
    if (eagle3->ctx_kv) {
        ggml_free(eagle3->ctx_kv);
    }
    if (eagle3->alloc) {
        ggml_gallocr_free(eagle3->alloc);
    }
    if (eagle3->backend) {
        ggml_backend_free(eagle3->backend);
    }
    if (eagle3->ctx_ggml) {
        ggml_free(eagle3->ctx_ggml);
    }

    if (eagle3->alloc_fc) {
        ggml_gallocr_free(eagle3->alloc_fc);
    }
    if (eagle3->backend_fc) {
        ggml_backend_free(eagle3->backend_fc);
    }
    if (eagle3->ctx_fc) {
        ggml_free(eagle3->ctx_fc);
    }

    if (eagle3->buf_weights_gpu) {
        ggml_backend_buffer_free(eagle3->buf_weights_gpu);
    }
    if (eagle3->ctx_weights_gpu) {
        ggml_free(eagle3->ctx_weights_gpu);
    }
    if (eagle3->buf_weights) {
        ggml_backend_buffer_free(eagle3->buf_weights);
    }
    if (eagle3->ctx_weights) {
        ggml_free(eagle3->ctx_weights);
    }

    delete eagle3;
}

float * llama_eagle3_eval(llama_eagle3 * eagle3, const float * features, llama_token t_prev) {
    if (!eagle3) {
        return nullptr;
    }

    if (features) {
        // New speculation round: run FC fusion and reset KV cache.
        ggml_backend_tensor_set(eagle3->inp_features, features, 0,
            (size_t)eagle3->n_feature_layers * eagle3->n_embd * sizeof(float));

        enum ggml_status status = ggml_backend_graph_compute(eagle3->backend_fc, eagle3->gf_fc);
        if (status != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "%s: FC graph computation failed with status %d\n", __func__, (int)status);
            return nullptr;
        }

        ggml_backend_tensor_get(eagle3->out_fused, eagle3->fused_buf.data(), 0, eagle3->n_embd * sizeof(float));

        // Reset KV cache for fresh rollout — chain 0 is the canonical
        // single-rollout slot.  Tree-attention forks to chains 1..N before
        // step 1 (see fork_chain).
        eagle3->cur_chain = 0;
        for (int c = 0; c < llama_eagle3::MAX_CHAINS; c++) {
            eagle3->kv_len_chain[c] = 0;
        }
        eagle3->kv_len  = 0;
        eagle3->cur_pos = 0;
    } else if (eagle3->first_eval) {
        fprintf(stderr, "%s: features must be provided on first eval\n", __func__);
        return nullptr;
    }

    eagle3->first_eval = false;

    // Rebuild decoder graph for the current kv_len.  The graph structure
    // changes each step (attention width grows), so we rebuild rather than
    // reuse.  With 1 decoder layer the rebuild is <1ms.
    if (eagle3->ctx_ggml) { ggml_free(eagle3->ctx_ggml); eagle3->ctx_ggml = nullptr; }
    if (!build_decoder_graph(eagle3)) {
        fprintf(stderr, "%s: failed to rebuild decoder graph at kv_len=%d\n", __func__, eagle3->kv_len);
        return nullptr;
    }
    if (!ggml_gallocr_alloc_graph(eagle3->alloc, eagle3->gf)) {
        // Graph grew past reserved buffer — re-reserve and retry
        ggml_gallocr_reserve(eagle3->alloc, eagle3->gf);
        if (!ggml_gallocr_alloc_graph(eagle3->alloc, eagle3->gf)) {
            fprintf(stderr, "%s: failed to allocate decoder graph\n", __func__);
            return nullptr;
        }
    }

    // Set inputs: h_prev, tok_emb
    if (features) {
        ggml_backend_tensor_set(eagle3->inp_h_prev, eagle3->fused_buf.data(), 0, eagle3->n_embd * sizeof(float));
    } else {
        ggml_backend_tensor_set(eagle3->inp_h_prev, eagle3->hidden_buf.data(), 0, eagle3->n_embd * sizeof(float));
    }

    // Debug: dump inputs for parity comparison with Python validator
    if (features && getenv("EAGLE3_DEBUG_DUMP")) {
        const int feat_dim = eagle3->n_feature_layers * eagle3->n_embd;
        FILE * f = fopen("/tmp/eagle3_cpp_features.bin", "wb");
        if (f) {
            fwrite(features, sizeof(float), feat_dim, f);
            fclose(f);
            fprintf(stderr, "EAGLE3: dumped features (feat_dim=%d) to /tmp/eagle3_cpp_features.bin\n", feat_dim);
        }
        FILE * ff = fopen("/tmp/eagle3_cpp_fused.bin", "wb");
        if (ff) {
            fwrite(eagle3->fused_buf.data(), sizeof(float), eagle3->n_embd, ff);
            fclose(ff);
        }
        FILE * ft = fopen("/tmp/eagle3_cpp_token.bin", "wb");
        if (ft) {
            int32_t tok = (int32_t) t_prev;
            fwrite(&tok, sizeof(int32_t), 1, ft);
            fclose(ft);
        }
    }

    // Embed token on CPU (tok_embd may be quantized q4_K which CUDA get_rows can't handle)
    {
        const llama_model * model = llama_get_model(eagle3->ctx_tgt);
        ggml_tensor * tok_embd = model->tok_embd;
        const int n_embd = eagle3->n_embd;
        std::vector<float> emb(n_embd);

        // Check if tensor is on host (CPU) memory — GPU tensors have non-null data
        // that points to device memory, so we can't dereference it directly
        const bool is_host = !tok_embd->buffer ||
            ggml_backend_buft_is_host(ggml_backend_buffer_get_type(tok_embd->buffer));

        // Dequantize one row from tok_embd
        const auto * type_traits = ggml_get_type_traits(tok_embd->type);
        if (tok_embd->type == GGML_TYPE_F32) {
            if (is_host && tok_embd->data) {
                const float * data = (const float *)tok_embd->data;
                memcpy(emb.data(), data + (int64_t)t_prev * n_embd, n_embd * sizeof(float));
            } else {
                ggml_backend_tensor_get(tok_embd, emb.data(),
                    (int64_t)t_prev * n_embd * sizeof(float), n_embd * sizeof(float));
            }
        } else if (tok_embd->type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> row_f16(n_embd);
            if (is_host && tok_embd->data) {
                const ggml_fp16_t * data = (const ggml_fp16_t *)tok_embd->data;
                memcpy(row_f16.data(), data + (int64_t)t_prev * n_embd, n_embd * sizeof(ggml_fp16_t));
            } else {
                ggml_backend_tensor_get(tok_embd, row_f16.data(),
                    (int64_t)t_prev * n_embd * sizeof(ggml_fp16_t), n_embd * sizeof(ggml_fp16_t));
            }
            for (int i = 0; i < n_embd; i++) {
                emb[i] = ggml_fp16_to_fp32(row_f16[i]);
            }
        } else if (type_traits->to_float) {
            // Quantized type — use block-level dequantization
            const size_t block_size = ggml_blck_size(tok_embd->type);
            const size_t type_size  = ggml_type_size(tok_embd->type);
            const size_t row_size   = (n_embd / block_size) * type_size;
            std::vector<uint8_t> row_buf(row_size);

            if (is_host && tok_embd->data) {
                memcpy(row_buf.data(),
                    (const uint8_t *)tok_embd->data + (int64_t)t_prev * row_size,
                    row_size);
            } else {
                ggml_backend_tensor_get(tok_embd, row_buf.data(),
                    (int64_t)t_prev * row_size, row_size);
            }
            type_traits->to_float(row_buf.data(), emb.data(), n_embd);
        } else {
            fprintf(stderr, "%s: unsupported tok_embd type: %s\n", __func__,
                    ggml_type_name(tok_embd->type));
            return nullptr;
        }

        ggml_backend_tensor_set(eagle3->inp_tok_emb, emb.data(), 0, n_embd * sizeof(float));
    }

    // Set the position tensor for RoPE.  Each tree chain has its own KV
    // history, so the position must come from the active chain's occupancy,
    // not from a counter shared across chains.  In single-chain mode this is
    // identical to the old cur_pos behavior; single-step consumers call
    // _reset() before each iter so the position stays 0.
    if (eagle3->inp_pos) {
        const int32_t p = eagle3->kv_len_chain[eagle3->cur_chain];
        ggml_backend_tensor_set(eagle3->inp_pos, &p, 0, sizeof(int32_t));
    }

    // Compute decoder graph (includes KV cache write + attention)
    {
        enum ggml_status status = ggml_backend_graph_compute(eagle3->backend, eagle3->gf);
        if (status != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "%s: decoder graph computation failed with status %d\n", __func__, (int)status);
            return nullptr;
        }
    }

    // Advance the active chain's KV cache position for next rollout step.
    {
        int & cur_len = eagle3->kv_len_chain[eagle3->cur_chain];
        if (cur_len < llama_eagle3::MAX_ROLLOUT - 1) {
            cur_len++;
        }
        eagle3->kv_len = cur_len;
    }
    eagle3->cur_pos = eagle3->kv_len_chain[eagle3->cur_chain];

    // Extract hidden state
    ggml_backend_tensor_get(eagle3->out_hidden, eagle3->hidden_buf.data(), 0, eagle3->n_embd * sizeof(float));

    // Extract logits and handle draft vocab remapping
    if (eagle3->n_draft_vocab > 0 && !eagle3->d2t_buf.empty()) {
        // Draft vocab -> remap to target vocab
        std::vector<float> draft_logits(eagle3->n_draft_vocab);
        ggml_backend_tensor_get(eagle3->out_logits, draft_logits.data(), 0, eagle3->n_draft_vocab * sizeof(float));

        // Clear target logits (set to -inf so unmapped tokens have 0 probability)
        std::fill(eagle3->logits_buf.begin(), eagle3->logits_buf.end(), -INFINITY);

        // Map draft logits to target vocab positions
        for (int i = 0; i < eagle3->n_draft_vocab; i++) {
            // d2t is an offset table (SpecForge / EAGLE convention):
            // target_idx = draft_idx + d2t[draft_idx].  Flat ranges in
            // d2t come from dense regions in the target vocab.
            int32_t tgt_idx = i + eagle3->d2t_buf[i];
            if (tgt_idx >= 0 && tgt_idx < eagle3->n_vocab) {
                // Take max if multiple draft tokens map to same target token
                if (eagle3->logits_buf[tgt_idx] == -INFINITY) {
                    eagle3->logits_buf[tgt_idx] = draft_logits[i];
                } else {
                    // Log-sum-exp for duplicate mappings
                    float a = eagle3->logits_buf[tgt_idx];
                    float b = draft_logits[i];
                    eagle3->logits_buf[tgt_idx] = (a > b) ? a + logf(1.0f + expf(b - a))
                                                          : b + logf(1.0f + expf(a - b));
                }
            }
        }
    } else {
        // Direct output (no remapping needed)
        int logits_size = eagle3->n_draft_vocab > 0 ? eagle3->n_draft_vocab : eagle3->n_vocab;
        ggml_backend_tensor_get(eagle3->out_logits, eagle3->logits_buf.data(), 0, logits_size * sizeof(float));
    }

    if (getenv("EAGLE3_DEBUG_DUMP")) {
        FILE * fl = fopen("/tmp/eagle3_cpp_logits.bin", "wb");
        if (fl) {
            int logits_size = eagle3->n_draft_vocab > 0 ? eagle3->n_draft_vocab : eagle3->n_vocab;
            fwrite(eagle3->logits_buf.data(), sizeof(float), logits_size, fl);
            fclose(fl);
            fprintf(stderr, "EAGLE3: dumped %d logits to /tmp/eagle3_cpp_logits.bin\n", logits_size);
        }
    }

    return eagle3->logits_buf.data();
}

float * llama_eagle3_get_hidden(llama_eagle3 * eagle3) {
    if (!eagle3) {
        return nullptr;
    }
    return eagle3->hidden_buf.data();
}

const int32_t * llama_eagle3_get_layer_indices(const llama_eagle3 * eagle3) {
    if (!eagle3) {
        return nullptr;
    }
    return eagle3->layer_indices;
}

void llama_eagle3_reset(llama_eagle3 * eagle3) {
    if (!eagle3) {
        return;
    }
    eagle3->first_eval = true;
    eagle3->cur_pos    = 0;
    eagle3->kv_len     = 0;
    eagle3->cur_chain  = 0;
    for (int c = 0; c < llama_eagle3::MAX_CHAINS; c++) {
        eagle3->kv_len_chain[c] = 0;
    }
}

int32_t llama_eagle3_get_max_chains(const llama_eagle3 * eagle3) {
    (void) eagle3;
    return llama_eagle3::MAX_CHAINS;
}

int llama_eagle3_set_chain(llama_eagle3 * eagle3, int32_t idx) {
    if (!eagle3 || idx < 0 || idx >= llama_eagle3::MAX_CHAINS) {
        return -1;
    }
    eagle3->cur_chain = idx;
    eagle3->kv_len    = eagle3->kv_len_chain[idx];
    return 0;
}

int llama_eagle3_fork_chain(llama_eagle3 * eagle3, int32_t src, int32_t dst) {
    if (!eagle3 || !eagle3->kv_k || !eagle3->kv_v) { return -1; }
    if (src < 0 || src >= llama_eagle3::MAX_CHAINS) { return -1; }
    if (dst < 0 || dst >= llama_eagle3::MAX_CHAINS) { return -1; }
    if (src == dst) { return 0; }

    const int kv_len   = eagle3->kv_len_chain[src];
    const int per_pos  = eagle3->head_dim * eagle3->n_head_kv;
    const size_t row_bytes = (size_t) per_pos * sizeof(float);
    const size_t slot_bytes = (size_t) llama_eagle3::MAX_ROLLOUT * row_bytes;
    const size_t copy_bytes = (size_t) kv_len * row_bytes;
    const size_t src_off = (size_t) src * slot_bytes;
    const size_t dst_off = (size_t) dst * slot_bytes;

    if (kv_len > 0) {
        std::vector<uint8_t> tmp(copy_bytes);
        ggml_backend_tensor_get(eagle3->kv_k, tmp.data(), src_off, copy_bytes);
        ggml_backend_tensor_set(eagle3->kv_k, tmp.data(), dst_off, copy_bytes);
        ggml_backend_tensor_get(eagle3->kv_v, tmp.data(), src_off, copy_bytes);
        ggml_backend_tensor_set(eagle3->kv_v, tmp.data(), dst_off, copy_bytes);
    }
    eagle3->kv_len_chain[dst] = kv_len;
    if (eagle3->cur_chain == dst) {
        eagle3->kv_len = kv_len;
    }
    return 0;
}

void llama_eagle3_reset_chain(llama_eagle3 * eagle3, int32_t idx) {
    if (!eagle3 || idx < 0 || idx >= llama_eagle3::MAX_CHAINS) { return; }
    eagle3->kv_len_chain[idx] = 0;
    if (eagle3->cur_chain == idx) {
        eagle3->kv_len = 0;
    }
}

const int32_t * llama_eagle3_get_d2t(const llama_eagle3 * eagle3) {
    if (!eagle3 || eagle3->d2t_buf.empty()) {
        return nullptr;
    }
    return eagle3->d2t_buf.data();
}

int32_t llama_eagle3_get_draft_vocab_size(const llama_eagle3 * eagle3) {
    if (!eagle3) {
        return 0;
    }
    return eagle3->n_draft_vocab;
}

int32_t llama_eagle3_get_n_feature_layers(const llama_eagle3 * eagle3) {
    if (!eagle3) {
        return 0;
    }
    return eagle3->n_feature_layers;
}

void llama_eagle3_set_hidden(llama_eagle3 * eagle3, const float * hidden) {
    if (!eagle3 || !hidden) {
        return;
    }
    memcpy(eagle3->hidden_buf.data(), hidden, eagle3->n_embd * sizeof(float));
}

int32_t llama_eagle3_get_n_embd(const llama_eagle3 * eagle3) {
    if (!eagle3) {
        return 0;
    }
    return eagle3->n_embd;
}

// ---------------------------------------------------------------------------
// Batch eval: build batched decoder graph and evaluate N tokens simultaneously
// The graph is identical to the single-token graph but with [n_embd, N] tensors.
// Single-token attention simplifies to output=V for each chain independently.
// ---------------------------------------------------------------------------

static bool build_batch_decoder_graph(llama_eagle3 * e3, int n_batch) {
    const llama_model * model = llama_get_model(e3->ctx_tgt);
    const int n_embd = e3->n_embd;
    const float norm_eps = e3->norm_eps;

    ggml_tensor * lm_head_w = e3->lm_head_w ? e3->lm_head_w : model->output;
    ggml_tensor * out_norm_w = e3->out_norm ? e3->out_norm : model->output_norm;
    int logits_dim = (e3->n_draft_vocab > 0) ? e3->n_draft_vocab : e3->n_vocab;
    if (!e3->lm_head_w) { lm_head_w = model->output; logits_dim = e3->n_vocab; }
    if (!lm_head_w) { return false; }

    // Free previous batch graph
    if (e3->alloc_batch) { ggml_gallocr_free(e3->alloc_batch); e3->alloc_batch = nullptr; }
    if (e3->ctx_batch) { ggml_free(e3->ctx_batch); e3->ctx_batch = nullptr; }

    const size_t graph_size = (size_t) std::max(128, 128 + e3->n_decoder_layers * 96);
    struct ggml_init_params params = {
        ggml_tensor_overhead() * (160 + (size_t) e3->n_decoder_layers * 96) + ggml_graph_overhead_custom(graph_size, false),
        nullptr, true,
    };
    ggml_context * ctx0 = ggml_init(params);
    if (!ctx0) { return false; }

    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, graph_size, false);

    // Inputs: [n_embd, n_batch]
    ggml_tensor * h_prev = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_batch);
    ggml_set_name(h_prev, "h_batch");
    ggml_set_input(h_prev);

    ggml_tensor * tok_emb = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_batch);
    ggml_set_name(tok_emb, "tok_batch");
    ggml_set_input(tok_emb);

    // x = embed + h_prev [n_embd, n_batch]
    ggml_tensor * x = ggml_add(ctx0, tok_emb, h_prev);

    // Self-attention: single-token per chain → output = V (with GQA repeat)
    ggml_tensor * x_norm = ggml_rms_norm(ctx0, x, norm_eps);
    x_norm = ggml_mul(ctx0, x_norm, e3->attn_norm);

    // For concat input mode
    ggml_tensor * qkv_input;
    if (e3->has_concat_input && e3->hidden_norm) {
        ggml_tensor * h_norm = ggml_rms_norm(ctx0, h_prev, norm_eps);
        h_norm = ggml_mul(ctx0, h_norm, e3->hidden_norm);
        qkv_input = ggml_concat(ctx0, x_norm, h_norm, 0);  // [2*n_embd, n_batch]
    } else {
        qkv_input = x_norm;
    }

    ggml_tensor * v = ggml_mul_mat(ctx0, e3->attn_v, qkv_input);

    // GQA repeat: V [head_dim*n_head_kv, n_batch] → [head_dim*n_head, n_batch]
    ggml_tensor * attn;
    if (e3->n_head_kv < e3->n_head) {
        int repeat_factor = e3->n_head / e3->n_head_kv;
        ggml_tensor * v_3d = ggml_reshape_3d(ctx0, v, e3->head_dim, e3->n_head_kv, n_batch);
        ggml_tensor * v_rep = ggml_repeat(ctx0, v_3d,
            ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, e3->head_dim, e3->n_head_kv * repeat_factor, n_batch));
        attn = ggml_reshape_2d(ctx0, v_rep, e3->head_dim * e3->n_head, n_batch);
    } else {
        attn = v;
    }
    attn = ggml_mul_mat(ctx0, e3->attn_out, attn);
    x = ggml_add(ctx0, x, attn);

    // FFN
    ggml_tensor * x_ffn = ggml_rms_norm(ctx0, x, norm_eps);
    x_ffn = ggml_mul(ctx0, x_ffn, e3->ffn_norm);
    ggml_tensor * gate = ggml_mul_mat(ctx0, e3->ffn_gate, x_ffn);
    gate = ggml_silu(ctx0, gate);
    ggml_tensor * up = ggml_mul_mat(ctx0, e3->ffn_up, x_ffn);
    gate = ggml_mul(ctx0, gate, up);
    ggml_tensor * ffn_out = ggml_mul_mat(ctx0, e3->ffn_down, gate);
    x = ggml_add(ctx0, x, ffn_out);
    ggml_set_name(x, "hidden_batch");

    // LM head → [logits_dim, n_batch]
    ggml_tensor * logits;
    if (out_norm_w) {
        ggml_tensor * normed = ggml_rms_norm(ctx0, x, norm_eps);
        normed = ggml_mul(ctx0, normed, out_norm_w);
        logits = ggml_mul_mat(ctx0, lm_head_w, normed);
    } else {
        logits = ggml_mul_mat(ctx0, lm_head_w, x);
    }
    logits = ggml_reshape_2d(ctx0, logits, logits_dim, n_batch);
    ggml_set_name(logits, "logits_batch");

    ggml_set_output(logits);
    ggml_set_output(x);
    ggml_build_forward_expand(gf, logits);

    // Allocate
    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(e3->backend));
    if (!alloc || !ggml_gallocr_reserve(alloc, gf) || !ggml_gallocr_alloc_graph(alloc, gf)) {
        fprintf(stderr, "%s: failed to allocate batch graph (n_batch=%d)\n", __func__, n_batch);
        if (alloc) { ggml_gallocr_free(alloc); }
        ggml_free(ctx0);
        return false;
    }

    e3->ctx_batch = ctx0;
    e3->gf_batch = gf;
    e3->alloc_batch = alloc;
    e3->inp_h_batch = h_prev;
    e3->inp_tok_batch = tok_emb;
    e3->out_logits_batch = logits;
    e3->out_hidden_batch = x;
    e3->batch_n = n_batch;

    return true;
}

// Embed multiple tokens on CPU
static bool embed_tokens_cpu(llama_context * ctx_tgt, const llama_token * tokens,
                              int n_batch, float * out, int n_embd) {
    const llama_model * model = llama_get_model(ctx_tgt);
    ggml_tensor * tok_embd = model->tok_embd;

    const bool is_host = !tok_embd->buffer ||
        ggml_backend_buft_is_host(ggml_backend_buffer_get_type(tok_embd->buffer));

    for (int b = 0; b < n_batch; b++) {
        llama_token t = tokens[b];
        float * dst = out + (size_t)b * n_embd;

        if (tok_embd->type == GGML_TYPE_F32) {
            if (is_host && tok_embd->data) {
                memcpy(dst, (const float *)tok_embd->data + (int64_t)t * n_embd, n_embd * sizeof(float));
            } else {
                ggml_backend_tensor_get(tok_embd, dst,
                    (int64_t)t * n_embd * sizeof(float), n_embd * sizeof(float));
            }
        } else if (tok_embd->type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> row(n_embd);
            if (is_host && tok_embd->data) {
                memcpy(row.data(), (const ggml_fp16_t *)tok_embd->data + (int64_t)t * n_embd,
                       n_embd * sizeof(ggml_fp16_t));
            } else {
                ggml_backend_tensor_get(tok_embd, row.data(),
                    (int64_t)t * n_embd * sizeof(ggml_fp16_t), n_embd * sizeof(ggml_fp16_t));
            }
            for (int i = 0; i < n_embd; i++) { dst[i] = ggml_fp16_to_fp32(row[i]); }
        } else {
            const auto * traits = ggml_get_type_traits(tok_embd->type);
            if (!traits || !traits->to_float) { return false; }
            size_t bs = ggml_blck_size(tok_embd->type);
            size_t ts = ggml_type_size(tok_embd->type);
            size_t row_size = (n_embd / bs) * ts;
            std::vector<uint8_t> buf(row_size);
            if (is_host && tok_embd->data) {
                memcpy(buf.data(), (const uint8_t *)tok_embd->data + (int64_t)t * row_size, row_size);
            } else {
                ggml_backend_tensor_get(tok_embd, buf.data(), (int64_t)t * row_size, row_size);
            }
            traits->to_float(buf.data(), dst, n_embd);
        }
    }
    return true;
}

float * llama_eagle3_eval_batch(
        llama_eagle3 * eagle3,
        const float * h_prev_batch,
        const float * features,
        const llama_token * tokens,
        int n_batch) {
    // Tree-attention path.  Old implementation drove a fused single-step
    // graph (build_batch_decoder_graph) that used V-PASSTHROUGH with TILED
    // GQA and never accumulated K/V between calls — silently wrong once
    // training switched to real attention with seq_len > 1 KV history.
    //
    // New behavior: each chain has its own KV slot in eagle3->kv_k/kv_v
    // (cur_chain selects which one).  We loop over chains, switch
    // cur_chain, and call llama_eagle3_eval(nullptr, tokens[k]) for
    // each chain so it accumulates against ITS history.  Caller must
    // have called llama_eagle3_fork_chain(0, k) for each chain k > 0
    // before the first eval_batch (to seed chains with the shared step-0
    // prefix).
    if (!eagle3 || !tokens || n_batch <= 0) { return nullptr; }
    if (n_batch > llama_eagle3::MAX_CHAINS) {
        fprintf(stderr, "%s: n_batch=%d exceeds MAX_CHAINS=%d\n",
                __func__, n_batch, llama_eagle3::MAX_CHAINS);
        return nullptr;
    }

    const int n_embd = eagle3->n_embd;
    const int logits_dim = eagle3->n_vocab;

    eagle3->logits_batch_buf.resize((size_t) logits_dim * n_batch);
    eagle3->hidden_batch_buf.resize((size_t) n_embd     * n_batch);
    eagle3->batch_n = n_batch;

    const int prior_chain = eagle3->cur_chain;

    for (int k = 0; k < n_batch; k++) {
        // Switch active chain so eval() reads/writes chain k's KV slot.
        if (llama_eagle3_set_chain(eagle3, k) != 0) { return nullptr; }

        // Inject this chain's h_prev.  eval(nullptr, ...) below reads its
        // h_prev from hidden_buf, so choose the source before every call.
        if (h_prev_batch) {
            const float * h_src = h_prev_batch + (size_t) k * n_embd;
            memcpy(eagle3->hidden_buf.data(), h_src, (size_t) n_embd * sizeof(float));
            eagle3->first_eval = false;
        } else if (k == 0 && features) {
            // Single FC pass for the batch; every chain reuses fused_buf.
            ggml_backend_tensor_set(eagle3->inp_features, features, 0,
                (size_t) eagle3->n_feature_layers * n_embd * sizeof(float));
            if (ggml_backend_graph_compute(eagle3->backend_fc, eagle3->gf_fc) != GGML_STATUS_SUCCESS) {
                eagle3->cur_chain = prior_chain;
                eagle3->kv_len = eagle3->kv_len_chain[prior_chain];
                return nullptr;
            }
            ggml_backend_tensor_get(eagle3->out_fused, eagle3->fused_buf.data(), 0,
                (size_t) n_embd * sizeof(float));
            memcpy(eagle3->hidden_buf.data(), eagle3->fused_buf.data(),
                   (size_t) n_embd * sizeof(float));
            eagle3->first_eval = false;
        } else if (k > 0) {
            // eval() overwrites hidden_buf with its own output hidden, so
            // every chain after the first restores the shared step-0 prefix.
            memcpy(eagle3->hidden_buf.data(), eagle3->fused_buf.data(),
                   (size_t) n_embd * sizeof(float));
        }

        // eval(nullptr, t) so we don't re-run FC; uses fused_buf as h_prev.
        float * step_logits = llama_eagle3_eval(eagle3, nullptr, tokens[k]);
        if (!step_logits) {
            eagle3->cur_chain = prior_chain;
            eagle3->kv_len = eagle3->kv_len_chain[prior_chain];
            return nullptr;
        }
        memcpy(eagle3->logits_batch_buf.data() + (size_t) k * logits_dim,
               step_logits, (size_t) logits_dim * sizeof(float));

        const float * h_step = llama_eagle3_get_hidden(eagle3);
        if (h_step) {
            memcpy(eagle3->hidden_batch_buf.data() + (size_t) k * n_embd,
                   h_step, (size_t) n_embd * sizeof(float));
        }
    }

    // Restore the previously active chain so callers using the single-chain
    // eval() path aren't surprised by a chain switch.
    eagle3->cur_chain = prior_chain;
    eagle3->kv_len    = eagle3->kv_len_chain[prior_chain];

    return eagle3->logits_batch_buf.data();
}

float * llama_eagle3_get_hidden_batch(llama_eagle3 * eagle3) {
    if (!eagle3) { return nullptr; }
    return eagle3->hidden_batch_buf.data();
}

// ---------------------------------------------------------------------------
// Multi-step unrolled eval: N decoder steps in one graph
// ---------------------------------------------------------------------------

static bool build_multistep_graph(llama_eagle3 * e3, int n_steps) {
    const llama_model * model = llama_get_model(e3->ctx_tgt);
    const int n_embd = e3->n_embd;
    const float norm_eps = e3->norm_eps;

    ggml_tensor * lm_head_w = e3->lm_head_w ? e3->lm_head_w : model->output;
    ggml_tensor * out_norm_w = e3->out_norm ? e3->out_norm : model->output_norm;
    int logits_dim = (e3->n_draft_vocab > 0) ? e3->n_draft_vocab : e3->n_vocab;
    if (!e3->lm_head_w) { lm_head_w = model->output; logits_dim = e3->n_vocab; }
    if (!lm_head_w) { return false; }

    if (e3->alloc_multi) { ggml_gallocr_free(e3->alloc_multi); e3->alloc_multi = nullptr; }
    if (e3->ctx_multi) { ggml_free(e3->ctx_multi); e3->ctx_multi = nullptr; }
    e3->out_logits_multi.clear();
    e3->out_hidden_multi.clear();

    // Need enough tensors for N unrolled decoder steps
    const size_t graph_size = (size_t)n_steps * 64 + 128;
    struct ggml_init_params params = {
        ggml_tensor_overhead() * (n_steps * 64 + 128) + ggml_graph_overhead_custom(graph_size, false),
        nullptr, true,
    };
    ggml_context * ctx0 = ggml_init(params);
    if (!ctx0) { return false; }

    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, graph_size, false);

    // Inputs
    ggml_tensor * h_init = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_embd);
    ggml_set_name(h_init, "h_init");
    ggml_set_input(h_init);

    ggml_tensor * tok0_emb = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_embd);
    ggml_set_name(tok0_emb, "tok0_emb");
    ggml_set_input(tok0_emb);

    ggml_tensor * dummy_emb = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_embd);
    ggml_set_name(dummy_emb, "dummy_emb");
    ggml_set_input(dummy_emb);

    ggml_tensor * h_prev = h_init;

    for (int step = 0; step < n_steps; step++) {
        // Token embedding: real for step 0, dummy for steps 1+
        ggml_tensor * tok = (step == 0) ? tok0_emb : dummy_emb;

        // x = emb + h_prev
        ggml_tensor * x = ggml_add(ctx0, tok, h_prev);

        // Self-attention (single token: output = V)
        ggml_tensor * x_norm = ggml_rms_norm(ctx0, x, norm_eps);
        x_norm = ggml_mul(ctx0, x_norm, e3->attn_norm);

        ggml_tensor * qkv_input;
        if (e3->has_concat_input && e3->hidden_norm) {
            ggml_tensor * h_norm = ggml_rms_norm(ctx0, h_prev, norm_eps);
            h_norm = ggml_mul(ctx0, h_norm, e3->hidden_norm);
            qkv_input = ggml_concat(ctx0, x_norm, h_norm, 0);
        } else {
            qkv_input = x_norm;
        }

        ggml_tensor * v = ggml_mul_mat(ctx0, e3->attn_v, ggml_reshape_2d(ctx0, qkv_input, qkv_input->ne[0], 1));
        ggml_tensor * attn;
        if (e3->n_head_kv < e3->n_head) {
            int rep = e3->n_head / e3->n_head_kv;
            ggml_tensor * v_3d = ggml_reshape_3d(ctx0, v, e3->head_dim, e3->n_head_kv, 1);
            ggml_tensor * v_rep = ggml_repeat(ctx0, v_3d,
                ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, e3->head_dim, e3->n_head_kv * rep, 1));
            attn = ggml_reshape_1d(ctx0, v_rep, e3->head_dim * e3->n_head);
        } else {
            attn = ggml_reshape_1d(ctx0, v, e3->head_dim * e3->n_head);
        }
        attn = ggml_mul_mat(ctx0, e3->attn_out, ggml_reshape_2d(ctx0, attn, e3->n_embd, 1));
        attn = ggml_reshape_1d(ctx0, attn, n_embd);
        x = ggml_add(ctx0, x, attn);

        // FFN
        ggml_tensor * x_ffn = ggml_rms_norm(ctx0, x, norm_eps);
        x_ffn = ggml_mul(ctx0, x_ffn, e3->ffn_norm);
        ggml_tensor * x_ffn_2d = ggml_reshape_2d(ctx0, x_ffn, n_embd, 1);
        ggml_tensor * gate = ggml_mul_mat(ctx0, e3->ffn_gate, x_ffn_2d);
        gate = ggml_silu(ctx0, gate);
        ggml_tensor * up = ggml_mul_mat(ctx0, e3->ffn_up, x_ffn_2d);
        gate = ggml_mul(ctx0, gate, up);
        ggml_tensor * ffn_out = ggml_mul_mat(ctx0, e3->ffn_down, gate);
        ffn_out = ggml_reshape_1d(ctx0, ffn_out, n_embd);
        x = ggml_add(ctx0, x, ffn_out);

        // Mark hidden as output
        char hname[32];
        snprintf(hname, sizeof(hname), "h_%d", step);
        ggml_set_name(x, hname);
        ggml_set_output(x);
        e3->out_hidden_multi.push_back(x);

        // LM head → logits
        ggml_tensor * logits;
        if (out_norm_w) {
            ggml_tensor * normed = ggml_rms_norm(ctx0, x, norm_eps);
            normed = ggml_mul(ctx0, normed, out_norm_w);
            normed = ggml_reshape_2d(ctx0, normed, n_embd, 1);
            logits = ggml_mul_mat(ctx0, lm_head_w, normed);
        } else {
            ggml_tensor * x_2d = ggml_reshape_2d(ctx0, x, n_embd, 1);
            logits = ggml_mul_mat(ctx0, lm_head_w, x_2d);
        }
        logits = ggml_reshape_1d(ctx0, logits, logits_dim);
        char lname[32];
        snprintf(lname, sizeof(lname), "l_%d", step);
        ggml_set_name(logits, lname);
        ggml_set_output(logits);
        e3->out_logits_multi.push_back(logits);

        ggml_build_forward_expand(gf, logits);

        // Chain: next step uses this hidden
        h_prev = x;
    }

    // Allocate
    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(e3->backend));
    if (!alloc || !ggml_gallocr_reserve(alloc, gf) || !ggml_gallocr_alloc_graph(alloc, gf)) {
        fprintf(stderr, "%s: failed to allocate multi-step graph (n_steps=%d)\n", __func__, n_steps);
        if (alloc) { ggml_gallocr_free(alloc); }
        ggml_free(ctx0);
        return false;
    }

    e3->ctx_multi = ctx0;
    e3->gf_multi = gf;
    e3->alloc_multi = alloc;
    e3->inp_h_multi = h_init;
    e3->inp_tok0_multi = tok0_emb;
    e3->inp_dummy_multi = dummy_emb;
    e3->multistep_n = n_steps;

    fprintf(stderr, "%s: built multi-step graph with %d steps\n", __func__, n_steps);
    return true;
}

float * llama_eagle3_eval_multistep(
        llama_eagle3 * eagle3,
        const float * features,
        llama_token t_prev,
        llama_token /*dummy_token*/,
        int n_steps) {
    // The original fused multistep graph used V-passthrough with TILED GQA and
    // no real attention or KV history — a stale shortcut from before the
    // training graph switched to real Q·K·V·RoPE attention with KV history
    // accumulation across seq_len.  That made step 1+ predictions diverge
    // from training silently.  Run real attention by chaining eval() calls
    // and sampling argmax tokens between steps.  Slower than a fused graph
    // but matches what the trained head actually expects.
    if (!eagle3 || !features || n_steps <= 0) { return nullptr; }

    const int n_embd  = eagle3->n_embd;
    const int n_vocab = eagle3->n_vocab;
    eagle3->logits_multi_buf.resize((size_t) n_vocab * n_steps);
    eagle3->hidden_multi_buf.resize((size_t) n_embd * n_steps);

    llama_token cur = t_prev;
    for (int s = 0; s < n_steps; ++s) {
        const float * features_in = (s == 0) ? features : nullptr;
        float * logits_step = llama_eagle3_eval(eagle3, features_in, cur);
        if (!logits_step) {
            fprintf(stderr, "%s: chained eval() failed at step %d\n", __func__, s);
            return nullptr;
        }
        memcpy(eagle3->logits_multi_buf.data() + (size_t) s * n_vocab,
               logits_step, (size_t) n_vocab * sizeof(float));

        const float * hidden_step = llama_eagle3_get_hidden(eagle3);
        if (hidden_step) {
            memcpy(eagle3->hidden_multi_buf.data() + (size_t) s * n_embd,
                   hidden_step, (size_t) n_embd * sizeof(float));
        }

        // Sample argmax for the next step's anchor token
        llama_token best = 0;
        float best_v = logits_step[0];
        for (int v = 1; v < n_vocab; ++v) {
            if (logits_step[v] > best_v) { best_v = logits_step[v]; best = (llama_token) v; }
        }
        cur = best;
    }
    eagle3->multistep_n = n_steps;
    return eagle3->logits_multi_buf.data();
}

float * llama_eagle3_get_multistep_logits(llama_eagle3 * eagle3, int step) {
    if (!eagle3 || step < 0 || step >= eagle3->multistep_n) { return nullptr; }
    return eagle3->logits_multi_buf.data() + (size_t)step * eagle3->n_vocab;
}
