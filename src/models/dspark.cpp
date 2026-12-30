#include "models.h"

#include "ggml-backend.h"
#include "llama-impl.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-jetspec.h"
#include "llama-saguaro.h"

#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <vector>

// DeepSeek-V4 DSpark backbone: stages are full DSV4 blocks, uniform sliding window (the draft KV ring)
void llama_model_dflash::load_hparams_dsv4(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK,                hparams.n_lora_q);
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,             hparams.n_swa);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,    hparams.n_ff_exp_arr, hparams.n_layer_all);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,                  hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,                 hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,                  hparams.expert_weights_norm);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,                   hparams.expert_gating_func);
    ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_EXP,              hparams.swiglu_clamp_exp, hparams.n_layer_all);
    if (!ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_SHEXP,       hparams.swiglu_clamp_shexp, hparams.n_layer_all, 0)) {
        hparams.swiglu_clamp_shexp = hparams.swiglu_clamp_exp;
    }
    ml.get_key(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,         hparams.dsv4_o_group_count);
    ml.get_key(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,           hparams.dsv4_o_lora_rank);
    ml.get_key(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, hparams.dsv4_hc_sinkhorn_iters);
    ml.get_key(LLM_KV_HYPER_CONNECTION_EPSILON,             hparams.dsv4_hc_eps);
    ml.get_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS,            hparams.dsv4_compress_ratios, false);
    ml.get_key(LLM_KV_HYPER_CONNECTION_SINGLE_PASS,         hparams.dsv4_hc_single_pass, false);

    GGML_ASSERT(hparams.dsv4_o_group_count > 0); // avoid div by zero

    if (hparams.expert_gating_func != LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS) {
        throw std::runtime_error("DSpark DSV4 draft expects sqrtsoftplus MoE scoring");
    }
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        if (hparams.dsv4_compress_ratios[il] != 0) {
            throw std::runtime_error("DSpark DSV4 draft expects uncompressed attention on all stages");
        }
    }

    GGML_ASSERT(hparams.n_swa > 0);
    if (hparams.dsv4_hc_single_pass) {
        // DeepSeek-V4.1 DSpark: block queries see the main-KV ring plus the block via the mask row of the
        // first query, so that row's SWA window must reach window_size positions before the anchor
        hparams.n_swa += 1;
    }
    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    hparams.set_swa_pattern(0);
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        hparams.is_swa_impl[il] = true;
    }
    hparams.rope_freq_base_train_swa  = hparams.rope_freq_base_train;
    hparams.rope_freq_scale_train_swa = hparams.rope_freq_scale_train;
}

// Mistral Large 4 DSpark: dense MLA stages, one sliding window, plain YaRN
void llama_model_dflash::load_hparams_mistral_large4(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_MLA,   hparams.n_embd_head_k_mla_impl);
    ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_MLA, hparams.n_embd_head_v_mla_impl);
    ml.get_key(LLM_KV_ROPE_SCALING_YARN_LOG_MUL,  hparams.rope_yarn_log_mul, false);
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,   hparams.n_swa);

    if (hparams.n_swa == 0) {
        throw std::runtime_error("DSpark Mistral Large 4 draft expects a sliding window");
    }
    if (hparams.n_embd_head_k_full != hparams.n_lora_kv + hparams.n_rot()) {
        throw std::runtime_error("DSpark Mistral Large 4 draft expects key_length == kv_lora_rank + rope dim");
    }

    // same as DSV4.1 DSpark: block uses the window of the anchor
    hparams.n_swa += 1;
    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    hparams.set_swa_pattern(0);
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        hparams.is_swa_impl[il] = true;
    }
    hparams.rope_freq_base_train_swa  = hparams.rope_freq_base_train;
    hparams.rope_freq_scale_train_swa = hparams.rope_freq_scale_train;
}

// DSpark = DFlash + a semi-autoregressive Markov head and Confidence head
void llama_model_dflash::load_tensors_dspark(int64_t n_vocab_draft) {
    LLAMA_LOAD_LOCALS;

    const int64_t dspark_markov_rank = ml->get_tensor_meta("markov_w1.weight")->ne[0];

    dspark_markov_w1   = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_W1, "weight"), { dspark_markov_rank, n_vocab }, 0);
    dspark_markov_w2   = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_W2, "weight"), { dspark_markov_rank, n_vocab_draft }, 0);
    dspark_markov_w2_b = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_W2, "bias"),   { n_vocab_draft }, TENSOR_NOT_REQUIRED);

    dspark_conf_proj   = create_tensor(tn(LLM_TENSOR_DSPARK_CONF_PROJ, "weight"), { n_embd + dspark_markov_rank, 1 }, TENSOR_NOT_REQUIRED);
    dspark_conf_proj_b = create_tensor(tn(LLM_TENSOR_DSPARK_CONF_PROJ, "bias"),   { 1 },             TENSOR_NOT_REQUIRED);

    // f_rnn: the rnn head also reads a mix of the target features of the last committed token
    const int64_t n_joint = (hparams.dspark_f_rnn ? 2*n_embd : n_embd) + 2*dspark_markov_rank;

    dspark_joint_proj   = create_tensor(tn(LLM_TENSOR_DSPARK_JOINT_PROJ, "weight"), { n_joint, 3*dspark_markov_rank }, TENSOR_NOT_REQUIRED);
    dspark_joint_proj_b = create_tensor(tn(LLM_TENSOR_DSPARK_JOINT_PROJ, "bias"),   { 3*dspark_markov_rank }, dspark_joint_proj ? 0 : TENSOR_NOT_REQUIRED);

    if (hparams.dspark_f_rnn) {
        dspark_markov_ctx_mix  = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_CTX_MIX,  "weight"), { (int64_t) target_layer_ids.size() }, 0);
        dspark_markov_ctx_norm = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_CTX_NORM, "weight"), { n_embd }, 0);
    }

    // the ML4 backbone loads its own mask_embd
    if (backbone == BACKBONE_BASE) {
        dspark_mask_embd = create_tensor(tn(LLM_TENSOR_DSPARK_MASK_EMBD, "weight"), { n_embd, hparams.dflash_block_size - 1 }, TENSOR_NOT_REQUIRED);
    }

    LLAMA_LOG_INFO("%s: DFlash with DSpark markov head (rank = %lld)\n", __func__, (long long) dspark_markov_rank);
}

void llama_model_dflash::load_tensors_layers_dsv4() {
    LLAMA_LOAD_LOCALS;

    const int64_t q_lora_rank     = hparams.n_lora_q;
    const int64_t n_ff_exp        = hparams.n_ff_exp();
    const int64_t n_expert_shared = hparams.n_expert_shared;
    const int64_t n_embd_head     = hparams.n_embd_head_k();
    const int64_t o_groups        = hparams.dsv4_o_group_count;
    const int64_t o_lora_rank     = hparams.dsv4_o_lora_rank;
    const int64_t hc_mult         = hparams.dsv4_hc_mult;
    const int64_t hc_dim          = hc_mult * n_embd;
    const int64_t hc_mix_dim      = (2 + hc_mult) * hc_mult;

    // single-pass mHC: collapse with the last FFN pre-mix, no hc_head
    if (!hparams.dsv4_hc_single_pass) {
        hc_head_fn    = create_tensor(tn(LLM_TENSOR_HC_HEAD_FN,    "weight"), {hc_dim, hc_mult}, 0);
        hc_head_base  = create_tensor(tn(LLM_TENSOR_HC_HEAD_BASE,  "weight"), {hc_mult}, 0);
        hc_head_scale = create_tensor(tn(LLM_TENSOR_HC_HEAD_SCALE, "weight"), {1}, 0);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm     = create_tensor(tn(LLM_TENSOR_ATTN_NORM,     "weight", i), {n_embd}, 0);
        layer.attn_sinks    = create_tensor(tn(LLM_TENSOR_ATTN_SINKS,    "weight", i), {n_head}, 0);
        layer.wq_a          = create_tensor(tn(LLM_TENSOR_ATTN_Q_A,      "weight", i), {n_embd, q_lora_rank}, 0);
        layer.attn_q_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_A_NORM, "weight", i), {q_lora_rank}, 0);
        layer.wq_b          = create_tensor(tn(LLM_TENSOR_ATTN_Q_B,      "weight", i), {q_lora_rank, n_head * n_embd_head}, 0);
        layer.wkv           = create_tensor(tn(LLM_TENSOR_ATTN_KV,       "weight", i), {n_embd, n_embd_head}, 0);
        layer.attn_kv_norm  = create_tensor(tn(LLM_TENSOR_ATTN_KV_NORM,  "weight", i), {n_embd_head}, 0);
        layer.wo_a          = create_tensor(tn(LLM_TENSOR_ATTN_OUT_A,    "weight", i), {n_head * n_embd_head / o_groups, o_lora_rank, o_groups}, TENSOR_ALLOW_RESHAPE);
        layer.wo_b          = create_tensor(tn(LLM_TENSOR_ATTN_OUT_B,    "weight", i), {o_groups * o_lora_rank, n_embd}, 0);

        layer.hc_attn_fn    = create_tensor(tn(LLM_TENSOR_HC_ATTN_FN,    "weight", i), {hc_dim, hc_mix_dim}, 0);
        layer.hc_attn_base  = create_tensor(tn(LLM_TENSOR_HC_ATTN_BASE,  "weight", i), {hc_mix_dim}, 0);
        layer.hc_attn_scale = create_tensor(tn(LLM_TENSOR_HC_ATTN_SCALE, "weight", i), {3}, 0);
        layer.hc_ffn_fn     = create_tensor(tn(LLM_TENSOR_HC_FFN_FN,     "weight", i), {hc_dim, hc_mix_dim}, 0);
        layer.hc_ffn_base   = create_tensor(tn(LLM_TENSOR_HC_FFN_BASE,   "weight", i), {hc_mix_dim}, 0);
        layer.hc_ffn_scale  = create_tensor(tn(LLM_TENSOR_HC_FFN_SCALE,  "weight", i), {3}, 0);

        layer.ffn_gate_inp    = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,    "weight", i), {n_embd, n_expert}, 0);
        layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias",   i), {n_expert}, 0);
        layer.ffn_norm        = create_tensor(tn(LLM_TENSOR_FFN_NORM,        "weight", i), {n_embd}, 0);

        layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {n_embd,   n_ff_exp, n_expert}, 0);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff_exp, n_embd,   n_expert}, 0);
        layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {n_embd,   n_ff_exp, n_expert}, 0);

        layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), {n_embd,                     n_ff_exp * n_expert_shared}, 0);
        layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {n_ff_exp * n_expert_shared, n_embd                    }, 0);
        layer.ffn_up_shexp   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), {n_embd,                     n_ff_exp * n_expert_shared}, 0);
    }
}

void llama_model_dflash::load_tensors_layers_mistral_large4() {
    LLAMA_LOAD_LOCALS;

    const int64_t kv_lora_rank      = hparams.n_lora_kv;
    const int64_t n_embd_head_k_mla = hparams.n_embd_head_k_mla();
    const int64_t n_embd_head_v_mla = hparams.n_embd_head_v_mla();
    const int64_t n_embd_head_nope  = n_embd_head_k_mla - n_rot;

    dspark_mask_embd = create_tensor(tn(LLM_TENSOR_DSPARK_MASK_EMBD, "weight"), { n_embd, hparams.dflash_block_size - 1 }, 0);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", i), { n_embd }, 0);
        layer.wq             = create_tensor(tn(LLM_TENSOR_ATTN_Q,         "weight", i), { n_embd, n_head * n_embd_head_k_mla }, 0);
        layer.wkv_a_mqa      = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_MQA,  "weight", i), { n_embd, kv_lora_rank + n_rot }, 0);
        layer.attn_kv_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_NORM, "weight", i), { kv_lora_rank }, 0);
        layer.wk_b           = create_tensor(tn(LLM_TENSOR_ATTN_K_B,       "weight", i), { n_embd_head_nope, kv_lora_rank, n_head }, 0);
        layer.wv_b           = create_tensor(tn(LLM_TENSOR_ATTN_V_B,       "weight", i), { kv_lora_rank, n_embd_head_v_mla, n_head }, 0);
        layer.wo             = create_tensor(tn(LLM_TENSOR_ATTN_OUT,       "weight", i), { n_head * n_embd_head_v_mla, n_embd }, 0);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), { n_embd }, 0);
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), { n_embd, n_ff }, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), { n_ff, n_embd }, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), { n_embd, n_ff }, 0);
    }
}

// DSpark block [anchor, mask_1, ..., mask_k] per sequence: slot k > 0 uses mask row k - 1, the anchor uses its (normed) token embedding
ggml_tensor * llama_model_dflash::build_dspark_inp_block(const llm_graph_context & g, const llama_model & model, ggml_tensor * inp_tokens) {
    ggml_context * ctx0 = g.ctx0;

    const int64_t n_embd   = g.n_embd;
    const int64_t n_tokens = g.n_tokens;

    ggml_tensor * tok_embd = get_tok_embd(g, model);

    const int64_t n_blocks     = g.ubatch.n_seqs_unq;
    const int64_t block_drafts = n_blocks > 0 ? n_tokens / n_blocks : 0;

    if (block_drafts == 0 || n_tokens % n_blocks != 0 || block_drafts > (int64_t) g.hparams.dflash_block_size) {
        // not a draft block (e.g. graph reserve)
        return ggml_get_rows(ctx0, tok_embd, inp_tokens);
    }

    // look up the whole block and view the anchor rows
    ggml_tensor * embd = ggml_get_rows(ctx0, tok_embd, inp_tokens);
    ggml_tensor * cur  = ggml_view_3d(ctx0, embd, n_embd, 1, n_blocks, embd->nb[1], (size_t) block_drafts * embd->nb[1], 0);
    if (model.tok_norm) {
        cur = g.build_norm(cur, model.tok_norm, nullptr, LLM_NORM_RMS, -1);
    }

    if (block_drafts > 1) {
        ggml_tensor * masks = ggml_view_3d(ctx0, model.dspark_mask_embd, n_embd, block_drafts - 1, 1,
                model.dspark_mask_embd->nb[1], model.dspark_mask_embd->nb[2], 0);
        masks = ggml_repeat_4d(ctx0, ggml_cast(ctx0, masks, GGML_TYPE_F32), n_embd, block_drafts - 1, n_blocks, 1);
        cur = ggml_concat(ctx0, cur, masks, 1);
    }

    return ggml_reshape_2d(ctx0, cur, n_embd, n_tokens);
}

// true when every draft row of the ubatch draws at 1/temp 0, i.e. argmax (the anchor rows hold f_rnn)
static bool dspark_draws_greedy(const llama_ubatch & ubatch, int64_t n_embd_state) {
    const int64_t n_blocks = ubatch.n_seqs_unq;
    if (!ubatch.embd_state || n_blocks == 0 || ubatch.n_tokens % n_blocks != 0) {
        return false;
    }
    const int64_t block_drafts = ubatch.n_tokens / n_blocks;
    for (int64_t r = 0; r < ubatch.n_tokens; ++r) {
        if (r % block_drafts != 0 && ubatch.embd_state[r*n_embd_state + 1] != 0.0f) {
            return false;
        }
    }
    return true;
}

// the rnn state input: a greedy graph has no draw chain, so it is reused only when the ubatch's greediness matches
class llm_graph_input_dspark_state final : public llm_graph_input_embd_h {
public:
    llm_graph_input_dspark_state(int64_t n_embd, bool greedy) : llm_graph_input_embd_h(n_embd, n_embd), greedy(greedy) {}

    bool can_reuse(const llm_graph_params & params) override {
        return llm_graph_input_embd_h::can_reuse(params) && dspark_draws_greedy(params.ubatch, n_embd_state) == greedy;
    }

    const bool greedy;
};

// Forward declaration for direct device-pointer megakernel dispatch.
static int dspark_mega_walk_internal(const llama_dspark_mega_params * params, bool weights_are_device_ptrs);

// DSpark (DFlash + Markov & Confidence head): Markov bias on the draft logits, chained per block position
// rnn_state: [n_embd, n_tokens] per-token state of the Inkling2 rnn head (see llama_batch_ext_select_n_embd_state)
//   anchor row: f_rnn, an extra rnn input; draft row i: [uniform | 1/temp | 0...] of its draw
//   each step draws its token at 1/temp (0: argmax) and packs [token, k, ids, probs] into h_nextn
// softcap_after_bias: softcap(base + bias) instead of leaving the logits uncapped
// greedy: every draw is argmax, h_nextn packs only [token]
static void build_dspark_markov_head(llm_graph_context & g, const llama_model & model, ggml_tensor * tokens, ggml_tensor * hidden = nullptr,
        ggml_tensor * rnn_state = nullptr, bool softcap_after_bias = false, bool greedy = false, bool compact_d2t = false) {
    ggml_context * ctx0 = g.ctx0;
    auto         & res  = g.res;

    ggml_tensor * w1 = model.dspark_markov_w1;
    ggml_tensor * w2 = model.dspark_markov_w2;
    GGML_ASSERT(w1 && w2 && "DSpark markov weights not loaded");

    // confidence head is optional
    const bool has_conf = model.dspark_conf_proj != nullptr;

    // rnn head: gated state carried across block positions
    const bool is_rnn = model.dspark_joint_proj != nullptr;
    GGML_ASSERT(!is_rnn || hidden != nullptr);

    ggml_tensor * base = res->t_logits; // [n_vocab, n_tokens]
    const int64_t n_vocab = base->ne[0];
    const int64_t n_tok   = base->ne[1];

    const auto it = model.gguf_kv.find("dflash.block_size");
    GGML_ASSERT(it != model.gguf_kv.end() && "DSpark draft requires 'dflash.block_size' in GGUF metadata");
    const int64_t block_size = std::stoi(it->second);
    GGML_ASSERT(block_size > 0);

    // bonus anchor (SpecForge exports): slot 0 is a bonus token, not a prediction slot
    const auto it_anchor          = model.gguf_kv.find("dflash.sample_from_anchor");
    const bool sample_from_anchor = it_anchor == model.gguf_kv.end() || it_anchor->second == "true";
    const int64_t i_draft_beg    = sample_from_anchor ? 0 : 1;

    const int64_t n_blocks = g.ubatch.n_seqs_unq;
    GGML_ASSERT(n_blocks > 0 && n_tok % n_blocks == 0 && "DSpark markov head requires equal-size blocks");
    // runtime tokens per block in this ubatch (anchor + drafted positions), bounded by training block_size
    const int64_t block_drafts = n_tok / n_blocks;
    if (block_drafts > block_size) {
        return;
    }

    // Weights That Stay persistent megakernel activation check (plugin-safe proc_address lookup).
    // Controlled by LLAMA_DSPARK_MEGAKERNEL=1 (or auto-enabled when GPU megakernel proc is present).
    const bool mega_enabled = llama_dspark_mega_is_enabled();
    if (mega_enabled) {
        static std::atomic<bool> s_mega_logged{false};
        if (!s_mega_logged.exchange(true, std::memory_order_relaxed)) {
            LLAMA_LOG_INFO("%s: DSpark Weights-That-Stay persistent megakernel active (gpu_proc=%s, rank=%lld, block_drafts=%lld)\n",
                    __func__,
                    llama_dspark_mega_has_gpu_proc() ? "yes" : "host_tiled",
                    (long long) w1->ne[0],
                    (long long) block_drafts);
        }
    }

    // anchor (committed last) token of every block: token 0 of each block, i.e. a strided view
    const size_t token_stride = (size_t) block_drafts * tokens->nb[0];
    const size_t base_stride = (size_t) block_drafts * base->nb[1];

    ggml_tensor * prev = ggml_view_2d(ctx0, tokens, 1, n_blocks, token_stride, 0);
    prev = ggml_cont_1d(ctx0, prev, n_blocks);

    const int64_t n_embd = g.hparams.n_embd;

    // n_rows values from offset off of the state at block position i, [n_rows, n_blocks]
    const auto state_rows = [&](int64_t n_rows, int64_t off, int64_t i) {
        return ggml_cont(ctx0, ggml_view_2d(ctx0, rnn_state, n_rows, n_blocks, (size_t) block_drafts * rnn_state->nb[1],
                i*rnn_state->nb[1] + off*ggml_element_size(rnn_state)));
    };

    ggml_tensor * f_rnn     = nullptr; // [n_embd, n_blocks]
    ggml_tensor * inv_temp  = nullptr; // [1, n_blocks]
    ggml_tensor * is_greedy = nullptr; // [1, n_blocks], 1 when inv_temp is 0
    if (rnn_state) {
        // the anchor row holds f_rnn, so it cannot be a draft row
        GGML_ASSERT(!sample_from_anchor && rnn_state->ne[0] == n_embd);
        f_rnn = state_rows(n_embd, 0, 0);
        if (block_drafts > i_draft_beg && !greedy) {
            inv_temp  = state_rows(1, 1, i_draft_beg);
            is_greedy = ggml_scale_bias(ctx0, ggml_step(ctx0, inv_temp), -1.0f, 1.0f);
        }
    }

    // compact draft-vocab mode (d2t): keep base, bias, softcap, argmax/top_k in [n_draft_vocab]
    // and map only the selected token IDs to target-vocab IDs via O(1) get_rows on d2t.
    ggml_tensor * d2t_i32 = nullptr; // [1, n_vocab] I32
    if (compact_d2t) {
        GGML_ASSERT(model.d2t && (model.d2t->type == GGML_TYPE_I32 || model.d2t->type == GGML_TYPE_I64));
        GGML_ASSERT(model.d2t->ne[0] == n_vocab);
        d2t_i32 = model.d2t->type == GGML_TYPE_I32
            ? ggml_reshape_2d(ctx0, model.d2t, 1, n_vocab)
            : ggml_reshape_2d(ctx0, ggml_cast(ctx0, model.d2t, GGML_TYPE_I32), 1, n_vocab);
    }

    // the draws keep the top n_cand candidates, q of the verifier is their distribution
    const int64_t n_cand = std::min<int64_t>(64, n_vocab);
    GGML_ASSERT(!rnn_state || 2 + 2*n_cand <= n_embd);

    // draw the token of block position i from softmax(top_k(col) * inv_temp), like the backend dist sampler
    // returns [n_embd, n_blocks] packed rows [token, n_cand, ids, probs] and sets the next prev
    const auto draw = [&](ggml_tensor * col, int64_t i, ggml_tensor *& next) {
        ggml_tensor * ids   = ggml_top_k(ctx0, col, n_cand); // [n_cand, n_blocks], unordered
        ggml_tensor * vals  = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, col, 1, n_vocab, n_blocks), ids), n_cand, n_blocks);

        // the top-k order can change between runs, sort by logit so a seed draws the same tokens
        ggml_tensor * order = ggml_argsort(ctx0, vals, GGML_SORT_ORDER_DESC);
        ids  = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, ids,  1, n_cand, n_blocks), order), n_cand, n_blocks);
        vals = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, vals, 1, n_cand, n_blocks), order), n_cand, n_blocks);

        ggml_tensor * probs = ggml_soft_max(ctx0, ggml_mul(ctx0, vals, inv_temp));

        // index of the first candidate whose cumulative probability passes the uniform
        ggml_tensor * n_over = ggml_sum_rows(ctx0, ggml_step(ctx0, ggml_sub(ctx0, ggml_cumsum(ctx0, probs), state_rows(1, 0, i))));
        ggml_tensor * idx    = ggml_cast(ctx0, ggml_scale_bias(ctx0, ggml_clamp(ctx0, n_over, 1.0f, (float) n_cand), -1.0f, (float) n_cand), GGML_TYPE_I32);

        ggml_tensor * tgt_ids = compact_d2t
            ? ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, d2t_i32, ggml_reshape_1d(ctx0, ids, n_cand * n_blocks)), n_cand, n_blocks)
            : ids;
        ggml_tensor * ids_f  = ggml_cast(ctx0, tgt_ids, GGML_TYPE_F32);
        ggml_tensor * drawn  = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, ids_f, 1, n_cand, n_blocks), idx), 1, n_blocks);
        ggml_tensor * am_id  = ggml_argmax(ctx0, col);
        if (compact_d2t) {
            am_id = ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, d2t_i32, am_id), n_blocks);
        }
        ggml_tensor * argmax = ggml_reshape_2d(ctx0, ggml_cast(ctx0, am_id, GGML_TYPE_F32), 1, n_blocks);

        // greedy keeps the exact argmax
        ggml_tensor * tok = ggml_add(ctx0, drawn, ggml_mul(ctx0, is_greedy, ggml_sub(ctx0, argmax, drawn)));
        next = ggml_cast(ctx0, ggml_reshape_1d(ctx0, tok, n_blocks), GGML_TYPE_I32);

        ggml_tensor * k_col = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, n_blocks), (float) n_cand);
        ggml_tensor * row   = ggml_concat(ctx0, ggml_concat(ctx0, ggml_concat(ctx0, tok, k_col, 0), ids_f, 0), probs, 0);
        return ggml_pad(ctx0, row, n_embd - row->ne[0], 0, 0, 0);
    };

    const float softcap = softcap_after_bias ? g.hparams.f_final_logit_softcapping : 0.0f;

    ggml_tensor * cat      = nullptr;
    ggml_tensor * cat_conf = nullptr;
    ggml_tensor * cat_draw = nullptr;

    // the rnn head returns its tokens in h_nextn: build the block logits only when the ubatch has output rows
    const bool out_logits = !rnn_state || g.n_outputs > 0;

    // Live greedy Weights-That-Stay persistent megakernel graph path:
    // Dispatches directly via dspark_mega_walk_internal() when LLAMA_DSPARK_MEGAKERNEL=1,
    // greedy mode without full-block output logits, and either host FP32 OR device-resident CUDA FP32
    // Markov weights (direct device-pointer zero-copy path!).
    const auto is_host_f32 = [](const ggml_tensor * t) {
        return t != nullptr && t->type == GGML_TYPE_F32 && t->data != nullptr &&
               (t->buffer == nullptr || ggml_backend_buffer_is_host(t->buffer));
    };
    const auto is_cuda_dev_f32 = [](const ggml_tensor * t) {
        if (t == nullptr || t->type != GGML_TYPE_F32 || t->data == nullptr || t->buffer == nullptr) {
            return false;
        }
        if (ggml_backend_buffer_is_host(t->buffer)) {
            return false;
        }
        const char * bname = ggml_backend_buffer_name(t->buffer);
        return bname != nullptr && std::strncmp(bname, "CUDA", 4) == 0;
    };
    const bool cuda_mega_avail =
        ggml_backend_reg_by_name("CUDA") != nullptr &&
        ggml_backend_reg_get_proc_address(ggml_backend_reg_by_name("CUDA"), "ggml_cuda_dspark_megakernel_walk") != nullptr;
    const auto is_mega_w_f32 = [&](const ggml_tensor * t) {
        return is_host_f32(t) || (cuda_mega_avail && is_cuda_dev_f32(t));
    };
    const auto is_opt_mega_w_f32 = [&](const ggml_tensor * t) {
        return t == nullptr || is_mega_w_f32(t);
    };
    const auto is_mega_d2t_i32 = [&](const ggml_tensor * t) {
        if (!t || t->type != GGML_TYPE_I32 || !t->data) {
            return false;
        }
        if (t->buffer == nullptr || ggml_backend_buffer_is_host(t->buffer)) {
            return true;
        }
        if (!cuda_mega_avail) {
            return false;
        }
        const char * bname = ggml_backend_buffer_name(t->buffer);
        return bname != nullptr && std::strncmp(bname, "CUDA", 4) == 0;
    };
    if (mega_enabled && rnn_state && greedy && !out_logits && !is_rnn && !has_conf &&
        block_drafts > i_draft_beg &&
        is_mega_w_f32(w1) && is_mega_w_f32(w2) && is_opt_mega_w_f32(model.dspark_markov_w2_b) &&
        (!compact_d2t || is_mega_d2t_i32(model.d2t))) {
        const bool weights_on_device =
            !is_host_f32(w1) || !is_host_f32(w2) ||
            (model.dspark_markov_w2_b != nullptr && !is_host_f32(model.dspark_markov_w2_b)) ||
            (compact_d2t && model.d2t != nullptr && model.d2t->buffer != nullptr &&
             !ggml_backend_buffer_is_host(model.d2t->buffer));
        struct dspark_mega_graph_ud {
            const llama_model * model;
            int64_t             n_blocks;
            int64_t             block_drafts;
            int64_t             i_draft_beg;
            int64_t             n_embd;
            float               softcap;
            bool                compact_d2t;
            bool                weights_on_device;
        };
        static std::mutex s_mega_ud_mu;
        static std::deque<dspark_mega_graph_ud> s_mega_ud_pool;

        dspark_mega_graph_ud * ud_ptr = nullptr;
        {
            std::lock_guard<std::mutex> lk(s_mega_ud_mu);
            for (auto & entry : s_mega_ud_pool) {
                if (entry.model == &model && entry.n_blocks == n_blocks &&
                    entry.block_drafts == block_drafts && entry.i_draft_beg == i_draft_beg &&
                    entry.n_embd == n_embd && entry.softcap == softcap &&
                    entry.compact_d2t == compact_d2t && entry.weights_on_device == weights_on_device) {
                    ud_ptr = &entry;
                    break;
                }
            }
            if (!ud_ptr) {
                s_mega_ud_pool.push_back(dspark_mega_graph_ud{
                    &model, n_blocks, block_drafts, i_draft_beg, n_embd, softcap, compact_d2t, weights_on_device
                });
                ud_ptr = &s_mega_ud_pool.back();
            }
        }

        static auto dspark_mega_graph_cb = [](struct ggml_tensor * dst,
                const struct ggml_tensor * a, const struct ggml_tensor * b, const struct ggml_tensor * c,
                int ith, int nth, void * userdata) {
            (void) a;
            (void) nth;
            if (ith != 0 || !userdata || !dst || !b || !c) {
                return;
            }
            const auto * ud = static_cast<const dspark_mega_graph_ud *>(userdata);
            const llama_model & mdl = *ud->model;
            const auto check_weight_f32 = [&](const ggml_tensor * t) {
                if (t == nullptr || t->type != GGML_TYPE_F32 || t->data == nullptr) {
                    return false;
                }
                if (!ud->weights_on_device && t->buffer != nullptr && !ggml_backend_buffer_is_host(t->buffer)) {
                    return false;
                }
                return true;
            };
            const int32_t nb         = static_cast<int32_t>(ud->n_blocks);
            const int32_t b_drafts   = static_cast<int32_t>(ud->block_drafts);
            const int32_t i_beg      = static_cast<int32_t>(ud->i_draft_beg);
            const int32_t n_steps    = b_drafts - i_beg;
            const int32_t nv         = static_cast<int32_t>(b->ne[0]);
            const int32_t embd_w     = static_cast<int32_t>(ud->n_embd);

            float * out_all = static_cast<float *>(dst->data);
            std::memset(out_all, 0, ggml_nbytes(dst));

            if (!check_weight_f32(mdl.dspark_markov_w1) || !check_weight_f32(mdl.dspark_markov_w2) ||
                (mdl.dspark_markov_w2_b && !check_weight_f32(mdl.dspark_markov_w2_b)) ||
                mdl.dspark_markov_w2->ne[1] < nv ||
                mdl.dspark_markov_w1->ne[0] != mdl.dspark_markov_w2->ne[0]) {
                LLAMA_LOG_ERROR("dspark_mega_graph_cb: invalid Markov weight tensors (nv=%d, dev=%d)\n",
                        nv, ud->weights_on_device ? 1 : 0);
                return;
            }
            const int32_t rank       = static_cast<int32_t>(mdl.dspark_markov_w1->ne[0]);
            const int32_t n_vocab_in = static_cast<int32_t>(mdl.dspark_markov_w1->ne[1]);

            const float   * base_all = static_cast<const float *>(b->data);
            const int32_t * toks_all = static_cast<const int32_t *>(c->data);

            std::vector<float>   base_steps((size_t) nb * n_steps * nv);
            std::vector<int32_t> anchors((size_t) nb, 0);
            for (int32_t blk = 0; blk < nb; ++blk) {
                anchors[(size_t) blk] = toks_all[(size_t) blk * b_drafts];
                for (int32_t s = 0; s < n_steps; ++s) {
                    const size_t src_row = (size_t) blk * b_drafts + (size_t) (i_beg + s);
                    std::memcpy(base_steps.data() + ((size_t) blk * n_steps + s) * nv,
                                base_all + src_row * nv,
                                (size_t) nv * sizeof(float));
                }
            }

            std::vector<int32_t> out_toks((size_t) nb * n_steps, 0);
            std::vector<float>   out_probs((size_t) nb * n_steps, 0.0f);
            std::vector<float>   out_confs((size_t) nb * n_steps, 0.0f);
            std::vector<int32_t> out_n((size_t) nb, 0);

            llama_dspark_mega_params mp{};
            mp.base_logits   = base_steps.data();
            mp.w1            = static_cast<const float *>(mdl.dspark_markov_w1->data);
            mp.w2            = static_cast<const float *>(mdl.dspark_markov_w2->data);
            mp.w2_b          = mdl.dspark_markov_w2_b ? static_cast<const float *>(mdl.dspark_markov_w2_b->data) : nullptr;
            mp.d2t           = (ud->compact_d2t && mdl.d2t) ? static_cast<const int32_t *>(mdl.d2t->data) : nullptr;
            mp.anchor_tokens = anchors.data();
            mp.out_tokens    = out_toks.data();
            mp.out_probs     = out_probs.data();
            mp.out_confs     = out_confs.data();
            mp.out_n_steps   = out_n.data();
            mp.n_blocks      = nb;
            mp.n_steps       = n_steps;
            mp.n_vocab       = nv;
            mp.n_vocab_in    = n_vocab_in;
            mp.rank          = rank;
            mp.softcap       = ud->softcap;
            mp.p_min         = 0.0f;

            int walk_rc = dspark_mega_walk_internal(&mp, ud->weights_on_device);
            if (walk_rc != 0 && !ud->weights_on_device) {
                LLAMA_LOG_WARN("dspark_mega_graph_cb: megakernel walk failed (rc=%d), retrying host reference\n", walk_rc);
                walk_rc = llama_dspark_mega_walk_reference(&mp);
            }
            if (walk_rc == 0) {
                for (int32_t blk = 0; blk < nb; ++blk) {
                    for (int32_t s = 0; s < out_n[(size_t) blk]; ++s) {
                        const size_t dst_row = (size_t) blk * b_drafts + (size_t) (i_beg + s);
                        out_all[dst_row * embd_w + 0] = static_cast<float>(out_toks[(size_t) blk * n_steps + s]);
                        out_all[dst_row * embd_w + 1] = out_probs[(size_t) blk * n_steps + s];
                    }
                }
            } else {
                LLAMA_LOG_ERROR("dspark_mega_graph_cb: host reference walk failed (rc=%d)\n", walk_rc);
            }
        };

        // Pass rnn_state ([n_embd, n_tok]) as `a` so ggml_map_custom3 output has exact shape [n_embd, n_tok].
        ggml_tensor * state_c = ggml_cont(ctx0, rnn_state);
        ggml_tensor * base_c  = ggml_cont(ctx0, base);
        ggml_tensor * tok_c   = ggml_cont(ctx0, tokens);
        res->t_h_nextn = ggml_map_custom3(ctx0, state_c, base_c, tok_c, dspark_mega_graph_cb, 1, ud_ptr);
        ggml_build_forward_expand(g.gf, res->t_h_nextn);
        if (compact_d2t) {
            res->t_logits = nullptr;
        }
        return;
    }

    if (!sample_from_anchor) {
        // bonus anchor slot: pass the logits through unbiased, pad the (unread) confidence column
        cat = out_logits ? ggml_cont(ctx0, ggml_view_2d(ctx0, base, n_vocab, n_blocks, base_stride, 0)) : nullptr;
        if (has_conf && out_logits) {
            cat_conf = ggml_sigmoid(ctx0, ggml_view_2d(ctx0, base, 1, n_blocks, base_stride, 0));
        }
        if (rnn_state) {
            cat_draw = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_blocks), 0.0f);
        }
    }

    ggml_tensor * state = nullptr; // [R, n_blocks]

    // TODO: without rnn_state the in-graph chain is greedy (argmax); sampling params affect only the final
    //       token pick, not the Markov conditioning path
    for (int64_t i = i_draft_beg; i < block_drafts; ++i) {
        ggml_tensor * w1_prev = ggml_get_rows(ctx0, w1, prev); // [R, n_blocks]
        ggml_tensor * markov  = w1_prev;

        if (is_rnn) {
            const int64_t rank = w1_prev->ne[0];
            if (state == nullptr) {
                state = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, rank, n_blocks), 0.0f);
            }

            ggml_tensor * hidden_i = ggml_view_2d(ctx0, hidden, hidden->ne[0], n_blocks,
                                                  (size_t) block_drafts * hidden->nb[1], i*hidden->nb[1]);
            ggml_tensor * joint = ggml_concat(ctx0, ggml_concat(ctx0, state, w1_prev, 0), ggml_cont(ctx0, hidden_i), 0);
            if (f_rnn) {
                joint = ggml_concat(ctx0, joint, f_rnn, 0);
            }
            joint = ggml_add(ctx0, g.build_lora_mm(model.dspark_joint_proj, joint), model.dspark_joint_proj_b); // [3R, n_blocks]

            const auto chunk = [&](int64_t k) {
                return ggml_cont(ctx0, ggml_view_2d(ctx0, joint, rank, n_blocks, joint->nb[1], k*rank*ggml_element_size(joint)));
            };
            ggml_tensor * gate = ggml_sigmoid(ctx0, chunk(0));
            ggml_tensor * cand = ggml_tanh(ctx0, chunk(1));

            // state = gate * state + (1 - gate) * cand
            state  = ggml_add(ctx0, cand, ggml_mul(ctx0, gate, ggml_sub(ctx0, state, cand)));
            markov = ggml_tanh(ctx0, chunk(2));
        }

        ggml_tensor * bias = g.build_lora_mm(w2, markov); // [n_vocab_draft, n_blocks]
        if (model.dspark_markov_w2_b) {
            bias = ggml_add(ctx0, bias, model.dspark_markov_w2_b);
        }
        if (model.d2t && !compact_d2t) {
            // reduced draft vocab: scatter the bias to the target rows (base is -inf on the others)
            const int64_t n_draft_vocab = bias->ne[0];
            ggml_tensor * full = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, n_vocab, n_blocks), 0.0f);
            bias = ggml_set_rows(ctx0, full,
                    ggml_reshape_3d(ctx0, bias,      1,             n_draft_vocab, n_blocks),
                    ggml_reshape_3d(ctx0, model.d2t, n_draft_vocab, 1,             1));
            bias = ggml_reshape_2d(ctx0, bias, n_vocab, n_blocks);
        }

        // position i of every block: strided view [n_vocab, n_blocks]
        ggml_tensor * base_i = ggml_view_2d(ctx0, base, n_vocab, n_blocks, base_stride, i*base->nb[1]);
        ggml_tensor * col    = ggml_add(ctx0, base_i, bias);
        if (softcap > 0.0f) {
            col = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, col, 1.0f/softcap)), softcap);
        }

        if (out_logits) {
            cat = cat ? ggml_concat(ctx0, cat, col, 1) : col;
        }

        ggml_tensor * conf_i = nullptr;
        if (has_conf) {
            // confidence head input: predicts per-position acceptance
            ggml_tensor * conf_inp   = res->t_embd; // [n_embd, n_tok]
            // conf(i) = sigmoid(conf_proj . [conf_inp(i); markov(i)] + b)  -- [1, n_blocks]
            ggml_tensor * conf_inp_i = ggml_view_2d(ctx0, conf_inp, conf_inp->ne[0], n_blocks,
                                                    (size_t) block_drafts * conf_inp->nb[1], i*conf_inp->nb[1]);
            ggml_tensor * feat = ggml_concat(ctx0, ggml_cont(ctx0, conf_inp_i), markov, 0);
            ggml_tensor * conf = g.build_lora_mm(model.dspark_conf_proj, feat);
            if (model.dspark_conf_proj_b) {
                conf = ggml_add(ctx0, conf, model.dspark_conf_proj_b);
            }
            conf_i = ggml_sigmoid(ctx0, conf);

            if (out_logits && !rnn_state) {
                cat_conf = cat_conf ? ggml_concat(ctx0, cat_conf, conf_i, 1) : conf_i;
            }
        }

        if (rnn_state) {
            ggml_tensor * packed = nullptr;
            if (greedy) {
                ggml_tensor * prev_idx = ggml_argmax(ctx0, col);
                prev = compact_d2t
                    ? ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, d2t_i32, prev_idx), n_blocks)
                    : prev_idx;
                ggml_tensor * tok_f = ggml_reshape_2d(ctx0, ggml_cast(ctx0, prev, GGML_TYPE_F32), 1, n_blocks);
                if (conf_i) {
                    // Calibrated confidence head: pack [token_id, conf_i, 0, ...] with zero softmax overhead
                    packed = ggml_pad(ctx0, ggml_concat(ctx0, tok_f, conf_i, 0), n_embd - 2, 0, 0, 0);
                } else {
                    // Fallback without confidence head: pack [token_id, max_prob, 0, ...]
                    ggml_tensor * probs = ggml_soft_max(ctx0, col);
                    ggml_tensor * pmax  = ggml_reshape_2d(ctx0,
                            ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, probs, 1, n_vocab, n_blocks), prev_idx),
                            1, n_blocks);
                    packed = ggml_pad(ctx0, ggml_concat(ctx0, tok_f, pmax, 0), n_embd - 2, 0, 0, 0);
                }
            } else {
                packed = draw(col, i, prev);
            }
            cat_draw = cat_draw ? ggml_concat(ctx0, cat_draw, packed, 1) : packed;
        } else if (i + 1 < block_drafts) {
            ggml_tensor * prev_idx = ggml_argmax(ctx0, col);
            prev = compact_d2t
                ? ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, d2t_i32, prev_idx), n_blocks)
                : prev_idx;
        }
    }

    if (cat_draw) {
        // position-major like cat; restore ubatch block-major order
        ggml_tensor * draws = ggml_reshape_3d(ctx0, cat_draw, n_embd, n_blocks, block_drafts);
        draws = ggml_cont(ctx0, ggml_permute(ctx0, draws, 0, 2, 1, 3));
        res->t_h_nextn = ggml_reshape_2d(ctx0, draws, n_embd, n_tok);
        ggml_build_forward_expand(g.gf, res->t_h_nextn);
    }

    // no output rows: nothing reads the block logits (the rnn head returns its draws in h_nextn)
    if (!out_logits) {
        if (compact_d2t) {
            res->t_logits = nullptr;
        }
        return;
    }

    // cat is position-major; restore ubatch block-major order
    ggml_tensor * out = ggml_reshape_3d(ctx0, cat, n_vocab, n_blocks, block_drafts);
    out = ggml_cont(ctx0, ggml_permute(ctx0, out, 0, 2, 1, 3)); // [n_vocab, block_drafts, n_blocks]
    out = ggml_reshape_2d(ctx0, out, n_vocab, n_tok);

    if (has_conf && !rnn_state) {
        ggml_tensor * conf = ggml_reshape_3d(ctx0, cat_conf, 1, n_blocks, block_drafts);
        conf = ggml_cont(ctx0, ggml_permute(ctx0, conf, 0, 2, 1, 3));
        conf = ggml_reshape_2d(ctx0, conf, 1, n_tok);

        // note: broadcast the [1, n_tok] confidences to n_embd-wide rows to be able to reuse `llama_get_embeddings_nextn`
        conf = ggml_repeat(ctx0, conf, res->t_embd);
        res->t_h_nextn = conf;
        ggml_build_forward_expand(g.gf, conf);
    }

    res->t_logits = out;
    ggml_build_forward_expand(g.gf, out);
}

llama_model_dflash::graph_dspark::graph_dspark(const llm_graph_params & params) : graph_base(params) {
    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.embd || ubatch.embd_row) {
        build_inject();
        return;
    }

    // the Inkling2 rnn head state arrives as the state embedding of the block tokens
    ggml_tensor * inp_tokens = nullptr;
    ggml_tensor * rnn_state  = nullptr;
    bool          greedy     = false;
    if (hparams.dspark_f_rnn && ubatch.embd_state) {
        inp_tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        ggml_set_input(inp_tokens);
        res->t_inp_tokens = inp_tokens;

        greedy = dspark_draws_greedy(ubatch, n_embd);

        auto inp = std::make_unique<llm_graph_input_dspark_state>(n_embd, greedy);
        inp->tokens = inp_tokens;
        inp->h = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
        ggml_set_input(inp->h);
        rnn_state = inp->h;
        res->add_input(std::move(inp));
    } else {
        inp_tokens = build_inp_tokens();
    }

    // the whole block shares the mask row of its first query (the anchor)
    if (model.dspark_mask_embd && use_iswa) {
        inp_attn_iswa->self_attn_mask_swa.block_uniform = true;
    }

    ggml_tensor * cur = build_layers(inp_tokens);

    const bool compact_d2t = model.d2t != nullptr && hparams.dspark_f_rnn && rnn_state != nullptr && n_outputs == 0;
    build_logits(cur, !compact_d2t);

    // bias the draft logits with the Markov head
    if (!hparams.dspark_f_rnn) {
        build_dspark_markov_head(*this, model, inp_tokens);
    } else if (rnn_state) {
        build_dspark_markov_head(*this, model, inp_tokens, cur, rnn_state, true, greedy, compact_d2t);
    }
}

// DSV4 DSpark decoder, dual-mode by batch type (see graph_base):
//   * embd batch  -> project main_x through each stage's wkv and inject K into the ring cache
//   * token batch -> noise block through 3 full DSV4 stages (hc + MLA + MoE), markov + confidence heads
llama_model_dflash::graph_dsv4::graph_dsv4(const llm_graph_params & params) :
    llama_model_deepseek4::graph(params, no_build{}) {
    const int64_t n_embd_head      = hparams.n_embd_head_k();
    const int64_t n_embd_head_rope = hparams.n_rot();
    const int64_t n_embd_head_nope = n_embd_head - n_embd_head_rope;

    ggml_tensor * inp_pos = build_inp_pos();

    llm_graph_input_attn_k_iswa * inp_attn = build_attn_inp_k_iswa();

    // KV cache injection: fused target features from the encoder
    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.embd || ubatch.embd_row) {
        ggml_tensor * inp_g = build_inject_inp(*this, model);
        cb(inp_g, "inp_g_embeddings", -1);

        for (int il = 0; il < n_layer; ++il) {
            const auto & layer = model.layers[il];

            // main-track KV: kv_norm(wkv(main_x)) with rope on the trailing dims, same
            // rope parameters as the uncompressed layers in build_attention_impl
            ggml_tensor * kv = build_lora_mm(layer.wkv, inp_g);
            kv = build_norm(kv, layer.attn_kv_norm, nullptr, LLM_NORM_RMS, il);
            kv = ggml_reshape_3d(ctx0, kv, n_embd_head, 1, n_tokens);

            kv = ggml_rope_ext(ctx0, kv, inp_pos, nullptr, n_embd_head_rope, rope_type, 0,
                    freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            kv = ggml_rope_set_offset(kv, n_embd_head_nope);
            cb(kv, "kv_injected", il);

            if (inp_attn->self_k_rot_swa[il]) {
                kv = llama_mul_mat_hadamard(ctx0, kv, inp_attn->self_k_rot_swa[il]);
            }
            ggml_build_forward_expand(gf, inp_attn->mctx->get_swa()->cpy_k(ctx0, kv, inp_attn->get_k_idxs_swa(), il));
        }

        res->t_embd = inp_g;

        ggml_build_forward_expand(gf, inp_g);
        return;
    }

    ggml_tensor * tok_embd = get_tok_embd(*this, model);

    auto inp = std::make_unique<llm_graph_input_embd>(n_embd);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    ggml_tensor * inp_tokens = inp->tokens;

    ggml_tensor * inpL = ggml_get_rows(ctx0, tok_embd, inp->tokens);
    cb(inpL, "inp_noise_embd", -1);

    res->add_input(std::move(inp));

    const int64_t hc = hparams.dsv4_hc_mult;
    inpL = ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens);
    inpL = ggml_repeat_4d(ctx0, inpL, n_embd, hc, n_tokens, 1);
    cb(inpL, "hc_init", -1);

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        ggml_tensor * residual = inpL;
        hc_pre attn_hc = build_hc_pre(inpL,
                layer.hc_attn_fn,
                layer.hc_attn_scale,
                layer.hc_attn_base,
                il);
        ggml_tensor * cur = attn_hc.cur;
        cb(cur, "hc_attn_pre", il);

        cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        cur = build_attention(inp_attn, cur, inp_pos, il);

        inpL = build_hc_post(cur, residual, attn_hc.post, attn_hc.comb, il);
        cb(inpL, "hc_attn_post", il);

        residual = inpL;
        hc_pre ffn_hc = build_hc_pre(inpL,
                layer.hc_ffn_fn,
                layer.hc_ffn_scale,
                layer.hc_ffn_base,
                il);
        cur = ffn_hc.cur;
        cb(cur, "hc_ffn_pre", il);

        cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        ggml_tensor * moe_out = build_moe_ffn(cur,
                layer.ffn_gate_inp,
                layer.ffn_up_exps,
                layer.ffn_gate_exps,
                layer.ffn_down_exps,
                layer.ffn_exp_probs_b,
                n_expert, hparams.n_expert_used(),
                LLM_FFN_SILU, hparams.expert_weights_norm,
                hparams.expert_weights_scale,
                (llama_expert_gating_func_type) hparams.expert_gating_func,
                il);
        cb(moe_out, "ffn_moe_out", il);

        ggml_tensor * ffn_shexp = build_ffn(cur,
                layer.ffn_up_shexp, nullptr,
                layer.ffn_gate_shexp, nullptr,
                layer.ffn_down_shexp, nullptr,
                nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);

        inpL = build_hc_post(cur, residual, ffn_hc.post, ffn_hc.comb, il);
        cb(inpL, "l_out", il);
    }

    ggml_tensor * cur = build_hc_head(inpL, model.hc_head_fn, model.hc_head_scale, model.hc_head_base);
    cb(cur, "hc_head", -1);

    // confidence head input: the reference scores the pre-norm collapsed hidden state
    res->t_embd = cur;

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);

    auto * output = get_lm_head(*this, model);
    cur = build_lora_mm(output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    if (model.dspark_markov_w1) {
        build_dspark_markov_head(*this, model, inp_tokens);
    }
}

// DeepSeek-V4.1 DSpark decoder (mtp.0..2), dual-mode by batch type like graph_dsv4:
//   * embd batch  -> writes every stage's kv_norm(wkv(main_proj(target features))) into its window ring
//   * token batch -> [anchor, noise...] block through the stages, single-pass mHC, no per-head q norm
// window of a block = window of its first query, see n_swa

llama_model_dflash::graph_dsv41::graph_dsv41(const llm_graph_params & params) :
    llama_model_deepseek41::graph(params, no_build{}) {
    const int64_t n_embd_head      = hparams.n_embd_head_k();
    const int64_t n_embd_head_rope = hparams.n_rot();
    const int64_t n_embd_head_nope = n_embd_head - n_embd_head_rope;

    GGML_ASSERT(hparams.dsv4_hc_single_pass);

    ggml_tensor * inp_pos = build_inp_pos();

    llm_graph_input_attn_k_iswa * inp_attn = build_attn_inp_k_iswa();

    // ratio-0 layers: plain rope at rope_theta, no YaRN (original_seq_len 0)
    const auto rope = [&](ggml_tensor * t) {
        t = ggml_rope_ext(ctx0, t, inp_pos, nullptr, n_embd_head_rope, rope_type, 0,
                freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        return ggml_rope_set_offset(t, n_embd_head_nope);
    };

    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.embd || ubatch.embd_row) {
        ggml_tensor * inp_g = build_inject_inp(*this, model);
        cb(inp_g, "main_x", -1);

        for (int il = 0; il < n_layer; ++il) {
            const auto & layer = model.layers[il];

            ggml_tensor * kv = build_lora_mm(layer.wkv, inp_g);
            kv = build_norm(kv, layer.attn_kv_norm, nullptr, LLM_NORM_RMS, il);
            kv = ggml_reshape_3d(ctx0, kv, n_embd_head, 1, n_tokens);
            kv = rope(kv);
            cb(kv, "kv_injected", il);

            if (inp_attn->self_k_rot_swa[il]) {
                kv = llama_mul_mat_hadamard(ctx0, kv, inp_attn->self_k_rot_swa[il]);
            }
            ggml_build_forward_expand(gf, inp_attn->mctx->get_swa()->cpy_k(ctx0, kv, inp_attn->get_k_idxs_swa(), il));
        }

        res->t_embd = inp_g;

        ggml_build_forward_expand(gf, inp_g);
        return;
    }

    ggml_tensor * tok_embd = get_tok_embd(*this, model);

    auto inp = std::make_unique<llm_graph_input_embd>(n_embd);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    ggml_tensor * inp_tokens = inp->tokens;

    ggml_tensor * inpL = ggml_get_rows(ctx0, tok_embd, inp->tokens);
    cb(inpL, "inp_noise_embd", -1);

    res->add_input(std::move(inp));

    const int64_t hc            = hparams.dsv4_hc_mult;
    const int64_t n_groups      = hparams.dsv4_o_group_count;
    const int64_t n_heads_group = n_head / n_groups;
    const int64_t o_lora_rank   = hparams.dsv4_o_lora_rank;
    const int64_t o_group_dim   = n_heads_group*n_embd_head;
    const float   kq_scale      = 1.0f/sqrtf(float(n_embd_head));

    GGML_ASSERT(n_embd_head == n_embd_head_v);
    GGML_ASSERT(n_head % n_groups == 0);

    inpL = ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens);
    inpL = ggml_repeat_4d(ctx0, inpL, n_embd, hc, n_tokens, 1);
    cb(inpL, "hc_init", -1);

    // the whole block shares the mask row of its first query (the anchor)
    inp_attn->self_attn_mask_swa.block_uniform = true;

    ggml_tensor * pre_prev = nullptr;

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        ggml_tensor * residual = inpL;
        const hc_mixes attn_mix = build_hc_mixes(inpL, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base, il);

        ggml_tensor * cur;
        if (pre_prev == nullptr) {
            // identity pre-mix of the first stage: copy 0
            cur = ggml_cont(ctx0, ggml_view_2d(ctx0, inpL, n_embd, n_tokens, inpL->nb[2], 0));
        } else {
            cur = build_hc_pre(inpL, pre_prev, il);
        }
        cb(cur, "hc_attn_pre", il);

        cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // non-causal draft context: block queries see the main-KV ring plus every block key
        {
            ggml_tensor * qr = build_lora_mm(layer.wq_a, cur);
            qr = build_norm(qr, layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, il);
            cb(qr, "qr_norm", il);

            ggml_tensor * q = build_lora_mm(layer.wq_b, qr);
            q = ggml_reshape_3d(ctx0, q, n_embd_head, n_head, n_tokens);
            q = rope(q);
            cb(q, "q", il);

            ggml_tensor * kv = build_lora_mm(layer.wkv, cur);
            kv = build_norm(kv, layer.attn_kv_norm, nullptr, LLM_NORM_RMS, il);
            kv = ggml_reshape_3d(ctx0, kv, n_embd_head, 1, n_tokens);
            kv = rope(kv);
            cb(kv, "kv", il);

            ggml_tensor * out = build_attn(inp_attn,
                    nullptr, nullptr,
                    q, kv, kv,
                    nullptr, layer.attn_sinks, nullptr,
                    kq_scale, il);
            cb(out, "attn_raw", il);

            out = ggml_reshape_3d(ctx0, out, n_embd_head, n_head, n_tokens);
            out = ggml_rope_ext_back(ctx0, out, inp_pos, nullptr, n_embd_head_rope, rope_type, 0,
                    freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            out = ggml_rope_set_offset(out, n_embd_head_nope);
            cb(out, "attn_derope", il);

            out = ggml_reshape_3d(ctx0, out, o_group_dim, n_groups, n_tokens);
            out = ggml_permute(ctx0, out, 0, 2, 1, 3);
            ggml_tensor * oa = build_lora_mm(layer.wo_a, out);
            cb(oa, "attn_wo_a", il);
            oa = ggml_permute(ctx0, oa, 0, 2, 1, 3);
            oa = ggml_cont_2d(ctx0, oa, o_lora_rank*n_groups, n_tokens);

            cur = build_lora_mm(layer.wo_b, oa);
            cb(cur, "attn_out", il);
        }

        inpL = build_hc_post(cur, residual, attn_mix.post, attn_mix.comb, il);
        cb(inpL, "hc_attn_post", il);

        residual = inpL;
        const hc_mixes ffn_mix = build_hc_mixes(inpL, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base, il);
        pre_prev = ffn_mix.pre;

        cur = build_hc_pre(inpL, attn_mix.pre, il);
        cb(cur, "hc_ffn_pre", il);

        cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        ggml_tensor * moe_out = build_moe_ffn(cur,
                layer.ffn_gate_inp,
                layer.ffn_up_exps,
                layer.ffn_gate_exps,
                layer.ffn_down_exps,
                layer.ffn_exp_probs_b,
                n_expert, hparams.n_expert_used(),
                LLM_FFN_SILU, hparams.expert_weights_norm,
                hparams.expert_weights_scale,
                (llama_expert_gating_func_type) hparams.expert_gating_func,
                il);
        cb(moe_out, "ffn_moe_out", il);

        ggml_tensor * ffn_shexp = build_ffn(cur,
                layer.ffn_up_shexp, nullptr,
                layer.ffn_gate_shexp, nullptr,
                layer.ffn_down_shexp, nullptr,
                nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);

        inpL = build_hc_post(cur, residual, ffn_mix.post, ffn_mix.comb, il);

        ggml_tensor * l_out = ggml_reshape_2d(ctx0, inpL, n_embd*hc, n_tokens);
        cb(l_out, "l_out", il);
        ggml_build_forward_expand(gf, l_out);
    }

    // no hc_head: collapse with the last FFN's pre-mix
    ggml_tensor * cur = build_hc_pre(inpL, pre_prev, -1);
    cb(cur, "hc_out", -1);

    // confidence head takes the un-normed collapsed state
    res->t_embd = cur;

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);

    auto * output = get_lm_head(*this, model);
    cur = build_lora_mm(output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    if (model.dspark_markov_w1) {
        build_dspark_markov_head(*this, model, inp_tokens);
    }
}

// Mistral Large 4 DSpark, dual-mode like graph_dsv41:
// - embd batch: write latent K of target_norm(fc(features)) to the cache, no attn norm
// - token batch: decode [anchor, mask_1, ...] block, non-causal
llama_model_dflash::graph_mistral_large4::graph_mistral_large4(const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t kv_lora_rank      = hparams.n_lora_kv;
    const int64_t n_embd_head_k_mla = hparams.n_embd_head_k_mla();
    const int64_t n_embd_head_v_mla = hparams.n_embd_head_v_mla();
    const int64_t n_embd_head_nope  = n_embd_head_k_mla - n_rot;

    const float kq_scale = 1.0f/sqrtf(float(n_embd_head_k_mla));

    ggml_tensor * inp_pos = build_inp_pos();

    llm_graph_input_attn_k_iswa * inp_attn = build_attn_inp_k_iswa();

    // no LeRoPE in the draft
    const auto rope = [&](ggml_tensor * t) {
        return ggml_rope_ext(ctx0, t, inp_pos, nullptr, n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                ext_factor, attn_factor, beta_fast, beta_slow);
    };

    const auto build_kv = [&](ggml_tensor * x, int il) -> std::pair<ggml_tensor *, ggml_tensor *> {
        const auto & layer = model.layers[il];

        ggml_tensor * kv_cmpr_pe = build_lora_mm(layer.wkv_a_mqa, x);
        cb(kv_cmpr_pe, "kv_cmpr_pe", il);

        ggml_tensor * kv_cmpr = ggml_view_2d(ctx0, kv_cmpr_pe, kv_lora_rank, n_tokens,
                ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_rot), 0);
        kv_cmpr = build_norm(kv_cmpr, layer.attn_kv_a_norm, nullptr, LLM_NORM_RMS, il);
        kv_cmpr = ggml_reshape_3d(ctx0, kv_cmpr, kv_lora_rank, 1, n_tokens);
        cb(kv_cmpr, "kv_cmpr", il);

        ggml_tensor * k_pe = ggml_view_3d(ctx0, kv_cmpr_pe, n_rot, 1, n_tokens,
                ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_rot),
                ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_rot),
                ggml_row_size(kv_cmpr_pe->type, kv_lora_rank));
        k_pe = rope(k_pe);
        cb(k_pe, "k_pe", il);

        return { ggml_concat(ctx0, kv_cmpr, k_pe, 0), kv_cmpr };
    };

    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.embd || ubatch.embd_row) {
        ggml_tensor * inp_g = build_inject_inp(*this, model);
        cb(inp_g, "main_x", -1);

        for (int il = 0; il < n_layer; ++il) {
            ggml_tensor * kv = build_kv(inp_g, il).first;
            cb(kv, "kv_injected", il);

            if (inp_attn->self_k_rot_swa[il]) {
                kv = llama_mul_mat_hadamard(ctx0, kv, inp_attn->self_k_rot_swa[il]);
            }
            ggml_build_forward_expand(gf, inp_attn->mctx->get_swa()->cpy_k(ctx0, kv, inp_attn->get_k_idxs_swa(), il));
        }

        res->t_embd = inp_g;

        ggml_build_forward_expand(gf, inp_g);
        return;
    }

    auto inp = std::make_unique<llm_graph_input_embd>(n_embd);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    ggml_tensor * inp_tokens = inp->tokens;

    res->add_input(std::move(inp));

    ggml_tensor * inpL = build_dspark_inp_block(*this, model, inp_tokens);
    cb(inpL, "inp_noise_embd", -1);

    // the whole block shares the mask row of its first query (the anchor)
    inp_attn->self_attn_mask_swa.block_uniform = true;

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        ggml_tensor * cur = build_norm(inpL, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        {
            ggml_tensor * q = build_lora_mm(layer.wq, cur);
            cb(q, "q", il);

            // {n_embd_head_nope, n_tokens, n_head}
            ggml_tensor * q_nope = ggml_view_3d(ctx0, q, n_embd_head_nope, n_head, n_tokens,
                    ggml_row_size(q->type, n_embd_head_k_mla),
                    ggml_row_size(q->type, n_embd_head_k_mla) * n_head, 0);
            q_nope = ggml_permute(ctx0, q_nope, 0, 2, 1, 3);

            // {kv_lora_rank, n_head, n_tokens}
            ggml_tensor * q_nope_absorbed = build_lora_mm(layer.wk_b, q_nope);
            q_nope_absorbed = ggml_permute(ctx0, q_nope_absorbed, 0, 2, 1, 3);
            cb(q_nope_absorbed, "q_nope_absorbed", il);

            ggml_tensor * q_pe = ggml_view_3d(ctx0, q, n_rot, n_head, n_tokens,
                    ggml_row_size(q->type, n_embd_head_k_mla),
                    ggml_row_size(q->type, n_embd_head_k_mla) * n_head,
                    ggml_row_size(q->type, n_embd_head_nope));
            q_pe = rope(q_pe);
            cb(q_pe, "q_pe", il);

            ggml_tensor * Qcur = ggml_concat(ctx0, q_nope_absorbed, q_pe, 0);
            cb(Qcur, "Qcur", il);

            auto [Kcur, Vcur] = build_kv(cur, il);
            cb(Kcur, "Kcur", il);

            // apply wv_b after attn, so the K rotation is already undone
            ggml_tensor * out = build_attn(inp_attn,
                    nullptr, nullptr,
                    Qcur, Kcur, Vcur,
                    nullptr, nullptr, nullptr,
                    kq_scale, il);
            cb(out, "attn_latent", il);

            // {kv_lora_rank, n_tokens, n_head} -> {n_embd_head_v_mla, n_tokens, n_head}
            out = ggml_reshape_3d(ctx0, out, kv_lora_rank, n_head, n_tokens);
            out = build_lora_mm(layer.wv_b, ggml_permute(ctx0, out, 0, 2, 1, 3));
            out = ggml_cont_2d(ctx0, ggml_permute(ctx0, out, 0, 2, 1, 3), n_embd_head_v_mla*n_head, n_tokens);

            cur = build_lora_mm(layer.wo, out);
            cb(cur, "attn_out", il);
        }

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpL);
        cb(ffn_inp, "ffn_inp", il);

        cur = build_norm(ffn_inp, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        cur = build_ffn(cur,
                layer.ffn_up,   nullptr,
                layer.ffn_gate, nullptr,
                layer.ffn_down, nullptr,
                nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);

        inpL = ggml_add(ctx0, cur, ffn_inp);
        cb(inpL, "l_out", il);
    }

    ggml_tensor * cur = build_norm(inpL, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    auto * output = get_lm_head(*this, model);
    ggml_tensor * logits = build_lora_mm(output, cur);

    // softcap does not apply to the markov bias
    if (hparams.f_final_logit_softcapping) {
        logits = ggml_scale(ctx0, logits, 1.0f / hparams.f_final_logit_softcapping);
        logits = ggml_tanh(ctx0, logits);
        logits = ggml_scale(ctx0, logits, hparams.f_final_logit_softcapping);
    }
    cb(logits, "result_output", -1);
    res->t_logits = logits;

    if (model.dspark_markov_w1) {
        build_dspark_markov_head(*this, model, inp_tokens, cur);
    }
}

// ============================================================================
// Weights That Stay: Persistent On-Chip Vocab-Shard DSpark Megakernel Dispatch
//
// Plugin-safe GPU backend resolution via ggml_backend_reg_get_proc_address
// (ZERO #include <cuda_runtime.h> in src/!).
// Honest telemetry: gpu_mega_dispatches counts genuine GPU megakernel runs;
// host_fallbacks counts CPU/host vocab-shard tiled fallbacks.
// ============================================================================

namespace {

using dspark_mega_proc_t = int (*)(const llama_dspark_mega_params *);
using dspark_cuda_cache_stats_proc_t = void (*)(llama_dspark_mega_cache_stats *);
using dspark_cuda_cache_reset_proc_t = void (*)(void);

static std::atomic<uint64_t> g_dspark_mega_gpu_dispatches{0};
static std::atomic<uint64_t> g_dspark_mega_host_fallbacks{0};
static std::atomic<uint64_t> g_dspark_mega_steps_emitted{0};
static std::atomic<uint64_t> g_dspark_mega_early_stops{0};

// Unified 4-slot LRU persistent weight cache (for host/dispatch tracking & non-CUDA backends).
// Keys on (w1_ptr, w2_ptr, optional weights, n_vocab, n_vocab_in, rank) + O(1) strided content
// fingerprint so repeated walks across 20 calls upload W1/W2 ONCE and invalidate safely on mutation.
struct dspark_dispatch_weight_slot {
    bool         valid      = false;
    uint64_t     lru_tick   = 0u;
    uint64_t     fp         = 0u;
    const void * w1         = nullptr;
    const void * w2         = nullptr;
    const void * w2_b       = nullptr;
    const void * joint_proj = nullptr;
    const void * conf_proj  = nullptr;
    const void * d2t        = nullptr;
    int32_t      n_vocab    = 0;
    int32_t      n_vocab_in = 0;
    int32_t      rank       = 0;
};

struct dspark_dispatch_weight_cache {
    static constexpr size_t kSlots = 4u;
    std::mutex mu;
    dspark_dispatch_weight_slot slots[kSlots];
    uint64_t tick = 1u;
    uint64_t weight_uploads = 0u;
    uint64_t weight_cache_hits = 0u;
    uint64_t weight_cache_invalidations = 0u;

    static inline uint64_t mix64(uint64_t h) {
        h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
        h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
        return h ^ (h >> 31);
    }

    static uint64_t fingerprint_buf(const void * ptr, size_t nbytes) {
        if (!ptr || nbytes == 0u) {
            return 0u;
        }
        const auto * p = static_cast<const uint8_t *>(ptr);
        uint64_t h = 14695981039346656037ULL ^ static_cast<uint64_t>(nbytes);
        auto feed = [&](size_t off) {
            uint32_t w = 0u;
            if (off + sizeof(uint32_t) <= nbytes) {
                std::memcpy(&w, p + off, sizeof(uint32_t));
            } else if (off < nbytes) {
                std::memcpy(&w, p + off, nbytes - off);
            }
            h ^= static_cast<uint64_t>(w);
            h *= 1099511628211ULL;
        };
        feed(0u);
        if (nbytes > 4u) {
            feed(nbytes - 4u);
        }
        const size_t stride = std::max<size_t>(4u, (nbytes / 64u) & ~size_t(3u));
        for (size_t off = stride; off + 4u <= nbytes; off += stride) {
            feed(off);
        }
        return mix64(h);
    }

    void observe_weights(const llama_dspark_mega_params * p) {
        if (!p || !p->w1 || !p->w2 || p->n_vocab <= 0 || p->rank <= 0) {
            return;
        }
        const int32_t n_vin = (p->n_vocab_in > 0) ? p->n_vocab_in : p->n_vocab;
        uint64_t fp = fingerprint_buf(p->w1, static_cast<size_t>(n_vin) * static_cast<size_t>(p->rank) * sizeof(float));
        fp = mix64(fp ^ fingerprint_buf(p->w2, static_cast<size_t>(p->n_vocab) * static_cast<size_t>(p->rank) * sizeof(float)));
        if (p->w2_b) {
            fp = mix64(fp ^ fingerprint_buf(p->w2_b, static_cast<size_t>(p->n_vocab) * sizeof(float)));
        }
        if (p->joint_proj && p->n_joint > 0) {
            fp = mix64(fp ^ fingerprint_buf(p->joint_proj, static_cast<size_t>(3 * p->rank) * static_cast<size_t>(p->n_joint) * sizeof(float)));
        }
        if (p->conf_proj && p->n_embd > 0) {
            fp = mix64(fp ^ fingerprint_buf(p->conf_proj, static_cast<size_t>(p->n_embd + p->rank) * sizeof(float)));
        }
        if (p->d2t) {
            fp = mix64(fp ^ fingerprint_buf(p->d2t, static_cast<size_t>(p->n_vocab) * sizeof(int32_t)));
        }

        std::lock_guard<std::mutex> lk(mu);
        int      match_idx = -1;
        size_t   lru_idx   = 0u;
        uint64_t min_tick  = UINT64_MAX;
        for (size_t i = 0; i < kSlots; ++i) {
            const auto & s = slots[i];
            if (s.valid && s.w1 == p->w1 && s.w2 == p->w2 && s.w2_b == p->w2_b &&
                s.joint_proj == p->joint_proj && s.conf_proj == p->conf_proj && s.d2t == p->d2t &&
                s.n_vocab == p->n_vocab && s.n_vocab_in == n_vin && s.rank == p->rank) {
                match_idx = static_cast<int>(i);
                break;
            }
            if (!s.valid) {
                lru_idx  = i;
                min_tick = 0u;
            } else if (s.lru_tick < min_tick) {
                min_tick = s.lru_tick;
                lru_idx  = i;
            }
        }

        if (match_idx >= 0) {
            auto & s = slots[static_cast<size_t>(match_idx)];
            if (s.fp == fp) {
                s.lru_tick = ++tick;
                weight_cache_hits++;
                return;
            }
            s.fp       = fp;
            s.lru_tick = ++tick;
            weight_cache_invalidations++;
            weight_uploads++;
            return;
        }

        auto & s = slots[lru_idx];
        s.valid      = true;
        s.lru_tick   = ++tick;
        s.fp         = fp;
        s.w1         = p->w1;
        s.w2         = p->w2;
        s.w2_b       = p->w2_b;
        s.joint_proj = p->joint_proj;
        s.conf_proj  = p->conf_proj;
        s.d2t        = p->d2t;
        s.n_vocab    = p->n_vocab;
        s.n_vocab_in = n_vin;
        s.rank       = p->rank;
        weight_uploads++;
    }

    void get_stats(llama_dspark_mega_cache_stats * out) {
        std::lock_guard<std::mutex> lk(mu);
        uint32_t res = 0u;
        for (size_t i = 0; i < kSlots; ++i) {
            if (slots[i].valid) res++;
        }
        out->weight_uploads             = weight_uploads;
        out->weight_cache_hits          = weight_cache_hits;
        out->weight_cache_invalidations = weight_cache_invalidations;
        out->resident_slots             = res;
    }

    void reset() {
        std::lock_guard<std::mutex> lk(mu);
        for (size_t i = 0; i < kSlots; ++i) {
            slots[i] = dspark_dispatch_weight_slot{};
        }
        weight_uploads             = 0u;
        weight_cache_hits          = 0u;
        weight_cache_invalidations = 0u;
    }
};

static dspark_dispatch_weight_cache & get_dspark_dispatch_cache() {
    static dspark_dispatch_weight_cache cache;
    return cache;
}

static inline float dspark_cpu_sigmoid(float x) {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

static dspark_mega_proc_t dspark_resolve_gpu_proc() {
    if (ggml_backend_reg_t cuda_reg = ggml_backend_reg_by_name("CUDA")) {
        if (void * fn = ggml_backend_reg_get_proc_address(cuda_reg, "ggml_cuda_dspark_megakernel_walk")) {
            return reinterpret_cast<dspark_mega_proc_t>(fn);
        }
    }
    if (ggml_backend_reg_t amd_reg = ggml_backend_reg_by_name("KILN")) {
        if (void * fn = ggml_backend_reg_get_proc_address(amd_reg, "ggml_kiln_dspark_megakernel_walk")) {
            return reinterpret_cast<dspark_mega_proc_t>(fn);
        }
    }
    if (ggml_backend_reg_t mtl_reg = ggml_backend_reg_by_name("Metal")) {
        if (void * fn = ggml_backend_reg_get_proc_address(mtl_reg, "ggml_metal_dspark_megakernel_walk_host")) {
            return reinterpret_cast<dspark_mega_proc_t>(fn);
        }
    }
    return nullptr;
}

static int dspark_walk_host_impl(const llama_dspark_mega_params * p, bool vocab_tiled) {
    if (!p || !p->base_logits || !p->w1 || !p->w2 || !p->anchor_tokens || !p->out_tokens) {
        return -1;
    }
    const int32_t n_vocab_in = (p->n_vocab_in > 0) ? p->n_vocab_in : p->n_vocab;
    if (p->n_blocks <= 0 || p->n_steps <= 0 || p->n_vocab <= 0 ||
        n_vocab_in <= 0 || p->rank <= 0) {
        return -2;
    }

    const int32_t R = p->rank;
    const int32_t V = p->n_vocab;
    const bool is_rnn   = (p->joint_proj != nullptr && p->hidden != nullptr && p->n_joint > 0);
    const bool has_conf = (p->conf_proj != nullptr && p->conf_inp != nullptr && p->n_embd > 0);
    const float inv_sc  = (p->softcap > 0.0f) ? (1.0f / p->softcap) : 0.0f;

    std::vector<float> state(static_cast<size_t>(R), 0.0f);
    std::vector<float> markov(static_cast<size_t>(R), 0.0f);
    std::vector<float> logits_buf(static_cast<size_t>(V), 0.0f);

    for (int32_t blk = 0; blk < p->n_blocks; ++blk) {
        std::fill(state.begin(), state.end(), 0.0f);
        int32_t prev = p->anchor_tokens[blk];
        if (p->out_n_steps) {
            p->out_n_steps[blk] = 0;
        }

        const float * blk_base   = p->base_logits + static_cast<size_t>(blk) * static_cast<size_t>(p->n_steps) * static_cast<size_t>(V);
        const float * blk_hidden = p->hidden   ? (p->hidden   + static_cast<size_t>(blk) * static_cast<size_t>(p->n_steps) * static_cast<size_t>(p->n_embd)) : nullptr;
        const float * blk_frnn   = p->f_rnn    ? (p->f_rnn    + static_cast<size_t>(blk) * static_cast<size_t>(p->n_embd)) : nullptr;
        const float * blk_cinp   = p->conf_inp ? (p->conf_inp + static_cast<size_t>(blk) * static_cast<size_t>(p->n_steps) * static_cast<size_t>(p->n_embd)) : nullptr;

        int32_t * blk_otok  = p->out_tokens + static_cast<size_t>(blk) * static_cast<size_t>(p->n_steps);
        float   * blk_oprob = p->out_probs ? (p->out_probs + static_cast<size_t>(blk) * static_cast<size_t>(p->n_steps)) : nullptr;
        float   * blk_oconf = p->out_confs ? (p->out_confs + static_cast<size_t>(blk) * static_cast<size_t>(p->n_steps)) : nullptr;

        for (int32_t step = 0; step < p->n_steps; ++step) {
            const int32_t prev_safe = (prev >= 0 && prev < n_vocab_in) ? prev : 0;
            const float * w1_row    = p->w1 + static_cast<size_t>(prev_safe) * static_cast<size_t>(R);

            if (!is_rnn) {
                std::memcpy(markov.data(), w1_row, static_cast<size_t>(R) * sizeof(float));
            } else {
                const float * h_step = blk_hidden + static_cast<size_t>(step) * static_cast<size_t>(p->n_embd);
                std::vector<float> next_state(static_cast<size_t>(R));
                for (int32_t r = 0; r < R; ++r) {
                    const float * rg = p->joint_proj + static_cast<size_t>(r)         * static_cast<size_t>(p->n_joint);
                    const float * rc = p->joint_proj + static_cast<size_t>(R + r)     * static_cast<size_t>(p->n_joint);
                    const float * rm = p->joint_proj + static_cast<size_t>(2 * R + r) * static_cast<size_t>(p->n_joint);

                    float acc_g = p->joint_proj_b ? p->joint_proj_b[r]         : 0.0f;
                    float acc_c = p->joint_proj_b ? p->joint_proj_b[R + r]     : 0.0f;
                    float acc_m = p->joint_proj_b ? p->joint_proj_b[2 * R + r] : 0.0f;

                    int32_t off = 0;
                    for (int32_t j = 0; j < R; ++j) {
                        const float x = state[static_cast<size_t>(j)];
                        acc_g += rg[off + j] * x;
                        acc_c += rc[off + j] * x;
                        acc_m += rm[off + j] * x;
                    }
                    off += R;
                    for (int32_t j = 0; j < R; ++j) {
                        const float x = w1_row[j];
                        acc_g += rg[off + j] * x;
                        acc_c += rc[off + j] * x;
                        acc_m += rm[off + j] * x;
                    }
                    off += R;
                    for (int32_t j = 0; j < p->n_embd; ++j) {
                        const float x = h_step[j];
                        acc_g += rg[off + j] * x;
                        acc_c += rc[off + j] * x;
                        acc_m += rm[off + j] * x;
                    }
                    off += p->n_embd;
                    if (blk_frnn && off + p->n_embd <= p->n_joint) {
                        for (int32_t j = 0; j < p->n_embd; ++j) {
                            const float x = blk_frnn[j];
                            acc_g += rg[off + j] * x;
                            acc_c += rc[off + j] * x;
                            acc_m += rm[off + j] * x;
                        }
                    }

                    const float gate = dspark_cpu_sigmoid(acc_g);
                    const float cand = std::tanh(acc_c);
                    next_state[static_cast<size_t>(r)] = cand + gate * (state[static_cast<size_t>(r)] - cand);
                    markov[static_cast<size_t>(r)]     = std::tanh(acc_m);
                }
                state.swap(next_state);
            }

            const float * base_step = blk_base + static_cast<size_t>(step) * static_cast<size_t>(V);

            float   best_val = -FLT_MAX;
            int32_t best_idx = 0;
            double  sum_exp  = 0.0;

            if (vocab_tiled) {
                // Online single-pass vocab-sharded reduction matching GPU megakernel semantics.
                constexpr int32_t kShardSize = 256;
                for (int32_t v0 = 0; v0 < V; v0 += kShardSize) {
                    const int32_t v1 = std::min<int32_t>(V, v0 + kShardSize);
                    float   sh_max = -FLT_MAX;
                    int32_t sh_idx = -1;
                    double  sh_sum = 0.0;
                    for (int32_t v = v0; v < v1; ++v) {
                        const float * w2_row = p->w2 + static_cast<size_t>(v) * static_cast<size_t>(R);
                        float dot = p->w2_b ? p->w2_b[v] : 0.0f;
                        for (int32_t r = 0; r < R; ++r) {
                            dot += w2_row[r] * markov[static_cast<size_t>(r)];
                        }
                        float logit = base_step[v] + dot;
                        if (p->softcap > 0.0f) {
                            logit = p->softcap * std::tanh(logit * inv_sc);
                        }
                        if (sh_idx < 0) {
                            sh_max = logit;
                            sh_idx = v;
                            sh_sum = 1.0;
                        } else if (logit > sh_max || (logit == sh_max && v < sh_idx)) {
                            sh_sum = sh_sum * std::exp(static_cast<double>(sh_max - logit)) + 1.0;
                            sh_max = logit;
                            sh_idx = v;
                        } else {
                            sh_sum += std::exp(static_cast<double>(logit - sh_max));
                        }
                    }
                    if (v0 == 0) {
                        best_val = sh_max;
                        best_idx = sh_idx;
                        sum_exp  = sh_sum;
                    } else if (sh_max > best_val || (sh_max == best_val && sh_idx < best_idx)) {
                        sum_exp  = sh_sum + sum_exp * std::exp(static_cast<double>(best_val - sh_max));
                        best_val = sh_max;
                        best_idx = sh_idx;
                    } else {
                        sum_exp += sh_sum * std::exp(static_cast<double>(sh_max - best_val));
                    }
                }
            } else {
                // Baseline two-pass serial reference walk.
                for (int32_t v = 0; v < V; ++v) {
                    const float * w2_row = p->w2 + static_cast<size_t>(v) * static_cast<size_t>(R);
                    float dot = p->w2_b ? p->w2_b[v] : 0.0f;
                    for (int32_t r = 0; r < R; ++r) {
                        dot += w2_row[r] * markov[static_cast<size_t>(r)];
                    }
                    float logit = base_step[v] + dot;
                    if (p->softcap > 0.0f) {
                        logit = p->softcap * std::tanh(logit * inv_sc);
                    }
                    logits_buf[static_cast<size_t>(v)] = logit;
                    if (v == 0 || logit > best_val) {
                        best_val = logit;
                        best_idx = v;
                    }
                }
                for (int32_t v = 0; v < V; ++v) {
                    sum_exp += std::exp(static_cast<double>(logits_buf[static_cast<size_t>(v)] - best_val));
                }
            }

            const float max_prob = (sum_exp > 0.0) ? static_cast<float>(1.0 / sum_exp) : 0.0f;
            float conf = max_prob;
            if (has_conf) {
                const float * ci = blk_cinp + static_cast<size_t>(step) * static_cast<size_t>(p->n_embd);
                float cacc = p->conf_proj_b ? p->conf_proj_b[0] : 0.0f;
                for (int32_t j = 0; j < p->n_embd; ++j) {
                    cacc += p->conf_proj[j] * ci[j];
                }
                for (int32_t j = 0; j < R; ++j) {
                    cacc += p->conf_proj[p->n_embd + j] * markov[static_cast<size_t>(j)];
                }
                conf = dspark_cpu_sigmoid(cacc);
            }

            if (p->p_min > 0.0f && conf < p->p_min) {
                break;
            }

            const int32_t tok = p->d2t ? p->d2t[best_idx] : best_idx;
            blk_otok[step] = tok;
            if (blk_oprob) blk_oprob[step] = max_prob;
            if (blk_oconf) blk_oconf[step] = conf;
            prev = tok;
            if (p->out_n_steps) p->out_n_steps[blk] = step + 1;
        }
    }

    return 0;
}

} // anonymous namespace

bool llama_dspark_mega_has_gpu_proc(void) {
    return dspark_resolve_gpu_proc() != nullptr;
}

bool llama_dspark_mega_is_enabled(void) {
    if (const char * env = std::getenv("LLAMA_DSPARK_MEGAKERNEL")) {
        if (env[0] == '0' || std::strcmp(env, "false") == 0 || std::strcmp(env, "off") == 0) {
            return false;
        }
        if (env[0] == '1' || std::strcmp(env, "true") == 0 || std::strcmp(env, "on") == 0) {
            return true;
        }
    }
    return llama_dspark_mega_has_gpu_proc();
}

int llama_dspark_mega_walk_reference(const llama_dspark_mega_params * params) {
    return dspark_walk_host_impl(params, /*vocab_tiled=*/ false);
}

static int dspark_mega_walk_internal(const llama_dspark_mega_params * params, bool weights_are_device_ptrs) {
    if (!params) {
        return -1;
    }

    // Normalize optional outputs and n_vocab_in cleanly so backends requiring non-null
    // output pointers (e.g., KILN0) never fail with rc=-1 when callers omit optional buffers.
    std::vector<float>   tmp_probs;
    std::vector<float>   tmp_confs;
    std::vector<int32_t> tmp_nsteps;
    llama_dspark_mega_params norm = *params;
    if (norm.n_vocab_in <= 0 && norm.n_vocab > 0) {
        norm.n_vocab_in = norm.n_vocab;
    }
    if (norm.n_blocks > 0 && norm.n_steps > 0) {
        const size_t n_out = static_cast<size_t>(norm.n_blocks) * static_cast<size_t>(norm.n_steps);
        if (!norm.out_probs) {
            tmp_probs.assign(n_out, 0.0f);
            norm.out_probs = tmp_probs.data();
        }
        if (!norm.out_confs) {
            tmp_confs.assign(n_out, 0.0f);
            norm.out_confs = tmp_confs.data();
        }
        if (!norm.out_n_steps) {
            tmp_nsteps.assign(static_cast<size_t>(norm.n_blocks), 0);
            norm.out_n_steps = tmp_nsteps.data();
        }
    }

    int rc = -1;
    bool dispatched_gpu      = false;
    bool cuda_exports_cstats = false;
    bool kiln_exports_cstats = false;

    if (llama_dspark_mega_is_enabled()) {
        if (ggml_backend_reg_t cuda_reg = ggml_backend_reg_by_name("CUDA")) {
            cuda_exports_cstats =
                ggml_backend_reg_get_proc_address(cuda_reg, "ggml_cuda_dspark_megakernel_get_cache_stats") != nullptr;
            if (void * fn = ggml_backend_reg_get_proc_address(cuda_reg, "ggml_cuda_dspark_megakernel_walk")) {
                rc = reinterpret_cast<dspark_mega_proc_t>(fn)(&norm);
                if (rc == 0) {
                    dispatched_gpu = true;
                    g_dspark_mega_gpu_dispatches.fetch_add(1, std::memory_order_relaxed);
                } else if (rc != -10) {
                    LLAMA_LOG_WARN("dspark_mega_walk: CUDA proc failed (rc=%d), falling back\n", rc);
                }
            }
        }
        if (!dispatched_gpu && !weights_are_device_ptrs) {
            if (ggml_backend_reg_t kiln_reg = ggml_backend_reg_by_name("KILN")) {
                kiln_exports_cstats =
                    ggml_backend_reg_get_proc_address(kiln_reg, "ggml_kiln_dspark_megakernel_get_cache_stats") != nullptr;
            }
            if (dspark_mega_proc_t fn = dspark_resolve_gpu_proc()) {
                rc = fn(&norm);
                if (rc == 0) {
                    dispatched_gpu = true;
                    g_dspark_mega_gpu_dispatches.fetch_add(1, std::memory_order_relaxed);
                } else if (rc != -10) {
                    LLAMA_LOG_WARN("dspark_mega_walk: GPU proc failed (rc=%d), falling back to host walk\n", rc);
                }
            }
        }
    }

    if (!dispatched_gpu) {
        if (weights_are_device_ptrs) {
            return -1; // Never dereference device-only weight pointers on CPU.
        }
        rc = dspark_walk_host_impl(&norm, /*vocab_tiled=*/ true);
        if (rc == 0) {
            g_dspark_mega_host_fallbacks.fetch_add(1, std::memory_order_relaxed);
        }
    }

    if (rc == 0 && !weights_are_device_ptrs && !(dispatched_gpu && (cuda_exports_cstats || kiln_exports_cstats))) {
        get_dspark_dispatch_cache().observe_weights(&norm);
    }

    if (rc == 0 && norm.out_n_steps) {
        uint64_t emitted = 0;
        uint64_t stops   = 0;
        for (int32_t b = 0; b < norm.n_blocks; ++b) {
            const int32_t n = norm.out_n_steps[b];
            if (n > 0) emitted += static_cast<uint64_t>(n);
            if (n < norm.n_steps) stops += 1;
        }
        g_dspark_mega_steps_emitted.fetch_add(emitted, std::memory_order_relaxed);
        g_dspark_mega_early_stops.fetch_add(stops, std::memory_order_relaxed);
    }

    return rc;
}

int llama_dspark_mega_walk(const llama_dspark_mega_params * params) {
    return dspark_mega_walk_internal(params, /*weights_are_device_ptrs=*/ false);
}

void llama_dspark_mega_get_cache_stats(llama_dspark_mega_cache_stats * out_stats) {
    if (!out_stats) {
        return;
    }
    std::memset(out_stats, 0, sizeof(*out_stats));
    if (ggml_backend_reg_t cuda_reg = ggml_backend_reg_by_name("CUDA")) {
        if (void * fn = ggml_backend_reg_get_proc_address(cuda_reg, "ggml_cuda_dspark_megakernel_get_cache_stats")) {
            reinterpret_cast<dspark_cuda_cache_stats_proc_t>(fn)(out_stats);
            if (out_stats->weight_uploads > 0u || out_stats->weight_cache_hits > 0u) {
                return;
            }
        }
    }
    if (ggml_backend_reg_t kiln_reg = ggml_backend_reg_by_name("KILN")) {
        if (void * fn = ggml_backend_reg_get_proc_address(kiln_reg, "ggml_kiln_dspark_megakernel_get_cache_stats")) {
            reinterpret_cast<dspark_cuda_cache_stats_proc_t>(fn)(out_stats);
            if (out_stats->weight_uploads > 0u || out_stats->weight_cache_hits > 0u) {
                return;
            }
        }
    }
    get_dspark_dispatch_cache().get_stats(out_stats);
}

void llama_dspark_mega_reset_cache(void) {
    if (ggml_backend_reg_t cuda_reg = ggml_backend_reg_by_name("CUDA")) {
        if (void * fn = ggml_backend_reg_get_proc_address(cuda_reg, "ggml_cuda_dspark_megakernel_reset_cache")) {
            reinterpret_cast<dspark_cuda_cache_reset_proc_t>(fn)();
        }
    }
    if (ggml_backend_reg_t kiln_reg = ggml_backend_reg_by_name("KILN")) {
        if (void * fn = ggml_backend_reg_get_proc_address(kiln_reg, "ggml_kiln_dspark_megakernel_reset_cache")) {
            reinterpret_cast<dspark_cuda_cache_reset_proc_t>(fn)();
        }
    }
    get_dspark_dispatch_cache().reset();
}

void llama_dspark_mega_get_stats(llama_dspark_mega_stats * out_stats) {
    if (!out_stats) {
        return;
    }
    out_stats->gpu_mega_dispatches = g_dspark_mega_gpu_dispatches.load(std::memory_order_relaxed);
    out_stats->host_fallbacks      = g_dspark_mega_host_fallbacks.load(std::memory_order_relaxed);
    out_stats->total_steps_emitted = g_dspark_mega_steps_emitted.load(std::memory_order_relaxed);
    out_stats->early_stops         = g_dspark_mega_early_stops.load(std::memory_order_relaxed);
}

void llama_dspark_mega_reset_stats(void) {
    g_dspark_mega_gpu_dispatches.store(0, std::memory_order_relaxed);
    g_dspark_mega_host_fallbacks.store(0, std::memory_order_relaxed);
    g_dspark_mega_steps_emitted.store(0, std::memory_order_relaxed);
    g_dspark_mega_early_stops.store(0, std::memory_order_relaxed);
}
