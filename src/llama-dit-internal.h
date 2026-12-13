#pragma once

// Internal Krea-2-Turbo DiT graph builders — exposed for tests only.
//
// The block builder is a pure graph-construction function (ggml tensors in,
// ggml tensor out) so it can be bitten in isolation before the full forward
// path is wired (Task 5). It shares the llama DiT conventions used by the
// Z-Image / Lumina2 builders: plain ggml_rms_norm; ggml_mul RMSNorm (the
// Gemma-style zero-centered +1 is baked at conversion), GQA via ggml_repeat_4d,
// and 3-axis RoPE via dit_apply_rope_native.

#include "ggml.h"
#include "ggml-backend.h"

#include <vector>
#include <string>

// Pure target predicate shared by pair enumeration and weight-free tests.
bool dit_krea2_lora_target_attention(const std::string & name);

struct llama_dit_ctx;

// One trainable LoRA pair attached to a base weight W [in, out]:
//   a [in, rank], b [rank, out], and the merge scale alpha/rank.
// The injected term is scale * (b @ (a @ x)); b == 0 makes it identically zero.
struct dit_lora_pair {
    struct ggml_tensor * a     = nullptr;
    struct ggml_tensor * b     = nullptr;
    float                scale = 1.0f;
};

// Every LoRA-adaptable matmul in the Krea-2 builders goes through this.
//
// Returns plain ggml_mul_mat(ctx, W, x) when `dit_ctx` has no pair registered
// for `W` -- which is every call on every other architecture and every call
// before llama_dit_krea2_lora_create -- so the inference graph is
// unchanged, node for node, when no adapter is being trained.
//
// With a pair registered it returns the PLAIN decomposition
//   ggml_mul_mat(W, x) + ggml_scale(ggml_mul_mat(b, ggml_mul_mat(a, x)), scale)
// rather than the fused ggml_mul_mat_lora. This is now a PERFORMANCE default, not
// a correctness one: the fused backward's transposed-src0 MUL_MAT was silently
// wrong on CUDA and refused outright on CPU until the backends were fixed
//. Measured on
// krea2's shapes the fused op is ~4% SLOWER as an isolated op, within noise for a
// whole training step, and saves 0.35% of the compute buffer -- no reason to make
// it the default. Set LLAMA_KREA2_LORA_FUSED=1 to opt into it for packed
// 2-D matrices; batched or strided inputs retain the plain decomposition.
//
// `W` may be a reshaped VIEW of the registered weight (the patch projection is
// reshaped from a >2D conv weight); the lookup falls back to W->view_src so
// both patch-projection call sites share one pair.
struct ggml_tensor * dit_mm(
    struct ggml_context * ctx,
    const struct llama_dit_ctx * dit_ctx,
    struct ggml_tensor * W,
    struct ggml_tensor * x);

// Explicit-pair implementation of dit_mm, also used by weight-free tests.
// Fused execution is only supported for contiguous matrices without batch axes.
struct ggml_tensor * dit_mm_lora(
    struct ggml_context * ctx,
    struct ggml_tensor * W,
    struct ggml_tensor * x,
    struct ggml_tensor * a,
    struct ggml_tensor * b,
    float scale,
    bool use_fused);

// Krea-2-Turbo single-stream DiT block (GQA 48:12, 6-way AdaLN, attention-internal
// sigmoid gate, SwiGLU). No biases anywhere (Krea-2 bias=false).
struct dit_krea2_block {
    // Normalization (pre-attention / pre-MLP RMSNorm)
    struct ggml_tensor * norm1;
    struct ggml_tensor * norm2;

    // Attention (GQA 48Q:12KV, no bias)
    struct ggml_tensor * q_proj;
    struct ggml_tensor * k_proj;
    struct ggml_tensor * v_proj;
    struct ggml_tensor * out_proj;
    struct ggml_tensor * attn_gate;       // to_gate: learned sigmoid gate INSIDE attention [hidden, hidden]
    struct ggml_tensor * norm_q;          // per-head QK RMSNorm (queries)
    struct ggml_tensor * norm_k;          // per-head QK RMSNorm (keys)

    // SwiGLU FFN (hidden = 8/3 * 6144 = 16384, no bias)
    struct ggml_tensor * ffn_w1;          // gate [ffn_hidden, hidden]
    struct ggml_tensor * ffn_w3;          // up   [ffn_hidden, hidden]
    struct ggml_tensor * ffn_w2;          // down [hidden, ffn_hidden]

    // Per-block AdaLN table, added to the shared time modulation before the split.
    // Layout [hidden, 6]: prescale, preshift, pregate, postscale, postshift, postgate.
    struct ggml_tensor * scale_shift_table;
};

// Build one Krea-2-Turbo single-stream DiT block over the combined [text||image]
// stream. See the definition in llama-dit.cpp for the exact structure.
//   x       : [hidden_size, seq_len, batch] combined stream
//   t_mod   : [6*hidden_size] shared time modulation (nullptr = no modulation)
//   rope_*  : [half_dim, seq_len] RoPE cos/sin tables (nullptr = no RoPE)
//   block_idx: index of this block in the stack; used ONLY to name the
//             LLAMA_KREA2_DUMP debug intermediates. -1 disables tagging.
// Returns [hidden_size, seq_len(*batch)].
struct ggml_tensor * dit_build_krea2_block(
    struct ggml_context * ctx,
    struct ggml_tensor * x,
    struct ggml_tensor * t_mod,
    const dit_krea2_block * block,
    struct ggml_tensor * rope_cos,
    struct ggml_tensor * rope_sin,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int hidden_size,
    float norm_eps,
    bool use_flash_attn = false,
    int block_idx = -1,
    // Additive key-padding bias over the KEY axis: [seq_len] or [seq_len, 1] F32,
    // 0 for a real key and a large negative for a padded one. Broadcast over the
    // query and head axes by ggml_add and applied to the attention logits BEFORE
    // the softmax -- the reference's `attn_mask` is exactly q-independent, so the
    // full [kv, q] matrix the mask would otherwise need is never materialised.
    // Non-null forces the manual attention path (ggml_flash_attn_ext wants a
    // padded [kv, q] mask instead).
    struct ggml_tensor * attn_bias = nullptr,
    // Owner context, consulted ONLY to look up trainable LoRA pairs (dit_mm).
    // nullptr (the default) => every matmul is a plain ggml_mul_mat.
    const struct llama_dit_ctx * lora_owner = nullptr
);

// Krea-2-Turbo text-fusion refiner block (Krea2TextFusionBlock). A plain
// pre-norm transformer sub-block shared by all four refiner blocks: pre-norm
// RMSNorm -> full MHA (kv=heads, per-head QK-norm, sigmoid output gate,
// NO RoPE, NO time modulation) -> post-norm RMSNorm -> SwiGLU. No biases.
// Kept batch-correct in 3D (unlike the batch=1 DiT block) because the
// layerwise stage runs with batch = txt_seq.
struct dit_krea2_refiner_block {
    struct ggml_tensor * prenorm;    // pre-attention RMSNorm scale [dim]
    struct ggml_tensor * postnorm;   // pre-FFN RMSNorm scale [dim]

    struct ggml_tensor * q_proj;     // [dim, dim]
    struct ggml_tensor * k_proj;     // [dim, dim]
    struct ggml_tensor * v_proj;     // [dim, dim]
    struct ggml_tensor * out_proj;   // [dim, dim]
    struct ggml_tensor * attn_gate;  // sigmoid output gate [dim, dim]
    struct ggml_tensor * norm_q;     // per-head QK RMSNorm (queries) [head_dim]
    struct ggml_tensor * norm_k;     // per-head QK RMSNorm (keys)    [head_dim]

    struct ggml_tensor * ffn_w1;     // SwiGLU gate [ffn_hidden, dim]
    struct ggml_tensor * ffn_w3;     // SwiGLU up   [ffn_hidden, dim]
    struct ggml_tensor * ffn_w2;     // SwiGLU down [dim, ffn_hidden]
};

// Krea-2-Turbo two-stage text-fusion refiner. Fuses 12 Qwen3-VL taps into a
// single [txt_seq, dim] conditioning stream (runs once per generation):
//   layerwise blocks attend across the 12-tap axis; projector collapses 12->1;
//   token blocks attend across the token sequence.
struct dit_krea2_refiner {
    std::vector<dit_krea2_refiner_block> layerwise;  // fuse across tap axis (size 2)
    std::vector<dit_krea2_refiner_block> token;      // refine across token seq (size 2)
    struct ggml_tensor * projector = nullptr;        // txtfusion.projector Linear(12->1) [n_taps, 1]
};

// Build the Krea-2-Turbo text-fusion refiner graph.
//   taps    : n_taps tensors, each [refiner_dim, txt_seq] (one Qwen3-VL layer tap)
// Returns the fused text stream [refiner_dim, txt_seq]. The 2560->6144 txtmlp
// projection is applied later, in the block-assembly path (Task 5), not here.
struct ggml_tensor * dit_build_krea2_refiner(
    struct ggml_context * ctx,
    const dit_krea2_refiner * refiner,
    struct ggml_tensor ** taps,
    int n_taps,
    int num_heads,
    int head_dim,
    int refiner_dim,
    int ffn_hidden,
    float norm_eps,
    // Additive key-padding bias [txt_seq] applied in the TOKEN blocks only --
    // the reference passes `attention_mask` to `refiner_blocks` and nothing to
    // `layerwise_blocks` (Krea2TextFusion.forward).
    struct ggml_tensor * token_attn_bias = nullptr,
    const struct llama_dit_ctx * lora_owner = nullptr
);

// Krea-2-Turbo top-level (non-block) weights consumed by dit_build_krea2_stream.
// Every `.scale` tensor is stored PRE-BAKED as `1 + w` by the converter — consume
// it with a plain ggml_mul after ggml_rms_norm, never re-add 1.
// (`last.down.weight` / `last.up.weight` are dead checkpoint weights and are
//  deliberately absent here — Krea2FinalLayer.forward never reads them.)
struct dit_krea2_head {
    struct ggml_tensor * t_mod;         // tproj.1.weight  [hidden, 6*hidden]  (time_mod_proj)
    struct ggml_tensor * t_mod_bias;    // tproj.1.bias    [6*hidden]
    struct ggml_tensor * final_norm;    // last.norm.scale [hidden]
    struct ggml_tensor * final_table;   // last.modulation.lin [hidden, 2] (scale, shift)
    struct ggml_tensor * final_proj;    // last.linear.weight  [hidden, out_dim]
    struct ggml_tensor * final_proj_b;  // last.linear.bias    [out_dim]
};

// Build the whole Krea-2-Turbo single-stream body: shared time modulation, the
// [text || image] concatenation, the N transformer blocks, the text-token drop,
// and the final AdaLN + output projection. Split out of llama_dit_build_graph
// so it can be bitten in isolation with tiny dims.
//   img     : [hidden_size, img_seq] patch-embedded image tokens (img_in already
//             applied); with references, the leading n_ref_tokens rows are them
//   txt     : [hidden_size, txt_seq] txtmlp-projected text tokens (nullptr = image only)
//   t_emb   : [hidden_size, 1] Krea2TimestepEmbedding output (pre time_mod_proj)
//   rope_*  : [head_dim/2, txt_seq+img_seq] joint RoPE tables (text rows first)
// Returns the image-token velocity [out_dim, img_seq]; out_dim comes from final_proj.
struct ggml_tensor * dit_build_krea2_stream(
    struct ggml_context * ctx,
    struct ggml_tensor * img,
    struct ggml_tensor * txt,
    struct ggml_tensor * t_emb,
    const dit_krea2_head * head,
    const dit_krea2_block * blocks,
    int n_blocks,
    struct ggml_tensor * rope_cos,
    struct ggml_tensor * rope_sin,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int hidden_size,
    float norm_eps,
    bool use_flash_attn = false,
    // Additive key-padding bias over the JOINT [text || image] key axis:
    // [txt_seq + img_seq] F32, 0 for a real key and a large negative for a
    // padded TEXT key (image keys are never masked). nullptr = no masking.
    struct ggml_tensor * attn_bias = nullptr,
    // Krea-2 in-context references: how many of `img`'s LEADING tokens are
    // reference tokens. They participate in every block exactly like target
    // tokens (clean latents, shared t_emb, their own RoPE rows) and are then
    // DROPPED alongside the text tokens before the final layer, so the return
    // is still [out_dim, img_seq - n_ref_tokens] = the target only.
    // 0 (the default) reproduces the no-reference graph byte for byte.
    int64_t n_ref_tokens = 0,
    const struct llama_dit_ctx * lora_owner = nullptr
);

// ── Krea-2 in-context reference stream ─────────────────────────────────────
// One image token's FLOAT 3-axis position: (frame, h, w). See
// dit_krea2_build_ref_positions in src/llama-dit.cpp for the rule.
struct dit_krea2_token_pos { float f, h, w; };

struct llama_krea2_ref_grid;

// Build the per-token positions for the image half of the Krea-2 stream in
// stream order (ref_1 ... ref_N, then the target). Exposed so the frame ids and
// the fractional centering offsets can be asserted directly, with no weights.
void dit_krea2_build_ref_positions(
    int target_h, int target_w,
    const struct llama_krea2_ref_grid * refs, int n_refs,
    std::vector<dit_krea2_token_pos> & out);

// Test hook: is the DiT forward graph cache currently populated and reusable?
//
// The cache is what makes a multi-step render affordable -- rebuilding a
// 28-block graph per forward costs more than the forward. Exposed so a test can
// assert the cache SURVIVES a Krea-2 Base CFG step (which swaps the key-padding
// mask around each of its two forwards) rather than only measuring it as a
// slowdown. The dit context type is opaque outside llama-dit.cpp, so this
// accessor is the only way to observe it.
struct llama_dit_ctx;
bool llama_dit_graph_cache_is_valid(const struct llama_dit_ctx * ctx);

// ── Krea-2 LoRA training: the production forward, in the caller's graph ──────
//
// `llama_dit_forward` is unusable for autograd: it owns its ggml context,
// allocates AND computes internally, and hands back a tensor whose data is
// already filled. The trainer needs the same graph built into a context IT
// owns, so ggml_opt can expand a backward over it.
//
// These two hooks give it exactly that, WITHOUT a second copy of the krea2
// forward: `build` calls the real `llama_dit_build_graph` (so every LoRA
// pair registered by llama_dit_krea2_lora_create is routed, and any future
// change to the inference graph is inherited), and `upload_constants` refills
// the non-parameter graph INPUTS the forward normally fills for itself (the
// 3-axis RoPE tables and, when a text key-padding mask is installed, the joint
// attention bias).
//
// The latent input is PRE-PATCHIFIED, exactly as llama_dit_forward feeds
// it: [in_channels*p*p, n_patches] with the krea2 channel-FIRST patch layout
// d = c*p*p + dh*p + dw. `dit_krea2_patchify_host` / `dit_krea2_unpatchify_host`
// are that permutation and its inverse, shared so the trainer's target tensor
// lands in the same element order as the model's output.
struct dit_krea2_train_graph {
    struct ggml_tensor * latent   = nullptr;  // INPUT  [patch_dim, n_patches]
    struct ggml_tensor * timestep = nullptr;  // INPUT  [1]
    struct ggml_tensor * text     = nullptr;  // INPUT  [text_dim, text_rows]
    struct ggml_tensor * output   = nullptr;  // OUTPUT [out_dim, n_patches]

    // Constant inputs refilled by dit_krea2_upload_train_constants.
    struct ggml_tensor * rope_img_cos = nullptr;
    struct ggml_tensor * rope_img_sin = nullptr;
    struct ggml_tensor * rope_txt_cos = nullptr;
    struct ggml_tensor * rope_txt_sin = nullptr;
    struct ggml_tensor * attn_bias    = nullptr;  // NULL when no mask is installed
    // TAPS MODE ONLY (text_taps > 0): the additive key-padding bias the refiner's
    // TOKEN blocks take. Separate from `attn_bias` because that one spans the
    // JOINT [text || image] key axis of the transformer blocks, while this one
    // spans the text axis alone. Refilled from the same installed text mask.
    struct ggml_tensor * refiner_token_bias = nullptr;

    int64_t n_patches = 0;
    int64_t patch_dim = 0;   // in_channels * p * p
    int64_t out_dim   = 0;   // out_channels * p * p
    // Width of ONE row of the `text` INPUT tensor:
    //   fused mode (text_taps == 0): the txtmlp input width (refiner_dim, 2560)
    //   taps  mode (text_taps  > 0): text_taps * refiner_dim (30720 on krea2)
    int64_t text_dim  = 0;
    int64_t text_rows = 0;
    int     text_taps = 0;   // 0 = the text input is ALREADY FUSED; >0 = tap stack
    int     grid_h    = 0;   // token grid = latent_h / p
    int     grid_w    = 0;
    int     latent_w  = 0;
    int     latent_h  = 0;
    bool    flash_attn = false;  // which attention path the built graph took
};

// Build the krea2 forward for a FIXED geometry into `gctx`/`graph`.
// `latent_w`/`latent_h` are LATENT pixels (a multiple of patch_size).
//
// `text_taps` picks WHERE the text-fusion refiner sits relative to the graph:
//
//   0  FUSED mode. The `text` input is the [refiner_dim, text_rows] stream
//      llama_dit_krea2_fuse_text already produced; `txtfusion.*` is
//      OUTSIDE the graph and receives no gradient.
//   n  TAPS mode (n must equal ctx->params.refiner_taps). The `text` input is
//      the raw [n*refiner_dim, text_rows] Qwen3-VL tap stack, and the refiner
//      runs INSIDE the graph -- the same dit_build_krea2_refiner_stacked() the
//      inference path calls, with this context as the LoRA owner, so the
//      txtfusion pairs are live nodes and do receive gradients. That is what
//      scope "full" needs; it costs a refiner forward+backward every step.
//
// Returns false and logs on a non-krea2 context or a geometry refusal.
bool dit_krea2_build_train_graph(
    struct llama_dit_ctx * ctx,
    struct ggml_context       * gctx,
    struct ggml_cgraph        * graph,
    int                         latent_w,
    int                         latent_h,
    int                         text_rows,
    int                         text_taps,
    struct dit_krea2_train_graph * out);

// Refill the constant graph inputs. Must be called after every (re)allocation
// of the graph's buffers, i.e. after every ggml_opt_alloc.
bool dit_krea2_upload_train_constants(
    struct llama_dit_ctx          * ctx,
    const struct dit_krea2_train_graph * g);

// The backend the DiT's weights live on (the trainer builds its sched over it).
ggml_backend_t dit_backend(struct llama_dit_ctx * ctx);

// [w, h, c] (w fastest) -> [c*p*p + dh*p + dw, patch] and back. `n` channels.
void dit_krea2_patchify_host(const float * src, int w, int h, int c, int p, float * dst);
