#pragma once

// LTX-2.5 audio/video transformer primitives.
//
// This lives outside llama-dit.cpp on purpose: that file is already
// ~13k lines with 20 block builders, and LTX-2.5 adds a genuinely different
// unit (six attention modules per block, all gated, two modalities).
//
// The distinguishing feature of LTX-2.5 attention is the per-head gate: every
// attention module carries a `to_gate_logits` projection, and the attention
// result is scaled by sigmoid(x @ Wg + bg) before the output projection.
// Nothing else in this codebase had gated attention.

#include "ggml.h"
#include "gguf.h"
#include "llama-video-diffusion.h"  // struct llama_video / llama_image

#ifdef __cplusplus
extern "C" {
#endif

// LittleBit 1-bit factored weight path: W = diag(h) U diag(l) V^T diag(g)
// where U and V are packed 1-bit signs (I8, [ceil(r/8), d_out/d_in]) and h, g, l are F16/F32.
struct ltx2_lb_path {
    struct ggml_tensor * u_sign;  // [ceil(r/8), d_out] I8
    struct ggml_tensor * v_sign;  // [ceil(r/8), d_in]  I8
    struct ggml_tensor * h;       // [d_out] F16/F32
    struct ggml_tensor * g;       // [d_in]  F16/F32
    struct ggml_tensor * l;       // [r]     F16/F32
};

typedef struct ggml_tensor * (*ltx2_custom_linear_fn)(
    struct ggml_context * ctx,
    struct ggml_tensor  * x,
    void                * user_data);

// Optional LittleBit dual-path (primary + optional residual) factored linear weight.
// When `custom_fn != NULL`, `ltx2_linear_ex` invokes it (used by differentiable
// LittleBit QAT training graphs). Otherwise when `pri.u_sign != NULL`, it
// dispatches GGML_OP_LITTLEBIT_MUL_MAT[_RES] instead of dense ggml_mul_mat.
struct ltx2_lb_weight {
    struct ltx2_lb_path pri;
    struct ltx2_lb_path res;      // optional residual path (res.u_sign != NULL when present)
    int64_t d_in;
    int64_t d_out;
    int     act_bits;             // 0 or 16 = A16; 8, 6, or 4 = integer activation rounding
    ltx2_custom_linear_fn custom_fn;
    void *                custom_data;
};

// Optional runtime unmerged LoRA delta: y += scale * (B @ (A @ x)).
// Works seamlessly on BOTH dense/quantized AND LittleBit 1-bit LTX-2.5 weights.
struct ltx2_lora_delta {
    struct ggml_tensor * a;       // [in_dim, rank]
    struct ggml_tensor * b;       // [rank, out_dim]
    float                scale;   // (alpha / rank) * user_scale
};

// Weights for one LTX-2.5 attention module.
//
// All six modules per block (attn1, attn2, audio_attn1, audio_attn2,
// audio_to_video_attn, video_to_audio_attn) have this exact shape; they differ
// only in which tensor feeds K/V and in the projection widths. Zero-initialize
// (`struct ltx2_attn_weights w = {};`) and fill what the module has.
struct ltx2_attn_weights {
    // Projections. Weights are ggml-order [in_dim, out_dim].
    struct ggml_tensor * to_q;
    struct ggml_tensor * to_q_bias;
    struct ggml_tensor * to_k;
    struct ggml_tensor * to_k_bias;
    struct ggml_tensor * to_v;
    struct ggml_tensor * to_v_bias;
    struct ggml_tensor * to_out;        // `to_out.0` in the checkpoint
    struct ggml_tensor * to_out_bias;

    // Optional LittleBit 1-bit factored projections (used when corresponding dense weight is NULL).
    struct ltx2_lb_weight to_q_lb;
    struct ltx2_lb_weight to_k_lb;
    struct ltx2_lb_weight to_v_lb;
    struct ltx2_lb_weight to_out_lb;

    // Optional runtime unmerged LoRA deltas (attached via ltx2_lora_attach).
    struct ltx2_lora_delta to_q_lora;
    struct ltx2_lora_delta to_k_lora;
    struct ltx2_lora_delta to_v_lora;
    struct ltx2_lora_delta to_out_lora;

    // qk_norm = rms_norm. In LTX-2.5 these are full-width ([inner_dim]) rather
    // than per-head; the builder detects which and normalizes accordingly.
    struct ggml_tensor * q_norm;
    struct ggml_tensor * k_norm;

    // WHAT THE RMS IS TAKEN OVER when the norm weight is full-width. A
    // [inner_dim] weight is consistent with BOTH readings and the shapes cannot
    // decide: either the mean square is reduced over the whole projected vector
    // (one statistic per token), or it is reduced per head over head_dim (one
    // statistic per head per token) and the full-width weight then supplies a
    // per-head slice of gains. Wan stores full-width weights and reduces
    // full-width; FLUX/SD3 store per-head weights and reduce per head; LTX-2.5
    // stores full-width and states nothing. FULL_WIDTH is the zero value and is
    // what the tree shipped. When the weight is per-head ([head_dim]) the
    // reduction is per head under either mode -- there is no other option -- so
    // this field is only consulted for full-width weights.
    int qk_norm_mode;   // enum ltx2_qk_norm_mode

    // to_gate_logits: [inner_source_dim, n_heads] plus [n_heads] bias.
    // Optional: leave null and the module degrades to ordinary attention.
    struct ggml_tensor * gate_w;
    struct ggml_tensor * gate_b;

    // WHERE the per-head gate multiplies. Both placements are shape-legal --
    // every `to_out` output width is divisible by 32 -- so shapes cannot decide
    // it, and the two are genuinely different linear maps rather than a
    // reparameterisation. BEFORE_TO_OUT is the zero value and is what Task 4
    // chose on convention grounds; the field exists so a numeric check can flip
    // it without touching any call site.
    int gate_placement;   // enum ltx2_gate_placement
    int convrot_block;    // 0 = disabled; power-of-2 (e.g. 64) for ConvRot rotated Q8_0 weights
};

enum ltx2_gate_placement {
    LTX2_GATE_BEFORE_TO_OUT = 0,   // to_out(gate * attn)   -- Task 4's choice
    LTX2_GATE_AFTER_TO_OUT  = 1,   // gate * to_out(attn)
};

enum ltx2_qk_norm_mode {
    LTX2_QK_NORM_FULL_WIDTH = 0,   // rms over inner_dim   -- what the tree ships
    LTX2_QK_NORM_PER_HEAD   = 1,   // rms over head_dim, full-width weight applied after
};

// How the rotary pair (re, im) is read out of a head's channels.
//
// SETTLED IN TASK 7F ROUND 2: the DiT config's `rope_type: "split"` does name
// this choice -- NOT the axis split (each `*_positional_embedding_max_pos` list
// already fixes that by its length) and NOT inner-dim-vs-head-dim (which would
// be named differently). The ltx2_ctx default is SPLIT_HALF.
//
// It is settled by measurement, not by reading the key: on post-7e code, against
// a real caption and a real encoded latent, SPLIT_HALF beats INTERLEAVED on
// partial_corr at every mid-schedule timestep, on raw_corr at every timestep
// (+0.054 -> +0.225 at t=0.01), and moves corr_xt toward the physics at every
// timestep. The earlier claim that "no test on this branch can discriminate the
// two" was true only while task 7e's modulation-order bug held every
// configuration at the noise floor. See task-7f-report.md.
//
// INTERLEAVED -- GPT-J style, what LTX-Video v1's diffusers implementation does
// with repeat_interleave(2) -- is the ZERO value, and the shipped default is
// SPLIT_HALF. THE ZERO VALUE IS THEREFORE THE WRONG ONE, in every struct that
// carries this field. See the warning on ltx2_connector_weights::rope_pairing.
//
// tests/ltx2-reference.json IS NOW GENERATED AT split_half AND RECORDS IT at
// the top level, and the four fixture-consuming tests in tests/test-ltx2.cpp
// READ that key and stamp their tables from it (FIXTURE_PAIRING) rather than
// hard-coding a pairing. Until the final review the fixture was at INTERLEAVED
// while the library shipped SPLIT_HALF, and the hermetic builders stamped
// INTERLEAVED unconditionally, so both sides agreed -- green -- about a
// convention production does not take, and the shipped pairing had no
// cross-implementation coverage at all. Do not reintroduce a hard-coded pairing
// in a fixture consumer.
//
// The ctx default is applied where the model is driven -- ltx2_denoise_step_full
// for the DiT, and ltx2_load for the connectors. The rotation itself switches on
// this in one place (ltx2_apply_rope) per language.
//
// WHAT IS AND IS NOT SETTLED. scripts/ltx2-reference.py now imports diffusers'
// LTXVideoRotaryPosEmbed and apply_rotary_emb and asserts against them, so the
// rotary GEOMETRY (frequency schedule, axis interleave, identity padding) is
// bit-exact against an independent implementation. The PAIRING is not settled by
// that: diffusers ships LTX-Video v1, the predecessor architecture, and it is
// interleaved. The evidence for split_half is the checkpoint's
// `rope_type: "split"` plus task 7f's correlation ranking. The disagreement is
// asserted as a disagreement (the two differ by ~5-7 on unit-variance input),
// not papered over.
enum ltx2_rope_pairing {
    LTX2_ROPE_PAIR_INTERLEAVED = 0,  // GPT-J style: (x[2j], x[2j+1])
    LTX2_ROPE_PAIR_SPLIT_HALF  = 1,  // NeoX style:  (x[j], x[j + head_dim/2])
};

// RoPE tables for one modality.
//
// A bare (cos, sin) pair is not enough for LTX-2.5: video tokens carry a 3D
// fractional RoPE over (frame, height, width) with the head dimension split
// between the three axes, while the audio stream carries its own 1D schedule.
// The axis metadata therefore has to travel with the tables so one attention
// builder can serve both modalities.
//
// `cos` and `sin` are [width, seq] tables, already flattened over the axis
// split by whoever built them, where `width` is either head_dim/2 (one schedule
// broadcast over the heads) or n_heads*head_dim/2 (LTX's layout, one schedule
// spread across the whole inner vector). `n_axes` and `axis_dim` record how
// that split was made: n_axes == 3 with axis_dim = {frame, height, width}
// frequency counts for video, n_axes == 1 with axis_dim = {width, 0, 0} for
// audio.
//
// `pad_dim` is the count of leading IDENTITY pairs. LTX's 3-axis schedule uses
// freq_dim/6 frequencies per axis, so when freq_dim is not a multiple of 6 the
// remainder is prepended as (cos, sin) = (1, 0) -- see LTXVideoRotaryPosEmbed
// (diffusers 0.36.0 transformer_ltx.py:272-276). For the video stream freq_dim = 4096,
// 4096 % 6 == 4, so pad_dim == 2 and the first two pairs of every head-slice
// are unrotated. Nothing else in the codebase pads, so pad_dim is 0 there.
//
// INVARIANT, checked on every use: pad_dim + sum(axis_dim[0..n_axes-1]) equals
// the table width. A table that fails it is refused, not silently used: the
// axis split is exactly the kind of arithmetic that stays wrong while still
// producing a plausible tensor.
// Whether this table stands alone or is one half of an AV pair.
//
// ltx2_build_av_block's `rope` parameter is documented as a two-element array,
// but its type -- `const struct ltx2_rope *` -- is fixed by the task contract
// and cannot carry that. A caller who passes the address of a SINGLE ltx2_rope
// is making the natural misreading of the signature, and reading rope[1] to
// find out would already be the out-of-bounds access.
//
// So the answer is stamped into element 0, where it can be read safely:
// ltx2_build_av_rope() marks out[0] AV_HEAD and out[1] AV_TAIL, and the block
// checks rope[0].pair_tag BEFORE touching rope[1]. STANDALONE is 0, so a
// zero-initialized or hand-built table is refused rather than trusted -- which
// is the safe default, and the reason the tags are not sequential from 0.
enum ltx2_rope_pair_tag {
    LTX2_ROPE_STANDALONE = 0,           // not part of an AV pair
    LTX2_ROPE_AV_HEAD    = 0x4156524F,  // 'AVRO': element 0 of an ltx2_build_av_rope pair
    LTX2_ROPE_AV_TAIL    = 0x41565250,  // 'AVRP': element 1 of the same pair
};

struct ltx2_rope {
    struct ggml_tensor * cos;
    struct ggml_tensor * sin;
    int n_axes;
    int axis_dim[3];
    int pad_dim;
    enum ltx2_rope_pairing  pairing;
    enum ltx2_rope_pair_tag pair_tag;
};

// Build LTX's fractional 1-D RoPE tables into `out`.
//
//   freq_j     = theta^(j/(n_freqs-1)) * pi/2,  n_freqs = freq_dim/2
//   angle(p,j) = freq_j * (2*p/max_pos - 1)
//
// This is NOT the usual 1/theta^(2i/d) schedule: LTX normalizes positions by
// max_pos and maps them onto [-1, 1] (see LTXVideoRotaryPosEmbed.forward in
// diffusers). `theta` is the config's `positional_embedding_theta` (10000) and
// `max_pos` the relevant `*_positional_embedding_max_pos` entry.
//
// `freq_dim` is the width the schedule spans, and the choice is meaningful:
// pass the INNER dim (n_heads*head_dim) for LTX's layout, in which each head
// sees a different slice of the spectrum, or head_dim for the conventional
// layout shared by all heads. ltx2_apply_rope accepts either.
//
// Returns false on bad arguments or on a no_alloc context (the tables hold
// computed values, so they need somewhere to live).
bool ltx2_build_1d_rope(
    struct ggml_context * ctx,
    struct ltx2_rope    * out,
    int   n_positions,
    int   freq_dim,
    float max_pos,
    float theta);

// Coordinate-taking form of the above. `coords` is n_positions floats in the
// same units as `max_pos`; null means "the raw index is the coordinate", which
// is what ltx2_build_1d_rope passes.
//
// THE AUDIO STREAM NEEDS THIS ONE. Its coordinate is in SECONDS against a
// max_pos of 20 seconds -- see ltx2_audio_grid_coords -- so the index form is
// off by sample_rate/hop_length/audio_scale_factor (100x for LTX-2.5).
bool ltx2_build_1d_rope_coords(
    struct ggml_context * ctx,
    struct ltx2_rope    * out,
    const float * coords,
    int   n_positions,
    int   freq_dim,
    float max_pos,
    float theta);

// Build LTX's fractional 3-D RoPE over a (frame, height, width) grid.
//
// This is the video stream's schedule. `positional_embedding_max_pos` is
// [20, 2048, 2048] -- a three-entry list, which is what makes the video RoPE
// 3-axis while the audio stream's [20] makes its own 1-axis -- and each axis
// gets freq_dim/6 of the frequencies:
//
//   freq_j       = theta^(j/(n_per-1)) * pi/2,     n_per = freq_dim/6
//   angle(p,a,j) = freq_j * (2*coord_a(p)/max_pos[a] - 1)
//
// The axes are INTERLEAVED in the table, not laid out as three contiguous
// blocks: diffusers builds [S, 3, n_per], transposes to [S, n_per, 3] and
// flattens (diffusers 0.36.0 transformer_ltx.py:266-267), so the fastest-varying index is the
// axis and the slower one is the frequency. Getting that backwards is a
// permutation of the table that leaves every shape correct.
//
// WHICH COORDINATES a token carries is a separate question from the schedule
// built over them, and the shipped config answers it in a way this file cannot:
// `causal_temporal_positioning: true` and `use_middle_indices_grid: true` both
// change the integer (or half-integer) coordinate a latent patch is assigned.
// diffusers 0.36.0 has neither concept, so there is nothing to transliterate and
// nothing here guesses. See ltx2_build_3d_rope_coords below, and the task-6
// report for what each key is believed to mean and on what basis.
struct ltx2_grid_options {
    bool causal_temporal_positioning;   // config key of the same name
    bool use_middle_indices_grid;       // config key of the same name
};

// Coordinate-taking form. THIS IS THE ONE TO USE for the shipped config.
//
// `coords` is 3*n_positions floats, AXIS-FASTEST -- coords[3*p + 0] is token
// p's frame coordinate, +1 its height, +2 its width -- in the same raw units
// `max_pos` is expressed in (frames, pixels/latents, pixels/latents), NOT
// pre-normalized. They may be fractional; the whole schedule is fractional and
// half-integer centres are exactly what `use_middle_indices_grid` implies.
//
// Everything else -- the per-axis frequency split, the interleaving, the
// identity padding -- is identical to ltx2_build_3d_rope, which is implemented
// on top of this.
bool ltx2_build_3d_rope_coords(
    struct ggml_context * ctx,
    struct ltx2_rope    * out,
    const float * coords,
    int   n_positions,
    int   freq_dim,
    const float max_pos[3],
    float theta);

// Extent-taking convenience form: generates a plain integer meshgrid and calls
// the coordinate form. Positions run frame-major -- index = (f*height + h)*width
// + w, matching meshgrid(..., indexing="ij") followed by a flatten -- and
// `n_frames*height*width` is the sequence length the caller must then feed the
// attention.
//
// `grid` may be null, meaning both options are false. IF EITHER IS TRUE THIS
// FUNCTION REFUSES, because a plain arange is then the wrong grid and a
// convenience wrapper that quietly produced it would be the frictionless
// default for exactly the configuration the model ships. Compute the
// coordinates and call ltx2_build_3d_rope_coords instead.
//
// Returns false on bad arguments, on a no_alloc context, if freq_dim/6 leaves
// an odd remainder (which would make the identity padding straddle a rotary
// pair), or on the refusal above.
bool ltx2_build_3d_rope(
    struct ggml_context * ctx,
    struct ltx2_rope    * out,
    int   n_frames,
    int   height,
    int   width,
    int   freq_dim,
    const float max_pos[3],
    float theta,
    const struct ltx2_grid_options * grid);

// gate = sigmoid(x @ Wg + bg)
//
// x is [dim, seq, batch]; the result is [gate_out, seq, batch], where gate_out
// is the output width of gate_w. In LTX-2.5 gate_out == n_heads, i.e. one
// scalar gate per attention head per token -- but this helper does not know
// n_heads, so it is described by the weight it was given. Exposed separately
// so the gate can be checked directly against reference values.
struct ggml_tensor * ltx2_build_attn_gate(
    struct ggml_context * ctx,
    struct ggml_tensor  * x,
    struct ggml_tensor  * gate_w,
    struct ggml_tensor  * gate_b);

// One builder for all six attention modules.
//
//   x  : query source,     [dim_q,  seq_q,  batch]
//   kv : key/value source, [dim_kv, seq_kv, batch]
//
// Pass kv == x for self-attention (attn1, audio_attn1); pass a different
// tensor for cross-attention (attn2, audio_attn2, audio_to_video_attn,
// video_to_audio_attn). The output is [dim_out, seq_q, batch], where dim_out
// is the output width of `to_out`.
//
// `rope` may be null, meaning no positional encoding. When present it is
// applied to Q and K after the qk RMS norm and before the multi-head reshape,
// which is where LTX-2.5 puts it. It has to live inside this function rather
// than around it: the norm and the reshape sit on either side of it, so
// applying RoPE from the caller would mean a second parallel entry point.
//
// RETURNS NULL if `rope` is non-null but its tables do not fit -- wrong width
// for head_dim, or a sequence length matching neither Q's nor K's. Callers
// must check. This is a hard failure on purpose: in cross-attention Q and K
// have different sequence lengths, so a single table fits at most one of
// them, and rotating Q while silently skipping K yields an asymmetric
// attention that is wrong yet looks entirely plausible. Whether ltx2_rope
// should grow a second kv-side (cos, sin) pair, or whether the cross-modal
// modules simply pass null, is a Task 6 decision -- until it is made, a
// mismatched table is refused rather than half-applied.
struct ggml_tensor * ltx2_build_gated_attention(
    struct ggml_context * ctx,
    struct ggml_tensor  * x,
    struct ggml_tensor  * kv,
    const struct ltx2_attn_weights * w,
    int   n_heads,
    int   head_dim,
    float norm_eps,
    bool  use_flash_attn,
    const struct ltx2_rope * rope);

// Separate query and key RoPE tables. This is what the cross-modal (a2v/v2a)
// modules need: Q and K live on different sequences, so one table cannot serve
// both -- which is why the single-table form above refuses a mismatch rather
// than half-applying it.
//
// `rope_k == null` means "the key uses the query's table", matching the
// reference's `key_rotary_emb if key_rotary_emb is not None else
// query_rotary_emb`. ltx2_build_gated_attention is exactly this with rope_k null.
struct ggml_tensor * ltx2_build_gated_attention_qk(
    struct ggml_context * ctx,
    struct ggml_tensor  * x,
    struct ggml_tensor  * kv,
    const struct ltx2_attn_weights * w,
    int   n_heads,
    int   head_dim,
    float norm_eps,
    bool  use_flash_attn,
    const struct ltx2_rope * rope_q,
    const struct ltx2_rope * rope_k);

// GPU-native block-sparse top-K KV compaction + flash attention graph builder.
// Input q, k, v have shape [head_dim, seq, n_heads, batch] (F32/F16/BF16).
// Returns [head_dim * n_heads, seq_q, batch] F32 using strictly native GPU ggml ops
// (TOP_K + GET_ROWS + CONCAT + FLASH_ATTN_EXT) with zero CPU MAP_CUSTOM3 nodes.
struct ggml_tensor * ltx2_build_gpu_sparse_attention_graph(
    struct ggml_context * ctx,
    struct ggml_tensor  * q,
    struct ggml_tensor  * k,
    struct ggml_tensor  * v,
    float scale,
    float topk_ratio,
    bool  use_flash_attn);

// ---------------------------------------------------------------------------
// Embeddings connector
//
// `video_embeddings_connector` / `audio_embeddings_connector`: an 8-layer 1-D
// transformer, one instance per modality, run over the text conditioning padded
// to a FIXED length (`connector_max_sequence_length`, 1024).
//
// THE REGISTERS REPLACE THE PADDING; THEY ARE NOT PREPENDED. This file said
// "prepended ... and only the register rows come out" for six investigations
// and it was wrong. The reference is diffusers 0.40's
// `LTX2ConnectorTransformer1d.forward` (pipelines/ltx2/connectors.py), which:
//
//   * requires seq_len % num_learnable_registers == 0 (1024 % 128 == 0);
//   * gathers the VALID tokens to the FRONT in their original order and fills
//     every remaining position p with learnable_registers[p % 128] -- i.e. the
//     register table tiles the padded tail, indexed by ABSOLUTE position;
//   * then zeroes the attention mask, so the whole padded sequence is visible
//     to itself and, downstream, to the DiT (the returned binary mask is all
//     ones -- `(video_attn_mask < 1e-6)` on a zeroed mask);
//   * and returns ALL seq_len rows, not just the register rows.
//
// So the prompt tokens are conditioning in their own right and reach the DiT's
// text cross-attention DIRECTLY. Returning only the register block forces every
// bit of prompt information through a 128-token self-attention bottleneck, and
// measurably destroys it: two unrelated captions came out at cos 0.9981.
//
// Per block the checkpoint carries ONLY `attn1` (gated self-attention with
// q_norm/k_norm) and `ff` (net.0.proj -> GELU -> net.2). There are no norm1/
// norm2 weights and no scale_shift_table, so the pre-norms are parameter-free
// and the block is an ordinary pre-norm transformer layer:
//
//     x[p] = cond[p] for p < T, else learnable_registers[p % R]  # p < L
//     x = x + attn1(rms_norm(x))               # with 1-D RoPE over 0..L-1
//     x = x + ff(rms_norm(x))
//     out = rms_norm(x)                        # connector_norm_output, ALL L
//
// The shape of this block is not guesswork: the DiT GGUF carries the upstream
// AVTransformer3DModel config verbatim in its `config` KV, which says
// standardization_norm=rms_norm, norm_elementwise_affine=false, norm_eps=1e-6,
// activation_fn=gelu-approximate, positional_embedding_type=rope,
// connector_positional_embedding_max_pos=[4096], connector_num_layers=8,
// connector_num_learnable_registers=128, connector_num_attention_heads=32 and
// connector_norm_output=true. Callers should read those values from the config
// rather than repeating the numbers.
//
// NOTE ON POSITIONS: RoPE tables are computed, not checkpointed, so the absence
// of a positional tensor says nothing. The connector does have positions, and
// building it without them is a real bug -- every register and prompt token
// would attend to a bag of words.
//
// See scripts/ltx2-reference.py for the same computation in PyTorch.
// ---------------------------------------------------------------------------

// One connector block. `attn1` is self-attention, so the same
// ltx2_attn_weights the six per-block modules use, with kv == x.
struct ltx2_connector_block_weights {
    struct ltx2_attn_weights attn1;

    // ff.net.0.proj: [dim, ff_dim] (ggml order), then GELU (tanh approximation,
    // = diffusers' "gelu-approximate"); ff.net.2: [ff_dim, dim].
    struct ggml_tensor * ff_in;
    struct ggml_tensor * ff_in_bias;
    struct ggml_tensor * ff_out;
    struct ggml_tensor * ff_out_bias;

    struct ltx2_lb_weight  ff_in_lb;
    struct ltx2_lb_weight  ff_out_lb;
    struct ltx2_lora_delta ff_in_lora;
    struct ltx2_lora_delta ff_out_lora;
    int                    convrot_block; // 0 = disabled; power-of-2 for ConvRot rotated Q8_0 weights
};

struct ltx2_connector_weights {
    // learnable_registers: [dim, n_registers] in ggml order (the checkpoint
    // tensor is torch [n_registers, dim], which is the same bytes). Stored F16
    // in the GGUF; cast internally.
    struct ggml_tensor * learnable_registers;

    // n_layers entries, block 0 first.
    const struct ltx2_connector_block_weights * blocks;

    // Whether the attention modules take the flash path. Not a parameter of
    // ltx2_build_connector because its signature is fixed by the task contract;
    // it belongs with the weights because it is a property of how this graph is
    // built, not of the conditioning being fed through it.
    bool use_flash_attn;

    // ---- from the DiT GGUF's `config` KV, transformer section ----
    //
    // rope_max_pos : connector_positional_embedding_max_pos[0]   (4096)
    // rope_theta   : positional_embedding_theta                  (10000)
    // norm_output  : connector_norm_output                       (true)
    //
    // Read them from the config rather than hard-coding: they are the model's
    // to change. rope_max_pos <= 0 disables positional encoding entirely, which
    // the shipped configuration never does -- it exists so a test can measure
    // what the positions are worth.
    float rope_max_pos;
    float rope_theta;

    // Which rotary pairing the internally-built table uses. The connector
    // allocates its own 1-D table, so ltx2_set_rope_pairing cannot reach it the
    // way it reaches the denoise step's; it is carried here instead.
    //
    // WARNING -- THE ZERO VALUE IS THE WRONG ONE HERE. Zero is
    // LTX2_ROPE_PAIR_INTERLEAVED; the tree ships SPLIT_HALF. A zero-initialized
    // ltx2_connector_weights therefore starts on the pairing the model does NOT
    // use, and correctness rests on ltx2_load explicitly propagating
    // ctx->rope_pairing into every connector block. That propagation line was
    // MISSING in task 7f round 2 and the defect was invisible to the whole
    // harness. Do not delete it, and do not "simplify" this field away on the
    // grounds that the zero value is already right -- it is not.
    enum ltx2_rope_pairing rope_pairing;

    // Final RMSNorm on the returned rows. Without it eight blocks of
    // residual accumulation hand the caller magnitudes in the hundreds.
    bool  norm_output;

    // The padded sequence length the connector runs at -- ltx2_config's
    // `connector_max_sequence_length` (1024). Registers tile positions
    // [seq, pad_seq_len) and the whole thing comes back out.
    //
    // NO USABLE ZERO VALUE, so ltx2_build_connector REFUSES a non-positive one
    // rather than defaulting: a silent 1024 here would paper over a caller that
    // forgot to propagate the config, and the connector's RoPE positions depend
    // on this number, so the wrong value is wrong output, not a wrong size.
    int   pad_seq_len;
};

// cond: [dim, seq, batch] text conditioning for this modality (the output of
// the aggregate projection). Returns [dim, w->pad_seq_len, batch] -- the WHOLE
// padded sequence, prompt rows included. See the block comment above: returning
// only the register rows was the defect that flattened prompt adherence.
//
// RETURNS NULL if the weights and the arguments disagree -- missing registers
// or blocks, a register table whose width is not `n_registers`, a conditioning
// width that is not the register width, a dim not divisible by n_heads, or an
// attention module that itself refuses to build. As with the RoPE refusal in
// ltx2_build_gated_attention, a mismatch here would otherwise produce a
// plausible-looking tensor of the wrong content, so it is a hard failure.
struct ggml_tensor * ltx2_build_connector(
    struct ggml_context * ctx,
    struct ggml_tensor  * cond,
    const struct ltx2_connector_weights * w,
    int   n_layers,
    int   n_registers,
    int   n_heads,
    float norm_eps);

// Same graph, with the RoPE TABLES built in a second context.
//
// WHY THIS EXISTS. ltx2_build_1d_rope writes cos/sin through ->data, so it
// refuses a no_alloc context -- which forced the whole connector graph into a
// data-backed context, where ggml materializes EVERY intermediate with no
// reuse. That cost is O(n_layers * seq^2 * n_heads): 2.2 GiB for a 24-token
// prompt, 22.8 GiB for a 512-token one, allocated up front by ggml_init.
//
// Splitting the two lets the caller give `ctx` to gallocr (which reuses
// buffers, so the peak is a handful of live tensors, not all of them) while
// `tbl_ctx` stays data-backed and holds only the two [freq_dim/2, seq] tables
// -- O(seq * dim), linear, and a few MB at any realistic prompt length.
//
// tbl_ctx == ctx reproduces ltx2_build_connector exactly. tbl_ctx may not be
// null; the tables have to live somewhere.
struct ggml_tensor * ltx2_build_connector_ex(
    struct ggml_context * ctx,
    struct ggml_context * tbl_ctx,
    struct ggml_tensor  * cond,
    const struct ltx2_connector_weights * w,
    int   n_layers,
    int   n_registers,
    int   n_heads,
    float norm_eps);

// ---------------------------------------------------------------------------
// The AV block
//
// `transformer_blocks.N`. Forty-eight of these are the model. Each one carries
// a 4096-wide video stream and a 2048-wide audio stream and advances both,
// joined by a bidirectional cross-attention:
//
//   video                                     audio
//   -----                                     -----
//   += g * attn1(video, video)      [3D rope]  += g * audio_attn1(audio, audio)   [1D rope]
//   += g * attn2(video, text_video)            += g * audio_attn2(audio, text_audio)
//   += g * audio_to_video_attn(video, audio)   += g * video_to_audio_attn(audio, video)
//   += g * ff(video)                           += g * audio_ff(audio)
//
// Every pre-norm is a parameter-free RMSNorm (standardization_norm=rms_norm,
// norm_elementwise_affine=false) followed by an adaLN modulation
// x*(1+scale)+shift, and every residual is scaled by a gate. Both come from
// `struct ltx2_modulation`, which the caller assembles per timestep.
//
// THE CROSS-MODAL STEP IS SIMULTANEOUS, not sequential: both directions read
// the streams as they stood after the text cross-attention, and only then are
// the two deltas added. Running a2v first and feeding its updated video into
// v2a would make the block order-dependent in a way "bidirectional" is not.
//
// GEOMETRY, from the DiT GGUF's `config` KV (transformer section):
//   num_attention_heads=32, attention_head_dim=128        -> video inner 4096
//   audio_num_attention_heads=32, audio_attention_head_dim=64 -> audio inner 2048
//   cross_attention_dim=4096, audio_cross_attention_dim=2048  -> text widths
//   use_audio_video_cross_attention=true, av_cross_ada_norm=true,
//   cross_attention_adaln=true, cross_attention_norm=true,
//   share_ff=false, double_self_attention=false, only_cross_attention=false,
//   ff_bias=false, norm_eps=1e-6, num_layers=48.
// The cross-modal modules use the AUDIO head geometry in BOTH directions
// (audio_to_video_attn.to_q is [4096, 2048], i.e. 32 heads x 64), which is why
// `cross_n_heads`/`cross_head_dim` are separate fields and not inferred.
// ---------------------------------------------------------------------------

// ff.net.0.proj -> GELU(tanh) -> ff.net.2. The video `ff` has NO bias tensors
// (config ff_bias=false); `audio_ff` does carry them, which the config does not
// predict -- the checkpoint is the authority, so both are optional here.
struct ltx2_ff_weights {
    struct ggml_tensor * in;         // net.0.proj, [dim, ff_dim] in ggml order
    struct ggml_tensor * in_bias;    // may be null
    struct ggml_tensor * out;        // net.2,      [ff_dim, dim]
    struct ggml_tensor * out_bias;   // may be null

    struct ltx2_lb_weight  in_lb;
    struct ltx2_lb_weight  out_lb;
    struct ltx2_lora_delta in_lora;
    struct ltx2_lora_delta out_lora;
    int                    convrot_block; // 0 = disabled; power-of-2 for ConvRot rotated Q8_0 weights
};

struct ltx2_block_weights {
    struct ltx2_attn_weights attn1;                 // video self-attention
    struct ltx2_attn_weights attn2;                 // video x text_video
    struct ltx2_attn_weights audio_attn1;           // audio self-attention
    struct ltx2_attn_weights audio_attn2;           // audio x text_audio
    struct ltx2_attn_weights audio_to_video_attn;   // q = video, kv = audio -> video
    struct ltx2_attn_weights video_to_audio_attn;   // q = audio, kv = video -> audio

    struct ltx2_ff_weights ff;
    struct ltx2_ff_weights audio_ff;

    int video_n_heads,  video_head_dim;    // 32, 128
    int audio_n_heads,  audio_head_dim;    // 32, 64
    int cross_n_heads,  cross_head_dim;    // 32, 64 -- both cross-modal modules

    float norm_eps;
    bool  use_flash_attn;
};

// (shift, scale, gate) for one residual branch, and (shift, scale) where there
// is no residual to gate. Any member may be null, meaning the identity:
// scale = 0, shift = 0, gate = 1. Each is [dim], [dim, 1] or [dim, 1, batch].
struct ltx2_mod3 {
    struct ggml_tensor * shift;
    struct ggml_tensor * scale;
    struct ggml_tensor * gate;
};

struct ltx2_mod2 {
    struct ggml_tensor * shift;
    struct ggml_tensor * scale;
};

// Modulation for ONE stream. Where each piece comes from, and why the counts
// are what they are -- this is the accounting for the nine, which is not the
// usual six:
//
//   self_attn/cross_attn/ff : `scale_shift_table` [dim, 9] added to
//       adaln_single(t). adaln_single.linear is [4096 -> 36864] = 9*4096 and
//       audio_adaln_single.linear is [2048 -> 18432] = 9*2048, so the nine is
//       the model's own number and not an inference. It is 3 x (shift, scale,
//       gate) because this block has THREE gated residuals driven by the
//       timestep -- self-attention, text cross-attention, feed-forward --
//       where a PixArt/LTX-Video block has only two and therefore six.
//
//   prompt : `prompt_scale_shift_table` [dim, 2] + prompt_adaln_single, whose
//       linear is [4096 -> 8192] = 2*4096. It modulates the TEXT conditioning
//       on its way into attn2, which is what config cross_attention_norm=true
//       asks for. There is no gate because the text is an input, not a residual.
//
//   av_a2v/av_v2a/av_gate : `scale_shift_table_a2v_ca_{video,audio}` [dim, 5],
//       and the five splits 4 + 1 across two separate adaLN heads:
//       av_ca_video_scale_shift_adaln_single is [4096 -> 16384] = 4*4096 while
//       av_ca_a2v_gate_adaln_single is [4096 -> 4096] = 1*4096 (and the audio
//       pair mirrors it at 2048). The four are two (shift, scale) pairs
//       because each stream is modulated twice in the cross-modal step: once
//       for the a2v direction and once for the v2a direction. The pair index is
//       the DIRECTION, the same for both tables -- see the note on av_a2v. The
//       one is the gate on the cross-modal delta arriving in this
//       stream. That is all nine of one table and all five of the other, with
//       nothing left over.
//
// WHICH SLICE IS WHICH: settled for all three tables. The [dim, 5] paragraph
// below is kept because it records the evidence the WEIGHTS alone could give,
// which was not enough -- see the resolution note at its end for what settled
// it and where the shipped default lives. This struct names the roles either
// way, so the
// question is answered once by whoever slices the tables (Task 7) rather than
// as indices scattered through a block builder -- but the evidence below is
// strong enough that Task 7 should start from it, not re-derive it.
//
//   [dim, 9] (`scale_shift_table`, `audio_scale_shift_table`) is RESIDUAL-MAJOR
//   period-3: shift at slices 0/3/6, scale at 1/4/7, gate at 2/5/8. Two
//   independent lines of evidence agree.
//
//     - diffusers unbinds LTX-Video's [6, dim] table as
//       (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)
//       (transformer_ltx.py:359) -- residual-major, and this is that table with
//       a third residual added.
//     - The real block-0 values carry the fingerprint. Slices 0/3/6 are mean
//       ~0 (-0.0001, -0.0007, +0.0001), as an additive shift offset should be.
//       Slices 1 and 4 are strongly negative (-0.2589, -0.2210) with the
//       largest spreads, which is what a scale offset looks like when the
//       consumer computes (1 + scale) and the model wants to shrink. Slice 8 is
//       mean +0.9326 with std 0.0077 -- far from zero, barely varying, i.e. a
//       multiplicative gate parked near 1. An axis-major layout (all shifts,
//       then all scales, then all gates) would put those three signatures at
//       0/1/2, 3/4/5 and 6/7/8; they are not there.
//
//   [dim, 2] (`prompt_scale_shift_table` and the model-level tables) is
//   (shift, scale) at 0, 1: diffusers reads exactly that from its own [2, dim]
//   table (transformer_ltx.py:565), and the model-level `scale_shift_table`
//   here shows the same fingerprint -- slice 0 mean -0.0007, slice 1 mean
//   -0.0299 with 3.7x the spread.
//
//   [dim, 5] (`scale_shift_table_a2v_ca_*`): the PER-BLOCK TABLES carry no
//   usable fingerprint. Their five slices are all mean ~0 with comparable
//   spreads (largest |mean| 0.0263) -- consistent with 4 shift/scale offsets
//   plus a gate whose offset happens to sit near 0, and equally consistent with
//   several other readings. This paragraph used to end "still needs upstream
//   source or an end-to-end check", and that is what happened.
//
//   RESOLVED IN TASK 7F ROUND 2, from a different quantity. The per-block
//   [dim,5] tables are all at PixArt init scale, i.e. untrained, so the
//   modulation is essentially entirely the adaLN LINEAR OUTPUT -- and those four
//   slots measure rms 6.12 / 1.07 / 11.07 / 0.80: large, small, large, small,
//   i.e. alternating (scale, shift) pairs, the same fingerprint that settled the
//   [dim,9] table. Corroborated independently on the v2a head and by the
//   correlation ranking, which also disproved the original
//   Q_SHIFT_SCALE_THEN_KV assumption. The shipped default is
//   LTX2_A2V_Q_SCALE_SHIFT_THEN_KV; see `enum ltx2_a2v_slice_order`, which is
//   the single named constant, and ltx2_set_a2v_slice_order, which refuses an
//   out-of-range value rather than falling back to the disproved zero.
struct ltx2_stream_modulation {
    struct ltx2_mod3 self_attn;    // scale_shift_table, one third
    struct ltx2_mod3 cross_attn;   // scale_shift_table, one third
    struct ltx2_mod3 ff;           // scale_shift_table, one third
    struct ltx2_mod2 prompt;       // prompt_scale_shift_table [dim, 2]
    // DIRECTION-INDEXED, NOT ROLE-INDEXED. The [dim, 5] table's first pair is
    // the AUDIO-TO-VIDEO step and its second pair is the VIDEO-TO-AUDIO step,
    // for BOTH tables -- diffusers 0.40 transformer_ltx2.py unpacks
    // `video_a2v_cross_attn_scale_shift_table[:4]` as
    // (a2v_scale, a2v_shift, v2a_scale, v2a_shift) and the audio table the same
    // way. It is NOT "this stream as the query" then "as the key/value": that
    // reading is right for the video table by coincidence (video IS the query in
    // a2v) and WRONG for the audio table, where it swapped the two pairs.
    struct ltx2_mod2 av_a2v;       // a2v_ca table: the audio-to-video step
    struct ltx2_mod2 av_v2a;       // a2v_ca table: the video-to-audio step
    struct ggml_tensor * av_gate;  // a2v_ca table: gate on the delta into this stream
};

struct ltx2_modulation {
    struct ltx2_stream_modulation video;
    struct ltx2_stream_modulation audio;

    // PER-TOKEN TIMESTEP CONDITIONING (the reference's real continuation path).
    //
    // diffusers' LTX2 conditioning pipelines feed the transformer
    //     video_timestep = timestep.unsqueeze(-1) * (1 - conditioning_mask)
    // -- shape [B, S] rather than [B] -- so conditioned tokens are told they
    // are ALREADY CLEAN while the rest are told the current sigma. The
    // modulation math is written for that: transformer_ltx2.py:591-594 computes
    //     scale_shift_table[None, None] + temb.reshape(B, S_t, P, D)
    // and unbinds dim 2, giving [B, S_t, D] per parameter, applied elementwise
    // to hidden_states [B, S, D]. S_t == 1 broadcasts (the plain t2v path);
    // S_t == S is elementwise. There is NO cross-token coupling anywhere in the
    // modulation path.
    //
    // `video_timestep` therefore takes exactly TWO distinct values, and the
    // conditioned tokens are a contiguous PREFIX of the video sequence (video
    // tokens are frame-major, so the first `n_cond_tokens` are the first
    // conditioned latent frames). So the [dim, S] per-token tensor never has to
    // be materialised: rows [0, n_cond_tokens) take `video_cond`'s columns and
    // the rest take `video`'s. That is EXACTLY equal to the per-token form --
    // the modulation is elementwise -- at the cost of one extra view and one
    // concat per modulated op, instead of 9*dim*S floats per block.
    //
    // ONLY THE VIDEO STREAM'S [dim, 9] TABLE AND ITS OUTPUT NORM VARY. The
    // reference passes `audio_timestep=timestep` (global) and `sigma=timestep`
    // (global), so the audio stream, the prompt modulation and the AV
    // cross-attention modulation all stay scalar. Splitting them would be a
    // departure from the reference, not a refinement of it.
    //
    // ASSUMES `use_cross_timestep` IS TRUE, which every LTX-2.x pipeline default
    // sets. transformer_ltx2.py:1550 is
    //     video_ca_timestep = audio_sigma.flatten() if use_cross_timestep else timestep.flatten()
    // so with the flag FALSE the masked per-token timestep also drives the AV
    // cross-attention scale/shift and the a2v gate, and holding those global --
    // as this build does -- would be a divergence. All four shipping pipelines
    // (pipeline_ltx2.py:961, _image2video.py:1016, _condition.py:1381,
    // _ic_lora.py:1813) pass True; the False default lives on the transformer
    // signature (:1388, the LTX-2.0 legacy path) and on _hdr_lora.py:1076. This
    // build does not model the flag, so an LTX-2.0-era or hdr_lora-style
    // checkpoint would need this revisited before per-token conditioning could
    // be believed on it.
    //
    // ALL NINE video_cond values must be set when n_cond_tokens > 0.
    // ltx2_build_av_block_ca REFUSES a partially-filled triple rather than
    // treating a null as the identity, which is the convention everywhere else
    // in this header and would be silently wrong here.
    //
    // 0 disables the whole mechanism and every path below is the one that was
    // verified at 25 and 121 frames.
    struct ltx2_stream_modulation video_cond;
    int64_t n_cond_tokens;
    // Keyframe generalization: up to 4 contiguous conditioned TOKEN ranges
    // [f0, f1), sorted and disjoint. When n_cond_ranges > 0 these drive the
    // multi-range split and n_cond_tokens holds the TOTAL conditioned tokens
    // (it still gates which modulation set applies). n_cond_ranges == 0 is
    // the verified two-region prefix path, byte for byte.
    int     n_cond_ranges;
    int64_t cond_tok_f0[6];
    int64_t cond_tok_f1[6];
};

// Advance one AV block. `*video` is [4096, seq_v, batch] and `*audio` is
// [2048, seq_a, batch]; both are replaced by their updated selves.
//
// `text_video` / `text_audio` are the per-modality conditioning (the connector
// outputs), [4096, n_cond, batch] and [2048, n_cond, batch]. Either may be null,
// which skips that stream's text cross-attention -- the unconditional branch of
// a CFG pair has no text to attend to.
//
// `rope` is a TWO-ELEMENT array: rope[0] is the video schedule (3-axis, over
// the frame/height/width grid) and rope[1] the audio schedule (1-axis). Pass
// null for no positional encoding at all.
//
// BUILD IT WITH ltx2_build_av_rope(). Passing the address of a single
// ltx2_rope is the natural misreading of a `const struct ltx2_rope *`
// parameter, and it would be an out-of-bounds read. That is why ltx2_rope
// carries `pair_tag`: this function reads rope[0].pair_tag -- in bounds even
// for a single struct -- and refuses unless it says LTX2_ROPE_AV_HEAD, so
// rope[1] is only ever touched once something has asserted it exists.
//
// The text cross-attentions and the two cross-modal modules get NO RoPE: their
// query and key sequences have different lengths, so a single table cannot
// serve both sides, and ltx2_build_gated_attention refuses such a table rather
// than rotating one side.
//
// ON FAILURE both *video and *audio are set to null. This function returns void
// because it advances two streams, so that is how a refusal from
// ltx2_build_gated_attention -- a RoPE table that does not fit, a missing
// weight -- is propagated. Callers MUST check, exactly as they must check the
// return of the builders this one calls.
void ltx2_build_av_block(
    struct ggml_context * ctx,
    struct ggml_tensor ** video,
    struct ggml_tensor ** audio,
    struct ggml_tensor  * text_video,
    struct ggml_tensor  * text_audio,
    const struct ltx2_block_weights * w,
    const struct ltx2_modulation    * mod,
    const struct ltx2_rope          * rope);

// The same block, plus the CROSS-MODAL rope pair. `ca_rope` is a two-element
// array from ltx2_build_ca_rope_coords -- [0] the video-time schedule, [1] the
// audio-time one -- applied to the a2v/v2a attentions as separate query and key
// tables (a2v: query=video, key=audio; v2a the other way round).
//
// ltx2_build_av_block is this with ca_rope == null, which is an unpositioned
// cross-modal attention. That is what the tree did before the cross-modal rope
// was wired; it is kept because the older tests are written against it.
void ltx2_build_av_block_ca(
    struct ggml_context * ctx,
    struct ggml_tensor ** video,
    struct ggml_tensor ** audio,
    struct ggml_tensor  * text_video,
    struct ggml_tensor  * text_audio,
    const struct ltx2_block_weights * w,
    const struct ltx2_modulation    * mod,
    const struct ltx2_rope          * rope,
    const struct ltx2_rope          * ca_rope);

// Build the two-element `rope` array ltx2_build_av_block expects: out[0] is the
// 3-axis video schedule over the (n_frames, height, width) grid, out[1] the
// 1-axis audio schedule over `n_audio_positions`.
//
// `video_max_pos` is config positional_embedding_max_pos ([20, 2048, 2048]) and
// `audio_max_pos` is audio_positional_embedding_max_pos[0] ([20]). The freq
// dims are the two INNER widths (4096 and 2048), matching how LTX spreads one
// schedule across the whole vector rather than per head.
//
// `grid` is forwarded to ltx2_build_3d_rope, so this REFUSES when either option
// is true rather than handing back a plain arange grid. For the shipped config
// (both true) use ltx2_build_av_rope_coords instead.
//
// Returns false if either table could not be built; `out` is then unusable, and
// in particular is not tagged as a pair, so ltx2_build_av_block will refuse it.
bool ltx2_build_av_rope(
    struct ggml_context * ctx,
    struct ltx2_rope      out[2],
    int   n_frames,
    int   height,
    int   width,
    int   n_audio_positions,
    int   video_freq_dim,
    int   audio_freq_dim,
    const float video_max_pos[3],
    float audio_max_pos,
    float theta,
    const struct ltx2_grid_options * grid);

// Same, taking explicit coordinates for both streams: `video_coords` is
// 3*n_video_positions floats, axis-fastest (see ltx2_build_3d_rope_coords), and
// `audio_coords` is n_audio_positions floats in SECONDS (see
// ltx2_audio_grid_coords). This is the form the shipped configuration needs, and
// the one that tags `out` as an AV pair without requiring anybody to guess a
// grid.
//
// `audio_coords` may be null, meaning the raw latent index is the coordinate.
// THAT IS WRONG FOR THE SHIPPED MODEL and is only kept so the older tests, which
// exercise table shape rather than schedule, still say what they used to.
bool ltx2_build_av_rope_coords(
    struct ggml_context * ctx,
    struct ltx2_rope      out[2],
    const float * video_coords,
    const float * audio_coords,
    int   n_video_positions,
    int   n_audio_positions,
    int   video_freq_dim,
    int   audio_freq_dim,
    const float video_max_pos[3],
    float audio_max_pos,
    float theta);

// Build the two-element CROSS-MODAL rope pair the a2v/v2a attentions want:
// out[0] over the video's time coordinate, out[1] over the audio's, both
// 1-axis, both at `freq_dim` = audio_cross_attention_dim and both normalized by
// the same `max_pos` = max(positional_embedding_max_pos[0],
// audio_positional_embedding_max_pos[0]).
//
// Coordinates are in SECONDS for both streams. That shared clock is what makes
// the cross-modal attention positional at all: the reference builds these as
// `cross_attn_rope(video_coords[:, 0:1, :])` and
// `cross_attn_audio_rope(audio_coords[:, 0:1, :])` and hands them to the two
// attentions as separate query/key tables.
bool ltx2_build_ca_rope_coords(
    struct ggml_context * ctx,
    struct ltx2_rope      out[2],
    const float * video_time_coords,
    const float * audio_time_coords,
    int   n_video_positions,
    int   n_audio_positions,
    int   freq_dim,
    float max_pos,
    float theta);

// ---------------------------------------------------------------------------
// The model: config, load, forward
//
// NOTHING BELOW HARD-CODES AN ARCHITECTURAL CONSTANT. The DiT GGUF carries the
// upstream AVTransformer3DModel config verbatim in its `config` KV, and every
// layer count, head count, width, epsilon and connector setting is read from
// there. A key the loader needs and cannot find is a hard, named failure --
// ignoring this KV cost Task 5 two Critical findings.
// ---------------------------------------------------------------------------

// The `transformer` section of the `config` KV, as far as the model needs it.
// Field names match the JSON keys exactly so the mapping is checkable by eye.
struct ltx2_config {
    int   num_layers;
    int   num_attention_heads;
    int   attention_head_dim;
    int   audio_num_attention_heads;
    int   audio_attention_head_dim;
    int   cross_attention_dim;
    int   audio_cross_attention_dim;
    int   caption_channels;
    int   in_channels;
    int   out_channels;
    int   audio_out_channels;

    float norm_eps;

    float positional_embedding_theta;
    float positional_embedding_max_pos[3];
    float audio_positional_embedding_max_pos;

    float timestep_scale_multiplier;
    float av_ca_timestep_scale_multiplier;

    int   connector_num_layers;
    int   connector_num_learnable_registers;
    int   connector_num_attention_heads;
    int   audio_connector_num_attention_heads;
    float connector_positional_embedding_max_pos;
    int   connector_norm_output;

    // The padded text length the connector runs at. NOT in the DiT's `config`
    // KV -- it is the TOKENIZER's `max_length`, which every LTX-2.x pipeline in
    // diffusers 0.40 fixes at 1024 (`_get_gemma_prompt_embeds(..., padding=
    // "max_length", max_length=max_sequence_length)`, default 1024). It is
    // load-bearing rather than a buffer size: the connector's 1-D RoPE runs over
    // 0..connector_max_sequence_length-1, so changing it moves every register's
    // position. Defaults to 1024; ltx2_config_parse accepts a
    // `connector_max_sequence_length` key if a future checkpoint carries one.
    int   connector_max_sequence_length;

    int   use_audio_video_cross_attention;
    int   use_embeddings_connector;
    int   causal_temporal_positioning;
    int   use_middle_indices_grid;
    int   use_keyframes_abs_pos_embedding;
    int   norm_elementwise_affine;

    // `text_encoder_norm_type`, one of ltx2_text_encoder_norm.
    //
    // WHY THIS EXISTS AND WHY IT IS LOAD-BEARING. The two aggregate projections
    // consume all 49 Gemma-4 hidden states at once, and the RAW states span a
    // factor of 51 in per-token RMS (1.07 at the scaled embedding, 15.2 at
    // block 47, 54.2 after model.norm). The learned per-state column norms of
    // `video_aggregate_embed.weight` span only 1.99 (0.00616 at state 0 down to
    // 0.00309 at state 48) and of `audio_aggregate_embed.weight` only 1.71. A
    // linear trained on the raw states would have had to carry the inverse of
    // that 51x spread in its weights and it does not -- so the states it saw
    // were normalized, which is exactly what this key says.
    //
    // Feeding raw states instead makes state 48 alone 25.6x (video) / 29.7x
    // (audio) heavier than state 0, i.e. 8.9% of the total contribution against
    // the 1.6% the weights ask for, and buries the early and middle layers
    // where the prompt's semantics live. See conditioning-investigation.md.
    int   text_encoder_norm_type;
};

// `text_encoder_norm_type` in the DiT config's transformer section. The
// normalization is parameter-free -- there is no norm tensor anywhere in the
// encoder GGUF (its complete tensor list is embed_tokens, the 48 blocks,
// model.norm and the two aggregate projections), which is what makes NONE and
// PER_TOKEN_RMS the only two readings that need to exist.
enum ltx2_text_encoder_norm {
    // No normalization: the raw hidden states are stacked. Reachable only from
    // a checkpoint whose config says so; NOT a fallback for a missing key.
    LTX2_TEXT_ENC_NORM_NONE = 0,

    // Each captured hidden state is RMS-normalized per token over the hidden
    // axis before the 49-state stack, so every state enters the aggregate
    // projection at unit RMS.
    LTX2_TEXT_ENC_NORM_PER_TOKEN_RMS = 1,
};

// Parse the `transformer` section of a `config` KV string.
//
// Returns false and writes a message naming the FIRST missing or unusable key
// into `err` (which may be null). Every field above is required: a key that is
// absent is a divergent conversion, not a default to invent.
bool ltx2_config_parse(const char * json, struct ltx2_config * out, char * err, int err_cap);

// ---------------------------------------------------------------------------
// The `scheduler` section of the same `config` KV.
//
// WHY THIS IS READ AND NOT HARDCODED. Two LTX-2.5 checkpoints ship: the
// DISTILLED one (what is on this box) and the DEV one. They share the
// AVTransformer3DModel architecture EXACTLY -- same layer count, same widths,
// same tensor names -- and differ in how the sampler walks from t=1 to t=0.
// Hardcoding the distilled values would therefore produce quietly wrong output
// for a dev checkpoint with nothing anywhere to flag it: every shape matches,
// every tensor is claimed, every conformance check this tree makes stays green.
//
// WHAT THE DISTILLED CHECKPOINT ACTUALLY CARRIES, verbatim and complete:
//
//   { "_class_name": "RectifiedFlowScheduler", "_diffusers_version": "0.25.1",
//     "num_train_timesteps": 1000, "shifting": null, "base_resolution": null,
//     "sampler": "LinearQuadratic" }
//
// THERE IS NO DEFAULT STEP COUNT IN IT. Six keys, and none of them is a step
// count; `num_train_timesteps` is the training discretisation, not an inference
// step budget, and reading it as one would ask for a thousand denoise passes.
// `default_steps` below is therefore -1 ("not carried") for this checkpoint and
// the caller must supply one -- stated as a field rather than papered over with
// an invented number, because a hardcoded step count is exactly the divergence
// this struct exists to prevent.
// ---------------------------------------------------------------------------

// The sigma schedule named by `sampler`.
//
// LINEAR_QUADRATIC is LTX's own: sigma spacing is uniform over the first half
// of the steps and quadratic over the second, so the run spends most of its
// budget where the signal is. UNIFORM is the plain rectified-flow spacing and
// is the other value upstream's sampler field takes.
enum ltx2_sigma_sampler {
    LTX2_SIGMA_LINEAR_QUADRATIC = 0,
    LTX2_SIGMA_UNIFORM          = 1,
};

struct ltx2_scheduler_config {
    char class_name[64];          // `_class_name`
    int  num_train_timesteps;     // `num_train_timesteps`
    enum ltx2_sigma_sampler sampler;  // `sampler`

    // `shifting` and `base_resolution` are both JSON null in the distilled
    // checkpoint. Non-null means resolution-dependent sigma shifting, which
    // nothing here implements -- so a checkpoint that sets them is a NAMED
    // refusal at load, not a silently ignored key. `has_*` distinguishes
    // "absent/null" from "present and zero".
    int   has_shifting;
    char  shifting[32];
    int   has_base_resolution;
    float base_resolution;

    // -1 when the checkpoint carries no inference step count, which is the case
    // for every LTX-2.5 config seen so far. See the note above.
    int default_steps;
};

// Parse the `scheduler` section. Returns false and names the first missing or
// unusable key in `err` (which may be null). Every key the struct has a field
// for is REQUIRED except default_steps, which is optional by construction.
//
// An unrecognised `_class_name` or `sampler` is a failure naming the value
// read, not a fallback: the alternative is running a different integrator than
// the checkpoint asks for, which produces plausible video.
bool ltx2_scheduler_config_parse(const char * json, struct ltx2_scheduler_config * out,
                                 char * err, int err_cap);

// The parsed scheduler section of the loaded DiT. Never null for a loaded ctx.
const struct ltx2_scheduler_config * ltx2_scheduler_config_of(const struct ltx2_ctx * ctx);

// THE REFERENCE STEP COUNT FOR A DISTILLED CHECKPOINT, and why it is 8.
//
// The `scheduler` block above carries no step count, so this was for a long
// time taken from LTX-Video v1's 40. That is the WRONG PIPELINE: LTX-2 lives in
// diffusers' `pipelines/ltx2/`, and its scheduler is a
// FlowMatchEulerDiscreteScheduler built by `scripts/convert_ltx2_to_diffusers.py`
// with a branch on the checkpoint name:
//
//     is_distilled_ckpt = "distilled" in args.combined_filename
//     if is_distilled_ckpt:
//         # Disable dynamic shifting and terminal shift so that distilled
//         # sigmas are used as-is
//         scheduler = FlowMatchEulerDiscreteScheduler(
//             use_dynamic_shifting=False, shift_terminal=None, ...)
//     else:
//         scheduler = FlowMatchEulerDiscreteScheduler(
//             use_dynamic_shifting=True,  shift_terminal=0.1, ...)
//
// With `use_dynamic_shifting=False`, `shift` at its default 1.0 and
// `shift_terminal=None`, `set_timesteps` leaves the supplied sigmas untouched
// (`shift*s/(1+(shift-1)*s)` is the identity at shift=1) and appends a terminal
// 0. So for a DISTILLED checkpoint the schedule is a FIXED LIST OF EIGHT, used
// verbatim -- `DISTILLED_SIGMA_VALUES` (`pipelines/ltx2/utils.py:26`), which
// `pipeline_ltx2_hdr_lora.py:110-116` documents as the usage together with
// `num_inference_steps=8`, and which the official ComfyUI LTX-2.5 template
// spells out in a `ManualSigmas` node as
// "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0".
// The resolution-dependent `mu = calculate_shift(seq_len, 1024, 4096, 0.95,
// 2.05)` the pipeline computes reaches `time_shift` only on the DEV branch.
//
// `ltx2_sigma_schedule` at n_steps = 8 reproduces that list EXACTLY (checked
// element by element in test-ltx2's test_distilled_sigma_identity, max abs
// difference 0 in float). At any other n_steps it is an EXTRAPOLATION of LTX's
// linear_quadratic formula that no reference configuration asks for: at 40 it
// spends its first 20 steps inside sigma [0.975, 1.0], where the reference is
// through 0.956 by step 5.
#define LTX2_DISTILLED_NUM_INFERENCE_STEPS 8

// ---------------------------------------------------------------------------
// Long renders: segment size and overlap
// ---------------------------------------------------------------------------
//
// The DiT attends over the WHOLE clip at once and its cost is O(S^2) in the
// token count. At 768x512 a 5-second clip is ~5.8k video tokens; 60 seconds is
// ~69k and 120 seconds ~138k, so a single pass over a long clip is not slow,
// it is impossible. Long clips are therefore generated as SEGMENTS and joined.
//
// THE JOIN IS IN LATENT SPACE, NOT PIXEL SPACE. Segment latents are
// concatenated and the whole thing is decoded ONCE (tiled -- see
// ltx2_vae_set_temporal_tiling). Two things follow that are worth being
// explicit about, because the obvious design of "decode each segment, crossfade
// the frames" has neither:
//   * there is no pixel seam to blend at a segment join at all. The VAE's
//     temporal convolutions run straight across it, so the join is smoothed by
//     the decoder itself rather than by a cross-fade someone has to tune;
//   * the audio joins the same way and at the same instants, so video and audio
//     cannot drift apart at a boundary.
//
// 121 frames (16 latent frames, 5.04 s) is this project's fleet-verified
// single-pass render, so it is the segment size: a long render is a sequence of
// exactly the generation that was verified, not a new size that was not.
#define LTX2_LONG_SEGMENT_FRAMES 121

// How much of each segment is CONDITIONING rather than new content, expressed
// on the same 1+8k grid as the frame count so it divides cleanly: 32 here means
// FOUR LATENT FRAMES, and each segment then advances (121-1)/8+1 - 4 = 12.
//
// The pinned head is 4 latent frames, which is 8*(4-1)+1 = 25 OUTPUT frames
// (1.04 s), not 32 -- latent frame 0 decodes to one frame and each later one to
// eight. The 32 is a divisor, not a span, and the log prints the real span.
//
// WHY 32 AND NOT SOME OTHER NUMBER. The advance -- (121-1)/8+1 - 4 = 12 latent
// frames -- must be a whole number of AUDIO latent steps, or the audio track
// cannot be concatenated without resampling. A video latent frame is 8/fps =
// 0.3333 s and an audio latent step is hop_length*Ac/sample_rate = 0.04 s, a
// ratio of 25/3: so the advance must be a multiple of 3 latent frames, and 12
// is. ltx2_txt2vid checks this rather than assuming it, because the ratio is
// read from two configs that could change independently.
#define LTX2_LONG_SEGMENT_OVERLAP_FRAMES 32

// Resolve a REQUESTED segment overlap (in latent frames) against the segment
// length, returning the overlap to use. `requested <= 0` means "no request" and
// yields the default. An out-of-range request yields the default too, and fills
// `why` with the reason -- it is never silently clamped, because a clamped
// overlap would change the audio advance and the caller's divisibility check
// would then report a failure the caller did not ask for.
//
// THE UPPER BOUND IS lf_seg/2, NOT lf_seg. This is the invariant the whole
// segment join rests on and it is worth stating: the pinned head is
// `[0, OV)` and the tail handed to the next segment is `[lf_seg - OV, lf_seg)`.
// Those must be DISJOINT, i.e. `OV <= lf_seg - OV`, i.e. `OV <= lf_seg/2` --
// equivalently `OV <= adv`. If they overlap, latent frames that were PINNED in
// this segment (and therefore never denoised) are handed forward as the next
// segment's conditioning, and the frozen region compounds segment over segment.
// At lf_seg = 16 the first bad value is 9: adv = 7, and frames 7 and 8 sit in
// both the head and the tail.
//
// Nothing else catches this. The audio-divisibility check tests the advance, not
// the disjointness, and 9 gives adv = 7 which is not a multiple of 3 -- so it
// would be refused for the WRONG reason and 6 (adv 10, also non-multiple) and
// 10 (adv 6, a clean multiple) would sail through. The bound has to be its own.
//
// `why` may be null. Returns the default overlap on any refusal, never 0.
// WHICH KEYFRAMES A SEGMENT SEES, AND WHERE. Segment `seg` of a long render
// covers absolute latent frames [seg*adv, seg*adv + lf_seg). Of the caller's
// keyframes (absolute latent frames `kf_lf[0..n_kf)`), the frame-0 one is the
// in-place pin of segment 0 only (`*pin_idx`, else -1); every other keyframe
// inside the window becomes a keyframe TOKEN at its SEGMENT-LOCAL pixel frame
// (l == 0 ? 0 : 1 + (l-1)*Tc, the segment being a clip of its own to the
// model). A keyframe in the carried overlap appears in both neighbours, which
// is consistent conditioning, not a fight. Returns the number of tokens written
// to `tail_idx`/`tail_px` (at most `max_tail`). Pure, so it is unit-tested.
int ltx2_segment_keyframe_plan(const int64_t * kf_lf, int n_kf,
                               int seg, int adv, int lf_seg, int temporal_compression,
                               int * pin_idx, int * tail_idx, int * tail_px, int max_tail);

// THE TIMESTEP-0 RANGES ONE SEGMENT STEP PASSES TO ltx2_denoise_step_cond_ranges.
// `n_cond_head` is the conditioned head the host holds clean at every step: the
// carried OV latents of a continuation segment, the one image frame of an
// img2vid segment 0, or 0 when nothing is held (RePaint pin mode re-noises the
// head, so it is NOT a timestep-0 range). `pin_lf` are the in-place keyframe
// pins. Returns sorted, merged [f0, f1) latent-frame ranges, at most
// `max_ranges`. The head MUST be included whenever keyframe/reference tokens
// switch the step onto the ranges form, or the model is told clean latents are
// noisy and the first free latent after them blows out. Pure, so unit-tested.
int ltx2_segment_cond_ranges(int64_t n_cond_head, const int64_t * pin_lf, int n_pins,
                             int64_t * f0, int64_t * f1, int max_ranges);

int ltx2_long_segment_overlap(int requested, int lf_seg, int temporal_compression,
                              char * why, int why_cap);

// The largest clip a single request will attempt, in frames. 120 s at 24 fps is
// 2881 frames; this is that, rounded to the 1+8k grid. It exists so a request
// cannot occupy a host for an unbounded time without saying so: at the measured
// ~16 min per 121-frame segment, 2881 frames is roughly 6.5 hours of wall time
// on one Vulkan host, and a caller who wants that should have to ask for it
// explicitly rather than reach it by typing an extra digit.
#define LTX2_MAX_RENDER_FRAMES 2881

// The reference list itself, for callers that want to compare rather than
// re-derive. Writes 9 values (8 sigmas plus the terminal 0) and returns the
// number written, or -1 if `cap` is smaller than that.
int ltx2_distilled_sigmas(float * out, int cap);

// Write the sigma schedule for `n_steps` denoise steps: n_steps+1 values,
// out[0] == 1.0 (pure noise) descending to out[n_steps] == 0.0 (clean).
//
// Returns the number written, or -1 on bad arguments or a cap that is too
// small. A caller integrates x <- x - (sigma[i] - sigma[i+1]) * v_hat, which is
// the Euler step for a velocity-prediction flow model.
int ltx2_sigma_schedule(const struct ltx2_scheduler_config * s, int n_steps,
                        float * out, int cap);

// WHICH OF THE FIVE a2v slices is which. SETTLED IN TASK 7F ROUND 2; the note
// below on why it looked unsettleable is kept because the reasoning was the
// trap, not the conclusion.
//
// It looked open because all five slices of `scale_shift_table_a2v_ca_*` have
// mean ~0, so the fingerprint that settles the [dim,9] and [dim,2] tables is
// absent -- from THAT TENSOR. The reason it is absent is that the per-block
// table is UNTRAINED here (PixArt init scale, rms 0.013-0.099, every block,
// both streams). Looking for the signature in a tensor the model does not use
// was the mistake; it is in the adaLN linear output, where the whole modulation
// actually comes from, and there it is unambiguous.
//
// ONE thing IS pinned by the checkpoint and is not a guess: the five split
// 4 + 1 across two adaLN heads (`av_ca_*_scale_shift_adaln_single` is 4*dim
// wide, `av_ca_*_gate_adaln_single` is 1*dim), and the 4-wide head's output can
// only line up with four CONTIGUOUS slices. So slice 4 is the gate and slices
// 0..3 are the two (shift, scale) pairs. What is open is only which pair is the
// query side and whether shift precedes scale within a pair.
//
// NO LONGER OPEN -- see the note on LTX2_A2V_Q_SCALE_SHIFT_THEN_KV below, which
// is the ltx2_ctx default. Three of the eight conceivable assignments are
// enumerated here; the two not covered would have the scale/shift order differ
// BETWEEN the q and kv pairs, which the weight fingerprint argues against and
// which has not been measured.
//
// This is a single named constant precisely so the end-to-end gate at Task 9/10
// can flip it without touching the block builder.
enum ltx2_a2v_slice_order {
    // 0=q.shift 1=q.scale 2=kv.shift 3=kv.scale 4=gate
    // (the ORIGINAL assumption; disproved in task 7f round 2)
    LTX2_A2V_Q_SHIFT_SCALE_THEN_KV = 0,
    // 0=kv.shift 1=kv.scale 2=q.shift 3=q.scale 4=gate
    LTX2_A2V_KV_SHIFT_SCALE_THEN_Q = 1,
    // 0=q.scale 1=q.shift 2=kv.scale 3=kv.shift 4=gate
    // THE ltx2_ctx DEFAULT. Settled in task 7f round 2 by the weights: the
    // per-block [dim,5] tables are all at PixArt init scale (untrained), so the
    // modulation is entirely the adaLN linear output, whose four slots measure
    // rms 6.12 / 1.07 / 11.07 / 0.80 -- large, small, large, small, i.e.
    // alternating (scale, shift) pairs. Same fingerprint as the [dim,9] table
    // task 7e settled, where the shifts are the small columns. Corroborated
    // independently on the v2a head and by the ranking.
    LTX2_A2V_Q_SCALE_SHIFT_THEN_KV = 2,
};

// ---------------------------------------------------------------------------
// The text encoder: Gemma-4 tower config
//
// Task 3's converter dropped the source safetensors' __metadata__["gemma_config"],
// which stranded the encoder forward pass (Task 7d): the checkpoint is a
// Gemma-3-style 5:1 sliding/global interleave -- two head geometries, two RoPE
// schedules, and V==K on the "full_attention" layers (which is why exactly 8
// of 48 layers carry no v_proj tensor at all) -- none of it recoverable from
// tensor shapes alone. Task 7b's converter carries it through as `ltx2.encoder.*`
// GGUF KV (see convert_ltx2_to_gguf.py's CONTRACT comment for the exact
// keys/types); this struct and ltx2_encoder_config_parse are the C++ side of
// that same contract. As with ltx2_config, nothing here invents a default: a
// key the loader needs and cannot find is a hard, named failure.
// ---------------------------------------------------------------------------

#define LTX2_ENCODER_MAX_LAYERS 64

struct ltx2_encoder_config {
    int   block_count;
    int   hidden_size;
    int   intermediate_size;
    int   vocab_size;
    int   num_attention_heads;
    int   head_dim;                     // sliding-layer (per-head) dim
    int   global_head_dim;              // full_attention-layer (per-head) dim
    int   num_key_value_heads;          // sliding-layer KV heads
    int   num_global_key_value_heads;   // full_attention-layer KV heads
    int   num_kv_shared_layers;
    int   sliding_window;
    float rms_norm_eps;
    int   attention_k_eq_v;             // bool as 0/1: V := K on full_attention layers

    float rope_theta_sliding;
    float rope_theta_full;
    float rope_partial_rotary_factor_sliding;
    float rope_partial_rotary_factor_full;

    // layer_is_full_attention[i] == 1 -> block i is "full_attention" (global):
    // global_head_dim / num_global_key_value_heads geometry, V := K, and the
    // checkpoint carries NO v_proj tensor for that block.
    // == 0 -> "sliding_attention": head_dim / num_key_value_heads geometry,
    // sliding-window masking at `sliding_window`, and the block DOES carry v_proj.
    int layer_is_full_attention[LTX2_ENCODER_MAX_LAYERS];
};

// Parse the `ltx2.encoder.*` KV out of an already-opened encoder GGUF context.
// Returns false and writes the first missing/malformed key's name into `err`
// (which may be null). `block_count` must not exceed LTX2_ENCODER_MAX_LAYERS.
//
// A NONZERO num_kv_shared_layers is a hard, named failure. Gemma's KV-sharing
// makes the last N layers read another layer's K/V cache instead of projecting
// their own, and no such logic exists anywhere in this file. Task 7b left the
// value required-present but unchecked, which made it the one accept-and-ignore
// in an otherwise fail-loudly path: a checkpoint that used the feature would
// have loaded and then silently computed a different model.
bool ltx2_encoder_config_parse(const struct gguf_context * gguf_enc,
                                struct ltx2_encoder_config * out,
                                char * err, int err_cap);

struct ltx2_ctx;

const struct ltx2_encoder_config * ltx2_encoder_config_of(const struct ltx2_ctx * ctx);
int ltx2_n_encoder_tensors(const struct ltx2_ctx * ctx);       // tensors in the encoder file
int ltx2_n_encoder_tensors_used(const struct ltx2_ctx * ctx);  // tensors the loader claimed

// Load the DiT. `encoder_path` may be null, which loads the transformer alone
// (the denoise step does not need the text tower; only ltx2_encode_prompt does).
//
// Returns null on any failure, having printed WHY -- including, for a missing
// tensor, the exact name it looked for. Every tensor in the file must be
// consumed: a conversion that carries a tensor this loader does not know about
// is as much a divergence as one that omits a tensor it needs.
struct ltx2_ctx * ltx2_load(const char * dit_path, const char * encoder_path);
void ltx2_free(struct ltx2_ctx * ctx);

const struct ltx2_config * ltx2_config_of(const struct ltx2_ctx * ctx);

// -- LoRA merge-on-load ----------------------------------------------------
//
// The DiT weight tensors, by name, for an architecture-agnostic adapter merge
// (llama_lora_apply). The names are the checkpoint's own, which is what
// scripts/convert-lora.py --arch ltx25 writes into the adapter GGUF.
//
// MUST BE CALLED BEFORE THE FIRST GENERATION. The merge writes through the
// tensor data pointers, and ltx2_backend_prepare MIGRATES ctx_w onto the device
// once, lazily, at first use -- after which these pointers no longer address
// the weights the forward pass reads, and a merge would be silently discarded.
// ltx2_lora_merge below enforces that; these two are the raw accessors.
//
// `names` and `tensors` must each have room for ltx2_n_weight_tensors entries.
// The name pointers are owned by the context and stay valid until ltx2_free.
int  ltx2_n_weight_tensors(const struct ltx2_ctx * ctx);
void ltx2_get_weight_tensors(const struct ltx2_ctx * ctx,
                             const char ** names, struct ggml_tensor ** tensors);

// Merge a converted LoRA GGUF into the loaded DiT weights, in place.
//
// A PARTIAL MERGE IS A FAILED LOAD, and this returns false for one. Applying
// some pairs and not others leaves weights nobody trained: the adapter cannot
// be un-merged, and an adapter that half-applies produces plausible video
// rather than an error, which is the failure mode that costs the most time to
// notice. The caller is expected to discard the context.
//
// Refuses after the weights have migrated to the device (see above) rather
// than writing into host memory the forward pass has stopped reading.
bool ltx2_lora_merge(struct ltx2_ctx * ctx, const char * lora_path, float scale);

// Attach a LoRA GGUF at runtime without modifying base weights.
// Works on BOTH dense/quantized AND LittleBit 1-bit DiT checkpoints, and may be
// called before or after GPU backend preparation; call ltx2_lora_detach to swap
// or remove the adapter without reloading the model.
bool ltx2_lora_attach(struct ltx2_ctx * ctx, const char * lora_path, float scale);
void ltx2_lora_detach(struct ltx2_ctx * ctx);
bool ltx2_lora_is_attached(const struct ltx2_ctx * ctx);

// LittleBit 1-bit DiT inspection.
bool ltx2_is_littlebit(const struct ltx2_ctx * ctx);
int  ltx2_littlebit_n_linears(const struct ltx2_ctx * ctx);
int  ltx2_littlebit_act_bits(const struct ltx2_ctx * ctx);

// Training graph builders & accessors (used by src/llama-ltx2-train.h).
const struct ltx2_block_weights * ltx2_blocks_of(const struct ltx2_ctx * ctx, int * n_blocks);
struct ggml_context * ltx2_dit_weight_ctx(struct ltx2_ctx * ctx);
struct gguf_context * ltx2_dit_gguf(struct ltx2_ctx * ctx);

// Build the exact LTX-2.5 AVTransformer3DModel forward pass into `ctx` (with
// RoPE & sinusoidal timestep tables in data-backed `aux`). When `blocks_override`
// is non-null, those block weights (e.g. carrying trainable LoRA or LittleBit QAT
// custom linear hooks) are used in place of `m->blocks`. `out_vid_taps` /
// `out_aud_taps`, if non-null, receive the post-block hidden states [num_layers].
bool ltx2_build_dit_step_graph(
    struct ltx2_ctx * m,
    struct ggml_context * ctx,
    struct ggml_context * aux,
    struct ggml_tensor * vid_latent,
    struct ggml_tensor * aud_latent,
    struct ggml_tensor * cond_video,
    struct ggml_tensor * cond_audio,
    float timestep,
    int n_cond_latent_frames,
    const struct ltx2_block_weights * blocks_override,
    bool use_flash_attn,
    struct ggml_tensor ** out_vid,
    struct ggml_tensor ** out_aud,
    struct ggml_tensor ** out_vid_taps,
    struct ggml_tensor ** out_aud_taps);

// Whether a LoRA has been merged into this context, and which file it was.
// The path is empty when none has. This is identity, not decoration: merged
// weights are indistinguishable from base weights by inspection, so a server
// that swaps adapters has no other way to know what it is holding.
// ── MSR: the reference slot embedding ──────────────────────────────────────
//
// Read the five msr.* tensors out of an already-merged adapter GGUF and keep
// them. Returns false, without complaint, for an adapter that is not an MSR
// one (no lora.msr key); returns false WITH a reason for one that claims to be
// and is not usable.
//
// Carried rather than merged because there is no base weight to add them to:
// the slot embedding is a new input to the forward pass, not a delta on an
// existing projection. Call AFTER ltx2_lora_merge, on the same file.
bool ltx2_msr_load(struct ltx2_ctx * ctx, const char * lora_path);

// Whether the GGUF at `path` declares itself an MSR adapter (`lora.msr` true).
// Metadata only; no tensor data is read. The loader uses it to refuse to fold
// an MSR adapter into a DiT that already embeds MSR: a pre-merged export has
// the adapter's deltas in its weights, so merging the same adapter again
// doubles them.
bool ltx2_lora_declares_msr(const char * path);

// Whether this context can take reference images. False on a model loaded
// without an MSR adapter, which is a refusal rather than a silent no-op: a
// render that ignored the references it was handed looks like a render.
bool ltx2_msr_available(const struct ltx2_ctx * ctx);

// The slot embedding for reference `slot_index` (ZERO-based; the arithmetic
// uses slot_index + 1 internally, which is the plugin's one-based slot_id).
// `out` must hold ltx2_msr_embedding_dim floats. Added to the reference's
// latent across CHANNELS, broadcast over frames and space.
bool ltx2_msr_slot_embedding(const struct ltx2_ctx * ctx, int slot_index, float * out);
int  ltx2_msr_embedding_dim(const struct ltx2_ctx * ctx);

const char * ltx2_lora_path_of(const struct ltx2_ctx * ctx);
float        ltx2_lora_scale_of(const struct ltx2_ctx * ctx);


int ltx2_n_tensors(const struct ltx2_ctx * ctx);        // tensors in the DiT file
int ltx2_n_tensors_used(const struct ltx2_ctx * ctx);   // tensors the loader claimed

// Knobs the open questions hang off. Set before ltx2_denoise_step.
// Both REFUSE an out-of-range value (returning false and naming it) rather than
// storing it. That is not symmetry for its own sake: the a2v consuming switch in
// ltx2_build_a2v_modulation has `default: break;`, so an unknown value would
// leave the slice indices at the ZERO value -- LTX2_A2V_Q_SHIFT_SCALE_THEN_KV,
// the layout task 7f round 1 disproved. Silently installing a falsified layout
// is strictly worse than ignoring the call, and a sweep that did it would report
// the same arrangement twice under two different names.
bool ltx2_set_gate_placement(struct ltx2_ctx * ctx, enum ltx2_gate_placement p);
bool ltx2_set_a2v_slice_order(struct ltx2_ctx * ctx, enum ltx2_a2v_slice_order o);

// The two binaries that used to need a SOURCE EDIT to change, and therefore
// could not be swept at all. Both reach every attention module in the
// transformer AND in both connectors, so a sweep moves the whole model over
// rather than half of it.
//
//   qk_norm_mode  : see enum ltx2_qk_norm_mode.
//   rope_pairing  : see enum ltx2_rope_pairing. This stamps the tables the
//                   denoise step and the connectors build; it does NOT reach
//                   tables a caller builds by hand with ltx2_build_*_rope,
//                   which carry their own `pairing` field.
//
// Both return false, naming the value, on an out-of-range argument rather than
// falling through to the zero value -- an invalid setting that silently became
// the default would make a sweep report the default twice.
bool ltx2_set_qk_norm_mode(struct ltx2_ctx * ctx, enum ltx2_qk_norm_mode m);
int  ltx2_qk_norm_mode_of(const struct ltx2_ctx * ctx);
// The two knobs whose defaults task 7f changed. A ranking harness must read
// them rather than keep its own copy -- see tests/ltx2-denoise-correlation.cpp.
int  ltx2_gate_placement_of(const struct ltx2_ctx * ctx);

// DOES EVERY COPY OF EVERY PROPAGATED KNOB AGREE WITH THE CONTEXT?
//
// Several knobs are stored BOTH on ltx2_ctx and on each module that consumes
// them (per-attention `gate_placement` / `qk_norm_mode`, per-connector
// `rope_pairing`), because the builders take weights structs and not the ctx.
// Every such field is a chance for the two to drift, and drift is silent: the
// model runs, and only a caller that happened to invoke the right setter gets a
// coherent one. Task 7f round 2 shipped exactly that -- ltx2_load left the
// connectors on INTERLEAVED while the DiT ran the SPLIT_HALF default -- and it
// was invisible to the whole harness, because the harness calls every setter.
//
// This is the check that turns the next instance into a test failure. Returns
// true when they all agree; on false, writes a human-readable description of
// the first disagreement into `err` (which may be null).
//
// It only knows about the knobs listed in its implementation: adding a
// propagated knob means adding it here, and that is the point -- the list is in
// one place and a test asserts it after a bare ltx2_load().
bool ltx2_knobs_are_coherent(const struct ltx2_ctx * ctx, char * err, int err_cap);
int  ltx2_a2v_slice_order_of(const struct ltx2_ctx * ctx);
bool ltx2_set_rope_pairing(struct ltx2_ctx * ctx, enum ltx2_rope_pairing p);
int  ltx2_rope_pairing_of(const struct ltx2_ctx * ctx);
void ltx2_set_flash_attn(struct ltx2_ctx * ctx, bool on);
void ltx2_set_n_threads(struct ltx2_ctx * ctx, int n);

// Run the transformer once and REPLACE the latents with the model's output.
//
//   vid_latent : [in_channels, width, height, frames]  F32, contiguous
//   aud_latent : [audio_out_channels, n_audio_positions] F32, contiguous
//   timestep   : the flow-matching time in [0, 1] (scaled internally by
//                `timestep_scale_multiplier` from the config).
//
// `cond_video` / `cond_audio` are the connector outputs -- [cross_attention_dim,
// connector_max_sequence_length] and [audio_cross_attention_dim, ditto], or null for the
// unconditional branch, which skips the text cross-attentions.
//
// NOT a scheduler step: this writes back the network's velocity prediction for
// `timestep`, and integrating it is Task 9's job. The name is the one fixed by
// the task contract.
bool ltx2_denoise_step_full(
    struct ltx2_ctx * ctx,
    struct ggml_tensor * vid_latent,
    struct ggml_tensor * aud_latent,
    struct ggml_tensor * cond_video,
    struct ggml_tensor * cond_audio,
    float timestep);

// Same, with the reference's per-token conditioning timestep switched on for
// the first `n_cond_latent_frames` VIDEO latent frames.
//
// Those frames' tokens are modulated as if their timestep were 0 -- "you are
// already clean" -- while the rest are modulated at `timestep`, which is what
// `timestep.unsqueeze(-1) * (1 - conditioning_mask)` means (see the block
// comment on ltx2_modulation::n_cond_tokens). The CALLER is responsible for
// putting the known latent in those frames and keeping it there; this call only
// tells the model which tokens to believe.
//
// The audio stream is NOT split, matching the reference's `audio_timestep`.
//
// `n_cond_latent_frames <= 0` is exactly ltx2_denoise_step_full, node for node.
bool ltx2_denoise_step_cond(
    struct ltx2_ctx * ctx,
    struct ggml_tensor * vid_latent,
    struct ggml_tensor * aud_latent,
    struct ggml_tensor * cond_video,
    struct ggml_tensor * cond_audio,
    float timestep,
    int n_cond_latent_frames);

// Keyframe form: `lat_f0/lat_f1` are up to `n_ranges` (max 4) sorted, disjoint
// LATENT-FRAME ranges [f0, f1) held clean at timestep 0 -- a prefix, an
// internal slab, and/or a suffix (start/middle/end keyframes). n_ranges == 0
// with the triple null is exactly ltx2_denoise_step_cond with no conditioning.
bool ltx2_denoise_step_cond_ranges(
    struct ltx2_ctx * m,
    struct ggml_tensor * vid_latent,
    struct ggml_tensor * aud_latent,
    struct ggml_tensor * cond_video,
    struct ggml_tensor * cond_audio,
    float timestep,
    const int64_t * lat_f0,
    const int64_t * lat_f1,
    int n_ranges,
    // ── Appended keyframe tokens (the checkpoint's TRAINED mechanism) ──────
    // The LAST `n_kf` latent frames of `vid_latent` are single-pixel-frame
    // KEYFRAME tokens, not clip frames: they get keyframes_abs_pos_embedding
    // added after patchify (transformer_ltx2.py:1199 -- it "marks single-
    // pixel-frame keyframe tokens"), RoPE coordinates spanning exactly
    // [kf_pixel_frames[i], +1) pixel frames, and timestep 0 via an automatic
    // suffix range. The velocity written back for them is meaningless; the
    // caller uses only the generated head. n_kf == 0 is the previous
    // behaviour byte for byte.
    const int * kf_pixel_frames,
    int n_kf);

// Run the two embeddings connectors over the aggregate-projected conditioning.
// `out_video` / `out_audio` must be [dim, connector_max_sequence_length] F32 and
// data-backed; either pair may be null to skip that modality.
//
// THE SECOND DIMENSION IS THE PADDED TEXT LENGTH (1024), NOT THE REGISTER COUNT
// (128). It was the register count until the connector was checked against
// diffusers 0.40's `LTX2ConnectorTransformer1d`; see the block comment on
// ltx2_build_connector. A caller still sizing these at 128 gets a loud refusal
// from the size check in ltx2_run_one_connector, not a truncated conditioning.
bool ltx2_run_connectors(
    struct ltx2_ctx * ctx,
    struct ggml_tensor * cond_video,
    struct ggml_tensor * cond_audio,
    struct ggml_tensor * out_video,
    struct ggml_tensor * out_audio);

// Contract-mandated shorthand: no text conditioning, integer timestep index
// interpreted against `num_train_timesteps` = 1000.
bool ltx2_denoise_step(
    struct ltx2_ctx * ctx,
    struct ggml_tensor * vid_latent,
    struct ggml_tensor * aud_latent,
    int timestep);

// ---------------------------------------------------------------------------
// The text encoder: the Gemma-4-12B tower forward, all-layer capture, and the
// two aggregate projections. Implemented in llama-ltx2-encoder.cpp.
//
// WHY THE CONDITIONING IS UNUSUAL. LTX-2.5 does not condition on the final
// hidden state. `text_embedding_projection.video_aggregate_embed.weight` is
// [4096, 188160] and 188160 == 49 * 3840, i.e. a learned aggregate over ALL 49
// hidden states of a 48-layer tower. The forward therefore has to expose every
// layer's output, not just the last.
//
// STACKING ORDER -- see ltx2_encoder_stack_states below for the layout, and the
// task-7d report for the measurement that settled it.
// ---------------------------------------------------------------------------

// The 49 hidden states this tower captures, in the order the aggregate
// projection consumes them. Named so the ordering is a decision with a place to
// be documented rather than a loop index somewhere in the forward.
//
//   states[0]      = the scaled embedding output (embed_tokens[id] * sqrt(hidden))
//   states[i]      = the output of block i-1,  for i in 1..block_count-1
//   states[bc]     = model.norm(output of block block_count-1)
//
// That is exactly HuggingFace's `output_hidden_states=True` tuple: the loop
// appends BEFORE each block and the post-`model.norm` state after it, which is
// what makes 48 blocks yield 49 states and what makes `model.norm.weight`
// load-bearing here at all.
#define LTX2_ENCODER_N_AGGREGATE_STATES(block_count) ((block_count) + 1)

// Flatten `n_states` hidden states, each [hidden, seq], into the aggregate
// projection's input, [hidden * n_states, seq].
//
// LAYOUT: the STATE index varies FASTEST.
//
//     out[h * n_states + l, t] == states[l][h, t]
//
// This is not a convention pulled from the air, and it is not what a naive
// concat would produce (that gives out[l*hidden + h], the block-major layout).
// It was measured off the real aggregate weights, both video and audio
// independently: reshaping [4096, 188160] as [4096, 3840, 49] -- state fastest
// -- gives a per-state weight-norm profile with structure (a pronounced outlier
// at state 0, a smooth decline to the smallest value at state 48), while
// reshaping it as [4096, 49, 3840] -- block-major -- gives 49 numbers that are
// flat to within measurement noise (16.0..16.3). A trained projection cannot be
// indifferent to which of 49 depths a feature came from, so the flat grouping is
// the wrong one. The audio weight reproduces the same split independently.
//
// WHICH END THE EMBEDDING IS AT is a separate question, and the evidence that
// settles it is TRANSITION ALIGNMENT, not magnitude. (Magnitude cannot: with
// layer_scalar[0] = 0.053 block 0 is nearly an identity, so the embedding and
// block 0's output are the same order of magnitude and "state 0 is the
// smallest" fails to single either one out.)
//
// Take the mean cosine similarity between the weight columns of state l and
// state l+1 -- how much the projection treats two adjacent states alike -- and
// detrend it. Its two outliers sit at transitions 11 and 47 in BOTH the video
// and the audio weight, and layer_scalar's two dips are at blocks 11 (0.0045)
// and 47 (0.0498): a block that barely moves the residual stream leaves two
// nearly identical states behind, and a block that moves it hard does not.
// Under state[l] = out_of_block(l-1) -- embedding first -- transition l IS
// block l and both outliers land exactly. Correlation of transition cosine
// against layer_scalar is 0.638 (video) / 0.665 (audio).
//
// The alternative worth naming, because it is also exactly 49 states, is
// capture AFTER each block plus the final norm: (out_0, ..., out_47,
// norm(out_47)). It is REJECTED, not unconsidered. It maps transition l to
// block l+1, which predicts an anomaly at transition 10 -- where the real
// series has a local MAXIMUM (0.175 video / 0.260 audio) -- and it cannot
// explain the deepest outlier at all, since its transition 47 is
// out_47 -> norm(out_47) and no block acts there. Its correlation is
// 0.499 / 0.504, against 0.638 / 0.665.
//
// The remaining reason to prefer embedding-first is that it is exactly
// HuggingFace's `output_hidden_states=True` tuple, which is what any
// implementation that said "stack all hidden states" produced.
//
// Returns null on bad arguments (no states, mismatched shapes).
struct ggml_tensor * ltx2_encoder_stack_states(
    struct ggml_context * ctx,
    struct ggml_tensor * const * states,
    int n_states);

// The per-layer geometry the tower's forward actually uses.
//
// The two geometries are not a detail: the eight `full_attention` blocks run
// 16 query heads x 512 with ONE KV head and no v_proj at all, while the forty
// `sliding_attention` blocks run 16 x 256 with 8 KV heads and a real v_proj.
// A forward that treated all 48 alike would not even build (q_proj's output
// width differs), but it would be perfectly possible to get the RoPE schedule
// or the window uniformly wrong, so both the forward and the tests read the
// geometry from HERE and nowhere else.
struct ltx2_encoder_layer_geometry {
    int   is_full_attention;  // 1 -> "full_attention" (global), 0 -> sliding
    int   n_heads;            // query heads (same for both geometries)
    int   head_dim;           // 512 full / 256 sliding
    int   n_kv_heads;         // 1 full / 8 sliding
    int   rot_dim;            // head_dim * partial_rotary_factor: 128 full / 256 sliding
    float rope_theta;         // 1e6 full / 1e4 sliding
    int   v_is_k;             // 1 -> V := K (attention_k_eq_v, full layers only)
    int   window;             // 0 -> plain causal; >0 -> causal AND j > i - window
};

// Returns false if `layer` is out of range or the config is unusable.
bool ltx2_encoder_layer_geometry_of(const struct ltx2_encoder_config * cfg,
                                     int layer,
                                     struct ltx2_encoder_layer_geometry * out);

// WHAT `layer_scalar` MULTIPLIES. SETTLED 2026-08-25 AGAINST THE REFERENCE.
//
// transformers 5.15's `Gemma4UnifiedTextDecoderLayer.forward` ends with
// `hidden_states *= self.layer_scalar` AFTER both residual adds, so the scalar
// damps the BLOCK'S WHOLE OUTPUT once per block, not either delta. That is
// LTX2_ENC_LAYER_SCALAR_BLOCK_OUTPUT and it is the default. The four readings
// below were the offline hypothesis space and are now REFUTED; they are kept
// only because the sweep harness and its distinctness test are built on them.
//
// Every one of the 48 blocks carries a scalar tensor `model.layers.N.layer_scalar`
// with no counterpart in any Gemma variant this tree or transformers 4.57 can
// see (Gemma-3 has no such tensor; Gemma-3n's per-layer scales are [hidden]
// vectors, not scalars). The values are all in (0, 1): 0.053 at block 0,
// climbing to ~0.9 by block 42, with two sharp dips (block 11 = 0.0045, block 47
// = 0.0498). That profile reads like a learned residual gate, which is why
// BOTH_RESIDUALS is the default -- but nothing available offline proves it.
//
// THE HYPOTHESIS SPACE, deliberately complete rather than convenient. A switch
// that cannot express the right answer is worse than no switch, because a sweep
// over it reports a winner either way. Two shapes of hypothesis exist:
// the scalar damps the DELTA a sub-block contributes, or it damps the STREAM
// the delta is added to. Within the first, it may apply to one sub-block or
// both -- and there is no reason the attention side should be privileged over
// the feed-forward side, so both single-sided forms are here.
//
// IGNORED is NOT a peer hypothesis: values spanning 0.0045 to 0.92 cannot be a
// no-op, and a checkpoint does not carry 48 tensors it never reads. It is the
// SWEEP CONTROL -- the number every real mode has to beat -- and it is last so
// nothing reads it as the fallback.
enum ltx2_encoder_layer_scalar_mode {
    LTX2_ENC_LAYER_SCALAR_BOTH_RESIDUALS = 0,  // h += s*attn ; h += s*mlp    REFUTED
    LTX2_ENC_LAYER_SCALAR_ATTN_ONLY      = 1,  // h += s*attn ; h += mlp      REFUTED
    LTX2_ENC_LAYER_SCALAR_MLP_ONLY       = 2,  // h += attn   ; h += s*mlp    REFUTED
    LTX2_ENC_LAYER_SCALAR_RESIDUAL_STREAM= 3,  // h = s*h + attn ; h = s*h + mlp  REFUTED
    LTX2_ENC_LAYER_SCALAR_IGNORED        = 4,  // SWEEP CONTROL, not a hypothesis
    LTX2_ENC_LAYER_SCALAR_BLOCK_OUTPUT   = 5,  // h = s*((h + attn) + mlp)   REFERENCE (default)
    LTX2_ENC_LAYER_SCALAR_COUNT          = 6,
};

// Returns false, naming the value, if `m` is not one of the above. An
// out-of-range mode used to land on whatever the switch's fallthrough was,
// which is the accept-and-ignore pattern this file refuses everywhere else.
bool ltx2_set_encoder_layer_scalar_mode(struct ltx2_ctx * ctx,
                                        enum ltx2_encoder_layer_scalar_mode m);
int  ltx2_encoder_layer_scalar_mode_of(const struct ltx2_ctx * ctx);

// The remaining cheap-to-flip readings. The zero value in every case is now the
// REFERENCE reading, measured against transformers 5.15's
// `models/gemma4_unified/modeling_gemma4_unified.py` (see the encoder-longform
// report), not a Gemma-3 convention guessed at offline.
//
// RESOLVED against the reference on 2026-08-25, so no longer guesses:
//   - the RMSNorm scale is PLAIN `w`, not Gemma-3's `(1 + w)`
//     (`Gemma4UnifiedRMSNorm.forward` multiplies by `self.weight`, and the
//     checkpoint's own norm weights run to 600, which `(1 + w)` cannot mean).
//     ONE_PLUS_W_RMS_NORM keeps the refuted reading selectable.
//   - `rope_type: "proportional"` on the full_attention blocks: 64 frequencies
//     with the exponent taken over the FULL head_dim (512), pairing channel j
//     with j + 256, the other 192 pairs left unrotated. Implemented, not a flag.
//   - the attention scale is 1.0, not 1/sqrt(head_dim)
//     (`Gemma4UnifiedTextAttention.__init__`: `self.scaling = 1.0`).
//   - V carries a scale-free RMSNorm (`v_norm`) that we had omitted entirely.
//
// NOT exposed: block wiring is structural -- the alternative is a different
// graph, not a different constant.
enum ltx2_encoder_variant {
    LTX2_ENC_VARIANT_NONE               = 0,
    LTX2_ENC_VARIANT_ONE_PLUS_W_RMS_NORM= 1 << 0,  // Gemma-3's (1 + w); REFUTED here
    LTX2_ENC_VARIANT_ROPE_INTERLEAVED   = 1 << 1,  // GPT-J pairing instead of NeoX
    LTX2_ENC_VARIANT_BIDIRECTIONAL      = 1 << 2,  // drop the causal mask entirely
    LTX2_ENC_VARIANT_ALL                = 7,
};

// Returns false, naming the flags, if `flags` has a bit outside
// LTX2_ENC_VARIANT_ALL.
bool ltx2_set_encoder_variant(struct ltx2_ctx * ctx, int flags);
int  ltx2_encoder_variant_of(const struct ltx2_ctx * ctx);

// One Gemma block's weights, as claimed from the encoder GGUF.
// `v_proj` is null exactly on the `full_attention` blocks (attention_k_eq_v).
struct ltx2_encoder_layer_weights {
    struct ggml_tensor * q_proj, * k_proj, * v_proj, * o_proj;
    struct ggml_tensor * q_norm, * k_norm;
    struct ggml_tensor * gate_proj, * up_proj, * down_proj;
    struct ggml_tensor * input_layernorm, * post_attention_layernorm;
    struct ggml_tensor * pre_feedforward_layernorm, * post_feedforward_layernorm;
    struct ggml_tensor * layer_scalar;
};

struct ltx2_encoder_weights {
    struct ggml_tensor * embed_tokens;   // [hidden, vocab]
    struct ggml_tensor * final_norm;     // model.norm.weight, [hidden]

    struct ggml_tensor * agg_video_w, * agg_video_b;   // [hidden*49, 4096], [4096]
    struct ggml_tensor * agg_audio_w, * agg_audio_b;   // [hidden*49, 2048], [2048]

    const struct ltx2_encoder_layer_weights * layers;  // block_count entries
    int n_layers;
};

// Null until ltx2_load was given an encoder path.
const struct ltx2_encoder_weights * ltx2_encoder_weights_of(const struct ltx2_ctx * ctx);

// Internal plumbing shared by the two halves of this library
// (llama-ltx2.cpp owns ltx2_ctx; llama-ltx2-encoder.cpp owns the
// tower forward). Declared here only because ltx2_ctx stays opaque and this
// library has no private header of its own -- not part of the model API.
int          ltx2_n_threads_of(const struct ltx2_ctx * ctx);
const char * ltx2_encoder_path_of(const struct ltx2_ctx * ctx);
void **      ltx2_encoder_slot(struct ltx2_ctx * ctx, int which);  // 0 vocab, 1 output ctx

// The Gemma tower's weight context and its accelerator state. The tower forward
// lives in llama-ltx2-encoder.cpp but the weights are loaded and owned
// here, so the offload has to reach across the same seam the slots do.
// `ltx2_gpu_state` is defined in llama-ltx2-gpu.h.
struct ggml_context   * ltx2_encoder_weight_ctx(struct ltx2_ctx * ctx);
struct ltx2_gpu_state * ltx2_encoder_gpu_state(struct ltx2_ctx * ctx);
// The text encoder's device residency is the largest thing on the device
// after the DiT (24.3 GiB streamed on the CUDA host) and it is only needed at
// the start of a render. Releasing it before the VAE decode is what lets the
// decode slab (12.5 GiB at 768x512) fit on a device that also holds the DiT
// and its compute buffers; the next render's encode streams the weights back
// (a few seconds from local disk) or migrates them from host memory. Returns
// the bytes freed, 0 when nothing was resident.
size_t ltx2_encoder_release_device(struct ltx2_ctx * ctx);
bool   ltx2_encoder_was_streamed(const struct ltx2_ctx * ctx);
struct gguf_context * ltx2_encoder_gguf(struct ltx2_ctx * ctx);
void         ltx2_encoder_release(struct ltx2_ctx * ctx);          // called from ltx2_free

// Tokenize with the encoder GGUF's OWN `tokenizer.ggml.*` vocabulary -- the
// 262144-token Gemma-4 SentencePiece vocab Task 3 carried through, read by the
// repo's existing llama_vocab rather than by a bespoke path. Adds BOS
// (id 2) and no EOS, which is what a conditioning encoder wants.
//
// Returns the token count, or -1 if the vocabulary could not be loaded or
// `out_cap` is too small. The vocabulary is loaded once and cached on `ctx`.
int ltx2_encoder_tokenize(struct ltx2_ctx * ctx, const char * prompt,
                          int32_t * out, int out_cap);

// Run the Gemma tower over `prompt` and produce the two conditioning tensors.
//
//   *cond_video : [cross_attention_dim,       n_tokens]  F32
//   *cond_audio : [audio_cross_attention_dim, n_tokens]  F32
//
// These are the per-token conditioning sequences Task 9 feeds to
// ltx2_run_connectors, which resamples them to the fixed register count.
//
// OWNERSHIP: both tensors live in a context owned by `ctx` and are invalidated
// by the next ltx2_encode_prompt/ltx2_encode_tokens call or by ltx2_free.
bool ltx2_encode_prompt(struct ltx2_ctx * ctx, const char * prompt,
                        struct ggml_tensor ** cond_video,
                        struct ggml_tensor ** cond_audio);

// Same, from token ids that are already in hand, and optionally handing back
// the 49 captured hidden states (see LTX2_ENCODER_N_AGGREGATE_STATES). This is
// the entry point the tests use: it needs no vocabulary, so a synthetic encoder
// GGUF with no tokenizer KV can still be run end to end.
//
// `states` may be null. When it is not, up to `states_cap` captured states are
// written to it, in the documented order, and `*n_states` receives the true
// count (which is a failure if it exceeds `states_cap`). The state tensors have
// the same lifetime as the conditioning tensors.
bool ltx2_encode_tokens(struct ltx2_ctx * ctx,
                        const int32_t * tokens, int n_tokens,
                        struct ggml_tensor ** cond_video,
                        struct ggml_tensor ** cond_audio,
                        struct ggml_tensor ** states, int states_cap, int * n_states);

// The video RoPE coordinate grid the shipped config asks for.
//
// COORDINATES ARE IN PIXEL/FRAME UNITS, not latent indices: the caller passes
// LATENT extents (n_frames, height, width) and the VAE's compression factors,
// and this function scales the meshgrid up into the units
// `positional_embedding_max_pos` = [20, 2048, 2048] is expressed in. Passing 1
// for either factor (as an isolated unit test may) yields the raw latent grid,
// which is NOT what the model was trained on.
//
// THE TEMPORAL AXIS IS IN SECONDS. diffusers 0.40
// `LTX2AudioVideoRotaryPosEmbed.prepare_video_coords` divides the temporal
// coordinate by `fps` as its last step, so `positional_embedding_max_pos[0]`
// = 20 is twenty SECONDS. `fps` is therefore a required argument, not a
// convenience: omitting the division made the temporal coordinate 24x too
// large and grew the error with the frame count.
//
// `causal_temporal_positioning` selects the reference's `causal_offset`
// (1 when set, 0 when not): each end of a latent's span is mapped by
// t*Tc + causal_offset - Tc and clamped at 0 INDEPENDENTLY.
// `use_middle_indices_grid` then takes the span's midpoint rather than its
// start -- which is what the reference always does, since it always feeds RoPE
// [start, end) boundaries.
//
// Writes 3*n_frames*height*width floats, axis-fastest, frame-major.
void ltx2_video_grid_coords(
    float * out,
    int n_frames, int height, int width,
    const struct ltx2_config * cfg,
    int spatial_compression, int temporal_compression,
    float fps);

// The audio RoPE coordinate grid, in SECONDS.
//
// Same bug class as the video temporal axis, on the axis that never reaches the
// video: `audio_positional_embedding_max_pos` = [20] is twenty SECONDS, and
// diffusers 0.40 `prepare_audio_coords` converts a latent index to seconds by
//
//     mel  = clip(f*Sa + causal_offset - Sa, 0)      (each end of the span)
//     secs = mel * hop_length / sampling_rate        (then the midpoint)
//
// Feeding the raw latent index instead makes the coordinate
// sample_rate/(hop_length*Sa) times too large -- 25x for LTX-2.5, whose audio
// VAE compresses time by Sa = 4 (ch_mult [1,2,4] gives two resampling levels
// and each resamples BOTH the mel axis and the time axis, so one latent frame
// is four STFT hops). `audio_temporal_compression` MUST be the same number the
// audio latent was sized with -- see ltx2_audio_temporal_compression.
//
// `cfg` supplies causal_temporal_positioning (the reference's causal_offset)
// and may be null, meaning false. Writes n_frames floats.
void ltx2_audio_grid_coords(
    float * out,
    int n_frames,
    const struct ltx2_config * cfg,
    int audio_temporal_compression,
    int hop_length,
    int sample_rate);

// ---------------------------------------------------------------------------
// The CONV video VAE decoder. Implemented in llama-ltx2-vae.cpp.
//
// WHICH VAE. LTX-2.5 ships two video VAEs whose 84 encoder tensors are
// identical in name and shape; they are alternative DECODERS, not a component
// and a whole. `ltx-2.5-video-vae-bf16` decodes by DIFFUSION (310 decoder
// tensors of det_stages/diff_blocks with attention and timestep conditioning,
// needing its own sampler); `ltx-2.5-video-vae-conv-bf16` is 84 decoder
// tensors of plain conv3d and decodes in ONE forward pass. This is the conv
// one. Loading the other file here fails by name on `ltx2.vae_kind`.
//
// WHERE THE GEOMETRY COMES FROM. The checkpoint carries its own config as a
// JSON string in the safetensors header metadata (key "config"); the converter
// reads it, CHECKS the derived geometry against the weight shapes, and carries
// both the raw JSON and the extracted fields into the GGUF as `ltx2.vae.*` KV.
// Nothing below is a constant this file invented.
//
// THE TWO THINGS THAT ARE EASY TO GET WRONG AND IMPOSSIBLE TO SEE:
//
//  1. TEMPORAL PADDING. The repo's shared `vae_causal_conv3d`
//     (src/llama-vae.cpp) ZERO-pads in time. LTX REPLICATES, and -- because
//     this checkpoint's config says `causal_decoder: false` -- replicates on
//     BOTH sides ((k-1)/2 copies of the first frame on the left, of the last on
//     the right), not (k-1) copies on the left. Zero-padding here darkens the
//     boundary frames and changes nothing else: it produces a perfectly
//     plausible video. `ltx2_vae_conv3d` is therefore a separate function, not
//     a call into the shared helper, and `causal` is read from KV rather than
//     assumed.
//
//  2. DEPTH-TO-SPACE. src/llama-upscale.cpp's `pixel_shuffle` is a
//     self-admitted placeholder that approximates with a nearest-neighbour
//     upscale. Every one of this decoder's four upsamples is a real
//     depth-to-space, so `ltx2_vae_depth_to_space` below implements one
//     properly (and applies the (stride_t - 1) causal frame trim that turns
//     T latent frames into 8*(T-1)+1 output frames).
// ---------------------------------------------------------------------------

struct ltx2_vae_config {
    int   latent_channels;       // 128
    int   out_channels;          // 3
    int   patch_size;            // 4  (spatial unpatchify at conv_out)
    int   patch_size_t;          // 1
    int   spatial_compression;   // 32 = 2*2*2 upsample * 4 unpatchify
    int   temporal_compression;  // 8  = 2*2*2
    int   causal_decoder;        // 0 for this checkpoint -- see above
    float norm_eps;              // 1e-8; pixel_norm == parameter-free RMSNorm
    int   causal_encoder;        // 1 -- from the REFERENCE, not the file; see the .cpp
};

struct ltx2_vae;

// Load the conv video VAE GGUF. Returns null on any failure having printed
// why, including the exact tensor name for a missing or mis-shaped tensor.
// EVERY tensor in the file must be consumed -- all 170: 84 decoder, 84 encoder,
// 2 statistics. There is no exemption list and no tolerance to subtract, which
// is what makes "a tensor this loader does not know about" a failure.
struct ltx2_vae * ltx2_vae_load(const char * path);
void              ltx2_vae_free(struct ltx2_vae * vae);

const struct ltx2_vae_config * ltx2_vae_config_of(const struct ltx2_vae * vae);
int  ltx2_vae_n_tensors     (const struct ltx2_vae * vae);
int  ltx2_vae_n_tensors_used(const struct ltx2_vae * vae);
void ltx2_vae_set_n_threads (struct ltx2_vae * vae, int n);

// `per_channel_statistics`, [latent_channels] each. This checkpoint's config
// sets `normalize_latent_channels: false`, so the VAE module itself never
// touches them: un-normalising a latent (`z * std + mean`) is a PIPELINE step.
// Exposed so a caller can do it explicitly -- but see ltx2_latent_space: which
// space the latent is in is a declaration the caller MUST make, not a comment.
const float * ltx2_vae_latent_mean(const struct ltx2_vae * vae);
const float * ltx2_vae_latent_std (const struct ltx2_vae * vae);

// WHICH SPACE THE LATENT IS IN. This is a required declaration because getting
// it wrong is otherwise INVISIBLE: feeding a still-normalised latent straight
// to the decoder produces frames with per-frame stddev around 75-91, which
// sails past the non-degeneracy floor of 8.0 and the frozen-frame floor of 1.0.
// Every assertion in this repo stays green while the video is wrong.
//
// So there is no default. `ltx2_vae_load` leaves this UNSET and decode REFUSES
// until the caller says which space it is handing over, naming this setter.
enum ltx2_latent_space {
    LTX2_LATENT_UNSET        = 0,  // decode refuses
    LTX2_LATENT_NORMALIZED   = 1,  // z ~ N(0,1); decode applies z*std + mean itself
    LTX2_LATENT_DENORMALIZED = 2,  // already in the decoder's space; passed through
};
bool ltx2_vae_set_latent_space(struct ltx2_vae * vae, int space);
int  ltx2_vae_latent_space_of (const struct ltx2_vae * vae);

// The frame rate to stamp on the decoded video. Required for the same reason:
// NO shipped config carries one -- not the DiT `config`, not either video VAE's
// metadata -- so the VAE cannot derive it, and a silently-zero `fps` on a
// llama_video is the likeliest thing to survive all the way to a muxer.
// Unset (0) makes decode refuse.
bool ltx2_vae_set_fps(struct ltx2_vae * vae, int fps);
int  ltx2_vae_fps_of (const struct ltx2_vae * vae);

// Which required declarations are still missing, as a bitmask. This is the
// SINGLE source of truth the decode itself consults, and it exists as a
// separate query so each precondition is observable on its own: checked only
// through `decode returned false`, two preconditions mask each other, and
// either one could be deleted while a test that probes the other stays green.
enum ltx2_vae_precondition {
    LTX2_VAE_NEEDS_LATENT_SPACE = 1 << 0,
    LTX2_VAE_NEEDS_FPS          = 1 << 1,
};
int ltx2_vae_missing_preconditions(const struct ltx2_vae * vae);

// ---- temporal tiling of the decode ----------------------------------------
//
// Decode memory is O(frames): the conv stack materialises every intermediate
// activation for the WHOLE clip, and the widest of them is 1024 channels at the
// pre-upsample resolution. A 97-frame decode was measured at tens of GB, so a
// 60-second clip (1441 frames, 181 latent frames) cannot be decoded in one
// graph at any sane memory budget.
//
// THIS IS THE REFERENCE'S OWN SCHEME, PORTED, NOT AN INVENTION. diffusers 0.40
// `AutoencoderKLLTX2Video._temporal_tiled_decode` decodes overlapping temporal
// tiles and cross-fades them, and this is that function transliterated to the
// [W, H, T, C] layout used here:
//
//     for i in range(0, latent_frames, stride_lat):
//         tile = z[i : i + min_lat + 1]           # min_lat+1 latent frames
//         dec  = decoder(tile)                    # Tc*min_lat + 1 sample frames
//         if i > 0: dec = dec[:-1]                # drop the trailing frame
//     for i, tile in enumerate(row):
//         if i > 0: tile = blend_t(row[i-1], tile, blend); tile = tile[:stride]
//         else:                                   tile = tile[:stride + 1]
//     dec = cat(row)[:num_sample_frames]
//
// with the reference's `blend_t` cross-fade weights verbatim -- a linear ramp
// over `blend` SAMPLE frames, w = x/blend on the incoming tile and 1 - x/blend
// on the outgoing one. Note `blend` is in SAMPLE frames and equals
// (min_sample - stride_sample), which is where the reference's own
// `blend_num_frames = self.tile_sample_min_num_frames -
// self.tile_sample_stride_num_frames` lands; getting that in LATENT frames
// instead would cross-fade over an eighth of the intended span and leave a
// visible step at every tile boundary.
//
// The sizes are expressed in SAMPLE frames, like the reference's
// `tile_sample_min_num_frames` / `tile_sample_stride_num_frames`, and both must
// be positive multiples of the VAE's temporal compression so the latent-space
// strides the loop actually uses are whole.
//
// HOW BIG A TILE CAN BE, measured rather than guessed. Decoding 129 frames at
// 768x512 in one graph allocates 48.5 GiB (observed, ggml ALLOC_DBG) -- about
// 0.38 GiB per output frame. So:
//
//     tile (sample frames)   decode allocation   cost vs untiled
//     16  (reference default)      ~6 GiB              ~3.0x
//     32  (this build's default)  ~12 GiB              ~1.7x
//     64                          ~24 GiB              ~1.3x
//    128                          ~49 GiB              ~1.1x
//
// The default is (32, 24): ~12 GiB, which leaves room for the DiT's working set
// and for whatever else is on the host, at 1.7x the decode work. The cost/memory
// trade is the caller's to make and the reference's own (16, 8) is accepted.
//
// The cross-fade is `min - stride` SAMPLE frames and is 8 at both (32, 24) and
// the reference's (16, 8).
//
// THE ENGAGE THRESHOLD IS SEPARATE FROM THE TILE SIZE -- see
// ltx2_vae_set_temporal_tiling_threshold. The reference uses one number for
// both; this build cannot, because a tile small enough to bound memory would
// otherwise tile the 121-frame clip that was verified WITHOUT tiles.
bool ltx2_vae_set_temporal_tiling(struct ltx2_vae * vae,
                                  int min_sample_frames, int stride_sample_frames);

// Tile only clips LONGER than this many output frames. Default 121 -- this
// project's fleet-verified single-pass render, which therefore keeps the exact
// single-graph decode it was verified on, byte for byte, while anything longer
// (which could not have been decoded at all) is tiled.
bool ltx2_vae_set_temporal_tiling_threshold(struct ltx2_vae * vae,
                                            int engage_above_sample_frames);
int  ltx2_vae_temporal_tiling_threshold(const struct ltx2_vae * vae);
void ltx2_vae_disable_temporal_tiling(struct ltx2_vae * vae);
bool ltx2_vae_temporal_tiling_enabled(const struct ltx2_vae * vae);
int  ltx2_vae_temporal_tile_min   (const struct ltx2_vae * vae);  // sample frames
int  ltx2_vae_temporal_tile_stride(const struct ltx2_vae * vae);  // sample frames
// The cross-fade width in SAMPLE frames: min - stride. Exposed so a test can
// assert the reference's rule rather than re-deriving it.
int  ltx2_vae_temporal_tile_blend (const struct ltx2_vae * vae);
// Would a latent of `latent_frames` frames be decoded tile-by-tile? This is the
// single predicate the decode consults, so a test can pin "121 frames does not
// tile" without running a decode.
bool ltx2_vae_would_tile(const struct ltx2_vae * vae, int64_t latent_frames);
// How many tiles that decode would take. 1 means the single-pass path.
int  ltx2_vae_temporal_tile_count(const struct ltx2_vae * vae, int64_t latent_frames);

// Attach a conv video VAE to the model context, so ltx2_decode_video can carry
// the contract-mandated signature. Takes ownership; a second call replaces.
bool ltx2_attach_video_vae(struct ltx2_ctx * ctx, const char * path);
struct ltx2_vae * ltx2_video_vae_of(struct ltx2_ctx * ctx);

// Decode a video latent to RGB frames.
//
//   latent : [latent_channels, width, height, frames] F32, contiguous --
//            the same axis order the denoise step uses.
//   *out   : a freshly allocated llama_video with
//            8*(frames-1)+1 frames of (width*32) x (height*32) RGB8.
//            Free it with ltx2_free_video.
//
// Which space `latent` is in is declared by ltx2_vae_set_latent_space, and
// ltx2_vae_set_fps must have been called: decode refuses otherwise, rather than
// guessing. Output is mapped from the decoder's [-1, 1] range by (x/2 + 0.5)
// clamped to [0, 1], then scaled to 0..255.
bool ltx2_decode_video(struct ltx2_ctx * ctx, struct ggml_tensor * latent,
                       struct llama_video ** out);
bool ltx2_vae_decode_video(struct ltx2_vae * vae, struct ggml_tensor * latent,
                           struct llama_video ** out);
void ltx2_free_video(struct llama_video * video);

// ---- graph primitives, exposed because they are what the tests bite on -----

// Replicate-pad `x` [W, H, T, C] along T: `left` copies of frame 0 in front,
// `right` copies of the last frame behind. This is the trap-1 primitive.
struct ggml_tensor * ltx2_vae_pad_time_replicate(
    struct ggml_context * ctx, struct ggml_tensor * x, int left, int right);

// 3x3x3 conv with LTX padding: replicate in time (per `causal`), zeros in H/W.
// `w` is the GGUF 4-D fold of the PyTorch [OC, IC, kD, kH, kW] weight, i.e.
// ne = [kW, kH, kD, IC*OC].
//
// `im2col_budget` caps the bytes ONE ggml_conv_3d's im2col materialisation may
// occupy; the conv is split along its OUTPUT TIME axis until each piece fits.
// The split is exact -- with unit stride and both paddings already materialised,
// output frame d reads only input frames [d, d+KD), so every output element is
// computed from the same inputs either way. 0 means no cap.
//
// IT IS NOT A TUNING KNOB, IT IS A DEVICE LIMIT. ggml-vulkan's supports_op
// rejects any op whose sources or destination exceed the device's buffer ceiling
// BEFORE it considers the op, and at 768x512 the widest decoder conv's im2col is
// 7.90 GiB in one tensor. Pass ltx2_vae_device_im2col_budget(backend) so the cap
// is whatever the device actually reports -- SIZE_MAX on CUDA, which means the
// conv is emitted whole there exactly as it always was.
struct ggml_tensor * ltx2_vae_conv3d(
    struct ggml_context * ctx, struct ggml_tensor * x,
    struct ggml_tensor * w, struct ggml_tensor * b, int IC, int causal,
    size_t im2col_budget);

// The im2col cap for `backend`: the smaller of the buffer type's own reported
// maximum and a TIME ceiling. The time ceiling exists because a memory-only cap
// produced multi-GiB single dispatches that outran the ~2 s amdgpu compute-ring
// timeout; the ring reset force-signals the fence, so the render returns HTTP
// 200 with a garbage frame buffer. See the derivation in the .cpp.
//
// A backend whose buffer type declares SIZE_MAX publishes no allocation limit
// (CUDA); those keep the uncapped whole-conv path unchanged. A null backend
// means the CPU path, which has no ceiling either.
//
// LLAMA_LTX2_VAE_CONV_CHUNK_MB overrides the result outright (0 disables
// chunking); LLAMA_LTX2_VAE_CONV_DISPATCH_MS re-derives the time ceiling
// from a per-dispatch millisecond target.
size_t ltx2_vae_device_im2col_budget(ggml_backend_t backend);
size_t ltx2_vae_device_im2col_budget_for_buft(ggml_backend_buffer_type_t buft);

// ---- decode admission ------------------------------------------------------
//
// WHAT ONE SLAB OF THE DECODE NEEDS, from the decoder itself. Builds the slab
// graph the decode would run (same lowering, same im2col cap for the device it
// would run on) and asks ggml's allocator for the buffer it would reserve --
// nothing is allocated. Exact for the graph, resolution-aware, and the only
// number the server should admit a temporal decode against; the Wan-calibrated
// per-pixel constants in llama-video-diffusion.cpp are for Wan's VAE and
// over-cost this one by ~50% at 768x512. Cached per (Wl, Hl, Tl, cap).
bool ltx2_vae_decode_slab_bytes(struct ltx2_vae * vae, int64_t Wl, int64_t Hl, int64_t Tl,
                                size_t * bytes);
// The latent-frame count of the slab the decode would build for a clip of
// `latent_frames`: the whole clip below the tiling threshold, one tile above.
int64_t ltx2_vae_decode_slab_latent_frames(const struct ltx2_vae * vae, int64_t latent_frames);
// Whether the decode would run on an accelerator (so the slab is device memory)
// or on the host (LLAMA_LTX2_CPU_STAGES=vae, or no device).
bool ltx2_vae_decode_would_run_on_device(const struct ltx2_vae * vae);
// The buffer the CPU decode path actually allocated for its most recent slab;
// 0 before any decode or after a device decode. For holding the estimate above
// to a measurement.
size_t ltx2_vae_last_decode_slab_bytes(const struct ltx2_vae * vae);
// The raw 256 MiB cap constant, for the cross-stack duplication guard.
size_t ltx2_vae_conv3d_dispatch_cap_bytes(void);

// Real depth-to-space on [W, H, T, C]: C must be divisible by st*sh*sw, and
// the packed channel index is ((c*st + it)*sh + ih)*sw + iw. Returns
// [W*sw, H*sh, T*st - (st-1), C/(st*sh*sw)].
struct ggml_tensor * ltx2_vae_depth_to_space(
    struct ggml_context * ctx, struct ggml_tensor * x, int st, int sh, int sw);

// Spatial unpatchify on [W, H, T, C]: channel index c*p*p + a*p + b maps to
// output pixel (x = w*p + a, y = h*p + b). Returns [W*p, H*p, T*p_t, C/(p*p*p_t)].
struct ggml_tensor * ltx2_vae_unpatchify(
    struct ggml_context * ctx, struct ggml_tensor * x, int p, int p_t);

// The two ENCODER mirrors of the above. Each is written as its counterpart's
// literal reverse so the pair can be diffed, and each is pinned BOTH by the
// element-wise placement formula and by composing it with its mirror -- a
// transposed permute order produces same-shaped garbage, which is the documented
// ggml bug pattern for this codebase.
//
// space_to_depth: [W*sw, H*sh, T*st, C] -> [W, H, T, C*st*sh*sw], packing the
// channel index as ((c*st + it)*sh + ih)*sw + iw. NOTE THE ASYMMETRY:
// depth_to_space drops its first (st-1) output frames, this does NOT re-add
// them; the encoder's downsampler pre-pads instead, exactly as the reference
// does. Requires T divisible by st (the pre-pad is what arranges that).
struct ggml_tensor * ltx2_vae_space_to_depth(
    struct ggml_context * ctx, struct ggml_tensor * x, int st, int sh, int sw);

// patchify: [W*p, H*p, T, C] -> [W, H, T, C*p*p], channel (c*p + a)*p + b for
// input pixel (w*p + a, h*p + b). The exact inverse of ltx2_vae_unpatchify.
struct ggml_tensor * ltx2_vae_patchify(
    struct ggml_context * ctx, struct ggml_tensor * x, int p, int p_t);

// ---- the VAE ENCODER -------------------------------------------------------
//
// Turns RGB frames into a CLEAN latent, which is the one genuinely new piece of
// numerics img2vid needs: everything else on that path is the per-token
// conditioning machinery segments 2+ of every long render already run.
//
// WHAT IT COMPUTES is the reference's `mode()`, i.e. the MEAN, not a sample:
// `retrieve_latents(vae.encode(...), generator, "argmax")` in
// pipeline_ltx2_image2video.py is `latent_dist.mode()`. The encode is therefore
// deterministic and does not consume the generator, and only the first
// latent_channels of conv_out's 129 are ever read (the reference's
// last-channel-repeat and the whole logvar half are dead on this path).
//
// THE LATENT IS IN THE DECODER'S SPACE, i.e. LTX2_LATENT_DENORMALIZED. This
// checkpoint's config sets `normalize_latent_channels: false` and
// `scaling_factor: 1.0`, so the encoder mean is what the decoder consumes with
// no `z*std + mean` in between -- the same declaration the verified
// vae-roundtrip used.

// Widen the encoder's conv weights to F32. Idempotent, and called for you by
// the encode entry points; exposed so a server can pay the cost at a moment of
// its choosing rather than inside a request.
//
// WHY THIS IS SEPARATE FROM ltx2_vae_load. The 84 `encoder.*` tensors are
// claimed, shape-checked and counted at load -- that is what makes the loader's
// accounting `used == total` -- but their F32 copies (1.28 GiB) are made only
// here. A text-only server therefore pays nothing, and the t2v startup path is
// byte-identical to what it was before the encoder existed.
bool ltx2_vae_encoder_prepare(struct ltx2_vae * vae);
bool ltx2_vae_encoder_ready(const struct ltx2_vae * vae);

// Encode `rgb`, [W, H, T, out_channels] F32 in [-1, 1] with W fastest -- the
// same layout and range the decoder emits before its 0..255 mapping.
//
// W and H must be multiples of spatial_compression and T must satisfy
// T = temporal_compression*k + 1. Those are REFUSED rather than rounded: the
// reference resizes to the requested size before encoding, so a bad size here
// means information was already lost upstream, and a silent crop would change
// the conditioning image's framing with nothing downstream able to tell.
//
// The latent is allocated in `out_ctx` as [latent_channels, w, h, t] F32 --
// the axis order ltx2_vae_decode_video and the denoise step both take.
bool ltx2_vae_encode_video(struct ltx2_vae * vae, const float * rgb,
                           int64_t W, int64_t H, int64_t T,
                           struct ggml_context * out_ctx, struct ggml_tensor ** out);

// The same forward pass, reporting every stage boundary to `sink` under the
// names the Python reference dumps (`patchify`, `conv_in`, `down_blocks.0..8`,
// `norm_out`, `conv_out`, `mean`), in graph order, each as a contiguous
// [ne0, ne1, ne2, ne3] F32 block. `sink` returning false aborts.
//
// THIS EXISTS BECAUSE END-TO-END PARITY ON A NINE-BLOCK TOWER IS NOT A
// DIAGNOSIS. It tells you the encoder is broken without telling you which block,
// and this project has paid for that lesson.
bool ltx2_vae_encode_stages(struct ltx2_vae * vae, const float * rgb,
                            int64_t W, int64_t H, int64_t T,
                            bool (*sink)(void * ud, const char * name, const float * data,
                                         int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3),
                            void * ud);

// ---------------------------------------------------------------------------
// TASK 8b -- AUDIO DECODE. src/llama-ltx2-audio.cpp
//
// THE PLAN'S DESCRIPTION OF THIS STAGE IS WRONG AND THE WEIGHTS GOVERN.
// The spec said "audio is a VAE decode to waveform, not a mel vocoder -- do
// not build a vocoder". `ltx2-audio-vae-bf16.gguf` holds 1,329 tensors of
// which only 102 are `audio_vae.*`; the other 1,227 are `vocoder.*`: an STFT
// basis, a mel basis, and TWO BigVGAN generators. `audio_vae.decoder.conv_out`
// is a 2-D conv emitting 2 channels of a 64-bin spectrogram, not samples. The
// chain the weights require, and what this file implements, is
//
//   latent [128, T]
//     -> audio VAE decoder  -> stereo log-mel  [64 bins, T]   (2-D conv net)
//     -> BigVGAN `vocoder`  -> 16 kHz stereo PCM  (upsample 160 = the hop)
//     -> stored-basis mel   -> BWE generator -> 48 kHz HIGH-BAND residual
//     -> 3x band-limited interpolation of the 16 kHz PCM + that residual
//
// WHAT IS READ, WHAT IS MEASURED. As with the video VAE, the checkpoint
// carries its own config in the safetensors header metadata, and the converter
// copies it into KV verbatim (`ltx2.audio.config`) plus extracted fields.
// Three things the config does NOT state were settled by measurement rather
// than assumed; tests/ltx2-audio-reference.py reproduces every number.
//
//   * IMAGE LAYOUT [B, C, H=time, W=mel], causal (k-1, 0) padding on H, zeros
//     on W, and BOTH axes resampled by 2 per level -- 4x on time and 4x on mel.
//     Scored by VAE encode->decode reconstruction of a real log-mel:
//     resample=(2,2) +0.9691, mel-axis-only +0.9664, everything else <=
//     +0.8204. The latent carries z_channels * mel_latent_bins = 8 * 16 = 128
//     values per step -- exactly the transformer's `audio_out_channels` --
//     under BOTH resampling readings, because the time axis is orthogonal to
//     the latent width. The checkpoint's ddconfig says `downsample_time:
//     false` and IT IS NOT WHAT THE WEIGHTS WANT; see
//     ltx2_audio_temporal_compression for the argument that settles it.
//   * SNAKE alpha/beta ARE IN LOG SCALE. vocoder(mel) reproduces its input mel
//     at corr +0.8575 with exp() applied and +0.6786 without.
//   * THE BWE IS A RESIDUAL. 0.02% of its output energy is below 1 kHz and
//     75.6% is above 8 kHz -- it synthesises only the band a 16 kHz signal is
//     missing. Treating it as a full-band decoder throws the whole low band
//     away while still passing every shape and finiteness check.
//
// The latent channel order is `c * mel_latent_bins + m` (z-channel major).
// `per_channel_statistics` is 5.9x smoother along the mel axis under that
// reading than under the transpose, which is what settles it.
// ---------------------------------------------------------------------------

struct ltx2_audio_config {
    int   sample_rate;          // 16000 -- what the vocoder emits
    int   output_sample_rate;   // 48000 -- after bandwidth extension
    int   channels;             // 2 (stereo)
    int   latent_channels;      // 128 == z_channels * mel_latent_bins
    int   z_channels;           // 8
    int   mel_bins;             // 64
    int   mel_latent_bins;      // 16
    int   vae_num_res_blocks;   // 2  (the decoder runs num+1 per level)
    int   vae_num_levels;       // 3
    int   hop_length;           // 160 == the vocoder's total upsample
    int   bwe_hop_length;       // 80
    int   bwe_n_fft;            // 512
    int   bwe_upsample_total;   // 240 == bwe_hop_length * (48000/16000)
    int   bwe_is_residual;      // 1 -- measured, see above
    int   snake_logscale;       // 1 -- measured, see above
    float norm_eps;             // 1e-8, pixel_norm
    float mel_clip;             // 1e-5, log(clamp(mag, clip))
};

// The decoded waveform. Shaped for the Task 9 server contract, which wants a
// base64 WAV plus a duration that must line up with the video: `n_frames` is
// per channel and `duration_sec` is derived from it, so a caller cannot
// accidentally report an interleaved-sample count as a duration.
struct llama_audio {
    float * samples;      // interleaved, n_frames * n_channels floats in [-1,1]
    int     n_frames;     // PER CHANNEL
    int     n_channels;
    int     sample_rate;
};

struct ltx2_audio_vae;

// Load the audio GGUF. Returns null on any failure having printed why,
// naming the exact tensor for a missing or mis-shaped one. Every DECODE
// tensor must be claimed with its expected shape; the 44 `audio_vae.encoder.*`
// tensors and the unused `inverse_basis` are counted and skipped, and any
// name that is neither is a failure.
struct ltx2_audio_vae * ltx2_audio_load(const char * path);
void                    ltx2_audio_free(struct ltx2_audio_vae * a);

const struct ltx2_audio_config * ltx2_audio_config_of(const struct ltx2_audio_vae * a);

// THE AUDIO CLOCK. How many mel frames one audio latent frame stands for --
// `LATENT_DOWNSAMPLE_FACTOR` / `temporal_compression_ratio` in the reference,
// and `audio_scale_factor` in LTX2AudioVideoRotaryPosEmbed. It is
// 1 << (vae_num_levels - 1) = 4: the decoder's two upsample levels each
// resample time as well as mel.
//
// WHY THIS IS ONE NUMBER AND NOT TWO. The reference derives the audio latent
// RATE and the audio RoPE's coordinate scale from the same constant --
// `LTX2AudioVideoRotaryPosEmbed.__init__` computes `audio_latents_per_second =
// sampling_rate / hop_length / scale_factors[0]`, and
// `LTX2Pipeline.__call__` computes the identical expression from
// `audio_vae.temporal_compression_ratio` to size the latent. A pipeline that
// generates latents at one rate and places them on the RoPE clock at another
// is wrong however good either half looks in isolation: the transformer would
// spread N latents over 4N/25 seconds of rope-time while the decoder plays
// them over N/25. That is the shape the `downsample_time: false` reading
// produced, and it is why the config key loses to the weights here.
int ltx2_audio_temporal_compression(const struct ltx2_audio_vae * a);

// How many mel frames `ltx2_audio_decode_mel` will emit for `n_latent_frames`:
// Tc * n - (Tc - 1), the reference's
// `max(frames * LATENT_DOWNSAMPLE_FACTOR - (LATENT_DOWNSAMPLE_FACTOR - 1), 1)`.
// The subtraction is the causal trim LTX2AudioUpsample applies once per level.
// Returns 0 if `a` is null or `n_latent_frames` < 1.
int64_t ltx2_audio_mel_frames_for(const struct ltx2_audio_vae * a, int64_t n_latent_frames);

// The inverse, for sizing a latent from a wanted duration: the number of
// latent frames whose DECODE covers `seconds`, i.e.
// round((seconds * sample_rate / hop_length + (Tc - 1)) / Tc), floored at 1.
//
// NOT the reference's `round(duration_s * audio_latents_per_second)`, which it
// used to be. That form ignores the (Tc - 1) mel frames the causal upsampling
// drops and so under-sizes the latent by a fixed 0.030 s on this grid; added to
// its own rounding it put one third of the valid frame counts past the A/V
// duration tolerance. See the comment on the definition.
int64_t ltx2_audio_latent_frames_for(const struct ltx2_audio_vae * a, double seconds);

// The same two functions as PURE ARITHMETIC on an explicit grid, with no VAE.
//
// They exist so the length contract can be swept in CI over every frame count
// the product offers without loading a 10 GB checkpoint -- and so that sweep
// runs the SHIPPED derivation rather than a transcription of it that could
// silently agree with a bug. The VAE-taking forms above are thin wrappers that
// read `tc`, `sample_rate` and `hop_length` off the loaded config and call
// these, so there is exactly one copy of the arithmetic.
//
// The contract the pair must satisfy, for any grid and any duration:
//   mel = ltx2_audio_mel_frames_for_grid(ltx2_audio_latent_frames_for_grid(s, ...), tc)
//   |s - mel * hop_length / sample_rate|  <=  (tc / 2) * hop_length / sample_rate
// i.e. the decoded audio lands within half a latent step of the duration asked
// for, with no systematic bias in either direction.
int64_t ltx2_audio_mel_frames_for_grid(int64_t n_latent_frames, int tc);
int64_t ltx2_audio_latent_frames_for_grid(double seconds, int sample_rate, int hop_length, int tc);
int  ltx2_audio_n_tensors     (const struct ltx2_audio_vae * a);
int  ltx2_audio_n_tensors_used(const struct ltx2_audio_vae * a);
void ltx2_audio_set_n_threads (struct ltx2_audio_vae * a, int n);
// `per_channel_statistics`, [latent_channels] each. Decode applies
// `z * std + mean` itself when told the latent is NORMALIZED; these are
// exposed so a caller can do it explicitly and hand over a DENORMALIZED
// latent instead. The two routes are asserted byte-identical by
// test_audio_decode_real, so this is not a second, drifting implementation.
const float * ltx2_audio_latent_mean(const struct ltx2_audio_vae * a);
const float * ltx2_audio_latent_std (const struct ltx2_audio_vae * a);

// `apply_final_activation`, per generator (bwe = 0 for the main vocoder, 1 for
// the bandwidth extender). TWO values, because they DISAGREE for the BWE: the
// config says false, and the converter overrides it because that act_post is
// trained (alpha RMS 0.58 against BigVGAN's zero initialisation; skipping it
// moves the residual by 6.65% RMS). `..._config_...` is what the checkpoint
// said, the other is what the decoder does; the loader prints the override and
// the converter REFUSES to override when the weights really are at init.
int ltx2_audio_apply_final_activation       (const struct ltx2_audio_vae * a, int bwe);
int ltx2_audio_config_apply_final_activation(const struct ltx2_audio_vae * a, int bwe);

// Which space the latent is in -- required for the same reason as the video
// VAE's: getting it wrong is inaudible-in-the-assertions. Values are the
// `ltx2_latent_space` enum above.
bool ltx2_audio_set_latent_space(struct ltx2_audio_vae * a, int space);
int  ltx2_audio_latent_space_of (const struct ltx2_audio_vae * a);

// Whether to run the bandwidth-extension stage. Required, no default: the two
// answers differ in OUTPUT SAMPLE RATE (16000 vs 48000) as well as content, so
// a silent default would produce a WAV whose header disagrees with what Task 9
// thinks it asked for. 0 = vocoder only (16 kHz), 1 = + BWE (48 kHz).
bool ltx2_audio_set_bandwidth_extension(struct ltx2_audio_vae * a, int on);
int  ltx2_audio_bandwidth_extension_of (const struct ltx2_audio_vae * a);

// Missing required declarations, as a bitmask. Separate query for the reason
// the video VAE has one: checked only through "decode returned false", two
// preconditions mask each other and either could be deleted while a test that
// probes the other stays green.
enum ltx2_audio_precondition {
    LTX2_AUDIO_NEEDS_LATENT_SPACE = 1 << 0,
    LTX2_AUDIO_NEEDS_BANDWIDTH    = 1 << 1,
};
int ltx2_audio_missing_preconditions(const struct ltx2_audio_vae * a);

// ---- the chain, stage by stage (each is separately testable) --------------

// latent [latent_channels, T] F32 contiguous -> stereo log-mel.
// *mel is a fresh malloc of [channels * mel_bins, T] floats, column-major with
// time slowest: index (c*mel_bins + m) + (channels*mel_bins) * t. free() it.
bool ltx2_audio_decode_mel(struct ltx2_audio_vae * a, struct ggml_tensor * latent,
                           float ** mel, int * n_frames);

// stereo log-mel -> 16 kHz interleaved PCM. n_frames_out = n_frames*hop_length.
bool ltx2_audio_vocode(struct ltx2_audio_vae * a, const float * mel, int n_frames,
                       float ** pcm, int * n_frames_out);

// 16 kHz interleaved PCM -> 48 kHz interleaved PCM. Computes the mel with the
// STORED basis, runs the BWE generator, and adds its high-band residual to a
// band-limited 3x interpolation of the input.
bool ltx2_audio_extend(struct ltx2_audio_vae * a, const float * pcm16, int n_frames16,
                       float ** pcm_out, int * n_frames_out);

// The whole chain. Free with ltx2_free_audio.
bool ltx2_audio_decode(struct ltx2_audio_vae * a, struct ggml_tensor * latent,
                       struct llama_audio ** out);
void ltx2_free_audio(struct llama_audio * audio);
double ltx2_audio_duration(const struct llama_audio * audio);

// Attach to a model context so the contract signature works.
bool ltx2_attach_audio_vae(struct ltx2_ctx * ctx, const char * path);
struct ltx2_audio_vae * ltx2_audio_vae_of(struct ltx2_ctx * ctx);

// The signature the plan names. `*pcm` is INTERLEAVED and `*n_samples` counts
// interleaved floats, not frames -- use ltx2_audio_decode if you want the
// frame count and duration without dividing by the channel count yourself.
bool ltx2_decode_audio(struct ltx2_ctx * ctx, struct ggml_tensor * latent,
                       float ** pcm, int * n_samples, int * sample_rate);

// ---- export headroom ------------------------------------------------------

// The peak ceiling every export normalises DOWN to, as a linear amplitude.
// -1.0 dBFS. See ltx2_audio_export_gain for why this number and not 0.
#define LTX2_AUDIO_EXPORT_CEILING 0.891250938f

// The gain an EXPORT should apply to `samples`, given `n` interleaved floats.
//
// This is a final export step. It runs AFTER the decode chain, on the buffer
// the chain produced, and changes nothing inside it: the VAE / vocoder / BWE
// agreement with the reference (0.000000 / 1.4e-5 / 3.2e-5) is a property of
// `samples`, and this function only reads them.
//
// THE RULE, in full:
//
//     peak = max |samples[i]|
//     if peak >= 1.0   ->  LTX2_AUDIO_EXPORT_CEILING / peak      (always < 1)
//     else             ->  1.0 exactly
//
// It is an ATTENUATION-ONLY rule with a hard trigger at full scale.
//
// * Why trigger at 1.0 and not at the ceiling. The reference's only amplitude
//   operation is `clamp(residual + skip, +-1)` at the end of the BWE, so a
//   decoded buffer's peak is at most 1.0 and a peak of exactly 1.0 means that
//   clamp fired -- i.e. the track IS clipped. Triggering there means "normalise
//   what clipped, leave what did not alone", so a render peaking at 0.96 comes
//   out of the WAV writer bit-identical to what the decoder produced.
// * Why never a gain above 1. A quiet track is left untouched, so nothing is
//   amplified into its own noise floor, and -- load-bearing for the fleet
//   verifier -- normalisation can only ever LOWER an RMS. `check_audio`'s
//   0.005 floor therefore cannot be passed by a near-silent track BECAUSE of
//   this rule; a silent track stays silent.
// * Why -1.0 dBFS. Two reasons, and neither is taste. (i) The mp4 path now runs
//   this same audio through AAC, and a lossy codec's reconstruction overshoots
//   its input; a track pinned at 0 dBFS clips on decode in the player even
//   though the file is legal. One dB is the conventional true-peak margin for
//   exactly that. (ii) It is 0.999 dB, small enough that the level RELATIONSHIP
//   between renders survives -- a loud render stays ~9 dB above a quiet one, so
//   the level remains a readable diagnostic of the latent.
//
// WHAT THIS DOES NOT DO, stated because the number it produces looks better
// than the audio is: the flat tops the model's own clamp put in the waveform
// are NOT restored. Attenuating a clipped signal moves the clipping off full
// scale; it does not undo it. Zero clipped samples in the exported file after
// this rule means "nothing is pinned at full scale", NOT "the distortion is
// gone". The distortion is upstream, in the latent, and is still there.
float ltx2_audio_export_gain(const float * samples, size_t n);

// ---- serialisation for the Task 9 server contract -------------------------

// 16-bit PCM RIFF/WAVE. Applies ltx2_audio_export_gain. Returns a fresh malloc
// and sets *n_bytes; free() it.
unsigned char * ltx2_audio_to_wav(const struct llama_audio * audio, size_t * n_bytes);
// The same, base64'd into a fresh NUL-terminated malloc. free() it.
char * ltx2_audio_to_wav_base64(const struct llama_audio * audio);

// ---- graph primitives, exposed because they are what the tests bite on ----

// Replicate-pad [T, C] along T.
struct ggml_tensor * ltx2_audio_pad_replicate(
    struct ggml_context * ctx, struct ggml_tensor * x, int left, int right);

// The anti-aliased activation's two halves, for a filter shared by every
// channel (this checkpoint's 400 resample filters are bit-identical, which the
// loader checks). `filt` is the stored 12-tap kernel, ne = [K, 1, 1].
// up: [T, C] -> [2T, C] with replicate edges; down: [2T, C] -> [T, C].
struct ggml_tensor * ltx2_audio_antialias_up(
    struct ggml_context * ctx, struct ggml_tensor * x, struct ggml_tensor * up_kernel);
struct ggml_tensor * ltx2_audio_antialias_down(
    struct ggml_context * ctx, struct ggml_tensor * x, struct ggml_tensor * filt);

// x + (1/(beta+1e-9)) * sin(alpha*x)^2, with alpha/beta exponentiated first
// when `logscale`. `alpha`/`beta` are [C].
struct ggml_tensor * ltx2_audio_snake_beta(
    struct ggml_context * ctx, struct ggml_tensor * x,
    struct ggml_tensor * alpha, struct ggml_tensor * beta, int logscale);

// ConvTranspose1d with PyTorch's `padding` semantics (GGML's own asserts
// p0 == 0, so this runs it unpadded and trims `pad` from each end).
struct ggml_tensor * ltx2_audio_conv_transpose_1d(
    struct ggml_context * ctx, struct ggml_tensor * x,
    struct ggml_tensor * w, struct ggml_tensor * b, int stride, int pad);

// The polyphase kernel the up-sampler needs, built from a stored 12-tap
// filter: ne [K/2+1, 1, 2]. Exposed so a test can check it against the filter.
struct ggml_tensor * ltx2_audio_build_up_kernel(
    struct ggml_context * ctx, const float * filt, int k);

// Band-limited integer-ratio interpolation, on the CPU: `n` frames of `ch`
// interleaved channels -> n*ratio frames. Unity DC gain by construction (the
// weights of every output phase are normalised to sum to 1).
void ltx2_audio_interpolate(const float * in, int n, int ch, int ratio, float * out);

// ---------------------------------------------------------------------------
// TaylorSeer Step Forecasting (Video + Synchronized Audio DiT Residuals)
//
// Finite-difference Taylor series extrapolation (Order 1 / 2 / 3) over DiT
// velocity/residual trajectories, shared identically by the video and audio
// streams so audio-video sync cannot drift across extrapolated steps.
//
// Strict Anchor Invariant:
//   Exact full DiT evaluation is ALWAYS performed at:
//     - step == 0
//     - step == 1
//     - step == 2 (when order >= 3)
//     - step == n_steps - 1 (final refinement step)
// ---------------------------------------------------------------------------

enum ltx2_taylor_profile {
    LTX2_TAYLOR_OFF      = 0,  // exact every step (order 0, interval 1)
    LTX2_TAYLOR_QUALITY  = 1,  // order 2, interval 2
    LTX2_TAYLOR_BALANCED = 2,  // order 2, interval 3
    LTX2_TAYLOR_TURBO    = 3,  // order 3, interval 4
};

struct ltx2_taylor_config {
    enum ltx2_taylor_profile profile;
    int order;      // 0 (off), 1, 2, or 3
    int interval;   // 1 (off), 2, 3, or 4
};

struct ltx2_taylor_telemetry {
    int   n_steps;
    int   steps_computed;
    int   steps_extrapolated;
    float effective_speedup_est;
};

struct ltx2_taylor_state;

// Parse profile string ("off", "quality", "balanced", "turbo", case-insensitive).
// Returns false on unknown or null strings without modifying *out.
bool ltx2_taylor_profile_from_str(const char * name, enum ltx2_taylor_profile * out);
const char * ltx2_taylor_profile_name(enum ltx2_taylor_profile profile);

// Reads LLAMA_LTX2_TAYLOR_PROFILE env var; defaults to LTX2_TAYLOR_OFF.
enum ltx2_taylor_profile ltx2_taylor_profile_from_env(void);

struct ltx2_taylor_config ltx2_taylor_config_for_profile(enum ltx2_taylor_profile profile);
struct ltx2_taylor_config ltx2_taylor_config_make(int order, int interval);

// Context-scoped TaylorSeer profile & telemetry (zero process-global mutable state).
void ltx2_set_taylor_profile(struct ltx2_ctx * ctx, enum ltx2_taylor_profile profile);
enum ltx2_taylor_profile ltx2_taylor_profile_of(const struct ltx2_ctx * ctx);
struct ltx2_taylor_telemetry ltx2_taylor_telemetry_of(const struct ltx2_ctx * ctx);
void ltx2_set_taylor_telemetry(struct ltx2_ctx * ctx, struct ltx2_taylor_telemetry telemetry);

// Effective GPU block-sparse top-K ratio for a DiT denoising step at noise
// level `sigma` (in [0, 1]). Returns 1.0f (100% dense attention) on structural
// anchor steps 0..1 where global scene composition locks in, and `base_topk_ratio`
// on middle/refinement steps so sparse attention preserves >= 22-25 dB PSNR.
float ltx2_sparse_attn_topk_for_sigma(float sigma, enum ltx2_sigma_sampler sampler, float base_topk_ratio);

// Online ConvRot orthogonal activation rotation (SplitMix64 Rademacher signs +
// orthonormal FWHT) matching convert_ltx2_to_gguf.py --quant convrot_int8 bit-for-bit.
// Transforms each row of `x` [n_rows, K] in-place so (W * Q) @ (Q^T * x) == W @ x.
bool ltx2_apply_convrot_f32(float * x, int64_t n_rows, int64_t K, int block_size);
int  ltx2_convrot_block_of(const struct ltx2_ctx * ctx);

// Strict anchor & interval schedule predicate.
bool ltx2_taylor_should_compute(const struct ltx2_taylor_config * cfg,
                                int step, int n_steps, int last_computed_step);

// Callback for evaluating an exact DiT denoising step (video + audio velocities).
typedef bool (*ltx2_denoise_eval_fn)(
    int step, float t_coord,
    float * vid_vel, size_t n_vid,
    float * aud_vel, size_t n_aud,
    void * user_data);

// Execute one step of a TaylorSeer-accelerated denoising loop: invokes `eval_fn`
// and records exact residuals on anchor/refresh steps, or extrapolates both
// video and audio velocities on skipped steps without calling `eval_fn`.
bool ltx2_taylor_step(struct ltx2_taylor_state * st,
                      int step, float t_coord,
                      float * vid_vel, size_t n_vid,
                      float * aud_vel, size_t n_aud,
                      ltx2_denoise_eval_fn eval_fn,
                      void * user_data,
                      bool * was_extrapolated_out);

// Compute finite-difference / Newton-Taylor interpolation weights w[0..n_knots-1]
// for evaluating the degree-(n_knots-1) polynomial through knot coordinates
// t_knots[0..n_knots-1] at target coordinate t_target. Returns true on success.
bool ltx2_taylor_compute_weights(const float * t_knots, int n_knots, float t_target, float * weights_out);

// Synchronized video + audio TaylorSeer state over a single denoising trajectory.
struct ltx2_taylor_state * ltx2_taylor_state_create(struct ltx2_taylor_config cfg,
                                                    int n_steps,
                                                    size_t video_elems,
                                                    size_t audio_elems);
void ltx2_taylor_state_free(struct ltx2_taylor_state * st);
void ltx2_taylor_state_reset(struct ltx2_taylor_state * st, int n_steps);

bool ltx2_taylor_state_should_compute(const struct ltx2_taylor_state * st, int step);

// Record an exact DiT step output (video + optional audio) at `step` and coordinate `t_coord`.
bool ltx2_taylor_state_record(struct ltx2_taylor_state * st,
                              int step, float t_coord,
                              const float * video_res, size_t n_video,
                              const float * audio_res, size_t n_audio);

// Extrapolate the DiT residual at `step` and coordinate `t_coord` for both video and audio.
// Returns false if `step` must be computed exactly (anchor or insufficient history).
bool ltx2_taylor_state_forecast(struct ltx2_taylor_state * st,
                                int step, float t_coord,
                                float * video_out, size_t n_video,
                                float * audio_out, size_t n_audio);

struct ltx2_taylor_telemetry ltx2_taylor_state_telemetry(const struct ltx2_taylor_state * st);

// Audio-stream TaylorSeer extrapolation helper (implemented in llama-ltx2-audio.cpp)
// using the exact knot weights shared with the video stream to guarantee A/V sync.
bool ltx2_audio_taylor_extrapolate(const float * const * history_ptrs,
                                   const float * weights,
                                   int n_knots,
                                   size_t n_audio,
                                   float * audio_out);

#ifdef __cplusplus
}
#endif
