// LTX-2.5 audio/video transformer primitives.
//
// Conventions follow src/llama-dit.cpp (dit_build_attention /
// dit_build_cross_attention / dit_build_wan_block): tensors are
// [hidden, seq, batch] with ne[0] fastest, weights are ggml-order
// [in_dim, out_dim], attention permutes to [head_dim, seq, heads, batch],
// and the flash path uses ggml_flash_attn_ext with GGML_PREC_F32.

#include "llama-ltx2.h"
#include "llama-ltx2-gpu.h"
#include "llama-lora.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <algorithm>
#include <vector>

// Cast a weight to F32 when it is stored in a narrower/quantized type.
// Mirrors dit_ensure_f32 in llama-dit.cpp.
static struct ggml_tensor * ltx2_ensure_f32(struct ggml_context * ctx, struct ggml_tensor * t) {
    if (t && t->type != GGML_TYPE_F32) {
        return ggml_cast(ctx, t, GGML_TYPE_F32);
    }
    return t;
}

// Canonical SplitMix64 Rademacher sign + orthonormal FWHT online activation rotation
// matching convert_ltx2_to_gguf.py --quant convrot_int8 bit-for-bit.
static constexpr uint64_t LTX2_CONVROT_SEED = 0x4C54583243524F54ULL; // 'LTX2CROT'

static inline float ltx2_convrot_sign(int i) {
    uint64_t z = LTX2_CONVROT_SEED + (uint64_t) i;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return (z & 1ULL) ? -1.0f : 1.0f;
}

bool ltx2_apply_convrot_f32(float * x, int64_t n_rows, int64_t K, int block_size) {
    if (!x || n_rows <= 0 || K <= 0 || (K % 32) != 0) {
        return false;
    }
    int rot_blk = (block_size >= 32 && (block_size & (block_size - 1)) == 0 && (K % block_size) == 0)
        ? block_size
        : 32;
    if ((K % rot_blk) != 0) {
        return false;
    }
    std::vector<float> signs((size_t) rot_blk);
    for (int i = 0; i < rot_blk; ++i) {
        signs[(size_t) i] = ltx2_convrot_sign(i);
    }
    const float norm = 1.0f / std::sqrt((float) rot_blk);
    const int64_t n_blocks = K / rot_blk;

    for (int64_t r = 0; r < n_rows; ++r) {
        float * row = x + r * K;
        for (int64_t b = 0; b < n_blocks; ++b) {
            float * blk = row + b * rot_blk;
            for (int i = 0; i < rot_blk; ++i) {
                blk[i] *= signs[(size_t) i];
            }
            for (int h = 1; h < rot_blk; h <<= 1) {
                const int step = h << 1;
                for (int j = 0; j < rot_blk; j += step) {
                    for (int k = 0; k < h; ++k) {
                        const float u = blk[j + k];
                        const float v = blk[j + k + h];
                        blk[j + k]     = u + v;
                        blk[j + k + h] = u - v;
                    }
                }
            }
            for (int i = 0; i < rot_blk; ++i) {
                blk[i] *= norm;
            }
        }
    }
    return true;
}

static void ltx2_convrot_custom_op(struct ggml_tensor * dst,
                                   const struct ggml_tensor * a,
                                   int ith, int nth, void * userdata) {
    const int block_size = (int) (intptr_t) userdata;
    const int64_t K      = a->ne[0];
    const int64_t n_rows = ggml_nelements(a) / K;
    const int64_t r0 = (n_rows * ith) / nth;
    const int64_t r1 = (n_rows * (ith + 1)) / nth;
    if (r0 >= r1) { return; }
    const float * src_f = (const float *) a->data + r0 * K;
    float       * dst_f = (float *) dst->data + r0 * K;
    std::memcpy(dst_f, src_f, (size_t) (r1 - r0) * (size_t) K * sizeof(float));
    ltx2_apply_convrot_f32(dst_f, r1 - r0, K, block_size);
}

static struct ggml_tensor * ltx2_apply_convrot_tensor(
        struct ggml_context * ctx,
        struct ggml_tensor  * x,
        int convrot_block) {
    if (convrot_block <= 0 || !x || (x->ne[0] % 32) != 0) {
        return x;
    }
    struct ggml_tensor * x_f32 = (x->type == GGML_TYPE_F32 && ggml_is_contiguous(x))
        ? x
        : ggml_cont(ctx, ltx2_ensure_f32(ctx, x));
    return ggml_map_custom1(ctx, x_f32, ltx2_convrot_custom_op,
                            GGML_N_TASKS_MAX, (void *) (intptr_t) convrot_block);
}

// y = W x + (scale * B A x) + b, supporting dense weights, ConvRot rotated Q8_0
// weights (with online orthogonal activation rotation), LittleBit 1-bit dual-path
// weights (GGML_OP_LITTLEBIT_MUL_MAT[_RES]), and runtime unmerged LoRA deltas.
static struct ggml_tensor * ltx2_linear_ex(
    struct ggml_context * ctx,
    struct ggml_tensor  * x,
    struct ggml_tensor  * weight,
    const struct ltx2_lb_weight  * lb,
    const struct ltx2_lora_delta * lora,
    struct ggml_tensor  * bias,
    int convrot_block = 0
) {
    struct ggml_tensor * y = nullptr;
    if (lb && lb->custom_fn) {
        y = lb->custom_fn(ctx, x, lb->custom_data);
    } else if (lb && lb->pri.u_sign) {
        if (lb->d_in > 0 && lb->d_in != x->ne[0]) {
            fprintf(stderr, "ltx2_linear_ex LB SHAPE MISMATCH: d_in=%lld x_ne=[%d,%d,%d,%d]\n",
                (long long) lb->d_in,
                (int) x->ne[0], (int) x->ne[1], (int) x->ne[2], (int) x->ne[3]);
        }
        const int64_t seq   = x->ne[1];
        const int64_t batch = (ggml_n_dims(x) >= 3) ? x->ne[2] : 1;
        struct ggml_tensor * x2 = x;
        if (x2->type != GGML_TYPE_F32 || !ggml_is_contiguous(x2)) {
            x2 = ggml_cont(ctx, ltx2_ensure_f32(ctx, x2));
        }
        if (x2->ne[2] != 1 || x2->ne[3] != 1) {
            x2 = ggml_reshape_2d(ctx, x2, x2->ne[0], ggml_nelements(x2) / x2->ne[0]);
        }
        const struct ltx2_lb_path & p = lb->pri;
        const struct ltx2_lb_path & r = lb->res;
        const int act_bits = (lb->act_bits == 4 || lb->act_bits == 6 || lb->act_bits == 8) ? lb->act_bits : 16;
        bool use_fused = false;
        if (r.u_sign && act_bits == 16 && !getenv("LLAMA_LITTLEBIT_UNFUSED")) {
            struct ggml_tensor * fused = ggml_littlebit_mul_mat_res(ctx, p.u_sign, x2, p.v_sign, p.h, p.g, p.l,
                                                                    r.u_sign, r.v_sign, r.h, r.g, r.l);
            if (!p.u_sign->buffer) {
                y = fused;
                use_fused = true;
            } else {
                ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(p.u_sign->buffer));
                if (!dev || ggml_backend_dev_supports_op(dev, fused)) {
                    y = fused;
                    use_fused = true;
                }
            }
        }
        if (!use_fused) {
            y = ggml_littlebit_mul_mat(ctx, p.u_sign, x2, p.v_sign, p.h, p.g, p.l);
            if (act_bits != 16) {
                ggml_littlebit_set_act_bits(y, act_bits);
            }
            if (r.u_sign) {
                struct ggml_tensor * yr = ggml_littlebit_mul_mat(ctx, r.u_sign, x2, r.v_sign, r.h, r.g, r.l);
                if (act_bits != 16) {
                    ggml_littlebit_set_act_bits(yr, act_bits);
                }
                y = ggml_add(ctx, y, yr);
            }
        }
        if (batch > 1) {
            y = ggml_reshape_3d(ctx, y, y->ne[0], seq, batch);
        }
    } else {
        if (!weight) {
            fprintf(stderr, "ltx2_linear: NULL weight pointer! x_ne=[%d,%d,%d,%d]\n",
                (int) x->ne[0], (int) x->ne[1], (int) x->ne[2], (int) x->ne[3]);
            return x;
        }
        if (weight->ne[0] != x->ne[0]) {
            fprintf(stderr, "ltx2_linear SHAPE MISMATCH: weight=%s [%d,%d] x_ne=[%d,%d,%d,%d]\n",
                weight->name, (int) weight->ne[0], (int) weight->ne[1],
                (int) x->ne[0], (int) x->ne[1], (int) x->ne[2], (int) x->ne[3]);
        }
        struct ggml_tensor * x_mm = x;
        if (convrot_block > 0 && weight->type == GGML_TYPE_Q8_0) {
            // ConvRot Q8_0 weights store W' = W @ Q; rotate activations x' = Q^T @ x online
            // so (W @ Q) @ (Q^T @ x) == W @ x with zero outlier distortion.
            x_mm = ltx2_apply_convrot_tensor(ctx, x, convrot_block);
        }
        y = ggml_mul_mat(ctx, weight, x_mm);
    }

    if (lora && lora->a && lora->b && lora->scale != 0.0f) {
        struct ggml_tensor * la = ggml_mul_mat(ctx, ltx2_ensure_f32(ctx, lora->a), x);
        struct ggml_tensor * d  = ggml_mul_mat(ctx, ltx2_ensure_f32(ctx, lora->b), la);
        if (lora->scale != 1.0f) {
            d = ggml_scale(ctx, d, lora->scale);
        }
        y = ggml_add(ctx, y, d);
    }
    if (bias) {
        y = ggml_add(ctx, y, ltx2_ensure_f32(ctx, bias));
    }
    return y;
}

// y = W x + b. Mirrors dit_linear (without the precision-scaling path, which
// LTX-2.5 does not use).
static struct ggml_tensor * ltx2_linear(
    struct ggml_context * ctx,
    struct ggml_tensor  * x,
    struct ggml_tensor  * weight,
    struct ggml_tensor  * bias
) {
    return ltx2_linear_ex(ctx, x, weight, nullptr, nullptr, bias);
}

// RMS norm on Q/K. LTX-2.5 stores full-width norm weights ([inner_dim]) like
// Wan; the per-head form ([head_dim], as in FLUX/SD3) is handled too so this
// stays correct if a future checkpoint switches.
static struct ggml_tensor * ltx2_qk_norm(
    struct ggml_context * ctx,
    struct ggml_tensor  * x,
    struct ggml_tensor  * weight,
    int   n_heads,
    int   head_dim,
    float eps,
    int   mode
) {
    if (!weight) {
        return x;
    }

    if (weight->ne[0] == x->ne[0] && mode != LTX2_QK_NORM_PER_HEAD) {
        // Full-width RMSNorm over the whole projected vector.
        return ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), ltx2_ensure_f32(ctx, weight));
    }

    if (weight->ne[0] == x->ne[0]) {
        // PER_HEAD with a full-width weight: reduce the mean square over each
        // head's own head_dim channels, then apply the full-width gains. The
        // reshape is exact rather than a reinterpretation -- x is
        // [n_heads*head_dim, seq, batch] with the head axis SLOWER than the
        // channel axis inside a token, so head_dim-sized rows are contiguous.
        const int64_t seq   = x->ne[1];
        const int64_t batch = (ggml_n_dims(x) >= 3) ? x->ne[2] : 1;

        struct ggml_tensor * r = ggml_reshape_2d(ctx, x, head_dim, n_heads * seq * batch);
        r = ggml_rms_norm(ctx, r, eps);
        r = (batch > 1) ? ggml_reshape_3d(ctx, r, x->ne[0], seq, batch)
                        : ggml_reshape_2d(ctx, r, x->ne[0], seq);
        return ggml_mul(ctx, r, ltx2_ensure_f32(ctx, weight));
    }

    // Per-head RMSNorm: fold heads into rows so rms_norm normalizes per head.
    const int64_t seq   = x->ne[1];
    const int64_t batch = (ggml_n_dims(x) >= 3) ? x->ne[2] : 1;

    struct ggml_tensor * r = ggml_reshape_2d(ctx, x, head_dim, n_heads * seq * batch);
    r = ggml_rms_norm(ctx, r, eps);
    r = ggml_mul(ctx, r, ltx2_ensure_f32(ctx, weight));
    if (batch > 1) {
        return ggml_reshape_3d(ctx, r, x->ne[0], seq, batch);
    }
    return ggml_reshape_2d(ctx, r, x->ne[0], seq);
}

// Apply precomputed RoPE tables to a [hidden, seq, batch] tensor.
//
// Transcribed from dit_apply_rope_native in src/llama-dit.cpp: pairs are
// interleaved within each head (x[h*head_dim + 2*j + {0,1}]), so the rotation
// is done by splitting the pair axis out, rotating, and folding it back.
// The 3D-vs-1D axis split lives in the cos/sin tables themselves; ltx2_rope
// carries the split metadata so the caller can build either modality's tables.
//
// Returns nullptr if the tables do not fit the tensor. That is deliberate and
// the caller must propagate it: skipping the rotation and carrying on would
// produce an asymmetrically-rotated attention -- Q rotated, K not -- that is
// wrong but entirely plausible-looking, and in a real pipeline the only
// evidence would be a stderr line nobody reads.
static struct ggml_tensor * ltx2_apply_rope(
    struct ggml_context * ctx,
    struct ggml_tensor  * x,
    const struct ltx2_rope * rope,
    int n_heads,
    int head_dim
) {
    if (!rope || !rope->cos || !rope->sin) {
        return x;
    }

    const int64_t hidden   = x->ne[0];
    const int64_t seq      = x->ne[1];
    const int64_t batch    = (ggml_n_dims(x) >= 3) ? x->ne[2] : 1;
    const int64_t half_dim = head_dim / 2;
    const int64_t SB       = seq * batch;

    // Two table widths are legal, and which one you have changes the meaning:
    //
    //   head_dim/2          one schedule, broadcast across every head;
    //   n_heads*head_dim/2  a schedule spanning the whole inner vector, so each
    //                       head sees a different slice of the spectrum.
    //
    // LTX uses the second: LTXVideoRotaryPosEmbed is constructed with
    // dim=inner_dim and applied to the flat [B, seq, inner] tensor before the
    // head unflatten (diffusers transformer_ltx.py:461, :89-95). The first form
    // is the conventional one and is kept because it costs nothing.
    const int64_t table_w = rope->cos->ne[0];
    const bool    full_w  = (table_w == half_dim * n_heads);
    if ((table_w != half_dim && !full_w) || rope->sin->ne[0] != table_w) {
        fprintf(stderr, "ltx2_apply_rope: table width (cos %d, sin %d) is neither head_dim/2 (%d) "
                        "nor n_heads*head_dim/2 (%d) -- REJECTED\n",
                (int) rope->cos->ne[0], (int) rope->sin->ne[0],
                (int) half_dim, (int) (half_dim * n_heads));
        return nullptr;
    }
    // The axis split has to add up. `n_axes` and `axis_dim` were carried through
    // Task 5 without ever being read, which meant a 3-axis video table whose
    // per-axis frequency counts did not tile the width would have been used
    // anyway -- every shape correct, every angle in the wrong channel. Checking
    // it here covers all callers, since every rotation goes through this
    // function.
    if (rope->n_axes < 1 || rope->n_axes > 3 || rope->pad_dim < 0) {
        fprintf(stderr, "ltx2_apply_rope: n_axes=%d pad_dim=%d is not a usable axis split "
                        "(1..3 axes, non-negative padding) -- REJECTED\n",
                rope->n_axes, rope->pad_dim);
        return nullptr;
    }
    {
        int64_t axis_sum = rope->pad_dim;
        for (int a = 0; a < rope->n_axes; a++) {
            if (rope->axis_dim[a] < 0) {
                axis_sum = -1;
                break;
            }
            axis_sum += rope->axis_dim[a];
        }
        if (axis_sum != table_w) {
            fprintf(stderr, "ltx2_apply_rope: axis split does not tile the table -- "
                            "pad %d + axis_dim{%d,%d,%d}[0..%d) = %lld, table width %lld -- REJECTED\n",
                    rope->pad_dim, rope->axis_dim[0], rope->axis_dim[1], rope->axis_dim[2],
                    rope->n_axes, (long long) axis_sum, (long long) table_w);
            return nullptr;
        }
    }
    if ((rope->cos->ne[1] != seq && rope->cos->ne[1] != SB) ||
        (rope->sin->ne[1] != rope->cos->ne[1])) {
        // Guards the cross-modal case: Q and K have different sequence lengths,
        // so one table cannot cover both. Q would be checked against seq_q and
        // rotated, K checked against seq_kv and skipped -- silently asymmetric.
        // A cross-attention caller that wants RoPE on the K side must pass
        // tables built for the K sequence.
        fprintf(stderr, "ltx2_apply_rope: table seq (cos %d, sin %d) matches neither seq (%d) "
                        "nor seq*batch (%d) -- REJECTED\n",
                (int) rope->cos->ne[1], (int) rope->sin->ne[1], (int) seq, (int) SB);
        return nullptr;
    }

    struct ggml_tensor * x_flat = (batch > 1) ? ggml_reshape_2d(ctx, x, hidden, SB) : x;

    struct ggml_tensor * cos_src = rope->cos;
    struct ggml_tensor * sin_src = rope->sin;
    if (batch > 1 && cos_src->ne[1] < SB) {
        struct ggml_tensor * tgt = ggml_new_tensor_2d(ctx, cos_src->type, table_w, SB);
        cos_src = ggml_repeat(ctx, cos_src, tgt);
        sin_src = ggml_repeat(ctx, sin_src, tgt);
    }

    // ---- THE PAIRING SWITCH ----
    //
    // The one place in the C++ where "which two channels form a rotary pair" is
    // decided; scripts/ltx2-reference.py has the matching one place. Both
    // branches land on the same [half_dim, n_heads, SB, 2] layout, so the
    // rotation below and the recombination further down are shared.
    //
    //   INTERLEAVED: channels (2j, 2j+1) within a head -- view as
    //                [2, half_dim, heads, SB] and move the pair axis last.
    //   SPLIT_HALF : channels (j, j+half_dim) within a head -- view as
    //                [half_dim, 2, heads, SB] and move the pair axis last.
    //
    // See the ltx2_rope_pairing comment in the header for why this is unsettled
    // and what `rope_type: "split"` in the DiT config probably means.
    const bool split_half = (rope->pairing == LTX2_ROPE_PAIR_SPLIT_HALF);
    struct ggml_tensor * x4d = split_half
        ? ggml_reshape_4d(ctx, x_flat, half_dim, 2, n_heads, SB)
        : ggml_reshape_4d(ctx, x_flat, 2, half_dim, n_heads, SB);
    struct ggml_tensor * xpc = split_half
        ? ggml_cont(ctx, ggml_permute(ctx, x4d, 0, 3, 1, 2))
        : ggml_cont(ctx, ggml_permute(ctx, x4d, 3, 0, 1, 2));

    const size_t plane_bytes = (size_t) half_dim * n_heads * SB * sizeof(float);
    struct ggml_tensor * x_re = ggml_view_3d(ctx, xpc, half_dim, n_heads, SB, xpc->nb[1], xpc->nb[2], 0);
    struct ggml_tensor * x_im = ggml_view_3d(ctx, xpc, half_dim, n_heads, SB, xpc->nb[1], xpc->nb[2], plane_bytes);

    // Broadcast form: [half_dim, SB] -> [half_dim, 1, SB], one schedule for all
    // heads. Full-width form: [half_dim*n_heads, SB] -> [half_dim, n_heads, SB],
    // which lines up element-for-element with x_re/x_im because the table's
    // fastest axis is the pair index within a head, the next is the head.
    const int64_t head_slots = full_w ? n_heads : 1;
    struct ggml_tensor * cos_b = ggml_reshape_3d(ctx, cos_src, half_dim, head_slots, SB);
    struct ggml_tensor * sin_b = ggml_reshape_3d(ctx, sin_src, half_dim, head_slots, SB);

    struct ggml_tensor * out_re = ggml_sub(ctx, ggml_mul(ctx, x_re, cos_b), ggml_mul(ctx, x_im, sin_b));
    struct ggml_tensor * out_im = ggml_add(ctx, ggml_mul(ctx, x_re, sin_b), ggml_mul(ctx, x_im, cos_b));

    struct ggml_tensor * combined = ggml_concat(ctx,
        ggml_reshape_4d(ctx, out_re, half_dim, n_heads, SB, 1),
        ggml_reshape_4d(ctx, out_im, half_dim, n_heads, SB, 1), 3);

    // Inverse of the pairing switch above: put the pair axis back where it came
    // from. INTERLEAVED -> [2, half_dim, heads, SB]; SPLIT_HALF -> [half_dim, 2,
    // heads, SB]. Both flatten to the original channel order.
    struct ggml_tensor * result = split_half
        ? ggml_cont(ctx, ggml_permute(ctx, combined, 0, 2, 3, 1))
        : ggml_cont(ctx, ggml_permute(ctx, combined, 1, 2, 3, 0));
    if (batch > 1) {
        return ggml_reshape_3d(ctx, result, hidden, seq, batch);
    }
    return ggml_reshape_2d(ctx, result, hidden, seq);
}

struct ggml_tensor * ltx2_build_attn_gate(
    struct ggml_context * ctx,
    struct ggml_tensor  * x,
    struct ggml_tensor  * gate_w,
    struct ggml_tensor  * gate_b
) {
    if (!gate_w) {
        return nullptr;
    }
    struct ggml_tensor * logits = ltx2_linear(ctx, x, gate_w, gate_b);
    // TWO times sigmoid, not sigmoid. diffusers 0.40
    // LTX2AudioVideoAttnProcessor.__call__ says it out loud:
    //
    //     # The factor of 2.0 is so that if the gates logits are zero-initialized
    //     # the initial gates are all 1
    //     gates = 2.0 * torch.sigmoid(gate_logits)
    //
    // The gate is centred on 1 (pass-through at init), NOT on 0.5. Plain
    // sigmoid halves the output of EVERY gated attention module -- all six per
    // block across 48 blocks, plus both connectors -- and the shipped gate
    // logits sit near zero, so the measured gates cluster around 0.5 and look
    // entirely plausible. That is what made this survive six investigations: the
    // magnitude deficit it produces is uniform, so nothing about the OUTPUT
    // looks locally wrong, only globally under-scaled.
    return ggml_scale(ctx, ggml_sigmoid(ctx, logits), 2.0f);
}

static bool ltx2_sparse_attn_env_enabled() {
    const char * e = std::getenv("LLAMA_LTX2_SPARSE_ATTN");
    return e && e[0] && e[0] != '0';
}

static float ltx2_sparse_attn_topk_ratio() {
    const char * e = std::getenv("LLAMA_LTX2_SPARSE_TOPK");
    if (e && e[0]) {
        char * end = nullptr;
        const float v = std::strtof(e, &end);
        if (end != e && std::isfinite(v) && v > 0.0f && v <= 1.0f) {
            return v;
        }
    }
    return 0.65f;
}

// Thread-local scoped sparse attention gate set per denoising step and suppressed
// inside the text embeddings connector (never prune prompt conditioning tokens).
struct ltx2_sparse_step_scope {
    static thread_local bool  allow_sparse;
    static thread_local float step_topk_override;

    bool  prev_allow;
    float prev_ratio;

    ltx2_sparse_step_scope(bool allow, float topk_override = -1.0f)
        : prev_allow(allow_sparse), prev_ratio(step_topk_override) {
        allow_sparse       = allow;
        step_topk_override = topk_override;
    }
    ~ltx2_sparse_step_scope() {
        allow_sparse       = prev_allow;
        step_topk_override = prev_ratio;
    }
};

thread_local bool  ltx2_sparse_step_scope::allow_sparse       = true;
thread_local float ltx2_sparse_step_scope::step_topk_override = -1.0f;

// Thread-local active TaylorSeer step context so denoise steps automatically
// tighten stacked TaylorSeer + SPARSE_ATTN anchor top-K without process-global
// races or signature changes.
struct ltx2_active_taylor_hint {
    const struct ltx2_taylor_state * owner             = nullptr;
    enum ltx2_taylor_profile         profile           = LTX2_TAYLOR_OFF;
    int                              n_steps           = 0;
    int                              last_checked_step = -1;
};

static thread_local ltx2_active_taylor_hint g_tl_taylor_hint = {};

float ltx2_stacked_taylor_sparse_topk(float base_topk,
                                      int   taylor_profile,
                                      int   step,
                                      int   n_steps,
                                      float sigma) {
    if (base_topk >= 0.999f || taylor_profile == (int) LTX2_TAYLOR_OFF) {
        return base_topk;
    }
    if (n_steps > 0 && n_steps <= 12) {
        // Final refinement step (N-1, e.g. step 7 of 8-step LinearQuadratic with
        // dt = 0.4219 = 42% of the trajectory) has no later step to recover from
        // sparse approximation error: keep it 100% dense (still running our fast
        // F16 KV FlashAttention path!).
        if (step >= n_steps - 1 || (step < 0 && sigma <= 0.50f)) {
            return 1.0f;
        }
        // Intermediate late anchor steps (e.g. steps 5 & 6 in stacked turbo+sparse,
        // step 6 in balanced) cover 48.7% of the 8-step LinearQuadratic trajectory:
        // raise the sparse top-K floor to 0.80 (+15% over base 0.65) so stacked
        // turbo+sparse lifts live MP4 PSNR cleanly above >= 22.5-23.5 dB while
        // preserving sparse KV compaction.
        return std::max(base_topk, 0.80f);
    }
    return base_topk;
}

static float ltx2_resolve_step_sparse_topk(float timestep,
                                           enum ltx2_sigma_sampler sampler,
                                           enum ltx2_taylor_profile ctx_prof) {
    const float base = ltx2_sparse_attn_topk_for_sigma(
        timestep, sampler, ltx2_sparse_attn_topk_ratio());
    if (base >= 0.999f) {
        return base;
    }
    if (g_tl_taylor_hint.owner != nullptr && g_tl_taylor_hint.profile != LTX2_TAYLOR_OFF) {
        return ltx2_stacked_taylor_sparse_topk(
            base, (int) g_tl_taylor_hint.profile,
            g_tl_taylor_hint.last_checked_step, g_tl_taylor_hint.n_steps, timestep);
    }
    const enum ltx2_taylor_profile eff_prof =
        (ctx_prof != LTX2_TAYLOR_OFF) ? ctx_prof : ltx2_taylor_profile_from_env();
    if (eff_prof != LTX2_TAYLOR_OFF) {
        return ltx2_stacked_taylor_sparse_topk(base, (int) eff_prof, -1, 8, timestep);
    }
    return base;
}

float ltx2_sparse_attn_topk_for_sigma(float sigma, enum ltx2_sigma_sampler sampler, float base_topk_ratio) {
    const float base = std::isfinite(base_topk_ratio) ? std::clamp(base_topk_ratio, 0.05f, 1.0f) : 0.65f;
    if (base >= 0.999f) {
        return 1.0f;
    }
    // Preserve 100% dense attention on high-noise structural anchor steps where
    // global scene composition and motion trajectory lock in (Sparse VideoGen2):
    //   - LinearQuadratic / Distilled 8-step: steps 0..4 have sigma in
    //     [1.000, 0.99375, 0.9875, 0.98125, 0.975] >= 0.950 -> 100% dense;
    //     refinement steps 5..7 (sigma <= 0.9094, incl. turbo's {5, 7}) run sparse.
    //   - Uniform 8-step: step 0 = 1.000, step 1 = 0.875 >= 0.850 -> 100% dense;
    //     steps 2..7 (sigma <= 0.750) run sparse.
    const float dense_sigma_threshold =
        (sampler == LTX2_SIGMA_UNIFORM) ? 0.850f : 0.950f;
    if (sigma >= dense_sigma_threshold) {
        return 1.0f;
    }
    return base;
}

// GPU-native block-sparse top-K KV compaction + Flash Attention graph builder.
// Executes 100% on-device on Vulkan0, KILN0, CUDA, Metal, and CPU with ZERO
// CPU-only GGML_OP_MAP_CUSTOM3 nodes:
//   1. Always retains leading guard/anchor blocks verbatim (never pruned).
//   2. Pools remaining K blocks into block centroids and Q into multi-probe
//      temporal/chunk centroids, scoring blocks by mean softmax attention mass.
//   3. Gathers top-K salient KV blocks per head via ggml_top_k + ggml_get_rows,
//      concatenates with guard blocks, and runs native ggml_flash_attn_ext.
struct ggml_tensor * ltx2_build_gpu_sparse_attention_graph(
    struct ggml_context * ctx,
    struct ggml_tensor  * q,
    struct ggml_tensor  * k,
    struct ggml_tensor  * v,
    float scale,
    float topk_ratio,
    bool  use_flash_attn
) {
    const int64_t head_dim = q->ne[0];
    const int64_t seq_q    = q->ne[1];
    const int64_t n_heads  = q->ne[2];
    const int64_t batch    = q->ne[3];
    const int64_t seq_kv   = k->ne[1];
    const int64_t inner    = head_dim * n_heads;

    auto run_attn = [&](struct ggml_tensor * qa,
                        struct ggml_tensor * ka,
                        struct ggml_tensor * va) -> struct ggml_tensor * {
        if (use_flash_attn) {
            struct ggml_tensor * kf = (ka->type == GGML_TYPE_F16) ? ka : ggml_cast(ctx, ka, GGML_TYPE_F16);
            struct ggml_tensor * vf = (va->type == GGML_TYPE_F16) ? va : ggml_cast(ctx, va, GGML_TYPE_F16);
            struct ggml_tensor * out = ggml_flash_attn_ext(ctx, qa, kf, vf, nullptr, scale, 0.0f, 0.0f);
            ggml_prec_set_acc(out, GGML_PREC_F32);
            return ggml_reshape_3d(ctx, out, inner, seq_q, batch);
        }
        struct ggml_tensor * qc = ggml_cont(ctx, qa);
        struct ggml_tensor * kc = ggml_cont(ctx, ka);
        struct ggml_tensor * qs = ggml_scale(ctx, qc, scale);
        struct ggml_tensor * scores = ggml_soft_max(ctx, ggml_mul_mat(ctx, kc, qs));
        struct ggml_tensor * out = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, va)), scores);
        out = ggml_permute(ctx, out, 0, 2, 1, 3);
        out = ggml_cont(ctx, out);
        return ggml_reshape_3d(ctx, out, inner, seq_q, batch);
    };

    const float ratio = std::isfinite(topk_ratio) ? std::clamp(topk_ratio, 0.05f, 1.0f) : 0.65f;
    if (ratio >= 0.999f || seq_kv < 32) {
        return run_attn(q, k, v);
    }

    // Pick a clean divisor block size so zero remainder tokens are dropped
    // (LTX-2.5 video latents have seq_kv = T*H*W divisible by 16 -> blk = 16).
    int64_t blk = 1;
    if (seq_kv >= 256 && (seq_kv % 16) == 0)     { blk = 16; }
    else if (seq_kv >= 64 && (seq_kv % 8) == 0)  { blk = 8; }
    else if (seq_kv >= 32 && (seq_kv % 4) == 0)  { blk = 4; }
    const int64_t n_blocks = seq_kv / blk;

    // Leading anchor/first-frame guard blocks (>= 3 anchor blocks when budget
    // allows, and 100% of frame-0 on 4-latent-frame 25f clips) are NEVER pruned.
    const int64_t k_target = (int64_t) std::llround((double) n_blocks * (double) ratio);
    int64_t n_guard_blocks = std::max<int64_t>(std::min<int64_t>(3, n_blocks - 2), n_blocks / 4);
    if (n_guard_blocks + 1 >= k_target) {
        n_guard_blocks = std::max<int64_t>(1, n_blocks / 8);
    }
    const int64_t n_rem_blocks = n_blocks - n_guard_blocks;
    const int64_t k_total = std::clamp<int64_t>(
        k_target,
        n_guard_blocks + 1,
        n_blocks);
    const int64_t k_rem = k_total - n_guard_blocks;
    if (n_rem_blocks <= 1 || k_rem <= 0 || k_rem >= n_rem_blocks) {
        return run_attn(q, k, v);
    }

    // Slice guard and candidate blocks directly from k/v without copying full Q/K/V first.
    struct ggml_tensor * q_f32 = ltx2_ensure_f32(ctx, q);
    struct ggml_tensor * k_f32 = ltx2_ensure_f32(ctx, k);
    struct ggml_tensor * v_f32 = ltx2_ensure_f32(ctx, v);

    const int64_t n_guard_tok    = n_guard_blocks * blk;
    const int64_t n_rem_tok      = n_rem_blocks * blk;
    const size_t  k_rem_byte_off = (size_t) n_guard_tok * k_f32->nb[1];
    const size_t  v_rem_byte_off = (size_t) n_guard_tok * v_f32->nb[1];

    struct ggml_tensor * k_guard = ggml_cont(ctx, ggml_view_4d(
        ctx, k_f32, head_dim, n_guard_tok, n_heads, batch, k_f32->nb[1], k_f32->nb[2], k_f32->nb[3], 0));
    struct ggml_tensor * v_guard = ggml_cont(ctx, ggml_view_4d(
        ctx, v_f32, head_dim, n_guard_tok, n_heads, batch, v_f32->nb[1], v_f32->nb[2], v_f32->nb[3], 0));
    struct ggml_tensor * k_cand = ggml_cont(ctx, ggml_view_4d(
        ctx, k_f32, head_dim, n_rem_tok, n_heads, batch, k_f32->nb[1], k_f32->nb[2], k_f32->nb[3], k_rem_byte_off));
    struct ggml_tensor * v_cand = ggml_cont(ctx, ggml_view_4d(
        ctx, v_f32, head_dim, n_rem_tok, n_heads, batch, v_f32->nb[1], v_f32->nb[2], v_f32->nb[3], v_rem_byte_off));

    // RoPE-phase-coherent candidate block representatives: averaging 2 adjacent
    // block-center tokens (dx = 1) avoids 3D-RoPE high-frequency cancellation that
    // full-block mean pooling causes, AND eliminates the full-tensor 4D transpose copy.
    struct ggml_tensor * k_cent = k_cand;
    if (blk >= 4) {
        const size_t off0  = (size_t) (blk / 2 - 1) * k_cand->nb[1];
        const size_t off1  = (size_t) (blk / 2)     * k_cand->nb[1];
        const size_t b_nb1 = (size_t) blk * k_cand->nb[1];
        struct ggml_tensor * km0 = ggml_cont(ctx, ggml_view_4d(
            ctx, k_cand, head_dim, n_rem_blocks, n_heads, batch, b_nb1, k_cand->nb[2], k_cand->nb[3], off0));
        struct ggml_tensor * km1 = ggml_cont(ctx, ggml_view_4d(
            ctx, k_cand, head_dim, n_rem_blocks, n_heads, batch, b_nb1, k_cand->nb[2], k_cand->nb[3], off1));
        k_cent = ggml_scale(ctx, ggml_add(ctx, km0, km1), 0.5f);
    } else if (blk > 1) {
        const int64_t hb = n_heads * batch;
        struct ggml_tensor * k4 = ggml_reshape_4d(ctx, k_cand, head_dim, blk, n_rem_blocks, hb);
        k4 = ggml_cont(ctx, ggml_permute(ctx, k4, 1, 0, 2, 3));
        k4 = ggml_mean(ctx, k4);
        k_cent = ggml_reshape_4d(ctx, k4, head_dim, n_rem_blocks, n_heads, batch);
    }

    // RoPE-phase-coherent multi-frame query probes directly from q_f32 (zero full-Q
    // copy, zero 4D transpose). Probes sit at the same intra-block spatial phase
    // (x = blk / 2) across every temporal frame so local temporal neighbors score
    // constructively without 3D-RoPE phase cancellation.
    int64_t n_probes = 1;
    for (int64_t cand : { 8, 4, 2 }) {
        if (seq_q >= cand && (seq_q % cand) == 0) {
            n_probes = cand;
            break;
        }
    }
    const int64_t q_stride = seq_q / n_probes;
    const int64_t q_phase  = (blk >= 2 && (blk / 2) < q_stride) ? (blk / 2) : 0;
    struct ggml_tensor * q_probes = ggml_cont(ctx, ggml_view_4d(
        ctx, q_f32, head_dim, n_probes, n_heads, batch,
        (size_t) q_stride * q_f32->nb[1], q_f32->nb[2], q_f32->nb[3],
        (size_t) q_phase * q_f32->nb[1]));

    // Score candidate blocks via softmax-normalized probe attention mass:
    //   scores: [n_rem_blocks, n_probes, n_heads, batch]
    struct ggml_tensor * scores = ggml_mul_mat(ctx, k_cent, q_probes);
    struct ggml_tensor * probs  = ggml_soft_max(ctx, ggml_scale(ctx, scores, scale));

    struct ggml_tensor * blk_imp = nullptr;
    if (n_probes > 1) {
        struct ggml_tensor * pt = ggml_cont(ctx, ggml_transpose(ctx, probs)); // [n_probes, n_rem_blocks, H, B]
        blk_imp = ggml_reshape_3d(ctx, ggml_mean(ctx, pt), n_rem_blocks, n_heads, batch);
    } else {
        blk_imp = ggml_reshape_3d(ctx, probs, n_rem_blocks, n_heads, batch);
    }

    // Select top-k_rem block indices per head per batch: [k_rem, n_heads, batch] I32.
    struct ggml_tensor * topk_ids = ggml_top_k(ctx, blk_imp, (int) k_rem);

    // Gather entire KV blocks in one GPU get_rows pass:
    //   [head_dim * blk, n_rem_blocks, n_heads, batch] -> [head_dim * blk, k_rem, n_heads, batch]
    struct ggml_tensor * k_blk = ggml_reshape_4d(ctx, k_cand, head_dim * blk, n_rem_blocks, n_heads, batch);
    struct ggml_tensor * v_blk = ggml_reshape_4d(ctx, v_cand, head_dim * blk, n_rem_blocks, n_heads, batch);
    struct ggml_tensor * k_sel = ggml_reshape_4d(ctx, ggml_get_rows(ctx, k_blk, topk_ids), head_dim, k_rem * blk, n_heads, batch);
    struct ggml_tensor * v_sel = ggml_reshape_4d(ctx, ggml_get_rows(ctx, v_blk, topk_ids), head_dim, k_rem * blk, n_heads, batch);

    // Concatenate guard tokens + gathered top-K tokens along sequence dim 1.
    struct ggml_tensor * k_sparse = ggml_concat(ctx, k_guard, k_sel, 1);
    struct ggml_tensor * v_sparse = ggml_concat(ctx, v_guard, v_sel, 1);

    return run_attn(q_f32, k_sparse, v_sparse);
}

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
    const struct ltx2_rope * rope_k
) {
    const struct ltx2_rope * rope = rope_q;
    const int64_t seq_q  = x->ne[1];
    const int64_t batch  = (ggml_n_dims(x) >= 3) ? x->ne[2] : 1;
    const int64_t seq_kv = kv->ne[1];

    const float scale = 1.0f / sqrtf((float) head_dim);

    // Q from the query source, K/V from the key/value source. kv == x gives
    // self-attention; a different kv gives cross-attention. This is the only
    // difference between the six attention modules in an LTX-2.5 block.
    struct ggml_tensor * q = ltx2_linear_ex(ctx, x,  w->to_q, &w->to_q_lb, &w->to_q_lora, w->to_q_bias, w->convrot_block);
    struct ggml_tensor * k = ltx2_linear_ex(ctx, kv, w->to_k, &w->to_k_lb, &w->to_k_lora, w->to_k_bias, w->convrot_block);
    struct ggml_tensor * v = ltx2_linear_ex(ctx, kv, w->to_v, &w->to_v_lb, &w->to_v_lora, w->to_v_bias, w->convrot_block);

    const int64_t inner = q->ne[0];   // n_heads * head_dim

    // qk_norm: rms_norm, then RoPE. This order is fixed by the architecture and
    // is why RoPE takes a parameter here rather than being applied by the caller.
    q = ltx2_qk_norm(ctx, q, w->q_norm, n_heads, head_dim, norm_eps, w->qk_norm_mode);
    k = ltx2_qk_norm(ctx, k, w->k_norm, n_heads, head_dim, norm_eps, w->qk_norm_mode);

    // A rejected table is a hard failure, not a skipped rotation: one table
    // cannot serve both sides of a cross-attention, and quietly rotating Q
    // while leaving K alone is exactly the kind of wrong-but-running result
    // this unit is supposed to make impossible.
    // The reference takes the key's table from `key_rotary_emb if key_rotary_emb
    // is not None else query_rotary_emb`, which is exactly this: a null
    // rope_k means "one table serves both sides" (self-attention), a non-null
    // one is the cross-modal case where Q and K live on different sequences.
    q = ltx2_apply_rope(ctx, q, rope,                    n_heads, head_dim);
    k = ltx2_apply_rope(ctx, k, rope_k ? rope_k : rope,  n_heads, head_dim);
    if (!q || !k) {
        fprintf(stderr, "ltx2_build_gated_attention: RoPE tables do not fit this attention "
                        "(seq_q=%d, seq_kv=%d, head_dim=%d); refusing to build\n",
                (int) seq_q, (int) seq_kv, head_dim);
        return nullptr;
    }

    // [hidden, seq, batch] -> [head_dim, n_heads, seq, batch]
    q = ggml_reshape_4d(ctx, q, head_dim, n_heads, seq_q,  batch);
    k = ggml_reshape_4d(ctx, k, head_dim, n_heads, seq_kv, batch);
    v = ggml_reshape_4d(ctx, v, head_dim, n_heads, seq_kv, batch);

    // -> [head_dim, seq, n_heads, batch]
    q = ggml_permute(ctx, q, 0, 2, 1, 3);
    k = ggml_permute(ctx, k, 0, 2, 1, 3);
    v = ggml_permute(ctx, v, 0, 2, 1, 3);

    struct ggml_tensor * attn_out;
    // Only apply GPU block-sparse compaction to long video self-attention sequences
    // (S >= 512, 3-axis video RoPE or explicit video self-attn). Skip shorter
    // connector / audio / low-res sequences (S < 512) where block-compaction overhead
    // exceeds dense FLASH_ATTN_EXT, and skip structural anchor steps & edge layers
    // where step/layer scope disables it.
    const bool is_long_video_self_attn = (seq_q == seq_kv) && (seq_q >= 512) &&
                                         (!rope_q || rope_q->n_axes == 3);
    const bool sparse_enabled = ltx2_sparse_attn_env_enabled();
    if (sparse_enabled && ltx2_sparse_step_scope::allow_sparse && is_long_video_self_attn) {
        const float ratio = (ltx2_sparse_step_scope::step_topk_override > 0.0f)
            ? ltx2_sparse_step_scope::step_topk_override
            : ltx2_sparse_attn_topk_ratio();
        attn_out = ltx2_build_gpu_sparse_attention_graph(
            ctx, q, k, v, scale, ratio, use_flash_attn);
    } else if (use_flash_attn) {
        // When sparse mode is active, dense anchor steps & edge layers (0..7, 40..47)
        // still use F16 KV with FP32 accumulation (cos=1.000000, ~1.6x faster on Vulkan).
        const bool fast_f16_kv = sparse_enabled && is_long_video_self_attn;
        struct ggml_tensor * kf = (fast_f16_kv && k->type != GGML_TYPE_F16) ? ggml_cast(ctx, k, GGML_TYPE_F16) : k;
        struct ggml_tensor * vf = (fast_f16_kv && v->type != GGML_TYPE_F16) ? ggml_cast(ctx, v, GGML_TYPE_F16) : v;
        attn_out = ggml_flash_attn_ext(ctx, q, kf, vf, nullptr, scale, 0.0f, 0.0f);
        ggml_prec_set_acc(attn_out, GGML_PREC_F32);
        attn_out = ggml_reshape_3d(ctx, attn_out, inner, seq_q, batch);
    } else {
        q = ggml_cont(ctx, q);   // permuted tensors must be contiguous for ggml_scale
        k = ggml_cont(ctx, k);
        q = ggml_scale(ctx, q, scale);
        struct ggml_tensor * attn = ggml_mul_mat(ctx, k, q);
        attn = ggml_soft_max(ctx, attn);
        attn_out = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v)), attn);
        // [head_dim, seq_q, n_heads, batch] -> [head_dim, n_heads, seq_q, batch]
        attn_out = ggml_permute(ctx, attn_out, 0, 2, 1, 3);
        attn_out = ggml_cont(ctx, attn_out);
        attn_out = ggml_reshape_3d(ctx, attn_out, inner, seq_q, batch);
    }

    // Per-head gate, applied to the attention result before the output
    // projection. The gate is computed from the *query* source: that is the
    // only reading consistent with the checkpoint shapes -- for
    // audio_to_video_attn the gate weight is [4096, 32] while to_out maps
    // 2048 -> 4096, so the gate input is the 4096-wide video stream and the
    // gated tensor is the 2048-wide (= 32 heads x 64) attention result.
    //
    // WHERE it multiplies is `gate_placement`: BEFORE_TO_OUT gives
    // to_out(gate * attn), AFTER_TO_OUT gives gate * to_out(attn). Both are
    // shape-legal because every to_out output width is divisible by n_heads,
    // and they are different linear maps -- not a reparameterisation -- so only
    // numerics can choose. See the task-7 report.
    struct ggml_tensor * gate = nullptr;
    if (w->gate_w) {
        struct ggml_tensor * gate_x = (w->convrot_block > 0 && w->gate_w->type == GGML_TYPE_Q8_0)
            ? ltx2_apply_convrot_tensor(ctx, x, w->convrot_block)
            : x;
        gate = ltx2_build_attn_gate(ctx, gate_x, w->gate_w, w->gate_b);
    }

    // gate * y, broadcasting one scalar per head over that head's channels.
    // `y` is [width, seq_q, batch] and width must be divisible by n_heads --
    // true both for the attention result (n_heads*head_dim) and for the to_out
    // output.
    auto apply_gate = [&](struct ggml_tensor * y) -> struct ggml_tensor * {
        const int64_t width  = y->ne[0];
        const int64_t n_gate = gate->ne[0];
        if (n_gate == n_heads) {
            if (width % n_heads != 0) {
                fprintf(stderr, "ltx2_build_gated_attention: cannot spread %d head gates over "
                                "a width of %d\n", n_heads, (int) width);
                return y;
            }
            const int64_t per = width / n_heads;
            struct ggml_tensor * y4 = ggml_reshape_4d(ctx, y, per, n_heads, seq_q, batch);
            struct ggml_tensor * g4 = ggml_reshape_4d(ctx, gate, 1, n_heads, seq_q, batch);
            return ggml_reshape_3d(ctx, ggml_mul(ctx, y4, g4), width, seq_q, batch);
        }
        if (n_gate == width) {
            return ggml_mul(ctx, y, gate);   // one scalar per channel
        }
        fprintf(stderr, "ltx2_build_gated_attention: gate width %d matches neither "
                        "n_heads (%d) nor the gated width (%d); gate NOT applied\n",
                (int) n_gate, n_heads, (int) width);
        return y;
    };

    if (gate && w->gate_placement != LTX2_GATE_AFTER_TO_OUT) {
        attn_out = apply_gate(attn_out);
    }
    struct ggml_tensor * out = ltx2_linear_ex(ctx, attn_out, w->to_out, &w->to_out_lb, &w->to_out_lora, w->to_out_bias, w->convrot_block);
    if (gate && w->gate_placement == LTX2_GATE_AFTER_TO_OUT) {
        out = apply_gate(out);
    }
    return out;
}

struct ggml_tensor * ltx2_build_gated_attention(
    struct ggml_context * ctx,
    struct ggml_tensor  * x,
    struct ggml_tensor  * kv,
    const struct ltx2_attn_weights * w,
    int   n_heads,
    int   head_dim,
    float norm_eps,
    bool  use_flash_attn,
    const struct ltx2_rope * rope
) {
    return ltx2_build_gated_attention_qk(ctx, x, kv, w, n_heads, head_dim,
                                         norm_eps, use_flash_attn, rope, nullptr);
}

// ---------------------------------------------------------------------------
// LTX fractional RoPE, one axis
// ---------------------------------------------------------------------------

bool ltx2_build_1d_rope_coords(
    struct ggml_context * ctx,
    struct ltx2_rope    * out,
    const float * coords,
    int   n_positions,
    int   freq_dim,
    float max_pos,
    float theta
) {
    if (!out || n_positions <= 0 || freq_dim <= 1 || (freq_dim % 2) != 0 || max_pos <= 0.0f || theta <= 1.0f) {
        fprintf(stderr, "ltx2_build_1d_rope_coords: bad arguments (n_positions=%d freq_dim=%d "
                        "max_pos=%f theta=%f)\n", n_positions, freq_dim, max_pos, theta);
        return false;
    }

    const int n_freqs = freq_dim / 2;

    struct ggml_tensor * cos_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_freqs, n_positions);
    struct ggml_tensor * sin_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_freqs, n_positions);
    if (!cos_t || !sin_t || !cos_t->data || !sin_t->data) {
        // A no_alloc graph context cannot hold table values. Say so rather than
        // writing through a null pointer.
        fprintf(stderr, "ltx2_build_1d_rope_coords: context has no tensor data (no_alloc?); "
                        "build the tables in a data-backed context\n");
        return false;
    }

    // freq_j    = theta^(j/(n_freqs-1)) * pi/2
    // angle(p,j)= freq_j * (2*p/max_pos - 1)
    //
    // This is LTX's schedule, not the usual 1/theta^(2i/d): positions are
    // normalized by max_pos and mapped onto [-1, 1]. Transcribed from
    // LTXVideoRotaryPosEmbed.forward (diffusers 0.36.0 transformer_ltx.py:226-278;
    // the frequency schedule is :256-267). VERIFIED against the installed copy --
    // the line numbers this comment used to carry (:145-171) were LTXAttention's
    // constructor and had been copied from memory. scripts/ltx2-reference.py now
    // imports that class and asserts bit-exact agreement with this schedule.
    // Accumulated in double because the config asks for
    // `frequencies_precision: float64` and theta^1 = 10000 with a tiny exponent
    // step is where f32 would start to bite.
    float * cd = (float *) cos_t->data;
    float * sd = (float *) sin_t->data;
    for (int p = 0; p < n_positions; p++) {
        const double pos  = coords ? (double) coords[p] : (double) p;
        const double frac = 2.0 * (pos / (double) max_pos) - 1.0;
        for (int j = 0; j < n_freqs; j++) {
            const double e     = (n_freqs > 1) ? ((double) j / (double) (n_freqs - 1)) : 0.0;
            const double angle = pow((double) theta, e) * (M_PI / 2.0) * frac;
            cd[(size_t) p * n_freqs + j] = (float) cos(angle);
            sd[(size_t) p * n_freqs + j] = (float) sin(angle);
        }
    }

    out->cos = cos_t;
    out->sin = sin_t;
    out->n_axes = 1;
    out->axis_dim[0] = n_freqs;
    out->axis_dim[1] = 0;
    out->axis_dim[2] = 0;
    out->pad_dim = 0;                            // one axis always tiles exactly
    out->pairing = LTX2_ROPE_PAIR_INTERLEAVED;
    out->pair_tag = LTX2_ROPE_STANDALONE;
    return true;
}

bool ltx2_build_1d_rope(
    struct ggml_context * ctx,
    struct ltx2_rope    * out,
    int   n_positions,
    int   freq_dim,
    float max_pos,
    float theta
) {
    // coords == null means "the raw index is the coordinate". That is NOT what
    // the audio stream wants (see ltx2_audio_grid_coords -- its coordinate is in
    // seconds); it is kept for the tests and for the connector, whose positions
    // really are token indices.
    return ltx2_build_1d_rope_coords(ctx, out, nullptr, n_positions, freq_dim, max_pos, theta);
}

// ---------------------------------------------------------------------------
// LTX fractional RoPE, three axes (the video stream)
// ---------------------------------------------------------------------------

bool ltx2_build_3d_rope_coords(
    struct ggml_context * ctx,
    struct ltx2_rope    * out,
    const float * coords,
    int   n_positions,
    int   freq_dim,
    const float max_pos[3],
    float theta
) {
    if (!out || !coords || !max_pos || n_positions <= 0 ||
        freq_dim < 6 || (freq_dim % 2) != 0 || theta <= 1.0f) {
        fprintf(stderr, "ltx2_build_3d_rope_coords: bad arguments (n_positions=%d freq_dim=%d "
                        "theta=%f)\n", n_positions, freq_dim, theta);
        return false;
    }
    for (int a = 0; a < 3; a++) {
        if (max_pos[a] <= 0.0f) {
            fprintf(stderr, "ltx2_build_3d_rope_coords: max_pos[%d] = %f must be positive\n",
                    a, max_pos[a]);
            return false;
        }
    }

    // freq_dim/6 frequencies per axis, times 3 axes, times 2 (cos/sin pair) is
    // freq_dim -- except for the remainder, which diffusers prepends as identity
    // pairs. An ODD remainder would put half an identity pair inside a real one,
    // so refuse it rather than guess.
    const int n_per = freq_dim / 6;
    const int rem   = freq_dim % 6;
    if (n_per < 2 || (rem % 2) != 0) {
        fprintf(stderr, "ltx2_build_3d_rope_coords: freq_dim=%d gives %d freqs/axis and an odd "
                        "remainder %d; the identity padding would straddle a rotary pair\n",
                freq_dim, n_per, rem);
        return false;
    }
    const int pad_pairs   = rem / 2;
    const int table_w     = pad_pairs + 3 * n_per;   // == freq_dim/2

    struct ggml_tensor * cos_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, table_w, n_positions);
    struct ggml_tensor * sin_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, table_w, n_positions);
    if (!cos_t || !sin_t || !cos_t->data || !sin_t->data) {
        fprintf(stderr, "ltx2_build_3d_rope_coords: context has no tensor data (no_alloc?); "
                        "build the tables in a data-backed context\n");
        return false;
    }

    // freq_j = theta^(j/(n_per-1)) * pi/2, shared by all three axes; only the
    // normalized coordinate differs. float64 per config frequencies_precision.
    std::vector<double> freq((size_t) n_per);
    for (int j = 0; j < n_per; j++) {
        freq[(size_t) j] = pow((double) theta, (double) j / (double) (n_per - 1)) * (M_PI / 2.0);
    }

    float * cd = (float *) cos_t->data;
    float * sd = (float *) sin_t->data;

    for (int p = 0; p < n_positions; p++) {
        // Coordinates arrive in raw units and are normalized here, exactly as
        // diffusers does (grid / base_*, then 2x - 1).
        const double coord[3] = {
            2.0 * ((double) coords[(size_t) p * 3 + 0] / (double) max_pos[0]) - 1.0,
            2.0 * ((double) coords[(size_t) p * 3 + 1] / (double) max_pos[1]) - 1.0,
            2.0 * ((double) coords[(size_t) p * 3 + 2] / (double) max_pos[2]) - 1.0,
        };
        float * crow = cd + (size_t) p * table_w;
        float * srow = sd + (size_t) p * table_w;
        for (int i = 0; i < pad_pairs; i++) {
            crow[i] = 1.0f;   // identity: cos 0
            srow[i] = 0.0f;   // identity: sin 0
        }
        // AXIS-FASTEST, frequency-slowest. diffusers builds [S, 3, n_per]
        // and transposes to [S, n_per, 3] before flattening, so channel
        // (j, a) sits at j*3 + a and NOT at a*n_per + j.
        for (int j = 0; j < n_per; j++) {
            for (int a = 0; a < 3; a++) {
                const double angle = freq[(size_t) j] * coord[a];
                crow[pad_pairs + j * 3 + a] = (float) cos(angle);
                srow[pad_pairs + j * 3 + a] = (float) sin(angle);
            }
        }
    }

    out->cos = cos_t;
    out->sin = sin_t;
    out->n_axes = 3;
    out->axis_dim[0] = n_per;
    out->axis_dim[1] = n_per;
    out->axis_dim[2] = n_per;
    out->pad_dim = pad_pairs;
    out->pairing = LTX2_ROPE_PAIR_INTERLEAVED;
    out->pair_tag = LTX2_ROPE_STANDALONE;
    return true;
}

bool ltx2_build_3d_rope(
    struct ggml_context * ctx,
    struct ltx2_rope    * out,
    int   n_frames,
    int   height,
    int   width,
    int   freq_dim,
    const float max_pos[3],
    float theta,
    const struct ltx2_grid_options * grid
) {
    if (n_frames <= 0 || height <= 0 || width <= 0) {
        fprintf(stderr, "ltx2_build_3d_rope: bad grid extents (%dx%dx%d)\n", n_frames, height, width);
        return false;
    }

    // The shipped config sets BOTH of these true, and neither changes the
    // schedule -- they change which coordinate a latent patch is assigned. A
    // convenience wrapper that quietly handed back a plain arange grid would be
    // the frictionless default for exactly the configuration the model ships,
    // so it refuses instead and names the alternative.
    if (grid && (grid->causal_temporal_positioning || grid->use_middle_indices_grid)) {
        fprintf(stderr, "ltx2_build_3d_rope: causal_temporal_positioning=%d "
                        "use_middle_indices_grid=%d -- a plain integer meshgrid is NOT the right "
                        "grid for these; compute the coordinates and call "
                        "ltx2_build_3d_rope_coords\n",
                (int) grid->causal_temporal_positioning, (int) grid->use_middle_indices_grid);
        return false;
    }

    const int n_positions = n_frames * height * width;
    std::vector<float> coords((size_t) n_positions * 3);
    int p = 0;
    for (int f = 0; f < n_frames; f++) {
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++, p++) {
                coords[(size_t) p * 3 + 0] = (float) f;
                coords[(size_t) p * 3 + 1] = (float) y;
                coords[(size_t) p * 3 + 2] = (float) x;
            }
        }
    }
    return ltx2_build_3d_rope_coords(ctx, out, coords.data(), n_positions, freq_dim, max_pos, theta);
}

// Stamp a freshly built pair so ltx2_build_av_block can tell it apart from a
// lone ltx2_rope without reading out of bounds to find out.
static bool ltx2_tag_av_pair(struct ltx2_rope out[2]) {
    out[0].pair_tag = LTX2_ROPE_AV_HEAD;
    out[1].pair_tag = LTX2_ROPE_AV_TAIL;
    return true;
}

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
    float theta
) {
    if (!out) {
        return false;
    }
    out[0] = {};
    out[1] = {};
    if (!ltx2_build_3d_rope_coords(ctx, &out[0], video_coords, n_video_positions,
                                   video_freq_dim, video_max_pos, theta)) {
        return false;
    }
    if (!ltx2_build_1d_rope_coords(ctx, &out[1], audio_coords, n_audio_positions,
                                   audio_freq_dim, audio_max_pos, theta)) {
        out[0] = {};   // never leave a half-built pair looking usable
        return false;
    }
    return ltx2_tag_av_pair(out);
}

bool ltx2_build_ca_rope_coords(
    struct ggml_context * ctx,
    struct ltx2_rope      out[2],
    const float * video_time_coords,
    const float * audio_time_coords,
    int   n_video_positions,
    int   n_audio_positions,
    int   freq_dim,
    float max_pos,
    float theta
) {
    if (!out) {
        return false;
    }
    out[0] = {};
    out[1] = {};
    if (!ltx2_build_1d_rope_coords(ctx, &out[0], video_time_coords, n_video_positions,
                                   freq_dim, max_pos, theta)) {
        return false;
    }
    if (!ltx2_build_1d_rope_coords(ctx, &out[1], audio_time_coords, n_audio_positions,
                                   freq_dim, max_pos, theta)) {
        out[0] = {};
        return false;
    }
    return ltx2_tag_av_pair(out);
}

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
    const struct ltx2_grid_options * grid
) {
    if (!out) {
        return false;
    }
    out[0] = {};
    out[1] = {};
    if (!ltx2_build_3d_rope(ctx, &out[0], n_frames, height, width,
                            video_freq_dim, video_max_pos, theta, grid)) {
        return false;
    }
    if (!ltx2_build_1d_rope(ctx, &out[1], n_audio_positions, audio_freq_dim, audio_max_pos, theta)) {
        out[0] = {};
        return false;
    }
    return ltx2_tag_av_pair(out);
}

// ---------------------------------------------------------------------------
// Embeddings connector
// ---------------------------------------------------------------------------

// ff.net.0.proj -> GELU -> ff.net.2. `ggml_gelu` is the tanh approximation,
// which is what diffusers' "gelu-approximate" (LTX's FeedForward default) uses;
// the proj is a plain 4x widening, not a GEGLU pair -- ff.net.0.proj is
// [dim, 4*dim] and not [dim, 8*dim].
static struct ggml_tensor * ltx2_connector_ff(
    struct ggml_context * ctx,
    struct ggml_tensor  * x,
    const struct ltx2_connector_block_weights * b
) {
    struct ggml_tensor * h = ltx2_linear_ex(ctx, x, b->ff_in, &b->ff_in_lb, &b->ff_in_lora, b->ff_in_bias, b->convrot_block);
    h = ggml_gelu(ctx, h);
    return ltx2_linear_ex(ctx, h, b->ff_out, &b->ff_out_lb, &b->ff_out_lora, b->ff_out_bias, b->convrot_block);
}

struct ggml_tensor * ltx2_build_connector(
    struct ggml_context * ctx,
    struct ggml_tensor  * cond,
    const struct ltx2_connector_weights * w,
    int   n_layers,
    int   n_registers,
    int   n_heads,
    float norm_eps
) {
    return ltx2_build_connector_ex(ctx, ctx, cond, w, n_layers, n_registers, n_heads, norm_eps);
}

struct ggml_tensor * ltx2_build_connector_ex(
    struct ggml_context * ctx,
    struct ggml_context * tbl_ctx,
    struct ggml_tensor  * cond,
    const struct ltx2_connector_weights * w,
    int   n_layers,
    int   n_registers,
    int   n_heads,
    float norm_eps
) {
    if (!ctx || !tbl_ctx) {
        fprintf(stderr, "ltx2_build_connector: both a graph context and a table context are "
                        "required -- refusing to build\n");
        return nullptr;
    }
    if (!w || !w->learnable_registers || !w->blocks || n_layers <= 0 || n_registers <= 0 || n_heads <= 0) {
        fprintf(stderr, "ltx2_build_connector: missing weights or non-positive "
                        "n_layers/n_registers/n_heads -- refusing to build\n");
        return nullptr;
    }

    struct ggml_tensor * regs = w->learnable_registers;
    const int64_t dim   = regs->ne[0];
    const int64_t batch = (ggml_n_dims(cond) >= 3) ? cond->ne[2] : 1;

    if (regs->ne[1] != n_registers) {
        fprintf(stderr, "ltx2_build_connector: register table holds %d registers, "
                        "caller asked for %d -- refusing to build\n",
                (int) regs->ne[1], n_registers);
        return nullptr;
    }
    if (cond->ne[0] != dim) {
        fprintf(stderr, "ltx2_build_connector: conditioning width %d != register width %d "
                        "-- refusing to build\n", (int) cond->ne[0], (int) dim);
        return nullptr;
    }
    if (cond->type != GGML_TYPE_F32) {
        // ggml_concat would GGML_ASSERT on a type mismatch further down. Every
        // other bad input here is a soft refusal, so make this one too.
        fprintf(stderr, "ltx2_build_connector: conditioning must be F32 (got %s) "
                        "-- refusing to build\n", ggml_type_name(cond->type));
        return nullptr;
    }
    if (dim % n_heads != 0) {
        fprintf(stderr, "ltx2_build_connector: dim %d is not divisible by n_heads %d "
                        "-- refusing to build\n", (int) dim, n_heads);
        return nullptr;
    }
    const int head_dim = (int) (dim / n_heads);

    const int64_t seq = cond->ne[1];
    const int64_t L   = w->pad_seq_len;
    if (L <= 0) {
        fprintf(stderr, "ltx2_build_connector: pad_seq_len is %d -- the caller must propagate "
                        "connector_max_sequence_length; refusing to build\n", w->pad_seq_len);
        return nullptr;
    }
    if (L % n_registers != 0) {
        // The reference raises here for exactly this reason: the register table
        // tiles the sequence by absolute position, so a partial tile has no
        // defined last row.
        fprintf(stderr, "ltx2_build_connector: pad_seq_len %lld is not a multiple of the %d "
                        "registers -- refusing to build\n", (long long) L, n_registers);
        return nullptr;
    }
    if (seq > L) {
        fprintf(stderr, "ltx2_build_connector: %lld conditioning tokens exceed pad_seq_len %lld "
                        "-- the caller must truncate to the tokenizer's max_length; refusing to "
                        "build\n", (long long) seq, (long long) L);
        return nullptr;
    }

    // Build the padded sequence the reference builds: the valid tokens at the
    // FRONT, then learnable_registers[p % n_registers] at every position p in
    // [seq, L). Tiling the [dim, n_registers] table up to L and taking the rows
    // from `seq` onward gives exactly that indexing, because row p of the tiled
    // table IS register p % n_registers.
    regs = ltx2_ensure_f32(ctx, regs);
    struct ggml_tensor * x = cond;
    if (seq < L) {
        struct ggml_tensor * tiled_tgt = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim, L, 1);
        struct ggml_tensor * tiled     =
            ggml_repeat(ctx, ggml_reshape_3d(ctx, regs, dim, n_registers, 1), tiled_tgt);
        struct ggml_tensor * tail = ggml_cont(ctx,
            ggml_view_2d(ctx, tiled, dim, L - seq, tiled->nb[1], (size_t) seq * tiled->nb[1]));
        if (batch > 1) {
            struct ggml_tensor * tgt = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim, L - seq, batch);
            tail = ggml_repeat(ctx, ggml_reshape_3d(ctx, tail, dim, L - seq, 1), tgt);
        }
        x = ggml_concat(ctx, cond, tail, 1);                    // [dim, L, batch]
    }

    // 1-D RoPE over the combined sequence. `connector_positional_embedding_max_pos`
    // is [4096] with `positional_embedding_type: rope`, so positions exist here
    // even though no table tensor is stored -- RoPE tables are computed, never
    // checkpointed, and their absence from the tensor list is not evidence.
    //
    // Positions run 0..pad_seq_len-1 over the padded sequence: the prompt
    // tokens take the front, the registers tile the tail by absolute position.
    // This is the reference's layout (connectors.py's
    // `_replace_padded_with_learnable_registers` equivalent), and it is why
    // pad_seq_len is fixed rather than derived from the prompt -- a register at
    // position p was trained at p, and shortening the sequence moves it.
    struct ltx2_rope  rope     = {};
    struct ltx2_rope * rope_p  = nullptr;
    if (w->rope_max_pos > 0.0f) {
        // freq_dim is the FULL inner width, not head_dim: LTX spreads one
        // schedule across the whole vector so each head gets its own slice.
        // The TABLES go in tbl_ctx (they need real memory to be written into);
        // every node built from them stays in `ctx`. Tensors from a second
        // context are ordinary pre-allocated leaves as far as the graph and
        // gallocr are concerned -- the same arrangement model weights use.
        if (!ltx2_build_1d_rope(tbl_ctx, &rope, (int) x->ne[1], (int) dim,
                                w->rope_max_pos, w->rope_theta)) {
            fprintf(stderr, "ltx2_build_connector: could not build the positional tables "
                            "-- refusing to build\n");
            return nullptr;
        }
        rope.pairing = w->rope_pairing;
        rope_p = &rope;
    }

    // Never sparsify the 8-layer text embeddings connector: it runs once per prompt
    // and encodes all prompt conditioning tokens before DiT denoising begins.
    ltx2_sparse_step_scope no_sparse_connector(/*allow=*/ false);

    for (int i = 0; i < n_layers; i++) {
        const struct ltx2_connector_block_weights * b = &w->blocks[i];

        // Pre-norm is parameter-free: the checkpoint has no norm1/norm2 tensors
        // for these blocks, and the config says
        // standardization_norm=rms_norm with norm_elementwise_affine=false.
        struct ggml_tensor * h = ggml_rms_norm(ctx, x, norm_eps);
        struct ggml_tensor * a = ltx2_build_gated_attention(
            ctx, h, h, &b->attn1, n_heads, head_dim, norm_eps, w->use_flash_attn, rope_p);
        if (!a) {
            fprintf(stderr, "ltx2_build_connector: attention in block %d refused to build\n", i);
            return nullptr;
        }
        x = ggml_add(ctx, x, a);

        h = ggml_rms_norm(ctx, x, norm_eps);
        x = ggml_add(ctx, x, ltx2_connector_ff(ctx, h, b));
    }

    // ALL pad_seq_len rows come out -- the prompt rows are conditioning in their
    // own right, not context for the registers. The reference returns the whole
    // sequence with an all-ones mask; slicing off the registers here is what
    // made two unrelated captions leave at cos 0.9981.
    struct ggml_tensor * out = x;

    // connector_norm_output. Parameter-free again -- there is no output norm
    // weight in the checkpoint. It matters: without it the rows leave here
    // with magnitudes in the hundreds after eight blocks of residual growth.
    if (w->norm_output) {
        out = ggml_rms_norm(ctx, out, norm_eps);
    }

    if (batch > 1) {
        return out;
    }
    return ggml_reshape_2d(ctx, out, dim, L);
}

// ---------------------------------------------------------------------------
// The AV block
// ---------------------------------------------------------------------------

// Parameter-free RMSNorm followed by the adaLN modulation x*(1+scale)+shift.
//
// (1+scale) is built as h + h*scale rather than by materializing a ones tensor:
// same arithmetic, one fewer allocation, and it keeps the broadcast rules to
// the single case ggml already handles (scale is [dim] or [dim,1,batch] against
// a [dim,seq,batch] activation).
//
// A null shift or scale is the identity, not a bug: the unconditional branch of
// a CFG pair and the hermetic tests both legitimately leave pieces unset.
static struct ggml_tensor * ltx2_mod_norm(
    struct ggml_context * ctx,
    struct ggml_tensor  * x,
    const struct ltx2_mod2 * m,
    float eps
) {
    struct ggml_tensor * h = ggml_rms_norm(ctx, x, eps);
    if (m) {
        if (m->scale) {
            h = ggml_add(ctx, h, ggml_mul(ctx, h, ltx2_ensure_f32(ctx, m->scale)));
        }
        if (m->shift) {
            h = ggml_add(ctx, h, ltx2_ensure_f32(ctx, m->shift));
        }
    }
    return h;
}

// x*(1 + scale) + shift with NO norm in front of it.
//
// This is what the TEXT CONDITIONING gets on its way into attn2. diffusers 0.40
// LTX2VideoTransformerBlock.forward:
//
//     encoder_hidden_states = encoder_hidden_states * (1 + scale_text_kv) + shift_text_kv
//
// -- the query side is normed (`self.norm2(hidden_states)`), the key/value side
// is not. We used ltx2_mod_norm here, which RMS-normalizes first. That is
// invisible when the conditioning happens to sit at unit rms and is a large
// error when it does not: at rms 3 the block output moves to cosine 0.972
// (rms-relative 0.29) against the reference. `cross_attention_norm: true` in the
// config names the (shift, scale) modulation itself, not an extra RMSNorm --
// LTX2Attention has no norm_cross and the processor never calls one.
static struct ggml_tensor * ltx2_mod_affine(
    struct ggml_context * ctx,
    struct ggml_tensor  * x,
    const struct ltx2_mod2 * m
) {
    struct ggml_tensor * h = x;
    if (m) {
        if (m->scale) {
            h = ggml_add(ctx, h, ggml_mul(ctx, h, ltx2_ensure_f32(ctx, m->scale)));
        }
        if (m->shift) {
            h = ggml_add(ctx, h, ltx2_ensure_f32(ctx, m->shift));
        }
    }
    return h;
}

// Same, for the (shift, scale, gate) triples. The gate is not consumed here --
// it belongs to the residual, after the branch has been computed.
static struct ggml_tensor * ltx2_mod_norm3(
    struct ggml_context * ctx,
    struct ggml_tensor  * x,
    const struct ltx2_mod3 * m,
    float eps
) {
    const struct ltx2_mod2 m2 = { m ? m->shift : nullptr, m ? m->scale : nullptr };
    return ltx2_mod_norm(ctx, x, &m2, eps);
}

// PER-TOKEN MODULATION, expressed as two scalar regions.
//
// See the block comment on ltx2_modulation::n_cond_tokens for why a two-valued
// per-token timestep needs no token-axis tensor: the modulation is elementwise,
// so applying `mc`'s columns to rows [0, n_cond) and `mn`'s to the rest is
// EQUAL to materialising the [dim, S] tensor diffusers builds, not an
// approximation of it.
//
// `n_cond <= 0`, a null `mc`, or an activation that is not a plain [dim, seq]
// slab falls back to the single-region path -- which is the path every
// previously-verified render takes, unchanged.
// The conditioned-token geometry, threaded BY VALUE through the split path so
// there is still exactly one index expression (ltx2_split_affine) and no
// hidden state. nr == 0 is the verified two-region prefix form driven by nc;
// nr > 0 is the keyframe form: sorted, disjoint token ranges [f0, f1).
struct ltx2_cond_span {
    int64_t nc;
    int     nr;
    int64_t f0[6];
    int64_t f1[6];
};

static struct ltx2_cond_span ltx2_span_of(const struct ltx2_modulation * mod, int64_t nc) {
    struct ltx2_cond_span sp = {};
    sp.nc = nc;
    if (mod && mod->n_cond_ranges > 0 && nc > 0) {
        sp.nr = mod->n_cond_ranges > 6 ? 6 : mod->n_cond_ranges;
        for (int i = 0; i < sp.nr; i++) { sp.f0[i] = mod->cond_tok_f0[i]; sp.f1[i] = mod->cond_tok_f1[i]; }
    }
    return sp;
}

static bool ltx2_splittable(const struct ggml_tensor * x, int64_t n_cond) {
    if (n_cond <= 0) {
        return false;
    }
    const bool ok = x->ne[2] == 1 && x->ne[3] == 1 && n_cond < x->ne[1] &&
                    ggml_is_contiguous(x);
    if (!ok) {
        // LOUD, not silent. Falling back here does not produce a wrong graph --
        // it produces the OLD graph, per-token conditioning quietly switched
        // off, which is the "plausible-looking graph that does nothing" failure
        // this file refuses ten lines below for the whole-clip case. Today's
        // video stream is always [dim, seq, 1, 1] so this cannot fire; a future
        // batch axis would turn the mechanism off, and the render would look
        // like the pin-mode result with no indication why.
        static bool warned = false;
        if (!warned) {
            warned = true;
            fprintf(stderr,
                    "ltx2: per-token conditioning was requested for %lld tokens but the "
                    "activation is [%lld, %lld, %lld, %lld]%s -- the two-region split needs a "
                    "contiguous [dim, seq] slab with n_cond < seq. FALLING BACK TO SCALAR "
                    "MODULATION: this render will join segments the way the RePaint pin did, "
                    "not the way the reference does.\n",
                    (long long) n_cond, (long long) x->ne[0], (long long) x->ne[1],
                    (long long) x->ne[2], (long long) x->ne[3],
                    ggml_is_contiguous(x) ? "" : " (non-contiguous)");
        }
    }
    return ok;
}

static bool ltx2_splittable_span(const struct ggml_tensor * x, const struct ltx2_cond_span * sp) {
    if (!sp || sp->nc <= 0) return false;
    if (sp->nr == 0) return ltx2_splittable(x, sp->nc);
    if (!(x->ne[2] == 1 && x->ne[3] == 1 && ggml_is_contiguous(x))) return ltx2_splittable(x, sp->nc);
    const int64_t S = x->ne[1];
    int64_t prev = 0, total = 0;
    for (int i = 0; i < sp->nr; i++) {
        if (sp->f0[i] < prev || sp->f1[i] <= sp->f0[i] || sp->f1[i] > S) {
            fprintf(stderr, "ltx2: keyframe token range %d [%lld,%lld) is unsorted, empty or "
                            "out of [0,%lld) -- falling back to scalar modulation LOUDLY\n",
                    i, (long long) sp->f0[i], (long long) sp->f1[i], (long long) S);
            return false;
        }
        prev = sp->f1[i];
        total += sp->f1[i] - sp->f0[i];
    }
    if (total >= S) {
        fprintf(stderr, "ltx2: keyframe ranges cover the whole sequence -- nothing to denoise\n");
        return false;
    }
    return true;
}

// THE ONE PLACE the two-region view arithmetic is written. Both the per-block
// modulation and the output norm go through it, so there is a single index
// expression to get right and a single check that pins it
// (test_per_token_timestep_is_two_scalar_regions, whose `tail == 0.0` assertion
// is exact). An earlier revision had `finish` compute its own views; a review
// pointed out that a second copy is a second chance at an off-by-one that the
// block-level check cannot see, and it was right.
//
// `h` is already normalised. Rows [0, n_cond) take `mc`, the rest take `mn`.
static struct ggml_tensor * ltx2_split_affine(
    struct ggml_context * ctx,
    struct ggml_tensor  * h,
    const struct ltx2_mod2 * mn,
    const struct ltx2_mod2 * mc,
    int64_t n_cond
) {
    const int64_t D = h->ne[0], S = h->ne[1];
    struct ggml_tensor * hc = ggml_view_2d(ctx, h, D, n_cond,     h->nb[1], 0);
    struct ggml_tensor * hn = ggml_view_2d(ctx, h, D, S - n_cond, h->nb[1],
                                           (size_t) n_cond * h->nb[1]);
    return ggml_concat(ctx, ltx2_mod_affine(ctx, hc, mc),
                            ltx2_mod_affine(ctx, hn, mn), 1);
}

// Keyframe form: alternate normal/conditioned slabs in sequence order. Exactly
// the [dim, S] materialised form, segment by segment; with nr == 1 and
// f0 == 0 it reduces to ltx2_split_affine above.
static struct ggml_tensor * ltx2_split_affine_span(
    struct ggml_context * ctx,
    struct ggml_tensor  * h,
    const struct ltx2_mod2 * mn,
    const struct ltx2_mod2 * mc,
    const struct ltx2_cond_span * sp
) {
    if (sp->nr == 0) return ltx2_split_affine(ctx, h, mn, mc, sp->nc);
    const int64_t D = h->ne[0], S = h->ne[1];
    struct ggml_tensor * out = nullptr;
    int64_t pos = 0;
    auto push = [&](int64_t a, int64_t b, const struct ltx2_mod2 * m2) {
        if (b <= a) return;
        struct ggml_tensor * v = ggml_view_2d(ctx, h, D, b - a, h->nb[1], (size_t) a * h->nb[1]);
        struct ggml_tensor * t = ltx2_mod_affine(ctx, v, m2);
        out = out ? ggml_concat(ctx, out, t, 1) : t;
    };
    for (int i = 0; i < sp->nr; i++) {
        push(pos, sp->f0[i], mn);
        push(sp->f0[i], sp->f1[i], mc);
        pos = sp->f1[i];
    }
    push(pos, S, mn);
    return out;
}

static struct ggml_tensor * ltx2_mod_norm3_split(
    struct ggml_context * ctx,
    struct ggml_tensor  * x,
    const struct ltx2_mod3 * mn,
    const struct ltx2_mod3 * mc,
    const struct ltx2_cond_span sp,
    float eps
) {
    if (!mc || !ltx2_splittable_span(x, &sp)) {
        return ltx2_mod_norm3(ctx, x, mn, eps);
    }
    // One norm over the whole stream -- RMSNorm is per-token, so splitting it
    // would change nothing and cost a second kernel.
    struct ggml_tensor * h = ggml_rms_norm(ctx, x, eps);
    const struct ltx2_mod2 c2 = { mc->shift, mc->scale };
    const struct ltx2_mod2 n2 = { mn ? mn->shift : nullptr, mn ? mn->scale : nullptr };
    return ltx2_split_affine_span(ctx, h, &n2, &c2, &sp);
}

// x + gate * delta. A null gate means 1, so a caller that has no adaLN gate
// still gets a plain residual rather than a dropped branch.
static struct ggml_tensor * ltx2_gated_residual(
    struct ggml_context * ctx,
    struct ggml_tensor  * x,
    struct ggml_tensor  * delta,
    struct ggml_tensor  * gate
) {
    if (gate) {
        delta = ggml_mul(ctx, delta, ltx2_ensure_f32(ctx, gate));
    }
    return ggml_add(ctx, x, delta);
}

// The gated residual's per-token twin. Same argument as ltx2_mod_norm3_split:
// the gate multiplies elementwise, so two regions is the per-token tensor.
static struct ggml_tensor * ltx2_gated_residual_split(
    struct ggml_context * ctx,
    struct ggml_tensor  * x,
    struct ggml_tensor  * delta,
    struct ggml_tensor  * gn,
    struct ggml_tensor  * gc,
    int64_t n_cond
) {
    if (!gc || !ltx2_splittable(delta, n_cond)) {
        return ltx2_gated_residual(ctx, x, delta, gn);
    }
    const int64_t D = delta->ne[0], S = delta->ne[1];
    struct ggml_tensor * dc = ggml_view_2d(ctx, delta, D, n_cond,     delta->nb[1], 0);
    struct ggml_tensor * dn = ggml_view_2d(ctx, delta, D, S - n_cond, delta->nb[1],
                                           (size_t) n_cond * delta->nb[1]);
    dc = ggml_mul(ctx, dc, ltx2_ensure_f32(ctx, gc));
    dn = gn ? ggml_mul(ctx, dn, ltx2_ensure_f32(ctx, gn)) : ggml_cont(ctx, dn);
    return ggml_add(ctx, x, ggml_concat(ctx, dc, dn, 1));
}

// Keyframe form of the gated residual, the exact twin of ltx2_split_affine_span:
// alternate normal/conditioned slabs in sequence order so a CONDITIONED SUFFIX
// (a keyframe token range) gets the conditioned gate `gc` on its own rows, not
// on a [0, nc) prefix. With nr == 1 and f0 == 0 it reduces to
// ltx2_gated_residual_split above. The two split halves of a block -- the affine
// (via ltx2_split_affine_span) and this gate -- MUST walk the same ranges, or a
// generated frame gets one region's shift/scale and the other region's gate:
// the multi-keyframe noise regression this pins.
static struct ggml_tensor * ltx2_gated_residual_split_span(
    struct ggml_context * ctx,
    struct ggml_tensor  * x,
    struct ggml_tensor  * delta,
    struct ggml_tensor  * gn,
    struct ggml_tensor  * gc,
    const struct ltx2_cond_span * sp
) {
    if (!gc || !ltx2_splittable_span(delta, sp)) {
        return ltx2_gated_residual(ctx, x, delta, gn);
    }
    if (sp->nr == 0) {
        return ltx2_gated_residual_split(ctx, x, delta, gn, gc, sp->nc);
    }
    const int64_t D = delta->ne[0], S = delta->ne[1];
    struct ggml_tensor * gcf = ltx2_ensure_f32(ctx, gc);
    struct ggml_tensor * gnf = gn ? ltx2_ensure_f32(ctx, gn) : nullptr;
    struct ggml_tensor * out = nullptr;
    int64_t pos = 0;
    auto push = [&](int64_t a, int64_t b, struct ggml_tensor * g) {
        if (b <= a) return;
        struct ggml_tensor * v = ggml_view_2d(ctx, delta, D, b - a, delta->nb[1],
                                              (size_t) a * delta->nb[1]);
        struct ggml_tensor * t = g ? ggml_mul(ctx, v, g) : ggml_cont(ctx, v);
        out = out ? ggml_concat(ctx, out, t, 1) : t;
    };
    for (int i = 0; i < sp->nr; i++) {
        push(pos, sp->f0[i], gnf);
        push(sp->f0[i], sp->f1[i], gcf);
        pos = sp->f1[i];
    }
    push(pos, S, gnf);
    return ggml_add(ctx, x, out);
}

// net.0.proj -> GELU(tanh, = diffusers "gelu-approximate") -> net.2. Both
// biases are optional: config ff_bias=false and the video `ff` indeed ships
// without them, while `audio_ff` carries them anyway.
static struct ggml_tensor * ltx2_block_ff(
    struct ggml_context * ctx,
    struct ggml_tensor  * x,
    const struct ltx2_ff_weights * f
) {
    struct ggml_tensor * h = ltx2_linear_ex(ctx, x, f->in, &f->in_lb, &f->in_lora, f->in_bias, f->convrot_block);
    h = ggml_gelu(ctx, h);
    return ltx2_linear_ex(ctx, h, f->out, &f->out_lb, &f->out_lora, f->out_bias, f->convrot_block);
}

void ltx2_build_av_block_ca(
    struct ggml_context * ctx,
    struct ggml_tensor ** video,
    struct ggml_tensor ** audio,
    struct ggml_tensor  * text_video,
    struct ggml_tensor  * text_audio,
    const struct ltx2_block_weights * w,
    const struct ltx2_modulation    * mod,
    const struct ltx2_rope          * rope,
    const struct ltx2_rope          * ca_rope
) {
    if (!video || !audio) {
        fprintf(stderr, "ltx2_build_av_block: video/audio stream pointers are required\n");
        return;
    }

    // Every early return past this point has to leave the streams null, because
    // that is the only channel this function has for saying "I refused".
    auto fail = [&](const char * why) {
        fprintf(stderr, "ltx2_build_av_block: %s -- refusing to build\n", why);
        *video = nullptr;
        *audio = nullptr;
    };

    if (!*video || !*audio) {
        fail("both streams must be present (an AV block advances them together)");
        return;
    }
    if (!w) {
        fail("no block weights");
        return;
    }
    if (w->video_n_heads <= 0 || w->video_head_dim <= 0 ||
        w->audio_n_heads <= 0 || w->audio_head_dim <= 0 ||
        w->cross_n_heads <= 0 || w->cross_head_dim <= 0) {
        fail("head counts and head dims must all be positive");
        return;
    }
    if ((*video)->ne[0] != (int64_t) w->video_n_heads * w->video_head_dim) {
        fail("video stream width != video_n_heads * video_head_dim");
        return;
    }
    if ((*audio)->ne[0] != (int64_t) w->audio_n_heads * w->audio_head_dim) {
        fail("audio stream width != audio_n_heads * audio_head_dim");
        return;
    }

    const float eps = w->norm_eps;
    const bool  fa  = w->use_flash_attn;

    // rope is a two-element array by contract, and the type cannot say so. The
    // ORDER of these checks is the point: rope[0].pair_tag is in bounds even if
    // the caller passed the address of a single ltx2_rope, so it is read FIRST
    // and rope[1] is not touched until it has confirmed a pair exists. Checking
    // rope[1].n_axes to detect the mistake would have been the mistake.
    const struct ltx2_rope * rope_v = nullptr;
    const struct ltx2_rope * rope_a = nullptr;
    if (rope) {
        if (rope[0].pair_tag != LTX2_ROPE_AV_HEAD) {
            fail("rope is not a two-element AV pair (element 0 is untagged, so element 1 "
                 "may not exist) -- build it with ltx2_build_av_rope/_coords");
            return;
        }
        rope_v = &rope[0];
        rope_a = &rope[1];
        if (rope_a->pair_tag != LTX2_ROPE_AV_TAIL) {
            fail("rope[1] is not the tail of the pair rope[0] claims to head");
            return;
        }
        if (rope_v->n_axes != 3) {
            fail("rope[0] is not the 3-axis video schedule "
                 "(positional_embedding_max_pos has three entries)");
            return;
        }
        if (rope_a->n_axes != 1) {
            fail("rope[1] is not the 1-axis audio schedule "
                 "(audio_positional_embedding_max_pos has one entry)");
            return;
        }
    }

    // ca_rope is the two-element cross-modal pair: [0] is the 1-axis schedule
    // over the VIDEO time coordinate (seconds), [1] the same over the AUDIO time
    // coordinate. Both are built at audio_cross_attention_dim, which is the
    // width the a2v/v2a attentions project into. Same pair-tag discipline as
    // `rope`: element 0 is read first so element 1 is never touched unless a
    // pair was really passed.
    const struct ltx2_rope * ca_v = nullptr;
    const struct ltx2_rope * ca_a = nullptr;
    if (ca_rope) {
        if (ca_rope[0].pair_tag != LTX2_ROPE_AV_HEAD ||
            ca_rope[1].pair_tag != LTX2_ROPE_AV_TAIL) {
            fail("ca_rope is not a two-element AV pair -- build it with ltx2_build_ca_rope_coords");
            return;
        }
        if (ca_rope[0].n_axes != 1 || ca_rope[1].n_axes != 1) {
            fail("both cross-modal RoPE schedules are 1-axis (the time coordinate only)");
            return;
        }
        ca_v = &ca_rope[0];
        ca_a = &ca_rope[1];
    }

    const struct ltx2_stream_modulation * mv = mod ? &mod->video : nullptr;
    const struct ltx2_stream_modulation * ma = mod ? &mod->audio : nullptr;
    // Per-token conditioning: the video stream's [dim, 9] modulation only.
    // See ltx2_modulation::n_cond_tokens. `mvc` null (or nc 0) is the scalar
    // path every previously-verified render takes.
    const struct ltx2_stream_modulation * mvc = (mod && mod->n_cond_tokens > 0)
                                                ? &mod->video_cond : nullptr;
    const int64_t nc = mvc ? mod->n_cond_tokens : 0;
    const struct ltx2_cond_span sp_nc = ltx2_span_of(mod, nc);
    // A PARTIALLY-FILLED video_cond IS REFUSED, not tolerated. A null shift or
    // scale is the identity everywhere else in this file, and that convention is
    // right for the unconditional CFG branch -- but here it would apply an
    // IDENTITY affine to the conditioned rows while the rest get the real
    // modulation, and a null conditioned gate would silently put the NOISY gate
    // on every token. Both run, both look plausible, and neither is the
    // reference. The caller either has all nine values or has no business
    // setting n_cond_tokens.
    if (mvc) {
        const struct ltx2_mod3 * tri[3] = { &mvc->self_attn, &mvc->cross_attn, &mvc->ff };
        for (int k = 0; k < 3; k++) {
            if (!tri[k]->shift || !tri[k]->scale || !tri[k]->gate) {
                fail("n_cond_tokens is set but video_cond triple is incomplete -- "
                     "per-token conditioning needs all of (shift, scale, gate) for "
                     "self_attn, cross_attn and ff");
                return;
            }
        }
    }

    struct ggml_tensor * v = *video;
    struct ggml_tensor * a = *audio;
    struct ggml_tensor * d = nullptr;

    // ---- 1. self-attention -------------------------------------------------
    // The only two modules that take positions: attn1 on the video's 3-axis
    // grid, audio_attn1 on the audio's own 1-axis schedule.
    {
        struct ggml_tensor * h = ltx2_mod_norm3_split(ctx, v, mv ? &mv->self_attn : nullptr,
                                                     mvc ? &mvc->self_attn : nullptr, sp_nc, eps);
        d = ltx2_build_gated_attention(ctx, h, h, &w->attn1,
                                       w->video_n_heads, w->video_head_dim, eps, fa, rope_v);
        if (!d) {
            fail("attn1 (video self-attention) refused to build");
            return;
        }
        v = ltx2_gated_residual_split_span(ctx, v, d, mv ? mv->self_attn.gate : nullptr,
                                           mvc ? mvc->self_attn.gate : nullptr, &sp_nc);
    }
    {
        struct ggml_tensor * h = ltx2_mod_norm3(ctx, a, ma ? &ma->self_attn : nullptr, eps);
        d = ltx2_build_gated_attention(ctx, h, h, &w->audio_attn1,
                                       w->audio_n_heads, w->audio_head_dim, eps, fa, rope_a);
        if (!d) {
            fail("audio_attn1 (audio self-attention) refused to build");
            return;
        }
        a = ltx2_gated_residual(ctx, a, d, ma ? ma->self_attn.gate : nullptr);
    }

    // ---- 2. cross-attention to the text conditioning -----------------------
    // config cross_attention_norm=true, which is what the [dim, 2]
    // prompt_scale_shift_table pays for: the conditioning is normed and
    // modulated on its way in, not used raw.
    //
    // A null text stream skips its module rather than substituting the stream
    // itself: double_self_attention=false, so attn2 is genuine cross-attention
    // and feeding it `v` would silently turn it into a second self-attention.
    if (text_video) {
        struct ggml_tensor * h = ltx2_mod_norm3_split(ctx, v, mv ? &mv->cross_attn : nullptr,
                                                     mvc ? &mvc->cross_attn : nullptr, sp_nc, eps);
        struct ggml_tensor * c = ltx2_mod_affine(ctx, text_video, mv ? &mv->prompt : nullptr);
        d = ltx2_build_gated_attention(ctx, h, c, &w->attn2,
                                       w->video_n_heads, w->video_head_dim, eps, fa, nullptr);
        if (!d) {
            fail("attn2 (video x text) refused to build");
            return;
        }
        v = ltx2_gated_residual_split_span(ctx, v, d, mv ? mv->cross_attn.gate : nullptr,
                                           mvc ? mvc->cross_attn.gate : nullptr, &sp_nc);
    }
    if (text_audio) {
        struct ggml_tensor * h = ltx2_mod_norm3(ctx, a, ma ? &ma->cross_attn : nullptr, eps);
        struct ggml_tensor * c = ltx2_mod_affine(ctx, text_audio, ma ? &ma->prompt : nullptr);
        d = ltx2_build_gated_attention(ctx, h, c, &w->audio_attn2,
                                       w->audio_n_heads, w->audio_head_dim, eps, fa, nullptr);
        if (!d) {
            fail("audio_attn2 (audio x text) refused to build");
            return;
        }
        a = ltx2_gated_residual(ctx, a, d, ma ? ma->cross_attn.gate : nullptr);
    }

    // ---- 3. cross-modal attention, both directions at once -----------------
    // All four modulated views are taken from the streams AS THEY STAND NOW,
    // before either delta lands. Adding the a2v delta to the video first and
    // then reading that video as the v2a key/value would make the block depend
    // on an ordering the architecture does not have -- and would still run, and
    // still look plausible, which is exactly why it is worth being explicit.
    //
    // RoPE HERE IS PER-SIDE. Query and key sequences differ in length (video
    // patches vs audio frames), so one table cannot cover both -- which is why
    // this used to pass null. The reference passes two:
    //
    //     video_cross_attn_rotary_emb = self.cross_attn_rope(video_coords[:, 0:1, :])
    //     audio_cross_attn_rotary_emb = self.cross_attn_audio_rope(audio_coords[:, 0:1, :])
    //     ... audio_to_video_attn(query_rotary_emb=ca_video, key_rotary_emb=ca_audio)
    //     ... video_to_audio_attn(query_rotary_emb=ca_audio, key_rotary_emb=ca_video)
    //
    // i.e. a 1-axis schedule over each modality's TIME coordinate in seconds,
    // against a shared max_pos of max(pos_embed_max_pos, audio_pos_embed_max_pos).
    // The two streams are put on a common clock, which is the whole point of the
    // cross-modal step.
    {
        // The pair is chosen by DIRECTION, so both sides of a2v read pair 0 and
        // both sides of v2a read pair 1. Reading the audio side by its q/kv role
        // instead -- audio as a2v's key/value from pair 1, as v2a's query from
        // pair 0 -- had the audio table's two pairs exactly swapped.
        struct ggml_tensor * v_q  = ltx2_mod_norm(ctx, v, mv ? &mv->av_a2v : nullptr, eps);
        struct ggml_tensor * a_kv = ltx2_mod_norm(ctx, a, ma ? &ma->av_a2v : nullptr, eps);
        struct ggml_tensor * a_q  = ltx2_mod_norm(ctx, a, ma ? &ma->av_v2a : nullptr, eps);
        struct ggml_tensor * v_kv = ltx2_mod_norm(ctx, v, mv ? &mv->av_v2a : nullptr, eps);

        struct ggml_tensor * dv = ltx2_build_gated_attention_qk(
            ctx, v_q, a_kv, &w->audio_to_video_attn,
            w->cross_n_heads, w->cross_head_dim, eps, fa, ca_v, ca_a);
        if (!dv) {
            fail("audio_to_video_attn refused to build");
            return;
        }
        struct ggml_tensor * da = ltx2_build_gated_attention_qk(
            ctx, a_q, v_kv, &w->video_to_audio_attn,
            w->cross_n_heads, w->cross_head_dim, eps, fa, ca_a, ca_v);
        if (!da) {
            fail("video_to_audio_attn refused to build");
            return;
        }

        v = ltx2_gated_residual(ctx, v, dv, mv ? mv->av_gate : nullptr);
        a = ltx2_gated_residual(ctx, a, da, ma ? ma->av_gate : nullptr);
    }

    // ---- 4. feed-forward ---------------------------------------------------
    // share_ff=false, so the two streams have their own.
    {
        struct ggml_tensor * h = ltx2_mod_norm3_split(ctx, v, mv ? &mv->ff : nullptr,
                                                     mvc ? &mvc->ff : nullptr, sp_nc, eps);
        v = ltx2_gated_residual_split_span(ctx, v, ltx2_block_ff(ctx, h, &w->ff),
                                           mv ? mv->ff.gate : nullptr,
                                           mvc ? mvc->ff.gate : nullptr, &sp_nc);
    }
    {
        struct ggml_tensor * h = ltx2_mod_norm3(ctx, a, ma ? &ma->ff : nullptr, eps);
        a = ltx2_gated_residual(ctx, a, ltx2_block_ff(ctx, h, &w->audio_ff), ma ? ma->ff.gate : nullptr);
    }

    *video = v;
    *audio = a;
}

void ltx2_build_av_block(
    struct ggml_context * ctx,
    struct ggml_tensor ** video,
    struct ggml_tensor ** audio,
    struct ggml_tensor  * text_video,
    struct ggml_tensor  * text_audio,
    const struct ltx2_block_weights * w,
    const struct ltx2_modulation    * mod,
    const struct ltx2_rope          * rope
) {
    ltx2_build_av_block_ca(ctx, video, audio, text_video, text_audio, w, mod, rope, nullptr);
}

// ===========================================================================
// The model: config KV, load, forward
//
// Everything below reads its architectural constants from the DiT GGUF's
// `config` KV. Nothing is hard-coded; a key that is needed and absent is a
// named failure. Ignoring this KV cost Task 5 two Critical findings (a missing
// connector RoPE and a missing output norm), both of which the config states.
// ===========================================================================

#include "gguf.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cstring>
#include <map>
#include <set>
#include <string>
#include <unordered_map>

// ---------------------------------------------------------------------------
// Config KV
//
// A hand-rolled scanner rather than a JSON dependency: the `config` KV is two
// flat objects, and the ONE key that appears in both sections (`_class_name`)
// is not read here. The scan is nonetheless confined to the `transformer`
// section so a future `scheduler` key cannot shadow a transformer one.
// ---------------------------------------------------------------------------

namespace {

std::string cfg_section(const std::string & json, const char * name) {
    const std::string needle = std::string("\"") + name + "\"";
    size_t p = json.find(needle);
    if (p == std::string::npos) {
        return std::string();
    }
    p = json.find('{', p + needle.size());
    if (p == std::string::npos) {
        return std::string();
    }
    int depth = 0;
    for (size_t i = p; i < json.size(); i++) {
        if (json[i] == '{') { depth++; }
        else if (json[i] == '}') {
            if (--depth == 0) {
                return json.substr(p, i - p + 1);
            }
        }
    }
    return std::string();
}

// Position just past the ':' of "key": within `s`, or npos.
size_t cfg_value_at(const std::string & s, const char * key) {
    const std::string needle = std::string("\"") + key + "\"";
    size_t p = 0;
    for (;;) {
        p = s.find(needle, p);
        if (p == std::string::npos) {
            return std::string::npos;
        }
        const size_t c = s.find_first_not_of(" \t\r\n", p + needle.size());
        if (c != std::string::npos && s[c] == ':') {
            return s.find_first_not_of(" \t\r\n", c + 1);
        }
        p += needle.size();
    }
}

bool cfg_num(const std::string & s, const char * key, double & out) {
    const size_t v = cfg_value_at(s, key);
    if (v == std::string::npos) {
        return false;
    }
    char * next = nullptr;
    const double d = strtod(s.c_str() + v, &next);
    if (next == s.c_str() + v) {
        return false;
    }
    out = d;
    return true;
}

bool cfg_flag(const std::string & s, const char * key, int & out) {
    const size_t v = cfg_value_at(s, key);
    if (v == std::string::npos) {
        return false;
    }
    if (s.compare(v, 4, "true") == 0)  { out = 1; return true; }
    if (s.compare(v, 5, "false") == 0) { out = 0; return true; }
    return false;
}

bool cfg_nums(const std::string & s, const char * key, float * out, int n) {
    const size_t v = cfg_value_at(s, key);
    if (v == std::string::npos || s[v] != '[') {
        return false;
    }
    const char * p = s.c_str() + v + 1;
    for (int i = 0; i < n; i++) {
        char * next = nullptr;
        const double d = strtod(p, &next);
        if (next == p) {
            return false;
        }
        out[i] = (float) d;
        p = next;
        while (*p == ',' || *p == ' ' || *p == '\n' || *p == '\r' || *p == '\t') { p++; }
    }
    return true;
}

// A JSON string value: `out` gets the contents without the quotes. Returns
// false if the key is absent or its value is not a quoted string -- which
// includes `null`, and the caller of the scheduler parse relies on that
// distinction (see cfg_is_null).
bool cfg_str(const std::string & s, const char * key, std::string & out) {
    const size_t v = cfg_value_at(s, key);
    if (v == std::string::npos || s[v] != '"') {
        return false;
    }
    const size_t e = s.find('"', v + 1);
    if (e == std::string::npos) {
        return false;
    }
    out = s.substr(v + 1, e - v - 1);
    return true;
}

// PRESENT AND EXPLICITLY null -- which is not the same as absent, and the
// difference is load-bearing: the distilled checkpoint writes `"shifting": null`
// to say "no sigma shifting", while a key that is simply missing means the
// converter or the checkpoint diverged and nothing should be assumed.
bool cfg_is_null(const std::string & s, const char * key) {
    const size_t v = cfg_value_at(s, key);
    return v != std::string::npos && s.compare(v, 4, "null") == 0;
}

}  // namespace

bool ltx2_config_parse(const char * json, struct ltx2_config * out, char * err, int err_cap) {
    if (!json || !out) {
        return false;
    }
    *out = {};

    const std::string all(json);
    const std::string s = cfg_section(all, "transformer");
    if (s.empty()) {
        if (err && err_cap > 0) {
            snprintf(err, (size_t) err_cap, "config KV has no \"transformer\" section");
        }
        return false;
    }

    const char * missing = nullptr;
    auto need_i = [&](const char * k, int & dst) {
        double d = 0.0;
        if (!missing && !cfg_num(s, k, d)) { missing = k; return; }
        dst = (int) llround(d);
    };
    auto need_f = [&](const char * k, float & dst) {
        double d = 0.0;
        if (!missing && !cfg_num(s, k, d)) { missing = k; return; }
        dst = (float) d;
    };
    auto need_b = [&](const char * k, int & dst) {
        if (!missing && !cfg_flag(s, k, dst)) { missing = k; }
    };

    need_i("num_layers",                       out->num_layers);
    need_i("num_attention_heads",              out->num_attention_heads);
    need_i("attention_head_dim",               out->attention_head_dim);
    need_i("audio_num_attention_heads",        out->audio_num_attention_heads);
    need_i("audio_attention_head_dim",         out->audio_attention_head_dim);
    need_i("cross_attention_dim",              out->cross_attention_dim);
    need_i("audio_cross_attention_dim",        out->audio_cross_attention_dim);
    need_i("caption_channels",                 out->caption_channels);
    need_i("in_channels",                      out->in_channels);
    need_i("out_channels",                     out->out_channels);
    need_i("audio_out_channels",               out->audio_out_channels);
    need_f("norm_eps",                         out->norm_eps);
    need_f("positional_embedding_theta",       out->positional_embedding_theta);
    // Not a struct field -- ltx2_config carries no rope_type and the pairing is
    // an ltx2_ctx knob -- but the default IS derived from this key (task 7f), so
    // a checkpoint that disagrees must not pass silently.
    {
        const size_t p = s.find("\"rope_type\"");
        if (p != std::string::npos) {
            const size_t q = s.find('"', s.find(':', p) + 1);
            const size_t r = (q == std::string::npos) ? q : s.find('"', q + 1);
            const std::string v = (r == std::string::npos) ? std::string() : s.substr(q + 1, r - q - 1);
            if (!v.empty() && v != "split") {
                fprintf(stderr, "ltx2_config_parse: WARNING -- this checkpoint declares "
                                "rope_type=\"%s\", but the built-in default pairing is SPLIT_HALF "
                                "(chosen for rope_type=\"split\"; see task-7f-report.md). Call "
                                "ltx2_set_rope_pairing(LTX2_ROPE_PAIR_INTERLEAVED) if that is what "
                                "\"%s\" means, and re-rank it -- do not assume.\n",
                        v.c_str(), v.c_str());
            }
        }
    }
    need_f("timestep_scale_multiplier",        out->timestep_scale_multiplier);
    need_f("av_ca_timestep_scale_multiplier",  out->av_ca_timestep_scale_multiplier);
    need_i("connector_num_layers",             out->connector_num_layers);
    need_i("connector_num_learnable_registers", out->connector_num_learnable_registers);
    need_i("connector_num_attention_heads",    out->connector_num_attention_heads);
    need_i("audio_connector_num_attention_heads", out->audio_connector_num_attention_heads);
    need_b("connector_norm_output",            out->connector_norm_output);
    // OPTIONAL, and the only optional int here: this is the TOKENIZER's
    // max_length, not a transformer hyper-parameter, so no shipped LTX-2.x
    // `config` KV carries it. diffusers 0.40 fixes it at 1024 in every LTX-2.x
    // pipeline. Accept an override if some future checkpoint states it.
    out->connector_max_sequence_length = 1024;
    {
        const size_t p = s.find("\"connector_max_sequence_length\"");
        if (p != std::string::npos) {
            const int v = atoi(s.c_str() + s.find(':', p) + 1);
            if (v > 0) { out->connector_max_sequence_length = v; }
        }
    }
    need_b("use_audio_video_cross_attention",  out->use_audio_video_cross_attention);
    need_b("use_embeddings_connector",         out->use_embeddings_connector);
    need_b("causal_temporal_positioning",      out->causal_temporal_positioning);
    need_b("use_middle_indices_grid",          out->use_middle_indices_grid);
    need_b("use_keyframes_abs_pos_embedding",  out->use_keyframes_abs_pos_embedding);
    need_b("norm_elementwise_affine",          out->norm_elementwise_affine);

    // text_encoder_norm_type. A STRING key, and the one place where an
    // unrecognised value must refuse rather than default: this selects whether
    // the 49 hidden states are normalized before the aggregate projection, and
    // the two readings differ by a 25-30x reweighting of the states. A silent
    // default here is the defect this key was found by.
    if (!missing) {
        std::string ten;
        if (!cfg_str(s, "text_encoder_norm_type", ten)) {
            missing = "text_encoder_norm_type";
        } else if (ten == "PER_TOKEN_RMS") {
            out->text_encoder_norm_type = LTX2_TEXT_ENC_NORM_PER_TOKEN_RMS;
        } else if (ten == "NONE" || ten == "none") {
            out->text_encoder_norm_type = LTX2_TEXT_ENC_NORM_NONE;
        } else {
            if (err && err_cap > 0) {
                snprintf(err, (size_t) err_cap,
                         "config KV declares text_encoder_norm_type=\"%s\", which this build does "
                         "not implement. It selects how the 49 encoder hidden states are scaled "
                         "before the aggregate projection; guessing would silently reweight the "
                         "whole text conditioning.", ten.c_str());
            }
            return false;
        }
    }

    if (!missing && !cfg_nums(s, "positional_embedding_max_pos", out->positional_embedding_max_pos, 3)) {
        missing = "positional_embedding_max_pos";
    }
    if (!missing && !cfg_nums(s, "audio_positional_embedding_max_pos",
                              &out->audio_positional_embedding_max_pos, 1)) {
        missing = "audio_positional_embedding_max_pos";
    }
    if (!missing && !cfg_nums(s, "connector_positional_embedding_max_pos",
                              &out->connector_positional_embedding_max_pos, 1)) {
        missing = "connector_positional_embedding_max_pos";
    }

    if (missing) {
        if (err && err_cap > 0) {
            snprintf(err, (size_t) err_cap,
                     "config KV transformer section is missing or malformed at key \"%s\"", missing);
        }
        return false;
    }

    // Sanity that a divergent config cannot slip past as zeroes.
    struct { const char * k; int v; } positive[] = {
        { "num_layers",                out->num_layers },
        { "num_attention_heads",       out->num_attention_heads },
        { "attention_head_dim",        out->attention_head_dim },
        { "audio_num_attention_heads", out->audio_num_attention_heads },
        { "audio_attention_head_dim",  out->audio_attention_head_dim },
        { "cross_attention_dim",       out->cross_attention_dim },
        { "audio_cross_attention_dim", out->audio_cross_attention_dim },
        { "in_channels",               out->in_channels },
        { "out_channels",              out->out_channels },
        { "audio_out_channels",        out->audio_out_channels },
        { "connector_num_layers",      out->connector_num_layers },
        { "connector_num_learnable_registers", out->connector_num_learnable_registers },
        { "connector_num_attention_heads",     out->connector_num_attention_heads },
        { "audio_connector_num_attention_heads", out->audio_connector_num_attention_heads },
    };
    for (const auto & p : positive) {
        if (p.v <= 0) {
            if (err && err_cap > 0) {
                snprintf(err, (size_t) err_cap, "config KV key \"%s\" is %d, must be positive", p.k, p.v);
            }
            return false;
        }
    }
    if (!(out->norm_eps > 0.0f) || !(out->positional_embedding_theta > 1.0f)) {
        if (err && err_cap > 0) {
            snprintf(err, (size_t) err_cap,
                     "config KV norm_eps=%g / positional_embedding_theta=%g are out of range",
                     (double) out->norm_eps, (double) out->positional_embedding_theta);
        }
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// The `scheduler` section. See the header for why this is read rather than
// hardcoded, and for the full list of what the distilled checkpoint carries.
// ---------------------------------------------------------------------------

bool ltx2_scheduler_config_parse(const char * json, struct ltx2_scheduler_config * out,
                                 char * err, int err_cap) {
    if (!json || !out) {
        return false;
    }
    *out = {};
    out->default_steps = -1;

    auto bail = [&](const char * fmt, const char * a, const char * b) {
        if (err && err_cap > 0) { snprintf(err, (size_t) err_cap, fmt, a, b); }
        return false;
    };

    const std::string all(json);
    const std::string s = cfg_section(all, "scheduler");
    if (s.empty()) {
        return bail("config KV has no \"%s\" section%s", "scheduler", "");
    }

    std::string cls;
    if (!cfg_str(s, "_class_name", cls)) {
        return bail("scheduler section is missing or malformed at key \"%s\"%s", "_class_name", "");
    }
    // The ONE class this file implements an integrator for. Anything else is a
    // named refusal: LTX-2.5's transformer predicts a velocity and the caller
    // integrates it with an Euler step, which is right for rectified flow and
    // wrong for a DDPM/DDIM-style scheduler. Both would run.
    if (cls != "RectifiedFlowScheduler") {
        return bail("scheduler _class_name is \"%s\", and the only integrator implemented here is "
                    "the rectified-flow Euler step (\"RectifiedFlowScheduler\"). Running it "
                    "against a different scheduler produces plausible video from the wrong "
                    "trajectory.%s", cls.c_str(), "");
    }
    snprintf(out->class_name, sizeof(out->class_name), "%s", cls.c_str());

    double d = 0.0;
    if (!cfg_num(s, "num_train_timesteps", d)) {
        return bail("scheduler section is missing or malformed at key \"%s\"%s",
                    "num_train_timesteps", "");
    }
    out->num_train_timesteps = (int) llround(d);
    if (out->num_train_timesteps <= 0) {
        return bail("scheduler num_train_timesteps must be positive%s%s", "", "");
    }

    std::string samp;
    if (!cfg_str(s, "sampler", samp)) {
        return bail("scheduler section is missing or malformed at key \"%s\"%s", "sampler", "");
    }
    if      (samp == "LinearQuadratic") { out->sampler = LTX2_SIGMA_LINEAR_QUADRATIC; }
    else if (samp == "Uniform")         { out->sampler = LTX2_SIGMA_UNIFORM; }
    else {
        return bail("scheduler sampler is \"%s\", which is neither \"LinearQuadratic\" nor "
                    "\"Uniform\". The sigma schedule is the whole difference between the "
                    "distilled and dev checkpoints, so an unknown one is refused rather than "
                    "defaulted.%s", samp.c_str(), "");
    }

    // shifting / base_resolution: REQUIRED TO BE PRESENT, allowed to be null.
    // Absent means the converter or the checkpoint diverged; present and
    // non-null means resolution-dependent sigma shifting, which nothing here
    // implements. Neither is silently ignored.
    if (cfg_is_null(s, "shifting")) {
        out->has_shifting = 0;
    } else if (cfg_str(s, "shifting", cls)) {
        out->has_shifting = 1;
        snprintf(out->shifting, sizeof(out->shifting), "%s", cls.c_str());
        return bail("scheduler shifting is \"%s\": this checkpoint asks for resolution-dependent "
                    "sigma shifting, which is not implemented here. The distilled checkpoint "
                    "carries null.%s", out->shifting, "");
    } else {
        return bail("scheduler section is missing or malformed at key \"%s\" (expected a string "
                    "or null)%s", "shifting", "");
    }

    if (cfg_is_null(s, "base_resolution")) {
        out->has_base_resolution = 0;
    } else if (cfg_num(s, "base_resolution", d)) {
        out->has_base_resolution = 1;
        out->base_resolution = (float) d;
        return bail("scheduler base_resolution is set (%s), which only means anything alongside a "
                    "shifting mode this file does not implement%s",
                    std::to_string(d).c_str(), "");
    } else {
        return bail("scheduler section is missing or malformed at key \"%s\" (expected a number "
                    "or null)%s", "base_resolution", "");
    }

    // OPTIONAL, and -1 when absent. No LTX-2.5 config seen carries one; the
    // field exists so that a checkpoint which does is honoured rather than
    // overridden, and so that "the file did not say" is a value a caller can
    // read instead of a number this file invented. Both spellings upstream
    // uses are accepted.
    if (cfg_num(s, "num_inference_steps", d) || cfg_num(s, "default_num_inference_steps", d)) {
        out->default_steps = (int) llround(d);
        if (out->default_steps <= 0) {
            return bail("scheduler carries an inference step count of %s, which is not a usable "
                        "step budget%s", std::to_string(out->default_steps).c_str(), "");
        }
    }
    return true;
}

int ltx2_distilled_sigmas(float * out, int cap) {
    // diffusers pipelines/ltx2/utils.py:26 DISTILLED_SIGMA_VALUES, plus the
    // terminal 0 that FlowMatchEulerDiscreteScheduler.set_timesteps appends.
    static const float kD[9] = {
        1.0f, 0.99375f, 0.9875f, 0.98125f, 0.975f, 0.909375f, 0.725f, 0.421875f, 0.0f
    };
    if (!out || cap < 9) {
        return -1;
    }
    memcpy(out, kD, sizeof(kD));
    return 9;
}

int ltx2_sigma_schedule(const struct ltx2_scheduler_config * s, int n_steps,
                        float * out, int cap) {
    if (!s || !out || n_steps < 1 || cap < n_steps + 1) {
        return -1;
    }
    if (s->sampler == LTX2_SIGMA_UNIFORM) {
        for (int i = 0; i <= n_steps; i++) {
            out[i] = 1.0f - (float) i / (float) n_steps;
        }
        return n_steps + 1;
    }

    // LinearQuadratic, transliterated from LTX-Video's linear_quadratic_schedule:
    // uniform sigma spacing over the first half of the steps, quadratic over the
    // second, then 1 - x so the run starts at pure noise.
    //
    // With n_steps == 1 there is no quadratic half to build (quadratic_steps
    // would be 0 and its square a division by zero), so the single step is the
    // whole interval -- which is also what the formula limits to.
    const int linear_steps = n_steps / 2;
    if (linear_steps < 1 || linear_steps >= n_steps) {
        for (int i = 0; i <= n_steps; i++) {
            out[i] = 1.0f - (float) i / (float) n_steps;
        }
        return n_steps + 1;
    }
    const double threshold_noise = 0.025;
    const double quadratic_steps = (double) (n_steps - linear_steps);
    const double diff  = (double) linear_steps - threshold_noise * (double) n_steps;
    const double qc    = diff / ((double) linear_steps * quadratic_steps * quadratic_steps);
    const double lc    = threshold_noise / (double) linear_steps
                         - 2.0 * diff / (quadratic_steps * quadratic_steps);
    const double konst = qc * (double) linear_steps * (double) linear_steps;

    for (int i = 0; i < linear_steps; i++) {
        out[i] = (float) (1.0 - (double) i * threshold_noise / (double) linear_steps);
    }
    for (int i = linear_steps; i < n_steps; i++) {
        const double x = qc * (double) i * (double) i + lc * (double) i + konst;
        out[i] = (float) (1.0 - x);
    }
    out[n_steps] = 0.0f;
    return n_steps + 1;
}

// ---------------------------------------------------------------------------
// The text encoder's `ltx2.encoder.*` KV -- the C++ side of the contract
// convert_ltx2_to_gguf.py's CONTRACT comment (above ENCODER_FULL_ATTENTION)
// documents. Nothing here invents a default: a key this needs and cannot
// find is a hard, named failure, matching ltx2_config_parse's contract.
// ---------------------------------------------------------------------------

bool ltx2_encoder_config_parse(const struct gguf_context * g, struct ltx2_encoder_config * out,
                                char * err, int err_cap) {
    if (!g || !out) {
        return false;
    }
    *out = {};

    const char * missing = nullptr;
    auto need_u32 = [&](const char * key, int & dst) {
        if (missing) { return; }
        const int64_t k = gguf_find_key(g, key);
        if (k < 0 || gguf_get_kv_type(g, k) != GGUF_TYPE_UINT32) { missing = key; return; }
        dst = (int) gguf_get_val_u32(g, k);
    };
    auto need_f32 = [&](const char * key, float & dst) {
        if (missing) { return; }
        const int64_t k = gguf_find_key(g, key);
        if (k < 0 || gguf_get_kv_type(g, k) != GGUF_TYPE_FLOAT32) { missing = key; return; }
        dst = gguf_get_val_f32(g, k);
    };
    auto need_bool = [&](const char * key, int & dst) {
        if (missing) { return; }
        const int64_t k = gguf_find_key(g, key);
        if (k < 0 || gguf_get_kv_type(g, k) != GGUF_TYPE_BOOL) { missing = key; return; }
        dst = gguf_get_val_bool(g, k) ? 1 : 0;
    };

    need_u32("ltx2.encoder.block_count",                out->block_count);
    need_u32("ltx2.encoder.hidden_size",                out->hidden_size);
    need_u32("ltx2.encoder.intermediate_size",          out->intermediate_size);
    need_u32("ltx2.encoder.vocab_size",                 out->vocab_size);
    need_u32("ltx2.encoder.num_attention_heads",        out->num_attention_heads);
    need_u32("ltx2.encoder.head_dim",                   out->head_dim);
    need_u32("ltx2.encoder.global_head_dim",            out->global_head_dim);
    need_u32("ltx2.encoder.num_key_value_heads",        out->num_key_value_heads);
    need_u32("ltx2.encoder.num_global_key_value_heads", out->num_global_key_value_heads);
    need_u32("ltx2.encoder.num_kv_shared_layers",       out->num_kv_shared_layers);
    need_u32("ltx2.encoder.sliding_window",             out->sliding_window);
    need_f32("ltx2.encoder.rms_norm_eps",               out->rms_norm_eps);
    need_bool("ltx2.encoder.attention_k_eq_v",          out->attention_k_eq_v);
    need_f32("ltx2.encoder.rope_theta_sliding",         out->rope_theta_sliding);
    need_f32("ltx2.encoder.rope_theta_full",            out->rope_theta_full);
    need_f32("ltx2.encoder.rope_partial_rotary_factor_sliding", out->rope_partial_rotary_factor_sliding);
    need_f32("ltx2.encoder.rope_partial_rotary_factor_full",    out->rope_partial_rotary_factor_full);

    if (missing) {
        if (err && err_cap > 0) {
            snprintf(err, (size_t) err_cap, "encoder GGUF missing/malformed KV \"%s\"", missing);
        }
        return false;
    }

    if (out->block_count <= 0 || out->block_count > LTX2_ENCODER_MAX_LAYERS) {
        if (err && err_cap > 0) {
            snprintf(err, (size_t) err_cap,
                     "ltx2.encoder.block_count=%d is out of range (1..%d)",
                     out->block_count, LTX2_ENCODER_MAX_LAYERS);
        }
        return false;
    }

    // The per-layer array. Element type must be the INT32 the converter writes
    // (a python int list -> gguf.GGUFValueType.INT32 array; see gguf-py's
    // GGUFValueType.get_type).
    const char * lkey = "ltx2.encoder.layer_is_full_attention";
    const int64_t lid = gguf_find_key(g, lkey);
    if (lid < 0 || gguf_get_kv_type(g, lid) != GGUF_TYPE_ARRAY || gguf_get_arr_type(g, lid) != GGUF_TYPE_INT32) {
        if (err && err_cap > 0) {
            snprintf(err, (size_t) err_cap, "encoder GGUF missing/malformed KV \"%s\"", lkey);
        }
        return false;
    }
    const size_t n = gguf_get_arr_n(g, lid);
    if (n != (size_t) out->block_count) {
        if (err && err_cap > 0) {
            snprintf(err, (size_t) err_cap,
                     "\"%s\" has %zu entries but block_count is %d", lkey, n, out->block_count);
        }
        return false;
    }
    const int32_t * data = (const int32_t *) gguf_get_arr_data(g, lid);
    for (size_t i = 0; i < n; i++) {
        out->layer_is_full_attention[i] = data[i] ? 1 : 0;
    }

    // KV SHARING IS NOT IMPLEMENTED, so a nonzero count is a hard, named
    // failure rather than a value that is read and then ignored. Gemma's
    // num_kv_shared_layers makes the last N blocks reuse an earlier block's
    // K/V instead of projecting their own; there is no such path anywhere in
    // this file, so accepting the key and running anyway would compute a
    // different model and say nothing. The shipped checkpoint carries 0.
    if (out->num_kv_shared_layers != 0) {
        if (err && err_cap > 0) {
            snprintf(err, (size_t) err_cap,
                     "ltx2.encoder.num_kv_shared_layers=%d, but cross-layer KV sharing is "
                     "not implemented -- refusing rather than silently computing a "
                     "different model", out->num_kv_shared_layers);
        }
        return false;
    }

    // Sanity: reject a KV set that decodes to a nonsensical geometry rather
    // than let it silently propagate into wrong tensor shapes downstream.
    if (out->hidden_size <= 0 || out->intermediate_size <= 0 || out->vocab_size <= 0 ||
        out->num_attention_heads <= 0 || out->head_dim <= 0 || out->global_head_dim <= 0 ||
        out->num_key_value_heads <= 0 || out->num_global_key_value_heads <= 0 ||
        out->sliding_window <= 0 || !(out->rms_norm_eps > 0.0f) ||
        !(out->rope_theta_sliding > 1.0f) || !(out->rope_theta_full > 1.0f) ||
        !(out->rope_partial_rotary_factor_sliding > 0.0f && out->rope_partial_rotary_factor_sliding <= 1.0f) ||
        !(out->rope_partial_rotary_factor_full > 0.0f && out->rope_partial_rotary_factor_full <= 1.0f)) {
        if (err && err_cap > 0) {
            snprintf(err, (size_t) err_cap, "encoder GGUF KV decoded to an out-of-range value");
        }
        return false;
    }

    return true;
}

int ltx2_segment_keyframe_plan(const int64_t * kf_lf, int n_kf,
                               int seg, int adv, int lf_seg, int temporal_compression,
                               int * pin_idx, int * tail_idx, int * tail_px, int max_tail) {
    if (pin_idx) { *pin_idx = -1; }
    if (!kf_lf || n_kf <= 0 || seg < 0 || lf_seg <= 0 || temporal_compression <= 0) { return 0; }
    const int64_t seg_lf0 = (int64_t) seg * (int64_t) (adv > 0 ? adv : 0);
    int n = 0;
    for (int i = 0; i < n_kf; i++) {
        const int64_t l = kf_lf[i] - seg_lf0;
        if (l < 0 || l >= lf_seg) { continue; }
        if (kf_lf[i] == 0 && seg == 0) {
            if (pin_idx) { *pin_idx = i; }
            continue;
        }
        if (n >= max_tail) { break; }
        if (tail_idx) { tail_idx[n] = i; }
        if (tail_px)  { tail_px[n]  = (int) (l == 0 ? 0 : 1 + (l - 1) * (int64_t) temporal_compression); }
        n++;
    }
    return n;
}

int ltx2_segment_cond_ranges(int64_t n_cond_head, const int64_t * pin_lf, int n_pins,
                             int64_t * f0, int64_t * f1, int max_ranges) {
    if (!f0 || !f1 || max_ranges <= 0) { return 0; }
    // Every held-clean latent frame as a one-frame range, sorted, then merged.
    // The head is one range [0, n_cond_head); a pin inside it adds nothing.
    std::vector<std::pair<int64_t, int64_t>> r;
    if (n_cond_head > 0) { r.emplace_back(0, n_cond_head); }
    for (int i = 0; i < n_pins && pin_lf; i++) {
        if (pin_lf[i] >= 0) { r.emplace_back(pin_lf[i], pin_lf[i] + 1); }
    }
    std::sort(r.begin(), r.end());
    int n = 0;
    for (const auto & [a, b] : r) {
        if (n > 0 && a <= f1[n-1]) { f1[n-1] = std::max(f1[n-1], b); continue; }
        if (n >= max_ranges) { break; }
        f0[n] = a; f1[n] = b; n++;
    }
    return n;
}

int ltx2_long_segment_overlap(int requested, int lf_seg, int temporal_compression,
                              char * why, int why_cap) {
    const int tc  = temporal_compression > 0 ? temporal_compression : 8;
    const int def = LTX2_LONG_SEGMENT_OVERLAP_FRAMES / tc;
    auto bail = [&](const char * fmt, int a, int b) {
        if (why && why_cap > 0) { snprintf(why, (size_t) why_cap, fmt, a, b); }
        return def;
    };
    if (why && why_cap > 0) { why[0] = '\0'; }
    if (lf_seg <= 1) {
        return bail("a %d-latent-frame segment is too short to overlap at all "
                    "(need at least 2)%.0s", lf_seg, 0);
    }
    if (requested <= 0) {
        return def;
    }
    // See the header: OV <= lf_seg/2 is OV <= adv, which is what keeps the pinned
    // head disjoint from the tail handed to the next segment.
    const int max_ov = lf_seg / 2;
    if (requested > max_ov) {
        return bail("%d latent frames is more than half of the %d-latent-frame segment, so the "
                    "pinned head and the tail handed to the next segment would overlap and the "
                    "never-denoised frames would compound", requested, lf_seg);
    }
    return requested;
}

// ---------------------------------------------------------------------------
// The video RoPE coordinate grid
//
// `causal_temporal_positioning: true` and `use_middle_indices_grid: true` are
// both set in the shipped checkpoint, and diffusers 0.36.0 has NEITHER concept
// -- there is no upstream to transliterate. This is the single point where a
// reading is committed. See the task-7 report for the basis and its confidence.
// ---------------------------------------------------------------------------

void ltx2_video_grid_coords(
    float * out,
    int n_frames, int height, int width,
    const struct ltx2_config * cfg,
    int spatial_compression, int temporal_compression,
    float fps
) {
    if (!out || n_frames <= 0 || height <= 0 || width <= 0) {
        return;
    }
    // THE COORDINATES ARE IN PIXEL/FRAME UNITS, NOT LATENT INDICES.
    //
    // ltx2_build_3d_rope_coords normalizes by `positional_embedding_max_pos`,
    // which the shipped config gives as [20, 2048, 2048]. 2048 is a PIXEL
    // extent and 20 a FRAME count -- neither is a latent extent -- so a latent
    // index handed to it is off by the VAE's compression factor (32 spatially,
    // 8 temporally). That is not a scale nuisance: the rotary frequencies run
    // geometrically from 1 to theta, so shrinking every position by 32x moves
    // the whole spatial position signal into a different frequency band from
    // the one the weights were trained against, and the attention loses spatial
    // position altogether.
    //
    // The reference is diffusers 0.36.0
    // LTXConditionPipeline._prepare_video_ids + _scale_video_ids
    // (pipelines/ltx/pipeline_ltx_condition.py:532-566), which multiplies the
    // latent meshgrid by [scale_factor_t, scale_factor, scale_factor] and then
    // maps the temporal axis with
    //     (t*scale_factor_t + 1 - scale_factor_t).clamp(min=0)
    // -- exactly `causal_temporal_positioning`: latent frame 0 covers one pixel
    // frame, every later latent frame covers scale_factor_t of them. The same
    // scaling appears in LTXPipeline as `rope_interpolation_scale =
    // (vae_temporal_compression_ratio / frame_rate, vae_spatial_compression_ratio,
    // vae_spatial_compression_ratio)` (pipeline_ltx.py:741-745).
    //
    // `use_middle_indices_grid` moves each coordinate from the FIRST pixel of
    // the span its latent covers to the span's centre.
    //
    // THE TEMPORAL AXIS IS IN SECONDS, NOT PIXEL FRAMES. This is the correction
    // the real reference forced: diffusers 0.40
    // `LTX2AudioVideoRotaryPosEmbed.prepare_video_coords` ends with
    //     pixel_coords[:, 0, ...] = pixel_coords[:, 0, ...] / fps
    // and `positional_embedding_max_pos[0] = 20` is therefore TWENTY SECONDS,
    // not twenty frames. Without the division the temporal coordinate is 24x
    // too large: at 25 output frames the four latent frames spanned
    // 2*(t/20)-1 in [-1.00, +1.05] instead of [-0.998, -0.913], a 24x
    // over-spread that puts the temporal rotation in a frequency band the
    // weights never saw -- and the error GROWS with the frame count, which is
    // the shape of the "25f flat, 9f not" asymmetry.
    //
    // The reference also derives frame 0's coordinate rather than special-casing
    // it: both ends of the span are clamped at 0 independently and THEN averaged,
    // so latent frame 0 lands at (0 + 1)/2 = 0.5 pixel frames, not at 0. The old
    // `(f == 0) ? 0` branch is gone with it.
    const bool mid    = cfg && cfg->use_middle_indices_grid;
    const bool causal = cfg && cfg->causal_temporal_positioning;
    const float S     = (float) (spatial_compression  > 0 ? spatial_compression  : 1);
    const float Tc    = (float) (temporal_compression > 0 ? temporal_compression : 1);
    // causal_offset in the reference: 1 with causal temporal positioning, 0
    // without. It is added to BOTH ends of the span before the clamp.
    const float coff  = causal ? 1.0f : 0.0f;
    const float rate  = (fps > 0.0f) ? fps : 1.0f;

    auto span_mid = [&](float start, float end) { return mid ? 0.5f * (start + end) : start; };

    int p = 0;
    for (int f = 0; f < n_frames; f++) {
        // Reference: pixel_coords[:,0] = (latent*Tc + causal_offset - Tc).clamp(0),
        // for the span's START and END separately, THEN the midpoint, THEN /fps.
        // Clamping each end before averaging is what makes latent frame 0 land
        // at 0.5/fps rather than at 0 -- taking the midpoint first and clamping
        // after would give a different (and smaller) first coordinate.
        // With causal positioning OFF there is no remap at all: latent f simply
        // covers pixel frames [Tc*f, Tc*(f+1)). The reference's `causal_offset =
        // 0` path would still subtract Tc, which collapses latents 0 and 1 onto
        // the same clamped coordinate -- that is a degenerate reading of a flag
        // the shipped checkpoint never sets, so it is not the one taken here.
        const float t0 = causal ? fmaxf(Tc * (float) f       + coff - Tc, 0.0f) : Tc * (float) f;
        const float t1 = causal ? fmaxf(Tc * (float) (f + 1) + coff - Tc, 0.0f) : Tc * (float) (f + 1);
        const float fc = span_mid(t0, t1) / rate;
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++, p++) {
                out[(size_t) p * 3 + 0] = fc;
                out[(size_t) p * 3 + 1] = span_mid(S * (float) y, S * (float) (y + 1));
                out[(size_t) p * 3 + 2] = span_mid(S * (float) x, S * (float) (x + 1));
            }
        }
    }
}

void ltx2_audio_grid_coords(
    float * out,
    int n_frames,
    const struct ltx2_config * cfg,
    int audio_temporal_compression,
    int hop_length,
    int sample_rate
) {
    if (!out || n_frames <= 0 || hop_length <= 0 || sample_rate <= 0) {
        return;
    }
    // THE AUDIO RoPE COORDINATE IS IN SECONDS, exactly as the video's temporal
    // axis is. diffusers 0.40 `LTX2AudioVideoRotaryPosEmbed.prepare_audio_coords`:
    //
    //     grid_start_mel = grid_f * audio_scale_factor
    //     grid_start_mel = (grid_start_mel + causal_offset - audio_scale_factor).clip(min=0)
    //     grid_start_s   = grid_start_mel * hop_length / sampling_rate
    //     ... same for the end at (grid_f + patch_size_t) ...
    //
    // and `forward` then takes the midpoint of [start, end) and divides by
    // `audio_positional_embedding_max_pos[0]` = 20, which is therefore TWENTY
    // SECONDS. We were feeding the raw latent index p against the same 20, i.e.
    // a coordinate (sample_rate/hop_length/scale) = 100x too large for this
    // checkpoint -- the same bug class as the video temporal axis, on the axis
    // that never reaches the video.
    //
    // audio_temporal_compression is `scale_factors[0]` / `audio_scale_factor`.
    // For LTX-2.5's audio VAE it is 4: ch_mult [1,2,4] gives two resampling
    // levels and each halves TIME as well as mel, so one latent frame is four
    // STFT hops. It MUST be the same number that sized the latent --
    // llama_video_diffusion_ltx2_txt2vid takes both from
    // ltx2_audio_temporal_compression -- and the decoded-duration check at the
    // end of that function is what keeps the two honest.
    const int   Sa   = audio_temporal_compression > 0 ? audio_temporal_compression : 1;
    const bool  caus = cfg && cfg->causal_temporal_positioning;
    const float coff = caus ? 1.0f : 0.0f;
    const float sec_per_mel = (float) hop_length / (float) sample_rate;

    for (int f = 0; f < n_frames; f++) {
        // The non-causal branch is the plain scaled meshgrid, matching
        // ltx2_video_grid_coords: the reference's causal_offset = 0 path would
        // still subtract Sa and collapse latents 0 and 1 onto the same clamped
        // coordinate, which is a degenerate reading of a flag this checkpoint
        // never sets.
        const float m0 = caus ? fmaxf((float) (Sa * f)       + coff - (float) Sa, 0.0f)
                              : (float) (Sa * f);
        const float m1 = caus ? fmaxf((float) (Sa * (f + 1)) + coff - (float) Sa, 0.0f)
                              : (float) (Sa * (f + 1));
        // `forward` always averages the [start, end) pair -- there is no
        // use_middle_indices_grid branch on the audio side.
        out[f] = 0.5f * (m0 + m1) * sec_per_mel;
    }
}

// ---------------------------------------------------------------------------
// Tensor resolution
//
// Exact names with expected shapes. NOT suffix matching: the model-level
// `scale_shift_table` is [4096, 2] while `transformer_blocks.N.scale_shift_table`
// is [4096, 9], and a loader keyed on the suffix would mix them. Every shape is
// checked, so even an exact-name collision could not slip through.
// ---------------------------------------------------------------------------

namespace {

struct ltx2_adaln {
    struct ggml_tensor * te1_w = nullptr;
    struct ggml_tensor * te1_b = nullptr;
    struct ggml_tensor * te2_w = nullptr;
    struct ggml_tensor * te2_b = nullptr;
    struct ggml_tensor * lin_w = nullptr;
    struct ggml_tensor * lin_b = nullptr;
};

struct tensor_source {
    std::unordered_map<std::string, struct ggml_tensor *> byname;
    std::set<std::string> used;
    std::string          first_error;

    void fail(const std::string & msg) {
        if (first_error.empty()) {
            first_error = msg;
        }
    }

    struct ggml_tensor * find(const std::string & n) {
        auto it = byname.find(n);
        return it == byname.end() ? nullptr : it->second;
    }

    // ne < 0 means "any". Missing or mis-shaped is an error naming the tensor.
    struct ggml_tensor * req(const std::string & n, int64_t e0 = -1, int64_t e1 = -1) {
        struct ggml_tensor * t = find(n);
        if (!t) {
            fail("missing tensor \"" + n + "\"");
            return nullptr;
        }
        used.insert(n);
        if ((e0 >= 0 && t->ne[0] != e0) || (e1 >= 0 && t->ne[1] != e1)) {
            char buf[512];
            snprintf(buf, sizeof(buf),
                     "tensor \"%s\" has shape [%lld,%lld], expected [%lld,%lld]",
                     n.c_str(), (long long) t->ne[0], (long long) t->ne[1],
                     (long long) e0, (long long) e1);
            fail(buf);
        }
        return t;
    }

    // Present-or-not is legitimate (the video `ff` genuinely has no biases while
    // `audio_ff` has them). Shape is still checked when present.
    struct ggml_tensor * opt(const std::string & n, int64_t e0 = -1) {
        struct ggml_tensor * t = find(n);
        if (!t) {
            return nullptr;
        }
        used.insert(n);
        if (e0 >= 0 && t->ne[0] != e0) {
            char buf[512];
            snprintf(buf, sizeof(buf), "tensor \"%s\" has ne[0]=%lld, expected %lld",
                     n.c_str(), (long long) t->ne[0], (long long) e0);
            fail(buf);
        }
        return t;
    }

    int lb_act_bits  = 16;
    int lb_n_linears = 0;

    bool read_lb_path(struct ltx2_lb_path & p, const std::string & base,
                      int64_t d_in, int64_t & d_out) {
        struct ggml_tensor * u = find(base + ".u_sign");
        struct ggml_tensor * v = find(base + ".v_sign");
        struct ggml_tensor * h = find(base + ".h");
        struct ggml_tensor * g = find(base + ".g");
        struct ggml_tensor * l = find(base + ".l");
        const int present = (u != nullptr) + (v != nullptr) + (h != nullptr) + (g != nullptr) + (l != nullptr);
        if (present == 0) { return false; }
        if (present != 5) {
            fail("incomplete LittleBit factor set \"" + base + ".*\"");
            return false;
        }
        used.insert(base + ".u_sign");
        used.insert(base + ".v_sign");
        used.insert(base + ".h");
        used.insert(base + ".g");
        used.insert(base + ".l");
        if (u->type != GGML_TYPE_I8 || v->type != GGML_TYPE_I8 ||
            h->type != GGML_TYPE_F16 || g->type != GGML_TYPE_F16 || l->type != GGML_TYPE_F16) {
            fail("LittleBit factor set \"" + base + "\" has wrong tensor dtype (expected I8 signs, F16 scales)");
            return false;
        }
        const int64_t r  = l->ne[0];
        const int64_t rb = (r + 7) / 8;
        if (r <= 0 || u->ne[0] != rb || v->ne[0] != rb) {
            fail("LittleBit factor set \"" + base + "\" sign byte width disagrees with rank");
            return false;
        }
        if (d_in >= 0 && (v->ne[1] != d_in || g->ne[0] != d_in)) {
            fail("LittleBit factor set \"" + base + "\" input dim mismatch");
            return false;
        }
        if (d_out >= 0 && (u->ne[1] != d_out || h->ne[0] != d_out)) {
            fail("LittleBit factor set \"" + base + "\" output dim mismatch");
            return false;
        }
        if (u->ne[1] != h->ne[0] || v->ne[1] != g->ne[0]) {
            fail("LittleBit factor set \"" + base + "\" scale vector length mismatch");
            return false;
        }
        if (d_out < 0) { d_out = u->ne[1]; }
        p.u_sign = u; p.v_sign = v; p.h = h; p.g = g; p.l = l;
        return true;
    }

    // Load a linear weight as either dense `[d_in, d_out]` or LittleBit 1-bit `<name>.lb.*` (+ optional `.lb_res.*`).
    // Returns the resolved d_out (useful when d_out == -1 for FF widening).
    int64_t lin(struct ggml_tensor *& dense_slot, struct ltx2_lb_weight & lb_slot,
                const std::string & name, int64_t d_in, int64_t d_out) {
        dense_slot = nullptr;
        lb_slot = {};
        if (find(name)) {
            dense_slot = req(name, d_in, d_out);
            return dense_slot ? dense_slot->ne[1] : d_out;
        }
        int64_t resolved_out = d_out;
        if (read_lb_path(lb_slot.pri, name + ".lb", d_in, resolved_out)) {
            int64_t res_out = resolved_out;
            read_lb_path(lb_slot.res, name + ".lb_res", d_in, res_out);
            lb_slot.d_in     = d_in >= 0 ? d_in : lb_slot.pri.v_sign->ne[1];
            lb_slot.d_out    = resolved_out;
            lb_slot.act_bits = lb_act_bits;
            lb_n_linears++;
            return resolved_out;
        }
        fail("missing tensor \"" + name + "\" (and no LittleBit factor set \"" + name + ".lb.*\")");
        return d_out;
    }

    void attn(struct ltx2_attn_weights & w, const std::string & p,
              int64_t dq, int64_t dkv, int64_t inner, int64_t dout, int64_t n_heads) {
        w = {};
        lin(w.to_q,   w.to_q_lb,   p + ".to_q.weight",     dq,    inner);
        w.to_q_bias   = req(p + ".to_q.bias",              inner);
        lin(w.to_k,   w.to_k_lb,   p + ".to_k.weight",     dkv,   inner);
        w.to_k_bias   = req(p + ".to_k.bias",              inner);
        lin(w.to_v,   w.to_v_lb,   p + ".to_v.weight",     dkv,   inner);
        w.to_v_bias   = req(p + ".to_v.bias",              inner);
        lin(w.to_out, w.to_out_lb, p + ".to_out.0.weight", inner, dout);
        w.to_out_bias = req(p + ".to_out.0.bias",          dout);
        w.q_norm = req(p + ".q_norm.weight", inner);
        w.k_norm = req(p + ".k_norm.weight", inner);
        w.gate_w = req(p + ".to_gate_logits.weight", dq, n_heads);
        w.gate_b = req(p + ".to_gate_logits.bias",   n_heads);
    }

    void ff(struct ltx2_ff_weights & f, const std::string & p, int64_t dim) {
        f = {};
        const int64_t ff_dim = lin(f.in, f.in_lb, p + ".net.0.proj.weight", dim, -1);
        f.in_bias  = opt(p + ".net.0.proj.bias", ff_dim);
        lin(f.out, f.out_lb, p + ".net.2.weight", ff_dim, dim);
        f.out_bias = opt(p + ".net.2.bias", dim);
    }

    void adaln(ltx2_adaln & a, const std::string & p, int64_t dim, int64_t n_out) {
        a.te1_w = req(p + ".emb.timestep_embedder.linear_1.weight", 256, dim);
        a.te1_b = req(p + ".emb.timestep_embedder.linear_1.bias",   dim);
        a.te2_w = req(p + ".emb.timestep_embedder.linear_2.weight", dim, dim);
        a.te2_b = req(p + ".emb.timestep_embedder.linear_2.bias",   dim);
        a.lin_w = req(p + ".linear.weight", dim, n_out);
        a.lin_b = req(p + ".linear.bias",   n_out);
    }
};

}  // namespace

struct ltx2_ctx {
    struct ggml_context * ctx_w    = nullptr;   // DiT weights (data-backed)
    struct gguf_context * gguf     = nullptr;
    struct ggml_context * ctx_enc  = nullptr;   // encoder weights, if loaded
    struct gguf_context * gguf_enc = nullptr;

    struct ltx2_config cfg = {};
    struct ltx2_scheduler_config sched = {};

    int n_tensors      = 0;
    int n_tensors_used = 0;

    // LittleBit 1-bit DiT metadata
    int lb_n_linears   = 0;
    int lb_act_bits    = 16;

    // ConvRot rotated INT8 (Q8_0) DiT metadata (read from ltx2.quant.scheme / convrot_block)
    int convrot_block  = 0;

    // Context-scoped TaylorSeer profile & last-run telemetry (zero process-global state)
    enum ltx2_taylor_profile     taylor_profile        = LTX2_TAYLOR_OFF;
    struct ltx2_taylor_telemetry last_taylor_telemetry = { 0, 0, 0, 1.0f };

    // TWO OF THESE FOUR DEFAULTS CHANGED IN TASK 7F. See task-7f-report.md.
    //
    // Task 7c ranked all four against the data and found every setting within
    // 3% of every other -- because that sweep ran on pre-7e code, where the
    // mis-assigned [dim,9] triples held EVERY configuration at the noise floor
    // (partial_corr 0.02-0.07). Re-run on post-7e code with the same real
    // caption, the same latent and the same harness, it discriminates cleanly.
    // partial_corr at t=0.50, and corr_xt at t=0.01 against an achievable
    // [-1.00, -0.75]:
    //
    //   configuration                      partial(0.50)   corr_xt(0.01)
    //   7c/7e default                          +0.598          -0.055
    //   rope = SPLIT_HALF only                 +0.639          -0.285
    //   a2v  = Q_SCALE_SHIFT only              +0.617          -0.236
    //   BOTH (shipped here)                    +0.649          -0.432
    //   ... one knob back off BOTH:
    //   rope = INTERLEAVED                     +0.617          -0.236
    //   a2v  = Q_SHIFT_SCALE                   +0.639          -0.285
    //   gate = AFTER_TO_OUT                    +0.216          +0.770
    //   qk_norm = PER_HEAD                     +0.572          +0.502
    //
    // The combination is a local optimum in all four directions, and `gate` and
    // `qk_norm` are confirmed at their existing values by a wide margin.
    int  gate_placement  = LTX2_GATE_BEFORE_TO_OUT;

    // Q_SCALE_SHIFT, not Q_SHIFT_SCALE. The weights say so independently of the
    // ranking above: the per-block [dim,5] a2v tables are ALL at PixArt init
    // scale (rms 0.013-0.099 across blocks 0/1/24/47, both streams -- untrained),
    // so the entire modulation comes from the adaLN linear output, whose four
    // slots measure (video, t=0.5):
    //
    //   c0 rms 6.12   c1 rms 1.07   c2 rms 11.07 (mean +8.43)   c3 rms 0.80
    //
    // Large, small, large, small -- alternating (scale, shift) pairs, i.e. slot
    // order (scale_q, shift_q, scale_kv, shift_kv). Reading c0/c2 as SHIFTS,
    // which the old default did, adds a constant vector ~10x the normalised
    // activation to every token, so the a2v query and key/value become
    // essentially token-independent -- measured: the block-0 a2v delta was 97%
    // input-independent. As SCALES they multiply, and token structure survives,
    // which is the only reading under which a module whose job is to move
    // information between the modalities can do it.
    int  a2v_slice_order = LTX2_A2V_Q_SCALE_SHIFT_THEN_KV;

    int  qk_norm_mode    = LTX2_QK_NORM_FULL_WIDTH;

    // SPLIT_HALF, and the checkpoint says so out loud: the DiT config carries
    // `"rope_type": "split"`. ltx2_config_parse warns if a future checkpoint
    // disagrees with this default.
    int  rope_pairing    = LTX2_ROPE_PAIR_SPLIT_HALF;
    bool use_flash_attn  = false;
    int  n_threads       = 4;

    // model level
    struct ggml_tensor * patchify_w = nullptr, * patchify_b = nullptr;
    struct ggml_tensor * audio_patchify_w = nullptr, * audio_patchify_b = nullptr;
    struct ggml_tensor * proj_out_w = nullptr, * proj_out_b = nullptr;
    struct ggml_tensor * audio_proj_out_w = nullptr, * audio_proj_out_b = nullptr;
    struct ggml_tensor * out_ss = nullptr;        // scale_shift_table       [4096, 2]
    struct ggml_tensor * audio_out_ss = nullptr;  // audio_scale_shift_table [2048, 2]
    struct ggml_tensor * keyframes_abs_pos = nullptr;

    ltx2_adaln ad_v, ad_a, ad_pv, ad_pa, ad_av_v_ss, ad_av_v_gate, ad_av_a_ss, ad_av_a_gate;

    // per block
    std::vector<struct ltx2_block_weights> blocks;
    std::vector<struct ggml_tensor *> t_ss, t_ass, t_pss, t_apss, t_a2v_v, t_a2v_a;

    // connectors
    struct ltx2_connector_weights conn_v = {}, conn_a = {};
    std::vector<struct ltx2_connector_block_weights> conn_v_blocks, conn_a_blocks;

    // text encoder. enc_cfg is the ltx2.encoder.* contract Task 7b carries
    // through; enc_w is what llama-ltx2-encoder.cpp runs the 48-block
    // Gemma stack off. enc_layers backs enc_w.layers.
    struct ltx2_encoder_config  enc_cfg = {};
    struct ltx2_encoder_weights enc_w   = {};
    std::vector<struct ltx2_encoder_layer_weights> enc_layers;
    std::string enc_path;
    int n_tensors_enc      = 0;
    int n_tensors_enc_used = 0;
    int enc_layer_scalar_mode = LTX2_ENC_LAYER_SCALAR_BLOCK_OUTPUT;
    int enc_variant           = LTX2_ENC_VARIANT_NONE;

    // Owned by llama-ltx2-encoder.cpp, released through
    // ltx2_encoder_release: [0] the cached llama_vocab, [1] the
    // ggml_context holding the last encode's outputs.
    void * enc_slot[2] = { nullptr, nullptr };

    // The conv video VAE, attached separately (it is its own GGUF and the
    // transformer does not need it). Owned here, freed in ltx2_free.
    struct ltx2_vae * vae = nullptr;

    // The audio decode chain (VAE + both BigVGAN generators), likewise its own
    // GGUF. Owned here, freed in ltx2_free.
    struct ltx2_audio_vae * avae = nullptr;

    // ---- compute backend ---------------------------------------------------
    //
    // The DiT forward used to hardcode ggml_backend_cpu_init(), which is why a
    // 40-step render cost ~3 h on this box while its GPU sat idle.
    // `backend_gpu` is null when there is no usable accelerator or the caller
    // asked for CPU; every path below then behaves exactly as it did before.
    //
    // The weights must live in a device buffer for this to be worth anything --
    // a scheduler that has to re-stage 15.7 GiB of Q4_K out of host memory on
    // every forward is slower than just staying on the CPU. So
    // ltx2_backend_prepare MIGRATES ctx_w once, at first use, and gpu_dit.bufs
    // holds it for the model's lifetime.
    //
    // `gpu_dit` owns the backends and the weight buffers; `backend_gpu` and
    // `backend_cpu` are non-owning aliases the forward paths below read.
    struct ltx2_gpu_state gpu_dit;
    ggml_backend_t        backend_gpu = nullptr;
    ggml_backend_t        backend_cpu = nullptr;

    // WHAT ADAPTER, IF ANY, IS BAKED INTO OR ATTACHED TO THESE WEIGHTS.
    std::string lora_path;
    float       lora_scale    = 0.0f;
    bool        lora_attached = false;
    struct ggml_context * lora_ctx = nullptr;                  // owns runtime LoRA A/B tensors
    std::vector<ggml_backend_buffer_t> lora_bufs;              // GPU buffers for lora_ctx when migrated

    // ── MSR: the reference slot embedding ───────────────────────────────────
    //
    // Carried, not merged. LiconStudio's Multiple-Subject-Reference adapter is
    // 480 ordinary LoRA pairs PLUS a small Fourier-MLP that turns one
    // reference's time offset into a slot embedding; there is no base weight to
    // add those five tensors to, so they are read out of the same GGUF and kept
    // here for the reference-token path to use.
    //
    // `msr` being non-null is what makes references available; an LTX-2.5
    // context loaded without this adapter refuses them rather than rendering a
    // clip that quietly ignored the pictures it was given.
    struct ltx2_msr_weights {
        struct ggml_context * ctx = nullptr;   // owns the five tensors below
        struct ggml_tensor *  frequencies = nullptr;   // [16]
        struct ggml_tensor *  net0_w = nullptr;        // [33, 256]
        struct ggml_tensor *  net0_b = nullptr;        // [256]
        struct ggml_tensor *  net2_w = nullptr;        // [256, 128]
        struct ggml_tensor *  net2_b = nullptr;        // [128]
        int   num_frequencies = 0;
        int   embedding_dim   = 0;
        bool  prepend         = true;   // reference_token_order
        std::string time_offsets;       // reference_slot_time_offsets
    };
    std::unique_ptr<ltx2_msr_weights> msr;

    // The Gemma tower's weights live in ctx_enc and migrate separately -- the
    // 26 GiB bf16 encoder is the single biggest host-RAM consumer of a render,
    // and it is used once per render, so it gets its own state and can fail to
    // the CPU without taking the DiT's device residency with it.
    struct ltx2_gpu_state gpu_enc;
    // Set when the encoder's weights were STREAMED to the device (ctx_enc is
    // no_alloc, there is no host copy). ltx2_encoder_release_device frees the
    // device buffers between the prompt encode and the decode; the next encode
    // streams them again from `enc_path`.
    bool enc_streamed = false;
};

// ---------------------------------------------------------------------------
// Backend selection
// ---------------------------------------------------------------------------
//
// The device pick, the chunked weight migration and the graph-leaf staging all
// moved to llama-ltx2-gpu.{h,cpp} when the encoder, the video VAE and the
// audio chain needed the same machinery. Behaviour here is unchanged.

// Idempotent. Returns true when m->backend_gpu is usable AFTER the call.
static bool ltx2_backend_prepare(struct ltx2_ctx * m) {
    if (!m) { return false; }
    const bool ok = ltx2_gpu_prepare(m->gpu_dit, m->ctx_w, m->n_threads, "dit", "DiT forward");
    m->backend_gpu = m->gpu_dit.gpu;
    m->backend_cpu = m->gpu_dit.cpu;
    if (ok && m->lora_ctx && m->lora_bufs.empty() && m->backend_gpu) {
        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(m->backend_gpu);
        size_t lbytes = 0;
        if (!ltx2_ctx_to_buft(m->lora_ctx, buft, m->lora_bufs, &lbytes)) {
            fprintf(stderr, "ltx2_backend_prepare: warning: failed to migrate runtime LoRA tensors to GPU\n");
        }
    }
    return ok;
}

bool ltx2_attach_video_vae(struct ltx2_ctx * ctx, const char * path) {
    if (!ctx) { return false; }
    struct ltx2_vae * v = ltx2_vae_load(path);
    if (!v) { return false; }
    if (ctx->vae) { ltx2_vae_free(ctx->vae); }
    ltx2_vae_set_n_threads(v, ctx->n_threads);
    ctx->vae = v;
    return true;
}

struct ltx2_vae * ltx2_video_vae_of(struct ltx2_ctx * ctx) { return ctx ? ctx->vae : nullptr; }

bool ltx2_attach_audio_vae(struct ltx2_ctx * ctx, const char * path) {
    if (!ctx) { return false; }
    struct ltx2_audio_vae * a = ltx2_audio_load(path);
    if (!a) { return false; }
    if (ctx->avae) { ltx2_audio_free(ctx->avae); }
    ltx2_audio_set_n_threads(a, ctx->n_threads);
    ctx->avae = a;
    return true;
}

struct ltx2_audio_vae * ltx2_audio_vae_of(struct ltx2_ctx * ctx) { return ctx ? ctx->avae : nullptr; }

bool ltx2_decode_audio(struct ltx2_ctx * ctx, struct ggml_tensor * latent,
                       float ** pcm, int * n_samples, int * sample_rate) {
    if (!ctx || !ctx->avae) {
        fprintf(stderr, "ltx2_decode_audio: no audio VAE attached -- call ltx2_attach_audio_vae "
                        "with the audio GGUF first\n");
        return false;
    }
    if (!pcm || !n_samples || !sample_rate) {
        fprintf(stderr, "ltx2_decode_audio: pcm, n_samples and sample_rate are all required\n");
        return false;
    }
    struct llama_audio * au = nullptr;
    if (!ltx2_audio_decode(ctx->avae, latent, &au)) { return false; }
    // The contract hands back a raw buffer, so the wrapper takes ownership of
    // the samples and frees only the header.
    *pcm         = au->samples;
    *n_samples   = au->n_frames * au->n_channels;   // INTERLEAVED, not frames
    *sample_rate = au->sample_rate;
    au->samples = nullptr;
    ltx2_free_audio(au);
    return true;
}

bool ltx2_decode_video(struct ltx2_ctx * ctx, struct ggml_tensor * latent,
                       struct llama_video ** out) {
    if (!ctx || !ctx->vae) {
        fprintf(stderr, "ltx2_decode_video: no video VAE attached -- call "
                        "ltx2_attach_video_vae with the conv VAE GGUF first\n");
        return false;
    }
    return ltx2_vae_decode_video(ctx->vae, latent, out);
}

const struct ltx2_config * ltx2_config_of(const struct ltx2_ctx * ctx) { return ctx ? &ctx->cfg : nullptr; }
const struct ltx2_scheduler_config * ltx2_scheduler_config_of(const struct ltx2_ctx * ctx) {
    return ctx ? &ctx->sched : nullptr;
}
int ltx2_n_tensors(const struct ltx2_ctx * ctx)      { return ctx ? ctx->n_tensors      : 0; }
int ltx2_n_tensors_used(const struct ltx2_ctx * ctx) { return ctx ? ctx->n_tensors_used : 0; }

// -- LoRA merge-on-load ----------------------------------------------------
//
// See the contract in llama-ltx2.h.

int ltx2_n_weight_tensors(const struct ltx2_ctx * ctx) {
    if (!ctx || !ctx->ctx_w) { return 0; }
    int n = 0;
    for (struct ggml_tensor * t = ggml_get_first_tensor(ctx->ctx_w); t;
         t = ggml_get_next_tensor(ctx->ctx_w, t)) {
        n++;
    }
    return n;
}

void ltx2_get_weight_tensors(const struct ltx2_ctx * ctx,
                             const char ** names, struct ggml_tensor ** tensors) {
    if (!ctx || !ctx->ctx_w || !names || !tensors) { return; }
    int i = 0;
    for (struct ggml_tensor * t = ggml_get_first_tensor(ctx->ctx_w); t;
         t = ggml_get_next_tensor(ctx->ctx_w, t)) {
        names[i]   = ggml_get_name(t);
        tensors[i] = t;
        i++;
    }
}

const char * ltx2_lora_path_of(const struct ltx2_ctx * ctx) {
    return ctx ? ctx->lora_path.c_str() : "";
}

float ltx2_lora_scale_of(const struct ltx2_ctx * ctx) {
    return ctx ? ctx->lora_scale : 0.0f;
}

// ── MSR: reading the reference slot embedding out of the adapter ───────────
//
// The five msr.* tensors ride in the same GGUF as the 480 LoRA pairs.
// llama_lora_load ignores them (extract_base_name returns empty for a
// name with no .lora_a/.lora_b), and the merge's pair-count guard does not
// count them, so they arrive here untouched and are read separately.
//
// ALL FIVE OR NONE. A slot embedding missing a layer is a forward pass that
// cannot run; the converter already refuses to write a partial one, and this
// refuses to load one, because a file can be truncated after conversion.
bool ltx2_lora_declares_msr(const char * path) {
    if (!path || !path[0]) { return false; }
    struct gguf_init_params ip = { /*no_alloc =*/ true, /*ctx =*/ nullptr };
    struct gguf_context * g = gguf_init_from_file(path, ip);
    if (!g) { return false; }
    const int k = gguf_find_key(g, "lora.msr");
    const bool msr = k >= 0 && gguf_get_kv_type(g, k) == GGUF_TYPE_BOOL && gguf_get_val_bool(g, k);
    gguf_free(g);
    return msr;
}

bool ltx2_msr_load(struct ltx2_ctx * ctx, const char * lora_path) {
    if (!ctx || !lora_path || !lora_path[0]) { return false; }

    // METADATA FIRST, THEN ONLY THE FIVE msr.* TENSORS. This used to open the
    // file with no_alloc = false, which reads EVERY tensor into host memory.
    // On an adapter that is 1.3 GB of waste; on a pre-merged MSR DiT (the
    // 32 GB ltx2-22b-distilled-msr-f16.gguf) it OOM-killed the server on a
    // 60 GB host the moment the model loaded without a sidecar LoRA
    // (2026-09-29). The slot embedding is a few KB.
    struct ggml_context * meta = nullptr;
    struct gguf_init_params ip = { /*no_alloc =*/ true, /*ctx =*/ &meta };
    struct gguf_context * g = gguf_init_from_file(lora_path, ip);
    if (!g) {
        fprintf(stderr, "ltx2_msr_load: could not open '%s'\n", lora_path);
        return false;
    }

    const int msr_key = gguf_find_key(g, "lora.msr");
    if (msr_key < 0 || !gguf_get_val_bool(g, msr_key)) {
        // Not an MSR adapter. Not an error: most LoRAs are not.
        gguf_free(g);
        if (meta) { ggml_free(meta); }
        return false;
    }

    static const char * const k_msr_names[5] = {
        "msr.reference_slot_embedding.frequencies",
        "msr.reference_slot_embedding.net.0.weight",
        "msr.reference_slot_embedding.net.0.bias",
        "msr.reference_slot_embedding.net.2.weight",
        "msr.reference_slot_embedding.net.2.bias",
    };
    struct ggml_context * data = nullptr;
    {
        size_t need = 0;
        for (const char * nm : k_msr_names) {
            const struct ggml_tensor * tm = meta ? ggml_get_tensor(meta, nm) : nullptr;
            if (tm) { need += ggml_nbytes(tm) + GGML_MEM_ALIGN; }
        }
        struct ggml_init_params cp = { 5 * ggml_tensor_overhead() + need + GGML_MEM_ALIGN, nullptr, false };
        data = ggml_init(cp);
        FILE * f = data ? fopen(lora_path, "rb") : nullptr;
        for (const char * nm : k_msr_names) {
            const struct ggml_tensor * tm = meta ? ggml_get_tensor(meta, nm) : nullptr;
            const int64_t tid = gguf_find_tensor(g, nm);
            if (!f || !tm || tid < 0) { continue; }   // a missing one is refused below
            struct ggml_tensor * t = ggml_dup_tensor(data, tm);
            ggml_set_name(t, nm);
            const size_t off = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, tid);
            if (fseek(f, (long) off, SEEK_SET) != 0 ||
                fread(t->data, 1, ggml_nbytes(t), f) != ggml_nbytes(t)) {
                fprintf(stderr, "ltx2_msr_load: short read of '%s' from '%s'\n", nm, lora_path);
                fclose(f);
                gguf_free(g);
                ggml_free(meta);
                ggml_free(data);
                return false;
            }
        }
        if (f) { fclose(f); }
    }
    ggml_free(meta);
    if (!data) {
        gguf_free(g);
        return false;
    }

    auto get = [&](const char * name) -> struct ggml_tensor * {
        return ggml_get_tensor(data, name);
    };
    auto msr = std::make_unique<ltx2_ctx::ltx2_msr_weights>();
    msr->frequencies = get("msr.reference_slot_embedding.frequencies");
    msr->net0_w      = get("msr.reference_slot_embedding.net.0.weight");
    msr->net0_b      = get("msr.reference_slot_embedding.net.0.bias");
    msr->net2_w      = get("msr.reference_slot_embedding.net.2.weight");
    msr->net2_b      = get("msr.reference_slot_embedding.net.2.bias");
    if (!msr->frequencies || !msr->net0_w || !msr->net0_b || !msr->net2_w || !msr->net2_b) {
        fprintf(stderr, "ltx2_msr_load: '%s' claims lora.msr but is missing part of the "
                        "reference slot embedding; refusing rather than loading a forward "
                        "pass that cannot run\n", lora_path);
        gguf_free(g);
        ggml_free(data);
        return false;
    }

    // THE TRAINED VALUES, NOT ASSUMED ONES. The adapter states its own shape in
    // metadata and the converter carries it across; reading it here means a
    // differently-configured MSR adapter works or is refused, rather than being
    // run through the wrong arithmetic.
    auto str_kv = [&](const char * k, const char * fallback) -> std::string {
        const int i = gguf_find_key(g, k);
        return i < 0 ? std::string(fallback) : std::string(gguf_get_val_str(g, i));
    };
    msr->num_frequencies = atoi(str_kv("lora.reference_slot_embedding_num_frequencies", "0").c_str());
    msr->embedding_dim   = atoi(str_kv("lora.reference_slot_embedding_dim", "0").c_str());
    msr->prepend         = str_kv("lora.reference_token_order", "prepend") == "prepend";
    msr->time_offsets    = str_kv("lora.reference_slot_time_offsets", "");

    const std::string kind = str_kv("lora.reference_slot_embedding_type", "fourier_mlp");
    if (kind != "fourier_mlp") {
        fprintf(stderr, "ltx2_msr_load: '%s' uses slot embedding type '%s'; this build "
                        "implements 'fourier_mlp' only, and running it through the wrong "
                        "arithmetic would produce plausible video rather than an error\n",
                lora_path, kind.c_str());
        gguf_free(g);
        ggml_free(data);
        return false;
    }

    // The declared shape must match the tensors, or one of the two is lying.
    const int64_t expect_in = 2 * (int64_t) msr->num_frequencies + 1;   // sin, cos, raw
    if (msr->num_frequencies != (int) msr->frequencies->ne[0] ||
        expect_in != msr->net0_w->ne[0] ||
        msr->embedding_dim != (int) msr->net2_w->ne[1]) {
        fprintf(stderr, "ltx2_msr_load: '%s' declares %d frequencies and dim %d, but its "
                        "tensors are frequencies[%lld], net.0.weight[%lld, %lld], "
                        "net.2.weight[%lld, %lld]\n",
                lora_path, msr->num_frequencies, msr->embedding_dim,
                (long long) msr->frequencies->ne[0],
                (long long) msr->net0_w->ne[0], (long long) msr->net0_w->ne[1],
                (long long) msr->net2_w->ne[0], (long long) msr->net2_w->ne[1]);
        gguf_free(g);
        ggml_free(data);
        return false;
    }

    msr->ctx = data;      // the tensors point into it; freed with the context
    ctx->msr = std::move(msr);
    gguf_free(g);
    fprintf(stderr, "ltx2_msr_load: reference slot embedding loaded from '%s' "
                    "(%d frequencies, dim %d, %s)\n",
            lora_path, ctx->msr->num_frequencies, ctx->msr->embedding_dim,
            ctx->msr->prepend ? "prepended" : "appended");
    return true;
}

// The slot embedding for reference `slot_index` (ZERO-based), written into
// `out` which must hold `embedding_dim` floats.
//
// EVERY CONSTANT HERE IS THE PLUGIN'S, not a guess: see
// ComfyUI-LTX2.5-MSR/nodes.py:_slot_embedding.
//
//   slot_id  = slot_index + 1                 ONE-based, unlike the offset
//   scaled   = slot_id / 16.0                 a plugin constant that HAPPENS to
//                                             equal num_frequencies; they are
//                                             not the same number
//   features = [scaled, sin(scaled*f), cos(scaled*f)]      1 + 16 + 16 = 33
//   hidden   = silu(features @ net0 + b0)                  256
//   out      = hidden @ net2 + b2                          128
//
// SiLU, not GELU. Getting any of these wrong renders plausible video rather
// than failing, which is why they are spelled out.
// Read n f32 elements of t into out WITHOUT assuming host residency.
// The MSR tensors live in ctx_w (or a private sidecar context); after the DiT
// migrates to a compute backend, the data pointer on a device-resident tensor
// is not a host pointer. ggml_backend_tensor_get handles both.
static int ltx2_tensor_get_f32(const struct ltx2_ctx * ctx, const struct ggml_tensor * t, float * out, int64_t n) {
    if (!ctx || !t || !out) { return -1; }
    const int64_t n_elem = (int64_t) ggml_nelements(t);
    if (n != n_elem) { return -1; }
    if (t->type != GGML_TYPE_F32) { return -1; }
    std::vector<uint8_t> tmp(ggml_nbytes(t));
    if (t->buffer) {
        ggml_backend_tensor_get(t, tmp.data(), 0, ggml_nbytes(t));
    } else if (t->data) {
        // HOST-RESIDENT WITHOUT A BACKEND BUFFER: the runtime-merge sidecar
        // context loads MSR tensors with gguf_init_from_file(no_alloc=false)
        // into a plain ggml_context, which never gets a buffer assignment.
        // ggml_backend_tensor_get asserts on t->buffer == NULL, which killed
        // the server mid-render. The data pointer here is a valid host pointer
        // owned by that context, so read it directly.
        memcpy(tmp.data(), t->data, ggml_nbytes(t));
    } else {
        return -1;
    }
    memcpy(out, tmp.data(), ggml_nbytes(t));
    return 0;
}


bool ltx2_msr_slot_embedding(const struct ltx2_ctx * ctx, int slot_index, float * out) {
    if (!ltx2_msr_available(ctx) || slot_index < 0 || !out) { return false; }
    const auto & m = *ctx->msr;

    // THE DATA POINTER IS NOT GUARANTEED HOST-RESIDENT. The sidecar path loads
    // its five tensors with no_alloc=false into a private ggml context; the
    // embedded path points them INTO ctx_w, whose weights migrate onto a
    // compute backend before the first generation -- at which point ->data is
    // a device pointer and a raw host dereference is a segfault, not a wrong
    // answer. Read every tensor through the backend bridge, which is a no-op
    // when the bytes are already in host memory.
    const int nf = m.num_frequencies;
    if (nf <= 0 || nf > 48) { return false; }
    std::vector<float> freq_h((size_t) nf);
    if (ltx2_tensor_get_f32(ctx, m.frequencies, freq_h.data(), nf) != 0) { return false; }
    const float scaled = (float) (slot_index + 1) / 16.0f;

    std::vector<float> feat((size_t) (2 * nf + 1));
    feat[0] = scaled;
    const float * freq = freq_h.data();
    for (int i = 0; i < nf; i++) {
        const float phase = scaled * freq[i];
        feat[(size_t) 1 + i]           = sinf(phase);
        feat[(size_t) 1 + nf + i]      = cosf(phase);
    }

    const int64_t in_dim  = m.net0_w->ne[0];
    const int64_t hid_dim = m.net0_w->ne[1];
    if ((int64_t) feat.size() != in_dim) { return false; }

    // net0_w, net0_b, net2_w and net2_b: same backend-bridge rule as the
    // frequencies above. They are read one at a time, bounded by their own
    // declared shapes, which the loader validated.
    std::vector<float> w0_h((size_t)(in_dim * hid_dim));
    std::vector<float> b0_h((size_t) hid_dim);
    if (ltx2_tensor_get_f32(ctx, m.net0_w, w0_h.data(), in_dim * hid_dim) != 0 ||
        ltx2_tensor_get_f32(ctx, m.net0_b, b0_h.data(), hid_dim) != 0) { return false; }
    const float * w0 = w0_h.data();
    const float * b0 = b0_h.data();
    std::vector<float> hidden((size_t) hid_dim);
    for (int64_t h = 0; h < hid_dim; h++) {
        float acc = b0[h];
        for (int64_t i = 0; i < in_dim; i++) {
            acc += feat[(size_t) i] * w0[(size_t) h * in_dim + i];
        }
        // SiLU: x * sigmoid(x).
        hidden[(size_t) h] = acc / (1.0f + expf(-acc));
    }

    const int64_t out_dim = m.net2_w->ne[1];
    std::vector<float> w2_h((size_t)(out_dim * hid_dim));
    std::vector<float> b2_h((size_t) out_dim);
    if (ltx2_tensor_get_f32(ctx, m.net2_w, w2_h.data(), out_dim * hid_dim) != 0 ||
        ltx2_tensor_get_f32(ctx, m.net2_b, b2_h.data(), out_dim) != 0) { return false; }
    const float * w2 = w2_h.data();
    const float * b2 = b2_h.data();
    for (int64_t o = 0; o < out_dim; o++) {
        float acc = b2[o];
        for (int64_t h = 0; h < hid_dim; h++) {
            acc += hidden[(size_t) h] * w2[(size_t) o * hid_dim + h];
        }
        out[o] = acc;
    }
    return true;
}

int ltx2_msr_embedding_dim(const struct ltx2_ctx * ctx) {
    return ltx2_msr_available(ctx) ? ctx->msr->embedding_dim : 0;
}

bool ltx2_msr_available(const struct ltx2_ctx * ctx) {
    // msr->ctx is the SIDECAR-file owner (ltx2_msr_load path); the embedded
    // pre-merged checkpoint owns its five tensors through ctx_w instead, so
    // msr->ctx is null there and the availability test must not depend on it.
    return ctx && ctx->msr;
}

bool ltx2_is_littlebit(const struct ltx2_ctx * ctx) {
    return ctx && ctx->lb_n_linears > 0;
}
int ltx2_littlebit_n_linears(const struct ltx2_ctx * ctx) {
    return ctx ? ctx->lb_n_linears : 0;
}
int ltx2_littlebit_act_bits(const struct ltx2_ctx * ctx) {
    return ctx ? ctx->lb_act_bits : 16;
}
const struct ltx2_block_weights * ltx2_blocks_of(const struct ltx2_ctx * ctx, int * n_blocks) {
    if (n_blocks) { *n_blocks = ctx ? (int) ctx->blocks.size() : 0; }
    return (ctx && !ctx->blocks.empty()) ? ctx->blocks.data() : nullptr;
}
struct ggml_context * ltx2_dit_weight_ctx(struct ltx2_ctx * ctx) { return ctx ? ctx->ctx_w : nullptr; }
struct gguf_context * ltx2_dit_gguf(struct ltx2_ctx * ctx) { return ctx ? ctx->gguf : nullptr; }
bool ltx2_lora_is_attached(const struct ltx2_ctx * ctx) {
    return ctx && ctx->lora_attached;
}

static void ltx2_clear_lora_slots(struct ltx2_ctx * ctx) {
    if (!ctx) { return; }
    auto clear_attn = [](struct ltx2_attn_weights & a) {
        a.to_q_lora = {}; a.to_k_lora = {}; a.to_v_lora = {}; a.to_out_lora = {};
    };
    for (auto & b : ctx->blocks) {
        clear_attn(b.attn1);
        clear_attn(b.attn2);
        clear_attn(b.audio_attn1);
        clear_attn(b.audio_attn2);
        clear_attn(b.audio_to_video_attn);
        clear_attn(b.video_to_audio_attn);
        b.ff.in_lora = {}; b.ff.out_lora = {};
        b.audio_ff.in_lora = {}; b.audio_ff.out_lora = {};
    }
    for (auto & b : ctx->conn_v_blocks) {
        clear_attn(b.attn1);
        b.ff_in_lora = {}; b.ff_out_lora = {};
    }
    for (auto & b : ctx->conn_a_blocks) {
        clear_attn(b.attn1);
        b.ff_in_lora = {}; b.ff_out_lora = {};
    }
}

void ltx2_lora_detach(struct ltx2_ctx * ctx) {
    if (!ctx) { return; }
    ltx2_clear_lora_slots(ctx);
    for (auto buf : ctx->lora_bufs) {
        if (buf) { ggml_backend_buffer_free(buf); }
    }
    ctx->lora_bufs.clear();
    if (ctx->lora_ctx) {
        ggml_free(ctx->lora_ctx);
        ctx->lora_ctx = nullptr;
    }
    if (ctx->lora_attached) {
        ctx->lora_path.clear();
        ctx->lora_scale    = 0.0f;
        ctx->lora_attached = false;
    }
}

bool ltx2_lora_attach(struct ltx2_ctx * ctx, const char * lora_path, float scale) {
    if (!ctx || !lora_path || !lora_path[0]) { return false; }
    if (!ctx->lora_path.empty() && !ctx->lora_attached) {
        fprintf(stderr, "ltx2_lora_attach: '%s' is already merged into this context; reload to switch adapters\n",
                ctx->lora_path.c_str());
        return false;
    }
    // Detach any previously attached runtime LoRA cleanly before attaching the new one.
    if (ctx->lora_attached) {
        ltx2_lora_detach(ctx);
    }

    struct llama_lora_ctx * lora = llama_lora_load(lora_path);
    if (!lora) {
        fprintf(stderr, "ltx2_lora_attach: failed to load LoRA from '%s'\n", lora_path);
        return false;
    }
    const int n_pairs  = llama_lora_get_num_pairs(lora);
    const int n_halves = llama_lora_count_halves_in_file(lora_path);
    if (n_pairs <= 0 || n_halves != 2 * n_pairs) {
        fprintf(stderr, "ltx2_lora_attach: '%s' holds %d LoRA tensors (%d complete pairs); refusing malformed adapter\n",
                lora_path, n_halves, n_pairs);
        llama_lora_free(lora);
        return false;
    }

    struct slot_info {
        struct ltx2_lora_delta * delta;
        int64_t d_in;
        int64_t d_out;
    };
    std::unordered_map<std::string, slot_info> slots;
    auto reg_lin = [&](const std::string & base, struct ggml_tensor * w, const struct ltx2_lb_weight & lb,
                       struct ltx2_lora_delta * d) {
        const int64_t di = w ? w->ne[0] : lb.d_in;
        const int64_t do_ = w ? w->ne[1] : lb.d_out;
        slots[base]             = { d, di, do_ };
        slots[base + ".weight"] = { d, di, do_ };
    };
    auto reg_attn = [&](const std::string & p, struct ltx2_attn_weights & a) {
        reg_lin(p + ".to_q",     a.to_q,   a.to_q_lb,   &a.to_q_lora);
        reg_lin(p + ".to_k",     a.to_k,   a.to_k_lb,   &a.to_k_lora);
        reg_lin(p + ".to_v",     a.to_v,   a.to_v_lb,   &a.to_v_lora);
        reg_lin(p + ".to_out.0", a.to_out, a.to_out_lb, &a.to_out_lora);
    };
    for (size_t i = 0; i < ctx->blocks.size(); i++) {
        const std::string p = "transformer_blocks." + std::to_string(i);
        auto & b = ctx->blocks[i];
        reg_attn(p + ".attn1",               b.attn1);
        reg_attn(p + ".attn2",               b.attn2);
        reg_attn(p + ".audio_attn1",         b.audio_attn1);
        reg_attn(p + ".audio_attn2",         b.audio_attn2);
        reg_attn(p + ".audio_to_video_attn", b.audio_to_video_attn);
        reg_attn(p + ".video_to_audio_attn", b.video_to_audio_attn);
        reg_lin(p + ".ff.net.0.proj",       b.ff.in,       b.ff.in_lb,       &b.ff.in_lora);
        reg_lin(p + ".ff.net.2",            b.ff.out,      b.ff.out_lb,      &b.ff.out_lora);
        reg_lin(p + ".audio_ff.net.0.proj", b.audio_ff.in, b.audio_ff.in_lb, &b.audio_ff.in_lora);
        reg_lin(p + ".audio_ff.net.2",      b.audio_ff.out, b.audio_ff.out_lb, &b.audio_ff.out_lora);
    }
    auto reg_conn = [&](const std::string & pre, std::vector<struct ltx2_connector_block_weights> & bl) {
        for (size_t i = 0; i < bl.size(); i++) {
            const std::string p = pre + ".transformer_1d_blocks." + std::to_string(i);
            reg_attn(p + ".attn1", bl[i].attn1);
            reg_lin(p + ".ff.net.0.proj", bl[i].ff_in,  bl[i].ff_in_lb,  &bl[i].ff_in_lora);
            reg_lin(p + ".ff.net.2",      bl[i].ff_out, bl[i].ff_out_lb, &bl[i].ff_out_lora);
        }
    };
    reg_conn("video_embeddings_connector", ctx->conn_v_blocks);
    reg_conn("audio_embeddings_connector", ctx->conn_a_blocks);

    // Pre-validate every pair and size the owned context.
    struct matched_pair {
        slot_info slot;
        struct ggml_tensor * a;
        struct ggml_tensor * b;
        std::string name;
    };
    std::vector<matched_pair> matched;
    matched.reserve((size_t) n_pairs);
    size_t data_bytes = 0;
    for (int i = 0; i < n_pairs; i++) {
        const char * raw = llama_lora_get_pair_name(lora, i);
        struct ggml_tensor * ta = llama_lora_get_tensor_a(lora, i);
        struct ggml_tensor * tb = llama_lora_get_tensor_b(lora, i);
        if (!raw || !ta || !tb) { continue; }
        std::string nm = raw;
        if (nm.rfind("diffusion_model.", 0) == 0) { nm = nm.substr(16); }
        else if (nm.rfind("diffusion.", 0) == 0)  { nm = nm.substr(10); }
        else if (nm.rfind("transformer.", 0) == 0){ nm = nm.substr(12); }
        auto it = slots.find(nm);
        if (it == slots.end()) {
            fprintf(stderr, "ltx2_lora_attach: unmatched adapter pair '%s'\n", raw);
            continue;
        }
        if (ta->ne[1] != tb->ne[0] || ta->ne[0] != it->second.d_in || tb->ne[1] != it->second.d_out) {
            fprintf(stderr, "ltx2_lora_attach: shape mismatch on '%s': A=[%lld,%lld] B=[%lld,%lld] vs [%lld,%lld]\n",
                    raw, (long long) ta->ne[0], (long long) ta->ne[1],
                    (long long) tb->ne[0], (long long) tb->ne[1],
                    (long long) it->second.d_in, (long long) it->second.d_out);
            continue;
        }
        data_bytes += (size_t) ggml_nelements(ta) * sizeof(float) + 256;
        data_bytes += (size_t) ggml_nelements(tb) * sizeof(float) + 256;
        matched.push_back({ it->second, ta, tb, nm });
    }

    if ((int) matched.size() != n_pairs) {
        fprintf(stderr, "ltx2_lora_attach: INCOMPLETE (%zu of %d pairs matched an LTX-2.5 linear); refusing\n",
                matched.size(), n_pairs);
        llama_lora_free(lora);
        return false;
    }

    const int   rank  = llama_lora_get_rank(lora);
    const float alpha = llama_lora_get_alpha(lora);
    const float eff   = (rank > 0 ? (alpha / (float) rank) : 1.0f) * scale;

    const size_t ctx_bytes = data_bytes + (size_t) (2 * n_pairs + 16) * (ggml_tensor_overhead() + 64);
    struct ggml_init_params gp = { ctx_bytes, nullptr, /*no_alloc=*/ false };
    ctx->lora_ctx = ggml_init(gp);
    if (!ctx->lora_ctx) {
        fprintf(stderr, "ltx2_lora_attach: ggml_init(%zu bytes) failed\n", ctx_bytes);
        llama_lora_free(lora);
        return false;
    }

    auto copy_to_f32 = [](struct ggml_context * dst_ctx, const struct ggml_tensor * src, const std::string & name) {
        struct ggml_tensor * t = ggml_new_tensor_2d(dst_ctx, GGML_TYPE_F32, src->ne[0], src->ne[1]);
        ggml_set_name(t, name.c_str());
        float * out = (float *) t->data;
        const int64_t n = ggml_nelements(src);
        if (src->type == GGML_TYPE_F32) {
            memcpy(out, src->data, (size_t) n * sizeof(float));
        } else if (src->type == GGML_TYPE_F16) {
            const ggml_fp16_t * in = (const ggml_fp16_t *) src->data;
            for (int64_t j = 0; j < n; j++) { out[j] = ggml_fp16_to_fp32(in[j]); }
        } else if (src->type == GGML_TYPE_BF16) {
            const ggml_bf16_t * in = (const ggml_bf16_t *) src->data;
            for (int64_t j = 0; j < n; j++) { out[j] = ggml_bf16_to_fp32(in[j]); }
        } else {
            memset(out, 0, (size_t) n * sizeof(float));
        }
        return t;
    };

    for (const auto & mp : matched) {
        struct ggml_tensor * a = copy_to_f32(ctx->lora_ctx, mp.a, mp.name + ".lora_a");
        struct ggml_tensor * b = copy_to_f32(ctx->lora_ctx, mp.b, mp.name + ".lora_b");
        mp.slot.delta->a     = a;
        mp.slot.delta->b     = b;
        mp.slot.delta->scale = eff;
    }
    llama_lora_free(lora);

    // If the DiT weights are already on GPU, migrate the attached LoRA tensors onto the same device.
    if (ctx->backend_gpu) {
        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(ctx->backend_gpu);
        size_t lbytes = 0;
        if (!ltx2_ctx_to_buft(ctx->lora_ctx, buft, ctx->lora_bufs, &lbytes)) {
            fprintf(stderr, "ltx2_lora_attach: failed to migrate LoRA tensors to GPU; detaching\n");
            ltx2_lora_detach(ctx);
            return false;
        }
    }

    ctx->lora_path     = lora_path;
    ctx->lora_scale    = scale;
    ctx->lora_attached = true;
    fprintf(stderr, "ltx2_lora_attach: attached %zu pairs (rank %d, alpha %.1f, scale %.2f, eff %.4f) from '%s'%s\n",
            matched.size(), rank, alpha, scale, eff, lora_path,
            ctx->lb_n_linears > 0 ? " onto LittleBit DiT" : "");
    return true;
}

bool ltx2_lora_merge(struct ltx2_ctx * ctx, const char * lora_path, float scale) {
    if (!ctx || !lora_path || !lora_path[0]) { return false; }

    // LittleBit 1-bit factored weights cannot be merged in place without destroying
    // the packed 1-bit representation; transparently attach at runtime instead.
    if (ctx->lb_n_linears > 0) {
        return ltx2_lora_attach(ctx, lora_path, scale);
    }

    // THE ORDERING CONSTRAINT, ENFORCED RATHER THAN DOCUMENTED. Once
    // ltx2_backend_prepare has migrated ctx_w, every weight tensor's ->data
    // points into a device buffer that the merge below would write through
    // ggml_backend_tensor_set -- which would actually work, but only by
    // accident of the current backend, and a stage that had fallen back to the
    // CPU would silently diverge from one that had not. Merging is a load-time
    // operation; refuse it after the load is over.
    if (ctx->gpu_dit.tried) {
        fprintf(stderr, "ltx2_lora_merge: the DiT weights have already been placed on a "
                        "compute backend; a LoRA must be merged before the first "
                        "generation. Reload the model with the adapter instead.\n");
        return false;
    }
    if (!ctx->lora_path.empty()) {
        // Merges do not compose in a way anyone asked for: the second adapter
        // would be applied on top of the first, and neither can be removed.
        fprintf(stderr, "ltx2_lora_merge: '%s' is already merged into this context. "
                        "Merged weights cannot be un-merged; reload the model to "
                        "change adapters.\n", ctx->lora_path.c_str());
        return false;
    }

    struct llama_lora_ctx * lora = llama_lora_load(lora_path);
    if (!lora) {
        fprintf(stderr, "ltx2_lora_merge: failed to load LoRA from '%s'\n", lora_path);
        return false;
    }

    const int n_pairs = llama_lora_get_num_pairs(lora);

    // EVERY LoRA TENSOR IN THE FILE MUST HAVE FOUND ITS PARTNER. The loader
    // pairs `.lora_a` / `.lora_b` by base name and DROPS an unpaired half with
    // a warning, so a file with one corrupted or renamed tensor loads as a
    // smaller adapter and then merges "N of N" cleanly. The contract run hit
    // this: a stub with one half renamed reported "applied 383 of 383" and was
    // accepted. Count what the file holds and refuse on any mismatch; a merge
    // is irreversible and this is the last point at which refusing is cheap.
    {
        const int n_halves = llama_lora_count_halves_in_file(lora_path);
        if (n_halves != 2 * n_pairs) {
            fprintf(stderr, "ltx2_lora_merge: '%s' holds %d LoRA tensors but only %d complete "
                            "pairs were loaded; an adapter with an unpaired tensor is not the "
                            "adapter that was converted, refusing to merge it\n",
                    lora_path, n_halves, n_pairs);
            llama_lora_free(lora);
            return false;
        }
    }
    const int n_w     = ltx2_n_weight_tensors(ctx);
    if (n_pairs <= 0 || n_w <= 0) {
        fprintf(stderr, "ltx2_lora_merge: nothing to merge (%d adapter pairs, %d model "
                        "tensors)\n", n_pairs, n_w);
        llama_lora_free(lora);
        return false;
    }

    std::vector<const char *> names((size_t) n_w);
    std::vector<struct ggml_tensor *> tensors((size_t) n_w);
    ltx2_get_weight_tensors(ctx, names.data(), tensors.data());

    const int applied = llama_lora_apply(lora, names.data(), tensors.data(), n_w, scale);
    const int rank    = llama_lora_get_rank(lora);
    const float alpha = llama_lora_get_alpha(lora);
    llama_lora_free(lora);

    fprintf(stderr, "ltx2_lora_merge: applied %d of %d weight pairs (rank %d, alpha %.1f, "
                    "scale %.2f) from '%s'\n",
            applied, n_pairs, rank, alpha, scale, lora_path);

    if (applied != n_pairs) {
        // A PARTIAL MERGE IS A FAILED LOAD. The pairs that did apply are
        // already folded into the weights, so there is no clean model left to
        // fall back to -- and an adapter that half-applies renders plausible
        // video rather than failing, which is the expensive kind of wrong.
        fprintf(stderr, "ltx2_lora_merge: INCOMPLETE (%d of %d pairs matched an LTX-2.5 "
                        "tensor). The weights are now partially adapted and this context "
                        "must be discarded. Convert the adapter with "
                        "scripts/convert-lora.py --arch ltx25 against THIS checkpoint.\n",
                applied, n_pairs);
        return false;
    }

    ctx->lora_path  = lora_path;
    ctx->lora_scale = scale;
    return true;
}



const struct ltx2_encoder_config * ltx2_encoder_config_of(const struct ltx2_ctx * ctx) {
    return ctx ? &ctx->enc_cfg : nullptr;
}
int ltx2_n_encoder_tensors(const struct ltx2_ctx * ctx)      { return ctx ? ctx->n_tensors_enc      : 0; }
int ltx2_n_encoder_tensors_used(const struct ltx2_ctx * ctx) { return ctx ? ctx->n_tensors_enc_used : 0; }

const struct ltx2_encoder_weights * ltx2_encoder_weights_of(const struct ltx2_ctx * ctx) {
    if (!ctx || !ctx->enc_w.embed_tokens) { return nullptr; }
    return &ctx->enc_w;
}

int          ltx2_n_threads_of    (const struct ltx2_ctx * ctx) { return ctx ? ctx->n_threads : 0; }
const char * ltx2_encoder_path_of (const struct ltx2_ctx * ctx) {
    return (ctx && !ctx->enc_path.empty()) ? ctx->enc_path.c_str() : nullptr;
}
struct ggml_context * ltx2_encoder_weight_ctx(struct ltx2_ctx * ctx) {
    return ctx ? ctx->ctx_enc : nullptr;
}

struct ltx2_gpu_state * ltx2_encoder_gpu_state(struct ltx2_ctx * ctx) {
    return ctx ? &ctx->gpu_enc : nullptr;
}

bool ltx2_encoder_was_streamed(const struct ltx2_ctx * ctx) {
    return ctx && ctx->enc_streamed;
}

struct gguf_context * ltx2_encoder_gguf(struct ltx2_ctx * ctx) {
    return ctx ? ctx->gguf_enc : nullptr;
}

size_t ltx2_encoder_release_device(struct ltx2_ctx * ctx) {
    if (!ctx || !ctx->gpu_enc.gpu) { return 0; }
    // ONLY A STREAMED ENCODER CAN BE RELEASED. Its ctx_enc is no_alloc: the
    // tensors own no host bytes, so freeing the device buffers loses nothing
    // and the file streams them back. A host-migrated encoder's tensors were
    // MOVED into the device buffers; freeing those would leave the tensors
    // pointing at nothing, with no copy to rebuild from.
    if (!ctx->enc_streamed) { return 0; }
    // The streamer skips every tensor that still carries a buffer pointer
    // (that is how it tells "already resident" from "to stream"), so the
    // stale pointers into the buffers about to be freed must go first --
    // exactly what the streamer's own failure path does. Without this the
    // re-stream prepared 0 buffers and the next encode ran on freed device
    // memory: the server hung and the watchdog killed it (2026-09-15).
    if (ctx->ctx_enc) {
        for (struct ggml_tensor * t = ggml_get_first_tensor(ctx->ctx_enc); t;
             t = ggml_get_next_tensor(ctx->ctx_enc, t)) {
            t->data = nullptr; t->buffer = nullptr;
        }
    }
    const size_t freed = ctx->gpu_enc.wbytes;
    ltx2_gpu_free(ctx->gpu_enc);   // resets `tried`, so the next encode prepares again
    fprintf(stderr, "ltx2: released the text encoder's device buffers (%.2f GiB); the next "
                    "prompt encode %s\n", (double) freed / (1024.0 * 1024.0 * 1024.0),
            ctx->enc_streamed ? "streams them back from the file" : "migrates them from host memory");
    return freed;
}

void ** ltx2_encoder_slot(struct ltx2_ctx * ctx, int which) {
    if (!ctx || which < 0 || which > 1) { return nullptr; }
    return &ctx->enc_slot[which];
}

bool ltx2_set_encoder_layer_scalar_mode(struct ltx2_ctx * ctx, enum ltx2_encoder_layer_scalar_mode m) {
    if (!ctx) { return false; }
    if ((int) m < 0 || (int) m >= LTX2_ENC_LAYER_SCALAR_COUNT) {
        fprintf(stderr, "ltx2_set_encoder_layer_scalar_mode: %d is not a layer_scalar mode "
                        "(0..%d); refusing rather than falling through to a mode nobody chose\n",
                (int) m, LTX2_ENC_LAYER_SCALAR_COUNT - 1);
        return false;
    }
    ctx->enc_layer_scalar_mode = m;
    return true;
}
int ltx2_encoder_layer_scalar_mode_of(const struct ltx2_ctx * ctx) {
    return ctx ? ctx->enc_layer_scalar_mode : LTX2_ENC_LAYER_SCALAR_BLOCK_OUTPUT;
}

bool ltx2_set_encoder_variant(struct ltx2_ctx * ctx, int flags) {
    if (!ctx) { return false; }
    if (flags & ~LTX2_ENC_VARIANT_ALL) {
        fprintf(stderr, "ltx2_set_encoder_variant: 0x%x carries bits outside the known "
                        "variants (0x%x); refusing\n", flags, LTX2_ENC_VARIANT_ALL);
        return false;
    }
    ctx->enc_variant = flags;
    return true;
}
int ltx2_encoder_variant_of(const struct ltx2_ctx * ctx) {
    return ctx ? ctx->enc_variant : LTX2_ENC_VARIANT_NONE;
}

bool ltx2_set_gate_placement(struct ltx2_ctx * ctx, enum ltx2_gate_placement p) {
    if (!ctx) { return false; }
    if (p != LTX2_GATE_BEFORE_TO_OUT && p != LTX2_GATE_AFTER_TO_OUT) {
        fprintf(stderr, "ltx2_set_gate_placement: %d is not a known placement; refusing\n", (int) p);
        return false;
    }
    ctx->gate_placement = p;
    for (auto & b : ctx->blocks) {
        struct ltx2_attn_weights * m[6] = { &b.attn1, &b.attn2, &b.audio_attn1, &b.audio_attn2,
                                            &b.audio_to_video_attn, &b.video_to_audio_attn };
        for (auto * a : m) { a->gate_placement = p; }
    }
    for (auto & b : ctx->conn_v_blocks) { b.attn1.gate_placement = p; }
    for (auto & b : ctx->conn_a_blocks) { b.attn1.gate_placement = p; }
    return true;
}
bool ltx2_set_a2v_slice_order(struct ltx2_ctx * ctx, enum ltx2_a2v_slice_order o) {
    if (!ctx) { return false; }
    // REFUSE rather than store. The consuming switch in ltx2_build_a2v_modulation
    // has `default: break;`, which leaves the slice indices at the zero value --
    // LTX2_A2V_Q_SHIFT_SCALE_THEN_KV, the layout task 7f round 1 DISPROVED. An
    // out-of-range setting would therefore not merely be ignored, it would
    // silently install the one arrangement measurement rejected, and a sweep
    // would report that layout twice under two different names.
    if (o != LTX2_A2V_Q_SHIFT_SCALE_THEN_KV &&
        o != LTX2_A2V_KV_SHIFT_SCALE_THEN_Q &&
        o != LTX2_A2V_Q_SCALE_SHIFT_THEN_KV) {
        fprintf(stderr, "ltx2_set_a2v_slice_order: %d is not a known order; refusing\n", (int) o);
        return false;
    }
    ctx->a2v_slice_order = o;
    return true;
}

bool ltx2_set_qk_norm_mode(struct ltx2_ctx * ctx, enum ltx2_qk_norm_mode m) {
    if (!ctx) { return false; }
    if (m != LTX2_QK_NORM_FULL_WIDTH && m != LTX2_QK_NORM_PER_HEAD) {
        fprintf(stderr, "ltx2_set_qk_norm_mode: %d is not a known mode; refusing\n", (int) m);
        return false;
    }
    ctx->qk_norm_mode = m;
    // Every attention module in the transformer AND in both connectors, so a
    // sweep moves the whole model rather than the part that happens to be
    // reachable from here.
    for (auto & b : ctx->blocks) {
        struct ltx2_attn_weights * a[6] = { &b.attn1, &b.attn2, &b.audio_attn1, &b.audio_attn2,
                                            &b.audio_to_video_attn, &b.video_to_audio_attn };
        for (auto * p : a) { p->qk_norm_mode = m; }
    }
    for (auto & b : ctx->conn_v_blocks) { b.attn1.qk_norm_mode = m; }
    for (auto & b : ctx->conn_a_blocks) { b.attn1.qk_norm_mode = m; }
    return true;
}
int ltx2_qk_norm_mode_of(const struct ltx2_ctx * ctx) {
    return ctx ? ctx->qk_norm_mode : LTX2_QK_NORM_FULL_WIDTH;
}

bool ltx2_set_rope_pairing(struct ltx2_ctx * ctx, enum ltx2_rope_pairing p) {
    if (!ctx) { return false; }
    if (p != LTX2_ROPE_PAIR_INTERLEAVED && p != LTX2_ROPE_PAIR_SPLIT_HALF) {
        fprintf(stderr, "ltx2_set_rope_pairing: %d is not a known pairing; refusing\n", (int) p);
        return false;
    }
    ctx->rope_pairing = p;
    ctx->conn_v.rope_pairing = p;
    ctx->conn_a.rope_pairing = p;
    return true;
}
bool ltx2_knobs_are_coherent(const struct ltx2_ctx * ctx, char * err, int err_cap) {
    auto fail = [&](const char * what, int got, int want) {
        if (err && err_cap > 0) {
            snprintf(err, (size_t) err_cap,
                     "knob incoherence: %s is %d but the context says %d -- the ctx field was "
                     "changed without pushing it down (see ltx2_knobs_are_coherent)", what, got, want);
        }
        return false;
    };
    if (!ctx) {
        if (err && err_cap > 0) { snprintf(err, (size_t) err_cap, "null context"); }
        return false;
    }
    for (size_t i = 0; i < ctx->blocks.size(); i++) {
        const struct ltx2_block_weights & b = ctx->blocks[i];
        const struct ltx2_attn_weights * a[6] = { &b.attn1, &b.attn2, &b.audio_attn1,
                                                  &b.audio_attn2, &b.audio_to_video_attn,
                                                  &b.video_to_audio_attn };
        for (const auto * p : a) {
            if ((int) p->gate_placement != ctx->gate_placement) {
                return fail("a transformer block's gate_placement", (int) p->gate_placement,
                            ctx->gate_placement);
            }
            if ((int) p->qk_norm_mode != ctx->qk_norm_mode) {
                return fail("a transformer block's qk_norm_mode", (int) p->qk_norm_mode,
                            ctx->qk_norm_mode);
            }
        }
    }
    const std::vector<struct ltx2_connector_block_weights> * cb[2] = {
        &ctx->conn_v_blocks, &ctx->conn_a_blocks };
    for (const auto * v : cb) {
        for (const auto & b : *v) {
            if ((int) b.attn1.gate_placement != ctx->gate_placement) {
                return fail("a connector block's gate_placement", (int) b.attn1.gate_placement,
                            ctx->gate_placement);
            }
            if ((int) b.attn1.qk_norm_mode != ctx->qk_norm_mode) {
                return fail("a connector block's qk_norm_mode", (int) b.attn1.qk_norm_mode,
                            ctx->qk_norm_mode);
            }
        }
    }
    if ((int) ctx->conn_v.rope_pairing != ctx->rope_pairing) {
        return fail("conn_v.rope_pairing", (int) ctx->conn_v.rope_pairing, ctx->rope_pairing);
    }
    if ((int) ctx->conn_a.rope_pairing != ctx->rope_pairing) {
        return fail("conn_a.rope_pairing", (int) ctx->conn_a.rope_pairing, ctx->rope_pairing);
    }
    return true;
}

int ltx2_gate_placement_of(const struct ltx2_ctx * ctx) {
    return ctx ? ctx->gate_placement : LTX2_GATE_BEFORE_TO_OUT;
}

int ltx2_a2v_slice_order_of(const struct ltx2_ctx * ctx) {
    return ctx ? ctx->a2v_slice_order : LTX2_A2V_Q_SCALE_SHIFT_THEN_KV;
}

int ltx2_rope_pairing_of(const struct ltx2_ctx * ctx) {
    return ctx ? ctx->rope_pairing : LTX2_ROPE_PAIR_SPLIT_HALF;
}
void ltx2_set_flash_attn(struct ltx2_ctx * ctx, bool on) {
    if (!ctx) { return; }
    ctx->use_flash_attn = on;
    for (auto & b : ctx->blocks) { b.use_flash_attn = on; }
    ctx->conn_v.use_flash_attn = on;
    ctx->conn_a.use_flash_attn = on;
}
void ltx2_set_n_threads(struct ltx2_ctx * ctx, int n) { if (ctx && n > 0) { ctx->n_threads = n; } }

void ltx2_free(struct ltx2_ctx * ctx) {
    if (!ctx) { return; }
    // Detach any runtime LoRA buffers before releasing GPU backends.
    ltx2_lora_detach(ctx);
    // The encoder half owns a cached vocabulary and the last encode's output
    // context; both must go before the weights they were built against.
    ltx2_encoder_release(ctx);
    if (ctx->vae)      { ltx2_vae_free(ctx->vae); }
    if (ctx->avae)     { ltx2_audio_free(ctx->avae); }
    if (ctx->gguf)     { gguf_free(ctx->gguf); }
    // The weight buffers outlive ctx_w's / ctx_enc's tensors only in the sense
    // that they point into them; free them before the contexts that name them.
    ltx2_gpu_free(ctx->gpu_dit);
    ltx2_gpu_free(ctx->gpu_enc);
    ctx->backend_gpu = nullptr;
    ctx->backend_cpu = nullptr;
    if (ctx->ctx_w)    { ggml_free(ctx->ctx_w); }
    if (ctx->gguf_enc) { gguf_free(ctx->gguf_enc); }
    if (ctx->ctx_enc)  { ggml_free(ctx->ctx_enc); }
    delete ctx;
}

struct ltx2_ctx * ltx2_load(const char * dit_path, const char * encoder_path) {
    if (!dit_path || !dit_path[0]) {
        fprintf(stderr, "ltx2_load: no DiT path\n");
        return nullptr;
    }

    struct ltx2_ctx * m = new ltx2_ctx();

    struct gguf_init_params gp = { /*.no_alloc =*/ false, /*.ctx =*/ &m->ctx_w };
    m->gguf = gguf_init_from_file(dit_path, gp);
    if (!m->gguf) {
        fprintf(stderr, "ltx2_load: cannot open %s\n", dit_path);
        ltx2_free(m);
        return nullptr;
    }

    // ---- the config KV -----------------------------------------------------
    const int64_t ck = gguf_find_key(m->gguf, "config");
    if (ck < 0 || gguf_get_kv_type(m->gguf, ck) != GGUF_TYPE_STRING) {
        fprintf(stderr, "ltx2_load: %s has no string `config` KV -- this loader takes every "
                        "architectural constant from it and will not invent defaults\n", dit_path);
        ltx2_free(m);
        return nullptr;
    }
    char cerr[512] = {0};
    if (!ltx2_config_parse(gguf_get_val_str(m->gguf, ck), &m->cfg, cerr, sizeof(cerr))) {
        fprintf(stderr, "ltx2_load: %s\n", cerr);
        ltx2_free(m);
        return nullptr;
    }

    // The scheduler section, from the SAME KV. Required, and required to be
    // one this file can integrate: the distilled and dev checkpoints are
    // architecturally identical, so nothing else in this loader would ever
    // notice that the sampler had changed under it.
    if (!ltx2_scheduler_config_parse(gguf_get_val_str(m->gguf, ck), &m->sched, cerr, sizeof(cerr))) {
        fprintf(stderr, "ltx2_load: %s\n", cerr);
        ltx2_free(m);
        return nullptr;
    }
    fprintf(stderr,
            "ltx2_load: scheduler: %s, sampler=%s, num_train_timesteps=%d, shifting=%s, "
            "base_resolution=%s, default_steps=%s\n",
            m->sched.class_name,
            m->sched.sampler == LTX2_SIGMA_LINEAR_QUADRATIC ? "LinearQuadratic" : "Uniform",
            m->sched.num_train_timesteps,
            m->sched.has_shifting ? m->sched.shifting : "null",
            m->sched.has_base_resolution ? "set" : "null",
            m->sched.default_steps > 0 ? std::to_string(m->sched.default_steps).c_str()
                                       : "NOT CARRIED BY THIS CHECKPOINT");

    const struct ltx2_config & c = m->cfg;
    const int64_t dim_v  = (int64_t) c.num_attention_heads       * c.attention_head_dim;        // 4096
    const int64_t dim_a  = (int64_t) c.audio_num_attention_heads * c.audio_attention_head_dim;  // 2048
    const int64_t inner_x = dim_a;   // cross-modal modules run at the AUDIO head geometry
    const int64_t nh_v   = c.num_attention_heads;
    const int64_t nh_a   = c.audio_num_attention_heads;

    // ---- index every tensor ------------------------------------------------
    tensor_source src;
    if (const int ak = gguf_find_key(m->gguf, "littlebit.act_bits"); ak >= 0) {
        int ab = 16;
        switch (gguf_get_kv_type(m->gguf, ak)) {
            case GGUF_TYPE_UINT32: ab = (int) gguf_get_val_u32(m->gguf, ak); break;
            case GGUF_TYPE_INT32:  ab = (int) gguf_get_val_i32(m->gguf, ak); break;
            case GGUF_TYPE_UINT64: ab = (int) gguf_get_val_u64(m->gguf, ak); break;
            case GGUF_TYPE_INT64:  ab = (int) gguf_get_val_i64(m->gguf, ak); break;
            default: break;
        }
        if (ab != 16 && ab != 8 && ab != 6 && ab != 4) {
            fprintf(stderr, "ltx2_load: unsupported littlebit.act_bits=%d (expected 4, 6, 8, or 16)\n", ab);
            ltx2_free(m);
            return nullptr;
        }
        src.lb_act_bits = ab;
    }
    m->n_tensors = (int) gguf_get_n_tensors(m->gguf);
    for (int i = 0; i < m->n_tensors; i++) {
        const char * n = gguf_get_tensor_name(m->gguf, i);
        src.byname[n] = ggml_get_tensor(m->ctx_w, n);
    }

    // ---- MSR sidecar, EMBEDDED form ----------------------------------------
    //
    // A pre-merged MSR checkpoint carries the five reference-slot tensors in
    // its own GGUF (see tools/export-lora). ltx2_msr_load() reads them from an
    // adapter file; here they are claimed from the DiT file itself, with the
    // same shape/metadata contract, so the conformance check below does not
    // refuse the checkpoint for carrying five tensors this "architecture does
    // not know about". The runtime later calls ltx2_msr_load(path), which
    // re-reads the same five tensors into ctx->msr; both paths validate, and
    // either one succeeding leaves the context reference-capable.
    if (const int msr_kv = gguf_find_key(m->gguf, "lora.msr");
            msr_kv >= 0 && gguf_get_kv_type(m->gguf, msr_kv) == GGUF_TYPE_BOOL &&
            gguf_get_val_bool(m->gguf, msr_kv)) {
        auto kv_str = [&](const char * k, const char * fallback) -> std::string {
            const int i = gguf_find_key(m->gguf, k);
            if (i < 0 || gguf_get_kv_type(m->gguf, i) != GGUF_TYPE_STRING) return fallback;
            return gguf_get_val_str(m->gguf, i);
        };
        auto kv_int = [&](const char * k) -> int {
            const int i = gguf_find_key(m->gguf, k);
            if (i < 0) return 0;
            switch (gguf_get_kv_type(m->gguf, i)) {
                case GGUF_TYPE_INT32: case GGUF_TYPE_UINT32:
                    return (int) gguf_get_val_u32(m->gguf, i);
                case GGUF_TYPE_INT64: case GGUF_TYPE_UINT64:
                    return (int) gguf_get_val_u64(m->gguf, i);
                case GGUF_TYPE_STRING:
                    return atoi(gguf_get_val_str(m->gguf, i));
                default: return 0;
            }
        };
        struct ggml_tensor * freq = src.req("msr.reference_slot_embedding.frequencies");
        struct ggml_tensor * n0w  = src.req("msr.reference_slot_embedding.net.0.weight");
        struct ggml_tensor * n0b  = src.req("msr.reference_slot_embedding.net.0.bias");
        struct ggml_tensor * n2w  = src.req("msr.reference_slot_embedding.net.2.weight");
        struct ggml_tensor * n2b  = src.req("msr.reference_slot_embedding.net.2.bias");
        const int nf = kv_int("lora.reference_slot_embedding_num_frequencies");
        const int ed = kv_int("lora.reference_slot_embedding_dim");
        const std::string kind = kv_str("lora.reference_slot_embedding_type", "fourier_mlp");
        if (kind != "fourier_mlp") {
            src.fail("embedded MSR slot embedding type '" + kind + "' is not fourier_mlp");
        } else if (nf > 0 && ed > 0 &&
                   (nf != (int) freq->ne[0] ||
                    2 * nf + 1 != n0w->ne[0] ||
                    ed != (int) n2w->ne[1])) {
            src.fail("embedded MSR tensors disagree with their declared frequencies/dim");
        } else {
            auto msr = std::make_unique<ltx2_ctx::ltx2_msr_weights>();
            msr->frequencies = freq; msr->net0_w = n0w; msr->net0_b = n0b;
            msr->net2_w = n2w;       msr->net2_b = n2b;
            msr->num_frequencies = nf; msr->embedding_dim = ed;
            msr->prepend = kv_str("lora.reference_token_order", "prepend") == "prepend";
            msr->time_offsets = kv_str("lora.reference_slot_time_offsets", "");
            msr->ctx = nullptr;   // tensors are owned by ctx_w, not a sidecar context
            m->msr = std::move(msr);
            fprintf(stderr, "%s: embedded MSR reference slot embedding loaded from the DiT file "
                            "(%d frequencies, dim %d, %s)\n", __func__, nf, ed,
                    m->msr->prepend ? "prepended" : "appended");
        }
    }

    // ---- model level -------------------------------------------------------
    m->patchify_w = src.req("patchify_proj.weight", c.in_channels, dim_v);
    m->patchify_b = src.req("patchify_proj.bias",   dim_v);
    m->audio_patchify_w = src.req("audio_patchify_proj.weight", c.in_channels, dim_a);
    m->audio_patchify_b = src.req("audio_patchify_proj.bias",   dim_a);
    m->proj_out_w = src.req("proj_out.weight", dim_v, c.out_channels);
    m->proj_out_b = src.req("proj_out.bias",   c.out_channels);
    m->audio_proj_out_w = src.req("audio_proj_out.weight", dim_a, c.audio_out_channels);
    m->audio_proj_out_b = src.req("audio_proj_out.bias",   c.audio_out_channels);

    // NAME COLLISION GUARD: these two are the MODEL-level tables and are
    // [dim, 2]; the per-block tensors of the same leaf name are [dim, 9]. The
    // shape argument is what makes a mix-up impossible.
    m->out_ss       = src.req("scale_shift_table",       dim_v, 2);
    m->audio_out_ss = src.req("audio_scale_shift_table", dim_a, 2);

    // ---- keyframes_abs_pos_embedding: CLAIMED, AND DELIBERATELY NOT APPLIED --
    //
    // The shipped checkpoint sets `use_keyframes_abs_pos_embedding: true`, so
    // this fires in production. The tensor is loaded and the forward pass never
    // reads it. That is correct for this scope, and the reasoning is written
    // down here because the final review found it undocumented -- an unread
    // required tensor looks exactly like a missing term in the forward pass.
    //
    // WHY IT IS NOT A MISSING POSITIONAL TERM. The shape is the argument, and
    // the loader enforces it: [dim_v, 1] is ONE vector, not a table indexed by
    // position. A per-token absolute positional encoding over a video stream of
    // S tokens would have to be [dim_v, S] (or be generated from a schedule, as
    // the 3-D fractional RoPE is). A single learned vector cannot distinguish
    // one position from another; it can only MARK a token as belonging to a
    // class. In LTX that class is a KEYFRAME -- a frame supplied as
    // conditioning, whose absolute time index is known rather than generated.
    //
    // THIS BUILD NOW HAS IMAGE-TO-VIDEO, AND THE TENSOR IS STILL CORRECTLY
    // UNAPPLIED. That is not an oversight carried forward; it was re-checked
    // against the reference for exactly this path.
    //
    // img2vid does NOT produce a keyframe token. It encodes the image to a full
    // latent frame and puts it in the ordinary video token stream, marked only
    // by a per-token timestep of 0 -- the same mechanism a continuation segment
    // uses for its carried-forward head. A keyframe in LTX is a
    // single-PIXEL-frame conditioning token supplied by a dedicated keyframes
    // pipeline, which this build does not have.
    //
    // The reference agrees and is the check: a grep for
    // keyframes_abs_pos_embedding across diffusers 0.40 returns four hits, ALL
    // in transformer_ltx2.py's __init__ (:1116, :1186, :1199-1202). It is
    // allocated, never read in any forward, and pipeline_ltx2_image2video.py
    // contains no reference to it whatsoever. So the set of tokens this vector
    // would be added to is still EMPTY, and adding it to the image-conditioned
    // token instead would be a fabricated term, not a restored one.
    //
    // Measured on the shipped checkpoint (for the record, and because a future
    // checkpoint that trained this hard should be noticed): abs-mean 6.3e-4,
    // std 8.0e-4, max 3.4e-3 -- roughly 90x smaller than patchify_proj.bias
    // (abs-mean 5.7e-2) which every video token does receive.
    //
    // WHAT WOULD MAKE THIS WRONG, AND WHAT CATCHES IT. If a checkpoint ships a
    // real position TABLE here, src.req's shape check below refuses the load
    // outright -- that is the enforcement, and it is not a comment. If image- or
    // keyframe-conditioned generation is ever added to this file, this tensor
    // becomes live and must be applied to the conditioning tokens; the warning
    // below exists so that whoever adds it is told the term is sitting here
    // unused rather than discovering it from the weights.
    if (c.use_keyframes_abs_pos_embedding) {
        m->keyframes_abs_pos = src.req("keyframes_abs_pos_embedding", dim_v, 1);
        fprintf(stderr,
                "ltx2_load: `use_keyframes_abs_pos_embedding` is true and "
                "keyframes_abs_pos_embedding [%d, 1] is loaded, but this build has no "
                "KEYFRAME input, so there are no tokens to add it to. It is claimed for "
                "conformance and not applied. NOTE: image-to-video does NOT make this "
                "live -- an i2v image becomes an ordinary video token at timestep 0, not "
                "a single-pixel keyframe token, and the reference's own i2v pipeline never "
                "reads this tensor either. A KEYFRAMES pipeline would. See the note at "
                "this line.\n", dim_v);
    }

    src.adaln(m->ad_v,  "adaln_single",        dim_v, 9 * dim_v);
    src.adaln(m->ad_a,  "audio_adaln_single",  dim_a, 9 * dim_a);
    src.adaln(m->ad_pv, "prompt_adaln_single", dim_v, 2 * dim_v);
    src.adaln(m->ad_pa, "audio_prompt_adaln_single", dim_a, 2 * dim_a);
    src.adaln(m->ad_av_v_ss,   "av_ca_video_scale_shift_adaln_single", dim_v, 4 * dim_v);
    src.adaln(m->ad_av_v_gate, "av_ca_a2v_gate_adaln_single",          dim_v, 1 * dim_v);
    src.adaln(m->ad_av_a_ss,   "av_ca_audio_scale_shift_adaln_single", dim_a, 4 * dim_a);
    src.adaln(m->ad_av_a_gate, "av_ca_v2a_gate_adaln_single",          dim_a, 1 * dim_a);

    // ---- the 48 blocks -----------------------------------------------------
    m->blocks.resize(c.num_layers);
    m->t_ss.resize(c.num_layers);
    m->t_ass.resize(c.num_layers);
    m->t_pss.resize(c.num_layers);
    m->t_apss.resize(c.num_layers);
    m->t_a2v_v.resize(c.num_layers);
    m->t_a2v_a.resize(c.num_layers);

    for (int i = 0; i < c.num_layers; i++) {
        const std::string p = "transformer_blocks." + std::to_string(i);
        struct ltx2_block_weights & b = m->blocks[(size_t) i];
        b = {};
        b.video_n_heads = c.num_attention_heads;
        b.video_head_dim = c.attention_head_dim;
        b.audio_n_heads = c.audio_num_attention_heads;
        b.audio_head_dim = c.audio_attention_head_dim;
        // The cross-modal modules use the AUDIO head geometry in BOTH
        // directions: audio_to_video_attn.to_q is [dim_v, dim_a], i.e. 32 heads
        // x 64, and only to_out widens back to the video stream.
        b.cross_n_heads  = c.audio_num_attention_heads;
        b.cross_head_dim = c.audio_attention_head_dim;
        b.norm_eps = c.norm_eps;
        b.use_flash_attn = m->use_flash_attn;

        src.attn(b.attn1,       p + ".attn1",       dim_v, dim_v, dim_v, dim_v, nh_v);
        src.attn(b.attn2,       p + ".attn2",       dim_v, c.cross_attention_dim, dim_v, dim_v, nh_v);
        src.attn(b.audio_attn1, p + ".audio_attn1", dim_a, dim_a, dim_a, dim_a, nh_a);
        src.attn(b.audio_attn2, p + ".audio_attn2", dim_a, c.audio_cross_attention_dim, dim_a, dim_a, nh_a);
        // q = video (dim_v), kv = audio (dim_a), inner = audio geometry, out = video
        src.attn(b.audio_to_video_attn, p + ".audio_to_video_attn", dim_v, dim_a, inner_x, dim_v, nh_a);
        // q = audio, kv = video, inner = audio geometry, out = audio
        src.attn(b.video_to_audio_attn, p + ".video_to_audio_attn", dim_a, dim_v, inner_x, dim_a, nh_a);

        src.ff(b.ff,       p + ".ff",       dim_v);
        src.ff(b.audio_ff, p + ".audio_ff", dim_a);

        m->t_ss[(size_t) i]    = src.req(p + ".scale_shift_table",              dim_v, 9);
        m->t_ass[(size_t) i]   = src.req(p + ".audio_scale_shift_table",        dim_a, 9);
        m->t_pss[(size_t) i]   = src.req(p + ".prompt_scale_shift_table",       dim_v, 2);
        m->t_apss[(size_t) i]  = src.req(p + ".audio_prompt_scale_shift_table", dim_a, 2);
        m->t_a2v_v[(size_t) i] = src.req(p + ".scale_shift_table_a2v_ca_video", dim_v, 5);
        m->t_a2v_a[(size_t) i] = src.req(p + ".scale_shift_table_a2v_ca_audio", dim_a, 5);
    }

    // ---- the two connectors ------------------------------------------------
    if (c.use_embeddings_connector) {
        struct { const char * pre; struct ltx2_connector_weights * w;
                 std::vector<struct ltx2_connector_block_weights> * bl; int64_t dim; int64_t nh; } cn[2] = {
            { "video_embeddings_connector", &m->conn_v, &m->conn_v_blocks, dim_v, c.connector_num_attention_heads },
            { "audio_embeddings_connector", &m->conn_a, &m->conn_a_blocks, dim_a, c.audio_connector_num_attention_heads },
        };
        for (auto & e : cn) {
            *e.w = {};
            e.w->learnable_registers =
                src.req(std::string(e.pre) + ".learnable_registers", e.dim, c.connector_num_learnable_registers);
            e.bl->resize(c.connector_num_layers);
            for (int i = 0; i < c.connector_num_layers; i++) {
                const std::string p = std::string(e.pre) + ".transformer_1d_blocks." + std::to_string(i);
                struct ltx2_connector_block_weights & b = (*e.bl)[(size_t) i];
                b = {};
                src.attn(b.attn1, p + ".attn1", e.dim, e.dim, e.dim, e.dim, e.nh);
                const int64_t cff = src.lin(b.ff_in, b.ff_in_lb, p + ".ff.net.0.proj.weight", e.dim, -1);
                b.ff_in_bias  = src.req(p + ".ff.net.0.proj.bias", cff);
                src.lin(b.ff_out, b.ff_out_lb, p + ".ff.net.2.weight", cff, e.dim);
                b.ff_out_bias = src.req(p + ".ff.net.2.bias", e.dim);
            }
            e.w->blocks = e.bl->data();
            // TRAP: a zero-initialised ltx2_connector_weights silently disables
            // BOTH the connector RoPE and its output norm. Both are set from the
            // config here, unconditionally, and asserted below.
            e.w->rope_max_pos = c.connector_positional_embedding_max_pos;
            e.w->rope_theta   = c.positional_embedding_theta;
            e.w->norm_output  = c.connector_norm_output != 0;
            e.w->pad_seq_len  = c.connector_max_sequence_length;
            e.w->use_flash_attn = m->use_flash_attn;
            // AND THE PAIRING, from the ctx default. Without this line the
            // connector silently keeps the zero value (INTERLEAVED) while the
            // DiT runs the ctx default, so ltx2_load alone would give the two
            // halves of the model different rotary conventions and only a
            // caller that happened to invoke ltx2_set_rope_pairing would agree.
            // Introduced -- and caught -- when 7f round 2 moved that default.
            e.w->rope_pairing = (enum ltx2_rope_pairing) m->rope_pairing;
        }
        // EVERY field the block above sets, including rope_pairing. The comment
        // here used to say these were "asserted below" while rope_pairing was
        // the one field not covered -- which is precisely the field that then
        // shipped un-propagated (task 7f round 2). An assertion that names four
        // of five fields is worse than none, because it is read as covering all
        // five.
        if (!(m->conn_v.rope_max_pos > 0.0f) || !(m->conn_v.rope_theta > 1.0f) ||
            !(m->conn_a.rope_max_pos > 0.0f) || !(m->conn_a.rope_theta > 1.0f) ||
            m->conn_v.norm_output != (c.connector_norm_output != 0) ||
            m->conn_a.norm_output != (c.connector_norm_output != 0) ||
            (int) m->conn_v.rope_pairing != m->rope_pairing ||
            (int) m->conn_a.rope_pairing != m->rope_pairing) {
            fprintf(stderr, "ltx2_load: connector RoPE/output-norm settings did not take from the "
                            "config (rope_max_pos=%g theta=%g norm_output=%d/%d "
                            "rope_pairing=%d/%d vs ctx %d)\n",
                    (double) m->conn_v.rope_max_pos, (double) m->conn_v.rope_theta,
                    (int) m->conn_v.norm_output, (int) m->conn_a.norm_output,
                    (int) m->conn_v.rope_pairing, (int) m->conn_a.rope_pairing, m->rope_pairing);
            ltx2_free(m);
            return nullptr;
        }
    }

    if (!src.first_error.empty()) {
        fprintf(stderr, "ltx2_load: %s\n", src.first_error.c_str());
        ltx2_free(m);
        return nullptr;
    }

    // ---- ConvRot rotated Q8_0 metadata (ltx2.quant.scheme == "convrot_int8") ----
    if (const int k_qs = gguf_find_key(m->gguf, "ltx2.quant.scheme");
            k_qs >= 0 && gguf_get_kv_type(m->gguf, k_qs) == GGUF_TYPE_STRING &&
            std::strcmp(gguf_get_val_str(m->gguf, k_qs), "convrot_int8") == 0) {
        int cb = 64;
        const int k_cb = gguf_find_key(m->gguf, "ltx2.quant.convrot_block");
        if (k_cb >= 0 && gguf_get_kv_type(m->gguf, k_cb) == GGUF_TYPE_UINT32) {
            cb = (int) gguf_get_val_u32(m->gguf, k_cb);
        }
        if (cb >= 32 && (cb & (cb - 1)) == 0) {
            m->convrot_block = cb;
            for (auto & blk : m->blocks) {
                blk.attn1.convrot_block               = cb;
                blk.attn2.convrot_block               = cb;
                blk.audio_attn1.convrot_block         = cb;
                blk.audio_attn2.convrot_block         = cb;
                blk.audio_to_video_attn.convrot_block = cb;
                blk.video_to_audio_attn.convrot_block = cb;
                blk.ff.convrot_block                  = cb;
                blk.audio_ff.convrot_block            = cb;
            }
            for (auto & cbk : m->conn_v_blocks) {
                cbk.attn1.convrot_block = cb;
                cbk.convrot_block       = cb;
            }
            for (auto & cbk : m->conn_a_blocks) {
                cbk.attn1.convrot_block = cb;
                cbk.convrot_block       = cb;
            }
            fprintf(stderr, "ltx2_load: ConvRot INT8 DiT enabled (convrot_block=%d)\n", cb);
        }
    }

    // ---- conformance: every tensor in the file must be claimed -------------
    m->lb_n_linears   = src.lb_n_linears;
    m->lb_act_bits    = src.lb_act_bits;
    m->n_tensors_used = (int) src.used.size();
    if (m->lb_n_linears > 0) {
        fprintf(stderr, "ltx2_load: LittleBit 1-bit DiT loaded (%d factored linears, act_bits=%d)\n",
                m->lb_n_linears, m->lb_act_bits);
    }
    if (m->n_tensors_used != m->n_tensors) {
        std::string extra;
        int n_extra = 0;
        for (const auto & kv : src.byname) {
            if (!src.used.count(kv.first)) {
                if (n_extra < 8) { extra += (n_extra ? ", " : "") + kv.first; }
                n_extra++;
            }
        }
        fprintf(stderr, "ltx2_load: %s carries %d tensors but this loader claimed %d; "
                        "%d unclaimed, e.g. %s -- a conversion that carries tensors this "
                        "architecture does not know about is a divergence\n",
                dit_path, m->n_tensors, m->n_tensors_used, n_extra, extra.c_str());
        ltx2_free(m);
        return nullptr;
    }

    // THE COHERENCE CHECK RUNS *BEFORE* THE BLANKET RE-PROPAGATION BELOW, and
    // the order is the whole point.
    //
    // Task 7f shipped it immediately AFTER the three setters. In that position
    // it is a tautology: ltx2_set_gate_placement / ltx2_set_qk_norm_mode /
    // ltx2_set_rope_pairing each walk every block and every connector and
    // overwrite the per-module copy with the ctx value, so by the time the
    // check ran, agreement had just been manufactured. It could not fail, and
    // therefore could not catch the defect it was written for -- "a knob was
    // added to the weights structs and the LOADING code forgot to propagate
    // it", which is exactly the shape of the bug 7f round 2 shipped.
    //
    // Here, it audits what the tensor-claiming code above actually left
    // behind: `src.attn()` zero-initialises each ltx2_attn_weights, and the
    // connector loop sets rope_pairing by hand. A knob whose ctx default is
    // not the zero value, and which no load-time line pushes down, now fails
    // AT LOAD instead of running a half-configured model.
    {
        char why[256];
        if (!ltx2_knobs_are_coherent(m, why, sizeof(why))) {
            fprintf(stderr,
                    "ltx2_load: %s\n"
                    "ltx2_load: this is a LOAD-TIME propagation gap, not a caller error: the "
                    "tensor-claiming code left a per-module knob at a value the context does not "
                    "hold, and nothing in ltx2_load pushed the context value down. Add the "
                    "propagation where the weights are claimed.\n", why);
            ltx2_free(m);
            return nullptr;
        }
    }

    // EVERY KNOB THAT IS STORED PER-MODULE AS WELL AS ON THE CONTEXT. Each of
    // these setters pushes the ctx value down into the weights structs the
    // builders actually read; the ctx field alone reaches nothing.
    //
    // qk_norm_mode was MISSING here until task 7f round 3 -- harmless only
    // because its default is still the zero value, and it is a knob the
    // correlation sweep exists to move, so the first time anyone changed the
    // default, production and the harness would have diverged exactly the way
    // rope_pairing just did. Calling each setter with the value already on the
    // ctx is idempotent and makes the list auditable in one place.
    //
    // These stay AFTER the check above -- they are the belt to its braces, so
    // a gap the check reports is also a gap the model would not have run with.
    ltx2_set_gate_placement(m, (enum ltx2_gate_placement) m->gate_placement);
    if (!ltx2_set_qk_norm_mode(m, (enum ltx2_qk_norm_mode) m->qk_norm_mode) ||
        !ltx2_set_rope_pairing(m, (enum ltx2_rope_pairing) m->rope_pairing)) {
        fprintf(stderr, "ltx2_load: a built-in knob default is not a legal value\n");
        ltx2_free(m);
        return nullptr;
    }

    // ---- the text encoder, if asked for ------------------------------------
    //
    // Same two-part conformance the DiT gets above: (1) ltx2_encoder_config_parse
    // takes every Gemma-tower architectural constant from `ltx2.encoder.*` KV,
    // refusing to invent a default; (2) every tensor in the file must be
    // claimed by name. The 40/48 v_proj asymmetry (present on
    // "sliding_attention" layers, absent on "full_attention" ones because
    // attention_k_eq_v means V := K there) is expected via layer_is_full_attention,
    // not hardcoded indices -- an unexpected v_proj on a full_attention layer
    // surfaces as an unclaimed extra tensor in the check at the end.
    //
    // RESIDENCY IS DECIDED BEFORE THE BYTES ARE READ. The bf16 tower is 26 GiB.
    // Loading it host-resident and then migrating it, the way the DiT does,
    // would hold both copies at once -- 52 GiB on a box with 60 GiB of system
    // RAM, which is the OOM this offload exists to prevent. So when an
    // accelerator is available the GGUF is opened no_alloc (tensor structs, no
    // bytes) and streamed straight onto the device; the claim code below reads
    // only names and shapes, so it does not care which it got. If the stream
    // fails, the whole encoder is dropped and reloaded host-resident -- one
    // retry, then the CPU path exactly as before.
    for (int enc_attempt = 0; encoder_path && encoder_path[0] && enc_attempt < 2; enc_attempt++) {
        // ltx2_gpu_stage_on_cpu is consulted HERE and not only at prepare time:
        // without it, LLAMA_LTX2_CPU_STAGES=encoder still opened the GGUF
        // no_alloc, claimed all 435 tensors, threw the whole thing away and
        // reloaded it host-resident -- a full metadata pass wasted on every
        // load, visible as doubled conformance logging.
        const bool enc_stream = (enc_attempt == 0) &&
                                !ltx2_gpu_stage_on_cpu("encoder") &&
                                (ltx2_pick_device() != nullptr);
        struct gguf_init_params ep = { /*.no_alloc =*/ enc_stream, /*.ctx =*/ &m->ctx_enc };
        m->gguf_enc = gguf_init_from_file(encoder_path, ep);
        if (!m->gguf_enc) {
            fprintf(stderr, "ltx2_load: cannot open encoder %s\n", encoder_path);
            ltx2_free(m);
            return nullptr;
        }

        char eerr[512] = {0};
        if (!ltx2_encoder_config_parse(m->gguf_enc, &m->enc_cfg, eerr, sizeof(eerr))) {
            fprintf(stderr, "ltx2_load: encoder %s: %s -- this loader takes every Gemma-tower "
                            "architectural constant from ltx2.encoder.* KV and will not invent "
                            "a default\n", encoder_path, eerr);
            ltx2_free(m);
            return nullptr;
        }
        const struct ltx2_encoder_config & ec = m->enc_cfg;

        tensor_source esrc;
        m->n_tensors_enc = (int) gguf_get_n_tensors(m->gguf_enc);
        for (int i = 0; i < m->n_tensors_enc; i++) {
            const char * n = gguf_get_tensor_name(m->gguf_enc, i);
            esrc.byname[n] = ggml_get_tensor(m->ctx_enc, n);
        }

        m->enc_w = {};
        m->enc_w.agg_video_w = esrc.req("text_embedding_projection.video_aggregate_embed.weight",
                                   (int64_t) c.caption_channels * 49, dim_v);
        m->enc_w.agg_video_b = esrc.req("text_embedding_projection.video_aggregate_embed.bias", dim_v);
        m->enc_w.agg_audio_w = esrc.req("text_embedding_projection.audio_aggregate_embed.weight",
                                   (int64_t) c.caption_channels * 49, dim_a);
        m->enc_w.agg_audio_b = esrc.req("text_embedding_projection.audio_aggregate_embed.bias", dim_a);

        m->enc_w.embed_tokens = esrc.req("model.embed_tokens.weight", ec.hidden_size, ec.vocab_size);
        m->enc_w.final_norm   = esrc.req("model.norm.weight", ec.hidden_size);

        m->enc_layers.assign((size_t) ec.block_count, ltx2_encoder_layer_weights{});
        for (int i = 0; i < ec.block_count; i++) {
            const std::string p = "model.layers." + std::to_string(i);
            const bool is_full   = ec.layer_is_full_attention[i] != 0;
            const int64_t hd     = is_full ? ec.global_head_dim            : ec.head_dim;
            const int64_t n_kv   = is_full ? ec.num_global_key_value_heads : ec.num_key_value_heads;
            const int64_t q_out  = (int64_t) ec.num_attention_heads * hd;
            const int64_t kv_out = n_kv * hd;

            struct ltx2_encoder_layer_weights & lw = m->enc_layers[(size_t) i];
            lw.q_proj = esrc.req(p + ".self_attn.q_proj.weight", ec.hidden_size, q_out);
            lw.k_proj = esrc.req(p + ".self_attn.k_proj.weight", ec.hidden_size, kv_out);
            // attention_k_eq_v: only "sliding_attention" layers carry v_proj.
            // v_proj STAYS NULL on the full_attention layers; the forward
            // substitutes K there, and a null that reached a matmul would be a
            // loud failure rather than a plausible wrong answer.
            if (!is_full) {
                lw.v_proj = esrc.req(p + ".self_attn.v_proj.weight", ec.hidden_size, kv_out);
            }
            lw.o_proj = esrc.req(p + ".self_attn.o_proj.weight", q_out, ec.hidden_size);
            lw.q_norm = esrc.req(p + ".self_attn.q_norm.weight", hd);
            lw.k_norm = esrc.req(p + ".self_attn.k_norm.weight", hd);

            lw.gate_proj = esrc.req(p + ".mlp.gate_proj.weight", ec.hidden_size, ec.intermediate_size);
            lw.up_proj   = esrc.req(p + ".mlp.up_proj.weight",   ec.hidden_size, ec.intermediate_size);
            lw.down_proj = esrc.req(p + ".mlp.down_proj.weight", ec.intermediate_size, ec.hidden_size);

            lw.input_layernorm            = esrc.req(p + ".input_layernorm.weight",            ec.hidden_size);
            lw.post_attention_layernorm   = esrc.req(p + ".post_attention_layernorm.weight",   ec.hidden_size);
            lw.pre_feedforward_layernorm  = esrc.req(p + ".pre_feedforward_layernorm.weight",  ec.hidden_size);
            lw.post_feedforward_layernorm = esrc.req(p + ".post_feedforward_layernorm.weight", ec.hidden_size);
            lw.layer_scalar               = esrc.req(p + ".layer_scalar", 1);
        }
        m->enc_w.layers   = m->enc_layers.data();
        m->enc_w.n_layers = ec.block_count;
        m->enc_path       = encoder_path;

        if (!esrc.first_error.empty()) {
            fprintf(stderr, "ltx2_load: encoder %s: %s\n", encoder_path, esrc.first_error.c_str());
            ltx2_free(m);
            return nullptr;
        }

        // ---- conformance: every tensor in the encoder file must be claimed --
        m->n_tensors_enc_used = (int) esrc.used.size();
        if (m->n_tensors_enc_used != m->n_tensors_enc) {
            std::string extra;
            int n_extra = 0;
            for (const auto & kv : esrc.byname) {
                if (!esrc.used.count(kv.first)) {
                    if (n_extra < 8) { extra += (n_extra ? ", " : "") + kv.first; }
                    n_extra++;
                }
            }
            fprintf(stderr, "ltx2_load: encoder %s carries %d tensors but this loader claimed "
                            "%d; %d unclaimed, e.g. %s -- a conversion that carries tensors this "
                            "architecture does not know about is a divergence\n",
                    encoder_path, m->n_tensors_enc, m->n_tensors_enc_used, n_extra, extra.c_str());
            ltx2_free(m);
            return nullptr;
        }

        if (enc_stream) {
            if (ltx2_gpu_prepare_streamed(m->gpu_enc, encoder_path, m->gguf_enc, m->ctx_enc,
                                          m->n_threads, "encoder", "text encoder")) {
                m->enc_streamed = true;
                break;
            }
            // Nothing was left allocated; drop the metadata-only load and go
            // round once more host-resident.
            gguf_free(m->gguf_enc); m->gguf_enc = nullptr;
            ggml_free(m->ctx_enc);  m->ctx_enc  = nullptr;
            m->enc_layers.clear();
            m->enc_w = {};
            m->n_tensors_enc = m->n_tensors_enc_used = 0;
            continue;
        }
        break;
    }

    return m;
}

// ---------------------------------------------------------------------------
// Forward
// ---------------------------------------------------------------------------

namespace {

// Column i of a contiguous [dim, n] table, as [dim].
struct ggml_tensor * ltx2_col(struct ggml_context * ctx, struct ggml_tensor * m, int i) {
    return ggml_view_1d(ctx, m, m->ne[0], (size_t) i * m->nb[1]);
}

// PixArt's AdaLayerNormSingle in two halves. `emb` is the timestep embedding
// (TimestepEmbedding: linear_1 -> SiLU -> linear_2) and is ALSO what the final
// output norm is offset by; `out` is linear(SiLU(emb)), the per-block values.
struct ggml_tensor * ltx2_adaln_emb(struct ggml_context * ctx, const ltx2_adaln & a,
                                    struct ggml_tensor * sin_emb) {
    struct ggml_tensor * e = ltx2_linear(ctx, sin_emb, a.te1_w, a.te1_b);
    e = ggml_silu(ctx, e);
    return ltx2_linear(ctx, e, a.te2_w, a.te2_b);
}

struct ggml_tensor * ltx2_adaln_out(struct ggml_context * ctx, const ltx2_adaln & a,
                                    struct ggml_tensor * emb) {
    return ltx2_linear(ctx, ggml_silu(ctx, emb), a.lin_w, a.lin_b);
}

// diffusers get_timestep_embedding(dim=256, flip_sin_to_cos=True,
// downscale_freq_shift=0, scale=1): exp(-ln(10000) * j / half) * t, then
// concat([cos, sin]) because of the flip. Computed on the host -- it is 256
// floats of a scalar and putting it in the graph would buy nothing.
void ltx2_fill_timestep_embedding(float * out, int dim, float t) {
    const int half = dim / 2;
    for (int j = 0; j < half; j++) {
        const double f = exp(-log(10000.0) * (double) j / (double) half) * (double) t;
        out[j]        = (float) cos(f);
        out[half + j] = (float) sin(f);
    }
}

}  // namespace

// Run both embeddings connectors. `cond_video` is [cross_attention_dim, seq]
// and `cond_audio` [audio_cross_attention_dim, seq] -- the outputs of the two
// aggregate projections. Results are written into `out_video` / `out_audio`,
// which must be [dim, connector_max_sequence_length] F32.
static bool ltx2_run_one_connector(
    struct ltx2_ctx * m,
    const struct ltx2_connector_weights * w,
    int n_heads,
    struct ggml_tensor * cond,
    struct ggml_tensor * out
) {
    // The connector runs at the PADDED length, independent of the prompt: the
    // registers fill positions [n_tokens, connector_max_sequence_length).
    const int64_t S   = (int64_t) m->cfg.connector_max_sequence_length;
    const int64_t dim = cond->ne[0];

    // ---- tables ------------------------------------------------------------
    // TRAP: ltx2_build_1d_rope writes through ->data, so it refuses a no_alloc
    // context. It is the ONLY thing in the connector that does. This context
    // therefore holds exactly the two [dim/2, S] cos/sin tables -- O(S * dim),
    // linear in the prompt length, ~6 MB at S = 384 -- and nothing else.
    //
    // It used to hold the whole graph, which is what made the connector cost
    // O(n_layers * S^2 * n_heads) and allocate it all up front: 2.2 GiB for a
    // 24-token prompt and 22.8 GiB for a 512-token one. A data-backed ggml
    // context never reuses a buffer, so every intermediate of all eight blocks
    // stayed live at once.
    const size_t tbl_mem = (size_t) S * dim * sizeof(float)          // cos + sin, each S*dim/2
                         + 16ull * 1024 * 1024;
    struct ggml_init_params tp = { tbl_mem, nullptr, /*.no_alloc =*/ false };
    struct ggml_context * tbl = ggml_init(tp);
    if (!tbl) {
        fprintf(stderr, "ltx2_run_connectors: could not allocate the %zu-byte RoPE table "
                        "context for a %d-token conditioning\n", tbl_mem, (int) cond->ne[1]);
        return false;
    }

    // ---- graph -------------------------------------------------------------
    // no_alloc: metadata only. gallocr assigns the activations afterwards and
    // REUSES them, so the peak is the few tensors live at once rather than all
    // of them.
    //
    // The node budget is DERIVED, not a constant: ~50 nodes per block on the
    // manual-attention path (the widest of the two), plus the concat, the RoPE
    // application, the output view/cont/norm and slack. ggml_build_forward_expand
    // aborts rather than returning if a graph outgrows its context, so a fixed
    // cap is a latent abort the moment connector_num_layers changes.
    const size_t n_nodes = (size_t) m->cfg.connector_num_layers * 192 + 512;
    const size_t g_mem   = n_nodes * (ggml_tensor_overhead() + 128)
                         + ggml_graph_overhead_custom(n_nodes, false);
    struct ggml_init_params gp = { g_mem, nullptr, /*.no_alloc =*/ true };
    struct ggml_context * ctx = ggml_init(gp);
    if (!ctx) { ggml_free(tbl); return false; }

    struct ggml_tensor * y = ltx2_build_connector_ex(ctx, tbl, cond, w,
                                                     m->cfg.connector_num_layers,
                                                     m->cfg.connector_num_learnable_registers,
                                                     n_heads, m->cfg.norm_eps);
    if (!y) {
        ggml_free(ctx);
        ggml_free(tbl);
        return false;
    }

    // `cond` is the caller's tensor and already carries data; gallocr sees it
    // as a pre-allocated leaf and leaves it alone.
    struct ggml_cgraph * gf = ggml_new_graph_custom(ctx, n_nodes, false);
    ggml_build_forward_expand(gf, y);

    // The connector weights live in ctx_w alongside the DiT's, so once
    // ltx2_backend_prepare has moved that context onto the device this graph
    // MUST run there too -- a CPU kernel handed a device pointer segfaults, and
    // that is exactly what happened the first time this path was left behind.
    bool ok = false;
    std::vector<ltx2_staged> staged;
    ggml_backend_buffer_t stage_buf = nullptr;
    ggml_backend_sched_t  sched     = nullptr;
    if (ltx2_backend_prepare(m) && m->backend_cpu) {
        std::vector<struct ggml_tensor *> leaves;
        for (struct ggml_tensor * t = ggml_get_first_tensor(tbl); t; t = ggml_get_next_tensor(tbl, t)) {
            leaves.push_back(t);
        }
        leaves.push_back(cond);
        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(m->backend_gpu);
        stage_buf = ltx2_stage_tensors(leaves, buft, staged);
        if (stage_buf) {
            ggml_backend_t bes[2] = { m->backend_gpu, m->backend_cpu };
            sched = ggml_backend_sched_new(bes, nullptr, 2, (size_t) n_nodes + 512, false, false);
            if (sched && ggml_backend_sched_alloc_graph(sched, gf)) {
                ltx2_gpu_census_graph(sched, gf, m->backend_gpu, "connectors");
                ok = ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS;
            }
        }
        if (!ok) {
            fprintf(stderr, "ltx2_run_connectors: the accelerated connector failed\n");
        }
    }

    ggml_backend_t backend = nullptr;
    ggml_gallocr_t alloc   = nullptr;
    if (!ok && !m->backend_gpu) {
        backend = ggml_backend_cpu_init();
        if (!backend) {
            fprintf(stderr, "ltx2_run_connectors: no CPU backend\n");
            ggml_free(ctx);
            ggml_free(tbl);
            return false;
        }
        ggml_backend_cpu_set_n_threads(backend, m->n_threads);

        alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        ok = alloc && ggml_gallocr_alloc_graph(alloc, gf);
        if (!ok) {
            fprintf(stderr, "ltx2_run_connectors: graph allocation failed for a %d-token "
                            "conditioning\n", (int) cond->ne[1]);
        } else {
            ok = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
        }
    }
    if (ok) {
        // REFUSE A SIZE MISMATCH; DO NOT COPY min(nbytes).
        //
        // This used to copy the smaller of the two and return true. A caller
        // that allocated `out` at the wrong register count or the wrong width
        // then got a PARTIALLY FILLED buffer with a success return -- the tail
        // left at whatever it held, which for a fresh ggml context is zeros, and
        // zero conditioning registers are indistinguishable from real ones by
        // any shape, finiteness or magnitude check. Every comparable boundary in
        // these files refuses loudly; this one is now one of them.
        if (ggml_nbytes(out) != ggml_nbytes(y)) {
            fprintf(stderr,
                    "ltx2_run_connectors: the caller's output tensor is %zu bytes "
                    "(ne=[%lld,%lld]) but the connector produced %zu (ne=[%lld,%lld]). Refusing "
                    "to copy the overlap: a partially-written register block is silent "
                    "downstream.\n",
                    ggml_nbytes(out), (long long) out->ne[0], (long long) out->ne[1],
                    ggml_nbytes(y),   (long long) y->ne[0],   (long long) y->ne[1]);
            ok = false;
        } else {
            ggml_backend_tensor_get(y, out->data, 0, ggml_nbytes(y));
        }
    }

    if (sched)     { ggml_backend_sched_free(sched); }
    ltx2_restore_staged(staged);
    if (stage_buf) { ggml_backend_buffer_free(stage_buf); }
    if (alloc)     { ggml_gallocr_free(alloc); }
    if (backend)   { ggml_backend_free(backend); }
    ggml_free(ctx);
    ggml_free(tbl);
    return ok;
}

bool ltx2_run_connectors(
    struct ltx2_ctx * m,
    struct ggml_tensor * cond_video,
    struct ggml_tensor * cond_audio,
    struct ggml_tensor * out_video,
    struct ggml_tensor * out_audio
) {
    if (!m || !m->cfg.use_embeddings_connector) { return false; }
    if (cond_video && out_video &&
        !ltx2_run_one_connector(m, &m->conn_v, m->cfg.connector_num_attention_heads,
                                cond_video, out_video)) {
        return false;
    }
    if (cond_audio && out_audio &&
        !ltx2_run_one_connector(m, &m->conn_a, m->cfg.audio_connector_num_attention_heads,
                                cond_audio, out_audio)) {
        return false;
    }
    return true;
}

bool ltx2_denoise_step_cond(
    struct ltx2_ctx * m,
    struct ggml_tensor * vid_latent,
    struct ggml_tensor * aud_latent,
    struct ggml_tensor * cond_video,
    struct ggml_tensor * cond_audio,
    float timestep,
    int n_cond_latent_frames
) {
    // The verified prefix form, expressed as one range so there is a single body.
    if (n_cond_latent_frames > 0) {
        const int64_t f0 = 0, f1 = n_cond_latent_frames;
        return ltx2_denoise_step_cond_ranges(m, vid_latent, aud_latent, cond_video, cond_audio,
                                             timestep, &f0, &f1, 1, nullptr, 0);
    }
    return ltx2_denoise_step_cond_ranges(m, vid_latent, aud_latent, cond_video, cond_audio,
                                         timestep, nullptr, nullptr, 0, nullptr, 0);
}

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
    const int * kf_pixel_frames,
    int n_kf
) {
    if (!m || !vid_latent || !aud_latent) {
        fprintf(stderr, "ltx2_denoise_step: model and both latents are required\n");
        return false;
    }
    const struct ltx2_config & c = m->cfg;

    // NO TEXT CONDITIONING IS NOT AN UNCONDITIONAL BRANCH -- it is a different
    // network, and a divergent one. See task-7f-report.md.
    //
    // `attn2` carries a ~+0.93 gate and an identity modulation in all 48 blocks
    // (task 7e); it is the one full-strength, effectively un-gated module per
    // block. ltx2_build_av_block SKIPS it when the text stream is null, because
    // a cross-attention has nothing to attend to -- correct locally, and
    // catastrophic globally: removing 48 always-on modules from a 48-block
    // residual stack lets the input-independent register compound unopposed.
    // Measured on the real DiT at t=0.999, video stream at block 47:
    //
    //   text stream            ||const||   ||signal||   out_rms   partial_corr(t=0.5)
    //   null (skipped)             514.8         15.2     0.137           +0.299
    //   all-zero registers           --           --     1.205           +0.438
    //   a real caption              46.5          6.7     1.220           +0.593
    //
    // The forward is the same arithmetic in all three rows. An 8.9x output
    // magnitude deficit and the wrong sign at low t are entirely explained by
    // the missing module. CFG's unconditional branch must pass the connector
    // output for an EMPTY prompt, never null.
    if (!cond_video || !cond_audio) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            fprintf(stderr,
                "ltx2_denoise_step: WARNING -- no %s conditioning; the text cross-attention is "
                "skipped in all %d blocks. That is a DIFFERENT network from the trained one: the "
                "residual register compounds unopposed and the predicted velocity comes out ~9x "
                "too small with the wrong sign at low t. Usable for probing a single forward, NOT "
                "for generation. For CFG's unconditional branch, run the connector on an empty "
                "prompt and pass its registers.\n",
                !cond_video && !cond_audio ? "video or audio" : (!cond_video ? "video" : "audio"),
                c.num_layers);
        }
    }

    if (vid_latent->type != GGML_TYPE_F32 || aud_latent->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(vid_latent) || !ggml_is_contiguous(aud_latent)) {
        fprintf(stderr, "ltx2_denoise_step: latents must be contiguous F32\n");
        return false;
    }
    if (vid_latent->ne[0] != c.in_channels || aud_latent->ne[0] != c.in_channels) {
        fprintf(stderr, "ltx2_denoise_step: latents must be [in_channels=%d, ...], got "
                        "video ne[0]=%lld audio ne[0]=%lld\n",
                c.in_channels, (long long) vid_latent->ne[0], (long long) aud_latent->ne[0]);
        return false;
    }

    const int width   = (int) vid_latent->ne[1];
    const int height  = (int) vid_latent->ne[2];
    const int frames  = (int) vid_latent->ne[3];
    // Appended keyframe tokens: the tail of the latent is keyframe frames, the
    // head is the clip being generated. All range validation is against the
    // HEAD; the tail gets one automatic conditioned suffix range below.
    // A SECOND CEILING NOBODY MENTIONED. This said `n_kf > 4` while
    // set_keyframes said the same thing separately, so raising that one to 16
    // would have produced a refusal from HERE instead, one layer down and with
    // a different message. The count is bounded by the caller and by the tail
    // having to leave frames to generate; there is no arithmetic here that
    // cares how many there are.
    //
    // NEGATIVE POSITIONS ARE ALLOWED, and are what MSR references use: the
    // coordinate override below is plain arithmetic on the value, so a negative
    // pixel frame gives a negative RoPE coordinate, which is what "prepended at
    // negative temporal positions" means. Attention reads position from RoPE,
    // not from where a token sits in the buffer, so a reference in the tail
    // with a negative coordinate IS a prepended reference.
    if (n_kf < 0 || (n_kf > 0 && !kf_pixel_frames) || n_kf >= frames) {
        fprintf(stderr, "ltx2_denoise_step: %d keyframe/reference tail frames (need "
                        "positions, must leave frames to generate out of %d)\n",
                n_kf, frames);
        return false;
    }
    const int gen_frames = frames - n_kf;
    const int64_t seq_v = (int64_t) width * height * frames;
    const int64_t seq_a = ggml_nelements(aud_latent) / c.in_channels;

    // Video tokens are frame-major (ltx2_video_grid_coords walks f, then y, then
    // x), so the first `n_cond_latent_frames` latent frames are a contiguous
    // PREFIX of the sequence. That is what makes the two-region form of the
    // per-token timestep exact rather than an approximation.
    //
    // A request to condition the WHOLE clip is refused rather than clamped: it
    // would be a caller bug (there would be nothing to denoise), and clamping it
    // to seq_v would run a plausible-looking graph that does nothing.
    if (n_ranges < 0 || n_ranges > 4 || (n_ranges > 0 && (!lat_f0 || !lat_f1))) {
        fprintf(stderr, "ltx2_denoise_step: %d conditioned ranges (max 4) with %s pointers\n",
                n_ranges, (lat_f0 && lat_f1) ? "valid" : "null");
        return false;
    }
    int64_t n_cond_frames_total = 0;
    for (int i = 0; i < n_ranges; i++) {
        const int64_t prev = i > 0 ? lat_f1[i - 1] : 0;
        if (lat_f0[i] < prev || lat_f1[i] <= lat_f0[i] || lat_f1[i] > gen_frames) {
            fprintf(stderr, "ltx2_denoise_step: conditioned latent range %d [%lld,%lld) is "
                            "unsorted, empty or outside [0,%d)\n",
                    i, (long long) lat_f0[i], (long long) lat_f1[i], frames);
            return false;
        }
        n_cond_frames_total += lat_f1[i] - lat_f0[i];
    }
    // Conditioning the WHOLE clip is refused rather than clamped: there would be
    // nothing to denoise, and clamping would run a plausible-looking graph that
    // does nothing (the same refusal the prefix form has always made).
    if (n_cond_frames_total >= gen_frames && n_cond_frames_total > 0) {
        fprintf(stderr, "ltx2_denoise_step: %lld conditioned latent frames cover the whole "
                        "%d-frame segment\n", (long long) n_cond_frames_total, gen_frames);
        return false;
    }
    // The keyframe tail is conditioned BY CONSTRUCTION: one suffix range,
    // merged into the caller's ranges so the modulation/timestep machinery
    // sees a single sorted set. (The caller's ranges all precede gen_frames,
    // so appending keeps the sort invariant.)
    int64_t all_f0[5], all_f1[5];
    int all_nr = 0;
    for (int i = 0; i < n_ranges; i++) { all_f0[all_nr] = lat_f0[i]; all_f1[all_nr] = lat_f1[i]; all_nr++; }
    if (n_kf > 0) {
        all_f0[all_nr] = gen_frames;
        all_f1[all_nr] = frames;
        all_nr++;
    }
    lat_f0 = all_f0; lat_f1 = all_f1; n_ranges = all_nr;
    const int64_t n_cond_tok = (n_cond_frames_total + n_kf) * (int64_t) width * height;

    const int64_t dim_v = (int64_t) c.num_attention_heads       * c.attention_head_dim;
    const int64_t dim_a = (int64_t) c.audio_num_attention_heads * c.audio_attention_head_dim;

    // ---- data-backed aux context: RoPE tables, the timestep embeddings ------
    // TRAP: ltx2_build_1d_rope / _3d_rope_coords write through ->data and REFUSE
    // a no_alloc context.
    //
    // SIZE IT FROM WHAT ACTUALLY LANDS HERE, not a cross-product estimate. The
    // old formula (seq_v+seq_a)*(dim_v+dim_a)*4*float + 64 MiB dropped the
    // cross-modal (ca) rope tables entirely and carried no per-tensor
    // overhead, so a long segment overflowed the pool inside ggml_new_object
    // (2026-09-26, a 129-frame join: needed 77538048, had 74608208; also seen
    // 2026-09-24). The tables built into aux:
    //   * video 3D rope   : cos+sin, each ~ (dim_v/2) * seq_v floats
    //   * audio 1D rope    : cos+sin, each ~ (dim_a/2) * seq_a floats
    //   * ca video 1D rope : cos+sin, each ~ (ca/2)    * seq_v floats
    //   * ca audio 1D rope : cos+sin, each ~ (ca/2)    * seq_a floats
    //   * three 256-float timestep embeddings (negligible)
    // Sum the exact float bytes, double for the builders' rounding of the
    // padded table width and any scratch, add a generous per-tensor overhead
    // for the handful of tensors, and keep a 128 MiB floor.
    const int64_t ca_dim = (int64_t) c.audio_cross_attention_dim;
    const size_t  rope_bytes =
        (size_t) sizeof(float) * 2 * (
            (size_t) dim_v  * (size_t) seq_v +
            (size_t) dim_a  * (size_t) seq_a +
            (size_t) ca_dim * (size_t) (seq_v + seq_a));
    const size_t aux_mem = rope_bytes * 2
                         + (size_t) 64 * ggml_tensor_overhead()
                         + 128ull * 1024 * 1024;
    struct ggml_init_params ap = { aux_mem, nullptr, /*.no_alloc =*/ false };
    struct ggml_context * aux = ggml_init(ap);
    if (!aux) {
        fprintf(stderr, "ltx2_denoise_step: could not allocate the %zu-byte table context\n", aux_mem);
        return false;
    }

    struct ltx2_rope rope[2] = {};
    struct ltx2_rope ca_rope[2] = {};
    {
        std::vector<float> coords((size_t) seq_v * 3);
        std::vector<float> acoords((size_t) seq_a);
        // The RoPE grid is in PIXEL/FRAME units, so it needs the VAE's
        // compression factors (see ltx2_video_grid_coords). Take them from the
        // attached decoder when there is one; a probe harness that runs the DiT
        // with no VAE gets LTX-2.5's shipped factors and is told so once, rather
        // than silently getting a 32x-wrong position grid.
        int S_pix = 32, T_pix = 8;
        // fps is load-bearing for the TEMPORAL axis (see ltx2_video_grid_coords):
        // the coordinate is in seconds. 24 is LTX-2.5's shipped frame rate and
        // the same fallback the compression factors use.
        float fps = 24.0f;
        if (const int f = ltx2_vae_fps_of(ltx2_video_vae_of(m))) {
            if (f > 0) { fps = (float) f; }
        }
        if (const struct ltx2_vae_config * vcfg = ltx2_vae_config_of(ltx2_video_vae_of(m))) {
            if (vcfg->spatial_compression > 0)  { S_pix = vcfg->spatial_compression; }
            if (vcfg->temporal_compression > 0) { T_pix = vcfg->temporal_compression; }
        } else {
            static bool warned_compression = false;
            if (!warned_compression) {
                warned_compression = true;
                fprintf(stderr,
                        "ltx2_denoise_step: no video VAE attached; using LTX-2.5's shipped "
                        "compression factors (%d spatial, %d temporal) for the RoPE position "
                        "grid. Attach the conv VAE to take them from the checkpoint.\n",
                        S_pix, T_pix);
            }
        }
        ltx2_video_grid_coords(coords.data(), frames, height, width, &c, S_pix, T_pix, fps);
        if (n_kf > 0 && !getenv("LLAMA_LTX2_KF_NO_COORDS")) {
            // Keyframe tail: overwrite the sequential-latent t coordinate with
            // the keyframe's own single-pixel-frame span [p, p+1) -- the same
            // span_mid/fps arithmetic ltx2_video_grid_coords uses, for a span
            // that is one PIXEL frame wide (that is what "single-pixel-frame
            // keyframe token" means). y/x spans are already correct.
            const bool mid = c.use_middle_indices_grid;
            const float rate = fps > 0.0f ? fps : 1.0f;
            for (int k = 0; k < n_kf; k++) {
                const float t0 = (float) kf_pixel_frames[k];
                const float t1 = t0 + 1.0f;
                const float fc = (mid ? 0.5f * (t0 + t1) : t0) / rate;
                float * fr = coords.data() + (size_t) (gen_frames + k) * width * height * 3;
                for (int yx = 0; yx < width * height; yx++) {
                    fr[(size_t) yx * 3 + 0] = fc;
                }
            }
        }

        // The audio coordinate is in SECONDS too (see ltx2_audio_grid_coords).
        // hop_length and sample_rate come off the attached audio VAE; a probe
        // with no audio chain gets LTX-2.5's shipped 160/16000 and is told once.
        int hop = 160, sr = 16000;
        struct ltx2_audio_vae * avae_for_rope = ltx2_audio_vae_of(m);
        if (const struct ltx2_audio_config * acfg = ltx2_audio_config_of(avae_for_rope)) {
            if (acfg->hop_length > 0) { hop = acfg->hop_length; }
            if (acfg->sample_rate > 0) { sr  = acfg->sample_rate; }
        } else {
            static bool warned_audio = false;
            if (!warned_audio) {
                warned_audio = true;
                fprintf(stderr,
                        "ltx2_denoise_step: no audio VAE attached; using LTX-2.5's shipped "
                        "hop_length=%d sample_rate=%d for the audio RoPE time axis.\n", hop, sr);
            }
        }
        // THE AUDIO SCALE FACTOR COMES FROM THE AUDIO VAE, AND IT IS 4.
        //
        // This is `audio_scale_factor` in LTX2VideoTransformer3DModel (default
        // 4, and absent from this checkpoint's config KV). It is not a free
        // parameter of the transformer: LTX2AudioVideoRotaryPosEmbed.__init__
        // computes `audio_latents_per_second = sampling_rate / hop_length /
        // scale_factors[0]`, and LTX2Pipeline.__call__ computes the identical
        // expression from `audio_vae.temporal_compression_ratio` to SIZE the
        // audio latent. One constant, two consumers. So it is read off the
        // attached VAE -- ltx2_audio_temporal_compression -- and the same call
        // sizes the latent in llama_video_diffusion_ltx2_txt2vid. If the
        // two ever diverge the transformer spreads the latents over the wrong
        // span of rope-time; `72a61ccd9` shipped exactly that (latents at 100/s
        // on a 25/s clock) and it is what this reconciles.
        //
        // The 4 itself is the audio VAE's temporal compression: ch_mult [1,2,4]
        // gives two resampling levels and each halves TIME as well as mel. See
        // ltx2_audio_temporal_compression and aud_upsample_2x for why the
        // checkpoint's `downsample_time: false` loses to the weights here.
        int a_scale = 4;
        if (avae_for_rope) {
            const int v = ltx2_audio_temporal_compression(avae_for_rope);
            if (v > 0) { a_scale = v; }
        }
        if (const char * e = getenv("LLAMA_LTX2_AUDIO_SCALE")) {
            const int v = atoi(e);
            if (v > 0) { a_scale = v; }
        }
        ltx2_audio_grid_coords(acoords.data(), (int) seq_a, &c, a_scale, hop, sr);

        if (!ltx2_build_av_rope_coords(aux, rope, coords.data(), acoords.data(),
                                       (int) seq_v, (int) seq_a,
                                       (int) dim_v, (int) dim_a,
                                       c.positional_embedding_max_pos,
                                       c.audio_positional_embedding_max_pos,
                                       c.positional_embedding_theta)) {
            fprintf(stderr, "ltx2_denoise_step: could not build the RoPE tables\n");
            ggml_free(aux);
            return false;
        }

        // The cross-modal pair: both streams' TIME coordinate, one shared clock,
        // at audio_cross_attention_dim. The video side needs its own array
        // because ltx2_video_grid_coords interleaves the three axes.
        {
            std::vector<float> vtime((size_t) seq_v);
            for (int64_t p = 0; p < seq_v; p++) {
                vtime[(size_t) p] = coords[(size_t) p * 3 + 0];
            }
            const float ca_max = fmaxf(c.positional_embedding_max_pos[0],
                                       c.audio_positional_embedding_max_pos);
            if (!ltx2_build_ca_rope_coords(aux, ca_rope, vtime.data(), acoords.data(),
                                           (int) seq_v, (int) seq_a,
                                           c.audio_cross_attention_dim, ca_max,
                                           c.positional_embedding_theta)) {
                fprintf(stderr, "ltx2_denoise_step: could not build the cross-modal RoPE tables\n");
                ggml_free(aux);
                return false;
            }
        }

        // The builders stamp INTERLEAVED; ltx2_set_rope_pairing is what makes
        // the alternative reachable without a source edit. Both modalities move
        // together -- `rope_type: "split"` is a model-level config key, not a
        // per-stream one.
        rope[0].pairing = (enum ltx2_rope_pairing) m->rope_pairing;
        rope[1].pairing = (enum ltx2_rope_pairing) m->rope_pairing;
        ca_rope[0].pairing = (enum ltx2_rope_pairing) m->rope_pairing;
        ca_rope[1].pairing = (enum ltx2_rope_pairing) m->rope_pairing;
    }

    struct ggml_tensor * sin_main = ggml_new_tensor_2d(aux, GGML_TYPE_F32, 256, 1);
    struct ggml_tensor * sin_av   = ggml_new_tensor_2d(aux, GGML_TYPE_F32, 256, 1);
    ltx2_fill_timestep_embedding((float *) sin_main->data, 256, timestep * c.timestep_scale_multiplier);
    ltx2_fill_timestep_embedding((float *) sin_av->data,   256, timestep * c.av_ca_timestep_scale_multiplier);

    // The conditioned tokens' timestep is literally 0 -- `timestep * (1 - mask)`
    // with mask 1. It goes through the SAME adaln_single, which is the whole
    // point: diffusers flattens the [B, S] timestep into the one embedder
    // (transformer_ltx2.py:1520-1525), so there is no second set of weights and
    // nothing to diff separately.
    struct ggml_tensor * sin_main_c = nullptr;
    if (n_cond_tok > 0) {
        sin_main_c = ggml_new_tensor_2d(aux, GGML_TYPE_F32, 256, 1);
        ltx2_fill_timestep_embedding((float *) sin_main_c->data, 256, 0.0f);
    }

    // ---- graph context -----------------------------------------------------
    const size_t n_nodes = 262144;
    const size_t g_mem = n_nodes * (ggml_tensor_overhead() + 128) + ggml_graph_overhead_custom(n_nodes, false);
    struct ggml_init_params gp = { g_mem, nullptr, /*.no_alloc =*/ true };
    struct ggml_context * ctx = ggml_init(gp);
    if (!ctx) {
        fprintf(stderr, "ltx2_denoise_step: could not allocate the %zu-byte graph context\n", g_mem);
        ggml_free(aux);
        return false;
    }

    auto bail = [&](const char * why) {
        fprintf(stderr, "ltx2_denoise_step: %s\n", why);
        ggml_free(ctx);
        ggml_free(aux);
        return false;
    };

    // ---- adaLN-single: eight heads, two timestep scales ---------------------
    struct ggml_tensor * e_v  = ltx2_adaln_emb(ctx, m->ad_v,  sin_main);
    struct ggml_tensor * e_a  = ltx2_adaln_emb(ctx, m->ad_a,  sin_main);
    struct ggml_tensor * e_pv = ltx2_adaln_emb(ctx, m->ad_pv, sin_main);
    struct ggml_tensor * e_pa = ltx2_adaln_emb(ctx, m->ad_pa, sin_main);
    struct ggml_tensor * e_avv_ss = ltx2_adaln_emb(ctx, m->ad_av_v_ss,   sin_av);
    struct ggml_tensor * e_avv_g  = ltx2_adaln_emb(ctx, m->ad_av_v_gate, sin_av);
    struct ggml_tensor * e_ava_ss = ltx2_adaln_emb(ctx, m->ad_av_a_ss,   sin_av);
    struct ggml_tensor * e_ava_g  = ltx2_adaln_emb(ctx, m->ad_av_a_gate, sin_av);

    // Only `ad_v` gets a conditioned twin. The reference passes a global
    // `audio_timestep` and a global `sigma`, so ad_a / ad_pv / ad_pa and the
    // whole av_ca family stay scalar; see ltx2_modulation::n_cond_tokens.
    struct ggml_tensor * e_v_c = nullptr, * o_v_c = nullptr;
    if (sin_main_c) {
        e_v_c = ltx2_adaln_emb(ctx, m->ad_v, sin_main_c);
        o_v_c = ggml_reshape_2d(ctx, ltx2_adaln_out(ctx, m->ad_v, e_v_c), dim_v, 9);
    }

    struct ggml_tensor * o_v  = ggml_reshape_2d(ctx, ltx2_adaln_out(ctx, m->ad_v,  e_v),  dim_v, 9);
    struct ggml_tensor * o_a  = ggml_reshape_2d(ctx, ltx2_adaln_out(ctx, m->ad_a,  e_a),  dim_a, 9);
    struct ggml_tensor * o_pv = ggml_reshape_2d(ctx, ltx2_adaln_out(ctx, m->ad_pv, e_pv), dim_v, 2);
    struct ggml_tensor * o_pa = ggml_reshape_2d(ctx, ltx2_adaln_out(ctx, m->ad_pa, e_pa), dim_a, 2);
    // The five split 4 + 1 across two heads -- that grouping is the model's, not
    // a reading of ours, and it is what pins slice 4 as the gate.
    struct ggml_tensor * o_avv = ggml_concat(ctx,
        ggml_reshape_2d(ctx, ltx2_adaln_out(ctx, m->ad_av_v_ss,   e_avv_ss), dim_v, 4),
        ggml_reshape_2d(ctx, ltx2_adaln_out(ctx, m->ad_av_v_gate, e_avv_g),  dim_v, 1), 1);
    struct ggml_tensor * o_ava = ggml_concat(ctx,
        ggml_reshape_2d(ctx, ltx2_adaln_out(ctx, m->ad_av_a_ss,   e_ava_ss), dim_a, 4),
        ggml_reshape_2d(ctx, ltx2_adaln_out(ctx, m->ad_av_a_gate, e_ava_g),  dim_a, 1), 1);

    // ---- patchify ----------------------------------------------------------
    struct ggml_tensor * v = ltx2_linear(ctx,
        ggml_reshape_2d(ctx, vid_latent, c.in_channels, seq_v), m->patchify_w, m->patchify_b);
    if (n_kf > 0 && !getenv("LLAMA_LTX2_KF_NO_MARKER")) {
        // keyframes_abs_pos_embedding, applied exactly where the reference
        // says a keyframes pipeline applies it: after proj_in, to the keyframe
        // tokens only (transformer_ltx2.py:1199). The load-time note that
        // "claimed for conformance and not applied" ends here -- this IS the
        // keyframe input it was waiting for.
        if (!m->keyframes_abs_pos) {
            return bail("checkpoint has no keyframes_abs_pos_embedding but keyframe tokens "
                        "were requested");
        }
        const int64_t n_tail = (int64_t) n_kf * width * height;
        const int64_t n_head = seq_v - n_tail;
        struct ggml_tensor * vh = ggml_view_2d(ctx, v, v->ne[0], n_head, v->nb[1], 0);
        struct ggml_tensor * vt = ggml_view_2d(ctx, v, v->ne[0], n_tail, v->nb[1],
                                               (size_t) n_head * v->nb[1]);
        vt = ggml_add(ctx, vt, ltx2_ensure_f32(ctx, m->keyframes_abs_pos));
        v = ggml_concat(ctx, vh, vt, 1);
    }
    struct ggml_tensor * a = ltx2_linear(ctx,
        ggml_reshape_2d(ctx, aud_latent, c.in_channels, seq_a), m->audio_patchify_w, m->audio_patchify_b);

    // ---- 48 blocks ---------------------------------------------------------
    // SLICE ORDER. The [dim,9] table is three CONTIGUOUS (shift, scale, gate)
    // triples: columns 0-2, 3-5, 6-8. [dim,2] is (shift, scale).
    static const int SH[3] = { 0, 3, 6 };
    static const int SC[3] = { 1, 4, 7 };
    static const int GA[3] = { 2, 5, 8 };

    // WHICH MODULE OWNS WHICH TRIPLE -- see LTX-2.5 tensor ownership notes
    // task-7e-report.md. The order is (self-attention, feed-forward, text
    // cross-attention), NOT the source order of the modules in the block.
    //
    // It is the append-a-triple extension of LTX-Video, whose 6-slice table is
    // (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp) and whose
    // attn2 has no modulation and no gate at all
    // (`hidden_states = hidden_states + attn_hidden_states`). LTX-2.5 gives attn2
    // a triple and it is the LAST one -- and the weights say so out loud: in every
    // one of the 48 blocks, and in the audio table too, columns 6 and 7 sit at the
    // PixArt init scale (rms 0.003-0.05, i.e. untrained: shift ~ 0, scale ~ 0, so
    // the modulation is the identity) while column 8 is a tightly clustered
    // +0.93 +/- 0.06 -- an un-modulated, effectively un-gated module. Columns
    // 0-2 and 3-5 carry genuinely trained shifts, scales and gates.
    //
    // Reading it as (self, cross, ff) hands the feed-forward attn2's ~1.0 gate
    // instead of its own ~0.15, and the block-0 FF delta (rms 6.5) then swamps a
    // residual stream of rms 0.96. The blow-up compounds over 48 blocks to rms
    // 300 in a single input-INDEPENDENT direction that carries 99.4% of the
    // energy, the final rms_norm leaves 0.6% for the signal, and the model's
    // output stops depending on its input. All six permutations were measured:
    // this is the only one that produces any denoising signal at all.
    static const int TRI_SELF = 0, TRI_FF = 1, TRI_CROSS = 2;

    // The a2v five: slice 4 is the gate (pinned by the 4+1 adaLN split). Which
    // of 0..3 is the query pair was SETTLED IN TASK 7F ROUND 2 from the adaLN
    // linear output's rms fingerprint (6.12 / 1.07 / 11.07 / 0.80 -- alternating
    // scale, shift), and the shipped default is LTX2_A2V_Q_SCALE_SHIFT_THEN_KV.
    // One named constant; see the enum and ltx2_set_a2v_slice_order.
    //
    // NOTE ON THE `default:` ARM. The zero value it falls through to is
    // Q_SHIFT_SCALE_THEN_KV, the layout round 1 DISPROVED, so reaching it would
    // silently install the wrong arrangement. It is unreachable in practice
    // because ltx2_set_a2v_slice_order refuses anything outside the enum -- that
    // refusal is the guard, not this comment, and it is why the setter returns
    // bool. Do not relax it.
    int q_sh = 0, q_sc = 1, kv_sh = 2, kv_sc = 3;
    switch (m->a2v_slice_order) {
        case LTX2_A2V_KV_SHIFT_SCALE_THEN_Q: q_sh = 2; q_sc = 3; kv_sh = 0; kv_sc = 1; break;
        case LTX2_A2V_Q_SCALE_SHIFT_THEN_KV: q_sh = 1; q_sc = 0; kv_sh = 3; kv_sc = 2; break;
        default: break;
    }

    const float step_sparse_topk = ltx2_resolve_step_sparse_topk(
        timestep, m->sched.sampler, m->taylor_profile);

    for (int i = 0; i < c.num_layers; i++) {
        // Keep early input-encoding layers (0..7) and final detail-reconstruction
        // layers (num_layers-8..num_layers-1) 100% dense; apply GPU block-sparse
        // compaction only to middle semantic layers (8..39 on 48-layer LTX-2.5).
        const bool layer_allow_sparse = (step_sparse_topk < 0.999f) &&
            (c.num_layers < 24 || (i >= 8 && i < c.num_layers - 8));
        ltx2_sparse_step_scope layer_sparse_guard(layer_allow_sparse, step_sparse_topk);

        struct ggml_tensor * m9v = ggml_add(ctx, m->t_ss[(size_t) i],    o_v);
        struct ggml_tensor * m9a = ggml_add(ctx, m->t_ass[(size_t) i],   o_a);
        struct ggml_tensor * m2v = ggml_add(ctx, m->t_pss[(size_t) i],   o_pv);
        struct ggml_tensor * m2a = ggml_add(ctx, m->t_apss[(size_t) i],  o_pa);
        struct ggml_tensor * m5v = ggml_add(ctx, m->t_a2v_v[(size_t) i], o_avv);
        struct ggml_tensor * m5a = ggml_add(ctx, m->t_a2v_a[(size_t) i], o_ava);

        struct ltx2_modulation mod = {};
        if (o_v_c) {
            // Same [dim, 9] table, the OTHER timestep's adaLN output. Only the
            // three (shift, scale, gate) triples are read on this path -- the
            // prompt and av_ca fields of `video_cond` stay null and are never
            // consulted, because ltx2_build_av_block_ca only splits the three.
            struct ggml_tensor * m9c = ggml_add(ctx, m->t_ss[(size_t) i], o_v_c);
            struct ltx2_mod3 * tc[3] = {};
            tc[TRI_SELF]  = &mod.video_cond.self_attn;
            tc[TRI_FF]    = &mod.video_cond.ff;
            tc[TRI_CROSS] = &mod.video_cond.cross_attn;
            for (int k = 0; k < 3; k++) {
                tc[k]->shift = ltx2_col(ctx, m9c, SH[k]);
                tc[k]->scale = ltx2_col(ctx, m9c, SC[k]);
                tc[k]->gate  = ltx2_col(ctx, m9c, GA[k]);
            }
            mod.n_cond_tokens = n_cond_tok;
            mod.n_cond_ranges = n_ranges;
            for (int ri = 0; ri < n_ranges; ri++) {
                mod.cond_tok_f0[ri] = lat_f0[ri] * (int64_t) width * height;
                mod.cond_tok_f1[ri] = lat_f1[ri] * (int64_t) width * height;
            }
        }
        struct { struct ltx2_stream_modulation * s; struct ggml_tensor * t9, * t2, * t5; } sm[2] = {
            { &mod.video, m9v, m2v, m5v },
            { &mod.audio, m9a, m2a, m5a },
        };
        for (auto & e : sm) {
            struct ltx2_mod3 * tri[3] = {};
            tri[TRI_SELF]  = &e.s->self_attn;
            tri[TRI_FF]    = &e.s->ff;
            tri[TRI_CROSS] = &e.s->cross_attn;
            for (int k = 0; k < 3; k++) {
                tri[k]->shift = ltx2_col(ctx, e.t9, SH[k]);
                tri[k]->scale = ltx2_col(ctx, e.t9, SC[k]);
                tri[k]->gate  = ltx2_col(ctx, e.t9, GA[k]);
            }
            e.s->prompt.shift = ltx2_col(ctx, e.t2, 0);
            e.s->prompt.scale = ltx2_col(ctx, e.t2, 1);
            e.s->av_a2v.shift = ltx2_col(ctx, e.t5, q_sh);
            e.s->av_a2v.scale = ltx2_col(ctx, e.t5, q_sc);
            e.s->av_v2a.shift = ltx2_col(ctx, e.t5, kv_sh);
            e.s->av_v2a.scale = ltx2_col(ctx, e.t5, kv_sc);
            e.s->av_gate      = ltx2_col(ctx, e.t5, 4);
        }

        ltx2_build_av_block_ca(ctx, &v, &a, cond_video, cond_audio,
                               &m->blocks[(size_t) i], &mod, rope, ca_rope);
        // ltx2_build_av_block signals refusal by nulling BOTH streams.
        if (!v || !a) {
            char why[128];
            snprintf(why, sizeof(why), "block %d refused to build", i);
            return bail(why);
        }
    }

    // ---- output norm + projection ------------------------------------------
    // PixArt convention: the final (shift, scale) is the model-level [dim, 2]
    // table offset by the timestep EMBEDDING (not by the adaLN linear output),
    // broadcast across both slices.
    auto finish = [&](struct ggml_tensor * x, struct ggml_tensor * table,
                      struct ggml_tensor * emb, struct ggml_tensor * w, struct ggml_tensor * b,
                      struct ggml_tensor * emb_c = nullptr, struct ltx2_cond_span sp_out = {}) {
        struct ggml_tensor * mo = ggml_add(ctx, table, emb);
        // LAYERNORM, not RMSNorm, and this is the one place in the DiT where
        // the two differ. diffusers 0.40 transformer_ltx2.py:1357 and :1360
        // declare BOTH output norms as
        //   nn.LayerNorm(inner_dim, eps=1e-6, elementwise_affine=False)
        // while every norm INSIDE a block (norm1/2/3, norm_q/k, :371-563) is
        // an RMSNorm. `ggml_norm` is exactly affine-free LayerNorm.
        //
        // The difference is the per-token MEAN. RMSNorm leaves it in, so any DC
        // component the residual stream carries reaches proj_out, which turns
        // it into a fixed vector added to the predicted velocity at every token
        // and every step. Integrating a constant velocity over sigma 1 -> 0
        // adds it straight to the final latent: the audio stream came out at
        // z-rms 1.74/2.08 where a normalised latent is ~1.0, and sqrt(1 + m^2)
        // puts the implied offset at ~1.5. The video stream, whose DC is small
        // next to its signal, was much less affected (0.86/1.03).
        //
        // The eps is the reference's hard-coded 1e-6, NOT c.norm_eps -- that is
        // the blocks' RMSNorm eps and the two are separate constants upstream.
        struct ggml_tensor * h  = ggml_norm(ctx, x, 1e-6f);
        // The output norm is offset by the timestep EMBEDDING, so it varies per
        // token too: transformer_ltx2.py:1667 is
        //   scale_shift_table[None,None] + embedded_timestep[:, :, None]
        // with the SAME [B, S_t, D] embedded_timestep the blocks used.
        if (emb_c && ltx2_splittable_span(h, &sp_out)) {
            struct ggml_tensor * mcol = ggml_add(ctx, table, emb_c);
            // Column 0 is the shift and column 1 the scale, matching the
            // else-branch below and the PixArt convention the whole file uses.
            const struct ltx2_mod2 n2 = { ltx2_col(ctx, mo,   0), ltx2_col(ctx, mo,   1) };
            const struct ltx2_mod2 c2 = { ltx2_col(ctx, mcol, 0), ltx2_col(ctx, mcol, 1) };
            h = ltx2_split_affine_span(ctx, h, &n2, &c2, &sp_out);
        } else {
            h = ggml_add(ctx, h, ggml_mul(ctx, h, ltx2_col(ctx, mo, 1)));
            h = ggml_add(ctx, h, ltx2_col(ctx, mo, 0));
        }
        return ltx2_linear(ctx, h, w, b);
    };
    struct ltx2_cond_span sp_fin = {};
    sp_fin.nc = n_cond_tok;
    sp_fin.nr = n_ranges;
    for (int ri = 0; ri < n_ranges; ri++) {
        sp_fin.f0[ri] = lat_f0[ri] * (int64_t) width * height;
        sp_fin.f1[ri] = lat_f1[ri] * (int64_t) width * height;
    }
    struct ggml_tensor * out_v = finish(v, m->out_ss,       e_v, m->proj_out_w,       m->proj_out_b,
                                        e_v_c, sp_fin);
    struct ggml_tensor * out_a = finish(a, m->audio_out_ss, e_a, m->audio_proj_out_w, m->audio_proj_out_b);

    // ---- compute -----------------------------------------------------------
    struct ggml_cgraph * gf = ggml_new_graph_custom(ctx, n_nodes, false);
    ggml_build_forward_expand(gf, out_v);
    ggml_build_forward_expand(gf, out_a);

    // Size check first: it does not need a backend, and getting it out of the
    // way means neither compute path has to unwind a staged graph to report it.
    if (ggml_nbytes(out_v) != ggml_nbytes(vid_latent) ||
        ggml_nbytes(out_a) != ggml_nbytes(aud_latent)) {
        fprintf(stderr, "ltx2_denoise_step: output size does not match the latent "
                        "(video %zu vs %zu, audio %zu vs %zu)\n",
                ggml_nbytes(out_v), ggml_nbytes(vid_latent),
                ggml_nbytes(out_a), ggml_nbytes(aud_latent));
        ggml_free(ctx);
        ggml_free(aux);
        return false;
    }

    bool ok = false;
    bool device_ran = false;

    // ---- the accelerated path ----------------------------------------------
    //
    // ggml_backend_sched, not a bare ggml_backend_graph_compute: it splits the
    // graph so any op the GPU cannot do falls back to the CPU instead of failing
    // the whole forward. The weights are already device-resident (migrated once
    // by ltx2_backend_prepare); the remaining host leaves -- RoPE tables,
    // timestep embeddings, the two latents, the two conditioning tensors -- are
    // staged into a per-call buffer and their host pointers restored afterwards
    // so caller-owned tensors leave exactly as they arrived.
    if (ltx2_backend_prepare(m) && m->backend_cpu) {
        std::vector<struct ggml_tensor *> leaves;
        for (struct ggml_tensor * t = ggml_get_first_tensor(aux); t; t = ggml_get_next_tensor(aux, t)) {
            leaves.push_back(t);
        }
        leaves.push_back(vid_latent);
        leaves.push_back(aud_latent);
        leaves.push_back(cond_video);
        leaves.push_back(cond_audio);

        std::vector<ltx2_staged> staged;
        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(m->backend_gpu);
        ggml_backend_buffer_t stage_buf = ltx2_stage_tensors(leaves, buft, staged);
        if (stage_buf) {
            ggml_backend_t bes[2] = { m->backend_gpu, m->backend_cpu };
            ggml_backend_sched_t sched =
                ggml_backend_sched_new(bes, nullptr, 2, (size_t) n_nodes + 512, false, false);
            if (sched) {
                if (ggml_backend_sched_alloc_graph(sched, gf)) {
                    // The DiT is 58% of the render and was invisible to the
                    // refusal census until this call -- see ltx2_gpu_census_graph.
                    ltx2_gpu_census_graph(sched, gf, m->backend_gpu, "dit");
                    ok = ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS;
                }
                if (ok) {
                    // Read the outputs BEFORE the pointers are restored -- they
                    // live in sched's buffers, and the destinations are the
                    // saved host pointers, which is what `staged` holds.
                    std::vector<float> tmp_v((size_t) ggml_nelements(out_v));
                    std::vector<float> tmp_a((size_t) ggml_nelements(out_a));
                    ggml_backend_tensor_get(out_v, tmp_v.data(), 0, ggml_nbytes(out_v));
                    ggml_backend_tensor_get(out_a, tmp_a.data(), 0, ggml_nbytes(out_a));
                    ltx2_restore_staged(staged);
                    memcpy(vid_latent->data, tmp_v.data(), ggml_nbytes(out_v));
                    memcpy(aud_latent->data, tmp_a.data(), ggml_nbytes(out_a));
                } else {
                    ltx2_restore_staged(staged);
                }
                ggml_backend_sched_free(sched);
            } else {
                ltx2_restore_staged(staged);
            }
            ggml_backend_buffer_free(stage_buf);
        }
        if (!ok) {
            // No CPU retry: the DiT's 14.6 GiB of weights are device-resident,
            // so the CPU backend would read device memory as host memory and
            // segfault in ggml_compute_forward_dup. This was a latent crash
            // carried over from 72a61ccd9 and is fixed here for the same reason
            // the other three stages are -- see the note in
            // llama-ltx2-audio.cpp's aud_run::compute, and
            // test_gpu_degradation_paths, which is what demonstrated it.
            return bail("the accelerated forward failed and the DiT's weights are "
                        "device-resident, so there is no CPU graph to retry -- set "
                        "LLAMA_LTX2_DEVICE=CPU to run on the host");
        }
        device_ran = true;
    }

    // ---- the CPU path (what runs when no GPU was prepared) -----------------
    if (!device_ran) {
        ggml_backend_t backend = ggml_backend_cpu_init();
        if (!backend) { return bail("no CPU backend"); }
        ggml_backend_cpu_set_n_threads(backend, m->n_threads);

        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        if (!alloc || !ggml_gallocr_alloc_graph(alloc, gf)) {
            if (alloc) { ggml_gallocr_free(alloc); }
            ggml_backend_free(backend);
            return bail("graph allocation failed");
        }
        ok = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
        if (ok) {
            ggml_backend_tensor_get(out_v, vid_latent->data, 0, ggml_nbytes(out_v));
            ggml_backend_tensor_get(out_a, aud_latent->data, 0, ggml_nbytes(out_a));
        }
        ggml_gallocr_free(alloc);
        ggml_backend_free(backend);
    }

    ggml_free(ctx);
    ggml_free(aux);
    return ok;
}

bool ltx2_denoise_step_full(
    struct ltx2_ctx * ctx,
    struct ggml_tensor * vid_latent,
    struct ggml_tensor * aud_latent,
    struct ggml_tensor * cond_video,
    struct ggml_tensor * cond_audio,
    float timestep
) {
    return ltx2_denoise_step_cond(ctx, vid_latent, aud_latent, cond_video, cond_audio,
                                  timestep, 0);
}

bool ltx2_denoise_step(
    struct ltx2_ctx * ctx,
    struct ggml_tensor * vid_latent,
    struct ggml_tensor * aud_latent,
    int timestep
) {
    if (!ctx) { return false; }
    return ltx2_denoise_step_full(ctx, vid_latent, aud_latent, nullptr, nullptr,
                                  (float) timestep / 1000.0f);
}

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
    struct ggml_tensor ** out_aud_taps
) {
    if (!m || !ctx || !aux || !vid_latent || !aud_latent || !out_vid || !out_aud) {
        return false;
    }
    const struct ltx2_config & c = m->cfg;
    const int width  = (int) vid_latent->ne[1];
    const int height = (int) vid_latent->ne[2];
    const int frames = (int) vid_latent->ne[3];
    if (vid_latent->ne[0] != c.in_channels || aud_latent->ne[0] != c.in_channels ||
        width <= 0 || height <= 0 || frames <= 0) {
        return false;
    }
    if (n_cond_latent_frames < 0 || (n_cond_latent_frames > 0 && n_cond_latent_frames >= frames)) {
        return false;
    }

    const int64_t seq_v = (int64_t) width * height * frames;
    const int64_t seq_a = ggml_nelements(aud_latent) / c.in_channels;
    const int64_t dim_v = (int64_t) c.num_attention_heads * c.attention_head_dim;
    const int64_t dim_a = (int64_t) c.audio_num_attention_heads * c.audio_attention_head_dim;
    const int64_t n_cond_tok = (int64_t) n_cond_latent_frames * width * height;

    struct ltx2_rope rope[2] = {};
    struct ltx2_rope ca_rope[2] = {};
    {
        std::vector<float> coords((size_t) seq_v * 3);
        std::vector<float> acoords((size_t) seq_a);
        ltx2_video_grid_coords(coords.data(), frames, height, width, &c, 32, 8, 24.0f);
        ltx2_audio_grid_coords(acoords.data(), (int) seq_a, &c, 4, 160, 16000);
        if (!ltx2_build_av_rope_coords(aux, rope, coords.data(), acoords.data(),
                                       (int) seq_v, (int) seq_a, (int) dim_v, (int) dim_a,
                                       c.positional_embedding_max_pos,
                                       c.audio_positional_embedding_max_pos,
                                       c.positional_embedding_theta)) {
            return false;
        }
        std::vector<float> vtime((size_t) seq_v);
        for (int64_t p = 0; p < seq_v; p++) { vtime[(size_t) p] = coords[(size_t) p * 3 + 0]; }
        const float ca_max = fmaxf(c.positional_embedding_max_pos[0], c.audio_positional_embedding_max_pos);
        if (!ltx2_build_ca_rope_coords(aux, ca_rope, vtime.data(), acoords.data(),
                                       (int) seq_v, (int) seq_a,
                                       c.audio_cross_attention_dim, ca_max,
                                       c.positional_embedding_theta)) {
            return false;
        }
        rope[0].pairing    = (enum ltx2_rope_pairing) m->rope_pairing;
        rope[1].pairing    = (enum ltx2_rope_pairing) m->rope_pairing;
        ca_rope[0].pairing = (enum ltx2_rope_pairing) m->rope_pairing;
        ca_rope[1].pairing = (enum ltx2_rope_pairing) m->rope_pairing;
    }

    struct ggml_tensor * sin_main = ggml_new_tensor_2d(aux, GGML_TYPE_F32, 256, 1);
    struct ggml_tensor * sin_av   = ggml_new_tensor_2d(aux, GGML_TYPE_F32, 256, 1);
    ltx2_fill_timestep_embedding((float *) sin_main->data, 256, timestep * c.timestep_scale_multiplier);
    ltx2_fill_timestep_embedding((float *) sin_av->data,   256, timestep * c.av_ca_timestep_scale_multiplier);
    struct ggml_tensor * sin_main_c = nullptr;
    if (n_cond_tok > 0) {
        sin_main_c = ggml_new_tensor_2d(aux, GGML_TYPE_F32, 256, 1);
        ltx2_fill_timestep_embedding((float *) sin_main_c->data, 256, 0.0f);
    }

    struct ggml_tensor * e_v      = ltx2_adaln_emb(ctx, m->ad_v,         sin_main);
    struct ggml_tensor * e_a      = ltx2_adaln_emb(ctx, m->ad_a,         sin_main);
    struct ggml_tensor * e_pv     = ltx2_adaln_emb(ctx, m->ad_pv,        sin_main);
    struct ggml_tensor * e_pa     = ltx2_adaln_emb(ctx, m->ad_pa,        sin_main);
    struct ggml_tensor * e_avv_ss = ltx2_adaln_emb(ctx, m->ad_av_v_ss,   sin_av);
    struct ggml_tensor * e_avv_g  = ltx2_adaln_emb(ctx, m->ad_av_v_gate, sin_av);
    struct ggml_tensor * e_ava_ss = ltx2_adaln_emb(ctx, m->ad_av_a_ss,   sin_av);
    struct ggml_tensor * e_ava_g  = ltx2_adaln_emb(ctx, m->ad_av_a_gate, sin_av);

    struct ggml_tensor * e_v_c = nullptr, * o_v_c = nullptr;
    if (sin_main_c) {
        e_v_c = ltx2_adaln_emb(ctx, m->ad_v, sin_main_c);
        o_v_c = ggml_reshape_2d(ctx, ltx2_adaln_out(ctx, m->ad_v, e_v_c), dim_v, 9);
    }

    struct ggml_tensor * o_v   = ggml_reshape_2d(ctx, ltx2_adaln_out(ctx, m->ad_v,  e_v),  dim_v, 9);
    struct ggml_tensor * o_a   = ggml_reshape_2d(ctx, ltx2_adaln_out(ctx, m->ad_a,  e_a),  dim_a, 9);
    struct ggml_tensor * o_pv  = ggml_reshape_2d(ctx, ltx2_adaln_out(ctx, m->ad_pv, e_pv), dim_v, 2);
    struct ggml_tensor * o_pa  = ggml_reshape_2d(ctx, ltx2_adaln_out(ctx, m->ad_pa, e_pa), dim_a, 2);
    struct ggml_tensor * o_avv = ggml_concat(ctx,
        ggml_reshape_2d(ctx, ltx2_adaln_out(ctx, m->ad_av_v_ss,   e_avv_ss), dim_v, 4),
        ggml_reshape_2d(ctx, ltx2_adaln_out(ctx, m->ad_av_v_gate, e_avv_g),  dim_v, 1), 1);
    struct ggml_tensor * o_ava = ggml_concat(ctx,
        ggml_reshape_2d(ctx, ltx2_adaln_out(ctx, m->ad_av_a_ss,   e_ava_ss), dim_a, 4),
        ggml_reshape_2d(ctx, ltx2_adaln_out(ctx, m->ad_av_a_gate, e_ava_g),  dim_a, 1), 1);

    struct ggml_tensor * v = ltx2_linear(ctx,
        ggml_reshape_2d(ctx, vid_latent, c.in_channels, seq_v), m->patchify_w, m->patchify_b);
    struct ggml_tensor * a = ltx2_linear(ctx,
        ggml_reshape_2d(ctx, aud_latent, c.in_channels, seq_a), m->audio_patchify_w, m->audio_patchify_b);

    static const int SH[3] = { 0, 3, 6 };
    static const int SC[3] = { 1, 4, 7 };
    static const int GA[3] = { 2, 5, 8 };
    static const int TRI_SELF = 0, TRI_FF = 1, TRI_CROSS = 2;

    int q_sh = 0, q_sc = 1, kv_sh = 2, kv_sc = 3;
    switch (m->a2v_slice_order) {
        case LTX2_A2V_KV_SHIFT_SCALE_THEN_Q: q_sh = 2; q_sc = 3; kv_sh = 0; kv_sc = 1; break;
        case LTX2_A2V_Q_SCALE_SHIFT_THEN_KV: q_sh = 1; q_sc = 0; kv_sh = 3; kv_sc = 2; break;
        default: break;
    }

    const float step_sparse_topk = ltx2_resolve_step_sparse_topk(
        timestep, m->sched.sampler, m->taylor_profile);

    const struct ltx2_block_weights * blks = blocks_override ? blocks_override : m->blocks.data();
    for (int i = 0; i < c.num_layers; i++) {
        const bool layer_allow_sparse = (step_sparse_topk < 0.999f) &&
            (c.num_layers < 24 || (i >= 8 && i < c.num_layers - 8));
        ltx2_sparse_step_scope layer_sparse_guard(layer_allow_sparse, step_sparse_topk);

        struct ggml_tensor * m9v = ggml_add(ctx, m->t_ss[(size_t) i],    o_v);
        struct ggml_tensor * m9a = ggml_add(ctx, m->t_ass[(size_t) i],   o_a);
        struct ggml_tensor * m2v = ggml_add(ctx, m->t_pss[(size_t) i],   o_pv);
        struct ggml_tensor * m2a = ggml_add(ctx, m->t_apss[(size_t) i],  o_pa);
        struct ggml_tensor * m5v = ggml_add(ctx, m->t_a2v_v[(size_t) i], o_avv);
        struct ggml_tensor * m5a = ggml_add(ctx, m->t_a2v_a[(size_t) i], o_ava);

        struct ltx2_modulation mod = {};
        if (o_v_c) {
            struct ggml_tensor * m9c = ggml_add(ctx, m->t_ss[(size_t) i], o_v_c);
            struct ltx2_mod3 * tc[3] = {};
            tc[TRI_SELF]  = &mod.video_cond.self_attn;
            tc[TRI_FF]    = &mod.video_cond.ff;
            tc[TRI_CROSS] = &mod.video_cond.cross_attn;
            for (int k = 0; k < 3; k++) {
                tc[k]->shift = ltx2_col(ctx, m9c, SH[k]);
                tc[k]->scale = ltx2_col(ctx, m9c, SC[k]);
                tc[k]->gate  = ltx2_col(ctx, m9c, GA[k]);
            }
            mod.n_cond_tokens  = n_cond_tok;
            mod.n_cond_ranges  = 1;
            mod.cond_tok_f0[0] = 0;
            mod.cond_tok_f1[0] = n_cond_tok;
        }
        struct { struct ltx2_stream_modulation * s; struct ggml_tensor * t9, * t2, * t5; } sm[2] = {
            { &mod.video, m9v, m2v, m5v },
            { &mod.audio, m9a, m2a, m5a },
        };
        for (auto & e : sm) {
            struct ltx2_mod3 * tri[3] = {};
            tri[TRI_SELF]  = &e.s->self_attn;
            tri[TRI_FF]    = &e.s->ff;
            tri[TRI_CROSS] = &e.s->cross_attn;
            for (int k = 0; k < 3; k++) {
                tri[k]->shift = ltx2_col(ctx, e.t9, SH[k]);
                tri[k]->scale = ltx2_col(ctx, e.t9, SC[k]);
                tri[k]->gate  = ltx2_col(ctx, e.t9, GA[k]);
            }
            e.s->prompt.shift = ltx2_col(ctx, e.t2, 0);
            e.s->prompt.scale = ltx2_col(ctx, e.t2, 1);
            e.s->av_a2v.shift = ltx2_col(ctx, e.t5, q_sh);
            e.s->av_a2v.scale = ltx2_col(ctx, e.t5, q_sc);
            e.s->av_v2a.shift = ltx2_col(ctx, e.t5, kv_sh);
            e.s->av_v2a.scale = ltx2_col(ctx, e.t5, kv_sc);
            e.s->av_gate      = ltx2_col(ctx, e.t5, 4);
        }

        struct ltx2_block_weights bw = blks[i];
        bw.use_flash_attn = use_flash_attn;
        ltx2_build_av_block_ca(ctx, &v, &a, cond_video, cond_audio, &bw, &mod, rope, ca_rope);
        if (!v || !a) { return false; }
        if (out_vid_taps) { out_vid_taps[i] = v; }
        if (out_aud_taps) { out_aud_taps[i] = a; }
    }

    auto finish = [&](struct ggml_tensor * x, struct ggml_tensor * table,
                      struct ggml_tensor * emb, struct ggml_tensor * w, struct ggml_tensor * b,
                      struct ggml_tensor * emb_c = nullptr, int64_t nc = 0) {
        struct ggml_tensor * mo = ggml_add(ctx, table, emb);
        struct ggml_tensor * h  = ggml_norm(ctx, x, 1e-6f);
        if (emb_c && nc > 0 && nc < h->ne[1]) {
            struct ltx2_cond_span sp_out = {};
            sp_out.nc = nc; sp_out.nr = 1; sp_out.f0[0] = 0; sp_out.f1[0] = nc;
            struct ggml_tensor * mcol = ggml_add(ctx, table, emb_c);
            const struct ltx2_mod2 n2 = { ltx2_col(ctx, mo,   0), ltx2_col(ctx, mo,   1) };
            const struct ltx2_mod2 c2 = { ltx2_col(ctx, mcol, 0), ltx2_col(ctx, mcol, 1) };
            h = ltx2_split_affine_span(ctx, h, &n2, &c2, &sp_out);
        } else {
            h = ggml_add(ctx, h, ggml_mul(ctx, h, ltx2_col(ctx, mo, 1)));
            h = ggml_add(ctx, h, ltx2_col(ctx, mo, 0));
        }
        return ltx2_linear(ctx, h, w, b);
    };

    struct ggml_tensor * pv = finish(v, m->out_ss,       e_v, m->proj_out_w,       m->proj_out_b, e_v_c, n_cond_tok);
    struct ggml_tensor * pa = finish(a, m->audio_out_ss, e_a, m->audio_proj_out_w, m->audio_proj_out_b);
    *out_vid = ggml_reshape_4d(ctx, pv, c.out_channels, width, height, frames);
    *out_aud = ggml_reshape_2d(ctx, pa, c.audio_out_channels, seq_a);
    return true;
}

// ---------------------------------------------------------------------------
// TaylorSeer Step Forecasting (Video + Synchronized Audio DiT Residuals)
// ---------------------------------------------------------------------------

namespace {

static constexpr int LTX2_TAYLOR_MAX_HISTORY = 4; // Order 3 uses up to 4 exact knots

static bool ltx2_ieq(const char * a, const char * b) {
    if (!a || !b) { return false; }
    while (*a && *b) {
        if (std::tolower((unsigned char) *a) != std::tolower((unsigned char) *b)) {
            return false;
        }
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

} // namespace

struct ltx2_taylor_state {
    struct ltx2_taylor_config cfg = { LTX2_TAYLOR_OFF, 0, 1 };
    int    n_steps            = 0;
    int    last_computed_step = -1;
    int    history_count      = 0;
    size_t video_elems        = 0;
    size_t audio_elems        = 0;

    int   steps_computed     = 0;
    int   steps_extrapolated = 0;

    // Chronological ring buffer of the last up to 4 exact step knots (index 0 = oldest)
    float t_knots[LTX2_TAYLOR_MAX_HISTORY] = {};
    int   step_knots[LTX2_TAYLOR_MAX_HISTORY] = {};
    std::vector<float> video_hist[LTX2_TAYLOR_MAX_HISTORY];
    std::vector<float> audio_hist[LTX2_TAYLOR_MAX_HISTORY];
};

bool ltx2_taylor_profile_from_str(const char * name, enum ltx2_taylor_profile * out) {
    if (!name || !name[0] || !out) {
        return false;
    }
    if (ltx2_ieq(name, "off") || ltx2_ieq(name, "none") || ltx2_ieq(name, "0")) {
        *out = LTX2_TAYLOR_OFF;
        return true;
    }
    if (ltx2_ieq(name, "quality")) {
        *out = LTX2_TAYLOR_QUALITY;
        return true;
    }
    if (ltx2_ieq(name, "balanced")) {
        *out = LTX2_TAYLOR_BALANCED;
        return true;
    }
    if (ltx2_ieq(name, "turbo")) {
        *out = LTX2_TAYLOR_TURBO;
        return true;
    }
    return false;
}

const char * ltx2_taylor_profile_name(enum ltx2_taylor_profile profile) {
    switch (profile) {
        case LTX2_TAYLOR_OFF:      return "off";
        case LTX2_TAYLOR_QUALITY:  return "quality";
        case LTX2_TAYLOR_BALANCED: return "balanced";
        case LTX2_TAYLOR_TURBO:    return "turbo";
        default:                   return "off";
    }
}

enum ltx2_taylor_profile ltx2_taylor_profile_from_env(void) {
    const char * env = std::getenv("LLAMA_LTX2_TAYLOR_PROFILE");
    enum ltx2_taylor_profile prof = LTX2_TAYLOR_OFF;
    if (env && env[0] && ltx2_taylor_profile_from_str(env, &prof)) {
        return prof;
    }
    return LTX2_TAYLOR_OFF;
}

struct ltx2_taylor_config ltx2_taylor_config_for_profile(enum ltx2_taylor_profile profile) {
    switch (profile) {
        case LTX2_TAYLOR_QUALITY:  return { LTX2_TAYLOR_QUALITY,  2, 2 };
        case LTX2_TAYLOR_BALANCED: return { LTX2_TAYLOR_BALANCED, 2, 3 };
        case LTX2_TAYLOR_TURBO:    return { LTX2_TAYLOR_TURBO,    3, 4 };
        case LTX2_TAYLOR_OFF:
        default:                   return { LTX2_TAYLOR_OFF,      0, 1 };
    }
}

struct ltx2_taylor_config ltx2_taylor_config_make(int order, int interval) {
    struct ltx2_taylor_config cfg = { LTX2_TAYLOR_OFF, 0, 1 };
    if (order <= 0 || interval <= 1) {
        return cfg;
    }
    if (order > 3) { order = 3; }
    cfg.order    = order;
    cfg.interval = interval;
    if (order == 2 && interval == 2)      { cfg.profile = LTX2_TAYLOR_QUALITY; }
    else if (order == 2 && interval == 3) { cfg.profile = LTX2_TAYLOR_BALANCED; }
    else if (order == 3 && interval >= 4) { cfg.profile = LTX2_TAYLOR_TURBO; }
    else                                  { cfg.profile = LTX2_TAYLOR_BALANCED; }
    return cfg;
}

void ltx2_set_taylor_profile(struct ltx2_ctx * ctx, enum ltx2_taylor_profile profile) {
    if (!ctx) { return; }
    ctx->taylor_profile = profile;
}

enum ltx2_taylor_profile ltx2_taylor_profile_of(const struct ltx2_ctx * ctx) {
    if (!ctx) { return ltx2_taylor_profile_from_env(); }
    return ctx->taylor_profile;
}

struct ltx2_taylor_telemetry ltx2_taylor_telemetry_of(const struct ltx2_ctx * ctx) {
    if (!ctx) { return { 0, 0, 0, 1.0f }; }
    return ctx->last_taylor_telemetry;
}

void ltx2_set_taylor_telemetry(struct ltx2_ctx * ctx, struct ltx2_taylor_telemetry telemetry) {
    if (!ctx) { return; }
    ctx->last_taylor_telemetry = telemetry;
}

int ltx2_convrot_block_of(const struct ltx2_ctx * ctx) {
    return ctx ? ctx->convrot_block : 0;
}

bool ltx2_taylor_step(struct ltx2_taylor_state * st,
                      int step, float t_coord,
                      float * vid_vel, size_t n_vid,
                      float * aud_vel, size_t n_aud,
                      ltx2_denoise_eval_fn eval_fn,
                      void * user_data,
                      bool * was_extrapolated_out) {
    if (!eval_fn) { return false; }
    if (st && !ltx2_taylor_state_should_compute(st, step)) {
        if (ltx2_taylor_state_forecast(st, step, t_coord, vid_vel, n_vid, aud_vel, n_aud)) {
            if (was_extrapolated_out) { *was_extrapolated_out = true; }
            return true;
        }
    }
    if (was_extrapolated_out) { *was_extrapolated_out = false; }
    if (!eval_fn(step, t_coord, vid_vel, n_vid, aud_vel, n_aud, user_data)) {
        return false;
    }
    if (st) {
        return ltx2_taylor_state_record(st, step, t_coord, vid_vel, n_vid, aud_vel, n_aud);
    }
    return true;
}

bool ltx2_taylor_should_compute(const struct ltx2_taylor_config * cfg,
                                int step, int n_steps, int last_computed_step) {
    if (!cfg || cfg->order <= 0 || cfg->interval <= 1) {
        return true;
    }
    if (step <= 0 || step == 1) {
        return true; // Strict anchor invariant: step 0 and step 1
    }
    // Distilled / short schedules (n_steps <= 12, e.g. 8-step LinearQuadratic):
    //   - turbo (interval >= 4): compute 4 exact anchors {0, 1, 5, 7} (2.00x DiT
    //     speedup from TaylorSeer alone). When stacked with GPU block-sparse
    //     attention (LLAMA_LTX2_SPARSE_ATTN=1), also anchor step n_steps - 2
    //     (step 6, dt = 0.3031 = 30.3% of the trajectory) so 5/8 full steps
    //     {0, 1, 5, 6, 7} run exact DiT (~1.65-1.75x DiT speedup) and sparse
    //     approximation error at step 5 is never amplified by Taylor extrapolation.
    //   - quality / balanced: compute exact anchors at steps 0, 1, 2 and the final
    //     two refinement steps (n_steps - 2, n_steps - 1) for maximum fidelity.
    if (n_steps > 0 && n_steps <= 12) {
        if (cfg->interval >= 4) {
            if (step >= n_steps - 1) {
                return true; // Strict anchor invariant: final refinement step (n_steps - 1)
            }
            if (ltx2_sparse_attn_env_enabled() && step >= n_steps - 2) {
                return true; // Stacked turbo+sparse late anchor (avoids extrapolating across 30% dt jump)
            }
        } else {
            if (step <= 2) {
                return true;
            }
            if (step >= n_steps - 2) {
                return true;
            }
        }
    } else {
        if (cfg->order >= 3 && step == 2) {
            return true; // Strict anchor invariant: step 2 for order 3 on full schedules
        }
        if (n_steps > 0 && step >= n_steps - 1) {
            return true; // Strict anchor invariant: final refinement step (n_steps - 1)
        }
    }
    if (last_computed_step < 0) {
        return true;
    }
    return (step - last_computed_step) >= cfg->interval;
}

bool ltx2_taylor_compute_weights(const float * t_knots, int n_knots, float t_target, float * weights_out) {
    if (!t_knots || !weights_out || n_knots < 1 || n_knots > LTX2_TAYLOR_MAX_HISTORY) {
        return false;
    }
    if (n_knots == 1) {
        weights_out[0] = 1.0f;
        return true;
    }
    // Exact Lagrange/Newton basis weights for the degree-(n_knots-1) Taylor/Newton
    // interpolating polynomial passing through (t_knots[j], y_j).
    // For uniform knot spacing h this is algebraically identical to the backward
    // finite-difference Taylor expansion sum_{k=0}^{p} (f^(k) / k!) * dt^k, and
    // for non-uniform sigma schedules it remains exact on degree <= p polynomials.
    for (int j = 0; j < n_knots; ++j) {
        double num = 1.0;
        double den = 1.0;
        for (int k = 0; k < n_knots; ++k) {
            if (k == j) { continue; }
            const double diff = (double) t_knots[j] - (double) t_knots[k];
            if (std::fabs(diff) < 1e-12) {
                return false;
            }
            num *= ((double) t_target - (double) t_knots[k]);
            den *= diff;
        }
        weights_out[j] = (float) (num / den);
    }
    return true;
}

struct ltx2_taylor_state * ltx2_taylor_state_create(struct ltx2_taylor_config cfg,
                                                    int n_steps,
                                                    size_t video_elems,
                                                    size_t audio_elems) {
    if (n_steps < 1) {
        return nullptr;
    }
    auto * st = new (std::nothrow) ltx2_taylor_state();
    if (!st) {
        return nullptr;
    }
    st->cfg         = cfg;
    st->n_steps     = n_steps;
    st->video_elems = video_elems;
    st->audio_elems = audio_elems;
    for (int i = 0; i < LTX2_TAYLOR_MAX_HISTORY; ++i) {
        st->video_hist[i].resize(video_elems, 0.0f);
        st->audio_hist[i].resize(audio_elems, 0.0f);
    }
    if (cfg.order > 0) {
        g_tl_taylor_hint = { st, cfg.profile, n_steps, -1 };
    }
    return st;
}

void ltx2_taylor_state_free(struct ltx2_taylor_state * st) {
    if (st && g_tl_taylor_hint.owner == st) {
        g_tl_taylor_hint = {};
    }
    delete st;
}

void ltx2_taylor_state_reset(struct ltx2_taylor_state * st, int n_steps) {
    if (!st) { return; }
    st->n_steps            = n_steps;
    st->last_computed_step = -1;
    st->history_count      = 0;
    st->steps_computed     = 0;
    st->steps_extrapolated = 0;
    if (g_tl_taylor_hint.owner == st) {
        g_tl_taylor_hint.n_steps           = n_steps;
        g_tl_taylor_hint.last_checked_step = -1;
    }
}

bool ltx2_taylor_state_should_compute(const struct ltx2_taylor_state * st, int step) {
    if (!st) { return true; }
    if (st->cfg.order > 0) {
        g_tl_taylor_hint = { st, st->cfg.profile, st->n_steps, step };
    }
    if (st->history_count < 2) {
        return true;
    }
    return ltx2_taylor_should_compute(&st->cfg, step, st->n_steps, st->last_computed_step);
}

bool ltx2_taylor_state_record(struct ltx2_taylor_state * st,
                              int step, float t_coord,
                              const float * video_res, size_t n_video,
                              const float * audio_res, size_t n_audio) {
    if (!st || (n_video > 0 && !video_res) || (n_audio > 0 && !audio_res)) {
        return false;
    }
    if (n_video != st->video_elems || n_audio != st->audio_elems) {
        return false;
    }

    const int max_keep = std::min(LTX2_TAYLOR_MAX_HISTORY, std::max(1, st->cfg.order + 1));
    int slot = st->history_count;
    if (slot >= max_keep) {
        // Shift ring buffer left to keep chronological order [oldest .. newest]
        for (int i = 0; i < max_keep - 1; ++i) {
            st->t_knots[i]    = st->t_knots[i + 1];
            st->step_knots[i] = st->step_knots[i + 1];
            st->video_hist[i].swap(st->video_hist[i + 1]);
            st->audio_hist[i].swap(st->audio_hist[i + 1]);
        }
        slot = max_keep - 1;
    } else {
        st->history_count++;
    }

    st->t_knots[slot]    = t_coord;
    st->step_knots[slot] = step;
    if (n_video > 0) {
        std::memcpy(st->video_hist[slot].data(), video_res, n_video * sizeof(float));
    }
    if (n_audio > 0) {
        std::memcpy(st->audio_hist[slot].data(), audio_res, n_audio * sizeof(float));
    }
    st->last_computed_step = step;
    st->steps_computed++;
    return true;
}

bool ltx2_taylor_state_forecast(struct ltx2_taylor_state * st,
                                int step, float t_coord,
                                float * video_out, size_t n_video,
                                float * audio_out, size_t n_audio) {
    if (!st || (n_video > 0 && !video_out) || (n_audio > 0 && !audio_out)) {
        return false;
    }
    if (n_video != st->video_elems || n_audio != st->audio_elems) {
        return false;
    }
    if (ltx2_taylor_state_should_compute(st, step)) {
        return false; // Caller must compute exact DiT step on anchor / refresh steps
    }

    const int max_avail = std::min(st->history_count, st->cfg.order + 1);
    if (max_avail < 2) {
        return false;
    }

    auto compute_damped_first_order = [](float t_prev, float t_last, float t_target, float * w_out) {
        const double dt_knot = (double) t_last - (double) t_prev;
        if (std::fabs(dt_knot) < 1e-12) {
            w_out[0] = 0.0f;
            w_out[1] = 1.0f;
            return;
        }
        const double r = ((double) t_target - (double) t_last) / dt_knot;
        // Smoothly bounded sigma-aware damping: stays strictly inside (-1, +1) even
        // across 10x+ LinearQuadratic sigma jumps, keeping Lebesgue norm < 3.0.
        const double r_eff = (0.5 * r) / (1.0 + 0.5 * std::fabs(r));
        w_out[0] = (float) (-r_eff);
        w_out[1] = (float) (1.0 + r_eff);
    };

    const float t_prev = st->t_knots[st->history_count - 2];
    const float t_last = st->t_knots[st->history_count - 1];
    const double dt_knot_last = (double) t_last - (double) t_prev;
    const double step_ratio = (std::fabs(dt_knot_last) > 1e-12)
        ? std::fabs(((double) t_coord - (double) t_last) / dt_knot_last)
        : 1e9;

    int   n_knots = max_avail;
    int   offset  = st->history_count - n_knots;
    float weights[LTX2_TAYLOR_MAX_HISTORY] = {};

    const bool short_schedule = (st->n_steps > 0 && st->n_steps <= 12);
    if (short_schedule) {
        // Distilled / short schedules (n_steps <= 12): always use damped sigma-aware
        // 1st-order extrapolation over the two most recent anchors.
        n_knots = 2;
        offset  = st->history_count - 2;
        compute_damped_first_order(t_prev, t_last, t_coord, weights);
    } else {
        // Full schedules (n_steps > 12): use exact sigma-aware Newton/Lagrange weights
        // on well-conditioned knots, automatically downgrading order and damping if a
        // non-uniform sigma jump (e.g. LinearQuadratic knee) blows up the Lebesgue norm.
        bool weights_ok = false;
        while (n_knots >= 2) {
            offset = st->history_count - n_knots;
            if (ltx2_taylor_compute_weights(st->t_knots + offset, n_knots, t_coord, weights)) {
                double lebesgue = 0.0;
                for (int k = 0; k < n_knots; ++k) {
                    lebesgue += std::fabs((double) weights[k]);
                }
                const double max_lebesgue = (n_knots >= 4) ? 60.0 : (n_knots == 3 ? 25.0 : 7.0);
                if (step_ratio <= 3.0 && lebesgue <= max_lebesgue) {
                    weights_ok = true;
                    break;
                }
            }
            if (n_knots == 2) {
                break;
            }
            n_knots--;
        }
        if (!weights_ok) {
            n_knots = 2;
            offset  = st->history_count - 2;
            compute_damped_first_order(t_prev, t_last, t_coord, weights);
        }
    }

    auto calc_rms = [](const float * ptr, size_t n, bool & all_finite) -> double {
        all_finite = true;
        if (!ptr || n == 0) { return 0.0; }
        double ss = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const float v = ptr[i];
            if (!std::isfinite(v)) {
                all_finite = false;
                return 0.0;
            }
            ss += (double) v * (double) v;
        }
        return std::sqrt(ss / (double) n);
    };

    // Per-step RMS trust-region guard relative to the last computed anchor velocity:
    //   - if non-finite or rms_extrap > 1.60 * rms_anchor -> reject & fall back to exact step
    //   - if rms_extrap > clamp_mult * rms_anchor -> smoothly clamp (1.20x on distilled
    //     n_steps <= 12 schedules, 1.25x on full schedules)
    const double clamp_mult = short_schedule ? 1.20 : 1.25;
    auto enforce_trust_region = [&](float * pred, const float * anchor, size_t n) -> bool {
        if (n == 0) { return true; }
        bool pred_ok = true, anc_ok = true;
        const double rms_pred = calc_rms(pred, n, pred_ok);
        if (!pred_ok) { return false; }
        const double rms_anc  = calc_rms(anchor, n, anc_ok);
        if (!anc_ok || rms_anc <= 1e-6) { return true; }
        if (rms_pred > 1.60 * rms_anc) {
            return false;
        }
        if (rms_pred > clamp_mult * rms_anc) {
            const float s = (float) ((clamp_mult * rms_anc) / rms_pred);
            for (size_t i = 0; i < n; ++i) {
                pred[i] *= s;
            }
        }
        return true;
    };

    const int last_idx = st->history_count - 1;

    // Extrapolate video residual stream
    if (n_video > 0) {
        const float * vptrs[LTX2_TAYLOR_MAX_HISTORY];
        for (int k = 0; k < n_knots; ++k) {
            vptrs[k] = st->video_hist[offset + k].data();
        }
        for (size_t i = 0; i < n_video; ++i) {
            double acc = 0.0;
            for (int k = 0; k < n_knots; ++k) {
                acc += (double) weights[k] * (double) vptrs[k][i];
            }
            video_out[i] = (float) acc;
        }
        if (!enforce_trust_region(video_out, st->video_hist[last_idx].data(), n_video)) {
            return false;
        }
    }

    // Extrapolate synchronized audio residual stream using the exact same knot weights
    if (n_audio > 0) {
        const float * aptrs[LTX2_TAYLOR_MAX_HISTORY];
        for (int k = 0; k < n_knots; ++k) {
            aptrs[k] = st->audio_hist[offset + k].data();
        }
        if (!ltx2_audio_taylor_extrapolate(aptrs, weights, n_knots, n_audio, audio_out)) {
            return false;
        }
        if (!enforce_trust_region(audio_out, st->audio_hist[last_idx].data(), n_audio)) {
            return false;
        }
    }

    st->steps_extrapolated++;
    return true;
}

struct ltx2_taylor_telemetry ltx2_taylor_state_telemetry(const struct ltx2_taylor_state * st) {
    struct ltx2_taylor_telemetry t = { 0, 0, 0, 1.0f };
    if (!st) { return t; }
    t.n_steps            = st->n_steps;
    t.steps_computed     = st->steps_computed;
    t.steps_extrapolated = st->steps_extrapolated;
    const int total      = st->steps_computed + st->steps_extrapolated;
    t.effective_speedup_est = (st->steps_computed > 0 && total > 0)
        ? ((float) total / (float) st->steps_computed)
        : 1.0f;
    return t;
}
