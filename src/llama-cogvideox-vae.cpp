// CogVideoX causal 3-D VAE decoder.
//
// Reference: diffusers 0.40 `AutoencoderKLCogVideoX` / `CogVideoXDecoder3D`,
// pinned per-stage by `test-cogvideox-vae` against the nine golden blobs in
// the CogVideoX reference VAE dumps.
//
// THREE THINGS THIS DECODER IS, EACH OF WHICH IS A TRAP IF YOU ASSUME
// OTHERWISE:
//
//  1. **Time-causal.** Every 3x3x3 convolution pads `k_t - 1 = 2` frames on the
//     LEFT ONLY, and the pad value is frame 0 repeated -- not zeros. Padding
//     symmetrically, or with zeros, is a decoder that runs and is wrong.
//
//  2. **Conditioned on the latent, everywhere.** `CogVideoXSpatialNorm3D` is
//     not a GroupNorm. It is GroupNorm(32, eps 1e-6) of the feature map,
//     rescaled by `conv_y(zq)` and shifted by `conv_b(zq)`, where `zq` is the
//     ORIGINAL latent resized to the feature map's (T, H, W). Every resnet in
//     the decoder and `norm_out` take it. The latent is therefore live all the
//     way to the last layer; it is not consumed by `conv_in`.
//
//  3. **Chunked, and the chunking is SEMANTIC.** `_decode` runs the decoder in
//     batches of `num_latent_frames_batch_size = 2` latent frames carrying a
//     conv cache. That is NOT an optimisation over a single-shot decode --
//     round 1 measured chunked vs single-shot at max|diff| 5.6e-02 for LF=6,
//     because the temporal upsampler's "first frame is special" rule fires per
//     chunk on a different frame count. Reproducing the reference means
//     reproducing the chunking.
//
// Layout convention: a video tensor is the ggml 4-D [W, H, T, C] with W
// fastest and batch fixed at 1. That is byte-for-byte a contiguous torch
// (1, C, T, H, W), which is what makes the golden blobs comparable with no
// permute on either side.

#include "llama-video-diffusion.h"
#include "llama-vae.h"   // llama_vae_conv3d_chunk_rows
#include "llama-cogvideox-backend.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

// ── weights ────────────────────────────────────────────────────────────────

namespace {

// A CogVideoXCausalConv3d: one weight in ggml_conv_3d's own kernel layout
// ([KW, KH, KD, IC*OC], written that way by convert_cogvideox_to_gguf.py) and
// one bias. `k_t` is read off the weight rather than stored, because the
// temporal kernel size is what decides whether this site is causal at all.
struct cvvae_conv3d {
    struct ggml_tensor * w = nullptr;
    struct ggml_tensor * b = nullptr;
    int64_t ic = 0;
};

// CogVideoXSpatialNorm3D: an affine GroupNorm plus two 1x1x1 convolutions of
// the latent. The two convs are `CogVideoXCausalConv3d(k=1)`, which is causal
// in name only -- k_t == 1 prepends nothing and mixes no frames.
struct cvvae_spatial_norm {
    struct ggml_tensor * norm_w = nullptr;
    struct ggml_tensor * norm_b = nullptr;
    cvvae_conv3d conv_y;
    cvvae_conv3d conv_b;
};

struct cvvae_resnet {
    cvvae_spatial_norm norm1;
    cvvae_spatial_norm norm2;
    cvvae_conv3d conv1;
    cvvae_conv3d conv2;
    // Present only where the channel count changes. It is a PLAIN 1x1x1
    // Conv3d (`CogVideoXSafeConv3d`), not a causal one -- the checkpoint name
    // is `conv_shortcut.weight`, with no `.conv.` segment, and that difference
    // is load-bearing: a causal shortcut would prepend frames.
    cvvae_conv3d shortcut;
    bool has_shortcut = false;
};

struct cvvae_up_block {
    std::vector<cvvae_resnet> resnets;
    // CogVideoXUpsample3D's trailing conv is a 2-D Conv2d applied per frame,
    // not a 3-D one. Layout [KW, KH, IC, OC].
    struct ggml_tensor * up_w = nullptr;
    struct ggml_tensor * up_b = nullptr;
    bool has_upsample    = false;
    bool compress_time   = false;
};

}  // namespace

struct llama_cogvideo_vae_ctx {
    struct ggml_context * ctx_weights = nullptr;
    ggml_backend_t        backend     = nullptr;
    ggml_backend_buffer_t buffer      = nullptr;
    std::string           backend_name;

    // Config, every field read from the GGUF. A missing KV refuses.
    int   latent_channels             = 0;
    int   out_channels                = 0;
    int   layers_per_block            = 0;
    int   norm_num_groups             = 0;
    float norm_eps                    = 0.0f;
    int   temporal_compression_ratio  = 0;
    int   spatial_compression_ratio   = 0;
    float scaling_factor              = 0.0f;
    int   frame_batch                 = 0;
    bool  invert_scale_latents        = false;
    std::vector<int> block_out_channels;

    // Bytes ONE convolution's im2col may materialise. See
    // `llama_cogvideo_vae_default_im2col_budget` for why this is not
    // zero on the CPU the way wan's and LTX-2.5's are.
    size_t im2col_budget = 0;

    cvvae_conv3d               conv_in;
    std::vector<cvvae_resnet>  mid_resnets;
    std::vector<cvvae_up_block> up_blocks;
    cvvae_spatial_norm         norm_out;
    cvvae_conv3d               conv_out;

    std::map<std::string, struct ggml_tensor *> tensors;
};

namespace {

// ── the conv cache ─────────────────────────────────────────────────────────
//
// `conv_cache` in the reference is a nested dict keyed by module path. Here it
// is a flat vector indexed by VISIT ORDER, which is equivalent for one reason
// and only one: every chunk walks the identical module tree in the identical
// order, so the n-th causal-conv site of chunk i is the n-th of chunk i+1.
// Sites with k_t == 1 take no slot at all -- the reference stores a cache for
// them and never reads it, because `fake_context_parallel_forward` only
// prepends when `kernel_size > 1`.
//
// A slot holds host floats, not a graph tensor: chunks are separate graphs and
// separate computes, so the carry has to survive between them.
struct cvvae_cache_slot {
    int64_t ne[4] = {0, 0, 0, 0};
    std::vector<float> data;
};

struct cvvae_cache {
    std::vector<cvvae_cache_slot> slots;
    std::vector<struct ggml_tensor *> in_nodes;
    std::vector<struct ggml_tensor *> out_nodes;
    int idx = 0;
    bool active = false;   // false => single-shot decode, no carry at all
};

// ── THE SPLIT-RAN COUNTER, AND WHY IT IS NOT INSTRUMENTATION ───────────────
//
// The widest height-piece count the last decode emitted. It exists because of
// a measured negative result: deriving KD with wan's `ne[2] / IC` instead of
// this converter's `ne[2]` makes per_row zero, makes the chunker return the
// full height, and DISABLES THE SPLIT ENTIRELY -- with all 71 golden and
// bit-identity checks still green, because an unsplit convolution is exactly
// what they passed on before the split existed.
//
// A bit-identity test between budgets is vacuous if no budget splits. So the
// suite asserts on this counter that a small budget really did produce many
// pieces, which is the only thing that makes the identity claim mean anything.
// TWO counters, not one: the 3-D and 2-D splits are independent code with
// independent failure modes, and a single counter HID the very regression this
// was added for. With `KD` mis-derived the 3-D convs stop splitting while the
// 2-D upsampler convs still do, so one shared maximum reads 64 pieces and the
// guard passes while the dominant term is unbounded. Measured, not reasoned:
// the merged counter passed the KD bite green.
int64_t g_cvvae_max_pieces_3d = 0;
int64_t g_cvvae_max_pieces_2d = 0;

struct ggml_tensor * cvvae_cast_f32(struct ggml_context * ctx, struct ggml_tensor * x) {
    if (!x) return nullptr;
    return x->type == GGML_TYPE_F32 ? x : ggml_cast(ctx, x, GGML_TYPE_F32);
}

// ── the bounded convolution ────────────────────────────────────────────────
//
// `ggml_conv_3d` is im2col_3d + mul_mat and it MATERIALISES the im2col: one
// row of `IC * KD * KH * KW` floats per output element. At CogVideoX's own
// default geometry the widest site in this decoder (up_block_3's first conv:
// 720x480 pixels, 9 frames in the first chunk, IC = 256, 3x3x3) wants
// **115.7 GiB in a single tensor**, which is not an allocation any machine in
// this fleet will serve. That is the blocker round 3 filed, and this is its
// fix.
//
// THE SPLIT AXIS IS OUTPUT HEIGHT, and the exactness argument is `wan`'s,
// transcribed rather than re-derived (`vae_causal_conv3d`,
// src/llama-vae.cpp): stride is 1, dilation is 1, and BOTH paddings are
// already materialised in `x` before `ggml_conv_3d` is called with p=0 -- so
// output row `h` reads input rows `[h, h + KH)` and nothing else. A piece
// covering outputs `[h0, h0 + hn)` therefore needs inputs
// `[h0, h0 + hn + KH - 1)`, and every output element is computed from exactly
// the inputs it was computed from before. There is no seam, no blend and no
// overlap-add, which is why the golden diff is the whole correctness argument:
// the split is required to be BIT-IDENTICAL, not merely close.
//
// THE ONE REAL DIFFERENCE FROM WAN AND LTX-2.5. Both of those derive the
// budget from the BACKEND and return 0 -- no ceiling -- on the CPU, because
// their bound exists to keep one Vulkan dispatch under the amdgpu compute
// ring's ~2 s timeout, and a CPU has no ring to time out. This bound is a
// MEMORY bound and it applies on every backend including the CPU, because
// 115.7 GiB is not allocatable anywhere. Reusing their backend-derived
// budget here would return 0 on the exact path that needs the cap most.
//
// Returns the whole conv when `budget` is 0 or SIZE_MAX, which is the
// pre-existing graph node for node.
struct ggml_tensor * cvvae_conv3d_bounded(struct ggml_context * ctx,
                                          struct ggml_tensor * w,
                                          struct ggml_tensor * x,
                                          int64_t IC,
                                          size_t budget) {
    // KD IS `w->ne[2]` DIRECTLY, NOT `w->ne[2] / IC`.
    //
    // wan's `vae_causal_conv3d` divides, because its GGUF stores
    // [KW, KH, IC*KD, OC] and reshapes on the way in. This converter writes
    // ggml_conv_3d's OWN layout, [KW, KH, KD, IC*OC] (see §9 of the build
    // notes -- it is what made the 5-D torch weight expressible in 4 dims at
    // all), so `ne[2]` is already KD and `ne[3]` is the merged IC*OC.
    //
    // Copying wan's expression here yields KD = 3/256 = 0, hence per_row = 0,
    // hence `llama_vae_conv3d_chunk_rows` returns the full height and THE
    // SPLIT SILENTLY NEVER RUNS -- with every golden check still green,
    // because an unsplit conv is exactly what the goldens were passing before.
    // Found by the halo bite, which fired nothing until this was fixed.
    const int64_t KW = w->ne[0], KH = w->ne[1], KD = w->ne[2];
    const int64_t OW = x->ne[0] - (KW - 1);
    const int64_t OH = x->ne[1] - (KH - 1);
    const int64_t OD = x->ne[2] - (KD - 1);
    if (OW <= 0 || OH <= 0 || OD <= 0) {
        return ggml_conv_3d(ctx, w, x, (int) IC, 1, 1, 1, 0, 0, 0, 1, 1, 1);
    }

    // One im2col ROW is IC*KD*KH*KW elements; one output ROW of the height
    // axis is OW*OD of them.
    const size_t per_row = (size_t) OW * (size_t) OD *
                           (size_t) (IC * KD * KH * KW) * ggml_type_size(w->type);

    // A SECOND, INDEPENDENT CEILING: the 32-bit index space of the GEMM this
    // conv lowers to. ggml_conv_3d becomes im2col + ggml_mul_mat, and on CUDA
    // that mul_mat is cublasSgemm with the im2col as B at `ldb = IC*KD*KH*KW`
    // and `n = OW*OH*OD` -- ints, so `n*ldb` past INT32_MAX wraps. That is what
    // aborted the Qwen-Image 3D VAE at 1024x1024 (see
    // llama_vae_conv3d_max_im2col_elements). The bound above is a MEMORY
    // bound and is 0/SIZE_MAX on some paths; this one binds regardless.
    // `llama_cogvideo_vae_conv_rows` applies both, and is what the memory
    // model and the graph-arena sizer call too.
    const int64_t chunk = llama_cogvideo_vae_conv_rows(OH, per_row, budget);
    if (chunk >= OH) {
        return ggml_conv_3d(ctx, w, x, (int) IC, 1, 1, 1, 0, 0, 0, 1, 1, 1);
    }

    struct ggml_tensor * acc = nullptr;
    for (int64_t h0 = 0; h0 < OH; h0 += chunk) {
        const int64_t hn = (chunk < OH - h0) ? chunk : (OH - h0);
        struct ggml_tensor * s = ggml_cont(ctx,
            ggml_view_4d(ctx, x, x->ne[0], hn + KH - 1, x->ne[2], x->ne[3],
                         x->nb[1], x->nb[2], x->nb[3], (size_t) h0 * x->nb[1]));
        struct ggml_tensor * p = ggml_conv_3d(ctx, w, s, (int) IC, 1, 1, 1, 0, 0, 0, 1, 1, 1);
        if (!p) return nullptr;
        acc = acc ? ggml_concat(ctx, acc, p, 1) : p;
    }
    {
        const int64_t pieces = (OH + chunk - 1) / chunk;
        if (pieces > g_cvvae_max_pieces_3d) g_cvvae_max_pieces_3d = pieces;
    }
    return acc;
}

// The same split for the upsampler's per-frame `Conv2d`. It is NOT a rounding
// correction: at the default geometry up_block_2's upsampler runs 3x3 with
// IC = 256 at 720x480x9, which is 28.6 GiB of im2col -- a third of the 3-D
// site's, and still far past any allocation. Bounding only the 3-D convs
// would move the abort rather than remove it.
//
// `ggml_conv_2d` pads internally, so the pad is hoisted out here and the op is
// called with p=0; that is what makes the height view exact, exactly as above.
struct ggml_tensor * cvvae_conv2d_bounded(struct ggml_context * ctx,
                                          struct ggml_tensor * w,
                                          struct ggml_tensor * x,
                                          size_t budget) {
    const int64_t KW = w->ne[0], KH = w->ne[1], IC = w->ne[2];
    const int64_t pw = (KW - 1) / 2, ph = (KH - 1) / 2;

    if (pw > 0 || ph > 0) {
        x = ggml_pad_ext(ctx, x, (int) pw, (int) pw, (int) ph, (int) ph, 0, 0, 0, 0);
    }
    if (!ggml_is_contiguous(x)) x = ggml_cont(ctx, x);

    const int64_t OW = x->ne[0] - (KW - 1);
    const int64_t OH = x->ne[1] - (KH - 1);
    const int64_t N  = x->ne[3];
    if (OW <= 0 || OH <= 0) {
        return ggml_conv_2d(ctx, w, x, 1, 1, 0, 0, 1, 1);
    }

    const size_t per_row = (size_t) OW * (size_t) N *
                           (size_t) (IC * KH * KW) * ggml_type_size(w->type);
    // Same index-space ceiling as the 3-D site above; ggml_conv_2d lowers to
    // im2col + mul_mat too.
    const int64_t chunk = llama_cogvideo_vae_conv_rows(OH, per_row, budget);
    if (chunk >= OH) {
        return ggml_conv_2d(ctx, w, x, 1, 1, 0, 0, 1, 1);
    }

    struct ggml_tensor * acc = nullptr;
    for (int64_t h0 = 0; h0 < OH; h0 += chunk) {
        const int64_t hn = (chunk < OH - h0) ? chunk : (OH - h0);
        struct ggml_tensor * s = ggml_cont(ctx,
            ggml_view_4d(ctx, x, x->ne[0], hn + KH - 1, x->ne[2], x->ne[3],
                         x->nb[1], x->nb[2], x->nb[3], (size_t) h0 * x->nb[1]));
        struct ggml_tensor * p = ggml_conv_2d(ctx, w, s, 1, 1, 0, 0, 1, 1);
        if (!p) return nullptr;
        acc = acc ? ggml_concat(ctx, acc, p, 1) : p;
    }
    {
        const int64_t pieces = (OH + chunk - 1) / chunk;
        if (pieces > g_cvvae_max_pieces_2d) g_cvvae_max_pieces_2d = pieces;
    }
    return acc;
}

// x: [W, H, T, C]. Returns [W, H, T, OC].
//
// The temporal front pad is `k_t - 1` frames of FRAME 0 REPEATED (or, when a
// cache slot is live, the previous chunk's last `k_t - 1` frames). ggml has no
// edge-replicate pad, so the repeat is built explicitly from a view of frame 0
// -- which is also the only formulation that stays correct when `k_t - 1`
// exceeds the chunk's own frame count.
struct ggml_tensor * cvvae_causal_conv3d(struct ggml_context * ctx,
                                         struct ggml_tensor * x,
                                         const cvvae_conv3d & c,
                                         cvvae_cache * cache,
                                         size_t budget) {
    if (!x || !c.w) return nullptr;

    const int64_t KW = c.w->ne[0];
    const int64_t KH = c.w->ne[1];
    const int64_t KD = c.w->ne[2];
    const int64_t pad_w = (KW - 1) / 2;
    const int64_t pad_h = (KH - 1) / 2;
    const int64_t pad_t = KD - 1;          // causal: all of it on the left

    if (pad_t > 0) {
        struct ggml_tensor * front = nullptr;

        if (cache && cache->active) {
            if ((size_t) cache->idx >= cache->slots.size()) {
                cache->slots.resize(cache->idx + 1);
                cache->in_nodes.resize(cache->idx + 1, nullptr);
                cache->out_nodes.resize(cache->idx + 1, nullptr);
            }
            cvvae_cache_slot & s = cache->slots[cache->idx];
            if (s.ne[2] > 0) {
                // THE SLOT MUST BELONG TO THIS SITE. Pairing is by visit index
                // and is only correct while every chunk visits the same sites;
                // a shape mismatch means the walk diverged, and without this
                // check it reaches ggml_concat as a bare shape abort with no
                // mention of the cache.
                if (s.ne[0] != x->ne[0] || s.ne[1] != x->ne[1] || s.ne[3] != x->ne[3]) {
                    fprintf(stderr,
                            "%s: conv cache slot %d holds [%lld,%lld,%lld,%lld] but this "
                            "conv's input is [%lld,%lld,%lld,%lld] -- the slot belongs to a "
                            "DIFFERENT convolution; the module walk diverged between chunks\n",
                            __func__, cache->idx,
                            (long long) s.ne[0], (long long) s.ne[1],
                            (long long) s.ne[2], (long long) s.ne[3],
                            (long long) x->ne[0], (long long) x->ne[1],
                            (long long) x->ne[2], (long long) x->ne[3]);
                    return nullptr;
                }
                front = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, s.ne[0], s.ne[1], s.ne[2], s.ne[3]);
                ggml_set_input(front);
                char nm[48];
                snprintf(nm, sizeof(nm), "cvvae_cache_in_%d", cache->idx);
                ggml_set_name(front, nm);
                cache->in_nodes[cache->idx] = front;
            }
        }

        if (!front) {
            // No cache: the reference's `[inputs[:, :, :1]] * (kernel_size - 1)`.
            struct ggml_tensor * f0 = ggml_cont(ctx,
                ggml_view_4d(ctx, x, x->ne[0], x->ne[1], 1, x->ne[3],
                             x->nb[1], x->nb[2], x->nb[3], 0));
            front = f0;
            for (int64_t i = 1; i < pad_t; i++) front = ggml_concat(ctx, front, f0, 2);
        }

        x = ggml_concat(ctx, front, x, 2);
    }

    // The new slot is the last `k_t - 1` frames of the conv's INPUT STREAM --
    // that is, of the already-front-padded tensor, which is exactly the
    // reference's `inputs[:, :, -time_kernel_size + 1 :]` taken after
    // `fake_context_parallel_forward`.
    if (pad_t > 0 && cache && cache->active) {
        const int64_t total = x->ne[2];
        const int64_t keep  = total < pad_t ? total : pad_t;
        struct ggml_tensor * nc = ggml_cont(ctx,
            ggml_view_4d(ctx, x, x->ne[0], x->ne[1], keep, x->ne[3],
                         x->nb[1], x->nb[2], x->nb[3], (size_t) (total - keep) * x->nb[2]));
        ggml_set_output(nc);
        char nm[48];
        snprintf(nm, sizeof(nm), "cvvae_cache_out_%d", cache->idx);
        ggml_set_name(nc, nm);
        cache->out_nodes[cache->idx] = nc;
        cache->idx++;
    }

    if (pad_w > 0 || pad_h > 0) {
        x = ggml_pad_ext(ctx, x, (int) pad_w, (int) pad_w, (int) pad_h, (int) pad_h, 0, 0, 0, 0);
    }
    if (!ggml_is_contiguous(x)) x = ggml_cont(ctx, x);

    x = cvvae_conv3d_bounded(ctx, cvvae_cast_f32(ctx, c.w), x, c.ic, budget);
    if (!x) return nullptr;

    if (c.b) {
        struct ggml_tensor * b = cvvae_cast_f32(ctx, c.b);
        x = ggml_add(ctx, x, ggml_reshape_4d(ctx, b, 1, 1, 1, ggml_nelements(b)));
    }
    return x;
}

// GroupNorm(groups, eps) over (C_group, T, H, W), affine.
//
// ggml_group_norm normalises over (ne0, ne1, ne2/groups) per ne3. Our tensor is
// [W, H, T, C], so the axes are in the wrong slots -- but [W, H*T, C, 1] is the
// SAME contiguous buffer (index w + W*(h + H*(t + T*c)) either way), and over
// that view the op's reduction is exactly (W, H, T, C_group). A reshape, not a
// permute; nothing moves.
struct ggml_tensor * cvvae_group_norm(struct ggml_context * ctx,
                                      struct ggml_tensor * x,
                                      struct ggml_tensor * w,
                                      struct ggml_tensor * b,
                                      int groups, float eps) {
    const int64_t W = x->ne[0], H = x->ne[1], T = x->ne[2], C = x->ne[3];
    if (!ggml_is_contiguous(x)) x = ggml_cont(ctx, x);
    struct ggml_tensor * v = ggml_reshape_4d(ctx, x, W, H * T, C, 1);
    v = ggml_group_norm(ctx, v, groups, eps);
    if (w) v = ggml_mul(ctx, v, ggml_reshape_4d(ctx, cvvae_cast_f32(ctx, w), 1, 1, C, 1));
    if (b) v = ggml_add(ctx, v, ggml_reshape_4d(ctx, cvvae_cast_f32(ctx, b), 1, 1, C, 1));
    return ggml_reshape_4d(ctx, v, W, H, T, C);
}

// CogVideoXSpatialNorm3D.
//
// THE ODD-FRAME RULE. When the feature map has more than one frame and an ODD
// number of them, frame 0 of the latent is resized ALONE to frame 0 of the
// feature map and the remaining latent frames are resized to the remaining
// feature frames, then re-concatenated -- rather than one resize of the whole
// thing. Those two are different resamplings, and this is the same rule that
// makes the chunked decode differ from the single-shot one.
struct ggml_tensor * cvvae_spatial_norm3d(struct ggml_context * ctx,
                                          struct ggml_tensor * f,
                                          struct ggml_tensor * zq,
                                          const cvvae_spatial_norm & sn,
                                          int groups, float eps,
                                          cvvae_cache * cache, size_t budget) {
    if (!f || !zq) return nullptr;
    const int64_t W = f->ne[0], H = f->ne[1], T = f->ne[2];

    struct ggml_tensor * z = nullptr;
    if (T > 1 && (T % 2) == 1) {
        struct ggml_tensor * z_first = ggml_cont(ctx,
            ggml_view_4d(ctx, zq, zq->ne[0], zq->ne[1], 1, zq->ne[3],
                         zq->nb[1], zq->nb[2], zq->nb[3], 0));
        struct ggml_tensor * z_rest = ggml_cont(ctx,
            ggml_view_4d(ctx, zq, zq->ne[0], zq->ne[1], zq->ne[2] - 1, zq->ne[3],
                         zq->nb[1], zq->nb[2], zq->nb[3], zq->nb[2]));
        z_first = ggml_interpolate(ctx, z_first, W, H, 1,     zq->ne[3], GGML_SCALE_MODE_NEAREST);
        z_rest  = ggml_interpolate(ctx, z_rest,  W, H, T - 1, zq->ne[3], GGML_SCALE_MODE_NEAREST);
        z = ggml_concat(ctx, z_first, z_rest, 2);
    } else {
        z = ggml_interpolate(ctx, zq, W, H, T, zq->ne[3], GGML_SCALE_MODE_NEAREST);
    }

    struct ggml_tensor * cy = cvvae_causal_conv3d(ctx, z, sn.conv_y, cache, budget);
    struct ggml_tensor * cb = cvvae_causal_conv3d(ctx, z, sn.conv_b, cache, budget);
    if (!cy || !cb) return nullptr;

    struct ggml_tensor * nf = cvvae_group_norm(ctx, f, sn.norm_w, sn.norm_b, groups, eps);
    return ggml_add(ctx, ggml_mul(ctx, nf, cy), cb);
}

struct ggml_tensor * cvvae_resnet_forward(struct ggml_context * ctx,
                                          struct ggml_tensor * x,
                                          struct ggml_tensor * zq,
                                          const cvvae_resnet & r,
                                          int groups, float eps,
                                          cvvae_cache * cache, size_t budget) {
    struct ggml_tensor * inputs = x;

    struct ggml_tensor * h = cvvae_spatial_norm3d(ctx, x, zq, r.norm1, groups, eps, cache, budget);
    if (!h) return nullptr;
    h = ggml_silu(ctx, h);
    h = cvvae_causal_conv3d(ctx, h, r.conv1, cache, budget);
    if (!h) return nullptr;

    // temb_channels == 0 in the decoder: there is no time embedding here at
    // all, which is why `temb_proj` is absent from the checkpoint.
    h = cvvae_spatial_norm3d(ctx, h, zq, r.norm2, groups, eps, cache, budget);
    if (!h) return nullptr;
    h = ggml_silu(ctx, h);
    h = cvvae_causal_conv3d(ctx, h, r.conv2, cache, budget);
    if (!h) return nullptr;

    if (r.has_shortcut) {
        // `use_conv_shortcut` is false on every CogVideoX resnet, so this is a
        // plain 1x1x1 Conv3d. `cvvae_causal_conv3d` reduces to exactly that
        // when k_t == 1: no front pad, no cache slot.
        inputs = cvvae_causal_conv3d(ctx, inputs, r.shortcut, cache, budget);
        if (!inputs) return nullptr;
    }
    return ggml_add(ctx, h, inputs);
}

// CogVideoXUpsample3D. Nearest upsampling, then a 2-D convolution per frame.
struct ggml_tensor * cvvae_upsample3d(struct ggml_context * ctx,
                                      struct ggml_tensor * x,
                                      const cvvae_up_block & ub, size_t budget) {
    const int64_t W = x->ne[0], H = x->ne[1], T = x->ne[2], C = x->ne[3];

    if (ub.compress_time) {
        if (T > 1 && (T % 2) == 1) {
            // The same "first frame is special" split as the spatial norm, and
            // the reason a 3-frame latent decodes to 9 pixel frames rather than
            // 12: frame 0 is upsampled SPATIALLY ONLY and stays one frame.
            struct ggml_tensor * x_first = ggml_cont(ctx,
                ggml_view_4d(ctx, x, W, H, 1, C, x->nb[1], x->nb[2], x->nb[3], 0));
            struct ggml_tensor * x_rest = ggml_cont(ctx,
                ggml_view_4d(ctx, x, W, H, T - 1, C, x->nb[1], x->nb[2], x->nb[3], x->nb[2]));
            x_first = ggml_interpolate(ctx, x_first, 2 * W, 2 * H, 1, C, GGML_SCALE_MODE_NEAREST);
            x_rest  = ggml_interpolate(ctx, x_rest, 2 * W, 2 * H, 2 * (T - 1), C,
                                       GGML_SCALE_MODE_NEAREST);
            x = ggml_concat(ctx, x_first, x_rest, 2);
        } else if (T > 1) {
            x = ggml_interpolate(ctx, x, 2 * W, 2 * H, 2 * T, C, GGML_SCALE_MODE_NEAREST);
        } else {
            // torch squeezes the time axis, upsamples 2-D, and puts it back --
            // which for T == 1 is the same as leaving T alone.
            x = ggml_interpolate(ctx, x, 2 * W, 2 * H, 1, C, GGML_SCALE_MODE_NEAREST);
        }
    } else {
        x = ggml_interpolate(ctx, x, 2 * W, 2 * H, T, C, GGML_SCALE_MODE_NEAREST);
    }

    // Conv2d(k=3, pad=1) per frame. ggml_conv_2d takes [W, H, IC, N], so the
    // frame axis has to become the batch: [W, H, T, C] -> [W, H, C, T].
    const int64_t OW = x->ne[0], OH = x->ne[1], OT = x->ne[2];
    struct ggml_tensor * p = ggml_cont(ctx, ggml_permute(ctx, x, 0, 1, 3, 2));
    p = cvvae_conv2d_bounded(ctx, cvvae_cast_f32(ctx, ub.up_w), p, budget);
    if (!p) return nullptr;
    if (ub.up_b) {
        struct ggml_tensor * b = cvvae_cast_f32(ctx, ub.up_b);
        p = ggml_add(ctx, p, ggml_reshape_4d(ctx, b, 1, 1, ggml_nelements(b), 1));
    }
    // [W, H, OC, T] -> [W, H, T, OC]
    return ggml_cont(ctx, ggml_permute(ctx, p, 0, 1, 3, 2));
}

}  // namespace

// ── the im2col budget ──────────────────────────────────────────────────────
//
// THE SHIPPED DEFAULT IS 1 GiB, AND IT IS DERIVED FROM THIS DECODER'S OWN
// WIDEST ROW RATHER THAN COPIED FROM WAN'S 256 MiB.
//
// `llama_vae_conv3d_chunk_rows` cannot split below ONE output row, so the
// floor on any bound here is the cost of a single row at the widest site. At
// CogVideoX's default 720x480 that site is up_block_3's first convolution:
//
//   one output row = OW * OD * (IC * KD * KH * KW) * 4
//                  = 720 * 9 * (256 * 27) * 4  = 179.4 MiB
//
// A 256 MiB budget therefore buys exactly ONE row per piece and produces 480
// pieces of one row each -- 480 conv nodes and 480 concats from a single
// convolution site, which overruns the decoder's graph node arena long before
// it runs out of memory. 1 GiB buys 5 rows, 96 pieces, and a 179 MiB * 5 =
// 897 MiB peak im2col: two orders of magnitude under the 115.7 GiB it
// replaces and still a node count the graph holds.
//
// The env override exists so a smaller machine can trade node count for peak,
// and so the golden test can drive the SPLIT PATH at several settings and
// require them byte-identical. 0 means NO MEMORY BOUND -- it does NOT mean no
// bound at all: since the index-space ceiling landed, every conv is still held
// under `llama_vae_conv3d_max_im2col_elements` (2^30 elements, 4 GiB of
// F32) because that ceiling is about 32-bit addressing inside the GEMM, not
// about memory. `llama_cogvideo_vae_conv_rows` is where the two meet.
// THE ONE PLACE THE ROW COUNT IS DERIVED.
//
// The builder, `llama_cogvideo_vae_decode_bytes` and the graph-node arena
// sizer all have to agree about how many output rows one conv piece covers --
// the model must not cost a graph the builder does not emit, and the arena must
// not be sized for a piece count the builder exceeds. They used to agree by
// each calling `llama_vae_conv3d_chunk_rows` with the same raw budget.
// That stopped being true when the index-space ceiling landed: the builder
// clamps the budget with `llama_vae_conv3d_effective_budget` first, so at
// `budget == 0` ("no memory bound") the builder splits at the 4 GiB index cap
// while the other two still believed nothing split. Reachable with
// LLAMA_COGVIDEO_VAE_CONV_CHUNK_MB=0. All three call this now.
int64_t llama_cogvideo_vae_conv_rows(int64_t oh, size_t per_row_bytes, size_t raw_budget) {
    return llama_vae_conv3d_chunk_rows(
        oh, per_row_bytes,
        llama_vae_conv3d_effective_budget(raw_budget, sizeof(float)));
}

size_t llama_cogvideo_vae_default_im2col_budget(void) {
    const char * e = getenv("LLAMA_COGVIDEO_VAE_CONV_CHUNK_MB");
    if (e && e[0]) {
        const unsigned long long mb = strtoull(e, nullptr, 10);
        return mb == 0 ? 0 : (size_t) mb * 1024ull * 1024ull;
    }
    return 1024ull * 1024ull * 1024ull;
}

int64_t llama_cogvideo_vae_last_conv_pieces(int three_d) {
    return three_d ? g_cvvae_max_pieces_3d : g_cvvae_max_pieces_2d;
}

void llama_cogvideo_vae_set_im2col_budget(struct llama_cogvideo_vae_ctx * ctx,
                                               size_t bytes) {
    if (ctx) ctx->im2col_budget = bytes;
}

size_t llama_cogvideo_vae_get_im2col_budget(const struct llama_cogvideo_vae_ctx * ctx) {
    return ctx ? ctx->im2col_budget : 0;
}

// ── the loader ─────────────────────────────────────────────────────────────

struct llama_cogvideo_vae_ctx * llama_cogvideo_vae_load(const char * path) {
    if (!path) { fprintf(stderr, "%s: path is NULL\n", __func__); return nullptr; }
    fprintf(stderr, "%s: loading CogVideoX causal 3D VAE from '%s'\n", __func__, path);

    struct ggml_context * ctx_meta = nullptr;
    struct gguf_init_params gp = { false, &ctx_meta };
    struct gguf_context * gg = gguf_init_from_file(path, gp);
    if (!gg) {
        fprintf(stderr, "%s: failed to open '%s' as GGUF\n", __func__, path);
        return nullptr;
    }

    auto * ctx = new (std::nothrow) llama_cogvideo_vae_ctx();
    if (!ctx) { gguf_free(gg); if (ctx_meta) ggml_free(ctx_meta); return nullptr; }

    // Every config number comes from the file. A missing key REFUSES rather
    // than defaulting: the 2b and 5B VAEs differ in scaling_factor alone, so a
    // silent default is a decode that is uniformly the wrong brightness.
    std::vector<std::string> missing_kv;
    auto kv_i32 = [&](const char * k, int * dst) {
        const int i = gguf_find_key(gg, k);
        if (i < 0) { missing_kv.emplace_back(k); return; }
        *dst = (int) gguf_get_val_u32(gg, i);
    };
    auto kv_f32 = [&](const char * k, float * dst) {
        const int i = gguf_find_key(gg, k);
        if (i < 0) { missing_kv.emplace_back(k); return; }
        *dst = gguf_get_val_f32(gg, i);
    };

    // ── REFUSE BY NAME, NOT BY ACCIDENT (review finding 7) ─────────────────
    //
    // Two keys, both written by the converter and neither read until now:
    // `general.architecture` ("cogvideo-vae") answers "is this even the right
    // model", and `cogvideo.vae.kind` ("cogvideox-causal3d") answers "is it the
    // right KIND of VAE" -- the same second question `ltx2_vae_load` asks of
    // `ltx2.vae_kind`, and for the same reason: a differently-shaped decoder
    // under the right architecture name would be silently mis-read rather than
    // refused. Both run before the completeness sweep so the identity answer
    // wins over "19 keys are absent".
    {
        const int ai = gguf_find_key(gg, "general.architecture");
        const char * arch = (ai >= 0 && gguf_get_kv_type(gg, ai) == GGUF_TYPE_STRING)
                          ? gguf_get_val_str(gg, ai) : "";
        const int ki = gguf_find_key(gg, "cogvideo.vae.kind");
        const char * kind = (ki >= 0 && gguf_get_kv_type(gg, ki) == GGUF_TYPE_STRING)
                          ? gguf_get_val_str(gg, ki) : "";
        if (strcmp(arch, "cogvideo-vae") != 0 || strcmp(kind, "cogvideox-causal3d") != 0) {
            fprintf(stderr,
                    "%s: refusing '%s': general.architecture=\"%s\" cogvideo.vae.kind=\"%s\", "
                    "expected \"cogvideo-vae\" / \"cogvideox-causal3d\". This decoder runs "
                    "CogVideoX's causal 3-D VAE and would mis-read anything else. "
                    "convert_cogvideox_to_gguf.py writes both keys.\n",
                    __func__, path, arch, kind);
            gguf_free(gg); if (ctx_meta) ggml_free(ctx_meta);
            llama_cogvideo_vae_free(ctx);
            return nullptr;
        }
    }

    kv_i32("cogvideo.vae.latent_channels",            &ctx->latent_channels);
    kv_i32("cogvideo.vae.out_channels",               &ctx->out_channels);
    kv_i32("cogvideo.vae.layers_per_block",           &ctx->layers_per_block);
    kv_i32("cogvideo.vae.norm_num_groups",            &ctx->norm_num_groups);
    kv_f32("cogvideo.vae.norm_eps",                   &ctx->norm_eps);
    kv_i32("cogvideo.vae.temporal_compression_ratio", &ctx->temporal_compression_ratio);
    kv_i32("cogvideo.vae.spatial_compression_ratio",  &ctx->spatial_compression_ratio);
    kv_f32("cogvideo.vae.scaling_factor",             &ctx->scaling_factor);
    kv_i32("cogvideo.vae.num_latent_frames_batch_size", &ctx->frame_batch);
    {
        int inv = 0;
        kv_i32("cogvideo.vae.invert_scale_latents", &inv);
        ctx->invert_scale_latents = inv != 0;
    }
    {
        const int i = gguf_find_key(gg, "cogvideo.vae.block_out_channels");
        if (i < 0) missing_kv.emplace_back("cogvideo.vae.block_out_channels");
        else {
            const int n = (int) gguf_get_arr_n(gg, i);
            const int32_t * a = (const int32_t *) gguf_get_arr_data(gg, i);
            for (int j = 0; j < n; j++) ctx->block_out_channels.push_back((int) a[j]);
        }
    }

    if (!missing_kv.empty()) {
        fprintf(stderr, "%s: refusing '%s': %zu required KV(s) absent:\n",
                __func__, path, missing_kv.size());
        for (const auto & m : missing_kv) fprintf(stderr, "%s:   %s\n", __func__, m.c_str());
        gguf_free(gg); if (ctx_meta) ggml_free(ctx_meta);
        llama_cogvideo_vae_free(ctx);
        return nullptr;
    }

    // ---- create weight tensors --------------------------------------------
    const int n_tensors = (int) gguf_get_n_tensors(gg);
    const size_t wmem = (size_t) (n_tensors + 8) * ggml_tensor_overhead();
    struct ggml_init_params wp = { wmem, nullptr, true };
    ctx->ctx_weights = ggml_init(wp);
    if (!ctx->ctx_weights) {
        gguf_free(gg); if (ctx_meta) ggml_free(ctx_meta);
        llama_cogvideo_vae_free(ctx);
        return nullptr;
    }

    const size_t data_off = gguf_get_data_offset(gg);
    std::map<std::string, size_t> offsets;
    std::vector<struct ggml_tensor *> to_load;
    for (int i = 0; i < n_tensors; i++) {
        const char * name = gguf_get_tensor_name(gg, i);
        struct ggml_tensor * src = ggml_get_tensor(ctx_meta, name);
        if (!src) continue;
        struct ggml_tensor * t = ggml_new_tensor(ctx->ctx_weights, src->type,
                                                 ggml_n_dims(src), src->ne);
        if (!t) continue;
        ggml_set_name(t, name);
        ctx->tensors[name] = t;
        offsets[name] = data_off + gguf_get_tensor_offset(gg, i);
        to_load.push_back(t);
    }

    // ---- slot every tensor; `used == total` or refuse ----------------------
    int n_used = 0;
    std::vector<std::string> wanted_missing;
    auto need = [&](const std::string & n) -> struct ggml_tensor * {
        auto it = ctx->tensors.find(n);
        if (it == ctx->tensors.end()) { wanted_missing.push_back(n); return nullptr; }
        n_used++;
        return it->second;
    };
    auto opt = [&](const std::string & n) -> struct ggml_tensor * {
        auto it = ctx->tensors.find(n);
        if (it == ctx->tensors.end()) return nullptr;
        n_used++;
        return it->second;
    };
    // ic is derived from the weight, not from the caller: ggml_conv_3d's kernel
    // axis is IC*OC merged, and getting the split wrong is a silent wrong answer
    // rather than a shape error.
    auto load_conv3d = [&](const std::string & p, int64_t ic, cvvae_conv3d & c) {
        c.w  = need(p + ".weight");
        c.b  = need(p + ".bias");
        c.ic = ic;
    };
    auto load_sn = [&](const std::string & p, int64_t zq_ch, cvvae_spatial_norm & sn) {
        sn.norm_w = need(p + ".norm_layer.weight");
        sn.norm_b = need(p + ".norm_layer.bias");
        load_conv3d(p + ".conv_y.conv", zq_ch, sn.conv_y);
        load_conv3d(p + ".conv_b.conv", zq_ch, sn.conv_b);
    };
    auto load_resnet = [&](const std::string & p, int64_t in_ch, int64_t out_ch,
                           int64_t zq_ch, cvvae_resnet & r) {
        load_sn(p + ".norm1", zq_ch, r.norm1);
        load_sn(p + ".norm2", zq_ch, r.norm2);
        load_conv3d(p + ".conv1.conv", in_ch,  r.conv1);
        load_conv3d(p + ".conv2.conv", out_ch, r.conv2);
        if (in_ch != out_ch) {
            r.has_shortcut = true;
            load_conv3d(p + ".conv_shortcut", in_ch, r.shortcut);
        }
    };

    const std::string P = "cogvideo.vae.decoder.";
    const int64_t Z = ctx->latent_channels;
    std::vector<int> rev(ctx->block_out_channels.rbegin(), ctx->block_out_channels.rend());
    if (rev.empty()) {
        fprintf(stderr, "%s: refusing '%s': block_out_channels is empty\n", __func__, path);
        gguf_free(gg); if (ctx_meta) ggml_free(ctx_meta);
        llama_cogvideo_vae_free(ctx);
        return nullptr;
    }

    load_conv3d(P + "conv_in.conv", Z, ctx->conv_in);

    ctx->mid_resnets.resize(2);
    for (int i = 0; i < 2; i++) {
        load_resnet(P + "mid_block.resnets." + std::to_string(i), rev[0], rev[0], Z,
                    ctx->mid_resnets[i]);
    }

    // `temporal_compress_level = log2(temporal_compression_ratio)` = 2 for
    // ratio 4, so the first TWO up blocks upsample time as well as space. The
    // last block has no upsampler at all.
    int tcl = 0;
    for (int r = ctx->temporal_compression_ratio; r > 1; r >>= 1) tcl++;

    ctx->up_blocks.resize(rev.size());
    int64_t prev_ch = rev[0];
    for (size_t i = 0; i < rev.size(); i++) {
        const int64_t out_ch = rev[i];
        cvvae_up_block & ub = ctx->up_blocks[i];
        ub.resnets.resize(ctx->layers_per_block + 1);
        for (int j = 0; j <= ctx->layers_per_block; j++) {
            const int64_t in_ch = (j == 0) ? prev_ch : out_ch;
            load_resnet(P + "up_blocks." + std::to_string(i) + ".resnets." + std::to_string(j),
                        in_ch, out_ch, Z, ub.resnets[j]);
        }
        ub.has_upsample  = (i + 1) < rev.size();
        ub.compress_time = (int) i < tcl;
        if (ub.has_upsample) {
            ub.up_w = need(P + "up_blocks." + std::to_string(i) + ".upsamplers.0.conv.weight");
            ub.up_b = opt (P + "up_blocks." + std::to_string(i) + ".upsamplers.0.conv.bias");
        }
        prev_ch = out_ch;
    }

    load_sn(P + "norm_out", Z, ctx->norm_out);
    load_conv3d(P + "conv_out.conv", rev.back(), ctx->conv_out);

    if (!wanted_missing.empty()) {
        fprintf(stderr, "%s: refusing '%s': %zu required tensor(s) absent, first 8:\n",
                __func__, path, wanted_missing.size());
        for (size_t i = 0; i < wanted_missing.size() && i < 8; i++)
            fprintf(stderr, "%s:   %s\n", __func__, wanted_missing[i].c_str());
        gguf_free(gg); if (ctx_meta) ggml_free(ctx_meta);
        llama_cogvideo_vae_free(ctx);
        return nullptr;
    }
    if (n_used != n_tensors) {
        fprintf(stderr,
                "%s: refusing '%s': slotted %d of %d tensors. An unslotted tensor is a "
                "weight this decoder would silently skip.\n",
                __func__, path, n_used, n_tensors);
        gguf_free(gg); if (ctx_meta) ggml_free(ctx_meta);
        llama_cogvideo_vae_free(ctx);
        return nullptr;
    }

    ctx->im2col_budget = llama_cogvideo_vae_default_im2col_budget();

    // Device selection, and a fallback that is a real one: if the picked device
    // cannot hold 123.4M f32 params the decode still has to happen, so the
    // backend is torn down and rebuilt on the CPU rather than the load refused.
    ctx->backend = cogvideo_init_backend(__func__, &ctx->backend_name);
    if (!ctx->backend) {
        gguf_free(gg); if (ctx_meta) ggml_free(ctx_meta);
        llama_cogvideo_vae_free(ctx);
        return nullptr;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(ctx->backend);
    ctx->buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx->ctx_weights, buft);
    if (!ctx->buffer && !ggml_backend_buft_is_host(buft)) {
        fprintf(stderr, "%s: '%s' could not hold the VAE weights; falling back to the CPU\n",
                __func__, ctx->backend_name.c_str());
        ggml_backend_free(ctx->backend);
        ctx->backend = cogvideo_init_cpu_backend();
        ctx->backend_name = "CPU";
        if (ctx->backend) {
            buft = ggml_backend_get_default_buffer_type(ctx->backend);
            ctx->buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx->ctx_weights, buft);
        }
    }
    if (!ctx->buffer) {
        gguf_free(gg); if (ctx_meta) ggml_free(ctx_meta);
        llama_cogvideo_vae_free(ctx);
        return nullptr;
    }

    std::ifstream fin(path, std::ios::binary);
    if (!fin) {
        gguf_free(gg); if (ctx_meta) ggml_free(ctx_meta);
        llama_cogvideo_vae_free(ctx);
        return nullptr;
    }
    // REVIEW FINDING 4, the VAE half. See the DiT loader for the argument: the
    // name accounting above hard-fails in both directions and the byte read
    // below used to ignore every failure it could have.
    //
    // WHAT A TRUNCATED FILE ACTUALLY DOES, measured rather than assumed: this
    // loader opens the GGUF with the payload blob allocated, so `gguf` itself
    // rejects a short file ("failed to read tensor data binary blob") before
    // control reaches here. The unchecked read was therefore reachable by I/O
    // error and by TOCTOU -- the file shrinking or being replaced between the
    // gguf open and this pass -- and NOT by handing the tool a truncated file.
    // Neither is reachable from a black-box test, so the path gets a fault
    // injector, exactly as the forward-pass guards did after the Phase-3 review
    // made the same argument: an untested reachable failure path is how the
    // original blocker got written.
    //
    // `LLAMA_COGVIDEO_FAULT_TENSOR_READ=<n>` makes the n-th payload read
    // report a short read. Reading the env is side-effect free; arming it is
    // the only way to reach the refusal below.
    long fault_at = -1;
    if (const char * fe = getenv("LLAMA_COGVIDEO_FAULT_TENSOR_READ")) fault_at = atol(fe);
    std::vector<uint8_t> buf;
    uint64_t params = 0;
    size_t loaded = 0;
    std::string read_error;
    for (auto * t : to_load) {
        auto it = offsets.find(t->name);
        if (it == offsets.end()) { read_error = std::string("no data offset for '") + t->name + "'"; break; }
        const size_t nb = ggml_nbytes(t);
        fin.seekg(it->second, std::ios::beg);
        if (!fin) {
            char b[512];
            snprintf(b, sizeof(b), "seek to '%s' at offset %zu failed (file is short)",
                     t->name, it->second);
            read_error = b;
            break;
        }
        char * dst;
        if (ggml_backend_buft_is_host(buft)) {
            dst = (char *) t->data;
        } else {
            buf.resize(nb);
            dst = (char *) buf.data();
        }
        fin.read(dst, (std::streamsize) nb);
        const bool faulted = (fault_at >= 0 && (long) loaded == fault_at);
        if (faulted || !fin || (size_t) fin.gcount() != nb) {
            char b[512];
            snprintf(b, sizeof(b),
                     "'%s' wanted %zu bytes at offset %zu and got %lld -- the file is "
                     "truncated or the offsets are wrong%s",
                     t->name, nb, it->second,
                     faulted ? 0LL : (long long) fin.gcount(),
                     faulted ? " (LLAMA_COGVIDEO_FAULT_TENSOR_READ)" : "");
            read_error = b;
            break;
        }
        if (!ggml_backend_buft_is_host(buft)) ggml_backend_tensor_set(t, buf.data(), 0, nb);
        params += ggml_nelements(t);
        loaded++;
    }

    if (!read_error.empty() || loaded != to_load.size()) {
        fprintf(stderr,
                "%s: refusing '%s': read %zu of %zu tensor payloads%s%s. Names were accounted "
                "for and bytes were not.\n",
                __func__, path, loaded, to_load.size(),
                read_error.empty() ? "" : " -- ", read_error.c_str());
        gguf_free(gg); if (ctx_meta) ggml_free(ctx_meta);
        llama_cogvideo_vae_free(ctx);
        return nullptr;
    }

    fprintf(stderr,
            "%s: CogVideoX VAE: %d tensors (%.1fM params), z=%d ch, out=%d ch, "
            "blocks %zu, groups %d, eps %g, scaling %.8f, frame_batch %d, "
            "temporal x%d spatial x%d, im2col budget %.0f MiB, backend %s\n",
            __func__, n_tensors, params / 1e6, ctx->latent_channels, ctx->out_channels,
            ctx->up_blocks.size(), ctx->norm_num_groups, ctx->norm_eps,
            ctx->scaling_factor, ctx->frame_batch,
            ctx->temporal_compression_ratio, ctx->spatial_compression_ratio,
            (double) ctx->im2col_budget / (1024.0 * 1024.0), ctx->backend_name.c_str());

    gguf_free(gg);
    if (ctx_meta) ggml_free(ctx_meta);
    return ctx;
}

void llama_cogvideo_vae_free(struct llama_cogvideo_vae_ctx * ctx) {
    if (!ctx) return;
    if (ctx->buffer)      ggml_backend_buffer_free(ctx->buffer);
    if (ctx->backend)     ggml_backend_free(ctx->backend);
    if (ctx->ctx_weights) ggml_free(ctx->ctx_weights);
    delete ctx;
}

float llama_cogvideo_vae_scaling_factor(const struct llama_cogvideo_vae_ctx * ctx) {
    return ctx ? ctx->scaling_factor : 0.0f;
}
int llama_cogvideo_vae_frame_batch(const struct llama_cogvideo_vae_ctx * ctx) {
    return ctx ? ctx->frame_batch : 0;
}
int llama_cogvideo_vae_latent_channels(const struct llama_cogvideo_vae_ctx * ctx) {
    return ctx ? ctx->latent_channels : 0;
}

// ── frame counts ───────────────────────────────────────────────────────────
//
// Not `4 * LF`, and not always `4 * (LF - 1) + 1`. The temporal upsamplers'
// odd-frame rule fires only when the frame count reaching them is odd, so an
// EVEN latent frame count decodes to `r * LF` frames and an odd one to
// `r * (LF - 1) + 1`. Real CogVideoX always uses odd counts (13 -> 49); the
// even branch exists because a chunk boundary can produce one.
int64_t llama_cogvideo_vae_decoded_frames(int64_t latent_frames,
                                               int temporal_compression_ratio) {
    if (latent_frames <= 0) return 0;
    const int r = temporal_compression_ratio > 1 ? temporal_compression_ratio : 4;
    if (latent_frames == 1) return 1;
    return (latent_frames % 2 == 1) ? r * (latent_frames - 1) + 1 : r * latent_frames;
}

// ── decode admission ───────────────────────────────────────────────────────
//
// CALIBRATED WITH COGVIDEOX'S OWN CONSTANTS, and on the term that actually
// dominates, which is not the activation residency.
//
// `ggml_conv_3d` is im2col_3d + mul_mat and it MATERIALISES the im2col. One
// row of that matrix is `IC * KD * KH * KW` floats, and there is one row per
// output element, so a 3x3x3 convolution costs 27 x IC x (output elements)
// floats -- 27x the tensor it is convolving. The widest such site in this
// decoder is up_block_3's first conv: it runs at the FULL pixel resolution
// with IC = block_out_channels[1] (256 on CogVideoX-2b), after the last
// upsampler and before the channel count drops to 128.
//
// Measured shapes at the two geometries that matter:
//
//   golden test (LW=12, LH=8, LF=3)   ->  96 x 64 x 9 px,  1.53 GiB im2col
//   default     (720x480, 49 frames)  -> 720 x 480 x 9 px, 86.0 GiB im2col
//
// So the default geometry does not fit as a single dispatch and admission must
// SAY SO with that number rather than discover it mid-graph. This is the same
// discipline as the CogVideoX attention fix in the DiT: the cost model reports
// what the graph the code builds actually allocates.
//
// The frame count is the CHUNK's decoded frame count, not the clip's, because
// the chunked decode never holds more than one chunk's graph -- that is the
// temporal awareness `6fd16193f` established, applied on CogVideoX's own axis.
size_t llama_cogvideo_vae_decode_bytes(int latent_w, int latent_h, int latent_frames,
                                            const int * block_out_channels, int n_blocks,
                                            int temporal_compression_ratio,
                                            int spatial_compression_ratio,
                                            int frame_batch,
                                            size_t im2col_budget) {
    if (latent_w <= 0 || latent_h <= 0 || latent_frames <= 0) return 0;
    if (!block_out_channels || n_blocks <= 0) return 0;

    const int sp = spatial_compression_ratio > 0 ? spatial_compression_ratio : 8;
    const int r  = temporal_compression_ratio > 1 ? temporal_compression_ratio : 4;
    const int fb = frame_batch > 0 ? frame_batch : latent_frames;

    // The widest chunk is the FIRST one: `_decode` folds the remainder into it,
    // so a 13-frame latent decodes 3, 2, 2, 2, 2, 2 and the 3 is the peak.
    const int64_t rem       = (fb > 0 && latent_frames >= fb) ? latent_frames % fb : 0;
    const int64_t chunk_lf  = (latent_frames >= fb) ? fb + rem : latent_frames;
    const int64_t chunk_out = llama_cogvideo_vae_decoded_frames(chunk_lf, r);

    const int64_t OW = (int64_t) latent_w * sp;
    const int64_t OH = (int64_t) latent_h * sp;

    // reversed(block_out_channels)[1] is up_block_3's input width. With a
    // single-entry list there is no such block; fall back to the only channel
    // count there is rather than indexing off the end.
    const int64_t ic = (n_blocks >= 2) ? block_out_channels[1] : block_out_channels[0];

    // THE IM2COL TERM IS WHAT THE GRAPH ALLOCATES, WHICH SINCE THE HEIGHT
    // SPLIT IS ONE PIECE AND NOT THE WHOLE CONVOLUTION.
    //
    // Costing the unsplit convolution after bounding it would refuse every
    // real geometry for a tensor the code no longer builds -- the mirror image
    // of round 2's miss, where the model costed less than the graph. So the
    // split is applied HERE through the SAME FUNCTION the builder calls,
    // `llama_cogvideo_vae_conv_rows`: one output row of the widest site,
    // then as many rows as the budget buys AFTER the index-space ceiling. It
    // was `llama_vae_conv3d_chunk_rows` with the raw budget, which stopped
    // matching the builder the moment that ceiling landed.
    const long double per_row_l = (long double) OW * chunk_out * ic * 27.0L * 4.0L;
    const size_t per_row = per_row_l >= (long double) SIZE_MAX
                         ? SIZE_MAX : (size_t) per_row_l;
    const int64_t rows = llama_cogvideo_vae_conv_rows(OH, per_row, im2col_budget);

    const long double im2col = per_row_l * (long double) rows;

    // ── THE RESIDENCY TERM, RE-CALIBRATED BECAUSE THE SPLIT MADE IT THE
    //    DOMINANT ONE ────────────────────────────────────────────────────────
    //
    // Before the height split the im2col was 86 GiB and this was a rounding
    // correction, so 12 copies was never a number anything falsified. Bounding
    // the conv promotes it to the term that decides admission, and MEASURED it
    // was low.
    //
    // Measured on the golden geometry (96x64x9 px, ic 256), by the allocator's
    // own report rather than by estimate:
    //
    //   peak buffer, chunked decode, 1 GiB budget   1762 MiB
    //   im2col piece at that budget (42 of 64 rows) 1004 MiB
    //   -> residency                                 758 MiB = 13.4 units
    //
    // where one unit is `OW * OH * chunk_out * ic * 4`. 12 units under-costs
    // the real graph by 4.5%; 20 is the measured 13.4 with a 1.5x margin for
    // the allocator's own packing, and it keeps the golden geometry under the
    // 3 GiB bar the suite pins. An admission that under-costs is round 2's
    // miss in a new costume, so this errs high on purpose.
    const long double resident =
        (long double) OW * OH * chunk_out * ic * 20.0L * 4.0L;

    const long double total = im2col + resident;
    if (total >= (long double) SIZE_MAX) return SIZE_MAX;
    return (size_t) total;
}

// ── decode ─────────────────────────────────────────────────────────────────

namespace {

// Stage dumping, same shape as the DiT's: on only when the env var is set, and
// every dumped stage is copied through ggml_cont first because several are
// views and marking a view as an output does not stop the allocator reusing
// what is underneath it.
struct cvvae_dump {
    std::string dir;
    std::vector<std::pair<std::string, struct ggml_tensor *>> stages;
    bool on() const { return !dir.empty(); }
    void add(const char * n, struct ggml_tensor * t) { stages.emplace_back(n, t); }
    void write(const char * n, const float * d, size_t count) const {
        if (!on()) return;
        std::string p = dir + "/" + n + ".bin";
        std::ofstream f(p, std::ios::binary);
        if (f) f.write((const char *) d, (std::streamsize) (count * sizeof(float)));
    }
    void flush() const {
        for (const auto & s : stages) {
            std::vector<float> v((size_t) ggml_nelements(s.second));
            ggml_backend_tensor_get(s.second, v.data(), 0, v.size() * sizeof(float));
            write(s.first.c_str(), v.data(), v.size());
        }
    }
};

// One chunk of the decoder, built into `g`. `z` is the chunk's latent
// [W, H, LF, Z]; `out_stages` collects the named per-stage tensors.
struct ggml_tensor * cvvae_build_decoder(struct ggml_context * g,
                                         const llama_cogvideo_vae_ctx * ctx,
                                         struct ggml_tensor * z,
                                         cvvae_cache * cache,
                                         cvvae_dump * dump,
                                         size_t budget) {
    const int   groups = ctx->norm_num_groups;
    const float eps    = ctx->norm_eps;

    auto DUMP = [&](const char * n, struct ggml_tensor * t) {
        if (!dump || !dump->on() || !t) return;
        struct ggml_tensor * c = ggml_cont(g, t);
        ggml_set_name(c, n);
        ggml_set_output(c);
        dump->add(n, c);
    };

    struct ggml_tensor * h = cvvae_causal_conv3d(g, z, ctx->conv_in, cache, budget);
    if (!h) return nullptr;
    DUMP("conv_in", h);

    // The mid block is two resnets and NO attention -- CogVideoXMidBlock3D has
    // `add_attention=False` on the decoder side, and there are no attention
    // tensors in the checkpoint to load even if it did.
    for (const auto & r : ctx->mid_resnets) {
        h = cvvae_resnet_forward(g, h, z, r, groups, eps, cache, budget);
        if (!h) return nullptr;
    }
    DUMP("mid_block", h);

    for (size_t i = 0; i < ctx->up_blocks.size(); i++) {
        const cvvae_up_block & ub = ctx->up_blocks[i];
        for (const auto & r : ub.resnets) {
            h = cvvae_resnet_forward(g, h, z, r, groups, eps, cache, budget);
            if (!h) return nullptr;
        }
        if (ub.has_upsample) {
            h = cvvae_upsample3d(g, h, ub, budget);
            if (!h) return nullptr;
        }
        char nm[32];
        snprintf(nm, sizeof(nm), "up_block_%d", (int) i);
        DUMP(nm, h);
    }

    h = cvvae_spatial_norm3d(g, h, z, ctx->norm_out, groups, eps, cache, budget);
    if (!h) return nullptr;
    DUMP("norm_out", h);

    h = ggml_silu(g, h);
    h = cvvae_causal_conv3d(g, h, ctx->conv_out, cache, budget);
    if (!h) return nullptr;
    DUMP("conv_out", h);
    return h;
}

}  // namespace

// `latents` is [W, H, LF, Z] and the result is [W*s, H*s, F, out_channels],
// where s is the spatial compression ratio and F is
// `llama_cogvideo_vae_decoded_frames`.
//
// `chunked` selects the reference's `_decode` frame batching. It is NOT an
// optimisation flag: chunked and single-shot decodes DIFFER (measured
// max|diff| 5.6e-02 at LF=6), so the pipeline must pass true and a parity test
// against `decoder_full` must pass false.
size_t llama_cogvideo_vae_decode_bytes_for(const struct llama_cogvideo_vae_ctx * ctx,
                                               int latent_w, int latent_h, int latent_frames) {
    if (!ctx || ctx->block_out_channels.empty()) return 0;
    return llama_cogvideo_vae_decode_bytes(
            latent_w, latent_h, latent_frames,
            ctx->block_out_channels.data(), (int) ctx->block_out_channels.size(),
            ctx->temporal_compression_ratio, ctx->spatial_compression_ratio,
            ctx->frame_batch, ctx->im2col_budget);
}

size_t llama_cogvideo_vae_weight_bytes(const struct llama_cogvideo_vae_ctx * ctx) {
    if (!ctx || !ctx->buffer) return 0;
    return ggml_backend_buffer_get_size(ctx->buffer);
}

// ---- THE CHUNK WALK, AS ARITHMETIC --------------------------------------
//
// See the header. The clamp on `end` is the whole fix for the over-read: the
// reference's `z[:, :, start:end]` is a torch slice and clamps, this walk ends
// in a memcpy and did not. Everything else is the reference's own expression,
// remainder folded into the first batch.
int64_t llama_cogvideo_vae_chunk_count(int64_t latent_frames, int frame_batch, bool chunked) {
    if (latent_frames <= 0) return 0;
    if (!chunked) return 1;
    const int64_t fb = (frame_batch > 0) ? (int64_t) frame_batch : latent_frames;
    const int64_t n  = latent_frames / fb;
    return n > 0 ? n : 1;
}

bool llama_cogvideo_vae_chunk_span(int64_t latent_frames, int frame_batch, bool chunked,
                                        int64_t index, int64_t * start, int64_t * n_frames) {
    if (!start || !n_frames) return false;
    const int64_t n_batches = llama_cogvideo_vae_chunk_count(latent_frames, frame_batch, chunked);
    if (index < 0 || index >= n_batches) return false;

    if (!chunked) {
        *start = 0;
        *n_frames = latent_frames;
        return true;
    }

    const int64_t fb  = (frame_batch > 0) ? (int64_t) frame_batch : latent_frames;
    const int64_t rem = latent_frames % fb;

    int64_t s = fb * index + (index == 0 ? 0 : rem);
    int64_t e = fb * (index + 1) + rem;
    // THE CLAMP. Without it, LF=1 with fb=2 gives e=3 against a 1-frame latent.
    if (e > latent_frames) e = latent_frames;
    if (s > latent_frames) s = latent_frames;

    *start = s;
    *n_frames = e - s;
    return true;
}

struct ggml_tensor * llama_cogvideo_vae_decode(
        struct llama_cogvideo_vae_ctx * ctx,
        struct ggml_context * gctx,
        struct ggml_tensor * latents,
        bool chunked) {
    if (!ctx || !gctx || !latents) {
        fprintf(stderr, "%s: null argument\n", __func__);
        return nullptr;
    }
    if (!latents->data) {
        fprintf(stderr, "%s: latents tensor has no data\n", __func__);
        return nullptr;
    }
    const int64_t W = latents->ne[0], H = latents->ne[1];
    const int64_t LF = latents->ne[2], Z = latents->ne[3];
    if (Z != ctx->latent_channels) {
        fprintf(stderr, "%s: latent has %lld channels, VAE expects %d\n",
                __func__, (long long) Z, ctx->latent_channels);
        return nullptr;
    }

    g_cvvae_max_pieces_3d = 1;
    g_cvvae_max_pieces_2d = 1;

    cvvae_dump dump;
    if (const char * d = getenv("LLAMA_COGVIDEO_VAE_DUMP_DIR")) dump.dir = d;

    // The reference's chunk walk. It now lives in
    // `llama_cogvideo_vae_chunk_count` / `_chunk_span` so a test can
    // enumerate it without a model file -- see the header for why, and for the
    // heap over-read the missing clamp caused at LF < frame_batch.
    const int64_t n_batches = llama_cogvideo_vae_chunk_count(LF, ctx->frame_batch, chunked);

    cvvae_cache cache;
    cache.active = chunked && n_batches > 1;

    const int64_t sp = ctx->spatial_compression_ratio > 0 ? ctx->spatial_compression_ratio : 8;
    std::vector<std::vector<float>> pieces;
    std::vector<int64_t> piece_frames;
    int64_t total_frames = 0;

    for (int64_t bi = 0; bi < n_batches; bi++) {
        int64_t start = 0, nf = 0;
        if (!llama_cogvideo_vae_chunk_span(LF, ctx->frame_batch, chunked, bi, &start, &nf)) {
            continue;
        }
        if (nf <= 0) continue;

        // Host-side input for this chunk.
        const size_t in_bytes = (size_t) W * H * nf * Z * sizeof(float)
                              + 8 * ggml_tensor_overhead() + (1u << 20);
        // no_alloc + `ggml_backend_alloc_ctx_tensors`: the chunk input is a
        // graph input, so it has to live in the BACKEND's buffer. Round 4 gave
        // the graph a host pointer, which is only correct while the backend is
        // hardcoded to the CPU. The strided gather still happens on the host --
        // the channel stride is the whole LF block, so it is Z memcpys and not
        // one -- and the assembled chunk is then staged in a single set.
        struct ggml_init_params ip = { in_bytes, nullptr, /*no_alloc=*/true };
        struct ggml_context * ictx = ggml_init(ip);
        if (!ictx) { fprintf(stderr, "%s: input context alloc failed\n", __func__); return nullptr; }
        struct ggml_tensor * zt = ggml_new_tensor_4d(ictx, GGML_TYPE_F32, W, H, nf, Z);
        if (!zt) { ggml_free(ictx); return nullptr; }
        ggml_backend_buffer_t ibuf = ggml_backend_alloc_ctx_tensors(ictx, ctx->backend);
        if (!ibuf) {
            fprintf(stderr, "%s: failed to stage the chunk input on %s\n",
                    __func__, ctx->backend_name.c_str());
            ggml_free(ictx);
            return nullptr;
        }
        {
            std::vector<float> host((size_t) W * H * nf * Z);
            for (int64_t c = 0; c < Z; c++) {
                const float * src = (const float *) latents->data + (size_t) (c * LF + start) * W * H;
                memcpy(host.data() + (size_t) c * nf * W * H, src,
                       (size_t) nf * W * H * sizeof(float));
            }
            ggml_backend_tensor_set(zt, host.data(), 0, host.size() * sizeof(float));
        }

        // THE GRAPH NODE ARENA HAS TO GROW WITH THE SPLIT.
        //
        // Every height piece is a view, a cont, a conv (im2col + mul_mat +
        // reshape) and a concat -- call it 12 nodes with margin. Bounding the
        // im2col without growing this arena trades an allocation abort for a
        // `ggml_new_graph` node-limit abort at the same geometry, which is not
        // a fix. The piece count is derived from the WIDEST site (the first
        // full-resolution 3x3x3 conv, the one `decode_bytes` costs) and
        // applied to every 3-D conv site, which over-counts and is meant to:
        // the arena is metadata in a no_alloc context, so a generous bound
        // costs tens of MB and a tight one costs a crash.
        //
        // THE GUARD IS "DOES IT SPLIT", NOT "IS THERE A BUDGET". Testing
        // `im2col_budget > 0 && != SIZE_MAX` was right while the raw budget was
        // the only bound; with the index-space ceiling both of those sentinels
        // still split (0 and SIZE_MAX both clamp to the 4 GiB index cap), so
        // the arena would have stayed at 16384 while the builder emitted ~21
        // pieces across ~30 conv sites -- exactly the node-limit abort this
        // block exists to prevent. Ask the row derivation instead.
        size_t graph_size = 16384;
        {
            const int64_t OWp = W * sp, OHp = H * sp;
            const int64_t OD  = llama_cogvideo_vae_decoded_frames(
                                    nf, ctx->temporal_compression_ratio);
            const int64_t icw = ctx->block_out_channels.size() >= 2
                              ? ctx->block_out_channels[1] : ctx->block_out_channels[0];
            const long double pr = (long double) OWp * OD * icw * 27.0L * 4.0L;
            const size_t per_row = pr >= (long double) SIZE_MAX ? SIZE_MAX : (size_t) pr;
            const int64_t rows = llama_cogvideo_vae_conv_rows(OHp, per_row,
                                                                   ctx->im2col_budget);
            if (rows < OHp) {
                const int64_t pieces = rows > 0 ? (OHp + rows - 1) / rows : 1;
                int sites = 2;                                   // conv_in, conv_out
                sites += 2 * (int) ctx->mid_resnets.size();
                for (const auto & ub : ctx->up_blocks) sites += 2 * (int) ub.resnets.size() + 1;
                graph_size += (size_t) 12 * (size_t) pieces * (size_t) sites;
            }
        }
        const size_t gmem = ggml_tensor_overhead() * graph_size
                          + ggml_graph_overhead_custom(graph_size, false);
        struct ggml_init_params gp2 = { gmem, nullptr, true };
        struct ggml_context * g = ggml_init(gp2);
        if (!g) { ggml_backend_buffer_free(ibuf); ggml_free(ictx); return nullptr; }
        struct ggml_cgraph * gf = ggml_new_graph_custom(g, graph_size, false);

        cache.idx = 0;
        cvvae_dump * dp = (dump.on() && bi == 0) ? &dump : nullptr;
        if (dp) dp->stages.clear();

        struct ggml_tensor * out = cvvae_build_decoder(g, ctx, zt, &cache, dp,
                                                      ctx->im2col_budget);
        if (!out) {
            fprintf(stderr, "%s: failed to build the decoder graph for chunk %lld\n",
                    __func__, (long long) bi);
            ggml_free(g); ggml_backend_buffer_free(ibuf); ggml_free(ictx);
            return nullptr;
        }
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);
        if (dp) for (const auto & s : dp->stages) ggml_build_forward_expand(gf, s.second);
        for (auto * n : cache.out_nodes) if (n) ggml_build_forward_expand(gf, n);

        ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx->backend));
        if (!ga || !ggml_gallocr_alloc_graph(ga, gf)) {
            fprintf(stderr, "%s: failed to allocate the %d-node decoder graph\n",
                    __func__, ggml_graph_n_nodes(gf));
            if (ga) ggml_gallocr_free(ga);
            ggml_free(g); ggml_backend_buffer_free(ibuf); ggml_free(ictx);
            return nullptr;
        }

        // Feed the carried cache in AFTER allocation -- the slots are graph
        // inputs and have no backing store until now.
        for (size_t si = 0; si < cache.in_nodes.size(); si++) {
            struct ggml_tensor * n = cache.in_nodes[si];
            if (!n) continue;
            const cvvae_cache_slot & s = cache.slots[si];
            ggml_backend_tensor_set(n, s.data.data(), 0, s.data.size() * sizeof(float));
        }

        const enum ggml_status st = ggml_backend_graph_compute(ctx->backend, gf);
        if (st != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "%s: decoder graph compute failed (status %d) on chunk %lld\n",
                    __func__, (int) st, (long long) bi);
            ggml_gallocr_free(ga); ggml_free(g); ggml_backend_buffer_free(ibuf); ggml_free(ictx);
            return nullptr;
        }

        for (size_t si = 0; si < cache.out_nodes.size(); si++) {
            struct ggml_tensor * n = cache.out_nodes[si];
            if (!n) continue;
            cvvae_cache_slot & s = cache.slots[si];
            for (int d = 0; d < 4; d++) s.ne[d] = n->ne[d];
            s.data.resize((size_t) ggml_nelements(n));
            ggml_backend_tensor_get(n, s.data.data(), 0, s.data.size() * sizeof(float));
        }

        if (dp) dp->flush();

        piece_frames.push_back(out->ne[2]);
        total_frames += out->ne[2];
        pieces.emplace_back((size_t) ggml_nelements(out));
        ggml_backend_tensor_get(out, pieces.back().data(), 0,
                                pieces.back().size() * sizeof(float));

        ggml_gallocr_free(ga);
        ggml_free(g);
        ggml_backend_buffer_free(ibuf);
        ggml_free(ictx);
    }

    if (pieces.empty()) { fprintf(stderr, "%s: no chunk produced output\n", __func__); return nullptr; }

    const int64_t OW = W * sp, OH = H * sp, OC = ctx->out_channels;
    struct ggml_tensor * result = ggml_new_tensor_4d(gctx, GGML_TYPE_F32, OW, OH, total_frames, OC);
    if (!result) { fprintf(stderr, "%s: result tensor alloc failed\n", __func__); return nullptr; }

    // Concat on the TIME axis, which in [W, H, T, C] is interior -- so the
    // pieces interleave per channel rather than appending end to end.
    float * dst = (float *) result->data;
    for (int64_t c = 0; c < OC; c++) {
        int64_t t0 = 0;
        for (size_t p = 0; p < pieces.size(); p++) {
            const int64_t pf = piece_frames[p];
            const float * src = pieces[p].data() + (size_t) c * pf * OW * OH;
            memcpy(dst + (size_t) (c * total_frames + t0) * OW * OH, src,
                   (size_t) pf * OW * OH * sizeof(float));
            t0 += pf;
        }
    }
    return result;
}
