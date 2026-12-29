// SPDX-License-Identifier: MIT
// SIP-safe KILN Apple Silicon Metal 4 bridge for ggml-metal.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ggml-metal-kiln-apple.h"
#include "ggml-metal-impl.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#if defined(GGML_METAL_HAS_KILN_APPLE)

#include <kiln/gpu_apple.h>

extern const uint8_t kiln_apple_metallib_start[];
extern const uint8_t kiln_apple_metallib_end[];

struct ggml_metal_kiln_apple {
    pthread_mutex_t     mu;
    kiln_apple_gpu    * gpu;
    kiln_apple_ops    * ops;
    kiln_apple_buffer * pq4_1_scratch;
    uint64_t            pq4_1_scratch_bytes;
    int                 has_tensor_ops;
    int                 enabled;
};

static bool kiln_apple_env_enabled(void) {
    const char * v = getenv("GGML_METAL_KILN_APPLE");
    if (v != NULL && v[0] != '\0' &&
        (strcmp(v, "0") == 0 || strcmp(v, "false") == 0 || strcmp(v, "off") == 0)) {
        return false;
    }
    return true;
}

ggml_metal_kiln_apple_t ggml_metal_kiln_apple_init(void * mtl_device, void * mtl_queue) {
    if (!mtl_device || !kiln_apple_env_enabled()) {
        return NULL;
    }

    const size_t lib_size = (size_t)(kiln_apple_metallib_end - kiln_apple_metallib_start);
    if (lib_size < 88u || !kiln_apple_is_metallib(kiln_apple_metallib_start, lib_size)) {
        return NULL;
    }

    kiln_apple_gpu * gpu = NULL;
    if (kiln_apple_gpu_adopt_mtl(mtl_device, mtl_queue, &gpu) != 0 || !gpu) {
        return NULL;
    }

    kiln_apple_ops * ops = NULL;
    if (kiln_apple_ops_create_from_data(gpu, kiln_apple_metallib_start, lib_size, &ops) != 0 || !ops) {
        kiln_apple_close(gpu);
        return NULL;
    }

    struct ggml_metal_kiln_apple * ctx = (struct ggml_metal_kiln_apple *)calloc(1, sizeof(*ctx));
    if (!ctx) {
        kiln_apple_ops_destroy(ops);
        kiln_apple_close(gpu);
        return NULL;
    }

    pthread_mutex_init(&ctx->mu, NULL);
    ctx->gpu            = gpu;
    ctx->ops            = ops;
    ctx->has_tensor_ops = kiln_apple_supports_tensor_ops(gpu);
    ctx->enabled        = 1;
    return ctx;
}

void ggml_metal_kiln_apple_free(ggml_metal_kiln_apple_t ctx) {
    if (!ctx) {
        return;
    }
    pthread_mutex_lock(&ctx->mu);
    if (ctx->pq4_1_scratch) {
        kiln_apple_buffer_free(ctx->pq4_1_scratch);
        ctx->pq4_1_scratch = NULL;
    }
    kiln_apple_ops_destroy(ctx->ops);
    kiln_apple_close(ctx->gpu);
    pthread_mutex_unlock(&ctx->mu);
    pthread_mutex_destroy(&ctx->mu);
    free(ctx);
}

static ggml_metal_kiln_apple_t kiln_ctx_from_dev(ggml_metal_device_t dev) {
    if (!dev) {
        return NULL;
    }
    return (ggml_metal_kiln_apple_t)ggml_metal_device_get_kiln_apple(dev);
}

static const kiln_apple_buffer * wrap_mtl_checked(
        struct kiln_apple_mtl_view * view,
        struct ggml_metal_buffer_id  bid,
        const struct ggml_tensor   * t) {
    if (!bid.metal || !t) {
        return NULL;
    }
    id<MTLBuffer> buf = (id<MTLBuffer>)bid.metal;
    const uint64_t offs = (uint64_t)bid.offs;
    const uint64_t len  = (uint64_t)ggml_nbytes(t);
    const uint64_t cap  = (uint64_t)[buf length];
    if (offs > cap || len > cap - offs) {
        return NULL;
    }
    return kiln_apple_buffer_wrap_mtl(view, bid.metal, len, offs);
}

bool ggml_metal_kiln_apple_is_available(ggml_metal_device_t dev) {
    ggml_metal_kiln_apple_t kctx = kiln_ctx_from_dev(dev);
    return kctx != NULL && kctx->enabled != 0;
}

bool ggml_metal_kiln_apple_supports_mul_mat(ggml_metal_device_t dev, const struct ggml_tensor * op) {
    if (!ggml_metal_kiln_apple_is_available(dev) || !op || op->op != GGML_OP_MUL_MAT) {
        return false;
    }
    const struct ggml_tensor * w = op->src[0];
    const struct ggml_tensor * x = op->src[1];
    if (!w || !x || op->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32) {
        return false;
    }
    if (w->type != GGML_TYPE_PQ4_1 && w->type != GGML_TYPE_PQ4_2) {
        return false;
    }
    if (!ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(op)) {
        return false;
    }
    if (w->ne[2] != 1 || w->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1) {
        return false;
    }
    const int64_t K = w->ne[0];
    if (w->type == GGML_TYPE_PQ4_1 && (K % 128) != 0) {
        return false;
    }
    if (w->type == GGML_TYPE_PQ4_2 && (K % 256) != 0) {
        return false;
    }
    return true;
}

bool ggml_metal_kiln_apple_supports_fattn(ggml_metal_device_t dev, const struct ggml_tensor * op) {
    if (!ggml_metal_kiln_apple_is_available(dev) || !op || op->op != GGML_OP_FLASH_ATTN_EXT) {
        return false;
    }
    const struct ggml_tensor * q = op->src[0];
    const struct ggml_tensor * k = op->src[1];
    const struct ggml_tensor * v = op->src[2];
    if (!q || !k || !v) {
        return false;
    }
    if (q->type != GGML_TYPE_F32 || q->ne[1] != 1 || q->ne[3] != 1) {
        return false;
    }
    if (op->src[3] != NULL || op->src[4] != NULL || op->src[5] != NULL) {
        return false;
    }
    // Reject ALiBi (max_bias != 0) and Gemma2/3 logit softcapping (logit_softcap != 0),
    // which the compressed-KV Metal kernels do not apply.
    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const char *)op->op_params + sizeof(float) * 1, sizeof(float));
    memcpy(&logit_softcap, (const char *)op->op_params + sizeof(float) * 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }
    const int64_t d = q->ne[0];
    if (d != 64 && d != 128 && d != 256) {
        return false;
    }
    if (k->ne[0] != d || v->ne[0] != d || k->ne[1] != v->ne[1] || k->ne[2] != v->ne[2]) {
        return false;
    }
    if (k->ne[2] <= 0 || (q->ne[2] % k->ne[2]) != 0) {
        return false;
    }
    if (k->type == GGML_TYPE_OSCAR2 && v->type == GGML_TYPE_OSCAR2) {
        return ggml_is_contiguous(q) && ggml_is_contiguous(k) && ggml_is_contiguous(v);
    }
    if ((k->type == GGML_TYPE_TQ2_QJL || k->type == GGML_TYPE_TQ3_QJL) && v->type == GGML_TYPE_F16) {
        return ggml_is_contiguous(q) && ggml_is_contiguous(k) && ggml_is_contiguous(v);
    }
    return false;
}

bool ggml_metal_kiln_apple_mul_mat(
        ggml_metal_device_t         dev,
        ggml_metal_encoder_t        enc,
        const struct ggml_tensor  * op,
        struct ggml_metal_buffer_id bid_w,
        struct ggml_metal_buffer_id bid_x,
        struct ggml_metal_buffer_id bid_dst) {
    ggml_metal_kiln_apple_t kctx = kiln_ctx_from_dev(dev);
    if (!kctx || !kctx->enabled || !enc || !ggml_metal_kiln_apple_supports_mul_mat(dev, op)) {
        return false;
    }

    const struct ggml_tensor * w = op->src[0];
    const struct ggml_tensor * x = op->src[1];
    const uint32_t K = (uint32_t)w->ne[0];
    const uint32_t N = (uint32_t)w->ne[1];
    const uint32_t M = (uint32_t)x->ne[1];

    struct kiln_apple_mtl_view vw, vx, vy;
    const kiln_apple_buffer * bw = wrap_mtl_checked(&vw, bid_w,   w);
    const kiln_apple_buffer * bx = wrap_mtl_checked(&vx, bid_x,   x);
    const kiln_apple_buffer * by = wrap_mtl_checked(&vy, bid_dst, op);
    if (!bw || !bx || !by) {
        return false;
    }

    void * raw_enc = ggml_metal_encoder_get_mtl_encoder(enc);
    if (!raw_enc) {
        return false;
    }

    int rc = -1;
    pthread_mutex_lock(&kctx->mu);
    kiln_apple_gpu_set_external_encoder(kctx->gpu, raw_enc);

    if (w->type == GGML_TYPE_PQ4_1) {
        const uint64_t need = (uint64_t)M * (uint64_t)K * sizeof(float);
        if (!kctx->pq4_1_scratch || kctx->pq4_1_scratch_bytes < need) {
            if (kctx->pq4_1_scratch) {
                kiln_apple_buffer_free(kctx->pq4_1_scratch);
                kctx->pq4_1_scratch = NULL;
                kctx->pq4_1_scratch_bytes = 0;
            }
            const uint64_t cap = need < (1ULL << 20) ? (1ULL << 20) : need;
            if (kiln_apple_buffer_alloc(kctx->gpu, cap, KILN_GPU_HEAP_VRAM,
                                        &kctx->pq4_1_scratch, NULL, NULL) == 0) {
                kctx->pq4_1_scratch_bytes = cap;
            }
        }
        if (kctx->pq4_1_scratch) {
            rc = kiln_apple_ops_pq4_1_matmul(
                kctx->ops, bw, bx, kctx->pq4_1_scratch, (kiln_apple_buffer *)by,
                M, N, K, kctx->has_tensor_ops, 1);
        }
    } else if (w->type == GGML_TYPE_PQ4_2) {
        rc = kiln_apple_ops_pq4_2_octo16_matmul(
            kctx->ops, bw, bx, NULL, (kiln_apple_buffer *)by,
            M, N, K, kctx->has_tensor_ops, 1);
    }

    kiln_apple_gpu_set_external_encoder(kctx->gpu, NULL);
    pthread_mutex_unlock(&kctx->mu);
    return rc == 0;
}

bool ggml_metal_kiln_apple_flute4(
        ggml_metal_device_t         dev,
        ggml_metal_encoder_t        enc,
        const struct ggml_tensor  * op,
        struct ggml_metal_buffer_id bid_p,
        struct ggml_metal_buffer_id bid_s,
        struct ggml_metal_buffer_id bid_lut,
        struct ggml_metal_buffer_id bid_x,
        struct ggml_metal_buffer_id bid_dst,
        int32_t                     group_size) {
    ggml_metal_kiln_apple_t kctx = kiln_ctx_from_dev(dev);
    if (!kctx || !kctx->enabled || !enc || !op || op->op != GGML_OP_FLUTE_LUT_MUL_MAT) {
        return false;
    }

    const struct ggml_tensor * packed  = op->src[0];
    const struct ggml_tensor * scales  = op->src[1];
    const struct ggml_tensor * vec_lut = op->src[2];
    const struct ggml_tensor * x       = op->src[3];
    if (!packed || !scales || !vec_lut || !x) {
        return false;
    }
    if (scales->type != GGML_TYPE_F16 || x->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(packed) || !ggml_is_contiguous(scales) ||
        !ggml_is_contiguous(vec_lut) || !ggml_is_contiguous(x) || !ggml_is_contiguous(op)) {
        return false;
    }
    if ((bid_p.offs & 3u) != 0u || (bid_x.offs & 15u) != 0u) {
        return false;
    }

    const uint32_t K = (uint32_t)x->ne[0];
    const uint32_t N = (uint32_t)op->ne[0];
    const uint32_t M = (uint32_t)op->ne[1];
    if (group_size <= 0 || (K % 64u) != 0u || (K % (uint32_t)group_size) != 0u) {
        return false;
    }
    // Use KILN Metal 4 TensorOps (MPP) for M >= 2 prefill AND 4-row-per-simdgroup GEMV for M == 1!
    if (M > 1u && !kctx->has_tensor_ops) {
        return false;
    }

    struct kiln_apple_mtl_view vp, vs, vl, vx, vy;
    const kiln_apple_buffer * bp = wrap_mtl_checked(&vp, bid_p,   packed);
    const kiln_apple_buffer * bs = wrap_mtl_checked(&vs, bid_s,   scales);
    const kiln_apple_buffer * bl = wrap_mtl_checked(&vl, bid_lut, vec_lut);
    const kiln_apple_buffer * bx = wrap_mtl_checked(&vx, bid_x,   x);
    const kiln_apple_buffer * by = wrap_mtl_checked(&vy, bid_dst, op);
    void * raw_enc = ggml_metal_encoder_get_mtl_encoder(enc);
    if (!bp || !bs || !bl || !bx || !by || !raw_enc) {
        return false;
    }

    pthread_mutex_lock(&kctx->mu);
    kiln_apple_gpu_set_external_encoder(kctx->gpu, raw_enc);
    int rc = kiln_apple_ops_flute4_matmul(
        kctx->ops, bp, bs, bl, bx, (kiln_apple_buffer *)by,
        M, N, K, (uint32_t)group_size, kctx->has_tensor_ops, 1);
    kiln_apple_gpu_set_external_encoder(kctx->gpu, NULL);
    pthread_mutex_unlock(&kctx->mu);
    return rc == 0;
}

bool ggml_metal_kiln_apple_qtip(
        ggml_metal_device_t         dev,
        ggml_metal_encoder_t        enc,
        const struct ggml_tensor  * op,
        struct ggml_metal_buffer_id bid_p,
        struct ggml_metal_buffer_id bid_s,
        struct ggml_metal_buffer_id bid_st,
        struct ggml_metal_buffer_id bid_cb,
        struct ggml_metal_buffer_id bid_x,
        struct ggml_metal_buffer_id bid_dst,
        int32_t                     d_in,
        int32_t                     L,
        int32_t                     R,
        int32_t                     group_size) {
    ggml_metal_kiln_apple_t kctx = kiln_ctx_from_dev(dev);
    if (!kctx || !kctx->enabled || !enc || !op || op->op != GGML_OP_QTIP_MUL_MAT) {
        return false;
    }
    if ((R != 2 && R != 4) || L <= 0 || L > 12 || group_size <= 0 ||
        (d_in % 64) != 0 || (d_in % group_size) != 0) {
        return false;
    }

    const struct ggml_tensor * packed   = op->src[0];
    const struct ggml_tensor * scales   = op->src[1];
    const struct ggml_tensor * init_st  = op->src[2];
    const struct ggml_tensor * codebook = op->src[3];
    const struct ggml_tensor * x        = op->src[4];
    if (!packed || !scales || !init_st || !codebook || !x) {
        return false;
    }
    if (scales->type != GGML_TYPE_F16 || x->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(packed) || !ggml_is_contiguous(scales) ||
        !ggml_is_contiguous(init_st) || !ggml_is_contiguous(codebook) ||
        !ggml_is_contiguous(x) || !ggml_is_contiguous(op)) {
        return false;
    }
    if ((bid_p.offs & 3u) != 0u || (bid_x.offs & 15u) != 0u) {
        return false;
    }

    const uint32_t K = (uint32_t)d_in;
    const uint32_t N = (uint32_t)op->ne[0];
    const uint32_t M = (uint32_t)op->ne[1];
    if (M > 1u && !kctx->has_tensor_ops) {
        return false;
    }

    struct kiln_apple_mtl_view vp, vs, vst, vcb, vx, vy;
    const kiln_apple_buffer * bp  = wrap_mtl_checked(&vp,  bid_p,   packed);
    const kiln_apple_buffer * bs  = wrap_mtl_checked(&vs,  bid_s,   scales);
    const kiln_apple_buffer * bst = wrap_mtl_checked(&vst, bid_st,  init_st);
    const kiln_apple_buffer * bcb = wrap_mtl_checked(&vcb, bid_cb,  codebook);
    const kiln_apple_buffer * bx  = wrap_mtl_checked(&vx,  bid_x,   x);
    const kiln_apple_buffer * by  = wrap_mtl_checked(&vy,  bid_dst, op);
    void * raw_enc = ggml_metal_encoder_get_mtl_encoder(enc);
    if (!bp || !bs || !bst || !bcb || !bx || !by || !raw_enc) {
        return false;
    }

    pthread_mutex_lock(&kctx->mu);
    kiln_apple_gpu_set_external_encoder(kctx->gpu, raw_enc);
    int rc = kiln_apple_ops_qtip_matmul(
        kctx->ops, bp, bs, bst, bcb, bx, (kiln_apple_buffer *)by,
        M, N, K, (uint32_t)R, (uint32_t)L, (uint32_t)group_size, kctx->has_tensor_ops, 1);
    kiln_apple_gpu_set_external_encoder(kctx->gpu, NULL);
    pthread_mutex_unlock(&kctx->mu);
    return rc == 0;
}

bool ggml_metal_kiln_apple_fattn_decode(
        ggml_metal_device_t         dev,
        ggml_metal_encoder_t        enc,
        const struct ggml_tensor  * op,
        struct ggml_metal_buffer_id bid_q,
        struct ggml_metal_buffer_id bid_k,
        struct ggml_metal_buffer_id bid_v,
        struct ggml_metal_buffer_id bid_dst,
        float                       scale) {
    ggml_metal_kiln_apple_t kctx = kiln_ctx_from_dev(dev);
    if (!kctx || !kctx->enabled || !enc || !ggml_metal_kiln_apple_supports_fattn(dev, op)) {
        return false;
    }

    const struct ggml_tensor * q = op->src[0];
    const struct ggml_tensor * k = op->src[1];
    const struct ggml_tensor * v = op->src[2];
    const uint32_t d         = (uint32_t)q->ne[0];
    const uint32_t n_head_q  = (uint32_t)q->ne[2];
    const uint32_t n_kv      = (uint32_t)k->ne[1];
    const uint32_t n_head_kv = (uint32_t)k->ne[2];

    struct kiln_apple_mtl_view vq, vk, vv, vo;
    const kiln_apple_buffer * bq = wrap_mtl_checked(&vq, bid_q,   q);
    const kiln_apple_buffer * bk = wrap_mtl_checked(&vk, bid_k,   k);
    const kiln_apple_buffer * bv = wrap_mtl_checked(&vv, bid_v,   v);
    const kiln_apple_buffer * bo = wrap_mtl_checked(&vo, bid_dst, op);
    void * raw_enc = ggml_metal_encoder_get_mtl_encoder(enc);
    if (!bq || !bk || !bv || !bo || !raw_enc) {
        return false;
    }

    int rc = -1;
    pthread_mutex_lock(&kctx->mu);
    kiln_apple_gpu_set_external_encoder(kctx->gpu, raw_enc);

    if (k->type == GGML_TYPE_OSCAR2) {
        rc = kiln_apple_ops_oscar2_decode(
            kctx->ops, bq, bk, bv, NULL, NULL, NULL, NULL, (kiln_apple_buffer *)bo,
            n_head_q, n_head_kv, n_kv, d, scale, 0u, 0u, 1);
    } else if (k->type == GGML_TYPE_TQ2_QJL || k->type == GGML_TYPE_TQ3_QJL) {
        const uint32_t bits = (k->type == GGML_TYPE_TQ2_QJL) ? 2u : 3u;
        rc = kiln_apple_ops_tq_qjl_decode(
            kctx->ops, bq, bk, bv, (kiln_apple_buffer *)bo,
            n_head_q, n_head_kv, n_kv, d, bits, 1, scale,
            0x5451325f524f5431ULL, 0x5451325f514a4c31ULL, 1);
    }

    kiln_apple_gpu_set_external_encoder(kctx->gpu, NULL);
    pthread_mutex_unlock(&kctx->mu);
    return rc == 0;
}

#else

ggml_metal_kiln_apple_t ggml_metal_kiln_apple_init(void * mtl_device, void * mtl_queue) {
    (void)mtl_device; (void)mtl_queue;
    return NULL;
}
void ggml_metal_kiln_apple_free(ggml_metal_kiln_apple_t ctx) {
    (void)ctx;
}
bool ggml_metal_kiln_apple_is_available(ggml_metal_device_t dev) { (void)dev; return false; }
bool ggml_metal_kiln_apple_supports_mul_mat(ggml_metal_device_t dev, const struct ggml_tensor * op) { (void)dev; (void)op; return false; }
bool ggml_metal_kiln_apple_supports_fattn(ggml_metal_device_t dev, const struct ggml_tensor * op) { (void)dev; (void)op; return false; }
bool ggml_metal_kiln_apple_mul_mat(ggml_metal_device_t dev, ggml_metal_encoder_t enc, const struct ggml_tensor * op,
        struct ggml_metal_buffer_id bid_w, struct ggml_metal_buffer_id bid_x, struct ggml_metal_buffer_id bid_dst) {
    (void)dev; (void)enc; (void)op; (void)bid_w; (void)bid_x; (void)bid_dst; return false;
}
bool ggml_metal_kiln_apple_flute4(ggml_metal_device_t dev, ggml_metal_encoder_t enc, const struct ggml_tensor * op,
        struct ggml_metal_buffer_id bid_p, struct ggml_metal_buffer_id bid_s, struct ggml_metal_buffer_id bid_lut,
        struct ggml_metal_buffer_id bid_x, struct ggml_metal_buffer_id bid_dst, int32_t group_size) {
    (void)dev; (void)enc; (void)op; (void)bid_p; (void)bid_s; (void)bid_lut; (void)bid_x; (void)bid_dst; (void)group_size; return false;
}
bool ggml_metal_kiln_apple_qtip(ggml_metal_device_t dev, ggml_metal_encoder_t enc, const struct ggml_tensor * op,
        struct ggml_metal_buffer_id bid_p, struct ggml_metal_buffer_id bid_s, struct ggml_metal_buffer_id bid_st,
        struct ggml_metal_buffer_id bid_cb, struct ggml_metal_buffer_id bid_x, struct ggml_metal_buffer_id bid_dst,
        int32_t d_in, int32_t L, int32_t R, int32_t group_size) {
    (void)dev; (void)enc; (void)op; (void)bid_p; (void)bid_s; (void)bid_st; (void)bid_cb; (void)bid_x; (void)bid_dst;
    (void)d_in; (void)L; (void)R; (void)group_size; return false;
}
bool ggml_metal_kiln_apple_fattn_decode(ggml_metal_device_t dev, ggml_metal_encoder_t enc, const struct ggml_tensor * op,
        struct ggml_metal_buffer_id bid_q, struct ggml_metal_buffer_id bid_k, struct ggml_metal_buffer_id bid_v,
        struct ggml_metal_buffer_id bid_dst, float scale) {
    (void)dev; (void)enc; (void)op; (void)bid_q; (void)bid_k; (void)bid_v; (void)bid_dst; (void)scale; return false;
}

#endif

// =============================================================================
// SIP-Safe Metal 4 StateQuant Dispatch Plumbing (DAMP INT8 & LeapQuant INT4)
// Loads precompiled / embedded statequant kernels via public Metal APIs with
// strict MRR (non-ARC) retain/release discipline and zero relative-path I/O.
// =============================================================================

#if defined(GGML_METAL_EMBED_LIBRARY)
extern const char ggml_metallib_statequant_start[];
extern const char ggml_metallib_statequant_end[];
#endif

struct ggml_metal_statequant_damp_kargs {
    uint32_t H;
    uint32_t K;
    uint32_t V;
    uint32_t outlier_k;
    float    scale;
    uint32_t has_head_mask;
    uint32_t has_outliers;
    uint32_t pad;
};

struct ggml_metal_statequant_leap_kargs {
    uint32_t H;
    uint32_t K;
    uint32_t V;
    uint32_t n_comp;
    float    scale;
    uint32_t write_window_f32;
    uint32_t pad0;
    uint32_t pad1;
};

static pthread_mutex_t             g_sq_metal_mu   = PTHREAD_MUTEX_INITIALIZER;
static id<MTLDevice>               g_sq_metal_dev  = nil;
static id<MTLComputePipelineState> g_sq_pso_damp_2 = nil;
static id<MTLComputePipelineState> g_sq_pso_damp_4 = nil;
static id<MTLComputePipelineState> g_sq_pso_leap_2 = nil;
static id<MTLComputePipelineState> g_sq_pso_leap_4 = nil;

static void ggml_metal_statequant_release_pipelines_locked(void) {
    if (g_sq_pso_damp_2) { [g_sq_pso_damp_2 release]; g_sq_pso_damp_2 = nil; }
    if (g_sq_pso_damp_4) { [g_sq_pso_damp_4 release]; g_sq_pso_damp_4 = nil; }
    if (g_sq_pso_leap_2) { [g_sq_pso_leap_2 release]; g_sq_pso_leap_2 = nil; }
    if (g_sq_pso_leap_4) { [g_sq_pso_leap_4 release]; g_sq_pso_leap_4 = nil; }
    if (g_sq_metal_dev)  { [g_sq_metal_dev  release]; g_sq_metal_dev  = nil; }
}

static void ggml_metal_dspark_mega_release_device(void * mtl_device);

void ggml_metal_statequant_release_device(void * mtl_device) {
    pthread_mutex_lock(&g_sq_metal_mu);
    if (!mtl_device || g_sq_metal_dev == (id<MTLDevice>)mtl_device) {
        ggml_metal_statequant_release_pipelines_locked();
    }
    pthread_mutex_unlock(&g_sq_metal_mu);
    ggml_metal_dspark_mega_release_device(mtl_device);
}

static bool sq_mtl_buf_ok(struct ggml_metal_buffer_id bid, size_t nbytes) {
    if (!bid.metal) {
        return false;
    }
    id<MTLBuffer> buf = (id<MTLBuffer>)bid.metal;
    const NSUInteger len = [buf length];
    return bid.offs <= (size_t)len && nbytes <= (size_t)len - bid.offs;
}

static id<MTLLibrary> ggml_metal_statequant_load_library(id<MTLDevice> device) {
    NSError * err = nil;

    // 1. Try precompiled default.metallib in the app bundle / default library
    id<MTLLibrary> lib = [device newDefaultLibrary];
    if (lib) {
        id<MTLFunction> probe = [lib newFunctionWithName:@"kernel_statequant_damp_int8_gdn_step_4"];
        if (probe) {
            [probe release];
            return lib;
        }
        [lib release];
        lib = nil;
    }

    // 2. Try precompiled default.metallib next to the running executable (zero Xcode runtime compile)
    NSString * exe_dir = [[[NSProcessInfo processInfo] arguments][0] stringByDeletingLastPathComponent];
    if (exe_dir && [exe_dir length] > 0) {
        NSString * metallib_path = [exe_dir stringByAppendingPathComponent:@"default.metallib"];
        if ([[NSFileManager defaultManager] fileExistsAtPath:metallib_path]) {
            NSURL * url = [NSURL fileURLWithPath:metallib_path];
            lib = [device newLibraryWithURL:url error:&err];
            if (!lib && err) {
                fprintf(stderr, "ggml_metal_statequant: failed to load %s: %s\n",
                        [metallib_path UTF8String], [[err localizedDescription] UTF8String]);
                err = nil;
            }
            if (lib) {
                id<MTLFunction> probe = [lib newFunctionWithName:@"kernel_statequant_damp_int8_gdn_step_4"];
                if (probe) {
                    [probe release];
                    return lib;
                }
                [lib release];
                lib = nil;
            }
        }
    }

#if defined(GGML_METAL_EMBED_LIBRARY)
    // 3. Embedded in-memory Metal library source (compiled at build time into __DATA,__ggml_metallib)
    const size_t src_len = (size_t)(ggml_metallib_statequant_end - ggml_metallib_statequant_start);
    if (src_len > 0u) {
        NSString * src = [[NSString alloc] initWithBytesNoCopy:(void *)ggml_metallib_statequant_start
                                                        length:src_len
                                                      encoding:NSUTF8StringEncoding
                                                  freeWhenDone:NO];
        if (src) {
            MTLCompileOptions * opts = [[MTLCompileOptions alloc] init];
            opts.fastMathEnabled = YES;
            lib = [device newLibraryWithSource:src options:opts error:&err];
            [opts release];
            [src release];
            if (lib) {
                return lib;
            }
            if (err) {
                fprintf(stderr, "ggml_metal_statequant: failed to compile embedded statequant.metal: %s\n",
                        [[err localizedDescription] UTF8String]);
            }
        }
    }
#endif

    return nil;
}

static bool ggml_metal_statequant_ensure_pipelines_locked(id<MTLDevice> device) {
    if (!device) {
        return false;
    }
    if (g_sq_metal_dev == device &&
        g_sq_pso_damp_2 != nil && g_sq_pso_damp_4 != nil &&
        g_sq_pso_leap_2 != nil && g_sq_pso_leap_4 != nil) {
        return true;
    }

    // Release any previously cached pipelines / device before creating new ones (strict MRR)
    ggml_metal_statequant_release_pipelines_locked();

    bool ok = false;
    @autoreleasepool {
        id<MTLLibrary> lib = ggml_metal_statequant_load_library(device);
        if (!lib) {
            return false;
        }

        id<MTLFunction> f_d2 = [lib newFunctionWithName:@"kernel_statequant_damp_int8_gdn_step_2"];
        id<MTLFunction> f_d4 = [lib newFunctionWithName:@"kernel_statequant_damp_int8_gdn_step_4"];
        id<MTLFunction> f_l2 = [lib newFunctionWithName:@"kernel_statequant_leap_int4_gdn_step_2"];
        id<MTLFunction> f_l4 = [lib newFunctionWithName:@"kernel_statequant_leap_int4_gdn_step_4"];

        NSError * err_d2 = nil;
        NSError * err_d4 = nil;
        NSError * err_l2 = nil;
        NSError * err_l4 = nil;
        id<MTLComputePipelineState> p_d2 = f_d2 ? [device newComputePipelineStateWithFunction:f_d2 error:&err_d2] : nil;
        id<MTLComputePipelineState> p_d4 = f_d4 ? [device newComputePipelineStateWithFunction:f_d4 error:&err_d4] : nil;
        id<MTLComputePipelineState> p_l2 = f_l2 ? [device newComputePipelineStateWithFunction:f_l2 error:&err_l2] : nil;
        id<MTLComputePipelineState> p_l4 = f_l4 ? [device newComputePipelineStateWithFunction:f_l4 error:&err_l4] : nil;

        if (f_d2) [f_d2 release];
        if (f_d4) [f_d4 release];
        if (f_l2) [f_l2 release];
        if (f_l4) [f_l4 release];
        [lib release];

        if (p_d2 && p_d4 && p_l2 && p_l4) {
            g_sq_metal_dev  = [device retain];
            g_sq_pso_damp_2 = p_d2;
            g_sq_pso_damp_4 = p_d4;
            g_sq_pso_leap_2 = p_l2;
            g_sq_pso_leap_4 = p_l4;
            ok = true;
        } else {
            NSError * first_err = err_d2 ? err_d2 : (err_d4 ? err_d4 : (err_l2 ? err_l2 : err_l4));
            fprintf(stderr, "ggml_metal_statequant: failed to create one or more statequant compute pipelines%s%s\n",
                    first_err ? ": " : "",
                    first_err ? [[first_err localizedDescription] UTF8String] : "");
            if (p_d2) [p_d2 release];
            if (p_d4) [p_d4 release];
            if (p_l2) [p_l2 release];
            if (p_l4) [p_l4 release];
        }
    }
    return ok;
}

bool ggml_metal_statequant_damp_int8_step(
        void *                      mtl_device,
        void *                      mtl_encoder,
        const char *                kernel_dir_opt,
        struct ggml_metal_buffer_id bid_q,
        struct ggml_metal_buffer_id bid_k,
        struct ggml_metal_buffer_id bid_v,
        struct ggml_metal_buffer_id bid_g,
        struct ggml_metal_buffer_id bid_beta,
        struct ggml_metal_buffer_id bid_head_mask,
        struct ggml_metal_buffer_id bid_s_q8,
        struct ggml_metal_buffer_id bid_s_scale,
        struct ggml_metal_buffer_id bid_s_fp16,
        struct ggml_metal_buffer_id bid_outlier_idx,
        struct ggml_metal_buffer_id bid_outlier_fp16,
        struct ggml_metal_buffer_id bid_dst,
        uint32_t                    H,
        uint32_t                    K,
        uint32_t                    V,
        uint32_t                    outlier_k,
        float                       scale) {
    (void)kernel_dir_opt;
    if (!mtl_device || !mtl_encoder || (K != 64u && K != 128u) || H == 0u || V == 0u) {
        return false;
    }

    const size_t hk_bytes  = (size_t)H * K * sizeof(float);
    const size_t hv_f32    = (size_t)H * V * sizeof(float);
    const size_t hv_f16    = (size_t)H * V * sizeof(uint16_t);
    const size_t h_f32     = (size_t)H * sizeof(float);
    const size_t hkv_i8    = (size_t)H * V * K;
    const size_t hkv_f16   = (size_t)H * V * K * sizeof(uint16_t);
    const bool has_mask    = bid_head_mask.metal != NULL;
    const bool has_out     = bid_outlier_idx.metal != NULL && bid_outlier_fp16.metal != NULL && outlier_k > 0u;
    if (!sq_mtl_buf_ok(bid_q, hk_bytes) ||
        !sq_mtl_buf_ok(bid_k, hk_bytes) ||
        !sq_mtl_buf_ok(bid_v, hv_f32) ||
        !sq_mtl_buf_ok(bid_g, h_f32) ||
        !sq_mtl_buf_ok(bid_beta, h_f32) ||
        !sq_mtl_buf_ok(bid_s_q8, hkv_i8) ||
        !sq_mtl_buf_ok(bid_s_scale, hv_f16) ||
        !sq_mtl_buf_ok(bid_dst, hv_f32) ||
        (has_mask && (!sq_mtl_buf_ok(bid_head_mask, (size_t)H) ||
                      (bid_s_fp16.metal != NULL && !sq_mtl_buf_ok(bid_s_fp16, hkv_f16)))) ||
        (has_out && (!sq_mtl_buf_ok(bid_outlier_idx, (size_t)H * outlier_k * sizeof(uint16_t)) ||
                     !sq_mtl_buf_ok(bid_outlier_fp16, (size_t)H * outlier_k * V * sizeof(uint16_t))))) {
        return false;
    }

    id<MTLDevice> dev = (id<MTLDevice>)mtl_device;
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)mtl_encoder;

    pthread_mutex_lock(&g_sq_metal_mu);
    const bool ready = ggml_metal_statequant_ensure_pipelines_locked(dev);
    id<MTLComputePipelineState> pso = ready ? [((K == 64u) ? g_sq_pso_damp_2 : g_sq_pso_damp_4) retain] : nil;
    pthread_mutex_unlock(&g_sq_metal_mu);

    if (!pso) {
        return false;
    }

    struct ggml_metal_statequant_damp_kargs args = {
        H, K, V, outlier_k, scale,
        bid_head_mask.metal != NULL ? 1u : 0u,
        (bid_outlier_idx.metal != NULL && bid_outlier_fp16.metal != NULL && outlier_k > 0u) ? 1u : 0u,
        0u
    };

    id<MTLBuffer> fallback_buf = (id<MTLBuffer>)bid_s_q8.metal;
    [enc setComputePipelineState:pso];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)bid_q.metal            offset:bid_q.offs            atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)bid_k.metal            offset:bid_k.offs            atIndex:2];
    [enc setBuffer:(id<MTLBuffer>)bid_v.metal            offset:bid_v.offs            atIndex:3];
    [enc setBuffer:(id<MTLBuffer>)bid_g.metal            offset:bid_g.offs            atIndex:4];
    [enc setBuffer:(id<MTLBuffer>)bid_beta.metal         offset:bid_beta.offs         atIndex:5];
    [enc setBuffer:(bid_head_mask.metal    ? (id<MTLBuffer>)bid_head_mask.metal    : fallback_buf) offset:(bid_head_mask.metal    ? bid_head_mask.offs    : 0) atIndex:6];
    [enc setBuffer:(id<MTLBuffer>)bid_s_q8.metal         offset:bid_s_q8.offs         atIndex:7];
    [enc setBuffer:(id<MTLBuffer>)bid_s_scale.metal      offset:bid_s_scale.offs      atIndex:8];
    [enc setBuffer:(bid_s_fp16.metal       ? (id<MTLBuffer>)bid_s_fp16.metal       : fallback_buf) offset:(bid_s_fp16.metal       ? bid_s_fp16.offs       : 0) atIndex:9];
    [enc setBuffer:(bid_outlier_idx.metal  ? (id<MTLBuffer>)bid_outlier_idx.metal  : fallback_buf) offset:(bid_outlier_idx.metal  ? bid_outlier_idx.offs  : 0) atIndex:10];
    [enc setBuffer:(bid_outlier_fp16.metal ? (id<MTLBuffer>)bid_outlier_fp16.metal : fallback_buf) offset:(bid_outlier_fp16.metal ? bid_outlier_fp16.offs : 0) atIndex:11];
    [enc setBuffer:(id<MTLBuffer>)bid_dst.metal          offset:bid_dst.offs          atIndex:12];

    const NSUInteger nsg_cols = 4;
    MTLSize tg_size   = MTLSizeMake(32, nsg_cols, 1);
    MTLSize grid_size = MTLSizeMake((V + nsg_cols - 1) / nsg_cols, H, 1);
    [enc dispatchThreadgroups:grid_size threadsPerThreadgroup:tg_size];
    [pso release];
    return true;
}

bool ggml_metal_statequant_leap_int4_step(
        void *                      mtl_device,
        void *                      mtl_encoder,
        const char *                kernel_dir_opt,
        struct ggml_metal_buffer_id bid_q,
        struct ggml_metal_buffer_id bid_k,
        struct ggml_metal_buffer_id bid_v,
        struct ggml_metal_buffer_id bid_g,
        struct ggml_metal_buffer_id bid_beta,
        struct ggml_metal_buffer_id bid_s_q4,
        struct ggml_metal_buffer_id bid_s_gscale,
        struct ggml_metal_buffer_id bid_comp_slots,
        struct ggml_metal_buffer_id bid_window_f32,
        struct ggml_metal_buffer_id bid_dst,
        uint32_t                    H,
        uint32_t                    K,
        uint32_t                    V,
        uint32_t                    n_comp,
        float                       scale) {
    (void)kernel_dir_opt;
    if (!mtl_device || !mtl_encoder || (K != 64u && K != 128u) || H == 0u || V == 0u) {
        return false;
    }

    const size_t hk_bytes   = (size_t)H * K * sizeof(float);
    const size_t hv_f32     = (size_t)H * V * sizeof(float);
    const size_t h_f32      = (size_t)H * sizeof(float);
    const size_t hkv_q4     = (size_t)H * V * (K / 2u);
    const size_t hkv_gsc    = (size_t)H * V * (K / 32u) * sizeof(uint16_t);
    const size_t hkv_f32    = (size_t)H * V * K * sizeof(float);
    const size_t comp_bytes = (size_t)H * n_comp * 8u;
    if (!sq_mtl_buf_ok(bid_q, hk_bytes) ||
        !sq_mtl_buf_ok(bid_k, hk_bytes) ||
        !sq_mtl_buf_ok(bid_v, hv_f32) ||
        !sq_mtl_buf_ok(bid_g, h_f32) ||
        !sq_mtl_buf_ok(bid_beta, h_f32) ||
        !sq_mtl_buf_ok(bid_s_q4, hkv_q4) ||
        !sq_mtl_buf_ok(bid_s_gscale, hkv_gsc) ||
        !sq_mtl_buf_ok(bid_dst, hv_f32) ||
        (bid_comp_slots.metal != NULL && n_comp > 0u && !sq_mtl_buf_ok(bid_comp_slots, comp_bytes)) ||
        (bid_window_f32.metal != NULL && !sq_mtl_buf_ok(bid_window_f32, hkv_f32))) {
        return false;
    }

    id<MTLDevice> dev = (id<MTLDevice>)mtl_device;
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)mtl_encoder;

    pthread_mutex_lock(&g_sq_metal_mu);
    const bool ready = ggml_metal_statequant_ensure_pipelines_locked(dev);
    id<MTLComputePipelineState> pso = ready ? [((K == 64u) ? g_sq_pso_leap_2 : g_sq_pso_leap_4) retain] : nil;
    pthread_mutex_unlock(&g_sq_metal_mu);

    if (!pso) {
        return false;
    }

    struct ggml_metal_statequant_leap_kargs args = {
        H, K, V,
        bid_comp_slots.metal != NULL ? n_comp : 0u,
        scale,
        bid_window_f32.metal != NULL ? 1u : 0u,
        0u, 0u
    };

    id<MTLBuffer> fallback_buf = (id<MTLBuffer>)bid_s_q4.metal;
    [enc setComputePipelineState:pso];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)bid_q.metal       offset:bid_q.offs       atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)bid_k.metal       offset:bid_k.offs       atIndex:2];
    [enc setBuffer:(id<MTLBuffer>)bid_v.metal       offset:bid_v.offs       atIndex:3];
    [enc setBuffer:(id<MTLBuffer>)bid_g.metal       offset:bid_g.offs       atIndex:4];
    [enc setBuffer:(id<MTLBuffer>)bid_beta.metal    offset:bid_beta.offs    atIndex:5];
    [enc setBuffer:(id<MTLBuffer>)bid_s_q4.metal    offset:bid_s_q4.offs    atIndex:6];
    [enc setBuffer:(id<MTLBuffer>)bid_s_gscale.metal offset:bid_s_gscale.offs atIndex:7];
    [enc setBuffer:(bid_comp_slots.metal ? (id<MTLBuffer>)bid_comp_slots.metal : fallback_buf) offset:(bid_comp_slots.metal ? bid_comp_slots.offs : 0) atIndex:8];
    [enc setBuffer:(bid_window_f32.metal ? (id<MTLBuffer>)bid_window_f32.metal : fallback_buf) offset:(bid_window_f32.metal ? bid_window_f32.offs : 0) atIndex:9];
    [enc setBuffer:(id<MTLBuffer>)bid_dst.metal     offset:bid_dst.offs     atIndex:10];

    const NSUInteger nsg_cols = 4;
    MTLSize tg_size   = MTLSizeMake(32, nsg_cols, 1);
    MTLSize grid_size = MTLSizeMake((V + nsg_cols - 1) / nsg_cols, H, 1);
    [enc dispatchThreadgroups:grid_size threadsPerThreadgroup:tg_size];
    [pso release];
    return true;
}

// =============================================================================
// SIP-Safe Metal 4 Weights-That-Stay Persistent DSpark Vocab-Shard Megakernel
// Loads embedded / precompiled dspark_megakernel.metal via public Metal APIs
// with strict MRR (non-ARC) retain/release discipline and zero Xcode dep.
// =============================================================================

#if defined(GGML_METAL_EMBED_LIBRARY)
extern const char ggml_metallib_dspark_megakernel_start[];
extern const char ggml_metallib_dspark_megakernel_end[];
#endif

struct ggml_metal_dspark_mega_kargs {
    uint32_t n_blocks;
    uint32_t n_steps;
    uint32_t n_vocab;
    uint32_t n_vocab_in;
    uint32_t rank;
    uint32_t n_embd;
    uint32_t n_joint;
    uint32_t flags;
    float    softcap;
    float    p_min;
    uint32_t pad0;
    uint32_t pad1;
};

static pthread_mutex_t             g_dspark_mtl_mu  = PTHREAD_MUTEX_INITIALIZER;
static id<MTLDevice>               g_dspark_mtl_dev = nil;
static id<MTLComputePipelineState> g_dspark_mtl_pso = nil;

static void ggml_metal_dspark_mega_release_pipelines_locked(void) {
    if (g_dspark_mtl_pso) { [g_dspark_mtl_pso release]; g_dspark_mtl_pso = nil; }
    if (g_dspark_mtl_dev) { [g_dspark_mtl_dev release]; g_dspark_mtl_dev = nil; }
}

static void ggml_metal_dspark_mega_release_device(void * mtl_device) {
    pthread_mutex_lock(&g_dspark_mtl_mu);
    if (!mtl_device || g_dspark_mtl_dev == (id<MTLDevice>)mtl_device) {
        ggml_metal_dspark_mega_release_pipelines_locked();
    }
    pthread_mutex_unlock(&g_dspark_mtl_mu);
}

static id<MTLLibrary> ggml_metal_dspark_mega_load_library(id<MTLDevice> device) {
    NSError * err = nil;

    // 1. Precompiled default library in app bundle
    id<MTLLibrary> lib = [device newDefaultLibrary];
    if (lib) {
        id<MTLFunction> probe = [lib newFunctionWithName:@"kernel_dspark_megakernel_walk_f32"];
        if (probe) {
            [probe release];
            return lib;
        }
        [lib release];
        lib = nil;
    }

    // 2. Precompiled default.metallib next to executable (zero Xcode runtime compile)
    NSString * exe_dir = [[[NSProcessInfo processInfo] arguments][0] stringByDeletingLastPathComponent];
    if (exe_dir && [exe_dir length] > 0) {
        NSString * metallib_path = [exe_dir stringByAppendingPathComponent:@"default.metallib"];
        if ([[NSFileManager defaultManager] fileExistsAtPath:metallib_path]) {
            NSURL * url = [NSURL fileURLWithPath:metallib_path];
            lib = [device newLibraryWithURL:url error:&err];
            if (lib) {
                id<MTLFunction> probe = [lib newFunctionWithName:@"kernel_dspark_megakernel_walk_f32"];
                if (probe) {
                    [probe release];
                    return lib;
                }
                [lib release];
                lib = nil;
            }
        }
    }

#if defined(GGML_METAL_EMBED_LIBRARY)
    // 3. Embedded in-memory Metal library source (__DATA,__ggml_metallib)
    const size_t src_len = (size_t)(ggml_metallib_dspark_megakernel_end - ggml_metallib_dspark_megakernel_start);
    if (src_len > 0u) {
        NSString * src = [[NSString alloc] initWithBytesNoCopy:(void *)ggml_metallib_dspark_megakernel_start
                                                        length:src_len
                                                      encoding:NSUTF8StringEncoding
                                                  freeWhenDone:NO];
        if (src) {
            MTLCompileOptions * opts = [[MTLCompileOptions alloc] init];
            opts.fastMathEnabled = YES;
            lib = [device newLibraryWithSource:src options:opts error:&err];
            [opts release];
            [src release];
            if (lib) {
                return lib;
            }
            if (err) {
                fprintf(stderr, "ggml_metal_dspark_mega: failed to compile embedded dspark_megakernel.metal: %s\n",
                        [[err localizedDescription] UTF8String]);
            }
        }
    }
#endif

    return nil;
}

static bool ggml_metal_dspark_mega_ensure_pipeline_locked(id<MTLDevice> device) {
    if (!device) {
        return false;
    }
    if (g_dspark_mtl_dev == device && g_dspark_mtl_pso != nil) {
        return true;
    }

    ggml_metal_dspark_mega_release_pipelines_locked();

    bool ok = false;
    @autoreleasepool {
        NSError * err = nil;
        id<MTLLibrary> lib = ggml_metal_dspark_mega_load_library(device);
        if (!lib) {
            return false;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:@"kernel_dspark_megakernel_walk_f32"];
        id<MTLComputePipelineState> pso = fn ? [device newComputePipelineStateWithFunction:fn error:&err] : nil;
        if (fn) {
            [fn release];
        }
        [lib release];

        if (pso) {
            g_dspark_mtl_dev = [device retain];
            g_dspark_mtl_pso = pso;
            ok = true;
        } else {
            fprintf(stderr, "ggml-metal dspark-mega: failed to create pipeline state: %s\n",
                    err ? [[err localizedDescription] UTF8String] : "missing kernel function");
        }
    }
    return ok;
}

bool ggml_metal_dspark_megakernel_walk_encode(
        void *                      mtl_device,
        void *                      mtl_encoder,
        struct ggml_metal_buffer_id bid_base_logits,
        struct ggml_metal_buffer_id bid_w1,
        struct ggml_metal_buffer_id bid_w2,
        struct ggml_metal_buffer_id bid_w2_b,
        struct ggml_metal_buffer_id bid_hidden,
        struct ggml_metal_buffer_id bid_f_rnn,
        struct ggml_metal_buffer_id bid_joint_proj,
        struct ggml_metal_buffer_id bid_joint_proj_b,
        struct ggml_metal_buffer_id bid_conf_inp,
        struct ggml_metal_buffer_id bid_conf_proj,
        struct ggml_metal_buffer_id bid_conf_proj_b,
        struct ggml_metal_buffer_id bid_d2t,
        struct ggml_metal_buffer_id bid_anchor,
        struct ggml_metal_buffer_id bid_out_tokens,
        struct ggml_metal_buffer_id bid_out_probs,
        struct ggml_metal_buffer_id bid_out_confs,
        struct ggml_metal_buffer_id bid_out_n_steps,
        uint32_t                    n_blocks,
        uint32_t                    n_steps,
        uint32_t                    n_vocab,
        uint32_t                    n_vocab_in,
        uint32_t                    rank,
        uint32_t                    n_embd,
        uint32_t                    n_joint,
        float                       softcap,
        float                       p_min) {
    if (!mtl_device || !mtl_encoder || n_blocks == 0u || n_steps == 0u ||
        n_vocab == 0u || n_vocab_in == 0u || rank == 0u || rank > 512u) {
        return false;
    }

    if (!sq_mtl_buf_ok(bid_base_logits, (size_t)n_blocks * n_steps * n_vocab * sizeof(float)) ||
        !sq_mtl_buf_ok(bid_w1,          (size_t)n_vocab_in * rank * sizeof(float))            ||
        !sq_mtl_buf_ok(bid_w2,          (size_t)n_vocab * rank * sizeof(float))               ||
        !sq_mtl_buf_ok(bid_anchor,      (size_t)n_blocks * sizeof(int32_t))                   ||
        !sq_mtl_buf_ok(bid_out_tokens,  (size_t)n_blocks * n_steps * sizeof(int32_t))         ||
        !sq_mtl_buf_ok(bid_out_probs,   (size_t)n_blocks * n_steps * sizeof(float))           ||
        !sq_mtl_buf_ok(bid_out_confs,   (size_t)n_blocks * n_steps * sizeof(float))           ||
        !sq_mtl_buf_ok(bid_out_n_steps, (size_t)n_blocks * sizeof(int32_t))) {
        return false;
    }

    id<MTLDevice> dev = (id<MTLDevice>)mtl_device;
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)mtl_encoder;

    pthread_mutex_lock(&g_dspark_mtl_mu);
    const bool ready = ggml_metal_dspark_mega_ensure_pipeline_locked(dev);
    id<MTLComputePipelineState> pso = ready ? [g_dspark_mtl_pso retain] : nil;
    pthread_mutex_unlock(&g_dspark_mtl_mu);

    if (!pso) {
        return false;
    }

    uint32_t flags = 0u;
    if (bid_w2_b.metal != NULL)                                                   flags |= 1u;
    if (bid_joint_proj.metal != NULL && bid_hidden.metal != NULL && n_joint > 0u) flags |= 2u;
    if (bid_f_rnn.metal != NULL && n_embd > 0u)                                   flags |= 4u;
    if (bid_conf_proj.metal != NULL && bid_conf_inp.metal != NULL && n_embd > 0u) flags |= 8u;
    if (bid_d2t.metal != NULL)                                                    flags |= 16u;
    if (bid_joint_proj_b.metal != NULL)                                           flags |= 32u;
    if (bid_conf_proj_b.metal != NULL)                                            flags |= 64u;

    struct ggml_metal_dspark_mega_kargs args = {
        n_blocks, n_steps, n_vocab, n_vocab_in,
        rank, n_embd, n_joint, flags,
        softcap, p_min, 0u, 0u
    };

    id<MTLBuffer> fb = (id<MTLBuffer>)bid_w1.metal;
    [enc setComputePipelineState:pso];
    [enc setBytes:&args length:sizeof(args) atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)bid_base_logits.metal offset:bid_base_logits.offs atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)bid_w1.metal          offset:bid_w1.offs          atIndex:2];
    [enc setBuffer:(id<MTLBuffer>)bid_w2.metal          offset:bid_w2.offs          atIndex:3];
    [enc setBuffer:(bid_w2_b.metal         ? (id<MTLBuffer>)bid_w2_b.metal         : fb) offset:(bid_w2_b.metal         ? bid_w2_b.offs         : 0) atIndex:4];
    [enc setBuffer:(bid_hidden.metal       ? (id<MTLBuffer>)bid_hidden.metal       : fb) offset:(bid_hidden.metal       ? bid_hidden.offs       : 0) atIndex:5];
    [enc setBuffer:(bid_f_rnn.metal        ? (id<MTLBuffer>)bid_f_rnn.metal        : fb) offset:(bid_f_rnn.metal        ? bid_f_rnn.offs        : 0) atIndex:6];
    [enc setBuffer:(bid_joint_proj.metal   ? (id<MTLBuffer>)bid_joint_proj.metal   : fb) offset:(bid_joint_proj.metal   ? bid_joint_proj.offs   : 0) atIndex:7];
    [enc setBuffer:(bid_joint_proj_b.metal ? (id<MTLBuffer>)bid_joint_proj_b.metal : fb) offset:(bid_joint_proj_b.metal ? bid_joint_proj_b.offs : 0) atIndex:8];
    [enc setBuffer:(bid_conf_inp.metal     ? (id<MTLBuffer>)bid_conf_inp.metal     : fb) offset:(bid_conf_inp.metal     ? bid_conf_inp.offs     : 0) atIndex:9];
    [enc setBuffer:(bid_conf_proj.metal    ? (id<MTLBuffer>)bid_conf_proj.metal    : fb) offset:(bid_conf_proj.metal    ? bid_conf_proj.offs    : 0) atIndex:10];
    [enc setBuffer:(bid_conf_proj_b.metal  ? (id<MTLBuffer>)bid_conf_proj_b.metal  : fb) offset:(bid_conf_proj_b.metal  ? bid_conf_proj_b.offs  : 0) atIndex:11];
    [enc setBuffer:(bid_d2t.metal          ? (id<MTLBuffer>)bid_d2t.metal          : fb) offset:(bid_d2t.metal          ? bid_d2t.offs          : 0) atIndex:12];
    [enc setBuffer:(id<MTLBuffer>)bid_anchor.metal      offset:bid_anchor.offs      atIndex:13];
    [enc setBuffer:(id<MTLBuffer>)bid_out_tokens.metal  offset:bid_out_tokens.offs  atIndex:14];
    [enc setBuffer:(id<MTLBuffer>)bid_out_probs.metal   offset:bid_out_probs.offs   atIndex:15];
    [enc setBuffer:(id<MTLBuffer>)bid_out_confs.metal   offset:bid_out_confs.offs   atIndex:16];
    [enc setBuffer:(id<MTLBuffer>)bid_out_n_steps.metal offset:bid_out_n_steps.offs atIndex:17];

    MTLSize tg_size   = MTLSizeMake(256, 1, 1);
    MTLSize grid_size = MTLSizeMake(n_blocks, 1, 1);
    [enc dispatchThreadgroups:grid_size threadsPerThreadgroup:tg_size];
    [pso release];
    return true;
}

// Plugin-safe host-buffer entry point exported via ggml_backend_metal_get_proc_address.
struct ggml_metal_dspark_mega_params_abi {
    const float   * base_logits;
    const float   * w1;
    const float   * w2;
    const float   * w2_b;
    const float   * hidden;
    const float   * f_rnn;
    const float   * joint_proj;
    const float   * joint_proj_b;
    const float   * conf_inp;
    const float   * conf_proj;
    const float   * conf_proj_b;
    const int32_t * d2t;
    const int32_t * anchor_tokens;
    int32_t       * out_tokens;
    float         * out_probs;
    float         * out_confs;
    int32_t       * out_n_steps;
    int32_t         n_blocks;
    int32_t         n_steps;
    int32_t         n_vocab;
    int32_t         n_vocab_in;
    int32_t         rank;
    int32_t         n_embd;
    int32_t         n_joint;
    float           softcap;
    float           p_min;
    void          * stream;
};

int ggml_metal_dspark_megakernel_walk_host(const void * raw_params) {
    const struct ggml_metal_dspark_mega_params_abi * hp =
        (const struct ggml_metal_dspark_mega_params_abi *)raw_params;
    if (!hp || !hp->base_logits || !hp->w1 || !hp->w2 || !hp->anchor_tokens ||
        !hp->out_tokens || !hp->out_probs || !hp->out_confs || !hp->out_n_steps) {
        return -1;
    }
    if (hp->n_blocks <= 0 || hp->n_steps <= 0 || hp->n_vocab <= 0 ||
        hp->n_vocab_in <= 0 || hp->rank <= 0 || hp->rank > 512) {
        return -2;
    }

    int rc = -3;
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            return -4;
        }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) {
            [dev release];
            return -5;
        }

        const size_t base_bytes   = (size_t)hp->n_blocks * (size_t)hp->n_steps * (size_t)hp->n_vocab * sizeof(float);
        const size_t w1_bytes     = (size_t)hp->n_vocab_in * (size_t)hp->rank * sizeof(float);
        const size_t w2_bytes     = (size_t)hp->n_vocab * (size_t)hp->rank * sizeof(float);
        const size_t w2b_bytes    = hp->w2_b ? ((size_t)hp->n_vocab * sizeof(float)) : 0u;
        const size_t hidden_bytes = (hp->hidden && hp->n_embd > 0)
                ? ((size_t)hp->n_blocks * (size_t)hp->n_steps * (size_t)hp->n_embd * sizeof(float)) : 0u;
        const size_t frnn_bytes   = (hp->f_rnn && hp->n_embd > 0)
                ? ((size_t)hp->n_blocks * (size_t)hp->n_embd * sizeof(float)) : 0u;
        const size_t jp_bytes     = (hp->joint_proj && hp->n_joint > 0)
                ? ((size_t)3 * (size_t)hp->rank * (size_t)hp->n_joint * sizeof(float)) : 0u;
        const size_t jpb_bytes    = (hp->joint_proj_b && jp_bytes > 0u)
                ? ((size_t)3 * (size_t)hp->rank * sizeof(float)) : 0u;
        const size_t cinp_bytes   = (hp->conf_inp && hp->conf_proj && hp->n_embd > 0)
                ? ((size_t)hp->n_blocks * (size_t)hp->n_steps * (size_t)hp->n_embd * sizeof(float)) : 0u;
        const size_t cproj_bytes  = (cinp_bytes > 0u)
                ? ((size_t)(hp->n_embd + hp->rank) * sizeof(float)) : 0u;
        const size_t cprojb_bytes = (cinp_bytes > 0u && hp->conf_proj_b) ? sizeof(float) : 0u;
        const size_t d2t_bytes    = hp->d2t ? ((size_t)hp->n_vocab * sizeof(int32_t)) : 0u;
        const size_t anchor_bytes = (size_t)hp->n_blocks * sizeof(int32_t);
        const size_t otok_bytes   = (size_t)hp->n_blocks * (size_t)hp->n_steps * sizeof(int32_t);
        const size_t oprob_bytes  = (size_t)hp->n_blocks * (size_t)hp->n_steps * sizeof(float);
        const size_t onst_bytes   = (size_t)hp->n_blocks * sizeof(int32_t);

        const MTLResourceOptions opt = MTLResourceStorageModeShared;
        id<MTLBuffer> b_base   = [dev newBufferWithBytes:hp->base_logits   length:base_bytes   options:opt];
        id<MTLBuffer> b_w1     = [dev newBufferWithBytes:hp->w1            length:w1_bytes     options:opt];
        id<MTLBuffer> b_w2     = [dev newBufferWithBytes:hp->w2            length:w2_bytes     options:opt];
        id<MTLBuffer> b_w2b    = w2b_bytes    ? [dev newBufferWithBytes:hp->w2_b         length:w2b_bytes    options:opt] : nil;
        id<MTLBuffer> b_hidden = hidden_bytes ? [dev newBufferWithBytes:hp->hidden       length:hidden_bytes options:opt] : nil;
        id<MTLBuffer> b_frnn   = frnn_bytes   ? [dev newBufferWithBytes:hp->f_rnn        length:frnn_bytes   options:opt] : nil;
        id<MTLBuffer> b_jp     = jp_bytes     ? [dev newBufferWithBytes:hp->joint_proj   length:jp_bytes     options:opt] : nil;
        id<MTLBuffer> b_jpb    = jpb_bytes    ? [dev newBufferWithBytes:hp->joint_proj_b length:jpb_bytes    options:opt] : nil;
        id<MTLBuffer> b_cinp   = cinp_bytes   ? [dev newBufferWithBytes:hp->conf_inp     length:cinp_bytes   options:opt] : nil;
        id<MTLBuffer> b_cproj  = cproj_bytes  ? [dev newBufferWithBytes:hp->conf_proj    length:cproj_bytes  options:opt] : nil;
        id<MTLBuffer> b_cprojb = cprojb_bytes ? [dev newBufferWithBytes:hp->conf_proj_b  length:cprojb_bytes options:opt] : nil;
        id<MTLBuffer> b_d2t    = d2t_bytes    ? [dev newBufferWithBytes:hp->d2t          length:d2t_bytes    options:opt] : nil;
        id<MTLBuffer> b_anchor = [dev newBufferWithBytes:hp->anchor_tokens length:anchor_bytes options:opt];
        id<MTLBuffer> b_otok   = [dev newBufferWithLength:otok_bytes  options:opt];
        id<MTLBuffer> b_oprob  = [dev newBufferWithLength:oprob_bytes options:opt];
        id<MTLBuffer> b_oconf  = [dev newBufferWithLength:oprob_bytes options:opt];
        id<MTLBuffer> b_onst   = [dev newBufferWithLength:onst_bytes  options:opt];

        const bool alloc_ok = b_base && b_w1 && b_w2 && b_anchor && b_otok && b_oprob && b_oconf && b_onst &&
                              (!w2b_bytes || b_w2b) && (!hidden_bytes || b_hidden) && (!frnn_bytes || b_frnn) &&
                              (!jp_bytes || b_jp) && (!jpb_bytes || b_jpb) && (!cinp_bytes || b_cinp) &&
                              (!cproj_bytes || b_cproj) && (!cprojb_bytes || b_cprojb) && (!d2t_bytes || b_d2t);

        if (alloc_ok) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
            if (enc) {
                struct ggml_metal_buffer_id id_base   = { b_base,   0 };
                struct ggml_metal_buffer_id id_w1     = { b_w1,     0 };
                struct ggml_metal_buffer_id id_w2     = { b_w2,     0 };
                struct ggml_metal_buffer_id id_w2b    = { b_w2b,    0 };
                struct ggml_metal_buffer_id id_hidden = { b_hidden, 0 };
                struct ggml_metal_buffer_id id_frnn   = { b_frnn,   0 };
                struct ggml_metal_buffer_id id_jp     = { b_jp,     0 };
                struct ggml_metal_buffer_id id_jpb    = { b_jpb,    0 };
                struct ggml_metal_buffer_id id_cinp   = { b_cinp,   0 };
                struct ggml_metal_buffer_id id_cproj  = { b_cproj,  0 };
                struct ggml_metal_buffer_id id_cprojb = { b_cprojb, 0 };
                struct ggml_metal_buffer_id id_d2t    = { b_d2t,    0 };
                struct ggml_metal_buffer_id id_anchor = { b_anchor, 0 };
                struct ggml_metal_buffer_id id_otok   = { b_otok,   0 };
                struct ggml_metal_buffer_id id_oprob  = { b_oprob,  0 };
                struct ggml_metal_buffer_id id_oconf  = { b_oconf,  0 };
                struct ggml_metal_buffer_id id_onst   = { b_onst,   0 };

                const bool encoded = ggml_metal_dspark_megakernel_walk_encode(
                        (void *)dev, (void *)enc,
                        id_base, id_w1, id_w2, id_w2b,
                        id_hidden, id_frnn, id_jp, id_jpb,
                        id_cinp, id_cproj, id_cprojb, id_d2t,
                        id_anchor, id_otok, id_oprob, id_oconf, id_onst,
                        (uint32_t)hp->n_blocks, (uint32_t)hp->n_steps,
                        (uint32_t)hp->n_vocab,  (uint32_t)hp->n_vocab_in,
                        (uint32_t)hp->rank,     (uint32_t)hp->n_embd,
                        (uint32_t)hp->n_joint,  hp->softcap, hp->p_min);
                [enc endEncoding];
                if (encoded) {
                    [cb commit];
                    [cb waitUntilCompleted];
                    if ([cb status] == MTLCommandBufferStatusCompleted) {
                        memcpy(hp->out_tokens,  [b_otok  contents], otok_bytes);
                        memcpy(hp->out_probs,   [b_oprob contents], oprob_bytes);
                        memcpy(hp->out_confs,   [b_oconf contents], oprob_bytes);
                        memcpy(hp->out_n_steps, [b_onst  contents], onst_bytes);
                        rc = 0;
                    }
                }
            }
        }

        if (b_onst)   [b_onst   release];
        if (b_oconf)  [b_oconf  release];
        if (b_oprob)  [b_oprob  release];
        if (b_otok)   [b_otok   release];
        if (b_anchor) [b_anchor release];
        if (b_d2t)    [b_d2t    release];
        if (b_cprojb) [b_cprojb release];
        if (b_cproj)  [b_cproj  release];
        if (b_cinp)   [b_cinp   release];
        if (b_jpb)    [b_jpb    release];
        if (b_jp)     [b_jp     release];
        if (b_frnn)   [b_frnn   release];
        if (b_hidden) [b_hidden release];
        if (b_w2b)    [b_w2b    release];
        if (b_w2)     [b_w2     release];
        if (b_w1)     [b_w1     release];
        if (b_base)   [b_base   release];
        [queue release];
        [dev release];
    }
    return rc;
}
