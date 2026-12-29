#include "ggml-metal-ops.h"

#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include "ggml-metal-impl.h"
#include "ggml-metal-common.h"
#include "ggml-metal-device.h"
#include "ggml-metal-fusion.h"
#include "ggml-metal-kiln-apple.h"
#include "ggml-metal-tuning.h"

#include <cassert>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <cmath>

#ifdef __APPLE__
#include <objc/message.h>
#include <objc/runtime.h>
extern "C" void * objc_autoreleasePoolPush(void);
extern "C" void   objc_autoreleasePoolPop(void * pool);
#endif

static bool ggml_metal_skinny_nax_enabled(void) {
    const char * env = std::getenv("LLAMA_METAL_SKINNY_NAX_DISABLE");
    return !(env != nullptr && env[0] != '\0' &&
             std::strcmp(env, "0") != 0 &&
             std::strcmp(env, "false") != 0 &&
             std::strcmp(env, "off") != 0);
}

// threadgroups needed to fill the GPU
// TODO: dedup
static constexpr int64_t GGML_METAL_MIN_THREADGROUPS = 128;
static ggml_metal_buffer_id ggml_metal_get_buffer_id(const ggml_tensor * t) {
    if (!t) {
        return { nullptr, 0 };
    }

    ggml_backend_buffer_t buffer = t->view_src ? t->view_src->buffer : t->buffer;

    ggml_metal_buffer_t ctx = (ggml_metal_buffer_t) buffer->context;

    return ggml_metal_buffer_get_id(ctx, t);
}

static bool ggml_metal_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b) {
        return false;
    }
    const ggml_metal_buffer_id ba = ggml_metal_get_buffer_id(a);
    const ggml_metal_buffer_id bb = ggml_metal_get_buffer_id(b);
    const size_t sa = ggml_nbytes(a);
    const size_t sb = ggml_nbytes(b);
    if (!ba.metal || !bb.metal || ba.metal != bb.metal || sa == 0 || sb == 0) {
        return false;
    }
    return ba.offs < bb.offs + sb && bb.offs < ba.offs + sa;
}

static bool ggml_metal_tensors_same_addr(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b) {
        return false;
    }
    const ggml_metal_buffer_id ba = ggml_metal_get_buffer_id(a);
    const ggml_metal_buffer_id bb = ggml_metal_get_buffer_id(b);
    return ba.metal != nullptr && ba.metal == bb.metal && ba.offs == bb.offs;
}

struct ggml_metal_op {
    ggml_metal_op(
        ggml_metal_device_t dev,
        ggml_metal_cmd_buf_t cmd_buf,
        ggml_cgraph * gf,
        ggml_metal_fusion_info * finfo,
        int  idx_start,
        int  idx_end,
        bool use_concurrency,
        bool use_capture,
        int  debug_graph) {
        this->dev             = dev;
        this->lib             = ggml_metal_device_get_library(dev);
        this->enc             = ggml_metal_encoder_init(cmd_buf, use_concurrency);
        this->mem_ranges      = ggml_mem_ranges_init(debug_graph);
        this->finfo           = finfo;
        this->idx_start       = idx_start;
        this->idx_end         = idx_end;
        this->use_concurrency = use_concurrency;
        this->use_capture     = use_capture;
        this->debug_graph     = debug_graph;
        this->gf              = gf;

        idxs.reserve(gf->n_nodes);

        // filter empty nodes
        // TODO: this can be removed when the allocator starts filtering them earlier
        //       https://github.com/ggml-org/llama.cpp/pull/16130#issuecomment-3327905830
        for (int i = idx_start; i < idx_end; i++) {
            if (!ggml_op_is_empty(gf->nodes[i]->op) && !ggml_is_empty(gf->nodes[i])) {
                idxs.push_back(i);
            }
        }
    }

    ~ggml_metal_op() {
        ggml_metal_encoder_end_encoding(this->enc);
        ggml_metal_encoder_free(this->enc);
        ggml_mem_ranges_free(this->mem_ranges);
    }

    int n_nodes() const {
        return idxs.size();
    }

    ggml_tensor * node(int i) const {
        assert(i >= 0 && i < (int) idxs.size());
        return ggml_graph_node(gf, idxs[i]);
    }

    // consult the fusion table for the longest pattern starting at i0
    // returns the matching pattern (nullptr if no fusion) and sets *n_out to the number of nodes
    const ggml_metal_fusion * can_fuse(int i0, enum ggml_metal_fusion_mode mode, int * n_out) const {
        assert(use_fusion());
        assert(i0 >= 0 && i0 < n_nodes());

        return ggml_metal_fusion_next(gf, idxs.data(), (int) idxs.size(), i0, mode, n_out);
    }

    // whether to attempt fusion; the toggle lives in the shared fusion debugging context owned
    // by the device (initialized from GGML_METAL_FUSION_DISABLE, overridable by the test)
    bool use_fusion() const {
        return ggml_metal_fusion_info_enabled(finfo);
    }

    // record that a fusion fired, indexed by the matching table entry
    void count_fusions(const ggml_metal_fusion * fusion) const {
        ggml_metal_fusion_info_count_fusion(finfo, fusion);
    }

    bool can_fuse(int i0, const ggml_op * ops, int n) const {
        if (!use_fusion() || i0 + n > n_nodes()) {
            return false;
        }
        return ggml_can_fuse_ext(gf, idxs.data() + i0, ops, n);
    }

    bool can_fuse_subgraph(int i0, const ggml_op * ops, int n_ops) const {
        if (!use_fusion() || i0 + n_ops > n_nodes()) {
            return false;
        }
        const int out_gf_idx = idxs[i0 + n_ops - 1];
        return ggml_can_fuse_subgraph_ext(gf, idxs.data() + i0, n_ops, ops, &out_gf_idx, 1);
    }

    bool can_fuse_subgraph_2(int i0, const ggml_op * ops, int n_ops, int out0_rel, int out1_rel) const {
        if (!use_fusion() || i0 + n_ops > n_nodes()) {
            return false;
        }
        const int outs[2] = { idxs[i0 + out0_rel], idxs[i0 + out1_rel] };
        return ggml_can_fuse_subgraph_ext(gf, idxs.data() + i0, n_ops, ops, outs, 2);
    }

    bool can_fuse_subgraph_4(int i0, const ggml_op * ops, int n_ops, int o0, int o1, int o2, int o3) const {
        if (!use_fusion() || i0 + n_ops > n_nodes()) {
            return false;
        }
        const int outs[4] = { idxs[i0 + o0], idxs[i0 + o1], idxs[i0 + o2], idxs[i0 + o3] };
        return ggml_can_fuse_subgraph_ext(gf, idxs.data() + i0, n_ops, ops, outs, 4);
    }

    bool node_has_n_uses(int i, int32_t n_uses) const {
        assert(i >= 0 && i < n_nodes());
        return ggml_node_has_n_uses(gf, idxs[i], n_uses);
    }

    int32_t node_use_count(int i) const {
        assert(i >= 0 && i < n_nodes());
        return ggml_node_get_use_count(gf, idxs[i]);
    }

    int32_t tensor_use_count(const ggml_tensor * t) const {
        size_t hash_pos = ggml_hash_find(&gf->visited_hash_set, t);
        if (!ggml_bitset_get(gf->visited_hash_set.used, hash_pos)) {
            return 0;
        }
        return gf->use_counts[hash_pos];
    }

    bool can_fuse_ffn_swiglu(int i0) const {
        if (!use_fusion() || i0 + 3 > n_nodes()) {
            return false;
        }
        ggml_tensor * m0  = node(i0);
        ggml_tensor * m1  = node(i0 + 1);
        ggml_tensor * glu = node(i0 + 2);
        if (m0->op != GGML_OP_MUL_MAT || m1->op != GGML_OP_MUL_MAT || glu->op != GGML_OP_GLU) {
            return false;
        }
        if ((m0->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            (m1->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            (glu->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            (m0->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            (m1->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return false;
        }
        if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) != 0 || glu->src[1] == nullptr) {
            return false;
        }
        if (!((glu->src[0] == m0 && glu->src[1] == m1) || (glu->src[0] == m1 && glu->src[1] == m0))) {
            return false;
        }
        if (!ggml_node_has_n_uses(gf, idxs[i0], 1) || !ggml_node_has_n_uses(gf, idxs[i0 + 1], 1)) {
            return false;
        }
        if (m0->src[1] != m1->src[1] || m0->src[0]->type != m1->src[0]->type) {
            return false;
        }
        if (!ggml_are_same_shape(m0->src[0], m1->src[0]) || m0->src[0]->nb[1] != m1->src[0]->nb[1]) {
            return false;
        }
        if (!ggml_are_same_shape(m0, glu) || !ggml_is_contiguous(glu) || glu->type != GGML_TYPE_F32) {
            return false;
        }
        return true;
    }

    bool can_fuse_tequila_swiglu(int i0) const {
        if (!use_fusion() || i0 + 3 > n_nodes()) {
            return false;
        }
        ggml_tensor * m0  = node(i0);
        ggml_tensor * m1  = node(i0 + 1);
        ggml_tensor * glu = node(i0 + 2);
        if (m0->op != GGML_OP_TEQUILA_MUL_MAT_ID || m1->op != GGML_OP_TEQUILA_MUL_MAT_ID || glu->op != GGML_OP_GLU) {
            return false;
        }
        if ((m0->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            (m1->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            (glu->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            (m0->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            (m1->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return false;
        }
        if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) != 0 || glu->src[1] == nullptr) {
            return false;
        }
        if (!((glu->src[0] == m0 && glu->src[1] == m1) || (glu->src[0] == m1 && glu->src[1] == m0))) {
            return false;
        }
        if (!ggml_node_has_n_uses(gf, idxs[i0], 1) || !ggml_node_has_n_uses(gf, idxs[i0 + 1], 1)) {
            return false;
        }
        int32_t d_in0 = 0, d_in1 = 0;
        memcpy(&d_in0, m0->op_params, sizeof(d_in0));
        memcpy(&d_in1, m1->op_params, sizeof(d_in1));
        if (d_in0 != d_in1 || d_in0 <= 0) {
            return false;
        }
        if (m0->src[2] != m1->src[2] || m0->src[3] != m1->src[3] || m0->src[6] != m1->src[6]) {
            return false;
        }
        if (m0->src[0]->ne[2] != m1->src[0]->ne[2]) {
            return false;
        }
        if (!ggml_are_same_shape(m0, glu) || !ggml_are_same_shape(m1, glu) || !ggml_is_contiguous(glu) || glu->type != GGML_TYPE_F32) {
            return false;
        }
        // Only fuse for decode / small batches (prefill n_tok >= 32 uses expert-bucketed batched kernel)
        if (m0->ne[2] >= 32) {
            return false;
        }
        return true;
    }

    static bool monomoe_is_disabled() {
        const char * env = std::getenv("LLAMA_MONOMOE_DISABLE");
        return env != nullptr && env[0] != '\0' &&
               std::strcmp(env, "0") != 0 &&
               std::strcmp(env, "false") != 0 &&
               std::strcmp(env, "off") != 0;
    }

    bool can_fuse_monomoe_swiglu(int i0) const {
        if (!use_fusion() || monomoe_is_disabled() || i0 + 3 > n_nodes()) {
            return false;
        }
        ggml_tensor * m0  = node(i0);
        ggml_tensor * m1  = node(i0 + 1);
        ggml_tensor * glu = node(i0 + 2);
        if (m0->op != GGML_OP_MUL_MAT_ID || m1->op != GGML_OP_MUL_MAT_ID || glu->op != GGML_OP_GLU) {
            return false;
        }
        if ((m0->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            (m1->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            (glu->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            (m0->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            (m1->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return false;
        }
        if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) != 0 || glu->src[1] == nullptr) {
            return false;
        }
        if (!((glu->src[0] == m0 && glu->src[1] == m1) || (glu->src[0] == m1 && glu->src[1] == m0))) {
            return false;
        }
        if (!ggml_node_has_n_uses(gf, idxs[i0], 1) || !ggml_node_has_n_uses(gf, idxs[i0 + 1], 1)) {
            return false;
        }
        if (m0->src[1] != m1->src[1] || m0->src[2] != m1->src[2]) {
            return false;
        }
        const ggml_tensor * w0  = m0->src[0];
        const ggml_tensor * w1  = m1->src[0];
        const ggml_tensor * x   = m0->src[1];
        const ggml_tensor * ids = m0->src[2];
        if (!w0 || !w1 || !x || !ids) {
            return false;
        }
        if (w0->type != w1->type || (w0->type != GGML_TYPE_Q4_K && w0->type != GGML_TYPE_Q8_0)) {
            return false;
        }
        if (!ggml_are_same_shape(w0, w1) || ggml_is_transposed(w0) || ggml_is_transposed(w1)) {
            return false;
        }
        if (w0->ne[3] != 1 || w1->ne[3] != 1 || x->ne[3] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1) {
            return false;
        }
        if (x->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 || glu->type != GGML_TYPE_F32) {
            return false;
        }
        const size_t tsz = ggml_type_size(w0->type);
        if (w0->nb[0] != tsz || w1->nb[0] != tsz || x->nb[0] != sizeof(float) || ids->nb[0] != sizeof(int32_t)) {
            return false;
        }
        if (!ggml_are_same_shape(m0, glu) || !ggml_are_same_shape(m1, glu) || !ggml_is_contiguous(glu)) {
            return false;
        }
        if (ids->ne[1] < 1 || ids->ne[1] > 4 || (x->ne[1] != 1 && x->ne[1] != ids->ne[0])) {
            return false;
        }
        const int64_t qk = ggml_blck_size(w0->type);
        if (w0->ne[0] <= 0 || (w0->ne[0] % qk) != 0) {
            return false;
        }
        if (ggml_metal_tensors_overlap(glu, w0) || ggml_metal_tensors_overlap(glu, w1) ||
            ggml_metal_tensors_overlap(glu, x)  || ggml_metal_tensors_overlap(glu, ids)) {
            return false;
        }
        return true;
    }

    bool can_fuse_monomoe_down_wsum(int i0) const {
        if (!use_fusion() || monomoe_is_disabled() || i0 + 2 > n_nodes()) {
            return false;
        }
        ggml_tensor * m0 = node(i0);
        ggml_tensor * ws = node(i0 + 1);
        if (m0->op != GGML_OP_MUL_MAT_ID || ws->op != GGML_OP_DSV4_MOE_WSUM) {
            return false;
        }
        if ((m0->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            (ws->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            (m0->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return false;
        }
        if (ws->src[0] != m0 || ws->src[1] == nullptr) {
            return false;
        }
        if (!ggml_node_has_n_uses(gf, idxs[i0], 1)) {
            return false;
        }
        const ggml_tensor * wd  = m0->src[0];
        const ggml_tensor * h   = m0->src[1];
        const ggml_tensor * ids = m0->src[2];
        const ggml_tensor * w   = ws->src[1];
        if (!wd || !h || !ids || !w) {
            return false;
        }
        if (wd->type != GGML_TYPE_Q4_K && wd->type != GGML_TYPE_Q8_0) {
            return false;
        }
        if (h->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
            w->type != GGML_TYPE_F32 || ws->type != GGML_TYPE_F32) {
            return false;
        }
        if (ggml_is_transposed(wd) || wd->ne[3] != 1 || h->ne[3] != 1 ||
            ids->ne[2] != 1 || ids->ne[3] != 1 || w->ne[3] != 1 || ws->ne[2] != 1 || ws->ne[3] != 1) {
            return false;
        }
        if (ids->ne[1] < 1 || ids->ne[1] > 4 || ids->ne[0] < 1 || ids->ne[0] > 16) {
            return false;
        }
        const int64_t qk = ggml_blck_size(wd->type);
        if (wd->ne[0] <= 0 || wd->ne[0] > 2048 || (wd->ne[0] % qk) != 0) {
            return false;
        }
        if (h->ne[0] != wd->ne[0] || (h->ne[1] != 1 && h->ne[1] != ids->ne[0]) || h->ne[2] != ids->ne[1]) {
            return false;
        }
        if (w->ne[0] != 1 || w->ne[1] != ids->ne[0] || w->ne[2] != ids->ne[1]) {
            return false;
        }
        if (ws->ne[0] != wd->ne[1] || ws->ne[1] != ids->ne[1]) {
            return false;
        }
        if (wd->nb[0] != ggml_type_size(wd->type) || h->nb[0] != sizeof(float) || ids->nb[0] != sizeof(int32_t) ||
            !ggml_is_contiguous(w) || !ggml_is_contiguous(ws)) {
            return false;
        }
        if (ggml_metal_tensors_overlap(ws, wd) || ggml_metal_tensors_overlap(ws, h) ||
            ggml_metal_tensors_overlap(ws, ids) || ggml_metal_tensors_overlap(ws, w)) {
            return false;
        }
        return true;
    }

    ggml_metal_device_t  dev;
    ggml_metal_library_t lib;
    ggml_metal_encoder_t enc;
    ggml_mem_ranges_t    mem_ranges;

    // shared fusion debugging context
    ggml_metal_fusion_info * finfo;

    bool use_concurrency;
    bool use_capture;

    int debug_graph;

    // Cache of last F32->F16 cast of MUL_MAT src1 within this encoder (backed by 2-slot ping-pong private GPU scratch)
    const ggml_tensor *  last_mm_src1           = nullptr;
    ggml_metal_buffer_id last_mm_src1_buf       = { nullptr, 0 };
    size_t               last_mm_src1_bytes     = 0;
    ggml_metal_buffer_id last_mm_src1_f16       = { nullptr, 0 };
    size_t               last_mm_src1_f16_bytes = 0;
    int                  last_mm_src1_slot      = -1;
    int                  f16_scratch_slot       = 0;
    int                  f16_slot_in_use_mask   = 0;

    // Cache of last FlashAttention causal/padding mask block bitmap (reused across all layers!)
    const ggml_tensor *  last_fa_mask           = nullptr;
    ggml_metal_buffer_id last_fa_mask_buf       = { nullptr, 0 };
    size_t               last_fa_mask_bytes     = 0;
    int32_t              last_fa_ne01           = 0;
    int32_t              last_fa_ne30           = 0;
    int32_t              last_fa_nqptg          = 0;
    int32_t              last_fa_ncpsg          = 0;
    ggml_metal_buffer_id last_fa_blk_buf        = { nullptr, 0 };
    size_t               last_fa_blk_bytes      = 0;

    void clear_fa_blk_cache() {
        last_fa_mask       = nullptr;
        last_fa_mask_buf   = { nullptr, 0 };
        last_fa_mask_bytes = 0;
        last_fa_ne01       = 0;
        last_fa_ne30       = 0;
        last_fa_nqptg      = 0;
        last_fa_ncpsg      = 0;
        last_fa_blk_buf    = { nullptr, 0 };
        last_fa_blk_bytes  = 0;
    }

    static bool ranges_overlap(
            const ggml_metal_buffer_id & a, size_t a_bytes,
            const ggml_metal_buffer_id & b, size_t b_bytes) {
        if (!a.metal || !b.metal || a.metal != b.metal || a_bytes == 0 || b_bytes == 0) {
            return false;
        }
        return a.offs < b.offs + b_bytes && b.offs < a.offs + a_bytes;
    }

    void clear_f16_cache() {
        last_mm_src1           = nullptr;
        last_mm_src1_buf       = { nullptr, 0 };
        last_mm_src1_bytes     = 0;
        last_mm_src1_f16       = { nullptr, 0 };
        last_mm_src1_f16_bytes = 0;
        last_mm_src1_slot      = -1;
    }

private:
    ggml_cgraph * gf;

    int idx_start;
    int idx_end;

    // non-empty node indices
    std::vector<int> idxs;
};

ggml_metal_op_t ggml_metal_op_init(
        ggml_metal_device_t dev,
        ggml_metal_cmd_buf_t cmd_buf,
        ggml_cgraph * gf,
        ggml_metal_fusion_info * finfo,
        int idx_start,
        int idx_end,
        bool use_concurrency,
        bool use_capture,
        int debug_graph) {
    ggml_metal_op_t res = new ggml_metal_op(
        dev,
        cmd_buf,
        gf,
        finfo,
        idx_start,
        idx_end,
        use_concurrency,
        use_capture,
        debug_graph);

    return res;
}

void ggml_metal_op_free(ggml_metal_op_t ctx) {
    delete ctx;
}

int ggml_metal_op_n_nodes(ggml_metal_op_t ctx) {
    return ctx->n_nodes();
}

static bool ggml_metal_op_concurrency_reset(ggml_metal_op_t ctx) {
    ctx->f16_slot_in_use_mask = 0;

    if (!ctx->mem_ranges) {
        return true;
    }

    ggml_metal_encoder_memory_barrier(ctx->enc);

    ggml_mem_ranges_reset(ctx->mem_ranges);

    return true;
}

static ggml_metal_buffer_id ggml_metal_op_alloc_f16_scratch(ggml_metal_op_t ctx, size_t bytes, int & out_slot) {
    const int slot = ctx->f16_scratch_slot;
    ctx->f16_scratch_slot ^= 1;
    if (ctx->f16_slot_in_use_mask & (1 << slot)) {
        ggml_metal_op_concurrency_reset(ctx);
    }
    if (ctx->last_mm_src1_slot == slot) {
        ctx->clear_f16_cache();
    }
    ctx->f16_slot_in_use_mask |= (1 << slot);
    out_slot = slot;
    return ggml_metal_device_get_f16_scratch(ctx->dev, slot, bytes);
}

static bool ggml_metal_op_concurrency_check(ggml_metal_op_t ctx, const ggml_tensor * node) {
    if (!ctx->mem_ranges) {
        return false;
    }

    return ggml_mem_ranges_check(ctx->mem_ranges, node);
}

static bool ggml_metal_op_concurrency_add(ggml_metal_op_t ctx, const ggml_tensor * node) {
    if (!ctx->mem_ranges) {
        return true;
    }

    return ggml_mem_ranges_add(ctx->mem_ranges, node);
}

static int ggml_metal_op_encode_impl(ggml_metal_op_t ctx, int idx) {
    struct ggml_tensor * node = ctx->node(idx);

    //GGML_LOG_INFO("%s: encoding node %3d, op = %8s\n", __func__, idx, ggml_op_name(node->op));

    if (ggml_is_empty(node)) {
        return 1;
    }

    switch (node->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_PERMUTE:
            {
                // noop -> next node
                if (ctx->debug_graph > 0) {
                    GGML_LOG_DEBUG("%s: node[%5d] - %-12s %s\n", __func__, idx, ggml_op_name(node->op), "(noop)");
                }
            } return 1;
        default:
            {
            } break;
    }

    if (!ggml_metal_device_supports_op(ctx->dev, node)) {
        GGML_LOG_ERROR("%s: error: unsupported op '%s'\n", __func__, ggml_op_desc(node));
        GGML_ABORT("unsupported op");
    }

    if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return 1;
    }

    int n_fuse = 1;

    // check if the current node can run concurrently with other nodes before it
    // the condition is that:
    //  - the current node cannot write to any previous src or dst ranges
    //  - the current node cannot read from any previous dst ranges
    //
    // if the condition is not satisfied, we put a memory barrier and clear all ranges
    // otherwise, we add the new ranges to the encoding context and process the node concurrently
    //
    {
        bool is_concurrent = ggml_metal_op_concurrency_check(ctx, node);

        if (is_concurrent && ctx->use_fusion()) {
            int n_fuse = 1;
            const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n_fuse);
            if (fusion) {
                // every node of the group contributes sources and destinations, check all of them
                for (int j = 0; j < n_fuse; ++j) {
                    if (!ggml_mem_ranges_check(ctx->mem_ranges, ctx->node(idx + j))) {
                        is_concurrent = false;
                        break;
                    }
                }
            }
        }

        if (!is_concurrent) {
            ggml_metal_op_concurrency_reset(ctx);
        }

        if (ctx->debug_graph > 0) {
            GGML_LOG_DEBUG("%s: node[%5d] - %-12s %-12s %s\n", __func__, idx, ggml_op_name(node->op), ggml_get_name(node), is_concurrent ? "(concurrent)" : "");
        }
        if (ctx->debug_graph > 1) {
            GGML_TENSOR_LOCALS( int64_t, ne0, node->src[0], ne);
            GGML_TENSOR_LOCALS(uint64_t, nb0, node->src[0], nb);
            GGML_TENSOR_LOCALS( int64_t, ne1, node->src[1], ne);
            GGML_TENSOR_LOCALS(uint64_t, nb1, node->src[1], nb);
            GGML_TENSOR_LOCALS( int64_t, ne2, node->src[2], ne);
            GGML_TENSOR_LOCALS(uint64_t, nb2, node->src[2], nb);
            GGML_TENSOR_LOCALS( int64_t, ne3, node->src[3], ne);
            GGML_TENSOR_LOCALS(uint64_t, nb3, node->src[3], nb);
            GGML_TENSOR_LOCALS( int64_t, ne,  node,         ne);
            GGML_TENSOR_LOCALS(uint64_t, nb,  node,         nb);

            if (node->src[0]) {
                GGML_LOG_DEBUG("%s: src0 - %4s [%5lld, %5lld, %5lld, %5lld] [%5lld, %5lld, %5lld, %5lld], %d, %s\n", __func__, ggml_type_name(node->src[0]->type), ne00, ne01, ne02, ne03, nb00, nb01, nb02, nb03,
                        ggml_is_contiguous(node->src[0]), node->src[0]->name);
            }
            if (node->src[1]) {
                GGML_LOG_DEBUG("%s: src1 - %4s [%5lld, %5lld, %5lld, %5lld] [%5lld, %5lld, %5lld, %5lld], %d, %s\n", __func__, ggml_type_name(node->src[1]->type), ne10, ne11, ne12, ne13, nb10, nb11, nb12, nb13,
                        ggml_is_contiguous(node->src[1]), node->src[1]->name);
            }
            if (node->src[2]) {
                GGML_LOG_DEBUG("%s: src2 - %4s [%5lld, %5lld, %5lld, %5lld] [%5lld, %5lld, %5lld, %5lld], %d, %s\n", __func__, ggml_type_name(node->src[2]->type), ne20, ne21, ne22, ne23, nb20, nb21, nb22, nb23,
                        ggml_is_contiguous(node->src[2]), node->src[2]->name);
            }
            if (node->src[3]) {
                GGML_LOG_DEBUG("%s: src3 - %4s [%5lld, %5lld, %5lld, %5lld] [%5lld, %5lld, %5lld, %5lld], %d, %s\n", __func__, ggml_type_name(node->src[3]->type), ne30, ne31, ne32, ne33, nb30, nb31, nb32, nb33,
                        ggml_is_contiguous(node->src[3]), node->src[3]->name);
            }
            if (node) {
                GGML_LOG_DEBUG("%s: node - %4s [%5lld, %5lld, %5lld, %5lld] [%5lld, %5lld, %5lld, %5lld], 1, %s\n", __func__, ggml_type_name(node->type), ne0, ne1, ne2, ne3, nb0, nb1, nb2, nb3,
                        node->name);
            }
        }
    }

    // If this op overwrites the cached src1 F32 tensor or FA mask, invalidate the corresponding cache
    if (ctx->last_mm_src1 != nullptr || ctx->last_fa_mask != nullptr) {
        const ggml_metal_buffer_id bid_node = ggml_metal_get_buffer_id(node);
        const size_t node_write_bytes = ggml_nbytes(node);
        if (ctx->last_mm_src1 != nullptr &&
            ggml_metal_op::ranges_overlap(bid_node, node_write_bytes, ctx->last_mm_src1_buf, ctx->last_mm_src1_bytes)) {
            ctx->clear_f16_cache();
        }
        if (ctx->last_fa_mask != nullptr &&
            ggml_metal_op::ranges_overlap(bid_node, node_write_bytes, ctx->last_fa_mask_buf, ctx->last_fa_mask_bytes)) {
            ctx->clear_fa_blk_cache();
        }
    }

    switch (node->op) {
        case GGML_OP_CONCAT:
            {
                n_fuse = ggml_metal_op_concat(ctx, idx);
            } break;
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            {
                n_fuse = ggml_metal_op_bin(ctx, idx);
            } break;
        case GGML_OP_ADD_ID:
            {
                n_fuse = ggml_metal_op_add_id(ctx, idx);
            } break;
        case GGML_OP_REPEAT:
            {
                n_fuse = ggml_metal_op_repeat(ctx, idx);
            } break;
        case GGML_OP_ACC:
            {
                n_fuse = ggml_metal_op_acc(ctx, idx);
            } break;
        case GGML_OP_SCALE:
        case GGML_OP_FILL:
        case GGML_OP_CLAMP:
        case GGML_OP_LEAKY_RELU:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_LOG:
        case GGML_OP_UNARY:
            {
                n_fuse = ggml_metal_op_unary(ctx, idx);
            } break;
        case GGML_OP_SILU_BACK:
            {
                n_fuse = ggml_metal_op_silu_back(ctx, idx);
            } break;
        case GGML_OP_GLU:
            {
                n_fuse = ggml_metal_op_glu(ctx, idx);
            } break;
        case GGML_OP_SUM:
            {
                n_fuse = ggml_metal_op_sum(ctx, idx);
            } break;
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN:
            {
                n_fuse = ggml_metal_op_sum_rows(ctx, idx);
            } break;
        case GGML_OP_CUMSUM:
            {
                n_fuse = ggml_metal_op_cumsum(ctx, idx);
            } break;
        case GGML_OP_LIGHTNING_INDEXER:
            {
                n_fuse = ggml_metal_op_lightning_indexer(ctx, idx);
            } break;
        case GGML_OP_TOP_K_MASK:
            {
                n_fuse = ggml_metal_op_top_k_mask(ctx, idx);
            } break;
        case GGML_OP_DSV4_HC_COMB:
        case GGML_OP_DSV4_HC_PRE:
        case GGML_OP_DSV4_HC_POST:
            {
                n_fuse = ggml_metal_op_dsv4_hc(ctx, idx);
            } break;
        case GGML_OP_SOFT_MAX:
            {
                n_fuse = ggml_metal_op_soft_max(ctx, idx);
            } break;
        case GGML_OP_SSM_CONV:
            {
                n_fuse = ggml_metal_op_ssm_conv(ctx, idx);
            } break;
        case GGML_OP_SSM_SCAN:
            {
                n_fuse = ggml_metal_op_ssm_scan(ctx, idx);
            } break;
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_RWKV_WKV7:
            {
                n_fuse = ggml_metal_op_rwkv(ctx, idx);
            } break;
        case GGML_OP_GATED_DELTA_NET:
            {
                n_fuse = ggml_metal_op_gated_delta_net(ctx, idx);
            } break;
        case GGML_OP_SOLVE_TRI:
            {
                n_fuse = ggml_metal_op_solve_tri(ctx, idx);
            } break;
        case GGML_OP_MUL_MAT:
            {
                n_fuse = ggml_metal_op_mul_mat(ctx, idx);
            } break;
        case GGML_OP_MUL_MAT_ID:
            {
                n_fuse = ggml_metal_op_mul_mat_id(ctx, idx);
            } break;
        case GGML_OP_GET_ROWS:
            {
                n_fuse = ggml_metal_op_get_rows(ctx, idx);
            } break;
        case GGML_OP_SET_ROWS:
            {
                n_fuse = ggml_metal_op_set_rows(ctx, idx);
            } break;
        case GGML_OP_DIAG:
            {
                n_fuse = ggml_metal_op_diag(ctx, idx);
            } break;
        case GGML_OP_L2_NORM:
            {
                n_fuse = ggml_metal_op_l2_norm(ctx, idx);
            } break;
        case GGML_OP_GROUP_NORM:
            {
                n_fuse = ggml_metal_op_group_norm(ctx, idx);
            } break;
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM:
            {
                n_fuse = ggml_metal_op_norm(ctx, idx);
            } break;
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            {
                n_fuse = ggml_metal_op_rope(ctx, idx);
            } break;
        case GGML_OP_IM2COL:
            {
                n_fuse = ggml_metal_op_im2col(ctx, idx);
            } break;
        case GGML_OP_CONV_2D:
            {
                n_fuse = ggml_metal_op_conv_2d(ctx, idx);
            } break;
        case GGML_OP_CONV_2D_DW:
            {
                n_fuse = ggml_metal_op_conv_2d_dw(ctx, idx);
            } break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                n_fuse = ggml_metal_op_conv_transpose_1d(ctx, idx);
            } break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            {
                n_fuse = ggml_metal_op_conv_transpose_2d(ctx, idx);
            } break;
        case GGML_OP_COL2IM_1D:
            {
                n_fuse = ggml_metal_op_col2im_1d(ctx, idx);
            } break;
        case GGML_OP_CONV_3D:
            {
                n_fuse = ggml_metal_op_conv_3d(ctx, idx);
            } break;
        case GGML_OP_UPSCALE:
            {
                n_fuse = ggml_metal_op_upscale(ctx, idx);
            } break;
        case GGML_OP_PAD:
            {
                n_fuse = ggml_metal_op_pad(ctx, idx);
            } break;
        case GGML_OP_PAD_REFLECT_1D:
            {
                n_fuse = ggml_metal_op_pad_reflect_1d(ctx, idx);
            } break;
        case GGML_OP_ROLL:
            {
                n_fuse = ggml_metal_op_roll(ctx, idx);
            } break;
        case GGML_OP_ARANGE:
            {
                n_fuse = ggml_metal_op_arange(ctx, idx);
            } break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            {
                n_fuse = ggml_metal_op_timestep_embedding(ctx, idx);
            } break;
        case GGML_OP_ARGSORT:
            {
                n_fuse = ggml_metal_op_argsort(ctx, idx);
            } break;
        case GGML_OP_TOP_K:
            {
                n_fuse = ggml_metal_op_top_k(ctx, idx);
            } break;
        case GGML_OP_TRI:
            {
                n_fuse = ggml_metal_op_tri(ctx, idx);
            } break;
        case GGML_OP_FLASH_ATTN_EXT:
            {
                n_fuse = ggml_metal_op_flash_attn_ext(ctx, idx);
            } break;
        case GGML_OP_SET:
            {
                n_fuse = ggml_metal_op_set(ctx, idx);
            } break;
        case GGML_OP_DUP:
        case GGML_OP_CPY:
        case GGML_OP_CONT:
            {
                n_fuse = ggml_metal_op_cpy(ctx, idx);
            } break;
        case GGML_OP_POOL_1D:
            {
                n_fuse = ggml_metal_op_pool_1d(ctx, idx);
            } break;
        case GGML_OP_POOL_2D:
            {
                n_fuse = ggml_metal_op_pool_2d(ctx, idx);
            } break;
        case GGML_OP_ARGMAX:
            {
                n_fuse = ggml_metal_op_argmax(ctx, idx);
            } break;
        case GGML_OP_OPT_STEP_ADAMW:
            {
                n_fuse = ggml_metal_op_opt_step_adamw(ctx, idx);
            } break;
        case GGML_OP_OPT_STEP_SGD:
            {
                n_fuse = ggml_metal_op_opt_step_sgd(ctx, idx);
            } break;
        case GGML_OP_COUNT_EQUAL:
            {
                n_fuse = ggml_metal_op_count_equal(ctx, idx);
            } break;
        case GGML_OP_ADD_SCALED:
            {
                n_fuse = ggml_metal_op_add_scaled(ctx, idx);
            } break;
        case GGML_OP_LITTLEBIT_UNPACK:
            {
                n_fuse = ggml_metal_op_littlebit_unpack(ctx, idx);
            } break;
        case GGML_OP_LITTLEBIT_MUL_MAT:
        case GGML_OP_LITTLEBIT_MUL_MAT_ID:
            {
                n_fuse = ggml_metal_op_littlebit_mul_mat(ctx, idx);
            } break;
        case GGML_OP_TEQUILA_MUL_MAT:
        case GGML_OP_TEQUILA_MUL_MAT_ID:
            {
                n_fuse = ggml_metal_op_tequila_mul_mat(ctx, idx);
            } break;
        case GGML_OP_BITCOS_MUL_MAT:
        case GGML_OP_BITCOS_MUL_MAT_ID:
            {
                n_fuse = ggml_metal_op_bitcos_mul_mat(ctx, idx);
            } break;
        case GGML_OP_SPARSE_CSR_MUL_MAT:
        case GGML_OP_SPARSE_CSR_MUL_MAT_ID:
            {
                n_fuse = ggml_metal_op_sparse_csr_mul_mat(ctx, idx);
            } break;
        case GGML_OP_SUPER_EXPERT_ROUTE:
            {
                n_fuse = ggml_metal_op_super_expert_route(ctx, idx);
            } break;
        case GGML_OP_TUCKER_CONTRACT:
            {
                n_fuse = ggml_metal_op_tucker_contract(ctx, idx);
            } break;
        case GGML_OP_NESTQUANT_E8_MUL_MAT:
        case GGML_OP_NESTQUANT_E8_MUL_MAT_ID:
            {
                n_fuse = ggml_metal_op_nestquant_e8(ctx, idx);
            } break;
        case GGML_OP_FLUTE_LUT_MUL_MAT:
        case GGML_OP_FLUTE_LUT_MUL_MAT_ID:
            {
                n_fuse = ggml_metal_op_flute_lut(ctx, idx);
            } break;
        case GGML_OP_QTIP_MUL_MAT:
        case GGML_OP_QTIP_MUL_MAT_ID:
            {
                n_fuse = ggml_metal_op_qtip(ctx, idx);
            } break;
        case GGML_OP_MHC_PRE:
            {
                n_fuse = ggml_metal_op_mhc_pre(ctx, idx);
            } break;
        case GGML_OP_MHC_POST:
            {
                n_fuse = ggml_metal_op_mhc_post(ctx, idx);
            } break;
        case GGML_OP_DSA_IDX_REDUCE:
            {
                n_fuse = ggml_metal_op_dsa_idx_reduce(ctx, idx);
            } break;
        case GGML_OP_DSA_ATTN:
            {
                n_fuse = ggml_metal_op_dsa_attn(ctx, idx);
            } break;
        case GGML_OP_KDA_STEP:
            {
                n_fuse = ggml_metal_op_kda_step(ctx, idx);
            } break;
        case GGML_OP_KDA_CONV:
            {
                n_fuse = ggml_metal_op_kda_conv(ctx, idx);
            } break;
        case GGML_OP_DSV4_ACTQ:
            {
                n_fuse = ggml_metal_op_dsv4_actq(ctx, idx);
            } break;
        case GGML_OP_DSV4_MOE_WSUM:
            {
                n_fuse = ggml_metal_op_dsv4_moe_wsum(ctx, idx);
            } break;
        case GGML_OP_DSV4_IDX_SCORE:
            {
                n_fuse = ggml_metal_op_dsv4_idx_score(ctx, idx);
            } break;
        case GGML_OP_DSV4_TOPK:
            {
                n_fuse = ggml_metal_op_dsv4_topk(ctx, idx);
            } break;
        default:
            {
                GGML_LOG_ERROR("%s: error: node %3d, op = %8s not implemented\n", __func__, idx, ggml_op_name(node->op));
                GGML_ABORT("fatal error");
            }
    }

    if (ctx->debug_graph > 0) {
        if (n_fuse > 1) {
            GGML_LOG_DEBUG("%s:               fuse %d ops\n", __func__, n_fuse);
        }
    }

    // update the mem ranges in the encoding context
    // For fused groups (n_fuse > 1), intermediate node dst buffers are never written to memory;
    // only external src buffers of all fused nodes and the final dst buffer are accessed.
    for (int i = 0; i < n_fuse; ++i) {
        ggml_tensor * fn = ctx->node(idx + i);
        if (i > 0) {
            const ggml_metal_buffer_id bid_fn = ggml_metal_get_buffer_id(fn);
            const size_t fn_bytes = ggml_nbytes(fn);
            if (ctx->last_mm_src1 != nullptr && fn != ctx->last_mm_src1 &&
                (ggml_metal_op::ranges_overlap(bid_fn, fn_bytes, ctx->last_mm_src1_f16, ctx->last_mm_src1_f16_bytes) ||
                 ggml_metal_op::ranges_overlap(bid_fn, fn_bytes, ctx->last_mm_src1_buf, ctx->last_mm_src1_bytes))) {
                ctx->clear_f16_cache();
            }
            if (ctx->last_fa_mask != nullptr &&
                ggml_metal_op::ranges_overlap(bid_fn, fn_bytes, ctx->last_fa_mask_buf, ctx->last_fa_mask_bytes)) {
                ctx->clear_fa_blk_cache();
            }
        }
        if (n_fuse == 1) {
            if (!ggml_metal_op_concurrency_add(ctx, fn)) {
                ggml_metal_op_concurrency_reset(ctx);
            }
        } else if (ctx->mem_ranges) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                ggml_tensor * src = fn->src[s];
                if (!src) {
                    continue;
                }
                bool is_internal = false;
                for (int p = 0; p < i; ++p) {
                    if (src == ctx->node(idx + p) || src->view_src == ctx->node(idx + p)) {
                        is_internal = true;
                        break;
                    }
                }
                if (!is_internal) {
                    ggml_mem_ranges_add_src(ctx->mem_ranges, src);
                }
            }
            // Register dst for the final node AND for any multi-output fused node whose output
            // (directly or via a view such as top-k selected experts) is consumed outside the group.
            bool purely_internal = (i < n_fuse - 1) && (ctx->node_use_count(idx + i) == 1);
            if (purely_internal) {
                bool found_internal = false;
                for (int k = i + 1; k < n_fuse && !found_internal; ++k) {
                    const ggml_tensor * later = ctx->node(idx + k);
                    for (int s = 0; s < GGML_MAX_SRC; ++s) {
                        const ggml_tensor * src = later->src[s];
                        if (src == fn) {
                            found_internal = true;
                            break;
                        }
                        if (src && src->view_src == fn) {
                            if (ctx->tensor_use_count(src) == 1) {
                                found_internal = true;
                            }
                            break;
                        }
                    }
                }
                purely_internal = found_internal;
            }
            if (!purely_internal) {
                if (!ggml_mem_ranges_add_dst(ctx->mem_ranges, fn)) {
                    ggml_metal_op_concurrency_reset(ctx);
                }
            }
        }
    }

    return n_fuse;
}

int ggml_metal_op_encode(ggml_metal_op_t ctx, int idx) {
    if (ctx->use_capture) {
        ggml_metal_encoder_debug_group_push(ctx->enc, ggml_op_desc(ctx->node(idx)));
    }

    int res = ggml_metal_op_encode_impl(ctx, idx);
    if (idx + res > ctx->n_nodes()) {
        GGML_ABORT("fusion error: nodes spanning multiple encoders have been fused. this indicates a bug in the fusion logic %s",
                "https://github.com/ggml-org/llama.cpp/pull/14849");
    }

    if (ctx->use_capture) {
        ggml_metal_encoder_debug_group_pop(ctx->enc);
    }

    return res;
}

static int ggml_metal_try_inkling_block_attn_res(ggml_metal_op_t ctx, int idx, bool norm_last) {
    if (!ctx->use_fusion()) {
        return 0;
    }
    const int n_ops = norm_last ? 6 : 5;
    if (idx + n_ops > ctx->n_nodes()) {
        return 0;
    }
    auto unwrap_view = [](const ggml_tensor * t) -> const ggml_tensor * {
        while (t && t->view_src) {
            t = t->view_src;
        }
        return t;
    };

    const ggml_tensor * n_rms = norm_last ? ctx->node(idx + 0) : nullptr;
    const ggml_tensor * n_cat = ctx->node(idx + (norm_last ? 1 : 0));
    const ggml_tensor * n_mm  = ctx->node(idx + (norm_last ? 2 : 1));
    const ggml_tensor * n_sc  = ctx->node(idx + (norm_last ? 3 : 2));
    const ggml_tensor * n_sm  = ctx->node(idx + (norm_last ? 4 : 3));
    ggml_tensor       * n_ws  = ctx->node(idx + (norm_last ? 5 : 4));

    if ((norm_last && n_rms->op != GGML_OP_RMS_NORM) ||
        n_cat->op != GGML_OP_CONCAT ||
        n_mm->op  != GGML_OP_MUL_MAT ||
        n_sc->op  != GGML_OP_SCALE ||
        n_sm->op  != GGML_OP_SOFT_MAX ||
        n_ws->op  != GGML_OP_DSV4_MOE_WSUM) {
        return 0;
    }
    const int32_t cat_dim = ((const int32_t *) n_cat->op_params)[0];
    if (cat_dim != 1 || n_cat->type != GGML_TYPE_F32 || n_ws->type != GGML_TYPE_F32) {
        return 0;
    }
    const ggml_tensor * prev_src = n_cat->src[0];
    const ggml_tensor * last_in  = n_cat->src[1];
    const ggml_tensor * last_src = last_in;
    float eps = 1e-6f;
    if (norm_last) {
        if (last_in != n_rms || ctx->tensor_use_count(n_rms) != 1 || (n_rms->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return 0;
        }
        memcpy(&eps, n_rms->op_params, sizeof(float));
        last_src = n_rms->src[0];
    }

    const int64_t n_embd = n_cat->ne[0];
    const int64_t n_blk  = n_cat->ne[1];
    const int64_t n_tok  = n_cat->ne[2];
    const int64_t n_prev = prev_src ? prev_src->ne[1] : 0;
    if (n_embd <= 0 || n_embd > 4096 || (n_embd & 3) != 0 || n_prev < 1 || n_prev > 31 || n_blk != n_prev + 1 ||
        n_tok < 1 || n_cat->ne[3] != 1 ||
        !prev_src || !last_src ||
        prev_src->type != GGML_TYPE_F32 || last_src->type != GGML_TYPE_F32 ||
        prev_src->ne[0] != n_embd || prev_src->ne[2] != n_tok || prev_src->ne[3] != 1 || prev_src->nb[0] != sizeof(float) ||
        (prev_src->nb[1] & 15u) != 0u || (prev_src->nb[2] & 15u) != 0u ||
        last_src->ne[0] != n_embd || last_src->nb[0] != sizeof(float) ||
        last_in->ne[0] != n_embd || last_in->ne[1] != 1 || last_in->ne[2] != n_tok || last_in->ne[3] != 1) {
        return 0;
    }
    const bool last_3d = (last_src->ne[1] == 1 && last_src->ne[2] == n_tok && last_src->ne[3] == 1);
    const bool last_2d = (last_src->ne[1] == n_tok && last_src->ne[2] == 1 && last_src->ne[3] == 1);
    const uint64_t last_tok_nb = last_3d ? (uint64_t) last_src->nb[2] : (uint64_t) last_src->nb[1];
    if ((!last_3d && !last_2d) || (last_tok_nb & 15u) != 0u || (n_ws->nb[1] & 15u) != 0u ||
        (ggml_metal_get_buffer_id(prev_src).offs & 15u) != 0u ||
        (ggml_metal_get_buffer_id(last_src).offs & 15u) != 0u ||
        (ggml_metal_get_buffer_id(n_ws).offs & 15u) != 0u) {
        return 0;
    }

    const ggml_tensor * q_w = n_mm->src[0];
    float sm_scale = 0.0f, sm_max_bias = 0.0f;
    memcpy(&sm_scale,    (const float *) n_sm->op_params + 0, sizeof(float));
    memcpy(&sm_max_bias, (const float *) n_sm->op_params + 1, sizeof(float));

    const bool ok =
        n_mm->src[1] == n_cat &&
        q_w != nullptr && q_w->type == GGML_TYPE_F32 && ggml_is_contiguous(q_w) &&
        q_w->ne[0] == n_embd && q_w->ne[1] == 1 && q_w->ne[2] == 1 && q_w->ne[3] == 1 &&
        n_sc->src[0] == n_mm && ggml_get_op_params_f32(n_sc, 1) == 0.0f &&
        unwrap_view(n_sm->src[0]) == n_sc && n_sm->src[0]->view_offs == 0 &&
        n_sm->src[1] == nullptr && n_sm->src[2] == nullptr &&
        sm_scale == 1.0f && sm_max_bias == 0.0f &&
        n_sm->ne[0] == n_blk && n_sm->ne[1] == 1 && n_sm->ne[2] == n_tok &&
        n_ws->src[0] == n_cat && unwrap_view(n_ws->src[1]) == n_sm && n_ws->src[1]->view_offs == 0 &&
        n_ws->ne[0] == n_embd && n_ws->ne[1] == n_tok && n_ws->ne[2] == 1 && n_ws->ne[3] == 1 &&
        n_ws->nb[0] == sizeof(float) &&
        ctx->tensor_use_count(n_cat) == 2 && (n_cat->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
        ctx->tensor_use_count(n_mm)  == 1 && (n_mm->flags  & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
        ctx->tensor_use_count(n_sc)  == 1 && (n_sc->flags  & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
        ctx->tensor_use_count(n_sm)  == 1 && (n_sm->flags  & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
        (n_sm->src[0] == n_sc || ctx->tensor_use_count(n_sm->src[0]) == 1) &&
        (n_ws->src[1] == n_sm || ctx->tensor_use_count(n_ws->src[1]) == 1) &&
        !ggml_metal_tensors_overlap(n_ws, prev_src) &&
        !ggml_metal_tensors_overlap(n_ws, last_src) &&
        !ggml_metal_tensors_overlap(n_ws, q_w);

    if (!ok) {
        return 0;
    }

    for (int j = 1; j < n_ops; ++j) {
        if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + j))) {
            ggml_metal_op_concurrency_reset(ctx);
            break;
        }
    }

    ggml_metal_kargs_inkling_block_attn_res bargs = {
        (int32_t) n_embd,
        (int32_t) n_prev,
        (int32_t) n_tok,
        norm_last ? 1 : 0,
        eps,
        ggml_get_op_params_f32(n_sc, 0),
        (uint64_t) prev_src->nb[1],
        (uint64_t) prev_src->nb[2],
        last_3d ? (uint64_t) last_src->nb[2] : (uint64_t) last_src->nb[1],
        (uint64_t) n_ws->nb[1],
    };
    auto pipeline = ggml_metal_library_get_pipeline_named(ctx->lib, "kernel_inkling_block_attn_res_f32");
    ggml_metal_encoder_set_pipeline(ctx->enc, pipeline);
    ggml_metal_encoder_set_bytes   (ctx->enc, &bargs, sizeof(bargs), 0);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(prev_src), 1);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(last_src), 2);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(q_w),      3);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(n_ws),     4);
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, (int) n_tok, 1, 1, 256, 1, 1);
    return n_ops;
}

int ggml_metal_op_concat(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    // Fused Inkling2 BlockAttnRes (5-op variant when last block is already normed)
    if (const int nf = ggml_metal_try_inkling_block_attn_res(ctx, idx, false); nf > 0) {
        return nf;
    }

    // Fused Inkling2 Static ShortConv step (d_conv = 3, kernel = 4, n_seq_tokens = 1):
    //   CONCAT(conv_prev [3,C,S], x_T [1,C,S], dim=0) + CPY(new_conv -> dst_slice) + SSM_CONV(bx, conv_w) + ADD(conv_out, x) [+ SCALE]
    if (ctx->use_fusion() && idx + 3 < ctx->n_nodes() &&
        ((const int32_t *) op->op_params)[0] == 0 &&
        op->type == GGML_TYPE_F32 &&
        op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
        op->src[0]->ne[0] == 3 && op->src[1]->ne[0] == 1 &&
        op->ne[0] == 4 && op->ne[3] == 1 &&
        op->src[0]->nb[0] == sizeof(float) && op->src[1]->nb[1] == sizeof(float) &&
        ctx->tensor_use_count(op) == 2 && (op->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
        auto unwrap_view = [](const ggml_tensor * t) -> const ggml_tensor * {
            while (t && t->view_src) {
                t = t->view_src;
            }
            return t;
        };
        ggml_tensor       * n_cpy  = ctx->node(idx + 1);
        const ggml_tensor * n_conv = ctx->node(idx + 2);
        ggml_tensor       * n_add  = ctx->node(idx + 3);
        const int64_t C      = op->ne[1];
        const int64_t n_seqs = op->ne[2];
        if (n_cpy->op == GGML_OP_CPY && n_conv->op == GGML_OP_SSM_CONV && n_add->op == GGML_OP_ADD &&
            n_cpy->src[0] && unwrap_view(n_cpy->src[0]) == op && n_cpy->src[0]->view_offs == sizeof(float) &&
            n_cpy->src[0]->ne[0] == 3 && n_cpy->src[0]->ne[1] == C && n_cpy->src[0]->ne[2] == n_seqs &&
            n_cpy->src[1] && n_cpy->src[1]->type == GGML_TYPE_F32 && n_cpy->src[1]->nb[0] == sizeof(float) &&
            n_cpy->src[1]->ne[0] == 3 && n_cpy->src[1]->ne[1] == C && n_cpy->src[1]->ne[2] == n_seqs &&
            ctx->tensor_use_count(n_cpy) == 0 &&
            n_conv->src[0] == op && n_conv->src[1] && n_conv->src[1]->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(n_conv->src[1]) &&
            n_conv->src[1]->ne[0] == 4 && n_conv->src[1]->ne[1] == C && n_conv->src[1]->ne[2] == 1 &&
            ctx->tensor_use_count(n_conv) == 1 && (n_conv->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
            const ggml_tensor * add_other = (unwrap_view(n_add->src[0]) == n_conv && n_add->src[0]->view_offs == 0) ? n_add->src[1]
                                          : ((unwrap_view(n_add->src[1]) == n_conv && n_add->src[1]->view_offs == 0) ? n_add->src[0] : nullptr);
            if (add_other != nullptr && ggml_metal_tensors_same_addr(add_other, op->src[1]) &&
                n_add->type == GGML_TYPE_F32 && n_add->ne[0] == C && n_add->ne[1] == n_seqs &&
                n_add->ne[2] == 1 && n_add->ne[3] == 1 && n_add->nb[0] == sizeof(float)) {
                int n_fuse = 4;
                ggml_tensor * out_t = n_add;
                float sc = 1.0f;
                bool has_sc = false;
                if (idx + 4 < ctx->n_nodes() && ctx->tensor_use_count(n_add) == 1 && (n_add->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                    ggml_tensor * n_sc = ctx->node(idx + 4);
                    if (n_sc->op == GGML_OP_SCALE && n_sc->src[0] == n_add &&
                        ggml_get_op_params_f32(n_sc, 1) == 0.0f &&
                        n_sc->type == GGML_TYPE_F32 && ggml_are_same_shape(n_sc, n_add) && n_sc->nb[0] == sizeof(float)) {
                        out_t  = n_sc;
                        sc     = ggml_get_op_params_f32(n_sc, 0);
                        has_sc = true;
                        n_fuse = 5;
                    }
                }
                const ggml_tensor * dst_st = n_cpy->src[1];
                const ggml_tensor * conv_w = n_conv->src[1];
                const bool no_ov =
                    !ggml_metal_tensors_overlap(out_t, op->src[0]) &&
                    !ggml_metal_tensors_overlap(out_t, conv_w) &&
                    !ggml_metal_tensors_overlap(out_t, dst_st) &&
                    !ggml_metal_tensors_overlap(dst_st, op->src[1]) &&
                    !ggml_metal_tensors_overlap(dst_st, conv_w) &&
                    (ggml_metal_tensors_same_addr(out_t, op->src[1]) || !ggml_metal_tensors_overlap(out_t, op->src[1]));
                if (no_ov) {
                    for (int j = 1; j < n_fuse; ++j) {
                        if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + j))) {
                            ggml_metal_op_concurrency_reset(ctx);
                            break;
                        }
                    }
                    ggml_metal_kargs_inkling_shortconv_step sargs = {
                        (int32_t) C,
                        (int32_t) n_seqs,
                        sc,
                        has_sc ? 1 : 0,
                        (uint64_t) op->src[0]->nb[1],
                        (uint64_t) op->src[0]->nb[2],
                        (uint64_t) op->src[1]->nb[2],
                        (uint64_t) dst_st->nb[1],
                        (uint64_t) dst_st->nb[2],
                        (uint64_t) out_t->nb[1],
                    };
                    auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_inkling_shortconv_step_f32");
                    ggml_metal_encoder_set_pipeline(enc, pipeline);
                    ggml_metal_encoder_set_bytes   (enc, &sargs, sizeof(sargs), 0);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(conv_w),     3);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(dst_st),     4);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(out_t),      5);
                    ggml_metal_encoder_dispatch_threadgroups(enc, (int) ((C + 127) / 128), (int) n_seqs, 1, 128, 1, 1);
                    if (ctx->mem_ranges) {
                        ggml_mem_ranges_add_dst(ctx->mem_ranges, n_cpy);
                    }
                    return n_fuse;
                }
            }
        }
    }

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t dim = ((const int32_t *) op->op_params)[0];

    const bool is_q = ggml_is_quantized(op->type);

    // for quantized types, concat is done at the block level (nb0 == type_size == block size)
    int32_t ne00_arg = ne00;
    int32_t ne10_arg = ne10;
    int32_t ne0_arg  = ne0;
    if (is_q) {
        const int32_t blck = ggml_blck_size(op->type);
        GGML_ASSERT(ne00 % blck == 0);
        GGML_ASSERT(ne10 % blck == 0);
        GGML_ASSERT(ne0  % blck == 0);
        ne00_arg = ne00/blck;
        ne10_arg = ne10/blck;
        ne0_arg  = ne0/blck;
    }

    int nth = std::min(256, ne0_arg);

    // when rows are small, we can batch them together in a single threadgroup
    int nrptg = 1;
    if (nth < 256) {
        nrptg = std::min((256 + nth - 1) / nth, ne1);
        if (nrptg * nth > 256) {
            nrptg = 256 / nth;
        }
    }

    const int nw0 = (ne1 + nrptg - 1) / nrptg;

    // split long rows across threadgroups when there are too few rows to fill the GPU
    const int64_t n_rows = (int64_t) nw0*ne2*ne3;

    int nc0 = 1;
    if (nrptg == 1) {
        nc0 = (int) std::max<int64_t>(1, std::min<int64_t>((ne0_arg + nth - 1)/nth, (GGML_METAL_MIN_THREADGROUPS + n_rows - 1)/n_rows));
    }

    ggml_metal_kargs_concat args = {
        /*.ne00 =*/ ne00_arg,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne10 =*/ ne10_arg,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.ne13 =*/ ne13,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.ne0  =*/ ne0_arg,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.dim  =*/ dim,
        /*.nc0  =*/ nc0,
    };

    auto pipeline = ggml_metal_library_get_pipeline_concat(lib, op->type);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, nw0*nc0, ne2, ne3, nth, nrptg, 1);

    return 1;
}

int ggml_metal_op_repeat(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    // Fused Qwen4Exp gated residual write (6 ops):
    // REPEAT(y) + SCALE(s1) + UNARY(SIGMOID) + SCALE(s2) + MUL + ADD(R)
    // (RESHAPEs are filtered out of ctx->idxs.)
    if (ctx->use_fusion() && idx + 5 < ctx->n_nodes() &&
        op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 &&
        op->ne[3] == 1 && op->src[0]->ne[0] == op->ne[0] && op->src[0]->ne[1] == 1 &&
        op->src[0]->ne[2] == op->ne[2] && op->src[0]->ne[3] == 1 &&
        ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op) &&
        ctx->tensor_use_count(op) == 1) {
        ggml_tensor * op_s1  = ctx->node(idx + 1);
        ggml_tensor * op_sig = ctx->node(idx + 2);
        ggml_tensor * op_s2  = ctx->node(idx + 3);
        ggml_tensor * op_mul = ctx->node(idx + 4);
        ggml_tensor * op_add = ctx->node(idx + 5);
        if (op_s1->op == GGML_OP_SCALE && op_sig->op == GGML_OP_UNARY &&
            ggml_get_unary_op(op_sig) == GGML_UNARY_OP_SIGMOID &&
            op_s2->op == GGML_OP_SCALE && op_mul->op == GGML_OP_MUL && op_add->op == GGML_OP_ADD &&
            op_s1->type == GGML_TYPE_F32 && op_sig->type == GGML_TYPE_F32 &&
            op_s2->type == GGML_TYPE_F32 && op_mul->type == GGML_TYPE_F32 && op_add->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(op_s1->src[0]) && ggml_is_contiguous(op_s1) &&
            ggml_is_contiguous(op_sig) && ggml_is_contiguous(op_s2) &&
            ggml_is_contiguous(op_mul) && ggml_is_contiguous(op_add) &&
            ggml_get_op_params_f32(op_s1, 1) == 0.0f && ggml_get_op_params_f32(op_s2, 1) == 0.0f &&
            ctx->tensor_use_count(op_s1) == 1 && ctx->tensor_use_count(op_sig) == 1 &&
            ctx->tensor_use_count(op_s2) == 1 && ctx->tensor_use_count(op_mul) == 1 &&
            op_sig->src[0] == op_s1 && op_s2->src[0] == op_sig) {
            const ggml_tensor * w = (op_mul->src[0] == op) ? op_mul->src[1]
                                  : (op_mul->src[1] == op) ? op_mul->src[0] : nullptr;
            const ggml_tensor * R = (op_add->src[0] == op_mul) ? op_add->src[1]
                                  : (op_add->src[1] == op_mul) ? op_add->src[0] : nullptr;
            const ggml_tensor * inj = op_s1->src[0];
            const bool w_ok = w && (w == op_s2 || (w->op == GGML_OP_RESHAPE && w->src[0] == op_s2 && ctx->tensor_use_count(w) == 1));
            if (w_ok && R && inj->type == GGML_TYPE_F32 && R->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(R) && ggml_are_same_shape(R, op) && ggml_are_same_shape(op_add, op) &&
                inj->ne[0] == op->ne[1] && inj->ne[1] == op->ne[2] && inj->ne[2] == 1 && inj->ne[3] == 1 &&
                (ggml_metal_tensors_same_addr(op_add, R) || !ggml_metal_tensors_overlap(op_add, R)) &&
                !ggml_metal_tensors_overlap(op_add, op->src[0]) &&
                !ggml_metal_tensors_overlap(op_add, inj)) {
                for (int j = 1; j <= 5; ++j) {
                    if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + j))) {
                        ggml_metal_op_concurrency_reset(ctx);
                        break;
                    }
                }
                ggml_metal_kargs_q4x_hc_combine fargs = {
                    op->ne[0], op->ne[1], op->ne[2],
                    ggml_get_op_params_f32(op_s1, 0),
                    ggml_get_op_params_f32(op_s2, 0),
                };
                auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_q4x_hc_combine_f32");
                ggml_metal_encoder_set_pipeline(enc, pipeline);
                ggml_metal_encoder_set_bytes   (enc, &fargs, sizeof(fargs), 0);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(R),          1);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 2);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(inj),        3);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op_add),     4);
                ggml_metal_encoder_dispatch_threadgroups(enc, (int) ((op->ne[0] + 255) / 256), (int) op->ne[1], (int) op->ne[2], 256, 1, 1);
                return 6;
            }
        }
    }

    // Fused REPEAT(y [ne0, 1, nt] -> [ne0, hc, nt]) + MUL(b, w [1, hc, nt]) + ADD(R [ne0, hc, nt], prod)
    if (ctx->use_fusion() && idx + 2 < ctx->n_nodes() &&
        op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 &&
        op->ne[3] == 1 && op->src[0]->ne[0] == op->ne[0] && op->src[0]->ne[1] == 1 &&
        op->src[0]->ne[2] == op->ne[2] && op->src[0]->ne[3] == 1 &&
        ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op) &&
        ctx->tensor_use_count(op) == 1) {
        ggml_tensor * op_mul = ctx->node(idx + 1);
        ggml_tensor * op_add = ctx->node(idx + 2);
        if (op_mul->op == GGML_OP_MUL && op_add->op == GGML_OP_ADD &&
            op_mul->type == GGML_TYPE_F32 && op_add->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(op_mul) && ggml_is_contiguous(op_add) &&
            ctx->tensor_use_count(op_mul) == 1) {
            const ggml_tensor * w = (op_mul->src[0] == op) ? op_mul->src[1]
                                  : (op_mul->src[1] == op) ? op_mul->src[0] : nullptr;
            const ggml_tensor * R = (op_add->src[0] == op_mul) ? op_add->src[1]
                                  : (op_add->src[1] == op_mul) ? op_add->src[0] : nullptr;
            if (w && R && w->type == GGML_TYPE_F32 && R->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(w) && ggml_is_contiguous(R) &&
                w->ne[0] == 1 && w->ne[1] == op->ne[1] && w->ne[2] == op->ne[2] && w->ne[3] == 1 &&
                ggml_are_same_shape(R, op) && ggml_are_same_shape(op_add, op)) {
                for (int j = 1; j <= 2; ++j) {
                    if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + j))) {
                        ggml_metal_op_concurrency_reset(ctx);
                        break;
                    }
                }
                ggml_metal_kargs_hc_fused fargs = { op->ne[0], op->ne[1], op->ne[2] };
                auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_repeat_mul_add_f32");
                ggml_metal_encoder_set_pipeline(enc, pipeline);
                ggml_metal_encoder_set_bytes   (enc, &fargs, sizeof(fargs), 0);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(w),          2);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(R),          3);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op_add),     4);
                ggml_metal_encoder_dispatch_threadgroups(enc, (int) ((op->ne[0] + 255) / 256), (int) op->ne[1], (int) op->ne[2], 256, 1, 1);
                return 3;
            }
        }
    }

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    // TODO: optimize for degenerate cases such as ggml_nelements(op->src[0]) == 1 and others

    auto pipeline = ggml_metal_library_get_pipeline_repeat(lib, op->type);

    ggml_metal_kargs_repeat args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne1, ne2, ne3, nth, 1, 1);

    return 1;
}

int ggml_metal_op_acc(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type         == GGML_TYPE_F32);

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));
    GGML_ASSERT(ggml_is_contiguous_rows(op->src[1]));

    const size_t pnb1 = ((const int32_t *) op->op_params)[0];
    const size_t pnb2 = ((const int32_t *) op->op_params)[1];
    const size_t pnb3 = ((const int32_t *) op->op_params)[2];
    const size_t offs = ((const int32_t *) op->op_params)[3];

    const bool inplace = (bool) ((const int32_t *) op->op_params)[4];

    if (!inplace) {
        // run a separate kernel to cpy src->dst
        // not sure how to avoid this
        // TODO: make a simpler cpy_bytes kernel

        //const id<MTLComputePipelineState> pipeline = ctx->pipelines[GGML_METAL_PIPELINE_TYPE_CPY_F32_F32].obj;
        auto pipeline = ggml_metal_library_get_pipeline_cpy(lib, op->src[0]->type, op->type);

        ggml_metal_kargs_cpy args = {
            /*.nk0  =*/ ne00,
            /*.ne00 =*/ ne00,
            /*.ne01 =*/ ne01,
            /*.ne02 =*/ ne02,
            /*.ne03 =*/ ne03,
            /*.nb00 =*/ nb00,
            /*.nb01 =*/ nb01,
            /*.nb02 =*/ nb02,
            /*.nb03 =*/ nb03,
            /*.ne0  =*/ ne0,
            /*.ne1  =*/ ne1,
            /*.ne2  =*/ ne2,
            /*.ne3  =*/ ne3,
            /*.nb0  =*/ nb0,
            /*.nb1  =*/ nb1,
            /*.nb2  =*/ nb2,
            /*.nb3  =*/ nb3,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

        const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne00);

        ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

        ggml_metal_op_concurrency_reset(ctx);
    }

    ggml_metal_kargs_bin args = {
        /*.ne00 =*/ ne10,
        /*.ne01 =*/ ne11,
        /*.ne02 =*/ ne12,
        /*.ne03 =*/ ne13,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ pnb1,
        /*.nb02 =*/ pnb2,
        /*.nb03 =*/ pnb3,
        /*.ne10 =*/ ne10,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.ne13 =*/ ne13,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.ne0  =*/ ne10,
        /*.ne1  =*/ ne11,
        /*.ne2  =*/ ne12,
        /*.ne3  =*/ ne13,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ pnb1,
        /*.nb2  =*/ pnb2,
        /*.nb3  =*/ pnb3,
        /*.offs =*/ offs,
        /*.o1   =*/ { 0 },
    };

    auto pipeline = ggml_metal_library_get_pipeline_bin_one(lib, GGML_OP_ADD);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    const int nth_max = MIN(256, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    int nth = 1;

    while (2*nth < args.ne0 && nth < nth_max) {
        nth *= 2;
    }

    ggml_metal_encoder_dispatch_threadgroups(enc, ne11, ne12, ne13, nth, 1, 1);

    return 1;
}

int ggml_metal_op_unary(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    // the sigmoid and sqrt(softplus) TOPK_MOE fusions anchor at the gating unary node
    if (op->op == GGML_OP_UNARY && ctx->use_fusion() &&
        (ggml_get_unary_op(op) == GGML_UNARY_OP_SOFTPLUS || ggml_get_unary_op(op) == GGML_UNARY_OP_SIGMOID)) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_TOPK_MOE) {
            return ggml_metal_op_topk_moe(ctx, idx);
        }
    }

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    // Fused Sigmoid + optional Bias + Top-K + Normalize + Scale MoE Router (Inkling2 / DeepSeek-V3 style)
    if (ctx->use_fusion() && op->op == GGML_OP_UNARY && ggml_get_unary_op(op) == GGML_UNARY_OP_SIGMOID &&
        op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 &&
        op->ne[0] > 0 && op->ne[0] <= 256 && op->ne[1] > 0 && op->ne[2] == 1 && op->ne[3] == 1 &&
        op->src[0]->nb[0] == sizeof(float) && idx + 5 < ctx->n_nodes()) {
        auto unwrap_view = [](const ggml_tensor * t) -> const ggml_tensor * {
            while (t && t->view_src) {
                t = t->view_src;
            }
            return t;
        };
        const ggml_tensor * logits = op->src[0];
        const int64_t n_exp = logits->ne[0];
        const int64_t n_tok = logits->ne[1];
        const ggml_tensor * bias = nullptr;
        int off = 0;
        const ggml_tensor * sel_src = op;
        if (ctx->node(idx + 1)->op == GGML_OP_ADD) {
            const ggml_tensor * n_add = ctx->node(idx + 1);
            const ggml_tensor * b = (n_add->src[0] == op) ? n_add->src[1]
                                  : (n_add->src[1] == op ? n_add->src[0] : nullptr);
            if (b != nullptr && b->type == GGML_TYPE_F32 && ggml_is_contiguous(b) &&
                b->ne[0] == n_exp && b->ne[1] == 1 && b->ne[2] == 1 && b->ne[3] == 1 &&
                ctx->tensor_use_count(n_add) == 1 && (n_add->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                bias    = b;
                sel_src = n_add;
                off     = 1;
            } else {
                off = -1;
            }
        }
        if (off >= 0 && idx + 5 + off < ctx->n_nodes() &&
            ctx->tensor_use_count(op) == 2 && (op->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
            ggml_tensor       * n_as   = ctx->node(idx + 1 + off);
            const ggml_tensor * n_gr   = ctx->node(idx + 2 + off);
            const ggml_tensor * n_sum  = ctx->node(idx + 3 + off);
            const ggml_tensor * n_clmp = ctx->node(idx + 4 + off);
            ggml_tensor       * n_div  = ctx->node(idx + 5 + off);

            bool ok =
                n_as->op   == GGML_OP_ARGSORT  && n_as->src[0] == sel_src &&
                ggml_get_op_params_i32(n_as, 0) == GGML_SORT_ORDER_DESC &&
                n_as->type == GGML_TYPE_I32 && n_as->nb[0] == sizeof(int32_t) &&
                n_as->ne[0] == n_exp && n_as->ne[1] == n_tok && n_as->ne[2] == 1 && n_as->ne[3] == 1 &&
                n_gr->op   == GGML_OP_GET_ROWS &&
                unwrap_view(n_gr->src[0]) == op && n_gr->src[0]->view_offs == 0 &&
                n_gr->src[0]->ne[0] == 1 && n_gr->src[0]->ne[1] == n_exp && n_gr->src[0]->ne[2] == n_tok &&
                unwrap_view(n_gr->src[1]) == n_as && n_gr->src[1]->view_offs == 0 &&
                n_gr->src[1]->ne[0] >= 1 && n_gr->src[1]->ne[0] <= 16 &&
                n_gr->src[1]->ne[1] == n_tok && n_gr->src[1]->ne[2] == 1 && n_gr->src[1]->nb[0] == sizeof(int32_t) &&
                n_sum->op  == GGML_OP_SUM_ROWS && unwrap_view(n_sum->src[0]) == n_gr && n_sum->src[0]->view_offs == 0 &&
                n_clmp->op == GGML_OP_CLAMP    && n_clmp->src[0] == n_sum &&
                n_div->op  == GGML_OP_DIV      && unwrap_view(n_div->src[0]) == n_gr && n_div->src[0]->view_offs == 0 &&
                n_div->src[1] == n_clmp &&
                (n_gr->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                ctx->tensor_use_count(n_sum) == 1 && (n_sum->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                ctx->tensor_use_count(n_clmp) == 1 && (n_clmp->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                (n_gr->src[0] == op || ctx->tensor_use_count(n_gr->src[0]) == 1) &&
                (n_sum->src[0] == n_gr ? (ctx->tensor_use_count(n_gr) == 2)
                                       : (n_sum->src[0] == n_div->src[0] && ctx->tensor_use_count(n_gr) == 1 && ctx->tensor_use_count(n_sum->src[0]) == 2));

            if (ok) {
                const int32_t k = (int32_t) n_gr->src[1]->ne[0];
                int n_fuse = 6 + off;
                ggml_tensor * out_w = n_div;
                float w_scale = 1.0f;

                if (idx + n_fuse < ctx->n_nodes() && (n_div->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                    ggml_tensor * n_sc = ctx->node(idx + n_fuse);
                    if (n_sc->op == GGML_OP_SCALE && unwrap_view(n_sc->src[0]) == n_div &&
                        n_sc->src[0]->view_offs == 0 && ggml_get_op_params_f32(n_sc, 1) == 0.0f &&
                        ctx->tensor_use_count(n_div) == 1 &&
                        (n_sc->src[0] == n_div || ctx->tensor_use_count(n_sc->src[0]) == 1)) {
                        out_w   = n_sc;
                        w_scale = ggml_get_op_params_f32(n_sc, 0);
                        n_fuse += 1;
                    }
                }

                const bool w_is_3d = (out_w->ne[0] == 1 && out_w->ne[1] == k && out_w->ne[2] == n_tok && out_w->ne[3] == 1);
                const bool w_is_2d = (out_w->ne[0] == k && out_w->ne[1] == n_tok && out_w->ne[2] == 1 && out_w->ne[3] == 1);
                const bool w_ok = out_w->type == GGML_TYPE_F32 &&
                    ((w_is_3d && out_w->nb[1] == sizeof(float)) || (w_is_2d && out_w->nb[0] == sizeof(float)));
                const bool no_ov =
                    !ggml_metal_tensors_overlap(n_as, logits) && !ggml_metal_tensors_overlap(out_w, logits) &&
                    !ggml_metal_tensors_overlap(n_as, out_w) &&
                    (!bias || (!ggml_metal_tensors_overlap(n_as, bias) && !ggml_metal_tensors_overlap(out_w, bias)));

                if (w_ok && no_ov) {
                    for (int j = 1; j < n_fuse; ++j) {
                        if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + j))) {
                            ggml_metal_op_concurrency_reset(ctx);
                            break;
                        }
                    }
                    const uint64_t w_nb1 = w_is_3d ? (uint64_t) out_w->nb[2] : (uint64_t) out_w->nb[1];
                    ggml_metal_kargs_topk_moe_sigmoid targs = {
                        (int32_t) n_exp,
                        k,
                        (int32_t) n_tok,
                        bias ? 1 : 0,
                        (uint64_t) logits->nb[1],
                        (uint64_t) n_as->nb[1],
                        w_nb1,
                        ggml_get_op_params_f32(n_clmp, 0),
                        ggml_get_op_params_f32(n_clmp, 1),
                        w_scale,
                        0.0f,
                    };
                    auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_topk_moe_sigmoid_bias_f32");
                    ggml_metal_encoder_set_pipeline(enc, pipeline);
                    ggml_metal_encoder_set_bytes   (enc, &targs, sizeof(targs), 0);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(logits), 1);
                    ggml_metal_encoder_set_buffer  (enc, bias ? ggml_metal_get_buffer_id(bias) : ggml_metal_get_buffer_id(logits), 2);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(n_as),   3);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(out_w),  4);
                    ggml_metal_encoder_dispatch_threadgroups(enc, n_tok, 1, 1, 32, 1, 1);
                    if (ctx->mem_ranges) {
                        ggml_mem_ranges_add_dst(ctx->mem_ranges, n_as);
                    }
                    return n_fuse;
                }
            }
        }
    }

    // Fused SIGMOID(g) * x (gated attention output)
    if (ctx->use_fusion() && op->op == GGML_OP_UNARY && ggml_get_unary_op(op) == GGML_UNARY_OP_SIGMOID &&
        idx + 1 < ctx->n_nodes() && op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op) &&
        ctx->tensor_use_count(op) == 1 && (op->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
        ggml_tensor * n_mul = ctx->node(idx + 1);
        if (n_mul->op == GGML_OP_MUL && n_mul->type == GGML_TYPE_F32 && ggml_is_contiguous(n_mul) &&
            ggml_are_same_shape(n_mul, op)) {
            const ggml_tensor * x = (n_mul->src[0] == op) ? n_mul->src[1]
                                  : (n_mul->src[1] == op ? n_mul->src[0] : nullptr);
            if (x != nullptr && x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) &&
                ggml_are_same_shape(x, op) &&
                (ggml_metal_tensors_same_addr(n_mul, op->src[0]) || !ggml_metal_tensors_overlap(n_mul, op->src[0])) &&
                (ggml_metal_tensors_same_addr(n_mul, x)          || !ggml_metal_tensors_overlap(n_mul, x))) {
                if (!ggml_metal_op_concurrency_check(ctx, n_mul)) {
                    ggml_metal_op_concurrency_reset(ctx);
                }
                const int32_t ne = (int32_t) ggml_nelements(n_mul);
                ggml_metal_kargs_sigmoid_mul sargs = { ne };
                auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_sigmoid_mul_f32");
                ggml_metal_encoder_set_pipeline(enc, pipeline);
                ggml_metal_encoder_set_bytes   (enc, &sargs, sizeof(sargs), 0);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(x),          2);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(n_mul),      3);
                ggml_metal_encoder_dispatch_threadgroups(enc, (ne + 255) / 256, 1, 1, 256, 1, 1);
                return 2;
            }
        }
    }

    // Fused L2Clip (Inkling2 Q/K/rel): SQR -> SUM_ROWS -> SQRT -> SCALE -> CLAMP -> DIV
    if (ctx->use_fusion() && op->op == GGML_OP_SQR && idx + 5 < ctx->n_nodes() &&
        op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op)) {
        static const ggml_op ops6[6] = {
            GGML_OP_SQR, GGML_OP_SUM_ROWS, GGML_OP_SQRT, GGML_OP_SCALE, GGML_OP_CLAMP, GGML_OP_DIV,
        };
        if (ctx->can_fuse_subgraph(idx, ops6, 6)) {
            const ggml_tensor * x      = op->src[0];
            const ggml_tensor * n_sum  = ctx->node(idx + 1);
            const ggml_tensor * n_sqrt = ctx->node(idx + 2);
            const ggml_tensor * n_sc   = ctx->node(idx + 3);
            const ggml_tensor * n_clmp = ctx->node(idx + 4);
            ggml_tensor       * n_div  = ctx->node(idx + 5);
            if (n_sum->src[0] == op && n_sqrt->src[0] == n_sum &&
                n_sc->src[0] == n_sqrt && n_clmp->src[0] == n_sc &&
                n_div->src[0] == x && n_div->src[1] == n_clmp &&
                n_div->type == GGML_TYPE_F32 && ggml_is_contiguous(n_div) &&
                ggml_are_same_shape(n_div, x) &&
                ggml_get_op_params_f32(n_clmp, 0) > 0.0f) {
                for (int j = 1; j < 6; ++j) {
                    if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + j))) {
                        ggml_metal_op_concurrency_reset(ctx);
                        break;
                    }
                }
                const int32_t ne0   = (int32_t) x->ne[0];
                const int32_t nrows = (int32_t) ggml_nrows(x);
                ggml_metal_kargs_l2_clip fargs = {
                    ne0, nrows,
                    ggml_get_op_params_f32(n_sc,   0),
                    ggml_get_op_params_f32(n_sc,   1),
                    ggml_get_op_params_f32(n_clmp, 0),
                    ggml_get_op_params_f32(n_clmp, 1),
                };
                auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_l2_clip_f32");
                ggml_metal_encoder_set_pipeline(enc, pipeline);
                ggml_metal_encoder_set_bytes   (enc, &fargs, sizeof(fargs), 0);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(x),     1);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(n_div), 2);
                ggml_metal_encoder_dispatch_threadgroups(enc, (nrows + 3) / 4, 1, 1, 32, 4, 1);
                return 6;
            }
        }
    }

    // Fused SCALE(s0) + UNARY(SILU|SIGMOID) [+ SCALE(s1)]
    if (ctx->use_fusion() && op->op == GGML_OP_SCALE && idx + 1 < ctx->n_nodes() &&
        op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op) &&
        ggml_get_op_params_f32(op, 1) == 0.0f &&
        ctx->tensor_use_count(op) == 1) {
        ggml_tensor * op_u = ctx->node(idx + 1);
        if (op_u->op == GGML_OP_UNARY && op_u->src[0] == op &&
            op_u->type == GGML_TYPE_F32 && ggml_is_contiguous(op_u)) {
            const ggml_unary_op uop = ggml_get_unary_op(op_u);
            if (uop == GGML_UNARY_OP_SILU || uop == GGML_UNARY_OP_SIGMOID) {
                int n_fuse = 2;
                float s1 = 1.0f;
                ggml_tensor * dst_op = op_u;
                if (idx + 2 < ctx->n_nodes() && ctx->tensor_use_count(op_u) == 1) {
                    ggml_tensor * op_s2 = ctx->node(idx + 2);
                    if (op_s2->op == GGML_OP_SCALE && op_s2->src[0] == op_u &&
                        op_s2->type == GGML_TYPE_F32 && ggml_is_contiguous(op_s2) &&
                        ggml_get_op_params_f32(op_s2, 1) == 0.0f) {
                        s1 = ggml_get_op_params_f32(op_s2, 0);
                        dst_op = op_s2;
                        n_fuse = 3;
                    }
                }
                for (int j = 1; j < n_fuse; ++j) {
                    if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + j))) {
                        ggml_metal_op_concurrency_reset(ctx);
                        break;
                    }
                }
                const int64_t n = ggml_nelements(op);
                ggml_metal_kargs_scale_unary fargs = { n, ggml_get_op_params_f32(op, 0), s1, uop == GGML_UNARY_OP_SILU ? 0 : 1 };
                auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_scale_unary_f32");
                ggml_metal_encoder_set_pipeline(enc, pipeline);
                ggml_metal_encoder_set_bytes   (enc, &fargs, sizeof(fargs), 0);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(dst_op),     2);
                ggml_metal_encoder_dispatch_threadgroups(enc, (int) ((n + 255) / 256), 1, 1, 256, 1, 1);
                return n_fuse;
            }
        }
    }

    // Fused SIGMOID(g [ne0*hc, nt]) + MUL(xn, gate) + DSV4_MOE_WSUM(gated, w [1, hc, nt])
    if (ctx->use_fusion() && op->op == GGML_OP_UNARY && ggml_get_unary_op(op) == GGML_UNARY_OP_SIGMOID &&
        idx + 2 < ctx->n_nodes() && op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 &&
        op->ne[2] == 1 && op->ne[3] == 1 &&
        ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op) &&
        ctx->tensor_use_count(op) == 1) {
        ggml_tensor * op_mul  = ctx->node(idx + 1);
        ggml_tensor * op_wsum = ctx->node(idx + 2);
        if (op_mul->op == GGML_OP_MUL && op_wsum->op == GGML_OP_DSV4_MOE_WSUM &&
            op_mul->type == GGML_TYPE_F32 && op_wsum->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(op_mul) && ggml_is_contiguous(op_wsum) &&
            ctx->tensor_use_count(op_mul) == 1) {
            const ggml_tensor * xn = (op_mul->src[0] == op) ? op_mul->src[1]
                                   : (op_mul->src[1] == op) ? op_mul->src[0] : nullptr;
            const ggml_tensor * ws_x = op_wsum->src[0];
            const ggml_tensor * ws_w = op_wsum->src[1];
            const bool ws_x_match = (ws_x == op_mul) ||
                (ws_x && ws_x->view_src == op_mul && ws_x->view_offs == 0 && ctx->tensor_use_count(ws_x) == 1);
            if (xn && ws_x_match && ws_w && xn->type == GGML_TYPE_F32 && ws_w->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(xn) && ggml_is_contiguous(ws_x) && ggml_is_contiguous(ws_w) &&
                ggml_are_same_shape(xn, op) &&
                ws_x->ne[0] * ws_x->ne[1] == op->ne[0] && ws_x->ne[2] == op->ne[1] && ws_x->ne[3] == 1) {
                for (int j = 1; j <= 2; ++j) {
                    if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + j))) {
                        ggml_metal_op_concurrency_reset(ctx);
                        break;
                    }
                }
                ggml_metal_kargs_hc_fused fargs = { ws_x->ne[0], ws_x->ne[1], ws_x->ne[2] };
                auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_sigmoid_mul_wsum_f32");
                ggml_metal_encoder_set_pipeline(enc, pipeline);
                ggml_metal_encoder_set_bytes   (enc, &fargs, sizeof(fargs), 0);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(xn),         2);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(ws_w),       3);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op_wsum),    4);
                ggml_metal_encoder_dispatch_threadgroups(enc, (int) ((ws_x->ne[0] + 255) / 256), (int) ws_x->ne[2], 1, 256, 1, 1);
                return 3;
            }
        }
    }

    // Fused MoE + gated shared expert add:
    // UNARY(SIGMOID)(sgate_raw [1, nt]) -> MUL(shexp [ne0, nt], gate) -> ADD(moe [ne0, nt], ...)
    if (ctx->use_fusion() && op->op == GGML_OP_UNARY && ggml_get_unary_op(op) == GGML_UNARY_OP_SIGMOID &&
        idx + 2 < ctx->n_nodes() && op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op)) {
        static const ggml_op ops3[3] = { GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD };
        if (ctx->can_fuse_subgraph(idx, ops3, 3)) {
            const ggml_tensor * sig = ctx->node(idx + 0);
            const ggml_tensor * mul = ctx->node(idx + 1);
            ggml_tensor       * add = ctx->node(idx + 2);
            if ((mul->src[0] == sig || mul->src[1] == sig) &&
                (add->src[0] == mul || add->src[1] == mul)) {
                const ggml_tensor * sgate_raw = sig->src[0];
                const ggml_tensor * shexp     = (mul->src[0] == sig) ? mul->src[1] : mul->src[0];
                const ggml_tensor * moe       = (add->src[0] == mul) ? add->src[1] : add->src[0];
                if (sgate_raw && shexp && moe &&
                    shexp->type == GGML_TYPE_F32 && moe->type == GGML_TYPE_F32 && add->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(shexp) && ggml_is_contiguous(moe) && ggml_is_contiguous(add) &&
                    ggml_are_same_shape(moe, shexp) && ggml_are_same_shape(moe, add) &&
                    add->ne[0] > 0 && add->ne[0] <= INT32_MAX &&
                    add->ne[1] > 0 && add->ne[1] <= INT32_MAX &&
                    add->ne[2] == 1 && add->ne[3] == 1 &&
                    sgate_raw->ne[0] == 1 && sgate_raw->ne[1] == add->ne[1] &&
                    sgate_raw->ne[2] == 1 && sgate_raw->ne[3] == 1 &&
                    sgate_raw->data != add->data) {
                    for (int j = 1; j <= 2; ++j) {
                        if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + j))) {
                            ggml_metal_op_concurrency_reset(ctx);
                            break;
                        }
                    }
                    ggml_metal_kargs_moe_shexp_add fargs = { add->ne[0], add->ne[1] };
                    auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_moe_shexp_add_f32");
                    ggml_metal_encoder_set_pipeline(enc, pipeline);
                    ggml_metal_encoder_set_bytes   (enc, &fargs, sizeof(fargs), 0);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(moe),       1);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(shexp),     2);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sgate_raw), 3);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(add),       4);
                    ggml_metal_encoder_dispatch_threadgroups(enc, (int) ((add->ne[0] + 255) / 256), (int) add->ne[1], 1, 256, 1, 1);
                    return 3;
                }
            }
        }
    }

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_kargs_unary args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.ne03  =*/ ne03,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.ne2   =*/ ne2,
        /*.ne3   =*/ ne3,
        /*.nb0   =*/ nb0,
        /*.nb1   =*/ nb1,
        /*.nb2   =*/ nb2,
        /*.nb3   =*/ nb3,
        /*.slope =*/ 0.0,
        /*.scale =*/ 0.0,
        /*.bias  =*/ 0.0,
        /*.val   =*/ 0.0,
        /*.min   =*/ 0.0,
        /*.max   =*/ 0.0,
    };

    if (op->op == GGML_OP_LEAKY_RELU) {
        args.slope = ggml_get_op_params_f32(op, 0);
    }

    if (op->op == GGML_OP_SCALE) {
        args.scale = ggml_get_op_params_f32(op, 0);
        args.bias  = ggml_get_op_params_f32(op, 1);
    }

    if (op->op == GGML_OP_FILL) {
        args.val = ggml_get_op_params_f32(op, 0);
    }

    if (op->op == GGML_OP_CLAMP) {
        args.min = ggml_get_op_params_f32(op, 0);
        args.max = ggml_get_op_params_f32(op, 1);
    }

    if (op->op == GGML_OP_UNARY && ggml_get_unary_op(op) == GGML_UNARY_OP_XIELU) {
        args.slope = ggml_get_op_params_f32(op, 1); // alpha_n
        args.scale = ggml_get_op_params_f32(op, 2); // alpha_p
        args.bias  = ggml_get_op_params_f32(op, 3); // beta
        args.val   = ggml_get_op_params_f32(op, 4); // eps
    }

    auto pipeline = ggml_metal_library_get_pipeline_unary(lib, op);

    if (pipeline.c4) {
        args.ne00 = ne00/4;
        args.ne0  = ne0/4;
    }

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

    if (pipeline.cnt) {
        const int n = pipeline.c4 ? ggml_nelements(op)/4 : ggml_nelements(op);

        const int nth = MIN(256, n);

        ggml_metal_encoder_dispatch_threadgroups(enc, (n + nth - 1)/nth, 1, 1, nth, 1, 1);
    } else {
        const int nth_max = MIN(256, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
        const int nth = MIN(args.ne00, nth_max);
        const int nk0 = (args.ne00 + nth - 1)/nth;

        ggml_metal_encoder_dispatch_threadgroups(enc, nk0*ne01, ne02, ne03, nth, 1, 1);
    }

    return 1;
}

int ggml_metal_op_glu(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    if (op->src[1]) {
        GGML_ASSERT(ggml_are_same_shape(op->src[0], op->src[1]));
    }

    auto pipeline = ggml_metal_library_get_pipeline_glu(lib, op);

    const int32_t swp = ggml_get_op_params_i32(op, 1);
    const float alpha = ggml_get_op_params_f32(op, 2);
    const float limit = ggml_get_op_params_f32(op, 3);

    const int32_t i00 = swp ? ne0 : 0;
    const int32_t i10 = swp ? 0 : ne0;

    ggml_metal_kargs_glu args = {
        /*.ne00 =*/ ne00,
        /*.nb01 =*/ nb01,
        /*.ne10 =*/ op->src[1] ? ne10 : ne00,
        /*.nb11 =*/ op->src[1] ? nb11 : nb01,
        /*.ne0  =*/ ne0,
        /*.nb1  =*/ nb1,
        /*.i00  =*/ op->src[1] ? 0 : i00,
        /*.i10  =*/ op->src[1] ? 0 : i10,
        /*.alpha=*/ alpha,
        /*.limit=*/ limit
    };

    const int64_t nrows = ggml_nrows(op->src[0]);

    // split each row over several threadgroups: with a single row (decode) one threadgroup would run on one GPU core
    const int32_t nth = std::max(1, std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), std::min(256, ne0)));
    const int32_t nk  = (ne0 + nth - 1)/nth;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    if (op->src[1]) {
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    } else {
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 2);
    }
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, nk, nrows, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_sum(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op  = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const uint64_t n = (uint64_t) ggml_nelements(op->src[0]);

    ggml_metal_kargs_sum args = {
        /*.np =*/ n,
    };

    auto pipeline = ggml_metal_library_get_pipeline_sum(lib, op);

    int nth = 32; // SIMD width

    while (nth < (int) n && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    nth = std::min(nth, (int) n);

    const int nsg = (nth + 31) / 32;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, GGML_PAD(nsg * sizeof(float), 16), 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_sum_rows(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_kargs_sum_rows args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
    };

    auto pipeline = ggml_metal_library_get_pipeline_sum_rows(lib, op);

    if (pipeline.c4) {
        args.ne00 = ne00/4;
        args.ne0  = ne0/4;
    }

    int nth = 32; // SIMD width

    while (nth < args.ne00 && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    nth = std::min(nth, (int) args.ne00);

    const size_t smem = pipeline.smem;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

    if (ne00 <= N_SHORT_ROW_NCOLS) {
        const int nth = 256;

        ggml_metal_encoder_dispatch_threadgroups(enc, (ne01*ne02 + nth - 1)/nth, 1, ne03, nth, 1, 1);

        return 1;
    }

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

    return 1;
}

int ggml_metal_op_cumsum(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline_blk = ggml_metal_library_get_pipeline_cumsum_blk(lib, op);

    int nth = 1;
    while (nth < ne00 && 2*nth <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline_blk)) {
        nth *= 2;
    }

    GGML_ASSERT(ne00 <= nth*nth);

    const int64_t net0 = (ne00 + nth - 1) / nth;
    const int64_t net1 = ne01;
    const int64_t net2 = ne02;
    const int64_t net3 = ne03;

    const uint64_t nbt0 = sizeof(float);
    const uint64_t nbt1 = net0*nbt0;
    const uint64_t nbt2 = net1*nbt1;
    const uint64_t nbt3 = net2*nbt2;

    const size_t smem = GGML_PAD(32*sizeof(float), 16);

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_buffer_id bid_tmp = bid_dst;
    bid_tmp.offs += ggml_nbytes(op);

    {
        ggml_metal_kargs_cumsum_blk args = {
            /*.ne00 =*/ ne00,
            /*.ne01 =*/ ne01,
            /*.ne02 =*/ ne02,
            /*.ne03 =*/ ne03,
            /*.nb00 =*/ nb00,
            /*.nb01 =*/ nb01,
            /*.nb02 =*/ nb02,
            /*.nb03 =*/ nb03,
            /*.net0 =*/ net0,
            /*.net1 =*/ net1,
            /*.net2 =*/ net2,
            /*.net3 =*/ net3,
            /*.nbt0 =*/ nbt0,
            /*.nbt1 =*/ nbt1,
            /*.nbt2 =*/ nbt2,
            /*.nbt3 =*/ nbt3,
            /*.outb =*/ ne00 > nth,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline_blk);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_tmp,  2);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  3);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

        ggml_metal_encoder_dispatch_threadgroups(enc, net0*ne01, ne02, ne03, nth, 1, 1);
    }

    if (ne00 > nth) {
        ggml_metal_op_concurrency_reset(ctx);

        {
            ggml_metal_kargs_cumsum_blk args = {
                /*.ne00 =*/ net0,
                /*.ne01 =*/ net1,
                /*.ne02 =*/ net2,
                /*.ne03 =*/ net3,
                /*.nb00 =*/ nbt0,
                /*.nb01 =*/ nbt1,
                /*.nb02 =*/ nbt2,
                /*.nb03 =*/ nbt3,
                /*.net0 =*/ net0,
                /*.net1 =*/ net1,
                /*.net2 =*/ net2,
                /*.net3 =*/ net3,
                /*.nbt0 =*/ nbt0,
                /*.nbt1 =*/ nbt1,
                /*.nbt2 =*/ nbt2,
                /*.nbt3 =*/ nbt3,
                /*.outb =*/ false,
            };

            ggml_metal_encoder_set_pipeline(enc, pipeline_blk);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_tmp, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_tmp, 2);
            ggml_metal_encoder_set_buffer  (enc, bid_tmp, 3);

            ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

            ggml_metal_encoder_dispatch_threadgroups(enc, net1, net2, net3, nth, 1, 1);
        }

        ggml_metal_op_concurrency_reset(ctx);

        {
            auto pipeline_add = ggml_metal_library_get_pipeline_cumsum_add(lib, op);

            ggml_metal_kargs_cumsum_add args = {
                /*.ne00 =*/ ne00,
                /*.ne01 =*/ ne01,
                /*.ne02 =*/ ne02,
                /*.ne03 =*/ ne03,
                /*.nb00 =*/ nb00,
                /*.nb01 =*/ nb01,
                /*.nb02 =*/ nb02,
                /*.nb03 =*/ nb03,
                /*.net0 =*/ net0,
                /*.net1 =*/ net1,
                /*.net2 =*/ net2,
                /*.net3 =*/ net3,
                /*.nbt0 =*/ nbt0,
                /*.nbt1 =*/ nbt1,
                /*.nbt2 =*/ nbt2,
                /*.nbt3 =*/ nbt3,
            };

            ggml_metal_encoder_set_pipeline(enc, pipeline_add);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_tmp, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_dst, 2);

            ggml_metal_encoder_dispatch_threadgroups(enc, net0*ne01, ne02, ne03, nth, 1, 1);
        }
    }

    return 1;
}

int ggml_metal_op_get_rows(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline = ggml_metal_library_get_pipeline_get_rows(lib, op->src[0]->type);

    ggml_metal_kargs_get_rows args = {
        /*.ne00t =*/ ggml_is_quantized(op->src[0]->type) ? ne00/16 : ne00,
        /*.ne00  =*/ ne00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne10  =*/ ne10,
        /*.nb10  =*/ nb10,
        /*.nb11  =*/ nb11,
        /*.nb12  =*/ nb12,
        /*.nb1   =*/ nb1,
        /*.nb2   =*/ nb2,
        /*.nb3   =*/ nb3,
    };

    const int nth = std::min(args.ne00t, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    const int nw0 = (args.ne00t + nth - 1)/nth;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, nw0*ne10, ne11, ne12, nth, 1, 1);

    return 1;
}

int ggml_metal_op_set_rows(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline = ggml_metal_library_get_pipeline_set_rows(lib, op);

    const int32_t nk0 = ne0/ggml_blck_size(op->type);

    int nth = 32; // SIMD width

    while (nth < nk0 && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    int nrptg = 1;
    if (nth > nk0) {
        nrptg = (nth + nk0 - 1)/nk0;
        nth   = nk0;

        if (nrptg*nth > ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
            nrptg--;
        }
    }

    nth = std::min(nth, nk0);

    ggml_metal_kargs_set_rows args = {
        /*.nk0  =*/ nk0,
        /*.ne01 =*/ ne01,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nrptg - 1)/nrptg, ne02, ne03, nth, nrptg, 1);

    return 1;
}

int ggml_metal_op_diag(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS(int32_t,  ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS(int32_t,  ne, op, ne);
    GGML_TENSOR_LOCALS(uint64_t, nb, op, nb);

    ggml_metal_kargs_diag args = {
        /*.ne00 =*/ne00,
        /*.ne01 =*/ne01,
        /*.ne02 =*/ne02,
        /*.ne03 =*/ne03,
        /*.nb00 =*/nb00,
        /*.nb01 =*/nb01,
        /*.nb02 =*/nb02,
        /*.nb03 =*/nb03,
        /*.ne0  =*/ne0,
        /*.ne1  =*/ne1,
        /*.ne2  =*/ne2,
        /*.ne3  =*/ne3,
        /*.nb0  =*/nb0,
        /*.nb1  =*/nb1,
        /*.nb2  =*/nb2,
        /*.nb3  =*/nb3,
    };

    auto pipeline = ggml_metal_library_get_pipeline_diag(lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne1, ne2, ne3, 32, 1, 1);

    return 1;
}

int ggml_metal_op_lightning_indexer(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_encoder_t enc = ctx->enc;

    GGML_ASSERT(op->op == GGML_OP_LIGHTNING_INDEXER);

    const ggml_tensor * q = op->src[0];
    const ggml_tensor * k = op->src[1];
    const ggml_tensor * w = op->src[2];
    const ggml_tensor * m = op->src[3];

    GGML_ASSERT(q->type == GGML_TYPE_F32);
    GGML_ASSERT(k->type == GGML_TYPE_F32  ||
                k->type == GGML_TYPE_F16  ||
                k->type == GGML_TYPE_BF16 ||
                k->type == GGML_TYPE_Q4_0 ||
                k->type == GGML_TYPE_Q4_1 ||
                k->type == GGML_TYPE_Q5_0 ||
                k->type == GGML_TYPE_Q5_1 ||
                k->type == GGML_TYPE_Q8_0 ||
                k->type == GGML_TYPE_F8_E4M3);
    GGML_ASSERT(w->type == GGML_TYPE_F32);
    GGML_ASSERT(m->type == GGML_TYPE_F16);
    GGML_ASSERT(op->type == GGML_TYPE_F32);

    GGML_ASSERT(q->ne[0] == OP_LIGHTNING_INDEXER_DK);

    ggml_metal_kargs_lightning_indexer args = {
        /*.n_kv      =*/ (int32_t) k->ne[2],
        /*.n_batch   =*/ (int32_t) q->ne[2],
        /*.mask_ne3  =*/ (int32_t) m->ne[3],
        /*.nb1       =*/ op->nb[1],
        /*.nb3       =*/ op->nb[3],
        /*.nbq1      =*/ q->nb[1],
        /*.nbq2      =*/ q->nb[2],
        /*.nbq3      =*/ q->nb[3],
        /*.nbk2      =*/ k->nb[2],
        /*.nbk3      =*/ k->nb[3],
        /*.nbw1      =*/ w->nb[1],
        /*.nbw3      =*/ w->nb[3],
        /*.nbm1      =*/ m->nb[1],
        /*.nbm3      =*/ m->nb[3],
    };

    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(q),  1);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(k),  2);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(w),  3);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(m),  4);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 5);

    const int nsg   = OP_LIGHTNING_INDEXER_NSG;
    const int nkptg = OP_LIGHTNING_INDEXER_NKPSG*nsg;
    const int nbptg = OP_LIGHTNING_INDEXER_NBPTG;

    auto pipeline = ggml_metal_library_get_pipeline_lightning_indexer(ctx->lib, op);
    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
    ggml_metal_encoder_dispatch_threadgroups(enc,
            (k->ne[2] + nkptg - 1)/nkptg,
            (q->ne[2] + nbptg - 1)/nbptg,
            q->ne[3], 32, nsg, 1);

    return 1;
}

int ggml_metal_op_top_k_mask(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * mask   = op->src[0];
    const ggml_tensor * top_k  = op->src[1];
    const ggml_tensor * score  = op->src[2];
    const ggml_tensor * blocks = op->src[3];
    const ggml_tensor * extra  = op->src[4];

    GGML_ASSERT(op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32);
    GGML_ASSERT(mask->type == op->type);
    GGML_ASSERT(top_k->type == GGML_TYPE_I32);
    GGML_ASSERT(!score  || score->type  == GGML_TYPE_F32);
    GGML_ASSERT(!blocks || blocks->type == GGML_TYPE_I32);
    GGML_ASSERT(!extra  || extra->type  == GGML_TYPE_I32);

    const int32_t n_kv    = mask->ne[0];
    const int32_t n_top   = (int32_t) top_k->ne[0];
    const int32_t n_pick  = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const int32_t n_blk   = blocks ? blocks->ne[0] : 0;
    const int32_t n_extra = extra  ? extra->ne[0]  : 0;

    const ggml_metal_buffer_id bid = ggml_metal_get_buffer_id(op);

    // the vector fill stores 4 elements at a time
    const int32_t ts      = ggml_type_size(op->type);
    const int64_t n_elems = ggml_nelements(op);

    const bool has_score  = score  != NULL;
    const bool has_blocks = blocks != NULL;
    const bool has_extra  = extra  != NULL;

    const bool vec = n_elems % 4 == 0 && bid.offs % (4*ts) == 0;

    ggml_metal_kargs_top_k_mask args = {
        /*.n_kv    =*/ n_kv,
        /*.m1      =*/ (int32_t) mask->ne[1],
        /*.m2      =*/ (int32_t) mask->ne[2],
        /*.m3      =*/ (int32_t) mask->ne[3],
        /*.n_top   =*/ n_top,
        /*.n_pick  =*/ n_pick,
        /*.n_blk   =*/ n_blk,
        /*.n_extra =*/ n_extra,
        /*.n_elems =*/ n_elems,
        /*.nb1     =*/ op->nb[1],
        /*.nb2     =*/ op->nb[2],
        /*.nb3     =*/ op->nb[3],
        /*.nbm1    =*/ mask->nb[1],
        /*.nbm2    =*/ mask->nb[2],
        /*.nbm3    =*/ mask->nb[3],
        /*.nbk0    =*/ top_k->nb[0],
        /*.nbk1    =*/ top_k->nb[1],
        /*.nbk2    =*/ top_k->nb[2],
        /*.nbk3    =*/ top_k->nb[3],
        /*.nbs0    =*/ score  ? score->nb[0]  : 0,
        /*.nbs1    =*/ score  ? score->nb[1]  : 0,
        /*.nbs2    =*/ score  ? score->nb[2]  : 0,
        /*.nbs3    =*/ score  ? score->nb[3]  : 0,
        /*.nbb0    =*/ blocks ? blocks->nb[0] : 0,
        /*.nbb1    =*/ blocks ? blocks->nb[1] : 0,
        /*.nbe0    =*/ extra  ? extra->nb[0]  : 0,
        /*.nbe1    =*/ extra  ? extra->nb[1]  : 0,
        /*.nbe2    =*/ extra  ? extra->nb[2]  : 0,
        /*.nbe3    =*/ extra  ? extra->nb[3]  : 0,
    };

    // the fill covers the whole dst, the scatter overwrites the kept cells with the mask values
    {
        auto pipeline_fill = ggml_metal_library_get_pipeline_top_k_mask(lib, op, true, false, false, false, vec);

        const int64_t n_fill  = n_elems/(vec ? 4 : 1);
        const int32_t nth_max = ggml_metal_pipeline_max_theads_per_threadgroup(pipeline_fill);

        int nth = 32; // SIMD width

        while (nth < nth_max && nth < n_fill) {
            nth *= 2;
        }

        ggml_metal_encoder_set_pipeline(enc, pipeline_fill);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, bid, 1);

        ggml_metal_encoder_dispatch_threadgroups(enc, (n_fill + nth - 1)/nth, 1, 1, nth, 1, 1);

        ggml_metal_op_concurrency_reset(ctx);
    }

    {
        auto pipeline = ggml_metal_library_get_pipeline_top_k_mask(lib, op, false, has_score, has_blocks, has_extra, false);

        const int32_t n_max   = n_top + n_extra;
        const int32_t nth_max = ggml_metal_pipeline_max_theads_per_threadgroup(pipeline);

        int nth = 32; // SIMD width

        while (nth < nth_max && nth < n_max) {
            nth *= 2;
        }

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(mask),  1);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(top_k), 2);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(score  ? score  : mask), 3);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(blocks ? blocks : mask), 4);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(extra  ? extra  : mask), 5);
        ggml_metal_encoder_set_buffer(enc, bid, 6);

        ggml_metal_encoder_dispatch_threadgroups(enc, op->ne[1], op->ne[2], op->ne[3], nth, 1, 1);
    }

    return 1;
}

int ggml_metal_op_dsv4_hc(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_encoder_t enc = ctx->enc;
    auto pipeline = ggml_metal_library_get_pipeline_dsv4_hc(ctx->lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);

    switch (op->op) {
        case GGML_OP_DSV4_HC_COMB:
            {
                const ggml_tensor * mixes = op->src[0];
                const ggml_tensor * scale = op->src[1];
                const ggml_tensor * base  = op->src[2];

                GGML_ASSERT(mixes->type == GGML_TYPE_F32);
                GGML_ASSERT(scale->type == GGML_TYPE_F32);
                GGML_ASSERT(base->type  == GGML_TYPE_F32);
                GGML_ASSERT(op->type    == GGML_TYPE_F32);
                GGML_ASSERT(mixes->ne[0] == 24);
                GGML_ASSERT(op->ne[0] == 4 && op->ne[1] == 4);

                ggml_metal_kargs_dsv4_hc_comb args = {
                    /*.n_tokens =*/ (int32_t) mixes->ne[1],
                    /*.n_iter   =*/ ggml_get_op_params_i32(op, 1),
                    /*.nb_m0    =*/ mixes->nb[0],
                    /*.nb_m1    =*/ mixes->nb[1],
                    /*.nb_s0    =*/ scale->nb[0],
                    /*.nb_b0    =*/ base->nb[0],
                    /*.nb_d0    =*/ op->nb[0],
                    /*.nb_d1    =*/ op->nb[1],
                    /*.nb_d2    =*/ op->nb[2],
                    /*.eps      =*/ ggml_get_op_params_f32(op, 0),
                };

                ggml_metal_encoder_set_bytes (enc, &args, sizeof(args), 0);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(mixes), 1);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(scale), 2);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(base),  3);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op),    4);

                // One SIMDgroup owns one 4x4 Sinkhorn matrix. Packing up to four
                // independent tokens per threadgroup keeps both decode and prompt
                // dispatches compact without any threadgroup-memory synchronization.
                const int nsg = std::min(4, args.n_tokens);
                ggml_metal_encoder_dispatch_threadgroups(
                        enc, (args.n_tokens + nsg - 1)/nsg, 1, 1, 32, nsg, 1);
            } break;
        case GGML_OP_DSV4_HC_PRE:
            {
                const ggml_tensor * x       = op->src[0];
                const ggml_tensor * weights = op->src[1];

                GGML_ASSERT(x->type       == GGML_TYPE_F32);
                GGML_ASSERT(weights->type == GGML_TYPE_F32);
                GGML_ASSERT(op->type      == GGML_TYPE_F32);

                ggml_metal_kargs_dsv4_hc_pre args = {
                    /*.n_embd   =*/ (int32_t) x->ne[0],
                    /*.n_tokens =*/ (int32_t) x->ne[2],
                    /*.nb_x0    =*/ x->nb[0],
                    /*.nb_x1    =*/ x->nb[1],
                    /*.nb_x2    =*/ x->nb[2],
                    /*.nb_w0    =*/ weights->nb[0],
                    /*.nb_w1    =*/ weights->nb[1],
                    /*.nb_w2    =*/ weights->nb[2],
                    /*.nb_d0    =*/ op->nb[0],
                    /*.nb_d1    =*/ op->nb[1],
                    /*.scale    =*/ ggml_get_op_params_f32(op, 0),
                };

                ggml_metal_encoder_set_bytes (enc, &args, sizeof(args), 0);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(x),       1);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(weights), 2);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op),      3);

                const int n_tiles = (args.n_embd + 31)/32;
                const int nsg = std::min(4, n_tiles);
                ggml_metal_encoder_dispatch_threadgroups(
                        enc, (n_tiles + nsg - 1)/nsg, args.n_tokens, 1, 32, nsg, 1);
            } break;
        case GGML_OP_DSV4_HC_POST:
            {
                const ggml_tensor * x        = op->src[0];
                const ggml_tensor * residual = op->src[1];
                const ggml_tensor * post     = op->src[2];
                const ggml_tensor * comb     = op->src[3];

                GGML_ASSERT(x->type        == GGML_TYPE_F32);
                GGML_ASSERT(residual->type == GGML_TYPE_F32);
                GGML_ASSERT(post->type     == GGML_TYPE_F32);
                GGML_ASSERT(op->type       == GGML_TYPE_F32);
                GGML_ASSERT(residual->ne[1] == 4);

                ggml_metal_kargs_dsv4_hc_post args = {
                    /*.n_embd   =*/ (int32_t) x->ne[0],
                    /*.n_tokens =*/ (int32_t) x->ne[1],
                    /*.nb_x0    =*/ x->nb[0],
                    /*.nb_x1    =*/ x->nb[1],
                    /*.nb_r0    =*/ residual->nb[0],
                    /*.nb_r1    =*/ residual->nb[1],
                    /*.nb_r2    =*/ residual->nb[2],
                    /*.nb_p0    =*/ post->nb[0],
                    /*.nb_p1    =*/ post->nb[1],
                    /*.nb_c0    =*/ comb ? comb->nb[0] : 0,
                    /*.nb_c1    =*/ comb ? comb->nb[1] : 0,
                    /*.nb_c2    =*/ comb ? comb->nb[2] : 0,
                    /*.nb_d0    =*/ op->nb[0],
                    /*.nb_d1    =*/ op->nb[1],
                    /*.nb_d2    =*/ op->nb[2],
                };

                ggml_metal_encoder_set_bytes (enc, &args, sizeof(args), 0);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(x),        1);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(residual), 2);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(post),     3);
                if (comb) {
                    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(comb), 4);
                    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op),   5);
                } else {
                    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op),   4);
                }

                const int n_tiles = (args.n_embd + 31)/32;
                const int nsg = std::min(4, n_tiles);
                ggml_metal_encoder_dispatch_threadgroups(
                        enc, (n_tiles + nsg - 1)/nsg, args.n_tokens, 1, 32, nsg, 1);
            } break;
        default:
            GGML_ABORT("fatal error");
    }

    return 1;
}

int ggml_metal_op_soft_max(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    if (ctx->use_fusion()) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_TOPK_MOE) {
            return ggml_metal_op_topk_moe(ctx, idx);
        }
    }

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    float scale;
    float max_bias;

    memcpy(&scale,    ((const int32_t *) op->op_params) + 0, sizeof(scale));
    memcpy(&max_bias, ((const int32_t *) op->op_params) + 1, sizeof(max_bias));

    // Fused MoE router: SOFT_MAX + ARGSORT(DESC) + GET_ROWS(top-k) + SUM_ROWS + CLAMP + DIV
    if (ctx->use_fusion() && idx + 5 < ctx->n_nodes() &&
        op->src[1] == nullptr && op->src[2] == nullptr &&
        scale == 1.0f && max_bias == 0.0f &&
        op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 &&
        op->ne[0] > 0 && op->ne[0] <= 512 && op->ne[2] == 1 && op->ne[3] == 1 &&
        ggml_is_contiguous_rows(op->src[0])) {
        ggml_tensor * op_sort = ctx->node(idx + 1);
        ggml_tensor * op_get  = ctx->node(idx + 2);
        ggml_tensor * op_sum  = ctx->node(idx + 3);
        ggml_tensor * op_clmp = ctx->node(idx + 4);
        ggml_tensor * op_div  = ctx->node(idx + 5);
        if (op_sort->op == GGML_OP_ARGSORT && op_get->op == GGML_OP_GET_ROWS &&
            op_sum->op == GGML_OP_SUM_ROWS && op_clmp->op == GGML_OP_CLAMP && op_div->op == GGML_OP_DIV &&
            op_sort->src[0] == op && op_sort->type == GGML_TYPE_I32 &&
            ggml_get_op_params_i32(op_sort, 0) == (int32_t) GGML_SORT_ORDER_DESC &&
            op_clmp->src[0] == op_sum && op_div->src[1] == op_clmp &&
            op_div->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op_div)) {
            const ggml_tensor * g_probs = op_get->src[0];
            const ggml_tensor * g_ids   = op_get->src[1];
            const bool probs_ok = g_probs && (g_probs == op || (g_probs->view_src == op && g_probs->view_offs == 0));
            const bool ids_ok   = g_ids && g_ids->op == GGML_OP_VIEW && g_ids->view_src == op_sort && g_ids->view_offs == 0 &&
                                  g_ids->ne[0] > 0 && g_ids->ne[0] <= 32 && g_ids->ne[1] == op->ne[1] &&
                                  g_ids->ne[2] == 1 && g_ids->ne[3] == 1 && g_ids->nb[1] == op_sort->nb[1];
            const ggml_tensor * w_2d = op_sum->src[0];
            const bool w2d_ok = w_2d && (w_2d == op_get || (w_2d->view_src == op_get && w_2d->view_offs == 0)) &&
                                op_div->src[0] == w_2d &&
                                op_div->ne[0] == g_ids->ne[0] && op_div->ne[1] == op->ne[1] &&
                                op_div->ne[2] == 1 && op_div->ne[3] == 1;
            const bool uses_ok =
                ctx->tensor_use_count(op) == 2 &&
                ctx->tensor_use_count(op_sort) == 1 &&
                ctx->tensor_use_count(op_sum) == 1 &&
                ctx->tensor_use_count(op_clmp) == 1 &&
                ((w_2d == op_get && ctx->tensor_use_count(op_get) == 2) ||
                 (w_2d != op_get && ctx->tensor_use_count(op_get) == 1 && ctx->tensor_use_count(w_2d) == 2));
            if (probs_ok && ids_ok && w2d_ok && uses_ok) {
                for (int j = 1; j <= 5; ++j) {
                    if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + j))) {
                        ggml_metal_op_concurrency_reset(ctx);
                        break;
                    }
                }
                ggml_metal_kargs_topk_moe_newt fargs = {
                    (int32_t) op->ne[0],
                    (int32_t) g_ids->ne[0],
                    (int32_t) op->ne[1],
                    0,
                    (uint64_t) op->src[0]->nb[1],
                    (uint64_t) op_sort->nb[1],
                    (uint64_t) op_div->nb[1],
                    ggml_get_op_params_f32(op_clmp, 0),
                    ggml_get_op_params_f32(op_clmp, 1),
                };
                auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_topk_moe_newt_f32");
                ggml_metal_encoder_set_pipeline(enc, pipeline);
                ggml_metal_encoder_set_bytes   (enc, &fargs, sizeof(fargs), 0);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op_sort),    2);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op_div),     3);
                ggml_metal_encoder_dispatch_threadgroups(enc, (int) op->ne[1], 1, 1, 256, 1, 1);
                if (ctx->mem_ranges && !ggml_mem_ranges_add_dst(ctx->mem_ranges, op_sort)) {
                    ggml_metal_op_concurrency_reset(ctx);
                }
                return 6;
            }
        }
    }

    const uint32_t n_head      = op->src[0]->ne[2];
    const  int32_t n_head_log2 = 1u << (uint32_t) floorf(log2f((float) n_head));

    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    // softmax

    ggml_metal_kargs_soft_max args = {
        /*.ne00        =*/ ne00,
        /*.ne01        =*/ ne01,
        /*.ne02        =*/ ne02,
        /*.nb01        =*/ nb01,
        /*.nb02        =*/ nb02,
        /*.nb03        =*/ nb03,
        /*.ne11        =*/ ne11,
        /*.ne12        =*/ ne12,
        /*.ne13        =*/ ne13,
        /*.nb11        =*/ nb11,
        /*.nb12        =*/ nb12,
        /*.nb13        =*/ nb13,
        /*.nb1         =*/ nb1,
        /*.nb2         =*/ nb2,
        /*.nb3         =*/ nb3,
        /*.scale       =*/ scale,
        /*.max_bias    =*/ max_bias,
        /*.m0          =*/ m0,
        /*.m1          =*/ m1,
        /*.n_head_log2 =*/ n_head_log2,
    };

    auto pipeline = ggml_metal_library_get_pipeline_soft_max(lib, op);

    int nth = 32; // SIMD width

    if (ne00%4 == 0) {
        while (nth < ne00/4 && nth*ne01*ne02*ne03 < 256) {
            nth *= 2;
        }
    } else {
        while (nth < ne00 && nth*ne01*ne02*ne03 < 256) {
            nth *= 2;
        }
    }

    const size_t smem = pipeline.smem;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    if (op->src[1]) {
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    } else {
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 2);
    }
    if (op->src[2]) {
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[2]), 3);
    } else {
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 3);
    }
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 4);

    if (ne00 <= N_SHORT_ROW_NCOLS) {
        const int nth = 256;

        ggml_metal_encoder_dispatch_threadgroups(enc, (ne01*ne02 + nth - 1)/nth, 1, ne03, nth, 1, 1);

        return 1;
    }

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

    return 1;
}

int ggml_metal_op_ssm_conv(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    int n_fuse = 1;
    bool use_silu = false;

    if (ctx->use_fusion()) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_SSM_CONV_SILU) {
            n_fuse = n;
            use_silu = true;

            ctx->count_fusions(fusion);
        }
    }

    ggml_metal_kargs_ssm_conv args = {
        /*.ne00       =*/ ne00,
        /*.ne01       =*/ ne01,
        /*.ne02       =*/ ne02,
        /*.nb00       =*/ nb00,
        /*.nb01       =*/ nb01,
        /*.nb02       =*/ nb02,
        /*.ne11       =*/ ne11,
        /*.nb10       =*/ nb10,
        /*.nb11       =*/ nb11,
        /*.ne0        =*/ ne0,
        /*.ne1        =*/ ne1,
        /*.ne2        =*/ ne2,
        /*.nb0        =*/ nb0,
        /*.nb1        =*/ nb1,
        /*.nb2        =*/ nb2,
        /*.apply_silu =*/ use_silu ? 1 : 0,
        /*.pad        =*/ 0,
    };

    const ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(n_fuse > 1 ? ctx->node(idx + n_fuse - 1) : op);

    // Use batched kernel for prefill (ne1 > 1) to reduce threadgroup dispatch overhead
    const bool use_batched = (ne1 > 1);

    if (use_batched) {
        // Determine the smallest power of 2 that's >= ne1, but <= 256
        int BATCH_SIZE;
        if      (ne1 > 128) BATCH_SIZE = 256;
        else if (ne1 > 64 ) BATCH_SIZE = 128;
        else if (ne1 > 32 ) BATCH_SIZE = 64;
        else if (ne1 > 16 ) BATCH_SIZE = 32;
        else if (ne1 > 8  ) BATCH_SIZE = 16;
        else if (ne1 > 4  ) BATCH_SIZE = 8;
        else                BATCH_SIZE = 2;

        auto pipeline = ggml_metal_library_get_pipeline_ssm_conv_batched(lib, op, BATCH_SIZE, (int32_t) ne10, use_silu);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer(enc, bid_dst, 3);

        // Dispatch: ne01 rows, ceil(ne1/BATCH_SIZE) token batches, ne02 sequences
        // Each threadgroup has BATCH_SIZE threads, each handling one token
        const int n_token_batches = (ne1 + BATCH_SIZE - 1) / BATCH_SIZE;
        ggml_metal_encoder_dispatch_threadgroups(enc, ne01, n_token_batches, ne02, BATCH_SIZE, 1, 1);
    } else {
        auto pipeline = ggml_metal_library_get_pipeline_ssm_conv(lib, op, (int32_t) ne10, use_silu);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer(enc, bid_dst, 3);

        ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne1, ne02, 1, 1, 1);
    }

    if (n_fuse > 1 && ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: SSM_CONV + UNARY\n", __func__);
    }

    return n_fuse;
}

int ggml_metal_op_ssm_scan(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;
    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx->dev);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne3, op->src[3], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb3, op->src[3], nb);
    GGML_TENSOR_LOCALS( int32_t, ne4, op->src[4], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb4, op->src[4], nb);
    GGML_TENSOR_LOCALS( int32_t, ne5, op->src[5], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb5, op->src[5], nb);
    GGML_TENSOR_LOCALS( int32_t, ne6, op->src[6], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb6, op->src[6], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const ggml_tensor * src3 = op->src[3];
    const ggml_tensor * src4 = op->src[4];
    const ggml_tensor * src5 = op->src[5];
    const ggml_tensor * src6 = op->src[6];

    GGML_ASSERT(src3);
    GGML_ASSERT(src4);
    GGML_ASSERT(src5);
    GGML_ASSERT(src6);

    const int64_t d_state      = ne00;
    const int64_t d_inner      = ne01;
    const int64_t n_head       = ne02;
    const int64_t n_group      = ne41;
    const int64_t n_seq_tokens = ne12;
    const int64_t n_seqs       = ne13;
    const int64_t K            = ggml_get_op_params_i32(op, 0);

    GGML_ASSERT(K >= 1);
    GGML_ASSERT(ggml_nelements(op->src[1]) + K*d_state*d_inner*n_head*n_seqs == ggml_nelements(op));

    ggml_metal_kargs_ssm_scan args = {
        /*.d_state      =*/ d_state,
        /*.d_inner      =*/ d_inner,
        /*.n_head       =*/ n_head,
        /*.n_group      =*/ n_group,
        /*.n_seq_tokens =*/ n_seq_tokens,
        /*.n_seq_tokens_total =*/ n_seq_tokens,
        /*.token_offset =*/ 0,
        /*.n_seqs       =*/ n_seqs,
        /*.K            =*/ K,
        /*.s_off        =*/ ggml_nelements(op->src[1]) * sizeof(float),
        /*.nb00         =*/ nb00,
        /*.nb01         =*/ nb01,
        /*.nb02         =*/ nb02,
        /*.nb03         =*/ nb03,
        /*.nb10         =*/ nb10,
        /*.nb11         =*/ nb11,
        /*.nb12         =*/ nb12,
        /*.ns12         =*/ nb12/nb10,
        /*.nb13         =*/ nb13,
        /*.nb20         =*/ nb20,
        /*.nb21         =*/ nb21,
        /*.ns21         =*/ nb21/nb20,
        /*.nb22         =*/ nb22,
        /*.ne30         =*/ ne30,
        /*.nb31         =*/ nb31,
        /*.nb41         =*/ nb41,
        /*.nb42         =*/ nb42,
        /*.ns42         =*/ nb42/nb40,
        /*.nb43         =*/ nb43,
        /*.nb51         =*/ nb51,
        /*.nb52         =*/ nb52,
        /*.ns52         =*/ nb52/nb50,
        /*.nb53         =*/ nb53,
        /*.nb0          =*/ nb0,
    };

    constexpr int64_t CHUNK = OP_SSM_SCAN_SSD_CS;

    const int64_t snap_reserve = K > 1 ? K : 0; // tokens reserved for sequential kernel rollback snapshots
    const int64_t mma_tokens = ((n_seq_tokens - snap_reserve) / CHUNK) * CHUNK; // largest multiple of CHUNK that leaves snap_reserve for the tail
    const bool use_mma =
        mma_tokens > 0 &&
        ne30 == 1 && // checks that A tensor is set to scalar decay per head (A shape {1, n_head})
        props_dev->has_simdgroup_mm && // hardware check for M1 or newer
        d_state % 8 == 0 && // d_state must be multiple of 8 to align with simdgroup_float 8x8 tiles
        d_inner == OP_SSM_SCAN_SSD_HD; // mma kernel is specialized for the Mamba-2 head dim; this checks it

    const auto dispatch = [&](ggml_metal_pipeline_with_params pipeline, int64_t nth, int64_t n_tg_x) {
        GGML_ASSERT(nth <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
        GGML_ASSERT(pipeline.smem <= props_dev->max_theadgroup_memory_size);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), 3);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[3]), 4);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[4]), 5);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[5]), 6);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[6]), 7);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         8);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, n_tg_x, n_head, n_seqs, nth, 1, 1);
    };

    if (!use_mma) {
        dispatch(ggml_metal_library_get_pipeline_ssm_scan(lib, op, false), d_state, d_inner);
        return 1;
    }

    args.n_seq_tokens = mma_tokens;
    dispatch(
        ggml_metal_library_get_pipeline_ssm_scan_ssd_mma(lib, op),
        OP_SSM_SCAN_SSD_NSG*32,
        1);

    if (mma_tokens < n_seq_tokens) {
        ggml_metal_op_concurrency_reset(ctx);

        args.n_seq_tokens = n_seq_tokens - mma_tokens;
        args.token_offset = mma_tokens;
        dispatch(ggml_metal_library_get_pipeline_ssm_scan(lib, op, true), d_state, d_inner);
    }

    return 1;
}

int ggml_metal_op_rwkv(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int64_t B = op->op == GGML_OP_RWKV_WKV6 ? op->src[5]->ne[1] : op->src[6]->ne[1];
    const int64_t T = op->src[0]->ne[2];
    const int64_t C = op->ne[0];
    const int64_t H = op->src[0]->ne[1];

    auto pipeline = ggml_metal_library_get_pipeline_rwkv(lib, op);

    int ida = 0;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[3]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[4]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[5]), ida++);
    if (op->op == GGML_OP_RWKV_WKV7) {
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[6]), ida++);
    }
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         ida++);
    ggml_metal_encoder_set_bytes   (enc, (void *) &B, sizeof(B), ida++);
    ggml_metal_encoder_set_bytes   (enc, (void *) &T, sizeof(T), ida++);
    ggml_metal_encoder_set_bytes   (enc, (void *) &C, sizeof(C), ida++);
    ggml_metal_encoder_set_bytes   (enc, (void *) &H, sizeof(H), ida++);

    ggml_metal_encoder_dispatch_threadgroups(enc, B * H, 1, 1, C/H, 1, 1);

    return 1;
}

int ggml_metal_op_gated_delta_net(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const bool use_fusion = ctx->use_fusion();
    const int  debug_fusion = ggml_metal_fusion_info_debug(ctx->finfo);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline = ggml_metal_library_get_pipeline_gated_delta_net(lib, op);

    // when fused with the trailing cache cpy, the snapshots are written straight into the
    // recurrent cache and the cpy is skipped (see GGML_METAL_FUSION_GDN_CACHE)
    ggml_metal_buffer_id bid_out = ggml_metal_get_buffer_id(op);
    uint64_t nb_out = 0;
    int n_fuse = 1;

    if (use_fusion) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);

        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_GDN_CACHE) {
            const ggml_tensor * dst_cache = ctx->node(idx + 1)->src[1]; // cache view

            bid_out = ggml_metal_get_buffer_id(dst_cache);
            nb_out  = dst_cache->nb[2]/sizeof(float);
            n_fuse = 2;

            ctx->count_fusions(fusion);

            if (debug_fusion > 1) {
                GGML_LOG_DEBUG("%s: fuse: GATED_DELTA_NET + CPY\n", __func__);
            }
        }
    }

    // replay of pending tokens, see ggml_gated_delta_net_ext
    const ggml_tensor * pk  = op->src[6];
    const ggml_tensor * pv  = op->src[7];
    const ggml_tensor * pgb = op->src[8];
    const ggml_tensor * rep = op->src[9];

    int ida = 0;

    ggml_metal_kargs_gated_delta_net args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne10 =*/ ne10,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.ne13 =*/ ne13,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.ne20 =*/ ne20,
        /*.ne21 =*/ ne21,
        /*.ne22 =*/ ne22,
        /*.ne23 =*/ ne23,
        /*.nb20 =*/ nb20,
        /*.nb21 =*/ nb21,
        /*.nb22 =*/ nb22,
        /*.nb23 =*/ nb23,
        /*.ns02 =*/ (int32_t) (nb02/sizeof(float)),
        /*.ns12 =*/ (int32_t) (nb12/sizeof(float)),
        /*.ns22 =*/ (int32_t) (nb22/sizeof(float)),
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.nb_out =*/ nb_out,
        /*.n_pend =*/ pk  ? ggml_get_op_params_i32(op, 1) : 0,
        /*.keep   =*/ pk  ? ggml_get_op_params_i32(op, 2) : 0,
        /*.nb61   =*/ pk  ? pk->nb[1]  : 0,
        /*.nb62   =*/ pk  ? pk->nb[2]  : 0,
        /*.nb63   =*/ pk  ? pk->nb[3]  : 0,
        /*.nb71   =*/ pv  ? pv->nb[1]  : 0,
        /*.nb72   =*/ pv  ? pv->nb[2]  : 0,
        /*.nb73   =*/ pv  ? pv->nb[3]  : 0,
        /*.nb81   =*/ pgb ? pgb->nb[1] : 0,
        /*.nb82   =*/ pgb ? pgb->nb[2] : 0,
        /*.nb83   =*/ pgb ? pgb->nb[3] : 0,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args),                  ida++); // args
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), ida++); // q
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), ida++); // k
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), ida++); // v
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[3]), ida++); // gate
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[4]), ida++); // beta
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[5]), ida++); // state
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         ida++); // dst (attn)
    ggml_metal_encoder_set_buffer  (enc, bid_out,                              ida++); // state_out
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(pk  ? pk  : op->src[0]), ida++); // pend_k
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(pv  ? pv  : op->src[0]), ida++); // pend_v
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(pgb ? pgb : op->src[0]), ida++); // pend_gb
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(rep ? rep : op->src[0]), ida++); // n_rep

    const int nsg = pipeline.nsg;

    ggml_metal_encoder_dispatch_threadgroups(enc, op->src[2]->ne[0]/nsg, op->src[2]->ne[1], op->src[2]->ne[3], 32, nsg, 1);

    return n_fuse;
}

int ggml_metal_op_solve_tri(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    ggml_metal_kargs_solve_tri args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne10 =*/ ne10,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.ne13 =*/ ne13,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
    };

    auto pipeline = ggml_metal_library_get_pipeline_solve_tri(lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    const int nsg = pipeline.nsg;

    ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, (ne10 + nsg - 1)/nsg, ne02, ne03, 32, nsg, 1);

    return 1;
}

int ggml_metal_op_set(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_src1 = ggml_metal_get_buffer_id(op->src[1]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    const size_t pnb1 = ((const int32_t *) op->op_params)[0];
    const size_t pnb2 = ((const int32_t *) op->op_params)[1];
    const size_t pnb3 = ((const int32_t *) op->op_params)[2];
    const size_t offs = ((const int32_t *) op->op_params)[3];

    const bool inplace = (bool) ((const int32_t *) op->op_params)[4];

    if (!inplace) {
        // run a separate kernel to cpy src->dst
        // not sure how to avoid this
        // TODO: make a simpler cpy_bytes kernel

        //const id<MTLComputePipelineState> pipeline = ctx->pipelines[GGML_METAL_PIPELINE_TYPE_CPY_F32_F32].obj;
        auto pipeline = ggml_metal_library_get_pipeline_cpy(lib, op->src[0]->type, op->type);

        ggml_metal_kargs_cpy args = {
            /*.nk0  =*/ ne00,
            /*.ne00 =*/ ne00,
            /*.ne01 =*/ ne01,
            /*.ne02 =*/ ne02,
            /*.ne03 =*/ ne03,
            /*.nb00 =*/ nb00,
            /*.nb01 =*/ nb01,
            /*.nb02 =*/ nb02,
            /*.nb03 =*/ nb03,
            /*.ne0  =*/ ne0,
            /*.ne1  =*/ ne1,
            /*.ne2  =*/ ne2,
            /*.ne3  =*/ ne3,
            /*.nb0  =*/ nb0,
            /*.nb1  =*/ nb1,
            /*.nb2  =*/ nb2,
            /*.nb3  =*/ nb3,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

        const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne00);

        ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

        ggml_metal_op_concurrency_reset(ctx);
    }

    auto pipeline = ggml_metal_library_get_pipeline_cpy(lib, op->src[1]->type, op->type);

    GGML_ASSERT(ne10 % ggml_blck_size(op->src[1]->type) == 0);

    int64_t nk0 = ne10;
    if (ggml_is_quantized(op->src[1]->type)) {
        nk0 = ne10/16;
    } else if (ggml_is_quantized(op->type)) {
        nk0 = ne10/ggml_blck_size(op->type);
    }

    int nth = std::min<int>(nk0*ne11, 256);

    // when rows are small, we can batch them together in a single threadgroup
    int nrptg = 1;

    // TODO: relax this constraint in the future
    if (ggml_blck_size(op->src[1]->type) == 1 && ggml_blck_size(op->type) == 1) {
        if (nth > nk0) {
            nrptg = (nth + nk0 - 1)/nk0;
            nth   = nk0;

            if (nrptg*nth > 256) {
                nrptg--;
            }
        }
    }

    nth = std::min<int>(nth, nk0);

    ggml_metal_kargs_cpy args = {
        /*.nk0  =*/ nk0,
        /*.ne00 =*/ ne10,
        /*.ne01 =*/ ne11,
        /*.ne02 =*/ ne12,
        /*.ne03 =*/ ne13,
        /*.nb00 =*/ nb10,
        /*.nb01 =*/ nb11,
        /*.nb02 =*/ nb12,
        /*.nb03 =*/ nb13,
        /*.ne0  =*/ ne10,
        /*.ne1  =*/ ne11,
        /*.ne2  =*/ ne12,
        /*.ne3  =*/ ne13,
        /*.nb0  =*/ ggml_element_size(op),
        /*.nb1  =*/ pnb1,
        /*.nb2  =*/ pnb2,
        /*.nb3  =*/ pnb3,
    };

    const int nw0 = nrptg == 1 ? (nk0 + nth - 1)/nth : 1;

    bid_dst.offs += offs;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src1, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

    ggml_metal_encoder_dispatch_threadgroups(enc, nw0*(ne11 + nrptg - 1)/nrptg, ne12, ne13, nth, nrptg, 1);

    return 1;
}

int ggml_metal_op_cpy(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    // Fused ZAYA CCA Depthwise (d_k=2, F16) + Grouped (g_k=2, F16) Temporal Conv1d:
    //   decode (10 non-empty ops): CPY -> CONT -> MUL -> MUL -> ADD -> ADD -> MUL_MAT -> MUL_MAT -> ADD -> ADD
    //   prefill/SF (13 non-empty ops): CPY -> CONT -> MUL -> MUL -> ADD -> ADD -> CONT -> MUL_MAT -> CONT -> MUL_MAT -> ADD -> CONT -> ADD
    if (ctx->use_fusion() && op->op == GGML_OP_CPY && op->src[0]->type == GGML_TYPE_F16 && op->type == GGML_TYPE_F32 &&
        op->src[0]->ne[0] == 2 && op->src[0]->ne[2] == 1 && op->src[0]->ne[3] == 1) {
        auto try_fuse_zaya_cca_dw_grp = [&](bool batched_cont) -> int {
            const int n_ops = batched_cont ? 13 : 10;
            if (idx + n_ops > ctx->n_nodes()) {
                return 0;
            }
            static const ggml_op ops10[10] = {
                GGML_OP_CPY, GGML_OP_CONT, GGML_OP_MUL, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_ADD,
                GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_ADD, GGML_OP_ADD,
            };
            static const ggml_op ops13[13] = {
                GGML_OP_CPY, GGML_OP_CONT, GGML_OP_MUL, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_ADD,
                GGML_OP_CONT, GGML_OP_MUL_MAT, GGML_OP_CONT, GGML_OP_MUL_MAT, GGML_OP_ADD, GGML_OP_CONT, GGML_OP_ADD,
            };
            const ggml_op * exp_ops = batched_cont ? ops13 : ops10;
            const ggml_tensor * cast_dw = ctx->node(idx + 0);
            const int32_t cast_dw_exp_uses = (cast_dw->src[1] == cast_dw) ? 2 : 1;
            for (int p = 0; p < n_ops; ++p) {
                const ggml_tensor * nd = ctx->node(idx + p);
                if (nd->op != exp_ops[p] || (nd->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    return 0;
                }
                if (p < n_ops - 1 && (nd->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
                    return 0;
                }
                if (p == 0) {
                    if (!ctx->node_has_n_uses(idx + 0, cast_dw_exp_uses)) {
                        return 0;
                    }
                } else if (p != 1 && p < n_ops - 1 && !ctx->node_has_n_uses(idx + p, 1)) {
                    return 0;
                }
            }
            if (!ctx->node_has_n_uses(idx + 1, 2)) {
                return 0;
            }
            const ggml_tensor * cont_dw = ctx->node(idx + 1);
            const ggml_tensor * mul0    = ctx->node(idx + 2);
            const ggml_tensor * mul1    = ctx->node(idx + 3);
            const ggml_tensor * add_dw  = ctx->node(idx + 4);
            const ggml_tensor * h_dw    = ctx->node(idx + 5);
            const ggml_tensor * mm0     = ctx->node(idx + (batched_cont ? 7 : 6));
            const ggml_tensor * mm1     = ctx->node(idx + (batched_cont ? 9 : 7));
            const ggml_tensor * add01   = ctx->node(idx + (batched_cont ? 10 : 8));
            ggml_tensor       * dst_n   = ctx->node(idx + n_ops - 1);

            const ggml_tensor * tr_dw = cont_dw->src[0];
            if (!tr_dw || tr_dw->op != GGML_OP_TRANSPOSE || tr_dw->src[0] != cast_dw || ctx->tensor_use_count(tr_dw) != 1) {
                return 0;
            }
            const ggml_tensor * w_dw0 = (mul0->src[0]->op == GGML_OP_VIEW && mul0->src[0]->src[0] == cont_dw) ? mul0->src[0]
                                      : ((mul0->src[1]->op == GGML_OP_VIEW && mul0->src[1]->src[0] == cont_dw) ? mul0->src[1] : nullptr);
            const ggml_tensor * x_dw0 = w_dw0 ? ((mul0->src[0] == w_dw0) ? mul0->src[1] : mul0->src[0]) : nullptr;
            const ggml_tensor * w_dw1 = (mul1->src[0]->op == GGML_OP_VIEW && mul1->src[0]->src[0] == cont_dw) ? mul1->src[0]
                                      : ((mul1->src[1]->op == GGML_OP_VIEW && mul1->src[1]->src[0] == cont_dw) ? mul1->src[1] : nullptr);
            const ggml_tensor * x_dw1 = w_dw1 ? ((mul1->src[0] == w_dw1) ? mul1->src[1] : mul1->src[0]) : nullptr;
            const ggml_tensor * pad_in = (x_dw0 && x_dw0->op == GGML_OP_VIEW) ? x_dw0->src[0] : nullptr;
            const ggml_tensor * w_dw   = cast_dw->src[0];
            const ggml_tensor * dw_bias = (h_dw->src[0] == add_dw) ? h_dw->src[1] : ((h_dw->src[1] == add_dw) ? h_dw->src[0] : nullptr);

            const ggml_tensor * sl0 = nullptr;
            const ggml_tensor * sl1 = nullptr;
            const ggml_tensor * hout = nullptr;
            if (batched_cont) {
                const ggml_tensor * c0 = ctx->node(idx + 6);
                const ggml_tensor * c1 = ctx->node(idx + 8);
                const ggml_tensor * co = ctx->node(idx + 11);
                if (mm0->src[1] != c0 || mm1->src[1] != c1) { return 0; }
                const ggml_tensor * p0 = c0->src[0];
                const ggml_tensor * p1 = c1->src[0];
                const ggml_tensor * po = co->src[0];
                if (!p0 || p0->op != GGML_OP_PERMUTE || !p1 || p1->op != GGML_OP_PERMUTE || !po || po->op != GGML_OP_PERMUTE || po->src[0] != add01) {
                    return 0;
                }
                sl0 = p0->src[0];
                sl1 = p1->src[0];
                hout = (dst_n->src[0]->op == GGML_OP_RESHAPE && dst_n->src[0]->src[0] == co) ? dst_n->src[0]
                     : ((dst_n->src[1]->op == GGML_OP_RESHAPE && dst_n->src[1]->src[0] == co) ? dst_n->src[1] : nullptr);
            } else {
                const ggml_tensor * r0 = mm0->src[1];
                const ggml_tensor * r1 = mm1->src[1];
                if (!r0 || r0->op != GGML_OP_RESHAPE || !r1 || r1->op != GGML_OP_RESHAPE) { return 0; }
                sl0 = r0->src[0];
                sl1 = r1->src[0];
                hout = (dst_n->src[0]->op == GGML_OP_RESHAPE && dst_n->src[0]->src[0] == add01) ? dst_n->src[0]
                     : ((dst_n->src[1]->op == GGML_OP_RESHAPE && dst_n->src[1]->src[0] == add01) ? dst_n->src[1] : nullptr);
            }
            const ggml_tensor * hd4 = (sl0 && sl0->op == GGML_OP_VIEW) ? sl0->src[0] : nullptr;
            const ggml_tensor * w0  = mm0->src[0];
            const ggml_tensor * w1  = mm1->src[0];
            const ggml_tensor * w_grp = (w0 && w0->op == GGML_OP_VIEW) ? w0->src[0] : nullptr;
            const ggml_tensor * grp_bias = hout ? ((dst_n->src[0] == hout) ? dst_n->src[1] : ((dst_n->src[1] == hout) ? dst_n->src[0] : nullptr)) : nullptr;

            const bool ok =
                pad_in && w_dw && w_grp && hd4 && sl0 && sl1 && hout &&
                hd4->op == GGML_OP_RESHAPE && hd4->src[0] == h_dw && ctx->tensor_use_count(hd4) == 2 &&
                sl1->op == GGML_OP_VIEW && sl1->src[0] == hd4 &&
                x_dw1 && x_dw1->op == GGML_OP_VIEW && x_dw1->src[0] == pad_in &&
                x_dw0->view_offs == 0 && x_dw1->view_offs == pad_in->nb[1] &&
                w_dw0->view_offs == 0 && w_dw1->view_offs == cont_dw->nb[1] &&
                ((add_dw->src[0] == mul0 && add_dw->src[1] == mul1) || (add_dw->src[1] == mul0 && add_dw->src[0] == mul1)) &&
                w1 && w1->op == GGML_OP_VIEW && w1->src[0] == w_grp &&
                ((add01->src[0] == mm0 && add01->src[1] == mm1) || (add01->src[1] == mm0 && add01->src[0] == mm1)) &&
                pad_in->type == GGML_TYPE_F32 && ggml_is_contiguous(pad_in) && pad_in->ne[3] == 1 &&
                w_dw->type == GGML_TYPE_F16 && ggml_is_contiguous(w_dw) &&
                w_dw->ne[0] == 2 && w_dw->ne[1] == pad_in->ne[0] && w_dw->ne[2] == 1 &&
                w_grp->type == GGML_TYPE_F16 && ggml_is_contiguous(w_grp) &&
                w_grp->ne[0] == w_grp->ne[1] && (w_grp->ne[0] == 128 || w_grp->ne[0] == 64) &&
                w_grp->ne[3] == 2 &&
                w0->view_offs == 0 && w1->view_offs == w_grp->nb[3] &&
                sl0->view_offs == 0 && sl1->view_offs == hd4->nb[2] &&
                hd4->ne[0] == w_grp->ne[0] && hd4->ne[1] == w_grp->ne[2] &&
                sl0->ne[2] == pad_in->ne[1] - 2 && sl1->ne[2] == sl0->ne[2] &&
                dst_n->type == GGML_TYPE_F32 && ggml_is_contiguous(dst_n) &&
                dst_n->ne[0] == pad_in->ne[0] && dst_n->ne[1] == sl0->ne[2] * pad_in->ne[2] &&
                (!dw_bias  || (dw_bias->type  == GGML_TYPE_F32 && ggml_is_contiguous(dw_bias)  && dw_bias->ne[0]  == pad_in->ne[0] && dw_bias->ne[1]  == 1)) &&
                (!grp_bias || (grp_bias->type == GGML_TYPE_F32 && ggml_is_contiguous(grp_bias) && grp_bias->ne[0] == dst_n->ne[0]  && grp_bias->ne[1] == 1)) &&
                ((ggml_metal_get_buffer_id(w_dw).offs  & 3u) == 0u) &&
                ((ggml_metal_get_buffer_id(w_grp).offs & 7u) == 0u) &&
                ((w_grp->nb[1] & 7u) == 0u) && ((w_grp->nb[2] & 7u) == 0u) && ((w_grp->nb[3] & 7u) == 0u) &&
                !ggml_metal_tensors_overlap(dst_n, pad_in);
            if (!ok) {
                return 0;
            }
            for (int j = 1; j < n_ops; ++j) {
                if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + j))) {
                    ggml_metal_op_concurrency_reset(ctx);
                    break;
                }
            }
            const int64_t hd        = w_grp->ne[0];
            const int64_t n_grp     = w_grp->ne[2];
            const int64_t slice_tok = sl0->ne[2];
            const int64_t n_total   = slice_tok * pad_in->ne[2];
            ggml_metal_kargs_zaya_cca_conv_dw_grp cargs = {
                (int32_t) n_grp,
                (int32_t) pad_in->ne[1],
                (int32_t) slice_tok,
                dw_bias  ? 1 : 0,
                grp_bias ? 1 : 0,
                0,
                (uint64_t) w_grp->nb[1],
                (uint64_t) w_grp->nb[2],
                (uint64_t) w_grp->nb[3],
            };
            const ggml_metal_buffer_id bid_pad = ggml_metal_get_buffer_id(pad_in);
            const ggml_metal_buffer_id bid_wdw = ggml_metal_get_buffer_id(w_dw);
            const ggml_metal_buffer_id bid_dwb = dw_bias  ? ggml_metal_get_buffer_id(dw_bias)  : bid_pad;
            const ggml_metal_buffer_id bid_wgr = ggml_metal_get_buffer_id(w_grp);
            const ggml_metal_buffer_id bid_grb = grp_bias ? ggml_metal_get_buffer_id(grp_bias) : bid_pad;
            const ggml_metal_buffer_id bid_out = ggml_metal_get_buffer_id(dst_n);

            auto pipeline = ggml_metal_library_get_pipeline_named(lib,
                hd == 128 ? "kernel_zaya_cca_conv_dw_grp_f16_k2_hd128"
                          : "kernel_zaya_cca_conv_dw_grp_f16_k2_hd64");
            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &cargs, sizeof(cargs), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_pad, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_wdw, 2);
            ggml_metal_encoder_set_buffer  (enc, bid_dwb, 3);
            ggml_metal_encoder_set_buffer  (enc, bid_wgr, 4);
            ggml_metal_encoder_set_buffer  (enc, bid_grb, 5);
            ggml_metal_encoder_set_buffer  (enc, bid_out, 6);
            ggml_metal_encoder_dispatch_threadgroups(enc, (int) n_grp, (int) n_total, 1, (int) hd, 1, 1);
            return n_ops;
        };
        if (const int nf = try_fuse_zaya_cca_dw_grp(false); nf > 0) {
            return nf;
        }
        if (const int nf = try_fuse_zaya_cca_dw_grp(true); nf > 0) {
            return nf;
        }
    }

    // Fast 128-bit coalesced float4 copy for contiguous F32 -> F32 buffers (e.g. GDN state CPY)
    if (op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op)) {
        const int64_t n = ggml_nelements(op);
        if (n >= 1024 && (n & 3) == 0) {
            const ggml_metal_buffer_id bid_s = ggml_metal_get_buffer_id(op->src[0]);
            const ggml_metal_buffer_id bid_d = ggml_metal_get_buffer_id(op);
            if ((bid_s.offs & 15u) == 0u && (bid_d.offs & 15u) == 0u) {
                int64_t n4 = n >> 2;
                auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_cpy_f32_f32_flat4");
                ggml_metal_encoder_set_pipeline(enc, pipeline);
                ggml_metal_encoder_set_bytes   (enc, &n4, sizeof(n4), 0);
                ggml_metal_encoder_set_buffer  (enc, bid_s, 1);
                ggml_metal_encoder_set_buffer  (enc, bid_d, 2);
                ggml_metal_encoder_dispatch_threadgroups(enc, (int) ((n4 + 255) / 256), 1, 1, 256, 1, 1);
                return 1;
            }
        }
    }

    // Coalesced 32x32 shared-memory tiled F32 transpose for CONT(transpose/permute) when dim 1 or dim 2 is contiguous in src0
    if (op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(op) &&
        ne00 == ne0 && ne01 == ne1 && ne02 == ne2 && ne03 == ne3 &&
        nb00 > sizeof(float) && (nb00 & 3u) == 0u && (nb01 & 3u) == 0u && (nb02 & 3u) == 0u && (nb03 & 3u) == 0u) {
        const bool c1 = (nb01 == sizeof(float)) && (ne00 >= 16) && (ne01 >= 16) && ((int64_t) ne02 * ne03 <= 65535);
        const bool c2 = !c1 && (nb02 == sizeof(float)) && (ne00 >= 16) && (ne02 >= 8) && ((int64_t) ne01 * ne03 <= 65535);
        if (c1 || c2) {
            ggml_metal_kargs_transpose_tile targs = c1 ? ggml_metal_kargs_transpose_tile{
                ne00, ne01, ne02, ne03,
                nb00 / sizeof(float), nb02 / sizeof(float), nb03 / sizeof(float),
                nb1  / sizeof(float), nb2  / sizeof(float), nb3  / sizeof(float),
            } : ggml_metal_kargs_transpose_tile{
                ne00, ne02, ne01, ne03,
                nb00 / sizeof(float), nb01 / sizeof(float), nb03 / sizeof(float),
                nb2  / sizeof(float), nb1  / sizeof(float), nb3  / sizeof(float),
            };
            auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_cpy_f32_transpose_tile");
            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &targs, sizeof(targs), 0);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);
            ggml_metal_encoder_dispatch_threadgroups(
                enc, (targs.N0 + 31) / 32, (targs.NC + 31) / 32, targs.NA * targs.NB, 32, 8, 1);
            return 1;
        }
    }

    auto pipeline = ggml_metal_library_get_pipeline_cpy(lib, op->src[0]->type, op->type);

    GGML_ASSERT(ne00 % ggml_blck_size(op->src[0]->type) == 0);

    int64_t nk0 = ne00;
    if (ggml_is_quantized(op->src[0]->type)) {
        nk0 = ne00/16;
    } else if (ggml_is_quantized(op->type)) {
        nk0 = ne00/ggml_blck_size(op->type);
    }

    const int max_nth = ggml_metal_pipeline_max_theads_per_threadgroup(pipeline);
    int nth = std::min<int>(nk0*ne01, std::min<int>(256, max_nth));

    // when rows are small, batch multiple rows into a single threadgroup (avoids launching 8192x 3-thread TGs)
    int nrptg = 1;

    if (ggml_blck_size(op->src[0]->type) == 1 && ggml_blck_size(op->type) == 1) {
        const int target_nth = std::min<int>(256, max_nth);
        if (target_nth > nk0 && nk0 > 0) {
            nrptg = std::min<int>(target_nth / (int) nk0, (int) std::max<int64_t>(1, ne01));
            nth   = (int) nk0;
        }
    }

    nth = std::min<int>(nth, (int) nk0);

    ggml_metal_kargs_cpy args = {
        /*.nk0  =*/ nk0,
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
    };

    const int nw0 = nrptg == 1 ? (nk0 + nth - 1)/nth : 1;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, nw0*(ne01 + nrptg - 1)/nrptg, ne02, ne03, nth, nrptg, 1);

    return 1;
}

int ggml_metal_op_pool_1d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t * opts = op->op_params;
    ggml_op_pool op_pool = (ggml_op_pool) opts[0];

    const int32_t k0 = opts[1];
    const int32_t s0 = opts[2];
    const int32_t p0 = opts[3];

    const int64_t IW = op->src[0]->ne[0];
    const int64_t OW = op->ne[0];

    const int64_t np = ggml_nelements(op);

    ggml_metal_kargs_pool_1d args_pool_1d = {
        /* .k0 = */  k0,
        /* .s0 = */  s0,
        /* .p0 = */  p0,
        /* .IW = */  IW,
        /* .OW = */  OW,
        /* .np = */  np
    };

    auto pipeline = ggml_metal_library_get_pipeline_pool_1d(lib, op, op_pool);

    const int nth = std::min(256, std::max(1, k0));
    const int ntg = (int) np;

    const size_t smem = op_pool == GGML_OP_POOL_AVG ?
        2*32*sizeof(float) :
        32*sizeof(float);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args_pool_1d, sizeof(args_pool_1d),  0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ntg, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_fwht(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    ggml_tensor * src1 = op->src[1];

    const int64_t n = src1->ne[0];
    const int64_t nrows = ggml_nrows(src1);

    ggml_metal_kargs_fwht args = {
        /*.nrows = */ (int32_t) nrows,
    };

    auto pipeline = ggml_metal_library_get_pipeline_fwht(lib, n, src1->type);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(src1), 1);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 2);

    const int th_max = ggml_metal_pipeline_max_theads_per_threadgroup(pipeline);
    const int simd_size = 32;

    if (n >= GGML_METAL_FWHT_TG_MIN_N) {
        GGML_ASSERT(th_max >= GGML_METAL_FWHT_TG_NT);
        ggml_metal_encoder_dispatch_threadgroups(enc, nrows, 1, 1, GGML_METAL_FWHT_TG_NT, 1, 1);

        return 1;
    }

    int sg_per_tg = 2;
    sg_per_tg = std::min(sg_per_tg, th_max/simd_size);
    sg_per_tg = std::max(sg_per_tg, 1);

    const int64_t n_tg = (nrows + sg_per_tg - 1) / sg_per_tg;
    ggml_metal_encoder_dispatch_threadgroups(enc, n_tg, 1, 1, 32*sg_per_tg, 1, 1);

    return 1;
}

int ggml_metal_op_pool_2d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t * opts = op->op_params;
    ggml_op_pool op_pool = (ggml_op_pool) opts[0];

    const int32_t k0 = opts[1];
    const int32_t k1 = opts[2];
    const int32_t s0 = opts[3];
    const int32_t s1 = opts[4];
    const int32_t p0 = opts[5];
    const int32_t p1 = opts[6];

    const int64_t IH = op->src[0]->ne[1];
    const int64_t IW = op->src[0]->ne[0];

    const int64_t N  = op->ne[3];
    const int64_t OC = op->ne[2];
    const int64_t OH = op->ne[1];
    const int64_t OW = op->ne[0];

    const int64_t np = N * OC * OH * OW;

    ggml_metal_kargs_pool_2d args_pool_2d = {
        /* .k0 = */ k0,
        /* .k1 = */ k1,
        /* .s0 = */ s0,
        /* .s1 = */ s1,
        /* .p0 = */ p0,
        /* .p1 = */ p1,
        /* .IH = */ IH,
        /* .IW = */ IW,
        /* .OH = */ OH,
        /* .OW = */ OW,
        /* .np = */ np
    };

    auto pipeline = ggml_metal_library_get_pipeline_pool_2d(lib, op, op_pool);

    const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), (int) np);
    const int ntg = (np + nth - 1) / nth;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args_pool_2d, sizeof(args_pool_2d), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ntg, 1, 1, nth, 1, 1);

    return 1;
}

static bool ggml_metal_nax_f16_supports_type(ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}

bool ggml_metal_op_mul_mat_use_f16_cast(const struct ggml_tensor * op) {
    if (!op || op->op != GGML_OP_MUL_MAT || !op->src[0] || !op->src[1]) {
        return false;
    }
    if (ggml_get_src_scale(op, 0) != nullptr) {
        return false;
    }
    if (ggml_prec_get_src(op, 1) == GGML_PREC_F32 || ggml_prec_get_src(op, 1) == GGML_PREC_BF16) {
        return false;
    }
    if (op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
        ggml_mul_mat_get_exact(op)) {
        return false;
    }
    if (op->src[1]->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_metal_nax_f16_supports_type(op->src[0]->type)) {
        return false;
    }
    if (ggml_is_transposed(op->src[0]) || ggml_is_transposed(op->src[1])) {
        return false;
    }
    if (op->src[1]->nb[0] != sizeof(float) || (op->src[1]->nb[1] % 16) != 0) {
        return false;
    }
    const int64_t ne00 = op->src[0]->ne[0];
    const int64_t ne11 = op->src[1]->ne[1];
    if (ne11 < 64 || ne00 < 64 || (ne00 % 64) != 0) {
        return false;
    }
    const int64_t ne11_pad = GGML_PAD(ne11, 128);
    const uint64_t bytes = (uint64_t) ne00 * (uint64_t) ne11_pad * (uint64_t) op->src[1]->ne[2] * (uint64_t) op->src[1]->ne[3] * sizeof(ggml_fp16_t);
    return bytes <= (256ull * 1024ull * 1024ull);
}

size_t ggml_metal_op_mul_mat_extra_tmp(const struct ggml_tensor * op) {
    if (!ggml_metal_op_mul_mat_use_f16_cast(op)) {
        return 0;
    }
    const int64_t ne00 = op->src[0]->ne[0];
    const int64_t ne11_pad = GGML_PAD(op->src[1]->ne[1], 128);
    const size_t bytes = (size_t) ne00 * (size_t) ne11_pad * (size_t) op->src[1]->ne[2] * (size_t) op->src[1]->ne[3] * sizeof(ggml_fp16_t);
    return (bytes + 31u) & ~(size_t)31u;
}

static size_t ggml_metal_op_glu_f16_bytes(const struct ggml_tensor * op) {
    if (!op || op->op != GGML_OP_GLU || ggml_get_glu_op(op) != GGML_GLU_OP_SWIGLU ||
        op->src[1] == nullptr || op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op)) {
        return 0;
    }
    if (op->ne[2] != 1 || op->ne[3] != 1 || op->ne[1] < 64 || op->ne[0] < 64 || (op->ne[0] % 64) != 0) {
        return 0;
    }
    const int64_t ne1_pad = GGML_PAD(op->ne[1], 128);
    const uint64_t bytes = (uint64_t) op->ne[0] * (uint64_t) ne1_pad * sizeof(ggml_fp16_t);
    if (bytes > (256ull * 1024ull * 1024ull)) {
        return 0;
    }
    return ((size_t) bytes + 31u) & ~(size_t)31u;
}

// the number of nodes from idx on that the fusion table fuses as pattern id into one dispatch, 1 if it fuses none
static int ggml_metal_op_try_fusion(ggml_metal_op_t ctx, int idx, ggml_metal_fusion_id id) {
    if (!ctx->use_fusion()) {
        return 1;
    }

    int n = 1;
    const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
    if (fusion == nullptr || ggml_metal_fusion_get_id(fusion) != id) {
        return 1;
    }

    ctx->count_fusions(fusion);

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: %s to %s, %d nodes\n", __func__, ggml_op_name(ctx->node(idx)->op), ggml_op_name(ctx->node(idx + n - 1)->op), n);
    }

    return n;
}

static int ggml_metal_op_mul_mat_mma(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);

    // the MMA store adds the residual when the table fuses the ADD after this mat-mul
    const int  n_fuse   = ggml_metal_op_try_fusion(ctx, idx, GGML_METAL_FUSION_MUL_MAT_ADD);
    const bool fuse_add = n_fuse > 1;

    const ggml_tensor * dst = op;
    const ggml_tensor * res = dst;

    if (fuse_add) {
        dst = ctx->node(idx + n_fuse - 1);
        // the residual is the other operand of the ADD, by identity: it can itself be a MUL_MAT output
        res = dst->src[0] == op ? dst->src[1] : dst->src[0];
    }

    auto pipeline = ggml_metal_library_get_pipeline_mul_mv_mma_auto(lib, op, fuse_add);

    ggml_metal_kargs_mul_mv_ext args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne10  =*/ ne10,
        /*.ne11  =*/ ne11,
        /*.ne12  =*/ ne12,
        /*.nb10  =*/ nb10,
        /*.nb11  =*/ nb11,
        /*.nb12  =*/ nb12,
        /*.nb13  =*/ nb13,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.r2    =*/ (int16_t) (ne12/ne02),
        /*.r3    =*/ (int16_t) (ne13/ne03),
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(dst),        3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(res),        4);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);

    const int rows0 = pipeline.nr0;
    const int rows1 = pipeline.nr1;

    ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + rows0 - 1)/rows0, (ne11 + rows1 - 1)/rows1, ne12*ne13, 32, pipeline.nsg, 1);

    return n_fuse;
}

// the generic mat-vec kernel, or its 2-row Q4_0 variant if nc
static int ggml_metal_op_mul_mat_mv(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);

    const int16_t r2 = ne12/ne02;
    const int16_t r3 = ne13/ne03;

    auto pipeline = ggml_metal_library_get_pipeline_mul_mv(lib, op);

    const int nr0 = pipeline.nr0;
    const int nr1 = pipeline.nr1;
    const int nsg = pipeline.nsg;

    const size_t smem = pipeline.smem;

    ggml_metal_kargs_mul_mv args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne10 =*/ ne10,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.nr0  =*/ nr0,
        /*.r2   =*/ r2,
        /*.r3   =*/ r3,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    if (op->src[0]->type == GGML_TYPE_F32 ||
        op->src[0]->type == GGML_TYPE_F16 ||
        op->src[0]->type == GGML_TYPE_BF16 ||
        op->src[0]->type == GGML_TYPE_Q8_0 ||
        op->src[0]->type == GGML_TYPE_F8_E4M3) {
        ggml_metal_encoder_dispatch_threadgroups(enc, ((ne01 + nr0 - 1)/(nr0)), ((ne11 + nr1 - 1)/nr1), ne12*ne13, 32, nsg, 1);
    } else {
        ggml_metal_encoder_dispatch_threadgroups(enc, ((ne01 + nr0*nsg - 1)/(nr0*nsg)), ((ne11 + nr1 - 1)/nr1), ne12*ne13, 32, nsg, 1);
    }

    return 1;
}

// apply the weight scale of a MUL_MAT or MUL_MAT_ID built by ggml_mul_mat_ext / ggml_mul_mat_id_ext
// the matmul kernels write the unscaled result, so this pass runs after them with a barrier
static void ggml_metal_op_mul_mat_scale(ggml_metal_op_t ctx, const ggml_tensor * op) {
    const ggml_tensor * scale = ggml_get_src_scale(op, 0);
    if (scale == nullptr) {
        return;
    }

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type    == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous_rows(op));

    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * ids  = op->op == GGML_OP_MUL_MAT_ID ? op->src[2] : nullptr;

    const bool has_ids            = ids != nullptr;
    const bool per_channel_expert = has_ids && scale->ne[0] == op->ne[0] && scale->ne[1] == src0->ne[2];
    const bool per_expert         = has_ids && (ggml_nelements(scale) == src0->ne[2] || per_channel_expert);
    const bool per_channel        = per_expert ? per_channel_expert : scale->ne[0] == op->ne[0] && ggml_nelements(scale) > 1;

    ggml_metal_kargs_mul_mat_scale args = {
        /*.ne0     =*/ op->ne[0],
        /*.ne2     =*/ op->ne[2],
        /*.nb1     =*/ op->nb[1],
        /*.nb2     =*/ op->nb[2],
        /*.nb3     =*/ op->nb[3],
        /*.s_nb0   =*/ per_channel ? scale->nb[0] : 0,
        /*.s_nb1   =*/ per_expert ? (per_channel_expert ? scale->nb[1] : scale->nb[0]) : 0,
        /*.ids_nb0 =*/ has_ids ? ids->nb[0] : 0,
        /*.ids_nb1 =*/ has_ids ? ids->nb[1] : 0,
        /*.use_ids =*/ per_expert,
        /*.has_ids =*/ has_ids,
    };

    ggml_metal_op_concurrency_reset(ctx);

    auto pipeline = ggml_metal_library_get_pipeline_mul_mat_scale(lib);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(scale),                 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(has_ids ? ids : scale), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),                    3);

    const int nth = std::min<int64_t>(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), op->ne[0]);

    ggml_metal_encoder_dispatch_threadgroups(enc, op->ne[1], op->ne[2]*op->ne[3], 1, nth, 1, 1);
}

static int ggml_metal_op_mul_mat_impl(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx->dev);

    if (ggml_metal_op_mul_mat_use_fwht(op, props_dev->max_theadgroup_memory_size)) {
        return ggml_metal_op_fwht(ctx, idx);
    }

    if ((op->src[0]->type == GGML_TYPE_PQ4_1 || op->src[0]->type == GGML_TYPE_PQ4_2) &&
        ggml_metal_kiln_apple_supports_mul_mat(ctx->dev, op)) {
        if (op->src[0]->type == GGML_TYPE_PQ4_1) {
            // PQ4_1 writes into a device-shared FWHT scratch buffer; serialize against
            // concurrent dispatches on MTLDispatchTypeConcurrent encoders.
            ggml_metal_op_concurrency_reset(ctx);
            if (!ctx->mem_ranges) {
                ggml_metal_encoder_memory_barrier(enc);
            }
        }
        if (ggml_metal_kiln_apple_mul_mat(ctx->dev, enc, op,
                                          ggml_metal_get_buffer_id(op->src[0]),
                                          ggml_metal_get_buffer_id(op->src[1]),
                                          ggml_metal_get_buffer_id(op))) {
            if (op->src[0]->type == GGML_TYPE_PQ4_1) {
                ggml_metal_op_concurrency_reset(ctx);
                if (!ctx->mem_ranges) {
                    ggml_metal_encoder_memory_barrier(enc);
                }
            }
            return 1;
        }
    }

    if (props_dev->has_simdgroup_mm && ggml_metal_op_mul_mat_use_mma(op)) {
        return ggml_metal_op_mul_mat_mma(ctx, idx);
    }

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(ne00 == ne10);

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    const int16_t r2 = ne12/ne02;
    const int16_t r3 = ne13/ne03;

    // find the break-even point where the matrix-matrix kernel becomes more efficient compared
    // to the matrix-vector kernel
    const int ne11_mm_min_exact = 8;

    const bool is_exact = ggml_mul_mat_get_exact(op);
    // Only F32 x F32 loses operand precision when cast to FP16; quantized, F16, and BF16
    // Metal mul_mm / NAX / mul_mv_ext / fused-decode kernels already accumulate in full FP32.
    const bool is_exact_f32 =
        is_exact && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
    const bool is_prec_f32 =
        op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
        ggml_prec_get_src(op, 1) == GGML_PREC_F32;

    // Fused ZAYA Wo projection + 5-op affine residual blend (Q8_0 or F16, n_tok in 1..8):
    //   6-node: MUL_MAT(wo, x) -> ADD(mm, hb) -> MUL(a1, hs) -> ADD(res, rb) -> MUL(a2, rs) -> ADD(m1, m2)
    //   5-node: MUL_MAT(wo, x) -> MUL(mm, hs) -> ADD(res, rb) -> MUL(a2, rs) -> ADD(m1, m2)
    if (ctx->use_fusion() && ggml_get_src_scale(op, 0) == nullptr &&
        (op->src[0]->type == GGML_TYPE_Q8_0 || op->src[0]->type == GGML_TYPE_F16) &&
        op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
        ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 &&
        ne11 >= 1 && ne11 <= 8 && ne00 > 0 && ne00 <= 4096 && (ne00 % 32) == 0 && ne01 > 0 &&
        ggml_is_contiguous_rows(op->src[0]) && ggml_is_contiguous(op->src[1])) {
        const ggml_tensor * wo = op->src[0];
        const ggml_tensor * x0 = op->src[1];
        const ggml_metal_buffer_id bid_wo = ggml_metal_get_buffer_id(wo);
        const ggml_metal_buffer_id bid_x0 = ggml_metal_get_buffer_id(x0);
        const bool is_f16 = (wo->type == GGML_TYPE_F16);
        const bool wo_align_ok = ((bid_x0.offs & 15u) == 0u) && (!is_f16 || (((bid_wo.offs & 7u) == 0u) && ((wo->nb[1] & 7u) == 0u)));
        if (wo_align_ok && idx + 5 <= ctx->n_nodes()) {
            auto try_zaya_wo_res = [&](bool with_hb) -> int {
                const int n_ops = with_hb ? 6 : 5;
                if (idx + n_ops > ctx->n_nodes()) {
                    return 0;
                }
                static const ggml_op ops6w[6] = {
                    GGML_OP_MUL_MAT, GGML_OP_ADD, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_MUL, GGML_OP_ADD,
                };
                static const ggml_op ops5w[5] = {
                    GGML_OP_MUL_MAT, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_MUL, GGML_OP_ADD,
                };
                if (!ctx->can_fuse_subgraph(idx, with_hb ? ops6w : ops5w, n_ops)) {
                    return 0;
                }
                const ggml_tensor * mm  = ctx->node(idx + 0);
                const ggml_tensor * a1  = with_hb ? ctx->node(idx + 1) : nullptr;
                const ggml_tensor * m1  = ctx->node(idx + (with_hb ? 2 : 1));
                const ggml_tensor * a2  = ctx->node(idx + (with_hb ? 3 : 2));
                const ggml_tensor * m2  = ctx->node(idx + (with_hb ? 4 : 3));
                ggml_tensor       * out = ctx->node(idx + (with_hb ? 5 : 4));
                if (out->type != GGML_TYPE_F32 || !ggml_is_contiguous(out) ||
                    out->ne[0] != ne01 || out->ne[1] != ne11 || out->ne[2] != 1 || out->ne[3] != 1 ||
                    !((out->src[0] == m1 && out->src[1] == m2) || (out->src[1] == m1 && out->src[0] == m2))) {
                    return 0;
                }
                auto is_vec_param = [&](const ggml_tensor * t) {
                    return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
                           (t->ne[0] == out->ne[0] || t->ne[0] == 1) &&
                           t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1;
                };
                auto is_main_act = [&](const ggml_tensor * t) {
                    return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
                           ggml_are_same_shape(t, out);
                };
                const ggml_tensor * hb = nullptr;
                const ggml_tensor * hs = nullptr;
                if (with_hb) {
                    hb = (a1->src[0] == mm) ? a1->src[1] : (a1->src[1] == mm ? a1->src[0] : nullptr);
                    hs = (m1->src[0] == a1) ? m1->src[1] : (m1->src[1] == a1 ? m1->src[0] : nullptr);
                    if (!hb || !is_vec_param(hb)) {
                        return 0;
                    }
                } else {
                    hs = (m1->src[0] == mm) ? m1->src[1] : (m1->src[1] == mm ? m1->src[0] : nullptr);
                }
                const ggml_tensor * r  = is_main_act(a2->src[0]) ? a2->src[0]
                                       : (is_main_act(a2->src[1]) ? a2->src[1] : nullptr);
                const ggml_tensor * rb = (r == a2->src[0]) ? a2->src[1] : a2->src[0];
                const ggml_tensor * rs = (m2->src[0] == a2) ? m2->src[1]
                                       : (m2->src[1] == a2 ? m2->src[0] : nullptr);
                if (!r || !is_vec_param(hs) || !is_vec_param(rb) || !is_vec_param(rs)) {
                    return 0;
                }
                if (ggml_metal_tensors_overlap(out, x0) ||
                    (!ggml_metal_tensors_same_addr(out, r) && ggml_metal_tensors_overlap(out, r)) ||
                    (hb && ggml_metal_tensors_overlap(out, hb)) ||
                    ggml_metal_tensors_overlap(out, hs) ||
                    ggml_metal_tensors_overlap(out, rb) ||
                    ggml_metal_tensors_overlap(out, rs)) {
                    return 0;
                }
                for (int j = 1; j < n_ops; ++j) {
                    if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + j))) {
                        ggml_metal_op_concurrency_reset(ctx);
                        break;
                    }
                }
                ggml_metal_kargs_zaya_wo_res wargs = {
                    ne00, ne01,
                    with_hb ? 1 : 0,
                    (hb && hb->ne[0] > 1) ? 1 : 0,
                    hs->ne[0] > 1 ? 1 : 0,
                    rb->ne[0] > 1 ? 1 : 0,
                    rs->ne[0] > 1 ? 1 : 0,
                    0,
                    (uint64_t) wo->nb[1],
                };
                auto pipeline = ggml_metal_library_get_pipeline_named(lib,
                    is_f16 ? "kernel_zaya_wo_res_f16" : "kernel_zaya_wo_res_q8_0");
                ggml_metal_encoder_set_pipeline(enc, pipeline);
                ggml_metal_encoder_set_bytes   (enc, &wargs, sizeof(wargs), 0);
                ggml_metal_encoder_set_buffer  (enc, bid_wo, 1);
                ggml_metal_encoder_set_buffer  (enc, bid_x0, 2);
                ggml_metal_encoder_set_buffer  (enc, hb ? ggml_metal_get_buffer_id(hb) : ggml_metal_get_buffer_id(hs), 3);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(hs),  4);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(r),   5);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(rb),  6);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(rs),  7);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(out), 8);
                ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + 7) / 8, ne11, 1, 128, 1, 1);
                return n_ops;
            };
            int nf = try_zaya_wo_res(true);
            if (nf == 0) {
                nf = try_zaya_wo_res(false);
            }
            if (nf > 0) {
                return nf;
            }
        }
    }

    // Fused ZAYA Router Down Projection (decode / small-batch, nt in 1..8):
    //   MUL_MAT(f32[d_in, d_out], x) + ADD(bias) [+ MUL(prev_h, eda_scale) + ADD]
    if (ctx->use_fusion() && ggml_get_src_scale(op, 0) == nullptr &&
        op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
        ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 &&
        ne11 >= 1 && ne11 <= 8 && ne00 > 0 && ne00 <= 4096 && (ne00 % 4 == 0) && ne01 > 0 &&
        ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op) &&
        idx + 1 < ctx->n_nodes() && ctx->tensor_use_count(op) == 1 && (op->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
        const ggml_tensor * w0 = op->src[0];
        const ggml_tensor * x0 = op->src[1];
        ggml_tensor * n_add1 = ctx->node(idx + 1);
        if (n_add1->op == GGML_OP_ADD && n_add1->type == GGML_TYPE_F32 &&
            ggml_are_same_shape(n_add1, op) && ggml_is_contiguous(n_add1)) {
            const ggml_tensor * bias = (n_add1->src[0] == op) ? n_add1->src[1]
                                     : (n_add1->src[1] == op ? n_add1->src[0] : nullptr);
            if (bias != nullptr && bias->type == GGML_TYPE_F32 && ggml_is_contiguous(bias) &&
                bias->ne[0] == ne01 && bias->ne[1] == 1 && bias->ne[2] == 1 && bias->ne[3] == 1) {
                int n_fuse = 2;
                ggml_tensor * out = n_add1;
                const ggml_tensor * prev_h    = nullptr;
                const ggml_tensor * eda_scale = nullptr;

                if (idx + 3 < ctx->n_nodes() &&
                    ctx->tensor_use_count(n_add1) == 1 && (n_add1->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                    const ggml_tensor * n_mul  = ctx->node(idx + 2);
                    ggml_tensor       * n_add2 = ctx->node(idx + 3);
                    if (n_mul->op == GGML_OP_MUL && n_add2->op == GGML_OP_ADD &&
                        ctx->tensor_use_count(n_mul) == 1 && (n_mul->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                        n_add2->type == GGML_TYPE_F32 && ggml_are_same_shape(n_add2, op) && ggml_is_contiguous(n_add2) &&
                        ((n_add2->src[0] == n_add1 && n_add2->src[1] == n_mul) ||
                         (n_add2->src[1] == n_add1 && n_add2->src[0] == n_mul))) {
                        auto is_act = [&](const ggml_tensor * t) {
                            return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_are_same_shape(t, op);
                        };
                        auto is_eda = [&](const ggml_tensor * t) {
                            return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
                                   (t->ne[0] == 1 || t->ne[0] == ne01) && t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1;
                        };
                        const ggml_tensor * ph = is_act(n_mul->src[0]) ? n_mul->src[0]
                                               : (is_act(n_mul->src[1]) ? n_mul->src[1] : nullptr);
                        const ggml_tensor * es = (ph == n_mul->src[0]) ? n_mul->src[1] : n_mul->src[0];
                        if (ph != nullptr && is_eda(es)) {
                            prev_h    = ph;
                            eda_scale = es;
                            out       = n_add2;
                            n_fuse    = 4;
                        }
                    }
                }

                const bool no_ov =
                    !ggml_metal_tensors_overlap(out, w0) &&
                    !ggml_metal_tensors_overlap(out, x0) &&
                    !ggml_metal_tensors_overlap(out, bias) &&
                    (!prev_h    || ggml_metal_tensors_same_addr(out, prev_h) || !ggml_metal_tensors_overlap(out, prev_h)) &&
                    (!eda_scale || !ggml_metal_tensors_overlap(out, eda_scale));

                if (no_ov) {
                    for (int j = 1; j < n_fuse; ++j) {
                        if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + j))) {
                            ggml_metal_op_concurrency_reset(ctx);
                            break;
                        }
                    }
                    ggml_metal_kargs_zaya_router_down rargs = {
                        ne00, ne01, ne11,
                        prev_h ? 1 : 0,
                        (eda_scale && eda_scale->ne[0] > 1) ? 1 : 0,
                        0,
                    };
                    auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_zaya_router_down_f32");
                    ggml_metal_encoder_set_pipeline(enc, pipeline);
                    ggml_metal_encoder_set_bytes   (enc, &rargs, sizeof(rargs), 0);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(w0),   1);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(x0),   2);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(bias), 3);
                    ggml_metal_encoder_set_buffer  (enc, prev_h    ? ggml_metal_get_buffer_id(prev_h)    : ggml_metal_get_buffer_id(bias), 4);
                    ggml_metal_encoder_set_buffer  (enc, eda_scale ? ggml_metal_get_buffer_id(eda_scale) : ggml_metal_get_buffer_id(bias), 5);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(out),  6);
                    ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + 3) / 4, ne11, 1, 128, 1, 1);
                    return n_fuse;
                }
            }
        }
    }

    // Fused Qwen4Exp Hyper-Connection BF16/F16/Q8_0 projections (decode / MTP verify, nt in 1..8):
    //  (1) MUL_MAT(w_down, xn) + SCALE + UNARY(SILU) [+ MUL_MAT(w_inject, xn)]
    //  (2) MUL_MAT(w_up, lo) + UNARY(SIGMOID) + MUL(xn, gate) + DSV4_MOE_WSUM(..., w_mean)
    auto hc_w_kind = [](ggml_type t) -> int32_t {
        if (t == GGML_TYPE_F16)  return 0;
        if (t == GGML_TYPE_BF16) return 1;
        if (t == GGML_TYPE_Q8_0) return 2;
        return -1;
    };
    const int32_t w0_hc_kind = hc_w_kind(op->src[0]->type);
    if (ctx->use_fusion() && ggml_get_src_scale(op, 0) == nullptr && w0_hc_kind >= 0 &&
        op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
        ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 &&
        ne11 >= 1 && ne11 <= 8 && ne00 > 0 && (ne00 % 4 == 0) &&
        (w0_hc_kind != 2 || (ne00 % 32 == 0)) && ne01 > 0 &&
        ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op)) {
        const ggml_tensor * w0 = op->src[0];
        const ggml_tensor * x0 = op->src[1];
        const ggml_metal_buffer_id bid_w0 = ggml_metal_get_buffer_id(w0);
        const ggml_metal_buffer_id bid_x0 = ggml_metal_get_buffer_id(x0);
        const bool align_ok = (w0_hc_kind == 2 || bid_w0.offs % 8 == 0) && (bid_x0.offs % 16 == 0);

        // (1) HC down + scale + SiLU (+ optional inject, in either [MUL_MAT,SCALE,UNARY,MUL_MAT] or [MUL_MAT,SCALE,MUL_MAT,UNARY] order)
        if (align_ok && idx + 2 < ctx->n_nodes() &&
            ctx->node(idx + 1)->op == GGML_OP_SCALE) {
            // Try 4-op 2-output with w_inject first (supports both topological orderings)
            if (idx + 3 < ctx->n_nodes()) {
                const bool ord_su_m =
                    ctx->node(idx + 2)->op == GGML_OP_UNARY &&
                    ggml_get_unary_op(ctx->node(idx + 2)) == GGML_UNARY_OP_SILU &&
                    ctx->node(idx + 3)->op == GGML_OP_MUL_MAT &&
                    hc_w_kind(ctx->node(idx + 3)->src[0]->type) >= 0 &&
                    ctx->node(idx + 3)->src[1] == x0;
                const bool ord_sm_u = !ord_su_m &&
                    ctx->node(idx + 2)->op == GGML_OP_MUL_MAT &&
                    hc_w_kind(ctx->node(idx + 2)->src[0]->type) >= 0 &&
                    ctx->node(idx + 2)->src[1] == x0 &&
                    ctx->node(idx + 3)->op == GGML_OP_UNARY &&
                    ggml_get_unary_op(ctx->node(idx + 3)) == GGML_UNARY_OP_SILU;
                if (ord_su_m || ord_sm_u) {
                    static const ggml_op ops4_a[4] = { GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_UNARY,   GGML_OP_MUL_MAT };
                    static const ggml_op ops4_b[4] = { GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_MUL_MAT, GGML_OP_UNARY   };
                    if (ctx->can_fuse_subgraph_2(idx, ord_su_m ? ops4_a : ops4_b, 4, 2, 3)) {
                        const ggml_tensor * sc    = ctx->node(idx + 1);
                        ggml_tensor       * silu  = ctx->node(idx + (ord_su_m ? 2 : 3));
                        ggml_tensor       * mm_ij = ctx->node(idx + (ord_su_m ? 3 : 2));
                        const ggml_tensor * w_inj = mm_ij->src[0];
                        const int32_t       wi_k  = hc_w_kind(w_inj->type);
                        const ggml_metal_buffer_id bid_wi = ggml_metal_get_buffer_id(w_inj);
                        if (sc->src[0] == op && silu->src[0] == sc && wi_k >= 0 &&
                            (wi_k != 2 || (ne00 % 32 == 0)) &&
                            ggml_get_op_params_f32(sc, 1) == 0.0f &&
                            silu->type == GGML_TYPE_F32 && mm_ij->type == GGML_TYPE_F32 &&
                            ggml_is_contiguous(silu) && ggml_is_contiguous(w_inj) && ggml_is_contiguous(mm_ij) &&
                            ggml_are_same_shape(silu, op) &&
                            w_inj->ne[0] == ne00 && w_inj->ne[1] > 0 && w_inj->ne[2] == 1 && w_inj->ne[3] == 1 &&
                            mm_ij->ne[0] == w_inj->ne[1] && mm_ij->ne[1] == ne11 && mm_ij->ne[2] == 1 && mm_ij->ne[3] == 1 &&
                            (wi_k == 2 || bid_wi.offs % 8 == 0) &&
                            silu->data != x0->data && mm_ij->data != x0->data && silu->data != mm_ij->data) {
                            for (int j = 1; j <= 3; ++j) {
                                if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + j))) {
                                    ggml_metal_op_concurrency_reset(ctx);
                                    break;
                                }
                            }
                            ggml_metal_kargs_q4x_hc_down fargs = {
                                ne00 / 4, ne01, (int32_t) w_inj->ne[1], ne11,
                                ggml_get_op_params_f32(sc, 0),
                                w0_hc_kind, wi_k, 0,
                            };
                            auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_q4x_hc_down_silu_inject");
                            ggml_metal_encoder_set_pipeline(enc, pipeline);
                            ggml_metal_encoder_set_bytes   (enc, &fargs, sizeof(fargs), 0);
                            ggml_metal_encoder_set_buffer  (enc, bid_w0,                           1);
                            ggml_metal_encoder_set_buffer  (enc, bid_wi,                           2);
                            ggml_metal_encoder_set_buffer  (enc, bid_x0,                           3);
                            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(silu),   4);
                            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mm_ij),  5);
                            ggml_metal_encoder_dispatch_threadgroups(enc, (int) (ne01 + w_inj->ne[1]), 1, 1, 32, 4, 1);
                            if (ctx->mem_ranges && !ggml_mem_ranges_add_dst(ctx->mem_ranges, ord_su_m ? silu : mm_ij)) {
                                ggml_metal_op_concurrency_reset(ctx);
                            }
                            return 4;
                        }
                    }
                }
            }
            // Fallback: 3-op 1-output without w_inject
            if (ctx->node(idx + 2)->op == GGML_OP_UNARY &&
                ggml_get_unary_op(ctx->node(idx + 2)) == GGML_UNARY_OP_SILU) {
                static const ggml_op ops3[3] = { GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_UNARY };
                if (ctx->can_fuse_subgraph(idx, ops3, 3)) {
                    const ggml_tensor * sc   = ctx->node(idx + 1);
                    ggml_tensor       * silu = ctx->node(idx + 2);
                    if (sc->src[0] == op && silu->src[0] == sc &&
                        ggml_get_op_params_f32(sc, 1) == 0.0f &&
                        silu->type == GGML_TYPE_F32 && ggml_is_contiguous(silu) &&
                        ggml_are_same_shape(silu, op) && silu->data != x0->data) {
                        for (int j = 1; j <= 2; ++j) {
                            if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + j))) {
                                ggml_metal_op_concurrency_reset(ctx);
                                break;
                            }
                        }
                        const ggml_metal_buffer_id bid_lo = ggml_metal_get_buffer_id(silu);
                        ggml_metal_kargs_q4x_hc_down fargs = {
                            ne00 / 4, ne01, 0, ne11,
                            ggml_get_op_params_f32(sc, 0),
                            w0_hc_kind, w0_hc_kind, 0,
                        };
                        auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_q4x_hc_down_silu_inject");
                        ggml_metal_encoder_set_pipeline(enc, pipeline);
                        ggml_metal_encoder_set_bytes   (enc, &fargs, sizeof(fargs), 0);
                        ggml_metal_encoder_set_buffer  (enc, bid_w0, 1);
                        ggml_metal_encoder_set_buffer  (enc, bid_w0, 2);
                        ggml_metal_encoder_set_buffer  (enc, bid_x0, 3);
                        ggml_metal_encoder_set_buffer  (enc, bid_lo, 4);
                        ggml_metal_encoder_set_buffer  (enc, bid_lo, 5);
                        ggml_metal_encoder_dispatch_threadgroups(enc, (int) ne01, 1, 1, 32, 4, 1);
                        return 3;
                    }
                }
            }
        }

        // (2) HC up + sigmoid + mul(xn) + DSV4_MOE_WSUM (RESHAPE is filtered from ctx->idxs)
        if (align_ok && idx + 3 < ctx->n_nodes() &&
            ctx->node(idx + 1)->op == GGML_OP_UNARY &&
            ggml_get_unary_op(ctx->node(idx + 1)) == GGML_UNARY_OP_SIGMOID &&
            ctx->node(idx + 2)->op == GGML_OP_MUL &&
            ctx->node(idx + 3)->op == GGML_OP_DSV4_MOE_WSUM) {
            const ggml_tensor * sig  = ctx->node(idx + 1);
            const ggml_tensor * mul  = ctx->node(idx + 2);
            ggml_tensor       * wsum = ctx->node(idx + 3);
            const bool flags_uses_ok =
                (op->flags   & GGML_TENSOR_FLAG_COMPUTE) != 0 && (op->flags   & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                (sig->flags  & GGML_TENSOR_FLAG_COMPUTE) != 0 && (sig->flags  & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                (mul->flags  & GGML_TENSOR_FLAG_COMPUTE) != 0 && (mul->flags  & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                (wsum->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                ctx->tensor_use_count(op)  == 1 &&
                ctx->tensor_use_count(sig) == 1 &&
                ctx->tensor_use_count(mul) == 1;
            if (flags_uses_ok && sig->src[0] == op &&
                (mul->src[0] == sig || mul->src[1] == sig)) {
                const ggml_tensor * xn   = (mul->src[0] == sig) ? mul->src[1] : mul->src[0];
                const ggml_tensor * ws_x = wsum->src[0];
                const ggml_tensor * ws_w = wsum->src[1];
                const bool ws_x_match = (ws_x == mul) ||
                    (ws_x && ws_x->view_src == mul && ws_x->view_offs == 0 &&
                     (ws_x->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ctx->tensor_use_count(ws_x) == 1);
                if (xn && ws_x_match && ws_w &&
                    xn->type == GGML_TYPE_F32 && ws_w->type == GGML_TYPE_F32 && wsum->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(xn) && ggml_is_contiguous(ws_x) && ggml_is_contiguous(ws_w) && ggml_is_contiguous(wsum) &&
                    ggml_are_same_shape(xn, op) &&
                    wsum->ne[2] == 1 && wsum->ne[3] == 1 &&
                    ws_x->ne[0] == wsum->ne[0] && ws_x->ne[1] == ws_w->ne[1] &&
                    ws_x->ne[2] == ne11 && ws_x->ne[3] == 1 &&
                    ws_w->ne[0] == 1 && ws_w->ne[2] == ne11 && ws_w->ne[3] == 1 &&
                    wsum->ne[0] > 0 && wsum->ne[1] == ne11 &&
                    ws_w->ne[1] >= 1 && ws_w->ne[1] <= 8 &&
                    ws_x->ne[0] * ws_x->ne[1] == ne01 &&
                    !ggml_metal_tensors_overlap(wsum, x0) &&
                    !ggml_metal_tensors_overlap(wsum, xn) &&
                    !ggml_metal_tensors_overlap(wsum, ws_w)) {
                    for (int j = 1; j <= 3; ++j) {
                        if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + j))) {
                            ggml_metal_op_concurrency_reset(ctx);
                            break;
                        }
                    }
                    ggml_metal_kargs_q4x_hc_up fargs = {
                        ne00 / 4, (int32_t) wsum->ne[0], (int32_t) ws_w->ne[1], ne11,
                        w0_hc_kind, 0,
                    };
                    auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_q4x_hc_up_gate_mean");
                    ggml_metal_encoder_set_pipeline(enc, pipeline);
                    ggml_metal_encoder_set_bytes   (enc, &fargs, sizeof(fargs), 0);
                    ggml_metal_encoder_set_buffer  (enc, bid_w0,                           1);
                    ggml_metal_encoder_set_buffer  (enc, bid_x0,                           2);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(xn),     3);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(ws_w),   4);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(wsum),   5);
                    ggml_metal_encoder_dispatch_threadgroups(enc, (int) wsum->ne[0], 1, 1, 32, (int) ws_w->ne[1], 1);
                    return 4;
                }
            }
        }
    }

    // first try to use small-batch mat-mv kernels
    // these should be efficient for BS [2, ~8]
    if (!is_exact_f32 && op->src[1]->type == GGML_TYPE_F32 && (ne00%128 == 0) &&
        (
         (
          (
           op->src[0]->type == GGML_TYPE_F32  || // TODO: helper function
           op->src[0]->type == GGML_TYPE_F16  ||
           op->src[0]->type == GGML_TYPE_BF16 ||
           op->src[0]->type == GGML_TYPE_Q1_0 ||
           op->src[0]->type == GGML_TYPE_Q2_0 ||
           op->src[0]->type == GGML_TYPE_Q4_0 ||
           op->src[0]->type == GGML_TYPE_Q4_1 ||
           op->src[0]->type == GGML_TYPE_Q5_0 ||
           op->src[0]->type == GGML_TYPE_Q5_1 ||
           op->src[0]->type == GGML_TYPE_Q8_0 ||
           op->src[0]->type == GGML_TYPE_MXFP4 ||
           op->src[0]->type == GGML_TYPE_IQ4_NL ||
           false) && (ne11 >= 2 && ne11 <= 8)
         ) ||
         (
          (
           op->src[0]->type == GGML_TYPE_Q4_K ||
           op->src[0]->type == GGML_TYPE_Q5_K ||
           op->src[0]->type == GGML_TYPE_Q6_K ||
           op->src[0]->type == GGML_TYPE_Q2_K ||
           op->src[0]->type == GGML_TYPE_Q3_K ||
           false) && (ne11 >= 4 && ne11 <= 8)
         )
        )
       ) {
        // TODO: determine the optimal parameters based on grid utilization
        //       I still don't know why we should not always use the maximum available threads:
        //
        //       nsg = pipeline.maxTotalThreadsPerThreadgroup / 32
        //
        //       my current hypothesis is that the work grid is not evenly divisible for different nsg
        //       values and there can be some tail effects when nsg is high. need to confirm this
        //
        const int nsg    = 2;                 // num simdgroups per threadgroup

        // num threads along row per simdgroup
        int16_t nxpsg = 0;
        if (ne00 % 256 == 0 && ne11 < 3) {
            nxpsg = 16;
        } else if (ne00 % 128 == 0) {
            nxpsg = 8;
        } else {
            nxpsg = 4;
        }

        const int16_t nypsg  = 32/nxpsg;          // num threads along col per simdgroup (i.e. a simdgroup processes that many src0 rows at a time)
        const int16_t r0ptg  = nypsg*nsg;         // num src0 rows per threadgroup
              int16_t r1ptg  = 4;                 // num src1 rows per threadgroup

        // note: not sure how optimal are those across all different hardware. there might be something cleverer
        switch (ne11) {
            case 2:
                r1ptg = 2; break;
            case 3:
            case 6:
                r1ptg = 3; break;
            case 4:
            case 7:
            case 8:
                r1ptg = 4; break;
            case 5:
                r1ptg = 5; break;
            default:
                GGML_ABORT("unsupported ne11");
        };

        auto pipeline = ggml_metal_library_get_pipeline_mul_mv_ext(lib, op, nsg, nxpsg, r1ptg);

        ggml_metal_kargs_mul_mv_ext args = {
            /*.ne00  =*/ ne00,
            /*.ne01  =*/ ne01,
            /*.ne02  =*/ ne02,
            /*.nb00  =*/ nb00,
            /*.nb01  =*/ nb01,
            /*.nb02  =*/ nb02,
            /*.nb03  =*/ nb03,
            /*.ne10  =*/ ne10,
            /*.ne11  =*/ ne11,
            /*.ne12  =*/ ne12,
            /*.nb10  =*/ nb10,
            /*.nb11  =*/ nb11,
            /*.nb12  =*/ nb12,
            /*.nb13  =*/ nb13,
            /*.ne0   =*/ ne0,
            /*.ne1   =*/ ne1,
            /*.r2    =*/ r2,
            /*.r3    =*/ r3,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

        ggml_metal_encoder_dispatch_threadgroups(enc, ((ne01 + r0ptg - 1)/r0ptg), ((ne11 + r1ptg - 1)/r1ptg), ne12*ne13, 32, nsg, 1);
    } else if (
        (is_exact_f32 || is_prec_f32) &&
        !ggml_is_transposed(op->src[0]) &&
        !ggml_is_transposed(op->src[1]) &&
        op->src[0]->nb[0] == sizeof(float) &&
        op->src[1]->nb[0] == sizeof(float) &&
        props_dev->has_simdgroup_mm && ne00 >= 16 && ne11 > ne11_mm_min_exact) {
        auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_mul_mm_f32_exact");

        ggml_metal_kargs_mul_mm args = {
            /*.ne00 =*/ ne00,
            /*.ne02 =*/ ne02,
            /*.nb01 =*/ nb01,
            /*.nb02 =*/ nb02,
            /*.nb03 =*/ nb03,
            /*.ne12 =*/ ne12,
            /*.nb10 =*/ nb10,
            /*.nb11 =*/ nb11,
            /*.nb12 =*/ nb12,
            /*.nb13 =*/ nb13,
            /*.ne0  =*/ ne0,
            /*.ne1  =*/ ne1,
            /*.r2   =*/ r2,
            /*.r3   =*/ r3,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, 8192, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, ((ne11 + 31)/32), ((ne01 + 63)/64), ne12*ne13, 128, 1, 1);
    } else if (!is_exact_f32 && ggml_metal_op_mul_mat_use_mm(op, props_dev->has_simdgroup_mm)) {
        //GGML_LOG_INFO("matrix: ne00 = %6d, ne01 = %6d, ne02 = %6d, ne11 = %6d, ne12 = %6d\n", ne00, ne01, ne02, ne11, ne12);

        if (ggml_metal_library_has_tensor(lib) && ggml_metal_op_mul_mat_use_f16_cast(op)) {
            const int32_t ne11_pad = (int32_t) GGML_PAD(ne11, 128);
            const size_t  f16_bytes = ggml_metal_op_mul_mat_extra_tmp(op);

            ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
            ggml_metal_buffer_id bid_src1 = ggml_metal_get_buffer_id(op->src[1]);
            ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

            // Check for fused Metal 4 NAX epilogue:
            //  - epi_mode 0: MUL_MM + ADD (1D bias [ne0, 1, 1, 1])
            //  - epi_mode 1: MUL_MM + ADD (2D residual [ne0, ne1, 1, 1])
            //  - epi_mode 2/3: MUL_MM + GLU(SWIGLU) -> optional direct F16 output to ping-pong scratch
            int32_t       epi_mode       = -1;
            ggml_tensor * fused_dst      = nullptr;
            ggml_tensor * epi_aux        = nullptr;
            bool          epi_write_f32  = true;
            bool          epi_write_f16  = false;
            ggml_metal_buffer_id bid_epi_dst = { nullptr, 0 };
            size_t        epi_f16_bytes  = 0;

            if (ctx->use_fusion() && ne12 == 1 && ne13 == 1 && ne02 == 1 && ne03 == 1 &&
                op->type == GGML_TYPE_F32 && ggml_is_contiguous(op)) {
                const ggml_op ops_glu[2] = { GGML_OP_MUL_MAT, GGML_OP_GLU };
                const ggml_op ops_add[2] = { GGML_OP_MUL_MAT, GGML_OP_ADD };

                if (ctx->can_fuse(idx, ops_glu, 2)) {
                    ggml_tensor * glu = ctx->node(idx + 1);
                    if (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU &&
                        ggml_get_op_params_i32(glu, 1) == 0 &&
                        glu->src[1] != nullptr &&
                        glu->type == GGML_TYPE_F32 &&
                        ggml_is_contiguous(glu)) {
                        ggml_tensor * other = (glu->src[0] == op) ? glu->src[1] : glu->src[0];
                        if (other != nullptr && other != op &&
                            other->type == GGML_TYPE_F32 &&
                            ggml_is_contiguous(other) &&
                            ggml_are_same_shape(other, op)) {
                            epi_mode    = (glu->src[0] == op) ? 2 : 3;
                            fused_dst   = glu;
                            epi_aux     = other;
                            bid_epi_dst = ggml_metal_get_buffer_id(glu);

                            const size_t glu_extra = ggml_metal_op_glu_f16_bytes(glu);
                            if (glu_extra > 0) {
                                epi_f16_bytes = glu_extra;
                                epi_write_f16 = true;

                                if (idx + 2 < ctx->n_nodes() &&
                                    !glu->view_src &&
                                    (glu->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                                    ctx->node_has_n_uses(idx + 1, 1)) {
                                    ggml_tensor * next = ctx->node(idx + 2);
                                    if (next->op == GGML_OP_MUL_MAT &&
                                        next->src[1] == glu &&
                                        ggml_metal_op_mul_mat_use_f16_cast(next) &&
                                        ggml_metal_op_mul_mat_extra_tmp(next) == epi_f16_bytes) {
                                        epi_write_f32 = false;
                                    }
                                }
                            }
                        }
                    }
                } else if (ctx->can_fuse(idx, ops_add, 2)) {
                    ggml_tensor * add = ctx->node(idx + 1);
                    if (add->type == GGML_TYPE_F32 && ggml_is_contiguous(add)) {
                        ggml_tensor * other = (add->src[0] == op) ? add->src[1] : add->src[0];
                        if (other != nullptr && other != op &&
                            other->type == GGML_TYPE_F32 &&
                            ggml_is_contiguous(other)) {
                            if (other->ne[0] == op->ne[0] && other->ne[1] == 1 && other->ne[2] == 1 && other->ne[3] == 1) {
                                epi_mode    = 0;
                                fused_dst   = add;
                                epi_aux     = other;
                                bid_epi_dst = ggml_metal_get_buffer_id(add);
                            } else if (ggml_are_same_shape(other, op)) {
                                epi_mode    = 1;
                                fused_dst   = add;
                                epi_aux     = other;
                                bid_epi_dst = ggml_metal_get_buffer_id(add);
                            }
                        }
                    }
                }
            }

            const bool src1_matches =
                ctx->last_mm_src1 != nullptr &&
                (ctx->last_mm_src1 == op->src[1] ||
                 (op->src[1]->view_src != nullptr &&
                  op->src[1]->view_src == ctx->last_mm_src1 &&
                  op->src[1]->view_offs == 0 &&
                  ggml_is_contiguous(op->src[1])));

            const bool can_reuse =
                src1_matches &&
                ctx->last_mm_src1_f16.metal != nullptr &&
                ctx->last_mm_src1_f16_bytes == f16_bytes;

            ggml_metal_buffer_id bid_f16 = { nullptr, 0 };
            int f16_in_slot = -1;

            if (can_reuse) {
                bid_f16     = ctx->last_mm_src1_f16;
                f16_in_slot = ctx->last_mm_src1_slot;
                if (f16_in_slot >= 0) {
                    ctx->f16_slot_in_use_mask |= (1 << f16_in_slot);
                }
            } else {
                bid_f16 = ggml_metal_op_alloc_f16_scratch(ctx, f16_bytes, f16_in_slot);
                GGML_ASSERT(bid_f16.metal != nullptr);

                auto ppl_cast = ggml_metal_library_get_pipeline_named(lib, "kernel_cast_f32_f16");

                ggml_metal_kargs_cast_f32_f16 cargs = {
                    /*.ne00     =*/ ne00,
                    /*.ne01     =*/ ne11,
                    /*.ne01_pad =*/ ne11_pad,
                    /*.ne02     =*/ ne12,
                    /*.ne03     =*/ ne13,
                    /*.nb01     =*/ nb11,
                    /*.nb02     =*/ nb12,
                    /*.nb03     =*/ nb13,
                };

                ggml_metal_encoder_set_pipeline(enc, ppl_cast);
                ggml_metal_encoder_set_bytes   (enc, &cargs, sizeof(cargs), 0);
                ggml_metal_encoder_set_buffer  (enc, bid_src1, 1);
                ggml_metal_encoder_set_buffer  (enc, bid_f16,  2);

                ggml_metal_encoder_dispatch_threadgroups(enc, ne11_pad, ne12 * ne13, 1, 256, 1, 1);

                ggml_metal_op_concurrency_reset(ctx);
                ctx->f16_slot_in_use_mask |= (1 << f16_in_slot);

                ctx->last_mm_src1           = op->src[1];
                ctx->last_mm_src1_buf       = bid_src1;
                ctx->last_mm_src1_bytes     = ggml_nbytes(op->src[1]);
                ctx->last_mm_src1_f16       = bid_f16;
                ctx->last_mm_src1_f16_bytes = f16_bytes;
                ctx->last_mm_src1_slot      = f16_in_slot;
            }

            const uint64_t f16_nb10 = sizeof(ggml_fp16_t);
            const uint64_t f16_nb11 = (uint64_t) ne00 * sizeof(ggml_fp16_t);
            const uint64_t f16_nb12 = (uint64_t) ne11_pad * f16_nb11;
            const uint64_t f16_nb13 = (uint64_t) ne12 * f16_nb12;

            ggml_metal_kargs_mul_mm args = {
                /*.ne00 =*/ ne00,
                /*.ne02 =*/ ne02,
                /*.nb01 =*/ nb01,
                /*.nb02 =*/ nb02,
                /*.nb03 =*/ nb03,
                /*.ne12 =*/ ne12,
                /*.nb10 =*/ f16_nb10,
                /*.nb11 =*/ f16_nb11,
                /*.nb12 =*/ f16_nb12,
                /*.nb13 =*/ f16_nb13,
                /*.ne0  =*/ ne0,
                /*.ne1  =*/ ne1,
                /*.r2   =*/ r2,
                /*.r3   =*/ r3,
            };

            if (fused_dst != nullptr) {
                if (!ggml_metal_op_concurrency_check(ctx, fused_dst)) {
                    ggml_metal_op_concurrency_reset(ctx);
                    if (f16_in_slot >= 0) {
                        ctx->f16_slot_in_use_mask |= (1 << f16_in_slot);
                    }
                }

                ggml_metal_buffer_id bid_epi_f16 = bid_epi_dst;
                int f16_out_slot = -1;
                if (epi_write_f16) {
                    // Ensure output ping-pong slot differs from input slot f16_in_slot
                    if (ctx->f16_scratch_slot == f16_in_slot) {
                        ctx->f16_scratch_slot ^= 1;
                    }
                    bid_epi_f16 = ggml_metal_op_alloc_f16_scratch(ctx, epi_f16_bytes, f16_out_slot);
                    GGML_ASSERT(bid_epi_f16.metal != nullptr);
                    if (f16_in_slot >= 0) {
                        ctx->f16_slot_in_use_mask |= (1 << f16_in_slot);
                    }
                }

                auto pipeline = ggml_metal_library_get_pipeline_mul_mm_tensor_f16_epi(lib, op, epi_mode, epi_write_f32, epi_write_f16);

                ggml_metal_encoder_set_pipeline(enc, pipeline);
                ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
                ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
                ggml_metal_encoder_set_buffer  (enc, bid_f16,  2);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(epi_aux), 3);
                ggml_metal_encoder_set_buffer  (enc, bid_epi_dst, 4);
                ggml_metal_encoder_set_buffer  (enc, epi_write_f16 ? bid_epi_f16 : bid_epi_dst, 5);

                const size_t smem = pipeline.smem;
                const int nr0 = pipeline.nr0;
                const int nr1 = pipeline.nr1;

                ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);
                ggml_metal_encoder_dispatch_threadgroups(enc, ((ne01 + nr0 - 1)/nr0), ((ne11 + nr1 - 1)/nr1), ne12*ne13, 128, 1, 1);

                if (epi_write_f16) {
                    ctx->last_mm_src1           = fused_dst;
                    ctx->last_mm_src1_buf       = bid_epi_dst;
                    ctx->last_mm_src1_bytes     = ggml_nbytes(fused_dst);
                    ctx->last_mm_src1_f16       = bid_epi_f16;
                    ctx->last_mm_src1_f16_bytes = epi_f16_bytes;
                    ctx->last_mm_src1_slot      = f16_out_slot;
                }

                return 2;
            }

            auto pipeline = ggml_metal_library_get_pipeline_mul_mm_tensor_f16(lib, op);

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_f16,  2);
            ggml_metal_encoder_set_buffer  (enc, bid_dst,  3);

            const size_t smem = pipeline.smem;
            const int nr0 = pipeline.nr0;
            const int nr1 = pipeline.nr1;

            ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);
            ggml_metal_encoder_dispatch_threadgroups(enc, ((ne01 + nr0 - 1)/nr0), ((ne11 + nr1 - 1)/nr1), ne12*ne13, 128, 1, 1);
        } else {
            auto pipeline = ggml_metal_library_get_pipeline_mul_mm(lib, op);

            ggml_metal_kargs_mul_mm args = {
                /*.ne00 =*/ ne00,
                /*.ne02 =*/ ne02,
                /*.nb01 =*/ nb01,
                /*.nb02 =*/ nb02,
                /*.nb03 =*/ nb03,
                /*.ne12 =*/ ne12,
                /*.nb10 =*/ nb10,
                /*.nb11 =*/ nb11,
                /*.nb12 =*/ nb12,
                /*.nb13 =*/ nb13,
                /*.ne0  =*/ ne0,
                /*.ne1  =*/ ne1,
                /*.r2   =*/ r2,
                /*.r3   =*/ r3,
            };

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

            const size_t smem = pipeline.smem;
            const int nr0 = pipeline.nr0;
            const int nr1 = pipeline.nr1;
            const int nsg = pipeline.nsg;

            ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);
            ggml_metal_encoder_dispatch_threadgroups(enc, ((ne11 + nr1 - 1)/nr1), ((ne01 + nr0 - 1)/nr0), ne12*ne13, 32, nsg, 1);
        }
    } else {
        // Fused decode (N=1) fast paths for Q4_0 / Q4_K / Q6_K:
        //  (1) 3-op FFN fusion: MUL_MAT(up) + MUL_MAT(gate) + GLU(SWIGLU)
        //  (2) 2-op bias/residual fusion: MUL_MAT + ADD
        if (ctx->use_fusion() && ggml_get_src_scale(op, 0) == nullptr && !is_exact_f32 &&
            ne11 == 1 && ne12 == 1 && ne13 == 1 && ne02 == 1 && ne03 == 1 &&
            op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op)) {
            if ((op->src[0]->type == GGML_TYPE_Q4_K ||
                 op->src[0]->type == GGML_TYPE_Q6_K ||
                 op->src[0]->type == GGML_TYPE_Q4_0) &&
                ctx->can_fuse_ffn_swiglu(idx)) {
                ggml_tensor * m1  = ctx->node(idx + 1);
                ggml_tensor * glu = ctx->node(idx + 2);
                ggml_tensor * w_gate = glu->src[0]->src[0];
                ggml_tensor * w_up   = glu->src[1]->src[0];

                if (!ggml_metal_op_concurrency_check(ctx, m1) || !ggml_metal_op_concurrency_check(ctx, glu)) {
                    ggml_metal_op_concurrency_reset(ctx);
                }

                ggml_metal_kargs_mul_mv args = {
                    ne00, ne01, ne02, nb00, nb01, nb02, nb03,
                    ne10, ne11, ne12, nb10, nb11, nb12, nb13,
                    ne0, ne1, 2, r2, r3,
                };
                const char * kname = (op->src[0]->type == GGML_TYPE_Q4_0)
                    ? "kernel_mul_mv_q4_0_f32_swiglu"
                    : ((op->src[0]->type == GGML_TYPE_Q4_K)
                        ? "kernel_mul_mv_q4_K_f32_swiglu"
                        : "kernel_mul_mv_q6_K_f32_swiglu");
                auto pipeline = ggml_metal_library_get_pipeline_named(lib, kname);
                ggml_metal_encoder_set_pipeline(enc, pipeline);
                ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(w_gate),     1);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(w_up),       2);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 3);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(glu),        4);
                ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + 3) / 4, 1, 1, 32, 4, 1);
                return 3;
            }

            const ggml_op fops_add[2] = { GGML_OP_MUL_MAT, GGML_OP_ADD };
            if ((op->src[0]->type == GGML_TYPE_Q4_K ||
                 op->src[0]->type == GGML_TYPE_Q6_K ||
                 op->src[0]->type == GGML_TYPE_Q4_0) &&
                ctx->can_fuse(idx, fops_add, 2)) {
                ggml_tensor * add = ctx->node(idx + 1);
                ggml_tensor * other = (add->src[0] == op) ? add->src[1] : add->src[0];
                if (other != nullptr && other->type == GGML_TYPE_F32 && add->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(other) && ggml_is_contiguous(add) &&
                    other->ne[0] == ne0 && other->ne[1] == 1 && other->ne[2] == 1 && other->ne[3] == 1) {
                    if (!ggml_metal_op_concurrency_check(ctx, add)) {
                        ggml_metal_op_concurrency_reset(ctx);
                    }
                    const int nr0_add = (op->src[0]->type == GGML_TYPE_Q4_0) ? N_R0_Q4_0 : 2;
                    ggml_metal_kargs_mul_mv args = {
                        ne00, ne01, ne02, nb00, nb01, nb02, nb03,
                        ne10, ne11, ne12, nb10, nb11, nb12, nb13,
                        ne0, ne1, nr0_add, r2, r3,
                    };
                    const char * kname = (op->src[0]->type == GGML_TYPE_Q4_0)
                        ? "kernel_mul_mv_q4_0_f32_add"
                        : ((op->src[0]->type == GGML_TYPE_Q4_K)
                            ? "kernel_mul_mv_q4_K_f32_add"
                            : "kernel_mul_mv_q6_K_f32_add");
                    auto pipeline = ggml_metal_library_get_pipeline_named(lib, kname);
                    ggml_metal_encoder_set_pipeline(enc, pipeline);
                    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(other),      3);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(add),        4);
                    const int rptg = nr0_add * 2;
                    ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + rptg - 1) / rptg, 1, 1, 32, 2, 1);
                    return 2;
                }
            }
        }

        return ggml_metal_op_mul_mat_mv(ctx, idx);
    }

    return 1;
}

int ggml_metal_op_mul_mat(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    const int n_fuse = ggml_metal_op_mul_mat_impl(ctx, idx);

    GGML_ASSERT(ggml_get_src_scale(op, 0) == nullptr || n_fuse == 1);

    ggml_metal_op_mul_mat_scale(ctx, op);

    return n_fuse;
}

// upper bound on the number of entry tiles emitted by kernel_mul_mm_id_map0: the full tiles
// over all entries plus at most one partial tile per expert
static int64_t ggml_metal_op_mul_mat_id_max_tiles(const ggml_tensor * op) {
    const int64_t ne02 = op->src[0]->ne[2]; // n_expert
    const int64_t ne20 = op->src[2]->ne[0]; // n_expert_used
    const int64_t ne21 = op->src[2]->ne[1]; // n_token

    const int64_t n_rows = ne20*ne21;
    const int64_t tiles  = (n_rows + 31)/32 + (ne02 < n_rows ? ne02 : n_rows) - 1;

    return n_rows < tiles ? n_rows : tiles;
}

size_t ggml_metal_op_mul_mat_id_extra_tpe(const ggml_tensor * op) {
    assert(op->op == GGML_OP_MUL_MAT_ID);

    // row map of kernel_mul_mm_id: total tile count + one
    // (expert, first entry, valid rows) descriptor per tile
    const int64_t max_tiles = ggml_metal_op_mul_mat_id_max_tiles(op);

    return ggml_type_size(GGML_TYPE_I32)*(1 + 3*max_tiles);
}

size_t ggml_metal_op_mul_mat_id_extra_ids(const ggml_tensor * op) {
    assert(op->op == GGML_OP_MUL_MAT_ID);

    const int64_t ne02 = op->src[0]->ne[2]; // n_expert
    const int64_t ne20 = op->src[2]->ne[0]; // n_expert_used
    const int64_t ne21 = op->src[2]->ne[1]; // n_token

    // one entry per (expert used, token) pair of ids plus one padding slot per expert
    // (see kernel_mul_mm_id_map0)
    return ggml_type_size(GGML_TYPE_I32)*(ne20*ne21 + ne02);
}

static int ggml_metal_op_mul_mat_id_impl(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx->dev);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    // src2 = ids
    GGML_ASSERT(op->src[2]->type == GGML_TYPE_I32);

    GGML_ASSERT(!ggml_is_transposed(op->src[0]));
    GGML_ASSERT(!ggml_is_transposed(op->src[1]));

    GGML_ASSERT(ne03 == 1);
    GGML_ASSERT(ne13 == 1);

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_src1 = ggml_metal_get_buffer_id(op->src[1]);
    ggml_metal_buffer_id bid_src2 = ggml_metal_get_buffer_id(op->src[2]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    const uint32_t r2 = 1;
    const uint32_t r3 = 1;

    const bool is_exact_f32_id =
        ggml_mul_mat_get_exact(op) && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;

    if (!is_exact_f32_id && ggml_metal_op_mul_mat_id_use_mm(op, props_dev->has_simdgroup_mm)) {
        // some Metal matrix data types require aligned pointers
        // ref: https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf (Table 2.5)
        //switch (op->src[0]->type) {
        //    case GGML_TYPE_F32:  GGML_ASSERT(nb01 % 16 == 0); break;
        //    case GGML_TYPE_F16:  GGML_ASSERT(nb01 % 8  == 0); break;
        //    case GGML_TYPE_BF16: GGML_ASSERT(nb01 % 8  == 0); break;
        //    default: break;
        //}

        // extra buffers for intermediate id mapping
        ggml_metal_buffer_id bid_tpe = bid_dst;
        bid_tpe.offs += ggml_nbytes(op);

        ggml_metal_buffer_id bid_ids = bid_tpe;
        bid_ids.offs += ggml_metal_op_mul_mat_id_extra_tpe(op);

        {
            ggml_metal_kargs_mul_mm_id_map0 args = {
                ne10,
                ne11, // n_expert_used (bcast)
                nb11,
                nb12,
                ne21, // n_tokens
                ne20, // n_expert_used
                nb21,
            };

            auto pipeline = ggml_metal_library_get_pipeline_mul_mm_id_map0(lib, ne02, ne20);

            const size_t smem = pipeline.smem;

            GGML_ASSERT(ne02 <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

            GGML_ASSERT(smem <= props_dev->max_theadgroup_memory_size);

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src2, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_tpe,  2);
            ggml_metal_encoder_set_buffer  (enc, bid_ids,  3);

            ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

            ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, ne02, 1, 1);
        }

        // zero the rows that no expert owns - disjoint from what kernel_mul_mm_id writes
        {
            ggml_metal_kargs_mul_mm_id_zero args = {
                /*.ne0  =*/ ne0,
                /*.nb1  =*/ nb1,
                /*.nb2  =*/ nb2,
                /*.nb21 =*/ nb21,
            };

            auto pipeline = ggml_metal_library_get_pipeline_mul_mm_id_zero(lib);

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src2, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

            ggml_metal_encoder_dispatch_threadgroups(enc, ne20, ne21, 1, 32, 1, 1);
        }

        // this barrier is always needed because the next kernel has to wait for the id maps to be computed
        ggml_metal_op_concurrency_reset(ctx);

        {
            auto pipeline = ggml_metal_library_get_pipeline_mul_mm_id(lib, op);

            ggml_metal_kargs_mul_mm_id args = {
                /*.ne00  =*/ ne00,
                /*.ne02  =*/ ne02,
                /*.nb01  =*/ nb01,
                /*.nb02  =*/ nb02,
                /*.nb03  =*/ nb03,
                /*.ne11  =*/ ne11, // n_expert_used (bcast)
                /*.nb10  =*/ nb10,
                /*.nb11  =*/ nb11,
                /*.nb12  =*/ nb12,
                /*.nb13  =*/ nb13,
                /*.ne20  =*/ ne20, // n_expert_used
                /*.ne0   =*/ ne0,
                /*.ne1   =*/ ne1,
                /*.r2    =*/ r2,
                /*.r3    =*/ r3,
            };

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_src1, 2);
            ggml_metal_encoder_set_buffer  (enc, bid_tpe,  3);
            ggml_metal_encoder_set_buffer  (enc, bid_ids,  4);
            ggml_metal_encoder_set_buffer  (enc, bid_dst,  5);

            const size_t smem = pipeline.smem;
            const int nr0 = pipeline.nr0;
            const int nr1 = pipeline.nr1;

            GGML_ASSERT(smem <= props_dev->max_theadgroup_memory_size);

            ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

            const int max_tiles = (int) ggml_metal_op_mul_mat_id_max_tiles(op);

            ggml_metal_encoder_dispatch_threadgroups(enc, max_tiles, (ne01 + 63)/64, 1, 128, 1, 1);
        }
    } else {
        // MonoMoE fused decode fast paths (Q4_K / Q8_0):
        //   (1) MUL_MAT_ID(gate) + MUL_MAT_ID(up) + GLU(SWIGLU)
        //   (2) MUL_MAT_ID(down) + DSV4_MOE_WSUM
        if (ctx->can_fuse_monomoe_swiglu(idx)) {
            ggml_tensor * m1     = ctx->node(idx + 1);
            ggml_tensor * glu    = ctx->node(idx + 2);
            ggml_tensor * gate_n = glu->src[0];
            ggml_tensor * up_n   = glu->src[1];
            ggml_tensor * w_gate = gate_n->src[0];
            ggml_tensor * w_up   = up_n->src[0];

            if (!ggml_metal_op_concurrency_check(ctx, m1) || !ggml_metal_op_concurrency_check(ctx, glu)) {
                ggml_metal_op_concurrency_reset(ctx);
            }

            ggml_metal_kargs_monomoe_gate_up_swiglu args = {
                /*.nbi1   =*/ nb21,
                /*.nb01_g =*/ (uint64_t) w_gate->nb[1],
                /*.nb02_g =*/ (uint64_t) w_gate->nb[2],
                /*.nb01_u =*/ (uint64_t) w_up->nb[1],
                /*.nb02_u =*/ (uint64_t) w_up->nb[2],
                /*.nb11   =*/ nb11,
                /*.nb12   =*/ nb12,
                /*.nb1    =*/ (uint64_t) glu->nb[1],
                /*.nb2    =*/ (uint64_t) glu->nb[2],
                /*.nei0   =*/ ne20,
                /*.nei1   =*/ ne21,
                /*.ne00   =*/ ne00,
                /*.ne01   =*/ ne01,
                /*.ne02   =*/ ne02,
                /*.ne11   =*/ ne11,
                /*.ne0    =*/ (int32_t) glu->ne[0],
                /*.ne1    =*/ (int32_t) glu->ne[1],
            };

            const char * kname = (w_gate->type == GGML_TYPE_Q4_K)
                ? "kernel_monomoe_gate_up_swiglu_q4_K_f32"
                : "kernel_monomoe_gate_up_swiglu_q8_0_f32";
            auto pipeline = ggml_metal_library_get_pipeline_named(lib, kname);
            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(w_gate), 1);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(w_up),   2);
            ggml_metal_encoder_set_buffer  (enc, bid_src1,                         3);
            ggml_metal_encoder_set_buffer  (enc, bid_src2,                         4);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(glu),    5);

            const int64_t ne123 = (int64_t) ne20 * (int64_t) ne21;
            ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + 3) / 4, 1, ne123, 32, 4, 1);
            return 3;
        }

        if (ctx->can_fuse_monomoe_down_wsum(idx)) {
            ggml_tensor * ws = ctx->node(idx + 1);

            if (!ggml_metal_op_concurrency_check(ctx, ws)) {
                ggml_metal_op_concurrency_reset(ctx);
            }

            ggml_metal_kargs_monomoe_down_wsum args = {
                /*.nbi1 =*/ nb21,
                /*.nb01 =*/ nb01,
                /*.nb02 =*/ nb02,
                /*.nb11 =*/ nb11,
                /*.nb12 =*/ nb12,
                /*.nei0 =*/ ne20,
                /*.nei1 =*/ ne21,
                /*.ne00 =*/ ne00,
                /*.ne01 =*/ ne01,
                /*.ne02 =*/ ne02,
                /*.ne11 =*/ ne11,
            };

            const char * kname = (op->src[0]->type == GGML_TYPE_Q4_K)
                ? "kernel_monomoe_down_wsum_q4_K_f32"
                : "kernel_monomoe_down_wsum_q8_0_f32";
            auto pipeline = ggml_metal_library_get_pipeline_named(lib, kname);
            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src0,                            1);
            ggml_metal_encoder_set_buffer  (enc, bid_src1,                            2);
            ggml_metal_encoder_set_buffer  (enc, bid_src2,                            3);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(ws->src[1]), 4);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(ws),         5);

            ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + 3) / 4, 1, ne21, 32, 4, 1);
            return 2;
        }

        auto pipeline = ggml_metal_library_get_pipeline_mul_mv_id(lib, op);

        const int nr0 = pipeline.nr0;
        const int nr1 = pipeline.nr1;
        const int nsg = pipeline.nsg;

        const size_t smem = pipeline.smem;

        ggml_metal_kargs_mul_mv_id args = {
            /*.nei0 =*/ ne20,
            /*.nei1 =*/ ne21,
            /*.nbi1 =*/ nb21,
            /*.ne00 =*/ ne00,
            /*.ne01 =*/ ne01,
            /*.ne02 =*/ ne02,
            /*.nb00 =*/ nb00,
            /*.nb01 =*/ nb01,
            /*.nb02 =*/ nb02,
            /*.ne10 =*/ ne10,
            /*.ne11 =*/ ne11,
            /*.ne12 =*/ ne12,
            /*.ne13 =*/ ne13,
            /*.nb10 =*/ nb10,
            /*.nb11 =*/ nb11,
            /*.nb12 =*/ nb12,
            /*.ne0  =*/ ne0,
            /*.ne1  =*/ ne1,
            /*.nb1  =*/ nb1,
            /*.nr0  =*/ nr0,
        };

        if (ggml_is_quantized(op->src[0]->type)) {
            GGML_ASSERT(ne00 >= nsg*nr0);
        }

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer(enc, bid_src1, 2);
        ggml_metal_encoder_set_buffer(enc, bid_dst,  3);
        ggml_metal_encoder_set_buffer(enc, bid_src2, 4);

        const int64_t _ne1 = 1;
        const int64_t ne123 = ne20*ne21;

        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

        if (op->src[0]->type == GGML_TYPE_F32 ||
            op->src[0]->type == GGML_TYPE_F16 ||
            op->src[0]->type == GGML_TYPE_BF16 ||
            op->src[0]->type == GGML_TYPE_Q8_0 ||
            op->src[0]->type == GGML_TYPE_F8_E4M3) {
            ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nr0 - 1)/(nr0), (_ne1 + nr1 - 1)/nr1, ne123, 32, nsg, 1);
        } else {
            ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nr0*nsg - 1)/(nr0*nsg), (_ne1 + nr1 - 1)/nr1, ne123, 32, nsg, 1);
        }
    }

    return 1;
}

int ggml_metal_op_mul_mat_id(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    const int n_fuse = ggml_metal_op_mul_mat_id_impl(ctx, idx);

    GGML_ASSERT(ggml_get_src_scale(op, 0) == nullptr || n_fuse == 1);

    ggml_metal_op_mul_mat_scale(ctx, op);

    return n_fuse;
}

int ggml_metal_op_add_id(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);

    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[2]->type == GGML_TYPE_I32);
    GGML_ASSERT(op->type         == GGML_TYPE_F32);

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    ggml_metal_kargs_add_id args = {
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb11 =*/ nb11,
        /*.nb21 =*/ nb21,
    };

    auto pipeline = ggml_metal_library_get_pipeline_base(lib, GGML_OP_ADD_ID);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         4);

    const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne00);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, 1, nth, 1, 1);

    return 1;
}

bool ggml_metal_op_flash_attn_ext_use_vec(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    const int64_t ne00 = op->src[0]->ne[0]; // head size
    const int64_t ne01 = op->src[0]->ne[1]; // batch size

    // use vec kernel if the batch size is small and if the head size is supported
    return (ne01 < 20) && (ne00 % 32 == 0);
}

static ggml_type ggml_metal_op_flash_attn_ext_kv_type(const ggml_tensor * op);

static bool ggml_metal_op_flash_attn_ext_use_tensor(const ggml_tensor * op, bool has_tensor) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    if (!has_tensor || ggml_metal_op_flash_attn_ext_use_vec(op)) {
        return false;
    }

    const int64_t ne01 = op->src[0]->ne[1];
    const int64_t ne02 = op->src[0]->ne[2];
    const int64_t ne03 = op->src[0]->ne[3];

    const int64_t dk = op->src[1]->ne[0];
    const int64_t dv = op->src[2]->ne[0];

    const bool dk_dv_ok = (dk == 64  && dv == 64)  ||
                          (dk == 128 && dv == 128) ||
                          (dk == 192 && dv == 128) ||
                          (dk == 256 && dv == 256) ||
                          (dk == 512 && dv == 512) ||
                          (dk == 576 && dv == 512);

    if (!dk_dv_ok) {
        return false;
    }

    // large heads use fewer queries per threadgroup, so that the queries fit in threadgroup memory
    const int64_t nqptg = dk >= 512 ? OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE : OP_FLASH_ATTN_EXT_TENSOR_NQPSG;

    // few heads and small batches do not fill the GPU - the 8x8 simdgroup kernel is faster there
    // TODO: tune per device
    if (((ne01 + nqptg - 1)/nqptg)*ne02*ne03*dk < 8192) {
        return false;
    }

    const ggml_type kv_type = ggml_metal_op_flash_attn_ext_kv_type(op);
    if (kv_type != GGML_TYPE_F16 && kv_type != GGML_TYPE_BF16) {
        return false;
    }

    // with kv_rows, the attention runs over the compacted row lists (padded to 256), not over the cache
    const int64_t ne11_attn = op->src[5] ? op->src[5]->ne[0] : op->src[1]->ne[1];

    return ne11_attn % OP_FLASH_ATTN_EXT_TENSOR_NCPSG == 0;
}

// returns the n_kv_max hint if the sparse path is available for this op, or 0 otherwise
// the mask (src[3]) remains the single source of truth: finite entries are the valid KV positions,
// n_kv_max is only an upper bound on their number per mask row, used to size the index lists
static int ggml_metal_op_flash_attn_ext_n_kv_max_sparse(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    // K/V row lists are handled by the dense kernels, not by the sparse path
    if (op->src[5] != nullptr) {
        return 0;
    }

    int32_t n_kv_max = 0;
    memcpy(&n_kv_max, ((const int32_t *) op->op_params) + 4, sizeof(n_kv_max));

    if (n_kv_max <= 0) {
        return 0;
    }

    // the sparse indices are gathered from the mask
    if (!op->src[3]) {
        return 0;
    }

    // bound the size of the index lists
    if (n_kv_max > 4096) {
        return 0;
    }

    // vec kernel instantiations exist for these (type, dk, dv) combinations only
    const int64_t dk = op->src[1]->ne[0];
    const int64_t dv = op->src[2]->ne[0];

    const bool dk_dv_ok = (dk == 32  && dv == 32)  ||
                          (dk == 64  && dv == 64)  ||
                          (dk == 96  && dv == 96)  ||
                          (dk == 96  && dv == 64)  ||
                          (dk == 128 && dv == 128) ||
                          (dk == 128 && dv == 96)  ||
                          (dk == 192 && dv == 128) ||
                          (dk == 192 && dv == 192) ||
                          (dk == 256 && dv == 256) ||
                          (dk == 320 && dv == 256) ||
                          (dk == 512 && dv == 512) ||
                          (dk == 576 && dv == 512);

    if (!dk_dv_ok) {
        return 0;
    }

    switch (op->src[1]->type) {
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F32:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
            break;
        default:
            return 0;
    }

    return n_kv_max;
}

// in some models (e.g. MLA-based), V is a view of K (the first ne20 elements of each K row);
// the dequantized V is then a view of the dequantized K and does not need its own dequant or scratch
// - ref: https://github.com/ggml-org/llama.cpp/pull/13435
static bool ggml_metal_op_flash_attn_ext_v_is_view_of_k(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    const ggml_tensor * K = op->src[1];
    const ggml_tensor * V = op->src[2];

    return V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));
}

// the type of the K/V buffer that the flash attention kernels read
static ggml_type ggml_metal_op_flash_attn_ext_kv_type(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    const ggml_type type = op->src[1]->type;

    if (!ggml_is_quantized(type)) {
        return type;
    }

    const bool has_rows = op->src[5] != nullptr;
    const bool rows_gather = has_rows && !ggml_metal_op_flash_attn_ext_use_vec(op);

    if (rows_gather) {
        return GGML_TYPE_F16;
    }

    // the sparse path dequantizes the KV inline in the vec kernel
    if (ggml_metal_op_flash_attn_ext_n_kv_max_sparse(op) != 0) {
        return type;
    }

    // depending on compute/bandwidth ratio, dequant to f16 kv is not always beneficial
    // ref: https://github.com/ggml-org/llama.cpp/pull/27390#issuecomment-5355152767
    // TODO: tune per device
    // large heads need the upfront dequant to fit the non-vec threadgroup memory
    if (op->src[0]->ne[1] < 32 &&
        (op->src[0]->ne[0] < 512 || ggml_metal_op_flash_attn_ext_use_vec(op))) {
        return type;
    }

    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
            return GGML_TYPE_F16;
        default:
            return type;
    }
}

static bool ggml_metal_op_flash_attn_ext_dequant_kv(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    return ggml_is_quantized(op->src[1]->type) &&
        ggml_metal_op_flash_attn_ext_kv_type(op) == GGML_TYPE_F16;
}

// size of the F16 dequantized K tensor; the dequantized V tensor follows it in the same scratch buffer
static size_t ggml_metal_op_flash_attn_ext_kv_f16_k_size(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);

    return GGML_PAD(sizeof(ggml_fp16_t)*(size_t) ne10*ne11*ne12*ne13, 16);
}

size_t ggml_metal_op_flash_attn_ext_extra_pad(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne3, op->src[3], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb3, op->src[3], nb);

    size_t res = 0;

    const bool has_mask = op->src[3] != nullptr;

    // the KV strides below must match the ones used by ggml_metal_op_flash_attn_ext
    const bool has_rows = op->src[5] != nullptr;
    const bool rows_gather = has_rows && !ggml_metal_op_flash_attn_ext_use_vec(op);
    const bool dequant_kv = ggml_metal_op_flash_attn_ext_dequant_kv(op);
    const ggml_type kv_type = dequant_kv ? GGML_TYPE_F16 : op->src[1]->type;

    // note: when V is a view of K, the compact V is read from the compact K with K's row stride
    const bool v_is_view_of_k = (rows_gather || dequant_kv) && ggml_metal_op_flash_attn_ext_v_is_view_of_k(op);
    uint64_t nb11_pad = nb11;
    uint64_t nb21_pad = nb21;

    if (rows_gather || dequant_kv) {
        nb11_pad = ggml_row_size(kv_type, ne10);
        nb21_pad = ggml_row_size(kv_type, v_is_view_of_k ? ne10 : ne20);
    }

    const int64_t n_kv_pad = has_rows ? ne03 : ne13;

    // note: the non-vec kernel requires more extra memory, so always reserve for it
    GGML_ASSERT(OP_FLASH_ATTN_EXT_NCPSG >= OP_FLASH_ATTN_EXT_VEC_NCPSG);

    //if (ggml_metal_op_flash_attn_ext_use_vec(op)) {
    if (false) {
        // note: always reserve the padding space to avoid graph reallocations
        //const bool has_kvpad = ne11 % OP_FLASH_ATTN_EXT_VEC_NCPSG != 0;
        const bool has_kvpad = true;

        if (has_kvpad) {
            res += OP_FLASH_ATTN_EXT_VEC_NCPSG*(
                nb11_pad*ne12*n_kv_pad +
                nb21_pad*ne22*n_kv_pad +
                (has_mask ? ggml_type_size(GGML_TYPE_F16)*ne31*ne32*ne33 : 0));
        }
    } else {
        //const bool has_kvpad = ne11 % OP_FLASH_ATTN_EXT_NCPSG != 0;
        const bool has_kvpad = true;

        if (has_kvpad) {
            res += OP_FLASH_ATTN_EXT_NCPSG*(
                nb11_pad*ne12*n_kv_pad +
                nb21_pad*ne22*n_kv_pad +
                (has_mask ? ggml_type_size(GGML_TYPE_F16)*ne31*ne32*ne33 : 0));
        }
    }

    return res;
}

size_t ggml_metal_op_flash_attn_ext_extra_blk(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
  //GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
  //GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
  //GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
  //GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
  //GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne3, op->src[3], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb3, op->src[3], nb);

    size_t res = 0;

    const bool has_mask = op->src[3] != nullptr;

    if (!has_mask) {
        return res;
    }

    const bool is_vec = ggml_metal_op_flash_attn_ext_use_vec(op);

    // this optimization is not useful for the vector kernels
    // note: always reserve the blk buffer to avoid graph reallocations
    //if (is_vec) {
    //    return res;
    //}

    const int nqptg = is_vec ? OP_FLASH_ATTN_EXT_VEC_NQPSG : OP_FLASH_ATTN_EXT_NQPSG;
    const int ncpsg = is_vec ? OP_FLASH_ATTN_EXT_VEC_NCPSG : OP_FLASH_ATTN_EXT_NCPSG;

    const int64_t ne1 = (ne01 + nqptg - 1)/nqptg;
    const int64_t ne0 = (ne30 + ncpsg - 1)/ncpsg;

    res += GGML_PAD(ggml_type_size(GGML_TYPE_I8)*ne0*ne1*ne32*ne33, 32);

    return res;
}

size_t ggml_metal_op_flash_attn_ext_extra_tmp(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
  //GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
  //GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
  //GGML_TENSOR_LOCALS( int32_t, ne3, op->src[3], ne);
  //GGML_TENSOR_LOCALS(uint64_t, nb3, op->src[3], nb);

    size_t res = 0;

    // note: always reserve the temp buffer to avoid graph reallocations
    if (true) {
        const int64_t nwg = 32;
        const int64_t ne01_max = std::min(ne01, 32);

        // temp buffer for writing the results from each workgroup
        // - ne20: the size of the Value head
        // -  + 2: the S and M values for each intermediate result
        res += ggml_type_size(GGML_TYPE_F32)*(ne01_max*ne02*ne03*nwg*(ne20 + 2));
    }

    return res;
}

size_t ggml_metal_op_flash_attn_ext_extra_kv_f16(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    if (!ggml_is_quantized(op->src[1]->type)) {
        return 0;
    }

    // the sparse path dequantizes the KV inline for all batch sizes
    if (ggml_metal_op_flash_attn_ext_n_kv_max_sparse(op) != 0) {
        return 0;
    }

    // note: always reserve the temp buffer for quantized KV on the dense path to avoid graph reallocations

    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);

    const size_t k_size = ggml_metal_op_flash_attn_ext_kv_f16_k_size(op);

    // when V is a view of K, the dequantized V is a view of the dequantized K
    const bool v_is_view_of_k = ggml_metal_op_flash_attn_ext_v_is_view_of_k(op);
    if (v_is_view_of_k) {
        return k_size;
    }

    const size_t v_size = GGML_PAD(sizeof(ggml_fp16_t)*(size_t) ne20*ne21*ne22*ne23, 16);

    return k_size + v_size;
}

// size of the sparse index lists: one list of KV indices per mask row,
// padded with -1 up to a multiple of OP_FLASH_ATTN_EXT_VEC_NCPSG
size_t ggml_metal_op_flash_attn_ext_extra_idx(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    GGML_TENSOR_LOCALS( int32_t, ne3, op->src[3], ne);

    const int n_kv_max = ggml_metal_op_flash_attn_ext_n_kv_max_sparse(op);

    if (n_kv_max <= 0) {
        return 0;
    }

    const int n_kv_max_padded = GGML_PAD(n_kv_max, OP_FLASH_ATTN_EXT_VEC_NCPSG);

    return GGML_PAD(sizeof(int32_t)*(size_t) n_kv_max_padded*ne31*ne32*ne33, 16);
}

// size of the contiguous buffers holding the K/V rows referenced by the kv_rows lists
size_t ggml_metal_op_flash_attn_ext_extra_rows(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    const ggml_tensor * kv_rows = op->src[5];

    if (!kv_rows || ggml_metal_op_flash_attn_ext_use_vec(op)) {
        return 0;
    }

    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);

    const int64_t n_rows   = kv_rows->ne[0];
    const int64_t n_slices = kv_rows->ne[1];

    // note: when V is a view of K, the gathered V is read from the gathered K, so only K is gathered
    const bool v_is_view_of_k = ggml_metal_op_flash_attn_ext_v_is_view_of_k(op);

    const ggml_type kv_type = ggml_metal_op_flash_attn_ext_kv_type(op);

    const size_t k_size = GGML_PAD(ggml_row_size(kv_type, ne10)*(size_t) n_rows*ne12*n_slices, 16);
    const size_t v_size = v_is_view_of_k ? 0 : GGML_PAD(ggml_row_size(kv_type, ne20)*(size_t) n_rows*ne22*n_slices, 16);

    return k_size + v_size;
}

int ggml_metal_op_flash_attn_ext(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    if (op->src[1]->type == GGML_TYPE_OSCAR2 ||
        op->src[1]->type == GGML_TYPE_TQ2_QJL ||
        op->src[1]->type == GGML_TYPE_TQ3_QJL) {
        float kiln_scale = 1.0f;
        memcpy(&kiln_scale, ((const int32_t *) op->op_params) + 0, sizeof(kiln_scale));
        if (ggml_metal_kiln_apple_fattn_decode(ctx->dev, enc, op,
                                               ggml_metal_get_buffer_id(op->src[0]),
                                               ggml_metal_get_buffer_id(op->src[1]),
                                               ggml_metal_get_buffer_id(op->src[2]),
                                               ggml_metal_get_buffer_id(op),
                                               kiln_scale)) {
            return 1;
        }
    }

    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx->dev);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne3, op->src[3], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb3, op->src[3], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS( int32_t, nb,  op,         nb);

    GGML_ASSERT(ne00 % 4 == 0);

    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[1]->type == op->src[2]->type);

    //GGML_ASSERT(ggml_are_same_shape (src1, src2));
    GGML_ASSERT(ne11 == ne21);
    GGML_ASSERT(ne12 == ne22);

    GGML_ASSERT(!op->src[3] || op->src[3]->type == GGML_TYPE_F16);
    GGML_ASSERT(!op->src[3] || op->src[3]->ne[1] >= op->src[0]->ne[1] &&
            "the Flash-Attention Metal kernel requires the mask to be at least n_queries big");

    // K/V row lists (ggml_flash_attn_ext_rows): src[5] holds one list of cache rows per q slice
    // the attention loops then run over the mask columns and read K/V rows through the lists
    const ggml_tensor * kv_rows = op->src[5];
    const bool has_rows = kv_rows != nullptr;

    GGML_ASSERT(!has_rows || (kv_rows->type == GGML_TYPE_I32 && ggml_is_contiguous(kv_rows)));
    GGML_ASSERT(!has_rows || (kv_rows->ne[1] == ne03 && kv_rows->ne[2] == 1 && kv_rows->ne[3] == 1));
    GGML_ASSERT(!has_rows || op->src[3]);

    // the loop bound over the mask columns / K/V row lists
    const int64_t ne11_attn = has_rows ? kv_rows->ne[0] : ne11;

    // with kv_rows the pad buffer holds one gathered copy per q slice, not one per cache stream
    const int64_t ne_12_3_attn = has_rows ? ne03 : ne13;

    // the vec path gathers the rows of the partial last chunk with the pad kernel
    const bool pad_gather_rows = has_rows && ggml_metal_op_flash_attn_ext_use_vec(op);

    float scale;
    float max_bias;
    float logit_softcap;

    memcpy(&scale,         ((const int32_t *) op->op_params) + 0, sizeof(scale));
    memcpy(&max_bias,      ((const int32_t *) op->op_params) + 1, sizeof(max_bias));
    memcpy(&logit_softcap, ((const int32_t *) op->op_params) + 2, sizeof(logit_softcap));

    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    const bool has_mask  = op->src[3] != NULL;
    const bool has_sinks = op->src[4] != NULL;

    GGML_ASSERT(!has_rows || has_mask);
    const bool has_bias  = max_bias != 0.0f;
    const bool has_scap  = logit_softcap != 0.0f;
    const uint32_t sinks_stride = (has_sinks && op->src[4]->ne[1] > 1)
        ? (uint32_t) (op->src[4]->nb[1] / sizeof(float))
        : 0u;

    const uint32_t n_head      = op->src[0]->ne[2];
    const  int32_t n_head_log2 = 1u << (uint32_t) floorf(log2f((float) n_head));

    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    GGML_ASSERT(ne01 < 65536);

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_src1 = ggml_metal_get_buffer_id(op->src[1]);
    ggml_metal_buffer_id bid_src2 = ggml_metal_get_buffer_id(op->src[2]);
    ggml_metal_buffer_id bid_src3 = has_mask  ? ggml_metal_get_buffer_id(op->src[3]) : bid_src0;
    ggml_metal_buffer_id bid_src4 = has_sinks ? ggml_metal_get_buffer_id(op->src[4]) : bid_src0;

    ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(op);

    ggml_metal_buffer_id bid_pad = bid_dst;
    bid_pad.offs += ggml_nbytes(op);

    ggml_metal_buffer_id bid_blk = bid_pad;
    bid_blk.offs += ggml_metal_op_flash_attn_ext_extra_pad(op);

    ggml_metal_buffer_id bid_tmp = bid_blk;
    bid_tmp.offs += ggml_metal_op_flash_attn_ext_extra_blk(op);

    ggml_metal_buffer_id bid_kv_f16 = bid_tmp;
    bid_kv_f16.offs += ggml_metal_op_flash_attn_ext_extra_tmp(op);

    // sparse path: gather the finite mask entries into index lists and run the vec kernels over them
    const int n_kv_max_sparse = ggml_metal_op_flash_attn_ext_n_kv_max_sparse(op);
    const bool use_sparse = n_kv_max_sparse > 0;
    const int n_kv_max_padded = use_sparse ? GGML_PAD(n_kv_max_sparse, OP_FLASH_ATTN_EXT_VEC_NCPSG) : 0;

    const bool use_vec = ggml_metal_op_flash_attn_ext_use_vec(op);

    // with kv_rows, the non-vec path gathers the referenced rows into a contiguous buffer of the
    // attention type - quantized KV is first dequantized with the F16 pass
    const bool rows_gather = has_rows && !use_vec;

    // the vec kernels dequantize the KV inline; no need for the F16 dequant pass in the sparse path
    const bool dequant_kv = ggml_metal_op_flash_attn_ext_dequant_kv(op);
    const ggml_type kv_type = dequant_kv ? GGML_TYPE_F16 : op->src[1]->type;

    ggml_metal_buffer_id bid_idx = bid_kv_f16;
    bid_idx.offs += ggml_metal_op_flash_attn_ext_extra_kv_f16(op);

    // contiguous K/V buffers holding the rows referenced by the kv_rows lists
    ggml_metal_buffer_id bid_rows = bid_idx;
    bid_rows.offs += ggml_metal_op_flash_attn_ext_extra_idx(op);

    ggml_metal_buffer_id bid_k = bid_src1;
    ggml_metal_buffer_id bid_v = bid_src2;

    uint64_t nb10_attn = nb10;
    uint64_t nb11_attn = nb11;
    uint64_t nb12_attn = nb12;
    uint64_t nb13_attn = nb13;
    uint64_t nb20_attn = nb20;
    uint64_t nb21_attn = nb21;
    uint64_t nb22_attn = nb22;
    uint64_t nb23_attn = nb23;

    if (dequant_kv) {
        assert(ggml_metal_op_flash_attn_ext_extra_kv_f16(op) != 0);

        const bool v_is_view_of_k = ggml_metal_op_flash_attn_ext_v_is_view_of_k(op);

        const int64_t nblocks1_64 = (ne10/ggml_blck_size(op->src[1]->type))*(int64_t) ne11*ne12*ne13;
        GGML_ASSERT(nblocks1_64 <= INT32_MAX);
        const int32_t nblocks1 = nblocks1_64;

        ggml_metal_buffer_id bid_v_f16 = bid_kv_f16;
        bid_v_f16.offs += ggml_metal_op_flash_attn_ext_kv_f16_k_size(op);

        auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_kv_f16(lib, op);
        const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline0), 256);

        // K
        ggml_metal_kargs_flash_attn_ext_kv_f16 args_k = {
            /*.ne0    =*/ ne10,
            /*.ne1    =*/ ne11,
            /*.ne2    =*/ ne12,
            /*.ne3    =*/ ne13,
            /*.nb0    =*/ nb10,
            /*.nb1    =*/ nb11,
            /*.nb2    =*/ nb12,
            /*.nb3    =*/ nb13,
            /*.nblocks =*/ nblocks1,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline0);
        ggml_metal_encoder_set_bytes   (enc, &args_k, sizeof(args_k), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src1,        1);
        ggml_metal_encoder_set_buffer  (enc, bid_kv_f16, 2);

        ggml_metal_encoder_dispatch_threadgroups(enc, (nblocks1 + nth - 1)/nth, 1, 1, nth, 1, 1);

        // V (skip when V is a view of K: the dequantized V is a view of the dequantized K)
        if (!v_is_view_of_k) {
            const int64_t nblocks2_64 = (ne20/ggml_blck_size(op->src[2]->type))*(int64_t) ne21*ne22*ne23;
            GGML_ASSERT(nblocks2_64 <= INT32_MAX);
            const int32_t nblocks2 = nblocks2_64;

            ggml_metal_kargs_flash_attn_ext_kv_f16 args_v = {
                /*.ne0    =*/ ne20,
                /*.ne1    =*/ ne21,
                /*.ne2    =*/ ne22,
                /*.ne3    =*/ ne23,
                /*.nb0    =*/ nb20,
                /*.nb1    =*/ nb21,
                /*.nb2    =*/ nb22,
                /*.nb3    =*/ nb23,
                /*.nblocks =*/ nblocks2,
            };

            ggml_metal_encoder_set_pipeline(enc, pipeline0);
            ggml_metal_encoder_set_bytes   (enc, &args_v, sizeof(args_v), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src2,        1);
            ggml_metal_encoder_set_buffer  (enc, bid_v_f16,       2);

            ggml_metal_encoder_dispatch_threadgroups(enc, (nblocks2 + nth - 1)/nth, 1, 1, nth, 1, 1);
        }

        // the pad and attention kernels read the dequantized KV
        ggml_metal_op_concurrency_reset(ctx);

        bid_k = bid_kv_f16;
        bid_v = v_is_view_of_k ? bid_k : bid_v_f16;

        // contiguous F16 layout of the dequantized K
        nb10_attn = sizeof(ggml_fp16_t);
        nb11_attn = nb10_attn*ne10;
        nb12_attn = nb11_attn*ne11;
        nb13_attn = nb12_attn*ne12;

        // if V is a view of K, the dequantized V is read from the dequantized K with K's strides
        if (v_is_view_of_k) {
            nb20_attn = nb10_attn;
            nb21_attn = nb11_attn;
            nb22_attn = nb12_attn;
            nb23_attn = nb13_attn;
        } else {
            // contiguous F16 layout of the dequantized V
            nb20_attn = sizeof(ggml_fp16_t);
            nb21_attn = nb20_attn*ne20;
            nb22_attn = nb21_attn*ne21;
            nb23_attn = nb22_attn*ne22;
        }
    }

    if (rows_gather) {
        assert(ggml_metal_op_flash_attn_ext_extra_rows(op) != 0);

        const bool v_is_view_of_k = ggml_metal_op_flash_attn_ext_v_is_view_of_k(op);

        GGML_ASSERT(ne20 % 4 == 0);

        const size_t k_size = GGML_PAD(ggml_row_size(kv_type, ne10)*(size_t) ne11_attn*ne12*ne03, 16);

        ggml_metal_kargs_flash_attn_ext_rows args0 = {
            /*.ne11    =*/ (int32_t) ne11_attn,
            /*.ne_12_2 =*/ ne12,
            /*.ne10    =*/ ne10,
            /*.ne20    =*/ v_is_view_of_k ? 0 : ne20, // the gathered V is a view of the gathered K
            /*.v_off   =*/ k_size,
            /*.nb11    =*/ nb11_attn,
            /*.nb12    =*/ nb12_attn,
            /*.nb21    =*/ nb21_attn,
            /*.nb22    =*/ nb22_attn,
        };

        auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_rows(lib, op, kv_type);
        const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline0), 64);

        ggml_metal_encoder_set_pipeline(enc, pipeline0);
        ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_k, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_v, 2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(kv_rows), 3);
        ggml_metal_encoder_set_buffer  (enc, bid_rows, 4);

        ggml_metal_encoder_dispatch_threadgroups(enc, ne11_attn, ne03, 1, nth, 1, 1);

        ggml_metal_op_concurrency_reset(ctx);

        // compact layout of the gathered rows: [DK, n_rows, n_head_kv, n_streams]
        bid_k = bid_rows;

        nb10_attn = ggml_type_size(kv_type);
        nb11_attn = nb10_attn*ne10;
        nb12_attn = nb11_attn*ne11_attn;
        nb13_attn = nb12_attn*ne12;

        // if V is a view of K, the gathered V is read from the gathered K with K's strides
        if (v_is_view_of_k) {
            bid_v = bid_k;

            nb20_attn = nb10_attn;
            nb21_attn = nb11_attn;
            nb22_attn = nb12_attn;
            nb23_attn = nb13_attn;
        } else {
            bid_v = bid_rows;
            bid_v.offs += k_size;

            nb20_attn = ggml_type_size(kv_type);
            nb21_attn = nb20_attn*ne20;
            nb22_attn = nb21_attn*ne11_attn;
            nb23_attn = nb22_attn*ne22;
        }
    } else if (has_rows) {
        // the row lists select the rows from the K/V cache shared by all slices
        nb13_attn = 0;
        nb23_attn = 0;
    }

    const bool want_fa_nax_f16 =
        !use_sparse && !has_rows &&
        ggml_metal_library_has_tensor(lib) &&
        kv_type == GGML_TYPE_F16 &&
        ne03 == 1 && (ne01 % 128 == 0) && ne01 >= 128 &&
        ((ne20 * ne02) % 64 == 0) &&
        ((ne00 == 64  && ne20 == 64)  ||
         (ne00 == 80  && ne20 == 80)  ||
         (ne00 == 96  && ne20 == 96)  ||
         (ne00 == 112 && ne20 == 112) ||
         (ne00 == 128 && ne20 == 128) ||
         (ne00 == 192 && ne20 == 128) ||
         (ne00 == 256 && ne20 == 256)) &&
        idx + 1 < ctx->n_nodes() &&
        ctx->node(idx + 1)->op == GGML_OP_MUL_MAT &&
        ctx->node(idx + 1)->src[1] != nullptr &&
        (ctx->node(idx + 1)->src[1] == op ||
         (ctx->node(idx + 1)->src[1]->view_src == op &&
          ctx->node(idx + 1)->src[1]->view_offs == 0 &&
          ggml_is_contiguous(ctx->node(idx + 1)->src[1]))) &&
        ggml_metal_op_mul_mat_use_f16_cast(ctx->node(idx + 1));

    if (!use_sparse && !want_fa_nax_f16 && ggml_metal_op_flash_attn_ext_use_tensor(op, props_dev->has_tensor)) {
        // tensor API kernel
        const int nqptg = ne00 >= 512 ? OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE : OP_FLASH_ATTN_EXT_TENSOR_NQPSG; // queries per threadgroup
        const int ncpsg = OP_FLASH_ATTN_EXT_TENSOR_NCPSG; // cache values per threadgroup
        const int nsg   = OP_FLASH_ATTN_EXT_TENSOR_NSG;

        if (has_mask) {
            assert(ggml_metal_op_flash_attn_ext_extra_blk(op) != 0);

            ggml_metal_kargs_flash_attn_ext_blk args0 = {
                /*.ne01 =*/ ne01,
                /*.ne30 =*/ ne30,
                /*.ne31 =*/ ne31,
                /*.ne32 =*/ ne32,
                /*.ne33 =*/ ne33,
                /*.nb31 =*/ nb31,
                /*.nb32 =*/ nb32,
                /*.nb33 =*/ nb33,
            };

            auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_blk(lib, op, nqptg, ncpsg);

            ggml_metal_encoder_set_pipeline(enc, pipeline0);
            ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src3, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_blk,  2);

            const int32_t nblk1 = ((ne01 + nqptg - 1)/nqptg);
            const int32_t nblk0 = ((ne30 + ncpsg - 1)/ncpsg);

            ggml_metal_encoder_dispatch_threadgroups(enc, nblk0, nblk1, ne32*ne33, 32, 1, 1);

            ggml_metal_op_concurrency_reset(ctx);
        }

        const int32_t ns10 = nb11_attn/nb10_attn;
        const int32_t ns20 = nb21_attn/nb20_attn;

        ggml_metal_kargs_flash_attn_ext args = {
            /*.ne01          =*/ ne01,
            /*.ne02          =*/ ne02,
            /*.ne03          =*/ ne03,
            /*.nb01          =*/ nb01,
            /*.nb02          =*/ nb02,
            /*.nb03          =*/ nb03,
            /*.ne11          =*/ (int32_t) ne11_attn,
            /*.ne_12_2       =*/ ne12,
            /*.ne_12_3       =*/ has_rows ? ne03 : ne13, // the gathered K/V holds one copy per stream
            /*.ns10          =*/ ns10,
            /*.nb11          =*/ nb11_attn,
            /*.nb12          =*/ nb12_attn,
            /*.nb13          =*/ nb13_attn,
            /*.ns20          =*/ ns20,
            /*.nb21          =*/ nb21_attn,
            /*.nb22          =*/ nb22_attn,
            /*.nb23          =*/ nb23_attn,
            /*.ne31          =*/ ne31,
            /*.ne32          =*/ ne32,
            /*.ne33          =*/ ne33,
            /*.nb31          =*/ nb31,
            /*.nb32          =*/ nb32,
            /*.nb33          =*/ nb33,
            /*.ne1           =*/ ne1,
            /*.ne2           =*/ ne2,
            /*.ne3           =*/ ne3,
            /*.scale         =*/ scale,
            /*.max_bias      =*/ max_bias,
            /*.m0            =*/ m0,
            /*.m1            =*/ m1,
            /*.n_head_log2   =*/ n_head_log2,
            /*.logit_softcap =*/ logit_softcap,
            /*.sinks_stride  =*/ sinks_stride,
        };

        // shared memory layout: queries (16-bit), scores (float), probabilities (16-bit), row scale (float), rescale flag (int)
        const size_t smem = GGML_PAD(nqptg*ne00*sizeof(ggml_fp16_t) + nqptg*ncpsg*(sizeof(float) + sizeof(ggml_fp16_t)) + nqptg*sizeof(float) + sizeof(int32_t), 16);

        auto pipeline = ggml_metal_library_get_pipeline_flash_attn_ext_tensor(lib, op, has_mask, has_sinks, has_bias, has_scap, kv_type);

        GGML_ASSERT(nsg*32 <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
        GGML_ASSERT(smem <= props_dev->max_theadgroup_memory_size);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_k,    2);
        ggml_metal_encoder_set_buffer  (enc, bid_v,    3);
        ggml_metal_encoder_set_buffer  (enc, bid_src3, 4);
        ggml_metal_encoder_set_buffer  (enc, bid_src4, 5);
        ggml_metal_encoder_set_buffer  (enc, bid_blk,  6);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  7);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

        ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nqptg - 1)/nqptg, ne02, ne03, 32, nsg, 1);
    } else if (!use_sparse && !ggml_metal_op_flash_attn_ext_use_vec(op)) {
        const bool use_fa_tensor =
            want_fa_nax_f16 ||
            (!has_rows &&
             ggml_metal_library_has_tensor(lib) &&
             kv_type == GGML_TYPE_F16 &&
             ((ne00 == 80  && ne20 == 80)  ||
              (ne00 == 96  && ne20 == 96)  ||
              (ne00 == 112 && ne20 == 112)));

        // 8x8 simdgroup kernel or Newt Metal 4 NAX F16 side-output kernel
        const int nqptg = use_fa_tensor ? 16 : OP_FLASH_ATTN_EXT_NQPSG; // queries per threadgroup
        const int ncpsg = OP_FLASH_ATTN_EXT_NCPSG; // cache values per simdgroup

        GGML_ASSERT(nqptg <= 32);
        GGML_ASSERT(nqptg  % 8  == 0);
        GGML_ASSERT(ncpsg  % 32 == 0);

        bool need_sync = false;

        const bool has_kvpad = ne11_attn % ncpsg != 0;

        if (has_kvpad) {
            assert(ggml_metal_op_flash_attn_ext_extra_pad(op) != 0);

            ggml_metal_kargs_flash_attn_ext_pad args0 = {
                /*.ne11    =*/(int32_t) ne11_attn,
                /*.ne_12_2 =*/ne12,
                /*.ne_12_3 =*/(int32_t) ne_12_3_attn,
                /*.nb11    =*/nb11_attn,
                /*.nb12    =*/nb12_attn,
                /*.nb13    =*/nb13_attn,
                /*.nb21    =*/nb21_attn,
                /*.nb22    =*/nb22_attn,
                /*.nb23    =*/nb23_attn,
                /*.ne31    =*/ne31,
                /*.ne32    =*/ne32,
                /*.ne33    =*/ne33,
                /*.nb31    =*/nb31,
                /*.nb32    =*/nb32,
                /*.nb33    =*/nb33,
            };

            auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_pad(lib, op, has_mask, pad_gather_rows, ncpsg);

            ggml_metal_encoder_set_pipeline(enc, pipeline0);
            ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_k,    1);
            ggml_metal_encoder_set_buffer  (enc, bid_v,    2);
            ggml_metal_encoder_set_buffer  (enc, bid_src3, 3);
            ggml_metal_encoder_set_buffer  (enc, bid_pad,  4);
            ggml_metal_encoder_set_buffer  (enc, pad_gather_rows ? ggml_metal_get_buffer_id(kv_rows) : bid_src0, 5);

            assert(ne12 == ne22);
            assert(ne13 == ne23);

            ggml_metal_encoder_dispatch_threadgroups(enc, ncpsg, std::max(ne12, ne32), std::max<int64_t>(ne_12_3_attn, ne33), 32, 1, 1);

            need_sync = true;
        }

        if (has_mask) {
            const size_t blk_bytes = ggml_metal_op_flash_attn_ext_extra_blk(op);
            assert(blk_bytes != 0);

            const bool can_reuse_blk =
                !has_kvpad &&
                ctx->last_fa_mask == op->src[3] &&
                ctx->last_fa_ne01 == ne01 &&
                ctx->last_fa_ne30 == ne30 &&
                ctx->last_fa_nqptg == nqptg &&
                ctx->last_fa_ncpsg == ncpsg &&
                ctx->last_fa_blk_buf.metal != nullptr &&
                ctx->last_fa_blk_bytes >= blk_bytes;

            if (can_reuse_blk) {
                bid_blk = ctx->last_fa_blk_buf;
                ctx->f16_slot_in_use_mask |= (1 << 2);
            } else {
                ggml_metal_buffer_id bid_blk_cached = ggml_metal_device_get_f16_scratch(ctx->dev, 2, blk_bytes);
                if (bid_blk_cached.metal != nullptr) {
                    if (ctx->f16_slot_in_use_mask & (1 << 2)) {
                        ggml_metal_op_concurrency_reset(ctx);
                    }
                    bid_blk = bid_blk_cached;
                }

                ggml_metal_kargs_flash_attn_ext_blk args0 = {
                    /*.ne01 =*/ ne01,
                    /*.ne30 =*/ ne30,
                    /*.ne31 =*/ ne31,
                    /*.ne32 =*/ ne32,
                    /*.ne33 =*/ ne33,
                    /*.nb31 =*/ nb31,
                    /*.nb32 =*/ nb32,
                    /*.nb33 =*/ nb33,
                };

                auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_blk(lib, op, nqptg, ncpsg);

                ggml_metal_encoder_set_pipeline(enc, pipeline0);
                ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
                ggml_metal_encoder_set_buffer  (enc, bid_src3, 1);
                ggml_metal_encoder_set_buffer  (enc, bid_blk,  2);

                const int32_t nblk1 = ((ne01 + nqptg - 1)/nqptg);
                const int32_t nblk0 = ((ne30 + ncpsg - 1)/ncpsg);

                ggml_metal_encoder_dispatch_threadgroups(enc, nblk0, nblk1, ne32*ne33, 32, 1, 1);

                need_sync = true;

                if (bid_blk_cached.metal != nullptr && !has_kvpad) {
                    ctx->last_fa_mask       = op->src[3];
                    ctx->last_fa_mask_buf   = bid_src3;
                    ctx->last_fa_mask_bytes = ggml_nbytes(op->src[3]);
                    ctx->last_fa_ne01       = ne01;
                    ctx->last_fa_ne30       = ne30;
                    ctx->last_fa_nqptg      = nqptg;
                    ctx->last_fa_ncpsg      = ncpsg;
                    ctx->last_fa_blk_buf    = bid_blk;
                    ctx->last_fa_blk_bytes  = blk_bytes;
                }
            }
        }

        if (need_sync) {
            ggml_metal_op_concurrency_reset(ctx);
            if (has_mask && ctx->last_fa_blk_buf.metal != nullptr && bid_blk.metal == ctx->last_fa_blk_buf.metal) {
                ctx->f16_slot_in_use_mask |= (1 << 2);
            }
        }

        const int need_scratch = (ggml_is_quantized(kv_type) || kv_type == GGML_TYPE_F8_E4M3) ? 1 : 0;

        // shared memory layout (halfs unless noted):
        //   queries/attn/result: Q*(DK + 2*PAD2(DV,64) + 4*C)
        //   quantized KV scratch: 16*32*NSG (only when need_scratch)
        const int64_t dv_pad = GGML_PAD(ne20, 64);

        auto fa_smem = [&](int32_t nsg) -> size_t {
            const size_t smem_half = nqptg*(ne00 + 2*dv_pad + 4*ncpsg) + need_scratch*(16*32*nsg);
            return GGML_PAD(smem_half*sizeof(ggml_fp16_t), 16);
        };

        // simdgroups per threadgroup (a.k.a. warps)
        int32_t nsg = use_fa_tensor ? 4 : (ne00 >= 512 ? 8 : 4);

        // the quantized KV scratch can exceed the threadgroup limit for large heads
        if (!use_fa_tensor && fa_smem(nsg) > props_dev->max_theadgroup_memory_size) {
            nsg = 4;
        }

        const size_t smem = use_fa_tensor
            ? GGML_PAD((size_t) nqptg * ((size_t) ne00 * sizeof(ggml_fp16_t) + (size_t) ncpsg * (sizeof(float) + sizeof(ggml_fp16_t)) + (size_t) ne20 * sizeof(float)), 16)
            : fa_smem(nsg);

        const int32_t ns10 = nb11_attn/nb10_attn;
        const int32_t ns20 = nb21_attn/nb20_attn;

        ggml_metal_kargs_flash_attn_ext args = {
            /*.ne01          =*/ ne01,
            /*.ne02          =*/ ne02,
            /*.ne03          =*/ ne03,
            /*.nb01          =*/ nb01,
            /*.nb02          =*/ nb02,
            /*.nb03          =*/ nb03,
            /*.ne11          =*/ (int32_t) ne11_attn,
            /*.ne_12_2       =*/ ne12,
            /*.ne_12_3       =*/ has_rows ? ne03 : ne13, // the gathered K/V holds one copy per stream
            /*.ns10          =*/ ns10,
            /*.nb11          =*/ nb11_attn,
            /*.nb12          =*/ nb12_attn,
            /*.nb13          =*/ nb13_attn,
            /*.ns20          =*/ ns20,
            /*.nb21          =*/ nb21_attn,
            /*.nb22          =*/ nb22_attn,
            /*.nb23          =*/ nb23_attn,
            /*.ne31          =*/ ne31,
            /*.ne32          =*/ ne32,
            /*.ne33          =*/ ne33,
            /*.nb31          =*/ nb31,
            /*.nb32          =*/ nb32,
            /*.nb33          =*/ nb33,
            /*.ne1           =*/ ne1,
            /*.ne2           =*/ ne2,
            /*.ne3           =*/ ne3,
            /*.scale         =*/ scale,
            /*.max_bias      =*/ max_bias,
            /*.m0            =*/ m0,
            /*.m1            =*/ m1,
            /*.n_head_log2   =*/ n_head_log2,
            /*.logit_softcap =*/ logit_softcap,
            /*.sinks_stride  =*/ sinks_stride,
        };

        const bool fa_write_f16 = want_fa_nax_f16;

        ggml_metal_buffer_id bid_fa_f16 = bid_dst;
        size_t fa_f16_bytes = 0;
        int fa_f16_slot = -1;
        if (fa_write_f16) {
            fa_f16_bytes = ggml_metal_op_mul_mat_extra_tmp(ctx->node(idx + 1));
            bid_fa_f16   = ggml_metal_op_alloc_f16_scratch(ctx, fa_f16_bytes, fa_f16_slot);
            GGML_ASSERT(bid_fa_f16.metal != nullptr);
        }

        auto pipeline = use_fa_tensor
            ? ggml_metal_library_get_pipeline_flash_attn_ext_tensor_f16(lib, op, has_mask, has_sinks, has_bias, has_scap, has_kvpad, fa_write_f16, ns10, ns20)
            : ggml_metal_library_get_pipeline_flash_attn_ext(lib, op, has_mask, has_sinks, has_bias, has_scap, has_kvpad, nsg, kv_type, ns10, ns20);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_k,    2);
        ggml_metal_encoder_set_buffer  (enc, bid_v,    3);
        ggml_metal_encoder_set_buffer  (enc, bid_src3, 4);
        ggml_metal_encoder_set_buffer  (enc, bid_src4, 5);
        ggml_metal_encoder_set_buffer  (enc, bid_pad,  6);
        ggml_metal_encoder_set_buffer  (enc, bid_blk,  7);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  8);
        if (use_fa_tensor) {
            ggml_metal_encoder_set_buffer(enc, bid_fa_f16, 9);
        }

        GGML_ASSERT(smem <= props_dev->max_theadgroup_memory_size);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

        ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nqptg - 1)/nqptg, ne02, ne03, 32, nsg, 1);
        if (fa_write_f16) {
            ctx->last_mm_src1           = op;
            ctx->last_mm_src1_buf       = bid_dst;
            ctx->last_mm_src1_bytes     = ggml_nbytes(op);
            ctx->last_mm_src1_f16       = bid_fa_f16;
            ctx->last_mm_src1_f16_bytes = fa_f16_bytes;
            ctx->last_mm_src1_slot      = fa_f16_slot;
        }
    } else {
        // vec kernel
        // sparse: the index lists are per query row, so a threadgroup can share KV with Q == 1 only
        auto cfg = use_sparse
                ? ggml_metal_tuning::fa_vec_baseline_cfg((int) ne00, (int) ne20)
                : ggml_metal_tuning::fa_vec_pick(
                          props_dev->gpu_family,
                          (int) op->src[1]->type,
                          (int) ne00, (int) ne20,   // dk, dv (ne00 == dk for FA)
                          ne11, ne01);

        int nqptg = cfg.Q; // queries per threadgroup

        const int ncpsg = OP_FLASH_ATTN_EXT_VEC_NCPSG; // cache values per simdgroup !! sync with kernel template arguments !!
        const int nhptg = 1;                           // heads per threadgroup

        GGML_ASSERT(nqptg <= 32);
        GGML_ASSERT(nqptg == 1 || nqptg == 2 || nqptg == 4);  // only instantiated Q values
        GGML_ASSERT(ncpsg  % 32 == 0);

        bool need_sync = false;

        const bool has_kvpad = !use_sparse && ne11_attn % ncpsg != 0;

        if (use_sparse) {
            assert(ggml_metal_op_flash_attn_ext_extra_idx(op) != 0);

            GGML_ASSERT(ne30 == ne11);

            ggml_metal_kargs_flash_attn_ext_vec_idx args0 = {
                /*.ne30              =*/ ne30,
                /*.ne31              =*/ ne31,
                /*.ne32              =*/ ne32,
                /*.ne33              =*/ ne33,
                /*.nb31              =*/ nb31,
                /*.nb32              =*/ nb32,
                /*.nb33              =*/ nb33,
                /*.n_kv_max          =*/ n_kv_max_sparse,
                /*.n_kv_max_padded   =*/ n_kv_max_padded,
            };

            auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_vec_idx(lib, op);

            ggml_metal_encoder_set_pipeline(enc, pipeline0);
            ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src3, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_idx,  2);

            int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline0), 256);
            nth = std::max(32, (nth/32)*32);

            ggml_metal_encoder_dispatch_threadgroups(enc, ne31, ne32, ne33, nth, 1, 1);

            need_sync = true;
        }

        if (has_kvpad) {
            assert(ggml_metal_op_flash_attn_ext_extra_pad(op) != 0);

            ggml_metal_kargs_flash_attn_ext_pad args0 = {
                /*.ne11    =*/(int32_t) ne11_attn,
                /*.ne_12_2 =*/ne12,
                /*.ne_12_3 =*/(int32_t) ne_12_3_attn,
                /*.nb11    =*/nb11_attn,
                /*.nb12    =*/nb12_attn,
                /*.nb13    =*/nb13_attn,
                /*.nb21    =*/nb21_attn,
                /*.nb22    =*/nb22_attn,
                /*.nb23    =*/nb23_attn,
                /*.ne31    =*/ne31,
                /*.ne32    =*/ne32,
                /*.ne33    =*/ne33,
                /*.nb31    =*/nb31,
                /*.nb32    =*/nb32,
                /*.nb33    =*/nb33,
            };

            auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_pad(lib, op, has_mask, pad_gather_rows, ncpsg);

            ggml_metal_encoder_set_pipeline(enc, pipeline0);
            ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_k,    1);
            ggml_metal_encoder_set_buffer  (enc, bid_v,    2);
            ggml_metal_encoder_set_buffer  (enc, bid_src3, 3);
            ggml_metal_encoder_set_buffer  (enc, bid_pad,  4);
            ggml_metal_encoder_set_buffer  (enc, pad_gather_rows ? ggml_metal_get_buffer_id(kv_rows) : bid_src0, 5);

            assert(ne12 == ne22);
            assert(ne13 == ne23);

            ggml_metal_encoder_dispatch_threadgroups(enc, ncpsg, std::max(ne12, ne32), std::max<int64_t>(ne_12_3_attn, ne33), 32, 1, 1);

            need_sync = true;
        }

        if (need_sync) {
            ggml_metal_op_concurrency_reset(ctx);
        }

        // note: for simplicity assume the K is larger or equal than V
        GGML_ASSERT(ne10 >= ne20);

        // shared memory layout (halfs unless noted):
        //   queries:      Q*NSG*PAD2(ne00, 128)
        //   attn + mask:  NSG*4*Q*C
        //   results:      2*NSG*Q*PAD2(ne20, 128)
        //   sparse idx:   NSG*C ints (when use_sparse, or when gathering K/V rows)
        //   f8_e4m3 lut:  256 halfs (when kv_type == GGML_TYPE_F8_E4M3)
        const int64_t dk_pad = GGML_PAD(ne00, 128);
        const int64_t dv_pad = GGML_PAD(ne20, 128);

        auto fa_vec_smem = [&](int64_t nsg, int32_t nqptg) -> size_t {
            const size_t smem_half = (size_t) (dk_pad + 4*ncpsg + 2*dv_pad)*nqptg*nsg;
            return GGML_PAD(
                smem_half*sizeof(ggml_fp16_t) +
                ((use_sparse || has_rows) ? (size_t) nsg*ncpsg*sizeof(int) : 0) +
                (kv_type == GGML_TYPE_F8_E4M3 ? 256*sizeof(ggml_fp16_t) : 0),
                16);
        };

        int64_t nsg = 1;

        // workgroups
        // each workgroup handles nsg*nkpsg cache values
        int32_t nwg = 1;
        if (use_sparse) {
            if (ne01 > 32) {
                // large sparse batch
                nwg = 1;
                nsg = 1;
                if (n_kv_max_padded == 640) {
                    nsg = 4; // 640 % (4*32) == 0
                } else {
                    while (2*nwg*nsg*ncpsg < n_kv_max_padded && nsg < 4) {
                        nsg *= 2;
                    }
                }
            } else {
                // small sparse batch
                nwg = 32;
                nsg = 1;
                while (2*nwg*nsg*ncpsg < n_kv_max_padded && nsg < 4) {
                    nsg *= 2;
                }
            }
        } else {
            nwg = 32;
            nsg = 1;
            while (2*nwg*nsg*ncpsg < ne11_attn && nsg < 4) {
                nsg *= 2;
            }
        }

        // fall back to baseline (Q=1) if the tuned config exceeds threadgroup memory
        if (fa_vec_smem(nsg, nqptg) > props_dev->max_theadgroup_memory_size) {
            cfg   = ggml_metal_tuning::fa_vec_baseline_cfg((int) ne00, (int) ne20);
            nqptg = cfg.Q;  // = 1
        }

        const int32_t ns10 = nb11_attn/nb10_attn;
        const int32_t ns20 = nb21_attn/nb20_attn;

        ggml_metal_kargs_flash_attn_ext_vec args = {
            /*.ne01          =*/ ne01,
            /*.ne02          =*/ ne02,
            /*.ne03          =*/ ne03,
            /*.nb01          =*/ nb01,
            /*.nb02          =*/ nb02,
            /*.nb03          =*/ nb03,
            /*.ne11          =*/ use_sparse ? n_kv_max_padded : (int32_t) ne11_attn,
            /*.ne_12_2       =*/ ne12,
            /*.ne_12_3       =*/ has_rows ? ne03 : ne13,
            /*.ns10          =*/ ns10,
            /*.nb11          =*/ nb11_attn,
            /*.nb12          =*/ nb12_attn,
            /*.nb13          =*/ nb13_attn,
            /*.ns20          =*/ ns20,
            /*.nb21          =*/ nb21_attn,
            /*.nb22          =*/ nb22_attn,
            /*.nb23          =*/ nb23_attn,
            /*.ne31          =*/ ne31,
            /*.ne32          =*/ ne32,
            /*.ne33          =*/ ne33,
            /*.nb31          =*/ nb31,
            /*.nb32          =*/ nb32,
            /*.nb33          =*/ nb33,
            /*.ne1           =*/ ne1,
            /*.ne2           =*/ ne2,
            /*.ne3           =*/ ne3,
            /*.scale         =*/ scale,
            /*.max_bias      =*/ max_bias,
            /*.m0            =*/ m0,
            /*.m1            =*/ m1,
            /*.n_head_log2   =*/ n_head_log2,
            /*.logit_softcap =*/ logit_softcap,
            /*.sinks_stride    =*/ sinks_stride,
            /*.n_kv_max_padded =*/ n_kv_max_padded,
        };

        auto pipeline = ggml_metal_library_get_pipeline_flash_attn_ext_vec(lib, op, has_mask, has_sinks, has_bias, has_scap, has_kvpad, use_sparse, has_rows, nqptg, cfg.NE, nsg, nwg, kv_type, ns10, ns20);

        GGML_ASSERT(nsg*32 <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_k,    2);
        ggml_metal_encoder_set_buffer  (enc, bid_v,    3);
        ggml_metal_encoder_set_buffer  (enc, bid_src3, 4);
        ggml_metal_encoder_set_buffer  (enc, bid_src4, 5);
        ggml_metal_encoder_set_buffer  (enc, use_sparse ? bid_idx : (has_rows ? ggml_metal_get_buffer_id(kv_rows) : bid_src0), 8);

        const size_t smem = fa_vec_smem(nsg, nqptg);

        GGML_ASSERT(smem <= props_dev->max_theadgroup_memory_size);

        if (nwg == 1) {
            // using 1 workgroup -> write the result directly into dst
            ggml_metal_encoder_set_buffer(enc, bid_pad, 6);
            ggml_metal_encoder_set_buffer(enc, bid_dst, 7);

            ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

            ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nqptg - 1)/nqptg, (ne02 + nhptg - 1)/nhptg, ne03*nwg, 32, nsg, 1);
        } else {
            // sanity checks
            assert(ggml_metal_op_flash_attn_ext_extra_tmp(op) != 0);

            GGML_ASSERT(ne01*ne02*ne03 == ne1*ne2*ne3);
            GGML_ASSERT((uint64_t)ne1*ne2*ne3 <= (1u << 31));

            // write the results from each workgroup into a temp buffer
            ggml_metal_encoder_set_buffer(enc, bid_pad, 6);
            ggml_metal_encoder_set_buffer(enc, bid_tmp, 7);

            ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);
            ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nqptg - 1)/nqptg, (ne02 + nhptg - 1)/nhptg, ne03*nwg, 32, nsg, 1);

            // sync the 2 kernels
            ggml_metal_op_concurrency_reset(ctx);

            // reduce the results from the workgroups
            {
                const int32_t nrows = ne1*ne2*ne3;

                ggml_metal_kargs_flash_attn_ext_vec_reduce args0 = {
                    nrows,
                };

                auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_vec_reduce(lib, op, ne20, nwg);

                ggml_metal_encoder_set_pipeline(enc, pipeline0);
                ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
                ggml_metal_encoder_set_buffer  (enc, bid_tmp, 1);
                ggml_metal_encoder_set_buffer  (enc, bid_dst, 2);

                ggml_metal_encoder_dispatch_threadgroups(enc, nrows, 1, 1, 32*nwg, 1, 1);
            }
        }
    }

    return 1;
}

int ggml_metal_op_bin(ggml_metal_op_t ctx, int idx) {
    int n_fuse = 1;
    const ggml_metal_fusion * fusion = nullptr;

    const bool use_fusion = ctx->use_fusion();

    if (use_fusion) {
        int n = 1;
        fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        n_fuse = n;

        // snake activation autofuse: mul -> sin -> sqr -> mul -> add
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_SNAKE) {
            ctx->count_fusions(fusion);
            return ggml_metal_op_snake_fused(ctx, idx);
        }

        // MoE output reduction: experts * weights -> weighted sum
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MOE_REDUCE) {
            ctx->count_fusions(fusion);
            return ggml_metal_op_moe_reduce(ctx, idx);
        }
    }

    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const int debug_fusion = ggml_metal_fusion_info_debug(ctx->finfo);

    // Fused Inkling2 BlockAttnRes (6-op variant starting at RMS_NORM)
    if (op->op == GGML_OP_RMS_NORM) {
        if (const int nf = ggml_metal_try_inkling_block_attn_res(ctx, idx, true); nf > 0) {
            return nf;
        }
    }

    // Fused ZAYA post-MLP expert weighting + ZayaResidualScaling (6 ops -> 1 kernel):
    //   MUL(exps [D,1,T], w [1,1,T]) + ADD(h, hb) + MUL(..., hs) + ADD(r, rb) + MUL(..., rs) + ADD
    if (use_fusion && op->op == GGML_OP_MUL && idx + 5 < ctx->n_nodes() &&
        op->type == GGML_TYPE_F32 && ggml_is_contiguous(op) &&
        op->ne[1] == 1 && op->ne[3] == 1 &&
        ctx->tensor_use_count(op) == 1 && (op->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
        const ggml_tensor * a1  = ctx->node(idx + 1);
        const ggml_tensor * m1  = ctx->node(idx + 2);
        const ggml_tensor * a2  = ctx->node(idx + 3);
        const ggml_tensor * m2  = ctx->node(idx + 4);
        ggml_tensor       * out = ctx->node(idx + 5);
        if (a1->op == GGML_OP_ADD && m1->op == GGML_OP_MUL &&
            a2->op == GGML_OP_ADD && m2->op == GGML_OP_MUL && out->op == GGML_OP_ADD &&
            out->type == GGML_TYPE_F32 && ggml_is_contiguous(out) &&
            out->ne[0] == op->ne[0] && out->ne[1] == op->ne[2] && out->ne[2] == 1 && out->ne[3] == 1 &&
            ggml_are_same_shape(a1, out) && ggml_are_same_shape(m1, out) &&
            ggml_are_same_shape(a2, out) && ggml_are_same_shape(m2, out) &&
            ((out->src[0] == m1 && out->src[1] == m2) || (out->src[1] == m1 && out->src[0] == m2)) &&
            ctx->tensor_use_count(a1) == 1 && (a1->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            ctx->tensor_use_count(m1) == 1 && (m1->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            ctx->tensor_use_count(a2) == 1 && (a2->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            ctx->tensor_use_count(m2) == 1 && (m2->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
            auto unwrap_view = [](const ggml_tensor * t) -> const ggml_tensor * {
                while (t && t->view_src) { t = t->view_src; }
                return t;
            };
            auto is_vp = [&](const ggml_tensor * t) {
                return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
                       (t->ne[0] == out->ne[0] || t->ne[0] == 1) && t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1;
            };
            const ggml_tensor * h_in = (op->src[0]->ne[0] == op->ne[0] && op->src[1]->ne[0] == 1) ? op->src[0]
                                     : ((op->src[1]->ne[0] == op->ne[0] && op->src[0]->ne[0] == 1) ? op->src[1] : nullptr);
            const ggml_tensor * w_in = (h_in == op->src[0]) ? op->src[1] : op->src[0];
            const ggml_tensor * hb = (unwrap_view(a1->src[0]) == op && a1->src[0]->view_offs == 0) ? a1->src[1]
                                   : ((unwrap_view(a1->src[1]) == op && a1->src[1]->view_offs == 0) ? a1->src[0] : nullptr);
            const ggml_tensor * hs = (m1->src[0] == a1) ? m1->src[1] : (m1->src[1] == a1 ? m1->src[0] : nullptr);
            const ggml_tensor * r  = (a2->src[0]->type == GGML_TYPE_F32 && ggml_are_same_shape(a2->src[0], out)) ? a2->src[0]
                                   : ((a2->src[1]->type == GGML_TYPE_F32 && ggml_are_same_shape(a2->src[1], out)) ? a2->src[1] : nullptr);
            const ggml_tensor * rb = (r == a2->src[0]) ? a2->src[1] : a2->src[0];
            const ggml_tensor * rs = (m2->src[0] == a2) ? m2->src[1] : (m2->src[1] == a2 ? m2->src[0] : nullptr);
            if (h_in && w_in && hb && hs && r && rb && rs &&
                h_in->type == GGML_TYPE_F32 && ggml_is_contiguous(h_in) && ggml_are_same_shape(h_in, op) &&
                w_in->type == GGML_TYPE_F32 && ggml_is_contiguous(w_in) && w_in->ne[0] == 1 && w_in->ne[1] == 1 && w_in->ne[2] == out->ne[1] &&
                ggml_is_contiguous(r) && is_vp(hb) && is_vp(hs) && is_vp(rb) && is_vp(rs) &&
                !ggml_metal_tensors_overlap(out, h_in) && !ggml_metal_tensors_overlap(out, w_in) &&
                (ggml_metal_tensors_same_addr(out, r) || !ggml_metal_tensors_overlap(out, r)) &&
                !ggml_metal_tensors_overlap(out, hb) && !ggml_metal_tensors_overlap(out, hs) &&
                !ggml_metal_tensors_overlap(out, rb) && !ggml_metal_tensors_overlap(out, rs)) {
                for (int j = 1; j < 6; ++j) {
                    if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + j))) {
                        ggml_metal_op_concurrency_reset(ctx);
                        break;
                    }
                }
                ggml_metal_kargs_zaya_wmul_res_scale zargs = {
                    (int32_t) out->ne[0],
                    (int32_t) out->ne[1],
                    hb->ne[0] > 1 ? 1 : 0,
                    hs->ne[0] > 1 ? 1 : 0,
                    rb->ne[0] > 1 ? 1 : 0,
                    rs->ne[0] > 1 ? 1 : 0,
                };
                auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_zaya_wmul_res_scale_f32");
                ggml_metal_encoder_set_pipeline(enc, pipeline);
                ggml_metal_encoder_set_bytes   (enc, &zargs, sizeof(zargs), 0);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(h_in), 1);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(w_in), 2);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(hb),   3);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(hs),   4);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(r),    5);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(rb),   6);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(rs),   7);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(out),  8);
                ggml_metal_encoder_dispatch_threadgroups(enc, (int) ((out->ne[0] + 255) / 256), (int) out->ne[1], 1, 256, 1, 1);
                return 6;
            }
        }
    }

    // Fused ZAYA affine residual blend:
    //  - 5-op: ADD(h, hb) -> MUL(..., hs) -> ADD(r, rb) -> MUL(..., rs) -> ADD
    //  - 4-op: MUL(h, hs) -> ADD(r, rb) -> MUL(..., rs) -> ADD
    if (use_fusion && (op->op == GGML_OP_ADD || op->op == GGML_OP_MUL) &&
        op->type == GGML_TYPE_F32 && ggml_is_contiguous(op) &&
        op->ne[2] == 1 && op->ne[3] == 1) {
        auto is_vec_param = [&](const ggml_tensor * t, const ggml_tensor * out) {
            return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
                   t->data != out->data &&
                   (t->ne[0] == out->ne[0] || t->ne[0] == 1) &&
                   t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1;
        };
        auto is_main_act = [&](const ggml_tensor * t, const ggml_tensor * out) {
            return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
                   ggml_are_same_shape(t, out);
        };
        auto split_act_vec = [&](const ggml_tensor * s0, const ggml_tensor * s1, const ggml_tensor * out,
                                 const ggml_tensor *& act, const ggml_tensor *& vec) -> bool {
            if (is_main_act(s0, out) && is_vec_param(s1, out)) { act = s0; vec = s1; return true; }
            if (is_main_act(s1, out) && is_vec_param(s0, out)) { act = s1; vec = s0; return true; }
            return false;
        };

        if (op->op == GGML_OP_ADD && idx + 4 < ctx->n_nodes()) {
            const ggml_op ops5[5] = { GGML_OP_ADD, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_MUL, GGML_OP_ADD };
            if (ctx->can_fuse_subgraph(idx, ops5, 5)) {
                const ggml_tensor * a1  = ctx->node(idx + 0);
                const ggml_tensor * m1  = ctx->node(idx + 1);
                const ggml_tensor * a2  = ctx->node(idx + 2);
                const ggml_tensor * m2  = ctx->node(idx + 3);
                ggml_tensor       * out = ctx->node(idx + 4);
                if (out->type == GGML_TYPE_F32 && ggml_is_contiguous(out) &&
                    out->ne[2] == 1 && out->ne[3] == 1 &&
                    ggml_are_same_shape(a1, out) && ggml_are_same_shape(m1, out) &&
                    ggml_are_same_shape(a2, out) && ggml_are_same_shape(m2, out) &&
                    ((out->src[0] == m1 && out->src[1] == m2) || (out->src[1] == m1 && out->src[0] == m2))) {
                    const ggml_tensor * h = nullptr, * hb = nullptr, * r = nullptr, * rb = nullptr;
                    const ggml_tensor * hs = (m1->src[0] == a1) ? m1->src[1] : (m1->src[1] == a1 ? m1->src[0] : nullptr);
                    const ggml_tensor * rs = (m2->src[0] == a2) ? m2->src[1] : (m2->src[1] == a2 ? m2->src[0] : nullptr);
                    if (split_act_vec(a1->src[0], a1->src[1], out, h, hb) &&
                        split_act_vec(a2->src[0], a2->src[1], out, r, rb) &&
                        is_vec_param(hs, out) && is_vec_param(rs, out)) {
                        for (int j = 1; j < 5; ++j) {
                            if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + j))) {
                                ggml_metal_op_concurrency_reset(ctx);
                                break;
                            }
                        }
                        ggml_metal_kargs_affine_res_blend fargs = {
                            out->ne[0], out->ne[1], 1,
                            hb->ne[0] == 1 ? 1 : 0, hs->ne[0] == 1 ? 1 : 0,
                            rb->ne[0] == 1 ? 1 : 0, rs->ne[0] == 1 ? 1 : 0, 0,
                        };
                        auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_affine_res_blend_f32");
                        ggml_metal_encoder_set_pipeline(enc, pipeline);
                        ggml_metal_encoder_set_bytes   (enc, &fargs, sizeof(fargs), 0);
                        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(h),   1);
                        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(hb),  2);
                        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(hs),  3);
                        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(r),   4);
                        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(rb),  5);
                        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(rs),  6);
                        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(out), 7);
                        ggml_metal_encoder_dispatch_threadgroups(enc, (int) ((out->ne[0] + 255) / 256), (int) out->ne[1], 1, 256, 1, 1);
                        return 5;
                    }
                }
            }
        } else if (op->op == GGML_OP_MUL && idx + 3 < ctx->n_nodes()) {
            const ggml_op ops4[4] = { GGML_OP_MUL, GGML_OP_ADD, GGML_OP_MUL, GGML_OP_ADD };
            if (ctx->can_fuse_subgraph(idx, ops4, 4)) {
                const ggml_tensor * m1  = ctx->node(idx + 0);
                const ggml_tensor * a2  = ctx->node(idx + 1);
                const ggml_tensor * m2  = ctx->node(idx + 2);
                ggml_tensor       * out = ctx->node(idx + 3);
                if (out->type == GGML_TYPE_F32 && ggml_is_contiguous(out) &&
                    out->ne[2] == 1 && out->ne[3] == 1 &&
                    ggml_are_same_shape(m1, out) && ggml_are_same_shape(a2, out) && ggml_are_same_shape(m2, out) &&
                    ((out->src[0] == m1 && out->src[1] == m2) || (out->src[1] == m1 && out->src[0] == m2))) {
                    const ggml_tensor * h = nullptr, * hs = nullptr, * r = nullptr, * rb = nullptr;
                    const ggml_tensor * rs = (m2->src[0] == a2) ? m2->src[1] : (m2->src[1] == a2 ? m2->src[0] : nullptr);
                    if (split_act_vec(m1->src[0], m1->src[1], out, h, hs) &&
                        split_act_vec(a2->src[0], a2->src[1], out, r, rb) &&
                        is_vec_param(rs, out)) {
                        for (int j = 1; j < 4; ++j) {
                            if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + j))) {
                                ggml_metal_op_concurrency_reset(ctx);
                                break;
                            }
                        }
                        ggml_metal_kargs_affine_res_blend fargs = {
                            out->ne[0], out->ne[1], 0,
                            0, hs->ne[0] == 1 ? 1 : 0,
                            rb->ne[0] == 1 ? 1 : 0, rs->ne[0] == 1 ? 1 : 0, 0,
                        };
                        auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_affine_res_blend_f32");
                        ggml_metal_encoder_set_pipeline(enc, pipeline);
                        ggml_metal_encoder_set_bytes   (enc, &fargs, sizeof(fargs), 0);
                        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(h),   1);
                        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(h),   2);
                        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(hs),  3);
                        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(r),   4);
                        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(rb),  5);
                        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(rs),  6);
                        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(out), 7);
                        ggml_metal_encoder_dispatch_threadgroups(enc, (int) ((out->ne[0] + 255) / 256), (int) out->ne[1], 1, 256, 1, 1);
                        return 4;
                    }
                }
            }
        }
    }

    // Fused Inkling2 MessageGate blend: MUL(fg, h) -> SUB(h, ...) -> MUL(mg, msg) -> ADD
    if (use_fusion && op->op == GGML_OP_MUL && idx + 3 < ctx->n_nodes() &&
        op->type == GGML_TYPE_F32 && ggml_is_contiguous(op)) {
        static const ggml_op ops4_mg[4] = { GGML_OP_MUL, GGML_OP_SUB, GGML_OP_MUL, GGML_OP_ADD };
        if (ctx->can_fuse_subgraph(idx, ops4_mg, 4)) {
            const ggml_tensor * m1  = ctx->node(idx + 0);
            const ggml_tensor * sb  = ctx->node(idx + 1);
            const ggml_tensor * m2  = ctx->node(idx + 2);
            ggml_tensor       * out = ctx->node(idx + 3);
            if (sb->src[1] == m1 &&
                ((out->src[0] == sb && out->src[1] == m2) || (out->src[1] == sb && out->src[0] == m2))) {
                const ggml_tensor * h   = sb->src[0];
                const ggml_tensor * fg  = (m1->src[0] == h) ? m1->src[1] : ((m1->src[1] == h) ? m1->src[0] : nullptr);
                const ggml_tensor * mg  = m2->src[0];
                const ggml_tensor * msg = m2->src[1];
                if (h && fg && mg && msg &&
                    h->type == GGML_TYPE_F32 && fg->type == GGML_TYPE_F32 &&
                    mg->type == GGML_TYPE_F32 && msg->type == GGML_TYPE_F32 &&
                    out->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(h) && ggml_is_contiguous(fg) &&
                    ggml_is_contiguous(mg) && ggml_is_contiguous(msg) && ggml_is_contiguous(out) &&
                    ggml_are_same_shape(h, out) && ggml_are_same_shape(fg, out) &&
                    ggml_are_same_shape(mg, out) && ggml_are_same_shape(msg, out)) {
                    for (int j = 1; j < 4; ++j) {
                        if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + j))) {
                            ggml_metal_op_concurrency_reset(ctx);
                            break;
                        }
                    }
                    int64_t n = ggml_nelements(out);
                    auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_msg_gate_blend_f32");
                    ggml_metal_encoder_set_pipeline(enc, pipeline);
                    ggml_metal_encoder_set_bytes   (enc, &n, sizeof(n), 0);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(h),   1);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(fg),  2);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(msg), 3);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mg),  4);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(out), 5);
                    ggml_metal_encoder_dispatch_threadgroups(enc, (int) ((n + 255) / 256), 1, 1, 256, 1, 1);
                    return 4;
                }
            }
        }
    }

    // Fused ZAYA CCA QK residual average + conv add + RMSNorm + qk_temp (2 outputs: out_q, out_k).
    // Matches both single-token (9 non-empty nodes) and multi-token (11 non-empty nodes) graphs
    // (RESHAPE/VIEW/PERMUTE are filtered out of ctx->idxs).
    if (use_fusion && op->op == GGML_OP_ADD && idx + 9 <= ctx->n_nodes() &&
        ctx->node(idx + 1)->op == GGML_OP_SCALE) {
        auto try_fuse_zaya_cca_qk = [&](bool multi_tok) -> int {
            const int n_ops = multi_tok ? 11 : 9;
            if (idx + n_ops > ctx->n_nodes()) {
                return 0;
            }
            static const ggml_op ops9[9] = {
                GGML_OP_ADD, GGML_OP_SCALE, GGML_OP_ADD, GGML_OP_RMS_NORM,
                GGML_OP_CONT, GGML_OP_MEAN, GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL,
            };
            static const ggml_op ops11[11] = {
                GGML_OP_ADD, GGML_OP_SCALE, GGML_OP_CONT, GGML_OP_ADD, GGML_OP_RMS_NORM,
                GGML_OP_CONT, GGML_OP_MEAN, GGML_OP_CONT, GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL,
            };
            const ggml_op * exp_ops = multi_tok ? ops11 : ops9;
            const int out_q_rel = multi_tok ? 4 : 3;
            const int out_k_rel = multi_tok ? 10 : 8;
            for (int p = 0; p < n_ops; ++p) {
                const ggml_tensor * nd = ctx->node(idx + p);
                if (nd->op != exp_ops[p] || (nd->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    return 0;
                }
                if (p != out_q_rel && p != out_k_rel && (nd->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
                    return 0;
                }
            }

            const ggml_tensor * add_qk   = ctx->node(idx + 0);
            const ggml_tensor * sc_qk    = ctx->node(idx + 1);
            const ggml_tensor * q_conv_c = multi_tok ? ctx->node(idx + 2) : nullptr;
            const ggml_tensor * add_q    = ctx->node(idx + (multi_tok ? 3 : 2));
            ggml_tensor       * out_q    = ctx->node(idx + out_q_rel);
            const ggml_tensor * cont_k   = ctx->node(idx + (multi_tok ? 5 : 4));
            const ggml_tensor * mean_k   = ctx->node(idx + (multi_tok ? 6 : 5));
            const ggml_tensor * k_conv_c = multi_tok ? ctx->node(idx + 7) : nullptr;
            const ggml_tensor * add_k    = ctx->node(idx + (multi_tok ? 8 : 6));
            const ggml_tensor * k_norm   = ctx->node(idx + (multi_tok ? 9 : 7));
            ggml_tensor       * out_k    = ctx->node(idx + out_k_rel);

            // Verify internal use counts
            if (!ctx->node_has_n_uses(idx + 0, 1) ||
                !ctx->node_has_n_uses(idx + 1, 2) ||
                !ctx->node_has_n_uses(idx + (multi_tok ? 3 : 2), 1) ||
                !ctx->node_has_n_uses(idx + (multi_tok ? 5 : 4), 1) ||
                !ctx->node_has_n_uses(idx + (multi_tok ? 6 : 5), 1) ||
                !ctx->node_has_n_uses(idx + (multi_tok ? 8 : 6), 1) ||
                !ctx->node_has_n_uses(idx + (multi_tok ? 9 : 7), 1)) {
                return 0;
            }
            if (multi_tok && (!ctx->node_has_n_uses(idx + 2, 1) || !ctx->node_has_n_uses(idx + 7, 1))) {
                return 0;
            }

            // Reconstruct filtered RESHAPE/VIEW/PERMUTE edges
            const ggml_tensor * q_res =
                (add_q->src[0] && add_q->src[0]->op == GGML_OP_RESHAPE && add_q->src[0]->src[0] == sc_qk) ? add_q->src[0] :
                ((add_q->src[1] && add_q->src[1]->op == GGML_OP_RESHAPE && add_q->src[1]->src[0] == sc_qk) ? add_q->src[1] : nullptr);
            const ggml_tensor * q_conv_3d = q_res ? ((add_q->src[0] == q_res) ? add_q->src[1] : add_q->src[0]) : nullptr;
            const ggml_tensor * perm_k    = cont_k->src[0];
            const ggml_tensor * k_res =
                (add_k->src[0] && add_k->src[0]->op == GGML_OP_RESHAPE && add_k->src[0]->src[0] == mean_k) ? add_k->src[0] :
                ((add_k->src[1] && add_k->src[1]->op == GGML_OP_RESHAPE && add_k->src[1]->src[0] == mean_k) ? add_k->src[1] : nullptr);
            const ggml_tensor * k_conv_3d = k_res ? ((add_k->src[0] == k_res) ? add_k->src[1] : add_k->src[0]) : nullptr;
            const ggml_tensor * qk_t_3d   = (out_k->src[0] == k_norm) ? out_k->src[1] : ((out_k->src[1] == k_norm) ? out_k->src[0] : nullptr);

            if (!q_res || !q_conv_3d || !perm_k || !k_res || !k_conv_3d || !qk_t_3d ||
                q_conv_3d->op != GGML_OP_RESHAPE || perm_k->op != GGML_OP_PERMUTE ||
                k_conv_3d->op != GGML_OP_RESHAPE || qk_t_3d->op != GGML_OP_RESHAPE ||
                ctx->tensor_use_count(q_res) != 1 || ctx->tensor_use_count(perm_k) != 1 ||
                ctx->tensor_use_count(k_res) != 1 ||
                ctx->tensor_use_count(q_conv_3d) != 1 || ctx->tensor_use_count(k_conv_3d) != 1) {
                return 0;
            }
            if ((q_res->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                (perm_k->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                (k_res->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
                return 0;
            }

            const ggml_tensor * q_conv_v = multi_tok ? (q_conv_3d->src[0] == q_conv_c ? q_conv_c->src[0] : nullptr) : q_conv_3d->src[0];
            const ggml_tensor * k_conv_v = multi_tok ? (k_conv_3d->src[0] == k_conv_c ? k_conv_c->src[0] : nullptr) : k_conv_3d->src[0];
            if (!q_conv_v || !k_conv_v || q_conv_v->op != GGML_OP_VIEW || k_conv_v->op != GGML_OP_VIEW) {
                return 0;
            }

            const ggml_tensor * q_4d   = add_qk->src[0];
            const ggml_tensor * k_4d   = add_qk->src[1];
            const ggml_tensor * q_proj = (q_4d && q_4d->op == GGML_OP_RESHAPE) ? q_4d->src[0] : nullptr;
            const ggml_tensor * k_proj = (k_4d && k_4d->op == GGML_OP_RESHAPE) ? k_4d->src[0] : nullptr;
            const ggml_tensor * h_grp  = q_conv_v->src[0];
            const ggml_tensor * qk_tmp = qk_t_3d->src[0];
            float s_mul = 0.0f, s_bias = 0.0f, eps_q = 0.0f, eps_k = 0.0f;
            memcpy(&s_mul,  (const float *) sc_qk->op_params + 0, sizeof(float));
            memcpy(&s_bias, (const float *) sc_qk->op_params + 1, sizeof(float));
            memcpy(&eps_q,  out_q->op_params, sizeof(float));
            memcpy(&eps_k,  k_norm->op_params, sizeof(float));

            const bool ok =
                q_proj && k_proj && h_grp && qk_tmp &&
                k_conv_v->src[0] == h_grp &&
                sc_qk->src[0] == add_qk && s_mul == 0.5f && s_bias == 0.0f &&
                perm_k->src[0] == sc_qk && mean_k->src[0] == cont_k &&
                out_q->src[0] == add_q && k_norm->src[0] == add_k &&
                eps_q == eps_k &&
                q_proj->type == GGML_TYPE_F32 && ggml_is_contiguous(q_proj) &&
                k_proj->type == GGML_TYPE_F32 && ggml_is_contiguous(k_proj) &&
                h_grp->type  == GGML_TYPE_F32 && ggml_is_contiguous(h_grp) &&
                qk_tmp->type == GGML_TYPE_F32 && ggml_is_contiguous(qk_tmp) &&
                out_q->type  == GGML_TYPE_F32 && ggml_is_contiguous(out_q) &&
                out_k->type  == GGML_TYPE_F32 && ggml_is_contiguous(out_k) &&
                (out_q->ne[0] == 128 || out_q->ne[0] == 64) &&
                out_q->ne[0] == out_k->ne[0] &&
                out_q->ne[1] > 0 && out_k->ne[1] > 0 &&
                out_q->ne[2] == out_k->ne[2] && out_q->ne[2] > 0 &&
                out_q->ne[3] == 1 && out_k->ne[3] == 1 &&
                out_q->ne[1] % out_k->ne[1] == 0 &&
                q_conv_v->view_offs == 0 &&
                k_conv_v->view_offs == (size_t) (out_q->ne[0] * out_q->ne[1]) * sizeof(float) &&
                h_grp->ne[0] == out_q->ne[0] * (out_q->ne[1] + out_k->ne[1]) &&
                h_grp->ne[1] == out_q->ne[2] && h_grp->ne[2] == 1 && h_grp->ne[3] == 1 &&
                ggml_nelements(q_proj) == ggml_nelements(out_q) &&
                ggml_nelements(k_proj) == ggml_nelements(out_k) &&
                qk_tmp->ne[0] == out_k->ne[1] && qk_tmp->ne[1] == 1 &&
                !ggml_metal_tensors_overlap(out_q, q_proj) &&
                !ggml_metal_tensors_overlap(out_q, k_proj) &&
                !ggml_metal_tensors_overlap(out_q, h_grp) &&
                !ggml_metal_tensors_overlap(out_q, qk_tmp) &&
                !ggml_metal_tensors_overlap(out_k, q_proj) &&
                !ggml_metal_tensors_overlap(out_k, k_proj) &&
                !ggml_metal_tensors_overlap(out_k, h_grp) &&
                !ggml_metal_tensors_overlap(out_k, qk_tmp) &&
                !ggml_metal_tensors_overlap(out_q, out_k);
            if (!ok) {
                return 0;
            }
            for (int j = 1; j < n_ops; ++j) {
                if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + j))) {
                    ggml_metal_op_concurrency_reset(ctx);
                    break;
                }
            }
            const int32_t hd        = (int32_t) out_q->ne[0];
            const int32_t n_head_q  = (int32_t) out_q->ne[1];
            const int32_t n_head_kv = (int32_t) out_k->ne[1];
            const int32_t n_tok     = (int32_t) out_q->ne[2];
            ggml_metal_kargs_zaya_cca_qk_norm qk_args = {
                n_head_q, n_head_kv, n_head_q / n_head_kv, eps_q,
            };
            auto pipeline = ggml_metal_library_get_pipeline_named(lib,
                hd == 128 ? "kernel_zaya_cca_qk_norm_hd128" : "kernel_zaya_cca_qk_norm_hd64");
            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &qk_args, sizeof(qk_args), 0);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(q_proj), 1);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(k_proj), 2);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(h_grp),  3);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(qk_tmp), 4);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(out_q),  5);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(out_k),  6);
            ggml_metal_encoder_dispatch_threadgroups(enc, n_head_kv, n_tok, 1, hd, 1, 1);
            if (ctx->mem_ranges && !ggml_mem_ranges_add_dst(ctx->mem_ranges, out_q)) {
                ggml_metal_op_concurrency_reset(ctx);
            }
            return n_ops;
        };
        int nf = try_fuse_zaya_cca_qk(true);
        if (nf == 0) {
            nf = try_fuse_zaya_cca_qk(false);
        }
        if (nf > 0) {
            return nf;
        }
    }

    // Fused ADD + SCALE: dst = (a + b) * scale + bias
    if (use_fusion && op->op == GGML_OP_ADD && idx + 1 < ctx->n_nodes() &&
        op->type == GGML_TYPE_F32 && ggml_is_contiguous(op)) {
        static const ggml_op ops2_as[2] = { GGML_OP_ADD, GGML_OP_SCALE };
        if (ctx->can_fuse_subgraph(idx, ops2_as, 2)) {
            const ggml_tensor * a  = op->src[0];
            const ggml_tensor * b  = op->src[1];
            ggml_tensor       * sc = ctx->node(idx + 1);
            if (sc->src[0] == op &&
                a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 && sc->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(a) && ggml_is_contiguous(b) && ggml_is_contiguous(sc) &&
                ggml_are_same_shape(a, sc) && ggml_are_same_shape(b, sc)) {
                if (!ggml_metal_op_concurrency_check(ctx, sc)) {
                    ggml_metal_op_concurrency_reset(ctx);
                }
                ggml_metal_kargs_add_scale fargs = {
                    ggml_nelements(sc),
                    ggml_get_op_params_f32(sc, 0),
                    ggml_get_op_params_f32(sc, 1),
                };
                auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_add_scale_f32");
                ggml_metal_encoder_set_pipeline(enc, pipeline);
                ggml_metal_encoder_set_bytes   (enc, &fargs, sizeof(fargs), 0);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(a),  1);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(b),  2);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sc), 3);
                ggml_metal_encoder_dispatch_threadgroups(enc, (int) ((fargs.n + 255) / 256), 1, 1, 256, 1, 1);
                return 2;
            }
        }
    }

    // Fused GDN gate: ADD(a, b) -> UNARY(SOFTPLUS) -> MUL(..., c)
    if (use_fusion && op->op == GGML_OP_ADD && idx + 2 < ctx->n_nodes() &&
        op->type == GGML_TYPE_F32 && ggml_is_contiguous(op)) {
        static const ggml_op ops3_gdn[3] = { GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL };
        if (ctx->can_fuse_subgraph(idx, ops3_gdn, 3)) {
            const ggml_tensor * add = ctx->node(idx + 0);
            const ggml_tensor * sp  = ctx->node(idx + 1);
            ggml_tensor       * mul = ctx->node(idx + 2);
            if (ggml_get_unary_op(sp) == GGML_UNARY_OP_SOFTPLUS &&
                sp->src[0] == add && (mul->src[0] == sp || mul->src[1] == sp)) {
                const ggml_tensor * a = add->src[0];
                const ggml_tensor * b = add->src[1];
                const ggml_tensor * c = (mul->src[0] == sp) ? mul->src[1] : mul->src[0];
                if (a && b && !ggml_are_same_shape(a, mul) && ggml_are_same_shape(b, mul)) {
                    std::swap(a, b);
                }
                auto bcast_1d_or_full = [](const ggml_tensor * t, const ggml_tensor * ref) -> bool {
                    if (!t) return false;
                    if (ggml_are_same_shape(t, ref)) return true;
                    return (t->ne[0] == ref->ne[0] || t->ne[0] == 1) &&
                           t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1;
                };
                if (a && b && c &&
                    a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 &&
                    c->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(a) && ggml_is_contiguous(b) &&
                    ggml_is_contiguous(c) && ggml_is_contiguous(mul) &&
                    ggml_are_same_shape(a, mul) &&
                    bcast_1d_or_full(b, mul) && bcast_1d_or_full(c, mul) &&
                    b->data != mul->data && c->data != mul->data) {
                    const int64_t n  = ggml_nelements(mul);
                    const int64_t nb = ggml_nelements(b);
                    const int64_t nc = ggml_nelements(c);
                    if (n > 0 && n <= INT32_MAX && nb > 0 && nc > 0) {
                        for (int j = 1; j <= 2; ++j) {
                            if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + j))) {
                                ggml_metal_op_concurrency_reset(ctx);
                                break;
                            }
                        }
                        ggml_metal_kargs_add_softplus_mul fargs = { n, nb, nc };
                        auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_add_softplus_mul_f32");
                        ggml_metal_encoder_set_pipeline(enc, pipeline);
                        ggml_metal_encoder_set_bytes   (enc, &fargs, sizeof(fargs), 0);
                        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(a),   1);
                        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(b),   2);
                        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(c),   3);
                        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mul), 4);
                        ggml_metal_encoder_dispatch_threadgroups(enc, (int) ((n + 255) / 256), 1, 1, 256, 1, 1);
                        return 3;
                    }
                }
            }
        }
    }

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));
    GGML_ASSERT(ggml_is_contiguous_rows(op->src[1]));

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_src1 = ggml_metal_get_buffer_id(op->src[1]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_kargs_bin args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne10 =*/ ne10,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.ne13 =*/ ne13,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.offs =*/ 0,
        /*.o1   =*/ { bid_src1.offs },
    };

    // c[0] = add(a,    b[0])
    // c[1] = add(c[0], b[1])
    // c[2] = add(c[1], b[2])
    // ...
    if (use_fusion && fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_ADD_CHAIN) {
        // the offsets of the fused addends are relative to the start of the src1 buffer
        for (int i = 1; i < n_fuse; i++) {
            args.o1[i] = ggml_metal_get_buffer_id(ctx->node(idx + i)->src[1]).offs;
        }

        ctx->count_fusions(fusion);

        if (debug_fusion > 1) {
            GGML_LOG_DEBUG("%s: fuse: ADD x %d\n", __func__, n_fuse);
        }
    }

    // the offsets of src1 and all fused buffers are relative to the start of the src1 buffer
    bid_src1.offs = 0;

    struct ggml_metal_pipeline_with_params pipeline;

    pipeline = ggml_metal_library_get_pipeline_bin(lib, op, n_fuse);

    if (n_fuse > 1) {
        bid_dst = ggml_metal_get_buffer_id(ctx->node(idx + n_fuse - 1));

        for (int i = 1; i < n_fuse; ++i) {
            if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + i))) {
                ggml_metal_op_concurrency_reset(ctx);

                break;
            }
        }
    }

    if (pipeline.c4) {
        args.ne00 = ne00/4;
        args.ne10 = ne10/4;
        args.ne0  = ne0/4;
    }

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_src1, 2);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  3);

    if (pipeline.cnt) {
        const int nth = MIN(256, args.ne0);

        ggml_metal_encoder_dispatch_threadgroups(enc, (args.ne0 + nth - 1)/nth, ggml_nrows(op), 1, nth, 1, 1);
    } else {
        const int nth_max = MIN(256, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

        int nth = 1;

        while (2*nth < args.ne0 && nth < nth_max) {
            nth *= 2;
        }

        ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);
    }

    return n_fuse;
}

int ggml_metal_op_silu_back(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    auto pipeline = ggml_metal_library_get_pipeline_silu_back(lib, op);

    const int64_t ne = ggml_nelements(op);

    ggml_metal_kargs_silu_back args = {
        /*.ne =*/ ne,
    };

    int arg_idx{0};

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), arg_idx++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), arg_idx++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), arg_idx++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op), arg_idx++);

    const int nth = std::min<int64_t>(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne);
    const int64_t n = (ne + nth - 1) / nth;

    ggml_metal_encoder_dispatch_threadgroups(enc, n, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_l2_norm(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    float eps;
    memcpy(&eps, op->op_params, sizeof(float));

    ggml_metal_kargs_l2_norm args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.ne03  =*/ ne03,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.ne2   =*/ ne2,
        /*.ne3   =*/ ne3,
        /*.nb0   =*/ nb0,
        /*.nb1   =*/ nb1,
        /*.nb2   =*/ nb2,
        /*.nb3   =*/ nb3,
        /*.eps   =*/ eps,
    };

    auto pipeline = ggml_metal_library_get_pipeline_l2_norm(lib, op);

    if (pipeline.c4) {
        args.ne00 = ne00/4;
        args.ne0  = ne0/4;
    }

    int nth = 32; // SIMD width

    while (nth < ne00 && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    const size_t smem = pipeline.smem;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

    return 1;
}

int ggml_metal_op_group_norm(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t ngrp = ((const int32_t *) op->op_params)[0];

    float eps;
    memcpy(&eps, op->op_params + 1, sizeof(float));

    ggml_metal_kargs_group_norm args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.ngrp =*/ ngrp,
        /*.eps  =*/ eps,
    };

    auto pipeline = ggml_metal_library_get_pipeline_group_norm(lib, op);

    int nth = 32; // SIMD width
    //while (nth < ne00/4 && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
    //    nth *= 2;
    //}

    //nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    //nth = std::min(nth, ne00/4);

    const size_t smem = pipeline.smem;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ngrp, 1, ne03, nth, 1, 1);

    return 1;
}

int ggml_metal_op_norm(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const bool use_fusion = ctx->use_fusion();

    const int debug_fusion = ggml_metal_fusion_info_debug(ctx->finfo);

    // Fused Inkling2 BlockAttnRes (6-op variant starting at RMS_NORM)
    if (op->op == GGML_OP_RMS_NORM) {
        if (const int nf = ggml_metal_try_inkling_block_attn_res(ctx, idx, true); nf > 0) {
            return nf;
        }
    }

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    float eps;
    memcpy(&eps, op->op_params, sizeof(float));

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_kargs_norm args = {
        /*.ne00   =*/ ne00,
        /*.ne00_t =*/ ne00 % 4 == 0 ? ne00/4 : ne00,
        /*.nb1    =*/ nb1,
        /*.nb2    =*/ nb2,
        /*.nb3    =*/ nb3,
        /*.eps    =*/ eps,
        /*.nef1   =*/ { ne01 },
        /*.nef2   =*/ { ne02 },
        /*.nef3   =*/ { ne03 },
        /*.nbf1   =*/ { nb01 },
        /*.nbf2   =*/ { nb02 },
        /*.nbf3   =*/ { nb03 },
        /*.scale =*/ 1.0f,
    };

    int n_fuse = 1;
    bool fused_norm_scale = false;

    ggml_metal_buffer_id bid_fuse[2] = { bid_src0, bid_src0 };

    // Fused ZAYA RMSNorm + 4x Q/K/V_cur/V_del projections (Q8_0 or F16, n_tok in 1..8, 4 outputs).
    if (use_fusion && op->op == GGML_OP_RMS_NORM && idx + 6 <= ctx->n_nodes() &&
        ctx->node(idx + 1)->op == GGML_OP_MUL &&
        ctx->node(idx + 2)->op == GGML_OP_MUL_MAT &&
        ctx->node(idx + 3)->op == GGML_OP_MUL_MAT &&
        ctx->node(idx + 4)->op == GGML_OP_MUL_MAT &&
        ctx->node(idx + 5)->op == GGML_OP_MUL_MAT) {
        static const ggml_op ops6qkv[6] = {
            GGML_OP_RMS_NORM, GGML_OP_MUL,
            GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT,
        };
        if (ctx->can_fuse_subgraph_4(idx, ops6qkv, 6, 2, 3, 4, 5)) {
            const ggml_tensor * n_rms  = ctx->node(idx + 0);
            const ggml_tensor * n_mul  = ctx->node(idx + 1);
            ggml_tensor       * n_q    = ctx->node(idx + 2);
            ggml_tensor       * n_k    = ctx->node(idx + 3);
            ggml_tensor       * n_vc   = ctx->node(idx + 4);
            ggml_tensor       * n_vd   = ctx->node(idx + 5);
            const ggml_tensor * x      = n_rms->src[0];
            const ggml_tensor * norm_w = (n_mul->src[0] == n_rms) ? n_mul->src[1]
                                       : (n_mul->src[1] == n_rms ? n_mul->src[0] : nullptr);
            const ggml_tensor * wq     = n_q->src[0];
            const ggml_tensor * wk     = n_k->src[0];
            const ggml_tensor * wvc    = n_vc->src[0];
            const ggml_tensor * wvd    = n_vd->src[0];
            const int64_t d_in  = x ? x->ne[0] : 0;
            const int64_t n_tok = x ? x->ne[1] : 0;
            const bool all_q8 = wq && wk && wvc && wvd &&
                wq->type == GGML_TYPE_Q8_0 && wk->type == GGML_TYPE_Q8_0 &&
                wvc->type == GGML_TYPE_Q8_0 && wvd->type == GGML_TYPE_Q8_0;
            const bool all_f16 = wq && wk && wvc && wvd &&
                wq->type == GGML_TYPE_F16 && wk->type == GGML_TYPE_F16 &&
                wvc->type == GGML_TYPE_F16 && wvd->type == GGML_TYPE_F16;
            if (x && norm_w && (all_q8 || all_f16) &&
                n_q->src[1] == n_mul && n_k->src[1] == n_mul &&
                n_vc->src[1] == n_mul && n_vd->src[1] == n_mul &&
                n_tok >= 1 && n_tok <= 8 && d_in > 0 && d_in <= 4096 && (d_in % 32) == 0 &&
                x->type == GGML_TYPE_F32 && norm_w->type == GGML_TYPE_F32 &&
                n_q->type == GGML_TYPE_F32 && n_k->type == GGML_TYPE_F32 &&
                n_vc->type == GGML_TYPE_F32 && n_vd->type == GGML_TYPE_F32 &&
                x->ne[2] == 1 && x->ne[3] == 1 &&
                norm_w->ne[0] == d_in && norm_w->ne[1] == 1 && norm_w->ne[2] == 1 && norm_w->ne[3] == 1 &&
                wq->ne[0] == d_in && wk->ne[0] == d_in && wvc->ne[0] == d_in && wvd->ne[0] == d_in &&
                wq->ne[2] == 1 && wk->ne[2] == 1 && wvc->ne[2] == 1 && wvd->ne[2] == 1 &&
                wq->ne[3] == 1 && wk->ne[3] == 1 && wvc->ne[3] == 1 && wvd->ne[3] == 1 &&
                ggml_is_contiguous(x) && ggml_is_contiguous(norm_w) &&
                ggml_is_contiguous_rows(wq) && ggml_is_contiguous_rows(wk) &&
                ggml_is_contiguous_rows(wvc) && ggml_is_contiguous_rows(wvd) &&
                ggml_is_contiguous(n_q) && ggml_is_contiguous(n_k) &&
                ggml_is_contiguous(n_vc) && ggml_is_contiguous(n_vd)) {
                const ggml_metal_buffer_id bid_x_q  = ggml_metal_get_buffer_id(x);
                const ggml_metal_buffer_id bid_nw_q = ggml_metal_get_buffer_id(norm_w);
                const ggml_metal_buffer_id bid_wq   = ggml_metal_get_buffer_id(wq);
                const ggml_metal_buffer_id bid_wk   = ggml_metal_get_buffer_id(wk);
                const ggml_metal_buffer_id bid_wvc  = ggml_metal_get_buffer_id(wvc);
                const ggml_metal_buffer_id bid_wvd  = ggml_metal_get_buffer_id(wvd);
                const bool align_ok =
                    ((bid_x_q.offs & 15u) == 0u) && ((bid_nw_q.offs & 15u) == 0u) &&
                    (!all_f16 || (((bid_wq.offs & 7u) == 0u) && ((wq->nb[1] & 7u) == 0u) &&
                                  ((bid_wk.offs & 7u) == 0u) && ((wk->nb[1] & 7u) == 0u) &&
                                  ((bid_wvc.offs & 7u) == 0u) && ((wvc->nb[1] & 7u) == 0u) &&
                                  ((bid_wvd.offs & 7u) == 0u) && ((wvd->nb[1] & 7u) == 0u)));
                const bool no_overlap =
                    !ggml_metal_tensors_overlap(n_q,  x) && !ggml_metal_tensors_overlap(n_k,  x) &&
                    !ggml_metal_tensors_overlap(n_vc, x) && !ggml_metal_tensors_overlap(n_vd, x) &&
                    !ggml_metal_tensors_overlap(n_q,  norm_w) && !ggml_metal_tensors_overlap(n_k,  norm_w) &&
                    !ggml_metal_tensors_overlap(n_vc, norm_w) && !ggml_metal_tensors_overlap(n_vd, norm_w) &&
                    !ggml_metal_tensors_overlap(n_q,  n_k) && !ggml_metal_tensors_overlap(n_q,  n_vc) &&
                    !ggml_metal_tensors_overlap(n_q,  n_vd) && !ggml_metal_tensors_overlap(n_k,  n_vc) &&
                    !ggml_metal_tensors_overlap(n_k,  n_vd) && !ggml_metal_tensors_overlap(n_vc, n_vd);
                if (align_ok && no_overlap) {
                    for (int j = 1; j < 6; ++j) {
                        if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + j))) {
                            ggml_metal_op_concurrency_reset(ctx);
                            break;
                        }
                    }
                    const int32_t n_q_r   = (int32_t) wq->ne[1];
                    const int32_t n_k_r   = (int32_t) wk->ne[1];
                    const int32_t n_vc_r  = (int32_t) wvc->ne[1];
                    const int32_t n_vd_r  = (int32_t) wvd->ne[1];
                    const int32_t total_r = n_q_r + n_k_r + n_vc_r + n_vd_r;
                    ggml_metal_kargs_zaya_norm_qkv qkv_args = {
                        (int32_t) d_in, n_q_r, n_k_r, n_vc_r, n_vd_r, eps,
                        (uint64_t) wq->nb[1], (uint64_t) wk->nb[1],
                        (uint64_t) wvc->nb[1], (uint64_t) wvd->nb[1],
                    };
                    auto pipeline = ggml_metal_library_get_pipeline_named(lib,
                        all_f16 ? "kernel_zaya_norm_qkv_f16" : "kernel_zaya_norm_qkv_q8_0");
                    ggml_metal_encoder_set_pipeline(enc, pipeline);
                    ggml_metal_encoder_set_bytes   (enc, &qkv_args, sizeof(qkv_args), 0);
                    ggml_metal_encoder_set_buffer  (enc, bid_x_q,  1);
                    ggml_metal_encoder_set_buffer  (enc, bid_nw_q, 2);
                    ggml_metal_encoder_set_buffer  (enc, bid_wq,   3);
                    ggml_metal_encoder_set_buffer  (enc, bid_wk,   4);
                    ggml_metal_encoder_set_buffer  (enc, bid_wvc,  5);
                    ggml_metal_encoder_set_buffer  (enc, bid_wvd,  6);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(n_q),  7);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(n_k),  8);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(n_vc), 9);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(n_vd), 10);
                    ggml_metal_encoder_dispatch_threadgroups(enc, (total_r + 7) / 8, (int) n_tok, 1, 256, 1, 1);
                    if (ctx->mem_ranges) {
                        if (!ggml_mem_ranges_add_dst(ctx->mem_ranges, n_q) ||
                            !ggml_mem_ranges_add_dst(ctx->mem_ranges, n_k) ||
                            !ggml_mem_ranges_add_dst(ctx->mem_ranges, n_vc)) {
                            ggml_metal_op_concurrency_reset(ctx);
                        }
                    }
                    return 6;
                }
            }
        }
    }

    // Fused ZAYA Router MLP + Softmax + BalBias + TopK(k=1) + Skip-Mask (22 cgraph nodes -> 19 non-empty nodes -> 1 kernel).
    // (The 3 RESHAPE/VIEW intermediates n_sm3, n_sel, n_vf are filtered out of ctx->idxs and verified explicitly.)
    if (use_fusion && op->op == GGML_OP_RMS_NORM && idx + 19 <= ctx->n_nodes() &&
        ctx->node(idx + 9)->op == GGML_OP_SOFT_MAX &&
        ctx->node(idx + 11)->op == GGML_OP_ARGSORT) {
        static const ggml_op ops19[19] = {
            GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL_MAT, GGML_OP_ADD, GGML_OP_UNARY,
            GGML_OP_MUL_MAT, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL_MAT,
            GGML_OP_SOFT_MAX, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_GET_ROWS, GGML_OP_CPY,
            GGML_OP_SCALE, GGML_OP_CLAMP, GGML_OP_MUL, GGML_OP_CLAMP, GGML_OP_CPY,
        };
        bool shape_ops_ok = true;
        for (int p = 0; p < 19; ++p) {
            const ggml_tensor * nd = ctx->node(idx + p);
            if (nd->op != ops19[p] || (nd->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                shape_ops_ok = false;
                break;
            }
            if (p != 16 && p != 18 && (nd->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
                shape_ops_ok = false;
                break;
            }
        }
        if (shape_ops_ok) {
            const ggml_tensor * n_rms   = ctx->node(idx + 0);
            const ggml_tensor * n_mul   = ctx->node(idx + 1);
            const ggml_tensor * n_fc1   = ctx->node(idx + 2);
            const ggml_tensor * n_b1    = ctx->node(idx + 3);
            const ggml_tensor * n_g1    = ctx->node(idx + 4);
            const ggml_tensor * n_fc2   = ctx->node(idx + 5);
            const ggml_tensor * n_b2    = ctx->node(idx + 6);
            const ggml_tensor * n_g2    = ctx->node(idx + 7);
            const ggml_tensor * n_out   = ctx->node(idx + 8);
            const ggml_tensor * n_sm    = ctx->node(idx + 9);
            const ggml_tensor * n_bias  = ctx->node(idx + 10);
            const ggml_tensor * n_as    = ctx->node(idx + 11);
            const ggml_tensor * n_gr    = ctx->node(idx + 12);
            const ggml_tensor * n_idxf  = ctx->node(idx + 13);
            const ggml_tensor * n_vsc   = ctx->node(idx + 14);
            const ggml_tensor * n_vcl   = ctx->node(idx + 15);
            ggml_tensor       * out_w_t = ctx->node(idx + 16);
            const ggml_tensor * n_icl   = ctx->node(idx + 17);
            ggml_tensor       * out_i_t = ctx->node(idx + 18);

            const ggml_tensor * n_sm3 = n_gr->src[0];
            const ggml_tensor * n_sel = n_gr->src[1];
            const ggml_tensor * n_vf  = (out_w_t->src[0] == n_gr) ? out_w_t->src[1]
                                      : ((out_w_t->src[1] == n_gr) ? out_w_t->src[0] : nullptr);

            // ggml_cast() sets result->src[1] = result (self-reference), adding +1 to use_count
            const int32_t idxf_exp_uses = (n_idxf->src[1] == n_idxf) ? 3 : 2;
            const bool uses_ok =
                ctx->node_has_n_uses(idx + 0, 1) && ctx->node_has_n_uses(idx + 1, 1) &&
                ctx->node_has_n_uses(idx + 2, 1) && ctx->node_has_n_uses(idx + 3, 1) &&
                ctx->node_has_n_uses(idx + 4, 1) && ctx->node_has_n_uses(idx + 5, 1) &&
                ctx->node_has_n_uses(idx + 6, 1) && ctx->node_has_n_uses(idx + 7, 1) &&
                ctx->node_has_n_uses(idx + 8, 1) && ctx->node_has_n_uses(idx + 9, 2) &&
                ctx->node_has_n_uses(idx + 10, 1) && ctx->node_has_n_uses(idx + 11, 1) &&
                ctx->node_has_n_uses(idx + 12, 1) && ctx->node_has_n_uses(idx + 13, idxf_exp_uses) &&
                ctx->node_has_n_uses(idx + 14, 1) && ctx->node_has_n_uses(idx + 15, 1) &&
                ctx->node_has_n_uses(idx + 17, 1) &&
                n_sm3 && n_sm3->op == GGML_OP_RESHAPE && n_sm3->src[0] == n_sm &&
                ctx->tensor_use_count(n_sm3) == 1 && (n_sm3->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                n_sel && n_sel->op == GGML_OP_VIEW && n_sel->src[0] == n_as &&
                n_sel->view_offs == 0 && n_sel->ne[0] == 1 &&
                ctx->tensor_use_count(n_sel) == 2 && (n_sel->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                n_vf && n_vf->op == GGML_OP_RESHAPE && n_vf->src[0] == n_vcl &&
                ctx->tensor_use_count(n_vf) == 1 && (n_vf->flags & GGML_TENSOR_FLAG_OUTPUT) == 0;

            if (uses_ok) {
                const ggml_tensor * x      = n_rms->src[0];
                const ggml_tensor * norm_w = (n_mul->src[0] == n_rms) ? n_mul->src[1] : ((n_mul->src[1] == n_rms) ? n_mul->src[0] : nullptr);
                const ggml_tensor * fc1    = (n_fc1->src[1] == n_mul) ? n_fc1->src[0] : nullptr;
                const ggml_tensor * fc1_b  = (n_b1->src[0]  == n_fc1) ? n_b1->src[1]  : ((n_b1->src[1] == n_fc1) ? n_b1->src[0] : nullptr);
                const ggml_tensor * fc2    = (n_g1->src[0]  == n_b1 && n_fc2->src[1] == n_g1) ? n_fc2->src[0] : nullptr;
                const ggml_tensor * fc2_b  = (n_b2->src[0]  == n_fc2) ? n_b2->src[1]  : ((n_b2->src[1] == n_fc2) ? n_b2->src[0] : nullptr);
                const ggml_tensor * out_w  = (n_g2->src[0]  == n_b2 && n_out->src[1] == n_g2) ? n_out->src[0] : nullptr;
                const ggml_tensor * bal_b  = (n_bias->src[0] == n_sm) ? n_bias->src[1] : ((n_bias->src[1] == n_sm) ? n_bias->src[0] : nullptr);

                float sm_scale = 0.0f, sm_max_bias = 0.0f;
                memcpy(&sm_scale,    (const float *) n_sm->op_params + 0, sizeof(float));
                memcpy(&sm_max_bias, (const float *) n_sm->op_params + 1, sizeof(float));
                float sc_m = 0.0f, sc_b = 0.0f, c0_min = 0.0f, c0_max = 0.0f, c1_min = 0.0f, c1_max = 0.0f;
                memcpy(&sc_m,   (const float *) n_vsc->op_params + 0, sizeof(float));
                memcpy(&sc_b,   (const float *) n_vsc->op_params + 1, sizeof(float));
                memcpy(&c0_min, (const float *) n_vcl->op_params + 0, sizeof(float));
                memcpy(&c0_max, (const float *) n_vcl->op_params + 1, sizeof(float));
                memcpy(&c1_min, (const float *) n_icl->op_params + 0, sizeof(float));
                memcpy(&c1_max, (const float *) n_icl->op_params + 1, sizeof(float));
                int32_t sort_order = -1;
                memcpy(&sort_order, n_as->op_params, sizeof(sort_order));

                const int64_t d       = x ? x->ne[0] : 0;
                const int64_t n_out_c = out_w ? out_w->ne[1] : 0;
                const bool ok =
                    x && norm_w && fc1 && fc1_b && fc2 && fc2_b && out_w && bal_b &&
                    (d == 128 || d == 256 || d == 512) &&
                    n_out_c >= 2 && n_out_c <= 32 &&
                    sort_order == GGML_SORT_ORDER_DESC &&
                    n_sm->src[0] == n_out && n_sm->src[1] == nullptr &&
                    sm_scale == 1.0f && sm_max_bias == 0.0f &&
                    n_as->src[0] == n_bias &&
                    n_idxf->src[0] == n_sel && n_idxf->type == GGML_TYPE_F32 &&
                    n_vsc->src[0] == n_idxf && sc_m == -1.0f && sc_b == float(n_out_c - 1) &&
                    n_vcl->src[0] == n_vsc && c0_min == 0.0f && c0_max == 1.0f &&
                    n_icl->src[0] == n_idxf && c1_min == 0.0f && c1_max == float(n_out_c - 2) &&
                    out_i_t->src[0] == n_icl && out_i_t->type == GGML_TYPE_I32 &&
                    out_w_t->type == GGML_TYPE_F32 && ggml_is_contiguous(out_w_t) && ggml_is_contiguous(out_i_t) &&
                    ggml_nelements(out_w_t) == x->ne[1] && ggml_nelements(out_i_t) == x->ne[1] &&
                    x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) &&
                    x->ne[1] >= 1 && x->ne[1] <= 64 && x->ne[2] == 1 && x->ne[3] == 1 &&
                    ggml_get_unary_op(n_g1) == GGML_UNARY_OP_GELU_ERF &&
                    ggml_get_unary_op(n_g2) == GGML_UNARY_OP_GELU_ERF &&
                    norm_w->type == GGML_TYPE_F32 && ggml_is_contiguous(norm_w) && norm_w->ne[0] == d && norm_w->ne[1] == 1 &&
                    fc1->type == GGML_TYPE_F32 && ggml_is_contiguous(fc1) && fc1->ne[0] == d && fc1->ne[1] == d && fc1->ne[2] == 1 &&
                    fc1_b->type == GGML_TYPE_F32 && ggml_is_contiguous(fc1_b) && fc1_b->ne[0] == d && fc1_b->ne[1] == 1 &&
                    fc2->type == GGML_TYPE_F32 && ggml_is_contiguous(fc2) && fc2->ne[0] == d && fc2->ne[1] == d && fc2->ne[2] == 1 &&
                    fc2_b->type == GGML_TYPE_F32 && ggml_is_contiguous(fc2_b) && fc2_b->ne[0] == d && fc2_b->ne[1] == 1 &&
                    out_w->type == GGML_TYPE_F32 && ggml_is_contiguous(out_w) && out_w->ne[0] == d && out_w->ne[2] == 1 &&
                    bal_b->type == GGML_TYPE_F32 && ggml_is_contiguous(bal_b) && bal_b->ne[0] == n_out_c && bal_b->ne[1] == 1 &&
                    ((ggml_metal_get_buffer_id(fc1).offs   & 15u) == 0u) &&
                    ((ggml_metal_get_buffer_id(fc2).offs   & 15u) == 0u) &&
                    ((ggml_metal_get_buffer_id(out_w).offs & 15u) == 0u) &&
                    !ggml_metal_tensors_overlap(out_w_t, x) &&
                    !ggml_metal_tensors_overlap(out_i_t, x) &&
                    !ggml_metal_tensors_overlap(out_w_t, out_i_t);
                if (ok) {
                    for (int j = 1; j < 19; ++j) {
                        if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + j))) {
                            ggml_metal_op_concurrency_reset(ctx);
                            break;
                        }
                    }
                    ggml_metal_kargs_zaya_router_mlp_topk1 rargs = { (int32_t) n_out_c, eps };
                    const char * kname = (d == 256) ? "kernel_zaya_router_mlp_topk1_d256"
                                       : (d == 128) ? "kernel_zaya_router_mlp_topk1_d128"
                                                    : "kernel_zaya_router_mlp_topk1_d512";
                    const int nth = (d == 128) ? 256 : 512;
                    auto pipeline = ggml_metal_library_get_pipeline_named(lib, kname);
                    ggml_metal_encoder_set_pipeline(enc, pipeline);
                    ggml_metal_encoder_set_bytes   (enc, &rargs, sizeof(rargs), 0);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(x),       1);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(norm_w),  2);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(fc1),     3);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(fc1_b),   4);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(fc2),     5);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(fc2_b),   6);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(out_w),   7);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(bal_b),   8);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(out_w_t), 9);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(out_i_t), 10);
                    ggml_metal_encoder_dispatch_threadgroups(enc, (int) x->ne[1], 1, 1, nth, 1, 1);
                    if (ctx->mem_ranges && !ggml_mem_ranges_add_dst(ctx->mem_ranges, out_w_t)) {
                        ggml_metal_op_concurrency_reset(ctx);
                    }
                    return 19;
                }
            }
        }
    }

    // Fused GDN output: RMS_NORM(x) -> MUL(..., w) -> UNARY(SIGMOID)(z) -> MUL
    if (use_fusion && op->op == GGML_OP_RMS_NORM && idx + 3 < ctx->n_nodes() && ne00 > 0) {
        static const ggml_op ops4_sig[4] = {
            GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL,
        };
        if (ctx->can_fuse_subgraph(idx, ops4_sig, 4)) {
            const ggml_tensor * rn   = ctx->node(idx + 0);
            const ggml_tensor * mulw = ctx->node(idx + 1);
            const ggml_tensor * sig  = ctx->node(idx + 2);
            ggml_tensor       * mulg = ctx->node(idx + 3);
            if (ggml_get_unary_op(sig) == GGML_UNARY_OP_SIGMOID &&
                (mulw->src[0] == rn || mulw->src[1] == rn) &&
                ((mulg->src[0] == mulw && mulg->src[1] == sig) ||
                 (mulg->src[1] == mulw && mulg->src[0] == sig))) {
                const ggml_tensor * w = (mulw->src[0] == rn) ? mulw->src[1] : mulw->src[0];
                const ggml_tensor * z = sig->src[0];
                if (w && z &&
                    w->type == GGML_TYPE_F32 && z->type == GGML_TYPE_F32 &&
                    mulw->type == GGML_TYPE_F32 && mulg->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous_rows(w) && ggml_is_contiguous_rows(z) &&
                    ggml_is_contiguous_rows(mulg) &&
                    w->ne[0] == ne00 && z->ne[0] == ne00 &&
                    ggml_are_same_shape(mulw, op) && ggml_are_same_shape(mulg, op) &&
                    (op->ne[1] % w->ne[1] == 0) && (op->ne[2] % w->ne[2] == 0) && (op->ne[3] % w->ne[3] == 0) &&
                    (op->ne[1] % z->ne[1] == 0) && (op->ne[2] % z->ne[2] == 0) && (op->ne[3] % z->ne[3] == 0) &&
                    w->data != mulg->data && (ggml_are_same_shape(z, mulg) || z->data != mulg->data)) {
                    for (int i = 1; i < 4; ++i) {
                        if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + i))) {
                            ggml_metal_op_concurrency_reset(ctx);
                            break;
                        }
                    }
                    const ggml_metal_buffer_id bid_w   = ggml_metal_get_buffer_id(w);
                    const ggml_metal_buffer_id bid_z   = ggml_metal_get_buffer_id(z);
                    const ggml_metal_buffer_id bid_out = ggml_metal_get_buffer_id(mulg);
                    const bool use_vec4 = (ne00 % 4 == 0) &&
                        (bid_src0.offs % 16 == 0) && (bid_w.offs % 16 == 0) &&
                        (bid_z.offs    % 16 == 0) && (bid_out.offs % 16 == 0) &&
                        (nb01 % 16 == 0) && (nb02 % 16 == 0) && (nb03 % 16 == 0) &&
                        (w->nb[1] % 16 == 0) && (w->nb[2] % 16 == 0) && (w->nb[3] % 16 == 0) &&
                        (z->nb[1] % 16 == 0) && (z->nb[2] % 16 == 0) && (z->nb[3] % 16 == 0) &&
                        (mulg->nb[1] % 16 == 0) && (mulg->nb[2] % 16 == 0) && (mulg->nb[3] % 16 == 0);
                    ggml_metal_kargs_norm fargs = {
                        /*.ne00   =*/ ne00,
                        /*.ne00_t =*/ use_vec4 ? ne00 / 4 : ne00,
                        /*.nb1    =*/ mulg->nb[1],
                        /*.nb2    =*/ mulg->nb[2],
                        /*.nb3    =*/ mulg->nb[3],
                        /*.eps    =*/ eps,
                        /*.nef1   =*/ { ne01, (int32_t) w->ne[1], (int32_t) z->ne[1] },
                        /*.nef2   =*/ { ne02, (int32_t) w->ne[2], (int32_t) z->ne[2] },
                        /*.nef3   =*/ { ne03, (int32_t) w->ne[3], (int32_t) z->ne[3] },
                        /*.nbf1   =*/ { nb01, w->nb[1], z->nb[1] },
                        /*.nbf2   =*/ { nb02, w->nb[2], z->nb[2] },
                        /*.nbf3   =*/ { nb03, w->nb[3], z->nb[3] },
                    };
                    auto pipeline = ggml_metal_library_get_pipeline_named(lib,
                            use_vec4 ? "kernel_rms_norm_mul_sigmoid_f32_4" : "kernel_rms_norm_mul_sigmoid_f32");
                    const int max_th = ggml_metal_pipeline_max_theads_per_threadgroup(pipeline);
                    int nth = 32;
                    while (nth < fargs.ne00_t && nth < max_th) {
                        nth *= 2;
                    }
                    nth = std::min(nth, max_th);
                    nth = std::min(nth, fargs.ne00_t);

                    ggml_metal_encoder_set_pipeline(enc, pipeline);
                    ggml_metal_encoder_set_bytes   (enc, &fargs, sizeof(fargs), 0);
                    ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
                    ggml_metal_encoder_set_buffer  (enc, bid_w,    2);
                    ggml_metal_encoder_set_buffer  (enc, bid_z,    3);
                    ggml_metal_encoder_set_buffer  (enc, bid_out,  4);
                    ggml_metal_encoder_set_threadgroup_memory_size(enc, 32 * sizeof(float), 0);
                    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);
                    return 4;
                }
            }
        }
    }

    // d[0] = norm(a)
    // d[1] = mul(d[0], b) or scale(d[0])
    // d[2] = add(d[1], c)
    if (use_fusion) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);

        if (fusion && (ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_NORM_MUL || ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_NORM_MUL_ADD)) {
            n_fuse = n;

            ctx->count_fusions(fusion);

            for (int i = 1; i < n_fuse; i++) {
                const ggml_tensor * fn = ctx->node(idx + i);
                const ggml_tensor * fs = fn->src[0] == ctx->node(idx + i - 1) ? fn->src[1] : fn->src[0];

                bid_fuse[i - 1] = ggml_metal_get_buffer_id(fs);

                args.nef1[i] = fs->ne[1];
                args.nef2[i] = fs->ne[2];
                args.nef3[i] = fs->ne[3];

                args.nbf1[i] = fs->nb[1];
                args.nbf2[i] = fs->nb[2];
                args.nbf3[i] = fs->nb[3];
            }

            if (debug_fusion > 1) {
                if (n_fuse == 2) {
                    GGML_LOG_DEBUG("%s: fuse: %s + MUL\n", __func__, ggml_op_name(op->op));
                }
                if (n_fuse == 3) {
                    GGML_LOG_DEBUG("%s: fuse: %s + MUL + ADD\n", __func__, ggml_op_name(op->op));
                }
            }
        }

        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_NORM_SCALE) {
            n_fuse = n;
            fused_norm_scale = true;

            ctx->count_fusions(fusion);

            const ggml_tensor * scale_node = ctx->node(idx + 1);
            args.scale = ggml_get_op_params_f32(scale_node, 0);

            if (debug_fusion > 1) {
                GGML_LOG_DEBUG("%s: fuse: %s + SCALE\n", __func__, ggml_op_name(op->op));
            }
        }
    }

    if (n_fuse > 1) {
        bid_dst = ggml_metal_get_buffer_id(ctx->node(idx + n_fuse - 1));

        for (int i = 1; i < n_fuse; ++i) {
            if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + i))) {
                ggml_metal_op_concurrency_reset(ctx);

                break;
            }
        }
    }

    // Fast path for Metal 4 NAX: RMS_NORM + MUL directly emits 128-row-padded F16 copy into the
    // ping-pong private GPU scratch so downstream Q/K/V and gate/up NAX GEMMs skip cast + barrier!
    if (op->op == GGML_OP_RMS_NORM && n_fuse == 2 && !fused_norm_scale && ggml_metal_library_has_tensor(lib) &&
        (ne00 % 4 == 0) && ne02 == 1 && ne03 == 1 && idx + 2 < ctx->n_nodes()) {
        ggml_tensor * f_mul = ctx->node(idx + 1);
        ggml_tensor * next  = ctx->node(idx + 2);
        if (next->op == GGML_OP_MUL_MAT && next->src[1] == f_mul && ggml_metal_op_mul_mat_use_f16_cast(next)) {
            const size_t f16_bytes = ggml_metal_op_mul_mat_extra_tmp(next);
            if (f16_bytes > 0) {
                int f16_slot = -1;
                ggml_metal_buffer_id bid_f16 = ggml_metal_op_alloc_f16_scratch(ctx, f16_bytes, f16_slot);
                GGML_ASSERT(bid_f16.metal != nullptr);

                // Check if every consumer of f_mul is an immediately following NAX F16 MUL_MAT
                // (allowing their fused ADD/GLU partners in between). If so, skip writing F32!
                bool skip_f32 = false;
                if (!f_mul->view_src && (f_mul->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
                    const int32_t total_uses = ctx->node_use_count(idx + 1);
                    int32_t matched_uses = 0;
                    for (int k = idx + 2; k < ctx->n_nodes() && matched_uses < total_uses; ++k) {
                        ggml_tensor * c = ctx->node(k);
                        if (c->op == GGML_OP_MUL_MAT && c->src[1] == f_mul &&
                            ggml_metal_op_mul_mat_use_f16_cast(c) &&
                            ggml_metal_op_mul_mat_extra_tmp(c) == f16_bytes) {
                            matched_uses++;
                        } else if (c->op == GGML_OP_ADD || c->op == GGML_OP_GLU) {
                            // allowed fused epilogue partner of one of the MUL_MATs
                            if (c->src[0] == f_mul || c->src[1] == f_mul) {
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                    if (total_uses > 0 && matched_uses == total_uses) {
                        skip_f32 = true;
                    }
                }

                auto pipeline = ggml_metal_library_get_pipeline_named(lib,
                        skip_f32 ? "kernel_rms_norm_mul_f32_4_f16_only" : "kernel_rms_norm_mul_f32_4_f16");
                int nth = 32;
                const int max_th = ggml_metal_pipeline_max_theads_per_threadgroup(pipeline);
                while (nth < args.ne00_t && nth < max_th) {
                    nth *= 2;
                }
                nth = std::min(nth, max_th);
                nth = std::min(nth, args.ne00_t);

                ggml_metal_encoder_set_pipeline(enc, pipeline);
                ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
                ggml_metal_encoder_set_buffer  (enc, bid_src0,    1);
                ggml_metal_encoder_set_buffer  (enc, bid_fuse[0], 2);
                ggml_metal_encoder_set_buffer  (enc, bid_dst,     3);
                ggml_metal_encoder_set_buffer  (enc, bid_f16,     4);

                ggml_metal_encoder_set_threadgroup_memory_size(enc, 32 * sizeof(float), 0);

                const int32_t ne01_pad = (int32_t) GGML_PAD(ne01, 128);
                ggml_metal_encoder_dispatch_threadgroups(enc, ne01_pad, 1, 1, nth, 1, 1);

                ctx->last_mm_src1           = f_mul;
                ctx->last_mm_src1_buf       = bid_dst;
                ctx->last_mm_src1_bytes     = ggml_nbytes(f_mul);
                ctx->last_mm_src1_f16       = bid_f16;
                ctx->last_mm_src1_f16_bytes = f16_bytes;
                ctx->last_mm_src1_slot      = f16_slot;

                return n_fuse;
            }
        }
    }

    auto pipeline = fused_norm_scale ?
        ggml_metal_library_get_pipeline_norm_scale(lib, op) :
        ggml_metal_library_get_pipeline_norm(lib, op, n_fuse);

    int nth = 32; // SIMD width

    while (nth < args.ne00_t && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    nth = std::min(nth, (args.ne00_t + 31)/32*32);

    const size_t smem = pipeline.smem;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0,    1);
    ggml_metal_encoder_set_buffer  (enc, bid_fuse[0], 2);
    ggml_metal_encoder_set_buffer  (enc, bid_fuse[1], 3);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,     4);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

    return n_fuse;
}

int ggml_metal_op_rope(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    // make sure we have one or more position id(ne10) per token(ne02)
    GGML_ASSERT(ne10 % ne02 == 0);
    GGML_ASSERT(ne10 >= ne02);

    const int nth = std::min(1024, ne00);

    const int n_past     = ((const int32_t *) op->op_params)[0];
    const int n_dims     = ((const int32_t *) op->op_params)[1];
    const int mode       = ((const int32_t *) op->op_params)[2];
    // skip 3, n_ctx, used in GLM RoPE, unimplemented in metal
    const int n_ctx_orig = ((const int32_t *) op->op_params)[4];

    float freq_base;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float beta_fast;
    float beta_slow;

    memcpy(&freq_base,   (const int32_t *) op->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (const int32_t *) op->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (const int32_t *) op->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (const int32_t *) op->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (const int32_t *) op->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (const int32_t *) op->op_params + 10, sizeof(float));

    // Fused 4-op attention prep:
    //   ROPE(Q) + ROPE(K) + SET_ROWS(K -> cache_k, f16) + SET_ROWS(V -> cache_v, f16)
    // Eliminates 3 dispatches and 2 full GPU memory barriers per transformer layer.
    if (ctx->use_fusion() && idx + 4 <= ctx->n_nodes() &&
        (mode == 0 || mode == GGML_ROPE_TYPE_NEOX) &&
        op->src[2] == nullptr &&
        op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 &&
        ne03 == 1 && ne3 == 1 && nb00 == sizeof(float) && nb0 == sizeof(float) &&
        (ne00 % 2) == 0 && (n_dims % 2) == 0 && ne00 >= 2 && n_dims >= 2 && n_dims <= ne00) {
        ggml_tensor * rope_k = ctx->node(idx + 1);
        ggml_tensor * s2     = ctx->node(idx + 2);
        ggml_tensor * s3     = ctx->node(idx + 3);
        if (rope_k->op == GGML_OP_ROPE &&
            s2->op == GGML_OP_SET_ROWS && s3->op == GGML_OP_SET_ROWS &&
            (rope_k->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
            (s2->flags     & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
            (s3->flags     & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
            rope_k->view_src == nullptr &&
            (rope_k->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            ctx->node_use_count(idx + 1) == 1 &&
            rope_k->src[1] == op->src[1] && rope_k->src[2] == nullptr &&
            rope_k->type == GGML_TYPE_F32 && rope_k->src[0]->type == GGML_TYPE_F32 &&
            rope_k->ne[0] == ne00 && rope_k->ne[2] == ne02 && rope_k->ne[3] == 1 &&
            rope_k->src[0]->nb[0] == sizeof(float) &&
            memcmp(rope_k->op_params, op->op_params, sizeof(op->op_params)) == 0) {
            auto src_is_rope_k = [&](const ggml_tensor * t) -> bool {
                if (!t || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
                    return false;
                }
                if (t == rope_k) {
                    return true;
                }
                return t->view_src == rope_k && t->view_offs == 0 &&
                       (t->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                       ctx->tensor_use_count(t) == 1;
            };
            ggml_tensor * set_k = nullptr;
            ggml_tensor * set_v = nullptr;
            if (src_is_rope_k(s2->src[0])) {
                set_k = s2;
                set_v = s3;
            } else if (src_is_rope_k(s3->src[0])) {
                set_k = s3;
                set_v = s2;
            }
            const int64_t kv_dim = (int64_t) ne00 * rope_k->ne[1];
            if (set_k && set_v &&
                set_k->type == GGML_TYPE_F16 && set_v->type == GGML_TYPE_F16 &&
                set_k->src[1]->type == set_v->src[1]->type &&
                (set_k->src[1]->type == GGML_TYPE_I64 || set_k->src[1]->type == GGML_TYPE_I32) &&
                set_k->src[1]->ne[0] == ne02 && set_k->src[1]->ne[1] == 1 && set_k->src[1]->ne[2] == 1 &&
                set_v->src[1]->ne[0] == ne02 && set_v->src[1]->ne[1] == 1 && set_v->src[1]->ne[2] == 1 &&
                set_k->src[0]->ne[0] == kv_dim && set_k->src[0]->ne[1] == ne02 &&
                set_k->src[0]->ne[2] == 1 && set_k->src[0]->ne[3] == 1 &&
                set_k->ne[0] == kv_dim && set_k->ne[2] == 1 && set_k->ne[3] == 1 &&
                set_v->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(set_v->src[0]) &&
                set_v->src[0]->ne[0] == kv_dim && set_v->src[0]->ne[1] == ne02 &&
                set_v->src[0]->ne[2] == 1 && set_v->src[0]->ne[3] == 1 &&
                set_v->ne[0] == kv_dim && set_v->ne[2] == 1 && set_v->ne[3] == 1 &&
                set_k->nb[0] == sizeof(ggml_fp16_t) && set_v->nb[0] == sizeof(ggml_fp16_t)) {
                const ggml_metal_buffer_id bid_q_out = ggml_metal_get_buffer_id(op);
                const ggml_metal_buffer_id bid_k_in  = ggml_metal_get_buffer_id(rope_k->src[0]);
                const ggml_metal_buffer_id bid_v_in  = ggml_metal_get_buffer_id(set_v->src[0]);
                const ggml_metal_buffer_id bid_kc    = ggml_metal_get_buffer_id(set_k);
                const ggml_metal_buffer_id bid_vc    = ggml_metal_get_buffer_id(set_v);
                const size_t q_out_bytes = ggml_nbytes(op);
                if (!ggml_metal_op::ranges_overlap(bid_q_out, q_out_bytes, bid_k_in, ggml_nbytes(rope_k->src[0])) &&
                    !ggml_metal_op::ranges_overlap(bid_q_out, q_out_bytes, bid_v_in, ggml_nbytes(set_v->src[0])) &&
                    !ggml_metal_op::ranges_overlap(bid_q_out, q_out_bytes, bid_kc,   ggml_nbytes(set_k)) &&
                    !ggml_metal_op::ranges_overlap(bid_q_out, q_out_bytes, bid_vc,   ggml_nbytes(set_v)) &&
                    !ggml_metal_op::ranges_overlap(bid_kc, ggml_nbytes(set_k), bid_k_in, ggml_nbytes(rope_k->src[0])) &&
                    !ggml_metal_op::ranges_overlap(bid_vc, ggml_nbytes(set_v), bid_v_in, ggml_nbytes(set_v->src[0]))) {
                    if (!ggml_metal_op_concurrency_check(ctx, rope_k) ||
                        !ggml_metal_op_concurrency_check(ctx, set_k) ||
                        !ggml_metal_op_concurrency_check(ctx, set_v)) {
                        ggml_metal_op_concurrency_reset(ctx);
                    }

                    ggml_metal_kargs_rope_kv kv_args = {
                        /*.d_head      =*/ ne00,
                        /*.n_head_q    =*/ ne01,
                        /*.n_head_kv   =*/ (int32_t) rope_k->ne[1],
                        /*.n_tokens    =*/ ne02,
                        /*.n_dims      =*/ n_dims,
                        /*.n_ctx_orig  =*/ n_ctx_orig,
                        /*.mode        =*/ mode,
                        /*.idx_i64     =*/ set_k->src[1]->type == GGML_TYPE_I64 ? 1 : 0,
                        /*.freq_base   =*/ freq_base,
                        /*.freq_scale  =*/ freq_scale,
                        /*.ext_factor  =*/ ext_factor,
                        /*.attn_factor =*/ attn_factor,
                        /*.beta_fast   =*/ beta_fast,
                        /*.beta_slow   =*/ beta_slow,
                        /*.nb_q_in1    =*/ nb01,
                        /*.nb_q_in2    =*/ nb02,
                        /*.nb_q_out1   =*/ nb1,
                        /*.nb_q_out2   =*/ nb2,
                        /*.nb_k_in1    =*/ rope_k->src[0]->nb[1],
                        /*.nb_k_in2    =*/ rope_k->src[0]->nb[2],
                        /*.nb_v_in1    =*/ set_v->src[0]->nb[1],
                        /*.nb_kc1      =*/ set_k->nb[1],
                        /*.nb_vc1      =*/ set_v->nb[1],
                        /*.nb_idx_k0   =*/ set_k->src[1]->nb[0],
                        /*.nb_idx_v0   =*/ set_v->src[1]->nb[0],
                    };

                    auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_rope_qk_set_kv_f32_f16");
                    ggml_metal_encoder_set_pipeline(enc, pipeline);
                    ggml_metal_encoder_set_bytes   (enc, &kv_args, sizeof(kv_args), 0);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]),     1);
                    ggml_metal_encoder_set_buffer  (enc, bid_q_out,                                2);
                    ggml_metal_encoder_set_buffer  (enc, bid_k_in,                                 3);
                    ggml_metal_encoder_set_buffer  (enc, bid_kc,                                   4);
                    ggml_metal_encoder_set_buffer  (enc, bid_v_in,                                 5);
                    ggml_metal_encoder_set_buffer  (enc, bid_vc,                                   6);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]),     7);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(set_k->src[1]),  8);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(set_v->src[1]),  9);

                    const int nth_kv = std::min(1024, std::max(32, ne00 / 2));
                    const int n_tgs  = ne01 + 2 * (int) rope_k->ne[1];
                    ggml_metal_encoder_dispatch_threadgroups(enc, n_tgs, ne02, 1, nth_kv, 1, 1);

                    // Register extra live outputs (rope_q and s2) since encode_impl only adds the last fused dst (s3)
                    if (ctx->mem_ranges) {
                        if (!ggml_mem_ranges_add_dst(ctx->mem_ranges, op) ||
                            !ggml_mem_ranges_add_dst(ctx->mem_ranges, s2)) {
                            ggml_metal_op_concurrency_reset(ctx);
                        }
                    }
                    return 4;
                }
            }
        }
    }

    // mrope
    const int sect_0 = ((const int32_t *) op->op_params)[11];
    const int sect_1 = ((const int32_t *) op->op_params)[12];
    const int sect_2 = ((const int32_t *) op->op_params)[13];
    const int sect_3 = ((const int32_t *) op->op_params)[14];

    const int n_offs = ((const int32_t *) op->op_params)[15];

    // when dst aliases src0, the channels outside the rotated window already hold the correct data
    const bool inplace = op->data == op->src[0]->data;

    ggml_metal_kargs_rope args = {
        /*.ne00        =*/ ne00,
        /*.ne01        =*/ ne01,
        /*.ne02        =*/ ne02,
        /*.ne03        =*/ ne03,
        /*.nb00        =*/ nb00,
        /*.nb01        =*/ nb01,
        /*.nb02        =*/ nb02,
        /*.nb03        =*/ nb03,
        /*.ne0         =*/ ne0,
        /*.ne1         =*/ ne1,
        /*.ne2         =*/ ne2,
        /*.ne3         =*/ ne3,
        /*.nb0         =*/ nb0,
        /*.nb1         =*/ nb1,
        /*.nb2         =*/ nb2,
        /*.nb3         =*/ nb3,
        /*.n_past      =*/ n_past,
        /*.n_dims      =*/ n_dims,
        /*.n_offs      =*/ n_offs,
        /*.n_ctx_orig  =*/ n_ctx_orig,
        /*.freq_base   =*/ freq_base,
        /*.freq_scale  =*/ freq_scale,
        /*.ext_factor  =*/ ext_factor,
        /*.attn_factor =*/ attn_factor,
        /*.beta_fast   =*/ beta_fast,
        /*.beta_slow   =*/ beta_slow,
        /* sect_0      =*/ sect_0,
        /* sect_1      =*/ sect_1,
        /* sect_2      =*/ sect_2,
        /* sect_3      =*/ sect_3,
        /* src2        =*/ op->src[2] != nullptr,
        /* inplace     =*/ inplace,
    };

    auto pipeline = ggml_metal_library_get_pipeline_rope(lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    if (op->src[2]) {
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), 3);
    } else {
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 3);
    }
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         4);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

    return 1;
}

int ggml_metal_op_im2col(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t s0 = ((const int32_t *)(op->op_params))[0];
    const int32_t s1 = ((const int32_t *)(op->op_params))[1];
    const int32_t p0 = ((const int32_t *)(op->op_params))[2];
    const int32_t p1 = ((const int32_t *)(op->op_params))[3];
    const int32_t d0 = ((const int32_t *)(op->op_params))[4];
    const int32_t d1 = ((const int32_t *)(op->op_params))[5];

    const bool is_2D = ((const int32_t *)(op->op_params))[6] == 1;

    const int32_t N  = op->src[1]->ne[is_2D ? 3 : 2];
    const int32_t IC = op->src[1]->ne[is_2D ? 2 : 1];
    const int32_t IH = is_2D ? op->src[1]->ne[1] : 1;
    const int32_t IW =         op->src[1]->ne[0];

    const int32_t KH = is_2D ? op->src[0]->ne[1] : 1;
    const int32_t KW =         op->src[0]->ne[0];

    const int32_t OH = is_2D ? op->ne[2] : 1;
    const int32_t OW =         op->ne[1];

    const int32_t CHW = IC * KH * KW;

    const uint64_t ofs0 = op->src[1]->nb[is_2D ? 3 : 2] / 4;
    const uint64_t ofs1 = op->src[1]->nb[is_2D ? 2 : 1] / 4;

    ggml_metal_kargs_im2col args = {
        /*.ofs0 =*/ ofs0,
        /*.ofs1 =*/ ofs1,
        /*.IW   =*/ IW,
        /*.IH   =*/ IH,
        /*.CHW  =*/ CHW,
        /*.s0   =*/ s0,
        /*.s1   =*/ s1,
        /*.p0   =*/ p0,
        /*.p1   =*/ p1,
        /*.d0   =*/ d0,
        /*.d1   =*/ d1,
        /*.N    =*/ N,
        /*.KH   =*/ KH,
        /*.KW   =*/ KW,
        /*.KHW  =*/ KH * KW,
    };

    auto pipeline = ggml_metal_library_get_pipeline_im2col(lib, op);

    if (KH*KW <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        const uint64_t ntptg0 = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)/(KH*KW), N);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

        ggml_metal_encoder_dispatch_threadgroups(enc, IC, OH, OW, ntptg0, KH, KW);
    } else {
        const uint64_t n_threads = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), N);
        const int64_t  quotient  = N / n_threads + (N % n_threads > 0 ? 1 : 0);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

        ggml_metal_encoder_dispatch_threadgroups(enc, quotient * CHW, OH, OW, n_threads, 1, 1);
    }

    return 1;
}

// number of reduction splits of the conv_2d matmul kernels
// A small output with a long reduction leaves the GPU idle, so the reduction is split until there are about 1M partial sums.
static int ggml_metal_op_conv_2d_nsplit(const ggml_tensor * op, int32_t * nk) {
    const int64_t K      = op->src[0]->ne[0]*op->src[0]->ne[1]*op->src[0]->ne[2];
    const int64_t nsteps = (K + 31)/32;
    const int64_t ne     = ggml_nelements(op);

    // at least 3 reduction steps of 32 per split, at most 32 splits
    const int64_t nsplit = std::max<int64_t>(1, std::min<int64_t>({ (1024*1024 + ne - 1)/ne, nsteps/3, 32 }));
    const int64_t steps  = (nsteps + nsplit - 1)/nsplit;

    if (nk) {
        *nk = (int32_t) (steps*32);
    }

    return (int) ((nsteps + steps - 1)/steps);
}

size_t ggml_metal_op_conv_2d_extra_tmp(const ggml_tensor * op) {
    assert(op->op == GGML_OP_CONV_2D);

    const int nsplit = ggml_metal_op_conv_2d_nsplit(op, nullptr);

    // partial sums of the reduction splits
    return nsplit > 1 ? nsplit*ggml_nelements(op)*sizeof(float) : 0;
}

int ggml_metal_op_conv_2d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(ggml_is_contiguous(op->src[0]));
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32);

    const int32_t s0 = ((const int32_t *) op->op_params)[0];
    const int32_t s1 = ((const int32_t *) op->op_params)[1];
    const int32_t p0 = ((const int32_t *) op->op_params)[2];
    const int32_t p1 = ((const int32_t *) op->op_params)[3];
    const int32_t d0 = ((const int32_t *) op->op_params)[4];
    const int32_t d1 = ((const int32_t *) op->op_params)[5];

    ggml_metal_kargs_conv_2d args = {
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.IW   =*/ ne10,
        /*.IH   =*/ ne11,
        /*.KW   =*/ ne00,
        /*.KH   =*/ ne01,
        /*.IC   =*/ ne02,
        /*.OC   =*/ ne03,
        /*.OW   =*/ ne0,
        /*.OH   =*/ ne1,
        /*.N    =*/ ne3,
        /*.s0   =*/ s0,
        /*.s1   =*/ s1,
        /*.p0   =*/ p0,
        /*.p1   =*/ p1,
        /*.d0   =*/ d0,
        /*.d1   =*/ d1,
        /*.nk   =*/ 0,
    };

    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx->dev);

    // the matmul kernels walk the patches with 32-bit byte offsets inside an image
    // larger images, possibly a strided view, take the generic kernel
    const uint64_t max_off = (ne12 - 1)*nb12 + (ne11 - 1)*nb11 + (ne10 - 1)*nb10 + sizeof(float);
    const bool     fits_32 = max_off <= UINT32_MAX;

    if (props_dev->has_simdgroup_mm && fits_32) {
        auto pipeline = ggml_metal_library_get_pipeline_conv_2d_mm(lib, op);

        const int nr0 = pipeline.nr0;
        const int nr1 = pipeline.nr1;
        const int nsg = pipeline.nsg;

        const int64_t NP = ne3*ne1*ne0;
        const int64_t OC = ne03;

        const int nsplit = ggml_metal_op_conv_2d_nsplit(op, &args.nk);

        ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(op);
        ggml_metal_buffer_id bid_tmp = bid_dst;
        bid_tmp.offs += ggml_nbytes(op);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer  (enc, nsplit > 1 ? bid_tmp : bid_dst,       3);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);

        if (props_dev->has_tensor) {
            // per image: nr0 positions times nr1 channels per threadgroup
            const int64_t OHW = ne1*ne0;
            ggml_metal_encoder_dispatch_threadgroups(enc, (OC + nr1 - 1)/nr1, (OHW + nr0 - 1)/nr0, ne3*nsplit, 32, nsg, 1);
        } else {
            ggml_metal_encoder_dispatch_threadgroups(enc, (NP + nr1 - 1)/nr1, (OC + nr0 - 1)/nr0, nsplit, 32, nsg, 1);
        }

        if (nsplit > 1) {
            GGML_ASSERT(ggml_is_contiguous(op));

            // sync the 2 kernels
            ggml_metal_op_concurrency_reset(ctx);

            ggml_metal_kargs_conv_2d_reduce args0 = {
                /*.ne     =*/ (int32_t) ggml_nelements(op),
                /*.nsplit =*/ nsplit,
            };

            auto pipeline0 = ggml_metal_library_get_pipeline_conv_2d_mm_reduce(lib, op);

            ggml_metal_encoder_set_pipeline(enc, pipeline0);
            ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_tmp, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_dst, 2);

            ggml_metal_encoder_dispatch_threadgroups(enc, (args0.ne + 255)/256, 1, 1, 256, 1, 1);
        }

        return 1;
    }

    auto pipeline = ggml_metal_library_get_pipeline_conv_2d(lib, op);

    int nth = ggml_metal_pipeline_max_theads_per_threadgroup(pipeline);
    nth = std::min(nth, 256);
    nth = std::max(nth, 1);

    const uint64_t n_out = ggml_nelements(op);

    uint64_t tg = (n_out + nth - 1)/nth;
    tg = std::max<uint64_t>(tg, 1);
    tg = std::min<uint64_t>(tg, (uint64_t) std::numeric_limits<int>::max());

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, tg, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_conv_2d_dw(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_BF16 || op->src[0]->type == GGML_TYPE_F32);

    const int32_t s0 = ((const int32_t *) op->op_params)[0];
    const int32_t s1 = ((const int32_t *) op->op_params)[1];
    const int32_t p0 = ((const int32_t *) op->op_params)[2];
    const int32_t p1 = ((const int32_t *) op->op_params)[3];
    const int32_t d0 = ((const int32_t *) op->op_params)[4];
    const int32_t d1 = ((const int32_t *) op->op_params)[5];

    ggml_metal_kargs_conv_2d_dw args = {
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb03,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.IW   =*/ ne10,
        /*.IH   =*/ ne11,
        /*.KW   =*/ ne00,
        /*.KH   =*/ ne01,
        /*.C    =*/ ne12,
        /*.OW   =*/ ne0,
        /*.OH   =*/ ne1,
        /*.N    =*/ ne13,
        /*.s0   =*/ s0,
        /*.s1   =*/ s1,
        /*.p0   =*/ p0,
        /*.p1   =*/ p1,
        /*.d0   =*/ d0,
        /*.d1   =*/ d1,
    };

    const bool use_tiled = (nb12 < nb10);

    auto pipeline = ggml_metal_library_get_pipeline_conv_2d_dw(lib, op, use_tiled);

    int nth = ggml_metal_pipeline_max_theads_per_threadgroup(pipeline);
    nth = std::min(nth, 256);
    nth = std::max(nth, 1);

    const int32_t OW = ne0;
    const int32_t OH = ne1;
    const int32_t C  = ne12;
    const int32_t N  = ne13;

    const int tg_x = use_tiled ? (C + nth - 1) / nth : (OW + nth - 1) / nth;
    const int tg_y = OH;
    const int tg_z = use_tiled ? OW * N : C * N;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, tg_x, tg_y, tg_z, nth, 1, 1);

    return 1;
}

int ggml_metal_op_conv_3d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    // 1. Extract standard dimensions and byte strides
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    // 2. Extract hyperparams from op_params
    const int32_t s0 = ((const int32_t *)(op->op_params))[0];
    const int32_t s1 = ((const int32_t *)(op->op_params))[1];
    const int32_t s2 = ((const int32_t *)(op->op_params))[2];
    const int32_t p0 = ((const int32_t *)(op->op_params))[3];
    const int32_t p1 = ((const int32_t *)(op->op_params))[4];
    const int32_t p2 = ((const int32_t *)(op->op_params))[5];
    const int32_t d0 = ((const int32_t *)(op->op_params))[6];
    const int32_t d1 = ((const int32_t *)(op->op_params))[7];
    const int32_t d2 = ((const int32_t *)(op->op_params))[8];
    const int32_t IC = ((const int32_t *)(op->op_params))[9];
    const int32_t N  = ((const int32_t *)(op->op_params))[10];
    const int32_t OC = ((const int32_t *)(op->op_params))[11];

    // 3. Build the parameter struct using the macro-generated variables
    ggml_metal_kargs_conv_3d args = {
        /*.IW =*/ (int32_t)op->src[1]->ne[0],
        /*.IH =*/ (int32_t)op->src[1]->ne[1],
        /*.ID =*/ (int32_t)op->src[1]->ne[2],
        /*.OW =*/ (int32_t)op->ne[0],
        /*.OH =*/ (int32_t)op->ne[1],
        /*.OD =*/ (int32_t)op->ne[2],
        /*.KW =*/ (int32_t)op->src[0]->ne[0],
        /*.KH =*/ (int32_t)op->src[0]->ne[1],
        /*.KD =*/ (int32_t)op->src[0]->ne[2],
        s0, s1, s2,
        p0, p1, p2,
        d0, d1, d2,
        IC, N, OC,
        nb00, nb01, nb02, nb03, // Weight strides
        nb10, nb11, nb12, nb13, // Input strides
        nb0,  nb1,  nb2,  nb3   // Output strides
    };

    // 4. Fetch the JIT pipeline
    auto pipeline = ggml_metal_library_get_pipeline_conv_3d(lib, op);

    // 5. Grid mapping
    int nth0 = 32; // Standard SIMD width for Apple Silicon
    int nth1 = 1;
    int nth2 = 1;

    int64_t spatial_volume = args.OW * args.OH * args.OD;

    int ntg0 = (spatial_volume + nth0 - 1) / nth0;
    int ntg1 = args.OC;
    int ntg2 = args.N;

    // 6. Bind and Dispatch via the ggml C wrapper
    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, ntg0, ntg1, ntg2, nth0, nth1, nth2);

    return 1;
}

int ggml_metal_op_conv_transpose_1d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t s0 = ((const int32_t *)(op->op_params))[0];

    const int32_t IC = op->src[1]->ne[1];
    const int32_t IL = op->src[1]->ne[0];

    const int32_t K  = op->src[0]->ne[0];

    const int32_t OL = op->ne[0];
    const int32_t OC = op->ne[1];

    ggml_metal_kargs_conv_transpose_1d args = {
        /*.IC  =*/ IC,
        /*.IL  =*/ IL,
        /*.K   =*/ K,
        /*.s0  =*/ s0,
        /*.nb0 =*/ nb0,
        /*.nb1 =*/ nb1,
    };

    auto pipeline = ggml_metal_library_get_pipeline_conv_transpose_1d(lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, OL, OC, 1, 1, 1, 1);

    return 1;
}

int ggml_metal_op_col2im_1d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const int32_t s0 = ((const int32_t *)(op->op_params))[0];
    const int32_t OC = ((const int32_t *)(op->op_params))[1];
    const int32_t p0 = ((const int32_t *)(op->op_params))[2];

    const int32_t K_OC  = (int32_t) op->src[0]->ne[0];
    const int32_t T_in  = (int32_t) op->src[0]->ne[1];
    const int32_t K     = K_OC / OC;
    const int32_t T_out = (int32_t) op->ne[0];

    ggml_metal_kargs_col2im_1d args = {
        /*.T_in  =*/ T_in,
        /*.T_out =*/ T_out,
        /*.OC    =*/ OC,
        /*.K     =*/ K,
        /*.K_OC  =*/ K_OC,
        /*.s0    =*/ s0,
        /*.p0    =*/ p0,
    };

    auto pipeline = ggml_metal_library_get_pipeline_col2im_1d(lib, op);

    const int total = T_out * OC;
    const int nth   = 256;
    const int ntg   = (total + nth - 1) / nth;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ntg, 1, 1, nth, 1, 1);

    return 1;
}

// Dispatch the fused snake kernel from the matched mul -> sin -> sqr -> mul -> add chain.
// idx points at the leading mul. The caller has validated the chain.
int ggml_metal_op_snake_fused(ggml_metal_op_t ctx, int idx) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * mul0 = ctx->node(idx + 0);
    const ggml_tensor * sqr  = ctx->node(idx + 2);
    const ggml_tensor * mul1 = ctx->node(idx + 3);
    ggml_tensor *       add  = ctx->node(idx + 4);

    const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
    const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];
    const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

    const int T     = (int) x->ne[0];
    const int C     = (int) x->ne[1];
    const int total = T * C;

    // the encode loop pre-checked the leading mul only, check the rest of the chain
    for (int i = 1; i < 5; ++i) {
        if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + i))) {
            ggml_metal_op_concurrency_reset(ctx);

            break;
        }
    }

    auto pipeline = ggml_metal_library_get_pipeline_snake(lib, x->type);

    ggml_metal_kargs_snake args = {
        /*.T =*/ T,
        /*.C =*/ C,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(x),     1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(a),     2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(inv_b), 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(add),   4);

    const int nth = 256;
    const int ntg = (total + nth - 1) / nth;
    ggml_metal_encoder_dispatch_threadgroups(enc, ntg, 1, 1, nth, 1, 1);

    return 5;
}

int ggml_metal_op_conv_transpose_2d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t s0 = ((const int32_t *)(op->op_params))[0];

    const int32_t IC = op->src[1]->ne[2];
    const int32_t IH = op->src[1]->ne[1];
    const int32_t IW = op->src[1]->ne[0];

    const int32_t KH = op->src[0]->ne[1];
    const int32_t KW = op->src[0]->ne[0];

    const int32_t OW = op->ne[0];
    const int32_t OH = op->ne[1];
    const int32_t OC = op->ne[2];
    const int32_t N  = op->src[1]->ne[3];

    ggml_metal_kargs_conv_transpose_2d args = {
        /*.IC  =*/ IC,
        /*.IH  =*/ IH,
        /*.IW  =*/ IW,
        /*.KH  =*/ KH,
        /*.KW  =*/ KW,
        /*.OC  =*/ OC,
        /*.s0  =*/ s0,
        /*.nb0 =*/ nb0,
        /*.nb1 =*/ nb1,
        /*.nb2 =*/ nb2,
        /*.nb3 =*/ nb3,
    };

    auto pipeline = ggml_metal_library_get_pipeline_conv_transpose_2d(lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    // Metal requires buffer size to be multiple of 16 bytes
    const size_t smem = GGML_PAD(KW * KH * sizeof(float), 16);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, OW, OH, OC * N, KW, KH, 1);

    return 1;
}

int ggml_metal_op_upscale(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    float sf0 = (float)ne0/op->src[0]->ne[0];
    float sf1 = (float)ne1/op->src[0]->ne[1];
    float sf2 = (float)ne2/op->src[0]->ne[2];
    float sf3 = (float)ne3/op->src[0]->ne[3];

    const int32_t mode_flags = ggml_get_op_params_i32(op, 0);

    float poffs = 0.5f;

    if (mode_flags & GGML_SCALE_FLAG_ALIGN_CORNERS) {
        poffs = 0.0f;
        sf0 = ne0 > 1 && ne00 > 1 ? (float)(ne0 - 1) / (ne00 - 1) : sf0;
        sf1 = ne1 > 1 && ne01 > 1 ? (float)(ne1 - 1) / (ne01 - 1) : sf1;
    }

    ggml_metal_kargs_upscale args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.ne03  =*/ ne03,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.ne2   =*/ ne2,
        /*.ne3   =*/ ne3,
        /*.nb0   =*/ nb0,
        /*.nb1   =*/ nb1,
        /*.nb2   =*/ nb2,
        /*.nb3   =*/ nb3,
        /*.sf0   =*/ sf0,
        /*.sf1   =*/ sf1,
        /*.sf2   =*/ sf2,
        /*.sf3   =*/ sf3,
        /*.poffs =*/ poffs,
    };

    auto pipeline = ggml_metal_library_get_pipeline_upscale(lib, op);

    const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne0);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne1, ne2, ne3, nth, 1, 1);

    return 1;
}

int ggml_metal_op_roll(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t s0 = ggml_get_op_params_i32(op, 0);
    const int32_t s1 = ggml_get_op_params_i32(op, 1);
    const int32_t s2 = ggml_get_op_params_i32(op, 2);
    const int32_t s3 = ggml_get_op_params_i32(op, 3);

    ggml_metal_kargs_roll args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.s0   =*/ s0,
        /*.s1   =*/ s1,
        /*.s2   =*/ s2,
        /*.s3   =*/ s3
    };

    auto pipeline = ggml_metal_library_get_pipeline_roll(lib, op);

    const int nth = std::min(1024, ne0);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne1, ne2, ne3, nth, 1, 1);

    return 1;
}

int ggml_metal_op_pad(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    ggml_metal_kargs_pad args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.lp0  =*/ ggml_get_op_params_i32(op, 0),
        /*.lp1  =*/ ggml_get_op_params_i32(op, 2),
        /*.lp2  =*/ ggml_get_op_params_i32(op, 4),
        /*.lp3  =*/ ggml_get_op_params_i32(op, 6),
    };

    auto pipeline = ggml_metal_library_get_pipeline_pad(lib, op);

    const int nth_max = MIN(64, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    const int nth = MIN(args.ne0, nth_max);
    const int nk0 = (args.ne0 + 1024 - 1)/1024; // note: 1024 is hardcoded in the kernel!

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, nk0*ne1, ne2, ne3, nth, 1, 1);

    return 1;
}

int ggml_metal_op_pad_reflect_1d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    ggml_metal_kargs_pad_reflect_1d args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.p0 =*/ ((const int32_t *)(op->op_params))[0],
        /*.p1 =*/ ((const int32_t *)(op->op_params))[1]
    };

    auto pipeline = ggml_metal_library_get_pipeline_pad_reflect_1d(lib, op);

    const int nth = std::min(1024, ne0);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne1, ne2, ne3, nth, 1, 1);

    return 1;
}

int ggml_metal_op_arange(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    float start;
    float step;

    memcpy(&start, ((const int32_t *) op->op_params) + 0, sizeof(float));
    memcpy(&step,  ((const int32_t *) op->op_params) + 2, sizeof(float));

    ggml_metal_kargs_arange args = {
        /*.ne0   =*/ ne0,
        /*.start =*/ start,
        /*.step  =*/ step
    };

    const int nth = std::min(1024, ne0);

    auto pipeline = ggml_metal_library_get_pipeline_arange(lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op), 1);

    ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_timestep_embedding(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int dim        = op->op_params[0];
    const int max_period = op->op_params[1];

    ggml_metal_kargs_timestep_embedding args = {
        /*.nb1 =*/ nb1,
        /*.dim =*/ dim,
        /*.max_period =*/ max_period,
    };

    auto pipeline = ggml_metal_library_get_pipeline_timestep_embedding(lib, op);

    const int nth = std::max(1, std::min(1024, dim/2));

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne00, 1, 1, nth, 1, 1);

    return 1;
}

size_t ggml_metal_op_argmax_extra(const ggml_tensor * op) {
    assert(op->op == GGML_OP_ARGMAX);

    const int64_t ne00 = op->src[0]->ne[0];
    const int64_t ne01 = op->src[0]->ne[1];

    int npart = 1;
    if (ne00 > N_ARGMAX_CHUNK) {
        npart = (int) std::min<int64_t>(N_ARGMAX_NPART_MAX, (ne00 + N_ARGMAX_CHUNK - 1)/N_ARGMAX_CHUNK);
    }

    if (npart == 1) {
        return 0;
    }

    // partial max + partial argmax for every row
    return (sizeof(float) + sizeof(int32_t)) * npart * ne01;
}

int ggml_metal_op_argmax(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int64_t nrows = ggml_nrows(op->src[0]);

    int npart = 1;
    if (ne00 > N_ARGMAX_CHUNK) {
        npart = (int) std::min<int64_t>(N_ARGMAX_NPART_MAX, (ne00 + N_ARGMAX_CHUNK - 1)/N_ARGMAX_CHUNK);
    }

    ggml_metal_kargs_argmax args = {
        /*.ne00  = */ ne00,
        /*.nb01  = */ nb01,
        /*.npart = */ npart,
        /*.ne01  = */ ne01,
    };

    const size_t smem = 32*(sizeof(float) + sizeof(int32_t));

    if (npart > 1) {
        auto pipeline_part = ggml_metal_library_get_pipeline_argmax_part(lib);
        auto pipeline_final = ggml_metal_library_get_pipeline_argmax_final(lib);

        ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(op);
        ggml_metal_buffer_id bid_tmp = bid_dst;
        bid_tmp.offs += ggml_nbytes(op);

        ggml_metal_encoder_set_pipeline(enc, pipeline_part);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, bid_tmp, 2);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, npart, nrows, 1, 256, 1, 1);

        ggml_metal_op_concurrency_reset(ctx);

        int nth = 32; // SIMD width
        while (nth < npart && nth < 256) {
            nth *= 2;
        }

        ggml_metal_encoder_set_pipeline(enc, pipeline_final);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_tmp, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_dst, 2);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, nrows, 1, 1, nth, 1, 1);

        return 1;
    }

    auto pipeline = ggml_metal_library_get_pipeline_argmax(lib, op);

    const int max_th = std::min(1024, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    const int nth_cap = (nrows <= 4 && ne00 >= 1024) ? max_th : 256;
    int nth = 32; // SIMD width
    while (nth < ne00 && nth * nrows < nth_cap) {
        nth *= 2;
    }
    nth = std::min(nth, max_th);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, nrows, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_argsort(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline = ggml_metal_library_get_pipeline_argsort(lib, op);

    // bitonic sort requires the number of elements to be power of 2
    int nth = 1;
    while (nth < ne00 && 2*nth <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    const int npr = (ne00 + nth - 1)/nth;

    // Metal kernels require the buffer size to be multiple of 16 bytes
    // https://developer.apple.com/documentation/metal/mtlcomputecommandencoder/1443142-setthreadgroupmemorylength
    const size_t smem = GGML_PAD(nth*sizeof(int32_t), 16);

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_buffer_id bid_tmp = bid_dst;
    bid_tmp.offs += ggml_nbytes(op);

    if ((int) ceil(std::log(npr) / std::log(2)) % 2 == 1) {
        std::swap(bid_dst, bid_tmp);
    }

    ggml_metal_kargs_argsort args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.ne03  =*/ ne03,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.ne2   =*/ ne2,
        /*.ne3   =*/ ne3,
        /*.top_k =*/ nth,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, npr*ne01, ne02, ne03, nth, 1, 1);

    auto pipeline_merge = ggml_metal_library_get_pipeline_argsort_merge(lib, op);

    int len = nth;

    while (len < ne00) {
        ggml_metal_op_concurrency_reset(ctx);

        ggml_metal_kargs_argsort_merge args_merge = {
            /*.ne00  =*/ ne00,
            /*.ne01  =*/ ne01,
            /*.ne02  =*/ ne02,
            /*.ne03  =*/ ne03,
            /*.nb00  =*/ nb00,
            /*.nb01  =*/ nb01,
            /*.nb02  =*/ nb02,
            /*.nb03  =*/ nb03,
            /*.ne0   =*/ ne0,
            /*.ne1   =*/ ne1,
            /*.ne2   =*/ ne2,
            /*.ne3   =*/ ne3,
            /*.top_k =*/ ne00,
            /*.len   =*/ len,
        };

        // merges per row
        const int nm = (ne00 + 2*len - 1) / (2*len);

        const int nth = std::min(512, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline_merge));

        ggml_metal_encoder_set_pipeline(enc, pipeline_merge);
        ggml_metal_encoder_set_bytes   (enc, &args_merge, sizeof(args_merge), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);
        ggml_metal_encoder_set_buffer  (enc, bid_tmp,  3);

        ggml_metal_encoder_dispatch_threadgroups(enc, nm*ne01, ne02, ne03, nth, 1, 1);

        std::swap(bid_dst, bid_tmp);

        len <<= 1;
    }

    return 1;
}

// bitonic-sort + merge fallback: efficient when k is small and there are few rows,
// where the single-workgroup-per-row radix-select cannot reach enough parallelism
static void ggml_metal_op_top_k_bitonic(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline = ggml_metal_library_get_pipeline_top_k(lib, op);

    // bitonic sort requires the number of elements to be power of 2
    int nth = 1;
    while (nth < ne00 && 2*nth <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    // blocks per row
    const int npr = (ne00 + nth - 1)/nth;

    const size_t smem = GGML_PAD(nth*sizeof(int32_t), 16);

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_buffer_id bid_tmp = bid_dst;
    bid_tmp.offs += sizeof(int32_t)*ggml_nelements(op->src[0]);

    if ((int) ceil(std::log(npr) / std::log(2)) % 2 == 1) {
        std::swap(bid_dst, bid_tmp);
    }

    const int top_k = ne0;

    ggml_metal_kargs_argsort args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.ne03  =*/ ne03,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.ne2   =*/ ne2,
        /*.ne3   =*/ ne3,
        /*.top_k =*/ std::min(nth, top_k), // for each block, keep just the top_k indices
    };

    if (npr > 1) {
        args.ne0 = (npr - 1)*args.top_k + std::min(ne00 - (npr - 1)*nth, args.top_k);
    }

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, npr*ne01, ne02, ne03, nth, 1, 1);

    auto pipeline_merge = ggml_metal_library_get_pipeline_top_k_merge(lib, op);

    int len = args.top_k;

    while (len < args.ne0) {
        ggml_metal_op_concurrency_reset(ctx);

        // merges per row
        const int nm = (args.ne0 + 2*len - 1) / (2*len);

        const int nth = std::min(512, std::min(len, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline_merge)));

        ggml_metal_kargs_argsort_merge args_merge = {
            /*.ne00  =*/ ne00,
            /*.ne01  =*/ ne01,
            /*.ne02  =*/ ne02,
            /*.ne03  =*/ ne03,
            /*.nb00  =*/ nb00,
            /*.nb01  =*/ nb01,
            /*.nb02  =*/ nb02,
            /*.nb03  =*/ nb03,
            /*.ne0   =*/ args.ne0,
            /*.ne1   =*/ ne1,
            /*.ne2   =*/ ne2,
            /*.ne3   =*/ ne3,
            /*.top_k =*/ nm == 1 ? top_k : args.ne0, // the final merge outputs top_k elements
            /*.len   =*/ len,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline_merge);
        ggml_metal_encoder_set_bytes   (enc, &args_merge, sizeof(args_merge), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);
        ggml_metal_encoder_set_buffer  (enc, bid_tmp,  3);

        ggml_metal_encoder_dispatch_threadgroups(enc, nm*ne01, ne02, ne03, nth, 1, 1);

        std::swap(bid_dst, bid_tmp);

        len <<= 1;
    }
}

// radix-select: one workgroup per row. Maps each float to an order-preserving unsigned
// key, finds the k-th largest via 4 radix-8 histogram passes, then compacts the top-k
// indices. Fast for large k and/or many rows.
static void ggml_metal_op_top_k_radix(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);

    auto pipeline = ggml_metal_library_get_pipeline_top_k_radix(lib, op);

    // one workgroup per row; radix-select the k-th largest value
    const int nth = std::min(1024, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    ggml_metal_kargs_top_k args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.ne03  =*/ ne03,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.top_k =*/ (int32_t) op->ne[0],
    };

    // shared memory: 256-entry histogram + bucket/above scalars
    const size_t smem_histo  = GGML_PAD(256*sizeof(uint32_t), 16);
    const size_t smem_bucket = GGML_PAD(    sizeof(uint32_t), 16);
    const size_t smem_above  = GGML_PAD(    sizeof(uint32_t), 16);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem_histo,  0);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem_bucket, 1);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem_above,  2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);
}

int ggml_metal_op_topk_moe(ggml_metal_op_t ctx, int idx) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    int n_fuse = 1;
    const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n_fuse);
    if (!fusion || ggml_metal_fusion_get_id(fusion) != GGML_METAL_FUSION_TOPK_MOE) {
        return 1;
    }

    ggml_tensor * first  = ctx->node(idx);
    ggml_tensor * logits = first->src[0];

    // the unary chains score with sigmoid or sqrt(softplus) and rank biased scores
    const bool with_unary = first->op == GGML_OP_UNARY;
    const int  gating     = !with_unary ? 0 : ggml_get_unary_op(first) == GGML_UNARY_OP_SOFTPLUS ? 1 : 2;

    ggml_tensor * get_rows  = nullptr;
    ggml_tensor * sum_rows  = nullptr;
    ggml_tensor * prob_bias = nullptr;
    int sum_rows_pos = -1;
    for (int j = 0; j < n_fuse; ++j) {
        ggml_tensor * node = ctx->node(idx + j);
        if (node->op == GGML_OP_GET_ROWS) { get_rows = node; }
        if (node->op == GGML_OP_ADD)      { prob_bias = node->src[1]; }
        if (node->op == GGML_OP_SUM_ROWS) { sum_rows = node; sum_rows_pos = j; }
    }

    ggml_tensor * ids     = get_rows->src[1];
    ggml_tensor * weights = ctx->node(idx + n_fuse - 1);

    const bool with_norm  = sum_rows != nullptr;
    const bool with_scale = weights->op == GGML_OP_SCALE;

    const int64_t n_expert      = logits->ne[0];
    const int64_t n_tokens      = logits->ne[1];
    const int64_t n_expert_used = ids->ne[0];

    float clamp = -INFINITY;
    float bias  = 0.0f;
    if (with_norm) {
        ggml_tensor * denom_node = ctx->node(idx + sum_rows_pos + 1);
        if (denom_node->op == GGML_OP_SCALE) {
            bias = ggml_get_op_params_f32(denom_node, 1);
        } else {
            clamp = ggml_get_op_params_f32(denom_node, 0);
        }
    }

    float scale = 1.0f;
    if (with_scale) {
        scale = ggml_get_op_params_f32(weights, 0);
    }

    ggml_metal_kargs_topk_moe args = {
        /*.ne01      =*/ (int32_t) n_tokens,
        /*.nb01      =*/ logits->nb[1],
        /*.nb1_ids   =*/ ids->nb[1],
        /*.clamp =*/ clamp,
        /*.bias  =*/ bias,
        /*.scale =*/ scale,
    };

    auto pipeline = ggml_metal_library_get_pipeline_topk_moe(lib, (int32_t) n_expert, (int32_t) n_expert_used,
            with_norm, gating, prob_bias != nullptr);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(logits),  1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(weights), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(ids),     3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(prob_bias ? prob_bias : logits), 4);

    ggml_metal_encoder_dispatch_threadgroups(enc, (uint32_t) n_tokens, 1, 1, 32, 1, 1);

    ctx->count_fusions(fusion);

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: %s + ARGSORT + GET_ROWS\n", __func__,
                gating == 1 ? "SOFTPLUS + SQRT" : gating == 2 ? "SIGMOID" : "SOFT_MAX");
    }

    return n_fuse;
}

int ggml_metal_op_moe_reduce(ggml_metal_op_t ctx, int idx) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    int n_fuse = 1;
    const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n_fuse);
    if (!fusion || ggml_metal_fusion_get_id(fusion) != GGML_METAL_FUSION_MOE_REDUCE) {
        return 1;
    }

    ggml_tensor * mul     = ctx->node(idx);
    ggml_tensor * experts = mul->src[0];
    ggml_tensor * weights = mul->src[1];
    ggml_tensor * dst     = ctx->node(idx + n_fuse - 1);

    ggml_metal_kargs_moe_reduce args = {
        /*.ne00 =*/ (int32_t) experts->ne[0],
        /*.ne02 =*/ (int32_t) experts->ne[2],
    };

    auto pipeline = ggml_metal_library_get_pipeline_moe_reduce(lib, (int32_t) experts->ne[1]);

    const int nth = std::min(256, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    const int n_col_tiles = (args.ne00 + nth - 1) / nth;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(experts), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(weights), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(dst),     3);

    ggml_metal_encoder_dispatch_threadgroups(enc, (uint32_t) args.ne02, (uint32_t) n_col_tiles, 1, nth, 1, 1);

    ctx->count_fusions(fusion);

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: MOE_REDUCE\n", __func__);
    }

    return n_fuse;
}

static int ggml_metal_op_top_k_bitonic_ncols_thold(void) {
    return 128;
}

bool ggml_metal_op_top_k_use_radix(const ggml_tensor * op) {
    GGML_ASSERT(op->op == GGML_OP_TOP_K);

    const int ncols = op->src[0]->ne[0];

    return ncols > ggml_metal_op_top_k_bitonic_ncols_thold();
}

size_t ggml_metal_op_top_k_extra(const ggml_tensor * op) {
    GGML_ASSERT(op->op == GGML_OP_TOP_K);

    const int64_t nrows = ggml_nrows(op->src[0]);
    const size_t tensor_bytes = ggml_nbytes(op);

    size_t total;
    if (ggml_metal_op_top_k_use_radix(op)) {
        const size_t bitonic = 2*sizeof(int32_t)*ggml_metal_op_top_k_bitonic_ncols_thold()*nrows;
        total = tensor_bytes > bitonic ? tensor_bytes : bitonic;
    } else {
        total = 2*sizeof(int32_t)*ggml_nelements(op->src[0]);
    }

    return total - tensor_bytes;
}

int ggml_metal_op_top_k(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    if (ggml_metal_op_top_k_use_radix(op)) {
        ggml_metal_op_top_k_radix(ctx, idx);
    } else {
        ggml_metal_op_top_k_bitonic(ctx, idx);
    }

    return 1;
}

int ggml_metal_op_tri(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    ggml_metal_kargs_tri args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.ne03  =*/ ne03,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.ne2   =*/ ne2,
        /*.ne3   =*/ ne3,
        /*.nb0   =*/ nb0,
        /*.nb1   =*/ nb1,
        /*.nb2   =*/ nb2,
        /*.nb3   =*/ nb3,
    };

    auto pipeline = ggml_metal_library_get_pipeline_tri(lib, op);

    int nth = 32; // SIMD width

    while (nth < ne00 && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    nth = std::min(nth, ne00);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

    return 1;
}

int ggml_metal_op_opt_step_adamw(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline = ggml_metal_library_get_pipeline_opt_step_adamw(lib, op);

    const int64_t np = ggml_nelements(op->src[0]);
    ggml_metal_kargs_opt_step_adamw args = {
        /*.np =*/ np,
    };

    int ida = 0;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[3]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[4]), ida++);

    const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne0);
    const int64_t n = (np + nth - 1) / nth;

    ggml_metal_encoder_dispatch_threadgroups(enc, n, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_opt_step_sgd(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline = ggml_metal_library_get_pipeline_opt_step_sgd(lib, op);

    const int64_t np = ggml_nelements(op->src[0]);
    ggml_metal_kargs_opt_step_sgd args = {
        /*.np =*/ np,
    };

    int ida = 0;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), ida++);

    const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne0);
    const int64_t n = (np + nth - 1) / nth;

    ggml_metal_encoder_dispatch_threadgroups(enc, n, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_count_equal(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS(int32_t,  ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);

    {
        ggml_metal_kargs_memset args = { /*.val =*/ 0 };

        auto pipeline = ggml_metal_library_get_pipeline_memset(lib, op);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 1);

        ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, 1, 1, 1);
    }

    ggml_metal_op_concurrency_reset(ctx);

    {
        ggml_metal_kargs_count_equal args = {
            /*.ne00 =*/ ne00,
            /*.ne01 =*/ ne01,
            /*.ne02 =*/ ne02,
            /*.ne03 =*/ ne03,
            /*.nb00 =*/ nb00,
            /*.nb01 =*/ nb01,
            /*.nb02 =*/ nb02,
            /*.nb03 =*/ nb03,
            /*.nb10 =*/ nb10,
            /*.nb11 =*/ nb11,
            /*.nb12 =*/ nb12,
            /*.nb13 =*/ nb13,
        };

        auto pipeline = ggml_metal_library_get_pipeline_count_equal(lib, op);

        const size_t smem = pipeline.smem;

        const int nth = 32*pipeline.nsg;

        GGML_ASSERT(nth <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 3);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);
    }

    return 1;
}

// ============================================================================
// Newt Custom Inference Ops (Metal Op Encoders)
// ============================================================================

static inline size_t ggml_metal_align32(size_t n) {
    return (n + 31u) & ~(size_t)31u;
}

size_t ggml_metal_op_littlebit_extra_tmp(const struct ggml_tensor * op) {
    const bool is_id = (op->op == GGML_OP_LITTLEBIT_MUL_MAT_ID);
    int64_t max_rb = op->src[0]->ne[0];
    if (is_id && op->src[7] != nullptr) {
        max_rb = std::max(max_rb, op->src[7]->ne[0]);
    } else if (!is_id && op->src[6] != nullptr) {
        max_rb = std::max(max_rb, op->src[6]->ne[0]);
    }
    const int64_t n_pairs = is_id ? (op->ne[1] * op->ne[2]) : op->ne[1];
    size_t sz = ggml_metal_align32((size_t) n_pairs * (size_t) (max_rb * 8) * sizeof(float));
    if (!is_id && ggml_littlebit_get_act_bits(op) < 16) {
        const int64_t d_in = op->src[2]->ne[1];
        sz += ggml_metal_align32((size_t) n_pairs * sizeof(float));                      // s_t
        sz += ggml_metal_align32((size_t) n_pairs * sizeof(float));                      // s_a
        sz += ggml_metal_align32((size_t) n_pairs * (size_t) (max_rb * 8));              // qa
        sz += ggml_metal_align32((size_t) n_pairs * (size_t) d_in);                      // qt
    }
    return sz;
}

size_t ggml_metal_op_svdquant_extra_tmp(const struct ggml_tensor * op) {
    int32_t params[4] = { 0, 0, 0, 0 };
    memcpy(params, op->op_params, sizeof(params));
    const int32_t rank = params[2];
    if (rank <= 0) {
        return 0;
    }
    const bool is_id = (op->op == GGML_OP_NESTQUANT_E8_MUL_MAT_ID || op->op == GGML_OP_FLUTE_LUT_MUL_MAT_ID);
    const int64_t n_pairs = is_id ? (op->ne[1] * op->ne[2]) : op->ne[1];
    return (size_t) n_pairs * (size_t) rank * sizeof(float);
}

int ggml_metal_op_add_scaled(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const int64_t n = ggml_nelements(op);
    if (n <= 0) {
        return 1;
    }
    float scale = 1.0f;
    memcpy(&scale, op->op_params, sizeof(scale));

    ggml_metal_kargs_add_scaled args = { n, scale, 0 };
    auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_add_scaled_f32");

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, (int)((n + 255) / 256), 1, 1, 256, 1, 1);
    return 1;
}

int ggml_metal_op_littlebit_unpack(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const int32_t r    = (int32_t) op->ne[0];
    const int32_t rows = (int32_t) op->ne[1];
    const int32_t rb   = (int32_t) op->src[0]->ne[0];
    if (r <= 0 || rows <= 0) {
        return 1;
    }

    ggml_metal_kargs_littlebit_unpack args = {
        r, rb, rows, 0,
        (uint64_t) op->src[0]->nb[1],
        (uint64_t) op->nb[1],
    };

    auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_littlebit_unpack");
    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, (r + 15) / 16, (rows + 15) / 16, 1, 16, 16, 1);
    return 1;
}

int ggml_metal_op_littlebit_mul_mat(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const bool is_id = (op->op == GGML_OP_LITTLEBIT_MUL_MAT_ID);
    const ggml_tensor * x   = op->src[1];
    const ggml_tensor * ids = is_id ? op->src[6] : nullptr;

    const int32_t d_out    = (int32_t) op->ne[0];
    const int32_t d_in     = (int32_t) x->ne[0];
    const int32_t n_used   = is_id ? (int32_t) op->ne[1] : 1;
    const int32_t n_tok    = is_id ? (int32_t) op->ne[2] : (int32_t) op->ne[1];
    const int32_t n_pairs  = n_used * n_tok;
    const int32_t n_x      = is_id ? (int32_t) x->ne[1] : 1;
    const int32_t n_expert = is_id ? (int32_t) op->src[0]->ne[2] : 1;
    if (d_out <= 0 || n_pairs <= 0) {
        return 1;
    }

    const ggml_metal_buffer_id bid_x   = ggml_metal_get_buffer_id(x);
    const ggml_metal_buffer_id bid_ids = is_id ? ggml_metal_get_buffer_id(ids) : bid_x;
    const ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(op);
    ggml_metal_buffer_id bid_tmp = bid_dst;
    bid_tmp.offs += ggml_metal_align32(ggml_nbytes(op));

    if (!is_id && ggml_littlebit_get_act_bits(op) < 16) {
        const int act_bits = ggml_littlebit_get_act_bits(op);
        const int32_t qmax = (1 << (act_bits - 1)) - 1;
        const int32_t r    = (int32_t) op->src[5]->ne[0];
        const int32_t rb   = (int32_t) op->src[0]->ne[0];

        ggml_metal_buffer_id bid_a   = bid_tmp;
        ggml_metal_buffer_id bid_st  = bid_a;  bid_st.offs += ggml_metal_align32((size_t) n_tok * (size_t) (rb * 8) * sizeof(float));
        ggml_metal_buffer_id bid_sa  = bid_st; bid_sa.offs += ggml_metal_align32((size_t) n_tok * sizeof(float));
        ggml_metal_buffer_id bid_qa  = bid_sa; bid_qa.offs += ggml_metal_align32((size_t) n_tok * sizeof(float));
        ggml_metal_buffer_id bid_qt  = bid_qa; bid_qt.offs += ggml_metal_align32((size_t) n_tok * (size_t) (rb * 8));

        ggml_metal_kargs_littlebit_int ia = {
            d_in, d_out, r, rb, n_tok, qmax,
            (uint64_t) op->src[0]->nb[1],
            (uint64_t) op->src[2]->nb[1],
            (uint64_t) x->nb[1],
            (uint64_t) op->nb[1],
        };

        auto ppl_q0 = ggml_metal_library_get_pipeline_named(lib, "kernel_littlebit_int_q0");
        ggml_metal_encoder_set_pipeline(enc, ppl_q0);
        ggml_metal_encoder_set_bytes   (enc, &ia, sizeof(ia), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_x, 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[4]), 2);
        ggml_metal_encoder_set_buffer  (enc, bid_st, 3);
        ggml_metal_encoder_set_buffer  (enc, bid_qt, 4);
        ggml_metal_encoder_dispatch_threadgroups(enc, 1, n_tok, 1, 32, 1, 1);
        ggml_metal_op_concurrency_reset(ctx);

        auto ppl_ip1 = ggml_metal_library_get_pipeline_named(lib, "kernel_littlebit_int_p1");
        ggml_metal_encoder_set_pipeline(enc, ppl_ip1);
        ggml_metal_encoder_set_bytes   (enc, &ia, sizeof(ia), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[5]), 2);
        ggml_metal_encoder_set_buffer  (enc, bid_qt, 3);
        ggml_metal_encoder_set_buffer  (enc, bid_st, 4);
        ggml_metal_encoder_set_buffer  (enc, bid_a,  5);
        ggml_metal_encoder_dispatch_threadgroups(enc, rb, n_tok, 1, 32, 1, 1);
        ggml_metal_op_concurrency_reset(ctx);

        auto ppl_q1 = ggml_metal_library_get_pipeline_named(lib, "kernel_littlebit_int_q1");
        ggml_metal_encoder_set_pipeline(enc, ppl_q1);
        ggml_metal_encoder_set_bytes   (enc, &ia, sizeof(ia), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_a,  1);
        ggml_metal_encoder_set_buffer  (enc, bid_sa, 2);
        ggml_metal_encoder_set_buffer  (enc, bid_qa, 3);
        ggml_metal_encoder_dispatch_threadgroups(enc, 1, n_tok, 1, 32, 1, 1);
        ggml_metal_op_concurrency_reset(ctx);

        auto ppl_ip2 = ggml_metal_library_get_pipeline_named(lib, "kernel_littlebit_int_p2");
        ggml_metal_encoder_set_pipeline(enc, ppl_ip2);
        ggml_metal_encoder_set_bytes   (enc, &ia, sizeof(ia), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[3]), 2);
        ggml_metal_encoder_set_buffer  (enc, bid_qa,  3);
        ggml_metal_encoder_set_buffer  (enc, bid_sa,  4);
        ggml_metal_encoder_set_buffer  (enc, bid_dst, 5);
        ggml_metal_encoder_dispatch_threadgroups(enc, d_out, n_tok, 1, 32, 1, 1);
        return 1;
    }

    const int32_t lb_nax_min = ggml_metal_skinny_nax_enabled() ? 12 : 64;
    const bool use_nax = ggml_metal_library_has_tensor(lib) && !is_id && n_tok >= lb_nax_min && (d_in % 32 == 0) && (x->nb[1] % 16 == 0);

    auto encode_path = [&](const ggml_tensor * u, const ggml_tensor * v,
                           const ggml_tensor * h, const ggml_tensor * g,
                           const ggml_tensor * l, int32_t accum) {
        const int32_t r  = (int32_t) l->ne[0];
        const int32_t rb = (int32_t) u->ne[0];

        ggml_metal_kargs_littlebit_p1 a1 = {
            d_in, r, rb, n_pairs, n_used, n_x, n_expert, is_id ? 1 : 0,
            (uint64_t) v->nb[1],
            is_id ? (uint64_t) v->nb[2] : 0u,
            is_id ? (uint64_t) g->nb[1] : 0u,
            is_id ? (uint64_t) l->nb[1] : 0u,
            (uint64_t) x->nb[1],
            is_id ? (uint64_t) x->nb[2] : 0u,
            is_id ? (uint64_t) ids->nb[0] : 0u,
            is_id ? (uint64_t) ids->nb[1] : 0u,
        };
        if (use_nax && (rb % 4) == 0) {
            auto ppl_p1_nax = ggml_metal_library_get_pipeline_named(lib, "kernel_littlebit_p1_nax");
            ggml_metal_encoder_set_pipeline(enc, ppl_p1_nax);
            ggml_metal_encoder_set_bytes   (enc, &a1, sizeof(a1), 0);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(v), 1);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(g), 2);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(l), 3);
            ggml_metal_encoder_set_buffer  (enc, bid_x,   4);
            ggml_metal_encoder_set_buffer  (enc, bid_tmp, 5);
            ggml_metal_encoder_set_threadgroup_memory_size(enc, 16384, 0);
            ggml_metal_encoder_dispatch_threadgroups(enc, (n_tok + 63) / 64, (rb + 7) / 8, 1, 128, 1, 1);
        } else {
            auto ppl_p1 = ggml_metal_library_get_pipeline_named(lib, "kernel_littlebit_p1");
            ggml_metal_encoder_set_pipeline(enc, ppl_p1);
            ggml_metal_encoder_set_bytes   (enc, &a1, sizeof(a1), 0);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(v), 1);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(g), 2);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(l), 3);
            ggml_metal_encoder_set_buffer  (enc, bid_x,   4);
            ggml_metal_encoder_set_buffer  (enc, bid_ids, 5);
            ggml_metal_encoder_set_buffer  (enc, bid_tmp, 6);
            ggml_metal_encoder_dispatch_threadgroups(enc, (rb + 3) / 4, n_pairs, 1, 32, 4, 1);
        }

        ggml_metal_op_concurrency_reset(ctx);

        ggml_metal_kargs_littlebit_p2 a2 = {
            d_out, rb, n_pairs, n_used, n_expert, is_id ? 1 : 0, accum, 0,
            (uint64_t) u->nb[1],
            is_id ? (uint64_t) u->nb[2] : 0u,
            is_id ? (uint64_t) h->nb[1] : 0u,
            is_id ? (uint64_t) ids->nb[0] : 0u,
            is_id ? (uint64_t) ids->nb[1] : 0u,
            (uint64_t) op->nb[1],
            is_id ? (uint64_t) op->nb[2] : 0u,
        };
        if (use_nax && (rb % 4) == 0) {
            auto ppl_p2_nax = ggml_metal_library_get_pipeline_named(lib, "kernel_littlebit_p2_nax");
            ggml_metal_encoder_set_pipeline(enc, ppl_p2_nax);
            ggml_metal_encoder_set_bytes   (enc, &a2, sizeof(a2), 0);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(u), 1);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(h), 2);
            ggml_metal_encoder_set_buffer  (enc, bid_tmp, 3);
            ggml_metal_encoder_set_buffer  (enc, bid_dst, 4);
            ggml_metal_encoder_set_threadgroup_memory_size(enc, 16384, 0);
            ggml_metal_encoder_dispatch_threadgroups(enc, (n_tok + 63) / 64, (d_out + 63) / 64, 1, 128, 1, 1);
        } else {
            auto ppl_p2 = ggml_metal_library_get_pipeline_named(lib, "kernel_littlebit_p2");
            ggml_metal_encoder_set_pipeline(enc, ppl_p2);
            ggml_metal_encoder_set_bytes   (enc, &a2, sizeof(a2), 0);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(u), 1);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(h), 2);
            ggml_metal_encoder_set_buffer  (enc, bid_tmp, 3);
            ggml_metal_encoder_set_buffer  (enc, bid_ids, 4);
            ggml_metal_encoder_set_buffer  (enc, bid_dst, 5);
            ggml_metal_encoder_dispatch_threadgroups(enc, (d_out + 15) / 16, n_pairs, 1, 32, 4, 1);
        }
    };

    encode_path(op->src[0], op->src[2], op->src[3], op->src[4], op->src[5], 0);

    const int res_base = is_id ? 7 : 6;
    if (op->src[res_base] != nullptr) {
        ggml_metal_op_concurrency_reset(ctx);
        encode_path(op->src[res_base + 0], op->src[res_base + 1], op->src[res_base + 2],
                    op->src[res_base + 3], op->src[res_base + 4], 1);
    }

    return 1;
}

int ggml_metal_op_tequila_mul_mat(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const bool is_id = (op->op == GGML_OP_TEQUILA_MUL_MAT_ID);

    // Fused TEQUILA_MUL_MAT_ID(gate) + TEQUILA_MUL_MAT_ID(up) + GLU(SWIGLU) for decode
    if (is_id && ctx->can_fuse_tequila_swiglu(idx)) {
        ggml_tensor * m1   = ctx->node(idx + 1);
        ggml_tensor * glu  = ctx->node(idx + 2);
        if (!ggml_metal_op_concurrency_check(ctx, m1) || !ggml_metal_op_concurrency_check(ctx, glu)) {
            ggml_metal_op_concurrency_reset(ctx);
        }
        ggml_tensor * op_g = glu->src[0];
        ggml_tensor * op_u = glu->src[1];

        int32_t d_in = 0;
        memcpy(&d_in, op_g->op_params, sizeof(d_in));
        const int32_t d_out    = (int32_t) glu->ne[0];
        const int32_t n_used   = (int32_t) glu->ne[1];
        const int32_t n_tok    = (int32_t) glu->ne[2];
        const int32_t n_pairs  = n_used * n_tok;
        const int32_t n_x      = (int32_t) op_g->src[2]->ne[1];
        const int32_t n_expert = (int32_t) op_g->src[0]->ne[2];

        const ggml_tensor * gp  = op_g->src[0];
        const ggml_tensor * gs  = op_g->src[1];
        const ggml_tensor * x   = op_g->src[2];
        const ggml_tensor * ids = op_g->src[3];
        const ggml_tensor * gb  = op_g->src[4];
        const ggml_tensor * glb = op_g->src[5];
        const ggml_tensor * sei = op_g->src[6];
        const ggml_tensor * gse = op_g->src[7];

        const ggml_tensor * up  = op_u->src[0];
        const ggml_tensor * us  = op_u->src[1];
        const ggml_tensor * ub  = op_u->src[4];
        const ggml_tensor * ulb = op_u->src[5];
        const ggml_tensor * use = op_u->src[7];

        const bool use_shmem = (d_in <= 4096);
        const ggml_metal_buffer_id bid_gp  = ggml_metal_get_buffer_id(gp);
        const ggml_metal_buffer_id bid_gs  = ggml_metal_get_buffer_id(gs);
        const ggml_metal_buffer_id bid_gb  = gb  ? ggml_metal_get_buffer_id(gb)  : bid_gs;
        const ggml_metal_buffer_id bid_glb = glb ? ggml_metal_get_buffer_id(glb) : bid_gs;
        const ggml_metal_buffer_id bid_gse = gse ? ggml_metal_get_buffer_id(gse) : bid_gp;
        const ggml_metal_buffer_id bid_up  = ggml_metal_get_buffer_id(up);
        const ggml_metal_buffer_id bid_us  = ggml_metal_get_buffer_id(us);
        const ggml_metal_buffer_id bid_ub  = ub  ? ggml_metal_get_buffer_id(ub)  : bid_us;
        const ggml_metal_buffer_id bid_ulb = ulb ? ggml_metal_get_buffer_id(ulb) : bid_us;
        const ggml_metal_buffer_id bid_use = use ? ggml_metal_get_buffer_id(use) : bid_up;
        const ggml_metal_buffer_id bid_x   = ggml_metal_get_buffer_id(x);
        const ggml_metal_buffer_id bid_ids = ggml_metal_get_buffer_id(ids);
        const ggml_metal_buffer_id bid_sei = sei ? ggml_metal_get_buffer_id(sei) : bid_ids;
        const ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(glu);

        ggml_metal_kargs_tequila_swiglu sargs = {
            d_in, d_out, n_pairs, n_used, n_x, n_expert,
            gs->type == GGML_TYPE_F16 ? 1 : 0,
            gs->ne[0] == d_out ? 1 : 0,
            gb != nullptr ? 1 : 0,
            (gb && gb->type == GGML_TYPE_F16) ? 1 : 0,
            glb != nullptr ? 1 : 0,
            (glb && glb->type == GGML_TYPE_F16) ? 1 : 0,
            us->type == GGML_TYPE_F16 ? 1 : 0,
            us->ne[0] == d_out ? 1 : 0,
            ub != nullptr ? 1 : 0,
            (ub && ub->type == GGML_TYPE_F16) ? 1 : 0,
            ulb != nullptr ? 1 : 0,
            (ulb && ulb->type == GGML_TYPE_F16) ? 1 : 0,
            sei ? (int32_t) sei->ne[0] : 0,
            gse ? (int32_t) gse->type : -1,
            use ? (int32_t) use->type : -1,
            use_shmem ? 1 : 0,
            (uint64_t) gp->nb[1], (uint64_t) gp->nb[2], (uint64_t) gs->nb[1],
            gb  ? (uint64_t) gb->nb[1]  : 0u,
            glb ? (uint64_t) glb->nb[1] : 0u,
            gse ? (uint64_t) gse->nb[1] : 0u, gse ? (uint64_t) gse->nb[2] : 0u,
            (uint64_t) up->nb[1], (uint64_t) up->nb[2], (uint64_t) us->nb[1],
            ub  ? (uint64_t) ub->nb[1]  : 0u,
            ulb ? (uint64_t) ulb->nb[1] : 0u,
            use ? (uint64_t) use->nb[1] : 0u, use ? (uint64_t) use->nb[2] : 0u,
            (uint64_t) x->nb[1], (uint64_t) x->nb[2],
            (uint64_t) ids->nb[0], (uint64_t) ids->nb[1],
            (uint64_t) glu->nb[1], (uint64_t) glu->nb[2],
        };

        auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_tequila_mm_id_swiglu");
        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &sargs, sizeof(sargs), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_gp,  1);
        ggml_metal_encoder_set_buffer  (enc, bid_gs,  2);
        ggml_metal_encoder_set_buffer  (enc, bid_gb,  3);
        ggml_metal_encoder_set_buffer  (enc, bid_glb, 4);
        ggml_metal_encoder_set_buffer  (enc, bid_gse, 5);
        ggml_metal_encoder_set_buffer  (enc, bid_up,  6);
        ggml_metal_encoder_set_buffer  (enc, bid_us,  7);
        ggml_metal_encoder_set_buffer  (enc, bid_ub,  8);
        ggml_metal_encoder_set_buffer  (enc, bid_ulb, 9);
        ggml_metal_encoder_set_buffer  (enc, bid_use, 10);
        ggml_metal_encoder_set_buffer  (enc, bid_x,   11);
        ggml_metal_encoder_set_buffer  (enc, bid_ids, 12);
        ggml_metal_encoder_set_buffer  (enc, bid_sei, 13);
        ggml_metal_encoder_set_buffer  (enc, bid_dst, 14);
        const size_t shmem_bytes = use_shmem ? (size_t) d_in * sizeof(float) : 16u;
        ggml_metal_encoder_set_threadgroup_memory_size(enc, shmem_bytes, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, (d_out + 15) / 16, n_pairs, 1, 32, 4, 1);
        return 3;
    }

    const ggml_tensor * packed  = op->src[0];
    const ggml_tensor * scales  = op->src[1];
    const ggml_tensor * x       = op->src[2];
    const ggml_tensor * ids     = is_id ? op->src[3] : nullptr;
    const ggml_tensor * bias    = is_id ? op->src[4] : op->src[3];
    const ggml_tensor * lb_bias = is_id ? op->src[5] : nullptr;
    const ggml_tensor * se_ids  = is_id ? op->src[6] : nullptr;
    const ggml_tensor * se_w    = is_id ? op->src[7] : nullptr;

    int32_t d_in = 0;
    memcpy(&d_in, op->op_params, sizeof(d_in));
    const int32_t d_out    = (int32_t) op->ne[0];
    const int32_t n_used   = is_id ? (int32_t) op->ne[1] : 1;
    const int32_t n_tok    = is_id ? (int32_t) op->ne[2] : (int32_t) op->ne[1];
    const int32_t n_pairs  = n_used * n_tok;
    const int32_t n_x      = is_id ? (int32_t) x->ne[1] : 1;
    const int32_t n_expert = is_id ? (int32_t) packed->ne[2] : 1;
    if (d_out <= 0 || n_pairs <= 0) {
        return 1;
    }

    const bool use_shmem = (d_in <= 4096);
    const ggml_metal_buffer_id bid_p       = ggml_metal_get_buffer_id(packed);
    const ggml_metal_buffer_id bid_s       = ggml_metal_get_buffer_id(scales);
    const ggml_metal_buffer_id bid_x       = ggml_metal_get_buffer_id(x);
    const ggml_metal_buffer_id bid_ids     = is_id ? ggml_metal_get_buffer_id(ids) : bid_x;
    const ggml_metal_buffer_id bid_bias    = bias ? ggml_metal_get_buffer_id(bias) : bid_s;
    const ggml_metal_buffer_id bid_lb_bias = lb_bias ? ggml_metal_get_buffer_id(lb_bias) : bid_s;
    const ggml_metal_buffer_id bid_se_ids  = se_ids ? ggml_metal_get_buffer_id(se_ids) : bid_ids;
    const ggml_metal_buffer_id bid_se_w    = se_w ? ggml_metal_get_buffer_id(se_w) : bid_p;
    const ggml_metal_buffer_id bid_dst     = ggml_metal_get_buffer_id(op);

    ggml_metal_kargs_tequila args = {
        d_in, d_out, n_pairs, n_used, n_x, n_expert,
        is_id ? 1 : 0,
        scales->type == GGML_TYPE_F16 ? 1 : 0,
        scales->ne[0] == d_out ? 1 : 0,
        bias != nullptr ? 1 : 0,
        (bias && bias->type == GGML_TYPE_F16) ? 1 : 0,
        lb_bias != nullptr ? 1 : 0,
        (lb_bias && lb_bias->type == GGML_TYPE_F16) ? 1 : 0,
        se_ids ? (int32_t) se_ids->ne[0] : 0,
        se_w ? (int32_t) se_w->type : -1,
        use_shmem ? 1 : 0,
        (uint64_t) packed->nb[1],
        is_id ? (uint64_t) packed->nb[2] : 0u,
        is_id ? (uint64_t) scales->nb[1] : 0u,
        (is_id && bias) ? (uint64_t) bias->nb[1] : 0u,
        (is_id && lb_bias) ? (uint64_t) lb_bias->nb[1] : 0u,
        se_w ? (uint64_t) se_w->nb[1] : 0u,
        se_w ? (uint64_t) se_w->nb[2] : 0u,
        (uint64_t) x->nb[1],
        is_id ? (uint64_t) x->nb[2] : 0u,
        is_id ? (uint64_t) ids->nb[0] : 0u,
        is_id ? (uint64_t) ids->nb[1] : 0u,
        (uint64_t) op->nb[1],
        is_id ? (uint64_t) op->nb[2] : 0u,
        n_tok,
    };

    const int32_t tq_nax_min = ggml_metal_skinny_nax_enabled() ? 12 : 64;
    if (ggml_metal_library_has_tensor(lib) && !is_id && n_tok >= tq_nax_min && (x->nb[1] % 16 == 0)) {
        auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_tequila_mm_nax");
        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_p,    1);
        ggml_metal_encoder_set_buffer  (enc, bid_s,    2);
        ggml_metal_encoder_set_buffer  (enc, bid_x,    3);
        ggml_metal_encoder_set_buffer  (enc, bid_bias, 4);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  5);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, 20480, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, (n_tok + 63) / 64, (d_out + 63) / 64, 1, 128, 1, 1);
    } else {
        auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_tequila_mm");
        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_p,       1);
        ggml_metal_encoder_set_buffer  (enc, bid_s,       2);
        ggml_metal_encoder_set_buffer  (enc, bid_x,       3);
        ggml_metal_encoder_set_buffer  (enc, bid_ids,     4);
        ggml_metal_encoder_set_buffer  (enc, bid_bias,    5);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,     6);
        ggml_metal_encoder_set_buffer  (enc, bid_lb_bias, 7);
        ggml_metal_encoder_set_buffer  (enc, bid_se_ids,  8);
        ggml_metal_encoder_set_buffer  (enc, bid_se_w,    9);
        const size_t shmem_bytes = use_shmem ? (size_t) d_in * sizeof(float) : 16u;
        ggml_metal_encoder_set_threadgroup_memory_size(enc, shmem_bytes, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, (d_out + 31) / 32, n_pairs, 1, 32, 4, 1);
    }

    return 1;
}

int ggml_metal_op_bitcos_mul_mat(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const bool is_id = (op->op == GGML_OP_BITCOS_MUL_MAT_ID);
    const ggml_tensor * bitmap     = op->src[0];
    const ggml_tensor * signs      = op->src[1];
    const ggml_tensor * row_nz_off = op->src[2];
    const ggml_tensor * scales     = op->src[3];
    const ggml_tensor * x          = op->src[4];
    const ggml_tensor * ids        = is_id ? op->src[5] : nullptr;
    const ggml_tensor * bias       = is_id ? op->src[6] : op->src[5];

    int32_t op_p[2] = { 0, 0 };
    memcpy(op_p, op->op_params, sizeof(op_p));
    const int32_t d_in     = op_p[0];
    const int32_t d_out    = (int32_t) op->ne[0];
    const int32_t n_used   = is_id ? (int32_t) op->ne[1] : 1;
    const int32_t n_tok    = is_id ? (int32_t) op->ne[2] : (int32_t) op->ne[1];
    const int32_t n_pairs  = n_used * n_tok;
    const int32_t n_x      = is_id ? (int32_t) x->ne[1] : 1;
    const int32_t n_expert = is_id ? (int32_t) bitmap->ne[2] : 1;
    if (d_out <= 0 || n_pairs <= 0) {
        return 1;
    }

    const ggml_metal_buffer_id bid_bm   = ggml_metal_get_buffer_id(bitmap);
    const ggml_metal_buffer_id bid_sgn  = ggml_metal_get_buffer_id(signs);
    const ggml_metal_buffer_id bid_off  = ggml_metal_get_buffer_id(row_nz_off);
    const ggml_metal_buffer_id bid_s    = ggml_metal_get_buffer_id(scales);
    const ggml_metal_buffer_id bid_x    = ggml_metal_get_buffer_id(x);
    const ggml_metal_buffer_id bid_ids  = is_id ? ggml_metal_get_buffer_id(ids) : bid_x;
    const ggml_metal_buffer_id bid_bias = bias ? ggml_metal_get_buffer_id(bias) : bid_s;

    const bool bm_aligned4 = ((d_in & 31) == 0) &&
                             ((bid_bm.offs & 3u) == 0u) &&
                             ((bitmap->nb[1] & 3u) == 0u) &&
                             (!is_id || (bitmap->nb[2] & 3u) == 0u);
    const bool x_aligned16 = ((bid_x.offs & 15u) == 0u) &&
                             ((x->nb[1] & 15u) == 0u) &&
                             (!is_id || (x->nb[2] & 15u) == 0u);

    const bool skinny_bc = ggml_metal_skinny_nax_enabled();
    const bool use_id_nax  = is_id && ggml_metal_library_has_tensor(lib) &&
                             bm_aligned4 && x_aligned16 &&
                             (n_tok >= 16 || (skinny_bc && n_tok >= 12 && n_pairs >= n_expert) || (n_tok >= 8 && n_pairs >= n_expert * 2));
    const bool use_id_row4 = is_id && !use_id_nax && bm_aligned4 && x_aligned16 && d_in <= 4096;

    struct bitcos_fused_block {
        ggml_tensor       * bitcos = nullptr;
        const ggml_tensor * csr    = nullptr;
        const ggml_tensor * se_ids = nullptr;
        const ggml_tensor * se_w   = nullptr;
        ggml_tensor       * out    = nullptr;
        int                 n_nodes = 1;
    };

    auto parse_bitcos_block = [&](int b, bool allow_se, bitcos_fused_block & blk) -> bool {
        if (b < 0 || b >= ctx->n_nodes()) { return false; }
        ggml_tensor * q = ctx->node(b);
        if (q->op != GGML_OP_BITCOS_MUL_MAT_ID || (q->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return false;
        }
        int32_t qp[2] = { 0, 0 };
        memcpy(qp, q->op_params, sizeof(qp));
        const int32_t q_d_in  = qp[0];
        const int32_t q_d_out = (int32_t) q->ne[0];
        const int32_t q_n_exp = (int32_t) q->src[0]->ne[2];
        const ggml_tensor * q_x   = q->src[4];
        const ggml_tensor * q_ids = q->src[5];

        blk = {};
        blk.bitcos  = q;
        blk.out     = q;
        blk.n_nodes = 1;

        // Optional SPARSE_CSR_MUL_MAT_ID + ADD (3 nodes)
        if (b + 2 < ctx->n_nodes()) {
            const ggml_op ops3[3] = { GGML_OP_BITCOS_MUL_MAT_ID, GGML_OP_SPARSE_CSR_MUL_MAT_ID, GGML_OP_ADD };
            if (ctx->can_fuse_subgraph(b, ops3, 3)) {
                const ggml_tensor * n_csr = ctx->node(b + 1);
                ggml_tensor       * n_add = ctx->node(b + 2);
                if (n_csr->type == GGML_TYPE_F32 && n_add->type == GGML_TYPE_F32 &&
                    ggml_are_same_shape(q, n_csr) && ggml_are_same_shape(q, n_add) &&
                    ((n_add->src[0] == q && n_add->src[1] == n_csr) ||
                     (n_add->src[1] == q && n_add->src[0] == n_csr)) &&
                    n_csr->src[0]->type == GGML_TYPE_I32 && n_csr->src[1]->type == GGML_TYPE_I32 &&
                    (n_csr->src[2]->type == GGML_TYPE_F16 || n_csr->src[2]->type == GGML_TYPE_F32) &&
                    n_csr->src[3] == q_x && n_csr->src[4] == q_ids &&
                    n_csr->src[0]->ne[0] == (int64_t) q_n_exp * q_d_out + 1 &&
                    n_csr->src[1]->ne[0] == n_csr->src[2]->ne[0] &&
                    ggml_is_contiguous(n_csr->src[0]) && ggml_is_contiguous(n_csr->src[1]) &&
                    ggml_is_contiguous(n_csr->src[2])) {
                    blk.csr     = n_csr;
                    blk.out     = n_add;
                    blk.n_nodes = 3;
                }
            }
        }

        // Optional trailing 7-node F16 Super-Expert bypass:
        //   SUPER_EXPERT_ROUTE(0) + MUL_MAT_ID(f16) + SUPER_EXPERT_ROUTE(1) + MUL + SCALE(-1,1) + MUL + ADD
        const int k = b + blk.n_nodes;
        if (allow_se && k + 7 <= ctx->n_nodes() &&
            ctx->node_has_n_uses(k - 1, 1) && (blk.out->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
            static const ggml_op se_ops[7] = {
                GGML_OP_SUPER_EXPERT_ROUTE, GGML_OP_MUL_MAT_ID, GGML_OP_SUPER_EXPERT_ROUTE,
                GGML_OP_MUL, GGML_OP_SCALE, GGML_OP_MUL, GGML_OP_ADD,
            };
            if (ctx->can_fuse_subgraph(k, se_ops, 7)) {
                const ggml_tensor * se_slot  = ctx->node(k + 0);
                const ggml_tensor * y_se     = ctx->node(k + 1);
                const ggml_tensor * se_mask  = ctx->node(k + 2);
                const ggml_tensor * m_se     = ctx->node(k + 3);
                const ggml_tensor * inv_mask = ctx->node(k + 4);
                const ggml_tensor * m_low    = ctx->node(k + 5);
                ggml_tensor       * out_se   = ctx->node(k + 6);
                int32_t m0 = -1, m1 = -1;
                memcpy(&m0, se_slot->op_params, sizeof(m0));
                memcpy(&m1, se_mask->op_params, sizeof(m1));
                float sc = 0.0f, sb = 0.0f;
                memcpy(&sc, (const float *) inv_mask->op_params + 0, sizeof(float));
                memcpy(&sb, (const float *) inv_mask->op_params + 1, sizeof(float));
                const ggml_tensor * s_ids = se_slot->src[1];
                const ggml_tensor * s_w   = y_se->src[0];
                const bool se_ok =
                    m0 == 0 && m1 == 1 && sc == -1.0f && sb == 1.0f &&
                    se_slot->src[0] == q_ids && se_mask->src[0] == q_ids && se_mask->src[1] == s_ids &&
                    y_se->src[1] == q_x && y_se->src[2] == se_slot && inv_mask->src[0] == se_mask &&
                    ((m_se->src[0]  == y_se    && m_se->src[1]  == se_mask)  || (m_se->src[1]  == y_se    && m_se->src[0]  == se_mask)) &&
                    ((m_low->src[0] == blk.out && m_low->src[1] == inv_mask) || (m_low->src[1] == blk.out && m_low->src[0] == inv_mask)) &&
                    ((out_se->src[0] == m_se   && out_se->src[1] == m_low)   || (out_se->src[1] == m_se   && out_se->src[0] == m_low)) &&
                    s_ids != nullptr && s_ids->type == GGML_TYPE_I32 && ggml_is_contiguous(s_ids) &&
                    s_ids->ne[0] > 0 && s_ids->ne[0] <= 16 && s_ids->ne[1] == 1 && s_ids->ne[2] == 1 && s_ids->ne[3] == 1 &&
                    s_w != nullptr && s_w->type == GGML_TYPE_F16 &&
                    s_w->ne[0] == q_d_in && s_w->ne[1] == q_d_out && s_w->ne[2] == s_ids->ne[0] && s_w->ne[3] == 1 &&
                    ggml_is_contiguous_rows(s_w) &&
                    ((ggml_metal_get_buffer_id(s_w).offs & 7u) == 0u) &&
                    ((s_w->nb[1] & 7u) == 0u) && ((s_w->nb[2] & 7u) == 0u) &&
                    out_se->type == GGML_TYPE_F32 && out_se->nb[0] == sizeof(float) && ggml_are_same_shape(out_se, q);
                if (se_ok) {
                    blk.se_ids  = s_ids;
                    blk.se_w    = s_w;
                    blk.out     = out_se;
                    blk.n_nodes += 7;
                }
            }
        }
        return true;
    };

    // Fused Inkling2 BITCOS Gate + Up + 9-op Softcapped SwiGLU (up to 29 ops -> 1 kernel!) for decode / small-M:
    if (ctx->use_fusion() && use_id_row4) {
        bitcos_fused_block b0, b1;
        if (parse_bitcos_block(idx, true, b0) &&
            idx + b0.n_nodes < ctx->n_nodes() &&
            (b0.out->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            (ctx->node_has_n_uses(idx + b0.n_nodes - 1, 1) || ctx->node_has_n_uses(idx + b0.n_nodes - 1, 2)) &&
            parse_bitcos_block(idx + b0.n_nodes, true, b1)) {
            const int sc_idx = idx + b0.n_nodes + b1.n_nodes;
            if (sc_idx + 9 <= ctx->n_nodes() &&
                (b1.out->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                (ctx->node_has_n_uses(sc_idx - 1, 1) || ctx->node_has_n_uses(sc_idx - 1, 2))) {
                static const ggml_op sc9[9] = {
                    GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL,
                    GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_MUL,
                };
                if (ctx->can_fuse_subgraph(sc_idx, sc9, 9)) {
                    const ggml_tensor * n_gs0  = ctx->node(sc_idx + 0);
                    const ggml_tensor * n_gt   = ctx->node(sc_idx + 1);
                    const ggml_tensor * n_gcap = ctx->node(sc_idx + 2);
                    const ggml_tensor * n_gsig = ctx->node(sc_idx + 3);
                    const ggml_tensor * n_m0   = ctx->node(sc_idx + 4);
                    const ggml_tensor * n_us0  = ctx->node(sc_idx + 5);
                    const ggml_tensor * n_ut   = ctx->node(sc_idx + 6);
                    const ggml_tensor * n_ucap = ctx->node(sc_idx + 7);
                    ggml_tensor       * n_out  = ctx->node(sc_idx + 8);

                    const bool b0_is_up = (n_gs0->src[0] == b1.out && n_gsig->src[0] == b1.out && n_us0->src[0] == b0.out &&
                                           ctx->node_has_n_uses(idx + b0.n_nodes - 1, 1) && ctx->node_has_n_uses(sc_idx - 1, 2));
                    const bool b0_is_gt = (n_gs0->src[0] == b0.out && n_gsig->src[0] == b0.out && n_us0->src[0] == b1.out &&
                                           ctx->node_has_n_uses(idx + b0.n_nodes - 1, 2) && ctx->node_has_n_uses(sc_idx - 1, 1));
                    int32_t p1[2] = { 0, 0 };
                    memcpy(p1, b1.bitcos->op_params, sizeof(p1));
                    const ggml_tensor * bm1 = b1.bitcos->src[0];
                    const bool bm1_ok = ((ggml_metal_get_buffer_id(bm1).offs & 3u) == 0u) &&
                                        ((bm1->nb[1] & 3u) == 0u) && ((bm1->nb[2] & 3u) == 0u);
                    const bool sc_ok =
                        (b0_is_up || b0_is_gt) && bm1_ok &&
                        p1[0] == d_in && b1.bitcos->src[4] == x && b1.bitcos->src[5] == ids &&
                        ggml_are_same_shape(b1.bitcos, op) && bm1->ne[2] == n_expert &&
                        ggml_get_unary_op(n_gt)   == GGML_UNARY_OP_TANH &&
                        ggml_get_unary_op(n_gsig) == GGML_UNARY_OP_SIGMOID &&
                        ggml_get_unary_op(n_ut)   == GGML_UNARY_OP_TANH &&
                        n_gt->src[0] == n_gs0 && n_gcap->src[0] == n_gt &&
                        n_ut->src[0] == n_us0 && n_ucap->src[0] == n_ut &&
                        ggml_get_op_params_f32(n_gs0,  1) == 0.0f && ggml_get_op_params_f32(n_gcap, 1) == 0.0f &&
                        ggml_get_op_params_f32(n_us0,  1) == 0.0f && ggml_get_op_params_f32(n_ucap, 1) == 0.0f &&
                        ((n_m0->src[0]  == n_gcap && n_m0->src[1]  == n_gsig) || (n_m0->src[1]  == n_gcap && n_m0->src[0]  == n_gsig)) &&
                        ((n_out->src[0] == n_m0   && n_out->src[1] == n_ucap) || (n_out->src[1] == n_m0   && n_out->src[0] == n_ucap)) &&
                        n_out->type == GGML_TYPE_F32 && n_out->nb[0] == sizeof(float) && ggml_are_same_shape(n_out, op) &&
                        !ggml_metal_tensors_overlap(n_out, x) && !ggml_metal_tensors_overlap(n_out, ids);
                    if (sc_ok) {
                        const bitcos_fused_block & ub = b0_is_up ? b0 : b1;
                        const bitcos_fused_block & gb = b0_is_up ? b1 : b0;
                        const int total_fuse = b0.n_nodes + b1.n_nodes + 9;
                        for (int j = 1; j < total_fuse; ++j) {
                            if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + j))) {
                                ggml_metal_op_concurrency_reset(ctx);
                                break;
                            }
                        }
                        const ggml_tensor * up_b = ub.bitcos->src[6];
                        const ggml_tensor * gt_b = gb.bitcos->src[6];
                        const ggml_metal_buffer_id bid_up_bm  = ggml_metal_get_buffer_id(ub.bitcos->src[0]);
                        const ggml_metal_buffer_id bid_up_sgn = ggml_metal_get_buffer_id(ub.bitcos->src[1]);
                        const ggml_metal_buffer_id bid_up_off = ggml_metal_get_buffer_id(ub.bitcos->src[2]);
                        const ggml_metal_buffer_id bid_up_s   = ggml_metal_get_buffer_id(ub.bitcos->src[3]);
                        const ggml_metal_buffer_id bid_up_b   = up_b      ? ggml_metal_get_buffer_id(up_b)          : bid_up_s;
                        const ggml_metal_buffer_id bid_up_rp  = ub.csr    ? ggml_metal_get_buffer_id(ub.csr->src[0]): bid_up_off;
                        const ggml_metal_buffer_id bid_up_ci  = ub.csr    ? ggml_metal_get_buffer_id(ub.csr->src[1]): bid_up_off;
                        const ggml_metal_buffer_id bid_up_vl  = ub.csr    ? ggml_metal_get_buffer_id(ub.csr->src[2]): bid_up_s;
                        const ggml_metal_buffer_id bid_up_si  = ub.se_ids ? ggml_metal_get_buffer_id(ub.se_ids)     : bid_up_off;
                        const ggml_metal_buffer_id bid_up_sw  = ub.se_w   ? ggml_metal_get_buffer_id(ub.se_w)       : bid_up_s;

                        const ggml_metal_buffer_id bid_gt_bm  = ggml_metal_get_buffer_id(gb.bitcos->src[0]);
                        const ggml_metal_buffer_id bid_gt_sgn = ggml_metal_get_buffer_id(gb.bitcos->src[1]);
                        const ggml_metal_buffer_id bid_gt_off = ggml_metal_get_buffer_id(gb.bitcos->src[2]);
                        const ggml_metal_buffer_id bid_gt_s   = ggml_metal_get_buffer_id(gb.bitcos->src[3]);
                        const ggml_metal_buffer_id bid_gt_b   = gt_b      ? ggml_metal_get_buffer_id(gt_b)          : bid_gt_s;
                        const ggml_metal_buffer_id bid_gt_rp  = gb.csr    ? ggml_metal_get_buffer_id(gb.csr->src[0]): bid_gt_off;
                        const ggml_metal_buffer_id bid_gt_ci  = gb.csr    ? ggml_metal_get_buffer_id(gb.csr->src[1]): bid_gt_off;
                        const ggml_metal_buffer_id bid_gt_vl  = gb.csr    ? ggml_metal_get_buffer_id(gb.csr->src[2]): bid_gt_s;
                        const ggml_metal_buffer_id bid_gt_si  = gb.se_ids ? ggml_metal_get_buffer_id(gb.se_ids)     : bid_gt_off;
                        const ggml_metal_buffer_id bid_gt_sw  = gb.se_w   ? ggml_metal_get_buffer_id(gb.se_w)       : bid_gt_s;

                        ggml_metal_kargs_bitcos_gate_up_softcap guargs = {
                            d_in, d_out, n_pairs, n_used, n_x, n_expert,
                            ub.bitcos->src[3]->type == GGML_TYPE_F16 ? 1 : 0,
                            ub.bitcos->src[3]->ne[0] == d_out ? 1 : 0,
                            up_b != nullptr ? 1 : 0,
                            (up_b && up_b->type == GGML_TYPE_F16) ? 1 : 0,
                            ub.csr != nullptr ? 1 : 0,
                            (ub.csr && ub.csr->src[2]->type == GGML_TYPE_F16) ? 1 : 0,
                            ub.se_ids ? (int32_t) ub.se_ids->ne[0] : 0,
                            gb.bitcos->src[3]->type == GGML_TYPE_F16 ? 1 : 0,
                            gb.bitcos->src[3]->ne[0] == d_out ? 1 : 0,
                            gt_b != nullptr ? 1 : 0,
                            (gt_b && gt_b->type == GGML_TYPE_F16) ? 1 : 0,
                            gb.csr != nullptr ? 1 : 0,
                            (gb.csr && gb.csr->src[2]->type == GGML_TYPE_F16) ? 1 : 0,
                            gb.se_ids ? (int32_t) gb.se_ids->ne[0] : 0,
                            ggml_get_op_params_f32(n_gs0,  0),
                            ggml_get_op_params_f32(n_gcap, 0),
                            ggml_get_op_params_f32(n_us0,  0),
                            ggml_get_op_params_f32(n_ucap, 0),
                            (uint64_t) ub.bitcos->src[0]->nb[1], (uint64_t) ub.bitcos->src[0]->nb[2],
                            (uint64_t) ub.bitcos->src[3]->nb[1], up_b ? (uint64_t) up_b->nb[1] : 0u,
                            ub.se_w ? (uint64_t) ub.se_w->nb[1] : 0u, ub.se_w ? (uint64_t) ub.se_w->nb[2] : 0u,
                            (uint64_t) gb.bitcos->src[0]->nb[1], (uint64_t) gb.bitcos->src[0]->nb[2],
                            (uint64_t) gb.bitcos->src[3]->nb[1], gt_b ? (uint64_t) gt_b->nb[1] : 0u,
                            gb.se_w ? (uint64_t) gb.se_w->nb[1] : 0u, gb.se_w ? (uint64_t) gb.se_w->nb[2] : 0u,
                            (uint64_t) x->nb[1],     (uint64_t) x->nb[2],
                            (uint64_t) ids->nb[0],   (uint64_t) ids->nb[1],
                            (uint64_t) n_out->nb[1], (uint64_t) n_out->nb[2],
                        };
                        auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_bitcos_id_gate_up_swiglu_softcap");
                        ggml_metal_encoder_set_pipeline(enc, pipeline);
                        ggml_metal_encoder_set_bytes   (enc, &guargs, sizeof(guargs), 0);
                        ggml_metal_encoder_set_buffer  (enc, bid_x,   1);
                        ggml_metal_encoder_set_buffer  (enc, bid_ids, 2);
                        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(n_out), 3);
                        ggml_metal_encoder_set_buffer  (enc, bid_up_bm,  4);
                        ggml_metal_encoder_set_buffer  (enc, bid_up_sgn, 5);
                        ggml_metal_encoder_set_buffer  (enc, bid_up_off, 6);
                        ggml_metal_encoder_set_buffer  (enc, bid_up_s,   7);
                        ggml_metal_encoder_set_buffer  (enc, bid_up_b,   8);
                        ggml_metal_encoder_set_buffer  (enc, bid_up_rp,  9);
                        ggml_metal_encoder_set_buffer  (enc, bid_up_ci,  10);
                        ggml_metal_encoder_set_buffer  (enc, bid_up_vl,  11);
                        ggml_metal_encoder_set_buffer  (enc, bid_up_si,  12);
                        ggml_metal_encoder_set_buffer  (enc, bid_up_sw,  13);
                        ggml_metal_encoder_set_buffer  (enc, bid_gt_bm,  14);
                        ggml_metal_encoder_set_buffer  (enc, bid_gt_sgn, 15);
                        ggml_metal_encoder_set_buffer  (enc, bid_gt_off, 16);
                        ggml_metal_encoder_set_buffer  (enc, bid_gt_s,   17);
                        ggml_metal_encoder_set_buffer  (enc, bid_gt_b,   18);
                        ggml_metal_encoder_set_buffer  (enc, bid_gt_rp,  19);
                        ggml_metal_encoder_set_buffer  (enc, bid_gt_ci,  20);
                        ggml_metal_encoder_set_buffer  (enc, bid_gt_vl,  21);
                        ggml_metal_encoder_set_buffer  (enc, bid_gt_si,  22);
                        ggml_metal_encoder_set_buffer  (enc, bid_gt_sw,  23);
                        ggml_metal_encoder_set_threadgroup_memory_size(enc, (size_t) d_in * sizeof(float), 0);
                        ggml_metal_encoder_dispatch_threadgroups(enc, (d_out + 7) / 8, n_pairs, 1, 32, 4, 1);
                        return total_fuse;
                    }
                }
            }
        }
    }

    // Optional single-projection fusion: BITCOS_MUL_MAT_ID + optional SpQR CSR + optional F16 Super-Expert bypass!
    const ggml_tensor * csr_op     = nullptr;
    const ggml_tensor * se_ids_src = nullptr;
    const ggml_tensor * se_w_src   = nullptr;
    ggml_tensor       * dst_op     = op;
    int                 n_fuse     = 1;
    if (ctx->use_fusion() && (use_id_nax || use_id_row4)) {
        bitcos_fused_block blk;
        if (parse_bitcos_block(idx, true, blk) && blk.n_nodes > 1 &&
            !ggml_metal_tensors_overlap(blk.out, x) && !ggml_metal_tensors_overlap(blk.out, ids)) {
            for (int j = 1; j < blk.n_nodes; ++j) {
                if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + j))) {
                    ggml_metal_op_concurrency_reset(ctx);
                    break;
                }
            }
            csr_op     = blk.csr;
            se_ids_src = blk.se_ids;
            se_w_src   = blk.se_w;
            dst_op     = blk.out;
            n_fuse     = blk.n_nodes;
        }
    }

    const ggml_metal_buffer_id bid_dst    = ggml_metal_get_buffer_id(dst_op);
    const ggml_metal_buffer_id bid_rp     = csr_op     ? ggml_metal_get_buffer_id(csr_op->src[0]) : bid_off;
    const ggml_metal_buffer_id bid_ci     = csr_op     ? ggml_metal_get_buffer_id(csr_op->src[1]) : bid_off;
    const ggml_metal_buffer_id bid_val    = csr_op     ? ggml_metal_get_buffer_id(csr_op->src[2]) : bid_s;
    const ggml_metal_buffer_id bid_se_ids = se_ids_src ? ggml_metal_get_buffer_id(se_ids_src)     : bid_off;
    const ggml_metal_buffer_id bid_se_w   = se_w_src   ? ggml_metal_get_buffer_id(se_w_src)       : bid_s;

    ggml_metal_kargs_bitcos args = {
        d_in, d_out, n_pairs, n_used, n_x, n_expert,
        is_id ? 1 : 0,
        scales->type == GGML_TYPE_F16 ? 1 : 0,
        scales->ne[0] == d_out ? 1 : 0,
        bias != nullptr ? 1 : 0,
        (bias && bias->type == GGML_TYPE_F16) ? 1 : 0,
        csr_op != nullptr ? 1 : 0,
        (csr_op && csr_op->src[2]->type == GGML_TYPE_F16) ? 1 : 0,
        se_ids_src ? (int32_t) se_ids_src->ne[0] : 0,
        (uint64_t) bitmap->nb[1],
        is_id ? (uint64_t) bitmap->nb[2] : 0u,
        is_id ? (uint64_t) scales->nb[1] : 0u,
        (is_id && bias) ? (uint64_t) bias->nb[1] : 0u,
        (uint64_t) x->nb[1],
        is_id ? (uint64_t) x->nb[2] : 0u,
        is_id ? (uint64_t) ids->nb[0] : 0u,
        is_id ? (uint64_t) ids->nb[1] : 0u,
        (uint64_t) dst_op->nb[1],
        is_id ? (uint64_t) dst_op->nb[2] : 0u,
        se_w_src ? (uint64_t) se_w_src->nb[1] : 0u,
        se_w_src ? (uint64_t) se_w_src->nb[2] : 0u,
    };

    if (use_id_nax) {
        auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_bitcos_id_nax");
        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_bm,     1);
        ggml_metal_encoder_set_buffer  (enc, bid_sgn,    2);
        ggml_metal_encoder_set_buffer  (enc, bid_off,    3);
        ggml_metal_encoder_set_buffer  (enc, bid_s,      4);
        ggml_metal_encoder_set_buffer  (enc, bid_x,      5);
        ggml_metal_encoder_set_buffer  (enc, bid_ids,    6);
        ggml_metal_encoder_set_buffer  (enc, bid_bias,   7);
        ggml_metal_encoder_set_buffer  (enc, bid_rp,     8);
        ggml_metal_encoder_set_buffer  (enc, bid_ci,     9);
        ggml_metal_encoder_set_buffer  (enc, bid_val,    10);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,    11);
        ggml_metal_encoder_set_buffer  (enc, bid_se_ids, 12);
        ggml_metal_encoder_set_buffer  (enc, bid_se_w,   13);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, 16384, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, (d_out + 127) / 128, n_expert, 1, 128, 1, 1);
    } else if (use_id_row4) {
        auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_bitcos_id_mv_row4");
        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_bm,     1);
        ggml_metal_encoder_set_buffer  (enc, bid_sgn,    2);
        ggml_metal_encoder_set_buffer  (enc, bid_off,    3);
        ggml_metal_encoder_set_buffer  (enc, bid_s,      4);
        ggml_metal_encoder_set_buffer  (enc, bid_x,      5);
        ggml_metal_encoder_set_buffer  (enc, bid_ids,    6);
        ggml_metal_encoder_set_buffer  (enc, bid_bias,   7);
        ggml_metal_encoder_set_buffer  (enc, bid_rp,     8);
        ggml_metal_encoder_set_buffer  (enc, bid_ci,     9);
        ggml_metal_encoder_set_buffer  (enc, bid_val,    10);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,    11);
        ggml_metal_encoder_set_buffer  (enc, bid_se_ids, 12);
        ggml_metal_encoder_set_buffer  (enc, bid_se_w,   13);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, (size_t) d_in * sizeof(float), 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, (d_out + 15) / 16, n_pairs, 1, 32, 4, 1);
    } else if (ggml_metal_library_has_tensor(lib) && !is_id && n_tok >= (ggml_metal_skinny_nax_enabled() ? 12 : 64) && (d_in % 32 == 0) && (x->nb[1] % 16 == 0)) {
        auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_bitcos_mm_nax");
        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_bm,   1);
        ggml_metal_encoder_set_buffer  (enc, bid_sgn,  2);
        ggml_metal_encoder_set_buffer  (enc, bid_off,  3);
        ggml_metal_encoder_set_buffer  (enc, bid_s,    4);
        ggml_metal_encoder_set_buffer  (enc, bid_x,    5);
        ggml_metal_encoder_set_buffer  (enc, bid_bias, 6);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  7);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, 16384, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, (n_tok + 63) / 64, (d_out + 63) / 64, 1, 128, 1, 1);
    } else {
        auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_bitcos_mm");
        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_bm,   1);
        ggml_metal_encoder_set_buffer  (enc, bid_sgn,  2);
        ggml_metal_encoder_set_buffer  (enc, bid_off,  3);
        ggml_metal_encoder_set_buffer  (enc, bid_s,    4);
        ggml_metal_encoder_set_buffer  (enc, bid_x,    5);
        ggml_metal_encoder_set_buffer  (enc, bid_ids,  6);
        ggml_metal_encoder_set_buffer  (enc, bid_bias, 7);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  8);
        ggml_metal_encoder_dispatch_threadgroups(enc, (d_out + 3) / 4, n_pairs, 1, 32, 4, 1);
    }

    return n_fuse;
}

int ggml_metal_op_sparse_csr_mul_mat(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const bool is_id = (op->op == GGML_OP_SPARSE_CSR_MUL_MAT_ID);
    const ggml_tensor * row_ptr = op->src[0];
    const ggml_tensor * col_idx = op->src[1];
    const ggml_tensor * val     = op->src[2];
    const ggml_tensor * x       = op->src[3];
    const ggml_tensor * ids     = is_id ? op->src[4] : nullptr;

    const int32_t d_in     = (int32_t) x->ne[0];
    const int32_t d_out    = (int32_t) op->ne[0];
    const int32_t n_used   = is_id ? (int32_t) op->ne[1] : 1;
    const int32_t n_tok    = is_id ? (int32_t) op->ne[2] : (int32_t) op->ne[1];
    const int32_t n_pairs  = n_used * n_tok;
    const int32_t n_x      = is_id ? (int32_t) x->ne[1] : 1;
    const int32_t n_expert = is_id ? (int32_t) ((row_ptr->ne[0] - 1) / d_out) : 1;
    if (d_out <= 0 || n_pairs <= 0) {
        return 1;
    }

    const ggml_metal_buffer_id bid_rp  = ggml_metal_get_buffer_id(row_ptr);
    const ggml_metal_buffer_id bid_ci  = ggml_metal_get_buffer_id(col_idx);
    const ggml_metal_buffer_id bid_val = ggml_metal_get_buffer_id(val);
    const ggml_metal_buffer_id bid_x   = ggml_metal_get_buffer_id(x);
    const ggml_metal_buffer_id bid_ids = is_id ? ggml_metal_get_buffer_id(ids) : bid_x;
    const ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(op);

    ggml_metal_kargs_sparse_csr args = {
        d_in, d_out, n_pairs, n_used, n_x, n_expert,
        is_id ? 1 : 0,
        val->type == GGML_TYPE_F16 ? 1 : 0,
        (uint64_t) x->nb[1],
        is_id ? (uint64_t) x->nb[2] : 0u,
        is_id ? (uint64_t) ids->nb[0] : 0u,
        is_id ? (uint64_t) ids->nb[1] : 0u,
        (uint64_t) op->nb[1],
        is_id ? (uint64_t) op->nb[2] : 0u,
        0, 0,
    };

    auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_sparse_csr_mm");
    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_rp,  1);
    ggml_metal_encoder_set_buffer  (enc, bid_ci,  2);
    ggml_metal_encoder_set_buffer  (enc, bid_val, 3);
    ggml_metal_encoder_set_buffer  (enc, bid_x,   4);
    ggml_metal_encoder_set_buffer  (enc, bid_ids, 5);
    ggml_metal_encoder_set_buffer  (enc, bid_dst, 6);
    ggml_metal_encoder_dispatch_threadgroups(enc, (d_out + 255) / 256, n_pairs, 1, 256, 1, 1);

    return 1;
}

int ggml_metal_op_super_expert_route(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * ids    = op->src[0];
    const ggml_tensor * se_ids = op->src[1];
    int32_t mode = 0;
    memcpy(&mode, op->op_params, sizeof(mode));

    // Fuse SUPER_EXPERT_ROUTE(mode=1) + MUL(y_se, se_mask) + SCALE(-1, 1) + MUL(y_low, inv_mask) + ADD
    if (mode == 1 && ctx->use_fusion() && idx + 5 <= ctx->n_nodes()) {
        static const ggml_op ops5[5] = {
            GGML_OP_SUPER_EXPERT_ROUTE,
            GGML_OP_MUL,
            GGML_OP_SCALE,
            GGML_OP_MUL,
            GGML_OP_ADD,
        };
        if (ctx->can_fuse_subgraph(idx, ops5, 5)) {
            const ggml_tensor * se_mask  = ctx->node(idx + 0);
            const ggml_tensor * m_se     = ctx->node(idx + 1);
            const ggml_tensor * inv_mask = ctx->node(idx + 2);
            const ggml_tensor * m_low    = ctx->node(idx + 3);
            ggml_tensor       * out_se   = ctx->node(idx + 4);
            float sc = 0.0f, sb = 0.0f;
            memcpy(&sc, (const float *) inv_mask->op_params + 0, sizeof(float));
            memcpy(&sb, (const float *) inv_mask->op_params + 1, sizeof(float));
            const ggml_tensor * y_se  = (m_se->src[0]  == se_mask)  ? m_se->src[1]  : (m_se->src[1]  == se_mask  ? m_se->src[0]  : nullptr);
            const ggml_tensor * y_low = (m_low->src[0] == inv_mask) ? m_low->src[1] : (m_low->src[1] == inv_mask ? m_low->src[0] : nullptr);
            const bool edges_ok =
                y_se != nullptr && y_low != nullptr &&
                inv_mask->src[0] == se_mask && sc == -1.0f && sb == 1.0f &&
                ((out_se->src[0] == m_se && out_se->src[1] == m_low) ||
                 (out_se->src[1] == m_se && out_se->src[0] == m_low)) &&
                y_se->type == GGML_TYPE_F32 && y_low->type == GGML_TYPE_F32 && out_se->type == GGML_TYPE_F32 &&
                y_se->nb[0] == sizeof(float) && y_low->nb[0] == sizeof(float) && out_se->nb[0] == sizeof(float) &&
                ggml_are_same_shape(y_se, out_se) && ggml_are_same_shape(y_low, out_se) &&
                out_se->ne[3] == 1 &&
                ids->ne[0] == out_se->ne[1] && ids->ne[1] == out_se->ne[2];
            if (edges_ok) {
                const int32_t d_out   = (int32_t) out_se->ne[0];
                const int32_t n_used  = (int32_t) out_se->ne[1];
                const int32_t n_tok   = (int32_t) out_se->ne[2];
                const int32_t n_pairs = n_used * n_tok;
                const int32_t n_se    = (int32_t) se_ids->ne[0];
                if (d_out > 0 && n_pairs > 0) {
                    for (int j = 1; j < 5; ++j) {
                        if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + j))) {
                            ggml_metal_op_concurrency_reset(ctx);
                            break;
                        }
                    }
                    ggml_metal_kargs_super_expert_blend bargs = {
                        d_out, n_used, n_pairs, n_se,
                        (uint64_t) ids->nb[0],    (uint64_t) ids->nb[1],
                        (uint64_t) y_low->nb[1],  (uint64_t) y_low->nb[2],
                        (uint64_t) y_se->nb[1],   (uint64_t) y_se->nb[2],
                        (uint64_t) out_se->nb[1], (uint64_t) out_se->nb[2],
                    };
                    const int32_t n_vec4 = (d_out + 3) / 4;
                    const int32_t block  = (n_vec4 <= 256) ? 64 : 128;
                    auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_super_expert_blend_f32");
                    ggml_metal_encoder_set_pipeline(enc, pipeline);
                    ggml_metal_encoder_set_bytes   (enc, &bargs, sizeof(bargs), 0);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(ids),    1);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(se_ids), 2);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(y_low),  3);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(y_se),   4);
                    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(out_se), 5);
                    ggml_metal_encoder_dispatch_threadgroups(enc, (n_vec4 + block - 1) / block, n_pairs, 1, block, 1, 1);
                }
                return 5;
            }
        }
    }

    const int32_t n_used = (int32_t) ids->ne[0];
    const int32_t n_tok  = (int32_t) ids->ne[1];
    const int32_t n_se   = (int32_t) se_ids->ne[0];
    const int32_t total  = n_used * n_tok;
    if (total <= 0) {
        return 1;
    }

    ggml_metal_kargs_super_expert_route args = {
        n_used, n_tok, n_se, mode,
        (uint64_t) ids->nb[0],
        (uint64_t) ids->nb[1],
        (uint64_t) op->nb[0],
        (uint64_t) op->nb[1],
        (uint64_t) op->nb[2],
    };

    auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_super_expert_route");
    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(ids),    1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(se_ids), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),     3);
    ggml_metal_encoder_dispatch_threadgroups(enc, (total + 255) / 256, 1, 1, 256, 1, 1);

    return 1;
}

static void ggml_metal_encode_svdquant_l2(
        ggml_metal_op_t ctx,
        const ggml_tensor * l2,
        const ggml_tensor * x,
        const ggml_tensor * ids,
        ggml_metal_buffer_id bid_z,
        int32_t d_in,
        int32_t rank,
        int32_t n_pairs,
        int32_t n_used,
        int32_t n_x,
        int32_t n_expert,
        bool is_id) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_metal_buffer_id bid_l2  = ggml_metal_get_buffer_id(l2);
    const ggml_metal_buffer_id bid_x   = ggml_metal_get_buffer_id(x);
    const ggml_metal_buffer_id bid_ids = is_id ? ggml_metal_get_buffer_id(ids) : bid_x;

    ggml_metal_kargs_svdquant_l2 args = {
        d_in, rank, n_pairs, n_used, n_x, n_expert, is_id ? 1 : 0, 0,
        (uint64_t) l2->nb[1],
        is_id ? (uint64_t) l2->nb[2] : 0u,
        (uint64_t) x->nb[1],
        is_id ? (uint64_t) x->nb[2] : 0u,
        is_id ? (uint64_t) ids->nb[0] : 0u,
        is_id ? (uint64_t) ids->nb[1] : 0u,
    };

    auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_svdquant_l2");
    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_l2,  1);
    ggml_metal_encoder_set_buffer  (enc, bid_x,   2);
    ggml_metal_encoder_set_buffer  (enc, bid_ids, 3);
    ggml_metal_encoder_set_buffer  (enc, bid_z,   4);
    ggml_metal_encoder_dispatch_threadgroups(enc, rank, n_pairs, 1, 32, 1, 1);

    ggml_metal_op_concurrency_reset(ctx);
}

int ggml_metal_op_nestquant_e8(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const bool is_id = (op->op == GGML_OP_NESTQUANT_E8_MUL_MAT_ID);
    const ggml_tensor * codes  = op->src[0];
    const ggml_tensor * scales = op->src[1];
    const ggml_tensor * x      = op->src[2];
    const ggml_tensor * ids    = is_id ? op->src[3] : nullptr;
    const ggml_tensor * l1     = is_id ? op->src[4] : op->src[3];
    const ggml_tensor * l2     = is_id ? op->src[5] : op->src[4];

    int32_t params[4] = { 0, 0, 0, 0 };
    memcpy(params, op->op_params, sizeof(params));
    const int32_t q          = params[0];
    const int32_t group_size = params[1];
    const int32_t rank       = params[2];

    const int32_t d_in     = (int32_t) x->ne[0];
    const int32_t d_out    = (int32_t) op->ne[0];
    const int32_t n_used   = is_id ? (int32_t) op->ne[1] : 1;
    const int32_t n_tok    = is_id ? (int32_t) op->ne[2] : (int32_t) op->ne[1];
    const int32_t n_pairs  = n_used * n_tok;
    const int32_t n_x      = is_id ? (int32_t) x->ne[1] : 1;
    const int32_t n_expert = is_id ? (int32_t) codes->ne[2] : 1;
    if (d_out <= 0 || n_pairs <= 0) {
        return 1;
    }

    const ggml_metal_buffer_id bid_c   = ggml_metal_get_buffer_id(codes);
    const ggml_metal_buffer_id bid_s   = ggml_metal_get_buffer_id(scales);
    const ggml_metal_buffer_id bid_x   = ggml_metal_get_buffer_id(x);
    const ggml_metal_buffer_id bid_ids = is_id ? ggml_metal_get_buffer_id(ids) : bid_x;
    const ggml_metal_buffer_id bid_l1  = (rank > 0) ? ggml_metal_get_buffer_id(l1) : bid_s;
    const ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(op);
    ggml_metal_buffer_id bid_z = bid_dst;
    if (rank > 0) {
        const size_t z_bytes = (size_t) n_pairs * (size_t) rank * sizeof(float);
        ggml_metal_op_concurrency_reset(ctx);
        bid_z = ggml_metal_device_get_f16_scratch(ctx->dev, 2, z_bytes);
        ggml_metal_encode_svdquant_l2(ctx, l2, x, ids, bid_z, d_in, rank, n_pairs, n_used, n_x, n_expert, is_id);
        ggml_metal_encoder_memory_barrier(enc);
    }

    ggml_metal_kargs_nestquant_e8 args = {
        d_in, d_out, q, group_size, rank, n_pairs, n_used, n_x, n_expert, is_id ? 1 : 0,
        (uint64_t) codes->nb[1],
        is_id ? (uint64_t) codes->nb[2] : 0u,
        (uint64_t) scales->nb[1],
        is_id ? (uint64_t) scales->nb[2] : 0u,
        (rank > 0) ? (uint64_t) l1->nb[1] : 0u,
        (rank > 0 && is_id) ? (uint64_t) l1->nb[2] : 0u,
        (uint64_t) x->nb[1],
        is_id ? (uint64_t) x->nb[2] : 0u,
        is_id ? (uint64_t) ids->nb[0] : 0u,
        is_id ? (uint64_t) ids->nb[1] : 0u,
        (uint64_t) op->nb[1],
        is_id ? (uint64_t) op->nb[2] : 0u,
    };

    if (ggml_metal_library_has_tensor(lib) && !is_id && n_tok >= (ggml_metal_skinny_nax_enabled() ? 12 : 64) && q == 2 && (d_in % 32 == 0) && (group_size % 32 == 0) && (x->nb[1] % 16 == 0)) {
        auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_nestquant_e8_mm_nax");
        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_c,   1);
        ggml_metal_encoder_set_buffer  (enc, bid_s,   2);
        ggml_metal_encoder_set_buffer  (enc, bid_x,   3);
        ggml_metal_encoder_set_buffer  (enc, bid_l1,  4);
        ggml_metal_encoder_set_buffer  (enc, bid_z,   5);
        ggml_metal_encoder_set_buffer  (enc, bid_dst, 6);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, 16384, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, (n_tok + 63) / 64, (d_out + 63) / 64, 1, 128, 1, 1);
    } else {
        auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_nestquant_e8_mm");
        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_c,   1);
        ggml_metal_encoder_set_buffer  (enc, bid_s,   2);
        ggml_metal_encoder_set_buffer  (enc, bid_x,   3);
        ggml_metal_encoder_set_buffer  (enc, bid_ids, 4);
        ggml_metal_encoder_set_buffer  (enc, bid_l1,  5);
        ggml_metal_encoder_set_buffer  (enc, bid_z,   6);
        ggml_metal_encoder_set_buffer  (enc, bid_dst, 7);
        ggml_metal_encoder_dispatch_threadgroups(enc, (d_out + 15) / 16, n_pairs, 1, 32, 4, 1);
    }

    return 1;
}

int ggml_metal_op_flute_lut(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const bool is_id = (op->op == GGML_OP_FLUTE_LUT_MUL_MAT_ID);
    const ggml_tensor * packed  = op->src[0];
    const ggml_tensor * scales  = op->src[1];
    const ggml_tensor * vec_lut = op->src[2];
    const ggml_tensor * x       = op->src[3];
    const ggml_tensor * ids     = is_id ? op->src[4] : nullptr;
    const ggml_tensor * l1      = is_id ? op->src[5] : op->src[4];
    const ggml_tensor * l2      = is_id ? op->src[6] : op->src[5];

    int32_t params[3] = { 0, 0, 0 };
    memcpy(params, op->op_params, sizeof(params));
    const int32_t bits       = params[0];
    const int32_t group_size = params[1];
    const int32_t rank       = params[2];

    const int32_t d_in     = (int32_t) x->ne[0];
    const int32_t d_out    = (int32_t) op->ne[0];
    const int32_t n_used   = is_id ? (int32_t) op->ne[1] : 1;
    const int32_t n_tok    = is_id ? (int32_t) op->ne[2] : (int32_t) op->ne[1];
    const int32_t n_pairs  = n_used * n_tok;
    const int32_t n_x      = is_id ? (int32_t) x->ne[1] : 1;
    const int32_t n_expert = is_id ? (int32_t) packed->ne[2] : 1;
    if (d_out <= 0 || n_pairs <= 0) {
        return 1;
    }

    const ggml_metal_buffer_id bid_p   = ggml_metal_get_buffer_id(packed);
    const ggml_metal_buffer_id bid_s   = ggml_metal_get_buffer_id(scales);
    const ggml_metal_buffer_id bid_lut = ggml_metal_get_buffer_id(vec_lut);
    const ggml_metal_buffer_id bid_x   = ggml_metal_get_buffer_id(x);
    const ggml_metal_buffer_id bid_ids = is_id ? ggml_metal_get_buffer_id(ids) : bid_x;
    const ggml_metal_buffer_id bid_l1  = (rank > 0) ? ggml_metal_get_buffer_id(l1) : bid_s;
    const ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(op);
    ggml_metal_buffer_id bid_z = bid_dst;
    if (rank > 0) {
        const size_t z_bytes = (size_t) n_pairs * (size_t) rank * sizeof(float);
        ggml_metal_op_concurrency_reset(ctx);
        bid_z = ggml_metal_device_get_f16_scratch(ctx->dev, 2, z_bytes);
        ggml_metal_encode_svdquant_l2(ctx, l2, x, ids, bid_z, d_in, rank, n_pairs, n_used, n_x, n_expert, is_id);
        ggml_metal_encoder_memory_barrier(enc);
    }

    ggml_metal_kargs_flute_lut args = {
        d_in, d_out, bits, group_size, rank, n_pairs, n_used, n_x, n_expert, is_id ? 1 : 0,
        (uint64_t) packed->nb[1],
        is_id ? (uint64_t) packed->nb[2] : 0u,
        (uint64_t) scales->nb[1],
        is_id ? (uint64_t) scales->nb[2] : 0u,
        (rank > 0) ? (uint64_t) l1->nb[1] : 0u,
        (rank > 0 && is_id) ? (uint64_t) l1->nb[2] : 0u,
        (uint64_t) x->nb[1],
        is_id ? (uint64_t) x->nb[2] : 0u,
        is_id ? (uint64_t) ids->nb[0] : 0u,
        is_id ? (uint64_t) ids->nb[1] : 0u,
        (uint64_t) op->nb[1],
        is_id ? (uint64_t) op->nb[2] : 0u,
    };

    const bool skinny_flute = ggml_metal_skinny_nax_enabled();
    const bool use_flute_id_nax =
        ggml_metal_library_has_tensor(lib) && is_id &&
        (bits == 2 || bits == 4 || bits == 6 || bits == 8) &&
        ((n_tok >= 16) || (skinny_flute && n_tok >= 12 && n_pairs >= n_expert)) &&
        (d_in % 32 == 0) && (group_size % 32 == 0) &&
        ((bid_x.offs & 15u) == 0u) && ((x->nb[1] & 15) == 0) && ((x->nb[2] & 15) == 0);

    if (!is_id && bits == 4 && rank == 0 &&
        ggml_metal_kiln_apple_flute4(ctx->dev, enc, op,
                                     bid_p, bid_s, bid_lut, bid_x, bid_dst,
                                     group_size)) {
        return 1;
    }

    if (ggml_metal_library_has_tensor(lib) && !is_id && n_tok >= (skinny_flute ? 12 : 64) && (d_in % 32 == 0) && (group_size % 32 == 0) && (x->nb[1] % 16 == 0)) {
        auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_flute_lut_mm_nax");
        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_p,   1);
        ggml_metal_encoder_set_buffer  (enc, bid_s,   2);
        ggml_metal_encoder_set_buffer  (enc, bid_lut, 3);
        ggml_metal_encoder_set_buffer  (enc, bid_x,   4);
        ggml_metal_encoder_set_buffer  (enc, bid_l1,  5);
        ggml_metal_encoder_set_buffer  (enc, bid_z,   6);
        ggml_metal_encoder_set_buffer  (enc, bid_dst, 7);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, 20480, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, (n_tok + 63) / 64, (d_out + 63) / 64, 1, 128, 1, 1);
    } else if (use_flute_id_nax) {
        auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_flute_lut_id_nax");
        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_p,   1);
        ggml_metal_encoder_set_buffer  (enc, bid_s,   2);
        ggml_metal_encoder_set_buffer  (enc, bid_lut, 3);
        ggml_metal_encoder_set_buffer  (enc, bid_x,   4);
        ggml_metal_encoder_set_buffer  (enc, bid_ids, 5);
        ggml_metal_encoder_set_buffer  (enc, bid_l1,  6);
        ggml_metal_encoder_set_buffer  (enc, bid_z,   7);
        ggml_metal_encoder_set_buffer  (enc, bid_dst, 8);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, 18432, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, (d_out + 127) / 128, n_expert, 1, 128, 1, 1);
    } else {
        auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_flute_lut_mm");
        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_p,   1);
        ggml_metal_encoder_set_buffer  (enc, bid_s,   2);
        ggml_metal_encoder_set_buffer  (enc, bid_lut, 3);
        ggml_metal_encoder_set_buffer  (enc, bid_x,   4);
        ggml_metal_encoder_set_buffer  (enc, bid_ids, 5);
        ggml_metal_encoder_set_buffer  (enc, bid_l1,  6);
        ggml_metal_encoder_set_buffer  (enc, bid_z,   7);
        ggml_metal_encoder_set_buffer  (enc, bid_dst, 8);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, 4096, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, (d_out + 15) / 16, n_pairs, 1, 32, 4, 1);
    }

    return 1;
}

int ggml_metal_op_qtip(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const bool is_id = (op->op == GGML_OP_QTIP_MUL_MAT_ID);
    const ggml_tensor * packed_bits = op->src[0];
    const ggml_tensor * scales      = op->src[1];
    const ggml_tensor * init_states = op->src[2];
    const ggml_tensor * codebook    = op->src[3];
    const ggml_tensor * x           = op->src[4];
    const ggml_tensor * ids         = is_id ? op->src[5] : nullptr;

    int32_t params[4] = { 0, 0, 0, 0 };
    memcpy(params, op->op_params, sizeof(params));
    const int32_t d_in       = params[0];
    const int32_t L          = params[1];
    const int32_t R          = params[2];
    const int32_t group_size = params[3];

    const int32_t d_out    = (int32_t) op->ne[0];
    const int32_t n_used   = is_id ? (int32_t) op->ne[1] : 1;
    const int32_t n_tok    = is_id ? (int32_t) op->ne[2] : (int32_t) op->ne[1];
    const int32_t n_pairs  = n_used * n_tok;
    const int32_t n_x      = is_id ? (int32_t) x->ne[1] : 1;
    const int32_t n_expert = is_id ? (int32_t) packed_bits->ne[2] : 1;
    if (d_out <= 0 || n_pairs <= 0) {
        return 1;
    }

    const int32_t n_groups   = d_in / group_size;
    const size_t  shmem_cb   = (L <= 10) ? (size_t(1u << L) * sizeof(float)) : 0u;
    const size_t  shmem_r2   = shmem_cb + (size_t) d_in * sizeof(float);
    const ggml_metal_buffer_id bid_p_chk = ggml_metal_get_buffer_id(packed_bits);
    const ggml_metal_buffer_id bid_x_chk = ggml_metal_get_buffer_id(x);
    const bool    r2_geom_ok = (R == 2) && (L <= 10) && ((group_size & 15) == 0) && ((d_in & 15) == 0) &&
                               ((bid_p_chk.offs & 3u) == 0u) &&
                               ((packed_bits->nb[1] & 3) == 0) && (!is_id || (packed_bits->nb[2] & 3) == 0);
    const bool    x_vec4_ok  = ((bid_x_chk.offs & 15u) == 0u) &&
                               ((x->nb[1] & 15) == 0) && (!is_id || (x->nb[2] & 15) == 0);
    // Small-M Metal 4 NAX: lower threshold from n_tok >= 16 to n_tok >= 12 when n_pairs >= n_expert
    // so small prefill batches hit M5 Pro NAX tensor cores without regressing pp8
    // (using kernel_qtip_r2_id_nax's n_chunk <= 32 half-NAX skip and fast cold-expert exit).
    const bool    skinny_qtip = ggml_metal_skinny_nax_enabled();
    const bool    use_r2_nax = is_id && ggml_metal_library_has_tensor(lib) && r2_geom_ok && x_vec4_ok &&
                               ((n_tok >= 16) || (skinny_qtip && n_tok >= 12 && n_pairs >= n_expert)) &&
                               ((d_in % 32) == 0) && ((group_size % 32) == 0);
    const bool    use_r2_mv  = r2_geom_ok && (shmem_r2 <= 32768u);
    const bool    use_r2_grp = is_id && !use_r2_nax && r2_geom_ok && x_vec4_ok &&
                               (n_tok >= 2) && (!use_r2_mv || n_pairs * 3 > n_expert);
    const bool    r4_geom_ok = (R == 4) && (L <= 10) && ((group_size & 7) == 0) && ((d_in & 7) == 0) &&
                               ((bid_p_chk.offs & 3u) == 0u) &&
                               ((packed_bits->nb[1] & 3) == 0) && (!is_id || (packed_bits->nb[2] & 3) == 0);
    const bool    use_r4_nax = is_id && ggml_metal_library_has_tensor(lib) && r4_geom_ok && x_vec4_ok &&
                               ((n_tok >= 16) || (skinny_qtip && n_tok >= 12 && n_pairs >= n_expert)) &&
                               ((d_in % 32) == 0) && ((group_size % 32) == 0);
    const bool    use_r4_mv  = r4_geom_ok && (shmem_r2 <= 32768u);

    auto qtip_se_type_code = [&](const ggml_tensor * se_w, int32_t cur_d_in) -> int32_t {
        if (!se_w) return 0;
        if (se_w->type == GGML_TYPE_Q4_K && (cur_d_in % 256) == 0) return 12;
        if (se_w->type == GGML_TYPE_Q8_0 && (cur_d_in % 32)  == 0) return 8;
        if (se_w->type == GGML_TYPE_F16)                           return 1;
        if (se_w->type == GGML_TYPE_F32)                           return 2;
        return 0;
    };

    struct qtip_fused_block {
        const ggml_tensor * qtip    = nullptr;
        const ggml_tensor * csr     = nullptr;
        const ggml_tensor * bias    = nullptr;
        const ggml_tensor * se_ids  = nullptr;
        const ggml_tensor * se_w    = nullptr;
        int32_t             se_type = 0;
        ggml_tensor       * out     = nullptr;
        int                 n_nodes = 0;
    };

    // Parse a QTIP_MUL_MAT_ID block with optional SpQR CSR + optional lb.bias + optional 7-node SE bypass
    // (Patterns 1-SE-a, 1-SE-a-strided, 1-SE-b, 1-SE-c, 1-SE-d, 1-SE-plain, and non-SE variants).
    // (RESHAPEs are filtered out of ctx->idxs.)
    auto parse_qtip_block = [&](int b, bool allow_se, qtip_fused_block & blk) -> bool {
        if (b >= ctx->n_nodes()) {
            return false;
        }
        ggml_tensor * q = ctx->node(b);
        if (q->op != GGML_OP_QTIP_MUL_MAT_ID || (q->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return false;
        }
        const ggml_tensor * q_p   = q->src[0];
        const ggml_tensor * q_x   = q->src[4];
        const ggml_tensor * q_ids = q->src[5];
        int32_t qp[4] = { 0, 0, 0, 0 };
        memcpy(qp, q->op_params, sizeof(qp));
        const int32_t q_d_in  = qp[0];
        const int32_t q_d_out = (int32_t) q->ne[0];
        const int32_t q_n_exp = (int32_t) q_p->ne[2];

        auto csr_matches = [&](const ggml_tensor * c) -> bool {
            return c != nullptr && c->op == GGML_OP_SPARSE_CSR_MUL_MAT_ID &&
                   (c->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                   (c->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                   c->src[3] == q_x && c->src[4] == q_ids &&
                   c->src[0] != nullptr && c->src[1] != nullptr && c->src[2] != nullptr &&
                   c->src[0]->ne[0] == (int64_t) q_n_exp * q_d_out + 1 &&
                   (c->src[2]->type == GGML_TYPE_F16 || c->src[2]->type == GGML_TYPE_F32) &&
                   ggml_are_same_shape(c, q);
        };
        auto bias_matches = [&](const ggml_tensor * b_tbl, const ggml_tensor * add_op) -> bool {
            return b_tbl != nullptr && b_tbl->type == GGML_TYPE_F32 && b_tbl->nb[0] == sizeof(float) &&
                   b_tbl->ne[0] == q_d_out && b_tbl->ne[1] == q_n_exp && b_tbl->ne[2] == 1 && b_tbl->ne[3] == 1 &&
                   add_op->type == GGML_TYPE_F32 && add_op->nb[0] == sizeof(float) && ggml_are_same_shape(add_op, q);
        };

        blk = {};
        blk.qtip    = q;
        blk.out     = q;
        blk.n_nodes = 1;

        if (ctx->node_has_n_uses(b + 0, 1) && (q->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
            // Pattern 1a/1b: QTIP + SPARSE_CSR + ADD [+ [CONT(ids)] + GET_ROWS(bias) + ADD]
            if (b + 3 <= ctx->n_nodes() && ctx->node(b + 1)->op == GGML_OP_SPARSE_CSR_MUL_MAT_ID &&
                ctx->node(b + 2)->op == GGML_OP_ADD && ctx->node_has_n_uses(b + 1, 1) &&
                (ctx->node(b + 2)->flags & GGML_TENSOR_FLAG_COMPUTE) != 0) {
                const ggml_tensor * c_op = ctx->node(b + 1);
                ggml_tensor       * add1 = ctx->node(b + 2);
                const bool add1_ok = csr_matches(c_op) &&
                    ((add1->src[0] == q && add1->src[1] == c_op) || (add1->src[1] == q && add1->src[0] == c_op)) &&
                    add1->type == GGML_TYPE_F32 && add1->nb[0] == sizeof(float) && ggml_are_same_shape(add1, q);
                if (add1_ok) {
                    // Trailing CONT(ids) + GET_ROWS(bias) + ADD (6 nodes)
                    if (b + 6 <= ctx->n_nodes() && ctx->node_has_n_uses(b + 2, 1) &&
                        (add1->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                        ctx->node(b + 3)->op == GGML_OP_CONT &&
                        ctx->node(b + 4)->op == GGML_OP_GET_ROWS &&
                        ctx->node(b + 5)->op == GGML_OP_ADD &&
                        (ctx->node(b + 3)->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                        (ctx->node(b + 4)->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                        (ctx->node(b + 5)->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                        ctx->node_has_n_uses(b + 3, 1) && ctx->node_has_n_uses(b + 4, 1)) {
                        const ggml_tensor * ids_c  = ctx->node(b + 3);
                        const ggml_tensor * gr_op  = ctx->node(b + 4);
                        ggml_tensor       * add2   = ctx->node(b + 5);
                        const ggml_tensor * ids_fl = gr_op->src[1];
                        const ggml_tensor * b_rhs  = (add2->src[0] == add1) ? add2->src[1] : ((add2->src[1] == add1) ? add2->src[0] : nullptr);
                        const bool ids_ok  = (ids_c->src[0] == q_ids && ids_fl != nullptr && ids_fl->op == GGML_OP_RESHAPE && ids_fl->src[0] == ids_c && ctx->tensor_use_count(ids_fl) == 1);
                        const bool brhs_ok = (b_rhs != nullptr && b_rhs->op == GGML_OP_RESHAPE && b_rhs->src[0] == gr_op && ctx->tensor_use_count(b_rhs) == 1);
                        if (ids_ok && brhs_ok && bias_matches(gr_op->src[0], add2)) {
                            blk.csr     = c_op;
                            blk.bias    = gr_op->src[0];
                            blk.out     = add2;
                            blk.n_nodes = 6;
                        }
                    }
                    // Trailing GET_ROWS(bias) + ADD (5 nodes, contiguous ids)
                    if (blk.n_nodes == 1 && b + 5 <= ctx->n_nodes() && ctx->node_has_n_uses(b + 2, 1) &&
                        (add1->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                        ctx->node(b + 3)->op == GGML_OP_GET_ROWS &&
                        ctx->node(b + 4)->op == GGML_OP_ADD &&
                        (ctx->node(b + 3)->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                        (ctx->node(b + 4)->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                        ctx->node_has_n_uses(b + 3, 1)) {
                        const ggml_tensor * gr_op  = ctx->node(b + 3);
                        ggml_tensor       * add2   = ctx->node(b + 4);
                        const ggml_tensor * ids_fl = gr_op->src[1];
                        const ggml_tensor * b_rhs  = (add2->src[0] == add1) ? add2->src[1] : ((add2->src[1] == add1) ? add2->src[0] : nullptr);
                        const bool ids_ok  = (ids_fl != nullptr && ids_fl->op == GGML_OP_RESHAPE && ids_fl->src[0] == q_ids);
                        const bool brhs_ok = (b_rhs != nullptr && b_rhs->op == GGML_OP_RESHAPE && b_rhs->src[0] == gr_op && ctx->tensor_use_count(b_rhs) == 1);
                        if (ids_ok && brhs_ok && bias_matches(gr_op->src[0], add2)) {
                            blk.csr     = c_op;
                            blk.bias    = gr_op->src[0];
                            blk.out     = add2;
                            blk.n_nodes = 5;
                        }
                    }
                    // Fallback: QTIP + SPARSE_CSR + ADD only (3 nodes)
                    if (blk.n_nodes == 1) {
                        blk.csr     = c_op;
                        blk.out     = add1;
                        blk.n_nodes = 3;
                    }
                }
            }
            // Case A: strided ids -> CONT(ids) + GET_ROWS(bias) + ADD (4 nodes, no CSR)
            if (blk.n_nodes == 1 && b + 4 <= ctx->n_nodes() && ctx->node(b + 1)->op == GGML_OP_CONT) {
                const ggml_tensor * ids_c  = ctx->node(b + 1);
                const ggml_tensor * gr_op  = ctx->node(b + 2);
                ggml_tensor       * add_op = ctx->node(b + 3);
                if (gr_op->op == GGML_OP_GET_ROWS && add_op->op == GGML_OP_ADD &&
                    (ids_c->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                    (gr_op->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                    (add_op->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                    ids_c->src[0] == q_ids &&
                    ctx->node_has_n_uses(b + 1, 1) && ctx->node_has_n_uses(b + 2, 1)) {
                    const ggml_tensor * ids_flat = gr_op->src[1];
                    const ggml_tensor * b_tbl    = gr_op->src[0];
                    const ggml_tensor * b_rhs    = (add_op->src[0] == q) ? add_op->src[1] : ((add_op->src[1] == q) ? add_op->src[0] : nullptr);
                    const bool ids_ok  = (ids_flat != nullptr && ids_flat->op == GGML_OP_RESHAPE && ids_flat->src[0] == ids_c && ctx->tensor_use_count(ids_flat) == 1);
                    const bool brhs_ok = (b_rhs != nullptr && b_rhs->op == GGML_OP_RESHAPE && b_rhs->src[0] == gr_op && ctx->tensor_use_count(b_rhs) == 1);
                    if (ids_ok && brhs_ok && bias_matches(b_tbl, add_op)) {
                        blk.bias    = b_tbl;
                        blk.out     = add_op;
                        blk.n_nodes = 4;
                    }
                }
            }
            // Case B: contiguous ids -> GET_ROWS(bias) + ADD (3 nodes, no CSR)
            if (blk.n_nodes == 1 && b + 3 <= ctx->n_nodes()) {
                const ggml_tensor * gr_op  = ctx->node(b + 1);
                ggml_tensor       * add_op = ctx->node(b + 2);
                if (gr_op->op == GGML_OP_GET_ROWS && add_op->op == GGML_OP_ADD &&
                    (gr_op->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                    (add_op->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                    ctx->node_has_n_uses(b + 1, 1)) {
                    const ggml_tensor * ids_flat = gr_op->src[1];
                    const ggml_tensor * b_tbl    = gr_op->src[0];
                    const ggml_tensor * b_rhs    = (add_op->src[0] == q) ? add_op->src[1] : ((add_op->src[1] == q) ? add_op->src[0] : nullptr);
                    const bool ids_ok  = (ids_flat != nullptr && ids_flat->op == GGML_OP_RESHAPE && ids_flat->src[0] == q_ids);
                    const bool brhs_ok = (b_rhs != nullptr && b_rhs->op == GGML_OP_RESHAPE && b_rhs->src[0] == gr_op && ctx->tensor_use_count(b_rhs) == 1);
                    if (ids_ok && brhs_ok && bias_matches(b_tbl, add_op)) {
                        blk.bias    = b_tbl;
                        blk.out     = add_op;
                        blk.n_nodes = 3;
                    }
                }
            }
        }

        // Optional trailing 7-node Super-Expert bypass:
        //   SUPER_EXPERT_ROUTE(0) + MUL_MAT_ID(se_w, x, se_slot) + SUPER_EXPERT_ROUTE(1) + MUL + SCALE(-1,1) + MUL + ADD
        const int k = b + blk.n_nodes;
        if (allow_se && k + 7 <= ctx->n_nodes() &&
            ctx->node_has_n_uses(k - 1, 1) && (blk.out->flags & GGML_TENSOR_FLAG_OUTPUT) == 0) {
            static const ggml_op se_ops[7] = {
                GGML_OP_SUPER_EXPERT_ROUTE,
                GGML_OP_MUL_MAT_ID,
                GGML_OP_SUPER_EXPERT_ROUTE,
                GGML_OP_MUL,
                GGML_OP_SCALE,
                GGML_OP_MUL,
                GGML_OP_ADD,
            };
            if (ctx->can_fuse_subgraph(k, se_ops, 7)) {
                const ggml_tensor * se_slot  = ctx->node(k + 0);
                const ggml_tensor * y_se     = ctx->node(k + 1);
                const ggml_tensor * se_mask  = ctx->node(k + 2);
                const ggml_tensor * m_se     = ctx->node(k + 3);
                const ggml_tensor * inv_mask = ctx->node(k + 4);
                const ggml_tensor * m_low    = ctx->node(k + 5);
                ggml_tensor       * out_se   = ctx->node(k + 6);
                int32_t m0 = -1, m1 = -1;
                memcpy(&m0, se_slot->op_params, sizeof(m0));
                memcpy(&m1, se_mask->op_params, sizeof(m1));
                float sc = 0.0f, sb = 0.0f;
                memcpy(&sc, (const float *) inv_mask->op_params + 0, sizeof(float));
                memcpy(&sb, (const float *) inv_mask->op_params + 1, sizeof(float));
                const ggml_tensor * s_ids = se_slot->src[1];
                const ggml_tensor * s_w   = y_se->src[0];
                const int32_t stype = qtip_se_type_code(s_w, q_d_in);
                const bool se_ok =
                    m0 == 0 && m1 == 1 && sc == -1.0f && sb == 1.0f &&
                    se_slot->src[0]  == q_ids &&
                    se_mask->src[0]  == q_ids &&
                    se_mask->src[1]  == s_ids &&
                    y_se->src[1]     == q_x &&
                    y_se->src[2]     == se_slot &&
                    inv_mask->src[0] == se_mask &&
                    ((m_se->src[0]  == y_se    && m_se->src[1]  == se_mask)  || (m_se->src[1]  == y_se    && m_se->src[0]  == se_mask)) &&
                    ((m_low->src[0] == blk.out && m_low->src[1] == inv_mask) || (m_low->src[1] == blk.out && m_low->src[0] == inv_mask)) &&
                    ((out_se->src[0] == m_se   && out_se->src[1] == m_low)   || (out_se->src[1] == m_se   && out_se->src[0] == m_low)) &&
                    s_ids != nullptr && s_ids->type == GGML_TYPE_I32 && ggml_is_contiguous(s_ids) &&
                    s_ids->ne[0] > 0 && s_ids->ne[0] <= 16 && s_ids->ne[1] == 1 && s_ids->ne[2] == 1 && s_ids->ne[3] == 1 &&
                    s_w != nullptr && stype != 0 &&
                    s_w->ne[0] == q_d_in && s_w->ne[1] == q_d_out && s_w->ne[2] == s_ids->ne[0] && s_w->ne[3] == 1 &&
                    ggml_is_contiguous_rows(s_w) &&
                    out_se->type == GGML_TYPE_F32 && out_se->nb[0] == sizeof(float) && ggml_are_same_shape(out_se, q);
                if (se_ok) {
                    blk.se_ids  = s_ids;
                    blk.se_w    = s_w;
                    blk.se_type = stype;
                    blk.out     = out_se;
                    blk.n_nodes += 7;
                }
            }
        }
        return true;
    };

    // Fused QTIP R=2 / R=4 L=10 Gate + Up + SwiGLU (with optional CSR, bias, and Q4_K/Q8_0/F16/F32 SE bypass)
    // for decode & small-M MTP verify on ZAYA (n_used=1) and Qwen4 (n_used=8).
    // Reads the 4 KB float codebooks directly from L1 cache (zero threadgroup bank conflicts + 2x higher TG occupancy!).
    const size_t shmem_gu       = (size_t) d_in * sizeof(float);
    const bool   allow_row4_se  = is_id && !use_r2_nax && !use_r2_grp && use_r2_mv && (L == 10);
    const bool   allow_r4_gu    = is_id && !use_r4_nax && use_r4_mv && (L == 10);
    const bool   allow_se_block = allow_row4_se || use_r4_nax || (is_id && use_r4_mv);
    if ((allow_row4_se || allow_r4_gu) && ctx->use_fusion() && shmem_gu <= 32768u) {
        qtip_fused_block b0, b1;
        if (parse_qtip_block(idx, true, b0) &&
            idx + b0.n_nodes < ctx->n_nodes() &&
            ctx->node_has_n_uses(idx + b0.n_nodes - 1, 1) && (b0.out->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            parse_qtip_block(idx + b0.n_nodes, true, b1)) {
            const int glu_idx = idx + b0.n_nodes + b1.n_nodes;
            if (glu_idx < ctx->n_nodes() &&
                ctx->node_has_n_uses(glu_idx - 1, 1) && (b1.out->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                ctx->node(glu_idx)->op == GGML_OP_GLU) {
                ggml_tensor * glu = ctx->node(glu_idx);
                const bool b0_is_up   = (glu->src[0] == b1.out && glu->src[1] == b0.out);
                const bool b0_is_gate = (glu->src[0] == b0.out && glu->src[1] == b1.out);
                int32_t p1[4] = { 0, 0, 0, 0 };
                memcpy(p1, b1.qtip->op_params, sizeof(p1));
                const bool gu_ok =
                    (b0_is_up || b0_is_gate) &&
                    (glu->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                    ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU &&
                    ggml_get_op_params_i32(glu, 1) == 0 &&
                    glu->src[1] != nullptr &&
                    glu->type == GGML_TYPE_F32 && glu->nb[0] == sizeof(float) && ggml_are_same_shape(glu, op) &&
                    b1.qtip->src[4] == x && b1.qtip->src[5] == ids &&
                    ggml_are_same_shape(b1.qtip, op) &&
                    b1.qtip->src[0]->ne[2] == n_expert &&
                    p1[0] == d_in && p1[1] == L && p1[2] == R && p1[3] == group_size &&
                    ((ggml_metal_get_buffer_id(b1.qtip->src[0]).offs & 3u) == 0u) &&
                    ((b1.qtip->src[0]->nb[1] & 3) == 0) && ((b1.qtip->src[0]->nb[2] & 3) == 0) &&
                    !ggml_metal_tensors_overlap(glu, x) && !ggml_metal_tensors_overlap(glu, ids);
                if (gu_ok) {
                    const int total_fuse = b0.n_nodes + b1.n_nodes + 1;
                    for (int j = 1; j < total_fuse; ++j) {
                        if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + j))) {
                            ggml_metal_op_concurrency_reset(ctx);
                            break;
                        }
                    }
                    const qtip_fused_block & up_b = b0_is_up ? b0 : b1;
                    const qtip_fused_block & gt_b = b0_is_up ? b1 : b0;

                    const ggml_metal_buffer_id bid_x_g   = ggml_metal_get_buffer_id(x);
                    const ggml_metal_buffer_id bid_ids_g = ggml_metal_get_buffer_id(ids);
                    const ggml_metal_buffer_id bid_dst_g = ggml_metal_get_buffer_id(glu);

                    const ggml_metal_buffer_id bid_up_p  = ggml_metal_get_buffer_id(up_b.qtip->src[0]);
                    const ggml_metal_buffer_id bid_up_s  = ggml_metal_get_buffer_id(up_b.qtip->src[1]);
                    const ggml_metal_buffer_id bid_up_st = ggml_metal_get_buffer_id(up_b.qtip->src[2]);
                    const ggml_metal_buffer_id bid_up_cb = ggml_metal_get_buffer_id(up_b.qtip->src[3]);
                    const ggml_metal_buffer_id bid_up_b  = up_b.bias   ? ggml_metal_get_buffer_id(up_b.bias)        : bid_up_cb;
                    const ggml_metal_buffer_id bid_up_rp = up_b.csr    ? ggml_metal_get_buffer_id(up_b.csr->src[0]) : bid_up_cb;
                    const ggml_metal_buffer_id bid_up_ci = up_b.csr    ? ggml_metal_get_buffer_id(up_b.csr->src[1]) : bid_up_cb;
                    const ggml_metal_buffer_id bid_up_vl = up_b.csr    ? ggml_metal_get_buffer_id(up_b.csr->src[2]) : bid_up_cb;
                    const ggml_metal_buffer_id bid_up_si = up_b.se_ids ? ggml_metal_get_buffer_id(up_b.se_ids)      : bid_up_cb;
                    const ggml_metal_buffer_id bid_up_sw = up_b.se_w   ? ggml_metal_get_buffer_id(up_b.se_w)        : bid_up_cb;

                    const ggml_metal_buffer_id bid_gt_p  = ggml_metal_get_buffer_id(gt_b.qtip->src[0]);
                    const ggml_metal_buffer_id bid_gt_s  = ggml_metal_get_buffer_id(gt_b.qtip->src[1]);
                    const ggml_metal_buffer_id bid_gt_st = ggml_metal_get_buffer_id(gt_b.qtip->src[2]);
                    const ggml_metal_buffer_id bid_gt_cb = ggml_metal_get_buffer_id(gt_b.qtip->src[3]);
                    const ggml_metal_buffer_id bid_gt_b  = gt_b.bias   ? ggml_metal_get_buffer_id(gt_b.bias)        : bid_gt_cb;
                    const ggml_metal_buffer_id bid_gt_rp = gt_b.csr    ? ggml_metal_get_buffer_id(gt_b.csr->src[0]) : bid_gt_cb;
                    const ggml_metal_buffer_id bid_gt_ci = gt_b.csr    ? ggml_metal_get_buffer_id(gt_b.csr->src[1]) : bid_gt_cb;
                    const ggml_metal_buffer_id bid_gt_vl = gt_b.csr    ? ggml_metal_get_buffer_id(gt_b.csr->src[2]) : bid_gt_cb;
                    const ggml_metal_buffer_id bid_gt_si = gt_b.se_ids ? ggml_metal_get_buffer_id(gt_b.se_ids)      : bid_gt_cb;
                    const ggml_metal_buffer_id bid_gt_sw = gt_b.se_w   ? ggml_metal_get_buffer_id(gt_b.se_w)        : bid_gt_cb;

                    ggml_metal_kargs_qtip_gate_up gu_args = {
                        d_in, d_out, group_size, n_pairs, n_used, n_x, n_expert,
                        up_b.bias != nullptr ? 1 : 0,
                        up_b.csr  != nullptr ? 1 : 0,
                        (up_b.csr != nullptr && up_b.csr->src[2]->type == GGML_TYPE_F16) ? 1 : 0,
                        up_b.se_ids != nullptr ? (int32_t) up_b.se_ids->ne[0] : 0,
                        up_b.se_type,
                        gt_b.bias != nullptr ? 1 : 0,
                        gt_b.csr  != nullptr ? 1 : 0,
                        (gt_b.csr != nullptr && gt_b.csr->src[2]->type == GGML_TYPE_F16) ? 1 : 0,
                        gt_b.se_ids != nullptr ? (int32_t) gt_b.se_ids->ne[0] : 0,
                        gt_b.se_type,
                        0,
                        (uint64_t) up_b.qtip->src[0]->nb[1], (uint64_t) up_b.qtip->src[0]->nb[2],
                        (uint64_t) up_b.qtip->src[1]->nb[1], (uint64_t) up_b.qtip->src[1]->nb[2],
                        (uint64_t) up_b.qtip->src[2]->nb[1], (uint64_t) up_b.qtip->src[2]->nb[2],
                        up_b.bias ? (uint64_t) up_b.bias->nb[1] : 0u,
                        up_b.se_w ? (uint64_t) up_b.se_w->nb[1] : 0u,
                        up_b.se_w ? (uint64_t) up_b.se_w->nb[2] : 0u,
                        (uint64_t) gt_b.qtip->src[0]->nb[1], (uint64_t) gt_b.qtip->src[0]->nb[2],
                        (uint64_t) gt_b.qtip->src[1]->nb[1], (uint64_t) gt_b.qtip->src[1]->nb[2],
                        (uint64_t) gt_b.qtip->src[2]->nb[1], (uint64_t) gt_b.qtip->src[2]->nb[2],
                        gt_b.bias ? (uint64_t) gt_b.bias->nb[1] : 0u,
                        gt_b.se_w ? (uint64_t) gt_b.se_w->nb[1] : 0u,
                        gt_b.se_w ? (uint64_t) gt_b.se_w->nb[2] : 0u,
                        (uint64_t) x->nb[1],   (uint64_t) x->nb[2],
                        (uint64_t) ids->nb[0], (uint64_t) ids->nb[1],
                        (uint64_t) glu->nb[1], (uint64_t) glu->nb[2],
                    };

                    const char * kname = nullptr;
                    int rows_per_tg = 0;
                    if (R == 4) {
                        const int32_t words_per_group = group_size >> 3;
                        if (words_per_group <= 2)       { kname = "kernel_qtip_r4_gate_up_swiglu_sw2";  rows_per_tg = 64; }
                        else if (words_per_group <= 4)  { kname = "kernel_qtip_r4_gate_up_swiglu_sw4";  rows_per_tg = 32; }
                        else if (words_per_group <= 8)  { kname = "kernel_qtip_r4_gate_up_swiglu_sw8";  rows_per_tg = 16; }
                        else                            { kname = "kernel_qtip_r4_gate_up_swiglu_sw16"; rows_per_tg = 8;  }
                    } else {
                        if (n_groups <= 2)       { kname = "kernel_qtip_r2_gate_up_swiglu_sw2";  rows_per_tg = 64; }
                        else if (n_groups <= 16) { kname = "kernel_qtip_r2_gate_up_swiglu_sw4";  rows_per_tg = 32; }
                        else if (n_groups <= 32) { kname = "kernel_qtip_r2_gate_up_swiglu_sw8";  rows_per_tg = 16; }
                        else                     { kname = "kernel_qtip_r2_gate_up_swiglu_sw16"; rows_per_tg = 8;  }
                    }

                    auto pipeline = ggml_metal_library_get_pipeline_named(lib, kname);
                    ggml_metal_encoder_set_pipeline(enc, pipeline);
                    ggml_metal_encoder_set_bytes   (enc, &gu_args, sizeof(gu_args), 0);
                    ggml_metal_encoder_set_buffer  (enc, bid_x_g,   1);
                    ggml_metal_encoder_set_buffer  (enc, bid_ids_g, 2);
                    ggml_metal_encoder_set_buffer  (enc, bid_dst_g, 3);
                    ggml_metal_encoder_set_buffer  (enc, bid_up_p,  4);
                    ggml_metal_encoder_set_buffer  (enc, bid_up_s,  5);
                    ggml_metal_encoder_set_buffer  (enc, bid_up_st, 6);
                    ggml_metal_encoder_set_buffer  (enc, bid_up_cb, 7);
                    ggml_metal_encoder_set_buffer  (enc, bid_up_b,  8);
                    ggml_metal_encoder_set_buffer  (enc, bid_up_rp, 9);
                    ggml_metal_encoder_set_buffer  (enc, bid_up_ci, 10);
                    ggml_metal_encoder_set_buffer  (enc, bid_up_vl, 11);
                    ggml_metal_encoder_set_buffer  (enc, bid_up_si, 12);
                    ggml_metal_encoder_set_buffer  (enc, bid_up_sw, 13);
                    ggml_metal_encoder_set_buffer  (enc, bid_gt_p,  14);
                    ggml_metal_encoder_set_buffer  (enc, bid_gt_s,  15);
                    ggml_metal_encoder_set_buffer  (enc, bid_gt_st, 16);
                    ggml_metal_encoder_set_buffer  (enc, bid_gt_cb, 17);
                    ggml_metal_encoder_set_buffer  (enc, bid_gt_b,  18);
                    ggml_metal_encoder_set_buffer  (enc, bid_gt_rp, 19);
                    ggml_metal_encoder_set_buffer  (enc, bid_gt_ci, 20);
                    ggml_metal_encoder_set_buffer  (enc, bid_gt_vl, 21);
                    ggml_metal_encoder_set_buffer  (enc, bid_gt_si, 22);
                    ggml_metal_encoder_set_buffer  (enc, bid_gt_sw, 23);
                    ggml_metal_encoder_set_threadgroup_memory_size(enc, shmem_gu, 0);
                    ggml_metal_encoder_dispatch_threadgroups(enc, (d_out + rows_per_tg - 1) / rows_per_tg, n_pairs, 1, 128, 1, 1);
                    return total_fuse;
                }
            }
        }
    }

    // Optional fused SpQR CSR + lb.bias + Super-Expert bypass epilogue
    const ggml_tensor * bias_src   = nullptr;
    const ggml_tensor * csr_op     = nullptr;
    const ggml_tensor * se_ids_src = nullptr;
    const ggml_tensor * se_w_src   = nullptr;
    int32_t             se_type    = 0;
    ggml_tensor       * dst_op     = op;
    int                 n_fuse     = 1;
    if (is_id && (use_r2_nax || use_r2_grp || use_r2_mv || use_r4_nax || use_r4_mv) && ctx->use_fusion()) {
        qtip_fused_block blk;
        if (parse_qtip_block(idx, allow_se_block, blk) && blk.n_nodes > 1 &&
            !ggml_metal_tensors_overlap(blk.out, x) && !ggml_metal_tensors_overlap(blk.out, ids)) {
            csr_op     = blk.csr;
            bias_src   = blk.bias;
            se_ids_src = blk.se_ids;
            se_w_src   = blk.se_w;
            se_type    = blk.se_type;
            dst_op     = blk.out;
            n_fuse     = blk.n_nodes;
            for (int j = 1; j < n_fuse; ++j) {
                if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + j))) {
                    ggml_metal_op_concurrency_reset(ctx);
                    break;
                }
            }
        }
    }

    const ggml_metal_buffer_id bid_p      = ggml_metal_get_buffer_id(packed_bits);
    const ggml_metal_buffer_id bid_s      = ggml_metal_get_buffer_id(scales);
    const ggml_metal_buffer_id bid_st     = ggml_metal_get_buffer_id(init_states);
    const ggml_metal_buffer_id bid_cb     = ggml_metal_get_buffer_id(codebook);
    const ggml_metal_buffer_id bid_x      = ggml_metal_get_buffer_id(x);
    const ggml_metal_buffer_id bid_ids    = is_id ? ggml_metal_get_buffer_id(ids) : bid_x;
    const ggml_metal_buffer_id bid_b      = bias_src ? ggml_metal_get_buffer_id(bias_src) : bid_cb;
    const ggml_metal_buffer_id bid_dst    = ggml_metal_get_buffer_id(dst_op);
    const ggml_metal_buffer_id bid_rp     = csr_op ? ggml_metal_get_buffer_id(csr_op->src[0]) : bid_cb;
    const ggml_metal_buffer_id bid_ci     = csr_op ? ggml_metal_get_buffer_id(csr_op->src[1]) : bid_cb;
    const ggml_metal_buffer_id bid_val    = csr_op ? ggml_metal_get_buffer_id(csr_op->src[2]) : bid_cb;
    const ggml_metal_buffer_id bid_se_ids = se_ids_src ? ggml_metal_get_buffer_id(se_ids_src) : bid_cb;
    const ggml_metal_buffer_id bid_se_w   = se_w_src   ? ggml_metal_get_buffer_id(se_w_src)   : bid_cb;

    const bool csr_inline = (csr_op != nullptr) &&
        ((!use_r2_nax && !use_r2_grp && use_r2_mv && (L == 10)) || use_r4_nax || use_r4_mv);

    ggml_metal_kargs_qtip args = {
        d_in, d_out, L, R, group_size, n_pairs, n_used, n_x, n_expert, is_id ? 1 : 0,
        (uint64_t) packed_bits->nb[1],
        is_id ? (uint64_t) packed_bits->nb[2] : 0u,
        (uint64_t) scales->nb[1],
        is_id ? (uint64_t) scales->nb[2] : 0u,
        (uint64_t) init_states->nb[1],
        is_id ? (uint64_t) init_states->nb[2] : 0u,
        (uint64_t) x->nb[1],
        is_id ? (uint64_t) x->nb[2] : 0u,
        is_id ? (uint64_t) ids->nb[0] : 0u,
        is_id ? (uint64_t) ids->nb[1] : 0u,
        (uint64_t) dst_op->nb[1],
        is_id ? (uint64_t) dst_op->nb[2] : 0u,
        bias_src != nullptr ? 1 : 0,
        csr_inline ? 1 : 0,
        (csr_op != nullptr && csr_op->src[2]->type == GGML_TYPE_F16) ? 1 : 0,
        se_ids_src != nullptr ? (int32_t) se_ids_src->ne[0] : 0,
        bias_src != nullptr ? (uint64_t) bias_src->nb[1] : 0u,
        se_type,
        0,
        se_w_src != nullptr ? (uint64_t) se_w_src->nb[1] : 0u,
        se_w_src != nullptr ? (uint64_t) se_w_src->nb[2] : 0u,
    };

    if (!is_id && bias_src == nullptr && !csr_inline && se_ids_src == nullptr &&
        ggml_metal_kiln_apple_qtip(ctx->dev, enc, op,
                                   bid_p, bid_s, bid_st, bid_cb, bid_x, bid_dst,
                                   d_in, L, R, group_size)) {
        return n_fuse;
    }

    if (ggml_metal_library_has_tensor(lib) && !is_id && n_tok >= (skinny_qtip ? 12 : 64) && (d_in % 32 == 0) && (group_size % 32 == 0) && L <= 10 && (x->nb[1] % 16 == 0)) {
        auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_qtip_mm_nax");
        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_p,   1);
        ggml_metal_encoder_set_buffer  (enc, bid_s,   2);
        ggml_metal_encoder_set_buffer  (enc, bid_st,  3);
        ggml_metal_encoder_set_buffer  (enc, bid_cb,  4);
        ggml_metal_encoder_set_buffer  (enc, bid_x,   5);
        ggml_metal_encoder_set_buffer  (enc, bid_dst, 6);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, 20480, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, (n_tok + 63) / 64, (d_out + 63) / 64, 1, 128, 1, 1);
    } else if (use_r2_nax) {
        auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_qtip_r2_id_nax");
        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_p,   1);
        ggml_metal_encoder_set_buffer  (enc, bid_s,   2);
        ggml_metal_encoder_set_buffer  (enc, bid_st,  3);
        ggml_metal_encoder_set_buffer  (enc, bid_cb,  4);
        ggml_metal_encoder_set_buffer  (enc, bid_x,   5);
        ggml_metal_encoder_set_buffer  (enc, bid_ids, 6);
        ggml_metal_encoder_set_buffer  (enc, bid_b,   7);
        ggml_metal_encoder_set_buffer  (enc, bid_dst, 8);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, 18432, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, (d_out + 127) / 128, n_expert, 1, 128, 1, 1);
    } else if (use_r2_grp) {
        const char * kname = nullptr;
        int rows_per_tg = 0;
        if (n_groups <= 2)       { kname = "kernel_qtip_r2_id_grouped_sw2";  rows_per_tg = 64; }
        else if (n_groups <= 4)  { kname = "kernel_qtip_r2_id_grouped_sw4";  rows_per_tg = 32; }
        else if (n_groups <= 8)  { kname = "kernel_qtip_r2_id_grouped_sw8";  rows_per_tg = 16; }
        else if (n_groups <= 16) { kname = "kernel_qtip_r2_id_grouped_sw16"; rows_per_tg = 8;  }
        else                     { kname = "kernel_qtip_r2_id_grouped_sw32"; rows_per_tg = 4;  }
        auto pipeline = ggml_metal_library_get_pipeline_named(lib, kname);
        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_p,   1);
        ggml_metal_encoder_set_buffer  (enc, bid_s,   2);
        ggml_metal_encoder_set_buffer  (enc, bid_st,  3);
        ggml_metal_encoder_set_buffer  (enc, bid_cb,  4);
        ggml_metal_encoder_set_buffer  (enc, bid_x,   5);
        ggml_metal_encoder_set_buffer  (enc, bid_ids, 6);
        ggml_metal_encoder_set_buffer  (enc, bid_b,   7);
        ggml_metal_encoder_set_buffer  (enc, bid_dst, 8);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, shmem_cb, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, (d_out + rows_per_tg - 1) / rows_per_tg, n_expert, 1, 128, 1, 1);
    } else if (use_r2_mv) {
        const char * kname = nullptr;
        int rows_per_tg = 0;
        int nth_mv      = 128;
        if (L == 10) {
            if (n_groups <= 2)       { kname = "kernel_qtip_r2_mv_row4_l10_sw2";  rows_per_tg = 64; nth_mv = 64; }
            else if (n_groups <= 4)  { kname = "kernel_qtip_r2_mv_row4_l10_sw4";  rows_per_tg = 64; }
            else if (n_groups <= 16) { kname = "kernel_qtip_r2_mv_row4_l10_sw8";  rows_per_tg = 32; }
            else if (n_groups <= 32) { kname = "kernel_qtip_r2_mv_row4_l10_sw16"; rows_per_tg = 16; }
            else                     { kname = "kernel_qtip_r2_mv_row4_l10_sw32"; rows_per_tg = 8;  }
        } else {
            if (n_groups <= 2)       { kname = "kernel_qtip_r2_mv_sw2";  rows_per_tg = 64; }
            else if (n_groups <= 4)  { kname = "kernel_qtip_r2_mv_sw4";  rows_per_tg = 32; }
            else if (n_groups <= 8)  { kname = "kernel_qtip_r2_mv_sw8";  rows_per_tg = 32; }
            else if (n_groups <= 16) { kname = "kernel_qtip_r2_mv_sw16"; rows_per_tg = 16; }
            else                     { kname = "kernel_qtip_r2_mv_sw32"; rows_per_tg = 8;  }
        }
        auto pipeline = ggml_metal_library_get_pipeline_named(lib, kname);
        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_p,   1);
        ggml_metal_encoder_set_buffer  (enc, bid_s,   2);
        ggml_metal_encoder_set_buffer  (enc, bid_st,  3);
        ggml_metal_encoder_set_buffer  (enc, bid_cb,  4);
        ggml_metal_encoder_set_buffer  (enc, bid_x,   5);
        ggml_metal_encoder_set_buffer  (enc, bid_ids, 6);
        ggml_metal_encoder_set_buffer  (enc, bid_b,   7);
        ggml_metal_encoder_set_buffer  (enc, bid_dst, 8);
        if (L == 10) {
            ggml_metal_encoder_set_buffer(enc, bid_rp,     9);
            ggml_metal_encoder_set_buffer(enc, bid_ci,     10);
            ggml_metal_encoder_set_buffer(enc, bid_val,    11);
            ggml_metal_encoder_set_buffer(enc, bid_se_ids, 12);
            ggml_metal_encoder_set_buffer(enc, bid_se_w,   13);
        }
        const size_t shmem_mv = (L == 10)
            ? ((size_t) d_in * sizeof(float))
            : shmem_r2;
        ggml_metal_encoder_set_threadgroup_memory_size(enc, shmem_mv, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, (d_out + rows_per_tg - 1) / rows_per_tg, n_pairs, 1, nth_mv, 1, 1);
    } else if (use_r4_nax) {
        auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_qtip_r4_id_nax");
        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_p,      1);
        ggml_metal_encoder_set_buffer  (enc, bid_s,      2);
        ggml_metal_encoder_set_buffer  (enc, bid_st,     3);
        ggml_metal_encoder_set_buffer  (enc, bid_cb,     4);
        ggml_metal_encoder_set_buffer  (enc, bid_x,      5);
        ggml_metal_encoder_set_buffer  (enc, bid_ids,    6);
        ggml_metal_encoder_set_buffer  (enc, bid_b,      7);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,    8);
        ggml_metal_encoder_set_buffer  (enc, bid_rp,     9);
        ggml_metal_encoder_set_buffer  (enc, bid_ci,     10);
        ggml_metal_encoder_set_buffer  (enc, bid_val,    11);
        ggml_metal_encoder_set_buffer  (enc, bid_se_ids, 12);
        ggml_metal_encoder_set_buffer  (enc, bid_se_w,   13);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, 18432, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, (d_out + 127) / 128, n_expert, 1, 128, 1, 1);
    } else if (use_r4_mv) {
        const char * kname = nullptr;
        int rows_per_tg = 0;
        int nth_mv      = 128;
        const int32_t words_per_group = group_size >> 3;
        if (words_per_group <= 2)       { kname = "kernel_qtip_r4_mv_row4_l10_sw2";  rows_per_tg = 128; nth_mv = 64; }
        else if (words_per_group <= 4)  { kname = "kernel_qtip_r4_mv_row4_l10_sw4";  rows_per_tg = 128; }
        else if (words_per_group <= 8)  { kname = "kernel_qtip_r4_mv_row4_l10_sw8";  rows_per_tg = 64;  }
        else if (words_per_group <= 16) { kname = "kernel_qtip_r4_mv_row4_l10_sw16"; rows_per_tg = 32;  }
        else                            { kname = "kernel_qtip_r4_mv_row4_l10_sw32"; rows_per_tg = 16;  }
        auto pipeline = ggml_metal_library_get_pipeline_named(lib, kname);
        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_p,      1);
        ggml_metal_encoder_set_buffer  (enc, bid_s,      2);
        ggml_metal_encoder_set_buffer  (enc, bid_st,     3);
        ggml_metal_encoder_set_buffer  (enc, bid_cb,     4);
        ggml_metal_encoder_set_buffer  (enc, bid_x,      5);
        ggml_metal_encoder_set_buffer  (enc, bid_ids,    6);
        ggml_metal_encoder_set_buffer  (enc, bid_b,      7);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,    8);
        ggml_metal_encoder_set_buffer  (enc, bid_rp,     9);
        ggml_metal_encoder_set_buffer  (enc, bid_ci,     10);
        ggml_metal_encoder_set_buffer  (enc, bid_val,    11);
        ggml_metal_encoder_set_buffer  (enc, bid_se_ids, 12);
        ggml_metal_encoder_set_buffer  (enc, bid_se_w,   13);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, shmem_r2, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, (d_out + rows_per_tg - 1) / rows_per_tg, n_pairs, 1, nth_mv, 1, 1);
    } else {
        auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_qtip_mm");
        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_p,   1);
        ggml_metal_encoder_set_buffer  (enc, bid_s,   2);
        ggml_metal_encoder_set_buffer  (enc, bid_st,  3);
        ggml_metal_encoder_set_buffer  (enc, bid_cb,  4);
        ggml_metal_encoder_set_buffer  (enc, bid_x,   5);
        ggml_metal_encoder_set_buffer  (enc, bid_ids, 6);
        ggml_metal_encoder_set_buffer  (enc, bid_dst, 7);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, L <= 10 ? (size_t(1u << L) * sizeof(float)) : 16, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, (d_out + 3) / 4, n_pairs, 1, 32, 4, 1);
    }

    if (csr_op != nullptr && !csr_inline) {
        ggml_metal_op_concurrency_reset(ctx);
        ggml_metal_kargs_sparse_csr cargs = {
            d_in, d_out, n_pairs, n_used, n_x, n_expert,
            1,
            csr_op->src[2]->type == GGML_TYPE_F16 ? 1 : 0,
            (uint64_t) x->nb[1],
            (uint64_t) x->nb[2],
            (uint64_t) ids->nb[0],
            (uint64_t) ids->nb[1],
            (uint64_t) dst_op->nb[1],
            (uint64_t) dst_op->nb[2],
            1, 0,
        };
        auto cpipe = ggml_metal_library_get_pipeline_named(lib, "kernel_sparse_csr_mm");
        ggml_metal_encoder_set_pipeline(enc, cpipe);
        ggml_metal_encoder_set_bytes   (enc, &cargs, sizeof(cargs), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_rp,  1);
        ggml_metal_encoder_set_buffer  (enc, bid_ci,  2);
        ggml_metal_encoder_set_buffer  (enc, bid_val, 3);
        ggml_metal_encoder_set_buffer  (enc, bid_x,   4);
        ggml_metal_encoder_set_buffer  (enc, bid_ids, 5);
        ggml_metal_encoder_set_buffer  (enc, bid_dst, 6);
        ggml_metal_encoder_dispatch_threadgroups(enc, (d_out + 255) / 256, n_pairs, 1, 256, 1, 1);
    }

    return n_fuse;
}

int ggml_metal_op_mhc_pre(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);
    const ggml_tensor * x     = op->src[0];
    const ggml_tensor * z     = op->src[1];
    const ggml_tensor * base  = op->src[2];
    const ggml_tensor * scale = op->src[3];

    if (x->ne[2] <= 0) {
        return 1;
    }

    ggml_metal_kargs_mhc_pre args = {
        x->ne[0],
        x->ne[2],
        x->ne[1],
        z->ne[2],
        (uint64_t) z->nb[1],
        (uint64_t) z->nb[2],
        ggml_get_op_params_f32(op, 0),
        ggml_get_op_params_f32(op, 1),
        ggml_get_op_params_i32(op, 2),
        0,
    };

    auto pipeline = ggml_metal_library_get_pipeline_named(ctx->lib, "kernel_mhc_pre");
    ggml_metal_encoder_set_pipeline(ctx->enc, pipeline);
    ggml_metal_encoder_set_bytes   (ctx->enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(x),     1);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(z),     2);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(base),  3);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(scale), 4);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(op),    5);
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, (int) x->ne[2], 1, 1, 256, 1, 1);

    return 1;
}

int ggml_metal_op_mhc_post(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);
    const ggml_tensor * x = op->src[0];
    const ggml_tensor * a = op->src[1];
    const ggml_tensor * w = op->src[2];

    if (ggml_nelements(op) == 0) {
        return 1;
    }

    ggml_metal_kargs_mhc_post args = {
        x->ne[0],
        x->ne[1],
        x->ne[2],
        (uint64_t) a->nb[1],
    };

    auto pipeline = ggml_metal_library_get_pipeline_named(ctx->lib, "kernel_mhc_post");
    ggml_metal_encoder_set_pipeline(ctx->enc, pipeline);
    ggml_metal_encoder_set_bytes   (ctx->enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(x),  1);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(a),  2);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(w),  3);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(op), 4);
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, (int) ((x->ne[0] * x->ne[1] + 255) / 256), (int) x->ne[2], 1, 256, 1, 1);

    return 1;
}

int ggml_metal_op_dsa_idx_reduce(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);
    const ggml_tensor * s = op->src[0];
    const ggml_tensor * w = op->src[1];

    if (s->ne[0] <= 0 || s->ne[2] <= 0) {
        return 1;
    }

    ggml_metal_kargs_dsa_idx_reduce args = {
        (uint32_t) s->ne[0],
        (uint32_t) s->ne[1],
        (uint32_t) s->ne[2],
        ggml_get_op_params_f32(op, 0),
    };

    auto pipeline = ggml_metal_library_get_pipeline_named(ctx->lib, "kernel_dsa_idx_reduce");
    ggml_metal_encoder_set_pipeline(ctx->enc, pipeline);
    ggml_metal_encoder_set_bytes   (ctx->enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(s),  1);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(w),  2);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(op), 3);
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, (int) ((s->ne[0] + 255) / 256), (int) s->ne[2], 1, 256, 1, 1);

    return 1;
}

int ggml_metal_op_kda_step(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);
    const ggml_tensor * s    = op->src[0];
    const ggml_tensor * q    = op->src[1];
    const ggml_tensor * k    = op->src[2];
    const ggml_tensor * v    = op->src[3];
    const ggml_tensor * gk   = op->src[4];
    const ggml_tensor * beta = op->src[5];

    const uint32_t S_v      = (uint32_t) s->ne[0];
    const uint32_t S_k      = (uint32_t) s->ne[1];
    const uint32_t n_head   = (uint32_t) s->ne[2];
    const uint32_t n_head_k = (uint32_t) q->ne[1];
    const uint32_t n_tok    = (uint32_t) q->ne[2];
    const uint32_t n_seq    = (uint32_t) s->ne[3];
    if (n_head == 0 || n_head_k == 0 || n_tok == 0 || n_seq == 0) {
        return 1;
    }

    const bool     gated     = ggml_get_op_params_f32(op, 3) != 0.0f;
    const bool     scalar_g  = gk->ne[0] == 1;
    const uint32_t kda_flags = (uint32_t) ggml_get_op_params_i32(op, 4);
    const ggml_tensor * dt = gated ? op->src[6] : gk;
    const ggml_tensor * av = gated ? op->src[7] : gk;

    ggml_metal_kargs_kda_step args = {
        (uint64_t) q->nb[1],    (uint64_t) q->nb[2],    (uint64_t) q->nb[3],
        (uint64_t) k->nb[1],    (uint64_t) k->nb[2],    (uint64_t) k->nb[3],
        (uint64_t) v->nb[1],    (uint64_t) v->nb[2],    (uint64_t) v->nb[3],
        (uint64_t) gk->nb[1],   (uint64_t) gk->nb[2],   (uint64_t) gk->nb[3],
        (uint64_t) beta->nb[0], (uint64_t) beta->nb[2], (uint64_t) beta->nb[3],
        S_v, S_k, n_head, n_head_k, n_tok, n_seq,
        ggml_get_op_params_f32(op, 0),
        ggml_get_op_params_f32(op, 1),
        ggml_get_op_params_f32(op, 2),
        gated    ? 1u : 0u,
        scalar_g ? 1u : 0u,
        kda_flags,
        s->type == GGML_TYPE_F16 ? 1u : 0u,
    };

    const bool fast_128 = (S_v == 128 && S_k == 128);
    ggml_tensor * dst_state = op;
    int n_fuse = 1;
    if (ctx->use_fusion() && fast_128 && (n_tok == 1 || (kda_flags & 2u) != 0u) && idx + 1 < ctx->n_nodes()) {
        ggml_tensor * cand = ctx->node(idx + 1);
        const size_t out_bytes = (size_t) S_v * n_head * n_tok * n_seq * sizeof(float);
        const int64_t state_elems = (int64_t) S_v * S_k * n_head * n_seq;
        if (cand->op == GGML_OP_CPY && cand->src[0] && cand->src[1]) {
            const ggml_tensor * base_st = cand->src[0];
            size_t              st_offs = 0;
            for (int hop = 0; hop < 3 && base_st && base_st != op; ++hop) {
                st_offs += base_st->view_offs;
                base_st  = base_st->view_src;
            }
            if (base_st == op && st_offs == out_bytes &&
                ggml_is_contiguous(cand->src[0]) && ggml_nelements(cand->src[0]) == state_elems &&
                cand->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(cand->src[1]) &&
                ggml_nelements(cand->src[1]) == state_elems &&
                ctx->tensor_use_count(cand) == 0 &&
                ctx->tensor_use_count(cand->src[0]) == 1 &&
                (ggml_metal_tensors_same_addr(cand->src[1], s) || !ggml_metal_tensors_overlap(cand->src[1], s)) &&
                !ggml_metal_tensors_overlap(cand->src[1], op)) {
                if (!ggml_metal_op_concurrency_check(ctx, cand)) {
                    ggml_metal_op_concurrency_reset(ctx);
                }
                dst_state      = cand->src[1];
                args.l2_clamp |= 4u;
                n_fuse         = 2;
            }
        }
    }

    auto pipeline = ggml_metal_library_get_pipeline_named(ctx->lib, fast_128 ? "kernel_kda_step_s128" : "kernel_kda_step_gen");
    ggml_metal_encoder_set_pipeline(ctx->enc, pipeline);
    ggml_metal_encoder_set_bytes   (ctx->enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(s),    1);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(q),    2);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(k),    3);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(v),    4);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(gk),   5);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(beta), 6);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(dt),   7);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(av),   8);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(op),   9);
    if (fast_128) {
        ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(dst_state), 10);
    }

    if (fast_128) {
        ggml_metal_encoder_dispatch_threadgroups(ctx->enc, (int) (n_head * 4), (int) n_seq, 1, 32, 4, 1);
    } else {
        ggml_metal_encoder_dispatch_threadgroups(ctx->enc, (int) n_head, (int) n_seq, 1, 128, 1, 1);
    }
    if (n_fuse > 1 && ctx->mem_ranges) {
        ggml_mem_ranges_add_dst(ctx->mem_ranges, op);
    }
    return n_fuse;
}

int ggml_metal_op_kda_conv(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);
    const ggml_tensor * st = op->src[0];
    const uint32_t d_conv    = (uint32_t) op->src[4]->ne[0];
    const uint32_t d_inner   = (uint32_t) op->src[4]->ne[1];
    const uint32_t n_seqs    = (uint32_t) st->ne[1];
    if (d_inner == 0 || n_seqs == 0) {
        return 1;
    }
    const uint32_t n_t       = (uint32_t) (op->src[1]->ne[1] / n_seqs);
    const uint32_t n_snap    = (uint32_t) ggml_get_op_params_i32(op, 0);
    const uint32_t n_streams = (ggml_get_op_params_i32(op, 1) == 1) ? 1u : 3u;
    const uint32_t st_stride = (uint32_t) (st->nb[1] / sizeof(float));

    ggml_tensor * dst_state    = op;
    uint32_t      s_dst_stride = (uint32_t) st->ne[0];
    uint32_t      direct_s     = 0u;
    int           n_fuse       = 1;
    if (ctx->use_fusion() && n_snap == 0u && d_conv <= 8u && idx + 1 < ctx->n_nodes()) {
        ggml_tensor * cand = ctx->node(idx + 1);
        const size_t  out_bytes   = (size_t) n_streams * d_inner * n_t * n_seqs * sizeof(float);
        const int64_t n_r         = st->ne[0];
        const int64_t state_elems = n_r * (int64_t) n_seqs;
        if (cand->op == GGML_OP_CPY && cand->src[0] && cand->src[1]) {
            const ggml_tensor * base_st = cand->src[0];
            size_t              st_offs = 0;
            for (int hop = 0; hop < 3 && base_st && base_st != op; ++hop) {
                st_offs += base_st->view_offs;
                base_st  = base_st->view_src;
            }
            ggml_tensor * cd = cand->src[1];
            uint32_t cd_stride = 0u;
            bool     cd_shape_ok = false;
            if (cd->type == GGML_TYPE_F32 && cd->nb[0] == sizeof(float) && (cd->nb[1] % sizeof(float)) == 0 &&
                cd->ne[2] == 1 && cd->ne[3] == 1) {
                if (cd->ne[0] == n_r && cd->ne[1] == (int64_t) n_seqs) {
                    cd_stride   = (uint32_t) (cd->nb[1] / sizeof(float));
                    cd_shape_ok = true;
                } else if (ggml_is_contiguous(cd) && ggml_nelements(cd) == state_elems) {
                    cd_stride   = (uint32_t) n_r;
                    cd_shape_ok = true;
                }
            }
            bool cd_overlaps_src = false;
            for (int m = 1; m < 7; ++m) {
                if (op->src[m] && ggml_metal_tensors_overlap(cd, op->src[m])) {
                    cd_overlaps_src = true;
                    break;
                }
            }
            const bool exact_inplace = cd_shape_ok && ggml_metal_tensors_same_addr(cd, st) && (n_seqs == 1u || cd_stride == st_stride);
            if (base_st == op && st_offs == out_bytes &&
                ggml_is_contiguous(cand->src[0]) && ggml_nelements(cand->src[0]) == state_elems &&
                cd_shape_ok &&
                ctx->tensor_use_count(cand) == 0 &&
                ctx->tensor_use_count(cand->src[0]) == 1 &&
                (exact_inplace || !ggml_metal_tensors_overlap(cd, st)) &&
                !ggml_metal_tensors_overlap(cd, op) &&
                !cd_overlaps_src) {
                if (!ggml_metal_op_concurrency_check(ctx, cand)) {
                    ggml_metal_op_concurrency_reset(ctx);
                }
                dst_state    = cd;
                s_dst_stride = cd_stride;
                direct_s     = 1u;
                n_fuse       = 2;
            }
        }
    }

    ggml_metal_kargs_kda_conv args = { d_conv, d_inner, n_t, n_seqs, n_snap, n_streams, st_stride, s_dst_stride, direct_s };
    auto pipeline = ggml_metal_library_get_pipeline_named(ctx->lib, "kernel_kda_conv");
    ggml_metal_encoder_set_pipeline(ctx->enc, pipeline);
    ggml_metal_encoder_set_bytes   (ctx->enc, &args, sizeof(args), 0);
    for (int i = 0; i < 7; ++i) {
        ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(op->src[i]), i + 1);
    }
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(op),        8);
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(dst_state), 9);
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, (int) ((n_streams * d_inner + 127) / 128), (int) n_seqs, 1, 128, 1, 1);
    if (n_fuse > 1 && ctx->mem_ranges) {
        ggml_mem_ranges_add_dst(ctx->mem_ranges, op);
    }
    return n_fuse;
}

int ggml_metal_op_dsa_attn(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);
    const ggml_tensor * qa  = op->src[0];
    const ggml_tensor * ckv = op->src[1];
    const ggml_tensor * ix  = op->src[2];

    const uint32_t lora   = (uint32_t) qa->ne[0];
    const uint32_t n_head = (uint32_t) qa->ne[1];
    const uint32_t n_tok  = (uint32_t) qa->ne[2];
    const uint32_t width  = (uint32_t) ix->ne[0];
    const uint32_t n_cells = (uint32_t) ckv->ne[1];
    if (n_head == 0 || n_tok == 0) {
        return 1;
    }

    const uint32_t hg = 4;
    ggml_metal_kargs_dsa_attn args = {
        lora,
        n_head,
        n_tok,
        width,
        n_cells,
        hg,
        (uint64_t) qa->nb[1],
        (uint64_t) qa->nb[2],
        (uint64_t) ckv->nb[1],
        (uint64_t) ix->nb[1],
        (uint64_t) op->nb[1],
        (uint64_t) op->nb[2],
        ggml_get_op_params_f32(op, 0),
        0,
    };

    const char * kname = (ckv->type == GGML_TYPE_F16) ? "kernel_dsa_attn_f16" : "kernel_dsa_attn_f32";
    auto pipeline = ggml_metal_library_get_pipeline_named(ctx->lib, kname);
    ggml_metal_encoder_set_pipeline(ctx->enc, pipeline);
    ggml_metal_encoder_set_bytes   (ctx->enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(qa),  1);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(ckv), 2);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(ix),  3);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(op),  4);
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, (int) ((n_head + hg - 1) / hg), (int) n_tok, 1, 256, 1, 1);

    return 1;
}

int ggml_metal_op_dsv4_actq(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);
    const ggml_tensor * a = op->src[0];

    const int32_t mode  = ggml_get_op_params_i32(op, 0);
    const int32_t block = ggml_get_op_params_i32(op, 1);
    const bool    round = ggml_get_op_params_i32(op, 2) != 0;
    const bool    fp8   = (mode == GGML_DSV4_ACTQ_FP8_E4M3);

    const int64_t nrows = ggml_nrows(a);
    const int64_t nblk  = a->ne[0] / block;
    if (nrows <= 0 || nblk <= 0) {
        return 1;
    }

    const float floor_a = fp8 ? 1e-4f : 6.0f * 0x1p-126f;
    uint32_t floor_bits = 0;
    memcpy(&floor_bits, &floor_a, sizeof(float));

    ggml_metal_kargs_dsv4_actq args = {
        a->ne[0],
        a->ne[1],
        a->ne[2],
        nrows,
        (uint64_t) a->nb[1],
        (uint64_t) a->nb[2],
        (uint64_t) a->nb[3],
        block,
        fp8 ? 1 : 0,
        (round || !fp8) ? 1 : 0,
        floor_bits,
        fp8 ? 448.0f : 6.0f,
        fp8 ? (float) (1.0 / 448.0) : (float) (1.0 / 6.0),
    };

    auto pipeline = ggml_metal_library_get_pipeline_named(ctx->lib, "kernel_dsv4_actq");
    ggml_metal_encoder_set_pipeline(ctx->enc, pipeline);
    ggml_metal_encoder_set_bytes   (ctx->enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(a),  1);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(op), 2);
    // 4 simdgroups (128 threads) per TG, 1 simdgroup per (row, block)
    const int64_t n_sg = nrows * nblk;
    const int64_t n_tg = (n_sg + 3) / 4;
    const int64_t gx   = n_tg <= 65535 ? n_tg : 65535;
    const int64_t gy   = (n_tg + gx - 1) / gx;
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, (int) gx, (int) gy, 1, 32, 4, 1);

    return 1;
}

int ggml_metal_op_dsv4_moe_wsum(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);
    const ggml_tensor * x = op->src[0];
    const ggml_tensor * w = op->src[1];

    const int64_t ne = x->ne[0], n_used = x->ne[1], n_tok = x->ne[2];
    if (ne <= 0 || n_tok <= 0) {
        return 1;
    }

    ggml_metal_kargs_dsv4_moe_wsum args = {
        ne, n_used, n_tok,
    };

    auto pipeline = ggml_metal_library_get_pipeline_named(ctx->lib, "kernel_dsv4_moe_wsum");
    ggml_metal_encoder_set_pipeline(ctx->enc, pipeline);
    ggml_metal_encoder_set_bytes   (ctx->enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(x),  1);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(w),  2);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(op), 3);
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, (int) ((ne + 255) / 256), (int) n_tok, 1, 256, 1, 1);

    return 1;
}

int ggml_metal_op_dsv4_idx_score(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);
    const ggml_tensor * k  = op->src[0];
    const ggml_tensor * q  = op->src[1];
    const ggml_tensor * w  = op->src[2];
    const ggml_tensor * m  = op->src[3];
    const ggml_tensor * sl = op->src[4];

    const int64_t dh = k->ne[0], n_vis = k->ne[1], nh = q->ne[1], Tq = q->ne[2], T = Tq * q->ne[3];
    if (T <= 0 || n_vis <= 0) {
        return 1;
    }

    ggml_metal_kargs_dsv4_idx_score args = {
        dh, n_vis, nh, Tq,
        (uint64_t) k->nb[1],
        (uint64_t) k->nb[2],
        sl ? 1 : 0,
        0,
    };

    const ggml_metal_buffer_id bid_k  = ggml_metal_get_buffer_id(k);
    const ggml_metal_buffer_id bid_q  = ggml_metal_get_buffer_id(q);
    const ggml_metal_buffer_id bid_w  = ggml_metal_get_buffer_id(w);
    const ggml_metal_buffer_id bid_m  = ggml_metal_get_buffer_id(m);
    const ggml_metal_buffer_id bid_sl = sl ? ggml_metal_get_buffer_id(sl) : bid_k;
    const ggml_metal_buffer_id bid_d  = ggml_metal_get_buffer_id(op);

    auto pipeline = ggml_metal_library_get_pipeline_named(ctx->lib, "kernel_dsv4_idx_score");
    ggml_metal_encoder_set_pipeline(ctx->enc, pipeline);
    ggml_metal_encoder_set_bytes   (ctx->enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (ctx->enc, bid_k,  1);
    ggml_metal_encoder_set_buffer  (ctx->enc, bid_q,  2);
    ggml_metal_encoder_set_buffer  (ctx->enc, bid_w,  3);
    ggml_metal_encoder_set_buffer  (ctx->enc, bid_m,  4);
    ggml_metal_encoder_set_buffer  (ctx->enc, bid_sl, 5);
    ggml_metal_encoder_set_buffer  (ctx->enc, bid_d,  6);
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, (int) T, (int) ((n_vis + 63) / 64), 1, 256, 1, 1);

    return 1;
}

int ggml_metal_op_dsv4_topk(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);
    const ggml_tensor * a = op->src[0];

    const int64_t n = a->ne[0], rows = a->ne[1];
    const int32_t k = (int32_t) op->ne[0];
    if (rows <= 0) {
        return 1;
    }

    int32_t idx_bits = 1;
    while (((int64_t) 1 << idx_bits) < n) {
        ++idx_bits;
    }

    ggml_metal_kargs_dsv4_topk args = {
        n,
        (uint64_t) a->nb[1],
        k,
        idx_bits,
    };

    auto pipeline = ggml_metal_library_get_pipeline_named(ctx->lib, "kernel_dsv4_topk");
    ggml_metal_encoder_set_pipeline(ctx->enc, pipeline);
    ggml_metal_encoder_set_bytes   (ctx->enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(a),  1);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(op), 2);
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, (int) rows, 1, 1, 256, 1, 1);

    return 1;
}

int ggml_metal_op_tucker_contract(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    int32_t op_p[2] = { 0, 0 };
    memcpy(op_p, op->op_params, sizeof(op_p));
    const int32_t mode    = op_p[0];
    const int32_t r_out   = (int32_t) op->ne[0];
    const int32_t n_used  = (int32_t) op->ne[1];
    const int32_t n_tok   = (int32_t) op->ne[2];
    const int32_t n_pairs = n_used * n_tok;
    if (r_out <= 0 || n_pairs <= 0) {
        return 1;
    }

    if (mode == 0) {
        const ggml_tensor * core  = op->src[0];
        const ggml_tensor * z_in  = op->src[1];
        const ggml_tensor * ids   = op->src[2];
        const ggml_tensor * u_e   = op->src[3];
        const ggml_tensor * scale = op->src[4];
        const int32_t r_in     = (int32_t) core->ne[0];
        const int32_t r_e      = (int32_t) core->ne[2];
        const int32_t n_expert = u_e ? (int32_t) u_e->ne[1] : r_e;
        const int32_t n_x      = (int32_t) z_in->ne[1];
        const int32_t ckind    = (core->type == GGML_TYPE_F16) ? 0 : ((core->type == GGML_TYPE_F32) ? 1 : 2);
        const int32_t flags    = (u_e ? 1 : 0) |
                                 ((u_e && u_e->type == GGML_TYPE_F16) ? 2 : 0) |
                                 (scale ? 4 : 0) |
                                 ((scale && scale->type == GGML_TYPE_F16) ? 8 : 0);

        ggml_metal_kargs_tucker_contract args = {
            r_in, r_out, r_e, n_expert, n_used, n_x, ckind, flags,
            (uint64_t) core->nb[1], (uint64_t) core->nb[2],
            (uint64_t) z_in->nb[1], (uint64_t) z_in->nb[2],
            (uint64_t) ids->nb[0],  (uint64_t) ids->nb[1],
            u_e ? (uint64_t) u_e->nb[1] : 0,
            (uint64_t) op->nb[1],   (uint64_t) op->nb[2],
        };

        auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_tucker_core_direct");
        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(core),              1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(z_in),              2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(ids),               3);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(u_e ? u_e : ids),   4);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(scale ? scale : ids), 5);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),                6);
        ggml_metal_encoder_dispatch_threadgroups(enc, (r_out + 3) / 4, n_pairs, 1, 32, 4, 1);
    } else {
        const ggml_tensor * all_c = op->src[0];
        const ggml_tensor * u_e   = op->src[1];
        const ggml_tensor * ids   = op->src[2];
        const ggml_tensor * scale = op->src[3];
        const int32_t r_e      = (int32_t) u_e->ne[0];
        const int32_t n_expert = (int32_t) u_e->ne[1];
        const int32_t n_x      = (int32_t) all_c->ne[1];
        const int32_t flags    = 1 |
                                 ((u_e->type == GGML_TYPE_F16) ? 2 : 0) |
                                 (scale ? 4 : 0) |
                                 ((scale && scale->type == GGML_TYPE_F16) ? 8 : 0);

        ggml_metal_kargs_tucker_contract args = {
            0, r_out, r_e, n_expert, n_used, n_x, 0, flags,
            (uint64_t) all_c->nb[1], (uint64_t) all_c->nb[2],
            0, 0,
            (uint64_t) ids->nb[0], (uint64_t) ids->nb[1],
            (uint64_t) u_e->nb[1],
            (uint64_t) op->nb[1],  (uint64_t) op->nb[2],
        };

        auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_tucker_mode3_reduce");
        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(all_c),             1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(u_e),               2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(ids),               3);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(scale ? scale : ids), 4);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),                5);
        ggml_metal_encoder_dispatch_threadgroups(enc, (r_out + 255) / 256, n_pairs, 1, 256, 1, 1);
    }
    return 1;
}


// ============================================================================
// Metal 4 Direct Launchers:
//   1. ggml_metal_fattn_tq_qjl_decode  (FA-TurboQuant-QJL + DuoAttention)
//   2. ggml_metal_moe_megakernel_decode (Single-Pass MoE-Block Megakernel)
// ============================================================================

static ggml_metal_cmd_buf_t ggml_metal_cmd_buf_create_direct(ggml_metal_device_t dev) {
#ifdef __APPLE__
    id queue = (id) ggml_metal_device_get_queue(dev);
    if (!queue) {
        return nullptr;
    }
    typedef id (*msg_fn_t)(id, SEL);
    return (ggml_metal_cmd_buf_t) ((msg_fn_t) objc_msgSend)(queue, sel_registerName("commandBuffer"));
#else
    GGML_UNUSED(dev);
    return nullptr;
#endif
}

static bool ggml_metal_cmd_buf_commit_and_wait_direct(ggml_metal_cmd_buf_t cmd_buf) {
#ifdef __APPLE__
    if (!cmd_buf) {
        return false;
    }
    typedef void (*msg_void_fn_t)(id, SEL);
    typedef unsigned long (*msg_ulong_fn_t)(id, SEL);
    typedef id (*msg_id_fn_t)(id, SEL);
    ((msg_void_fn_t) objc_msgSend)((id) cmd_buf, sel_registerName("commit"));
    ((msg_void_fn_t) objc_msgSend)((id) cmd_buf, sel_registerName("waitUntilCompleted"));
    // MTLCommandBufferStatusCompleted == 4
    const unsigned long status = ((msg_ulong_fn_t) objc_msgSend)((id) cmd_buf, sel_registerName("status"));
    const id err = ((msg_id_fn_t) objc_msgSend)((id) cmd_buf, sel_registerName("error"));
    return (status == 4UL && err == nullptr);
#else
    GGML_UNUSED(cmd_buf);
    return false;
#endif
}

bool ggml_metal_fattn_tq_qjl_decode(
        ggml_metal_device_t                   dev,
        const ggml_metal_kargs_fattn_tq_qjl * args,
        const ggml_tensor                   * q,
        const ggml_tensor                   * k_packed,
        const ggml_tensor                   * v_packed,
        const ggml_tensor                   * duo_is_retrieval,
        ggml_tensor                         * dst) {
    if (!args || !q || !k_packed || !v_packed || !dst) {
        return false;
    }
    if (args->head_dim < 8 || args->head_dim > 256 || (args->head_dim & (args->head_dim - 1)) != 0) {
        return false;
    }
    if (args->n_heads_q <= 0 || args->n_heads_kv <= 0 || (args->n_heads_q % args->n_heads_kv) != 0) {
        return false;
    }
    if ((args->k_bits != 2 && args->k_bits != 3) || (args->v_bits != 2 && args->v_bits != 3)) {
        return false;
    }
    if (q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        q->ne[0] != args->head_dim || q->ne[1] < args->n_heads_q ||
        dst->ne[0] != args->head_dim || dst->ne[1] < args->n_heads_q ||
        !ggml_is_contiguous(k_packed) || !ggml_is_contiguous(v_packed) ||
        (duo_is_retrieval != nullptr && !ggml_is_contiguous(duo_is_retrieval))) {
        return false;
    }
    if (!dev) {
        static ggml_metal_device_t default_dev = ggml_metal_device_get(0, 1);
        dev = default_dev;
    }
    if (!dev) {
        return false;
    }
    ggml_metal_library_t lib = ggml_metal_device_get_library(dev);
    if (!lib) {
        return false;
    }

    auto pipeline = ggml_metal_library_get_pipeline_named(lib, "kernel_fattn_tq_qjl_f32");
    if (!pipeline.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) < 128) {
        return false;
    }

    const ggml_metal_buffer_id bid_q   = ggml_metal_get_buffer_id(q);
    const ggml_metal_buffer_id bid_k   = ggml_metal_get_buffer_id(k_packed);
    const ggml_metal_buffer_id bid_v   = ggml_metal_get_buffer_id(v_packed);
    const ggml_metal_buffer_id bid_duo = duo_is_retrieval ? ggml_metal_get_buffer_id(duo_is_retrieval) : bid_k;
    const ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(dst);
    if (!bid_q.metal || !bid_k.metal || !bid_v.metal || !bid_duo.metal || !bid_dst.metal) {
        return false;
    }

#ifdef __APPLE__
    void * pool = objc_autoreleasePoolPush();
#endif
    ggml_metal_cmd_buf_t cmd_buf = ggml_metal_cmd_buf_create_direct(dev);
    if (!cmd_buf) {
#ifdef __APPLE__
        objc_autoreleasePoolPop(pool);
#endif
        return false;
    }

    ggml_metal_encoder_t enc = ggml_metal_encoder_init(cmd_buf, false);
    ggml_metal_kargs_fattn_tq_qjl kargs = *args;
    kargs.duo_has_mask = (args->duo_has_mask != 0 && duo_is_retrieval != nullptr) ? 1 : 0;

    // Threadgroup SRAM: q_rot[256] + q_jl[256] + 4*(acc_u[256] + acc_s[256]) + ml[16] = 10304B -> 12288B
    constexpr size_t smem_bytes = 12288u;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &kargs, sizeof(kargs), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_q,   1);
    ggml_metal_encoder_set_buffer  (enc, bid_k,   2);
    ggml_metal_encoder_set_buffer  (enc, bid_v,   3);
    ggml_metal_encoder_set_buffer  (enc, bid_duo, 4);
    ggml_metal_encoder_set_buffer  (enc, bid_dst, 5);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem_bytes, 0);
    ggml_metal_encoder_dispatch_threadgroups(enc, args->n_heads_q, 1, 1, 32, 4, 1);

    ggml_metal_encoder_end_encoding(enc);
    ggml_metal_encoder_free(enc);
    const bool ok = ggml_metal_cmd_buf_commit_and_wait_direct(cmd_buf);
#ifdef __APPLE__
    objc_autoreleasePoolPop(pool);
#endif
    return ok;
}

bool ggml_metal_moe_megakernel_decode(
        ggml_metal_device_t                     dev,
        const ggml_metal_kargs_moe_megakernel * args,
        const ggml_tensor                     * x,
        const ggml_tensor                     * w_norm,
        const ggml_tensor                     * w_router,
        const ggml_tensor                     * router_bias,
        const ggml_tensor                     * w_gate,
        const ggml_tensor                     * w_up,
        const ggml_tensor                     * w_down,
        const ggml_tensor                     * residual,
        ggml_tensor                           * dst,
        ggml_tensor                           * out_ids,
        ggml_tensor                           * out_weights) {
    const char * dis = std::getenv("LLAMA_MOE_MEGAKERNEL_DISABLE");
    if (dis != nullptr && dis[0] != '\0' &&
        std::strcmp(dis, "0") != 0 && std::strcmp(dis, "false") != 0 && std::strcmp(dis, "off") != 0) {
        return false;
    }
    if (!args || !x || !w_router || !w_gate || !w_up || !w_down || !dst) {
        return false;
    }
    if (w_gate->type != w_up->type || w_gate->type != w_down->type ||
        (w_gate->type != GGML_TYPE_Q4_K && w_gate->type != GGML_TYPE_Q8_0)) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (w_router->type != GGML_TYPE_F32 && w_router->type != GGML_TYPE_F16) {
        return false;
    }
    if (w_norm != nullptr && w_norm->type != GGML_TYPE_F32 && w_norm->type != GGML_TYPE_F16) {
        return false;
    }
    if (router_bias != nullptr && router_bias->type != GGML_TYPE_F32) {
        return false;
    }
    if (residual != nullptr && residual->type != GGML_TYPE_F32) {
        return false;
    }
    if (out_ids != nullptr && out_ids->type != GGML_TYPE_I32) {
        return false;
    }
    if (out_weights != nullptr && out_weights->type != GGML_TYPE_F32) {
        return false;
    }
    if (args->d_in <= 0 || args->d_in > 4096 || args->n_ff <= 0 || args->n_ff > 1024 ||
        args->d_out <= 0 || args->d_out > 4096 || args->n_expert <= 0 || args->n_expert > 512 ||
        args->n_used < 1 || args->n_used > 16 || args->n_used > args->n_expert) {
        return false;
    }
    const int64_t qk = ggml_blck_size(w_gate->type);
    if ((args->d_in % qk) != 0 || (args->n_ff % qk) != 0) {
        return false;
    }
    if (x->ne[0] != args->d_in || x->ne[1] != 1 || x->ne[2] != 1 || x->ne[3] != 1 ||
        dst->ne[0] != args->d_out || dst->ne[1] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1 ||
        w_gate->ne[0] != args->d_in || w_gate->ne[1] != args->n_ff || w_gate->ne[2] != args->n_expert || w_gate->ne[3] != 1 ||
        !ggml_are_same_shape(w_gate, w_up) ||
        w_down->ne[0] != args->n_ff || w_down->ne[1] != args->d_out || w_down->ne[2] != args->n_expert || w_down->ne[3] != 1 ||
        w_router->ne[0] != args->d_in || w_router->ne[1] != args->n_expert || w_router->ne[2] != 1 || w_router->ne[3] != 1) {
        return false;
    }
    if ((args->has_norm != 0 && w_norm == nullptr) ||
        (args->has_router_bias != 0 && router_bias == nullptr) ||
        (args->has_residual != 0 && residual == nullptr) ||
        (args->has_out_route != 0 && out_ids == nullptr && out_weights == nullptr)) {
        return false;
    }
    if (w_norm != nullptr && (w_norm->ne[0] != args->d_in || w_norm->ne[1] != 1 || w_norm->ne[2] != 1 || w_norm->ne[3] != 1)) {
        return false;
    }
    if (router_bias != nullptr && (router_bias->ne[0] != args->n_expert || router_bias->ne[1] != 1)) {
        return false;
    }
    if (residual != nullptr && (residual->ne[0] != args->d_out || residual->ne[1] != 1 || residual->ne[2] != 1 || residual->ne[3] != 1)) {
        return false;
    }
    if (out_ids != nullptr && ggml_nelements(out_ids) < args->n_used) {
        return false;
    }
    if (out_weights != nullptr && ggml_nelements(out_weights) < args->n_used) {
        return false;
    }
    const size_t tsz = ggml_type_size(w_gate->type);
    if (w_gate->nb[0] != tsz || w_up->nb[0] != tsz || w_down->nb[0] != tsz ||
        w_router->nb[0] != ggml_type_size(w_router->type) ||
        !ggml_is_contiguous(x) || !ggml_is_contiguous(dst) ||
        (w_norm != nullptr && !ggml_is_contiguous(w_norm)) ||
        (router_bias != nullptr && !ggml_is_contiguous(router_bias)) ||
        (residual != nullptr && !ggml_is_contiguous(residual)) ||
        (out_ids != nullptr && !ggml_is_contiguous(out_ids)) ||
        (out_weights != nullptr && !ggml_is_contiguous(out_weights))) {
        return false;
    }
    if (!dev) {
        static ggml_metal_device_t default_dev = ggml_metal_device_get(0, 1);
        dev = default_dev;
    }
    if (!dev) {
        return false;
    }
    ggml_metal_library_t lib = ggml_metal_device_get_library(dev);
    if (!lib) {
        return false;
    }

    const char * kname = (w_gate->type == GGML_TYPE_Q4_K)
        ? "kernel_moe_megakernel_q4_K_f32"
        : "kernel_moe_megakernel_q8_0_f32";
    auto pipeline = ggml_metal_library_get_pipeline_named(lib, kname);
    if (!pipeline.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) < 512) {
        return false;
    }

    const ggml_metal_buffer_id bid_x     = ggml_metal_get_buffer_id(x);
    const ggml_metal_buffer_id bid_norm  = w_norm ? ggml_metal_get_buffer_id(w_norm) : bid_x;
    const ggml_metal_buffer_id bid_rtr   = ggml_metal_get_buffer_id(w_router);
    const ggml_metal_buffer_id bid_rbias = router_bias ? ggml_metal_get_buffer_id(router_bias) : bid_x;
    const ggml_metal_buffer_id bid_gate  = ggml_metal_get_buffer_id(w_gate);
    const ggml_metal_buffer_id bid_up    = ggml_metal_get_buffer_id(w_up);
    const ggml_metal_buffer_id bid_down  = ggml_metal_get_buffer_id(w_down);
    const ggml_metal_buffer_id bid_res   = residual ? ggml_metal_get_buffer_id(residual) : bid_x;
    const ggml_metal_buffer_id bid_dst   = ggml_metal_get_buffer_id(dst);
    const ggml_metal_buffer_id bid_oids  = out_ids ? ggml_metal_get_buffer_id(out_ids) : bid_dst;
    const ggml_metal_buffer_id bid_owts  = out_weights ? ggml_metal_get_buffer_id(out_weights) : bid_dst;
    if (!bid_x.metal || !bid_norm.metal || !bid_rtr.metal || !bid_rbias.metal ||
        !bid_gate.metal || !bid_up.metal || !bid_down.metal || !bid_res.metal ||
        !bid_dst.metal || !bid_oids.metal || !bid_owts.metal) {
        return false;
    }

#ifdef __APPLE__
    void * pool = objc_autoreleasePoolPush();
#endif
    ggml_metal_cmd_buf_t cmd_buf = ggml_metal_cmd_buf_create_direct(dev);
    if (!cmd_buf) {
#ifdef __APPLE__
        objc_autoreleasePoolPop(pool);
#endif
        return false;
    }

    ggml_metal_encoder_t enc = ggml_metal_encoder_init(cmd_buf, false);
    ggml_metal_kargs_moe_megakernel kargs = *args;
    kargs.has_norm        = (args->has_norm != 0 && w_norm != nullptr) ? 1 : 0;
    kargs.has_router_bias = (args->has_router_bias != 0 && router_bias != nullptr) ? 1 : 0;
    kargs.has_residual    = (args->has_residual != 0 && residual != nullptr) ? 1 : 0;
    kargs.has_out_route   = (args->has_out_route != 0)
        ? (((out_ids != nullptr) ? 1 : 0) | ((out_weights != nullptr) ? 2 : 0))
        : 0;

    // Threadgroup SRAM layout:
    //   x_norm[4096] (16384B) + h_u[1024] (4096B) + logits[512] (2048B) +
    //   ids[16] (64B) + w[16] (64B) + red[32] (128B) = 22784B -> 24576B
    constexpr size_t smem_bytes = 24576u;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &kargs, sizeof(kargs), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_x,     1);
    ggml_metal_encoder_set_buffer  (enc, bid_norm,  2);
    ggml_metal_encoder_set_buffer  (enc, bid_rtr,   3);
    ggml_metal_encoder_set_buffer  (enc, bid_rbias, 4);
    ggml_metal_encoder_set_buffer  (enc, bid_gate,  5);
    ggml_metal_encoder_set_buffer  (enc, bid_up,    6);
    ggml_metal_encoder_set_buffer  (enc, bid_down,  7);
    ggml_metal_encoder_set_buffer  (enc, bid_res,   8);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,   9);
    ggml_metal_encoder_set_buffer  (enc, bid_oids,  10);
    ggml_metal_encoder_set_buffer  (enc, bid_owts,  11);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem_bytes, 0);
    ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, 32, 16, 1);

    ggml_metal_encoder_end_encoding(enc);
    ggml_metal_encoder_free(enc);
    const bool ok = ggml_metal_cmd_buf_commit_and_wait_direct(cmd_buf);
#ifdef __APPLE__
    objc_autoreleasePoolPop(pool);
#endif
    return ok;
}
