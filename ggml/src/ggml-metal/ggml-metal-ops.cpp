#include "ggml-metal-ops.h"

#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include "ggml-metal-impl.h"
#include "ggml-metal-common.h"
#include "ggml-metal-device.h"

#include <cassert>
#include <algorithm>
#include <limits>
#include <cmath>

static ggml_metal_buffer_id ggml_metal_get_buffer_id(const ggml_tensor * t) {
    if (!t) {
        return { nullptr, 0 };
    }

    ggml_backend_buffer_t buffer = t->view_src ? t->view_src->buffer : t->buffer;

    ggml_metal_buffer_t ctx = (ggml_metal_buffer_t) buffer->context;

    return ggml_metal_buffer_get_id(ctx, t);
}

struct ggml_metal_op {
    ggml_metal_op(
        ggml_metal_device_t dev,
        ggml_metal_cmd_buf_t cmd_buf,
        ggml_cgraph * gf,
        int  idx_start,
        int  idx_end,
        bool use_fusion,
        bool use_concurrency,
        bool use_capture,
        int  debug_graph,
        int  debug_fusion) {
        this->dev             = dev;
        this->lib             = ggml_metal_device_get_library(dev);
        this->enc             = ggml_metal_encoder_init(cmd_buf, use_concurrency);
        this->mem_ranges      = ggml_mem_ranges_init(debug_graph);
        this->idx_start       = idx_start;
        this->idx_end         = idx_end;
        this->use_fusion      = use_fusion;
        this->use_concurrency = use_concurrency;
        this->use_capture     = use_capture;
        this->debug_graph     = debug_graph;
        this->debug_fusion    = debug_fusion;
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

    bool can_fuse(int i0, const ggml_op * ops, int n_ops) const {
        assert(use_fusion);
        assert(i0 >= 0 && i0 < n_nodes());

        if (i0 + n_ops > n_nodes()) {
            return false;
        }

        return ggml_can_fuse_ext(gf, idxs.data() + i0, ops, n_ops);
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
        if (!use_fusion || i0 + 3 > n_nodes()) {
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
            (glu->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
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

    ggml_metal_device_t  dev;
    ggml_metal_library_t lib;
    ggml_metal_encoder_t enc;
    ggml_mem_ranges_t    mem_ranges;

    bool use_fusion;
    bool use_concurrency;
    bool use_capture;

    int debug_graph;
    int debug_fusion;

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
        int idx_start,
        int idx_end,
        bool use_fusion,
        bool use_concurrency,
        bool use_capture,
        int debug_graph,
        int debug_fusion) {
    ggml_metal_op_t res = new ggml_metal_op(
        dev,
        cmd_buf,
        gf,
        idx_start,
        idx_end,
        use_fusion,
        use_concurrency,
        use_capture,
        debug_graph,
        debug_fusion);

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
        const bool is_concurrent = ggml_metal_op_concurrency_check(ctx, node);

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
                GGML_LOG_DEBUG("%s: node  - %4s [%5lld, %5lld, %5lld, %5lld] [%5lld, %5lld, %5lld, %5lld], 1, %s\n", __func__, ggml_type_name(node->type), ne0, ne1, ne2, ne3, nb0, nb1, nb2, nb3,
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
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                n_fuse = ggml_metal_op_conv_transpose_1d(ctx, idx);
            } break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            {
                n_fuse = ggml_metal_op_conv_transpose_2d(ctx, idx);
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
            if (i == n_fuse - 1) {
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

int ggml_metal_op_concat(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t dim = ((const int32_t *) op->op_params)[0];

    ggml_metal_kargs_concat args = {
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
        /*.dim  =*/ dim,
    };

    auto pipeline = ggml_metal_library_get_pipeline_base(lib, GGML_OP_CONCAT);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    const int nth = std::min(1024, ne0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne1, ne2, ne3, nth, 1, 1);

    return 1;
}

int ggml_metal_op_repeat(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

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

    GGML_ASSERT(ggml_is_contiguous(op->src[0]));
    GGML_ASSERT(ggml_is_contiguous(op->src[1]));

    const size_t pnb1 = ((const int32_t *) op->op_params)[0];
    const size_t pnb2 = ((const int32_t *) op->op_params)[1];
    const size_t pnb3 = ((const int32_t *) op->op_params)[2];
    const size_t offs = ((const int32_t *) op->op_params)[3];

    const bool inplace = (bool) ((const int32_t *) op->op_params)[4];

    if (!inplace) {
        // run a separete kernel to cpy src->dst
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
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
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
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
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

    const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne00);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne11, ne12, ne13, nth, 1, 1);

    return 1;
}

int ggml_metal_op_unary(ggml_metal_op_t ctx, int idx) {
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

        ggml_metal_encoder_dispatch_threadgroups(enc, n, 1, 1, 1, 1, 1);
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

    const int32_t nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne00/2);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    if (op->src[1]) {
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    } else {
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 2);
    }
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, nrows, 1, 1, nth, 1, 1);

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

    ggml_metal_encoder_set_threadgroup_memory_size(enc, nsg * sizeof(float), 0);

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

    auto pipeline = ggml_metal_library_get_pipeline_set_rows(lib, op->src[1]->type, op->type);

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

int ggml_metal_op_soft_max(ggml_metal_op_t ctx, int idx) {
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
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    float scale;
    float max_bias;

    memcpy(&scale,    ((const int32_t *) op->op_params) + 0, sizeof(scale));
    memcpy(&max_bias, ((const int32_t *) op->op_params) + 1, sizeof(max_bias));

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

    ggml_metal_kargs_ssm_conv args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.ne10 =*/ ne10,
        /*.ne11 =*/ ne11,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
    };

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

        auto pipeline = ggml_metal_library_get_pipeline_ssm_conv_batched(lib, op, BATCH_SIZE);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op),         3);

        // Dispatch: ne01 rows, ceil(ne1/BATCH_SIZE) token batches, ne02 sequences
        // Each threadgroup has BATCH_SIZE threads, each handling one token
        const int n_token_batches = (ne1 + BATCH_SIZE - 1) / BATCH_SIZE;
        ggml_metal_encoder_dispatch_threadgroups(enc, ne01, n_token_batches, ne02, BATCH_SIZE, 1, 1);
    } else {
        auto pipeline = ggml_metal_library_get_pipeline_ssm_conv(lib, op);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op),         3);

        ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne1, ne02, 1, 1, 1);
    }

    return 1;
}

int ggml_metal_op_ssm_scan(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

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

    ggml_metal_kargs_ssm_scan args = {
        /*.d_state      =*/ d_state,
        /*.d_inner      =*/ d_inner,
        /*.n_head       =*/ n_head,
        /*.n_group      =*/ n_group,
        /*.n_seq_tokens =*/ n_seq_tokens,
        /*.n_seqs       =*/ n_seqs,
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

    auto pipeline = ggml_metal_library_get_pipeline_ssm_scan(lib, op);

    GGML_ASSERT(d_state <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    const size_t smem = pipeline.smem;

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

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, d_inner, n_head, n_seqs, d_state, 1, 1);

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

int ggml_metal_op_cpy(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline = ggml_metal_library_get_pipeline_cpy(lib, op->src[0]->type, op->type);

    GGML_ASSERT(ne00 % ggml_blck_size(op->src[0]->type) == 0);

    int64_t nk0 = ne00;
    if (ggml_is_quantized(op->src[0]->type)) {
        nk0 = ne00/16;
    } else if (ggml_is_quantized(op->type)) {
        nk0 = ne00/ggml_blck_size(op->type);
    }

    int nth = std::min<int>(nk0, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    // when rows are small, we can batch them together in a single threadgroup
    int nrptg = 1;

    // TODO: relax this constraint in the future
    if (ggml_blck_size(op->src[0]->type) == 1 && ggml_blck_size(op->type) == 1) {
        if (nth > nk0) {
            nrptg = (nth + nk0 - 1)/nk0;
            nth   = nk0;

            if (nrptg*nth > ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
                nrptg--;
            }
        }
    }

    nth = std::min<int>(nth, nk0);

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

    const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), (int) np);
    const int ntg = (np + nth - 1) / nth;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args_pool_1d, sizeof(args_pool_1d),  0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ntg, 1, 1, nth, 1, 1);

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

bool ggml_metal_op_mul_mat_use_f16_cast(const struct ggml_tensor * op) {
    if (!op || op->op != GGML_OP_MUL_MAT || !op->src[0] || !op->src[1]) {
        return false;
    }
    if (ggml_mul_mat_get_exact(op)) {
        return false;
    }
    if (op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
        (enum ggml_prec) ggml_get_op_params_i32(op, 0) != GGML_PREC_DEFAULT) {
        return false;
    }
    if (op->src[1]->type != GGML_TYPE_F32) {
        return false;
    }
    if (op->src[0]->type == GGML_TYPE_BF16) {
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

int ggml_metal_op_mul_mat(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx->dev);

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
    const int ne11_mm_min = 8;

    const bool is_exact = ggml_mul_mat_get_exact(op);
    const bool is_prec_f32 =
        op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
        (enum ggml_prec) ggml_get_op_params_i32(op, 0) != GGML_PREC_DEFAULT;

    // first try to use small-batch mat-mv kernels
    // these should be efficient for BS [2, ~8]
    if (!is_exact && op->src[1]->type == GGML_TYPE_F32 && (ne00%128 == 0) &&
        (
         (
          (
           op->src[0]->type == GGML_TYPE_F32  || // TODO: helper function
           op->src[0]->type == GGML_TYPE_F16  ||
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

        // note: not sure how optimal are those across all different hardware. there might be someting cleverer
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

        auto pipeline = ggml_metal_library_get_pipeline_mul_mv_ext(lib, op->src[0]->type, op->src[1]->type, nsg, nxpsg, r1ptg);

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
        !is_exact &&
        !is_prec_f32 &&
        !ggml_is_transposed(op->src[0]) &&
        !ggml_is_transposed(op->src[1]) &&
        // for now the matrix-matrix multiplication kernel only works on A14+/M1+ SoCs
        // AMD GPU and older A-chips will reuse matrix-vector multiplication kernel
        props_dev->has_simdgroup_mm && ne00 >= 64 && ne11 > ne11_mm_min) {
        //GGML_LOG_INFO("matrix: ne00 = %6d, ne01 = %6d, ne02 = %6d, ne11 = %6d, ne12 = %6d\n", ne00, ne01, ne02, ne11, ne12);

        // some Metal matrix data types require aligned pointers
        // ref: https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf (Table 2.5)
        //switch (op->src[0]->type) {
        //    case GGML_TYPE_F32:  GGML_ASSERT(nb01 % 16 == 0); break;
        //    case GGML_TYPE_F16:  GGML_ASSERT(nb01 % 8  == 0); break;
        //    case GGML_TYPE_BF16: GGML_ASSERT(nb01 % 8  == 0); break;
        //    default: break;
        //}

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

            if (ctx->use_fusion && ne12 == 1 && ne13 == 1 && ne02 == 1 && ne03 == 1 &&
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

            ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);
            ggml_metal_encoder_dispatch_threadgroups(enc, ((ne11 + nr1 - 1)/nr1), ((ne01 + nr0 - 1)/nr0), ne12*ne13, 128, 1, 1);
        }
    } else {
        // Fused decode (N=1) fast paths for Q4_0 / Q4_K / Q6_K:
        //  (1) 3-op FFN fusion: MUL_MAT(up) + MUL_MAT(gate) + GLU(SWIGLU)
        //  (2) 2-op bias/residual fusion: MUL_MAT + ADD
        if (ctx->use_fusion && !is_exact &&
            ne11 == 1 && ne12 == 1 && ne13 == 1 && ne02 == 1 && ne03 == 1 &&
            op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op)) {
            if ((op->src[0]->type == GGML_TYPE_Q4_K || op->src[0]->type == GGML_TYPE_Q4_0) &&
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
                    : "kernel_mul_mv_q4_K_f32_swiglu";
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
            op->src[0]->type == GGML_TYPE_Q8_0) {
            ggml_metal_encoder_dispatch_threadgroups(enc, ((ne01 + nr0 - 1)/(nr0)), ((ne11 + nr1 - 1)/nr1), ne12*ne13, 32, nsg, 1);
        } else {
            ggml_metal_encoder_dispatch_threadgroups(enc, ((ne01 + nr0*nsg - 1)/(nr0*nsg)), ((ne11 + nr1 - 1)/nr1), ne12*ne13, 32, nsg, 1);
        }
    }

    return 1;
}

size_t ggml_metal_op_mul_mat_id_extra_tpe(const ggml_tensor * op) {
    assert(op->op == GGML_OP_MUL_MAT_ID);

    const int64_t ne02 = op->src[0]->ne[2]; // n_expert

    return ggml_type_size(GGML_TYPE_I32)*ne02;
}

size_t ggml_metal_op_mul_mat_id_extra_ids(const ggml_tensor * op) {
    assert(op->op == GGML_OP_MUL_MAT_ID);

    const int64_t ne02 = op->src[0]->ne[2]; // n_expert
    const int64_t ne21 = op->src[2]->ne[1]; // n_token

    return ggml_type_size(GGML_TYPE_I32)*ne02*ne21;
}

int ggml_metal_op_mul_mat_id(ggml_metal_op_t ctx, int idx) {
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

    // find the break-even point where the matrix-matrix kernel becomes more efficient compared
    // to the matrix-vector kernel
    // ne20 = n_used_experts
    // ne21 = n_rows (batch size)
    const int ne21_mm_id_min = 32;

    const bool map0_supported =
        ne20 == 1 || ne20 == 2 || ne20 == 3 || ne20 == 4 || ne20 == 5 ||
        ne20 == 6 || ne20 == 7 || ne20 == 8 || ne20 == 10 || ne20 == 16;

    const bool is_prec_f32_id =
        op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
        (enum ggml_prec) ggml_get_op_params_i32(op, 0) != GGML_PREC_DEFAULT;

    if (!ggml_mul_mat_get_exact(op) && !is_prec_f32_id && props_dev->has_simdgroup_mm && ne00 >= 64 && (ne21 >= ne21_mm_id_min) && map0_supported) {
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
                ne02,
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

        // Zero output before mul_mm_id so any negative (-1) skipped Super-Expert slots read as 0.0f.
        {
            auto ppl_zero = ggml_metal_library_get_pipeline_named(lib, "kernel_zero_f32");
            const int64_t n_dst = ggml_nelements(op);
            ggml_metal_kargs_zero_f32 zargs = { n_dst };
            ggml_metal_encoder_set_pipeline(enc, ppl_zero);
            ggml_metal_encoder_set_bytes   (enc, &zargs, sizeof(zargs), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_dst, 1);
            ggml_metal_encoder_dispatch_threadgroups(enc, (int)((n_dst + 255) / 256), 1, 1, 256, 1, 1);
        }

        // this barrier is always needed because the next kernel has to wait for the id maps and zeroed dst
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
                /*.ne21  =*/ ne21, // n_tokens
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

            ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

            ggml_metal_encoder_dispatch_threadgroups(enc, (ne21 + nr1 - 1)/nr1, (ne01 + nr0 - 1)/nr0, ne02, 128, 1, 1);
        }
    } else {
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
            op->src[0]->type == GGML_TYPE_Q8_0) {
            ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nr0 - 1)/(nr0), (_ne1 + nr1 - 1)/nr1, ne123, 32, nsg, 1);
        } else {
            ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nr0*nsg - 1)/(nr0*nsg), (_ne1 + nr1 - 1)/nr1, ne123, 32, nsg, 1);
        }
    }

    return 1;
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

    // note: the non-vec kernel requires more extra memory, so always reserve for it
    GGML_ASSERT(OP_FLASH_ATTN_EXT_NCPSG >= OP_FLASH_ATTN_EXT_VEC_NCPSG);

    //if (ggml_metal_op_flash_attn_ext_use_vec(op)) {
    if (false) {
        // note: always reserve the padding space to avoid graph reallocations
        //const bool has_kvpad = ne11 % OP_FLASH_ATTN_EXT_VEC_NCPSG != 0;
        const bool has_kvpad = true;

        if (has_kvpad) {
            res += OP_FLASH_ATTN_EXT_VEC_NCPSG*(
                nb11*ne12*ne13 +
                nb21*ne22*ne23 +
                (has_mask ? ggml_type_size(GGML_TYPE_F16)*ne31*ne32*ne33 : 0));
        }
    } else {
        //const bool has_kvpad = ne11 % OP_FLASH_ATTN_EXT_NCPSG != 0;
        const bool has_kvpad = true;

        if (has_kvpad) {
            res += OP_FLASH_ATTN_EXT_NCPSG*(
                nb11*ne12*ne13 +
                nb21*ne22*ne23 +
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

    const int nqptg = is_vec ? OP_FLASH_ATTN_EXT_VEC_NQPTG : OP_FLASH_ATTN_EXT_NQPTG;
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
    //if (ggml_metal_op_flash_attn_ext_use_vec(op)) {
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

int ggml_metal_op_flash_attn_ext(ggml_metal_op_t ctx, int idx) {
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
    const bool has_bias  = max_bias != 0.0f;
    const bool has_scap  = logit_softcap != 0.0f;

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

    if (!ggml_metal_op_flash_attn_ext_use_vec(op)) {
        const bool use_fa_tensor =
            ggml_metal_library_has_tensor(lib) &&
            op->src[1]->type == GGML_TYPE_F16 &&
            op->src[2]->type == GGML_TYPE_F16 &&
            ((ne00 == 64  && ne20 == 64)  ||
             (ne00 == 80  && ne20 == 80)  ||
             (ne00 == 96  && ne20 == 96)  ||
             (ne00 == 112 && ne20 == 112) ||
             (ne00 == 128 && ne20 == 128) ||
             (ne00 == 192 && ne20 == 128) ||
             (ne00 == 256 && ne20 == 256));

        // half8x8 or Metal 4 NAX tensor kernel
        const int nqptg = use_fa_tensor ? 16 : OP_FLASH_ATTN_EXT_NQPTG; // queries per threadgroup
        const int ncpsg = OP_FLASH_ATTN_EXT_NCPSG; // cache values per simdgroup

        GGML_ASSERT(nqptg <= 32);
        GGML_ASSERT(nqptg  % 8  == 0);
        GGML_ASSERT(ncpsg  % 32 == 0);

        bool need_sync = false;

        const bool has_kvpad = ne11 % ncpsg != 0;

        if (has_kvpad) {
            assert(ggml_metal_op_flash_attn_ext_extra_pad(op) != 0);

            ggml_metal_kargs_flash_attn_ext_pad args0 = {
                /*.ne11    =*/ne11,
                /*.ne_12_2 =*/ne12,
                /*.ne_12_3 =*/ne13,
                /*.nb11    =*/nb11,
                /*.nb12    =*/nb12,
                /*.nb13    =*/nb13,
                /*.nb21    =*/nb21,
                /*.nb22    =*/nb22,
                /*.nb23    =*/nb23,
                /*.ne31    =*/ne31,
                /*.ne32    =*/ne32,
                /*.ne33    =*/ne33,
                /*.nb31    =*/nb31,
                /*.nb32    =*/nb32,
                /*.nb33    =*/nb33,
            };

            auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_pad(lib, op, has_mask, ncpsg);

            ggml_metal_encoder_set_pipeline(enc, pipeline0);
            ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src1, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_src2, 2);
            ggml_metal_encoder_set_buffer  (enc, bid_src3, 3);
            ggml_metal_encoder_set_buffer  (enc, bid_pad,  4);

            assert(ne12 == ne22);
            assert(ne13 == ne23);

            ggml_metal_encoder_dispatch_threadgroups(enc, ncpsg, std::max(ne12, ne32), std::max(ne13, ne33), 32, 1, 1);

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

        const int is_q = ggml_is_quantized(op->src[1]->type) ? 1 : 0;

        // 2*(2*ncpsg)
        // ncpsg soft_max values + ncpsg mask values
        //
        // 16*32*(nsg)
        // the shared memory needed for the simdgroups to load the KV cache
        // each thread loads (dequantizes) 16 head elements, there are 32 threads in th SG
        //
#define FATTN_SMEM(nsg) (GGML_PAD((nqptg*(ne00 + 2*GGML_PAD(ne20, 64) + 2*(2*ncpsg)) + is_q*(16*32*(nsg)))*(sizeof(float)/2), 16))

        //int64_t nsgmax = 4;
        //
        //if (is_q) {
        //    nsgmax = 2;
        //    while (true) {
        //        const size_t smem = FATTN_SMEM(nsgmax);
        //        if (smem > props_dev->max_theadgroup_memory_size) {
        //            break;
        //        }
        //        nsgmax *= 2;
        //    }
        //    nsgmax /= 2;
        //}

        // simdgroups per threadgroup (a.k.a. warps)
        //nsg = ne01 <= nqptg ? MAX(4, MIN(nsgmax, MIN(ne11/ncpsg, (int64_t) pipeline.maxTotalThreadsPerThreadgroup/32))) : 4;
        int32_t nsg = use_fa_tensor ? 4 : (ne00 >= 512 ? 8 : 4);

        const size_t smem = use_fa_tensor
            ? GGML_PAD((size_t) nqptg * ((size_t) ne00 * sizeof(ggml_fp16_t) + (size_t) ncpsg * (sizeof(float) + sizeof(ggml_fp16_t)) + (size_t) ne20 * sizeof(float)), 16)
            : FATTN_SMEM(nsg);

        ggml_metal_kargs_flash_attn_ext args = {
            /*.ne01          =*/ ne01,
            /*.ne02          =*/ ne02,
            /*.ne03          =*/ ne03,
            /*.nb01          =*/ nb01,
            /*.nb02          =*/ nb02,
            /*.nb03          =*/ nb03,
            /*.ne11          =*/ ne11,
            /*.ne_12_2       =*/ ne12,
            /*.ne_12_3       =*/ ne13,
            /*.ns10          =*/ int32_t(nb11/nb10),
            /*.nb11          =*/ nb11,
            /*.nb12          =*/ nb12,
            /*.nb13          =*/ nb13,
            /*.ns20          =*/ int32_t(nb21/nb20),
            /*.nb21          =*/ nb21,
            /*.nb22          =*/ nb22,
            /*.nb23          =*/ nb23,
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
        };

        const bool fa_write_f16 =
            use_fa_tensor &&
            ne03 == 1 &&
            (ne01 % 128 == 0) &&
            ne01 >= 128 &&
            ((ne20 * ne02) % 64 == 0) &&
            idx + 1 < ctx->n_nodes() &&
            ctx->node(idx + 1)->op == GGML_OP_MUL_MAT &&
            ctx->node(idx + 1)->src[1] != nullptr &&
            (ctx->node(idx + 1)->src[1] == op ||
             (ctx->node(idx + 1)->src[1]->view_src == op &&
              ctx->node(idx + 1)->src[1]->view_offs == 0 &&
              ggml_is_contiguous(ctx->node(idx + 1)->src[1]))) &&
            ggml_metal_op_mul_mat_use_f16_cast(ctx->node(idx + 1));

        ggml_metal_buffer_id bid_fa_f16 = bid_dst;
        size_t fa_f16_bytes = 0;
        int fa_f16_slot = -1;
        if (fa_write_f16) {
            fa_f16_bytes = ggml_metal_op_mul_mat_extra_tmp(ctx->node(idx + 1));
            bid_fa_f16   = ggml_metal_op_alloc_f16_scratch(ctx, fa_f16_bytes, fa_f16_slot);
            GGML_ASSERT(bid_fa_f16.metal != nullptr);
        }

        auto pipeline = use_fa_tensor
            ? ggml_metal_library_get_pipeline_flash_attn_ext_tensor(lib, op, has_mask, has_sinks, has_bias, has_scap, has_kvpad, fa_write_f16)
            : ggml_metal_library_get_pipeline_flash_attn_ext(lib, op, has_mask, has_sinks, has_bias, has_scap, has_kvpad, nsg);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_src1, 2);
        ggml_metal_encoder_set_buffer  (enc, bid_src2, 3);
        ggml_metal_encoder_set_buffer  (enc, bid_src3, 4);
        ggml_metal_encoder_set_buffer  (enc, bid_src4, 5);
        ggml_metal_encoder_set_buffer  (enc, bid_pad,  6);
        ggml_metal_encoder_set_buffer  (enc, bid_blk,  7);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  8);
        if (use_fa_tensor) {
            ggml_metal_encoder_set_buffer(enc, bid_fa_f16, 9);
        }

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
#undef FATTN_SMEM
    } else {
        // half4x4 kernel
        const int nqptg = OP_FLASH_ATTN_EXT_VEC_NQPTG; // queries per threadgroup
        const int ncpsg = OP_FLASH_ATTN_EXT_VEC_NCPSG; // cache values per simdgroup !! sync with kernel template arguments !!
        const int nkpsg = 1*ncpsg;

        GGML_ASSERT(nqptg <= 32);
        GGML_ASSERT(nqptg  % 1  == 0);
        GGML_ASSERT(ncpsg  % 32 == 0);

        bool need_sync = false;

        const bool has_kvpad = ne11 % ncpsg != 0;

        if (has_kvpad) {
            assert(ggml_metal_op_flash_attn_ext_extra_pad(op) != 0);

            ggml_metal_kargs_flash_attn_ext_pad args0 = {
                /*.ne11    =*/ne11,
                /*.ne_12_2 =*/ne12,
                /*.ne_12_3 =*/ne13,
                /*.nb11    =*/nb11,
                /*.nb12    =*/nb12,
                /*.nb13    =*/nb13,
                /*.nb21    =*/nb21,
                /*.nb22    =*/nb22,
                /*.nb23    =*/nb23,
                /*.ne31    =*/ne31,
                /*.ne32    =*/ne32,
                /*.ne33    =*/ne33,
                /*.nb31    =*/nb31,
                /*.nb32    =*/nb32,
                /*.nb33    =*/nb33,
            };

            auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_pad(lib, op, has_mask, ncpsg);

            ggml_metal_encoder_set_pipeline(enc, pipeline0);
            ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src1, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_src2, 2);
            ggml_metal_encoder_set_buffer  (enc, bid_src3, 3);
            ggml_metal_encoder_set_buffer  (enc, bid_pad,  4);

            assert(ne12 == ne22);
            assert(ne13 == ne23);

            ggml_metal_encoder_dispatch_threadgroups(enc, ncpsg, std::max(ne12, ne32), std::max(ne13, ne33), 32, 1, 1);

            need_sync = true;
        }

        if (need_sync) {
            ggml_metal_op_concurrency_reset(ctx);
        }

        // ne00 + 2*ncpsg*(nsg)
        // for each query, we load it as f16 in shared memory (ne00)
        // and store the soft_max values and the mask
        //
        // ne20*(nsg)
        // each simdgroup has a full f32 head vector in shared mem to accumulate results
        //
#define FATTN_SMEM(nsg) (GGML_PAD((nqptg*(GGML_PAD(ne00, 128) + 4*ncpsg*(nsg)) + 2*GGML_PAD(ne20, 128)*(nsg))*(sizeof(float)/2), 16))

        int64_t nsgmax = 2;
        while (true) {
            const size_t smem = FATTN_SMEM(nsgmax);
            // avoid using more than half of the threadgroup memory - can cause slow downs especially for large head sizes
            if (smem > props_dev->max_theadgroup_memory_size/2) {
                break;
            }
            nsgmax *= 2;
        }
        nsgmax /= 2;

        // simdgroups per threadgroup (a.k.a. warps)
        //const int64_t nsgt = MAX(2, MIN(nsgmax, MIN((ne11 + nkpsg - 1)/(nkpsg), (int64_t) pipeline.maxTotalThreadsPerThreadgroup/32)));
        const int64_t nsgt = MAX(2, MIN(nsgmax, MIN((ne11 + nkpsg - 1)/(nkpsg), (int64_t) 1024/32)));

        int64_t nsg = 1;
        while (nsg <= nsgt) {
            nsg *= 2;
        }
        nsg /= 2;

        // workgroups
        // each workgroup handles nsg*nkpsg cache values
        int32_t nwg = 1;
        if (false) {
            // for small KV caches, we could launch a single workgroup and write the results directly to dst/
            // however, this does not lead to significant improvement, so disabled
            nwg = 1;
            nsg = 4;
        } else {
            nwg = 32;
            nsg = 1;
            while (2*nwg*nsg*nkpsg < ne11 && nsg < 4) {
                nsg *= 2;
            }
        }

        ggml_metal_kargs_flash_attn_ext_vec args = {
            /*.ne01          =*/ ne01,
            /*.ne02          =*/ ne02,
            /*.ne03          =*/ ne03,
            /*.nb01          =*/ nb01,
            /*.nb02          =*/ nb02,
            /*.nb03          =*/ nb03,
            /*.ne11          =*/ ne11,
            /*.ne_12_2       =*/ ne12,
            /*.ne_12_3       =*/ ne13,
            /*.ns10          =*/ int32_t(nb11/nb10),
            /*.nb11          =*/ nb11,
            /*.nb12          =*/ nb12,
            /*.nb13          =*/ nb13,
            /*.ns20          =*/ int32_t(nb21/nb20),
            /*.nb21          =*/ nb21,
            /*.nb22          =*/ nb22,
            /*.nb23          =*/ nb23,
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
        };

        auto pipeline = ggml_metal_library_get_pipeline_flash_attn_ext_vec(lib, op, has_mask, has_sinks, has_bias, has_scap, has_kvpad, nsg, nwg);

        GGML_ASSERT(nsg*32 <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_src1, 2);
        ggml_metal_encoder_set_buffer  (enc, bid_src2, 3);
        ggml_metal_encoder_set_buffer  (enc, bid_src3, 4);
        ggml_metal_encoder_set_buffer  (enc, bid_src4, 5);

        const size_t smem = FATTN_SMEM(nsg);

        //printf("smem: %zu, max: %zu, nsg = %d, nsgmax = %d\n", smem, props_dev->max_theadgroup_memory_size, (int) nsg, (int) nsgmax);
        GGML_ASSERT(smem <= props_dev->max_theadgroup_memory_size);

        if (nwg == 1) {
            assert(ggml_metal_op_flash_attn_ext_extra_tmp(op) == 0);

            // using 1 workgroup -> write the result directly into dst
            ggml_metal_encoder_set_buffer(enc, bid_pad, 6);
            ggml_metal_encoder_set_buffer(enc, bid_dst, 7);

            ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

            ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nqptg - 1)/nqptg, ne02, ne03*nwg, 32, nsg, 1);
        } else {
            // sanity checks
            assert(ggml_metal_op_flash_attn_ext_extra_tmp(op) != 0);

            GGML_ASSERT(ne01*ne02*ne03 == ne1*ne2*ne3);
            GGML_ASSERT((uint64_t)ne1*ne2*ne3 <= (1u << 31));

            // write the results from each workgroup into a temp buffer
            ggml_metal_encoder_set_buffer(enc, bid_pad, 6);
            ggml_metal_encoder_set_buffer(enc, bid_tmp, 7);

            ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);
            ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nqptg - 1)/nqptg, ne02, ne03*nwg, 32, nsg, 1);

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
#undef FATTN_SMEM
    }

    return 1;
}

int ggml_metal_op_bin(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const bool use_fusion = ctx->use_fusion;

    const int debug_fusion = ctx->debug_fusion;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);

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

    ggml_op fops[8];

    int n_fuse = 1;

    // c[0] = add(a,    b[0])
    // c[1] = add(c[0], b[1])
    // c[2] = add(c[1], b[2])
    // ...
    if (use_fusion) {
        fops[0] = GGML_OP_ADD;
        fops[1] = GGML_OP_ADD;
        fops[2] = GGML_OP_ADD;
        fops[3] = GGML_OP_ADD;
        fops[4] = GGML_OP_ADD;
        fops[5] = GGML_OP_ADD;
        fops[6] = GGML_OP_ADD;
        fops[7] = GGML_OP_ADD;

        // note: in metal, we sometimes encode the graph in parallel so we have to avoid fusing ops
        //       across splits. idx_end indicates the last node in the current split
        for (n_fuse = 0; n_fuse <= 6; ++n_fuse) {
            if (!ctx->can_fuse(idx + n_fuse, fops + n_fuse, 2)) {
                break;
            }

            ggml_tensor * f0 = ctx->node(idx + n_fuse);
            ggml_tensor * f1 = ctx->node(idx + n_fuse + 1);

            if (f0 != f1->src[0]) {
                break;
            }

            // b[0] === b[1] === ...
            if (!ggml_are_same_layout(f0->src[1], f1->src[1])) {
                break;
            }

            // only fuse ops if src1 is in the same Metal buffer
            ggml_metal_buffer_id bid_fuse = ggml_metal_get_buffer_id(f1->src[1]);
            if (bid_fuse.metal != bid_src1.metal) {
                break;
            }

            //ctx->fuse_cnt[ops[n_fuse + 1]->op]++;

            args.o1[n_fuse + 1] = bid_fuse.offs;
        }

        ++n_fuse;

        if (debug_fusion > 1 && n_fuse > 1) {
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
        const int n = pipeline.c4 ? ggml_nelements(op)/4 : ggml_nelements(op);

        ggml_metal_encoder_dispatch_threadgroups(enc, n, 1, 1, 1, 1, 1);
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

    ggml_metal_encoder_dispatch_threadgroups(enc, ngrp, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_norm(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const bool use_fusion = ctx->use_fusion;

    const int debug_fusion = ctx->debug_fusion;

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
    };

    ggml_op fops[8];

    int n_fuse = 1;

    ggml_metal_buffer_id bid_fuse[2] = { bid_src0, bid_src0 };

    // d[0] = norm(a)
    // d[1] = mul(d[0], b)
    // d[2] = add(d[1], c)
    if (use_fusion) {
        fops[0] = op->op;
        fops[1] = GGML_OP_MUL;
        fops[2] = GGML_OP_ADD;

        for (n_fuse = 0; n_fuse <= 1; ++n_fuse) {
            if (!ctx->can_fuse(idx + n_fuse, fops + n_fuse, 2)) {
                break;
            }

            ggml_tensor * f0 = ctx->node(idx + n_fuse);
            ggml_tensor * f1 = ctx->node(idx + n_fuse + 1);

            if (f0 != f1->src[0]) {
                break;
            }

            if (f1->src[1]->ne[0] != op->ne[0]) {
                break;
            }

            if (!ggml_is_contiguous_rows(f1->src[1])) {
                break;
            }

            if (f1->type != GGML_TYPE_F32) {
                break;
            }

            //ctx->fuse_cnt[f1->op]++;

            bid_fuse[n_fuse] = ggml_metal_get_buffer_id(f1->src[1]);

            args.nef1[n_fuse + 1] = f1->src[1]->ne[1];
            args.nef2[n_fuse + 1] = f1->src[1]->ne[2];
            args.nef3[n_fuse + 1] = f1->src[1]->ne[3];

            args.nbf1[n_fuse + 1] = f1->src[1]->nb[1];
            args.nbf2[n_fuse + 1] = f1->src[1]->nb[2];
            args.nbf3[n_fuse + 1] = f1->src[1]->nb[3];
        }

        ++n_fuse;

        if (debug_fusion > 1 && n_fuse > 1) {
            if (n_fuse == 2) {
                GGML_LOG_DEBUG("%s: fuse: %s + MUL\n", __func__, ggml_op_name(op->op));
            }
            if (n_fuse == 3) {
                GGML_LOG_DEBUG("%s: fuse: %s + MUL + ADD\n", __func__, ggml_op_name(op->op));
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
    if (op->op == GGML_OP_RMS_NORM && n_fuse == 2 && ggml_metal_library_has_tensor(lib) &&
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

    auto pipeline = ggml_metal_library_get_pipeline_norm(lib, op, n_fuse);

    int nth = 32; // SIMD width

    while (nth < args.ne00_t && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    nth = std::min(nth, args.ne00_t);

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
    if (ctx->use_fusion && idx + 4 <= ctx->n_nodes() &&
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

    GGML_ASSERT(KH*KW <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    const uint64_t ntptg0 = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)/(KH*KW), N);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, IC, OH, OW, ntptg0, KH, KW);

    return 1;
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
    };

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

    ggml_metal_encoder_dispatch_threadgroups(enc, OW, OH, OC, KW, KH, 1);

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

    const float sf0 = (float)ne0/op->src[0]->ne[0];
    const float sf1 = (float)ne1/op->src[0]->ne[1];
    const float sf2 = (float)ne2/op->src[0]->ne[2];
    const float sf3 = (float)ne3/op->src[0]->ne[3];

    ggml_metal_kargs_upscale args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne0 =*/ ne0,
        /*.ne1 =*/ ne1,
        /*.ne2 =*/ ne2,
        /*.ne3 =*/ ne3,
        /*.nb0 =*/ nb0,
        /*.nb1 =*/ nb1,
        /*.nb2 =*/ nb2,
        /*.nb3 =*/ nb3,
        /*.sf0 =*/ sf0,
        /*.sf1 =*/ sf1,
        /*.sf2 =*/ sf2,
        /*.sf3 =*/ sf3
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
        /*.nb3  =*/ nb3
    };

    auto pipeline = ggml_metal_library_get_pipeline_pad(lib, op);

    const int nth = std::min(1024, ne0);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne1, ne2, ne3, nth, 1, 1);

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

int ggml_metal_op_argmax(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    ggml_metal_kargs_argmax args = {
        /*.ne00 = */ ne00,
        /*.nb01 = */ nb01,
    };

    auto pipeline = ggml_metal_library_get_pipeline_argmax(lib, op);

    const int64_t nrows = ggml_nrows(op->src[0]);

    int nth = 32; // SIMD width
    while (nth < ne00 && nth*ne01*ne02*ne03 < 256) {
        nth *= 2;
    }

    const size_t smem = pipeline.smem;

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

int ggml_metal_op_top_k(ggml_metal_op_t ctx, int idx) {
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
// Llama Custom Inference Ops (Metal Op Encoders)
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

    const bool use_nax = ggml_metal_library_has_tensor(lib) && !is_id && n_tok >= 64 && (d_in % 32 == 0) && (x->nb[1] % 16 == 0);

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
    const ggml_tensor * packed = op->src[0];
    const ggml_tensor * scales = op->src[1];
    const ggml_tensor * x      = op->src[2];
    const ggml_tensor * ids    = is_id ? op->src[3] : nullptr;
    const ggml_tensor * bias   = is_id ? op->src[4] : op->src[3];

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

    const ggml_metal_buffer_id bid_p    = ggml_metal_get_buffer_id(packed);
    const ggml_metal_buffer_id bid_s    = ggml_metal_get_buffer_id(scales);
    const ggml_metal_buffer_id bid_x    = ggml_metal_get_buffer_id(x);
    const ggml_metal_buffer_id bid_ids  = is_id ? ggml_metal_get_buffer_id(ids) : bid_x;
    const ggml_metal_buffer_id bid_bias = bias ? ggml_metal_get_buffer_id(bias) : bid_s;
    const ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_kargs_tequila args = {
        d_in, d_out, n_pairs, n_used, n_x, n_expert,
        is_id ? 1 : 0,
        scales->type == GGML_TYPE_F16 ? 1 : 0,
        scales->ne[0] == d_out ? 1 : 0,
        bias != nullptr ? 1 : 0,
        (bias && bias->type == GGML_TYPE_F16) ? 1 : 0,
        0,
        (uint64_t) packed->nb[1],
        is_id ? (uint64_t) packed->nb[2] : 0u,
        is_id ? (uint64_t) scales->nb[1] : 0u,
        (is_id && bias) ? (uint64_t) bias->nb[1] : 0u,
        (uint64_t) x->nb[1],
        is_id ? (uint64_t) x->nb[2] : 0u,
        is_id ? (uint64_t) ids->nb[0] : 0u,
        is_id ? (uint64_t) ids->nb[1] : 0u,
        (uint64_t) op->nb[1],
        is_id ? (uint64_t) op->nb[2] : 0u,
    };

    if (ggml_metal_library_has_tensor(lib) && !is_id && n_tok >= 64 && (x->nb[1] % 16 == 0)) {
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
        ggml_metal_encoder_set_buffer  (enc, bid_p,    1);
        ggml_metal_encoder_set_buffer  (enc, bid_s,    2);
        ggml_metal_encoder_set_buffer  (enc, bid_x,    3);
        ggml_metal_encoder_set_buffer  (enc, bid_ids,  4);
        ggml_metal_encoder_set_buffer  (enc, bid_bias, 5);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  6);
        ggml_metal_encoder_dispatch_threadgroups(enc, (d_out + 15) / 16, n_pairs, 1, 32, 4, 1);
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
    const ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_kargs_bitcos args = {
        d_in, d_out, n_pairs, n_used, n_x, n_expert,
        is_id ? 1 : 0,
        scales->type == GGML_TYPE_F16 ? 1 : 0,
        scales->ne[0] == d_out ? 1 : 0,
        bias != nullptr ? 1 : 0,
        (bias && bias->type == GGML_TYPE_F16) ? 1 : 0,
        0,
        (uint64_t) bitmap->nb[1],
        is_id ? (uint64_t) bitmap->nb[2] : 0u,
        is_id ? (uint64_t) scales->nb[1] : 0u,
        (is_id && bias) ? (uint64_t) bias->nb[1] : 0u,
        (uint64_t) x->nb[1],
        is_id ? (uint64_t) x->nb[2] : 0u,
        is_id ? (uint64_t) ids->nb[0] : 0u,
        is_id ? (uint64_t) ids->nb[1] : 0u,
        (uint64_t) op->nb[1],
        is_id ? (uint64_t) op->nb[2] : 0u,
    };

    if (ggml_metal_library_has_tensor(lib) && !is_id && n_tok >= 64 && (d_in % 32 == 0) && (x->nb[1] % 16 == 0)) {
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

    return 1;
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
    ggml_metal_encoder_dispatch_threadgroups(enc, d_out, n_pairs, 1, 32, 1, 1);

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
        bid_z.offs += ggml_metal_align32(ggml_nbytes(op));
        ggml_metal_encode_svdquant_l2(ctx, l2, x, ids, bid_z, d_in, rank, n_pairs, n_used, n_x, n_expert, is_id);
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

    if (ggml_metal_library_has_tensor(lib) && !is_id && n_tok >= 64 && q == 2 && (d_in % 32 == 0) && (group_size % 32 == 0) && (x->nb[1] % 16 == 0)) {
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
        bid_z.offs += ggml_metal_align32(ggml_nbytes(op));
        ggml_metal_encode_svdquant_l2(ctx, l2, x, ids, bid_z, d_in, rank, n_pairs, n_used, n_x, n_expert, is_id);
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

    if (ggml_metal_library_has_tensor(lib) && !is_id && n_tok >= 64 && (d_in % 32 == 0) && (group_size % 32 == 0) && (x->nb[1] % 16 == 0)) {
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

    const ggml_metal_buffer_id bid_p   = ggml_metal_get_buffer_id(packed_bits);
    const ggml_metal_buffer_id bid_s   = ggml_metal_get_buffer_id(scales);
    const ggml_metal_buffer_id bid_st  = ggml_metal_get_buffer_id(init_states);
    const ggml_metal_buffer_id bid_cb  = ggml_metal_get_buffer_id(codebook);
    const ggml_metal_buffer_id bid_x   = ggml_metal_get_buffer_id(x);
    const ggml_metal_buffer_id bid_ids = is_id ? ggml_metal_get_buffer_id(ids) : bid_x;
    const ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(op);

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
        (uint64_t) op->nb[1],
        is_id ? (uint64_t) op->nb[2] : 0u,
    };

    if (ggml_metal_library_has_tensor(lib) && !is_id && n_tok >= 64 && (d_in % 32 == 0) && (group_size % 32 == 0) && L <= 10 && (x->nb[1] % 16 == 0)) {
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

    return 1;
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

    const uint32_t S_v    = (uint32_t) s->ne[0];
    const uint32_t S_k    = (uint32_t) s->ne[1];
    const uint32_t n_head = (uint32_t) s->ne[2];
    const uint32_t n_seq  = (uint32_t) s->ne[3];
    if (n_head == 0 || n_seq == 0) {
        return 1;
    }

    const bool gated    = ggml_get_op_params_f32(op, 3) != 0.0f;
    const bool scalar_g = gk->ne[0] == 1;
    const bool l2_clamp = (ggml_get_op_params_i32(op, 4) & 1) != 0;
    const ggml_tensor * dt = gated ? op->src[6] : gk;
    const ggml_tensor * av = gated ? op->src[7] : gk;

    ggml_metal_kargs_kda_step args = {
        (uint64_t) q->nb[1], (uint64_t) q->nb[3],
        (uint64_t) k->nb[1], (uint64_t) k->nb[3],
        (uint64_t) v->nb[1], (uint64_t) v->nb[3],
        S_v, S_k, n_head, n_seq,
        ggml_get_op_params_f32(op, 0),
        ggml_get_op_params_f32(op, 1),
        ggml_get_op_params_f32(op, 2),
        gated    ? 1u : 0u,
        scalar_g ? 1u : 0u,
        l2_clamp ? 1u : 0u,
    };

    const bool fast_128 = (S_v == 128 && S_k == 128);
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
        ggml_metal_encoder_dispatch_threadgroups(ctx->enc, (int) (n_head * 4), (int) n_seq, 1, 32, 4, 1);
    } else {
        ggml_metal_encoder_dispatch_threadgroups(ctx->enc, (int) n_head, (int) n_seq, 1, 128, 1, 1);
    }
    return 1;
}

int ggml_metal_op_kda_conv(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);
    const uint32_t d_conv  = (uint32_t) op->src[4]->ne[0];
    const uint32_t d_inner = (uint32_t) op->src[4]->ne[1];
    const uint32_t n_seqs  = (uint32_t) op->src[0]->ne[1];
    if (d_inner == 0 || n_seqs == 0) {
        return 1;
    }
    const uint32_t n_t     = (uint32_t) (op->src[1]->ne[1] / n_seqs);
    const uint32_t n_snap  = (uint32_t) ggml_get_op_params_i32(op, 0);

    ggml_metal_kargs_kda_conv args = { d_conv, d_inner, n_t, n_seqs, n_snap };
    auto pipeline = ggml_metal_library_get_pipeline_named(ctx->lib, "kernel_kda_conv");
    ggml_metal_encoder_set_pipeline(ctx->enc, pipeline);
    ggml_metal_encoder_set_bytes   (ctx->enc, &args, sizeof(args), 0);
    for (int i = 0; i < 7; ++i) {
        ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(op->src[i]), i + 1);
    }
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(op), 8);
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, (int) ((3 * d_inner + 127) / 128), (int) n_seqs, 1, 128, 1, 1);
    return 1;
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
