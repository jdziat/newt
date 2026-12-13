#pragma once
// GGML_VK_PHASE_PROF=N: per-phase timers of one decode graph on the Vulkan backend (Task 18A).
//
// Header-only and free of Vulkan types so the classifier and the accumulator are unit-tested on the CPU build
// (tests/test-vk-phase-prof.cpp). The backend feeds it from two places:
//   * always (when the env is set): wall / CPU-record / final-wait time and the dispatch and submit counts of a graph;
//   * with GGML_VK_PHASE_PROF_TS=1 as well: GPU timestamps written ONLY where the op class changes (a few hundred per graph,
//     not one per node as GGML_VK_PERF_LOGGER does), the segment between two timestamps charged to the class that ran in it.
//     This mode records one command buffer (like the perf logger), so it changes CPU/GPU overlap: compare its total against the
//     light mode's wall time to see what it perturbs.
// With the env unset nothing here is touched but one predictable branch per graph.

#include "ggml.h"

#include <cstdint>
#include <cstdio>
#include <string>

enum vk_phase {
    VK_PHASE_NONE = 0,   // reshape / view / permute: no device work, never closes a segment
    VK_PHASE_ALLREDUCE,  // TP all-reduce (GGML_OP_CUSTOM): GPU spin until the helper thread has the network sum
    VK_PHASE_DENSE,      // mat-vec / mat-mat with a quantised or F16 weight (attention projections, shared expert, head, compressor)
    VK_PHASE_EXPERT,     // routed experts (MUL_MAT_ID, weighted sum)
    VK_PHASE_ATTN,       // F32 x F32 matmuls (per-query sparse attention) and flash attention
    VK_PHASE_INDEXER,    // V4 indexer score / top-k / sort
    VK_PHASE_OTHER,      // elementwise glue, norms, rope, copies, concat
    VK_PHASE_COUNT,
    VK_PHASE_END = VK_PHASE_COUNT, // planner only: "no next node"
};

static inline const char * vk_phase_name(int p) {
    switch (p) {
        case VK_PHASE_ALLREDUCE: return "allreduce";
        case VK_PHASE_DENSE:     return "dense";
        case VK_PHASE_EXPERT:    return "expert";
        case VK_PHASE_ATTN:      return "attn";
        case VK_PHASE_INDEXER:   return "indexer";
        case VK_PHASE_OTHER:     return "other";
        default:                 return "none";
    }
}

static inline int vk_phase_class(const ggml_tensor * n) {
    switch (n->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return VK_PHASE_NONE;
        case GGML_OP_CUSTOM:
            return VK_PHASE_ALLREDUCE;
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_DSV4_MOE_WSUM:
            return VK_PHASE_EXPERT;
        case GGML_OP_MUL_MAT:
            return (n->src[0] && n->src[0]->type == GGML_TYPE_F32) ? VK_PHASE_ATTN : VK_PHASE_DENSE;
        case GGML_OP_FLASH_ATTN_EXT:
            return VK_PHASE_ATTN;
        case GGML_OP_DSV4_IDX_SCORE:
        case GGML_OP_DSV4_TOPK:
        case GGML_OP_ARGSORT:
            return VK_PHASE_INDEXER;
        default:
            return VK_PHASE_OTHER;
    }
}

// Decides where a timestamp goes. `cur` is the class of the node just recorded, `next` the class of the next node that does
// work (VK_PHASE_END after the last one). A boundary is written when the class changes, never for an empty node.
struct vk_phase_planner {
    bool after_node(int cur, int next) const {
        if (cur == VK_PHASE_NONE) {
            return false;
        }
        return next != cur;
    }
};

struct vk_phase_acc {
    int64_t graphs = 0, nodes = 0, dispatches = 0, submits = 0;
    int64_t computes = 0; // graph_compute calls (scheduler splits) folded into `graphs` windows (one window = one synchronize)
    int64_t record_ns = 0, wait_ns = 0, wall_ns = 0;
    int64_t seg_ns[VK_PHASE_COUNT]    = {};
    int64_t seg_count[VK_PHASE_COUNT] = {};

    void add_segment(int cls, int64_t ns) {
        if (cls <= VK_PHASE_NONE || cls >= VK_PHASE_COUNT) {
            return;
        }
        seg_ns[cls] += ns;
        seg_count[cls]++;
    }
    void end_graph(int64_t n_nodes, int64_t n_dispatch, int64_t n_submit, int64_t rec_ns, int64_t w_ns, int64_t wl_ns) {
        graphs++;
        nodes      += n_nodes;
        dispatches += n_dispatch;
        submits    += n_submit;
        record_ns  += rec_ns;
        wait_ns    += w_ns;
        wall_ns    += wl_ns;
    }
    int64_t seg_total_ns() const {
        int64_t t = 0;
        for (int i = 0; i < VK_PHASE_COUNT; i++) {
            t += seg_ns[i];
        }
        return t;
    }
    bool due(int every) const { return every > 0 && graphs >= every; }
    void reset() { *this = vk_phase_acc{}; }

    // one line, per-graph averages in ms. seg_*_n are timestamp segments per graph (0 in the light mode, where the ms columns
    // are 0 as well); `gpu_ms` is the sum of all class segments.
    std::string format(const char * tag, int /*every*/) const {
        const double g = graphs > 0 ? (double) graphs : 1.0;
        char b[768];
        int  n = snprintf(b, sizeof(b), "VK_PHASE %s windows=%lld computes=%.2f nodes=%.1f dispatch=%.1f submits=%.2f record_ms=%.3f wait_ms=%.3f wall_ms=%.3f gpu_ms=%.3f",
                          tag, (long long) graphs, computes / g, nodes / g, dispatches / g, submits / g, record_ns / 1e6 / g, wait_ns / 1e6 / g, wall_ns / 1e6 / g,
                          seg_total_ns() / 1e6 / g);
        std::string s(b, (size_t) (n > 0 && n < (int) sizeof(b) ? n : 0));
        for (int i = VK_PHASE_ALLREDUCE; i < VK_PHASE_COUNT; i++) {
            n = snprintf(b, sizeof(b), " %s_ms=%.3f %s_n=%.1f", vk_phase_name(i), seg_ns[i] / 1e6 / g, vk_phase_name(i), seg_count[i] / g);
            s.append(b, (size_t) (n > 0 && n < (int) sizeof(b) ? n : 0));
        }
        return s;
    }
};
