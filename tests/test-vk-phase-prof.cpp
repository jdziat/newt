// GGML_VK_PHASE_PROF (Task 18A): the op classifier and the per-phase accumulator behind the Vulkan decode-step timers.
// Header-only on purpose (ggml-vulkan-phase.h includes only ggml.h), so this runs on the CPU build.
#include "ggml.h"
#include "../ggml/src/ggml-vulkan/ggml-vulkan-phase.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #c, __FILE__, __LINE__); exit(1); } } while (0)

static ggml_tensor * mk(ggml_context * c, ggml_type t, int64_t ne0, int64_t ne1) { return ggml_new_tensor_2d(c, t, ne0, ne1); }

static void custom_stub(ggml_tensor *, int, int, void *) {}

int main() {
    ggml_init_params ip = { 64u << 20, nullptr, true };
    ggml_context * c = ggml_init(ip);

    ggml_tensor * x   = mk(c, GGML_TYPE_F32, 4096, 1);
    ggml_tensor * wq  = mk(c, GGML_TYPE_Q8_0, 4096, 1024);
    ggml_tensor * wf  = mk(c, GGML_TYPE_F16, 4096, 256);
    ggml_tensor * kf  = mk(c, GGML_TYPE_F32, 512, 198);
    ggml_tensor * q   = mk(c, GGML_TYPE_F32, 512, 96);

    // dense weights (quantised / F16 src0) -> DENSE; F32 x F32 (per-query sparse attention) -> ATTN
    ggml_tensor * dq = ggml_mul_mat(c, wq, x);
    ggml_tensor * df = ggml_mul_mat(c, wf, x);
    ggml_tensor * af = ggml_mul_mat(c, kf, q);
    CHECK(vk_phase_class(dq) == VK_PHASE_DENSE);
    CHECK(vk_phase_class(df) == VK_PHASE_DENSE);
    CHECK(vk_phase_class(af) == VK_PHASE_ATTN);

    // routed experts
    ggml_tensor * we  = ggml_new_tensor_3d(c, GGML_TYPE_MXFP4, 4096, 640, 256);
    ggml_tensor * ids = ggml_new_tensor_2d(c, GGML_TYPE_I32, 6, 1);
    ggml_tensor * xe  = ggml_new_tensor_3d(c, GGML_TYPE_F32, 4096, 1, 1);
    ggml_tensor * mid = ggml_mul_mat_id(c, we, xe, ids);
    CHECK(vk_phase_class(mid) == VK_PHASE_EXPERT);

    // the TP all-reduce is a GGML_OP_CUSTOM node
    ggml_tensor * ar = ggml_custom_4d(c, GGML_TYPE_F32, 4096, 1, 1, 1, &x, 1, custom_stub, 1, nullptr);
    CHECK(vk_phase_class(ar) == VK_PHASE_ALLREDUCE);

    // elementwise glue
    ggml_tensor * ad = ggml_add(c, x, x);
    CHECK(vk_phase_class(ad) == VK_PHASE_OTHER);
    ggml_tensor * rn = ggml_rms_norm(c, x, 1e-6f);
    CHECK(vk_phase_class(rn) == VK_PHASE_OTHER);

    // the V4 indexer ops
    CHECK(VK_PHASE_INDEXER != VK_PHASE_OTHER);

    // a node that moves no data on the device is not a phase boundary
    ggml_tensor * rs = ggml_reshape_2d(c, x, 64, 64);
    CHECK(vk_phase_class(rs) == VK_PHASE_NONE);

    // accumulator: segments are attributed to the class that was running, totals add up, the line parses
    vk_phase_acc acc;
    acc.add_segment(VK_PHASE_DENSE, 1000);
    acc.add_segment(VK_PHASE_DENSE, 500);
    acc.add_segment(VK_PHASE_ALLREDUCE, 170000);
    acc.add_segment(VK_PHASE_EXPERT, 63000);
    acc.add_segment(VK_PHASE_OTHER, 2000);
    acc.end_graph(/*n_nodes*/ 7000, /*n_dispatch*/ 4600, /*n_submit*/ 3, /*record_ns*/ 12000000, /*wait_ns*/ 30000000,
                  /*wall_ns*/ 51000000);
    CHECK(acc.graphs == 1);
    CHECK(acc.seg_ns[VK_PHASE_DENSE] == 1500);
    CHECK(acc.seg_count[VK_PHASE_DENSE] == 2);
    CHECK(acc.seg_total_ns() == 1500 + 170000 + 63000 + 2000);
    CHECK(!acc.due(2));
    acc.end_graph(7000, 4600, 3, 12000000, 30000000, 51000000);
    CHECK(acc.due(2));
    std::string line = acc.format("rank?", 2);
    // per-graph averages: dense 1500 ns -> 0.002 ms; dispatches 4600; record 12.000 ms; wall 51.000 ms
    CHECK(line.find("VK_PHASE ") == 0);
    CHECK(line.find("windows=2") != std::string::npos);
    CHECK(line.find("computes=0.00") != std::string::npos);
    CHECK(line.find("dispatch=4600.0") != std::string::npos);
    CHECK(line.find("record_ms=12.000") != std::string::npos);
    CHECK(line.find("wall_ms=51.000") != std::string::npos);
    CHECK(line.find("allreduce_ms=0.085") != std::string::npos);
    acc.reset();
    CHECK(acc.graphs == 0 && acc.seg_total_ns() == 0);

    // segment planning: a boundary is written only where the class changes, and only for real nodes
    vk_phase_planner pl;
    CHECK(!pl.after_node(VK_PHASE_DENSE, VK_PHASE_DENSE));     // same class continues: no timestamp
    CHECK(pl.after_node(VK_PHASE_DENSE, VK_PHASE_ALLREDUCE));  // class changes after this node: close the DENSE segment
    CHECK(pl.after_node(VK_PHASE_OTHER, VK_PHASE_END));        // last node always closes
    CHECK(!pl.after_node(VK_PHASE_NONE, VK_PHASE_DENSE));      // an empty node never closes a segment

    ggml_free(c);
    printf("test-vk-phase-prof: OK\n");
    return 0;
}
