// The recurrent-state gather of build_rs (src/llama-graph.cpp) on a device backend (env VK_TEST_BACKEND, default "Vulkan0"), with the backend's own graph
// reordering (backend.iface.graph_optimize: the scheduler runs it on every split) applied first.
//
// build_rs adds, for one recurrent layer, four nodes that nothing links by a src pointer:
//   Z  scale_inplace(view of cell rs_z of the persistent state tensor s, 0)      clears the cell that cleared sequences copy from
//   A  get_rows(s, s_copy_main)                                                    the n_seqs states the ubatch computes on (rs_z for a NEW sequence)
//   E  get_rows(s, s_copy_extra)  ->  B  cpy(E, view of s [head + n_seqs, head + n_rs))   other sequences' states moved by the cell swap of find_slot
// A must read the cleared cell AFTER Z (a new sequence starts from zero, not from whatever the previous tenant of the cell left) and BEFORE B overwrote the cells
// it may read from. The only thing that orders them is the position in the node list; ggml_vk_graph_optimize pulls independent nodes forward and treats a node as
// dependent on another one only by a src pointer or when both view the same tensor (the dst tensor of A is a new tensor, so A is "independent" of Z and B).
//
// Checks, for the graph in model order and after graph_optimize (same device, same kernels, so the results must be BIT-identical to a CPU run):
//   zero    a new sequence (s_copy_main -> the rs_z cell) reads zeros, although every cell of s holds 1.0 before the graph
//   move    the extras land where find_slot put them, and A saw the states BEFORE they moved
// SKIP (exit 0) without a device backend. Exit 1 on any failure.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct rs_case {
    int  n_seqs   = 2;     // sequences of the ubatch (cells head .. head + n_seqs)
    int  n_rs     = 4;     // cells of the window (head .. head + n_rs)
    int  head     = 0;
    int  rs_zero  = 0;     // the cell zeroed by Z (-1: none, as in a steady-state ubatch)
    int  rs_size  = 8;     // cells of the state tensor
    int  prelude  = 6;     // unrelated nodes in front (they feed the reorder window)
    bool optimize = true;  // run backend.iface.graph_optimize on the graph
};

static const int STATE = 64;

// returns the n_seqs gathered states (A) and the whole state tensor after the graph
static bool run(ggml_backend_t be, const rs_case & c, const std::vector<int32_t> & s_copy, std::vector<float> & gathered, std::vector<float> & state_after, std::vector<int> * order) {
    ggml_init_params ip = { 64u * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 256, false);

    ggml_tensor * s      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, STATE, c.rs_size);      // the persistent state (one layer's r_l / s_l)
    ggml_tensor * s_in   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, c.n_rs);                // inp->s_copy
    ggml_tensor * w      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, STATE, STATE);
    ggml_tensor * x      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, STATE, c.n_seqs);
    ggml_set_input(s_in);
    ggml_set_input(x);

    // the work of the previous layer: independent chains the reorder can interleave with the gather
    ggml_tensor * cur = x;
    for (int i = 0; i < c.prelude; ++i) {
        cur = ggml_add(ctx, ggml_mul_mat(ctx, w, cur), x);
        ggml_build_forward_expand(gf, cur);
    }

    // ---- build_rs, node for node ----
    ggml_tensor * states = ggml_reshape_2d(ctx, s, STATE, c.rs_size);
    ggml_tensor * s_main  = ggml_view_1d(ctx, s_in, c.n_seqs, 0);
    ggml_tensor * s_extra = ggml_view_1d(ctx, s_in, c.n_rs - c.n_seqs, c.n_seqs * s_in->nb[0]);
    ggml_tensor * state_zero = ggml_view_1d(ctx, states, STATE*(c.rs_zero >= 0), c.rs_zero*states->nb[1]*(c.rs_zero >= 0));
    ggml_tensor * Z = ggml_scale_inplace(ctx, state_zero, 0);
    ggml_build_forward_expand(gf, Z);
    ggml_tensor * A = ggml_get_rows(ctx, states, s_main);
    ggml_build_forward_expand(gf, A);
    ggml_tensor * E = ggml_get_rows(ctx, states, s_extra);
    ggml_tensor * B = ggml_cpy(ctx, E, ggml_view_1d(ctx, s, STATE*(c.n_rs - c.n_seqs), (c.head + c.n_seqs)*STATE*ggml_element_size(s)));
    ggml_build_forward_expand(gf, B);

    // the layer computes on A and stores the new state into cells head .. head + n_seqs
    ggml_tensor * R = ggml_add(ctx, A, cur);                     // [STATE, n_seqs]
    ggml_build_forward_expand(gf, ggml_cpy(ctx, R, ggml_view_1d(ctx, s, STATE*c.n_seqs, c.head*STATE*ggml_element_size(s))));
    ggml_tensor * out = ggml_scale(ctx, A, 1.0f);
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (!buf) { ggml_free(ctx); return false; }

    // every cell of s holds a distinct non-zero pattern (cell i: 10 + i), x and w make the prelude finite
    std::vector<float> s0((size_t) STATE * c.rs_size);
    for (int i = 0; i < c.rs_size; ++i) for (int k = 0; k < STATE; ++k) s0[(size_t) i*STATE + k] = 10.0f + i;
    ggml_backend_tensor_set(s, s0.data(), 0, s0.size()*sizeof(float));
    ggml_backend_tensor_set(s_in, s_copy.data(), 0, s_copy.size()*sizeof(int32_t));
    std::vector<float> wv((size_t) STATE*STATE, 0.0f), xv((size_t) STATE*c.n_seqs, 0.5f);
    for (int i = 0; i < STATE; ++i) wv[(size_t) i*STATE + i] = 0.01f;
    ggml_backend_tensor_set(w, wv.data(), 0, wv.size()*sizeof(float));
    ggml_backend_tensor_set(x, xv.data(), 0, xv.size()*sizeof(float));

    if (c.optimize && be->iface.graph_optimize) {
        be->iface.graph_optimize(be, gf, nullptr);
    }
    if (order) {
        order->assign(4, -1);
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            const ggml_tensor * n = ggml_graph_node(gf, i);
            if (n == Z) (*order)[0] = i;
            if (n == A) (*order)[1] = i;
            if (n == E) (*order)[2] = i;
            if (n == B) (*order)[3] = i;
        }
    }
    const ggml_status st = ggml_backend_graph_compute(be, gf);
    ggml_backend_synchronize(be);
    gathered.resize((size_t) STATE*c.n_seqs);
    state_after.resize(s0.size());
    ggml_backend_tensor_get(out, gathered.data(), 0, gathered.size()*sizeof(float));
    ggml_backend_tensor_get(s, state_after.data(), 0, state_after.size()*sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return st == GGML_STATUS_SUCCESS;
}

int main() {
    const char * want = getenv("VK_TEST_BACKEND");
    ggml_backend_t be = ggml_backend_init_by_name(want ? want : "Vulkan0", nullptr);
    if (!be) {
        printf("test-vk-rs-order: SKIP (no device backend %s)\n", want ? want : "Vulkan0");
        return 0;
    }
    ggml_backend_t cpu = ggml_backend_cpu_init();
    int fails = 0;
    auto expect = [&](bool ok, const std::string & what) { printf("  %-120s %s\n", what.c_str(), ok ? "ok" : "FAIL"); fails += !ok; };

    struct sc { const char * name; rs_case c; std::vector<int32_t> s_copy; };
    std::vector<sc> cases;
    // n_seqs = 4: the extras view of s_copy starts 16 bytes in, which satisfies minStorageBufferOffsetAlignment of every device (the Vulkan get_rows takes no
    // offset for its operands; a model graph with 1..3 sequences and extras hits the same assert on lavapipe, a lavapipe-only limit: RADV aligns to 4)
    {   // find_slot of a NEW sequence: its cell is cleared (src < 0 -> rs_z = a cell of the window with no src refs, here the cell itself): it must start from zeros
        rs_case c; c.n_seqs = 4; c.n_rs = 4; c.head = 0; c.rs_zero = 2; c.rs_size = 12;
        cases.push_back({ "3 running sequences + 1 new one (s_copy -> rs_z)", c, { 0, 1, 2, 3 } });
    }
    {   // the swap of find_slot: the ubatch's four read cells 3, 5, 6, 2 while the extras (cells 2, 3) move into 5, 6: a source INSIDE the destination range
        rs_case c; c.n_seqs = 4; c.n_rs = 6; c.head = 1; c.rs_zero = -1; c.rs_size = 12;
        cases.push_back({ "cell swap: A reads 3, 5, 6, 2 and the extras 2, 3 are moved to 5, 6", c, { 3, 5, 6, 2, 2, 3 } });
    }
    {   // a new sequence and a swap in the same ubatch
        rs_case c; c.n_seqs = 4; c.n_rs = 7; c.head = 0; c.rs_zero = 0; c.rs_size = 12;
        cases.push_back({ "new sequence + swap", c, { 0, 4, 5, 6, 1, 2, 3 } });
    }
    for (int prelude : { 0, 3, 12 }) {
        for (const auto & k : cases) {
            rs_case c = k.c; c.prelude = prelude;
            std::vector<float> g_ref, s_ref, g_in, s_in, g_opt, s_opt;
            std::vector<int> ord;
            rs_case cr = c; cr.optimize = false;
            const bool ok = run(cpu, cr, k.s_copy, g_ref, s_ref, nullptr) && run(be, cr, k.s_copy, g_in, s_in, nullptr) && run(be, c, k.s_copy, g_opt, s_opt, &ord);
            char buf[200];
            snprintf(buf, sizeof(buf), "%s (prelude %d): order Z %d A %d E %d B %d", k.name, prelude, ord.size() ? ord[0] : -1, ord.size() ? ord[1] : -1, ord.size() ? ord[2] : -1, ord.size() ? ord[3] : -1);
            if (!ok) { expect(false, std::string(buf) + ": a graph failed to run"); continue; }
            bool g_ok = g_in == g_ref, g_opt_ok = g_opt == g_ref;
            bool s_ok = s_in == s_ref, s_opt_ok = s_opt == s_ref;
            expect(g_ok && s_ok, std::string(buf) + ", model order == CPU");
            expect(g_opt_ok && s_opt_ok, std::string(buf) + ", after graph_optimize == CPU");
        }
    }
    ggml_backend_free(cpu);
    ggml_backend_free(be);
    printf("test-vk-rs-order: %s\n", fails ? "FAILED" : "OK");
    return fails ? 1 : 0;
}
