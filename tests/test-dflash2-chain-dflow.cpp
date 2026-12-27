#include "arg.h"
#include "common.h"
#include "speculative.h"
#include "llama-batch.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <set>
#include <string>
#include <unordered_set>
#include <vector>

static int g_failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
        g_failures++; \
    } \
} while (0)

// Build a synthetic DFlash2 selector lattice block of size B with top_k candidates per slot.
// Slot i (1..B-1) has token IDs = token_base + i*100 + k.
// Score for transition prev_k -> k is peaked at k == 0 (greedy spine) with margin `lead_gap`,
// plus a competitive second branch at k == 1 (margin `second_gap`).
static common_speculative_dflash2_lattice_block make_synthetic_block(
        int32_t block_size,
        int32_t top_k,
        int32_t token_base,
        float   lead_gap,
        float   second_gap) {
    common_speculative_dflash2_lattice_block blk;
    blk.n_block_tokens = block_size;
    blk.top_k          = top_k;
    blk.row_stride     = top_k + top_k * top_k;
    blk.data.assign((size_t) block_size * (size_t) blk.row_stride, 0.0f);

    for (int32_t slot = 1; slot < block_size; ++slot) {
        float * row = blk.data.data() + (size_t) slot * (size_t) blk.row_stride;
        for (int32_t k = 0; k < top_k; ++k) {
            row[k] = (float) (token_base + slot * 100 + k);
        }
        for (int32_t pk = 0; pk < top_k; ++pk) {
            float * scores = row + top_k + (size_t) pk * (size_t) top_k;
            for (int32_t k = 0; k < top_k; ++k) {
                if (k == 0) {
                    scores[k] = lead_gap;
                } else if (k == 1) {
                    scores[k] = second_gap;
                } else {
                    scores[k] = -4.0f - (float) k;
                }
            }
        }
    }
    return blk;
}

static bool is_ancestor(const common_speculative_verify_tree & tree, int32_t anc, int32_t node) {
    int32_t cur = node;
    while (cur >= 0) {
        if (cur == anc) {
            return true;
        }
        cur = tree.parents[(size_t) cur];
    }
    return false;
}

static void verify_tree_invariants(
        const common_speculative_verify_tree & tree,
        llama_token                            expected_root,
        int32_t                                max_nodes) {
    CHECK(!tree.empty(), "tree must not be empty");
    CHECK(tree.tokens.size() == tree.parents.size(), "tokens/parents size mismatch");
    CHECK(tree.tokens.size() == tree.depths.size(), "tokens/depths size mismatch");
    CHECK((int32_t) tree.tokens.size() <= std::min<int32_t>(max_nodes, GGML_TREE_MAX_NODES),
            "tree size exceeds max_nodes / GGML_TREE_MAX_NODES");
    CHECK(tree.tokens[0] == expected_root, "root token mismatch");
    CHECK(tree.parents[0] == -1, "root parent must be -1");
    CHECK(tree.depths[0] == 0, "root depth must be 0");

    std::set<std::pair<int32_t, llama_token>> seen;
    for (size_t u = 1; u < tree.tokens.size(); ++u) {
        const int32_t p = tree.parents[u];
        CHECK(p >= 0 && (size_t) p < u, "strict topological order parents[u] < u violated");
        CHECK(tree.depths[u] == tree.depths[(size_t) p] + 1, "depth[u] != depth[parent[u]] + 1");
        CHECK(tree.depths[u] >= tree.depths[u - 1], "BFS monotonic depth order violated");
        CHECK(seen.insert({ p, tree.tokens[u] }).second, "duplicate sibling (parent, token)");
    }
}

static void test_non_recurrent_tree_caps() {
    // Pure-KV / iSWA target: unlocked up to GGML_TREE_MAX_NODES (128) and arbitrary depth
    {
        const auto b64 = common_speculative_compute_suffix_tree_budget(
                /*tgt_is_recurrent=*/false, /*max_tree_nodes=*/64, /*n_nodes_cur=*/32, /*max_depth_cur=*/15, /*dp_n_max=*/128);
        CHECK(b64.tree_cap == 64, "pure-KV tree_cap should be 64");
        CHECK(b64.k_rem == 32, "pure-KV k_rem should be 32");
        CHECK(b64.k_rem_d == 32, "pure-KV k_rem_d should not be capped at depth 15");

        const auto b128 = common_speculative_compute_suffix_tree_budget(
                /*tgt_is_recurrent=*/false, /*max_tree_nodes=*/256, /*n_nodes_cur=*/48, /*max_depth_cur=*/30, /*dp_n_max=*/256);
        CHECK(b128.tree_cap == GGML_TREE_MAX_NODES, "pure-KV tree_cap should clamp at GGML_TREE_MAX_NODES");
        CHECK(b128.k_rem == GGML_TREE_MAX_NODES - 48, "pure-KV k_rem at 128");
        CHECK(b128.k_rem_d == GGML_TREE_MAX_NODES - 48, "pure-KV arbitrary depth allowed past 30");
    }

    // Recurrent / hybrid target: preserves 32-node and depth-15 caps
    {
        const auto r1 = common_speculative_compute_suffix_tree_budget(
                /*tgt_is_recurrent=*/true, /*max_tree_nodes=*/64, /*n_nodes_cur=*/20, /*max_depth_cur=*/12, /*dp_n_max=*/128);
        CHECK(r1.tree_cap == 32, "recurrent tree_cap must stay <= 32");
        CHECK(r1.k_rem == 12, "recurrent k_rem == 32 - 20");
        CHECK(r1.k_rem_d == 3, "recurrent depth cap must limit k_rem_d to 15 - 12 = 3");

        const auto r2 = common_speculative_compute_suffix_tree_budget(
                /*tgt_is_recurrent=*/true, /*max_tree_nodes=*/64, /*n_nodes_cur=*/20, /*max_depth_cur=*/15, /*dp_n_max=*/128);
        CHECK(r2.k_rem_d == 0, "recurrent target at depth 15 must have k_rem_d == 0");
    }
}

static void test_dflash2_tail_gate_and_stitched_trees() {
    // High-confidence block: lead_gap=4.0, second_gap=0.0 -> p_best ~= 0.98 per slot, 0.98^15 ~= 0.74 >= 0.15
    const auto hi_b0 = make_synthetic_block(16, 4, 10000, 4.0f, 0.0f);
    std::vector<llama_token> g0;
    const float p_tail_hi = common_speculative_dflash2_greedy_tail_prob(hi_b0, 1.0f, &g0);
    CHECK(g0.size() == 15, "Block 0 greedy spine should have 15 tokens");
    CHECK(p_tail_hi >= 0.50f && p_tail_hi <= 1.0f, "High-confidence block P_tail should pass default 0.15 gate");

    // Low-confidence block: lead_gap=0.3, second_gap=0.2 -> p_best ~= 0.52 per slot, 0.52^15 ~= 5e-5 < 0.15
    const auto lo_b0 = make_synthetic_block(16, 4, 10000, 0.3f, 0.2f);
    const float p_tail_lo = common_speculative_dflash2_greedy_tail_prob(lo_b0, 1.0f);
    CHECK(p_tail_lo < 0.15f, "Low-confidence block P_tail should be gated off (< 0.15)");

    // 2-block stitched DDTree-48 & DDTree-64
    const auto hi_b1 = make_synthetic_block(16, 4, 20000, 3.8f, 0.5f);
    {
        std::vector<common_speculative_dflash2_lattice_block> blks = { hi_b0, hi_b1 };
        std::vector<float>   cum_probs;
        std::vector<int32_t> attach_nodes;
        const auto tree = common_speculative_build_stitched_dflash2_tree(
                /*id_last=*/42, blks, /*max_nodes=*/64, /*max_depth=*/30, 1.0f, &cum_probs, &attach_nodes);

        verify_tree_invariants(tree, 42, 64);
        CHECK(tree.tokens.size() >= 31 && tree.tokens.size() <= 64, "2-block stitched DDTree-64 size check");
        CHECK(tree.depths.back() == 30, "2-block stitched DDTree-64 should reach depth 30");
        CHECK(attach_nodes.size() == 2, "attach_nodes should have 2 entries");
        CHECK(attach_nodes[0] == 0, "attach_nodes[0] must be root 0");
        CHECK(attach_nodes[1] > 0 && (size_t) attach_nodes[1] < tree.tokens.size(), "attach_nodes[1] valid");
        CHECK(tree.depths[(size_t) attach_nodes[1]] == 15, "attach_nodes[1] must lie at depth 15");
        CHECK(tree.tokens[(size_t) attach_nodes[1]] == g0.back(), "attach_nodes[1] must be Block 0 deepest greedy leaf");

        int n_blk1_nodes = 0;
        for (size_t u = 1; u < tree.tokens.size(); ++u) {
            if (tree.depths[u] > 15) {
                n_blk1_nodes++;
                CHECK(is_ancestor(tree, attach_nodes[1], (int32_t) u),
                        "Every Block 2 node (depth > 15) must descend strictly from attach_node[1]");
            }
        }
        CHECK(n_blk1_nodes >= 15, "Block 2 must contribute at least its 15-node spine");
    }

    // 4-block stitched DDTree-128 (depth up to 60!)
    const auto hi_b2 = make_synthetic_block(16, 4, 30000, 3.6f, 0.2f);
    const auto hi_b3 = make_synthetic_block(16, 4, 40000, 3.5f, 0.2f);
    {
        std::vector<common_speculative_dflash2_lattice_block> blks = { hi_b0, hi_b1, hi_b2, hi_b3 };
        std::vector<float>   cum_probs;
        std::vector<int32_t> attach_nodes;
        const auto tree = common_speculative_build_stitched_dflash2_tree(
                /*id_last=*/77, blks, /*max_nodes=*/128, /*max_depth=*/60, 1.0f, &cum_probs, &attach_nodes);

        verify_tree_invariants(tree, 77, 128);
        CHECK(tree.tokens.size() >= 61 && tree.tokens.size() <= 128, "4-block stitched DDTree-128 size check");
        CHECK(tree.depths.back() == 60, "4-block stitched DDTree-128 should reach depth 60");
        CHECK(attach_nodes.size() == 4, "attach_nodes should have 4 entries");
        for (int b = 1; b < 4; ++b) {
            CHECK(attach_nodes[(size_t) b] > 0, "attach_node[b] valid for 4-block chain");
            CHECK(tree.depths[(size_t) attach_nodes[(size_t) b]] == b * 15, "attach_node[b] depth == b * 15");
            for (size_t u = 1; u < tree.tokens.size(); ++u) {
                if (tree.depths[u] > b * 15) {
                    CHECK(is_ancestor(tree, attach_nodes[(size_t) b], (int32_t) u),
                            "Node past block boundary must descend strictly from attach_node[b]");
                }
            }
        }
    }
}

static void test_dflow_row_selection_and_scale() {
    // Construct a small tree:
    //   0 (root) -> 1 (d1), 2 (d1)
    //   1        -> 3 (d2), 4 (d2)
    //   2        -> 5 (d2)
    //   3        -> 6 (d3), 7 (d3)
    //   4        -> 8 (d3)
    common_speculative_verify_tree tree;
    tree.tokens  = { 10, 11, 12, 13, 14, 15, 16, 17, 18 };
    tree.parents = { -1,  0,  0,  1,  1,  2,  3,  3,  4 };
    tree.depths  = {  0,  1,  1,  2,  2,  2,  3,  3,  3 };

    // Accepted path: 0 -> 1 (diverged at node 1; highest-priority rejected continuation spine is 3 -> 6)
    const std::vector<int32_t> path_nodes = { 0, 1 };
    const std::vector<int32_t> batch_rows = { 100, 101, 102, 103, 104, 105, 106, 107, 108 };
    const int32_t batch_off = 100;

    // Must walk strictly the highest-priority rejected continuation spine descending from diverge (3 -> 6),
    // with 1 row per depth for exact pos_next + k RoPE alignment and zero stale siblings.
    const auto rows = common_speculative_select_dflow_rows(tree, path_nodes, batch_rows, batch_off, 4);
    CHECK(rows.size() == 2, "DFlow continuation spine from node 1 must have length 2 (nodes 3 -> 6)");
    CHECK(rows[0] == 3 && rows[1] == 6, "DFlow must select strict rejected continuation spine 3 -> 6");

    // Verify NO accepted path node is ever included
    std::unordered_set<int32_t> acc_set = { 0, 1 };
    for (int32_t r : rows) {
        CHECK(acc_set.find(r) == acc_set.end(), "Accepted path row must never be relayed as rejected");
    }

    // DFlow scale API & llama_ubatch unset sentinel (< 0.0f)
    llama_ubatch ub{};
    CHECK(ub.dflow_scale < 0.0f, "llama_ubatch::dflow_scale default must be unset sentinel (< 0.0f)");
    CHECK(std::fabs(llama_dflash_get_dflow_scale() - 1.0f) < 1e-6f, "default thread-local dflow_scale must be 1.0f");

    llama_dflash_set_dflow_scale(0.35f);
    CHECK(std::fabs(llama_dflash_get_dflow_scale() - 0.35f) < 1e-6f, "dflow_scale setter/getter");

    llama_dflash_set_dflow_scale(-1.0f);
    CHECK(std::fabs(llama_dflash_get_dflow_scale() - 1.0f) < 1e-6f, "negative dflow_scale resets safely to 1.0f");

    llama_dflash_set_dflow_scale(std::numeric_limits<float>::quiet_NaN());
    CHECK(std::fabs(llama_dflash_get_dflow_scale() - 1.0f) < 1e-6f, "NaN dflow_scale resets safely to 1.0f");

    // Per-batch allow_pos_overlap flag defaults false and resets on clear()
    llama_batch_ext bext(8, 0, 0, 1, nullptr, 1024, 1);
    CHECK(!bext.allow_pos_overlap, "llama_batch_ext::allow_pos_overlap default must be false");
    llama_batch_ext_set_allow_pos_overlap(&bext, true);
    CHECK(bext.allow_pos_overlap, "llama_batch_ext_set_allow_pos_overlap sets flag");
    bext.clear();
    CHECK(!bext.allow_pos_overlap, "llama_batch_ext::clear resets allow_pos_overlap to false");
}

static void test_cli_flags() {
    common_params params;
    std::vector<std::string> args = {
        "test-prog",
        "-m", "dummy.gguf",
        "--spec-dflash2-blocks", "3",
        "--spec-dflash2-chain-p-min", "0.22",
        "--spec-dflow",
        "--spec-dflow-max-rows", "12",
        "--spec-dflow-alpha", "0.40",
        "--spec-fly",
        "--spec-fly-entropy", "1.50",
        "--spec-fly-tau", "0.30",
        "--spec-fly-p-floor", "0.08",
        "--spec-fly-defer", "3",
        "--spec-fly-kl-budget", "2.50",
        "--spec-fly-confirm", "0",
        "--spec-fly-strict-code", "0",
        "--spec-fly-strict-think", "0",
        "--spec-fly-max-ratio", "0.20",
    };
    std::vector<char *> argv;
    for (auto & s : args) argv.push_back(s.data());

    const bool ok = common_params_parse((int) argv.size(), argv.data(), params, LLAMA_EXAMPLE_SPECULATIVE);
    CHECK(ok, "common_params_parse must accept all Track B CLI flags");
    CHECK(params.speculative.draft.dflash2_blocks == 3, "--spec-dflash2-blocks");
    CHECK(std::fabs(params.speculative.draft.dflash2_chain_p_min - 0.22f) < 1e-5f, "--spec-dflash2-chain-p-min");
    CHECK(params.speculative.draft.dflow_enabled == true, "--spec-dflow");
    CHECK(params.speculative.draft.dflow_max_rows == 12, "--spec-dflow-max-rows");
    CHECK(std::fabs(params.speculative.draft.dflow_alpha - 0.40f) < 1e-5f, "--spec-dflow-alpha");
    CHECK(params.speculative.fly.enabled == true, "--spec-fly");
    CHECK(std::fabs(params.speculative.fly.entropy_min - 1.50f) < 1e-5f, "--spec-fly-entropy");
    CHECK(std::fabs(params.speculative.fly.tau - 0.30f) < 1e-5f, "--spec-fly-tau");
    CHECK(std::fabs(params.speculative.fly.p_floor - 0.08f) < 1e-5f, "--spec-fly-p-floor");
    CHECK(params.speculative.fly.defer_window == 3, "--spec-fly-defer");
    CHECK(std::fabs(params.speculative.fly.kl_budget - 2.50f) < 1e-5f, "--spec-fly-kl-budget");
    CHECK(params.speculative.fly.confirm_next == false, "--spec-fly-confirm 0");
    CHECK(params.speculative.fly.strict_code == false, "--spec-fly-strict-code 0");
    CHECK(params.speculative.fly.strict_think == false, "--spec-fly-strict-think 0");
    CHECK(std::fabs(params.speculative.fly.max_ratio - 0.20f) < 1e-5f, "--spec-fly-max-ratio");

    // Verify --no-spec-dflow & --no-spec-fly toggle back off
    std::vector<std::string> args_off = { "test-prog", "-m", "dummy.gguf", "--spec-dflow", "--no-spec-dflow", "--spec-fly", "--no-spec-fly" };
    std::vector<char *> argv_off;
    for (auto & s : args_off) argv_off.push_back(s.data());
    common_params params_off;
    CHECK(common_params_parse((int) argv_off.size(), argv_off.data(), params_off, LLAMA_EXAMPLE_SPECULATIVE),
            "common_params_parse --no-spec-dflow / --no-spec-fly");
    CHECK(!params_off.speculative.draft.dflow_enabled, "--no-spec-dflow disables dflow");
    CHECK(!params_off.speculative.fly.enabled, "--no-spec-fly disables fly");
}

int main() {
    test_non_recurrent_tree_caps();
    test_dflash2_tail_gate_and_stitched_trees();
    test_dflow_row_selection_and_scale();
    test_cli_flags();

    if (g_failures == 0) {
        std::printf("test-dflash2-chain-dflow: ALL TESTS PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "test-dflash2-chain-dflow: %d FAILURE(S)\n", g_failures);
    return 1;
}
