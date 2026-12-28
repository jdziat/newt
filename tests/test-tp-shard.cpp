// Tests for the tensor-parallel shard plan, shard-aware GGUF loading and worker streaming
// (src/llama-tp-shard.*, llama_model_loader::tp, tp_comm::stream_tensor/recv_tensor).
//
// The loader tests need GLM_DSA_TEST_GGUF (tests/glm-dsa/make_test_gguf.py, the 4-layer F32 file);
// they print SKIP and pass without it. Everything else is self-contained.

#include "llama-tp-shard.h"
#include "llama-tp.h"
#include "llama-model-loader.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

static std::atomic<int> g_fail{0};

#define CHECK(cond, ...)                                                                      \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            fprintf(stderr, "  CHECK FAILED %s:%d: %s ", __FILE__, __LINE__, #cond);          \
            fprintf(stderr, " " __VA_ARGS__);                                                 \
            fprintf(stderr, "\n");                                                            \
            g_fail++;                                                                         \
        }                                                                                     \
    } while (0)

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ------------------------------------------------------------------------------------------------
// Independent reference slicer: walks element/block coordinates, shares no code with tp_read_shard.
// ------------------------------------------------------------------------------------------------
static std::vector<uint8_t> ref_slice(const uint8_t * d, const int64_t ne[4], ggml_type t, int dim, int64_t b, int64_t c) {
    const size_t  bs  = ggml_type_size(t);
    const int64_t bl  = ggml_blck_size(t);
    const int64_t nbk = ne[0] / bl;
    std::vector<uint8_t> out;
    for (int64_t i3 = 0; i3 < ne[3]; i3++) {
        if (dim == 3 && (i3 < b || i3 >= b + c)) continue;
        for (int64_t i2 = 0; i2 < ne[2]; i2++) {
            if (dim == 2 && (i2 < b || i2 >= b + c)) continue;
            for (int64_t i1 = 0; i1 < ne[1]; i1++) {
                if (dim == 1 && (i1 < b || i1 >= b + c)) continue;
                const uint8_t * row = d + (size_t) (((i3 * ne[2] + i2) * ne[1] + i1) * nbk) * bs;
                int64_t k0 = 0, k1 = nbk;
                if (dim == 0) {
                    k0 = b / bl;
                    k1 = (b + c) / bl;
                }
                out.insert(out.end(), row + k0 * bs, row + k1 * bs);
            }
        }
    }
    return out;
}

static tp_tensor_shape mk_shape(std::initializer_list<int64_t> ne, ggml_type t) {
    tp_tensor_shape s{};
    int             i = 0;
    for (int64_t v : ne) s.ne[i++] = v;
    for (; i < 4; i++) s.ne[i] = 1;
    s.type = t;
    return s;
}

static tp_tensor_shape shard_shape(const tp_shard & s, const tp_tensor_shape & f) {
    return tp_shard_shape(s, f);
}

// ------------------------------------------------------------------------------------------------
// test_shares_sum_to_full / split counts
// ------------------------------------------------------------------------------------------------
static void test_shares_sum_to_full() {
    printf("test_shares_sum_to_full\n");
    {   // the spec's defaults
        auto h = tp_split_counts(64, 3, {1, 1, 1}, 2);
        CHECK(h.size() == 3 && h[0] == 22 && h[1] == 22 && h[2] == 20, "heads %lld/%lld/%lld", (long long) h[0], (long long) h[1], (long long) h[2]);
        auto e = tp_split_counts(2048, 3, {1, 1, 1}, 256);
        CHECK(e[0] == 768 && e[1] == 768 && e[2] == 512, "experts");
        auto d = tp_split_counts(12288, 3, {1, 1, 1}, 256);
        CHECK(d[0] == 4096 && d[1] == 4096 && d[2] == 4096, "dense");
    }
    {   // skewed shares (largest remainder), always sums to total and is deterministic
        auto a = tp_split_counts(2048, 3, {2, 1, 1}, 256);
        CHECK(a[0] == 1024 && a[1] == 512 && a[2] == 512, "skew 2:1:1");
        auto b = tp_split_counts(2048, 3, {1, 1, 2}, 256);
        CHECK(b[0] == 512 && b[1] == 512 && b[2] == 1024, "skew 1:1:2");
        auto c = tp_split_counts(64, 3, {0.4, 0.4, 0.2}, 2);
        CHECK(c[0] + c[1] + c[2] == 64 && c[2] < c[0], "0.4/0.4/0.2");
        auto c2 = tp_split_counts(64, 3, {0.4, 0.4, 0.2}, 2);
        CHECK(c == c2, "deterministic");
        auto one = tp_split_counts(64, 1, {1}, 2);
        CHECK(one.size() == 1 && one[0] == 64, "single rank");
    }
    {   // property: random shares, totals and granules always sum to total, multiples of granule
        std::mt19937 g(7);
        for (int it = 0; it < 2000; it++) {
            int     n    = 1 + (int) (g() % 4);
            int64_t gran = (int64_t) 1 << (g() % 9);
            int64_t tot  = gran * (int64_t) (1 + g() % 300);
            std::vector<double> sh(n);
            for (auto & s : sh) s = 0.05 + (g() % 1000) / 100.0;
            auto cnt = tp_split_counts(tot, n, sh, gran);
            int64_t sum = 0;
            bool    ok  = (int) cnt.size() == n;
            for (auto v : cnt) { sum += v; ok = ok && v % gran == 0 && v >= 0; }
            CHECK(ok && sum == tot, "random it=%d n=%d tot=%lld gran=%lld", it, n, (long long) tot, (long long) gran);
        }
    }
    {   // bad input is rejected, not silently mangled
        bool threw = false;
        try { tp_split_counts(100, 3, {1, 1, 1}, 256); } catch (const std::exception &) { threw = true; }
        CHECK(threw, "total not a multiple of granule must throw");
        threw = false;
        try { tp_split_counts(256, 3, {1, 1}, 256); } catch (const std::exception &) { threw = true; }
        CHECK(threw, "shares size mismatch must throw");
    }
}

// ------------------------------------------------------------------------------------------------
// test_plan_shapes: real glm-dsa names and full-size shapes (ggml order: ne0 = inner dim)
// ------------------------------------------------------------------------------------------------
struct plan_case {
    std::string       name;
    tp_tensor_shape   full;
    // expected: kind, dim, per-rank counts on that dim (empty = replicated)
    tp_split          kind;
    int               dim;
    std::vector<int64_t> counts;
    bool              rank0_only = false;
};

static void check_plan(const plan_case & pc, const std::vector<double> & shares) {
    const int n = (int) shares.size();
    int64_t   covered = 0;
    for (int r = 0; r < n; r++) {
        tp_shard s;
        try {
            s = tp_plan_shard(pc.name, pc.full, r, shares, pc.full.type);
        } catch (const std::exception & e) {
            CHECK(false, "%s rank %d threw: %s", pc.name.c_str(), r, e.what());
            return;
        }
        if (pc.rank0_only) {
            CHECK(s.absent == (r != 0), "%s rank %d absent=%d", pc.name.c_str(), r, (int) s.absent);
            continue;
        }
        if (pc.counts.empty()) {
            CHECK(s.kind == tp_split::NONE && !s.absent, "%s must be replicated", pc.name.c_str());
            tp_tensor_shape ss = shard_shape(s, pc.full);
            for (int i = 0; i < 4; i++) CHECK(ss.ne[i] == pc.full.ne[i], "%s replicated shape", pc.name.c_str());
            continue;
        }
        CHECK(s.kind == pc.kind, "%s kind", pc.name.c_str());
        CHECK(s.dim == pc.dim, "%s dim %d != %d", pc.name.c_str(), s.dim, pc.dim);
        CHECK(s.count == pc.counts[r], "%s rank %d count %lld != %lld", pc.name.c_str(), r, (long long) s.count, (long long) pc.counts[r]);
        CHECK(s.begin == covered, "%s rank %d begin %lld != %lld (gap/overlap)", pc.name.c_str(), r, (long long) s.begin, (long long) covered);
        CHECK(s.full_dim == pc.full.ne[pc.dim], "%s full_dim", pc.name.c_str());
        covered += s.count;
        tp_tensor_shape ss = shard_shape(s, pc.full);
        for (int i = 0; i < 4; i++) {
            if (i == pc.dim) CHECK(ss.ne[i] == pc.counts[r], "%s shard ne[%d]", pc.name.c_str(), i);
            else CHECK(ss.ne[i] == pc.full.ne[i], "%s shard ne[%d] must be unchanged", pc.name.c_str(), i);
        }
    }
    if (!pc.rank0_only && !pc.counts.empty()) {
        CHECK(covered == pc.full.ne[pc.dim], "%s shards do not tile the full dim: %lld vs %lld", pc.name.c_str(), (long long) covered, (long long) pc.full.ne[pc.dim]);
    }
}

static void test_plan_shapes() {
    printf("test_plan_shapes\n");
    const ggml_type F = GGML_TYPE_F32, Q = GGML_TYPE_Q4_K, Q6 = GGML_TYPE_Q6_K;
    const int64_t H = 22, H2 = 22, H3 = 20;
    // 288 experts, full-size production shapes, plus the 4-layer fixture's 16-expert shapes
    std::vector<plan_case> cases;
    auto add = [&](const char * n, tp_tensor_shape f, tp_split k, int dim, std::vector<int64_t> c, bool r0 = false) {
        cases.push_back({n, f, k, dim, c, r0});
    };
    for (ggml_type t : {F, Q, Q6}) {
        const char * tn = t == F ? "F32" : t == Q ? "Q4_K" : "Q6_K";
        (void) tn;
        // KDA layer (blk.0): head_dim 128, 64 heads
        add("blk.0.attn_q.weight",        mk_shape({4096, 8192}, t), tp_split::HEADS, 1, {H * 128, H2 * 128, H3 * 128});
        add("blk.0.attn_k.weight",        mk_shape({4096, 8192}, t), tp_split::HEADS, 1, {H * 128, H2 * 128, H3 * 128});
        add("blk.0.attn_v.weight",        mk_shape({4096, 8192}, t), tp_split::HEADS, 1, {H * 128, H2 * 128, H3 * 128});
        add("blk.0.attn_output.weight",   mk_shape({8192, 4096}, t), tp_split::HEADS, 0, {H * 128, H2 * 128, H3 * 128});
        add("blk.0.ssm_f_b.weight",       mk_shape({128, 8192}, t), tp_split::HEADS, 1, {H * 128, H2 * 128, H3 * 128});
        add("blk.0.ssm_g_b.weight",       mk_shape({128, 8192}, t), tp_split::HEADS, 1, {H * 128, H2 * 128, H3 * 128});
        add("blk.0.ssm_beta.weight",      mk_shape({4096, 64}, t), tp_split::HEADS, 1, {H, H2, H3});
        add("blk.0.ssm_f_a.weight",       mk_shape({4096, 128}, t), tp_split::NONE, 0, {});
        add("blk.0.ssm_g_a.weight",       mk_shape({4096, 128}, t), tp_split::NONE, 0, {});
        // dense MLP (layers 0-2)
        add("blk.1.ffn_gate.weight",      mk_shape({4096, 12288}, t), tp_split::COL, 1, {4096, 4096, 4096});
        add("blk.1.ffn_up.weight",        mk_shape({4096, 12288}, t), tp_split::COL, 1, {4096, 4096, 4096});
        add("blk.1.ffn_down.weight",      mk_shape({12288, 4096}, t), tp_split::ROW, 0, {4096, 4096, 4096});
        // DSA layer (blk.3, 64 heads of 256)
        add("blk.3.attn_q_b.weight",      mk_shape({1536, 16384}, t), tp_split::HEADS, 1, {H * 256, H2 * 256, H3 * 256});
        add("blk.3.attn_kv_b.weight",     mk_shape({512, 32768}, t), tp_split::HEADS, 1, {H * 512, H2 * 512, H3 * 512});
        add("blk.3.attn_output.weight",   mk_shape({16384, 4096}, t), tp_split::HEADS, 0, {H * 256, H2 * 256, H3 * 256});
        add("blk.3.attn_q_a.weight",      mk_shape({4096, 1536}, t), tp_split::NONE, 0, {});
        add("blk.3.attn_kv_a_mqa.weight", mk_shape({4096, 512}, t), tp_split::NONE, 0, {});
        add("blk.3.indexer.attn_q_b.weight", mk_shape({1536, 4096}, t), tp_split::NONE, 0, {});
        add("blk.3.indexer.attn_k.weight", mk_shape({4096, 128}, t), tp_split::NONE, 0, {});
        add("blk.3.indexer.proj.weight",  mk_shape({4096, 32}, t), tp_split::NONE, 0, {});
        add("blk.3.ffn_gate_inp.weight",  mk_shape({4096, 288}, t), tp_split::NONE, 0, {});
        // MoE: 288 stacked experts
        add("blk.3.ffn_gate_exps.weight", mk_shape({4096, 2048, 288}, t), tp_split::EXPERT_FF, 1, {768, 768, 512});
        add("blk.3.ffn_up_exps.weight",   mk_shape({4096, 2048, 288}, t), tp_split::EXPERT_FF, 1, {768, 768, 512});
        add("blk.3.ffn_down_exps.weight", mk_shape({2048, 4096, 288}, t), tp_split::EXPERT_FF, 0, {768, 768, 512});
        add("blk.3.ffn_gate_shexp.weight", mk_shape({4096, 2048}, t), tp_split::COL, 1, {768, 768, 512});
        add("blk.3.ffn_up_shexp.weight",  mk_shape({4096, 2048}, t), tp_split::COL, 1, {768, 768, 512});
        add("blk.3.ffn_down_shexp.weight", mk_shape({2048, 4096}, t), tp_split::ROW, 0, {768, 768, 512});
        // head: vocab split
        add("output.weight",              mk_shape({4096, 154880}, t), tp_split::VOCAB, 1, {51712, 51712, 51456});
    }
    // always-F32 small tensors
    add("blk.0.ssm_a",                 mk_shape({1, 64, 1, 1}, F), tp_split::HEADS, 1, {H, H2, H3});
    add("blk.0.ssm_dt.bias",           mk_shape({8192}, F), tp_split::HEADS, 0, {H * 128, H2 * 128, H3 * 128});
    add("blk.0.ssm_conv1d_q.weight",   mk_shape({4, 1, 8192, 1}, F), tp_split::HEADS, 2, {H * 128, H2 * 128, H3 * 128});
    add("blk.0.ssm_conv1d_k.weight",   mk_shape({4, 1, 8192, 1}, F), tp_split::HEADS, 2, {H * 128, H2 * 128, H3 * 128});
    add("blk.0.ssm_conv1d_v.weight",   mk_shape({4, 1, 8192, 1}, F), tp_split::HEADS, 2, {H * 128, H2 * 128, H3 * 128});
    add("blk.0.ssm_norm.weight",       mk_shape({128}, F), tp_split::NONE, 0, {});
    add("blk.0.attn_norm.weight",      mk_shape({4096}, F), tp_split::NONE, 0, {});
    add("blk.0.ffn_norm.weight",       mk_shape({4096}, F), tp_split::NONE, 0, {});
    add("blk.0.hc_attn_base",          mk_shape({24}, F), tp_split::NONE, 0, {});
    add("blk.0.hc_attn_fn",            mk_shape({16384, 24}, F), tp_split::NONE, 0, {});
    add("blk.0.hc_attn_scale",         mk_shape({3}, F), tp_split::NONE, 0, {});
    add("blk.0.hc_ffn_base",           mk_shape({24}, F), tp_split::NONE, 0, {});
    add("blk.0.hc_ffn_fn",             mk_shape({16384, 24}, F), tp_split::NONE, 0, {});
    add("blk.0.hc_ffn_scale",          mk_shape({3}, F), tp_split::NONE, 0, {});
    add("blk.3.exp_probs_b.bias",      mk_shape({288}, F), tp_split::NONE, 0, {});
    add("blk.3.attn_q_a_norm.weight",  mk_shape({1536}, F), tp_split::NONE, 0, {});
    add("blk.3.attn_kv_a_norm.weight", mk_shape({512}, F), tp_split::NONE, 0, {});
    add("blk.3.indexer.k_norm.weight", mk_shape({128}, F), tp_split::NONE, 0, {});
    add("blk.3.indexer.k_norm.bias",   mk_shape({128}, F), tp_split::NONE, 0, {});
    add("blk.3.indexer.kpool_ape",     mk_shape({128, 4}, F), tp_split::NONE, 0, {});
    add("blk.3.indexer.kpool_gate",    mk_shape({4096, 128}, F), tp_split::NONE, 0, {});
    add("output_norm.weight",          mk_shape({4096}, F), tp_split::NONE, 0, {});
    add("token_embd.weight",           mk_shape({4096, 154880}, Q), tp_split::NONE, 0, {}, true);

    for (const auto & pc : cases) {
        check_plan(pc, {1, 1, 1});
    }
    // the 16-expert fixture shapes (F32): 4-layer fixture tensor names from the GGUF
    check_plan({"blk.3.ffn_gate_exps.weight", mk_shape({4096, 2048, 16}, F), tp_split::EXPERT_FF, 1, {768, 768, 512}}, {1, 1, 1});
    check_plan({"blk.3.ffn_down_exps.weight", mk_shape({2048, 4096, 16}, F), tp_split::EXPERT_FF, 0, {768, 768, 512}}, {1, 1, 1});
    // custom shares move the heads (granule 2) and the experts (granule 256)
    check_plan({"blk.0.attn_q.weight", mk_shape({4096, 8192}, F), tp_split::HEADS, 1, {32 * 128, 16 * 128, 16 * 128}}, {2, 1, 1});
    check_plan({"blk.3.ffn_down_exps.weight", mk_shape({2048, 4096, 288}, Q), tp_split::EXPERT_FF, 0, {1024, 512, 512}}, {2, 1, 1});
    // single rank = everything replicated
    {
        tp_shard s = tp_plan_shard("blk.0.attn_q.weight", mk_shape({4096, 8192}, F), 0, {1.0}, F);
        CHECK(s.kind == tp_split::NONE && !s.absent, "n_ranks=1 plan must be NONE");
        s = tp_plan_shard("token_embd.weight", mk_shape({4096, 154880}, F), 0, {1.0}, F);
        CHECK(s.kind == tp_split::NONE && !s.absent, "n_ranks=1 embedding must be present");
    }
    // unknown names are replicated (safe default)
    {
        tp_shard s = tp_plan_shard("blk.2.something_new.weight", mk_shape({64, 64}, F), 1, {1, 1, 1}, F);
        CHECK(s.kind == tp_split::NONE && !s.absent, "unknown name must replicate");
    }
}

// ------------------------------------------------------------------------------------------------
// test_read_shard_byte_identical
// ------------------------------------------------------------------------------------------------
static std::vector<uint8_t> make_tensor_bytes(const tp_tensor_shape & s, uint32_t seed) {
    const int64_t nrows = s.ne[1] * s.ne[2] * s.ne[3];
    std::mt19937  g(seed);
    std::uniform_real_distribution<float> d(-2.f, 2.f);
    if (s.type == GGML_TYPE_F32) {
        std::vector<uint8_t> out((size_t) ggml_row_size(s.type, s.ne[0]) * nrows);
        float * f = (float *) out.data();
        for (size_t i = 0; i < out.size() / 4; i++) f[i] = d(g);
        return out;
    }
    std::vector<float> src((size_t) s.ne[0] * nrows);
    for (auto & v : src) v = d(g);
    ggml_quantize_init(s.type);
    std::vector<uint8_t> out((size_t) ggml_row_size(s.type, s.ne[0]) * nrows);
    ggml_quantize_chunk(s.type, src.data(), out.data(), 0, nrows, s.ne[0], nullptr);
    return out;
}

static void test_read_shard_byte_identical() {
    printf("test_read_shard_byte_identical\n");
    struct rc {
        const char * name;
        tp_tensor_shape full;
        int n_head;
    };
    // small shapes that exercise every split kind; head tensors use n_head = 8 so head width is 128
    std::vector<rc> cs = {
        {"blk.0.attn_q.weight",        mk_shape({512, 1024}, GGML_TYPE_F32), 8},     // HEADS dim1
        {"blk.0.attn_q.weight",        mk_shape({512, 1024}, GGML_TYPE_Q4_K), 8},
        {"blk.0.attn_output.weight",   mk_shape({1024, 96}, GGML_TYPE_F32), 8},      // HEADS dim0 (strided rows)
        {"blk.0.attn_output.weight",   mk_shape({2048, 40}, GGML_TYPE_Q4_K), 8},     // 8 heads of 256: strided, block aligned
        {"blk.0.attn_output.weight",   mk_shape({2048, 40}, GGML_TYPE_Q6_K), 8},
        {"blk.3.ffn_down_exps.weight", mk_shape({2048, 64, 5}, GGML_TYPE_Q4_K), 8},  // EXPERT_FF dim0, stacked
        {"blk.3.ffn_down_exps.weight", mk_shape({2048, 64, 5}, GGML_TYPE_Q6_K), 8},
        {"blk.3.ffn_down_exps.weight", mk_shape({2048, 64, 5}, GGML_TYPE_F32), 8},
        {"blk.3.ffn_gate_exps.weight", mk_shape({256, 2048, 5}, GGML_TYPE_Q4_K), 8}, // EXPERT_FF dim1, per-expert slabs
        {"blk.3.ffn_up_exps.weight",   mk_shape({256, 2048, 5}, GGML_TYPE_F32), 8},
        {"blk.1.ffn_down.weight",      mk_shape({12288, 16}, GGML_TYPE_Q4_K), 8},    // ROW dense
        {"blk.1.ffn_gate.weight",      mk_shape({256, 12288}, GGML_TYPE_Q6_K), 8},   // COL dense
        {"blk.0.ssm_conv1d_q.weight",  mk_shape({4, 1, 1024, 1}, GGML_TYPE_F32), 8}, // HEADS dim2
        {"blk.0.ssm_a",                mk_shape({1, 64, 1, 1}, GGML_TYPE_F32), 64},  // HEADS dim1 tiny
        {"blk.0.ssm_dt.bias",          mk_shape({1024}, GGML_TYPE_F32), 8},          // HEADS dim0 1-D
        {"output.weight",              mk_shape({256, 5000}, GGML_TYPE_Q6_K), 8},    // VOCAB
        {"blk.0.attn_norm.weight",     mk_shape({512}, GGML_TYPE_F32), 8},           // replicated
    };
    const std::vector<std::vector<double>> share_sets = {{1, 1, 1}, {2, 1, 1}, {1, 3, 2}};
    int ncase = 0;
    for (const auto & c : cs) {
        std::vector<uint8_t> data = make_tensor_bytes(c.full, 1234 + ncase++);
        // memory source at a non-zero base (mimics the GGUF data offset) and a FILE source
        const size_t base = 96;
        std::vector<uint8_t> file_bytes(base, 0xAB);
        file_bytes.insert(file_bytes.end(), data.begin(), data.end());
        const std::string tmp = "/tmp/test-tp-shard-src.bin";
        {
            FILE * f = fopen(tmp.c_str(), "wb");
            fwrite(file_bytes.data(), 1, file_bytes.size(), f);
            fclose(f);
        }
        for (const auto & shares : share_sets) {
            for (int r = 0; r < 3; r++) {
                tp_shard sh;
                // {1,3,2} over 8 granules is 1/4/3; a 4-granule tensor (heads) is 1/2/1: never empty
                try {
                    sh = tp_plan_shard(c.name, c.full, r, shares, c.full.type, c.n_head);
                } catch (const std::exception & e) {
                    CHECK(false, "%s plan threw: %s", c.name, e.what());
                    continue;
                }
                std::vector<uint8_t> ref;
                if (sh.kind == tp_split::NONE) {
                    ref = data;
                } else {
                    ref = ref_slice(data.data(), c.full.ne, c.full.type, sh.dim, sh.begin, sh.count);
                }
                tp_tensor_shape ss = tp_shard_shape(sh, c.full);
                CHECK(tp_shard_nbytes(sh, c.full) == ref.size(), "%s nbytes %zu vs ref %zu", c.name, tp_shard_nbytes(sh, c.full), ref.size());
                CHECK(ggml_row_size(ss.type, ss.ne[0]) * ss.ne[1] * ss.ne[2] * ss.ne[3] == ref.size(), "%s shard shape bytes", c.name);

                std::vector<uint8_t> got(ref.size() + 16, 0x5A);
                tp_mem_source        ms(file_bytes.data(), file_bytes.size());
                size_t               n = tp_read_shard(ms, base, sh, c.full, got.data(), c.name, r);
                CHECK(n == ref.size(), "%s rank %d returned %zu want %zu", c.name, r, n, ref.size());
                CHECK(memcmp(got.data(), ref.data(), ref.size()) == 0, "%s %s rank %d shares[0]=%g: bytes differ (mem)", c.name, ggml_type_name(c.full.type), r, shares[0]);
                bool guard_ok = true;
                for (size_t i = ref.size(); i < got.size(); i++) guard_ok = guard_ok && got[i] == 0x5A;
                CHECK(guard_ok, "%s wrote past the shard end", c.name);

                {
                    FILE * f = fopen(tmp.c_str(), "rb");
                    tp_file_source fs(f);
                    std::vector<uint8_t> got2(ref.size() + 1);
                    size_t n2 = tp_read_shard(fs, base, sh, c.full, got2.data(), c.name, r);
                    CHECK(n2 == ref.size() && memcmp(got2.data(), ref.data(), ref.size()) == 0, "%s rank %d bytes differ (file)", c.name, r);
                    fclose(f);
                }
                // the visitor (used for streaming) produces the same bytes, in order
                {
                    tp_mem_source        ms2(file_bytes.data(), file_bytes.size());
                    std::vector<uint8_t> acc;
                    bool ok = tp_visit_shard(ms2, base, sh, c.full, [&](const void * p, size_t m) {
                        acc.insert(acc.end(), (const uint8_t *) p, (const uint8_t *) p + m);
                        return true;
                    }, c.name, r);
                    CHECK(ok && acc == ref, "%s rank %d visitor bytes differ", c.name, r);
                }
            }
        }
        remove(tmp.c_str());
    }
    // the shards of every split tensor tile the whole tensor: F32 values equal their linear index, so the union of
    // the three ranks' shards must be every index exactly once (no gap, no overlap), for every split kind
    {
        struct tc { const char * name; tp_tensor_shape full; int n_head; };
        std::vector<tc> tiles = {
            {"blk.3.ffn_gate_exps.weight", mk_shape({64, 2048, 5}, GGML_TYPE_F32), 8},
            {"blk.3.ffn_down_exps.weight", mk_shape({2048, 64, 5}, GGML_TYPE_F32), 8},
            {"blk.0.attn_output.weight",   mk_shape({1024, 37}, GGML_TYPE_F32), 8},
            {"blk.0.attn_q.weight",        mk_shape({33, 1024}, GGML_TYPE_F32), 8},
            {"blk.0.ssm_conv1d_k.weight",  mk_shape({4, 1, 1024, 1}, GGML_TYPE_F32), 8},
            {"blk.1.ffn_gate.weight",      mk_shape({17, 12288}, GGML_TYPE_F32), 8},
            {"output.weight",              mk_shape({9, 5000}, GGML_TYPE_F32), 8},
        };
        for (const auto & t : tiles) {
            const size_t n = (size_t) (t.full.ne[0] * t.full.ne[1] * t.full.ne[2] * t.full.ne[3]);
            std::vector<float> idx(n);
            for (size_t i = 0; i < n; i++) idx[i] = (float) i; // exact in F32 below 2^24
            std::vector<int> seen(n, 0);
            for (const auto & shares : share_sets) {
                std::fill(seen.begin(), seen.end(), 0);
                for (int r = 0; r < 3; r++) {
                    tp_shard sh = tp_plan_shard(t.name, t.full, r, shares, t.full.type, t.n_head);
                    std::vector<float> got(tp_shard_nbytes(sh, t.full) / 4);
                    tp_mem_source ms(idx.data(), n * 4);
                    tp_read_shard(ms, 0, sh, t.full, got.data(), t.name, r);
                    for (float v : got) seen[(size_t) v]++;
                }
                bool exact = true;
                for (size_t i = 0; i < n; i++) exact = exact && seen[i] == 1;
                CHECK(exact, "%s shares[0]=%g: shards do not tile the tensor exactly once", t.name, shares[0]);
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------
// test_alignment_assert
// ------------------------------------------------------------------------------------------------
static void test_alignment_assert() {
    printf("test_alignment_assert\n");
    // Q8_0 (block 32): 4 heads of 24 elements, row of 96 = 3 blocks. Two ranks: 48 elements each is not a multiple of 32.
    {
        bool        threw = false;
        std::string msg;
        try {
            tp_plan_shard("blk.0.attn_output.weight", mk_shape({96, 16}, GGML_TYPE_Q8_0), 0, {1, 1}, GGML_TYPE_Q8_0, 4);
        } catch (const std::exception & e) {
            threw = true;
            msg   = e.what();
        }
        CHECK(threw, "misaligned ROW split must throw");
        CHECK(msg.find("blk.0.attn_output.weight") != std::string::npos, "message names tensor: %s", msg.c_str());
        CHECK(msg.find("rank 0") != std::string::npos, "message names rank: %s", msg.c_str());
        CHECK(msg.find("dim 0") != std::string::npos, "message names dim: %s", msg.c_str());
        CHECK(msg.find("32") != std::string::npos, "message names block size: %s", msg.c_str());
    }
    // the same at the reader: a hand-built misaligned shard is refused before any I/O
    {
        tp_tensor_shape full = mk_shape({512, 8}, GGML_TYPE_Q4_K);
        auto            data = make_tensor_bytes(full, 3);
        tp_mem_source   ms(data.data(), data.size());
        tp_shard        bad;
        bad.kind = tp_split::ROW; bad.dim = 0; bad.begin = 100; bad.count = 256; bad.full_dim = 512;
        std::vector<uint8_t> dst(data.size());
        bool                 threw = false;
        std::string          msg;
        try {
            tp_read_shard(ms, 0, bad, full, dst.data(), "blk.5.ffn_down.weight", 2);
        } catch (const std::exception & e) {
            threw = true;
            msg   = e.what();
        }
        CHECK(threw, "reader must refuse a misaligned shard");
        CHECK(msg.find("blk.5.ffn_down.weight") != std::string::npos && msg.find("rank 2") != std::string::npos &&
              msg.find("dim 0") != std::string::npos && msg.find("256") != std::string::npos, "message: %s", msg.c_str());
        bad.begin = 0; bad.count = 128;
        threw     = false;
        try {
            tp_read_shard(ms, 0, bad, full, dst.data(), "x", 0);
        } catch (const std::exception &) {
            threw = true;
        }
        CHECK(threw, "misaligned count must throw");
    }
    // an out of range shard is refused too
    {
        tp_tensor_shape full = mk_shape({256, 8}, GGML_TYPE_F32);
        auto            data = make_tensor_bytes(full, 3);
        tp_mem_source   ms(data.data(), data.size());
        tp_shard        bad;
        bad.kind = tp_split::COL; bad.dim = 1; bad.begin = 6; bad.count = 4; bad.full_dim = 8;
        std::vector<uint8_t> dst(data.size());
        bool                 threw = false;
        try { tp_read_shard(ms, 0, bad, full, dst.data(), "x", 0); } catch (const std::exception &) { threw = true; }
        CHECK(threw, "out-of-range shard must throw");
    }
    // aligned splits are accepted
    {
        bool threw = false;
        try {
            tp_plan_shard("blk.1.ffn_down.weight", mk_shape({12288, 4096}, GGML_TYPE_Q4_K), 2, {1, 1, 1}, GGML_TYPE_Q4_K);
            tp_plan_shard("blk.3.ffn_down_exps.weight", mk_shape({2048, 4096, 288}, GGML_TYPE_Q6_K), 2, {1, 1, 1}, GGML_TYPE_Q6_K);
            tp_plan_shard("blk.0.attn_output.weight", mk_shape({8192, 4096}, GGML_TYPE_Q8_0), 2, {1, 1, 1}, GGML_TYPE_Q8_0);
        } catch (const std::exception & e) {
            threw = true;
            fprintf(stderr, "  unexpected: %s\n", e.what());
        }
        CHECK(!threw, "aligned plans must not throw");
    }
}

// ------------------------------------------------------------------------------------------------
// Loader-level tests over the 4-layer F32 GGUF
// ------------------------------------------------------------------------------------------------
struct loaded {
    std::unique_ptr<llama_model_loader> ml;
    ggml_context *                           ctx = nullptr;
    ggml_backend_buffer_t                    buf = nullptr;
    std::map<std::string, ggml_tensor *>     t;
    ~loaded() {
        if (buf) ggml_backend_buffer_free(buf);
        if (ctx) ggml_free(ctx);
    }
};

static std::vector<std::string> subset_names(const std::string & path, bool with_head) {
    std::vector<std::string> splits;
    llama_model_loader  ml(nullptr, nullptr, nullptr, path, splits, nullptr, LLAMA_LOAD_MODE_NONE, true, false, false, nullptr, nullptr);
    std::vector<std::string> out;
    for (auto & kv : ml.weights_map) {
        const std::string & n = kv.first;
        bool take = n.rfind("blk.0.", 0) == 0 || n.rfind("blk.3.", 0) == 0 ||
                    n == "blk.1.ffn_gate.weight" || n == "blk.1.ffn_up.weight" || n == "blk.1.ffn_down.weight" ||
                    n == "output_norm.weight";
        if (with_head && (n == "output.weight" || n == "token_embd.weight")) take = true;
        if (take) out.push_back(n);
    }
    return out;
}

static void load_subset(loaded & L, const std::string & path, tp_shard_context * tp, const std::vector<std::string> & names) {
    std::vector<std::string> splits;
    L.ml = std::make_unique<llama_model_loader>(nullptr, nullptr, nullptr, path, splits, nullptr, LLAMA_LOAD_MODE_NONE, true, false, false, nullptr, nullptr);
    L.ml->tp = tp;
    ggml_init_params ip{ ggml_tensor_overhead() * (names.size() + 8), nullptr, true };
    L.ctx = ggml_init(ip);
    for (const auto & n : names) {
        ggml_tensor * m = L.ml->get_tensor_meta(n.c_str());
        std::vector<int64_t> ne(m->ne, m->ne + 4);
        ggml_tensor * t = L.ml->create_tensor(L.ctx, n, {ne[0], ne[1], ne[2], ne[3]}, 0);
        CHECK(t != nullptr, "create_tensor %s", n.c_str());
        L.t[n] = t;
    }
    L.buf = ggml_backend_alloc_ctx_tensors_from_buft(L.ctx, ggml_backend_cpu_buffer_type());
    CHECK(L.buf != nullptr, "alloc");
    L.ml->init_mappings(false);
    std::vector<ggml_backend_buffer_t> bufs;
    bool ok = L.ml->load_all_data(L.ctx, bufs, nullptr, nullptr, nullptr);
    CHECK(ok, "load_all_data");
}

static tp_tensor_shape meta_shape(const ggml_tensor * t) {
    tp_tensor_shape s{};
    for (int i = 0; i < 4; i++) s.ne[i] = t->ne[i];
    s.type = t->type;
    return s;
}

static const char * gguf_path() { return getenv("GLM_DSA_TEST_GGUF"); }

static void test_loader_single_process_unchanged() {
    printf("test_loader_single_process_unchanged\n");
    const char * path = gguf_path();
    if (!path) { printf("  SKIP (GLM_DSA_TEST_GGUF not set)\n"); return; }
    auto names = subset_names(path, false);
    loaded off, one;
    load_subset(off, path, nullptr, names);
    tp_shard_context ctx1;
    ctx1.enabled = true; ctx1.rank = 0; ctx1.n_ranks = 1; ctx1.shares = {1.0};
    load_subset(one, path, &ctx1, names);
    size_t n_bytes = 0;
    for (const auto & n : names) {
        ggml_tensor * a = off.t[n]; ggml_tensor * b = one.t[n];
        bool same_shape = a->type == b->type;
        for (int i = 0; i < 4; i++) same_shape = same_shape && a->ne[i] == b->ne[i] && a->nb[i] == b->nb[i];
        CHECK(same_shape, "%s: shape/type differs with n_ranks=1", n.c_str());
        CHECK(ggml_nbytes(a) == ggml_nbytes(b) && memcmp(a->data, b->data, ggml_nbytes(a)) == 0, "%s: bytes differ with n_ranks=1", n.c_str());
        n_bytes += ggml_nbytes(a);
    }
    printf("  %zu tensors, %.2f GB identical between TP-off and n_ranks=1\n", names.size(), n_bytes / 1e9);
}

// compares a rank's loaded tensors against the independent slice of the reference (single-process) tensors
static void verify_rank(const loaded & ref, const std::map<std::string, std::vector<uint8_t>> * streamed, const loaded * got,
                        int rank, const std::vector<double> & shares, const std::vector<std::string> & names, size_t * n_checked) {
    for (const auto & n : names) {
        const ggml_tensor *   r    = ref.t.at(n);
        tp_tensor_shape       full = meta_shape(r);
        tp_shard              sh   = tp_plan_shard(n, full, rank, shares, full.type);
        if (sh.absent) {
            if (got) {
                const ggml_tensor * g = got->t.at(n);
                CHECK(g->ne[1] == 1, "%s absent on rank %d must be a one-row stub, ne1=%lld", n.c_str(), rank, (long long) g->ne[1]);
            }
            if (streamed) CHECK(streamed->find(n) == streamed->end(), "%s must not be streamed to rank %d", n.c_str(), rank);
            continue;
        }
        std::vector<uint8_t> want = sh.kind == tp_split::NONE ? std::vector<uint8_t>((const uint8_t *) r->data, (const uint8_t *) r->data + ggml_nbytes(r))
                                                               : ref_slice((const uint8_t *) r->data, full.ne, full.type, sh.dim, sh.begin, sh.count);
        if (got) {
            const ggml_tensor * g = got->t.at(n);
            tp_tensor_shape     ss = tp_shard_shape(sh, full);
            bool                shape_ok = true;
            for (int i = 0; i < 4; i++) shape_ok = shape_ok && g->ne[i] == ss.ne[i];
            CHECK(shape_ok, "%s rank %d shape", n.c_str(), rank);
            CHECK(ggml_nbytes(g) == want.size() && memcmp(g->data, want.data(), want.size()) == 0, "%s rank %d bytes differ from reference slice", n.c_str(), rank);
        }
        if (streamed) {
            auto it = streamed->find(n);
            CHECK(it != streamed->end(), "%s not streamed to rank %d", n.c_str(), rank);
            if (it != streamed->end()) {
                CHECK(it->second.size() == want.size() && memcmp(it->second.data(), want.data(), want.size()) == 0, "%s rank %d streamed bytes differ", n.c_str(), rank);
            }
        }
        (*n_checked)++;
    }
}

static void test_loader_three_rank_shards(const loaded & ref, const std::vector<std::string> & names) {
    printf("test_loader_three_rank_shards\n");
    const std::vector<double> shares = {1, 1, 1};
    for (int r = 0; r < 3; r++) {
        tp_shard_context ctx;
        ctx.enabled = true; ctx.rank = r; ctx.n_ranks = 3; ctx.shares = shares;
        loaded L;
        load_subset(L, gguf_path(), &ctx, names);
        size_t checked = 0, bytes = 0;
        verify_rank(ref, nullptr, &L, r, shares, names, &checked);
        for (auto & kv : L.t) bytes += ggml_nbytes(kv.second);
        printf("  rank %d: %zu tensors verified, %.2f GB resident\n", r, checked, bytes / 1e9);
    }
}

// ------------------------------------------------------------------------------------------------
// Worker streaming over tp_comm
// ------------------------------------------------------------------------------------------------
struct cluster {
    int      n;
    int      hub_fd;
    uint16_t port;
    explicit cluster(int n_) : n(n_) {
        hub_fd = tp_listen(0, &port);
        if (hub_fd < 0) { fprintf(stderr, "tp_listen failed\n"); exit(2); }
    }
    tp_config cfg(int rank) const {
        tp_config c;
        c.rank = rank; c.n_ranks = n; c.proto_version = 2; c.build_hash = "h1"; c.connect_timeout_ms = 10000;
        if (rank == 0) c.listen_fd = hub_fd; else c.peers = {"127.0.0.1:" + std::to_string(port)};
        return c;
    }
};

static bool run_ranks(int n, const std::function<void(int, tp_comm &)> & fn) {
    cluster                  cl(n);
    std::vector<std::thread> th;
    std::vector<int>         created(n, 0);
    for (int r = 0; r < n; r++) {
        th.emplace_back([&, r]() {
            auto c = tp_comm::create(cl.cfg(r));
            if (!c) return;
            created[r] = 1;
            fn(r, *c);
        });
    }
    for (auto & t : th) t.join();
    for (int r = 0; r < n; r++) if (!created[r]) return false;
    return true;
}

static void test_worker_streaming(const loaded & ref, const std::vector<std::string> & names) {
    printf("test_worker_streaming\n");
    const std::vector<double>                           shares = {1, 1, 1};
    std::map<std::string, std::vector<uint8_t>>         recv[3];
    std::unique_ptr<loaded>                             rank0(new loaded());
    std::atomic<int>                                    recv_ok{0};
    bool ok = run_ranks(3, [&](int r, tp_comm & c) {
        if (r == 0) {
            tp_shard_context ctx;
            ctx.enabled = true; ctx.rank = 0; ctx.n_ranks = 3; ctx.shares = shares; ctx.comm = &c; ctx.stream_to_workers = true;
            load_subset(*rank0, gguf_path(), &ctx, names);
            CHECK(rank0->ml->tp_stream_done(), "tp_stream_done: %s", c.last_error().c_str());
        } else {
            // the worker never opens the GGUF: it only receives named byte blobs
            bool got = tp_recv_tensors(c, [&](const std::string & name, size_t bytes) -> void * {
                auto & v = recv[r][name];
                v.resize(bytes);
                return v.data();
            });
            if (got) recv_ok++;
            CHECK(got, "rank %d tp_recv_tensors: %s", r, c.last_error().c_str());
        }
    });
    CHECK(ok, "cluster create");
    CHECK(recv_ok == 2, "both workers must finish their stream");
    size_t checked = 0;
    verify_rank(ref, nullptr, rank0.get(), 0, shares, names, &checked);
    for (int r = 1; r < 3; r++) {
        size_t c = 0, bytes = 0;
        verify_rank(ref, &recv[r], nullptr, r, shares, names, &c);
        for (auto & kv : recv[r]) bytes += kv.second.size();
        printf("  rank %d: %zu tensors streamed and verified, %.2f GB\n", r, c, bytes / 1e9);
        CHECK(recv[r].size() == c, "rank %d received %zu tensors, expected %zu", r, recv[r].size(), c);
    }
}

// Bulk transfer sanity + chunking: multi-hundred-MB synthetic tensors, both the pointer and the producer (push) forms.
static void test_stream_bulk_and_bandwidth() {
    printf("test_stream_bulk_and_bandwidth\n");
    const size_t big = (size_t) 384 << 20; // 384 MiB: dozens of chunks
    std::vector<uint8_t> src(big);
    {
        std::mt19937_64 g(42);
        uint64_t *      p = (uint64_t *) src.data();
        for (size_t i = 0; i < big / 8; i++) p[i] = g();
    }
    std::vector<uint8_t> small(1000);
    for (size_t i = 0; i < small.size(); i++) small[i] = (uint8_t) (i * 7);

    // a quantized, striding-shard tensor streamed through the push producer (ROW split, 256 MiB full)
    tp_tensor_shape q = mk_shape({4096, 2048, 64}, GGML_TYPE_Q4_K); // 64 "experts", ~300 MB
    std::vector<uint8_t> qdata((size_t) ggml_row_size(q.type, q.ne[0]) * q.ne[1] * q.ne[2]);
    {
        std::mt19937_64 g(43);
        for (size_t i = 0; i + 8 <= qdata.size(); i += 8) { uint64_t v = g(); memcpy(&qdata[i], &v, 8); }
    }
    tp_shard qsh = tp_plan_shard("blk.3.ffn_down_exps.weight", mk_shape({2048, 4096, 64}, GGML_TYPE_Q4_K), 1, {1, 1, 1}, GGML_TYPE_Q4_K);
    tp_tensor_shape qfull = mk_shape({2048, 4096, 64}, GGML_TYPE_Q4_K);
    std::vector<uint8_t> qref = ref_slice(qdata.data(), qfull.ne, qfull.type, qsh.dim, qsh.begin, qsh.count);

    std::map<std::string, std::vector<uint8_t>> recv[3];
    double t_ptr = 0, t_push = 0;
    bool   threw_alloc_null = false;
    bool   ok = run_ranks(3, [&](int r, tp_comm & c) {
        if (r == 0) {
            for (int w = 1; w < 3; w++) {
                double t0 = now_s();
                CHECK(c.stream_tensor(w, "big.bin", src.data(), big), "stream big to %d: %s", w, c.last_error().c_str());
                t_ptr += now_s() - t0;
                CHECK(c.stream_tensor(w, "small.bin", small.data(), small.size()), "stream small");
                CHECK(c.stream_tensor(w, "empty.bin", nullptr, 0), "stream empty");
                tp_mem_source ms(qdata.data(), qdata.size());
                t0 = now_s();
                bool pushed = c.stream_tensor(w, "q.shard", tp_shard_nbytes(qsh, qfull), [&](const std::function<bool(const void *, size_t)> & emit) {
                    return tp_visit_shard(ms, 0, qsh, qfull, emit, "q", 1);
                });
                t_push += now_s() - t0;
                CHECK(pushed, "push stream: %s", c.last_error().c_str());
                CHECK(c.stream_end(w), "stream_end");
            }
        } else {
            bool got = tp_recv_tensors(c, [&](const std::string & name, size_t bytes) -> void * {
                auto & v = recv[r][name];
                v.resize(bytes);
                return v.data();
            });
            CHECK(got, "rank %d recv: %s", r, c.last_error().c_str());
        }
    });
    CHECK(ok, "cluster create");
    for (int r = 1; r < 3; r++) {
        CHECK(recv[r]["big.bin"].size() == big && memcmp(recv[r]["big.bin"].data(), src.data(), big) == 0, "rank %d big bytes", r);
        CHECK(recv[r]["small.bin"] == small, "rank %d small bytes", r);
        CHECK(recv[r].count("empty.bin") && recv[r]["empty.bin"].empty(), "rank %d empty tensor", r);
        CHECK(recv[r]["q.shard"] == qref, "rank %d pushed shard differs from reference slice (%zu vs %zu bytes)", r, recv[r]["q.shard"].size(), qref.size());
    }
    printf("  bulk pointer stream: %.0f MB/s (2 x %.0f MB in %.2fs, loopback)\n", 2.0 * big / 1e6 / t_ptr, big / 1e6, t_ptr);
    printf("  bulk push (strided Q4_K shard) stream: %.0f MB/s (2 x %.0f MB in %.2fs)\n", 2.0 * qref.size() / 1e6 / t_push, qref.size() / 1e6, t_push);

    // failure paths: a receiver that cannot allocate fails the stream loudly on both sides; a short chunk stream is detected
    {
        std::vector<uint8_t> blob(5 << 20, 7);
        bool                 send_failed = false, recv_failed = false;
        run_ranks(2, [&](int r, tp_comm & c) {
            c.set_timeout_ms(3000);
            if (r == 0) {
                send_failed = !c.stream_tensor(1, "x", blob.data(), blob.size());
            } else {
                recv_failed = !tp_recv_tensors(c, [&](const std::string &, size_t) -> void * { return nullptr; });
                threw_alloc_null = !c.last_error().empty();
            }
        });
        CHECK(recv_failed, "receiver with no destination must fail");
        CHECK(threw_alloc_null, "receiver must report why");
        CHECK(send_failed, "sender must observe the failure (peer closed)");
    }
    {   // a producer that emits the wrong total is an error on the sender, never a silent short tensor
        bool bad_detected = false;
        run_ranks(2, [&](int r, tp_comm & c) {
            c.set_timeout_ms(3000);
            if (r == 0) {
                bad_detected = !c.stream_tensor(1, "y", 1000, [&](const std::function<bool(const void *, size_t)> & emit) {
                    uint8_t b[10] = {0};
                    return emit(b, sizeof(b));
                });
            } else {
                tp_recv_tensors(c, [&](const std::string &, size_t n) -> void * { static std::vector<uint8_t> v; v.resize(n); return v.data(); });
            }
        });
        CHECK(bad_detected, "producer short of the declared size must fail the stream");
    }
}


// ------------------------------------------------------------------------------------------------
// R8: NextN / MTP layers are excluded under TP (plan level + loader level)
// ------------------------------------------------------------------------------------------------
static void test_nextn_excluded() {
    printf("test_nextn_excluded\n");
    const ggml_type F = GGML_TYPE_F32, Q = GGML_TYPE_Q4_K;
    struct nc { const char * name; tp_tensor_shape full; };
    // every tensor of the NextN layer (blk.45 of a 46-block model with nextn_predict_layers = 1): the DSA + MoE block
    // plus the nextn.* tensors; shapes are the production ones
    std::vector<nc> nextn = {
        {"blk.45.attn_norm.weight", mk_shape({4096}, F)},
        {"blk.45.ffn_norm.weight", mk_shape({4096}, F)},
        {"blk.45.attn_q_a.weight", mk_shape({4096, 1536}, Q)},
        {"blk.45.attn_q_a_norm.weight", mk_shape({1536}, F)},
        {"blk.45.attn_q_b.weight", mk_shape({1536, 16384}, Q)},
        {"blk.45.attn_kv_a_mqa.weight", mk_shape({4096, 512}, Q)},
        {"blk.45.attn_kv_a_norm.weight", mk_shape({512}, F)},
        {"blk.45.attn_kv_b.weight", mk_shape({512, 32768}, Q)},
        {"blk.45.attn_output.weight", mk_shape({16384, 4096}, Q)},
        {"blk.45.indexer.attn_q_b.weight", mk_shape({1536, 4096}, Q)},
        {"blk.45.indexer.attn_k.weight", mk_shape({4096, 128}, Q)},
        {"blk.45.indexer.proj.weight", mk_shape({4096, 32}, F)},
        {"blk.45.ffn_gate_inp.weight", mk_shape({4096, 288}, F)},
        {"blk.45.exp_probs_b.bias", mk_shape({288}, F)},
        {"blk.45.ffn_gate_exps.weight", mk_shape({4096, 2048, 288}, Q)},
        {"blk.45.ffn_up_exps.weight", mk_shape({4096, 2048, 288}, Q)},
        {"blk.45.ffn_down_exps.weight", mk_shape({2048, 4096, 288}, Q)},
        {"blk.45.ffn_gate_shexp.weight", mk_shape({4096, 2048}, Q)},
        {"blk.45.ffn_up_shexp.weight", mk_shape({4096, 2048}, Q)},
        {"blk.45.ffn_down_shexp.weight", mk_shape({2048, 4096}, Q)},
        {"blk.45.nextn.eh_proj.weight", mk_shape({8192, 4096}, Q)},
        {"blk.45.nextn.enorm.weight", mk_shape({4096}, F)},
        {"blk.45.nextn.hnorm.weight", mk_shape({4096}, F)},
        {"blk.45.nextn.shared_head_norm.weight", mk_shape({4096}, F)},
        {"blk.45.nextn.embed_tokens.weight", mk_shape({4096, 154880}, Q)},
        {"blk.45.nextn.shared_head_head.weight", mk_shape({4096, 154880}, Q)},
    };
    for (const auto & c : nextn) {
        for (int r = 0; r < 3; r++) {
            tp_shard sh = tp_plan_shard(c.name, c.full, r, {1, 1, 1}, c.full.type, 64, /*n_main_layers=*/45);
            CHECK(sh.kind == tp_split::EXCLUDED, "%s rank %d must be EXCLUDED", c.name, r);
            CHECK(tp_shard_nbytes(sh, c.full) == 0, "%s excluded shard has no bytes", c.name);
        }
        // with no NextN layer declared (n_main_layers = 0) the name plans as usual: nothing is excluded
        tp_shard norm = tp_plan_shard(c.name, c.full, 1, {1, 1, 1}, c.full.type, 64, 0);
        CHECK(norm.kind != tp_split::EXCLUDED, "%s must not be excluded without a NextN layer", c.name);
    }
    // the last trunk layer (blk.44) and the non-layer tensors keep their normal plans
    {
        tp_shard a = tp_plan_shard("blk.44.attn_q_b.weight", mk_shape({1536, 16384}, Q), 1, {1, 1, 1}, Q, 64, 45);
        CHECK(a.kind == tp_split::HEADS && a.dim == 1 && a.count == 22 * 256, "blk.44 q_b keeps its plan");
        tp_shard b = tp_plan_shard("blk.44.ffn_down_exps.weight", mk_shape({2048, 4096, 288}, Q), 2, {1, 1, 1}, Q, 64, 45);
        CHECK(b.kind == tp_split::EXPERT_FF && b.count == 512, "blk.44 down_exps keeps its plan");
        tp_shard c = tp_plan_shard("output.weight", mk_shape({4096, 154880}, Q), 0, {1, 1, 1}, Q, 64, 45);
        CHECK(c.kind == tp_split::VOCAB, "output.weight keeps its plan");
        tp_shard d = tp_plan_shard("token_embd.weight", mk_shape({4096, 154880}, Q), 2, {1, 1, 1}, Q, 64, 45);
        CHECK(d.absent, "token_embd.weight keeps its plan");
        tp_shard e = tp_plan_shard("blk.44.hc_attn_fn", mk_shape({16384, 24}, F), 2, {1, 1, 1}, F, 64, 45);
        CHECK(e.kind == tp_split::NONE && !e.absent, "blk.44 mHC stays replicated");
    }
    // empty and zero shares are rejected loudly, not silently mangled
    {
        bool threw = false;
        try { tp_plan_shard("blk.0.ffn_down.weight", mk_shape({12288, 4096}, F), 1, {1, 0, 1}, F); } catch (const std::exception & e) { threw = std::string(e.what()).find("empty slice") != std::string::npos; }
        CHECK(threw, "a zero share must give an empty-slice error naming the tensor");
    }
    // FF granule is the same for gate/up (dim 1) and down (dim 0) even when the width is not a multiple of 256
    {
        const std::vector<double> sh = {1, 3, 2};
        for (int r = 0; r < 3; r++) {
            tp_shard g = tp_plan_shard("blk.3.ffn_gate_shexp.weight", mk_shape({64, 2080}, F), r, sh, F);
            tp_shard d = tp_plan_shard("blk.3.ffn_down_shexp.weight", mk_shape({2080, 64}, F), r, sh, F);
            CHECK(g.begin == d.begin && g.count == d.count, "gate/up and down slices must agree (rank %d: %lld/%lld vs %lld/%lld)", r,
                  (long long) g.begin, (long long) g.count, (long long) d.begin, (long long) d.count);
        }
    }

    // loader level: a synthetic GGUF with a trunk layer (blk.0) and a NextN layer (blk.1, nextn_predict_layers = 1)
    const std::string path = "/tmp/test-tp-shard-nextn.gguf";
    {
        gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "general.architecture", "glm-dsa");
        struct ts { const char * name; std::vector<int64_t> ne; };
        std::vector<ts> specs = {
            {"blk.0.ffn_gate_shexp.weight", {16, 768}}, {"blk.0.attn_norm.weight", {16}},
            {"blk.1.ffn_gate_shexp.weight", {16, 768}}, {"blk.1.attn_norm.weight", {16}}, {"blk.1.nextn.eh_proj.weight", {32, 16}},
        };
        ggml_init_params ip{ 8u << 20, nullptr, false };
        ggml_context *   c = ggml_init(ip);
        std::mt19937     rng(5);
        for (auto & sp : specs) {
            ggml_tensor * t = ggml_new_tensor(c, GGML_TYPE_F32, (int) sp.ne.size(), sp.ne.data());
            ggml_set_name(t, sp.name);
            for (int64_t i = 0; i < ggml_nelements(t); i++) ((float *) t->data)[i] = (float) (rng() % 1000) / 7.0f;
            gguf_add_tensor(g, t);
        }
        CHECK(gguf_write_to_file(g, path.c_str(), false), "write synthetic gguf");
        gguf_free(g);
        ggml_free(c);
    }
    {
        // TP off: all five tensors are created, the count check passes, nothing is excluded
        std::vector<std::string> splits;
        llama_model_loader  off(nullptr, nullptr, nullptr, path, splits, nullptr, LLAMA_LOAD_MODE_NONE, true, false, false, nullptr, nullptr);
        ggml_init_params         ip{ ggml_tensor_overhead() * 16, nullptr, true };
        ggml_context *           c = ggml_init(ip);
        int                      made = 0;
        for (const char * n : {"blk.0.ffn_gate_shexp.weight", "blk.0.attn_norm.weight", "blk.1.ffn_gate_shexp.weight", "blk.1.attn_norm.weight", "blk.1.nextn.eh_proj.weight"}) {
            ggml_tensor * m = off.get_tensor_meta(n);
            made += off.create_tensor(c, n, {m->ne[0], m->ne[1], m->ne[2], m->ne[3]}, 0) != nullptr;
        }
        CHECK(made == 5, "TP off creates every tensor, including the NextN layer (%d)", made);
        bool threw = false;
        try { off.done_getting_tensors(); } catch (...) { threw = true; }
        CHECK(!threw, "TP off: tensor count check passes");
        ggml_free(c);
    }
    {
        // TP on with n_main_layers = 1: blk.1.* is excluded (null, not an error), the count check still passes, only blk.0 is loaded
        for (int rank = 0; rank < 2; rank++) {
            tp_shard_context ctx;
            ctx.enabled = true; ctx.rank = rank; ctx.n_ranks = 2; ctx.shares = {1, 1}; ctx.n_main_layers = 1; ctx.n_head = 4;
            std::vector<std::string> splits;
            llama_model_loader  ml(nullptr, nullptr, nullptr, path, splits, nullptr, LLAMA_LOAD_MODE_NONE, true, false, false, nullptr, nullptr);
            ml.tp = &ctx;
            ggml_init_params ip{ ggml_tensor_overhead() * 16, nullptr, true };
            ggml_context *   c = ggml_init(ip);
            std::map<std::string, ggml_tensor *> t;
            for (const char * n : {"blk.0.ffn_gate_shexp.weight", "blk.0.attn_norm.weight", "blk.1.ffn_gate_shexp.weight", "blk.1.attn_norm.weight", "blk.1.nextn.eh_proj.weight"}) {
                ggml_tensor * m = ml.get_tensor_meta(n);
                bool threw = false;
                try { t[n] = ml.create_tensor(c, n, {m->ne[0], m->ne[1], m->ne[2], m->ne[3]}, 0); } catch (const std::exception & e) { threw = true; fprintf(stderr, "  create %s threw: %s\n", n, e.what()); }
                CHECK(!threw, "excluded tensor %s must not throw", n);
            }
            CHECK(t["blk.0.ffn_gate_shexp.weight"] && t["blk.0.ffn_gate_shexp.weight"]->ne[1] == (rank == 0 ? 512 : 256), "blk.0 shexp is a 512/256-row shard (3 granules over 2 ranks)");
            CHECK(t["blk.0.attn_norm.weight"] != nullptr, "blk.0 norm created");
            CHECK(t["blk.1.ffn_gate_shexp.weight"] == nullptr && t["blk.1.attn_norm.weight"] == nullptr && t["blk.1.nextn.eh_proj.weight"] == nullptr,
                  "NextN layer tensors must not be created under TP");
            bool cnt_threw = false;
            try { ml.done_getting_tensors(); } catch (...) { cnt_threw = true; }
            CHECK(!cnt_threw, "tensor count check must pass with excluded tensors");
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(c, ggml_backend_cpu_buffer_type());
            ml.init_mappings(false);
            // only what is loaded counts: blk.0 shexp (full size, 16 x 768 x 4) + blk.0 norm
            CHECK(ml.size_data == (size_t) (16 * 768 * 4 + 16 * 4), "size_data counts only non-excluded tensors: %zu", ml.size_data);
            std::vector<ggml_backend_buffer_t> bufs;
            CHECK(ml.load_all_data(c, bufs, nullptr, nullptr, nullptr), "load");
            CHECK(ml.size_done == ml.size_data, "load completes: %zu of %zu", ml.size_done, ml.size_data);
            ggml_backend_buffer_free(buf);
            ggml_free(c);
        }
    }
    remove(path.c_str());
}

// ------------------------------------------------------------------------------------------------
// Streaming deadlines and integrity (I2, I3)
// ------------------------------------------------------------------------------------------------
static void test_recv_idle_timeout_is_generous() {
    printf("test_recv_idle_timeout_is_generous\n");
    // the default per-message deadline is 5 s; a worker legitimately idles longer while rank 0 reads from a cold disk
    std::vector<uint8_t> a(1 << 20, 3), b(2 << 20, 9);
    std::map<std::string, std::vector<uint8_t>> got;
    double idle_s = 0;
    bool   ok = run_ranks(2, [&](int r, tp_comm & c) {
        if (r == 0) {
            CHECK(c.stream_tensor(1, "a", a.data(), a.size()), "stream a: %s", c.last_error().c_str());
            std::this_thread::sleep_for(std::chrono::milliseconds(6500)); // > the 5 s default deadline
            CHECK(c.stream_tensor(1, "b", b.data(), b.size()), "stream b: %s", c.last_error().c_str());
            CHECK(c.stream_end(1), "end");
        } else {
            double t0  = now_s();
            bool   res = tp_recv_tensors(c, [&](const std::string & n, size_t bytes) -> void * { auto & v = got[n]; v.resize(bytes); return v.data(); });
            idle_s     = now_s() - t0;
            CHECK(res, "worker must survive a 6.5 s gap between tensors with default timeouts: %s", c.last_error().c_str());
        }
    });
    CHECK(ok, "cluster create");
    CHECK(got["a"] == a && got["b"] == b, "bytes after the idle gap");
    CHECK(idle_s > 6.0, "the gap really happened (%.1fs)", idle_s);
    // an explicit short idle timeout still bounds the wait for the next tensor header
    {
        bool failed = false; double dt = 0; std::string err;
        run_ranks(2, [&](int r, tp_comm & c) {
            if (r == 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1500));
            } else {
                double t0 = now_s();
                failed = !tp_recv_tensors(c, [&](const std::string &, size_t) -> void * { return nullptr; }, 0, /*idle_timeout_ms=*/300);
                dt = now_s() - t0; err = c.last_error();
            }
        });
        CHECK(failed && dt < 1.2, "explicit idle timeout of 300 ms must fail quickly (%.2fs)", dt);
        CHECK(err.find("timeout") != std::string::npos, "idle failure says timeout: %s", err.c_str());
    }
}

static void test_stream_sender_dies_mid_tensor() {
    printf("test_stream_sender_dies_mid_tensor\n");
    const size_t total = 12u << 20; // 12 MiB: two chunks, the sender dies after the first 8 MiB chunk
    std::vector<uint8_t> blob(total, 0x42);
    for (int mode = 0; mode < 2; mode++) {
        // mode 0: the sender fails and closes its sockets halfway (peer EOF); mode 1: the sender stalls with the socket open
        bool   recv_failed = false, sender_failed = false;
        double dt = 0;
        std::string err;
        run_ranks(2, [&](int r, tp_comm & c) {
            c.set_timeout_ms(500); // per-chunk deadline
            if (r == 0) {
                sender_failed = !c.stream_tensor(1, "blk.3.ffn_down_exps.weight", total, [&](const tp_comm::tp_emit_fn & emit) {
                    if (!emit(blob.data(), 8u << 20)) return false;
                    if (mode == 1) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(2500)); // alive but silent
                        return true;
                    }
                    return false; // dies: stream_tensor closes every socket
                });
            } else {
                std::vector<uint8_t> dst(total);
                double t0   = now_s();
                recv_failed = !tp_recv_tensors(c, [&](const std::string &, size_t) -> void * { return dst.data(); });
                dt          = now_s() - t0;
                err         = c.last_error();
            }
        });
        CHECK(recv_failed, "mode %d: worker must fail on a truncated tensor", mode);
        CHECK(dt < 2.0, "mode %d: worker must fail within the per-chunk deadline, took %.2fs", mode, dt);
        CHECK(err.find("blk.3.ffn_down_exps.weight") != std::string::npos, "mode %d: error names the tensor: %s", mode, err.c_str());
        CHECK(err.find(std::to_string(8u << 20)) != std::string::npos && err.find(std::to_string(total)) != std::string::npos,
              "mode %d: error names bytes received (8388608) and expected (%zu): %s", mode, total, err.c_str());
        CHECK(sender_failed, "mode %d: sender observes the failure", mode);
    }
}

static void test_crc32c() {
    printf("test_crc32c\n");
    CHECK(tp_crc32c(0, "123456789", 9) == 0xE3069283u, "CRC32C check value");
    CHECK(tp_crc32c_reference(0, "123456789", 9) == 0xE3069283u, "reference check value");
    std::mt19937_64 g(3);
    std::vector<uint8_t> b((size_t) 3 * 8192 * 5 + 777);
    for (auto & x : b) x = (uint8_t) g();
    // lengths straddling the long (24 KiB) and short (768 B) interleave thresholds, odd alignments, chained updates
    for (size_t n : {(size_t) 0, (size_t) 1, (size_t) 7, (size_t) 8, (size_t) 767, (size_t) 768, (size_t) 769, (size_t) 1535, (size_t) 24575,
                     (size_t) 24576, (size_t) 24577, (size_t) 49153, b.size()}) {
        for (size_t off : {(size_t) 0, (size_t) 3}) {
            if (off + n > b.size()) continue;
            CHECK(tp_crc32c(0, b.data() + off, n) == tp_crc32c_reference(0, b.data() + off, n), "crc mismatch n=%zu off=%zu", n, off);
        }
    }
    uint32_t a = 0, r = 0;
    for (size_t i = 0; i < b.size();) { size_t c = std::min<size_t>(1 + g() % 40000, b.size() - i); a = tp_crc32c(a, b.data() + i, c); r = tp_crc32c_reference(r, b.data() + i, c); i += c; }
    CHECK(a == r, "chained crc");
    {   // speed (informational): the stream cost
        std::vector<uint8_t> big((size_t) 256 << 20, 5);
        double t0 = now_s(); uint32_t x = 0;
        for (int i = 0; i < 4; i++) x = tp_crc32c(x, big.data(), big.size());
        double t = now_s() - t0;
        printf("  tp_crc32c: %.0f MB/s (%08x)\n", 4.0 * big.size() / 1e6 / t, x);
    }
}

static void test_stream_corruption_detected() {
    printf("test_stream_corruption_detected\n");
    const size_t total = 20u << 20;
    std::vector<uint8_t> blob(total);
    { std::mt19937_64 g(11); for (size_t i = 0; i + 8 <= total; i += 8) { uint64_t v = g(); memcpy(&blob[i], &v, 8); } }
    for (uint64_t flip_at : {(uint64_t) 3, (uint64_t) (9u << 20) + 5, (uint64_t) total - 1}) {
        bool recv_failed = false;
        std::string err;
        run_ranks(2, [&](int r, tp_comm & c) {
            c.set_timeout_ms(3000);
            if (r == 0) {
                c.inject_stream_corruption_for_test(flip_at);
                c.stream_tensor(1, "corrupt.bin", blob.data(), blob.size()); // the sender cannot know
            } else {
                std::vector<uint8_t> dst(total);
                recv_failed = !tp_recv_tensors(c, [&](const std::string &, size_t) -> void * { return dst.data(); });
                err         = c.last_error();
            }
        });
        CHECK(recv_failed, "a flipped byte at offset %llu must fail the receiver", (unsigned long long) flip_at);
        CHECK(err.find("checksum") != std::string::npos && err.find("corrupt.bin") != std::string::npos, "error names checksum and tensor: %s", err.c_str());
    }
    // a clean stream with the same hook unarmed passes (the check is not simply always failing)
    {
        bool ok2 = false;
        run_ranks(2, [&](int r, tp_comm & c) {
            if (r == 0) {
                c.stream_tensor(1, "clean.bin", blob.data(), blob.size());
                c.stream_end(1);
            } else {
                std::vector<uint8_t> dst(total);
                ok2 = tp_recv_tensors(c, [&](const std::string &, size_t) -> void * { return dst.data(); });
                CHECK(dst == blob, "clean bytes");
            }
        });
        CHECK(ok2, "clean stream passes the checksum");
    }
}

// ------------------------------------------------------------------------------------------------
// deepseek4 (V4 Flash) shard rules: plan arithmetic at real sizes, then numerics on the tiny GGUFs
// ------------------------------------------------------------------------------------------------
static const std::vector<double> EQ3 = {1, 1, 1};

static std::vector<tp_shard> plan_ranks(const std::string & name, const tp_tensor_shape & full, const std::vector<double> & shares,
                                        int n_head, int n_group, int n_main = 0) {
    std::vector<tp_shard> v;
    for (int r = 0; r < (int) shares.size(); r++) {
        v.push_back(tp_plan_shard(name, full, r, shares, full.type, n_head, n_main, n_group));
    }
    return v;
}

// the slices of one dim tile [0, total) exactly once, in rank order
static void check_tiles(const std::vector<tp_shard> & v, int64_t total, const char * what) {
    int64_t at = 0;
    for (const auto & s : v) {
        CHECK(s.begin == at, "%s: slice starts at %lld, want %lld (gap or overlap)", what, (long long) s.begin, (long long) at);
        CHECK(s.count > 0, "%s: empty slice", what);
        at += s.count;
    }
    CHECK(at == total, "%s: slices cover %lld of %lld", what, (long long) at, (long long) total);
}

static bool throws_with(const std::function<void()> & f, const char * needle) {
    try { f(); } catch (const std::exception & e) { return strstr(e.what(), needle) != nullptr; }
    return false;
}

// real V4 Flash sizes: 64 heads, 8 o-groups (8 heads each), head_dim 512, q_lora 1024, o_lora 1024 per group, n_embd 4096
static void test_dsv4_group_split_3_3_2() {
    printf("dsv4_group_split_3_3_2\n");
    const int H = 64, G = 8;
    for (ggml_type t : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_F16}) {
        const tp_tensor_shape qb = mk_shape({1024, 64 * 512}, t);
        const tp_tensor_shape oa = mk_shape({64 * 512 / 8, 8 * 1024}, t);
        const tp_tensor_shape ob = mk_shape({8 * 1024, 4096}, t);
        const tp_tensor_shape sk = mk_shape({64}, GGML_TYPE_F32);
        auto pq = plan_ranks("blk.7.attn_q_b.weight", qb, EQ3, H, G);
        auto po = plan_ranks("blk.7.attn_o_a.weight", oa, EQ3, H, G);
        auto pb = plan_ranks("blk.7.attn_o_b.weight", ob, EQ3, H, G);
        auto ps = plan_ranks("blk.7.attn_sink.weight", sk, EQ3, H, G);
        const int64_t heads[3]  = {24, 24, 16};
        const int64_t groups[3] = {3, 3, 2};
        for (int r = 0; r < 3; r++) {
            CHECK(pq[r].kind == tp_split::HEADS && pq[r].dim == 1 && pq[r].count == heads[r] * 512, "q_b rank %d count %lld", r, (long long) pq[r].count);
            CHECK(po[r].dim == 1 && po[r].count == groups[r] * 1024, "o_a rank %d count %lld", r, (long long) po[r].count);
            CHECK(pb[r].dim == 0 && pb[r].count == groups[r] * 1024, "o_b rank %d count %lld (row-parallel on ne0)", r, (long long) pb[r].count);
            CHECK(ps[r].dim == 0 && ps[r].count == heads[r], "sink rank %d count %lld", r, (long long) ps[r].count);
            // co-location: the head slice, the sink slice and the group slices describe the same heads
            CHECK(pq[r].begin == ps[r].begin * 512, "q_b begin %lld vs sink begin %lld", (long long) pq[r].begin, (long long) ps[r].begin);
            CHECK(ps[r].begin == po[r].begin / 1024 * 8, "sink begin %lld vs o_a group begin %lld", (long long) ps[r].begin, (long long) po[r].begin / 1024);
            CHECK(pb[r].begin == po[r].begin, "o_b begin %lld vs o_a begin %lld", (long long) pb[r].begin, (long long) po[r].begin);
        }
        check_tiles(pq, 64 * 512, "q_b"); check_tiles(po, 8 * 1024, "o_a"); check_tiles(pb, 8 * 1024, "o_b"); check_tiles(ps, 64, "sink");
        CHECK(tp_head_counts(H, 3, EQ3, G) == (std::vector<int64_t>{24, 24, 16}), "tp_head_counts with groups");
        CHECK(tp_group_counts(G, 3, EQ3) == (std::vector<int64_t>{3, 3, 2}), "tp_group_counts");
    }
    // K-quant alignment: a group slice is 1024 wide = 4 x 256, so Q4_K/Q6_K o_b passes; an o_lora_rank that is not a multiple of 256 must be refused
    CHECK(throws_with([&] { tp_plan_shard("blk.0.attn_o_b.weight", mk_shape({8 * 1000, 4096}, GGML_TYPE_Q4_K), 0, EQ3, GGML_TYPE_Q4_K, 64, 0, 8); },
                      "block size 256"), "Q4_K o_b with 1000-wide groups must name the block size");
    // GLM unchanged: no n_group means the 2-head granule and the old rules
    CHECK(tp_head_granule(64) == 2 && tp_head_counts(64, 3, EQ3) == (std::vector<int64_t>{22, 22, 20}), "glm head counts unchanged");
    CHECK(tp_head_granule(64, 8) == 8, "deepseek4 head granule is one o-group of heads");
    auto g = tp_plan_shard("blk.3.attn_q_b.weight", mk_shape({2048, 64 * 256}, GGML_TYPE_Q8_0), 2, EQ3, GGML_TYPE_Q8_0, 64, 0, 0);
    CHECK(g.count == 20 * 256 && g.begin == 44 * 256, "glm-dsa attn_q_b plan unchanged (22/22/20)");
    CHECK(throws_with([&] { tp_plan_shard("blk.0.attn_o_a.weight", mk_shape({4096, 8192}, GGML_TYPE_Q8_0), 0, EQ3, GGML_TYPE_Q8_0, 64, 0, 0); },
                      "n_group"), "attn_o_a without n_group must throw");
}

static void test_dsv4_expert_split_768_768_512() {
    printf("dsv4_expert_split_768_768_512\n");
    for (ggml_type t : {GGML_TYPE_MXFP4, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K}) {
        const tp_tensor_shape gu = mk_shape({4096, 2048, 256}, t);
        const tp_tensor_shape dn = mk_shape({2048, 4096, 256}, t);
        const int64_t        want[3] = {768, 768, 512};
        for (const char * n : {"blk.9.ffn_gate_exps.weight", "blk.9.ffn_up_exps.weight", "blk.9.ffn_gate_shexp.weight", "blk.9.ffn_up_shexp.weight"}) {
            auto p = plan_ranks(n, gu, EQ3, 64, 8);
            for (int r = 0; r < 3; r++) CHECK(p[r].dim == 1 && p[r].count == want[r], "%s rank %d count %lld", n, r, (long long) p[r].count);
            check_tiles(p, 2048, n);
        }
        for (const char * n : {"blk.9.ffn_down_exps.weight", "blk.9.ffn_down_shexp.weight"}) {
            auto p = plan_ranks(n, dn, EQ3, 64, 8);
            for (int r = 0; r < 3; r++) {
                CHECK(p[r].dim == 0 && p[r].count == want[r], "%s rank %d count %lld", n, r, (long long) p[r].count);
                CHECK(p[r].begin % 32 == 0 && p[r].count % 32 == 0, "%s rank %d not 32-aligned", n, r);
            }
            check_tiles(p, 2048, n);
        }
    }
    CHECK(tp_ff_counts(2048, 3, EQ3) == (std::vector<int64_t>{768, 768, 512}), "tp_ff_counts 2048");
    CHECK(tp_ff_granule(2048) == 256 && tp_ff_granule(96) == 32 && tp_ff_granule(100) == 1, "tp_ff_granule");
    // a share ratio that would land between granules is rounded to whole granules, never to 770
    for (const std::vector<double> & sh : {std::vector<double>{1, 1, 1}, {2, 1, 1}, {1.01, 1, 1}, {5, 3, 2}, {1, 3.3, 7}}) {
        auto c = tp_ff_counts(2048, 3, sh);
        int64_t sum = 0;
        for (auto v : c) { CHECK(v % 32 == 0 && v > 0, "count %lld not a positive multiple of 32", (long long) v); sum += v; }
        CHECK(sum == 2048, "counts sum to %lld", (long long) sum);
    }
    // a granule that does not divide the total is refused (the 770 case), and an unaligned slice of MXFP4 down is refused
    CHECK(throws_with([&] { tp_split_counts(2050, 3, EQ3, 32); }, "not a multiple of granule"), "2050 over granule 32 refused");
    CHECK(throws_with([&] { tp_check_alignment("blk.1.ffn_down_exps.weight", 1, 0, 770, 768, GGML_TYPE_MXFP4); }, "block size 32"), "begin 770 refused");
    CHECK(throws_with([&] { tp_check_alignment("blk.1.ffn_down_exps.weight", 1, 0, 768, 770, GGML_TYPE_MXFP4); }, "block size 32"), "count 770 refused");
    CHECK(throws_with([&] { tp_plan_shard("blk.1.ffn_down_exps.weight", mk_shape({2050, 4096, 4}, GGML_TYPE_MXFP4), 0, EQ3, GGML_TYPE_MXFP4, 64, 0, 8); },
                      "block size 32") ||
          throws_with([&] { tp_plan_shard("blk.1.ffn_down_exps.weight", mk_shape({2050, 4096, 4}, GGML_TYPE_MXFP4), 0, EQ3, GGML_TYPE_MXFP4, 64, 0, 8); }, "tp shard"),
          "an MXFP4 down whose ff is not block aligned must be refused");
}

// LLAMA_TP_FF_GRANULE / LLAMA_TP_FF_SHARES (Task 15): the FF split of the experts and the shared expert only (never the vocab or the o-groups) uses them. The same
// binary runs twice under ctest: mode "ffenv" with LLAMA_TP_FF_GRANULE=128 LLAMA_TP_FF_SHARES=6,5,5 (the env is read once per process), mode "" without.
static void test_dsv4_ff_env_override(bool env_set) {
    printf("dsv4_ff_env_override (%s)\n", env_set ? "env set" : "env unset");
    const tp_tensor_shape gu = mk_shape({4096, 2048, 256}, GGML_TYPE_MXFP4);
    const tp_tensor_shape dn = mk_shape({2048, 4096, 256}, GGML_TYPE_MXFP4);
    // the o-groups (attention) and the vocab (output head) keep the --tp-shares: 8 groups over 0.8,0.8,1.4 are 2/2/4 with or without the env
    const std::vector<double> sh = {0.8, 0.8, 1.4};
    auto gp = plan_ranks("blk.7.attn_o_a.weight", mk_shape({64 * 512 / 8, 8 * 1024}, GGML_TYPE_Q8_0), sh, 64, 8);
    const int64_t want_groups[3] = {2, 2, 4};
    for (int r = 0; r < 3; r++) CHECK(gp[r].dim == 1 && gp[r].count == want_groups[r] * 1024, "o_a rank %d count %lld (the o-groups keep --tp-shares)", r, (long long) gp[r].count);
    const std::vector<int64_t> want_ff = env_set ? std::vector<int64_t>{768, 640, 640} : std::vector<int64_t>{512, 512, 1024};   // 128-units 6,5,5 / 256-granules 2,2,4
    for (const char * n : {"blk.9.ffn_gate_exps.weight", "blk.9.ffn_up_exps.weight", "blk.9.ffn_gate_shexp.weight"}) {
        auto p = plan_ranks(n, gu, sh, 64, 8);
        for (int r = 0; r < 3; r++) CHECK(p[r].dim == 1 && p[r].count == want_ff[r], "%s rank %d count %lld want %lld", n, r, (long long) p[r].count, (long long) want_ff[r]);
        check_tiles(p, 2048, n);
    }
    auto pd = plan_ranks("blk.9.ffn_down_exps.weight", dn, sh, 64, 8);
    for (int r = 0; r < 3; r++) {
        CHECK(pd[r].dim == 0 && pd[r].count == want_ff[r], "down rank %d count %lld", r, (long long) pd[r].count);
        CHECK(pd[r].begin % 32 == 0 && pd[r].count % 32 == 0, "down rank %d not 32-aligned", r);
    }
    check_tiles(pd, 2048, "down");
    CHECK(tp_ff_counts(2048, 3, sh) == want_ff, "tp_ff_counts follows the same rule as the plan");
    CHECK(tp_ff_granule(2048) == (env_set ? 128 : 256), "granule");
    // the vocab slices are unchanged by the env
    auto vp = plan_ranks("output.weight", mk_shape({4096, 129280}, GGML_TYPE_Q8_0), sh, 64, 8);
    int64_t vsum = 0;
    for (int r = 0; r < 3; r++) vsum += vp[r].count;
    CHECK(vsum == 129280, "vocab covers exactly once");
    CHECK(vp[2].count > vp[0].count && std::llabs(vp[0].count - vp[1].count) <= 256, "vocab follows 0.8,0.8,1.4 (rank 2 the largest): %lld %lld %lld", (long long) vp[0].count, (long long) vp[1].count, (long long) vp[2].count);
}

// LLAMA_TP_GROUP_SHARES (Task 18D): the o-group split of the attention (wq_b heads, sink, wo_a, wo_b) only; the FF and the vocab keep their shares. Mode "groupenv" runs with
// LLAMA_TP_GROUP_SHARES=3,2,3 and the FF env unset (the env is read once per process); mode "" checks the unset behaviour.
static void test_dsv4_group_env_override(bool env_set) {
    printf("dsv4_group_env_override (%s)\n", env_set ? "env set" : "env unset");
    const std::vector<double> sh = {0.8, 0.8, 1.4};
    const int64_t want_groups[3] = {env_set ? 3 : 2, 2, env_set ? 3 : 4};
    auto gp = plan_ranks("blk.7.attn_o_a.weight", mk_shape({64 * 512 / 8, 8 * 1024}, GGML_TYPE_Q8_0), sh, 64, 8);
    auto bp = plan_ranks("blk.7.attn_o_b.weight", mk_shape({8 * 1024, 4096}, GGML_TYPE_Q8_0), sh, 64, 8);
    auto qp = plan_ranks("blk.7.attn_q_b.weight", mk_shape({1024, 64 * 512}, GGML_TYPE_Q8_0), sh, 64, 8);
    auto sp = plan_ranks("blk.7.attn_sink.weight", mk_shape({64}, GGML_TYPE_F32), sh, 64, 8);
    for (int r = 0; r < 3; r++) {
        CHECK(gp[r].count == want_groups[r] * 1024, "o_a rank %d count %lld", r, (long long) gp[r].count);
        CHECK(bp[r].count == want_groups[r] * 1024, "o_b rank %d count %lld", r, (long long) bp[r].count);
        CHECK(qp[r].count == want_groups[r] * 8 * 512, "q_b rank %d count %lld (whole o-groups of heads)", r, (long long) qp[r].count);
        CHECK(sp[r].count == want_groups[r] * 8, "sink rank %d count %lld", r, (long long) sp[r].count);
    }
    check_tiles(gp, 8192, "o_a"); check_tiles(bp, 8192, "o_b"); check_tiles(qp, 64 * 512, "q_b"); check_tiles(sp, 64, "sink");
    const auto gc = tp_group_counts(8, 3, sh);
    const auto hc = tp_head_counts(64, 3, sh, 8);
    for (int r = 0; r < 3; r++) {
        CHECK(gc[r] == want_groups[r], "tp_group_counts rank %d = %lld", r, (long long) gc[r]);
        CHECK(hc[r] == want_groups[r] * 8, "tp_head_counts rank %d = %lld", r, (long long) hc[r]);
    }
    // the FF and the vocab keep --tp-shares whatever the group env says (256-granules 2/2/4 of 8 = 512/512/1024)
    const std::vector<int64_t> want_ff = {512, 512, 1024};
    CHECK(tp_ff_counts(2048, 3, sh) == want_ff, "FF split unaffected by the group env");
    auto vp = plan_ranks("output.weight", mk_shape({4096, 129280}, GGML_TYPE_Q8_0), sh, 64, 8);
    CHECK(vp[2].count > vp[0].count && std::llabs(vp[0].count - vp[1].count) <= 256, "vocab follows 0.8,0.8,1.4");
    // glm (n_group 0) head counts never read the group env
    CHECK(tp_head_counts(64, 3, EQ3) == (std::vector<int64_t>{22, 22, 20}), "glm head counts unchanged");
}

static void test_dsv4_vocab_split_covers_exactly_once() {
    printf("dsv4_vocab_split_covers_exactly_once\n");
    for (ggml_type t : {GGML_TYPE_Q8_0, GGML_TYPE_F16, GGML_TYPE_Q6_K}) {
        const tp_tensor_shape out = mk_shape({4096, 129280}, t);
        for (const std::vector<double> & sh : {EQ3, std::vector<double>{2, 1, 1}, std::vector<double>{1, 1}, std::vector<double>{1, 1, 1, 1, 1}}) {
            auto p = plan_ranks("output.weight", out, sh, 64, 8);
            for (const auto & s : p) CHECK(s.kind == tp_split::VOCAB && s.dim == 1, "output is a VOCAB split on ne1");
            check_tiles(p, 129280, "output");
        }
        // exact cover by marking rows
        std::vector<int> hit(129280, 0);
        for (const auto & s : plan_ranks("output.weight", out, EQ3, 64, 8)) for (int64_t i = s.begin; i < s.begin + s.count; i++) hit[(size_t) i]++;
        bool once = true;
        for (int h : hit) once = once && h == 1;
        CHECK(once, "every vocab row owned by exactly one rank");
    }
    auto t = plan_ranks("token_embd.weight", mk_shape({4096, 129280}, GGML_TYPE_Q8_0), EQ3, 64, 8);
    CHECK(!t[0].absent && t[1].absent && t[2].absent, "token_embd on rank 0 only");
}

static void test_dsv4_any_split_accepted() {
    printf("dsv4_any_split_accepted\n");
    const int H = 64, G = 8;
    for (const std::vector<double> & sh : {EQ3, std::vector<double>{2, 1, 1}, std::vector<double>{1, 2, 3}, std::vector<double>{1, 1}, std::vector<double>{7, 5, 3}}) {
        const int n = (int) sh.size();
        auto gc = tp_group_counts(G, n, sh);
        auto hc = tp_head_counts(H, n, sh, G);
        int64_t gs = 0;
        for (int r = 0; r < n; r++) { CHECK(gc[r] >= 1, "rank %d has %lld groups", r, (long long) gc[r]); gs += gc[r]; CHECK(hc[r] == gc[r] * 8, "heads follow groups"); }
        CHECK(gs == G, "groups sum to %lld", (long long) gs);
        for (const char * nm : {"blk.5.attn_q_b.weight", "blk.5.attn_o_a.weight", "blk.5.attn_o_b.weight", "blk.5.attn_sink.weight",
                                "blk.5.ffn_gate_exps.weight", "blk.5.ffn_down_exps.weight", "blk.5.ffn_up_shexp.weight", "output.weight"}) {
            tp_tensor_shape full = strstr(nm, "attn_q_b") ? mk_shape({1024, 64 * 512}, GGML_TYPE_Q8_0)
                                 : strstr(nm, "attn_o_a") ? mk_shape({4096, 8192}, GGML_TYPE_Q8_0)
                                 : strstr(nm, "attn_o_b") ? mk_shape({8192, 4096}, GGML_TYPE_Q8_0)
                                 : strstr(nm, "attn_sink") ? mk_shape({64}, GGML_TYPE_F32)
                                 : strstr(nm, "down")     ? mk_shape({2048, 4096, 256}, GGML_TYPE_MXFP4)
                                 : strstr(nm, "output")   ? mk_shape({4096, 129280}, GGML_TYPE_Q8_0)
                                                          : mk_shape({4096, 2048, 256}, GGML_TYPE_MXFP4);
            auto p = plan_ranks(nm, full, sh, H, G);
            check_tiles(p, full.ne[p[0].dim], nm);
        }
    }
    // a share that leaves a rank with no group is a clear error, not an empty tensor somewhere later
    CHECK(throws_with([&] { tp_group_counts(G, 3, {1, 0, 0}); }, "no group") , "zero-share rank refused with a clear message");
    CHECK(throws_with([&] { tp_group_counts(8, 3, {100, 1, 1}); }, "no group"), "tiny share rounds to zero groups: refused");
    CHECK(throws_with([&] { tp_plan_shard("blk.5.attn_o_a.weight", mk_shape({4096, 8192}, GGML_TYPE_Q8_0), 1, {1, 0, 0}, GGML_TYPE_Q8_0, 64, 0, 8); }, "empty slice"),
          "plan refuses an empty o_a slice");
}

// ---- tiny GGUF fixtures (DSV4_TEST_GGUF = directory of tests/deepseek4/make_tiny_gguf.py) ----
static const char * dsv4_dir() { return getenv("DSV4_TEST_GGUF"); }

struct gfile {
    std::vector<uint8_t> blob;
    struct ent { tp_tensor_shape shape; uint64_t off; };
    std::map<std::string, ent> t;
    std::vector<std::string>   order;
    std::string                path;
};

static bool load_gfile(gfile & g, const std::string & path) {
    g.path = path;
    ggml_context * mctx = nullptr;
    gguf_init_params ip{ true, &mctx };
    gguf_context * gc = gguf_init_from_file(path.c_str(), ip);
    if (!gc) return false;
    const size_t doff = gguf_get_data_offset(gc);
    for (int64_t i = 0; i < gguf_get_n_tensors(gc); i++) {
        const std::string n = gguf_get_tensor_name(gc, i);
        ggml_tensor * mt = ggml_get_tensor(mctx, n.c_str());
        tp_tensor_shape s{};
        for (int d = 0; d < 4; d++) s.ne[d] = mt->ne[d];
        s.type = mt->type;
        g.t[n] = {s, doff + gguf_get_tensor_offset(gc, i)};
        g.order.push_back(n);
    }
    gguf_free(gc);
    ggml_free(mctx);
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    g.blob.resize((size_t) ftell(f));
    fseek(f, 0, SEEK_SET);
    const bool ok = fread(g.blob.data(), 1, g.blob.size(), f) == g.blob.size();
    fclose(f);
    return ok;
}

static std::vector<float> to_f32(ggml_type t, const uint8_t * d, int64_t n) {
    std::vector<float> o((size_t) n);
    if (t == GGML_TYPE_F32) { memcpy(o.data(), d, (size_t) n * 4); return o; }
    const ggml_type_traits * tr = ggml_get_type_traits(t);
    CHECK(tr && tr->to_float, "no dequant for %s", ggml_type_name(t));
    tr->to_float(d, o.data(), n);
    return o;
}

static int64_t nel(const tp_tensor_shape & s) { return s.ne[0] * s.ne[1] * s.ne[2] * s.ne[3]; }

static std::vector<float> full_f32(const gfile & g, const std::string & n) {
    const auto & e = g.t.at(n);
    return to_f32(e.shape.type, g.blob.data() + e.off, nel(e.shape));
}

// this rank's shard of tensor n as floats, read through tp_read_shard (the code under test), plus the shard
static std::vector<float> shard_f32(const gfile & g, const std::string & n, int rank, const std::vector<double> & shares, int n_head, int n_group, tp_shard * out = nullptr) {
    const auto & e = g.t.at(n);
    tp_shard     s = tp_plan_shard(n, e.shape, rank, shares, e.shape.type, n_head, 0, n_group);
    if (out) *out = s;
    tp_mem_source        src(g.blob.data(), g.blob.size());
    tp_tensor_shape      ss = tp_shard_shape(s, e.shape);
    std::vector<uint8_t> buf(tp_shard_nbytes(s, e.shape));
    CHECK(tp_read_shard(src, e.off, s, e.shape, buf.data(), n, rank) == buf.size(), "%s rank %d short read", n.c_str(), rank);
    return to_f32(ss.type, buf.data(), nel(ss));
}

static std::vector<float> rnd_vec(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(-1.f, 1.f);
    std::vector<float> v(n);
    for (auto & x : v) x = d(rng);
    return v;
}

// y[r] = sum_k W[r*ne0 + k] * x[k] for r in [0, rows)
static std::vector<float> matvec(const float * W, int64_t ne0, int64_t rows, const float * x) {
    std::vector<float> y((size_t) rows);
    for (int64_t r = 0; r < rows; r++) {
        double a = 0;
        for (int64_t k = 0; k < ne0; k++) a += (double) W[r * ne0 + k] * x[k];
        y[(size_t) r] = (float) a;
    }
    return y;
}

static bool close_vec(const std::vector<float> & a, const std::vector<float> & b, float tol) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); i++) {
        if (!(fabsf(a[i] - b[i]) <= tol * (1.f + fabsf(b[i])))) return false;
    }
    return true;
}

static std::string dsv4_meta_name(const char * f) { return std::string(dsv4_dir()) + "/" + f; }

static void numeric_attn(const gfile & g, int il, const std::vector<double> & shares, int n_head, int n_group, int hd, int o_lora, const char * tag) {
    const int      n = (int) shares.size();
    const std::string P = "blk." + std::to_string(il) + ".";
    const int      hpg = n_head / n_group;
    // full reference
    auto qb  = full_f32(g, P + "attn_q_b.weight");
    auto oa  = full_f32(g, P + "attn_o_a.weight");
    auto ob  = full_f32(g, P + "attn_o_b.weight");
    auto sk  = full_f32(g, P + "attn_sink.weight");
    const int64_t q_lora = g.t.at(P + "attn_q_b.weight").shape.ne[0];
    const int64_t n_embd = g.t.at(P + "attn_o_b.weight").shape.ne[1];
    auto x   = rnd_vec((size_t) q_lora, 11u + il);
    auto y_q = matvec(qb.data(), q_lora, (int64_t) n_head * hd, x.data());           // all heads' q
    auto a   = rnd_vec((size_t) n_head * hd, 23u + il);                              // attention output of every head
    const int64_t gin = (int64_t) hpg * hd;                                          // o_a ne0
    std::vector<float> z((size_t) n_group * o_lora);                                 // grouped low-rank projection
    for (int gi = 0; gi < n_group; gi++) {
        auto zg = matvec(oa.data() + (size_t) gi * o_lora * gin, gin, o_lora, a.data() + (size_t) gi * gin);
        memcpy(z.data() + (size_t) gi * o_lora, zg.data(), (size_t) o_lora * 4);
    }
    auto y_full = matvec(ob.data(), (int64_t) n_group * o_lora, n_embd, z.data());
    // sharded
    std::vector<float> q_cat, sk_cat, z_cat, y_sum((size_t) n_embd, 0.f);
    for (int r = 0; r < n; r++) {
        tp_shard sq, ss, sa, sb;
        auto qb_r = shard_f32(g, P + "attn_q_b.weight", r, shares, n_head, n_group, &sq);
        auto sk_r = shard_f32(g, P + "attn_sink.weight", r, shares, n_head, n_group, &ss);
        auto oa_r = shard_f32(g, P + "attn_o_a.weight", r, shares, n_head, n_group, &sa);
        auto ob_r = shard_f32(g, P + "attn_o_b.weight", r, shares, n_head, n_group, &sb);
        const int64_t lh = ss.count, lg = sa.count / o_lora;
        CHECK(sq.count == lh * hd && lh == lg * hpg, "%s rank %d: heads %lld groups %lld", tag, r, (long long) lh, (long long) lg);
        // partial q for the local heads = the matching rows of the full q
        auto yq_r = matvec(qb_r.data(), q_lora, sq.count, x.data());
        q_cat.insert(q_cat.end(), yq_r.begin(), yq_r.end());
        sk_cat.insert(sk_cat.end(), sk_r.begin(), sk_r.end());
        // local grouped projection reads the local heads' attention output (the heads of the local sink slice)
        std::vector<float> zr;
        for (int64_t gi = 0; gi < lg; gi++) {
            auto zg = matvec(oa_r.data() + (size_t) gi * o_lora * gin, gin, o_lora, a.data() + (size_t) (ss.begin * hd + gi * gin));
            zr.insert(zr.end(), zg.begin(), zg.end());
        }
        z_cat.insert(z_cat.end(), zr.begin(), zr.end());
        // row-parallel o_b on the same groups: partial outputs sum
        auto yr = matvec(ob_r.data(), sb.count, n_embd, zr.data());
        for (int64_t i = 0; i < n_embd; i++) y_sum[(size_t) i] += yr[(size_t) i];
    }
    CHECK(close_vec(q_cat, y_q, 0.f), "%s blk.%d: concatenated wq_b outputs differ from the full q", tag, il);
    CHECK(sk_cat == sk, "%s blk.%d: concatenated attn_sink differs", tag, il);
    CHECK(close_vec(z_cat, z, 0.f), "%s blk.%d: concatenated wo_a outputs differ from the full grouped projection", tag, il);
    CHECK(close_vec(y_sum, y_full, 1e-4f), "%s blk.%d: summed wo_b partials differ from the full output", tag, il);
}

static void numeric_ffn(const gfile & g, const std::string & gate, const std::string & up, const std::string & down, const std::vector<double> & shares,
                        int n_head, int n_group, const char * tag) {
    const int n = (int) shares.size();
    const auto & ge = g.t.at(gate);
    const int64_t n_embd = ge.shape.ne[0], ff = ge.shape.ne[1], ne = ge.shape.ne[2];
    auto G = full_f32(g, gate), U = full_f32(g, up), D = full_f32(g, down);
    auto x = rnd_vec((size_t) n_embd, 5u);
    auto act = [](float v) { return v / (1.f + expf(-v)); };
    std::vector<std::vector<float>> y_full((size_t) ne), y_sum((size_t) ne, std::vector<float>((size_t) n_embd, 0.f));
    for (int64_t e = 0; e < ne; e++) {
        auto gg = matvec(G.data() + (size_t) (e * ff * n_embd), n_embd, ff, x.data());
        auto uu = matvec(U.data() + (size_t) (e * ff * n_embd), n_embd, ff, x.data());
        std::vector<float> h((size_t) ff);
        for (int64_t i = 0; i < ff; i++) h[(size_t) i] = act(gg[(size_t) i]) * uu[(size_t) i];
        y_full[(size_t) e] = matvec(D.data() + (size_t) (e * n_embd * ff), ff, n_embd, h.data());
    }
    for (int r = 0; r < n; r++) {
        tp_shard sg, su, sd;
        auto Gr = shard_f32(g, gate, r, shares, n_head, n_group, &sg);
        auto Ur = shard_f32(g, up, r, shares, n_head, n_group, &su);
        auto Dr = shard_f32(g, down, r, shares, n_head, n_group, &sd);
        CHECK(sg.dim == 1 && su.dim == 1 && sd.dim == 0 && sg.count == sd.count && sg.begin == sd.begin && sg.begin == su.begin, "%s rank %d gate/up/down slices disagree", tag, r);
        const int64_t c = sg.count;
        for (int64_t e = 0; e < ne; e++) {
            auto gg = matvec(Gr.data() + (size_t) (e * c * n_embd), n_embd, c, x.data());
            auto uu = matvec(Ur.data() + (size_t) (e * c * n_embd), n_embd, c, x.data());
            std::vector<float> h((size_t) c);
            for (int64_t i = 0; i < c; i++) h[(size_t) i] = act(gg[(size_t) i]) * uu[(size_t) i];
            auto yr = matvec(Dr.data() + (size_t) (e * n_embd * c), c, n_embd, h.data());
            for (int64_t i = 0; i < n_embd; i++) y_sum[(size_t) e][(size_t) i] += yr[(size_t) i];
        }
    }
    for (int64_t e = 0; e < ne; e++) CHECK(close_vec(y_sum[(size_t) e], y_full[(size_t) e], 1e-3f), "%s expert %lld: summed partial FFNs differ from the full FFN", tag, (long long) e);
}

static void test_dsv4_numeric_reassembly() {
    printf("dsv4_numeric_reassembly\n");
    if (!dsv4_dir()) { printf("  SKIP (DSV4_TEST_GGUF not set)\n"); return; }
    for (const char * fn : {"dsv4-tiny-f32.gguf", "dsv4-tiny.gguf"}) {
        gfile g;
        CHECK(load_gfile(g, dsv4_meta_name(fn)), "read %s", fn);
        if (g.t.empty()) continue;
        // tiny model: 12 heads, 3 o-groups (4 heads each), head_dim 48, o_lora_rank 48
        for (const std::vector<double> & sh : {EQ3, std::vector<double>{1, 1}, std::vector<double>{2, 1, 1}}) {
            for (int il : {0, 2, 3, 5}) {
                char tag[64];
                snprintf(tag, sizeof tag, "%s shares=%zu", fn, sh.size());
                numeric_attn(g, il, sh, 12, 3, 48, 48, tag);
                const std::string P = "blk." + std::to_string(il) + ".";
                numeric_ffn(g, P + "ffn_gate_exps.weight", P + "ffn_up_exps.weight", P + "ffn_down_exps.weight", sh, 12, 3, tag);
                numeric_ffn(g, P + "ffn_gate_shexp.weight", P + "ffn_up_shexp.weight", P + "ffn_down_shexp.weight", sh, 12, 3, tag);
            }
        }
        printf("  %s: wq_b/sink/wo_a/wo_b/experts/shexp partial results reassemble for 1:1:1, 1:1, 2:1:1\n", fn);
    }
    // 3:1:1 gives one rank no group of the 3 -> clear error from the plan
    gfile g;
    if (load_gfile(g, dsv4_meta_name("dsv4-tiny-f32.gguf"))) {
        const auto & e = g.t.at("blk.0.attn_o_a.weight");
        bool any = false;
        for (int r = 0; r < 3; r++) any = any || throws_with([&] { tp_plan_shard("blk.0.attn_o_a.weight", e.shape, r, {3, 1, 1}, e.shape.type, 12, 0, 3); }, "empty slice");
        CHECK(any, "3:1:1 over 3 groups leaves a rank empty and must be refused");
    }
}

// expected plan of every deepseek4 base tensor name; anything else is a failure (no silent default)
struct dsv4_expect { const char * base; tp_split kind; int dim; };
static const dsv4_expect DSV4_EXPECT[] = {
    {"attn_q_b.weight", tp_split::HEADS, 1}, {"attn_sink.weight", tp_split::HEADS, 0},
    {"attn_o_a.weight", tp_split::COL, 1},   {"attn_o_b.weight", tp_split::ROW, 0},
    {"ffn_gate_exps.weight", tp_split::EXPERT_FF, 1}, {"ffn_up_exps.weight", tp_split::EXPERT_FF, 1}, {"ffn_down_exps.weight", tp_split::EXPERT_FF, 0},
    {"ffn_gate_shexp.weight", tp_split::COL, 1}, {"ffn_up_shexp.weight", tp_split::COL, 1}, {"ffn_down_shexp.weight", tp_split::ROW, 0},
    {"output.weight", tp_split::VOCAB, 1},
    // replicated
    {"attn_norm.weight", tp_split::NONE, 0}, {"ffn_norm.weight", tp_split::NONE, 0}, {"output_norm.weight", tp_split::NONE, 0},
    {"hc_attn_fn.weight", tp_split::NONE, 0}, {"hc_attn_base.weight", tp_split::NONE, 0}, {"hc_attn_scale.weight", tp_split::NONE, 0},
    {"hc_ffn_fn.weight", tp_split::NONE, 0}, {"hc_ffn_base.weight", tp_split::NONE, 0}, {"hc_ffn_scale.weight", tp_split::NONE, 0},
    {"hc_head_fn.weight", tp_split::NONE, 0}, {"hc_head_base.weight", tp_split::NONE, 0}, {"hc_head_scale.weight", tp_split::NONE, 0},
    {"attn_q_a.weight", tp_split::NONE, 0}, {"attn_q_a_norm.weight", tp_split::NONE, 0}, {"attn_kv.weight", tp_split::NONE, 0}, {"attn_kv_norm.weight", tp_split::NONE, 0},
    {"ffn_gate_inp.weight", tp_split::NONE, 0}, {"ffn_gate_tid2eid.weight", tp_split::NONE, 0}, {"exp_probs_b.bias", tp_split::NONE, 0},
    {"compressor.wkv.weight", tp_split::NONE, 0}, {"compressor.wgate.weight", tp_split::NONE, 0}, {"compressor.ape.weight", tp_split::NONE, 0}, {"compressor.norm.weight", tp_split::NONE, 0},
    {"indexer.wq_b.weight", tp_split::NONE, 0}, {"indexer.weights_proj.weight", tp_split::NONE, 0}, {"indexer.wkv.weight", tp_split::NONE, 0},
    {"indexer.wgate.weight", tp_split::NONE, 0}, {"indexer.ape.weight", tp_split::NONE, 0}, {"indexer.norm.weight", tp_split::NONE, 0},
    // V4.1 CSA2 & Engram
    {"indexer.wk.weight", tp_split::NONE, 0}, {"indexer.k_norm.weight", tp_split::NONE, 0},
    {"engram_embed.weight", tp_split::VOCAB, 1}, {"engram_wkv.weight", tp_split::NONE, 0},
    {"engram_q_weight.weight", tp_split::NONE, 0}, {"engram_k_weight.weight", tp_split::NONE, 0},
};

static std::string strip_layer(const std::string & n) {
    if (n.rfind("blk.", 0) != 0) return n;
    size_t i = 4;
    while (i < n.size() && isdigit((unsigned char) n[i])) i++;
    return n.substr(i + 1);
}

static void test_dsv4_every_tensor_has_a_rule() {
    printf("dsv4_every_tensor_has_a_rule\n");
    if (!dsv4_dir()) { printf("  SKIP (DSV4_TEST_GGUF not set)\n"); return; }
    gfile g;
    CHECK(load_gfile(g, dsv4_meta_name("dsv4-tiny-mtp.gguf")), "read the mtp tiny GGUF");
    std::set<std::string> seen_base;
    size_t n_sharded = 0, n_repl = 0, n_excl = 0;
    for (const auto & n : g.order) {
        const auto & e = g.t.at(n);
        const int    il = n.rfind("blk.", 0) == 0 ? atoi(n.c_str() + 4) : -1;
        const std::string base = strip_layer(n);
        for (int r = 0; r < 3; r++) {
            tp_shard s = tp_plan_shard(n, e.shape, r, EQ3, e.shape.type, 12, 6, 3);
            if (il >= 6) { CHECK(s.kind == tp_split::EXCLUDED, "%s must be EXCLUDED (mtp stage)", n.c_str()); if (r == 0) n_excl++; continue; }
            if (base == "token_embd.weight") { CHECK(s.absent == (r != 0) && s.kind == tp_split::NONE, "token_embd rank %d", r); continue; }
            const dsv4_expect * ex = nullptr;
            for (const auto & c : DSV4_EXPECT) if (base == c.base) ex = &c;
            CHECK(ex != nullptr, "tensor %s has no entry in the deepseek4 rule table of this test", n.c_str());
            if (!ex) continue;
            CHECK(s.kind == ex->kind && (ex->kind == tp_split::NONE || s.dim == ex->dim), "%s rank %d plan kind %d dim %d, want %d/%d", n.c_str(), r, (int) s.kind, s.dim, (int) ex->kind, ex->dim);
            if (r == 0) { (ex->kind == tp_split::NONE ? n_repl : n_sharded)++; seen_base.insert(base); }
        }
    }
    // V4.1 tensors (not present in the V4.0 tiny GGUF): verify tp_plan_shard directly
    {
        struct v41_probe { const char * name; tp_tensor_shape shape; tp_split kind; int dim; };
        const v41_probe probes[] = {
            {"blk.1.indexer.wk.weight",       mk_shape({64, 32},    GGML_TYPE_F32), tp_split::NONE, 0},
            {"blk.1.indexer.k_norm.weight",   mk_shape({32},        GGML_TYPE_F32), tp_split::NONE, 0},
            {"blk.1.engram_embed.weight",     mk_shape({32, 10007}, GGML_TYPE_F32), tp_split::VOCAB, 1},
            {"blk.1.engram_wkv.weight",       mk_shape({128, 320},  GGML_TYPE_F32), tp_split::NONE, 0},
            {"blk.1.engram_q_weight.weight",  mk_shape({64, 4},     GGML_TYPE_F32), tp_split::NONE, 0},
            {"blk.1.engram_k_weight.weight",  mk_shape({64, 4},     GGML_TYPE_F32), tp_split::NONE, 0},
        };
        for (const auto & p : probes) {
            int64_t total_eng = 0;
            for (int r = 0; r < 3; ++r) {
                tp_shard s = tp_plan_shard(p.name, p.shape, r, EQ3, GGML_TYPE_F32, 12, 6, 3);
                CHECK(s.kind == p.kind && (p.kind == tp_split::NONE || s.dim == p.dim),
                      "v41 %s rank %d plan kind %d dim %d, want %d/%d", p.name, r, (int) s.kind, s.dim, (int) p.kind, p.dim);
                if (p.kind == tp_split::VOCAB) total_eng += s.count;
            }
            if (p.kind == tp_split::VOCAB) {
                CHECK(total_eng == 10007, "v41 engram_embed 3-rank partition sums to prime 10007 (got %lld)", (long long) total_eng);
            }
            seen_base.insert(strip_layer(p.name));
        }
    }
    // the shared name list (tests/deepseek4/gguf_names.txt) must be fully covered by the tiny mtp GGUF + this table
    FILE * f = fopen(DSV4_NAMES_FILE, "r");
    CHECK(f != nullptr, "open %s", DSV4_NAMES_FILE);
    size_t listed = 0;
    if (f) {
        char line[256];
        while (fgets(line, sizeof line, f)) {
            if (strncmp(line, "tensor ", 7) != 0) continue;
            std::string nm(line + 7);
            while (!nm.empty() && (nm.back() == '\n' || nm.back() == '\r' || nm.back() == ' ')) nm.pop_back();
            listed++;
            if (nm.find("dspark.") != std::string::npos) continue; // blk.%d.dspark.*: excluded by layer index, checked above
            std::string b = nm.rfind("blk.%d.", 0) == 0 ? nm.substr(7) : nm;
            bool found = false;
            for (const auto & s : seen_base) found = found || s.rfind(b + ".", 0) == 0;
            found = found || b == "token_embd";
            CHECK(found, "gguf_names.txt tensor '%s' is not in the tiny GGUF/rule table", nm.c_str());
        }
        fclose(f);
    }
    CHECK(listed > 40, "names file parsed (%zu)", listed);
    // an unknown deepseek4 name must not be replicated silently; glm-dsa (n_group 0) keeps replicating unknown names
    CHECK(throws_with([&] { tp_plan_shard("blk.1.attn_bogus.weight", mk_shape({8, 8}, GGML_TYPE_F32), 0, EQ3, GGML_TYPE_F32, 12, 6, 3); }, "no deepseek4 shard rule"),
          "unknown deepseek4 tensor throws");
    CHECK(tp_plan_shard("blk.1.attn_bogus.weight", mk_shape({8, 8}, GGML_TYPE_F32), 0, EQ3, GGML_TYPE_F32, 12, 6, 0).kind == tp_split::NONE, "glm unknown name still replicated");
    printf("  %zu tensors: %zu sharded, %zu replicated, %zu mtp excluded kinds\n", g.order.size(), n_sharded, n_repl, n_excl);
}

// ---- loader on the tiny deepseek4 GGUFs, ranks 0,1,2 ----
// scatters the per-rank slices back into a full-size buffer by coordinates (independent of ref_slice / tp_read_shard)
static std::vector<uint8_t> reassemble(const tp_tensor_shape & full, const std::vector<tp_shard> & sh, const std::vector<std::vector<uint8_t>> & rank_bytes, std::vector<int> * cover) {
    const size_t  bs  = ggml_type_size(full.type);
    const int64_t bl  = ggml_blck_size(full.type);
    const int64_t nbk = full.ne[0] / bl;
    std::vector<uint8_t> out((size_t) (nbk * full.ne[1] * full.ne[2] * full.ne[3]) * bs, 0);
    cover->assign(out.size() / bs, 0);
    for (size_t r = 0; r < sh.size(); r++) {
        int64_t lo[4] = {0, 0, 0, 0}, ln[4] = {full.ne[0], full.ne[1], full.ne[2], full.ne[3]};
        lo[sh[r].dim] = sh[r].begin; ln[sh[r].dim] = sh[r].count;
        const int64_t lbk = ln[0] / bl;
        size_t        at  = 0;
        for (int64_t i3 = 0; i3 < ln[3]; i3++) for (int64_t i2 = 0; i2 < ln[2]; i2++) for (int64_t i1 = 0; i1 < ln[1]; i1++) {
            for (int64_t k = 0; k < lbk; k++) {
                const int64_t gk = (lo[0] / bl) + k;
                const size_t  bi = (size_t) ((((lo[3] + i3) * full.ne[2] + lo[2] + i2) * full.ne[1] + lo[1] + i1) * nbk + gk);
                memcpy(out.data() + bi * bs, rank_bytes[r].data() + at, bs);
                (*cover)[bi]++;
                at += bs;
            }
        }
        CHECK(at == rank_bytes[r].size(), "rank %zu slice bytes consumed %zu of %zu", r, at, rank_bytes[r].size());
    }
    return out;
}

static void load_all(loaded & L, const std::string & path, tp_shard_context * tp, const std::vector<std::string> & names) {
    std::vector<std::string> splits;
    L.ml = std::make_unique<llama_model_loader>(nullptr, nullptr, nullptr, path, splits, nullptr, LLAMA_LOAD_MODE_NONE, true, false, false, nullptr, nullptr);
    L.ml->tp = tp;
    ggml_init_params ip{ ggml_tensor_overhead() * (names.size() + 8), nullptr, true };
    L.ctx = ggml_init(ip);
    for (const auto & n : names) {
        ggml_tensor * m = L.ml->get_tensor_meta(n.c_str());
        std::vector<int64_t> ne(m->ne, m->ne + 4);
        ggml_tensor * t = L.ml->create_tensor(L.ctx, n, {ne[0], ne[1], ne[2], ne[3]}, 0);
        if (t) L.t[n] = t; // EXCLUDED tensors come back null
    }
    L.buf = ggml_backend_alloc_ctx_tensors_from_buft(L.ctx, ggml_backend_cpu_buffer_type());
    CHECK(L.buf != nullptr, "alloc");
    L.ml->init_mappings(false);
    std::vector<ggml_backend_buffer_t> bufs;
    CHECK(L.ml->load_all_data(L.ctx, bufs, nullptr, nullptr, nullptr), "load_all_data");
}

static void test_dsv4_loader_three_ranks(const char * fn, int n_main) {
    printf("dsv4_loader_three_ranks %s\n", fn);
    const std::string path = dsv4_meta_name(fn);
    gfile g;
    CHECK(load_gfile(g, path), "read %s", fn);
    std::vector<std::string> names = g.order;
    loaded ref;
    load_all(ref, path, nullptr, names);
    for (const std::vector<double> & sh : {EQ3, std::vector<double>{2, 1, 1}}) {
        loaded L[3];
        for (int r = 0; r < 3; r++) {
            tp_shard_context ctx;
            ctx.enabled = true; ctx.rank = r; ctx.n_ranks = 3; ctx.shares = sh;
            ctx.n_head = 12; ctx.n_group = 3; ctx.n_main_layers = n_main;
            load_all(L[r], path, &ctx, names);
        }
        size_t n_union = 0, n_same = 0, n_excl = 0;
        for (const auto & n : names) {
            const ggml_tensor *   rt   = ref.t.at(n);
            const tp_tensor_shape full = meta_shape(rt);
            const int il = n.rfind("blk.", 0) == 0 ? atoi(n.c_str() + 4) : -1;
            if (n_main > 0 && il >= n_main) {
                for (int r = 0; r < 3; r++) CHECK(L[r].t.find(n) == L[r].t.end(), "%s must not be created on rank %d", n.c_str(), r);
                n_excl++;
                continue;
            }
            std::vector<tp_shard> plans;
            for (int r = 0; r < 3; r++) plans.push_back(tp_plan_shard(n, full, r, sh, full.type, 12, n_main, 3));
            if (n == "token_embd.weight") {
                CHECK(memcmp(L[0].t.at(n)->data, rt->data, ggml_nbytes(rt)) == 0, "token_embd on rank 0 is the full tensor");
                for (int r = 1; r < 3; r++) CHECK(L[r].t.at(n)->ne[1] == 1, "token_embd stub on rank %d", r);
                continue;
            }
            if (plans[0].kind == tp_split::NONE) {
                for (int r = 0; r < 3; r++) {
                    const ggml_tensor * t = L[r].t.at(n);
                    CHECK(ggml_nbytes(t) == ggml_nbytes(rt) && memcmp(t->data, rt->data, ggml_nbytes(rt)) == 0, "%s replicated tensor differs on rank %d", n.c_str(), r);
                }
                n_same++;
                continue;
            }
            std::vector<std::vector<uint8_t>> rb;
            size_t total = 0;
            for (int r = 0; r < 3; r++) {
                const ggml_tensor * t = L[r].t.at(n);
                tp_tensor_shape ss = tp_shard_shape(plans[r], full);
                bool shape_ok = true;
                for (int i = 0; i < 4; i++) shape_ok = shape_ok && t->ne[i] == ss.ne[i];
                CHECK(shape_ok, "%s rank %d loaded shape differs from the plan", n.c_str(), r);
                rb.emplace_back((const uint8_t *) t->data, (const uint8_t *) t->data + ggml_nbytes(t));
                total += ggml_nbytes(t);
            }
            CHECK(total == ggml_nbytes(rt), "%s: shard bytes %zu != full bytes %zu", n.c_str(), total, ggml_nbytes(rt));
            std::vector<int> cover;
            auto full_bytes = reassemble(full, plans, rb, &cover);
            bool once = true;
            for (int c : cover) once = once && c == 1;
            CHECK(once, "%s: a block is owned by zero or two ranks", n.c_str());
            CHECK(full_bytes.size() == ggml_nbytes(rt) && memcmp(full_bytes.data(), rt->data, ggml_nbytes(rt)) == 0, "%s: union of shards != full tensor", n.c_str());
            n_union++;
        }
        printf("  shares %.0f:%.0f:%.0f: %zu sharded tensors reassemble byte-exact, %zu replicated identical on 3 ranks, %zu mtp tensors absent\n",
               sh[0], sh[1], sh[2], n_union, n_same, n_excl);
    }
}

static void test_dsv4_loader() {
    if (!dsv4_dir()) { printf("dsv4_loader_*: SKIP (DSV4_TEST_GGUF not set)\n"); return; }
    test_dsv4_loader_three_ranks("dsv4-tiny-f32.gguf", 6);
    test_dsv4_loader_three_ranks("dsv4-tiny.gguf", 6);
    test_dsv4_loader_three_ranks("dsv4-tiny-mtp.gguf", 6);
}

int main(int argc, char ** argv) {
    if (argc > 1 && std::string(argv[1]) == "ffenv") {   // the env-override mode: only the override test (the rest of the file assumes the historical granules)
        test_dsv4_ff_env_override(true);
        if (g_fail) { printf("FAILED: %d check(s)\n", g_fail.load()); return 1; }
        printf("test-tp-shard ffenv: PASS\n");
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "groupenv") {   // LLAMA_TP_GROUP_SHARES=3,2,3 set by ctest
        test_dsv4_group_env_override(true);
        if (g_fail) { printf("FAILED: %d check(s)\n", g_fail.load()); return 1; }
        printf("test-tp-shard groupenv: PASS\n");
        return 0;
    }
    test_shares_sum_to_full();
    test_plan_shapes();
    test_read_shard_byte_identical();
    test_alignment_assert();
    test_stream_bulk_and_bandwidth();
    test_nextn_excluded();
    test_recv_idle_timeout_is_generous();
    test_stream_sender_dies_mid_tensor();
    test_crc32c();
    test_stream_corruption_detected();
    test_dsv4_group_split_3_3_2();
    test_dsv4_expert_split_768_768_512();
    test_dsv4_ff_env_override(false);
    test_dsv4_group_env_override(false);
    test_dsv4_vocab_split_covers_exactly_once();
    test_dsv4_any_split_accepted();
    test_dsv4_numeric_reassembly();
    test_dsv4_every_tensor_has_a_rule();
    test_dsv4_loader();
    {
        // DeepSeek-V4/V4.1 LLAMA_TP_REPLICATE_OUTPUT=1: rank 0 holds full output.weight, workers absent
        const auto out_shape = mk_shape({5120, 129280}, GGML_TYPE_Q8_0);
#ifdef _WIN32
        _putenv_s("LLAMA_TP_REPLICATE_OUTPUT", "1");
#else
        setenv("LLAMA_TP_REPLICATE_OUTPUT", "1", 1);
#endif
        for (int r = 0; r < 3; ++r) {
            tp_shard s = tp_plan_shard("output.weight", out_shape, r, {1, 1, 1}, GGML_TYPE_Q8_0, 64, 40, 8);
            CHECK(s.kind == tp_split::NONE, "dsv4 rep_out rank %d kind must be NONE", r);
            CHECK(s.absent == (r != 0), "dsv4 rep_out rank %d absent=%d", r, (int) s.absent);
            if (r == 0) {
                auto sh = tp_shard_shape(s, out_shape);
                CHECK(sh.ne[0] == 5120 && sh.ne[1] == 129280, "dsv4 rep_out rank 0 must keep full vocab");
            } else {
                CHECK(tp_shard_nbytes(s, out_shape) == 0, "dsv4 rep_out worker rank %d must have 0 bytes", r);
            }
        }
#ifdef _WIN32
        _putenv_s("LLAMA_TP_REPLICATE_OUTPUT", "");
#else
        unsetenv("LLAMA_TP_REPLICATE_OUTPUT");
#endif
        tp_shard s0 = tp_plan_shard("output.weight", out_shape, 0, {1, 1, 1}, GGML_TYPE_Q8_0, 64, 40, 8);
        CHECK(s0.kind == tp_split::VOCAB && !s0.absent, "dsv4 default output.weight must be VOCAB sharded");
    }

    if (!gguf_path()) {
        printf("test_loader_*: SKIP (GLM_DSA_TEST_GGUF not set)\n");
    } else {
        test_loader_single_process_unchanged();
        auto   names = subset_names(gguf_path(), true);
        loaded ref;
        {
            tp_shard_context off; // TP disabled: the reference is the plain single-process load
            load_subset(ref, gguf_path(), nullptr, names);
        }
        test_loader_three_rank_shards(ref, names);
        test_worker_streaming(ref, names);
    }

    if (g_fail) {
        printf("FAILED: %d check(s)\n", g_fail.load());
        return 1;
    }
    printf("ALL PASSED\n");
    return 0;
}
