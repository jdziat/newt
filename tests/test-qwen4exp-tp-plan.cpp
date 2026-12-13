// qwen4exp (Qwen3.8-Flash-Next) tensor-parallel shard plan, on the REAL geometry (no model file, no GPU, no comm).
//
// What is checked, each against an oracle that does not call the plan's own helpers:
//   tiling      every planned tensor is cut into runs that cover its split dim exactly once on the union of the ranks
//   GQA         24 q heads over 2 kv heads: the local head j of a rank must read the SAME kv head as the global head it is (ratio 12:1)
//   GDN         the v part of the fused qkv / z / beta / alpha / a / dt / conv1d / out is the converter's TILED order (v head j uses k head
//               j % 16). A rank's local layout must again be a tiled GDN with its own k heads, so the graph needs no change
//   alignment   every run starts and ends on the quantization block of the tensor's real type
//   budget      per-rank bytes of the UD-Q4_K_XL class sizes (design doc section 6), replicated-class bytes included
// `--gguf FILE` plans the tensors of a real GGUF header (no tensor data is read) and prints the per-rank bytes: the dry run of the GPU window.
//
// Usage: test-qwen4exp-tp-plan [--gguf FILE] [--shares a,b,c]
#include "ggml.h"
#include "gguf.h"

#include "../src/llama-tp-shard.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <string>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); exit(1); } } while (0)
#define CHECKF(cond, ...) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d): ", #cond, __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); exit(1); } } while (0)

// the real model (config.json + the GGUF headers read in the design doc). Default: Qwen3.8-Flash-Next; `--geometry qwen4`: Qwen4-35B-A3B
// (config.json at commit 849378c8: hidden 2048, 40 layers, 16 query / 2 KV heads of 256, GDN 16 K / 32 V heads of 128, 256 experts, FF 512)
static int64_t D = 2560, HC = 4, HCD = HC * D, HC_LR = 320;
static int64_t NH = 24, NKV = 2, HD = 256;               // attention
static int64_t HK = 16, VPK = 3, HV = HK * VPK, GD = 128; // GDN: 16 k heads, 48 v heads, head dim 128
static int64_t NEXP = 512, FF = 640, VOCAB = 248320, NL = 48;
static int64_t CONV_DIM = 2 * HK * GD + HV * GD;         // 10240
static int64_t VALUE_DIM = HV * GD;                      // 6144
static int64_t PLE_ROWS = 320001536LL, PLE_DIM = 160;    // the n-gram table [rows, head dim]
static bool    G_QWEN4 = false;

static void use_qwen4_geometry() {
    G_QWEN4 = true;
    D = 2048; HC = 4; HCD = HC * D; HC_LR = 256;
    NH = 16; NKV = 2; HD = 256;
    HK = 16; VPK = 2; HV = HK * VPK; GD = 128;
    NEXP = 256; FF = 512; VOCAB = 248320; NL = 40;
    CONV_DIM = 2 * HK * GD + HV * GD;   // 8192
    VALUE_DIM = HV * GD;                // 4096
    PLE_ROWS = 160003584LL; PLE_DIM = 128;   // 128 shards x 1,250,028 rows
}

static tp_q4x_geom geom() {
    tp_q4x_geom g;
    g.n_head = (int) NH; g.n_head_kv = (int) NKV; g.head_dim = (int) HD;
    g.gdn_k_heads = (int) HK; g.gdn_v_per_k = (int) VPK; g.gdn_head_dim = (int) GD;
    return g;
}

struct tens { std::string name; tp_tensor_shape full; };

static tp_tensor_shape shp(ggml_type t, int64_t a, int64_t b = 1, int64_t c = 1) { return tp_tensor_shape{ { a, b, c, 1 }, t }; }

// the tensors of one layer, with the quantization types of unsloth UD-Q4_K_XL (design doc section 4/6)
static std::vector<tens> layer_tensors(int il) {
    const std::string p = "blk." + std::to_string(il) + ".";
    std::vector<tens> t;
    for (const char * h : { "hc_attn", "hc_ffn" }) {
        t.push_back({ p + h + "_norm.weight", shp(GGML_TYPE_F32, HCD) });
        t.push_back({ p + h + "_down.weight", shp(GGML_TYPE_Q8_0, HCD, HC_LR) });
        t.push_back({ p + h + "_up.weight", shp(GGML_TYPE_Q8_0, HC_LR, HCD) });
        t.push_back({ p + h + "_inject.weight", shp(GGML_TYPE_Q8_0, HCD, HC) });
    }
    if (il % 4 == 3) {
        t.push_back({ p + "attn_q.weight", shp(GGML_TYPE_Q8_0, D, NH * HD * 2) });
        t.push_back({ p + "attn_k.weight", shp(GGML_TYPE_Q8_0, D, NKV * HD) });
        t.push_back({ p + "attn_v.weight", shp(GGML_TYPE_Q8_0, D, NKV * HD) });
        t.push_back({ p + "attn_output.weight", shp(GGML_TYPE_Q8_0, NH * HD, D) });
        t.push_back({ p + "attn_q_norm.weight", shp(GGML_TYPE_F32, HD) });
        t.push_back({ p + "attn_k_norm.weight", shp(GGML_TYPE_F32, HD) });
        t.push_back({ p + "indexer.q_proj.weight", shp(GGML_TYPE_BF16, D, 4 * 128) });
        t.push_back({ p + "indexer.k_proj.weight", shp(GGML_TYPE_BF16, D, 128) });
        t.push_back({ p + "indexer.q_norm.weight", shp(GGML_TYPE_F32, 128) });
        t.push_back({ p + "indexer.k_norm.weight", shp(GGML_TYPE_F32, 128) });
    } else {
        t.push_back({ p + "attn_qkv.weight", shp(GGML_TYPE_Q8_0, D, CONV_DIM) });
        t.push_back({ p + "attn_gate.weight", shp(GGML_TYPE_Q8_0, D, VALUE_DIM) });
        t.push_back({ p + "ssm_conv1d.weight", shp(GGML_TYPE_F32, 4, CONV_DIM) });
        t.push_back({ p + "ssm_dt.bias", shp(GGML_TYPE_F32, HV) });
        t.push_back({ p + "ssm_a", shp(GGML_TYPE_F32, HV) });
        t.push_back({ p + "ssm_beta.weight", shp(GGML_TYPE_F32, D, HV) });
        t.push_back({ p + "ssm_alpha.weight", shp(GGML_TYPE_F32, D, HV) });
        t.push_back({ p + "ssm_norm.weight", shp(GGML_TYPE_F32, GD) });
        t.push_back({ p + "ssm_out.weight", shp(GGML_TYPE_Q8_0, VALUE_DIM, D) });
    }
    t.push_back({ p + "ffn_gate_inp.weight", shp(GGML_TYPE_F32, D, NEXP) });
    t.push_back({ p + "ffn_gate_exps.weight", shp(GGML_TYPE_Q4_K, D, FF, NEXP) });
    t.push_back({ p + "ffn_up_exps.weight", shp(GGML_TYPE_Q4_K, D, FF, NEXP) });
    t.push_back({ p + "ffn_down_exps.weight", shp(il % 7 == 0 ? GGML_TYPE_Q8_0 : GGML_TYPE_Q5_1, FF, D, NEXP) });
    t.push_back({ p + "ffn_gate_inp_shexp.weight", shp(GGML_TYPE_F32, D, 1) });
    t.push_back({ p + "ffn_gate_shexp.weight", shp(GGML_TYPE_Q8_0, D, FF) });
    t.push_back({ p + "ffn_up_shexp.weight", shp(GGML_TYPE_Q8_0, D, FF) });
    t.push_back({ p + "ffn_down_shexp.weight", shp(GGML_TYPE_Q8_0, FF, D) });
    if (il == 1) {
        t.push_back({ p + "ple_key.weight", shp(GGML_TYPE_Q8_0, D, HCD) });
        t.push_back({ p + "ple_value.weight", shp(GGML_TYPE_Q8_0, D, D) });
        t.push_back({ p + "ple_norm_key.weight", shp(GGML_TYPE_F32, HCD) });
        t.push_back({ p + "ple_norm_query.weight", shp(GGML_TYPE_F32, HCD) });
        t.push_back({ p + "ple_norm_conv.weight", shp(GGML_TYPE_F32, HCD) });
        t.push_back({ p + "ple_conv1d.weight", shp(GGML_TYPE_F32, 4, HCD) });
    }
    return t;
}

static std::vector<tens> all_tensors() {
    std::vector<tens> t;
    t.push_back({ "token_embd.weight", shp(GGML_TYPE_Q8_0, D, VOCAB) });
    t.push_back({ "output.weight", shp(GGML_TYPE_Q8_0, D, VOCAB) });
    t.push_back({ "output_hc_norm.weight", shp(GGML_TYPE_F32, HCD) });
    t.push_back({ "output_hc_down.weight", shp(GGML_TYPE_Q8_0, HCD, HC_LR) });
    t.push_back({ "output_hc_up.weight", shp(GGML_TYPE_Q8_0, HC_LR, HCD) });
    t.push_back({ "per_layer_token_embd.weight", shp(GGML_TYPE_IQ4_NL, PLE_DIM, PLE_ROWS) });
    for (int il = 0; il < NL; ++il) {
        for (auto & x : layer_tensors(il)) {
            t.push_back(x);
        }
    }
    return t;
}

// the runs a rank holds on the split dim
static std::vector<std::pair<int64_t, int64_t>> runs_of(const tp_shard & s) {
    if (!s.segs.empty()) {
        return s.segs;
    }
    return { { s.begin, s.count } };
}

static std::vector<tp_shard> plan_all_ranks(const std::string & name, const tp_tensor_shape & full, const std::vector<double> & shares, const tp_q4x_geom & g) {
    std::vector<tp_shard> v;
    for (int r = 0; r < (int) shares.size(); ++r) {
        v.push_back(tp_plan_shard(name, full, r, shares, full.type, (int) NH, 0, 0, &g));
    }
    return v;
}

// every index of the split dim is held by exactly one rank (or, for replicated tensors, by all of them)
static void check_tiling(const std::string & name, const tp_tensor_shape & full, const std::vector<tp_shard> & v) {
    bool any_absent = false;
    for (auto & s : v) { any_absent = any_absent || s.absent; }
    if (any_absent) {
        // "rank 0 only": rank 0 holds the whole tensor, every other rank none of it
        CHECKF(!v[0].absent && v[0].kind == tp_split::NONE, "%s: a rank-0-only tensor must be whole on rank 0", name.c_str());
        for (size_t r = 1; r < v.size(); ++r) { CHECKF(v[r].absent, "%s: rank-0-only tensor present on rank %zu", name.c_str(), r); }
        return;
    }
    if (v[0].kind == tp_split::NONE) {
        for (auto & s : v) { CHECKF(s.kind == tp_split::NONE && !s.absent, "%s: replicated tensor planned as split on a rank", name.c_str()); }
        return;
    }
    const int dim = v[0].dim;
    std::vector<int> owner(full.ne[dim], 0);
    for (auto & s : v) {
        CHECKF(s.dim == dim && s.full_dim == full.ne[dim], "%s: ranks disagree on the split dim", name.c_str());
        int64_t total = 0;
        for (auto & [b, c] : runs_of(s)) {
            CHECKF(b >= 0 && c > 0 && b + c <= full.ne[dim], "%s: run [%lld, +%lld) outside dim %d of %lld", name.c_str(), (long long) b, (long long) c, dim, (long long) full.ne[dim]);
            for (int64_t i = b; i < b + c; ++i) { owner[i]++; }
            total += c;
        }
        CHECKF(total == s.count, "%s: count %lld != sum of the runs %lld", name.c_str(), (long long) s.count, (long long) total);
    }
    for (int64_t i = 0; i < full.ne[dim]; ++i) {
        CHECKF(owner[i] == 1, "%s: index %lld of dim %d is held by %d ranks (want exactly 1)", name.c_str(), (long long) i, dim, owner[i]);
    }
}

static void check_alignment(const std::string & name, const tp_tensor_shape & full, const std::vector<tp_shard> & v) {
    if (v[0].kind == tp_split::NONE || v[0].absent || v[0].dim != 0) {
        return;
    }
    const int64_t blck = ggml_blck_size(full.type);
    for (auto & s : v) {
        for (auto & [b, c] : runs_of(s)) {
            CHECKF(b % blck == 0 && c % blck == 0, "%s: run [%lld, +%lld) not on the %s block (%lld)", name.c_str(), (long long) b, (long long) c, ggml_type_name(full.type), (long long) blck);
        }
    }
}

static int64_t rank_bytes(const tens & t, const tp_shard & s) { return (int64_t) tp_shard_nbytes(s, t.full); }

static std::vector<double> parse_shares(const char * s) {
    std::vector<double> v;
    while (*s) { char * e; v.push_back(strtod(s, &e)); if (e == s) break; s = *e == ',' ? e + 1 : e; }
    return v;
}

static void test_real_geometry(const std::vector<double> & shares) {
    const int n = (int) shares.size();
    printf("real geometry, %d ranks\n", n);
    const tp_q4x_geom g = geom();
    const auto all = all_tensors();

    std::vector<int64_t> bytes(n, 0), full_bytes(n, 0);
    std::map<std::string, std::vector<int64_t>> by_class;
    for (const auto & t : all) {
        const auto v = plan_all_ranks(t.name, t.full, shares, g);
        check_tiling(t.name, t.full, v);
        check_alignment(t.name, t.full, v);
        std::string cls = t.name;
        for (size_t i = 0; i + 1 < cls.size(); ++i) { if (cls.compare(i, 4, "blk.") == 0) { size_t j = i + 4; while (j < cls.size() && isdigit((unsigned char) cls[j])) j++; cls = cls.substr(0, i) + "blk.N" + cls.substr(j); break; } }
        auto & bc = by_class[cls];
        bc.resize(n, 0);
        for (int r = 0; r < n; ++r) {
            const int64_t b = rank_bytes(t, v[r]);
            bytes[r] += b;
            bc[r] += b;
        }
    }
    const double GiB = 1024.0 * 1024 * 1024;
    int64_t total = 0;
    for (int r = 0; r < n; ++r) { total += bytes[r]; }
    printf("  per-rank weight bytes (GiB):");
    for (int r = 0; r < n; ++r) { printf(" %.2f", bytes[r] / GiB); }
    printf("   (sum %.2f)\n", total / GiB);
    // the n-gram table is on rank 0 only, everything else near 1/n: the largest rank other than 0 must be near (total - table) / n
    const int64_t table = (int64_t) PLE_DIM * PLE_ROWS / 32 * 18 /* IQ4_NL: 18 bytes per 32 */;
    CHECKF(bytes[0] >= table, "rank 0 must hold the n-gram table");
    // without the table, every rank holds about 1/n of the rest (heads, key heads and FF in whole units, plus the replicated part)
    const double mean = (double) (total - table) / n;
    printf("  without the n-gram table (rank 0 only):");
    for (int r = 0; r < n; ++r) {
        const double b = (double) (bytes[r] - (r == 0 ? table : 0));
        printf(" %.2f", b / GiB);
        const bool equal = *std::min_element(shares.begin(), shares.end()) == *std::max_element(shares.begin(), shares.end());
        CHECKF(!equal || (b > 0.7 * mean && b < 1.3 * mean), "rank %d holds %.2f GiB, the mean is %.2f", r, b / GiB, mean / GiB);
    }
    printf("\n");

    // ---- shapes the graph depends on, from first principles ----
    const auto attn_q = plan_all_ranks("blk.3.attn_q.weight", shp(GGML_TYPE_Q8_0, D, NH * HD * 2), shares, g);
    const auto attn_o = plan_all_ranks("blk.3.attn_output.weight", shp(GGML_TYPE_Q8_0, NH * HD, D), shares, g);
    const auto qkv = plan_all_ranks("blk.0.attn_qkv.weight", shp(GGML_TYPE_Q8_0, D, CONV_DIM), shares, g);
    const auto zgate = plan_all_ranks("blk.0.attn_gate.weight", shp(GGML_TYPE_Q8_0, D, VALUE_DIM), shares, g);
    const auto conv = plan_all_ranks("blk.0.ssm_conv1d.weight", shp(GGML_TYPE_F32, 4, CONV_DIM), shares, g);
    const auto beta = plan_all_ranks("blk.0.ssm_beta.weight", shp(GGML_TYPE_F32, D, HV), shares, g);
    const auto aa = plan_all_ranks("blk.0.ssm_a", shp(GGML_TYPE_F32, HV), shares, g);
    const auto out = plan_all_ranks("blk.0.ssm_out.weight", shp(GGML_TYPE_Q8_0, VALUE_DIM, D), shares, g);
    const auto eg = plan_all_ranks("blk.5.ffn_gate_exps.weight", shp(GGML_TYPE_Q4_K, D, FF, NEXP), shares, g);
    const auto ed = plan_all_ranks("blk.5.ffn_down_exps.weight", shp(GGML_TYPE_Q5_1, FF, D, NEXP), shares, g);

    for (int r = 0; r < n; ++r) {
        // GQA: local q head j (rows [q|gate] of 2*HD) reads kv head j / (n_local / NKV); it must be the kv head of the global head it is
        const int64_t nloc = attn_q[r].count / (2 * HD);
        CHECK(attn_q[r].count % (2 * HD) == 0 && nloc % NKV == 0);
        std::vector<int64_t> glob;
        for (auto & [b, c] : runs_of(attn_q[r])) {
            CHECK(b % (2 * HD) == 0 && c % (2 * HD) == 0);
            for (int64_t h = b / (2 * HD); h < (b + c) / (2 * HD); ++h) { glob.push_back(h); }
        }
        CHECK((int64_t) glob.size() == nloc);
        for (int64_t j = 0; j < nloc; ++j) {
            CHECKF(j / (nloc / NKV) == glob[j] / (NH / NKV), "rank %d: local head %lld reads kv head %lld but global head %lld belongs to kv head %lld", r,
                   (long long) j, (long long) (j / (nloc / NKV)), (long long) glob[j], (long long) (glob[j] / (NH / NKV)));
        }
        // the output projection takes exactly the same heads as columns, in the same order
        std::vector<int64_t> glob_o;
        for (auto & [b, c] : runs_of(attn_o[r])) {
            CHECK(b % HD == 0 && c % HD == 0);
            for (int64_t h = b / HD; h < (b + c) / HD; ++h) { glob_o.push_back(h); }
        }
        CHECK(glob_o == glob);

        // GDN: local k heads, then the v part as VPK runs; local v head j uses local k head j % nk_loc, which must be the k head of the global v head
        int64_t nk_loc = 0;
        std::vector<int64_t> q_heads, k_heads, v_heads;
        const auto qr = runs_of(qkv[r]);
        CHECKF(qr.size() == 2 + VPK, "rank %d: fused qkv has %zu runs, want q + k + %lld v runs", r, qr.size(), (long long) VPK);
        for (int i = 0; i < (int) qr.size(); ++i) {
            CHECK(qr[i].first % GD == 0 && qr[i].second % GD == 0);
            for (int64_t h = qr[i].first / GD; h < (qr[i].first + qr[i].second) / GD; ++h) { (i == 0 ? q_heads : i == 1 ? k_heads : v_heads).push_back(h); }
        }
        nk_loc = (int64_t) q_heads.size();
        CHECK(nk_loc >= 1 && (int64_t) k_heads.size() == nk_loc && (int64_t) v_heads.size() == VPK * nk_loc);
        for (int64_t j = 0; j < nk_loc; ++j) {
            CHECKF(q_heads[j] == j + q_heads[0] && k_heads[j] == HK + q_heads[j], "rank %d: q/k runs are not the same contiguous k heads", r);
        }
        for (int64_t j = 0; j < (int64_t) v_heads.size(); ++j) {
            const int64_t gv = v_heads[j] - 2 * HK;           // global v head
            CHECKF(gv >= 0 && gv < HV, "rank %d: v run outside the v part", r);
            CHECKF(gv % HK == q_heads[j % nk_loc], "rank %d: local v head %lld is global v head %lld (k head %lld) but reads local k head %lld = global %lld", r,
                   (long long) j, (long long) gv, (long long) (gv % HK), (long long) (j % nk_loc), (long long) q_heads[j % nk_loc]);
        }
        // the other GDN tensors follow the same v head list; the conv channels follow the qkv rows
        auto heads_of = [&](const tp_shard & s, int64_t unit, int64_t off) { std::vector<int64_t> h; for (auto & [b, c] : runs_of(s)) { CHECK(b % unit == 0 && c % unit == 0); for (int64_t i = b / unit; i < (b + c) / unit; ++i) { h.push_back(i - off); } } return h; };
        std::vector<int64_t> want_v;
        for (int64_t h : v_heads) { want_v.push_back(h - 2 * HK); }
        CHECK(heads_of(zgate[r], GD, 0) == want_v);
        CHECK(heads_of(out[r], GD, 0) == want_v);
        CHECK(heads_of(beta[r], 1, 0) == want_v);
        CHECK(heads_of(aa[r], 1, 0) == want_v);
        CHECK(runs_of(conv[r]) == runs_of(qkv[r]));
    }

    // FF: 640 (qwen4: 512) = 20 (16) blocks of 32; gate/up cut dim 1 and down cut dim 0 identically
    int64_t sum = 0;
    for (int r = 0; r < n; ++r) {
        CHECK(eg[r].dim == 1 && ed[r].dim == 0 && eg[r].begin == ed[r].begin && eg[r].count == ed[r].count);
        CHECK(eg[r].count % 32 == 0);
        sum += eg[r].count;
    }
    CHECK(sum == FF);
    // vocab: logits slices tile the head, rank order = vocab order
    const auto oh = plan_all_ranks("output.weight", shp(GGML_TYPE_Q8_0, D, VOCAB), shares, g);
    int64_t pos = 0;
    for (int r = 0; r < n; ++r) { CHECK(oh[r].kind == tp_split::VOCAB && oh[r].begin == pos); pos += oh[r].count; }
    CHECK(pos == VOCAB);

    printf("  attention heads/rank:");
    for (int r = 0; r < n; ++r) { printf(" %lld", (long long) (attn_q[r].count / (2 * HD))); }
    printf("   GDN k heads/rank:");
    for (int r = 0; r < n; ++r) { printf(" %lld", (long long) (runs_of(qkv[r])[0].second / GD)); }
    printf("   FF/rank:");
    for (int r = 0; r < n; ++r) { printf(" %lld", (long long) eg[r].count); }
    printf("   vocab/rank:");
    for (int r = 0; r < n; ++r) { printf(" %lld", (long long) oh[r].count); }
    printf("\n");
    if (n == 3 && shares.size() == 3 && shares[0] == shares[1] && shares[1] == shares[2]) {
        // 16 k heads over 3 ranks = 6/5/5 (v heads 18/15/15 at V:K 3, 12/10/10 at V:K 2): the v part of the fused qkv is VPK runs of k-head-count heads
        CHECK(runs_of(qkv[0])[0].second == 6 * GD && runs_of(qkv[1])[0].second == 5 * GD && runs_of(qkv[2])[0].second == 5 * GD);
        if (G_QWEN4) {
            // 8 query heads per kv group over 3 ranks = 3/3/2 per group, i.e. 6/6/4 of the 16 heads; FF 512 = 16 blocks of 32 = 6/5/5 blocks
            CHECK(attn_q[0].count / (2 * HD) == 6 && attn_q[1].count / (2 * HD) == 6 && attn_q[2].count / (2 * HD) == 4);
            CHECK(eg[0].count == 192 && eg[1].count == 160 && eg[2].count == 160);
        } else {
            CHECK(attn_q[0].count / (2 * HD) == 8 && attn_q[1].count / (2 * HD) == 8 && attn_q[2].count / (2 * HD) == 8);
            CHECK(eg[0].count == 224 && eg[1].count == 224 && eg[2].count == 192);
        }
    }
}

// the GQA oracle on its own: true when every local head of `s` reads the kv head its global head belongs to
static bool gqa_ok(const tp_shard & s) {
    std::vector<int64_t> glob;
    for (auto & [b, c] : runs_of(s)) {
        for (int64_t h = b / (2 * HD); h < (b + c) / (2 * HD); ++h) { glob.push_back(h); }
    }
    const int64_t nloc = (int64_t) glob.size();
    if (nloc % NKV != 0) { return false; }
    for (int64_t j = 0; j < nloc; ++j) {
        if (j / (nloc / NKV) != glob[j] / (NH / NKV)) { return false; }
    }
    return true;
}

// RED half of the oracle: the contiguous 8/8/8 head split a glm-style plan would make must be rejected (rank 0 would run heads 4..7,
// kv group 0, against kv head 1), and the plan's own split must pass
static void test_oracle_rejects_contiguous_heads() {
    printf("oracle self-check (RED half)\n");
    const tp_q4x_geom g = geom();
    const auto v = plan_all_ranks("blk.3.attn_q.weight", shp(GGML_TYPE_Q8_0, D, NH * HD * 2), { 1, 1, 1 }, g);
    int n_bad = 0;
    for (int r = 0; r < 3; ++r) {
        tp_shard naive = v[r];
        naive.segs.clear();
        naive.begin = r * 8 * 2 * HD;
        naive.count = 8 * 2 * HD;
        n_bad += !gqa_ok(naive);
        CHECK(gqa_ok(v[r]));
    }
    CHECKF(n_bad >= 2, "the GQA oracle accepted a contiguous split on %d of 3 ranks", 3 - n_bad);
    printf("  contiguous 8/8/8 split rejected on %d of 3 ranks; the planned kv-group split accepted on all 3\n", n_bad);
}

// the reader must produce exactly the concatenation of the runs, for a split on dim 1 (contiguous slabs) and on dim 0 (strided rows),
// quantized and not, checked against an independent element-wise gather
static void test_reader_runs() {
    printf("reader: multi-run shards are byte exact\n");
    for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_Q8_0 }) {
        for (int dim : { 0, 1 }) {
            const int64_t ne0 = 128, ne1 = 12;
            tp_tensor_shape full = { { ne0, ne1, 1, 1 }, type };
            const size_t rs = ggml_row_size(type, ne0), nbytes = rs * ne1;
            std::vector<uint8_t> img(nbytes);
            for (size_t i = 0; i < nbytes; ++i) { img[i] = (uint8_t) (i * 131 + 7); }
            tp_shard s;
            s.kind = tp_split::HEADS; s.dim = dim; s.full_dim = full.ne[dim];
            s.segs = dim == 0 ? std::vector<std::pair<int64_t, int64_t>>{ { 64, 32 }, { 0, 32 } } : std::vector<std::pair<int64_t, int64_t>>{ { 8, 2 }, { 2, 3 }, { 0, 1 } };
            s.count = 0;
            for (auto & r : s.segs) { s.count += r.second; }
            s.begin = s.segs.front().first;
            tp_mem_source src(img.data(), img.size());
            std::vector<uint8_t> got(tp_shard_nbytes(s, full));
            CHECK(tp_read_shard(src, 0, s, full, got.data(), "t", 0) == got.size());
            std::vector<uint8_t> want;
            if (dim == 1) {
                for (auto & r : s.segs) { want.insert(want.end(), img.begin() + r.first * rs, img.begin() + (r.first + r.second) * rs); }
            } else {
                for (int64_t row = 0; row < ne1; ++row) {
                    for (auto & r : s.segs) {
                        const size_t b = ggml_row_size(type, r.first), l = ggml_row_size(type, r.second);
                        want.insert(want.end(), img.begin() + row * rs + b, img.begin() + row * rs + b + l);
                    }
                }
            }
            CHECKF(got == want, "type %s dim %d: multi-run read differs from the independent gather", ggml_type_name(type), dim);
            // the visiting path (streaming to a worker) must give the same bytes
            std::vector<uint8_t> vis;
            tp_visit_shard(src, 0, s, full, [&](const void * p, size_t n) { vis.insert(vis.end(), (const uint8_t *) p, (const uint8_t *) p + n); return true; }, "t", 0);
            CHECK(vis == want);
        }
    }
    // a run that is not block aligned on dim 0 of a quantized tensor is refused with the tensor name
    tp_tensor_shape full = { { 128, 4, 1, 1 }, GGML_TYPE_Q8_0 };
    tp_shard s; s.kind = tp_split::HEADS; s.dim = 0; s.full_dim = 128; s.segs = { { 0, 32 }, { 40, 24 } }; s.count = 56; s.begin = 0;
    std::vector<uint8_t> img(ggml_row_size(GGML_TYPE_Q8_0, 128) * 4), out(tp_shard_nbytes(s, full));
    tp_mem_source src(img.data(), img.size());
    bool threw = false;
    try { tp_read_shard(src, 0, s, full, out.data(), "blk.0.x", 1); } catch (const std::exception & e) { threw = std::string(e.what()).find("block size") != std::string::npos; }
    CHECK(threw);
    printf("  F32 / Q8_0, dim 0 and dim 1, read and visit: byte exact; an unaligned run is refused\n");
}

// Qwen4-35B-A3B: FF 512 on 3 ranks. The generic tp_ff_counts keeps the 256 granule (2 units) and leaves rank 2 empty; the qwen4exp split must give every rank
// a slice, equal to the 32-block split, while every plan the 256 granule can make (Qwen3.8's 640, 1280 and 2048 on 3 ranks, 512 on 2) is unchanged
static void test_ff_granule() {
    printf("FF granule\n");
    const std::vector<double> eq3 = { 1, 1, 1 };
    const auto generic = tp_ff_counts(512, 3, eq3);
    CHECK(generic[2] == 0);                                                                        // RED half: the oracle sees the failure the fix is for
    CHECK((tp_q4x_ff_counts(512, 3, eq3) == std::vector<int64_t>{ 192, 160, 160 }));
    CHECK((tp_q4x_ff_counts(512, 2, { 1, 1 }) == std::vector<int64_t>{ 256, 256 }));              // 256 granule kept where every rank has a unit
    CHECK(tp_q4x_ff_counts(640, 3, eq3) == tp_ff_counts(640, 3, eq3));
    CHECK(tp_q4x_ff_counts(2048, 3, eq3) == tp_ff_counts(2048, 3, eq3));
    CHECK(tp_q4x_ff_counts(2048, 3, { 2, 1, 1 }) == tp_ff_counts(2048, 3, { 2, 1, 1 }));
    // per-group heads of the 16 / 2 geometry: 8 query heads per KV group over 3 and 2 ranks
    tp_q4x_geom g = geom();
    g.n_head = 16; g.n_head_kv = 2; g.head_dim = 256; g.gdn_k_heads = 16; g.gdn_v_per_k = 2; g.gdn_head_dim = 128;
    CHECK((tp_q4x_heads_per_group(g, 3, eq3) == std::vector<int64_t>{ 3, 3, 2 }));
    CHECK((tp_q4x_heads_per_group(g, 2, { 1, 1 }) == std::vector<int64_t>{ 4, 4 }));
    CHECK((tp_q4x_gdn_k_counts(g, 3, eq3) == std::vector<int64_t>{ 6, 5, 5 }));
    bool threw = false;
    try { (void) tp_q4x_heads_per_group(g, 9, std::vector<double>(9, 1.0)); } catch (const std::exception &) { threw = true; }   // 8 heads per group cannot feed 9 ranks
    CHECK(threw);
    printf("  FF 512 over 3 ranks: generic %lld/%lld/%lld (empty rank), qwen4exp 192/160/160; heads per KV group 3/3/2, GDN K heads 6/5/5; 9 ranks refused\n",
           (long long) generic[0], (long long) generic[1], (long long) generic[2]);
}

static void test_refusals() {
    printf("refusals\n");
    const tp_q4x_geom g = geom();
    const std::vector<double> sh = { 1, 1, 1 };
    bool threw = false;
    try { (void) tp_plan_shard("blk.0.some_new_tensor.weight", shp(GGML_TYPE_F32, D, D), 0, sh, GGML_TYPE_F32, (int) NH, 0, 0, &g); } catch (const std::exception & e) { threw = std::string(e.what()).find("no qwen4exp shard rule") != std::string::npos; }
    CHECK(threw);   // an unknown tensor is not silently replicated
    // a quantized down projection that cannot be cut on a 32 granule is refused with the tensor name (a Q4_K down: 640 is not a multiple of 256)
    threw = false;
    try { (void) tp_plan_shard("blk.5.ffn_down_exps.weight", shp(GGML_TYPE_Q4_K, FF, D, NEXP), 0, sh, GGML_TYPE_Q4_K, (int) NH, 0, 0, &g); } catch (const std::exception & e) { threw = std::string(e.what()).find("blk.5.ffn_down_exps.weight") != std::string::npos; }
    CHECK(threw);
    // shares that leave a rank without a head are refused
    threw = false;
    try { (void) tp_plan_shard("blk.3.attn_q.weight", shp(GGML_TYPE_Q8_0, D, NH * HD * 2), 2, { 1, 1, 0 }, GGML_TYPE_Q8_0, (int) NH, 0, 0, &g); } catch (const std::exception &) { threw = true; }
    CHECK(threw);
    printf("  unknown tensor, unalignable quantized down, empty rank: all refused\n");
}

// header-only dry run on a real GGUF
static void run_gguf(const char * path, const std::vector<double> & shares) {
    ggml_context * ctx = nullptr;
    gguf_init_params ip = { true, &ctx };   // no_alloc: header and tensor infos only, no tensor data is read
    gguf_context * gc = gguf_init_from_file(path, ip);
    CHECKF(gc && ctx, "cannot read %s", path);
    // geometry from the keys
    auto u32 = [&](const char * k) { int id = gguf_find_key(gc, k); CHECKF(id >= 0, "missing key %s", k); return (int) gguf_get_val_u32(gc, id); };
    tp_q4x_geom g;
    g.n_head = u32("qwen4exp.attention.head_count");
    g.n_head_kv = u32("qwen4exp.attention.head_count_kv");
    g.head_dim = u32("qwen4exp.attention.key_length");
    g.gdn_k_heads = u32("qwen4exp.ssm.group_count");
    g.gdn_head_dim = u32("qwen4exp.ssm.state_size");
    g.gdn_v_per_k = u32("qwen4exp.ssm.time_step_rank") / g.gdn_k_heads;
    const int n = (int) shares.size();
    std::vector<int64_t> bytes(n, 0);
    const int64_t nt = gguf_get_n_tensors(gc);
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        tp_tensor_shape full{};
        for (int k = 0; k < 4; ++k) { full.ne[k] = t->ne[k]; }
        full.type = t->type;
        std::vector<tp_shard> v;
        try {
            v = plan_all_ranks(t->name, full, shares, g);
        } catch (const std::exception & e) {
            fprintf(stderr, "PLAN ERROR: %s\n", e.what());
            exit(1);
        }
        check_tiling(t->name, full, v);
        check_alignment(t->name, full, v);
        for (int r = 0; r < n; ++r) { bytes[r] += (int64_t) tp_shard_nbytes(v[r], full); }
    }
    printf("%s: %lld tensors planned over %d ranks, per-rank GiB:", path, (long long) nt, n);
    for (int r = 0; r < n; ++r) { printf(" %.2f", bytes[r] / (1024.0 * 1024 * 1024)); }
    printf("\n");
    gguf_free(gc);
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    std::vector<double> shares = { 1, 1, 1 };
    const char * gguf = nullptr;
    bool geometry_qwen4 = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--geometry" && i + 1 < argc) { geometry_qwen4 = std::string(argv[++i]) == "qwen4"; continue; }
        if (std::string(argv[i]) == "--gguf" && i + 1 < argc) { gguf = argv[++i]; }
        else if (std::string(argv[i]) == "--shares" && i + 1 < argc) { shares = parse_shares(argv[++i]); }
    }
    if (gguf) {
        run_gguf(gguf, shares);
        return 0;
    }
    if (geometry_qwen4) {
        use_qwen4_geometry();
    }
    test_real_geometry({ 1, 1, 1 });
    test_real_geometry({ 2, 1, 1 });
    test_real_geometry({ 1, 1 });
    test_oracle_rejects_contiguous_heads();
    test_reader_runs();
    test_ff_granule();
    test_refusals();
    printf("test-qwen4exp-tp-plan: OK\n");
    return 0;
}
