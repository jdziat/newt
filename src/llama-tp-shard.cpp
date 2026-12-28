#include "llama-tp-shard.h"

#include <cstdlib>

#include "llama-tp.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace {

constexpr size_t PIECE = 8u << 20; // visitor / read granularity

std::string fmt_err(const std::string & name, int rank, const std::string & what) {
    return "tp shard: tensor '" + name + "' rank " + std::to_string(rank) + ": " + what;
}

// ---- plan ----------------------------------------------------------------------------------------

struct role {
    tp_split kind;
    int      dim;
    bool     heads; // slice in whole heads (dim size / n_head per head)
    bool     group = false; // deepseek4: slice in whole o-groups (dim size / n_group per group), see tp_group_counts
};

// "blk.12.attn_q.weight" -> "attn_q.weight"; names without a layer prefix are returned unchanged.
std::string base_name(const std::string & n) {
    if (n.rfind("blk.", 0) == 0) {
        size_t i = 4;
        while (i < n.size() && n[i] >= '0' && n[i] <= '9') {
            i++;
        }
        if (i > 4 && i < n.size() && n[i] == '.') {
            return n.substr(i + 1);
        }
    }
    return n;
}

// layer index of "blk.N.xxx", or -1
int layer_index(const std::string & n) {
    if (n.rfind("blk.", 0) != 0) {
        return -1;
    }
    size_t i = 4;
    int    v = 0;
    while (i < n.size() && n[i] >= '0' && n[i] <= '9') {
        v = v * 10 + (n[i] - '0');
        i++;
    }
    return (i > 4 && i < n.size() && n[i] == '.') ? v : -1;
}

bool find_role(const std::string & base, role * out) {
    struct ent { const char * n; role r; };
    static const ent table[] = {
        // KDA (head_dim 128) and DSA (head_dim 256 / 512 for kv_b) head-parallel projections
        {"attn_q.weight",            {tp_split::HEADS, 1, true}},
        {"attn_k.weight",            {tp_split::HEADS, 1, true}},
        {"attn_v.weight",            {tp_split::HEADS, 1, true}},
        {"ssm_f_b.weight",           {tp_split::HEADS, 1, true}},
        {"ssm_g_b.weight",           {tp_split::HEADS, 1, true}},
        {"ssm_beta.weight",          {tp_split::HEADS, 1, true}},
        {"ssm_a",                    {tp_split::HEADS, 1, true}},
        {"ssm_dt.bias",              {tp_split::HEADS, 0, true}},
        {"ssm_conv1d_q.weight",      {tp_split::HEADS, 2, true}},
        {"ssm_conv1d_k.weight",      {tp_split::HEADS, 2, true}},
        {"ssm_conv1d_v.weight",      {tp_split::HEADS, 2, true}},
        {"attn_q_b.weight",          {tp_split::HEADS, 1, true}},
        {"attn_kv_b.weight",         {tp_split::HEADS, 1, true}},
        // row-parallel output projection (KDA o_proj and DSA o_proj): input dim by head
        {"attn_output.weight",       {tp_split::HEADS, 0, true}},
        // dense MLP and shared expert
        {"ffn_gate.weight",          {tp_split::COL, 1, false}},
        {"ffn_up.weight",            {tp_split::COL, 1, false}},
        {"ffn_down.weight",          {tp_split::ROW, 0, false}},
        {"ffn_gate_shexp.weight",    {tp_split::COL, 1, false}},
        {"ffn_up_shexp.weight",      {tp_split::COL, 1, false}},
        {"ffn_down_shexp.weight",    {tp_split::ROW, 0, false}},
        // stacked routed experts
        {"ffn_gate_exps.weight",     {tp_split::EXPERT_FF, 1, false}},
        {"ffn_up_exps.weight",       {tp_split::EXPERT_FF, 1, false}},
        {"ffn_down_exps.weight",     {tp_split::EXPERT_FF, 0, false}},
        // output head
        {"output.weight",            {tp_split::VOCAB, 1, false}},
        // deepseek4 grouped attention (need n_group > 0): the sink follows the heads, wo_a / wo_b are cut by o-group
        {"attn_sink.weight",         {tp_split::HEADS, 0, true}},
        {"attn_o_a.weight",          {tp_split::COL, 1, false, true}},
        {"attn_o_b.weight",          {tp_split::ROW, 0, false, true}},
        // deepseek4 v41 Engram table: row-sharded along dim 1 across TP ranks (granule 1)
        {"engram_embed.weight",      {tp_split::VOCAB, 1, false}},
    };
    for (const auto & e : table) {
        if (base == e.n) {
            *out = e.r;
            return true;
        }
    }
    return false;
}

// deepseek4 tensors that are replicated ON PURPOSE. With n_group > 0 a name that is neither here nor in the role table throws,
// so a new tensor kind cannot slip into the plan as an accidentally replicated one.
bool dsv4_replicated(const std::string & base) {
    static const char * const exact[] = {
        "token_embd.weight", "output_norm.weight", "hc_head_fn.weight", "hc_head_base.weight", "hc_head_scale.weight",
        "attn_norm.weight", "ffn_norm.weight",
        "hc_attn_fn.weight", "hc_attn_base.weight", "hc_attn_scale.weight", "hc_ffn_fn.weight", "hc_ffn_base.weight", "hc_ffn_scale.weight",
        "attn_q_a.weight", "attn_q_a_norm.weight", "attn_kv.weight", "attn_kv_norm.weight",
        "ffn_gate_inp.weight", "ffn_gate_tid2eid.weight", "exp_probs_b.bias",
    };
    for (const char * e : exact) {
        if (base == e) {
            return true;
        }
    }
    return base.rfind("compressor.", 0) == 0 || base.rfind("indexer.", 0) == 0 || base.rfind("dspark.", 0) == 0 || base.rfind("engram_", 0) == 0;
}

int64_t prod_from(const int64_t * ne, int from, int to) { // product of ne[from..to)
    int64_t p = 1;
    for (int i = from; i < to; i++) {
        p *= ne[i];
    }
    return p;
}

// the runs of a shard on its dim, in local order (one run unless `segs` is set)
std::vector<std::pair<int64_t, int64_t>> shard_runs(const tp_shard & s) {
    if (!s.segs.empty()) {
        return s.segs;
    }
    return { { s.begin, s.count } };
}

void validate_shard(const tp_shard & s, const tp_tensor_shape & full, const std::string & name, int rank) {
    if (s.dim < 0 || s.dim > 3) {
        throw std::runtime_error(fmt_err(name, rank, "bad split dim " + std::to_string(s.dim)));
    }
    if (s.full_dim != full.ne[s.dim] || s.count <= 0) {
        throw std::runtime_error(fmt_err(name, rank, "shard of " + std::to_string(s.count) + " on dim " + std::to_string(s.dim) + " of size " +
                                          std::to_string(full.ne[s.dim]) + " (plan made for size " + std::to_string(s.full_dim) + ")"));
    }
    int64_t total = 0;
    for (const auto & r : shard_runs(s)) {
        if (r.first < 0 || r.second <= 0 || r.first + r.second > full.ne[s.dim]) {
            throw std::runtime_error(fmt_err(name, rank, "shard [" + std::to_string(r.first) + ", " + std::to_string(r.first + r.second) +
                                              ") is outside dim " + std::to_string(s.dim) + " of size " + std::to_string(full.ne[s.dim])));
        }
        tp_check_alignment(name, rank, s.dim, r.first, r.second, full.type);
        total += r.second;
    }
    if (total != s.count) {
        throw std::runtime_error(fmt_err(name, rank, "the runs hold " + std::to_string(total) + " indices, the shard says " + std::to_string(s.count)));
    }
}

} // namespace

std::vector<int64_t> tp_split_counts(int64_t total, int n_ranks, const std::vector<double> & shares, int64_t granule) {
    if (n_ranks < 1 || granule < 1 || total < 0) {
        throw std::invalid_argument("tp_split_counts: bad arguments");
    }
    if (total % granule != 0) {
        throw std::invalid_argument("tp_split_counts: total " + std::to_string(total) + " is not a multiple of granule " + std::to_string(granule));
    }
    std::vector<double> sh = shares;
    if (sh.empty()) {
        sh.assign(n_ranks, 1.0);
    }
    if ((int) sh.size() != n_ranks) {
        throw std::invalid_argument("tp_split_counts: " + std::to_string(sh.size()) + " shares for " + std::to_string(n_ranks) + " ranks");
    }
    double sum = 0;
    for (double v : sh) {
        if (!(v >= 0) || !std::isfinite(v)) {
            throw std::invalid_argument("tp_split_counts: shares must be finite and non-negative");
        }
        sum += v;
    }
    if (!(sum > 0)) {
        throw std::invalid_argument("tp_split_counts: shares sum to zero");
    }
    const int64_t        G = total / granule;
    std::vector<int64_t> g(n_ranks);
    std::vector<double>  frac(n_ranks);
    int64_t              given = 0;
    for (int i = 0; i < n_ranks; i++) {
        double q = (double) G * sh[i] / sum;
        g[i]     = (int64_t) std::floor(q + 1e-9);
        frac[i]  = q - (double) g[i];
        given += g[i];
    }
    // largest remainder; remainders within 1e-9 are ties, which go to the lowest rank
    while (given < G) {
        int best = 0;
        for (int i = 1; i < n_ranks; i++) {
            if (frac[i] > frac[best] + 1e-9) {
                best = i;
            }
        }
        g[best]++;
        frac[best] = -1;
        given++;
    }
    std::vector<int64_t> out(n_ranks);
    for (int i = 0; i < n_ranks; i++) {
        out[i] = g[i] * granule;
    }
    return out;
}

void tp_check_alignment(const std::string & name, int rank, int dim, int64_t begin, int64_t count, ggml_type type) {
    if (dim != 0) {
        return; // only slices of a row (ne0) can cut a quantization block
    }
    const int64_t blck = ggml_blck_size(type);
    if (begin % blck != 0 || count % blck != 0) {
        throw std::runtime_error(fmt_err(name, rank, "split on dim 0 [" + std::to_string(begin) + ", " + std::to_string(begin + count) +
                                          ") is not aligned to the " + ggml_type_name(type) + " block size " + std::to_string(blck)));
    }
}

static std::vector<double> tp_group_shares(const std::vector<double> & shares, int n_ranks);

int64_t tp_head_granule(int n_head, int n_group) {
    if (n_group > 0) {
        if (n_head % n_group != 0) {
            throw std::invalid_argument("tp_head_granule: " + std::to_string(n_group) + " o-groups do not divide " + std::to_string(n_head) + " heads");
        }
        return n_head / n_group; // one o-group of heads: wq_b heads, sink and the wo_a/wo_b group slices stay together
    }
    return (n_head % 2 == 0) ? 2 : 1;
}

std::vector<int64_t> tp_head_counts(int n_head, int n_ranks, const std::vector<double> & shares, int n_group) {
    return tp_split_counts(n_head, n_ranks, n_group > 0 ? tp_group_shares(shares, n_ranks) : shares, tp_head_granule(n_head, n_group));
}

std::vector<int64_t> tp_group_counts(int n_group, int n_ranks, const std::vector<double> & shares) {
    std::vector<int64_t> c = tp_split_counts(n_group, n_ranks, tp_group_shares(shares, n_ranks), 1);
    for (int r = 0; r < n_ranks; r++) {
        if (c[r] < 1) {
            throw std::invalid_argument("tp_group_counts: rank " + std::to_string(r) + " would get no group of " + std::to_string(n_group) +
                                        " (shares too lopsided for the group count)");
        }
    }
    return c;
}

// comma-separated shares from the environment variable `name` (empty when unset or unparsable); read once per call site (static) so every consumer of the plan agrees
static std::vector<double> tp_env_shares(const char * name) {
    std::vector<double> v;
    if (const char * e = getenv(name)) {
        char * p = const_cast<char *>(e);
        while (*p) {
            char * end = nullptr;
            v.push_back(strtod(p, &end));
            if (end == p) { break; }
            p = *end == ',' ? end + 1 : end;
        }
    }
    return v;
}

// LLAMA_TP_FF_SHARES=a,b,c (Task 15, deepseek4 balance): the shares of the FF splits (routed + shared experts) only, independent of the --tp-shares that cut the attention
// (o-groups are 8 coarse units, the FF is 16 with LLAMA_TP_FF_GRANULE=128): the ranks are not equally fast, and the two splits want different ratios. Unset = the shares.
// Like the granule it must be set identically on every rank.
static std::vector<double> tp_ff_shares(const std::vector<double> & shares) {
    static const std::vector<double> over = tp_env_shares("LLAMA_TP_FF_SHARES");
    return over.size() == shares.size() ? over : shares;
}

// LLAMA_TP_GROUP_SHARES=a,b,c (Task 18D, deepseek4 balance): the shares of the o-group split of the attention only (wq_b heads, sink, wo_a, wo_b), so the group counts (3/2/3)
// do not have to follow the shares that cut the vocab (the head) of --tp-shares. Unset = the shares. Must be set identically on every rank (the plan hash check refuses a mix).
// An empty `shares` means equal shares (the loader and the tests pass it for "no --tp-shares"): the override still applies when it has one entry per rank.
static std::vector<double> tp_group_shares(const std::vector<double> & shares, int n_ranks) {
    static const std::vector<double> over = tp_env_shares("LLAMA_TP_GROUP_SHARES");
    return (int) over.size() == n_ranks ? over : shares;
}

int64_t tp_ff_granule(int64_t n_ff) {
    // LLAMA_TP_FF_GRANULE=<multiple of 32> (Task 15, deepseek4 balance): a finer unit for the FF split than 256, e.g. 128 (2048 -> 16 units instead of 8) so the shares can
    // balance ranks that are not equally fast. Unset = the historical rule (every GLM plan, golden-tested). It must be set identically on every rank (it changes the plan).
    static const int64_t over = [] { const char * e = getenv("LLAMA_TP_FF_GRANULE"); return e ? (int64_t) atoll(e) : (int64_t) 0; }();
    if (over >= 32 && over % 32 == 0 && n_ff % over == 0) {
        return over;
    }
    return n_ff % 256 == 0 ? 256 : (n_ff % 32 == 0 ? 32 : 1);
}

std::vector<int64_t> tp_ff_counts(int64_t n_ff, int n_ranks, const std::vector<double> & shares) {
    return tp_split_counts(n_ff, n_ranks, tp_ff_shares(shares), tp_ff_granule(n_ff));
}

std::vector<int64_t> tp_engram_counts(int64_t num_embeddings, int n_ranks, const std::vector<double> & shares) {
    return tp_split_counts(num_embeddings, n_ranks, shares, 1);
}

// ---- qwen4exp ------------------------------------------------------------------------------------------------------------------

// The FF (expert dim) split of qwen4exp. tp_ff_counts keeps the 256 granule whenever n_ff is a multiple of 256, which leaves ranks without a slice as soon as
// n_ff / 256 < n_ranks: Qwen4-35B-A3B has FF 512 = 2 granules, so 3 ranks could not be planned ("empty slice"). Fall back to the 32 granule (the block of every
// quantization a down projection can have besides the K-quants) in that case only; a K-quant down that then misses its 256 block is refused with its name by
// tp_check_alignment. Every plan the 256 granule could make is unchanged (Qwen3.8: 640 and 1280 take the same branch as before).
std::vector<int64_t> tp_q4x_ff_counts(int64_t n_ff, int n_ranks, const std::vector<double> & shares) {
    int64_t granule = tp_ff_granule(n_ff);
    if (granule > 32 && n_ff / granule < n_ranks && n_ff % 32 == 0) {
        granule = 32;
    }
    return tp_split_counts(n_ff, n_ranks, tp_ff_shares(shares), granule);
}

static void q4x_check_geom(const tp_q4x_geom & g) {
    if (g.n_head < 1 || g.n_head_kv < 1 || g.n_head % g.n_head_kv != 0 || g.head_dim < 1 || g.gdn_k_heads < 1 || g.gdn_v_per_k < 1 ||
        g.gdn_head_dim < 1) {
        throw std::invalid_argument("tp qwen4exp: bad geometry (n_head " + std::to_string(g.n_head) + ", n_head_kv " + std::to_string(g.n_head_kv) +
                                    ", gdn k heads " + std::to_string(g.gdn_k_heads) + ")");
    }
}

std::vector<int64_t> tp_q4x_heads_per_group(const tp_q4x_geom & g, int n_ranks, const std::vector<double> & shares) {
    q4x_check_geom(g);
    std::vector<int64_t> c = tp_split_counts(g.n_head / g.n_head_kv, n_ranks, shares, 1);
    for (int r = 0; r < n_ranks; ++r) {
        if (c[r] < 1) {
            throw std::invalid_argument("tp qwen4exp: rank " + std::to_string(r) + " would get no attention head of a kv group (" +
                                        std::to_string(g.n_head / g.n_head_kv) + " heads per group)");
        }
    }
    return c;
}

std::vector<int64_t> tp_q4x_gdn_k_counts(const tp_q4x_geom & g, int n_ranks, const std::vector<double> & shares) {
    q4x_check_geom(g);
    std::vector<int64_t> c = tp_split_counts(g.gdn_k_heads, n_ranks, shares, 1);
    for (int r = 0; r < n_ranks; ++r) {
        if (c[r] < 1) {
            throw std::invalid_argument("tp qwen4exp: rank " + std::to_string(r) + " would get no GDN key head of " + std::to_string(g.gdn_k_heads));
        }
    }
    return c;
}

// tensors every qwen4exp rank holds in full, on purpose (an unknown name throws)
static bool q4x_replicated(const std::string & base) {
    static const char * const exact[] = {
        "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight",
        "attn_q_norm.weight", "attn_k_norm.weight", "attn_k.weight", "attn_v.weight", "ssm_norm.weight",
        "ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight",
    };
    for (const char * e : exact) {
        if (base == e) {
            return true;
        }
    }
    return base.rfind("hc_", 0) == 0 || base.rfind("indexer.", 0) == 0 ||
           base.rfind("ple_", 0) == 0 || base.rfind("nextn.", 0) == 0;
}

static bool nemochonk_replicated(const std::string & base) {
    static const char * const exact[] = {
        "output_norm.weight", "hc_head_read.weight",
        "attn_norm.weight", "ffn_norm.weight", "ffn_pre_exp_norm.weight", "ffn_routed_norm.weight",
        "ffn_gate_inp.weight", "exp_probs_b.bias", "ffn_latent_down.weight", "ffn_latent_up.weight",
    };
    for (const char * e : exact) {
        if (base == e) {
            return true;
        }
    }
    return base.rfind("hc_", 0) == 0 || base.rfind("indexer.", 0) == 0 || base.rfind("nextn.", 0) == 0;
}

static tp_shard nemochonk_plan(const std::string & name, const std::string & base, const tp_tensor_shape & full, int rank,
                               const std::vector<double> & shares, ggml_type type, const tp_q4x_geom & g) {
    const int n = (int) shares.size();
    tp_shard  s;
    if (base == "token_embd.weight") {
        const char * rep_emb = std::getenv("LLAMA_TP_REPLICATE_EMBD");
        if (rep_emb && rep_emb[0] == '1') {
            return s;
        }
        s.absent = rank != 0;
        return s;
    }
    if (nemochonk_replicated(base)) {
        return s;
    }
    auto make = [&](tp_split kind, int dim, int64_t unit, const std::vector<std::pair<int64_t, int64_t>> & unit_runs) {
        s.kind     = kind;
        s.dim      = dim;
        s.full_dim = full.ne[dim];
        s.count    = 0;
        for (const auto & ur : unit_runs) {
            s.segs.push_back({ ur.first * unit, ur.second * unit });
            s.count += ur.second * unit;
        }
        s.begin = s.segs.front().first;
        if (s.segs.size() == 1) {
            s.segs.clear();
        }
        for (const auto & sg : (s.segs.empty() ? std::vector<std::pair<int64_t, int64_t>>{ { s.begin, s.count } } : s.segs)) {
            if (sg.first < 0 || sg.second <= 0 || sg.first + sg.second > full.ne[dim]) {
                throw std::runtime_error(fmt_err(name, rank, "run [" + std::to_string(sg.first) + ", +" + std::to_string(sg.second) + ") is outside dim " +
                                                  std::to_string(dim) + " of size " + std::to_string(full.ne[dim])));
            }
            tp_check_alignment(name, rank, dim, sg.first, sg.second, type);
        }
        return s;
    };

    const int64_t h = g.gdn_k_heads;
    const int64_t d = g.gdn_head_dim;
    const int64_t v = g.gdn_v_per_k;
    const int64_t r = g.ssm_householder_count;

    const std::vector<int64_t> gc = tp_split_counts(h, n, shares, 1);
    int64_t ga = 0;
    for (int i = 0; i < rank; ++i) { ga += gc[i]; }
    const std::vector<int64_t> hc = tp_split_counts(g.n_head, n, shares, 1);
    int64_t ha = 0;
    for (int i = 0; i < rank; ++i) { ha += hc[i]; }

    if (base == "attn_q.weight") {
        if (full.ne[1] == h * d) {
            return make(tp_split::HEADS, 1, d, { { ga, gc[rank] } });
        }
        return make(tp_split::HEADS, 1, g.head_dim, { { ha, hc[rank] } });
    }
    if (base == "attn_k.weight") {
        if (full.ne[1] == h * d * r) {
            std::vector<std::pair<int64_t, int64_t>> runs;
            for (int64_t st = 0; st < r; ++st) { runs.push_back({ st * h + ga, gc[rank] }); }
            return make(tp_split::HEADS, 1, d, runs);
        }
        return s; // MQA kv_head == 1: replicated
    }
    if (base == "attn_v.weight") {
        if (full.ne[1] == h * v * r) {
            std::vector<std::pair<int64_t, int64_t>> runs;
            for (int64_t st = 0; st < r; ++st) { runs.push_back({ st * h + ga, gc[rank] }); }
            return make(tp_split::HEADS, 1, v, runs);
        }
        return s; // MQA kv_head == 1: replicated
    }
    if (base == "attn_output.weight") {
        if (full.ne[0] == h * v) {
            return make(tp_split::HEADS, 0, v, { { ga, gc[rank] } });
        }
        return make(tp_split::HEADS, 0, g.head_dim, { { ha, hc[rank] } });
    }
    if (base == "attn_gate.weight") {
        return make(tp_split::HEADS, 1, v, { { ga, gc[rank] } });
    }
    if (base == "ssm_conv1d.weight") {
        std::vector<std::pair<int64_t, int64_t>> runs;
        runs.push_back({ ga * d, gc[rank] * d });
        for (int64_t st = 0; st < r; ++st) {
            runs.push_back({ (h + st * h + ga) * d, gc[rank] * d });
        }
        const int64_t v0 = h * d * (1 + r);
        for (int64_t st = 0; st < r; ++st) {
            runs.push_back({ v0 + (st * h + ga) * v, gc[rank] * v });
        }
        return make(tp_split::HEADS, 1, 1, runs);
    }
    if (base == "ssm_alpha.weight") {
        return make(tp_split::HEADS, 1, 1, { { ga, gc[rank] } });
    }
    if (base == "ssm_beta.weight") {
        std::vector<std::pair<int64_t, int64_t>> runs;
        for (int64_t st = 0; st < r; ++st) { runs.push_back({ st * h + ga, gc[rank] }); }
        return make(tp_split::HEADS, 1, 1, runs);
    }
    if (base == "ssm_a.weight" || base == "ssm_a" || base == "ssm_dt.bias") {
        return make(tp_split::HEADS, 0, 1, { { ga, gc[rank] } });
    }
    if (base == "ssm_norm.weight") {
        return make(tp_split::HEADS, 0, v, { { ga, gc[rank] } });
    }

    const bool ff_col = base == "ffn_up.weight" || base == "ffn_up_exps.weight" || base == "ffn_up_shexp.weight";
    const bool ff_row = base == "ffn_down.weight" || base == "ffn_down_exps.weight" || base == "ffn_down_shexp.weight";
    if (ff_col || ff_row) {
        const int     dim   = ff_col ? 1 : 0;
        const int64_t total = full.ne[dim];
        // NemoChonk graph builders read sharded tensor shapes directly (not tp_q4x_ff_counts),
        // so this rule is the sole owner of the 128-vs-256 FF granule.
        const int64_t gran  = (!g.shexp_q256 && total % 128 == 0) ? 128 : tp_ff_granule(total);
        const std::vector<int64_t> c = tp_split_counts(total, n, tp_ff_shares(shares), gran);
        int64_t b = 0;
        for (int i = 0; i < rank; ++i) { b += c[i]; }
        if (c[rank] == 0) {
            throw std::runtime_error(fmt_err(name, rank, "shares give this rank an empty slice of dim " + std::to_string(dim)));
        }
        const bool exps = base.find("_exps") != std::string::npos;
        return make(exps ? tp_split::EXPERT_FF : (ff_col ? tp_split::COL : tp_split::ROW), dim, 1, { { b, c[rank] } });
    }

    if (base == "output.weight") {
        const char * rep_out = std::getenv("LLAMA_TP_REPLICATE_OUTPUT");
        if (rep_out && rep_out[0] == '1') {
            s.absent = rank != 0;
            return s;
        }
        const int64_t        V  = full.ne[1];
        const int64_t        gr = V % 32 == 0 ? 32 : 1;
        std::vector<int64_t> c  = tp_split_counts(V, n, shares, gr);
        int64_t              b  = 0;
        for (int i = 0; i < rank; ++i) { b += c[i]; }
        if (c[rank] == 0) {
            throw std::runtime_error(fmt_err(name, rank, "shares give this rank an empty vocab slice"));
        }
        return make(tp_split::VOCAB, 1, 1, { { b, c[rank] } });
    }

    throw std::runtime_error(fmt_err(name, rank, "no nemochonk shard rule for '" + base + "'"));
}

static tp_shard inkling2_plan(const std::string & name, const std::string & base, const tp_tensor_shape & full, int rank,
                              const std::vector<double> & shares, ggml_type type, const tp_q4x_geom & g) {
    const int n = (int) shares.size();
    tp_shard  s;
    if (base == "token_embd.weight") {
        const char * rep_emb = std::getenv("LLAMA_TP_REPLICATE_EMBD");
        if (rep_emb && rep_emb[0] == '1') {
            return s;
        }
        s.absent = rank != 0;
        return s;
    }
    auto make = [&](tp_split kind, int dim, int64_t begin, int64_t count) {
        s.kind     = kind;
        s.dim      = dim;
        s.full_dim = full.ne[dim];
        s.begin    = begin;
        s.count    = count;
        tp_check_alignment(name, rank, dim, begin, count, type);
        return s;
    };
    auto has_prefix = [&](const char * pfx) { return base.rfind(pfx, 0) == 0; };
    const bool is_exp_base = has_prefix("ffn_gate_up_exps.weight") ||
                             has_prefix("ffn_gate_exps.weight") ||
                             has_prefix("ffn_up_exps.weight") ||
                             has_prefix("ffn_down_exps.weight");
    if (is_exp_base && g.moe_ep_tp) {
        auto ends_with = [&](const char * sfx) {
            const size_t sl = std::strlen(sfx);
            return base.size() >= sl && base.compare(base.size() - sl, sl, sfx) == 0;
        };
        if (ends_with(".flute.vec_lut") || ends_with(".se_ids") || ends_with(".se_weights") ||
            ends_with(".fq.pl") || ends_with(".fq.pr") ||
            ends_with(".ost.scale") || ends_with(".ost.pre_scale")) {
            return s; // replicated
        }
        const int edim = ends_with(".lb.bias") ? 1 : 2;
        const std::vector<int64_t> ec = tp_split_counts(full.ne[edim], n, shares, 1);
        int64_t eb = 0;
        for (int r = 0; r < rank; ++r) {
            eb += ec[r];
        }
        if (ec[rank] <= 0) {
            throw std::runtime_error(fmt_err(name, rank, "shares give this rank 0 routed experts"));
        }
        return make(tp_split::EXPERT_E, edim, eb, ec[rank]);
    }
    if (base == "output.weight") {
        const char * rep_out = std::getenv("LLAMA_TP_REPLICATE_OUTPUT");
        if (rep_out && rep_out[0] == '1') {
            s.absent = rank != 0;
            return s;
        }
        const int64_t        V  = full.ne[1];
        const int64_t        gr = V % 32 == 0 ? 32 : 1;
        std::vector<int64_t> c  = tp_split_counts(V, n, shares, gr);
        int64_t              b  = 0;
        for (int r = 0; r < rank; ++r) {
            b += c[r];
        }
        if (c[rank] == 0) {
            throw std::runtime_error(fmt_err(name, rank, "shares give this rank an empty vocab slice"));
        }
        return make(tp_split::VOCAB, 1, b, c[rank]);
    }
    // Attention, short convs, loop controllers, norms, and residual queries are replicated across ranks.
    return s;
}

static tp_shard q4x_plan(const std::string & name, const std::string & base, const tp_tensor_shape & full, int rank,
                         const std::vector<double> & shares, ggml_type type, const tp_q4x_geom & g) {
    if (g.is_inkling2) {
        return inkling2_plan(name, base, full, rank, shares, type, g);
    }
    if (g.ssm_householder_count > 0) {
        return nemochonk_plan(name, base, full, rank, shares, type, g);
    }
    const int n = (int) shares.size();
    tp_shard  s;
    if (base == "token_embd.weight" || base == "per_layer_token_embd.weight") {
        const char * rep_emb = std::getenv("LLAMA_TP_REPLICATE_EMBD");
        if (rep_emb && rep_emb[0] == '1') {
            return s; // replicated on every rank: avoids CPU tp_embed_broadcast splits + layer-0 TCP RTT
        }
        s.absent = rank != 0;   // rank 0 looks both up and broadcasts the result
        return s;
    }
    if (q4x_replicated(base)) {
        return s;
    }
    // runs on `dim` of `unit` indices each: [first unit, unit count)
    auto make = [&](tp_split kind, int dim, int64_t unit, const std::vector<std::pair<int64_t, int64_t>> & unit_runs) {
        s.kind     = kind;
        s.dim      = dim;
        s.full_dim = full.ne[dim];
        s.count    = 0;
        for (const auto & ur : unit_runs) {
            s.segs.push_back({ ur.first * unit, ur.second * unit });
            s.count += ur.second * unit;
        }
        s.begin = s.segs.front().first;
        if (s.segs.size() == 1) {
            s.segs.clear();
        }
        for (const auto & sg : (s.segs.empty() ? std::vector<std::pair<int64_t, int64_t>>{ { s.begin, s.count } } : s.segs)) {
            if (sg.first < 0 || sg.second <= 0 || sg.first + sg.second > full.ne[dim]) {
                throw std::runtime_error(fmt_err(name, rank, "run [" + std::to_string(sg.first) + ", +" + std::to_string(sg.second) + ") is outside dim " +
                                                  std::to_string(dim) + " of size " + std::to_string(full.ne[dim])));
            }
            tp_check_alignment(name, rank, dim, sg.first, sg.second, type);
        }
        return s;
    };
    auto expect = [&](int dim, int64_t size) {
        if (full.ne[dim] != size) {
            throw std::runtime_error(fmt_err(name, rank, "dim " + std::to_string(dim) + " is " + std::to_string(full.ne[dim]) + ", the qwen4exp geometry says " +
                                              std::to_string(size)));
        }
    };

    const bool attn_q = base == "attn_q.weight", attn_o = base == "attn_output.weight";
    if (attn_q || attn_o) {
        if (g.replicate_attn) {
            return s;
        }
        const std::vector<int64_t> c  = tp_q4x_heads_per_group(g, n, shares);
        const int64_t              G  = g.n_head / g.n_head_kv;
        int64_t                    off = 0;
        for (int r = 0; r < rank; ++r) {
            off += c[r];
        }
        std::vector<std::pair<int64_t, int64_t>> runs;
        for (int64_t kv = 0; kv < g.n_head_kv; ++kv) {
            runs.push_back({ kv * G + off, c[rank] });
        }        const int     dim  = attn_q ? 1 : 0;
        const int64_t unit = (int64_t) g.head_dim * (attn_q ? 2 : 1);   // attn_q rows per head: [q | gate]
        expect(dim, unit * g.n_head);
        return make(tp_split::HEADS, dim, unit, runs);
    }

    const bool qkv      = base == "attn_qkv.weight" || base == "ssm_conv1d.weight";
    const bool qkv_gate = base == "attn_qkv_gate.weight";
    const bool ba_cat   = base == "ssm_beta_alpha.weight";
    const bool v_d1     = base == "attn_gate.weight" || base == "ssm_beta.weight" || base == "ssm_alpha.weight";
    const bool v_d0     = base == "ssm_a" || base == "ssm_dt.bias" || base == "ssm_out.weight";
    if (qkv || qkv_gate || ba_cat || v_d1 || v_d0) {
        if (g.replicate_attn) {
            return s;
        }
        const std::vector<int64_t> c = tp_q4x_gdn_k_counts(g, n, shares);
        const int64_t              K = g.gdn_k_heads;
        int64_t                    a = 0;
        for (int r = 0; r < rank; ++r) {
            a += c[r];
        }
        // TEST HOOK (0 in production): move the range by test_shift_gdn heads without wrapping, clamped to the last valid start, so the
        // ranges overlap and leave head 0 out (a wrapping shift would only permute the heads, which is still a correct split)
        a = std::min<int64_t>(a + g.test_shift_gdn, K - c[rank]);
        // per-head unit: GD channels for the projections, 1 for the per-head scalars
        const bool    scalar = ba_cat || base == "ssm_beta.weight" || base == "ssm_alpha.weight" || base == "ssm_a" || base == "ssm_dt.bias";
        const int64_t unit   = scalar ? 1 : g.gdn_head_dim;
        std::vector<std::pair<int64_t, int64_t>> runs;
        int64_t v0 = 0;
        if (qkv || qkv_gate) {
            runs.push_back({ a, c[rank] });          // q
            runs.push_back({ K + a, c[rank] });      // k
            v0 = 2 * K;
        }
        for (int64_t rep = 0; rep < g.gdn_v_per_k; ++rep) {
            runs.push_back({ v0 + rep * K + a, c[rank] });
        }
        int64_t total_heads = v0 + K * g.gdn_v_per_k;
        if (qkv_gate || ba_cat) {
            const int64_t second_base = total_heads;
            for (int64_t rep = 0; rep < g.gdn_v_per_k; ++rep) {
                runs.push_back({ second_base + rep * K + a, c[rank] });
            }
            total_heads += K * g.gdn_v_per_k;
        }
        const int dim = (qkv || qkv_gate || ba_cat || v_d1) ? 1 : 0;
        expect(dim, unit * total_heads);
        return make(tp_split::HEADS, dim, unit, runs);
    }

    const bool ff_col = base == "ffn_gate_exps.weight" || base == "ffn_up_exps.weight" || base == "ffn_gate_shexp.weight" || base == "ffn_up_shexp.weight";
    const bool ff_row = base == "ffn_down_exps.weight" || base == "ffn_down_shexp.weight";
    if (ff_col || ff_row) {
        const int                  dim = ff_col ? 1 : 0;
        const std::vector<int64_t> c   = tp_q4x_ff_counts(full.ne[dim], n, shares);
        int64_t                    b   = 0;
        for (int r = 0; r < rank; ++r) {
            b += c[r];
        }
        if (c[rank] == 0) {
            throw std::runtime_error(fmt_err(name, rank, "shares give this rank an empty slice of dim " + std::to_string(dim)));
        }
        const bool exps = base.find("_exps") != std::string::npos;
        return make(exps ? tp_split::EXPERT_FF : (ff_col ? tp_split::COL : tp_split::ROW), dim, 1, { { b, c[rank] } });
    }

    if (base == "output.weight") {
        const char * rep_out = std::getenv("LLAMA_TP_REPLICATE_OUTPUT");
        if (rep_out && rep_out[0] == '1') {
            s.absent = rank != 0; // rank 0 holds full lm_head (shares with DFlash2); workers skip output.weight & lm_head
            return s;
        }
        const int64_t        V  = full.ne[1];
        const int64_t        gr = V % 32 == 0 ? 32 : 1;
        std::vector<int64_t> c  = tp_split_counts(V, n, shares, gr);
        int64_t              b  = 0;
        for (int r = 0; r < rank; ++r) {
            b += c[r];
        }
        if (c[rank] == 0) {
            throw std::runtime_error(fmt_err(name, rank, "shares give this rank an empty vocab slice"));
        }
        return make(tp_split::VOCAB, 1, 1, { { b, c[rank] } });
    }

    throw std::runtime_error(fmt_err(name, rank, "no qwen4exp shard rule for '" + base + "' (add it to the rules or the replicated list)"));
}

tp_shard tp_plan_shard(const std::string & name, const tp_tensor_shape & full, int rank, const std::vector<double> & shares,
                       ggml_type type, int n_head, int n_main_layers, int n_group, const tp_q4x_geom * q4x) {
    tp_shard s;
    const int n = std::max<int>(1, (int) shares.size());
    if (rank < 0 || rank >= n) {
        throw std::runtime_error(fmt_err(name, rank, "rank out of range for " + std::to_string(n) + " ranks"));
    }
    if (n_main_layers > 0 && layer_index(name) >= n_main_layers) {
        s.kind = tp_split::EXCLUDED; // NextN / MTP layer: not part of the TP trunk
        return s;
    }
    if (n == 1) {
        return s; // single rank: everything replicated, token_embd present
    }
    const std::string base = base_name(name);
    if (q4x) {
        return q4x_plan(name, base, full, rank, shares, type, *q4x);
    }
    if (base == "output.weight" && n_group > 0) {
        const char * rep_out = std::getenv("LLAMA_TP_REPLICATE_OUTPUT");
        if (rep_out && rep_out[0] == '1') {
            s.absent = rank != 0; // rank 0 holds full lm_head; workers skip output.weight and lm_head
            return s;
        }
    }
    if (base == "token_embd.weight" || base == "per_layer_token_embd.weight") {
        s.absent = rank != 0;
        return s;
    }
    role r;
    if (!find_role(base, &r)) {
        if (n_group > 0 && !dsv4_replicated(base)) {
            throw std::runtime_error(fmt_err(name, rank, "no deepseek4 shard rule for '" + base + "' (add it to the role table or the replicated list)"));
        }
        return s; // unknown / small tensor: replicated
    }
    if (r.group && n_group < 1) {
        throw std::runtime_error(fmt_err(name, rank, "grouped attention tensor needs n_group (deepseek4 o_groups) > 0"));
    }

    const int     dim   = r.dim;
    const int64_t total = full.ne[dim];
    // a tensor whose split dim is 1 cannot be head- or FF-split (e.g. a 1-wide stub)
    int64_t unit = 1, granule = 1;
    bool is_ff = false;
    if (r.heads) {
        if (n_head < 1 || total % n_head != 0) {
            throw std::runtime_error(fmt_err(name, rank, "dim " + std::to_string(dim) + " of size " + std::to_string(total) +
                                              " does not divide into " + std::to_string(n_head) + " heads"));
        }
        unit    = total / n_head;
        granule = tp_head_granule(n_head, n_group); // glm: 2-head granule keeps KDA slices a multiple of 256 -> 22/22/20; deepseek4: one o-group
    } else if (r.group) {
        if (total % n_group != 0) {
            throw std::runtime_error(fmt_err(name, rank, "dim " + std::to_string(dim) + " of size " + std::to_string(total) +
                                              " does not divide into " + std::to_string(n_group) + " o-groups"));
        }
        unit    = total / n_group; // o_lora_rank per group
        granule = 1;
    } else if (base == "engram_embed.weight") {
        granule = 1; // Engram tables have prime-sum row counts; always split at granule 1 (matches tp_engram_counts)
    } else if (r.kind == tp_split::VOCAB && total % 256 != 0) {
        granule = 1; // logits slices have no block constraint
    } else {
        granule = tp_ff_granule(total); // 256, else 32 (same for gate/up on dim 1 and down on dim 0 so their slices always agree), else 1
        is_ff   = r.kind != tp_split::VOCAB;   // the vocab / logits split keeps the shares (its slices are computed from them elsewhere)
    }
    const int64_t        units = total / unit;
    // deepseek4 o-group slices (heads with n_group > 0, and the grouped wo_a / wo_b) follow tp_group_shares, exactly like tp_head_counts / tp_group_counts
    const bool           is_grp = n_group > 0 && (r.heads || r.group);
    std::vector<int64_t> cnt   = tp_split_counts(units, n, is_ff ? tp_ff_shares(shares) : is_grp ? tp_group_shares(shares, n) : shares, granule);
    int64_t              begin = 0;
    for (int i = 0; i < rank; i++) {
        begin += cnt[i];
    }
    s.kind     = r.kind;
    s.dim      = dim;
    s.begin    = begin * unit;
    s.count    = cnt[rank] * unit;
    s.full_dim = total;
    if (s.count == 0) {
        throw std::runtime_error(fmt_err(name, rank, "shares give this rank an empty slice of dim " + std::to_string(dim)));
    }
    tp_check_alignment(name, rank, dim, s.begin, s.count, type);
    return s;
}

tp_tensor_shape tp_shard_shape(const tp_shard & s, const tp_tensor_shape & full) {
    tp_tensor_shape o = full;
    if (s.absent) {
        o.ne[1] = o.ne[2] = o.ne[3] = 1; // one-row stub
    } else if (s.kind != tp_split::NONE) {
        o.ne[s.dim] = s.count;
    }
    return o;
}

size_t tp_shard_nbytes(const tp_shard & s, const tp_tensor_shape & full) {
    if (s.absent || s.kind == tp_split::EXCLUDED) {
        return 0;
    }
    tp_tensor_shape o = tp_shard_shape(s, full);
    return ggml_row_size(o.type, o.ne[0]) * (size_t) (o.ne[1] * o.ne[2] * o.ne[3]);
}

void tp_mem_source::read(uint64_t off, void * dst, size_t n) {
    if (off + n < off || off + n > size) {
        throw std::runtime_error("tp_mem_source: read past the end (" + std::to_string(off) + " + " + std::to_string(n) + " > " + std::to_string(size) + ")");
    }
    memcpy(dst, base + off, n);
}

void tp_file_source::read(uint64_t off, void * dst, size_t n) {
#ifdef _WIN32
    if (_fseeki64(f, (int64_t) off, SEEK_SET) != 0 || fread(dst, 1, n, f) != n) {
#else
    if (fseeko(f, (off_t) off, SEEK_SET) != 0 || fread(dst, 1, n, f) != n) {
#endif
        throw std::runtime_error("tp_file_source: short read of " + std::to_string(n) + " bytes at offset " + std::to_string(off));
    }
}

// Contiguous runs (NONE, or a split on dim >= 1): each run is one slab of count * (bytes per index of dim).
template <class F>
static bool for_each_run(const tp_shard & s, const tp_tensor_shape & full, uint64_t base, F && f) {
    const size_t  rs     = ggml_row_size(full.type, full.ne[0]);
    const int64_t total_rows = full.ne[1] * full.ne[2] * full.ne[3];
    if (s.kind == tp_split::NONE) {
        return f(base, rs * (size_t) total_rows);
    }
    const size_t  u     = rs * (size_t) prod_from(full.ne, 1, s.dim);   // bytes per index on dim
    const size_t  inner = u * (size_t) full.ne[s.dim];
    const int64_t outer = prod_from(full.ne, s.dim + 1, 4);
    const auto    runs  = shard_runs(s);
    for (int64_t o = 0; o < outer; o++) {
        for (const auto & r : runs) { // the local slab is the runs concatenated, in order
            if (!f(base + (uint64_t) o * inner + (uint64_t) r.first * u, (size_t) r.second * u)) {
                return false;
            }
        }
    }
    return true;
}

// Strided slices (split on dim 0): read windows of whole rows sequentially, gather the slice of each row.
static bool for_each_row_window(tp_source & src, uint64_t base, const tp_shard & s, const tp_tensor_shape & full,
                                const std::function<bool(const void *, size_t)> & sink) {
    const size_t  rs   = ggml_row_size(full.type, full.ne[0]);
    const size_t  sl   = ggml_row_size(full.type, s.count);
    const int64_t rows = full.ne[1] * full.ne[2] * full.ne[3];
    const int64_t W    = std::max<int64_t>(1, (int64_t) (PIECE / rs));
    // byte offset and length of each run inside a row (runs are block aligned, see validate_shard)
    std::vector<std::pair<size_t, size_t>> rb;
    for (const auto & r : shard_runs(s)) {
        rb.push_back({ ggml_row_size(full.type, r.first), ggml_row_size(full.type, r.second) });
    }
    std::vector<uint8_t> win((size_t) std::min<int64_t>(W, rows) * rs);
    std::vector<uint8_t> out((size_t) std::min<int64_t>(W, rows) * sl);
    for (int64_t r0 = 0; r0 < rows; r0 += W) {
        const int64_t w = std::min<int64_t>(W, rows - r0);
        src.read(base + (uint64_t) r0 * rs, win.data(), (size_t) w * rs);
        for (int64_t i = 0; i < w; i++) {
            size_t o = 0;
            for (const auto & b : rb) {
                memcpy(out.data() + (size_t) i * sl + o, win.data() + (size_t) i * rs + b.first, b.second);
                o += b.second;
            }
        }
        if (!sink(out.data(), (size_t) w * sl)) {
            return false;
        }
    }
    return true;
}

bool tp_visit_shard(tp_source & src, uint64_t base_off, const tp_shard & s, const tp_tensor_shape & full,
                    const std::function<bool(const void *, size_t)> & sink, const std::string & name, int rank) {
    if (s.absent || s.kind == tp_split::EXCLUDED) {
        return true;
    }
    if (s.kind != tp_split::NONE) {
        validate_shard(s, full, name, rank);
    }
    if (s.kind != tp_split::NONE && s.dim == 0) {
        return for_each_row_window(src, base_off, s, full, sink);
    }
    std::vector<uint8_t> buf;
    return for_each_run(s, full, base_off, [&](uint64_t off, size_t len) {
        if (buf.empty()) {
            buf.resize(PIECE);
        }
        for (size_t done = 0; done < len;) {
            const size_t c = std::min(PIECE, len - done);
            src.read(off + done, buf.data(), c);
            if (!sink(buf.data(), c)) {
                return false;
            }
            done += c;
        }
        return true;
    });
}

size_t tp_read_shard(tp_source & src, uint64_t base_off, const tp_shard & s, const tp_tensor_shape & full, void * dst,
                     const std::string & name, int rank) {
    if (s.absent || s.kind == tp_split::EXCLUDED) {
        return 0;
    }
    if (s.kind != tp_split::NONE) {
        validate_shard(s, full, name, rank);
    }
    uint8_t * d   = (uint8_t *) dst;
    size_t    pos = 0;
    if (s.kind != tp_split::NONE && s.dim == 0) {
        for_each_row_window(src, base_off, s, full, [&](const void * p, size_t n) {
            memcpy(d + pos, p, n);
            pos += n;
            return true;
        });
        return pos;
    }
    // contiguous runs go straight into dst, no staging
    for_each_run(s, full, base_off, [&](uint64_t off, size_t len) {
        src.read(off, d + pos, len);
        pos += len;
        return true;
    });
    return pos;
}

bool tp_recv_tensors(tp_comm & comm, const std::function<void *(const std::string &, size_t)> & alloc, int src_rank,
                     int idle_timeout_ms) {
    for (;;) {
        std::string name;
        size_t      bytes = 0;
        if (!comm.recv_tensor(&name, &bytes, alloc, src_rank, idle_timeout_ms)) {
            return false;
        }
        if (name.empty()) {
            return true;
        }
    }
}
