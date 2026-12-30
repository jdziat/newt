#include "llama-jetspec.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

// Keep all helpers strictly inside anonymous namespace for UNITY_BUILD safety in src/models/*.cpp.

template <typename Fn>
static inline void js_parallel_for(int64_t n, int64_t min_chunk, Fn && fn) {
    if (n <= 0) {
        return;
    }
    const unsigned hw = std::thread::hardware_concurrency();
    int64_t n_thr = (hw > 1u) ? static_cast<int64_t>(std::min<unsigned>(hw, 32u)) : 1;
    if (min_chunk > 0) {
        n_thr = std::min<int64_t>(n_thr, (n + min_chunk - 1) / min_chunk);
    }
    if (n_thr <= 1) {
        fn(0, 0, n);
        return;
    }
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(n_thr - 1));
    const int64_t chunk = (n + n_thr - 1) / n_thr;
    for (int64_t t = 1; t < n_thr; ++t) {
        const int64_t beg = t * chunk;
        const int64_t end = std::min<int64_t>(n, beg + chunk);
        if (beg < end) {
            threads.emplace_back([&, t, beg, end]() { fn(t, beg, end); });
        }
    }
    fn(0, 0, std::min<int64_t>(n, chunk));
    for (auto & th : threads) {
        th.join();
    }
}

static inline float js_sigmoid(float x) {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

static inline void js_rmsnorm(const float * x, const float * w, float * out, int32_t d, float eps = 1e-5f) {
    float ss = 0.0f;
    for (int32_t i = 0; i < d; ++i) {
        ss += x[i] * x[i];
    }
    const float inv = 1.0f / std::sqrt(ss / static_cast<float>(std::max<int32_t>(1, d)) + eps);
    for (int32_t i = 0; i < d; ++i) {
        out[i] = x[i] * inv * (w ? w[i] : 1.0f);
    }
}

static inline void js_matvec(const float * W, const float * x, float * y, int32_t rows, int32_t cols, bool add = false) {
    js_parallel_for(static_cast<int64_t>(rows), 512, [&](int64_t, int64_t beg, int64_t end) {
        for (int64_t r = beg; r < end; ++r) {
            const float * wr = W + static_cast<size_t>(r) * static_cast<size_t>(cols);
            float acc = add ? y[r] : 0.0f;
            for (int32_t c = 0; c < cols; ++c) {
                acc += wr[c] * x[c];
            }
            y[r] = acc;
        }
    });
}

static inline float js_softmax_and_entropy(const float * logits, float * probs, int32_t n) {
    if (n <= 0) {
        return 0.0f;
    }
    if (n < 8192) {
        float max_l = logits[0];
        for (int32_t i = 1; i < n; ++i) {
            if (logits[i] > max_l) {
                max_l = logits[i];
            }
        }
        double sum = 0.0;
        for (int32_t i = 0; i < n; ++i) {
            const float e = std::exp(logits[i] - max_l);
            probs[i] = e;
            sum += static_cast<double>(e);
        }
        const float inv = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
        double ent = 0.0;
        for (int32_t i = 0; i < n; ++i) {
            const float p = probs[i] * inv;
            probs[i] = p;
            if (p > 1e-12f) {
                ent -= static_cast<double>(p) * std::log(static_cast<double>(p));
            }
        }
        return static_cast<float>(ent);
    }

    float max_tls[32];
    for (int i = 0; i < 32; ++i) max_tls[i] = -std::numeric_limits<float>::infinity();
    js_parallel_for(static_cast<int64_t>(n), 8192, [&](int64_t tid, int64_t beg, int64_t end) {
        float lm = logits[beg];
        for (int64_t i = beg + 1; i < end; ++i) {
            if (logits[i] > lm) lm = logits[i];
        }
        max_tls[tid] = lm;
    });
    float max_l = max_tls[0];
    for (int i = 1; i < 32; ++i) {
        if (max_tls[i] > max_l) max_l = max_tls[i];
    }

    double sum_tls[32] = {};
    js_parallel_for(static_cast<int64_t>(n), 8192, [&](int64_t tid, int64_t beg, int64_t end) {
        double s = 0.0;
        for (int64_t i = beg; i < end; ++i) {
            const float e = std::exp(logits[i] - max_l);
            probs[i] = e;
            s += static_cast<double>(e);
        }
        sum_tls[tid] = s;
    });
    double sum = 0.0;
    for (int i = 0; i < 32; ++i) sum += sum_tls[i];
    const float inv = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;

    double ent_tls[32] = {};
    js_parallel_for(static_cast<int64_t>(n), 8192, [&](int64_t tid, int64_t beg, int64_t end) {
        double e = 0.0;
        for (int64_t i = beg; i < end; ++i) {
            const float p = probs[i] * inv;
            probs[i] = p;
            if (p > 1e-12f) {
                e -= static_cast<double>(p) * std::log(static_cast<double>(p));
            }
        }
        ent_tls[tid] = e;
    });
    double ent = 0.0;
    for (int i = 0; i < 32; ++i) ent += ent_tls[i];
    return static_cast<float>(ent);
}

// Fast parallel top-M extraction over large vocabs (avoids O(V) pair copy + single-threaded partial_sort).
static inline void js_topk_probs(
        const float * probs,
        int32_t       n,
        int32_t       top_m,
        std::vector<std::pair<float, int32_t>> & out_top) {
    out_top.clear();
    if (n <= 0 || top_m <= 0) {
        return;
    }
    const int32_t m = std::min<int32_t>(top_m, n);
    auto cmp = [](const std::pair<float, int32_t> & a, const std::pair<float, int32_t> & b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    };
    auto insert_top = [&](std::vector<std::pair<float, int32_t>> & buf, float val, int32_t idx) {
        if (static_cast<int32_t>(buf.size()) < m) {
            buf.emplace_back(val, idx);
            if (static_cast<int32_t>(buf.size()) == m) {
                std::sort(buf.begin(), buf.end(), cmp);
            }
            return;
        }
        const auto & last = buf.back();
        if (val < last.first || (val == last.first && idx >= last.second)) {
            return;
        }
        buf.back() = { val, idx };
        for (int32_t j = m - 1; j > 0 && cmp(buf[static_cast<size_t>(j)], buf[static_cast<size_t>(j - 1)]); --j) {
            std::swap(buf[static_cast<size_t>(j)], buf[static_cast<size_t>(j - 1)]);
        }
    };

    if (n < 8192) {
        out_top.reserve(static_cast<size_t>(m));
        for (int32_t i = 0; i < n; ++i) {
            insert_top(out_top, probs[i], i);
        }
        std::sort(out_top.begin(), out_top.end(), cmp);
        return;
    }

    std::vector<std::pair<float, int32_t>> local[32];
    js_parallel_for(static_cast<int64_t>(n), 8192, [&](int64_t tid, int64_t beg, int64_t end) {
        auto & buf = local[tid];
        buf.reserve(static_cast<size_t>(m));
        for (int64_t i = beg; i < end; ++i) {
            insert_top(buf, probs[i], static_cast<int32_t>(i));
        }
    });
    std::vector<std::pair<float, int32_t>> merged;
    merged.reserve(static_cast<size_t>(m) * 32u);
    for (int t = 0; t < 32; ++t) {
        merged.insert(merged.end(), local[t].begin(), local[t].end());
    }
    std::sort(merged.begin(), merged.end(), cmp);
    if (static_cast<int32_t>(merged.size()) > m) {
        merged.resize(static_cast<size_t>(m));
    }
    out_top = std::move(merged);
}

} // anonymous namespace

struct llama_jetspec_model {
    struct adam_param {
        std::vector<float> data;
        std::vector<float> m;
        std::vector<float> v;

        void init(size_t n, std::mt19937_64 & rng, float std_dev) {
            data.resize(n);
            m.assign(n, 0.0f);
            v.assign(n, 0.0f);
            if (std_dev <= 0.0f) {
                std::fill(data.begin(), data.end(), 0.0f);
                return;
            }
            std::normal_distribution<float> dist(0.0f, std_dev);
            for (size_t i = 0; i < n; ++i) {
                data[i] = dist(rng);
            }
        }

        void init_const(size_t n, float val) {
            data.assign(n, val);
            m.assign(n, 0.0f);
            v.assign(n, 0.0f);
        }

        void step_adamw(const std::vector<float> & grad, float lr, uint64_t step, float wd = 1e-4f) {
            const float b1 = 0.9f;
            const float b2 = 0.999f;
            const float eps = 1e-8f;
            const float bc1 = 1.0f - std::pow(b1, static_cast<float>(step));
            const float bc2 = 1.0f - std::pow(b2, static_cast<float>(step));
            const size_t n = std::min(data.size(), grad.size());
            js_parallel_for(static_cast<int64_t>(n), 65536, [&](int64_t, int64_t beg, int64_t end) {
                for (int64_t i = beg; i < end; ++i) {
                    float g = grad[static_cast<size_t>(i)];
                    if (!std::isfinite(g)) continue;
                    g = std::clamp(g, -5.0f, 5.0f);
                    m[static_cast<size_t>(i)] = b1 * m[static_cast<size_t>(i)] + (1.0f - b1) * g;
                    v[static_cast<size_t>(i)] = b2 * v[static_cast<size_t>(i)] + (1.0f - b2) * g * g;
                    const float mh = m[static_cast<size_t>(i)] / bc1;
                    const float vh = v[static_cast<size_t>(i)] / bc2;
                    data[static_cast<size_t>(i)] = data[static_cast<size_t>(i)] * (1.0f - lr * wd) - lr * mh / (std::sqrt(vh) + eps);
                }
            });
        }
    };

    llama_jetspec_config cfg{};
    uint64_t                  train_step_count = 0;

    // Weights:
    adam_param w_fuse;         // [d_draft, n_fusion_layers * d_tgt]
    adam_param fuse_norm;      // [d_draft]
    adam_param tok_embd;       // [n_vocab, d_draft]
    adam_param pos_embd;       // [block_size, d_draft]
    adam_param attn_q;         // [d_draft, d_draft]
    adam_param attn_k;         // [d_draft, d_draft]
    adam_param attn_v;         // [d_draft, d_draft]
    adam_param attn_o;         // [d_draft, d_draft]
    adam_param w_refine;       // [d_draft, d_draft]
    adam_param refine_gate;    // [d_draft]
    adam_param w_foresight;    // [d_draft, d_draft]
    adam_param out_norm;       // [d_draft]
    adam_param lm_head;        // [n_vocab, d_draft]
};

llama_jetspec_config llama_jetspec_config_default(void) {
    return llama_jetspec_config_preset("qwen4-35b-a3b");
}

llama_jetspec_config llama_jetspec_config_preset(const char * preset_name) {
    llama_jetspec_config cfg{};
    cfg.d_tgt            = 2048;
    cfg.n_fusion_layers  = 3;
    cfg.d_draft          = 1024;
    cfg.n_vocab          = 151936;
    cfg.block_size       = 8;
    cfg.n_refine_steps   = 2;
    cfg.branch_top_k     = 2;
    cfg.max_tree_nodes   = 16;
    cfg.foresight_alpha  = 0.35f;
    cfg.enable_foresight = true;
    std::snprintf(cfg.target_arch, sizeof(cfg.target_arch), "%s", "qwen4-35b-a3b");

    if (!preset_name || !preset_name[0]) {
        return cfg;
    }

    if (std::strcmp(preset_name, "qwen4-35b-a3b") == 0 || std::strcmp(preset_name, "qwen4") == 0) {
        return cfg;
    }
    if (std::strcmp(preset_name, "inkling-2-mini") == 0 || std::strcmp(preset_name, "inkling2") == 0) {
        cfg.d_tgt   = 2048;
        cfg.d_draft = 768;
        cfg.n_vocab = 131072;
        std::snprintf(cfg.target_arch, sizeof(cfg.target_arch), "%s", "inkling-2-mini");
        return cfg;
    }
    if (std::strcmp(preset_name, "nemochonk-95b") == 0 || std::strcmp(preset_name, "nemochonk") == 0) {
        cfg.d_tgt   = 5120;
        cfg.d_draft = 1536;
        cfg.n_vocab = 131072;
        std::snprintf(cfg.target_arch, sizeof(cfg.target_arch), "%s", "nemochonk-95b");
        return cfg;
    }
    if (std::strcmp(preset_name, "tiny-test") == 0) {
        cfg.d_tgt            = 32;
        cfg.n_fusion_layers  = 3;
        cfg.d_draft          = 32;
        cfg.n_vocab          = 64;
        cfg.block_size       = 6;
        cfg.n_refine_steps   = 2;
        cfg.branch_top_k     = 2;
        cfg.max_tree_nodes   = 12;
        cfg.foresight_alpha  = 0.35f;
        cfg.enable_foresight = true;
        std::snprintf(cfg.target_arch, sizeof(cfg.target_arch), "%s", "tiny-test");
        return cfg;
    }

    std::snprintf(cfg.target_arch, sizeof(cfg.target_arch), "%s", preset_name);
    return cfg;
}

bool llama_jetspec_build_tree_mask(
        int32_t         n_prefix,
        const int32_t * parents,
        int32_t         n_nodes,
        float         * out_mask_f32,
        uint8_t       * out_allowed_u8,
        int32_t       * out_depths) {
    if (n_prefix < 0 || !parents || n_nodes <= 0 || n_nodes > LLAMA_JETSPEC_MAX_TREE_NODES) {
        return false;
    }
    if (parents[0] != -1) {
        return false;
    }

    int32_t depths[LLAMA_JETSPEC_MAX_TREE_NODES];
    depths[0] = 0;
    for (int32_t u = 1; u < n_nodes; ++u) {
        const int32_t p = parents[u];
        if (p < 0 || p >= u) {
            return false; // Must be strict topological order (DAG/tree, zero cycles, zero future parent)
        }
        depths[u] = depths[p] + 1;
    }

    if (out_depths) {
        std::memcpy(out_depths, depths, static_cast<size_t>(n_nodes) * sizeof(int32_t));
    }

    const int32_t total_cols = n_prefix + n_nodes;
    const float neg_inf = -std::numeric_limits<float>::infinity();

    for (int32_t u = 0; u < n_nodes; ++u) {
        // Mark exact ancestor chain of u: {u, parents[u], parents[parents[u]], ..., 0}.
        uint8_t is_anc[LLAMA_JETSPEC_MAX_TREE_NODES] = {};
        int32_t cur = u;
        while (cur >= 0) {
            is_anc[cur] = 1u;
            cur = parents[cur];
        }

        const size_t row_off = static_cast<size_t>(u) * static_cast<size_t>(total_cols);
        for (int32_t c = 0; c < n_prefix; ++c) {
            if (out_mask_f32)   out_mask_f32[row_off + static_cast<size_t>(c)]   = 0.0f;
            if (out_allowed_u8) out_allowed_u8[row_off + static_cast<size_t>(c)] = 1u;
        }
        for (int32_t v = 0; v < n_nodes; ++v) {
            const bool allow = (is_anc[v] != 0u);
            if (out_mask_f32)   out_mask_f32[row_off + static_cast<size_t>(n_prefix + v)]   = allow ? 0.0f : neg_inf;
            if (out_allowed_u8) out_allowed_u8[row_off + static_cast<size_t>(n_prefix + v)] = allow ? 1u : 0u;
        }
    }

    return true;
}

struct llama_jetspec_model * llama_jetspec_create(
        const llama_jetspec_config * cfg,
        uint64_t                          seed) {
    llama_jetspec_config c = cfg ? *cfg : llama_jetspec_config_default();
    if (c.d_tgt <= 0 || c.n_fusion_layers <= 0 || c.d_draft <= 0 || c.n_vocab <= 1 ||
        c.block_size <= 0 || c.block_size > LLAMA_JETSPEC_MAX_BLOCK_SIZE) {
        return nullptr;
    }
    c.n_refine_steps = std::clamp<int32_t>(c.n_refine_steps, 0, 8);
    c.branch_top_k   = std::clamp<int32_t>(c.branch_top_k, 1, 8);
    c.max_tree_nodes = std::clamp<int32_t>(c.max_tree_nodes, 2, LLAMA_JETSPEC_MAX_TREE_NODES);
    c.foresight_alpha = std::clamp<float>(c.foresight_alpha, 0.0f, 1.0f);

    auto * m = new llama_jetspec_model();
    m->cfg = c;

    std::mt19937_64 rng(seed ? seed : 0x5A1A4E75ULL);
    const int32_t d_in = c.n_fusion_layers * c.d_tgt;
    const float sc_in  = 1.0f / std::sqrt(static_cast<float>(d_in));
    const float sc_dr  = 1.0f / std::sqrt(static_cast<float>(c.d_draft));

    m->w_fuse.init(static_cast<size_t>(c.d_draft) * static_cast<size_t>(d_in), rng, sc_in);
    m->fuse_norm.init_const(static_cast<size_t>(c.d_draft), 1.0f);
    m->tok_embd.init(static_cast<size_t>(c.n_vocab) * static_cast<size_t>(c.d_draft), rng, sc_dr);
    m->pos_embd.init(static_cast<size_t>(c.block_size) * static_cast<size_t>(c.d_draft), rng, sc_dr);
    m->attn_q.init(static_cast<size_t>(c.d_draft) * static_cast<size_t>(c.d_draft), rng, sc_dr);
    m->attn_k.init(static_cast<size_t>(c.d_draft) * static_cast<size_t>(c.d_draft), rng, sc_dr);
    m->attn_v.init(static_cast<size_t>(c.d_draft) * static_cast<size_t>(c.d_draft), rng, sc_dr);
    m->attn_o.init(static_cast<size_t>(c.d_draft) * static_cast<size_t>(c.d_draft), rng, sc_dr * 0.5f);
    m->w_refine.init(static_cast<size_t>(c.d_draft) * static_cast<size_t>(c.d_draft), rng, sc_dr * 0.5f);
    // Initialize refine_gate slightly positive (~0.5 after sigmoid) so refinement actively sharpens block logits.
    m->refine_gate.init_const(static_cast<size_t>(c.d_draft), 0.35f);
    m->w_foresight.init(static_cast<size_t>(c.d_draft) * static_cast<size_t>(c.d_draft), rng, sc_dr);
    m->out_norm.init_const(static_cast<size_t>(c.d_draft), 1.0f);
    m->lm_head.init(static_cast<size_t>(c.n_vocab) * static_cast<size_t>(c.d_draft), rng, sc_dr);

    return m;
}

void llama_jetspec_destroy(struct llama_jetspec_model * model) {
    delete model;
}

bool llama_jetspec_get_config(
        const struct llama_jetspec_model * model,
        llama_jetspec_config             * out_cfg) {
    if (!model || !out_cfg) {
        return false;
    }
    *out_cfg = model->cfg;
    return true;
}

bool llama_jetspec_fuse_target_hidden(
        const struct llama_jetspec_model * model,
        const float                           * target_layers_concat,
        float                                 * out_fused_d_draft) {
    if (!model || !target_layers_concat || !out_fused_d_draft) {
        return false;
    }
    const int32_t d_in = model->cfg.n_fusion_layers * model->cfg.d_tgt;
    const int32_t d    = model->cfg.d_draft;
    std::vector<float> tmp(static_cast<size_t>(d));
    js_matvec(model->w_fuse.data.data(), target_layers_concat, tmp.data(), d, d_in, false);
    js_rmsnorm(tmp.data(), model->fuse_norm.data.data(), out_fused_d_draft, d);
    return true;
}

bool llama_jetspec_draft_block(
        const struct llama_jetspec_model * model,
        llama_token                        id_last,
        const float                           * hidden_in,
        bool                                    is_prefused,
        const float                           * prev_foresight_opt,
        float                                 * out_logits_unrefined_opt,
        float                                 * out_logits_refined,
        float                                 * out_next_foresight_opt,
        float                                 * out_unrefined_entropy_opt,
        float                                 * out_refined_entropy_opt) {
    if (!model || !hidden_in || !out_logits_refined) {
        return false;
    }

    const auto & c = model->cfg;
    const int32_t K = c.block_size;
    const int32_t D = c.d_draft;
    const int32_t V = c.n_vocab;

    std::vector<float> g(static_cast<size_t>(D));
    if (is_prefused) {
        js_rmsnorm(hidden_in, model->fuse_norm.data.data(), g.data(), D);
    } else {
        llama_jetspec_fuse_target_hidden(model, hidden_in, g.data());
    }

    // Inter-block foresight handoff: blend previous block's foresight representation when enabled.
    if (c.enable_foresight && prev_foresight_opt && c.foresight_alpha > 0.0f) {
        const float a = c.foresight_alpha;
        for (int32_t j = 0; j < D; ++j) {
            g[static_cast<size_t>(j)] = (1.0f - a) * g[static_cast<size_t>(j)] + a * prev_foresight_opt[j];
        }
    }

    const int32_t anchor = (id_last >= 0 && id_last < V) ? id_last : 0;
    const float * anchor_e = model->tok_embd.data.data() + static_cast<size_t>(anchor) * static_cast<size_t>(D);

    // Parallel block hidden states H[K, D] initialized from fused target state + anchor embd + pos embd.
    std::vector<float> H(static_cast<size_t>(K) * static_cast<size_t>(D));
    for (int32_t i = 0; i < K; ++i) {
        const float * pe = model->pos_embd.data.data() + static_cast<size_t>(i) * static_cast<size_t>(D);
        float * hi = H.data() + static_cast<size_t>(i) * static_cast<size_t>(D);
        for (int32_t j = 0; j < D; ++j) {
            hi[j] = g[static_cast<size_t>(j)] + anchor_e[j] + pe[j];
        }
    }

    // Strict causal chain parents [0..K-1] for single-pass causal self-attention inside the block.
    int32_t chain_parents[LLAMA_JETSPEC_MAX_BLOCK_SIZE];
    for (int32_t i = 0; i < K; ++i) {
        chain_parents[i] = i - 1;
    }
    uint8_t causal_allow[LLAMA_JETSPEC_MAX_BLOCK_SIZE * LLAMA_JETSPEC_MAX_BLOCK_SIZE];
    llama_jetspec_build_tree_mask(0, chain_parents, K, nullptr, causal_allow, nullptr);

    // Single-pass causal self-attention across parallel block slots.
    std::vector<float> Q(static_cast<size_t>(K) * static_cast<size_t>(D));
    std::vector<float> Kmat(static_cast<size_t>(K) * static_cast<size_t>(D));
    std::vector<float> Vmat(static_cast<size_t>(K) * static_cast<size_t>(D));
    for (int32_t i = 0; i < K; ++i) {
        const float * hi = H.data() + static_cast<size_t>(i) * static_cast<size_t>(D);
        js_matvec(model->attn_q.data.data(), hi, Q.data()    + static_cast<size_t>(i) * static_cast<size_t>(D), D, D);
        js_matvec(model->attn_k.data.data(), hi, Kmat.data() + static_cast<size_t>(i) * static_cast<size_t>(D), D, D);
        js_matvec(model->attn_v.data.data(), hi, Vmat.data() + static_cast<size_t>(i) * static_cast<size_t>(D), D, D);
    }

    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(D));
    std::vector<float> ctx(static_cast<size_t>(D));
    std::vector<float> proj(static_cast<size_t>(D));
    for (int32_t i = 0; i < K; ++i) {
        float scores[LLAMA_JETSPEC_MAX_BLOCK_SIZE];
        float max_s = -std::numeric_limits<float>::infinity();
        const float * qi = Q.data() + static_cast<size_t>(i) * static_cast<size_t>(D);
        for (int32_t j = 0; j < K; ++j) {
            if (causal_allow[i * K + j] == 0u) {
                scores[j] = -std::numeric_limits<float>::infinity();
                continue;
            }
            const float * kj = Kmat.data() + static_cast<size_t>(j) * static_cast<size_t>(D);
            float dot = 0.0f;
            for (int32_t d = 0; d < D; ++d) {
                dot += qi[d] * kj[d];
            }
            scores[j] = dot * attn_scale;
            if (scores[j] > max_s) max_s = scores[j];
        }
        float sum_e = 0.0f;
        for (int32_t j = 0; j < K; ++j) {
            scores[j] = (causal_allow[i * K + j] != 0u) ? std::exp(scores[j] - max_s) : 0.0f;
            sum_e += scores[j];
        }
        std::fill(ctx.begin(), ctx.end(), 0.0f);
        const float inv_e = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
        for (int32_t j = 0; j < K; ++j) {
            if (scores[j] == 0.0f) continue;
            const float w = scores[j] * inv_e;
            const float * vj = Vmat.data() + static_cast<size_t>(j) * static_cast<size_t>(D);
            for (int32_t d = 0; d < D; ++d) {
                ctx[static_cast<size_t>(d)] += w * vj[d];
            }
        }
        js_matvec(model->attn_o.data.data(), ctx.data(), proj.data(), D, D);
        float * hi = H.data() + static_cast<size_t>(i) * static_cast<size_t>(D);
        for (int32_t d = 0; d < D; ++d) {
            hi[d] += proj[static_cast<size_t>(d)];
        }
    }

    // Compute initial (unrefined) block logits & entropy.
    std::vector<float> normed(static_cast<size_t>(D));
    std::vector<float> cur_logits(static_cast<size_t>(K) * static_cast<size_t>(V));
    std::vector<float> probs(static_cast<size_t>(V));

    float unref_ent_sum = 0.0f;
    for (int32_t i = 0; i < K; ++i) {
        js_rmsnorm(H.data() + static_cast<size_t>(i) * static_cast<size_t>(D),
                   model->out_norm.data.data(), normed.data(), D);
        float * li = cur_logits.data() + static_cast<size_t>(i) * static_cast<size_t>(V);
        js_matvec(model->lm_head.data.data(), normed.data(), li, V, D);
        unref_ent_sum += js_softmax_and_entropy(li, probs.data(), V);
    }
    const float unref_ent = unref_ent_sum / static_cast<float>(K);
    if (out_logits_unrefined_opt) {
        std::memcpy(out_logits_unrefined_opt, cur_logits.data(), cur_logits.size() * sizeof(float));
    }
    if (out_unrefined_entropy_opt) {
        *out_unrefined_entropy_opt = unref_ent;
    }

    // Intra-block self-refinement iterations:
    // Each pass extracts top-M probability-weighted soft embeddings from slot i-1's distribution,
    // projects via w_refine + refine_gate into slot i, and sharpens conditional block logits.
    const int32_t top_m = std::min<int32_t>(16, V);
    std::vector<std::pair<float, int32_t>> top_buf;
    std::vector<float> soft_embd(static_cast<size_t>(K) * static_cast<size_t>(D));
    std::vector<float> delta(static_cast<size_t>(D));
    std::vector<float> H_next(H.size());

    float ref_ent = unref_ent;
    for (int32_t r = 0; r < c.n_refine_steps; ++r) {
        // 1. Compute sparse top-M soft token embeddings per block slot.
        for (int32_t i = 0; i < K; ++i) {
            const float * li = cur_logits.data() + static_cast<size_t>(i) * static_cast<size_t>(V);
            js_softmax_and_entropy(li, probs.data(), V);
            js_topk_probs(probs.data(), V, top_m, top_buf);

            float * se = soft_embd.data() + static_cast<size_t>(i) * static_cast<size_t>(D);
            std::fill(se, se + D, 0.0f);
            float mass = 0.0f;
            for (int32_t m_idx = 0; m_idx < static_cast<int32_t>(top_buf.size()); ++m_idx) {
                mass += top_buf[static_cast<size_t>(m_idx)].first;
            }
            const float inv_mass = (mass > 1e-8f) ? (1.0f / mass) : 0.0f;
            for (int32_t m_idx = 0; m_idx < static_cast<int32_t>(top_buf.size()); ++m_idx) {
                const float w = top_buf[static_cast<size_t>(m_idx)].first * inv_mass;
                const int32_t tok = top_buf[static_cast<size_t>(m_idx)].second;
                const float * te = model->tok_embd.data.data() + static_cast<size_t>(tok) * static_cast<size_t>(D);
                for (int32_t d = 0; d < D; ++d) {
                    se[d] += w * te[d];
                }
            }
        }

        // 2. Causal gated refinement from ancestor slots (i-1 -> i) + self confidence sharpening.
        const float sharpen = 1.0f + 0.18f * static_cast<float>(r + 1);
        for (int32_t i = 0; i < K; ++i) {
            const float * src_e = (i == 0) ? anchor_e : (soft_embd.data() + static_cast<size_t>(i - 1) * static_cast<size_t>(D));
            js_matvec(model->w_refine.data.data(), src_e, delta.data(), D, D);
            const float * hi = H.data() + static_cast<size_t>(i) * static_cast<size_t>(D);
            float * hni = H_next.data() + static_cast<size_t>(i) * static_cast<size_t>(D);
            for (int32_t d = 0; d < D; ++d) {
                const float gate = js_sigmoid(model->refine_gate.data[static_cast<size_t>(d)]);
                hni[d] = hi[d] + gate * std::tanh(delta[static_cast<size_t>(d)]);
            }
        }
        H.swap(H_next);

        // 3. Recompute sharpened refined logits & track entropy reduction.
        float ent_sum = 0.0f;
        for (int32_t i = 0; i < K; ++i) {
            js_rmsnorm(H.data() + static_cast<size_t>(i) * static_cast<size_t>(D),
                       model->out_norm.data.data(), normed.data(), D);
            float * li = cur_logits.data() + static_cast<size_t>(i) * static_cast<size_t>(V);
            js_matvec(model->lm_head.data.data(), normed.data(), li, V, D);
            js_parallel_for(static_cast<int64_t>(V), 16384, [&](int64_t, int64_t beg, int64_t end) {
                for (int64_t v = beg; v < end; ++v) {
                    li[v] *= sharpen;
                }
            });
            ent_sum += js_softmax_and_entropy(li, probs.data(), V);
        }
        ref_ent = ent_sum / static_cast<float>(K);
    }

    std::memcpy(out_logits_refined, cur_logits.data(), cur_logits.size() * sizeof(float));
    if (out_refined_entropy_opt) {
        *out_refined_entropy_opt = ref_ent;
    }

    // Inter-block foresight hidden state prediction from last refined slot H[K-1] + fused g.
    if (out_next_foresight_opt) {
        const float * h_last = H.data() + static_cast<size_t>(K - 1) * static_cast<size_t>(D);
        js_matvec(model->w_foresight.data.data(), h_last, out_next_foresight_opt, D, D);
        for (int32_t d = 0; d < D; ++d) {
            out_next_foresight_opt[d] = std::tanh(out_next_foresight_opt[d]) + 0.25f * g[static_cast<size_t>(d)];
        }
    }

    return true;
}

bool llama_jetspec_draft_tree(
        const struct llama_jetspec_model * model,
        llama_token                        id_last,
        const float                           * hidden_in,
        bool                                    is_prefused,
        const float                           * prev_foresight_opt,
        int32_t                                 max_nodes,
        llama_jetspec_tree               * out_tree,
        float                                 * out_next_foresight_opt) {
    if (!model || !hidden_in || !out_tree) {
        return false;
    }
    const auto & c = model->cfg;
    const int32_t K = c.block_size;
    const int32_t V = c.n_vocab;
    const int32_t cap = std::clamp<int32_t>(
            max_nodes > 0 ? max_nodes : c.max_tree_nodes,
            2,
            LLAMA_JETSPEC_MAX_TREE_NODES);

    std::vector<float> logits_ref(static_cast<size_t>(K) * static_cast<size_t>(V));
    float unref_ent = 0.0f;
    float ref_ent   = 0.0f;

    if (!llama_jetspec_draft_block(
            model, id_last, hidden_in, is_prefused, prev_foresight_opt,
            nullptr, logits_ref.data(), out_next_foresight_opt, &unref_ent, &ref_ent)) {
        return false;
    }

    // Extract top-B candidates per block slot (1..K) using parallel top-k extraction.
    const int32_t top_b = std::clamp<int32_t>(c.branch_top_k, 1, std::min<int32_t>(4, V));
    std::vector<float> probs(static_cast<size_t>(V));
    std::vector<std::pair<float, int32_t>> cand;
    std::vector<std::vector<std::pair<int32_t, float>>> slot_top(static_cast<size_t>(K));

    for (int32_t s = 0; s < K; ++s) {
        js_softmax_and_entropy(logits_ref.data() + static_cast<size_t>(s) * static_cast<size_t>(V), probs.data(), V);
        js_topk_probs(probs.data(), V, top_b, cand);
        slot_top[static_cast<size_t>(s)].reserve(cand.size());
        for (size_t b = 0; b < cand.size(); ++b) {
            slot_top[static_cast<size_t>(s)].emplace_back(cand[b].second, cand[b].first);
        }
    }

    // Build best-first causal tree rooted at 0 (id_last) in strict topological order (parents[u] < u).
    std::memset(out_tree, 0, sizeof(*out_tree));
    out_tree->n_nodes           = 1;
    out_tree->tokens[0]         = id_last;
    out_tree->parents[0]        = -1;
    out_tree->depths[0]         = 0;
    out_tree->probs[0]          = 1.0f;
    out_tree->cum_probs[0]      = 1.0f;
    out_tree->unrefined_entropy = unref_ent;
    out_tree->refined_entropy   = ref_ent;
    out_tree->used_foresight    = (c.enable_foresight && prev_foresight_opt != nullptr);

    struct pq_item {
        float   cum_p;
        float   cond_p;
        int32_t parent;
        int32_t depth;
        int32_t tok;
        bool operator<(const pq_item & o) const { return cum_p < o.cum_p; }
    };

    std::priority_queue<pq_item> pq;
    for (const auto & kv : slot_top[0]) {
        pq.push(pq_item{ kv.second, kv.second, 0, 1, kv.first });
    }

    while (!pq.empty() && out_tree->n_nodes < cap) {
        const pq_item cur = pq.top();
        pq.pop();

        // Guard against duplicate sibling tokens under the same parent.
        bool dup = false;
        for (int32_t u = 1; u < out_tree->n_nodes; ++u) {
            if (out_tree->parents[u] == cur.parent && out_tree->tokens[u] == cur.tok) {
                dup = true;
                break;
            }
        }
        if (dup) {
            continue;
        }

        const int32_t nid = out_tree->n_nodes++;
        out_tree->tokens[nid]    = cur.tok;
        out_tree->parents[nid]   = cur.parent;
        out_tree->depths[nid]    = cur.depth;
        out_tree->probs[nid]     = cur.cond_p;
        out_tree->cum_probs[nid] = cur.cum_p;

        if (cur.depth < K) {
            // Expand children from next parallel slot (cur.depth); spine branches get full top_b,
            // secondary branches expand top-1 to concentrate budget on high-mass paths.
            const int32_t n_exp = (cur.cum_p >= 0.10f) ? top_b : 1;
            for (int32_t b = 0; b < n_exp && b < static_cast<int32_t>(slot_top[static_cast<size_t>(cur.depth)].size()); ++b) {
                const auto & ch = slot_top[static_cast<size_t>(cur.depth)][static_cast<size_t>(b)];
                pq.push(pq_item{ cur.cum_p * ch.second, ch.second, nid, cur.depth + 1, ch.first });
            }
        }
    }

    return out_tree->n_nodes >= 2;
}

int32_t llama_jetspec_verify_tree_lossless(
        const llama_jetspec_tree * tree,
        const float                   * target_logits_per_node,
        int32_t                         n_vocab,
        llama_token              * out_accepted_tokens,
        int32_t                       * out_accepted_nodes_opt,
        int32_t                         max_out) {
    if (!tree || !target_logits_per_node || !out_accepted_tokens ||
        tree->n_nodes <= 0 || tree->n_nodes > LLAMA_JETSPEC_MAX_TREE_NODES ||
        n_vocab <= 0 || max_out <= 0) {
        return 0;
    }

    int32_t cur_node = 0;
    int32_t n_emit   = 0;

    while (n_emit < max_out) {
        const float * row = target_logits_per_node + static_cast<size_t>(cur_node) * static_cast<size_t>(n_vocab);
        int32_t best_tok = 0;
        float   best_val = row[0];
        for (int32_t v = 1; v < n_vocab; ++v) {
            if (row[v] > best_val) {
                best_val = row[v];
                best_tok = v;
            }
        }

        out_accepted_tokens[n_emit] = best_tok;
        if (out_accepted_nodes_opt) {
            out_accepted_nodes_opt[n_emit] = cur_node;
        }
        ++n_emit;

        // Check if any direct child of `cur_node` in the draft tree matches `best_tok`.
        int32_t next_node = -1;
        for (int32_t u = cur_node + 1; u < tree->n_nodes; ++u) {
            if (tree->parents[u] == cur_node && tree->tokens[u] == best_tok) {
                next_node = u;
                break;
            }
        }
        if (next_node < 0) {
            break; // Bonus/correction token emitted - lossless termination!
        }
        cur_node = next_node;
    }

    return n_emit;
}

bool llama_jetspec_train_step(
        struct llama_jetspec_model  * model,
        llama_token                   id_last,
        const float                      * target_layers_concat,
        const int32_t                    * target_topk_ids,
        const float                      * target_topk_probs,
        int32_t                            top_k,
        const float                      * next_target_layers_concat_opt,
        float                              lr,
        float                              lambda_refine,
        float                              lambda_foresight,
        llama_jetspec_train_metrics * out_metrics) {
    if (!model || !target_layers_concat || !target_topk_ids || !target_topk_probs || top_k <= 0) {
        return false;
    }
    const auto & c = model->cfg;
    const int32_t K    = c.block_size;
    const int32_t D    = c.d_draft;
    const int32_t V    = c.n_vocab;
    const int32_t d_in = c.n_fusion_layers * c.d_tgt;

    std::vector<float> logits_unref(static_cast<size_t>(K) * static_cast<size_t>(V));
    std::vector<float> logits_ref(static_cast<size_t>(K) * static_cast<size_t>(V));
    std::vector<float> fore_pred(static_cast<size_t>(D), 0.0f);

    if (!llama_jetspec_draft_block(
            model, id_last, target_layers_concat, false, nullptr,
            logits_unref.data(), logits_ref.data(), fore_pred.data(), nullptr, nullptr)) {
        return false;
    }

    // Recompute fused g and per-slot normalized representations for exact gradient accumulation
    // on lm_head, pos_embd, w_fuse, refine_gate, and w_foresight.
    std::vector<float> g(static_cast<size_t>(D));
    llama_jetspec_fuse_target_hidden(model, target_layers_concat, g.data());

    const int32_t anchor = (id_last >= 0 && id_last < V) ? id_last : 0;
    const float * anchor_e = model->tok_embd.data.data() + static_cast<size_t>(anchor) * static_cast<size_t>(D);

    std::vector<float> grad_lm(model->lm_head.data.size(), 0.0f);
    std::vector<float> grad_pos(model->pos_embd.data.size(), 0.0f);
    std::vector<float> grad_fuse(model->w_fuse.data.size(), 0.0f);
    std::vector<float> grad_gate(model->refine_gate.data.size(), 0.0f);
    std::vector<float> grad_fore(model->w_foresight.data.size(), 0.0f);

    std::vector<float> p_unref(static_cast<size_t>(V));
    std::vector<float> p_ref(static_cast<size_t>(V));
    std::vector<float> d_h(static_cast<size_t>(D));
    std::vector<float> slot_h(static_cast<size_t>(D));
    std::vector<float> slot_norm(static_cast<size_t>(D));

    float kl_unref_sum = 0.0f;
    float kl_ref_sum   = 0.0f;
    int32_t top1_hits  = 0;

    const float inv_k = 1.0f / static_cast<float>(K);
    const float w_ref = std::max(0.0f, lambda_refine);

    for (int32_t s = 0; s < K; ++s) {
        const float * lu = logits_unref.data() + static_cast<size_t>(s) * static_cast<size_t>(V);
        const float * lr_row = logits_ref.data() + static_cast<size_t>(s) * static_cast<size_t>(V);
        js_softmax_and_entropy(lu, p_unref.data(), V);
        js_softmax_and_entropy(lr_row, p_ref.data(), V);

        const int32_t * tids  = target_topk_ids   + static_cast<size_t>(s) * static_cast<size_t>(top_k);
        const float   * tprbs = target_topk_probs + static_cast<size_t>(s) * static_cast<size_t>(top_k);

        int32_t tgt_best = tids[0];
        float   tgt_maxp = -1.0f;
        float   kl_u = 0.0f;
        float   kl_r = 0.0f;

        // Refined-logit top-K KL gradient: dL/dlogit_ref = (1 + w_ref) * (p_ref - p_target_topk) / K
        std::vector<float> d_logit(static_cast<size_t>(V));
        for (int32_t v = 0; v < V; ++v) {
            d_logit[static_cast<size_t>(v)] = (p_ref[static_cast<size_t>(v)] * (1.0f + w_ref)) * inv_k;
        }
        for (int32_t j = 0; j < top_k; ++j) {
            const int32_t vid = tids[j];
            const float   pt  = std::max(0.0f, tprbs[j]);
            if (vid < 0 || vid >= V || pt <= 0.0f) continue;
            if (pt > tgt_maxp) {
                tgt_maxp = pt;
                tgt_best = vid;
            }
            const float qu = std::max(1e-7f, p_unref[static_cast<size_t>(vid)]);
            const float qr = std::max(1e-7f, p_ref[static_cast<size_t>(vid)]);
            kl_u += pt * std::log(pt / qu);
            kl_r += pt * std::log(pt / qr);
            d_logit[static_cast<size_t>(vid)] -= pt * (1.0f + w_ref) * inv_k;
        }
        kl_unref_sum += std::max(0.0f, kl_u);
        kl_ref_sum   += std::max(0.0f, kl_r);

        int32_t pred_best = 0;
        for (int32_t v = 1; v < V; ++v) {
            if (lr_row[v] > lr_row[pred_best]) pred_best = v;
        }
        if (pred_best == tgt_best) {
            ++top1_hits;
        }

        const float * pe = model->pos_embd.data.data() + static_cast<size_t>(s) * static_cast<size_t>(D);
        for (int32_t d = 0; d < D; ++d) {
            slot_h[static_cast<size_t>(d)] = g[static_cast<size_t>(d)] + anchor_e[d] + pe[d];
        }
        js_rmsnorm(slot_h.data(), model->out_norm.data.data(), slot_norm.data(), D);

        std::fill(d_h.begin(), d_h.end(), 0.0f);
        std::vector<float> dh_tls[32];
        js_parallel_for(static_cast<int64_t>(V), 2048, [&](int64_t tid, int64_t beg, int64_t end) {
            auto & loc = dh_tls[tid];
            loc.assign(static_cast<size_t>(D), 0.0f);
            for (int64_t v = beg; v < end; ++v) {
                const float dl = d_logit[static_cast<size_t>(v)];
                if (std::fabs(dl) < 1e-9f) continue;
                float * gl = grad_lm.data() + static_cast<size_t>(v) * static_cast<size_t>(D);
                const float * wl = model->lm_head.data.data() + static_cast<size_t>(v) * static_cast<size_t>(D);
                for (int32_t d = 0; d < D; ++d) {
                    gl[d] += dl * slot_norm[static_cast<size_t>(d)];
                    loc[static_cast<size_t>(d)] += dl * wl[d];
                }
            }
        });
        for (int t = 0; t < 32; ++t) {
            if (!dh_tls[t].empty()) {
                for (int32_t d = 0; d < D; ++d) {
                    d_h[static_cast<size_t>(d)] += dh_tls[t][static_cast<size_t>(d)];
                }
            }
        }

        float * gp = grad_pos.data() + static_cast<size_t>(s) * static_cast<size_t>(D);
        for (int32_t d = 0; d < D; ++d) {
            gp[d] += d_h[static_cast<size_t>(d)];
            grad_gate[static_cast<size_t>(d)] += 0.1f * d_h[static_cast<size_t>(d)] * (kl_r - kl_u);
            float * gf = grad_fuse.data() + static_cast<size_t>(d) * static_cast<size_t>(d_in);
            const float dh_d = d_h[static_cast<size_t>(d)];
            for (int32_t c_in = 0; c_in < d_in; ++c_in) {
                gf[c_in] += dh_d * target_layers_concat[c_in] * inv_k;
            }
        }
    }

    // Inter-block foresight MSE loss against next block's fused target hidden state.
    float fore_mse = 0.0f;
    if (c.enable_foresight && next_target_layers_concat_opt && lambda_foresight > 0.0f) {
        std::vector<float> g_next(static_cast<size_t>(D));
        llama_jetspec_fuse_target_hidden(model, next_target_layers_concat_opt, g_next.data());
        const float * pe_last = model->pos_embd.data.data() + static_cast<size_t>(K - 1) * static_cast<size_t>(D);
        for (int32_t d = 0; d < D; ++d) {
            const float diff = fore_pred[static_cast<size_t>(d)] - g_next[static_cast<size_t>(d)];
            fore_mse += diff * diff;
            const float df = (2.0f * lambda_foresight / static_cast<float>(D)) * diff;
            float * gfr = grad_fore.data() + static_cast<size_t>(d) * static_cast<size_t>(D);
            for (int32_t j = 0; j < D; ++j) {
                const float h_j = g[static_cast<size_t>(j)] + anchor_e[j] + pe_last[j];
                gfr[j] += df * h_j;
            }
        }
        fore_mse /= static_cast<float>(D);
    }

    model->train_step_count += 1;
    const uint64_t step = model->train_step_count;
    model->lm_head.step_adamw(grad_lm, lr, step);
    model->pos_embd.step_adamw(grad_pos, lr, step);
    model->w_fuse.step_adamw(grad_fuse, lr, step);
    model->refine_gate.step_adamw(grad_gate, lr, step);
    if (c.enable_foresight && next_target_layers_concat_opt && lambda_foresight > 0.0f) {
        model->w_foresight.step_adamw(grad_fore, lr, step);
    }

    const float kl_u_mean = kl_unref_sum * inv_k;
    const float kl_r_mean = kl_ref_sum   * inv_k;

    if (out_metrics) {
        out_metrics->kl_loss_unrefined = kl_u_mean;
        out_metrics->kl_loss_refined   = kl_r_mean;
        out_metrics->refine_gain       = kl_u_mean - kl_r_mean;
        out_metrics->foresight_mse     = fore_mse;
        out_metrics->total_loss        = kl_r_mean + w_ref * kl_r_mean + lambda_foresight * fore_mse;
        out_metrics->top1_acc_refined  = static_cast<float>(top1_hits) * inv_k;
    }

    return true;
}

bool llama_jetspec_save_gguf(
        const struct llama_jetspec_model * model,
        const char                            * path) {
    if (!model || !path || !path[0]) {
        return false;
    }

    gguf_context * ctx_gguf = gguf_init_empty();
    if (!ctx_gguf) {
        return false;
    }

    const auto & c = model->cfg;
    gguf_set_val_str (ctx_gguf, "general.architecture",    "jetspec");
    gguf_set_val_str (ctx_gguf, "jetspec.target_arch",     c.target_arch);
    gguf_set_val_u32 (ctx_gguf, "jetspec.d_tgt",           static_cast<uint32_t>(c.d_tgt));
    gguf_set_val_u32 (ctx_gguf, "jetspec.n_fusion_layers", static_cast<uint32_t>(c.n_fusion_layers));
    gguf_set_val_u32 (ctx_gguf, "jetspec.d_draft",         static_cast<uint32_t>(c.d_draft));
    gguf_set_val_u32 (ctx_gguf, "jetspec.n_vocab",         static_cast<uint32_t>(c.n_vocab));
    gguf_set_val_u32 (ctx_gguf, "jetspec.block_size",      static_cast<uint32_t>(c.block_size));
    gguf_set_val_u32 (ctx_gguf, "jetspec.n_refine_steps",  static_cast<uint32_t>(c.n_refine_steps));
    gguf_set_val_u32 (ctx_gguf, "jetspec.branch_top_k",    static_cast<uint32_t>(c.branch_top_k));
    gguf_set_val_u32 (ctx_gguf, "jetspec.max_tree_nodes",  static_cast<uint32_t>(c.max_tree_nodes));
    gguf_set_val_f32 (ctx_gguf, "jetspec.foresight_alpha", c.foresight_alpha);
    gguf_set_val_bool(ctx_gguf, "jetspec.enable_foresight", c.enable_foresight);

    const size_t n_tensors = 13u;
    const size_t mem_sz = ggml_tensor_overhead() * (n_tensors + 4u);
    ggml_init_params gp{ mem_sz, nullptr, /*no_alloc=*/ true };
    ggml_context * ctx_meta = ggml_init(gp);
    if (!ctx_meta) {
        gguf_free(ctx_gguf);
        return false;
    }

    auto add_1d = [&](const char * name, const std::vector<float> & v, int64_t ne0) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx_meta, GGML_TYPE_F32, ne0);
        ggml_set_name(t, name);
        t->data = const_cast<float *>(v.data());
        gguf_add_tensor(ctx_gguf, t);
    };
    auto add_2d = [&](const char * name, const std::vector<float> & v, int64_t ne0, int64_t ne1) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx_meta, GGML_TYPE_F32, ne0, ne1);
        ggml_set_name(t, name);
        t->data = const_cast<float *>(v.data());
        gguf_add_tensor(ctx_gguf, t);
    };

    const int64_t d_in = static_cast<int64_t>(c.n_fusion_layers) * static_cast<int64_t>(c.d_tgt);
    add_2d("jetspec.fuse.weight",        model->w_fuse.data,      d_in,      c.d_draft);
    add_1d("jetspec.fuse_norm.weight",   model->fuse_norm.data,   c.d_draft);
    add_2d("jetspec.tok_embd.weight",    model->tok_embd.data,    c.d_draft, c.n_vocab);
    add_2d("jetspec.pos_embd.weight",    model->pos_embd.data,    c.d_draft, c.block_size);
    add_2d("jetspec.attn_q.weight",      model->attn_q.data,      c.d_draft, c.d_draft);
    add_2d("jetspec.attn_k.weight",      model->attn_k.data,      c.d_draft, c.d_draft);
    add_2d("jetspec.attn_v.weight",      model->attn_v.data,      c.d_draft, c.d_draft);
    add_2d("jetspec.attn_o.weight",      model->attn_o.data,      c.d_draft, c.d_draft);
    add_2d("jetspec.refine.weight",      model->w_refine.data,    c.d_draft, c.d_draft);
    add_1d("jetspec.refine_gate.weight", model->refine_gate.data, c.d_draft);
    add_2d("jetspec.foresight.weight",   model->w_foresight.data, c.d_draft, c.d_draft);
    add_1d("jetspec.out_norm.weight",    model->out_norm.data,    c.d_draft);
    add_2d("jetspec.lm_head.weight",     model->lm_head.data,     c.d_draft, c.n_vocab);

    const bool ok = gguf_write_to_file(ctx_gguf, path, /*only_meta=*/ false);
    ggml_free(ctx_meta);
    gguf_free(ctx_gguf);
    return ok;
}

struct llama_jetspec_model * llama_jetspec_load_gguf(const char * path) {
    if (!path || !path[0]) {
        return nullptr;
    }

    ggml_context * ctx_meta = nullptr;
    gguf_init_params gp{ /*no_alloc=*/ true, &ctx_meta };
    gguf_context * ctx_gguf = gguf_init_from_file(path, gp);
    if (!ctx_gguf || !ctx_meta) {
        if (ctx_gguf) gguf_free(ctx_gguf);
        if (ctx_meta) ggml_free(ctx_meta);
        return nullptr;
    }

    auto get_u32 = [&](const char * k, uint32_t def_v) -> uint32_t {
        const int64_t kid = gguf_find_key(ctx_gguf, k);
        return (kid >= 0) ? gguf_get_val_u32(ctx_gguf, kid) : def_v;
    };

    llama_jetspec_config cfg = llama_jetspec_config_default();
    cfg.d_tgt           = static_cast<int32_t>(get_u32("jetspec.d_tgt", 0u));
    cfg.n_fusion_layers = static_cast<int32_t>(get_u32("jetspec.n_fusion_layers", 3u));
    cfg.d_draft         = static_cast<int32_t>(get_u32("jetspec.d_draft", 0u));
    cfg.n_vocab         = static_cast<int32_t>(get_u32("jetspec.n_vocab", 0u));
    cfg.block_size      = static_cast<int32_t>(get_u32("jetspec.block_size", 8u));
    cfg.n_refine_steps  = static_cast<int32_t>(get_u32("jetspec.n_refine_steps", 2u));
    cfg.branch_top_k    = static_cast<int32_t>(get_u32("jetspec.branch_top_k", 2u));
    cfg.max_tree_nodes  = static_cast<int32_t>(get_u32("jetspec.max_tree_nodes", 16u));

    const int64_t fa_id = gguf_find_key(ctx_gguf, "jetspec.foresight_alpha");
    if (fa_id >= 0) cfg.foresight_alpha = gguf_get_val_f32(ctx_gguf, fa_id);
    const int64_t ef_id = gguf_find_key(ctx_gguf, "jetspec.enable_foresight");
    if (ef_id >= 0) cfg.enable_foresight = gguf_get_val_bool(ctx_gguf, ef_id);
    const int64_t ta_id = gguf_find_key(ctx_gguf, "jetspec.target_arch");
    if (ta_id >= 0) {
        const char * s = gguf_get_val_str(ctx_gguf, ta_id);
        if (s) std::snprintf(cfg.target_arch, sizeof(cfg.target_arch), "%s", s);
    }

    llama_jetspec_model * m = llama_jetspec_create(&cfg, 1u);
    if (!m) {
        gguf_free(ctx_gguf);
        ggml_free(ctx_meta);
        return nullptr;
    }

    std::ifstream fin(path, std::ios::binary);
    if (!fin) {
        llama_jetspec_destroy(m);
        gguf_free(ctx_gguf);
        ggml_free(ctx_meta);
        return nullptr;
    }

    const size_t data_off = gguf_get_data_offset(ctx_gguf);
    auto read_tensor = [&](const char * name, llama_jetspec_model::adam_param & dst, int64_t exp_ne0, int64_t exp_ne1) -> bool {
        const int64_t tid = gguf_find_tensor(ctx_gguf, name);
        if (tid < 0) return false;
        ggml_tensor * t = ggml_get_tensor(ctx_meta, name);
        if (!t || t->type != GGML_TYPE_F32) return false;
        if (t->ne[0] != exp_ne0 || t->ne[1] != exp_ne1 || t->ne[2] != 1 || t->ne[3] != 1) return false;
        const size_t nb = ggml_nbytes(t);
        if (nb != dst.data.size() * sizeof(float)) return false;
        const size_t off = data_off + gguf_get_tensor_offset(ctx_gguf, tid);
        fin.seekg(static_cast<std::streamoff>(off), std::ios::beg);
        fin.read(reinterpret_cast<char *>(dst.data.data()), static_cast<std::streamsize>(nb));
        return fin.good();
    };

    const int64_t d_in = static_cast<int64_t>(cfg.n_fusion_layers) * static_cast<int64_t>(cfg.d_tgt);
    const bool ok =
        read_tensor("jetspec.fuse.weight",        m->w_fuse,      d_in,        cfg.d_draft) &&
        read_tensor("jetspec.fuse_norm.weight",   m->fuse_norm,   cfg.d_draft, 1) &&
        read_tensor("jetspec.tok_embd.weight",    m->tok_embd,    cfg.d_draft, cfg.n_vocab) &&
        read_tensor("jetspec.pos_embd.weight",    m->pos_embd,    cfg.d_draft, cfg.block_size) &&
        read_tensor("jetspec.attn_q.weight",      m->attn_q,      cfg.d_draft, cfg.d_draft) &&
        read_tensor("jetspec.attn_k.weight",      m->attn_k,      cfg.d_draft, cfg.d_draft) &&
        read_tensor("jetspec.attn_v.weight",      m->attn_v,      cfg.d_draft, cfg.d_draft) &&
        read_tensor("jetspec.attn_o.weight",      m->attn_o,      cfg.d_draft, cfg.d_draft) &&
        read_tensor("jetspec.refine.weight",      m->w_refine,    cfg.d_draft, cfg.d_draft) &&
        read_tensor("jetspec.refine_gate.weight", m->refine_gate, cfg.d_draft, 1) &&
        read_tensor("jetspec.foresight.weight",   m->w_foresight, cfg.d_draft, cfg.d_draft) &&
        read_tensor("jetspec.out_norm.weight",    m->out_norm,    cfg.d_draft, 1) &&
        read_tensor("jetspec.lm_head.weight",     m->lm_head,     cfg.d_draft, cfg.n_vocab);

    gguf_free(ctx_gguf);
    ggml_free(ctx_meta);

    if (!ok) {
        llama_jetspec_destroy(m);
        return nullptr;
    }
    return m;
}
