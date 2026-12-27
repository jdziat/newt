#pragma once

#include "llama.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

// Universal calibrated Suffix-Tree drafter for speculative decoding.
//
// Matches the longest prior suffix of (prompt + committed tokens + anchor [+ optional neural draft tail])
// across multi-order hash buckets (orders 32, 16, 8, 4, 2), ranks matches by verified suffix length
// (up to 128 tokens), frequency-votes across all matching contexts, and tracks online Beta-calibrated
// conditional acceptance probabilities P(tok[i] accepted | tok[0..i) accepted).
//
// Designed both for standalone `--spec-type suffix` and calibrated hybrid cascades such as
// `--spec-type suffix,draft-dflash2` (preempting the neural drafter when suffix's expected tok/ms wins,
// and optionally extending a neural draft's tail when it lands inside a repeated prompt/history span).

struct common_suffix_cand {
    std::vector<llama_token> tok;
    std::vector<float>       p;         // calibrated P(tok[i] accepted | tok[0..i) accepted)
    std::vector<uint8_t>     cls;       // calibration cell index for observe()
    int                      match_len = 0;
    int                      n_ctx     = 0;
    bool                     empty() const { return tok.empty(); }
};

class common_suffix_draft {
public:
    static constexpr int kBucket = 16;
    static constexpr std::array<int, 5> kOrders = { 32, 16, 8, 4, 2 };
    static constexpr int kLenBuckets = 6;
    static constexpr int kPosClasses = 4;
    static constexpr int kCells      = kLenBuckets * kPosClasses * 2;

    explicit common_suffix_draft(int min_match = 2, int max_match = 128)
        : min_match_(std::max(min_match, 1))
        , max_match_(std::max(max_match, 2)) {
        reset_priors();
    }

    void reset_priors() {
        for (int i = 0; i < kCells; ++i) {
            a_[i] = kPrior[i] * kPriorStrength;
            b_[i] = (1.0f - kPrior[i]) * kPriorStrength;
        }
    }

    void reset_history() {
        hist_.clear();
        for (auto & m : idx_) {
            m.clear();
        }
    }

    void reset() {
        reset_history();
        reset_priors();
    }

    void set_min_match(int min_match) {
        min_match_ = std::max(min_match, 1);
    }

    size_t size() const { return hist_.size(); }

    void push(llama_token t) {
        hist_.push_back(t);
        const int64_t L = (int64_t) hist_.size();
        for (size_t o = 0; o < kOrders.size(); ++o) {
            const int n = kOrders[o];
            if (n < min_match_ || n > L) {
                continue;
            }
            auto & b = idx_[o][key_slice(hist_.data() + (L - n), n)];
            if (b.n == kBucket) {
                for (int i = 1; i < kBucket; ++i) {
                    b.pos[i - 1] = b.pos[i];
                }
                b.n--;
            }
            b.pos[b.n++] = (uint32_t) L;
        }
    }

    // Incrementally sync internal history to `prompt` in O(delta) on normal generation steps.
    void sync(const std::vector<llama_token> & prompt) {
        const size_t n_old = hist_.size();
        const size_t n_new = prompt.size();

        bool prefix_ok = (n_new >= n_old);
        if (prefix_ok && n_old > 0) {
            // Fast check of endpoints + last few tokens (catches context shifts & rollbacks in O(1))
            if (hist_[0] != prompt[0] || hist_[n_old - 1] != prompt[n_old - 1]) {
                prefix_ok = false;
            } else {
                const size_t check_back = std::min<size_t>(n_old, 8);
                for (size_t k = 1; k < check_back; ++k) {
                    if (hist_[n_old - 1 - k] != prompt[n_old - 1 - k]) {
                        prefix_ok = false;
                        break;
                    }
                }
            }
        }

        if (!prefix_ok) {
            reset_history();
            hist_.reserve(n_new + 64);
            for (llama_token t : prompt) {
                push(t);
            }
            return;
        }

        if (n_new > n_old) {
            if (hist_.capacity() < n_new + 64) {
                hist_.reserve(n_new + 256);
            }
            for (size_t i = n_old; i < n_new; ++i) {
                push(prompt[i]);
            }
        }
    }

    // Query up to `k_max` continuation tokens for the virtual sequence `hist_ + ext[0..n_ext)`
    // WITHOUT mutating `hist_`.
    common_suffix_cand draft_after(const llama_token * ext, size_t n_ext, int k_max) const {
        common_suffix_cand c;
        const int64_t H = (int64_t) hist_.size();
        const int64_t L = H + (int64_t) n_ext;
        if (k_max <= 0 || L < 2 || H < 2) {
            return c;
        }

        auto at = [&](int64_t idx) -> llama_token {
            return idx < H ? hist_[(size_t) idx] : ext[(size_t) (idx - H)];
        };

        auto key_at_end = [&](int n) -> uint64_t {
            uint64_t h = 1469598103934665603ull ^ (uint64_t) n;
            const int64_t from = L - n;
            for (int j = 0; j < n; ++j) {
                h ^= (uint64_t) (uint32_t) at(from + j) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
                h *= 1099511628211ull;
            }
            return h;
        };

        struct ctx {
            int64_t e;   // continuation start index in hist_ (0 < e < H)
            int     ml;  // verified match length
        };

        std::vector<ctx> alive;
        alive.reserve(kBucket);

        for (size_t o = 0; o < kOrders.size() && alive.empty(); ++o) {
            const int n = kOrders[o];
            if (n < min_match_ || n > L - 1) {
                continue;
            }
            const auto it = idx_[o].find(key_at_end(n));
            if (it == idx_[o].end()) {
                continue;
            }
            for (int i = it->second.n - 1; i >= 0; --i) {
                const int64_t e = (int64_t) it->second.pos[i];
                if (e >= H) {
                    continue; // no continuation in hist_ yet
                }
                int ml = 0;
                while (ml < max_match_ && e - 1 - ml >= 0 && L - 1 - ml >= 0 &&
                       hist_[(size_t) (e - 1 - ml)] == at(L - 1 - ml)) {
                    ++ml;
                }
                if (ml >= n) {
                    alive.push_back({ e, ml });
                }
            }
        }

        if (alive.empty()) {
            return c;
        }

        int best = 0;
        for (const auto & a : alive) {
            best = std::max(best, a.ml);
        }
        c.match_len = best;
        c.n_ctx     = (int) alive.size();

        std::vector<ctx> cur = std::move(alive);
        std::vector<ctx> nxt;
        nxt.reserve(cur.size());

        c.tok.reserve((size_t) k_max);
        c.p.reserve((size_t) k_max);
        c.cls.reserve((size_t) k_max);

        for (int i = 0; i < k_max && !cur.empty(); ++i) {
            llama_token win  = 0;
            double      wsum = 0.0;
            double      wwin = 0.0;

            for (size_t x = 0; x < cur.size(); ++x) {
                if (cur[x].e + i >= H) {
                    continue;
                }
                const llama_token t = hist_[(size_t) (cur[x].e + i)];
                double w = 0.0;
                for (size_t y = 0; y < cur.size(); ++y) {
                    if (cur[y].e + i < H && hist_[(size_t) (cur[y].e + i)] == t) {
                        w += (double) cur[y].ml;
                    }
                }
                wsum += (double) cur[x].ml;
                if (w > wwin || (w == wwin && t == win)) {
                    wwin = w;
                    win  = t;
                }
            }

            if (wsum <= 0.0) {
                break;
            }

            const bool unanimous = wwin >= wsum;
            const int  cell      = cell_of(best, i, unanimous);
            c.tok.push_back(win);
            c.p.push_back(a_[cell] / (a_[cell] + b_[cell]));
            c.cls.push_back((uint8_t) cell);

            nxt.clear();
            for (const auto & x : cur) {
                if (x.e + i < H && hist_[(size_t) (x.e + i)] == win) {
                    nxt.push_back(x);
                }
            }
            cur.swap(nxt);
        }

        return c;
    }

    void observe(const common_suffix_cand & c, int n_acc, int n_sent) {
        const int n = std::min<int>(n_sent, (int) c.cls.size());
        for (int i = 0; i < n && i <= n_acc; ++i) {
            const int cell = c.cls[(size_t) i];
            if (i < n_acc) {
                a_[cell] += 1.0f;
            } else {
                b_[cell] += 1.0f;
            }
        }
    }

    static double verify_ms_of(const std::vector<double> & v, int rows) {
        if (v.empty() || rows < 1) {
            return 1.0;
        }
        if ((size_t) rows <= v.size()) {
            return v[(size_t) rows - 1];
        }
        const double step = v.size() >= 2 ? std::max(v.back() - v[v.size() - 2], 0.1) : 1.5;
        return v.back() + (double) (rows - (int) v.size()) * step;
    }

    // Optimal prefix length k in [0, p.size()] maximizing expected committed tokens / ms.
    static int best_len(const std::vector<float> & p, const std::vector<double> & v, double draft_ms, double * out_rate) {
        int    best      = 0;
        double best_rate = 1.0 / verify_ms_of(v, 1);
        double surv      = 1.0;
        double gain      = 1.0;

        for (size_t k = 1; k <= p.size(); ++k) {
            surv *= std::clamp<double>((double) p[k - 1], 0.0, 1.0);
            gain += surv;
            const double r = gain / (draft_ms + verify_ms_of(v, (int) k + 1));
            if (r > best_rate * (1.0 + 1e-12)) {
                best_rate = r;
                best      = (int) k;
            }
        }

        if (out_rate) {
            *out_rate = best_rate;
        }
        return best;
    }

    static int cell_of(int match_len, int i, bool unanimous) {
        const int lb = match_len < 3 ? 0 : match_len < 5 ? 1 : match_len < 9 ? 2 : match_len < 16 ? 3 : match_len < 32 ? 4 : 5;
        const int pc = std::min(i, kPosClasses - 1);
        return (lb * kPosClasses + pc) * 2 + (unanimous ? 1 : 0);
    }

private:
    struct bucket {
        uint32_t pos[kBucket];
        int      n = 0;
    };

    static constexpr float kPriorStrength = 6.0f;
    static constexpr float kPrior[kCells] = {
        0.20f, 0.30f,  0.25f, 0.50f,  0.25f, 0.60f,  0.20f, 0.75f, // match_len < 3
        0.30f, 0.62f,  0.30f, 0.68f,  0.25f, 0.72f,  0.25f, 0.85f, // 3-4
        0.25f, 0.80f,  0.20f, 0.84f,  0.25f, 0.86f,  0.25f, 0.93f, // 5-8
        0.25f, 0.91f,  0.30f, 0.94f,  0.25f, 0.95f,  0.20f, 0.96f, // 9-15
        0.10f, 0.94f,  0.10f, 0.96f,  0.10f, 0.97f,  0.10f, 0.97f, // 16-31
        0.50f, 0.98f,  0.50f, 0.99f,  0.50f, 0.99f,  0.50f, 0.99f, // >= 32
    };

    static uint64_t key_slice(const llama_token * ptr, int n) {
        uint64_t h = 1469598103934665603ull ^ (uint64_t) n;
        for (int j = 0; j < n; ++j) {
            h ^= (uint64_t) (uint32_t) ptr[j] + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
            h *= 1099511628211ull;
        }
        return h;
    }

    int                                                           min_match_;
    int                                                           max_match_;
    std::vector<llama_token>                                      hist_;
    std::array<std::unordered_map<uint64_t, bucket>, kOrders.size()> idx_;
    float                                                         a_[kCells];
    float                                                         b_[kCells];
};

// Compact (< 2 MiB) Token Recycling adjacency table + Training-Free Online Test-Time Speculation (TTS)
// logit-bias cache (arXiv:2408.08696 + arXiv:2605.09329).
//
// - Records target-verified bigrams (u -> v) and trigrams ((w, u) -> v) in O(1) per token.
// - Maintains bounded online TTS transition logit biases delta_b(u -> v) updated whenever the
//   target model accepts v or rejects DFlash2's top-1 child of u.
// - Provides zero-cost candidate continuations for DDTree grafting and score biases for the
//   DFlash2 selector lattice.
class common_token_recycle_tts {
public:
    static constexpr uint32_t kTableBits  = 15; // 32,768 slots (~1.5 MiB total)
    static constexpr uint32_t kTableMask  = (1u << kTableBits) - 1u;
    static constexpr int      kMaxCand    = 4;

    struct entry {
        uint64_t    key   = 0;
        llama_token tok[kMaxCand] = { -1, -1, -1, -1 };
        uint16_t    cnt[kMaxCand] = { 0, 0, 0, 0 };
        float       bias[kMaxCand] = { 0.0f, 0.0f, 0.0f, 0.0f };
    };

    common_token_recycle_tts() : table_(1u << kTableBits) {}

    void reset() {
        for (auto & e : table_) {
            e = entry{};
        }
    }

    static uint64_t make_key1(llama_token u) {
        return (uint64_t) (uint32_t) u | (1ull << 62);
    }

    static uint64_t make_key2(llama_token w, llama_token u) {
        return ((uint64_t) (uint32_t) w << 32) | (uint64_t) (uint32_t) u | (1ull << 63);
    }

    static uint32_t slot_of(uint64_t key) {
        uint64_t h = key ^ (key >> 33);
        h *= 0xff51afd7ed558ccdull;
        h ^= h >> 33;
        return (uint32_t) h & kTableMask;
    }

    void observe_transition(llama_token u, llama_token v, float tts_delta = 0.0f) {
        if (u < 0 || v < 0) return;
        update_slot(make_key1(u), v, tts_delta, /*count_hit=*/true);
    }

    void observe_trigram(llama_token w, llama_token u, llama_token v) {
        if (w < 0 || u < 0 || v < 0) return;
        update_slot(make_key2(w, u), v, 0.0f, /*count_hit=*/true);
    }

    void penalize_rejection(llama_token u, llama_token v_rej, float penalty = -0.35f) {
        if (u < 0 || v_rej < 0) return;
        update_slot(make_key1(u), v_rej, penalty, /*count_hit=*/false);
    }

    float get_tts_bias(llama_token u, llama_token v) const {
        if (u < 0 || v < 0) return 0.0f;
        const uint64_t k = make_key1(u);
        const entry & e = table_[slot_of(k)];
        if (e.key != k) return 0.0f;
        for (int i = 0; i < kMaxCand; ++i) {
            if (e.tok[i] == v) return e.bias[i];
        }
        return 0.0f;
    }

    // Query top recycled continuations for context (w, u), preferring trigram hits over bigram hits.
    int query(llama_token w, llama_token u, llama_token * out_tok, float * out_prob, int max_out) const {
        int n = 0;
        if (w >= 0 && u >= 0 && n < max_out) {
            n += query_key(make_key2(w, u), out_tok + n, out_prob + n, max_out - n, 0.85f);
        }
        if (u >= 0 && n < max_out) {
            llama_token tmp_t[kMaxCand];
            float       tmp_p[kMaxCand];
            const int m = query_key(make_key1(u), tmp_t, tmp_p, kMaxCand, 0.65f);
            for (int i = 0; i < m && n < max_out; ++i) {
                bool dup = false;
                for (int j = 0; j < n; ++j) {
                    if (out_tok[j] == tmp_t[i]) { dup = true; break; }
                }
                if (!dup) {
                    out_tok[n]  = tmp_t[i];
                    out_prob[n] = tmp_p[i];
                    n++;
                }
            }
        }
        return n;
    }

private:
    void update_slot(uint64_t k, llama_token v, float tts_delta, bool count_hit) {
        entry & e = table_[slot_of(k)];
        if (e.key != k) {
            if (!count_hit) return;
            e = entry{};
            e.key    = k;
            e.tok[0] = v;
            e.cnt[0] = 1;
            e.bias[0] = std::clamp(tts_delta, -2.5f, 3.0f);
            return;
        }
        int free_i = -1;
        int min_i  = 0;
        for (int i = 0; i < kMaxCand; ++i) {
            if (e.tok[i] == v) {
                if (count_hit && e.cnt[i] < 60000) e.cnt[i]++;
                e.bias[i] = std::clamp(e.bias[i] + tts_delta, -2.5f, 3.0f);
                return;
            }
            if (e.tok[i] < 0 && free_i < 0) free_i = i;
            if (e.cnt[i] < e.cnt[min_i]) min_i = i;
        }
        if (!count_hit) return;
        const int dst = (free_i >= 0) ? free_i : min_i;
        e.tok[dst]  = v;
        e.cnt[dst]  = 1;
        e.bias[dst] = std::clamp(tts_delta, -2.5f, 3.0f);
    }

    int query_key(uint64_t k, llama_token * out_tok, float * out_prob, int max_out, float max_conf) const {
        const entry & e = table_[slot_of(k)];
        if (e.key != k) return 0;
        uint32_t tot = 0;
        for (int i = 0; i < kMaxCand; ++i) {
            if (e.tok[i] >= 0) tot += e.cnt[i];
        }
        if (tot < 2) return 0; // require >= 2 observations before grafting
        int order[kMaxCand] = { 0, 1, 2, 3 };
        std::sort(order, order + kMaxCand, [&](int a, int b) { return e.cnt[a] > e.cnt[b]; });
        int n = 0;
        for (int j = 0; j < kMaxCand && n < max_out; ++j) {
            const int i = order[j];
            if (e.tok[i] < 0 || e.cnt[i] == 0) break;
            const float p = max_conf * ((float) e.cnt[i] / (float) (tot + 1u));
            if (p < 0.08f) break;
            out_tok[n]  = e.tok[i];
            out_prob[n] = p;
            n++;
        }
        return n;
    }

    std::vector<entry> table_;
};
