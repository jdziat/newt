#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <unordered_map>
#include <vector>

// Suffix-decoding drafter: a host-side candidate source for DeepSeek V4 speculative decoding that sits beside DSpark.
//
// Like SuffixDecoding (arXiv 2411.04975) it matches the LONGEST suffix of the history (prompt + committed text + the anchor) against earlier text and proposes the continuation that the
// matching earlier contexts agree on, with a confidence that comes from the match length and from how many of the matching contexts agree. Unlike the prompt-lookup drafter
// (llama-dsv4-ngram.h: one occurrence, most recent first) it
//   * ranks matches by their verified length, not by recency,
//   * lets every context of the longest match order vote on each next token (a frequency vote), narrowing to the contexts that agreed so far (a descent of the suffix tree), and
//   * reports a calibrated P(token i accepted | tokens < i accepted) per proposed token, learned online from the verified outcomes (observe), so a policy can price the candidate.
//
// Index: for each match order n in kOrders a hash of the last n tokens -> the most recent kBucket continuation positions. A lookup walks the orders from the longest down, verifies
// every candidate by comparing tokens (a hash collision can never produce a candidate; the true match length is measured, up to max_match), and works on the first order that has one.
// This is the same information a suffix tree gives for the depths in kOrders, in O(orders) per push and O(kBucket * max_match) per draft (microseconds), with no allocation per token beyond the
// hash buckets (~48 bytes per order per token).
//
// The candidate is a LINEAR sequence (V4's compressor / indexer state has no tree verify). Any proposal is verified exactly by the main model: a bad candidate costs acceptance, never correctness.
struct dsv4_suffix_cand {
    std::vector<int32_t> tok;     // proposed tokens after the anchor
    std::vector<float>   p;       // calibrated P(tok[i] accepted | tok[0 .. i) accepted), one per proposed token
    std::vector<uint8_t> cls;     // the calibration cell of each token (for observe)
    int match_len = 0;            // verified length of the matched suffix (tokens), 0 when there is no candidate
    int n_ctx     = 0;            // matching contexts that were alive at the first token
    bool empty() const { return tok.empty(); }
};

class dsv4_suffix_draft {
public:
    static constexpr int kBucket = 8;
    static constexpr std::array<int, 4> kOrders = { 16, 8, 4, 2 };
    static constexpr int kLenBuckets = 6, kPosClasses = 4, kCells = kLenBuckets * kPosClasses * 2;

    // test_hash_bits > 0 keeps only that many bits of every index hash (tests: forces collisions; production: 0 = the full 64-bit hash)
    explicit dsv4_suffix_draft(int min_match = 2, int max_match = 64, int test_hash_bits = 0)
        : min_match_(std::max(min_match, 1)), max_match_(std::max(max_match, 2)), hash_bits_(test_hash_bits) {
        for (int i = 0; i < kCells; ++i) {
            a_[i] = prior(i) * kPriorStrength;
            b_[i] = (1.0f - prior(i)) * kPriorStrength;
        }
    }

    void reset() { hist_.clear(); for (auto & m : idx_) m.clear(); }
    void set_history(const std::vector<int32_t> & h) { reset(); hist_.reserve(h.size() + 64); for (int32_t t : h) push(t); }
    void push(int32_t t) {
        hist_.push_back(t);
        const int64_t L = (int64_t) hist_.size();
        for (size_t o = 0; o < kOrders.size(); ++o) {
            const int n = kOrders[o];
            if (n < min_match_ || n > L) continue;
            auto & b = idx_[o][key(L - n, n)];
            if (b.n == kBucket) {
                for (int i = 1; i < kBucket; ++i) b.pos[i - 1] = b.pos[i];
                b.n--;
            }
            b.pos[b.n++] = (uint32_t) L;
        }
    }
    // the history was rolled back to its first n tokens (rejected drafts are never pushed; this is for callers that did push them). O(history).
    void truncate(size_t n) {
        if (n >= hist_.size()) return;
        std::vector<int32_t> h(hist_.begin(), hist_.begin() + n);
        set_history(h);
    }
    size_t size() const { return hist_.size(); }

    // up to k_max tokens that follow the history; empty when no suffix of length >= min_match occurred before
    dsv4_suffix_cand draft(int k_max) const {
        dsv4_suffix_cand c;
        const int64_t L = (int64_t) hist_.size();
        if (k_max <= 0 || L < 2) return c;
        struct ctx { int64_t e; int ml; };
        std::vector<ctx> alive;
        for (size_t o = 0; o < kOrders.size() && alive.empty(); ++o) {
            const int n = kOrders[o];
            if (n < min_match_ || n > L - 1) continue;
            auto it = idx_[o].find(key(L - n, n));
            if (it == idx_[o].end()) continue;
            for (int i = it->second.n - 1; i >= 0; --i) {
                const int64_t e = it->second.pos[i];
                if (e >= L) continue;                                   // the context itself: it has no continuation
                int ml = 0;
                while (ml < max_match_ && e - 1 - ml >= 0 && hist_[(size_t) (e - 1 - ml)] == hist_[(size_t) (L - 1 - ml)]) ++ml;
                if (ml >= n) alive.push_back({ e, ml });                // a hash collision verifies shorter than the order
            }
        }
        if (alive.empty()) return c;
        int best = 0;
        for (const auto & a : alive) best = std::max(best, a.ml);
        c.match_len = best;
        c.n_ctx = (int) alive.size();
        std::vector<ctx> cur = alive;
        for (int i = 0; i < k_max && !cur.empty(); ++i) {
            // weighted vote of the contexts that agreed so far on the next token (weight = verified match length: longer contexts are better evidence)
            int32_t win = 0;
            double wsum = 0, wwin = 0;
            for (size_t x = 0; x < cur.size(); ++x) {
                if (cur[x].e + i >= L) continue;
                const int32_t t = hist_[(size_t) (cur[x].e + i)];
                double w = 0;
                for (size_t y = 0; y < cur.size(); ++y) {
                    if (cur[y].e + i < L && hist_[(size_t) (cur[y].e + i)] == t) w += cur[y].ml;
                }
                wsum += cur[x].ml;
                if (w > wwin || (w == wwin && t == win)) { wwin = w; win = t; }
            }
            if (wsum <= 0) break;
            const bool unanimous = wwin >= wsum;
            const int cell = cell_of(best, i, unanimous);
            c.tok.push_back(win);
            c.p.push_back((float) (a_[cell] / (a_[cell] + b_[cell])));
            c.cls.push_back((uint8_t) cell);
            std::vector<ctx> nxt;
            for (const auto & x : cur) {
                if (x.e + i < L && hist_[(size_t) (x.e + i)] == win) nxt.push_back(x);
            }
            cur.swap(nxt);
        }
        return c;
    }

    // the verified outcome of a candidate that was sent for verification as proposed: n_acc leading tokens were accepted, the next one (if any was proposed) was rejected
    void observe(const dsv4_suffix_cand & c, int n_acc, int n_sent) {
        const int n = std::min<int>(n_sent, (int) c.cls.size());
        for (int i = 0; i < n && i <= n_acc; ++i) {
            const int cell = c.cls[(size_t) i];
            if (i < n_acc) a_[cell] += 1.0f; else b_[cell] += 1.0f;
        }
    }
    // calibrated probability of a cell (tests / diagnostics)
    float cell_p(int cell) const { return a_[cell] / (a_[cell] + b_[cell]); }

    // default calibration cells: (match-length bucket, position class, unanimous); see kPrior
    static float prior(int cell) { return kPrior[cell]; }
    static int cell_of(int match_len, int i, bool unanimous) {
        const int lb = match_len < 3 ? 0 : match_len < 5 ? 1 : match_len < 9 ? 2 : match_len < 16 ? 3 : match_len < 32 ? 4 : 5;
        const int pc = std::min(i, kPosClasses - 1);
        return (lb * kPosClasses + pc) * 2 + (unanimous ? 1 : 0);
    }

private:
    struct bucket { uint32_t pos[kBucket]; int n = 0; };
    static constexpr float kPriorStrength = 6.0f;
    // fitted offline (tests/deepseek4/dsv4_hybrid_replay.cpp --cal): the real V4 16D greedy traces (generated text only) and a human-text proxy corpus; per length bucket the cells are
    // position class 0..3 x {contexts disagree, unanimous}. Disagreeing cells are rare and poor (0.1-0.3); unanimous ones climb with the match length (0.3 at length 2 .. 0.99 at 32+).
    static constexpr float kPrior[kCells] = {
        0.20f, 0.30f,  0.25f, 0.50f,  0.25f, 0.60f,  0.20f, 0.75f,      // < 3
        0.30f, 0.60f,  0.30f, 0.65f,  0.25f, 0.68f,  0.25f, 0.85f,      // 3-4
        0.25f, 0.78f,  0.20f, 0.80f,  0.25f, 0.82f,  0.25f, 0.93f,      // 5-8
        0.25f, 0.90f,  0.30f, 0.93f,  0.25f, 0.93f,  0.20f, 0.94f,      // 9-15
        0.10f, 0.93f,  0.10f, 0.94f,  0.10f, 0.96f,  0.10f, 0.96f,      // 16-31
        0.50f, 0.98f,  0.50f, 0.99f,  0.50f, 0.99f,  0.50f, 0.99f,      // >= 32
    };

    uint64_t key(int64_t from, int n) const {
        uint64_t h = 1469598103934665603ull ^ (uint64_t) n;
        for (int j = 0; j < n; ++j) {
            h ^= (uint64_t) (uint32_t) hist_[(size_t) (from + j)] + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
            h *= 1099511628211ull;
        }
        return hash_bits_ > 0 && hash_bits_ < 64 ? h & ((1ull << hash_bits_) - 1) : h;
    }

    int min_match_, max_match_, hash_bits_;
    std::vector<int32_t> hist_;
    std::array<std::unordered_map<uint64_t, bucket>, kOrders.size()> idx_;
    float a_[kCells], b_[kCells];
};
