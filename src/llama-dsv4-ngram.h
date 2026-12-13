#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

// Prompt-lookup / n-gram drafter (Task 16A): the weight-free fallback of DSpark speculative decoding for DeepSeek V4. Host only, no graph.
//
// It keeps the token history (prompt + everything committed). draft(k) looks for the LONGEST suffix of the history (n_max down to n_min tokens) that occurred
// earlier, takes the MOST RECENT earlier occurrence, and proposes the tokens that followed it (at most k, never past the end of the history). No match -> no draft
// (the caller verifies the anchor alone, a plain step). Any proposal is verified exactly by the main model, so a bad draft costs acceptance, never correctness.
class dsv4_ngram_draft {
public:
    explicit dsv4_ngram_draft(int n_min = 1, int n_max = 4) : n_min_(std::max(n_min, 1)), n_max_(std::max(n_max, std::max(n_min, 1))) {}

    void reset() { hist_.clear(); }
    void set_history(const std::vector<int32_t> & h) { hist_ = h; }
    void push(int32_t t) { hist_.push_back(t); }
    // the history was rolled back to its first n tokens (rejected drafts are never pushed; this is for callers that did push them)
    void truncate(size_t n) { if (n < hist_.size()) hist_.resize(n); }
    size_t size() const { return hist_.size(); }

    // up to k proposed tokens following the history; empty when no suffix of length >= n_min occurred before
    std::vector<int32_t> draft(int k) const {
        const int64_t L = (int64_t) hist_.size();
        for (int n = (int) std::min<int64_t>(n_max_, L - 1); n >= n_min_; --n) {
            // an earlier occurrence of hist[L-n, L) ending at e (exclusive, e <= L - 1 so at least one token follows it), the most recent one first
            for (int64_t e = L - 1; e >= n; --e) {
                bool same = true;
                for (int j = 0; j < n && same; ++j) {
                    same = hist_[e - n + j] == hist_[L - n + j];
                }
                if (!same) {
                    continue;
                }
                const int64_t take = std::min<int64_t>(k, L - e);
                return std::vector<int32_t>(hist_.begin() + e, hist_.begin() + e + take);
            }
        }
        return {};
    }

private:
    int n_min_, n_max_;
    std::vector<int32_t> hist_;
};
