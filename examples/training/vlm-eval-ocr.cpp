#include "vlm-eval-ocr.h"

#include <algorithm>
#include <sstream>

// Levenshtein edit distance using O(min(m,n)) space.
//
// We keep a single row of the DP table and update it left-to-right.
// To save space we ensure |a| >= |b| so the row length is min(m,n)+1.
int edit_distance(const std::string & a, const std::string & b) {
    // Make sure the shorter string determines the row length
    if (a.size() < b.size()) {
        return edit_distance(b, a);
    }

    const int m = (int)a.size();
    const int n = (int)b.size();

    // row[j] = edit distance between a[0..i-1] and b[0..j-1]
    std::vector<int> row(n + 1);
    for (int j = 0; j <= n; j++) {
        row[j] = j;
    }

    for (int i = 1; i <= m; i++) {
        int prev = row[0]; // row[j-1] from the previous iteration (diagonal)
        row[0] = i;

        for (int j = 1; j <= n; j++) {
            int diag = prev;
            prev = row[j]; // save before overwrite (becomes diagonal for next j)

            if (a[i - 1] == b[j - 1]) {
                row[j] = diag;
            } else {
                row[j] = 1 + std::min({diag,   // substitution
                                        prev,   // deletion  (row[j] before overwrite)
                                        row[j - 1]}); // insertion
            }
        }
    }

    return row[n];
}

// Split a string on whitespace, returning a vector of non-empty words.
static std::vector<std::string> split_words(const std::string & text) {
    std::vector<std::string> words;
    std::istringstream stream(text);
    std::string word;
    while (stream >> word) {
        words.push_back(word);
    }
    return words;
}

// Levenshtein edit distance on word sequences (same DP, comparing strings).
static int word_edit_distance(const std::vector<std::string> & a,
                              const std::vector<std::string> & b) {
    if (a.size() < b.size()) {
        return word_edit_distance(b, a);
    }

    const int m = (int)a.size();
    const int n = (int)b.size();

    std::vector<int> row(n + 1);
    for (int j = 0; j <= n; j++) {
        row[j] = j;
    }

    for (int i = 1; i <= m; i++) {
        int prev = row[0];
        row[0] = i;

        for (int j = 1; j <= n; j++) {
            int diag = prev;
            prev = row[j];

            if (a[i - 1] == b[j - 1]) {
                row[j] = diag;
            } else {
                row[j] = 1 + std::min({diag, prev, row[j - 1]});
            }
        }
    }

    return row[n];
}

float compute_cer(const std::string & prediction, const std::string & ground_truth) {
    if (ground_truth.empty()) {
        return prediction.empty() ? 0.0f : 1.0f;
    }
    return (float)edit_distance(prediction, ground_truth) / (float)ground_truth.size();
}

float compute_wer(const std::string & prediction, const std::string & ground_truth) {
    const auto gt_words   = split_words(ground_truth);
    const auto pred_words = split_words(prediction);

    if (gt_words.empty()) {
        return pred_words.empty() ? 0.0f : 1.0f;
    }
    return (float)word_edit_distance(pred_words, gt_words) / (float)gt_words.size();
}

ocr_metrics compute_ocr_metrics(
        const std::vector<std::string> & predictions,
        const std::vector<std::string> & ground_truths) {
    ocr_metrics result = {0.0f, 0.0f, 0};

    if (predictions.size() != ground_truths.size() || predictions.empty()) {
        return result;
    }

    const int n = (int)predictions.size();
    float cer_sum = 0.0f;
    float wer_sum = 0.0f;

    for (int i = 0; i < n; i++) {
        cer_sum += compute_cer(predictions[i], ground_truths[i]);
        wer_sum += compute_wer(predictions[i], ground_truths[i]);
    }

    result.cer       = cer_sum / (float)n;
    result.wer       = wer_sum / (float)n;
    result.n_samples = n;

    return result;
}
