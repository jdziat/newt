#pragma once

#include <string>
#include <vector>

// Aggregate OCR evaluation metrics across a batch of samples
struct ocr_metrics {
    float cer;       // Character Error Rate (0.0 = perfect)
    float wer;       // Word Error Rate (0.0 = perfect)
    int   n_samples; // number of samples evaluated
};

// Levenshtein edit distance between two strings (character-level).
// Uses O(min(m,n)) space with a single-row DP approach.
int edit_distance(const std::string & a, const std::string & b);

// Character Error Rate: edit_distance(pred, gt) / gt.size()
// Returns 0.0 if both strings are empty.
// Returns 1.0 if ground_truth is empty but prediction is non-empty.
float compute_cer(const std::string & prediction, const std::string & ground_truth);

// Word Error Rate: word_edit_distance(pred_words, gt_words) / gt_words.size()
// Words are split on whitespace. Same empty-string handling as compute_cer.
float compute_wer(const std::string & prediction, const std::string & ground_truth);

// Aggregate CER and WER across multiple prediction/ground-truth pairs.
// Vectors must have equal length; returns zeroed metrics if empty or mismatched.
ocr_metrics compute_ocr_metrics(
    const std::vector<std::string> & predictions,
    const std::vector<std::string> & ground_truths);
