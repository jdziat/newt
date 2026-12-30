#include "llama-suffix-tree.h"
#include "llama-cls-v2.h"
#include "llama-ecospec.h"
#ifdef TEST_WITH_SERVER
#    include "server-task.h"
#    include "server-common.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                         \
    do {                                                                         \
        if (cond) {                                                              \
            ++g_pass;                                                            \
        } else {                                                                 \
            ++g_fail;                                                            \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
        }                                                                        \
    } while (0)

// 1. Sub-10 us median lookup latency on a 32K token corpus + bounded memory eviction
static void test_32k_lookup_latency_and_eviction() {
    std::printf("--- [1] 32K corpus lookup latency (< 10 us median) & bounded eviction ---\n");

    llama_suffix_config cfg = llama_suffix_config_default();
    cfg.max_tokens_prompt        = 32768u;
    cfg.max_tokens_history       = 1024u; // small cap to exercise ring-buffer eviction

    llama_suffix_tree * tree = llama_suffix_tree_create(&cfg);
    CHECK(tree != nullptr, "suffix tree created");

    // Generate a realistic 32K token code-like corpus with recurring functions and idioms
    constexpr size_t kCorpusSize = 32768;
    std::mt19937 rng(42);
    std::vector<int32_t> corpus;
    corpus.reserve(kCorpusSize);

    // Create 64 recurring 32-token patterns interleaved with unique identifiers
    std::vector<std::vector<int32_t>> patterns(64);
    for (size_t p = 0; p < patterns.size(); ++p) {
        patterns[p].resize(32);
        for (size_t j = 0; j < 32; ++j) {
            patterns[p][j] = 1000 + static_cast<int32_t>(p * 64 + j);
        }
    }

    int32_t unique_tok = 20000;
    while (corpus.size() < kCorpusSize) {
        if ((corpus.size() & 63u) == 0u) {
            const auto & pat = patterns[rng() % patterns.size()];
            for (int32_t t : pat) {
                if (corpus.size() < kCorpusSize) {
                    corpus.push_back(t);
                }
            }
        } else {
            corpus.push_back(unique_tok++);
        }
    }

    const auto t_idx0 = std::chrono::steady_clock::now();
    llama_suffix_tree_append(tree, LLAMA_SUFFIX_SRC_PROMPT, corpus.data(), corpus.size());
    const auto t_idx1 = std::chrono::steady_clock::now();
    const double index_ms = std::chrono::duration<double, std::milli>(t_idx1 - t_idx0).count();

    const llama_suffix_stats st_after = llama_suffix_tree_get_stats(tree);
    CHECK(st_after.tokens_indexed_prompt == kCorpusSize, "all 32K prompt tokens indexed");

    // Prepare 1000 diverse lookup queries (mix of hits and misses)
    constexpr size_t kQueries = 1000;
    std::vector<std::vector<int32_t>> queries(kQueries);
    for (size_t q = 0; q < kQueries; ++q) {
        if ((q % 5) != 0) {
            const size_t pos = 16 + (rng() % (kCorpusSize - 64));
            queries[q].assign(corpus.begin() + static_cast<std::ptrdiff_t>(pos - 12),
                              corpus.begin() + static_cast<std::ptrdiff_t>(pos));
        } else {
            queries[q].resize(12);
            for (size_t j = 0; j < 12; ++j) {
                queries[q][j] = 900000 + static_cast<int32_t>(q * 16 + j);
            }
        }
    }

    // Warmup
    llama_suffix_match match{};
    for (size_t q = 0; q < 64; ++q) {
        llama_suffix_tree_lookup(tree, queries[q].data(), queries[q].size(), 32, &match);
    }

    std::vector<double> lat_us;
    lat_us.reserve(kQueries);
    size_t hit_cnt = 0;
    for (size_t q = 0; q < kQueries; ++q) {
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = llama_suffix_tree_lookup(tree, queries[q].data(), queries[q].size(), 32, &match);
        const auto t1 = std::chrono::steady_clock::now();
        lat_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        if (ok) {
            ++hit_cnt;
        }
    }

    std::sort(lat_us.begin(), lat_us.end());
    const double median_us = lat_us[lat_us.size() / 2];
    const double p95_us    = lat_us[(lat_us.size() * 95) / 100];
    std::printf("  32K index=%.2f ms, lookups=%zu (hits=%zu), median=%.3f us, p95=%.3f us\n",
                index_ms, kQueries, hit_cnt, median_us, p95_us);
    CHECK(hit_cnt >= 700, "expected >= 700 hits on corpus queries");
    CHECK(median_us < 10.0, "median lookup latency on 32K corpus must be < 10 us");

    // Verify bounded ring-buffer eviction on HISTORY (capacity=1024, append 2500 tokens)
    std::vector<int32_t> hist(2500);
    for (size_t i = 0; i < hist.size(); ++i) {
        hist[i] = 500000 + static_cast<int32_t>(i);
    }
    llama_suffix_tree_append(tree, LLAMA_SUFFIX_SRC_HISTORY, hist.data(), hist.size());
    const llama_suffix_stats st_evict = llama_suffix_tree_get_stats(tree);
    CHECK(st_evict.tokens_indexed_history == 1024u, "history ring buffer bounded to 1024 tokens");
    CHECK(st_evict.tokens_evicted == 2500u - 1024u, "exact evicted token count tracked");

    // Old evicted history tokens must NOT match; recent live history tokens MUST match
    const int32_t old_q[4] = { 500010, 500011, 500012, 500013 };
    const int32_t new_q[4] = { 502400, 502401, 502402, 502403 };
    CHECK(!llama_suffix_tree_lookup(tree, old_q, 4, 8, &match), "evicted history span does not match");
    CHECK(llama_suffix_tree_lookup(tree, new_q, 4, 8, &match) &&
          match.source == LLAMA_SUFFIX_SRC_HISTORY &&
          match.draft_tokens[0] == 502404,
          "live history span matches accurately after eviction");

    llama_suffix_tree_destroy(tree);
}

// 2. Multi-source priority: PREDICTION > REPO_CLS (Hybrid-CLS-v2) > PROMPT > HISTORY
static void test_multisource_priority_and_cls_ingest() {
    std::printf("--- [2] Multi-source priority (prediction > repo_cls > prompt > history) & CLS-v2 ingest ---\n");

    llama_suffix_tree * tree = llama_suffix_tree_create(nullptr);
    CHECK(tree != nullptr, "tree created");

    // Identical 4-token anchor [10, 20, 30, 40] followed by distinct continuations in each tier
    const int32_t hist_seq[]   = { 10, 20, 30, 40, 101, 102, 103, 104 };
    const int32_t prompt_seq[] = { 10, 20, 30, 40, 201, 202, 203, 204 };
    const int32_t cls_seq[]    = { 10, 20, 30, 40, 301, 302, 303, 304 };
    const int32_t pred_seq[]   = { 10, 20, 30, 40, 401, 402, 403, 404 };
    const int32_t anchor[]     = { 10, 20, 30, 40 };

    llama_suffix_match m{};

    // Tier 1: HISTORY only
    llama_suffix_tree_append(tree, LLAMA_SUFFIX_SRC_HISTORY, hist_seq, 8);
    CHECK(llama_suffix_tree_lookup(tree, anchor, 4, 4, &m), "history lookup hit");
    CHECK(m.source == LLAMA_SUFFIX_SRC_HISTORY && m.draft_tokens[0] == 101, "history wins when alone");

    // Tier 2: PROMPT beats HISTORY
    llama_suffix_tree_append(tree, LLAMA_SUFFIX_SRC_PROMPT, prompt_seq, 8);
    CHECK(llama_suffix_tree_lookup(tree, anchor, 4, 4, &m), "prompt lookup hit");
    CHECK(m.source == LLAMA_SUFFIX_SRC_PROMPT && m.draft_tokens[0] == 201, "prompt beats history");

    // Tier 3: Hybrid-CLS-v2 REPO_CLS beats PROMPT (ingested directly from llama_cls_context_manager!)
    const std::string tmp_dir = (std::filesystem::temp_directory_path() / "llama_test_suffix_cls").string();
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);

    llama_hkv_l4_config l4_cfg{};
    l4_cfg.l4_dir               = tmp_dir;
    l4_cfg.l2_vram_budget_bytes = 256 * 1024;
    l4_cfg.l3_host_budget_bytes = 256 * 1024;
    llama_cls_context_manager cls_mgr(l4_cfg);

    llama_cls_file_span fspan{};
    fspan.path   = "src/engine.cpp";
    fspan.tokens = std::vector<int32_t>(cls_seq, cls_seq + 8);
    llama_cls_context_info cls_info{};
    std::string err;
    const bool reg_ok = cls_mgr.register_gpu_context(
            { fspan }, fspan.tokens, { 1, 2, 3, 4 }, 64, false, false, false, 1.0, cls_info, err);
    CHECK(reg_ok && !cls_info.context_id.empty(), "CLS-v2 context registered");

    const size_t ingested = llama_suffix_tree_ingest_cls_context(tree, cls_mgr, cls_info.context_id);
    CHECK(ingested == 8u, "CLS-v2 repo file token span ingested into suffix tree");
    CHECK(llama_suffix_tree_lookup(tree, anchor, 4, 4, &m), "repo_cls lookup hit");
    CHECK(m.source == LLAMA_SUFFIX_SRC_REPO_CLS && m.draft_tokens[0] == 301, "repo_cls beats prompt & history");

    // Tier 4: OpenAI PREDICTION (FastApply) beats REPO_CLS, PROMPT, and HISTORY
    llama_suffix_tree_append(tree, LLAMA_SUFFIX_SRC_PREDICTION, pred_seq, 8);
    CHECK(llama_suffix_tree_has_prediction(tree), "prediction tier marked active");
    CHECK(llama_suffix_tree_lookup(tree, anchor, 4, 4, &m), "prediction lookup hit");
    CHECK(m.source == LLAMA_SUFFIX_SRC_PREDICTION && m.draft_tokens[0] == 401,
          "prediction beats repo_cls, prompt, and history");
    CHECK(m.confidence >= 0.85f, "prediction match has high calibrated confidence");

    // Clearing prediction falls back cleanly to REPO_CLS
    llama_suffix_tree_clear_source(tree, LLAMA_SUFFIX_SRC_PREDICTION);
    CHECK(!llama_suffix_tree_has_prediction(tree), "prediction tier cleared");
    CHECK(llama_suffix_tree_lookup(tree, anchor, 4, 4, &m), "fallback lookup hit");
    CHECK(m.source == LLAMA_SUFFIX_SRC_REPO_CLS && m.draft_tokens[0] == 301,
          "clearing prediction falls back to repo_cls");

    std::filesystem::remove_all(tmp_dir, ec);
    llama_suffix_tree_destroy(tree);
}

// 3. FastApply edit matching + strictly lossless speculative verification simulation
static void test_fastapply_lossless_verification() {
    std::printf("--- [3] FastApply edit matching + lossless speculative verification simulation ---\n");

    // Original file (prediction): 512 unique tokens (e.g., a 512-token source file)
    constexpr int32_t kFileLen = 512;
    std::vector<int32_t> predicted_file(kFileLen);
    for (int32_t i = 0; i < kFileLen; ++i) {
        predicted_file[static_cast<size_t>(i)] = 3000 + i;
    }

    // Target model output (true edit): identical to predicted_file EXCEPT two edited hunks:
    //  - hunk 1 at [140..150): replaced with 8 new tokens [9000..9007]
    //  - hunk 2 at [350..360): deleted 10 tokens and inserted 5 new tokens [9100..9104]
    std::vector<int32_t> target_truth;
    target_truth.insert(target_truth.end(), predicted_file.begin(), predicted_file.begin() + 140);
    for (int32_t j = 0; j < 8; ++j) {
        target_truth.push_back(9000 + j);
    }
    target_truth.insert(target_truth.end(), predicted_file.begin() + 150, predicted_file.begin() + 350);
    for (int32_t j = 0; j < 5; ++j) {
        target_truth.push_back(9100 + j);
    }
    target_truth.insert(target_truth.end(), predicted_file.begin() + 360, predicted_file.end());

    llama_suffix_tree * tree = llama_suffix_tree_create(nullptr);
    llama_suffix_tree_append(tree, LLAMA_SUFFIX_SRC_PREDICTION, predicted_file.data(), predicted_file.size());

    // Simulate lossless speculative verification loop (verify window up to 64 tokens per forward pass)
    std::vector<int32_t> generated;
    generated.reserve(target_truth.size());

    // First token from prompt-eval forward pass
    generated.push_back(target_truth[0]);

    int32_t forward_passes             = 1;
    int32_t accepted_prediction_tokens = 0;
    int32_t rejected_prediction_tokens = 0;

    while (generated.size() < target_truth.size()) {
        llama_suffix_match m{};
        const size_t tail_len = std::min<size_t>(generated.size(), 32u);
        const bool has_draft  = llama_suffix_tree_lookup(
                tree, generated.data() + (generated.size() - tail_len), tail_len, 64, &m);

        ++forward_passes;

        if (has_draft && m.source == LLAMA_SUFFIX_SRC_PREDICTION && m.n_draft > 0) {
            const int32_t n_draft = m.n_draft;
            int32_t n_acc = 0;
            for (int32_t i = 0; i < n_draft && generated.size() < target_truth.size(); ++i) {
                const int32_t true_tok = target_truth[generated.size()];
                if (m.draft_tokens[i] == true_tok) {
                    generated.push_back(true_tok);
                    ++n_acc;
                } else {
                    // Strictly lossless: reject remaining draft tokens and commit exact target token
                    generated.push_back(true_tok);
                    break;
                }
            }
            // Bonus token if all draft tokens matched
            if (n_acc == n_draft && generated.size() < target_truth.size()) {
                generated.push_back(target_truth[generated.size()]);
            }
            accepted_prediction_tokens += n_acc;
            rejected_prediction_tokens += (n_draft - n_acc);
            llama_suffix_tree_observe(tree, &m, n_acc);
        } else {
            // Standard 1-token target step (e.g. inside edited hunk)
            generated.push_back(target_truth[generated.size()]);
        }
    }

    const double tok_per_pass = static_cast<double>(generated.size()) / static_cast<double>(forward_passes);
    std::printf("  FastApply simulation: %zu tokens in %d forward passes (%.1f tok/pass), "
                "accepted_pred=%d, rejected_pred=%d\n",
                generated.size(), forward_passes, tok_per_pass,
                accepted_prediction_tokens, rejected_prediction_tokens);

    CHECK(generated == target_truth, "FastApply lossless verification output must match target truth bit-for-bit");
    CHECK(tok_per_pass >= 15.0, "FastApply wide-window verification must achieve >= 15 tokens per forward pass");
    CHECK(accepted_prediction_tokens >= 450, "most unchanged file tokens accepted from prediction");
    CHECK(rejected_prediction_tokens > 0, "divergences at edit hunks tracked in rejected_prediction_tokens");

    llama_suffix_tree_destroy(tree);
}

// 3b. Realistic code-file edit with repeated snippets, adaptive window ramp/shrink,
//     cursor alignment across bonus tokens, and Hybrid DeltaNet checkpoint-rollback simulation (can_seq_rm == false)
static void test_fastapply_deltanet_rollback_and_adaptive_cursor() {
    std::printf("--- [3b] FastApply realistic edit cursor alignment, adaptive window & DeltaNet checkpoint rollback ---\n");

    // Build a realistic ~700-token code file (comparable to EDIT_ORIGINAL_FILE) with REPEATED
    // method boilerplate (e.g. `with self._lock:`, `self._remove(node)`, `self._add_front(node)`)
    // at 3 different offsets so naive suffix lookup could jump backward without cursor proximity.
    std::vector<int32_t> predicted_file;
    predicted_file.reserve(720);

    const std::vector<int32_t> shared_snippet = { 700, 701, 702, 703, 704, 705 }; // repeated 3 times
    int32_t uniq = 4000;
    for (int block = 0; block < 4; ++block) {
        for (int i = 0; i < 165; ++i) {
            predicted_file.push_back(uniq++);
        }
        if (block < 3) {
            predicted_file.insert(predicted_file.end(), shared_snippet.begin(), shared_snippet.end());
            // Unique continuation immediately after each occurrence of shared_snippet
            for (int j = 0; j < 4; ++j) {
                predicted_file.push_back(8000 + block * 100 + j);
            }
        }
    }

    // Target edit:
    //  - Prefixed with 3 markdown fence tokens (e.g. ```python\n) before file starts
    //  - Edit hunk 1: inserts 8 new tokens inside block 1 (before occurrence #2 of shared_snippet)
    //  - Edit hunk 2: modifies 6 tokens inside block 2
    std::vector<int32_t> target_truth = { 9901, 9902, 9903 };
    target_truth.insert(target_truth.end(), predicted_file.begin(), predicted_file.begin() + 260);
    for (int j = 0; j < 8; ++j) {
        target_truth.push_back(9500 + j);
    }
    target_truth.insert(target_truth.end(), predicted_file.begin() + 260, predicted_file.begin() + 500);
    for (int j = 0; j < 6; ++j) {
        target_truth.push_back(9600 + j);
    }
    target_truth.insert(target_truth.end(), predicted_file.begin() + 506, predicted_file.end());

    llama_suffix_tree * tree = llama_suffix_tree_create(nullptr);
    llama_suffix_tree_append(tree, LLAMA_SUFFIX_SRC_PREDICTION, predicted_file.data(), predicted_file.size());

    // Simulate Hybrid DeltaNet context where `can_seq_rm == false` -> uses checkpoint save/restore + replay
    struct fake_deltanet_kv {
        std::vector<int32_t> committed;
        std::vector<int32_t> ckpt;
        int32_t              ckpt_saves    = 0;
        int32_t              ckpt_restores = 0;
    } kv;

    // Seed first token (after prompt eval)
    kv.committed.push_back(target_truth[0]);

    int32_t max_window_seen   = 0;
    int32_t min_window_after_div = 1000;
    int32_t total_drafted     = 0;
    int32_t total_accepted    = 0;
    int32_t forward_passes    = 1;
    const int32_t kMaxSafe    = 32;

    while (kv.committed.size() < target_truth.size()) {
        llama_suffix_match m{};
        const size_t tail_len = std::min<size_t>(kv.committed.size(), 64u);
        const bool has_draft  = llama_suffix_tree_lookup(
                tree, kv.committed.data() + (kv.committed.size() - tail_len), tail_len, kMaxSafe, &m);

        if (has_draft && m.source == LLAMA_SUFFIX_SRC_PREDICTION && m.n_draft > 0) {
            // Save DeltaNet checkpoint before speculative verify pass
            kv.ckpt = kv.committed;
            ++kv.ckpt_saves;
            ++forward_passes;

            const int32_t n_draft = m.n_draft;
            max_window_seen = std::max(max_window_seen, n_draft);
            total_drafted += n_draft;

            std::vector<int32_t> accepted;
            int32_t n_acc = 0;
            for (int32_t i = 0; i < n_draft && kv.committed.size() + accepted.size() < target_truth.size(); ++i) {
                const int32_t true_tok = target_truth[kv.committed.size() + accepted.size()];
                if (m.draft_tokens[i] == true_tok) {
                    accepted.push_back(true_tok);
                    ++n_acc;
                } else {
                    accepted.push_back(true_tok); // exact target correction token
                    break;
                }
            }
            if (n_acc == n_draft && kv.committed.size() + accepted.size() < target_truth.size()) {
                // Full accept bonus token
                accepted.push_back(target_truth[kv.committed.size() + accepted.size()]);
            }

            total_accepted += n_acc;
            llama_suffix_tree_observe(tree, &m, n_acc);

            if (n_acc < n_draft) {
                // Partial rejection on DeltaNet (`can_seq_rm == false`): restore checkpoint + replay accepted tokens!
                min_window_after_div = std::min(min_window_after_div, llama_suffix_tree_pred_window(tree));
                kv.committed = kv.ckpt;
                ++kv.ckpt_restores;
                ++forward_passes; // replay pass
            }
            kv.committed.insert(kv.committed.end(), accepted.begin(), accepted.end());
        } else {
            ++forward_passes;
            kv.committed.push_back(target_truth[kv.committed.size()]);
        }
    }

    const double accept_rate  = total_drafted > 0 ? (100.0 * total_accepted / total_drafted) : 0.0;
    const double tok_per_pass = static_cast<double>(kv.committed.size()) / static_cast<double>(forward_passes);
    std::printf("  DeltaNet FastApply: %zu tok in %d passes (%.1f tok/pass), accept=%d/%d (%.1f%%), "
                "max_win=%d, post_div_win=%d, ckpt_saves=%d, ckpt_restores=%d\n",
                kv.committed.size(), forward_passes, tok_per_pass,
                total_accepted, total_drafted, accept_rate,
                max_window_seen, min_window_after_div, kv.ckpt_saves, kv.ckpt_restores);

    CHECK(kv.committed == target_truth, "DeltaNet checkpoint-rollback output matches target truth bit-for-bit");
    CHECK(accept_rate >= 90.0, "adaptive cursor-aligned prediction achieves >= 90% acceptance rate");
    CHECK(max_window_seen >= 24 && max_window_seen <= kMaxSafe,
          "adaptive prediction window ramps smoothly up to [24..32]");
    CHECK(min_window_after_div <= 4, "adaptive prediction window shrinks immediately to <= 4 on edit divergence");
    CHECK(kv.ckpt_restores >= 2 && kv.ckpt_restores <= 8,
          "DeltaNet checkpoint rollback cleanly recovers across both edit hunks without thrashing");

    llama_suffix_tree_destroy(tree);
}

// 3c. Realistic 600-token file edit wrapped in ```python\n ... \n``` with 2 localized edits:
//     verifies >= 35 tok/pass average, >= 95% acceptance, max_win >= 64, and exact lossless output!
static void test_fastapply_600tok_fenced_edit_128win() {
    std::printf("--- [3c] FastApply 600-token fenced edit (```python\\n...\\n```): >= 35 tok/pass, >= 95%% accept, max_win >= 64 ---\n");

    const std::vector<int32_t> fence_open  = { 101, 102, 103 }; // ```python\n
    const std::vector<int32_t> fence_close = { 104, 105 };      // \n```

    // 600-token source file (prediction.content -- unfenced, just like OpenAI FastApply)
    constexpr int32_t kFileLen = 600;
    std::vector<int32_t> predicted_file(kFileLen);
    for (int32_t i = 0; i < kFileLen; ++i) {
        predicted_file[static_cast<size_t>(i)] = 5000 + i;
    }

    // Prompt contains the original file wrapped inside ```python\n ... \n``` (like EDIT_PROMPT)
    std::vector<int32_t> prompt_tokens = { 50, 51, 52, 53 };
    prompt_tokens.insert(prompt_tokens.end(), fence_open.begin(), fence_open.end());
    prompt_tokens.insert(prompt_tokens.end(), predicted_file.begin(), predicted_file.end());
    prompt_tokens.insert(prompt_tokens.end(), fence_close.begin(), fence_close.end());

    // Target output: ```python\n + 600-token file with 2 localized edits (mirroring EDIT_ORIGINAL_FILE:
    //   edit 1 mid-file inside get() at [340..342), edit 2 near EOF adding stats() at [588..590)) + \n```
    std::vector<int32_t> target_truth;
    target_truth.insert(target_truth.end(), fence_open.begin(), fence_open.end());
    target_truth.insert(target_truth.end(), predicted_file.begin(), predicted_file.begin() + 340);
    target_truth.push_back(97001);
    target_truth.push_back(97002);
    target_truth.insert(target_truth.end(), predicted_file.begin() + 342, predicted_file.begin() + 588);
    target_truth.push_back(98001);
    target_truth.push_back(98002);
    target_truth.insert(target_truth.end(), predicted_file.begin() + 590, predicted_file.end());
    target_truth.insert(target_truth.end(), fence_close.begin(), fence_close.end());

    llama_suffix_tree * tree = llama_suffix_tree_create(nullptr);
    llama_suffix_tree_sync_source(tree, LLAMA_SUFFIX_SRC_PROMPT, prompt_tokens.data(), prompt_tokens.size());
    llama_suffix_tree_append(tree, LLAMA_SUFFIX_SRC_PREDICTION, predicted_file.data(), predicted_file.size());

    std::vector<int32_t> generated;
    generated.reserve(target_truth.size());
    generated.push_back(target_truth[0]); // first token from prompt-eval forward pass

    int32_t forward_passes  = 1;
    int32_t total_drafted   = 0;
    int32_t total_accepted  = 0;
    int32_t max_window_seen = 0;
    bool    saw_locked      = false;

    while (generated.size() < target_truth.size()) {
        llama_suffix_match m{};
        const size_t tail_len = std::min<size_t>(generated.size(), 64u);
        const bool has_draft  = llama_suffix_tree_lookup(
                tree, generated.data() + (generated.size() - tail_len), tail_len,
                LLAMA_SUFFIX_MAX_DRAFT_TOKENS, &m);

        ++forward_passes;

        const bool use_draft = has_draft && m.n_draft > 0 &&
                ((m.source == LLAMA_SUFFIX_SRC_PREDICTION && m.confidence >= 0.50f) ||
                 (m.source != LLAMA_SUFFIX_SRC_PREDICTION && m.match_len >= 2 && m.confidence >= 0.65f));

        if (use_draft) {
            if (llama_suffix_tree_pred_locked(tree)) {
                saw_locked = true;
            }
            const int32_t n_draft = (m.source == LLAMA_SUFFIX_SRC_PREDICTION)
                    ? m.n_draft
                    : std::min<int32_t>(m.n_draft, 32);
            max_window_seen = std::max(max_window_seen, n_draft);
            total_drafted  += n_draft;

            int32_t n_acc = 0;
            for (int32_t i = 0; i < n_draft && generated.size() < target_truth.size(); ++i) {
                const int32_t true_tok = target_truth[generated.size()];
                if (m.draft_tokens[i] == true_tok) {
                    generated.push_back(true_tok);
                    ++n_acc;
                } else {
                    generated.push_back(true_tok); // exact lossless correction token
                    break;
                }
            }
            if (n_acc == n_draft && generated.size() < target_truth.size()) {
                generated.push_back(target_truth[generated.size()]); // full-accept bonus token
            }
            total_accepted += n_acc;
            llama_suffix_tree_observe(tree, &m, n_acc);
        } else {
            generated.push_back(target_truth[generated.size()]);
        }
    }

    const double tok_per_pass = static_cast<double>(generated.size()) / static_cast<double>(forward_passes);
    const double accept_rate  = total_drafted > 0 ? (100.0 * total_accepted / total_drafted) : 0.0;
    std::printf("  600-tok fenced FastApply: %zu tok in %d passes (%.1f tok/pass), accept=%d/%d (%.1f%%), max_win=%d\n",
                generated.size(), forward_passes, tok_per_pass, total_accepted, total_drafted, accept_rate, max_window_seen);

    CHECK(generated == target_truth, "600-tok fenced FastApply output matches target truth bit-for-bit");
    CHECK(tok_per_pass >= 35.0, "600-tok fenced FastApply achieves >= 35 tok/pass average");
    CHECK(accept_rate >= 95.0, "600-tok fenced FastApply achieves >= 95% acceptance");
    CHECK(max_window_seen >= 64, "600-tok fenced FastApply adaptive window ramps to >= 64");
    CHECK(saw_locked, "FastApply prediction cursor reports locked state on matching spans");

    llama_suffix_tree_destroy(tree);
}

// 4. SP-MoE + Cascade dynamic K controller across varying MoE expert counts + expert cap & prefetch hints
static void test_spmoe_cascade_controller() {
    std::printf("--- [4] SP-MoE Cascade dynamic K controller, expert cap CLI/env & prefetch hints ---\n");

    // Verify expected unique expert union occupancy formula
    const float u_b1   = llama_spmoe_expected_unique_experts(256, 8, 1, 0.0f);
    const float u_b8   = llama_spmoe_expected_unique_experts(256, 8, 8, 0.0f);
    const float u_b32  = llama_spmoe_expected_unique_experts(256, 8, 32, 0.0f);
    const float u_reus = llama_spmoe_expected_unique_experts(256, 8, 8, 0.5f);
    CHECK(std::fabs(u_b1 - 8.0f) < 1e-4f, "U(B=1) == n_expert_used");
    CHECK(u_b8 > u_b1 && u_b32 > u_b8 && u_b32 <= 256.0f, "unique experts monotonically increase with batch len");
    CHECK(u_reus < u_b8 && u_reus > u_b1, "higher expert reuse reduces unique expert union");

    // Compare Cascade optimal K* on:
    //  (A) Dense model (n_expert=0)
    //  (B) Small MoE (E=8, A=2 - e.g. Mixtral-8x7B)
    //  (C) Large Sparse MoE (E=256, A=8 - e.g. Qwen4 / DeepSeek-V4)
    auto make_ctrl = [](int32_t E, int32_t A, int32_t cap) {
        llama_spmoe_config cfg = llama_spmoe_config_default();
        cfg.n_expert      = E;
        cfg.n_expert_used = A;
        cfg.k_min         = 1;
        cfg.k_max         = 32;
        cfg.expert_cap    = cap;
        return llama_spmoe_controller_create(&cfg);
    };

    auto * ctrl_dense    = make_ctrl(0, 0, 0);
    auto * ctrl_moe_8e   = make_ctrl(8, 2, 0);
    auto * ctrl_moe_256e = make_ctrl(256, 8, 0);

    // Feed moderate acceptance (~0.70) to all three controllers
    for (int step = 0; step < 10; ++step) {
        llama_spmoe_observe_step(ctrl_dense,    8, 2, 0.0f);
        llama_spmoe_observe_step(ctrl_moe_8e,   8, 2, 0.0f);
        llama_spmoe_observe_step(ctrl_moe_256e, 8, 2, 0.0f);
    }

    const auto dec_dense    = llama_spmoe_select_k(ctrl_dense,    32, 0.05f, nullptr, 0);
    const auto dec_moe_8e   = llama_spmoe_select_k(ctrl_moe_8e,   32, 0.05f, nullptr, 0);
    const auto dec_moe_256e = llama_spmoe_select_k(ctrl_moe_256e, 32, 0.05f, nullptr, 0);

    std::printf("  moderate accept (EMA=%.2f): dense K*=%d (gain=%.2fx), 8E/A2 K*=%d (U=%.1f), 256E/A8 K*=%d (U=%.1f)\n",
                llama_spmoe_get_accept_ema(ctrl_moe_256e),
                dec_dense.optimal_k, dec_dense.throughput_gain,
                dec_moe_8e.optimal_k, dec_moe_8e.expected_unique_experts,
                dec_moe_256e.optimal_k, dec_moe_256e.expected_unique_experts);

    CHECK(dec_dense.effective_expert_cap == 0 && dec_moe_256e.effective_expert_cap == 0,
          "default Cascade mode is lossless (expert_cap == 0)");
    CHECK(dec_moe_256e.optimal_k < dec_dense.optimal_k,
          "256-expert MoE picks strictly smaller K* than dense model to avoid expert bandwidth saturation");
    CHECK(dec_moe_256e.optimal_k <= dec_moe_8e.optimal_k,
          "256-expert MoE picks <= K* of 8-expert MoE");

    // Under very high acceptance (e.g. FastApply ~0.97), 256E Cascade should safely widen K*
    std::vector<float> high_probs(32, 0.97f);
    const auto dec_256e_fast = llama_spmoe_select_k(ctrl_moe_256e, 32, 0.01f, high_probs.data(), 32);
    std::printf("  high accept (p=0.97): 256E/A8 K*=%d (U=%.1f, gain=%.2fx)\n",
                dec_256e_fast.optimal_k, dec_256e_fast.expected_unique_experts, dec_256e_fast.throughput_gain);
    CHECK(dec_256e_fast.optimal_k > dec_moe_256e.optimal_k,
          "Cascade widens K* on 256E MoE when acceptance confidence is high");

    // Verify `--moe-spec-expert-cap N` CLI parsing + optional approximate cap runtime exposure
    const char * argv_test[] = { "llama-server", "--moe-spec-expert-cap", "24" };
    int32_t parsed_cap = -1;
    CHECK(llama_spmoe_parse_cli_expert_cap(3, argv_test, &parsed_cap) && parsed_cap == 24,
          "CLI --moe-spec-expert-cap 24 parsed cleanly");

    const char * argv_eq[] = { "llama-server", "--moe-spec-expert-cap=32" };
    CHECK(llama_spmoe_parse_cli_expert_cap(2, argv_eq, &parsed_cap) && parsed_cap == 32,
          "CLI --moe-spec-expert-cap=32 parsed cleanly");

    auto * ctrl_capped = make_ctrl(256, 8, 24);
    const auto dec_capped = llama_spmoe_select_k(ctrl_capped, 32, 0.01f, high_probs.data(), 32);
    CHECK(dec_capped.effective_expert_cap == 24, "optional approximate cap exposed in decision");
    CHECK(dec_capped.optimal_k <= 6, "approximate cap bounds K expansion before union exceeds 1.5x budget");

    // Verify speculative next-layer expert prefetch hints via EcoSpec predictor
    llama_ecospec_predictor * pred = llama_ecospec_predictor_create(4, 64, 4, 1024, 1024, 0.90f);
    CHECK(pred != nullptr, "ecospec predictor created for prefetch hints");

    const int32_t obs_toks[2] = { 100, 101 };
    const int32_t obs_exps[8] = { 3, 7, 11, 15,   3, 7, 20, 21 }; // experts 3 & 7 shared!
    llama_ecospec_observe_routing(pred, /*layer=*/ 1, obs_toks, obs_exps, nullptr, 4, 2);

    llama_spmoe_prefetch_hints hints{};
    const bool got_hints = llama_spmoe_compute_prefetch_hints(ctrl_moe_256e, pred, /*current_layer=*/ 0, obs_toks, 2, &hints);
    CHECK(got_hints, "next-layer prefetch hints emitted");
    CHECK(hints.next_layer_id == 1, "prefetch targets layer l+1");
    CHECK(hints.predicted_unique_experts == 6, "union of {3,7,11,15} U {3,7,20,21} == 6 unique experts");
    CHECK(hints.n_prefetch_ids == 6, "all 6 prefetch IDs emitted");
    // Shared experts 3 and 7 (freq=2) must be ranked first!
    CHECK((hints.prefetch_expert_ids[0] == 3 && hints.prefetch_expert_ids[1] == 7) ||
          (hints.prefetch_expert_ids[0] == 7 && hints.prefetch_expert_ids[1] == 3),
          "shared hot experts ranked first in prefetch hint order");

    llama_ecospec_predictor_destroy(pred);
    llama_spmoe_controller_destroy(ctrl_capped);
    llama_spmoe_controller_destroy(ctrl_moe_256e);
    llama_spmoe_controller_destroy(ctrl_moe_8e);
    llama_spmoe_controller_destroy(ctrl_dense);
}

#ifdef TEST_WITH_SERVER
// 5. OpenAI `prediction.content` DoS guardrails (> 1 MiB -> HTTP 400; 512 KiB UTF-8-safe tokenize cap)
static void test_prediction_content_dos_caps() {
    std::printf("--- [5] OpenAI prediction.content > 1 MiB HTTP 400 rejection & 512 KiB tokenize cap ---\n");

    bool        has_pred = false;
    std::string content;
    std::string err;

    // Valid small string prediction
    json req_ok = {
        {"prediction", {
            {"type", "content"},
            {"content", "int main() { return 0; }"}
        }}
    };
    CHECK(task_params::parse_prediction_field(req_ok, has_pred, content, err) &&
          has_pred && content == "int main() { return 0; }" && err.empty(),
          "valid prediction.content string accepted");

    // Exact 1 MiB boundary accepted, capped at 512 KiB for tokenization
    const std::string one_mib(task_params::kMaxPredictionBytes, 'a');
    json req_1m = { {"prediction", { {"type", "content"}, {"content", one_mib} }} };
    CHECK(task_params::parse_prediction_field(req_1m, has_pred, content, err) && has_pred &&
          content.size() == task_params::kMaxPredictionBytes,
          "exact 1 MiB prediction.content accepted");
    const std::string capped = task_params::cap_prediction_for_tokenize(content);
    CHECK(capped.size() == task_params::kMaxPredictionTokenBytes,
          "prediction.content truncated to 512 KiB before common_tokenize()");

    // Oversized string (> 1 MiB) rejected -> HTTP 400 invalid_request_error
    const std::string over_1m(task_params::kMaxPredictionBytes + 1u, 'x');
    json req_over_str = { {"prediction", { {"type", "content"}, {"content", over_1m} }} };
    CHECK(!task_params::parse_prediction_field(req_over_str, has_pred, content, err),
          "> 1 MiB string prediction.content rejected");
    CHECK(err.find("1 MiB") != std::string::npos, "error message cites 1 MiB limit");
    const json http_err = format_error_response(err, ERROR_TYPE_INVALID_REQUEST);
    CHECK(http_err.value("code", 0) == 400, "oversized prediction.content maps to HTTP 400");

    // Oversized array of content parts (> 1 MiB combined) rejected incrementally -> HTTP 400
    const std::string chunk_600k(600u * 1024u, 'y');
    json req_over_arr = {
        {"prediction", {
            {"type", "content"},
            {"content", json::array({
                json{{"type", "text"}, {"text", chunk_600k}},
                json{{"type", "text"}, {"text", chunk_600k}},
            })}
        }}
    };
    CHECK(!task_params::parse_prediction_field(req_over_arr, has_pred, content, err),
          "> 1 MiB content-parts array prediction.content rejected");
    CHECK(format_error_response(err, ERROR_TYPE_INVALID_REQUEST).value("code", 0) == 400,
          "oversized array prediction.content maps to HTTP 400");

    // UTF-8 multi-byte safety at 512 KiB boundary (3-byte UTF-8 char crossing 524288)
    std::string utf8_edge(task_params::kMaxPredictionTokenBytes - 1u, 'a');
    utf8_edge += "\xE2\x9C\x85"; // U+2705 (3 bytes: E2 9C 85) straddles the 512 KiB boundary
    utf8_edge += "tail";
    const std::string capped_utf8 = task_params::cap_prediction_for_tokenize(utf8_edge);
    CHECK(capped_utf8.size() == task_params::kMaxPredictionTokenBytes - 1u,
          "512 KiB tokenization cap does not split a multi-byte UTF-8 codepoint");
}

// 6. Regression test: n_outputs_max / n_ubatch draft clamping prevents llama-context.cpp:3723 SIGABRT
static void test_prediction_n_outputs_max_clamping() {
    std::printf("--- [6] FastApply n_outputs_max / n_ubatch / MTP / multi-slot draft clamping ---\n");

    // Case A: MTP (`--spec-draft-n-max 2`, `-ub 128`, `n_outputs_max = 3`, `n_outputs_max_per_seq = 3`)
    const int32_t d_mtp = task_params::clamp_prediction_draft_len(
            /*n_draft_max=*/ 4096, /*n_ubatch=*/ 128, /*n_outputs_max=*/ 3, /*n_outputs_max_per_seq=*/ 3);
    CHECK(d_mtp == 2 && (1 + d_mtp) <= 3, "MTP n_outputs_max=3 clamps draft to 2 (1+2 <= 3)");

    // Case B: No `--spec-type` legacy minimal context (`n_outputs_max = 1`)
    const int32_t d_nospec = task_params::clamp_prediction_draft_len(
            /*n_draft_max=*/ 4096, /*n_ubatch=*/ 128, /*n_outputs_max=*/ 1, /*n_outputs_max_per_seq=*/ 1);
    CHECK(d_nospec == 0 && (1 + d_nospec) <= 1, "n_outputs_max=1 clamps draft safely to 0 (never SIGABRT)");

    // Case C: FastApply reserved context (`-ub 128`, `n_outputs_max = 128`, `n_outputs_max_per_seq = 128`)
    const int32_t d_fa128 = task_params::clamp_prediction_draft_len(
            /*n_draft_max=*/ 4096, /*n_ubatch=*/ 128, /*n_outputs_max=*/ 128, /*n_outputs_max_per_seq=*/ 128);
    CHECK(d_fa128 == 127 && (1 + d_fa128) <= 128,
          "FastApply reserved n_outputs_max=128 with -ub 128 allows 127-token draft safely");

    // Case C2: FastApply wide ubatch (`-ub 512`, `n_outputs_max = 129`, `n_outputs_max_per_seq = 129`)
    const int32_t d_fa129 = task_params::clamp_prediction_draft_len(
            /*n_draft_max=*/ 4096, /*n_ubatch=*/ 512, /*n_outputs_max=*/ 129, /*n_outputs_max_per_seq=*/ 129);
    CHECK(d_fa129 == 128 && (1 + d_fa129) <= 129 && (1 + d_fa129) <= 512,
          "FastApply reserved n_outputs_max=129 with -ub 512 allows full 128-token draft safely");

    // Case D: Small `-ub 16` overrides larger `n_outputs_max = 64`
    const int32_t d_ub = task_params::clamp_prediction_draft_len(
            /*n_draft_max=*/ 64, /*n_ubatch=*/ 16, /*n_outputs_max=*/ 64, /*n_outputs_max_per_seq=*/ 64);
    CHECK(d_ub == 15 && (1 + d_ub) <= 16, "small n_ubatch=16 clamps draft to 15");

    // Case E: Multi-slot remaining batch output budget (`outputs_budget_rem = 5`)
    const int32_t d_multi = task_params::clamp_prediction_draft_len(
            /*n_draft_max=*/ 32, /*n_ubatch=*/ 128, /*n_outputs_max=*/ 129, /*n_outputs_max_per_seq=*/ 129,
            /*outputs_budget_rem=*/ 5);
    CHECK(d_multi == 5, "multi-slot output budget strictly caps draft length to remaining budget");
}

// 7. Parallel multi-slot sampling determinism + OpenAI `n > 1` (G=8) task fan-out parsing
static void test_parallel_sampling_determinism_and_n_fanout() {
    std::printf("--- [7] Parallel multi-slot sampling determinism & OpenAI n=8 RLVR fan-out ---\n");

    // (A) OpenAI `n` / `n_cmpl` parsing & G=8 child fan-out verification
    CHECK(task_params::parse_n_completions(json::object()) == 1, "default n == 1");
    CHECK(task_params::parse_n_completions(json{{"n", 8}}) == 8, "OpenAI n=8 parsed cleanly");
    CHECK(task_params::parse_n_completions(json{{"n_cmpl", 16}}) == 16, "n_cmpl=16 parsed cleanly");
    bool threw_zero = false;
    try { task_params::parse_n_completions(json{{"n", 0}}); } catch (const std::invalid_argument &) { threw_zero = true; }
    CHECK(threw_zero, "n=0 rejected cleanly");
    bool threw_neg = false;
    try { task_params::parse_n_completions(json{{"n", -3}}); } catch (const std::invalid_argument &) { threw_neg = true; }
    CHECK(threw_neg, "negative n rejected cleanly");

    server_task parent(SERVER_TASK_TYPE_COMPLETION);
    parent.id                   = 100;
    parent.index                = 0;
    parent.params.n_cmpl        = 8;
    parent.params.sampling.seed = 42;
    parent.tokens               = server_tokens(llama_tokens{ 1, 2, 3, 4, 5 }, false);
    for (int j = 0; j < parent.params.n_cmpl - 1; ++j) {
        parent.add_child(parent.id, 101 + j);
    }
    CHECK(parent.is_parent() && parent.child_tasks.size() == 7u, "n=8 creates 7 child tasks under parent");
    for (size_t j = 0; j < parent.child_tasks.size(); ++j) {
        const auto & c = parent.child_tasks[j];
        CHECK(c.is_child() && c.id_parent == parent.id, "child references parent id");
        CHECK(c.index == j + 1u, "child choice index is strictly 1..7");
        CHECK(c.params.sampling.seed == 42u + static_cast<uint32_t>(j + 1u),
              "child gets independent RNG seed = seed + k");
        CHECK(c.tokens.size() == parent.tokens.size(), "child shares identical prompt token prefix");
    }

    // (B) Parallel threadpool multi-slot sampling determinism vs serial sampling
    const std::filesystem::path vocab_path =
            std::filesystem::path(__FILE__).parent_path().parent_path() / "models" / "ggml-vocab-llama-bpe.gguf";
    CHECK(std::filesystem::exists(vocab_path), "ggml-vocab-llama-bpe.gguf exists");

    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
    llama_model * model = llama_model_load_from_file(vocab_path.string().c_str(), mparams);
    CHECK(model != nullptr, "vocab-only model loaded for parallel sampling determinism test");
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab     = llama_vocab_n_tokens(vocab);
    CHECK(n_vocab > 1000, "vocab has > 1000 tokens");

    constexpr size_t kSlots = 16;
    constexpr int    kSteps = 8;

    std::vector<common_sampler *> ser_smpls(kSlots, nullptr);
    std::vector<common_sampler *> par_smpls(kSlots, nullptr);
    std::vector<bool>             pure_greedy(kSlots, false);
    std::vector<std::vector<llama_token_data>> ser_scratch(kSlots);
    std::vector<std::vector<llama_token_data>> par_scratch(kSlots);

    for (size_t s = 0; s < kSlots; ++s) {
        common_params_sampling sp;
        if (s < 4) {
            sp.temp = 0.0f; // pure greedy fast path (0 copies of n_vocab)
        } else {
            sp.temp  = 0.85f;
            sp.top_k = 40;
            sp.top_p = 0.95f;
            sp.min_p = 0.05f;
            sp.seed  = 1000u + static_cast<uint32_t>(s);
        }
        pure_greedy[s] = server_sampling_is_pure_greedy(sp);
        ser_smpls[s]   = common_sampler_init(model, sp);
        par_smpls[s]   = common_sampler_init(model, sp);
        CHECK(ser_smpls[s] != nullptr && par_smpls[s] != nullptr, "paired samplers initialized");
    }
    CHECK(pure_greedy[0] && !pure_greedy[4], "pure_greedy classifier distinguishes greedy vs stochastic");

    // Pre-generate realistic logit rows for kSlots
    std::mt19937 rng(2026);
    std::normal_distribution<float> dist(0.0f, 3.0f);
    std::vector<std::vector<float>> logits(kSlots, std::vector<float>(static_cast<size_t>(n_vocab)));
    for (size_t s = 0; s < kSlots; ++s) {
        for (int32_t v = 0; v < n_vocab; ++v) {
            logits[s][static_cast<size_t>(v)] = dist(rng);
        }
    }

    server_parallel_sampler_pool pool(4);
    int total_matched = 0;
    int total_checked = 0;

    for (int step = 0; step < kSteps; ++step) {
        // Perturb a few top logits each step so distributions vary
        for (size_t s = 0; s < kSlots; ++s) {
            logits[s][static_cast<size_t>((step * 97 + s * 31) % static_cast<size_t>(n_vocab))] += 6.0f;
        }

        std::vector<llama_token> ser_ids(kSlots, LLAMA_TOKEN_NULL);
        std::vector<llama_token> par_ids(kSlots, LLAMA_TOKEN_NULL);

        for (size_t s = 0; s < kSlots; ++s) {
            ser_ids[s] = server_sample_logits_direct(
                    ser_smpls[s], logits[s].data(), n_vocab, pure_greedy[s], ser_scratch[s]);
        }

        pool.parallel_for(kSlots, [&](size_t s) {
            par_ids[s] = server_sample_logits_direct(
                    par_smpls[s], logits[s].data(), n_vocab, pure_greedy[s], par_scratch[s]);
        });

        for (size_t s = 0; s < kSlots; ++s) {
            ++total_checked;
            if (par_ids[s] == ser_ids[s] && ser_ids[s] != LLAMA_TOKEN_NULL) {
                ++total_matched;
            }
            common_sampler_accept(ser_smpls[s], ser_ids[s], true);
            common_sampler_accept(par_smpls[s], par_ids[s], true);
        }
    }

    std::printf("  Parallel sampling determinism: %d/%d exact token matches across %zu slots x %d steps (workers=%zu)\n",
                total_matched, total_checked, kSlots, kSteps, pool.active_workers());
    CHECK(total_matched == total_checked, "parallel threadpool sampling matches serial sampling bit-for-bit");
    CHECK(pool.active_workers() >= 2, "reusable worker threadpool spawned persistent workers");

    for (size_t s = 0; s < kSlots; ++s) {
        common_sampler_free(ser_smpls[s]);
        common_sampler_free(par_smpls[s]);
    }
    llama_model_free(model);
}
#endif

int main() {
    test_32k_lookup_latency_and_eviction();
    test_multisource_priority_and_cls_ingest();
    test_fastapply_lossless_verification();
    test_fastapply_deltanet_rollback_and_adaptive_cursor();
    test_fastapply_600tok_fenced_edit_128win();
    test_spmoe_cascade_controller();
#ifdef TEST_WITH_SERVER
    test_prediction_content_dos_caps();
    test_prediction_n_outputs_max_clamping();
    test_parallel_sampling_determinism_and_n_fanout();
#endif

    std::printf("\n=== test-suffix-fastapply: %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
