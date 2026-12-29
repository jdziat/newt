// Unit tests for Training-Free VisionZip (CVPR 2025) in tools/mtmd/:
//   1. Disabled default (ratio == 0.0f) & LLAMA_VISIONZIP_RATIO env var parsing
//   2. Dominant visual token selection + contextual similarity merging at ratio = 0.25 (4x reduction)
//   3. Exact CLS & spatial anchor preservation
//   4. High cosine similarity preservation of merged contextual summary tokens

#include "mtmd.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <vector>

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, (msg));         \
            return 1;                                                                      \
        }                                                                                  \
    } while (0)

static double vec_cosine(const float * a, const float * b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += (double) a[i] * (double) b[i];
        na  += (double) a[i] * (double) a[i];
        nb  += (double) b[i] * (double) b[i];
    }
    if (na < 1e-24 || nb < 1e-24) { return 0.0; }
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

static int test_visionzip_defaults_and_env() {
    unsetenv("LLAMA_VISIONZIP_RATIO");
    CHECK(mtmd_visionzip_ratio_from_env() == 0.0f, "default env ratio must be 0.0 (disabled)");

    setenv("LLAMA_VISIONZIP_RATIO", "0.25", 1);
    CHECK(std::fabs(mtmd_visionzip_ratio_from_env() - 0.25f) < 1e-6f, "env ratio 0.25");

    setenv("LLAMA_VISIONZIP_RATIO", "1.5", 1);
    CHECK(mtmd_visionzip_ratio_from_env() == 0.0f, "out-of-range env ratio must disable");

    unsetenv("LLAMA_VISIONZIP_RATIO");

    const auto def = mtmd_visionzip_params_default();
    CHECK(def.ratio == 0.0f && def.preserve_cls && def.contextual_frac > 0.0f, "default params");

    // Disabled ratio (0.0) must copy embeddings verbatim
    const size_t N = 32, D = 16;
    std::vector<float> in(N * D), out(N * D, 0.0f);
    for (size_t i = 0; i < N * D; ++i) { in[i] = (float) i * 0.01f; }
    mtmd_visionzip_result res = {};
    CHECK(mtmd_visionzip_compress(in.data(), N, D, nullptr, def, out.data(), nullptr, &res) == 0,
          "disabled compress");
    CHECK(res.n_tokens_in == N && res.n_tokens_out == N, "disabled token count unchanged");
    CHECK(std::memcmp(in.data(), out.data(), N * D * sizeof(float)) == 0, "disabled bit-exact");

    std::printf("[PASS] test_visionzip_defaults_and_env\n");
    return 0;
}

static int test_visionzip_dominant_and_contextual_merging() {
    std::mt19937 rng(20250615);
    std::normal_distribution<float> nd(0.0f, 0.08f);

    const size_t N = 256;
    const size_t D = 64;
    const float  ratio = 0.25f; // exact 4x reduction -> 64 output tokens

    // Construct synthetic visual patch embeddings:
    //   - Token 0: CLS anchor
    //   - Tokens 1..255: drawn from 8 distinct semantic clusters (e.g. foreground objects + background)
    //     so pruned tokens naturally cluster cleanly into contextual summary tokens!
    const size_t n_clusters = 8;
    std::vector<std::vector<float>> centroids(n_clusters, std::vector<float>(D, 0.0f));
    for (size_t c = 0; c < n_clusters; ++c) {
        for (size_t d = 0; d < D; ++d) {
            centroids[c][d] = std::sin((float) (c + 1) * 1.7f + (float) d * 0.31f);
        }
    }

    std::vector<float> embd_in(N * D, 0.0f);
    std::vector<float> attn_scores(N, 0.01f);

    // Distinct CLS token at index 0
    for (size_t d = 0; d < D; ++d) {
        embd_in[d] = 1.5f * std::cos((float) d * 0.23f);
    }
    attn_scores[0] = 0.001f; // Even with low attention score, CLS MUST be preserved!

    // High-attention foreground dominant tokens at known indices
    std::set<int32_t> high_attn_ids;
    for (size_t i = 1; i < N; ++i) {
        const size_t c = (i - 1) % n_clusters;
        for (size_t d = 0; d < D; ++d) {
            embd_in[i * D + d] = centroids[c][d] + nd(rng);
        }
        // Make 40 specific tokens strongly salient
        if (i >= 20 && i < 60) {
            attn_scores[i] = 10.0f + (float) (i - 20) * 0.1f;
            high_attn_ids.insert((int32_t) i);
        } else {
            attn_scores[i] = 0.05f + 0.001f * (float) (i % 17);
        }
    }

    mtmd_visionzip_params params = mtmd_visionzip_params_default();
    params.ratio             = ratio;
    params.contextual_frac   = 0.25f;
    params.preserve_cls      = true;
    params.n_spatial_anchors = 4; // preserve 4 spatial anchors in addition to CLS

    const size_t expected_out = mtmd_visionzip_output_tokens(N, ratio);
    CHECK(expected_out == 64, "256 * 0.25 must equal 64 (4x reduction)");

    std::vector<float>   embd_out(expected_out * D, 0.0f);
    std::vector<int32_t> out_idx(expected_out, -99);
    mtmd_visionzip_result res = {};

    CHECK(mtmd_visionzip_compress(embd_in.data(), N, D, attn_scores.data(),
                                  params, embd_out.data(), out_idx.data(), &res) == 0,
          "visionzip compress");

    CHECK(res.n_tokens_in  == N,            "n_tokens_in");
    CHECK(res.n_tokens_out == expected_out, "n_tokens_out == 64");
    CHECK(std::fabs(res.compression_ratio - 4.0f) < 1e-5f, "exact 4x compression ratio");
    CHECK(res.n_anchors == 5,    "1 CLS + 4 spatial anchors");
    CHECK(res.n_dominant > 30,   "dominant tokens selected");
    CHECK(res.n_contextual >= 8, "contextual merged tokens created");
    CHECK(res.n_anchors + res.n_dominant + res.n_contextual == expected_out, "budget exact");

    // 1. CLS anchor preservation: slot 0 must be exact token 0!
    CHECK(out_idx[0] == 0, "CLS token must stay at index 0");
    CHECK(std::memcmp(embd_out.data(), embd_in.data(), D * sizeof(float)) == 0,
          "CLS embedding must be preserved bit-for-bit");

    // 2. Spatial anchors (first and last non-CLS patch indices 1 and 255) must be preserved!
    std::set<int32_t> kept_set;
    for (size_t i = 0; i < res.n_anchors + res.n_dominant; ++i) {
        CHECK(out_idx[i] >= 0 && out_idx[i] < (int32_t) N, "kept index in range");
        if (i > 0) {
            CHECK(out_idx[i] > out_idx[i - 1], "kept anchor+dominant tokens preserve spatial order");
        }
        kept_set.insert(out_idx[i]);
    }
    CHECK(kept_set.count(1) == 1 && kept_set.count((int32_t) (N - 1)) == 1,
          "boundary spatial anchors preserved");

    // 3. Every high-attention foreground token must have been selected!
    for (int32_t hid : high_attn_ids) {
        CHECK(kept_set.count(hid) == 1, "high-attention dominant token must be retained");
    }

    // 4. Contextual merged tokens appear at the tail with out_idx == -1 and preserve
    //    strong cosine similarity to the cluster centroids of pruned tokens!
    const size_t ctx_start = res.n_anchors + res.n_dominant;
    double min_ctx_cos = 1.0;
    for (size_t c = 0; c < res.n_contextual; ++c) {
        CHECK(out_idx[ctx_start + c] == -1, "contextual token index marker == -1");
        const float * merged = embd_out.data() + (ctx_start + c) * D;
        double best_c_sim = -1.0;
        for (size_t k = 0; k < n_clusters; ++k) {
            best_c_sim = std::max(best_c_sim, vec_cosine(merged, centroids[k].data(), D));
        }
        min_ctx_cos = std::min(min_ctx_cos, best_c_sim);
    }
    CHECK(min_ctx_cos > 0.90, "merged contextual tokens must retain high cosine similarity to source clusters");

    // 5. Verify auto-saliency mode (attn_scores == nullptr) also works cleanly
    std::vector<float> embd_auto(expected_out * D, 0.0f);
    mtmd_visionzip_result res_auto = {};
    CHECK(mtmd_visionzip_compress(embd_in.data(), N, D, nullptr,
                                  params, embd_auto.data(), nullptr, &res_auto) == 0,
          "visionzip compress with derived CLS attention saliency");
    CHECK(res_auto.n_tokens_out == expected_out, "auto saliency output shape");
    CHECK(std::memcmp(embd_auto.data(), embd_in.data(), D * sizeof(float)) == 0,
          "auto saliency CLS preserved");

    std::printf("[PASS] test_visionzip_dominant_and_contextual_merging "
                "(256 -> %zu, %.1fx, anchors=%zu, dom=%zu, ctx=%zu, min_ctx_cos=%.4f)\n",
                res.n_tokens_out, (double) res.compression_ratio,
                res.n_anchors, res.n_dominant, res.n_contextual, min_ctx_cos);
    return 0;
}

static int test_visionzip_e2e_bounds_and_mrope_skip() {
    CHECK(mtmd_get_output_n_tokens(nullptr) == 0, "null ctx returns 0 output tokens");
    CHECK(mtmd_batch_get_output_n_tokens(nullptr, nullptr) == 0, "null batch returns 0 tokens");

    // 1. Normal 1D positional model with ratio=0.25: reported output tokens == 64 and
    //    exact buffer size == 64 * 64 floats (zero heap over-read!)
    size_t rep_tok = 0, buf_floats = 0;
    CHECK(mtmd_test_visionzip_e2e(256, 64, 0.25f, /*use_mrope=*/false, &rep_tok, &buf_floats),
          "e2e normal visionzip");
    CHECK(rep_tok == 64, "reported output tokens must equal compressed count 64");
    CHECK(buf_floats == rep_tok * 64, "out_embd size must exactly equal reported_tokens * n_embd");

    // 2. M-RoPE 2D positional model with ratio=0.25: VisionZip MUST be skipped so
    //    2D nx*ny positional grids remain intact and reported_tokens == 256!
    size_t mrope_tok = 0, mrope_floats = 0;
    CHECK(mtmd_test_visionzip_e2e(256, 64, 0.25f, /*use_mrope=*/true, &mrope_tok, &mrope_floats),
          "e2e mrope skip");
    CHECK(mrope_tok == 256, "M-RoPE model must skip VisionZip and preserve all 256 tokens");
    CHECK(mrope_floats == 256 * 64, "M-RoPE buffer stays full 256 * 64 floats");

    std::printf("[PASS] test_visionzip_e2e_bounds_and_mrope_skip (normal=%zu/%zu floats, mrope=%zu/%zu floats)\n",
                rep_tok, buf_floats, mrope_tok, mrope_floats);
    return 0;
}

int main() {
    if (test_visionzip_defaults_and_env() != 0)              { return 1; }
    if (test_visionzip_dominant_and_contextual_merging() != 0) { return 1; }
    if (test_visionzip_e2e_bounds_and_mrope_skip() != 0)     { return 1; }
    std::printf("ALL test-visionzip TESTS PASSED\n");
    return 0;
}
