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

static int test_visionzip_e2e_bounds_and_mrope() {
    CHECK(mtmd_get_output_n_tokens(nullptr) == 0, "null ctx returns 0 output tokens");
    CHECK(mtmd_batch_get_output_n_tokens(nullptr, nullptr) == 0, "null batch returns 0 tokens");

    // 1. Normal 1D positional model with ratio=0.25: reported output tokens == 64 and
    //    exact buffer size == 64 * 64 floats (zero heap over-read!)
    size_t rep_tok = 0, buf_floats = 0;
    CHECK(mtmd_test_visionzip_e2e(256, 64, 0.25f, /*use_mrope=*/false, &rep_tok, &buf_floats),
          "e2e normal visionzip");
    CHECK(rep_tok == 64, "reported output tokens must equal compressed count 64");
    CHECK(buf_floats == rep_tok * 64, "out_embd size must exactly equal reported_tokens * n_embd");

    // 2. M-RoPE 2D positional model with ratio=0.25: VisionZip is NOW supported on
    //    Qwen-VL 2D M-RoPE models -> compresses 256 (16x16) -> 64 tokens cleanly!
    size_t mrope_tok = 0, mrope_floats = 0;
    CHECK(mtmd_test_visionzip_e2e(256, 64, 0.25f, /*use_mrope=*/true, &mrope_tok, &mrope_floats),
          "e2e mrope visionzip");
    CHECK(mrope_tok == 64, "M-RoPE model must compress 256 -> 64 tokens at ratio=0.25");
    CHECK(mrope_floats == 64 * 64, "M-RoPE buffer must equal 64 * 64 floats");

    std::printf("[PASS] test_visionzip_e2e_bounds_and_mrope (normal=%zu/%zu floats, mrope=%zu/%zu floats)\n",
                rep_tok, buf_floats, mrope_tok, mrope_floats);
    return 0;
}

static int test_visionzip_qwen_vl_2d_mrope_positions() {
    // Reproduces Qwen4-VL 1024x1024 visual token grid: 32 x 32 = 1,024 patch tokens at ratio = 0.35
    const uint32_t nx = 32;
    const uint32_t ny = 32;
    const uint32_t nz = 1;
    const size_t   N  = (size_t) nx * ny * nz;
    const size_t   D  = 64;
    const float    ratio = 0.35f; // ~358 visual tokens kept (~2.86x reduction)

    std::mt19937 rng(20261230);
    std::normal_distribution<float> nd(0.0f, 0.05f);

    // Background embedding + two distinct foreground squares (red at y=[4..9],x=[4..9],
    // green at y=[20..25],x=[20..25]) with high attention saliency.
    std::vector<float> bg(D), fg_red(D), fg_green(D);
    for (size_t d = 0; d < D; ++d) {
        bg[d]       = 0.2f * std::sin((float) d * 0.17f);
        fg_red[d]   = 1.4f * std::cos((float) d * 0.29f);
        fg_green[d] = 1.4f * std::sin((float) d * 0.37f + 0.7f);
    }

    std::vector<float> embd_in(N * D);
    std::vector<float> attn_scores(N, 0.05f);
    std::set<int32_t> fg_indices;

    for (uint32_t y = 0; y < ny; ++y) {
        for (uint32_t x = 0; x < nx; ++x) {
            const size_t idx = (size_t) y * nx + x;
            const bool is_red   = (y >= 4 && y <= 9 && x >= 4 && x <= 9);
            const bool is_green = (y >= 20 && y <= 25 && x >= 20 && x <= 25);
            const auto & base   = is_red ? fg_red : (is_green ? fg_green : bg);
            for (size_t d = 0; d < D; ++d) {
                embd_in[idx * D + d] = base[d] + nd(rng);
            }
            if (is_red || is_green) {
                attn_scores[idx] = 12.0f + 0.01f * (float) idx;
                fg_indices.insert((int32_t) idx);
            } else {
                attn_scores[idx] = 0.05f + 0.0001f * (float) (idx % 31);
            }
        }
    }

    mtmd_visionzip_params params = mtmd_visionzip_params_default();
    params.ratio             = ratio;
    params.contextual_frac   = 0.20f;
    params.preserve_cls      = false; // Qwen-VL patch grids have no CLS token
    params.n_spatial_anchors = 4;

    const size_t expected_out = mtmd_visionzip_output_tokens(N, ratio);
    CHECK(expected_out == 358, "1024 * 0.35 must equal 358 visual tokens");

    std::vector<float>            embd_out(expected_out * D, 0.0f);
    std::vector<int32_t>          out_idx(expected_out, -99);
    std::vector<mtmd_decoder_pos> out_pos(expected_out);
    mtmd_visionzip_result         res = {};

    CHECK(mtmd_visionzip_compress_mrope(
              embd_in.data(), N, D, nx, ny, nz, attn_scores.data(),
              params, embd_out.data(), out_idx.data(), out_pos.data(), &res) == 0,
          "mtmd_visionzip_compress_mrope");

    CHECK(res.n_tokens_in == 1024 && res.n_tokens_out == 358, "exact 1024 -> 358 reduction");
    CHECK(res.n_anchors == 4, "4 spatial anchors preserved");
    CHECK(res.n_dominant >= 200 && res.n_contextual >= 50, "dominant + contextual budget split");

    // 1. Verify EVERY kept anchor/dominant token has EXACT original 2D M-RoPE (t, y, x) coordinates!
    std::set<int32_t> kept_set;
    const size_t n_kept = res.n_anchors + res.n_dominant;
    for (size_t i = 0; i < n_kept; ++i) {
        const int32_t src_i = out_idx[i];
        CHECK(src_i >= 0 && src_i < (int32_t) N, "kept token src index in range");
        const uint32_t exp_y = (uint32_t) src_i / nx;
        const uint32_t exp_x = (uint32_t) src_i % nx;
        CHECK(out_pos[i].t == 0u,    "2D image M-RoPE t must be 0");
        CHECK(out_pos[i].y == exp_y, "kept token M-RoPE y must match exact source row");
        CHECK(out_pos[i].x == exp_x, "kept token M-RoPE x must match exact source col");
        CHECK(out_pos[i].z == 0u,    "M-RoPE z must be 0");
        CHECK(std::memcmp(embd_out.data() + i * D, embd_in.data() + (size_t) src_i * D, D * sizeof(float)) == 0,
              "kept token embedding preserved verbatim");
        kept_set.insert(src_i);
    }

    // 2. Verify ALL 72 foreground tokens (both red and green squares) were retained!
    for (int32_t fid : fg_indices) {
        CHECK(kept_set.count(fid) == 1, "salient foreground 2D object patch must be retained");
    }

    // 3. Verify EVERY merged contextual token has valid in-grid centroid (t=0, y in [0,ny), x in [0,nx))!
    for (size_t i = n_kept; i < res.n_tokens_out; ++i) {
        CHECK(out_idx[i] == -1, "contextual token marker == -1");
        CHECK(out_pos[i].t == 0u && out_pos[i].y < ny && out_pos[i].x < nx && out_pos[i].z == 0u,
              "merged contextual centroid M-RoPE coords must lie strictly inside [0..ny) x [0..nx)");
    }

    // 4. Verify end-to-end M-RoPE post-encode helper + mtmd_image_tokens_get_decoder_pos()!
    size_t e2e_tok = 0, e2e_floats = 0;
    std::vector<mtmd_decoder_pos> e2e_pos(expected_out);
    CHECK(mtmd_test_visionzip_mrope_e2e(nx, ny, D, ratio, &e2e_tok, &e2e_floats, e2e_pos.data(), e2e_pos.size()),
          "mtmd_test_visionzip_mrope_e2e");
    CHECK(e2e_tok == 358 && e2e_floats == 358 * D, "e2e M-RoPE token & float counts match");
    for (size_t i = 0; i < e2e_tok; ++i) {
        CHECK(e2e_pos[i].t == 0u && e2e_pos[i].y < ny && e2e_pos[i].x < nx,
              "e2e M-RoPE coordinates valid");
    }

    // 5. Verify 3D multi-frame video M-RoPE (8x8 x 4 frames = 256 tokens -> 90 tokens) preserves (t, y, x)!
    const uint32_t vnx = 8, vny = 8, vnz = 4;
    const size_t vN = (size_t) vnx * vny * vnz;
    const size_t v_out = mtmd_visionzip_output_tokens(vN, 0.35f);
    std::vector<float> v_in(vN * D, 0.0f), v_embd(v_out * D, 0.0f);
    for (size_t i = 0; i < v_in.size(); ++i) { v_in[i] = std::sin((float) i * 0.023f); }
    std::vector<int32_t> v_idx(v_out, -99);
    std::vector<mtmd_decoder_pos> v_pos(v_out);
    mtmd_visionzip_result v_res = {};
    CHECK(mtmd_visionzip_compress_mrope(
              v_in.data(), vN, D, vnx, vny, vnz, nullptr,
              params, v_embd.data(), v_idx.data(), v_pos.data(), &v_res) == 0,
          "3D video M-RoPE VisionZip");
    CHECK(v_res.n_tokens_out == v_out, "3D video output count");
    for (size_t i = 0; i < v_res.n_anchors + v_res.n_dominant; ++i) {
        const size_t si = (size_t) v_idx[i];
        CHECK(v_pos[i].t == (uint32_t) (si / (vnx * vny)), "3D video exact frame t");
        CHECK(v_pos[i].y == (uint32_t) ((si % (vnx * vny)) / vnx), "3D video exact y");
        CHECK(v_pos[i].x == (uint32_t) ((si % (vnx * vny)) % vnx), "3D video exact x");
    }
    for (size_t i = v_res.n_anchors + v_res.n_dominant; i < v_res.n_tokens_out; ++i) {
        CHECK(v_pos[i].t < vnz && v_pos[i].y < vny && v_pos[i].x < vnx, "3D video contextual centroid in bounds");
    }

    std::printf("[PASS] test_visionzip_qwen_vl_2d_mrope_positions "
                "(32x32: 1024 -> %zu [%.2fx], anchors=%zu, dom=%zu, ctx=%zu; 3D 8x8x4: 256 -> %zu)\n",
                res.n_tokens_out, (double) res.compression_ratio,
                res.n_anchors, res.n_dominant, res.n_contextual, v_res.n_tokens_out);
    return 0;
}

int main() {
    if (test_visionzip_defaults_and_env() != 0)              { return 1; }
    if (test_visionzip_dominant_and_contextual_merging() != 0) { return 1; }
    if (test_visionzip_e2e_bounds_and_mrope() != 0)          { return 1; }
    if (test_visionzip_qwen_vl_2d_mrope_positions() != 0)    { return 1; }
    std::printf("ALL test-visionzip TESTS PASSED\n");
    return 0;
}
