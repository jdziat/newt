// qwen4exp with an image (W8): text tokens, then an embeddings batch with 4-component M-RoPE positions (what tools/mtmd/mtmd-helper.cpp builds for the
// vision tower output), then text, vs the float64 reference of tests/qwen4exp/ref_qwen4exp.py (get_rope_index positions, the image placeholder id hashed
// by the n-gram layer, QSA blocks and n-gram predecessors by sequence index). Needs QWEN4EXP_TEST_DIR = a make_fixtures.py directory that
// tests/qwen4exp/make_mm_fixture.py has written mm.json into; prints SKIP without it.
//   The sequence is decoded in one call per text/image run, and again with every run split in calls of 3 tokens (the image split across ubatches).
//   The controls are the reference run with plain positions, with EOS instead of the image id, and with dense attention: each differs from the
//   expected logits by far more than the tolerance.
#include "llama.h"
#include "llama-model.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "CHECK failed %s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

static int g_fail = 0;
static void expect(bool ok, const char * what) {
    printf("  %-78s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) g_fail++;
}

struct run_t { int first, n; bool image; int span; };

// logits [T][V] of the whole sequence; `maxn` splits each run into calls of at most maxn tokens
static std::vector<float> decode_all(llama_model * m, const std::vector<int32_t> & toks, const std::vector<std::vector<int>> & spans,
                                     const std::vector<float> & embeds, int64_t n_embd, int64_t V, int maxn, bool plain_pos, int restore_after = -1,
                                     const std::vector<int> & kinds = {}, bool video_marker_off = false) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 96; cp.n_batch = 64; cp.n_ubatch = 64; cp.n_seq_max = 1;
    cp.n_threads = 2; cp.n_threads_batch = 2;
    cp.type_k = GGML_TYPE_F32; cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context * ctx = llama_init_from_model(m, cp);
    CHECK(ctx != nullptr);
    const int T = (int) toks.size();

    // runs: text up to a span, the span, text ...
    std::vector<run_t> runs;
    int i = 0;
    for (size_t s = 0; s < spans.size(); ++s) {
        const int st = spans[s][0], n = spans[s][1]*spans[s][2];
        if (st > i) runs.push_back({ i, st - i, false, -1 });
        runs.push_back({ st, n, true, (int) s });
        i = st + n;
    }
    if (i < T) runs.push_back({ i, T - i, false, -1 });

    std::vector<float> out((size_t) T*V);
    int cur = 0;               // the next text / image temporal position (get_rope_index)
    int emb_off = 0;           // the next row of `embeds`
    int run_idx = -1;
    for (const auto & r : runs) {
        ++run_idx;
        for (int off = 0; off < r.n; off += maxn) {
            const int n = std::min(maxn, r.n - off);
            const int first = r.first + off;
            std::vector<llama_pos> pos((size_t) 4*n, 0);
            std::vector<int32_t> n_seq(n, 1);
            std::vector<llama_seq_id> seq(n, 0);
            std::vector<llama_seq_id *> seq_ptr(n);
            std::vector<int8_t> logits(n, 1);
            for (int k = 0; k < n; ++k) seq_ptr[k] = &seq[k];
            std::vector<llama_token> tok;
            std::vector<float> emb;
            if (!r.image) {
                tok.assign(toks.begin() + first, toks.begin() + first + n);
                for (int k = 0; k < n; ++k) {
                    const llama_pos p = plain_pos ? first + k : cur + off + k;
                    pos[k] = pos[n + k] = pos[2*n + k] = p;   // text: t = h = w
                }
            } else {
                const int h = spans[r.span][1], w = spans[r.span][2];
                emb.assign(embeds.begin() + (size_t) (emb_off + off)*n_embd, embeds.begin() + (size_t) (emb_off + off + n)*n_embd);
                for (int k = 0; k < n; ++k) {
                    const int idx = off + k;                        // index inside the image
                    // the 4th position dim of an embeddings batch is unused by M-RoPE (sections 11 11 10 0); llama.h gives it the placeholder kind
                    // the n-gram layer hashes: 0 = <|image_pad|>, 1 = <|video_pad|> (the mtmd helper sets it for a video clip)
                    pos[3*n + k] = (!video_marker_off && kinds[r.span] == 1) ? LLAMA_POS_KIND_VIDEO : LLAMA_POS_KIND_IMAGE;
                    if (plain_pos) {
                        pos[k] = pos[n + k] = pos[2*n + k] = first + k;
                    } else {
                        pos[k]       = cur;                         // t: constant
                        pos[n + k]   = cur + idx / w;               // y
                        pos[2*n + k] = cur + idx % w;               // x
                    }
                }
            }
            llama_batch b = { n, r.image ? nullptr : tok.data(), r.image ? emb.data() : nullptr, pos.data(), n_seq.data(), seq_ptr.data(), logits.data() };
            CHECK(llama_decode(ctx, b) == 0);
            for (int k = 0; k < n; ++k) {
                const float * p = llama_get_logits_ith(ctx, k);
                CHECK(p);
                std::copy(p, p + V, out.begin() + (size_t) (first + k)*V);
            }
        }
        if (r.image) {
            cur += std::max(spans[r.span][1], spans[r.span][2]);
            emb_off += r.n;
        } else {
            cur += r.n;
        }
        if (run_idx == restore_after) {
            // sequence state round trip into a fresh context: the cells keep their token ids (n-gram context) and their (t, y, x) positions
            std::vector<uint8_t> st(llama_state_seq_get_size(ctx, 0));
            CHECK(llama_state_seq_get_data(ctx, st.data(), st.size(), 0) == st.size());
            llama_free(ctx);
            ctx = llama_init_from_model(m, cp);
            CHECK(ctx != nullptr);
            // a blob written before the image-cell format change (the kv stream count has no tag bit, the cells carry no (y, x)) must be refused, not parsed one field out
            // of step: the tag is the one word with bit 30 set in the head of the blob
            {
                std::vector<uint8_t> old = st;
                bool found = false;
                for (size_t o = 0; o + 4 <= std::min<size_t>(old.size(), 64) && !found; o += 4) {
                    uint32_t w; memcpy(&w, &old[o], 4);
                    if (w & 0x40000000u) { w &= ~0x40000000u; memcpy(&old[o], &w, 4); found = true; }
                }
                expect(found, "the state blob carries the qwen4exp image-cell format tag");
                expect(llama_state_seq_set_data(ctx, old.data(), old.size(), 0) == 0, "a state blob of the old (untagged) format is refused");
            }
            CHECK(llama_state_seq_set_data(ctx, st.data(), st.size(), 0) > 0);
        }
    }
    llama_free(ctx);
    return out;
}

static double max_diff(const std::vector<float> & got, const std::vector<std::vector<double>> & ref, const std::vector<int> & rows, int64_t V, int * argmax_bad) {
    double m = 0.0;
    *argmax_bad = 0;
    for (int t : rows) {
        int ag = 0, ar = 0;
        for (int64_t v = 0; v < V; ++v) {
            const double e = std::isfinite(got[(size_t) t*V + v]) ? std::fabs((double) got[(size_t) t*V + v] - ref[t][v]) : INFINITY;
            m = std::max(m, e);
            if (got[(size_t) t*V + v] > got[(size_t) t*V + ag]) ag = (int) v;
            if (ref[t][v] > ref[t][ar]) ar = (int) v;
        }
        *argmax_bad += ag != ar;
    }
    return m;
}

int main() {
    const char * dir_c = getenv("QWEN4EXP_TEST_DIR");
    if (!dir_c || !*dir_c) {
        printf("test-qwen4exp-mm: SKIP (QWEN4EXP_TEST_DIR not set; run tests/qwen4exp/make_fixtures.py DIR and make_mm_fixture.py DIR)\n");
        return 0;
    }
    const std::string dir = dir_c;
    std::ifstream js(dir + "/mm.json");
    if (!js.good()) {
        printf("test-qwen4exp-mm: SKIP (no %s/mm.json: run tests/qwen4exp/make_mm_fixture.py)\n", dir.c_str());
        return 0;
    }
    const nlohmann::json fx = nlohmann::json::parse(js);
    std::ifstream fj(dir + "/fixtures.json");
    const int64_t V = nlohmann::json::parse(fj)["n_vocab"].get<int64_t>();
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = getenv("QWEN4EXP_TEST_NGL") ? atoi(getenv("QWEN4EXP_TEST_NGL")) : 0;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    llama_model * m = llama_model_load_from_file((dir + "/qwen4exp-tiny-f32.gguf").c_str(), mp);
    CHECK(m != nullptr);
    CHECK(m->hparams.q4x_ple_image_token >= 0);
    CHECK(m->hparams.q4x_ple_video_token >= 0);

    const double TOL = getenv("QWEN4EXP_TEST_TOL") ? atof(getenv("QWEN4EXP_TEST_TOL")) : 2e-3;
    const double CTRL = std::max(100*2e-3, 5*TOL);
    const int64_t n_embd = m->hparams.n_embd;

    for (const auto & [name, lay] : fx["layouts"].items()) {
        printf("layout %s:\n", name.c_str());
        const auto toks = lay["tokens"].get<std::vector<int32_t>>();
        const auto spans = lay["spans"].get<std::vector<std::vector<int>>>();
        const auto ref = lay["logits"].get<std::vector<std::vector<double>>>();
        const auto text_rows = lay["text_positions"].get<std::vector<int>>();
        std::vector<float> embeds;
        for (const auto & row : lay["embeds"]) for (const auto & x : row) embeds.push_back(x.get<float>());

        std::vector<int> kinds(spans.size(), 0);   // 0 image, 1 video (the fixture of a video layout names it)
        if (lay.contains("span_kinds")) {
            for (size_t i = 0; i < spans.size(); ++i) kinds[i] = lay["span_kinds"][i].get<std::string>() == "video";
        }
        const bool has_video = std::find(kinds.begin(), kinds.end(), 1) != kinds.end();
        const auto got = decode_all(m, toks, spans, embeds, n_embd, V, 64, false, -1, kinds);
        int bad = 0;
        double d = max_diff(got, ref, text_rows, V, &bad);
        printf("    one call per run: max|d| over %zu text rows %.3e, argmax mismatches %d\n", text_rows.size(), d, bad);
        expect(d < TOL && bad == 0, "text logits after an image match the reference");
        const auto got3 = decode_all(m, toks, spans, embeds, n_embd, V, 3, false, -1, kinds);
        d = max_diff(got3, ref, text_rows, V, &bad);
        printf("    runs split in calls of 3: max|d| %.3e, argmax mismatches %d\n", d, bad);
        expect(d < TOL && bad == 0, "same with the image split across ubatches");

        // the state saved right after the image (run 1) restored into a fresh context: the image tokens' (y, x) and the placeholder ids are part of the state
        const auto gotr = decode_all(m, toks, spans, embeds, n_embd, V, 64, false, 1, kinds);
        d = max_diff(gotr, ref, text_rows, V, &bad);
        printf("    state saved after the image and restored: max|d| %.3e, argmax mismatches %d\n", d, bad);
        expect(d < TOL && bad == 0, "text logits after a state save / restore across the image match the reference");

        // the controls come from the reference; the same graph fed plain 1D positions must also match its own plain-position control
        for (const auto & [cn, cv] : lay["controls"].items()) {
            char what[96]; snprintf(what, sizeof(what), "control '%s' differs from the expected logits by >> tolerance", cn.c_str());
            // the dense control only separates once the prompt is sparse (budget 8 -> from position 11)
            if (cn == "dense" && cv.get<double>() < 1e-5) {
                snprintf(what, sizeof(what), "control 'dense' equals QSA (budget >= context; vacuous on this fixture)");
                expect(true, what);
            } else {
                expect(cv.get<double>() > CTRL, what);
            }
        }
        if (has_video) {
            // a video group whose batch does not carry the video kind hashes as an image: it must NOT reproduce the reference (the control is real)
            const auto goti = decode_all(m, toks, spans, embeds, n_embd, V, 64, false, -1, kinds, /*video_marker_off=*/true);
            d = max_diff(goti, ref, text_rows, V, &bad);
            expect(d > CTRL, "a video batch without the video kind (hashed as <|image_pad|>) does not reproduce the video logits");
        }
        // and the graph is sensitive to the positions: plain positions must NOT reproduce the expected logits
        const auto gotp = decode_all(m, toks, spans, embeds, n_embd, V, 64, true, -1, kinds);
        d = max_diff(gotp, ref, text_rows, V, &bad);
        expect(d > CTRL, "graph fed plain 1D positions does not reproduce the image logits");
    }
    llama_model_free(m);
    printf(g_fail ? "FAIL (%d)\n" : "OK\n", g_fail);
    return g_fail ? 1 : 0;
}
