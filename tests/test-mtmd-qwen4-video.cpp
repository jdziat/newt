// Qwen4 video input through mtmd (W8d): the prompt expansion and the frame preprocessing against the cases tests/qwen4exp/vision/video_cases.py derives from the
// HF code (smart_resize, replace_video_token / _calculate_timestamps, token-space splice).
//   Q4V_TEST_TEXT   = a Qwen4 text GGUF (its vocabulary and width are used: the tiny fixture of tests/qwen4exp/make_fixtures.py works)
//   Q4V_TEST_MMPROJ = the matching Qwen4 mmproj GGUF, Q4V_TEST_CASES = video_cases.json written for that tower's patch / merge sizes
// Prints SKIP when one is missing. Q4V_TEST_RED=1 is the RED half: the clips are tokenized at half the frame rate, which MUST make the comparison fail.
#include "clip.h"
#include "clip-impl.h"
#include "mtmd.h"
#include "llama.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

static int g_fail = 0;
static void expect(bool ok, const std::string & what) {
    printf("  %-90s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) g_fail++;
}

static std::vector<llama_token> tok(const llama_vocab * v, const std::string & s) {
    std::vector<llama_token> out(s.size() + 8);
    int n = llama_tokenize(v, s.data(), (int) s.size(), out.data(), (int) out.size(), /*add_special=*/false, /*parse_special=*/true);
    if (n < 0) {
        out.resize(-n);
        n = llama_tokenize(v, s.data(), (int) s.size(), out.data(), (int) out.size(), false, true);
    }
    out.resize(n);
    return out;
}

int main() {
    const char * text = getenv("Q4V_TEST_TEXT"), * mmproj = getenv("Q4V_TEST_MMPROJ"), * cases_f = getenv("Q4V_TEST_CASES");
    if (!text || !mmproj || !cases_f) {
        printf("test-mtmd-qwen4-video: SKIP (Q4V_TEST_TEXT, Q4V_TEST_MMPROJ, Q4V_TEST_CASES not set)\n");
        return 0;
    }
    const bool red = getenv("Q4V_TEST_RED") != nullptr;
    std::ifstream cf(cases_f);
    if (!cf.good()) {
        printf("test-mtmd-qwen4-video: SKIP (no %s)\n", cases_f);
        return 0;
    }
    const nlohmann::json js = nlohmann::json::parse(cf);

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.use_mmap = false;
    llama_model * model = llama_model_load_from_file(text, mp);
    if (!model) { fprintf(stderr, "cannot load %s\n", text); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    mtmd_context_params cp = mtmd_context_params_default();
    cp.use_gpu = false;
    cp.warmup  = false;
    mtmd_context * ctx = mtmd_init_from_file(mmproj, model, cp);
    if (!ctx) { fprintf(stderr, "cannot load %s\n", mmproj); return 1; }
    expect(mtmd_support_video(ctx), "the Qwen4 tower reports video support");

    // argument validation of the bitmap
    {
        std::vector<unsigned char> px(8 * 8 * 3 * 4, 7);
        mtmd_bitmap * ok = mtmd_bitmap_init_from_video(8, 8, 4, px.data(), 2.0f, nullptr);
        expect(ok && mtmd_bitmap_is_video(ok) && mtmd_bitmap_get_n_frames(ok) == 4 && mtmd_bitmap_get_fps(ok) == 2.0f, "a 4-frame bitmap is a video");
        mtmd_bitmap_free(ok);
        expect(mtmd_bitmap_init_from_video(8, 8, 1, px.data(), 2.0f, nullptr) == nullptr, "one frame is not a clip");
        expect(mtmd_bitmap_init_from_video(8, 8, 4, px.data(), 0.0f, nullptr) == nullptr, "fps 0 is refused");
        expect(mtmd_bitmap_init_from_video(8, 8, 4, px.data(), NAN, nullptr) == nullptr, "fps NaN is refused");
        const int64_t dec[4] = {0, 5, 3, 9};
        expect(mtmd_bitmap_init_from_video(8, 8, 4, px.data(), 2.0f, dec) == nullptr, "decreasing frame indices are refused");
        expect(mtmd_bitmap_init_from_video(8, 8, MTMD_VIDEO_MAX_FRAMES + 1, px.data(), 2.0f, nullptr) == nullptr, "more than MTMD_VIDEO_MAX_FRAMES frames are refused");
        expect(mtmd_bitmap_init_from_video(1 << 20, 1 << 20, 2, px.data(), 2.0f, nullptr) == nullptr, "a clip of absurd size is refused before any allocation");
    }

    int n_cases = 0;
    for (const auto & c : js["cases"]) {
        const std::string name = c["name"].get<std::string>();
        printf("case %s:\n", name.c_str());
        const int n = c["n_frames"].get<int>(), w = c["width"].get<int>(), h = c["height"].get<int>();
        float fps = c["fps"].get<float>();
        if (red) fps *= 0.5f;
        std::vector<int64_t> idx;
        if (!c["frame_indices"].is_null()) idx = c["frame_indices"].get<std::vector<int64_t>>();

        // the target size is the HF smart_resize (plus the runtime group cap) of the clip
        const auto tgt = c["target"].get<std::vector<int>>();
        const clip_image_size sz = clip_video_target_size(mtmd_get_clip_ctx_v(ctx), (size_t) n, w, h);
        expect(sz.width == tgt[0] && sz.height == tgt[1], "target size " + std::to_string(sz.width) + "x" + std::to_string(sz.height) + " == HF " + std::to_string(tgt[0]) + "x" + std::to_string(tgt[1]));

        std::vector<unsigned char> px((size_t) n * w * h * 3);
        for (size_t i = 0; i < px.size(); ++i) px[i] = (unsigned char) ((i * 2654435761u) >> 13);
        mtmd_bitmap * bm = mtmd_bitmap_init_from_video(w, h, n, px.data(), fps, idx.empty() ? nullptr : idx.data());
        if (!bm) { expect(false, "bitmap"); continue; }
        mtmd_bitmap_set_id(bm, "clip");

        const std::string prompt = std::string("a ") + mtmd_default_marker() + " b";
        mtmd_input_text it = { prompt.c_str(), /*add_special=*/false, /*parse_special=*/true };
        mtmd_input_chunks * chunks = mtmd_input_chunks_init();
        const mtmd_bitmap * bms[1] = { bm };
        const int32_t rc = mtmd_tokenize(ctx, chunks, &it, bms, 1);
        expect(rc == 0, "mtmd_tokenize succeeds");
        if (rc != 0) { mtmd_input_chunks_free(chunks); mtmd_bitmap_free(bm); continue; }

        // chunk layout: text "a " + segment 0, (image, text segment) per group ... , segment last + " b"
        const int G = c["n_groups"].get<int>();
        const auto segs = c["segments"].get<std::vector<std::string>>();
        bool layout_ok = mtmd_input_chunks_size(chunks) == (size_t) (2*G + 1);
        std::vector<std::string> seg_expect = segs;
        seg_expect[0]     = "a " + seg_expect[0];
        seg_expect.back() = seg_expect.back() + " b";
        bool vocab_blind = false;
        bool text_ok = layout_ok, grid_ok = layout_ok, pos_ok = layout_ok, id_ok = layout_ok;
        for (size_t k = 0; layout_ok && k < mtmd_input_chunks_size(chunks); ++k) {
            const mtmd_input_chunk * ch = mtmd_input_chunks_get(chunks, k);
            if (k % 2 == 0) {
                size_t nt = 0;
                const llama_token * t = mtmd_input_chunk_get_tokens_text(ch, &nt);
                const auto want = tok(vocab, seg_expect[k / 2]);
                // the comparison is vacuous when the vocabulary cannot tell two timestamps apart (the tiny fixture without Q4X_FULL_ALPHABET has no digits): the
                // segment must tokenize differently from the same segment with another digit
                std::string other = seg_expect[k / 2];
                for (char & ch : other) { if (ch >= '0' && ch <= '9') ch = (char) ('0' + (ch - '0' + 1) % 10); }
                if (other != seg_expect[k / 2] && tok(vocab, other) == want) { vocab_blind = true; }
                text_ok = text_ok && mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_TEXT && nt == want.size() && std::equal(want.begin(), want.end(), t);
            } else {
                const mtmd_image_tokens * im = mtmd_input_chunk_get_tokens_image(ch);
                grid_ok = grid_ok && im && mtmd_image_tokens_is_video(im) && (int) (mtmd_image_tokens_get_nx(im) * mtmd_image_tokens_get_ny(im)) == c["tokens_per_group"].get<int>()
                          && mtmd_input_chunk_get_n_tokens(ch) == (size_t) c["tokens_per_group"].get<int>();
                // one temporal position per group, like an image: max(nx, ny)
                pos_ok = pos_ok && (size_t) mtmd_input_chunk_get_n_pos(ch) == std::max(mtmd_image_tokens_get_nx(im), mtmd_image_tokens_get_ny(im));
                id_ok = id_ok && std::string(mtmd_input_chunk_get_id(ch)) == std::string("clip:") + std::to_string(k / 2);
            }
        }
        expect(layout_ok, std::to_string(2*G + 1) + " chunks: text, then (video group, text) per temporal patch");
        expect(!vocab_blind, "the vocabulary distinguishes the timestamps (else the text check proves nothing: build the fixture with Q4X_FULL_ALPHABET=1)");
        expect(text_ok, "the text between the groups is the HF token-space expansion (timestamps and vision delimiters)");
        expect(grid_ok, "every group is a video image chunk of the HF token count");
        expect(pos_ok, "n_pos of a group is max(nx, ny) (the image rule: t is constant)");
        expect(id_ok, "every group has its own id (clip:<g>)");
        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(bm);
        ++n_cases;
    }

    // frames the processor rejects, and a one-frame "video" built by hand: the tokenizer fails (2), it does not crash
    {
        std::vector<unsigned char> px(1000 * 4 * 3 * 2, 9);
        mtmd_bitmap * bm = mtmd_bitmap_init_from_video(1000, 4, 2, px.data(), 2.0f, nullptr);   // 1000 x 4: scaled to 2000 x 8 (side < factor), aspect 250 -> the HF smart_resize raises
        const std::string prompt = std::string(mtmd_default_marker());
        mtmd_input_text it = { prompt.c_str(), false, true };
        mtmd_input_chunks * chunks = mtmd_input_chunks_init();
        const mtmd_bitmap * bms[1] = { bm };
        expect(bm && mtmd_tokenize(ctx, chunks, &it, bms, 1) == 2, "an aspect ratio over 200 is an error (2), as in the HF processor");
        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(bm);
    }

    mtmd_free(ctx);
    llama_model_free(model);
    printf("%d cases: %s\n", n_cases, g_fail ? "FAIL" : "OK");
    return g_fail ? 1 : 0;
}
