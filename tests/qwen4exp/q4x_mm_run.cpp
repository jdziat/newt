// q4x-mm-run: decode a prompt that contains images through a qwen4exp GGUF on the CPU and write the logits of the last K positions. The image
// tokens are given as an embeddings file (the vision tower output) and fed as embedding batches with the 4-component M-RoPE positions that
// tools/mtmd/mtmd-helper.cpp builds; text runs are token batches. Used by the W8 real-weight comparison against transformers
// (tests/qwen4exp/real/mm_hf_layers.py takes the same mm.json).
//   q4x-mm-run MODEL.gguf TOKENS.txt MM.json OUT_LOGITS.f32 [--n-logits K] [--threads T] [--ubatch N] [--kv f32|f16] [--fa] [--red plain-pos|zero-embeds|eos-id]
//
// --red: a deliberately broken run (the RED half of the comparison): plain-pos feeds 1D positions (the image gets no 2D layout and the following text no
// max(h, w) jump), zero-embeds replaces the image embeddings by zeros, eos-id feeds the image tokens' n-gram ids as EOS (an embeddings batch with no
// placeholder id; needs a GGUF without ple.image_token_id, so it is a no-op here and kept only to document the control that test-qwen4exp-mm runs)
// MM.json: {"spans": [[start, h, w], ...], "embeds": "path to float32 [n_image_tokens, n_embd]"}; TOKENS.txt holds the ids (the placeholder id at the spans).
// A span [start, h, w, 1] is a video temporal patch (W8d): positioned as an image, but its embeddings batch carries LLAMA_POS_KIND_VIDEO (what mtmd-helper sets),
// which the n-gram layer hashes as <|video_pad|>. --red video-as-image drops that kind (the RED control: the video group then hashes as <|image_pad|>).
#include "llama.h"
#include "llama-model.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "CHECK failed %s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s MODEL TOKENS MM.json OUT [--n-logits K] [--threads T] [--ubatch N] [--kv f32|f16] [--fa]\n", argv[0]);
        return 2;
    }
    int K = 16, nt = 16, nub = 512;
    bool fa = false, kv16 = true;
    std::string red;
    for (int i = 5; i < argc; ++i) {
        if (!strcmp(argv[i], "--n-logits") && i + 1 < argc) K = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) nt = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ubatch") && i + 1 < argc) nub = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--kv") && i + 1 < argc) kv16 = strcmp(argv[++i], "f32") != 0;
        else if (!strcmp(argv[i], "--fa")) fa = true;
        else if (!strcmp(argv[i], "--red") && i + 1 < argc) red = argv[++i];
    }
    std::vector<int32_t> toks;
    { std::ifstream f(argv[2]); int v; while (f >> v) toks.push_back(v); }
    const int T = (int) toks.size();
    std::ifstream js(argv[3]);
    const nlohmann::json mm = nlohmann::json::parse(js);
    std::vector<std::vector<int>> spans = mm["spans"].get<std::vector<std::vector<int>>>();
    std::sort(spans.begin(), spans.end());
    std::vector<int> kind_of(toks.size() + 1, 0);   // per token: 1 inside a video group
    for (const auto & s : spans) {
        for (int k = 0; k < s[1]*s[2] && s[0] + k < (int) toks.size(); ++k) kind_of[s[0] + k] = s.size() > 3 && s[3] == 1 ? 1 : 0;
    }

    const bool plain = red == "plain-pos";
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    llama_model * m = llama_model_load_from_file(argv[1], mp);
    CHECK(m);
    const int64_t n_embd = m->hparams.n_embd;
    const int64_t V = llama_vocab_n_tokens(llama_model_get_vocab(m));
    std::vector<float> embeds;
    {
        std::ifstream f(mm["embeds"].get<std::string>(), std::ios::binary | std::ios::ate);
        CHECK(f.good());
        const size_t n = (size_t) f.tellg() / sizeof(float);
        embeds.resize(n);
        f.seekg(0);
        f.read((char *) embeds.data(), n * sizeof(float));
        if (red == "zero-embeds") std::fill(embeds.begin(), embeds.end(), 0.0f);
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = T + 64; cp.n_batch = nub; cp.n_ubatch = nub; cp.n_seq_max = 1;
    cp.n_threads = nt; cp.n_threads_batch = nt;
    cp.type_k = kv16 ? GGML_TYPE_F16 : GGML_TYPE_F32; cp.type_v = cp.type_k;
    cp.flash_attn_type = fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context * ctx = llama_init_from_model(m, cp);
    CHECK(ctx);

    std::vector<float> out((size_t) K*V);
    int cur = 0, emb_row = 0, i = 0;
    auto decode = [&](bool image, int first, int n, int idx0, int h, int w, int n_img_before) {
        std::vector<llama_pos> pos((size_t) 4*n, 0);
        std::vector<int32_t> n_seq(n, 1);
        std::vector<llama_seq_id> seq(n, 0);
        std::vector<llama_seq_id *> seq_ptr(n);
        std::vector<int8_t> logits(n, 0);
        for (int k = 0; k < n; ++k) { seq_ptr[k] = &seq[k]; logits[k] = first + k >= T - K; }
        for (int k = 0; k < n; ++k) {
            if (image && plain) {
                pos[k] = pos[n + k] = pos[2*n + k] = first + k;
            } else if (image) {
                const int idx = idx0 + k;
                pos[k] = cur; pos[n + k] = cur + idx / w; pos[2*n + k] = cur + idx % w;
                pos[3*n + k] = kind_of[first + k] == 1 && red != "video-as-image" ? LLAMA_POS_KIND_VIDEO : LLAMA_POS_KIND_IMAGE;
            } else {
                pos[k] = pos[n + k] = pos[2*n + k] = plain ? first + k : cur + idx0 + k;
            }
        }
        llama_batch b = { n, image ? nullptr : toks.data() + first, image ? embeds.data() + (size_t) (n_img_before + idx0)*n_embd : nullptr,
                               pos.data(), n_seq.data(), seq_ptr.data(), logits.data() };
        CHECK(llama_decode(ctx, b) == 0);
        for (int k = 0; k < n; ++k) {
            if (first + k >= T - K) {
                const float * p = llama_get_logits_ith(ctx, k);
                CHECK(p);
                std::copy(p, p + V, out.begin() + (size_t) (first + k - (T - K))*V);
            }
        }
        (void) h;
    };
    auto text_run = [&](int a, int b) {
        for (int off = 0; off < b - a; off += nub) decode(false, a + off, std::min(nub, b - a - off), off, 0, 0, 0);
        cur += b - a;
    };
    for (const auto & s : spans) {
        const int st = s[0], h = s[1], w = s[2], n = h*w;
        if (st > i) text_run(i, st);
        for (int off = 0; off < n; off += nub) decode(true, st + off, std::min(nub, n - off), off, h, w, emb_row);
        cur += std::max(h, w);
        emb_row += n;
        i = st + n;
    }
    if (i < T) text_run(i, T);
    CHECK((size_t) emb_row*n_embd == embeds.size());
    FILE * fp = fopen(argv[4], "wb");
    fwrite(out.data(), sizeof(float), out.size(), fp);
    fclose(fp);
    printf("decoded %d tokens, %d image tokens, logits of the last %d positions written\n", T, emb_row, K);
    llama_free(ctx);
    llama_model_free(m);
    return 0;
}
