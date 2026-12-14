// ZAYA1.5 (`zaya`) + LittleBit GGUF end-to-end C++ verification harness:
//   Usage: test-littlebit-zaya <model.gguf> <out_prefill.bin> <out_decode.bin> <tok0> <tok1> ...
// Loads a `zaya` GGUF (dense OR LittleBit), runs BOTH full-sequence prefill AND token-by-token
// cached decode (verifying exact CCA conv_state & delayed-V recurrent cache parity!), and dumps
// FP32 [T, V] logits for direct parity checks against PyTorch `ZayaForCausalLM`.
#include "llama.h"
#include "llama-arch.h"
#include "llama-model.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); exit(1); } } while (0)

static std::vector<float> run_zaya(llama_model * model, const std::vector<llama_token> & toks, bool token_by_token) {
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const int T = (int) toks.size();

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = std::max(64, T * 2);
    cp.n_batch         = std::max(64, T * 2);
    cp.n_ubatch        = std::max(64, T * 2);
    cp.n_seq_max       = 1;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    cp.type_k          = GGML_TYPE_F32;
    cp.type_v          = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;

    llama_context * ctx = llama_init_from_model(model, cp);
    CHECK(ctx != nullptr);

    std::vector<float> out((size_t) T * n_vocab);

    auto run_chunk = [&](int first, int n) {
        std::vector<llama_token>   tok(n);
        std::vector<llama_pos>     pos(n);
        std::vector<int32_t>            ns(n, 1);
        std::vector<llama_seq_id>  seq(n, 0);
        std::vector<llama_seq_id *> sp(n);
        std::vector<int8_t>             lg(n, 1);
        for (int i = 0; i < n; ++i) {
            tok[i] = toks[first + i];
            pos[i] = first + i;
            sp[i]  = &seq[i];
        }
        llama_batch b = { n, tok.data(), nullptr, pos.data(), ns.data(), sp.data(), lg.data() };
        CHECK(llama_decode(ctx, b) == 0);
        for (int i = 0; i < n; ++i) {
            const float * row = llama_get_logits_ith(ctx, i);
            CHECK(row != nullptr);
            memcpy(&out[(size_t) (first + i) * n_vocab], row, (size_t) n_vocab * sizeof(float));
        }
    };

    if (!token_by_token) {
        run_chunk(0, T);
    } else {
        for (int i = 0; i < T; ++i) {
            run_chunk(i, 1);
        }
    }

    llama_free(ctx);
    return out;
}

static void write_f32(const char * path, const std::vector<float> & data) {
    FILE * f = fopen(path, "wb");
    CHECK(f != nullptr);
    CHECK(fwrite(data.data(), sizeof(float), data.size(), f) == data.size());
    fclose(f);
}

int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "Usage: %s <model.gguf> <out_prefill.bin> <out_decode.bin> <tok0> [tok1 ...]\n", argv[0]);
        return 2;
    }

    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.use_mmap = false;
    const char * ngl_env = getenv("ZAYA_NGL");
    mp.n_gpu_layers = ngl_env ? std::atoi(ngl_env) : 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    CHECK(model != nullptr);
    CHECK(model->arch == LLM_ARCH_ZAYA);

    std::vector<llama_token> toks;
    for (int i = 4; i < argc; ++i) {
        toks.push_back((llama_token) std::atoi(argv[i]));
    }

    const std::vector<float> prefill = run_zaya(model, toks, false);
    const std::vector<float> decode  = run_zaya(model, toks, true);

    double max_abs = 0.0, max_ref = 0.0, dot = 0.0, n1 = 0.0, n2 = 0.0;
    for (size_t i = 0; i < prefill.size(); ++i) {
        CHECK(std::isfinite(prefill[i]) && std::isfinite(decode[i]));
        max_abs = std::max(max_abs, (double) std::fabs(prefill[i] - decode[i]));
        max_ref = std::max(max_ref, (double) std::fabs(prefill[i]));
        dot += (double) prefill[i] * (double) decode[i];
        n1  += (double) prefill[i] * (double) prefill[i];
        n2  += (double) decode[i]  * (double) decode[i];
    }
    const double cos_sim = dot / std::max(std::sqrt(n1 * n2), 1e-12);
    const double rel = max_abs / std::max(max_ref, 1e-12);
    printf("zaya prefill vs token-by-token decode: cos=%.7f max_abs=%.3e rel=%.3e (T=%zu)\n", cos_sim, max_abs, rel, toks.size());

    write_f32(argv[2], prefill);
    write_f32(argv[3], decode);

    const char * tol_env = getenv("ZAYA_TOL");
    const double tol = tol_env ? std::atof(tol_env) : 1e-4;
    CHECK(rel < tol);

    llama_model_free(model);
    llama_backend_free();
    return 0;
}
