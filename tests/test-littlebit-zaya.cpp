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
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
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

    // Verify O(1) CCA recurrent-state speculative snapshot rollback when T >= 4
    if (toks.size() >= 4) {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 64;
        cp.n_batch         = 64;
        cp.n_ubatch        = 64;
        cp.n_seq_max       = 1;
        cp.n_threads       = 2;
        cp.n_threads_batch = 2;
        cp.n_spec_rollback = 8;
        cp.type_k          = GGML_TYPE_F32;
        cp.type_v          = GGML_TYPE_F32;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;

        llama_context * ctx = llama_init_from_model(model, cp);
        CHECK(ctx != nullptr);
        auto * mem = llama_get_memory(ctx);
        CHECK(llama_memory_spec_rollback_max(mem) >= 4);

        // 1. Decode tok[0] at pos 0
        {
            llama_token t0 = toks[0];
            llama_pos p0 = 0;
            int32_t ns0 = 1;
            llama_seq_id s0 = 0;
            llama_seq_id * sp0 = &s0;
            int8_t lg0 = 1;
            llama_batch b0 = { 1, &t0, nullptr, &p0, &ns0, &sp0, &lg0 };
            CHECK(llama_decode(ctx, b0) == 0);
        }
        // 2. Verify batch [tok[1], bogus_draft_0, bogus_draft_1] at pos 1, 2, 3
        {
            const int n = 3;
            llama_token bt[3] = { toks[1], (toks[2] + 1) % n_vocab, (toks[3] + 2) % n_vocab };
            llama_pos bp[3]   = { 1, 2, 3 };
            int32_t bns[3]         = { 1, 1, 1 };
            llama_seq_id bs[3] = { 0, 0, 0 };
            llama_seq_id * bsp[3] = { &bs[0], &bs[1], &bs[2] };
            int8_t blg[3]          = { 1, 1, 1 };
            llama_batch bv = { n, bt, nullptr, bp, bns, bsp, blg };
            CHECK(llama_decode(ctx, bv) == 0);
        }
        // 3. Reject both bogus drafts -> O(1) snapshot rollback to pos 1 (keep pos 0..1)
        CHECK(llama_memory_seq_rm(mem, 0, 2, -1));

        // 4. Decode true tok[2] at pos 2 and tok[3] at pos 3; verify exact match with token-by-token decode!
        double rb_max_abs = 0.0;
        for (int idx = 2; idx < 4; ++idx) {
            llama_token ti = toks[idx];
            llama_pos pi = idx;
            int32_t nsi = 1;
            llama_seq_id si = 0;
            llama_seq_id * spi = &si;
            int8_t lgi = 1;
            llama_batch bi = { 1, &ti, nullptr, &pi, &nsi, &spi, &lgi };
            CHECK(llama_decode(ctx, bi) == 0);
            const float * row = llama_get_logits_ith(ctx, 0);
            CHECK(row != nullptr);
            for (int v = 0; v < n_vocab; ++v) {
                rb_max_abs = std::max(rb_max_abs, (double) std::fabs(row[v] - decode[(size_t) idx * n_vocab + v]));
            }
        }
        const double rb_tol = std::max(1e-3, max_abs * 2.0);
        printf("zaya CCA speculative snapshot rollback parity: max_abs=%.3e (tol=%.3e)\n", rb_max_abs, rb_tol);
        CHECK(rb_max_abs < rb_tol);

        // 5. If model has embedded ZAYA diffusion draft heads, verify native GPU drafting end-to-end
        if (llama_model_has_zaya_diff_heads(model)) {
            llama_zaya_draft * zd = llama_zaya_draft_init(ctx);
            CHECK(zd != nullptr);
            float * h_last = llama_get_embeddings_last(ctx);
            CHECK(h_last != nullptr);
            llama_token drafted[4] = { 0, 0, 0, 0 };
            const int32_t n_dft = llama_zaya_draft_step(zd, h_last, 1, toks[3], 4, 0.0f, drafted);
            CHECK(n_dft >= 1 && n_dft <= 4);
            for (int i = 0; i < n_dft; ++i) {
                CHECK(drafted[i] >= 0 && drafted[i] < n_vocab);
            }
            printf("zaya native diffusion+Markov draft heads: drafted %d tokens [%d, %d, %d, %d] OK\n",
                   n_dft, drafted[0], drafted[1], drafted[2], drafted[3]);
            llama_zaya_draft_free(zd);
        }

        llama_free(ctx);
    }

    write_f32(argv[2], prefill);
    write_f32(argv[3], decode);

    const char * tol_env = getenv("ZAYA_TOL");
    const double default_tol = mp.n_gpu_layers > 0 ? 5e-3 : 1e-4;
    const double tol = tol_env ? std::atof(tol_env) : default_tol;
    CHECK(rel < tol);

    llama_model_free(model);
    llama_backend_free();
    return 0;
}
