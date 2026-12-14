// End-to-end C++ parity & cache verification harness for LLM_ARCH_INKLING2_LOOP.
// Loads an Inkling-2-Loop GGUF (Dense F32/F16/BF16 or repacked TQ1_58/LittleBit/SE/SpQR/KBVQ),
// runs (1) full prefill, (2) split-chunk prefill + step-by-step cached decode, and
// verifies exact numerical consistency between prefill & cached decode (and against an
// optional PyTorch reference logit file).

#include "llama.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static std::vector<float> eval_sequence(
        llama_model * model,
        const std::vector<llama_token> & tokens,
        const std::vector<int> & chunk_sizes,
        int n_gpu_layers,
        int n_ctx) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx     = n_ctx;
    cparams.n_batch   = std::max<int>(64, (int) tokens.size());
    cparams.n_ubatch  = cparams.n_batch;
    cparams.n_threads = 4;
    cparams.n_threads_batch = 4;
    cparams.offload_kqv = (n_gpu_layers > 0);
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "ERROR: llama_init_from_model failed\n");
        std::exit(2);
    }

    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::vector<float> all_logits;
    all_logits.reserve(tokens.size() * (size_t) n_vocab);

    int pos = 0;
    for (int sz : chunk_sizes) {
        if (sz <= 0) {
            continue;
        }
        llama_batch batch = llama_batch_init(sz, 0, 1);
        batch.n_tokens = sz;
        for (int i = 0; i < sz; ++i) {
            batch.token[i]     = tokens[pos + i];
            batch.pos[i]       = pos + i;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]    = 1;
        }
        const int rc = llama_decode(ctx, batch);
        if (rc != 0) {
            std::fprintf(stderr, "ERROR: llama_decode failed with rc=%d at pos=%d sz=%d\n", rc, pos, sz);
            llama_batch_free(batch);
            llama_free(ctx);
            std::exit(3);
        }
        for (int i = 0; i < sz; ++i) {
            const float * row = llama_get_logits_ith(ctx, i);
            if (!row) {
                std::fprintf(stderr, "ERROR: null logits at pos=%d i=%d\n", pos, i);
                llama_batch_free(batch);
                llama_free(ctx);
                std::exit(4);
            }
            all_logits.insert(all_logits.end(), row, row + n_vocab);
        }
        llama_batch_free(batch);
        pos += sz;
    }

    llama_free(ctx);
    return all_logits;
}

static double max_abs_diff(const std::vector<float> & a, const std::vector<float> & b, size_t * worst_idx = nullptr) {
    if (a.size() != b.size()) {
        std::fprintf(stderr, "ERROR: size mismatch %zu vs %zu\n", a.size(), b.size());
        return 1e30;
    }
    double m = 0.0;
    size_t wi = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            if (worst_idx) {
                *worst_idx = i;
            }
            return 1e30;
        }
        const double d = std::fabs((double) a[i] - (double) b[i]);
        if (d > m) {
            m = d;
            wi = i;
        }
    }
    if (worst_idx) {
        *worst_idx = wi;
    }
    return m;
}

int main(int argc, char ** argv) {
    std::string model_path;
    std::string ref_bin;
    std::vector<llama_token> tokens = { 3, 17, 42, 99, 5, 128, 7, 200, 13, 88, 19, 231 };
    double tol_cache = 1e-4;
    double tol_ref   = 1e-3;
    int n_gpu_layers = 0;
    int n_ctx        = 256;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (a == "--ref" && i + 1 < argc) {
            ref_bin = argv[++i];
        } else if (a == "--tokens" && i + 1 < argc) {
            tokens.clear();
            std::string csv = argv[++i];
            size_t p = 0;
            while (p < csv.size()) {
                size_t q = csv.find(',', p);
                if (q == std::string::npos) {
                    q = csv.size();
                }
                tokens.push_back((llama_token) std::stoi(csv.substr(p, q - p)));
                p = q + 1;
            }
        } else if (a == "--tol" && i + 1 < argc) {
            tol_ref = std::stod(argv[++i]);
        } else if (a == "--tol-cache" && i + 1 < argc) {
            tol_cache = std::stod(argv[++i]);
        } else if (a == "--ngl" && i + 1 < argc) {
            n_gpu_layers = std::stoi(argv[++i]);
        } else if (a == "--ctx" && i + 1 < argc) {
            n_ctx = std::stoi(argv[++i]);
        }
    }

    if (model_path.empty()) {
        std::printf("test-inkling2-loop: no --model provided; skipping fixture test (SKIP)\n");
        return 77;
    }

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;

    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "ERROR: failed to load model %s\n", model_path.c_str());
        return 1;
    }

    const int n_tok = (int) tokens.size();
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    // 1. Full single-batch prefill
    std::vector<float> logits_full = eval_sequence(model, tokens, { n_tok }, n_gpu_layers, n_ctx);

    // 2. Chunked prefill + single-token cached decode (exercises both KV cache and all 48x4 shortconv states!)
    std::vector<int> split_chunks;
    const int prefix = n_tok / 2;
    if (prefix > 0) {
        split_chunks.push_back(prefix);
    }
    for (int t = prefix; t < n_tok; ++t) {
        split_chunks.push_back(1);
    }
    std::vector<float> logits_cached = eval_sequence(model, tokens, split_chunks, n_gpu_layers, n_ctx);

    size_t wi = 0;
    const double diff_cache = max_abs_diff(logits_full, logits_cached, &wi);
    std::printf("C++ full vs cached decode max_abs_diff = %.6e (at tok=%zu, vocab=%zu; got=%.6f vs %.6f)\n",
            diff_cache, wi / (size_t) n_vocab, wi % (size_t) n_vocab, logits_full[wi], logits_cached[wi]);

    int fail = 0;
    if (diff_cache > tol_cache) {
        std::fprintf(stderr, "FAIL: full vs cached diff %.6e > tol %.6e\n", diff_cache, tol_cache);
        fail = 1;
    }

    // 3. Optional PyTorch reference comparison
    if (!ref_bin.empty()) {
        std::ifstream f(ref_bin, std::ios::binary);
        if (!f) {
            std::fprintf(stderr, "ERROR: cannot open ref file %s\n", ref_bin.c_str());
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
        std::vector<float> ref(logits_full.size());
        f.read(reinterpret_cast<char *>(ref.data()), (std::streamsize) (ref.size() * sizeof(float)));
        if (!f) {
            std::fprintf(stderr, "ERROR: short read on ref file %s\n", ref_bin.c_str());
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }

        size_t wr = 0;
        const double diff_ref_full = max_abs_diff(logits_full, ref, &wr);
        std::printf("C++ full   vs PyTorch ref max_abs_diff = %.6e (at tok=%zu, vocab=%zu; cpp=%.6f pt=%.6f)\n",
                diff_ref_full, wr / (size_t) n_vocab, wr % (size_t) n_vocab, logits_full[wr], ref[wr]);

        size_t wrc = 0;
        const double diff_ref_cached = max_abs_diff(logits_cached, ref, &wrc);
        std::printf("C++ cached vs PyTorch ref max_abs_diff = %.6e (at tok=%zu, vocab=%zu; cpp=%.6f pt=%.6f)\n",
                diff_ref_cached, wrc / (size_t) n_vocab, wrc % (size_t) n_vocab, logits_cached[wrc], ref[wrc]);

        if (diff_ref_full > tol_ref || diff_ref_cached > tol_ref) {
            std::fprintf(stderr, "FAIL: PyTorch parity diff exceeds tol %.6e\n", tol_ref);
            fail = 1;
        }
    }

    llama_model_free(model);
    llama_backend_free();
    if (!fail) {
        std::printf("PASS: test-inkling2-loop\n");
    }
    return fail;
}
