// Stage 5: JetSpec++ Causal Parallel Tree Drafter Distillation Pipeline
// (`llama-jetspec-train`)
//
// Distills a JetSpec++ causal parallel tree drafter targeting Qwen4-35B-A3B
// (configurable for Inkling-2-Mini & NemoChonk-95B) using:
//   - Fused multi-layer target hidden states [n_fusion_layers * d_tgt] -> d_draft
//   - Top-K KL divergence loss over parallel block logits
//   - Intra-block self-refinement auxiliary loss
//   - Inter-block foresight hidden-state consistency MSE loss
//   - Standard GGUF export + immediate reload verification & JSON metrics report

#include "llama-jetspec.h"
#include "common.h"
#include "llama.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

using json = nlohmann::json;

namespace {

struct jetspec_train_opts {
    std::string target_preset    = "qwen4-35b-a3b";
    std::string target_model     = "";
    std::string train_text       = "";
    std::string output_gguf      = "jetspec-qwen4-35b-a3b.gguf";
    std::string report_json      = "";
    int32_t     d_tgt            = -1;
    int32_t     d_draft          = -1;
    int32_t     n_vocab          = -1;
    int32_t     n_fusion_layers  = 3;
    int32_t     block_size       = 8;
    int32_t     n_refine_steps   = 2;
    int32_t     top_k            = 32;
    int32_t     steps            = 64;
    int32_t     n_ctx            = 512;
    int32_t     ngl              = 99;
    float       lr               = 2e-3f;
    float       lambda_refine    = 0.5f;
    float       lambda_foresight = 0.25f;
    uint64_t    seed             = 42;
    bool        synthetic_calib  = false;
};

struct train_sample {
    int32_t              id_last = 0;
    std::vector<float>   target_layers;       // [n_fusion_layers * d_tgt]
    std::vector<float>   next_target_layers;  // optional [n_fusion_layers * d_tgt]
    std::vector<int32_t> topk_ids;            // [block_size * top_k]
    std::vector<float>   topk_probs;          // [block_size * top_k]
};

static void print_usage() {
    std::fprintf(stderr,
        "Usage: llama-jetspec-train [options]\n"
        "\nTarget & Architecture:\n"
        "  --target-preset <name>     Preset: qwen4-35b-a3b (default), inkling-2-mini, nemochonk-95b, tiny-test\n"
        "  -m, --model <gguf>         Target GGUF model for live hidden-state & Top-K logit distillation\n"
        "  --train-text <path>        Training corpus text/JSONL for live distillation\n"
        "  --synthetic-calib          Use deterministic synthetic teacher blocks (for CI / smoke validation)\n"
        "\nJetSpec++ Hyperparameters:\n"
        "  --d-tgt <N>                Override target hidden dimension\n"
        "  --d-draft <N>              Override draft hidden dimension\n"
        "  --n-vocab <N>              Override draft vocab size\n"
        "  --fusion-layers <N>        Tapped target layers (default: 3)\n"
        "  --block-size <N>           Parallel block size K (default: 8)\n"
        "  --refine-steps <N>         Intra-block self-refinement steps (default: 2)\n"
        "  --top-k <N>                Teacher Top-K KL support size (default: 32)\n"
        "  --steps <N>                AdamW distillation steps (default: 64)\n"
        "  --lr <F>                   Learning rate (default: 2e-3)\n"
        "  --lambda-refine <F>        Self-refinement KL weight (default: 0.5)\n"
        "  --lambda-foresight <F>     Inter-block foresight MSE weight (default: 0.25)\n"
        "  --seed <N>                 Deterministic RNG seed (default: 42)\n"
        "\nOutputs:\n"
        "  -o, --output <path.gguf>   Output JetSpec++ GGUF drafter file\n"
        "  --report-json <path>       Optional JSON metrics report\n");
}

static bool extract_live_teacher_samples(
        const jetspec_train_opts  & opts,
        llama_jetspec_config & cfg,
        std::vector<train_sample> & out_samples) {
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = opts.ngl;

    llama_model * model = llama_model_load_from_file(opts.target_model.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "stage5-jetspec: failed to load target model '%s'\n", opts.target_model.c_str());
        return false;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_embd = llama_model_n_embd(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    const int32_t n_layer = llama_model_n_layer(model);

    cfg.d_tgt   = n_embd;
    cfg.n_vocab = n_vocab;

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx   = (uint32_t) std::max<int32_t>(opts.n_ctx, cfg.block_size * 4);
    cparams.n_batch = cparams.n_ctx;
    cparams.embeddings = true;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "stage5-jetspec: failed to init target context\n");
        llama_model_free(model);
        return false;
    }

    // Tap early, middle, and late layers matching EAGLE-3 / JetSpec++ fusion.
    const int32_t tap_layers[3] = {
        std::max<int32_t>(0, n_layer / 4),
        std::max<int32_t>(0, n_layer / 2),
        std::max<int32_t>(0, n_layer - 2),
    };
    const int32_t n_tap = std::min<int32_t>(cfg.n_fusion_layers, 3);
    for (int32_t t = 0; t < n_tap; ++t) {
        llama_set_embeddings_layer_inp(ctx, (uint32_t) tap_layers[t], true);
    }

    std::string text;
    if (!opts.train_text.empty()) {
        std::ifstream fin(opts.train_text);
        std::ostringstream ss;
        ss << fin.rdbuf();
        text = ss.str();
    }
    if (text.empty()) {
        text = "The quick brown fox jumps over the lazy dog while computing causal parallel tree drafts.";
    }

    std::vector<llama_token> toks(text.size() + 64u);
    int32_t n_tok = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), toks.data(), (int32_t) toks.size(), true, false);
    if (n_tok < 0) {
        toks.resize((size_t)(-n_tok));
        n_tok = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), toks.data(), (int32_t) toks.size(), true, false);
    }
    if (n_tok <= 0) {
        std::fprintf(stderr, "stage5-jetspec: tokenization failed (rc=%d)\n", n_tok);
        llama_free(ctx);
        llama_model_free(model);
        return false;
    }
    toks.resize((size_t) n_tok);
    const int32_t usable = std::min<int32_t>((int32_t) toks.size(), (int32_t) cparams.n_ctx - 1);
    if ((int32_t) toks.size() > usable) {
        std::fprintf(stderr, "stage5-jetspec: truncating corpus from %zu to %d tokens (n_ctx=%u)\n",
                     toks.size(), usable, cparams.n_ctx);
    }
    if (usable <= cfg.block_size + 2) {
        std::fprintf(stderr, "stage5-jetspec: corpus too short (%d tokens) for block_size=%d\n", usable, cfg.block_size);
        llama_free(ctx);
        llama_model_free(model);
        return false;
    }

    common_batch batch(ctx);
    for (int32_t i = 0; i < usable; ++i) {
        batch.add(toks[(size_t) i], i, 0, true);
    }

    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
        std::fprintf(stderr, "stage5-jetspec: llama_process failed on teacher corpus\n");
        llama_free(ctx);
        llama_model_free(model);
        return false;
    }

    const int32_t K    = cfg.block_size;
    const int32_t topk = std::min<int32_t>(opts.top_k, n_vocab);
    std::vector<std::pair<float, int32_t>> rank_buf((size_t) n_vocab);

    const int32_t max_anchors = std::min<int32_t>(usable - K - 1, std::max<int32_t>(opts.steps, 32));
    for (int32_t a = 0; a < max_anchors; ++a) {
        train_sample smp;
        smp.id_last = toks[(size_t) a];
        smp.target_layers.assign((size_t) cfg.n_fusion_layers * (size_t) n_embd, 0.0f);
        for (int32_t t = 0; t < cfg.n_fusion_layers; ++t) {
            const float * lptr = (t < n_tap)
                ? llama_get_embeddings_layer_inp(ctx, (uint32_t) tap_layers[t])
                : llama_get_embeddings_ith(ctx, a);
            if (lptr) {
                const float * row = (t < n_tap) ? (lptr + (size_t) a * (size_t) n_embd) : lptr;
                std::memcpy(smp.target_layers.data() + (size_t) t * (size_t) n_embd, row, (size_t) n_embd * sizeof(float));
            }
        }

        if (a + K < usable) {
            smp.next_target_layers.assign((size_t) cfg.n_fusion_layers * (size_t) n_embd, 0.0f);
            for (int32_t t = 0; t < cfg.n_fusion_layers; ++t) {
                const float * lptr = (t < n_tap)
                    ? llama_get_embeddings_layer_inp(ctx, (uint32_t) tap_layers[t])
                    : llama_get_embeddings_ith(ctx, a + K);
                if (lptr) {
                    const float * row = (t < n_tap) ? (lptr + (size_t) (a + K) * (size_t) n_embd) : lptr;
                    std::memcpy(smp.next_target_layers.data() + (size_t) t * (size_t) n_embd, row, (size_t) n_embd * sizeof(float));
                }
            }
        }

        smp.topk_ids.resize((size_t) K * (size_t) topk);
        smp.topk_probs.resize((size_t) K * (size_t) topk);
        bool sample_ok = true;
        for (int32_t s = 0; s < K; ++s) {
            const float * logits = llama_get_logits_ith(ctx, a + s);
            if (!logits) {
                sample_ok = false;
                break;
            }
            for (int32_t v = 0; v < n_vocab; ++v) {
                rank_buf[(size_t) v] = { logits[v], v };
            }
            std::partial_sort(rank_buf.begin(), rank_buf.begin() + topk, rank_buf.end(),
                [](const auto & x, const auto & y) { return x.first > y.first; });
            const float max_l = rank_buf[0].first;
            double sum = 0.0;
            for (int32_t k = 0; k < topk; ++k) {
                const float e = std::exp(rank_buf[(size_t) k].first - max_l);
                smp.topk_ids[(size_t) s * (size_t) topk + (size_t) k]   = rank_buf[(size_t) k].second;
                smp.topk_probs[(size_t) s * (size_t) topk + (size_t) k] = e;
                sum += (double) e;
            }
            const float inv = (sum > 0.0) ? (float) (1.0 / sum) : 0.0f;
            for (int32_t k = 0; k < topk; ++k) {
                smp.topk_probs[(size_t) s * (size_t) topk + (size_t) k] *= inv;
            }
        }
        if (sample_ok) {
            out_samples.push_back(std::move(smp));
        }
    }

    llama_free(ctx);
    llama_model_free(model);
    return !out_samples.empty();
}

static void build_synthetic_teacher_samples(
        const llama_jetspec_config & cfg,
        int32_t                           top_k,
        int32_t                           n_samples,
        uint64_t                          seed,
        std::vector<train_sample>       & out_samples) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    const int32_t d_in = cfg.n_fusion_layers * cfg.d_tgt;
    const int32_t K    = cfg.block_size;
    const int32_t V    = cfg.n_vocab;
    const int32_t tk   = std::min<int32_t>(top_k, V);

    out_samples.clear();
    out_samples.reserve((size_t) n_samples);

    for (int32_t i = 0; i < n_samples; ++i) {
        train_sample smp;
        smp.id_last = i % V;
        smp.target_layers.resize((size_t) d_in);
        smp.next_target_layers.resize((size_t) d_in);
        for (int32_t j = 0; j < d_in; ++j) {
            smp.target_layers[(size_t) j]      = nd(rng);
            smp.next_target_layers[(size_t) j] = 0.7f * smp.target_layers[(size_t) j] + 0.3f * nd(rng);
        }

        smp.topk_ids.resize((size_t) K * (size_t) tk);
        smp.topk_probs.resize((size_t) K * (size_t) tk);
        for (int32_t s = 0; s < K; ++s) {
            const int32_t base_tok = (smp.id_last + s * 3 + 1) % V;
            double sum = 0.0;
            for (int32_t k = 0; k < tk; ++k) {
                const int32_t tok = (base_tok + k) % V;
                const float p = std::exp(-1.2f * (float) k);
                smp.topk_ids[(size_t) s * (size_t) tk + (size_t) k]   = tok;
                smp.topk_probs[(size_t) s * (size_t) tk + (size_t) k] = p;
                sum += (double) p;
            }
            const float inv = (float) (1.0 / sum);
            for (int32_t k = 0; k < tk; ++k) {
                smp.topk_probs[(size_t) s * (size_t) tk + (size_t) k] *= inv;
            }
        }
        out_samples.push_back(std::move(smp));
    }
}

} // anonymous namespace

int main(int argc, char ** argv) {
    jetspec_train_opts opts;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char * flag) -> const char * {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "stage5-jetspec: missing value for %s\n", flag);
                std::exit(1);
            }
            return argv[++i];
        };

        auto parse_i32 = [&](const char * flag) -> int32_t {
            const char * s = need(flag);
            char * endp = nullptr;
            const long v = std::strtol(s, &endp, 10);
            if (!endp || endp == s || *endp != '\0') {
                std::fprintf(stderr, "stage5-jetspec: invalid integer for %s: '%s'\n", flag, s);
                std::exit(1);
            }
            return static_cast<int32_t>(v);
        };
        auto parse_f32 = [&](const char * flag) -> float {
            const char * s = need(flag);
            char * endp = nullptr;
            const float v = std::strtof(s, &endp);
            if (!endp || endp == s || *endp != '\0' || !std::isfinite(v)) {
                std::fprintf(stderr, "stage5-jetspec: invalid float for %s: '%s'\n", flag, s);
                std::exit(1);
            }
            return v;
        };
        auto parse_u64 = [&](const char * flag) -> uint64_t {
            const char * s = need(flag);
            char * endp = nullptr;
            const unsigned long long v = std::strtoull(s, &endp, 10);
            if (!endp || endp == s || *endp != '\0') {
                std::fprintf(stderr, "stage5-jetspec: invalid unsigned integer for %s: '%s'\n", flag, s);
                std::exit(1);
            }
            return static_cast<uint64_t>(v);
        };

        if (a == "-h" || a == "--help") {
            print_usage();
            return 0;
        } else if (a == "--target-preset") {
            opts.target_preset = need("--target-preset");
        } else if (a == "-m" || a == "--model") {
            opts.target_model = need("--model");
        } else if (a == "--train-text") {
            opts.train_text = need("--train-text");
        } else if (a == "-o" || a == "--output") {
            opts.output_gguf = need("--output");
        } else if (a == "--report-json") {
            opts.report_json = need("--report-json");
        } else if (a == "--d-tgt") {
            opts.d_tgt = parse_i32("--d-tgt");
        } else if (a == "--d-draft") {
            opts.d_draft = parse_i32("--d-draft");
        } else if (a == "--n-vocab") {
            opts.n_vocab = parse_i32("--n-vocab");
        } else if (a == "--fusion-layers") {
            opts.n_fusion_layers = parse_i32("--fusion-layers");
        } else if (a == "--block-size") {
            opts.block_size = parse_i32("--block-size");
        } else if (a == "--refine-steps") {
            opts.n_refine_steps = parse_i32("--refine-steps");
        } else if (a == "--top-k") {
            opts.top_k = parse_i32("--top-k");
        } else if (a == "--steps") {
            opts.steps = parse_i32("--steps");
        } else if (a == "--lr") {
            opts.lr = parse_f32("--lr");
        } else if (a == "--lambda-refine") {
            opts.lambda_refine = parse_f32("--lambda-refine");
        } else if (a == "--lambda-foresight") {
            opts.lambda_foresight = parse_f32("--lambda-foresight");
        } else if (a == "--seed") {
            opts.seed = parse_u64("--seed");
        } else if (a == "--synthetic-calib") {
            opts.synthetic_calib = true;
        } else {
            std::fprintf(stderr, "stage5-jetspec: unknown option '%s'\n", a.c_str());
            print_usage();
            return 1;
        }
    }

    llama_jetspec_config cfg = llama_jetspec_config_preset(opts.target_preset.c_str());
    if (opts.d_tgt > 0)           cfg.d_tgt           = opts.d_tgt;
    if (opts.d_draft > 0)         cfg.d_draft         = opts.d_draft;
    if (opts.n_vocab > 0)         cfg.n_vocab         = opts.n_vocab;
    if (opts.n_fusion_layers > 0) cfg.n_fusion_layers = opts.n_fusion_layers;
    if (opts.block_size > 0)      cfg.block_size      = opts.block_size;
    if (opts.n_refine_steps >= 0) cfg.n_refine_steps  = opts.n_refine_steps;

    std::vector<train_sample> samples;
    if (!opts.target_model.empty() && !opts.synthetic_calib) {
        if (!extract_live_teacher_samples(opts, cfg, samples)) {
            return 1;
        }
    } else {
        if (opts.target_model.empty() && !opts.synthetic_calib) {
            std::fprintf(stderr, "stage5-jetspec: pass -m <target.gguf> or --synthetic-calib\n");
            return 1;
        }
        build_synthetic_teacher_samples(cfg, opts.top_k, std::max<int32_t>(8, opts.steps / 2), opts.seed, samples);
    }

    llama_jetspec_model * model = llama_jetspec_create(&cfg, opts.seed);
    if (!model) {
        std::fprintf(stderr, "stage5-jetspec: failed to initialize JetSpec++ model\n");
        return 1;
    }

    const int32_t top_k = std::min<int32_t>(opts.top_k, cfg.n_vocab);
    const auto t0 = std::chrono::steady_clock::now();

    llama_jetspec_train_metrics first_m{};
    llama_jetspec_train_metrics last_m{};

    for (int32_t step = 0; step < opts.steps; ++step) {
        const auto & smp = samples[(size_t) step % samples.size()];
        llama_jetspec_train_metrics m{};
        if (!llama_jetspec_train_step(
                model,
                smp.id_last,
                smp.target_layers.data(),
                smp.topk_ids.data(),
                smp.topk_probs.data(),
                top_k,
                smp.next_target_layers.empty() ? nullptr : smp.next_target_layers.data(),
                opts.lr,
                opts.lambda_refine,
                opts.lambda_foresight,
                &m)) {
            std::fprintf(stderr, "stage5-jetspec: train step %d failed\n", step);
            llama_jetspec_destroy(model);
            return 1;
        }
        if (step == 0) first_m = m;
        last_m = m;

        if (step == 0 || (step + 1) % std::max<int32_t>(1, opts.steps / 4) == 0 || step + 1 == opts.steps) {
            std::printf("step %4d/%d | kl_unref=%.4f kl_ref=%.4f fore_mse=%.4f top1=%.3f total=%.4f\n",
                        step + 1, opts.steps,
                        m.kl_loss_unrefined, m.kl_loss_refined,
                        m.foresight_mse, m.top1_acc_refined, m.total_loss);
        }
    }

    if (!llama_jetspec_save_gguf(model, opts.output_gguf.c_str())) {
        std::fprintf(stderr, "stage5-jetspec: failed to save GGUF '%s'\n", opts.output_gguf.c_str());
        llama_jetspec_destroy(model);
        return 1;
    }

    // Immediate GGUF round-trip verification.
    llama_jetspec_model * reloaded = llama_jetspec_load_gguf(opts.output_gguf.c_str());
    if (!reloaded) {
        std::fprintf(stderr, "stage5-jetspec: GGUF round-trip reload failed for '%s'\n", opts.output_gguf.c_str());
        llama_jetspec_destroy(model);
        return 1;
    }
    llama_jetspec_destroy(reloaded);
    llama_jetspec_destroy(model);

    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("stage5-jetspec: saved verified JetSpec++ GGUF '%s' (target=%s, d_tgt=%d, d_draft=%d, K=%d, %.2fs)\n",
                opts.output_gguf.c_str(), cfg.target_arch, cfg.d_tgt, cfg.d_draft, cfg.block_size, elapsed);

    if (!opts.report_json.empty()) {
        json rep = {
            {"target_arch",       cfg.target_arch},
            {"d_tgt",             cfg.d_tgt},
            {"d_draft",           cfg.d_draft},
            {"n_vocab",           cfg.n_vocab},
            {"n_fusion_layers",   cfg.n_fusion_layers},
            {"block_size",        cfg.block_size},
            {"n_refine_steps",    cfg.n_refine_steps},
            {"steps",             opts.steps},
            {"initial_kl_ref",    first_m.kl_loss_refined},
            {"final_kl_ref",      last_m.kl_loss_refined},
            {"final_fore_mse",    last_m.foresight_mse},
            {"final_top1_acc",    last_m.top1_acc_refined},
            {"output_gguf",       opts.output_gguf},
            {"elapsed_sec",       elapsed},
        };
        std::ofstream fout(opts.report_json);
        if (!fout) {
            std::fprintf(stderr, "stage5-jetspec: failed to open report JSON '%s'\n", opts.report_json.c_str());
            return 1;
        }
        fout << rep.dump(2) << "\n";
        fout.flush();
        if (!fout.good()) {
            std::fprintf(stderr, "stage5-jetspec: failed writing report JSON '%s'\n", opts.report_json.c_str());
            return 1;
        }
    }

    return 0;
}
