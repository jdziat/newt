// llama-kv-calibrate: Offline calibration CLI for extreme KV-cache compression
//
// Modes:
//   --mode oscar  : Captures per-layer K/V activations and fits covariance-aware orthogonal
//                   rotation matrices U^T (applied before OSCAR2 block-wise H_128), writing
//                   a `.oscar` sidecar loaded via `--oscar-rot <path>`.
//   --mode duo    : Captures per-layer Q/K activations, measures outside-window attention mass
//                   per KV head, and writes a DuoAttention `.json` retrieval-score file
//                   loaded via `--duo-attn-mask <path>`.
//   --mode 2kb    : Captures cross-layer K/V activations across all attention layers, fits
//                   cyclic-sharded latent encoder/decoder projections via per-layer PCA, and
//                   writes a `.2kb` sidecar loaded via `--kv-2kb-adapter <path>`.

#include "arg.h"
#include "common.h"
#include "llama.h"
#include "log.h"
#include "llama-kv-compress.h"
#include "llama-duo-shadowkv.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace {

enum calib_mode {
    MODE_OSCAR = 0,
    MODE_DUO   = 1,
    MODE_2KB   = 2,
};

struct layer_capture {
    int32_t d_head    = 0;
    int32_t n_head_q  = 0;
    int32_t n_head_kv = 0;
    int32_t n_tok_q   = 0;
    int32_t n_tok_k   = 0;
    int32_t n_tok_v   = 0;
    std::vector<float> q; // [n_tok_q, n_head_q,  d_head]
    std::vector<float> k; // [n_tok_k, n_head_kv, d_head]
    std::vector<float> v; // [n_tok_v, n_head_kv, d_head]
};

struct capture_state {
    calib_mode mode = MODE_OSCAR;
    int32_t max_tokens = 256;
    std::map<int32_t, layer_capture> layers;
    std::vector<uint8_t> tmp_buf;
};

static bool parse_layer_tensor_name(const char * name, const char * prefix, int32_t & out_il) {
    const size_t plen = std::strlen(prefix);
    if (!name || std::strncmp(name, prefix, plen) != 0) {
        return false;
    }
    char * endp = nullptr;
    const long v = std::strtol(name + plen, &endp, 10);
    if (endp == name + plen || *endp != '\0' || v < 0) {
        return false;
    }
    out_il = (int32_t) v;
    return true;
}

static bool calib_eval_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = static_cast<capture_state *>(user_data);
    int32_t il = -1;
    int kind = -1; // 0=Q, 1=K, 2=V
    if (st->mode == MODE_DUO && parse_layer_tensor_name(t->name, "Qcur-", il)) {
        kind = 0;
    } else if (parse_layer_tensor_name(t->name, "Kcur-", il)) {
        kind = 1;
    } else if (st->mode != MODE_DUO && parse_layer_tensor_name(t->name, "Vcur-", il)) {
        kind = 2;
    } else {
        return false;
    }

    if (ask) {
        return true;
    }

    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_BF16) {
        return true;
    }

    auto & cap = st->layers[il];
    const int32_t d_head = (int32_t) t->ne[0];
    const int32_t n_head = (int32_t) t->ne[1];
    const int32_t n_tok  = (int32_t) t->ne[2];
    if (d_head <= 0 || n_head <= 0 || n_tok <= 0) {
        return true;
    }

    int32_t & cur_tok = (kind == 0) ? cap.n_tok_q : ((kind == 1) ? cap.n_tok_k : cap.n_tok_v);
    if (cur_tok >= st->max_tokens) {
        return true;
    }
    const int32_t take = std::min(n_tok, st->max_tokens - cur_tok);

    const size_t nbytes = ggml_nbytes(t);
    if (st->tmp_buf.size() < nbytes) {
        st->tmp_buf.resize(nbytes);
    }
    ggml_backend_tensor_get(t, st->tmp_buf.data(), 0, nbytes);

    cap.d_head = d_head;
    if (kind == 0) {
        cap.n_head_q = n_head;
    } else {
        cap.n_head_kv = n_head;
    }

    auto & dst = (kind == 0) ? cap.q : ((kind == 1) ? cap.k : cap.v);
    const size_t row_elems = (size_t) n_head * (size_t) d_head;
    const size_t base = dst.size();
    dst.resize(base + (size_t) take * row_elems);

    for (int32_t tok = 0; tok < take; ++tok) {
        for (int32_t h = 0; h < n_head; ++h) {
            const uint8_t * src_p = st->tmp_buf.data() + (size_t) tok * t->nb[2] + (size_t) h * t->nb[1];
            float * out_p = dst.data() + base + ((size_t) tok * (size_t) n_head + (size_t) h) * (size_t) d_head;
            if (t->type == GGML_TYPE_F32) {
                std::memcpy(out_p, src_p, (size_t) d_head * sizeof(float));
            } else if (t->type == GGML_TYPE_F16) {
                for (int32_t i = 0; i < d_head; ++i) {
                    ggml_fp16_t v16 = 0;
                    std::memcpy(&v16, src_p + (size_t) i * sizeof(v16), sizeof(v16));
                    out_p[i] = ggml_fp16_to_fp32(v16);
                }
            } else {
                for (int32_t i = 0; i < d_head; ++i) {
                    ggml_bf16_t vb16 = { 0 };
                    std::memcpy(&vb16, src_p + (size_t) i * sizeof(vb16), sizeof(vb16));
                    out_p[i] = ggml_bf16_to_fp32(vb16);
                }
            }
        }
    }
    cur_tok += take;
    return true;
}

static void fwht_inplace_f32(float * x, int32_t d) {
    for (int32_t len = 1; len < d; len <<= 1) {
        for (int32_t i = 0; i < d; i += (len << 1)) {
            for (int32_t j = 0; j < len; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + len];
                x[i + j]       = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    const float inv = 1.0f / std::sqrt((float) d);
    for (int32_t i = 0; i < d; ++i) {
        x[i] *= inv;
    }
}

// Convert R = H_d * U^T (from llama_oscar_fit_rotation) -> U^T = H_d * R
// so llama-graph applies U^T before OSCAR2 block-wise H_128.
static void strip_hadamard_left(std::vector<float> & R, int32_t d) {
    if ((d & (d - 1)) != 0) {
        return;
    }
    std::vector<float> col((size_t) d);
    for (int32_t c = 0; c < d; ++c) {
        for (int32_t r = 0; r < d; ++r) {
            col[(size_t) r] = R[(size_t) r * (size_t) d + (size_t) c];
        }
        fwht_inplace_f32(col.data(), d);
        for (int32_t r = 0; r < d; ++r) {
            R[(size_t) r * (size_t) d + (size_t) c] = col[(size_t) r];
        }
    }
}

// Compute top-r orthonormal principal directions B [r, D] (row-major, B B^T = I) from X [N, D]
// via randomized subspace iteration + modified Gram-Schmidt.
static void fit_pca_basis(const std::vector<float> & X, int32_t N, int32_t D, int32_t r, std::vector<float> & B_out) {
    B_out.assign((size_t) r * (size_t) D, 0.0f);
    if (N <= 0 || D <= 0 || r <= 0) {
        return;
    }
    const int32_t k = std::min(r, D);
    uint64_t rng = 0x9e3779b97f4a7c15ULL ^ (uint64_t) (N * 131 + D * 17 + r);
    auto next_f = [&]() -> float {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        const uint32_t u = (uint32_t) ((rng * 0x2545F4914F6CDD1DULL) >> 40);
        return ((float) u / 16777216.0f) * 2.0f - 1.0f;
    };

    // Initialize B [k, D] by sampling data rows with small jitter so data span is captured immediately
    for (int32_t i = 0; i < k; ++i) {
        float * bi = B_out.data() + (size_t) i * (size_t) D;
        if (i < N) {
            const float * xi = X.data() + (size_t) ((i * 97) % N) * (size_t) D;
            for (int32_t j = 0; j < D; ++j) {
                bi[j] = xi[j] + 1e-4f * next_f();
            }
        } else {
            for (int32_t j = 0; j < D; ++j) {
                bi[j] = next_f();
            }
        }
    }

    auto orthonormalize = [&](std::vector<float> & M, int32_t rows) {
        for (int32_t i = 0; i < rows; ++i) {
            float * mi = M.data() + (size_t) i * (size_t) D;
            for (int32_t p = 0; p < i; ++p) {
                const float * mp = M.data() + (size_t) p * (size_t) D;
                double dot = 0.0;
                for (int32_t j = 0; j < D; ++j) {
                    dot += (double) mi[j] * (double) mp[j];
                }
                const float df = (float) dot;
                for (int32_t j = 0; j < D; ++j) {
                    mi[j] -= df * mp[j];
                }
            }
            double n2 = 0.0;
            for (int32_t j = 0; j < D; ++j) {
                n2 += (double) mi[j] * (double) mi[j];
            }
            if (n2 < 1e-12) {
                mi[i % D] = 1.0f;
                for (int32_t p = 0; p < i; ++p) {
                    const float * mp = M.data() + (size_t) p * (size_t) D;
                    double dot = 0.0;
                    for (int32_t j = 0; j < D; ++j) dot += (double) mi[j] * (double) mp[j];
                    for (int32_t j = 0; j < D; ++j) mi[j] -= (float) dot * mp[j];
                }
                n2 = 0.0;
                for (int32_t j = 0; j < D; ++j) n2 += (double) mi[j] * (double) mi[j];
            }
            const float inv = (n2 > 1e-18) ? (float) (1.0 / std::sqrt(n2)) : 0.0f;
            for (int32_t j = 0; j < D; ++j) {
                mi[j] *= inv;
            }
        }
    };

    orthonormalize(B_out, k);

    // 2 power iterations: Z = X * B^T [N, k], B_new = Z^T * X [k, D], orthonormalize
    std::vector<float> Z((size_t) N * (size_t) k);
    for (int iter = 0; iter < 2; ++iter) {
        std::fill(Z.begin(), Z.end(), 0.0f);
        for (int32_t n = 0; n < N; ++n) {
            const float * xn = X.data() + (size_t) n * (size_t) D;
            float * zn = Z.data() + (size_t) n * (size_t) k;
            for (int32_t i = 0; i < k; ++i) {
                const float * bi = B_out.data() + (size_t) i * (size_t) D;
                double s = 0.0;
                for (int32_t j = 0; j < D; ++j) {
                    s += (double) xn[j] * (double) bi[j];
                }
                zn[i] = (float) s;
            }
        }
        std::fill(B_out.begin(), B_out.end(), 0.0f);
        for (int32_t n = 0; n < N; ++n) {
            const float * xn = X.data() + (size_t) n * (size_t) D;
            const float * zn = Z.data() + (size_t) n * (size_t) k;
            for (int32_t i = 0; i < k; ++i) {
                const float zni = zn[i];
                float * bi = B_out.data() + (size_t) i * (size_t) D;
                for (int32_t j = 0; j < D; ++j) {
                    bi[j] += zni * xn[j];
                }
            }
        }
        orthonormalize(B_out, k);
    }
}

static const char * kDefaultCalibText =
    "In computer architecture and large language model inference, the key-value cache stores "
    "projected key and value representations across transformer attention layers so that autoregressive "
    "decoding avoids recomputing earlier tokens. As context lengths grow from 4,096 to 131,072 tokens, "
    "memory bandwidth becomes the dominant bottleneck during token generation. Orthogonal rotations "
    "such as Walsh-Hadamard transforms and covariance-aware OSCAR eigendecomposition equalize channel "
    "outliers before low-bit quantization, enabling 2-bit and 3-bit KV caches with minimal perplexity loss.\n"
    "def quicksort(arr):\n"
    "    if len(arr) <= 1:\n"
    "        return arr\n"
    "    pivot = arr[len(arr) // 2]\n"
    "    left = [x for x in arr if x < pivot]\n"
    "    middle = [x for x in arr if x == pivot]\n"
    "    right = [x for x in arr if x > pivot]\n"
    "    return quicksort(left) + middle + quicksort(right)\n"
    "Theorem: Let H be a normalized Hadamard matrix of dimension d = 2^k, so that H^T H = I. "
    "Then for any query vector q and key vector k in R^d, the inner product <Hq, Hk> equals <q, k> "
    "identically, while the rotated coordinates concentrate tightly around a Gaussian distribution.\n";

static void print_usage(const char * prog) {
    std::fprintf(stderr,
        "Usage: %s -m <model.gguf> --mode <oscar|duo|2kb> -o <output_path> [options]\n"
        "Options:\n"
        "  --mode <oscar|duo|2kb>    Calibration mode (required)\n"
        "  -o, --output <path>       Output sidecar path (.oscar, .json, or .2kb)\n"
        "  -f, --file <path>         Calibration text file (optional; uses built-in mixed corpus if omitted)\n"
        "  --calib-tokens <N>        Number of calibration tokens to capture (default: 256)\n"
        "  --retrieval-ratio <F>     DuoAttention retrieval head fraction in [0,1] (default: 0.25)\n"
        "  --duo-sink <N>            DuoAttention sink tokens (default: 4)\n"
        "  --duo-window <N>          DuoAttention local window (default: 64)\n"
        "  --d-lat <N>               2KB Token shared latent dimension, multiple of 32 (default: 3584)\n"
        "  --slice-blocks <N>        2KB Token contiguous 32-dim blocks per layer (default: 8)\n"
        "  -ngl <N>                  GPU layers to offload (default: 999)\n",
        prog);
}

} // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    std::string output_path;
    std::string text_file;
    std::string mode_str;
    int32_t calib_tokens    = 256;
    int32_t n_gpu_layers    = 999;
    float   retrieval_ratio = 0.25f;
    int32_t duo_sink        = 4;
    int32_t duo_window      = 64;
    int32_t d_lat           = 3584;
    int32_t slice_blocks    = 8;

    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto need = [&](const char * flag) -> std::string {
                if (i + 1 >= argc) {
                    std::fprintf(stderr, "error: missing argument for %s\n", flag);
                    std::exit(1);
                }
                return argv[++i];
            };
            if (a == "-h" || a == "--help") {
                print_usage(argv[0]);
                return 0;
            } else if (a == "-m" || a == "--model") {
                model_path = need("-m");
            } else if (a == "-o" || a == "--output") {
                output_path = need("-o");
            } else if (a == "-f" || a == "--file") {
                text_file = need("-f");
            } else if (a == "--mode") {
                mode_str = need("--mode");
            } else if (a == "--calib-tokens") {
                calib_tokens = std::stoi(need("--calib-tokens"));
            } else if (a == "-ngl" || a == "--n-gpu-layers") {
                n_gpu_layers = std::stoi(need("-ngl"));
            } else if (a == "--retrieval-ratio") {
                retrieval_ratio = std::stof(need("--retrieval-ratio"));
            } else if (a == "--duo-sink") {
                duo_sink = std::stoi(need("--duo-sink"));
            } else if (a == "--duo-window") {
                duo_window = std::stoi(need("--duo-window"));
            } else if (a == "--d-lat") {
                d_lat = std::stoi(need("--d-lat"));
            } else if (a == "--slice-blocks") {
                slice_blocks = std::stoi(need("--slice-blocks"));
            } else {
                std::fprintf(stderr, "error: unknown argument '%s'\n", a.c_str());
                print_usage(argv[0]);
                return 1;
            }
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: invalid numeric argument: %s\n", e.what());
        return 1;
    }

    if (model_path.empty() || output_path.empty() || mode_str.empty()) {
        print_usage(argv[0]);
        return 1;
    }
    if (calib_tokens <= 0) {
        std::fprintf(stderr, "error: --calib-tokens must be > 0\n");
        return 1;
    }
    if (!std::isfinite(retrieval_ratio) || retrieval_ratio < 0.0f || retrieval_ratio > 1.0f) {
        std::fprintf(stderr, "error: --retrieval-ratio must be in [0, 1]\n");
        return 1;
    }
    if (duo_sink < 0 || duo_window <= 0) {
        std::fprintf(stderr, "error: --duo-sink must be >= 0 and --duo-window must be > 0\n");
        return 1;
    }

    calib_mode mode = MODE_OSCAR;
    if (mode_str == "oscar") {
        mode = MODE_OSCAR;
    } else if (mode_str == "duo") {
        mode = MODE_DUO;
    } else if (mode_str == "2kb") {
        mode = MODE_2KB;
    } else {
        std::fprintf(stderr, "error: unknown --mode '%s' (expected oscar, duo, or 2kb)\n", mode_str.c_str());
        return 1;
    }

    std::string calib_text;
    if (!text_file.empty()) {
        std::ifstream tf(text_file);
        if (!tf) {
            std::fprintf(stderr, "error: cannot open calibration text file '%s'\n", text_file.c_str());
            return 1;
        }
        std::ostringstream ss;
        ss << tf.rdbuf();
        calib_text = ss.str();
    } else {
        while ((int32_t) calib_text.size() < calib_tokens * 8) {
            calib_text += kDefaultCalibText;
        }
    }

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "error: failed to load model '%s'\n", model_path.c_str());
        llama_backend_free();
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tokens = common_tokenize(vocab, calib_text, true, true);
    if ((int32_t) tokens.size() > calib_tokens) {
        tokens.resize((size_t) calib_tokens);
    }
    const int32_t n_tok = (int32_t) tokens.size();
    if (n_tok <= 0) {
        std::fprintf(stderr, "error: calibration text tokenized to 0 tokens\n");
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    std::fprintf(stderr, "[kv-calibrate] mode=%s, model=%s, tokens=%d\n", mode_str.c_str(), model_path.c_str(), n_tok);

    capture_state cap;
    cap.mode       = mode;
    cap.max_tokens = n_tok;

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx             = (uint32_t) std::max(512, n_tok + 64);
    cparams.n_batch           = (uint32_t) std::max(64, n_tok);
    cparams.n_ubatch          = cparams.n_batch;
    cparams.flash_attn_type   = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.cb_eval           = calib_eval_cb;
    cparams.cb_eval_user_data = &cap;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "error: failed to create llama_context\n");
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    llama_batch batch = llama_batch_get_one(tokens.data(), n_tok);
    if (llama_decode(ctx, batch) != 0) {
        std::fprintf(stderr, "error: llama_decode failed during calibration capture\n");
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    std::fprintf(stderr, "[kv-calibrate] captured %zu attention layers\n", cap.layers.size());
    if (cap.layers.empty()) {
        std::fprintf(stderr, "error: captured 0 attention layers\n");
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    int rc = 0;
    if (mode == MODE_OSCAR) {
        const int32_t d_head = cap.layers.begin()->second.d_head;
        std::ofstream out(output_path, std::ios::binary);
        if (!out) {
            std::fprintf(stderr, "error: cannot write '%s'\n", output_path.c_str());
            rc = 1;
        } else {
            uint32_t valid_layers = 0;
            for (const auto & [il, lc] : cap.layers) {
                if (lc.d_head == d_head && lc.n_tok_k > 0 && lc.n_tok_v > 0) {
                    valid_layers++;
                }
            }
            llama_oscar_file_header hdr = {
                LLAMA_OSCAR_MAGIC,
                LLAMA_OSCAR_VERSION,
                valid_layers,
                (uint32_t) d_head,
            };
            out.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
            std::vector<float> rk((size_t) d_head * (size_t) d_head);
            std::vector<float> rv((size_t) d_head * (size_t) d_head);
            for (const auto & [il, lc] : cap.layers) {
                if (lc.d_head != d_head || lc.n_tok_k <= 0 || lc.n_tok_v <= 0) {
                    continue;
                }
                const int32_t n_samples_k = lc.n_tok_k * lc.n_head_kv;
                const int32_t n_samples_v = lc.n_tok_v * lc.n_head_kv;
                llama_oscar_fit_rotation(lc.k.data(), n_samples_k, d_head, rk.data());
                llama_oscar_fit_rotation(lc.v.data(), n_samples_v, d_head, rv.data());
                // Remove left Hadamard factor so OSCAR2 block-wise H_128 follows U^T
                strip_hadamard_left(rk, d_head);
                strip_hadamard_left(rv, d_head);
                const uint32_t uil = (uint32_t) il;
                out.write(reinterpret_cast<const char *>(&uil), sizeof(uil));
                out.write(reinterpret_cast<const char *>(rk.data()), rk.size() * sizeof(float));
                out.write(reinterpret_cast<const char *>(rv.data()), rv.size() * sizeof(float));
            }
            out.flush();
            if (!out.good()) {
                std::fprintf(stderr, "error: I/O failure writing '%s'\n", output_path.c_str());
                rc = 1;
            } else {
                std::fprintf(stderr, "[kv-calibrate] wrote OSCAR rotations (%u layers, d_head=%d) to %s\n",
                        valid_layers, d_head, output_path.c_str());
            }
        }
    } else if (mode == MODE_DUO) {
        const int32_t n_layers_total = llama_model_n_layer(model);
        int32_t max_hkv = 1, max_hq = 1;
        for (const auto & [il, lc] : cap.layers) {
            max_hkv = std::max(max_hkv, lc.n_head_kv);
            max_hq  = std::max(max_hq,  lc.n_head_q);
        }
        llama_duo_attn_config dcfg = llama_duo_attn_default_config();
        dcfg.n_layers        = n_layers_total;
        dcfg.n_heads         = max_hq;
        dcfg.n_heads_kv      = max_hkv;
        dcfg.n_sink          = duo_sink;
        dcfg.n_window        = duo_window;
        dcfg.retrieval_ratio = retrieval_ratio;
        auto * dst = llama_duo_attn_create(&dcfg);
        if (!dst) {
            std::fprintf(stderr, "error: failed to initialize DuoAttention state\n");
            rc = 1;
        } else {
            int64_t n_scored_queries = 0;
            for (const auto & [il, lc] : cap.layers) {
                if (lc.n_tok_q <= duo_sink + duo_window || lc.n_tok_k <= duo_sink + duo_window || lc.n_head_kv <= 0) {
                    continue;
                }
                const int32_t T = std::min(lc.n_tok_q, lc.n_tok_k);
                const int32_t gqa = std::max(1, lc.n_head_q / lc.n_head_kv);
                const float inv_sqrt_d = 1.0f / std::sqrt((float) lc.d_head);
                std::vector<float> scores((size_t) T), weights((size_t) T);
                // Sample query positions from sink+window to T-1 (step 4 for speed)
                for (int32_t qp = duo_sink + duo_window; qp < T; qp += 4) {
                    n_scored_queries++;
                    for (int32_t hkv = 0; hkv < lc.n_head_kv; ++hkv) {
                        const int32_t hq = hkv * gqa;
                        const float * qv = lc.q.data() + ((size_t) qp * (size_t) lc.n_head_q + (size_t) hq) * (size_t) lc.d_head;
                        float m = -1e30f;
                        for (int32_t t = 0; t <= qp; ++t) {
                            const float * kv = lc.k.data() + ((size_t) t * (size_t) lc.n_head_kv + (size_t) hkv) * (size_t) lc.d_head;
                            double dot = 0.0;
                            for (int32_t j = 0; j < lc.d_head; ++j) {
                                dot += (double) qv[j] * (double) kv[j];
                            }
                            scores[(size_t) t] = (float) dot * inv_sqrt_d;
                            m = std::max(m, scores[(size_t) t]);
                        }
                        double sum = 0.0;
                        for (int32_t t = 0; t <= qp; ++t) {
                            weights[(size_t) t] = std::exp(scores[(size_t) t] - m);
                            sum += weights[(size_t) t];
                        }
                        const float inv = sum > 0.0 ? (float) (1.0 / sum) : 0.0f;
                        for (int32_t t = 0; t <= qp; ++t) {
                            weights[(size_t) t] *= inv;
                        }
                        llama_duo_attn_update_head_scores(dst, il, hkv, weights.data(), qp, qp + 1);
                    }
                }
            }
            if (n_scored_queries == 0) {
                std::fprintf(stderr, "error: no layer had > duo_sink + duo_window (%d) captured tokens to score; increase --calib-tokens or lower --duo-window\n",
                        duo_sink + duo_window);
                rc = 1;
            } else {
                llama_duo_attn_reclassify(dst);

                std::ofstream out(output_path);
                if (!out) {
                    std::fprintf(stderr, "error: cannot write '%s'\n", output_path.c_str());
                    rc = 1;
                } else {
                    out << "{\n"
                        << "  \"n_layers\": " << n_layers_total << ",\n"
                        << "  \"n_heads_kv\": " << max_hkv << ",\n"
                        << "  \"retrieval_ratio\": " << retrieval_ratio << ",\n"
                        << "  \"n_sink\": " << duo_sink << ",\n"
                        << "  \"n_window\": " << duo_window << ",\n"
                        << "  \"scores\": [\n";
                    for (int32_t il = 0; il < n_layers_total; ++il) {
                        out << "    [";
                        for (int32_t h = 0; h < max_hkv; ++h) {
                            const float sc = llama_duo_attn_get_score(dst, il, h);
                            out << sc << (h + 1 < max_hkv ? ", " : "");
                        }
                        out << "]" << (il + 1 < n_layers_total ? ",\n" : "\n");
                    }
                    out << "  ]\n}\n";
                    out.flush();
                    if (!out.good()) {
                        std::fprintf(stderr, "error: I/O failure writing '%s'\n", output_path.c_str());
                        rc = 1;
                    } else {
                        std::fprintf(stderr, "[kv-calibrate] wrote DuoAttention scores (retrieval=%d, streaming=%d) to %s\n",
                                llama_duo_attn_count_retrieval(dst),
                                llama_duo_attn_count_streaming(dst),
                                output_path.c_str());
                    }
                }
            }
            llama_duo_attn_free(dst);
        }
    } else if (mode == MODE_2KB) {
        if (d_lat <= 0 || (d_lat % 32) != 0) {
            std::fprintf(stderr, "error: --d-lat must be a positive multiple of 32\n");
            rc = 1;
        } else {
            const int32_t n_lat_blocks = d_lat / 32;
            const auto & first_lc = cap.layers.begin()->second;
            const int32_t d_head  = first_lc.d_head;
            const int32_t n_hkv   = first_lc.n_head_kv;
            const int32_t gqa_dim = n_hkv * d_head;
            const int32_t max_slice_blocks = std::min(n_lat_blocks, (2 * gqa_dim) / 32);
            if (slice_blocks <= 0 || slice_blocks > max_slice_blocks) {
                std::fprintf(stderr, "error: --slice-blocks (%d) must be in [1, %d] for d_lat=%d and 2*n_head_kv*d_head=%d\n",
                        slice_blocks, max_slice_blocks, d_lat, 2 * gqa_dim);
                rc = 1;
            } else {
            const int32_t d_slice = slice_blocks * 32;

            std::vector<int32_t> layer_ids;
            for (const auto & [il, lc] : cap.layers) {
                if (lc.d_head == d_head && lc.n_head_kv == n_hkv && lc.n_tok_k > 0 && lc.n_tok_v > 0) {
                    layer_ids.push_back(il);
                }
            }
            const int32_t n_layers_use = (int32_t) layer_ids.size();

            // Count per-block sector overlaps so encoder scales cleanly across cyclic sectors
            std::vector<int32_t> blk_overlap((size_t) n_lat_blocks, 0);
            std::vector<int32_t> sector_offs((size_t) n_layers_use, 0);
            for (int32_t idx = 0; idx < n_layers_use; ++idx) {
                const int32_t off = llama_2kb_layer_sector_offset(idx, n_layers_use, n_lat_blocks);
                sector_offs[(size_t) idx] = off;
                for (int32_t b = 0; b < slice_blocks; ++b) {
                    blk_overlap[(size_t) ((off + b) % n_lat_blocks)]++;
                }
            }

            std::ofstream out(output_path, std::ios::binary);
            if (!out) {
                std::fprintf(stderr, "error: cannot write '%s'\n", output_path.c_str());
                rc = 1;
            } else {
                llama_2kb_file_header hdr = {
                    LLAMA_2KB_MAGIC,
                    LLAMA_2KB_VERSION,
                    (uint32_t) n_layers_use,
                    (uint32_t) n_hkv,
                    (uint32_t) d_head,
                    (uint32_t) d_lat,
                    (uint32_t) slice_blocks,
                };
                out.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));

                std::vector<float> X_cat;
                std::vector<float> basis;
                std::vector<float> w_enc_k((size_t) d_lat * (size_t) gqa_dim);
                std::vector<float> w_enc_v((size_t) d_lat * (size_t) gqa_dim);
                std::vector<float> w_dec_k((size_t) n_hkv * (size_t) d_head * (size_t) d_slice);
                std::vector<float> w_dec_v((size_t) n_hkv * (size_t) d_head * (size_t) d_slice);

                for (int32_t idx = 0; idx < n_layers_use; ++idx) {
                    const int32_t il = layer_ids[(size_t) idx];
                    const auto & lc  = cap.layers.at(il);
                    const int32_t T  = std::min(lc.n_tok_k, lc.n_tok_v);
                    const int32_t D2 = 2 * gqa_dim;
                    X_cat.resize((size_t) T * (size_t) D2);
                    for (int32_t t = 0; t < T; ++t) {
                        std::memcpy(X_cat.data() + (size_t) t * (size_t) D2,
                                    lc.k.data()  + (size_t) t * (size_t) gqa_dim,
                                    (size_t) gqa_dim * sizeof(float));
                        std::memcpy(X_cat.data() + (size_t) t * (size_t) D2 + (size_t) gqa_dim,
                                    lc.v.data()  + (size_t) t * (size_t) gqa_dim,
                                    (size_t) gqa_dim * sizeof(float));
                    }

                    fit_pca_basis(X_cat, T, D2, d_slice, basis); // [d_slice, 2*gqa_dim]

                    std::fill(w_enc_k.begin(), w_enc_k.end(), 0.0f);
                    std::fill(w_enc_v.begin(), w_enc_v.end(), 0.0f);
                    std::fill(w_dec_k.begin(), w_dec_k.end(), 0.0f);
                    std::fill(w_dec_v.begin(), w_dec_v.end(), 0.0f);

                    const int32_t off = sector_offs[(size_t) idx];
                    for (int32_t b = 0; b < slice_blocks; ++b) {
                        const int32_t lat_blk = (off + b) % n_lat_blocks;
                        const float damp = 1.0f / std::sqrt((float) std::max(1, blk_overlap[(size_t) lat_blk]));
                        for (int32_t j = 0; j < 32; ++j) {
                            const int32_t sl_row  = b * 32 + j;
                            const int32_t lat_row = lat_blk * 32 + j;
                            const float * brow = basis.data() + (size_t) sl_row * (size_t) D2;
                            float * ek_row = w_enc_k.data() + (size_t) lat_row * (size_t) gqa_dim;
                            float * ev_row = w_enc_v.data() + (size_t) lat_row * (size_t) gqa_dim;
                            for (int32_t c = 0; c < gqa_dim; ++c) {
                                ek_row[c] = damp * brow[c];
                                ev_row[c] = damp * brow[gqa_dim + c];
                            }
                            for (int32_t h = 0; h < n_hkv; ++h) {
                                for (int32_t d = 0; d < d_head; ++d) {
                                    const size_t widx = ((size_t) h * (size_t) d_head + (size_t) d) * (size_t) d_slice + (size_t) sl_row;
                                    w_dec_k[widx] = damp * brow[(size_t) h * (size_t) d_head + (size_t) d];
                                    w_dec_v[widx] = damp * brow[(size_t) gqa_dim + (size_t) h * (size_t) d_head + (size_t) d];
                                }
                            }
                        }
                    }

                    const uint32_t uil  = (uint32_t) il;
                    const uint32_t uoff = (uint32_t) off;
                    out.write(reinterpret_cast<const char *>(&uil), sizeof(uil));
                    out.write(reinterpret_cast<const char *>(&uoff), sizeof(uoff));
                    out.write(reinterpret_cast<const char *>(w_enc_k.data()), w_enc_k.size() * sizeof(float));
                    out.write(reinterpret_cast<const char *>(w_enc_v.data()), w_enc_v.size() * sizeof(float));
                    out.write(reinterpret_cast<const char *>(w_dec_k.data()), w_dec_k.size() * sizeof(float));
                    out.write(reinterpret_cast<const char *>(w_dec_v.data()), w_dec_v.size() * sizeof(float));
                }

                out.flush();
                if (!out.good()) {
                    std::fprintf(stderr, "error: I/O failure writing '%s'\n", output_path.c_str());
                    rc = 1;
                } else {
                    const double ratio = llama_2kb_compression_ratio(n_layers_use, n_hkv, d_head, d_lat);
                    std::fprintf(stderr, "[kv-calibrate] wrote 2KB Token adapter (%d layers, d_lat=%d, slice=%d, %.1fx compression) to %s\n",
                            n_layers_use, d_lat, d_slice, ratio, output_path.c_str());
                }
            }
            }
        }
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return rc;
}
