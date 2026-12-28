#include "llama.h"
#include "common.h"

LLAMA_API bool llama_set_embeddings_layer_inp_attn(struct llama_context * ctx, bool value);
LLAMA_API bool llama_set_embeddings_layer_inp_hc_gated(struct llama_context * ctx, bool value);
LLAMA_API int32_t llama_get_embeddings_layer_inp_n_tokens(const struct llama_context * ctx, uint32_t lid);

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include <string>
#include <fstream>
#include <algorithm>

// Binary output format constants
static constexpr uint32_t EA3F_MAGIC   = 0x45413346; // "EA3F"
static constexpr uint32_t EA3F_VERSION = 2;

static constexpr int EAGLE3_MAX_LAYERS = 8;

struct extract_params {
    std::string model_path;
    std::vector<std::string> shard_paths; // optional extra shards (--ple / --shard, e.g. DeepSeek-V4.1 Engram GGUF)
    std::string data_path;      // JSONL input
    std::string output_path;    // .features output
    int32_t layer_indices[EAGLE3_MAX_LAYERS] = {-1, -1, -1, -1, -1, -1, -1, -1};
    int32_t n_feature_layers = 0;  // 0 = auto-compute
    int32_t n_ctx       = 2048;
    int32_t n_gpu_layers = -1;  // auto (offload all)
    int32_t n_batch     = 512;
    bool    flash_attn  = false;
    std::string target_feature_tap; // "", "layer_input", "attn_input", or "hc_gated" (HyperDFlash)
};

static void print_usage(const char * argv0) {
    fprintf(stderr, "EAGLE3 feature extraction tool\n\n");
    fprintf(stderr, "Usage: %s [options]\n\n", argv0);
    fprintf(stderr, "Options:\n");
    fprintf(stderr, "  --model PATH         path to target model GGUF (required)\n");
    fprintf(stderr, "  --ple/--shard PATH   extra GGUF shard(s), comma-separated (e.g. DeepSeek-V4.1 Engram)\n");
    fprintf(stderr, "  --data PATH          path to JSONL training data (required)\n");
    fprintf(stderr, "  --output PATH        path for output .features file (required)\n");
    fprintf(stderr, "  --layers L0,L1,...    comma-separated layer indices, 1-%d layers (default: auto 3)\n", EAGLE3_MAX_LAYERS);
    fprintf(stderr, "  --ctx-size N         context size (default: 2048)\n");
    fprintf(stderr, "  --n-gpu-layers N         GPU layers to offload (default: all)\n");
    fprintf(stderr, "  --batch-size N           batch size for processing (default: 512)\n");
    fprintf(stderr, "  --flash-attn             enable Flash Attention during extraction\n");
    fprintf(stderr, "  --target-feature-tap T   tap layer_inp via layer_input|attn_input|hc_gated (HyperDFlash)\n");
    fprintf(stderr, "\n");
    fprintf(stderr, "Auto layer selection: picks layers at 1/4, 1/2, 3/4 of model depth.\n");
    fprintf(stderr, "\n");
    fprintf(stderr, "Output files:\n");
    fprintf(stderr, "  <output>.features    binary feature data (header + per-token float arrays)\n");
    fprintf(stderr, "  <output>.tokens      parallel token ID file\n");
}

static bool parse_args(int argc, char ** argv, extract_params & params) {
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];

        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return false;
        }

        if (arg == "--model" && i + 1 < argc) {
            params.model_path = argv[++i];
        } else if ((arg == "--ple" || arg == "--shard") && i + 1 < argc) {
            std::string csv = argv[++i];
            size_t start = 0;
            while (start < csv.size()) {
                size_t comma = csv.find(',', start);
                std::string item = (comma == std::string::npos) ? csv.substr(start) : csv.substr(start, comma - start);
                if (!item.empty()) {
                    params.shard_paths.push_back(std::move(item));
                }
                if (comma == std::string::npos) break;
                start = comma + 1;
            }
        } else if (arg == "--data" && i + 1 < argc) {
            params.data_path = argv[++i];
        } else if (arg == "--output" && i + 1 < argc) {
            params.output_path = argv[++i];
        } else if (arg == "--layers" && i + 1 < argc) {
            const char * s = argv[++i];
            // Parse comma-separated layer indices (1-8 values)
            int n = 0;
            const char * p = s;
            while (*p && n < EAGLE3_MAX_LAYERS) {
                char * end;
                long val = strtol(p, &end, 10);
                if (end == p) break;
                params.layer_indices[n++] = (int32_t)val;
                if (*end == ',') end++;
                p = end;
            }
            if (n == 0 || *p != '\0') {
                fprintf(stderr, "error: --layers requires 1-%d comma-separated integers (got '%s')\n",
                    EAGLE3_MAX_LAYERS, s);
                return false;
            }
            params.n_feature_layers = n;
        } else if (arg == "--ctx-size" && i + 1 < argc) {
            params.n_ctx = std::atoi(argv[++i]);
        } else if (arg == "--n-gpu-layers" && i + 1 < argc) {
            params.n_gpu_layers = std::atoi(argv[++i]);
        } else if (arg == "--batch-size" && i + 1 < argc) {
            params.n_batch = std::atoi(argv[++i]);
        } else if (arg == "--flash-attn" || arg == "-fa") {
            params.flash_attn = true;
        } else if (arg == "--target-feature-tap" && i + 1 < argc) {
            const char * tap = argv[++i];
            if (std::strcmp(tap, "layer_input") != 0 &&
                std::strcmp(tap, "attn_input")  != 0 &&
                std::strcmp(tap, "hc_gated")    != 0) {
                fprintf(stderr, "error: unknown --target-feature-tap '%s' (expected layer_input, attn_input, or hc_gated)\n", tap);
                return false;
            }
            params.target_feature_tap = tap;
        } else {
            fprintf(stderr, "error: unknown argument '%s'\n", arg.c_str());
            print_usage(argv[0]);
            return false;
        }
    }

    if (params.model_path.empty()) {
        fprintf(stderr, "error: --model is required\n");
        return false;
    }
    if (params.data_path.empty()) {
        fprintf(stderr, "error: --data is required\n");
        return false;
    }
    if (params.output_path.empty()) {
        fprintf(stderr, "error: --output is required\n");
        return false;
    }

    return true;
}

// Read JSONL file, extracting the "text" field from each line.
// Each line should be: {"text": "..."}
static std::vector<std::string> read_jsonl_texts(const std::string & path) {
    std::vector<std::string> texts;
    std::ifstream fin(path);
    if (!fin.is_open()) {
        fprintf(stderr, "error: cannot open data file '%s'\n", path.c_str());
        return texts;
    }

    std::string line;
    while (std::getline(fin, line)) {
        if (line.empty()) continue;

        // Simple JSON parsing: find "text" field value
        // Handles: {"text": "content here"} and variations with other fields
        auto pos = line.find("\"text\"");
        if (pos == std::string::npos) {
            // Try without quotes around key (shouldn't happen in valid JSON)
            continue;
        }

        // Skip past "text" key, colon, optional whitespace, opening quote
        pos = line.find(':', pos + 5);
        if (pos == std::string::npos) continue;

        pos = line.find('"', pos + 1);
        if (pos == std::string::npos) continue;

        pos++; // skip opening quote

        // Find closing quote, handling escaped quotes
        std::string text;
        for (size_t i = pos; i < line.size(); i++) {
            if (line[i] == '\\' && i + 1 < line.size()) {
                char next = line[i + 1];
                if (next == '"')       { text += '"';  i++; }
                else if (next == '\\') { text += '\\'; i++; }
                else if (next == 'n')  { text += '\n'; i++; }
                else if (next == 't')  { text += '\t'; i++; }
                else if (next == 'r')  { text += '\r'; i++; }
                else                   { text += line[i]; }
            } else if (line[i] == '"') {
                break;
            } else {
                text += line[i];
            }
        }

        if (!text.empty()) {
            texts.push_back(std::move(text));
        }
    }

    return texts;
}

int main(int argc, char ** argv) {
    extract_params params;
    if (!parse_args(argc, argv, params)) {
        return 1;
    }

    // Load model
    fprintf(stderr, "Loading model from '%s'...\n", params.model_path.c_str());

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = params.n_gpu_layers;

    llama_model * model = nullptr;
    if (params.shard_paths.empty()) {
        model = llama_model_load_from_file(params.model_path.c_str(), mparams);
    } else {
        std::vector<const char *> c_paths;
        c_paths.reserve(1 + params.shard_paths.size());
        c_paths.push_back(params.model_path.c_str());
        for (const auto & sp : params.shard_paths) {
            c_paths.push_back(sp.c_str());
        }
        model = llama_model_load_from_splits(c_paths.data(), c_paths.size(), mparams);
    }
    if (!model) {
        fprintf(stderr, "error: failed to load model\n");
        return 1;
    }

    const int32_t n_layers = llama_model_n_layer(model);
    const int32_t n_embd   = llama_model_n_embd(model);

    fprintf(stderr, "Model: %d layers, %d embd\n", n_layers, n_embd);

    // Determine layer indices and count
    int32_t layer_indices[EAGLE3_MAX_LAYERS];
    int32_t n_feature_layers;

    if (params.n_feature_layers == 0) {
        // Auto-select: pick layers at 1/4, 1/2, 3/4 of model depth (EAGLE3 paper default)
        n_feature_layers = 3;
        layer_indices[0] = n_layers / 4;
        layer_indices[1] = n_layers / 2;
        layer_indices[2] = (3 * n_layers) / 4;
        fprintf(stderr, "Auto-selected %d layers: [", n_feature_layers);
        for (int i = 0; i < n_feature_layers; i++) {
            fprintf(stderr, "%s%d", i ? ", " : "", layer_indices[i]);
        }
        fprintf(stderr, "]\n");
    } else {
        n_feature_layers = params.n_feature_layers;
        for (int i = 0; i < n_feature_layers; i++) {
            layer_indices[i] = params.layer_indices[i];
        }

        // Validate (layer_inp mode allows lid == n_layers to tap post-final-layer hidden state before lm_head)
        const int32_t max_lid = params.target_feature_tap.empty() ? (n_layers - 1) : n_layers;
        for (int i = 0; i < n_feature_layers; i++) {
            if (layer_indices[i] < 0 || layer_indices[i] > max_lid) {
                fprintf(stderr, "error: layer index %d out of range [0, %d]\n",
                    layer_indices[i], max_lid);
                llama_model_free(model);
                return 1;
            }
        }
    }

    // Create context
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx   = params.n_ctx;
    cparams.n_batch = params.n_batch;
    // n_ubatch caps the compute-buffer reservation.  Without setting it, the
    // default 512 caps each forward pass at 512 tokens regardless of n_batch.
    // Setting n_ubatch = n_batch lets a single forward process the whole batch.
    cparams.n_ubatch = params.n_batch;
    cparams.embeddings = true;  // need hidden state access
    if (params.flash_attn) {
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "error: failed to create context\n");
        llama_model_free(model);
        return 1;
    }

    const bool use_layer_inp = !params.target_feature_tap.empty();
    if (use_layer_inp) {
        for (int i = 0; i < n_feature_layers; i++) {
            llama_set_embeddings_layer_inp(ctx, (uint32_t)layer_indices[i], true);
        }
        if (params.target_feature_tap == "hc_gated") {
            if (!llama_set_embeddings_layer_inp_hc_gated(ctx, true)) {
                fprintf(stderr, "error: --target-feature-tap hc_gated not supported by this model\n");
                llama_free(ctx);
                llama_model_free(model);
                return 1;
            }
        } else if (params.target_feature_tap == "attn_input") {
            if (!llama_set_embeddings_layer_inp_attn(ctx, true)) {
                fprintf(stderr, "error: --target-feature-tap attn_input not supported by this model\n");
                llama_free(ctx);
                llama_model_free(model);
                return 1;
            }
        }
        fprintf(stderr, "Using layer_inp tap '%s' across %d layers\n",
                params.target_feature_tap.c_str(), n_feature_layers);
    } else {
        // Configure layer output capture
        if (llama_set_layer_output_indices(ctx, layer_indices, n_feature_layers) != 0) {
            fprintf(stderr, "error: failed to set layer output indices\n");
            llama_free(ctx);
            llama_model_free(model);
            return 1;
        }
    }

    // Get vocab for tokenization
    const llama_vocab * vocab = llama_model_get_vocab(model);

    // Read input data
    fprintf(stderr, "Reading data from '%s'...\n", params.data_path.c_str());
    std::vector<std::string> texts = read_jsonl_texts(params.data_path);
    if (texts.empty()) {
        fprintf(stderr, "error: no text data found in input file\n");
        llama_free(ctx);
        llama_model_free(model);
        return 1;
    }
    fprintf(stderr, "Read %zu text entries\n", texts.size());

    // Tokenize all texts into one flat token stream
    std::vector<llama_token> all_tokens;
    for (const auto & text : texts) {
        auto tokens = common_tokenize(vocab, text, /*add_special=*/true, /*parse_special=*/true);
        all_tokens.insert(all_tokens.end(), tokens.begin(), tokens.end());
    }
    fprintf(stderr, "Total tokens: %zu\n", all_tokens.size());

    if (all_tokens.empty()) {
        fprintf(stderr, "error: no tokens after tokenization\n");
        llama_free(ctx);
        llama_model_free(model);
        return 1;
    }

    // Open output files
    std::string features_path = params.output_path;
    std::string tokens_path;
    {
        // Derive .tokens path from output path
        // If output ends with .features, replace; otherwise append
        if (features_path.size() >= 9 &&
            features_path.substr(features_path.size() - 9) == ".features") {
            tokens_path = features_path.substr(0, features_path.size() - 9) + ".tokens";
        } else {
            tokens_path = features_path + ".tokens";
        }
    }

    FILE * f_features = fopen(features_path.c_str(), "wb");
    if (!f_features) {
        fprintf(stderr, "error: cannot open output file '%s'\n", features_path.c_str());
        llama_free(ctx);
        llama_model_free(model);
        return 1;
    }

    // Write header (will rewrite n_tokens at the end)
    // V2 header: magic(4) + version(4) + n_embd(4) + n_layers(4) + layer_indices(N*4) + n_tokens(8)
    size_t header_size;
    size_t n_tokens_offset;
    {
        uint32_t magic   = EA3F_MAGIC;
        uint32_t version = EA3F_VERSION;
        uint32_t embd    = (uint32_t)n_embd;
        uint32_t nlayers = (uint32_t)n_feature_layers;
        uint64_t n_tok   = 0; // placeholder

        fwrite(&magic,            sizeof(uint32_t), 1, f_features);
        fwrite(&version,          sizeof(uint32_t), 1, f_features);
        fwrite(&embd,             sizeof(uint32_t), 1, f_features);
        fwrite(&nlayers,          sizeof(uint32_t), 1, f_features);
        fwrite(layer_indices,     sizeof(int32_t),  n_feature_layers, f_features);
        n_tokens_offset = 4 + 4 + 4 + 4 + n_feature_layers * 4;
        fwrite(&n_tok,            sizeof(uint64_t), 1, f_features);
        header_size = n_tokens_offset + 8;
    }

    // Process tokens in batches for fast prompt eval, capturing all token features
    if (!use_layer_inp) {
        llama_set_layer_output_all_tokens(ctx, true);
    }

    uint64_t tokens_extracted = 0;
    std::vector<int32_t> extracted_token_ids;
    extracted_token_ids.reserve(all_tokens.size());

    const int32_t n_ctx = params.n_ctx;
    const int32_t n_batch = params.n_batch;
    std::vector<float> feature_buf(n_feature_layers * n_embd);

    int64_t t_start = ggml_time_us();

    for (size_t i = 0; i < all_tokens.size(); ) {
        // Clear memory at context boundaries
        llama_memory_clear(llama_get_memory(ctx), /*data=*/true);

        // Process up to n_ctx tokens in batches of n_batch
        int32_t ctx_remaining = std::min((int32_t)(all_tokens.size() - i), n_ctx);

        for (int32_t ctx_pos = 0; ctx_pos < ctx_remaining; ) {
            int32_t batch_size = std::min(n_batch, ctx_remaining - ctx_pos);

            llama_batch batch = llama_batch_init(batch_size, 0, 1);
            for (int32_t t = 0; t < batch_size; t++) {
                batch.token[t]     = all_tokens[i + ctx_pos + t];
                batch.pos[t]       = ctx_pos + t;
                batch.n_seq_id[t]  = 1;
                batch.seq_id[t][0] = 0;
                batch.logits[t]    = (t == batch_size - 1 ? 1 : 0);
            }
            batch.n_tokens = batch_size;

            int ret = llama_decode(ctx, batch);
            llama_batch_free(batch);
            if (ret != 0) {
                fprintf(stderr, "error: decode failed at token %zu (ret=%d)\n", i + ctx_pos, ret);
                goto done;
            }

            // Extract features for ALL tokens in this batch
            int32_t n_extract = batch_size;
            for (int l = 0; l < n_feature_layers; l++) {
                int32_t n_layer_tokens = use_layer_inp
                    ? llama_get_embeddings_layer_inp_n_tokens(ctx, (uint32_t)layer_indices[l])
                    : llama_get_layer_output_n_tokens(ctx, layer_indices[l]);
                if (n_layer_tokens != batch_size) {
                    fprintf(stderr, "\nwarning: layer %d output has %d tokens, batch has %d\n",
                        layer_indices[l], n_layer_tokens, batch_size);
                }
                n_extract = std::min(n_extract, n_layer_tokens);
            }
            if (n_extract <= 0) {
                fprintf(stderr, "\nerror: no layer tokens captured for batch at token %zu\n", i + ctx_pos);
                goto done;
            }

            float * layer_outs[EAGLE3_MAX_LAYERS] = {nullptr};
            bool ok = true;
            for (int l = 0; l < n_feature_layers; l++) {
                layer_outs[l] = use_layer_inp
                    ? llama_get_embeddings_layer_inp(ctx, (uint32_t)layer_indices[l])
                    : llama_get_layer_output(ctx, layer_indices[l]);
                if (!layer_outs[l]) {
                    fprintf(stderr, "error: layer output %d (layer %d) is null\n", l, layer_indices[l]);
                    ok = false;
                    break;
                }
            }
            if (!ok) goto done;

            // Bulk-build all rows for this batch into a single contiguous buffer
            // and fwrite once.  fwrite of N small chunks vs one big chunk is the
            // same on libc buffered IO, but fewer per-token branches help.
            std::vector<float> batch_features((size_t)n_extract * n_feature_layers * n_embd);
            for (int t = 0; t < n_extract; t++) {
                for (int l = 0; l < n_feature_layers; l++) {
                    memcpy(&batch_features[((size_t)t * n_feature_layers + l) * n_embd],
                           layer_outs[l] + (size_t)t * n_embd,
                           (size_t)n_embd * sizeof(float));
                }
                extracted_token_ids.push_back(all_tokens[i + ctx_pos + t]);
                tokens_extracted++;
            }
            fwrite(batch_features.data(), sizeof(float),
                   (size_t)n_extract * n_feature_layers * n_embd, f_features);

            ctx_pos += batch_size;

            // Progress reporting
            if (tokens_extracted % 1000 == 0 || i + ctx_pos >= all_tokens.size()) {
                int64_t t_now = ggml_time_us();
                double elapsed = (t_now - t_start) / 1e6;
                double tok_per_sec = tokens_extracted / std::max(elapsed, 1e-9);
                fprintf(stderr, "\r[%zu/%zu] %.1f tok/s, %.1fs elapsed",
                    tokens_extracted, all_tokens.size(), tok_per_sec, elapsed);
            }
        }

        i += ctx_remaining;
    }
    done:
    fprintf(stderr, "\n");

    // Rewrite n_tokens in header
    fseek(f_features, (long)n_tokens_offset, SEEK_SET);
    fwrite(&tokens_extracted, sizeof(uint64_t), 1, f_features);
    fclose(f_features);

    // Write token IDs file
    {
        FILE * f_tokens = fopen(tokens_path.c_str(), "wb");
        if (!f_tokens) {
            fprintf(stderr, "error: cannot open token file '%s'\n", tokens_path.c_str());
        } else {
            fwrite(&tokens_extracted, sizeof(uint64_t), 1, f_tokens);
            fwrite(extracted_token_ids.data(), sizeof(int32_t), extracted_token_ids.size(), f_tokens);
            fclose(f_tokens);
        }
    }

    int64_t t_end = ggml_time_us();
    double total_time = (t_end - t_start) / 1e6;

    fprintf(stderr, "\nDone!\n");
    fprintf(stderr, "  Tokens extracted: %llu\n", (unsigned long long)tokens_extracted);
    fprintf(stderr, "  Feature file:     %s (%zu bytes)\n",
        features_path.c_str(),
        (size_t)(header_size + tokens_extracted * n_feature_layers * n_embd * sizeof(float)));
    fprintf(stderr, "  Token file:       %s\n", tokens_path.c_str());
    fprintf(stderr, "  Layers (%d):      [", n_feature_layers);
    for (int i = 0; i < n_feature_layers; i++) {
        fprintf(stderr, "%s%d", i ? ", " : "", layer_indices[i]);
    }
    fprintf(stderr, "]\n");
    fprintf(stderr, "  Time:             %.1fs (%.1f tok/s)\n",
        total_time, tokens_extracted / std::max(total_time, 1e-9));

    llama_free(ctx);
    llama_model_free(model);

    return 0;
}
