#include "vlm-dataset.h"

#include "mtmd.h"
#include "mtmd-helper.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <random>
#include <string>

using json = nlohmann::json;

vlm_training_dataset vlm_dataset_load(const vlm_dataset_config & config) {
    vlm_training_dataset dataset;
    std::vector<vlm_training_sample> all_samples;

    std::ifstream file(config.jsonl_path);
    if (!file.is_open()) {
        fprintf(stderr, "%s: failed to open %s\n", __func__, config.jsonl_path.c_str());
        return dataset;
    }

    std::string line;
    int line_num = 0;
    while (std::getline(file, line)) {
        line_num++;
        if (line.empty()) {
            continue;
        }
        try {
            auto j = json::parse(line);
            vlm_training_sample s;
            s.image_path = j.at("image").get<std::string>();
            s.prompt     = j.value("prompt", std::string("OCR:"));
            s.completion = j.at("completion").get<std::string>();
            all_samples.push_back(std::move(s));
            if (config.max_samples > 0 && (int)all_samples.size() >= config.max_samples) {
                break;
            }
        } catch (const std::exception & e) {
            fprintf(stderr, "%s: skipping invalid line %d: %s\n", __func__, line_num, e.what());
        }
    }

    if (all_samples.empty()) {
        fprintf(stderr, "%s: no valid samples found in %s\n", __func__, config.jsonl_path.c_str());
        return dataset;
    }

    // Shuffle deterministically
    std::mt19937 rng(config.seed);
    std::shuffle(all_samples.begin(), all_samples.end(), rng);

    // Split into train / val / test
    const int n = (int)all_samples.size();
    const int n_test  = (int)(n * config.test_split);
    const int n_val   = (int)(n * config.val_split);
    const int n_train = n - n_val - n_test;

    if (n_train <= 0) {
        fprintf(stderr, "%s: no training samples after split (n=%d, val=%.2f, test=%.2f)\n",
                __func__, n, config.val_split, config.test_split);
        return dataset;
    }

    dataset.train.assign(
        all_samples.begin(),
        all_samples.begin() + n_train);
    dataset.val.assign(
        all_samples.begin() + n_train,
        all_samples.begin() + n_train + n_val);
    dataset.test.assign(
        all_samples.begin() + n_train + n_val,
        all_samples.end());

    fprintf(stderr, "%s: loaded %d samples (%d train, %d val, %d test)\n",
            __func__, n, n_train, n_val, n_test);

    return dataset;
}

vlm_encoded_sample vlm_encode_sample(
        const vlm_training_sample  & sample,
        const llama_vocab     * vocab,
        const llama_model     * model,
        mtmd_context               * mtmd_ctx) {
    vlm_encoded_sample result = {};
    const int n_embd       = llama_model_n_embd_inp(model);
    result.n_embd          = n_embd;
    result.n_visual_tokens = 0;
    result.img_start_pos   = -1;
    result.image_path      = sample.image_path;

    // 1. Load image via mtmd helper
    mtmd_helper_bitmap_wrapper bmp_wrap = mtmd_helper_bitmap_init_from_file(
        mtmd_ctx, sample.image_path.c_str(), false, mtmd_helper_init_opt_default());
    if (bmp_wrap.video_ctx) {
        mtmd_helper_video_free(bmp_wrap.video_ctx);
    }
    mtmd_bitmap * bmp = bmp_wrap.bitmap;
    if (!bmp) {
        fprintf(stderr, "%s: failed to load image: %s\n", __func__, sample.image_path.c_str());
        return result;
    }

    // 2. Build prompt string with media marker for mtmd_tokenize
    //    The marker tells mtmd where to insert image tokens.
    const char * marker = mtmd_default_marker();
    std::string full_prompt = sample.prompt + marker;

    mtmd_input_text text_input;
    text_input.text          = full_prompt.c_str();
    text_input.text_len      = full_prompt.size();
    text_input.add_special   = true;   // allow BOS
    text_input.parse_special = true;   // parse special tokens like the media marker

    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    const mtmd_bitmap * bitmaps[] = { bmp };

    int32_t tok_res = mtmd_tokenize(mtmd_ctx, chunks, &text_input, bitmaps, 1);
    if (tok_res != 0) {
        fprintf(stderr, "%s: mtmd_tokenize failed for %s (error %d)\n",
                __func__, sample.image_path.c_str(), tok_res);
        mtmd_bitmap_free(bmp);
        mtmd_input_chunks_free(chunks);
        return result;
    }

    // 3. Walk chunks to build the prompt portion of the token sequence
    const size_t n_chunks = mtmd_input_chunks_size(chunks);
    for (size_t ci = 0; ci < n_chunks; ci++) {
        const mtmd_input_chunk * chunk = mtmd_input_chunks_get(chunks, ci);
        enum mtmd_input_chunk_type ctype = mtmd_input_chunk_get_type(chunk);

        if (ctype == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            // Text tokens from the prompt
            size_t n_tok = 0;
            const llama_token * toks = mtmd_input_chunk_get_tokens_text(chunk, &n_tok);
            for (size_t t = 0; t < n_tok; t++) {
                result.tokens.push_back(toks[t]);
                result.loss_mask.push_back(0.0f);  // no loss on prompt tokens
            }
        } else if (ctype == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            // Multi-image not supported — fail if we already have image embeddings
            if (result.n_visual_tokens > 0) {
                fprintf(stderr, "%s: multiple image chunks not supported for %s\n",
                        __func__, sample.image_path.c_str());
                mtmd_bitmap_free(bmp);
                mtmd_input_chunks_free(chunks);
                result.tokens.clear();
                result.loss_mask.clear();
                result.embeddings.clear();
                return result;
            }

            // Image chunk: encode through vision tower to get embeddings
            int32_t enc_res = mtmd_encode_chunk(mtmd_ctx, chunk);
            if (enc_res != 0) {
                fprintf(stderr, "%s: mtmd_encode_chunk failed for %s (error %d)\n",
                        __func__, sample.image_path.c_str(), enc_res);
                mtmd_bitmap_free(bmp);
                mtmd_input_chunks_free(chunks);
                // Return partial result as failure (tokens will be partially filled)
                result.tokens.clear();
                result.loss_mask.clear();
                result.embeddings.clear();
                return result;
            }

            float * embd = mtmd_get_output_embd(mtmd_ctx);
            const size_t n_img_tokens = mtmd_input_chunk_get_n_tokens(chunk);

            result.img_start_pos   = (int)result.tokens.size();
            result.n_visual_tokens = (int)n_img_tokens;

            // Copy embeddings: n_img_tokens * n_embd floats
            const size_t embd_total = n_img_tokens * (size_t)n_embd;
            result.embeddings.assign(embd, embd + embd_total);

            // Add placeholder tokens (value 0) for image positions
            // During training, these positions will use the embeddings directly
            // instead of looking up the token embedding table.
            for (size_t t = 0; t < n_img_tokens; t++) {
                result.tokens.push_back(0);
                result.loss_mask.push_back(0.0f);  // no loss on image tokens
            }
        }
        // MTMD_INPUT_CHUNK_TYPE_AUDIO not expected for VLM training, skip
    }

    // Verify we got image embeddings — fail if no image chunk was found
    if (result.n_visual_tokens == 0) {
        fprintf(stderr, "%s: no image chunk found in mtmd output for %s\n",
                __func__, sample.image_path.c_str());
        mtmd_bitmap_free(bmp);
        mtmd_input_chunks_free(chunks);
        result.tokens.clear();
        result.loss_mask.clear();
        return result;
    }

    // 4. Tokenize completion text and append
    //    Use llama_tokenize directly: no BOS (already have prompt), no special parsing
    const int32_t comp_len = (int32_t)sample.completion.size();
    // Allocate generous buffer (worst case: every byte becomes a token, plus some margin)
    std::vector<llama_token> comp_tokens(comp_len + 64);
    int32_t n_comp = llama_tokenize(
        vocab,
        sample.completion.c_str(),
        comp_len,
        comp_tokens.data(),
        (int32_t)comp_tokens.size(),
        false,   // add_special = false (no BOS for completion)
        false);  // parse_special = false

    if (n_comp < 0) {
        // Buffer too small — resize and retry
        comp_tokens.resize(-n_comp);
        n_comp = llama_tokenize(
            vocab,
            sample.completion.c_str(),
            comp_len,
            comp_tokens.data(),
            (int32_t)comp_tokens.size(),
            false,
            false);
    }

    if (n_comp < 0) {
        fprintf(stderr, "%s: failed to tokenize completion for %s\n",
                __func__, sample.image_path.c_str());
        mtmd_bitmap_free(bmp);
        mtmd_input_chunks_free(chunks);
        result.tokens.clear();
        result.loss_mask.clear();
        result.embeddings.clear();
        return result;
    }

    for (int32_t i = 0; i < n_comp; i++) {
        result.tokens.push_back(comp_tokens[i]);
        result.loss_mask.push_back(1.0f);  // compute loss on completion tokens
    }

    // 5. Append EOS token
    llama_token eos = llama_vocab_eos(vocab);
    if (eos != LLAMA_TOKEN_NULL) {
        result.tokens.push_back(eos);
        result.loss_mask.push_back(1.0f);  // include EOS in loss
    }

    // Cleanup
    mtmd_bitmap_free(bmp);
    mtmd_input_chunks_free(chunks);

    return result;
}

bool vlm_compute_full_embeddings(
        vlm_encoded_sample       & sample,
        const struct ggml_tensor * tok_embd) {

    const int n_tokens = (int)sample.tokens.size();
    const int n_embd   = sample.n_embd;

    if (n_tokens == 0 || n_embd == 0) {
        fprintf(stderr, "%s: invalid sample (n_tokens=%d, n_embd=%d)\n",
                __func__, n_tokens, n_embd);
        return false;
    }

    if (!tok_embd) {
        fprintf(stderr, "%s: tok_embd tensor is null\n", __func__);
        return false;
    }

    // Validate tok_embd shape: [n_embd_base, n_vocab]
    // n_embd may be larger than tok_embd->ne[0] when DeepStack is used
    // (e.g., Qwen3-VL: n_embd_inp=8192 = 2048 base + 3*2048 DeepStack).
    // Text tokens use only the first tok_embd->ne[0] dims, the rest are zero-filled.
    const int n_embd_base = (int)tok_embd->ne[0];
    if (n_embd_base <= 0) {
        fprintf(stderr, "%s: tok_embd ne[0]=%d invalid\n", __func__, n_embd_base);
        return false;
    }

    // Save the original image-only embeddings before we overwrite them
    std::vector<float> img_embd;
    if (sample.n_visual_tokens > 0 && sample.img_start_pos >= 0) {
        const size_t img_embd_size = (size_t)sample.n_visual_tokens * n_embd;
        if (sample.embeddings.size() >= img_embd_size) {
            img_embd.assign(sample.embeddings.begin(),
                            sample.embeddings.begin() + img_embd_size);
        } else {
            fprintf(stderr, "%s: embeddings too small for %d visual tokens "
                    "(have %zu, need %zu)\n", __func__,
                    sample.n_visual_tokens, sample.embeddings.size(), img_embd_size);
            return false;
        }
    }

    // Get type traits for dequantization
    const struct ggml_type_traits * traits = ggml_get_type_traits(tok_embd->type);
    const bool is_f32  = (tok_embd->type == GGML_TYPE_F32);

    // For quantized types, we need the to_float dequantizer
    if (!is_f32 && (!traits || !traits->to_float)) {
        fprintf(stderr, "%s: unsupported embedding type %s (no to_float)\n",
                __func__, ggml_type_name(tok_embd->type));
        return false;
    }

    // Row stride in bytes (nb[1] for a 2D tensor)
    const size_t row_stride = tok_embd->nb[1];

    // Size of one row in the native type
    const size_t row_bytes = ggml_row_size(tok_embd->type, tok_embd->ne[0]);

    // Temporary buffer for reading one row of raw (possibly quantized) data
    std::vector<uint8_t> row_buf(row_bytes);

    // Allocate the full embedding buffer: n_tokens * n_embd floats
    // Zero-initialize so that DeepStack dims for text tokens are already zero
    std::vector<float> full_embd(n_tokens * n_embd, 0.0f);

    for (int i = 0; i < n_tokens; i++) {
        float * dst = &full_embd[i * n_embd];

        // Check if this position falls within the image region
        if (sample.img_start_pos >= 0 &&
            i >= sample.img_start_pos &&
            i < sample.img_start_pos + sample.n_visual_tokens) {
            // Image position: copy from saved vision embeddings (full n_embd width)
            int emb_idx = i - sample.img_start_pos;
            const float * src = &img_embd[emb_idx * n_embd];
            memcpy(dst, src, n_embd * sizeof(float));
        } else {
            // Text position: look up from token embedding table
            // tok_embd has n_embd_base dims; remaining dims (DeepStack) stay zero
            llama_token token_id = sample.tokens[i];

            // Bounds check against vocabulary size
            const int64_t n_vocab = tok_embd->ne[1];
            if (token_id < 0 || (int64_t)token_id >= n_vocab) {
                fprintf(stderr, "%s: token_id=%d at position %d out of vocab range [0, %lld)\n",
                        __func__, token_id, i, (long long)n_vocab);
                return false;
            }

            // Read the raw row data from the tensor backend
            // ggml_backend_tensor_get handles GPU/CPU memory transparently
            ggml_backend_tensor_get(tok_embd, row_buf.data(),
                                   token_id * row_stride, row_bytes);

            if (is_f32) {
                // F32: direct copy (only n_embd_base dims, rest stay zero)
                memcpy(dst, row_buf.data(), n_embd_base * sizeof(float));
            } else {
                // F16 or quantized: dequantize to F32 via the type's to_float function
                traits->to_float(row_buf.data(), dst, n_embd_base);
            }
        }
    }

    // Replace sample embeddings with the full sequence
    sample.embeddings = std::move(full_embd);

    return true;
}
