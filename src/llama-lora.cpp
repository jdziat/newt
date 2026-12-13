// LoRA loading and merge-on-load for diffusion models
// Supports GGUF format with lora_down/lora_up weight pairs
//
// Merge-on-load approach: W' = W + (alpha/rank) * scale * (B @ A)
// Modifies model weights in place at load time, no forward pass changes needed.

#include "llama-lora.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <map>

// LoRA weight pair - stores A (down) and B (up) projection tensors
struct llama_lora_weight_pair {
    std::string name;       // Base tensor name (without lora_down/lora_up suffix)
    struct ggml_tensor * a; // Down projection: [in_features, rank] (transposed: ne[0]=in, ne[1]=rank)
    struct ggml_tensor * b; // Up projection:   [rank, out_features] (transposed: ne[0]=rank, ne[1]=out)
};

// Internal LoRA context structure
struct llama_lora_ctx {
    std::string name;                   // LoRA adapter name
    int rank;                           // LoRA rank (r)
    float alpha;                        // LoRA alpha scaling factor

    std::vector<llama_lora_weight_pair> weight_pairs;

    // GGML context for tensor metadata
    struct ggml_context * ggml_ctx;

    // Backend buffer holding tensor data
    ggml_backend_buffer_t buffer;
};

// Helper: extract base name from lora tensor name
// "model.unet.down.0.lora_down.weight" -> "model.unet.down.0"
static std::string extract_base_name(const std::string & tensor_name) {
    size_t pos = tensor_name.find(".lora_down.weight");
    if (pos != std::string::npos) {
        return tensor_name.substr(0, pos);
    }
    pos = tensor_name.find(".lora_up.weight");
    if (pos != std::string::npos) {
        return tensor_name.substr(0, pos);
    }
    // Also handle .lora_a / .lora_b naming (used by some converters)
    pos = tensor_name.find(".lora_a");
    if (pos != std::string::npos) {
        return tensor_name.substr(0, pos);
    }
    pos = tensor_name.find(".lora_b");
    if (pos != std::string::npos) {
        return tensor_name.substr(0, pos);
    }
    return "";
}

static bool is_lora_down(const std::string & name) {
    return name.find(".lora_down.weight") != std::string::npos ||
           name.find(".lora_a") != std::string::npos;
}

static bool is_lora_up(const std::string & name) {
    return name.find(".lora_up.weight") != std::string::npos ||
           name.find(".lora_b") != std::string::npos;
}

struct llama_lora_ctx * llama_lora_load(const char * path) {
    if (path == nullptr) {
        fprintf(stderr, "%s: error: path is null\n", __func__);
        return nullptr;
    }

    FILE * f = fopen(path, "rb");
    if (f == nullptr) {
        fprintf(stderr, "%s: error: failed to open file '%s'\n", __func__, path);
        return nullptr;
    }
    fclose(f);

    // Initialize GGUF with meta-only context to get tensor shapes
    struct ggml_context * ctx_meta = nullptr;
    struct gguf_init_params gguf_params = {
        /*.no_alloc = */ true,
        /*.ctx      = */ &ctx_meta,
    };

    struct gguf_context * gguf_ctx = gguf_init_from_file(path, gguf_params);
    if (gguf_ctx == nullptr) {
        fprintf(stderr, "%s: error: failed to load GGUF file '%s'\n", __func__, path);
        return nullptr;
    }

    auto * ctx = new llama_lora_ctx();
    ctx->buffer = nullptr;

    // Extract LoRA metadata
    int64_t key_name = gguf_find_key(gguf_ctx, "lora.name");
    if (key_name >= 0) {
        ctx->name = gguf_get_val_str(gguf_ctx, key_name);
    } else {
        std::string filepath(path);
        size_t last_slash = filepath.find_last_of("/\\");
        size_t start = (last_slash == std::string::npos) ? 0 : last_slash + 1;
        size_t last_dot = filepath.find_last_of('.');
        if (last_dot != std::string::npos && last_dot > start) {
            ctx->name = filepath.substr(start, last_dot - start);
        } else {
            ctx->name = filepath.substr(start);
        }
    }

    int64_t key_rank = gguf_find_key(gguf_ctx, "lora.rank");
    if (key_rank >= 0) {
        ctx->rank = (int)gguf_get_val_i32(gguf_ctx, key_rank);
    } else {
        ctx->rank = 0;  // Will be inferred from tensor shapes
    }

    int64_t key_alpha = gguf_find_key(gguf_ctx, "lora.alpha");
    if (key_alpha >= 0) {
        ctx->alpha = gguf_get_val_f32(gguf_ctx, key_alpha);
    } else {
        ctx->alpha = 0.0f;  // Will default to rank later
    }

    // Collect tensor pairs: map base_name -> {down_tensor_name, up_tensor_name}
    int64_t n_tensors = gguf_get_n_tensors(gguf_ctx);
    std::map<std::string, std::pair<std::string, std::string>> tensor_pairs;

    for (int64_t i = 0; i < n_tensors; i++) {
        const char * name = gguf_get_tensor_name(gguf_ctx, i);
        std::string name_str(name);

        std::string base = extract_base_name(name_str);
        if (base.empty()) {
            continue;
        }

        if (is_lora_down(name_str)) {
            tensor_pairs[base].first = name_str;
        } else if (is_lora_up(name_str)) {
            tensor_pairs[base].second = name_str;
        }
    }

    // Create GGML context for tensor metadata (no_alloc = true, we'll use backend buffer)
    size_t ctx_size = ggml_tensor_overhead() * (size_t)n_tensors + 1024;
    struct ggml_init_params params = {
        /*.mem_size   = */ ctx_size,
        /*.mem_buffer = */ nullptr,
        /*.no_alloc   = */ true,
    };
    ctx->ggml_ctx = ggml_init(params);

    if (ctx->ggml_ctx == nullptr) {
        fprintf(stderr, "%s: error: failed to create GGML context\n", __func__);
        gguf_free(gguf_ctx);
        if (ctx_meta) ggml_free(ctx_meta);
        delete ctx;
        return nullptr;
    }

    // Build weight pairs with tensor metadata from the meta context
    for (const auto & pair : tensor_pairs) {
        if (pair.second.first.empty() || pair.second.second.empty()) {
            fprintf(stderr, "%s: warning: incomplete LoRA pair for '%s'\n",
                    __func__, pair.first.c_str());
            continue;
        }

        // Find tensors in meta context to get their shapes
        struct ggml_tensor * meta_a = ggml_get_tensor(ctx_meta, pair.second.first.c_str());
        struct ggml_tensor * meta_b = ggml_get_tensor(ctx_meta, pair.second.second.c_str());

        if (!meta_a || !meta_b) {
            fprintf(stderr, "%s: warning: could not find tensors for pair '%s'\n",
                    __func__, pair.first.c_str());
            continue;
        }

        // Create duplicate tensors in our context (just metadata, no data yet)
        struct ggml_tensor * tensor_a = ggml_dup_tensor(ctx->ggml_ctx, meta_a);
        struct ggml_tensor * tensor_b = ggml_dup_tensor(ctx->ggml_ctx, meta_b);
        ggml_set_name(tensor_a, meta_a->name);
        ggml_set_name(tensor_b, meta_b->name);

        llama_lora_weight_pair wp;
        wp.name = pair.first;
        wp.a = tensor_a;
        wp.b = tensor_b;

        ctx->weight_pairs.push_back(wp);
    }

    // Infer rank from first valid tensor pair
    if (ctx->rank == 0 && !ctx->weight_pairs.empty()) {
        // A tensor shape: [in_features, rank] -> ne[1] is rank
        ctx->rank = (int)ctx->weight_pairs[0].a->ne[1];
    }

    // Default alpha to rank if not specified (scaling factor of 1.0)
    if (ctx->alpha == 0.0f) {
        ctx->alpha = (float)ctx->rank;
    }

    // Allocate backend buffer and load tensor data from GGUF file
    {
        // Use CPU backend for LoRA tensors (will be merged then freed)
        ggml_backend_t cpu_backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (!cpu_backend) {
            fprintf(stderr, "%s: error: failed to init CPU backend\n", __func__);
            gguf_free(gguf_ctx);
            if (ctx_meta) ggml_free(ctx_meta);
            ggml_free(ctx->ggml_ctx);
            delete ctx;
            return nullptr;
        }

        ctx->buffer = ggml_backend_alloc_ctx_tensors(ctx->ggml_ctx, cpu_backend);
        ggml_backend_free(cpu_backend);

        if (!ctx->buffer) {
            fprintf(stderr, "%s: error: failed to allocate tensor buffer\n", __func__);
            gguf_free(gguf_ctx);
            if (ctx_meta) ggml_free(ctx_meta);
            ggml_free(ctx->ggml_ctx);
            delete ctx;
            return nullptr;
        }

        // Read tensor data from GGUF file
        FILE * fp = fopen(path, "rb");
        if (!fp) {
            fprintf(stderr, "%s: error: failed to reopen file for reading\n", __func__);
            ggml_backend_buffer_free(ctx->buffer);
            gguf_free(gguf_ctx);
            if (ctx_meta) ggml_free(ctx_meta);
            ggml_free(ctx->ggml_ctx);
            delete ctx;
            return nullptr;
        }

        std::vector<uint8_t> read_buf;
        for (auto & wp : ctx->weight_pairs) {
            // Load A tensor
            {
                int64_t idx = gguf_find_tensor(gguf_ctx, wp.a->name);
                if (idx >= 0) {
                    size_t offs = gguf_get_data_offset(gguf_ctx) + gguf_get_tensor_offset(gguf_ctx, idx);
                    size_t size = ggml_nbytes(wp.a);
                    read_buf.resize(size);
                    fseek(fp, (long)offs, SEEK_SET);
                    size_t n_read = fread(read_buf.data(), 1, size, fp);
                    if (n_read == size) {
                        ggml_backend_tensor_set(wp.a, read_buf.data(), 0, size);
                    } else {
                        fprintf(stderr, "%s: warning: short read for tensor '%s'\n", __func__, wp.a->name);
                    }
                }
            }
            // Load B tensor
            {
                int64_t idx = gguf_find_tensor(gguf_ctx, wp.b->name);
                if (idx >= 0) {
                    size_t offs = gguf_get_data_offset(gguf_ctx) + gguf_get_tensor_offset(gguf_ctx, idx);
                    size_t size = ggml_nbytes(wp.b);
                    read_buf.resize(size);
                    fseek(fp, (long)offs, SEEK_SET);
                    size_t n_read = fread(read_buf.data(), 1, size, fp);
                    if (n_read == size) {
                        ggml_backend_tensor_set(wp.b, read_buf.data(), 0, size);
                    } else {
                        fprintf(stderr, "%s: warning: short read for tensor '%s'\n", __func__, wp.b->name);
                    }
                }
            }
        }
        fclose(fp);
    }

    printf("%s: loaded LoRA '%s' with %zu weight pairs, rank=%d, alpha=%.1f\n",
           __func__, ctx->name.c_str(), ctx->weight_pairs.size(), ctx->rank, ctx->alpha);

    gguf_free(gguf_ctx);
    if (ctx_meta) ggml_free(ctx_meta);
    return ctx;
}

void llama_lora_free(struct llama_lora_ctx * ctx) {
    if (ctx == nullptr) {
        return;
    }

    if (ctx->buffer != nullptr) {
        ggml_backend_buffer_free(ctx->buffer);
    }

    if (ctx->ggml_ctx != nullptr) {
        ggml_free(ctx->ggml_ctx);
    }

    delete ctx;
}

const char * llama_lora_get_name(const struct llama_lora_ctx * ctx) {
    if (ctx == nullptr) {
        return nullptr;
    }
    return ctx->name.c_str();
}

int llama_lora_get_rank(const struct llama_lora_ctx * ctx) {
    if (ctx == nullptr) {
        return 0;
    }
    return ctx->rank;
}

float llama_lora_get_alpha(const struct llama_lora_ctx * ctx) {
    if (ctx == nullptr) {
        return 0.0f;
    }
    return ctx->alpha;
}

int llama_lora_count_halves_in_file(const char * path) {
    struct gguf_init_params ip = { /*no_alloc =*/ true, /*ctx =*/ nullptr };
    struct gguf_context * g = gguf_init_from_file(path, ip);
    if (!g) {
        return -1;
    }
    int n_halves = 0;
    const int64_t nt = gguf_get_n_tensors(g);
    for (int64_t i = 0; i < nt; i++) {
        const std::string nm = gguf_get_tensor_name(g, i);
        // The same two spellings the loader pairs by (is_lora_down/is_lora_up
        // above): the converter's `.lora_a`/`.lora_b` and the diffusers-style
        // `.lora_down.weight`/`.lora_up.weight`.
        if (nm.find(".lora_a") != std::string::npos || nm.find(".lora_b") != std::string::npos ||
            nm.find(".lora_down.weight") != std::string::npos ||
            nm.find(".lora_up.weight") != std::string::npos) {
            n_halves++;
        }
    }
    gguf_free(g);
    return n_halves;
}

int llama_lora_get_num_pairs(const struct llama_lora_ctx * ctx) {
    if (ctx == nullptr) {
        return 0;
    }
    return (int)ctx->weight_pairs.size();
}

const char * llama_lora_get_pair_name(const struct llama_lora_ctx * ctx, int index) {
    if (ctx == nullptr || index < 0 || index >= (int)ctx->weight_pairs.size()) {
        return nullptr;
    }
    return ctx->weight_pairs[index].name.c_str();
}

struct ggml_tensor * llama_lora_get_tensor_a(const struct llama_lora_ctx * ctx, int index) {
    if (ctx == nullptr || index < 0 || index >= (int)ctx->weight_pairs.size()) {
        return nullptr;
    }
    return ctx->weight_pairs[index].a;
}

struct ggml_tensor * llama_lora_get_tensor_b(const struct llama_lora_ctx * ctx, int index) {
    if (ctx == nullptr || index < 0 || index >= (int)ctx->weight_pairs.size()) {
        return nullptr;
    }
    return ctx->weight_pairs[index].b;
}

// Strip common prefixes from LoRA tensor names to match model tensor names
// LoRA files use "lora.unet.down.0.weight" or "lora_unet_down_blocks_0_attentions_0_to_q"
// Model uses "diffusion.unet.down.0.weight" etc.
static std::string lora_name_to_model_name(const std::string & lora_name) {
    std::string name = lora_name;

    // Strip "lora." or "lora_" prefix
    if (name.substr(0, 5) == "lora.") {
        name = name.substr(5);
    } else if (name.substr(0, 5) == "lora_") {
        name = name.substr(5);
    }

    // Add "diffusion." prefix if not present and starts with known component
    if (name.substr(0, 10) != "diffusion.") {
        if (name.substr(0, 5) == "unet." ||
            name.substr(0, 4) == "dit." ||
            name.substr(0, 4) == "vae." ||
            name.substr(0, 13) == "text_encoder.") {
            name = "diffusion." + name;
        }
    }

    return name;
}

// -- Host-memory merge helpers ----------------------------------------------
//
// The merge normally runs through ggml_backend_tensor_get/set, which REQUIRES
// a buffer: every tensor it touches must have been placed by a backend. That
// holds for the image/DiT path, but NOT for a model whose weights live in a
// GGUF data blob loaded with no_alloc=false -- there each tensor's ->data is a
// pointer INTO one host malloc and ->buffer is NULL, and the backend calls
// abort with "tensor buffer not set" (found by the first real LTX-2.5 adapter
// merge, 2026-09-14).
//
// A tensor is host-mergeable when its data is ordinary host memory: no buffer
// (GGUF blob) or a buffer the backend itself reports as host memory. Device
// tensors keep the existing backend path unchanged.
//
// WHY NOT A POINTER-RANGE TEST. This asked whether ->data lies inside its own
// buffer, which is true of EVERY correctly allocated tensor, a CUDA weight
// included: ggml_backend_buffer_get_base on a CUDA buffer returns the DEVICE
// base, and the device pointer is of course inside the device buffer. So every
// offloaded weight was classified as host memory and the merge dereferenced a
// device address from the CPU. That is the SIGSEGV a Krea-2 image request with
// an adapter hit on the server (-ngl 99, 2026-09-15): the fault was the F16
// store in lora_merge_host_tensor against blocks.0.attn.gate.weight, whose
// 6144x6144 buffer lives on CUDA0. ggml_backend_buffer_is_host is the backend's
// own answer to this question and is the only thing that may decide it.

static bool lora_tensor_host_mergeable(const struct ggml_tensor * t) {
    if (t == nullptr || t->data == nullptr) {
        return false;
    }
    if (t->buffer == nullptr) {
        return true;   // GGUF blob or bare host allocation
    }
    return ggml_backend_buffer_is_host(t->buffer);
}

// B@A in fp32 into `delta` [in*out], with the caller's scale folded in.
// Layouts are ggml column-major: A_data[k*in + i] for [in, rank];
// B_data[j*rank + k] for [rank, out].
static void lora_compute_delta(const float * a_data, const float * b_data,
                               int64_t in_features, int64_t rank, int64_t out_features,
                               float scale, std::vector<float> & delta) {
    std::fill(delta.begin(), delta.end(), 0.0f);
    for (int64_t j = 0; j < out_features; j++) {
        for (int64_t k = 0; k < rank; k++) {
            const float b_val = b_data[j*rank + k] * scale;
            if (b_val == 0.0f) {
                continue;
            }
            const float * a_row = a_data + k*in_features;
            float * d_row = delta.data() + j*in_features;
            for (int64_t i = 0; i < in_features; i++) {
                d_row[i] += b_val * a_row[i];
            }
        }
    }
}

// Dequantize one model weight to fp32, add delta (skipping exact zeros so a
// no-op merge stays bit-exact, including -0.0), and write the result back in
// the tensor's own storage -- host memory only.
static bool lora_merge_host_tensor(struct ggml_tensor * target, const float * delta,
                                   int64_t n_elements) {
    uint8_t * raw = (uint8_t *) target->data;

    if (target->type == GGML_TYPE_F32) {
        float * w = (float *) raw;
        for (int64_t i = 0; i < n_elements; i++) {
            if (delta[i] != 0.0f) {
                w[i] += delta[i];
            }
        }
        return true;
    }

    if (target->type == GGML_TYPE_F16) {
        ggml_fp16_t * w = (ggml_fp16_t *) raw;
        for (int64_t i = 0; i < n_elements; i++) {
            if (delta[i] != 0.0f) {
                w[i] = ggml_fp32_to_fp16(ggml_fp16_to_fp32(w[i]) + delta[i]);
            }
        }
        return true;
    }

    const struct ggml_type_traits * traits = ggml_get_type_traits(target->type);
    if (traits == nullptr || traits->to_float == nullptr) {
        return false;
    }
    const struct ggml_type_traits_cpu * cpu_traits = ggml_get_type_traits_cpu(target->type);
    if (cpu_traits == nullptr || cpu_traits->from_float == nullptr) {
        return false;
    }

    // AN ALL-ZERO DELTA IS A NO-OP AND MUST NOT TOUCH THE TARGET. A quantised
    // target is dequantised and REQUANTISED below, and that round trip is not
    // a fixed point for every type and every tensor: measured, Q5_K moved 28
    // of 1408 bytes at scale 0 in tests/test-lora.cpp, and the LTX-2.5
    // adapter contract's scale-0 render on a Q4_K checkpoint differed from the
    // base. This is the path the video merge takes (host weights, before they
    // migrate to the device). The check sits AFTER the type-support tests so
    // scale 0 still validates that the adapter could be merged at all: it is
    // the identity CONTROL, and a control that skips the checks controls
    // nothing.
    bool any_delta = false;
    for (int64_t i = 0; i < n_elements; i++) {
        if (delta[i] != 0.0f) { any_delta = true; break; }
    }
    if (!any_delta) {
        return true;
    }

    std::vector<float> w(n_elements);
    traits->to_float(raw, w.data(), n_elements);
    for (int64_t i = 0; i < n_elements; i++) {
        if (delta[i] != 0.0f) {
            w[i] += delta[i];
        }
    }
    cpu_traits->from_float(w.data(), raw, n_elements);
    return true;
}

int llama_lora_apply(
    struct llama_lora_ctx * ctx,
    const char ** tensor_names,
    struct ggml_tensor ** tensors,
    int n_tensors,
    float scale
) {
    if (ctx == nullptr || tensor_names == nullptr || tensors == nullptr || n_tensors <= 0) {
        return 0;
    }

    // Build lookup map from tensor names
    std::map<std::string, struct ggml_tensor *> tensor_map;
    for (int i = 0; i < n_tensors; i++) {
        if (tensor_names[i] && tensors[i]) {
            tensor_map[tensor_names[i]] = tensors[i];
        }
    }

    float lora_scale = (ctx->alpha / (float)ctx->rank) * scale;
    int applied = 0;

    printf("%s: applying LoRA '%s' (rank=%d, alpha=%.1f, scale=%.2f, effective=%.4f) to %d model tensors\n",
           __func__, ctx->name.c_str(), ctx->rank, ctx->alpha, scale, lora_scale, n_tensors);

    for (const auto & wp : ctx->weight_pairs) {
        if (!wp.a || !wp.b) {
            continue;
        }

        // Try to find matching model tensor
        std::string model_name = lora_name_to_model_name(wp.name);
        std::string model_name_weight = model_name + ".weight";

        struct ggml_tensor * target = nullptr;
        auto it = tensor_map.find(model_name);
        if (it != tensor_map.end()) {
            target = it->second;
        } else {
            it = tensor_map.find(model_name_weight);
            if (it != tensor_map.end()) {
                target = it->second;
            }
        }

        if (!target) {
            // Try without diffusion. prefix
            if (model_name.substr(0, 10) == "diffusion.") {
                std::string short_name = model_name.substr(10);
                it = tensor_map.find(short_name);
                if (it != tensor_map.end()) {
                    target = it->second;
                } else {
                    it = tensor_map.find(short_name + ".weight");
                    if (it != tensor_map.end()) {
                        target = it->second;
                    }
                }
            }
        }

        if (!target) {
            continue;  // No matching model tensor — skip silently
        }

        // Validate shapes: A is [in_features, rank], B is [rank, out_features]
        // In ggml: A->ne[0]=in_features, A->ne[1]=rank; B->ne[0]=rank, B->ne[1]=out_features
        // Model weight: [in_features, out_features] (2D) or [kW, kH, in_ch, out_ch] (4D conv)
        if (wp.a->ne[1] != wp.b->ne[0]) {
            fprintf(stderr, "%s: warning: rank mismatch for '%s': A.ne[1]=%lld != B.ne[0]=%lld\n",
                    __func__, wp.name.c_str(), (long long)wp.a->ne[1], (long long)wp.b->ne[0]);
            continue;
        }

        int64_t in_features  = wp.a->ne[0];
        int64_t rank         = wp.a->ne[1];
        int64_t out_features = wp.b->ne[1];

        // For 4D conv model weights, compute flattened dimensions:
        // ggml stores [kW, kH, in_ch, out_ch] → in_features = kW*kH*in_ch, out_features = out_ch
        int64_t model_in  = target->ne[0];
        int64_t model_out = target->ne[1];
        for (int d = 2; d < GGML_MAX_DIMS; d++) {
            if (d == (int)(ggml_n_dims(target) - 1)) {
                // Last dimension is out_features
                model_out = target->ne[d];
            } else if (target->ne[d] > 1) {
                model_in *= target->ne[d];
            }
        }

        // For 4D tensors, recalculate: in = product of all dims except last, out = last dim
        if (ggml_n_dims(target) > 2) {
            model_in = 1;
            for (int d = 0; d < (int)ggml_n_dims(target) - 1; d++) {
                model_in *= target->ne[d];
            }
            model_out = target->ne[ggml_n_dims(target) - 1];
        }

        // Verify model tensor dimensions match
        if (model_in != in_features || model_out != out_features) {
            // Try transposed interpretation
            if (model_in == out_features && model_out == in_features) {
                // Model weight is transposed relative to LoRA — swap interpretation
            } else {
                fprintf(stderr, "%s: warning: shape mismatch for '%s': model[%lld,%lld] vs LoRA A[%lld,%lld] B[%lld,%lld]\n",
                        __func__, wp.name.c_str(),
                        (long long)model_in, (long long)model_out,
                        (long long)wp.a->ne[0], (long long)wp.a->ne[1],
                        (long long)wp.b->ne[0], (long long)wp.b->ne[1]);
                continue;
            }
        }

        // Use flattened dimensions for merge (works for both 2D and 4D)
        in_features = model_in;
        out_features = model_out;

        // HOST FAST PATH. When the LoRA halves AND the model weight are all
        // plain host memory (GGUF-blob pointers or CPU-buffered), do the merge
        // in place with no backend involvement at all. This is not just a
        // speed-up: it is the only path that can serve a model loaded through
        // gguf no_alloc=false, whose weights have no buffer for
        // ggml_backend_tensor_get/set to route through (see the block comment
        // above lora_tensor_host_mergeable). The backend path below is
        // unchanged for everything that has one.
        if (lora_tensor_host_mergeable(wp.a) && lora_tensor_host_mergeable(wp.b) &&
            lora_tensor_host_mergeable(target)) {
            std::vector<float> delta((size_t)(in_features * out_features), 0.0f);
            const float * a_ptr = nullptr;
            const float * b_ptr = nullptr;
            std::vector<float> a_f32, b_f32;   // owners when dequantizing

            if (wp.a->type == GGML_TYPE_F32) {
                a_ptr = (const float *) wp.a->data;
            } else if (wp.a->type == GGML_TYPE_F16) {
                const ggml_fp16_t * fp16 = (const ggml_fp16_t *) wp.a->data;
                a_f32.resize((size_t)(in_features * rank));
                for (int64_t i = 0; i < in_features * rank; i++) {
                    a_f32[i] = ggml_fp16_to_fp32(fp16[i]);
                }
                a_ptr = a_f32.data();
            } else {
                const struct ggml_type_traits * traits = ggml_get_type_traits(wp.a->type);
                if (traits == nullptr || traits->to_float == nullptr) {
                    fprintf(stderr, "%s: warning: unsupported LoRA tensor type %d for '%s'\n",
                            __func__, wp.a->type, wp.name.c_str());
                    continue;
                }
                a_f32.resize((size_t)(in_features * rank));
                traits->to_float(wp.a->data, a_f32.data(), in_features * rank);
                a_ptr = a_f32.data();
            }

            if (wp.b->type == GGML_TYPE_F32) {
                b_ptr = (const float *) wp.b->data;
            } else if (wp.b->type == GGML_TYPE_F16) {
                const ggml_fp16_t * fp16 = (const ggml_fp16_t *) wp.b->data;
                b_f32.resize((size_t)(rank * out_features));
                for (int64_t i = 0; i < rank * out_features; i++) {
                    b_f32[i] = ggml_fp16_to_fp32(fp16[i]);
                }
                b_ptr = b_f32.data();
            } else {
                const struct ggml_type_traits * traits = ggml_get_type_traits(wp.b->type);
                if (traits == nullptr || traits->to_float == nullptr) {
                    fprintf(stderr, "%s: warning: unsupported LoRA tensor type %d for '%s'\n",
                            __func__, wp.b->type, wp.name.c_str());
                    continue;
                }
                b_f32.resize((size_t)(rank * out_features));
                traits->to_float(wp.b->data, b_f32.data(), rank * out_features);
                b_ptr = b_f32.data();
            }

            lora_compute_delta(a_ptr, b_ptr, in_features, rank, out_features,
                               lora_scale, delta);

            if (!lora_merge_host_tensor(target, delta.data(), in_features * out_features)) {
                fprintf(stderr, "%s: warning: cannot merge into tensor '%s' (type %d) on the "
                                "host path -- skipping\n",
                        __func__, wp.name.c_str(), target->type);
                continue;
            }
            applied++;
            continue;
        }

        // Compute delta = lora_scale * (B @ A) on CPU
        // Read LoRA tensors to CPU (they're already on CPU buffer)
        size_t a_bytes = ggml_nbytes(wp.a);
        size_t b_bytes = ggml_nbytes(wp.b);
        std::vector<float> a_data(in_features * rank);
        std::vector<float> b_data(rank * out_features);

        // Handle quantized LoRA tensors by dequantizing to f32
        if (wp.a->type == GGML_TYPE_F32) {
            ggml_backend_tensor_get(wp.a, a_data.data(), 0, a_bytes);
        } else if (wp.a->type == GGML_TYPE_F16) {
            std::vector<uint8_t> raw(a_bytes);
            ggml_backend_tensor_get(wp.a, raw.data(), 0, a_bytes);
            const ggml_fp16_t * fp16 = (const ggml_fp16_t *)raw.data();
            for (int64_t i = 0; i < in_features * rank; i++) {
                a_data[i] = ggml_fp16_to_fp32(fp16[i]);
            }
        } else {
            fprintf(stderr, "%s: warning: unsupported LoRA tensor type %d for '%s'\n",
                    __func__, wp.a->type, wp.name.c_str());
            continue;
        }

        if (wp.b->type == GGML_TYPE_F32) {
            ggml_backend_tensor_get(wp.b, b_data.data(), 0, b_bytes);
        } else if (wp.b->type == GGML_TYPE_F16) {
            std::vector<uint8_t> raw(b_bytes);
            ggml_backend_tensor_get(wp.b, raw.data(), 0, b_bytes);
            const ggml_fp16_t * fp16 = (const ggml_fp16_t *)raw.data();
            for (int64_t i = 0; i < rank * out_features; i++) {
                b_data[i] = ggml_fp16_to_fp32(fp16[i]);
            }
        } else {
            fprintf(stderr, "%s: warning: unsupported LoRA tensor type %d for '%s'\n",
                    __func__, wp.b->type, wp.name.c_str());
            continue;
        }

        // Compute delta = B @ A (matmul)
        // A: [in_features, rank] stored column-major: a_data[col * in_features + row]
        // B: [rank, out_features] stored column-major: b_data[col * rank + row]
        // Result: [in_features, out_features]
        std::vector<float> delta(in_features * out_features, 0.0f);

        for (int64_t j = 0; j < out_features; j++) {
            for (int64_t k = 0; k < rank; k++) {
                float b_val = b_data[j * rank + k] * lora_scale;
                for (int64_t i = 0; i < in_features; i++) {
                    delta[j * in_features + i] += b_val * a_data[k * in_features + i];
                }
            }
        }

        // Read model weight, add delta, write back
        size_t target_bytes = ggml_nbytes(target);
        int64_t n_elements = in_features * out_features;

        // Whether this pair's delta is entirely zero (scale 0, or an adapter
        // whose delta underflows). Consulted in the quantized branch below,
        // AFTER its type checks, so a zero merge still validates the target.
        bool any_delta = false;
        for (int64_t i = 0; i < n_elements; i++) {
            if (delta[i] != 0.0f) { any_delta = true; break; }
        }
        // A zero delta must leave the stored bits untouched, including the sign
        // of zero: -0.0f + 0.0f rounds to +0.0f under IEEE-754, so an
        // unconditional add silently flips every negative-zero weight during a
        // no-op merge (scale 0.0, or any pair whose delta underflows to zero).
        // Skipping the add — rather than adding and hoping it round-trips —
        // keeps a zero-delta merge bit-exact on F32/F16 and, via the
        // dequantize/requantize round trip below, on BF16 too.
        if (target->type == GGML_TYPE_F32) {
            std::vector<float> weight(n_elements);
            ggml_backend_tensor_get(target, weight.data(), 0, target_bytes);
            for (int64_t i = 0; i < n_elements; i++) {
                if (delta[i] != 0.0f) {
                    weight[i] += delta[i];
                }
            }
            ggml_backend_tensor_set(target, weight.data(), 0, target_bytes);
        } else if (target->type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> weight(n_elements);
            ggml_backend_tensor_get(target, weight.data(), 0, target_bytes);
            for (int64_t i = 0; i < n_elements; i++) {
                if (delta[i] != 0.0f) {
                    float val = ggml_fp16_to_fp32(weight[i]) + delta[i];
                    weight[i] = ggml_fp32_to_fp16(val);
                }
            }
            ggml_backend_tensor_set(target, weight.data(), 0, target_bytes);
        } else if (ggml_get_type_traits(target->type)->to_float != nullptr) {
            // Quantized tensor: dequantize → merge → requantize
            const struct ggml_type_traits * traits = ggml_get_type_traits(target->type);
            const struct ggml_type_traits_cpu * cpu_traits = ggml_get_type_traits_cpu(target->type);

            if (cpu_traits == nullptr || cpu_traits->from_float == nullptr) {
                fprintf(stderr, "%s: warning: no requantize function for tensor '%s' (type %d) — skipping\n",
                        __func__, model_name.c_str(), target->type);
                continue;
            }
            // AN ALL-ZERO DELTA MUST NOT TOUCH A QUANTIZED TARGET. It would be
            // dequantized and REQUANTIZED below, and Q4_K/Q5_K/Q6_K block
            // scales and minima do not round-trip: the LTX-2.5 adapter contract
            // rendered a scale-0 merge that differed from the base (sha
            // fc3160d006ea44d4 vs cebf366db2acae07, identical seeds). Placed
            // after the type checks so scale 0 remains an identity CONTROL.
            if (!any_delta) {
                applied++;
                continue;
            }

            // Dequantize to f32
            std::vector<uint8_t> raw(target_bytes);
            ggml_backend_tensor_get(target, raw.data(), 0, target_bytes);

            std::vector<float> weight(n_elements);
            traits->to_float(raw.data(), weight.data(), n_elements);

            // Apply delta (skip zero deltas — see the comment above for why).
            for (int64_t i = 0; i < n_elements; i++) {
                if (delta[i] != 0.0f) {
                    weight[i] += delta[i];
                }
            }

            // Requantize back to original type
            cpu_traits->from_float(weight.data(), raw.data(), n_elements);
            ggml_backend_tensor_set(target, raw.data(), 0, target_bytes);
        } else {
            fprintf(stderr, "%s: warning: cannot merge into tensor '%s' (type %d) — skipping\n",
                    __func__, model_name.c_str(), target->type);
            continue;
        }

        applied++;
    }

    printf("%s: applied %d/%zu LoRA weight pairs\n", __func__, applied, ctx->weight_pairs.size());
    return applied;
}
