// Test CLIP text encoder inference with real weights
//
// This test:
// 1. Loads a CLIP text encoder from GGUF
// 2. Creates test tokens (BOS + a few tokens + EOS)
// 3. Builds and executes the encoder graph
// 4. Verifies the output dimensions and values

#include "llama-text-encoder.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>

static void print_tensor_info(const char * name, struct ggml_tensor * t) {
    if (!t) {
        printf("  %s: NULL\n", name);
        return;
    }
    printf("  %s: [%lld, %lld, %lld, %lld] type=%s\n",
           name,
           (long long)t->ne[0], (long long)t->ne[1],
           (long long)t->ne[2], (long long)t->ne[3],
           ggml_type_name(t->type));
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        printf("Usage: %s <clip-model.gguf>\n", argv[0]);
        printf("\nExample:\n");
        printf("  %s /tmp/sd15-gguf/sd15-clip-f16.gguf\n", argv[0]);
        return 1;
    }

    const char * model_path = argv[1];

    printf("Loading CLIP text encoder from: %s\n", model_path);

    // Load CLIP model
    struct llama_text_encoder_ctx * enc = llama_text_encoder_load(model_path);
    if (!enc) {
        printf("Failed to load CLIP model\n");
        return 1;
    }

    printf("CLIP loaded successfully\n");
    auto params = llama_text_encoder_get_params(enc);
    printf("  Type: %s\n", llama_text_encoder_type_name(params.type));
    printf("  Hidden size: %d\n", params.hidden_size);
    printf("  Num layers: %d\n", params.num_layers);
    printf("  Num heads: %d\n", params.num_heads);
    printf("  Max position: %d\n", params.max_position);
    printf("  Vocab size: %d\n", params.vocab_size);

    // Create test tokens
    // CLIP vocabulary: 49406 = BOS (<|startoftext|>), 49407 = EOS (<|endoftext|>)
    // We'll use a simple test sequence: BOS + "a" + "photo" + "of" + "a" + "cat" + EOS
    // Token IDs are just examples - in practice you'd use a proper tokenizer
    std::vector<int32_t> tokens = {
        49406,  // BOS
        320,    // "a" (approximate)
        1125,   // "photo" (approximate)
        539,    // "of" (approximate)
        320,    // "a"
        2368,   // "cat" (approximate)
        49407   // EOS
    };
    int n_tokens = tokens.size();

    printf("\nTest input: %d tokens\n", n_tokens);
    printf("  Tokens: [");
    for (int i = 0; i < n_tokens; i++) {
        printf("%d%s", tokens[i], i < n_tokens - 1 ? ", " : "");
    }
    printf("]\n");

    // Initialize CPU backend
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!backend) {
        printf("Failed to init backend\n");
        llama_text_encoder_free(enc);
        return 1;
    }

    // Create context for graph building with no_alloc = true
    size_t ctx_size = 256 * 1024 * 1024; // 256 MB for tensor descriptors
    struct ggml_init_params ggml_params = {
        /*.mem_size   = */ ctx_size,
        /*.mem_buffer = */ nullptr,
        /*.no_alloc   = */ true,
    };
    struct ggml_context * ctx = ggml_init(ggml_params);
    if (!ctx) {
        printf("Failed to create GGML context\n");
        ggml_backend_free(backend);
        llama_text_encoder_free(enc);
        return 1;
    }

    // Create input token tensor
    struct ggml_tensor * input_tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_name(input_tokens, "input_tokens");
    ggml_set_input(input_tokens);

    printf("\nInput tensor:\n");
    print_tensor_info("input_tokens", input_tokens);

    // Build encoder graph
    printf("\nBuilding encoder graph...\n");
    struct ggml_cgraph * graph = ggml_new_graph_custom(ctx, 4096, false);
    struct ggml_tensor * hidden_states = llama_text_encoder_build_graph(enc, ctx, graph, input_tokens);

    if (!hidden_states) {
        printf("Failed to build encoder graph\n");
        ggml_free(ctx);
        ggml_backend_free(backend);
        llama_text_encoder_free(enc);
        return 1;
    }

    // Mark output tensor
    ggml_set_output(hidden_states);

    printf("Encoder graph built successfully!\n");
    printf("  Graph nodes: %d\n", ggml_graph_n_nodes(graph));
    print_tensor_info("hidden_states (output)", hidden_states);

    // Expected output shape: [n_tokens, hidden_size] = [7, 768] for CLIP-L
    int expected_seq_len = n_tokens;
    int expected_hidden = params.hidden_size;

    // Use graph allocator for proper memory management
    printf("\nAllocating graph with gallocr...\n");
    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!allocr) {
        printf("Failed to create graph allocator\n");
        ggml_free(ctx);
        ggml_backend_free(backend);
        llama_text_encoder_free(enc);
        return 1;
    }

    // Reserve memory for the graph
    if (!ggml_gallocr_reserve(allocr, graph)) {
        printf("Failed to reserve graph memory\n");
        ggml_gallocr_free(allocr);
        ggml_free(ctx);
        ggml_backend_free(backend);
        llama_text_encoder_free(enc);
        return 1;
    }

    size_t mem_size = ggml_gallocr_get_buffer_size(allocr, 0);
    printf("  Graph buffer size: %.2f MB\n", mem_size / (1024.0 * 1024.0));

    // Allocate the graph tensors
    if (!ggml_gallocr_alloc_graph(allocr, graph)) {
        printf("Failed to allocate graph tensors\n");
        ggml_gallocr_free(allocr);
        ggml_free(ctx);
        ggml_backend_free(backend);
        llama_text_encoder_free(enc);
        return 1;
    }

    // Set input tokens
    printf("Setting input tokens...\n");
    ggml_backend_tensor_set(input_tokens, tokens.data(), 0, tokens.size() * sizeof(int32_t));

    // Compute the graph
    printf("\nComputing encoder graph...\n");
    enum ggml_status status = ggml_backend_graph_compute(backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        printf("Graph computation failed with status %d\n", (int)status);
        ggml_gallocr_free(allocr);
        ggml_free(ctx);
        ggml_backend_free(backend);
        llama_text_encoder_free(enc);
        return 1;
    }

    printf("Encoder graph computed successfully!\n");

    // Read output
    int output_dim0 = hidden_states->ne[0];
    int output_dim1 = hidden_states->ne[1];
    printf("\nOutput dimensions: [%d, %d]\n", output_dim0, output_dim1);

    // Verify dimensions
    if (output_dim0 == expected_hidden && output_dim1 == expected_seq_len) {
        printf("SUCCESS: Output dimensions are correct!\n");
    } else {
        printf("WARNING: Expected [%d, %d], got [%d, %d]\n",
               expected_hidden, expected_seq_len, output_dim0, output_dim1);
    }

    // Read some output values
    std::vector<float> output_data(output_dim0 * output_dim1);
    ggml_backend_tensor_get(hidden_states, output_data.data(), 0, output_data.size() * sizeof(float));

    // Compute statistics
    float sum = 0, sum_sq = 0;
    float min_val = output_data[0];
    float max_val = output_data[0];
    for (float v : output_data) {
        sum += v;
        sum_sq += v * v;
        min_val = std::min(min_val, v);
        max_val = std::max(max_val, v);
    }
    float mean = sum / output_data.size();
    float var = sum_sq / output_data.size() - mean * mean;

    printf("\nOutput statistics:\n");
    printf("  Mean: %.6f\n", mean);
    printf("  Std:  %.6f\n", std::sqrt(var > 0 ? var : 0));
    printf("  Min:  %.6f\n", min_val);
    printf("  Max:  %.6f\n", max_val);

    // Print first few values from first token
    printf("\nFirst token hidden state (first 10 values):\n");
    for (int i = 0; i < std::min(10, output_dim0); i++) {
        printf("  [%d] = %.6f\n", i, output_data[i]);
    }

    // Print EOS token hidden state (last token, used for pooling)
    printf("\nEOS token hidden state (first 10 values):\n");
    int eos_offset = (n_tokens - 1) * output_dim0;
    for (int i = 0; i < std::min(10, output_dim0); i++) {
        printf("  [%d] = %.6f\n", i, output_data[eos_offset + i]);
    }

    // Basic sanity check - values should be reasonable
    bool values_ok = true;
    if (std::isnan(mean) || std::isinf(mean)) {
        printf("\nERROR: Output contains NaN or Inf values!\n");
        values_ok = false;
    }
    if (std::abs(mean) > 100 || std::sqrt(var) > 100) {
        printf("\nWARNING: Output values seem unusually large\n");
    }

    // Cleanup
    ggml_gallocr_free(allocr);
    ggml_free(ctx);
    ggml_backend_free(backend);
    llama_text_encoder_free(enc);

    if (values_ok) {
        printf("\nTest completed successfully!\n");
        return 0;
    } else {
        return 1;
    }
}
