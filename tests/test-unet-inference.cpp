// Test U-Net inference with real weights
//
// This test:
// 1. Loads a U-Net model from GGUF
// 2. Creates test inputs (latent, timestep, text embedding)
// 3. Builds and executes the denoising graph
// 4. Verifies the output dimensions and values

#include "llama-unet.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>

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
        printf("Usage: %s <unet-model.gguf>\n", argv[0]);
        printf("\nExample:\n");
        printf("  %s /tmp/sd15-gguf/sd15-unet-f16.gguf\n", argv[0]);
        return 1;
    }

    const char * model_path = argv[1];

    printf("Loading U-Net from: %s\n", model_path);

    // Load U-Net model
    struct llama_unet_ctx * unet = llama_unet_load(model_path);
    if (!unet) {
        printf("Failed to load U-Net model\n");
        return 1;
    }

    printf("U-Net loaded successfully\n");
    auto params = llama_unet_get_params(unet);
    printf("  Type: %s\n", llama_unet_type_name(params.type));
    printf("  Model channels: %d\n", params.model_channels);
    printf("  Context dim: %d\n", params.context_dim);
    printf("  Num res blocks: %d\n", params.num_res_blocks);
    printf("  Time embed dim: %d\n", params.time_embed_dim);
    printf("  Params: %.2fM\n", llama_unet_n_params(unet) / 1e6);

    // Test dimensions (small for fast testing)
    // SD1.5 expects latent size = image_size / 8
    // For 64x64 image -> 8x8 latent
    const int latent_w = 8;
    const int latent_h = 8;
    const int latent_c = 4;  // VAE latent channels
    const int batch = 1;

    // Text embedding: [seq_len, context_dim]
    const int seq_len = 7;  // Short prompt
    const int context_dim = params.context_dim;

    printf("\nTest inputs:\n");
    printf("  Latent: [%d, %d, %d, %d]\n", latent_w, latent_h, latent_c, batch);
    printf("  Text embed: [%d, %d]\n", seq_len, context_dim);

    // Initialize CPU backend
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!backend) {
        printf("Failed to init backend\n");
        llama_unet_free(unet);
        return 1;
    }

    // Create context for graph building with no_alloc = true
    // U-Net is large, need substantial context space
    size_t ctx_size = 1024 * 1024 * 1024; // 1 GB for tensor descriptors
    struct ggml_init_params ggml_params = {
        /*.mem_size   = */ ctx_size,
        /*.mem_buffer = */ nullptr,
        /*.no_alloc   = */ true,
    };
    struct ggml_context * ctx = ggml_init(ggml_params);
    if (!ctx) {
        printf("Failed to create GGML context\n");
        ggml_backend_free(backend);
        llama_unet_free(unet);
        return 1;
    }

    // Create input tensors
    // Latent: [W, H, C, N] in GGML format
    struct ggml_tensor * latent = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, latent_w, latent_h, latent_c, batch);
    ggml_set_name(latent, "latent");
    ggml_set_input(latent);

    // Timestep: scalar
    struct ggml_tensor * timestep = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_set_name(timestep, "timestep");
    ggml_set_input(timestep);

    // Text embedding: [context_dim, seq_len] in GGML format (transposed from PyTorch)
    struct ggml_tensor * text_embed = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, context_dim, seq_len);
    ggml_set_name(text_embed, "text_embed");
    ggml_set_input(text_embed);

    printf("\nInput tensors:\n");
    print_tensor_info("latent", latent);
    print_tensor_info("timestep", timestep);
    print_tensor_info("text_embed", text_embed);

    // Build U-Net graph
    printf("\nBuilding U-Net graph...\n");
    struct ggml_cgraph * graph = ggml_new_graph_custom(ctx, 16384, false);
    struct ggml_tensor * noise_pred = llama_unet_build_graph(
        unet, ctx, graph, latent, timestep, text_embed, nullptr, nullptr,
        nullptr, 0);

    if (!noise_pred) {
        printf("Failed to build U-Net graph\n");
        ggml_free(ctx);
        ggml_backend_free(backend);
        llama_unet_free(unet);
        return 1;
    }

    // Mark output tensor
    ggml_set_output(noise_pred);

    printf("U-Net graph built successfully!\n");
    printf("  Graph nodes: %d\n", ggml_graph_n_nodes(graph));
    print_tensor_info("noise_pred (output)", noise_pred);

    // Use graph allocator for proper memory management
    printf("\nAllocating graph with gallocr...\n");
    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!allocr) {
        printf("Failed to create graph allocator\n");
        ggml_free(ctx);
        ggml_backend_free(backend);
        llama_unet_free(unet);
        return 1;
    }

    // Reserve memory for the graph
    if (!ggml_gallocr_reserve(allocr, graph)) {
        printf("Failed to reserve graph memory\n");
        ggml_gallocr_free(allocr);
        ggml_free(ctx);
        ggml_backend_free(backend);
        llama_unet_free(unet);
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
        llama_unet_free(unet);
        return 1;
    }

    // Fill inputs with test data
    printf("Setting input tensors...\n");

    // Random latent (simulating noisy latent from diffusion)
    std::vector<float> latent_data(latent_w * latent_h * latent_c);
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (float & v : latent_data) {
        v = dist(rng);
    }
    ggml_backend_tensor_set(latent, latent_data.data(), 0, latent_data.size() * sizeof(float));

    // Timestep (middle of diffusion process, ~500 out of 1000)
    float ts_value = 500.0f;
    ggml_backend_tensor_set(timestep, &ts_value, 0, sizeof(float));

    // Text embedding (random, simulating CLIP output)
    std::vector<float> text_data(seq_len * context_dim);
    for (float & v : text_data) {
        v = dist(rng) * 0.1f;  // Small values typical for text embeddings
    }
    ggml_backend_tensor_set(text_embed, text_data.data(), 0, text_data.size() * sizeof(float));

    // Compute the graph
    printf("\nComputing U-Net graph...\n");
    enum ggml_status status = ggml_backend_graph_compute(backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        printf("Graph computation failed with status %d\n", (int)status);
        ggml_gallocr_free(allocr);
        ggml_free(ctx);
        ggml_backend_free(backend);
        llama_unet_free(unet);
        return 1;
    }

    printf("U-Net graph computed successfully!\n");

    // Read output
    int output_w = noise_pred->ne[0];
    int output_h = noise_pred->ne[1];
    int output_c = noise_pred->ne[2];
    int output_n = noise_pred->ne[3];
    printf("\nOutput dimensions: [%d, %d, %d, %d]\n", output_w, output_h, output_c, output_n);

    // Verify dimensions match input
    if (output_w == latent_w && output_h == latent_h && output_c == latent_c && output_n == batch) {
        printf("SUCCESS: Output dimensions match input!\n");
    } else {
        printf("WARNING: Expected [%d, %d, %d, %d], got [%d, %d, %d, %d]\n",
               latent_w, latent_h, latent_c, batch, output_w, output_h, output_c, output_n);
    }

    // Read output values
    std::vector<float> output_data(output_w * output_h * output_c * output_n);
    ggml_backend_tensor_get(noise_pred, output_data.data(), 0, output_data.size() * sizeof(float));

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

    // Print first few values
    printf("\nFirst 10 output values:\n");
    for (int i = 0; i < std::min(10, (int)output_data.size()); i++) {
        printf("  [%d] = %.6f\n", i, output_data[i]);
    }

    // Basic sanity check
    bool values_ok = true;
    if (std::isnan(mean) || std::isinf(mean)) {
        printf("\nERROR: Output contains NaN or Inf values!\n");
        values_ok = false;
    }

    // Cleanup
    ggml_gallocr_free(allocr);
    ggml_free(ctx);
    ggml_backend_free(backend);
    llama_unet_free(unet);

    if (values_ok) {
        printf("\nTest completed successfully!\n");
        return 0;
    } else {
        return 1;
    }
}
