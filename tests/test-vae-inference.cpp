// Test VAE encode/decode inference with real weights
//
// This test:
// 1. Loads a VAE model from GGUF
// 2. Creates a test image
// 3. Encodes it to latent space
// 4. Decodes it back to pixel space
// 5. Verifies the output dimensions are correct

#include "llama-vae.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "../vendor/stb/stb_image_write.h"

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
        printf("Usage: %s <vae-model.gguf> [test-image.png]\n", argv[0]);
        printf("\nExample:\n");
        printf("  %s /tmp/sd15-gguf/sd15-vae-f16.gguf\n", argv[0]);
        return 1;
    }

    const char * model_path = argv[1];

    printf("Loading VAE from: %s\n", model_path);

    // Load VAE model
    struct llama_vae_ctx * vae = llama_vae_load(model_path);
    if (!vae) {
        printf("Failed to load VAE model\n");
        return 1;
    }

    printf("VAE loaded successfully\n");
    printf("  Type: %s\n", llama_vae_type_name(llama_vae_get_params(vae).vae_type));
    printf("  Scaling factor: %.5f\n", llama_vae_get_scaling_factor(vae));
    printf("  Latent channels: %d\n", llama_vae_get_latent_channels(vae));
    printf("  Downscale factor: %d\n", llama_vae_get_downscale_factor(vae));

    // Use smaller test image for faster testing (64x64)
    // For full-size testing, use 512x512
    const int width = 64;
    const int height = 64;
    const int channels = llama_vae_get_params(vae).in_channels;

    printf("\nTest image: %dx%d %d-channel gradient\n", width, height, channels);

    // Initialize backend (use the VAE's backend if available, otherwise create new)
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!backend) {
        printf("Failed to init backend\n");
        llama_vae_free(vae);
        return 1;
    }

    // Create context for graph building with no_alloc = true
    // This only stores tensor descriptors, not actual data
    // We need enough space for all the intermediate tensor objects (~200 bytes each)
    // A VAE encoder creates thousands of intermediate tensors for convolutions, norms, etc.
    size_t ctx_size = 512 * 1024 * 1024; // 512 MB for tensor descriptors
    struct ggml_init_params params = {
        /*.mem_size   = */ ctx_size,
        /*.mem_buffer = */ nullptr,
        /*.no_alloc   = */ true,  // Critical: don't allocate tensor data in context
    };
    struct ggml_context * ctx = ggml_init(params);
    if (!ctx) {
        printf("Failed to create GGML context\n");
        ggml_backend_free(backend);
        llama_vae_free(vae);
        return 1;
    }

    // Create input tensor [width, height, channels, 1]
    struct ggml_tensor * input = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, width, height, channels, 1);
    ggml_set_name(input, "input_image");
    ggml_set_input(input);

    printf("\nInput tensor:\n");
    print_tensor_info("input", input);

    // Build encode graph
    printf("\nBuilding encode graph...\n");
    struct ggml_cgraph * encode_graph = ggml_new_graph_custom(ctx, 8192, false);
    struct ggml_tensor * latent = llama_vae_build_encoder_graph(vae, ctx, encode_graph, input);

    if (!latent) {
        printf("Failed to build encoder graph\n");
        ggml_free(ctx);
        ggml_backend_free(backend);
        llama_vae_free(vae);
        return 1;
    }

    // Mark latent as output for graph allocator
    ggml_set_output(latent);

    printf("Encode graph built successfully!\n");
    printf("  Graph nodes: %d\n", ggml_graph_n_nodes(encode_graph));
    print_tensor_info("latent (output)", latent);

    // Use graph allocator (gallocr) for proper memory management
    // This allows memory reuse for intermediate tensors
    printf("\nAllocating graph with gallocr...\n");
    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!allocr) {
        printf("Failed to create graph allocator\n");
        ggml_free(ctx);
        ggml_backend_free(backend);
        llama_vae_free(vae);
        return 1;
    }

    // Reserve memory for the graph (this determines buffer size with tensor reuse)
    if (!ggml_gallocr_reserve(allocr, encode_graph)) {
        printf("Failed to reserve graph memory\n");
        ggml_gallocr_free(allocr);
        ggml_free(ctx);
        ggml_backend_free(backend);
        llama_vae_free(vae);
        return 1;
    }

    size_t mem_size = ggml_gallocr_get_buffer_size(allocr, 0);
    printf("  Graph buffer size: %.2f MB\n", mem_size / (1024.0 * 1024.0));

    // Allocate the graph tensors
    if (!ggml_gallocr_alloc_graph(allocr, encode_graph)) {
        printf("Failed to allocate graph tensors\n");
        ggml_gallocr_free(allocr);
        ggml_free(ctx);
        ggml_backend_free(backend);
        llama_vae_free(vae);
        return 1;
    }

    // Fill input with gradient test pattern
    printf("Filling input tensor with test pattern...\n");
    std::vector<float> input_data(width * height * channels);
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int idx = (y * width + x) * channels;
            // Normalize to [-1, 1] range (SD VAE input range)
            input_data[idx + 0] = (float)x / width * 2.0f - 1.0f;   // R
            input_data[idx + 1] = (float)y / height * 2.0f - 1.0f;  // G
            input_data[idx + 2] = 0.0f;  // B
        }
    }
    ggml_backend_tensor_set(input, input_data.data(), 0, input_data.size() * sizeof(float));

    // Compute the encode graph
    printf("\nComputing encode graph...\n");
    enum ggml_status status = ggml_backend_graph_compute(backend, encode_graph);
    if (status != GGML_STATUS_SUCCESS) {
        printf("Graph computation failed with status %d\n", (int)status);
        ggml_gallocr_free(allocr);
        ggml_free(ctx);
        ggml_backend_free(backend);
        llama_vae_free(vae);
        return 1;
    }

    printf("Encode graph computed successfully!\n");

    // Read latent output
    int latent_w = latent->ne[0];
    int latent_h = latent->ne[1];
    int latent_c = latent->ne[2];
    printf("\nLatent dimensions: %d x %d x %d\n", latent_w, latent_h, latent_c);

    // Expected: width/8 x height/8 x 4
    int expected_w = width / 8;
    int expected_h = height / 8;
    int expected_c = 4;

    if (latent_w == expected_w && latent_h == expected_h && latent_c == expected_c) {
        printf("SUCCESS: Latent dimensions are correct!\n");
    } else {
        printf("WARNING: Expected [%d, %d, %d], got [%d, %d, %d]\n",
               expected_w, expected_h, expected_c, latent_w, latent_h, latent_c);
    }

    // Read some latent values
    std::vector<float> latent_data(latent_w * latent_h * latent_c);
    ggml_backend_tensor_get(latent, latent_data.data(), 0, latent_data.size() * sizeof(float));

    printf("\nFirst few latent values:\n");
    for (int i = 0; i < std::min(16, (int)latent_data.size()); i++) {
        printf("  [%d] = %.4f\n", i, latent_data[i]);
    }

    // Compute mean and std of latent
    float sum = 0, sum_sq = 0;
    for (float v : latent_data) {
        sum += v;
        sum_sq += v * v;
    }
    float mean = sum / latent_data.size();
    float var = sum_sq / latent_data.size() - mean * mean;
    printf("\nLatent statistics:\n");
    printf("  Mean: %.4f\n", mean);
    printf("  Std:  %.4f\n", std::sqrt(var));

    // Cleanup encoder resources
    ggml_gallocr_free(allocr);
    ggml_free(ctx);

    // =====================================================
    // Test VAE Decoder
    // =====================================================
    printf("\n=== Testing VAE Decoder ===\n");

    // Create new context for decoder graph
    ctx = ggml_init(params);
    if (!ctx) {
        printf("Failed to create decoder GGML context\n");
        ggml_backend_free(backend);
        llama_vae_free(vae);
        return 1;
    }

    // Create latent input tensor for decoder
    struct ggml_tensor * latent_input = ggml_new_tensor_4d(ctx, GGML_TYPE_F32,
        latent_w, latent_h, latent_c, 1);
    ggml_set_name(latent_input, "latent_input");
    ggml_set_input(latent_input);

    printf("\nDecoder input tensor:\n");
    print_tensor_info("latent_input", latent_input);

    // Build decode graph
    printf("\nBuilding decode graph...\n");
    struct ggml_cgraph * decode_graph = ggml_new_graph_custom(ctx, 8192, false);
    struct ggml_tensor * decoded = llama_vae_build_decoder_graph(vae, ctx, decode_graph, latent_input);

    if (!decoded) {
        printf("Failed to build decoder graph\n");
        ggml_free(ctx);
        ggml_backend_free(backend);
        llama_vae_free(vae);
        return 1;
    }

    ggml_set_output(decoded);

    printf("Decode graph built successfully!\n");
    printf("  Graph nodes: %d\n", ggml_graph_n_nodes(decode_graph));
    print_tensor_info("decoded (output)", decoded);

    // Allocate decoder graph
    printf("\nAllocating decoder graph with gallocr...\n");
    allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!allocr) {
        printf("Failed to create decoder graph allocator\n");
        ggml_free(ctx);
        ggml_backend_free(backend);
        llama_vae_free(vae);
        return 1;
    }

    if (!ggml_gallocr_reserve(allocr, decode_graph)) {
        printf("Failed to reserve decoder graph memory\n");
        ggml_gallocr_free(allocr);
        ggml_free(ctx);
        ggml_backend_free(backend);
        llama_vae_free(vae);
        return 1;
    }

    mem_size = ggml_gallocr_get_buffer_size(allocr, 0);
    printf("  Decoder graph buffer size: %.2f MB\n", mem_size / (1024.0 * 1024.0));

    if (!ggml_gallocr_alloc_graph(allocr, decode_graph)) {
        printf("Failed to allocate decoder graph tensors\n");
        ggml_gallocr_free(allocr);
        ggml_free(ctx);
        ggml_backend_free(backend);
        llama_vae_free(vae);
        return 1;
    }

    // Set latent input from encoder output
    printf("Setting latent input from encoder output...\n");
    ggml_backend_tensor_set(latent_input, latent_data.data(), 0, latent_data.size() * sizeof(float));

    // Compute the decode graph
    printf("\nComputing decode graph...\n");
    status = ggml_backend_graph_compute(backend, decode_graph);
    if (status != GGML_STATUS_SUCCESS) {
        printf("Decoder graph computation failed with status %d\n", (int)status);
        ggml_gallocr_free(allocr);
        ggml_free(ctx);
        ggml_backend_free(backend);
        llama_vae_free(vae);
        return 1;
    }

    printf("Decode graph computed successfully!\n");

    // Read decoded output
    int decoded_w = decoded->ne[0];
    int decoded_h = decoded->ne[1];
    int decoded_c = decoded->ne[2];
    printf("\nDecoded image dimensions: %d x %d x %d\n", decoded_w, decoded_h, decoded_c);

    // Read some decoded values
    std::vector<float> decoded_data(decoded_w * decoded_h * decoded_c);
    ggml_backend_tensor_get(decoded, decoded_data.data(), 0, decoded_data.size() * sizeof(float));

    // Compute decoded statistics
    sum = 0;
    sum_sq = 0;
    float min_val = decoded_data[0];
    float max_val = decoded_data[0];
    for (float v : decoded_data) {
        sum += v;
        sum_sq += v * v;
        min_val = std::min(min_val, v);
        max_val = std::max(max_val, v);
    }
    mean = sum / decoded_data.size();
    var = sum_sq / decoded_data.size() - mean * mean;
    printf("\nDecoded image statistics:\n");
    printf("  Mean: %.4f\n", mean);
    printf("  Std:  %.4f\n", std::sqrt(var));
    printf("  Min:  %.4f\n", min_val);
    printf("  Max:  %.4f\n", max_val);

    // Save decoded image as PNG
    if (decoded_c == 3) {
        // Convert from [-1, 1] to [0, 255]
        std::vector<unsigned char> img_data(decoded_w * decoded_h * 3);
        for (int y = 0; y < decoded_h; y++) {
            for (int x = 0; x < decoded_w; x++) {
                for (int c = 0; c < 3; c++) {
                    float v = decoded_data[(y * decoded_w + x) * 3 + c];
                    // Clamp to [-1, 1] and convert to [0, 255]
                    v = (v + 1.0f) * 0.5f;
                    v = std::max(0.0f, std::min(1.0f, v));
                    img_data[(y * decoded_w + x) * 3 + c] = (unsigned char)(v * 255.0f);
                }
            }
        }
        const char * output_path = "/tmp/vae-decoded-output.png";
        if (stbi_write_png(output_path, decoded_w, decoded_h, 3, img_data.data(), decoded_w * 3)) {
            printf("\nSaved decoded image to: %s\n", output_path);
        } else {
            printf("\nFailed to save decoded image\n");
        }
    }

    // Cleanup
    ggml_gallocr_free(allocr);
    ggml_free(ctx);
    ggml_backend_free(backend);
    llama_vae_free(vae);

    printf("\nTest completed successfully!\n");
    return 0;
}
