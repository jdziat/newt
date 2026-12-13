#include "convert.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "ggml.h"
#include "gguf.h"

// ---- OutputType helpers ----

OutputType parse_output_type(const std::string & s) {
    if (s == "f32")  return OutputType::F32;
    if (s == "f16")  return OutputType::F16;
    if (s == "bf16") return OutputType::BF16;
    if (s == "q8_0") return OutputType::Q8_0;
    if (s == "q4_k") return OutputType::Q4_K;
    if (s == "q5_k") return OutputType::Q5_K;
    if (s == "q6_k") return OutputType::Q6_K;
    return OutputType::F16;
}

const char * output_type_name(OutputType t) {
    switch (t) {
        case OutputType::F32:  return "f32";
        case OutputType::F16:  return "f16";
        case OutputType::BF16: return "bf16";
        case OutputType::Q8_0: return "q8_0";
        case OutputType::Q4_K: return "q4_k";
        case OutputType::Q5_K: return "q5_k";
        case OutputType::Q6_K: return "q6_k";
    }
    return "f16";
}

static ggml_type output_type_to_ggml(OutputType t) {
    switch (t) {
        case OutputType::F32:  return GGML_TYPE_F32;
        case OutputType::F16:  return GGML_TYPE_F16;
        case OutputType::BF16: return GGML_TYPE_BF16;
        case OutputType::Q8_0: return GGML_TYPE_Q8_0;
        case OutputType::Q4_K: return GGML_TYPE_Q4_K;
        case OutputType::Q5_K: return GGML_TYPE_Q5_K;
        case OutputType::Q6_K: return GGML_TYPE_Q6_K;
    }
    return GGML_TYPE_F16;
}

static ggml_type safetensors_dtype_to_ggml(st_dtype dtype) {
    switch (dtype) {
        case ST_DTYPE_F64:  return GGML_TYPE_F32;  // downcast
        case ST_DTYPE_F32:  return GGML_TYPE_F32;
        case ST_DTYPE_F16:  return GGML_TYPE_F16;
        case ST_DTYPE_BF16: return GGML_TYPE_BF16;
        case ST_DTYPE_I64:  return GGML_TYPE_I32;  // downcast
        case ST_DTYPE_I32:  return GGML_TYPE_I32;
        case ST_DTYPE_I16:  return GGML_TYPE_I16;
        case ST_DTYPE_I8:   return GGML_TYPE_I8;
        case ST_DTYPE_U8:   return GGML_TYPE_I8;
        case ST_DTYPE_BOOL: return GGML_TYPE_I8;
    }
    return GGML_TYPE_F32;
}

// ---- BF16 conversion ----

static void bf16_to_f32(const void * src, float * dst, int64_t n) {
    ggml_bf16_to_fp32_row((const ggml_bf16_t *)src, dst, n);
}

static void f16_to_f32(const void * src, float * dst, int64_t n) {
    const ggml_fp16_t * s = (const ggml_fp16_t *)src;
    for (int64_t i = 0; i < n; i++) {
        dst[i] = ggml_fp16_to_fp32(s[i]);
    }
}

static void f32_to_f16(const float * src, void * dst, int64_t n) {
    ggml_fp16_t * d = (ggml_fp16_t *)dst;
    for (int64_t i = 0; i < n; i++) {
        d[i] = ggml_fp32_to_fp16(src[i]);
    }
}

static void f32_to_bf16(const float * src, void * dst, int64_t n) {
    ggml_fp32_to_bf16_row(src, (ggml_bf16_t *)dst, n);
}

// ---- Tensor conversion ----

// Determine the output ggml type for a tensor given the requested output type.
// Quantized types only apply to 2D+ tensors with compatible dimensions.
static ggml_type get_tensor_output_type(
    const st_tensor_info & info,
    OutputType requested)
{
    ggml_type req = output_type_to_ggml(requested);

    // Only quantize 2D+ tensors with last dim divisible by block size
    bool can_quantize = (info.shape.size() >= 2);
    if (can_quantize) {
        int64_t last_dim = info.shape.back();
        int64_t blk = ggml_blck_size(req);
        if (blk > 0 && last_dim % blk != 0) {
            can_quantize = false;
        }
    }

    // For non-float types (int, bool), keep as-is
    if (info.dtype == ST_DTYPE_I32 || info.dtype == ST_DTYPE_I64 ||
        info.dtype == ST_DTYPE_I16 || info.dtype == ST_DTYPE_I8 ||
        info.dtype == ST_DTYPE_U8  || info.dtype == ST_DTYPE_BOOL) {
        return safetensors_dtype_to_ggml(info.dtype);
    }

    if (can_quantize) {
        return req;
    }

    // Non-quantizable tensor: use F16 for quantized requests, or requested float type
    switch (requested) {
        case OutputType::F32:  return GGML_TYPE_F32;
        case OutputType::BF16: return GGML_TYPE_BF16;
        default:               return GGML_TYPE_F16;
    }
}

// Read tensor data from safetensors, convert to f32 buffer.
// Returns the f32 buffer (caller must free).
static float * read_tensor_as_f32(
    const SafeTensorsReader & reader,
    const std::string & name,
    const st_tensor_info & info,
    int64_t n_elements)
{
    size_t raw_size = reader.tensor_byte_size(info);
    std::vector<uint8_t> raw(raw_size);
    if (reader.read_tensor_raw(name, raw.data(), raw_size) != raw_size) {
        return nullptr;
    }

    float * f32_buf = (float *)malloc(n_elements * sizeof(float));
    if (!f32_buf) return nullptr;

    switch (info.dtype) {
        case ST_DTYPE_F32:
            memcpy(f32_buf, raw.data(), n_elements * sizeof(float));
            break;
        case ST_DTYPE_F16:
            f16_to_f32(raw.data(), f32_buf, n_elements);
            break;
        case ST_DTYPE_BF16:
            bf16_to_f32(raw.data(), f32_buf, n_elements);
            break;
        case ST_DTYPE_F64: {
            const double * src = (const double *)raw.data();
            for (int64_t i = 0; i < n_elements; i++) {
                f32_buf[i] = (float)src[i];
            }
            break;
        }
        default:
            // Integer types — cast to float
            free(f32_buf);
            return nullptr;
    }

    return f32_buf;
}

// ---- Metadata writing ----

static void write_metadata(
    struct gguf_context * gguf_ctx,
    const ArchConfig & config,
    ModelComponent component)
{
    // Architecture
    gguf_set_val_str(gguf_ctx, "general.architecture", "diffusion");
    gguf_set_val_str(gguf_ctx, "diffusion.type", model_arch_name(config.arch));

    if (!config.model_name.empty()) {
        gguf_set_val_str(gguf_ctx, "general.name", config.model_name.c_str());
    }

    // Component flags
    bool has_vae = (component == ModelComponent::VAE || component == ModelComponent::FULL);
    bool has_unet = (component == ModelComponent::UNET || component == ModelComponent::FULL);
    bool has_dit = (component == ModelComponent::DIT || component == ModelComponent::FULL);
    bool has_te = (component == ModelComponent::TEXT_ENCODER || component == ModelComponent::FULL);

    // Adjust: FULL for UNet archs
    if (component == ModelComponent::FULL) {
        if (config.arch == ModelArch::SD15 || config.arch == ModelArch::SD20 ||
            config.arch == ModelArch::SDXL || config.arch == ModelArch::SDXL_TURBO ||
            config.arch == ModelArch::SDXL_LIGHTNING || config.arch == ModelArch::PLAYGROUND_V25 ||
            config.arch == ModelArch::KOLORS || config.arch == ModelArch::SVD ||
            config.arch == ModelArch::MODELSCOPE || config.arch == ModelArch::CASCADE ||
            config.arch == ModelArch::DEEPFLOYD_IF || config.arch == ModelArch::KANDINSKY3) {
            has_dit = false;
        } else {
            has_unet = false;
        }
    }

    gguf_set_val_bool(gguf_ctx, "diffusion.has_vae", has_vae);
    gguf_set_val_bool(gguf_ctx, "diffusion.has_unet", has_unet);
    gguf_set_val_bool(gguf_ctx, "diffusion.has_dit", has_dit);
    gguf_set_val_bool(gguf_ctx, "diffusion.has_text_encoder", has_te);

    // Prediction type
    if (!config.prediction_type.empty()) {
        gguf_set_val_str(gguf_ctx, "diffusion.prediction_type", config.prediction_type.c_str());
    }

    // VAE metadata
    if (config.scaling_factor != 0.0f) {
        gguf_set_val_f32(gguf_ctx, "diffusion.vae.scaling_factor", config.scaling_factor);
    }
    if (config.shift_factor != 0.0f) {
        gguf_set_val_f32(gguf_ctx, "diffusion.vae.shift_factor", config.shift_factor);
    }
    if (config.latent_channels > 0) {
        gguf_set_val_u32(gguf_ctx, "diffusion.vae.latent_channels", (uint32_t)config.latent_channels);
    }

    // UNet metadata
    if (has_unet) {
        if (config.in_channels > 0)
            gguf_set_val_u32(gguf_ctx, "diffusion.unet.in_channels", (uint32_t)config.in_channels);
        if (config.model_channels > 0)
            gguf_set_val_u32(gguf_ctx, "diffusion.unet.model_channels", (uint32_t)config.model_channels);
        if (config.context_dim > 0)
            gguf_set_val_u32(gguf_ctx, "diffusion.unet.context_dim", (uint32_t)config.context_dim);
        if (config.head_dim > 0)
            gguf_set_val_u32(gguf_ctx, "diffusion.unet.head_dim", (uint32_t)config.head_dim);

        // SVD-specific video metadata
        if (config.arch == ModelArch::SVD) {
            gguf_set_val_str(gguf_ctx, "video.type", "svd");
            gguf_set_val_u32(gguf_ctx, "svd.model_channels", (uint32_t)config.model_channels);
            if (config.num_heads > 0)
                gguf_set_val_u32(gguf_ctx, "svd.num_heads", (uint32_t)config.num_heads);
        }
    }

    // DiT metadata
    if (has_dit) {
        if (config.hidden_size > 0)
            gguf_set_val_u32(gguf_ctx, "diffusion.dit.hidden_size", (uint32_t)config.hidden_size);
        if (config.depth > 0)
            gguf_set_val_u32(gguf_ctx, "diffusion.dit.depth", (uint32_t)config.depth);
        if (config.depth_single > 0)
            gguf_set_val_u32(gguf_ctx, "diffusion.dit.depth_single", (uint32_t)config.depth_single);
        if (config.num_heads > 0)
            gguf_set_val_u32(gguf_ctx, "diffusion.dit.num_heads", (uint32_t)config.num_heads);
        if (config.head_dim > 0)
            gguf_set_val_u32(gguf_ctx, "diffusion.dit.head_dim", (uint32_t)config.head_dim);
        if (config.patch_size > 0)
            gguf_set_val_u32(gguf_ctx, "diffusion.dit.patch_size", (uint32_t)config.patch_size);
        if (config.context_dim > 0)
            gguf_set_val_u32(gguf_ctx, "diffusion.dit.context_dim", (uint32_t)config.context_dim);
        if (config.num_kv_heads > 0)
            gguf_set_val_u32(gguf_ctx, "diffusion.dit.num_kv_heads", (uint32_t)config.num_kv_heads);
        if (!config.dit_type.empty())
            gguf_set_val_str(gguf_ctx, "diffusion.dit.type", config.dit_type.c_str());

        // CogVideoX-specific video metadata
        if (config.arch == ModelArch::COGVIDEO) {
            gguf_set_val_str(gguf_ctx, "video.type", "cogvideo");
            if (config.in_channels > 0)
                gguf_set_val_u32(gguf_ctx, "cogvideo.in_channels", (uint32_t)config.in_channels);
            if (config.out_channels > 0)
                gguf_set_val_u32(gguf_ctx, "cogvideo.out_channels", (uint32_t)config.out_channels);
        }
    }

    // Text encoder metadata
    if (has_te) {
        if (config.num_layers > 0)
            gguf_set_val_u32(gguf_ctx, "diffusion.text_encoder.num_layers", (uint32_t)config.num_layers);
    }
}

// ---- Core conversion pipeline ----

int convert_diffusion(
    const std::string & input_path,
    const std::string & output_path,
    ModelComponent component,
    ModelArch arch,
    OutputType out_type,
    bool verbose)
{
    // Load safetensors
    SafeTensorsReader reader(input_path);
    if (reader.has_error()) {
        fprintf(stderr, "Error loading input: %s\n", reader.error().c_str());
        return 1;
    }

    const auto & all_names = reader.tensor_names();
    printf("Loaded %zu tensors from %s\n", all_names.size(), input_path.c_str());

    // Auto-detect architecture
    ArchConfig config;
    if (arch == ModelArch::UNKNOWN) {
        config = detect_architecture(all_names);
        if (config.arch == ModelArch::UNKNOWN) {
            fprintf(stderr, "Error: could not auto-detect architecture. Use --arch to specify.\n");
            return 1;
        }
        printf("Auto-detected architecture: %s\n", model_arch_name(config.arch));
    } else {
        config.arch = arch;
    }

    // Apply defaults
    apply_default_config(config);

    // Use auto-detected component if FULL was requested and we detected single-component
    if (component == ModelComponent::FULL && config.component != ModelComponent::FULL) {
        component = config.component;
    }

    // Filter tensors for the requested component
    std::vector<std::string> tensor_names = filter_tensors(all_names, component, config.arch);
    if (tensor_names.empty()) {
        fprintf(stderr, "Error: no tensors found for component '%s'\n",
                model_component_name(component));
        return 1;
    }
    printf("Converting %zu tensors for component '%s'\n",
           tensor_names.size(), model_component_name(component));

    // Get tensor name mappers
    std::vector<TensorMapper> mappers = get_mappers(component, config.arch);
    if (mappers.empty()) {
        fprintf(stderr, "Error: no tensor name mapper for arch=%s component=%s\n",
                model_arch_name(config.arch), model_component_name(component));
        return 1;
    }

    // Create ggml context for tensor metadata (no actual data stored)
    size_t ctx_size = tensor_names.size() * ggml_tensor_overhead() + 1024;
    struct ggml_init_params ctx_params = {
        /*.mem_size   =*/ ctx_size,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    struct ggml_context * ggml_ctx = ggml_init(ctx_params);
    if (!ggml_ctx) {
        fprintf(stderr, "Error: failed to create ggml context\n");
        return 1;
    }

    // Create GGUF context
    struct gguf_context * gguf_ctx = gguf_init_empty();
    if (!gguf_ctx) {
        ggml_free(ggml_ctx);
        fprintf(stderr, "Error: failed to create GGUF context\n");
        return 1;
    }

    // Write metadata
    write_metadata(gguf_ctx, config, component);

    // Map tensor names and register with GGUF
    struct TensorEntry {
        std::string src_name;   // original safetensors name
        std::string dst_name;   // mapped GGUF name
        ggml_type   out_type;   // output type
        int64_t     n_elements; // total elements
        std::vector<int64_t> shape;
    };
    std::vector<TensorEntry> entries;

    int n_skipped = 0;
    for (const auto & src_name : tensor_names) {
        // Try each mapper
        std::string dst_name;
        for (const auto & mapper : mappers) {
            dst_name = mapper.map(src_name);
            if (!dst_name.empty()) break;
        }
        if (dst_name.empty()) {
            if (verbose) {
                printf("  SKIP (unmapped): %s\n", src_name.c_str());
            }
            n_skipped++;
            continue;
        }

        // Get tensor info
        const st_tensor_info * info = reader.get_info(src_name);
        if (!info) {
            fprintf(stderr, "Warning: tensor info not found: %s\n", src_name.c_str());
            n_skipped++;
            continue;
        }

        // Determine output type
        ggml_type tensor_out_type = get_tensor_output_type(*info, out_type);

        // Compute shape (handle 5D → 2D reshape for Conv3d)
        std::vector<int64_t> shape = info->shape;
        int64_t n_elements = SafeTensorsReader::tensor_n_elements(*info);

        if (shape.size() > 4) {
            // GGUF only supports up to 4D — reshape to 2D
            int64_t first = shape[0];
            int64_t rest = n_elements / first;
            shape = {rest, first};  // ggml is column-major: ne[0]=cols, ne[1]=rows
            if (verbose) {
                printf("  Reshape 5D→2D: %s [%lld, %lld]\n",
                       dst_name.c_str(), (long long)shape[0], (long long)shape[1]);
            }
        }

        // Reverse shape for ggml (safetensors is row-major, ggml is column-major)
        // safetensors shape [out_ch, in_ch, kH, kW] → ggml ne [kW, kH, in_ch, out_ch]
        std::vector<int64_t> ggml_shape(shape.rbegin(), shape.rend());

        // Create ggml tensor for metadata
        struct ggml_tensor * tensor = nullptr;
        switch (ggml_shape.size()) {
            case 1: tensor = ggml_new_tensor_1d(ggml_ctx, tensor_out_type, ggml_shape[0]); break;
            case 2: tensor = ggml_new_tensor_2d(ggml_ctx, tensor_out_type, ggml_shape[0], ggml_shape[1]); break;
            case 3: tensor = ggml_new_tensor_3d(ggml_ctx, tensor_out_type, ggml_shape[0], ggml_shape[1], ggml_shape[2]); break;
            case 4: tensor = ggml_new_tensor_4d(ggml_ctx, tensor_out_type, ggml_shape[0], ggml_shape[1], ggml_shape[2], ggml_shape[3]); break;
            default:
                fprintf(stderr, "Warning: unsupported tensor rank %zu: %s\n", ggml_shape.size(), dst_name.c_str());
                n_skipped++;
                continue;
        }

        ggml_set_name(tensor, dst_name.c_str());
        gguf_add_tensor(gguf_ctx, tensor);

        entries.push_back({src_name, dst_name, tensor_out_type, n_elements, shape});
    }

    printf("Registered %zu tensors, skipped %d\n", entries.size(), n_skipped);

    if (entries.empty()) {
        fprintf(stderr, "Error: no tensors to convert\n");
        gguf_free(gguf_ctx);
        ggml_free(ggml_ctx);
        return 1;
    }

    // Pass 1: Write metadata only
    if (!gguf_write_to_file(gguf_ctx, output_path.c_str(), true)) {
        fprintf(stderr, "Error: failed to write GGUF metadata to %s\n", output_path.c_str());
        gguf_free(gguf_ctx);
        ggml_free(ggml_ctx);
        return 1;
    }

    // Pass 2: Append tensor data
    FILE * fout = fopen(output_path.c_str(), "ab");
    if (!fout) {
        fprintf(stderr, "Error: failed to open output for appending: %s\n", output_path.c_str());
        gguf_free(gguf_ctx);
        ggml_free(ggml_ctx);
        return 1;
    }

    size_t data_offset = gguf_get_data_offset(gguf_ctx);
    int n_converted = 0;

    for (size_t i = 0; i < entries.size(); i++) {
        const auto & entry = entries[i];
        const st_tensor_info * info = reader.get_info(entry.src_name);
        if (!info) continue;

        // Seek to the correct position for this tensor
        size_t tensor_offset = gguf_get_tensor_offset(gguf_ctx, (int64_t)i);
        size_t file_offset = data_offset + tensor_offset;

#ifdef _WIN32
        _fseeki64(fout, (int64_t)file_offset, SEEK_SET);
#else
        fseeko(fout, (off_t)file_offset, SEEK_SET);
#endif

        // Determine what conversion is needed
        bool needs_quantize = (entry.out_type == GGML_TYPE_Q8_0 ||
                               entry.out_type == GGML_TYPE_Q4_K ||
                               entry.out_type == GGML_TYPE_Q5_K ||
                               entry.out_type == GGML_TYPE_Q6_K);
        const bool same_shape_type =
            (entry.out_type == GGML_TYPE_F16  && info->dtype == ST_DTYPE_F16)  ||
            (entry.out_type == GGML_TYPE_BF16 && info->dtype == ST_DTYPE_BF16) ||
            (entry.out_type == GGML_TYPE_F32  && info->dtype == ST_DTYPE_F32);
        const bool needs_f32_intermediate = needs_quantize || !same_shape_type;

        if (needs_f32_intermediate) {
            // Read as F32, then convert/quantize
            float * f32_buf = read_tensor_as_f32(reader, entry.src_name, *info, entry.n_elements);
            if (!f32_buf) {
                fprintf(stderr, "Error: failed to read tensor: %s\n", entry.src_name.c_str());
                fclose(fout);
                gguf_free(gguf_ctx);
                ggml_free(ggml_ctx);
                return 1;
            }

            if (needs_quantize) {
                // Quantize
                size_t out_size = ggml_row_size(entry.out_type, entry.n_elements);
                std::vector<uint8_t> qbuf(out_size);

                int64_t nrows = 1;
                int64_t n_per_row = entry.n_elements;
                if (entry.shape.size() >= 2) {
                    // safetensors shape is [rows, cols, ...] for 2D
                    nrows = entry.shape[0];
                    n_per_row = entry.n_elements / nrows;
                }

                size_t written = ggml_quantize_chunk(entry.out_type, f32_buf, qbuf.data(),
                                                      0, nrows, n_per_row, nullptr);
                fwrite(qbuf.data(), 1, written, fout);
            } else if (entry.out_type == GGML_TYPE_F16) {
                // F32 → F16
                size_t out_size = entry.n_elements * sizeof(ggml_fp16_t);
                std::vector<uint8_t> f16buf(out_size);
                f32_to_f16(f32_buf, f16buf.data(), entry.n_elements);
                fwrite(f16buf.data(), 1, out_size, fout);
            } else if (entry.out_type == GGML_TYPE_BF16) {
                // F32 → BF16
                std::vector<uint8_t> bf16buf((size_t) entry.n_elements * sizeof(ggml_bf16_t));
                f32_to_bf16(f32_buf, bf16buf.data(), entry.n_elements);
                fwrite(bf16buf.data(), 1, bf16buf.size(), fout);
            } else {
                // F32 passthrough
                fwrite(f32_buf, sizeof(float), (size_t)entry.n_elements, fout);
            }

            free(f32_buf);
        } else if (entry.out_type == GGML_TYPE_F16 && info->dtype == ST_DTYPE_F16) {
            // F16 → F16: direct copy
            size_t raw_size = reader.tensor_byte_size(*info);
            std::vector<uint8_t> raw(raw_size);
            reader.read_tensor_raw(entry.src_name, raw.data(), raw_size);
            fwrite(raw.data(), 1, raw_size, fout);
        } else if (entry.out_type == GGML_TYPE_BF16 && info->dtype == ST_DTYPE_BF16) {
            // BF16 → BF16: direct copy
            size_t raw_size = reader.tensor_byte_size(*info);
            std::vector<uint8_t> raw(raw_size);
            reader.read_tensor_raw(entry.src_name, raw.data(), raw_size);
            fwrite(raw.data(), 1, raw_size, fout);
        } else if (entry.out_type == GGML_TYPE_F32 && info->dtype == ST_DTYPE_F32) {
            // F32 → F32: direct copy
            size_t raw_size = reader.tensor_byte_size(*info);
            std::vector<uint8_t> raw(raw_size);
            reader.read_tensor_raw(entry.src_name, raw.data(), raw_size);
            fwrite(raw.data(), 1, raw_size, fout);
        }

        n_converted++;
        if (verbose) {
            printf("  [%zu/%zu] %s -> %s (%s)\n",
                   i + 1, entries.size(),
                   entry.src_name.c_str(), entry.dst_name.c_str(),
                   ggml_type_name(entry.out_type));
        } else if ((i + 1) % 50 == 0 || i + 1 == entries.size()) {
            printf("  Progress: %zu/%zu tensors\n", i + 1, entries.size());
        }
    }

    fclose(fout);

    // Cleanup
    gguf_free(gguf_ctx);
    ggml_free(ggml_ctx);
    ggml_quantize_free();

    // Report
    FILE * check = fopen(output_path.c_str(), "rb");
    if (check) {
        fseek(check, 0, SEEK_END);
        long file_size = ftell(check);
        fclose(check);
        printf("\nDone! Converted %d tensors\n", n_converted);
        printf("Output: %s (%.1f MB)\n", output_path.c_str(), file_size / (1024.0 * 1024.0));
    }
    printf("Architecture: %s (%s)\n", model_arch_name(config.arch), config.model_name.c_str());
    printf("Output type: %s\n", output_type_name(out_type));

    return 0;
}

// ---- LoRA conversion ----

int convert_lora(
    const std::string & input_path,
    const std::string & output_path,
    OutputType out_type,
    bool verbose)
{
    SafeTensorsReader reader(input_path);
    if (reader.has_error()) {
        fprintf(stderr, "Error loading input: %s\n", reader.error().c_str());
        return 1;
    }

    const auto & all_names = reader.tensor_names();
    printf("Loaded %zu tensors from %s\n", all_names.size(), input_path.c_str());

    // Auto-detect LoRA rank from first down/A tensor
    int rank = 0;
    for (const auto & name : all_names) {
        if (name.find("lora_down") != std::string::npos ||
            name.find("lora_a") != std::string::npos ||
            name.find("lora_A") != std::string::npos) {
            const st_tensor_info * info = reader.get_info(name);
            if (info && info->shape.size() >= 2) {
                rank = (int)std::min(info->shape[0], info->shape[1]);
                printf("Auto-detected LoRA rank: %d (from %s)\n", rank, name.c_str());
                break;
            }
        }
    }
    if (rank == 0) {
        printf("Warning: could not auto-detect rank, defaulting to 64\n");
        rank = 64;
    }

    // Create GGUF
    size_t ctx_size = all_names.size() * ggml_tensor_overhead() + 1024;
    struct ggml_init_params ctx_params = { ctx_size, nullptr, true };
    struct ggml_context * ggml_ctx = ggml_init(ctx_params);
    struct gguf_context * gguf_ctx = gguf_init_empty();

    gguf_set_val_str(gguf_ctx, "general.architecture", "lora");
    gguf_set_val_i32(gguf_ctx, "lora.rank", rank);
    gguf_set_val_f32(gguf_ctx, "lora.alpha", (float)rank);

    // Get mapper
    TensorMapper mapper = build_lora_mapper(ModelArch::SD15);

    ggml_type tensor_type = (out_type == OutputType::F32) ? GGML_TYPE_F32 : GGML_TYPE_F16;

    struct LoraEntry {
        std::string src_name;
        std::string dst_name;
        int64_t n_elements;
        std::vector<int64_t> shape;
    };
    std::vector<LoraEntry> entries;

    for (const auto & name : all_names) {
        const st_tensor_info * info = reader.get_info(name);
        if (!info) continue;

        // Try pattern-based mapping first
        std::string dst = mapper.map(name);

        // If no match, use passthrough with diffusion prefix
        if (dst.empty()) {
            // Skip alpha scalars
            if (info->shape.empty() || (info->shape.size() == 1 && info->shape[0] == 1)) {
                continue;
            }
            dst = name;  // passthrough
        }

        std::vector<int64_t> shape = info->shape;
        int64_t n_elements = SafeTensorsReader::tensor_n_elements(*info);

        // Reshape >2D to 2D (conv LoRA)
        if (shape.size() > 2) {
            int64_t first = shape[0];
            int64_t rest = n_elements / first;
            shape = {rest, first};
        }

        std::vector<int64_t> ggml_shape(shape.rbegin(), shape.rend());

        struct ggml_tensor * tensor = nullptr;
        switch (ggml_shape.size()) {
            case 1: tensor = ggml_new_tensor_1d(ggml_ctx, tensor_type, ggml_shape[0]); break;
            case 2: tensor = ggml_new_tensor_2d(ggml_ctx, tensor_type, ggml_shape[0], ggml_shape[1]); break;
            default:
                continue;
        }

        ggml_set_name(tensor, dst.c_str());
        gguf_add_tensor(gguf_ctx, tensor);
        entries.push_back({name, dst, n_elements, shape});
    }

    printf("Converting %zu LoRA tensors\n", entries.size());

    // Write metadata
    gguf_write_to_file(gguf_ctx, output_path.c_str(), true);

    // Write tensor data
    FILE * fout = fopen(output_path.c_str(), "ab");
    size_t data_offset = gguf_get_data_offset(gguf_ctx);

    for (size_t i = 0; i < entries.size(); i++) {
        const auto & entry = entries[i];
        const st_tensor_info * info = reader.get_info(entry.src_name);
        if (!info) continue;

        size_t tensor_offset = gguf_get_tensor_offset(gguf_ctx, (int64_t)i);
#ifdef _WIN32
        _fseeki64(fout, (int64_t)(data_offset + tensor_offset), SEEK_SET);
#else
        fseeko(fout, (off_t)(data_offset + tensor_offset), SEEK_SET);
#endif

        if (tensor_type == GGML_TYPE_F16) {
            float * f32_buf = read_tensor_as_f32(reader, entry.src_name, *info, entry.n_elements);
            if (!f32_buf) continue;
            std::vector<uint8_t> f16buf(entry.n_elements * sizeof(ggml_fp16_t));
            f32_to_f16(f32_buf, f16buf.data(), entry.n_elements);
            fwrite(f16buf.data(), 1, f16buf.size(), fout);
            free(f32_buf);
        } else {
            float * f32_buf = read_tensor_as_f32(reader, entry.src_name, *info, entry.n_elements);
            if (!f32_buf) continue;
            fwrite(f32_buf, sizeof(float), (size_t)entry.n_elements, fout);
            free(f32_buf);
        }

        if (verbose) {
            printf("  %s -> %s\n", entry.src_name.c_str(), entry.dst_name.c_str());
        }
    }

    fclose(fout);
    gguf_free(gguf_ctx);
    ggml_free(ggml_ctx);

    printf("Done! Converted %zu LoRA tensors (rank=%d)\n", entries.size(), rank);
    return 0;
}

// ---- ControlNet conversion ----

int convert_controlnet(
    const std::string & input_path,
    const std::string & output_path,
    OutputType out_type,
    bool verbose)
{
    SafeTensorsReader reader(input_path);
    if (reader.has_error()) {
        fprintf(stderr, "Error loading input: %s\n", reader.error().c_str());
        return 1;
    }

    const auto & all_names = reader.tensor_names();
    printf("Loaded %zu tensors from %s\n", all_names.size(), input_path.c_str());

    TensorMapper mapper = build_controlnet_mapper();

    size_t ctx_size = all_names.size() * ggml_tensor_overhead() + 1024;
    struct ggml_init_params ctx_params = { ctx_size, nullptr, true };
    struct ggml_context * ggml_ctx = ggml_init(ctx_params);
    struct gguf_context * gguf_ctx = gguf_init_empty();

    gguf_set_val_str(gguf_ctx, "general.architecture", "controlnet");

    ggml_type tensor_type = (out_type == OutputType::F32) ? GGML_TYPE_F32 : GGML_TYPE_F16;

    struct CnetEntry {
        std::string src_name;
        std::string dst_name;
        int64_t n_elements;
    };
    std::vector<CnetEntry> entries;

    for (const auto & name : all_names) {
        const st_tensor_info * info = reader.get_info(name);
        if (!info) continue;

        std::string dst = mapper.map(name);
        if (dst.empty()) {
            // Passthrough with controlnet prefix
            dst = "controlnet." + TensorMapper::strip_prefix(name);
        }

        int64_t n_elements = SafeTensorsReader::tensor_n_elements(*info);
        std::vector<int64_t> shape = info->shape;
        std::vector<int64_t> ggml_shape(shape.rbegin(), shape.rend());

        struct ggml_tensor * tensor = nullptr;
        switch (ggml_shape.size()) {
            case 1: tensor = ggml_new_tensor_1d(ggml_ctx, tensor_type, ggml_shape[0]); break;
            case 2: tensor = ggml_new_tensor_2d(ggml_ctx, tensor_type, ggml_shape[0], ggml_shape[1]); break;
            case 3: tensor = ggml_new_tensor_3d(ggml_ctx, tensor_type, ggml_shape[0], ggml_shape[1], ggml_shape[2]); break;
            case 4: tensor = ggml_new_tensor_4d(ggml_ctx, tensor_type, ggml_shape[0], ggml_shape[1], ggml_shape[2], ggml_shape[3]); break;
            default: continue;
        }

        ggml_set_name(tensor, dst.c_str());
        gguf_add_tensor(gguf_ctx, tensor);
        entries.push_back({name, dst, n_elements});
    }

    printf("Converting %zu ControlNet tensors\n", entries.size());

    gguf_write_to_file(gguf_ctx, output_path.c_str(), true);

    FILE * fout = fopen(output_path.c_str(), "ab");
    size_t data_offset = gguf_get_data_offset(gguf_ctx);

    for (size_t i = 0; i < entries.size(); i++) {
        const auto & entry = entries[i];
        const st_tensor_info * info = reader.get_info(entry.src_name);
        if (!info) continue;

        size_t tensor_offset = gguf_get_tensor_offset(gguf_ctx, (int64_t)i);
#ifdef _WIN32
        _fseeki64(fout, (int64_t)(data_offset + tensor_offset), SEEK_SET);
#else
        fseeko(fout, (off_t)(data_offset + tensor_offset), SEEK_SET);
#endif

        if (tensor_type == GGML_TYPE_F16) {
            float * f32_buf = read_tensor_as_f32(reader, entry.src_name, *info, entry.n_elements);
            if (!f32_buf) continue;
            std::vector<uint8_t> f16buf(entry.n_elements * sizeof(ggml_fp16_t));
            f32_to_f16(f32_buf, f16buf.data(), entry.n_elements);
            fwrite(f16buf.data(), 1, f16buf.size(), fout);
            free(f32_buf);
        } else {
            float * f32_buf = read_tensor_as_f32(reader, entry.src_name, *info, entry.n_elements);
            if (!f32_buf) continue;
            fwrite(f32_buf, sizeof(float), (size_t)entry.n_elements, fout);
            free(f32_buf);
        }

        if (verbose) {
            printf("  %s -> %s\n", entry.src_name.c_str(), entry.dst_name.c_str());
        }
    }

    fclose(fout);
    gguf_free(gguf_ctx);
    ggml_free(ggml_ctx);

    printf("Done! Converted %zu ControlNet tensors\n", entries.size());
    return 0;
}

// ---- AnimateDiff conversion ----

int convert_animatediff(
    const std::string & input_path,
    const std::string & output_path,
    OutputType out_type,
    bool verbose)
{
    SafeTensorsReader reader(input_path);
    if (reader.has_error()) {
        fprintf(stderr, "Error loading input: %s\n", reader.error().c_str());
        return 1;
    }

    const auto & all_names = reader.tensor_names();
    printf("Loaded %zu tensors from %s\n", all_names.size(), input_path.c_str());

    TensorMapper mapper = build_animatediff_mapper();

    size_t ctx_size = all_names.size() * ggml_tensor_overhead() + 1024;
    struct ggml_init_params ctx_params = { ctx_size, nullptr, true };
    struct ggml_context * ggml_ctx = ggml_init(ctx_params);
    struct gguf_context * gguf_ctx = gguf_init_empty();

    gguf_set_val_str(gguf_ctx, "general.architecture", "motion_module");

    ggml_type tensor_type = (out_type == OutputType::F32) ? GGML_TYPE_F32 : GGML_TYPE_F16;

    struct AdEntry {
        std::string src_name;
        std::string dst_name;
        int64_t n_elements;
    };
    std::vector<AdEntry> entries;

    for (const auto & name : all_names) {
        const st_tensor_info * info = reader.get_info(name);
        if (!info) continue;

        std::string dst = mapper.map(name);
        if (dst.empty()) {
            dst = "motion_module." + TensorMapper::strip_prefix(name);
        }

        int64_t n_elements = SafeTensorsReader::tensor_n_elements(*info);
        std::vector<int64_t> shape = info->shape;
        std::vector<int64_t> ggml_shape(shape.rbegin(), shape.rend());

        struct ggml_tensor * tensor = nullptr;
        switch (ggml_shape.size()) {
            case 1: tensor = ggml_new_tensor_1d(ggml_ctx, tensor_type, ggml_shape[0]); break;
            case 2: tensor = ggml_new_tensor_2d(ggml_ctx, tensor_type, ggml_shape[0], ggml_shape[1]); break;
            case 3: tensor = ggml_new_tensor_3d(ggml_ctx, tensor_type, ggml_shape[0], ggml_shape[1], ggml_shape[2]); break;
            case 4: tensor = ggml_new_tensor_4d(ggml_ctx, tensor_type, ggml_shape[0], ggml_shape[1], ggml_shape[2], ggml_shape[3]); break;
            default: continue;
        }

        ggml_set_name(tensor, dst.c_str());
        gguf_add_tensor(gguf_ctx, tensor);
        entries.push_back({name, dst, n_elements});
    }

    printf("Converting %zu AnimateDiff tensors\n", entries.size());

    gguf_write_to_file(gguf_ctx, output_path.c_str(), true);

    FILE * fout = fopen(output_path.c_str(), "ab");
    size_t data_offset = gguf_get_data_offset(gguf_ctx);

    for (size_t i = 0; i < entries.size(); i++) {
        const auto & entry = entries[i];
        const st_tensor_info * info = reader.get_info(entry.src_name);
        if (!info) continue;

        size_t tensor_offset = gguf_get_tensor_offset(gguf_ctx, (int64_t)i);
#ifdef _WIN32
        _fseeki64(fout, (int64_t)(data_offset + tensor_offset), SEEK_SET);
#else
        fseeko(fout, (off_t)(data_offset + tensor_offset), SEEK_SET);
#endif

        if (tensor_type == GGML_TYPE_F16) {
            float * f32_buf = read_tensor_as_f32(reader, entry.src_name, *info, entry.n_elements);
            if (!f32_buf) continue;
            std::vector<uint8_t> f16buf(entry.n_elements * sizeof(ggml_fp16_t));
            f32_to_f16(f32_buf, f16buf.data(), entry.n_elements);
            fwrite(f16buf.data(), 1, f16buf.size(), fout);
            free(f32_buf);
        } else {
            float * f32_buf = read_tensor_as_f32(reader, entry.src_name, *info, entry.n_elements);
            if (!f32_buf) continue;
            fwrite(f32_buf, sizeof(float), (size_t)entry.n_elements, fout);
            free(f32_buf);
        }

        if (verbose) {
            printf("  %s -> %s\n", entry.src_name.c_str(), entry.dst_name.c_str());
        }
    }

    fclose(fout);
    gguf_free(gguf_ctx);
    ggml_free(ggml_ctx);

    printf("Done! Converted %zu AnimateDiff tensors\n", entries.size());
    return 0;
}
