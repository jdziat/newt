#include "clip.h"
#include "clip-impl.h"
#include "clip-model.h"
#include "clip-graph.h"
#include "models/models.h"

#include "src/llama-adapter.h"

#include "ggml.h"
#include "ggml-cpp.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <stdexcept>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <cinttypes>
#include <limits>
#include <array>
#include <functional>

struct clip_logger_state g_logger_state = {clip_log_callback_default, NULL};

//#define CLIP_DEBUG_FUNCTIONS

#ifdef CLIP_DEBUG_FUNCTIONS
static void clip_image_write_image_to_ppm(const clip_image_u8& img, const std::string& filename) {
    std::ofstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        LOG_ERR("Failed to open file for writing: %s\n", filename.c_str());
        return;
    }

    // PPM header: P6 format, width, height, and max color value
    file << "P6\n" << img.nx << " " << img.ny << "\n255\n";

    // Write pixel data
    for (size_t i = 0; i < img.buf.size(); i += 3) {
        // PPM expects binary data in RGB format, which matches our image buffer
        file.write(reinterpret_cast<const char*>(&img.buf[i]), 3);
    }

    file.close();
}

static void clip_image_save_to_bmp(const clip_image_u8& img, const std::string& filename) {
    std::ofstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        LOG_ERR("Failed to open file for writing: %s\n", filename.c_str());
        return;
    }

    int fileSize = 54 + 3 * img.nx * img.ny; // File header + info header + pixel data
    int bytesPerPixel = 3;
    int widthInBytes = img.nx * bytesPerPixel;
    int paddingAmount = (4 - (widthInBytes % 4)) % 4;
    int stride = widthInBytes + paddingAmount;

    // Bitmap file header
    unsigned char fileHeader[14] = {
        'B','M',     // Signature
        0,0,0,0,    // Image file size in bytes
        0,0,0,0,    // Reserved
        54,0,0,0    // Start of pixel array
    };

    // Total file size
    fileSize = 54 + (stride * img.ny);
    fileHeader[2] = (unsigned char)(fileSize);
    fileHeader[3] = (unsigned char)(fileSize >> 8);
    fileHeader[4] = (unsigned char)(fileSize >> 16);
    fileHeader[5] = (unsigned char)(fileSize >> 24);

    // Bitmap information header (BITMAPINFOHEADER)
    unsigned char infoHeader[40] = {
        40,0,0,0,   // Size of this header (40 bytes)
        0,0,0,0,    // Image width
        0,0,0,0,    // Image height
        1,0,        // Number of color planes
        24,0,       // Bits per pixel
        0,0,0,0,    // No compression
        0,0,0,0,    // Image size (can be 0 for no compression)
        0,0,0,0,    // X pixels per meter (not specified)
        0,0,0,0,    // Y pixels per meter (not specified)
        0,0,0,0,    // Total colors (color table not used)
        0,0,0,0     // Important colors (all are important)
    };

    // Width and height in the information header
    infoHeader[4] = (unsigned char)(img.nx);
    infoHeader[5] = (unsigned char)(img.nx >> 8);
    infoHeader[6] = (unsigned char)(img.nx >> 16);
    infoHeader[7] = (unsigned char)(img.nx >> 24);
    infoHeader[8] = (unsigned char)(img.ny);
    infoHeader[9] = (unsigned char)(img.ny >> 8);
    infoHeader[10] = (unsigned char)(img.ny >> 16);
    infoHeader[11] = (unsigned char)(img.ny >> 24);

    // Write file headers
    file.write(reinterpret_cast<char*>(fileHeader), sizeof(fileHeader));
    file.write(reinterpret_cast<char*>(infoHeader), sizeof(infoHeader));

    // Pixel data
    std::vector<unsigned char> padding(3, 0); // Max padding size to be added to each row
    for (int y = img.ny - 1; y >= 0; --y) { // BMP files are stored bottom-to-top
        for (int x = 0; x < img.nx; ++x) {
            // Each pixel
            size_t pixelIndex = (y * img.nx + x) * 3;
            unsigned char pixel[3] = {
                img.buf[pixelIndex + 2], // BMP stores pixels in BGR format
                img.buf[pixelIndex + 1],
                img.buf[pixelIndex]
            };
            file.write(reinterpret_cast<char*>(pixel), 3);
        }
        // Write padding for the row
        file.write(reinterpret_cast<char*>(padding.data()), paddingAmount);
    }

    file.close();
}

// debug function to convert f32 to u8
static void clip_image_convert_f32_to_u8(const clip_image_f32& src, clip_image_u8& dst) {
    dst.nx = src.nx;
    dst.ny = src.ny;
    dst.buf.resize(3 * src.nx * src.ny);
    for (size_t i = 0; i < src.buf.size(); ++i) {
        dst.buf[i] = static_cast<uint8_t>(std::min(std::max(int(src.buf[i] * 255.0f), 0), 255));
    }
}
#endif


struct clip_ctx {
    clip_model model;

    gguf_context_ptr ctx_gguf;
    ggml_context_ptr ctx_data;

    std::vector<uint8_t> buf_compute_meta;
    std::vector<uint8_t> buf_compute_meta_train;  // larger buffer for training (forward + backward)

    std::vector<ggml_backend_t> backend_ptrs;
    std::vector<ggml_backend_buffer_type_t> backend_buft;

    ggml_backend_t backend = nullptr;
    ggml_backend_t backend_cpu = nullptr;
    ggml_backend_buffer_ptr buf;


    int max_nodes = 8192;
    ggml_backend_sched_ptr sched;
    clip_flash_attn_type flash_attn_type = CLIP_FLASH_ATTN_TYPE_AUTO;
    bool is_allocated = false;

    // LoRA adapter for vision encoder (optional, for training).
    // Non-owning pointer -- caller must ensure the adapter outlives this context.
    llama_adapter_lora * lora = nullptr;
    float lora_scale = 1.0f;

    // AdamW optimizer state for full ViT finetuning (persistent across steps)
    struct adamw_state {
        std::unordered_map<std::string, std::vector<float>> m;  // first moment
        std::unordered_map<std::string, std::vector<float>> v;  // second moment
        int64_t step = 0;
    };
    std::unique_ptr<adamw_state> ft_adamw;  // lazily allocated on first call

    clip_ctx(clip_context_params & ctx_params) {
        flash_attn_type = ctx_params.flash_attn_type;
        backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (!backend_cpu) {
            throw std::runtime_error("failed to initialize CPU backend");
        }
        if (ctx_params.use_gpu) {
            auto backend_name = std::getenv("MTMD_BACKEND_DEVICE");
            if (backend_name != nullptr) {
                backend = ggml_backend_init_by_name(backend_name, nullptr);
                if (!backend) {
                    LOG_WRN("%s: Warning: Failed to initialize \"%s\" backend, falling back to default GPU backend\n", __func__, backend_name);
                }
            }
            if (!backend) {
                backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
                backend = backend ? backend : ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU, nullptr);
            }
        }

        if (backend) {
            LOG_INF("%s: CLIP using %s backend\n", __func__, ggml_backend_name(backend));
            backend_ptrs.push_back(backend);
            backend_buft.push_back(ggml_backend_get_default_buffer_type(backend));
        } else {
            backend = backend_cpu;
            LOG_INF("%s: CLIP using CPU backend\n", __func__);
        }

        if (ctx_params.image_min_tokens > 0) {
            model.hparams.custom_image_min_tokens = ctx_params.image_min_tokens;
        }
        if (ctx_params.image_max_tokens > 0) {
            model.hparams.custom_image_max_tokens = ctx_params.image_max_tokens;
        }

        backend_ptrs.push_back(backend_cpu);
        backend_buft.push_back(ggml_backend_get_default_buffer_type(backend_cpu));

        sched.reset(
            ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), 8192, false, true)
        );

        if (ctx_params.cb_eval != nullptr) {
            ggml_backend_sched_set_eval_callback(sched.get(), ctx_params.cb_eval, ctx_params.cb_eval_user_data);
        }
    }

    ~clip_ctx() {
        ggml_backend_free(backend);
        if (backend != backend_cpu) {
            ggml_backend_free(backend_cpu);
        }
    }

    // this function is added so that we don't change too much of the existing code
    projector_type proj_type() const {
        return model.proj_type;
    }
};

//
// clip_graph
//

clip_graph::clip_graph(clip_ctx * ctx, const clip_image_f32 & img, bool training) :
        model(ctx->model),
        hparams(model.hparams),
        proj_type(ctx->proj_type()),
        img(img),
        patch_size(hparams.patch_size),
        n_patches_x(img.nx / patch_size),
        n_patches_y(img.ny / patch_size),
        n_patches(n_patches_x * n_patches_y),
        n_embd(hparams.n_embd),
        n_head(hparams.n_head > 0 ? hparams.n_head : 1),
        d_head(n_head > 0 ? n_embd / n_head : 0),
        n_layer(hparams.n_layer),
        n_mmproj_embd(clip_n_mmproj_embd(ctx)),
        eps(hparams.eps),
        // GEMMA-4'S TOWER TAKES THE USUAL 1/sqrt(d), like every other tower.
        //
        // It was given kq_scale = 1 on the claim that the scaling is folded
        // into the trained weights. It is not. MEASURED on this box
        // (2026-09-16, gemma-4-26B-A4B-it + its mmproj, temperature 0): with
        // kq_scale = 1 the model answered "There is no shape or color in this
        // image, as it consists only of text" for a plain red circle on white;
        // with 1/sqrt(72) the same image and prompt gave "The image contains a
        // red, five-pointed star". Unscaled logits saturate the softmax and the
        // tower emits something the LLM reads as text.
        // GEMMA-4'S TOWER TAKES NO 1/sqrt(d), as upstream. MEASURED here
        // (2026-09-16, gemma-4-26B-A4B-it, temperature 0): with the std
        // standardisation restored, kq_scale = 1 answers the left/right
        // relational probe correctly both ways round, and 1/sqrt(72) collapses
        // into "the prompt contains a contradiction". Before that fix the
        // comparison ran the other way, which is what made 1/sqrt(72) look
        // right: it was compensating for the missing scale, not correcting it.
        kq_scale(ctx->proj_type() == PROJECTOR_TYPE_GEMMA4V ||
                         ctx->proj_type() == PROJECTOR_TYPE_GEMMA4UV ||
                         ctx->proj_type() == PROJECTOR_TYPE_GEMMA4UA
                     ? 1.0f
                     : 1.0f / sqrtf((float)d_head)),
        flash_attn_type(ctx->flash_attn_type),
        training(training) {
    if (training) {
        // Training mode: use a separate, larger buffer for forward + backward graphs.
        // The buffer is stored in clip_ctx so it outlives this builder.
        const size_t meta_size = ctx->buf_compute_meta.size() * 8;
        ctx->buf_compute_meta_train.resize(meta_size);
        struct ggml_init_params params = {
            /*.mem_size   =*/ meta_size,
            /*.mem_buffer =*/ ctx->buf_compute_meta_train.data(),
            /*.no_alloc   =*/ true,
        };
        ctx0_ptr.reset(ggml_init(params));
        ctx0 = ctx0_ptr.get();
        gf = ggml_new_graph_custom(ctx0, ctx->max_nodes * 4, true);  // grads = true
    } else {
        struct ggml_init_params params = {
            /*.mem_size   =*/ ctx->buf_compute_meta.size(),
            /*.mem_buffer =*/ ctx->buf_compute_meta.data(),
            /*.no_alloc   =*/ true,
        };
        ctx0_ptr.reset(ggml_init(params));
        ctx0 = ctx0_ptr.get();
        gf = ggml_new_graph_custom(ctx0, ctx->max_nodes, false);
    }

    lora       = ctx->lora;
    lora_scale = ctx->lora_scale;
}

void clip_graph::cb(ggml_tensor * cur, const char * name, int il) const {
    if (il >= 0) {
        ggml_format_name(cur, "%s-%d", name, il);
    } else {
        ggml_set_name(cur, name);
    }
}

// siglip2 naflex
ggml_tensor * clip_graph::resize_position_embeddings(uint32_t interpolation_mode) {
    ggml_tensor * pos_embd = model.position_embeddings;
    const int height       = img.ny / patch_size;
    const int width        = img.nx / patch_size;
    const uint32_t mode    = interpolation_mode;
    const int n_per_side   = (int)std::sqrt(pos_embd->ne[1]);

    GGML_ASSERT(pos_embd);

    if (height == n_per_side && width == n_per_side) {
        return pos_embd;
    }

    pos_embd = ggml_reshape_3d(ctx0, pos_embd, n_embd, n_per_side, n_per_side);  // -> (n_embd, n_per_side, n_per_side)
    pos_embd = ggml_permute(ctx0, pos_embd, 2, 0, 1, 3);                         // -> (n_per_side, n_per_side, n_embd)
    pos_embd = ggml_interpolate(ctx0, pos_embd, width, height, n_embd, 1, mode); // -> (width, height, n_embd)
    pos_embd = ggml_permute(ctx0, pos_embd, 1, 2, 0, 3);                         // -> (n_embd, width, height)
    pos_embd = ggml_cont_2d(ctx0, pos_embd, n_embd, width * height);             // -> (n_embd, width * height)

    return pos_embd;
}

// build vision transformer (ViT) cgraph
// this function should cover most of the models
// if your model has specific features, you should probably duplicate this function
ggml_tensor * clip_graph::build_vit(
            ggml_tensor * inp,
            int64_t n_pos,
            norm_type norm_t,
            ffn_op_type ffn_t,
            ggml_tensor * learned_pos_embd,
            std::function<ggml_tensor *(ggml_tensor *, const clip_layer &)> add_pos
        ) {
    if (learned_pos_embd) {
        inp = ggml_add(ctx0, inp, learned_pos_embd);
        cb(inp, "pos_embed", -1);
    }

    ggml_tensor * inpL = inp;

    // pre-layernorm
    if (model.pre_ln_w) {
        inpL = build_norm(inpL, model.pre_ln_w, model.pre_ln_b, norm_t, eps, -1);
        cb(inpL, "pre_ln", -1);
    }

    // loop over layers
    for (int il = 0; il < n_layer; il++) {
        auto & layer = model.layers[il];
        ggml_tensor * cur = inpL; // inpL = residual, cur = hidden_states

        // layernorm1
        cur = build_norm(cur, layer.ln_1_w, layer.ln_1_b, norm_t, eps, il);
        cb(cur, "layer_inp_normed", il);

        // self-attention
        {
            ggml_tensor * Qcur = nullptr;
            ggml_tensor * Kcur = nullptr;
            ggml_tensor * Vcur = nullptr;
            if (layer.qkv_w != nullptr) {
                // fused qkv -- LoRA not applied here; adapters target separate Q/K/V weights only
                cur = ggml_mul_mat(ctx0, layer.qkv_w, cur);
                if (layer.qkv_b != nullptr) {
                    cur = ggml_add(ctx0, cur, layer.qkv_b);
                }

                Qcur = ggml_view_3d(ctx0, cur, d_head, n_head, n_pos,
                    /* nb1    */ ggml_row_size(cur->type, d_head),
                    /* nb2    */ cur->nb[1],
                    /* offset */ 0);

                Kcur = ggml_view_3d(ctx0, cur, d_head, n_head, n_pos,
                    /* nb1    */ ggml_row_size(cur->type, d_head),
                    /* nb2    */ cur->nb[1],
                    /* offset */ ggml_row_size(cur->type, n_embd));

                Vcur = ggml_view_3d(ctx0, cur, d_head, n_head, n_pos,
                    /* nb1    */ ggml_row_size(cur->type, d_head),
                    /* nb2    */ cur->nb[1],
                    /* offset */ ggml_row_size(cur->type, 2 * n_embd));

                // TODO: q/k norm requires row size == n_embd, while here it's d_head
                // we can add support in the future if needed
                GGML_ASSERT(layer.q_norm == nullptr && layer.k_norm == nullptr);

            } else {
                // separate q, k, v
                Qcur = build_lora_mm(layer.q_w, cur);
                if (layer.q_b) {
                    Qcur = ggml_add(ctx0, Qcur, layer.q_b);
                }

                Kcur = build_lora_mm(layer.k_w, cur);
                if (layer.k_b) {
                    Kcur = ggml_add(ctx0, Kcur, layer.k_b);
                }

                Vcur = build_lora_mm(layer.v_w, cur);
                if (layer.v_b) {
                    Vcur = ggml_add(ctx0, Vcur, layer.v_b);
                }

                // PER-HEAD OR PER-EMBEDDING, decided by the weight's own size.
                //
                // Both layouts exist. Gemma-4's vision tower normalises each
                // HEAD: attn_q_norm.weight is 72 = 1152/16, so it has to be
                // applied after the reshape. Towers whose weight is n_embd
                // normalise before it, which is what this code did
                // unconditionally. Applying a 72-wide weight to a 1152-wide
                // tensor does not fail, it broadcasts, and the encoder returns
                // embeddings that decode to nothing: observed in testing: the
                // image was encoded and consumed (102 prompt tokens, the right
                // count) and gemma answered "Please provide the picture you are
                // referring to".
                const bool norm_per_head = layer.q_norm && layer.q_norm->ne[0] == d_head;

                if (!norm_per_head) {
                    if (layer.q_norm) {
                        Qcur = build_norm(Qcur, layer.q_norm, NULL, norm_t, eps, il);
                        cb(Qcur, "Qcur_norm", il);
                    }
                    if (layer.k_norm) {
                        Kcur = build_norm(Kcur, layer.k_norm, NULL, norm_t, eps, il);
                        cb(Kcur, "Kcur_norm", il);
                    }
                }

                Qcur = ggml_reshape_3d(ctx0, Qcur, d_head, n_head, n_pos);
                Kcur = ggml_reshape_3d(ctx0, Kcur, d_head, n_head, n_pos);
                Vcur = ggml_reshape_3d(ctx0, Vcur, d_head, n_head, n_pos);

                if (norm_per_head) {
                    GGML_ASSERT(layer.q_norm->ne[0] == Qcur->ne[0]);
                    Qcur = build_norm(Qcur, layer.q_norm, NULL, norm_t, eps, il);
                    cb(Qcur, "Qcur_norm_per_head", il);
                    if (layer.k_norm) {
                        GGML_ASSERT(layer.k_norm->ne[0] == Kcur->ne[0]);
                        Kcur = build_norm(Kcur, layer.k_norm, NULL, norm_t, eps, il);
                        cb(Kcur, "Kcur_norm_per_head", il);
                    }
                }
            }

            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            if (add_pos) {
                Qcur = add_pos(Qcur, layer);
                Kcur = add_pos(Kcur, layer);
                cb(Qcur, "Qcur_pos", il);
                cb(Kcur, "Kcur_pos", il);
            }

            cur = build_attn(layer.o_w, layer.o_b,
                Qcur, Kcur, Vcur, nullptr, kq_scale, il);
            cb(cur, "attn_out", il);
        }

        if (layer.ls_1_w) {
            cur = ggml_mul(ctx0, cur, layer.ls_1_w);
            cb(cur, "attn_out_scaled", il);
        }

        // GEMMA SANDWICH NORM, on the OUTPUT and before the residual. ln_1
        // above normalises the sublayer's INPUT; this normalises what it
        // produced, which is the pair Gemma's towers are trained with. Null on
        // every tower that does not have it, so nothing else changes.
        if (layer.attn_post_norm_w) {
            cur = build_norm(cur, layer.attn_post_norm_w, NULL, norm_t, eps, il);
            cb(cur, "attn_post_norm", il);
        }

        // re-add the layer input, e.g., residual
        cur = ggml_add(ctx0, cur, inpL);

        inpL = cur; // inpL = residual, cur = hidden_states

        cb(cur, "ffn_inp", il);

        // layernorm2
        cur = build_norm(cur, layer.ln_2_w, layer.ln_2_b, norm_t, eps, il);
        cb(cur, "ffn_inp_normed", il);

        // ffn
        cur = build_ffn(cur,
            layer.ff_up_w, layer.ff_up_b,
            layer.ff_gate_w, layer.ff_gate_b,
            layer.ff_down_w, layer.ff_down_b,
            ffn_t, il);

        cb(cur, "ffn_out", il);

        if (layer.ls_2_w) {
            cur = ggml_mul(ctx0, cur, layer.ls_2_w);
            cb(cur, "ffn_out_scaled", il);
        }

        // the FFN half of the sandwich; see attn_post_norm above
        if (layer.ffn_post_norm_w) {
            cur = build_norm(cur, layer.ffn_post_norm_w, NULL, norm_t, eps, il);
            cb(cur, "ffn_post_norm", il);
        }

        // residual 2
        cur = ggml_add(ctx0, inpL, cur);
        cb(cur, "layer_out", il);

        inpL = cur;
    }

    if (model.audio_has_avgpool()) {
        ggml_tensor * cur = inpL;
        cur = ggml_transpose(ctx0, cur);
        cur = ggml_cont(ctx0, cur);
        cur = ggml_pool_1d(ctx0, cur, GGML_OP_POOL_AVG, 2, 2, 0);
        cur = ggml_transpose(ctx0, cur);
        cur = ggml_cont(ctx0, cur);
        inpL = cur;
    }

    // post-layernorm
    if (model.post_ln_w) {
        inpL = build_norm(inpL, model.post_ln_w, model.post_ln_b, norm_t, eps, -1);
    }
    return inpL;
}

// build the input after conv2d (inp_raw --> patches)
// returns tensor with shape [n_embd, n_patches]
ggml_tensor * clip_graph::build_inp() {
    ggml_tensor * inp_raw = build_inp_raw();
    ggml_tensor * inp = ggml_conv_2d(ctx0, model.patch_embeddings_0, inp_raw, patch_size, patch_size, 0, 0, 1, 1);
    inp = ggml_reshape_2d(ctx0, inp, n_patches, n_embd);
    inp = ggml_cont(ctx0, ggml_transpose(ctx0, inp));
    if (model.patch_bias) {
        inp = ggml_add(ctx0, inp, model.patch_bias);
        cb(inp, "patch_bias", -1);
    }
    return inp;
}

ggml_tensor * clip_graph::build_inp_raw(int channels, const char * name) {
    ggml_tensor * inp_raw = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, img.nx, img.ny, channels);
    ggml_set_name(inp_raw, name);
    ggml_set_input(inp_raw);
    return inp_raw;
}

ggml_tensor * clip_graph::build_norm(
        ggml_tensor * cur,
        ggml_tensor * mw,
        ggml_tensor * mb,
        norm_type type,
        float norm_eps,
        int il) const {

    cur = type == NORM_TYPE_RMS
        ? ggml_rms_norm(ctx0, cur, norm_eps)
        : ggml_norm(ctx0, cur, norm_eps);

    if (mw) {
        cur = ggml_mul(ctx0, cur, mw);
        cb(cur, "norm_w", il);
    }

    if (mb) {
        cur = ggml_add(ctx0, cur, mb);
        cb(cur, "norm_b", il);
    }

    return cur;
}

ggml_tensor * clip_graph::build_ffn(
        ggml_tensor * cur,
        ggml_tensor * up,
        ggml_tensor * up_b,
        ggml_tensor * gate,
        ggml_tensor * gate_b,
        ggml_tensor * down,
        ggml_tensor * down_b,
        ffn_op_type type_op,
        int il) const {

    ggml_tensor * tmp = up ? build_lora_mm(up, cur) : cur;
    cb(tmp, "ffn_up", il);

    if (up_b) {
        tmp = ggml_add(ctx0, tmp, up_b);
        cb(tmp, "ffn_up_b", il);
    }

    if (gate) {
        cur = build_lora_mm(gate, cur);
        cb(cur, "ffn_gate", il);

        if (gate_b) {
            cur = ggml_add(ctx0, cur, gate_b);
            cb(cur, "ffn_gate_b", il);
        }
    } else {
        cur = tmp;
    }

    // we only support parallel ffn for now
    switch (type_op) {
        case FFN_SILU:
            if (gate) {
                cur = ggml_swiglu_split(ctx0, cur, tmp);
                cb(cur, "ffn_swiglu", il);
            } else {
                cur = ggml_silu(ctx0, cur);
                cb(cur, "ffn_silu", il);
            } break;
        case FFN_GELU:
            if (gate) {
                cur = ggml_geglu_split(ctx0, cur, tmp);
                cb(cur, "ffn_geglu", il);
            } else {
                cur = ggml_gelu(ctx0, cur);
                cb(cur, "ffn_gelu", il);
            } break;
        case FFN_GELU_ERF:
            if (gate) {
                cur = ggml_geglu_erf_split(ctx0, cur, tmp);
                cb(cur, "ffn_geglu_erf", il);
            } else {
                cur = ggml_gelu_erf(ctx0, cur);
                cb(cur, "ffn_gelu_erf", il);
            } break;
        case FFN_GELU_QUICK:
            if (gate) {
                cur = ggml_geglu_quick_split(ctx0, cur, tmp);
                cb(cur, "ffn_geglu_quick", il);
            } else {
                cur = ggml_gelu_quick(ctx0, cur);
                cb(cur, "ffn_gelu_quick", il);
            } break;
    }

    if (down) {
        cur = build_lora_mm(down, cur);
    }

    if (down_b) {
        cb(cur, "ffn_down", il);
    }

    if (down_b) {
        cur = ggml_add(ctx0, cur, down_b);
    }

    return cur;
}

ggml_tensor * clip_graph::build_lora_mm(ggml_tensor * w, ggml_tensor * cur) const {
    ggml_tensor * res = ggml_mul_mat(ctx0, w, cur);

    if (!lora) {
        return res;
    }

    llama_adapter_lora_weight * lw = lora->get_weight(w);
    if (!lw) {
        return res;
    }

    const float scale = lw->get_scale(lora->alpha, lora_scale);

    ggml_tensor * ab_cur = ggml_mul_mat(ctx0, lw->b,
        ggml_mul_mat(ctx0, lw->a, cur));
    ab_cur = ggml_scale(ctx0, ab_cur, scale);
    res = ggml_add(ctx0, res, ab_cur);

    return res;
}

ggml_tensor * clip_graph::build_attn(
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_mask,
        float kq_scale,
        int il) const {
    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, k_cur);
    ggml_build_forward_expand(gf, v_cur);

    cb(q_cur, "attn_q", il);
    cb(k_cur, "attn_k", il);
    cb(v_cur, "attn_v", il);

    ggml_tensor * q = ggml_permute(ctx0, q_cur, 0, 2, 1, 3);
    //cb(q, "q", il);

    ggml_tensor * k = ggml_permute(ctx0, k_cur, 0, 2, 1, 3);
    //cb(k, "k", il);

    ggml_tensor * cur;

    // The flash attention path casts K and V to F16, and the Qwen4 tower amplifies that rounding through its 27 blocks (massive activations): final embeddings
    // 2.5e-2 (CPU) to 9e-2 (CUDA) off the float32 reference on a 1200 patch image, against 1e-4 for the float32 softmax path (measured with the half precision
    // accumulator of the CUDA tile kernel of head size 72 fixed; that accumulator alone made a 6392 patch image 9e-2 off, now 6e-3, against 4e-4). The tower
    // therefore keeps the float32 path while its scores (n_head * n_tokens^2 floats; the compute buffer measures 1.04 times that, 2.7 GiB at 6392 patches)
    // fit in 4 GiB, which is every image up to 8192 patches (about 1450 x 1450 pixels); a larger one takes flash attention and its rounding.
    const int64_t n_heads_q = q_cur->ne[1];   // q_cur is [d_head, n_head, n_pos]
    const int64_t n_pos_q   = q_cur->ne[2];
    const int64_t scores_bytes = n_heads_q * n_pos_q * n_pos_q * (int64_t) sizeof(float);
    const bool use_flash_attn = flash_attn_type == CLIP_FLASH_ATTN_TYPE_ENABLED &&
        !(proj_type == PROJECTOR_TYPE_QWEN4VL && !training && scores_bytes <= (int64_t) 4 << 30);

    if (use_flash_attn) {
        ggml_tensor * v = ggml_permute(ctx0, v_cur, 0, 2, 1, 3);

        k = ggml_cast(ctx0, k, GGML_TYPE_F16);
        v = ggml_cast(ctx0, v, GGML_TYPE_F16);

        cur = ggml_flash_attn_ext(ctx0, q, k, v, kq_mask, kq_scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(cur, GGML_PREC_F32);

        cur = ggml_reshape_2d(ctx0, cur, cur->ne[0]*cur->ne[1], cur->ne[2]*cur->ne[3]);

    } else {
        ggml_tensor * v = ggml_permute(ctx0, v_cur, 1, 2, 0, 3);
        v = ggml_cont(ctx0, v);

        const auto n_tokens = q->ne[1];
        const auto n_head   = q->ne[2];

        ggml_tensor * kq = ggml_mul_mat(ctx0, k, q);
        // F32 may not needed for vision encoders?
        // ggml_mul_mat_set_prec(kq, GGML_PREC_F32);

        kq = ggml_soft_max_ext(ctx0, kq, kq_mask, kq_scale, 0.0f);

        ggml_tensor * kqv = ggml_mul_mat(ctx0, v, kq);
        cur = ggml_permute(ctx0, kqv, 0, 2, 1, 3);
        cur = ggml_cont_2d(ctx0, cur, cur->ne[0]*n_head, n_tokens);
    }

    cb(cur, "kqv_out", il);

    if (wo) {
        cur = build_lora_mm(wo, cur);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

// implementation of the 2D RoPE without adding a new op in ggml
// this is not efficient (use double the memory), but works on all backends
// TODO: there was a more efficient which relies on ggml_view and ggml_rope_ext_inplace, but the rope inplace does not work well with non-contiguous tensors ; we should fix that and revert back to the original implementation in https://github.com/ggml-org/llama.cpp/pull/13065
ggml_tensor * clip_graph::build_rope_2d(
    ggml_context * ctx0,
    ggml_tensor * cur,
    ggml_tensor * pos_a, // first half
    ggml_tensor * pos_b, // second half
    const float freq_base,
    const bool interleave_freq
) {
    const int64_t n_dim  = cur->ne[0];
    const int64_t n_head = cur->ne[1];
    const int64_t n_pos  = cur->ne[2];

    // for example, if we have cur tensor of shape (n_dim=8, n_head, n_pos)
    // we will have a list of 4 inv_freq: 1e-0, 1e-1, 1e-2, 1e-3
    // first half of cur will use 1e-0, 1e-2 (even)
    // second half of cur will use 1e-1, 1e-3 (odd)
    // the trick here is to rotate just half of n_dim, so inv_freq will automatically be even
    //  ^ don't ask me why, it's math! -2(2i) / n_dim == -2i / (n_dim/2)
    // then for the second half, we use freq_scale to shift the inv_freq
    //  ^ why? replace (2i) with (2i+1) in the above equation
    const float freq_scale_odd = interleave_freq
                                ? std::pow(freq_base, (float)-2/n_dim)
                                : 1.0;

    // first half
    ggml_tensor * first;
    {
        first = ggml_view_3d(ctx0, cur,
            n_dim/2, n_head, n_pos,
            cur->nb[1],
            cur->nb[2],
            0);
        first = ggml_rope_ext(
            ctx0,
            first,
            pos_a,      // positions
            nullptr,    // freq factors
            n_dim/2,    // n_dims
            0, 0, freq_base,
            1.0f, 0.0f, 1.0f, 0.0f, 0.0f
        );
    }

    // second half
    ggml_tensor * second;
    {
        second = ggml_view_3d(ctx0, cur,
            n_dim/2, n_head, n_pos,
            cur->nb[1],
            cur->nb[2],
            n_dim/2 * ggml_element_size(cur));
        second = ggml_rope_ext(
            ctx0,
            second,
            pos_b,      // positions
            nullptr,    // freq factors
            n_dim/2,    // n_dims
            0, 0, freq_base,
            freq_scale_odd,
            0.0f, 1.0f, 0.0f, 0.0f
        );
    }

    cur = ggml_concat(ctx0, first, second, 0);
    return cur;
}

// Generic function to stack frames for audio processing
// Abstracts out the StackAudioFrames logic used by ultravox
ggml_tensor * clip_graph::build_stack(ggml_tensor * cur, int32_t stack_factor, int32_t n_embed) {
    if (stack_factor <= 1) {
        return cur;
    }

    int64_t total_elements = ggml_nelements(cur);
    int64_t stride = n_embed * stack_factor;

    // Calculate padded length
    int64_t padded_len = GGML_PAD(total_elements, stride);
    int64_t pad = padded_len - total_elements;

    if (pad > 0) {
        // Pad the tensor to make it divisible by stride
        cur = ggml_view_1d(ctx0, cur, total_elements, 0);
        cur = ggml_pad(ctx0, cur, pad, 0, 0, 0);
    }

    // Reshape to [stride, padded_len / stride]
    cur = ggml_view_2d(ctx0, cur, stride, padded_len / stride,
                        ggml_row_size(cur->type, stride), 0);
    return cur;
}

// aka pixel_shuffle / pixel_unshuffle / patch_merger (Kimi-VL)
// support dynamic resolution
ggml_tensor * clip_graph::build_patch_merge_permute(ggml_tensor * cur, int scale_factor) {
    GGML_ASSERT(scale_factor > 1);

    const int n_embd = cur->ne[0];
    int width  = img.nx / patch_size;
    int height = img.ny / patch_size;

    // pad width and height to factor
    const int64_t pad_width  = CLIP_ALIGN(width,  scale_factor) - width;
    const int64_t pad_height = CLIP_ALIGN(height, scale_factor) - height;
    cur = ggml_reshape_3d(ctx0, cur, n_embd, width, height);
    if (pad_width || pad_height) {
        cur     = ggml_pad(ctx0, cur, 0, pad_width, pad_height, 0);
        width  += pad_width;
        height += pad_height;
    }

    // unshuffle h
    cur = ggml_reshape_3d(ctx0, cur, n_embd * scale_factor, width / scale_factor, height);
    cur = ggml_permute(ctx0, cur, 0, 2, 1, 3);

    // unshuffle w
    cur = ggml_cont_3d(ctx0, cur, n_embd * scale_factor * scale_factor, height / scale_factor, width / scale_factor);
    cur = ggml_permute(ctx0, cur, 0, 2, 1, 3);

    cur = ggml_cont_2d(ctx0, cur, cur->ne[0], cur->ne[1] * cur->ne[2]);
    cb(cur, "pixel_shuffle", -1);

    return cur;
}

static ggml_cgraph * clip_image_build_graph(clip_ctx * ctx, const clip_image_f32_batch & imgs, bool training = false) {
    GGML_ASSERT(imgs.entries.size() == 1 && "n_batch > 1 is not supported");

    const clip_image_f32 & img = *imgs.entries[0];
    std::unique_ptr<clip_graph> builder;

    switch (ctx->proj_type()) {
        case PROJECTOR_TYPE_GEMMA3:
        case PROJECTOR_TYPE_IDEFICS3:
        case PROJECTOR_TYPE_LFM2:
        case PROJECTOR_TYPE_JANUS_PRO:
            {
                builder = std::make_unique<clip_graph_siglip>(ctx, img, training);
            } break;
        case PROJECTOR_TYPE_GEMMA4V:
            {
                builder = std::make_unique<clip_graph_gemma4v>(ctx, img, training);
            } break;
        case PROJECTOR_TYPE_GEMMA4A:
            {
                builder = std::make_unique<clip_graph_gemma4a>(ctx, img, training);
            } break;
        case PROJECTOR_TYPE_GEMMA4UA:
            {
                builder = std::make_unique<clip_graph_gemma4ua>(ctx, img, training);
            } break;
        case PROJECTOR_TYPE_GEMMA4UV:
            {
                builder = std::make_unique<clip_graph_gemma4uv>(ctx, img, training);
            } break;
        case PROJECTOR_TYPE_GEMMA3NV:
            {
                builder = std::make_unique<clip_graph_mobilenetv5>(ctx, img, training);
            } break;
        case PROJECTOR_TYPE_PIXTRAL:
        case PROJECTOR_TYPE_LIGHTONOCR:
            {
                builder = std::make_unique<clip_graph_pixtral>(ctx, img, training);
            } break;
        case PROJECTOR_TYPE_QWEN2VL:
        case PROJECTOR_TYPE_QWEN25VL:
            {
                builder = std::make_unique<clip_graph_qwen2vl>(ctx, img, training);
            } break;
        case PROJECTOR_TYPE_DOTS_OCR:
            {
                builder = std::make_unique<clip_graph_dots_ocr>(ctx, img, training);
            } break;
        case PROJECTOR_TYPE_QWEN3VL:
        case PROJECTOR_TYPE_QWEN4VL:
            {
                builder = std::make_unique<clip_graph_qwen3vl>(ctx, img, training);
            } break;
        case PROJECTOR_TYPE_MINICPMV:
            {
                builder = std::make_unique<clip_graph_minicpmv>(ctx, img, training);
            } break;
        case PROJECTOR_TYPE_INTERNVL:
            {
                builder = std::make_unique<clip_graph_internvl>(ctx, img, training);
            } break;
        case PROJECTOR_TYPE_LLAMA4:
            {
                builder = std::make_unique<clip_graph_llama4>(ctx, img, training);
            } break;
        case PROJECTOR_TYPE_ULTRAVOX:
        case PROJECTOR_TYPE_VOXTRAL:
        case PROJECTOR_TYPE_QWEN2A:
        case PROJECTOR_TYPE_GLMA:
        case PROJECTOR_TYPE_MUSIC_FLAMINGO:
            {
                builder = std::make_unique<clip_graph_whisper_enc>(ctx, img, training);
            } break;
        case PROJECTOR_TYPE_KIMIVL:
            {
                builder = std::make_unique<clip_graph_kimivl>(ctx, img, training);
            } break;
        case PROJECTOR_TYPE_PADDLEOCR:
            {
                builder = std::make_unique<clip_graph_paddleocr>(ctx, img, training);
            } break;
        case PROJECTOR_TYPE_KIMIK25:
            {
                builder = std::make_unique<clip_graph_kimik25>(ctx, img, training);
            } break;
        case PROJECTOR_TYPE_COGVLM:
            {
                builder = std::make_unique<clip_graph_cogvlm>(ctx, img, training);
            } break;
        case PROJECTOR_TYPE_MLP:
        case PROJECTOR_TYPE_MLP_NORM:
        case PROJECTOR_TYPE_LDP:
        case PROJECTOR_TYPE_LDPV2:
        case PROJECTOR_TYPE_GLM_EDGE:
            {
                builder = std::make_unique<clip_graph_llava>(ctx, img, training);
            } break;
        case PROJECTOR_TYPE_LFM2A:
            {
                builder = std::make_unique<clip_graph_conformer>(ctx, img, training);
            } break;
        case PROJECTOR_TYPE_GLM4V:
            {
                builder = std::make_unique<clip_graph_glm4v>(ctx, img, training);
            } break;
        case PROJECTOR_TYPE_GLM_OCR:
            {
                builder = std::make_unique<clip_graph_glm_ocr>(ctx, img, training);
            } break;
        case PROJECTOR_TYPE_YOUTUVL:
            {
                builder = std::make_unique<clip_graph_youtuvl>(ctx, img, training);
            } break;
        case PROJECTOR_TYPE_DEEPSEEK_OCR2:
            {
                builder = std::make_unique<clip_graph_deepseek_ocr>(ctx, img, training);
            } break;
        default:
            GGML_ABORT("missing cgraph builder");
    }

    ggml_cgraph * gf = builder->build();

    // The Qwen4 tower is compared against a float32 reference at 1e-5 .. 1e-6, and its F32 weights would otherwise run on the CUDA TF32 tensor
    // cores (a 10-bit mantissa, 1.8e-2 relative L2 on the final embeddings after 27 blocks). The text model makes the same request for every
    // MUL_MAT (llm_arch_needs_exact_matmul); backends that have a single F32 kernel ignore the flag.
    if (ctx->proj_type() == PROJECTOR_TYPE_QWEN4VL) {
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            ggml_tensor * node = ggml_graph_node(gf, i);
            if (node->op == GGML_OP_MUL_MAT) {
                ggml_mul_mat_set_exact(node, true);
            }
        }
    }

    return gf;
}

//
// clip_model_loader
//

struct clip_model_loader {
    ggml_context_ptr ctx_meta;
    gguf_context_ptr ctx_gguf;

    std::string fname;

    size_t model_size = 0; // in bytes

    bool has_vision = false;
    bool has_audio  = false;

    // TODO @ngxson : we should not pass clip_ctx here, it should be clip_model
    clip_model_loader(const char * fname) : fname(fname) {
        struct ggml_context * meta = nullptr;

        struct gguf_init_params params = {
            /*.no_alloc = */ true,
            /*.ctx      = */ &meta,
        };

        ctx_gguf = gguf_context_ptr(gguf_init_from_file(fname, params));
        if (!ctx_gguf.get()) {
            throw std::runtime_error(string_format("%s: failed to load CLIP model from %s. Does this file exist?\n", __func__, fname));
        }

        ctx_meta.reset(meta);

        const int n_tensors = gguf_get_n_tensors(ctx_gguf.get());

        // print gguf info
        {
            std::string name;
            get_string(KEY_NAME, name, false);
            std::string description;
            get_string(KEY_DESCRIPTION, description, false);
            LOG_INF("%s: model name:   %s\n",  __func__, name.c_str());
            LOG_INF("%s: description:  %s\n",  __func__, description.c_str());
            LOG_INF("%s: GGUF version: %d\n",  __func__, gguf_get_version(ctx_gguf.get()));
            LOG_INF("%s: alignment:    %zu\n", __func__, gguf_get_alignment(ctx_gguf.get()));
            LOG_INF("%s: n_tensors:    %d\n",  __func__, n_tensors);
            LOG_INF("%s: n_kv:         %d\n",  __func__, (int)gguf_get_n_kv(ctx_gguf.get()));
            LOG_INF("\n");
        }

        // modalities
        {
            get_bool(KEY_HAS_VISION_ENC, has_vision, false);
            get_bool(KEY_HAS_AUDIO_ENC,  has_audio,  false);

            if (has_vision) {
                LOG_INF("%s: has vision encoder\n", __func__);
            }
            if (has_audio) {
                LOG_INF("%s: has audio encoder\n", __func__);
            }
        }

        // tensors
        {
            for (int i = 0; i < n_tensors; ++i) {
                const char * name = gguf_get_tensor_name(ctx_gguf.get(), i);
                const size_t offset = gguf_get_tensor_offset(ctx_gguf.get(), i);
                enum ggml_type type = gguf_get_tensor_type(ctx_gguf.get(), i);
                ggml_tensor * cur = ggml_get_tensor(meta, name);
                size_t tensor_size = ggml_nbytes(cur);
                model_size += tensor_size;
                LOG_DBG("%s: tensor[%d]: n_dims = %d, name = %s, tensor_size=%zu, offset=%zu, shape:[%" PRIu64 ", %" PRIu64 ", %" PRIu64 ", %" PRIu64 "], type = %s\n",
                    __func__, i, ggml_n_dims(cur), cur->name, tensor_size, offset, cur->ne[0], cur->ne[1], cur->ne[2], cur->ne[3], ggml_type_name(type));
            }
        }
    }

    void load_hparams(clip_model & model, clip_modality modality) {
        auto & hparams = model.hparams;
        std::string log_ffn_op; // for logging

        // sanity check
        if (modality == CLIP_MODALITY_VISION) {
            GGML_ASSERT(has_vision);
        } else if (modality == CLIP_MODALITY_AUDIO) {
            GGML_ASSERT(has_audio);
        }
        model.modality = modality;


        // projector type
        std::string proj_type;
        {
            // default key
            get_string(KEY_PROJ_TYPE, proj_type, false);

            // for models with mixed modalities
            if (proj_type.empty()) {
                if (modality == CLIP_MODALITY_VISION) {
                    get_string(KEY_VISION_PROJ_TYPE, proj_type, false);
                } else if (modality == CLIP_MODALITY_AUDIO) {
                    get_string(KEY_AUDIO_PROJ_TYPE, proj_type, false);
                } else {
                    GGML_ABORT("unknown modality");
                }
            }

            model.proj_type = clip_projector_type_from_string(proj_type);

            if (model.proj_type == PROJECTOR_TYPE_UNKNOWN) {
                throw std::runtime_error(string_format("%s: unknown projector type: %s\n", __func__, proj_type.c_str()));
            }

            // correct arch for multimodal models (legacy method)
            if (model.proj_type == PROJECTOR_TYPE_QWEN25O) {
                model.proj_type = modality == CLIP_MODALITY_VISION
                                    ? PROJECTOR_TYPE_QWEN25VL
                                    : PROJECTOR_TYPE_QWEN2A;
            }
        }

        const bool is_vision = model.modality == CLIP_MODALITY_VISION;
        const bool is_audio  = model.modality == CLIP_MODALITY_AUDIO;

        // other hparams
        {
            const char * prefix = is_vision ? "vision" : "audio";
            get_u32(string_format(KEY_N_EMBD,         prefix), hparams.n_embd);
            get_u32(string_format(KEY_N_HEAD,         prefix), hparams.n_head);
            get_u32(string_format(KEY_N_FF,           prefix), hparams.n_ff);
            get_u32(string_format(KEY_N_BLOCK,        prefix), hparams.n_layer);
            get_u32(string_format(KEY_PROJ_DIM,       prefix), hparams.projection_dim);
            get_f32(string_format(KEY_LAYER_NORM_EPS, prefix), hparams.eps);

            if (is_vision) {
                get_u32(KEY_IMAGE_SIZE, hparams.image_size);
                get_u32(KEY_PATCH_SIZE, hparams.patch_size);
                get_u32(KEY_IMAGE_CROP_RESOLUTION, hparams.image_crop_resolution, false);
                get_i32(KEY_MINICPMV_VERSION, hparams.minicpmv_version, false); // legacy
                get_u32(KEY_MINICPMV_QUERY_NUM, hparams.minicpmv_query_num, false);
                if (hparams.minicpmv_query_num == 0) {
                    // Fallback to hardcoded values for legacy models
                    if (hparams.minicpmv_version == 3) {
                        hparams.minicpmv_query_num = 64;
                    } else if (hparams.minicpmv_version == 4) {
                        hparams.minicpmv_query_num = 64;
                    } else if (hparams.minicpmv_version == 5) {
                        hparams.minicpmv_query_num = 64;
                    } else if (hparams.minicpmv_version == 6) {
                        hparams.minicpmv_query_num = 64;
                    } else if (hparams.minicpmv_version == 100045) {
                        hparams.minicpmv_query_num = 64;
                    } else {
                        hparams.minicpmv_query_num = 96;
                    }
                }
            } else if (is_audio) {
                get_u32(KEY_A_NUM_MEL_BINS, hparams.n_mel_bins);
                // some hparams are unused, but still need to set to avoid issues
                hparams.image_size = 0;
                hparams.patch_size = 1;

            } else {
                GGML_ASSERT(false && "unknown modality");
            }

            // for pinpoints, we need to convert it into a list of resolution candidates
            {
                std::vector<int> pinpoints;
                get_arr_int(KEY_IMAGE_GRID_PINPOINTS, pinpoints, false);
                if (!pinpoints.empty()) {
                    for (size_t i = 0; i < pinpoints.size(); i += 2) {
                        hparams.image_res_candidates.push_back({
                            pinpoints[i],
                            pinpoints[i+1],
                        });
                    }
                }
            }

            // default warmup value
            hparams.warmup_image_size = hparams.image_size;

            hparams.has_llava_projector = model.proj_type == PROJECTOR_TYPE_MLP
                                       || model.proj_type == PROJECTOR_TYPE_MLP_NORM
                                       || model.proj_type == PROJECTOR_TYPE_LDP
                                       || model.proj_type == PROJECTOR_TYPE_LDPV2;

            {
                bool use_gelu = false;
                bool use_silu = false;
                get_bool(KEY_USE_GELU, use_gelu, false);
                get_bool(KEY_USE_SILU, use_silu, false);
                if (use_gelu && use_silu) {
                    throw std::runtime_error(string_format("%s: both use_gelu and use_silu are set to true\n", __func__));
                }
                if (use_gelu) {
                    hparams.ffn_op = FFN_GELU;
                    log_ffn_op = "gelu";
                } else if (use_silu) {
                    hparams.ffn_op = FFN_SILU;
                    log_ffn_op = "silu";
                } else {
                    hparams.ffn_op = FFN_GELU_QUICK;
                    log_ffn_op = "gelu_quick";
                }
            }

            {
                std::string mm_patch_merge_type;
                get_string(KEY_MM_PATCH_MERGE_TYPE, mm_patch_merge_type, false);
                if (mm_patch_merge_type == "spatial_unpad") {
                    hparams.mm_patch_merge_type = PATCH_MERGE_SPATIAL_UNPAD;
                }
            }

            if (is_vision) {
                int idx_mean = gguf_find_key(ctx_gguf.get(), KEY_IMAGE_MEAN);
                int idx_std  = gguf_find_key(ctx_gguf.get(), KEY_IMAGE_STD);
                GGML_ASSERT(idx_mean >= 0 && "image_mean not found");
                GGML_ASSERT(idx_std >= 0  && "image_std not found");
                const float * mean_data = (const float *) gguf_get_arr_data(ctx_gguf.get(), idx_mean);
                const float * std_data  = (const float *) gguf_get_arr_data(ctx_gguf.get(), idx_std);
                for (int i = 0; i < 3; ++i) {
                    hparams.image_mean[i] = mean_data[i];
                    hparams.image_std[i]  = std_data[i];
                }
            }

            // Load the vision feature layer indices if they are explicitly provided;
            // if multiple vision feature layers are present, the values will be concatenated
            // to form the final visual features.
            // NOTE: gguf conversions should standardize the values of the vision feature layer to
            // be non-negative, since we use -1 to mark values as unset here.
            std::vector<int> vision_feature_layer;
            get_arr_int(KEY_FEATURE_LAYER, vision_feature_layer, false);
            // convert std::vector to std::unordered_set
            for (auto & layer : vision_feature_layer) {
                hparams.vision_feature_layer.insert(layer);
            }

            // model-specific params
            switch (model.proj_type) {
                case PROJECTOR_TYPE_MINICPMV:
                    {
                        if (hparams.minicpmv_version == 0) {
                            hparams.minicpmv_version = 2; // default to 2 if not set
                        }
                    } break;
                case PROJECTOR_TYPE_INTERNVL:
                    {
                        get_u32(KEY_PROJ_SCALE_FACTOR, hparams.n_merge, false);
                    } break;
                case PROJECTOR_TYPE_IDEFICS3:
                    {
                        get_u32(KEY_PROJ_SCALE_FACTOR, hparams.n_merge, false);
                        get_u32(KEY_PREPROC_IMAGE_SIZE, hparams.image_longest_edge, false);
                    } break;
                case PROJECTOR_TYPE_LFM2:
                    {
                        get_u32(KEY_PROJ_SCALE_FACTOR, hparams.n_merge, false);
                        // ref: https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B/blob/main/processor_config.json
                        hparams.set_limit_image_tokens(64, 256);
                    } break;
                case PROJECTOR_TYPE_PIXTRAL:
                case PROJECTOR_TYPE_LIGHTONOCR:
                    {
                        // ref: https://huggingface.co/mistral-community/pixtral-12b/blob/main/preprocessor_config.json
                        // TODO: verify the image_min_tokens
                        hparams.n_merge = 1; // the original pixtral does not use patch merging
                        hparams.rope_theta = 10000.0f;
                        get_u32(KEY_SPATIAL_MERGE_SIZE, hparams.n_merge, false);
                        hparams.set_limit_image_tokens(8, 1024);
                        hparams.set_warmup_n_tokens(256); // avoid OOM on warmup
                    } break;
                case PROJECTOR_TYPE_KIMIVL:
                    {
                        hparams.rope_theta = 10000.0f;
                        get_u32(KEY_PROJ_SCALE_FACTOR, hparams.n_merge, false);
                        // TODO: check kimivl preprocessor for exact values
                        hparams.set_limit_image_tokens(8, 1024);
                        hparams.set_warmup_n_tokens(256); // avoid OOM on warmup
                    } break;
                case PROJECTOR_TYPE_PADDLEOCR:
                    {
                        hparams.n_merge = 2;
                        get_u32(KEY_IMAGE_MIN_PIXELS, hparams.image_min_pixels);
                        get_u32(KEY_IMAGE_MAX_PIXELS, hparams.image_max_pixels);

                        hparams.set_warmup_n_tokens(28*28); // avoid OOM on warmup
                    } break;
                case PROJECTOR_TYPE_KIMIK25:
                    {
                        hparams.rope_theta = 10000.0f;
                        get_u32(KEY_PROJ_SCALE_FACTOR, hparams.n_merge, false);

                        int min_pixels = 0, max_pixels = 0;
                        get_u32(KEY_IMAGE_MIN_PIXELS, min_pixels, false);
                        get_u32(KEY_IMAGE_MAX_PIXELS, max_pixels, false);
                        if (min_pixels > 0 && max_pixels > 0) {
                            hparams.image_min_pixels = min_pixels;
                            hparams.image_max_pixels = max_pixels;
                            hparams.warmup_image_size = static_cast<int>(std::sqrt(max_pixels));
                        } else {
                            hparams.set_limit_image_tokens(2, 4096);
                        }
                    } break;
                case PROJECTOR_TYPE_GEMMA4A:
                    {
                        // Gemma-4's feature extractor: 20 ms frames (320 samples,
                        // NOT the usual 25 ms/400), 10 ms hop, 512-point FFT.
                        hparams.audio_chunk_len   = 0;  // no fixed-length padding
                        hparams.audio_sample_rate = 16000;
                        hparams.audio_n_fft       = 512;
                        hparams.audio_window_len  = 320;
                        hparams.audio_hop_len     = 160;
                        // The published conversions carry a wrong rms_norm_eps;
                        // every gemma4a tower uses 1e-6, so it is pinned here
                        // rather than re-converting someone else's artifact.
                        hparams.eps = 1e-6f;
                    } break;
                case PROJECTOR_TYPE_GEMMA4UA:
                    {
                        // Encoder-free audio: raw 16 kHz waveform chunked into
                        // 640-sample frames (40 ms), no FFT or filterbank at all.
                        hparams.audio_chunk_len   = 0;
                        hparams.audio_sample_rate = 16000;
                        hparams.eps               = 1e-6f;
                        hparams.n_mel_bins        = 640;
                    } break;
                case PROJECTOR_TYPE_GEMMA4V:
                    {
                        // Upstream's constants for this tower. n_merge is the
                        // pooler's kernel, and the file carries no scale-factor
                        // key, so the default is what applies in practice.
                        hparams.rope_theta = 100.0f;
                        hparams.n_merge    = 3; // pooling_kernel_size
                        get_u32(KEY_PROJ_SCALE_FACTOR, hparams.n_merge, false);
                        hparams.set_limit_image_tokens(70, 1120);
                        hparams.set_warmup_n_tokens(256); // avoid OOM on warmup
                    } break;
                case PROJECTOR_TYPE_GEMMA4UV:
                    {
                        // Upstream's constants for the unified embedder: same
                        // rope theta and pooling kernel, but the "token merging"
                        // is done directly on the conv layer, so the patch size
                        // grows by n_merge and the separate pooling step goes
                        // away. Token limits are lifted to match the bigger
                        // effective patch (image_size 224 / patch 16 * 3 = 47)
                        // and the audio constants ride along because this mmproj
                        // carries BOTH towers in one file.
                        hparams.rope_theta = 100.0f;
                        hparams.n_merge    = 3; // pooling_kernel_size
                        get_u32(KEY_PROJ_SCALE_FACTOR, hparams.n_merge, false);
                        hparams.patch_size = hparams.patch_size * hparams.n_merge;
                        hparams.n_merge    = 1;
                        hparams.set_limit_image_tokens(40, 280);
                        hparams.set_warmup_n_tokens(256); // avoid OOM on warmup
                        hparams.audio_sample_rate      = 16000;
                        hparams.audio_n_fft            = 512;
                        hparams.audio_window_len       = 320;  // 20ms frame (NOT 25ms/400)
                        hparams.audio_hop_len          = 160;
                        hparams.eps = 1e-6f;
                    } break;
                case PROJECTOR_TYPE_GEMMA3:
                    {
                        // default value (used by all model sizes in gemma 3 family)
                        // number of patches for each **side** is reduced by a factor of 4
                        hparams.n_merge = 4;
                        // test model (tinygemma3) has a different value, we optionally read it
                        get_u32(KEY_PROJ_SCALE_FACTOR, hparams.n_merge, false);
                    } break;

                case PROJECTOR_TYPE_GEMMA3NV:
                    {
                        // Gemma3n uses MobileNetV5 which produces 256 tokens (16x16)
                        // Similar configuration to Gemma3
                        hparams.n_merge = 1;  // MobileNetV5 handles resizing internally
                        get_u32(KEY_PROJ_SCALE_FACTOR, hparams.n_merge, false);
                    } break;
                case PROJECTOR_TYPE_QWEN2VL:
                case PROJECTOR_TYPE_QWEN25VL:
                case PROJECTOR_TYPE_QWEN3VL:
                case PROJECTOR_TYPE_QWEN4VL:
                    {
                        hparams.n_merge = 2; // default value for Qwen 2 and 2.5
                        get_u32(KEY_SPATIAL_MERGE_SIZE, hparams.n_merge, false);
                        get_u32(KEY_WIN_ATTN_PATTERN, hparams.n_wa_pattern, model.proj_type == PROJECTOR_TYPE_QWEN25VL); // only 2.5 requires it
                        // ref: https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/blob/main/preprocessor_config.json
                        hparams.set_limit_image_tokens(8, 4096);
                        if (model.proj_type == PROJECTOR_TYPE_QWEN4VL) {
                            // the checkpoint's preprocessor_config (shortest_edge / longest_edge are pixel counts). The released
                            // maximum is 16.7 M pixels = 16384 merged tokens, whose O(n^2) ViT attention is too big for a default; the
                            // runtime keeps 4096 tokens unless --image-max-tokens asks for more (an image above that is downscaled, which
                            // the reference would not do)
                            int min_pixels = 0, max_pixels = 0;
                            get_u32(KEY_IMAGE_MIN_PIXELS, min_pixels, false);
                            get_u32(KEY_IMAGE_MAX_PIXELS, max_pixels, false);
                            const int area = hparams.patch_size * hparams.patch_size * hparams.n_merge * hparams.n_merge;
                            if (min_pixels > 0 && max_pixels > 0 && area > 0) {
                                hparams.set_limit_image_tokens(std::max(1, (min_pixels + area - 1) / area), std::min(4096, max_pixels / area));
                            }
                            // video_preprocessor_config.json size: pixel counts of a whole clip (t * h * w); absent in files converted before W8d, where the released
                            // values 4096 .. 25165824 are the same for every Qwen4 checkpoint
                            hparams.video_min_pixels = 4096;
                            hparams.video_max_pixels = 25165824;
                            get_u32(KEY_VIDEO_MIN_PIXELS, hparams.video_min_pixels, false);
                            get_u32(KEY_VIDEO_MAX_PIXELS, hparams.video_max_pixels, false);
                        }
                        hparams.set_warmup_n_tokens(46*46); // avoid OOM on warmup
                        const int warn_min_pixels = 1024 * hparams.n_merge * hparams.n_merge * hparams.patch_size * hparams.patch_size;
                        if (hparams.image_min_pixels < warn_min_pixels) {
                            LOG_WRN("%s: Qwen-VL models require at minimum 1024 image tokens to function correctly on grounding tasks\n", __func__);
                            LOG_WRN("%s: if you encounter problems with accuracy, try adding --image-min-tokens 1024\n", __func__);
                            LOG_WRN("%s: more info: https://github.com/ggml-org/llama.cpp/issues/16842\n\n", __func__);
                        }
                    } break;
                case PROJECTOR_TYPE_DOTS_OCR:
                    {
                        // dots.ocr: dynamic resolution, full attention (no window pattern)
                        hparams.n_merge = 2;
                        get_u32(KEY_SPATIAL_MERGE_SIZE, hparams.n_merge, false);
                        hparams.rope_theta = 10000.0f; // VisionRotaryEmbedding default
                        // dots_vit uses FULL (O(N^2)) attention with no windowing, so the
                        // vision encode cost grows quadratically with the patch count. On
                        // high-DPI documents the unbounded 4096-token budget produces ~16k
                        // patches and can exhaust/realloc-fault the GPU (observed: radv
                        // VK_ERROR_DEVICE_LOST). Cap the token budget so large pages are
                        // downscaled before encoding; 1280 covers full broadsheets/pages
                        // while staying well within a stable encode size.
                        hparams.set_limit_image_tokens(8, 1280);
                        hparams.set_warmup_n_tokens(46*46); // avoid OOM on warmup
                    } break;
                case PROJECTOR_TYPE_YOUTUVL:
                    {
                        hparams.n_merge = 2;
                        get_u32(KEY_SPATIAL_MERGE_SIZE, hparams.n_merge, false);
                        get_u32(KEY_ATTN_WINDOW_SIZE, hparams.attn_window_size, true);
                        std::vector<int> wa_layer_indexes_vec;
                        get_arr_int(KEY_WIN_ATTN_LAYER_INDEXES, wa_layer_indexes_vec, true);
                        for (auto & layer : wa_layer_indexes_vec) {
                            hparams.wa_layer_indexes.insert(layer);
                        }
                        // support max_height * max_width = 8000 * 8000. 8000/16/2 = 250 image tokens
                        hparams.set_limit_image_tokens(1, 62500);
                        hparams.set_warmup_n_tokens(16*16); // avoid OOM on warmup
                    } break;
                case PROJECTOR_TYPE_GLM_OCR:
                case PROJECTOR_TYPE_GLM4V:
                    {
                        hparams.rope_theta = 10000.0f;
                        hparams.n_merge = 2; // default value for GLM4-V
                        get_u32(KEY_SPATIAL_MERGE_SIZE, hparams.n_merge, false);
                        hparams.set_limit_image_tokens(8, 4096);
                        hparams.set_warmup_n_tokens(46*46); // avoid OOM on warmup
                    } break;
                case PROJECTOR_TYPE_LLAMA4:
                    {
                        hparams.rope_theta = 10000.0f;
                        get_u32(KEY_PROJ_SCALE_FACTOR, hparams.n_merge, false);
                        set_llava_uhd_res_candidates(model, 3);
                    } break;
                case PROJECTOR_TYPE_ULTRAVOX:
                case PROJECTOR_TYPE_QWEN2A:
                case PROJECTOR_TYPE_GLMA:
                case PROJECTOR_TYPE_VOXTRAL:
                case PROJECTOR_TYPE_MUSIC_FLAMINGO:
                    {
                        bool require_stack = model.proj_type == PROJECTOR_TYPE_ULTRAVOX ||
                                             model.proj_type == PROJECTOR_TYPE_VOXTRAL ||
                                             model.proj_type == PROJECTOR_TYPE_GLMA;
                        get_u32(KEY_A_PROJ_STACK_FACTOR, hparams.proj_stack_factor, require_stack);
                        hparams.ffn_op = FFN_GELU_ERF;
                        log_ffn_op = "gelu_erf"; // temporary solution for logging

                        // audio preprocessing params
                        hparams.audio_chunk_len    = 30; // in seconds
                        hparams.audio_sample_rate  = 16000;
                        hparams.audio_n_fft        = 400;
                        hparams.audio_window_len   = 400;
                        hparams.audio_hop_len      = 160;
                    } break;
                case PROJECTOR_TYPE_LFM2A:
                    {
                        // audio preprocessing params
                        hparams.audio_chunk_len        = 1; // in seconds
                        hparams.audio_sample_rate      = 16000;
                        hparams.audio_n_fft            = 512;
                        hparams.audio_window_len       = 400;
                        hparams.audio_hop_len          = 160;
                    } break;
                case PROJECTOR_TYPE_DEEPSEEK_OCR2:
                    {
                        // SAM ViT-B: 12 blocks, 768 dim, 16 patch, window attention
                        // Qwen2-0.5B: 24 layers, 896 dim, 14 heads, 2 KV heads
                        // Tiling handled by preprocessing, tokens by token count function
                        hparams.warmup_image_size = 640; // smallest tile size for warmup
                    } break;
                default:
                    break;
            }

            // sanity check
            {
                if (hparams.image_max_pixels < hparams.image_min_pixels) {
                    throw std::runtime_error(string_format("%s: image_max_pixels (%d) is less than image_min_pixels (%d)\n", __func__, hparams.image_max_pixels, hparams.image_min_pixels));
                }
            }

            LOG_INF("%s: projector:          %s\n", __func__, proj_type.c_str());
            LOG_INF("%s: n_embd:             %d\n", __func__, hparams.n_embd);
            LOG_INF("%s: n_head:             %d\n", __func__, hparams.n_head);
            LOG_INF("%s: n_ff:               %d\n", __func__, hparams.n_ff);
            LOG_INF("%s: n_layer:            %d\n", __func__, hparams.n_layer);
            LOG_INF("%s: ffn_op:             %s\n", __func__, log_ffn_op.c_str());
            LOG_INF("%s: projection_dim:     %d\n", __func__, hparams.projection_dim);
            if (is_vision) {
                LOG_INF("\n--- vision hparams ---\n");
                LOG_INF("%s: image_size:         %d\n", __func__, hparams.image_size);
                LOG_INF("%s: patch_size:         %d\n", __func__, hparams.patch_size);
                LOG_INF("%s: has_llava_proj:     %d\n", __func__, hparams.has_llava_projector);
                LOG_INF("%s: minicpmv_version:   %d\n", __func__, hparams.minicpmv_version);
                LOG_INF("%s: n_merge:            %d\n", __func__, hparams.n_merge);
                LOG_INF("%s: n_wa_pattern: %d\n", __func__, hparams.n_wa_pattern);
                if (!hparams.wa_layer_indexes.empty()) {
                    LOG_INF("%s: wa_layer_indexes:  ", __func__);
                    for (auto & layer : hparams.wa_layer_indexes) {
                        LOG_INF("%d ", layer);
                    }
                    LOG_INF("\n");
                }
                if (hparams.image_min_pixels > 0) {
                    LOG_INF("%s: image_min_pixels:   %d%s\n", __func__, hparams.image_min_pixels, hparams.custom_image_min_tokens > 0 ? " (custom value)" : "");
                }
                if (hparams.image_max_pixels > 0) {
                    LOG_INF("%s: image_max_pixels:   %d%s\n", __func__, hparams.image_max_pixels, hparams.custom_image_max_tokens > 0 ? " (custom value)" : "");
                }
            } else if (is_audio) {
                LOG_INF("\n--- audio hparams ---\n");
                LOG_INF("%s: n_mel_bins:         %d\n", __func__, hparams.n_mel_bins);
                LOG_INF("%s: proj_stack_factor:  %d\n", __func__, hparams.proj_stack_factor);
                LOG_INF("%s: audio_chunk_len:    %d\n", __func__, hparams.audio_chunk_len);
                LOG_INF("%s: audio_sample_rate:  %d\n", __func__, hparams.audio_sample_rate);
                LOG_INF("%s: audio_n_fft:        %d\n", __func__, hparams.audio_n_fft);
                LOG_INF("%s: audio_window_len:   %d\n", __func__, hparams.audio_window_len);
                LOG_INF("%s: audio_hop_len:      %d\n", __func__, hparams.audio_hop_len);
            }
            LOG_INF("\n");
            LOG_INF("%s: model size:         %.2f MiB\n", __func__, model_size / 1024.0 / 1024.0);
            LOG_INF("%s: metadata size:      %.2f MiB\n", __func__, ggml_get_mem_size(ctx_meta.get()) / 1024.0 / 1024.0);
        }
    }

    void load_tensors(clip_ctx & ctx_clip) {
        auto & model = ctx_clip.model;
        auto & hparams = model.hparams;
        std::map<std::string, size_t> tensor_offset;
        std::vector<ggml_tensor *> tensors_to_load;

        // TODO @ngxson : support both audio and video in the future
        const char * prefix = model.modality == CLIP_MODALITY_AUDIO ? "a" : "v";

        // get offsets
        for (int64_t i = 0; i < gguf_get_n_tensors(ctx_gguf.get()); ++i) {
            const char * name = gguf_get_tensor_name(ctx_gguf.get(), i);
            tensor_offset[name] = gguf_get_data_offset(ctx_gguf.get()) + gguf_get_tensor_offset(ctx_gguf.get(), i);
        }

        // create data context
        struct ggml_init_params params = {
            /*.mem_size =*/ static_cast<size_t>(gguf_get_n_tensors(ctx_gguf.get()) + 1) * ggml_tensor_overhead(),
            /*.mem_buffer =*/ NULL,
            /*.no_alloc =*/ true,
        };
        ctx_clip.ctx_data.reset(ggml_init(params));
        if (!ctx_clip.ctx_data) {
            throw std::runtime_error(string_format("%s: failed to init ggml context\n", __func__));
        }

        // helper function
        auto get_tensor = [&](const std::string & name, bool required = true) {
            ggml_tensor * cur = ggml_get_tensor(ctx_meta.get(), name.c_str());
            if (!cur && required) {
                throw std::runtime_error(string_format("%s: unable to find tensor %s\n", __func__, name.c_str()));
            }
            if (cur) {
                tensors_to_load.push_back(cur);
                // add tensors to context
                ggml_tensor * data_tensor = ggml_dup_tensor(ctx_clip.ctx_data.get(), cur);
                ggml_set_name(data_tensor, cur->name);
                cur = data_tensor;
            }
            return cur;
        };

        model.class_embedding = get_tensor(TN_CLASS_EMBD, false);

        model.pre_ln_w = get_tensor(string_format(TN_LN_PRE, prefix, "weight"), false);
        model.pre_ln_b = get_tensor(string_format(TN_LN_PRE, prefix, "bias"),   false);

        model.post_ln_w = get_tensor(string_format(TN_LN_POST, prefix, "weight"), false);
        model.post_ln_b = get_tensor(string_format(TN_LN_POST, prefix, "bias"),   false);

        model.patch_bias = get_tensor(TN_PATCH_BIAS, false);
        model.patch_embeddings_0 = get_tensor(TN_PATCH_EMBD,   false);
        model.patch_embeddings_1 = get_tensor(TN_PATCH_EMBD_1, false);

        model.norm_embd_w = get_tensor(string_format(TN_NORM_EMBD, "weight"), false);
        model.norm_embd_b = get_tensor(string_format(TN_NORM_EMBD, "bias"),   false);

        model.position_embeddings = get_tensor(string_format(TN_POS_EMBD, prefix), false);

        if (model.proj_type == PROJECTOR_TYPE_GEMMA3NV) {
            hparams.n_layer = 0; // gemma3n does not use normal layer structure
        }

        // DeepSeek-OCR uses custom layer loading (SAM + Qwen2), skip standard layers
        if (model.proj_type != PROJECTOR_TYPE_DEEPSEEK_OCR2) {

        // layers
        model.layers.resize(hparams.n_layer);
        for (int il = 0; il < hparams.n_layer; ++il) {
            auto & layer = model.layers[il];
            layer.k_w    = get_tensor(string_format(TN_ATTN_K,      prefix, il, "weight"), false);
            layer.q_w    = get_tensor(string_format(TN_ATTN_Q,      prefix, il, "weight"), false);
            layer.v_w    = get_tensor(string_format(TN_ATTN_V,      prefix, il, "weight"), false);
            layer.o_w    = get_tensor(string_format(TN_ATTN_OUTPUT, prefix, il, "weight"));
            layer.qkv_w  = get_tensor(string_format(TN_ATTN_QKV,    prefix, il, "weight"), false);
            layer.k_norm = get_tensor(string_format(TN_ATTN_K_NORM, prefix, il, "weight"), false);
            layer.q_norm = get_tensor(string_format(TN_ATTN_Q_NORM, prefix, il, "weight"), false);
            layer.ln_1_w = get_tensor(string_format(TN_LN_1,        prefix, il, "weight"), false);
            layer.ln_2_w = get_tensor(string_format(TN_LN_2,        prefix, il, "weight"), false);
            layer.ls_1_w = get_tensor(string_format(TN_LS_1,        prefix, il, "weight"), false); // no bias
            layer.ls_2_w = get_tensor(string_format(TN_LS_2,        prefix, il, "weight"), false); // no bias
            layer.attn_post_norm_w = get_tensor(string_format(TN_ATTN_POST_NORM, prefix, il, "weight"), false);
            layer.ffn_post_norm_w  = get_tensor(string_format(TN_FFN_POST_NORM,  prefix, il, "weight"), false);

            layer.k_b    = get_tensor(string_format(TN_ATTN_K,      prefix, il, "bias"), false);
            layer.q_b    = get_tensor(string_format(TN_ATTN_Q,      prefix, il, "bias"), false);
            layer.v_b    = get_tensor(string_format(TN_ATTN_V,      prefix, il, "bias"), false);
            layer.o_b    = get_tensor(string_format(TN_ATTN_OUTPUT, prefix, il, "bias"), false);
            layer.qkv_b  = get_tensor(string_format(TN_ATTN_QKV,    prefix, il, "bias"), false);
            layer.ln_1_b = get_tensor(string_format(TN_LN_1,        prefix, il, "bias"), false);
            layer.ln_2_b = get_tensor(string_format(TN_LN_2,        prefix, il, "bias"), false);

            // ffn
            layer.ff_up_w   = get_tensor(string_format(TN_FFN_UP,   prefix, il, "weight"));
            layer.ff_up_b   = get_tensor(string_format(TN_FFN_UP,   prefix, il, "bias"),   false);
            layer.ff_gate_w = get_tensor(string_format(TN_FFN_GATE, prefix, il, "weight"), false);
            layer.ff_gate_b = get_tensor(string_format(TN_FFN_GATE, prefix, il, "bias"),   false);
            layer.ff_down_w = get_tensor(string_format(TN_FFN_DOWN, prefix, il, "weight"));
            layer.ff_down_b = get_tensor(string_format(TN_FFN_DOWN, prefix, il, "bias"),   false);


            // qwen3vl deepstack layer
            layer.deepstack_norm_w = get_tensor(string_format(TN_DEEPSTACK_NORM, il, "weight"), false);
            layer.deepstack_norm_b = get_tensor(string_format(TN_DEEPSTACK_NORM, il, "bias"), false);
            layer.deepstack_fc1_w  = get_tensor(string_format(TN_DEEPSTACK_FC1,  il, "weight"), false);
            layer.deepstack_fc1_b  = get_tensor(string_format(TN_DEEPSTACK_FC1,  il, "bias"), false);
            layer.deepstack_fc2_w  = get_tensor(string_format(TN_DEEPSTACK_FC2,  il, "weight"), false);
            layer.deepstack_fc2_b  = get_tensor(string_format(TN_DEEPSTACK_FC2,  il, "bias"), false);
            if (layer.has_deepstack()) {
                model.n_deepstack_layers++;
            }

            // some models already exported with legacy (incorrect) naming which is quite messy, let's fix it here
            // note: Qwen model converted from the old surgery script has n_ff = 0, so we cannot use n_ff to check!
            bool is_ffn_swapped = (
                    // only old models need this fix
                    model.proj_type == PROJECTOR_TYPE_MLP
                    || model.proj_type == PROJECTOR_TYPE_MLP_NORM
                    || model.proj_type == PROJECTOR_TYPE_LDP
                    || model.proj_type == PROJECTOR_TYPE_LDPV2
                    || model.proj_type == PROJECTOR_TYPE_QWEN2VL
                    || model.proj_type == PROJECTOR_TYPE_QWEN25VL
                    || model.proj_type == PROJECTOR_TYPE_GLM_EDGE
                    || model.proj_type == PROJECTOR_TYPE_GEMMA3
                    || model.proj_type == PROJECTOR_TYPE_IDEFICS3
                    || model.proj_type == PROJECTOR_TYPE_MINICPMV
                ) && layer.ff_up_w && layer.ff_down_w && layer.ff_down_w->ne[0] == hparams.n_embd;
            if (is_ffn_swapped) {
                // swap up and down weights
                ggml_tensor * tmp = layer.ff_up_w;
                layer.ff_up_w = layer.ff_down_w;
                layer.ff_down_w = tmp;
                // swap up and down biases
                tmp = layer.ff_up_b;
                layer.ff_up_b = layer.ff_down_b;
                layer.ff_down_b = tmp;
                if (il == 0) {
                    LOG_WRN("%s: ffn up/down are swapped\n", __func__);
                }
            }
        }

        } // end: skip standard layers for DeepSeek-OCR

        switch (model.proj_type) {
            case PROJECTOR_TYPE_MLP:
            case PROJECTOR_TYPE_MLP_NORM:
                {
                    // LLaVA projection
                    model.mm_0_w = get_tensor(string_format(TN_LLAVA_PROJ, 0, "weight"), false);
                    model.mm_0_b = get_tensor(string_format(TN_LLAVA_PROJ, 0, "bias"), false);
                    // Yi-type llava
                    model.mm_1_w = get_tensor(string_format(TN_LLAVA_PROJ, 1, "weight"), false);
                    model.mm_1_b = get_tensor(string_format(TN_LLAVA_PROJ, 1, "bias"), false);
                    // missing in Yi-type llava
                    model.mm_2_w = get_tensor(string_format(TN_LLAVA_PROJ, 2, "weight"), false);
                    model.mm_2_b = get_tensor(string_format(TN_LLAVA_PROJ, 2, "bias"), false);
                    // Yi-type llava
                    model.mm_3_w = get_tensor(string_format(TN_LLAVA_PROJ, 3, "weight"), false);
                    model.mm_3_b = get_tensor(string_format(TN_LLAVA_PROJ, 3, "bias"), false);
                    model.mm_4_w = get_tensor(string_format(TN_LLAVA_PROJ, 4, "weight"), false);
                    model.mm_4_b = get_tensor(string_format(TN_LLAVA_PROJ, 4, "bias"), false);
                    if (model.mm_3_w) {
                        // TODO: this is a hack to support Yi-type llava
                        model.proj_type = PROJECTOR_TYPE_MLP_NORM;
                    }
                    model.image_newline = get_tensor(TN_IMAGE_NEWLINE, false);
                } break;
            case PROJECTOR_TYPE_LDP:
                {
                    // MobileVLM projection
                    model.mm_model_mlp_1_w = get_tensor(string_format(TN_MVLM_PROJ_MLP, 1, "weight"));
                    model.mm_model_mlp_1_b = get_tensor(string_format(TN_MVLM_PROJ_MLP, 1, "bias"));
                    model.mm_model_mlp_3_w = get_tensor(string_format(TN_MVLM_PROJ_MLP, 3, "weight"));
                    model.mm_model_mlp_3_b = get_tensor(string_format(TN_MVLM_PROJ_MLP, 3, "bias"));
                    model.mm_model_block_1_block_0_0_w = get_tensor(string_format(TN_MVLM_PROJ_BLOCK, 1, 0, "0.weight"));
                    model.mm_model_block_1_block_0_1_w = get_tensor(string_format(TN_MVLM_PROJ_BLOCK, 1, 0, "1.weight"));
                    model.mm_model_block_1_block_0_1_b = get_tensor(string_format(TN_MVLM_PROJ_BLOCK, 1, 0, "1.bias"));
                    model.mm_model_block_1_block_1_fc1_w = get_tensor(string_format(TN_MVLM_PROJ_BLOCK, 1, 1, "fc1.weight"));
                    model.mm_model_block_1_block_1_fc1_b = get_tensor(string_format(TN_MVLM_PROJ_BLOCK, 1, 1, "fc1.bias"));
                    model.mm_model_block_1_block_1_fc2_w = get_tensor(string_format(TN_MVLM_PROJ_BLOCK, 1, 1, "fc2.weight"));
                    model.mm_model_block_1_block_1_fc2_b = get_tensor(string_format(TN_MVLM_PROJ_BLOCK, 1, 1, "fc2.bias"));
                    model.mm_model_block_1_block_2_0_w = get_tensor(string_format(TN_MVLM_PROJ_BLOCK, 1, 2, "0.weight"));
                    model.mm_model_block_1_block_2_1_w = get_tensor(string_format(TN_MVLM_PROJ_BLOCK, 1, 2, "1.weight"));
                    model.mm_model_block_1_block_2_1_b = get_tensor(string_format(TN_MVLM_PROJ_BLOCK, 1, 2, "1.bias"));
                    model.mm_model_block_2_block_0_0_w = get_tensor(string_format(TN_MVLM_PROJ_BLOCK, 2, 0, "0.weight"));
                    model.mm_model_block_2_block_0_1_w = get_tensor(string_format(TN_MVLM_PROJ_BLOCK, 2, 0, "1.weight"));
                    model.mm_model_block_2_block_0_1_b = get_tensor(string_format(TN_MVLM_PROJ_BLOCK, 2, 0, "1.bias"));
                    model.mm_model_block_2_block_1_fc1_w = get_tensor(string_format(TN_MVLM_PROJ_BLOCK, 2, 1, "fc1.weight"));
                    model.mm_model_block_2_block_1_fc1_b = get_tensor(string_format(TN_MVLM_PROJ_BLOCK, 2, 1, "fc1.bias"));
                    model.mm_model_block_2_block_1_fc2_w = get_tensor(string_format(TN_MVLM_PROJ_BLOCK, 2, 1, "fc2.weight"));
                    model.mm_model_block_2_block_1_fc2_b = get_tensor(string_format(TN_MVLM_PROJ_BLOCK, 2, 1, "fc2.bias"));
                    model.mm_model_block_2_block_2_0_w = get_tensor(string_format(TN_MVLM_PROJ_BLOCK, 2, 2, "0.weight"));
                    model.mm_model_block_2_block_2_1_w = get_tensor(string_format(TN_MVLM_PROJ_BLOCK, 2, 2, "1.weight"));
                    model.mm_model_block_2_block_2_1_b = get_tensor(string_format(TN_MVLM_PROJ_BLOCK, 2, 2, "1.bias"));
                } break;
            case PROJECTOR_TYPE_LDPV2:
                {
                    // MobilVLM_V2 projection
                    model.mm_model_mlp_0_w = get_tensor(string_format(TN_MVLM_PROJ_MLP, 0, "weight"));
                    model.mm_model_mlp_0_b = get_tensor(string_format(TN_MVLM_PROJ_MLP, 0, "bias"));
                    model.mm_model_mlp_2_w = get_tensor(string_format(TN_MVLM_PROJ_MLP, 2, "weight"));
                    model.mm_model_mlp_2_b = get_tensor(string_format(TN_MVLM_PROJ_MLP, 2, "bias"));
                    model.mm_model_peg_0_w = get_tensor(string_format(TN_MVLM_PROJ_PEG, 0, "weight"));
                    model.mm_model_peg_0_b = get_tensor(string_format(TN_MVLM_PROJ_PEG, 0, "bias"));
                } break;
            case PROJECTOR_TYPE_MINICPMV:
                {
                    // model.mm_model_pos_embed = get_tensor(new_clip->ctx_data, TN_MINICPMV_POS_EMBD);
                    model.mm_model_pos_embed_k = get_tensor(TN_MINICPMV_POS_EMBD_K);
                    model.mm_model_query = get_tensor(TN_MINICPMV_QUERY);
                    model.mm_model_proj = get_tensor(TN_MINICPMV_PROJ);
                    model.mm_model_kv_proj = get_tensor(TN_MINICPMV_KV_PROJ);
                    model.mm_model_attn_q_w = get_tensor(string_format(TN_MINICPMV_ATTN, "q", "weight"));
                    model.mm_model_attn_k_w = get_tensor(string_format(TN_MINICPMV_ATTN, "k", "weight"));
                    model.mm_model_attn_v_w = get_tensor(string_format(TN_MINICPMV_ATTN, "v", "weight"));
                    model.mm_model_attn_q_b = get_tensor(string_format(TN_MINICPMV_ATTN, "q", "bias"));
                    model.mm_model_attn_k_b = get_tensor(string_format(TN_MINICPMV_ATTN, "k", "bias"));
                    model.mm_model_attn_v_b = get_tensor(string_format(TN_MINICPMV_ATTN, "v", "bias"));
                    model.mm_model_attn_o_w = get_tensor(string_format(TN_MINICPMV_ATTN, "out", "weight"));
                    model.mm_model_attn_o_b = get_tensor(string_format(TN_MINICPMV_ATTN, "out", "bias"));
                    model.mm_model_ln_q_w = get_tensor(string_format(TN_MINICPMV_LN, "q", "weight"));
                    model.mm_model_ln_q_b = get_tensor(string_format(TN_MINICPMV_LN, "q", "bias"));
                    model.mm_model_ln_kv_w = get_tensor(string_format(TN_MINICPMV_LN, "kv", "weight"));
                    model.mm_model_ln_kv_b = get_tensor(string_format(TN_MINICPMV_LN, "kv", "bias"));
                    model.mm_model_ln_post_w = get_tensor(string_format(TN_MINICPMV_LN, "post", "weight"));
                    model.mm_model_ln_post_b = get_tensor(string_format(TN_MINICPMV_LN, "post", "bias"));
                } break;
            case PROJECTOR_TYPE_GLM_EDGE:
                {
                    model.mm_model_adapter_conv_w = get_tensor(string_format(TN_GLM_ADAPER_CONV, "weight"));
                    model.mm_model_adapter_conv_b = get_tensor(string_format(TN_GLM_ADAPER_CONV, "bias"));
                    model.mm_model_mlp_0_w = get_tensor(string_format(TN_GLM_ADAPTER_LINEAR, "weight"));
                    model.mm_model_ln_q_w = get_tensor(string_format(TN_GLM_ADAPTER_NORM_1, "weight"));
                    model.mm_model_ln_q_b = get_tensor(string_format(TN_GLM_ADAPTER_NORM_1, "bias"));
                    model.mm_model_mlp_1_w = get_tensor(string_format(TN_GLM_ADAPTER_D_H_2_4H, "weight"));
                    model.mm_model_mlp_2_w = get_tensor(string_format(TN_GLM_ADAPTER_GATE, "weight"));
                    model.mm_model_mlp_3_w = get_tensor(string_format(TN_GLM_ADAPTER_D_4H_2_H, "weight"));
                    model.mm_boi = get_tensor(string_format(TN_TOK_GLM_BOI));
                    model.mm_eoi = get_tensor(string_format(TN_TOK_GLM_EOI));
                } break;
            case PROJECTOR_TYPE_QWEN2VL:
            case PROJECTOR_TYPE_QWEN25VL:
                {
                    model.mm_0_w = get_tensor(string_format(TN_LLAVA_PROJ, 0, "weight"));
                    model.mm_0_b = get_tensor(string_format(TN_LLAVA_PROJ, 0, "bias"));
                    model.mm_1_w = get_tensor(string_format(TN_LLAVA_PROJ, 2, "weight"));
                    model.mm_1_b = get_tensor(string_format(TN_LLAVA_PROJ, 2, "bias"));
                } break;
            case PROJECTOR_TYPE_DOTS_OCR:
                {
                    // merger: ln_q (LayerNorm) + mlp.0/mlp.2 (Linear/GELU/Linear)
                    model.mm_input_norm_w = get_tensor(TN_MM_INP_NORM);
                    model.mm_input_norm_b = get_tensor(TN_MM_INP_NORM_B);
                    model.mm_0_w = get_tensor(string_format(TN_LLAVA_PROJ, 0, "weight"));
                    model.mm_0_b = get_tensor(string_format(TN_LLAVA_PROJ, 0, "bias"));
                    model.mm_1_w = get_tensor(string_format(TN_LLAVA_PROJ, 2, "weight"));
                    model.mm_1_b = get_tensor(string_format(TN_LLAVA_PROJ, 2, "bias"));
                } break;
            case PROJECTOR_TYPE_QWEN3VL:
            case PROJECTOR_TYPE_QWEN4VL:
                {
                    model.mm_0_w = get_tensor(string_format(TN_LLAVA_PROJ, 0, "weight"));
                    model.mm_0_b = get_tensor(string_format(TN_LLAVA_PROJ, 0, "bias"));
                    model.mm_1_w = get_tensor(string_format(TN_LLAVA_PROJ, 2, "weight"));
                    model.mm_1_b = get_tensor(string_format(TN_LLAVA_PROJ, 2, "bias"));
                } break;
            case PROJECTOR_TYPE_YOUTUVL:
                {
                    model.mm_input_norm_w = get_tensor(TN_MM_INP_NORM);        // merger.ln_q (RMS norm)
                    model.mm_0_w = get_tensor(string_format(TN_LLAVA_PROJ, 0, "weight"));  // merger.mlp.0
                    model.mm_0_b = get_tensor(string_format(TN_LLAVA_PROJ, 0, "bias"));
                    model.mm_1_w = get_tensor(string_format(TN_LLAVA_PROJ, 2, "weight"));  // merger.mlp.2
                    model.mm_1_b = get_tensor(string_format(TN_LLAVA_PROJ, 2, "bias"));
                } break;
            case PROJECTOR_TYPE_GLM_OCR:
            case PROJECTOR_TYPE_GLM4V:
                {
                    model.projection     = get_tensor(TN_MM_PROJECTOR);
                    model.mm_ffn_up_w    = get_tensor(string_format(TN_MM_UP,        "weight"));
                    model.mm_ffn_up_b    = get_tensor(string_format(TN_MM_UP,        "bias"), false);
                    model.mm_ffn_gate_w  = get_tensor(string_format(TN_MM_GATE,      "weight"));
                    model.mm_ffn_gate_b  = get_tensor(string_format(TN_MM_GATE,      "bias"), false);
                    model.mm_ffn_down_w  = get_tensor(string_format(TN_MM_DOWN,      "weight"));
                    model.mm_ffn_down_b  = get_tensor(string_format(TN_MM_DOWN,      "bias"), false);
                    model.mm_post_norm_w = get_tensor(string_format(TN_MM_POST_NORM, "weight"));
                    model.mm_post_norm_b = get_tensor(string_format(TN_MM_POST_NORM, "bias"), false);
                    model.mm_patch_merger_w = get_tensor(string_format(TN_MM_PATCH_MERGER, "weight"));
                    model.mm_patch_merger_b = get_tensor(string_format(TN_MM_PATCH_MERGER, "bias"));
                } break;
            case PROJECTOR_TYPE_GEMMA4A:
                {
                    for (int i = 0; i < 2; i++) {
                        model.sscp_conv_w[i] = get_tensor(string_format(TN_A_CONV1D, i, "weight"));
                        model.sscp_conv_b[i] = get_tensor(string_format(TN_A_CONV1D, i, "bias"), false);
                        model.sscp_norm_w[i] = get_tensor(string_format(TN_A_CONV1D_NORM, i, "weight"), false);
                    }
                    model.sscp_inp_proj_w  = get_tensor(string_format(TN_A_INP_PROJ, "weight"));
                    model.sscp_inp_proj_b  = get_tensor(string_format(TN_A_INP_PROJ, "bias"), false);
                    model.audio_out_proj_w = get_tensor(string_format(TN_A_OUT_PROJ, "weight"), false);
                    model.audio_out_proj_b = get_tensor(string_format(TN_A_OUT_PROJ, "bias"), false);
                    // The AUDIO embedder lives in mm.a.*, apart from the vision
                    // mm.*, so one mmproj can carry both towers.
                    model.mm_soft_emb_norm_w = get_tensor(string_format(TN_A_MM_SOFT_EMB_N, "weight"), false);
                    model.mm_input_proj_w    = get_tensor(string_format(TN_A_MM_INP_PROJ, "weight"), false);
                } break;
            case PROJECTOR_TYPE_GEMMA4UA:
                {
                    // One projection from the raw-frame space into the LLM
                    // embedding, in the mm.a.* namespace of the shared mmproj.
                    model.mm_input_proj_w = get_tensor(string_format(TN_A_MM_INP_PROJ, "weight"));
                } break;
            case PROJECTOR_TYPE_GEMMA4V:
                {
                    // One projection, no soft-embedding norm, plus the pair the
                    // pooled tokens are standardised by. They ARE in the
                    // published mmprojs (gemma-4-26B-A4B-it carries
                    // v.std_bias and v.std_scale, both [1152]); an earlier read
                    // of a different file concluded they were absent and the
                    // step was skipped, which left the projection reading
                    // tokens on the wrong scale.
                    model.mm_input_proj_w = get_tensor(TN_MM_INP_PROJ);
                    model.std_bias        = get_tensor(TN_V_STD_BIAS,  false);
                    model.std_scale       = get_tensor(TN_V_STD_SCALE, false);
                } break;
            case PROJECTOR_TYPE_GEMMA4UV:
                {
                    // The unified embedder: NO tower blocks at all. Its whole
                    // stack is one im2col patch embedder with three LayerNorms
                    // (two after the patch, one after the position tables), the
                    // x/y position tables, and one projection. Same tensor name
                    // for the projection as the towered variant; the patch norms
                    // are the new v.patch_norm.* names TN_PATCH_NORM covers.
                    model.mm_input_proj_w = get_tensor(TN_MM_INP_PROJ);
                    model.patch_norm_1_w  = get_tensor(string_format(TN_PATCH_NORM, 1, "weight"));
                    model.patch_norm_1_b  = get_tensor(string_format(TN_PATCH_NORM, 1, "bias"));
                    model.patch_norm_2_w  = get_tensor(string_format(TN_PATCH_NORM, 2, "weight"));
                    model.patch_norm_2_b  = get_tensor(string_format(TN_PATCH_NORM, 2, "bias"));
                    model.patch_norm_3_w  = get_tensor(string_format(TN_PATCH_NORM, 3, "weight")); // pos_norm
                    model.patch_norm_3_b  = get_tensor(string_format(TN_PATCH_NORM, 3, "bias"));  // pos_norm
                } break;
            case PROJECTOR_TYPE_GEMMA3:
                {
                    model.mm_input_proj_w = get_tensor(TN_MM_INP_PROJ);
                    model.mm_soft_emb_norm_w = get_tensor(TN_MM_SOFT_EMB_N);
                } break;
            case PROJECTOR_TYPE_GEMMA3NV:
                {
                    model.mobilenet_stem_conv_w = get_tensor(TN_MNV5_STEM_CONV, false);
                    model.mobilenet_stem_conv_b = get_tensor(TN_MNV5_STEM_BIAS, false);
                    model.mobilenet_stem_norm_w = get_tensor(TN_MNV5_STEM_BN, false);

                    model.msfa_ffn_expand_w  = get_tensor(TN_MNV5_MSFA_FFN_EXP_W, false);
                    model.msfa_ffn_expand_bn = get_tensor(TN_MNV5_MSFA_FFN_EXP_BN, false); // Consume BN if present but likely folded
                    model.msfa_ffn_project_w = get_tensor(TN_MNV5_MSFA_FFN_PROJ_W, false);
                    model.msfa_ffn_project_bn = get_tensor(TN_MNV5_MSFA_FFN_PROJ_BN, false);

                    model.msfa_concat_norm_w = get_tensor(TN_MNV5_MSFA_NORM, false);

                    // Dynamically load blocks stage by stage
                    for (int stage = 0; stage < 4; ++stage) {
                        int blocks_found_in_stage = 0;

                        for (int blk_idx = 0; ; ++blk_idx) {
                            bool found_block = false;
                            mobilenetv5_block block;

                            // 1. Check for Edge Residual (S0)
                            block.s0_conv_exp_w = get_tensor(string_format(TN_MNV5_BLK_S0_EXP_W, stage, blk_idx), false);
                            if (block.s0_conv_exp_w) {
                                found_block = true;
                                block.s0_bn1_w      = get_tensor(string_format(TN_MNV5_BLK_S0_BN1_W, stage, blk_idx), false);
                                block.s0_conv_pwl_w = get_tensor(string_format(TN_MNV5_BLK_S0_PWL_W, stage, blk_idx), false);
                                block.s0_bn2_w      = get_tensor(string_format(TN_MNV5_BLK_S0_BN2_W, stage, blk_idx), false);
                            }
                            // 2. Check for UIR (Universal Inverted Residual)
                            else {
                                // Check for dw_start OR pw_exp (some UIR blocks skip dw_start)
                                block.dw_start_w = get_tensor(string_format(TN_MNV5_BLK_DW_START_W, stage, blk_idx), false);
                                block.pw_exp_w   = get_tensor(string_format(TN_MNV5_BLK_PW_EXP_W, stage, blk_idx), false);

                                if (block.dw_start_w || block.pw_exp_w) {
                                    found_block = true;
                                    if (block.dw_start_w) {
                                        block.dw_start_bn_w = get_tensor(string_format(TN_MNV5_BLK_DW_START_BN, stage, blk_idx), false);
                                    }
                                    if (block.pw_exp_w) {
                                        block.pw_exp_bn_w   = get_tensor(string_format(TN_MNV5_BLK_PW_EXP_BN, stage, blk_idx), false);
                                    }
                                    block.dw_mid_w      = get_tensor(string_format(TN_MNV5_BLK_DW_MID_W, stage, blk_idx), false);
                                    if (block.dw_mid_w) {
                                        block.dw_mid_bn_w   = get_tensor(string_format(TN_MNV5_BLK_DW_MID_BN, stage, blk_idx), false);
                                    }
                                    block.pw_proj_w     = get_tensor(string_format(TN_MNV5_BLK_PW_PROJ_W, stage, blk_idx), false);
                                    if (block.pw_proj_w) {
                                        block.pw_proj_bn_w  = get_tensor(string_format(TN_MNV5_BLK_PW_PROJ_BN, stage, blk_idx), false);
                                    }
                                    block.layer_scale_w = get_tensor(string_format(TN_MNV5_BLK_LAYER_SCALE, stage, blk_idx), false);
                                }
                            }

                            // 3. Check for Attention (MQA)
                            // Even if UIR/Edge check failed, this might be a pure attention block
                            ggml_tensor* attn_q_check = get_tensor(string_format(TN_MNV5_ATTN_Q_W, stage, blk_idx), false);
                            if (attn_q_check) {
                                found_block = true;
                                block.attn_q_w = attn_q_check;
                                block.attn_k_w = get_tensor(string_format(TN_MNV5_ATTN_K_W, stage, blk_idx), false);
                                block.attn_v_w = get_tensor(string_format(TN_MNV5_ATTN_V_W, stage, blk_idx), false);
                                block.attn_o_w = get_tensor(string_format(TN_MNV5_ATTN_O_W, stage, blk_idx), false);
                                block.attn_k_dw_w   = get_tensor(string_format(TN_MNV5_ATTN_K_DW, stage, blk_idx), false);
                                block.attn_k_norm_w = get_tensor(string_format(TN_MNV5_ATTN_K_NORM, stage, blk_idx), false);
                                block.attn_v_dw_w   = get_tensor(string_format(TN_MNV5_ATTN_V_DW, stage, blk_idx), false);
                                block.attn_v_norm_w = get_tensor(string_format(TN_MNV5_ATTN_V_NORM, stage, blk_idx), false);
                                block.attn_norm_w   = get_tensor(string_format(TN_MNV5_ATTN_NORM, stage, blk_idx), false);
                                // Note: Attention blocks also have layer_scale, load it if not already loaded by UIR check
                                if (!block.layer_scale_w) {
                                    block.layer_scale_w = get_tensor(string_format(TN_MNV5_BLK_LAYER_SCALE, stage, blk_idx), false);
                                }
                            }

                            if (found_block) {
                                model.mobilenet_blocks.push_back(block);
                                blocks_found_in_stage++;
                            } else {
                                // End of blocks for this stage
                                break;
                            }
                        }

                        // Track where this stage ends in the flat vector
                        if (blocks_found_in_stage > 0) {
                            model.mobilenet_stage_ends.push_back(model.mobilenet_blocks.size() - 1);
                            LOG_INF("%s: Stage %d ended at global block index %zu\n", __func__, stage, model.mobilenet_blocks.size() - 1);
                        }
                    }
                    model.mm_input_proj_w = get_tensor(TN_MM_INP_PROJ);
                    model.mm_soft_emb_norm_w = get_tensor(TN_MM_SOFT_EMB_N);
                } break;
            case PROJECTOR_TYPE_IDEFICS3:
                {
                    model.projection = get_tensor(TN_MM_PROJECTOR);
                } break;
            case PROJECTOR_TYPE_LFM2:
                {
                    model.mm_input_norm_w = get_tensor(TN_MM_INP_NORM, false);
                    model.mm_input_norm_b = get_tensor(TN_MM_INP_NORM_B, false);
                    model.mm_1_w = get_tensor(string_format(TN_LLAVA_PROJ, 1, "weight"));
                    model.mm_1_b = get_tensor(string_format(TN_LLAVA_PROJ, 1, "bias"));
                    model.mm_2_w = get_tensor(string_format(TN_LLAVA_PROJ, 2, "weight"));
                    model.mm_2_b = get_tensor(string_format(TN_LLAVA_PROJ, 2, "bias"));
                } break;
            case PROJECTOR_TYPE_KIMIVL:
            case PROJECTOR_TYPE_PADDLEOCR:
            case PROJECTOR_TYPE_KIMIK25:
                {
                    model.mm_input_norm_w = get_tensor(TN_MM_INP_NORM);
                    model.mm_input_norm_b = get_tensor(TN_MM_INP_NORM_B);
                    model.mm_1_w = get_tensor(string_format(TN_LLAVA_PROJ, 1, "weight"));
                    model.mm_1_b = get_tensor(string_format(TN_LLAVA_PROJ, 1, "bias"));
                    model.mm_2_w = get_tensor(string_format(TN_LLAVA_PROJ, 2, "weight"));
                    model.mm_2_b = get_tensor(string_format(TN_LLAVA_PROJ, 2, "bias"));
                } break;
            case PROJECTOR_TYPE_PIXTRAL:
                {
                    model.mm_1_w = get_tensor(string_format(TN_LLAVA_PROJ, 1, "weight"));
                    model.mm_1_b = get_tensor(string_format(TN_LLAVA_PROJ, 1, "bias"), false);
                    model.mm_2_w = get_tensor(string_format(TN_LLAVA_PROJ, 2, "weight"));
                    model.mm_2_b = get_tensor(string_format(TN_LLAVA_PROJ, 2, "bias"), false);
                    // [IMG_BREAK] token embedding
                    model.token_embd_img_break = get_tensor(TN_TOK_IMG_BREAK);
                    // for mistral small 3.1
                    model.mm_input_norm_w   = get_tensor(TN_MM_INP_NORM, false);
                    model.mm_patch_merger_w = get_tensor(string_format(TN_MM_PATCH_MERGER, "weight"), false);
                } break;
            case PROJECTOR_TYPE_LIGHTONOCR:
                {
                    model.mm_1_w = get_tensor(string_format(TN_LLAVA_PROJ, 1, "weight"));
                    model.mm_1_b = get_tensor(string_format(TN_LLAVA_PROJ, 1, "bias"), false);
                    model.mm_2_w = get_tensor(string_format(TN_LLAVA_PROJ, 2, "weight"));
                    model.mm_2_b = get_tensor(string_format(TN_LLAVA_PROJ, 2, "bias"), false);
                    model.mm_input_norm_w   = get_tensor(TN_MM_INP_NORM, false);
                    model.mm_patch_merger_w = get_tensor(string_format(TN_MM_PATCH_MERGER, "weight"), false);
                } break;
            case PROJECTOR_TYPE_ULTRAVOX:
                {
                    model.conv1d_1_w = get_tensor(string_format(TN_CONV1D, 1, "weight"));
                    model.conv1d_1_b = get_tensor(string_format(TN_CONV1D, 1, "bias"));
                    model.conv1d_2_w = get_tensor(string_format(TN_CONV1D, 2, "weight"));
                    model.conv1d_2_b = get_tensor(string_format(TN_CONV1D, 2, "bias"));
                    model.mm_1_w = get_tensor(string_format(TN_MM_AUDIO_MLP, 1, "weight"));
                    model.mm_2_w = get_tensor(string_format(TN_MM_AUDIO_MLP, 2, "weight"));
                    model.mm_norm_pre_w = get_tensor(string_format(TN_MM_NORM_PRE, "weight"));
                    model.mm_norm_mid_w = get_tensor(string_format(TN_MM_NORM_MID, "weight"));
                } break;
            case PROJECTOR_TYPE_QWEN2A:
                {
                    model.conv1d_1_w = get_tensor(string_format(TN_CONV1D, 1, "weight"));
                    model.conv1d_1_b = get_tensor(string_format(TN_CONV1D, 1, "bias"));
                    model.conv1d_2_w = get_tensor(string_format(TN_CONV1D, 2, "weight"));
                    model.conv1d_2_b = get_tensor(string_format(TN_CONV1D, 2, "bias"));
                    model.mm_fc_w = get_tensor(string_format(TN_MM_AUDIO_FC, "weight"));
                    model.mm_fc_b = get_tensor(string_format(TN_MM_AUDIO_FC, "bias"));
                } break;
            case PROJECTOR_TYPE_VOXTRAL:
                {
                    model.conv1d_1_w = get_tensor(string_format(TN_CONV1D, 1, "weight"));
                    model.conv1d_1_b = get_tensor(string_format(TN_CONV1D, 1, "bias"));
                    model.conv1d_2_w = get_tensor(string_format(TN_CONV1D, 2, "weight"));
                    model.conv1d_2_b = get_tensor(string_format(TN_CONV1D, 2, "bias"));
                    model.mm_1_w = get_tensor(string_format(TN_MM_AUDIO_MLP, 1, "weight"));
                    model.mm_2_w = get_tensor(string_format(TN_MM_AUDIO_MLP, 2, "weight"));
                } break;
            case PROJECTOR_TYPE_MUSIC_FLAMINGO:
                {
                    model.conv1d_1_w = get_tensor(string_format(TN_CONV1D, 1, "weight"));
                    model.conv1d_1_b = get_tensor(string_format(TN_CONV1D, 1, "bias"));
                    model.conv1d_2_w = get_tensor(string_format(TN_CONV1D, 2, "weight"));
                    model.conv1d_2_b = get_tensor(string_format(TN_CONV1D, 2, "bias"));
                    model.mm_1_w = get_tensor(string_format(TN_MM_AUDIO_MLP, 1, "weight"));
                    model.mm_1_b = get_tensor(string_format(TN_MM_AUDIO_MLP, 1, "bias"));
                    model.mm_2_w = get_tensor(string_format(TN_MM_AUDIO_MLP, 2, "weight"));
                    model.mm_2_b = get_tensor(string_format(TN_MM_AUDIO_MLP, 2, "bias"));
                } break;
            case PROJECTOR_TYPE_INTERNVL:
                {
                    model.mm_0_w = get_tensor(string_format(TN_MVLM_PROJ_MLP, 0, "weight"));
                    model.mm_0_b = get_tensor(string_format(TN_MVLM_PROJ_MLP, 0, "bias"));
                    model.mm_1_w = get_tensor(string_format(TN_MVLM_PROJ_MLP, 1, "weight"));
                    model.mm_1_b = get_tensor(string_format(TN_MVLM_PROJ_MLP, 1, "bias"));
                    model.mm_3_w = get_tensor(string_format(TN_MVLM_PROJ_MLP, 3, "weight"));
                    model.mm_3_b = get_tensor(string_format(TN_MVLM_PROJ_MLP, 3, "bias"));
                } break;
            case PROJECTOR_TYPE_GLMA:
                {
                    model.conv1d_1_w = get_tensor(string_format(TN_CONV1D, 1, "weight"));
                    model.conv1d_1_b = get_tensor(string_format(TN_CONV1D, 1, "bias"));
                    model.conv1d_2_w = get_tensor(string_format(TN_CONV1D, 2, "weight"));
                    model.conv1d_2_b = get_tensor(string_format(TN_CONV1D, 2, "bias"));
                    model.mm_1_w = get_tensor(string_format(TN_MM_AUDIO_MLP, 1, "weight"));
                    model.mm_1_b = get_tensor(string_format(TN_MM_AUDIO_MLP, 1, "bias"));
                    model.mm_2_w = get_tensor(string_format(TN_MM_AUDIO_MLP, 2, "weight"));
                    model.mm_2_b = get_tensor(string_format(TN_MM_AUDIO_MLP, 2, "bias"));
                    model.mm_norm_pre_w = get_tensor(string_format(TN_MM_NORM_PRE, "weight"));
                    model.mm_norm_pre_b = get_tensor(string_format(TN_MM_NORM_PRE, "bias"));
                    model.mm_boi = get_tensor(string_format(TN_TOK_BOI));
                    model.mm_eoi = get_tensor(string_format(TN_TOK_EOI));
                } break;
            case PROJECTOR_TYPE_LLAMA4:
                {
                    model.mm_model_proj    = get_tensor(TN_MM_PROJECTOR);
                    model.mm_model_mlp_1_w = get_tensor(string_format(TN_MVLM_PROJ_MLP, 1, "weight"));
                    model.mm_model_mlp_2_w = get_tensor(string_format(TN_MVLM_PROJ_MLP, 2, "weight"));
                } break;
            case PROJECTOR_TYPE_COGVLM:
                {
                    model.mm_model_proj     = get_tensor(TN_MM_PROJECTOR);
                    model.mm_post_fc_norm_w = get_tensor(string_format(TN_MM_POST_FC_NORM, "weight"));
                    model.mm_post_fc_norm_b = get_tensor(string_format(TN_MM_POST_FC_NORM, "bias"));
                    model.mm_h_to_4h_w      = get_tensor(string_format(TN_MM_H_TO_4H,      "weight"));
                    model.mm_gate_w         = get_tensor(string_format(TN_MM_GATE,         "weight"));
                    model.mm_4h_to_h_w      = get_tensor(string_format(TN_MM_4H_TO_H,      "weight"));
                    model.mm_boi            = get_tensor(TN_TOK_BOI);
                    model.mm_eoi            = get_tensor(TN_TOK_EOI);
                } break;
            case PROJECTOR_TYPE_JANUS_PRO:
                {
                    model.mm_0_w = get_tensor(string_format(TN_LLAVA_PROJ, 0, "weight"));
                    model.mm_0_b = get_tensor(string_format(TN_LLAVA_PROJ, 0, "bias"));
                    model.mm_1_w = get_tensor(string_format(TN_LLAVA_PROJ, 1, "weight"));
                    model.mm_1_b = get_tensor(string_format(TN_LLAVA_PROJ, 1, "bias"));
                } break;
            case PROJECTOR_TYPE_LFM2A:
                {
                    for (int i : {0, 2, 3, 5, 6}) {
                        model.pre_encode_conv_X_w[i] = get_tensor(string_format(TN_CONV1D, i, "weight"));
                        model.pre_encode_conv_X_b[i] = get_tensor(string_format(TN_CONV1D, i, "bias"));
                    }
                    model.pre_encode_out_w    = get_tensor(string_format(TN_PRE_ENCODE_OUT, "weight"));
                    model.pre_encode_out_b    = get_tensor(string_format(TN_PRE_ENCODE_OUT, "bias"));

                    model.mm_0_w = get_tensor(string_format(TN_MM_AUDIO_MLP, 0, "weight"));
                    model.mm_0_b = get_tensor(string_format(TN_MM_AUDIO_MLP, 0, "bias"));
                    model.mm_1_w = get_tensor(string_format(TN_MM_AUDIO_MLP, 1, "weight"));
                    model.mm_1_b = get_tensor(string_format(TN_MM_AUDIO_MLP, 1, "bias"));
                    model.mm_3_w = get_tensor(string_format(TN_MM_AUDIO_MLP, 3, "weight"));
                    model.mm_3_b = get_tensor(string_format(TN_MM_AUDIO_MLP, 3, "bias"));

                    for (int il = 0; il < hparams.n_layer; ++il) {
                        auto & layer = model.layers[il];

                        layer.ff_norm_w   = get_tensor(string_format(TN_FFN_NORM,   prefix, il, "weight"));
                        layer.ff_norm_b   = get_tensor(string_format(TN_FFN_NORM,   prefix, il, "bias"));
                        layer.ff_norm_1_w = get_tensor(string_format(TN_FFN_NORM_1, prefix, il, "weight"));
                        layer.ff_norm_1_b = get_tensor(string_format(TN_FFN_NORM_1, prefix, il, "bias"));
                        layer.ff_up_1_w   = get_tensor(string_format(TN_FFN_UP_1,   prefix, il, "weight"));
                        layer.ff_up_1_b   = get_tensor(string_format(TN_FFN_UP_1,   prefix, il, "bias"));
                        layer.ff_down_1_w = get_tensor(string_format(TN_FFN_DOWN_1, prefix, il, "weight"));
                        layer.ff_down_1_b = get_tensor(string_format(TN_FFN_DOWN_1, prefix, il, "bias"));

                        layer.pos_bias_u = get_tensor(string_format(TN_POS_BIAS_U, prefix, il));
                        layer.pos_bias_v = get_tensor(string_format(TN_POS_BIAS_V, prefix, il));

                        layer.norm_conv_w = get_tensor(string_format(TN_NORM_CONV, prefix, il, "weight"));
                        layer.norm_conv_b = get_tensor(string_format(TN_NORM_CONV, prefix, il, "bias"));

                        layer.linear_pos_w = get_tensor(string_format(TN_LINEAR_POS, prefix, il, "weight"));

                        layer.conv_norm_w  = get_tensor(string_format(TN_CONV_NORM, prefix, il, "weight"));
                        layer.conv_norm_b  = get_tensor(string_format(TN_CONV_NORM, prefix, il, "bias"));
                        layer.conv_dw_w    = get_tensor(string_format(TN_CONV_DW,   prefix, il, "weight"));
                        layer.conv_dw_b    = get_tensor(string_format(TN_CONV_DW,   prefix, il, "bias"));
                        layer.conv_pw1_w   = get_tensor(string_format(TN_CONV_PW1,  prefix, il, "weight"));
                        layer.conv_pw1_b   = get_tensor(string_format(TN_CONV_PW1,  prefix, il, "bias"));
                        layer.conv_pw2_w   = get_tensor(string_format(TN_CONV_PW2,  prefix, il, "weight"));
                        layer.conv_pw2_b   = get_tensor(string_format(TN_CONV_PW2,  prefix, il, "bias"));
                    }
                } break;
            case PROJECTOR_TYPE_DEEPSEEK_OCR2:
                {
                    // === SAM ViT-B tensors (prefix: v.) ===
                    // Patch embeddings (TN_PATCH_EMBD) already loaded above.
                    // Position embeddings: GGUF tensor is "v.position_embd" (no .weight suffix),
                    // but TN_POS_EMBD tries "v.position_embd.weight" which fails silently.
                    if (!model.position_embeddings) {
                        model.position_embeddings = get_tensor("v.position_embd", false);
                    }

                    // Neck (Conv2d chain: 768->256->256)
                    // GGUF names: v.neck.conv1/ln1/conv2/ln2 (from constants.py V_NECK_*)
                    model.sam_neck_conv1_w = get_tensor("v.neck.conv1.weight");
                    model.sam_neck_ln1_w   = get_tensor("v.neck.ln1.weight");
                    model.sam_neck_ln1_b   = get_tensor("v.neck.ln1.bias");
                    model.sam_neck_conv2_w = get_tensor("v.neck.conv2.weight");
                    model.sam_neck_ln2_w   = get_tensor("v.neck.ln2.weight");
                    model.sam_neck_ln2_b   = get_tensor("v.neck.ln2.bias");

                    // Additional convs (256->512->896) — manual-mapped names
                    model.sam_net_2_w = get_tensor("v.net_2.weight");
                    model.sam_net_3_w = get_tensor("v.net_3.weight");

                    // SAM blocks (12 blocks with fused QKV + rel_pos)
                    // GGUF names: v.blk.{i}.* (standardized from v.blocks.{i}.*)
                    {
                        const int n_sam_blocks = 12;
                        model.sam_layers.resize(n_sam_blocks);
                        for (int il = 0; il < n_sam_blocks; ++il) {
                            auto & layer = model.sam_layers[il];
                            // Fused QKV attention
                            layer.qkv_w = get_tensor(string_format(TN_ATTN_QKV,    "v", il, "weight"));
                            layer.qkv_b = get_tensor(string_format(TN_ATTN_QKV,    "v", il, "bias"));
                            layer.o_w   = get_tensor(string_format(TN_ATTN_OUTPUT,  "v", il, "weight"));
                            layer.o_b   = get_tensor(string_format(TN_ATTN_OUTPUT,  "v", il, "bias"));
                            // Relative position biases (repurpose k_norm/q_norm fields)
                            layer.k_norm = get_tensor(string_format("v.blk.%d.rel_pos_h", il));
                            layer.q_norm = get_tensor(string_format("v.blk.%d.rel_pos_w", il));
                            // Layer norms
                            layer.ln_1_w = get_tensor(string_format(TN_LN_1, "v", il, "weight"));
                            layer.ln_1_b = get_tensor(string_format(TN_LN_1, "v", il, "bias"));
                            layer.ln_2_w = get_tensor(string_format(TN_LN_2, "v", il, "weight"));
                            layer.ln_2_b = get_tensor(string_format(TN_LN_2, "v", il, "bias"));
                            // MLP (SAM lin1/lin2 mapped to ffn_up/ffn_down in GGUF)
                            layer.ff_up_w   = get_tensor(string_format(TN_FFN_UP,   "v", il, "weight"));
                            layer.ff_up_b   = get_tensor(string_format(TN_FFN_UP,   "v", il, "bias"));
                            layer.ff_down_w = get_tensor(string_format(TN_FFN_DOWN, "v", il, "weight"));
                            layer.ff_down_b = get_tensor(string_format(TN_FFN_DOWN, "v", il, "bias"));
                        }
                    }

                    // Load SAM global attention indexes from GGUF
                    {
                        std::vector<int> sam_global_vec;
                        get_arr_int("clip.vision.sam_global_attn_indexes", sam_global_vec, false);
                        model.sam_global_attn_indexes.insert(sam_global_vec.begin(), sam_global_vec.end());
                    }

                    // === Qwen2-0.5B DeepEncoder tensors (prefix: v2.) ===
                    // Manual-mapped names (no standard GGUF type)
                    model.v2_output_norm_w = get_tensor("v2.output_norm.weight");
                    model.v2_query_768_w   = get_tensor("v2.query_768.weight", false);
                    model.v2_query_1024_w  = get_tensor("v2.query_1024.weight", false);

                    // GGUF names: v2.blk.{i}.* (standardized from v2.layers.{i}.*)
                    {
                        const int n_v2_layers = 24;
                        model.v2_layers.resize(n_v2_layers);
                        for (int il = 0; il < n_v2_layers; ++il) {
                            auto & layer = model.v2_layers[il];
                            // Self-attention (separate Q/K/V/O projections)
                            layer.q_w = get_tensor(string_format(TN_ATTN_Q,      "v2", il, "weight"));
                            layer.q_b = get_tensor(string_format(TN_ATTN_Q,      "v2", il, "bias"));
                            layer.k_w = get_tensor(string_format(TN_ATTN_K,      "v2", il, "weight"));
                            layer.k_b = get_tensor(string_format(TN_ATTN_K,      "v2", il, "bias"));
                            layer.v_w = get_tensor(string_format(TN_ATTN_V,      "v2", il, "weight"));
                            layer.v_b = get_tensor(string_format(TN_ATTN_V,      "v2", il, "bias"));
                            layer.o_w = get_tensor(string_format(TN_ATTN_OUTPUT, "v2", il, "weight"));
                            layer.o_b = get_tensor(string_format(TN_ATTN_OUTPUT, "v2", il, "bias"), false);
                            // Layer norms (RMSNorm - weight only, no bias)
                            layer.ln_1_w = get_tensor(string_format(TN_LN_1, "v2", il, "weight"));
                            layer.ln_2_w = get_tensor(string_format(TN_LN_2, "v2", il, "weight"));
                            // SiLU gated MLP
                            layer.ff_gate_w = get_tensor(string_format(TN_FFN_GATE, "v2", il, "weight"));
                            layer.ff_up_w   = get_tensor(string_format(TN_FFN_UP,   "v2", il, "weight"));
                            layer.ff_down_w = get_tensor(string_format(TN_FFN_DOWN, "v2", il, "weight"));
                        }
                    }

                    // === Projector (prefix: mm.) ===
                    // GGUF name: mm.model.fc (from V_MMPROJ_FC mapping)
                    model.mm_0_w = get_tensor("mm.model.fc.weight");
                    model.mm_0_b = get_tensor("mm.model.fc.bias");

                    // === View separator (manual-mapped name) ===
                    model.view_separator = get_tensor("v.view_separator");
                } break;
            default:
                GGML_ASSERT(false && "unknown projector type");
        }

        // load data
        {
            std::vector<uint8_t> read_buf;

            auto fin = std::ifstream(fname, std::ios::binary);
            if (!fin) {
                throw std::runtime_error(string_format("%s: failed to open %s\n", __func__, fname.c_str()));
            }

            // alloc memory and offload data
            ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(ctx_clip.backend);
            ctx_clip.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_clip.ctx_data.get(), buft));
            ggml_backend_buffer_set_usage(ctx_clip.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            for (auto & t : tensors_to_load) {
                ggml_tensor * cur = ggml_get_tensor(ctx_clip.ctx_data.get(), t->name);
                const size_t offset = tensor_offset[t->name];
                fin.seekg(offset, std::ios::beg);
                if (!fin) {
                    throw std::runtime_error(string_format("%s: failed to seek for tensor %s\n", __func__, t->name));
                }
                size_t num_bytes = ggml_nbytes(cur);
                if (ggml_backend_buft_is_host(buft)) {
                    // for the CPU and Metal backend, we can read directly into the tensor
                    fin.read(reinterpret_cast<char *>(cur->data), num_bytes);
                } else {
                    // read into a temporary buffer first, then copy to device memory
                    read_buf.resize(num_bytes);
                    fin.read(reinterpret_cast<char *>(read_buf.data()), num_bytes);
                    ggml_backend_tensor_set(cur, read_buf.data(), 0, num_bytes);
                }
            }
            fin.close();

            LOG_DBG("%s: loaded %zu tensors from %s\n", __func__, tensors_to_load.size(), fname.c_str());
        }
    }

    struct support_info_op {
        ggml_tensor * op;

        // true if the op runs on the accelerated ctx_clip.backend
        bool is_accel = true;
    };

    struct support_info_graph {
        // whether the clip_ctx.backend supports flash attention
        bool fattn = true;
        ggml_tensor * fattn_op = nullptr; // for debugging

        std::vector<support_info_op> ops;
    };

    static void warmup(clip_ctx & ctx_clip) {
        // create a fake batch
        const auto & hparams = ctx_clip.model.hparams;
        clip_image_f32_batch batch;
        clip_image_f32_ptr img(clip_image_f32_init());
        if (ctx_clip.model.modality == CLIP_MODALITY_VISION) {
            img->nx = hparams.warmup_image_size;
            img->ny = hparams.warmup_image_size;
            LOG_INF("%s: warmup with image size = %d x %d\n", __func__, img->nx, img->ny);
        } else {
            img->nx = hparams.warmup_audio_size;
            img->ny = hparams.n_mel_bins;
            LOG_INF("%s: warmup with audio size = %d\n", __func__, img->nx);
        }
        batch.entries.push_back(std::move(img));
        warmup(ctx_clip, batch);
    }

    static void warmup(clip_ctx & ctx_clip, const clip_image_f32_batch & batch) {
        support_info_graph info;

        if (ctx_clip.flash_attn_type == CLIP_FLASH_ATTN_TYPE_AUTO) {
            // try to enable flash attention to see if it's supported
            ctx_clip.flash_attn_type = CLIP_FLASH_ATTN_TYPE_ENABLED;
            info = alloc_compute_meta(ctx_clip, batch);
            if (!info.fattn && info.fattn_op) {
                auto op = info.fattn_op;
                LOG_WRN("%s: *****************************************************************\n", __func__);
                LOG_WRN("%s: WARNING: flash attention not supported by %s, memory usage will increase\n", __func__, ggml_backend_name(ctx_clip.backend));
                LOG_WRN("%s: op params: \n", __func__);
                static auto print_shape = [](const char * fn, const char * name, ggml_tensor * t) {
                    LOG_WRN("%s:   %s: type = %s, ne = [%d %d %d %d], nb = [%d %d %d %d]\n", fn,
                            name, ggml_type_name(t->type),
                            t->ne[0], t->ne[1], t->ne[2], t->ne[3],
                            t->nb[0], t->nb[1], t->nb[2], t->nb[3]);
                };
                print_shape(__func__, " dst", op);
                print_shape(__func__, "src0", op->src[0]);
                print_shape(__func__, "src1", op->src[1]);
                print_shape(__func__, "src2", op->src[2]);
                LOG_WRN("%s: please report this on github as an issue\n", __func__);
                LOG_WRN("%s: *****************************************************************\n", __func__);
                ctx_clip.flash_attn_type = CLIP_FLASH_ATTN_TYPE_DISABLED;
                alloc_compute_meta(ctx_clip, batch);
            }
        } else {
            info = alloc_compute_meta(ctx_clip, batch);
            if (!info.fattn && ctx_clip.flash_attn_type == CLIP_FLASH_ATTN_TYPE_ENABLED) {
                LOG_WRN("%s: flash attention is not supported by the current backend; falling back to CPU (performance will be degraded)\n", __func__);
            }
        }

        ctx_clip.is_allocated = true; // mark buffers as allocated

        LOG_INF("%s: flash attention is %s\n", __func__,
            (ctx_clip.flash_attn_type == CLIP_FLASH_ATTN_TYPE_ENABLED) ? "enabled" : "disabled");

        // print ops that are not supported by the GPU backend (if there is one)
        if (ctx_clip.backend && ctx_clip.backend != ctx_clip.backend_cpu) {
            std::vector<support_info_op> unsupported_ops;
            for (const auto & op : info.ops) {
                if (!op.is_accel) {
                    unsupported_ops.push_back(op);
                }
            }
            if (!unsupported_ops.empty()) {
                LOG_WRN("%s: *****************************************************************\n", __func__);
                LOG_WRN("%s: WARNING: the CLIP graph uses unsupported operators by the backend\n", __func__);
                LOG_WRN("%s:          the performance will be suboptimal                      \n", __func__);
                LOG_WRN("%s:          list of unsupported ops (backend=%s):\n", __func__, ggml_backend_name(ctx_clip.backend));
                for (const auto & op : unsupported_ops) {
                    LOG_WRN("%s: %16s: type = %s, ne = [%d %d %d %d]\n", __func__,
                            ggml_op_name(op.op->op),
                            ggml_type_name(op.op->type),
                            op.op->ne[0], op.op->ne[1], op.op->ne[2], op.op->ne[3]);
                }
                LOG_WRN("%s: flash attention is %s\n", __func__,
                    (ctx_clip.flash_attn_type == CLIP_FLASH_ATTN_TYPE_ENABLED) ? "enabled" : "disabled");
                LOG_WRN("%s: please report this on github as an issue\n", __func__);
                LOG_WRN("%s: ref: https://github.com/ggml-org/llama.cpp/pull/16837#issuecomment-3461676118\n", __func__);
                LOG_WRN("%s: *****************************************************************\n", __func__);
            }
        }
    }

    static support_info_graph alloc_compute_meta(clip_ctx & ctx_clip, const clip_image_f32_batch & batch) {
        ctx_clip.buf_compute_meta.resize(ctx_clip.max_nodes * ggml_tensor_overhead() + ggml_graph_overhead());

        ggml_cgraph * gf = clip_image_build_graph(&ctx_clip, batch);
        ggml_backend_sched_reserve(ctx_clip.sched.get(), gf);

        for (size_t i = 0; i < ctx_clip.backend_ptrs.size(); ++i) {
            ggml_backend_t backend = ctx_clip.backend_ptrs[i];
            ggml_backend_buffer_type_t buft = ctx_clip.backend_buft[i];
            size_t size = ggml_backend_sched_get_buffer_size(ctx_clip.sched.get(), backend);
            if (size > 1) {
                LOG_INF("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                        ggml_backend_buft_name(buft),
                        size / 1024.0 / 1024.0);
            }
        }

        const int n_splits = ggml_backend_sched_get_n_splits(ctx_clip.sched.get());
        const int n_nodes  = ggml_graph_n_nodes(gf);

        LOG_INF("%s: graph splits = %d, nodes = %d\n", __func__,  n_splits, n_nodes);

        support_info_graph res {
            /*.fattn    = */ true,
            /*.fattn_op = */ nullptr,
            /*.ops      = */ {},
        };

        // check op support
        for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
            ggml_tensor * node = ggml_graph_node(gf, i);
            res.ops.push_back({node, true});
            if (!ggml_backend_supports_op(ctx_clip.backend, node)) {
                res.ops.back().is_accel = false;
                if (node->op == GGML_OP_FLASH_ATTN_EXT) {
                    res.fattn    = false;
                    res.fattn_op = node;
                }
            }
        }

        return res;
    }

    void get_bool(const std::string & key, bool & output, bool required = true) const {
        const int i = gguf_find_key(ctx_gguf.get(), key.c_str());
        if (i < 0) {
            if (required) {
                throw std::runtime_error("Key not found: " + key);
            }
            return;
        }
        output = gguf_get_val_bool(ctx_gguf.get(), i);
    }

    void get_i32(const std::string & key, int & output, bool required = true) const {
        const int i = gguf_find_key(ctx_gguf.get(), key.c_str());
        if (i < 0) {
            if (required) {
                throw std::runtime_error("Key not found: " + key);
            }
            return;
        }
        output = gguf_get_val_i32(ctx_gguf.get(), i);
    }

    void get_u32(const std::string & key, int & output, bool required = true) const {
        const int i = gguf_find_key(ctx_gguf.get(), key.c_str());
        if (i < 0) {
            if (required) {
                throw std::runtime_error("Key not found: " + key);
            }
            return;
        }
        output = gguf_get_val_u32(ctx_gguf.get(), i);
    }

    void get_f32(const std::string & key, float & output, bool required = true) const {
        const int i = gguf_find_key(ctx_gguf.get(), key.c_str());
        if (i < 0) {
            if (required) {
                throw std::runtime_error("Key not found: " + key);
            }
            return;
        }
        output = gguf_get_val_f32(ctx_gguf.get(), i);
    }

    void get_string(const std::string & key, std::string & output, bool required = true) const {
        const int i = gguf_find_key(ctx_gguf.get(), key.c_str());
        if (i < 0) {
            if (required) {
                throw std::runtime_error("Key not found: " + key);
            }
            return;
        }
        output = std::string(gguf_get_val_str(ctx_gguf.get(), i));
    }

    void get_arr_int(const std::string & key, std::vector<int> & output, bool required = true) const {
        const int i = gguf_find_key(ctx_gguf.get(), key.c_str());
        if (i < 0) {
            if (required) {
                throw std::runtime_error("Key not found: " + key);
            }
            return;
        }
        int n = gguf_get_arr_n(ctx_gguf.get(), i);
        output.resize(n);
        const int32_t * values = (const int32_t *)gguf_get_arr_data(ctx_gguf.get(), i);
        for (int i = 0; i < n; ++i) {
            output[i] = values[i];
        }
    }

    static void set_llava_uhd_res_candidates(clip_model & model, const int max_patches_per_side) {
        auto & hparams = model.hparams;
        for (int x = 1; x <= max_patches_per_side; x++) {
            for (int y = 1; y <= max_patches_per_side; y++) {
                if (x == 1 && y == 1) {
                    continue; // skip the first point
                }
                hparams.image_res_candidates.push_back(clip_image_size{
                    x*hparams.image_size,
                    y*hparams.image_size,
                });
            }
        }
    }
};

struct clip_init_result clip_init(const char * fname, struct clip_context_params ctx_params) {
    clip_ctx * ctx_vision = nullptr;
    clip_ctx * ctx_audio = nullptr;

    try {
        clip_model_loader loader(fname);
        bool skip_audio = false;

        if (loader.has_vision) {
            ctx_vision = new clip_ctx(ctx_params);
            loader.load_hparams(ctx_vision->model, CLIP_MODALITY_VISION);
            loader.load_tensors(*ctx_vision);
            if (ctx_params.warmup) {
                loader.warmup(*ctx_vision);
            }

            // TODO: we don't support audio for Gemma 3N, but GGUF contains audio tensors
            // we can remove this check when we implement audio support for Gemma 3N
            skip_audio = ctx_vision->model.proj_type == PROJECTOR_TYPE_GEMMA3NV;

            // clip_debug_encode(ctx_vision, 24*14, 24*14, 0.5f);
        }

        if (loader.has_audio && !skip_audio) {
            ctx_audio = new clip_ctx(ctx_params);
            loader.load_hparams(ctx_audio->model, CLIP_MODALITY_AUDIO);
            loader.load_tensors(*ctx_audio);
            if (ctx_params.warmup) {
                loader.warmup(*ctx_audio);
            }
        }

    } catch (const std::exception & e) {
        LOG_ERR("%s: failed to load model '%s': %s\n", __func__, fname, e.what());

        delete ctx_vision;
        delete ctx_audio;

        return {nullptr, nullptr};
    }

    return {ctx_vision, ctx_audio};
}

struct clip_image_size * clip_image_size_init() {
    struct clip_image_size * load_image_size = new struct clip_image_size();
    load_image_size->width = 448;
    load_image_size->height = 448;
    return load_image_size;
}

struct clip_image_u8 * clip_image_u8_init() {
    return new clip_image_u8();
}

struct clip_image_f32 * clip_image_f32_init() {
    return new clip_image_f32();
}

struct clip_image_f32_batch * clip_image_f32_batch_init() {
    return new clip_image_f32_batch();
}

unsigned char * clip_image_u8_get_data(struct clip_image_u8 * img, uint32_t * nx, uint32_t * ny) {
    if (nx) *nx = img->nx;
    if (ny) *ny = img->ny;
    return img->buf.data();
}

void clip_image_size_free(struct clip_image_size * load_image_size) {
    if (load_image_size == nullptr) {
        return;
    }
    delete load_image_size;
}
void clip_image_u8_free(struct clip_image_u8  * img) { delete img; }
void clip_image_f32_free(struct clip_image_f32 * img) { delete img; }
void clip_image_u8_batch_free(struct clip_image_u8_batch * batch) { delete batch; }
void clip_image_f32_batch_free(struct clip_image_f32_batch * batch) { delete batch; }

size_t clip_image_f32_batch_n_images(const struct clip_image_f32_batch * batch) {
    return batch->entries.size();
}

size_t clip_image_f32_batch_nx(const struct clip_image_f32_batch * batch, int idx) {
    if (idx < 0 || idx >= (int)batch->entries.size()) {
        LOG_ERR("%s: invalid index %d\n", __func__, idx);
        return 0;
    }
    return batch->entries[idx]->nx;
}

size_t clip_image_f32_batch_ny(const struct clip_image_f32_batch * batch, int idx) {
    if (idx < 0 || idx >= (int)batch->entries.size()) {
        LOG_ERR("%s: invalid index %d\n", __func__, idx);
        return 0;
    }
    return batch->entries[idx]->ny;
}

clip_image_f32 * clip_image_f32_get_img(const struct clip_image_f32_batch * batch, int idx) {
    if (idx < 0 || idx >= (int)batch->entries.size()) {
        LOG_ERR("%s: invalid index %d\n", __func__, idx);
        return nullptr;
    }
    return batch->entries[idx].get();
}

void clip_build_img_from_pixels(const unsigned char * rgb_pixels, int nx, int ny, clip_image_u8 * img) {
    img->nx = nx;
    img->ny = ny;
    img->buf.resize(3 * nx * ny);
    memcpy(img->buf.data(), rgb_pixels, img->buf.size());
}

// Normalize image to float32 - careful with pytorch .to(model.device, dtype=torch.float16) - this sometimes reduces precision (32>16>32), sometimes not
static void normalize_image_u8_to_f32(const clip_image_u8 & src, clip_image_f32 & dst, const float mean[3], const float std[3]) {
    dst.nx = src.nx;
    dst.ny = src.ny;
    dst.buf.resize(src.buf.size());

    // TODO @ngxson : seems like this could be done more efficiently on cgraph
    for (size_t i = 0; i < src.buf.size(); ++i) {
        int c = i % 3; // rgb
        dst.buf[i] = (static_cast<float>(src.buf[i]) / 255.0f - mean[c]) / std[c];
    }
}

// set of tools to manupulate images
// in the future, we can have HW acceleration by allowing this struct to access 3rd party lib like imagick or opencv
struct img_tool {
    enum resize_algo {
        RESIZE_ALGO_BILINEAR,
        RESIZE_ALGO_BICUBIC,
        RESIZE_ALGO_BICUBIC_PIL, // Pillow / torchvision antialiased bicubic (the HF Qwen2VL image processors)
        // RESIZE_ALGO_LANCZOS, // TODO
    };

    static void resize(
            const clip_image_u8 & src,
            clip_image_u8 & dst,
            const clip_image_size & target_resolution,
            resize_algo algo,
            bool add_padding = true, // TODO: define the behavior for add_padding = false
            std::array<uint8_t, 3> pad_color = {0, 0, 0}) {
        dst.nx = target_resolution.width;
        dst.ny = target_resolution.height;
        dst.buf.resize(3 * dst.nx * dst.ny);

        if (dst.nx == src.nx && dst.ny == src.ny) {
            // no resize needed, simple copy
            dst.buf = src.buf;
            return;
        }

        if (!add_padding) {
            // direct resize
            switch (algo) {
                case RESIZE_ALGO_BILINEAR:
                    resize_bilinear(src, dst, target_resolution.width, target_resolution.height);
                    break;
                case RESIZE_ALGO_BICUBIC:
                    resize_bicubic(src, dst, target_resolution.width, target_resolution.height);
                    break;
                case RESIZE_ALGO_BICUBIC_PIL:
                    resize_bicubic_pil(src, dst, target_resolution.width, target_resolution.height);
                    break;
                default:
                    throw std::runtime_error("Unsupported resize algorithm");
            }
        } else {
            // resize with padding
            clip_image_u8 resized_image;
            float scale_w = static_cast<float>(target_resolution.width) / src.nx;
            float scale_h = static_cast<float>(target_resolution.height) / src.ny;
            float scale = std::min(scale_w, scale_h);
            int new_width  = std::min(static_cast<int>(std::ceil(src.nx * scale)), target_resolution.width);
            int new_height = std::min(static_cast<int>(std::ceil(src.ny * scale)), target_resolution.height);

            switch (algo) {
                case RESIZE_ALGO_BILINEAR:
                    resize_bilinear(src, resized_image, new_width, new_height);
                    break;
                case RESIZE_ALGO_BICUBIC:
                    resize_bicubic(src, resized_image, new_width, new_height);
                    break;
                default:
                    throw std::runtime_error("Unsupported resize algorithm");
            }

            // fill dst with pad_color
            fill(dst, pad_color);

            int offset_x = (target_resolution.width  - new_width)  / 2;
            int offset_y = (target_resolution.height - new_height) / 2;

            composite(dst, resized_image, offset_x, offset_y);
        }
    }

    static void crop(const clip_image_u8 & image, clip_image_u8 & dst, int x, int y, int w, int h) {
        dst.nx = w;
        dst.ny = h;
        dst.buf.resize(3 * w * h);

        for (int i = 0; i < h; ++i) {
            for (int j = 0; j < w; ++j) {
                int src_idx = 3 * ((y + i)*image.nx + (x + j));
                int dst_idx = 3 * (i*w + j);
                dst.buf[dst_idx]     = image.buf[src_idx];
                dst.buf[dst_idx + 1] = image.buf[src_idx + 1];
                dst.buf[dst_idx + 2] = image.buf[src_idx + 2];
            }
        }
    }

    // calculate the size of the **resized** image, while preserving the aspect ratio
    // the calculated size will be aligned to the nearest multiple of align_size
    // if H or W size is larger than longest_edge, it will be resized to longest_edge
    static clip_image_size calc_size_preserved_ratio(const clip_image_size & inp_size, const int align_size, const int longest_edge) {
        GGML_ASSERT(align_size > 0);
        if (inp_size.width <= 0 || inp_size.height <= 0 || longest_edge <= 0) {
            return {0, 0};
        }

        float scale = std::min(static_cast<float>(longest_edge) / inp_size.width,
                               static_cast<float>(longest_edge) / inp_size.height);

        float target_width_f  = static_cast<float>(inp_size.width)  * scale;
        float target_height_f = static_cast<float>(inp_size.height) * scale;

        auto ceil_by_factor = [f = align_size](float x) { return static_cast<int>(std::ceil(x / static_cast<float>(f))) * f; };
        int aligned_width  = ceil_by_factor(target_width_f);
        int aligned_height = ceil_by_factor(target_height_f);

        return {aligned_width, aligned_height};
    }

    // calculate the size of the **resized** image, while preserving the aspect ratio
    // the calculated size will have min_pixels <= W*H <= max_pixels
    // this is referred as "smart_resize" in transformers code
    static clip_image_size calc_size_preserved_ratio(const clip_image_size & inp_size, const int align_size, const int min_pixels, const int max_pixels) {
        GGML_ASSERT(align_size > 0);
        const int width  = inp_size.width;
        const int height = inp_size.height;

        auto round_by_factor = [f = align_size](float x) { return static_cast<int>(std::round(x / static_cast<float>(f))) * f; };
        auto ceil_by_factor  = [f = align_size](float x) { return static_cast<int>(std::ceil(x / static_cast<float>(f))) * f; };
        auto floor_by_factor = [f = align_size](float x) { return static_cast<int>(std::floor(x / static_cast<float>(f))) * f; };

        // always align up first
        int h_bar = std::max(align_size, round_by_factor(height));
        int w_bar = std::max(align_size, round_by_factor(width));

        if (h_bar * w_bar > max_pixels) {
            const auto beta = std::sqrt(static_cast<float>(height * width) / max_pixels);
            h_bar = std::max(align_size, floor_by_factor(height / beta));
            w_bar = std::max(align_size, floor_by_factor(width  / beta));
        } else if (h_bar * w_bar < min_pixels) {
            const auto beta = std::sqrt(static_cast<float>(min_pixels) / (height * width));
            h_bar = ceil_by_factor(height * beta);
            w_bar = ceil_by_factor(width * beta);
        }

        return {w_bar, h_bar};
    }

    // draw src image into dst image at offset (offset_x, offset_y)
    static void composite(clip_image_u8 & dst, const clip_image_u8 & src, int offset_x, int offset_y) {
        for (int y = 0; y < src.ny; ++y) {
            for (int x = 0; x < src.nx; ++x) {
                int dx = x + offset_x;
                int dy = y + offset_y;
                // skip pixels that would be out of bounds in the destination
                if (dx < 0 || dy < 0 || dx >= dst.nx || dy >= dst.ny) {
                    continue;
                }
                size_t dst_idx = 3 * (static_cast<size_t>(dy) * dst.nx + static_cast<size_t>(dx));
                size_t src_idx = 3 * (static_cast<size_t>(y) * src.nx + static_cast<size_t>(x));
                dst.buf[dst_idx + 0] = src.buf[src_idx + 0];
                dst.buf[dst_idx + 1] = src.buf[src_idx + 1];
                dst.buf[dst_idx + 2] = src.buf[src_idx + 2];
            }
        }
    }

    // fill the image with a solid color
    static void fill(clip_image_u8 & img, const std::array<uint8_t, 3> & color) {
        for (size_t i = 0; i < img.buf.size(); i += 3) {
            img.buf[i]     = color[0];
            img.buf[i + 1] = color[1];
            img.buf[i + 2] = color[2];
        }
    }

private:
    // Pillow's ImagingResample with the BICUBIC filter (a = -0.5), antialiased, in its 8-bit path: the support grows with the downscale factor, the weights
    // are normalised per output pixel and held as 22-bit fixed point, the horizontal pass runs first and is rounded to 8 bits. torchvision's antialiased
    // bicubic on uint8 tensors is this filter (the Qwen2VLImageProcessorFast of the Qwen4 checkpoint).
    static void resize_bicubic_pil(const clip_image_u8 & src, clip_image_u8 & dst, int target_width, int target_height) {
        static constexpr int PRECISION_BITS = 32 - 8 - 2;
        struct taps { std::vector<int> xmin, n; std::vector<int32_t> w; int stride; };
        auto precompute = [](int in_size, int out_size) {
            taps t;
            const double scale       = (double) in_size / out_size;
            const double filterscale = std::max(scale, 1.0);
            const double support     = 2.0 * filterscale;
            t.stride = (int) std::ceil(support) * 2 + 1;
            t.xmin.resize(out_size);
            t.n.resize(out_size);
            t.w.assign((size_t) out_size * t.stride, 0);
            auto cubic = [](double x) {
                const double a = -0.5;
                x = std::fabs(x);
                if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
                if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
                return 0.0;
            };
            for (int i = 0; i < out_size; ++i) {
                const double center = (i + 0.5) * scale;
                const int lo = std::max((int) (center - support + 0.5), 0);
                const int hi = std::min((int) (center + support + 0.5), in_size);
                std::vector<double> w(hi - lo);
                double sum = 0.0;
                for (int k = 0; k < hi - lo; ++k) {
                    w[k] = cubic((k + lo - center + 0.5) / filterscale);
                    sum += w[k];
                }
                t.xmin[i] = lo;
                t.n[i]    = hi - lo;
                for (int k = 0; k < hi - lo; ++k) {
                    const double v = sum != 0.0 ? w[k] / sum : w[k];
                    t.w[(size_t) i * t.stride + k] = (int32_t) (v < 0.0 ? -0.5 + v * (1 << PRECISION_BITS) : 0.5 + v * (1 << PRECISION_BITS));
                }
            }
            return t;
        };
        auto clip8 = [](int64_t v) { return (uint8_t) std::min<int64_t>(255, std::max<int64_t>(0, v >> PRECISION_BITS)); };

        const taps tx = precompute(src.nx, target_width);
        const taps ty = precompute(src.ny, target_height);
        std::vector<uint8_t> tmp((size_t) 3 * target_width * src.ny);
        for (int y = 0; y < src.ny; ++y) {
            for (int x = 0; x < target_width; ++x) {
                for (int c = 0; c < 3; ++c) {
                    int64_t acc = (int64_t) 1 << (PRECISION_BITS - 1);
                    for (int k = 0; k < tx.n[x]; ++k) {
                        acc += (int64_t) tx.w[(size_t) x * tx.stride + k] * src.buf[3 * ((size_t) y * src.nx + tx.xmin[x] + k) + c];
                    }
                    tmp[3 * ((size_t) y * target_width + x) + c] = clip8(acc);
                }
            }
        }
        dst.nx = target_width;
        dst.ny = target_height;
        dst.buf.resize((size_t) 3 * target_width * target_height);
        for (int y = 0; y < target_height; ++y) {
            for (int x = 0; x < target_width; ++x) {
                for (int c = 0; c < 3; ++c) {
                    int64_t acc = (int64_t) 1 << (PRECISION_BITS - 1);
                    for (int k = 0; k < ty.n[y]; ++k) {
                        acc += (int64_t) ty.w[(size_t) y * ty.stride + k] * tmp[3 * ((size_t) (ty.xmin[y] + k) * target_width + x) + c];
                    }
                    dst.buf[3 * ((size_t) y * target_width + x) + c] = clip8(acc);
                }
            }
        }
    }

    // Bilinear resize function
    static void resize_bilinear(const clip_image_u8 & src, clip_image_u8 & dst, int target_width, int target_height) {
        dst.nx = target_width;
        dst.ny = target_height;
        dst.buf.resize(3 * target_width * target_height);

        float x_ratio = static_cast<float>(src.nx - 1) / target_width;
        float y_ratio = static_cast<float>(src.ny - 1) / target_height;

        for (int y = 0; y < target_height; y++) {
            for (int x = 0; x < target_width; x++) {
                float px = x_ratio * x;
                float py = y_ratio * y;
                int x_floor = static_cast<int>(px);
                int y_floor = static_cast<int>(py);
                float x_lerp = px - x_floor;
                float y_lerp = py - y_floor;

                for (int c = 0; c < 3; c++) {
                    float top = lerp(
                        static_cast<float>(src.buf[3 * (y_floor * src.nx + x_floor) + c]),
                        static_cast<float>(src.buf[3 * (y_floor * src.nx + (x_floor + 1)) + c]),
                        x_lerp
                    );
                    float bottom = lerp(
                        static_cast<float>(src.buf[3 * ((y_floor + 1) * src.nx + x_floor) + c]),
                        static_cast<float>(src.buf[3 * ((y_floor + 1) * src.nx + (x_floor + 1)) + c]),
                        x_lerp
                    );
                    dst.buf[3 * (y * target_width + x) + c] = static_cast<uint8_t>(lerp(top, bottom, y_lerp));
                }
            }
        }
    }

    // Bicubic resize function
    // part of image will be cropped if the aspect ratio is different
    static bool resize_bicubic(const clip_image_u8 & img, clip_image_u8 & dst, int target_width, int target_height) {
        const int nx = img.nx;
        const int ny = img.ny;

        dst.nx = target_width;
        dst.ny = target_height;
        dst.buf.resize(3 * target_width * target_height);

        float Cc;
        float C[5] = {};
        float d0, d2, d3, a0, a1, a2, a3;
        int i, j, k, jj;
        int x, y;
        float dx, dy;
        float tx, ty;

        tx = (float)nx / (float)target_width;
        ty = (float)ny / (float)target_height;

        // Bicubic interpolation; adapted from ViT.cpp, inspired from :
        //    -> https://github.com/yglukhov/bicubic-interpolation-image-processing/blob/master/libimage.c#L36
        //    -> https://en.wikipedia.org/wiki/Bicubic_interpolation

        for (i = 0; i < target_height; i++) {
            for (j = 0; j < target_width; j++) {
                x = (int)(tx * j);
                y = (int)(ty * i);

                dx = tx * j - x;
                dy = ty * i - y;

                for (k = 0; k < 3; k++) {
                    for (jj = 0; jj <= 3; jj++) {
                        d0 = img.buf[(clip(y - 1 + jj, 0, ny - 1) * nx + clip(x - 1, 0, nx - 1)) * 3 + k] - img.buf[(clip(y - 1 + jj, 0, ny - 1) * nx + clip(x, 0, nx - 1)) * 3 + k];
                        d2 = img.buf[(clip(y - 1 + jj, 0, ny - 1) * nx + clip(x + 1, 0, nx - 1)) * 3 + k] - img.buf[(clip(y - 1 + jj, 0, ny - 1) * nx + clip(x, 0, nx - 1)) * 3 + k];
                        d3 = img.buf[(clip(y - 1 + jj, 0, ny - 1) * nx + clip(x + 2, 0, nx - 1)) * 3 + k] - img.buf[(clip(y - 1 + jj, 0, ny - 1) * nx + clip(x, 0, nx - 1)) * 3 + k];
                        a0 = img.buf[(clip(y - 1 + jj, 0, ny - 1) * nx + clip(x, 0, nx - 1)) * 3 + k];

                        a1 = -1.0 / 3 * d0 + d2 - 1.0 / 6 * d3;
                        a2 =  1.0 / 2 * d0 +      1.0 / 2 * d2;
                        a3 = -1.0 / 6 * d0 -      1.0 / 2 * d2 + 1.0 / 6 * d3;

                        C[jj] = a0 + a1 * dx + a2 * dx * dx + a3 * dx * dx * dx;

                        d0 = C[0] - C[1];
                        d2 = C[2] - C[1];
                        d3 = C[3] - C[1];
                        a0 = C[1];
                        a1 = -1.0 / 3 * d0 + d2 - 1.0 / 6 * d3;
                        a2 =  1.0 / 2 * d0 +      1.0 / 2 * d2;
                        a3 = -1.0 / 6 * d0 -      1.0 / 2 * d2 + 1.0 / 6 * d3;
                        Cc = a0 + a1 * dy + a2 * dy * dy + a3 * dy * dy * dy;

                        const uint8_t Cc2 = std::min(std::max(std::round(Cc), 0.0f), 255.0f);
                        dst.buf[(i * target_width + j) * 3 + k] = float(Cc2);
                    }
                }
            }
        }

        return true;
    }

    static inline int clip(int x, int lower, int upper) {
        return std::max(lower, std::min(x, upper));
    }

    // Linear interpolation between two points
    static inline float lerp(float s, float e, float t) {
        return s + (e - s) * t;
    }
};

/**
 * implementation of LLaVA-UHD:
 *  - https://arxiv.org/pdf/2403.11703
 *  - https://github.com/thunlp/LLaVA-UHD
 *  - https://github.com/thunlp/LLaVA-UHD/blob/302301bc2175f7e717fb8548516188e89f649753/llava_uhd/train/llava-uhd/slice_logic.py#L118
 *
 * overview:
 *   - an image always have a single overview (downscaled image)
 *   - an image can have 0 or multiple slices, depending on the image size
 *   - each slice can then be considered as a separate image
 *
 * for example:
 *
 * [overview] --> [slice 1] --> [slice 2]
 *           |                |
 *           +--> [slice 3] --> [slice 4]
 */
struct llava_uhd {
    struct slice_coordinates {
        int x;
        int y;
        clip_image_size size;
    };

    struct slice_instructions {
        clip_image_size overview_size; // size of downscaled image
        clip_image_size refined_size;  // size of image right before slicing (must be multiple of slice size)
        clip_image_size grid_size;     // grid_size.width * grid_size.height = number of slices
        std::vector<slice_coordinates> slices;

        img_tool::resize_algo interpolation_overview = img_tool::RESIZE_ALGO_BILINEAR;
        bool padding_overview = false;  // if true, refine image will be padded to the grid size (e.g. llava-1.6)
        std::array<uint8_t, 3> pad_color_overview = {0, 0, 0};

        img_tool::resize_algo interpolation_refined = img_tool::RESIZE_ALGO_BICUBIC;
        bool padding_refined = false;  // if true, refine image will be padded to the grid size (e.g. llava-1.6)
        std::array<uint8_t, 3> pad_color_refined = {0, 0, 0};
    };

    static slice_instructions get_slice_instructions(struct clip_ctx * ctx, const clip_image_size & original_size) {
        slice_instructions res;
        const int patch_size      = clip_get_patch_size(ctx);
        const int slice_size      = clip_get_image_size(ctx);
        const int original_width  = original_size.width;
        const int original_height = original_size.height;

        const bool has_slices    = original_size.width > slice_size || original_size.height > slice_size;
        const bool has_pinpoints = !ctx->model.hparams.image_res_candidates.empty();

        if (!has_slices) {
            // skip slicing logic
            res.overview_size = clip_image_size{slice_size, slice_size};
            res.refined_size  = clip_image_size{0, 0};
            res.grid_size     = clip_image_size{0, 0};

            return res;
        }

        if (has_pinpoints) {
            // has pinpoints, use them to calculate the grid size (e.g. llava-1.6)
            auto refine_size = llava_uhd::select_best_resolution(
                original_size,
                ctx->model.hparams.image_res_candidates);
            res.overview_size         = clip_image_size{slice_size, slice_size};
            res.refined_size          = refine_size;
            res.grid_size             = clip_image_size{0, 0};
            res.padding_refined       = true;
            res.interpolation_refined = img_tool::RESIZE_ALGO_BILINEAR;  // preserve old behavior when padding

            LOG_DBG("%s: using pinpoints for slicing\n", __func__);
            LOG_DBG("%s: original size: %d x %d, overview size: %d x %d, refined size: %d x %d\n",
                    __func__, original_width, original_height,
                    res.overview_size.width, res.overview_size.height,
                    res.refined_size.width,  res.refined_size.height);

            for (int y = 0; y < refine_size.height; y += slice_size) {
                for (int x = 0; x < refine_size.width; x += slice_size) {
                    slice_coordinates slice;
                    slice.x = x;
                    slice.y = y;
                    slice.size.width  = std::min(slice_size, refine_size.width  - x);
                    slice.size.height = std::min(slice_size, refine_size.height - y);
                    res.slices.push_back(slice);
                    LOG_DBG("%s: slice %d: x=%d, y=%d, size=%dx%d\n",
                            __func__, (int)res.slices.size() - 1,
                            slice.x, slice.y, slice.size.width, slice.size.height);
                }
            }

            res.grid_size.height = refine_size.height / slice_size;
            res.grid_size.width  = refine_size.width  / slice_size;
            LOG_DBG("%s: grid size: %d x %d\n", __func__, res.grid_size.width, res.grid_size.height);

            return res;
        }

        // no pinpoints, dynamically calculate the grid size (e.g. minicpmv)

        auto best_size    = get_best_resize(original_size, slice_size, patch_size, !has_slices);
        res.overview_size = best_size;

        {
            const int max_slice_nums = 9; // TODO: this is only used by minicpmv, maybe remove it
            const float log_ratio = log((float)original_width / original_height);
            const float ratio = (float)original_width * original_height / (slice_size * slice_size);
            const int multiple = fmin(ceil(ratio), max_slice_nums);

            auto best_grid   = get_best_grid(max_slice_nums, multiple, log_ratio);
            auto refine_size = get_refine_size(original_size, best_grid, slice_size, patch_size, true);
            res.grid_size    = best_grid;
            res.refined_size = refine_size;

            LOG_DBG("%s: original size: %d x %d, overview size: %d x %d, refined size: %d x %d, grid size: %d x %d\n",
                    __func__, original_width, original_height,
                    res.overview_size.width, res.overview_size.height,
                    res.refined_size.width, res.refined_size.height,
                    res.grid_size.width, res.grid_size.height);

            int width  = refine_size.width;
            int height = refine_size.height;
            int grid_x = int(width  / best_grid.width);
            int grid_y = int(height / best_grid.height);
            for (int patches_y = 0,                    ic = 0;
                    patches_y < refine_size.height && ic < best_grid.height;
                    patches_y += grid_y,              ic += 1) {
                for (int patches_x = 0,                   jc = 0;
                        patches_x < refine_size.width && jc < best_grid.width;
                        patches_x += grid_x,             jc += 1) {
                    slice_coordinates slice;
                    slice.x = patches_x;
                    slice.y = patches_y;
                    slice.size.width  = grid_x;
                    slice.size.height = grid_y;
                    res.slices.push_back(slice);
                    LOG_DBG("%s: slice %d: x=%d, y=%d, size=%dx%d\n",
                            __func__, (int)res.slices.size() - 1,
                            slice.x, slice.y, slice.size.width, slice.size.height);
                }
            }
        }

        return res;
    }

    static std::vector<clip_image_u8_ptr> slice_image(const clip_image_u8 * img, const slice_instructions & inst) {
        std::vector<clip_image_u8_ptr> output;

        // resize to overview size
        clip_image_u8_ptr resized_img(clip_image_u8_init());
        img_tool::resize(*img, *resized_img, inst.overview_size, inst.interpolation_overview,
                         inst.padding_overview, inst.pad_color_overview);
        output.push_back(std::move(resized_img));

        if (inst.slices.empty()) {
            // no slices, just return the resized image
            return output;
        }

        // resize to refined size
        clip_image_u8_ptr refined_img(clip_image_u8_init());
        img_tool::resize(*img, *refined_img, inst.refined_size, inst.interpolation_refined,
                         inst.padding_refined, inst.pad_color_refined);

        // create slices
        for (const auto & slice : inst.slices) {
            int x = slice.x;
            int y = slice.y;
            int w = slice.size.width;
            int h = slice.size.height;

            clip_image_u8_ptr img_slice(clip_image_u8_init());
            img_tool::crop(*refined_img, *img_slice, x, y, w, h);
            output.push_back(std::move(img_slice));
        }

        return output;
    }

private:
    static clip_image_size get_best_resize(const clip_image_size & original_size, int scale_resolution, int patch_size, bool allow_upscale = false) {
        int width  = original_size.width;
        int height = original_size.height;
        if ((width * height > scale_resolution * scale_resolution) || allow_upscale) {
            float r = static_cast<float>(width) / height;
            height  = static_cast<int>(scale_resolution / std::sqrt(r));
            width   = static_cast<int>(height * r);
        }
        clip_image_size res;
        res.width  = ensure_divide(width,  patch_size);
        res.height = ensure_divide(height, patch_size);
        return res;
    }

    static clip_image_size resize_maintain_aspect_ratio(const clip_image_size & orig, const clip_image_size & target_max) {
        float scale_width  = static_cast<float>(target_max.width)  / orig.width;
        float scale_height = static_cast<float>(target_max.height) / orig.height;
        float scale = std::min(scale_width, scale_height);
        return clip_image_size{
            static_cast<int>(orig.width  * scale),
            static_cast<int>(orig.height * scale),
        };
    }

    /**
     * Selects the best resolution from a list of possible resolutions based on the original size.
     *
     * For example, when given a list of resolutions:
     *  - 100x100
     *  - 200x100
     *  - 100x200
     *  - 200x200
     *
     * And an input image of size 111x200, then 100x200 is the best fit (least wasted resolution).
     *
     * @param original_size The original size of the image
     * @param possible_resolutions A list of possible resolutions
     * @return The best fit resolution
     */
    static clip_image_size select_best_resolution(const clip_image_size & original_size, const std::vector<clip_image_size> & possible_resolutions) {
        clip_image_size best_fit;
        int min_wasted_area = std::numeric_limits<int>::max();
        int max_effective_resolution = 0;

        for (const clip_image_size & candidate : possible_resolutions) {
            auto target_size = resize_maintain_aspect_ratio(original_size, candidate);
            int effective_resolution = std::min(
                target_size.width * target_size.height,
                original_size.width * original_size.height);
            int wasted_area = (candidate.width * candidate.height) - effective_resolution;

            if (effective_resolution > max_effective_resolution || (effective_resolution == max_effective_resolution && wasted_area < min_wasted_area)) {
                max_effective_resolution = effective_resolution;
                min_wasted_area = wasted_area;
                best_fit = candidate;
            }

            LOG_DBG("%s: candidate: %d x %d, target: %d x %d, wasted: %d, effective: %d\n", __func__, candidate.width, candidate.height, target_size.width, target_size.height, wasted_area, effective_resolution);
        }

        return best_fit;
    }

    static int ensure_divide(int length, int patch_size) {
        return std::max(static_cast<int>(std::round(static_cast<float>(length) / patch_size) * patch_size), patch_size);
    }

    static clip_image_size get_refine_size(const clip_image_size & original_size, const clip_image_size & grid, int scale_resolution, int patch_size, bool allow_upscale = false) {
        int width  = original_size.width;
        int height = original_size.height;
        int grid_x = grid.width;
        int grid_y = grid.height;

        int refine_width  = ensure_divide(width, grid_x);
        int refine_height = ensure_divide(height, grid_y);

        clip_image_size grid_size;
        grid_size.width  = refine_width  / grid_x;
        grid_size.height = refine_height / grid_y;

        auto best_grid_size  = get_best_resize(grid_size, scale_resolution, patch_size, allow_upscale);
        int best_grid_width  = best_grid_size.width;
        int best_grid_height = best_grid_size.height;

        clip_image_size refine_size;
        refine_size.width  = best_grid_width  * grid_x;
        refine_size.height = best_grid_height * grid_y;
        return refine_size;
    }

    static clip_image_size get_best_grid(const int max_slice_nums, const int multiple, const float log_ratio) {
        std::vector<int> candidate_split_grids_nums;
        for (int i : {multiple - 1, multiple, multiple + 1}) {
            if (i == 1 || i > max_slice_nums) {
                continue;
            }
            candidate_split_grids_nums.push_back(i);
        }

        std::vector<clip_image_size> candidate_grids;
        for (int split_grids_nums : candidate_split_grids_nums) {
            int m = 1;
            while (m <= split_grids_nums) {
                if (split_grids_nums % m == 0) {
                    candidate_grids.push_back(clip_image_size{m, split_grids_nums / m});
                }
                ++m;
            }
        }

        clip_image_size best_grid{1, 1};
        float min_error = std::numeric_limits<float>::infinity();
        for (const auto& grid : candidate_grids) {
            float error = std::abs(log_ratio - std::log(1.0 * grid.width / grid.height));
            if (error < min_error) {
                best_grid = grid;
                min_error = error;
            }
        }
        return best_grid;
    }
};

// ref: https://github.com/huggingface/transformers/blob/v5.1.0/src/transformers/models/lfm2_vl/image_processing_lfm2_vl_fast.py
// some of the logic is similar to llava_uhd, but with different hyperparameters and some logic is unique (e.g. grid layout)
struct lfm2_vl_image_processor {
    // ref: https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B/blob/main/processor_config.json
    static constexpr int   min_tiles            = 2;
    static constexpr int   max_tiles            = 10;
    static constexpr float max_pixels_tolerance = 2.0f;
    static constexpr int   tile_size            = 512;

    static llava_uhd::slice_instructions get_slice_instructions(struct clip_ctx * ctx, const clip_image_size & original_size) {
        llava_uhd::slice_instructions inst;
        const auto & params  = ctx->model.hparams;
        const int align_size = params.patch_size * params.n_merge;

        inst.interpolation_overview = img_tool::RESIZE_ALGO_BILINEAR;
        inst.interpolation_refined  = img_tool::RESIZE_ALGO_BILINEAR;
        inst.overview_size          = img_tool::calc_size_preserved_ratio(original_size, align_size, params.image_min_pixels, params.image_max_pixels);

        // tile if either dimension exceeds tile_size with tolerance
        const bool needs_tiling = original_size.width > tile_size * max_pixels_tolerance || original_size.height > tile_size * max_pixels_tolerance;

        if (!needs_tiling) {
            inst.refined_size = clip_image_size{0, 0};
            inst.grid_size    = clip_image_size{0, 0};
            return inst;
        }

        const clip_image_size grid = get_grid_layout(original_size.height, original_size.width);

        inst.grid_size    = grid;
        inst.refined_size = clip_image_size{tile_size * grid.width, tile_size * grid.height};

        LOG_DBG("%s: original size: %d x %d, overview size: %d x %d, refined size: %d x %d, grid size: %d x %d\n",
                __func__,
                original_size.width, original_size.height,
                inst.overview_size.width, inst.overview_size.height,
                inst.refined_size.width, inst.refined_size.height,
                grid.width, grid.height);

        for (int row = 0; row < grid.height; row++) {
            for (int col = 0; col < grid.width; col++) {
                llava_uhd::slice_coordinates slice;
                slice.x    = col * tile_size;
                slice.y    = row * tile_size;
                slice.size = clip_image_size{tile_size, tile_size};
                inst.slices.push_back(slice);
                LOG_DBG("%s: slice %d: x=%d, y=%d, size=%d x %d\n",
                        __func__, (int)inst.slices.size() - 1,
                        slice.x, slice.y, slice.size.width, slice.size.height);
            }
        }

        return inst;
    }

private:
    static clip_image_size find_closest_aspect_ratio(
            float aspect_ratio,
            const std::vector<clip_image_size> & target_ratios,
            int width, int height) {
        float best_ratio_diff = std::numeric_limits<float>::max();
        clip_image_size best_ratio = {1, 1};
        const float area = static_cast<float>(width * height);

        for (const auto & ratio : target_ratios) {
            const float target_aspect_ratio = static_cast<float>(ratio.width) / ratio.height;
            const float ratio_diff = std::abs(aspect_ratio - target_aspect_ratio);
            if (ratio_diff < best_ratio_diff) {
                best_ratio_diff = ratio_diff;
                best_ratio = ratio;
            } else if (ratio_diff == best_ratio_diff) {
                const float target_area = static_cast<float>(tile_size * tile_size * ratio.width * ratio.height);
                if (area > 0.5f * target_area) {
                    best_ratio = ratio;
                }
            }
        }
        return best_ratio;
    }

    static std::vector<clip_image_size> get_target_ratios() {
        std::vector<clip_image_size> ratios;
        for (int n = min_tiles; n <= max_tiles; n++) {
            for (int w = 1; w <= n; w++) {
                for (int h = 1; h <= n; h++) {
                    if (w * h >= min_tiles && w * h <= max_tiles) {
                        bool found = false;
                        for (const auto & r : ratios) {
                            if (r.width == w && r.height == h) {
                                found = true;
                                break;
                            }
                        }
                        if (!found) {
                            ratios.push_back({w, h});
                        }
                    }
                }
            }
        }
        std::sort(ratios.begin(), ratios.end(), [](const clip_image_size & a, const clip_image_size & b) {
            return a.width * a.height < b.width * b.height;
        });
        return ratios;
    }

    static clip_image_size get_grid_layout(int height, int width) {
        const float aspect_ratio = static_cast<float>(width) / height;
        const auto ratios = get_target_ratios();
        return find_closest_aspect_ratio(aspect_ratio, ratios, width, height);
    }
};

// DeepSeek-OCR dynamic tiling helpers
namespace deepseek_ocr {

struct grid_size {
    int w;
    int h;
};

static grid_size find_closest_aspect_ratio(
        float aspect_ratio,
        const std::vector<grid_size> & target_ratios,
        int orig_w, int orig_h, int image_size) {
    float best_ratio_diff = 1e9f;
    float best_area_diff  = 1e9f;
    int   best_total      = INT_MAX;
    grid_size best{1, 1};

    float area = (float)orig_w * orig_h;

    for (const auto & ratio : target_ratios) {
        float r = (float)ratio.w / ratio.h;
        float diff = fabsf(aspect_ratio - r);
        int total = ratio.w * ratio.h;

        if (diff < best_ratio_diff ||
            (diff == best_ratio_diff && total < best_total) ||
            (diff == best_ratio_diff && total == best_total &&
             fabsf((float)(total * image_size * image_size) - area) < best_area_diff)) {
            best = ratio;
            best_ratio_diff = diff;
            best_total      = total;
            best_area_diff  = fabsf((float)(total * image_size * image_size) - area);
        }
    }
    return best;
}

static std::vector<grid_size> generate_target_ratios(int min_num, int max_num) {
    std::vector<grid_size> ratios;
    for (int n = min_num; n <= max_num; ++n) {
        for (int i = 1; i <= n; ++i) {
            for (int j = 1; j <= n; ++j) {
                if (i * j <= max_num && i * j >= min_num) {
                    ratios.push_back({i, j});
                }
            }
        }
    }
    // Sort by total tiles ascending
    std::sort(ratios.begin(), ratios.end(), [](const grid_size & a, const grid_size & b) {
        return a.w * a.h < b.w * b.h;
    });
    // Deduplicate
    ratios.erase(std::unique(ratios.begin(), ratios.end(),
        [](const grid_size & a, const grid_size & b) {
            return a.w == b.w && a.h == b.h;
        }), ratios.end());
    return ratios;
}

} // namespace deepseek_ocr

// returns the normalized float tensor for llava-1.5, for spatial_unpad with anyres processing for llava-1.6 it returns the normalized image patch tensors as a vector
// res_imgs memory is being allocated here, previous allocations will be freed if found
bool clip_image_preprocess(struct clip_ctx * ctx, const clip_image_u8 * img, struct clip_image_f32_batch * res_imgs) {
    clip_image_size original_size{img->nx, img->ny};
    auto & params = ctx->model.hparams;

    switch (ctx->proj_type()) {
        case PROJECTOR_TYPE_MINICPMV:
            {
                auto const inst = llava_uhd::get_slice_instructions(ctx, original_size);
                std::vector<clip_image_u8_ptr> imgs = llava_uhd::slice_image(img, inst);

                for (size_t i = 0; i < imgs.size(); ++i) {
                    // clip_image_save_to_bmp(*imgs[i], "slice_" + std::to_string(i) + ".bmp");
                    clip_image_f32_ptr res(clip_image_f32_init());
                    normalize_image_u8_to_f32(*imgs[i], *res, params.image_mean, params.image_std);
                    res_imgs->entries.push_back(std::move(res));
                }

                res_imgs->grid_x = inst.grid_size.width;
                res_imgs->grid_y = inst.grid_size.height;
            } break;

        case PROJECTOR_TYPE_QWEN2VL:
        case PROJECTOR_TYPE_QWEN25VL:
        case PROJECTOR_TYPE_QWEN3VL:
        case PROJECTOR_TYPE_QWEN4VL:
        case PROJECTOR_TYPE_GLM_OCR:
        case PROJECTOR_TYPE_GLM4V:
        case PROJECTOR_TYPE_PADDLEOCR:
        case PROJECTOR_TYPE_DOTS_OCR:
            {
                GGML_ASSERT(params.image_min_pixels > 0 && params.image_max_pixels > 0);
                clip_image_u8 resized;
                const clip_image_size new_size = img_tool::calc_size_preserved_ratio(
                    original_size,
                    params.patch_size * 2,
                    params.image_min_pixels,
                    params.image_max_pixels);
                // Qwen4: the checkpoint's Qwen2VLImageProcessorFast resamples with antialiased bicubic (Pillow semantics); the others keep the bilinear below
                img_tool::resize(*img, resized, new_size,
                    ctx->proj_type() == PROJECTOR_TYPE_QWEN4VL ? img_tool::RESIZE_ALGO_BICUBIC_PIL : img_tool::RESIZE_ALGO_BILINEAR, false);
                // clip_image_save_to_bmp(resized, "preproc.bmp");
                clip_image_f32_ptr img_f32(clip_image_f32_init());
                // clip_image_f32_ptr res(clip_image_f32_init());
                normalize_image_u8_to_f32(resized, *img_f32, params.image_mean, params.image_std);
                // res_imgs->data[0] = *res;
                res_imgs->entries.push_back(std::move(img_f32));
            } break;
        case PROJECTOR_TYPE_YOUTUVL:
            {
                const int patch_size = params.patch_size;  // typically 16
                const int merge_size = params.n_merge;      // typically 2
                const int align_size = patch_size * merge_size;  // 32

                const int max_num_patches = params.image_max_pixels > 0 ?
                    params.image_max_pixels / (patch_size * patch_size) : 256;

                // Linear search for optimal scale to fit within max_num_patches
                float scale = 1.0f;
                int target_height = original_size.height;
                int target_width = original_size.width;

                auto get_scaled_image_size = [align_size](float scale, int size) -> int {
                    float scaled_size = size * scale;
                    // Round up to nearest multiple of align_size
                    int aligned = static_cast<int>(std::ceil(scaled_size / align_size)) * align_size;
                    // Ensure at least one patch
                    return std::max(align_size, aligned);
                };

                // Linear search with 0.02 step size
                while (scale > 0.0f) {
                    target_height = get_scaled_image_size(scale, original_size.height);
                    target_width = get_scaled_image_size(scale, original_size.width);

                    int num_patches_h = target_height / patch_size;
                    int num_patches_w = target_width / patch_size;
                    int num_patches = num_patches_h * num_patches_w;

                    if (num_patches > max_num_patches) {
                        scale -= 0.02f;
                    } else {
                        break;
                    }
                }

                clip_image_size new_size = {target_width, target_height};

                // Resize the image
                clip_image_u8 resized;
                img_tool::resize(*img, resized, new_size, img_tool::RESIZE_ALGO_BILINEAR, false);

                // Normalize to float32
                clip_image_f32_ptr img_f32(clip_image_f32_init());
                normalize_image_u8_to_f32(resized, *img_f32, params.image_mean, params.image_std);

                // Add to results
                res_imgs->entries.push_back(std::move(img_f32));
            } break;

        case PROJECTOR_TYPE_IDEFICS3:
            {
                // The refined size has two steps:
                // 1. Resize w/ aspect-ratio preserving such that the longer side is
                //      the preprocessor longest size
                // 2. Resize w/out preserving aspect ratio such that both sides are
                //      multiples of image_size (always rounding up)
                //
                // CITE: https://github.com/huggingface/transformers/blob/main/src/transformers/models/idefics3/image_processing_idefics3.py#L737
                const clip_image_size refined_size = img_tool::calc_size_preserved_ratio(
                    original_size, params.image_size, params.image_longest_edge);
                // LOG_INF("%s: original size: %d x %d, refined size: %d x %d\n",
                //         __func__, original_size.width, original_size.height,
                //         refined_size.width, refined_size.height);

                llava_uhd::slice_instructions instructions;
                instructions.overview_size = clip_image_size{params.image_size, params.image_size};
                instructions.refined_size = refined_size;
                instructions.grid_size = clip_image_size{
                    static_cast<int>(std::ceil(static_cast<float>(refined_size.width) / params.image_size)),
                    static_cast<int>(std::ceil(static_cast<float>(refined_size.height) / params.image_size)),
                };
                for (int y = 0; y < refined_size.height; y += params.image_size) {
                    for (int x = 0; x < refined_size.width; x += params.image_size) {
                        // LOG_INF("%s: adding slice at x=%d, y=%d\n", __func__, x, y);
                        instructions.slices.push_back(llava_uhd::slice_coordinates{
                            /* x    */x,
                            /* y    */y,
                            /* size */clip_image_size{
                                std::min(params.image_size, refined_size.width - x),
                                std::min(params.image_size, refined_size.height - y)
                            }
                        });
                    }
                }
                auto imgs = llava_uhd::slice_image(img, instructions);

                // cast and normalize to f32
                for (size_t i = 0; i < imgs.size(); ++i) {
                    // clip_image_save_to_bmp(*imgs[i], "slice_" + std::to_string(i) + ".bmp");
                    clip_image_f32_ptr res(clip_image_f32_init());
                    normalize_image_u8_to_f32(*imgs[i], *res, params.image_mean, params.image_std);
                    res_imgs->entries.push_back(std::move(res));
                }

                res_imgs->grid_x = instructions.grid_size.width;
                res_imgs->grid_y = instructions.grid_size.height;
            } break;

        case PROJECTOR_TYPE_GEMMA4V:
            {
                // Dynamic resolution between the hparams token limits, snapped
                // to whole pooled patches (patch_size * n_merge) so the pooler's
                // kernel divides both axes exactly.
                GGML_ASSERT(params.image_min_pixels > 0 && params.image_max_pixels > 0);
                const clip_image_size target_size = img_tool::calc_size_preserved_ratio(
                    original_size,
                    params.patch_size * params.n_merge,
                    params.image_min_pixels,
                    params.image_max_pixels);
                clip_image_u8 resized_img;
                img_tool::resize(*img, resized_img, target_size, img_tool::RESIZE_ALGO_BICUBIC);
                clip_image_f32_ptr res(clip_image_f32_init());
                normalize_image_u8_to_f32(resized_img, *res, params.image_mean, params.image_std);
                res_imgs->entries.push_back(std::move(res));
            } break;

        case PROJECTOR_TYPE_GEMMA4UV:
            {
                // The unified embedder resizes to the token budget too, but
                // with bilinear (upstream) and NO separate pooling step:
                // patch_size was already multiplied by n_merge at hparams
                // setup and n_merge was set to 1, so patch_size * n_merge here
                // is the whole-conv patch and the snap is exact by
                // construction.
                GGML_ASSERT(params.image_min_pixels > 0 && params.image_max_pixels > 0);
                const clip_image_size target_size = img_tool::calc_size_preserved_ratio(
                    original_size,
                    params.patch_size * params.n_merge,
                    params.image_min_pixels,
                    params.image_max_pixels);
                clip_image_u8 resized_img;
                img_tool::resize(*img, resized_img, target_size, img_tool::RESIZE_ALGO_BILINEAR);
                clip_image_f32_ptr res(clip_image_f32_init());
                normalize_image_u8_to_f32(resized_img, *res, params.image_mean, params.image_std);
                res_imgs->entries.push_back(std::move(res));
            } break;

        case PROJECTOR_TYPE_GLM_EDGE:
        case PROJECTOR_TYPE_GEMMA3:
        case PROJECTOR_TYPE_INTERNVL: // TODO @ngxson : support dynamic resolution
            {
                clip_image_u8 resized_image;
                int sz = params.image_size;
                img_tool::resize(*img, resized_image, {sz, sz}, img_tool::RESIZE_ALGO_BILINEAR);
                clip_image_f32_ptr img_f32(clip_image_f32_init());
                //clip_image_save_to_bmp(resized_image, "resized.bmp");
                normalize_image_u8_to_f32(resized_image, *img_f32, params.image_mean, params.image_std);
                res_imgs->entries.push_back(std::move(img_f32));
            } break;

        case PROJECTOR_TYPE_GEMMA3NV:
            {
                clip_image_u8 resized_image;
                int sz = params.image_size;
                img_tool::resize(*img, resized_image, {sz, sz}, img_tool::RESIZE_ALGO_BILINEAR, false);
                clip_image_f32_ptr img_f32(clip_image_f32_init());
                normalize_image_u8_to_f32(resized_image, *img_f32, params.image_mean, params.image_std);
                res_imgs->entries.push_back(std::move(img_f32));
            } break;

        case PROJECTOR_TYPE_JANUS_PRO:
            {
                // Janus Pro preprocessing: pad to square with gray(127), resize to 384x384
                const std::array<uint8_t, 3> pad_color = {127, 127, 127};
                clip_image_u8 resized_image;
                int sz = params.image_size;
                img_tool::resize(*img, resized_image, {sz, sz}, img_tool::RESIZE_ALGO_BILINEAR, true, pad_color);
                clip_image_f32_ptr img_f32(clip_image_f32_init());
                normalize_image_u8_to_f32(resized_image, *img_f32, params.image_mean, params.image_std);
                res_imgs->entries.push_back(std::move(img_f32));
            } break;

        case PROJECTOR_TYPE_PIXTRAL:
        case PROJECTOR_TYPE_LIGHTONOCR:
            {
                GGML_ASSERT(params.image_min_pixels > 0 && params.image_max_pixels > 0);
                clip_image_u8 resized_image;
                // the original pixtral model doesn't have n_merge
                const int cur_merge = params.n_merge == 0 ? 1 : params.n_merge;
                const clip_image_size target_size = img_tool::calc_size_preserved_ratio(
                    original_size,
                    params.patch_size * cur_merge,
                    params.image_min_pixels,
                    params.image_max_pixels);
                img_tool::resize(*img, resized_image, target_size, img_tool::RESIZE_ALGO_BILINEAR);
                clip_image_f32_ptr img_f32(clip_image_f32_init());
                normalize_image_u8_to_f32(resized_image, *img_f32, params.image_mean, params.image_std);
                res_imgs->entries.push_back(std::move(img_f32));
            } break;

        case PROJECTOR_TYPE_LLAMA4:
            {
                GGML_ASSERT(!params.image_res_candidates.empty());
                auto const inst = llava_uhd::get_slice_instructions(ctx, original_size);
                std::vector<clip_image_u8_ptr> imgs = llava_uhd::slice_image(img, inst);

                for (size_t i = 0; i < imgs.size(); ++i) {
                    clip_image_f32_ptr res(clip_image_f32_init());
                    normalize_image_u8_to_f32(*imgs[i], *res, params.image_mean, params.image_std);
                    res_imgs->entries.push_back(std::move(res));
                }

                res_imgs->grid_x = inst.grid_size.width;
                res_imgs->grid_y = inst.grid_size.height;
            } break;

        case PROJECTOR_TYPE_LFM2:
            {
                auto const inst = lfm2_vl_image_processor::get_slice_instructions(ctx, original_size);
                std::vector<clip_image_u8_ptr> imgs = llava_uhd::slice_image(img, inst);

                for (size_t i = 0; i < imgs.size(); ++i) {
                    clip_image_f32_ptr res(clip_image_f32_init());
                    normalize_image_u8_to_f32(*imgs[i], *res, params.image_mean, params.image_std);
                    res_imgs->entries.push_back(std::move(res));
                }

                res_imgs->grid_x = inst.grid_size.width;
                res_imgs->grid_y = inst.grid_size.height;
            } break;

        case PROJECTOR_TYPE_KIMIVL:
            {
                GGML_ASSERT(params.image_min_pixels > 0 && params.image_max_pixels > 0);
                const clip_image_size target_size = img_tool::calc_size_preserved_ratio(
                    original_size,
                    params.patch_size * params.n_merge,
                    params.image_min_pixels,
                    params.image_max_pixels);
                const std::array<uint8_t, 3> pad_color = {122, 116, 104};

                clip_image_u8 resized_img;
                img_tool::resize(*img, resized_img, target_size, img_tool::RESIZE_ALGO_BILINEAR, true, pad_color);
                clip_image_f32_ptr res(clip_image_f32_init());
                normalize_image_u8_to_f32(resized_img, *res, params.image_mean, params.image_std);
                res_imgs->entries.push_back(std::move(res));
            } break;

        case PROJECTOR_TYPE_KIMIK25:
            {
                GGML_ASSERT(params.image_min_pixels > 0 && params.image_max_pixels > 0);
                const clip_image_size target_size = img_tool::calc_size_preserved_ratio(
                    original_size,
                    params.patch_size * params.n_merge,
                    params.image_min_pixels,
                    params.image_max_pixels);
                const std::array<uint8_t, 3> pad_color = {0, 0, 0};

                clip_image_u8 resized_img;
                img_tool::resize(*img, resized_img, target_size, img_tool::RESIZE_ALGO_BICUBIC, true, pad_color);
                clip_image_f32_ptr res(clip_image_f32_init());
                normalize_image_u8_to_f32(resized_img, *res, params.image_mean, params.image_std);
                res_imgs->entries.push_back(std::move(res));
            } break;

        case PROJECTOR_TYPE_MLP:
        case PROJECTOR_TYPE_MLP_NORM:
        case PROJECTOR_TYPE_LDP:
        case PROJECTOR_TYPE_LDPV2:
        case PROJECTOR_TYPE_COGVLM: // TODO @ngxson : is this correct for cogvlm?
            {
                // TODO @ngxson : refactor the code below to avoid duplicated logic

                // the logic below is to pad the shorter side to the longer side with a background color: rgb(122, 116, 104)
                // see https://github.com/haotian-liu/LLaVA/blob/e854a2bf85118c504f6f16bf5c3c7c92f8fa8c6b/llava/conversation.py#L113-L156

                clip_image_u8_ptr temp(clip_image_u8_init()); // we will keep the input image data here temporarily

                // The model config actually contains all we need to decide on how to preprocess, here we automatically switch to the new llava-1.6 preprocessing
                if (params.image_res_candidates.empty()) { // pad_to_square
                    // for llava-1.5, we resize image to a square, and pad the shorter side with a background color
                    // see https://github.com/haotian-liu/LLaVA/blob/e854a2bf85118c504f6f16bf5c3c7c92f8fa8c6b/llava/conversation.py#L113-L156
                    const int longer_side = std::max(img->nx, img->ny);
                    temp->nx = longer_side;
                    temp->ny = longer_side;
                    temp->buf.resize(3 * longer_side * longer_side);

                    // background color in RGB from LLaVA (this is the mean rgb color * 255)
                    const std::array<uint8_t, 3> pad_color = {122, 116, 104};

                    // resize the image to the target_size
                    img_tool::resize(*img, *temp, clip_image_size{params.image_size, params.image_size}, img_tool::RESIZE_ALGO_BILINEAR, true, pad_color);

                    clip_image_f32_ptr res(clip_image_f32_init());
                    normalize_image_u8_to_f32(*temp, *res, params.image_mean, params.image_std);
                    res_imgs->entries.push_back(std::move(res));

                } else {
                    // "spatial_unpad" with "anyres" processing for llava-1.6
                    auto const inst = llava_uhd::get_slice_instructions(ctx, original_size);
                    std::vector<clip_image_u8_ptr> imgs = llava_uhd::slice_image(img, inst);

                    for (size_t i = 0; i < imgs.size(); ++i) {
                        // clip_image_save_to_bmp(*imgs[i], "slice_" + std::to_string(i) + ".bmp");
                        clip_image_f32_ptr res(clip_image_f32_init());
                        normalize_image_u8_to_f32(*imgs[i], *res, params.image_mean, params.image_std);
                        res_imgs->entries.push_back(std::move(res));
                    }
                }
            } break;

        case PROJECTOR_TYPE_DEEPSEEK_OCR2:
            {
                const int image_size = 640;  // tile size
                const int base_size  = 1024; // global view size
                const int min_tiles  = 2;
                const int max_tiles  = 6;

                float aspect_ratio = (float)img->nx / img->ny;
                auto target_ratios = deepseek_ocr::generate_target_ratios(min_tiles, max_tiles);
                auto best_grid = deepseek_ocr::find_closest_aspect_ratio(
                    aspect_ratio, target_ratios, img->nx, img->ny, image_size);

                bool needs_tiling = (best_grid.w > 1 || best_grid.h > 1) &&
                                    (img->nx > image_size || img->ny > image_size);

                // Global view: pad original to base_size x base_size
                {
                    const std::array<uint8_t, 3> pad_color = {128, 128, 128};
                    clip_image_u8_ptr global_img(clip_image_u8_init());
                    img_tool::resize(*img, *global_img,
                        {base_size, base_size},
                        img_tool::RESIZE_ALGO_BILINEAR,
                        /*add_padding=*/true,
                        pad_color);
                    clip_image_f32_ptr global_f32(clip_image_f32_init());
                    normalize_image_u8_to_f32(*global_img, *global_f32,
                        params.image_mean, params.image_std);
                    res_imgs->entries.push_back(std::move(global_f32));
                }

                if (needs_tiling) {
                    int target_w = image_size * best_grid.w;
                    int target_h = image_size * best_grid.h;
                    clip_image_u8_ptr resized(clip_image_u8_init());
                    img_tool::resize(*img, *resized,
                        {target_w, target_h},
                        img_tool::RESIZE_ALGO_BILINEAR,
                        /*add_padding=*/false);

                    for (int y = 0; y < best_grid.h; ++y) {
                        for (int x = 0; x < best_grid.w; ++x) {
                            clip_image_u8_ptr tile(clip_image_u8_init());
                            img_tool::crop(*resized, *tile,
                                x * image_size, y * image_size,
                                image_size, image_size);
                            clip_image_f32_ptr tile_f32(clip_image_f32_init());
                            normalize_image_u8_to_f32(*tile, *tile_f32,
                                params.image_mean, params.image_std);
                            res_imgs->entries.push_back(std::move(tile_f32));
                        }
                    }
                    res_imgs->grid_x = best_grid.w;
                    res_imgs->grid_y = best_grid.h;
                } else {
                    res_imgs->grid_x = 0;
                    res_imgs->grid_y = 0;
                }
            } break;

        default:
            LOG_ERR("%s: unsupported projector type %d\n", __func__, ctx->proj_type());
            return false;
    }

    return true;
}

bool clip_has_video(const struct clip_ctx * ctx) {
    return ctx->proj_type() == PROJECTOR_TYPE_QWEN4VL && ctx->model.hparams.video_min_pixels > 0 && ctx->model.hparams.video_max_pixels > 0;
}

// Qwen3VLVideoProcessor.smart_resize (transformers video_processing_qwen3_vl.py): Python float64 and `round` (half to even), math.floor / math.ceil
static clip_image_size qwen3vl_video_smart_resize(size_t num_frames, int height, int width, int temporal_factor, int factor, int64_t min_pixels, int64_t max_pixels) {
    if (num_frames < (size_t) temporal_factor || height <= 0 || width <= 0) {
        return {0, 0};
    }
    double h = height, w = width;
    if (height < factor || width < factor) {
        const double scale = std::max((double) factor / height, (double) factor / width);
        h = std::trunc(height * scale);   // int(height * scale)
        w = std::trunc(width  * scale);
    }
    if (std::max(h, w) / std::min(h, w) > 200.0) {
        return {0, 0};
    }
    const double dfactor = factor;
    double h_bar = std::nearbyint(h / dfactor) * dfactor;   // the default rounding mode is to nearest, ties to even, as Python's round()
    double w_bar = std::nearbyint(w / dfactor) * dfactor;
    const double t_bar = std::ceil((double) num_frames / temporal_factor) * temporal_factor;
    if (t_bar * h_bar * w_bar > (double) max_pixels) {
        const double beta = std::sqrt((t_bar * h * w) / (double) max_pixels);
        h_bar = std::max(dfactor, std::floor(h / beta / dfactor) * dfactor);
        w_bar = std::max(dfactor, std::floor(w / beta / dfactor) * dfactor);
    } else if (t_bar * h_bar * w_bar < (double) min_pixels) {
        const double beta = std::sqrt((double) min_pixels / (t_bar * h * w));
        h_bar = std::ceil(h * beta / dfactor) * dfactor;
        w_bar = std::ceil(w * beta / dfactor) * dfactor;
    }
    return {(int) w_bar, (int) h_bar};
}

clip_image_size clip_video_target_size(const struct clip_ctx * ctx, size_t n_frames, int width, int height) {
    const auto & hp = ctx->model.hparams;
    if (!clip_has_video(ctx)) {
        return {0, 0};
    }
    const int factor = hp.patch_size * hp.n_merge;
    clip_image_size sz = qwen3vl_video_smart_resize(n_frames, height, width, /*temporal_factor=*/2, factor, hp.video_min_pixels, hp.video_max_pixels);
    if (sz.width <= 0 || sz.height <= 0) {
        return sz;
    }
    // memory bound of this runtime (not of the reference): one group is encoded as one sequence, its self-attention is O(tokens^2)
    const int64_t max_group_pixels = (int64_t) hp.video_max_group_tokens * factor * factor;
    if ((int64_t) sz.width * sz.height > max_group_pixels) {
        const double beta = std::sqrt((double) sz.width * sz.height / (double) max_group_pixels);
        sz.height = std::max(factor, (int) (std::floor(sz.height / beta / factor) * factor));
        sz.width  = std::max(factor, (int) (std::floor(sz.width  / beta / factor) * factor));
    }
    return sz;
}

bool clip_video_preprocess(struct clip_ctx * ctx, const struct clip_image_u8 * const * frames, size_t n_frames, struct clip_image_f32_batch * groups) {
    if (!clip_has_video(ctx) || n_frames < 2) {
        return false;
    }
    const auto & hp = ctx->model.hparams;
    for (size_t i = 0; i < n_frames; ++i) {
        if (frames[i]->nx != frames[0]->nx || frames[i]->ny != frames[0]->ny || frames[i]->buf.size() != (size_t) 3*frames[i]->nx*frames[i]->ny) {
            return false;
        }
    }
    const clip_image_size target = clip_video_target_size(ctx, n_frames, frames[0]->nx, frames[0]->ny);
    if (target.width <= 0 || target.height <= 0) {
        return false;
    }
    // every frame is resized once (Qwen3VLVideoProcessor: tvF.resize bicubic, antialias=True, on uint8: Pillow's algorithm), then normalized
    std::vector<clip_image_f32_ptr> norm(n_frames);
    for (size_t i = 0; i < n_frames; ++i) {
        clip_image_u8 resized;
        img_tool::resize(*frames[i], resized, target, img_tool::RESIZE_ALGO_BICUBIC_PIL, false);
        norm[i].reset(clip_image_f32_init());
        normalize_image_u8_to_f32(resized, *norm[i], hp.image_mean, hp.image_std);
    }
    // temporal patches: (0,1) (2,3) ..., the last frame repeated when the count is odd (BaseVideoProcessor.patchify)
    groups->entries.clear();
    for (size_t g = 0; g < (n_frames + 1) / 2; ++g) {
        clip_image_f32_ptr grp(clip_image_f32_init());
        grp->nx   = norm[2*g]->nx;
        grp->ny   = norm[2*g]->ny;
        grp->buf  = std::move(norm[2*g]->buf);
        grp->buf2 = 2*g + 1 < n_frames ? std::move(norm[2*g + 1]->buf) : grp->buf;
        groups->entries.push_back(std::move(grp));
    }
    return true;
}

ggml_tensor * clip_get_newline_tensor(const struct clip_ctx * ctx) {
    return ctx->model.image_newline;
}

void clip_free(clip_ctx * ctx) {
    if (ctx == nullptr) {
        return;
    }
    delete ctx;
}

// deprecated
size_t clip_embd_nbytes(const struct clip_ctx * ctx) {
    const int32_t nx = ctx->model.hparams.image_size;
    const int32_t ny = ctx->model.hparams.image_size;
    return clip_embd_nbytes_by_img(ctx, nx, ny);
}

size_t clip_embd_nbytes_by_img(const struct clip_ctx * ctx, int img_w, int img_h) {
    clip_image_f32 img;
    img.nx = img_w;
    img.ny = img_h;
    return clip_n_output_tokens(ctx, &img) * clip_n_mmproj_embd(ctx) * sizeof(float);
}

int32_t clip_get_image_size(const struct clip_ctx * ctx) {
    return ctx->model.hparams.image_size;
}

int32_t clip_get_patch_size(const struct clip_ctx * ctx) {
    return ctx->model.hparams.patch_size;
}

int32_t clip_get_hidden_size(const struct clip_ctx * ctx) {
    return ctx->model.hparams.n_embd;
}

const char * clip_patch_merge_type(const struct clip_ctx * ctx) {
    return ctx->model.hparams.mm_patch_merge_type == PATCH_MERGE_SPATIAL_UNPAD ? "spatial_unpad" : "flat";
}

int clip_n_output_tokens_x(const struct clip_ctx * ctx, struct clip_image_f32 * img) {
    const auto & params = ctx->model.hparams;
    const int n_total = clip_n_output_tokens(ctx, img);
    const auto & proj = ctx->proj_type();
    switch (proj) {
        case PROJECTOR_TYPE_QWEN2VL:
        case PROJECTOR_TYPE_QWEN25VL:
        case PROJECTOR_TYPE_QWEN3VL:
        case PROJECTOR_TYPE_QWEN4VL:
        case PROJECTOR_TYPE_GLM_OCR:
        case PROJECTOR_TYPE_GLM4V:
        case PROJECTOR_TYPE_PADDLEOCR:
        case PROJECTOR_TYPE_YOUTUVL:
        case PROJECTOR_TYPE_DOTS_OCR:
            return (img->nx / params.patch_size) / 2;
        case PROJECTOR_TYPE_DEEPSEEK_OCR2:
            {
                // Query tokens are arranged in a square grid
                int n_vis = (img->nx / 16 / 4) * (img->ny / 16 / 4);
                int n_qry = (n_vis == 144) ? 144 : 256;
                return (int)sqrt((double)n_qry);
            }
        default:
            break;
    }
    return n_total;
}

int clip_n_output_tokens_y(const struct clip_ctx * ctx, struct clip_image_f32 * img) {
    const auto & params = ctx->model.hparams;
    const auto & proj = ctx->proj_type();
    switch (proj) {
        case PROJECTOR_TYPE_QWEN2VL:
        case PROJECTOR_TYPE_QWEN25VL:
        case PROJECTOR_TYPE_QWEN3VL:
        case PROJECTOR_TYPE_QWEN4VL:
        case PROJECTOR_TYPE_GLM_OCR:
        case PROJECTOR_TYPE_GLM4V:
        case PROJECTOR_TYPE_PADDLEOCR:
        case PROJECTOR_TYPE_YOUTUVL:
        case PROJECTOR_TYPE_DOTS_OCR:
            return (img->ny / params.patch_size) / 2;
        case PROJECTOR_TYPE_DEEPSEEK_OCR2:
            {
                int n_vis = (img->nx / 16 / 4) * (img->ny / 16 / 4);
                int n_qry = (n_vis == 144) ? 144 : 256;
                return (int)sqrt((double)n_qry);
            }
        default:
            break;
    }
    return 1;
}

int clip_n_output_tokens(const struct clip_ctx * ctx, struct clip_image_f32 * img) {
    const auto & params = ctx->model.hparams;

    // for models with fixed size image, the input image is already pre-processed and resized to square
    int patch_size = params.patch_size;
    int n_patches = (img->nx / patch_size) * (img->ny / patch_size);

    projector_type proj = ctx->proj_type();

    switch (proj) {
        case PROJECTOR_TYPE_MLP:
        case PROJECTOR_TYPE_MLP_NORM:
        case PROJECTOR_TYPE_JANUS_PRO:
            {
                // do nothing
            } break;
        case PROJECTOR_TYPE_LDP:
        case PROJECTOR_TYPE_LDPV2:
        case PROJECTOR_TYPE_GLM_EDGE:
            {
                n_patches /= 4;
                if (ctx->model.mm_boi) {
                    n_patches += 2; // for BOI and EOI token embeddings
                }
            } break;
        case PROJECTOR_TYPE_MINICPMV:
            {
                // Use actual config value if available, otherwise fall back to hardcoded values
                if (params.minicpmv_query_num > 0) {
                    n_patches = params.minicpmv_query_num;
                } else {
                    // Fallback to hardcoded values for legacy models
                    if (params.minicpmv_version == 2) {
                        n_patches = 96;
                    } else if (params.minicpmv_version == 3) {
                        n_patches = 64;
                    } else if (params.minicpmv_version == 4) {
                        n_patches = 64;
                    } else if (params.minicpmv_version == 5) {
                        // MiniCPM-V 4.0
                        n_patches = 64;
                    } else if (params.minicpmv_version == 6) {
                        // MiniCPM-V 4.5
                        n_patches = 64;
                    } else if (params.minicpmv_version == 100045) {
                        // MiniCPM-o 4.5
                        n_patches = 64;
                    } else {
                        GGML_ABORT("Unknown minicpmv version");
                    }
                }
            } break;
        case PROJECTOR_TYPE_QWEN2VL:
        case PROJECTOR_TYPE_QWEN25VL:
        case PROJECTOR_TYPE_QWEN3VL:
        case PROJECTOR_TYPE_QWEN4VL:
        case PROJECTOR_TYPE_GLM_OCR:
        case PROJECTOR_TYPE_GLM4V:
        case PROJECTOR_TYPE_DOTS_OCR:
        case PROJECTOR_TYPE_YOUTUVL:
            {
                // dynamic size (2 conv, so double patch size)
                int x_patch = img->nx / (params.patch_size * 2);
                int y_patch = img->ny / (params.patch_size * 2);
                n_patches = x_patch * y_patch;
            } break;
        case PROJECTOR_TYPE_PADDLEOCR:
            {
                // dynamic size
                int n_merge = ctx->model.hparams.n_merge;
                int stride = n_merge * n_merge;
                n_patches = CLIP_ALIGN(n_patches, stride) / stride;
            } break;
        case PROJECTOR_TYPE_GEMMA4A:
            {
                // Two stride-2 convs with padding 1, kernel 3:
                // O = floor((I - 1) / 2) + 1, applied twice.
                int n = img->nx;
                for (int i = 0; i < 2; i++) { n = (n - 1) / 2 + 1; }
                n_patches = n;
            } break;
        case PROJECTOR_TYPE_GEMMA4UA:
            {
                // Encoder-free: raw 16 kHz waveform, 640 samples per frame, no
                // convs, no pooling -- one token per frame, exact count.
                n_patches = img->nx;
            } break;
        case PROJECTOR_TYPE_GEMMA3:
        case PROJECTOR_TYPE_GEMMA4V:
        case PROJECTOR_TYPE_GEMMA4UV:
        case PROJECTOR_TYPE_IDEFICS3:
        case PROJECTOR_TYPE_INTERNVL:
        case PROJECTOR_TYPE_LLAMA4:
            {
                // both X and Y are downscaled by the scale factor
                int scale_factor = ctx->model.hparams.n_merge;
                n_patches /= (scale_factor * scale_factor);
            } break;
        case PROJECTOR_TYPE_GEMMA3NV:
            {
                // MobileNetV5 MSFA adapter always outputs fixed 16x16 resolution
                // regardless of input size (see architecture description)
                n_patches = ctx->model.hparams.image_size / ctx->model.hparams.patch_size;
            } break;
        case PROJECTOR_TYPE_LFM2:
        case PROJECTOR_TYPE_KIMIVL:
        case PROJECTOR_TYPE_KIMIK25:
            {
                // dynamic size
                int out_patch_size = params.patch_size * ctx->model.hparams.n_merge;
                int x_patch = CLIP_ALIGN(img->nx, out_patch_size) / out_patch_size;
                int y_patch = CLIP_ALIGN(img->ny, out_patch_size) / out_patch_size;
                n_patches = x_patch * y_patch;
            } break;
        case PROJECTOR_TYPE_PIXTRAL:
        case PROJECTOR_TYPE_LIGHTONOCR:
            {
                // dynamic size
                int n_merge = ctx->model.hparams.n_merge;
                int n_patches_x = img->nx / patch_size / (n_merge > 0 ? n_merge : 1);
                int n_patches_y = img->ny / patch_size / (n_merge > 0 ? n_merge : 1);
                if (ctx->model.token_embd_img_break) {
                    n_patches = n_patches_y * n_patches_x + n_patches_y - 1; // + one [IMG_BREAK] per row, except the last row
                } else {
                    n_patches = n_patches_y * n_patches_x;
                }
            } break;
        case PROJECTOR_TYPE_VOXTRAL:
        case PROJECTOR_TYPE_ULTRAVOX:
        case PROJECTOR_TYPE_QWEN2A:
        case PROJECTOR_TYPE_MUSIC_FLAMINGO:
            {
                n_patches = img->nx;

                const int proj_stack_factor = ctx->model.hparams.proj_stack_factor;
                if (ctx->model.audio_has_stack_frames()) {
                    GGML_ASSERT(proj_stack_factor > 0);
                    const int n_len = CLIP_ALIGN(n_patches, proj_stack_factor);
                    n_patches = n_len / proj_stack_factor;
                }

                // whisper downscales input token by half after conv1d
                n_patches /= 2;

                if (ctx->model.audio_has_avgpool()) {
                    // divide by 2 because of nn.AvgPool1d(2, stride=2)
                    n_patches /= 2;
                }
            } break;
        case PROJECTOR_TYPE_GLMA:
            {
                n_patches = img->nx;
                // whisper downscales input token by half after conv1d
                n_patches /= 2;
                // reshape by merge_factor
                n_patches /= ctx->model.hparams.proj_stack_factor;
                // for BOI and EOI token embeddings
                n_patches += 2;
            } break;
        case PROJECTOR_TYPE_COGVLM:
            {
                n_patches += 2; // for BOI and EOI token embeddings
            } break;
        case PROJECTOR_TYPE_LFM2A:
            {
                n_patches = ((((img->nx + 1) / 2) + 1) / 2 + 1) / 2;
            } break;
        case PROJECTOR_TYPE_DEEPSEEK_OCR2:
            {
                // Qwen2 encoder uses a fixed number of query tokens:
                //   256 for most resolutions, 144 for 768x768 (n_vis==144)
                // +1 for the view_separator token appended by the encoder graph
                int n_vis = (img->nx / 16 / 4) * (img->ny / 16 / 4);
                int n_qry = (n_vis == 144) ? 144 : 256;
                n_patches = n_qry + 1;
            } break;
        default:
            GGML_ABORT("unsupported projector type");
    }

    return n_patches;
}

bool clip_image_encode(struct clip_ctx * ctx, const int n_threads, clip_image_f32 * img, float * vec) {
    clip_image_f32_batch imgs;
    clip_image_f32_ptr img_copy(clip_image_f32_init());
    *img_copy = *img;
    imgs.entries.push_back(std::move(img_copy));

    return clip_image_batch_encode(ctx, n_threads, &imgs, vec);
}

bool clip_image_batch_encode(clip_ctx * ctx, const int n_threads, const clip_image_f32_batch * imgs_c_ptr, float * vec) {
    const clip_image_f32_batch & imgs = *imgs_c_ptr;
    int batch_size = imgs.entries.size();

    // TODO @ngxson : implement batch size > 1 as a loop
    //                we don't need true batching support because the cgraph will gonna be big anyway
    if (batch_size != 1) {
        return false; // only support batch size of 1
    }

    // if buffers are not allocated, we need to do a warmup run to allocate them
    if (!ctx->is_allocated) {
        clip_model_loader::warmup(*ctx, *imgs_c_ptr);
    }

    // build the inference graph
    ggml_backend_sched_reset(ctx->sched.get());
    ggml_cgraph * gf = clip_image_build_graph(ctx, imgs);
    ggml_backend_sched_alloc_graph(ctx->sched.get(), gf);

    // set inputs
    const auto & model   = ctx->model;
    const auto & hparams = model.hparams;

    const int image_size_width  = imgs.entries[0]->nx;
    const int image_size_height = imgs.entries[0]->ny;

    const int patch_size    = hparams.patch_size;
    const int num_patches   = ((image_size_width / patch_size) * (image_size_height / patch_size));
    const int n_pos = num_patches + (model.class_embedding ? 1 : 0);
    const int pos_w = image_size_width  / patch_size;
    const int pos_h = image_size_height / patch_size;


    auto get_inp_tensor = [&gf](const char * name) {
        ggml_tensor * inp = ggml_graph_get_tensor(gf, name);
        if (inp == nullptr) {
            GGML_ABORT("Failed to get tensor %s", name);
        }
        if (!(inp->flags & GGML_TENSOR_FLAG_INPUT)) {
            GGML_ABORT("Tensor %s is not an input tensor", name);
        }
        return inp;
    };

    auto set_input_f32 = [&get_inp_tensor](const char * name, std::vector<float> & values) {
        ggml_tensor * cur = get_inp_tensor(name);
        GGML_ASSERT(cur->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_nelements(cur) == (int64_t)values.size());
        ggml_backend_tensor_set(cur, values.data(), 0, ggml_nbytes(cur));
    };

    auto set_input_i32 = [&get_inp_tensor](const char * name, std::vector<int32_t> & values) {
        ggml_tensor * cur = get_inp_tensor(name);
        GGML_ASSERT(cur->type == GGML_TYPE_I32);
        GGML_ASSERT(ggml_nelements(cur) == (int64_t)values.size());
        ggml_backend_tensor_set(cur, values.data(), 0, ggml_nbytes(cur));
    };

    // set input pixel values
    if (!imgs.is_audio) {
        size_t nelem = 0;
        for (const auto & img : imgs.entries) {
            nelem += img->nx * img->ny * 3;
        }
        std::vector<float> inp_raw(nelem);

        // layout of data (note: the channel dim is unrolled to better visualize the layout):
        //
        // ┌──W──┐
        // │     H │  channel = R
        // ├─────┤ │
        // │     H │  channel = G
        // ├─────┤ │
        // │     H │  channel = B
        // └─────┘ │
        //   ──────┘ x B

        for (size_t i = 0; i < imgs.entries.size(); i++) {
            const int nx = imgs.entries[i]->nx;
            const int ny = imgs.entries[i]->ny;
            const int n = nx * ny;

            for (int b = 0; b < batch_size; b++) {
                float * batch_entry = inp_raw.data() + b * (3*n);
                for (int y = 0; y < ny; y++) {
                    for (int x = 0; x < nx; x++) {
                        size_t base_src = 3*(y * nx + x); // idx of the first channel
                        size_t base_dst =    y * nx + x;  // idx of the first channel
                        batch_entry[      base_dst] = imgs.entries[b]->buf[base_src    ];
                        batch_entry[1*n + base_dst] = imgs.entries[b]->buf[base_src + 1];
                        batch_entry[2*n + base_dst] = imgs.entries[b]->buf[base_src + 2];
                    }
                }
            }
        }
        set_input_f32("inp_raw", inp_raw);

        // the second frame of a temporal patch (Qwen4 video clip), in the same layout
        if (!imgs.entries[0]->buf2.empty()) {
            const clip_image_f32 & e = *imgs.entries[0];
            GGML_ASSERT(e.buf2.size() == e.buf.size());
            const int n = e.nx * e.ny;
            std::vector<float> inp_raw_1((size_t) 3*n);
            for (int p = 0; p < n; ++p) {
                inp_raw_1[          p] = e.buf2[3*(size_t) p    ];
                inp_raw_1[1*(size_t) n + p] = e.buf2[3*(size_t) p + 1];
                inp_raw_1[2*(size_t) n + p] = e.buf2[3*(size_t) p + 2];
            }
            set_input_f32("inp_raw_1", inp_raw_1);
        }

        // Debug: dump inp_raw to file for cross-validation
        if (std::getenv("MTMD_DEBUG_EMBEDDINGS") != nullptr) {
            FILE * f = fopen("/tmp/ggml_dump_inp_raw.bin", "wb");
            if (f) {
                fwrite(inp_raw.data(), sizeof(float), inp_raw.size(), f);
                fclose(f);
                LOG_INF("Dumped inp_raw: %zu floats to /tmp/ggml_dump_inp_raw.bin\n", inp_raw.size());
            }
        }

    } else {
        // audio input
        GGML_ASSERT(imgs.entries.size() == 1);
        const auto & mel_inp = imgs.entries[0];
        const int n_step = mel_inp->nx;
        const int n_mel  = mel_inp->ny;
        std::vector<float> inp_raw(n_step * n_mel);
        std::memcpy(inp_raw.data(), mel_inp->buf.data(), n_step * n_mel * sizeof(float));
        set_input_f32("inp_raw", inp_raw);
    }

    // set input per projector
    switch (ctx->model.proj_type) {
        case PROJECTOR_TYPE_MINICPMV:
            {
                // inspired from siglip:
                //    -> https://huggingface.co/HuggingFaceM4/siglip-so400m-14-980-flash-attn2-navit
                //    -> https://huggingface.co/HuggingFaceM4/siglip-so400m-14-980-flash-attn2-navit/blob/d66538faeba44480d0bfaa42145eef26f9423199/modeling_siglip.py#L316
                std::vector<int32_t> positions(pos_h * pos_w);
                int bucket_coords_h[1024];
                int bucket_coords_w[1024];
                for (int i = 0; i < pos_h; i++){
                    bucket_coords_h[i] = std::floor(70.0*i/pos_h);
                }
                for (int i = 0; i < pos_w; i++){
                    bucket_coords_w[i] = std::floor(70.0*i/pos_w);
                }
                for (int i = 0, id = 0; i < pos_h; i++){
                    for (int j = 0; j < pos_w; j++){
                        positions[id++] = bucket_coords_h[i]*70 + bucket_coords_w[j];
                    }
                }
                set_input_i32("positions", positions);

                // inputs for resampler projector
                // set the 2D positions (using float for sinusoidal embedding)
                int n_patches_per_col = image_size_width / patch_size;
                std::vector<float> pos_data(n_pos);
                // dimension H
                for (int i = 0; i < n_pos; i++) {
                    pos_data[i] = static_cast<float>(i / n_patches_per_col);
                }
                set_input_f32("pos_h", pos_data);
                // dimension W
                for (int i = 0; i < n_pos; i++) {
                    pos_data[i] = static_cast<float>(i % n_patches_per_col);
                }
                set_input_f32("pos_w", pos_data);
                // base frequency omega
                const float base_freq   = 10000.0f;
                const int   n_embd_proj = clip_n_mmproj_embd(ctx);
                std::vector<float> omega(n_embd_proj / 4);
                for (int i = 0; i < n_embd_proj / 4; ++i) {
                    omega[i] = 1.0f / std::pow(base_freq, static_cast<float>(i) / (n_embd_proj / 4));
                }
                set_input_f32("omega", omega);
            } break;
        case PROJECTOR_TYPE_QWEN2VL:
        case PROJECTOR_TYPE_QWEN3VL:
        case PROJECTOR_TYPE_QWEN4VL:
        case PROJECTOR_TYPE_GLM_OCR:
        case PROJECTOR_TYPE_GLM4V:
        case PROJECTOR_TYPE_DOTS_OCR:
            {
                const int merge_ratio = hparams.n_merge;
                const int pw = image_size_width  / patch_size;
                const int ph = image_size_height / patch_size;
                std::vector<int> positions(n_pos * 4);
                int ptr = 0;
                for (int y = 0; y < ph; y += merge_ratio) {
                    for (int x = 0; x < pw; x += merge_ratio) {
                        for (int dy = 0; dy < 2; dy++) {
                            for (int dx = 0; dx < 2; dx++) {
                                positions[                  ptr] = y + dy;
                                positions[    num_patches + ptr] = x + dx;
                                positions[2 * num_patches + ptr] = y + dy;
                                positions[3 * num_patches + ptr] = x + dx;
                                ptr++;
                            }
                        }
                    }
                }

                set_input_i32("positions", positions);
            } break;
        case PROJECTOR_TYPE_PADDLEOCR:
            {
                const int merge_ratio = hparams.n_merge;
                const int pw = image_size_width  / patch_size;
                const int ph = image_size_height / patch_size;
                std::vector<int> positions(n_pos * 4);
                int ptr = 0;
                // NOTE: same as Qwen-VL, but x and y are swapped
                for (int y = 0; y < ph; y += merge_ratio) {
                    for (int dy = 0; dy < 2; dy++) {
                        for (int x = 0; x < pw; x += merge_ratio) {
                            for (int dx = 0; dx < 2; dx++) {
                                positions[                  ptr] = y + dy;
                                positions[    num_patches + ptr] = x + dx;
                                positions[2 * num_patches + ptr] = y + dy;
                                positions[3 * num_patches + ptr] = x + dx;
                                ptr++;
                            }
                        }
                    }
                }

                set_input_i32("positions", positions);
            } break;
        case PROJECTOR_TYPE_QWEN25VL:
        case PROJECTOR_TYPE_YOUTUVL:
            {
                // pw * ph = number of tokens output by ViT after apply patch merger
                // ipw * ipw = number of vision token been processed inside ViT
                const bool use_window_attn = ctx->model.proj_type == PROJECTOR_TYPE_QWEN25VL ? hparams.n_wa_pattern > 0 : !hparams.wa_layer_indexes.empty();
                const int merge_ratio = 2;
                const int pw  = image_size_width  / patch_size / merge_ratio;
                const int ph  = image_size_height / patch_size / merge_ratio;
                const int ipw = image_size_width  / patch_size;
                const int iph = image_size_height / patch_size;

                std::vector<int> idx    (ph * pw);
                std::vector<int> inv_idx(ph * pw);

                if (use_window_attn) {
                    const int attn_window_size = hparams.attn_window_size > 0 ? hparams.attn_window_size : 112;
                    const int grid_window = attn_window_size / patch_size / merge_ratio;
                    int dst = 0;
                    // [num_vision_tokens, num_vision_tokens] attention mask tensor
                    std::vector<float> mask(pow(ipw * iph, 2), std::numeric_limits<float>::lowest());
                    int mask_row = 0;

                    for (int y = 0; y < ph; y += grid_window) {
                        for (int x = 0; x < pw; x += grid_window) {
                            const int win_h = std::min(grid_window, ph - y);
                            const int win_w = std::min(grid_window, pw - x);
                            const int dst_0 = dst;
                            // group all tokens belong to the same window togather (to a continue range)
                            for (int dy = 0; dy < win_h; dy++) {
                                for (int dx = 0; dx < win_w; dx++) {
                                    const int src = (y + dy) * pw + (x + dx);
                                    GGML_ASSERT(src < (int)idx.size());
                                    GGML_ASSERT(dst < (int)inv_idx.size());
                                    idx    [src] = dst;
                                    inv_idx[dst] = src;
                                    dst++;
                                }
                            }

                            for (int r=0; r < win_h * win_w * merge_ratio * merge_ratio; r++) {
                                int row_offset = mask_row * (ipw * iph);
                                std::fill(
                                    mask.begin() + row_offset + (dst_0 * merge_ratio * merge_ratio),
                                    mask.begin() + row_offset + (dst   * merge_ratio * merge_ratio),
                                    0.0);
                                mask_row++;
                            }
                        }
                    }

                    set_input_i32("window_idx",     idx);
                    set_input_i32("inv_window_idx", inv_idx);
                    set_input_f32("window_mask",    mask);
                } else {
                    for (int i = 0; i < ph * pw; i++) {
                        idx[i] = i;
                    }
                }

                const int mpow = merge_ratio * merge_ratio;
                std::vector<int> positions(n_pos * 4);

                int ptr = 0;
                for (int y = 0; y < iph; y += merge_ratio) {
                    for (int x = 0; x < ipw; x += merge_ratio) {
                        for (int dy = 0; dy < 2; dy++) {
                            for (int dx = 0; dx < 2; dx++) {
                                auto remap = idx[ptr / mpow];
                                remap = (remap * mpow) + (ptr % mpow);

                                positions[                  remap] = y + dy;
                                positions[    num_patches + remap] = x + dx;
                                positions[2 * num_patches + remap] = y + dy;
                                positions[3 * num_patches + remap] = x + dx;
                                ptr++;
                            }
                        }
                    }
                }

                set_input_i32("positions", positions);
            } break;
        case PROJECTOR_TYPE_PIXTRAL:
        case PROJECTOR_TYPE_KIMIVL:
        case PROJECTOR_TYPE_KIMIK25:
        case PROJECTOR_TYPE_LIGHTONOCR:
            {
                // set the 2D positions
                int n_patches_per_col = image_size_width / patch_size;
                std::vector<int> pos_data(n_pos);
                // dimension H
                for (int i = 0; i < n_pos; i++) {
                    pos_data[i] = i / n_patches_per_col;
                }
                set_input_i32("pos_h", pos_data);
                // dimension W
                for (int i = 0; i < n_pos; i++) {
                    pos_data[i] = i % n_patches_per_col;
                }
                set_input_i32("pos_w", pos_data);
            } break;
        case PROJECTOR_TYPE_GLM_EDGE:
        {
            // llava and other models
            std::vector<int32_t> positions(n_pos);
            for (int i = 0; i < n_pos; i++) {
                positions[i] = i;
            }
            set_input_i32("positions", positions);
        } break;
        case PROJECTOR_TYPE_MLP:
        case PROJECTOR_TYPE_MLP_NORM:
        case PROJECTOR_TYPE_LDP:
        case PROJECTOR_TYPE_LDPV2:
            {
                // llava and other models
                std::vector<int32_t> positions(n_pos);
                for (int i = 0; i < n_pos; i++) {
                    positions[i] = i;
                }
                set_input_i32("positions", positions);

                // The patches vector is used to get rows to index into the embeds with;
                // we should skip dim 0 only if we have CLS to avoid going out of bounds
                // when retrieving the rows.
                int patch_offset = model.class_embedding ? 1 : 0;
                std::vector<int32_t> patches(num_patches);
                for (int i = 0; i < num_patches; i++) {
                    patches[i] = i + patch_offset;
                }
                set_input_i32("patches", patches);
            } break;
        case PROJECTOR_TYPE_GEMMA4A:
            {
                GGML_ASSERT(imgs.entries.size() == 1);
                const auto & img0 = imgs.entries.front();
                // Compute n_pos matching SSCP output: two stride-2 convs
                int n_pos = img0->nx;
                for (int i = 0; i < 2; i++) { n_pos = (n_pos - 1) / 2 + 1; }

                // Chunked local attention: blocked causal mask and RPE
                const int chunk_size   = 12;
                const int max_past     = 12;
                const int context_size = chunk_size + max_past;
                const int num_blocks   = (n_pos + chunk_size - 1) / chunk_size;

                // Blocked causal attention mask: [context_size, chunk_size, num_blocks]
                {
                    std::vector<float> mask(context_size * chunk_size * num_blocks, -1e9f);
                    for (int b = 0; b < num_blocks; b++) {
                        for (int q = 0; q < chunk_size; q++) {
                            int gq = b * chunk_size + q;
                            for (int k = 0; k < context_size; k++) {
                                int gk = b * chunk_size - max_past + k;
                                if (gq < n_pos && gk >= 0 && gk < n_pos && gk <= gq && (gq - gk) < max_past) {
                                    mask[k + q * context_size + b * context_size * chunk_size] = 0.0f;
                                }
                            }
                        }
                    }
                    set_input_f32("kq_mask", mask);
                }

                // Sinusoidal RPE: 13 positions [12, 11, ..., 0]
                {
                    const int n_embd = ctx->model.hparams.n_embd;
                    const int num_timescales = n_embd / 2;
                    const float log_timescale_increment = logf(10000.0f) / std::max(num_timescales - 1, 1);
                    const int rpe_len = max_past + 1;
                    std::vector<float> pos_emb(n_embd * rpe_len, 0.0f);
                    for (int p = 0; p < rpe_len; p++) {
                        float position = (float)(max_past - p);
                        for (int i = 0; i < num_timescales; i++) {
                            float inv_ts = expf(-(float)i * log_timescale_increment);
                            float scaled = position * inv_ts;
                            pos_emb[p * n_embd + i]                 = sinf(scaled);
                            pos_emb[p * n_embd + i + num_timescales] = cosf(scaled);
                        }
                    }
                    set_input_f32("pos_emb", pos_emb);
                }
            } break;
        case PROJECTOR_TYPE_GEMMA4V:
        case PROJECTOR_TYPE_GEMMA4UV:
            {
                // (col, row) per patch, for the two learned position tables
                const int n_cols = image_size_width / patch_size;
                std::vector<int> pos_x(num_patches), pos_y(num_patches);
                for (int i = 0; i < num_patches; i++) {
                    pos_x[i] = i % n_cols;
                    pos_y[i] = i / n_cols;
                }
                set_input_i32("pos_x", pos_x);
                set_input_i32("pos_y", pos_y);
            } break;
        case PROJECTOR_TYPE_GEMMA3:
        case PROJECTOR_TYPE_GEMMA3NV:
        case PROJECTOR_TYPE_IDEFICS3:
        case PROJECTOR_TYPE_INTERNVL:
        case PROJECTOR_TYPE_QWEN2A:
        case PROJECTOR_TYPE_GLMA:
        case PROJECTOR_TYPE_ULTRAVOX:
        case PROJECTOR_TYPE_LFM2:
        case PROJECTOR_TYPE_VOXTRAL:
        case PROJECTOR_TYPE_MUSIC_FLAMINGO:
        case PROJECTOR_TYPE_JANUS_PRO:
        case PROJECTOR_TYPE_COGVLM:
            {
                // do nothing
            } break;
        case PROJECTOR_TYPE_DEEPSEEK_OCR2:
            {
                // Set Qwen2 encoder position IDs and attention mask
                // n_visual = (image_size / patch_size / 4)^2 (two stride-2 convs in neck)
                const int n_vis = (image_size_width / patch_size / 4) *
                                  (image_size_height / patch_size / 4);
                // Select query count: 256 for 1024x1024, 144 for 768x768
                const int n_qry = (n_vis == 144) ? 144 : 256;
                const int n_comb = n_vis + n_qry;

                // Position IDs: [0, 1, 2, ..., n_combined-1]
                std::vector<int32_t> positions(n_comb);
                for (int i = 0; i < n_comb; i++) {
                    positions[i] = i;
                }
                set_input_i32("v2_positions", positions);

                // Attention mask: [n_combined, n_combined] (ne[0]=KV, ne[1]=Q)
                // Values: 0 = attend, -FLT_MAX = block
                const float neg_inf = -std::numeric_limits<float>::max();
                std::vector<float> mask(n_comb * n_comb, neg_inf);

                // Visual tokens (q=0..n_vis-1): attend to all visual tokens only
                for (int q = 0; q < n_vis; q++) {
                    for (int kv = 0; kv < n_vis; kv++) {
                        mask[q * n_comb + kv] = 0.0f;
                    }
                    // Visual tokens do NOT attend to query tokens (mask stays -inf)
                }

                // Query tokens (q=n_vis..n_comb-1): attend to all visual tokens + causal among queries
                for (int q = n_vis; q < n_comb; q++) {
                    // Attend to all visual tokens
                    for (int kv = 0; kv < n_vis; kv++) {
                        mask[q * n_comb + kv] = 0.0f;
                    }
                    // Causal among query tokens: attend to query[0..q-n_vis]
                    for (int kv = n_vis; kv <= q; kv++) {
                        mask[q * n_comb + kv] = 0.0f;
                    }
                }
                set_input_f32("v2_mask", mask);

                // === SAM relative position bias: gather rel_pos tables ===
                // Global blocks: gather into [d_head, n_patches, n_patches] (full spatial)
                // Windowed blocks: gather into [d_head, ws, ws] (window-local, ws=14)
                const int n_sam_blocks = (int)model.sam_layers.size();
                const int sam_d_head = hparams.n_embd / hparams.n_head; // 64
                const int n_patches_h = image_size_height / patch_size; // n_patches_y
                const int n_patches_w = image_size_width  / patch_size; // n_patches_x
                const int sam_ws = 14; // SAM ViT-B window size

                for (int il = 0; il < n_sam_blocks; ++il) {
                    const auto & layer = model.sam_layers[il];
                    const bool is_global = model.sam_global_attn_indexes.count(il) > 0;
                    const int S_h = is_global ? n_patches_h : sam_ws;
                    const int S_w = is_global ? n_patches_w : sam_ws;

                    // Process both height (k_norm=rel_pos_h) and width (q_norm=rel_pos_w)
                    struct { ggml_tensor * weight; int S; const char * name_fmt; } dims[2] = {
                        { layer.k_norm, S_h, "sam_Rh_%d" },  // rel_pos_h
                        { layer.q_norm, S_w, "sam_Rw_%d" },  // rel_pos_w
                    };

                    for (int dim = 0; dim < 2; dim++) {
                        ggml_tensor * rel_pos_w_tensor = dims[dim].weight;
                        const int S = dims[dim].S;
                        const int target_table_size = 2 * S - 1;
                        const int src_table_size = (int)rel_pos_w_tensor->ne[1];
                        // rel_pos weight shape: [d_head, table_size] (ne[0]=d_head, ne[1]=table_size)

                        // Read weight data into F32 buffer
                        std::vector<float> rel_data(sam_d_head * src_table_size);
                        if (rel_pos_w_tensor->type == GGML_TYPE_F32) {
                            ggml_backend_tensor_get(rel_pos_w_tensor, rel_data.data(), 0, ggml_nbytes(rel_pos_w_tensor));
                        } else if (rel_pos_w_tensor->type == GGML_TYPE_F16) {
                            std::vector<ggml_fp16_t> rel_f16(sam_d_head * src_table_size);
                            ggml_backend_tensor_get(rel_pos_w_tensor, rel_f16.data(), 0, ggml_nbytes(rel_pos_w_tensor));
                            ggml_fp16_to_fp32_row(rel_f16.data(), rel_data.data(), sam_d_head * src_table_size);
                        } else {
                            GGML_ABORT("Unsupported rel_pos type: %d", rel_pos_w_tensor->type);
                        }

                        // Interpolate if table size doesn't match target (e.g., windowed 27 → global 127)
                        std::vector<float> rel_interp;
                        const float * rel_src = rel_data.data();
                        if (src_table_size != target_table_size) {
                            rel_interp.resize(sam_d_head * target_table_size);
                            for (int d = 0; d < sam_d_head; d++) {
                                // Linear interpolation of row d from src_table_size → target_table_size
                                const float * src_row = rel_data.data() + d; // column-major: stride = d_head
                                float * dst_row = rel_interp.data() + d;
                                for (int t = 0; t < target_table_size; t++) {
                                    // Map target index to source coordinate
                                    float src_coord = (float)t * (src_table_size - 1) / (target_table_size - 1);
                                    int src_lo = (int)src_coord;
                                    int src_hi = std::min(src_lo + 1, src_table_size - 1);
                                    float frac = src_coord - src_lo;
                                    // Column-major access: [d, idx] = data[d + idx * d_head]
                                    float val = (1.0f - frac) * src_row[src_lo * sam_d_head]
                                              +         frac  * src_row[src_hi * sam_d_head];
                                    dst_row[t * sam_d_head] = val;
                                }
                            }
                            rel_src = rel_interp.data();
                        }

                        // Gather by relative coordinate index into [d_head, S, S] table
                        // Output layout (column-major): gathered[d + qi * d_head + ki * d_head * S]
                        // where qi = query index, ki = key index
                        std::vector<float> gathered(sam_d_head * S * S);
                        for (int qi = 0; qi < S; qi++) {
                            for (int ki = 0; ki < S; ki++) {
                                int rel_idx = qi - ki + S - 1; // relative index in [0, 2*S-2]
                                for (int d = 0; d < sam_d_head; d++) {
                                    // Source: rel_src[d + rel_idx * d_head] (column-major)
                                    // Dest:   gathered[d + qi * d_head + ki * d_head * S]
                                    gathered[d + qi * sam_d_head + ki * sam_d_head * S] =
                                        rel_src[d + rel_idx * sam_d_head];
                                }
                            }
                        }

                        set_input_f32(string_format(dims[dim].name_fmt, il).c_str(), gathered);
                    }
                }
            } break;
        case PROJECTOR_TYPE_LLAMA4:
            {
                // set the 2D positions
                int n_patches_per_col = image_size_width / patch_size;
                std::vector<int> pos_data(num_patches + 1, 0); // +1 for the [CLS] token
                // last pos is always kept 0, it's for CLS
                // dimension H
                for (int i = 0; i < num_patches; i++) {
                    pos_data[i] = (i / n_patches_per_col) + 1;
                }
                set_input_i32("pos_h", pos_data);
                // dimension W
                for (int i = 0; i < num_patches; i++) {
                    pos_data[i] = (i % n_patches_per_col) + 1;
                }
                set_input_i32("pos_w", pos_data);
            } break;
        case PROJECTOR_TYPE_LFM2A:
            {
                GGML_ASSERT(imgs.entries.size() == 1);
                const auto n_frames = clip_n_output_tokens(ctx, imgs.entries.front().get());

                auto d_model = 512;
                auto seq_len = n_frames * 2 - 1;
                std::vector<float> pos_emb(d_model*seq_len);
                std::vector<double> inv_freq(d_model / 2);
                for (size_t i = 0; i < inv_freq.size(); ++i) {
                    inv_freq[i] = std::exp(-(std::log(10000.0) / (float)d_model) * (2.0f * (float)(i)));
                }
                for (int64_t pos = 0; pos < seq_len; ++pos) {
                    for (size_t i = 0; i < inv_freq.size(); ++i) {
                        const float ang = (n_frames - pos - 1) * inv_freq[i];
                        pos_emb[pos*d_model + 2*i + 0] = sinf(ang);  // even
                        pos_emb[pos*d_model + 2*i + 1] = cosf(ang);  // odd
                    }
                }
                set_input_f32("pos_emb", pos_emb);
            } break;
        default:
            GGML_ABORT("Unknown projector type");
    }

    // ggml_backend_cpu_set_n_threads(ctx->backend_cpu, n_threads);
    ggml_backend_dev_t dev = ggml_backend_get_device(ctx->backend_cpu);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg) {
        auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
        if (ggml_backend_set_n_threads_fn) {
            ggml_backend_set_n_threads_fn(ctx->backend_cpu, n_threads);
        }
    }

    // Sync GPU backend before compute to surface any stale async errors from prior ops
    // (e.g. from LLM inference). This prevents deferred errors from causing vision encode failures.
    if (ctx->backend && ctx->backend != ctx->backend_cpu) {
        ggml_backend_synchronize(ctx->backend);
    }

    auto status = ggml_backend_sched_graph_compute(ctx->sched.get(), gf);
    if (status != GGML_STATUS_SUCCESS) {
        LOG_ERR("%s: ggml_backend_sched_graph_compute failed with error %d\n", __func__, status);
        return false;
    }

    // the last node is the embedding tensor
    ggml_tensor * embeddings = ggml_graph_node(gf, -1);

    // sanity check (only support batch size of 1 for now)
    const int n_tokens_out = embeddings->ne[1];
    const int expected_n_tokens_out = clip_n_output_tokens(ctx, imgs.entries[0].get());
    if (n_tokens_out != expected_n_tokens_out) {
        LOG_ERR("%s: expected output %d tokens, got %d\n", __func__, expected_n_tokens_out, n_tokens_out);
        GGML_ABORT("Invalid number of output tokens");
    }

    // copy the embeddings to the location passed by the user
    if (vec != nullptr) {
        ggml_backend_tensor_get(embeddings, vec, 0, ggml_nbytes(embeddings));
    }

    // Debug: dump final embeddings if MTMD_DEBUG_EMBEDDINGS is set
    if (std::getenv("MTMD_DEBUG_EMBEDDINGS") != nullptr) {
        const int64_t n_embd = embeddings->ne[0];
        const int64_t n_tokens = embeddings->ne[1];
        std::vector<float> emb_data(n_embd * n_tokens);
        ggml_backend_tensor_get(embeddings, emb_data.data(), 0, ggml_nbytes(embeddings));

        LOG_INF("\n=== MTMD_DEBUG_EMBEDDINGS ===\n");
        LOG_INF("Shape: [%lld, %lld]\n", (long long)n_embd, (long long)n_tokens);

        // Print first few values of first token
        LOG_INF("Token 0 (first 16 values): ");
        for (int i = 0; i < std::min((int64_t)16, n_embd); i++) {
            LOG_INF("%.6f ", emb_data[i]);
        }
        LOG_INF("\n");

        // Print last few values of first token
        if (n_embd > 16) {
            LOG_INF("Token 0 (last 16 values):  ");
            for (int64_t i = n_embd - 16; i < n_embd; i++) {
                LOG_INF("%.6f ", emb_data[i]);
            }
            LOG_INF("\n");
        }

        // Compute and print statistics
        float sum = 0.0f, sum_sq = 0.0f, min_val = emb_data[0], max_val = emb_data[0];
        for (size_t i = 0; i < emb_data.size(); i++) {
            sum += emb_data[i];
            sum_sq += emb_data[i] * emb_data[i];
            min_val = std::min(min_val, emb_data[i]);
            max_val = std::max(max_val, emb_data[i]);
        }
        float mean = sum / emb_data.size();
        float variance = (sum_sq / emb_data.size()) - (mean * mean);
        LOG_INF("Stats: mean=%.6f, std=%.6f, min=%.6f, max=%.6f, sum=%.6f\n",
                mean, sqrtf(variance), min_val, max_val, sum);

        // Dump intermediate tensors if they were marked as output
        auto dump_tensor_direct = [](ggml_tensor * t) {
            if (!t) return;
            int64_t n = ggml_nelements(t);

            // Convert any type to F32 for stats
            size_t raw_size = ggml_nbytes(t);
            std::vector<uint8_t> raw(raw_size);
            ggml_backend_tensor_get(t, raw.data(), 0, raw_size);

            std::vector<float> data(n);
            if (t->type == GGML_TYPE_F32) {
                memcpy(data.data(), raw.data(), n * sizeof(float));
            } else {
                const struct ggml_type_traits * traits = ggml_get_type_traits(t->type);
                if (traits && traits->to_float) {
                    traits->to_float(raw.data(), data.data(), n);
                } else {
                    LOG_INF("  %s: shape=[%lld,%lld,%lld,%lld] type=%d (no to_float, skip)\n",
                        t->name, (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3], t->type);
                    return;
                }
            }

            double dsum = 0, dsum_sq = 0;
            float dmin = data[0], dmax = data[0];
            for (int64_t i = 0; i < n; i++) {
                dsum += data[i]; dsum_sq += (double)data[i] * data[i];
                dmin = std::min(dmin, data[i]); dmax = std::max(dmax, data[i]);
            }
            double dmean = dsum / n;
            double dvar = (dsum_sq / n) - (dmean * dmean);
            LOG_INF("  %s: shape=[%lld,%lld,%lld,%lld] type=%d mean=%.6f std=%.6f min=%.6f max=%.6f\n",
                t->name, (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3],
                t->type, (float)dmean, (float)sqrt(dvar), dmin, dmax);
            LOG_INF("    first 16: ");
            for (int i = 0; i < std::min((int64_t)16, n); i++) LOG_INF("%.6f ", data[i]);
            LOG_INF("\n");
        };
        // Dump all output-flagged intermediate tensors (nodes only — leaves not iterable)
        for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
            ggml_tensor * node = ggml_graph_node(gf, i);
            if ((node->flags & GGML_TENSOR_FLAG_OUTPUT) && node != embeddings) {
                dump_tensor_direct(node);
                // Save named tensors to binary files for cross-validation
                if (node->name[0] != '\0') {
                    std::string fname = std::string("/tmp/ggml_dump_") + node->name + ".bin";
                    int64_t n = ggml_nelements(node);
                    std::vector<float> fdata(n);
                    if (node->type == GGML_TYPE_F32) {
                        ggml_backend_tensor_get(node, fdata.data(), 0, n * sizeof(float));
                    } else {
                        std::vector<uint8_t> tmp(ggml_nbytes(node));
                        ggml_backend_tensor_get(node, tmp.data(), 0, ggml_nbytes(node));
                        const struct ggml_type_traits * tt = ggml_get_type_traits(node->type);
                        if (tt && tt->to_float) tt->to_float(tmp.data(), fdata.data(), n);
                    }
                    FILE * f = fopen(fname.c_str(), "wb");
                    if (f) {
                        fwrite(fdata.data(), sizeof(float), n, f);
                        fclose(f);
                        LOG_INF("    saved %lld floats to %s\n", (long long)n, fname.c_str());
                    }
                }
            }
        }

        LOG_INF("=== END MTMD_DEBUG_EMBEDDINGS ===\n\n");
    }

    return true;
}

int clip_n_mmproj_embd(const struct clip_ctx * ctx) {
    switch (ctx->model.proj_type) {
        case PROJECTOR_TYPE_LDP:
            return ctx->model.mm_model_block_1_block_2_1_b->ne[0];
        case PROJECTOR_TYPE_LDPV2:
            return ctx->model.mm_model_peg_0_b->ne[0];
        case PROJECTOR_TYPE_MLP:
        case PROJECTOR_TYPE_PIXTRAL:
        case PROJECTOR_TYPE_LIGHTONOCR:
            return ctx->model.mm_2_w->ne[1];
        case PROJECTOR_TYPE_MLP_NORM:
            return ctx->model.mm_3_b->ne[0];
        case PROJECTOR_TYPE_MINICPMV:
            return ctx->model.mm_model_proj->ne[0];
        case PROJECTOR_TYPE_GLM_EDGE:
            return ctx->model.mm_model_mlp_3_w->ne[1];
        case PROJECTOR_TYPE_QWEN2VL:
        case PROJECTOR_TYPE_QWEN25VL:
        case PROJECTOR_TYPE_JANUS_PRO:
        case PROJECTOR_TYPE_YOUTUVL:
        case PROJECTOR_TYPE_DOTS_OCR:
            return ctx->model.mm_1_b->ne[0];
        case PROJECTOR_TYPE_QWEN3VL:
        case PROJECTOR_TYPE_QWEN4VL:
            // main path + deepstack paths
            return ctx->model.mm_1_b->ne[0] * (1 + ctx->model.n_deepstack_layers);
        case PROJECTOR_TYPE_GEMMA3:
        case PROJECTOR_TYPE_GEMMA3NV:
            return ctx->model.mm_input_proj_w->ne[0];
        case PROJECTOR_TYPE_GEMMA4A:
        case PROJECTOR_TYPE_GEMMA4V:
        case PROJECTOR_TYPE_GEMMA4UV:
            // ne[1], not ne[0]: this projection is stored [n_embd, n_out] and
            // is applied without the transpose the gemma3 path does. Upstream
            // shipped this arm missing once (llama.cpp #24084) and it aborts at
            // warmup, before any image is ever seen.
            return ctx->model.mm_input_proj_w->ne[1];
        case PROJECTOR_TYPE_GEMMA4UA:
            // The audio projection is stored the same [n_embd, n_out] way, but
            // the hparams.projection_dim (3840) is what the server sizes its
            // buffers from -- upstream uses the constant because the file
            // carries no ambiguity.
            return ctx->model.hparams.projection_dim;
        case PROJECTOR_TYPE_IDEFICS3:
            return ctx->model.projection->ne[1];
        case PROJECTOR_TYPE_ULTRAVOX:
        case PROJECTOR_TYPE_VOXTRAL:
        case PROJECTOR_TYPE_MUSIC_FLAMINGO:
            return ctx->model.mm_2_w->ne[1];
        case PROJECTOR_TYPE_INTERNVL:
            return ctx->model.mm_3_w->ne[1];
        case PROJECTOR_TYPE_LLAMA4:
            return ctx->model.mm_model_proj->ne[1];
        case PROJECTOR_TYPE_QWEN2A:
            return ctx->model.mm_fc_w->ne[1];
        case PROJECTOR_TYPE_GLMA:
            return ctx->model.mm_2_w->ne[1];
        case PROJECTOR_TYPE_LFM2:
        case PROJECTOR_TYPE_KIMIVL:
        case PROJECTOR_TYPE_PADDLEOCR:
        case PROJECTOR_TYPE_KIMIK25:
            return ctx->model.mm_2_w->ne[1];
        case PROJECTOR_TYPE_COGVLM:
            return ctx->model.mm_4h_to_h_w->ne[1];
        case PROJECTOR_TYPE_LFM2A:
            return ctx->model.position_embeddings->ne[0];
        case PROJECTOR_TYPE_GLM_OCR:
        case PROJECTOR_TYPE_GLM4V:
            return ctx->model.mm_ffn_down_w->ne[1];
        case PROJECTOR_TYPE_DEEPSEEK_OCR2:
            return ctx->model.mm_0_b->ne[0];
        default:
            GGML_ABORT("Unknown projector type");
    }
}

int clip_is_minicpmv(const struct clip_ctx * ctx) {
    // TODO: remove this function
    if (ctx->proj_type() == PROJECTOR_TYPE_MINICPMV) {
        return ctx->model.hparams.minicpmv_version;
    }
    return 0;
}

bool clip_is_glm(const struct clip_ctx * ctx) {
    // TODO: remove this function
    return ctx->proj_type() == PROJECTOR_TYPE_GLM_EDGE;
}

bool clip_is_llava(const struct clip_ctx * ctx) {
    return ctx->model.hparams.has_llava_projector;
}

bool clip_has_vision_encoder(const struct clip_ctx * ctx) {
    return ctx->model.modality == CLIP_MODALITY_VISION;
}

bool clip_has_audio_encoder(const struct clip_ctx * ctx) {
    return ctx->model.modality == CLIP_MODALITY_AUDIO;
}

bool clip_has_whisper_encoder(const struct clip_ctx * ctx) {
    switch (ctx->proj_type()) {
        case PROJECTOR_TYPE_ULTRAVOX:
        case PROJECTOR_TYPE_QWEN2A:
        case PROJECTOR_TYPE_GLMA:
        case PROJECTOR_TYPE_VOXTRAL:
        case PROJECTOR_TYPE_MUSIC_FLAMINGO:
            return true;
        default:
            return false;
    }
}

bool clip_encode_float_image (struct clip_ctx * ctx, int n_threads, float * img, int h, int w, float * vec) {
    clip_image_f32 clip_img;
    clip_img.buf.resize(h * w * 3);
    for (int i = 0; i < h*w*3; i++)
    {
        clip_img.buf[i] = img[i];
    }
    clip_img.nx = w;
    clip_img.ny = h;
    clip_image_encode(ctx, n_threads, &clip_img, vec);
    return true;
}

//
// API used internally with mtmd
//

projector_type clip_get_projector_type(const struct clip_ctx * ctx) {
    return ctx->proj_type();
}

void clip_image_f32_batch_add_mel(struct clip_image_f32_batch * batch, int n_mel, int n_frames, float * mel) {
    clip_image_f32 * audio = new clip_image_f32;
    audio->nx = n_frames;
    audio->ny = n_mel;
    audio->buf.resize(n_frames * n_mel);
    std::memcpy(audio->buf.data(), mel, n_frames * n_mel * sizeof(float));

    batch->entries.push_back(clip_image_f32_ptr(audio));
    batch->is_audio = true;
}

const clip_hparams * clip_get_hparams(const struct clip_ctx * ctx) {
    return &ctx->model.hparams;
}

//
// API for debugging
//
void clip_debug_encode(clip_ctx * ctx, int h, int w, float fill_value) {
    clip_image_f32 img;
    img.nx = w;
    img.ny = h;
    img.buf.resize(h * w * 3);
    for (int i = 0; i < h * w * 3; i++) {
        img.buf[i] = static_cast<float>(fill_value);
    }
    clip_image_encode(ctx, 1, &img, nullptr);
    GGML_ASSERT(img.buf.empty() && "expected, always stop here");
}

//
// LoRA adapter API
//

void clip_set_lora(struct clip_ctx * ctx, llama_adapter_lora * lora, float scale) {
    ctx->lora = lora;
    ctx->lora_scale = scale;
}

llama_adapter_lora * clip_get_lora(const struct clip_ctx * ctx) {
    return ctx->lora;
}

llama_adapter_lora * clip_adapter_lora_create(
        struct clip_ctx * ctx,
        int rank,
        float alpha,
        const char ** target_modules,
        int n_target_modules,
        ggml_backend_buffer_type_t buft) {
    LOG_INF("%s: creating vision LoRA adapter with rank=%d, alpha=%.1f\n", __func__, rank, alpha);

    if (rank <= 0) {
        LOG_ERR("%s: rank must be positive, got %d\n", __func__, rank);
        return nullptr;
    }

    llama_adapter_lora * adapter = new llama_adapter_lora();
    adapter->alpha = (alpha <= 0.0f) ? (float) rank : alpha;

    // Use provided buffer type, or fall back to CPU
    ggml_backend_buffer_type_t alloc_buft = buft;
    if (!alloc_buft) {
        auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!cpu_dev) {
            LOG_ERR("%s: no CPU backend found\n", __func__);
            delete adapter;
            return nullptr;
        }
        alloc_buft = ggml_backend_dev_buffer_type(cpu_dev);
    }

    // Collect all weight tensors from the clip model
    std::vector<ggml_tensor *> all_tensors;
    const clip_model & m = ctx->model;
    for (int il = 0; il < (int)m.layers.size(); il++) {
        const auto & layer = m.layers[il];
        // attention weights
        if (layer.q_w)      all_tensors.push_back(layer.q_w);
        if (layer.k_w)      all_tensors.push_back(layer.k_w);
        if (layer.v_w)      all_tensors.push_back(layer.v_w);
        if (layer.o_w)      all_tensors.push_back(layer.o_w);
        if (layer.qkv_w)    all_tensors.push_back(layer.qkv_w);
        // FFN weights
        if (layer.ff_up_w)   all_tensors.push_back(layer.ff_up_w);
        if (layer.ff_gate_w) all_tensors.push_back(layer.ff_gate_w);
        if (layer.ff_down_w) all_tensors.push_back(layer.ff_down_w);
    }
    // NOTE: projector weights (mm_0_w, mm_2_w) are intentionally excluded.
    // build_lora_mm is not called on projector matmuls, so LoRA pairs for
    // those weights would never participate in the graph.

    // Filter by target_modules using dot-delimited segment matching to avoid
    // false positives (e.g. "attn_q" must not match "attn_qkv").
    std::vector<std::pair<std::string, ggml_tensor *>> targets;
    for (auto * tensor : all_tensors) {
        if (ggml_n_dims(tensor) < 2) continue;

        std::string name(tensor->name);
        if (target_modules != nullptr && n_target_modules > 0) {
            bool matched = false;
            for (int i = 0; i < n_target_modules; i++) {
                // Match as ".target." segment to prevent substring false positives
                std::string needle = std::string(".") + target_modules[i] + ".";
                if (name.find(needle) != std::string::npos) {
                    matched = true;
                    break;
                }
            }
            if (!matched) continue;
        } else {
            // default: all 2D tensors with ne[1] > 1 that have "weight" but not "norm" or "embd"
            if (tensor->ne[1] <= 1) continue;
            if (name.find("weight") == std::string::npos) continue;
            if (name.find("norm") != std::string::npos) continue;
            if (name.find("embd") != std::string::npos) continue;
        }
        targets.push_back({name, tensor});
    }

    if (targets.empty()) {
        LOG_WRN("%s: no matching tensors found for vision LoRA\n", __func__);
        delete adapter;
        return nullptr;
    }

    // create ggml context for LoRA tensors (2 tensors per target: A and B)
    const size_t n_lora_tensors = targets.size() * 2;
    ggml_init_params lora_params = {
        /*.mem_size   =*/ n_lora_tensors * ggml_tensor_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context * lora_ctx = ggml_init(lora_params);
    if (!lora_ctx) {
        LOG_ERR("%s: failed to allocate ggml context for vision LoRA tensors\n", __func__);
        delete adapter;
        return nullptr;
    }
    adapter->ctxs.emplace_back(lora_ctx);

    // create A/B tensor pairs
    for (const auto & it : targets) {
        const std::string & name = it.first;
        ggml_tensor * base_tensor = it.second;

        // A shape: [ne[0], rank] -- matches model weight input dim
        ggml_tensor * tensor_a = ggml_new_tensor_2d(lora_ctx, GGML_TYPE_F32, base_tensor->ne[0], rank);
        std::string name_a = name + ".lora_a";
        ggml_set_name(tensor_a, name_a.c_str());

        // B shape: [rank, ne[1]] -- matches model weight output dim
        ggml_tensor * tensor_b = ggml_new_tensor_2d(lora_ctx, GGML_TYPE_F32, rank, base_tensor->ne[1]);
        std::string name_b = name + ".lora_b";
        ggml_set_name(tensor_b, name_b.c_str());

        adapter->ab_map[name] = llama_adapter_lora_weight(tensor_a, tensor_b);
    }

    // allocate tensors on the specified buffer type
    ggml_backend_buffer_t lora_buf = ggml_backend_alloc_ctx_tensors_from_buft(lora_ctx, alloc_buft);
    if (!lora_buf) {
        LOG_ERR("%s: failed to allocate buffer for vision LoRA tensors\n", __func__);
        delete adapter;
        return nullptr;
    }
    adapter->bufs.emplace_back(lora_buf);

    // initialize tensor data: A with Kaiming uniform, B with zeros
    {
        std::mt19937 rng(42); // fixed seed for reproducibility
        const float bound = 1.0f / sqrtf((float) rank);
        std::uniform_real_distribution<float> dist(-bound, bound);

        for (const auto & it : adapter->ab_map) {
            ggml_tensor * a = it.second.a;
            ggml_tensor * b = it.second.b;

            // initialize A with Kaiming uniform
            {
                const size_t n_elem = ggml_nelements(a);
                std::vector<float> data(n_elem);
                for (size_t i = 0; i < n_elem; i++) {
                    data[i] = dist(rng);
                }
                ggml_backend_tensor_set(a, data.data(), 0, n_elem * sizeof(float));
            }

            // initialize B with zeros
            {
                const size_t n_elem = ggml_nelements(b);
                std::vector<float> data(n_elem, 0.0f);
                ggml_backend_tensor_set(b, data.data(), 0, n_elem * sizeof(float));
            }
        }
    }

    LOG_INF("%s: created %zu vision LoRA pairs (rank=%d, alpha=%.1f)\n",
            __func__, adapter->ab_map.size(), rank, adapter->alpha);

    return adapter;
}

// ---------------------------------------------------------------------------
// Vision LoRA backward step
// ---------------------------------------------------------------------------
//
// Re-runs the clip forward pass in training mode (with LoRA), constructs a
// proxy loss L = sum(output * embd_grad) whose gradient w.r.t. the output
// equals embd_grad (the LLM-side gradient), builds a backward graph, computes
// it, and applies SGD to LoRA A/B parameters.
//
// This gives true end-to-end gradient flow from LLM loss → vision encoder LoRA
// without unifying the clip and LLM compute graphs.
bool clip_backward_lora_step(
        clip_ctx * ctx,
        int n_threads,
        clip_image_f32 * img,
        const float * embd_grad,
        int n_output_tokens,
        float learning_rate) {

    if (!ctx->lora || !embd_grad) {
        return false;
    }

    // Create a batch with a copy of the image (batch takes ownership via unique_ptr)
    clip_image_f32_batch imgs;
    imgs.entries.emplace_back(new clip_image_f32(*img));

    if (!ctx->is_allocated) {
        // Need to do warmup to allocate backend buffers (reuse the imgs batch)
        clip_model_loader::warmup(*ctx, imgs);
    }

    // --- 1. Build forward graph in training mode ---

    ggml_backend_sched_reset(ctx->sched.get());
    ggml_cgraph * gf = clip_image_build_graph(ctx, imgs, /*training=*/true);

    // Get the output embeddings tensor (last node in graph)
    ggml_tensor * output = ggml_graph_node(gf, -1);

    // The ggml_context used for training is backed by buf_compute_meta_train
    // (set up during clip_graph constructor with training=true). We access it
    // via the graph: create new tensors using the SAME context.
    // Since ggml_new_tensor needs a context but we freed the clip_graph builder,
    // we create a small supplemental context for the proxy loss and backward.
    const size_t n_extra_meta = 256 * ggml_tensor_overhead() + ggml_graph_overhead();
    std::vector<uint8_t> buf_extra(n_extra_meta);
    struct ggml_init_params extra_params = {
        /*.mem_size   =*/ n_extra_meta,
        /*.mem_buffer =*/ buf_extra.data(),
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx_extra = ggml_init(extra_params);
    if (!ctx_extra) {
        LOG_ERR("%s: failed to allocate ggml context for backward graph\n", __func__);
        return false;
    }

    // --- 2. Create proxy loss: L = sum(output * embd_grad_tensor) ---
    const int64_t n_embd_out = output->ne[0];
    const int64_t n_tokens_out = output->ne[1];

    if (n_tokens_out != (int64_t)n_output_tokens) {
        LOG_ERR("%s: output token count mismatch: graph has %lld, expected %d\n",
                __func__, (long long)n_tokens_out, n_output_tokens);
        ggml_free(ctx_extra);
        return false;
    }

    // External gradient input tensor
    ggml_tensor * grad_inp = ggml_new_tensor_2d(ctx_extra, GGML_TYPE_F32, n_embd_out, n_tokens_out);
    ggml_set_name(grad_inp, "embd_grad");
    ggml_set_input(grad_inp);

    // Proxy loss = sum(output * grad_inp)
    // Element-wise multiply then reduce
    ggml_tensor * product = ggml_mul(ctx_extra, output, grad_inp);
    ggml_set_name(product, "proxy_product");
    ggml_tensor * loss = ggml_sum(ctx_extra, product);
    ggml_set_name(loss, "proxy_loss");
    loss->flags |= GGML_TENSOR_FLAG_LOSS;

    ggml_build_forward_expand(gf, loss);

    // --- 3. Mark LoRA A/B tensors as trainable parameters ---
    for (auto & [name, lw] : ctx->lora->ab_map) {
        lw.a->flags |= GGML_TENSOR_FLAG_PARAM;
        lw.b->flags |= GGML_TENSOR_FLAG_PARAM;
    }

    // --- 4. Build backward graph ---
    // Collect grad_accs (one per node: PARAM nodes get gradient accumulators,
    // other nodes get nullptr)
    const int n_nodes = ggml_graph_n_nodes(gf);
    std::vector<ggml_tensor *> grad_accs(n_nodes, nullptr);
    for (int i = 0; i < n_nodes; i++) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->flags & GGML_TENSOR_FLAG_PARAM) {
            ggml_tensor * ga = ggml_dup_tensor(ctx_extra, node);
            ggml_set_name(ga, (std::string(node->name) + "_grad").c_str());
            ga->flags |= GGML_TENSOR_FLAG_OUTPUT;  // keep data alive after compute
            grad_accs[i] = ga;
        }
    }

    ggml_build_backward_expand(ctx_extra, gf, grad_accs.data(), GGML_TYPE_F32, nullptr);

    // --- 5. Allocate and set inputs ---
    bool ok = ggml_backend_sched_alloc_graph(ctx->sched.get(), gf);
    if (!ok) {
        LOG_ERR("%s: graph allocation failed (GPU OOM?)\n", __func__);
        // Clear PARAM flags
        for (auto & [name, lw] : ctx->lora->ab_map) {
            lw.a->flags &= ~GGML_TENSOR_FLAG_PARAM;
            lw.b->flags &= ~GGML_TENSOR_FLAG_PARAM;
        }
        ggml_free(ctx_extra);
        return false;
    }

    // Set image inputs (same approach as clip_image_batch_encode)
    {
        const auto & model   = ctx->model;
        const auto & hparams = model.hparams;
        const int image_size_width  = img->nx;
        const int image_size_height = img->ny;
        const int patch_size_   = hparams.patch_size;
        const int num_patches   = ((image_size_width / patch_size_) * (image_size_height / patch_size_));
        const int n_pos = num_patches + (model.class_embedding ? 1 : 0);

        auto get_inp_tensor = [&gf](const char * name) {
            ggml_tensor * inp = ggml_graph_get_tensor(gf, name);
            if (inp == nullptr) {
                GGML_ABORT("Failed to get tensor %s", name);
            }
            return inp;
        };

        auto set_input_f32 = [&get_inp_tensor](const char * name, std::vector<float> & values) {
            ggml_tensor * cur = get_inp_tensor(name);
            GGML_ASSERT(cur->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_nelements(cur) == (int64_t)values.size());
            ggml_backend_tensor_set(cur, values.data(), 0, ggml_nbytes(cur));
        };

        auto set_input_i32 = [&get_inp_tensor](const char * name, std::vector<int32_t> & values) {
            ggml_tensor * cur = get_inp_tensor(name);
            GGML_ASSERT(cur->type == GGML_TYPE_I32);
            GGML_ASSERT(ggml_nelements(cur) == (int64_t)values.size());
            ggml_backend_tensor_set(cur, values.data(), 0, ggml_nbytes(cur));
        };

        // Set pixel values
        {
            const int nx = img->nx;
            const int ny = img->ny;
            const int n = nx * ny;
            std::vector<float> inp_raw(3 * n);
            for (int y = 0; y < ny; y++) {
                for (int x = 0; x < nx; x++) {
                    size_t base_src = 3 * (y * nx + x);
                    size_t base_dst = y * nx + x;
                    inp_raw[          base_dst] = img->buf[base_src    ];
                    inp_raw[1 * n + base_dst] = img->buf[base_src + 1];
                    inp_raw[2 * n + base_dst] = img->buf[base_src + 2];
                }
            }
            set_input_f32("inp_raw", inp_raw);
        }

        // Set model-specific position inputs
        // For simplicity, handle the most common projector types.
        // Models that require complex position setups may need extension.
        switch (ctx->model.proj_type) {
            case PROJECTOR_TYPE_MLP:
            case PROJECTOR_TYPE_MLP_NORM:
            case PROJECTOR_TYPE_LDP:
            case PROJECTOR_TYPE_LDPV2:
                {
                    std::vector<int32_t> positions(n_pos);
                    for (int i = 0; i < n_pos; i++) {
                        positions[i] = i;
                    }
                    set_input_i32("positions", positions);

                    int patch_offset = model.class_embedding ? 1 : 0;
                    std::vector<int32_t> patches(num_patches);
                    for (int i = 0; i < num_patches; i++) {
                        patches[i] = i + patch_offset;
                    }
                    set_input_i32("patches", patches);
                } break;
            case PROJECTOR_TYPE_GLM_EDGE:
                {
                    std::vector<int32_t> positions(n_pos);
                    for (int i = 0; i < n_pos; i++) {
                        positions[i] = i;
                    }
                    set_input_i32("positions", positions);
                } break;
            case PROJECTOR_TYPE_GEMMA4V: // pos_x / pos_y are set in the arm above
            case PROJECTOR_TYPE_GEMMA4UV:
            case PROJECTOR_TYPE_GEMMA3:
            case PROJECTOR_TYPE_GEMMA3NV:
            case PROJECTOR_TYPE_IDEFICS3:
            case PROJECTOR_TYPE_INTERNVL:
            case PROJECTOR_TYPE_JANUS_PRO:
            case PROJECTOR_TYPE_COGVLM:
            case PROJECTOR_TYPE_LFM2:
                // These projectors have no additional position inputs
                break;
            case PROJECTOR_TYPE_PIXTRAL:
            case PROJECTOR_TYPE_KIMIVL:
            case PROJECTOR_TYPE_KIMIK25:
            case PROJECTOR_TYPE_LIGHTONOCR:
                {
                    int n_patches_per_col = image_size_width / patch_size_;
                    std::vector<int> pos_data(n_pos);
                    for (int i = 0; i < n_pos; i++) {
                        pos_data[i] = i / n_patches_per_col;
                    }
                    set_input_i32("pos_h", pos_data);
                    for (int i = 0; i < n_pos; i++) {
                        pos_data[i] = i % n_patches_per_col;
                    }
                    set_input_i32("pos_w", pos_data);
                } break;
            default:
                LOG_ERR("%s: unsupported projector type %d for vision LoRA backward pass\n"
                        "%s: supported types: MLP, MLP_NORM, LDP, LDPV2, GLM_EDGE, GEMMA3, GEMMA3NV,\n"
                        "%s: IDEFICS3, INTERNVL, JANUS_PRO, COGVLM, LFM2, PIXTRAL, KIMIVL, KIMIK25, LIGHTONOCR\n",
                        __func__, (int)ctx->model.proj_type, __func__, __func__);
                for (auto & [name, lw] : ctx->lora->ab_map) {
                    lw.a->flags &= ~GGML_TENSOR_FLAG_PARAM;
                    lw.b->flags &= ~GGML_TENSOR_FLAG_PARAM;
                }
                ggml_free(ctx_extra);
                return false;
        }
    }

    // Set the external gradient input
    ggml_backend_tensor_set(grad_inp, embd_grad, 0,
                            n_tokens_out * n_embd_out * sizeof(float));

    // Initialize gradient accumulators to zero, loss grad to 1
    for (int i = 0; i < n_nodes; i++) {
        if (grad_accs[i]) {
            ggml_set_zero(grad_accs[i]);
        }
    }
    // The loss gradient seed is set to 1.0 by ggml_build_backward_expand

    // --- 6. Compute forward + backward ---
    {
        ggml_backend_dev_t dev = ggml_backend_get_device(ctx->backend_cpu);
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        if (reg) {
            auto ggml_backend_set_n_threads_fn =
                (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
            if (ggml_backend_set_n_threads_fn) {
                ggml_backend_set_n_threads_fn(ctx->backend_cpu, n_threads);
            }
        }

        // Sync GPU backend before compute to clear stale async errors
        if (ctx->backend && ctx->backend != ctx->backend_cpu) {
            ggml_backend_synchronize(ctx->backend);
        }

        auto status = ggml_backend_sched_graph_compute(ctx->sched.get(), gf);
        if (status != GGML_STATUS_SUCCESS) {
            LOG_ERR("%s: graph compute failed with error %d\n", __func__, (int)status);
            for (auto & [name, lw] : ctx->lora->ab_map) {
                lw.a->flags &= ~GGML_TENSOR_FLAG_PARAM;
                lw.b->flags &= ~GGML_TENSOR_FLAG_PARAM;
            }
            ggml_free(ctx_extra);
            return false;
        }
    }

    // --- 7. Extract LoRA gradients, clip, and apply SGD ---
    // First pass: compute global gradient norm for gradient clipping
    const float max_grad_norm = 1.0f;
    float grad_norm_sq = 0.0f;

    // Collect all gradient data for norm computation and SGD
    struct lora_grad_pair {
        llama_adapter_lora_weight * lw;
        ggml_tensor * grad_a;
        ggml_tensor * grad_b;
    };
    std::vector<lora_grad_pair> grad_pairs;
    grad_pairs.reserve(ctx->lora->ab_map.size());

    for (auto & [name, lw] : ctx->lora->ab_map) {
        ggml_tensor * grad_a = ggml_graph_get_grad_acc(gf, lw.a);
        ggml_tensor * grad_b = ggml_graph_get_grad_acc(gf, lw.b);
        if (!grad_a || !grad_b) {
            continue;
        }
        grad_pairs.push_back({&lw, grad_a, grad_b});

        // Accumulate squared gradient norm
        const size_t na = ggml_nelements(lw.a);
        const size_t nb = ggml_nelements(lw.b);
        std::vector<float> ga(na), gb(nb);
        ggml_backend_tensor_get(grad_a, ga.data(), 0, na * sizeof(float));
        ggml_backend_tensor_get(grad_b, gb.data(), 0, nb * sizeof(float));
        for (size_t i = 0; i < na; i++) { grad_norm_sq += ga[i] * ga[i]; }
        for (size_t i = 0; i < nb; i++) { grad_norm_sq += gb[i] * gb[i]; }
    }

    // Compute gradient clipping scale
    const float grad_norm = sqrtf(grad_norm_sq);
    const float clip_scale = (grad_norm > max_grad_norm) ? (max_grad_norm / grad_norm) : 1.0f;
    if (grad_norm > max_grad_norm) {
        LOG_DBG("%s: gradient norm %.4f exceeds max %.4f, clipping by %.4f\n",
                __func__, (double)grad_norm, (double)max_grad_norm, (double)clip_scale);
    }

    // Second pass: apply clipped SGD update
    int n_updated = 0;
    for (auto & gp : grad_pairs) {
        const size_t na = ggml_nelements(gp.lw->a);
        const size_t nb = ggml_nelements(gp.lw->b);
        std::vector<float> ga(na), gb(nb), pa(na), pb(nb);

        ggml_backend_tensor_get(gp.grad_a, ga.data(), 0, na * sizeof(float));
        ggml_backend_tensor_get(gp.grad_b, gb.data(), 0, nb * sizeof(float));
        ggml_backend_tensor_get(gp.lw->a,  pa.data(), 0, na * sizeof(float));
        ggml_backend_tensor_get(gp.lw->b,  pb.data(), 0, nb * sizeof(float));

        // SGD update with gradient clipping: param -= lr * clip_scale * grad
        const float effective_lr = learning_rate * clip_scale;
        for (size_t i = 0; i < na; i++) { pa[i] -= effective_lr * ga[i]; }
        for (size_t i = 0; i < nb; i++) { pb[i] -= effective_lr * gb[i]; }

        // Write updated parameters back
        ggml_backend_tensor_set(gp.lw->a, pa.data(), 0, na * sizeof(float));
        ggml_backend_tensor_set(gp.lw->b, pb.data(), 0, nb * sizeof(float));
        n_updated++;
    }

    // --- 8. Cleanup ---
    // Clear PARAM flags (they belong to the LoRA adapter, not a training graph)
    for (auto & [name, lw] : ctx->lora->ab_map) {
        lw.a->flags &= ~GGML_TENSOR_FLAG_PARAM;
        lw.b->flags &= ~GGML_TENSOR_FLAG_PARAM;
    }

    ggml_free(ctx_extra);

    LOG_DBG("%s: updated %d/%zu LoRA pairs (lr=%.2e)\n",
            __func__, n_updated, ctx->lora->ab_map.size(), (double)learning_rate);

    return true;
}

// ---------------------------------------------------------------------------
// Full finetune backward step: update ALL ViT weights using gradient bridge
// ---------------------------------------------------------------------------
//
// Same proxy-loss approach as clip_backward_lora_step, but marks all model
// weights as trainable parameters and uses AdamW with persistent momentum.
//
bool clip_backward_full_step(
        clip_ctx * ctx,
        int n_threads,
        clip_image_f32 * img,
        const float * embd_grad,
        int n_output_tokens,
        float learning_rate) {

    if (!embd_grad) {
        return false;
    }

    // Create a batch with a copy of the image (batch takes ownership via unique_ptr)
    clip_image_f32_batch imgs;
    imgs.entries.emplace_back(new clip_image_f32(*img));

    if (!ctx->is_allocated) {
        // Need to do warmup to allocate backend buffers (reuse the imgs batch)
        clip_model_loader::warmup(*ctx, imgs);
    }

    // --- 1. Build forward graph in training mode ---

    ggml_backend_sched_reset(ctx->sched.get());
    ggml_cgraph * gf = clip_image_build_graph(ctx, imgs, /*training=*/true);

    // Get the output embeddings tensor (last node in graph)
    ggml_tensor * output = ggml_graph_node(gf, -1);

    // Create a small supplemental context for the proxy loss and backward.
    const size_t n_extra_meta = 256 * ggml_tensor_overhead() + ggml_graph_overhead();
    std::vector<uint8_t> buf_extra(n_extra_meta);
    struct ggml_init_params extra_params = {
        /*.mem_size   =*/ n_extra_meta,
        /*.mem_buffer =*/ buf_extra.data(),
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx_extra = ggml_init(extra_params);
    if (!ctx_extra) {
        LOG_ERR("%s: failed to allocate ggml context for backward graph\n", __func__);
        return false;
    }

    // --- 2. Create proxy loss: L = sum(output * embd_grad_tensor) ---
    const int64_t n_embd_out = output->ne[0];
    const int64_t n_tokens_out = output->ne[1];

    if (n_tokens_out != (int64_t)n_output_tokens) {
        LOG_ERR("%s: output token count mismatch: graph has %lld, expected %d\n",
                __func__, (long long)n_tokens_out, n_output_tokens);
        ggml_free(ctx_extra);
        return false;
    }

    // External gradient input tensor
    ggml_tensor * grad_inp = ggml_new_tensor_2d(ctx_extra, GGML_TYPE_F32, n_embd_out, n_tokens_out);
    ggml_set_name(grad_inp, "embd_grad");
    ggml_set_input(grad_inp);

    // Proxy loss = sum(output * grad_inp)
    // Element-wise multiply then reduce
    ggml_tensor * product = ggml_mul(ctx_extra, output, grad_inp);
    ggml_set_name(product, "proxy_product");
    ggml_tensor * loss = ggml_sum(ctx_extra, product);
    ggml_set_name(loss, "proxy_loss");
    loss->flags |= GGML_TENSOR_FLAG_LOSS;

    ggml_build_forward_expand(gf, loss);

    // --- 3. Mark ALL model weights as trainable parameters ---
    std::vector<ggml_tensor *> param_tensors;

    auto mark_param = [&param_tensors](ggml_tensor * t) {
        if (t) {
            t->flags |= GGML_TENSOR_FLAG_PARAM;
            param_tensors.push_back(t);
        }
    };

    const auto & model = ctx->model;

    // Embeddings
    mark_param(model.class_embedding);
    mark_param(model.patch_embeddings_0);
    mark_param(model.patch_embeddings_1);
    mark_param(model.patch_bias);
    mark_param(model.position_embeddings);
    mark_param(model.norm_embd_w);
    mark_param(model.norm_embd_b);

    // Pre/post layer norms
    mark_param(model.pre_ln_w);
    mark_param(model.pre_ln_b);
    mark_param(model.post_ln_w);
    mark_param(model.post_ln_b);

    // Projection / multimodal connector
    mark_param(model.projection);
    mark_param(model.mm_fc_w);
    mark_param(model.mm_fc_b);
    mark_param(model.mm_0_w);
    mark_param(model.mm_0_b);
    mark_param(model.mm_1_w);
    mark_param(model.mm_1_b);
    mark_param(model.mm_2_w);
    mark_param(model.mm_2_b);
    mark_param(model.mm_3_w);
    mark_param(model.mm_3_b);
    mark_param(model.mm_4_w);
    mark_param(model.mm_4_b);
    mark_param(model.mm_ffn_up_w);
    mark_param(model.mm_ffn_up_b);
    mark_param(model.mm_ffn_gate_w);
    mark_param(model.mm_ffn_gate_b);
    mark_param(model.mm_ffn_down_w);
    mark_param(model.mm_ffn_down_b);
    mark_param(model.mm_post_norm_w);
    mark_param(model.mm_post_norm_b);
    mark_param(model.mm_input_norm_w);
    mark_param(model.mm_input_norm_b);

    // Per-layer weights
    for (const auto & layer : model.layers) {
        // Attention
        mark_param(layer.k_w);
        mark_param(layer.k_b);
        mark_param(layer.q_w);
        mark_param(layer.q_b);
        mark_param(layer.v_w);
        mark_param(layer.v_b);
        mark_param(layer.qkv_w);
        mark_param(layer.qkv_b);
        mark_param(layer.o_w);
        mark_param(layer.o_b);
        mark_param(layer.k_norm);
        mark_param(layer.q_norm);

        // LayerNorm 1
        mark_param(layer.ln_1_w);
        mark_param(layer.ln_1_b);

        // FFN
        mark_param(layer.ff_up_w);
        mark_param(layer.ff_up_b);
        mark_param(layer.ff_gate_w);
        mark_param(layer.ff_gate_b);
        mark_param(layer.ff_down_w);
        mark_param(layer.ff_down_b);

        // LayerNorm 2
        mark_param(layer.ln_2_w);
        mark_param(layer.ln_2_b);

        // Layer scale
        mark_param(layer.ls_1_w);
        mark_param(layer.ls_2_w);

        // Qwen3-VL deepstack merger
        mark_param(layer.deepstack_norm_w);
        mark_param(layer.deepstack_norm_b);
        mark_param(layer.deepstack_fc1_w);
        mark_param(layer.deepstack_fc1_b);
        mark_param(layer.deepstack_fc2_w);
        mark_param(layer.deepstack_fc2_b);
    }

    // --- 4. Build backward graph ---
    // Collect grad_accs (one per node: PARAM nodes get gradient accumulators,
    // other nodes get nullptr)
    const int n_nodes = ggml_graph_n_nodes(gf);
    std::vector<ggml_tensor *> grad_accs(n_nodes, nullptr);
    for (int i = 0; i < n_nodes; i++) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->flags & GGML_TENSOR_FLAG_PARAM) {
            ggml_tensor * ga = ggml_dup_tensor(ctx_extra, node);
            ggml_set_name(ga, (std::string(node->name) + "_grad").c_str());
            ga->flags |= GGML_TENSOR_FLAG_OUTPUT;  // keep data alive after compute
            grad_accs[i] = ga;
        }
    }

    ggml_build_backward_expand(ctx_extra, gf, grad_accs.data(), GGML_TYPE_F32, nullptr);

    // --- 5. Allocate and set inputs ---
    bool ok = ggml_backend_sched_alloc_graph(ctx->sched.get(), gf);
    if (!ok) {
        LOG_ERR("%s: graph allocation failed (GPU OOM?)\n", __func__);
        // Clear PARAM flags
        for (auto * t : param_tensors) {
            t->flags &= ~GGML_TENSOR_FLAG_PARAM;
        }
        ggml_free(ctx_extra);
        return false;
    }

    // Set image inputs (same approach as clip_image_batch_encode)
    {
        const auto & hparams = model.hparams;
        const int image_size_width  = img->nx;
        const int image_size_height = img->ny;
        const int patch_size_   = hparams.patch_size;
        const int num_patches   = ((image_size_width / patch_size_) * (image_size_height / patch_size_));
        const int n_pos = num_patches + (model.class_embedding ? 1 : 0);

        auto get_inp_tensor = [&gf](const char * name) {
            ggml_tensor * inp = ggml_graph_get_tensor(gf, name);
            if (inp == nullptr) {
                GGML_ABORT("Failed to get tensor %s", name);
            }
            return inp;
        };

        auto set_input_f32 = [&get_inp_tensor](const char * name, std::vector<float> & values) {
            ggml_tensor * cur = get_inp_tensor(name);
            GGML_ASSERT(cur->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_nelements(cur) == (int64_t)values.size());
            ggml_backend_tensor_set(cur, values.data(), 0, ggml_nbytes(cur));
        };

        auto set_input_i32 = [&get_inp_tensor](const char * name, std::vector<int32_t> & values) {
            ggml_tensor * cur = get_inp_tensor(name);
            GGML_ASSERT(cur->type == GGML_TYPE_I32);
            GGML_ASSERT(ggml_nelements(cur) == (int64_t)values.size());
            ggml_backend_tensor_set(cur, values.data(), 0, ggml_nbytes(cur));
        };

        // Set pixel values
        {
            const int nx = img->nx;
            const int ny = img->ny;
            const int n = nx * ny;
            std::vector<float> inp_raw(3 * n);
            for (int y = 0; y < ny; y++) {
                for (int x = 0; x < nx; x++) {
                    size_t base_src = 3 * (y * nx + x);
                    size_t base_dst = y * nx + x;
                    inp_raw[          base_dst] = img->buf[base_src    ];
                    inp_raw[1 * n + base_dst] = img->buf[base_src + 1];
                    inp_raw[2 * n + base_dst] = img->buf[base_src + 2];
                }
            }
            set_input_f32("inp_raw", inp_raw);
        }

        // Set model-specific position inputs
        switch (ctx->model.proj_type) {
            case PROJECTOR_TYPE_MLP:
            case PROJECTOR_TYPE_MLP_NORM:
            case PROJECTOR_TYPE_LDP:
            case PROJECTOR_TYPE_LDPV2:
                {
                    std::vector<int32_t> positions(n_pos);
                    for (int i = 0; i < n_pos; i++) {
                        positions[i] = i;
                    }
                    set_input_i32("positions", positions);

                    int patch_offset = model.class_embedding ? 1 : 0;
                    std::vector<int32_t> patches(num_patches);
                    for (int i = 0; i < num_patches; i++) {
                        patches[i] = i + patch_offset;
                    }
                    set_input_i32("patches", patches);
                } break;
            case PROJECTOR_TYPE_GLM_EDGE:
                {
                    std::vector<int32_t> positions(n_pos);
                    for (int i = 0; i < n_pos; i++) {
                        positions[i] = i;
                    }
                    set_input_i32("positions", positions);
                } break;
            case PROJECTOR_TYPE_GEMMA4V: // pos_x / pos_y are set in the arm above
            case PROJECTOR_TYPE_GEMMA4UV:
            case PROJECTOR_TYPE_GEMMA3:
            case PROJECTOR_TYPE_GEMMA3NV:
            case PROJECTOR_TYPE_IDEFICS3:
            case PROJECTOR_TYPE_INTERNVL:
            case PROJECTOR_TYPE_JANUS_PRO:
            case PROJECTOR_TYPE_COGVLM:
            case PROJECTOR_TYPE_LFM2:
                // These projectors have no additional position inputs
                break;
            case PROJECTOR_TYPE_PIXTRAL:
            case PROJECTOR_TYPE_KIMIVL:
            case PROJECTOR_TYPE_KIMIK25:
            case PROJECTOR_TYPE_LIGHTONOCR:
                {
                    int n_patches_per_col = image_size_width / patch_size_;
                    std::vector<int> pos_data(n_pos);
                    for (int i = 0; i < n_pos; i++) {
                        pos_data[i] = i / n_patches_per_col;
                    }
                    set_input_i32("pos_h", pos_data);
                    for (int i = 0; i < n_pos; i++) {
                        pos_data[i] = i % n_patches_per_col;
                    }
                    set_input_i32("pos_w", pos_data);
                } break;
            default:
                LOG_ERR("%s: unsupported projector type %d for vision full finetune backward pass\n"
                        "%s: supported types: MLP, MLP_NORM, LDP, LDPV2, GLM_EDGE, GEMMA3, GEMMA3NV,\n"
                        "%s: IDEFICS3, INTERNVL, JANUS_PRO, COGVLM, LFM2, PIXTRAL, KIMIVL, KIMIK25, LIGHTONOCR\n",
                        __func__, (int)ctx->model.proj_type, __func__, __func__);
                for (auto * t : param_tensors) {
                    t->flags &= ~GGML_TENSOR_FLAG_PARAM;
                }
                ggml_free(ctx_extra);
                return false;
        }
    }

    // Set the external gradient input
    ggml_backend_tensor_set(grad_inp, embd_grad, 0,
                            n_tokens_out * n_embd_out * sizeof(float));

    // Initialize gradient accumulators to zero, loss grad to 1
    for (int i = 0; i < n_nodes; i++) {
        if (grad_accs[i]) {
            ggml_set_zero(grad_accs[i]);
        }
    }
    // The loss gradient seed is set to 1.0 by ggml_build_backward_expand

    // --- 6. Compute forward + backward ---
    {
        ggml_backend_dev_t dev = ggml_backend_get_device(ctx->backend_cpu);
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        if (reg) {
            auto ggml_backend_set_n_threads_fn =
                (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
            if (ggml_backend_set_n_threads_fn) {
                ggml_backend_set_n_threads_fn(ctx->backend_cpu, n_threads);
            }
        }

        // Sync GPU backend before compute to clear stale async errors
        if (ctx->backend && ctx->backend != ctx->backend_cpu) {
            ggml_backend_synchronize(ctx->backend);
        }

        auto status = ggml_backend_sched_graph_compute(ctx->sched.get(), gf);
        if (status != GGML_STATUS_SUCCESS) {
            LOG_ERR("%s: graph compute failed with error %d\n", __func__, (int)status);
            for (auto * t : param_tensors) {
                t->flags &= ~GGML_TENSOR_FLAG_PARAM;
            }
            ggml_free(ctx_extra);
            return false;
        }
    }

    // --- 7. Extract gradients, clip, and apply AdamW ---

    // Lazily initialize AdamW state
    if (!ctx->ft_adamw) {
        ctx->ft_adamw = std::make_unique<clip_ctx::adamw_state>();
    }
    ctx->ft_adamw->step++;

    const float beta1 = 0.9f;
    const float beta2 = 0.999f;
    const float eps = 1e-8f;
    const float weight_decay = 0.01f;
    const int64_t t = ctx->ft_adamw->step;
    const float bc1 = 1.0f - powf(beta1, (float)t);
    const float bc2 = 1.0f - powf(beta2, (float)t);

    // First pass: compute global gradient norm for gradient clipping
    const float max_grad_norm = 1.0f;
    float grad_norm_sq = 0.0f;

    struct param_grad_info {
        ggml_tensor * param;
        ggml_tensor * grad_acc;
    };
    std::vector<param_grad_info> grad_infos;
    grad_infos.reserve(param_tensors.size());

    for (auto * param : param_tensors) {
        ggml_tensor * grad_acc = ggml_graph_get_grad_acc(gf, param);
        if (!grad_acc) {
            continue;
        }
        grad_infos.push_back({param, grad_acc});

        // Accumulate squared gradient norm
        const size_t n = ggml_nelements(param);
        std::vector<float> g(n);
        ggml_backend_tensor_get(grad_acc, g.data(), 0, n * sizeof(float));
        for (size_t i = 0; i < n; i++) {
            grad_norm_sq += g[i] * g[i];
        }
    }

    // Compute gradient clipping scale
    const float grad_norm = sqrtf(grad_norm_sq);
    const float clip_scale = (grad_norm > max_grad_norm) ? (max_grad_norm / grad_norm) : 1.0f;
    if (grad_norm > max_grad_norm) {
        LOG_DBG("%s: gradient norm %.4f exceeds max %.4f, clipping by %.4f\n",
                __func__, (double)grad_norm, (double)max_grad_norm, (double)clip_scale);
    }

    // Second pass: apply clipped AdamW update
    int n_updated = 0;
    for (auto & gi : grad_infos) {
        const size_t n = ggml_nelements(gi.param);
        const std::string name(gi.param->name);

        // Get or create momentum vectors
        auto & m = ctx->ft_adamw->m[name];
        auto & v = ctx->ft_adamw->v[name];
        if (m.empty()) { m.resize(n, 0.0f); }
        if (v.empty()) { v.resize(n, 0.0f); }

        std::vector<float> g(n), p(n);
        ggml_backend_tensor_get(gi.grad_acc, g.data(), 0, n * sizeof(float));
        ggml_backend_tensor_get(gi.param, p.data(), 0, n * sizeof(float));

        // Check if this is a bias parameter (no weight decay for biases)
        bool is_bias = (name.find("bias") != std::string::npos) ||
                       (name.find("_b") != std::string::npos && name.find("_bn") == std::string::npos);

        for (size_t i = 0; i < n; i++) {
            float gi_val = g[i] * clip_scale;
            m[i] = beta1 * m[i] + (1.0f - beta1) * gi_val;
            v[i] = beta2 * v[i] + (1.0f - beta2) * gi_val * gi_val;
            float m_hat = m[i] / bc1;
            float v_hat = v[i] / bc2;
            float update = m_hat / (sqrtf(v_hat) + eps);
            if (!is_bias) {
                update += weight_decay * p[i];  // decoupled weight decay
            }
            p[i] -= learning_rate * update;
        }

        ggml_backend_tensor_set(gi.param, p.data(), 0, n * sizeof(float));
        n_updated++;
    }

    // --- 8. Cleanup ---
    // Clear PARAM flags (they belong to the base model, not a training graph)
    for (auto * t_param : param_tensors) {
        t_param->flags &= ~GGML_TENSOR_FLAG_PARAM;
    }

    ggml_free(ctx_extra);

    LOG_DBG("%s: updated %d/%zu parameters via AdamW (lr=%.2e, step=%lld)\n",
            __func__, n_updated, param_tensors.size(), (double)learning_rate, (long long)t);

    return true;
}

// ---------------------------------------------------------------------------
// Vision LoRA save to GGUF
// ---------------------------------------------------------------------------

bool clip_adapter_lora_save(const struct clip_ctx * ctx, const char * path) {
    if (!ctx || !path) {
        LOG_ERR("%s: invalid arguments\n", __func__);
        return false;
    }

    const llama_adapter_lora * adapter = ctx->lora;
    if (!adapter) {
        LOG_ERR("%s: no LoRA adapter set on clip context\n", __func__);
        return false;
    }

    LOG_INF("%s: saving vision LoRA adapter to '%s' ...\n", __func__, path);

    // create GGUF context
    gguf_context * ctx_gguf = gguf_init_empty();
    if (!ctx_gguf) {
        LOG_ERR("%s: failed to create GGUF context\n", __func__);
        return false;
    }

    // add metadata
    gguf_set_val_str(ctx_gguf, "general.type", "adapter");
    gguf_set_val_str(ctx_gguf, "general.architecture", "clip");
    gguf_set_val_str(ctx_gguf, "adapter.type", "lora");
    gguf_set_val_f32(ctx_gguf, "adapter.lora.alpha", adapter->alpha);

    // add projector type info
    auto ptype = clip_get_projector_type(ctx);
    auto it_ptype = PROJECTOR_TYPE_NAMES.find(ptype);
    if (it_ptype != PROJECTOR_TYPE_NAMES.end()) {
        gguf_set_val_str(ctx_gguf, "clip.projector_type", it_ptype->second.c_str());
    }

    // create ggml context for tensor metadata (no_alloc)
    const size_t n_tensors = adapter->ab_map.size() * 2;
    ggml_init_params params = {
        /*.mem_size   =*/ n_tensors * ggml_tensor_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx_ggml = ggml_init(params);
    if (!ctx_ggml) {
        LOG_ERR("%s: failed to allocate ggml context\n", __func__);
        gguf_free(ctx_gguf);
        return false;
    }

    // add tensors and their data
    std::vector<std::vector<uint8_t>> tensor_data_bufs;
    tensor_data_bufs.reserve(n_tensors);

    for (const auto & it : adapter->ab_map) {
        const std::string & base_name = it.first;
        const llama_adapter_lora_weight & w = it.second;

        ggml_tensor * tensors[2] = { w.a, w.b };
        const char * suffixes[2] = { ".lora_a", ".lora_b" };

        for (int i = 0; i < 2; i++) {
            ggml_tensor * src = tensors[i];
            if (!src) {
                LOG_ERR("%s: missing lora_%c tensor for '%s'\n", __func__, (i == 0 ? 'a' : 'b'), base_name.c_str());
                ggml_free(ctx_ggml);
                gguf_free(ctx_gguf);
                return false;
            }

            ggml_tensor * t = ggml_dup_tensor(ctx_ggml, src);
            std::string tensor_name = base_name + suffixes[i];
            ggml_set_name(t, tensor_name.c_str());

            const size_t nbytes = ggml_nbytes(src);
            tensor_data_bufs.emplace_back(nbytes);
            ggml_backend_tensor_get(src, tensor_data_bufs.back().data(), 0, nbytes);

            gguf_add_tensor(ctx_gguf, t);
            gguf_set_tensor_data(ctx_gguf, tensor_name.c_str(), tensor_data_bufs.back().data());
        }
    }

    // write GGUF file
    bool ok = gguf_write_to_file(ctx_gguf, path, false);

    // cleanup
    ggml_free(ctx_ggml);
    gguf_free(ctx_gguf);

    if (ok) {
        LOG_INF("%s: saved %zu vision LoRA tensors to '%s'\n", __func__, n_tensors, path);
    } else {
        LOG_ERR("%s: failed to write GGUF file '%s'\n", __func__, path);
    }

    return ok;
}

llama_adapter_lora * clip_adapter_lora_load(struct clip_ctx * ctx, const char * path, float scale) {
    if (!ctx || !path) {
        LOG_ERR("%s: invalid arguments\n", __func__);
        return nullptr;
    }

    LOG_INF("%s: loading vision LoRA from '%s' ...\n", __func__, path);

    // open GGUF file
    ggml_context * ctx_meta = nullptr;
    gguf_init_params meta_params = {
        /*.no_alloc =*/ true,
        /*.ctx      =*/ &ctx_meta,
    };
    gguf_context * ctx_gguf = gguf_init_from_file(path, meta_params);
    if (!ctx_gguf) {
        LOG_ERR("%s: failed to open '%s'\n", __func__, path);
        return nullptr;
    }

    // helper lambdas
    auto get_kv_str = [&](const char * key) -> std::string {
        int id = gguf_find_key(ctx_gguf, key);
        return id < 0 ? "" : std::string(gguf_get_val_str(ctx_gguf, id));
    };
    auto get_kv_f32 = [&](const char * key) -> float {
        int id = gguf_find_key(ctx_gguf, key);
        return id < 0 ? 0.0f : gguf_get_val_f32(ctx_gguf, id);
    };

    // validate metadata
    auto general_type = get_kv_str("general.type");
    if (general_type != "adapter") {
        LOG_ERR("%s: expected general.type 'adapter', got '%s'\n", __func__, general_type.c_str());
        ggml_free(ctx_meta);
        gguf_free(ctx_gguf);
        return nullptr;
    }

    auto arch = get_kv_str("general.architecture");
    if (arch != "clip") {
        LOG_WRN("%s: expected architecture 'clip', got '%s' (continuing anyway)\n", __func__, arch.c_str());
    }

    auto adapter_type = get_kv_str("adapter.type");
    if (adapter_type != "lora") {
        LOG_ERR("%s: expected adapter.type 'lora', got '%s'\n", __func__, adapter_type.c_str());
        ggml_free(ctx_meta);
        gguf_free(ctx_gguf);
        return nullptr;
    }

    float alpha = get_kv_f32("adapter.lora.alpha");

    // log all metadata
    for (int i = 0; i < gguf_get_n_kv(ctx_gguf); i++) {
        const char * key = gguf_get_key(ctx_gguf, i);
        LOG_INF("%s: - kv %d: %s\n", __func__, i, key);
    }

    // build clip tensor lookup map from model layers
    std::unordered_map<std::string, ggml_tensor *> clip_tensors;
    {
        const clip_model & m = ctx->model;
        for (int il = 0; il < (int)m.layers.size(); il++) {
            const auto & layer = m.layers[il];
            // Add all weight tensors that could have LoRA
            ggml_tensor * layer_tensors[] = {
                layer.q_w, layer.k_w, layer.v_w, layer.o_w, layer.qkv_w,
                layer.ff_up_w, layer.ff_gate_w, layer.ff_down_w,
            };
            for (auto * t : layer_tensors) {
                if (t && t->name[0] != '\0') {
                    clip_tensors[std::string(t->name)] = t;
                }
            }
        }
    }
    LOG_INF("%s: clip tensor lookup map has %zu entries\n", __func__, clip_tensors.size());

    // bundle LoRA tensor pairs from GGUF
    std::map<std::string, llama_adapter_lora_weight> ab_map;
    auto str_endswith = [](const std::string & str, const std::string & suffix) {
        return str.size() >= suffix.size() && str.compare(str.size() - suffix.size(), suffix.size(), suffix) == 0;
    };

    for (ggml_tensor * cur = ggml_get_first_tensor(ctx_meta); cur; cur = ggml_get_next_tensor(ctx_meta, cur)) {
        std::string name(cur->name);
        if (str_endswith(name, ".lora_a")) {
            std::string base = name.substr(0, name.size() - 7); // strip ".lora_a"
            if (ab_map.find(base) == ab_map.end()) {
                ab_map[base] = llama_adapter_lora_weight(cur, nullptr);
            } else {
                ab_map[base].a = cur;
            }
        } else if (str_endswith(name, ".lora_b")) {
            std::string base = name.substr(0, name.size() - 7); // strip ".lora_b"
            if (ab_map.find(base) == ab_map.end()) {
                ab_map[base] = llama_adapter_lora_weight(nullptr, cur);
            } else {
                ab_map[base].b = cur;
            }
        } else {
            LOG_WRN("%s: ignoring tensor '%s' with unexpected suffix\n", __func__, name.c_str());
        }
    }

    if (ab_map.empty()) {
        LOG_ERR("%s: no LoRA tensor pairs found in '%s'\n", __func__, path);
        ggml_free(ctx_meta);
        gguf_free(ctx_gguf);
        return nullptr;
    }

    // determine buffer type (use CPU)
    auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) {
        LOG_ERR("%s: no CPU backend found\n", __func__);
        ggml_free(ctx_meta);
        gguf_free(ctx_gguf);
        return nullptr;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(cpu_dev);

    // create adapter
    llama_adapter_lora * adapter = new llama_adapter_lora();
    adapter->alpha = alpha;

    // create ggml context for adapter tensors
    const size_t n_lora_tensors = ab_map.size() * 2;
    ggml_init_params lora_params = {
        /*.mem_size   =*/ n_lora_tensors * ggml_tensor_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context * lora_ctx = ggml_init(lora_params);
    if (!lora_ctx) {
        LOG_ERR("%s: failed to allocate ggml context\n", __func__);
        delete adapter;
        ggml_free(ctx_meta);
        gguf_free(ctx_gguf);
        return nullptr;
    }
    adapter->ctxs.emplace_back(lora_ctx);

    // validate and create tensor pairs
    for (auto & it : ab_map) {
        const std::string & name = it.first;
        llama_adapter_lora_weight & w = it.second;

        if (!w.a || !w.b) {
            LOG_ERR("%s: LoRA tensor pair for '%s' is missing one component\n", __func__, name.c_str());
            delete adapter;
            ggml_free(ctx_meta);
            gguf_free(ctx_gguf);
            return nullptr;
        }

        // validate against base model tensor
        auto base_it = clip_tensors.find(name);
        if (base_it != clip_tensors.end()) {
            ggml_tensor * base = base_it->second;
            if (base->ne[0] != w.a->ne[0] || base->ne[1] != w.b->ne[1]) {
                LOG_ERR("%s: shape mismatch for '%s': base=[%lld,%lld], a=[%lld,%lld], b=[%lld,%lld]\n",
                        __func__, name.c_str(),
                        (long long)base->ne[0], (long long)base->ne[1],
                        (long long)w.a->ne[0], (long long)w.a->ne[1],
                        (long long)w.b->ne[0], (long long)w.b->ne[1]);
                delete adapter;
                ggml_free(ctx_meta);
                gguf_free(ctx_gguf);
                return nullptr;
            }
        } else {
            LOG_WRN("%s: base tensor '%s' not found in clip model (loading anyway)\n", __func__, name.c_str());
        }

        if (w.a->ne[1] != w.b->ne[0]) {
            LOG_ERR("%s: rank mismatch for '%s': a->ne[1]=%lld != b->ne[0]=%lld\n",
                    __func__, name.c_str(), (long long)w.a->ne[1], (long long)w.b->ne[0]);
            delete adapter;
            ggml_free(ctx_meta);
            gguf_free(ctx_gguf);
            return nullptr;
        }

        // create device tensors
        ggml_tensor * tensor_a = ggml_dup_tensor(lora_ctx, w.a);
        ggml_tensor * tensor_b = ggml_dup_tensor(lora_ctx, w.b);
        ggml_set_name(tensor_a, w.a->name);
        ggml_set_name(tensor_b, w.b->name);
        adapter->ab_map[name] = llama_adapter_lora_weight(tensor_a, tensor_b);
    }

    // allocate buffer
    ggml_backend_buffer_t lora_buf = ggml_backend_alloc_ctx_tensors_from_buft(lora_ctx, buft);
    if (!lora_buf) {
        LOG_ERR("%s: failed to allocate buffer for LoRA tensors\n", __func__);
        delete adapter;
        ggml_free(ctx_meta);
        gguf_free(ctx_gguf);
        return nullptr;
    }
    adapter->bufs.emplace_back(lora_buf);

    LOG_INF("%s: LoRA buffer size = %.2f MiB\n", __func__,
            ggml_backend_buffer_get_size(lora_buf) / 1024.0 / 1024.0);

    // read tensor data from GGUF file
    {
        FILE * f = fopen(path, "rb");
        if (!f) {
            LOG_ERR("%s: failed to open '%s' for reading\n", __func__, path);
            delete adapter;
            ggml_free(ctx_meta);
            gguf_free(ctx_gguf);
            return nullptr;
        }

        std::vector<uint8_t> read_buf;
        for (auto & it : adapter->ab_map) {
            auto & orig = ab_map[it.first];
            auto & dev = it.second;

            // helper to read one tensor
            auto read_tensor = [&](ggml_tensor * orig_t, ggml_tensor * dev_t) {
                int tensor_idx = gguf_find_tensor(ctx_gguf, orig_t->name);
                if (tensor_idx < 0) {
                    LOG_ERR("%s: tensor '%s' not found in GGUF\n", __func__, orig_t->name);
                    return false;
                }
                size_t offs = gguf_get_data_offset(ctx_gguf) + gguf_get_tensor_offset(ctx_gguf, tensor_idx);
                size_t size = ggml_nbytes(orig_t);
                read_buf.resize(size);
                fseek(f, (long)offs, SEEK_SET);
                size_t nread = fread(read_buf.data(), 1, size, f);
                if (nread != size) {
                    LOG_ERR("%s: failed to read tensor '%s' (expected %zu bytes, got %zu)\n",
                            __func__, orig_t->name, size, nread);
                    return false;
                }
                ggml_backend_tensor_set(dev_t, read_buf.data(), 0, size);
                return true;
            };

            if (!read_tensor(orig.a, dev.a) || !read_tensor(orig.b, dev.b)) {
                fclose(f);
                delete adapter;
                ggml_free(ctx_meta);
                gguf_free(ctx_gguf);
                return nullptr;
            }
        }
        fclose(f);
    }

    // cleanup GGUF context (no longer needed)
    ggml_free(ctx_meta);
    gguf_free(ctx_gguf);

    // attach to clip context
    clip_set_lora(ctx, adapter, scale);

    LOG_INF("%s: loaded %zu vision LoRA pairs (alpha=%.1f) from '%s'\n",
            __func__, adapter->ab_map.size(), adapter->alpha, path);

    return adapter;
}
