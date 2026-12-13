// End-to-end validation test for Wan 2.1 DiT + VAE pipeline
// Validates: T5 text encoding, DiT forward pass, denoising loop, VAE decode, image output

#include "llama-dit.h"
#include "llama-vae.h"
#include "llama-scheduler.h"
#include "llama-video-diffusion.h"
#include "llama-text-encoder.h"
#include "llama-media.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <ctime>

static const char * WAN_DIT_PATH_DEFAULT = "/path/to/models/wan/wan2.1_t2v_1.3B_f16.gguf";
static const char * WAN_VAE_PATH = "/path/to/models/wan/wan2.1_vae_f16.gguf";
static const char * T5_MODEL_PATH_DEFAULT = "/path/to/models/wan/umt5-xxl-encoder-Q8_0.gguf";
static const char * OUTPUT_PATH  = "/tmp/wan_e2e_test.png";

int main() {
    printf("===== Wan 2.1 End-to-End Validation (with T5 text encoder) =====\n\n");

    // HOISTED ABOVE THE SCHEDULER. The flow shift is resolution-dependent, so
    // the geometry has to be known before the schedule is built; it used to be
    // read only just before the latent was allocated.
    int img_w = getenv("WAN_W") ? atoi(getenv("WAN_W")) : 256;
    int img_h = getenv("WAN_H") ? atoi(getenv("WAN_H")) : 256;

    const char * WAN_DIT_PATH = getenv("WAN_DIT") ? getenv("WAN_DIT") : WAN_DIT_PATH_DEFAULT;

    // --- Step 1: Load T5 text encoder ---
    const char * T5_MODEL_PATH = getenv("WAN_T5") ? getenv("WAN_T5") : T5_MODEL_PATH_DEFAULT;
    printf("[1/7] Loading T5-XXL text encoder from %s\n", T5_MODEL_PATH);
    struct llama_text_encoder_ctx * t5 = llama_text_encoder_load_with_params(
        T5_MODEL_PATH, llama_text_encoder_default_params(LLAMA_TEXT_ENCODER_T5_XXL));
    if (!t5) {
        fprintf(stderr, "FAILED: Could not load T5 text encoder\n");
        return 1;
    }
    printf("  T5-XXL loaded successfully\n");

    // --- Step 2: Load Wan DiT ---
    printf("[2/7] Loading Wan DiT from %s\n", WAN_DIT_PATH);
    struct llama_dit_ctx * dit = llama_dit_load(WAN_DIT_PATH);
    if (!dit) {
        fprintf(stderr, "FAILED: Could not load Wan DiT\n");
        llama_text_encoder_free(t5);
        return 1;
    }
    struct llama_dit_params dp = llama_dit_get_params(dit);
    printf("  DiT loaded: type=%s, hidden=%d, heads=%d, blocks=%d\n",
           llama_dit_type_name(dp.type), dp.hidden_size, dp.num_heads, dp.num_mmdit_blocks);

    // --- Step 3: Load Wan VAE ---
    printf("[3/7] Loading Wan VAE from %s\n", WAN_VAE_PATH);
    struct llama_vae_ctx * vae = llama_vae_load(WAN_VAE_PATH);
    if (!vae) {
        fprintf(stderr, "FAILED: Could not load Wan VAE\n");
        llama_dit_free(dit);
        llama_text_encoder_free(t5);
        return 1;
    }
    printf("  VAE loaded successfully\n");

    // --- Step 4: Create scheduler ---
    printf("[4/7] Setting up flow matching scheduler\n");
    struct llama_scheduler_params sched_params = llama_scheduler_default_params();
    sched_params.scheduler_type = LLAMA_SCHEDULER_FLOW_MATCH;
    sched_params.num_train_timesteps = 1000;
    struct llama_scheduler_ctx * scheduler = llama_scheduler_create(sched_params);
    if (!scheduler) {
        fprintf(stderr, "FAILED: Could not create scheduler\n");
        llama_vae_free(vae);
        llama_dit_free(dit);
        llama_text_encoder_free(t5);
        return 1;
    }

    // THE DEFAULT TRACKS THE PIPELINE, IT IS NOT A SECOND COPY OF THE NUMBER
    // (review F3). This was a hardcoded 5.0 -- the 720p value -- which after
    // commit 8f519bc.. made the harness validate a schedule the pipeline no
    // longer runs. It now asks the pipeline for the shift it would use at this
    // harness's own geometry, so the two cannot diverge again. WAN_SHIFT still
    // overrides, for deliberately probing a schedule.
    float flow_shift = getenv("WAN_SHIFT")
        ? atof(getenv("WAN_SHIFT"))
        : llama_video_diffusion_wan_flow_shift(img_w, img_h);
    llama_scheduler_set_shift(scheduler, flow_shift);
    int num_steps = getenv("WAN_STEPS") ? atoi(getenv("WAN_STEPS")) : 30;
    llama_scheduler_set_timesteps(scheduler, num_steps);
    printf("  Scheduler: flow_matching, shift=%.1f, steps=%d\n", flow_shift, num_steps);

    // --- Step 5: Encode text prompt with T5 ---
    printf("[5/7] Encoding text prompt with T5-XXL\n");
    const char * prompt = getenv("WAN_PROMPT") ? getenv("WAN_PROMPT") :
        "A beautiful sunset over the ocean with golden light reflecting on calm waves";

    // Allocate GGML context for all intermediate tensors
    size_t mem_size = (size_t)2048 * 1024 * 1024;  // 2 GB
    struct ggml_init_params gparams = {
        /*.mem_size   = */ mem_size,
        /*.mem_buffer = */ nullptr,
        /*.no_alloc   = */ false,
    };
    struct ggml_context * gctx = ggml_init(gparams);
    if (!gctx) {
        fprintf(stderr, "FAILED: Could not create GGML context\n");
        llama_scheduler_free(scheduler);
        llama_vae_free(vae);
        llama_dit_free(dit);
        llama_text_encoder_free(t5);
        return 1;
    }

    // Encode prompt using T5 (conditional)
    struct llama_text_encoder_output t5_output = llama_text_encoder_encode_text(t5, gctx, prompt);
    if (!t5_output.last_hidden_state) {
        fprintf(stderr, "FAILED: T5 text encoding returned null\n");
        ggml_free(gctx);
        llama_scheduler_free(scheduler);
        llama_vae_free(vae);
        llama_dit_free(dit);
        llama_text_encoder_free(t5);
        return 1;
    }

    struct ggml_tensor * text_embed = t5_output.last_hidden_state;
    printf("  Prompt: \"%s\"\n", prompt);
    printf("  T5 cond output: [%lld, %lld] (dim, tokens)\n",
           (long long)text_embed->ne[0], (long long)text_embed->ne[1]);

    // Print T5 embedding statistics for verification
    {
        float * emb = (float *)text_embed->data;
        int64_t n = ggml_nelements(text_embed);
        float mn = emb[0], mx = emb[0], sum = 0, sum_sq = 0;
        int nan_count = 0;
        for (int64_t i = 0; i < n; i++) {
            if (std::isnan(emb[i]) || std::isinf(emb[i])) { nan_count++; continue; }
            if (emb[i] < mn) mn = emb[i];
            if (emb[i] > mx) mx = emb[i];
            sum += emb[i];
            sum_sq += emb[i] * emb[i];
        }
        float mean_val = sum / (n - nan_count);
        float var = sum_sq / (n - nan_count) - mean_val * mean_val;
        printf("  T5 cond stats: min=%.4f max=%.4f mean=%.6f std=%.6f nan=%d\n",
               mn, mx, mean_val, sqrtf(var > 0 ? var : 0), nan_count);
        // Print first 5 embedding dims of first token
        printf("  T5 token0 first5: [%.4f, %.4f, %.4f, %.4f, %.4f]\n",
               emb[0], emb[1], emb[2], emb[3], emb[4]);
        // Print per-token L2 norms for first 5 tokens
        int64_t n_embd = text_embed->ne[0];
        int64_t n_tokens = text_embed->ne[1];
        printf("  T5 per-token L2 norms: ");
        for (int t = 0; t < 5 && t < n_tokens; t++) {
            float l2 = 0;
            for (int d = 0; d < n_embd; d++) {
                l2 += emb[t * n_embd + d] * emb[t * n_embd + d];
            }
            printf("tok%d=%.2f ", t, sqrtf(l2));
        }
        printf("\n");
    }

    // Pad text embeddings to fixed length for CFG. Configurable via WAN_PAD_LEN env var.
    // 512 = default, matches sd.cpp behavior (eliminates CFG grid artifacts)
    // 0 = variable length (causes grid artifacts with CFG)
    int wan_pad_len = getenv("WAN_PAD_LEN") ? atoi(getenv("WAN_PAD_LEN")) : 512;

    if (wan_pad_len > 0 && text_embed->ne[1] < wan_pad_len) {
        int64_t n_embd = text_embed->ne[0];
        struct ggml_tensor * padded = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_embd, wan_pad_len);
        memset(padded->data, 0, ggml_nbytes(padded));
        memcpy(padded->data, text_embed->data, ggml_nbytes(text_embed));
        printf("  Cond: padded [%lld, %lld] → [%lld, %d]\n",
               (long long)n_embd, (long long)text_embed->ne[1],
               (long long)n_embd, wan_pad_len);
        text_embed = padded;
    }

    // Create unconditional embedding for CFG
    float cfg_scale = getenv("WAN_CFG") ? atof(getenv("WAN_CFG")) : 5.0f;
    struct ggml_tensor * uncond_embed = nullptr;
    if (cfg_scale > 1.0f) {
        int64_t n_embd = text_embed->ne[0];
        int64_t target_len = (wan_pad_len > 0) ? wan_pad_len : text_embed->ne[1];

        // Encode empty text to get T5's natural EOS embedding
        struct llama_text_encoder_output t5_uncond = llama_text_encoder_encode_text(t5, gctx, "");
        if (t5_uncond.last_hidden_state) {
            // Zero-pad to target length
            uncond_embed = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_embd, target_len);
            memset(uncond_embed->data, 0, ggml_nbytes(uncond_embed));
            size_t uncond_bytes = ggml_nbytes(t5_uncond.last_hidden_state);
            size_t max_bytes = ggml_nbytes(uncond_embed);
            memcpy(uncond_embed->data, t5_uncond.last_hidden_state->data,
                   uncond_bytes < max_bytes ? uncond_bytes : max_bytes);
            printf("  Uncond: T5 empty text [%lld tokens] → zero-padded to [%lld, %lld]\n",
                   (long long)t5_uncond.last_hidden_state->ne[1],
                   (long long)n_embd, (long long)target_len);
        } else {
            // Fallback: pure zeros
            uncond_embed = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_embd, target_len);
            memset(uncond_embed->data, 0, ggml_nbytes(uncond_embed));
            printf("  Uncond: zeros [%lld, %lld] (T5 encode failed)\n",
                   (long long)n_embd, (long long)target_len);
        }
        printf("  CFG scale: %.1f\n", cfg_scale);
    }

    // --- Step 6: Prepare latent and run denoising ---
    printf("[6/7] Running denoising loop (%d steps)\n", num_steps);

    int lat_w = img_w / 8, lat_h = img_h / 8;
    int lat_c = dp.in_channels;  // 16 for Wan

    // Multi-frame video support: WAN_FRAMES=1 (image, default), >1 (video)
    // Wan 3D causal VAE temporal compression factor = 4
    int num_video_frames = getenv("WAN_FRAMES") ? atoi(getenv("WAN_FRAMES")) : 1;
    int lat_t = (num_video_frames > 1) ? (num_video_frames - 1) / 4 + 1 : 1;
    bool is_video = (lat_t > 1);

    if (is_video) {
        printf("  Video: %d frames → %d latent temporal frames (compression=4)\n", num_video_frames, lat_t);
        printf("  Image: %dx%d → Latent: %dx%dx%dx%d (W,H,C,T)\n", img_w, img_h, lat_w, lat_h, lat_c, lat_t);
    } else {
        printf("  Image: %dx%d → Latent: %dx%dx%d\n", img_w, img_h, lat_w, lat_h, lat_c);
    }

    // Create random latent noise (seed for reproducibility)
    srand(42);
    struct ggml_tensor * latent = is_video
        ? ggml_new_tensor_4d(gctx, GGML_TYPE_F32, lat_w, lat_h, lat_c, lat_t)
        : ggml_new_tensor_3d(gctx, GGML_TYPE_F32, lat_w, lat_h, lat_c);
    {
        float * data = (float *)latent->data;
        for (int i = 0; i < (int)ggml_nelements(latent); i++) {
            float u1 = ((float)rand() / RAND_MAX);
            float u2 = ((float)rand() / RAND_MAX);
            if (u1 < 1e-10f) u1 = 1e-10f;
            data[i] = sqrtf(-2.0f * logf(u1)) * cosf(2.0f * 3.14159265f * u2);
        }
    }

    struct ggml_tensor * timestep = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 1);
    llama_dit_set_num_frames(dit, lat_t);

    int n_sigmas = 0;
    const float * sigmas = llama_scheduler_get_sigmas(scheduler, &n_sigmas);
    if (!sigmas || n_sigmas < num_steps + 1) {
        fprintf(stderr, "FAILED: Could not get scheduler sigmas\n");
        ggml_free(gctx);
        llama_scheduler_free(scheduler);
        llama_vae_free(vae);
        llama_dit_free(dit);
        llama_text_encoder_free(t5);
        return 1;
    }

    // Pre-allocate flatten buffer for video (reused each step)
    struct ggml_tensor * dit_input = latent;  // For single-frame, pass directly
    if (is_video) {
        dit_input = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, lat_w * lat_t, lat_h, lat_c);
    }

    for (int step = 0; step < num_steps; step++) {
        float sigma = sigmas[step];
        float sigma_next = sigmas[step + 1];
        float t = sigma;

        ((float *)timestep->data)[0] = t;

        printf("  Step %d/%d: sigma=%.4f → %.4f", step + 1, num_steps, sigma, sigma_next);
        fflush(stdout);

        // For video: flatten [W, H, C, T] → [W*T, H, C] for DiT patchification
        if (is_video) {
            float * dst = (float *)dit_input->data;
            const float * src = (const float *)latent->data;
            for (int c = 0; c < lat_c; c++) {
                for (int h = 0; h < lat_h; h++) {
                    for (int tf = 0; tf < lat_t; tf++) {
                        for (int w = 0; w < lat_w; w++) {
                            dst[w + tf * lat_w + h * (lat_w * lat_t) + c * (lat_w * lat_t * lat_h)] =
                                src[w + h * lat_w + c * lat_w * lat_h + tf * lat_w * lat_h * lat_c];
                        }
                    }
                }
            }
        }

        // Conditional forward pass
        struct ggml_tensor * cond_output = llama_dit_forward(
            dit, gctx, dit_input, timestep, text_embed, nullptr, nullptr);

        if (!cond_output) {
            fprintf(stderr, "\nFAILED: DiT cond forward pass returned null at step %d\n", step);
            ggml_free(gctx);
            llama_scheduler_free(scheduler);
            llama_vae_free(vae);
            llama_dit_free(dit);
            llama_text_encoder_free(t5);
            return 1;
        }

        // For video: unflatten DiT output [W*T, H, C] → [W, H, C, T] to match latent layout
        std::vector<float> cond_unflat;
        float * cond_data;
        if (is_video) {
            cond_unflat.resize(ggml_nelements(latent));
            const float * flat = (const float *)cond_output->data;
            for (int c = 0; c < lat_c; c++) {
                for (int h = 0; h < lat_h; h++) {
                    for (int tf = 0; tf < lat_t; tf++) {
                        for (int w = 0; w < lat_w; w++) {
                            int64_t flat_idx = w + tf * lat_w + h * (lat_w * lat_t) + c * (lat_w * lat_t * lat_h);
                            int64_t vid_idx = w + h * lat_w + c * lat_w * lat_h + tf * lat_w * lat_h * lat_c;
                            cond_unflat[vid_idx] = flat[flat_idx];
                        }
                    }
                }
            }
            cond_data = cond_unflat.data();
        } else {
            cond_data = (float *)cond_output->data;
        }

        float * lat_data = (float *)latent->data;
        int64_t n = ggml_nelements(latent);
        float dt = sigma_next - sigma;

        if (cfg_scale > 1.0f && uncond_embed) {
            // Unconditional forward pass (use dit_input for video, latent for image)
            struct ggml_tensor * uncond_output = llama_dit_forward(
                dit, gctx, dit_input, timestep, uncond_embed, nullptr, nullptr);

            if (!uncond_output) {
                fprintf(stderr, "\nFAILED: DiT uncond forward pass returned null at step %d\n", step);
                ggml_free(gctx);
                llama_scheduler_free(scheduler);
                llama_vae_free(vae);
                llama_dit_free(dit);
                llama_text_encoder_free(t5);
                return 1;
            }

            // For video: unflatten uncond output too
            std::vector<float> uncond_unflat;
            float * uncond_data;
            if (is_video) {
                uncond_unflat.resize(n);
                const float * flat = (const float *)uncond_output->data;
                for (int c = 0; c < lat_c; c++) {
                    for (int h = 0; h < lat_h; h++) {
                        for (int tf = 0; tf < lat_t; tf++) {
                            for (int w = 0; w < lat_w; w++) {
                                int64_t flat_idx = w + tf * lat_w + h * (lat_w * lat_t) + c * (lat_w * lat_t * lat_h);
                                int64_t vid_idx = w + h * lat_w + c * lat_w * lat_h + tf * lat_w * lat_h * lat_c;
                                uncond_unflat[vid_idx] = flat[flat_idx];
                            }
                        }
                    }
                }
                uncond_data = uncond_unflat.data();
            } else {
                uncond_data = (float *)uncond_output->data;
            }

            // Apply CFG with optional rescale to reduce patch boundary artifacts
            float cfg_rescale = getenv("WAN_CFG_RESCALE") ? atof(getenv("WAN_CFG_RESCALE")) : 0.0f;

            // First pass: compute guided values and stats
            std::vector<float> guided_vec(n);
            double cond_var = 0, guided_var = 0;
            double cond_mean = 0, guided_mean = 0;
            for (int64_t i = 0; i < n; i++) {
                guided_vec[i] = uncond_data[i] + cfg_scale * (cond_data[i] - uncond_data[i]);
                cond_mean += cond_data[i];
                guided_mean += guided_vec[i];
            }
            cond_mean /= n;
            guided_mean /= n;
            for (int64_t i = 0; i < n; i++) {
                cond_var += (cond_data[i] - cond_mean) * (cond_data[i] - cond_mean);
                guided_var += (guided_vec[i] - guided_mean) * (guided_vec[i] - guided_mean);
            }
            float cond_std = sqrtf((float)(cond_var / n));
            float guided_std = sqrtf((float)(guided_var / n));

            float out_min = 0, out_max = 0, out_sum = 0;
            for (int64_t i = 0; i < n; i++) {
                float g = guided_vec[i];
                if (cfg_rescale > 0.0f && guided_std > 1e-8f) {
                    float rescaled = g * (cond_std / guided_std);
                    g = rescaled * cfg_rescale + g * (1.0f - cfg_rescale);
                }
                if (i == 0 || g < out_min) out_min = g;
                if (i == 0 || g > out_max) out_max = g;
                out_sum += g;
                lat_data[i] += dt * g;
            }
            printf("  v_cfg: min=%.3f max=%.3f mean=%.5f\n",
                   out_min, out_max, out_sum / n);

            // Detailed grid analysis for step 1 (single-frame only)
            if (step == 0 && !is_video) {
                int64_t ow = cond_output->ne[0];
                int64_t oh = cond_output->ne[1];
                int64_t oc = cond_output->ne[2];
                double cond_sp[4] = {}, uncond_sp[4] = {}, cfg_sp[4] = {};
                int sp_cnt[4] = {};
                const float * raw_cond = (const float *)cond_output->data;
                const float * raw_uncond = (const float *)uncond_output->data;
                for (int64_t c = 0; c < oc; c++) {
                    for (int64_t y = 0; y < oh; y++) {
                        for (int64_t x = 0; x < ow; x++) {
                            int64_t idx = x + y * ow + c * ow * oh;
                            int sp = (y % 2) * 2 + (x % 2);
                            cond_sp[sp]   += raw_cond[idx];
                            uncond_sp[sp] += raw_uncond[idx];
                            cfg_sp[sp]    += raw_uncond[idx] + cfg_scale * (raw_cond[idx] - raw_uncond[idx]);
                            sp_cnt[sp]++;
                        }
                    }
                }
                printf("    Step 1 grid analysis (signed means per sub-position):\n");
                const char * sp_names[] = {"TL(0,0)", "TR(1,0)", "BL(0,1)", "BR(1,1)"};
                for (int s = 0; s < 4; s++) {
                    printf("      %s: cond=%+.6f uncond=%+.6f cfg=%+.6f\n",
                           sp_names[s], cond_sp[s]/sp_cnt[s], uncond_sp[s]/sp_cnt[s], cfg_sp[s]/sp_cnt[s]);
                }
                printf("      Col diff (left-right): cond=%+.6f uncond=%+.6f cfg=%+.6f\n",
                       (cond_sp[0]+cond_sp[2])/(sp_cnt[0]+sp_cnt[2]) - (cond_sp[1]+cond_sp[3])/(sp_cnt[1]+sp_cnt[3]),
                       (uncond_sp[0]+uncond_sp[2])/(sp_cnt[0]+sp_cnt[2]) - (uncond_sp[1]+uncond_sp[3])/(sp_cnt[1]+sp_cnt[3]),
                       (cfg_sp[0]+cfg_sp[2])/(sp_cnt[0]+sp_cnt[2]) - (cfg_sp[1]+cfg_sp[3])/(sp_cnt[1]+sp_cnt[3]));
            }
        } else {
            // No CFG - use conditional output directly
            float out_min = cond_data[0], out_max = cond_data[0], out_sum = 0;
            for (int64_t i = 0; i < n; i++) {
                if (cond_data[i] < out_min) out_min = cond_data[i];
                if (cond_data[i] > out_max) out_max = cond_data[i];
                out_sum += cond_data[i];
                lat_data[i] += dt * cond_data[i];
            }
            printf("  v_pred: min=%.3f max=%.3f mean=%.5f\n",
                   out_min, out_max, out_sum / n);
        }
    }

    printf("  Denoising complete!\n");

    // Print latent stats
    {
        float * data = (float *)latent->data;
        int64_t n = ggml_nelements(latent);
        float mn = data[0], mx = data[0], sum = 0;
        for (int64_t i = 0; i < n; i++) {
            if (data[i] < mn) mn = data[i];
            if (data[i] > mx) mx = data[i];
            sum += data[i];
        }
        printf("  Final latent: min=%.3f max=%.3f mean=%.5f\n", mn, mx, sum / n);

        // Check for checkerboard pattern: compare even vs odd pixel positions
        // Latent is [W=32, H=32, C=16] in ggml layout
        double even_sum = 0, odd_sum = 0;
        int even_cnt = 0, odd_cnt = 0;
        double col_even_sum = 0, col_odd_sum = 0;
        int col_even_cnt = 0, col_odd_cnt = 0;
        for (int c = 0; c < lat_c; c++) {
            for (int y = 0; y < lat_h; y++) {
                for (int x = 0; x < lat_w; x++) {
                    float v = data[x + y * lat_w + c * lat_w * lat_h];
                    // Check row-wise even/odd y
                    if (y % 2 == 0) { even_sum += v; even_cnt++; }
                    else            { odd_sum  += v; odd_cnt++;  }
                    // Check column-wise even/odd x
                    if (x % 2 == 0) { col_even_sum += v; col_even_cnt++; }
                    else            { col_odd_sum  += v; col_odd_cnt++;  }
                }
            }
        }
        printf("  Latent grid analysis:\n");
        printf("    Row even y mean=%.5f, odd y mean=%.5f, diff=%.5f\n",
               even_sum/even_cnt, odd_sum/odd_cnt,
               even_sum/even_cnt - odd_sum/odd_cnt);
        printf("    Col even x mean=%.5f, odd x mean=%.5f, diff=%.5f\n",
               col_even_sum/col_even_cnt, col_odd_sum/col_odd_cnt,
               col_even_sum/col_even_cnt - col_odd_sum/col_odd_cnt);

        // Also check per-channel stats at corners of each patch
        // For channel 0, print 6x6 tile to visualize pattern
        printf("  Latent ch0 [6x6 top-left]:\n");
        for (int y = 0; y < 6 && y < lat_h; y++) {
            printf("    ");
            for (int x = 0; x < 6 && x < lat_w; x++) {
                printf("%+.2f ", data[x + y * lat_w]);
            }
            printf("\n");
        }
    }

    // Save raw latent channel 0 as a simple grayscale PGM image for grid analysis
    {
        float * data = (float *)latent->data;
        // Normalize channel 0 to [0, 255]
        float ch_min = data[0], ch_max = data[0];
        for (int i = 0; i < lat_w * lat_h; i++) {
            if (data[i] < ch_min) ch_min = data[i];
            if (data[i] > ch_max) ch_max = data[i];
        }
        float ch_range = (ch_max - ch_min > 1e-6f) ? (ch_max - ch_min) : 1.0f;
        FILE * pgm = fopen("/tmp/wan_latent_ch0.pgm", "wb");
        if (pgm) {
            fprintf(pgm, "P5\n%d %d\n255\n", lat_w, lat_h);
            for (int y = 0; y < lat_h; y++) {
                for (int x = 0; x < lat_w; x++) {
                    float v = (data[x + y * lat_w] - ch_min) / ch_range;
                    unsigned char px = (unsigned char)(v * 255.0f);
                    fwrite(&px, 1, 1, pgm);
                }
            }
            fclose(pgm);
            printf("  Saved latent ch0 to /tmp/wan_latent_ch0.pgm (%dx%d)\n", lat_w, lat_h);
        }
    }

    // --- Step 7: Denormalize latent and VAE decode ---
    printf("[7/7] Denormalizing latent and decoding with VAE\n");

    static const float latents_mean[16] = {
        -0.7571f, -0.7089f, -0.9113f,  0.1075f, -0.1745f,  0.9653f, -0.1517f,  1.5508f,
         0.4134f, -0.0715f,  0.5517f, -0.3632f, -0.1922f, -0.9497f,  0.2503f, -0.2921f
    };
    static const float latents_std[16] = {
        2.8184f, 1.4541f, 2.3275f, 2.6558f, 1.2196f, 1.7708f, 2.6052f, 2.0743f,
        3.2687f, 2.1526f, 2.8652f, 1.5579f, 1.6382f, 1.1253f, 2.8251f, 1.916f
    };

    // DEBUG: Test VAE with all-zeros latent (should decode to the "mean image")
    bool debug_vae = (getenv("LLAMA_DEBUG_VAE_ZEROS") != nullptr);

    // Denormalize per-channel for all temporal frames
    {
        float * data = (float *)latent->data;
        int64_t spatial = lat_w * lat_h;
        int64_t frame_size = spatial * lat_c;
        for (int tf = 0; tf < lat_t; tf++) {
            float * frame_data = data + tf * frame_size;
            if (debug_vae) {
                printf("  DEBUG: Using all-zeros latent for frame %d (mean image test)\n", tf);
                for (int c = 0; c < lat_c && c < 16; c++) {
                    for (int64_t i = 0; i < spatial; i++) {
                        frame_data[c * spatial + i] = latents_mean[c];
                    }
                }
            } else {
                for (int c = 0; c < lat_c && c < 16; c++) {
                    for (int64_t i = 0; i < spatial; i++) {
                        frame_data[c * spatial + i] = frame_data[c * spatial + i] * latents_std[c] + latents_mean[c];
                    }
                }
            }
        }
        if (!debug_vae) {
            printf("  Applied per-channel denormalization (16 channels, %d frames)\n", lat_t);
        }
    }

    // Decode each frame separately with VAE and save
    int64_t frame_size = (int64_t)lat_w * lat_h * lat_c;
    for (int tf = 0; tf < lat_t; tf++) {
        if (is_video) {
            printf("  Decoding frame %d/%d...\n", tf + 1, lat_t);
        }

        // Extract single-frame 3D latent [W, H, C]
        struct ggml_tensor * frame_latent = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, lat_w, lat_h, lat_c);
        const float * src = (const float *)latent->data + tf * frame_size;
        memcpy(frame_latent->data, src, frame_size * sizeof(float));

        struct ggml_tensor * decoded = llama_vae_decode(vae, gctx, frame_latent);
        if (!decoded) {
            fprintf(stderr, "FAILED: VAE decode returned null for frame %d\n", tf);
            if (!is_video) {
                ggml_free(gctx);
                llama_scheduler_free(scheduler);
                llama_vae_free(vae);
                llama_dit_free(dit);
                llama_text_encoder_free(t5);
                return 1;
            }
            continue;
        }

        printf("  Decoded tensor: [%lld, %lld, %lld]\n",
               (long long)decoded->ne[0], (long long)decoded->ne[1],
               (long long)decoded->ne[2]);

        // Normalize VAE output from [-1, 1] to [0, 1]
        {
            float * data = (float *)decoded->data;
            size_t n = ggml_nelements(decoded);
            float vmin = data[0], vmax = data[0];
            for (size_t i = 0; i < n; i++) {
                if (data[i] < vmin) vmin = data[i];
                if (data[i] > vmax) vmax = data[i];
            }
            printf("  VAE raw output: min=%.4f max=%.4f\n", vmin, vmax);
            for (size_t i = 0; i < n; i++) {
                data[i] = (data[i] + 1.0f) / 2.0f;
                data[i] = std::max(0.0f, std::min(1.0f, data[i]));
            }
        }

        // Convert to image and save
        struct llama_image img = llama_tensor_to_media(decoded);
        if (img.data) {
            printf("  Image: %dx%d, %d channels\n", img.width, img.height, img.channels);

            char frame_path[256];
            if (is_video) {
                snprintf(frame_path, sizeof(frame_path), "/tmp/wan_video_frame_%03d.png", tf);
            } else {
                snprintf(frame_path, sizeof(frame_path), "%s", OUTPUT_PATH);
            }

            bool saved = llama_image_save(frame_path, &img, LLAMA_IMAGE_FORMAT_PNG, 0);
            if (saved) {
                printf("  Saved to: %s\n", frame_path);
            } else {
                fprintf(stderr, "  WARNING: Failed to save image to %s\n", frame_path);
            }
            llama_image_free(&img);
        } else {
            fprintf(stderr, "  WARNING: tensor_to_media failed for frame %d\n", tf);
        }
    }

    // Cleanup
    ggml_free(gctx);
    llama_scheduler_free(scheduler);
    llama_vae_free(vae);
    llama_dit_free(dit);
    llama_text_encoder_free(t5);

    printf("\n===== Wan 2.1 End-to-End Validation PASSED =====\n");
    printf("Prompt: \"%s\"\n", prompt);
    if (is_video) {
        printf("Output: /tmp/wan_video_frame_000.png ... /tmp/wan_video_frame_%03d.png (%d frames)\n",
               lat_t - 1, lat_t);
    } else {
        printf("Output: %s\n", OUTPUT_PATH);
    }
    return 0;
}
