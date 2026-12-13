// Llama Image Diffusion CLI Tool
// Generates images from text prompts using the Stable Diffusion pipeline

#include "llama-diffusion.h"
#include "llama-media.h"
#include "s3-model-cache.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <ctime>
#include <sys/stat.h>

//
// CLI argument parsing
//

struct diffusion_cli_params {
    std::string model_dir;
    std::string diffusion_model; // Path to single GGUF diffusion model (unified loading)
    std::string vocab_path;    // Path to vocab.json for CLIP tokenization
    std::string merges_path;   // Path to merges.txt for CLIP tokenization
    std::string prompt       = "a photo of a cat";
    std::string negative     = "";
    std::string output       = "output.png";
    int         width        = 512;
    int         height       = 512;
    int         steps        = 20;
    float       guidance     = 7.5f;
    int64_t     seed         = -1;
    std::string scheduler    = "auto";
    std::string sigma_sched  = "default";
    int         clip_skip    = 1;
    int         preview_interval = 0;
    float       slg_scale    = 0.0f;
    float       slg_start    = 0.01f;
    float       slg_end      = 0.2f;
    std::string custom_sigmas;
    int         prediction_override = -1;
    std::string cache_mode   = "none";
    int         cache_interval = 2;
    bool        cfg_batch    = false;
    float       cfg_rescale  = -1.0f;  // -1 = use model default
    int         vae_tile_size = 0;    // VAE tiling tile size (0=disabled, 256 typical)
    int         denoise_tile_size = 0; // MultiDiffusion tile size (0=disabled, 512 for SD1.5, 1024 for SDXL)
    std::string init_image;           // Path to input image for img2img
    float       strength     = 0.75f; // img2img denoising strength (0=no change, 1=full denoise)
    std::string lora_path;            // Path to LoRA GGUF file
    float       lora_scale   = 1.0f;  // LoRA scaling factor
    std::string controlnet_path;      // Path to ControlNet GGUF file
    float       controlnet_strength = 1.0f; // ControlNet strength
    std::string control_image_path;   // Path to control image (edge/depth map etc.)
    std::string ip_adapter_path;      // Path to IP-Adapter GGUF file
    float       ip_adapter_scale = 0.6f; // IP-Adapter scale
    std::string ip_image_embed_path;  // Path to pre-computed CLIP image embedding (raw float file)
    bool        verbose      = false;
    bool        help         = false;

    // S3 parameters (for resolving s3:// URIs in model paths)
    std::string s3_endpoint;
    std::string s3_region     = "garage";
    std::string s3_bucket     = "llm-models";
    std::string s3_access_key;
    std::string s3_secret_key;
    std::string s3_key_prefix;
    std::string s3_cache_dir;
    int64_t     s3_cache_max_bytes = 50LL * 1024 * 1024 * 1024;
};

static void print_usage(const char * program_name) {
    printf("Usage: %s [options]\n\n", program_name);
    printf("Llama Image Diffusion - Generate images from text prompts\n\n");
    printf("Required (one of):\n");
    printf("  -m, --model-dir DIR       Directory containing split GGUF model files\n");
    printf("                            (expects sd15-vae-f16.gguf, sd15-clip-f16.gguf, sd15-unet-f16.gguf)\n");
    printf("      --diffusion-model F   Single GGUF diffusion model (auto-discovers VAE, text encoder)\n");
    printf("\n");
    printf("Optional:\n");
    printf("  -p, --prompt TEXT         Prompt for image generation (default: \"a photo of a cat\")\n");
    printf("  -n, --negative TEXT       Negative prompt (default: \"\")\n");
    printf("  -o, --output FILE         Output image path (default: output.png)\n");
    printf("  -W, --width INT           Image width, multiple of 8 (default: 512)\n");
    printf("  -H, --height INT          Image height, multiple of 8 (default: 512)\n");
    printf("  -s, --steps INT           Number of denoising steps (default: 20)\n");
    printf("  -g, --guidance FLOAT      Classifier-free guidance scale (default: 7.5)\n");
    printf("      --seed INT            Random seed, -1 for random (default: -1)\n");
    printf("      --scheduler TYPE      Scheduler: euler, euler_a, ddim, ddpm, dpm, dpm++, lcm, flow, heun, dpm2 (default: auto)\n");
    printf("      --sigma-schedule TYPE Sigma schedule: default, karras, exponential, sgm_uniform, simple, smoothstep, bong_tan (default: default)\n");
    printf("      --clip-skip N         CLIP skip layers: 1=last layer, 2=penultimate, etc. (default: 1)\n");
    printf("      --preview-interval N  Generate TAESD preview every N steps (default: 0=disabled)\n");
    printf("      --slg-scale F         Skip-Layer Guidance scale (default: 0=disabled, 2.5 typical)\n");
    printf("      --slg-start F         SLG start fraction (default: 0.01)\n");
    printf("      --slg-end F           SLG end fraction (default: 0.2)\n");
    printf("      --sigmas \"s1,s2,...\"   Custom sigma schedule (comma-separated, last should be 0)\n");
    printf("      --prediction TYPE     Override prediction type: epsilon, v, sample\n");
    printf("      --cache MODE          Step caching: none, ucache, easycache (default: none)\n");
    printf("      --cache-interval N    Recompute cached items every N steps (default: 2)\n");
    printf("      --cfg-batch           Batch cond+uncond into single forward pass (faster CFG)\n");
    printf("      --cfg-rescale N       CFG rescale factor (0=off, 0.7=Wan default, reduces grid artifacts)\n");
    printf("      --vae-tiling N        VAE tiling tile size in pixels (default: 0=disabled, 256 typical)\n");
    printf("      --denoise-tiling N    MultiDiffusion tile size in pixels (0=off, 512=SD1.5, 1024=SDXL)\n");
    printf("      --init-image FILE     Input image for img2img (overrides txt2img)\n");
    printf("      --strength FLOAT      Denoising strength for img2img (0=no change, 1=full, default: 0.75)\n");
    printf("      --lora PATH           Path to LoRA GGUF file for style/concept adaptation\n");
    printf("      --lora-scale FLOAT    LoRA scaling factor (default: 1.0, 0=disabled)\n");
    printf("      --controlnet PATH     Path to ControlNet GGUF file\n");
    printf("      --controlnet-strength FLOAT  ControlNet strength (0.0-1.0, default: 1.0)\n");
    printf("      --control-image FILE  Path to control image (edge/depth map for ControlNet)\n");
    printf("      --ip-adapter PATH     Path to IP-Adapter GGUF file\n");
    printf("      --ip-adapter-scale FLOAT  IP-Adapter scale (0.0-1.0, default: 0.6)\n");
    printf("      --ip-image-embed FILE Path to pre-computed CLIP image embedding (raw float32)\n");
    printf("      --vocab PATH          Path to vocab.json for CLIP tokenization\n");
    printf("      --merges PATH         Path to merges.txt for CLIP tokenization\n");
    printf("  -v, --verbose             Enable verbose output\n");
    printf("  -h, --help                Show this help message\n");
    printf("\n");
    printf("S3 Model Storage:\n");
    printf("  --s3-endpoint URL         S3 endpoint (enables s3:// URI resolution for model paths)\n");
    printf("  --s3-region REGION        S3 region (default: garage)\n");
    printf("  --s3-bucket BUCKET        S3 bucket (default: llm-models)\n");
    printf("  --s3-access-key KEY       S3 access key\n");
    printf("  --s3-secret-key KEY       S3 secret key\n");
    printf("  --s3-key-prefix PREFIX    S3 key prefix within bucket\n");
    printf("  --s3-cache-dir DIR        Local cache directory for S3 downloads\n");
    printf("  --s3-cache-size BYTES     Max cache size in bytes (default: 50GB)\n");
    printf("\n");
    printf("Tokenization:\n");
    printf("  For proper text-to-image generation, provide CLIP tokenizer files:\n");
    printf("    --vocab /path/to/clip-vocab.json --merges /path/to/clip-merges.txt\n");
    printf("  Download from: https://huggingface.co/openai/clip-vit-large-patch14/tree/main\n");
    printf("\n");
    printf("Examples:\n");
    printf("  # Basic generation (random embeddings without tokenizer)\n");
    printf("  %s -m /tmp/sd15-gguf -p \"a beautiful sunset over mountains\" -o sunset.png\n", program_name);
    printf("\n");
    printf("  # With CLIP tokenizer for proper text conditioning\n");
    printf("  %s -m /tmp/sd15-gguf --vocab /tmp/clip-vocab.json --merges /tmp/clip-merges.txt \\\n", program_name);
    printf("     -p \"a photo of a white cat\" -o cat.png\n");
    printf("\n");
    printf("  # High resolution with custom parameters\n");
    printf("  %s -m /tmp/sd15-gguf -p \"landscape\" -W 768 -H 512 -s 25 -o landscape.png\n", program_name);
    printf("\n");
}

static bool parse_args(int argc, char ** argv, diffusion_cli_params & params) {
    for (int i = 1; i < argc; i++) {
        const char * arg = argv[i];

        if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
            params.help = true;
            return true;
        }
        else if (strcmp(arg, "-m") == 0 || strcmp(arg, "--model-dir") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            params.model_dir = argv[++i];
        }
        else if (strcmp(arg, "--diffusion-model") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            params.diffusion_model = argv[++i];
        }
        else if (strcmp(arg, "-p") == 0 || strcmp(arg, "--prompt") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            params.prompt = argv[++i];
        }
        else if (strcmp(arg, "-n") == 0 || strcmp(arg, "--negative") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            params.negative = argv[++i];
        }
        else if (strcmp(arg, "-o") == 0 || strcmp(arg, "--output") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            params.output = argv[++i];
        }
        else if (strcmp(arg, "-W") == 0 || strcmp(arg, "--width") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            params.width = atoi(argv[++i]);
        }
        else if (strcmp(arg, "-H") == 0 || strcmp(arg, "--height") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            params.height = atoi(argv[++i]);
        }
        else if (strcmp(arg, "-s") == 0 || strcmp(arg, "--steps") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            params.steps = atoi(argv[++i]);
        }
        else if (strcmp(arg, "-g") == 0 || strcmp(arg, "--guidance") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            params.guidance = (float)atof(argv[++i]);
        }
        else if (strcmp(arg, "--seed") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            params.seed = atoll(argv[++i]);
        }
        else if (strcmp(arg, "--scheduler") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            params.scheduler = argv[++i];
        }
        else if (strcmp(arg, "--sigma-schedule") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            params.sigma_sched = argv[++i];
        }
        else if (strcmp(arg, "--clip-skip") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            params.clip_skip = atoi(argv[++i]);
        }
        else if (strcmp(arg, "--preview-interval") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            params.preview_interval = atoi(argv[++i]);
        }
        else if (strcmp(arg, "--slg-scale") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            params.slg_scale = (float)atof(argv[++i]);
        }
        else if (strcmp(arg, "--slg-start") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            params.slg_start = (float)atof(argv[++i]);
        }
        else if (strcmp(arg, "--slg-end") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            params.slg_end = (float)atof(argv[++i]);
        }
        else if (strcmp(arg, "--sigmas") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            params.custom_sigmas = argv[++i];
        }
        else if (strcmp(arg, "--prediction") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            const char * pred = argv[++i];
            if (strcmp(pred, "epsilon") == 0) params.prediction_override = 0;
            else if (strcmp(pred, "v") == 0) params.prediction_override = 1;
            else if (strcmp(pred, "sample") == 0) params.prediction_override = 2;
            else {
                fprintf(stderr, "Error: unknown prediction type '%s'\n", pred);
                return false;
            }
        }
        else if (strcmp(arg, "--cache") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            params.cache_mode = argv[++i];
        }
        else if (strcmp(arg, "--cache-interval") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            params.cache_interval = atoi(argv[++i]);
        }
        else if (strcmp(arg, "--cfg-batch") == 0) {
            params.cfg_batch = true;
        }
        else if (strcmp(arg, "--cfg-rescale") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            params.cfg_rescale = (float)atof(argv[++i]);
        }
        else if (strcmp(arg, "--vae-tiling") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            params.vae_tile_size = atoi(argv[++i]);
        }
        else if (strcmp(arg, "--denoise-tiling") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            params.denoise_tile_size = atoi(argv[++i]);
        }
        else if (strcmp(arg, "--init-image") == 0 || strcmp(arg, "-I") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            params.init_image = argv[++i];
        }
        else if (strcmp(arg, "--strength") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            params.strength = (float)atof(argv[++i]);
        }
        else if (strcmp(arg, "--vocab") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            params.vocab_path = argv[++i];
        }
        else if (strcmp(arg, "--merges") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            params.merges_path = argv[++i];
        }
        else if (strcmp(arg, "--lora") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            params.lora_path = argv[++i];
        }
        else if (strcmp(arg, "--lora-scale") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            params.lora_scale = (float)atof(argv[++i]);
        }
        else if (strcmp(arg, "--controlnet") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            params.controlnet_path = argv[++i];
        }
        else if (strcmp(arg, "--controlnet-strength") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            params.controlnet_strength = (float)atof(argv[++i]);
        }
        else if (strcmp(arg, "--control-image") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            params.control_image_path = argv[++i];
        }
        else if (strcmp(arg, "--ip-adapter") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            params.ip_adapter_path = argv[++i];
        }
        else if (strcmp(arg, "--ip-adapter-scale") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            params.ip_adapter_scale = (float)atof(argv[++i]);
        }
        else if (strcmp(arg, "--ip-image-embed") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires an argument\n", arg);
                return false;
            }
            params.ip_image_embed_path = argv[++i];
        }
        else if (strcmp(arg, "-v") == 0 || strcmp(arg, "--verbose") == 0) {
            params.verbose = true;
        }
        else if (strcmp(arg, "--s3-endpoint") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: %s requires an argument\n", arg); return false; }
            params.s3_endpoint = argv[++i];
        }
        else if (strcmp(arg, "--s3-region") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: %s requires an argument\n", arg); return false; }
            params.s3_region = argv[++i];
        }
        else if (strcmp(arg, "--s3-bucket") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: %s requires an argument\n", arg); return false; }
            params.s3_bucket = argv[++i];
        }
        else if (strcmp(arg, "--s3-access-key") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: %s requires an argument\n", arg); return false; }
            params.s3_access_key = argv[++i];
        }
        else if (strcmp(arg, "--s3-secret-key") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: %s requires an argument\n", arg); return false; }
            params.s3_secret_key = argv[++i];
        }
        else if (strcmp(arg, "--s3-key-prefix") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: %s requires an argument\n", arg); return false; }
            params.s3_key_prefix = argv[++i];
        }
        else if (strcmp(arg, "--s3-cache-dir") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: %s requires an argument\n", arg); return false; }
            params.s3_cache_dir = argv[++i];
        }
        else if (strcmp(arg, "--s3-cache-size") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: %s requires an argument\n", arg); return false; }
            params.s3_cache_max_bytes = atoll(argv[++i]);
        }
        else {
            fprintf(stderr, "Error: Unknown argument: %s\n", arg);
            return false;
        }
    }

    return true;
}

static bool validate_params(diffusion_cli_params & params) {
    // Auto-detect: if -m points to a file (not a directory), treat it as unified model
    if (!params.model_dir.empty() && params.diffusion_model.empty()) {
        struct stat st;
        if (stat(params.model_dir.c_str(), &st) == 0 && (st.st_mode & S_IFMT) == S_IFREG) {
            params.diffusion_model = params.model_dir;
            params.model_dir.clear();
        }
    }

    if (params.model_dir.empty() && params.diffusion_model.empty()) {
        fprintf(stderr, "Error: Model path is required. Use -m/--model-dir or --diffusion-model\n");
        return false;
    }

    if (params.width <= 0 || params.width % 8 != 0) {
        fprintf(stderr, "Error: Width must be a positive multiple of 8 (got %d)\n", params.width);
        return false;
    }

    if (params.height <= 0 || params.height % 8 != 0) {
        fprintf(stderr, "Error: Height must be a positive multiple of 8 (got %d)\n", params.height);
        return false;
    }

    if (params.steps <= 0) {
        fprintf(stderr, "Error: Steps must be positive (got %d)\n", params.steps);
        return false;
    }

    if (params.guidance < 0.0f) {
        fprintf(stderr, "Error: Guidance scale must be non-negative (got %f)\n", params.guidance);
        return false;
    }

    return true;
}

static enum llama_scheduler_type parse_scheduler(const std::string & name) {
    if (name == "euler") {
        return LLAMA_SCHEDULER_EULER;
    } else if (name == "euler_a") {
        return LLAMA_SCHEDULER_EULER_A;
    } else if (name == "ddim") {
        return LLAMA_SCHEDULER_DDIM;
    } else if (name == "dpm++" || name == "dpm_solver_pp") {
        return LLAMA_SCHEDULER_DPM_SOLVER_PP;
    } else if (name == "ddpm") {
        return LLAMA_SCHEDULER_DDPM;
    } else if (name == "dpm") {
        return LLAMA_SCHEDULER_DPM_SOLVER;
    } else if (name == "lcm") {
        return LLAMA_SCHEDULER_LCM;
    } else if (name == "flow" || name == "flow_match") {
        return LLAMA_SCHEDULER_FLOW_MATCH;
    } else if (name == "heun") {
        return LLAMA_SCHEDULER_HEUN;
    } else if (name == "dpm2") {
        return LLAMA_SCHEDULER_DPM2;
    } else if (name == "dpm++2m_v2" || name == "dpm_pp_2m_v2") {
        return LLAMA_SCHEDULER_DPM_PP_2M_V2;
    } else if (name == "dpm++2s_a" || name == "dpm_pp_2s_a") {
        return LLAMA_SCHEDULER_DPM_PP_2S_A;
    } else if (name == "ipndm") {
        return LLAMA_SCHEDULER_IPNDM;
    }
    // Default to Euler
    return LLAMA_SCHEDULER_EULER;
}

static enum llama_sigma_schedule parse_sigma_schedule(const std::string & name) {
    if (name == "default")      return LLAMA_SIGMA_DEFAULT;
    if (name == "karras")       return LLAMA_SIGMA_KARRAS;
    if (name == "exponential")  return LLAMA_SIGMA_EXPONENTIAL;
    if (name == "sgm_uniform")  return LLAMA_SIGMA_SGM_UNIFORM;
    if (name == "simple")       return LLAMA_SIGMA_SIMPLE;
    if (name == "smoothstep")   return LLAMA_SIGMA_SMOOTHSTEP;
    if (name == "bong_tan")     return LLAMA_SIGMA_BONG_TAN;
    return LLAMA_SIGMA_DEFAULT;
}

//
// Progress callback
//

static bool progress_callback(int step, int total_steps, void * user_data) {
    (void)user_data;

    int progress_percent = (step * 100) / total_steps;
    int progress_bars    = (step * 40) / total_steps;

    printf("\rStep %d/%d [%s%s] %d%%",
           step + 1, total_steps,
           std::string(progress_bars, '=').c_str(),
           std::string(40 - progress_bars, ' ').c_str(),
           progress_percent);
    fflush(stdout);
    return true;  // continue generation
}

//
// S3 URI resolution helper
//

static std::string resolve_s3_path(const diffusion_cli_params & params, const std::string & path) {
    if (params.s3_endpoint.empty() || path.size() <= 5 || path.compare(0, 5, "s3://") != 0) {
        return path;
    }

    s3_config s3cfg;
    s3cfg.endpoint   = params.s3_endpoint;
    s3cfg.region     = params.s3_region;
    s3cfg.bucket     = params.s3_bucket;
    s3cfg.access_key = params.s3_access_key;
    s3cfg.secret_key = params.s3_secret_key;
    s3cfg.key_prefix = params.s3_key_prefix;

    s3_cache_config cache_cfg;
    cache_cfg.cache_dir       = params.s3_cache_dir;
    cache_cfg.max_cache_bytes = params.s3_cache_max_bytes;

    s3_model_cache cache(s3cfg, cache_cfg);
    std::string local_path = cache.resolve(path);
    if (local_path.empty()) {
        fprintf(stderr, "Error: Failed to resolve S3 URI: %s\n", path.c_str());
    }
    return local_path;
}

//
// Main entry point
//

int main(int argc, char ** argv) {
    // Load all available backends (Vulkan, NPU, etc.) before any model loading
    ggml_backend_load_all();

    diffusion_cli_params params;

    if (!parse_args(argc, argv, params)) {
        print_usage(argv[0]);
        return 1;
    }

    if (params.help) {
        print_usage(argv[0]);
        return 0;
    }

    if (!validate_params(params)) {
        print_usage(argv[0]);
        return 1;
    }

    // Generate random seed if not specified
    if (params.seed < 0) {
        params.seed = (int64_t)time(nullptr);
    }

    // Resolve s3:// URIs to local cached paths
    if (!params.s3_endpoint.empty()) {
        if (!params.diffusion_model.empty()) {
            params.diffusion_model = resolve_s3_path(params, params.diffusion_model);
        }
        if (!params.lora_path.empty()) {
            params.lora_path = resolve_s3_path(params, params.lora_path);
        }
        if (!params.controlnet_path.empty()) {
            params.controlnet_path = resolve_s3_path(params, params.controlnet_path);
        }
        if (!params.ip_adapter_path.empty()) {
            params.ip_adapter_path = resolve_s3_path(params, params.ip_adapter_path);
        }
    }

    // Print configuration
    printf("Llama Image Diffusion\n");
    printf("==========================\n");
    if (!params.diffusion_model.empty()) {
        printf("Model:           %s\n", params.diffusion_model.c_str());
    } else {
        printf("Model directory: %s\n", params.model_dir.c_str());
    }
    printf("Prompt:          %s\n", params.prompt.c_str());
    if (!params.negative.empty()) {
        printf("Negative prompt: %s\n", params.negative.c_str());
    }
    if (!params.init_image.empty()) {
        printf("Init image:      %s\n", params.init_image.c_str());
        printf("Strength:        %.2f\n", params.strength);
    }
    printf("Output:          %s\n", params.output.c_str());
    printf("Size:            %dx%d\n", params.width, params.height);
    printf("Steps:           %d\n", params.steps);
    printf("Guidance scale:  %.2f\n", params.guidance);
    printf("Seed:            %lld\n", (long long)params.seed);
    printf("Scheduler:       %s\n", params.scheduler.c_str());
    printf("Sigma schedule:  %s\n", params.sigma_sched.c_str());
    if (params.clip_skip > 1) {
        printf("CLIP skip:       %d\n", params.clip_skip);
    }
    printf("\n");

    // Set up diffusion parameters
    struct llama_diffusion_params diff_params = llama_diffusion_default_params(LLAMA_DIFFUSION_SD15);

    // Set tokenizer paths if provided
    diff_params.vocab_path  = params.vocab_path.empty() ? nullptr : params.vocab_path.c_str();
    diff_params.merges_path = params.merges_path.empty() ? nullptr : params.merges_path.c_str();

    // Only override scheduler if explicitly specified (not "auto")
    if (params.scheduler != "auto") {
        diff_params.scheduler_type = parse_scheduler(params.scheduler);
    }
    diff_params.sigma_schedule = parse_sigma_schedule(params.sigma_sched);
    diff_params.clip_skip      = params.clip_skip;
    diff_params.preview_interval = params.preview_interval;
    diff_params.slg_scale      = params.slg_scale;
    diff_params.slg_start      = params.slg_start;
    diff_params.slg_end        = params.slg_end;
    diff_params.prediction_type_override = params.prediction_override;

    // Step caching
    if (params.cache_mode == "ucache") {
        diff_params.cache.mode = LLAMA_CACHE_UCACHE;
    } else if (params.cache_mode == "easycache") {
        diff_params.cache.mode = LLAMA_CACHE_EASYCACHE;
    } else {
        diff_params.cache.mode = LLAMA_CACHE_NONE;
    }
    diff_params.cache.cache_interval = params.cache_interval;
    diff_params.cfg_batch = params.cfg_batch;
    if (params.cfg_rescale >= 0.0f) {
        diff_params.cfg_rescale = params.cfg_rescale;
    }

    diff_params.default_steps  = params.steps;
    diff_params.default_cfg_scale = params.guidance;
    diff_params.default_width  = params.width;
    diff_params.default_height = params.height;

    // LoRA adapter
    diff_params.lora_path  = params.lora_path.empty() ? nullptr : params.lora_path.c_str();
    diff_params.lora_scale = params.lora_scale;

    // ControlNet
    diff_params.controlnet_path     = params.controlnet_path.empty() ? nullptr : params.controlnet_path.c_str();
    diff_params.controlnet_strength = params.controlnet_strength;

    // IP-Adapter
    diff_params.ip_adapter_path  = params.ip_adapter_path.empty() ? nullptr : params.ip_adapter_path.c_str();
    diff_params.ip_adapter_scale = params.ip_adapter_scale;

    // Set progress callback
    diff_params.progress_callback = progress_callback;
    diff_params.progress_callback_user_data = nullptr;

    // Create diffusion context
    struct llama_diffusion_ctx * ctx = nullptr;

    if (!params.diffusion_model.empty()) {
        // Unified single-file loading (auto-discovers VAE, text encoder, etc.)
        printf("Loading model: %s\n", params.diffusion_model.c_str());
        ctx = llama_diffusion_load_unified(params.diffusion_model.c_str(), diff_params);

        if (ctx == nullptr) {
            fprintf(stderr, "Error: Failed to load diffusion model: %s\n", params.diffusion_model.c_str());
            return 1;
        }
    } else {
        // Split-file directory loading
        std::string vae_path  = params.model_dir + "/sd15-vae-f16.gguf";
        std::string clip_path = params.model_dir + "/sd15-clip-f16.gguf";
        std::string unet_path = params.model_dir + "/sd15-unet-f16.gguf";

        diff_params.vae_path          = vae_path.c_str();
        diff_params.text_encoder_path = clip_path.c_str();
        diff_params.unet_path         = unet_path.c_str();

        if (params.verbose) {
            printf("Loading models...\n");
            printf("  VAE:  %s\n", vae_path.c_str());
            printf("  CLIP: %s\n", clip_path.c_str());
            printf("  UNet: %s\n", unet_path.c_str());
            if (!params.vocab_path.empty()) {
                printf("  Vocab: %s\n", params.vocab_path.c_str());
                printf("  Merges: %s\n", params.merges_path.c_str());
            } else {
                printf("  Tokenizer: (not provided - using random embeddings)\n");
            }
        }

        printf("Loading models...\n");
        ctx = llama_diffusion_create(diff_params);

        if (ctx == nullptr) {
            fprintf(stderr, "Error: Failed to create diffusion context\n");
            fprintf(stderr, "Make sure the model files exist:\n");
            fprintf(stderr, "  - %s\n", vae_path.c_str());
            fprintf(stderr, "  - %s\n", clip_path.c_str());
            fprintf(stderr, "  - %s\n", unet_path.c_str());
            return 1;
        }
    }

    // Set memory optimization params (VAE tiling, denoiser tiling, etc.)
    if (params.vae_tile_size > 0 || params.denoise_tile_size > 0) {
        struct llama_memory_params mem_params = llama_diffusion_get_memory_params(ctx);
        if (params.vae_tile_size > 0) {
            mem_params.vae_tile_size    = params.vae_tile_size;
            mem_params.vae_tile_overlap = 64;
        }
        if (params.denoise_tile_size > 0) {
            mem_params.denoise_tile_size    = params.denoise_tile_size;
            mem_params.denoise_tile_overlap = 128;
        }
        llama_diffusion_set_memory_params(ctx, mem_params);
        if (params.verbose) {
            if (params.vae_tile_size > 0) {
                printf("VAE tiling enabled: tile_size=%d, overlap=%d\n", params.vae_tile_size, 64);
            }
            if (params.denoise_tile_size > 0) {
                printf("MultiDiffusion enabled: tile_size=%d, overlap=%d\n", params.denoise_tile_size, 128);
            }
        }
    }

    // Check if pipeline is ready
    if (!llama_diffusion_is_ready(ctx)) {
        fprintf(stderr, "Error: Diffusion pipeline is not ready (models may not have loaded correctly)\n");
        llama_diffusion_free(ctx);
        return 1;
    }

    printf("Models loaded successfully!\n\n");

    // Load and set control image for ControlNet
    if (!params.control_image_path.empty()) {
        if (params.controlnet_path.empty()) {
            fprintf(stderr, "Warning: --control-image specified but no --controlnet model loaded, ignoring\n");
        } else {
            printf("Loading control image: %s\n", params.control_image_path.c_str());
            struct llama_image ctrl_img = llama_image_load_channels(params.control_image_path.c_str(), 3);
            if (!ctrl_img.data) {
                fprintf(stderr, "Error: Failed to load control image: %s\n", params.control_image_path.c_str());
                llama_diffusion_free(ctx);
                return 1;
            }
            printf("Control image loaded: %dx%d\n", ctrl_img.width, ctrl_img.height);
            llama_diffusion_set_control_image(ctx, &ctrl_img);
            llama_image_free(&ctrl_img);
        }
    }

    // Load and set IP-Adapter image embedding
    if (!params.ip_image_embed_path.empty()) {
        if (params.ip_adapter_path.empty()) {
            fprintf(stderr, "Warning: --ip-image-embed specified but no --ip-adapter model loaded, ignoring\n");
        } else {
            printf("Loading IP image embedding: %s\n", params.ip_image_embed_path.c_str());
            FILE * ef = fopen(params.ip_image_embed_path.c_str(), "rb");
            if (!ef) {
                fprintf(stderr, "Error: Failed to open IP image embedding: %s\n",
                    params.ip_image_embed_path.c_str());
                llama_diffusion_free(ctx);
                return 1;
            }
            fseek(ef, 0, SEEK_END);
            long fsize = ftell(ef);
            fseek(ef, 0, SEEK_SET);
            int n_floats = (int)(fsize / sizeof(float));
            std::vector<float> embed_data(n_floats);
            if (fread(embed_data.data(), sizeof(float), n_floats, ef) != (size_t)n_floats) {
                fprintf(stderr, "Error: Failed to read IP image embedding\n");
                fclose(ef);
                llama_diffusion_free(ctx);
                return 1;
            }
            fclose(ef);

            // Auto-detect: assume single CLS token, embed_dim = n_floats
            // For Plus variants with multiple tokens, user should ensure correct layout
            int embed_dim = n_floats;
            int n_tokens = 1;
            printf("IP embedding loaded: %d floats (dim=%d, tokens=%d)\n",
                n_floats, embed_dim, n_tokens);

            int ret = llama_diffusion_set_ip_image_embed(ctx, embed_data.data(),
                embed_dim, n_tokens);
            if (ret != 0) {
                fprintf(stderr, "Error: Failed to set IP-Adapter image embedding\n");
                llama_diffusion_free(ctx);
                return 1;
            }
        }
    }

    // Generate image
    const char * negative_prompt = params.negative.empty() ? nullptr : params.negative.c_str();
    struct llama_image * image = nullptr;

    if (!params.init_image.empty()) {
        // img2img mode
        printf("Loading init image: %s\n", params.init_image.c_str());
        struct llama_image init_img = llama_image_load_channels(params.init_image.c_str(), 3);
        if (!init_img.data) {
            fprintf(stderr, "Error: Failed to load init image: %s\n", params.init_image.c_str());
            llama_diffusion_free(ctx);
            return 1;
        }
        printf("Init image loaded: %dx%d\n", init_img.width, init_img.height);
        printf("Generating img2img (strength=%.2f)...\n", params.strength);

        image = llama_diffusion_img2img(
            ctx, &init_img,
            params.prompt.c_str(), negative_prompt,
            params.strength, params.steps, params.guidance, params.seed);

        llama_image_free(&init_img);
    } else {
        // txt2img mode
        printf("Generating image...\n");
        image = llama_diffusion_txt2img(
            ctx, params.prompt.c_str(), negative_prompt,
            params.width, params.height, params.steps, params.guidance, params.seed);
    }

    printf("\n");  // New line after progress bar

    if (image == nullptr || image->data == nullptr) {
        fprintf(stderr, "Error: Image generation failed\n");
        llama_diffusion_free(ctx);
        return 1;
    }

    printf("Image generated: %dx%d, %d channels\n", image->width, image->height, image->channels);

    // Save image
    printf("Saving to %s...\n", params.output.c_str());

    // Determine format from file extension
    enum llama_image_format format = LLAMA_IMAGE_FORMAT_PNG;
    std::string output_lower = params.output;
    for (char & c : output_lower) {
        c = (char)tolower((unsigned char)c);
    }
    if (output_lower.size() >= 4) {
        std::string ext = output_lower.substr(output_lower.size() - 4);
        if (ext == ".jpg" || ext == ".jpeg") {
            format = LLAMA_IMAGE_FORMAT_JPEG;
        } else if (ext == ".bmp") {
            format = LLAMA_IMAGE_FORMAT_BMP;
        } else if (ext == ".tga") {
            format = LLAMA_IMAGE_FORMAT_TGA;
        }
    }

    // Save with metadata if PNG format
    bool saved = false;
    if (format == LLAMA_IMAGE_FORMAT_PNG) {
        // Build generation metadata
        std::string steps_str = std::to_string(params.steps);
        std::string cfg_str = std::to_string(params.guidance);
        std::string seed_str = std::to_string(params.seed);
        std::string size_str = std::to_string(image->width) + "x" + std::to_string(image->height);

        std::vector<const char *> keys;
        std::vector<const char *> vals;

        keys.push_back("prompt");         vals.push_back(params.prompt.c_str());
        if (!params.negative.empty()) {
            keys.push_back("negative_prompt"); vals.push_back(params.negative.c_str());
        }
        keys.push_back("steps");          vals.push_back(steps_str.c_str());
        keys.push_back("cfg_scale");      vals.push_back(cfg_str.c_str());
        keys.push_back("seed");           vals.push_back(seed_str.c_str());
        keys.push_back("size");           vals.push_back(size_str.c_str());
        keys.push_back("sampler");        vals.push_back(params.scheduler.c_str());
        keys.push_back("sigma_schedule"); vals.push_back(params.sigma_sched.c_str());

        saved = llama_image_save_with_metadata(
            params.output.c_str(), image,
            keys.data(), vals.data(), (int)keys.size());
    } else {
        saved = llama_image_save(params.output.c_str(), image, format, 90);
    }
    if (!saved) {
        fprintf(stderr, "Error: Failed to save image to %s\n", params.output.c_str());
        llama_image_free(image);
        llama_diffusion_free(ctx);
        return 1;
    }

    printf("Image saved successfully!\n");

    // Cleanup
    llama_image_free(image);
    llama_diffusion_free(ctx);

    return 0;
}
