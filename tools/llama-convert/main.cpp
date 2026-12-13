#include "convert.h"
#include "tensor-map.h"

#include <cstdio>
#include <cstring>
#include <string>

static void print_usage(const char * prog) {
    printf("Usage: %s <subcommand> [options]\n", prog);
    printf("\nSubcommands:\n");
    printf("  diffusion    Convert diffusion model (VAE, UNet, DiT, CLIP)\n");
    printf("  lora         Convert LoRA weights\n");
    printf("  controlnet   Convert ControlNet weights\n");
    printf("  animatediff  Convert AnimateDiff motion module\n");
    printf("\nOptions:\n");
    printf("  -i, --input PATH       Input safetensors file or directory\n");
    printf("  -o, --output PATH      Output GGUF file\n");
    printf("  --outtype TYPE         f32, f16, bf16, q8_0, q4_k, q5_k, q6_k (default: f16)\n");
    printf("  -t, --type TYPE        Component: vae, unet, dit, text_encoder, full (default: full)\n");
    printf("  -a, --arch ARCH        Architecture (auto-detected if omitted):\n");
    printf("                         sd15, sd20, sdxl, sdxl_turbo, sdxl_lightning, flux, sd3,\n");
    printf("                         sd35_medium, sd35_large, sd35_large_turbo, wan, wan_moe,\n");
    printf("                         pixart, pixart_alpha, hunyuan_video, hunyuan_dit, ltx_video,\n");
    printf("                         lumina2, mochi, qwen_image, chroma, z_image, sana, auraflow,\n");
    printf("                         kolors, svd, cogvideo, playground_v25, opensora, latte,\n");
    printf("                         modelscope, cascade, deepfloyd_if, kandinsky3\n");
    printf("  -v, --verbose          Verbose output\n");
    printf("  -h, --help             Show this help\n");
    printf("\nExamples:\n");
    printf("  %s diffusion -i model.safetensors -o model-f16.gguf\n", prog);
    printf("  %s diffusion -i ./sd15/ -o sd15-vae-f16.gguf -t vae\n", prog);
    printf("  %s diffusion -i flux-dev/ -o flux-q8_0.gguf --outtype q8_0 -a flux\n", prog);
    printf("  %s lora -i lora.safetensors -o lora.gguf\n", prog);
    printf("  %s controlnet -i canny.safetensors -o canny.gguf\n", prog);
    printf("  %s animatediff -i motion.safetensors -o motion.gguf\n", prog);
}

struct cli_args {
    std::string subcommand;
    std::string input;
    std::string output;
    std::string outtype   = "f16";
    std::string type      = "full";
    std::string arch;
    bool verbose = false;
};

static bool parse_args(int argc, char ** argv, cli_args & args) {
    if (argc < 2) {
        return false;
    }

    args.subcommand = argv[1];

    // Check if first arg is help
    if (args.subcommand == "-h" || args.subcommand == "--help") {
        return false;
    }

    for (int i = 2; i < argc; i++) {
        std::string arg = argv[i];

        if (arg == "-i" || arg == "--input") {
            if (++i >= argc) { fprintf(stderr, "Error: %s requires a value\n", arg.c_str()); return false; }
            args.input = argv[i];
        } else if (arg == "-o" || arg == "--output") {
            if (++i >= argc) { fprintf(stderr, "Error: %s requires a value\n", arg.c_str()); return false; }
            args.output = argv[i];
        } else if (arg == "--outtype") {
            if (++i >= argc) { fprintf(stderr, "Error: %s requires a value\n", arg.c_str()); return false; }
            args.outtype = argv[i];
        } else if (arg == "-t" || arg == "--type") {
            if (++i >= argc) { fprintf(stderr, "Error: %s requires a value\n", arg.c_str()); return false; }
            args.type = argv[i];
        } else if (arg == "-a" || arg == "--arch") {
            if (++i >= argc) { fprintf(stderr, "Error: %s requires a value\n", arg.c_str()); return false; }
            args.arch = argv[i];
        } else if (arg == "-v" || arg == "--verbose") {
            args.verbose = true;
        } else if (arg == "-h" || arg == "--help") {
            return false;
        } else {
            fprintf(stderr, "Error: unknown option: %s\n", arg.c_str());
            return false;
        }
    }

    if (args.input.empty()) {
        fprintf(stderr, "Error: --input is required\n");
        return false;
    }

    // Auto-generate output path if not specified
    if (args.output.empty()) {
        std::string base = args.input;
        // Strip trailing slash
        while (!base.empty() && (base.back() == '/' || base.back() == '\\')) {
            base.pop_back();
        }
        // Strip extension
        size_t dot = base.rfind('.');
        size_t slash = base.rfind('/');
        if (dot != std::string::npos && (slash == std::string::npos || dot > slash)) {
            base = base.substr(0, dot);
        }
        args.output = base + "-" + args.outtype + ".gguf";
    }

    return true;
}

int main(int argc, char ** argv) {
    cli_args args;

    if (!parse_args(argc, argv, args)) {
        print_usage(argv[0]);
        return 1;
    }

    printf("llama-convert: %s\n", args.subcommand.c_str());
    printf("  Input:  %s\n", args.input.c_str());
    printf("  Output: %s\n", args.output.c_str());

    OutputType out_type = parse_output_type(args.outtype);

    if (args.subcommand == "diffusion") {
        ModelArch arch = ModelArch::UNKNOWN;
        if (!args.arch.empty()) {
            arch = parse_model_arch(args.arch);
            if (arch == ModelArch::UNKNOWN) {
                fprintf(stderr, "Error: unknown architecture: %s\n", args.arch.c_str());
                return 1;
            }
        }

        ModelComponent component = parse_model_component(args.type);

        printf("  Type:   %s\n", model_component_name(component));
        printf("  Format: %s\n", output_type_name(out_type));
        if (arch != ModelArch::UNKNOWN) {
            printf("  Arch:   %s\n", model_arch_name(arch));
        } else {
            printf("  Arch:   auto-detect\n");
        }
        printf("\n");

        return convert_diffusion(args.input, args.output, component, arch, out_type, args.verbose);
    }

    if (args.subcommand == "lora") {
        printf("  Format: %s\n\n", output_type_name(out_type));
        return convert_lora(args.input, args.output, out_type, args.verbose);
    }

    if (args.subcommand == "controlnet") {
        printf("  Format: %s\n\n", output_type_name(out_type));
        return convert_controlnet(args.input, args.output, out_type, args.verbose);
    }

    if (args.subcommand == "animatediff") {
        printf("  Format: %s\n\n", output_type_name(out_type));
        return convert_animatediff(args.input, args.output, out_type, args.verbose);
    }

    fprintf(stderr, "Error: unknown subcommand: %s\n", args.subcommand.c_str());
    print_usage(argv[0]);
    return 1;
}
