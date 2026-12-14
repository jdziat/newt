// Native C++/GGML CLI for Lightricks/LTX-2.5 Flow-Matching LoRA & LittleBit QAT Training.
//
// Subcommands:
//   init           Dual-SVID initialization of LittleBit latents GGUF from dense LTX-2.5 DiT GGUF
//   cache-teacher  Precompute offline teacher velocity cache (`LTXC`) for zero-teacher-VRAM QAT
//   train-lora     Flow-matching LoRA training (F32 or BF16+SR) -> Llama LoRA GGUF export
//   train-qat      LittleBit QAT (live teacher or `--teacher-cache`, F32 / BF16+SR / `--scales-only`,
//                  GSQ / RelaxQAT / QuEST / MXFP4 STE, cautious optimizers) -> LittleBit GGUF export
//   export         Export trained LittleBit latents/ckpt GGUF to deployable LittleBit LTX-2.5 GGUF

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include "llama-ltx2.h"
#include "llama-ltx2-train.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

static void usage() {
    fprintf(stderr,
        "usage: llama-ltx2-train init|cache-teacher|train-lora|train-qat|export [options]\n"
        "  --model F                 dense LTX-2.5 DiT GGUF\n"
        "  --samples F               LTXS precomputed video+audio+conditioning sample pack\n"
        "  --init-from F             LittleBit latents GGUF (from init subcommand or ltx25.py)\n"
        "  --resume F                QAT checkpoint (ckpt.gguf); implies --init-from F\n"
        "  --ckpt F                  export: latents or checkpoint GGUF\n"
        "  --out DIR|F               train-qat: run dir (ckpt.gguf); init/cache-teacher/train-lora/export: output file\n"
        "  --export-out F            train-qat/train-lora: export deployable GGUF after training\n"
        "  --teacher-cache F         train-qat: offline LTXC teacher velocity cache (zero live teacher forward)\n"
        "  --cache-entries N (16)    cache-teacher: number of (sample, timestep) velocity targets to cache\n"
        "  --bpw X (1.0)             init: LittleBit bits-per-weight budget\n"
        "  --no-residual             init: disable residual LittleBit path\n"
        "  --rank-align N (8)        init: align factor rank to multiple of N\n"
        "  --targets all|attn|ff|video (all)  target block linear subset\n"
        "  --rank N (8)  --alpha X (8.0)      train-lora: LoRA rank and alpha\n"
        "  --adapter-dtype f32|bf16 (f32)     train-lora: LoRA parameter precision\n"
        "  --latent-dtype f32|bf16 (f32)      train-qat: latent U/V precision (bf16 uses stochastic rounding)\n"
        "  --scales-only                      train-qat: Tier 2A packed 1-bit frozen signs, train F32 scales only\n"
        "  --optimizer NAME (adamw)           adamw|adamw8bit|adamw4bit|lion|lion8bit|lion4bit|meqmuon|resqadam|adopt|apollo|dion\n"
        "  --cautious                         enable Cautious sign-alignment update mask\n"
        "  --q8-block N (128)                 block size for quantized optimizers\n"
        "  --steps N (10)  --stop-at N (0)    optimizer steps and optional early stop\n"
        "  --lr X (1e-3)   --matrix-lr X      learning rate (scales / matrix latents)\n"
        "  --warmup X (0.05)  --clip X (1.0)  warmup fraction and global gradient clip\n"
        "  --audio-weight X (1.0)             relative weight on audio velocity MSE\n"
        "  --hidden-lam X (0.0)               per-block hidden-state MSE distillation weight\n"
        "  --flow-weight X (0.0)              rectified-flow velocity anchor weight\n"
        "  --gsq-anneal --gsq-k-start X (8) --gsq-k-end X (48) --gsq-noise-start X (0)\n"
        "  --relax-start X (0) --relax-cutoff X (0.5)  --trust-radius X (0)\n"
        "  --act-mxfp4 --mxfp4-block 16|32 (16)  --export-act-bits 16|8|6|4 (16)\n"
        "  --seed N (42)  --threads N (4)  --device cpu|gpu (gpu)\n");
}

static ggml_backend_t open_backend(const std::string & dev, int threads) {
    if (dev == "gpu" || dev == "cuda") {
        if (ggml_backend_dev_t d = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)) {
            if (ggml_backend_t b = ggml_backend_dev_init(d, nullptr)) return b;
        }
    }
    ggml_backend_t b = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (b && threads > 0) ggml_backend_cpu_set_n_threads(b, threads);
    return b;
}

int main(int argc, char ** argv) {
#ifdef _WIN32
    if (!getenv("GGML_CUDA_DISABLE_GRAPHS")) { _putenv_s("GGML_CUDA_DISABLE_GRAPHS", "1"); }
#else
    setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 0);
#endif
    if (argc < 2) { usage(); return 2; }
    const std::string cmd = argv[1];
    if (cmd == "-h" || cmd == "--help") { usage(); return 0; }

    std::string model, samples_path, init_from, resume, ckpt, out, export_out, teacher_cache;
    std::string targets_s = "all", optimizer = "adamw", adapter_dtype = "f32", latent_dtype = "f32", device = "gpu";
    double bpw = 1.0;
    bool residual = true, scales_only = false, cautious = false, gsq_anneal = false, act_mxfp4 = false;
    int rank_align = 8, cache_entries = 16, rank = 8, q8_block = 128, steps = 10, stop_at = 0;
    int mxfp4_block = 16, export_act_bits = 16, threads = 4;
    float alpha = 8.0f, lr = 1e-3f, matrix_lr = -1.0f, warmup = 0.05f, clip = 1.0f;
    float audio_weight = 1.0f, hidden_lam = 0.0f, flow_weight = 0.0f;
    float gsq_k_start = 8.0f, gsq_k_end = 48.0f, gsq_noise_start = 0.0f, gsq_noise_cutoff = 0.8f;
    float relax_start = 0.0f, relax_cutoff = 0.5f, trust_radius = 0.0f;
    uint64_t seed = 42;

    auto next = [&](int & i) -> std::string {
        if (i + 1 >= argc) throw std::runtime_error(std::string("missing argument for ") + argv[i]);
        return argv[++i];
    };

    try {
        for (int i = 2; i < argc; ++i) {
            const std::string k = argv[i];
            if      (k == "--model")            model = next(i);
            else if (k == "--samples")          samples_path = next(i);
            else if (k == "--init-from")        init_from = next(i);
            else if (k == "--resume")           resume = next(i);
            else if (k == "--ckpt")             ckpt = next(i);
            else if (k == "--out")              out = next(i);
            else if (k == "--export-out")       export_out = next(i);
            else if (k == "--teacher-cache")    teacher_cache = next(i);
            else if (k == "--cache-entries")    cache_entries = std::stoi(next(i));
            else if (k == "--bpw")              bpw = std::stod(next(i));
            else if (k == "--no-residual")      residual = false;
            else if (k == "--rank-align")       rank_align = std::stoi(next(i));
            else if (k == "--targets")          targets_s = next(i);
            else if (k == "--rank")             rank = std::stoi(next(i));
            else if (k == "--alpha")            alpha = std::stof(next(i));
            else if (k == "--adapter-dtype")    adapter_dtype = next(i);
            else if (k == "--latent-dtype")     latent_dtype = next(i);
            else if (k == "--scales-only")      scales_only = true;
            else if (k == "--optimizer")        optimizer = next(i);
            else if (k == "--cautious")         cautious = true;
            else if (k == "--q8-block")         q8_block = std::stoi(next(i));
            else if (k == "--steps")            steps = std::stoi(next(i));
            else if (k == "--stop-at")          stop_at = std::stoi(next(i));
            else if (k == "--lr")               lr = std::stof(next(i));
            else if (k == "--matrix-lr")        matrix_lr = std::stof(next(i));
            else if (k == "--warmup")           warmup = std::stof(next(i));
            else if (k == "--clip")             clip = std::stof(next(i));
            else if (k == "--audio-weight")     audio_weight = std::stof(next(i));
            else if (k == "--hidden-lam")       hidden_lam = std::stof(next(i));
            else if (k == "--flow-weight")      flow_weight = std::stof(next(i));
            else if (k == "--gsq-anneal")       gsq_anneal = true;
            else if (k == "--gsq-k-start")      gsq_k_start = std::stof(next(i));
            else if (k == "--gsq-k-end")        gsq_k_end = std::stof(next(i));
            else if (k == "--gsq-noise-start")  gsq_noise_start = std::stof(next(i));
            else if (k == "--gsq-noise-cutoff") gsq_noise_cutoff = std::stof(next(i));
            else if (k == "--relax-start")      relax_start = std::stof(next(i));
            else if (k == "--relax-cutoff")     relax_cutoff = std::stof(next(i));
            else if (k == "--trust-radius")     trust_radius = std::stof(next(i));
            else if (k == "--act-mxfp4")        act_mxfp4 = true;
            else if (k == "--mxfp4-block")      mxfp4_block = std::stoi(next(i));
            else if (k == "--export-act-bits")  export_act_bits = std::stoi(next(i));
            else if (k == "--seed")             seed = std::stoull(next(i));
            else if (k == "--threads")          threads = std::stoi(next(i));
            else if (k == "--device")           device = next(i);
            else { fprintf(stderr, "unknown option %s\n", k.c_str()); usage(); return 2; }
        }

        if (model.empty()) throw std::runtime_error("ltx2-train: --model is required");
        if (matrix_lr < 0.0f) matrix_lr = lr;

        struct ltx2_ctx * m = ltx2_load(model.c_str(), nullptr);
        if (!m) throw std::runtime_error("ltx2-train: failed to load LTX-2.5 DiT " + model);

        ggml_backend_t be = open_backend(device, threads);
        if (!be) { ltx2_free(m); throw std::runtime_error("ltx2-train: failed to initialize backend"); }

        if (cmd == "init") {
            if (out.empty()) throw std::runtime_error("ltx2-train init: --out is required");
            ltx2_init_opts io;
            io.bpw = bpw; io.residual = residual; io.rank_align = rank_align;
            io.seed = seed; io.targets = ltx2_parse_target_group(targets_s);
            ltx2_init_latents_gguf(m, io, out);
        } else if (cmd == "cache-teacher") {
            if (samples_path.empty() || out.empty()) throw std::runtime_error("ltx2-train cache-teacher: --samples and --out required");
            const auto samples = ltx2_load_samples(samples_path);
            ltx2_cache_teacher(m, samples, cache_entries, seed, out, be);
        } else if (cmd == "train-lora") {
            if (samples_path.empty()) throw std::runtime_error("ltx2-train train-lora: --samples required");
            const auto samples = ltx2_load_samples(samples_path);
            ltx2_lora_train_opts lo;
            lo.rank = rank; lo.alpha = alpha; lo.optimizer = optimizer;
            lo.adapter_type = (adapter_dtype == "bf16") ? GGML_TYPE_BF16 : GGML_TYPE_F32;
            lo.targets = ltx2_parse_target_group(targets_s);
            lo.steps = steps; lo.lr = lr; lo.warmup = warmup; lo.clip = clip;
            lo.audio_weight = audio_weight; lo.q8_block = q8_block; lo.cautious = cautious;
            lo.seed = seed; lo.export_out = !export_out.empty() ? export_out : out;
            ltx2_train_lora(m, samples, lo, be);
        } else if (cmd == "train-qat") {
            if (samples_path.empty()) throw std::runtime_error("ltx2-train train-qat: --samples required");
            const std::string src_lat = !resume.empty() ? resume : init_from;
            if (src_lat.empty()) throw std::runtime_error("ltx2-train train-qat: --init-from or --resume required");
            const ggml_type ltype = (latent_dtype == "bf16") ? GGML_TYPE_BF16 : GGML_TYPE_F32;
            auto st = ltx2_load_qat_student(src_lat, m, be, ltype, scales_only);
            const auto samples = ltx2_load_samples(samples_path);
            ltx2_qat_train_opts qo;
            qo.optimizer = optimizer; qo.latent_type = ltype; qo.scales_only = st->scales_only;
            qo.cautious = cautious; qo.q8_block = q8_block; qo.steps = steps; qo.stop_at = stop_at;
            qo.lr = lr; qo.matrix_lr = matrix_lr; qo.warmup = warmup; qo.clip = clip;
            qo.audio_weight = audio_weight; qo.hidden_lam = hidden_lam; qo.flow_weight = flow_weight;
            qo.gsq_anneal = gsq_anneal; qo.gsq_k_start = gsq_k_start; qo.gsq_k_end = gsq_k_end;
            qo.gsq_noise_start = gsq_noise_start; qo.gsq_noise_cutoff = gsq_noise_cutoff;
            qo.relax_start = relax_start; qo.relax_cutoff = relax_cutoff; qo.trust_radius = trust_radius;
            qo.act_mxfp4 = act_mxfp4; qo.mxfp4_block = mxfp4_block; qo.seed = seed;
            qo.teacher_cache = teacher_cache; qo.out_dir = out; qo.resume = resume;
            qo.export_out = export_out; qo.export_act_bits = export_act_bits;
            ltx2_train_qat(m, model, *st, samples, qo, be);
        } else if (cmd == "export") {
            if (ckpt.empty() || out.empty()) throw std::runtime_error("ltx2-train export: --ckpt and --out required");
            auto st = ltx2_load_qat_student(ckpt, m, be);
            ltx2_export_littlebit_gguf(model, *st, out, export_act_bits);
            fprintf(stderr, "wrote %s\n", out.c_str());
        } else {
            fprintf(stderr, "unknown subcommand %s\n", cmd.c_str());
            usage();
            ggml_backend_free(be);
            ltx2_free(m);
            return 2;
        }

        ggml_backend_free(be);
        ltx2_free(m);
        return 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
