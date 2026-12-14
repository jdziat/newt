// llama-lbqat: native C++ LittleBit QAT, Whitened Dual-SVID Init, GSQ, QuEST, Chunked JSD/Skew KL, and RCO Solver.
//
//   llama-lbqat init           --model dense.gguf --bpw X [--bpw-schedule F] [--init-whiten none|diag|cholesky] [--train-ids ids.npy] [--refine-hg N] --out latents.gguf
//   llama-lbqat train          --model dense.gguf --init-from latents.gguf --train-ids train_ids.npy [--val-ids val_ids.npy] --out DIR --steps N ...
//   llama-lbqat export         --model dense.gguf --ckpt DIR/ckpt.gguf --out student.gguf
//   llama-lbqat eval           --model dense.gguf --val-ids val_ids.npy [--ckpt DIR/ckpt.gguf]
//   llama-lbqat rco-bpw        --sensitivities s0,s1,... --params p0,p1,... --target-bpw X [--min-bpw X] [--max-bpw X] [--out bpw.json]
//   llama-lbqat rco-experts    --importance e0,e1,... --keep K
//   llama-lbqat rco-expert-bpw --sensitivities s0,s1,... --freqs f0,f1,... --target-bpw X [--min-bpw X] [--max-bpw X] [--freq-exp X]
//   llama-lbqat rco-hybrid-expert-bpw --sensitivities s0,... --freqs f0,... --router-l2 r0,... --target-bpw X [--w-freq 0.5] [--w-router 0.5]
//   llama-lbqat moe-stage1     --n-experts E --top-k K --d-model D --d-ff F [--shared-groups G] [--shared-rank R] [--expert-rank R] [--steps N] [--fp8-latents] [--healing-lora-rank R] [--error-compensate] [--trismoe-nullspace] [--trismoe-backbone-rank R] [--kbvq-bias] [--entropy-codec none|golomb_rice|rans|nwc] [--device cpu|gpu] [--out metrics.json]
//   llama-lbqat rlvr-opd       (--self-test | --input rollouts.jsonl) [--algo grpo|dr_grpo|dapo] [--opd-mode rkl|jsd|fkl|token_adv] [--opd-weight X] [--kl-coef X] [--stop-token-boost X] [--steps N] [--device cpu|gpu] [--out metrics.json]
//   llama-lbqat tequila-export [--d-out M] [--d-in N] [--tequila-lambda X] [--bench-iters N] [--out summary.json]
#include "llama-lbqat-train.h"
#include "llama-lbqat-init.h"
#include "llama-lbqat-moe.h"
#include "llama-gsq-rco.h"
#include "llama-moe-calib.h"
#include "llama-quest-hadamard.h"
#include "llama-tequila.h"
#include "llama-cross-tok.h"
#include "llama-rlvr.h"
#include "llama-trismoe.h"
#include "llama-entropy-weights.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

static void usage() {
    fprintf(stderr,
        "usage: llama-lbqat init|cache-teacher|train|export|eval|rco-bpw|rco-experts|rco-expert-bpw|rco-hybrid-expert-bpw|rco-casp|paretoq-hybrid|moe-stage1|rlvr-opd|tequila-export [options]\n"
        "  --model F          dense qwen3 GGUF (teacher, frozen embedding / norms / head, export base)\n"
        "  --init-from F      latents GGUF (init subcommand or export_latents.py) or a checkpoint of this tool\n"
        "  --resume F         checkpoint (ckpt.gguf) of this tool: parameters AND optimizer state; implies --init-from F\n"
        "  --train-ids F      .npy token ids        --val-ids F  .npy token ids (held-out)    --val-seqs N (16)\n"
        "  --out DIR|F        train: run directory (ckpt.gguf, log.jsonl); init / cache-teacher / export / rco-bpw / moe-stage1 / rlvr-opd / tequila-export: output file\n"
        "  --export-out F     train: also export the final student to this LittleBit GGUF\n"
        "  --topk N (64)      cache-teacher: number of top teacher logits to cache per position\n"
        "  --max-seqs N (0)   cache-teacher: cap number of sequences cached (0 = all sequences in --train-ids)\n"
        "  --topk-cache F     train: offline LBK1 Top-K teacher logit cache (eliminates live teacher VRAM)\n"
        "  --ce-weight X (0)  train: optional next-token CE weight paired with --topk-cache\n"
        "  --latent-dtype f32|bf16 (f32)   train: latent U/V precision (bf16 uses stochastic rounding; scales h/g/l stay f32)\n"
        "  --loss-normalization paper|official (paper)   distillation KL/MSE normalization mode\n"
        "  --scales-only      train: Tier 2A packed 1-bit frozen signs, train F32 scales (h, g, l) only\n"
        "  --steps N          total steps of the schedule       --stop-at N  stop early, schedule unchanged\n"
        "  --seq N (2048)  --batch N (4: sequences per optimizer step, accumulated one at a time)\n"
        "  --lr X (8e-5)   --matrix-lr X (default --lr)   --warmup X (0.02)   --lam X (10)   --clip X (1.0, 0 = off)\n"
        "  --optimizer adamw|adamw8bit|adamw4bit|lion|lion8bit|lion4bit|meqmuon|resqadam|adopt|apollo|dion|dion3|mars_m|schedule_free   rule of the latents (scales are AdamW)\n"
        "  --q8-block N (128)          block size for 8-bit / 4-bit quantized optimizers\n"
        "  --cautious                  Cautious sign-alignment update mask (arXiv 2411.16085)\n"
        "  --cwd                       Cautious Weight Decay (ICLR 2026): WD only where upd * w >= 0\n"
        "  --polar-express             Polar Express minimax degree-5 NS schedule for MeqMuon/NorMuon\n"
        "  --wsds                      WSD-S (Warmup-Stable-Decay 1-sqrt) learning-rate schedule\n"
        "  --gsq-anneal                GSQ temperature-annealed SmoothSign sharpness k(t) (arXiv 2604.18556)\n"
        "  --gsq-k-start X (8.0)  --gsq-k-end X (48.0)   GSQ SmoothSign sharpness range\n"
        "  --gsq-noise-start X (0.0)  --gsq-noise-cutoff X (0.8)   GSQ 2-class logistic noise scale & cutoff\n"
        "  --relax-start X (0.0)  --relax-cutoff X (0.5)           RelaxQAT continuous dense-skip annealing\n"
        "  --act-mxfp4  --mxfp4-block 16|32 (16)                   Quartet II MS-EDEN NVFP4/MXFP4 activation STE\n"
        "  --init-nabf  --nabf-thresh X (1e-3)                     init: NABF null-space binary factorization\n"
        "  --trust-radius X (0.0)      QuEST trust-region STE gradient mask radius (0 = off)\n"
        "  --loss-type kl|rkl|jsd|skew_fkl|skew_rkl   distillation divergence (default kl)\n"
        "  --jsd-beta X (0.5)  --skew-alpha X (0.1)   JSD / skewed-KL mixing parameter\n"
        "  --lm-head-chunk N (0)       chunked LM head over token chunks (0 = full [V, T] logits)\n"
        "  --offload-activations       offload checkpointed layer boundaries to host CPU RAM (implies --grad-ckpt)\n"
        "  --init-whiten none|diag|cholesky|attn-hessian   init: Dual-SVID whitening mode\n"
        "  --whiten-alpha X (0.5)  --refine-hg N (2)  --calib-seqs N (8)  --bpw-schedule F  --hadamard-block N (0)\n"
        "  --sparse-ratio X (0.0)  --sparse-iters N (2)    init: OATS/RS-MoE sparse outlier residual\n"
        "  --attn-sparsity X (0.7)                         rco-casp: measured attention sparsity\n"
        "  --resqadam-rank N (32)  --resqadam-interval N (400)   ResQAdam subspace rank and SVD refresh interval\n"
        "  --teacher-bits 4|8|16|32    precision of the teacher linears (default 16: as stored)\n"
        "  --bpw X / --no-residual     bit-width budget and residual flag\n"
        "  --act-bits 16               activation quantization is not ported (anything but 16 is refused)\n"
        "  --rows a,b,c,...   parity runs: the sequence index of every micro-batch, instead of the seeded shuffle\n"
        "  --attn auto|flash|softmax   attention kernel (auto: softmax on GPU, flash on CPU)\n"
        "  --grad-ckpt        recompute the decoder layers in the backward\n"
        "  --seed N  --log-every N  --eval-every N  --save-every N  --threads N  --device cpu|gpu\n"
        "\n"
        "moe-stage1 options (Native C++ MoE + Sub-MoE Stage-1 Error-Compensating QAT):\n"
        "  --n-experts N (16)        --top-k N (2)              --d-model N (32)        --d-ff N (64)\n"
        "  --shared-groups K (0)     --shared-rank N (4)        --expert-rank N (4)     --n-tok N (32)\n"
        "  --fp8-latents             enable FP8 E4M3FN live latent checkpoint round-trip & compression report\n"
        "  --healing-lora-rank N (0) attach FP32-merged Healing LoRA (rank N) to shared expert & verify parity\n"
        "  --error-compensate        enable upstream quantization error compensation (--no-error-compensate to disable)\n"
        "  --trismoe-nullspace       project per-expert quantization error into routed-activation null space\n"
        "  --trismoe-backbone-rank N (0)  extract unquantized shared spectral backbone (rank N) across experts\n"
        "  --kbvq-bias               fit exact KBVQ-MoE channel-wise bias correction on routed expert outputs\n"
        "  --entropy-codec none|golomb_rice|rans|nwc (none)  sub-1-bit entropy coding & roundtrip verification\n"
        "\n"
        "rlvr-opd options (Native C++ Stage-3 On-Policy Distillation + GRPO/Dr.GRPO/DAPO RLVR):\n"
        "  --self-test               run built-in synthetic math + UTF-8 JSON/tool-call RLVR + OPD batch\n"
        "  --input F | --rollouts F  JSONL file of prompt/rollout groups with verifier expectations\n"
        "  --algo grpo|dr_grpo|dapo (dr_grpo)   RLVR policy gradient algorithm\n"
        "  --opd-mode rkl|jsd|fkl|token_adv (rkl)  On-Policy Distillation divergence mode\n"
        "  --opd-weight X (0.5)      OPD distillation loss weight paired with RLVR\n"
        "  --kl-coef X (0.04)        Schulman K3 KL reference penalty coefficient\n"
        "  --stop-token-boost X (2.0)  loss mask multiplier on </think> and <|im_end|>\n"
        "\n"
        "tequila-export options (Native C++ Tequila 1.58-bit TQ1_58 Export & Benchmark):\n"
        "  --d-out N (256)           --d-in N (256)             --tequila-lambda X (1e-3)   --bench-iters N (20)\n");
}

static std::vector<double> parse_csv_f64(const std::string & s) {
    std::vector<double> out;
    for (size_t p0 = 0; p0 < s.size();) {
        size_t p1 = s.find(',', p0);
        if (p1 == std::string::npos) p1 = s.size();
        out.push_back(std::atof(s.substr(p0, p1 - p0).c_str()));
        p0 = p1 + 1;
    }
    return out;
}

struct args_t {
    std::string attn = "auto", rows_csv, cmd, model, init_from, resume, train_ids, val_ids, out, export_out, optimizer = "adamw", device = "gpu", ckpt;
    std::string loss_type = "kl", loss_normalization = "paper", latent_dtype = "f32", topk_cache, init_whiten = "none", bpw_schedule;
    std::string sensitivities_csv, params_csv, importance_csv, freqs_csv, router_l2_csv;
    std::string rollouts_jsonl, rlvr_algo = "dr_grpo", opd_mode = "rkl", entropy_codec = "none";
    int64_t steps = 0, stop_at = 0, log_every = 10, eval_every = 200, save_every = 500, max_seqs = 0;
    int seq = 2048, batch = 4, val_seqs = 16, teacher_bits = 16, act_bits = 16, threads = 8, topk = 64;
    int resqadam_rank = 32, resqadam_interval = 400, q8_block = 128;
    int lm_head_chunk = 0, refine_hg = 2, calib_seqs = 8, hadamard_block = 0, keep_experts = 0, sparse_iters = 2, mxfp4_block = 16;
    int shared_groups = 0, shared_rank = 4, expert_rank = 4, n_experts = 16, top_k = 2, d_model = 32, d_ff = 64, n_tok = 32, healing_lora_rank = 0;
    int trismoe_backbone_rank = 0;
    int d_out = 256, d_in = 256, bench_iters = 20;
    float lr = 8e-5f, matrix_lr = -1.0f, warmup = 0.02f, lam = 10.0f, clip = 1.0f, bpw = -1.0f, ce_weight = 0.0f;
    float gsq_k_start = 8.0f, gsq_k_end = 48.0f, gsq_noise_start = 0.0f, gsq_noise_cutoff = 0.8f;
    float relax_start = 0.0f, relax_cutoff = 0.5f;
    float trust_radius = 0.0f, jsd_beta = 0.5f, skew_alpha = 0.1f, whiten_alpha = 0.5f;
    float opd_weight = 0.5f, kl_coef = 0.04f, stop_token_boost = 2.0f, tequila_lambda = 1e-3f;
    double target_bpw = 1.0, min_bpw = 0.5, max_bpw = 2.0, freq_exp = 1.0, w_freq = 0.5, w_router = 0.5, sparse_ratio = 0.0, attn_sparsity = 0.7, nabf_thresh = 1e-3;
    bool no_residual = false, grad_ckpt = false, exact_f32 = false, cautious = false, cautious_wd = false, polar_express = false, wsds_schedule = false, gsq_anneal = false, offload_activations = false, init_nabf = false, act_mxfp4 = false, scales_only = false;
    bool fp8_latents = false, error_compensate = false, self_test = false, lr_set = false;
    bool trismoe_nullspace = false, kbvq_bias = false;
    uint64_t seed = 0;
};

static bool parse(int argc, char ** argv, args_t & a) {
    if (argc < 2) return false;
    a.cmd = argv[1];
    for (int i = 2; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() -> const char * { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", k.c_str()); exit(2); } return argv[++i]; };
        if      (k == "--model") a.model = val();
        else if (k == "--init-from") a.init_from = val();
        else if (k == "--resume") a.resume = val();
        else if (k == "--ckpt") a.ckpt = val();
        else if (k == "--rows") a.rows_csv = val();
        else if (k == "--train-ids") a.train_ids = val();
        else if (k == "--val-ids") a.val_ids = val();
        else if (k == "--out") a.out = val();
        else if (k == "--export-out") a.export_out = val();
        else if (k == "--optimizer") a.optimizer = val();
        else if (k == "--q8-block") a.q8_block = atoi(val());
        else if (k == "--cautious") a.cautious = true;
        else if (k == "--cwd") a.cautious_wd = true;
        else if (k == "--polar-express") a.polar_express = true;
        else if (k == "--wsds") a.wsds_schedule = true;
        else if (k == "--gsq-anneal") a.gsq_anneal = true;
        else if (k == "--gsq-k-start") a.gsq_k_start = (float) atof(val());
        else if (k == "--gsq-k-end") a.gsq_k_end = (float) atof(val());
        else if (k == "--gsq-noise-start") a.gsq_noise_start = (float) atof(val());
        else if (k == "--gsq-noise-cutoff") a.gsq_noise_cutoff = (float) atof(val());
        else if (k == "--relax-start") a.relax_start = (float) atof(val());
        else if (k == "--relax-cutoff") a.relax_cutoff = (float) atof(val());
        else if (k == "--act-mxfp4") a.act_mxfp4 = true;
        else if (k == "--mxfp4-block") a.mxfp4_block = atoi(val());
        else if (k == "--init-nabf") a.init_nabf = true;
        else if (k == "--nabf-thresh") a.nabf_thresh = atof(val());
        else if (k == "--trust-radius") a.trust_radius = (float) atof(val());
        else if (k == "--loss-type") a.loss_type = val();
        else if (k == "--loss-normalization") a.loss_normalization = val();
        else if (k == "--latent-dtype") a.latent_dtype = val();
        else if (k == "--topk-cache") a.topk_cache = val();
        else if (k == "--topk") a.topk = atoi(val());
        else if (k == "--max-seqs") a.max_seqs = atoll(val());
        else if (k == "--ce-weight") a.ce_weight = (float) atof(val());
        else if (k == "--scales-only") a.scales_only = true;
        else if (k == "--jsd-beta") a.jsd_beta = (float) atof(val());
        else if (k == "--skew-alpha") a.skew_alpha = (float) atof(val());
        else if (k == "--lm-head-chunk") a.lm_head_chunk = atoi(val());
        else if (k == "--offload-activations") a.offload_activations = true;
        else if (k == "--init-whiten") a.init_whiten = val();
        else if (k == "--whiten-alpha") a.whiten_alpha = (float) atof(val());
        else if (k == "--refine-hg") a.refine_hg = atoi(val());
        else if (k == "--calib-seqs") a.calib_seqs = atoi(val());
        else if (k == "--bpw-schedule") a.bpw_schedule = val();
        else if (k == "--hadamard-block") a.hadamard_block = atoi(val());
        else if (k == "--sparse-ratio") a.sparse_ratio = atof(val());
        else if (k == "--sparse-iters") a.sparse_iters = atoi(val());
        else if (k == "--attn-sparsity") a.attn_sparsity = atof(val());
        else if (k == "--sensitivities") a.sensitivities_csv = val();
        else if (k == "--params") a.params_csv = val();
        else if (k == "--importance") a.importance_csv = val();
        else if (k == "--freqs") a.freqs_csv = val();
        else if (k == "--router-l2") a.router_l2_csv = val();
        else if (k == "--w-freq") a.w_freq = atof(val());
        else if (k == "--w-router") a.w_router = atof(val());
        else if (k == "--target-bpw") a.target_bpw = atof(val());
        else if (k == "--min-bpw") a.min_bpw = atof(val());
        else if (k == "--max-bpw") a.max_bpw = atof(val());
        else if (k == "--freq-exp") a.freq_exp = atof(val());
        else if (k == "--keep") a.keep_experts = atoi(val());
        else if (k == "--resqadam-rank") a.resqadam_rank = atoi(val());
        else if (k == "--resqadam-interval") a.resqadam_interval = atoi(val());
        else if (k == "--device") a.device = val();
        else if (k == "--steps") a.steps = atoll(val());
        else if (k == "--stop-at") a.stop_at = atoll(val());
        else if (k == "--log-every") a.log_every = atoll(val());
        else if (k == "--eval-every") a.eval_every = atoll(val());
        else if (k == "--save-every") a.save_every = atoll(val());
        else if (k == "--seq") a.seq = atoi(val());
        else if (k == "--batch") a.batch = atoi(val());
        else if (k == "--val-seqs") a.val_seqs = atoi(val());
        else if (k == "--teacher-bits") a.teacher_bits = atoi(val());
        else if (k == "--act-bits") a.act_bits = atoi(val());
        else if (k == "--threads") a.threads = atoi(val());
        else if (k == "--seed") a.seed = strtoull(val(), nullptr, 10);
        else if (k == "--lr") { a.lr = (float) atof(val()); a.lr_set = true; }
        else if (k == "--matrix-lr") a.matrix_lr = (float) atof(val());
        else if (k == "--warmup") a.warmup = (float) atof(val());
        else if (k == "--lam") a.lam = (float) atof(val());
        else if (k == "--clip") a.clip = (float) atof(val());
        else if (k == "--bpw") a.bpw = (float) atof(val());
        else if (k == "--no-residual") a.no_residual = true;
        else if (k == "--grad-ckpt") a.grad_ckpt = true;
        else if (k == "--attn") a.attn = val();
        else if (k == "--exact-f32") a.exact_f32 = true;
        else if (k == "--shared-groups") a.shared_groups = atoi(val());
        else if (k == "--shared-rank") a.shared_rank = atoi(val());
        else if (k == "--expert-rank") a.expert_rank = atoi(val());
        else if (k == "--n-experts") a.n_experts = atoi(val());
        else if (k == "--top-k") a.top_k = atoi(val());
        else if (k == "--d-model") a.d_model = atoi(val());
        else if (k == "--d-ff") a.d_ff = atoi(val());
        else if (k == "--n-tok") a.n_tok = atoi(val());
        else if (k == "--fp8-latents") a.fp8_latents = true;
        else if (k == "--healing-lora-rank") a.healing_lora_rank = atoi(val());
        else if (k == "--error-compensate") a.error_compensate = true;
        else if (k == "--no-error-compensate") a.error_compensate = false;
        else if (k == "--trismoe-nullspace") a.trismoe_nullspace = true;
        else if (k == "--trismoe-backbone-rank") a.trismoe_backbone_rank = atoi(val());
        else if (k == "--kbvq-bias") a.kbvq_bias = true;
        else if (k == "--entropy-codec") a.entropy_codec = val();
        else if (k == "--input" || k == "--rollouts") a.rollouts_jsonl = val();
        else if (k == "--self-test") a.self_test = true;
        else if (k == "--algo") a.rlvr_algo = val();
        else if (k == "--opd-mode") a.opd_mode = val();
        else if (k == "--opd-weight") a.opd_weight = (float) atof(val());
        else if (k == "--kl-coef") a.kl_coef = (float) atof(val());
        else if (k == "--stop-token-boost") a.stop_token_boost = (float) atof(val());
        else if (k == "--d-out") a.d_out = atoi(val());
        else if (k == "--d-in") a.d_in = atoi(val());
        else if (k == "--tequila-lambda") a.tequila_lambda = (float) atof(val());
        else if (k == "--bench-iters") a.bench_iters = atoi(val());
        else { fprintf(stderr, "unknown option %s\n", k.c_str()); return false; }
    }
    return true;
}

static ggml_backend_t init_backend(const std::string & device) {
    ggml_backend_load_all();
    if (device == "gpu") {
        if (ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)) {
            if (ggml_backend_t b = ggml_backend_dev_init(dev, nullptr)) return b;
        }
        fprintf(stderr, "no GPU backend in this build: using the CPU\n");
    }
    return ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
}

static void check_student(const args_t & a, const lbq_student & st) {
    if (a.act_bits != 16) throw std::runtime_error("lbqat: --act-bits " + std::to_string(a.act_bits) + ": activation quantization (W1Ax) is not ported to the native trainer; use scripts/littlebit/qat.py");
    if (a.bpw > 0 && st.bpw > 0 && std::fabs(a.bpw - st.bpw) > 1e-6) {
        throw std::runtime_error("lbqat: --bpw " + std::to_string(a.bpw) + " but the latents were initialised at " + std::to_string(st.bpw) + " (the ranks are fixed by the init)");
    }
    if (a.no_residual && st.any_residual) throw std::runtime_error("lbqat: --no-residual but the latents have residual paths");
    if (!a.no_residual && !st.any_residual && a.bpw > 0) throw std::runtime_error("lbqat: the latents have no residual paths (pass --no-residual)");
}

static void write_text_file(const std::string & path, const std::string & content) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("lbqat: cannot open for write: " + path);
    const bool ok = fwrite(content.data(), 1, content.size(), f) == content.size();
    const bool err = !ok || ferror(f) != 0;
    const int rc = fclose(f);
    if (err || rc != 0) throw std::runtime_error("lbqat: write failed on " + path);
}

static int run_moe_stage1(const args_t & a) {
    if (a.d_model < 4 || a.d_ff < 4 || a.n_experts < 1 || a.top_k < 1 || a.top_k > a.n_experts) {
        throw std::runtime_error("lbqat moe-stage1: require d_model>=4, d_ff>=4, 1<=top_k<=n_experts");
    }
    if (a.shared_groups < 0 || a.shared_groups > a.n_experts) {
        throw std::runtime_error("lbqat moe-stage1: require 0 <= --shared-groups <= --n-experts");
    }
    if (a.shared_rank < 1 || a.expert_rank < 1 || a.n_tok < 1 || a.healing_lora_rank < 0) {
        throw std::runtime_error("lbqat moe-stage1: invalid rank or token count");
    }
    if (a.trismoe_backbone_rank < 0) {
        throw std::runtime_error("lbqat moe-stage1: --trismoe-backbone-rank must be >= 0");
    }
    if (a.entropy_codec != "none" && a.entropy_codec != "golomb_rice" &&
        a.entropy_codec != "rans" && a.entropy_codec != "nwc") {
        throw std::runtime_error("lbqat moe-stage1: --entropy-codec must be none|golomb_rice|rans|nwc");
    }

    const int64_t d_model   = a.d_model;
    const int64_t d_ff      = a.d_ff;
    const int64_t n_expert  = a.n_experts;
    const int64_t top_k     = a.top_k;
    const int64_t n_groups  = a.shared_groups;
    const int64_t n_tok     = a.n_tok;
    const int     steps     = (a.steps > 0) ? (int) a.steps : 25;
    const uint64_t seed     = a.seed ? a.seed : 1337ull;

    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.8f, 1.2f);

    llama_lb_moe_dense_teacher teacher;
    teacher.d_model  = d_model;
    teacher.d_ff     = d_ff;
    teacher.n_expert = n_expert;
    teacher.top_k    = top_k;
    teacher.router_w.resize((size_t) (n_expert * d_model));
    teacher.W_gate.resize((size_t) (n_expert * d_ff * d_model));
    teacher.W_up.resize((size_t) (n_expert * d_ff * d_model));
    teacher.W_down.resize((size_t) (n_expert * d_model * d_ff));

    const float r_scale = 1.0f / std::sqrt((float) d_model);
    for (float & v : teacher.router_w) v = nd(rng) * r_scale;

    auto fill_expert_stack = [&](std::vector<float> & W, int64_t rows, int64_t cols) {
        const float sc = 1.0f / std::sqrt((float) cols);
        const int64_t mat_sz = rows * cols;
        if (n_groups > 0) {
            std::vector<float> bases((size_t) (n_groups * mat_sz));
            for (float & v : bases) v = nd(rng) * sc;
            for (int64_t e = 0; e < n_expert; ++e) {
                const int64_t g = e % n_groups;
                const float alpha = ud(rng);
                const float * bg = bases.data() + (size_t) (g * mat_sz);
                float * dst = W.data() + (size_t) (e * mat_sz);
                for (int64_t i = 0; i < mat_sz; ++i) {
                    dst[i] = alpha * bg[i] + 0.30f * nd(rng) * sc;
                }
            }
        } else {
            for (float & v : W) v = nd(rng) * sc;
        }
    };
    fill_expert_stack(teacher.W_gate, d_ff,    d_model);
    fill_expert_stack(teacher.W_up,   d_ff,    d_model);
    fill_expert_stack(teacher.W_down, d_model, d_ff);

    if (a.healing_lora_rank > 0) {
        teacher.has_shared_expert = true;
        teacher.d_ff_shared = std::max<int64_t>(8, d_ff / 2);
        teacher.shared_gate_w.resize((size_t) (teacher.d_ff_shared * d_model));
        teacher.shared_up_w.resize((size_t) (teacher.d_ff_shared * d_model));
        teacher.shared_down_w.resize((size_t) (d_model * teacher.d_ff_shared));
        const float s_in  = 1.0f / std::sqrt((float) d_model);
        const float s_mid = 1.0f / std::sqrt((float) teacher.d_ff_shared);
        for (float & v : teacher.shared_gate_w) v = nd(rng) * s_in;
        for (float & v : teacher.shared_up_w)   v = nd(rng) * s_in;
        for (float & v : teacher.shared_down_w) v = nd(rng) * s_mid;
    }

    std::vector<float> X_teacher((size_t) (n_tok * d_model));
    for (float & v : X_teacher) v = nd(rng);
    std::vector<float> X_student = X_teacher;
    if (a.error_compensate) {
        for (float & v : X_student) v += 0.08f * nd(rng);
    }

    llama_lb_moe_init_cfg init_cfg;
    init_cfg.rank_expert      = a.expert_rank;
    init_cfg.rank_shared      = a.shared_rank;
    init_cfg.n_groups         = n_groups;
    init_cfg.residual         = (n_groups == 0 && !a.no_residual);
    init_cfg.use_agq_cholesky = true;
    init_cfg.refine_hg        = std::max(0, a.refine_hg);
    init_cfg.seed             = seed;

    const auto t0 = std::chrono::steady_clock::now();
    llama_lb_moe_layer layer = llama_lb_moe_init_from_teacher(teacher, X_teacher.data(), n_tok, init_cfg);
    const auto t1 = std::chrono::steady_clock::now();

    ggml_backend_t be = init_backend(a.device);
    if (ggml_backend_is_cpu(be)) ggml_backend_cpu_set_n_threads(be, a.threads);
    struct be_guard_t { ggml_backend_t b; ~be_guard_t() { if (b) ggml_backend_free(b); } } be_guard{ be };

    llama_lb_moe_stage1_cfg s1_cfg;
    s1_cfg.steps            = steps;
    s1_cfg.lr               = a.lr_set ? a.lr : 1.5e-2f;
    s1_cfg.scale_lr         = s1_cfg.lr;
    s1_cfg.error_compensate = a.error_compensate;
    s1_cfg.gsq_anneal       = true;
    s1_cfg.gsq_k_start      = a.gsq_k_start;
    s1_cfg.gsq_k_end        = a.gsq_k_end;
    s1_cfg.ste.seed         = (uint32_t) seed;

    const auto res = llama_lb_moe_stage1_step(layer, teacher, X_teacher.data(), X_student.data(), n_tok, s1_cfg, be);
    const auto t2 = std::chrono::steady_clock::now();

    // Measure FP8 E4M3FN latent compression ratio & exact sign preservation (and round-trip when --fp8-latents is set).
    size_t f32_bytes = 0, bf16_bytes = 0, fp8_bytes = 0, fp8_payload_bytes = 0;
    uint64_t nonzero_elems = 0, sign_exact_elems = 0;
    double fp8_err2 = 0.0, fp8_ref2 = 0.0;

    auto inspect_mat = [&](std::vector<float> & mat, int64_t rows, int64_t cols) {
        const bool per_row = (cols >= 32);
        const auto pk = llama_fp8_e4m3_pack_latents(mat.data(), rows, cols, per_row, /*optimize_scale=*/true);
        const auto rec = llama_fp8_e4m3_unpack_latents(pk);
        f32_bytes         += mat.size() * sizeof(float);
        bf16_bytes        += mat.size() * sizeof(uint16_t);
        fp8_bytes         += pk.total_bytes();
        fp8_payload_bytes += pk.payload_bytes();
        for (size_t i = 0; i < mat.size(); ++i) {
            const float orig = mat[i];
            const float dec  = rec[i];
            if (orig != 0.0f) {
                ++nonzero_elems;
                if ((orig > 0.0f && dec > 0.0f) || (orig < 0.0f && dec < 0.0f)) ++sign_exact_elems;
            }
            const double d = (double) orig - (double) dec;
            fp8_err2 += d * d;
            fp8_ref2 += (double) orig * (double) orig;
        }
        if (a.fp8_latents) mat = rec;
    };
    auto inspect_proj = [&](llama_lb_moe_proj_host & proj) {
        for (auto & sp : proj.shared_paths) {
            inspect_mat(sp.u, sp.d_out, sp.r);
            inspect_mat(sp.v, sp.d_in,  sp.r);
        }
        for (auto & ep_list : proj.expert_paths) {
            for (auto & ep : ep_list) {
                inspect_mat(ep.u, ep.d_out, ep.r);
                inspect_mat(ep.v, ep.d_in,  ep.r);
            }
        }
    };
    inspect_proj(layer.gate_proj);
    inspect_proj(layer.up_proj);
    inspect_proj(layer.down_proj);

    const double fp8_ratio_f32  = (double) f32_bytes  / (double) std::max<size_t>(1, fp8_bytes);
    const double fp8_ratio_bf16 = (double) bf16_bytes / (double) std::max<size_t>(1, fp8_bytes);
    const double fp8_sign_acc   = nonzero_elems > 0 ? ((double) sign_exact_elems / (double) nonzero_elems) : 1.0;
    const double fp8_rel_frob   = std::sqrt(fp8_err2 / std::max(fp8_ref2, 1e-24));

    double fp8_packed_eval_diff = 0.0;
    if (a.fp8_latents) {
        const auto route_s = llama_moe_route_host(X_student.data(), teacher.router_w.data(), n_tok, d_model, n_expert, top_k);
        std::vector<float> y_orig, y_fp8;
        res.packed_layer.eval_routed(X_student.data(), route_s.topk_ids.data(), route_s.topk_w.data(), n_tok, y_orig);
        layer.pack().eval_routed(X_student.data(), route_s.topk_ids.data(), route_s.topk_w.data(), n_tok, y_fp8);
        for (size_t i = 0; i < y_orig.size(); ++i) {
            fp8_packed_eval_diff = std::max(fp8_packed_eval_diff, std::fabs((double) y_orig[i] - (double) y_fp8[i]));
        }
    }

    double healing_lora_merge_max_err = 0.0;
    if (a.healing_lora_rank > 0) {
        layer.has_shared_lora = true;
        const float lalpha = 2.0f * (float) a.healing_lora_rank;
        layer.shared_gate_lora = llama_healing_lora_init(layer.d_ff_shared, d_model, a.healing_lora_rank, lalpha, seed + 11u);
        layer.shared_up_lora   = llama_healing_lora_init(layer.d_ff_shared, d_model, a.healing_lora_rank, lalpha, seed + 22u);
        layer.shared_down_lora = llama_healing_lora_init(d_model, layer.d_ff_shared, a.healing_lora_rank, lalpha, seed + 33u);
        for (float & v : layer.shared_gate_lora.B) v = 0.02f * nd(rng);
        for (float & v : layer.shared_up_lora.B)   v = 0.02f * nd(rng);
        for (float & v : layer.shared_down_lora.B) v = 0.02f * nd(rng);

        auto verify_merge = [&](const std::vector<float> & W, const llama_healing_lora & lora, const std::vector<float> & X_in) {
            const auto y_unmerged = llama_healing_lora_forward_host(W.data(), lora, X_in.data(), n_tok);
            const auto W_merged   = llama_healing_lora_merge_fp32(W.data(), lora);
            double max_e = 0.0;
            for (int64_t t = 0; t < n_tok; ++t) {
                for (int64_t o = 0; o < lora.d_out; ++o) {
                    double acc = 0.0;
                    for (int64_t i = 0; i < lora.d_in; ++i) {
                        acc += (double) W_merged[(size_t) (o * lora.d_in + i)] * (double) X_in[(size_t) (t * lora.d_in + i)];
                    }
                    max_e = std::max(max_e, std::fabs(acc - (double) y_unmerged[(size_t) (t * lora.d_out + o)]));
                }
            }
            return max_e;
        };
        healing_lora_merge_max_err = std::max(healing_lora_merge_max_err, verify_merge(layer.shared_gate_w, layer.shared_gate_lora, X_student));
        healing_lora_merge_max_err = std::max(healing_lora_merge_max_err, verify_merge(layer.shared_up_w,   layer.shared_up_lora,   X_student));
        std::vector<float> mid_x((size_t) (n_tok * layer.d_ff_shared));
        for (float & v : mid_x) v = nd(rng);
        healing_lora_merge_max_err = std::max(healing_lora_merge_max_err, verify_merge(layer.shared_down_w, layer.shared_down_lora, mid_x));
    }

    // Optional TriS-MoE Null-Space Projection, Shared Spectral Backbone, KBVQ-MoE Bias, and Sub-1-Bit Entropy Codecs.
    const auto route_trismoe = (a.trismoe_nullspace || a.kbvq_bias)
        ? llama_moe_route_host(X_student.data(), teacher.router_w.data(), n_tok, d_model, n_expert, top_k)
        : llama_moe_routing{};

    double trismoe_ns_err_naive = 0.0, trismoe_ns_err_projected = 0.0, trismoe_ns_adj_err = 0.0, trismoe_ns_err_reduction = 0.0;
    int64_t trismoe_ns_experts = 0;
    if (a.trismoe_nullspace) {
        const int64_t max_k = std::max<int64_t>(1, d_model / 2);
        llama_trismoe_quant_opts qopts;
        qopts.n_iters = 16;
        qopts.step_size = 0.7;
        qopts.refit_row_scale = true;
        for (int64_t e = 0; e < n_expert; ++e) {
            std::vector<float> X_e;
            for (int64_t t = 0; t < n_tok; ++t) {
                for (int64_t s = 0; s < top_k; ++s) {
                    if (route_trismoe.topk_ids[(size_t) (t * top_k + s)] == (int32_t) e) {
                        const float * xt = X_student.data() + (size_t) (t * d_model);
                        X_e.insert(X_e.end(), xt, xt + d_model);
                        break;
                    }
                }
            }
            const int64_t cnt_e = (int64_t) (X_e.size() / (size_t) d_model);
            if (cnt_e == 0) continue;
            const auto sub = llama_trismoe_build_subspace_from_activations(X_e.data(), cnt_e, d_model, 0.99, max_k);
            const float * We = teacher.W_gate.data() + (size_t) (e * d_ff * d_model);
            const auto qres = llama_trismoe_quantize_nullspace(
                We, d_ff, d_model, sub, llama_trismoe_quant_1bit_rowwise, qopts);
            const auto W_adj = llama_trismoe_nullspace_project(We, qres.W_hat.data(), d_ff, d_model, sub);
            const double err_adj = llama_trismoe_weighted_error(We, W_adj.data(), d_ff, d_model, sub.H);
            trismoe_ns_err_naive     += qres.err_naive;
            trismoe_ns_err_projected += qres.err_projected;
            trismoe_ns_adj_err       += err_adj;
            ++trismoe_ns_experts;
        }
        if (trismoe_ns_experts > 0) {
            trismoe_ns_err_naive     /= (double) trismoe_ns_experts;
            trismoe_ns_err_projected /= (double) trismoe_ns_experts;
            trismoe_ns_adj_err       /= (double) trismoe_ns_experts;
            trismoe_ns_err_reduction  = (trismoe_ns_err_naive > 1e-12)
                ? (1.0 - trismoe_ns_err_projected / trismoe_ns_err_naive)
                : 0.0;
        }
        if (trismoe_ns_err_projected > trismoe_ns_err_naive + 1e-6) {
            throw std::runtime_error("lbqat moe-stage1: TriS-MoE null-space projection failed to reduce/match error");
        }
    }

    double trismoe_bb_baseline_mse = 0.0, trismoe_bb_mse = 0.0;
    double trismoe_bb_backbone_bpw = 0.0, trismoe_bb_delta_bpw = 0.0, trismoe_bb_total_bpw = 0.0;
    if (a.trismoe_backbone_rank > 0) {
        const auto bb_base = llama_trismoe_shared_backbone(
            teacher.W_gate.data(), n_expert, d_ff, d_model, /*r_shared=*/0);
        const auto bb_res = llama_trismoe_shared_backbone(
            teacher.W_gate.data(), n_expert, d_ff, d_model, (int64_t) a.trismoe_backbone_rank);
        trismoe_bb_baseline_mse = bb_base.mse_total;
        trismoe_bb_mse          = bb_res.mse_total;
        trismoe_bb_backbone_bpw = bb_res.backbone_bpw;
        trismoe_bb_delta_bpw    = bb_res.delta_bpw;
        trismoe_bb_total_bpw    = bb_res.total_bpw;
    }

    double kbvq_mse_before = 0.0, kbvq_mse_after = 0.0;
    double kbvq_mean_drift_before = 0.0, kbvq_mean_drift_after = 0.0;
    int64_t kbvq_experts_fitted = 0;
    if (a.kbvq_bias) {
        std::vector<float> g_t((size_t) d_ff), u_t((size_t) d_ff), act_t((size_t) d_ff);
        std::vector<float> g_q((size_t) d_ff), u_q((size_t) d_ff), act_q((size_t) d_ff);
        for (int64_t e = 0; e < n_expert; ++e) {
            std::vector<float> X_e, rw_e;
            for (int64_t t = 0; t < n_tok; ++t) {
                for (int64_t s = 0; s < top_k; ++s) {
                    if (route_trismoe.topk_ids[(size_t) (t * top_k + s)] == (int32_t) e) {
                        const float * xt = X_student.data() + (size_t) (t * d_model);
                        X_e.insert(X_e.end(), xt, xt + d_model);
                        rw_e.push_back(route_trismoe.topk_w[(size_t) (t * top_k + s)]);
                        break;
                    }
                }
            }
            const int64_t cnt_e = (int64_t) rw_e.size();
            if (cnt_e == 0) continue;

            const float * Wg = teacher.W_gate.data() + (size_t) (e * d_ff * d_model);
            const float * Wu = teacher.W_up.data()   + (size_t) (e * d_ff * d_model);
            const float * Wd = teacher.W_down.data() + (size_t) (e * d_model * d_ff);
            std::vector<float> Y_t((size_t) (cnt_e * d_model), 0.0f);
            std::vector<float> Y_q((size_t) (cnt_e * d_model), 0.0f);

            for (int64_t ti = 0; ti < cnt_e; ++ti) {
                const float * xt = X_e.data() + (size_t) (ti * d_model);
                for (int64_t j = 0; j < d_ff; ++j) {
                    double sg = 0.0, su = 0.0;
                    const float * wgj = Wg + (size_t) (j * d_model);
                    const float * wuj = Wu + (size_t) (j * d_model);
                    for (int64_t i = 0; i < d_model; ++i) {
                        sg += (double) wgj[i] * (double) xt[i];
                        su += (double) wuj[i] * (double) xt[i];
                    }
                    g_t[(size_t) j] = (float) sg;
                    u_t[(size_t) j] = (float) su;
                    const float gv = g_t[(size_t) j];
                    act_t[(size_t) j] = (gv / (1.0f + std::exp(-gv))) * u_t[(size_t) j];
                }
                float * yt = Y_t.data() + (size_t) (ti * d_model);
                for (int64_t o = 0; o < d_model; ++o) {
                    double sd = 0.0;
                    const float * wdo = Wd + (size_t) (o * d_ff);
                    for (int64_t j = 0; j < d_ff; ++j) sd += (double) wdo[j] * (double) act_t[(size_t) j];
                    yt[o] = (float) sd;
                }

                res.packed_layer.gate_proj.eval_expert(e, xt, g_q.data());
                res.packed_layer.up_proj.eval_expert(e, xt, u_q.data());
                for (int64_t j = 0; j < d_ff; ++j) {
                    const float gv = g_q[(size_t) j];
                    act_q[(size_t) j] = (gv / (1.0f + std::exp(-gv))) * u_q[(size_t) j];
                }
                res.packed_layer.down_proj.eval_expert(e, act_q.data(), Y_q.data() + (size_t) (ti * d_model));
            }

            auto eval_drift_mse = [&](const std::vector<float> & Y_cand, double & out_mse, double & out_drift) {
                double sum_w = 0.0, mse_acc = 0.0;
                std::vector<double> mean_diff((size_t) d_model, 0.0);
                for (int64_t ti = 0; ti < cnt_e; ++ti) {
                    const double wt = std::max(0.0, (double) rw_e[(size_t) ti]);
                    sum_w += wt;
                    for (int64_t o = 0; o < d_model; ++o) {
                        const double d = (double) Y_t[(size_t) (ti * d_model + o)] - (double) Y_cand[(size_t) (ti * d_model + o)];
                        mse_acc += wt * d * d;
                        mean_diff[(size_t) o] += wt * d;
                    }
                }
                const double inv_w = (sum_w > 1e-30) ? (1.0 / sum_w) : 0.0;
                out_mse = (mse_acc * inv_w) / (double) d_model;
                double d2 = 0.0;
                for (int64_t o = 0; o < d_model; ++o) {
                    const double md = mean_diff[(size_t) o] * inv_w;
                    d2 += md * md;
                }
                out_drift = std::sqrt(d2);
            };

            double mse_b = 0.0, drift_b = 0.0, mse_a = 0.0, drift_a = 0.0;
            eval_drift_mse(Y_q, mse_b, drift_b);
            const auto b_corr = llama_kbvq_fit_channel_bias(Y_t.data(), Y_q.data(), cnt_e, d_model, rw_e.data());
            llama_kbvq_apply_channel_bias(Y_q.data(), cnt_e, d_model, b_corr.data());
            eval_drift_mse(Y_q, mse_a, drift_a);

            kbvq_mse_before        += mse_b;
            kbvq_mse_after         += mse_a;
            kbvq_mean_drift_before += drift_b;
            kbvq_mean_drift_after  += drift_a;
            ++kbvq_experts_fitted;
        }
        if (kbvq_experts_fitted > 0) {
            kbvq_mse_before        /= (double) kbvq_experts_fitted;
            kbvq_mse_after         /= (double) kbvq_experts_fitted;
            kbvq_mean_drift_before /= (double) kbvq_experts_fitted;
            kbvq_mean_drift_after  /= (double) kbvq_experts_fitted;
        }
        if (kbvq_mse_after > kbvq_mse_before + 1e-6) {
            throw std::runtime_error("lbqat moe-stage1: KBVQ channel bias increased MSE");
        }
    }

    double entropy_bpw_payload = 0.0, entropy_bpw_total = 0.0, entropy_shannon_bpw = 0.0, entropy_nwc_mse = 0.0;
    bool entropy_roundtrip_ok = false;
    size_t entropy_total_weights = 0, entropy_bitstream_bytes = 0;
    if (a.entropy_codec != "none") {
        // Quantize layer gate weights to ternary trits {-1, 0, +1} (deadzone 0.7 * mean(|w|)) for GR/rANS.
        const size_t total_w = teacher.W_gate.size();
        entropy_total_weights = total_w;
        std::vector<int16_t> trits(total_w, 0);
        const int64_t total_rows = n_expert * d_ff;
        for (int64_t r = 0; r < total_rows; ++r) {
            const float * row = teacher.W_gate.data() + (size_t) (r * d_model);
            double sum_abs = 0.0;
            for (int64_t c = 0; c < d_model; ++c) sum_abs += std::fabs((double) row[c]);
            const double thresh = 0.7 * (sum_abs / (double) d_model);
            int16_t * dst = trits.data() + (size_t) (r * d_model);
            for (int64_t c = 0; c < d_model; ++c) {
                const double v = (double) row[c];
                dst[c] = (v > thresh) ? (int16_t) 1 : ((v < -thresh) ? (int16_t) -1 : (int16_t) 0);
            }
        }

        if (a.entropy_codec == "golomb_rice") {
            const auto syms_h = llama_trits_to_symbols(trits.data(), trits.size());
            entropy_shannon_bpw = llama_shannon_entropy_bits(syms_h.data(), syms_h.size(), 3u);
            const auto gr_t = llama_gr_encode_tensor(trits.data(), trits.size(), /*block_size=*/256);
            const auto gr_dec = llama_gr_decode_tensor(gr_t);
            entropy_roundtrip_ok    = (gr_dec == trits);
            entropy_bitstream_bytes = gr_t.bitstream.size();
            entropy_bpw_payload     = gr_t.bpw_payload();
            entropy_bpw_total       = gr_t.bpw_total_compact();
            if (!entropy_roundtrip_ok) {
                throw std::runtime_error("lbqat moe-stage1: Golomb-Rice roundtrip mismatch");
            }
        } else if (a.entropy_codec == "rans") {
            const auto syms = llama_trits_to_symbols(trits.data(), trits.size());
            entropy_shannon_bpw = llama_shannon_entropy_bits(syms.data(), syms.size(), 3u);
            const auto rt = llama_rans_encode_tensor(syms.data(), syms.size(), /*alphabet_size=*/3u, /*block_size=*/8192);
            const auto dec_syms = llama_rans_decode_tensor(rt);
            const auto dec_trits = llama_symbols_to_trits(dec_syms.data(), dec_syms.size());
            entropy_roundtrip_ok    = (dec_trits == trits);
            entropy_bitstream_bytes = rt.bitstream.size();
            entropy_bpw_payload     = rt.bpw_payload();
            entropy_bpw_total       = rt.bpw_total();
            if (!entropy_roundtrip_ok) {
                throw std::runtime_error("lbqat moe-stage1: rANS roundtrip mismatch");
            }
        } else if (a.entropy_codec == "nwc") {
            const size_t mat_elems = (size_t) (d_ff * d_model);
            const int nwc_bs = (int) std::min<size_t>(32u, mat_elems);
            const int nwc_ld = std::min(4, nwc_bs);
            const int nwc_hd = std::max(16, 4 * nwc_ld);
            const int nwc_lb = 3;
            std::vector<float> train_blocks;
            const size_t max_train_blocks = 256u;
            for (int64_t e = 0; e < n_expert && (train_blocks.size() / (size_t) nwc_bs) < max_train_blocks; ++e) {
                const float * We = teacher.W_gate.data() + (size_t) e * mat_elems;
                double sq = 0.0;
                for (size_t i = 0; i < mat_elems; ++i) sq += (double) We[i] * (double) We[i];
                const float rms = (sq > 1e-24) ? (float) std::sqrt(sq / (double) mat_elems) : 1.0f;
                const size_t nb = (mat_elems + (size_t) nwc_bs - 1u) / (size_t) nwc_bs;
                for (size_t b = 0; b < nb && (train_blocks.size() / (size_t) nwc_bs) < max_train_blocks; ++b) {
                    for (int k = 0; k < nwc_bs; ++k) {
                        const size_t idx = b * (size_t) nwc_bs + (size_t) k;
                        train_blocks.push_back(idx < mat_elems ? (We[idx] / rms) : 0.0f);
                    }
                }
            }
            const size_t n_train_blocks = train_blocks.size() / (size_t) nwc_bs;
            llama_nwc_train_opts topts;
            topts.steps = 40;
            topts.ste_start = 15;
            topts.seed = (uint32_t) seed;
            const auto dec = llama_nwc_train_decoder(
                train_blocks.data(), n_train_blocks, nwc_bs, nwc_ld, nwc_hd, nwc_lb, topts);

            llama_nwc_encode_opts eopts;
            eopts.gn_iters = 6;
            eopts.discrete_passes = 1;
            std::vector<llama_nwc_encoded_expert> enc_experts;
            enc_experts.reserve((size_t) n_expert);
            double sq_err = 0.0;
            bool all_finite = true;
            for (int64_t e = 0; e < n_expert; ++e) {
                const float * We = teacher.W_gate.data() + (size_t) e * mat_elems;
                auto enc_e = llama_nwc_encode_weights(dec, We, mat_elems, eopts);
                const auto rec_e = llama_nwc_decode_expert(dec, enc_e);
                if (rec_e.size() != mat_elems) {
                    all_finite = false;
                } else {
                    for (size_t i = 0; i < mat_elems; ++i) {
                        if (!std::isfinite(rec_e[i])) all_finite = false;
                        const double d = (double) We[i] - (double) rec_e[i];
                        sq_err += d * d;
                    }
                }
                entropy_bitstream_bytes += enc_e.packed_latents.size();
                enc_experts.push_back(std::move(enc_e));
            }
            entropy_nwc_mse      = (total_w > 0) ? (sq_err / (double) total_w) : 0.0;
            entropy_bpw_payload  = (total_w > 0) ? (8.0 * (double) entropy_bitstream_bytes / (double) total_w) : 0.0;
            entropy_bpw_total    = llama_nwc_effective_bpw(dec, enc_experts, /*decoder_bits_per_param=*/16);
            entropy_roundtrip_ok = all_finite;
            if (!entropy_roundtrip_ok) {
                throw std::runtime_error("lbqat moe-stage1: NWC roundtrip produced non-finite or truncated output");
            }
        }
    }

    const double init_ms  = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double train_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();

    printf("moe-stage1 (E=%lld top_k=%lld groups=%lld d=%lld ff=%lld tok=%lld steps=%d device=%s):\n",
           (long long) n_expert, (long long) top_k, (long long) n_groups,
           (long long) d_model, (long long) d_ff, (long long) n_tok, steps, ggml_backend_name(be));
    printf("  rel_mse:     %.6f -> %.6f\n", res.rel_mse_before, res.rel_mse_after);
    printf("  anchor_mse:  %.6f -> %.6f\n", res.anchor_mse_before, res.anchor_mse_after);
    printf("  cosine:      %.6f -> %.6f\n", res.cos_before, res.cos_after);
    printf("  cum_rel_err: %.6f -> %.6f (error_compensate=%s)\n",
           res.cum_rel_err_before, res.cum_rel_err_after, a.error_compensate ? "true" : "false");
    printf("  loss:        %.6f -> %.6f (init=%.1fms train=%.1fms)\n", res.loss_first, res.loss_last, init_ms, train_ms);
    printf("  fp8_latents: %s | ratio_vs_f32=%.3fx ratio_vs_bf16=%.3fx | sign_exact=%.6f rel_frob=%.5f packed_eval_diff=%.2e\n",
           a.fp8_latents ? "enabled" : "measured",
           fp8_ratio_f32, fp8_ratio_bf16, fp8_sign_acc, fp8_rel_frob, fp8_packed_eval_diff);
    if (a.healing_lora_rank > 0) {
        printf("  healing_lora: rank=%d merge_max_err=%.3e\n", a.healing_lora_rank, healing_lora_merge_max_err);
    }
    if (a.trismoe_nullspace) {
        printf("  trismoe_nullspace: experts=%lld err_naive=%.6f -> err_proj=%.6f (adj=%.6f, red=%.1f%%)\n",
               (long long) trismoe_ns_experts, trismoe_ns_err_naive, trismoe_ns_err_projected,
               trismoe_ns_adj_err, trismoe_ns_err_reduction * 100.0);
    }
    if (a.trismoe_backbone_rank > 0) {
        printf("  trismoe_backbone: rank=%d mse=%.6f -> %.6f (backbone_bpw=%.3f delta_bpw=%.3f total_bpw=%.3f)\n",
               a.trismoe_backbone_rank, trismoe_bb_baseline_mse, trismoe_bb_mse,
               trismoe_bb_backbone_bpw, trismoe_bb_delta_bpw, trismoe_bb_total_bpw);
    }
    if (a.kbvq_bias) {
        printf("  kbvq_bias: experts=%lld mse=%.6f -> %.6f mean_drift=%.3e -> %.3e\n",
               (long long) kbvq_experts_fitted, kbvq_mse_before, kbvq_mse_after,
               kbvq_mean_drift_before, kbvq_mean_drift_after);
    }
    if (a.entropy_codec != "none") {
        printf("  entropy_codec: %s | weights=%zu bytes=%zu bpw_payload=%.4f bpw_total=%.4f shannon=%.4f nwc_mse=%.6f roundtrip=%s\n",
               a.entropy_codec.c_str(), entropy_total_weights, entropy_bitstream_bytes,
               entropy_bpw_payload, entropy_bpw_total, entropy_shannon_bpw, entropy_nwc_mse,
               entropy_roundtrip_ok ? "ok" : "FAIL");
    }

    if (!a.out.empty()) {
        std::ostringstream oss;
        oss << "{\n"
            << "  \"command\": \"moe-stage1\",\n"
            << "  \"device\": \"" << ggml_backend_name(be) << "\",\n"
            << "  \"n_experts\": " << n_expert << ",\n"
            << "  \"top_k\": " << top_k << ",\n"
            << "  \"shared_groups\": " << n_groups << ",\n"
            << "  \"shared_rank\": " << a.shared_rank << ",\n"
            << "  \"expert_rank\": " << a.expert_rank << ",\n"
            << "  \"d_model\": " << d_model << ",\n"
            << "  \"d_ff\": " << d_ff << ",\n"
            << "  \"n_tok\": " << n_tok << ",\n"
            << "  \"steps\": " << steps << ",\n"
            << "  \"error_compensate\": " << (a.error_compensate ? "true" : "false") << ",\n"
            << "  \"fp8_latents\": " << (a.fp8_latents ? "true" : "false") << ",\n"
            << "  \"healing_lora_rank\": " << a.healing_lora_rank << ",\n"
            << "  \"trismoe_nullspace\": " << (a.trismoe_nullspace ? "true" : "false") << ",\n"
            << "  \"trismoe_backbone_rank\": " << a.trismoe_backbone_rank << ",\n"
            << "  \"kbvq_bias\": " << (a.kbvq_bias ? "true" : "false") << ",\n"
            << "  \"entropy_codec\": \"" << a.entropy_codec << "\",\n"
            << "  \"rel_mse_before\": " << res.rel_mse_before << ",\n"
            << "  \"rel_mse_after\": " << res.rel_mse_after << ",\n"
            << "  \"anchor_mse_before\": " << res.anchor_mse_before << ",\n"
            << "  \"anchor_mse_after\": " << res.anchor_mse_after << ",\n"
            << "  \"cos_before\": " << res.cos_before << ",\n"
            << "  \"cos_after\": " << res.cos_after << ",\n"
            << "  \"cum_rel_err_before\": " << res.cum_rel_err_before << ",\n"
            << "  \"cum_rel_err_after\": " << res.cum_rel_err_after << ",\n"
            << "  \"loss_first\": " << res.loss_first << ",\n"
            << "  \"loss_last\": " << res.loss_last << ",\n"
            << "  \"fp8_f32_bytes\": " << f32_bytes << ",\n"
            << "  \"fp8_bf16_bytes\": " << bf16_bytes << ",\n"
            << "  \"fp8_total_bytes\": " << fp8_bytes << ",\n"
            << "  \"fp8_payload_bytes\": " << fp8_payload_bytes << ",\n"
            << "  \"fp8_compression_vs_f32\": " << fp8_ratio_f32 << ",\n"
            << "  \"fp8_compression_vs_bf16\": " << fp8_ratio_bf16 << ",\n"
            << "  \"fp8_sign_preservation\": " << fp8_sign_acc << ",\n"
            << "  \"fp8_rel_frob_err\": " << fp8_rel_frob << ",\n"
            << "  \"fp8_packed_eval_diff\": " << fp8_packed_eval_diff << ",\n"
            << "  \"healing_lora_merge_max_err\": " << healing_lora_merge_max_err << ",\n"
            << "  \"trismoe_ns_experts\": " << trismoe_ns_experts << ",\n"
            << "  \"trismoe_ns_err_naive\": " << trismoe_ns_err_naive << ",\n"
            << "  \"trismoe_ns_err_projected\": " << trismoe_ns_err_projected << ",\n"
            << "  \"trismoe_ns_adj_err\": " << trismoe_ns_adj_err << ",\n"
            << "  \"trismoe_ns_err_reduction\": " << trismoe_ns_err_reduction << ",\n"
            << "  \"trismoe_bb_baseline_mse\": " << trismoe_bb_baseline_mse << ",\n"
            << "  \"trismoe_bb_mse\": " << trismoe_bb_mse << ",\n"
            << "  \"trismoe_bb_backbone_bpw\": " << trismoe_bb_backbone_bpw << ",\n"
            << "  \"trismoe_bb_delta_bpw\": " << trismoe_bb_delta_bpw << ",\n"
            << "  \"trismoe_bb_total_bpw\": " << trismoe_bb_total_bpw << ",\n"
            << "  \"kbvq_experts_fitted\": " << kbvq_experts_fitted << ",\n"
            << "  \"kbvq_mse_before\": " << kbvq_mse_before << ",\n"
            << "  \"kbvq_mse_after\": " << kbvq_mse_after << ",\n"
            << "  \"kbvq_mean_drift_before\": " << kbvq_mean_drift_before << ",\n"
            << "  \"kbvq_mean_drift_after\": " << kbvq_mean_drift_after << ",\n"
            << "  \"entropy_total_weights\": " << entropy_total_weights << ",\n"
            << "  \"entropy_bitstream_bytes\": " << entropy_bitstream_bytes << ",\n"
            << "  \"entropy_bpw_payload\": " << entropy_bpw_payload << ",\n"
            << "  \"entropy_bpw_total\": " << entropy_bpw_total << ",\n"
            << "  \"entropy_shannon_bpw\": " << entropy_shannon_bpw << ",\n"
            << "  \"entropy_nwc_mse\": " << entropy_nwc_mse << ",\n"
            << "  \"entropy_roundtrip_ok\": " << (entropy_roundtrip_ok ? "true" : "false") << ",\n"
            << "  \"init_ms\": " << init_ms << ",\n"
            << "  \"train_ms\": " << train_ms << "\n"
            << "}\n";
        write_text_file(a.out, oss.str());
    }
    return 0;
}

static int run_rlvr_opd(const args_t & a) {
    if (a.rollouts_jsonl.empty() && !a.self_test) {
        throw std::runtime_error("lbqat rlvr-opd: specify --self-test or --input <rollouts.jsonl>");
    }

    const llama_rlvr_algo algo = llama_rlvr_algo_from_name(a.rlvr_algo);
    const llama_opd_mode  omode = llama_opd_mode_from_name(a.opd_mode);
    const int steps = (a.steps > 0) ? (int) a.steps : 20;
    const uint64_t seed = a.seed ? a.seed : 2026ull;

    struct rlvr_group_item {
        std::string prompt;
        std::string verifier = "math";
        std::string expected;
        std::vector<std::string> required_args;
        std::vector<std::pair<std::string, std::string>> expected_args;
        std::vector<std::string> rollouts;
    };

    std::vector<rlvr_group_item> groups;
    if (!a.rollouts_jsonl.empty()) {
        std::ifstream fin(a.rollouts_jsonl);
        if (!fin) throw std::runtime_error("lbqat rlvr-opd: cannot open " + a.rollouts_jsonl);
        std::string line;
        int line_no = 0;
        while (std::getline(fin, line)) {
            ++line_no;
            const std::string trimmed = llama_rlvr_detail::trim(line);
            if (trimmed.empty()) continue;
            llama_rlvr_detail::mini_json_parser parser{ trimmed, 0 };
            llama_rlvr_detail::mini_json obj;
            if (!parser.parse_value(obj) || obj.kind != llama_rlvr_detail::mini_json::J_OBJ) {
                throw std::runtime_error("lbqat rlvr-opd: invalid JSON on line " + std::to_string(line_no));
            }
            rlvr_group_item item;
            if (auto it = obj.obj.find("prompt"); it != obj.obj.end()) item.prompt = it->second.as_string_repr();
            if (auto it = obj.obj.find("verifier"); it != obj.obj.end()) item.verifier = it->second.as_string_repr();
            if (auto it = obj.obj.find("expected"); it != obj.obj.end()) item.expected = it->second.as_string_repr();
            if (auto it = obj.obj.find("expected_tool"); it != obj.obj.end()) item.expected = it->second.as_string_repr();
            if (auto it = obj.obj.find("required_args"); it != obj.obj.end() && it->second.kind == llama_rlvr_detail::mini_json::J_ARR) {
                for (const auto & e : it->second.arr) item.required_args.push_back(e.as_string_repr());
            }
            if (auto it = obj.obj.find("expected_args"); it != obj.obj.end() && it->second.kind == llama_rlvr_detail::mini_json::J_OBJ) {
                for (const auto & kv : it->second.obj) item.expected_args.emplace_back(kv.first, kv.second.as_string_repr());
            }
            if (auto it = obj.obj.find("rollouts"); it != obj.obj.end() && it->second.kind == llama_rlvr_detail::mini_json::J_ARR) {
                for (const auto & e : it->second.arr) item.rollouts.push_back(e.as_string_repr());
            }
            if (!item.rollouts.empty()) groups.push_back(std::move(item));
        }
        if (groups.empty()) throw std::runtime_error("lbqat rlvr-opd: no rollout groups found in " + a.rollouts_jsonl);
    } else {
        rlvr_group_item g_math;
        g_math.prompt   = "Compute 3/4 + 1/2.";
        g_math.verifier = "math";
        g_math.expected = "5/4";
        g_math.rollouts = {
            "<think>3/4 + 2/4 = 5/4</think> \\boxed{\\frac{5}{4}}<|im_end|>",
            "<think>3/4 + 1/2 = 4/6</think> \\boxed{2/3}<|im_end|>",
            "<think>still rambling without closing the thought block...",
            "#### 1.25<|im_end|>"
        };
        groups.push_back(std::move(g_math));

        rlvr_group_item g_tool;
        g_tool.prompt        = "Book Cafe table in Tokyo.";
        g_tool.verifier      = "json_tool";
        g_tool.expected      = "book_table";
        g_tool.required_args = { "venue", "guests" };
        g_tool.expected_args = { { "venue", "Caf\xC3\xA9" }, { "guests", "2" } };
        g_tool.rollouts      = {
            "<think>Call book_table</think><tool_call>{\"name\":\"book_table\",\"arguments\":{\"venue\":\"Caf\\u00e9\",\"guests\":2}}</tool_call><|im_end|>",
            "<tool_call>{\"name\":\"wrong_tool\",\"arguments\":{\"venue\":\"Caf\\u00e9\",\"guests\":2}}</tool_call><|im_end|>",
            "<tool_call>{\"name\":\"book_table\",\"arguments\":{\"venue\":\"Caf\\u00e9\"}}</tool_call><|im_end|>",
            "<think>unclosed broken json {not valid"
        };
        groups.push_back(std::move(g_tool));

        rlvr_group_item g_const;
        g_const.prompt   = "What is 6 * 7?";
        g_const.verifier = "math";
        g_const.expected = "42";
        g_const.rollouts = {
            "<think>6*7=42</think> \\boxed{42}<|im_end|>",
            "<think>42</think> \\boxed{42}<|im_end|>"
        };
        groups.push_back(std::move(g_const));
    }

    llama_grpo_cfg gcfg;
    gcfg.algo             = algo;
    gcfg.kl_beta          = a.kl_coef;
    gcfg.dynamic_sampling = true;

    llama_rlvr_format_cfg fmt_cfg;
    fmt_cfg.require_think_close = true;
    fmt_cfg.require_im_end      = true;

    // Compact synthetic ChatML vocabulary:
    //   0=PAD, 1=IM_START, 2=USER, 3=ASST, 4=NL, 5=IM_END, 6=THINK_END, 7..31=content tokens.
    constexpr int32_t V = 32;
    constexpr int32_t PAD = 0, IM_START = 1, USER = 2, ASST = 3, NL = 4, IM_END = 5, THINK_END = 6;
    auto encode_chatml = [&](const std::string & prompt, const std::string & rollout) -> std::vector<int32_t> {
        std::vector<int32_t> seq = { IM_START, USER, NL };
        const size_t plen = std::min<size_t>(4, std::max<size_t>(1, prompt.size()));
        for (size_t i = 0; i < plen; ++i) seq.push_back(7 + ((unsigned char) prompt[i] % 25));
        seq.push_back(IM_END);
        seq.push_back(IM_START);
        seq.push_back(ASST);
        seq.push_back(NL);
        const bool has_think_close = rollout.find("</think>") != std::string::npos;
        const bool has_im_end      = rollout.find("<|im_end|>") != std::string::npos;
        const size_t rlen = std::min<size_t>(6, std::max<size_t>(2, rollout.size() / 6 + 2));
        for (size_t i = 0; i < rlen; ++i) {
            const unsigned char ch = rollout.empty() ? (unsigned char) 'a' : (unsigned char) rollout[(i * 7) % rollout.size()];
            seq.push_back(7 + (int32_t) (ch % 25));
            if (has_think_close && i == 1) seq.push_back(THINK_END);
        }
        if (has_im_end) seq.push_back(IM_END);
        return seq;
    };

    llama_rlvr_mask_cfg mcfg;
    mcfg.assistant_prefix_ids = { IM_START, ASST, NL };
    mcfg.im_end_id            = IM_END;
    mcfg.think_end_id         = THINK_END;
    mcfg.pad_id               = PAD;
    mcfg.stop_token_boost     = a.stop_token_boost;
    mcfg.shift_for_next_token = true;

    std::vector<int32_t> flat_targets;
    std::vector<float>   flat_adv;
    std::vector<float>   flat_weights;
    std::vector<float>   flat_opd_mask;
    std::vector<uint8_t> flat_passed;
    std::vector<uint8_t> flat_is_prompt;

    int n_groups_skipped = 0;
    int n_groups_active  = 0;
    int n_rollouts_total = 0;
    int n_rollouts_pass  = 0;
    double reward_sum    = 0.0;

    for (const auto & g : groups) {
        std::vector<float> rewards;
        std::vector<uint8_t> passed_flags;
        rewards.reserve(g.rollouts.size());
        passed_flags.reserve(g.rollouts.size());
        for (const std::string & r : g.rollouts) {
            llama_rlvr_verify_result vr;
            if (g.verifier == "json_tool" || g.verifier == "json") {
                vr = llama_rlvr_verifier::verify_json_tool(r, g.expected, g.required_args, g.expected_args, &fmt_cfg);
            } else if (g.verifier.empty() || g.verifier == "math") {
                vr = llama_rlvr_verifier::verify_math(r, g.expected, 1e-6f, &fmt_cfg);
            } else {
                std::fprintf(stderr, "llama-lbqat rlvr-opd: unknown verifier '%s' (expected 'math', 'json', or 'json_tool')\n",
                        g.verifier.c_str());
                return 2;
            }
            rewards.push_back(vr.reward);
            passed_flags.push_back(vr.passed ? 1u : 0u);
            reward_sum += (double) vr.reward;
            ++n_rollouts_total;
            if (vr.passed) ++n_rollouts_pass;
        }

        const auto grp = llama_grpo_compute_advantages(rewards, gcfg);
        if (grp.skipped) {
            ++n_groups_skipped;
            continue;
        }
        ++n_groups_active;

        std::vector<std::vector<int32_t>> seqs(g.rollouts.size());
        std::vector<std::vector<float>>   masks(g.rollouts.size());
        for (size_t i = 0; i < g.rollouts.size(); ++i) {
            seqs[i] = encode_chatml(g.prompt, g.rollouts[i]);
            auto sh = llama_rlvr_build_assistant_mask(seqs[i], mcfg);
            // Shifted next-token targets have length seq.size() - 1
            sh.pop_back();
            masks[i] = std::move(sh);
        }

        std::vector<float> g_adv, g_w;
        llama_grpo_pack_group_weights(grp, masks, gcfg, g_adv, g_w);
        size_t off = 0;
        for (size_t i = 0; i < g.rollouts.size(); ++i) {
            const size_t L = masks[i].size();
            for (size_t t = 0; t < L; ++t) {
                flat_targets.push_back(seqs[i][t + 1]);
                flat_adv.push_back(g_adv[off + t]);
                flat_weights.push_back(g_w[off + t]);
                flat_opd_mask.push_back(masks[i][t]);
                flat_passed.push_back(passed_flags[i]);
                flat_is_prompt.push_back(masks[i][t] == 0.0f ? 1u : 0u);
            }
            off += L;
        }
    }

    if (n_groups_active == 0 || flat_targets.empty()) {
        throw std::runtime_error("lbqat rlvr-opd: all groups were skipped by dynamic sampling (zero reward variance)");
    }
    for (float & w : flat_weights) w /= (float) n_groups_active;

    const int64_t T = (int64_t) flat_targets.size();
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    std::vector<float> init_logits((size_t) (V * T));
    for (float & v : init_logits) v = nd(rng);
    std::vector<float> teacher_logits = init_logits;
    for (int64_t t = 0; t < T; ++t) {
        const int32_t tok = flat_targets[(size_t) t];
        if (flat_opd_mask[(size_t) t] > 0.0f) {
            teacher_logits[(size_t) (t * V + tok)] += flat_passed[(size_t) t] ? 2.5f : -1.0f;
            if (tok == IM_END || tok == THINK_END) {
                teacher_logits[(size_t) (t * V + tok)] += 0.75f;
            }
        }
    }

    auto compute_rollout_logp = [&](const std::vector<float> & logits) -> std::vector<float> {
        std::vector<float> lp((size_t) T, 0.0f);
        for (int64_t t = 0; t < T; ++t) {
            float mx = logits[(size_t) (t * V)];
            for (int32_t v = 1; v < V; ++v) mx = std::max(mx, logits[(size_t) (t * V + v)]);
            double sum = 0.0;
            for (int32_t v = 0; v < V; ++v) sum += std::exp((double) (logits[(size_t) (t * V + v)] - mx));
            const double lse = (double) mx + std::log(sum);
            lp[(size_t) t] = (float) ((double) logits[(size_t) (t * V + flat_targets[(size_t) t])] - lse);
        }
        return lp;
    };
    auto compute_weighted_pass_prob = [&](const std::vector<float> & logits) -> double {
        const auto lp = compute_rollout_logp(logits);
        double num = 0.0, den = 0.0;
        for (int64_t t = 0; t < T; ++t) {
            if (flat_opd_mask[(size_t) t] > 0.0f && flat_passed[(size_t) t]) {
                num += (double) flat_opd_mask[(size_t) t] * std::exp((double) lp[(size_t) t]);
                den += (double) flat_opd_mask[(size_t) t];
            }
        }
        return den > 0.0 ? (num / den) : 0.0;
    };

    const std::vector<float> old_lp = compute_rollout_logp(init_logits);
    const std::vector<float> ref_lp = old_lp;
    const double pass_prob_before   = compute_weighted_pass_prob(init_logits);

    ggml_backend_t be = init_backend(a.device);
    if (ggml_backend_is_cpu(be)) ggml_backend_cpu_set_n_threads(be, a.threads);
    ggml_backend_t cpu = ggml_backend_is_cpu(be) ? nullptr : ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    struct rlvr_be_guard_t {
        ggml_backend_t b, c;
        ~rlvr_be_guard_t() { if (c) ggml_backend_free(c); if (b) ggml_backend_free(b); }
    } guard{ be, cpu };

    std::vector<ggml_backend_t> bks = { be };
    if (cpu) bks.push_back(cpu);

    ggml_context * pctx = ggml_init({ 16 * ggml_tensor_overhead() + 1024, nullptr, true });
    ggml_tensor * s_logits = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, V, T);
    ggml_set_param(s_logits);
    ggml_backend_buffer_t pbuf = ggml_backend_alloc_ctx_tensors(pctx, be);
    if (!pbuf) { ggml_free(pctx); throw std::runtime_error("lbqat rlvr-opd: failed to allocate parameter buffer"); }

    std::vector<float> w_host = init_logits;
    std::vector<float> adam_m(w_host.size(), 0.0f), adam_v(w_host.size(), 0.0f), grad_buf(w_host.size(), 0.0f);
    ggml_backend_tensor_set(s_logits, w_host.data(), 0, w_host.size() * sizeof(float));

    llama_opd_cfg opd_cfg;
    opd_cfg.mode = omode;

    const float lr = a.lr_set ? a.lr : 8e-2f;
    const float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f;
    double loss_first = 0.0, loss_last = 0.0;
    double pg_first = 0.0, pg_last = 0.0;
    double opd_first = 0.0, opd_last = 0.0;
    double kl_last = 0.0;

    for (int step = 0; step < steps; ++step) {
        const size_t max_nodes = 2048;
        ggml_context * gctx = ggml_init({ 2048 * ggml_tensor_overhead() + 2 * ggml_graph_overhead_custom(max_nodes, true) + 32768, nullptr, true });
        ggml_tensor * g_ids  = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, T);    ggml_set_input(g_ids);
        ggml_tensor * g_old  = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, T);    ggml_set_input(g_old);
        ggml_tensor * g_ref  = (gcfg.kl_beta > 0.0f) ? ggml_new_tensor_1d(gctx, GGML_TYPE_F32, T) : nullptr;
        if (g_ref) ggml_set_input(g_ref);
        ggml_tensor * g_adv  = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, T);    ggml_set_input(g_adv);
        ggml_tensor * g_w    = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, T);    ggml_set_input(g_w);
        ggml_tensor * g_tlog = (a.opd_weight > 0.0f) ? ggml_new_tensor_2d(gctx, GGML_TYPE_F32, V, T) : nullptr;
        ggml_tensor * g_omsk = (a.opd_weight > 0.0f) ? ggml_new_tensor_1d(gctx, GGML_TYPE_F32, T)    : nullptr;
        if (g_tlog) ggml_set_input(g_tlog);
        if (g_omsk) ggml_set_input(g_omsk);

        ggml_tensor * pg_t = nullptr;
        ggml_tensor * kl_t = nullptr;
        ggml_tensor * l_grpo = llama_grpo_loss(gctx, s_logits, g_ids, g_old, g_ref, g_adv, g_w, gcfg, /*normalizer=*/1.0f, &pg_t, &kl_t);
        ggml_tensor * l_opd  = (a.opd_weight > 0.0f)
            ? llama_opd_loss(gctx, s_logits, g_tlog, g_omsk, opd_cfg, g_ids)
            : nullptr;
        ggml_tensor * l_tot  = l_opd
            ? ggml_add(gctx, l_grpo, ggml_scale(gctx, l_opd, a.opd_weight))
            : l_grpo;
        ggml_set_output(l_tot);
        if (l_opd) ggml_set_output(l_opd);
        if (pg_t) ggml_set_output(pg_t);
        if (kl_t) ggml_set_output(kl_t);
        ggml_set_loss(l_tot);

        ggml_cgraph * gf = ggml_new_graph_custom(gctx, max_nodes, true);
        ggml_build_forward_expand(gf, l_tot);
        ggml_cgraph * gb = ggml_graph_dup(gctx, gf, false);
        ggml_build_backward_expand(gctx, gb, nullptr, GGML_TYPE_F32, nullptr);

        ggml_backend_sched_t sched = ggml_backend_sched_new(bks.data(), nullptr, (int) bks.size(), max_nodes, false, false);
        if (!ggml_backend_sched_alloc_graph(sched, gb)) {
            ggml_backend_sched_free(sched);
            ggml_free(gctx);
            ggml_backend_buffer_free(pbuf);
            ggml_free(pctx);
            throw std::runtime_error("lbqat rlvr-opd: graph alloc failed");
        }
        ggml_backend_tensor_set(g_ids,  flat_targets.data(),   0, flat_targets.size() * sizeof(int32_t));
        ggml_backend_tensor_set(g_old,  old_lp.data(),         0, old_lp.size() * sizeof(float));
        if (g_ref) ggml_backend_tensor_set(g_ref, ref_lp.data(), 0, ref_lp.size() * sizeof(float));
        ggml_backend_tensor_set(g_adv,  flat_adv.data(),       0, flat_adv.size() * sizeof(float));
        ggml_backend_tensor_set(g_w,    flat_weights.data(),   0, flat_weights.size() * sizeof(float));
        if (l_opd) {
            ggml_backend_tensor_set(g_tlog, teacher_logits.data(), 0, teacher_logits.size() * sizeof(float));
            ggml_backend_tensor_set(g_omsk, flat_opd_mask.data(),  0, flat_opd_mask.size() * sizeof(float));
        }
        const float one = 1.0f;
        ggml_backend_tensor_set(ggml_graph_get_grad(gb, l_tot), &one, 0, sizeof(float));

        const ggml_status st = ggml_backend_sched_graph_compute(sched, gb);
        if (st != GGML_STATUS_SUCCESS) {
            ggml_backend_sched_free(sched);
            ggml_free(gctx);
            ggml_backend_buffer_free(pbuf);
            ggml_free(pctx);
            throw std::runtime_error("lbqat rlvr-opd: graph compute failed");
        }

        float lv = 0.0f, pv = 0.0f, ov = 0.0f, kv = 0.0f;
        ggml_backend_tensor_get(l_tot, &lv, 0, sizeof(float));
        if (l_opd) ggml_backend_tensor_get(l_opd, &ov, 0, sizeof(float));
        if (pg_t) ggml_backend_tensor_get(pg_t, &pv, 0, sizeof(float));
        if (kl_t) ggml_backend_tensor_get(kl_t, &kv, 0, sizeof(float));
        if (step == 0) { loss_first = lv; pg_first = pv; opd_first = ov; }
        loss_last = lv; pg_last = pv; opd_last = ov; kl_last = kv;

        ggml_tensor * grad = ggml_graph_get_grad(gb, s_logits);
        if (grad) {
            ggml_backend_tensor_get(grad, grad_buf.data(), 0, grad_buf.size() * sizeof(float));
            const float bc1 = 1.0f - std::pow(beta1, (float) (step + 1));
            const float bc2 = 1.0f - std::pow(beta2, (float) (step + 1));
            for (size_t i = 0; i < w_host.size(); ++i) {
                const float gi = grad_buf[i];
                if (!std::isfinite(gi)) continue;
                adam_m[i] = beta1 * adam_m[i] + (1.0f - beta1) * gi;
                adam_v[i] = beta2 * adam_v[i] + (1.0f - beta2) * gi * gi;
                w_host[i] -= lr * (adam_m[i] / bc1) / (std::sqrt(adam_v[i] / bc2) + eps);
            }
            ggml_backend_tensor_set(s_logits, w_host.data(), 0, w_host.size() * sizeof(float));
        }

        ggml_backend_sched_free(sched);
        ggml_free(gctx);
    }

    ggml_backend_buffer_free(pbuf);
    ggml_free(pctx);

    const double pass_prob_after = compute_weighted_pass_prob(w_host);
    double prompt_max_drift = 0.0;
    for (int64_t t = 0; t < T; ++t) {
        if (!flat_is_prompt[(size_t) t]) continue;
        for (int32_t v = 0; v < V; ++v) {
            const size_t idx = (size_t) (t * V + v);
            prompt_max_drift = std::max(prompt_max_drift, std::fabs((double) w_host[idx] - (double) init_logits[idx]));
        }
    }

    const double mean_reward = n_rollouts_total > 0 ? (reward_sum / (double) n_rollouts_total) : 0.0;
    const double pass_rate   = n_rollouts_total > 0 ? ((double) n_rollouts_pass / (double) n_rollouts_total) : 0.0;

    printf("rlvr-opd (algo=%s opd=%s opd_w=%.3f kl=%.4f stop_boost=%.2f steps=%d device=%s):\n",
           a.rlvr_algo.c_str(), a.opd_mode.c_str(), a.opd_weight, a.kl_coef, a.stop_token_boost, steps, ggml_backend_name(be));
    printf("  groups: active=%d skipped=%d | rollouts=%d pass_rate=%.3f mean_reward=%.4f\n",
           n_groups_active, n_groups_skipped, n_rollouts_total, pass_rate, mean_reward);
    printf("  loss:   %.6f -> %.6f | pg: %.6f -> %.6f | opd: %.6f -> %.6f | kl_k3: %.6f\n",
           loss_first, loss_last, pg_first, pg_last, opd_first, opd_last, kl_last);
    printf("  pass_tok_prob: %.4f -> %.4f | prompt_max_drift: %.2e\n",
           pass_prob_before, pass_prob_after, prompt_max_drift);

    if (!a.out.empty()) {
        std::ostringstream oss;
        oss << "{\n"
            << "  \"command\": \"rlvr-opd\",\n"
            << "  \"device\": \"" << ggml_backend_name(be) << "\",\n"
            << "  \"algo\": \"" << a.rlvr_algo << "\",\n"
            << "  \"opd_mode\": \"" << a.opd_mode << "\",\n"
            << "  \"opd_weight\": " << a.opd_weight << ",\n"
            << "  \"kl_coef\": " << a.kl_coef << ",\n"
            << "  \"stop_token_boost\": " << a.stop_token_boost << ",\n"
            << "  \"steps\": " << steps << ",\n"
            << "  \"groups_active\": " << n_groups_active << ",\n"
            << "  \"groups_skipped\": " << n_groups_skipped << ",\n"
            << "  \"rollouts_total\": " << n_rollouts_total << ",\n"
            << "  \"pass_rate\": " << pass_rate << ",\n"
            << "  \"mean_reward\": " << mean_reward << ",\n"
            << "  \"loss_first\": " << loss_first << ",\n"
            << "  \"loss_last\": " << loss_last << ",\n"
            << "  \"pg_loss_first\": " << pg_first << ",\n"
            << "  \"pg_loss_last\": " << pg_last << ",\n"
            << "  \"opd_loss_first\": " << opd_first << ",\n"
            << "  \"opd_loss_last\": " << opd_last << ",\n"
            << "  \"kl_k3_last\": " << kl_last << ",\n"
            << "  \"pass_prob_before\": " << pass_prob_before << ",\n"
            << "  \"pass_prob_after\": " << pass_prob_after << ",\n"
            << "  \"prompt_max_drift\": " << prompt_max_drift << "\n"
            << "}\n";
        write_text_file(a.out, oss.str());
    }
    return 0;
}

static int run_tequila_export(const args_t & a) {
    if (a.d_out < 1 || a.d_in < 1 || a.bench_iters < 1) {
        throw std::runtime_error("lbqat tequila-export: require --d-out>=1, --d-in>=1, --bench-iters>=1");
    }
    const int64_t d_out = a.d_out;
    const int64_t d_in  = a.d_in;
    const size_t  N     = (size_t) d_out * (size_t) d_in;
    const uint64_t seed = a.seed ? a.seed : 1337ull;

    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const float sc = 1.0f / std::sqrt((float) d_in);

    std::vector<float> W(N), x((size_t) d_in);
    for (float & v : W) v = nd(rng) * sc;
    for (float & v : x) v = nd(rng);

    const auto exp = llama_tequila_export_ternary(W.data(), d_out, d_in, a.tequila_lambda, 1e-6f, /*per_row_scale=*/true);
    const auto unpacked = llama_tequila_unpack_trits(exp.packed.data(), exp.packed.size(), N);
    size_t trit_mismatches = 0;
    for (size_t i = 0; i < N; ++i) {
        if (unpacked[i] != exp.trits[i]) ++trit_mismatches;
    }

    std::vector<float> y_tq((size_t) d_out, 0.0f);
    llama_tequila_tq158_matvec(exp, x.data(), y_tq.data(), /*include_dead_bias=*/true);

    double parity_max_err = 0.0, dot_d = 0.0, na_d = 0.0, nb_d = 0.0;
    for (int64_t r = 0; r < d_out; ++r) {
        double ref_tern = 0.0, ref_dense = 0.0;
        for (int64_t c = 0; c < d_in; ++c) {
            ref_tern  += (double) exp.trits[(size_t) (r * d_in + c)] * (double) x[(size_t) c];
            ref_dense += (double) W[(size_t) (r * d_in + c)] * (double) x[(size_t) c];
        }
        ref_tern = ref_tern * (double) exp.scales[(size_t) r] + (double) exp.b_dead_row[(size_t) r];
        parity_max_err = std::max(parity_max_err, std::fabs(ref_tern - (double) y_tq[(size_t) r]));
        dot_d += ref_dense * (double) y_tq[(size_t) r];
        na_d  += ref_dense * ref_dense;
        nb_d  += (double) y_tq[(size_t) r] * (double) y_tq[(size_t) r];
    }
    const double dense_cosine = dot_d / std::sqrt(std::max(na_d * nb_d, 1e-24));

    const auto tb0 = std::chrono::steady_clock::now();
    for (int it = 0; it < a.bench_iters; ++it) {
        llama_tequila_tq158_matvec(exp, x.data(), y_tq.data(), /*include_dead_bias=*/true);
    }
    const auto tb1 = std::chrono::steady_clock::now();
    const double total_us = std::chrono::duration<double, std::micro>(tb1 - tb0).count();
    const double avg_us   = total_us / (double) a.bench_iters;
    const double gops     = (2.0 * (double) N) / (std::max(avg_us, 1e-6) * 1e3);

    const double effective_bpw   = 8.0 * (double) exp.packed.size() / (double) N;
    const size_t total_exp_bytes = exp.packed.size() + (exp.scales.size() + exp.b_dead_row.size()) * sizeof(float);
    const double comp_vs_f32     = (double) (N * sizeof(float))    / (double) std::max<size_t>(1, total_exp_bytes);
    const double comp_vs_f16     = (double) (N * sizeof(uint16_t)) / (double) std::max<size_t>(1, total_exp_bytes);

    printf("tequila-export (d_out=%lld d_in=%lld lambda=%.3g):\n", (long long) d_out, (long long) d_in, a.tequila_lambda);
    printf("  tq1_58: packed_bytes=%zu total_bytes=%zu bpw=%.4f comp_f32=%.2fx comp_f16=%.2fx deadzone=%.4f\n",
           exp.packed.size(), total_exp_bytes, effective_bpw, comp_vs_f32, comp_vs_f16, exp.deadzone_frac);
    printf("  verify: trit_mismatches=%zu parity_max_err=%.3e dense_cosine=%.6f | bench: %.2f us/matvec (%.3f GOp/s)\n",
           trit_mismatches, parity_max_err, dense_cosine, avg_us, gops);

    if (!a.out.empty()) {
        std::ostringstream oss;
        oss << "{\n"
            << "  \"command\": \"tequila-export\",\n"
            << "  \"d_out\": " << d_out << ",\n"
            << "  \"d_in\": " << d_in << ",\n"
            << "  \"tequila_lambda\": " << a.tequila_lambda << ",\n"
            << "  \"packed_bytes\": " << exp.packed.size() << ",\n"
            << "  \"total_bytes\": " << total_exp_bytes << ",\n"
            << "  \"effective_bpw\": " << effective_bpw << ",\n"
            << "  \"compression_vs_f32\": " << comp_vs_f32 << ",\n"
            << "  \"compression_vs_f16\": " << comp_vs_f16 << ",\n"
            << "  \"deadzone_frac\": " << exp.deadzone_frac << ",\n"
            << "  \"trit_mismatches\": " << trit_mismatches << ",\n"
            << "  \"parity_max_err\": " << parity_max_err << ",\n"
            << "  \"dense_cosine\": " << dense_cosine << ",\n"
            << "  \"bench_iters\": " << a.bench_iters << ",\n"
            << "  \"avg_us\": " << avg_us << ",\n"
            << "  \"gops_per_s\": " << gops << "\n"
            << "}\n";
        write_text_file(a.out, oss.str());
    }
    if (trit_mismatches > 0 || parity_max_err > 1e-4) {
        throw std::runtime_error("lbqat tequila-export: verification parity failed");
    }
    return 0;
}

int main(int argc, char ** argv) {
    // CUDA graph capture of the training step aborts with "unspecified launch failure" on the RTX PRO 6000 (ggml_cuda_graph_evaluate_and_capture); eager launches are correct
#ifdef _WIN32
    if (!getenv("GGML_CUDA_DISABLE_GRAPHS")) { _putenv_s("GGML_CUDA_DISABLE_GRAPHS", "1"); }
#else
    setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 0);
#endif
    args_t a;
    if (!parse(argc, argv, a)) { usage(); return 2; }
    try {
        // Pure-RCO standalone subcommands (no model file needed)
        if (a.cmd == "rco-bpw") {
            if (a.sensitivities_csv.empty()) throw std::runtime_error("lbqat rco-bpw: --sensitivities is required");
            const std::vector<double> sens = parse_csv_f64(a.sensitivities_csv);
            std::vector<double> params = a.params_csv.empty() ? std::vector<double>(sens.size(), 1.0) : parse_csv_f64(a.params_csv);
            const std::vector<double> bpw = llama_rco_solve_bpw_schedule(sens, params, a.target_bpw, a.min_bpw, a.max_bpw);
            if (!a.out.empty()) llama_rco_write_bpw_json(a.out, bpw, a.target_bpw);
            printf("rco-bpw (target %.4f):", a.target_bpw);
            for (double b : bpw) printf(" %.4f", b);
            printf("\n");
            return 0;
        }
        if (a.cmd == "rco-experts") {
            if (a.importance_csv.empty() || a.keep_experts <= 0) throw std::runtime_error("lbqat rco-experts: --importance and --keep are required");
            const std::vector<double> imp = parse_csv_f64(a.importance_csv);
            const auto masks = llama_rco_solve_expert_mask({ imp }, a.keep_experts);
            printf("rco-experts (keep %d/%zu):", a.keep_experts, imp.size());
            for (int m : masks[0]) printf(" %d", m);
            printf("\n");
            return 0;
        }
        if (a.cmd == "rco-expert-bpw") {
            if (a.sensitivities_csv.empty() || a.freqs_csv.empty()) throw std::runtime_error("lbqat rco-expert-bpw: --sensitivities and --freqs are required");
            const std::vector<double> sens = parse_csv_f64(a.sensitivities_csv);
            const std::vector<double> freqs = parse_csv_f64(a.freqs_csv);
            std::vector<double> params = a.params_csv.empty() ? std::vector<double>(sens.size(), 1.0) : parse_csv_f64(a.params_csv);
            const auto res = llama_rco_solve_per_expert_bpw({ sens }, { freqs }, { params }, a.target_bpw, a.min_bpw, a.max_bpw, a.freq_exp, true);
            if (!a.out.empty()) llama_rco_write_bpw_json(a.out, res[0], a.target_bpw);
            printf("rco-expert-bpw (target %.4f):", a.target_bpw);
            for (double b : res[0]) printf(" %.4f", b);
            printf("\n");
            return 0;
        }
        if (a.cmd == "rco-hybrid-expert-bpw") {
            if (a.sensitivities_csv.empty() || a.freqs_csv.empty() || a.router_l2_csv.empty()) {
                throw std::runtime_error("lbqat rco-hybrid-expert-bpw: --sensitivities, --freqs, and --router-l2 are required");
            }
            const std::vector<double> sens = parse_csv_f64(a.sensitivities_csv);
            const std::vector<double> freqs = parse_csv_f64(a.freqs_csv);
            const std::vector<double> rl2 = parse_csv_f64(a.router_l2_csv);
            std::vector<double> params = a.params_csv.empty() ? std::vector<double>(sens.size(), 1.0) : parse_csv_f64(a.params_csv);
            const auto res = llama_rco_solve_hybrid_expert_bpw({ sens }, { freqs }, { rl2 }, { params },
                a.target_bpw, a.min_bpw, a.max_bpw, a.w_freq, a.w_router, a.freq_exp, 1.0, true);
            if (!a.out.empty()) llama_rco_write_bpw_json(a.out, res[0], a.target_bpw);
            printf("rco-hybrid-expert-bpw (target %.4f):", a.target_bpw);
            for (double b : res[0]) printf(" %.4f", b);
            printf("\n");
            return 0;
        }
        if (a.cmd == "rco-casp") {
            const std::vector<double> sens = llama_casp_proj_sensitivities(a.attn_sparsity);
            std::vector<double> params = a.params_csv.empty() ? std::vector<double>(sens.size(), 1.0) : parse_csv_f64(a.params_csv);
            const std::vector<double> bpw = llama_rco_solve_bpw_schedule(sens, params, a.target_bpw, a.min_bpw, a.max_bpw);
            if (!a.out.empty()) llama_rco_write_bpw_json(a.out, bpw, a.target_bpw);
            printf("rco-casp (sparsity %.3f target %.4f):", a.attn_sparsity, a.target_bpw);
            for (double b : bpw) printf(" %.4f", b);
            printf("\n");
            return 0;
        }
        if (a.cmd == "paretoq-hybrid") {
            if (a.sensitivities_csv.empty()) throw std::runtime_error("lbqat paretoq-hybrid: --sensitivities is required");
            const std::vector<double> sens = parse_csv_f64(a.sensitivities_csv);
            std::vector<double> pcounts = a.params_csv.empty() ? std::vector<double>(sens.size(), 1e6) : parse_csv_f64(a.params_csv);
            llama_hybrid_plan_opts hcfg;
            hcfg.target_avg_bpw = a.target_bpw;
            const auto plan = llama_paretoq_hybrid_plan(sens, pcounts, hcfg);
            if (!a.out.empty()) llama_paretoq_write_hybrid_plan_json(a.out, plan);
            printf("paretoq-hybrid (target %.4f avg %.4f):", a.target_bpw, plan.achieved_avg_bpw);
            for (size_t i = 0; i < plan.tier_names.size(); ++i) printf(" L%zu:%s(%.2f)", i, plan.tier_names[i].c_str(), plan.layer_bpw[i]);
            printf("\n");
            return 0;
        }
        if (a.cmd == "moe-stage1")     return run_moe_stage1(a);
        if (a.cmd == "rlvr-opd")       return run_rlvr_opd(a);
        if (a.cmd == "tequila-export") return run_tequila_export(a);

        if (a.model.empty() || (a.cmd != "init" && a.cmd != "cache-teacher" && a.cmd != "train" && a.cmd != "export" && a.cmd != "eval")) { usage(); return 2; }

        ggml_backend_t be = init_backend(a.device);
        if (ggml_backend_is_cpu(be)) ggml_backend_cpu_set_n_threads(be, a.threads);
        std::vector<ggml_backend_t> bks = { be };
        ggml_backend_t cpu = nullptr;
        if (!ggml_backend_is_cpu(be)) { cpu = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(cpu, a.threads); bks.push_back(cpu); }

        auto mf = lbq_load_model(a.model, be);
        lbq_dense dense = lbq_bind_dense(mf->g, mf->ctx);
        fprintf(stderr, "model: %lld layers, d %lld, heads %lld/%lld x %lld, ff %lld, vocab %lld\n", (long long) dense.hp.n_layer, (long long) dense.hp.n_embd,
                (long long) dense.hp.n_head, (long long) dense.hp.n_head_kv, (long long) dense.hp.head_dim, (long long) dense.hp.n_ff, (long long) dense.hp.n_vocab);
        lbq_cfg cfg;
        cfg.seq = a.seq; cfg.accum = a.batch; cfg.lam = a.lam;
        cfg.grad_ckpt = a.grad_ckpt || a.offload_activations;
        cfg.exact_f32 = a.exact_f32;
        cfg.softmax_attn = a.attn == "softmax" || (a.attn == "auto" && !ggml_backend_is_cpu(be));
        cfg.kv_f16 = !cfg.softmax_attn && !ggml_backend_is_cpu(be) && lbq_kv_f16_supported(dense.hp.head_dim);
        cfg.loss_type = llama_lb_loss_from_name(a.loss_type);
        cfg.loss_norm = llama_lb_loss_norm_from_name(a.loss_normalization);
        cfg.jsd_beta = a.jsd_beta;
        cfg.skew_alpha = a.skew_alpha;
        cfg.lm_head_chunk = a.lm_head_chunk;
        cfg.trust_radius = a.trust_radius;

        if (a.cmd == "init") {
            if (a.out.empty()) throw std::runtime_error("lbqat: init needs --out");
            lbq_init_opts io;
            io.bpw = a.bpw > 0.0f ? (double) a.bpw : 1.0;
            io.residual = !a.no_residual;
            io.whiten = llama_lb_whiten_from_name(a.init_whiten);
            io.whiten_alpha = a.whiten_alpha;
            io.refine_hg = a.refine_hg;
            io.calib_seqs = a.calib_seqs;
            io.seq = a.seq;
            io.hadamard_block = a.hadamard_block;
            io.sparse_ratio = a.sparse_ratio;
            io.sparse_iters = a.sparse_iters;
            io.init_nabf = a.init_nabf;
            io.nabf_thresh = a.nabf_thresh;
            io.seed = a.seed ? a.seed : 1337ull;
            if (!a.bpw_schedule.empty()) io.layer_bpw = llama_rco_read_bpw_json(a.bpw_schedule);
            std::vector<int32_t> cids;
            if (!a.train_ids.empty()) cids = lbq_read_npy_ids(a.train_ids);
            lbq_init_latents_gguf(dense, io, cids, a.out, bks, cfg.softmax_attn, cfg.kv_f16);
            fprintf(stderr, "wrote %s\n", a.out.c_str());
            return 0;
        }
        if (a.cmd == "cache-teacher") {
            if (a.train_ids.empty() || a.out.empty()) throw std::runtime_error("lbqat: cache-teacher needs --train-ids and --out");
            if (a.topk < 1) throw std::runtime_error("lbqat: --topk must be >= 1");
            auto teacher = lbq_make_teacher(dense, a.teacher_bits, be);
            const std::vector<int32_t> tr = lbq_read_npy_ids(a.train_ids);
            lbq_cache_teacher(teacher->dense, cfg, tr, a.topk, a.max_seqs, a.out, bks);
            fprintf(stderr, "wrote %s\n", a.out.c_str());
            return 0;
        }
        if (a.cmd == "eval") {
            if (a.val_ids.empty()) throw std::runtime_error("lbqat: eval needs --val-ids");
            const std::vector<int32_t> ids = lbq_read_npy_ids(a.val_ids);
            auto teacher = lbq_make_teacher(dense, a.teacher_bits, be);
            const double t = lbq_eval_ppl(teacher->dense, nullptr, cfg, ids, a.val_seqs, bks);
            printf("teacher (bits %d) val ppl %.6g\n", a.teacher_bits, t);
            if (!a.ckpt.empty()) {
                auto st = lbq_load_student(a.ckpt, dense.hp, be);
                printf("student val ppl %.6g\n", lbq_eval_ppl(dense, st.get(), cfg, ids, a.val_seqs, bks));
            }
            return 0;
        }
        if (a.cmd == "export") {
            if (a.ckpt.empty() || a.out.empty()) throw std::runtime_error("lbqat: export needs --ckpt and --out");
            auto st = lbq_load_student(a.ckpt, dense.hp, be);
            lbq_export(a.model, *st, dense.hp, a.out);
            fprintf(stderr, "wrote %s\n", a.out.c_str());
            return 0;
        }

        // train
        if (a.train_ids.empty() || a.out.empty() || a.steps <= 0) throw std::runtime_error("lbqat: train needs --train-ids, --out and --steps");
        if (a.batch < 1 || a.seq < 8) throw std::runtime_error("lbqat: --batch >= 1 and --seq >= 8");
        const std::string init = !a.resume.empty() ? a.resume : a.init_from;
        if (init.empty()) throw std::runtime_error("lbqat: train needs --init-from (init subcommand or export_latents.py) or --resume");
        std::error_code mkec;
        std::filesystem::create_directories(a.out, mkec);
        if (mkec) throw std::runtime_error("lbqat: cannot create " + a.out + ": " + mkec.message());
        if (a.latent_dtype != "f32" && a.latent_dtype != "bf16") {
            throw std::runtime_error("lbqat: --latent-dtype must be f32 or bf16");
        }
        const ggml_type lat_type = (a.latent_dtype == "bf16") ? GGML_TYPE_BF16 : GGML_TYPE_F32;
        auto st = lbq_load_student(init, dense.hp, be, nullptr, nullptr, lat_type, a.scales_only);
        check_student(a, *st);
        fprintf(stderr, "student: %lld trainable parameters (%s), %s residual, optimizer %s%s, loss %s/%s%s, teacher %s\n",
                (long long) st->n_params(),
                st->scales_only ? "scales-only packed 1-bit" : (st->latent_type == GGML_TYPE_BF16 ? "bf16+SR latents, f32 scales" : "f32 latents+scales"),
                st->any_residual ? "with" : "no",
                st->scales_only ? "adamw" : a.optimizer.c_str(), a.cautious ? "+cautious" : "",
                !a.topk_cache.empty() ? "topk-tail-kl" : llama_lb_loss_name(cfg.loss_type),
                llama_lb_loss_norm_name(cfg.loss_norm),
                cfg.lm_head_chunk > 0 ? (" (chunk=" + std::to_string(cfg.lm_head_chunk) + ")").c_str() : "",
                !a.topk_cache.empty() ? ("cached:" + a.topk_cache).c_str() : ("live bits=" + std::to_string(a.teacher_bits)).c_str());
        std::unique_ptr<lbq_teacher> teacher;
        if (a.topk_cache.empty()) {
            teacher = lbq_make_teacher(dense, a.teacher_bits, be);
        }
        const std::vector<int32_t> tr = lbq_read_npy_ids(a.train_ids);
        const std::vector<int32_t> va = a.val_ids.empty() ? std::vector<int32_t>() : lbq_read_npy_ids(a.val_ids);
        lbq_train_opts o;
        o.optimizer = a.optimizer; o.steps = a.steps; o.stop_at = a.stop_at; o.log_every = a.log_every; o.eval_every = a.eval_every; o.save_every = a.save_every;
        for (size_t p0 = 0; p0 < a.rows_csv.size();) { size_t p1 = a.rows_csv.find(',', p0); if (p1 == std::string::npos) p1 = a.rows_csv.size(); o.rows.push_back(atoll(a.rows_csv.substr(p0, p1 - p0).c_str())); p0 = p1 + 1; }
        o.val_seqs = a.val_seqs; o.lr = a.lr; o.matrix_lr = a.matrix_lr; o.warmup = a.warmup; o.clip = a.clip; o.seed = a.seed; o.out_dir = a.out; o.resume = a.resume;
        o.resqadam_rank = a.resqadam_rank; o.resqadam_interval = a.resqadam_interval; o.q8_block = a.q8_block; o.cautious = a.cautious;
        o.cautious_wd = a.cautious_wd; o.polar_express = a.polar_express; o.wsds_schedule = a.wsds_schedule;
        o.gsq_anneal = a.gsq_anneal; o.gsq_k_start = a.gsq_k_start; o.gsq_k_end = a.gsq_k_end;
        o.gsq_noise_start = a.gsq_noise_start; o.gsq_noise_cutoff = a.gsq_noise_cutoff;
        o.relax_start = a.relax_start; o.relax_cutoff = a.relax_cutoff;
        o.act_mxfp4 = a.act_mxfp4; o.mxfp4_block = a.mxfp4_block;
        o.topk_cache = a.topk_cache; o.ce_weight = a.ce_weight; o.scales_only = st->scales_only;
        o.trust_radius = a.trust_radius; o.offload_activations = a.offload_activations;
        if (!va.empty() && a.resume.empty()) {
            fprintf(stderr, "step 0 val ppl %.6g\n", lbq_eval_ppl(dense, st.get(), cfg, va, a.val_seqs, bks));
        }
        int64_t done = 0;
        lbq_train(dense, teacher ? &teacher->dense : nullptr, *st, cfg, o, tr, va, be, a.threads, &done);
        if (!a.export_out.empty()) { lbq_export(a.model, *st, dense.hp, a.export_out); fprintf(stderr, "wrote %s\n", a.export_out.c_str()); }
        return 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
