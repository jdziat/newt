// llama-lbqat: native C++ LittleBit QAT, Whitened Dual-SVID Init, GSQ, QuEST, Chunked JSD/Skew KL, and RCO Solver.
//
//   llama-lbqat init           --model dense.gguf --bpw X [--bpw-schedule F] [--init-whiten none|diag|cholesky] [--train-ids ids.npy] [--refine-hg N] --out latents.gguf
//   llama-lbqat train          --model dense.gguf --init-from latents.gguf --train-ids train_ids.npy [--val-ids val_ids.npy] --out DIR --steps N ...
//   llama-lbqat export         --model dense.gguf --ckpt DIR/ckpt.gguf --out student.gguf
//   llama-lbqat eval           --model dense.gguf --val-ids val_ids.npy [--ckpt DIR/ckpt.gguf]
//   llama-lbqat rco-bpw        --sensitivities s0,s1,... --params p0,p1,... --target-bpw X [--min-bpw X] [--max-bpw X] [--out bpw.json]
//   llama-lbqat rco-experts    --importance e0,e1,... --keep K
//   llama-lbqat rco-expert-bpw --sensitivities s0,s1,... --freqs f0,f1,... --target-bpw X [--min-bpw X] [--max-bpw X] [--freq-exp X]
#include "llama-lbqat-train.h"
#include "llama-lbqat-init.h"
#include "llama-gsq-rco.h"
#include "llama-quest-hadamard.h"

#include <cstdio>
#include <filesystem>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void usage() {
    fprintf(stderr,
        "usage: llama-lbqat init|train|export|eval|rco-bpw|rco-experts|rco-expert-bpw [options]\n"
        "  --model F          dense qwen3 GGUF (teacher, frozen embedding / norms / head, export base)\n"
        "  --init-from F      latents GGUF (init subcommand or export_latents.py) or a checkpoint of this tool\n"
        "  --resume F         checkpoint (ckpt.gguf) of this tool: parameters AND optimizer state; implies --init-from F\n"
        "  --train-ids F      .npy token ids        --val-ids F  .npy token ids (held-out)    --val-seqs N (16)\n"
        "  --out DIR|F        train: run directory (ckpt.gguf, log.jsonl); init / export / rco-bpw: output file\n"
        "  --export-out F     train: also export the final student to this LittleBit GGUF\n"
        "  --steps N          total steps of the schedule       --stop-at N  stop early, schedule unchanged\n"
        "  --seq N (2048)  --batch N (4: sequences per optimizer step, accumulated one at a time)\n"
        "  --lr X (8e-5)   --matrix-lr X (default --lr)   --warmup X (0.02)   --lam X (10)   --clip X (1.0, 0 = off)\n"
        "  --optimizer adamw|adamw8bit|adamw4bit|lion|lion8bit|lion4bit|meqmuon|resqadam   rule of the latents (scales are AdamW)\n"
        "  --q8-block N (128)          block size for 8-bit / 4-bit quantized optimizers\n"
        "  --cautious                  Cautious sign-alignment update mask (arXiv 2411.16085)\n"
        "  --gsq-anneal                GSQ temperature-annealed SmoothSign sharpness k(t) (arXiv 2604.18556)\n"
        "  --gsq-k-start X (8.0)  --gsq-k-end X (48.0)   GSQ SmoothSign sharpness range\n"
        "  --gsq-noise-start X (0.0)  --gsq-noise-cutoff X (0.8)   GSQ 2-class logistic noise scale & cutoff\n"
        "  --trust-radius X (0.0)      QuEST trust-region STE gradient mask radius (0 = off)\n"
        "  --loss-type kl|rkl|jsd|skew_fkl|skew_rkl   distillation divergence (default kl)\n"
        "  --jsd-beta X (0.5)  --skew-alpha X (0.1)   JSD / skewed-KL mixing parameter\n"
        "  --lm-head-chunk N (0)       chunked LM head over token chunks (0 = full [V, T] logits)\n"
        "  --offload-activations       offload checkpointed layer boundaries to host CPU RAM (implies --grad-ckpt)\n"
        "  --init-whiten none|diag|cholesky   init: Dual-SVID whitening mode (ASVD diag or SVD-LLM Cholesky)\n"
        "  --whiten-alpha X (0.5)  --refine-hg N (2)  --calib-seqs N (8)  --bpw-schedule F  --hadamard-block N (0)\n"
        "  --resqadam-rank N (32)  --resqadam-interval N (400)   ResQAdam subspace rank and SVD refresh interval\n"
        "  --teacher-bits 4|8|16|32    precision of the teacher linears (default 16: as stored)\n"
        "  --bpw X / --no-residual     bit-width budget and residual flag\n"
        "  --act-bits 16               activation quantization is not ported (anything but 16 is refused)\n"
        "  --rows a,b,c,...   parity runs: the sequence index of every micro-batch, instead of the seeded shuffle\n"
        "  --attn auto|flash|softmax   attention kernel (auto: softmax on GPU, flash on CPU)\n"
        "  --grad-ckpt        recompute the decoder layers in the backward\n"
        "  --seed N  --log-every N  --eval-every N  --save-every N  --threads N  --device cpu|gpu\n");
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
    std::string loss_type = "kl", init_whiten = "none", bpw_schedule;
    std::string sensitivities_csv, params_csv, importance_csv, freqs_csv;
    int64_t steps = 0, stop_at = 0, log_every = 10, eval_every = 200, save_every = 500;
    int seq = 2048, batch = 4, val_seqs = 16, teacher_bits = 16, act_bits = 16, threads = 8;
    int resqadam_rank = 32, resqadam_interval = 400, q8_block = 128;
    int lm_head_chunk = 0, refine_hg = 2, calib_seqs = 8, hadamard_block = 0, keep_experts = 0;
    float lr = 8e-5f, matrix_lr = -1.0f, warmup = 0.02f, lam = 10.0f, clip = 1.0f, bpw = -1.0f;
    float gsq_k_start = 8.0f, gsq_k_end = 48.0f, gsq_noise_start = 0.0f, gsq_noise_cutoff = 0.8f;
    float trust_radius = 0.0f, jsd_beta = 0.5f, skew_alpha = 0.1f, whiten_alpha = 0.5f;
    double target_bpw = 1.0, min_bpw = 0.5, max_bpw = 2.0, freq_exp = 1.0;
    bool no_residual = false, grad_ckpt = false, exact_f32 = false, cautious = false, gsq_anneal = false, offload_activations = false;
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
        else if (k == "--gsq-anneal") a.gsq_anneal = true;
        else if (k == "--gsq-k-start") a.gsq_k_start = (float) atof(val());
        else if (k == "--gsq-k-end") a.gsq_k_end = (float) atof(val());
        else if (k == "--gsq-noise-start") a.gsq_noise_start = (float) atof(val());
        else if (k == "--gsq-noise-cutoff") a.gsq_noise_cutoff = (float) atof(val());
        else if (k == "--trust-radius") a.trust_radius = (float) atof(val());
        else if (k == "--loss-type") a.loss_type = val();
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
        else if (k == "--sensitivities") a.sensitivities_csv = val();
        else if (k == "--params") a.params_csv = val();
        else if (k == "--importance") a.importance_csv = val();
        else if (k == "--freqs") a.freqs_csv = val();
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
        else if (k == "--lr") a.lr = (float) atof(val());
        else if (k == "--matrix-lr") a.matrix_lr = (float) atof(val());
        else if (k == "--warmup") a.warmup = (float) atof(val());
        else if (k == "--lam") a.lam = (float) atof(val());
        else if (k == "--clip") a.clip = (float) atof(val());
        else if (k == "--bpw") a.bpw = (float) atof(val());
        else if (k == "--no-residual") a.no_residual = true;
        else if (k == "--grad-ckpt") a.grad_ckpt = true;
        else if (k == "--attn") a.attn = val();
        else if (k == "--exact-f32") a.exact_f32 = true;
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

        if (a.model.empty() || (a.cmd != "init" && a.cmd != "train" && a.cmd != "export" && a.cmd != "eval")) { usage(); return 2; }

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
            io.seed = a.seed ? a.seed : 1337ull;
            if (!a.bpw_schedule.empty()) io.layer_bpw = llama_rco_read_bpw_json(a.bpw_schedule);
            std::vector<int32_t> cids;
            if (!a.train_ids.empty()) cids = lbq_read_npy_ids(a.train_ids);
            lbq_init_latents_gguf(dense, io, cids, a.out, bks, cfg.softmax_attn, cfg.kv_f16);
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
        auto st = lbq_load_student(init, dense.hp, be);
        check_student(a, *st);
        fprintf(stderr, "student: %lld trainable parameters, %s residual, optimizer %s%s, loss %s%s, teacher bits %d\n",
                (long long) st->n_params(), st->any_residual ? "with" : "no",
                a.optimizer.c_str(), a.cautious ? "+cautious" : "",
                llama_lb_loss_name(cfg.loss_type),
                cfg.lm_head_chunk > 0 ? (" (chunk=" + std::to_string(cfg.lm_head_chunk) + ")").c_str() : "",
                a.teacher_bits);
        auto teacher = lbq_make_teacher(dense, a.teacher_bits, be);
        const std::vector<int32_t> tr = lbq_read_npy_ids(a.train_ids);
        const std::vector<int32_t> va = a.val_ids.empty() ? std::vector<int32_t>() : lbq_read_npy_ids(a.val_ids);
        lbq_train_opts o;
        o.optimizer = a.optimizer; o.steps = a.steps; o.stop_at = a.stop_at; o.log_every = a.log_every; o.eval_every = a.eval_every; o.save_every = a.save_every;
        for (size_t p0 = 0; p0 < a.rows_csv.size();) { size_t p1 = a.rows_csv.find(',', p0); if (p1 == std::string::npos) p1 = a.rows_csv.size(); o.rows.push_back(atoll(a.rows_csv.substr(p0, p1 - p0).c_str())); p0 = p1 + 1; }
        o.val_seqs = a.val_seqs; o.lr = a.lr; o.matrix_lr = a.matrix_lr; o.warmup = a.warmup; o.clip = a.clip; o.seed = a.seed; o.out_dir = a.out; o.resume = a.resume;
        o.resqadam_rank = a.resqadam_rank; o.resqadam_interval = a.resqadam_interval; o.q8_block = a.q8_block; o.cautious = a.cautious;
        o.gsq_anneal = a.gsq_anneal; o.gsq_k_start = a.gsq_k_start; o.gsq_k_end = a.gsq_k_end;
        o.gsq_noise_start = a.gsq_noise_start; o.gsq_noise_cutoff = a.gsq_noise_cutoff;
        o.trust_radius = a.trust_radius; o.offload_activations = a.offload_activations;
        if (!va.empty() && a.resume.empty()) {
            fprintf(stderr, "step 0 val ppl %.6g\n", lbq_eval_ppl(dense, st.get(), cfg, va, a.val_seqs, bks));
        }
        int64_t done = 0;
        lbq_train(dense, teacher->dense, *st, cfg, o, tr, va, be, a.threads, &done);
        if (!a.export_out.empty()) { lbq_export(a.model, *st, dense.hp, a.export_out); fprintf(stderr, "wrote %s\n", a.export_out.c_str()); }
        return 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
