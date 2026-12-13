// Task 7c: rank LTX-2.5's open architectural binaries against the DATA.
//
// WHY THIS EXISTS. Four choices in the DiT (gate placement relative to
// `to_out`, `qk_norm` semantics, the `rope_type: "split"` pairing, the [dim,5]
// a2v slice order) and several in the Gemma-4 conditioning tower rest on
// convention, not evidence. The obvious way to settle them -- compare against
// an independent implementation -- is unavailable: the only reference this
// branch could build transliterates our own C++, so agreement proves plumbing
// and cannot falsify architecture.
//
// THE MEASUREMENT. Flow matching gives a ground truth that needs no reference
// implementation at all. With a REAL latent x0 (encoded from a real clip by the
// VAE encoder) and noise
// eps:
//
//     x_t    = (1 - t) * x0 + t * eps          the noisy latent at time t
//     v_true = eps - x0                        the flow-matching target
//     v_hat  = ltx2_denoise_step_full(x_t, t)  what the model predicts
//
// A correctly-wired model's v_hat correlates with v_true. A mis-wired one's
// collapses toward zero. The number is objective and rankable.
//
// THE CONFOUND, AND WHAT IS DONE ABOUT IT. x_t itself carries t*v_true, so a
// model that merely passed its input through would score a large raw
// correlation while knowing nothing. Every residual stream in the transformer
// offers exactly that path. The PRIMARY statistic is therefore the PARTIAL
// correlation of v_hat with v_true holding x_t fixed: both series are
// linearly regressed on x_t and the residuals correlated. The pass-through
// predictor scores exactly 0 there by construction. Raw correlation is printed
// too, but it is not the ranking.
//
// WHAT THIS CANNOT SEE. Anything the correlation is invariant to: a global
// scale on the conditioning (the connector's output norm absorbs it and
// correlation is scale-free), and any choice whose two readings coincide on
// this input. Read the ranking as evidence, not proof, and read a tie as a tie.
//
// Build: cmake --build build --target ltx2-denoise-correlation
// Usage: see usage() below; every flag is required to be explicit.

#include "llama-ltx2.h"

#include "ggml.h"
#include "gguf.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// statistics
// ---------------------------------------------------------------------------

static double mean_of(const std::vector<float> & x) {
    double s = 0.0;
    for (float v : x) { s += v; }
    return s / (double) x.size();
}

static double pearson(const std::vector<float> & a, const std::vector<float> & b) {
    const double ma = mean_of(a), mb = mean_of(b);
    double sab = 0.0, saa = 0.0, sbb = 0.0;
    for (size_t i = 0; i < a.size(); i++) {
        const double da = a[i] - ma, db = b[i] - mb;
        sab += da * db;
        saa += da * da;
        sbb += db * db;
    }
    if (saa <= 0.0 || sbb <= 0.0) { return 0.0; }
    return sab / sqrt(saa * sbb);
}

// Residual of `y` after least-squares regression on `z` (both centred).
static std::vector<float> residualize(const std::vector<float> & y, const std::vector<float> & z) {
    const double my = mean_of(y), mz = mean_of(z);
    double szz = 0.0, syz = 0.0;
    for (size_t i = 0; i < y.size(); i++) {
        const double dz = z[i] - mz;
        szz += dz * dz;
        syz += (y[i] - my) * dz;
    }
    const double beta = (szz > 0.0) ? syz / szz : 0.0;
    std::vector<float> r(y.size());
    for (size_t i = 0; i < y.size(); i++) {
        r[i] = (float) ((y[i] - my) - beta * (z[i] - mz));
    }
    return r;
}

// corr(v_hat, v_true | x_t): the statistic the ranking uses.
static double partial_corr(const std::vector<float> & vhat,
                           const std::vector<float> & vtrue,
                           const std::vector<float> & xt) {
    return pearson(residualize(vhat, xt), residualize(vtrue, xt));
}

// ---------------------------------------------------------------------------
// deterministic gaussian noise -- splitmix64 + Box-Muller, so a (seed, index)
// pair always yields the same value regardless of shape or iteration order.
// ---------------------------------------------------------------------------
static void fill_gaussian(std::vector<float> & out, uint64_t seed) {
    uint64_t s = seed * 0x9E3779B97F4A7C15ull + 0x1234567890ABCDEFull;
    auto next = [&]() {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        return (double) (z >> 11) / 9007199254740992.0;   // [0, 1)
    };
    for (size_t i = 0; i < out.size(); i += 2) {
        double u1 = next(), u2 = next();
        if (u1 < 1e-12) { u1 = 1e-12; }
        const double r = sqrt(-2.0 * log(u1));
        out[i] = (float) (r * cos(2.0 * M_PI * u2));
        if (i + 1 < out.size()) { out[i + 1] = (float) (r * sin(2.0 * M_PI * u2)); }
    }
}

// ---------------------------------------------------------------------------

struct latent_file {
    std::vector<float> data;
    int channels = 0, width = 0, height = 0, frames = 0;
};

// The file is float32, C-contiguous, numpy shape (frames, height, width,
// channels) -- which is exactly a GGML tensor with ne = [channels, width,
// height, frames]. The geometry is passed on the command line rather than
// stored, and the byte count is checked against it.
//
// WHAT THAT CHECK DOES AND DOES NOT CATCH. It catches a file of the wrong SIZE
// -- a different clip, a different resolution, a truncated write. It CANNOT
// catch a silently transposed latent, which is what an earlier version of this
// comment claimed: a permutation of the axes has identical element count by
// construction, so every geometry that is a rearrangement of the true one
// passes here and is then read in the wrong order. Nothing in this harness can
// see that; the geometry on the command line has to be right.
static bool read_latent(const char * path, latent_file & out,
                        int channels, int width, int height, int frames) {
    FILE * f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path);
        return false;
    }
    fseek(f, 0, SEEK_END);
    const long bytes = ftell(f);
    fseek(f, 0, SEEK_SET);

    const size_t want = (size_t) channels * width * height * frames;
    if ((size_t) bytes != want * sizeof(float)) {
        fprintf(stderr, "%s is %ld bytes; %d*%d*%d*%d float32 would be %zu\n",
                path, bytes, channels, width, height, frames, want * sizeof(float));
        fclose(f);
        return false;
    }
    out.data.resize(want);
    const bool ok = fread(out.data.data(), sizeof(float), want, f) == want;
    fclose(f);
    out.channels = channels;
    out.width    = width;
    out.height   = height;
    out.frames   = frames;
    return ok;
}

static void usage(const char * argv0) {
    fprintf(stderr,
        "usage: %s --dit PATH --latent PATH --geometry C,W,H,F [options]\n"
        "\n"
        "  --dit PATH          the LTX-2.5 DiT GGUF\n"
        "  --latent PATH       float32 latent, C-contiguous (frames, height, width, channels)\n"
        "  --geometry C,W,H,F  its GGML ne order: channels, width, height, frames\n"
        "  --vae PATH          conv video VAE GGUF; supplies per_channel_statistics so the\n"
        "                      latent can be put in the normalized space the DiT expects.\n"
        "                      WITHOUT IT the latent is used as-is and --assume-normalized\n"
        "                      must be given, because feeding a decoder-space latent to the\n"
        "                      transformer is a scale error that no assertion here can see.\n"
        "  --assume-normalized the latent is already ~N(0,1); skip the statistics\n"
        "  --encoder PATH      Gemma-4 text encoder GGUF (enables real conditioning)\n"
        "  --prompt STR        the caption to condition on (requires --encoder)\n"
        "  --timesteps LIST    comma-separated, default 0.01,0.10,0.25,0.50,0.75,0.90.\n"
"                      0.01 is in the DEFAULT because the --gate low-t sign check\n"
"                      triggers at t <= 0.02: with the old default (min 0.10) that\n"
"                      check never executed and --gate printed SKIP.\n"
        "  --seeds N           noise draws per timestep, default 3\n"
        "  --audio-positions N audio latent length, default 8\n"
        "  --threads N         default 16\n"
        "  --sweep WHICH       dit | encoder | none (default dit)\n"
        "  --base G,Q,P,A      the sweep's starting configuration as four enum values\n"
        "                      (gate, qk_norm, rope_pairing, a2v); default 0,0,0,0\n"
        "  --gate              assert the conformance thresholds and exit non-zero if unmet.\n"
"                      Asserts on the BASELINE configuration only -- never on the\n"
"                      sweep's deliberately-wrong alternatives -- and fails rather\n"
"                      than skips when the schedule cannot populate a window.\n"
        "  --zero-cond         control: all-zero conditioning registers (attn2 RUNS, says nothing)\n"
        "  --rand-cond SCALE   control: gaussian conditioning registers at the given rms\n"
        "  --mismatch-t        control: tell the model a timestep that is not the data's\n"
        "  --invert-t          control: tell the model 1-t (the opposite convention)\n",
        argv0);
}

// ---------------------------------------------------------------------------

struct run_config {
    int gate;        // enum ltx2_gate_placement
    int qk;          // enum ltx2_qk_norm_mode
    int pairing;     // enum ltx2_rope_pairing
    int a2v;         // enum ltx2_a2v_slice_order
    int ls_mode;     // enum ltx2_encoder_layer_scalar_mode
    int variant;     // encoder variant bitmask
    std::string name;
    // THE GATE MUST ONLY EVER SEE THIS ROW.
    //
    // `--sweep dit` enumerates the baseline plus six DELIBERATELY-WRONG knob
    // settings, and the gate thresholds were derived from the baseline. Pooling
    // the gate statistics across every configuration -- which is what this
    // harness did until the final review -- makes `--gate` assert
    // "max over {baseline, six known-wrong} > 0.45", i.e. it passes whenever ANY
    // of the seven clears the bar. The shipped configuration can be arbitrarily
    // broken and the gate stays green because one of its own negative controls
    // carried it. Only rows with this flag feed g_*.
    bool is_baseline = false;
};

int main(int argc, char ** argv) {
    const char * dit_path = nullptr, * latent_path = nullptr, * vae_path = nullptr;
    const char * enc_path = nullptr, * prompt = nullptr;
    const char * sweep = "dit";
    std::string ts_list = "0.01,0.10,0.25,0.50,0.75,0.90";
    int C = 0, W = 0, H = 0, F = 0;
    int n_seeds = 3, n_audio = 8, n_threads = 16;
    bool assume_norm = false, mismatch_t = false, invert_t = false;
    // Task 7f controls: synthesise the conditioning instead of encoding a prompt,
    // to separate "the text cross-attention RUNS" from "the caption says something".
    int  synth_cond = 0;          // 0 = off, 1 = zeros, 2 = gaussian
    float synth_scale = 1.0f;
    bool gate = false;
    // Task 7f round 2: the one-knob-off sweep needs a settable starting point.
    // `--sweep dit` is only meaningful relative to a baseline, and once the
    // baseline moves (rope INTERLEAVED -> SPLIT_HALF) the whole ranking has to
    // be re-taken from the new one.
    // Left at -1 they are taken FROM THE LOADED MODEL after ltx2_load, so the
    // harness ranks against whatever the library ships rather than against a
    // second copy of the defaults that can silently drift out of step with it.
    // (It did: round 1 of task 7f measured a "baseline" that pinned all four
    // knobs to hard-coded zeros, which is why changing the library default had
    // no effect on the gate until this was fixed.)
    int base_gate = -1, base_qk = -1, base_pair = -1, base_a2v = -1;

    for (int i = 1; i < argc; i++) {
        auto next = [&](const char * what) -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "%s needs a value\n", what); exit(2); }
            return argv[++i];
        };
        if      (!strcmp(argv[i], "--dit"))     { dit_path    = next("--dit"); }
        else if (!strcmp(argv[i], "--latent"))  { latent_path = next("--latent"); }
        else if (!strcmp(argv[i], "--vae"))     { vae_path    = next("--vae"); }
        else if (!strcmp(argv[i], "--encoder")) { enc_path    = next("--encoder"); }
        else if (!strcmp(argv[i], "--prompt"))  { prompt      = next("--prompt"); }
        else if (!strcmp(argv[i], "--sweep"))   { sweep       = next("--sweep"); }
        else if (!strcmp(argv[i], "--timesteps")) { ts_list   = next("--timesteps"); }
        else if (!strcmp(argv[i], "--seeds"))   { n_seeds     = atoi(next("--seeds")); }
        else if (!strcmp(argv[i], "--audio-positions")) { n_audio = atoi(next("--audio-positions")); }
        else if (!strcmp(argv[i], "--threads")) { n_threads    = atoi(next("--threads")); }
        else if (!strcmp(argv[i], "--assume-normalized")) { assume_norm = true; }
        else if (!strcmp(argv[i], "--mismatch-t"))        { mismatch_t  = true; }
        else if (!strcmp(argv[i], "--invert-t"))          { invert_t    = true; }
        else if (!strcmp(argv[i], "--gate"))              { gate        = true; }
        else if (!strcmp(argv[i], "--base")) {
            if (sscanf(next("--base"), "%d,%d,%d,%d", &base_gate, &base_qk, &base_pair, &base_a2v) != 4) {
                fprintf(stderr, "--base wants gate,qk_norm,rope_pairing,a2v as four integers\n");
                return 2;
            }
        }
        else if (!strcmp(argv[i], "--zero-cond"))         { synth_cond  = 1; }
        else if (!strcmp(argv[i], "--rand-cond"))         { synth_cond  = 2; synth_scale = (float) atof(next("--rand-cond")); }
        else if (!strcmp(argv[i], "--geometry")) {
            if (sscanf(next("--geometry"), "%d,%d,%d,%d", &C, &W, &H, &F) != 4) {
                fprintf(stderr, "--geometry wants C,W,H,F\n");
                return 2;
            }
        } else { usage(argv[0]); return 2; }
    }
    if (!dit_path || !latent_path || C <= 0) { usage(argv[0]); return 2; }
    if (!vae_path && !assume_norm) {
        fprintf(stderr, "refusing: give --vae so the latent can be normalized, or state "
                        "--assume-normalized. A decoder-space latent fed to the transformer is a "
                        "pure scale error and every number below would still look reasonable.\n");
        return 2;
    }

    latent_file lat;
    if (!read_latent(latent_path, lat, C, W, H, F)) { return 1; }

    // ---- put the latent in the space the transformer was trained on --------
    std::vector<float> x0 = lat.data;
    if (vae_path) {
        struct ltx2_vae * vae = ltx2_vae_load(vae_path);
        if (!vae) { fprintf(stderr, "could not load the VAE\n"); return 1; }
        const float * mu = ltx2_vae_latent_mean(vae);
        const float * sd = ltx2_vae_latent_std(vae);
        if (!mu || !sd) { fprintf(stderr, "the VAE carries no per_channel_statistics\n"); return 1; }
        for (size_t i = 0; i < x0.size(); i++) {
            const int c = (int) (i % (size_t) C);
            x0[i] = (float) ((x0[i] - mu[c]) / (sd[c] != 0.0f ? sd[c] : 1.0f));
        }
        ltx2_vae_free(vae);
    }
    {
        double s = 0.0;
        for (float v : x0) { s += (double) v * v; }
        printf("# latent %s: %d x %d x %d x %d, normalized RMS %.4f\n",
               latent_path, C, W, H, F, sqrt(s / (double) x0.size()));
    }

    std::vector<float> timesteps;
    {
        size_t p = 0;
        while (p < ts_list.size()) {
            size_t q = ts_list.find(',', p);
            if (q == std::string::npos) { q = ts_list.size(); }
            timesteps.push_back((float) atof(ts_list.substr(p, q - p).c_str()));
            p = q + 1;
        }
    }

    struct ltx2_ctx * m = ltx2_load(dit_path, enc_path);
    if (!m) { fprintf(stderr, "ltx2_load failed\n"); return 1; }
    ltx2_set_n_threads(m, n_threads);
    const struct ltx2_config * cfg = ltx2_config_of(m);
    if (base_gate < 0) { base_gate = ltx2_gate_placement_of(m); }
    if (base_qk   < 0) { base_qk   = ltx2_qk_norm_mode_of(m);   }
    if (base_pair < 0) { base_pair = ltx2_rope_pairing_of(m);   }
    if (base_a2v  < 0) { base_a2v  = ltx2_a2v_slice_order_of(m); }
    printf("# baseline (from the library defaults unless --base was given): "
           "gate=%d qk_norm=%d rope_pairing=%d a2v=%d\n",
           base_gate, base_qk, base_pair, base_a2v);

    // ---- conditioning, computed ONCE at the shipped encoder settings -------
    //
    // Controller resolution (1): the DiT knobs are pinned against FIXED
    // conditioning. Recomputing it per DiT configuration would confound the
    // two -- the connectors are attention stacks and the DiT knobs reach them
    // too, so a DiT setting would be moving its own input.
    std::vector<float> cond_v_buf, cond_a_buf;
    bool have_cond = false;
    if (enc_path && prompt) {
        struct ggml_init_params ip = { 64ull * 1024 * 1024, nullptr, false };
        struct ggml_context * cc = ggml_init(ip);
        struct ggml_tensor * ov = ggml_new_tensor_2d(cc, GGML_TYPE_F32, cfg->cross_attention_dim,
                                                     cfg->connector_max_sequence_length);
        struct ggml_tensor * oa = ggml_new_tensor_2d(cc, GGML_TYPE_F32, cfg->audio_cross_attention_dim,
                                                     cfg->connector_max_sequence_length);
        struct ggml_tensor * cv = nullptr, * ca = nullptr;
        if (!ltx2_encode_prompt(m, prompt, &cv, &ca) || !ltx2_run_connectors(m, cv, ca, ov, oa)) {
            fprintf(stderr, "conditioning failed\n");
            return 1;
        }
        cond_v_buf.assign((float *) ov->data, (float *) ov->data + ggml_nelements(ov));
        cond_a_buf.assign((float *) oa->data, (float *) oa->data + ggml_nelements(oa));
        have_cond = true;
        printf("# conditioning: \"%s\" -> %d registers, fixed for every DiT configuration\n",
               prompt, cfg->connector_max_sequence_length);
        ggml_free(cc);
    } else if (synth_cond) {
        cond_v_buf.assign((size_t) cfg->cross_attention_dim       * cfg->connector_max_sequence_length, 0.0f);
        cond_a_buf.assign((size_t) cfg->audio_cross_attention_dim * cfg->connector_max_sequence_length, 0.0f);
        if (synth_cond == 2) {
            fill_gaussian(cond_v_buf, 424242ull);
            fill_gaussian(cond_a_buf, 242424ull);
            for (float & x : cond_v_buf) { x *= synth_scale; }
            for (float & x : cond_a_buf) { x *= synth_scale; }
        }
        have_cond = true;
        printf("# conditioning: SYNTHETIC %s (scale %.3f) -- the text cross-attentions RUN, "
               "but carry no caption\n", synth_cond == 1 ? "zeros" : "gaussian", (double) synth_scale);
    } else {
        printf("# conditioning: NONE (unconditional branch; the text cross-attentions are skipped)\n");
    }
    if (have_cond) {
        double sv = 0.0, sa = 0.0;
        for (float x : cond_v_buf) { sv += (double) x * x; }
        for (float x : cond_a_buf) { sa += (double) x * x; }
        printf("# conditioning rms: video %.4f  audio %.4f\n",
               sqrt(sv / (double) cond_v_buf.size()), sqrt(sa / (double) cond_a_buf.size()));
    }

    // ---- the configurations to rank ----------------------------------------
    std::vector<run_config> configs;
    // READ FROM THE LOADED MODEL, exactly like the four DiT knobs above. These
    // two were a local copy of the encoder defaults until the final review --
    // the same defect that made task 7f round 1 rank a "baseline" that was not
    // the library's, surviving one field over inside the fix for it. A ranking
    // harness must never keep its own copy of what it ranks against.
    const int base_ls  = ltx2_encoder_layer_scalar_mode_of(m);
    const int base_var = ltx2_encoder_variant_of(m);
    printf("# encoder baseline (from the library): layer_scalar=%d variant=0x%x\n",
           base_ls, base_var);
    auto add = [&](int g, int q, int p, int a, const char * nm) {
        configs.push_back({ g, q, p, a, base_ls, base_var, nm, false });
    };

    auto add_base = [&](const char * nm) {
        configs.push_back({ base_gate, base_qk, base_pair, base_a2v, base_ls, base_var, nm, true });
    };
    if (!strcmp(sweep, "dit")) {
        // One knob off the baseline at a time. Every alternative is named
        // against the CURRENT baseline, so a --base change re-anchors the whole
        // sweep rather than silently comparing to a configuration that is no
        // longer the reference.
        add_base("baseline");
        if (base_gate != LTX2_GATE_AFTER_TO_OUT) {
            add(LTX2_GATE_AFTER_TO_OUT, base_qk, base_pair, base_a2v, "gate=AFTER_TO_OUT");
        } else {
            add(LTX2_GATE_BEFORE_TO_OUT, base_qk, base_pair, base_a2v, "gate=BEFORE_TO_OUT");
        }
        if (base_qk != LTX2_QK_NORM_PER_HEAD) {
            add(base_gate, LTX2_QK_NORM_PER_HEAD, base_pair, base_a2v, "qk_norm=PER_HEAD");
        } else {
            add(base_gate, LTX2_QK_NORM_FULL_WIDTH, base_pair, base_a2v, "qk_norm=FULL_WIDTH");
        }
        if (base_pair != LTX2_ROPE_PAIR_SPLIT_HALF) {
            add(base_gate, base_qk, LTX2_ROPE_PAIR_SPLIT_HALF, base_a2v, "rope=SPLIT_HALF");
        } else {
            add(base_gate, base_qk, LTX2_ROPE_PAIR_INTERLEAVED, base_a2v, "rope=INTERLEAVED");
        }
        for (int a = 0; a < 3; a++) {
            if (a == base_a2v) { continue; }
            static const char * an[3] = { "a2v=Q_SHIFT_SCALE", "a2v=KV_THEN_Q", "a2v=Q_SCALE_SHIFT" };
            add(base_gate, base_qk, base_pair, a, an[a]);
        }
    } else if (!strcmp(sweep, "encoder")) {
        // The DiT knobs are held at the BASELINE here, not at hard-coded enum
        // values. They were hard-coded to INTERLEAVED / Q_SHIFT_SCALE until task
        // 7f round 2 -- i.e. this branch went on pinning the two settings that
        // round proved wrong, in the one sweep that still owed a re-run, even
        // after `dit` and `none` were fixed to read the library. A ranking
        // harness must never keep its own copy of what it ranks against.
        for (int ls = 0; ls < LTX2_ENC_LAYER_SCALAR_COUNT; ls++) {
            for (int var = 0; var <= LTX2_ENC_VARIANT_ALL; var++) {
                char nm[96];
                snprintf(nm, sizeof(nm), "layer_scalar=%d variant=0x%x", ls, var);
                // Exactly one row of the encoder grid is the shipped encoder
                // configuration; that is the one the gate is entitled to read.
                configs.push_back({ base_gate, base_qk, base_pair, base_a2v, ls, var, nm,
                                    ls == base_ls && var == base_var });
            }
        }
    } else {
        add_base("baseline");
    }

    const bool encoder_sweep = !strcmp(sweep, "encoder");
    if (encoder_sweep && !(enc_path && prompt)) {
        fprintf(stderr, "--sweep encoder needs --encoder and --prompt\n");
        return 1;
    }

    // ---- the conformance gate ---------------------------------------------
    //
    // These are the assertions that CANNOT be made hermetically in
    // tests/test-ltx2.cpp, because each of them needs a real on-manifold x0
    // (7c/latent.bin) and, for the low-t sign, a real caption. See
    // task-7f-report.md. The hermetic half -- out_rms band and
    // not-a-pass-through -- lives in test-ltx2.cpp and runs in CI; this half
    // runs against the fixtures by hand.
    //
    // (a) out_rms band. rms(v_true) = 1.52 for this latent, and the best
    //     possible predictor sits below that (it predicts a conditional mean),
    //     so the band is wide and only catches an order of magnitude.
    // (b) partial_corr floor in the middle of the schedule. partial_corr is
    //     EXACTLY 0 for v_hat = alpha * x_t, so a positive value is denoising
    //     signal that is not a copy of the input. Measured +0.59 at t = 0.50
    //     with a real caption, +0.44 with zeros, +0.30 with the text
    //     cross-attention skipped entirely, +0.05 with the modulation triples
    //     mis-assigned (task 7e).
    // (c) corr_xt at low t. THE SIGN IS THE GATE; the magnitude is reported and
    //     not asserted, because the model does not yet reach it.
    //
    //     WHAT THE PHYSICS ALLOWS -- superseding the derivation this file
    //     carried in round 1, which was wrong. That derivation computed
    //     corr(x_t, v_true) and called it a ceiling on corr(x_t, v_hat). They
    //     are different quantities: v_true carries noise no predictor can see,
    //     while v_hat is a conditional MEAN. Two limits bracket it, with
    //     s = rms(x0) = 1.1436:
    //
    //       (A) x0 ~ N(0, s^2 I).  E[v|x_t] = ([t - (1-t)s^2] / D) * x_t with
    //           D = (1-t)^2 s^2 + t^2 -- exactly PARALLEL to x_t, so
    //           corr = -1 for t < s^2/(1+s^2) = 0.5667 and +1 above.
    //       (B) x0 on a low-dimensional manifold. x_t then determines (x0, eps)
    //           and E[v|x_t] = v_true, so corr = corr(v_true, x_t) = -0.747 at
    //           t = 0.01.
    //
    //     These are TWO EXAMPLE PRIORS, not a proof. A real latent prior is
    //     neither, so [-1.00, -0.75] is INDICATIVE -- the value plausibly sits
    //     in or near it, and it is not a bound and must not become a spec. What
    //     it does establish is that round 1's -0.752 was not a ceiling: it is
    //     limit (B), the weaker of the two, so -0.9 is not excluded.
    //
    //     Measured at t=0.01 (real caption, post-7e): -0.055 baseline,
    //     -0.285 with rope=SPLIT_HALF, -0.236 with a2v=Q_SCALE_SHIFT. All are
    //     far short of [-1.00, -0.75]. The sign is asserted because it is a
    //     necessary condition that a correct model cannot fail; the shortfall
    //     is PRINTED on every run so it cannot be forgotten, rather than
    //     asserted and left permanently red.
    const double GATE_RMS_LO = 0.40, GATE_RMS_HI = 4.00;
    // Set near the midpoint between healthy and known-broken, not just above
    // broken (round-1 review, I2). Measured at t=0.50, real caption:
    // +0.598 healthy / +0.299 with attn2 skipped / +0.049 with 7e's triples
    // mis-assigned. 0.45 sits between the first two with margin on both sides.
    const double GATE_PARTIAL_MID = 0.45;
    // The low-t window. The DEFAULT --timesteps list now contains 0.01 precisely
    // so this window is populated on a default `--gate` run: it used to trigger
    // on t <= 0.02 against a default schedule whose minimum was 0.10, so the
    // longest derivation in this file gated nothing and the sign check that
    // would catch a low-t sign error never executed.
    const float GATE_LOW_T = 0.02f;
    double g_rms_lo = 1e30, g_rms_hi = 0.0;
    double g_partial_mid = -1e30;
    double g_corr_xt_low = -1e30;
    bool   g_have_mid = false, g_have_low = false, g_have_base = false;

    printf("config\tt\tseed\tpartial_corr\traw_corr\tcorr_xt\tout_rms\n");

    struct ggml_init_params ip = { 256ull * 1024 * 1024, nullptr, false };
    struct ggml_context * cx = ggml_init(ip);
    struct ggml_tensor * vin = ggml_new_tensor_4d(cx, GGML_TYPE_F32, C, W, H, F);
    struct ggml_tensor * ain = ggml_new_tensor_2d(cx, GGML_TYPE_F32, cfg->in_channels, n_audio);
    struct ggml_tensor * cvt = have_cond
        ? ggml_new_tensor_2d(cx, GGML_TYPE_F32, cfg->cross_attention_dim,
                             cfg->connector_max_sequence_length) : nullptr;
    struct ggml_tensor * cat = have_cond
        ? ggml_new_tensor_2d(cx, GGML_TYPE_F32, cfg->audio_cross_attention_dim,
                             cfg->connector_max_sequence_length) : nullptr;
    if (have_cond) {
        memcpy(cvt->data, cond_v_buf.data(), cond_v_buf.size() * sizeof(float));
        memcpy(cat->data, cond_a_buf.data(), cond_a_buf.size() * sizeof(float));
    }

    std::vector<float> ref_cond_v, ref_cond_a;   // first config's post-connector registers
    std::vector<float> eps(x0.size()), xt(x0.size()), vtrue(x0.size());
    std::vector<float> aeps((size_t) cfg->in_channels * n_audio);

    for (const run_config & rc : configs) {
        // ALL FOUR setters are checked. Two of them returned void until the
        // final review, so `--base 99,0,0,0` was accepted, printed as "the
        // baseline", and ranked -- while the model actually ran the zero value.
        if (!ltx2_set_gate_placement(m, (enum ltx2_gate_placement) rc.gate) ||
            !ltx2_set_a2v_slice_order(m, (enum ltx2_a2v_slice_order) rc.a2v) ||
            !ltx2_set_qk_norm_mode(m, (enum ltx2_qk_norm_mode) rc.qk) ||
            !ltx2_set_rope_pairing(m, (enum ltx2_rope_pairing) rc.pairing)) {
            fprintf(stderr, "a knob refused its value; aborting rather than ranking a "
                            "configuration that is not the one named\n");
            return 1;
        }

        // The encoder sweep recomputes the conditioning per configuration --
        // that IS the thing being varied there -- against the settled DiT.
        if (encoder_sweep) {
            if (!ltx2_set_encoder_layer_scalar_mode(m, (enum ltx2_encoder_layer_scalar_mode) rc.ls_mode) ||
                !ltx2_set_encoder_variant(m, rc.variant)) {
                fprintf(stderr, "an encoder knob refused its value; aborting\n");
                return 1;
            }
            struct ggml_tensor * cv = nullptr, * ca = nullptr;
            if (!ltx2_encode_prompt(m, prompt, &cv, &ca) ||
                !ltx2_run_connectors(m, cv, ca, cvt, cat)) {
                fprintf(stderr, "conditioning failed for %s\n", rc.name.c_str());
                return 1;
            }

            // POST-CONNECTOR SPREAD. Without this the encoder sweep can only say
            // "the ranking is flat" and cannot say WHY -- whether the knobs
            // genuinely do not matter, or whether the connector's 128 learned
            // registers and its parameter-free output norm absorb them before
            // the DiT ever sees the difference. test_encoder_knobs_hermetic
            // measures cond_video PRE-connector, i.e. the input to the thing
            // doing the absorbing, so it cannot settle it either.
            //
            // Reported against the FIRST configuration of the sweep, so the
            // numbers are comparable down the column.
            {
                const size_t nv = (size_t) ggml_nelements(cvt);
                const size_t na = (size_t) ggml_nelements(cat);
                std::vector<float> now_v((float *) cvt->data, (float *) cvt->data + nv);
                std::vector<float> now_a((float *) cat->data, (float *) cat->data + na);
                if (ref_cond_v.empty()) { ref_cond_v = now_v; ref_cond_a = now_a; }
                auto reldiff = [](const std::vector<float> & a, const std::vector<float> & b) {
                    double d = 0.0, r = 0.0;
                    for (size_t i = 0; i < a.size(); i++) {
                        d += (double) (a[i] - b[i]) * (a[i] - b[i]);
                        r += (double) b[i] * b[i];
                    }
                    return r > 0.0 ? sqrt(d / r) : 0.0;
                };
                double rv = 0.0;
                for (float x : now_v) { rv += (double) x * x; }
                printf("# cond %-28s post-connector: rms %.6f  rel.diff vs first config "
                       "video %.6f audio %.6f\n", rc.name.c_str(),
                       sqrt(rv / (double) nv), reldiff(now_v, ref_cond_v),
                       reldiff(now_a, ref_cond_a));
                fflush(stdout);
            }
        }

        for (float t : timesteps) {
            for (int s = 0; s < n_seeds; s++) {
                fill_gaussian(eps,  (uint64_t) (s + 1) * 1000003ull);
                fill_gaussian(aeps, (uint64_t) (s + 1) * 7919ull);
                for (size_t i = 0; i < x0.size(); i++) {
                    xt[i]    = (1.0f - t) * x0[i] + t * eps[i];
                    vtrue[i] = eps[i] - x0[i];
                }
                memcpy(vin->data, xt.data(), xt.size() * sizeof(float));
                memcpy(ain->data, aeps.data(), aeps.size() * sizeof(float));

                // --invert-t probes the one convention error that would depress every
                // configuration equally and look like a weak instrument: a model whose
                // timestep runs the other way (0 = pure noise).
                float t_told = invert_t ? 1.0f - t : t;
                if (mismatch_t) { t_told = (t_told > 0.5f) ? t_told - 0.4f : t_told + 0.4f; }
                if (!ltx2_denoise_step_full(m, vin, ain, cvt, cat, t_told)) {
                    fprintf(stderr, "denoise failed for %s at t=%g\n", rc.name.c_str(), t);
                    return 1;
                }
                std::vector<float> vhat((float *) vin->data,
                                        (float *) vin->data + ggml_nelements(vin));
                double s2 = 0.0;
                for (float v : vhat) { s2 += (double) v * v; }

                const double pc  = partial_corr(vhat, vtrue, xt);
                const double cxt = pearson(vhat, xt);
                const double orm = sqrt(s2 / (double) vhat.size());
                printf("%s\t%.2f\t%d\t%+.4f\t%+.4f\t%+.4f\t%.4f\n",
                       rc.name.c_str(), t, s, pc, pearson(vhat, vtrue), cxt, orm);
                fflush(stdout);

                // ONLY THE BASELINE ROW FEEDS THE GATE. See run_config::is_baseline.
                if (gate && rc.is_baseline) {
                    g_have_base = true;
                    if (orm < g_rms_lo) { g_rms_lo = orm; }
                    if (orm > g_rms_hi) { g_rms_hi = orm; }
                    if (t >= 0.30f && t <= 0.70f) {
                        g_have_mid = true;
                        if (pc  > g_partial_mid) { g_partial_mid = pc;  }
                    }
                    if (t <= GATE_LOW_T) {
                        g_have_low = true;
                        if (cxt > g_corr_xt_low) { g_corr_xt_low = cxt; }
                    }
                }
            }
        }
    }

    ggml_free(cx);
    ltx2_free(m);

    if (gate) {
        int bad = 0;
        auto check = [&](bool ok, const char * what, double got, const char * bound) {
            printf("GATE %-4s %-34s got %+.4f, needs %s\n", ok ? "PASS" : "FAIL", what, got, bound);
            if (!ok) { bad++; }
        };
        // A gate that measured nothing must not report a pass. Each of these
        // three was a silent SKIP before the final review; two of them could not
        // fire at all under the default flags.
        printf("GATE SCOPE the baseline configuration only (of %zu swept)\n", configs.size());
        if (!g_have_base) {
            printf("GATE FAIL %-34s no baseline row was measured\n", "gate scope");
            bad++;
        }
        check(g_rms_lo >= GATE_RMS_LO, "min out_rms over the schedule", g_rms_lo, ">= 0.40");
        check(g_rms_hi <= GATE_RMS_HI, "max out_rms over the schedule", g_rms_hi, "<= 4.00");
        if (g_have_mid) {
            check(g_partial_mid > GATE_PARTIAL_MID, "best partial_corr, 0.3 <= t <= 0.7",
                  g_partial_mid, "> 0.45");
        } else {
            printf("GATE FAIL %-34s no timestep in [0.30, 0.70]; --gate cannot be "
                   "satisfied by a schedule that omits the window it asserts on\n",
                   "best partial_corr");
            bad++;
        }
        if (g_have_low) {
            check(g_corr_xt_low < 0.0, "worst corr_xt at t <= 0.02", g_corr_xt_low, "< 0");
            // Reported, deliberately NOT asserted -- see the derivation above.
            //
            // AND NOT A SPEC. [-1.00, -0.75] is what TWO EXAMPLE PRIORS give
            // (isotropic Gaussian; exact low-dimensional manifold). It is an
            // indicative interval, not a proven bound on the real latent prior,
            // which is neither of those. Read the percentage as "how far along
            // the way to plausibly-correct", never as a target to hit or a
            // number to regress against.
            printf("GATE INFO %-34s got %+.4f; two example priors (Gaussian, "
                   "exact manifold) bracket %+.2f..%+.2f -- indicative only, NOT a bound "
                   "or a target. ~%.0f%% of the weaker example. OPEN.\n",
                   "corr_xt magnitude at t <= 0.02", g_corr_xt_low, -1.00, -0.75,
                   100.0 * (g_corr_xt_low < 0.0 ? -g_corr_xt_low / 0.75 : 0.0));
        } else {
            printf("GATE FAIL %-34s no timestep <= %.2f. The default --timesteps list "
                   "contains 0.01 for exactly this reason; an operator who narrows it "
                   "does not get to keep the gate's verdict\n",
                   "corr_xt at low t", (double) GATE_LOW_T);
            bad++;
        }
        if (bad) {
            fprintf(stderr, "%d gate(s) failed\n", bad);
            return 1;
        }
        printf("GATE all passed\n");
    }
    return 0;
}
