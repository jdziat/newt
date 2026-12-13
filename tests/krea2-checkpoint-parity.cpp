// Diagnostic, not a model-free unit test. See --help for artifact contracts.
#include "llama-dit.h"
#include "llama-lora.h"
#include "../src/llama-dit-internal.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-opt.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

static void require(bool ok, const std::string & why) {
    if (!ok) throw std::runtime_error(why);
}

static void usage() {
    puts("Usage: krea2-checkpoint-parity BASE LORA TAPS ROWS LAT_W LAT_H T SCALE [XT|-] [PAD_ROWS] [OUT_PREFIX] [auto|cpu] [gradcheck]\n"
         "BASE: preferably the same Q8 base dequantized to F16. One model is held at a time.\n"
         "LORA: saved Llama GGUF, exact *.weight.lora_a/b names, F32 pairs, rank/alpha metadata.\n"
         "TAPS: preprocessing text/N.taps, raw native-endian F32 [rows][12][2560], no header.\n"
         "ROWS: integer from matching text/N.rows. PAD_ROWS defaults to ROWS, suffix masking only.\n"
         "LAT_W/H: latent pixels, i.e. image width/height divided by 8; must be even.\n"
         "T: sigma in [0,1]. SCALE: nonzero adapter strength, applied identically in both paths.\n"
         "XT: optional raw F32 noisy latent [channel][height][width].\n"
         "    Prefix x0:PATH reads a clean latent cache and constructs (1-t)*x0+t*fixed_noise.\n"
         "    '-' or omission uses fixed Gaussian noise as xt; seed42, identical on repeated runs.\n"
         "OUT_PREFIX: optional raw F32 .live.fused/.merged.fused and .live.velocity/.merged.velocity dumps.\n"
         "    Velocity dumps use channel-first patch rows [patch][channel*4+dy*2+dx].\n"
         "Backend defaults to cpu; auto explicitly allows device selection.\n"
         "Reports live training-forward graph versus serialized merge + inference forward, same inputs.\n"
         "First runs production inference with the SAME live A/B weights, isolating graph/layout\n"
         "differences from merge precision. Dumps this control as .unmerged.fused/.unmerged.velocity.\n"
         "In x0 mode also reports fixed-flow-target MSE (target=noise-x0) for all three paths.\n"
         "No optimizer step or backward runs. No generated images or automatic quality verdict.\n"
         "F16 merge rounds weights and separate matmuls round differently: expect nonzero error.\n"
         "Q8 merge additionally requantizes; do not interpret its error as a serialization bug.\n"
         "Compare Q8-live and F16-live dumps separately before attributing F16 merge differences.\n"
         "Exit 0 means successful finite measurements, not that numerical parity passed a threshold.");
    puts("Optional gradcheck requires x0:PATH and LLAMA_GRAD_TYPE=f32. No merge or optimizer update.\n"
         "Checks ggml mean-MSE reduction and selected live gradients against central differences\n"
         "Runs only microbatch 1/2, verifies loss=MSE/2, and rescales gradients by 2.\n"
         "through unmerged production inference at h=0.01 and h=0.005. Uses max-|gradient|\n"
         "coordinate per declared tensor, and prints every measurement. Requires full-scope LoRA.\n"
         "Finite-difference agreement: abs error <= 1e-5 + 0.05*max(abs(analytic),abs(numeric)).\n"
         "Exit 3 means cancellation/step-size instability (inconclusive), 1 means mismatch/error.\n"
         "Gradcheck exit 0 validates only these coordinates/input/precision, not all gradients.");
}

static std::vector<float> read_f32(const std::string & path, size_t count) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    require(f.good(), "cannot open " + path);
    require(f.tellg() == (std::streamoff)(count * sizeof(float)), "wrong byte count: " + path);
    f.seekg(0);
    std::vector<float> data(count);
    f.read(reinterpret_cast<char *>(data.data()), count * sizeof(float));
    require(f.good(), "short read: " + path);
    for (float v : data) require(std::isfinite(v), "nonfinite input: " + path);
    return data;
}

static void fixed_noise(std::vector<float> & data) {
    uint64_t state = 42;
    auto uniform = [&]() {
        uint64_t z = (state += UINT64_C(0x9e3779b97f4a7c15));
        z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
        z ^= z >> 31;
        return ((z >> 11) + 0.5) / 9007199254740992.0;
    };
    for (float & v : data) {
        const double u = uniform(), phase = uniform();
        v = (float)(sqrt(-2.0*log(u))*cos(6.283185307179586*phase));
    }
}

static void dump(const std::string & path, const std::vector<float> & data) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char *>(data.data()), data.size() * sizeof(float));
    require(f.good(), "cannot write " + path);
}

static void compare(const char * name, const std::vector<float> & live, const std::vector<float> & merged) {
    require(live.size() == merged.size() && !live.empty(), "comparison shape mismatch");
    double a2 = 0, b2 = 0, d2 = 0, max_abs = 0;
    for (size_t i = 0; i < live.size(); ++i) {
        require(std::isfinite(live[i]) && std::isfinite(merged[i]), "nonfinite output");
        const double a = live[i], b = merged[i], d = a - b;
        a2 += a*a; b2 += b*b; d2 += d*d; max_abs = std::max(max_abs, std::abs(d));
    }
    printf("PARITY %s elements=%zu live_rms=%.9g merged_rms=%.9g error_rms=%.9g rel_l2=%.9g max_abs=%.9g\n",
           name, live.size(), sqrt(a2/live.size()), sqrt(b2/live.size()), sqrt(d2/live.size()),
           sqrt(d2/std::max(a2, 1e-30)), max_abs);
}

static double host_mse(const std::vector<float> & velocity, const std::vector<float> & target) {
    require(velocity.size() == target.size() && !target.empty(), "target shape mismatch");
    double sum = 0;
    for (size_t i = 0; i < target.size(); ++i) {
        require(std::isfinite(velocity[i]) && std::isfinite(target[i]), "nonfinite target loss input");
        const double d = (double)velocity[i] - target[i];
        sum += d*d;
    }
    return sum/target.size();
}

static void target_loss(const char * name, const std::vector<float> & velocity,
                        const std::vector<float> & target) {
    printf("FLOW_TARGET %s elements=%zu mse=%.12g\n", name, target.size(), host_mse(velocity, target));
}

static std::vector<float> tensor_data(ggml_tensor * t) {
    std::vector<float> data((size_t)ggml_nelements(t));
    require(t->type == GGML_TYPE_F32, "expected F32 graph output");
    ggml_backend_tensor_get(t, data.data(), 0, data.size()*sizeof(float));
    return data;
}

// Streaming one pair tensor at a time avoids a second in-memory adapter copy.
static int install_checkpoint(llama_dit_ctx * dit, const char * path, float scale) {
    ggml_context * meta = nullptr;
    gguf_init_params ip = { true, &meta };
    gguf_context * file = gguf_init_from_file(path, ip);
    require(file && meta, "cannot read adapter GGUF");
    const int64_t rk = gguf_find_key(file, "lora.rank"), ak = gguf_find_key(file, "lora.alpha");
    require(rk >= 0 && ak >= 0 && gguf_get_kv_type(file, rk) == GGUF_TYPE_INT32 &&
            gguf_get_kv_type(file, ak) == GGUF_TYPE_FLOAT32, "rank/alpha metadata missing or wrong type");
    const int rank = gguf_get_val_i32(file, rk);
    const float alpha = gguf_get_val_f32(file, ak);
    require(rank > 0 && std::isfinite(alpha) && alpha > 0, "invalid rank/alpha");
    const int count = (int)gguf_get_n_tensors(file);
    bool full = false;
    for (int i = 0; i < count; ++i) {
        const std::string name = gguf_get_tensor_name(file, i);
        if (name.find("txtfusion.") == 0 || name.find("tmlp.") == 0 ||
            name.find("txtmlp.") == 0 || name.find("tproj.") == 0) full = true;
    }
    const int pairs = llama_dit_krea2_lora_create(dit, rank, alpha * scale,
                                                     full ? "full" : "official", 0);
    require(pairs > 0 && pairs * 2 == count, "checkpoint target set differs from selected scope");
    std::vector<ggml_tensor *> params(count);
    require(llama_dit_krea2_lora_params(dit, params.data(), count) == count, "cannot enumerate live pairs");
    FILE * fp = fopen(path, "rb");
    require(fp != nullptr, "cannot reopen adapter");
    size_t nonzero_b = 0;
    for (ggml_tensor * dst : params) {
        const char * name = ggml_get_name(dst);
        const int64_t idx = gguf_find_tensor(file, name);
        ggml_tensor * src = ggml_get_tensor(meta, name);
        require(idx >= 0 && src && src->type == GGML_TYPE_F32 && ggml_are_same_shape(src, dst),
                std::string("missing/incompatible exact adapter tensor: ") + name);
        std::vector<float> data((size_t)ggml_nelements(src));
        const size_t offset = gguf_get_data_offset(file) + gguf_get_tensor_offset(file, idx);
        require(fseek(fp, (long)offset, SEEK_SET) == 0 &&
                fread(data.data(), sizeof(float), data.size(), fp) == data.size(), "short adapter tensor read");
        const bool is_b = std::string(name).find(".lora_b") != std::string::npos;
        for (float v : data) {
            require(std::isfinite(v), std::string("nonfinite adapter tensor: ") + name);
            if (is_b && v != 0) ++nonzero_b;
        }
        ggml_backend_tensor_set(dst, data.data(), 0, data.size()*sizeof(float));
    }
    fclose(fp);
    gguf_free(file);
    ggml_free(meta);
    require(nonzero_b > 0, "adapter has no nonzero B values; this is not learned-checkpoint parity");
    printf("CHECKPOINT pairs=%d rank=%d alpha=%.9g scale=%.9g nonzero_b=%zu\n", pairs, rank, alpha, scale, nonzero_b);
    return pairs;
}

static void live_forward(llama_dit_ctx * dit, const std::vector<float> & taps,
                         const std::vector<float> & xt, int w, int h, int rows, float t,
                         std::vector<float> & fused, std::vector<float> & velocity) {
    ggml_init_params ip = { (size_t)256*1024*1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    require(ctx != nullptr, "training graph metadata allocation failed");
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 65536, false);
    dit_krea2_train_graph g;
    const llama_dit_params p = llama_dit_get_params(dit);
    require(dit_krea2_build_train_graph(dit, ctx, graph, w, h, rows, p.refiner_taps, &g), "training forward graph failed");
    ggml_tensor * f = ggml_graph_get_tensor(graph, "train_text_fused");
    require(f != nullptr, "training fused text output missing");
    ggml_set_output(f); // keep it alive until readback, despite subsequent DiT operations
    ggml_set_output(g.output);
    ggml_backend_t backend = dit_backend(dit);
    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    require(alloc && ggml_gallocr_alloc_graph(alloc, graph), "training forward allocation failed");
    std::vector<float> patches(xt.size());
    dit_krea2_patchify_host(xt.data(), w, h, p.in_channels, p.patch_size, patches.data());
    ggml_backend_tensor_set(g.latent, patches.data(), 0, patches.size()*sizeof(float));
    ggml_backend_tensor_set(g.text, taps.data(), 0, taps.size()*sizeof(float));
    ggml_backend_tensor_set(g.timestep, &t, 0, sizeof(float));
    require(dit_krea2_upload_train_constants(dit, &g), "training constants upload failed");
    require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "training forward compute failed");
    fused = tensor_data(f);
    velocity = tensor_data(g.output);
    ggml_gallocr_free(alloc);
    ggml_free(ctx);
}

static void inference_forward(llama_dit_ctx * dit, const std::vector<float> & taps,
                           const std::vector<float> & xt, const std::vector<float> & mask,
                           int w, int h, float t, std::vector<float> & fused, std::vector<float> & velocity) {
    const llama_dit_params p = llama_dit_get_params(dit);
    ggml_init_params ip = { (size_t)256*1024*1024 + taps.size()*sizeof(float)*2 + xt.size()*sizeof(float)*4,
                            nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    require(ctx != nullptr, "inference host allocation failed");
    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, p.refiner_taps*p.refiner_dim, mask.size());
    memcpy(input->data, taps.data(), taps.size()*sizeof(float));
    ggml_tensor * f = llama_dit_krea2_fuse_text(dit, ctx, input, mask.data());
    require(f != nullptr, "inference fuse_text failed");
    fused.assign((float *)f->data, (float *)f->data + ggml_nelements(f));
    ggml_tensor * latent = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, w, h, p.in_channels);
    ggml_tensor * ts = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    memcpy(latent->data, xt.data(), xt.size()*sizeof(float));
    ggml_set_f32(ts, t);
    ggml_tensor * out = llama_dit_forward(dit, ctx, latent, ts, f, nullptr, nullptr);
    require(out && ggml_nelements(out) == (int64_t)xt.size(), "inference output shape mismatch");
    velocity.resize(xt.size());
    dit_krea2_patchify_host((float *)out->data, w, h, p.out_channels, p.patch_size, velocity.data());
    ggml_free(ctx);
}

// Each finite-difference loss is a fresh production forward, with no autograd
// graph or optimizer reduction involved. All adapter factors remain resident;
// only the declared coordinates are perturbed, and restored before returning.
static int gradient_check(llama_dit_ctx * dit, const std::vector<float> & taps,
                          const std::vector<float> & xt, const std::vector<float> & target,
                          const std::vector<float> & mask, int w, int h, float t, int pairs) {
    const char * grad_type = getenv("LLAMA_GRAD_TYPE");
    require(grad_type && std::string(grad_type) == "f32", "gradcheck requires LLAMA_GRAD_TYPE=f32");
    require(!target.empty(), "gradcheck requires x0:PATH");
    const char * selected[] = {
        "txtfusion.layerwise_blocks.0.attn.wq.weight.lora_b",
        "txtfusion.refiner_blocks.0.attn.wq.weight.lora_b",
        "blocks.0.attn.wq.weight.lora_b",
        "blocks.27.mlp.down.weight.lora_a",
    };
    struct probe { ggml_tensor * tensor; std::vector<float> before; size_t index; double analytic; };
    std::vector<probe> probes;
    std::vector<ggml_tensor *> params(2*pairs);
    require(llama_dit_krea2_lora_params(dit, params.data(), params.size()) == (int)params.size(), "cannot enumerate parameters");
    for (const char * name : selected) {
        auto found = std::find_if(params.begin(), params.end(), [&](ggml_tensor * p) { return std::string(ggml_get_name(p)) == name; });
        require(found != params.end(), std::string("gradcheck selected factor missing: ") + name);
        ggml_set_param(*found);
        probes.push_back({*found, tensor_data(*found), 0, 0});
    }
    ggml_init_params ip = { (size_t)512*1024*1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    require(ctx, "gradcheck graph context allocation failed");
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 65536, true);
    dit_krea2_train_graph g;
    const auto p = llama_dit_get_params(dit);
    require(dit_krea2_build_train_graph(dit, ctx, graph, w, h, mask.size(), p.refiner_taps, &g), "gradcheck training graph failed");
    ggml_set_output(g.output);
    ggml_build_forward_expand(graph, g.output);
    ggml_backend_t backend = dit_backend(dit);
    ggml_backend_t cpu = nullptr;
    ggml_backend_t backends[2] = {backend, nullptr};
    int n_backends = 1;
    if (ggml_backend_dev_type(ggml_backend_get_device(backend)) != GGML_BACKEND_DEVICE_TYPE_CPU) {
        cpu = ggml_backend_cpu_init();
        require(cpu, "gradcheck CPU fallback allocation failed");
        backends[n_backends++] = cpu;
    }
    // The scheduler requires CPU last, including when all graph kernels run on CUDA.
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, n_backends, 131072, false, true);
    require(sched, "gradcheck scheduler allocation failed");
    auto op = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_MEAN_SQUARED_ERROR);
    // Use the supported OPT allocation API, but execute only microbatch 1/2.
    // With graph reuse disabled this selects gb_grad, without optimizer nodes.
    // A standalone GRAD allocation lacks gb_opt, which grad_acc() consults.
    op.build_type = GGML_OPT_BUILD_TYPE_OPT;
    op.opt_period = 2;
    op.max_grad_norm = 0;
    op.max_graph_size = ggml_graph_size(graph);
    ggml_opt_context_t opt = ggml_opt_init(op);
    require(opt, "gradcheck optimizer allocation failed");
    ggml_opt_prepare_alloc(opt, ctx, graph, g.latent, g.output);
    ggml_opt_alloc(opt, true);
    require(!ggml_opt_alloc_failed(opt), "gradcheck backward allocation failed");
    ggml_cgraph * executed = ggml_opt_allocated_graph(opt);
    require(executed, "gradcheck allocated graph missing");
    for (int i = 0; i < ggml_graph_n_nodes(executed); ++i) {
        const auto node = ggml_graph_node(executed, i);
        require(node->op != GGML_OP_OPT_STEP_ADAMW && node->op != GGML_OP_OPT_STEP_SGD,
                "gradcheck selected an optimizer update graph");
    }
    std::vector<float> patches(xt.size());
    dit_krea2_patchify_host(xt.data(), w, h, p.in_channels, p.patch_size, patches.data());
    ggml_backend_tensor_set(g.latent, patches.data(), 0, patches.size()*sizeof(float));
    ggml_backend_tensor_set(g.text, taps.data(), 0, taps.size()*sizeof(float));
    ggml_backend_tensor_set(g.timestep, &t, 0, sizeof(float));
    ggml_tensor * labels = ggml_opt_labels(opt);
    require(labels && ggml_nelements(labels) == (int64_t)target.size(), "gradcheck labels shape mismatch");
    ggml_backend_tensor_set(labels, target.data(), 0, target.size()*sizeof(float));
    require(dit_krea2_upload_train_constants(dit, &g), "gradcheck constants upload failed");
    // Without graph reuse eval clears ggml_opt's graph pointers. Capture the
    // accumulator tensor pointers now; their buffers live until opt is freed.
    std::vector<ggml_tensor *> gradients;
    for (const auto & probe : probes) {
        ggml_tensor * grad = ggml_opt_grad_acc(opt, probe.tensor);
        require(grad && grad->type == GGML_TYPE_F32, "selected F32 gradient missing");
        gradients.push_back(grad);
    }
    ggml_opt_result_t result = ggml_opt_result_init();
    ggml_opt_eval(opt, result);
    require(ggml_opt_last_compute_status(opt) == GGML_STATUS_SUCCESS, "gradcheck backward compute failed");
    const double loss = ggml_opt_result_loss_last(result);
    const auto train_velocity = tensor_data(g.output);
    const double independent = host_mse(train_velocity, target);
    printf("GRADCHECK_REDUCTION elements=%zu opt_period=2 microbatch=1 ggml_loss=%.12g host_mean_mse=%.12g\n", target.size(), loss, independent);
    require(std::isfinite(loss) && std::abs(2*loss-independent) <= 1e-6 + 1e-4*independent,
            "ggml MSE does not match full-element mean divided by opt_period");
    for (size_t iprobe = 0; iprobe < probes.size(); ++iprobe) {
        auto & probe = probes[iprobe];
        const auto values = tensor_data(gradients[iprobe]);
        require(values.size() == probe.before.size(), "selected gradient shape mismatch");
        for (size_t i = 0; i < values.size(); ++i) {
            require(std::isfinite(values[i]), "nonfinite selected gradient");
            if (std::abs(values[i]) > std::abs(values[probe.index])) probe.index = i;
        }
        probe.analytic = 2.0*values[probe.index]; // undo microbatch loss's 1/opt_period
        require(tensor_data(probe.tensor) == probe.before, "gradient graph mutated a selected parameter");
    }
    ggml_opt_result_free(result);
    ggml_opt_free(opt);
    ggml_backend_sched_free(sched);
    if (cpu) ggml_backend_free(cpu);
    ggml_free(ctx);
    std::vector<float> fused, velocity;
    inference_forward(dit, taps, xt, mask, w, h, t, fused, velocity);
    compare("gradcheck_unmerged_velocity", train_velocity, velocity);
    const double baseline = host_mse(velocity, target);
    require(std::abs(baseline-independent) <= 1e-6 + 1e-4*independent,
            "train/inference baseline differs; finite-difference comparison is confounded");
    bool mismatch = false, inconclusive = false;
    for (auto & probe : probes) {
        double numerical[2];
        bool signal = true;
        const float original = probe.before[probe.index];
        for (int j = 0; j < 2; ++j) {
            const float epsilon = j == 0 ? 0.01f : 0.005f;
            const float plus = original+epsilon, minus = original-epsilon;
            require(plus != minus, "finite-difference step rounded to zero");
            auto evaluate = [&](float value) {
                ggml_backend_tensor_set(probe.tensor, &value, probe.index*sizeof(float), sizeof(float));
                inference_forward(dit, taps, xt, mask, w, h, t, fused, velocity);
                return host_mse(velocity, target);
            };
            double lp, lm;
            try { lp = evaluate(plus); lm = evaluate(minus); }
            catch (...) { ggml_backend_tensor_set(probe.tensor, &original, probe.index*sizeof(float), sizeof(float)); throw; }
            ggml_backend_tensor_set(probe.tensor, &original, probe.index*sizeof(float), sizeof(float));
            numerical[j] = (lp-lm)/((double)plus-minus);
            signal &= std::abs(lp-lm) > 1e-9*std::max(1.0, baseline);
            printf("GRADCHECK factor=%s index=%zu value=%.9g epsilon=%.9g analytic=%.12g numeric=%.12g loss_plus=%.12g loss_minus=%.12g\n",
                   ggml_get_name(probe.tensor), probe.index, original, epsilon, probe.analytic, numerical[j], lp, lm);
        }
        auto close = [](double a, double b) { return std::abs(a-b) <= 1e-5 + 0.05*std::max(std::abs(a),std::abs(b)); };
        const bool stable = close(numerical[0], numerical[1]);
        if (!signal || !stable || std::abs(probe.analytic) < 1e-5) inconclusive = true;
        else if (!close(probe.analytic, numerical[0]) || !close(probe.analytic, numerical[1])) mismatch = true;
        require(tensor_data(probe.tensor) == probe.before, "finite difference failed to restore factor");
    }
    printf("GRADCHECK_RESULT %s (selected coordinates only; F32 gradients; no optimizer update)\n",
           mismatch ? "FAIL" : inconclusive ? "INCONCLUSIVE" : "PASS");
    return mismatch ? 1 : inconclusive ? 3 : 0;
}

int main(int argc, char ** argv) {
    if (argc == 2 && std::string(argv[1]) == "--help") { usage(); return 0; }
    if (argc < 9 || argc > 14) { usage(); return 2; }
    try {
        auto integer = [](const char * s) { size_t end; int v = std::stoi(s, &end); require(s[end] == 0, "invalid integer"); return v; };
        auto number = [](const char * s) { size_t end; float v = std::stof(s, &end); require(s[end] == 0 && std::isfinite(v), "invalid number"); return v; };
        const int rows = integer(argv[4]), w = integer(argv[5]), h = integer(argv[6]);
        const float t = number(argv[7]), scale = number(argv[8]);
        const int padded = argc > 10 ? integer(argv[10]) : rows;
        require(rows > 0 && padded >= rows && padded <= 4096 && w > 0 && h > 0 &&
                w <= 1024 && h <= 1024 && w%2 == 0 && h%2 == 0 && t >= 0 && t <= 1 && scale != 0,
                "invalid rows, latent dimensions, timestep or scale");
        const std::string backend = argc > 12 ? argv[12] : "cpu";
        require(backend == "cpu" || backend == "auto", "backend must be cpu or auto");
        const bool gradcheck = argc > 13;
        require(!gradcheck || std::string(argv[13]) == "gradcheck", "unknown diagnostic mode");
        if (gradcheck) {
            const char * gt = getenv("LLAMA_GRAD_TYPE");
            require(gt && std::string(gt) == "f32", "gradcheck requires LLAMA_GRAD_TYPE=f32");
            require(std::string(argv[9]).find("x0:") == 0, "gradcheck requires x0:PATH");
        }
        llama_dit_params p = llama_dit_default_params(LLAMA_DIT_KREA2);
        p.backend_pref = backend == "cpu" ? LLAMA_DIT_BACKEND_CPU : LLAMA_DIT_BACKEND_AUTO;
        // Validate/read the real cache before allocating model weights.
        std::vector<float> taps = read_f32(argv[3], (size_t)rows*p.refiner_taps*p.refiner_dim);
        taps.resize((size_t)padded*p.refiner_taps*p.refiner_dim, 0.0f);
        std::vector<float> xt((size_t)w*h*p.in_channels);
        std::vector<float> target;
        const std::string latent_path = argc > 9 ? argv[9] : "-";
        if (latent_path.find("x0:") == 0) {
            const std::vector<float> x0 = read_f32(latent_path.substr(3), xt.size());
            fixed_noise(xt);
            target.resize(xt.size());
            for (size_t i = 0; i < xt.size(); ++i) {
                target[i] = xt[i] - x0[i];
                xt[i] = (1-t)*x0[i] + t*xt[i];
            }
            std::vector<float> patches(target.size());
            dit_krea2_patchify_host(target.data(), w, h, p.in_channels, p.patch_size, patches.data());
            target.swap(patches);
        } else if (latent_path != "-") xt = read_f32(latent_path, xt.size());
        else fixed_noise(xt);
        std::vector<float> mask(padded, 0.0f);
        std::fill(mask.begin(), mask.begin()+rows, 1.0f);
        llama_dit_ctx * dit = llama_dit_load_with_params(argv[1], p);
        require(dit != nullptr && llama_dit_krea2_missing_tensors(dit) == 0, "base load failed or tensors missing");
        const llama_dit_params loaded = llama_dit_get_params(dit);
        require(loaded.refiner_taps == p.refiner_taps && loaded.refiner_dim == p.refiner_dim &&
                loaded.in_channels == p.in_channels && loaded.out_channels == p.in_channels && loaded.patch_size == 2,
                "base geometry differs from Krea2 artifact contract");
        printf("INPUT base=%s adapter=%s taps=%s rows=%d padded=%d latent=%dx%d t=%.9g scale=%.9g backend=%s\n",
               argv[1], argv[2], argv[3], rows, padded, w, h, t, scale, ggml_backend_name(dit_backend(dit)));
        const int pairs = install_checkpoint(dit, argv[2], scale);
        llama_dit_krea2_set_text_mask(dit, mask.data(), padded);
        if (gradcheck) {
            const int status = gradient_check(dit, taps, xt, target, mask, w, h, t, pairs);
            llama_dit_free(dit);
            return status;
        }
        std::vector<float> lf, lv, uf, uv, mf, mv;
        live_forward(dit, taps, xt, w, h, padded, t, lf, lv);
        // No weights change here. This control separates training graph layout
        // and mask handling from serialization, merge rounding and requantization.
        inference_forward(dit, taps, xt, mask, w, h, t, uf, uv);
        // Destroy graph allocations above before removing its live A/B sources.
        llama_dit_krea2_lora_free(dit);
        llama_lora_ctx * adapter = llama_lora_load(argv[2]);
        require(adapter != nullptr, "serialized adapter load failed");
        const int nt = llama_dit_get_num_tensors(dit);
        std::vector<const char *> names(nt);
        std::vector<ggml_tensor *> tensors(nt);
        llama_dit_get_all_tensors(dit, names.data(), tensors.data());
        require(llama_lora_apply(adapter, names.data(), tensors.data(), nt, scale) == pairs, "incomplete merge");
        llama_lora_free(adapter);
        inference_forward(dit, taps, xt, mask, w, h, t, mf, mv);
        llama_dit_free(dit);
        // Masked queries are not consumed by image tokens; report real rows separately.
        const size_t real = (size_t)rows*p.refiner_dim;
        compare("unmerged_fused_real_rows", std::vector<float>(lf.begin(), lf.begin()+real), std::vector<float>(uf.begin(), uf.begin()+real));
        compare("unmerged_velocity", lv, uv);
        compare("fused_real_rows", std::vector<float>(lf.begin(), lf.begin()+real), std::vector<float>(mf.begin(), mf.begin()+real));
        compare("fused_all_rows", lf, mf);
        compare("velocity", lv, mv);
        compare("merge_only_velocity", uv, mv);
        if (!target.empty()) {
            target_loss("training_graph", lv, target);
            target_loss("unmerged_inference", uv, target);
            target_loss("merged_inference", mv, target);
        }
        if (argc > 11 && std::string(argv[11]) != "-") {
            const std::string prefix = argv[11];
            dump(prefix+".live.fused", lf); dump(prefix+".merged.fused", mf);
            dump(prefix+".live.velocity", lv); dump(prefix+".merged.velocity", mv);
            dump(prefix+".unmerged.fused", uf); dump(prefix+".unmerged.velocity", uv);
            if (!target.empty()) dump(prefix+".target", target);
        }
        return 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
