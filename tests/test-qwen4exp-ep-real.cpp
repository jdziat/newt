// W13 M1: full-weight expert-parallel training of REAL qwen4exp weights (a cut of the published BF16 model: tests/qwen4exp/real/w13_real_ck.py + w13_vocab_cut.py), CPU, N in-process ranks over
// loopback TCP. One process = one run; tests/qwen4exp/real/w13_m1_parity.py drives the matrix and compares the dumps against the HF float64 autograd reference (hf_fullweight_ref.py).
//
//   test-qwen4exp-ep-real MODEL.gguf --windows FILE --out PREFIX [--loss-only] [--world N] [--steps S] [--opt sgd|adafactor] [--lr X] [--same-window] [--interleaved] [--threads T] [--dump grad|params] [--mutant K] [--perturb SIGMA]
//
// WINDOWS FILE: one window per line, T + 1 token ids. Rank r trains on window r (--same-window: every rank on window 0, so the global batch equals the single-process batch of that window).
// Trainable set: every F32 tensor of the trunk except the QSA indexer (the cut GGUF holds F32 for exactly the tensors the trainer trains; token_embd, output and the PLE table stay BF16 and frozen).
// --dump grad : SGD, lr 1, no decay, one step; the dump is p0 - p1 = the gradient of the combined batch (what the HF reference averages over the windows), in F32.
// --dump params: the parameters after the last step.
// --loss-only : forward loss of every rank's window (one step at lr 0: the loss is read BEFORE the update, nothing moves); no dump is written, PREFIX.json carries the losses (M2 real-window gap).
// The dump is PREFIX.bin (every trainable tensor in full: expert shards of the ranks are written at their global expert offsets) and PREFIX.json (name, ne, offset, element count) with the loss of every
// step. Rank 0 writes the replicated tensors; every rank's replicated tensors were checked bit-identical by the optimizer's post-step hook (verify_params).
#include "llama.h"
#include "llama-model.h"
#include "llama-adapter.h"
#include "llama-context.h"
#include "llama-dp.h"
#include "llama-ep.h"
#include "llama-tp.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-opt.h"

#include "ep_test_rig.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

#define CHECK(cond) EP_CHECK(cond)

static int g_T = 0;
static int g_nt = 4;

static bool trainable(const ggml_tensor * t, void *) { return t->type == GGML_TYPE_F32 && !strstr(t->name, "indexer"); }

struct opt_pars { float lr; float wd; };
static ggml_opt_optimizer_params get_pars(void * ud) {
    const opt_pars * p = (const opt_pars *) ud;
    ggml_opt_optimizer_params r = ggml_opt_get_default_optimizer_params(nullptr);
    r.sgd.alpha = r.adamw.alpha = r.adafactor.alpha = p->lr;
    r.sgd.wd = r.adamw.wd = r.adafactor.wd = p->wd;
    return r;
}

static llama_context * make_ctx(llama_model * m) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = g_T; cp.n_batch = g_T; cp.n_ubatch = g_T; cp.n_seq_max = 1;
    cp.n_threads = g_nt; cp.n_threads_batch = g_nt;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.type_k = GGML_TYPE_F32; cp.type_v = GGML_TYPE_F32;
    llama_context * c = llama_init_from_model(m, cp);
    CHECK(c != nullptr);
    return c;
}

static ggml_opt_dataset_t make_dataset(const std::vector<int32_t> & w) {
    ggml_opt_dataset_t ds = ggml_opt_dataset_init(GGML_TYPE_I32, GGML_TYPE_I32, g_T, g_T, 1, 1);
    memcpy(ggml_opt_dataset_data(ds)->data, w.data(), (size_t) g_T * 4);
    memcpy(ggml_opt_dataset_labels(ds)->data, w.data() + 1, (size_t) g_T * 4);
    return ds;
}

// counter-based normal noise: the same value for the same (tensor, global element) whatever rank holds it
static uint64_t mix64(uint64_t z) { z += 0x9e3779b97f4a7c15ULL; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL; return z ^ (z >> 31); }
static double noise_at(uint64_t tensor_hash, uint64_t idx) {
    const double u1 = ((mix64(tensor_hash ^ mix64(2 * idx)) >> 11) + 1.0) / 9007199254740993.0, u2 = (mix64(tensor_hash ^ mix64(2 * idx + 1)) >> 11) / 9007199254740992.0;
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
}

struct entry { std::string name; int64_t ne[4]; int64_t n; int64_t off; bool expert; };

int main(int argc, char ** argv) {
    if (argc < 2 || !getenv("QWEN4EXP_REAL_OK") ) {
        // the tool is driven by tests/qwen4exp/real/w13_m1_parity.py, which sets QWEN4EXP_REAL_OK; a bare ctest run must not load 2.5 GB
        printf("SKIP (QWEN4EXP_REAL_OK: this is driven by tests/qwen4exp/real/w13_m1_parity.py)\n");
        return 0;
    }
    std::string model = argv[1], wfile, out, opt = "sgd", dump = "grad";
    int world = 1, steps = 1;
    float lr = 1.0f;
    bool same = false, inter = false, loss_only = false;
    int mutant = 0;
    double perturb = 0.0;   // multiply every trainable weight by (1 + perturb * N(0,1)): the sensitivity probe, a different valid rounding of the same network (see tests/qwen4exp/real/w13_m1_parity.py)   // the five breakages of ep_mutant (tests/test-qwen4exp-ep-train.cpp): a RED control, the run must then disagree with the reference
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto nx = [&]() { CHECK(i + 1 < argc); return std::string(argv[++i]); };
        if (a == "--windows") wfile = nx(); else if (a == "--out") out = nx(); else if (a == "--world") world = atoi(nx().c_str());
        else if (a == "--steps") steps = atoi(nx().c_str()); else if (a == "--opt") opt = nx(); else if (a == "--lr") lr = (float) atof(nx().c_str());
        else if (a == "--loss-only") loss_only = true; else if (a == "--same-window") same = true; else if (a == "--interleaved") inter = true; else if (a == "--threads") g_nt = atoi(nx().c_str());
        else if (a == "--dump") dump = nx(); else if (a == "--mutant") mutant = atoi(nx().c_str()); else if (a == "--perturb") perturb = atof(nx().c_str()); else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 3; }
    }
    CHECK(!wfile.empty() && !out.empty() && world >= 1 && world <= 4);
    std::vector<std::vector<int32_t>> wins;
    {
        FILE * f = fopen(wfile.c_str(), "r"); CHECK(f);
        char line[1 << 16];
        while (fgets(line, sizeof line, f)) {
            std::vector<int32_t> w; char * p = line, * e;
            for (long v = strtol(p, &e, 10); e != p; v = strtol(p, &e, 10)) { w.push_back((int32_t) v); p = e; }
            if (!w.empty()) { wins.push_back(w); }
        }
        fclose(f);
    }
    CHECK(!wins.empty());
    g_T = (int) wins[0].size() - 1;
    CHECK((int) wins.size() >= (same ? 1 : world));
    const bool grad_mode = dump == "grad";
    if (grad_mode) { steps = 1; opt = "sgd"; lr = 1.0f; }
    if (loss_only) { steps = 1; opt = "sgd"; lr = 1e-30f; }   // the optimizer refuses lr 0; the loss of the step is the forward loss BEFORE the update
    const ggml_opt_optimizer_type ot = opt == "adafactor" ? GGML_OPT_OPTIMIZER_TYPE_ADAFACTOR : GGML_OPT_OPTIMIZER_TYPE_SGD;
    printf("world %d, window %d tokens, %d step(s), optimizer %s lr %g, %s, dump %s\n", world, g_T, steps, opt.c_str(), (double) lr, same ? "same window on every rank" : "one window per rank", dump.c_str());

    const bool use_ep = world > 1;
    std::vector<std::unique_ptr<tp_comm>> comms;
    if (use_ep) { comms = ep_make_comms(world, 600000); }
    struct slot { std::unique_ptr<llama_dp> dp; ep_model_config cfg; llama_model * m = nullptr; llama_context * ctx = nullptr; ggml_opt_dataset_t ds = nullptr; std::vector<double> loss; };
    std::vector<slot> S(world);
    ep_run_ranks(world, 3600, [&](int i) {
        auto & R = S[i];
        R.cfg.rank = i; R.cfg.n_ranks = world; R.cfg.interleaved = inter;
        llama_model_params mp = llama_model_default_params();
        mp.load_mode = LLAMA_LOAD_MODE_NONE; mp.n_gpu_layers = 0;
        if (use_ep) { mp.ep = &R.cfg; }
        R.m = llama_model_load_from_file(model.c_str(), mp);
        CHECK(R.m);
    });
    if (use_ep) {
        for (int i = 0; i < world; ++i) {
            S[i].dp = std::make_unique<llama_dp>();
            S[i].dp->cfg.rank = i; S[i].dp->cfg.world = world;
            S[i].dp->comm = std::move(comms[i]);
            char why[256];
            CHECK(llama_ep_attach(S[i].m, S[i].dp.get(), EP_MODE_A2A, 0, why, sizeof why));
            S[i].m->ep->mutant = mutant;
        }
    }
    const int64_t E = S[0].m->hparams.n_expert;
    // the index of the dump: every trainable tensor in full (an expert stack has its global expert count)
    std::vector<entry> idx;
    std::map<std::string, ggml_tensor *> tmap0;
    {
        std::vector<std::pair<std::string, ggml_tensor *>> tl;
        for (auto & kv : llama_internal_get_tensor_map(S[0].m)) { if (trainable(kv.second, nullptr)) { tl.push_back(kv); } }
        std::sort(tl.begin(), tl.end(), [](auto & a, auto & b) { return a.first < b.first; });
        int64_t off = 0;
        for (auto & kv : tl) {
            entry e{}; e.name = kv.first; e.expert = e.name.find("_exps.weight") != std::string::npos;
            for (int d = 0; d < 4; ++d) { e.ne[d] = kv.second->ne[d]; }
            if (e.expert) { e.ne[2] = E; }
            e.n = e.ne[0] * e.ne[1] * e.ne[2] * e.ne[3]; e.off = off; off += e.n * 4;
            idx.push_back(e);
        }
    }
    std::map<std::string, size_t> pos; for (size_t k = 0; k < idx.size(); ++k) { pos[idx[k].name] = k; }
    const std::string binp = out + ".bin";
    int fd = loss_only ? -1 : open(binp.c_str(), O_CREAT | O_RDWR | O_TRUNC, 0644);
    CHECK(loss_only || fd >= 0);
    CHECK(loss_only || ftruncate(fd, idx.back().off + idx.back().n * 4) == 0);
    auto put = [&](const entry & e, int64_t first_elem, const float * v, int64_t n) {
        int64_t done = 0;
        while (done < n * 4) { const ssize_t w = pwrite(fd, (const char *) v + done, (size_t) (n * 4 - done), e.off + first_elem * 4 + done); CHECK(w > 0); done += w; }
    };

    std::mutex mu;
    static opt_pars pars; pars = { lr, 0.0f };
    std::vector<int> ok(world, 1);
    ep_run_ranks(world, 7200, [&](int i) {
        auto & R = S[i];
        R.ctx = make_ctx(R.m);
        llama_opt_params op{};
        op.n_ctx_train = g_T; op.param_filter = trainable; op.get_opt_pars = get_pars; op.get_opt_pars_ud = &pars; op.optimizer_type = ot;
        op.gradient_checkpointing = false; op.max_grad_norm = 0.0f;
        llama_opt_init(R.ctx, R.m, op);
        if (use_ep) { llama_opt_set_ep(R.ctx, true); }
        std::vector<ggml_tensor *> tr((size_t) llama_opt_trainables(R.ctx, nullptr, 0));
        llama_opt_trainables(R.ctx, tr.data(), (int) tr.size());
        if (perturb > 0) {
            const ep_layout lay{ E, world, i, inter };
            for (ggml_tensor * t : tr) {
                const bool ex = strstr(t->name, "_exps.weight") != nullptr;
                const uint64_t h = std::hash<std::string>()(t->name);
                std::vector<float> v((size_t) ggml_nelements(t)); ggml_backend_tensor_get(t, v.data(), 0, v.size() * 4);
                const int64_t per = ex ? (int64_t) v.size() / lay.n_local() : (int64_t) v.size();
                for (size_t k = 0; k < v.size(); ++k) {
                    const int64_t g = ex ? lay.global(i, (int64_t) k / per) * per + (int64_t) k % per : (int64_t) k;
                    v[k] = (float) ((double) v[k] * (1.0 + perturb * noise_at(h, (uint64_t) g)));
                }
                ggml_backend_tensor_set(t, v.data(), 0, v.size() * 4);
            }
        }
        // p0: rank 0 keeps every trainable (the replicated ones are bit-identical on every rank), the other ranks only their expert shards
        std::map<std::string, std::vector<float>> p0;
        if (grad_mode) {
            for (ggml_tensor * t : tr) {
                const bool ex = strstr(t->name, "_exps.weight") != nullptr;
                if (i != 0 && !ex) { continue; }
                std::vector<float> v((size_t) ggml_nelements(t)); ggml_backend_tensor_get(t, v.data(), 0, v.size() * 4); p0[t->name] = std::move(v);
            }
        }
        R.ds = make_dataset(wins[same ? 0 : i]);
        for (int s = 0; s < steps; ++s) {
            ggml_opt_result_t rt = ggml_opt_result_init(), re = ggml_opt_result_init();
            llama_opt_epoch(R.ctx, R.ds, rt, re, 1, nullptr, nullptr);
            if (ggml_opt_last_compute_status(llama_opt_get_context(R.ctx)) != GGML_STATUS_SUCCESS) { ok[i] = 0; }
            double l = 0, u; ggml_opt_result_loss(rt, &l, &u); R.loss.push_back(l);
            ggml_opt_result_free(rt); ggml_opt_result_free(re);
            if (!ok[i]) { return; }
        }
        const ep_layout lay{ E, world, i, inter };
        for (ggml_tensor * t : tr) {
            if (loss_only) { break; }   // --loss-only reports the per-rank losses and nothing else: no tensor dump, no replicated-tensor check (the M1 modes keep both)
            const bool ex = strstr(t->name, "_exps.weight") != nullptr;
            if (i != 0 && !ex) { continue; }
            std::vector<float> v((size_t) ggml_nelements(t)); ggml_backend_tensor_get(t, v.data(), 0, v.size() * 4);
            if (grad_mode) { const auto & q = p0.at(t->name); for (size_t k = 0; k < v.size(); ++k) { v[k] = q[k] - v[k]; } }
            const entry & e = idx[pos.at(t->name)];
            std::lock_guard<std::mutex> g(mu);
            if (!ex) { put(e, 0, v.data(), (int64_t) v.size()); continue; }
            const int64_t per = e.n / E, nl = lay.n_local();
            CHECK((int64_t) v.size() == per * nl);
            for (int64_t k = 0; k < nl; ++k) { put(e, lay.global(i, k) * per, v.data() + k * per, per); }
        }
    });
    for (int i = 0; i < world; ++i) { CHECK(ok[i]); }
    if (fd >= 0) { close(fd); }
    FILE * jf = fopen((out + ".json").c_str(), "w"); CHECK(jf);
    fprintf(jf, "{\"world\": %d, \"steps\": %d, \"opt\": \"%s\", \"lr\": %g, \"dump\": \"%s\", \"same_window\": %s, \"loss\": [", world, steps, opt.c_str(), (double) lr, dump.c_str(), same ? "true" : "false");
    for (int i = 0; i < world; ++i) { fprintf(jf, "%s[", i ? "," : ""); for (size_t s = 0; s < S[i].loss.size(); ++s) { fprintf(jf, "%s%.10g", s ? "," : "", S[i].loss[s]); } fprintf(jf, "]"); }
    fprintf(jf, "], \"tensors\": [");
    for (size_t k = 0; k < idx.size(); ++k) {
        fprintf(jf, "%s{\"name\": \"%s\", \"ne\": [%lld, %lld, %lld, %lld], \"off\": %lld, \"n\": %lld}", k ? ",\n" : "", idx[k].name.c_str(), (long long) idx[k].ne[0], (long long) idx[k].ne[1], (long long) idx[k].ne[2], (long long) idx[k].ne[3], (long long) idx[k].off, (long long) idx[k].n);
    }
    fprintf(jf, "]}\n"); fclose(jf);
    double lm = 0; for (int i = 0; i < world; ++i) { lm += S[i].loss.back(); }
    printf("done: %zu tensors dumped to %s, mean last-step loss %.8f\n", idx.size(), binp.c_str(), lm / world);
    for (auto & r : S) { if (r.ctx) { llama_opt_cleanup(r.ctx); llama_free(r.ctx); } if (r.ds) { ggml_opt_dataset_free(r.ds); } }
    for (auto & r : S) { if (r.m) { llama_model_free(r.m); } }
    return 0;
}
