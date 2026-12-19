// W13 M2: the expert-parallel loader reads ONLY this rank's experts (by byte range) and holds about 1/N of the routed-expert bytes; the frozen PLE table is mapped, not loaded.
//
//   QWEN4EXP_TRAIN_DIR  the tiny fixtures of tests/qwen4exp/make_fixtures.py (qwen4exp-tiny-f32.gguf, qwen4exp-tiny-q8.gguf: F32 and Q8_0 expert stacks); SKIP without it.
//   QWEN4EXP_SHARD_REAL=PATH  a real-weight cut (BF16 experts, the 41 GB PLE table sparse): the same check, plus the process RSS against the resident bytes
//   EP_SHARDLOAD_RED=1  runs the SAME checks on the whole-model loader (every rank loads everything): must FAIL (this is the RED half)
//   EP_SHARDLOAD_NOMAP=1 shard loader with the PLE table READ instead of mapped (map_ple = false): must FAIL check (e)
//
// Per rank, for N = 2, 3, 4 (contiguous and interleaved):
//   (a) the expert tensors of the rank hold count(rank) of E experts: bytes == count/E of the full tensor, summed over the tensors
//   (b) resident bytes (tensor bytes in buffers) == dense (replicated) bytes + the rank's expert bytes: nothing else is held
//   (c) bytes read from the file == resident bytes (+ at most 1 % slack for headers): a rank never reads another rank's experts, not even to throw them away
//   (d) the ranks' expert bytes sum to the full tensors' bytes
//   (e) the frozen PLE table is a file mapping (mapped bytes == its size), not resident
#include "llama.h"
#include "llama-model.h"
#include "llama-ep.h"

#include "ggml.h"
#include "ggml-backend.h"

#include "ep_test_rig.h"

#include <cstring>
#include <fstream>
#include <map>
#include <vector>
#include <string>

#define CHECK(cond) EP_CHECK(cond)

static bool is_exps(const std::string & n) { return n.find("_exps.weight") != std::string::npos; }

static size_t rss_bytes() {
    std::ifstream f("/proc/self/statm");
    size_t a = 0, b = 0;
    f >> a >> b;
    return b * (size_t) sysconf(_SC_PAGESIZE);
}

struct sums { size_t exps = 0, dense = 0; };
static sums tally(const llama_model * m) {
    sums s;
    for (auto & kv : llama_internal_get_tensor_map(m)) {
        (is_exps(kv.first) ? s.exps : s.dense) += ggml_nbytes(kv.second);
    }
    return s;
}

static bool check_world(const std::string & path, int n, bool interleaved, bool whole, bool real) {
    printf("%s: %d ranks, %s layout, %s loader\n", path.substr(path.rfind('/') + 1).c_str(), n, interleaved ? "interleaved" : "contiguous", whole ? "WHOLE-MODEL" : "EP shard");
    const size_t rss0 = rss_bytes();
    size_t exps_sum = 0, full_exps = 0;
    bool ok = true;
    for (int i = 0; i < n; ++i) {   // one rank at a time, freed before the next: three ranks of the real model would not fit this box together
        ep_model_config cfg;
        cfg.rank = i; cfg.n_ranks = n; cfg.interleaved = interleaved;
        cfg.map_ple = !(getenv("EP_SHARDLOAD_NOMAP") && *getenv("EP_SHARDLOAD_NOMAP") == '1');
        llama_model_params mp = llama_model_default_params();
        mp.load_mode = LLAMA_LOAD_MODE_NONE; mp.n_gpu_layers = 0;
        if (!whole) { mp.ep = &cfg; }
        llama_model * m = llama_model_load_from_file(path.c_str(), mp);
        CHECK(m != nullptr);
        const int64_t E = m->hparams.n_expert;
        const ep_layout lay{ E, n, i, interleaved };
        const sums s = tally(m);
        const auto & st = m->shard_load;
        const size_t rss = rss_bytes();
        size_t want = 0, full = 0, ple = 0;
        for (auto & kv : llama_internal_get_tensor_map(m)) {
            if (kv.first == "per_layer_token_embd.weight") { ple = ggml_nbytes(kv.second); }
            if (!is_exps(kv.first)) { continue; }
            const size_t per = ggml_nbytes(kv.second) / (size_t) kv.second->ne[2];
            full += per * (size_t) E;
            want += per * (size_t) lay.count(i);
        }
        full_exps = full;
        const double frac = full ? (double) s.exps / (double) full : 0.0;
        printf("  rank %d: expert bytes %zu of %zu (%.4f of full, 1/N = %.4f), dense %zu, resident %zu, mapped %zu, file read %zu%s\n", i, s.exps, full, frac, 1.0 / n, s.dense, (size_t) st.resident_bytes, (size_t) st.mapped_bytes, (size_t) st.file_bytes_read, "");
        if (real) { printf("    process RSS %.2f GB (resident bytes %.2f GB + the runtime; %.2f GB of RSS before the load)\n", rss / 1e9, st.resident_bytes / 1e9, rss0 / 1e9); }
        if (s.exps != want) { printf("  FAIL (a): the rank holds %zu expert bytes, its experts are %zu\n", s.exps, want); ok = false; }
        const size_t held = (size_t) st.resident_bytes + (size_t) st.mapped_bytes;
        if (held != s.exps + s.dense) { printf("  FAIL (b): resident + mapped %zu != tensor bytes %zu\n", held, s.exps + s.dense); ok = false; }
        if (st.file_bytes_read < st.resident_bytes || st.file_bytes_read > (size_t) ((double) st.resident_bytes * 1.01) + 65536) {
            printf("  FAIL (c): read %zu bytes from the file for %zu resident bytes\n", (size_t) st.file_bytes_read, (size_t) st.resident_bytes); ok = false;
        }
        if (!whole && ple != (size_t) st.mapped_bytes) { printf("  FAIL (e): the PLE table is %zu bytes, %zu of them mapped\n", ple, (size_t) st.mapped_bytes); ok = false; }
        exps_sum += s.exps;
        llama_model_free(m);
    }
    if (whole) { if (exps_sum != full_exps * (size_t) n) { ok = false; } }
    else if (exps_sum != full_exps) { printf("  FAIL (d): the ranks' expert bytes sum to %zu, the full tensors are %zu\n", exps_sum, full_exps); ok = false; }
    printf("  %s\n", ok ? "PASS" : "FAILED");
    return ok;
}

int main() {
    const char * dir = getenv("QWEN4EXP_TRAIN_DIR");
    const char * real = getenv("QWEN4EXP_SHARD_REAL");
    if (!dir && !real) { printf("SKIP (QWEN4EXP_TRAIN_DIR)\n"); return 0; }
    const bool red = getenv("EP_SHARDLOAD_RED") && *getenv("EP_SHARDLOAD_RED") == '1';
    bool all = true;
    if (dir) {
        for (const char * f : { "qwen4exp-tiny-f32.gguf", "qwen4exp-tiny-q8.gguf" }) {
            const std::string p = std::string(dir) + "/" + f;
            for (int n : { 2, 3, 4 }) { all &= check_world(p, n, false, red, false); all &= check_world(p, n, true, red, false); }
        }
    }
    if (real) { all &= check_world(real, getenv("QWEN4EXP_SHARD_WORLD") ? atoi(getenv("QWEN4EXP_SHARD_WORLD")) : 3, false, red, true); }
    printf(all ? "PASS\n" : "FAILED\n");
    return all ? 0 : 1;
}
