// dsv4-tp-logits: per-stream, per-row logits of a deepseek4 model through the real common_init_from_params path, so the SAME binary runs single-process
// (no --tp) and as rank 0 of a tensor-parallel group (--tp 3 --tp-rank 0 --tp-listen-port P --tp-shares ... with llama-tp-worker on the other ranks).
// Task 13: the layer-truncated parity gate on real weights (single process vs 3-node TP), compared by tests/deepseek4/compare_logits.py.
//   dsv4-tp-logits -m MODEL.gguf [any common flag: -ngl 99 -c N -ub U --tp ...]   with  DSV4_STREAMS=FILE  DSV4_LOGITS_OUT=FILE  [DSV4_CHUNK=N] [DSV4_N_DECODE=N]
// DSV4_STREAMS: one stream per line, whitespace separated token ids. Per stream: the memory is cleared, the first (len - n_decode) tokens are decoded in ubatches of
// DSV4_CHUNK (default: n_ubatch), every following token is one decode step; logits of EVERY row are written (float32 [rows][n_vocab], streams back to back).
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static int env_int(const char * k, int d) { const char * v = getenv(k); return v && *v ? atoi(v) : d; }

int main(int argc, char ** argv) {
    common_params params;
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMPLETION)) return 1;
    common_init();
    const char * sf = getenv("DSV4_STREAMS");
    const char * lo = getenv("DSV4_LOGITS_OUT");
    if (!sf || !lo) { fprintf(stderr, "dsv4-tp-logits: set DSV4_STREAMS and DSV4_LOGITS_OUT\n"); return 3; }
    std::vector<std::vector<int32_t>> streams;
    {
        std::ifstream in(sf);
        std::string line;
        while (std::getline(in, line)) {
            std::istringstream ss(line);
            std::vector<int32_t> s;
            long v;
            while (ss >> v) s.push_back((int32_t) v);
            if (!s.empty()) streams.push_back(std::move(s));
        }
    }
    const int n_decode = env_int("DSV4_N_DECODE", 4);
    llama_backend_init();
    auto init = common_init_from_params(params);
    llama_context * ctx = init->context();
    llama_model * model = init->model();
    if (!ctx || !model) { fprintf(stderr, "dsv4-tp-logits: model / context failed\n"); return 1; }
    const int chunk_max = (int) llama_n_ubatch(ctx);
    const int chunk = std::min(env_int("DSV4_CHUNK", chunk_max), chunk_max);
    const int64_t V = llama_vocab_n_tokens(llama_model_get_vocab(model));
    llama_memory_t mem = llama_get_memory(ctx);
    FILE * f = fopen(lo, "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", lo); return 1; }
    for (size_t si = 0; si < streams.size(); ++si) {
        const auto & tok = streams[si];
        const int n = (int) tok.size();
        if (n <= n_decode) { fprintf(stderr, "stream %zu has %d tokens <= n_decode\n", si, n); return 3; }
        llama_memory_clear(mem, true);
        int pos = 0;
        auto run = [&](int cnt) {
            std::vector<llama_token> t(tok.begin() + pos, tok.begin() + pos + cnt);
            std::vector<llama_pos> p(cnt);
            std::vector<int32_t> ns(cnt, 1);
            std::vector<llama_seq_id> sid(cnt, 0);
            std::vector<llama_seq_id *> sp(cnt);
            std::vector<int8_t> lg(cnt, 1);
            for (int i = 0; i < cnt; ++i) { p[i] = pos + i; sp[i] = &sid[i]; }
            llama_batch b = { cnt, t.data(), nullptr, p.data(), ns.data(), sp.data(), lg.data() };
            const int rc = llama_decode(ctx, b);
            if (rc != 0) { fprintf(stderr, "llama_decode failed (%d) stream %zu pos %d\n", rc, si, pos); exit(1); }
            for (int i = 0; i < cnt; ++i) fwrite(llama_get_logits_ith(ctx, i), 4, (size_t) V, f);
            pos += cnt;
        };
        while (pos < n - n_decode) run(std::min(chunk, n - n_decode - pos));
        while (pos < n) run(1);
        fprintf(stderr, "dsv4-tp-logits: stream %zu/%zu done (%d rows)\n", si + 1, streams.size(), n);
    }
    fclose(f);
    fprintf(stderr, "dsv4-tp-logits: %zu streams, vocab %lld, chunk %d, n_decode %d -> %s\n", streams.size(), (long long) V, chunk, n_decode, lo);
    return 0;
}
