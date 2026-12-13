// Dev probe (task 17): decode one ubatch of random tokens through a GLM-DSA gguf on the Vulkan backend (weights on the GPU) so that
// GGML_SCHED_DEBUG=2 shows which nodes land on the CPU at prefill batch sizes. Usage: probe-glm-prefill-splits model.gguf [n_tokens] [n_ubatch]
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 2) { return 2; }
    const int T  = argc > 2 ? atoi(argv[2]) : 128;
    const int ub = argc > 3 ? atoi(argv[3]) : T;
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    llama_model * m = llama_model_load_from_file(argv[1], mp);
    if (!m) { fprintf(stderr, "load failed\n"); return 1; }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = getenv("PROBE_NCTX") ? atoi(getenv("PROBE_NCTX")) : 1024; cp.n_batch = getenv("PROBE_NBATCH") ? atoi(getenv("PROBE_NBATCH")) : ub; cp.n_ubatch = ub; cp.n_seq_max = 1; cp.n_threads = 2; cp.n_threads_batch = 2;
    llama_context * ctx = llama_init_from_model(m, cp);
    if (!ctx) { fprintf(stderr, "ctx failed\n"); return 1; }
    const int V = 64; // the tiny fixture's vocab is >= 64
    std::mt19937 rng(1);
    std::vector<llama_token> tok(T);
    for (auto & t : tok) { t = (llama_token) (rng() % V); }
    fprintf(stderr, "=== decode %d tokens, ubatch %d\n", T, ub);
    int rc = llama_decode(ctx, llama_batch_get_one(tok.data(), T));
    fprintf(stderr, "decode rc %d\n", rc);
    llama_free(ctx);
    llama_model_free(m);
    return rc;
}
