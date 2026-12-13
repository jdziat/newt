// llama-heldout-eval: the held-out loss of llama-finetune's --eval-file, measured on ONE process with the inference graph (mmap, no optimizer),
// so a file too large to train on one node (the exported 111 GB Qwen4 BF16 model) can still be scored.
//
//   llama-heldout-eval -m MODEL -f TEXT [-f TEXT2 ...] [-c 256] [--windows 12] [-t 16]
//
// Same data as the trainer: the same tokenizer walk (tokenize_corpus of finetune.cpp, copied below), windows k = 0..N-1 of n_ctx tokens at stride n_ctx,
// the label of token i is token i+1 (the last label is one past the window), the loss is the mean cross-entropy over all N*n_ctx positions.
// DIFFERENT from the trainer: the forward pass is llama_decode (the inference graph) and not the training graph, each window starts from an empty memory,
// and the log-softmax is computed here in double precision from the F32 logits. Expect agreement to a few 1e-4, not bit equality.
// Prints one line per file: "heldout FILE loss L windows N tokens T", and the per-window means.
#include "common.h"
#include "llama.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

// identical to tokenize_corpus() in finetune.cpp (the chunk boundaries decide the tokens at the seams, so the walk must be the same)
static std::vector<llama_token> tokenize_corpus(llama_context * ctx, const std::string & text) {
    std::vector<llama_token> tokens;
    const size_t total = text.size();
    if (total <= 64 * 1024) { return common_tokenize(ctx, text, true); }
    size_t pos = 0;
    bool   first = true;
    while (pos < total) {
        size_t end = text.find('\n', pos);
        end = end == std::string::npos ? total : end + 1;
        while (end < total && (end - pos) < 16 * 1024) {
            size_t next = text.find('\n', end);
            next = next == std::string::npos ? total : next + 1;
            if ((next - pos) > 32 * 1024) { break; }
            end = next;
        }
        std::vector<llama_token> chunk_tokens = common_tokenize(ctx, text.substr(pos, end - pos), /*add_special=*/first);
        tokens.insert(tokens.end(), chunk_tokens.begin(), chunk_tokens.end());
        pos = end;
        first = false;
    }
    return tokens;
}

int main(int argc, char ** argv) {
    std::string model;
    std::vector<std::string> files;
    int n_ctx = 256, windows = 12, threads = 16;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if      (a == "-m" && i + 1 < argc)        { model = argv[++i]; }
        else if (a == "-f" && i + 1 < argc)        { files.push_back(argv[++i]); }
        else if (a == "-c" && i + 1 < argc)        { n_ctx = atoi(argv[++i]); }
        else if (a == "-t" && i + 1 < argc)        { threads = atoi(argv[++i]); }
        else if (a == "--windows" && i + 1 < argc) { windows = atoi(argv[++i]); }
        else { fprintf(stderr, "usage: %s -m MODEL -f TEXT [-f TEXT2] [-c 256] [--windows 12] [-t 16]\n", argv[0]); return 2; }
    }
    if (model.empty() || files.empty() || n_ctx < 2 || windows < 1) { fprintf(stderr, "need -m and -f\n"); return 2; }

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * mdl = llama_model_load_from_file(model.c_str(), mp);
    if (!mdl) { fprintf(stderr, "cannot load %s\n", model.c_str()); return 1; }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx; cp.n_batch = n_ctx; cp.n_ubatch = n_ctx; cp.n_threads = threads; cp.n_threads_batch = threads;
    llama_context * ctx = llama_init_from_model(mdl, cp);
    if (!ctx) { fprintf(stderr, "cannot create the context\n"); return 1; }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mdl));

    int rc = 0;
    for (const std::string & path : files) {
        std::ifstream in(path, std::ios::binary);
        if (!in) { fprintf(stderr, "cannot read %s\n", path.c_str()); rc = 1; continue; }
        const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const std::vector<llama_token> tok = tokenize_corpus(ctx, text);
        const size_t need = (size_t) windows * n_ctx + n_ctx + 1;   // the trainer's requirement, kept so both refuse the same files
        if (tok.size() < need) { fprintf(stderr, "%s holds %zu tokens, %d windows of %d need %zu\n", path.c_str(), tok.size(), windows, n_ctx, need); rc = 1; continue; }
        double sum = 0.0;
        llama_batch batch = llama_batch_init(n_ctx, 0, 1);
        for (int k = 0; k < windows && rc == 0; ++k) {
            llama_memory_clear(llama_get_memory(ctx), true);
            common_batch_clear(batch);
            for (int i = 0; i < n_ctx; ++i) { common_batch_add(batch, tok[(size_t) k * n_ctx + i], i, { 0 }, true); }
            if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "decode failed on window %d of %s\n", k, path.c_str()); rc = 1; break; }
            double wsum = 0.0;
            for (int i = 0; i < n_ctx; ++i) {
                const float * lg = llama_get_logits_ith(ctx, i);
                const llama_token label = tok[(size_t) k * n_ctx + i + 1];
                double mx = lg[0];
                for (int v = 1; v < n_vocab; ++v) { if (lg[v] > mx) { mx = lg[v]; } }
                double se = 0.0;
                for (int v = 0; v < n_vocab; ++v) { se += std::exp((double) lg[v] - mx); }
                wsum += -((double) lg[label] - mx - std::log(se));
            }
            printf("window %d of %s: loss %.9g\n", k, path.c_str(), wsum / n_ctx);
            fflush(stdout);
            sum += wsum;
        }
        llama_batch_free(batch);
        if (rc == 0) { printf("heldout %s loss %.9g windows %d tokens %lld\n", path.c_str(), sum / ((double) windows * n_ctx), windows, (long long) windows * n_ctx); fflush(stdout); }
    }
    llama_free(ctx);
    llama_model_free(mdl);
    return rc;
}
