// q4x-tok: tokenize a text file with the vocabulary of a GGUF (vocab only, no weights) and print the ids, one line, space separated.
//   q4x-tok MODEL.gguf TEXT.txt [--special 0|1]      (add_special = the way llama-perplexity / llama-perplexity call it: true; parse_special: true)
// Built against llama (default) or upstream llama.cpp (-DQ4X_UPSTREAM). Used to prove that the two engines and transformers tokenize
// the PPL text identically (the comparison of the logits of two engines is only meaningful on the same ids).
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifdef Q4X_UPSTREAM
#    include "llama.h"
#    define API(x) llama_##x
#else
#    include "llama.h"
#    define API(x) llama_##x
#endif

int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s MODEL.gguf TEXT.txt [--special 0|1]\n", argv[0]); return 3; }
    bool special = true;
    for (int i = 3; i + 1 < argc; i += 2) {
        if (std::string(argv[i]) == "--special") special = atoi(argv[i + 1]) != 0;
    }
    std::ifstream in(argv[2]);
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string text = ss.str();
#ifdef Q4X_UPSTREAM
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    auto * m = llama_model_load_from_file(argv[1], mp);
#else
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    auto * m = llama_model_load_from_file(argv[1], mp);
#endif
    if (!m) { fprintf(stderr, "cannot load %s\n", argv[1]); return 1; }
    const auto * vocab = API(model_get_vocab)(m);
    std::vector<int32_t> tok(text.size() + 16);
    const int n = API(tokenize)(vocab, text.c_str(), (int32_t) text.size(), tok.data(), (int32_t) tok.size(), special, true);
    if (n < 0) { fprintf(stderr, "tokenize failed (%d)\n", n); return 1; }
    for (int i = 0; i < n; ++i) printf("%d%c", tok[i], i + 1 < n ? ' ' : '\n');
    return 0;
}
