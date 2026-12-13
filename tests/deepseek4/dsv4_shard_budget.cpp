// dsv4-shard-budget: per-rank byte budget of a deepseek4 GGUF under tensor parallelism, from the HEADER only (no tensor data is read).
//   dsv4-shard-budget MODEL.gguf [--shares 1,1,1] [--ranks 3] [--ctx 8192,131072] [--gtt-gib 112]
// Runs the loader's own plan (tp_plan_shard / tp_shard_nbytes) over every tensor of the file for every rank and sums the bytes per class
// (routed experts, shared expert, attention, small replicated modules, embedding, head, norms/other), then adds the memory-class budget of the KV ring
// and the compressed entries (replicated on every rank: 13760 B per token + the rings, Task 10 `dsv4_memory_budget`) at each requested context.
// Task 11.5 / Task 13 sizing tool: the number to compare with the GTT size (112 GiB on the Strix Halo nodes) of each rank.
#include "ggml.h"
#include "gguf.h"

#include "../src/llama-tp-shard.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <sstream>
#include <string>
#include <vector>

static std::vector<double> parse_list(const char * s) {
    std::vector<double> v;
    std::stringstream ss(s);
    std::string t;
    while (std::getline(ss, t, ',')) v.push_back(atof(t.c_str()));
    return v;
}

static const char * class_of(const std::string & n) {
    if (n.find("_exps.") != std::string::npos) return "routed experts";
    if (n.find("_shexp.") != std::string::npos) return "shared expert";
    if (n.rfind("token_embd", 0) == 0) return "token embedding";
    if (n.rfind("output.", 0) == 0) return "output head";
    if (n.find("attn_") != std::string::npos) return "attention";
    if (n.find("compress") != std::string::npos || n.find("idx") != std::string::npos || n.find("indexer") != std::string::npos) return "compressor / indexer (replicated)";
    return "router, norms, mHC, other";
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s MODEL.gguf [--shares 1,1,1] [--ctx 8192,131072] [--gtt-gib 112]\n", argv[0]); return 3; }
    std::vector<double> shares = { 1, 1, 1 }, ctxs = { 8192, 131072 };
    double gtt = 112;
    for (int i = 2; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--shares") shares = parse_list(argv[i + 1]);
        else if (a == "--ctx") ctxs = parse_list(argv[i + 1]);
        else if (a == "--gtt-gib") gtt = atof(argv[i + 1]);
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 3; }
    }
    ggml_context * meta = nullptr;
    gguf_init_params ip = { true, &meta };
    gguf_context * g = gguf_init_from_file(argv[1], ip);
    if (!g) { fprintf(stderr, "cannot read %s\n", argv[1]); return 1; }
    auto u32 = [&](const char * key, int64_t dflt) { const int64_t k = gguf_find_key(g, key); return k < 0 ? dflt : (int64_t) gguf_get_val_u32(g, k); };
    const int n_head = (int) u32("deepseek4.attention.head_count", 0), n_group = (int) u32("deepseek4.o_groups", 0), n_layer = (int) u32("deepseek4.block_count", 0);
    printf("%s: block_count %d, heads %d, o_groups %d, tensors %lld, shares", argv[1], n_layer, n_head, n_group, (long long) gguf_get_n_tensors(g));
    for (double s : shares) printf(" %.2f", s);
    printf("\n");
    if (n_head <= 0 || n_group <= 0) { fprintf(stderr, "not a deepseek4 GGUF (head_count / o_groups missing)\n"); return 1; }
    const int R = (int) shares.size();
    std::map<std::string, std::vector<double>> by_class;   // class -> bytes per rank
    std::vector<double> total(R, 0.0);
    double full_total = 0;
    int n_excl = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(meta); t; t = ggml_get_next_tensor(meta, t)) {
        const std::string name = t->name;
        tp_tensor_shape full;
        for (int d = 0; d < 4; ++d) full.ne[d] = t->ne[d];
        full.type = t->type;
        const size_t fb = ggml_nbytes(t);
        full_total += fb;
        auto & row = by_class[class_of(name)];
        row.resize(R + 1, 0.0);
        row[R] += fb;
        for (int r = 0; r < R; ++r) {
            const tp_shard sh = tp_plan_shard(name, full, r, shares, full.type, n_head, n_layer, n_group);
            if (sh.kind == tp_split::EXCLUDED) { if (r == 0) ++n_excl; continue; }
            const double b = (double) tp_shard_nbytes(sh, full);
            row[r] += b;
            total[r] += b;
        }
    }
    const double GiB = 1024.0 * 1024.0 * 1024.0;
    printf("full file tensors: %.2f GiB (%d tensors excluded from the trunk: mtp / DSpark stages)\n", full_total / GiB, n_excl);
    printf("%-36s %10s", "class (GiB)", "full");
    for (int r = 0; r < R; ++r) printf("  rank %d", r);
    printf("\n");
    for (const auto & kv : by_class) {
        printf("%-36s %10.2f", kv.first.c_str(), kv.second[R] / GiB);
        for (int r = 0; r < R; ++r) printf(" %7.2f", kv.second[r] / GiB);
        printf("\n");
    }
    printf("%-36s %10.2f", "TOTAL weights", full_total / GiB);
    for (int r = 0; r < R; ++r) printf(" %7.2f", total[r] / GiB);
    printf("\n");
    // KV ring + compressed entries (Task 10 dsv4_memory_budget): rings 45.891 MiB, 13760 B per context token (ratio-4 compressor 512 + indexer 128 on 21 layers, ratio-128 16 B on 20), replicated
    for (double c : ctxs) {
        const double kv = 45.891 * 1024 * 1024 + 13760.0 * c;
        printf("n_ctx %8.0f: KV ring + compressed entries %.3f GiB per rank (replicated) -> per-rank total %s", c, kv / GiB, "");
        for (int r = 0; r < R; ++r) printf(" %.2f", (total[r] + kv) / GiB);
        printf(" GiB (GTT %.0f GiB: %s)\n", gtt, [&]() { for (int r = 0; r < R; ++r) if ((total[r] + kv) / GiB > gtt * 0.9) return "OVER 90%"; return "fits with scratch headroom"; }());
    }
    ggml_free(meta);
    gguf_free(g);
    return 0;
}
