// Dumps tp_plan_shard for every tensor of a tensor list and every rank (Task 12.5 step 5: the GLM shard plans must be byte-identical before and after the
// deepseek4 changes). Built against whichever tree provides src/llama-tp-shard.h: the call uses only the arguments both the main-branch signature and this
// branch's (trailing n_group, default 0) accept.
//
// usage: glm-plan-dump TENSOR_LIST N_HEAD N_MAIN_LAYERS SHARES_ID SHARES [NAME_PREFIX_FILTER_MIN_BLK]
//   TENSOR_LIST   lines "name ggml_type ne0 ne1 ne2 ne3" (gen_glm_plan_golden.py writes it from a GGUF header)
//   SHARES        comma separated, e.g. 1,1,1 or 1.1,0.8,1.1
//   MIN_BLK       optional: only tensors blk.N.* with N >= MIN_BLK (the exclusion variant)
// output lines: "SHARES_ID rank name kind dim begin count full_dim absent" or "... ERR message"
#include "llama-tp-shard.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s TENSOR_LIST N_HEAD N_MAIN_LAYERS SHARES_ID SHARES [MIN_BLK]\n", argv[0]);
        return 2;
    }
    std::ifstream in(argv[1]);
    if (!in.good()) {
        fprintf(stderr, "cannot open %s\n", argv[1]);
        return 2;
    }
    const int n_head = atoi(argv[2]), n_main = atoi(argv[3]);
    const std::string sid = argv[4];
    std::vector<double> shares;
    {
        std::stringstream ss(argv[5]);
        std::string tok;
        while (std::getline(ss, tok, ',')) shares.push_back(atof(tok.c_str()));
    }
    const int min_blk = argc > 6 ? atoi(argv[6]) : -1;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::stringstream ls(line);
        std::string name; int type; long long ne[4];
        ls >> name >> type >> ne[0] >> ne[1] >> ne[2] >> ne[3];
        if (min_blk >= 0) {
            int b = -1;
            if (sscanf(name.c_str(), "blk.%d.", &b) != 1 || b < min_blk) continue;
        }
        tp_tensor_shape full;
        for (int i = 0; i < 4; ++i) full.ne[i] = ne[i];
        full.type = (ggml_type) type;
        for (int r = 0; r < (int) shares.size(); ++r) {
            try {
                const tp_shard s = tp_plan_shard(name, full, r, shares, full.type, n_head, n_main);
                printf("%s %d %s %d %d %lld %lld %lld %d\n", sid.c_str(), r, name.c_str(), (int) s.kind, s.dim, (long long) s.begin, (long long) s.count, (long long) s.full_dim, (int) s.absent);
            } catch (const std::exception & e) {
                std::string m = e.what();
                for (auto & c : m) if (c == '\n') c = ' ';
                printf("%s %d %s ERR %s\n", sid.c_str(), r, name.c_str(), m.c_str());
            }
        }
    }
    return 0;
}
