// All-reduce latency microbenchmark for the tensor-parallel communicator.
//
//   rank 0: llama-tp-latency --rank 0 --n-ranks 3 --listen-port 39600
//   rank R: llama-tp-latency --rank R --n-ranks 3 --peers HUB:39600 [--peers ...]
//
// --peers is a comma list; leaves use the first entry as the hub address (rank 0
// ignores it). --wire f16|f32 (default f32) picks the payload format; all ranks must agree (checked in the handshake).
// Prints median/p90/p99/min microseconds per all-reduce,
// measured on every rank.

#include "llama-tp.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    tp_config cfg;
    cfg.rank          = 0;
    cfg.n_ranks       = 3;
    cfg.build_hash    = "tp-latency";
    cfg.proto_version = tp_config{}.proto_version;
    size_t iters      = 10000;
    size_t count      = 4096;
    int    spin_us    = 1000;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> const char * {
            if (i + 1 >= argc) {
                fprintf(stderr, "missing value for %s\n", a.c_str());
                exit(2);
            }
            return argv[++i];
        };
        if (a == "--rank") {
            cfg.rank = atoi(next());
        } else if (a == "--n-ranks") {
            cfg.n_ranks = atoi(next());
        } else if (a == "--peers") {
            std::stringstream ss(next());
            std::string       t;
            while (std::getline(ss, t, ',')) {
                if (!t.empty()) {
                    cfg.peers.push_back(t);
                }
            }
        } else if (a == "--listen-port") {
            cfg.listen_port = (uint16_t) atoi(next());
        } else if (a == "--iters") {
            iters = (size_t) atoll(next());
        } else if (a == "--count") {
            count = (size_t) atoll(next());
        } else if (a == "--wire") {
            const std::string w = next();
            if (w != "f16" && w != "f32") {
                fprintf(stderr, "--wire must be f16 or f32\n");
                return 2;
            }
            cfg.wire_f32 = w == "f32";
        } else if (a == "--spin-us") {
            spin_us = atoi(next());
        } else {
            fprintf(stderr, "unknown arg %s\n", a.c_str());
            return 2;
        }
    }
    {
        std::string why;
        if (!tp_mesh_apply_env(cfg, &why)) { // LLAMA_TP_MESH=1 + LLAMA_TP_MESH_PEERS: the full-mesh all-reduce (Task 30)
            fprintf(stderr, "%s\n", why.c_str());
            return 2;
        }
    }
    auto comm = tp_comm::create(cfg);
    if (!comm) {
        fprintf(stderr, "tp_comm::create failed\n");
        return 1;
    }
    comm->set_spin_us(spin_us);
    comm->set_timeout_ms(30000);

    std::vector<float> data(count);
    for (size_t i = 0; i < count; i++) {
        data[i] = 0.001f * (float) ((i % 97) + cfg.rank);
    }
    // warm-up (also aligns the ranks)
    for (int i = 0; i < 200; i++) {
        if (!comm->allreduce_sum_f16(data.data(), count)) {
            fprintf(stderr, "warm-up failed: %s\n", comm->last_error().c_str());
            return 1;
        }
        for (auto & x : data) {
            x *= 0.3f;
        }
    }
    std::vector<double> us;
    us.reserve(iters);
    for (size_t it = 0; it < iters; it++) {
        auto t0 = std::chrono::steady_clock::now();
        if (!comm->allreduce_sum_f16(data.data(), count)) {
            fprintf(stderr, "all-reduce %zu failed: %s\n", it, comm->last_error().c_str());
            return 1;
        }
        auto t1 = std::chrono::steady_clock::now();
        us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        for (auto & x : data) {
            x *= 0.3f;
        }
    }
    std::sort(us.begin(), us.end());
    auto pct = [&](double p) { return us[std::min(us.size() - 1, (size_t) (p * (double) us.size()))]; };
    // one reduce of rank-dependent, non-trivial values: equal CRCs across ranks and across hub / mesh runs = bit-identical results
    for (size_t i = 0; i < count; i++) {
        data[i] = std::sin(0.37f * (float) i + (float) cfg.rank) * (cfg.rank == 0 ? 3.0f : cfg.rank == 1 ? 1.0f : 0.01f);
    }
    if (!comm->allreduce_sum_f16(data.data(), count)) { // the name is historical: this is the wire selected by --wire
        fprintf(stderr, "verify all-reduce failed: %s\n", comm->last_error().c_str());
        return 1;
    }
    const uint32_t crc = tp_crc32c(0, data.data(), data.size() * sizeof(float));
    printf("rank %d n_ranks %d count %zu (%s wire, %zu bytes, %s) iters %zu: median %.1f us  p90 %.1f us  p99 %.1f us  min %.1f us  crc %08x\n",
           cfg.rank, cfg.n_ranks, count, cfg.wire_f32 ? "F32" : "F16", count * (cfg.wire_f32 ? 4 : 2), comm->mesh() ? "mesh" : "hub", iters, pct(0.5),
           pct(0.9), pct(0.99), us.front(), crc);
    return 0;
}
