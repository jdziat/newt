// Expert parallel, the all-to-all at the REAL Qwen4-35B-A3B row size: ep_all_to_all_v over loopback tp_comm (the star the cluster runs) with D = 2048 F32 rows, uniform routing over N ranks.
// One layer of dispatch + combine moves T*K rows each way. Prints, per world size, the time of one dispatch and of one combine, and the bytes the hub (rank 0) handles.
// Rows: the star (every payload relayed through rank 0), and the direct exchange where every pair has a link (2 ranks, 3 ranks with the leaf<->leaf mesh link).
// This is a bench, not a test: loopback has no link latency or bandwidth limit, so it bounds the software and copy cost of the primitive, not the ring. BENCH_TOKENS (default 4096), BENCH_REPS (default 5).
#include "../src/llama-ep.h"
#include "ep_test_rig.h"

#include <algorithm>
#include <numeric>
#include <cstring>
#include <random>

int main() {
    const int D = 2048, K = 8;
    const int T = getenv("BENCH_TOKENS") ? atoi(getenv("BENCH_TOKENS")) : 4096;
    const int reps = getenv("BENCH_REPS") ? atoi(getenv("BENCH_REPS")) : 5;
    printf("D=%d K=%d T=%d tokens per rank, %d reps; row = %d F32 bytes\n", D, K, T, reps, D * 4);
    struct cfg_t { int N; bool mesh; bool relay; bool p2p = false; };
    for (cfg_t cfg : { cfg_t{ 2, false, true }, cfg_t{ 2, false, false }, cfg_t{ 3, false, true }, cfg_t{ 3, true, true }, cfg_t{ 3, true, false }, cfg_t{ 4, false, true }, cfg_t{ 4, false, false, true }, cfg_t{ 6, false, true }, cfg_t{ 6, false, false, true }, cfg_t{ 8, false, true }, cfg_t{ 8, false, false, true } }) {
        const int N = cfg.N;
        if (cfg.relay) { setenv("LLAMA_EP_A2A_RELAY", "1", 1); } else { unsetenv("LLAMA_EP_A2A_RELAY"); }
        auto comms = ep_make_comms(N, 120000, cfg.mesh, cfg.p2p);
        std::vector<double> best(N, 1e30);
        std::vector<int64_t> hub_bytes(N, 0);
        ep_run_ranks(N, 600, [&](int r) {
            std::mt19937 g(1234 + r);
            // (token, slot) pairs routed uniformly over the N owners: T*K/N rows to every destination
            std::vector<int64_t> send_bytes(N, 0);
            for (int p = 0; p < T * K; ++p) { send_bytes[g() % N] += (int64_t) D * 4; }
            std::vector<uint8_t> send((size_t) std::accumulate(send_bytes.begin(), send_bytes.end(), (int64_t) 0), 1);
            for (int rep = 0; rep < reps + 1; ++rep) {
                std::vector<uint8_t> recv; std::vector<int64_t> recv_bytes;
                const auto t0 = std::chrono::steady_clock::now();
                EP_CHECK(ep_all_to_all_v(*comms[r], send.data(), send_bytes, recv, recv_bytes));
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (rep > 0) { best[r] = std::min(best[r], ms); }   // the first round warms the connections
                if (rep == 1) { hub_bytes[r] = (int64_t) recv.size(); }
            }
        });
        double worst = 0; for (double b : best) { worst = std::max(worst, b); }
        const double leaf_mb = (double) T * K * D * 4 / 1e6;
        printf("N=%d %-9s %-6s: one all-to-all (one direction, one layer) %7.1f ms (slowest rank, best of %d); each rank sends %.1f MB (of which %.1f MB leaves it)%s\n",
               N, cfg.p2p ? "p2p mesh" : cfg.mesh ? "mesh link" : "star", cfg.relay ? "relay" : "direct", worst, reps, leaf_mb, leaf_mb * (N - 1) / N,
               cfg.relay ? ("; rank 0 relays " + std::to_string((int) (leaf_mb * (N - 1))) + " MB").c_str() : "");
    }
    return 0;
}
