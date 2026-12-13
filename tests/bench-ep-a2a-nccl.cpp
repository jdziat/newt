// W13 M6 rented-lane program: the EP all-to-all over NCCL (ncclSend / ncclRecv in one group, DEVICE buffers, one GPU per rank) against the same exchange over the TCP point-to-point mesh on
// host memory, at the real Qwen4-35B-A3B row size (D = 2048 F32 rows, K = 8, uniform routing). One process, one thread per rank, rank r on device r.
//
//   bench-ep-a2a-nccl [--worlds 2,4,8] [--tokens 1024] [--reps 20] [--out FILE]
//
// Per world size it (1) checks the NCCL exchange byte for byte against the single-process permutation (variable splits incl. empty ones, then the uniform bench block), (2) times the NCCL
// exchange (best and median of --reps, slowest rank) and the TCP p2p-mesh exchange on the same host, (3) prints one TSV line per measurement:
//   A2A <provider> <N> <bytes_leaving_one_rank> <best_ms> <median_ms> <GB_per_s_per_rank>
// Exit 0 only when every parity check passed. Built only with -DLLAMA_NCCL=ON (a stub that prints SKIP otherwise). Nothing here is claimed measured until a session ran it.
#include "llama-collective.h"
#include "llama-collective-nccl.h"
#include "llama-ep.h"
#include "llama-tp.h"
#include "ep_test_rig.h"

#include <algorithm>
#include <cstring>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>

#ifndef LLAMA_HAVE_NCCL
int main() { printf("SKIP (built without LLAMA_NCCL)\n"); return 0; }
#else
#include <cuda_runtime.h>

#define CU(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); _exit(3); } } while (0)

static std::vector<int> parse_list(const std::string & s) { std::vector<int> v; std::stringstream ss(s); std::string t; while (std::getline(ss, t, ',')) { if (!t.empty()) v.push_back(atoi(t.c_str())); } return v; }
static unsigned char byte_of(int s, int d, int round, int64_t i) { return (unsigned char) (s * 31 + d * 17 + round * 5 + i * 3 + (i >> 8)); }
static int64_t cnt_of(int s, int d, int round) {
    uint32_t x = (uint32_t) (s * 7919 + d * 104729 + round * 1299709 + 13); x ^= x >> 13; x *= 0x5bd1e995u; x ^= x >> 15;
    int64_t n = (int64_t) (x % 4001);
    if ((s + d + round) % 4 == 0) { n = 0; }
    return n;
}

int main(int argc, char ** argv) {
    std::vector<int> worlds = { 2, 4, 8 };
    int T = 1024, reps = 20;
    std::string out;
    for (int i = 1; i + 1 < argc; ++i) {
        if (!strcmp(argv[i], "--worlds")) { worlds = parse_list(argv[i + 1]); }
        else if (!strcmp(argv[i], "--tokens")) { T = atoi(argv[i + 1]); }
        else if (!strcmp(argv[i], "--reps")) { reps = atoi(argv[i + 1]); }
        else if (!strcmp(argv[i], "--out")) { out = argv[i + 1]; }
    }
    int ndev = 0;
    CU(cudaGetDeviceCount(&ndev));
    const int D = 2048, K = 8;
    FILE * of = out.empty() ? nullptr : fopen(out.c_str(), "w");
    std::mutex pm;
    auto emit = [&](const std::string & line) { std::lock_guard<std::mutex> l(pm); printf("%s\n", line.c_str()); fflush(stdout); if (of) { fprintf(of, "%s\n", line.c_str()); fflush(of); } };
    int failures = 0;
    for (int N : worlds) {
        if (N > ndev) { printf("world %d needs %d devices, %d present: skipped\n", N, N, ndev); continue; }
        // ---- NCCL ----
        {
            uint16_t port = 0; int hub = tp_listen(0, &port);
            std::vector<double> best(N, 1e30), med(N, 0);
            std::vector<int> bad(N, 0);
            const int64_t per_dest = (int64_t) T * K * D * 4 / N;   // uniform: bytes to every destination
            ep_run_ranks(N, 900, [&](int r) {
                CU(cudaSetDevice(r));
                tp_config tc; tc.rank = r; tc.n_ranks = N; tc.wire_f32 = true; tc.build_hash = "ep-a2a-nccl"; tc.connect_timeout_ms = 30000;
                if (r == 0) { tc.listen_fd = hub; } else { tc.peers = { "127.0.0.1:" + std::to_string(port) }; }
                auto star = tp_comm::create(tc);
                EP_CHECK(star);
                coll_config cc; cc.rank = r; cc.world = N; cc.topology = coll_topology::nccl; cc.cuda_device = r; cc.op_timeout_ms = 120000; cc.connect_timeout_ms = 60000;
                std::string why;
                auto g = collective_create(star.get(), cc, &why);
                if (!g) { fprintf(stderr, "rank %d: no NCCL group: %s\n", r, why.c_str()); bad[r]++; return; }
                // (1) parity: variable splits
                for (int round = 0; round < 4; ++round) {
                    std::vector<int64_t> sb(N), rb(N);
                    int64_t ts = 0, tr = 0;
                    for (int k = 0; k < N; ++k) { sb[k] = cnt_of(r, k, round); rb[k] = cnt_of(k, r, round); ts += sb[k]; tr += rb[k]; }
                    std::vector<unsigned char> h(ts + 1), back(tr + 1, 0);
                    size_t w = 0; for (int d = 0; d < N; ++d) for (int64_t i = 0; i < sb[d]; ++i) { h[w++] = byte_of(r, d, round, i); }
                    void * ds = nullptr; void * dr = nullptr;
                    CU(cudaMalloc(&ds, ts + 1)); CU(cudaMalloc(&dr, tr + 1));
                    CU(cudaMemcpy(ds, h.data(), ts, cudaMemcpyHostToDevice)); CU(cudaMemset(dr, 0xEE, tr + 1));
                    std::vector<int64_t> rb2, M;
                    if (!ep_all_to_all_v_group(*star, *g, ds, sb, dr, (size_t) tr, rb2, &M)) { fprintf(stderr, "rank %d round %d: exchange failed: %s\n", r, round, g->last_error().c_str()); bad[r]++; }
                    CU(cudaMemcpy(back.data(), dr, tr + 1, cudaMemcpyDeviceToHost));
                    size_t o = 0; for (int s = 0; s < N; ++s) for (int64_t i = 0; i < rb[s]; ++i) { if (back[o++] != byte_of(s, r, round, i)) { bad[r]++; break; } }
                    if (back[tr] != 0xEE) { bad[r]++; }
                    if (rb2 != rb) { bad[r]++; }
                    cudaFree(ds); cudaFree(dr);
                }
                // (2) timing: the uniform bench block
                std::vector<int64_t> sb(N, per_dest), rb(N, per_dest);
                const size_t tot = (size_t) per_dest * N;
                void * ds = nullptr; void * dr = nullptr;
                CU(cudaMalloc(&ds, tot)); CU(cudaMalloc(&dr, tot)); CU(cudaMemset(ds, 1, tot));
                std::vector<double> ms;
                for (int rep = 0; rep < reps + 2; ++rep) {
                    const auto t0 = std::chrono::steady_clock::now();
                    if (!g->all_to_all_v(ds, sb.data(), dr, rb.data())) { fprintf(stderr, "rank %d timing exchange failed: %s\n", r, g->last_error().c_str()); bad[r]++; break; }
                    const double e = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    if (rep >= 2) { ms.push_back(e); }
                }
                if (!ms.empty()) { std::sort(ms.begin(), ms.end()); best[r] = ms.front(); med[r] = ms[ms.size() / 2]; }
                cudaFree(ds); cudaFree(dr);
                g.reset();
            });
            for (int b : bad) { failures += b; }
            const double b = *std::max_element(best.begin(), best.end()), m = *std::max_element(med.begin(), med.end());
            const double leave = (double) per_dest * (N - 1);
            char line[256]; snprintf(line, sizeof line, "A2A\tnccl\t%d\t%.0f\t%.3f\t%.3f\t%.3f", N, leave, b, m, leave / (b * 1e-3) / 1e9);
            emit(line);
        }
        // ---- TCP p2p mesh on the host, same block ----
        {
            auto comms = ep_make_comms(N, 120000, false, N > 2);
            std::vector<double> best(N, 1e30), med(N, 0);
            const int64_t per_dest = (int64_t) T * K * D * 4 / N;
            ep_run_ranks(N, 900, [&](int r) {
                std::vector<int64_t> sb(N, per_dest);
                std::vector<uint8_t> send((size_t) per_dest * N, 1), recv; std::vector<int64_t> rb;
                std::vector<double> ms;
                for (int rep = 0; rep < reps + 2; ++rep) {
                    const auto t0 = std::chrono::steady_clock::now();
                    EP_CHECK(ep_all_to_all_v(*comms[r], send.data(), sb, recv, rb));
                    const double e = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    if (rep >= 2) { ms.push_back(e); }
                }
                std::sort(ms.begin(), ms.end()); best[r] = ms.front(); med[r] = ms[ms.size() / 2];
            });
            const double b = *std::max_element(best.begin(), best.end()), m = *std::max_element(med.begin(), med.end());
            const double leave = (double) per_dest * (N - 1);
            char line[256]; snprintf(line, sizeof line, "A2A\ttcp-p2p-loopback\t%d\t%.0f\t%.3f\t%.3f\t%.3f", N, leave, b, m, leave / (b * 1e-3) / 1e9);
            emit(line);
        }
    }
    if (of) { fclose(of); }
    printf("bench-ep-a2a-nccl: %s (%d parity failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
#endif
