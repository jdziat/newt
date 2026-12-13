// Expert parallel, the primitives: the partition (ep_layout, shard / unshard) and ep_all_to_all_v on N = 2, 3, 4 in-process loopback ranks.
// The all-to-all is compared BYTE FOR BYTE with the single-process permutation (the inbox of rank d = the d-th blocks of ranks 0..N-1 in rank order), over random
// payloads whose split sizes vary per (source, destination), including empty splits, a rank that sends nothing, a rank that receives nothing, and the all-empty exchange.
// EP_TEST_ONLY=<substring> runs one test.
#include "../src/llama-ep.h"
#include "ep_test_rig.h"

#include <cstring>
#include <random>

static bool want(const char * n) { const char * o = getenv("EP_TEST_ONLY"); return !o || !*o || strstr(n, o); }

static void test_layout() {
    for (int E : { 8, 7, 5, 16, 256 }) {
        for (int N : { 1, 2, 3, 4, 5 }) {
            if (E < N) { continue; }
            for (bool il : { false, true }) {
                int64_t total = 0;
                std::vector<int> seen(E, 0);
                for (int r = 0; r < N; ++r) {
                    ep_layout l{ E, N, r, il };
                    EP_CHECK(l.validate().empty());
                    total += l.count(r);
                    EP_CHECK(l.count(r) == E / N || l.count(r) == E / N + 1);
                    for (int64_t i = 0; i < l.count(r); ++i) {
                        const int64_t g = l.global(r, i);
                        EP_CHECK(g >= 0 && g < E);
                        EP_CHECK(l.owner(g) == r && l.local(g) == i);
                        seen[g]++;
                    }
                }
                EP_CHECK(total == E);
                for (int e = 0; e < E; ++e) { EP_CHECK(seen[e] == 1); }
            }
        }
    }
    // the documented split of 8 experts over 3 ranks: contiguous 3/3/2 = {0,1,2} {3,4,5} {6,7}; interleaved {0,3,6} {1,4,7} {2,5}
    ep_layout c{ 8, 3, 0, false }, i{ 8, 3, 0, true };
    EP_CHECK(c.count(0) == 3 && c.count(1) == 3 && c.count(2) == 2);
    EP_CHECK(c.owner(5) == 1 && c.local(5) == 2 && c.owner(6) == 2 && c.local(7) == 1);
    EP_CHECK(i.owner(5) == 2 && i.local(5) == 1 && i.owner(7) == 1 && i.local(7) == 2);
    EP_CHECK(!(ep_layout{ 2, 3, 0, false }).validate().empty());   // fewer experts than ranks
    // shard / unshard round trip, byte for byte, both layouts and an uneven count
    for (bool il : { false, true }) {
        const size_t bpe = 13;
        std::vector<uint8_t> full(8 * bpe);
        for (size_t k = 0; k < full.size(); ++k) { full[k] = (uint8_t) (k * 31 + 7); }
        ep_layout l{ 8, 3, 0, il };
        std::vector<std::vector<uint8_t>> sh;
        for (int r = 0; r < 3; ++r) { sh.push_back(ep_shard_bytes(full.data(), bpe, l, r)); EP_CHECK(sh.back().size() == (size_t) l.count(r) * bpe); }
        EP_CHECK(ep_unshard_bytes(sh, bpe, l) == full);
    }
    printf("layout: ok\n");
}

// bytes the source s sends to d in round `round`: deterministic, sizes in [0, maxb], some forced empty
static std::vector<uint8_t> block(int s, int d, int round, int maxb, bool all_empty) {
    std::mt19937 g((uint32_t) (s * 1000003 + d * 9176 + round * 101 + 17));
    if (all_empty) { return {}; }
    size_t n = g() % (maxb + 1);
    if ((s + d + round) % 4 == 0) { n = 0; }            // empty splits
    if (round == 3 && s == 1) { n = 0; }                 // rank 1 sends nothing at all in round 3 (when N > 1)
    if (round == 4 && d == 0) { n = 0; }                 // nobody sends to rank 0 in round 4
    std::vector<uint8_t> b(n);
    for (auto & x : b) { x = (uint8_t) g(); }
    return b;
}

// mesh: 3 ranks with the leaf<->leaf link. direct_expected: the exchange must go over the direct links (no relay through rank 0)
static void test_a2a(int N, bool mesh = false, bool direct_expected = false, bool p2p = false) {
    auto comms = ep_make_comms(N, 60000, mesh, p2p);
    int64_t d0 = 0, r0 = 0;
    ep_a2a_path_counts(&d0, &r0);
    const int rounds = 6;
    std::vector<int> bad(N, 0);
    ep_run_ranks(N, 120, [&](int r) {
        for (int round = 0; round < rounds; ++round) {
            const bool empty = round == 5;
            const int maxb = round == 2 ? 100000 : 300;   // round 2: big blocks (hundreds of KB through the hub)
            std::vector<uint8_t> send;
            std::vector<int64_t> sb(N);
            for (int d = 0; d < N; ++d) {
                auto b = block(r, d, round, maxb, empty);
                sb[d] = (int64_t) b.size();
                send.insert(send.end(), b.begin(), b.end());
            }
            std::vector<uint8_t> recv;
            std::vector<int64_t> rb, M;
            EP_CHECK(ep_all_to_all_v(*comms[r], send.data(), sb, recv, rb, &M));
            // the single-process permutation
            std::vector<uint8_t> expect;
            for (int s = 0; s < N; ++s) {
                auto b = block(s, r, round, maxb, empty);
                expect.insert(expect.end(), b.begin(), b.end());
                if (rb[s] != (int64_t) b.size()) { bad[r]++; }
                if (M[(size_t) s * N + r] != (int64_t) b.size()) { bad[r]++; }
            }
            if (recv != expect) { bad[r]++; fprintf(stderr, "rank %d round %d: inbox differs (%zu vs %zu bytes)\n", r, round, recv.size(), expect.size()); }
        }
    });
    int total_bad = 0;
    for (int b : bad) { total_bad += b; }
    int64_t d1 = 0, r1 = 0;
    ep_a2a_path_counts(&d1, &r1);
    printf("a2a N=%d%s: %d rounds (variable splits, empty splits, a silent rank, all-empty), mismatches %d; exchanges over direct links %lld, relayed through rank 0 %lld\n", N, p2p ? " (p2p mesh)" : mesh ? " (mesh)" : "", rounds, total_bad,
           (long long) (d1 - d0), (long long) (r1 - r0));
    EP_CHECK(total_bad == 0);
    EP_CHECK(direct_expected ? (d1 - d0 == (int64_t) N * rounds && r1 == r0) : (d1 == d0 && r1 - r0 == (int64_t) N * rounds));
}

// a rank that dies inside the exchange: every other rank fails promptly instead of waiting for the timeout
static void test_a2a_failure(bool mesh, int N = 3, bool p2p = false) {
    auto comms = ep_make_comms(N, 30000, mesh, p2p);
    std::vector<int> ok(N, -1);
    std::vector<double> secs(N, 0);
    ep_run_ranks(N, 60, [&](int r) {
        std::vector<uint8_t> send(300, (uint8_t) r), recv;
        std::vector<int64_t> sb(N, 100), rb;
        EP_CHECK(ep_all_to_all_v(*comms[r], send.data(), sb, recv, rb));   // a healthy round first
        const auto t0 = std::chrono::steady_clock::now();
        if (r == N - 1) { comms[r]->abort("test: the last rank dies"); ok[r] = 0; return; }
        const bool good = ep_all_to_all_v(*comms[r], send.data(), sb, recv, rb);
        secs[r] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        ok[r] = good ? 1 : 0;
    });
    printf("a2a failure N=%d%s: rank 0 ok=%d (%.2f s), rank 1 ok=%d (%.2f s)\n", N, p2p ? " (p2p mesh)" : mesh ? " (mesh)" : "", ok[0], secs[0], ok[1], secs[1]);
    for (int r = 0; r < N - 1; ++r) { EP_CHECK(ok[r] == 0 && secs[r] < 5.0); }   // the comm timeout is 30 s
}

// the handshake refuses a mismatch: ranks that disagree on p2p_mesh fail create() with a reason instead of hanging
static void test_p2p_handshake() {
    const int N = 4;
    uint16_t port = 0;
    int fd = tp_listen(0, &port);
    EP_CHECK(fd >= 0);
    std::vector<int> pfd(N, -1);
    std::vector<std::string> paddr(N);
    for (int i = 1; i < N - 1; ++i) { uint16_t pp = 0; pfd[i] = tp_listen_host("127.0.0.1", 0, &pp); paddr[i] = "127.0.0.1:" + std::to_string(pp); }
    std::vector<std::unique_ptr<tp_comm>> comms(N);
    std::vector<std::thread> th;
    for (int i = 0; i < N; ++i) {
        th.emplace_back([&, i]() {
            tp_config c;
            c.rank = i; c.n_ranks = N; c.shares = std::vector<double>(N, 1.0); c.build_hash = "ep-test"; c.connect_timeout_ms = 3000; c.wire_f32 = true;
            if (i == 0) { c.listen_fd = fd; } else { c.peers = { "127.0.0.1:" + std::to_string(port) }; }
            c.p2p_mesh = i != 2;   // rank 2 disagrees
            c.p2p_addrs = paddr; c.p2p_listen_fd = pfd[i];
            comms[i] = tp_comm::create(c);
        });
    }
    for (auto & t : th) { t.join(); }
    int created = 0;
    for (auto & c : comms) { created += c ? 1 : 0; }
    printf("p2p handshake with one dissenting rank: %d of %d ranks created a comm\n", created, N);
    EP_CHECK(created == 0);
    // bad N
    tp_config c; c.rank = 0; c.n_ranks = 9; c.p2p_mesh = true; c.build_hash = "ep-test";
    EP_CHECK(!tp_comm::create(c));
}

static void test_p2p_env() {
    auto run = [](const char * on, const char * peers, int n, tp_config & c, std::string & why) {
        if (on) setenv("LLAMA_TP_P2P", on, 1); else unsetenv("LLAMA_TP_P2P");
        if (peers) setenv("LLAMA_TP_P2P_PEERS", peers, 1); else unsetenv("LLAMA_TP_P2P_PEERS");
        c = tp_config(); c.n_ranks = n; why.clear();
        return tp_p2p_apply_env(c, &why);
    };
    tp_config c; std::string why;
    EP_CHECK(run(nullptr, nullptr, 4, c, why) && !c.p2p_mesh);
    EP_CHECK(run("0", "1=h:1", 4, c, why) && !c.p2p_mesh);
    EP_CHECK(run("1", "1=10.0.0.2:39711,2=10.0.0.3:39711", 4, c, why) && c.p2p_mesh && c.p2p_addrs.size() == 4 && c.p2p_addrs[2] == "10.0.0.3:39711");
    EP_CHECK(run("1", "1=10.0.0.2:39711", 3, c, why) && c.p2p_mesh);             // the last rank needs none
    EP_CHECK(!run("1", "1=10.0.0.2:39711", 4, c, why) && !why.empty());           // rank 2 has a leaf above it and no address
    EP_CHECK(!run("1", "1=a:1,2=b:1", 9, c, why));                                // more than 8 ranks
    EP_CHECK(!run("1", "0=a:1", 3, c, why));                                      // rank 0 never listens
    EP_CHECK(!run("1", "1=a", 3, c, why));
    EP_CHECK(!run("1", "1=a:70000", 3, c, why));
    EP_CHECK(!run("yes", "1=a:1", 3, c, why));
    EP_CHECK(run("1", nullptr, 2, c, why) && !c.p2p_mesh);                       // 2 ranks: the hub link is the mesh
    unsetenv("LLAMA_TP_P2P"); unsetenv("LLAMA_TP_P2P_PEERS");
    printf("p2p env parsing: ok\n");
}

// The export gather when rank 0 is busy: the 2026-12-08 M8 ring run. Rank 0 writes the non-expert tensors (the 41 GB PLE table) alone while the other ranks, which skip those, run ahead to the
// first expert gather and block in send(); the kernel gave up on the unread send after TCP_USER_TIMEOUT (15 s) and the export died ("Connection timed out" on the leaves, "Connection reset"
// on rank 0). A leaf must wait for rank 0 to be ready (no unread bytes in flight) however long rank 0 works first. Here: 3 ranks, shards of 32 MB (more than the loopback socket buffers),
// user timeout 1 s, op deadline 2 s, rank 0 busy for 4 s before each of two gathers.
static void test_gather_slow_root(int N) {
    printf("gather_slow_root (%d ranks): rank 0 busy 4 s per tensor, user timeout 1 s, op deadline 2 s\n", N);
    auto comms = ep_make_comms(N, 2000, false, false, 1000);
    const int64_t E = 2 * N;
    const size_t bpe = 16u << 20;
    std::vector<int> bad(N, 0);
    std::vector<size_t> got(N, 0);
    ep_run_ranks(N, 120, [&](int r) {
        ep_layout lay{ E, N, r, false };
        for (int round = 0; round < 2; ++round) {
            std::vector<uint8_t> shard((size_t) lay.count(r) * bpe, (uint8_t) (17 * r + round + 1)), full;
            if (r == 0) { std::this_thread::sleep_for(std::chrono::seconds(4)); }   // the non-collective work of rank 0
            if (!ep_gather_shards(*comms[r], lay, shard.data(), bpe, &full)) { bad[r]++; return; }
            if (r == 0) {
                got[0] += full.size();
                for (int s = 0; s < N; ++s) {   // contiguous layout: the bytes of rank s are its experts' range
                    const size_t off = (size_t) (s * 2) * bpe;
                    if (full.size() != (size_t) E * bpe || full[off] != (uint8_t) (17 * s + round + 1) || full[off + 2 * bpe - 1] != (uint8_t) (17 * s + round + 1)) { bad[0]++; }
                }
            }
        }
    });
    for (int r = 0; r < N; ++r) { EP_CHECK(bad[r] == 0); }
    EP_CHECK(got[0] == (size_t) 2 * E * bpe);
    printf("  ok\n");
}

int main() {
    if (want("p2p_env")) { test_p2p_env(); }
    if (want("layout")) { test_layout(); }
    // 2 ranks have one link, which is direct; 3 ranks without the leaf<->leaf link and 4 ranks relay through rank 0; 3 ranks with the mesh link go direct
    if (want("a2a_n")) { test_a2a(2, false, true); test_a2a(3, false, false); test_a2a(4, false, false); }
    if (want("a2a_mesh")) { test_a2a(3, true, true); }
    // W13 M6: the point-to-point mesh for N = 2..8 (every pair its own link): bit-exact against the same permutation, every exchange direct, none relayed. EP_A2A_P2P_RED=1 turns the mesh
    // off for N >= 4 (the expectation 'direct' must then fail: the exchange is relayed), proving the counters distinguish the two paths.
    if (want("a2a_p2p")) {
        const bool red = getenv("EP_A2A_P2P_RED") != nullptr;
        for (int N : { 3, 4, 5, 6, 7, 8 }) { test_a2a(N, false, true, !red); }
    }
    if (want("p2p_handshake")) { test_p2p_handshake(); }
    if (want("failure")) { test_a2a_failure(false); test_a2a_failure(true); test_a2a_failure(false, 4, true); test_a2a_failure(false, 8, true); }
    if (want("gather_slow_root")) { test_gather_slow_root(2); test_gather_slow_root(3); }
    printf("test-ep-a2a: PASS\n");
    return 0;
}
