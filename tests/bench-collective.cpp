// The P2b measurement matrix: topology {star, mesh, ring, tree} x world {2,3,4} x payload {4 KB, 1 MB, 64 MB, 512 MB} (x op) over loopback ranks (threads)
// or over a real link (one process per rank).
//
//   bench-collective --loopback [--worlds 2,3,4] [--sizes 4096,1048576,67108864,536870912] [--ops all_reduce,reduce_scatter,all_gather] [--reps N]
//   bench-collective --rank R --world W --hub HOST:PORT [--port P] [--advertise HOST] [same options]     (one process per rank; rank 0 listens on --port)
//
// Output, one CSV line per cell on rank 0: link,topology,op,world,bytes,reps,median_ms,min_ms,GBps_algbw. algbw = payload bytes / median time.
// The mesh column needs world 3 and is all-reduce only; with --rank it needs --mesh-addr (rank 1's address for the leaf-to-leaf link, port 29800+).

#include "llama-collective.h"
#include "llama-tp.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static std::vector<long long> parse_list(const std::string & s) {
    std::vector<long long> v; std::stringstream ss(s); std::string t;
    while (std::getline(ss, t, ',')) if (!t.empty()) v.push_back(atoll(t.c_str()));
    return v;
}
static std::vector<std::string> parse_strs(const std::string & s) {
    std::vector<std::string> v; std::stringstream ss(s); std::string t;
    while (std::getline(ss, t, ',')) if (!t.empty()) v.push_back(t);
    return v;
}

struct opts {
    std::vector<long long> worlds = { 2, 3, 4 };
    std::vector<long long> sizes = { 4096, 1 << 20, 64 << 20, 512ll << 20 };
    std::vector<std::string> ops = { "all_reduce" };
    std::vector<std::string> topos = { "star", "mesh", "ring", "tree" };
    int reps = 0;   // 0 = by size
    std::string link = "loopback";
};

static int reps_for(long long bytes, int forced) {
    if (forced > 0) return forced;   // --reps below 1 means the default for the size
    if (bytes <= 4096) return 400;
    if (bytes <= (1 << 20)) return 100;
    if (bytes <= (64 << 20)) return 8;
    return 3;
}

// runs one cell on this rank; returns the per-rep times (seconds) measured on this rank
static bool run_cell(collective_group & g, const std::string & op, coll_topology topo, long long bytes, int reps, std::vector<double> * times) {
    const size_t n = (size_t) bytes / 4;
    std::vector<float> a(n, 1.0f), b(n, 0.0f);
    const int w = g.world();
    std::vector<int64_t> bounds((size_t) w + 1);
    for (int r = 0; r <= w; ++r) bounds[(size_t) r] = (int64_t) (n / (size_t) w * (size_t) r) + (r == w ? (int64_t) (n % (size_t) w) : 0);
    for (int it = -1; it < reps; ++it) {   // one warm-up
        const double t0 = now_s();
        bool ok;
        if (op == "all_reduce") ok = g.all_reduce(a.data(), n, topo);
        else if (op == "broadcast") ok = g.broadcast(a.data(), n * 4, 0, topo);
        else if (op == "reduce_scatter") ok = g.reduce_scatter(a.data(), n, bounds.data(), b.data(), topo);
        else ok = g.all_gather(a.data(), n, bounds.data(), topo);
        if (!ok) { fprintf(stderr, "cell failed: %s\n", g.last_error().c_str()); return false; }
        if (it >= 0) times->push_back(now_s() - t0);
        if (op == "all_reduce") std::fill(a.begin(), a.end(), 1.0f);   // keep the values finite across repetitions
    }
    return true;
}

static void report(const opts & o, const std::string & topo, const std::string & op, int world, long long bytes, std::vector<double> t) {
    if (t.empty()) return;
    std::sort(t.begin(), t.end());
    const double med = t[t.size() / 2], mn = t.front();
    printf("%s,%s,%s,%d,%lld,%zu,%.3f,%.3f,%.3f\n", o.link.c_str(), topo.c_str(), op.c_str(), world, bytes, t.size(), med * 1e3, mn * 1e3, (double) bytes / med / 1e9);
    fflush(stdout);
}

static bool topo_applies(const std::string & topo, const std::string & op, int world) {
    if (topo == "mesh") return world == 3 && op == "all_reduce";   // the 3-rank mesh is an all-reduce path only
    return true;
}

static int loopback(const opts & o) {
    for (long long w : o.worlds) {
        for (const std::string & topo : o.topos) {
            if (topo == "mesh" && w != 3) continue;
            uint16_t port = 0, mport = 0;
            int hub = tp_listen(0, &port);
            int mfd = (topo == "mesh") ? tp_listen_host("127.0.0.1", 0, &mport) : -1;
            std::vector<std::thread> th;
            for (int r = 0; r < w; ++r) th.emplace_back([&, r] {
                tp_config tc; tc.rank = r; tc.n_ranks = (int) w; tc.wire_f32 = true; tc.build_hash = "bench"; tc.connect_timeout_ms = 20000;
                if (r == 0) tc.listen_fd = hub; else tc.peers = { "127.0.0.1:" + std::to_string(port) };
                if (topo == "mesh") { tc.mesh = true; tc.mesh_addrs = { "", "127.0.0.1:" + std::to_string(mport), "" }; if (r == 1) tc.mesh_listen_fd = mfd; }
                auto star = tp_comm::create(tc);
                if (!star) { fprintf(stderr, "star failed\n"); return; }
                coll_config cc; cc.rank = r; cc.world = (int) w; cc.op_timeout_ms = 600000;
                coll_topology t; coll_topology_parse(topo, &t);
                cc.topology = (t == coll_topology::mesh || t == coll_topology::star) ? coll_topology::star : coll_topology::automatic;
                std::string why;
                auto g = collective_create(star.get(), cc, &why);
                if (!g) { fprintf(stderr, "create failed: %s\n", why.c_str()); return; }
                for (const std::string & op : o.ops) {
                    if (!topo_applies(topo, op, (int) w)) continue;
                    for (long long bytes : o.sizes) {
                        std::vector<double> times;
                        if (!run_cell(*g, op, t, bytes, reps_for(bytes, o.reps), &times)) return;
                        if (r == 0) report(o, topo, op, (int) w, bytes, times);
                    }
                }
            });
            for (auto & t : th) t.join();
        }
    }
    return 0;
}

// one process per rank: rank 0 listens, the others connect; a fresh group per topology
static int distributed(const opts & o, int rank, int world, const std::string & hub, int port, const std::string & advertise, const std::vector<std::string> & adv_by, const std::string & mesh_listen, const std::string & mesh_peer) {
    for (const std::string & topo : o.topos) {
        const bool want_mesh = topo == "mesh";
        if (want_mesh && (world != 3 || mesh_peer.empty())) continue;   // the mesh needs world 3 and --mesh-listen (rank 1) / --mesh-peer (rank 2)
        tp_config tc; tc.rank = rank; tc.n_ranks = world; tc.wire_f32 = true; tc.build_hash = "bench"; tc.connect_timeout_ms = 120000;
        if (rank == 0) tc.listen_port = (uint16_t) port; else tc.peers = { hub };
        if (want_mesh) {
            tc.mesh = true; tc.mesh_addrs = { "", mesh_peer, "" };
            if (rank == 1) {
                uint16_t mp = 0;
                tc.mesh_listen_fd = tp_listen_host(mesh_listen.substr(0, mesh_listen.rfind(':')), (uint16_t) atoi(mesh_listen.substr(mesh_listen.rfind(':') + 1).c_str()), &mp);
                if (tc.mesh_listen_fd < 0) {
                    fprintf(stderr, "mesh listen failed\n");
                    return 2; // nothing was opened yet that needs closing
                }
            }
        }
        auto star = tp_comm::create(tc);
        if (!star) { fprintf(stderr, "star failed\n"); return 2; }
        coll_config cc; cc.rank = rank; cc.world = world; cc.op_timeout_ms = 600000; cc.advertise_host = advertise; cc.advertise_by_rank = adv_by; cc.connect_timeout_ms = 120000;
        coll_topology t; coll_topology_parse(topo, &t);
        cc.topology = (t == coll_topology::star || t == coll_topology::mesh) ? coll_topology::star : coll_topology::automatic;
        std::string why;
        auto g = collective_create(star.get(), cc, &why);
        if (!g) { fprintf(stderr, "create failed: %s\n", why.c_str()); return 2; }
        for (const std::string & op : o.ops) {
            if (!topo_applies(topo, op, world)) continue;
            for (long long bytes : o.sizes) {
                std::vector<double> times;
                if (!run_cell(*g, op, t, bytes, reps_for(bytes, o.reps), &times)) return 3;
                if (rank == 0) report(o, topo, op, world, bytes, times);
            }
        }
        g.reset();
        star.reset();
        usleep(300 * 1000);
    }
    return 0;
}

int main(int argc, char ** argv) {
    opts o; bool lb = false; int rank = -1, world = 0, port = 29740; std::string hub, advertise = "127.0.0.1", mesh_listen, mesh_peer; std::vector<std::string> adv_by;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--loopback") lb = true;
        else if (a == "--worlds") o.worlds = parse_list(next());
        else if (a == "--sizes") o.sizes = parse_list(next());
        else if (a == "--ops") o.ops = parse_strs(next());
        else if (a == "--topos") o.topos = parse_strs(next());
        else if (a == "--reps") o.reps = atoi(next().c_str());
        else if (a == "--link") o.link = next();
        else if (a == "--rank") rank = atoi(next().c_str());
        else if (a == "--world") world = atoi(next().c_str());
        else if (a == "--hub") hub = next();
        else if (a == "--port") port = atoi(next().c_str());
        else if (a == "--advertise") advertise = next();
        else if (a == "--advertise-by-rank") adv_by = parse_strs(next());   // comma list, entry p = the address rank p uses to reach this rank (empty entries allowed as "-")
        else if (a == "--mesh-listen") mesh_listen = next();   // rank 1: HOST:PORT of the leaf-to-leaf link
        else if (a == "--mesh-peer") mesh_peer = next();       // rank 2 (and 1, for the table): the same HOST:PORT
    }
    if (rank == 0 || lb) printf("link,topology,op,world,bytes,reps,median_ms,min_ms,GBps_algbw\n");
    if (lb) return loopback(o);
    if (rank >= 0 && world >= 2) for (auto & x : adv_by) if (x == "-") x.clear();
    if (rank >= 0 && world >= 2) return distributed(o, rank, world, hub, port, advertise, adv_by, mesh_listen, mesh_peer);
    fprintf(stderr, "usage: bench-collective --loopback | --rank R --world W --hub HOST:PORT [--port P] [--advertise HOST]\n");
    return 1;
}
