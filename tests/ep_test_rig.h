#pragma once
// Shared by the expert-parallel tests: in-process ranks over loopback tp_comm (the communicator the cluster runs), one thread per rank, with a watchdog.
#include "../src/llama-tp.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <future>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#include <unistd.h>

#define EP_CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); fflush(stderr); _exit(1); } } while (0)

// n comms over loopback; comms[i] is rank i. Created concurrently (create() blocks until the group is connected). mesh (n == 3 only): the leaf<->leaf link of the full-mesh all-reduce
// (tp_config::mesh) is up too, so every pair of ranks has a direct connection.
// p2p (n = 2..8): tp_config::p2p_mesh, every pair of ranks has its own link (each leaf with leaves above it listens on a pre-bound ephemeral loopback port).
inline std::vector<std::unique_ptr<tp_comm>> ep_make_comms(int n, int timeout_ms = 60000, bool mesh = false, bool p2p = false, int user_timeout_ms = 15000) {
    std::vector<std::unique_ptr<tp_comm>> comms(n);
    uint16_t port = 0;
    int fd = tp_listen(0, &port);
    EP_CHECK(fd >= 0);
    EP_CHECK(!mesh || n == 3);
    uint16_t mport = 0;
    int mesh_fd = mesh ? tp_listen_host("127.0.0.1", 0, &mport) : -1;
    EP_CHECK(!mesh || mesh_fd >= 0);
    std::vector<int> pfd(n, -1);
    std::vector<std::string> paddr(n);
    for (int i = 1; p2p && i < n - 1; ++i) {
        uint16_t pp = 0;
        pfd[i] = tp_listen_host("127.0.0.1", 0, &pp);
        EP_CHECK(pfd[i] >= 0);
        paddr[i] = "127.0.0.1:" + std::to_string(pp);
    }
    std::vector<std::thread> th;
    for (int i = 0; i < n; ++i) {
        th.emplace_back([&, i]() {
            tp_config c;
            c.rank = i; c.n_ranks = n; c.shares = std::vector<double>(n, 1.0); c.build_hash = "ep-test"; c.connect_timeout_ms = 20000; c.wire_f32 = true; c.user_timeout_ms = user_timeout_ms;
            if (i == 0) { c.listen_fd = fd; } else { c.peers = { "127.0.0.1:" + std::to_string(port) }; }
            if (mesh) {
                c.mesh = true;
                c.mesh_addrs = { "", "127.0.0.1:" + std::to_string(mport), "" };
                if (i == 1) { c.mesh_listen_fd = mesh_fd; }
            }
            if (p2p) { c.p2p_mesh = true; c.p2p_addrs = paddr; c.p2p_listen_fd = pfd[i]; }
            comms[i] = tp_comm::create(c);
            EP_CHECK(comms[i]);
            comms[i]->set_timeout_ms(timeout_ms);
            comms[i]->set_spin_us(200);
        });
    }
    for (auto & t : th) { t.join(); }
    return comms;
}

// runs fn(rank) on n threads; exits the process with 2 when they do not finish within `seconds`
inline void ep_run_ranks(int n, int seconds, const std::function<void(int)> & fn) {
    auto fut = std::async(std::launch::async, [&]() {
        std::vector<std::thread> th;
        for (int i = 0; i < n; ++i) { th.emplace_back([&, i]() { fn(i); }); }
        for (auto & t : th) { t.join(); }
    });
    if (fut.wait_for(std::chrono::seconds(seconds)) != std::future_status::ready) { fprintf(stderr, "HANG (watchdog %d s)\n", seconds); fflush(stderr); _exit(2); }
    fut.get();
}
