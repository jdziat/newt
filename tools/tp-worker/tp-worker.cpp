// llama-tp-worker: ranks 1..N-1 of a tensor-parallel glm-dsa group (see
// tensor-parallel worker design).
//
//   llama-tp-worker --tp 3 --tp-rank 1 --tp-hub 198.51.100.1:39600 -ngl 99
//
// The worker connects to rank 0 (the hub: llama-server --tp 3 --tp-listen-port 39600 -m model.gguf), receives the context
// parameters and the GGUF header from it, builds its model from that header while rank 0 streams the shards (the worker never
// opens the GGUF and needs no model file), creates a context with rank 0's parameters and then executes the lockstep commands
// until rank 0 sends SHUTDOWN. Device selection flags (-dev, -ngl, -mg, -sm, -ts, --no-mmap ...) are the server's and describe THIS
// host. Flags that determine the graph (-c, -b, -ub, -fa, -ctk/-ctv, rope ...) are taken from rank 0: a conflicting local value is
// ignored with a log line, so ranks cannot diverge by a flag mistake.
//
// Exit code: 0 after a clean SHUTDOWN, 1 on any failure (lost hub, bring-up failure, asymmetric result, bad arguments).
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"

#include "../../src/llama-tp-cmd.h"
#include "../../src/llama-tp.h"

#include <cstdio>
#include <string>

int main(int argc, char ** argv) {
    common_params params;
    // device selection and thread flags are the server's, so the worker parses them through the server's parser
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SERVER)) {
        return 1;
    }
    common_init();

    if (params.tp_n_ranks < 2) {
        LOG_ERR("%s: --tp N (N >= 2) is required\n", __func__);
        return 1;
    }
    if (params.tp_rank < 1 || params.tp_rank >= params.tp_n_ranks) {
        LOG_ERR("%s: --tp-rank must be 1..%d (rank 0 is the server)\n", __func__, params.tp_n_ranks - 1);
        return 1;
    }
    if (params.tp_hub.empty()) {
        LOG_ERR("%s: --tp-hub HOST:PORT (the address of rank 0) is required\n", __func__);
        return 1;
    }
    bool wire_ok = true;
    const bool wire_f32 = tp_parse_wire(params.tp_wire, &wire_ok);
    if (!wire_ok) {
        LOG_ERR("%s: --tp-wire must be f16, f32, q8 or q8f32\n", __func__);
        return 1;
    }
    if (!params.tp_shares.empty() && (int) params.tp_shares.size() != params.tp_n_ranks) {
        LOG_ERR("%s: --tp-shares has %zu entries for --tp %d\n", __func__, params.tp_shares.size(), params.tp_n_ranks);
        return 1;
    }

    llama_backend_init();
    llama_numa_init(params.numa);
    LOG_INF("system info: n_threads = %d, n_threads_batch = %d\n", params.cpuparams.n_threads, params.cpuparams_batch.n_threads);
    LOG_INF("%s\n", common_params_get_system_info(params).c_str());

    tp_config tc;
    tc.rank               = params.tp_rank;
    tc.n_ranks            = params.tp_n_ranks;
    tc.peers              = { params.tp_hub };
    tc.shares             = params.tp_shares;
    tc.wire_f32           = wire_f32;
    tc.wire_q8            = tp_wire_is_q8(params.tp_wire);
    tc.build_hash         = common_tp_build_hash();
    tc.connect_timeout_ms = params.tp_timeout_ms;
    {
        std::string why;
        if (!tp_mesh_apply_env(tc, &why)) {
            LOG_ERR("%s: %s\n", __func__, why.c_str());
            return 1;
        }
    }
    LOG_INF("%s: tensor parallelism: rank %d of %d, connecting to the hub %s (up to %d ms, wire %s, %s all-reduce%s%s)\n", __func__, params.tp_rank,
            params.tp_n_ranks, params.tp_hub.c_str(), params.tp_timeout_ms, params.tp_wire.c_str(), tc.mesh ? "mesh" : "hub",
            tc.mesh && tc.mesh_addrs.size() > 1 ? ", leaf link " : "", tc.mesh && tc.mesh_addrs.size() > 1 ? tc.mesh_addrs[1].c_str() : "");
    std::unique_ptr<tp_comm> comm = tp_comm::create(tc);
    if (!comm) {
        LOG_ERR("%s: could not join the tensor-parallel group (see the message above)\n", __func__);
        return 1;
    }
    comm->set_timeout_ms(params.tp_collective_timeout_ms);

    tp_worker_config wc;
    wc.mparams           = common_model_params_to_llama(params);
    wc.mparams.load_mode = LLAMA_LOAD_MODE_NONE;
    wc.n_threads         = params.cpuparams.n_threads;
    wc.n_threads_batch   = params.cpuparams_batch.n_threads == -1 ? params.cpuparams.n_threads : params.cpuparams_batch.n_threads;
    wc.bringup_timeout_ms = params.tp_timeout_ms;
    wc.name_for_log      = "tp-worker rank " + std::to_string(params.tp_rank);

    std::string err;
    const bool ok = tp_worker_run(*comm, wc, nullptr, &err);
    if (!ok) {
        LOG_ERR("%s: stopped: %s\n", __func__, err.c_str());
    } else {
        LOG_INF("%s: rank 0 sent SHUTDOWN, exiting\n", __func__);
    }
    comm.reset();
    llama_backend_free();
    return ok ? 0 : 1;
}
