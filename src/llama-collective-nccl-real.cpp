// Real NCCL backend (plan P2c). Compiled only with -DLLAMA_NCCL=ON. See llama-collective-nccl.h for the contract.
#include "llama-collective-nccl.h"

#include <cuda_runtime.h>
#include <nccl.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>

namespace {

struct real_comm final : coll_nccl_backend::comm {
    ncclComm_t   c = nullptr;
    cudaStream_t s = nullptr;
    int          device = 0;
};

#define NC(call, what)                                                                                                                  \
    do {                                                                                                                                \
        ncclResult_t _r = (call);                                                                                                       \
        if (_r != ncclSuccess) { if (why) *why = std::string(what) + ": " + ncclGetErrorString(_r); return false; }                      \
    } while (0)

class real_backend final : public coll_nccl_backend {
public:
    const char * name() const override { return "nccl"; }

    bool available(std::string * why) override {
        int n = 0;
        cudaError_t e = cudaGetDeviceCount(&n);
        if (e != cudaSuccess) { if (why) *why = std::string("CUDA runtime: ") + cudaGetErrorString(e); return false; }
        if (n < 1) { if (why) *why = "no CUDA device"; return false; }
        return true;
    }

    std::string versions() override {
        int nv = 0, rt = 0, drv = 0;
        ncclGetVersion(&nv);
        cudaRuntimeGetVersion(&rt);
        cudaDriverGetVersion(&drv);
        char b[160];
        snprintf(b, sizeof b, "nccl %d.%d.%d, cuda runtime %d.%d, driver api %d.%d", nv / 10000, (nv / 100) % 100, nv % 100, rt / 1000, (rt % 1000) / 10, drv / 1000, (drv % 1000) / 10);
        return b;
    }

    size_t unique_id_bytes() const override { return sizeof(ncclUniqueId); }

    bool make_unique_id(void * out, std::string * why) override {
        ncclUniqueId id;
        NC(ncclGetUniqueId(&id), "ncclGetUniqueId");
        memcpy(out, &id, sizeof id);
        return true;
    }

    comm * init_rank(int world, int rank, int device, const void * idp, int timeout_ms, std::string * why) override {
        if (device >= 0) {
            cudaError_t e = cudaSetDevice(device);
            if (e != cudaSuccess) { if (why) *why = std::string("cudaSetDevice: ") + cudaGetErrorString(e); return nullptr; }
        }
        auto * rc = new real_comm();
        cudaGetDevice(&rc->device);
        if (cudaStreamCreateWithFlags(&rc->s, cudaStreamNonBlocking) != cudaSuccess) { if (why) *why = "cudaStreamCreate failed"; delete rc; return nullptr; }
        ncclUniqueId id;
        memcpy(&id, idp, sizeof id);
        // non-blocking init so that a rank that never joins cannot hang this one: poll the async state against the deadline, then abort
        ncclConfig_t cfg = NCCL_CONFIG_INITIALIZER;
        cfg.blocking = 0;
        ncclResult_t r = ncclCommInitRankConfig(&rc->c, world, id, rank, &cfg);
        const auto t0 = std::chrono::steady_clock::now();
        while (r == ncclInProgress) {
            ncclResult_t st = ncclSuccess;
            r = ncclCommGetAsyncError(rc->c, &st);
            if (r == ncclSuccess) r = st;
            if (r != ncclInProgress) break;
            if (std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count() > timeout_ms) {
                if (why) *why = "ncclCommInitRank timed out after " + std::to_string(timeout_ms) + " ms (a rank did not join)";
                ncclCommAbort(rc->c);
                cudaStreamDestroy(rc->s);
                delete rc;
                return nullptr;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        if (r != ncclSuccess) {
            if (why) *why = std::string("ncclCommInitRank: ") + ncclGetErrorString(r);
            if (rc->c) ncclCommAbort(rc->c);
            cudaStreamDestroy(rc->s);
            delete rc;
            return nullptr;
        }
        return rc;
    }

    bool is_device_ptr(const void * p) override {
        cudaPointerAttributes a;
        if (cudaPointerGetAttributes(&a, p) != cudaSuccess) { cudaGetLastError(); return false; }
        return a.type == cudaMemoryTypeDevice;
    }

    bool group_begin(comm * c, std::string * why) override { cudaSetDevice(((real_comm *) c)->device); NC(ncclGroupStart(), "ncclGroupStart"); return true; }
    // The communicator is non-blocking (cfg.blocking = 0), so ncclGroupEnd answers ncclInProgress while the group is being launched; it must be polled to completion through
    // ncclCommGetAsyncError (found in the M6 session, 2026-12-08: bench-ep-a2a-nccl failed every exchange with "NCCL operation in progress"). Bounded at 30 s.
    static bool settle(ncclComm_t c, ncclResult_t r, const char * what, std::string * why) {
        const auto t0 = std::chrono::steady_clock::now();
        while (r == ncclInProgress) {
            ncclResult_t st = ncclSuccess;
            const ncclResult_t q = ncclCommGetAsyncError(c, &st);   // q: did the query work; st: the state of the communicator
            if (q != ncclSuccess) { if (why) *why = std::string(what) + ": ncclCommGetAsyncError: " + ncclGetErrorString(q); return false; }
            r = st;
            if (r != ncclInProgress) break;
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(30)) { if (why) *why = std::string(what) + ": still in progress after 30 s"; return false; }
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        if (r != ncclSuccess) { if (why) *why = std::string(what) + ": " + ncclGetErrorString(r); return false; }
        return true;
    }
    bool group_end(comm * c, std::string * why) override { auto * r = (real_comm *) c; cudaSetDevice(r->device); return settle(r->c, ncclGroupEnd(), "ncclGroupEnd", why); }

    static bool accept_launch(ncclResult_t e, const char * what, std::string * why) {
        if (e == ncclSuccess || e == ncclInProgress) return true;
        if (why) *why = std::string(what) + ": " + ncclGetErrorString(e);
        return false;
    }

    bool all_reduce(comm * c, float * buf, size_t n, std::string * why) override {
        auto * r = (real_comm *) c;
        cudaSetDevice(r->device);   // the progress thread is not the thread that joined the communicator
        return accept_launch(ncclAllReduce(buf, buf, n, ncclFloat, ncclSum, r->c, r->s), "ncclAllReduce", why);
    }
    bool reduce_scatter_equal(comm * c, const float * in, float * out, size_t per, std::string * why) override {
        auto * r = (real_comm *) c;
        cudaSetDevice(r->device);   // the progress thread is not the thread that joined the communicator
        return accept_launch(ncclReduceScatter(in, out, per, ncclFloat, ncclSum, r->c, r->s), "ncclReduceScatter", why);
    }
    bool reduce(comm * c, const float * in, float * out, size_t n, int root, std::string * why) override {
        auto * r = (real_comm *) c;
        cudaSetDevice(r->device);   // the progress thread is not the thread that joined the communicator
        return accept_launch(ncclReduce(in, out, n, ncclFloat, ncclSum, root, r->c, r->s), "ncclReduce", why);
    }
    bool all_gather_equal(comm * c, const float * mine, float * all, size_t per, std::string * why) override {
        auto * r = (real_comm *) c;
        cudaSetDevice(r->device);   // the progress thread is not the thread that joined the communicator
        return accept_launch(ncclAllGather(mine, all, per, ncclFloat, r->c, r->s), "ncclAllGather", why);
    }
    bool broadcast(comm * c, void * buf, size_t bytes, int root, std::string * why) override {
        auto * r = (real_comm *) c;
        cudaSetDevice(r->device);   // the progress thread is not the thread that joined the communicator
        return accept_launch(ncclBroadcast(buf, buf, bytes, ncclUint8, root, r->c, r->s), "ncclBroadcast", why);
    }

    bool send(comm * c, const void * buf, size_t bytes, int peer, std::string * why) override {
        auto * r = (real_comm *) c;
        cudaSetDevice(r->device);
        return accept_launch(ncclSend(buf, bytes, ncclUint8, peer, r->c, r->s), "ncclSend", why);
    }
    bool recv(comm * c, void * buf, size_t bytes, int peer, std::string * why) override {
        auto * r = (real_comm *) c;
        cudaSetDevice(r->device);
        return accept_launch(ncclRecv(buf, bytes, ncclUint8, peer, r->c, r->s), "ncclRecv", why);
    }
    bool copy_device(comm * c, void * dst, const void * src, size_t bytes, std::string * why) override {
        auto * r = (real_comm *) c;
        cudaSetDevice(r->device);
        const cudaError_t e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, r->s);
        if (e != cudaSuccess) { if (why) *why = std::string("cudaMemcpyAsync: ") + cudaGetErrorString(e); return false; }
        return true;
    }

    int poll(comm * c, std::string * why) override {
        auto * r = (real_comm *) c;
        cudaSetDevice(r->device);   // the progress thread is not the thread that joined the communicator
        ncclResult_t st = ncclSuccess;
        ncclResult_t ar = ncclCommGetAsyncError(r->c, &st);
        if (ar != ncclSuccess) st = ar;
        if (st == ncclInProgress) return 0;   // non-blocking communicator is still launching onto r->s; stream query would falsely see empty stream
        if (st != ncclSuccess) { if (why) *why = std::string("communicator error: ") + ncclGetErrorString(st); return -1; }
        cudaError_t e = cudaStreamQuery(r->s);
        if (e == cudaSuccess) return 1;
        if (e == cudaErrorNotReady) return 0;
        if (why) *why = std::string("stream error: ") + cudaGetErrorString(e);
        return -1;
    }

    void abort(comm * c) override {
        auto * r = (real_comm *) c;
        if (!r) return;
        cudaSetDevice(r->device);   // the progress thread is not the thread that joined the communicator
        ncclCommAbort(r->c);
        cudaStreamDestroy(r->s);
        delete r;
    }
    void destroy(comm * c) override {
        auto * r = (real_comm *) c;
        if (!r) return;
        cudaSetDevice(r->device);   // the progress thread is not the thread that joined the communicator
        cudaStreamSynchronize(r->s);
        ncclCommDestroy(r->c);
        cudaStreamDestroy(r->s);
        delete r;
    }
};

} // namespace

std::shared_ptr<coll_nccl_backend> coll_nccl_make_real_backend() { return std::make_shared<real_backend>(); }
