#pragma once

// NCCL collective provider (plan P2c), split in two layers so that everything except the vendor calls is testable without NCCL or a GPU:
//
//   llama-collective-nccl.cpp       the provider: group creation (unique-id exchange and the all-ranks votes over the star), the mapping of the four
//                                        collectives (uneven slices and zero-length slices included) onto backend calls, the bounded wait that aborts the
//                                        communicator, the counters. Always compiled. Knows nothing about nccl.h or CUDA.
//   llama-collective-nccl-real.cpp  the backend over libnccl and the CUDA runtime. Compiled only with -DLLAMA_NCCL=ON (needs nccl.h and the CUDA
//                                        toolkit). Never compiled or run on hosts without them; tests use a fake backend instead.
//
// Runtime option, default OFF: a group uses NCCL only when coll_config::topology == nccl. A requested NCCL that cannot initialise on ANY rank is an error on
// EVERY rank (the ranks vote over the star), unless coll_config::allow_tcp_fallback was set on every rank, in which case every rank falls back to TCP.
//
// Buffers are DEVICE pointers of the rank's own device: this provider never stages through the host (counters().host_copies stays 0 and a host pointer fails the
// request instead of being copied). The caller must have completed all work that produced the buffer (cudaDeviceSynchronize or an event) before enqueue, and must
// not touch it until the request is done: the provider runs the collective on its own stream.

#include "llama-collective.h"

#include <memory>
#include <string>

class coll_nccl_backend {
public:
    // One communicator (and its stream) on one device; created by init_rank, owned by the provider group.
    struct comm { virtual ~comm() = default; };

    virtual ~coll_nccl_backend() = default;
    virtual const char * name() const = 0;
    // The library loads and at least one device exists. No side effects beyond runtime initialisation.
    virtual bool        available(std::string * why) = 0;
    // "nccl 2.21.5, cuda runtime 12.4, driver 12.8" for the session record.
    virtual std::string versions() = 0;

    virtual size_t      unique_id_bytes() const = 0;
    virtual bool        make_unique_id(void * out, std::string * why) = 0;                       // rank 0 only
    // Joins the communicator. `device` < 0: the calling thread's current device. Returns nullptr after at most timeout_ms (the half-built communicator is aborted).
    virtual comm *      init_rank(int world, int rank, int device, const void * id, int timeout_ms, std::string * why) = 0;

    virtual bool        is_device_ptr(const void * p) = 0;                                       // device memory (not host, not managed)

    // Enqueue on the communicator's stream. The calls between group_begin and group_end form one NCCL group.
    virtual bool        group_begin(comm * c, std::string * why) = 0;
    virtual bool        group_end(comm * c, std::string * why) = 0;
    virtual bool        all_reduce(comm * c, float * buf, size_t n, std::string * why) = 0;      // in place, sum
    virtual bool        reduce_scatter_equal(comm * c, const float * in, float * out, size_t per_rank, std::string * why) = 0;
    virtual bool        reduce(comm * c, const float * in, float * out, size_t n, int root, std::string * why) = 0;   // sum onto `root` (out written on root only)
    virtual bool        all_gather_equal(comm * c, const float * mine, float * all, size_t per_rank, std::string * why) = 0;
    virtual bool        broadcast(comm * c, void * buf, size_t bytes, int root, std::string * why) = 0;                 // in place
    // W13 M6: point to point inside a group (ncclSend / ncclRecv with ncclUint8), and a device-to-device copy on the stream (the rank's own block of an all-to-all)
    virtual bool        send(comm * c, const void * buf, size_t bytes, int peer, std::string * why) = 0;
    virtual bool        recv(comm * c, void * buf, size_t bytes, int peer, std::string * why) = 0;
    virtual bool        copy_device(comm * c, void * dst, const void * src, size_t bytes, std::string * why) = 0;

    // 1 = everything enqueued on the stream is done, 0 = still running, -1 = failed (why filled: stream error or communicator async error).
    virtual int         poll(comm * c, std::string * why) = 0;
    // Aborts and frees the communicator (ncclCommAbort); callable on a hung communicator. After it the comm pointer is dead.
    virtual void        abort(comm * c) = 0;
    // Orderly teardown of an idle communicator.
    virtual void        destroy(comm * c) = 0;
};

// The backend the provider uses. Default: the real one when built with LLAMA_NCCL, otherwise none. Tests install a fake (nullptr removes it).
void   coll_nccl_set_backend(std::shared_ptr<coll_nccl_backend> b);
std::shared_ptr<coll_nccl_backend> coll_nccl_get_backend();

#ifdef LLAMA_HAVE_NCCL
std::shared_ptr<coll_nccl_backend> coll_nccl_make_real_backend();   // llama-collective-nccl-real.cpp
#endif

// The factory that collective_create() uses for topology nccl (registered by default; see coll_nccl_register for replacing it in tests).
const coll_nccl_factory * coll_nccl_default_factory();
