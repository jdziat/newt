#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

#define GGML_VK_NAME "Vulkan"
#define GGML_VK_MAX_DEVICES 16

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_vk_init(size_t dev_num);

GGML_BACKEND_API bool ggml_backend_is_vk(ggml_backend_t backend);
GGML_BACKEND_API int  ggml_backend_vk_get_device_count(void);
GGML_BACKEND_API void ggml_backend_vk_get_device_description(int device, char * description, size_t description_size);
GGML_BACKEND_API void ggml_backend_vk_get_device_memory(int device, size_t * free, size_t * total);

GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_vk_buffer_type(size_t dev_num);
// pinned host buffer for use with the CPU backend for faster copies between CPU and GPU
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_vk_host_buffer_type(void);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_vk_reg(void);

// ---- GPU-resident tensor-parallel all-reduce bridge (llama tensor parallelism) ------------------------------------
// A GGML_OP_CUSTOM node whose callback is the function registered with ggml_backend_vk_tp_register_op, and whose userdata
// STARTS with a `struct ggml_vk_tp_site_hdr`, runs on this backend when hdr->bridge belongs to the backend's device and the
// tensor is F32 with nelements % 4 == 0 and nbytes <= capacity. The node copies its input to host-visible memory, bumps a
// sequence word, waits (bounded spin) for the CPU helper thread to publish the reduced result and copies it to dst. The
// callback itself remains the CPU fallback (any other backend / shape runs it unchanged).
// Handshake memory is host-visible, device-coherent, device-uncached: the only memory the GPU sees CPU stores in promptly.
typedef struct ggml_vk_tp_bridge * ggml_vk_tp_bridge_t;

struct ggml_vk_tp_site_hdr {
    ggml_vk_tp_bridge_t bridge; // null = this site is CPU-only
    uint32_t            site;   // call-site id, written to the header for diagnostics
    uint32_t            slot;   // split mode (publish / wait nodes): staging slot 0 or 1
};

// Host view of the bridge. Flags are accessed with acquire/release atomics; payload buffers are write-combined memory: read
// them with streaming loads (plain loads cost ~100 us per 8 KB), write with plain stores.
struct ggml_vk_tp_bridge_host {
    volatile uint32_t * pub_seq;   // GPU -> CPU: sequence of the last published reduction (starts at 0, +1 each)
    volatile uint32_t * pub_n;     // elements of that reduction
    volatile uint32_t * pub_site;
    volatile uint32_t * res_seq;   // CPU -> GPU: set to the sequence when `result` is complete; 0xFFFFFFFF = failure
    volatile uint32_t * err;       // GPU: 1 = wait timed out, 2 = helper reported a failure
    float *             stage;     // GPU-written partial (slot 0)
    float *             result;    // CPU-written reduced vector (slot 0)
    size_t              capacity_bytes;
    // split mode (publish / wait nodes, see tp-allreduce.comp): a 4-entry ring {n, site, slot | 0x80000000 = fused} per publish
    // (entry of the publish with sequence q is ring[3 * (q & 3)] .. +2), and the per-slot done counters the helper bumps after
    // writing slot s's result. Slot s's stage is stage + s * 2 * capacity_bytes / 4 floats, its result right behind it.
    volatile uint32_t * ring;
    volatile uint32_t * res_done;  // res_done[0], res_done[1]
};

// capacity_bytes: largest reduction (F32 bytes). Returns NULL when the memory type or the device is unavailable.
GGML_BACKEND_API ggml_vk_tp_bridge_t ggml_backend_vk_tp_bridge_create(int device, size_t capacity_bytes);
GGML_BACKEND_API void                ggml_backend_vk_tp_bridge_free(ggml_vk_tp_bridge_t bridge);
GGML_BACKEND_API void                ggml_backend_vk_tp_bridge_get_host(ggml_vk_tp_bridge_t bridge, struct ggml_vk_tp_bridge_host * out);
GGML_BACKEND_API void                ggml_backend_vk_tp_bridge_set_spin_cap(ggml_vk_tp_bridge_t bridge, uint32_t cap);
GGML_BACKEND_API void                ggml_backend_vk_tp_register_op(ggml_custom_op_t fun);
// Split mode: the callbacks of the PUBLISH and WAIT nodes (a node with src[0] = the partial (F32, nelements % 4 == 0) and, for WAIT,
// src[1] = the PUBLISH ticket). PUBLISH returns a 4-float ticket and does not wait; WAIT spins (bounded by the spin cap) until the
// helper has completed every publish of its slot and writes the reduced vector (a copy of src[0] on a failure).
GGML_BACKEND_API void                ggml_backend_vk_tp_register_split_ops(ggml_custom_op_t publish, ggml_custom_op_t wait);
GGML_BACKEND_API int                 ggml_backend_vk_tp_nodes_run(void); // number of TP nodes recorded so far (tests)

#ifdef  __cplusplus
}
#endif
