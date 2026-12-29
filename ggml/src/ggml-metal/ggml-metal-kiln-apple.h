// SPDX-License-Identifier: MIT
// SIP-safe KILN Apple Silicon (Metal 4 TensorOps / simdgroup_matrix) bridge for ggml-metal.
// Loads embedded precompiled kiln_apple_kernels.metallib directly from memory
// (zero Xcode runtime dependency, zero filesystem lookup, zero encoder stall).
#pragma once

#include "ggml-metal-device.h"

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ggml_metal_kiln_apple * ggml_metal_kiln_apple_t;

// Create/destroy KILN Apple Metal 4 context adopting ggml-metal's MTLDevice & MTLCommandQueue.
ggml_metal_kiln_apple_t ggml_metal_kiln_apple_init(void * mtl_device, void * mtl_queue);
void                    ggml_metal_kiln_apple_free(ggml_metal_kiln_apple_t ctx);
void                    ggml_metal_statequant_release_device(void * mtl_device);

// Query whether embedded Metal 4 KILN kernels are active on this device.
bool ggml_metal_kiln_apple_is_available(ggml_metal_device_t dev);

// Capability predicates used by ggml_metal_device_supports_op().
bool ggml_metal_kiln_apple_supports_mul_mat(ggml_metal_device_t dev, const struct ggml_tensor * op);
bool ggml_metal_kiln_apple_supports_fattn  (ggml_metal_device_t dev, const struct ggml_tensor * op);

// Direct zero-stall dispatch onto ggml-metal's active MTLComputeCommandEncoder.
// Returns true if handled by libkiln_apple, false to fall back to standard ggml-metal.
bool ggml_metal_kiln_apple_mul_mat(
        ggml_metal_device_t         dev,
        ggml_metal_encoder_t        enc,
        const struct ggml_tensor  * op,
        struct ggml_metal_buffer_id bid_w,
        struct ggml_metal_buffer_id bid_x,
        struct ggml_metal_buffer_id bid_dst);

bool ggml_metal_kiln_apple_flute4(
        ggml_metal_device_t         dev,
        ggml_metal_encoder_t        enc,
        const struct ggml_tensor  * op,
        struct ggml_metal_buffer_id bid_p,
        struct ggml_metal_buffer_id bid_s,
        struct ggml_metal_buffer_id bid_lut,
        struct ggml_metal_buffer_id bid_x,
        struct ggml_metal_buffer_id bid_dst,
        int32_t                     group_size);

bool ggml_metal_kiln_apple_qtip(
        ggml_metal_device_t         dev,
        ggml_metal_encoder_t        enc,
        const struct ggml_tensor  * op,
        struct ggml_metal_buffer_id bid_p,
        struct ggml_metal_buffer_id bid_s,
        struct ggml_metal_buffer_id bid_st,
        struct ggml_metal_buffer_id bid_cb,
        struct ggml_metal_buffer_id bid_x,
        struct ggml_metal_buffer_id bid_dst,
        int32_t                     d_in,
        int32_t                     L,
        int32_t                     R,
        int32_t                     group_size);

bool ggml_metal_kiln_apple_fattn_decode(
        ggml_metal_device_t         dev,
        ggml_metal_encoder_t        enc,
        const struct ggml_tensor  * op,
        struct ggml_metal_buffer_id bid_q,
        struct ggml_metal_buffer_id bid_k,
        struct ggml_metal_buffer_id bid_v,
        struct ggml_metal_buffer_id bid_dst,
        float                       scale);

#ifdef __cplusplus
}
#endif
