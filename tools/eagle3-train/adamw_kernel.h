#pragma once

#ifdef GGML_USE_CUDA

#include <cuda_runtime.h>
#include <cstdint>

struct eagle3_adamw_param {
    float *   m;       // first moment (GPU device pointer)
    float *   v;       // second moment (GPU device pointer)
    int64_t   n;       // number of elements
    int       device;  // CUDA device id
};

// Allocate m and v buffers on the specified CUDA device, zero-initialized
void eagle3_adamw_init(eagle3_adamw_param * state, int64_t n, int device);

// Launch AdamW kernel on the given stream.
// grad_scale: multiply gradients by this value (2.0 to compensate opt_period=2)
void eagle3_adamw_step(eagle3_adamw_param * state,
                       float * param, const float * grad,
                       float lr, float beta1, float beta2, float eps, float wd,
                       float grad_scale, int iter, cudaStream_t stream);

// Free m and v buffers
void eagle3_adamw_free(eagle3_adamw_param * state);

#endif // GGML_USE_CUDA
