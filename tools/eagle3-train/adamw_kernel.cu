#include "adamw_kernel.h"

#ifdef GGML_USE_CUDA

#include <cstdio>
#include <cmath>

static __global__ void adamw_kernel_f32(
        float * __restrict__ param,
        const float * __restrict__ grad,
        float * __restrict__ m,
        float * __restrict__ v,
        int n, float lr, float beta1, float beta2, float eps, float wd,
        float grad_scale, float bc1, float bc2) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const float g = grad[i] * grad_scale;

    const float mi = beta1 * m[i] + (1.0f - beta1) * g;
    const float vi = beta2 * v[i] + (1.0f - beta2) * g * g;
    m[i] = mi;
    v[i] = vi;

    const float m_hat = mi * bc1;
    const float v_hat = vi * bc2;
    param[i] = param[i] * (1.0f - lr * wd) - lr * m_hat / (sqrtf(v_hat) + eps);
}

void eagle3_adamw_init(eagle3_adamw_param * state, int64_t n, int device) {
    cudaSetDevice(device);
    state->n      = n;
    state->device = device;

    const size_t nbytes = (size_t)n * sizeof(float);
    cudaMalloc(&state->m, nbytes);
    cudaMalloc(&state->v, nbytes);
    cudaMemset(state->m, 0, nbytes);
    cudaMemset(state->v, 0, nbytes);
}

void eagle3_adamw_step(eagle3_adamw_param * state,
                       float * param, const float * grad,
                       float lr, float beta1, float beta2, float eps, float wd,
                       float grad_scale, int iter, cudaStream_t stream) {
    const int n = (int)state->n;
    const int block = 256;
    const int grid  = (n + block - 1) / block;

    // Precompute bias correction terms
    const float bc1 = 1.0f / (1.0f - powf(beta1, (float)iter));
    const float bc2 = 1.0f / (1.0f - powf(beta2, (float)iter));

    adamw_kernel_f32<<<grid, block, 0, stream>>>(
        param, grad, state->m, state->v,
        n, lr, beta1, beta2, eps, wd, grad_scale, bc1, bc2);
}

void eagle3_adamw_free(eagle3_adamw_param * state) {
    if (state->m) { cudaSetDevice(state->device); cudaFree(state->m); state->m = nullptr; }
    if (state->v) { cudaSetDevice(state->device); cudaFree(state->v); state->v = nullptr; }
    state->n = 0;
}

#endif // GGML_USE_CUDA
