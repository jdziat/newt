// Self-contained test: compare block_q8_1 (working) vs block_q8_1_mmq (broken) for PQ4_0
// Replicates the EXACT data flow of both paths and pinpoints where they diverge.
//
// Build on Blackwell:
//   nvcc -O2 --gpu-architecture=sm_120 -I. tools/test-pq4-mmq-q8.cu -o build/test-pq4-mmq-q8
// Run:
//   ./build/test-pq4-mmq-q8

#include <cstdio>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <cuda_fp16.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml/src/ggml-common.h"

// ============ CPU helpers ============

static void fwht_cpu(float *x, int n) {
    for (int s = 1; s < n; s <<= 1)
        for (int i = 0; i < n; i += 2*s)
            for (int j = 0; j < s; j++) {
                float a = x[i+j], b = x[i+j+s];
                x[i+j] = a + b; x[i+j+s] = a - b;
            }
    float inv = 1.0f / sqrtf((float)n);
    for (int j = 0; j < n; j++) x[j] *= inv;
}

// ============ GPU FWHT (from fwht.cu) ============

static __global__ void fwht_128_kernel(float * __restrict__ data, const int64_t n) {
    __shared__ float smem[128];
    const int64_t block_start = (int64_t)blockIdx.x * 128;
    const int tid = threadIdx.x;
    if (block_start + tid < n) smem[tid] = data[block_start + tid]; else smem[tid] = 0.0f;
    __syncthreads();
    for (int s = 1; s < 128; s <<= 1) {
        if (tid < 64) {
            int i = (tid / s) * (2 * s) + (tid % s);
            float a = smem[i], b = smem[i + s];
            smem[i] = a + b; smem[i + s] = a - b;
        }
        __syncthreads();
    }
    if (block_start + tid < n) data[block_start + tid] = smem[tid] * 0.088388347648318f;
}

// ============ Reproduce quantize_mmq_q8_1<D4> kernel ============

// block_q8_1_mmq: d4[4] (4 floats) + qs[128] (128 int8)
struct block_q8_1_mmq_t {
    float d4[4];       // one scale per 32-element sub-block
    int8_t qs[128];    // 128 quantized values
};
static_assert(sizeof(block_q8_1_mmq_t) == 16 + 128, "wrong size");

// Minimal reproduction of quantize_mmq_q8_1<D4>
// Each thread processes 4 elements. 32 threads per 128-element block.
// Grid: (ne1, ne0/(4*32), ne2*ne3)  — we use ne1=1, ne2=ne3=1
static __global__ void quantize_mmq_q8_1_d4(
    const float * __restrict__ x,
    block_q8_1_mmq_t * __restrict__ y,
    const int ne00, const int ne0) {

    const int i0 = (blockDim.x * blockIdx.y + threadIdx.x) * 4;
    if (i0 >= ne0) return;

    const int i1 = blockIdx.x; // token index

    // block_q8_1_mmq index: 128-element blocks, token-interleaved
    const int ne1 = gridDim.x;
    const int ib = (i0 / 128) * ne1 + i1;
    const int iqs = i0 % 128;

    // Load 4 floats
    float4 xi;
    if (i0 < ne00) {
        const float4 *x4 = (const float4 *)x;
        xi = x4[(i1 * ne0 + i0) / 4];  // contiguous layout: token * ne0 + element
    } else {
        xi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    // D4: vals_per_scale=32. Reduce amax across 8 threads (32 elements).
    float amax = fabsf(xi.x);
    amax = fmaxf(amax, fabsf(xi.y));
    amax = fmaxf(amax, fabsf(xi.z));
    amax = fmaxf(amax, fabsf(xi.w));

    for (int offset = 4; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, 32));
    }

    const float d_inv = 127.0f / amax;
    char4 q;
    q.x = (int8_t)roundf(xi.x * d_inv);
    q.y = (int8_t)roundf(xi.y * d_inv);
    q.z = (int8_t)roundf(xi.z * d_inv);
    q.w = (int8_t)roundf(xi.w * d_inv);

    // Write qs
    ((char4 *)y[ib].qs)[iqs/4] = q;

    // Write scale: D4 layout — iqs%32==0 writes d4[iqs/32]
    if (iqs % 32 == 0) {
        y[ib].d4[iqs / 32] = 1.0f / d_inv;
    }
}

// ============ Standard Q8_1 quantize (for comparison) ============

static __global__ void quantize_q8_1_simple(
    const float * __restrict__ x,
    block_q8_1 * __restrict__ y,
    const int ne0) {

    const int i0 = (blockDim.x * blockIdx.x + threadIdx.x);
    if (i0 >= ne0) return;

    const int ib = i0 / QK8_1;
    const int iqs = i0 % QK8_1;

    float val = x[i0];

    // Reduce amax across 32 threads
    float amax = fabsf(val);
    for (int mask = 16; mask > 0; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, mask));
    }

    float sum = val;
    for (int mask = 16; mask > 0; mask >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFF, sum, mask);
    }

    const float d = amax / 127.0f;
    const float id = d ? 1.0f / d : 0.0f;
    y[ib].qs[iqs] = (int8_t)roundf(val * id);
    if (iqs == 0) y[ib].ds = make_half2(d, d * sum);
}

// ============ Main test ============

int main() {
    const int K = 5120;  // hidden dim
    const int NTOKENS = 1;

    // Load actual PQ4_0 weights from model
    block_pq4_0 h_pq4[K/32];
    FILE *fp = fopen("/path/to/models/Qwen3-14B-PQ4_0.gguf", "rb");
    if (!fp) { printf("Can't open model\n"); return 1; }
    fseek(fp, 1676759712, SEEK_SET);  // blk.0.attn_q.weight
    fread(h_pq4, 1, sizeof(h_pq4), fp);
    fclose(fp);

    // Create activation
    float h_act[K];
    srand(42);
    for (int i = 0; i < K; i++) h_act[i] = ((float)rand()/RAND_MAX - 0.5f) * 2.0f;

    // ============ PATH A: Standard Q8_1 (known working) ============
    // FWHT activation on CPU
    float h_act_rot[K];
    memcpy(h_act_rot, h_act, sizeof(h_act));
    for (int g = 0; g < K/128; g++) fwht_cpu(h_act_rot + g*128, 128);

    // Standard Q8_1 quantize on GPU
    float *d_act_rot;
    cudaMalloc(&d_act_rot, K * sizeof(float));
    cudaMemcpy(d_act_rot, h_act_rot, K * sizeof(float), cudaMemcpyHostToDevice);

    block_q8_1 *d_q8_std;
    cudaMalloc(&d_q8_std, (K/32) * sizeof(block_q8_1));
    quantize_q8_1_simple<<<K/32, 32>>>(d_act_rot, d_q8_std, K);

    // Read back standard Q8_1
    block_q8_1 h_q8_std[K/32];
    cudaMemcpy(h_q8_std, d_q8_std, sizeof(h_q8_std), cudaMemcpyDeviceToHost);

    // Compute dot product with standard Q8_1
    float dot_std = 0;
    for (int b = 0; b < K/32; b++) {
        float dr = __half2float(h_pq4[b].dr);
        float d_q8 = __low2float(h_q8_std[b].ds);
        int32_t isum = 0;
        for (int j = 0; j < 16; j++) {
            uint8_t qb = h_pq4[b].qs[j];
            int8_t w0 = (int8_t)((int)(qb & 0xF) - 8);
            int8_t w1 = (int8_t)((int)(qb >> 4) - 8);
            isum += (int32_t)w0 * (int32_t)h_q8_std[b].qs[2*j];
            isum += (int32_t)w1 * (int32_t)h_q8_std[b].qs[2*j+1];
        }
        dot_std += (float)isum * dr * d_q8;
    }

    // ============ PATH B: MMQ Q8_1 (broken path) ============
    // FWHT activation on GPU
    float *d_act2;
    cudaMalloc(&d_act2, K * sizeof(float));
    cudaMemcpy(d_act2, h_act, K * sizeof(float), cudaMemcpyHostToDevice);
    fwht_128_kernel<<<K/128, 128>>>(d_act2, K);

    // Verify GPU FWHT matches CPU
    float h_act_rot_gpu[K];
    cudaMemcpy(h_act_rot_gpu, d_act2, K * sizeof(float), cudaMemcpyDeviceToHost);
    float fwht_max_diff = 0;
    for (int i = 0; i < K; i++) {
        float diff = fabsf(h_act_rot[i] - h_act_rot_gpu[i]);
        if (diff > fwht_max_diff) fwht_max_diff = diff;
    }
    printf("GPU vs CPU FWHT max diff: %.9f\n", fwht_max_diff);

    // MMQ Q8_1 quantize on GPU
    int ne0_padded = ((K + 511) / 512) * 512;
    int n_mmq_blocks = ne0_padded / 128;
    block_q8_1_mmq_t *d_q8_mmq;
    cudaMalloc(&d_q8_mmq, n_mmq_blocks * sizeof(block_q8_1_mmq_t));
    cudaMemset(d_q8_mmq, 0, n_mmq_blocks * sizeof(block_q8_1_mmq_t));

    // Grid: (ne1=1, ne0/(4*block_size), 1)
    const int block_size = 32;
    const int grid_y = (ne0_padded + 4*block_size - 1) / (4*block_size);
    quantize_mmq_q8_1_d4<<<dim3(1, grid_y, 1), block_size>>>(d_act2, d_q8_mmq, K, ne0_padded);
    cudaDeviceSynchronize();

    // Read back MMQ Q8_1
    block_q8_1_mmq_t *h_q8_mmq = new block_q8_1_mmq_t[n_mmq_blocks];
    cudaMemcpy(h_q8_mmq, d_q8_mmq, n_mmq_blocks * sizeof(block_q8_1_mmq_t), cudaMemcpyDeviceToHost);

    // ============ Compare Q8_1 values ============
    printf("\n=== Q8_1 comparison (first 128 elements = first MMQ block) ===\n");
    printf("Standard Q8_1 scales: d[0]=%.6f d[1]=%.6f d[2]=%.6f d[3]=%.6f\n",
        __low2float(h_q8_std[0].ds), __low2float(h_q8_std[1].ds),
        __low2float(h_q8_std[2].ds), __low2float(h_q8_std[3].ds));
    printf("MMQ Q8_1 scales:      d[0]=%.6f d[1]=%.6f d[2]=%.6f d[3]=%.6f\n",
        h_q8_mmq[0].d4[0], h_q8_mmq[0].d4[1], h_q8_mmq[0].d4[2], h_q8_mmq[0].d4[3]);

    // Compare qs values
    int qs_mismatches = 0;
    for (int b = 0; b < K/128; b++) {
        for (int sub = 0; sub < 4; sub++) {
            for (int j = 0; j < 32; j++) {
                int8_t std_val = h_q8_std[b*4+sub].qs[j];
                int8_t mmq_val = h_q8_mmq[b].qs[sub*32+j];
                if (std_val != mmq_val) qs_mismatches++;
            }
        }
    }
    printf("Q8_1 qs mismatches: %d / %d\n", qs_mismatches, K);

    printf("\nFirst 8 qs (standard): ");
    for (int j = 0; j < 8; j++) printf("%4d ", h_q8_std[0].qs[j]);
    printf("\nFirst 8 qs (MMQ):      ");
    for (int j = 0; j < 8; j++) printf("%4d ", h_q8_mmq[0].qs[j]);
    printf("\n");

    // ============ Compute dot product with MMQ Q8_1 ============
    // Simulate what the mmq vec_dot D4 does:
    // For each K tile (32 elements):
    //   dA = weight scale (from x_df)
    //   dB = activation scale (from y_df = d4[k/32])
    //   sum += dp4a(w_tile, a_tile) * dA * dB
    float dot_mmq = 0;
    for (int b = 0; b < K/128; b++) {
        for (int sub = 0; sub < 4; sub++) {
            float dr = __half2float(h_pq4[b*4+sub].dr);
            float d_q8 = h_q8_mmq[b].d4[sub];

            int32_t isum = 0;
            for (int j = 0; j < 16; j++) {
                uint8_t qb = h_pq4[b*4+sub].qs[j];
                int8_t w0 = (int8_t)((int)(qb & 0xF) - 8);
                int8_t w1 = (int8_t)((int)(qb >> 4) - 8);
                isum += (int32_t)w0 * (int32_t)h_q8_mmq[b].qs[sub*32 + 2*j];
                isum += (int32_t)w1 * (int32_t)h_q8_mmq[b].qs[sub*32 + 2*j + 1];
            }
            dot_mmq += (float)isum * dr * d_q8;
        }
    }

    // ============ Reference: float spatial-domain dot ============
    float dot_ref = 0;
    for (int g = 0; g < K/128; g++) {
        float dr = __half2float(h_pq4[g*4].dr);
        float buf[128];
        for (int s = 0; s < 4; s++) for (int j = 0; j < 16; j++) {
            buf[s*32+2*j]   = (float)((int)(h_pq4[g*4+s].qs[j] & 0xF) - 8);
            buf[s*32+2*j+1] = (float)((int)(h_pq4[g*4+s].qs[j] >> 4) - 8);
        }
        fwht_cpu(buf, 128);
        for (int j = 0; j < 128; j++) dot_ref += buf[j] * dr * h_act[g*128+j];
    }

    // ============ Results ============
    printf("\n=== Dot product results ===\n");
    printf("Reference (float spatial):     %12.6f\n", dot_ref);
    printf("Standard Q8_1 (working path):  %12.6f  err=%.6f (%.4f%%)\n",
        dot_std, fabsf(dot_std-dot_ref), fabsf(dot_std-dot_ref)/fabsf(dot_ref)*100);
    printf("MMQ Q8_1 (broken path):        %12.6f  err=%.6f (%.4f%%)\n",
        dot_mmq, fabsf(dot_mmq-dot_ref), fabsf(dot_mmq-dot_ref)/fabsf(dot_ref)*100);
    printf("Std vs MMQ diff:               %12.6f\n", fabsf(dot_std - dot_mmq));

    delete[] h_q8_mmq;
    cudaFree(d_act_rot); cudaFree(d_q8_std);
    cudaFree(d_act2); cudaFree(d_q8_mmq);
    return 0;
}
