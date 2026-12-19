#include "cross-entropy-loss-chunked.cuh"
#include "common-reduce.cuh"
#include "sum.cuh"

#include <cstdint>
#include <cmath>

// =============================================================================
// Chunked Cross-Entropy Loss — CUDA Implementation
//
// Computes cross-entropy loss without materializing full [vocab_size, seq_len]
// logits. Uses cuBLAS GEMM to compute logits per vocab chunk and custom CUDA
// kernels for online log-sum-exp and loss/gradient computation.
//
// Forward:
//   src[0] = hidden_states  [hidden_dim, seq_len]  F32
//   src[1] = lm_head_weight [hidden_dim, vocab_size] F32
//   src[2] = labels         [seq_len] I32 (sparse: token index or <0 for ignore)
//   dst    = scalar loss F32
//   op_params[0] = chunk_size
//
// Backward:
//   src[0] = grad           scalar F32
//   src[1] = hidden_states  [hidden_dim, seq_len]  F32
//   src[2] = lm_head_weight [hidden_dim, vocab_size] F32
//   src[3] = labels         [seq_len] I32
//   dst    = d_hidden [hidden_dim, seq_len] if grad_target==0
//            d_weight [hidden_dim, vocab_size] if grad_target==1
//   op_params = [chunk_size, grad_target]
// =============================================================================

// --- Kernel: initialize running stats ---
static __global__ void chunked_ce_init_stats(
        float * running_max,
        float * running_sum,
        float * target_logit,
        const int64_t seq_len) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= seq_len) return;
    running_max[i]   = -INFINITY;
    running_sum[i]   = 0.0f;
    target_logit[i]  = 0.0f;
}

// --- Kernel: update running max/sum from one vocab chunk ---
// One warp per token position. Processes chunk_size logits per position.
// logits_chunk layout: column-major [actual_chunk, seq_len], stride = ldc
static __global__ void chunked_ce_update_stats(
        const float * __restrict__ logits_chunk,
        const int32_t * __restrict__ labels,
        float * __restrict__ running_max,
        float * __restrict__ running_sum,
        float * __restrict__ target_logit,
        const int64_t ldc,            // leading dimension of logits_chunk (>= actual_chunk)
        const int64_t actual_chunk,
        const int64_t seq_len,
        const int64_t chunk_start) {  // starting vocab index for this chunk
    const int64_t i = blockIdx.x;     // token position
    if (i >= seq_len) return;

    const float * logits_i = logits_chunk + i * ldc;

    // Find chunk max (warp-parallel)
    float thread_max = -INFINITY;
    for (int64_t j = threadIdx.x; j < actual_chunk; j += WARP_SIZE) {
        thread_max = fmaxf(thread_max, logits_i[j]);
    }
    float chunk_max = warp_reduce_max(thread_max);

    // Compute sum of exp(logit - chunk_max) (warp-parallel)
    float thread_sum = 0.0f;
    for (int64_t j = threadIdx.x; j < actual_chunk; j += WARP_SIZE) {
        thread_sum += expf(logits_i[j] - chunk_max);
    }
    float chunk_sum = warp_reduce_sum(thread_sum);

    if (threadIdx.x == 0) {
        const float old_max = running_max[i];
        const float old_sum = running_sum[i];

        if (chunk_max > old_max) {
            // Rescale previous sum to new max
            running_sum[i] = old_sum * expf(old_max - chunk_max) + chunk_sum;
            running_max[i] = chunk_max;
        } else {
            running_sum[i] = old_sum + chunk_sum * expf(chunk_max - old_max);
        }

        // Save target logit if label falls in this chunk
        const int32_t label = labels[i];
        if (label >= chunk_start && label < chunk_start + actual_chunk) {
            target_logit[i] = logits_i[label - chunk_start];
        }
    }
}

// --- Kernel: compute per-token loss from running stats ---
// loss_i = -(target_logit - running_max - log(running_sum))  for valid labels
// loss_i = 0  for ignored labels (label < 0)
static __global__ void chunked_ce_compute_loss(
        const float * __restrict__ running_max,
        const float * __restrict__ running_sum,
        const float * __restrict__ target_logit,
        const int32_t * __restrict__ labels,
        float * __restrict__ loss_per_token,
        const int64_t seq_len) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= seq_len) return;

    if (labels[i] < 0) {
        loss_per_token[i] = 0.0f;
        return;
    }

    loss_per_token[i] = -(target_logit[i] - running_max[i] - logf(running_sum[i]));
}

// --- Kernel: count valid (non-ignored) labels ---
// Uses warp reduction, one output per block
static __global__ void chunked_ce_count_valid(
        const int32_t * __restrict__ labels,
        int * __restrict__ count_out,
        const int64_t seq_len) {
    int thread_count = 0;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < seq_len;
         i += (int64_t)gridDim.x * blockDim.x) {
        if (labels[i] >= 0) {
            thread_count++;
        }
    }

    // Block-level sum via shared memory
    __shared__ int smem[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int n_warps = blockDim.x / WARP_SIZE;

    int warp_sum = warp_reduce_sum(thread_count);
    if (lane_id == 0) {
        smem[warp_id] = warp_sum;
    }
    __syncthreads();

    if (warp_id == 0) {
        int val = (lane_id < n_warps) ? smem[lane_id] : 0;
        val = warp_reduce_sum(val);
        if (lane_id == 0) {
            atomicAdd(count_out, val);
        }
    }
}

// --- Kernel: divide total loss by n_valid ---
static __global__ void chunked_ce_normalize_loss(
        const float * __restrict__ total_loss,
        const int * __restrict__ n_valid,
        float * __restrict__ dst) {
    int nv = *n_valid;
    if (nv <= 0) nv = 1;
    dst[0] = total_loss[0] / (float)nv;
}

// --- Kernel: compute d_by_n = grad / max(n_valid, 1) on device (avoids host sync) ---
static __global__ void chunked_ce_compute_d_by_n(
        const float * __restrict__ grad,
        const int   * __restrict__ n_valid,
        float       * __restrict__ d_by_n) {
    int n = *n_valid;
    if (n <= 0) n = 1;
    *d_by_n = *grad / (float)n;
}

// --- Kernel: compute softmax gradient for a chunk and store ---
// softmax_grad[j, i] = (exp(logit[j,i] - max[i]) / sum[i])  -  (j+chunk_start == label[i] ? 1 : 0)
// Then scale by d_by_n
// One warp per token position
static __global__ void chunked_ce_softmax_grad(
        const float * __restrict__ logits_chunk,
        const float * __restrict__ running_max,
        const float * __restrict__ running_sum,
        const int32_t * __restrict__ labels,
        float * __restrict__ grad_chunk,        // [actual_chunk, seq_len] column-major
        const float * __restrict__ d_by_n_d,
        const int64_t ldc,
        const int64_t actual_chunk,
        const int64_t seq_len,
        const int64_t chunk_start) {
    const int64_t i = blockIdx.x;  // token position
    if (i >= seq_len) return;

    const float * logits_i = logits_chunk + i * ldc;
    float * grad_i = grad_chunk + i * ldc;

    const int32_t label = labels[i];
    const float max_i = running_max[i];
    const float inv_sum = 1.0f / running_sum[i];
    const float d_by_n = *d_by_n_d;

    // Skip ignored positions (write zeros)
    if (label < 0) {
        for (int64_t j = threadIdx.x; j < actual_chunk; j += WARP_SIZE) {
            grad_i[j] = 0.0f;
        }
        return;
    }

    for (int64_t j = threadIdx.x; j < actual_chunk; j += WARP_SIZE) {
        float s = expf(logits_i[j] - max_i) * inv_sum;
        if ((int64_t)(j + chunk_start) == label) {
            s -= 1.0f;
        }
        grad_i[j] = s * d_by_n;
    }
}

// =============================================================================
// Forward: chunked cross-entropy loss
// =============================================================================
void ggml_cuda_cross_entropy_loss_chunked(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * hidden = dst->src[0];  // [hidden_dim, seq_len]
    const ggml_tensor * weight = dst->src[1];  // [hidden_dim, vocab_size]
    const ggml_tensor * labels = dst->src[2];  // [seq_len] I32

    GGML_ASSERT(hidden->type == GGML_TYPE_F32);
    GGML_ASSERT(weight->type == GGML_TYPE_F32);
    GGML_ASSERT(labels->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(hidden));
    GGML_ASSERT(ggml_is_contiguous(weight));
    GGML_ASSERT(ggml_is_scalar(dst));

    int32_t chunk_size;
    memcpy(&chunk_size, dst->op_params, sizeof(int32_t));

    const int64_t hidden_dim = hidden->ne[0];
    const int64_t seq_len    = hidden->ne[1];
    const int64_t vocab_size = weight->ne[1];

    const float * h_data = (const float *) hidden->data;
    const float * w_data = (const float *) weight->data;
    const int32_t * l_data = (const int32_t *) labels->data;
    float * dst_d = (float *) dst->data;

    cudaStream_t stream = ctx.stream();
    cublasHandle_t cublas_h = ctx.cublas_handle();
    ggml_cuda_pool & pool = ctx.pool();

    // Allocate temporaries
    ggml_cuda_pool_alloc<float> running_max_alloc(pool, seq_len);
    ggml_cuda_pool_alloc<float> running_sum_alloc(pool, seq_len);
    ggml_cuda_pool_alloc<float> target_logit_alloc(pool, seq_len);
    ggml_cuda_pool_alloc<float> logits_chunk_alloc(pool, (int64_t)chunk_size * seq_len);
    ggml_cuda_pool_alloc<float> loss_per_token_alloc(pool, seq_len);
    ggml_cuda_pool_alloc<int>   n_valid_alloc(pool, 1);

    float * running_max   = running_max_alloc.ptr;
    float * running_sum   = running_sum_alloc.ptr;
    float * target_logit  = target_logit_alloc.ptr;
    float * logits_chunk  = logits_chunk_alloc.ptr;
    float * loss_per_token = loss_per_token_alloc.ptr;
    int *   n_valid_d     = n_valid_alloc.ptr;

    // Initialize stats
    {
        const int block = 256;
        const int grid = (seq_len + block - 1) / block;
        chunked_ce_init_stats<<<grid, block, 0, stream>>>(running_max, running_sum, target_logit, seq_len);
    }

    CUBLAS_CHECK(cublasSetStream(cublas_h, stream));

    const float alpha = 1.0f;
    const float beta  = 0.0f;

    // Process vocabulary in chunks
    for (int64_t c = 0; c < vocab_size; c += chunk_size) {
        const int64_t actual_chunk = std::min((int64_t)chunk_size, vocab_size - c);

        // cuBLAS GEMM: logits_chunk [actual_chunk, seq_len] = W_chunk^T @ H
        //   W_chunk = weight + c * hidden_dim, shape [hidden_dim, actual_chunk]
        //   H = hidden, shape [hidden_dim, seq_len]
        //   transA=T, transB=N, m=actual_chunk, n=seq_len, k=hidden_dim
        CUBLAS_CHECK(cublasSgemm(cublas_h,
            CUBLAS_OP_T, CUBLAS_OP_N,
            actual_chunk, seq_len, hidden_dim,
            &alpha,
            w_data + c * hidden_dim, hidden_dim,    // A [hidden_dim, actual_chunk], lda=hidden_dim
            h_data, hidden_dim,                      // B [hidden_dim, seq_len], ldb=hidden_dim
            &beta,
            logits_chunk, chunk_size                 // C [actual_chunk, seq_len], ldc=chunk_size
            ));

        // Update running max/sum — one warp per token position
        chunked_ce_update_stats<<<seq_len, WARP_SIZE, 0, stream>>>(
            logits_chunk, l_data, running_max, running_sum, target_logit,
            chunk_size, actual_chunk, seq_len, c);
    }

    // Compute per-token loss
    {
        const int block = 256;
        const int grid = (seq_len + block - 1) / block;
        chunked_ce_compute_loss<<<grid, block, 0, stream>>>(
            running_max, running_sum, target_logit, l_data, loss_per_token, seq_len);
    }

    // Sum losses
    sum_f32_cuda(pool, loss_per_token, dst_d, seq_len, stream);

    // Count valid tokens and normalize
    CUDA_CHECK(cudaMemsetAsync(n_valid_d, 0, sizeof(int), stream));
    {
        const int block = 256;
        const int grid = std::min((int)((seq_len + block - 1) / block), 128);
        chunked_ce_count_valid<<<grid, block, 0, stream>>>(l_data, n_valid_d, seq_len);
    }
    chunked_ce_normalize_loss<<<1, 1, 0, stream>>>(dst_d, n_valid_d, dst_d);
}

// =============================================================================
// Backward: chunked cross-entropy loss
// =============================================================================
void ggml_cuda_cross_entropy_loss_chunked_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * grad   = dst->src[0];  // scalar
    const ggml_tensor * hidden = dst->src[1];  // [hidden_dim, seq_len]
    const ggml_tensor * weight = dst->src[2];  // [hidden_dim, vocab_size]
    const ggml_tensor * labels = dst->src[3];  // [seq_len] I32

    GGML_ASSERT(hidden->type == GGML_TYPE_F32);
    GGML_ASSERT(weight->type == GGML_TYPE_F32);
    GGML_ASSERT(labels->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(hidden));
    GGML_ASSERT(ggml_is_contiguous(weight));
    GGML_ASSERT(ggml_is_contiguous(dst));

    int32_t op_params[2];
    memcpy(op_params, dst->op_params, sizeof(op_params));
    const int32_t chunk_size  = op_params[0];
    const int32_t grad_target = op_params[1];

    const int64_t hidden_dim = hidden->ne[0];
    const int64_t seq_len    = hidden->ne[1];
    const int64_t vocab_size = weight->ne[1];

    const float * grad_d   = (const float *) grad->data;
    const float * h_data   = (const float *) hidden->data;
    const float * w_data   = (const float *) weight->data;
    const int32_t * l_data = (const int32_t *) labels->data;
    float * dst_d          = (float *) dst->data;

    cudaStream_t stream = ctx.stream();
    cublasHandle_t cublas_h = ctx.cublas_handle();
    ggml_cuda_pool & pool = ctx.pool();

    CUBLAS_CHECK(cublasSetStream(cublas_h, stream));

    // Allocate temporaries for running stats (needed by both targets)
    ggml_cuda_pool_alloc<float> running_max_alloc(pool, seq_len);
    ggml_cuda_pool_alloc<float> running_sum_alloc(pool, seq_len);
    ggml_cuda_pool_alloc<float> target_logit_dummy_alloc(pool, seq_len); // not used in backward but kernel writes to it
    ggml_cuda_pool_alloc<float> logits_chunk_alloc(pool, (int64_t)chunk_size * seq_len);
    ggml_cuda_pool_alloc<int>   n_valid_alloc(pool, 1);
    ggml_cuda_pool_alloc<float> d_by_n_alloc(pool, 1);

    float * running_max      = running_max_alloc.ptr;
    float * running_sum      = running_sum_alloc.ptr;
    float * target_logit_dum = target_logit_dummy_alloc.ptr;
    float * logits_chunk     = logits_chunk_alloc.ptr;
    int *   n_valid_d        = n_valid_alloc.ptr;
    float * d_by_n_d         = d_by_n_alloc.ptr;

    const float alpha = 1.0f;
    const float beta_zero = 0.0f;
    const float beta_one  = 1.0f;

    // --- Pass 1: compute running_max and running_sum (same as forward) ---
    {
        const int block = 256;
        const int grid = (seq_len + block - 1) / block;
        chunked_ce_init_stats<<<grid, block, 0, stream>>>(running_max, running_sum, target_logit_dum, seq_len);
    }

    for (int64_t c = 0; c < vocab_size; c += chunk_size) {
        const int64_t actual_chunk = std::min((int64_t)chunk_size, vocab_size - c);

        CUBLAS_CHECK(cublasSgemm(cublas_h,
            CUBLAS_OP_T, CUBLAS_OP_N,
            actual_chunk, seq_len, hidden_dim,
            &alpha,
            w_data + c * hidden_dim, hidden_dim,
            h_data, hidden_dim,
            &beta_zero,
            logits_chunk, chunk_size
            ));

        chunked_ce_update_stats<<<seq_len, WARP_SIZE, 0, stream>>>(
            logits_chunk, l_data, running_max, running_sum, target_logit_dum,
            chunk_size, actual_chunk, seq_len, c);
    }

    // Count valid tokens for gradient scaling
    CUDA_CHECK(cudaMemsetAsync(n_valid_d, 0, sizeof(int), stream));
    {
        const int block = 256;
        const int grid = std::min((int)((seq_len + block - 1) / block), 128);
        chunked_ce_count_valid<<<grid, block, 0, stream>>>(l_data, n_valid_d, seq_len);
    }

    // Compute d_by_n = grad / max(n_valid, 1) on device (no host sync needed)
    chunked_ce_compute_d_by_n<<<1, 1, 0, stream>>>(grad_d, n_valid_d, d_by_n_d);

    // --- Pass 2: compute softmax gradients per chunk and accumulate into dst ---

    if (grad_target == 0) {
        // ====================================
        // d_hidden_states [hidden_dim, seq_len]
        // ====================================
        // For each chunk: compute softmax_grad, then d_hidden += W_chunk @ softmax_grad

        // Zero d_hidden
        CUDA_CHECK(cudaMemsetAsync(dst_d, 0, hidden_dim * seq_len * sizeof(float), stream));

        for (int64_t c = 0; c < vocab_size; c += chunk_size) {
            const int64_t actual_chunk = std::min((int64_t)chunk_size, vocab_size - c);

            // Recompute logits for this chunk
            CUBLAS_CHECK(cublasSgemm(cublas_h,
                CUBLAS_OP_T, CUBLAS_OP_N,
                actual_chunk, seq_len, hidden_dim,
                &alpha,
                w_data + c * hidden_dim, hidden_dim,
                h_data, hidden_dim,
                &beta_zero,
                logits_chunk, chunk_size
                ));

            // Compute softmax gradient in-place in logits_chunk
            chunked_ce_softmax_grad<<<seq_len, WARP_SIZE, 0, stream>>>(
                logits_chunk, running_max, running_sum, l_data, logits_chunk,
                d_by_n_d, chunk_size, actual_chunk, seq_len, c);

            // Accumulate: d_hidden += W_chunk @ softmax_grad
            // W_chunk [hidden_dim, actual_chunk], softmax_grad [actual_chunk, seq_len]
            // d_hidden [hidden_dim, seq_len]
            // transA=N, transB=N, m=hidden_dim, n=seq_len, k=actual_chunk
            CUBLAS_CHECK(cublasSgemm(cublas_h,
                CUBLAS_OP_N, CUBLAS_OP_N,
                hidden_dim, seq_len, actual_chunk,
                &alpha,
                w_data + c * hidden_dim, hidden_dim,    // A [hidden_dim, actual_chunk]
                logits_chunk, chunk_size,                 // B [actual_chunk, seq_len], ldb=chunk_size
                &beta_one,                                // accumulate
                dst_d, hidden_dim                         // C [hidden_dim, seq_len]
                ));
        }

    } else {
        // ========================================
        // d_lm_head_weight [hidden_dim, vocab_size]
        // ========================================
        // For each chunk: compute softmax_grad, then d_weight_chunk = H @ softmax_grad^T

        for (int64_t c = 0; c < vocab_size; c += chunk_size) {
            const int64_t actual_chunk = std::min((int64_t)chunk_size, vocab_size - c);

            // Recompute logits for this chunk
            CUBLAS_CHECK(cublasSgemm(cublas_h,
                CUBLAS_OP_T, CUBLAS_OP_N,
                actual_chunk, seq_len, hidden_dim,
                &alpha,
                w_data + c * hidden_dim, hidden_dim,
                h_data, hidden_dim,
                &beta_zero,
                logits_chunk, chunk_size
                ));

            // Compute softmax gradient in-place
            chunked_ce_softmax_grad<<<seq_len, WARP_SIZE, 0, stream>>>(
                logits_chunk, running_max, running_sum, l_data, logits_chunk,
                d_by_n_d, chunk_size, actual_chunk, seq_len, c);

            // d_weight_chunk = H @ softmax_grad^T
            // H [hidden_dim, seq_len], softmax_grad [actual_chunk, seq_len]
            // d_weight_chunk [hidden_dim, actual_chunk]
            // We want: C = H @ softmax_grad^T
            // transA=N, transB=T, m=hidden_dim, n=actual_chunk, k=seq_len
            CUBLAS_CHECK(cublasSgemm(cublas_h,
                CUBLAS_OP_N, CUBLAS_OP_T,
                hidden_dim, actual_chunk, seq_len,
                &alpha,
                h_data, hidden_dim,                           // A [hidden_dim, seq_len]
                logits_chunk, chunk_size,                      // B [actual_chunk, seq_len], ldb=chunk_size
                &beta_zero,
                dst_d + c * hidden_dim, hidden_dim            // C [hidden_dim, actual_chunk]
                ));
        }
    }
}
