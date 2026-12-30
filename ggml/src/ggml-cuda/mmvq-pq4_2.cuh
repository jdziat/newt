#pragma once
#include "common.cuh"
#include "common-context.cuh"

void ggml_cuda_mul_mat_pq4_2(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1,
    const ggml_tensor * ids, ggml_tensor * dst);

bool ggml_cuda_mul_mat_pq4_2_grouped(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const float * src1_sorted,
    float * dst_sorted,
    const int32_t * tokens_per_expert,
    int64_t n_experts,
    int64_t ne_sorted);

bool ggml_cuda_mul_mat_id_pq4_2_grouped_gpu_supported(const ggml_tensor * dst, int cc);
bool ggml_cuda_mul_mat_id_pq4_2_grouped_gpu(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    const ggml_tensor * ids,
    ggml_tensor * dst);

bool ggml_cuda_mul_mat_pq4_2_qkv(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * mm_q,
    const ggml_tensor * mm_k,
    const ggml_tensor * mm_v);

bool ggml_cuda_mul_mat_pq4_2_ffn_geglu(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * mm_gate,
    const ggml_tensor * mm_up,
    const ggml_tensor * glu);

bool ggml_cuda_mul_mat_id_pq4_2_swiglu_supported(
    const ggml_tensor * mm_gate,
    const ggml_tensor * mm_up,
    const ggml_tensor * glu,
    int cc);

bool ggml_cuda_mul_mat_id_pq4_2_swiglu(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * mm_gate,
    const ggml_tensor * mm_up,
    const ggml_tensor * glu);

bool ggml_cuda_mul_mat_id_pq4_2_wsum(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * mm_down,
    const ggml_tensor * wsum);

bool ggml_cuda_op_q4x_hc_down_silu_inject_pq4_2(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor         * w_down,
    const ggml_tensor         * xn,
    float                       scale,
    ggml_tensor               * lo_dst,
    const ggml_tensor         * w_inject,
    ggml_tensor               * inj_dst);

bool ggml_cuda_op_q4x_hc_up_gate_mean_pq4_2(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor         * w_up,
    const ggml_tensor         * lo,
    const ggml_tensor         * xn,
    const ggml_tensor         * w_mean,
    ggml_tensor               * dst);

void ggml_cuda_op_get_rows_pq4_2(
    ggml_backend_cuda_context & ctx,
    ggml_tensor               * dst);
