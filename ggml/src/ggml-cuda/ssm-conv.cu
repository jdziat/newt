#include "common-context.cuh"
#include "common-launch.cuh"
#include "convert.cuh"
#include "ssm-conv.cuh"
#include "unary.cuh"

// T: the type of the input and the result, the weights and the bias are F32
template <typename T, bool apply_silu, size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv(const T * src0_ptr, const float * src1_ptr,
                                const float * bias_ptr,
                                const int src0_nb0, const int src0_nb1, const int src0_nb2, const int src1_nb1,
                                T * dst_ptr, const int dst_nb0, const int dst_nb1, const int dst_nb2,
                                const int64_t n_t) {
    ggml_cuda_pdl_lc();
    const T     * GGML_CUDA_RESTRICT src0 = src0_ptr;
    const float * GGML_CUDA_RESTRICT src1 = src1_ptr;
    const float * GGML_CUDA_RESTRICT bias = bias_ptr;
    T           * GGML_CUDA_RESTRICT dst  = dst_ptr;
    GGML_UNUSED(src0_nb0);
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const T *     x_block = (const T *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    T *           y_block = (T *) ((char *) dst + bidx * dst_nb2 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(T);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(T);

    float x[d_conv] = { 0.0f };
    float w[d_conv] = { 0.0f };

    ggml_cuda_pdl_sync();
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    for (int64_t i = 0; i < n_t; i++) {
        float sumf = 0.0f;

        if (i == 0) {
            for (size_t j = 0; j < d_conv; j++) {
                x[j] = ggml_cuda_cast<float>(x_block[tid * stride_x + j]);
            }
        } else {
            x[(i - 1) % d_conv] = ggml_cuda_cast<float>(x_block[tid * stride_x + i + d_conv - 1]);
        }

#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x[(i + j) % d_conv] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = ggml_cuda_cast<T>(apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf);
    }
}

template <typename T, bool apply_silu, size_t split_d_inner, size_t d_conv, int64_t split_n_t>
static __global__ void ssm_conv_long_token(const T * __restrict__ src0, const float * __restrict__ src1,
                                           const float * __restrict__ bias,
                                           const int src0_nb0, const int src0_nb1, const int src0_nb2,
                                           const int src1_nb1, T * __restrict__ dst, const int dst_nb0,
                                           const int dst_nb1, const int dst_nb2, const int64_t n_t) {
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;
    const int bidz = blockIdx.z;

    const T *     x_block = (const T *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1 +
                                         bidz * split_n_t * src0_nb0);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    T *           y_block =
        (T *) ((char *) dst + bidx * dst_nb2 + bidz * split_n_t * dst_nb1 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(T);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(T);

    const int64_t local_n_t = min(split_n_t, n_t - bidz * split_n_t);
    const int     n_cols    = d_conv - 1 + split_n_t;

    extern __shared__ float smem[];

    constexpr int load_cols   = d_conv - 1 + split_n_t;
    constexpr int total_elems = split_d_inner * load_cols;
    int row = tid / load_cols;
    int col = tid % load_cols;
#pragma unroll
    for (int idx = 0; idx < total_elems; idx += split_d_inner) {
        if (row < (int)split_d_inner) {
            smem[row * n_cols + col] = ggml_cuda_cast<float>(x_block[row * stride_x + col]);
        }

        col += split_d_inner;
        row += col / load_cols;
        col  = col % load_cols;
        if ((size_t) idx >= total_elems - tid - split_d_inner) {
            break;
        }
    }
    __syncthreads();

    // Load weights into registers (done once, small)
    float w[d_conv] = { 0.0f };
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    // Compute from shared memory
    for (int64_t i = 0; i < local_n_t; i++) {
        float sumf = 0.0f;
#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += smem[tid * n_cols + i + j] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = ggml_cuda_cast<T>(apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf);
    }
}

// the arithmetic of ssm_conv<float, true, ...>, column k of [window | x] is read from where it is stored
template <size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv_state_f32(const ggml_cuda_ssm_conv_state args, const float * w_ptr, const int src1_nb1,
                                          float * dst, const int dst_nb1, const int dst_nb2, const int64_t n_t) {
    ggml_cuda_pdl_lc();
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const int64_t c = (int64_t) bidy * split_d_inner + tid;

    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    const float * w_block = w_ptr + bidy * split_d_inner * stride_w;
    float *       y_block = (float *) ((char *) dst + bidx * dst_nb2) + bidy * split_d_inner;
    const float * s_seq   = args.state + bidx * args.state_ss + c * args.state_sc;
    const float * x_seq   = args.x + bidx * args.x_ss + c;

    float x[d_conv] = { 0.0f };
    float w[d_conv] = { 0.0f };

    ggml_cuda_pdl_sync();
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    // the store can write the columns of the window, read them first
    float win[d_conv - 1];
#pragma unroll
    for (size_t j = 0; j < d_conv - 1; j++) {
        const int64_t jc = args.cols ? args.cols[bidx * args.cols_ss + j] : j;
        win[j] = s_seq[jc * args.state_sj];
    }

    const auto col = [&](const int64_t k) -> float {
        return k < (int64_t) d_conv - 1 ? win[k] : x_seq[(k - ((int64_t) d_conv - 1)) * args.x_st];
    };

    const float b = 0.0f;

    for (int64_t i = 0; i < n_t; i++) {
        float sumf = 0.0f;

        if (i == 0) {
            for (size_t j = 0; j < d_conv; j++) {
                x[j] = col(j);
            }
        } else {
            x[(i - 1) % d_conv] = col(i + d_conv - 1);
        }

#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x[(i + j) % d_conv] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = ggml_cuda_op_silu_single(sumf);
    }

    float *       store = args.store + bidx * args.store_ss + c * args.store_sc;
    const int64_t first = (int64_t) d_conv - 1 + n_t - args.n_dst;
    for (int64_t k = 0; k < args.n_dst; k++) {
        store[k * args.store_sj] = col(first + k);
    }
}

void ggml_cuda_op_ssm_conv_state(ggml_backend_cuda_context & ctx, const ggml_cuda_ssm_conv_state & args, const ggml_tensor * conv_w, ggml_tensor * silu_dst) {
    const int64_t nc  = conv_w->ne[0];
    const int64_t nr  = silu_dst->ne[0];
    const int64_t n_t = silu_dst->ne[1];
    const int64_t n_s = silu_dst->ne[2];

    const int threads = 128;

    GGML_ASSERT(nc == 4 && n_t <= 32 && nr % threads == 0);
    GGML_ASSERT(args.n_dst >= 1 && args.n_dst <= nc - 1 + n_t);
    GGML_ASSERT(conv_w->type == GGML_TYPE_F32 && conv_w->nb[0] == sizeof(float));
    GGML_ASSERT(silu_dst->type == GGML_TYPE_F32 && silu_dst->nb[0] == sizeof(float));

    const dim3 blocks(n_s, nr / threads, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, ctx.stream());
    ggml_cuda_kernel_launch(ssm_conv_state_f32<threads, 4>, launch_params, args, (const float *) conv_w->data, (int) conv_w->nb[1],
                            (float *) silu_dst->data, (int) silu_dst->nb[1], (int) silu_dst->nb[2], n_t);
}

template <typename T, bool apply_silu>
static void ssm_conv_cuda(const T * src0, const float * src1, const float * bias, const int src0_nb0, const int src0_nb1,
                          const int src0_nb2, const int src1_nb1, T * dst, const int dst_nb0, const int dst_nb1,
                          const int dst_nb2, const int64_t nc, const int64_t nr, const int64_t n_t,
                          const int64_t n_s, cudaStream_t stream) {
    const int threads = 128;
    GGML_ASSERT(nr % threads == 0);

    auto launch_kernel = [&](auto NC) {
        constexpr int kNC = decltype(NC)::value;
        if (n_t <= 32) {
            const dim3 blocks(n_s, (nr + threads - 1) / threads, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, stream);
            ggml_cuda_kernel_launch(ssm_conv<T, apply_silu, threads, kNC>, launch_params, src0, src1, bias, src0_nb0, src0_nb1,
                                                                        src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        } else {
            const int64_t split_n_t = 32;
            dim3          blocks(n_s, (nr + threads - 1) / threads, (n_t + split_n_t - 1) / split_n_t);
            const size_t  smem_size = threads * (kNC - 1 + split_n_t) * sizeof(float);
            ssm_conv_long_token<T, apply_silu, threads, kNC, split_n_t><<<blocks, threads, smem_size, stream>>>(
                src0, src1, bias, src0_nb0, src0_nb1, src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        }
    };

    switch (nc) {
        case 2:  launch_kernel(std::integral_constant<int, 2 >{}); break;
        case 3:  launch_kernel(std::integral_constant<int, 3 >{}); break;
        case 4:  launch_kernel(std::integral_constant<int, 4 >{}); break;
        case 5:  launch_kernel(std::integral_constant<int, 5 >{}); break;
        case 7:  launch_kernel(std::integral_constant<int, 7 >{}); break;
        case 9:  launch_kernel(std::integral_constant<int, 9 >{}); break;
        case 15: launch_kernel(std::integral_constant<int, 15>{}); break;
        default: GGML_ABORT("Only support kernel sizes 2, 3, 4, 5, 7, 9, 15 right now.");
    }
}

struct ssm_conv_tree_args {
    int8_t  parents[GGML_TREE_MAX_NODES];
    int32_t n_tree;
    int32_t dil;
};

template <typename T, bool apply_silu, size_t split_d_inner>
static __global__ void ssm_conv_tree_cuda_kernel(
        const T * src0_ptr, const float * src1_ptr, const float * bias_ptr,
        const int src0_nb1, const int src0_nb2, const int src1_nb1,
        T * dst_ptr, const int dst_nb0, const int dst_nb1, const int dst_nb2,
        const int64_t nc, const int64_t nr, const ssm_conv_tree_args tree) {
    ggml_cuda_pdl_lc();
    const T     * GGML_CUDA_RESTRICT src0 = src0_ptr;
    const float * GGML_CUDA_RESTRICT src1 = src1_ptr;
    const float * GGML_CUDA_RESTRICT bias = bias_ptr;
    T           * GGML_CUDA_RESTRICT dst  = dst_ptr;

    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x; // sequence
    const int bidy = blockIdx.y; // channel tile
    const int u    = blockIdx.z; // tree node (0 .. n_tree - 1)
    const int64_t c = (int64_t) bidy * split_d_inner + tid;
    if (c >= nr) {
        return;
    }

    const int n_hist = (int) (nc - 1) * tree.dil;
    int tap_cols[16];
    int cur = u;
    int hist_step = 0;
    for (int tap = (int) nc - 1; tap >= 0; --tap) {
        if (cur >= 0) {
            tap_cols[tap] = n_hist + cur;
        } else {
            const int hidx = n_hist - 1 - hist_step;
            tap_cols[tap] = hidx >= 0 ? hidx : 0;
        }
        if (tap > 0) {
            for (int h = 0; h < tree.dil; ++h) {
                if (cur >= 0) {
                    cur = (int) tree.parents[cur];
                } else {
                    hist_step++;
                }
            }
        }
    }

    const T *     x_row = (const T *) ((const char *) src0 + bidx * src0_nb2 + c * src0_nb1);
    const float * w_row = (const float *) ((const char *) src1 + c * src1_nb1);
    T *           y_out = (T *) ((char *) dst + bidx * dst_nb2 + u * dst_nb1 + c * dst_nb0);

    ggml_cuda_pdl_sync();
    float sumf = bias != nullptr ? bias[c] : 0.0f;
    for (int tap = 0; tap < (int) nc; ++tap) {
        sumf += ggml_cuda_cast<float>(x_row[tap_cols[tap]]) * w_row[tap];
    }
    *y_out = ggml_cuda_cast<T>(apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf);
}

template <typename T, bool apply_silu>
static void ssm_conv_tree_cuda(
        const T * src0, const float * src1, const float * bias,
        const int src0_nb1, const int src0_nb2, const int src1_nb1,
        T * dst, const int dst_nb0, const int dst_nb1, const int dst_nb2,
        const int64_t nc, const int64_t nr, const int64_t n_s,
        const ssm_conv_tree_args & tree, cudaStream_t stream) {
    constexpr int threads = 128;
    GGML_ASSERT(nc >= 1 && nc <= 16);
    GGML_ASSERT(tree.n_tree >= 1 && tree.n_tree <= GGML_TREE_MAX_NODES);
    const dim3 blocks(n_s, (nr + threads - 1) / threads, tree.n_tree);
    const ggml_cuda_kernel_launch_params launch_params(blocks, threads, 0, stream);
    ggml_cuda_kernel_launch(ssm_conv_tree_cuda_kernel<T, apply_silu, threads>, launch_params,
                            src0, src1, bias, src0_nb1, src0_nb2, src1_nb1,
                            dst, dst_nb0, dst_nb1, dst_nb2, nc, nr, tree);
}

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node, ggml_tensor * silu_dst) {
    const struct ggml_tensor * src0 = dst->src[0];  // conv_x
    const struct ggml_tensor * src1 = dst->src[1];  // conv1d.weight
    const bool fuse_bias = bias_add_node != nullptr;
    const bool fuse_silu = silu_dst != nullptr;

    // bias always comes with silu.
    GGML_ASSERT(!fuse_bias || fuse_silu);

    // The bias (when fused) is the non-conv operand of the ADD node.
    const struct ggml_tensor * bias = fuse_bias ? (bias_add_node->src[0] == dst ? bias_add_node->src[1] : bias_add_node->src[0]) : nullptr;

    // When fusing, write to silu_dst (the node downstream references).
    const struct ggml_tensor * out = fuse_silu ? silu_dst : dst;

    const int64_t nc  = src1->ne[0];                // d_conv
    const int64_t nr  = src0->ne[1];                // d_inner
    const int64_t n_t = out->ne[1];                 // tokens per sequence
    const int64_t n_s = out->ne[2];                 // number of sequences in the batch

    GGML_ASSERT(out->ne[0] == nr);
    GGML_ASSERT(src0->nb[0] == ggml_element_size(src0));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src0->nb[1] == src0->ne[0] * ggml_element_size(src0));

    const float * src1_d = (const float *) src1->data;
    const float * bias_d = fuse_bias ? (const float *) bias->data : nullptr;
    cudaStream_t  stream = ctx.stream();

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(out->type == src0->type);
    if (fuse_bias) {
        GGML_ASSERT(bias->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(bias));
        GGML_ASSERT(ggml_nelements(bias) == nr);
    }

    const int32_t tree_meta = ggml_get_op_params_i32(dst, 0);
    const int32_t n_tree    = tree_meta & 0xff;
    const int32_t dil       = ((tree_meta >> 8) & 0xff) > 0 ? ((tree_meta >> 8) & 0xff) : 1;

    auto launch = [&](auto type_tag) {
        using T = decltype(type_tag);
        const T * src0_d = (const T *) src0->data;
        T *       dst_d  = (T *) out->data;
        if (n_tree > 0 && n_tree == n_t) {
            GGML_ASSERT(n_tree <= GGML_TREE_MAX_NODES && nc <= 16);
            GGML_ASSERT(src0->ne[0] >= (nc - 1) * dil + n_tree);
            ssm_conv_tree_args tree = {};
            tree.n_tree = n_tree;
            tree.dil    = dil;
            memcpy(tree.parents, ((const int8_t *) dst->op_params) + 4, (size_t) n_tree);
            if (fuse_silu) {
                ssm_conv_tree_cuda<T, true>(src0_d, src1_d, bias_d, src0->nb[1], src0->nb[2], src1->nb[1],
                                            dst_d, out->nb[0], out->nb[1], out->nb[2], nc, nr, n_s, tree, stream);
            } else {
                ssm_conv_tree_cuda<T, false>(src0_d, src1_d, bias_d, src0->nb[1], src0->nb[2], src1->nb[1],
                                             dst_d, out->nb[0], out->nb[1], out->nb[2], nc, nr, n_s, tree, stream);
            }
            return;
        }
        if (fuse_silu) {
            ssm_conv_cuda<T, true>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                                   out->nb[2], nc, nr, n_t, n_s, stream);
        } else {
            ssm_conv_cuda<T, false>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                                    out->nb[2], nc, nr, n_t, n_s, stream);
        }
    };

    switch (src0->type) {
        case GGML_TYPE_F32:  launch(float{});       break;
        case GGML_TYPE_BF16: launch(nv_bfloat16{}); break;
        default: GGML_ABORT("unsupported type %s", ggml_type_name(src0->type));
    }
}

void ggml_cuda_op_ssm_conv_silu(ggml_backend_cuda_context & ctx, const ggml_tensor * conv_node, ggml_tensor * dst) {
    ggml_cuda_op_ssm_conv(ctx, const_cast<ggml_tensor *>(conv_node), nullptr, dst);
}
