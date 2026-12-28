#pragma once

#include "common.cuh"

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

struct ggml_cuda_graph_key {
    const void * first_node_ptr = nullptr;
    int          n_nodes        = 0;
    uint64_t     shape_hash     = 0;

    bool operator==(const ggml_cuda_graph_key & other) const noexcept {
        return first_node_ptr == other.first_node_ptr &&
               n_nodes        == other.n_nodes &&
               shape_hash     == other.shape_hash;
    }

    bool operator!=(const ggml_cuda_graph_key & other) const noexcept {
        return !(*this == other);
    }
};

struct ggml_cuda_graph_key_hash {
    size_t operator()(const ggml_cuda_graph_key & k) const noexcept {
        uint64_t h = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(k.first_node_ptr));
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.n_nodes)) * 0x9e3779b97f4a7c15ULL;
        h ^= k.shape_hash + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return static_cast<size_t>(h);
    }
};

#if CUDART_VERSION >= 12000 || defined(GGML_USE_MUSA)
    static const char * cublas_get_error_str(const cublasStatus_t err) {
        return cublasGetStatusString(err);
    }
#else
    static const char * cublas_get_error_str(const cublasStatus_t err) {
        switch (err) {
            case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
            case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
            case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
            case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
            case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
            case CUBLAS_STATUS_MAPPING_ERROR: return "CUBLAS_STATUS_MAPPING_ERROR";
            case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
            case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
            case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
            default: return "unknown error";
        }
    }
#endif // CUDART_VERSION >= 12000

#define CUBLAS_CHECK(err) CUDA_CHECK_GEN(err, CUBLAS_STATUS_SUCCESS, cublas_get_error_str)

#ifdef GGML_USE_NCCL
#define NCCL_CHECK(err) CUDA_CHECK_GEN(err, ncclSuccess, ncclGetErrorString)
#endif // GGML_USE_NCCL

#if !defined(GGML_USE_HIP) && !defined(GGML_CUDA_NO_VMM)
static const char * cu_get_error_str(CUresult err) {
    const char * err_str;
    cuGetErrorString(err, &err_str);
    return err_str;
}
#define CU_CHECK(err) CUDA_CHECK_GEN(err, CUDA_SUCCESS, cu_get_error_str)
#endif

// Checks whether the tensor's base data pointer and higher-dimensional strides are byte-aligned to `alignment` bytes.
static bool ggml_cuda_is_aligned(const ggml_tensor * tensor, const size_t alignment) {
    GGML_ASSERT(tensor != nullptr);
    return (reinterpret_cast<uintptr_t>(tensor->data) % alignment) == 0 &&
           tensor->nb[1] % alignment == 0 &&
           tensor->nb[2] % alignment == 0 &&
           tensor->nb[3] % alignment == 0;
}

static bool ggml_cuda_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

struct ggml_cuda_device_info {
    int device_count;           // number of (possibly virtual) devices exposed to the rest of ggml
    int physical_device_count;  // number of physical CUDA devices actually present

    struct cuda_device_info {
        int     cc;                             // compute capability
        int     nsm;                            // number of streaming multiprocessors
        size_t  smpb;                           // max. shared memory per block
        size_t  smpbo;                          // max. shared memory per block (with opt-in)
        bool    integrated;                     // Device is integrated as opposed to discrete
        enum ggml_backend_dev_type type;        // GPU or IGPU, from cudaDeviceProp::integrated
        bool    vmm;                            // virtual memory support
        size_t  vmm_granularity;                // granularity of virtual memory
        size_t  total_vram;
        int     warp_size;                      // Number of threads in a dispatch
        bool    supports_cooperative_launch;    // whether cooperative launch is supported
        bool    prefer_fp32_acc;                // prefer BF16 inputs with FP32 accumulation for quantized cuBLAS
        int     physical_device;                // backing physical CUDA device for this (virtual) device
        int     physical_share_count;           // number of (virtual) devices sharing this device's physical GPU
        int     virtual_index;                  // index of this (virtual) device among those sharing its physical GPU
    };

    cuda_device_info devices[GGML_CUDA_MAX_DEVICES] = {};

    std::array<float, GGML_CUDA_MAX_DEVICES> default_tensor_split = {};
};

const ggml_cuda_device_info & ggml_cuda_info();

static inline bool ggml_cuda_force_prec_f32() {
    static const bool v = getenv("GGML_CUDA_PREC_F32") != nullptr;
    return v;
}

static inline enum ggml_prec ggml_cuda_mul_mat_prec(const ggml_tensor * dst) {
    if (ggml_cuda_force_prec_f32()) {
        return GGML_PREC_F32;
    }
    return (ggml_prec_get_acc(dst) == GGML_PREC_F32 || ggml_mul_mat_get_exact(dst)) ? GGML_PREC_F32 : GGML_PREC_UNDEFINED;
}

static inline bool ggml_cuda_pdl_enabled(const int dev = -1) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    static const int env_pdl = []() -> int {
        const char * env = std::getenv("LLAMA_CUDA_PDL");
        if (env == nullptr || env[0] == '\0') {
            return 1; // default ON on sm_90+ / sm_120a
        }
        return (std::atoi(env) != 0) ? 1 : 0;
    }();
    if (!env_pdl) {
        return false;
    }
    const int d  = (dev >= 0) ? dev : ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[d].cc;
    return GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= 900;
#else
    GGML_UNUSED(dev);
    return false;
#endif
}

#if defined(__CUDACC__) || defined(__HIPCC__)
template <typename KernelFunc, typename... Args>
static inline void ggml_cuda_launch_kernel_pdl(
        const dim3 & grid, const dim3 & block, size_t smem, cudaStream_t stream,
        KernelFunc kernel, Args &&... args) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    if (ggml_cuda_pdl_enabled()) {
        cudaLaunchAttribute attr = {};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t config = {};
        config.gridDim          = grid;
        config.blockDim         = block;
        config.dynamicSmemBytes = smem;
        config.stream           = stream;
        config.attrs            = &attr;
        config.numAttrs         = 1;
        CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, std::forward<Args>(args)...));
        return;
    }
#endif
    kernel<<<grid, block, smem, stream>>>(std::forward<Args>(args)...);
}
#endif

bool ggml_cuda_pool_debug_enabled();

struct ggml_cuda_pool {
    virtual ~ggml_cuda_pool() = default;

    virtual void * alloc(size_t size, size_t * actual_size) = 0;
    virtual void free(void * ptr, size_t size) = 0;
};

template<typename T>
struct ggml_cuda_pool_alloc {
    ggml_cuda_pool * pool = nullptr;
    T * ptr = nullptr;
    size_t actual_size = 0;

    ggml_cuda_pool_alloc() = default;

    explicit ggml_cuda_pool_alloc(ggml_cuda_pool & pool) : pool(&pool) {
    }

    ggml_cuda_pool_alloc(ggml_cuda_pool & pool, size_t size) : pool(&pool) {
        alloc(size);
    }

    ~ggml_cuda_pool_alloc() {
        if (ptr != nullptr) {
            pool->free(ptr, actual_size);
        }
    }

    // size is in number of elements
    T * alloc(size_t size) {
        GGML_ASSERT(pool != nullptr);
        GGML_ASSERT(ptr == nullptr);
        ptr = (T *) pool->alloc(size * sizeof(T), &this->actual_size);
        return ptr;
    }

    T * alloc(ggml_cuda_pool & pool, size_t size) {
        this->pool = &pool;
        return alloc(size);
    }

    T * get() {
        return ptr;
    }

    ggml_cuda_pool_alloc(const ggml_cuda_pool_alloc &) = delete;
    ggml_cuda_pool_alloc(ggml_cuda_pool_alloc &&) = delete;
    ggml_cuda_pool_alloc& operator=(const ggml_cuda_pool_alloc &) = delete;
    ggml_cuda_pool_alloc& operator=(ggml_cuda_pool_alloc &&) = delete;
};


// backend interface

struct ggml_tensor_extra_gpu {
    void * data_device[GGML_CUDA_MAX_DEVICES]; // 1 pointer for each device for split tensors
    cudaEvent_t events[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS]; // events for synchronizing multiple GPUs
};


#if (defined(GGML_CUDA_USE_GRAPHS) || defined(GGML_HIP_GRAPHS)) || defined(GGML_MUSA_GRAPHS)
#define USE_CUDA_GRAPH
#endif

// defined in graph.cuh
struct ggml_cuda_graph;
struct ggml_cuda_stream_context;

// defined in internal-ops.cuh
struct ggml_cuda_internal_async;

// [TAG_CONVERT_SCRATCH]
// A producer node can also write its output converted to another type, for the matmuls that read it (now: q8_1 rows of a fused RMS_NORM -> MUL for MMVQ).
// graph_optimize reserves the scratch with add_scratch. producer->extra points to the scratch, scratch->extra points back to the producer.
// The producer sets the op_params of the scratch when it writes converted rows. They are cleared at the end of the graph_compute call that wrote them: graph_optimize only sees the producer's split, so the scratch is freed after the last reader in that split and must not be read from a later split or evaluation.
enum ggml_cuda_convert_param {
    GGML_CUDA_CONVERT_PARAM_NROWS = 0, // rows written in the current graph_compute call, 0: none
    GGML_CUDA_CONVERT_PARAM_TYPE  = 1, // ggml_type of the rows
};

// the convert scratch of a producer, or nullptr; only the MUL of a fused RMS_NORM -> MUL has one
static inline ggml_tensor * ggml_cuda_convert_scratch(const ggml_tensor * producer) {
    if (producer->op != GGML_OP_MUL || producer->extra == nullptr) {
        return nullptr;
    }
    ggml_tensor * scratch = (ggml_tensor *) producer->extra;
    GGML_ASSERT(scratch->op == GGML_OP_NONE && scratch->type == GGML_TYPE_I8 && scratch->extra == producer && "extra of a MUL must be its convert scratch");
    return scratch;
}

// Wait until no thread is capturing a CUDA/HIP graph and hold the capture lock until destroyed.
// Must not be acquired by a thread that is already inside a graph capture.
struct ggml_cuda_no_capture_guard {
    bool locked = false;
    explicit ggml_cuda_no_capture_guard(bool enable = true);
    ~ggml_cuda_no_capture_guard();
    ggml_cuda_no_capture_guard(const ggml_cuda_no_capture_guard &) = delete;
    ggml_cuda_no_capture_guard & operator=(const ggml_cuda_no_capture_guard &) = delete;
};

struct ggml_backend_cuda_context {
    int device;
    std::string name;
    cudaEvent_t copy_event = nullptr;

    cudaStream_t streams[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    cublasHandle_t cublas_handles[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    void * cublas_workspaces[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS] = {};
    size_t cublas_workspace_sizes[GGML_CUDA_MAX_DEVICES] = {};
    static constexpr size_t CUBLAS_WORKSPACE_SIZE = 32 * 1024 * 1024;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
    cublasLtHandle_t cublaslt_handles[GGML_CUDA_MAX_DEVICES] = {};
#endif
#if defined(GGML_USE_BLASLT)
    ggml_blaslt_handle_t blaslt_handles[GGML_CUDA_MAX_DEVICES]    = {};
    void *               blaslt_workspaces[GGML_CUDA_MAX_DEVICES] = {};
    float *              blaslt_d_zeros[GGML_CUDA_MAX_DEVICES]    = {};
#endif

    // Pre-allocated temp buffer for fused LoRA matmul
    float * lora_tmp_buf = nullptr;
    size_t  lora_tmp_size = 0;

    float * get_lora_tmp(size_t needed_bytes, cudaStream_t s) {
        if (needed_bytes > lora_tmp_size) {
            if (lora_tmp_buf) { CUDA_CHECK(cudaFree(lora_tmp_buf)); }
            lora_tmp_size = std::max(needed_bytes, (size_t)(1 << 20));
            CUDA_CHECK(cudaMalloc(&lora_tmp_buf, lora_tmp_size));
        }
        GGML_UNUSED(s);
        return lora_tmp_buf;
    }

    // Pre-allocated FWHT buffer for TQ4_0 activation rotation in mmq
    float * fwht_tmp_buf = nullptr;
    size_t  fwht_tmp_size = 0;

    float * get_fwht_tmp(size_t needed_bytes) {
        if (needed_bytes > fwht_tmp_size) {
            if (fwht_tmp_buf) { CUDA_CHECK(cudaFree(fwht_tmp_buf)); }
            fwht_tmp_size = std::max(needed_bytes, (size_t)(512 << 20));
            CUDA_CHECK(cudaMalloc(&fwht_tmp_buf, fwht_tmp_size));
        }
        return fwht_tmp_buf;
    }

    // Persistent activation Q8_1 quantization cache across consecutive MUL_MAT ops sharing src1
    bool   in_graph_capture = false;
    void * q8_1_cache_buf   = nullptr;
    size_t q8_1_cache_cap   = 0;
    void * moe_mega_scratch_buf[GGML_CUDA_MAX_STREAMS] = {};
    size_t moe_mega_scratch_cap[GGML_CUDA_MAX_STREAMS] = {};

    void * get_moe_mega_scratch_buf(size_t needed_bytes, bool stream_capturing = false) {
        if (needed_bytes == 0 || curr_stream_no < 0 || curr_stream_no >= GGML_CUDA_MAX_STREAMS) {
            return nullptr;
        }
        void * & buf = moe_mega_scratch_buf[curr_stream_no];
        size_t & cap = moe_mega_scratch_cap[curr_stream_no];
        if (needed_bytes > cap) {
            if (in_graph_capture || stream_capturing) {
                return nullptr;
            }
#ifdef USE_CUDA_GRAPH
            if (buf != nullptr && any_cuda_graph_has_instance()) {
                return nullptr;
            }
#endif
            ggml_cuda_set_device(device);
            if (buf != nullptr) {
                const cudaError_t free_err = cudaFree(buf);
                if (free_err != cudaSuccess) {
                    (void) cudaGetLastError();
                    GGML_LOG_WARN("%s: cudaFree failed (%s); preserving existing scratch buffer\n",
                            __func__, cudaGetErrorString(free_err));
                    return nullptr;
                }
                buf = nullptr;
                cap = 0;
            }
            void * ptr = nullptr;
            if (cudaMalloc(&ptr, needed_bytes) != cudaSuccess) {
                (void) cudaGetLastError();
                return nullptr;
            }
            buf = ptr;
            cap = needed_bytes;
        }
        return buf;
    }

    struct q8_1_cache_key {
        bool         valid      = false;
        const void * src1_data  = nullptr;
        uintptr_t    base_start = 0;
        uintptr_t    base_end   = 0;
        int64_t      ne10       = 0;
        int64_t      ne11       = 0;
        int64_t      ne12       = 0;
        int64_t      ne13       = 0;
        int64_t      s11        = 0;
        int64_t      s12        = 0;
        int64_t      s13        = 0;
        int          mode       = -1; // 0 = mmvq row_q8_1, 1+ds_layout = mmq q8_1
    } q8_1_cache;

    void invalidate_q8_1_cache() {
        q8_1_cache.valid = false;
    }

    void invalidate_q8_1_if_overlaps(const ggml_tensor * t) {
        if (!q8_1_cache.valid || !t || !t->data) {
            return;
        }
        const ggml_tensor * base = t->view_src ? t->view_src : t;
        const uintptr_t s = (uintptr_t) base->data;
        const uintptr_t e = s + ggml_nbytes(base);
        if (s < q8_1_cache.base_end && q8_1_cache.base_start < e) {
            q8_1_cache.valid = false;
        }
    }

    void * get_q8_1_cache_buf(size_t needed_bytes) {
        static constexpr size_t MAX_Q8_1_CACHE_BYTES = 32ULL << 20; // 32 MiB cap
        if (curr_stream_no != 0 || needed_bytes == 0 || needed_bytes > MAX_Q8_1_CACHE_BYTES) {
            return nullptr;
        }
        if (needed_bytes > q8_1_cache_cap) {
            if (in_graph_capture) {
                return nullptr;
            }
#ifdef USE_CUDA_GRAPH
            if (q8_1_cache_buf != nullptr && any_cuda_graph_has_instance()) {
                return nullptr;
            }
#endif
            if (q8_1_cache_buf != nullptr) {
                CUDA_CHECK(cudaFree(q8_1_cache_buf));
                q8_1_cache_buf = nullptr;
                q8_1_cache_cap = 0;
            }
            const size_t alloc_bytes = std::max(needed_bytes, (size_t) (4ULL << 20));
            CUDA_CHECK(cudaMalloc(&q8_1_cache_buf, alloc_bytes));
            q8_1_cache_cap = alloc_bytes;
        }
        return q8_1_cache_buf;
    }

    int curr_stream_no = 0;

    // [TAG_CONVERT_SCRATCH] convert scratches written in the current graph_compute call
    std::vector<ggml_tensor *> convert_written;

    // at the producer: nrows rows of type were written to the scratch
    void convert_scratch_set(ggml_tensor * scratch, const int64_t nrows, const ggml_type type) {
        GGML_ASSERT(nrows > 0 && nrows <= INT32_MAX);
        ggml_set_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_NROWS, (int32_t) nrows);
        ggml_set_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_TYPE,  (int32_t) type);
        convert_written.push_back(scratch);
    }

    // at the end of graph_compute: the rows are not valid outside the call that wrote them
    void convert_scratch_clear() {
        for (ggml_tensor * scratch : convert_written) {
            memset(scratch->op_params, 0, sizeof(scratch->op_params));
        }
        convert_written.clear();
    }

#ifdef USE_CUDA_GRAPH
    // Map from (first_node_ptr, n_nodes, shape_hash) to cuda_graph - supports both split CPU/GPU
    // graphs and multi-batch-size caching (e.g. variable-length speculative decode)
    std::unordered_map<ggml_cuda_graph_key, std::unique_ptr<ggml_cuda_graph>, ggml_cuda_graph_key_hash> cuda_graphs;

    int64_t next_graph_eviction_time = 0;
    int64_t last_graph_use_time = 0;

    // defined in ggml-cuda.cu, which includes graph.cuh
    ggml_cuda_graph * cuda_graph(const ggml_cuda_graph_key & key, int64_t time_now = ggml_time_us());

    // Check if any CUDA graph is enabled for this context (used by kernels that need to know
    // if graphs are in use without having access to the specific graph key)
    bool any_cuda_graph_enabled() const;

    // Check if any CUDA graph has an instance for this context
    bool any_cuda_graph_has_instance() const;
#endif // USE_CUDA_GRAPH

    explicit ggml_backend_cuda_context(int device);

    std::unique_ptr<ggml_cuda_stream_context> concurrent_stream_context;
    std::unique_ptr<ggml_cuda_internal_async> internal_async;

    ~ggml_backend_cuda_context();

    cudaStream_t stream(int device, int stream) {
        if (streams[device][stream] == nullptr) {
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaStreamCreateWithFlags(&streams[device][stream], cudaStreamNonBlocking));
        }
        return streams[device][stream];
    }

    cudaStream_t stream() { return stream(device, curr_stream_no); }

    ggml_cuda_stream_context & stream_context() { return *concurrent_stream_context; }

    cublasHandle_t cublas_handle(int dev) {
        if (cublas_handles[dev][curr_stream_no] == nullptr) {
            ggml_cuda_no_capture_guard guard(!in_graph_capture);
            ggml_cuda_set_device(dev);
            CUBLAS_CHECK(cublasCreate(&cublas_handles[dev][curr_stream_no]));
            CUBLAS_CHECK(cublasSetMathMode(cublas_handles[dev][curr_stream_no], CUBLAS_TF32_TENSOR_OP_MATH));
            CUBLAS_CHECK(cublasSetStream(cublas_handles[dev][curr_stream_no], stream(dev, curr_stream_no)));
#if (defined(GGML_USE_HIP) && HIP_VERSION >= 70000000) || (!defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && (CUBLAS_VER_MAJOR > 11 || (CUBLAS_VER_MAJOR == 11 && CUBLAS_VER_MINOR >= 2)))
            if (cublas_workspace_sizes[dev] == 0) {
#if defined(GGML_USE_HIP)
                cublas_workspace_sizes[dev] = 32 * 1024 * 1024;
#else
                const int cc = ggml_cuda_info().devices[dev].cc;
                cublas_workspace_sizes[dev] = (cc >= GGML_CUDA_CC_HOPPER) ? 32 * 1024 * 1024 : 4 * 1024 * 1024;
#endif
            }
            CUDA_CHECK(cudaMalloc(&cublas_workspaces[dev][curr_stream_no], cublas_workspace_sizes[dev]));
            CUBLAS_CHECK(cublasSetWorkspace(cublas_handles[dev][curr_stream_no], cublas_workspaces[dev][curr_stream_no], cublas_workspace_sizes[dev]));
#endif
        }
        return cublas_handles[dev][curr_stream_no];
    }

    cublasHandle_t cublas_handle() {
        return cublas_handle(device);
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
    cublasLtHandle_t cublaslt_handle() {
        if (cublaslt_handles[device] == nullptr) {
            ggml_cuda_no_capture_guard guard(!in_graph_capture);
            ggml_cuda_set_device(device);
            CUBLAS_CHECK(cublasLtCreate(&cublaslt_handles[device]));
        }
        return cublaslt_handles[device];
    }
#endif

#if defined(GGML_USE_BLASLT)
    ggml_blaslt_handle_t blaslt_handle(int dev) {
        if (blaslt_handles[dev] == nullptr || blaslt_workspaces[dev] == nullptr || blaslt_d_zeros[dev] == nullptr) {
            ggml_cuda_no_capture_guard guard(!in_graph_capture);
            if (blaslt_handles[dev] == nullptr) {
                ggml_cuda_set_device(dev);
#if defined(GGML_USE_HIPBLASLT)
                CUBLAS_CHECK(hipblasLtCreate(&blaslt_handles[dev]));
#else
                CUBLAS_CHECK(cublasLtCreate(&blaslt_handles[dev]));
#endif
            }
            if (blaslt_workspaces[dev] == nullptr) {
                ggml_cuda_set_device(dev);
                CUDA_CHECK(cudaMalloc(&blaslt_workspaces[dev], CUBLAS_WORKSPACE_SIZE));
            }
            if (blaslt_d_zeros[dev] == nullptr) {
                ggml_cuda_set_device(dev);
                CUDA_CHECK(cudaMalloc(&blaslt_d_zeros[dev], sizeof(float)));
                cudaStream_t s = stream(dev, 0);
                CUDA_CHECK(cudaMemsetAsync(blaslt_d_zeros[dev], 0, sizeof(float), s));
                CUDA_CHECK(cudaStreamSynchronize(s));
            }
        }
        return blaslt_handles[dev];
    }

    ggml_blaslt_handle_t blaslt_handle() {
        return blaslt_handle(device);
    }

    void * blaslt_workspace(int dev) {
        (void) blaslt_handle(dev);
        return blaslt_workspaces[dev];
    }

    const float * blaslt_d_zero(int dev) {
        (void) blaslt_handle(dev);
        return blaslt_d_zeros[dev];
    }
#endif

    // pool
    std::unique_ptr<ggml_cuda_pool> pools[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_STREAMS];

    static std::unique_ptr<ggml_cuda_pool> new_pool_for_device(ggml_backend_cuda_context & ctx, int device, int stream_no);

    ggml_cuda_pool & pool(int device) {
        if (pools[device][curr_stream_no] == nullptr) {
            pools[device][curr_stream_no] = new_pool_for_device(*this, device, curr_stream_no);
        }
        return *pools[device][curr_stream_no];
    }

    ggml_cuda_pool & pool() {
        return pool(device);
    }
};
