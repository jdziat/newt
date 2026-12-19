#include "ggml-cuda.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "../ggml-opt-step.h"

#include "ggml-cuda/common.cuh"
#include "ggml-cuda/blaslt.cuh"
#include "ggml-cuda/mmid.cuh"
#include "ggml-cuda/acc.cuh"
#include "ggml-cuda/add-id.cuh"
#include "ggml-cuda/add-scaled.cuh"
#include "ggml-cuda/arange.cuh"
#include "ggml-cuda/argmax.cuh"
#include "ggml-cuda/argsort.cuh"
#include "ggml-cuda/binbcast.cuh"
#include "ggml-cuda/clamp.cuh"
#include "ggml-cuda/concat.cuh"
#include "ggml-cuda/conv-transpose-1d.cuh"
#include "ggml-cuda/conv2d.cuh"
#include "ggml-cuda/conv2d-dw.cuh"
#include "ggml-cuda/conv2d-transpose.cuh"
#include "ggml-cuda/convert.cuh"
#include "ggml-cuda/count-equal.cuh"
#include "ggml-cuda/cpy.cuh"
#include "ggml-cuda/cross-entropy-loss.cuh"
#include "ggml-cuda/cross-entropy-loss-chunked.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/diagmask.cuh"
#include "ggml-cuda/diag.cuh"
#include "ggml-cuda/fattn.cuh"
#include "ggml-cuda/fattn-back.cuh"
#include "ggml-cuda/getrows.cuh"
#include "ggml-cuda/im2col.cuh"
#include "ggml-cuda/mmf.cuh"
#include "ggml-cuda/mmq.cuh"
#include "ggml-cuda/mmvf.cuh"
#include "ggml-cuda/mmvq.cuh"
#include "ggml-cuda/mmvq-pq4.cuh"
#include "ggml-cuda/mmvq-pq4_1.cuh"
#include "ggml-cuda/norm.cuh"
#include "ggml-cuda/opt-step-adamw.cuh"
#include "ggml-cuda/opt-step-ex.cuh"
#include "ggml-cuda/opt-step-sgd.cuh"
#include "ggml-cuda/out-prod.cuh"
#include "ggml-cuda/mul-mat-id-back-w.cuh"
#include "ggml-cuda/mul-mat-id-back-x.cuh"
#include "ggml-cuda/pad.cuh"
#include "ggml-cuda/pool2d.cuh"
#include "ggml-cuda/quantize.cuh"
#include "ggml-cuda/rope.cuh"
#include "ggml-cuda/roll.cuh"
#include "ggml-cuda/scale.cuh"
#include "ggml-cuda/softcap.cuh"
#include "ggml-cuda/softmax.cuh"
#include "ggml-cuda/sparse-attn.cuh"
#include "ggml-cuda/sketch-topk.cuh"
#include "ggml-cuda/ssm-conv.cuh"
#include "ggml-cuda/ssm-scan.cuh"
#include "ggml-cuda/sum.cuh"
#include "ggml-cuda/sumrows.cuh"
#include "ggml-cuda/top-k.cuh"
#include "ggml-cuda/top-k-mask.cuh"
#include "ggml-cuda/mean.cuh"
#include "ggml-cuda/tsembd.cuh"
#include "ggml-cuda/topk-moe.cuh"
#include "ggml-cuda/unary.cuh"
#include "ggml-cuda/upscale.cuh"
#include "ggml-cuda/wkv.cuh"
#include "ggml-cuda/gla.cuh"
#include "ggml-cuda/set.cuh"
#include "ggml-cuda/set-rows.cuh"
#include "ggml-cuda/pad_reflect_1d.cuh"
#include "ggml-cuda/solve_tri.cuh"
#include "ggml-cuda/tri.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/fill.cuh"
#include "ggml-cuda/littlebit.cuh"
#include "ggml-cuda/tequila.cuh"
#include "ggml-cuda/nestquant-flute.cuh"
#include "ggml-cuda/dynaexq.cuh"
#include "ggml-cuda/dsv4.cuh"
#include "ggml-cuda/monomoe.cuh"
#include "ggml-cuda/fwht.cuh"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cinttypes>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cfloat>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <unordered_set>

static_assert(sizeof(half) == sizeof(ggml_fp16_t), "wrong fp16 size");

[[noreturn]]
void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    int id = -1; // in case cudaGetDevice fails
    (void)cudaGetDevice(&id);

    GGML_LOG_ERROR(GGML_CUDA_NAME " error: %s\n", msg);
    GGML_LOG_ERROR("  current device: %d, in function %s at %s:%d\n", id, func, file, line);
    GGML_LOG_ERROR("  %s\n", stmt);
    // abort with GGML_ABORT to get a stack trace
    GGML_ABORT(GGML_CUDA_NAME " error");
}

// this is faster on Windows
// probably because the Windows CUDA libraries forget to make this check before invoking the drivers
void ggml_cuda_set_device(int device) {
    int current_device;
    CUDA_CHECK(cudaGetDevice(&current_device));

    if (device == current_device) {
        return;
    }

    CUDA_CHECK(cudaSetDevice(device));
}

int ggml_cuda_get_device() {
    int id;
    CUDA_CHECK(cudaGetDevice(&id));
    return id;
}

static cudaError_t ggml_cuda_device_malloc(void ** ptr, size_t size, int device) {
    ggml_cuda_set_device(device);
    cudaError_t err;
    if (getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY") != nullptr) {
        err = cudaMallocManaged(ptr, size);
#if defined(GGML_USE_HIP)
        if (err == hipSuccess) {
            CUDA_CHECK(cudaMemAdvise(*ptr, size, hipMemAdviseSetCoarseGrain, device));
        }

        // fall back to cudaMalloc if not supported (e.g. on Windows)
        if (err == hipErrorNotSupported) {
            static bool warned_unsupported = false;
            if (!warned_unsupported) {
                GGML_LOG_WARN("hipMallocManaged unsupported, falling back to hipMalloc.\n");
                warned_unsupported = true;
            }

            err = cudaMalloc(ptr, size);
        }
#endif // defined(GGML_USE_HIP)
    } else {
        err = cudaMalloc(ptr, size);
    }
    return err;
}

#if defined(GGML_USE_HIP)
static int ggml_cuda_parse_id(char devName[]) {
    // A list of possible Target IDs can be found under the rocclr/clr repo in device.cpp
    // these values are not stable so this is susceptible to breakage
    // https://github.com/ROCm/clr/blob/amd-staging/rocclr/device/device.cpp
    int archMajor = 0x0;
    int archMinor = 0x0;
    int archNum = GGML_CUDA_CC_OFFSET_AMD;
    int archLen = strlen(devName);
    char archName[archLen + 1];

    // strip leading 'gfx' while copying into our buffer
    if (archLen > 3) {
        strcpy(archName, &devName[3]);
        archLen -= 3;
    }

    // trim trailing :xnack- or :sramecc- statuses
    archLen = strcspn(archName, ":");
    archName[archLen] = '\0';

    // tease out the version information
    if (archLen > 8) {
        // versions labeled generic use '-' as delimiter
        // strip the trailing "-generic" then iterate through what remains
        if ((strstr(archName, "-generic"))) {
            archName[archLen - 8] = '\0';
            char * pch;
            if ((pch = strtok(archName, "-"))) {
                archMajor = (int)strtoul(pch, 0, 16);
                if ((pch = strtok(NULL, "-"))) {
                    archMinor = 0x10 * (int)strtoul(pch, 0, 16);
                }
            }
        }
    } else if (archLen >= 3) {
        // last two digits should be the minor * 0x10 + stepping
        archMinor = (int)strtoul(&archName[archLen - 2], 0, 16);
        archName[archLen - 2] = '\0';

        // only the major version remains
        archMajor = (int)strtoul(archName, 0, 16);
    }
    archNum += archMajor * 0x100;
    archNum += archMinor;
    return archNum;
}
#endif // defined(GGML_USE_HIP)

static ggml_cuda_device_info ggml_cuda_init() {
    ggml_cuda_device_info info = {};

    cudaError_t err = cudaGetDeviceCount(&info.device_count);
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: failed to initialize " GGML_CUDA_NAME ": %s\n", __func__, cudaGetErrorString(err));
        return info;
    }

    GGML_ASSERT(info.device_count <= GGML_CUDA_MAX_DEVICES);

    int64_t total_vram = 0;
    GGML_LOG_INFO("%s: found %d " GGML_CUDA_NAME " devices:\n", __func__, info.device_count);

    std::vector<std::pair<int, std::string>> turing_devices_without_mma;
    for (int id = 0; id < info.device_count; ++id) {
        int device_vmm = 0;

#if defined(GGML_USE_VMM)
        CUdevice device;
        CU_CHECK(cuDeviceGet(&device, id));
        CU_CHECK(cuDeviceGetAttribute(&device_vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device));

        if (device_vmm) {
            CUmemAllocationProp alloc_prop = {};
            alloc_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            alloc_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            alloc_prop.location.id = id;
            CU_CHECK(cuMemGetAllocationGranularity(&info.devices[id].vmm_granularity, &alloc_prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
        }
#endif // defined(GGML_USE_VMM)
        info.devices[id].vmm = !!device_vmm;

        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, id));

        info.default_tensor_split[id] = total_vram;
        total_vram += prop.totalGlobalMem;
        info.devices[id].integrated = false; // Temporarily disabled due to issues with corrupted output (e.g. #15034)
        info.devices[id].nsm        = prop.multiProcessorCount;
        info.devices[id].smpb       = prop.sharedMemPerBlock;
        info.devices[id].warp_size  = prop.warpSize;

#ifndef GGML_USE_MUSA
        int supports_coop_launch = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&supports_coop_launch, cudaDevAttrCooperativeLaunch, id));
        info.devices[id].supports_cooperative_launch = !!supports_coop_launch;
#else
        info.devices[id].supports_cooperative_launch = false;
#endif // !(GGML_USE_MUSA)
#if defined(GGML_USE_HIP)
        info.devices[id].smpbo = prop.sharedMemPerBlock;

        info.devices[id].cc = ggml_cuda_parse_id(prop.gcnArchName);
        if ((info.devices[id].cc & 0xff00) == 0x0) {
            GGML_LOG_WARN("invalid architecture ID received for device %d %s: %s  cc %d.%d\n",
                            id, prop.name, prop.gcnArchName, prop.major, prop.minor);

            // Fallback to prop.major and prop.minor
            if (prop.major > 0) {
                info.devices[id].cc = GGML_CUDA_CC_OFFSET_AMD + prop.major * 0x100;
                info.devices[id].cc += prop.minor * 0x10;
            }
        }
        GGML_LOG_INFO("  Device %d: %s, %s (0x%x), VMM: %s, Wave Size: %d\n",
                      id, prop.name, prop.gcnArchName, info.devices[id].cc & 0xffff,
                      device_vmm ? "yes" : "no", prop.warpSize);
#elif defined(GGML_USE_MUSA)
        // FIXME: Ensure compatibility with varying warp sizes across different MUSA archs.
        info.devices[id].warp_size = 32;
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = GGML_CUDA_CC_OFFSET_MTHREADS + prop.major * 0x100;
        info.devices[id].cc += prop.minor * 0x10;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s\n",
                        id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no");
#else
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = 100*prop.major + 10*prop.minor;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s\n",
                        id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no");
        std::string device_name(prop.name);
        if (device_name == "NVIDIA GeForce MX450") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name == "NVIDIA GeForce MX550") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name.substr(0, 21) == "NVIDIA GeForce GTX 16") {
            turing_devices_without_mma.push_back({ id, device_name });
        }

        // Temporary performance fix:
        // Setting device scheduling strategy for iGPUs with cc121 to "spinning" to avoid delays in cuda synchronize calls.
        // TODO: Check for future drivers the default scheduling strategy and
        // remove this call again when cudaDeviceScheduleSpin is default.
        if (prop.major == 12 && prop.minor == 1) {
            CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
        }

#endif  // defined(GGML_USE_HIP)
    }

    if (ggml_cuda_highest_compiled_arch(GGML_CUDA_CC_TURING) >= GGML_CUDA_CC_TURING && !turing_devices_without_mma.empty()) {
        GGML_LOG_INFO("The following devices will have suboptimal performance due to a lack of tensor cores:\n");
        for (size_t device_pos = 0; device_pos < turing_devices_without_mma.size(); device_pos++) {
            GGML_LOG_INFO(
                "  Device %d: %s\n", turing_devices_without_mma[device_pos].first, turing_devices_without_mma[device_pos].second.c_str());
        }
        GGML_LOG_INFO(
            "Consider compiling with CMAKE_CUDA_ARCHITECTURES=61-virtual;80-virtual and DGGML_CUDA_FORCE_MMQ to force the use of the Pascal code for Turing.\n");
    }

    for (int id = 0; id < info.device_count; ++id) {
        info.default_tensor_split[id] /= total_vram;
    }

    // configure logging to stdout
    // CUBLAS_CHECK(cublasLoggerConfigure(1, 1, 0, nullptr));

    return info;
}

const ggml_cuda_device_info & ggml_cuda_info() {
    static ggml_cuda_device_info info = ggml_cuda_init();
    return info;
}

// #define DEBUG_CUDA_MALLOC

// buffer pool for cuda (legacy)
struct ggml_cuda_pool_leg : public ggml_cuda_pool {
    static const int MAX_BUFFERS = 256;

    int device;
    struct ggml_cuda_buffer {
        void * ptr = nullptr;
        size_t size = 0;
    };

    ggml_cuda_buffer buffer_pool[MAX_BUFFERS] = {};
    size_t pool_size = 0;

    explicit ggml_cuda_pool_leg(int device) :
        device(device) {
    }

    ~ggml_cuda_pool_leg() {
        ggml_cuda_set_device(device);
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer & b = buffer_pool[i];
            if (b.ptr != nullptr) {
                CUDA_CHECK(cudaFree(b.ptr));
                pool_size -= b.size;
            }
        }
        GGML_ASSERT(pool_size == 0);
    }

    void * alloc(size_t size, size_t * actual_size) override {
#ifdef DEBUG_CUDA_MALLOC
        int nnz = 0;
        size_t max_size = 0;
#endif
        size_t best_diff = 1ull << 36;
        int ibest = -1;
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr != nullptr) {
#ifdef DEBUG_CUDA_MALLOC
                ++nnz;
                if (b.size > max_size) max_size = b.size;
#endif
                if (b.size >= size) {
                    size_t diff = b.size - size;
                    if (diff < best_diff) {
                        best_diff = diff;
                        ibest = i;
                        if (!best_diff) {
                            void * ptr = b.ptr;
                            *actual_size = b.size;
                            b.ptr = nullptr;
                            b.size = 0;
                            return ptr;
                        }
                    }
                }
            }
        }
        if (ibest >= 0) {
            ggml_cuda_buffer& b = buffer_pool[ibest];
            void * ptr = b.ptr;
            *actual_size = b.size;
            b.ptr = nullptr;
            b.size = 0;
            return ptr;
        }
        void * ptr;
        size_t look_ahead_size = (size_t) (1.05 * size);
        look_ahead_size = 256 * ((look_ahead_size + 255)/256);
        ggml_cuda_set_device(device);
        CUDA_CHECK(ggml_cuda_device_malloc(&ptr, look_ahead_size, device));
        *actual_size = look_ahead_size;
        pool_size += look_ahead_size;
#ifdef DEBUG_CUDA_MALLOC
        GGML_LOG_INFO("%s[%d]: %d buffers, max_size = %u MB, pool_size = %u MB, requested %u MB\n", __func__, device, nnz,
                           (uint32_t)(max_size / 1024 / 1024), (uint32_t)(pool_size / 1024 / 1024), (uint32_t)(size / 1024 / 1024));
#endif
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr == nullptr) {
                b.ptr = ptr;
                b.size = size;
                return;
            }
        }
        GGML_LOG_DEBUG(GGML_CUDA_NAME " buffer pool full, increase MAX_CUDA_BUFFERS\n");
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
    }
};

// pool with virtual memory
#if defined(GGML_USE_VMM)
struct ggml_cuda_pool_vmm : public ggml_cuda_pool {
    static const size_t CUDA_POOL_VMM_MAX_SIZE = 1ull << 35; // 32 GB

    int device;
    CUdeviceptr pool_addr = 0;
    size_t pool_used = 0;
    size_t pool_size = 0;
    size_t granularity;
#if defined(GGML_USE_HIP)
    std::vector<std::pair<CUdeviceptr, size_t>> mappings;
#endif

    explicit ggml_cuda_pool_vmm(int device) :
        device(device),
        granularity(ggml_cuda_info().devices[device].vmm_granularity) {
    }

    ~ggml_cuda_pool_vmm() {
        if (pool_addr != 0) {
#if defined(GGML_USE_HIP)
            // Workaround for https://github.com/ROCm/ROCR-Runtime/issues/285
            for (std::pair<CUdeviceptr, size_t> & mapping : mappings) {
                CU_CHECK(cuMemUnmap(mapping.first, mapping.second));
            }
#else
            CU_CHECK(cuMemUnmap(pool_addr, pool_size));
#endif
            CU_CHECK(cuMemAddressFree(pool_addr, CUDA_POOL_VMM_MAX_SIZE));
        }
    }

    void * alloc(size_t size, size_t * actual_size) override {
        // round up the allocation size to the alignment to ensure that all allocations are aligned for all data types
        const size_t alignment = 128;
        size = alignment * ((size + alignment - 1) / alignment);

        size_t avail = pool_size - pool_used;

        if (size > avail) {
            // round up to the next multiple of the granularity
            size_t reserve_size = size - avail;
            reserve_size = granularity * ((reserve_size + granularity - 1) / granularity);

            GGML_ASSERT(pool_size + reserve_size <= CUDA_POOL_VMM_MAX_SIZE);

            // allocate more physical memory
            CUmemAllocationProp prop = {};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = device;
            CUmemGenericAllocationHandle handle;
            CU_CHECK(cuMemCreate(&handle, reserve_size, &prop, 0));

            // reserve virtual address space (if not already reserved)
            if (pool_addr == 0) {
                CU_CHECK(cuMemAddressReserve(&pool_addr, CUDA_POOL_VMM_MAX_SIZE, 0, 0, 0));
            }

            // map at the end of the pool
            CUdeviceptr start_ptr = (CUdeviceptr)((char *)(pool_addr) + pool_size);
            CU_CHECK(cuMemMap(start_ptr, reserve_size, 0, handle, 0));
#if defined(GGML_USE_HIP)
            mappings.push_back({start_ptr, reserve_size});
#endif

            // the memory allocation handle is no longer needed after mapping
            CU_CHECK(cuMemRelease(handle));

            // set access
            CUmemAccessDesc access = {};
            access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            access.location.id = device;
            access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            CU_CHECK(cuMemSetAccess((CUdeviceptr)((char *)(pool_addr) + pool_size), reserve_size, &access, 1));

            // add to the pool
            pool_size += reserve_size;

            //printf("cuda pool[%d]: size increased to %llu MB (reserved %llu MB)\n",
            //       device, (unsigned long long) (pool_size/1024/1024),
            //       (unsigned long long) (reserve_size/1024/1024));
        }

        GGML_ASSERT(pool_addr != 0);

        void * ptr = (void *) ((CUdeviceptr)((char *)(pool_addr) + pool_used));
        *actual_size = size;
        pool_used += size;

#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: allocated %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        return ptr;
    }

    void free(void * ptr, size_t size) override {
#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: freed %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        pool_used -= size;

        // all deallocations must be in reverse order of the allocations
        GGML_ASSERT(ptr == (void *) ((char *)(pool_addr) + pool_used));
    }
};
#endif // defined(GGML_USE_VMM)

std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(int                  device,
                                                                               [[maybe_unused]] int stream_no) {
#if defined(GGML_USE_VMM)
    if (ggml_cuda_info().devices[device].vmm) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_vmm(device));
    }
#endif // defined(GGML_USE_VMM)
    return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_leg(device));
}

// destroying a cuBLAS handle while a graph is being captured in a different thread can result in a CUDA error
// this lock is used to ensure that no cuBLAS handle is destroyed while a graph is being captured

static std::mutex ggml_cuda_lock;
static std::condition_variable ggml_cuda_lock_cv;
static std::atomic<int> ggml_cuda_lock_counter;

ggml_backend_cuda_context::~ggml_backend_cuda_context() {
    std::unique_lock<std::mutex> lock(ggml_cuda_lock);
    ggml_cuda_lock_cv.wait(lock, []{ return ggml_cuda_lock_counter.load(std::memory_order_relaxed) == 0; });

    if (lora_tmp_buf != nullptr) {
        cudaFree(lora_tmp_buf);
    }
    if (fwht_tmp_buf != nullptr) {
        cudaFree(fwht_tmp_buf);
    }
    if (q8_1_cache_buf != nullptr) {
        cudaFree(q8_1_cache_buf);
    }
    for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
        if (moe_mega_scratch_buf[j] != nullptr) {
            if (cudaSetDevice(device) == cudaSuccess) {
                (void) cudaFree(moe_mega_scratch_buf[j]);
            }
            moe_mega_scratch_buf[j] = nullptr;
            moe_mega_scratch_cap[j] = 0;
        }
    }
    if (copy_event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(copy_event));
    }
    for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
        for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
            if (streams[i][j] != nullptr) {
                CUDA_CHECK(cudaStreamDestroy(streams[i][j]));
            }
        }
        if (cublas_handles[i] != nullptr) {
            CUBLAS_CHECK(cublasDestroy(cublas_handles[i]));
        }
        if (cublas_workspaces[i] != nullptr) {
            CUDA_CHECK(cudaFree(cublas_workspaces[i]));
        }
#if defined(GGML_USE_BLASLT)
        if (blaslt_handles[i] != nullptr) {
#if defined(GGML_USE_HIPBLASLT)
            CUBLAS_CHECK(hipblasLtDestroy(blaslt_handles[i]));
#else
            CUBLAS_CHECK(cublasLtDestroy(blaslt_handles[i]));
#endif
        }
        if (blaslt_workspaces[i] != nullptr) {
            CUDA_CHECK(cudaFree(blaslt_workspaces[i]));
        }
        if (blaslt_d_zeros[i] != nullptr) {
            CUDA_CHECK(cudaFree(blaslt_d_zeros[i]));
        }
#endif
    }
}


// cuda buffer

struct ggml_backend_cuda_buffer_context {
    int device;
    void * dev_ptr = nullptr;
    std::string name;

    ggml_backend_cuda_buffer_context(int device, void * dev_ptr) :
        device(device), dev_ptr(dev_ptr),
        name(GGML_CUDA_NAME + std::to_string(device)) {
    }

    ~ggml_backend_cuda_buffer_context() {
        CUDA_CHECK(cudaFree(dev_ptr));
    }
};

static void ggml_backend_cuda_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    ggml_cuda_littlebit_invalidate_buffer(ctx->device, ctx->dev_ptr, buffer->size);
    delete ctx;
}

static bool ggml_backend_buffer_is_cuda(ggml_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == ggml_backend_cuda_buffer_free_buffer;
}

static void * ggml_backend_cuda_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    return ctx->dev_ptr;
}

static enum ggml_status ggml_backend_cuda_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    if (tensor->view_src != NULL) {
        assert(tensor->view_src->buffer->buft == buffer->buft);
        return GGML_STATUS_SUCCESS;
    }

    if (ggml_is_quantized(tensor->type) && tensor->view_src == nullptr && ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        // initialize padding to 0 to avoid possible NaN values
        const size_t original_size = ggml_nbytes(tensor);
        const size_t padded_size = ggml_backend_buft_get_alloc_size(buffer->buft, tensor);

        if (padded_size > original_size) {
            ggml_cuda_set_device(ctx->device);
            CUDA_CHECK(cudaMemset((char *)tensor->data + original_size, 0, padded_size - original_size));
        }
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemsetAsync((char *)tensor->data + offset, value, size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);

    // Sync the stream first to surface any pending async kernel errors
    {
        cudaError_t sync_err = cudaStreamSynchronize(cudaStreamPerThread);
        if (sync_err != cudaSuccess) {
            GGML_LOG_ERROR("cuda_buffer_set_tensor: PENDING ASYNC ERROR for '%s': %s (surfaced by stream sync before memcpy)\n",
                tensor->name, cudaGetErrorString(sync_err));
            fflush(stderr);
            // Clear the error so we can continue diagnostics
            cudaGetLastError();
        }
    }

    // Clear any stale CUDA errors from prior operations
    cudaError_t prev_err = cudaGetLastError();
    if (prev_err != cudaSuccess) {
        GGML_LOG_ERROR("cuda_buffer_set_tensor: STALE CUDA error before memcpy for '%s': %s\n",
            tensor->name, cudaGetErrorString(prev_err));
        fflush(stderr);
    }

    // Validate parameters before cudaMemcpyAsync to diagnose "invalid argument" errors
    if (tensor->data == nullptr || data == nullptr || size == 0) {
        GGML_LOG_ERROR("cuda_buffer_set_tensor: invalid params for '%s': tensor->data=%p data=%p offset=%zu size=%zu nb=%zu\n",
            tensor->name, tensor->data, data, offset, size, ggml_nbytes(tensor));
        fflush(stderr);
    }
    if (offset + size > ggml_nbytes(tensor)) {
        GGML_LOG_ERROR("cuda_buffer_set_tensor: OOB for '%s': offset=%zu + size=%zu = %zu > nbytes=%zu\n",
            tensor->name, offset, size, offset + size, ggml_nbytes(tensor));
        fflush(stderr);
    }

    // Use cudaMemcpyDefault to auto-detect direction — handles pinned host (CUDA_Host),
    // managed, and device memory correctly. cudaMemcpyHostToDevice can fail with "invalid argument"
    // when source is registered/pinned memory on some GPU architectures (e.g. Blackwell).
    cudaError_t cpy_err = cudaMemcpyAsync((char *)tensor->data + offset, data, size, cudaMemcpyDefault, cudaStreamPerThread);
    if (cpy_err != cudaSuccess) {
        // Log detailed info about the failing copy
        cudaPointerAttributes dst_attr = {}, src_attr = {};
        cudaPointerGetAttributes(&dst_attr, (char *)tensor->data + offset);
        cudaGetLastError();
        cudaPointerGetAttributes(&src_attr, data);
        cudaGetLastError();
        size_t free_mem = 0, total_mem = 0;
        cudaMemGetInfo(&free_mem, &total_mem);
        GGML_LOG_ERROR("cuda_buffer_set_tensor: cudaMemcpyAsync FAILED for '%s': %s\n"
                       "  dst=%p (type=%d device=%d) src=%p (type=%d device=%d)\n"
                       "  offset=%zu size=%zu nbytes=%zu buffer=%s free=%zuMB\n"
                       "  ne=[%" PRId64 ", %" PRId64 ", %" PRId64 ", %" PRId64 "] "
                       "nb=[%zu, %zu, %zu, %zu] type=%s\n",
            tensor->name, cudaGetErrorString(cpy_err),
            (char *)tensor->data + offset, (int)dst_attr.type, dst_attr.device,
            data, (int)src_attr.type, src_attr.device,
            offset, size, ggml_nbytes(tensor),
            ggml_backend_buffer_name(tensor->buffer),
            free_mem/(1024*1024),
            tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3],
            tensor->nb[0], tensor->nb[1], tensor->nb[2], tensor->nb[3],
            ggml_type_name(tensor->type));
        fflush(stderr);
        GGML_ABORT("CUDA memcpy failed");
    }
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *)tensor->data + offset, size, cudaMemcpyDefault, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static bool ggml_backend_cuda_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (ggml_backend_buffer_is_cuda(src->buffer)) {
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src->buffer->context;
        ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)dst->buffer->context;
        if (src_ctx->device == dst_ctx->device) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(src), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_ctx->device, src->data, src_ctx->device, ggml_nbytes(src), cudaStreamPerThread));
#endif
        }
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static void ggml_backend_cuda_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemsetAsync(ctx->dev_ptr, value, buffer->size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static const ggml_backend_buffer_i ggml_backend_cuda_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_cuda_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cuda_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_cuda_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_cuda_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cuda_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cuda_buffer_get_tensor,
    /* .cpy_tensor      = */ ggml_backend_cuda_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cuda_buffer_clear,
    /* .reset           = */ NULL,
};

// cuda buffer type
struct ggml_backend_cuda_buffer_type_context {
    int device;
    std::string name;
};

static const char * ggml_backend_cuda_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_buffer_type_context * ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

static bool ggml_backend_buft_is_cuda(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_buffer_type_get_name;
}

static ggml_backend_buffer_t ggml_backend_cuda_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    ggml_cuda_set_device(buft_ctx->device);

    void * dev_ptr;
    cudaError_t err = ggml_cuda_device_malloc(&dev_ptr, size, buft_ctx->device);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_ERROR("%s: allocating %.2f MiB on device %d: cudaMalloc failed: %s\n", __func__, size / 1024.0 / 1024.0, buft_ctx->device, cudaGetErrorString(err));
        return nullptr;
    }

    ggml_backend_cuda_buffer_context * ctx = new ggml_backend_cuda_buffer_context(buft_ctx->device, dev_ptr);

    return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, size);
}

static size_t ggml_backend_cuda_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;

    GGML_UNUSED(buft);
}

static size_t ggml_backend_cuda_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    size_t size = ggml_nbytes(tensor);
    int64_t ne0 = tensor->ne[0];

    if (ggml_is_quantized(tensor->type)) {
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            GGML_ASSERT(tensor->nb[0] == ggml_element_size(tensor));
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
    }

    return size;

    GGML_UNUSED(buft);
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_buffer_type_interface = {
    /* .get_name         = */ ggml_backend_cuda_buffer_type_get_name,
    /* .alloc_buffer     = */ ggml_backend_cuda_buffer_type_alloc_buffer,
    /* .get_alignment    = */ ggml_backend_cuda_buffer_type_get_alignment,
    /* .get_max_size     = */ NULL, // defaults to SIZE_MAX
    /* .get_alloc_size   = */ ggml_backend_cuda_buffer_type_get_alloc_size,
    /* .is_host          = */ NULL,
};

ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    if (device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }

    static ggml_backend_buffer_type ggml_backend_cuda_buffer_types[GGML_CUDA_MAX_DEVICES];

    static bool ggml_backend_cuda_buffer_type_initialized = false;

    if (!ggml_backend_cuda_buffer_type_initialized) {
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); i++) {
            ggml_backend_cuda_buffer_types[i] = {
                /* .iface    = */ ggml_backend_cuda_buffer_type_interface,
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), i),
                /* .context  = */ new ggml_backend_cuda_buffer_type_context{i, GGML_CUDA_NAME + std::to_string(i)},
            };
        }
        ggml_backend_cuda_buffer_type_initialized = true;
    }

    return &ggml_backend_cuda_buffer_types[device];
}

// cuda split buffer

static int64_t get_row_rounding(const std::array<float, GGML_CUDA_MAX_DEVICES> & tensor_split) {
    int64_t row_rounding = 0;
    for (int id = 0; id < ggml_backend_cuda_get_device_count(); ++id) {
        if (tensor_split[id] >= (id + 1 < ggml_backend_cuda_get_device_count() ? tensor_split[id + 1] : 1.0f)) {
            continue;
        }

        const int cc = ggml_cuda_info().devices[id].cc;
        row_rounding = std::max(row_rounding, (int64_t)get_mmq_y_host(cc));
    }
    return row_rounding;
}

static void get_row_split(int64_t * row_low, int64_t * row_high, const ggml_tensor * tensor, const std::array<float, GGML_CUDA_MAX_DEVICES> & tensor_split, int id) {
    const int64_t nrows = ggml_nrows(tensor);
    const int64_t rounding = get_row_rounding(tensor_split);

    *row_low = id == 0 ? 0 : nrows*tensor_split[id];
    *row_low -= *row_low % rounding;

    if (id == ggml_backend_cuda_get_device_count() - 1) {
        *row_high = nrows;
    } else {
        *row_high = nrows*tensor_split[id + 1];
        *row_high -= *row_high % rounding;
    }
}

static size_t ggml_nbytes_split(const struct ggml_tensor * tensor, int nrows_split) {
    static_assert(GGML_MAX_DIMS == 4, "GGML_MAX_DIMS is not 4 - update this function");

    return nrows_split*ggml_row_size(tensor->type, tensor->ne[0]);
}

struct ggml_backend_cuda_split_buffer_type_context {
    int main_device;
    std::array<float, GGML_CUDA_MAX_DEVICES> tensor_split;
    std::string name;
};

struct ggml_backend_cuda_split_buffer_context {
    ~ggml_backend_cuda_split_buffer_context() {
        for (ggml_tensor_extra_gpu * extra : tensor_extras) {
            for (int id = 0; id < GGML_CUDA_MAX_DEVICES; ++id) {
                for (int64_t is = 0; is < GGML_CUDA_MAX_STREAMS; ++is) {
                    if (extra->events[id][is] != nullptr) {
                        CUDA_CHECK(cudaEventDestroy(extra->events[id][is]));
                    }
                }
                if (extra->data_device[id] != nullptr) {
                    CUDA_CHECK(cudaFree(extra->data_device[id]));
                }
            }
            delete extra;
        }
    }

    std::vector<ggml_tensor_extra_gpu *> tensor_extras;
};


static void ggml_backend_cuda_split_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_split_buffer_context * ctx = (ggml_backend_cuda_split_buffer_context *)buffer->context;
    delete ctx;
}

static void * ggml_backend_cuda_split_buffer_get_base(ggml_backend_buffer_t buffer) {
    // the pointers are stored in the tensor extras, this is just a dummy address and never dereferenced
    return (void *)0x1000;

    GGML_UNUSED(buffer);
}

static enum ggml_status ggml_backend_cuda_split_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    GGML_ASSERT(tensor->view_src == nullptr); // views of split tensors are not supported
    GGML_ASSERT(ggml_is_contiguous(tensor) && "split buffers only supported for contiguous tensors");

    ggml_backend_cuda_split_buffer_context * ctx = (ggml_backend_cuda_split_buffer_context *)buffer->context;
    ggml_backend_cuda_split_buffer_type_context * buft_ctx = (ggml_backend_cuda_split_buffer_type_context *)buffer->buft->context;

    const int64_t ne0 = tensor->ne[0];

    ggml_tensor_extra_gpu * extra = new ggml_tensor_extra_gpu{};
    ctx->tensor_extras.push_back(extra);

    for (int id = 0; id < ggml_backend_cuda_get_device_count(); ++id) {
        int64_t row_low, row_high;
        get_row_split(&row_low, &row_high, tensor, buft_ctx->tensor_split, id);

        int64_t nrows_split = row_high - row_low;
        if (nrows_split == 0) {
            continue;
        }

        size_t size = ggml_nbytes_split(tensor, nrows_split);
        const size_t original_size = size;

        // pad last row to a multiple of 512 elements to avoid out-of-bounds memory accesses
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }

        // FIXME: do not crash if cudaMalloc fails
        // currently, init_tensor cannot fail, it needs to be fixed in ggml-backend first
        ggml_cuda_set_device(id);
        char * buf;
        CUDA_CHECK(ggml_cuda_device_malloc((void**)&buf, size, id));

        // set padding to 0 to avoid possible NaN values
        if (size > original_size) {
            CUDA_CHECK(cudaMemset(buf + original_size, 0, size - original_size));
        }

        extra->data_device[id] = buf;

        for (int64_t is = 0; is < GGML_CUDA_MAX_STREAMS; ++is) {
            CUDA_CHECK(cudaEventCreateWithFlags(&extra->events[id][is], cudaEventDisableTiming));
        }
    }
    tensor->extra = extra;
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_split_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    // split tensors must always be set in their entirety at once
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(size == ggml_nbytes(tensor));
    GGML_ASSERT(ggml_is_contiguous(tensor) && "split buffers only supported for contiguous tensors");

    ggml_backend_cuda_split_buffer_type_context * buft_ctx = (ggml_backend_cuda_split_buffer_type_context *)buffer->buft->context;

    const int64_t ne0 = tensor->ne[0];
    const size_t nb1 = tensor->nb[1];
    ggml_tensor_extra_gpu * extra = (ggml_tensor_extra_gpu *)tensor->extra;

    for (int id = 0; id < ggml_backend_cuda_get_device_count(); ++id) {
        int64_t row_low, row_high;
        get_row_split(&row_low, &row_high, tensor, buft_ctx->tensor_split, id);

        int64_t nrows_split = row_high - row_low;
        if (nrows_split == 0) {
            continue;
        }

        const size_t offset_split = row_low*nb1;
        size_t size = ggml_nbytes_split(tensor, nrows_split);
        const size_t original_size = size;

        // pad last row to a multiple of 512 elements to avoid out-of-bounds memory accesses
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }

        const char * buf_host = (const char *)data + offset_split;
        CUDA_CHECK(cudaMemcpyAsync(extra->data_device[id], buf_host, original_size, cudaMemcpyHostToDevice, cudaStreamPerThread));
    }

    for (int id = 0; id < ggml_backend_cuda_get_device_count(); ++id) {
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    }
}

static void ggml_backend_cuda_split_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    // split tensors must always be set in their entirety at once
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(size == ggml_nbytes(tensor));
    GGML_ASSERT(ggml_is_contiguous(tensor) && "split buffers only supported for contiguous tensors");

    ggml_backend_cuda_split_buffer_type_context * buft_ctx = (ggml_backend_cuda_split_buffer_type_context *)buffer->buft->context;

    const int64_t ne0 = tensor->ne[0];
    const size_t nb1 = tensor->nb[1];
    ggml_tensor_extra_gpu * extra = (ggml_tensor_extra_gpu *)tensor->extra;

    for (int id = 0; id < ggml_backend_cuda_get_device_count(); ++id) {
        int64_t row_low, row_high;
        get_row_split(&row_low, &row_high, tensor, buft_ctx->tensor_split, id);

        int64_t nrows_split = row_high - row_low;
        if (nrows_split == 0) {
            continue;
        }

        const size_t offset_split = row_low*nb1;
        size_t size = ggml_nbytes_split(tensor, nrows_split);
        const size_t original_size = size;

        // pad last row to a multiple of 512 elements to avoid out-of-bounds memory accesses
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }

        char * buf_host = (char *)data + offset_split;
        CUDA_CHECK(cudaMemcpyAsync(buf_host, extra->data_device[id], original_size, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    }

    for (int id = 0; id < ggml_backend_cuda_get_device_count(); ++id) {
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    }
}

static void ggml_backend_cuda_split_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_UNUSED(buffer);
    GGML_UNUSED(value);
}

static const ggml_backend_buffer_i ggml_backend_cuda_split_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_cuda_split_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cuda_split_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_cuda_split_buffer_init_tensor,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ ggml_backend_cuda_split_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cuda_split_buffer_get_tensor,
    /* .cpy_tensor      = */ NULL,
    /* .clear           = */ ggml_backend_cuda_split_buffer_clear,
    /* .reset           = */ NULL,
};

// cuda split buffer type

static const char * ggml_backend_cuda_split_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_split_buffer_type_context * ctx = (ggml_backend_cuda_split_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

static bool ggml_backend_buft_is_cuda_split(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_split_buffer_type_get_name;
}

static ggml_backend_buffer_t ggml_backend_cuda_split_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    // since we don't know the exact split after rounding, we cannot allocate the device buffers at this point
    // instead, we allocate them for each tensor separately in init_tensor
    // however, the size still represents the maximum cumulative size of all the device buffers after the tensors are allocated,
    // as returned by get_alloc_size. this limit is enforced during tensor allocation by ggml-alloc, so it must be correct.
    ggml_backend_cuda_split_buffer_context * ctx = new ggml_backend_cuda_split_buffer_context();

    return ggml_backend_buffer_init(buft, ggml_backend_cuda_split_buffer_interface, ctx, size);
}

static size_t ggml_backend_cuda_split_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;

    GGML_UNUSED(buft);
}

static size_t ggml_backend_cuda_split_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    ggml_backend_cuda_split_buffer_type_context * ctx = (ggml_backend_cuda_split_buffer_type_context *)buft->context;
    GGML_ASSERT(ggml_is_contiguous(tensor) && "split buffers only supported for contiguous tensors");

    size_t total_size = 0;

    const int64_t ne0 = tensor->ne[0];

    for (int id = 0; id < ggml_backend_cuda_get_device_count(); ++id) {
        int64_t row_low, row_high;
        get_row_split(&row_low, &row_high, tensor, ctx->tensor_split, id);

        int64_t nrows_split = row_high - row_low;
        if (nrows_split == 0) {
            continue;
        }

        total_size += ggml_nbytes_split(tensor, nrows_split);

        // pad last row to a multiple of 512 elements to avoid out-of-bounds memory accesses
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            total_size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
    }

    return total_size;
}

static bool ggml_backend_cuda_split_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    return false;

    GGML_UNUSED(buft);
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_split_buffer_type_interface = {
    /* .get_name         = */ ggml_backend_cuda_split_buffer_type_get_name,
    /* .alloc_buffer     = */ ggml_backend_cuda_split_buffer_type_alloc_buffer,
    /* .get_alignment    = */ ggml_backend_cuda_split_buffer_type_get_alignment,
    /* .get_max_size     = */ NULL, // defaults to SIZE_MAX
    /* .get_alloc_size   = */ ggml_backend_cuda_split_buffer_type_get_alloc_size,
    /* .is_host          = */ ggml_backend_cuda_split_buffer_type_is_host,
};

ggml_backend_buffer_type_t ggml_backend_cuda_split_buffer_type(int main_device, const float * tensor_split) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    static std::map<std::pair<int, std::array<float, GGML_CUDA_MAX_DEVICES>>, struct ggml_backend_buffer_type> buft_map;

    std::array<float, GGML_CUDA_MAX_DEVICES> tensor_split_arr = {};

    bool all_zero = tensor_split == nullptr || std::all_of(tensor_split, tensor_split + GGML_CUDA_MAX_DEVICES, [](float x) { return x == 0.0f; });
    if (all_zero) {
        tensor_split_arr = ggml_cuda_info().default_tensor_split;
    } else {
        float split_sum = 0.0f;
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); ++i) {
            tensor_split_arr[i] = split_sum;
            split_sum += tensor_split[i];
        }
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); ++i) {
            tensor_split_arr[i] /= split_sum;
        }
    }

    auto it = buft_map.find({main_device, tensor_split_arr});
    if (it != buft_map.end()) {
        return &it->second;
    }
    auto * ctx = new ggml_backend_cuda_split_buffer_type_context{
        main_device,
        tensor_split_arr,
        GGML_CUDA_NAME + std::to_string(main_device) + "_Split",
    };

    struct ggml_backend_buffer_type buft {
        /* .iface   = */ ggml_backend_cuda_split_buffer_type_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), main_device),
        /* .context = */ ctx,
    };

    auto result = buft_map.emplace(std::make_pair(main_device, tensor_split_arr), buft);
    return &result.first->second;
}

// host buffer type

static const char * ggml_backend_cuda_host_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return GGML_CUDA_NAME "_Host";

    GGML_UNUSED(buft);
}

static bool ggml_backend_buft_is_cuda_host(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
}

static void ggml_backend_cuda_host_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    CUDA_CHECK(cudaFreeHost(buffer->context));
}

static void * ggml_cuda_host_malloc(size_t size) {
    if (getenv("GGML_CUDA_NO_PINNED") != nullptr) {
        return nullptr;
    }

    void * ptr = nullptr;
    cudaError_t err = cudaMallocHost((void **) &ptr, size);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_DEBUG("%s: failed to allocate %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return nullptr;
    }

    return ptr;
}

static ggml_backend_buffer_t ggml_backend_cuda_host_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * ptr = ggml_cuda_host_malloc(size);

    if (ptr == nullptr) {
        // fallback to cpu buffer
        return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    }

    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = buft;
    buffer->iface.free_buffer = ggml_backend_cuda_host_buffer_free_buffer;

    return buffer;
}

ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type() {
    static struct ggml_backend_buffer_type ggml_backend_cuda_buffer_type_host = {
        /* .iface    = */ {
            /* .get_name         = */ ggml_backend_cuda_host_buffer_type_name,
            /* .alloc_buffer     = */ ggml_backend_cuda_host_buffer_type_alloc_buffer,
            /* .get_alignment    = */ ggml_backend_cpu_buffer_type()->iface.get_alignment,
            /* .get_max_size     = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size   = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
            /* .is_host          = */ ggml_backend_cpu_buffer_type()->iface.is_host,
        },
        /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), 0),
        /* .context  = */ nullptr,
    };

    return &ggml_backend_cuda_buffer_type_host;
}

//static bool ggml_backend_buffer_is_cuda_host(ggml_backend_buffer_t buffer) {
//    return buffer->buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
//}

/// kernels

typedef void (*ggml_cuda_op_mul_mat_t)(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

#ifndef GGML_CUDA_PEER_MAX_BATCH_SIZE
#define GGML_CUDA_PEER_MAX_BATCH_SIZE 128
#endif // GGML_CUDA_PEER_MAX_BATCH_SIZE

#define MUL_MAT_SRC1_COL_STRIDE 128

static cudaError_t ggml_cuda_cpy_tensor_2d(
    void * dst, const struct ggml_tensor * src, int64_t i3, int64_t i2, int64_t i1_low, int64_t i1_high, cudaStream_t stream) {

    const char * src_ptr = (const char *) src->data;
    char       * dst_ptr = (char       *) dst;

    const int64_t ne0 = src->ne[0];
    const int64_t nb0 = src->nb[0];
    const int64_t nb1 = src->nb[1];
    const int64_t nb2 = src->nb[2];
    const int64_t nb3 = src->nb[3];
    const enum ggml_type type = src->type;
    const int64_t ts = ggml_type_size(type);
    const int64_t bs = ggml_blck_size(type);
    const int64_t i1_diff = i1_high - i1_low;

    const char * x = src_ptr + i1_low*nb1 + i2*nb2 + i3*nb3;
    if (nb0 == ts && nb1 == ts*ne0/bs) {
        return cudaMemcpyAsync(dst_ptr, x, i1_diff*nb1, cudaMemcpyDeviceToDevice, stream);
    } else if (nb0 == ts) {
        return cudaMemcpy2DAsync(dst_ptr, ts*ne0/bs, x, nb1, ts*ne0/bs, i1_diff, cudaMemcpyDeviceToDevice, stream);
    } else {
        for (int64_t i1 = 0; i1 < i1_diff; i1++) {
            const void * rx = (const void *) ((const char *) x + i1*nb1);
            void * rd = (void *) (dst_ptr + i1*ts*ne0/bs);
            // pretend the row is a matrix with cols=1
            cudaError_t r = cudaMemcpy2DAsync(rd, ts/bs, rx, nb0, ts/bs, ne0, cudaMemcpyDeviceToDevice, stream);
            if (r != cudaSuccess) {
                return r;
            }
        }
        return cudaSuccess;
    }
}

// A "row-strided" src0 is a plain ggml_transpose() of a packed matrix: ne = [n1, n0]
// with nb = [n0*ts, ts]. Its physical buffer holds the UNTRANSPOSED matrix, packed,
// which in cuBLAS terms is a column-major [ne[1] x ne[0]] matrix with leading
// dimension ne[1] -- i.e. exactly the operand a ggml MUL_MAT wants, but under
// CUBLAS_OP_N, not the CUBLAS_OP_T + lda=ne[0] used for a contiguous src0.
//
// ggml_cuda_op_mul_mat hands such a tensor's own storage to the op instead of making
// a de-transposed copy, so every consumer must read it with that layout. Reading it
// as if it were contiguous returns garbage without any error -- that was the
// dL/dA-is-noise LoRA training bug.
//
// Anything else with nb[0] > nb[1] (a permuted view, a padded transpose) is NOT
// covered here and is copied to a contiguous buffer by ggml_cuda_op_mul_mat instead.
static bool ggml_cuda_mul_mat_src0_row_strided(const ggml_tensor * src0) {
    const size_t ts = ggml_type_size(src0->type);
    return ggml_blck_size(src0->type) == 1
        && src0->nb[0] >  src0->nb[1]
        && src0->nb[0] == ts*src0->ne[1]
        && src0->nb[1] == ts
        && src0->nb[2] == ts*src0->ne[0]*src0->ne[1]
        && src0->nb[3] == src0->nb[2]*src0->ne[2];
}

static void ggml_cuda_op_mul_mat_cublas(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    GGML_ASSERT(src0_dd_i  != nullptr);
    GGML_ASSERT(src1_ddf_i != nullptr);
    GGML_ASSERT(dst_dd_i   != nullptr);

    const int64_t ne00 = src0->ne[0];
    const int64_t ne10 = src1->ne[0];

    const int64_t ne0 = dst->ne[0];

    const int64_t row_diff = row_high - row_low;

    int id = ggml_cuda_get_device();

    // the main device has a larger memory buffer to hold the results from all GPUs
    // ldc == nrows of the matrix that cuBLAS writes into
    int64_t ldc = id == ctx.device ? ne0 : row_diff;

    const int cc = ggml_cuda_info().devices[id].cc;

    const bool supports_bf16 = GGML_CUDA_CC_IS_NVIDIA(cc) || GGML_CUDA_CC_IS_AMD(cc) ||
        (GGML_CUDA_CC_IS_MTHREADS(cc) && cc >= GGML_CUDA_CC_QY2);

    // src0_dd_i is the tensor's own row-strided storage, not a de-transposed copy:
    // see ggml_cuda_mul_mat_src0_row_strided and src0_is_contiguous in
    // ggml_cuda_op_mul_mat. Every GEMM below must then use CUBLAS_OP_N over the
    // physical [ne[1] x ne[0]] matrix instead of CUBLAS_OP_T over a [ne[0] x ne[1]] one.
    const bool src0_row_strided = ggml_cuda_mul_mat_src0_row_strided(src0);
    // Row-splitting (multi-GPU tensor split) a row-strided src0 would slice the
    // physical columns, which none of the branches below implement. Split buffers
    // hold model weights and are never transposed, so this cannot fire in practice.
    GGML_ASSERT(!src0_row_strided || row_diff == src0->ne[1]);
    const cublasOperation_t src0_cublas_op = src0_row_strided ? CUBLAS_OP_N : CUBLAS_OP_T;

    const bool use_fp16 = (src0->type == GGML_TYPE_F16 || ggml_is_quantized(src0->type))
        && (ggml_is_contiguous(src0) || (src0->type == GGML_TYPE_F16 && src0_row_strided))
        && row_diff == src0->ne[1] && ggml_cuda_mul_mat_prec(dst) == GGML_PREC_DEFAULT;

    if (supports_bf16 && src0->type == GGML_TYPE_BF16 && row_diff == src0->ne[1]
            && (ggml_is_contiguous(src0) || src0_row_strided)) {
        ggml_cuda_pool_alloc<nv_bfloat16> src1_as_bf16(ctx.pool(id));
        if (src1->type != GGML_TYPE_BF16) {
            const to_bf16_cuda_t to_bf16_cuda = ggml_get_to_bf16_cuda(src1->type);
            GGML_ASSERT(to_bf16_cuda != nullptr);
            size_t ne = src1_ncols*ne10;
            src1_as_bf16.alloc(ne);
            to_bf16_cuda(src1_ddf_i, src1_as_bf16.get(), ne, stream);
        }
        const nv_bfloat16 * src1_ptr = src1->type == GGML_TYPE_BF16 ? (const nv_bfloat16 *) src1_ddf_i : src1_as_bf16.get();
        const nv_bfloat16 * src0_ptr = (const nv_bfloat16 *)src0_dd_i;

        const float alpha_f32 = 1.0f;
        const float beta_f32  = 0.0f;

        // Row-strided BF16: the physical data already IS the [ne[1], ne[0]] column-major
        // matrix cuBLAS wants, so CUBLAS_OP_N reads it directly with lda = ne[1],
        // avoiding a transpose copy.
        const int64_t src0_lda = src0_row_strided ? row_diff : ne00;
        bool blaslt_ok = false;
        if (ggml_cuda_blaslt_is_enabled()) {
            ggml_blaslt_gemm_params lp{};
            lp.trans_a = !src0_row_strided;
            lp.trans_b = false;
            lp.m       = row_diff;
            lp.n       = src1_ncols;
            lp.k       = ne10;
            lp.lda     = src0_lda;
            lp.ldb     = ne10;
            lp.ldc     = ldc;
            lp.ldd     = ldc;
            lp.dtype_a = GGML_BLASLT_DTYPE_BF16;
            lp.dtype_b = GGML_BLASLT_DTYPE_BF16;
            lp.dtype_c = GGML_BLASLT_DTYPE_F32;
            lp.dtype_d = GGML_BLASLT_DTYPE_F32;
            lp.compute = GGML_BLASLT_COMPUTE_32F;
            lp.alpha   = alpha_f32;
            lp.beta    = beta_f32;
            lp.A       = src0_ptr;
            lp.B       = src1_ptr;
            lp.C       = dst_dd_i;
            lp.D       = dst_dd_i;
            blaslt_ok = ggml_cuda_blaslt_gemm_ctx(ctx, id, lp, stream);
        }
        if (!blaslt_ok) {
            ggml_cuda_pool_alloc<nv_bfloat16> dst_bf16(ctx.pool(id), row_diff*src1_ncols);
            CUBLAS_CHECK(cublasSetStream(ctx.cublas_handle(id), stream));
            CUBLAS_CHECK(
                cublasGemmEx(ctx.cublas_handle(id), src0_cublas_op, CUBLAS_OP_N,
                        row_diff, src1_ncols, ne10,
                        &alpha_f32,  src0_ptr,       CUDA_R_16BF, src0_lda,
                                     src1_ptr,       CUDA_R_16BF, ne10,
                        &beta_f32,   dst_bf16.get(), CUDA_R_16BF, ldc,
                        CUBLAS_COMPUTE_32F,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP));

            const to_fp32_cuda_t to_fp32_cuda = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);
            to_fp32_cuda(dst_bf16.get(), dst_dd_i, row_diff*src1_ncols, stream);
        }
    } else if (fast_fp16_hardware_available(cc) && use_fp16) {
        // convert src0 and src1 to fp16, multiply as fp16, convert dst to fp32
        ggml_cuda_pool_alloc<half> src0_as_f16(ctx.pool(id));
        if (src0->type != GGML_TYPE_F16) {
            const to_fp16_cuda_t to_fp16_cuda = ggml_get_to_fp16_cuda(src0->type);
            GGML_ASSERT(to_fp16_cuda != nullptr);
            size_t ne = row_diff*ne00;
            src0_as_f16.alloc(ne);
            to_fp16_cuda(src0_dd_i, src0_as_f16.get(), ne, stream);
        }
        const half * src0_ptr = src0->type == GGML_TYPE_F16 ? (const half *) src0_dd_i : src0_as_f16.get();

        ggml_cuda_pool_alloc<half> src1_as_f16(ctx.pool(id));
        if (src1->type != GGML_TYPE_F16) {
            const to_fp16_cuda_t to_fp16_cuda = ggml_get_to_fp16_cuda(src1->type);
            GGML_ASSERT(to_fp16_cuda != nullptr);
            size_t ne = src1_ncols*ne10;
            src1_as_f16.alloc(ne);
            to_fp16_cuda(src1_ddf_i, src1_as_f16.get(), ne, stream);
        }
        const half * src1_ptr = src1->type == GGML_TYPE_F16 ? (const half *) src1_ddf_i : src1_as_f16.get();

        // A quantized src0 is dequantized into a packed [ne00 x row_diff] buffer above
        // (lda = ne00); a row-strided F16 src0 is used in place (lda = row_diff, OP_N).
        const int64_t src0_lda = src0_row_strided ? row_diff : ne00;

        bool blaslt_ok = false;
        if (ggml_cuda_blaslt_is_enabled()) {
            ggml_blaslt_gemm_params lp{};
            lp.trans_a = !src0_row_strided;
            lp.trans_b = false;
            lp.m       = row_diff;
            lp.n       = src1_ncols;
            lp.k       = ne10;
            lp.lda     = src0_lda;
            lp.ldb     = ne10;
            lp.ldc     = ldc;
            lp.ldd     = ldc;
            lp.dtype_a = GGML_BLASLT_DTYPE_F16;
            lp.dtype_b = GGML_BLASLT_DTYPE_F16;
            lp.dtype_c = GGML_BLASLT_DTYPE_F32;
            lp.dtype_d = GGML_BLASLT_DTYPE_F32;
            lp.compute = GGML_BLASLT_COMPUTE_32F;
            lp.alpha   = 1.0f;
            lp.beta    = 0.0f;
            lp.A       = src0_ptr;
            lp.B       = src1_ptr;
            lp.C       = dst_dd_i;
            lp.D       = dst_dd_i;
            blaslt_ok = ggml_cuda_blaslt_gemm_ctx(ctx, id, lp, stream);
        }

        if (!blaslt_ok) {
            CUBLAS_CHECK(cublasSetStream(ctx.cublas_handle(id), stream));

            if (GGML_CUDA_CC_IS_CDNA(cc) || GGML_CUDA_CC_IS_RDNA4(cc)) {
                const float alpha = 1.0f;
                const float beta = 0.0f;
                CUBLAS_CHECK(
                    cublasGemmEx(ctx.cublas_handle(id), src0_cublas_op, CUBLAS_OP_N,
                            row_diff, src1_ncols, ne10,
                            &alpha, src0_ptr,  CUDA_R_16F, src0_lda,
                                    src1_ptr,  CUDA_R_16F, ne10,
                            &beta,   dst_dd_i, CUDA_R_32F, ldc,
                            CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            } else {
                ggml_cuda_pool_alloc<half> dst_f16(ctx.pool(id), row_diff*src1_ncols);

                const half alpha_f16 = 1.0f;
                const half beta_f16 = 0.0f;

                CUBLAS_CHECK(
                    cublasGemmEx(ctx.cublas_handle(id), src0_cublas_op, CUBLAS_OP_N,
                            row_diff, src1_ncols, ne10,
                            &alpha_f16, src0_ptr,      CUDA_R_16F, src0_lda,
                                        src1_ptr,      CUDA_R_16F, ne10,
                            &beta_f16,  dst_f16.get(), CUDA_R_16F, ldc,
                            CUBLAS_COMPUTE_16F,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP));

                const to_fp32_cuda_t to_fp32_cuda = ggml_get_to_fp32_cuda(GGML_TYPE_F16);
                to_fp32_cuda(dst_f16.get(), dst_dd_i, row_diff*src1_ncols, stream);
            }
        }
    } else {
        ggml_cuda_pool_alloc<float> src0_ddq_as_f32(ctx.pool(id));
        ggml_cuda_pool_alloc<float> src1_ddq_as_f32(ctx.pool(id));

        if (src0->type != GGML_TYPE_F32) {
            const to_fp32_cuda_t to_fp32_cuda = ggml_get_to_fp32_cuda(src0->type);
            GGML_ASSERT(to_fp32_cuda != nullptr);
            src0_ddq_as_f32.alloc(row_diff*ne00);
            to_fp32_cuda(src0_dd_i, src0_ddq_as_f32.get(), row_diff*ne00, stream);
        }
        if (src1->type != GGML_TYPE_F32) {
            const to_fp32_cuda_t to_fp32_cuda = ggml_get_to_fp32_cuda(src1->type);
            GGML_ASSERT(to_fp32_cuda != nullptr);
            src1_ddq_as_f32.alloc(src1_ncols*ne10);
            to_fp32_cuda(src1_ddf_i, src1_ddq_as_f32.get(), src1_ncols*ne10, stream);
        }

        const float * src0_ddf_i = src0->type == GGML_TYPE_F32 ? (const float *) src0_dd_i : src0_ddq_as_f32.get();
        const float * src1_ddf1_i = src1->type == GGML_TYPE_F32 ? (const float *) src1_ddf_i : src1_ddq_as_f32.get();

        // Dequantization above preserves the physical element order, so a row-strided
        // src0 stays row-strided (lda = row_diff, OP_N) whether or not it was converted.
        const int64_t src0_lda = src0_row_strided ? row_diff : ne00;

        const float alpha = 1.0f;
        const float beta = 0.0f;

        // The handle is created in CUBLAS_TF32_TENSOR_OP_MATH mode, so even
        // Sgemm may run TF32 on Ampere+. Honor an explicit GGML_PREC_F32
        // request by dropping to DEFAULT_MATH for this call (restored below;
        // same temporary-math-mode pattern as solve_tri.cu).
        const bool full_f32_math = ggml_cuda_mul_mat_prec(dst) != GGML_PREC_DEFAULT;
        bool blaslt_ok = false;
        if (ggml_cuda_blaslt_is_enabled()) {
            ggml_blaslt_gemm_params lp{};
            lp.trans_a = !src0_row_strided;
            lp.trans_b = false;
            lp.m       = row_diff;
            lp.n       = src1_ncols;
            lp.k       = ne10;
            lp.lda     = src0_lda;
            lp.ldb     = ne10;
            lp.ldc     = ldc;
            lp.ldd     = ldc;
            lp.dtype_a = GGML_BLASLT_DTYPE_F32;
            lp.dtype_b = GGML_BLASLT_DTYPE_F32;
            lp.dtype_c = GGML_BLASLT_DTYPE_F32;
            lp.dtype_d = GGML_BLASLT_DTYPE_F32;
            lp.compute = full_f32_math ? GGML_BLASLT_COMPUTE_32F : GGML_BLASLT_COMPUTE_32F_FAST_TF32;
            lp.alpha   = alpha;
            lp.beta    = beta;
            lp.A       = src0_ddf_i;
            lp.B       = src1_ddf1_i;
            lp.C       = dst_dd_i;
            lp.D       = dst_dd_i;
            blaslt_ok = ggml_cuda_blaslt_gemm_ctx(ctx, id, lp, stream);
        }
        if (!blaslt_ok) {
            CUBLAS_CHECK(cublasSetStream(ctx.cublas_handle(id), stream));
            if (full_f32_math) {
                CUBLAS_CHECK(cublasSetMathMode(ctx.cublas_handle(id), CUBLAS_DEFAULT_MATH));
            }
            CUBLAS_CHECK(
                cublasSgemm(ctx.cublas_handle(id), src0_cublas_op, CUBLAS_OP_N,
                        row_diff, src1_ncols, ne10,
                        &alpha, src0_ddf_i,  src0_lda,
                                src1_ddf1_i, ne10,
                        &beta,  dst_dd_i,    ldc));
            if (full_f32_math) {
                CUBLAS_CHECK(cublasSetMathMode(ctx.cublas_handle(id), CUBLAS_TF32_TENSOR_OP_MATH));
            }
        }
    }

    GGML_UNUSED_VARS(dst, src1_ddq_i, src1_padded_row_size);
}

static void ggml_cuda_set_peer_access(const int n_tokens, int main_device) {
    static bool peer_access_enabled = false;

    const bool enable_peer_access = n_tokens <= GGML_CUDA_PEER_MAX_BATCH_SIZE;

    if (peer_access_enabled == enable_peer_access) {
        return;
    }

#ifdef NDEBUG
    for (int id = 0; id < ggml_backend_cuda_get_device_count(); ++id) {
        ggml_cuda_set_device(id);
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    for (int id = 0; id < ggml_backend_cuda_get_device_count(); ++id) {
        ggml_cuda_set_device(id);

        for (int id_other = 0; id_other < ggml_backend_cuda_get_device_count(); ++id_other) {
            if (id == id_other) {
                continue;
            }
            if (id != main_device && id_other != main_device) {
                continue;
            }

            int can_access_peer;
            CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id, id_other));
            if (can_access_peer) {
                if (enable_peer_access) {
                    cudaError_t err = cudaDeviceEnablePeerAccess(id_other, 0);
                    if (err != cudaErrorPeerAccessAlreadyEnabled) {
                        CUDA_CHECK(err);
                    } else {
                        // reset the error
                        (void)cudaGetLastError();
                    }
                } else {
                    cudaError_t err = cudaDeviceDisablePeerAccess(id_other);
                    if (err != cudaErrorPeerAccessNotEnabled) {
                        CUDA_CHECK(err);
                    } else {
                        // reset the error
                        (void)cudaGetLastError();
                    }
                }
            }
        }
    }

    ggml_cuda_set_device(main_device);
#endif // NDEBUG

    peer_access_enabled = enable_peer_access;

    GGML_UNUSED(main_device);
}

static cudaError_t ggml_cuda_Memcpy2DPeerAsync(
    void * dst, int dstDevice, size_t dpitch, void * src, int srcDevice, size_t spitch, size_t width, size_t height, cudaStream_t stream) {

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    // cudaMemcpy2DAsync may fail with copies between vmm pools of different devices
    cudaMemcpy3DPeerParms p = {};
    p.dstDevice = dstDevice;
    p.dstPtr = make_cudaPitchedPtr(dst, dpitch, dpitch, height);
    p.srcDevice = srcDevice;
    p.srcPtr = make_cudaPitchedPtr(src, spitch, spitch, height);
    p.extent = make_cudaExtent(width, height, 1);
    return cudaMemcpy3DPeerAsync(&p, stream);
#else
    // HIP does not support cudaMemcpy3DPeerAsync or vmm pools
    GGML_UNUSED(dstDevice);
    GGML_UNUSED(srcDevice);
    return cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, height, cudaMemcpyDeviceToDevice, stream);
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
}

static void ggml_cuda_op_mul_mat(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, ggml_cuda_op_mul_mat_t op,
    quantize_cuda_t quantize_src1) {

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];
    const int64_t ne03 = src0->ne[3];

    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];
    const int64_t nrows1 = ggml_nrows(src1);

    const int64_t ne0 = dst->ne[0];
    const int64_t ne1 = dst->ne[1];

    // const int64_t nb10 = src1->nb[0];
    const int64_t nb11 = src1->nb[1];
    const int64_t nb12 = src1->nb[2];
    const int64_t nb13 = src1->nb[3];

    const int64_t nb2 = dst->nb[2];
    const int64_t nb3 = dst->nb[3];

    ggml_backend_cuda_buffer_context * src1_ctx = (ggml_backend_cuda_buffer_context *) src1->buffer->context;
    ggml_backend_cuda_buffer_context * dst_ctx  = (ggml_backend_cuda_buffer_context *) dst->buffer->context;

    GGML_ASSERT(src1->type == GGML_TYPE_F32 || (src1->ne[2] == 1 && src1->ne[3] == 1));

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    const int64_t i02_divisor = ne12 / ne02;
    const int64_t i03_divisor = ne13 / ne03;

    const size_t src0_ts = ggml_type_size(src0->type);
    const size_t src0_bs = ggml_blck_size(src0->type);
    const size_t q8_1_ts = sizeof(block_q8_1);
    const size_t q8_1_bs = QK8_1;

    const bool src0_is_contiguous = ggml_is_contiguous(src0)
        || ggml_cuda_mul_mat_src0_row_strided(src0);
    const bool src1_is_contiguous = ggml_is_contiguous(src1);

    const int64_t src1_padded_col_size = GGML_PAD(ne10, MATRIX_ROW_PADDING);

    const bool split = ggml_backend_buft_is_cuda_split(src0->buffer->buft);
    GGML_ASSERT(!(split && ne02 > 1));
    GGML_ASSERT(!(split && ne03 > 1));
    GGML_ASSERT(!(split && ne02 < ne12));
    GGML_ASSERT(!(split && ne03 < ne13));

    ggml_tensor_extra_gpu * src0_extra = split ? (ggml_tensor_extra_gpu *) src0->extra : nullptr;


    std::array<float, GGML_CUDA_MAX_DEVICES> tensor_split;
    if (split) {
        ggml_backend_cuda_split_buffer_type_context * buft_ctx = (ggml_backend_cuda_split_buffer_type_context *) src0->buffer->buft->context;
        tensor_split = buft_ctx->tensor_split;
    }

    struct dev_data {
        int cc;

        ggml_cuda_pool_alloc<char>   src0_dd_alloc;
        ggml_cuda_pool_alloc<float> src1_ddf_alloc;
        ggml_cuda_pool_alloc<char>  src1_ddq_alloc;
        ggml_cuda_pool_alloc<float>   dst_dd_alloc;

        char  *  src0_dd = nullptr;
        float * src1_ddf = nullptr; // float
        char  * src1_ddq = nullptr; // q8_1
        float *   dst_dd = nullptr;

        int64_t  row_low;
        int64_t row_high;
    };

    dev_data dev[GGML_CUDA_MAX_DEVICES];

    int used_devices = 0;

    for (int id = 0; id < ggml_backend_cuda_get_device_count(); ++id) {
        dev[id].cc = ggml_cuda_info().devices[id].cc;

        // by default, use all rows
        dev[id].row_low  = 0;
        dev[id].row_high = ne01;

        // for multi GPU, get the row boundaries from tensor split
        // and round to mul_mat_q tile sizes
        if (split) {
            const int64_t rounding = get_row_rounding(tensor_split);

            if (id != 0) {
                dev[id].row_low  = ne01*tensor_split[id];
                if (dev[id].row_low < ne01) {
                    dev[id].row_low -= dev[id].row_low % rounding;
                }
            }

            if (id != ggml_backend_cuda_get_device_count() - 1) {
                dev[id].row_high  = ne01*tensor_split[id + 1];
                if (dev[id].row_high < ne01) {
                    dev[id].row_high -= dev[id].row_high % rounding;
                }
            }
        }
    }

    for (int id = 0; id < ggml_backend_cuda_get_device_count(); ++id) {
        if ((!split && id != ctx.device) || dev[id].row_low == dev[id].row_high) {
            continue;
        }

        used_devices++;

        const bool src1_on_device = id == src1_ctx->device;
        const bool  dst_on_device = id == dst_ctx->device;

        ggml_cuda_set_device(id);
        cudaStream_t stream = ctx.stream(id, 0);

        if (src0_is_contiguous) {
            dev[id].src0_dd = split ? (char *) src0_extra->data_device[id] : (char *) src0->data;
        } else {
            // If src0 is not contiguous it will be copied to a temporary buffer.
            // This buffer needs to be cleared entirely because multiple regions will function as padding.
            const size_t nbytes_data    = ggml_nbytes(src0);
            const size_t nbytes_padding = ggml_row_size(src0->type, MATRIX_ROW_PADDING - ne00 % MATRIX_ROW_PADDING);
            dev[id].src0_dd = dev[id].src0_dd_alloc.alloc(ctx.pool(id), nbytes_data + nbytes_padding);
            CUDA_CHECK(cudaMemsetAsync(dev[id].src0_dd, 0, nbytes_data + nbytes_padding, stream));
        }

        // If src0 is on a temporary compute buffer (partial offloading) there may be some padding that needs to be cleared:
        if (ne00 % MATRIX_ROW_PADDING != 0 && ggml_is_quantized(src0->type) && ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE && src0->view_src == nullptr) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            const size_t nbytes_data    = ggml_row_size(src0->type, (dev[id].row_high - dev[id].row_low)*ne00);
            const size_t nbytes_padding = ggml_row_size(src0->type, MATRIX_ROW_PADDING - ne00 % MATRIX_ROW_PADDING);
            CUDA_CHECK(cudaMemsetAsync(dev[id].src0_dd + nbytes_data, 0, nbytes_padding, stream));
        }

        if (src1_on_device && src1_is_contiguous) {
            dev[id].src1_ddf = (float *) src1->data;
        } else {
            dev[id].src1_ddf = dev[id].src1_ddf_alloc.alloc(ctx.pool(id), ggml_nelements(src1));
        }

        if (quantize_src1) {
            size_t src_1_ddq_size = nrows1*src1_padded_col_size*q8_1_ts/q8_1_bs;
            if (quantize_src1 == quantize_mmq_q8_1_cuda) {
                src_1_ddq_size += get_mmq_x_max_host(dev[id].cc)*sizeof(block_q8_1_mmq);
            }

            const bool is_tq4 = (src0->type == GGML_TYPE_TQ4_0);
            const bool is_rotated_q8 =
                is_tq4 ||
                src0->type == GGML_TYPE_PQ5_0 ||
                src0->type == GGML_TYPE_PQ3_0 ||
                src0->type == GGML_TYPE_PQ4_0 ||
                src0->type == GGML_TYPE_PQ4_1;
            const bool can_cache_q8 = !split && id == ctx.device && src1_on_device && src1_is_contiguous && !is_rotated_q8 &&
                (quantize_src1 == quantize_row_q8_1_cuda || quantize_src1 == quantize_mmq_q8_1_cuda);
            void * cache_ptr = can_cache_q8 ? ctx.get_q8_1_cache_buf(src_1_ddq_size) : nullptr;

            if (cache_ptr != nullptr) {
                const int cache_mode = (quantize_src1 == quantize_row_q8_1_cuda)
                    ? 0
                    : (1 + (int) mmq_get_q8_1_ds_layout(src0->type));
                const int64_t s11 = nb11 / sizeof(float);
                const int64_t s12 = nb12 / sizeof(float);
                const int64_t s13 = nb13 / sizeof(float);
                const auto & ck = ctx.q8_1_cache;
                const bool hit = ck.valid && ck.mode == cache_mode && ck.src1_data == (const void *) dev[id].src1_ddf &&
                    ck.ne10 == ne10 && ck.ne11 == ne11 && ck.ne12 == ne12 && ck.ne13 == ne13 &&
                    ck.s11 == s11 && ck.s12 == s12 && ck.s13 == s13;
                dev[id].src1_ddq = (char *) cache_ptr;
                if (!hit) {
                    quantize_src1(
                        dev[id].src1_ddf, nullptr, dev[id].src1_ddq, src0->type, ne10,
                        s11, s12, s13, src1_padded_col_size, ne11, ne12, ne13, stream);
                    CUDA_CHECK(cudaGetLastError());
                    const ggml_tensor * base = src1->view_src ? src1->view_src : src1;
                    ctx.q8_1_cache.valid      = true;
                    ctx.q8_1_cache.src1_data  = (const void *) dev[id].src1_ddf;
                    ctx.q8_1_cache.base_start = (uintptr_t) base->data;
                    ctx.q8_1_cache.base_end   = ctx.q8_1_cache.base_start + ggml_nbytes(base);
                    ctx.q8_1_cache.ne10       = ne10;
                    ctx.q8_1_cache.ne11       = ne11;
                    ctx.q8_1_cache.ne12       = ne12;
                    ctx.q8_1_cache.ne13       = ne13;
                    ctx.q8_1_cache.s11        = s11;
                    ctx.q8_1_cache.s12        = s12;
                    ctx.q8_1_cache.s13        = s13;
                    ctx.q8_1_cache.mode       = cache_mode;
                }
            } else {
                dev[id].src1_ddq = dev[id].src1_ddq_alloc.alloc(ctx.pool(id), src_1_ddq_size);

                // TQ4_0 and non-fused MMQ PolarQuant types (PQ3_0/PQ5_0) require the FWHT scratch buffer.
                const bool needs_fwht_scratch = is_tq4 ||
                    (quantize_src1 == quantize_mmq_q8_1_cuda &&
                     (src0->type == GGML_TYPE_PQ3_0 || src0->type == GGML_TYPE_PQ5_0));
                if (needs_fwht_scratch) {
                    const size_t fwht_needed = nrows1 * src1_padded_col_size * sizeof(float);
                    set_fwht_buffer(ctx.get_fwht_tmp(fwht_needed), fwht_needed);
                }

                if (src1_on_device && src1_is_contiguous) {
                    quantize_src1(
                        dev[id].src1_ddf, nullptr, dev[id].src1_ddq, src0->type, ne10,
                        nb11/sizeof(float), nb12/sizeof(float), nb13/sizeof(float),
                        src1_padded_col_size, ne11, ne12, ne13, stream);
                    CUDA_CHECK(cudaGetLastError());
                }

                if (needs_fwht_scratch) {
                    set_fwht_buffer(nullptr, 0);
                }
            }
        }

        if (dst_on_device) {
            dev[id].dst_dd = (float *) dst->data;
        } else {
            const size_t size_dst_ddf = split ? (dev[id].row_high - dev[id].row_low)*ne1 : ggml_nelements(dst);
            dev[id].dst_dd = dev[id].dst_dd_alloc.alloc(ctx.pool(id), size_dst_ddf);
        }
    }

    // if multiple devices are used they need to wait for the main device
    // here an event is recorded that signals that the main device has finished calculating the input data
    if (split && used_devices > 1) {
        ggml_cuda_set_device(ctx.device);
        CUDA_CHECK(cudaEventRecord(src0_extra->events[ctx.device][0], ctx.stream()));
    }

    const int64_t src1_col_stride = split && used_devices > 1 ? MUL_MAT_SRC1_COL_STRIDE : ne11;
    for (int64_t src1_col_0 = 0; src1_col_0 < ne11; src1_col_0 += src1_col_stride) {
        const int64_t is = split ? (src1_col_0/src1_col_stride) % GGML_CUDA_MAX_STREAMS : 0;
        const int64_t src1_ncols = src1_col_0 + src1_col_stride > ne11 ? ne11 - src1_col_0 : src1_col_stride;

        for (int id = 0; id < ggml_backend_cuda_get_device_count(); ++id) {
            if ((!split && id != ctx.device) || dev[id].row_low == dev[id].row_high) {
                continue;
            }

            const bool src1_on_device = id == src1_ctx->device;
            const bool  dst_on_device = id == dst_ctx->device;
            const int64_t row_diff = dev[id].row_high - dev[id].row_low;

            ggml_cuda_set_device(id);
            cudaStream_t stream = ctx.stream(id, is);

            // wait for main GPU data if necessary
            if (split && (id != ctx.device || is != 0)) {
                CUDA_CHECK(cudaStreamWaitEvent(stream, src0_extra->events[ctx.device][0], 0));
            }

            for (int64_t i0 = 0; i0 < ne13*ne12; ++i0) {
                const int64_t i03 = i0 / ne12;
                const int64_t i02 = i0 % ne12;

                size_t src1_ddq_i_offset = i0*ne11 * src1_padded_col_size*q8_1_ts/q8_1_bs;
                if (quantize_src1 == quantize_mmq_q8_1_cuda) {
                    src1_ddq_i_offset += src1_col_0 * sizeof(block_q8_1_mmq);
                } else {
                    src1_ddq_i_offset += src1_col_0 * src1_padded_col_size*q8_1_ts/q8_1_bs;
                }

                // for split tensors the data begins at i0 == i0_offset_low
                const size_t nbytes_src0_matrix = ne01*ne00*src0_ts / src0_bs;
                char  *  src0_dd_i =  dev[id].src0_dd + ((i03/i03_divisor)*ne02 + (i02/i02_divisor)) * nbytes_src0_matrix;
                float * src1_ddf_i = dev[id].src1_ddf + (i0*ne11 + src1_col_0) * ne10;
                char  * src1_ddq_i = dev[id].src1_ddq +  src1_ddq_i_offset;
                float *   dst_dd_i =   dev[id].dst_dd + (i0*ne1  + src1_col_0) * (dst_on_device ? ne0 : row_diff);

                // the main device memory buffer can be on VRAM scratch, with space for all partial results
                // in that case an offset on dst_ddf_i is needed
                if (id == ctx.device) {
                    dst_dd_i += dev[id].row_low; // offset is 0 if no tensor split
                }

                // copy src0, src1 to device if necessary
                if (src1_is_contiguous) {
                    if (id != ctx.device) {
                        if (quantize_src1) {
                            char * src1_ddq_i_source = dev[ctx.device].src1_ddq + src1_ddq_i_offset;
                            if (quantize_src1 == quantize_mmq_q8_1_cuda) {
                                const size_t pitch = ne11*sizeof(block_q8_1_mmq);
                                const size_t width = src1_ncols*sizeof(block_q8_1_mmq);
                                const size_t height = src1_padded_col_size/(4*QK8_1);
                                CUDA_CHECK(ggml_cuda_Memcpy2DPeerAsync(src1_ddq_i, id, pitch, src1_ddq_i_source, ctx.device, pitch, width, height, stream));
                            } else {
                                CUDA_CHECK(cudaMemcpyPeerAsync(
                                    src1_ddq_i, id, src1_ddq_i_source, ctx.device, src1_ncols*src1_padded_col_size*q8_1_ts/q8_1_bs, stream));
                            }
                        } else {
                            float * src1_ddf_i_source = (float *) src1->data;
                            src1_ddf_i_source += (i0*ne11 + src1_col_0) * ne10;
                            CUDA_CHECK(cudaMemcpyPeerAsync(src1_ddf_i, id, src1_ddf_i_source, ctx.device,
                                                            src1_ncols*ne10*sizeof(float), stream));
                        }
                    }
                } else if (src1_on_device && !src1_is_contiguous) {
                    CUDA_CHECK(ggml_cuda_cpy_tensor_2d(
                                src1_ddf_i, src1, i03, i02, src1_col_0, src1_col_0+src1_ncols, stream));
                } else {
                    GGML_ABORT("fatal error");
                }

                if (quantize_src1 && !src1_is_contiguous) {
                    const bool needs_fwht_scratch = (src0->type == GGML_TYPE_TQ4_0) ||
                        (quantize_src1 == quantize_mmq_q8_1_cuda &&
                         (src0->type == GGML_TYPE_PQ3_0 || src0->type == GGML_TYPE_PQ5_0));
                    if (needs_fwht_scratch) {
                        const size_t fwht_needed = (size_t) src1_ncols * (size_t) src1_padded_col_size * sizeof(float);
                        set_fwht_buffer(ctx.get_fwht_tmp(fwht_needed), fwht_needed);
                    }
                    quantize_src1(
                        src1_ddf_i, nullptr, src1_ddq_i, src0->type, ne10, ne10, ne11*ne10, ne12*ne11*ne10,
                        src1_padded_col_size, src1_ncols, 1, 1, stream);
                    CUDA_CHECK(cudaGetLastError());
                    if (needs_fwht_scratch) {
                        set_fwht_buffer(nullptr, 0);
                    }
                }

                if (src1_col_0 == 0 && !src0_is_contiguous && i03 % i03_divisor == 0 && i02 % i02_divisor == 0) {
                    CUDA_CHECK(ggml_cuda_cpy_tensor_2d(
                        src0_dd_i, src0, i03/i03_divisor, i02/i02_divisor, dev[id].row_low, dev[id].row_high, stream));
                }

                // do the computation
                op(ctx, src0, src1, dst, src0_dd_i, src1_ddf_i, src1_ddq_i, dst_dd_i,
                    dev[id].row_low, dev[id].row_high, src1_ncols, src1_padded_col_size, stream);
                CUDA_CHECK(cudaGetLastError());

                // copy dst to host or other device if necessary
                if (!dst_on_device) {
                    void * dst_off_device = dst->data;
                    if (split) {
                        // src0 = weight matrix is saved as a transposed matrix for better memory layout.
                        // dst is NOT transposed.
                        // The outputs of matrix matrix multiplications can therefore NOT simply be concatenated for >1 GPU.
                        // Instead they need to be copied to the correct slice in ne0 = dst row index.
                        // If dst is a vector with ne0 == 1 then you don't have to do this but it still produces correct results.
                        float * dhf_dst_i = (float *) ((char *) dst_off_device + i02*nb2 + i03*nb3);
                        GGML_ASSERT(dst->nb[1] == ne0*sizeof(float));
                        dhf_dst_i += src1_col_0*ne0 + dev[id].row_low;
                        CUDA_CHECK(ggml_cuda_Memcpy2DPeerAsync(
                            dhf_dst_i, ctx.device, ne0*sizeof(float), dst_dd_i, id, row_diff*sizeof(float), row_diff*sizeof(float), src1_ncols, stream));
                    } else {
                        float * dhf_dst_i = (float *) ((char *) dst_off_device + i02*nb2 + i03*nb3);
                        GGML_ASSERT(dst->nb[1] == ne0*sizeof(float));
                        dhf_dst_i += src1_col_0*ne0;
                        CUDA_CHECK(cudaMemcpyAsync(dhf_dst_i, dst_dd_i, src1_ncols*ne0*sizeof(float), cudaMemcpyDeviceToDevice, stream));
                    }
                }

                // add event for the main device to wait on until other device is done
                if (split && (id != ctx.device || is != 0)) {
                    CUDA_CHECK(cudaEventRecord(src0_extra->events[id][is], stream));
                }
            }
        }
    }

    // main device waits for all other devices to be finished
    if (split && ggml_backend_cuda_get_device_count() > 1) {
        int64_t is_max = (ne11 + MUL_MAT_SRC1_COL_STRIDE - 1) / MUL_MAT_SRC1_COL_STRIDE;
        is_max = is_max <= GGML_CUDA_MAX_STREAMS ? is_max : GGML_CUDA_MAX_STREAMS;

        ggml_cuda_set_device(ctx.device);
        for (int id = 0; id < ggml_backend_cuda_get_device_count(); ++id) {
            if (dev[id].row_low == dev[id].row_high) {
                continue;
            }
            for (int64_t is = 0; is < is_max; ++is) {
                CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), src0_extra->events[id][is], 0));
            }
        }
    }
}

static __global__ void k_compute_batched_ptrs(
        const void * src0_as_f16, const void * src1_as_f16, char * dst,
        const void ** ptrs_src, void ** ptrs_dst,
        int64_t ne12, int64_t ne13,
        int64_t ne23,
        size_t  nb02, size_t  nb03,
        size_t  nb12, size_t  nb13,
        size_t  nbd2, size_t  nbd3,
        int64_t r2,   int64_t r3) {
    const int64_t i13 = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t i12 = blockIdx.y * blockDim.y + threadIdx.y;

    if (i13 >= ne13 || i12 >= ne12) {
        return;
    }

    const int64_t i03 = i13 / r3;
    const int64_t i02 = i12 / r2;

    ptrs_src[0*ne23 + i12 + i13*ne12] = (const char *) src0_as_f16 + i02*nb02 + i03*nb03;
    ptrs_src[1*ne23 + i12 + i13*ne12] = (const char *) src1_as_f16 + i12*nb12 + i13*nb13;
    ptrs_dst[0*ne23 + i12 + i13*ne12] = (      char *)         dst + i12*nbd2 + i13*nbd3;
}

// Type traits for mapping ggml types to CUDA/cuBLAS types
template<ggml_type T>
struct batched_mul_mat_traits;

template<>
struct batched_mul_mat_traits<GGML_TYPE_F32> {
    using cuda_type = float;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_32F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F32;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto get_nc_converter(ggml_type src_type) { return ggml_get_to_fp32_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_BF16> {
    using cuda_type = nv_bfloat16;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_16BF;
    static inline const ggml_type ggml_type_val = GGML_TYPE_BF16;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto get_nc_converter(ggml_type src_type) { return ggml_get_to_bf16_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_F16> {
    using cuda_type = half;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_16F;
    static inline const cudaDataType_t data_type = CUDA_R_16F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F16;
    static inline const half alpha = 1.0;
    static inline const half beta = 0.0;
    static inline const void* get_alpha() { static const half val = alpha; return &val; }
    static inline const void* get_beta() { static const half val = beta; return &val; }
    static inline auto get_nc_converter(ggml_type src_type) { return ggml_get_to_fp16_nc_cuda(src_type); }
};

template<ggml_type src0_type>
static void ggml_cuda_mul_mat_batched_cublas_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    using traits = batched_mul_mat_traits<src0_type>;
    using cuda_t = typename traits::cuda_type;

    GGML_ASSERT(!ggml_is_transposed(src0));
    GGML_ASSERT(!ggml_is_transposed(src1));
    GGML_ASSERT(!ggml_backend_buft_is_cuda_split(src0->buffer->buft));
    GGML_ASSERT(src0->type == src0_type);
    GGML_ASSERT(ggml_is_contiguous(dst));

    // Byte offsets and tensor dimensions are currently used in an inconsistent way for dst.
    // As long as dst is contiguous this does not matter though.

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t ne_dst = ggml_nelements(dst);
    cudaStream_t main_stream = ctx.stream();
    CUBLAS_CHECK(cublasSetStream(ctx.cublas_handle(), main_stream));

    float * dst_ddf = (float *) dst->data;
    const size_t ts_src1 = ggml_type_size(src1->type);
    GGML_ASSERT(nb10 == ts_src1);
    int64_t s11 = nb11 / ts_src1;
    int64_t s12 = nb12 / ts_src1;
    int64_t s13 = nb13 / ts_src1;

    const cuda_t * src0_ptr = nullptr;
    const cuda_t * src1_ptr = nullptr;

    ggml_cuda_pool_alloc<cuda_t> src0_alloc(ctx.pool());
    ggml_cuda_pool_alloc<cuda_t> src1_alloc(ctx.pool());

    bool is_src0_cont_2 = ggml_is_contiguous_2(src0);
    bool is_src1_cont_2 = ggml_is_contiguous_2(src1);

    // Handle src0
    src0_ptr = (const cuda_t *) src0->data;

    // Handle src1 - convert if necessary
    if (src1->type == src0_type) {
        src1_ptr = (const cuda_t *) src1->data;
    } else {
        // Convert src1 to target type using traits conversion functions
        const int64_t ne_src1 = ggml_nelements(src1);
        src1_alloc.alloc(ne_src1);

        const auto convert_func = traits::get_nc_converter(src1->type);
        GGML_ASSERT(convert_func != nullptr);
        convert_func(src1->data, src1_alloc.get(), ne10, ne11, ne12, ne13, s11, s12, s13, main_stream);
        src1_ptr = src1_alloc.get();
        s11 = ne10;
        s12 = ne11*s11;
        s13 = ne12*s12;

        is_src1_cont_2 = true;
    }

    // Setup destination buffer
    ggml_cuda_pool_alloc<cuda_t> dst_temp(ctx.pool());
    char * dst_t;
    size_t nbd2 = dst->nb[2];
    size_t nbd3 = dst->nb[3];

    cublasComputeType_t cu_compute_type = traits::compute_type;
    cudaDataType_t cu_data_type = traits::data_type;
    cudaDataType_t cu_data_type_a = traits::data_type;
    cudaDataType_t cu_data_type_b = traits::data_type;
    const void * alpha = traits::get_alpha();
    const void * beta = traits::get_beta();
    const float alpha_f32 = 1.0f;
    const float beta_f32 = 0.0f;

    if (ggml_cuda_mul_mat_prec(dst) == GGML_PREC_DEFAULT) {
        if constexpr (src0_type == GGML_TYPE_F32) {
            dst_t = (char *) dst_ddf;  // Direct F32 output
        } else {
            dst_t = (char *) dst_temp.alloc(ne_dst);
            nbd2 /= sizeof(float) / sizeof(cuda_t);
            nbd3 /= sizeof(float) / sizeof(cuda_t);
        }
    } else {
        dst_t = (char *) dst_ddf;
        cu_compute_type = CUBLAS_COMPUTE_32F;
        cu_data_type = CUDA_R_32F;
        alpha = &alpha_f32;
        beta = &beta_f32;
    }

    int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    if (GGML_CUDA_CC_IS_CDNA(cc) || GGML_CUDA_CC_IS_RDNA4(cc)) {
        cu_compute_type = CUBLAS_COMPUTE_32F;
        alpha = &alpha_f32;
        beta = &beta_f32;
    }

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    // broadcast factors
    const int64_t r2 = ne12/ne02;
    const int64_t r3 = ne13/ne03;

    // Honor an explicit GGML_PREC_F32 request for F32 GEMMs: the handle runs in
    // CUBLAS_TF32_TENSOR_OP_MATH mode by default, which lets COMPUTE_32F use
    // TF32 on Ampere+. Drop to DEFAULT_MATH for these calls (restored at the end).
    const bool full_f32_math = src0_type == GGML_TYPE_F32 && ggml_cuda_mul_mat_prec(dst) != GGML_PREC_DEFAULT;
    if (full_f32_math) {
        CUBLAS_CHECK(cublasSetMathMode(ctx.cublas_handle(), CUBLAS_DEFAULT_MATH));
    }

    const bool is_src0_strided = is_src0_cont_2 ||
        (ne02 == 1 && (nb03 % nb00) == 0) ||
        (ne03 == 1 && (nb02 % nb00) == 0);
    const bool is_src1_strided = is_src1_cont_2 ||
        (ne12 == 1 && (nb13 % ts_src1) == 0) ||
        (ne13 == 1 && (nb12 % ts_src1) == 0);

    if (r2 == 1 && r3 == 1 && is_src0_strided && is_src1_strided) {
        // with a [0, 2, 1, 3] perm. and ne02==1 the matrix strides need to be determined from dim 3:
        const int64_t sma = ne02 == 1 ? nb03/nb00 : nb02/nb00;
        const int64_t smb = ne12 == 1 ? s13       : s12;

        bool blaslt_ok = false;
        if (ggml_cuda_blaslt_is_enabled()) {
            ggml_blaslt_gemm_params lp{};
            lp.trans_a     = true;
            lp.trans_b     = false;
            lp.m           = ne01;
            lp.n           = ne11;
            lp.k           = ne10;
            lp.lda         = nb01 / nb00;
            lp.ldb         = s11;
            lp.ldc         = ne0;
            lp.ldd         = ne0;
            lp.batch_count = (int32_t) (ne12 * ne13);
            lp.stride_a    = sma;
            lp.stride_b    = smb;
            lp.stride_c    = ne1 * ne0;
            lp.stride_d    = ne1 * ne0;
            if constexpr (src0_type == GGML_TYPE_F32) {
                lp.dtype_a = GGML_BLASLT_DTYPE_F32;
                lp.dtype_b = GGML_BLASLT_DTYPE_F32;
            } else if constexpr (src0_type == GGML_TYPE_BF16) {
                lp.dtype_a = GGML_BLASLT_DTYPE_BF16;
                lp.dtype_b = GGML_BLASLT_DTYPE_BF16;
            } else {
                lp.dtype_a = GGML_BLASLT_DTYPE_F16;
                lp.dtype_b = GGML_BLASLT_DTYPE_F16;
            }
            const bool out_f32 = (dst_t == (char *) dst_ddf);
            lp.dtype_c = out_f32 ? GGML_BLASLT_DTYPE_F32 : lp.dtype_a;
            lp.dtype_d = lp.dtype_c;
            if (cu_compute_type == CUBLAS_COMPUTE_16F) {
                lp.compute = GGML_BLASLT_COMPUTE_16F;
            } else if (src0_type == GGML_TYPE_F32 && !full_f32_math) {
                lp.compute = GGML_BLASLT_COMPUTE_32F_FAST_TF32;
            } else {
                lp.compute = GGML_BLASLT_COMPUTE_32F;
            }
            lp.alpha = 1.0f;
            lp.beta  = 0.0f;
            lp.A     = src0_ptr;
            lp.B     = src1_ptr;
            lp.C     = dst_t;
            lp.D     = dst_t;
            blaslt_ok = ggml_cuda_blaslt_gemm_ctx(ctx, id, lp, main_stream);
        }

        if (!blaslt_ok) {
            // there is no broadcast and src0, src1 are contiguous across dims 2, 3
            // use cublasGemmStridedBatchedEx
            CUBLAS_CHECK(
            cublasGemmStridedBatchedEx(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, src0_ptr, cu_data_type_a, nb01/nb00, sma,     // strideA
                           src1_ptr, cu_data_type_b, s11,       smb,     // strideB
                    beta,     dst_t, cu_data_type,   ne0,       ne1*ne0, // strideC
                    ne12*ne13,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
#if defined(GGML_USE_HIP)
    } else if (r2 > 1 && r3 == 1 && ne03 == 1 && ne13 == 1 &&
               (nb02 % nb00) == 0 && (src1->type != src0_type || (nb12 % ts_src1) == 0)) {
        // On ROCm/hipBLAS, pointer-array hipblasGemmBatchedEx triggers per-call host staging
        // and Tensile heuristic overhead. For GQA (r2 > 1, ne03 == ne13 == 1), split into r2
        // strided-batched GEMMs (batch_count = ne02) using hipBLASLt / strided-batched hipBLAS.
        const int64_t sma = nb02 / nb00;
        const int64_t smb = r2 * s12;
        const int64_t smc = r2 * ne1 * ne0;
        const size_t  ts_dst = (cu_data_type == CUDA_R_32F) ? sizeof(float) : sizeof(cuda_t);
        for (int64_t g = 0; g < r2; ++g) {
            const cuda_t * src1_g = src1_ptr + g * s12;
            char         * dst_g  = dst_t + g * (size_t) (ne1 * ne0) * ts_dst;
            bool blaslt_ok = false;
            if (ggml_cuda_blaslt_is_enabled()) {
                ggml_blaslt_gemm_params lp{};
                lp.trans_a     = true;
                lp.trans_b     = false;
                lp.m           = ne01;
                lp.n           = ne11;
                lp.k           = ne10;
                lp.lda         = nb01 / nb00;
                lp.ldb         = s11;
                lp.ldc         = ne0;
                lp.ldd         = ne0;
                lp.batch_count = (int32_t) ne02;
                lp.stride_a    = sma;
                lp.stride_b    = smb;
                lp.stride_c    = smc;
                lp.stride_d    = smc;
                if constexpr (src0_type == GGML_TYPE_F32) {
                    lp.dtype_a = GGML_BLASLT_DTYPE_F32;
                    lp.dtype_b = GGML_BLASLT_DTYPE_F32;
                } else if constexpr (src0_type == GGML_TYPE_BF16) {
                    lp.dtype_a = GGML_BLASLT_DTYPE_BF16;
                    lp.dtype_b = GGML_BLASLT_DTYPE_BF16;
                } else {
                    lp.dtype_a = GGML_BLASLT_DTYPE_F16;
                    lp.dtype_b = GGML_BLASLT_DTYPE_F16;
                }
                const bool out_f32 = (dst_t == (char *) dst_ddf);
                lp.dtype_c = out_f32 ? GGML_BLASLT_DTYPE_F32 : lp.dtype_a;
                lp.dtype_d = lp.dtype_c;
                if (cu_compute_type == CUBLAS_COMPUTE_16F) {
                    lp.compute = GGML_BLASLT_COMPUTE_16F;
                } else if (src0_type == GGML_TYPE_F32 && !full_f32_math) {
                    lp.compute = GGML_BLASLT_COMPUTE_32F_FAST_TF32;
                } else {
                    lp.compute = GGML_BLASLT_COMPUTE_32F;
                }
                lp.alpha = 1.0f;
                lp.beta  = 0.0f;
                lp.A     = src0_ptr;
                lp.B     = src1_g;
                lp.C     = dst_g;
                lp.D     = dst_g;
                blaslt_ok = ggml_cuda_blaslt_gemm_ctx(ctx, id, lp, main_stream);
            }
            if (!blaslt_ok) {
                CUBLAS_CHECK(
                cublasGemmStridedBatchedEx(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N,
                        ne01, ne11, ne10,
                        alpha, src0_ptr, cu_data_type_a, nb01/nb00, sma,
                               src1_g,   cu_data_type_b, s11,       smb,
                        beta,  dst_g,    cu_data_type,   ne0,       smc,
                        ne02,
                        cu_compute_type,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
        }
#endif
    } else {
        // use cublasGemmBatchedEx
        const int64_t ne23 = ne12*ne13;

        ggml_cuda_pool_alloc<const void *> ptrs_src(ctx.pool(), 2*ne23);
        ggml_cuda_pool_alloc<      void *> ptrs_dst(ctx.pool(), 1*ne23);

        size_t src1_stride_size = sizeof(cuda_t);

        const int threads_x = 16;
        const int threads_y = 16;
        dim3 block_dims(threads_x, threads_y);

        dim3 grid_dims(
            (ne13 + threads_x - 1) / threads_x,
            (ne12 + threads_y - 1) / threads_y
        );
        k_compute_batched_ptrs<<<grid_dims, block_dims, 0, main_stream>>>(
                src0_ptr, src1_ptr, dst_t,
                ptrs_src.get(), ptrs_dst.get(),
                ne12, ne13,
                ne23,
                nb02, nb03,
                (src1->type == src0_type) ? nb12 : s12*src1_stride_size,
                (src1->type == src0_type) ? nb13 : s13*src1_stride_size,
                nbd2, nbd3,
                r2, r3);

        CUDA_CHECK(cudaGetLastError());

        CUBLAS_CHECK(
        cublasGemmBatchedEx(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, (const void **) (ptrs_src.get() + 0*ne23), cu_data_type_a, nb01/nb00,
                       (const void **) (ptrs_src.get() + 1*ne23), cu_data_type_b, s11,
                beta,  (      void **) (ptrs_dst.get() + 0*ne23), cu_data_type,   ne0,
                ne23,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    if (full_f32_math) {
        CUBLAS_CHECK(cublasSetMathMode(ctx.cublas_handle(), CUBLAS_TF32_TENSOR_OP_MATH));
    }

    // Convert output back to F32 if needed
    if (ggml_cuda_mul_mat_prec(dst) == GGML_PREC_DEFAULT && cu_data_type != CUDA_R_32F) {
        const to_fp32_cuda_t to_fp32_cuda = ggml_get_to_fp32_cuda(traits::ggml_type_val);
        to_fp32_cuda(dst_temp.get(), dst_ddf, ne_dst, main_stream);
    }
}

static void ggml_cuda_mul_mat_batched_cublas(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 || src0->type == GGML_TYPE_F32);

    switch (src0->type) {
        case GGML_TYPE_F32:
            ggml_cuda_mul_mat_batched_cublas_impl<GGML_TYPE_F32>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_mul_mat_batched_cublas_impl<GGML_TYPE_BF16>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_F16:
            ggml_cuda_mul_mat_batched_cublas_impl<GGML_TYPE_F16>(ctx, src0, src1, dst);
            break;
        default:
            GGML_ABORT("Unsupported type");
    }
}

static bool ggml_cuda_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                                          const ggml_tensor * ffn_gate,
                                          const ggml_tensor * glu,
                                          const ggml_tensor * ffn_up_bias = nullptr,
                                          const ggml_tensor * ffn_gate_bias = nullptr) {
    const bool has_bias = ffn_up_bias != nullptr || ffn_gate_bias != nullptr;

    if (has_bias && (!ffn_up_bias || !ffn_gate_bias)) {
        return false;
    }

    const bool is_mul_mat     = ffn_up->op == GGML_OP_MUL_MAT     && ffn_gate->op == GGML_OP_MUL_MAT     && glu->op == GGML_OP_GLU;
    const bool is_mul_mat_id  = ffn_up->op == GGML_OP_MUL_MAT_ID  && ffn_gate->op == GGML_OP_MUL_MAT_ID  && glu->op == GGML_OP_GLU;

    GGML_ASSERT(ffn_up && ffn_gate && glu);

    if (!is_mul_mat && !is_mul_mat_id) {
        return false;
    }

    const ggml_op expected_bias_op = is_mul_mat ? GGML_OP_ADD : GGML_OP_ADD_ID;

    if (has_bias) {
        if (ffn_up_bias->op != expected_bias_op || ffn_gate_bias->op != expected_bias_op) {
            return false;
        }

        if (glu->src[0] != ffn_gate_bias || glu->src[1] != ffn_up_bias) {
            return false;
        }

        if (expected_bias_op == GGML_OP_ADD) {
            const bool up_has_mul   = ffn_up_bias->src[0] == ffn_up || ffn_up_bias->src[1] == ffn_up;
            const bool gate_has_mul = ffn_gate_bias->src[0] == ffn_gate || ffn_gate_bias->src[1] == ffn_gate;
            if (!up_has_mul || !gate_has_mul) {
                return false;
            }
        } else { // GGML_OP_ADD_ID
            if (ffn_up_bias->src[0] != ffn_up || ffn_gate_bias->src[0] != ffn_gate) {
                return false;
            }
            if (ffn_up_bias->src[2] != ffn_up->src[2] || ffn_gate_bias->src[2] != ffn_gate->src[2]) {
                return false;
            }
        }
    } else {
        if (glu->src[0] != ffn_gate && glu->src[1] != ffn_up) {
            return false;
        }
    }

    if (ffn_up->src[0]->type != ffn_gate->src[0]->type || !ggml_are_same_shape(ffn_up->src[0], ffn_gate->src[0]) ||
        !ggml_are_same_stride(ffn_up->src[0], ffn_gate->src[0])) {
        return false;
    }

    if (ffn_up->src[1] != ffn_gate->src[1]) {
        return false;
    }

    if (ffn_up->src[2] && (ffn_up->src[2] != ffn_gate->src[2])) {
        return false;
    }

    static constexpr std::array<ggml_glu_op, 3> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI };

    if (std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) == valid_glu_ops.end()) {
        return false;
    }

    if (const bool swapped = ggml_get_op_params_i32(glu, 1); swapped) {
        return false;
    }

    const bool split = ggml_backend_buft_is_cuda_split(ffn_up->src[0]->buffer->buft) ||
                       ggml_backend_buft_is_cuda_split(ffn_gate->src[0]->buffer->buft);

    //TODO: add support for fusion for split buffers
    if (split) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;

    bool use_mul_mat_vec_f =
        (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32;

    const int cc      = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    use_mul_mat_vec_f = use_mul_mat_vec_f && ggml_cuda_should_use_mmvf(src0->type, cc, src0->ne, src0->nb, is_mul_mat_id ? src1->ne[2] : src1->ne[1]);

    const bool split = ggml_backend_buft_is_cuda_split(src0->buffer->buft) ||
                       ggml_backend_buft_is_cuda_split(src1->buffer->buft);

    //TODO: add support for fusion for split buffers
    if (split) {
        return false;
    }

    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
        return false;
    }


    return use_mul_mat_vec_f;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                   ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                   src0->view_src;

    const bool is_pq_type_fuse = src0->type == GGML_TYPE_PQ3_0 || src0->type == GGML_TYPE_PQ4_0 || src0->type == GGML_TYPE_PQ5_0 || src0->type == GGML_TYPE_PQ4_1;
    bool use_mul_mat_vec_q = ggml_is_quantized(src0->type) && !bad_padding_clear && !is_pq_type_fuse && src1->type == GGML_TYPE_F32 &&
                             dst->type == GGML_TYPE_F32 && src1->ne[1] <= MMVQ_MAX_BATCH_SIZE;

    // fusion is not universally faster on Pascal
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (cc <= GGML_CUDA_CC_PASCAL) {
        return false;
    }
    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
        return false;
    }


    const bool split = ggml_backend_buft_is_cuda_split(src0->buffer->buft) ||
                       ggml_backend_buft_is_cuda_split(src1->buffer->buft);

    //TODO: add support for fusion for split buffers
    if (split) {
        return false;
    }

    return use_mul_mat_vec_q;
}

static void ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const bool split = ggml_backend_buft_is_cuda_split(src0->buffer->buft);

    // If src0 is a temporary compute buffer it may have some padding that needs to be cleared for mul_mat_vec_q or mul_mat_q.
    // But if src0 is also a view of another tensor then this cannot be done safely because it may overwrite valid tensor data.
    // Therefore, in such cases use cuBLAS.
    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
        && ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src;

    bool use_mul_mat_vec_f = (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16)
        && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32;
    // The F32 mmf kernel runs on TF32 tensor cores (mma m16n8k8 tf32, ~10-bit
    // mantissa). Fine for inference throughput, but a node that requests
    // GGML_PREC_F32 (e.g. training graphs of precision-sensitive models) must
    // get a true-F32 GEMM instead (mmvf FMA or cuBLAS sgemm in DEFAULT_MATH).
    bool use_mul_mat_f     = !ggml_is_quantized(src0->type)
        && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32
        && (src0->type != GGML_TYPE_F32 || ggml_cuda_mul_mat_prec(dst) == GGML_PREC_DEFAULT);
    // PQ3_0/PQ5_0/PQ4_1 use FWHT rotation — routed to custom kernels, not mmvq.
    // PQ4_0 uses mmvq with FWHT in the quantize path (vec_dot_pq4_0_q8_1).
    const bool is_pq_type = src0->type == GGML_TYPE_PQ3_0 || src0->type == GGML_TYPE_PQ5_0 || src0->type == GGML_TYPE_PQ4_1;
    bool use_mul_mat_vec_q = ggml_is_quantized(src0->type) && !bad_padding_clear && !is_pq_type
        && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32
        && src1->ne[1] <= MMVQ_MAX_BATCH_SIZE;
    bool use_mul_mat_q     = ggml_is_quantized(src0->type) && !bad_padding_clear
        && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32;

    bool any_gpus_with_slow_fp16 = false;

    if (split) {
        ggml_backend_cuda_split_buffer_type_context * buft_ctx = (ggml_backend_cuda_split_buffer_type_context *) src0->buffer->buft->context;
        auto & tensor_split = buft_ctx->tensor_split;
        for (int id = 0; id < ggml_backend_cuda_get_device_count(); ++id) {
            // skip devices that are not going to do any work:
            if (tensor_split[id] >= (id + 1 < ggml_backend_cuda_get_device_count() ? tensor_split[id + 1] : 1.0f)) {
                continue;
            }

            const int cc            = ggml_cuda_info().devices[id].cc;
            const int warp_size     = ggml_cuda_info().devices[id].warp_size;
            use_mul_mat_q           = use_mul_mat_q             && ggml_cuda_should_use_mmq(src0->type, cc, src1->ne[1], /*n_experts=*/0);
            use_mul_mat_f           = use_mul_mat_f             && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[1], /*mul_mat_id=*/false);
            use_mul_mat_vec_f       = use_mul_mat_vec_f         && ggml_cuda_should_use_mmvf(src0->type, cc, src0->ne, src0->nb, src1->ne[1]);
            any_gpus_with_slow_fp16 = any_gpus_with_slow_fp16   || !fast_fp16_hardware_available(cc);
        }
    } else {
        const int cc            = ggml_cuda_info().devices[ctx.device].cc;
        const int warp_size     = ggml_cuda_info().devices[ctx.device].warp_size;
        use_mul_mat_q           = use_mul_mat_q             && ggml_cuda_should_use_mmq(src0->type, cc, src1->ne[1], /*n_experts=*/0);
        use_mul_mat_f           = use_mul_mat_f             && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[1], /*mul_mat_id=*/false);
        use_mul_mat_vec_f       = use_mul_mat_vec_f         && ggml_cuda_should_use_mmvf(src0->type, cc, src0->ne, src0->nb, src1->ne[1]);
        any_gpus_with_slow_fp16 = any_gpus_with_slow_fp16   || !fast_fp16_hardware_available(cc);
    }

    // debug helpers
    //printf("src0: %8d %8d %8d %8d\n", src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3]);
    //printf("      %8d %8d %8d %8d\n", src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3]);
    //printf("src1: %8d %8d %8d %8d\n", src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3]);
    //printf("      %8d %8d %8d %8d\n", src1->nb[0], src1->nb[1], src1->nb[2], src1->nb[3]);
    //printf("src0 is contiguous %d, transposed %d, type = %s, name = %s\n", ggml_is_contiguous(src0), ggml_is_transposed(src0), ggml_type_name(src0->type), src0->name);
    //printf("src1 is contiguous %d, transposed %d, type = %s, name = %s\n", ggml_is_contiguous(src1), ggml_is_transposed(src1), ggml_type_name(src1->type), src1->name);

    //TODO update for generic tensor parallelism
    const int cc                 = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    bool use_batched_cublas_f16  = src0->type == GGML_TYPE_F16 && (src1->type == GGML_TYPE_F16 || !any_gpus_with_slow_fp16);
    bool use_batched_cublas_bf16 = src0->type == GGML_TYPE_BF16 && bf16_mma_hardware_available(cc);
    bool use_batched_cublas_f32  = src0->type == GGML_TYPE_F32;

    // PQ4_1 uses custom kernel (FWHT rotation in custom dispatch).
    if (!split && src0->type == GGML_TYPE_PQ4_1 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
        ggml_cuda_mul_mat_pq4_1(ctx, src0, src1, nullptr, dst);
        return;
    }

    // PQ4_0 now uses mmvq (FWHT in quantize path). PP falls through to mmq.
    if (!split && use_mul_mat_vec_f) {
        // the custom F16 vector kernel can be used over batched cuBLAS GEMM
        // but this is only faster for GPUs without tensor cores or with a thin src0 matrix (particularly KQV in attention)
        ggml_cuda_mul_mat_vec_f(ctx, src0, src1, nullptr, dst);
    } else if (!split && use_mul_mat_f) {
        ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst);
    } else if (!split && use_mul_mat_vec_q) {
        ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst);
    } else if (!split && use_mul_mat_q) {
        ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst);
    } else if (!split && (use_batched_cublas_f16 || use_batched_cublas_bf16 || use_batched_cublas_f32)
        && !ggml_is_transposed(src0) && !ggml_is_transposed(src1) && src1->ne[2]*src1->ne[3] > 1) {
        // general KQ + KQV multi-batch without FlashAttention
        ggml_cuda_mul_mat_batched_cublas(ctx, src0, src1, dst);
    } else if (use_mul_mat_vec_f) {
        ggml_cuda_op_mul_mat(ctx, src0, src1, dst, ggml_cuda_op_mul_mat_vec_f, nullptr);
    } else if (use_mul_mat_vec_q) {
        ggml_cuda_op_mul_mat(ctx, src0, src1, dst, ggml_cuda_op_mul_mat_vec_q, quantize_row_q8_1_cuda);
    } else if (use_mul_mat_q) {
        ggml_cuda_op_mul_mat(ctx, src0, src1, dst, ggml_cuda_op_mul_mat_q, quantize_mmq_q8_1_cuda);
    } else {
        ggml_cuda_op_mul_mat(ctx, src0, src1, dst, ggml_cuda_op_mul_mat_cublas, nullptr);
    }
}

static bool ggml_cuda_try_fuse_mul_mat_blaslt_bias(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor *         mm_node,
        ggml_tensor *               bias_node,
        const ggml_tensor *         bias_tensor) {
    if (!ggml_cuda_blaslt_is_enabled()) {
        return false;
    }
    const ggml_tensor * src0 = mm_node->src[0];
    const ggml_tensor * src1 = mm_node->src[1];
    if (!src0 || !src1 || !bias_tensor || !bias_node) {
        return false;
    }
    if (bias_node->type != GGML_TYPE_F32 || bias_tensor->type != GGML_TYPE_F32) {
        return false;
    }
    // Single-device contiguous 2D dense matmul (ne1 >= 8) + 1D broadcast bias [ne0, 1, 1, 1].
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) ||
        !ggml_is_contiguous(bias_tensor) || !ggml_is_contiguous(bias_node)) {
        return false;
    }
    if (src0->buffer && ggml_backend_buft_is_cuda_split(src0->buffer->buft)) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (src1->ne[1] < 8) {
        return false;
    }
    if (bias_tensor->ne[0] != mm_node->ne[0] ||
        bias_tensor->ne[1] != 1 || bias_tensor->ne[2] != 1 || bias_tensor->ne[3] != 1) {
        return false;
    }
    if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_BF16) {
        return false;
    }

    const int id = ctx.device;
    const int cc = ggml_cuda_info().devices[id].cc;
    cudaStream_t stream = ctx.stream();

    ggml_blaslt_gemm_params lp{};
    lp.trans_a    = true;
    lp.trans_b    = false;
    lp.m          = src0->ne[1];
    lp.n          = src1->ne[1];
    lp.k          = src0->ne[0];
    lp.lda        = src0->ne[0];
    lp.ldb        = src1->ne[0];
    lp.ldc        = bias_node->ne[0];
    lp.ldd        = bias_node->ne[0];
    lp.dtype_c    = GGML_BLASLT_DTYPE_F32;
    lp.dtype_d    = GGML_BLASLT_DTYPE_F32;
    lp.epilogue   = GGML_BLASLT_EPILOGUE_BIAS;
    lp.bias_dtype = GGML_BLASLT_DTYPE_F32;
    lp.alpha      = 1.0f;
    lp.beta       = 0.0f;
    lp.C          = bias_node->data;
    lp.D          = bias_node->data;
    lp.bias       = bias_tensor->data;

    ggml_cuda_pool_alloc<half>        src1_f16(ctx.pool(id));
    ggml_cuda_pool_alloc<nv_bfloat16> src1_bf16(ctx.pool(id));
    ggml_cuda_pool_alloc<float>       src1_f32(ctx.pool(id));

    if (src0->type == GGML_TYPE_BF16 && bf16_mma_hardware_available(cc)) {
        const nv_bfloat16 * s1_ptr = nullptr;
        if (src1->type == GGML_TYPE_BF16) {
            s1_ptr = (const nv_bfloat16 *) src1->data;
        } else {
            const to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(src1->type);
            if (!to_bf16) {
                return false;
            }
            const size_t ne = (size_t) src1->ne[0] * (size_t) src1->ne[1];
            src1_bf16.alloc(ne);
            to_bf16(src1->data, src1_bf16.get(), ne, stream);
            s1_ptr = src1_bf16.get();
        }
        lp.dtype_a = GGML_BLASLT_DTYPE_BF16;
        lp.dtype_b = GGML_BLASLT_DTYPE_BF16;
        lp.compute = GGML_BLASLT_COMPUTE_32F;
        lp.A       = src0->data;
        lp.B       = s1_ptr;
        return ggml_cuda_blaslt_gemm_ctx(ctx, id, lp, stream);
    }

    if (src0->type == GGML_TYPE_F16 && fast_fp16_hardware_available(cc)) {
        const half * s1_ptr = nullptr;
        if (src1->type == GGML_TYPE_F16) {
            s1_ptr = (const half *) src1->data;
        } else {
            const to_fp16_cuda_t to_f16 = ggml_get_to_fp16_cuda(src1->type);
            if (!to_f16) {
                return false;
            }
            const size_t ne = (size_t) src1->ne[0] * (size_t) src1->ne[1];
            src1_f16.alloc(ne);
            to_f16(src1->data, src1_f16.get(), ne, stream);
            s1_ptr = src1_f16.get();
        }
        lp.dtype_a = GGML_BLASLT_DTYPE_F16;
        lp.dtype_b = GGML_BLASLT_DTYPE_F16;
        lp.compute = GGML_BLASLT_COMPUTE_32F;
        lp.A       = src0->data;
        lp.B       = s1_ptr;
        return ggml_cuda_blaslt_gemm_ctx(ctx, id, lp, stream);
    }

    if (src0->type == GGML_TYPE_F32) {
        const float * s1_ptr = nullptr;
        if (src1->type == GGML_TYPE_F32) {
            s1_ptr = (const float *) src1->data;
        } else {
            const to_fp32_cuda_t to_f32 = ggml_get_to_fp32_cuda(src1->type);
            if (!to_f32) {
                return false;
            }
            const size_t ne = (size_t) src1->ne[0] * (size_t) src1->ne[1];
            src1_f32.alloc(ne);
            to_f32(src1->data, src1_f32.get(), ne, stream);
            s1_ptr = src1_f32.get();
        }
        const bool full_f32_math = ggml_cuda_mul_mat_prec(mm_node) != GGML_PREC_DEFAULT;
        lp.dtype_a = GGML_BLASLT_DTYPE_F32;
        lp.dtype_b = GGML_BLASLT_DTYPE_F32;
        lp.compute = full_f32_math ? GGML_BLASLT_COMPUTE_32F : GGML_BLASLT_COMPUTE_32F_FAST_TF32;
        lp.A       = src0->data;
        lp.B       = s1_ptr;
        return ggml_cuda_blaslt_gemm_ctx(ctx, id, lp, stream);
    }

    return false;
}

// Fused LoRA matmul: Y = W^T @ X + scale * B^T @ (A^T @ X)
//
// Strategy: Use ggml_cuda_mul_mat for W^T @ X (uses optimal kernel per quant type).
// For LoRA: compute A^T @ X via cuBLAS, then accumulate scale * B^T @ tmp directly
// into Y via cuBLAS with beta=1.0 (fuses the scale + add into one call).
// Net savings: 2 kernel launches per LoRA weight (ggml_scale + ggml_add eliminated).
//
// cuBLAS SGEMM launch overhead is ~3-5μs per call. With 245 LoRA weights and 2 calls each,
// that's ~490 calls = ~2ms overhead per step. The decomposed path has 245×4=980 kernel
// launches for scale+add alone. So net we save ~490 launches = ~1-2ms per step.
// Fused LoRA matmul kernel: Y += scale * B^T @ (A^T @ X) in a single launch.
// Two phases using shared memory staging:
//   Phase 1: Each warp reduces over K (hidden_in) to produce tmp[rank] per sequence position
//   Phase 2: Grid-stride dot product over N (hidden_out) using tmp from shared memory
// Eliminates intermediate buffer and reduces kernel launches from 3 to 1 per LoRA weight.
template <int RANK, int S_TILE>
static __global__ void k_fused_lora_mm(
        float * __restrict__ Y,       // [hidden_out, seq_len] col-major (already has W^T@X)
        const float * __restrict__ A, // [hidden_in, rank] col-major
        const float * __restrict__ B, // [rank, hidden_out] col-major
        const float * __restrict__ X, // [hidden_in, seq_len] col-major
        const float scale,
        const int hidden_in,
        const int hidden_out,
        const int seq_len) {

    const int s = blockIdx.x * S_TILE + threadIdx.y;
    const int lane = threadIdx.x;

    extern __shared__ float smem[];  // [S_TILE][RANK]

    // ===== Phase 1: tmp[r] = sum_k( A[k][r] * X[k][s] ) =====
    float acc[RANK];
    #pragma unroll
    for (int r = 0; r < RANK; r++) {
        acc[r] = 0.0f;
    }

    if (s < seq_len) {
        const float * X_col = X + (int64_t)s * hidden_in;

        // Vectorized float4 loads when hidden_in is aligned
        const int k_end_vec = (hidden_in / (WARP_SIZE * 4)) * (WARP_SIZE * 4);
        for (int k = lane * 4; k < k_end_vec; k += WARP_SIZE * 4) {
            const float4 x4 = *reinterpret_cast<const float4 *>(X_col + k);
            #pragma unroll
            for (int r = 0; r < RANK; r++) {
                const float4 a4 = *reinterpret_cast<const float4 *>(A + (int64_t)r * hidden_in + k);
                acc[r] += a4.x * x4.x + a4.y * x4.y + a4.z * x4.z + a4.w * x4.w;
            }
        }
        // Handle remainder
        for (int k = k_end_vec + lane; k < hidden_in; k += WARP_SIZE) {
            const float x_val = X_col[k];
            #pragma unroll
            for (int r = 0; r < RANK; r++) {
                acc[r] += A[(int64_t)r * hidden_in + k] * x_val;
            }
        }
    }

    // Warp reduce each rank value
    #pragma unroll
    for (int r = 0; r < RANK; r++) {
        acc[r] = warp_reduce_sum(acc[r]);
    }

    // Lane 0 writes to shared memory
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < RANK; r++) {
            smem[threadIdx.y * RANK + r] = acc[r];
        }
    }

    __syncthreads();

    // ===== Phase 2: Y[n][s] += scale * sum_r( B[r][n] * tmp[r] ) =====
    if (s >= seq_len) {
        return;
    }

    // Load this warp's tmp values from shared memory
    float my_tmp[RANK];
    #pragma unroll
    for (int r = 0; r < RANK; r++) {
        my_tmp[r] = smem[threadIdx.y * RANK + r];
    }

    // Grid-stride over N (hidden_out) — each lane handles stride-32 output rows
    float * Y_col = Y + (int64_t)s * hidden_out;

    for (int n = lane; n < hidden_out; n += WARP_SIZE) {
        // Load B[r][n] for all ranks (B is [rank, hidden_out] col-major → B[r][n] at n*rank+r)
        float dot = 0.0f;
        const float * B_n = B + (int64_t)n * RANK;

        if constexpr (RANK == 16) {
            // Optimized: 4 float4 loads for rank=16
            const float4 b0 = *reinterpret_cast<const float4 *>(B_n + 0);
            const float4 b1 = *reinterpret_cast<const float4 *>(B_n + 4);
            const float4 b2 = *reinterpret_cast<const float4 *>(B_n + 8);
            const float4 b3 = *reinterpret_cast<const float4 *>(B_n + 12);
            dot = b0.x*my_tmp[0]  + b0.y*my_tmp[1]  + b0.z*my_tmp[2]  + b0.w*my_tmp[3]
                + b1.x*my_tmp[4]  + b1.y*my_tmp[5]  + b1.z*my_tmp[6]  + b1.w*my_tmp[7]
                + b2.x*my_tmp[8]  + b2.y*my_tmp[9]  + b2.z*my_tmp[10] + b2.w*my_tmp[11]
                + b3.x*my_tmp[12] + b3.y*my_tmp[13] + b3.z*my_tmp[14] + b3.w*my_tmp[15];
        } else {
            #pragma unroll
            for (int r = 0; r < RANK; r++) {
                dot += B_n[r] * my_tmp[r];
            }
        }

        Y_col[n] += scale * dot;
    }
}

template <int RANK>
static void launch_fused_lora_mm(
        float * Y, const float * A, const float * B, const float * X,
        float scale, int hidden_in, int hidden_out, int seq_len, cudaStream_t stream) {
    // S_TILE selection based on seq_len for good SM occupancy
    if (seq_len <= 256) {
        constexpr int S_TILE = 2;
        const dim3 block(WARP_SIZE, S_TILE);
        const dim3 grid((seq_len + S_TILE - 1) / S_TILE);
        const int smem = S_TILE * RANK * sizeof(float);
        k_fused_lora_mm<RANK, S_TILE><<<grid, block, smem, stream>>>(
            Y, A, B, X, scale, hidden_in, hidden_out, seq_len);
    } else {
        constexpr int S_TILE = 4;
        const dim3 block(WARP_SIZE, S_TILE);
        const dim3 grid((seq_len + S_TILE - 1) / S_TILE);
        const int smem = S_TILE * RANK * sizeof(float);
        k_fused_lora_mm<RANK, S_TILE><<<grid, block, smem, stream>>>(
            Y, A, B, X, scale, hidden_in, hidden_out, seq_len);
    }
}

static void ggml_cuda_mul_mat_lora(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * W = dst->src[0];
    const ggml_tensor * X = dst->src[1];
    const ggml_tensor * A = dst->src[2];
    const ggml_tensor * B = dst->src[3];
    const float scale = ggml_get_op_params_f32(dst, 0);

    const int64_t hidden_in  = W->ne[0];
    const int64_t hidden_out = W->ne[1];
    const int64_t seq_len    = X->ne[1];
    const int64_t rank       = A->ne[1];

    GGML_ASSERT(A->type == GGML_TYPE_F32);
    GGML_ASSERT(B->type == GGML_TYPE_F32);

    cudaStream_t stream = ctx.stream();

    // Step 1: Y = W^T @ X (uses ggml's optimal kernel: mmq for quant, mmf for float)
    ggml_cuda_mul_mat(ctx, W, X, dst);

    // Step 2: Y += scale * B^T @ (A^T @ X) via cuBLAS with pre-allocated temp buffer.
    // cuBLAS uses tensor cores and is faster than custom warp kernels for these GEMM sizes.
    // With CUDA graph capture, cuBLAS launch overhead is zero (captured and replayed).
    // The custom k_fused_lora_mm kernel is preserved above for potential future use on
    // architectures where cuBLAS overhead is significant.
    float * Y_data = (float *)dst->data;
    const float * X_data = (const float *)X->data;
    const float * A_data = (const float *)A->data;
    const float * B_data = (const float *)B->data;

    const size_t tmp_bytes = rank * seq_len * sizeof(float);
    float * tmp_buf = ctx.get_lora_tmp(tmp_bytes, stream);
    cublasHandle_t handle = ctx.cublas_handle();
    const float one = 1.0f, zero = 0.0f;

    // The cuBLAS handle runs F32 GEMMs on TF32 tensor cores. A node flagged exact (ggml_mul_mat_set_exact: qwen4exp) or asked for GGML_PREC_F32 must not: drop to full-F32
    // math for the two LoRA GEMMs (restored below). W x above already honors the same request through ggml_cuda_mul_mat.
    const bool lora_full_f32 = ggml_cuda_mul_mat_prec(dst) != GGML_PREC_DEFAULT;
    if (lora_full_f32) {
        CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));
    }

    // tmp = A^T @ X  [rank, seq_len]
    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
        (int)rank, (int)seq_len, (int)hidden_in,
        &one,
        A_data, (int)hidden_in,
        X_data, (int)hidden_in,
        &zero,
        tmp_buf, (int)rank));

    // Y += scale * B^T @ tmp  [hidden_out, seq_len]
    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
        (int)hidden_out, (int)seq_len, (int)rank,
        &scale,
        B_data, (int)rank,
        tmp_buf, (int)rank,
        &one,
        Y_data, (int)hidden_out));

    if (lora_full_f32) {
        CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH));
    }
}

// Returns true when ggml_cuda_mul_mat_id takes the per-expert fallback path,
// which calls cudaStreamSynchronize and therefore cannot be captured in a CUDA
// graph. MUST mirror the dispatch in ggml_cuda_mul_mat_id exactly; the
// GGML_ASSERT at the fallback entry enforces that in every build.
// Divergence from upstream ebb546b7e: no get_mmvq_mmid_max_batch (our mmvq-mmid
// is ne[2]==1 only, see mmvq.cu GGML_ASSERT), no AMD mmvf batch branch (we have
// no such dispatch), plus our PQ quant types.
// F32 expert weights on an exact-flagged MUL_MAT_ID: the mmf kernel multiplies on TF32 tensor cores (10-bit mantissa), so the node takes the per-expert
// true-F32 GEMM instead (qwen4exp checks its F32 conversion at 3e-5; the quantized and BF16 conversions never reach this)
static bool ggml_cuda_mmid_f32_exact(const ggml_tensor * dst) {
    return dst->src[0]->type == GGML_TYPE_F32 && ggml_cuda_mul_mat_prec(dst) == GGML_PREC_F32;
}

// [TAG_MUL_MAT_ID_CUDA_GRAPHS]
static bool ggml_cuda_mul_mat_id_needs_sync(const ggml_tensor * dst, const int cc) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return true;
    }

    // PQ4_1 single-token MoE: fused kernel with ids, graph-compatible (see dispatch below)
    if (src0->type == GGML_TYPE_PQ4_1 && src1->ne[1] == 1) {
        return false;
    }

    if (dst->ne[2] == 1) {
        // mirrors is_pq_no_mmvq in the dispatch
        const bool is_pq_no_mmvq = src0->type == GGML_TYPE_PQ3_0 || src0->type == GGML_TYPE_PQ5_0
                                || src0->type == GGML_TYPE_PQ4_1;
        if (!is_pq_no_mmvq) {
            return false; // mmvq (quantized) or mmvf (float) single-batch path
        }
    }

    if (ggml_cuda_should_use_mmq(src0->type, cc, src1->ne[2], /*n_experts=*/src0->ne[2])) {
        return false;
    }
    if (ggml_cuda_should_use_mmf(src0->type, cc, WARP_SIZE, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true) && !ggml_cuda_mmid_f32_exact(dst)) {
        return false;
    }
    return true;
}

static void ggml_cuda_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(!ggml_backend_buft_is_cuda_split(src0->buffer->buft) && "mul_mat_id does not support split buffers");

    GGML_TENSOR_BINARY_OP_LOCALS

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    // PQ4_1 single-token MoE: use fused kernel with ids (fast, graph-compatible).
    // Multi-token MoE falls through to per-expert fallback below.
    const int64_t ntokens_id = src1->ne[1];
    if (src0->type == GGML_TYPE_PQ4_1 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32
            && ntokens_id == 1) {
        ggml_cuda_mul_mat_pq4_1(ctx, src0, src1, ids, dst);
        return;
    }

    if (src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
        if (ne2 == 1) {
            // PQ3_0/PQ5_0 fall through to mmq (FWHT handled by quantize_mmq_q8_1_fwht_128).
            // PQ4_0 uses mmvq with FWHT in the quantize path.
            // PQ4_1 uses custom kernels — skip mmvq/mmq, fall through to per-expert fallback.
            const bool is_pq_no_mmvq = src0->type == GGML_TYPE_PQ3_0 || src0->type == GGML_TYPE_PQ5_0
                                    || src0->type == GGML_TYPE_PQ4_1;
            if (ggml_is_quantized(src0->type) && !is_pq_no_mmvq) {
                ggml_cuda_mul_mat_vec_q(ctx, src0, src1, ids, dst);
                return;
            } else if (!is_pq_no_mmvq) {
                ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, dst);
                return;
            }
            // PQ types fall through to mmq path below
        }

        if (ggml_cuda_should_use_mmq(src0->type, cc, ne12, /*n_experts=*/ne02)) {
            ggml_cuda_mmid_zero_skipped((const char *) ids->data, ids->nb[0], ids->nb[1], ids->ne[0], ids->ne[0]*ids->ne[1],
                (char *) dst->data, nb1, nb2, ne0, ctx.stream());
            ggml_cuda_mul_mat_q(ctx, src0, src1, ids, dst);
            return;
        }

        if (ggml_cuda_should_use_mmf(src0->type, cc, WARP_SIZE, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true) && !ggml_cuda_mmid_f32_exact(dst)) {
            ggml_cuda_mmid_zero_skipped((const char *) ids->data, ids->nb[0], ids->nb[1], ids->ne[0], ids->ne[0]*ids->ne[1],
                (char *) dst->data, nb1, nb2, ne0, ctx.stream());
            ggml_cuda_mul_mat_f(ctx, src0, src1, ids, dst);
            return;
        }
    }

    // this path must not be reached while recording a CUDA graph: it synchronizes the stream
    // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
    GGML_ASSERT(ggml_cuda_mul_mat_id_needs_sync(dst, cc));

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const ggml_type type_src1_sorted = (src0->type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc))
        || ggml_is_quantized(src0->type) ? GGML_TYPE_F32 : src0->type;
    const ggml_type type_dst_sorted  = GGML_TYPE_F32;
    const size_t ts_src1_sorted = ggml_type_size(type_src1_sorted);
    const size_t ts_dst_sorted  = ggml_type_size(type_dst_sorted);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;

    std::vector<int32_t> ids_to_sorted_host;
    ids_to_sorted_host.reserve(2*ne_get_rows);   // the first ne_get_rows entries: pair positions in expert order (only n_computed are read)
    std::vector<int32_t> ids_from_sorted_host(ne_get_rows);

    ggml_cuda_pool_alloc<int32_t> ids_buf_dev(ctx.pool(), 2*ne_get_rows);

    std::vector<int32_t> tokens_per_expert(ne02);

    ggml_cuda_pool_alloc<char> src1_sorted(ctx.pool(), ne12*n_expert_used*ne10*ts_src1_sorted);
    ggml_cuda_pool_alloc<char>  dst_sorted(ctx.pool(), (ne2*n_expert_used + 1)* ne0*ts_dst_sorted);   // + one zero row: where the skipped (negative id) pairs read from

    std::vector<char> ids_host(ggml_nbytes(ids));
    CUDA_CHECK(cudaMemcpyAsync(ids_host.data(), ids->data, ggml_nbytes(ids), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // counting sort of the (token, slot) pairs by expert: O(pairs + experts) (the former loop over every expert x every pair was O(experts x pairs) on the host, 17 ms
    // for 64 k rows and 256 experts). A negative id is a skipped pair: no row is computed, its output row is the zero row at the end of dst_sorted. A token may list one
    // expert in several slots, each slot is its own row, in ascending (token, slot) order inside an expert.
    const auto pair_id = [&](int64_t i12, int64_t iex) { return *(const int32_t *)(ids_host.data() + i12*ids->nb[1] + iex*ids->nb[0]); };
    for (int64_t i12 = 0; i12 < ne12; ++i12) {
        for (int64_t iex = 0; iex < n_expert_used; ++iex) {
            const int32_t e = pair_id(i12, iex);
            assert(e < ne02);
            if (e >= 0) {
                tokens_per_expert[e]++;
            }
        }
    }
    std::vector<int32_t> cursor(ne02);
    int32_t n_computed32 = 0;
    for (int64_t i02 = 0; i02 < ne02; ++i02) {
        cursor[i02] = n_computed32;
        n_computed32 += tokens_per_expert[i02];
    }
    const int64_t n_computed = n_computed32;
    GGML_ASSERT(n_computed <= ne_get_rows);
    if (n_computed == 0) {
        CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), stream));
        return;
    }
    ids_to_sorted_host.assign(ne_get_rows, 0);
    for (int64_t i12 = 0; i12 < ne12; ++i12) {
        for (int64_t iex = 0; iex < n_expert_used; ++iex) {
            const int32_t e = pair_id(i12, iex);
            if (e >= 0) {
                ids_from_sorted_host[i12*n_expert_used + iex] = cursor[e];
                ids_to_sorted_host[cursor[e]++] = i12*ne11 + iex % ne11;
            } else {
                ids_from_sorted_host[i12*n_expert_used + iex] = ne_get_rows;
            }
        }
    }
    if (n_computed < ne_get_rows) {
        CUDA_CHECK(cudaMemsetAsync((char *) dst_sorted.ptr + ne_get_rows*ne0*ts_dst_sorted, 0, ne0*ts_dst_sorted, stream));
    }
    ids_to_sorted_host.insert(ids_to_sorted_host.end(), ids_from_sorted_host.begin(), ids_from_sorted_host.end());

    CUDA_CHECK(cudaMemcpyAsync(ids_buf_dev.ptr, ids_to_sorted_host.data(), 2*ne_get_rows*sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const int32_t * ids_to_sorted   = ids_buf_dev.ptr + 0*ne_get_rows;
    const int32_t * ids_from_sorted = ids_buf_dev.ptr + 1*ne_get_rows;

    get_rows_cuda(src1->data, src1->type, ids_to_sorted, src1_sorted.ptr, type_src1_sorted,
        ne10, nb11, nb12, nb13,
        n_computed, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, stream);
    CUDA_CHECK(cudaGetLastError());

    char * src1_data_cur = (char *) src1_sorted.ptr;
    char *  dst_data_cur = (char *)  dst_sorted.ptr;
    for (int64_t i02 = 0; i02 < ne02; ++i02) {
        if (tokens_per_expert[i02] == 0) {
            continue;
        }

        ggml_tensor src0_slice = *src0;
        src0_slice.ne[2]    = 1;
        src0_slice.nb[3]    = src0_slice.nb[2];
        src0_slice.op       = GGML_OP_VIEW;
        src0_slice.view_src = dst->src[0]; // non-const pointer to src0
        src0_slice.data     = (char *) src0->data + i02*nb02;

        ggml_tensor src1_slice;
        memset(&src1_slice, 0, sizeof(src1_slice));
        src1_slice.buffer = src1->buffer;
        src1_slice.type   = type_src1_sorted;
        src1_slice.ne[0]  = ne10;
        src1_slice.ne[1]  = tokens_per_expert[i02];
        src1_slice.ne[2]  = 1;
        src1_slice.ne[3]  = 1;
        src1_slice.nb[0]  = ts_src1_sorted;
        src1_slice.nb[1]  = src1_slice.ne[0] * src1_slice.nb[0];
        src1_slice.nb[2]  = src1_slice.ne[1] * src1_slice.nb[1];
        src1_slice.nb[3]  = src1_slice.ne[2] * src1_slice.nb[2];
        src1_slice.data   = src1_data_cur;

        ggml_tensor dst_slice;
        memset(&dst_slice, 0, sizeof(dst_slice));
        dst_slice.buffer = dst->buffer;
        dst_slice.type   = type_dst_sorted;
        dst_slice.ne[0]  = ne0;
        dst_slice.ne[1]  = tokens_per_expert[i02];
        dst_slice.ne[2]  = 1;
        dst_slice.ne[3]  = 1;
        dst_slice.nb[0]  = ts_dst_sorted;
        dst_slice.nb[1]  = dst_slice.ne[0] * dst_slice.nb[0];
        dst_slice.nb[2]  = dst_slice.ne[1] * dst_slice.nb[1];
        dst_slice.nb[3]  = dst_slice.ne[2] * dst_slice.nb[2];
        dst_slice.data   = dst_data_cur;
        dst_slice.op     = GGML_OP_MUL_MAT;  // the slice carries the MUL_MAT_ID node's precision / exact request
        memcpy(dst_slice.op_params, dst->op_params, sizeof(dst_slice.op_params));

        ggml_cuda_mul_mat(ctx, &src0_slice, &src1_slice, &dst_slice);
        CUDA_CHECK(cudaGetLastError());

        src1_data_cur += src1_slice.nb[2];
        dst_data_cur  +=  dst_slice.nb[2];
    }

    get_rows_cuda(dst_sorted.ptr, type_dst_sorted, ids_from_sorted, dst->data, dst->type,
        ne0, ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        nb1, nb2, nb3, stream);
}

static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {
    // why is this here instead of mul_mat?
    if (dst->src[0] != nullptr && dst->src[0]->buffer != nullptr && ggml_backend_buft_is_cuda_split(dst->src[0]->buffer->buft)) {
        ggml_cuda_set_peer_access(dst->src[1]->ne[1], ctx.device);
    }

    switch (dst->op) {
        case GGML_OP_ARGMAX:
            ggml_cuda_argmax(ctx, dst);
            break;
        case GGML_OP_COUNT_EQUAL:
            ggml_cuda_count_equal(ctx, dst);
            break;
        case GGML_OP_REPEAT:
            ggml_cuda_op_repeat(ctx, dst);
            break;
        case GGML_OP_REPEAT_BACK:
            ggml_cuda_op_repeat_back(ctx, dst);
            break;
        case GGML_OP_GET_ROWS:
            ggml_cuda_op_get_rows(ctx, dst);
            break;
        case GGML_OP_GET_ROWS_BACK:
            ggml_cuda_op_get_rows_back(ctx, dst);
            break;
        case GGML_OP_SET_ROWS:
            ggml_cuda_op_set_rows(ctx, dst);
            break;
        case GGML_OP_SET:
            ggml_cuda_op_set(ctx, dst);
            break;
        case GGML_OP_DUP:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_CPY:
            ggml_cuda_cpy(ctx, dst->src[0], dst->src[1]);
            break;
        case GGML_OP_CONT:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_ADD:
        case GGML_OP_ADD1: // TODO: more efficient implementation
            ggml_cuda_op_add(ctx, dst);
            break;
        case GGML_OP_ADD_SCALED:
            ggml_cuda_op_add_scaled(ctx, dst);
            break;
        case GGML_OP_ADD_ID:
            ggml_cuda_op_add_id(ctx, dst);
            break;
        case GGML_OP_SUB:
            ggml_cuda_op_sub(ctx, dst);
            break;
        case GGML_OP_ACC:
            ggml_cuda_op_acc(ctx, dst);
            break;
        case GGML_OP_MUL:
            ggml_cuda_op_mul(ctx, dst);
            break;
        case GGML_OP_DIV:
            ggml_cuda_op_div(ctx, dst);
            break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(dst)) {
                case GGML_UNARY_OP_ABS:
                    ggml_cuda_op_abs(ctx, dst);
                    break;
                case GGML_UNARY_OP_SGN:
                    ggml_cuda_op_sgn(ctx, dst);
                    break;
                case GGML_UNARY_OP_NEG:
                    ggml_cuda_op_neg(ctx, dst);
                    break;
                case GGML_UNARY_OP_STEP:
                    ggml_cuda_op_step(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU:
                    ggml_cuda_op_gelu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SILU:
                    ggml_cuda_op_silu(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_ERF:
                    ggml_cuda_op_gelu_erf(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_QUICK:
                    ggml_cuda_op_gelu_quick(ctx, dst);
                    break;
                case GGML_UNARY_OP_TANH:
                    ggml_cuda_op_tanh(ctx, dst);
                    break;
                case GGML_UNARY_OP_RELU:
                    ggml_cuda_op_relu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SIGMOID:
                    ggml_cuda_op_sigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSIGMOID:
                    ggml_cuda_op_hardsigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSWISH:
                    ggml_cuda_op_hardswish(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXP:
                    ggml_cuda_op_exp(ctx, dst);
                    break;
                case GGML_UNARY_OP_ELU:
                    ggml_cuda_op_elu(ctx, dst);
                    break;
                case GGML_UNARY_OP_XIELU:
                    ggml_cuda_op_xielu(ctx, dst);
                    break;
                case GGML_UNARY_OP_FLOOR:
                    ggml_cuda_op_floor(ctx, dst);
                    break;
                case GGML_UNARY_OP_CEIL:
                    ggml_cuda_op_ceil(ctx, dst);
                    break;
                case GGML_UNARY_OP_ROUND:
                    ggml_cuda_op_round(ctx, dst);
                    break;
                case GGML_UNARY_OP_TRUNC:
                    ggml_cuda_op_trunc(ctx, dst);
                    break;
                case GGML_UNARY_OP_SIGN_STE:
                    ggml_cuda_op_sign_ste(ctx, dst);
                    break;
                case GGML_UNARY_OP_MXFP4_EDEN_STE:
                    ggml_cuda_op_mxfp4_eden_ste(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXPM1:
                    ggml_cuda_op_expm1(ctx, dst);
                    break;
                case GGML_UNARY_OP_SOFTPLUS:
                    ggml_cuda_op_softplus(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(dst)) {
                case GGML_GLU_OP_REGLU:
                    ggml_cuda_op_reglu(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU:
                    ggml_cuda_op_geglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU:
                    ggml_cuda_op_swiglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    ggml_cuda_op_swiglu_oai(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_LIMIT:
                    ggml_cuda_op_swiglu_limit(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_ERF:
                    ggml_cuda_op_geglu_erf(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_QUICK:
                    ggml_cuda_op_geglu_quick(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU_BACK:
            ggml_cuda_op_glu_back(ctx, dst);
            break;
        case GGML_OP_NORM:
            ggml_cuda_op_norm(ctx, dst);
            break;
        case GGML_OP_GROUP_NORM:
            ggml_cuda_op_group_norm(ctx, dst);
            break;
        case GGML_OP_L2_NORM:
            ggml_cuda_op_l2_norm(ctx, dst);
            break;
        case GGML_OP_CONCAT:
            ggml_cuda_op_concat(ctx, dst);
            break;
        case GGML_OP_UPSCALE:
            ggml_cuda_op_upscale(ctx, dst);
            break;
        case GGML_OP_PAD:
            ggml_cuda_op_pad(ctx, dst);
            break;
        case GGML_OP_PAD_REFLECT_1D:
            ggml_cuda_op_pad_reflect_1d(ctx, dst);
            break;
        case GGML_OP_ARANGE:
            ggml_cuda_op_arange(ctx, dst);
            break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            ggml_cuda_op_timestep_embedding(ctx, dst);
            break;
        case GGML_OP_LEAKY_RELU:
            ggml_cuda_op_leaky_relu(ctx, dst);
            break;
        case GGML_OP_SILU_BACK:
            ggml_cuda_op_silu_back(ctx, dst);
            break;
        case GGML_OP_GELU_BACK:
            ggml_cuda_op_gelu_back(ctx, dst);
            break;
        case GGML_OP_NORM_BACK:
            ggml_cuda_op_norm_back(ctx, dst);
            break;
        case GGML_OP_RMS_NORM:
            ggml_cuda_op_rms_norm(ctx, dst);
            break;
        case GGML_OP_RMS_NORM_BACK:
            ggml_cuda_op_rms_norm_back(ctx, dst);
            break;
        case GGML_OP_MUL_MAT:
            ggml_cuda_mul_mat(ctx, dst->src[0], dst->src[1], dst);
            break;
        case GGML_OP_MUL_MAT_LORA:
            ggml_cuda_mul_mat_lora(ctx, dst);
            break;
        case GGML_OP_MUL_MAT_ID:
            ggml_cuda_mul_mat_id(ctx, dst);
            break;
        case GGML_OP_OUT_PROD:
            ggml_cuda_out_prod(ctx, dst);
            break;
        case GGML_OP_MUL_MAT_ID_BACK_W:
            ggml_cuda_mul_mat_id_back_w(ctx, dst);
            break;
        case GGML_OP_MUL_MAT_ID_BACK_X:
            ggml_cuda_mul_mat_id_back_x(ctx, dst);
            break;
        case GGML_OP_SCALE:
            ggml_cuda_op_scale(ctx, dst);
            break;
        case GGML_OP_SQR:
            ggml_cuda_op_sqr(ctx, dst);
            break;
        case GGML_OP_SQRT:
            ggml_cuda_op_sqrt(ctx, dst);
            break;
        case GGML_OP_SIN:
            ggml_cuda_op_sin(ctx, dst);
            break;
        case GGML_OP_COS:
            ggml_cuda_op_cos(ctx, dst);
            break;
        case GGML_OP_CLAMP:
            ggml_cuda_op_clamp(ctx, dst);
            break;
        case GGML_OP_LOG:
            ggml_cuda_op_log(ctx, dst);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
                break;
        case GGML_OP_DIAG:
            ggml_cuda_op_diag(ctx, dst);
            break;
        case GGML_OP_DIAG_MASK_INF:
            ggml_cuda_op_diag_mask_inf(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX:
            ggml_cuda_op_soft_max(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX_BACK:
            ggml_cuda_op_soft_max_back(ctx, dst);
            break;
        case GGML_OP_ROPE:
            ggml_cuda_op_rope(ctx, dst);
            break;
        case GGML_OP_ROPE_BACK:
            ggml_cuda_op_rope_back(ctx, dst);
            break;
        case GGML_OP_ROLL:
            ggml_cuda_op_roll(ctx, dst);
            break;
        case GGML_OP_IM2COL:
            ggml_cuda_op_im2col(ctx, dst);
            break;
        case GGML_OP_IM2COL_3D:
            ggml_cuda_op_im2col_3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D:
            ggml_cuda_op_conv2d(ctx, dst);
            break;
        case GGML_OP_CONV_2D_DW:
            ggml_cuda_op_conv2d_dw(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            ggml_cuda_conv_2d_transpose_p0(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            ggml_cuda_op_conv_transpose_1d(ctx,dst);
            break;
        case GGML_OP_POOL_2D:
            ggml_cuda_op_pool2d(ctx, dst);
            break;
        case GGML_OP_SUM:
            ggml_cuda_op_sum(ctx, dst);
            break;
        case GGML_OP_CUMSUM:
            ggml_cuda_op_cumsum(ctx, dst);
            break;
        case GGML_OP_SUM_ROWS:
            ggml_cuda_op_sum_rows(ctx, dst);
            break;
        case GGML_OP_MEAN:
            ggml_cuda_op_mean(ctx, dst);
            break;
        case GGML_OP_SSM_CONV:
            ggml_cuda_op_ssm_conv(ctx, dst);
            break;
        case GGML_OP_SSM_SCAN:
            ggml_cuda_op_ssm_scan(ctx, dst);
            break;
        case GGML_OP_TOP_K:
            ggml_cuda_op_top_k(ctx, dst);
            break;
        case GGML_OP_TOP_K_MASK:
            ggml_cuda_op_top_k_mask(ctx, dst);
            break;
        case GGML_OP_ARGSORT:
            ggml_cuda_op_argsort(ctx, dst);
            break;
        case GGML_OP_FLASH_ATTN_EXT:
            ggml_cuda_flash_attn_ext(ctx, dst);
            break;
        case GGML_OP_SPARSE_ATTN:
            ggml_cuda_op_sparse_attn(ctx, dst);
            break;
        case GGML_OP_SKETCH_TOPK:
            ggml_cuda_op_sketch_topk(ctx, dst);
            break;
        case GGML_OP_LITTLEBIT_MUL_MAT:
            ggml_cuda_op_littlebit_mul_mat(ctx, dst);
            break;
        case GGML_OP_LITTLEBIT_MUL_MAT_ID:
            ggml_cuda_op_littlebit_mul_mat_id(ctx, dst);
            break;
        case GGML_OP_LITTLEBIT_UNPACK:
            ggml_cuda_op_littlebit_unpack(ctx, dst);
            break;
        case GGML_OP_TEQUILA_MUL_MAT:
            ggml_cuda_op_tequila_mul_mat(ctx, dst);
            break;
        case GGML_OP_TEQUILA_MUL_MAT_ID:
            ggml_cuda_op_tequila_mul_mat_id(ctx, dst);
            break;
        case GGML_OP_BITCOS_MUL_MAT:
            ggml_cuda_op_bitcos_mul_mat(ctx, dst);
            break;
        case GGML_OP_BITCOS_MUL_MAT_ID:
            ggml_cuda_op_bitcos_mul_mat_id(ctx, dst);
            break;
        case GGML_OP_TUCKER_CONTRACT:
            ggml_cuda_op_tucker_contract(ctx, dst);
            break;
        case GGML_OP_SPARSE_CSR_MUL_MAT:
            ggml_cuda_op_sparse_csr_mul_mat(ctx, dst);
            break;
        case GGML_OP_SPARSE_CSR_MUL_MAT_ID:
            ggml_cuda_op_sparse_csr_mul_mat_id(ctx, dst);
            break;
        case GGML_OP_SUPER_EXPERT_ROUTE:
            ggml_cuda_op_super_expert_route(ctx, dst);
            break;
        case GGML_OP_NESTQUANT_E8_MUL_MAT:
            ggml_cuda_op_nestquant_e8_mul_mat(ctx, dst);
            break;
        case GGML_OP_NESTQUANT_E8_MUL_MAT_ID:
            ggml_cuda_op_nestquant_e8_mul_mat_id(ctx, dst);
            break;
        case GGML_OP_FLUTE_LUT_MUL_MAT:
            ggml_cuda_op_flute_lut_mul_mat(ctx, dst);
            break;
        case GGML_OP_FLUTE_LUT_MUL_MAT_ID:
            ggml_cuda_op_flute_lut_mul_mat_id(ctx, dst);
            break;
        case GGML_OP_QTIP_MUL_MAT:
            ggml_cuda_op_qtip_mul_mat(ctx, dst);
            break;
        case GGML_OP_QTIP_MUL_MAT_ID:
            ggml_cuda_op_qtip_mul_mat_id(ctx, dst);
            break;
        case GGML_OP_DYNAEXQ_OVERRIDE_ID:
            ggml_cuda_dynaexq_override_ggml_op(ctx, dst);
            break;
        case GGML_OP_DSV4_ACTQ:
            ggml_cuda_op_dsv4_actq(ctx, dst);
            break;
        case GGML_OP_DSV4_MOE_WSUM:
            ggml_cuda_op_dsv4_moe_wsum(ctx, dst);
            break;
        case GGML_OP_DSV4_IDX_SCORE:
            ggml_cuda_op_dsv4_idx_score(ctx, dst);
            break;
        case GGML_OP_DSV4_TOPK:
            ggml_cuda_op_dsv4_topk(ctx, dst);
            break;
        case GGML_OP_MHC_PRE:
            ggml_cuda_op_mhc_pre(ctx, dst);
            break;
        case GGML_OP_MHC_POST:
            ggml_cuda_op_mhc_post(ctx, dst);
            break;
        case GGML_OP_KDA_STEP:
            ggml_cuda_op_kda_step(ctx, dst);
            break;
        case GGML_OP_KDA_CONV:
            ggml_cuda_op_kda_conv(ctx, dst);
            break;
        case GGML_OP_DSA_IDX_REDUCE:
            ggml_cuda_op_dsa_idx_reduce(ctx, dst);
            break;
        case GGML_OP_DSA_ATTN:
            ggml_cuda_op_dsa_attn(ctx, dst);
            break;
        case GGML_OP_FWHT:
            ggml_cuda_op_fwht(ctx, dst);
            break;
        case GGML_OP_FLASH_ATTN_BACK:
            ggml_cuda_flash_attn_back(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            ggml_cuda_cross_entropy_loss(ctx, dst);
            break;
        case GGML_OP_TRI:
            ggml_cuda_op_tri(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV6:
            ggml_cuda_op_rwkv_wkv6(ctx, dst);
            break;
        case GGML_OP_GATED_LINEAR_ATTN:
            ggml_cuda_op_gated_linear_attn(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV7:
            ggml_cuda_op_rwkv_wkv7(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            ggml_cuda_cross_entropy_loss_back(ctx, dst);
            break;
        case GGML_OP_TOPK_TAIL_KL:
            ggml_cuda_topk_tail_kl(ctx, dst);
            break;
        case GGML_OP_TOPK_TAIL_KL_BACK:
            ggml_cuda_topk_tail_kl_back(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_CHUNKED:
            ggml_cuda_cross_entropy_loss_chunked(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_CHUNKED_BACK:
            ggml_cuda_cross_entropy_loss_chunked_back(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            ggml_cuda_opt_step_adamw(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_SGD:
            ggml_cuda_opt_step_sgd(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_EX:
            ggml_cuda_opt_step_ex(ctx, dst);
            break;
        case GGML_OP_SOLVE_TRI:
            ggml_cuda_op_solve_tri(ctx, dst);
            break;
        case GGML_OP_FILL:
            ggml_cuda_op_fill(ctx, dst);
            break;
        default:
            return false;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: %s failed\n", __func__, ggml_op_desc(dst));
        CUDA_CHECK(err);
    }

    return true;
}

////////////////////////////////////////////////////////////////////////////////

// backend

static const char * ggml_backend_cuda_get_name(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    return cuda_ctx->name.c_str();
}

static void ggml_backend_cuda_free(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    delete cuda_ctx;
    delete backend;
}

static void ggml_backend_cuda_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpyAsync((char *)tensor->data + offset, data, size, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpyAsync(data, (const char *)tensor->data + offset, size, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static bool ggml_backend_cuda_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    ggml_backend_buffer_t buf_src = src->view_src ? src->view_src->buffer : src->buffer;
    ggml_backend_buffer_t buf_dst = dst->view_src ? dst->view_src->buffer : dst->buffer;

    if (!ggml_backend_is_cuda(backend_src) || !ggml_backend_is_cuda(backend_dst)) {
        return false;
    }

    if (!ggml_backend_buffer_is_cuda(src->buffer) || !ggml_backend_buffer_is_cuda(dst->buffer)) {
        return false;
    }

    // device -> device copy
    ggml_backend_cuda_context * cuda_ctx_src = (ggml_backend_cuda_context *)backend_src->context;
    ggml_backend_cuda_context * cuda_ctx_dst = (ggml_backend_cuda_context *)backend_dst->context;

    ggml_backend_cuda_buffer_context * buf_ctx_src = (ggml_backend_cuda_buffer_context *)buf_src->context;
    ggml_backend_cuda_buffer_context * buf_ctx_dst = (ggml_backend_cuda_buffer_context *)buf_dst->context;

    if (cuda_ctx_src->device != buf_ctx_src->device || cuda_ctx_dst->device != buf_ctx_dst->device) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: backend and buffer devices do not match\n", __func__);
#endif
        return false;
    }

    if (backend_src != backend_dst) {
        // copy on src stream
        if (cuda_ctx_src->device == cuda_ctx_dst->device) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, cuda_ctx_dst->device, src->data, cuda_ctx_src->device, ggml_nbytes(dst), cuda_ctx_src->stream()));
#endif
        }

        // record event on src stream after the copy
        if (!cuda_ctx_src->copy_event) {
            ggml_cuda_set_device(cuda_ctx_src->device);
            CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_src->copy_event, cudaEventDisableTiming));
        }

        CUDA_CHECK(cudaEventRecord(cuda_ctx_src->copy_event, cuda_ctx_src->stream()));

        // wait on dst stream for the copy to complete
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_dst->stream(), cuda_ctx_src->copy_event, 0));
    } else {
        // src and dst are on the same backend
        CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
    }
    return true;
}

static void ggml_backend_cuda_synchronize(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));

    GGML_UNUSED(backend);
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_check_compability(ggml_cgraph * cgraph, bool * out_has_pool_ops) {

    bool use_cuda_graph = true;
    bool has_pool_ops = false;
    // Loop over nodes in GGML graph to obtain info needed for CUDA graph

    const std::string gemma3n_per_layer_proj_src0_name = "inp_per_layer_selected";
    const std::string gemma3n_per_layer_proj_src1_name = "per_layer_proj";
    const std::string ffn_moe_gate_bias_prefix = "ffn_moe_gate_biased";
    const std::string ffn_moe_up_bias_prefix = "ffn_moe_up_biased";
    const std::string ffn_moe_down_bias_prefix = "ffn_moe_down_biased";
    const std::string nemotron_h_block_out_prefix = "nemotron_h_block_out";
    const std::string mamba2_y_add_d_prefix = "mamba2_y_add_d";

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];

        if (ggml_is_empty(node) || node->op == GGML_OP_RESHAPE || node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE || node->op == GGML_OP_NONE) {
            continue;
        }

        // Large multi-token QTIP MoE batches (prefill) have varying shapes where graph capture
        // overhead outweighs replay benefit; small decode/verify batches (<= 8 tokens) stay
        // graph-captured so speculative verify steps avoid per-kernel CPU launch overhead.
        if (node->op == GGML_OP_QTIP_MUL_MAT_ID) {
            if (node->ne[2] > 8) {
                use_cuda_graph = false;
                break;
            }
            if (node->ne[2] > 1) {
                has_pool_ops = true;
            }
        }

        if (node->op == GGML_OP_FLUTE_LUT_MUL_MAT_ID) {
            if (node->ne[2] > 24) {
                use_cuda_graph = false;
                break;
            }
            const int64_t n_expert = node->src[0] ? node->src[0]->ne[2] : 1;
            int32_t flute_p[3] = { 0, 0, 0 };
            memcpy(flute_p, node->op_params, sizeof(flute_p));
            const int64_t z_elems = node->ne[1] * node->ne[2] * (int64_t) std::max<int32_t>(0, flute_p[2]);
            // Small SVDQuant Z buffers (<= 8192 floats, <= 32 KiB per proj / <= 64 KiB dual) use the
            // persistent per-stream workspace instead of ctx.pool(), so decode graphs stay pool-free.
            if ((node->src[5] != nullptr && node->src[6] != nullptr && z_elems > 8192) ||
                (node->ne[2] >= 2 && node->ne[1] * node->ne[2] >= n_expert * 2)) {
                has_pool_ops = true;
            }
        }

        if (node->op == GGML_OP_BITCOS_MUL_MAT_ID) {
            if (node->ne[2] > 8) {
                use_cuda_graph = false;
                break;
            }
            const int64_t n_expert = node->src[0] ? node->src[0]->ne[2] : 1;
            if (node->ne[2] >= 2 || node->ne[1] * node->ne[2] >= n_expert * 2) {
                has_pool_ops = true;
            }
        }

        // RECURRENT STATE OPS ARE NOT CAPTURED ON NVIDIA CUDA.
        //
        // A hybrid model's graph carries SSM_SCAN / SSM_CONV, whose kernels
        // write back into a persistent state buffer. Capturing that hangs:
        // observed on CUDA with Qwen3.5-27B, the child sat in
        // "warming up the model with an empty run" for 15 minutes and never
        // returned, with a bs=1 graph of 5004 nodes, which is well under the
        // node-count ceiling below, so that mitigation does not cover it. The
        // earlier Qwen3.8-27B evaluation bisected the same hang to -ngl 59/60
        // and found GGML_CUDA_DISABLE_GRAPHS=1 the only workaround; this is
        // that workaround, narrowed to the graphs that need it, so every other
        // model keeps the capture fast path.
#if !defined(GGML_USE_HIP)
        if (node->op == GGML_OP_SSM_SCAN || node->op == GGML_OP_SSM_CONV) {
            use_cuda_graph = false;
#ifndef NDEBUG
            GGML_LOG_DEBUG("%s: disabling CUDA graphs due to recurrent state op\n", __func__);
#endif
        }
#endif

        // THE 3D CONV DECODE IS NOT CAPTURED.
        //
        // The Qwen-Image 16-channel VAE decodes through ggml_conv_3d, which
        // lowers to IM2COL_3D + mul_mat and, past a size, into many chunked
        // pieces. Capturing that graph HANGS: observed on CUDA
        // (RTX PRO 6000 Blackwell, krea2-turbo-q4_0), a
        // 768x768 render finished all 8 sampling steps and then sat in
        // cudaStreamSynchronize under vae_decode_on with the GPU at 0%, forever,
        // wedging the image slot until the service was restarted. The same
        // render with GGML_CUDA_DISABLE_GRAPHS=1 completes in 2-5 s, and so does
        // 1024x1024.
        //
        // Which sizes hang moves with the chunk count, which is why lowering the
        // im2col ceiling appeared to fix it and then simply hung at a different
        // geometry. This is the cause; the ceiling is not.
        if (node->op == GGML_OP_IM2COL_3D || node->op == GGML_OP_CONV_3D || node->op == GGML_OP_DYNAEXQ_OVERRIDE_ID) {
            use_cuda_graph = false;
#ifndef NDEBUG
            GGML_LOG_DEBUG("%s: disabling CUDA graphs due to 3D conv or DynaExq host-callback op\n", __func__);
#endif
        }

        if (node->src[0] && node->src[0]->buffer && ggml_backend_buft_is_cuda_split(node->src[0]->buffer->buft)) {
            use_cuda_graph = false; // Split buffers are not supported by CUDA graph capture
#ifndef NDEBUG
            GGML_LOG_DEBUG("%s: disabling CUDA graphs due to split buffer\n", __func__);
#endif
        }

        // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
        if (node->op == GGML_OP_MUL_MAT_ID) {
            const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
            if (ggml_cuda_mul_mat_id_needs_sync(node, cc)) {
                use_cuda_graph = false; // fallback path synchronizes the stream
#ifndef NDEBUG
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to mul_mat_id stream sync\n", __func__);
#endif
            } else if (node->ne[2] != 1) {
                // Newly graph-eligible batched mmq/mmf mul_mat_id pool-allocs its
                // quantized-src1 / ids buffers on first execution. Arm one warm-up
                // pass so that alloc never lands inside a capture (same policy as
                // FLASH_ATTN_BACK etc. below).
                has_pool_ops = true;
            }
        }

        // Pool-allocating backward ops (FLASH_ATTN_BACK, CROSS_ENTROPY_LOSS_CHUNKED_BACK)
        // call cudaMalloc on first execution via ggml_cuda_pool_alloc. cudaMalloc during
        // graph capture causes failure. After 1 warm-up pass, pool buffers are cached and
        // reused without cudaMalloc, making subsequent capture safe.
        // Non-pool ops (CE_LOSS_BACK, OPT_STEP_ADAMW, OPT_STEP_SGD) are immediately safe.
        if (node->op == GGML_OP_FLASH_ATTN_BACK ||
            node->op == GGML_OP_CROSS_ENTROPY_LOSS_CHUNKED_BACK ||
            node->op == GGML_OP_TOPK_TAIL_KL ||
            node->op == GGML_OP_MUL_MAT_LORA) {
            has_pool_ops = true;
        }
        // TQ4_0 / PolarQuant mmq/custom dispatch allocates FWHT scratch/cache buffers on first call
        if (node->op == GGML_OP_MUL_MAT && node->src[0] &&
                (node->src[0]->type == GGML_TYPE_TQ4_0 ||
                 node->src[0]->type == GGML_TYPE_PQ3_0 ||
                 node->src[0]->type == GGML_TYPE_PQ4_0 ||
                 node->src[0]->type == GGML_TYPE_PQ4_1 ||
                 node->src[0]->type == GGML_TYPE_PQ5_0)) {
            has_pool_ops = true;
        }

        // OPT_STEP_EX: ResQAdam, APOLLO, Dion, and Dion3 read the parameter header back to host
        // and synchronize the stream; MeQMuon and NorMuon pool-allocate workspace on first call.
        if (node->op == GGML_OP_OPT_STEP_EX) {
            const int rule = node->op_params[GGML_OPT_STEP_OP_RULE];
            if (rule == GGML_OPT_STEP_RULE_RESQADAM || rule == GGML_OPT_STEP_RULE_APOLLO ||
                rule == GGML_OPT_STEP_RULE_DION || rule == GGML_OPT_STEP_RULE_DION3) {
                use_cuda_graph = false;
#ifndef NDEBUG
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to OPT_STEP_EX host sync\n", __func__);
#endif
            } else if (rule == GGML_OPT_STEP_RULE_MEQMUON || rule == GGML_OPT_STEP_RULE_NORMUON) {
                has_pool_ops = true;
            }
        }

        // TOP_K / ARGSORT: multi-row CUB DeviceSegmentedSort calls cudaStreamSynchronize
        // internally (unsupported during CUDA graph capture); smaller or single-row cases
        // pool-allocate scratch buffers on first execution.
        if (node->op == GGML_OP_TOP_K || node->op == GGML_OP_ARGSORT) {
#ifdef GGML_CUDA_USE_CUB
            if (node->src[0] && node->src[0]->ne[0] > 1024 && ggml_nrows(node->src[0]) > 1) {
                use_cuda_graph = false;
#ifndef NDEBUG
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to CUB DeviceSegmentedSort host sync\n", __func__);
#endif
            } else {
                has_pool_ops = true;
            }
#else
            has_pool_ops = true;
#endif
        }

        // Note: the ADD ne[1]>1 check was removed. The existing disable_due_to_too_many_updates
        // mechanism (4 consecutive re-captures → auto-disable) handles dynamic dimension cases.
        // For training, dimensions are fixed → single capture then pure replay.

        if (!use_cuda_graph) {
            break;
        }
    }

    if (out_has_pool_ops) {
        *out_has_pool_ops = has_pool_ops;
    }
    return use_cuda_graph;
}

static void ggml_cuda_graph_node_set_properties(ggml_cuda_graph_node_properties * props, ggml_tensor * node) {
    memset(props, 0, sizeof(ggml_cuda_graph_node_properties));
    props->node_data = node->data;
    props->node_op = node->op;
    props->node_type = node->type;
    props->flags = node->flags;
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        props->ne[i] = node->ne[i];
        props->nb[i] = node->nb[i];
    }
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (!node->src[i]) {
            continue;
        }

        props->src_data[i] = node->src[i]->data;
    }
    memcpy(props->op_params, node->op_params, GGML_MAX_OP_PARAMS);
}

static bool ggml_cuda_graph_node_properties_match(ggml_tensor * node, ggml_cuda_graph_node_properties * props) {
    if (node->data != props->node_data && node->op != GGML_OP_VIEW) {
        return false;
    }

    if (node->op != props->node_op) {
        return false;
    }

    if (node->type != props->node_type) {
        return false;
    }

    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        if (node->ne[i] != props->ne[i]) {
            return false;
        }
        if (node->nb[i] != props->nb[i]) {
            return false;
        }
    }

    if (node->op != GGML_OP_VIEW) {
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            if (!node->src[i]) {
                if (props->src_data[i] != nullptr) {
                    return false;
                }
                continue;
            }

            // Skip the data-pointer check when the source is itself a
            // GGML_OP_VIEW. Views into the growing KV cache have a data
            // pointer that shifts every iteration (data = base + offset);
            // forcing update_required = true on every iter triggers a
            // full re-capture + cudaGraphExecUpdate round-trip that
            // dominates per-iter wall time for speculative decoding
            // (measured: 46 ms/iter CPU overhead at tree batch=9).
            //
            // The graph's topology and underlying buffer are stable —
            // only kernel-arg offsets change. cudaGraphExecUpdate would
            // patch those anyway if we re-captured; by letting match
            // succeed we keep using the cached instance whose offsets
            // ggml has already written to the kernel params at this
            // iteration's launch (see ggml_cuda_compute_forward).
            //
            // Safe because: (1) the view's own node props are still
            // checked (ne/nb match), (2) the underlying buffer type
            // doesn't change, (3) any topology change would fail other
            // properties (op, ne, flags) and trigger re-capture.
            if (node->src[i]->op == GGML_OP_VIEW) {
                continue;
            }

            if (node->src[i]->data != props->src_data[i]) {
                return false;
            }
        }
    }

    if (memcmp(props->op_params, node->op_params, GGML_MAX_OP_PARAMS) != 0) {
        return false;
    }

    if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) != (props->flags & GGML_TENSOR_FLAG_COMPUTE)) {
        return false;
    }

    return true;
}

static const void * ggml_cuda_graph_get_key(ggml_cgraph * cgraph) {
    uintptr_t h = (uintptr_t) cgraph->nodes[0];
    if (cgraph->n_nodes > 0) {
        const ggml_tensor * n0 = cgraph->nodes[0];
        // Differentiate decode, continuous-batching, and ZAYA/MTP tree sizes
        // (exact keys for 1..32 covering {1..8, 12, 16, 24, 32} and all MTP/ZAYA tree sizes 9..32,
        // plus distinct buckets for 48, 64, and >64 -> 65) as well as empty-vs-active recurrent
        // snapshot views so each batch shape keeps its own cached CUDA/HIP graph without collisions.
        auto graph_dim_bucket = [](int64_t ne) -> uint64_t {
            if (ne <= 32) {
                return (uint64_t) (ne > 0 ? ne : 0);
            }
            if (ne <= 48) {
                return 48ULL;
            }
            if (ne <= 64) {
                return 64ULL;
            }
            return 65ULL;
        };
        const uint64_t b0 = graph_dim_bucket(n0->ne[0]);
        const uint64_t b1 = graph_dim_bucket(n0->ne[1]);
        const uint64_t b2 = graph_dim_bucket(n0->ne[2]);
        uint64_t empty_mask = 0;
        const int lim = cgraph->n_nodes < 16 ? cgraph->n_nodes : 16;
        for (int i = 0; i < lim; ++i) {
            if (ggml_is_empty(cgraph->nodes[i])) {
                empty_mask |= (1ULL << i);
            }
        }
        const uint64_t mix = ((uint64_t) (uint32_t) cgraph->n_nodes << 37) ^
                             (empty_mask << 21) ^ (b2 << 14) ^ (b1 << 7) ^ b0;
        h ^= (uintptr_t) (mix * 0x9e3779b97f4a7c15ULL);
    }
    return (const void *) h;
}

static bool ggml_cuda_graph_update_required(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph) {
    bool res = false;

    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (graph->instance == nullptr) {
        res = true;
    }

    // Check if the graph size has changed
    const uint64_t cur_moe_skip_gen = ggml_cuda_moe_skip_get_generation();
    if (graph->moe_skip_gen != cur_moe_skip_gen) {
        graph->moe_skip_gen = cur_moe_skip_gen;
        res = true;
    }

    if (graph->props.size() != (size_t)cgraph->n_nodes) {
        res = true;
        graph->props.resize(cgraph->n_nodes);
    }

    // Loop over nodes in GGML graph to determine if CUDA graph update is required
    // and store properties to allow this comparison for the next token
    std::unordered_set<ggml_tensor *> seen_node;
    std::vector<ggml_tensor *> srcs_extra;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        bool props_match = true;

        seen_node.insert(cgraph->nodes[i]);

        if (!res) {
            props_match = ggml_cuda_graph_node_properties_match(cgraph->nodes[i], &graph->props[i]);
        }
        if (!props_match) {
            res = true;
        }
        ggml_cuda_graph_node_set_properties(&graph->props[i], cgraph->nodes[i]);

        for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
            ggml_tensor * src = cgraph->nodes[i]->src[src_idx];
            if (src && seen_node.find(src) == seen_node.end()) {
                srcs_extra.push_back(src);
            }
        }
    }

    if (graph->extra.size() != (size_t) srcs_extra.size()) {
        res = true;
        graph->extra.resize(srcs_extra.size());
    }

    for (size_t i = 0; i < srcs_extra.size(); ++i) {
        bool props_match = true;

        if (!res) {
            props_match = ggml_cuda_graph_node_properties_match(srcs_extra[i], &graph->extra[i]);
        }

        if (!props_match) {
            res = true;
        }
        ggml_cuda_graph_node_set_properties(&graph->extra[i], srcs_extra[i]);
    }

    return res;
}

// Returns false when the update/re-instantiate could not get device memory, in
// which case `graph->instance` is left usable-or-null and the caller must fall
// back to eager execution instead of launching.
static bool ggml_cuda_graph_update_executable(ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

#if CUDART_VERSION >= 12000
    cudaGraphExecUpdateResultInfo result_info;
    cudaError_t stat = cudaGraphExecUpdate(graph->instance, graph->graph, &result_info);
#else
    cudaGraphNode_t errorNode;
    cudaGraphExecUpdateResult result_info;
    cudaError_t stat = cudaGraphExecUpdate(graph->instance, graph->graph, &errorNode, &result_info);
#endif // CUDART_VERSION >= 12000

    if (stat == cudaErrorGraphExecUpdateFailure) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: CUDA graph update failed\n", __func__);
#endif

        // The pre-existing graph exec cannot be updated due to violated constraints
        // so instead clear error and re-instantiate
        (void)cudaGetLastError();
        CUDA_CHECK(cudaGraphExecDestroy(graph->instance));
        graph->instance = nullptr;
        stat = cudaGraphInstantiate(&graph->instance, graph->graph, NULL, NULL, 0);
        if (stat == cudaErrorMemoryAllocation) {
            (void) cudaGetLastError();
            graph->instance = nullptr;
            return false;
        }
        CUDA_CHECK(stat);
    } else if (stat == cudaErrorMemoryAllocation) {
        // Re-instantiating needs device memory the graph exec does not already
        // hold. Report it rather than aborting; the caller runs eagerly.
        (void) cudaGetLastError();
        return false;
    } else {
        GGML_ASSERT(stat == cudaSuccess);
    }
    return true;
}

// Give up on CUDA graphs for this graph key and release everything the graph
// held. Called when the executable copy could not be allocated: the eager path
// needs no such copy, so keeping the key demoted both frees device memory now
// and stops every later render from re-attempting an allocation that is known
// not to fit. The flag is sticky for the lifetime of this backend context.
static void ggml_cuda_graph_demote_to_eager(ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (graph->instance != nullptr) {
        (void) cudaGraphExecDestroy(graph->instance);
        graph->instance = nullptr;
    }
    if (graph->graph != nullptr) {
        (void) cudaGraphDestroy(graph->graph);
        graph->graph = nullptr;
    }
    (void) cudaGetLastError();

    graph->disable_due_to_oom = true;
}
#endif // USE_CUDA_GRAPH

// Fuse weightless RMS_NORM + VIEW + SET_ROWS into one kernel that writes
// normalised rows directly into the gathered destination buffer (V KV
// cache store in Gemma-family models).  Mirrors ggml_cuda_should_fuse_
// rope_set_rows structurally.
static bool ggml_cuda_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b || !a->data || !b->data) {
        return false;
    }
    const uintptr_t a0 = (uintptr_t) a->data;
    const uintptr_t a1 = a0 + ggml_nbytes(a);
    const uintptr_t b0 = (uintptr_t) b->data;
    const uintptr_t b1 = b0 + ggml_nbytes(b);
    return a0 < b1 && b0 < a1;
}

static bool ggml_cuda_should_fuse_rms_norm_set_rows(const ggml_tensor * rms_norm,
                                                    const ggml_tensor * view,
                                                    const ggml_tensor * set_rows) {
    if (rms_norm->op != GGML_OP_RMS_NORM || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }

    // Opt-out in case the kernel interacts badly with a training-mode graph
    // (matching the ROPE+SET_ROWS escape hatch).
    {
        static const bool force_disable =
            (getenv("GGML_CUDA_DISABLE_RMS_NORM_SET_ROWS_FUSION") != nullptr);
        if (force_disable) {
            return false;
        }
    }

    // Source must be F32; destination must be F16 or F32 (KV cache); indices I64.
    if (rms_norm->src[0]->type != GGML_TYPE_F32)                          return false;
    if (set_rows->type != GGML_TYPE_F16 && set_rows->type != GGML_TYPE_F32) return false;
    if (set_rows->src[1]->type != GGML_TYPE_I64)                          return false;

    // Row-major contiguous layout expected by the kernel.
    const size_t ts0 = ggml_type_size(rms_norm->src[0]->type);
    if (rms_norm->src[0]->nb[0] != ts0)                                   return false;

    // The view flattens dims 0 and 1 of rms_norm into one (same contract
    // as ROPE variant), giving a 2D [ncols*rows, tokens] view.
    if (!ggml_is_contiguous(view))                                        return false;
    if (view->ne[0] != rms_norm->ne[0] * rms_norm->ne[1])                 return false;

    // Kernel is written for (ncols, nheads, ntokens) layout with a single
    // sample; keep the simpler case.  View must expose n_tokens at ne[1].
    if (rms_norm->ne[3] != 1)                                             return false;
    if (view->ne[1] != rms_norm->ne[2])                                   return false;

    // Indices must have one entry per token.
    if (set_rows->src[1]->ne[0] < rms_norm->ne[2])                        return false;

    return true;
}

static bool ggml_cuda_should_fuse_rope_set_rows(const ggml_tensor * rope,
                                                const ggml_tensor * view,
                                                const ggml_tensor * set_rows) {

    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }

    // This fused kernel has an UNIDENTIFIED memory-safety bug. Two distinct
    // faults have been observed, so the previous claim here — that it is
    // specific to Blackwell (sm_120) training graphs and "safe for forward-only
    // inference" — is wrong on both axes:
    //
    //   * Blackwell sm_120, forward+backward training graph:
    //     illegal memory access.
    //   * gfx1100 (RDNA3, HIP), FORWARD-ONLY INFERENCE, serving
    //     Qwen3-Embedding-4B F16: "Memory access fault by GPU node-1 ...
    //     Page not present or supervisor privilege", partway through a large
    //     embedding batch. Qwen3-Embedding-0.6B on the identical code path does
    //     not fault.
    //
    // It is NOT screenable by shape. Both Qwen3-Embedding models present the
    // fused op with identical geometry (ne00=128, ne01=8, n_dims=128, NEOX,
    // F32->F16, set_rows_stride=1024, max in-row offset 1023 < 1024), so the
    // differentiator is runtime/allocation footprint, consistent with a latent
    // out-of-bounds or stale pointer that only lands on an unmapped page under
    // the larger model's memory layout.
    //
    // Note the guards below do NOT enforce several assumptions the kernel makes
    // (contiguity of `rope`, view->ne[1] == rope->ne[2],
    // set_rows->src[1]->ne[0] >= rope->ne[2], 1-D index tensor) even though the
    // RMS_NORM sibling above enforces the equivalents. Tightening those is
    // worthwhile hardening but does not explain the observed faults.
    //
    // Still enabled by default — it removes one SET_ROWS launch per KV write
    // (~0.8 ms/iter on Gemma-4 31B at batch=1). Set
    // GGML_CUDA_DISABLE_ROPE_SET_ROWS_FUSION=1 to turn it off; that is the
    // known-good workaround for both faults above and is used by the local
    // benchmark scripts. Training is unaffected in practice because it now
    // emits I32 KV indices and is rejected by the I64 guard below before the
    // env var is even consulted.
    {
        static const bool force_disable =
            (getenv("GGML_CUDA_DISABLE_ROPE_SET_ROWS_FUSION") != nullptr);
        if (force_disable) {
            return false;
        }
    }
    // ne3 not tested
    if (rope->src[0]->ne[3] != 1) {
        return false;
    }

    if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16) {
        return false;
    }

    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }

    // The view should flatten two dims of rope into one dim
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }

    // Only norm/neox shaders have the fusion code
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_rms_norm_mul_rope(
        const ggml_tensor * rms_norm,
        const ggml_tensor * mul,
        const ggml_tensor * rope,
        const ggml_tensor * view     = nullptr,
        const ggml_tensor * set_rows = nullptr) {
    if (rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE) {
        return false;
    }
    if (rms_norm->src[0] == nullptr || mul->src[0] == nullptr || mul->src[1] == nullptr ||
        rope->src[0] != mul || rope->src[1] == nullptr) {
        return false;
    }
    const ggml_tensor * x = rms_norm->src[0];
    const ggml_tensor * w = (mul->src[0] == rms_norm) ? mul->src[1] :
                            (mul->src[1] == rms_norm) ? mul->src[0] : nullptr;
    if (w == nullptr) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 ||
        rms_norm->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32) {
        return false;
    }
    if (x->nb[0] != sizeof(float) || w->nb[0] != sizeof(float) || rope->nb[0] != sizeof(float)) {
        return false;
    }
    if (x->ne[0] <= 0 || x->ne[0] > 512 || (x->ne[0] % 2) != 0 || x->ne[3] != 1) {
        return false;
    }
    if (w->ne[0] != x->ne[0] || w->ne[1] != 1 || w->ne[2] != 1 || w->ne[3] != 1) {
        return false;
    }
    if (!ggml_are_same_shape(x, mul) || !ggml_are_same_shape(x, rope)) {
        return false;
    }
    const int n_dims = ((const int32_t *) rope->op_params)[1];
    const int mode   = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX) {
        return false;
    }
    if (n_dims <= 0 || n_dims > x->ne[0] || (n_dims % 2) != 0) {
        return false;
    }
    if (rope->src[2] != nullptr && (rope->src[2]->type != GGML_TYPE_F32 || !ggml_is_contiguous(rope->src[2]))) {
        return false;
    }
    if (set_rows != nullptr) {
        static const bool disable_sr = (getenv("GGML_CUDA_DISABLE_ROPE_SET_ROWS_FUSION") != nullptr);
        if (disable_sr || view == nullptr || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
            return false;
        }
        if (view->src[0] != rope || view->view_offs != 0 || !ggml_is_contiguous(view)) {
            return false;
        }
        if (!ggml_is_contiguous(rope)) {
            return false;
        }
        if (view->ne[0] != rope->ne[0] * rope->ne[1] || view->ne[1] != rope->ne[2] ||
            view->ne[2] != 1 || view->ne[3] != 1) {
            return false;
        }
        if (set_rows->src[0] != view || set_rows->src[1] == nullptr ||
            set_rows->src[1]->type != GGML_TYPE_I64 || !ggml_is_contiguous(set_rows->src[1])) {
            return false;
        }
        if (set_rows->src[1]->ne[0] != rope->ne[2] || set_rows->src[1]->ne[1] != 1 ||
            set_rows->src[1]->ne[2] != 1 || set_rows->src[1]->ne[3] != 1) {
            return false;
        }
        if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16) {
            return false;
        }
        if (set_rows->nb[0] != ggml_type_size(set_rows->type)) {
            return false;
        }
    }
    const ggml_tensor * out_t = (set_rows != nullptr) ? set_rows : rope;
    if (ggml_cuda_tensors_overlap(out_t, w) ||
        ggml_cuda_tensors_overlap(out_t, rope->src[1]) ||
        (rope->src[2] != nullptr && ggml_cuda_tensors_overlap(out_t, rope->src[2]))) {
        return false;
    }
    const bool safe_inplace_x = (set_rows == nullptr) && (out_t->data == x->data) &&
        (out_t->nb[0] == x->nb[0] && out_t->nb[1] == x->nb[1] && out_t->nb[2] == x->nb[2] && out_t->nb[3] == x->nb[3]);
    if (!safe_inplace_x && ggml_cuda_tensors_overlap(out_t, x)) {
        return false;
    }
    return true;
}

static bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, ggml_cuda_topk_moe_args & args) {
    args.sigmoid         = false;
    args.softmax         = false;
    args.delayed_softmax = false;
    args.prob_bias       = false;
    args.norm            = false;

    const int      n_nodes = cgraph->n_nodes;
    ggml_tensor ** nodes   = cgraph->nodes;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        if (ggml_get_unary_op(nodes[node_idx]) != GGML_UNARY_OP_SIGMOID) {
            return false;
        }
        args.sigmoid = true;
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx];
        node_idx++;

        if (node_idx >= n_nodes) {
            return false;
        }

        // src of bias add is the unreshaped probs (-2 instead of -1)
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == nodes[node_idx - 2]) {
            args.prob_bias = true;
            node_idx++;
        }
        // RESHAPE/ADD -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT) {
            return false;
        }

        if (args.prob_bias && nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        } else if (!args.prob_bias && nodes[node_idx]->src[0] != nodes[node_idx - 2]) {
            return false;
        }

        node_idx++;

        // ARGSORT-> VIEW
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_GET_ROWS) {
            return false;
        }

        // GET_ROWS
        if (nodes[node_idx]->src[0] != probs_reshaped || nodes[node_idx]->src[1] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx - 2];

        // VIEW->ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        // GET_ROWS
        if (node_idx >= n_nodes || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
                nodes[node_idx]->src[0] != probs_reshaped) {
            return false;
        }
        node_idx++;

        static const std::vector<ggml_op> remaining_ops = { GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

        for (const ggml_op op : remaining_ops) {
            if (node_idx >= n_nodes || nodes[node_idx]->op != op || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
                return false;
            }
            node_idx++;
        }
    }

    // At this point we can check for norm + scale. Everything is now at least valid till the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        //check RESHAPE->SUM_ROWS->CLAMP->DIV->RESHAPE
        static const std::vector<ggml_op> norm_ops = { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP };

        args.norm = true;
        for (const ggml_op op : norm_ops) {
            if (nodes[node_idx]->op == op && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
                node_idx++;
            } else {
                args.norm = false;
                return true;
            }
        }

        // DIV <- CLAMP, RESHAPE
        if (nodes[node_idx]->op != GGML_OP_DIV || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != nodes[node_idx - 3]) {
            args.norm = false;
            return true;
        }
        node_idx++;

        if (nodes[node_idx]->op != GGML_OP_RESHAPE || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }

        node_idx++;
    }

    if (node_idx < n_nodes && nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
        args.scale = true;
    }

    return true;
}

static bool ggml_cuda_can_fuse(const struct ggml_cgraph *                cgraph,
                               int                                       node_idx,
                               std::initializer_list<enum ggml_op>       ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    const auto is_equal = [](const std::initializer_list<enum ggml_op> & list1,
                             const std::initializer_list<enum ggml_op> & list2) {
        return std::equal(list1.begin(), list1.end(), list2.begin(), list2.end());
    };

    std::initializer_list<enum ggml_op> mul_mat_bias_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_id_bias_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };

    std::initializer_list<enum ggml_op> mul_mat_id_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_MUL_MAT,    GGML_OP_GLU };

    if ((is_equal(mul_mat_bias_glu_ops, ops) || is_equal(mul_mat_id_bias_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * ffn_gate      = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_gate_bias = cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_up        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_up_bias   = cgraph->nodes[node_idx + 3];
        const ggml_tensor * glu           = cgraph->nodes[node_idx + 4];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias)) {
            return true;
        }
    }

    if ((is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * ffn_gate = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_up   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu)) {
            return true;
        }
    }

    std::initializer_list<enum ggml_op> rope_set_rows_ops = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rope     = cgraph->nodes[node_idx];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            return true;
        }
    }

    std::initializer_list<enum ggml_op> rms_norm_set_rows_ops = { GGML_OP_RMS_NORM, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rms_norm_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rms_norm_set_rows(rms_norm, view, set_rows)) {
            return true;
        }
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = nullptr;

        if (ops.size() == 3 && ops.begin()[2] == GGML_OP_ADD) {
            add = cgraph->nodes[node_idx+2];
        }

        GGML_ASSERT(rms_norm->src[0]->type == GGML_TYPE_F32);
        GGML_ASSERT(rms_norm->type == GGML_TYPE_F32);

        //rms norm only supports F32
        if (mul->src[0]->type != GGML_TYPE_F32 ||
            mul->src[1]->type != GGML_TYPE_F32 ||
            mul->type != GGML_TYPE_F32) {
            return false;
        }

        if (add && (add->src[0]->type != GGML_TYPE_F32 ||
            add->src[1]->type != GGML_TYPE_F32 ||
            add->type != GGML_TYPE_F32) ) {
            return false;
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        //rms_norm kernel assumes contigous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add && (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1]))) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY && ops.begin()[2] == GGML_OP_SCALE
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_TANH) {
        const ggml_tensor *scale  = cgraph->nodes[node_idx];
        const ggml_tensor *tanh   = cgraph->nodes[node_idx+1];
        const ggml_tensor *scale2 = cgraph->nodes[node_idx+2];

        GGML_ASSERT(scale->src[0]->type == GGML_TYPE_F32);
        GGML_ASSERT(scale->type == GGML_TYPE_F32);

        if (ggml_get_unary_op(tanh) != GGML_UNARY_OP_TANH) {
            return false;
        }

        // Check for bias
        if (ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
            return false;
        }

        return true;
    }

    return false;
}

#ifdef USE_CUDA_GRAPH
// Upper bound on the number of CUDA nodes we are willing to hand to
// cudaGraphUpload.
//
// Above a driver-side capacity, cudaGraphUpload never returns: it livelocks in
// libcuda userspace (a pure sched_yield spin -- zero syscalls, GPU idle, two
// libcuda threads parked forever). No CUDA error is ever reported, so there is
// nothing to check for; the process simply stops. Measured on this fork with a
// capture-clip bisect over the LTX-2.5 DiT (RTX PRO 6000 Blackwell, sm_120,
// drivers 590.48.01 and 610.43.02 -- both affected, so this is not a regression
// in one driver branch):
//
//   latent    last size that uploads    first size that livelocks
//   tiny         10 979 nodes                10 980 nodes
//   production   10 988 nodes                11 014 nodes
//   no-batched-cuBLAS lowering
//                10 698 launch nodes         10 827 launch nodes
//
// The boundary is threshold-like, not a poison node: the first node past it is
// an ordinary k_bin_bcast ADD identical to hundreds that uploaded fine, and the
// same threshold reproduces across two kernel mixes with different function
// counts (26 vs 40), different cumulative kernel-parameter bytes and shared
// memory differing by 450x. Neither node count alone, cumulative
// kernel-parameter bytes, launch attributes, graph memory nodes nor topology
// reproduces it in a standalone process: synthetic linear chains of 14 000
// fully distinct nodes carrying 528 bytes of parameters each (7.4 MB
// cumulative) upload in milliseconds. The capacity is therefore per-context and
// depends on the rest of the process's CUDA state, which is why the limit here
// is conservative rather than set at the measured edge.
//
// 8192 sits ~24 % below the lowest size ever observed to livelock (10 827) and
// far above any LLM decode graph (~1-2k nodes), so the graph fast path -- worth
// ~28 % of decode throughput on this host -- is unaffected. Override with
// GGML_CUDA_GRAPH_MAX_NODES for experiments.
static size_t ggml_cuda_graph_max_nodes() {
    static const size_t max_nodes = []() -> size_t {
        const char * env = getenv("GGML_CUDA_GRAPH_MAX_NODES");
        return env ? (size_t) strtoull(env, nullptr, 10) : 8192;
    }();
    return max_nodes;
}
#endif  // USE_CUDA_GRAPH

static __global__ void k_fused_add_gelu_erf_f32(
        const float * __restrict__ x, const float * __restrict__ b, int b_mode,
        float * __restrict__ dst, int64_t ne0, int64_t total) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int64_t col = idx % ne0;
    const float vb = b_mode == 0 ? b[0] : (b_mode == 1 ? b[col] : b[idx]);
    const float v  = x[idx] + vb;
    dst[idx] = 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f));
}

static __global__ void k_fused_mul_add_f32(
        const float * __restrict__ a,
        const float * __restrict__ b,
        const float * __restrict__ c,
        float * __restrict__ dst,
        int64_t ne0, int64_t ne1,
        int64_t b_ne0, int64_t b_ne1, int64_t b_ne2,
        int64_t b_s1, int64_t b_s2,
        int64_t total) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int64_t i0 = idx % ne0;
    const int64_t t  = idx / ne0;
    const int64_t i1 = t % ne1;
    const int64_t i2 = t / ne1;
    const int64_t bi = (i2 % b_ne2) * b_s2 + (i1 % b_ne1) * b_s1 + (i0 % b_ne0);
    dst[idx] = a[idx] * b[bi] + c[idx];
}

static int ggml_cuda_bcast_mode_1d(const ggml_tensor * t, const ggml_tensor * ref) {
    if (!t || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
        return -1;
    }
    if (ggml_nelements(t) == 1) {
        return 0;
    }
    if (t->ne[0] == ref->ne[0] && ggml_nelements(t) == ref->ne[0]) {
        return 1;
    }
    if (ggml_are_same_shape(t, ref)) {
        return 2;
    }
    return -1;
}

static void ggml_cuda_graph_evaluate_and_capture(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const bool use_cuda_graph, const bool cuda_graph_update_required, const void * graph_key) {
    bool graph_evaluated_or_captured = false;
    // Set when the completed capture is too large to upload; the nodes are then
    // replayed eagerly on the second trip through the loop below (a capture
    // records without executing, so nothing has run yet and replaying is
    // correct).
    bool capture_too_large = false;

    // flag used to determine whether it is an integrated_gpu
    const bool integrated            = ggml_cuda_info().devices[cuda_ctx->device].integrated;

    // Per-op CUDA event profiling (set GGML_CUDA_OP_PROFILE=1 to enable)
    // Only profiles large graphs (training) with n_nodes > 2000
    static bool profile_ops = (getenv("GGML_CUDA_OP_PROFILE") != nullptr);
    static int profile_count = 0;
    const bool do_profile = profile_ops && !use_cuda_graph && cgraph->n_nodes > 2000 && profile_count < 2;
    struct op_profile_entry {
        ggml_op op;
        int64_t ne0, ne1;       // output dimensions
        int64_t src0_ne0, src0_ne1;  // src0 dimensions
        cudaEvent_t start, end;
    };
    std::vector<op_profile_entry> profile_entries;
    if (do_profile) {
        profile_entries.reserve(cgraph->n_nodes);
    }

    ggml_cuda_stream_context & stream_ctx = cuda_ctx->stream_context();
    bool                         is_concurrent_event_active = false;
    ggml_cuda_concurrent_event * concurrent_event           = nullptr;
    bool                         should_launch_concurrent_events = false;

    const auto try_launch_concurrent_event = [&](const ggml_tensor * node) {
        if (stream_ctx.concurrent_events.find(node) != stream_ctx.concurrent_events.end()) {
            concurrent_event = &stream_ctx.concurrent_events[node];

            is_concurrent_event_active = true;

            GGML_LOG_DEBUG("Launching %d streams at %s\n", concurrent_event->n_streams, node->name);

            cudaStream_t main_stream = cuda_ctx->stream();  // this should be stream 0
            GGML_ASSERT(cuda_ctx->curr_stream_no == 0);
            CUDA_CHECK(cudaEventRecord(concurrent_event->fork_event, main_stream));

            for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                cudaStream_t stream = cuda_ctx->stream(cuda_ctx->device, i);
                CUDA_CHECK(cudaStreamWaitEvent(stream, concurrent_event->fork_event));
            }
        }
    };

    while (!graph_evaluated_or_captured) {
        // Only perform the graph execution if CUDA graphs are not enabled, or we are capturing the graph.
        // With the use of CUDA graphs, the execution will be performed by the graph launch.
        if (!use_cuda_graph || cuda_graph_update_required) {
            [[maybe_unused]] int prev_i = 0;

            if (stream_ctx.concurrent_events.size() > 0) {
                should_launch_concurrent_events = true;
                for (const auto & [tensor, event] : stream_ctx.concurrent_events) {
                    should_launch_concurrent_events = should_launch_concurrent_events && event.is_valid();
                }
            }

            if (should_launch_concurrent_events) {
                // Restore original node order within each concurrent region to enable fusion within streams

                std::unordered_map<const ggml_tensor *, int> node_to_idx;
                node_to_idx.reserve(cgraph->n_nodes);
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    node_to_idx[cgraph->nodes[i]] = i;
                }

                for (auto & [fork_node, event] : stream_ctx.concurrent_events) {
                    // Find positions of all nodes from this event in the current graph
                    std::vector<int> positions;
                    positions.reserve(event.original_order.size());

                    bool all_found = true;
                    for (const ggml_tensor * orig_node : event.original_order) {
                        auto it = node_to_idx.find(orig_node);
                        if (it != node_to_idx.end()) {
                            positions.push_back(it->second);
                        } else {
                            all_found = false;
                            break;
                        }
                    }

                    if (!all_found || positions.size() != event.original_order.size()) {
                        continue;
                    }

                    // Sort positions to get contiguous range
                    std::vector<int> sorted_positions = positions;
                    std::sort(sorted_positions.begin(), sorted_positions.end());

                    bool is_contiguous = true;
                    for (size_t i = 1; i < sorted_positions.size(); ++i) {
                        if (sorted_positions[i] != sorted_positions[i-1] + 1) {
                            is_contiguous = false;
                            break;
                        }
                    }

                    if (!is_contiguous) {
                        continue;
                    }

                    // Restore original order at the sorted positions
                    int start_pos = sorted_positions[0];
                    for (size_t i = 0; i < event.original_order.size(); ++i) {
                        cgraph->nodes[start_pos + i] = const_cast<ggml_tensor *>(event.original_order[i]);
                    }
                }
            } else {
                stream_ctx.concurrent_events.clear();
            }

            // PQ4_1 QKV-triple fusion: detect pre-pass.  Find 3 PQ4_1 MUL_MAT
            // nodes sharing src1 within a small window.  Record partners; the
            // main walker dispatches all three at the first (Q) node's
            // position and skips K/V.  Safe because the allocator's
            // ggml_gallocr_pin_fusion_candidates pinned the three outputs
            // (GGML_TENSOR_FLAG_OUTPUT) so no intermediate can overwrite them.
            std::vector<int> pq41_qkv_partner_k(cgraph->n_nodes, -1);
            std::vector<int> pq41_qkv_partner_v(cgraph->n_nodes, -1);
            std::vector<bool> pq41_qkv_consumed(cgraph->n_nodes, false);
            static const bool pq41_qkv_fuse_disabled = (getenv("GGML_PQ41_NO_QKV_FUSE") != nullptr);

            // RMS_NORM + VIEW + SET_ROWS fusion for V KV cache stores.
            // In attention graphs, V's rms_norm (Gemma family) is produced
            // in the V sub-graph but the matching view+set_rows pair is
            // emitted later, after the K cpy — so the three nodes are NOT
            // adjacent in topological order (ggml_can_fuse would reject).
            // We detect non-adjacent triples via lineage: walk SET_ROWS
            // nodes backwards through their VIEW source to the producing
            // RMS_NORM and verify single-use chains.  Partner table is
            // keyed on the SET_ROWS position.
            std::vector<int> rms_set_rows_partner(cgraph->n_nodes, -1);
            std::vector<bool> rms_set_rows_consumed(cgraph->n_nodes, false);
            static const bool rms_set_rows_disabled =
                (getenv("GGML_CUDA_DISABLE_RMS_NORM_SET_ROWS_FUSION") != nullptr);

            if (!rms_set_rows_disabled) {
                // Build tensor → node-idx map once (linear in n_nodes).
                std::unordered_map<const ggml_tensor *, int> node_idx_of;
                node_idx_of.reserve(cgraph->n_nodes * 2);
                for (int i = 0; i < cgraph->n_nodes; i++) {
                    node_idx_of[cgraph->nodes[i]] = i;
                }

                for (int i = 0; i < cgraph->n_nodes; i++) {
                    ggml_tensor * sr = cgraph->nodes[i];
                    if (sr->op != GGML_OP_SET_ROWS)                      continue;
                    // SET_ROWS operand layout: src[0]=data view, src[1]=I64
                    // indices, src[2]=destination parent.  The view we care
                    // about is src[0].
                    if (!sr->src[0])                                     continue;
                    ggml_tensor * view = sr->src[0];
                    if (view->op != GGML_OP_VIEW)                        continue;
                    if (!view->src[0])                                   continue;
                    ggml_tensor * rms = view->src[0];
                    if (rms->op != GGML_OP_RMS_NORM)                     continue;

                    if (!ggml_cuda_should_fuse_rms_norm_set_rows(rms, view, sr)) {
                        continue;
                    }

                    const auto rms_it  = node_idx_of.find(rms);
                    const auto view_it = node_idx_of.find(view);
                    if (rms_it == node_idx_of.end() || view_it == node_idx_of.end()) continue;

                    // Single-use chain: rms feeds only view, view feeds only sr.
                    const int rms_uses  = ggml_node_get_use_count(cgraph, rms_it->second);
                    const int view_uses = ggml_node_get_use_count(cgraph, view_it->second);
                    if (rms_uses != 1 || view_uses != 1) continue;

                    rms_set_rows_partner[i]                = rms_it->second;
                    rms_set_rows_consumed[rms_it->second]  = true;
                    rms_set_rows_consumed[view_it->second] = true;
                }
            }

            // PQ4_1 FFN+GEGLU fusion: keyed on the first MUL_MAT's position.
            // When set, the fused kernel runs at that position and writes the
            // GLU output directly (intermediate gate/up buffers are never
            // touched).  Requires the allocator to have pre-allocated the GLU
            // output via the fusion-pinning pass (ggml-alloc.c).
            //
            // *Experimental, opt-in via GGML_PQ41_FFN_GEGLU_FUSE=1.*  On GPUs
            // whose effective last-level cache is smaller than both FFN weight
            // matrices combined (e.g. Strix Halo gfx1151 with 32 MiB MALL +
            // ~4 MiB GL2 vs Gemma-4 31B's ~80 MB of gate+up weights) this
            // regresses 10% because each block thrashes both matrices.
            // On larger caches (Blackwell's 128 MB) it should win back the
            // GEGLU launch + intermediate-bandwidth cost.
            std::vector<int> pq41_ffn_geglu_gate(cgraph->n_nodes, -1);
            std::vector<int> pq41_ffn_geglu_glu (cgraph->n_nodes, -1);
            static const bool pq41_ffn_geglu_enabled =
                (getenv("GGML_PQ41_FFN_GEGLU_FUSE") != nullptr);

            if (!pq41_qkv_fuse_disabled && pq41_ffn_geglu_enabled) {
                // Scan backward from each GEGLU GLU node for the two
                // producing matmuls.  Detecting from the GLU side is simpler
                // than forward-scanning (GLU is rarer than MUL_MAT) and
                // unambiguous since glu->src[0,1] directly name the partners.
                for (int i = 0; i < cgraph->n_nodes; i++) {
                    ggml_tensor * glu = cgraph->nodes[i];
                    if (glu->op != GGML_OP_GLU)                          continue;
                    if (ggml_get_glu_op(glu) != GGML_GLU_OP_GEGLU)       continue;
                    if (ggml_get_op_params_i32(glu, 1))                  continue;  // swapped
                    if (glu->type != GGML_TYPE_F32)                      continue;
                    if (!glu->src[0] || !glu->src[1])                    continue;

                    ggml_tensor * t_gate = glu->src[0];
                    ggml_tensor * t_up   = glu->src[1];
                    if (t_gate->op != GGML_OP_MUL_MAT)                   continue;
                    if (t_up->op   != GGML_OP_MUL_MAT)                   continue;
                    if (!t_gate->src[0] || t_gate->src[0]->type != GGML_TYPE_PQ4_1) continue;
                    if (!t_up->src[0]   || t_up->src[0]->type   != GGML_TYPE_PQ4_1) continue;
                    if (t_gate->src[1] != t_up->src[1])                  continue;
                    if (!t_gate->src[1] || t_gate->src[1]->ne[1] != 1)   continue;
                    if (t_gate->src[2] || t_up->src[2])                  continue;
                    if (t_gate->src[0]->ne[0] != t_up->src[0]->ne[0])    continue;
                    if (t_gate->ne[1] != 1)                              continue;

                    // Find graph positions of the two matmul nodes.  They're
                    // usually i-2 and i-1 but the detection is written in
                    // terms of tensor equality for robustness.
                    int gate_idx = -1, up_idx = -1;
                    constexpr int LOOKBACK = 32;
                    const int start = std::max(0, i - LOOKBACK);
                    for (int j = i - 1; j >= start; j--) {
                        ggml_tensor * n = cgraph->nodes[j];
                        if (n == t_gate && gate_idx < 0) gate_idx = j;
                        if (n == t_up   && up_idx   < 0) up_idx   = j;
                        if (gate_idx >= 0 && up_idx >= 0) break;
                    }
                    if (gate_idx < 0 || up_idx < 0)                      continue;
                    if (pq41_qkv_consumed[gate_idx])                     continue;
                    if (pq41_qkv_consumed[up_idx])                       continue;

                    // Dispatch position = min(gate_idx, up_idx) so it runs
                    // before both.  Allocator pins the GLU output as OUTPUT
                    // so its buffer is reserved from graph start; our fused
                    // kernel writes there directly.
                    const int dispatch_idx = std::min(gate_idx, up_idx);
                    const int skipped_mm   = std::max(gate_idx, up_idx);
                    pq41_ffn_geglu_gate[dispatch_idx] = gate_idx;
                    pq41_ffn_geglu_glu [dispatch_idx] = i;
                    pq41_qkv_consumed[skipped_mm] = true;
                    pq41_qkv_consumed[i]          = true;  // elide the GLU node
                }
            }

            if (!pq41_qkv_fuse_disabled) {
                for (int i = 0; i < cgraph->n_nodes; i++) {
                    ggml_tensor * n_q = cgraph->nodes[i];
                    if (n_q->op != GGML_OP_MUL_MAT)                              continue;
                    if (!n_q->src[0] || n_q->src[0]->type != GGML_TYPE_PQ4_1)    continue;
                    if (!n_q->src[1] || n_q->src[1]->ne[1] != 1)                 continue;
                    if (n_q->src[2])                                             continue;
                    if (pq41_qkv_consumed[i])                                    continue;
                    if (pq41_ffn_geglu_gate[i] >= 0)                             continue;  // claimed by FFN+GEGLU

                    constexpr int LOOKAHEAD = 32;
                    int j_k = -1, j_v = -1;
                    const int window_end = std::min(cgraph->n_nodes, i + 1 + LOOKAHEAD);
                    for (int j = i + 1; j < window_end; j++) {
                        ggml_tensor * nn = cgraph->nodes[j];
                        if (pq41_qkv_consumed[j])                                continue;
                        if (nn->op != GGML_OP_MUL_MAT)                           continue;
                        if (!nn->src[0] || nn->src[0]->type != GGML_TYPE_PQ4_1)  continue;
                        if (nn->src[1] != n_q->src[1])                           continue;
                        if (nn->src[2])                                          continue;
                        if (nn->src[0]->ne[0] != n_q->src[0]->ne[0])             continue;
                        if (j_k < 0)      { j_k = j; }
                        else if (j_v < 0) { j_v = j; break; }
                    }
                    if (j_k < 0) continue;  // no partner at all
                    // j_v may be -1 → 2-way fusion (FFN gate+up sharing
                    // the post-FFN-norm activation).  The shared Q8_1
                    // quantize of src1 is done once in the fused kernel,
                    // saving one activation-quantize launch per FFN layer.
                    pq41_qkv_partner_k[i]  = j_k;
                    pq41_qkv_partner_v[i]  = j_v;  // -1 marks 2-way
                    pq41_qkv_consumed[j_k] = true;
                    if (j_v >= 0) pq41_qkv_consumed[j_v] = true;
                }
            }

            cuda_ctx->invalidate_q8_1_cache();

            for (int i = 0; i < cgraph->n_nodes; i++) {
                if (prev_i >= 0) {
                    for (int k = prev_i; k < i; ++k) {
                        const ggml_tensor * prev_n = cgraph->nodes[k];
                        if (prev_n->op != GGML_OP_NONE && prev_n->op != GGML_OP_RESHAPE &&
                            prev_n->op != GGML_OP_VIEW && prev_n->op != GGML_OP_TRANSPOSE &&
                            prev_n->op != GGML_OP_PERMUTE) {
                            cuda_ctx->invalidate_q8_1_if_overlaps(prev_n);
                        }
                    }
                }
                if (pq41_qkv_consumed[i])     continue;
                if (rms_set_rows_consumed[i]) continue;
                ggml_tensor * node = cgraph->nodes[i];
                if (is_concurrent_event_active) {
                    cuda_ctx->invalidate_q8_1_cache();
                    GGML_ASSERT(concurrent_event);

                    if (node == concurrent_event->join_node) {
                        cuda_ctx->curr_stream_no = 0;
                        for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                            // Wait on join events of forked streams in the main stream
                            CUDA_CHECK(cudaEventRecord(concurrent_event->join_events[i - 1],
                                                       cuda_ctx->stream(cuda_ctx->device, i)));
                            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), concurrent_event->join_events[i - 1]));
                        }

                        is_concurrent_event_active = false;
                        concurrent_event           = nullptr;
                    } else {
                        GGML_ASSERT (concurrent_event->stream_mapping.find(node) != concurrent_event->stream_mapping.end());
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                } else if (i - prev_i > 1) {
                    //the previous node was fused
                    const ggml_tensor * prev_node = cgraph->nodes[i - 1];
                    try_launch_concurrent_event(prev_node);

                    if (is_concurrent_event_active) {
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                }

#ifdef GGML_CUDA_DEBUG
                const int nodes_fused = i - prev_i - 1;
                if (nodes_fused > 0) {
                    GGML_LOG_INFO("nodes_fused: %d\n", nodes_fused);
                }
#endif
                prev_i = i;

                if (ggml_is_empty(node) || node->op == GGML_OP_RESHAPE || node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE || node->op == GGML_OP_NONE) {
                    continue;
                }

                if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    continue;
                }

                // start of fusion operations
                static bool disable_fusion = (getenv("GGML_CUDA_DISABLE_FUSION") != nullptr);
                if (!disable_fusion) {
                    ggml_cuda_topk_moe_args args;

                    if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
                        cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
                        const bool can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);

                        std::vector<ggml_op> ops;

                        if (can_fuse) {
                            const ggml_tensor * logits  = node->src[0];
                            ggml_tensor *       weights = nullptr;
                            ggml_tensor *       ids     = nullptr;
                            const ggml_tensor * bias    = nullptr;
                            const ggml_tensor * clamp   = nullptr;
                            const ggml_tensor * scale   = nullptr;

                            if (!args.delayed_softmax) {
                                ggml_op gating_op = args.sigmoid ? GGML_OP_UNARY : GGML_OP_SOFT_MAX;
                                int     out_nodes[2];  // nodes which can't be elided

                                if (args.prob_bias) {
                                    bias = cgraph->nodes[i + 2]->src[1];
                                    ops.insert(ops.end(), { gating_op, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT,
                                                            GGML_OP_VIEW, GGML_OP_GET_ROWS });
                                    out_nodes[0] = i + 4;
                                    ids          = cgraph->nodes[i + 4];
                                } else {
                                    ops.insert(ops.end(), { gating_op, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                                            GGML_OP_GET_ROWS });
                                    out_nodes[0] = i + 3;
                                    ids          = cgraph->nodes[i + 3];
                                }

                                if (args.norm) {
                                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP,
                                                            GGML_OP_DIV, GGML_OP_RESHAPE });
                                    clamp = cgraph->nodes[i + ops.size() - 3];
                                }
                                if (args.scale) {
                                    ops.insert(ops.end(), { GGML_OP_SCALE });
                                    scale = cgraph->nodes[i + ops.size() - 1];
                                }

                                weights      = cgraph->nodes[i + ops.size() - 1];
                                out_nodes[1] = i + ops.size() - 1;

                                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                                        ggml_cuda_should_use_topk_moe(node, logits, weights, ids)) {
                                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, clamp, scale, bias, args);
                                    i += ops.size() - 1;
                                    continue;
                                }
                            } else if (!args.norm && !args.prob_bias) {
                                //special case gpt-oss, no norm, no bias.
                                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
                                                        GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
                                weights                     = cgraph->nodes[i + 5];
                                ids                         = cgraph->nodes[i + 1];
                                const ggml_tensor * softmax = cgraph->nodes[i + 4];

                                int out_nodes[2] = { i + 1, i + 5 };
                                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                                        ggml_cuda_should_use_topk_moe(softmax, logits, weights, ids)) {
                                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, clamp, scale, bias, args);
                                    i += ops.size() - 1;
                                    continue;
                                }
                            }
                        }
                    }

                    if (node->op == GGML_OP_RMS_NORM && i + 4 < cgraph->n_nodes &&
                        cgraph->nodes[i + 1]->op == GGML_OP_MUL &&
                        cgraph->nodes[i + 2]->op == GGML_OP_ROPE &&
                        cgraph->nodes[i + 3]->op == GGML_OP_VIEW &&
                        cgraph->nodes[i + 4]->op == GGML_OP_SET_ROWS) {
                        const enum ggml_op ops5[5] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };
                        const int out5 = i + 4;
                        if (ggml_can_fuse_subgraph(cgraph, i, 5, ops5, &out5, 1) &&
                            ggml_cuda_should_fuse_rms_norm_mul_rope(
                                cgraph->nodes[i], cgraph->nodes[i + 1], cgraph->nodes[i + 2],
                                cgraph->nodes[i + 3], cgraph->nodes[i + 4])) {
                            ggml_cuda_op_rms_norm_mul_rope_fused(
                                *cuda_ctx, cgraph->nodes[i], cgraph->nodes[i + 1],
                                cgraph->nodes[i + 2], cgraph->nodes[i + 4]);
                            i += 4;
                            continue;
                        }
                    }

                    if (node->op == GGML_OP_RMS_NORM && i + 2 < cgraph->n_nodes &&
                        cgraph->nodes[i + 1]->op == GGML_OP_MUL &&
                        cgraph->nodes[i + 2]->op == GGML_OP_ROPE) {
                        const enum ggml_op ops3[3] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
                        const int out3 = i + 2;
                        if (ggml_can_fuse_subgraph(cgraph, i, 3, ops3, &out3, 1) &&
                            ggml_cuda_should_fuse_rms_norm_mul_rope(
                                cgraph->nodes[i], cgraph->nodes[i + 1], cgraph->nodes[i + 2])) {
                            ggml_cuda_op_rms_norm_mul_rope_fused(
                                *cuda_ctx, cgraph->nodes[i], cgraph->nodes[i + 1],
                                cgraph->nodes[i + 2], nullptr);
                            i += 2;
                            continue;
                        }
                    }

                    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
                        ggml_tensor * rms_norm = cgraph->nodes[i];
                        ggml_tensor * set_rows = cgraph->nodes[i + 2];
                        ggml_cuda_op_rms_norm_fused_set_rows(*cuda_ctx, rms_norm, set_rows);
                        i += 2;
                        continue;
                    }

                    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
                        ggml_tensor * rope = cgraph->nodes[i];
                        ggml_tensor * set_rows = cgraph->nodes[i + 2];

                        if (getenv("GGML_CUDA_DEBUG")) {
                            fprintf(stderr, "DEBUG: fused ROPE+VIEW+SET_ROWS set_rows_type=%s "
                                    "rope_src0=[%lld,%lld] set_rows_dst=[%lld,%lld,%lld,%lld] "
                                    "set_rows_src1=[%lld,%lld] set_rows_data=%p\n",
                                    ggml_type_name(set_rows->type),
                                    (long long)rope->src[0]->ne[0], (long long)rope->src[0]->ne[1],
                                    (long long)set_rows->ne[0], (long long)set_rows->ne[1],
                                    (long long)set_rows->ne[2], (long long)set_rows->ne[3],
                                    (long long)set_rows->src[1]->ne[0], (long long)set_rows->src[1]->ne[1],
                                    set_rows->data);
                        }
                        ggml_cuda_op_rope_fused(*cuda_ctx, rope, set_rows);
                        // Check for CUDA error right after fused kernel
                        {
                            cudaError_t fused_err = cudaGetLastError();
                            if (fused_err != cudaSuccess) {
                                fprintf(stderr, "DEBUG: fused ROPE+SET_ROWS CUDA error: %s\n",
                                        cudaGetErrorString(fused_err));
                                CUDA_CHECK(fused_err);
                            }
                        }
                        i += 2;
                        continue;
                    }

                    // Fused FlatQuant Kronecker OST rotation:
                    //   [optional MUL(x, pre_scale) -> RESHAPE] -> MUL_MAT(P_R) -> PERMUTE(1,0,2,3) -> CONT
                    //   -> MUL_MAT(P_L) -> PERMUTE(1,0,2,3) -> CONT -> [optional RESHAPE -> MUL(ost_scale)]
                    if (node->op == GGML_OP_MUL || node->op == GGML_OP_MUL_MAT) {
                        auto is_1d_f32_vec = [](const ggml_tensor * t, int64_t n) {
                            return t != nullptr && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
                                   t->ne[0] == n && t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1;
                        };
                        auto is_perm_1023 = [](const ggml_tensor * p, const ggml_tensor * src) {
                            return p != nullptr && p->op == GGML_OP_PERMUTE && p->view_src == src && p->view_offs == 0 &&
                                   p->type == GGML_TYPE_F32 &&
                                   p->ne[0] == src->ne[1] && p->ne[1] == src->ne[0] &&
                                   p->ne[2] == src->ne[2] && p->ne[3] == src->ne[3] &&
                                   p->nb[0] == src->nb[1] && p->nb[1] == src->nb[0] &&
                                   p->nb[2] == src->nb[2] && p->nb[3] == src->nb[3];
                        };
                        int i_mm1 = i;
                        const ggml_tensor * fq_pre_scale = nullptr;
                        const ggml_tensor * fq_x_in      = nullptr;
                        const ggml_tensor * fq_n_pre     = nullptr;
                        bool pre_ok = true;
                        if (node->op == GGML_OP_MUL) {
                            pre_ok = false;
                            if (i + 7 < cgraph->n_nodes &&
                                cgraph->nodes[i + 1]->op == GGML_OP_RESHAPE &&
                                cgraph->nodes[i + 2]->op == GGML_OP_MUL_MAT &&
                                node->type == GGML_TYPE_F32 && ggml_is_contiguous(node) &&
                                node->src[0] && node->src[1]) {
                                const int64_t d_in = node->ne[0];
                                if (is_1d_f32_vec(node->src[1], d_in) && node->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(node->src[0])) {
                                    fq_x_in      = node->src[0];
                                    fq_pre_scale = node->src[1];
                                    fq_n_pre     = node;
                                    i_mm1        = i + 2;
                                    pre_ok       = true;
                                } else if (is_1d_f32_vec(node->src[0], d_in) && node->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(node->src[1])) {
                                    fq_x_in      = node->src[1];
                                    fq_pre_scale = node->src[0];
                                    fq_n_pre     = node;
                                    i_mm1        = i + 2;
                                    pre_ok       = true;
                                }
                            }
                        }
                        if (pre_ok && i_mm1 + 5 < cgraph->n_nodes &&
                            cgraph->nodes[i_mm1 + 0]->op == GGML_OP_MUL_MAT &&
                            cgraph->nodes[i_mm1 + 1]->op == GGML_OP_PERMUTE &&
                            cgraph->nodes[i_mm1 + 2]->op == GGML_OP_CONT &&
                            cgraph->nodes[i_mm1 + 3]->op == GGML_OP_MUL_MAT &&
                            cgraph->nodes[i_mm1 + 4]->op == GGML_OP_PERMUTE &&
                            cgraph->nodes[i_mm1 + 5]->op == GGML_OP_CONT) {
                            const ggml_tensor * n_mm1 = cgraph->nodes[i_mm1 + 0];
                            const ggml_tensor * n_p1  = cgraph->nodes[i_mm1 + 1];
                            const ggml_tensor * n_c1  = cgraph->nodes[i_mm1 + 2];
                            const ggml_tensor * n_mm2 = cgraph->nodes[i_mm1 + 3];
                            const ggml_tensor * n_p2  = cgraph->nodes[i_mm1 + 4];
                            ggml_tensor       * n_c2  = cgraph->nodes[i_mm1 + 5];
                            const ggml_tensor * pr    = n_mm1->src[0];
                            const ggml_tensor * xm    = n_mm1->src[1];
                            const ggml_tensor * pl    = n_mm2->src[0];
                            const bool core_ok =
                                pr && xm && pl &&
                                pr->type == GGML_TYPE_F32 && pl->type == GGML_TYPE_F32 &&
                                xm->type == GGML_TYPE_F32 && n_mm1->type == GGML_TYPE_F32 &&
                                n_c1->type == GGML_TYPE_F32 && n_mm2->type == GGML_TYPE_F32 &&
                                n_c2->type == GGML_TYPE_F32 &&
                                ggml_is_contiguous(pr) && ggml_is_contiguous(pl) && ggml_is_contiguous(xm) &&
                                ggml_is_contiguous(n_mm1) && ggml_is_contiguous(n_c1) &&
                                ggml_is_contiguous(n_mm2) && ggml_is_contiguous(n_c2) &&
                                pr->ne[0] > 0 && pr->ne[0] <= 64 && pr->ne[1] == pr->ne[0] && pr->ne[2] == 1 && pr->ne[3] == 1 &&
                                pl->ne[0] > 0 && pl->ne[0] <= 64 && pl->ne[1] == pl->ne[0] && pl->ne[2] == 1 && pl->ne[3] == 1 &&
                                pr->ne[0] * pl->ne[0] <= 4096 &&
                                xm->ne[0] == pr->ne[0] && xm->ne[1] == pl->ne[0] && xm->ne[2] > 0 && xm->ne[3] == 1 &&
                                !(pr->buffer && ggml_backend_buft_is_cuda_split(pr->buffer->buft)) &&
                                !(pl->buffer && ggml_backend_buft_is_cuda_split(pl->buffer->buft)) &&
                                is_perm_1023(n_p1, n_mm1) && n_c1->src[0] == n_p1 &&
                                n_mm2->src[1] == n_c1 &&
                                is_perm_1023(n_p2, n_mm2) && n_c2->src[0] == n_p2 &&
                                (fq_n_pre == nullptr || (xm == cgraph->nodes[i + 1] && xm->view_src == fq_n_pre && xm->view_offs == 0 &&
                                                         ggml_nelements(fq_x_in) == pr->ne[0] * pl->ne[0] * xm->ne[2]));
                            if (core_ok) {
                                if (fq_n_pre == nullptr) {
                                    fq_x_in = xm;
                                }
                                int     idxs[10];
                                ggml_op ops[10];
                                int     n_all = 0;
                                if (fq_n_pre != nullptr) {
                                    idxs[n_all] = i + 0; ops[n_all] = GGML_OP_MUL;     ++n_all;
                                    idxs[n_all] = i + 1; ops[n_all] = GGML_OP_RESHAPE; ++n_all;
                                }
                                for (int q = 0; q < 6; ++q) {
                                    idxs[n_all] = i_mm1 + q;
                                    ops[n_all]  = cgraph->nodes[i_mm1 + q]->op;
                                    ++n_all;
                                }
                                ggml_tensor       * fq_dst       = n_c2;
                                const ggml_tensor * fq_ost_scale = nullptr;
                                int                 fq_end_idx   = i_mm1 + 5;
                                const int64_t       d_in         = pr->ne[0] * pl->ne[0];
                                const int64_t       n_elems      = d_in * xm->ne[2];

                                // Optional trailing [RESHAPE] -> MUL(ost_scale)
                                if (i_mm1 + 7 < cgraph->n_nodes &&
                                    cgraph->nodes[i_mm1 + 6]->op == GGML_OP_RESHAPE &&
                                    cgraph->nodes[i_mm1 + 7]->op == GGML_OP_MUL) {
                                    const ggml_tensor * n_rs   = cgraph->nodes[i_mm1 + 6];
                                    ggml_tensor       * n_post = cgraph->nodes[i_mm1 + 7];
                                    if (n_rs->view_src == n_c2 && n_rs->view_offs == 0 && ggml_is_contiguous(n_rs) &&
                                        n_post->type == GGML_TYPE_F32 && ggml_is_contiguous(n_post) &&
                                        ggml_nelements(n_post) == n_elems && n_post->src[0] && n_post->src[1]) {
                                        if (n_post->src[0] == n_rs && is_1d_f32_vec(n_post->src[1], d_in)) {
                                            fq_ost_scale = n_post->src[1];
                                            fq_dst       = n_post;
                                            fq_end_idx   = i_mm1 + 7;
                                            idxs[n_all] = i_mm1 + 6; ops[n_all] = GGML_OP_RESHAPE; ++n_all;
                                            idxs[n_all] = i_mm1 + 7; ops[n_all] = GGML_OP_MUL;     ++n_all;
                                        } else if (n_post->src[1] == n_rs && is_1d_f32_vec(n_post->src[0], d_in)) {
                                            fq_ost_scale = n_post->src[0];
                                            fq_dst       = n_post;
                                            fq_end_idx   = i_mm1 + 7;
                                            idxs[n_all] = i_mm1 + 6; ops[n_all] = GGML_OP_RESHAPE; ++n_all;
                                            idxs[n_all] = i_mm1 + 7; ops[n_all] = GGML_OP_MUL;     ++n_all;
                                        }
                                    }
                                } else if (i_mm1 + 6 < cgraph->n_nodes &&
                                           cgraph->nodes[i_mm1 + 6]->op == GGML_OP_MUL) {
                                    ggml_tensor * n_post = cgraph->nodes[i_mm1 + 6];
                                    if (n_post->type == GGML_TYPE_F32 && ggml_is_contiguous(n_post) &&
                                        ggml_nelements(n_post) == n_elems && n_post->src[0] && n_post->src[1]) {
                                        if (n_post->src[0] == n_c2 && is_1d_f32_vec(n_post->src[1], d_in)) {
                                            fq_ost_scale = n_post->src[1];
                                            fq_dst       = n_post;
                                            fq_end_idx   = i_mm1 + 6;
                                            idxs[n_all] = i_mm1 + 6; ops[n_all] = GGML_OP_MUL; ++n_all;
                                        } else if (n_post->src[1] == n_c2 && is_1d_f32_vec(n_post->src[0], d_in)) {
                                            fq_ost_scale = n_post->src[0];
                                            fq_dst       = n_post;
                                            fq_end_idx   = i_mm1 + 6;
                                            idxs[n_all] = i_mm1 + 6; ops[n_all] = GGML_OP_MUL; ++n_all;
                                        }
                                    }
                                }

                                const bool no_overlap =
                                    !ggml_cuda_tensors_overlap(fq_dst, pr) &&
                                    !ggml_cuda_tensors_overlap(fq_dst, pl) &&
                                    !ggml_cuda_tensors_overlap(fq_dst, fq_pre_scale) &&
                                    !ggml_cuda_tensors_overlap(fq_dst, fq_ost_scale) &&
                                    (fq_dst->data == fq_x_in->data || !ggml_cuda_tensors_overlap(fq_dst, fq_x_in));
                                if (no_overlap &&
                                    ggml_can_fuse_subgraph_ext(cgraph, idxs, n_all, ops, &fq_end_idx, 1)) {
                                    if (ggml_cuda_op_flatquant_ost(
                                            *cuda_ctx, fq_x_in, pr, pl, fq_pre_scale, fq_ost_scale, fq_dst)) {
                                        i = fq_end_idx;
                                        continue;
                                    }
                                }
                            }
                        }
                    }

                    if (node->op == GGML_OP_MUL && node->type == GGML_TYPE_F32 &&
                        node->ne[1] >= 2 && node->ne[1] <= 16 && node->ne[3] == 1 &&
                        node->src[0] && node->src[1] &&
                        node->src[0]->type == GGML_TYPE_F32 && node->src[1]->type == GGML_TYPE_F32) {
                        const ggml_tensor * experts = nullptr;
                        const ggml_tensor * probs   = nullptr;
                        if (node->src[0]->ne[0] == node->ne[0] && node->src[0]->ne[1] == node->ne[1] &&
                            node->src[0]->ne[2] == node->ne[2] && node->src[0]->ne[3] == 1 &&
                            node->src[1]->ne[0] == 1 && node->src[1]->ne[1] == node->ne[1] &&
                            node->src[1]->ne[2] == node->ne[2] && node->src[1]->ne[3] == 1) {
                            experts = node->src[0];
                            probs   = node->src[1];
                        } else if (node->src[1]->ne[0] == node->ne[0] && node->src[1]->ne[1] == node->ne[1] &&
                            node->src[1]->ne[2] == node->ne[2] && node->src[1]->ne[3] == 1 &&
                            node->src[0]->ne[0] == 1 && node->src[0]->ne[1] == node->ne[1] &&
                            node->src[0]->ne[2] == node->ne[2] && node->src[0]->ne[3] == 1) {
                            experts = node->src[1];
                            probs   = node->src[0];
                        }
                        const int k_exp = (int) node->ne[1];
                        if (experts && probs && node->ne[2] <= 65535 &&
                            ggml_is_contiguous(experts) &&
                            probs->nb[0] == sizeof(float) &&
                            probs->nb[1] % sizeof(float) == 0 && probs->nb[2] % sizeof(float) == 0 &&
                            i + 2 * k_exp - 1 < cgraph->n_nodes) {
                            bool matched = true;
                            for (int e = 0; e < k_exp; ++e) {
                                const ggml_tensor * v = cgraph->nodes[i + 1 + e];
                                if (v->op != GGML_OP_VIEW || v->view_src != node ||
                                    v->ne[0] != node->ne[0] || v->ne[1] != node->ne[2] ||
                                    v->ne[2] != 1 || v->ne[3] != 1 ||
                                    v->view_offs != (size_t) e * node->nb[1] ||
                                    v->nb[0] != node->nb[0] || v->nb[1] != node->nb[2]) {
                                    matched = false;
                                    break;
                                }
                            }
                            if (matched) {
                                const ggml_tensor * acc_node = cgraph->nodes[i + 1]; // view 0
                                for (int e = 1; e < k_exp; ++e) {
                                    const ggml_tensor * add_n = cgraph->nodes[i + k_exp + e];
                                    const ggml_tensor * v_e   = cgraph->nodes[i + 1 + e];
                                    const bool pair_ok = add_n->op == GGML_OP_ADD && add_n->type == GGML_TYPE_F32 &&
                                        add_n->ne[0] == node->ne[0] && add_n->ne[1] == node->ne[2] &&
                                        add_n->ne[2] == 1 && add_n->ne[3] == 1 &&
                                        ggml_is_contiguous(add_n) &&
                                        ((add_n->src[0] == acc_node && add_n->src[1] == v_e) ||
                                         (add_n->src[1] == acc_node && add_n->src[0] == v_e));
                                    if (!pair_ok) {
                                        matched = false;
                                        break;
                                    }
                                    acc_node = add_n;
                                }
                            }
                            if (matched) {
                                std::vector<ggml_op> ops(2 * k_exp);
                                ops[0] = GGML_OP_MUL;
                                for (int e = 0; e < k_exp; ++e) {
                                    ops[1 + e] = GGML_OP_VIEW;
                                }
                                for (int e = 1; e < k_exp; ++e) {
                                    ops[k_exp + e] = GGML_OP_ADD;
                                }
                                ggml_tensor * out_node = cgraph->nodes[i + 2 * k_exp - 1];
                                const ggml_tensor * residual = nullptr;
                                int fused_len = 2 * k_exp;

                                // Optionally fold trailing residual ADD(moe_out, residual) into the same kernel.
                                if (i + 2 * k_exp < cgraph->n_nodes) {
                                    ggml_tensor * res_add = cgraph->nodes[i + 2 * k_exp];
                                    if (res_add->op == GGML_OP_ADD && res_add->type == GGML_TYPE_F32 &&
                                        ggml_are_same_shape(res_add, out_node) &&
                                        ggml_is_contiguous(res_add)) {
                                        const ggml_tensor * cand_res = nullptr;
                                        if (res_add->src[0] == out_node && res_add->src[1] != out_node) {
                                            cand_res = res_add->src[1];
                                        } else if (res_add->src[1] == out_node && res_add->src[0] != out_node) {
                                            cand_res = res_add->src[0];
                                        }
                                        if (cand_res && cand_res->type == GGML_TYPE_F32 &&
                                            ggml_are_same_shape(cand_res, out_node) &&
                                            ggml_is_contiguous(cand_res)) {
                                            std::vector<ggml_op> ops_res = ops;
                                            ops_res.push_back(GGML_OP_ADD);
                                            int out_idx = i + 2 * k_exp;
                                            if (ggml_can_fuse_subgraph(cgraph, i, ops_res.size(), ops_res.data(), &out_idx, 1)) {
                                                residual  = cand_res;
                                                out_node  = res_add;
                                                fused_len = 2 * k_exp + 1;
                                            }
                                        }
                                    }
                                }

                                // Inkling bs=1: try fusing trailing post-MLP static ShortConv (+ optional residual ADD)
                                // directly with the MoE weighted sum (1 kernel instead of moe_wsum + static_sconv).
                                if (residual == nullptr && experts->ne[2] == 1 && experts->ne[3] == 1 &&
                                    k_exp >= 2 && k_exp <= 16) {
                                    const int add_end = i + 2 * k_exp - 1;
                                    int sc_i = add_end + 1;
                                    while (sc_i < cgraph->n_nodes && sc_i <= add_end + 4 &&
                                           (cgraph->nodes[sc_i]->op == GGML_OP_VIEW ||
                                            cgraph->nodes[sc_i]->op == GGML_OP_RESHAPE ||
                                            cgraph->nodes[sc_i]->op == GGML_OP_TRANSPOSE)) {
                                        ++sc_i;
                                    }
                                    if (sc_i + 7 < cgraph->n_nodes &&
                                        cgraph->nodes[sc_i + 0]->op == GGML_OP_CONCAT &&
                                        cgraph->nodes[sc_i + 1]->op == GGML_OP_VIEW &&
                                        cgraph->nodes[sc_i + 2]->op == GGML_OP_VIEW &&
                                        cgraph->nodes[sc_i + 3]->op == GGML_OP_CPY &&
                                        cgraph->nodes[sc_i + 4]->op == GGML_OP_SSM_CONV &&
                                        cgraph->nodes[sc_i + 5]->op == GGML_OP_RESHAPE &&
                                        cgraph->nodes[sc_i + 6]->op == GGML_OP_ADD &&
                                        cgraph->nodes[sc_i + 7]->op == GGML_OP_SCALE) {
                                        const ggml_tensor * bx        = cgraph->nodes[sc_i + 0];
                                        const ggml_tensor * new_conv  = cgraph->nodes[sc_i + 1];
                                        ggml_tensor       * dst_slice = cgraph->nodes[sc_i + 2];
                                        const ggml_tensor * cpy_n     = cgraph->nodes[sc_i + 3];
                                        const ggml_tensor * conv_out  = cgraph->nodes[sc_i + 4];
                                        const ggml_tensor * conv_2d   = cgraph->nodes[sc_i + 5];
                                        const ggml_tensor * add_n     = cgraph->nodes[sc_i + 6];
                                        ggml_tensor       * scale_n   = cgraph->nodes[sc_i + 7];
                                        const ggml_tensor * conv_prev = bx->src[0];
                                        const ggml_tensor * x_T       = bx->src[1];
                                        const ggml_tensor * x_3d      = (x_T && x_T->op == GGML_OP_TRANSPOSE) ? x_T->src[0] : nullptr;
                                        const ggml_tensor * x_sc      = (x_3d && x_3d->op == GGML_OP_RESHAPE) ? x_3d->src[0] : nullptr;
                                        const int32_t       dim       = ggml_get_op_params_i32(bx, 0);
                                        const float         sc        = ggml_get_op_params_f32(scale_n, 0);
                                        const float         sb        = ggml_get_op_params_f32(scale_n, 1);
                                        const bool sc_ok =
                                            dim == 0 && x_sc == out_node && conv_prev != nullptr &&
                                            conv_prev->ne[0] == 3 && conv_prev->ne[2] == 1 &&
                                            new_conv->src[0] == bx &&
                                            new_conv->ne[0] == 3 && new_conv->ne[1] == conv_prev->ne[1] && new_conv->ne[2] == 1 &&
                                            new_conv->view_offs == (size_t) (bx->ne[0] - 3) * bx->nb[0] &&
                                            cpy_n->src[0] == new_conv && cpy_n->src[1] == dst_slice &&
                                            conv_out->src[0] == bx && conv_2d->src[0] == conv_out &&
                                            ((add_n->src[0] == conv_2d && add_n->src[1] == out_node) ||
                                             (add_n->src[1] == conv_2d && add_n->src[0] == out_node)) &&
                                            scale_n->src[0] == add_n && sb == 0.0f;
                                        if (sc_ok) {
                                            int     idxs[64];
                                            ggml_op ops_sc[64];
                                            int     n_sub = 0;
                                            for (int k = i; k <= sc_i + 7; ++k) {
                                                if (cgraph->nodes[k] == conv_prev || k == sc_i + 2) {
                                                    continue;
                                                }
                                                idxs[n_sub]   = k;
                                                ops_sc[n_sub] = cgraph->nodes[k]->op;
                                                ++n_sub;
                                            }
                                            bool fused_sc = false;
                                            if (sc_i + 8 < cgraph->n_nodes && cgraph->nodes[sc_i + 8]->op == GGML_OP_ADD) {
                                                ggml_tensor * add_res_n = cgraph->nodes[sc_i + 8];
                                                const ggml_tensor * other_res =
                                                    (add_res_n->src[0] == scale_n) ? add_res_n->src[1] :
                                                    (add_res_n->src[1] == scale_n) ? add_res_n->src[0] : nullptr;
                                                if (other_res != nullptr) {
                                                    idxs[n_sub]   = sc_i + 8;
                                                    ops_sc[n_sub] = GGML_OP_ADD;
                                                    const int outs2[2] = { sc_i + 3, sc_i + 8 };
                                                    if (ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub + 1, ops_sc, outs2, 2) &&
                                                        ggml_cuda_op_inkling_moe_wsum_sconv_bs1(
                                                            *cuda_ctx, experts, probs,
                                                            conv_prev, conv_out->src[1], sc,
                                                            dst_slice, add_res_n, other_res)) {
                                                        i = sc_i + 8;
                                                        fused_sc = true;
                                                    }
                                                }
                                            }
                                            if (fused_sc) {
                                                continue;
                                            }
                                            const int outs2[2] = { sc_i + 3, sc_i + 7 };
                                            if (ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops_sc, outs2, 2) &&
                                                ggml_cuda_op_inkling_moe_wsum_sconv_bs1(
                                                    *cuda_ctx, experts, probs,
                                                    conv_prev, conv_out->src[1], sc,
                                                    dst_slice, scale_n)) {
                                                i = sc_i + 7;
                                                continue;
                                            }
                                        }
                                    }
                                }

                                bool can_run = (residual != nullptr);
                                if (!can_run) {
                                    int out_idx = i + 2 * k_exp - 1;
                                    can_run = ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), &out_idx, 1);
                                }
                                if (can_run) {
                                    // Guard against ggml_gallocr reusing experts/probs storage for out_node
                                    // (for n_tok > 1, cross-token writes to out_node[tok] race with reads of experts[0..tok-1]).
                                    auto moe_overlap = [](const ggml_tensor * a, const ggml_tensor * b) -> bool {
                                        if (!a || !b || !a->data || !b->data) {
                                            return false;
                                        }
                                        const uintptr_t a0 = (uintptr_t) a->data;
                                        const uintptr_t a1 = a0 + ggml_nbytes(a);
                                        const uintptr_t b0 = (uintptr_t) b->data;
                                        const uintptr_t b1 = b0 + ggml_nbytes(b);
                                        return a0 < b1 && b0 < a1;
                                    };
                                    const bool unsafe_alias =
                                        moe_overlap(out_node, probs) ||
                                        (moe_overlap(out_node, experts) &&
                                         (experts->ne[2] > 1 ||
                                          (((uintptr_t) out_node->data - (uintptr_t) experts->data) % experts->nb[1]) != 0));
                                    if (!unsafe_alias) {
                                        ggml_cuda_op_moe_weighted_sum(*cuda_ctx, experts, probs, residual, out_node);
                                        i += fused_len - 1;
                                        continue;
                                    }
                                }
                            }
                        }
                    }

                    if (node->op == GGML_OP_REPEAT && i + 6 < cgraph->n_nodes &&
                        cgraph->nodes[i + 1]->op == GGML_OP_SCALE &&
                        cgraph->nodes[i + 2]->op == GGML_OP_UNARY &&
                        cgraph->nodes[i + 3]->op == GGML_OP_SCALE &&
                        cgraph->nodes[i + 4]->op == GGML_OP_RESHAPE &&
                        cgraph->nodes[i + 5]->op == GGML_OP_MUL &&
                        cgraph->nodes[i + 6]->op == GGML_OP_ADD) {
                        static const ggml_op ops7[7] = {
                            GGML_OP_REPEAT,
                            GGML_OP_SCALE,
                            GGML_OP_UNARY,
                            GGML_OP_SCALE,
                            GGML_OP_RESHAPE,
                            GGML_OP_MUL,
                            GGML_OP_ADD,
                        };
                        const int out7 = i + 6;
                        if (ggml_can_fuse_subgraph(cgraph, i, 7, ops7, &out7, 1)) {
                            const ggml_tensor * rep = cgraph->nodes[i + 0];
                            const ggml_tensor * s1  = cgraph->nodes[i + 1];
                            const ggml_tensor * sig = cgraph->nodes[i + 2];
                            const ggml_tensor * s2  = cgraph->nodes[i + 3];
                            const ggml_tensor * w   = cgraph->nodes[i + 4];
                            const ggml_tensor * mul = cgraph->nodes[i + 5];
                            ggml_tensor       * add = cgraph->nodes[i + 6];
                            const float s1_scale = ggml_get_op_params_f32(s1, 0);
                            const float s1_bias  = ggml_get_op_params_f32(s1, 1);
                            const float s2_scale = ggml_get_op_params_f32(s2, 0);
                            const float s2_bias  = ggml_get_op_params_f32(s2, 1);
                            const bool edges_ok =
                                ggml_get_unary_op(sig) == GGML_UNARY_OP_SIGMOID &&
                                s1_bias == 0.0f && s2_bias == 0.0f &&
                                sig->src[0] == s1 &&
                                s2->src[0]  == sig &&
                                w->src[0]   == s2 &&
                                ((mul->src[0] == rep && mul->src[1] == w) ||
                                 (mul->src[1] == rep && mul->src[0] == w)) &&
                                (add->src[0] == mul || add->src[1] == mul);
                            if (edges_ok) {
                                const ggml_tensor * R = (add->src[0] == mul) ? add->src[1] : add->src[0];
                                if (ggml_cuda_op_q4x_hc_combine(*cuda_ctx, R, rep->src[0], s1->src[0], s1_scale, s2_scale, add)) {
                                    i += 6;
                                    continue;
                                }
                            }
                        }
                    }

                    // Fused Qwen4Exp HC down + scale + SiLU (+ optional inject projection)
                    if (node->op == GGML_OP_MUL_MAT &&
                        (node->src[0]->type == GGML_TYPE_BF16 || node->src[0]->type == GGML_TYPE_F16 || node->src[0]->type == GGML_TYPE_Q8_0) &&
                        node->src[1]->ne[1] <= 8 && i + 2 < cgraph->n_nodes &&
                        cgraph->nodes[i + 1]->op == GGML_OP_SCALE &&
                        cgraph->nodes[i + 2]->op == GGML_OP_UNARY &&
                        ggml_get_unary_op(cgraph->nodes[i + 2]) == GGML_UNARY_OP_SILU) {
                        bool fused_down = false;
                        if (i + 3 < cgraph->n_nodes &&
                            cgraph->nodes[i + 3]->op == GGML_OP_MUL_MAT &&
                            (cgraph->nodes[i + 3]->src[0]->type == GGML_TYPE_BF16 ||
                             cgraph->nodes[i + 3]->src[0]->type == GGML_TYPE_F16 ||
                             cgraph->nodes[i + 3]->src[0]->type == GGML_TYPE_Q8_0) &&
                            cgraph->nodes[i + 3]->src[1] == node->src[1]) {
                            static const ggml_op ops4[4] = {
                                GGML_OP_MUL_MAT,
                                GGML_OP_SCALE,
                                GGML_OP_UNARY,
                                GGML_OP_MUL_MAT,
                            };
                            const int outs2[2] = { i + 2, i + 3 };
                            if (ggml_can_fuse_subgraph(cgraph, i, 4, ops4, outs2, 2)) {
                                const ggml_tensor * mm_dn = cgraph->nodes[i + 0];
                                const ggml_tensor * sc    = cgraph->nodes[i + 1];
                                ggml_tensor       * silu  = cgraph->nodes[i + 2];
                                ggml_tensor       * mm_ij = cgraph->nodes[i + 3];
                                if (sc->src[0] == mm_dn && silu->src[0] == sc &&
                                    ggml_get_op_params_f32(sc, 1) == 0.0f &&
                                    ggml_cuda_op_q4x_hc_down_silu_inject_bf16(
                                        *cuda_ctx, mm_dn->src[0], mm_dn->src[1],
                                        ggml_get_op_params_f32(sc, 0), silu,
                                        mm_ij->src[0], mm_ij)) {
                                    i += 3;
                                    fused_down = true;
                                }
                            }
                        }
                        if (fused_down) {
                            continue;
                        }
                        static const ggml_op ops3[3] = {
                            GGML_OP_MUL_MAT,
                            GGML_OP_SCALE,
                            GGML_OP_UNARY,
                        };
                        const int out3 = i + 2;
                        if (ggml_can_fuse_subgraph(cgraph, i, 3, ops3, &out3, 1)) {
                            const ggml_tensor * mm_dn = cgraph->nodes[i + 0];
                            const ggml_tensor * sc    = cgraph->nodes[i + 1];
                            ggml_tensor       * silu  = cgraph->nodes[i + 2];
                            if (sc->src[0] == mm_dn && silu->src[0] == sc &&
                                ggml_get_op_params_f32(sc, 1) == 0.0f &&
                                ggml_cuda_op_q4x_hc_down_silu_inject_bf16(
                                    *cuda_ctx, mm_dn->src[0], mm_dn->src[1],
                                    ggml_get_op_params_f32(sc, 0), silu,
                                    nullptr, nullptr)) {
                                i += 2;
                                continue;
                            }
                        }
                    }

                    // Fused Qwen4Exp HC up (BF16/F16/Q8_0) + SIGMOID + MUL(xn, gate) + RESHAPE + DSV4_MOE_WSUM
                    if (node->op == GGML_OP_MUL_MAT &&
                        (node->src[0]->type == GGML_TYPE_BF16 || node->src[0]->type == GGML_TYPE_F16 || node->src[0]->type == GGML_TYPE_Q8_0) &&
                        node->src[1]->ne[1] <= 8 && i + 4 < cgraph->n_nodes &&
                        cgraph->nodes[i + 1]->op == GGML_OP_UNARY &&
                        ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SIGMOID &&
                        cgraph->nodes[i + 2]->op == GGML_OP_MUL &&
                        cgraph->nodes[i + 3]->op == GGML_OP_RESHAPE &&
                        cgraph->nodes[i + 4]->op == GGML_OP_DSV4_MOE_WSUM) {
                        static const ggml_op ops5[5] = {
                            GGML_OP_MUL_MAT,
                            GGML_OP_UNARY,
                            GGML_OP_MUL,
                            GGML_OP_RESHAPE,
                            GGML_OP_DSV4_MOE_WSUM,
                        };
                        const int out5 = i + 4;
                        if (ggml_can_fuse_subgraph(cgraph, i, 5, ops5, &out5, 1)) {
                            const ggml_tensor * mm_up = cgraph->nodes[i + 0];
                            const ggml_tensor * sig   = cgraph->nodes[i + 1];
                            const ggml_tensor * mul   = cgraph->nodes[i + 2];
                            const ggml_tensor * rsh   = cgraph->nodes[i + 3];
                            ggml_tensor       * wsum  = cgraph->nodes[i + 4];
                            const bool edges_ok =
                                sig->src[0]  == mm_up &&
                                (mul->src[0] == sig || mul->src[1] == sig) &&
                                rsh->src[0]  == mul &&
                                wsum->src[0] == rsh;
                            if (edges_ok) {
                                const ggml_tensor * xn = (mul->src[0] == sig) ? mul->src[1] : mul->src[0];
                                if (ggml_cuda_op_q4x_hc_up_gate_mean_bf16(
                                        *cuda_ctx, mm_up->src[0], mm_up->src[1], xn, wsum->src[1], wsum)) {
                                    i += 4;
                                    continue;
                                }
                            }
                        }
                    }

                    // Fused Qwen4Exp gated residual read: SIGMOID(up) -> MUL(xn, gate) -> RESHAPE -> DSV4_MOE_WSUM
                    if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID &&
                        i + 3 < cgraph->n_nodes &&
                        cgraph->nodes[i + 1]->op == GGML_OP_MUL &&
                        cgraph->nodes[i + 2]->op == GGML_OP_RESHAPE &&
                        cgraph->nodes[i + 3]->op == GGML_OP_DSV4_MOE_WSUM) {
                        static const ggml_op ops4[4] = {
                            GGML_OP_UNARY,
                            GGML_OP_MUL,
                            GGML_OP_RESHAPE,
                            GGML_OP_DSV4_MOE_WSUM,
                        };
                        const int out4 = i + 3;
                        if (ggml_can_fuse_subgraph(cgraph, i, 4, ops4, &out4, 1)) {
                            const ggml_tensor * sig  = cgraph->nodes[i + 0];
                            const ggml_tensor * mul  = cgraph->nodes[i + 1];
                            const ggml_tensor * rsh  = cgraph->nodes[i + 2];
                            ggml_tensor       * wsum = cgraph->nodes[i + 3];
                            const bool edges_ok =
                                (mul->src[0] == sig || mul->src[1] == sig) &&
                                rsh->src[0]  == mul &&
                                wsum->src[0] == rsh;
                            if (edges_ok) {
                                const ggml_tensor * xn = (mul->src[0] == sig) ? mul->src[1] : mul->src[0];
                                if (ggml_cuda_op_q4x_hc_gate_mean(*cuda_ctx, xn, sig->src[0], wsum->src[1], wsum)) {
                                    i += 3;
                                    continue;
                                }
                            }
                        }
                    }

                    // Fused SSM_CONV -> UNARY(SILU)
                    if (node->op == GGML_OP_SSM_CONV && i + 1 < cgraph->n_nodes &&
                        cgraph->nodes[i + 1]->op == GGML_OP_UNARY &&
                        ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SILU) {
                        static const ggml_op ops2[2] = { GGML_OP_SSM_CONV, GGML_OP_UNARY };
                        const int out2 = i + 1;
                        if (ggml_can_fuse_subgraph(cgraph, i, 2, ops2, &out2, 1)) {
                            const ggml_tensor * conv = cgraph->nodes[i + 0];
                            ggml_tensor       * silu = cgraph->nodes[i + 1];
                            if (silu->src[0] == conv &&
                                conv->src[0]->type == GGML_TYPE_F32 && silu->type == GGML_TYPE_F32 &&
                                ggml_are_same_shape(conv, silu) && ggml_is_contiguous(silu) &&
                                !ggml_cuda_tensors_overlap(silu, conv->src[0]) &&
                                !ggml_cuda_tensors_overlap(silu, conv->src[1])) {
                                ggml_cuda_op_ssm_conv_silu(*cuda_ctx, conv, silu);
                                i += 1;
                                continue;
                            }
                        }
                    }

                    // Fused GDN gate: ADD(a, b) -> UNARY(SOFTPLUS) -> MUL(..., c)
                    if (node->op == GGML_OP_ADD && i + 2 < cgraph->n_nodes &&
                        cgraph->nodes[i + 1]->op == GGML_OP_UNARY &&
                        ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SOFTPLUS &&
                        cgraph->nodes[i + 2]->op == GGML_OP_MUL) {
                        static const ggml_op ops3[3] = { GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL };
                        const int out3 = i + 2;
                        if (ggml_can_fuse_subgraph(cgraph, i, 3, ops3, &out3, 1)) {
                            const ggml_tensor * add = cgraph->nodes[i + 0];
                            const ggml_tensor * sp  = cgraph->nodes[i + 1];
                            ggml_tensor       * mul = cgraph->nodes[i + 2];
                            if (sp->src[0] == add && (mul->src[0] == sp || mul->src[1] == sp)) {
                                const ggml_tensor * c = (mul->src[0] == sp) ? mul->src[1] : mul->src[0];
                                if (ggml_cuda_op_add_softplus_mul(*cuda_ctx, add->src[0], add->src[1], c, mul)) {
                                    i += 2;
                                    continue;
                                }
                            }
                        }
                    }

                    // Fused GDN output norm + sigmoid gate: RMS_NORM(o) -> MUL(..., w) -> UNARY(SIGMOID)(z) -> MUL
                    if (node->op == GGML_OP_RMS_NORM && i + 3 < cgraph->n_nodes &&
                        cgraph->nodes[i + 1]->op == GGML_OP_MUL &&
                        cgraph->nodes[i + 2]->op == GGML_OP_UNARY &&
                        ggml_get_unary_op(cgraph->nodes[i + 2]) == GGML_UNARY_OP_SIGMOID &&
                        cgraph->nodes[i + 3]->op == GGML_OP_MUL) {
                        static const ggml_op ops4[4] = {
                            GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL,
                        };
                        const int out4 = i + 3;
                        if (ggml_can_fuse_subgraph(cgraph, i, 4, ops4, &out4, 1)) {
                            const ggml_tensor * rn   = cgraph->nodes[i + 0];
                            const ggml_tensor * mulw = cgraph->nodes[i + 1];
                            const ggml_tensor * sig  = cgraph->nodes[i + 2];
                            ggml_tensor       * mulg = cgraph->nodes[i + 3];
                            if ((mulw->src[0] == rn || mulw->src[1] == rn) &&
                                ((mulg->src[0] == mulw && mulg->src[1] == sig) ||
                                 (mulg->src[1] == mulw && mulg->src[0] == sig))) {
                                const ggml_tensor * w = (mulw->src[0] == rn) ? mulw->src[1] : mulw->src[0];
                                float eps = 0.0f;
                                memcpy(&eps, rn->op_params, sizeof(float));
                                if (ggml_cuda_op_rms_norm_mul_sigmoid(*cuda_ctx, rn->src[0], eps, w, sig->src[0], mulg)) {
                                    i += 3;
                                    continue;
                                }
                            }
                        }
                    }

                    // Fused MoE + gated shared expert add + HC residual combine (11 nodes -> 1 launch on all 40 MoE layers):
                    //   SIGMOID(sgate) -> MUL(shexp, ...) -> ADD(moe, ...) -> RESHAPE -> REPEAT -> SCALE -> SIGMOID -> SCALE -> RESHAPE -> MUL -> ADD(R, ...)
                    if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID &&
                        i + 10 < cgraph->n_nodes &&
                        cgraph->nodes[i + 1]->op  == GGML_OP_MUL &&
                        cgraph->nodes[i + 2]->op  == GGML_OP_ADD &&
                        cgraph->nodes[i + 3]->op  == GGML_OP_RESHAPE &&
                        cgraph->nodes[i + 4]->op  == GGML_OP_REPEAT &&
                        cgraph->nodes[i + 5]->op  == GGML_OP_SCALE &&
                        cgraph->nodes[i + 6]->op  == GGML_OP_UNARY &&
                        cgraph->nodes[i + 7]->op  == GGML_OP_SCALE &&
                        cgraph->nodes[i + 8]->op  == GGML_OP_RESHAPE &&
                        cgraph->nodes[i + 9]->op  == GGML_OP_MUL &&
                        cgraph->nodes[i + 10]->op == GGML_OP_ADD) {
                        static const ggml_op ops11[11] = {
                            GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD,
                            GGML_OP_RESHAPE, GGML_OP_REPEAT,
                            GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_RESHAPE,
                            GGML_OP_MUL, GGML_OP_ADD,
                        };
                        const int out11 = i + 10;
                        if (ggml_can_fuse_subgraph(cgraph, i, 11, ops11, &out11, 1)) {
                            const ggml_tensor * sig_sh = cgraph->nodes[i + 0];
                            const ggml_tensor * mul_sh = cgraph->nodes[i + 1];
                            const ggml_tensor * add_sh = cgraph->nodes[i + 2];
                            const ggml_tensor * y_3d   = cgraph->nodes[i + 3];
                            const ggml_tensor * rep    = cgraph->nodes[i + 4];
                            const ggml_tensor * s1     = cgraph->nodes[i + 5];
                            const ggml_tensor * sig_hc = cgraph->nodes[i + 6];
                            const ggml_tensor * s2     = cgraph->nodes[i + 7];
                            const ggml_tensor * w      = cgraph->nodes[i + 8];
                            const ggml_tensor * mul_hc = cgraph->nodes[i + 9];
                            ggml_tensor       * add_hc = cgraph->nodes[i + 10];
                            const float s1_scale = ggml_get_op_params_f32(s1, 0);
                            const float s1_bias  = ggml_get_op_params_f32(s1, 1);
                            const float s2_scale = ggml_get_op_params_f32(s2, 0);
                            const float s2_bias  = ggml_get_op_params_f32(s2, 1);
                            const bool edges_ok =
                                (mul_sh->src[0] == sig_sh || mul_sh->src[1] == sig_sh) &&
                                (add_sh->src[0] == mul_sh || add_sh->src[1] == mul_sh) &&
                                y_3d->src[0] == add_sh &&
                                rep->src[0]  == y_3d &&
                                ggml_get_unary_op(sig_hc) == GGML_UNARY_OP_SIGMOID &&
                                s1_bias == 0.0f && s2_bias == 0.0f &&
                                sig_hc->src[0] == s1 &&
                                s2->src[0]     == sig_hc &&
                                w->src[0]      == s2 &&
                                ((mul_hc->src[0] == rep && mul_hc->src[1] == w) ||
                                 (mul_hc->src[1] == rep && mul_hc->src[0] == w)) &&
                                (add_hc->src[0] == mul_hc || add_hc->src[1] == mul_hc);
                            if (edges_ok) {
                                const ggml_tensor * shexp = (mul_sh->src[0] == sig_sh) ? mul_sh->src[1] : mul_sh->src[0];
                                const ggml_tensor * moe   = (add_sh->src[0] == mul_sh) ? add_sh->src[1] : add_sh->src[0];
                                const ggml_tensor * R     = (add_hc->src[0] == mul_hc) ? add_hc->src[1] : add_hc->src[0];
                                if (ggml_cuda_op_q4x_moe_shexp_hc_combine(
                                        *cuda_ctx, R, moe, shexp, sig_sh->src[0], s1->src[0], s1_scale, s2_scale, add_hc)) {
                                    i += 10;
                                    continue;
                                }
                            }
                        }
                    }

                    // Fused MoE + gated shared expert add: UNARY(SIGMOID)(sgate) -> MUL(shexp, ...) -> ADD(moe, ...)
                    if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID &&
                        i + 2 < cgraph->n_nodes &&
                        cgraph->nodes[i + 1]->op == GGML_OP_MUL &&
                        cgraph->nodes[i + 2]->op == GGML_OP_ADD) {
                        static const ggml_op ops3[3] = { GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD };
                        const int out3 = i + 2;
                        if (ggml_can_fuse_subgraph(cgraph, i, 3, ops3, &out3, 1)) {
                            const ggml_tensor * sig = cgraph->nodes[i + 0];
                            const ggml_tensor * mul = cgraph->nodes[i + 1];
                            ggml_tensor       * add = cgraph->nodes[i + 2];
                            if ((mul->src[0] == sig || mul->src[1] == sig) &&
                                (add->src[0] == mul || add->src[1] == mul)) {
                                const ggml_tensor * shexp = (mul->src[0] == sig) ? mul->src[1] : mul->src[0];
                                const ggml_tensor * moe   = (add->src[0] == mul) ? add->src[1] : add->src[0];
                                if (ggml_cuda_op_q4x_moe_shexp_add(*cuda_ctx, moe, shexp, sig->src[0], add)) {
                                    i += 2;
                                    continue;
                                }
                            }
                        }
                    }

                    // Fused KDA_STEP + CPY(new_state -> ssm_states_all): write final state directly into cache (eliminates 2.1 MB temp + CPY/layer).
                    if (node->op == GGML_OP_KDA_STEP && i + 1 < cgraph->n_nodes) {
                        const ggml_tensor * s         = node->src[0];
                        const ggml_tensor * q         = node->src[1];
                        const bool          last_only = (ggml_get_op_params_i32(node, 4) & 2) != 0;
                        if (s && q && s->ne[0] == 128 && s->ne[1] == 128 && (q->ne[2] == 1 || last_only)) {
                            int k_cpy = -1;
                            for (int k = i + 1; k < cgraph->n_nodes; ++k) {
                                const ggml_op op_k = cgraph->nodes[k]->op;
                                if (op_k == GGML_OP_VIEW || op_k == GGML_OP_RESHAPE || op_k == GGML_OP_NONE) {
                                    continue;
                                }
                                if (op_k == GGML_OP_CPY) {
                                    k_cpy = k;
                                }
                                break;
                            }
                            if (k_cpy > i) {
                                ggml_tensor       * cand        = cgraph->nodes[k_cpy];
                                const ggml_tensor * src_st      = cand->src[0];
                                const ggml_tensor * base_st     = src_st;
                                size_t              st_offs     = 0;
                                for (int hop = 0; hop < 3 && base_st && base_st != node; ++hop) {
                                    st_offs += base_st->view_offs;
                                    base_st  = base_st->view_src;
                                }
                                const size_t  out_bytes   = (size_t) s->ne[0] * (size_t) s->ne[2] * (size_t) q->ne[2] * (size_t) s->ne[3] * sizeof(float);
                                const int64_t state_elems = s->ne[0] * s->ne[1] * s->ne[2] * s->ne[3];
                                if (base_st == node && st_offs == out_bytes &&
                                    ggml_is_contiguous(src_st) && ggml_nelements(src_st) == state_elems &&
                                    cand->src[1] != nullptr) {
                                    bool safe = true;
                                    for (int j = i + 1; j < cgraph->n_nodes && safe; ++j) {
                                        if (j == k_cpy) {
                                            continue;
                                        }
                                        const ggml_tensor * nj = cgraph->nodes[j];
                                        if (nj->view_src == node && nj->view_offs >= out_bytes && nj != src_st && nj != src_st->view_src) {
                                            safe = false;
                                            break;
                                        }
                                        for (int m = 0; m < GGML_MAX_SRC; ++m) {
                                            if (nj->src[m] == cand || nj->src[m] == src_st) {
                                                safe = false;
                                                break;
                                            }
                                            if (nj->src[m] == node && nj->op != GGML_OP_VIEW && nj->op != GGML_OP_RESHAPE) {
                                                safe = false;
                                                break;
                                            }
                                        }
                                    }
                                    if (safe && ggml_cuda_op_kda_step_fused_cpy(*cuda_ctx, node, cand->src[1])) {
                                        cuda_ctx->invalidate_q8_1_if_overlaps(node);
                                        cuda_ctx->invalidate_q8_1_if_overlaps(cand->src[1]);
                                        i = k_cpy;
                                        continue;
                                    }
                                }
                            }
                        }
                    }

                    // Fused KDA_CONV + CPY(new_conv_state -> conv_states_all): write updated conv state directly into cache.
                    if (node->op == GGML_OP_KDA_CONV && i + 1 < cgraph->n_nodes && ggml_get_op_params_i32(node, 0) == 0) {
                        int k_cpy = -1;
                        for (int k = i + 1; k < cgraph->n_nodes; ++k) {
                            const ggml_op op_k = cgraph->nodes[k]->op;
                            if (op_k == GGML_OP_VIEW || op_k == GGML_OP_RESHAPE || op_k == GGML_OP_NONE) {
                                continue;
                            }
                            if (op_k == GGML_OP_CPY) {
                                k_cpy = k;
                            }
                            break;
                        }
                        if (k_cpy > i) {
                            ggml_tensor       * cand      = cgraph->nodes[k_cpy];
                            const ggml_tensor * src_st    = cand->src[0];
                            const ggml_tensor * base_st   = src_st;
                            size_t              st_offs   = 0;
                            for (int hop = 0; hop < 3 && base_st && base_st != node; ++hop) {
                                st_offs += base_st->view_offs;
                                base_st  = base_st->view_src;
                            }
                            const int64_t n_streams  = (ggml_get_op_params_i32(node, 1) == 1) ? 1 : 3;
                            const int64_t d_inner    = node->src[4]->ne[1];
                            const int64_t n_tok      = node->src[1]->ne[1];
                            const size_t  out_bytes  = (size_t) n_streams * (size_t) d_inner * (size_t) n_tok * sizeof(float);
                            const int64_t state_elems = node->src[0]->ne[0] * node->src[0]->ne[1];
                            if (base_st == node && st_offs == out_bytes &&
                                ggml_is_contiguous(src_st) && ggml_nelements(src_st) == state_elems &&
                                cand->src[1] != nullptr) {
                                bool safe = true;
                                for (int j = i + 1; j < cgraph->n_nodes && safe; ++j) {
                                    if (j == k_cpy) {
                                        continue;
                                    }
                                    const ggml_tensor * nj = cgraph->nodes[j];
                                    if (nj->view_src == node && nj->view_offs >= out_bytes && nj != src_st && nj != src_st->view_src) {
                                        safe = false;
                                        break;
                                    }
                                    for (int m = 0; m < GGML_MAX_SRC; ++m) {
                                        if (nj->src[m] == cand || nj->src[m] == src_st) {
                                            safe = false;
                                            break;
                                        }
                                        if (nj->src[m] == node && nj->op != GGML_OP_VIEW && nj->op != GGML_OP_RESHAPE) {
                                            safe = false;
                                            break;
                                        }
                                    }
                                }
                                if (safe && ggml_cuda_op_kda_conv_fused_cpy(*cuda_ctx, node, cand->src[1])) {
                                    cuda_ctx->invalidate_q8_1_if_overlaps(node);
                                    cuda_ctx->invalidate_q8_1_if_overlaps(cand->src[1]);
                                    i = k_cpy;
                                    continue;
                                }
                            }
                        }
                    }

                    // Fused SCALE -> UNARY(SILU)
                    if (node->op == GGML_OP_SCALE && i + 1 < cgraph->n_nodes &&
                        cgraph->nodes[i + 1]->op == GGML_OP_UNARY &&
                        ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SILU) {
                        static const ggml_op ops2[2] = { GGML_OP_SCALE, GGML_OP_UNARY };
                        const int out2 = i + 1;
                        if (ggml_can_fuse_subgraph(cgraph, i, 2, ops2, &out2, 1)) {
                            const ggml_tensor * sc   = cgraph->nodes[i + 0];
                            ggml_tensor       * silu = cgraph->nodes[i + 1];
                            if (silu->src[0] == sc && ggml_get_op_params_f32(sc, 1) == 0.0f &&
                                ggml_cuda_op_scale_silu(*cuda_ctx, sc->src[0], ggml_get_op_params_f32(sc, 0), silu)) {
                                i += 1;
                                continue;
                            }
                        }
                    }

                    if (node->op == GGML_OP_QTIP_MUL_MAT_ID) {
                        // Helper: check trailing 7-node Super-Expert bypass starting at k and fuse
                        // QTIP (+ optional CSR + optional bias) + SE into a single kernel launch (eliminates se_route,
                        // quantize_q8_1, se MUL_MAT_ID, and se_blend during decode / verify / Single-Forward).
                        auto try_fuse_qtip_with_se = [&](int k, const ggml_tensor * y_low, const ggml_tensor * csr_n,
                                                         const ggml_tensor * bias_w,
                                                         const int * prefix_idxs, const ggml_op * prefix_ops, int n_prefix) -> bool {
                            if (k + 6 >= cgraph->n_nodes) {
                                return false;
                            }
                            if (cgraph->nodes[k + 0]->op != GGML_OP_SUPER_EXPERT_ROUTE ||
                                cgraph->nodes[k + 1]->op != GGML_OP_MUL_MAT_ID ||
                                cgraph->nodes[k + 2]->op != GGML_OP_SUPER_EXPERT_ROUTE ||
                                cgraph->nodes[k + 3]->op != GGML_OP_MUL ||
                                cgraph->nodes[k + 4]->op != GGML_OP_SCALE ||
                                cgraph->nodes[k + 5]->op != GGML_OP_MUL ||
                                cgraph->nodes[k + 6]->op != GGML_OP_ADD) {
                                return false;
                            }
                            int32_t m0 = -1, m1 = -1;
                            memcpy(&m0, cgraph->nodes[k + 0]->op_params, sizeof(m0));
                            memcpy(&m1, cgraph->nodes[k + 2]->op_params, sizeof(m1));
                            if (m0 != 0 || m1 != 1) {
                                return false;
                            }
                            int idxs[20];
                            ggml_op ops[20];
                            for (int p = 0; p < n_prefix; ++p) {
                                idxs[p] = prefix_idxs[p];
                                ops[p]  = prefix_ops[p];
                            }
                            static const ggml_op se_ops[7] = {
                                GGML_OP_SUPER_EXPERT_ROUTE,
                                GGML_OP_MUL_MAT_ID,
                                GGML_OP_SUPER_EXPERT_ROUTE,
                                GGML_OP_MUL,
                                GGML_OP_SCALE,
                                GGML_OP_MUL,
                                GGML_OP_ADD,
                            };
                            for (int p = 0; p < 7; ++p) {
                                idxs[n_prefix + p] = k + p;
                                ops[n_prefix + p]  = se_ops[p];
                            }
                            const int out_se_idx = k + 6;
                            if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_prefix + 7, ops, &out_se_idx, 1)) {
                                return false;
                            }
                            const ggml_tensor * se_slot  = cgraph->nodes[k + 0];
                            const ggml_tensor * y_se     = cgraph->nodes[k + 1];
                            const ggml_tensor * se_mask  = cgraph->nodes[k + 2];
                            const ggml_tensor * m_se     = cgraph->nodes[k + 3];
                            const ggml_tensor * inv_mask = cgraph->nodes[k + 4];
                            const ggml_tensor * m_low    = cgraph->nodes[k + 5];
                            ggml_tensor       * out_se   = cgraph->nodes[k + 6];
                            float sc = 0.0f, sb = 0.0f;
                            memcpy(&sc, (const float *) inv_mask->op_params + 0, sizeof(float));
                            memcpy(&sb, (const float *) inv_mask->op_params + 1, sizeof(float));
                            const bool se_edges_ok =
                                se_slot->src[0]  == node->src[5] &&
                                se_mask->src[0]  == node->src[5] &&
                                se_mask->src[1]  == se_slot->src[1] &&
                                y_se->src[1]     == node->src[4] &&
                                y_se->src[2]     == se_slot &&
                                inv_mask->src[0] == se_mask && sc == -1.0f && sb == 1.0f &&
                                ((m_se->src[0]  == y_se  && m_se->src[1]  == se_mask)  || (m_se->src[1]  == y_se  && m_se->src[0]  == se_mask)) &&
                                ((m_low->src[0] == y_low && m_low->src[1] == inv_mask) || (m_low->src[1] == y_low && m_low->src[0] == inv_mask)) &&
                                ((out_se->src[0] == m_se && out_se->src[1] == m_low)   || (out_se->src[1] == m_se && out_se->src[0] == m_low));
                            if (!se_edges_ok) {
                                return false;
                            }
                            return ggml_cuda_op_qtip_mul_mat_id_fused(
                                *cuda_ctx, node, csr_n, bias_w, out_se, se_slot->src[1], y_se->src[0]);
                        };

                        // Helper to parse a 14-node Pattern 1-SE-a block (QTIP + CSR + bias + SE bypass) starting at `b`.
                        struct qtip_se_a_block {
                            const ggml_tensor * qtip    = nullptr;
                            const ggml_tensor * csr     = nullptr;
                            const ggml_tensor * bias    = nullptr;
                            const ggml_tensor * se_ids  = nullptr;
                            const ggml_tensor * se_w    = nullptr;
                            ggml_tensor       * out     = nullptr;
                        };
                        auto match_qtip_se_a = [&](int b, qtip_se_a_block & blk) -> bool {
                            if (b + 13 >= cgraph->n_nodes) {
                                return false;
                            }
                            static const ggml_op exp_ops[14] = {
                                GGML_OP_QTIP_MUL_MAT_ID, GGML_OP_SPARSE_CSR_MUL_MAT_ID, GGML_OP_ADD,
                                GGML_OP_RESHAPE, GGML_OP_GET_ROWS, GGML_OP_RESHAPE, GGML_OP_ADD,
                                GGML_OP_SUPER_EXPERT_ROUTE, GGML_OP_MUL_MAT_ID, GGML_OP_SUPER_EXPERT_ROUTE,
                                GGML_OP_MUL, GGML_OP_SCALE, GGML_OP_MUL, GGML_OP_ADD,
                            };
                            for (int p = 0; p < 14; ++p) {
                                if (cgraph->nodes[b + p]->op != exp_ops[p]) {
                                    return false;
                                }
                            }
                            const ggml_tensor * qtip     = cgraph->nodes[b + 0];
                            const ggml_tensor * csr      = cgraph->nodes[b + 1];
                            const ggml_tensor * add1     = cgraph->nodes[b + 2];
                            const ggml_tensor * ids_flat = cgraph->nodes[b + 3];
                            const ggml_tensor * bias_sel = cgraph->nodes[b + 4];
                            const ggml_tensor * bias_3d  = cgraph->nodes[b + 5];
                            const ggml_tensor * add2     = cgraph->nodes[b + 6];
                            const ggml_tensor * se_slot  = cgraph->nodes[b + 7];
                            const ggml_tensor * y_se     = cgraph->nodes[b + 8];
                            const ggml_tensor * se_mask  = cgraph->nodes[b + 9];
                            const ggml_tensor * m_se     = cgraph->nodes[b + 10];
                            const ggml_tensor * inv_mask = cgraph->nodes[b + 11];
                            const ggml_tensor * m_low    = cgraph->nodes[b + 12];
                            ggml_tensor       * out_se   = cgraph->nodes[b + 13];
                            int32_t m0 = -1, m1 = -1;
                            memcpy(&m0, se_slot->op_params, sizeof(m0));
                            memcpy(&m1, se_mask->op_params, sizeof(m1));
                            float sc = 0.0f, sb = 0.0f;
                            memcpy(&sc, (const float *) inv_mask->op_params + 0, sizeof(float));
                            memcpy(&sb, (const float *) inv_mask->op_params + 1, sizeof(float));
                            const bool ok =
                                m0 == 0 && m1 == 1 && sc == -1.0f && sb == 1.0f &&
                                ((add1->src[0] == qtip && add1->src[1] == csr) ||
                                 (add1->src[1] == qtip && add1->src[0] == csr)) &&
                                ids_flat->src[0] == qtip->src[5] &&
                                bias_sel->src[1] == ids_flat &&
                                bias_3d->src[0]  == bias_sel &&
                                ((add2->src[0] == add1 && add2->src[1] == bias_3d) ||
                                 (add2->src[1] == add1 && add2->src[0] == bias_3d)) &&
                                se_slot->src[0]  == qtip->src[5] &&
                                se_mask->src[0]  == qtip->src[5] &&
                                se_mask->src[1]  == se_slot->src[1] &&
                                y_se->src[1]     == qtip->src[4] &&
                                y_se->src[2]     == se_slot &&
                                inv_mask->src[0] == se_mask &&
                                ((m_se->src[0]  == y_se && m_se->src[1]  == se_mask)  || (m_se->src[1]  == y_se && m_se->src[0]  == se_mask)) &&
                                ((m_low->src[0] == add2 && m_low->src[1] == inv_mask) || (m_low->src[1] == add2 && m_low->src[0] == inv_mask)) &&
                                ((out_se->src[0] == m_se && out_se->src[1] == m_low)  || (out_se->src[1] == m_se && out_se->src[0] == m_low));
                            if (!ok) {
                                return false;
                            }
                            blk.qtip   = qtip;
                            blk.csr    = csr;
                            blk.bias   = bias_sel->src[0];
                            blk.se_ids = se_slot->src[1];
                            blk.se_w   = y_se->src[0];
                            blk.out    = out_se;
                            return true;
                        };

                        // Generalized block parser: QTIP [+ CSR] [+ bias (contiguous/strided)] [+ ADD ext (e.g. Tucker)] [+ SE bypass].
                        struct qtip_gen_block {
                            const ggml_tensor * base    = nullptr;
                            const ggml_tensor * csr     = nullptr;
                            const ggml_tensor * bias    = nullptr;
                            const ggml_tensor * add_ext = nullptr;
                            const ggml_tensor * se_ids  = nullptr;
                            const ggml_tensor * se_w    = nullptr;
                            ggml_tensor       * out     = nullptr;
                            int                 next_i  = 0;
                            int                 n_idxs  = 0;
                            int                 idxs[18];
                            ggml_op             ops[18];
                        };
                        auto parse_qtip_block = [&](int b, qtip_gen_block & blk) -> bool {
                            if (b >= cgraph->n_nodes || cgraph->nodes[b]->op != GGML_OP_QTIP_MUL_MAT_ID) {
                                return false;
                            }
                            blk = qtip_gen_block{};
                            ggml_tensor * y_cur = cgraph->nodes[b];
                            const ggml_tensor * qtip = y_cur;
                            blk.base = qtip;
                            blk.idxs[blk.n_idxs] = b;
                            blk.ops [blk.n_idxs] = GGML_OP_QTIP_MUL_MAT_ID;
                            ++blk.n_idxs;
                            int p = b + 1;

                            // Optional CSR + ADD
                            if (p + 1 < cgraph->n_nodes &&
                                cgraph->nodes[p]->op == GGML_OP_SPARSE_CSR_MUL_MAT_ID &&
                                cgraph->nodes[p + 1]->op == GGML_OP_ADD) {
                                const ggml_tensor * csr = cgraph->nodes[p];
                                ggml_tensor       * add = cgraph->nodes[p + 1];
                                if ((add->src[0] == y_cur && add->src[1] == csr) ||
                                    (add->src[1] == y_cur && add->src[0] == csr)) {
                                    blk.csr = csr;
                                    blk.idxs[blk.n_idxs] = p;     blk.ops[blk.n_idxs] = GGML_OP_SPARSE_CSR_MUL_MAT_ID; ++blk.n_idxs;
                                    blk.idxs[blk.n_idxs] = p + 1; blk.ops[blk.n_idxs] = GGML_OP_ADD;                   ++blk.n_idxs;
                                    y_cur = add;
                                    p += 2;
                                }
                            }
                            // Optional bias (contiguous ids: RESHAPE + GET_ROWS + RESHAPE + ADD)
                            if (p + 3 < cgraph->n_nodes &&
                                cgraph->nodes[p]->op     == GGML_OP_RESHAPE &&
                                cgraph->nodes[p + 1]->op == GGML_OP_GET_ROWS &&
                                cgraph->nodes[p + 2]->op == GGML_OP_RESHAPE &&
                                cgraph->nodes[p + 3]->op == GGML_OP_ADD) {
                                const ggml_tensor * ids_flat = cgraph->nodes[p];
                                const ggml_tensor * bias_sel = cgraph->nodes[p + 1];
                                const ggml_tensor * bias_3d  = cgraph->nodes[p + 2];
                                ggml_tensor       * add      = cgraph->nodes[p + 3];
                                if (ids_flat->src[0] == qtip->src[5] &&
                                    bias_sel->src[1] == ids_flat &&
                                    bias_3d->src[0]  == bias_sel &&
                                    ((add->src[0] == y_cur && add->src[1] == bias_3d) ||
                                     (add->src[1] == y_cur && add->src[0] == bias_3d))) {
                                    blk.bias = bias_sel->src[0];
                                    blk.idxs[blk.n_idxs] = p + 1; blk.ops[blk.n_idxs] = GGML_OP_GET_ROWS; ++blk.n_idxs;
                                    blk.idxs[blk.n_idxs] = p + 2; blk.ops[blk.n_idxs] = GGML_OP_RESHAPE;  ++blk.n_idxs;
                                    blk.idxs[blk.n_idxs] = p + 3; blk.ops[blk.n_idxs] = GGML_OP_ADD;      ++blk.n_idxs;
                                    y_cur = add;
                                    p += 4;
                                }
                            } else if (p + 4 < cgraph->n_nodes &&
                                       cgraph->nodes[p]->op     == GGML_OP_CONT &&
                                       cgraph->nodes[p + 1]->op == GGML_OP_RESHAPE &&
                                       cgraph->nodes[p + 2]->op == GGML_OP_GET_ROWS &&
                                       cgraph->nodes[p + 3]->op == GGML_OP_RESHAPE &&
                                       cgraph->nodes[p + 4]->op == GGML_OP_ADD) {
                                const ggml_tensor * ids_c    = cgraph->nodes[p];
                                const ggml_tensor * ids_flat = cgraph->nodes[p + 1];
                                const ggml_tensor * bias_sel = cgraph->nodes[p + 2];
                                const ggml_tensor * bias_3d  = cgraph->nodes[p + 3];
                                ggml_tensor       * add      = cgraph->nodes[p + 4];
                                if (ids_c->src[0]    == qtip->src[5] &&
                                    ids_flat->src[0] == ids_c &&
                                    bias_sel->src[1] == ids_flat &&
                                    bias_3d->src[0]  == bias_sel &&
                                    ((add->src[0] == y_cur && add->src[1] == bias_3d) ||
                                     (add->src[1] == y_cur && add->src[0] == bias_3d))) {
                                    blk.bias = bias_sel->src[0];
                                    blk.idxs[blk.n_idxs] = p + 0; blk.ops[blk.n_idxs] = GGML_OP_CONT;     ++blk.n_idxs;
                                    blk.idxs[blk.n_idxs] = p + 1; blk.ops[blk.n_idxs] = GGML_OP_RESHAPE;  ++blk.n_idxs;
                                    blk.idxs[blk.n_idxs] = p + 2; blk.ops[blk.n_idxs] = GGML_OP_GET_ROWS; ++blk.n_idxs;
                                    blk.idxs[blk.n_idxs] = p + 3; blk.ops[blk.n_idxs] = GGML_OP_RESHAPE;  ++blk.n_idxs;
                                    blk.idxs[blk.n_idxs] = p + 4; blk.ops[blk.n_idxs] = GGML_OP_ADD;      ++blk.n_idxs;
                                    y_cur = add;
                                    p += 5;
                                }
                            }
                            // Optional external pre-SE residual ADD (e.g. 3D/4D Tucker overlay)
                            if (p < cgraph->n_nodes && cgraph->nodes[p]->op == GGML_OP_ADD) {
                                ggml_tensor * add = cgraph->nodes[p];
                                const ggml_tensor * ext = (add->src[0] == y_cur) ? add->src[1]
                                                        : (add->src[1] == y_cur) ? add->src[0] : nullptr;
                                bool ext_internal = false;
                                if (ext != nullptr) {
                                    for (int q = 0; q < blk.n_idxs; ++q) {
                                        if (cgraph->nodes[blk.idxs[q]] == ext) {
                                            ext_internal = true;
                                            break;
                                        }
                                    }
                                }
                                if (ext != nullptr && ext != y_cur && !ext_internal &&
                                    ext->type == GGML_TYPE_F32 && ggml_is_contiguous(ext) &&
                                    ext->ne[0] == y_cur->ne[0] && ext->ne[1] == y_cur->ne[1] &&
                                    ext->ne[2] == y_cur->ne[2] && ext->ne[3] == 1) {
                                    blk.add_ext = ext;
                                    blk.idxs[blk.n_idxs] = p; blk.ops[blk.n_idxs] = GGML_OP_ADD; ++blk.n_idxs;
                                    y_cur = add;
                                    p += 1;
                                }
                            }
                            // Optional SE bypass (7 nodes)
                            if (p + 6 < cgraph->n_nodes &&
                                cgraph->nodes[p + 0]->op == GGML_OP_SUPER_EXPERT_ROUTE &&
                                cgraph->nodes[p + 1]->op == GGML_OP_MUL_MAT_ID &&
                                cgraph->nodes[p + 2]->op == GGML_OP_SUPER_EXPERT_ROUTE &&
                                cgraph->nodes[p + 3]->op == GGML_OP_MUL &&
                                cgraph->nodes[p + 4]->op == GGML_OP_SCALE &&
                                cgraph->nodes[p + 5]->op == GGML_OP_MUL &&
                                cgraph->nodes[p + 6]->op == GGML_OP_ADD) {
                                const ggml_tensor * se_slot  = cgraph->nodes[p + 0];
                                const ggml_tensor * y_se     = cgraph->nodes[p + 1];
                                const ggml_tensor * se_mask  = cgraph->nodes[p + 2];
                                const ggml_tensor * m_se     = cgraph->nodes[p + 3];
                                const ggml_tensor * inv_mask = cgraph->nodes[p + 4];
                                const ggml_tensor * m_low    = cgraph->nodes[p + 5];
                                ggml_tensor       * out_se   = cgraph->nodes[p + 6];
                                int32_t m0 = -1, m1 = -1;
                                memcpy(&m0, se_slot->op_params, sizeof(m0));
                                memcpy(&m1, se_mask->op_params, sizeof(m1));
                                float sc = 0.0f, sb = 0.0f;
                                memcpy(&sc, (const float *) inv_mask->op_params + 0, sizeof(float));
                                memcpy(&sb, (const float *) inv_mask->op_params + 1, sizeof(float));
                                if (m0 == 0 && m1 == 1 && sc == -1.0f && sb == 1.0f &&
                                    se_slot->src[0]  == qtip->src[5] &&
                                    se_mask->src[0]  == qtip->src[5] &&
                                    se_mask->src[1]  == se_slot->src[1] &&
                                    y_se->src[1]     == qtip->src[4] &&
                                    y_se->src[2]     == se_slot &&
                                    inv_mask->src[0] == se_mask &&
                                    ((m_se->src[0]  == y_se  && m_se->src[1]  == se_mask)  || (m_se->src[1]  == y_se  && m_se->src[0]  == se_mask)) &&
                                    ((m_low->src[0] == y_cur && m_low->src[1] == inv_mask) || (m_low->src[1] == y_cur && m_low->src[0] == inv_mask)) &&
                                    ((out_se->src[0] == m_se && out_se->src[1] == m_low)   || (out_se->src[1] == m_se && out_se->src[0] == m_low))) {
                                    blk.se_ids = se_slot->src[1];
                                    blk.se_w   = y_se->src[0];
                                    for (int q = 0; q < 7; ++q) {
                                        blk.idxs[blk.n_idxs] = p + q;
                                        blk.ops [blk.n_idxs] = cgraph->nodes[p + q]->op;
                                        ++blk.n_idxs;
                                    }
                                    y_cur = out_se;
                                    p += 7;
                                }
                            }
                            blk.out    = y_cur;
                            blk.next_i = p;
                            return true;
                        };

                        // Generalized Pattern GateUpSwiGLU: QTIP[+CSR][+bias][+SE](up/gate) + QTIP[+CSR][+bias][+SE](gate/up) + SWIGLU_SPLIT -> 1 kernel
                        {
                            qtip_gen_block b0, b1;
                            if (parse_qtip_block(i, b0) &&
                                parse_qtip_block(b0.next_i, b1) &&
                                b1.next_i < cgraph->n_nodes &&
                                cgraph->nodes[b1.next_i]->op == GGML_OP_GLU) {
                                ggml_tensor * glu = cgraph->nodes[b1.next_i];
                                if (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU &&
                                    glu->src[1] != nullptr &&
                                    ggml_get_op_params_i32(glu, 1) == 0) {
                                    const bool b0_is_up   = (glu->src[0] == b1.out && glu->src[1] == b0.out);
                                    const bool b0_is_gate = (glu->src[0] == b0.out && glu->src[1] == b1.out);
                                    if (b0_is_up || b0_is_gate) {
                                        int     idxs[38];
                                        ggml_op ops[38];
                                        int     n_all = 0;
                                        for (int p = 0; p < b0.n_idxs; ++p) { idxs[n_all] = b0.idxs[p]; ops[n_all] = b0.ops[p]; ++n_all; }
                                        for (int p = 0; p < b1.n_idxs; ++p) { idxs[n_all] = b1.idxs[p]; ops[n_all] = b1.ops[p]; ++n_all; }
                                        idxs[n_all] = b1.next_i;
                                        ops [n_all] = GGML_OP_GLU;
                                        ++n_all;
                                        const int out_idx = b1.next_i;
                                        if (ggml_can_fuse_subgraph_ext(cgraph, idxs, n_all, ops, &out_idx, 1)) {
                                            const qtip_gen_block & up_b = b0_is_up ? b0 : b1;
                                            const qtip_gen_block & gt_b = b0_is_up ? b1 : b0;
                                            if (ggml_cuda_op_qtip_mul_mat_id_gate_up_swiglu(
                                                    *cuda_ctx,
                                                    up_b.base, up_b.csr, up_b.bias, up_b.se_ids, up_b.se_w,
                                                    gt_b.base, gt_b.csr, gt_b.bias, gt_b.se_ids, gt_b.se_w,
                                                    glu, up_b.add_ext, gt_b.add_ext)) {
                                                i = b1.next_i;
                                                continue;
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // Pattern 1-SE-DownWRes: QTIP-SE-a(down, n_used=1) + MUL(weights) + RESHAPE + 5-op affine_res_blend (21 nodes -> 1 kernel)
                        if (i + 20 < cgraph->n_nodes &&
                            cgraph->nodes[i + 14]->op == GGML_OP_MUL &&
                            cgraph->nodes[i + 15]->op == GGML_OP_RESHAPE &&
                            cgraph->nodes[i + 16]->op == GGML_OP_ADD &&
                            cgraph->nodes[i + 17]->op == GGML_OP_MUL &&
                            cgraph->nodes[i + 18]->op == GGML_OP_ADD &&
                            cgraph->nodes[i + 19]->op == GGML_OP_MUL &&
                            cgraph->nodes[i + 20]->op == GGML_OP_ADD) {
                            qtip_se_a_block bd;
                            if (match_qtip_se_a(i, bd) && bd.qtip->ne[1] == 1) {
                                const ggml_tensor * mul_w   = cgraph->nodes[i + 14];
                                const ggml_tensor * moe_out = cgraph->nodes[i + 15];
                                const ggml_tensor * a1      = cgraph->nodes[i + 16];
                                const ggml_tensor * m1      = cgraph->nodes[i + 17];
                                const ggml_tensor * a2      = cgraph->nodes[i + 18];
                                const ggml_tensor * m2      = cgraph->nodes[i + 19];
                                ggml_tensor       * out     = cgraph->nodes[i + 20];
                                const ggml_tensor * weights = (mul_w->src[0] == bd.out) ? mul_w->src[1]
                                                            : (mul_w->src[1] == bd.out ? mul_w->src[0] : nullptr);
                                const bool out_ok =
                                    weights != nullptr &&
                                    moe_out->src[0] == mul_w &&
                                    out->type == GGML_TYPE_F32 && ggml_is_contiguous(out) &&
                                    out->ne[2] == 1 && out->ne[3] == 1 &&
                                    ((out->src[0] == m1 && out->src[1] == m2) ||
                                     (out->src[1] == m1 && out->src[0] == m2));
                                if (out_ok) {
                                    auto is_vec_param = [&](const ggml_tensor * t) {
                                        return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
                                               (t->ne[0] == out->ne[0] || t->ne[0] == 1) &&
                                               t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1;
                                    };
                                    auto is_main_act = [&](const ggml_tensor * t) {
                                        return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
                                               ggml_are_same_shape(t, out);
                                    };
                                    const ggml_tensor * hb = (a1->src[0] == moe_out) ? a1->src[1]
                                                           : (a1->src[1] == moe_out ? a1->src[0] : nullptr);
                                    const ggml_tensor * hs = (m1->src[0] == a1) ? m1->src[1]
                                                           : (m1->src[1] == a1 ? m1->src[0] : nullptr);
                                    const ggml_tensor * r  = is_main_act(a2->src[0]) ? a2->src[0]
                                                           : (is_main_act(a2->src[1]) ? a2->src[1] : nullptr);
                                    const ggml_tensor * rb = (r == a2->src[0]) ? a2->src[1] : a2->src[0];
                                    const ggml_tensor * rs = (m2->src[0] == a2) ? m2->src[1]
                                                           : (m2->src[1] == a2 ? m2->src[0] : nullptr);
                                    if (hb && r && is_vec_param(hb) && is_vec_param(hs) && is_vec_param(rb) && is_vec_param(rs)) {
                                        int     idxs[20];
                                        ggml_op ops[20];
                                        static const int rel_skip[13] = { 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13 };
                                        for (int p = 0; p < 13; ++p) {
                                            idxs[p] = i + rel_skip[p];
                                            ops[p]  = cgraph->nodes[idxs[p]]->op;
                                        }
                                        for (int p = 0; p < 7; ++p) {
                                            idxs[13 + p] = i + 14 + p;
                                            ops[13 + p]  = cgraph->nodes[idxs[13 + p]]->op;
                                        }
                                        const int out_idx = i + 20;
                                        if (ggml_can_fuse_subgraph_ext(cgraph, idxs, 20, ops, &out_idx, 1)) {
                                            if (ggml_cuda_op_qtip_mul_mat_id_down_w_res(
                                                    *cuda_ctx,
                                                    bd.qtip, bd.csr, bd.bias, bd.se_ids, bd.se_w,
                                                    weights, hb, hs, r, rb, rs, out)) {
                                                i += 20;
                                                continue;
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // Pattern 1-SE-a: QTIP + CSR + ADD + RESHAPE(ids) + GET_ROWS(bias) + RESHAPE + ADD + SE bypass (contiguous ids)
                        if (i + 13 < cgraph->n_nodes &&
                            cgraph->nodes[i + 1]->op == GGML_OP_SPARSE_CSR_MUL_MAT_ID &&
                            cgraph->nodes[i + 2]->op == GGML_OP_ADD &&
                            cgraph->nodes[i + 3]->op == GGML_OP_RESHAPE &&
                            cgraph->nodes[i + 4]->op == GGML_OP_GET_ROWS &&
                            cgraph->nodes[i + 5]->op == GGML_OP_RESHAPE &&
                            cgraph->nodes[i + 6]->op == GGML_OP_ADD) {
                            const ggml_tensor * csr      = cgraph->nodes[i + 1];
                            const ggml_tensor * add1     = cgraph->nodes[i + 2];
                            const ggml_tensor * ids_flat = cgraph->nodes[i + 3];
                            const ggml_tensor * bias_sel = cgraph->nodes[i + 4];
                            const ggml_tensor * bias_3d  = cgraph->nodes[i + 5];
                            const ggml_tensor * add2     = cgraph->nodes[i + 6];
                            const bool p_ok =
                                ((add1->src[0] == node && add1->src[1] == csr) ||
                                 (add1->src[1] == node && add1->src[0] == csr)) &&
                                ids_flat->src[0] == node->src[5] &&
                                bias_sel->src[1] == ids_flat &&
                                bias_3d->src[0]  == bias_sel &&
                                ((add2->src[0] == add1 && add2->src[1] == bias_3d) ||
                                 (add2->src[1] == add1 && add2->src[0] == bias_3d));
                            if (p_ok) {
                                const int idxs6[6] = { i + 0, i + 1, i + 2, i + 4, i + 5, i + 6 };
                                static const ggml_op ops6[6] = {
                                    GGML_OP_QTIP_MUL_MAT_ID, GGML_OP_SPARSE_CSR_MUL_MAT_ID, GGML_OP_ADD,
                                    GGML_OP_GET_ROWS, GGML_OP_RESHAPE, GGML_OP_ADD,
                                };
                                if (try_fuse_qtip_with_se(i + 7, add2, csr, bias_sel->src[0], idxs6, ops6, 6)) {
                                    i += 13;
                                    continue;
                                }
                            }
                        }
                        // Pattern 1-SE-a-strided: QTIP + CSR + ADD + CONT(ids) + RESHAPE(ids_c) + GET_ROWS(bias) + RESHAPE + ADD + SE bypass
                        if (i + 14 < cgraph->n_nodes &&
                            cgraph->nodes[i + 1]->op == GGML_OP_SPARSE_CSR_MUL_MAT_ID &&
                            cgraph->nodes[i + 2]->op == GGML_OP_ADD &&
                            cgraph->nodes[i + 3]->op == GGML_OP_CONT &&
                            cgraph->nodes[i + 4]->op == GGML_OP_RESHAPE &&
                            cgraph->nodes[i + 5]->op == GGML_OP_GET_ROWS &&
                            cgraph->nodes[i + 6]->op == GGML_OP_RESHAPE &&
                            cgraph->nodes[i + 7]->op == GGML_OP_ADD) {
                            const ggml_tensor * csr      = cgraph->nodes[i + 1];
                            const ggml_tensor * add1     = cgraph->nodes[i + 2];
                            const ggml_tensor * ids_c    = cgraph->nodes[i + 3];
                            const ggml_tensor * ids_flat = cgraph->nodes[i + 4];
                            const ggml_tensor * bias_sel = cgraph->nodes[i + 5];
                            const ggml_tensor * bias_3d  = cgraph->nodes[i + 6];
                            const ggml_tensor * add2     = cgraph->nodes[i + 7];
                            const bool p_ok =
                                ((add1->src[0] == node && add1->src[1] == csr) ||
                                 (add1->src[1] == node && add1->src[0] == csr)) &&
                                ids_c->src[0]    == node->src[5] &&
                                ids_flat->src[0] == ids_c &&
                                bias_sel->src[1] == ids_flat &&
                                bias_3d->src[0]  == bias_sel &&
                                ((add2->src[0] == add1 && add2->src[1] == bias_3d) ||
                                 (add2->src[1] == add1 && add2->src[0] == bias_3d));
                            if (p_ok) {
                                const int idxs8[8] = { i + 0, i + 1, i + 2, i + 3, i + 4, i + 5, i + 6, i + 7 };
                                static const ggml_op ops8[8] = {
                                    GGML_OP_QTIP_MUL_MAT_ID, GGML_OP_SPARSE_CSR_MUL_MAT_ID, GGML_OP_ADD,
                                    GGML_OP_CONT, GGML_OP_RESHAPE, GGML_OP_GET_ROWS, GGML_OP_RESHAPE, GGML_OP_ADD,
                                };
                                if (try_fuse_qtip_with_se(i + 8, add2, csr, bias_sel->src[0], idxs8, ops8, 8)) {
                                    i += 14;
                                    continue;
                                }
                            }
                        }
                        // Pattern 1-SE-b: QTIP + CSR + ADD + SE bypass (no bias)
                        if (i + 9 < cgraph->n_nodes &&
                            cgraph->nodes[i + 1]->op == GGML_OP_SPARSE_CSR_MUL_MAT_ID &&
                            cgraph->nodes[i + 2]->op == GGML_OP_ADD &&
                            cgraph->nodes[i + 3]->op == GGML_OP_SUPER_EXPERT_ROUTE) {
                            const ggml_tensor * csr  = cgraph->nodes[i + 1];
                            const ggml_tensor * add1 = cgraph->nodes[i + 2];
                            const bool p_ok =
                                ((add1->src[0] == node && add1->src[1] == csr) ||
                                 (add1->src[1] == node && add1->src[0] == csr));
                            if (p_ok) {
                                const int idxs3[3] = { i + 0, i + 1, i + 2 };
                                static const ggml_op ops3[3] = {
                                    GGML_OP_QTIP_MUL_MAT_ID, GGML_OP_SPARSE_CSR_MUL_MAT_ID, GGML_OP_ADD,
                                };
                                if (try_fuse_qtip_with_se(i + 3, add1, csr, nullptr, idxs3, ops3, 3)) {
                                    i += 9;
                                    continue;
                                }
                            }
                        }
                        // Pattern 1-SE-c: QTIP + RESHAPE(ids) + GET_ROWS(bias) + RESHAPE + ADD + SE bypass (contiguous ids)
                        if (i + 11 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_RESHAPE &&
                            cgraph->nodes[i + 2]->op == GGML_OP_GET_ROWS &&
                            cgraph->nodes[i + 3]->op == GGML_OP_RESHAPE &&
                            cgraph->nodes[i + 4]->op == GGML_OP_ADD) {
                            const ggml_tensor * ids_flat = cgraph->nodes[i + 1];
                            const ggml_tensor * bias_sel = cgraph->nodes[i + 2];
                            const ggml_tensor * bias_3d  = cgraph->nodes[i + 3];
                            const ggml_tensor * add1     = cgraph->nodes[i + 4];
                            const bool p_ok =
                                ids_flat->src[0] == node->src[5] &&
                                bias_sel->src[1] == ids_flat &&
                                bias_3d->src[0]  == bias_sel &&
                                ((add1->src[0] == node && add1->src[1] == bias_3d) ||
                                 (add1->src[1] == node && add1->src[0] == bias_3d));
                            if (p_ok) {
                                const int idxs4[4] = { i + 0, i + 2, i + 3, i + 4 };
                                static const ggml_op ops4[4] = {
                                    GGML_OP_QTIP_MUL_MAT_ID, GGML_OP_GET_ROWS, GGML_OP_RESHAPE, GGML_OP_ADD,
                                };
                                if (try_fuse_qtip_with_se(i + 5, add1, nullptr, bias_sel->src[0], idxs4, ops4, 4)) {
                                    i += 11;
                                    continue;
                                }
                            }
                        }
                        // Pattern 1-SE-d: QTIP + CONT(ids) + RESHAPE(ids_c) + GET_ROWS(bias) + RESHAPE + ADD + SE bypass (strided ids)
                        if (i + 12 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_CONT &&
                            cgraph->nodes[i + 2]->op == GGML_OP_RESHAPE &&
                            cgraph->nodes[i + 3]->op == GGML_OP_GET_ROWS &&
                            cgraph->nodes[i + 4]->op == GGML_OP_RESHAPE &&
                            cgraph->nodes[i + 5]->op == GGML_OP_ADD) {
                            const ggml_tensor * ids_c    = cgraph->nodes[i + 1];
                            const ggml_tensor * ids_flat = cgraph->nodes[i + 2];
                            const ggml_tensor * bias_sel = cgraph->nodes[i + 3];
                            const ggml_tensor * bias_3d  = cgraph->nodes[i + 4];
                            const ggml_tensor * add1     = cgraph->nodes[i + 5];
                            const bool p_ok =
                                ids_c->src[0]    == node->src[5] &&
                                ids_flat->src[0] == ids_c &&
                                bias_sel->src[1] == ids_flat &&
                                bias_3d->src[0]  == bias_sel &&
                                ((add1->src[0] == node && add1->src[1] == bias_3d) ||
                                 (add1->src[1] == node && add1->src[0] == bias_3d));
                            if (p_ok) {
                                const int idxs6[6] = { i + 0, i + 1, i + 2, i + 3, i + 4, i + 5 };
                                static const ggml_op ops6[6] = {
                                    GGML_OP_QTIP_MUL_MAT_ID, GGML_OP_CONT, GGML_OP_RESHAPE, GGML_OP_GET_ROWS, GGML_OP_RESHAPE, GGML_OP_ADD,
                                };
                                if (try_fuse_qtip_with_se(i + 6, add1, nullptr, bias_sel->src[0], idxs6, ops6, 6)) {
                                    i += 12;
                                    continue;
                                }
                            }
                        }
                        // Pattern 1-SE-plain: QTIP + SE bypass (no bias)
                        if (i + 7 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_SUPER_EXPERT_ROUTE) {
                            const int idxs1[1] = { i + 0 };
                            static const ggml_op ops1[1] = { GGML_OP_QTIP_MUL_MAT_ID };
                            if (try_fuse_qtip_with_se(i + 1, node, nullptr, nullptr, idxs1, ops1, 1)) {
                                i += 7;
                                continue;
                            }
                        }

                        // Pattern 1a: QTIP_MUL_MAT_ID + SPARSE_CSR_MUL_MAT_ID + ADD + RESHAPE(ids) + GET_ROWS(bias) + RESHAPE + ADD
                        // Exclude no-op RESHAPE(ids) at i+3 from ggml_can_fuse_subgraph_ext because its view_src (ids) lies outside.
                        if (i + 6 < cgraph->n_nodes && cgraph->nodes[i + 3]->op == GGML_OP_RESHAPE) {
                            const int idxs6[6] = { i + 0, i + 1, i + 2, i + 4, i + 5, i + 6 };
                            static const ggml_op ops6[6] = {
                                GGML_OP_QTIP_MUL_MAT_ID,
                                GGML_OP_SPARSE_CSR_MUL_MAT_ID,
                                GGML_OP_ADD,
                                GGML_OP_GET_ROWS,
                                GGML_OP_RESHAPE,
                                GGML_OP_ADD,
                            };
                            const int out6 = i + 6;
                            if (ggml_can_fuse_subgraph_ext(cgraph, idxs6, 6, ops6, &out6, 1)) {
                                const ggml_tensor * qtip     = cgraph->nodes[i + 0];
                                const ggml_tensor * csr      = cgraph->nodes[i + 1];
                                const ggml_tensor * add1     = cgraph->nodes[i + 2];
                                const ggml_tensor * ids_flat = cgraph->nodes[i + 3];
                                const ggml_tensor * bias_sel = cgraph->nodes[i + 4];
                                const ggml_tensor * bias_3d  = cgraph->nodes[i + 5];
                                ggml_tensor       * add2     = cgraph->nodes[i + 6];
                                const bool edges_ok =
                                    ((add1->src[0] == qtip && add1->src[1] == csr) ||
                                     (add1->src[1] == qtip && add1->src[0] == csr)) &&
                                    ids_flat->src[0] == qtip->src[5] &&
                                    bias_sel->src[1] == ids_flat &&
                                    bias_3d->src[0]  == bias_sel &&
                                    ((add2->src[0] == add1 && add2->src[1] == bias_3d) ||
                                     (add2->src[1] == add1 && add2->src[0] == bias_3d));
                                if (edges_ok && ggml_cuda_op_qtip_mul_mat_id_fused(*cuda_ctx, qtip, csr, bias_sel->src[0], add2)) {
                                    i += 6;
                                    continue;
                                }
                            }
                        }
                        // Pattern 1b: QTIP_MUL_MAT_ID + SPARSE_CSR_MUL_MAT_ID + ADD
                        if (i + 2 < cgraph->n_nodes) {
                            static const ggml_op ops3[3] = {
                                GGML_OP_QTIP_MUL_MAT_ID,
                                GGML_OP_SPARSE_CSR_MUL_MAT_ID,
                                GGML_OP_ADD,
                            };
                            const int out3 = i + 2;
                            if (ggml_can_fuse_subgraph(cgraph, i, 3, ops3, &out3, 1)) {
                                const ggml_tensor * qtip = cgraph->nodes[i + 0];
                                const ggml_tensor * csr  = cgraph->nodes[i + 1];
                                ggml_tensor       * add1 = cgraph->nodes[i + 2];
                                const bool edges_ok =
                                    ((add1->src[0] == qtip && add1->src[1] == csr) ||
                                     (add1->src[1] == qtip && add1->src[0] == csr));
                                if (edges_ok && ggml_cuda_op_qtip_mul_mat_id_fused(*cuda_ctx, qtip, csr, nullptr, add1)) {
                                    i += 2;
                                    continue;
                                }
                            }
                        }
                        // Pattern 1c: QTIP_MUL_MAT_ID + RESHAPE(ids) + GET_ROWS(bias) + RESHAPE + ADD (contiguous ids, e.g. bs=1)
                        if (i + 4 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_RESHAPE) {
                            const int idxs4[4] = { i + 0, i + 2, i + 3, i + 4 };
                            static const ggml_op ops4[4] = {
                                GGML_OP_QTIP_MUL_MAT_ID,
                                GGML_OP_GET_ROWS,
                                GGML_OP_RESHAPE,
                                GGML_OP_ADD,
                            };
                            const int out4 = i + 4;
                            if (ggml_can_fuse_subgraph_ext(cgraph, idxs4, 4, ops4, &out4, 1)) {
                                const ggml_tensor * qtip     = cgraph->nodes[i + 0];
                                const ggml_tensor * ids_flat = cgraph->nodes[i + 1];
                                const ggml_tensor * bias_sel = cgraph->nodes[i + 2];
                                const ggml_tensor * bias_3d  = cgraph->nodes[i + 3];
                                ggml_tensor       * add1     = cgraph->nodes[i + 4];
                                const bool edges_ok =
                                    ids_flat->src[0] == qtip->src[5] &&
                                    bias_sel->src[1] == ids_flat &&
                                    bias_3d->src[0]  == bias_sel &&
                                    ((add1->src[0] == qtip && add1->src[1] == bias_3d) ||
                                     (add1->src[1] == qtip && add1->src[0] == bias_3d));
                                if (edges_ok && ggml_cuda_op_qtip_mul_mat_id_fused(*cuda_ctx, qtip, nullptr, bias_sel->src[0], add1)) {
                                    i += 4;
                                    continue;
                                }
                            }
                        }
                        // Pattern 1d: QTIP_MUL_MAT_ID + CONT(ids) + RESHAPE(ids_c) + GET_ROWS(bias) + RESHAPE + ADD (strided ids, e.g. bs>1)
                        if (i + 5 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_CONT && cgraph->nodes[i + 2]->op == GGML_OP_RESHAPE) {
                            const int idxs6[6] = { i + 0, i + 1, i + 2, i + 3, i + 4, i + 5 };
                            static const ggml_op ops6[6] = {
                                GGML_OP_QTIP_MUL_MAT_ID,
                                GGML_OP_CONT,
                                GGML_OP_RESHAPE,
                                GGML_OP_GET_ROWS,
                                GGML_OP_RESHAPE,
                                GGML_OP_ADD,
                            };
                            const int out6 = i + 5;
                            if (ggml_can_fuse_subgraph_ext(cgraph, idxs6, 6, ops6, &out6, 1)) {
                                const ggml_tensor * qtip     = cgraph->nodes[i + 0];
                                const ggml_tensor * ids_c    = cgraph->nodes[i + 1];
                                const ggml_tensor * ids_flat = cgraph->nodes[i + 2];
                                const ggml_tensor * bias_sel = cgraph->nodes[i + 3];
                                const ggml_tensor * bias_3d  = cgraph->nodes[i + 4];
                                ggml_tensor       * add1     = cgraph->nodes[i + 5];
                                const bool edges_ok =
                                    ids_c->src[0]    == qtip->src[5] &&
                                    ids_flat->src[0] == ids_c &&
                                    bias_sel->src[1] == ids_flat &&
                                    bias_3d->src[0]  == bias_sel &&
                                    ((add1->src[0] == qtip && add1->src[1] == bias_3d) ||
                                     (add1->src[1] == qtip && add1->src[0] == bias_3d));
                                if (edges_ok && ggml_cuda_op_qtip_mul_mat_id_fused(*cuda_ctx, qtip, nullptr, bias_sel->src[0], add1)) {
                                    i += 5;
                                    continue;
                                }
                            }
                        }
                    }

                    if (node->op == GGML_OP_BITCOS_MUL_MAT_ID) {
                        auto try_fuse_bitcos_with_se = [&](int k, const ggml_tensor * y_low, const ggml_tensor * csr_n,
                                                           const int * prefix_idxs, const ggml_op * prefix_ops, int n_prefix) -> bool {
                            if (k + 6 >= cgraph->n_nodes) {
                                return false;
                            }
                            if (cgraph->nodes[k + 0]->op != GGML_OP_SUPER_EXPERT_ROUTE ||
                                cgraph->nodes[k + 1]->op != GGML_OP_MUL_MAT_ID ||
                                cgraph->nodes[k + 2]->op != GGML_OP_SUPER_EXPERT_ROUTE ||
                                cgraph->nodes[k + 3]->op != GGML_OP_MUL ||
                                cgraph->nodes[k + 4]->op != GGML_OP_SCALE ||
                                cgraph->nodes[k + 5]->op != GGML_OP_MUL ||
                                cgraph->nodes[k + 6]->op != GGML_OP_ADD) {
                                return false;
                            }
                            int32_t m0 = -1, m1 = -1;
                            memcpy(&m0, cgraph->nodes[k + 0]->op_params, sizeof(m0));
                            memcpy(&m1, cgraph->nodes[k + 2]->op_params, sizeof(m1));
                            if (m0 != 0 || m1 != 1) {
                                return false;
                            }
                            int idxs[12];
                            ggml_op ops[12];
                            for (int p = 0; p < n_prefix; ++p) {
                                idxs[p] = prefix_idxs[p];
                                ops[p]  = prefix_ops[p];
                            }
                            static const ggml_op se_ops[7] = {
                                GGML_OP_SUPER_EXPERT_ROUTE,
                                GGML_OP_MUL_MAT_ID,
                                GGML_OP_SUPER_EXPERT_ROUTE,
                                GGML_OP_MUL,
                                GGML_OP_SCALE,
                                GGML_OP_MUL,
                                GGML_OP_ADD,
                            };
                            for (int p = 0; p < 7; ++p) {
                                idxs[n_prefix + p] = k + p;
                                ops[n_prefix + p]  = se_ops[p];
                            }
                            const int out_se_idx = k + 6;
                            if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_prefix + 7, ops, &out_se_idx, 1)) {
                                return false;
                            }
                            const ggml_tensor * se_slot  = cgraph->nodes[k + 0];
                            const ggml_tensor * y_se     = cgraph->nodes[k + 1];
                            const ggml_tensor * se_mask  = cgraph->nodes[k + 2];
                            const ggml_tensor * m_se     = cgraph->nodes[k + 3];
                            const ggml_tensor * inv_mask = cgraph->nodes[k + 4];
                            const ggml_tensor * m_low    = cgraph->nodes[k + 5];
                            ggml_tensor       * out_se   = cgraph->nodes[k + 6];
                            float sc = 0.0f, sb = 0.0f;
                            memcpy(&sc, (const float *) inv_mask->op_params + 0, sizeof(float));
                            memcpy(&sb, (const float *) inv_mask->op_params + 1, sizeof(float));
                            const bool se_edges_ok =
                                se_slot->src[0]  == node->src[5] &&
                                se_mask->src[0]  == node->src[5] &&
                                se_mask->src[1]  == se_slot->src[1] &&
                                y_se->src[1]     == node->src[4] &&
                                y_se->src[2]     == se_slot &&
                                inv_mask->src[0] == se_mask && sc == -1.0f && sb == 1.0f &&
                                ((m_se->src[0]  == y_se  && m_se->src[1]  == se_mask)  || (m_se->src[1]  == y_se  && m_se->src[0]  == se_mask)) &&
                                ((m_low->src[0] == y_low && m_low->src[1] == inv_mask) || (m_low->src[1] == y_low && m_low->src[0] == inv_mask)) &&
                                ((out_se->src[0] == m_se && out_se->src[1] == m_low)   || (out_se->src[1] == m_se && out_se->src[0] == m_low));
                            if (!se_edges_ok) {
                                return false;
                            }
                            return ggml_cuda_op_bitcos_mul_mat_id_fused(
                                *cuda_ctx, node, csr_n, out_se, se_slot->src[1], y_se->src[0]);
                        };

                        // Pattern B0: Fused Inkling MoE Up + Gate (BITCOS+CSR+SE) + Softcapped SwiGLU (29 nodes -> 1 kernel)
                        // build_littlebit_mm_id expands `up` (0..9) then `gate` (10..19) before the SwiGLU tail (20..28).
                        if (i + 28 < cgraph->n_nodes &&
                            cgraph->nodes[i + 1]->op  == GGML_OP_SPARSE_CSR_MUL_MAT_ID &&
                            cgraph->nodes[i + 10]->op == GGML_OP_BITCOS_MUL_MAT_ID &&
                            cgraph->nodes[i + 28]->op == GGML_OP_MUL) {
                            static const ggml_op ops29[29] = {
                                // Up BITCOS + CSR + SE bypass (0..9)
                                GGML_OP_BITCOS_MUL_MAT_ID, GGML_OP_SPARSE_CSR_MUL_MAT_ID, GGML_OP_ADD,
                                GGML_OP_SUPER_EXPERT_ROUTE, GGML_OP_MUL_MAT_ID, GGML_OP_SUPER_EXPERT_ROUTE,
                                GGML_OP_MUL, GGML_OP_SCALE, GGML_OP_MUL, GGML_OP_ADD,
                                // Gate BITCOS + CSR + SE bypass (10..19)
                                GGML_OP_BITCOS_MUL_MAT_ID, GGML_OP_SPARSE_CSR_MUL_MAT_ID, GGML_OP_ADD,
                                GGML_OP_SUPER_EXPERT_ROUTE, GGML_OP_MUL_MAT_ID, GGML_OP_SUPER_EXPERT_ROUTE,
                                GGML_OP_MUL, GGML_OP_SCALE, GGML_OP_MUL, GGML_OP_ADD,
                                // g_cap * g_sig (20..24) + u_cap (25..27) + final mul (28)
                                GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL,
                                GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_MUL,
                            };
                            const int out29 = i + 28;
                            if (ggml_can_fuse_subgraph(cgraph, i, 29, ops29, &out29, 1)) {
                                auto check_b1 = [&](int base, const ggml_tensor * & bc_out, const ggml_tensor * & csr_out,
                                                    const ggml_tensor * & se_ids_out, const ggml_tensor * & se_w_out,
                                                    const ggml_tensor * & res_out) -> bool {
                                    const ggml_tensor * bc      = cgraph->nodes[base + 0];
                                    const ggml_tensor * csr     = cgraph->nodes[base + 1];
                                    const ggml_tensor * add1    = cgraph->nodes[base + 2];
                                    const ggml_tensor * se_slot = cgraph->nodes[base + 3];
                                    const ggml_tensor * y_se    = cgraph->nodes[base + 4];
                                    const ggml_tensor * se_mask = cgraph->nodes[base + 5];
                                    const ggml_tensor * m_se    = cgraph->nodes[base + 6];
                                    const ggml_tensor * inv_m   = cgraph->nodes[base + 7];
                                    const ggml_tensor * m_low   = cgraph->nodes[base + 8];
                                    const ggml_tensor * out_se  = cgraph->nodes[base + 9];
                                    int32_t m0 = -1, m1 = -1;
                                    memcpy(&m0, se_slot->op_params, sizeof(m0));
                                    memcpy(&m1, se_mask->op_params, sizeof(m1));
                                    float sc = 0.0f, sb = 0.0f;
                                    memcpy(&sc, (const float *) inv_m->op_params + 0, sizeof(float));
                                    memcpy(&sb, (const float *) inv_m->op_params + 1, sizeof(float));
                                    const bool ok =
                                        ((add1->src[0] == bc && add1->src[1] == csr) || (add1->src[1] == bc && add1->src[0] == csr)) &&
                                        m0 == 0 && m1 == 1 && sc == -1.0f && sb == 1.0f &&
                                        se_slot->src[0] == bc->src[5] &&
                                        se_mask->src[0] == bc->src[5] &&
                                        se_mask->src[1] == se_slot->src[1] &&
                                        y_se->src[1]    == bc->src[4] &&
                                        y_se->src[2]    == se_slot &&
                                        inv_m->src[0]   == se_mask &&
                                        ((m_se->src[0]  == y_se && m_se->src[1]  == se_mask) || (m_se->src[1]  == y_se && m_se->src[0]  == se_mask)) &&
                                        ((m_low->src[0] == add1 && m_low->src[1] == inv_m)   || (m_low->src[1] == add1 && m_low->src[0] == inv_m)) &&
                                        ((out_se->src[0] == m_se && out_se->src[1] == m_low) || (out_se->src[1] == m_se && out_se->src[0] == m_low));
                                    if (!ok) {
                                        return false;
                                    }
                                    bc_out     = bc;
                                    csr_out    = csr;
                                    se_ids_out = se_slot->src[1];
                                    se_w_out   = y_se->src[0];
                                    res_out    = out_se;
                                    return true;
                                };
                                const ggml_tensor * u_bc = nullptr, * u_csr = nullptr, * u_se_ids = nullptr, * u_se_w = nullptr, * u_res = nullptr;
                                const ggml_tensor * g_bc = nullptr, * g_csr = nullptr, * g_se_ids = nullptr, * g_se_w = nullptr, * g_res = nullptr;
                                if (check_b1(i + 0,  u_bc, u_csr, u_se_ids, u_se_w, u_res) &&
                                    check_b1(i + 10, g_bc, g_csr, g_se_ids, g_se_w, g_res)) {
                                    const ggml_tensor * g_s0  = cgraph->nodes[i + 20];
                                    const ggml_tensor * g_th  = cgraph->nodes[i + 21];
                                    const ggml_tensor * g_s1  = cgraph->nodes[i + 22];
                                    const ggml_tensor * g_sig = cgraph->nodes[i + 23];
                                    const ggml_tensor * g_mul = cgraph->nodes[i + 24];
                                    const ggml_tensor * u_s0  = cgraph->nodes[i + 25];
                                    const ggml_tensor * u_th  = cgraph->nodes[i + 26];
                                    const ggml_tensor * u_s1  = cgraph->nodes[i + 27];
                                    ggml_tensor       * f_out = cgraph->nodes[i + 28];
                                    const float inv_g_cap = ggml_get_op_params_f32(g_s0, 0);
                                    const float g_b0      = ggml_get_op_params_f32(g_s0, 1);
                                    const float g_cap     = ggml_get_op_params_f32(g_s1, 0);
                                    const float g_b1      = ggml_get_op_params_f32(g_s1, 1);
                                    const float inv_u_cap = ggml_get_op_params_f32(u_s0, 0);
                                    const float u_b0      = ggml_get_op_params_f32(u_s0, 1);
                                    const float u_cap     = ggml_get_op_params_f32(u_s1, 0);
                                    const float u_b1      = ggml_get_op_params_f32(u_s1, 1);
                                    const bool swiglu_ok =
                                        g_b0 == 0.0f && g_b1 == 0.0f && u_b0 == 0.0f && u_b1 == 0.0f &&
                                        g_s0->src[0] == g_res &&
                                        ggml_get_unary_op(g_th) == GGML_UNARY_OP_TANH && g_th->src[0] == g_s0 &&
                                        g_s1->src[0] == g_th &&
                                        ggml_get_unary_op(g_sig) == GGML_UNARY_OP_SIGMOID && g_sig->src[0] == g_res &&
                                        ((g_mul->src[0] == g_s1 && g_mul->src[1] == g_sig) || (g_mul->src[1] == g_s1 && g_mul->src[0] == g_sig)) &&
                                        u_s0->src[0] == u_res &&
                                        ggml_get_unary_op(u_th) == GGML_UNARY_OP_TANH && u_th->src[0] == u_s0 &&
                                        u_s1->src[0] == u_th &&
                                        ((f_out->src[0] == g_mul && f_out->src[1] == u_s1) || (f_out->src[1] == g_mul && f_out->src[0] == u_s1));
                                    if (swiglu_ok && ggml_cuda_op_bitcos_gate_up_swiglu(
                                            *cuda_ctx,
                                            g_bc, g_csr, g_se_ids, g_se_w, inv_g_cap, g_cap,
                                            u_bc, u_csr, u_se_ids, u_se_w, inv_u_cap, u_cap,
                                            f_out)) {
                                        i += 28;
                                        continue;
                                    }
                                }
                            }
                        }

                        // Pattern B1: BITCOS + CSR + ADD + SE bypass (10 nodes -> 1 kernel)
                        if (i + 9 < cgraph->n_nodes &&
                            cgraph->nodes[i + 1]->op == GGML_OP_SPARSE_CSR_MUL_MAT_ID &&
                            cgraph->nodes[i + 2]->op == GGML_OP_ADD &&
                            cgraph->nodes[i + 3]->op == GGML_OP_SUPER_EXPERT_ROUTE) {
                            const ggml_tensor * csr  = cgraph->nodes[i + 1];
                            const ggml_tensor * add1 = cgraph->nodes[i + 2];
                            if ((add1->src[0] == node && add1->src[1] == csr) ||
                                (add1->src[1] == node && add1->src[0] == csr)) {
                                const int idxs3[3] = { i + 0, i + 1, i + 2 };
                                static const ggml_op ops3[3] = {
                                    GGML_OP_BITCOS_MUL_MAT_ID, GGML_OP_SPARSE_CSR_MUL_MAT_ID, GGML_OP_ADD,
                                };
                                if (try_fuse_bitcos_with_se(i + 3, add1, csr, idxs3, ops3, 3)) {
                                    i += 9;
                                    continue;
                                }
                            }
                        }
                        // Pattern B2: BITCOS + SE bypass (8 nodes -> 1 kernel)
                        if (i + 7 < cgraph->n_nodes &&
                            cgraph->nodes[i + 1]->op == GGML_OP_SUPER_EXPERT_ROUTE) {
                            const int idxs1[1] = { i + 0 };
                            static const ggml_op ops1[1] = { GGML_OP_BITCOS_MUL_MAT_ID };
                            if (try_fuse_bitcos_with_se(i + 1, node, nullptr, idxs1, ops1, 1)) {
                                i += 7;
                                continue;
                            }
                        }
                        // Pattern B3: BITCOS + CSR + ADD (3 nodes -> 1 kernel)
                        if (i + 2 < cgraph->n_nodes &&
                            cgraph->nodes[i + 1]->op == GGML_OP_SPARSE_CSR_MUL_MAT_ID &&
                            cgraph->nodes[i + 2]->op == GGML_OP_ADD) {
                            static const ggml_op ops3[3] = {
                                GGML_OP_BITCOS_MUL_MAT_ID, GGML_OP_SPARSE_CSR_MUL_MAT_ID, GGML_OP_ADD,
                            };
                            const int out3 = i + 2;
                            if (ggml_can_fuse_subgraph(cgraph, i, 3, ops3, &out3, 1)) {
                                const ggml_tensor * csr  = cgraph->nodes[i + 1];
                                ggml_tensor       * add1 = cgraph->nodes[i + 2];
                                if (((add1->src[0] == node && add1->src[1] == csr) ||
                                     (add1->src[1] == node && add1->src[0] == csr)) &&
                                    ggml_cuda_op_bitcos_mul_mat_id_fused(*cuda_ctx, node, csr, add1)) {
                                    i += 2;
                                    continue;
                                }
                            }
                        }
                    }

                    if (node->op == GGML_OP_FLUTE_LUT_MUL_MAT_ID) {
                        auto flute_out_no_overlap = [&](const ggml_tensor * out_t,
                                                        const ggml_tensor * csr_n,
                                                        const ggml_tensor * bias_w,
                                                        const ggml_tensor * se_ids_t,
                                                        const ggml_tensor * se_w_t) -> bool {
                            if (ggml_cuda_tensors_overlap(out_t, node->src[0]) ||
                                ggml_cuda_tensors_overlap(out_t, node->src[1]) ||
                                ggml_cuda_tensors_overlap(out_t, node->src[2]) ||
                                ggml_cuda_tensors_overlap(out_t, node->src[3]) ||
                                ggml_cuda_tensors_overlap(out_t, node->src[4])) {
                                return false;
                            }
                            if (node->src[5] && ggml_cuda_tensors_overlap(out_t, node->src[5])) {
                                return false;
                            }
                            if (node->src[6] && ggml_cuda_tensors_overlap(out_t, node->src[6])) {
                                return false;
                            }
                            if (csr_n && (ggml_cuda_tensors_overlap(out_t, csr_n->src[0]) ||
                                          ggml_cuda_tensors_overlap(out_t, csr_n->src[1]) ||
                                          ggml_cuda_tensors_overlap(out_t, csr_n->src[2]))) {
                                return false;
                            }
                            if (bias_w && ggml_cuda_tensors_overlap(out_t, bias_w)) {
                                return false;
                            }
                            if (se_ids_t && ggml_cuda_tensors_overlap(out_t, se_ids_t)) {
                                return false;
                            }
                            if (se_w_t && ggml_cuda_tensors_overlap(out_t, se_w_t)) {
                                return false;
                            }
                            return true;
                        };

                        auto try_fuse_flute_with_se = [&](int k, const ggml_tensor * y_low, const ggml_tensor * csr_n,
                                                          const ggml_tensor * bias_w,
                                                          const int * prefix_idxs, const ggml_op * prefix_ops, int n_prefix) -> bool {
                            if (k + 6 >= cgraph->n_nodes) {
                                return false;
                            }
                            if (cgraph->nodes[k + 0]->op != GGML_OP_SUPER_EXPERT_ROUTE ||
                                cgraph->nodes[k + 1]->op != GGML_OP_MUL_MAT_ID ||
                                cgraph->nodes[k + 2]->op != GGML_OP_SUPER_EXPERT_ROUTE ||
                                cgraph->nodes[k + 3]->op != GGML_OP_MUL ||
                                cgraph->nodes[k + 4]->op != GGML_OP_SCALE ||
                                cgraph->nodes[k + 5]->op != GGML_OP_MUL ||
                                cgraph->nodes[k + 6]->op != GGML_OP_ADD) {
                                return false;
                            }
                            int32_t m0 = -1, m1 = -1;
                            memcpy(&m0, cgraph->nodes[k + 0]->op_params, sizeof(m0));
                            memcpy(&m1, cgraph->nodes[k + 2]->op_params, sizeof(m1));
                            if (m0 != 0 || m1 != 1) {
                                return false;
                            }
                            int idxs[20];
                            ggml_op ops[20];
                            for (int p = 0; p < n_prefix; ++p) {
                                idxs[p] = prefix_idxs[p];
                                ops[p]  = prefix_ops[p];
                            }
                            static const ggml_op se_ops[7] = {
                                GGML_OP_SUPER_EXPERT_ROUTE,
                                GGML_OP_MUL_MAT_ID,
                                GGML_OP_SUPER_EXPERT_ROUTE,
                                GGML_OP_MUL,
                                GGML_OP_SCALE,
                                GGML_OP_MUL,
                                GGML_OP_ADD,
                            };
                            for (int p = 0; p < 7; ++p) {
                                idxs[n_prefix + p] = k + p;
                                ops[n_prefix + p]  = se_ops[p];
                            }
                            const int out_se_idx = k + 6;
                            if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_prefix + 7, ops, &out_se_idx, 1)) {
                                return false;
                            }
                            const ggml_tensor * se_slot  = cgraph->nodes[k + 0];
                            const ggml_tensor * y_se     = cgraph->nodes[k + 1];
                            const ggml_tensor * se_mask  = cgraph->nodes[k + 2];
                            const ggml_tensor * m_se     = cgraph->nodes[k + 3];
                            const ggml_tensor * inv_mask = cgraph->nodes[k + 4];
                            const ggml_tensor * m_low    = cgraph->nodes[k + 5];
                            ggml_tensor       * out_se   = cgraph->nodes[k + 6];
                            float sc = 0.0f, sb = 0.0f;
                            memcpy(&sc, (const float *) inv_mask->op_params + 0, sizeof(float));
                            memcpy(&sb, (const float *) inv_mask->op_params + 1, sizeof(float));
                            const bool se_edges_ok =
                                se_slot->src[0]  == node->src[4] &&
                                se_mask->src[0]  == node->src[4] &&
                                se_mask->src[1]  == se_slot->src[1] &&
                                y_se->src[1]     == node->src[3] &&
                                y_se->src[2]     == se_slot &&
                                inv_mask->src[0] == se_mask && sc == -1.0f && sb == 1.0f &&
                                ((m_se->src[0]  == y_se  && m_se->src[1]  == se_mask)  || (m_se->src[1]  == y_se  && m_se->src[0]  == se_mask)) &&
                                ((m_low->src[0] == y_low && m_low->src[1] == inv_mask) || (m_low->src[1] == y_low && m_low->src[0] == inv_mask)) &&
                                ((out_se->src[0] == m_se && out_se->src[1] == m_low)   || (out_se->src[1] == m_se && out_se->src[0] == m_low)) &&
                                flute_out_no_overlap(out_se, csr_n, bias_w, se_slot->src[1], y_se->src[0]);
                            if (!se_edges_ok) {
                                return false;
                            }
                            return ggml_cuda_op_flute_lut_mul_mat_id_fused(
                                *cuda_ctx, node, csr_n, bias_w, out_se, se_slot->src[1], y_se->src[0]);
                        };

                        // Generalized FLUTE Gate + Up + SwiGLU fusion (handles plain FLUTE and any combo of CSR / bias / Tucker ADD / SE bypass):
                        {
                            struct flute_gen_block {
                                const ggml_tensor * base    = nullptr;
                                const ggml_tensor * csr     = nullptr;
                                const ggml_tensor * bias    = nullptr;
                                const ggml_tensor * add_ext = nullptr;
                                const ggml_tensor * se_ids  = nullptr;
                                const ggml_tensor * se_w    = nullptr;
                                ggml_tensor       * out     = nullptr;
                                int                 next_i  = 0;
                                int                 n_idxs  = 0;
                                int                 idxs[18];
                                ggml_op             ops[18];
                            };
                            auto parse_flute_block = [&](int b, flute_gen_block & blk) -> bool {
                                if (b >= cgraph->n_nodes || cgraph->nodes[b]->op != GGML_OP_FLUTE_LUT_MUL_MAT_ID) {
                                    return false;
                                }
                                blk = flute_gen_block{};
                                ggml_tensor * y_cur = cgraph->nodes[b];
                                const ggml_tensor * fl = y_cur;
                                blk.base = fl;
                                blk.idxs[blk.n_idxs] = b;
                                blk.ops [blk.n_idxs] = GGML_OP_FLUTE_LUT_MUL_MAT_ID;
                                ++blk.n_idxs;
                                int p = b + 1;

                                if (p + 1 < cgraph->n_nodes &&
                                    cgraph->nodes[p]->op == GGML_OP_SPARSE_CSR_MUL_MAT_ID &&
                                    cgraph->nodes[p + 1]->op == GGML_OP_ADD) {
                                    const ggml_tensor * csr = cgraph->nodes[p];
                                    ggml_tensor       * add = cgraph->nodes[p + 1];
                                    if ((add->src[0] == y_cur && add->src[1] == csr) ||
                                        (add->src[1] == y_cur && add->src[0] == csr)) {
                                        blk.csr = csr;
                                        blk.idxs[blk.n_idxs] = p;     blk.ops[blk.n_idxs] = GGML_OP_SPARSE_CSR_MUL_MAT_ID; ++blk.n_idxs;
                                        blk.idxs[blk.n_idxs] = p + 1; blk.ops[blk.n_idxs] = GGML_OP_ADD;                   ++blk.n_idxs;
                                        y_cur = add;
                                        p += 2;
                                    }
                                }
                                if (p + 3 < cgraph->n_nodes &&
                                    cgraph->nodes[p]->op     == GGML_OP_RESHAPE &&
                                    cgraph->nodes[p + 1]->op == GGML_OP_GET_ROWS &&
                                    cgraph->nodes[p + 2]->op == GGML_OP_RESHAPE &&
                                    cgraph->nodes[p + 3]->op == GGML_OP_ADD) {
                                    const ggml_tensor * ids_flat = cgraph->nodes[p];
                                    const ggml_tensor * bias_sel = cgraph->nodes[p + 1];
                                    const ggml_tensor * bias_3d  = cgraph->nodes[p + 2];
                                    ggml_tensor       * add      = cgraph->nodes[p + 3];
                                    if (ids_flat->src[0] == fl->src[4] &&
                                        bias_sel->src[1] == ids_flat &&
                                        bias_3d->src[0]  == bias_sel &&
                                        ((add->src[0] == y_cur && add->src[1] == bias_3d) ||
                                         (add->src[1] == y_cur && add->src[0] == bias_3d))) {
                                        blk.bias = bias_sel->src[0];
                                        blk.idxs[blk.n_idxs] = p + 1; blk.ops[blk.n_idxs] = GGML_OP_GET_ROWS; ++blk.n_idxs;
                                        blk.idxs[blk.n_idxs] = p + 2; blk.ops[blk.n_idxs] = GGML_OP_RESHAPE;  ++blk.n_idxs;
                                        blk.idxs[blk.n_idxs] = p + 3; blk.ops[blk.n_idxs] = GGML_OP_ADD;      ++blk.n_idxs;
                                        y_cur = add;
                                        p += 4;
                                    }
                                } else if (p + 4 < cgraph->n_nodes &&
                                           cgraph->nodes[p]->op     == GGML_OP_CONT &&
                                           cgraph->nodes[p + 1]->op == GGML_OP_RESHAPE &&
                                           cgraph->nodes[p + 2]->op == GGML_OP_GET_ROWS &&
                                           cgraph->nodes[p + 3]->op == GGML_OP_RESHAPE &&
                                           cgraph->nodes[p + 4]->op == GGML_OP_ADD) {
                                    const ggml_tensor * ids_c    = cgraph->nodes[p];
                                    const ggml_tensor * ids_flat = cgraph->nodes[p + 1];
                                    const ggml_tensor * bias_sel = cgraph->nodes[p + 2];
                                    const ggml_tensor * bias_3d  = cgraph->nodes[p + 3];
                                    ggml_tensor       * add      = cgraph->nodes[p + 4];
                                    if (ids_c->src[0]    == fl->src[4] &&
                                        ids_flat->src[0] == ids_c &&
                                        bias_sel->src[1] == ids_flat &&
                                        bias_3d->src[0]  == bias_sel &&
                                        ((add->src[0] == y_cur && add->src[1] == bias_3d) ||
                                         (add->src[1] == y_cur && add->src[0] == bias_3d))) {
                                        blk.bias = bias_sel->src[0];
                                        blk.idxs[blk.n_idxs] = p + 0; blk.ops[blk.n_idxs] = GGML_OP_CONT;     ++blk.n_idxs;
                                        blk.idxs[blk.n_idxs] = p + 1; blk.ops[blk.n_idxs] = GGML_OP_RESHAPE;  ++blk.n_idxs;
                                        blk.idxs[blk.n_idxs] = p + 2; blk.ops[blk.n_idxs] = GGML_OP_GET_ROWS; ++blk.n_idxs;
                                        blk.idxs[blk.n_idxs] = p + 3; blk.ops[blk.n_idxs] = GGML_OP_RESHAPE;  ++blk.n_idxs;
                                        blk.idxs[blk.n_idxs] = p + 4; blk.ops[blk.n_idxs] = GGML_OP_ADD;      ++blk.n_idxs;
                                        y_cur = add;
                                        p += 5;
                                    }
                                }
                                // Optional external pre-SE residual ADD (e.g. 3D/4D Tucker overlay)
                                if (p < cgraph->n_nodes && cgraph->nodes[p]->op == GGML_OP_ADD) {
                                    ggml_tensor * add = cgraph->nodes[p];
                                    const ggml_tensor * ext = (add->src[0] == y_cur) ? add->src[1]
                                                            : (add->src[1] == y_cur) ? add->src[0] : nullptr;
                                    bool ext_internal = false;
                                    if (ext != nullptr) {
                                        for (int q = 0; q < blk.n_idxs; ++q) {
                                            if (cgraph->nodes[blk.idxs[q]] == ext) {
                                                ext_internal = true;
                                                break;
                                            }
                                        }
                                    }
                                    if (ext != nullptr && ext != y_cur && !ext_internal &&
                                        ext->type == GGML_TYPE_F32 && ggml_is_contiguous(ext) &&
                                        ext->ne[0] == y_cur->ne[0] && ext->ne[1] == y_cur->ne[1] &&
                                        ext->ne[2] == y_cur->ne[2] && ext->ne[3] == 1) {
                                        blk.add_ext = ext;
                                        blk.idxs[blk.n_idxs] = p; blk.ops[blk.n_idxs] = GGML_OP_ADD; ++blk.n_idxs;
                                        y_cur = add;
                                        p += 1;
                                    }
                                }
                                if (p + 6 < cgraph->n_nodes &&
                                    cgraph->nodes[p + 0]->op == GGML_OP_SUPER_EXPERT_ROUTE &&
                                    cgraph->nodes[p + 1]->op == GGML_OP_MUL_MAT_ID &&
                                    cgraph->nodes[p + 2]->op == GGML_OP_SUPER_EXPERT_ROUTE &&
                                    cgraph->nodes[p + 3]->op == GGML_OP_MUL &&
                                    cgraph->nodes[p + 4]->op == GGML_OP_SCALE &&
                                    cgraph->nodes[p + 5]->op == GGML_OP_MUL &&
                                    cgraph->nodes[p + 6]->op == GGML_OP_ADD) {
                                    const ggml_tensor * se_slot  = cgraph->nodes[p + 0];
                                    const ggml_tensor * y_se     = cgraph->nodes[p + 1];
                                    const ggml_tensor * se_mask  = cgraph->nodes[p + 2];
                                    const ggml_tensor * m_se     = cgraph->nodes[p + 3];
                                    const ggml_tensor * inv_mask = cgraph->nodes[p + 4];
                                    const ggml_tensor * m_low    = cgraph->nodes[p + 5];
                                    ggml_tensor       * out_se   = cgraph->nodes[p + 6];
                                    int32_t m0 = -1, m1 = -1;
                                    memcpy(&m0, se_slot->op_params, sizeof(m0));
                                    memcpy(&m1, se_mask->op_params, sizeof(m1));
                                    float sc = 0.0f, sb = 0.0f;
                                    memcpy(&sc, (const float *) inv_mask->op_params + 0, sizeof(float));
                                    memcpy(&sb, (const float *) inv_mask->op_params + 1, sizeof(float));
                                    if (m0 == 0 && m1 == 1 && sc == -1.0f && sb == 1.0f &&
                                        se_slot->src[0]  == fl->src[4] &&
                                        se_mask->src[0]  == fl->src[4] &&
                                        se_mask->src[1]  == se_slot->src[1] &&
                                        y_se->src[1]     == fl->src[3] &&
                                        y_se->src[2]     == se_slot &&
                                        inv_mask->src[0] == se_mask &&
                                        ((m_se->src[0]  == y_se  && m_se->src[1]  == se_mask)  || (m_se->src[1]  == y_se  && m_se->src[0]  == se_mask)) &&
                                        ((m_low->src[0] == y_cur && m_low->src[1] == inv_mask) || (m_low->src[1] == y_cur && m_low->src[0] == inv_mask)) &&
                                        ((out_se->src[0] == m_se && out_se->src[1] == m_low)   || (out_se->src[1] == m_se && out_se->src[0] == m_low))) {
                                        blk.se_ids = se_slot->src[1];
                                        blk.se_w   = y_se->src[0];
                                        for (int q = 0; q < 7; ++q) {
                                            blk.idxs[blk.n_idxs] = p + q;
                                            blk.ops [blk.n_idxs] = cgraph->nodes[p + q]->op;
                                            ++blk.n_idxs;
                                        }
                                        y_cur = out_se;
                                        p += 7;
                                    }
                                }
                                blk.out    = y_cur;
                                blk.next_i = p;
                                return true;
                            };

                            flute_gen_block fb0, fb1;
                            if (parse_flute_block(i, fb0)) {
                                if (parse_flute_block(fb0.next_i, fb1) &&
                                    fb1.next_i < cgraph->n_nodes &&
                                    cgraph->nodes[fb1.next_i]->op == GGML_OP_GLU) {
                                    ggml_tensor * glu = cgraph->nodes[fb1.next_i];
                                    if (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU &&
                                        glu->src[1] != nullptr &&
                                        ggml_get_op_params_i32(glu, 1) == 0) {
                                        const bool b0_is_up   = (glu->src[0] == fb1.out && glu->src[1] == fb0.out);
                                        const bool b0_is_gate = (glu->src[0] == fb0.out && glu->src[1] == fb1.out);
                                        if (b0_is_up || b0_is_gate) {
                                            int     idxs[38];
                                            ggml_op ops[38];
                                            int     n_all = 0;
                                            for (int p = 0; p < fb0.n_idxs; ++p) { idxs[n_all] = fb0.idxs[p]; ops[n_all] = fb0.ops[p]; ++n_all; }
                                            for (int p = 0; p < fb1.n_idxs; ++p) { idxs[n_all] = fb1.idxs[p]; ops[n_all] = fb1.ops[p]; ++n_all; }
                                            idxs[n_all] = fb1.next_i;
                                            ops [n_all] = GGML_OP_GLU;
                                            ++n_all;
                                            const int out_idx = fb1.next_i;
                                            if (ggml_can_fuse_subgraph_ext(cgraph, idxs, n_all, ops, &out_idx, 1)) {
                                                const flute_gen_block & up_b = b0_is_up ? fb0 : fb1;
                                                const flute_gen_block & gt_b = b0_is_up ? fb1 : fb0;
                                                if (ggml_cuda_op_flute_lut_mul_mat_id_gate_up_swiglu(
                                                        *cuda_ctx,
                                                        up_b.base, up_b.csr, up_b.bias, up_b.se_ids, up_b.se_w,
                                                        gt_b.base, gt_b.csr, gt_b.bias, gt_b.se_ids, gt_b.se_w,
                                                        glu, up_b.add_ext, gt_b.add_ext)) {
                                                    i = fb1.next_i;
                                                    continue;
                                                }
                                            }
                                        }
                                    }
                                }
                                // Fused FLUTE DownWRes (n_used=1, decode/small verify):
                                //   FLUTE [+CSR] [+bias] [+Tucker ADD] [+SE] + MUL(weights) + RESHAPE + 5-op affine_res_blend -> 1 kernel
                                if (fb0.base->ne[1] == 1 && fb0.base->ne[2] <= 8 &&
                                    fb0.next_i + 6 < cgraph->n_nodes &&
                                    cgraph->nodes[fb0.next_i + 0]->op == GGML_OP_MUL &&
                                    cgraph->nodes[fb0.next_i + 1]->op == GGML_OP_RESHAPE &&
                                    cgraph->nodes[fb0.next_i + 2]->op == GGML_OP_ADD &&
                                    cgraph->nodes[fb0.next_i + 3]->op == GGML_OP_MUL &&
                                    cgraph->nodes[fb0.next_i + 4]->op == GGML_OP_ADD &&
                                    cgraph->nodes[fb0.next_i + 5]->op == GGML_OP_MUL &&
                                    cgraph->nodes[fb0.next_i + 6]->op == GGML_OP_ADD) {
                                    const ggml_tensor * mul_w   = cgraph->nodes[fb0.next_i + 0];
                                    const ggml_tensor * moe_out = cgraph->nodes[fb0.next_i + 1];
                                    const ggml_tensor * a1      = cgraph->nodes[fb0.next_i + 2];
                                    const ggml_tensor * m1      = cgraph->nodes[fb0.next_i + 3];
                                    const ggml_tensor * a2      = cgraph->nodes[fb0.next_i + 4];
                                    const ggml_tensor * m2      = cgraph->nodes[fb0.next_i + 5];
                                    ggml_tensor       * out     = cgraph->nodes[fb0.next_i + 6];
                                    const ggml_tensor * weights = (mul_w->src[0] == fb0.out) ? mul_w->src[1]
                                                                : (mul_w->src[1] == fb0.out ? mul_w->src[0] : nullptr);
                                    const bool out_ok =
                                        weights != nullptr &&
                                        moe_out->src[0] == mul_w &&
                                        out->type == GGML_TYPE_F32 && ggml_is_contiguous(out) &&
                                        out->ne[2] == 1 && out->ne[3] == 1 &&
                                        ((out->src[0] == m1 && out->src[1] == m2) ||
                                         (out->src[1] == m1 && out->src[0] == m2));
                                    if (out_ok) {
                                        auto is_vec_param = [&](const ggml_tensor * t) {
                                            return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
                                                   (t->ne[0] == out->ne[0] || t->ne[0] == 1) &&
                                                   t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1;
                                        };
                                        auto is_main_act = [&](const ggml_tensor * t) {
                                            return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
                                                   ggml_are_same_shape(t, out);
                                        };
                                        const ggml_tensor * hb = (a1->src[0] == moe_out) ? a1->src[1]
                                                               : (a1->src[1] == moe_out ? a1->src[0] : nullptr);
                                        const ggml_tensor * hs = (m1->src[0] == a1) ? m1->src[1]
                                                               : (m1->src[1] == a1 ? m1->src[0] : nullptr);
                                        const ggml_tensor * r  = is_main_act(a2->src[0]) ? a2->src[0]
                                                               : (is_main_act(a2->src[1]) ? a2->src[1] : nullptr);
                                        const ggml_tensor * rb = (r == a2->src[0]) ? a2->src[1] : a2->src[0];
                                        const ggml_tensor * rs = (m2->src[0] == a2) ? m2->src[1]
                                                               : (m2->src[1] == a2 ? m2->src[0] : nullptr);
                                        if (hb && r && is_vec_param(hb) && is_vec_param(hs) && is_vec_param(rb) && is_vec_param(rs)) {
                                            int     idxs[26];
                                            ggml_op ops[26];
                                            int     n_all = 0;
                                            for (int p = 0; p < fb0.n_idxs; ++p) { idxs[n_all] = fb0.idxs[p]; ops[n_all] = fb0.ops[p]; ++n_all; }
                                            for (int p = 0; p < 7; ++p) {
                                                idxs[n_all] = fb0.next_i + p;
                                                ops [n_all] = cgraph->nodes[fb0.next_i + p]->op;
                                                ++n_all;
                                            }
                                            const int out_idx = fb0.next_i + 6;
                                            if (ggml_can_fuse_subgraph_ext(cgraph, idxs, n_all, ops, &out_idx, 1)) {
                                                if (ggml_cuda_op_flute_lut_mul_mat_id_down_w_res(
                                                        *cuda_ctx,
                                                        fb0.base, fb0.csr, fb0.bias, fb0.se_ids, fb0.se_w,
                                                        weights, hb, hs, r, rb, rs, out, fb0.add_ext)) {
                                                    i = fb0.next_i + 6;
                                                    continue;
                                                }
                                            }
                                        }
                                    }
                                }
                                // Single-projection FLUTE [+CSR] [+bias] + ADD ext (Tucker) [+SE] -> 1 fused kernel
                                if (fb0.add_ext != nullptr && fb0.n_idxs > 1) {
                                    const int out_idx = fb0.next_i - 1;
                                    if (ggml_can_fuse_subgraph_ext(cgraph, fb0.idxs, fb0.n_idxs, fb0.ops, &out_idx, 1) &&
                                        flute_out_no_overlap(fb0.out, fb0.csr, fb0.bias, fb0.se_ids, fb0.se_w) &&
                                        ggml_cuda_op_flute_lut_mul_mat_id_fused(
                                            *cuda_ctx, fb0.base, fb0.csr, fb0.bias, fb0.out, fb0.se_ids, fb0.se_w, fb0.add_ext)) {
                                        i = fb0.next_i - 1;
                                        continue;
                                    }
                                }
                            }
                        }

                        // Pattern 1-SE-a: FLUTE + CSR + ADD + RESHAPE(ids) + GET_ROWS(bias) + RESHAPE + ADD + SE bypass (contiguous ids)
                        if (i + 13 < cgraph->n_nodes &&
                            cgraph->nodes[i + 1]->op == GGML_OP_SPARSE_CSR_MUL_MAT_ID &&
                            cgraph->nodes[i + 2]->op == GGML_OP_ADD &&
                            cgraph->nodes[i + 3]->op == GGML_OP_RESHAPE &&
                            cgraph->nodes[i + 4]->op == GGML_OP_GET_ROWS &&
                            cgraph->nodes[i + 5]->op == GGML_OP_RESHAPE &&
                            cgraph->nodes[i + 6]->op == GGML_OP_ADD) {
                            const ggml_tensor * csr      = cgraph->nodes[i + 1];
                            const ggml_tensor * add1     = cgraph->nodes[i + 2];
                            const ggml_tensor * ids_flat = cgraph->nodes[i + 3];
                            const ggml_tensor * bias_sel = cgraph->nodes[i + 4];
                            const ggml_tensor * bias_3d  = cgraph->nodes[i + 5];
                            const ggml_tensor * add2     = cgraph->nodes[i + 6];
                            const bool p_ok =
                                ((add1->src[0] == node && add1->src[1] == csr) ||
                                 (add1->src[1] == node && add1->src[0] == csr)) &&
                                ids_flat->src[0] == node->src[4] &&
                                bias_sel->src[1] == ids_flat &&
                                bias_3d->src[0]  == bias_sel &&
                                ((add2->src[0] == add1 && add2->src[1] == bias_3d) ||
                                 (add2->src[1] == add1 && add2->src[0] == bias_3d));
                            if (p_ok) {
                                const int idxs6[6] = { i + 0, i + 1, i + 2, i + 4, i + 5, i + 6 };
                                static const ggml_op ops6[6] = {
                                    GGML_OP_FLUTE_LUT_MUL_MAT_ID, GGML_OP_SPARSE_CSR_MUL_MAT_ID, GGML_OP_ADD,
                                    GGML_OP_GET_ROWS, GGML_OP_RESHAPE, GGML_OP_ADD,
                                };
                                if (try_fuse_flute_with_se(i + 7, add2, csr, bias_sel->src[0], idxs6, ops6, 6)) {
                                    i += 13;
                                    continue;
                                }
                            }
                        }
                        // Pattern 1-SE-a-strided: FLUTE + CSR + ADD + CONT(ids) + RESHAPE(ids_c) + GET_ROWS(bias) + RESHAPE + ADD + SE bypass
                        if (i + 14 < cgraph->n_nodes &&
                            cgraph->nodes[i + 1]->op == GGML_OP_SPARSE_CSR_MUL_MAT_ID &&
                            cgraph->nodes[i + 2]->op == GGML_OP_ADD &&
                            cgraph->nodes[i + 3]->op == GGML_OP_CONT &&
                            cgraph->nodes[i + 4]->op == GGML_OP_RESHAPE &&
                            cgraph->nodes[i + 5]->op == GGML_OP_GET_ROWS &&
                            cgraph->nodes[i + 6]->op == GGML_OP_RESHAPE &&
                            cgraph->nodes[i + 7]->op == GGML_OP_ADD) {
                            const ggml_tensor * csr      = cgraph->nodes[i + 1];
                            const ggml_tensor * add1     = cgraph->nodes[i + 2];
                            const ggml_tensor * ids_c    = cgraph->nodes[i + 3];
                            const ggml_tensor * ids_flat = cgraph->nodes[i + 4];
                            const ggml_tensor * bias_sel = cgraph->nodes[i + 5];
                            const ggml_tensor * bias_3d  = cgraph->nodes[i + 6];
                            const ggml_tensor * add2     = cgraph->nodes[i + 7];
                            const bool p_ok =
                                ((add1->src[0] == node && add1->src[1] == csr) ||
                                 (add1->src[1] == node && add1->src[0] == csr)) &&
                                ids_c->src[0]    == node->src[4] &&
                                ids_flat->src[0] == ids_c &&
                                bias_sel->src[1] == ids_flat &&
                                bias_3d->src[0]  == bias_sel &&
                                ((add2->src[0] == add1 && add2->src[1] == bias_3d) ||
                                 (add2->src[1] == add1 && add2->src[0] == bias_3d));
                            if (p_ok) {
                                const int idxs8[8] = { i + 0, i + 1, i + 2, i + 3, i + 4, i + 5, i + 6, i + 7 };
                                static const ggml_op ops8[8] = {
                                    GGML_OP_FLUTE_LUT_MUL_MAT_ID, GGML_OP_SPARSE_CSR_MUL_MAT_ID, GGML_OP_ADD,
                                    GGML_OP_CONT, GGML_OP_RESHAPE, GGML_OP_GET_ROWS, GGML_OP_RESHAPE, GGML_OP_ADD,
                                };
                                if (try_fuse_flute_with_se(i + 8, add2, csr, bias_sel->src[0], idxs8, ops8, 8)) {
                                    i += 14;
                                    continue;
                                }
                            }
                        }
                        // Pattern 1-SE-b: FLUTE + CSR + ADD + SE bypass (no bias)
                        if (i + 9 < cgraph->n_nodes &&
                            cgraph->nodes[i + 1]->op == GGML_OP_SPARSE_CSR_MUL_MAT_ID &&
                            cgraph->nodes[i + 2]->op == GGML_OP_ADD &&
                            cgraph->nodes[i + 3]->op == GGML_OP_SUPER_EXPERT_ROUTE) {
                            const ggml_tensor * csr  = cgraph->nodes[i + 1];
                            const ggml_tensor * add1 = cgraph->nodes[i + 2];
                            const bool p_ok =
                                ((add1->src[0] == node && add1->src[1] == csr) ||
                                 (add1->src[1] == node && add1->src[0] == csr));
                            if (p_ok) {
                                const int idxs3[3] = { i + 0, i + 1, i + 2 };
                                static const ggml_op ops3[3] = {
                                    GGML_OP_FLUTE_LUT_MUL_MAT_ID, GGML_OP_SPARSE_CSR_MUL_MAT_ID, GGML_OP_ADD,
                                };
                                if (try_fuse_flute_with_se(i + 3, add1, csr, nullptr, idxs3, ops3, 3)) {
                                    i += 9;
                                    continue;
                                }
                            }
                        }
                        // Pattern 1-SE-c: FLUTE + RESHAPE(ids) + GET_ROWS(bias) + RESHAPE + ADD + SE bypass (contiguous ids)
                        if (i + 11 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_RESHAPE &&
                            cgraph->nodes[i + 2]->op == GGML_OP_GET_ROWS &&
                            cgraph->nodes[i + 3]->op == GGML_OP_RESHAPE &&
                            cgraph->nodes[i + 4]->op == GGML_OP_ADD) {
                            const ggml_tensor * ids_flat = cgraph->nodes[i + 1];
                            const ggml_tensor * bias_sel = cgraph->nodes[i + 2];
                            const ggml_tensor * bias_3d  = cgraph->nodes[i + 3];
                            const ggml_tensor * add1     = cgraph->nodes[i + 4];
                            const bool p_ok =
                                ids_flat->src[0] == node->src[4] &&
                                bias_sel->src[1] == ids_flat &&
                                bias_3d->src[0]  == bias_sel &&
                                ((add1->src[0] == node && add1->src[1] == bias_3d) ||
                                 (add1->src[1] == node && add1->src[0] == bias_3d));
                            if (p_ok) {
                                const int idxs4[4] = { i + 0, i + 2, i + 3, i + 4 };
                                static const ggml_op ops4[4] = {
                                    GGML_OP_FLUTE_LUT_MUL_MAT_ID, GGML_OP_GET_ROWS, GGML_OP_RESHAPE, GGML_OP_ADD,
                                };
                                if (try_fuse_flute_with_se(i + 5, add1, nullptr, bias_sel->src[0], idxs4, ops4, 4)) {
                                    i += 11;
                                    continue;
                                }
                            }
                        }
                        // Pattern 1-SE-d: FLUTE + CONT(ids) + RESHAPE(ids_c) + GET_ROWS(bias) + RESHAPE + ADD + SE bypass (strided ids)
                        if (i + 12 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_CONT &&
                            cgraph->nodes[i + 2]->op == GGML_OP_RESHAPE &&
                            cgraph->nodes[i + 3]->op == GGML_OP_GET_ROWS &&
                            cgraph->nodes[i + 4]->op == GGML_OP_RESHAPE &&
                            cgraph->nodes[i + 5]->op == GGML_OP_ADD) {
                            const ggml_tensor * ids_c    = cgraph->nodes[i + 1];
                            const ggml_tensor * ids_flat = cgraph->nodes[i + 2];
                            const ggml_tensor * bias_sel = cgraph->nodes[i + 3];
                            const ggml_tensor * bias_3d  = cgraph->nodes[i + 4];
                            const ggml_tensor * add1     = cgraph->nodes[i + 5];
                            const bool p_ok =
                                ids_c->src[0]    == node->src[4] &&
                                ids_flat->src[0] == ids_c &&
                                bias_sel->src[1] == ids_flat &&
                                bias_3d->src[0]  == bias_sel &&
                                ((add1->src[0] == node && add1->src[1] == bias_3d) ||
                                 (add1->src[1] == node && add1->src[0] == bias_3d));
                            if (p_ok) {
                                const int idxs6[6] = { i + 0, i + 1, i + 2, i + 3, i + 4, i + 5 };
                                static const ggml_op ops6[6] = {
                                    GGML_OP_FLUTE_LUT_MUL_MAT_ID, GGML_OP_CONT, GGML_OP_RESHAPE, GGML_OP_GET_ROWS, GGML_OP_RESHAPE, GGML_OP_ADD,
                                };
                                if (try_fuse_flute_with_se(i + 6, add1, nullptr, bias_sel->src[0], idxs6, ops6, 6)) {
                                    i += 12;
                                    continue;
                                }
                            }
                        }
                        // Pattern 1-SE-plain: FLUTE + SE bypass (no bias, no CSR)
                        if (i + 7 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_SUPER_EXPERT_ROUTE) {
                            const int idxs1[1] = { i + 0 };
                            static const ggml_op ops1[1] = { GGML_OP_FLUTE_LUT_MUL_MAT_ID };
                            if (try_fuse_flute_with_se(i + 1, node, nullptr, nullptr, idxs1, ops1, 1)) {
                                i += 7;
                                continue;
                            }
                        }

                        // Pattern 1a: FLUTE + CSR + ADD + RESHAPE(ids) + GET_ROWS(bias) + RESHAPE + ADD (contiguous ids)
                        if (i + 6 < cgraph->n_nodes && cgraph->nodes[i + 3]->op == GGML_OP_RESHAPE) {
                            const int idxs6[6] = { i + 0, i + 1, i + 2, i + 4, i + 5, i + 6 };
                            static const ggml_op ops6[6] = {
                                GGML_OP_FLUTE_LUT_MUL_MAT_ID,
                                GGML_OP_SPARSE_CSR_MUL_MAT_ID,
                                GGML_OP_ADD,
                                GGML_OP_GET_ROWS,
                                GGML_OP_RESHAPE,
                                GGML_OP_ADD,
                            };
                            const int out6 = i + 6;
                            if (ggml_can_fuse_subgraph_ext(cgraph, idxs6, 6, ops6, &out6, 1)) {
                                const ggml_tensor * flute    = cgraph->nodes[i + 0];
                                const ggml_tensor * csr      = cgraph->nodes[i + 1];
                                const ggml_tensor * add1     = cgraph->nodes[i + 2];
                                const ggml_tensor * ids_flat = cgraph->nodes[i + 3];
                                const ggml_tensor * bias_sel = cgraph->nodes[i + 4];
                                const ggml_tensor * bias_3d  = cgraph->nodes[i + 5];
                                ggml_tensor       * add2     = cgraph->nodes[i + 6];
                                const bool edges_ok =
                                    ((add1->src[0] == flute && add1->src[1] == csr) ||
                                     (add1->src[1] == flute && add1->src[0] == csr)) &&
                                    ids_flat->src[0] == flute->src[4] &&
                                    bias_sel->src[1] == ids_flat &&
                                    bias_3d->src[0]  == bias_sel &&
                                    ((add2->src[0] == add1 && add2->src[1] == bias_3d) ||
                                     (add2->src[1] == add1 && add2->src[0] == bias_3d)) &&
                                    flute_out_no_overlap(add2, csr, bias_sel->src[0], nullptr, nullptr);
                                if (edges_ok && ggml_cuda_op_flute_lut_mul_mat_id_fused(*cuda_ctx, flute, csr, bias_sel->src[0], add2)) {
                                    i += 6;
                                    continue;
                                }
                            }
                        }
                        // Pattern 1a-strided: FLUTE + CSR + ADD + CONT(ids) + RESHAPE(ids_c) + GET_ROWS(bias) + RESHAPE + ADD
                        if (i + 7 < cgraph->n_nodes && cgraph->nodes[i + 3]->op == GGML_OP_CONT) {
                            static const ggml_op ops8f[8] = {
                                GGML_OP_FLUTE_LUT_MUL_MAT_ID,
                                GGML_OP_SPARSE_CSR_MUL_MAT_ID,
                                GGML_OP_ADD,
                                GGML_OP_CONT,
                                GGML_OP_RESHAPE,
                                GGML_OP_GET_ROWS,
                                GGML_OP_RESHAPE,
                                GGML_OP_ADD,
                            };
                            const int out8f = i + 7;
                            if (ggml_can_fuse_subgraph(cgraph, i, 8, ops8f, &out8f, 1)) {
                                const ggml_tensor * flute    = cgraph->nodes[i + 0];
                                const ggml_tensor * csr      = cgraph->nodes[i + 1];
                                const ggml_tensor * add1     = cgraph->nodes[i + 2];
                                const ggml_tensor * ids_c    = cgraph->nodes[i + 3];
                                const ggml_tensor * ids_flat = cgraph->nodes[i + 4];
                                const ggml_tensor * bias_sel = cgraph->nodes[i + 5];
                                const ggml_tensor * bias_3d  = cgraph->nodes[i + 6];
                                ggml_tensor       * add2     = cgraph->nodes[i + 7];
                                const bool edges_ok =
                                    ((add1->src[0] == flute && add1->src[1] == csr) ||
                                     (add1->src[1] == flute && add1->src[0] == csr)) &&
                                    ids_c->src[0]    == flute->src[4] &&
                                    ids_flat->src[0] == ids_c &&
                                    bias_sel->src[1] == ids_flat &&
                                    bias_3d->src[0]  == bias_sel &&
                                    ((add2->src[0] == add1 && add2->src[1] == bias_3d) ||
                                     (add2->src[1] == add1 && add2->src[0] == bias_3d)) &&
                                    flute_out_no_overlap(add2, csr, bias_sel->src[0], nullptr, nullptr);
                                if (edges_ok && ggml_cuda_op_flute_lut_mul_mat_id_fused(*cuda_ctx, flute, csr, bias_sel->src[0], add2)) {
                                    i += 7;
                                    continue;
                                }
                            }
                        }
                        // Pattern 1b: FLUTE + CSR + ADD
                        if (i + 2 < cgraph->n_nodes) {
                            static const ggml_op ops3[3] = {
                                GGML_OP_FLUTE_LUT_MUL_MAT_ID,
                                GGML_OP_SPARSE_CSR_MUL_MAT_ID,
                                GGML_OP_ADD,
                            };
                            const int out3 = i + 2;
                            if (ggml_can_fuse_subgraph(cgraph, i, 3, ops3, &out3, 1)) {
                                const ggml_tensor * flute = cgraph->nodes[i + 0];
                                const ggml_tensor * csr   = cgraph->nodes[i + 1];
                                ggml_tensor       * add1  = cgraph->nodes[i + 2];
                                const bool edges_ok =
                                    ((add1->src[0] == flute && add1->src[1] == csr) ||
                                     (add1->src[1] == flute && add1->src[0] == csr)) &&
                                    flute_out_no_overlap(add1, csr, nullptr, nullptr, nullptr);
                                if (edges_ok && ggml_cuda_op_flute_lut_mul_mat_id_fused(*cuda_ctx, flute, csr, nullptr, add1)) {
                                    i += 2;
                                    continue;
                                }
                            }
                        }
                        // Pattern 1c: FLUTE + CONT(ids) + RESHAPE(ids_c) + GET_ROWS(bias) + RESHAPE + ADD (strided ids, no CSR)
                        if (i + 5 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_CONT) {
                            static const ggml_op ops6f[6] = {
                                GGML_OP_FLUTE_LUT_MUL_MAT_ID,
                                GGML_OP_CONT,
                                GGML_OP_RESHAPE,
                                GGML_OP_GET_ROWS,
                                GGML_OP_RESHAPE,
                                GGML_OP_ADD,
                            };
                            const int out6f = i + 5;
                            if (ggml_can_fuse_subgraph(cgraph, i, 6, ops6f, &out6f, 1)) {
                                const ggml_tensor * flute    = cgraph->nodes[i + 0];
                                const ggml_tensor * ids_c    = cgraph->nodes[i + 1];
                                const ggml_tensor * ids_flat = cgraph->nodes[i + 2];
                                const ggml_tensor * bias_sel = cgraph->nodes[i + 3];
                                const ggml_tensor * bias_3d  = cgraph->nodes[i + 4];
                                ggml_tensor       * add1     = cgraph->nodes[i + 5];
                                const bool edges_ok =
                                    ids_c->src[0]    == flute->src[4] &&
                                    ids_flat->src[0] == ids_c &&
                                    bias_sel->src[1] == ids_flat &&
                                    bias_3d->src[0]  == bias_sel &&
                                    ((add1->src[0] == flute && add1->src[1] == bias_3d) ||
                                     (add1->src[1] == flute && add1->src[0] == bias_3d)) &&
                                    flute_out_no_overlap(add1, nullptr, bias_sel->src[0], nullptr, nullptr);
                                if (edges_ok && ggml_cuda_op_flute_lut_mul_mat_id_fused(*cuda_ctx, flute, nullptr, bias_sel->src[0], add1)) {
                                    i += 5;
                                    continue;
                                }
                            }
                        }
                        // Pattern 1d: FLUTE + RESHAPE(ids) + GET_ROWS(bias) + RESHAPE + ADD (contiguous ids, no CSR)
                        if (i + 4 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_RESHAPE) {
                            const int idxs4[4] = { i + 0, i + 2, i + 3, i + 4 };
                            static const ggml_op ops4f[4] = {
                                GGML_OP_FLUTE_LUT_MUL_MAT_ID,
                                GGML_OP_GET_ROWS,
                                GGML_OP_RESHAPE,
                                GGML_OP_ADD,
                            };
                            const int out4f = i + 4;
                            if (ggml_can_fuse_subgraph_ext(cgraph, idxs4, 4, ops4f, &out4f, 1)) {
                                const ggml_tensor * flute    = cgraph->nodes[i + 0];
                                const ggml_tensor * ids_flat = cgraph->nodes[i + 1];
                                const ggml_tensor * bias_sel = cgraph->nodes[i + 2];
                                const ggml_tensor * bias_3d  = cgraph->nodes[i + 3];
                                ggml_tensor       * add1     = cgraph->nodes[i + 4];
                                const bool edges_ok =
                                    ids_flat->src[0] == flute->src[4] &&
                                    bias_sel->src[1] == ids_flat &&
                                    bias_3d->src[0]  == bias_sel &&
                                    ((add1->src[0] == flute && add1->src[1] == bias_3d) ||
                                     (add1->src[1] == flute && add1->src[0] == bias_3d)) &&
                                    flute_out_no_overlap(add1, nullptr, bias_sel->src[0], nullptr, nullptr);
                                if (edges_ok && ggml_cuda_op_flute_lut_mul_mat_id_fused(*cuda_ctx, flute, nullptr, bias_sel->src[0], add1)) {
                                    i += 4;
                                    continue;
                                }
                            }
                        }
                    }

                    // Fused Inkling bs=1 Q/rel_states/K->cache/V->cache post-projection prep (31-33 nodes -> 1 kernel)
                    if (node->op == GGML_OP_MUL && node->ne[0] == 128 && node->ne[2] == 1 && node->ne[3] == 1 &&
                        i + 28 < cgraph->n_nodes &&
                        cgraph->nodes[i + 1]->op == GGML_OP_SQR &&
                        cgraph->nodes[i + 2]->op == GGML_OP_SUM_ROWS &&
                        cgraph->nodes[i + 3]->op == GGML_OP_SQRT &&
                        cgraph->nodes[i + 4]->op == GGML_OP_SCALE &&
                        cgraph->nodes[i + 5]->op == GGML_OP_CLAMP &&
                        cgraph->nodes[i + 6]->op == GGML_OP_DIV) {
                        auto parse_scaled_l2 = [&](int start,
                                                   const ggml_tensor * & x_in,
                                                   const ggml_tensor * & w_sc,
                                                   float & sc, float & sb, float & cmin, float & cmax,
                                                   const ggml_tensor * & ls_in,
                                                   ggml_tensor * & out_t,
                                                   int & next_idx) -> bool {
                            if (start + 6 >= cgraph->n_nodes) {
                                return false;
                            }
                            const ggml_tensor * mul_n   = cgraph->nodes[start + 0];
                            const ggml_tensor * sqr_n   = cgraph->nodes[start + 1];
                            const ggml_tensor * sum_n   = cgraph->nodes[start + 2];
                            const ggml_tensor * sqrt_n  = cgraph->nodes[start + 3];
                            const ggml_tensor * scale_n = cgraph->nodes[start + 4];
                            const ggml_tensor * clamp_n = cgraph->nodes[start + 5];
                            ggml_tensor       * div_n   = cgraph->nodes[start + 6];
                            if (!(mul_n->op == GGML_OP_MUL && sqr_n->op == GGML_OP_SQR &&
                                  sum_n->op == GGML_OP_SUM_ROWS && sqrt_n->op == GGML_OP_SQRT &&
                                  scale_n->op == GGML_OP_SCALE && clamp_n->op == GGML_OP_CLAMP &&
                                  div_n->op == GGML_OP_DIV &&
                                  sqr_n->src[0] == mul_n && sum_n->src[0] == sqr_n &&
                                  sqrt_n->src[0] == sum_n && scale_n->src[0] == sqrt_n &&
                                  clamp_n->src[0] == scale_n && div_n->src[0] == mul_n && div_n->src[1] == clamp_n)) {
                                return false;
                            }
                            int len = 7;
                            ls_in = nullptr;
                            out_t = div_n;
                            if (start + 7 < cgraph->n_nodes && cgraph->nodes[start + 7]->op == GGML_OP_MUL) {
                                ggml_tensor * ls_mul = cgraph->nodes[start + 7];
                                if (ls_mul->src[0] == div_n && ggml_nelements(ls_mul->src[1]) == 1) {
                                    ls_in = ls_mul->src[1];
                                    out_t = ls_mul;
                                    len   = 8;
                                } else if (ls_mul->src[1] == div_n && ggml_nelements(ls_mul->src[0]) == 1) {
                                    ls_in = ls_mul->src[0];
                                    out_t = ls_mul;
                                    len   = 8;
                                }
                            }
                            static const ggml_op ops8[8] = {
                                GGML_OP_MUL, GGML_OP_SQR, GGML_OP_SUM_ROWS, GGML_OP_SQRT,
                                GGML_OP_SCALE, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_MUL,
                            };
                            const int out_i = start + len - 1;
                            if (!ggml_can_fuse_subgraph(cgraph, start, len, ops8, &out_i, 1)) {
                                return false;
                            }
                            x_in     = mul_n->src[0];
                            w_sc     = mul_n->src[1];
                            sc       = ggml_get_op_params_f32(scale_n, 0);
                            sb       = ggml_get_op_params_f32(scale_n, 1);
                            cmin     = ggml_get_op_params_f32(clamp_n, 0);
                            cmax     = ggml_get_op_params_f32(clamp_n, 1);
                            next_idx = start + len;
                            return true;
                        };

                        const ggml_tensor * q_in = nullptr, * q_w = nullptr, * q_ls = nullptr;
                        ggml_tensor * q_out = nullptr;
                        float q_sc = 0, q_sb = 0, q_cmin = 0, q_cmax = 0;
                        int p = i;
                        if (parse_scaled_l2(p, q_in, q_w, q_sc, q_sb, q_cmin, q_cmax, q_ls, q_out, p)) {
                            if (p < cgraph->n_nodes && cgraph->nodes[p]->op == GGML_OP_RESHAPE) {
                                ++p;
                            }
                            const ggml_tensor * r_in = nullptr, * r_w = nullptr, * r_ls = nullptr;
                            ggml_tensor * r_out = nullptr;
                            float r_sc = 0, r_sb = 0, r_cmin = 0, r_cmax = 0;
                            if (parse_scaled_l2(p, r_in, r_w, r_sc, r_sb, r_cmin, r_cmax, r_ls, r_out, p)) {
                                if (p < cgraph->n_nodes && cgraph->nodes[p]->op == GGML_OP_RESHAPE) {
                                    ++p;
                                }
                                // K chain: SQR..DIV + VIEW + SET_ROWS
                                if (p + 7 < cgraph->n_nodes &&
                                    cgraph->nodes[p + 0]->op == GGML_OP_SQR &&
                                    cgraph->nodes[p + 1]->op == GGML_OP_SUM_ROWS &&
                                    cgraph->nodes[p + 2]->op == GGML_OP_SQRT &&
                                    cgraph->nodes[p + 3]->op == GGML_OP_SCALE &&
                                    cgraph->nodes[p + 4]->op == GGML_OP_CLAMP &&
                                    cgraph->nodes[p + 5]->op == GGML_OP_DIV &&
                                    cgraph->nodes[p + 6]->op == GGML_OP_VIEW &&
                                    cgraph->nodes[p + 7]->op == GGML_OP_SET_ROWS) {
                                    static const ggml_op ops_k[8] = {
                                        GGML_OP_SQR, GGML_OP_SUM_ROWS, GGML_OP_SQRT, GGML_OP_SCALE,
                                        GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_VIEW, GGML_OP_SET_ROWS,
                                    };
                                    const int out_k = p + 7;
                                    const ggml_tensor * k_sqr   = cgraph->nodes[p + 0];
                                    const ggml_tensor * k_sum   = cgraph->nodes[p + 1];
                                    const ggml_tensor * k_sqrt  = cgraph->nodes[p + 2];
                                    const ggml_tensor * k_scale = cgraph->nodes[p + 3];
                                    const ggml_tensor * k_clamp = cgraph->nodes[p + 4];
                                    const ggml_tensor * k_div   = cgraph->nodes[p + 5];
                                    const ggml_tensor * k_view  = cgraph->nodes[p + 6];
                                    ggml_tensor       * k_set   = cgraph->nodes[p + 7];
                                    const bool k_ok =
                                        k_sum->src[0] == k_sqr && k_sqrt->src[0] == k_sum &&
                                        k_scale->src[0] == k_sqrt && k_clamp->src[0] == k_scale &&
                                        k_div->src[0] == k_sqr->src[0] && k_div->src[1] == k_clamp &&
                                        k_view->src[0] == k_div && k_set->src[0] == k_view &&
                                        ggml_can_fuse_subgraph(cgraph, p, 8, ops_k, &out_k, 1);
                                    if (k_ok) {
                                        const ggml_tensor * k_in = k_sqr->src[0];
                                        if (k_in->op == GGML_OP_RESHAPE) {
                                            k_in = k_in->src[0];
                                        }
                                        const float k_sc   = ggml_get_op_params_f32(k_scale, 0);
                                        const float k_sb   = ggml_get_op_params_f32(k_scale, 1);
                                        const float k_cmin = ggml_get_op_params_f32(k_clamp, 0);
                                        const float k_cmax = ggml_get_op_params_f32(k_clamp, 1);
                                        p += 8;
                                        if (p < cgraph->n_nodes && cgraph->nodes[p]->op == GGML_OP_RESHAPE) {
                                            ++p;
                                        }
                                        // V chain: RMS_NORM + 1..3 RESHAPE/VIEW + SET_ROWS
                                        if (p + 2 < cgraph->n_nodes && cgraph->nodes[p]->op == GGML_OP_RMS_NORM) {
                                            const int v_start = p;
                                            const ggml_tensor * v_rms = cgraph->nodes[p];
                                            int v_end = p + 1;
                                            while (v_end < cgraph->n_nodes && v_end <= v_start + 4 &&
                                                   (cgraph->nodes[v_end]->op == GGML_OP_RESHAPE ||
                                                    cgraph->nodes[v_end]->op == GGML_OP_VIEW)) {
                                                ++v_end;
                                            }
                                            if (v_end < cgraph->n_nodes && cgraph->nodes[v_end]->op == GGML_OP_SET_ROWS) {
                                                ggml_tensor * v_set = cgraph->nodes[v_end];
                                                // Verify v_set->src[0] chains back to v_rms via RESHAPE/VIEW
                                                const ggml_tensor * vc = v_set->src[0];
                                                int hops = 0;
                                                while (vc != nullptr && vc != v_rms && hops < 4 &&
                                                       (vc->op == GGML_OP_RESHAPE || vc->op == GGML_OP_VIEW)) {
                                                    vc = vc->src[0];
                                                    ++hops;
                                                }
                                                if (vc == v_rms) {
                                                    int     v_idxs_arr[8];
                                                    ggml_op v_ops_arr[8];
                                                    int     v_nsub = 0;
                                                    for (int k = v_start; k <= v_end; ++k) {
                                                        // Skip v_view = RESHAPE(v_cache) if it is src[2] of v_set
                                                        if (k > v_start && k < v_end && cgraph->nodes[k] == v_set->src[2]) {
                                                            continue;
                                                        }
                                                        v_idxs_arr[v_nsub] = k;
                                                        v_ops_arr[v_nsub]  = cgraph->nodes[k]->op;
                                                        ++v_nsub;
                                                    }
                                                    if (ggml_can_fuse_subgraph_ext(cgraph, v_idxs_arr, v_nsub, v_ops_arr, &v_end, 1)) {
                                                        const ggml_tensor * v_in = v_rms->src[0];
                                                        if (v_in->op == GGML_OP_RESHAPE) {
                                                            v_in = v_in->src[0];
                                                        }
                                                        const float v_eps = ggml_get_op_params_f32(v_rms, 0);
                                                        if (ggml_cuda_op_inkling_qkv_prep_bs1(
                                                                *cuda_ctx,
                                                                q_in, q_w, q_sc, q_sb, q_cmin, q_cmax, q_ls, q_out,
                                                                r_in, r_w, r_sc, r_sb, r_cmin, r_cmax, r_ls, r_out,
                                                                k_in, k_sc, k_sb, k_cmin, k_cmax, k_set->src[1], k_set->src[2],
                                                                v_in, v_eps, v_set->src[1], v_set->src[2])) {
                                                            i = v_end;
                                                            continue;
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if (node->op == GGML_OP_MUL && i + 6 < cgraph->n_nodes &&
                        cgraph->nodes[i + 1]->op == GGML_OP_SQR &&
                        cgraph->nodes[i + 2]->op == GGML_OP_SUM_ROWS &&
                        cgraph->nodes[i + 3]->op == GGML_OP_SQRT &&
                        cgraph->nodes[i + 4]->op == GGML_OP_SCALE &&
                        cgraph->nodes[i + 5]->op == GGML_OP_CLAMP &&
                        cgraph->nodes[i + 6]->op == GGML_OP_DIV) {
                        static const ggml_op ops7[7] = {
                            GGML_OP_MUL, GGML_OP_SQR, GGML_OP_SUM_ROWS,
                            GGML_OP_SQRT, GGML_OP_SCALE, GGML_OP_CLAMP, GGML_OP_DIV,
                        };
                        const int out7 = i + 6;
                        if (ggml_can_fuse_subgraph(cgraph, i, 7, ops7, &out7, 1)) {
                            const ggml_tensor * mul_n   = cgraph->nodes[i + 0];
                            const ggml_tensor * sqr_n   = cgraph->nodes[i + 1];
                            const ggml_tensor * sum_n   = cgraph->nodes[i + 2];
                            const ggml_tensor * sqrt_n  = cgraph->nodes[i + 3];
                            const ggml_tensor * scale_n = cgraph->nodes[i + 4];
                            const ggml_tensor * clamp_n = cgraph->nodes[i + 5];
                            ggml_tensor       * div_n   = cgraph->nodes[i + 6];
                            const bool ok =
                                sqr_n->src[0]   == mul_n &&
                                sum_n->src[0]   == sqr_n &&
                                sqrt_n->src[0]  == sum_n &&
                                scale_n->src[0] == sqrt_n &&
                                clamp_n->src[0] == scale_n &&
                                div_n->src[0]   == mul_n &&
                                div_n->src[1]   == clamp_n;
                            if (ok) {
                                const float sc   = ggml_get_op_params_f32(scale_n, 0);
                                const float sb   = ggml_get_op_params_f32(scale_n, 1);
                                const float cmin = ggml_get_op_params_f32(clamp_n, 0);
                                const float cmax = ggml_get_op_params_f32(clamp_n, 1);
                                if (ggml_cuda_op_l2_clip(*cuda_ctx, mul_n->src[0], mul_n->src[1], sc, sb, cmin, cmax, div_n)) {
                                    i += 6;
                                    continue;
                                }
                            }
                        }
                    }

                    if (node->op == GGML_OP_SQR && i + 5 < cgraph->n_nodes &&
                        cgraph->nodes[i + 1]->op == GGML_OP_SUM_ROWS &&
                        cgraph->nodes[i + 2]->op == GGML_OP_SQRT &&
                        cgraph->nodes[i + 3]->op == GGML_OP_SCALE &&
                        cgraph->nodes[i + 4]->op == GGML_OP_CLAMP &&
                        cgraph->nodes[i + 5]->op == GGML_OP_DIV) {
                        static const ggml_op ops6[6] = {
                            GGML_OP_SQR, GGML_OP_SUM_ROWS, GGML_OP_SQRT,
                            GGML_OP_SCALE, GGML_OP_CLAMP, GGML_OP_DIV,
                        };
                        const int out6 = i + 5;
                        if (ggml_can_fuse_subgraph(cgraph, i, 6, ops6, &out6, 1)) {
                            const ggml_tensor * sqr_n   = cgraph->nodes[i + 0];
                            const ggml_tensor * sum_n   = cgraph->nodes[i + 1];
                            const ggml_tensor * sqrt_n  = cgraph->nodes[i + 2];
                            const ggml_tensor * scale_n = cgraph->nodes[i + 3];
                            const ggml_tensor * clamp_n = cgraph->nodes[i + 4];
                            ggml_tensor       * div_n   = cgraph->nodes[i + 5];
                            const bool ok =
                                sum_n->src[0]   == sqr_n &&
                                sqrt_n->src[0]  == sum_n &&
                                scale_n->src[0] == sqrt_n &&
                                clamp_n->src[0] == scale_n &&
                                div_n->src[0]   == sqr_n->src[0] &&
                                div_n->src[1]   == clamp_n;
                            if (ok) {
                                const float sc   = ggml_get_op_params_f32(scale_n, 0);
                                const float sb   = ggml_get_op_params_f32(scale_n, 1);
                                const float cmin = ggml_get_op_params_f32(clamp_n, 0);
                                const float cmax = ggml_get_op_params_f32(clamp_n, 1);
                                if (ggml_cuda_op_l2_clip(*cuda_ctx, sqr_n->src[0], nullptr, sc, sb, cmin, cmax, div_n)) {
                                    i += 5;
                                    continue;
                                }
                            }
                        }
                    }

                    // Fused Inkling2LoopMessageGate M1: dual RMSNorm + concat0 + w_down matvec (4 nodes -> 1 kernel)
                    if (node->op == GGML_OP_RMS_NORM && i + 3 < cgraph->n_nodes &&
                        cgraph->nodes[i + 1]->op == GGML_OP_RMS_NORM &&
                        cgraph->nodes[i + 2]->op == GGML_OP_CONCAT &&
                        cgraph->nodes[i + 3]->op == GGML_OP_MUL_MAT) {
                        static const ggml_op ops4[4] = {
                            GGML_OP_RMS_NORM, GGML_OP_RMS_NORM, GGML_OP_CONCAT, GGML_OP_MUL_MAT,
                        };
                        const int out4 = i + 3;
                        if (ggml_can_fuse_subgraph(cgraph, i, 4, ops4, &out4, 1)) {
                            const ggml_tensor * n0  = cgraph->nodes[i + 0];
                            const ggml_tensor * n1  = cgraph->nodes[i + 1];
                            const ggml_tensor * cat = cgraph->nodes[i + 2];
                            ggml_tensor       * low = cgraph->nodes[i + 3];
                            const int32_t dim = ggml_get_op_params_i32(cat, 0);
                            if (dim == 0 && cat->src[0] == n0 && cat->src[1] == n1 && low->src[1] == cat) {
                                const float eps0 = ggml_get_op_params_f32(n0, 0);
                                const float eps1 = ggml_get_op_params_f32(n1, 0);
                                if (ggml_cuda_op_inkling_msg_down(*cuda_ctx, n0->src[0], eps0, n1->src[0], eps1, low->src[0], low)) {
                                    i += 3;
                                    continue;
                                }
                            }
                        }
                    }

                    if (node->op == GGML_OP_RMS_NORM && i + 2 < cgraph->n_nodes &&
                        cgraph->nodes[i + 1]->op == GGML_OP_RMS_NORM &&
                        cgraph->nodes[i + 2]->op == GGML_OP_CONCAT) {
                        static const ggml_op ops3[3] = {
                            GGML_OP_RMS_NORM, GGML_OP_RMS_NORM, GGML_OP_CONCAT,
                        };
                        const int out3 = i + 2;
                        if (ggml_can_fuse_subgraph(cgraph, i, 3, ops3, &out3, 1)) {
                            const ggml_tensor * n0  = cgraph->nodes[i + 0];
                            const ggml_tensor * n1  = cgraph->nodes[i + 1];
                            ggml_tensor       * cat = cgraph->nodes[i + 2];
                            const int32_t dim = ggml_get_op_params_i32(cat, 0);
                            if (dim == 0 && cat->src[0] == n0 && cat->src[1] == n1) {
                                const float eps0 = ggml_get_op_params_f32(n0, 0);
                                const float eps1 = ggml_get_op_params_f32(n1, 0);
                                if (ggml_cuda_op_dual_rms_norm_concat0(*cuda_ctx, n0->src[0], eps0, n1->src[0], eps1, cat)) {
                                    i += 2;
                                    continue;
                                }
                            }
                        }
                    }

                    // Fused Inkling2LoopMessageGate M2: w_fg + w_mg matvecs + gate update (8 nodes -> 1 kernel)
                    if (node->op == GGML_OP_MUL_MAT && i + 7 < cgraph->n_nodes &&
                        cgraph->nodes[i + 1]->op == GGML_OP_MUL_MAT &&
                        cgraph->nodes[i + 2]->op == GGML_OP_UNARY &&
                        cgraph->nodes[i + 3]->op == GGML_OP_MUL &&
                        cgraph->nodes[i + 4]->op == GGML_OP_SUB &&
                        cgraph->nodes[i + 5]->op == GGML_OP_UNARY &&
                        cgraph->nodes[i + 6]->op == GGML_OP_MUL &&
                        cgraph->nodes[i + 7]->op == GGML_OP_ADD) {
                        static const ggml_op ops8[8] = {
                            GGML_OP_MUL_MAT, GGML_OP_MUL_MAT,
                            GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_SUB,
                            GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD,
                        };
                        const int out8 = i + 7;
                        if (ggml_can_fuse_subgraph(cgraph, i, 8, ops8, &out8, 1)) {
                            const ggml_tensor * fg_mm = cgraph->nodes[i + 0];
                            const ggml_tensor * mg_mm = cgraph->nodes[i + 1];
                            const ggml_tensor * fg_n  = cgraph->nodes[i + 2];
                            const ggml_tensor * m1    = cgraph->nodes[i + 3];
                            const ggml_tensor * s1    = cgraph->nodes[i + 4];
                            const ggml_tensor * mg_n  = cgraph->nodes[i + 5];
                            const ggml_tensor * m2    = cgraph->nodes[i + 6];
                            ggml_tensor       * out   = cgraph->nodes[i + 7];
                            if (fg_mm->src[1] == mg_mm->src[1] &&
                                fg_n->src[0] == fg_mm && mg_n->src[0] == mg_mm &&
                                ggml_get_unary_op(fg_n) == GGML_UNARY_OP_TANH &&
                                ggml_get_unary_op(mg_n) == GGML_UNARY_OP_TANH) {
                                const ggml_tensor * h   = (m1->src[0] == fg_n) ? m1->src[1] : (m1->src[1] == fg_n ? m1->src[0] : nullptr);
                                const ggml_tensor * msg = (m2->src[0] == mg_n) ? m2->src[1] : (m2->src[1] == mg_n ? m2->src[0] : nullptr);
                                const bool ok =
                                    h != nullptr && msg != nullptr &&
                                    s1->src[0] == h && s1->src[1] == m1 &&
                                    ((out->src[0] == s1 && out->src[1] == m2) ||
                                     (out->src[1] == s1 && out->src[0] == m2));
                                if (ok && ggml_cuda_op_inkling_msg_gate_proj(
                                        *cuda_ctx, h, msg, fg_mm->src[1], fg_mm->src[0], mg_mm->src[0], out)) {
                                    i += 7;
                                    continue;
                                }
                            }
                        }
                    }

                    if (node->op == GGML_OP_UNARY && i + 5 < cgraph->n_nodes &&
                        cgraph->nodes[i + 1]->op == GGML_OP_MUL &&
                        cgraph->nodes[i + 2]->op == GGML_OP_SUB &&
                        cgraph->nodes[i + 3]->op == GGML_OP_UNARY &&
                        cgraph->nodes[i + 4]->op == GGML_OP_MUL &&
                        cgraph->nodes[i + 5]->op == GGML_OP_ADD) {
                        static const ggml_op ops6[6] = {
                            GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_SUB,
                            GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD,
                        };
                        const int out6 = i + 5;
                        if (ggml_can_fuse_subgraph(cgraph, i, 6, ops6, &out6, 1)) {
                            const ggml_tensor * fg_n = cgraph->nodes[i + 0];
                            const ggml_tensor * m1   = cgraph->nodes[i + 1];
                            const ggml_tensor * s1   = cgraph->nodes[i + 2];
                            const ggml_tensor * mg_n = cgraph->nodes[i + 3];
                            const ggml_tensor * m2   = cgraph->nodes[i + 4];
                            ggml_tensor       * out  = cgraph->nodes[i + 5];
                            if (ggml_get_unary_op(fg_n) == GGML_UNARY_OP_TANH &&
                                ggml_get_unary_op(mg_n) == GGML_UNARY_OP_TANH) {
                                const ggml_tensor * h   = (m1->src[0] == fg_n) ? m1->src[1] : (m1->src[1] == fg_n ? m1->src[0] : nullptr);
                                const ggml_tensor * msg = (m2->src[0] == mg_n) ? m2->src[1] : (m2->src[1] == mg_n ? m2->src[0] : nullptr);
                                const bool ok =
                                    h != nullptr && msg != nullptr &&
                                    s1->src[0] == h && s1->src[1] == m1 &&
                                    ((out->src[0] == s1 && out->src[1] == m2) ||
                                     (out->src[1] == s1 && out->src[0] == m2));
                                if (ok && ggml_cuda_op_inkling_msg_gate(*cuda_ctx, h, msg, fg_n->src[0], mg_n->src[0], out)) {
                                    i += 5;
                                    continue;
                                }
                            }
                        }
                    }

                    if (node->op == GGML_OP_CONCAT && i + 7 < cgraph->n_nodes &&
                        cgraph->nodes[i + 1]->op == GGML_OP_VIEW &&
                        cgraph->nodes[i + 2]->op == GGML_OP_VIEW &&
                        cgraph->nodes[i + 3]->op == GGML_OP_CPY) {
                        const ggml_tensor * bx        = cgraph->nodes[i + 0];
                        const ggml_tensor * new_conv  = cgraph->nodes[i + 1];
                        ggml_tensor       * dst_slice = cgraph->nodes[i + 2];
                        const ggml_tensor * cpy_n     = cgraph->nodes[i + 3];
                        const int32_t       dim       = ggml_get_op_params_i32(bx, 0);
                        const ggml_tensor * conv_prev = bx->src[0];
                        const ggml_tensor * x_T       = bx->src[1];
                        const ggml_tensor * x_3d      = (x_T && x_T->op == GGML_OP_TRANSPOSE) ? x_T->src[0] : nullptr;
                        const ggml_tensor * x         = (x_3d && x_3d->op == GGML_OP_RESHAPE) ? x_3d->src[0] : nullptr;
                        const int64_t       d_conv    = conv_prev ? conv_prev->ne[0] : 0;
                        const int64_t       C_sc      = conv_prev ? conv_prev->ne[1] : 0;
                        const int64_t       n_seqs_sc = conv_prev ? conv_prev->ne[2] : 0;
                        const int64_t       n_st_sc   = (x && n_seqs_sc > 0 && (x->ne[1] % n_seqs_sc) == 0) ? (x->ne[1] / n_seqs_sc) : 0;

                        const bool hdr_ok =
                            dim == 0 && x != nullptr && conv_prev != nullptr &&
                            d_conv >= 1 && d_conv <= 8 && C_sc > 0 && n_seqs_sc > 0 && n_st_sc >= 1 &&
                            new_conv->src[0] == bx &&
                            new_conv->ne[0] == d_conv && new_conv->ne[1] == C_sc && new_conv->ne[2] == n_seqs_sc &&
                            new_conv->view_offs == (size_t) (bx->ne[0] - d_conv) * bx->nb[0] &&
                            cpy_n->src[0] == new_conv && cpy_n->src[1] == dst_slice;

                        if (hdr_ok) {
                            int     idxs[160];
                            ggml_op ops[160];
                            int     outs[40];
                            int     n_sub = 0;
                            int     n_out = 0;
                            auto push_sub = [&](int idx) {
                                idxs[n_sub] = idx;
                                ops[n_sub]  = cgraph->nodes[idx]->op;
                                ++n_sub;
                            };
                            push_sub(i + 0); // bx
                            push_sub(i + 1); // new_conv
                            push_sub(i + 3); // cpy
                            outs[n_out++] = i + 3;

                            int           after_snaps     = i + 4;
                            ggml_tensor * snap_dst0       = nullptr;
                            size_t        snap_row_stride = 0;
                            bool          snaps_ok        = true;

                            // Parse optional (n_seq_tokens - 1) speculative rollback snapshot copies:
                            //   VIEW(bx, t+1) + VIEW(conv_state, srow0+t) + CPY
                            if (n_seqs_sc == 1 && n_st_sc >= 2 && (n_st_sc - 1) <= 32 &&
                                after_snaps + 2 < cgraph->n_nodes &&
                                cgraph->nodes[after_snaps + 0]->op == GGML_OP_VIEW &&
                                cgraph->nodes[after_snaps + 1]->op == GGML_OP_VIEW &&
                                cgraph->nodes[after_snaps + 2]->op == GGML_OP_CPY) {
                                const int64_t n_snaps = n_st_sc - 1;
                                if (after_snaps + n_snaps * 3 >= cgraph->n_nodes) {
                                    snaps_ok = false;
                                } else {
                                    for (int64_t t = 0; t < n_snaps; ++t) {
                                        const int base = after_snaps + (int) t * 3;
                                        const ggml_tensor * snap_v   = cgraph->nodes[base + 0];
                                        ggml_tensor       * snap_dst = cgraph->nodes[base + 1];
                                        const ggml_tensor * snap_cpy = cgraph->nodes[base + 2];
                                        if (!(snap_v->op == GGML_OP_VIEW && snap_v->src[0] == bx &&
                                              snap_v->ne[0] == d_conv && snap_v->ne[1] == C_sc &&
                                              snap_v->view_offs == (size_t) (t + 1) * bx->nb[0] &&
                                              snap_dst->op == GGML_OP_VIEW && snap_dst->type == GGML_TYPE_F32 &&
                                              snap_dst->ne[0] == d_conv && snap_dst->ne[1] == C_sc &&
                                              snap_dst->nb[0] == sizeof(float) &&
                                              snap_cpy->op == GGML_OP_CPY &&
                                              snap_cpy->src[0] == snap_v && snap_cpy->src[1] == snap_dst)) {
                                            snaps_ok = false;
                                            break;
                                        }
                                        if (t == 0) {
                                            snap_dst0 = snap_dst;
                                        } else {
                                            if (snap_dst->nb[1] != snap_dst0->nb[1] ||
                                                (const char *) snap_dst->data <= (const char *) snap_dst0->data) {
                                                snaps_ok = false;
                                                break;
                                            }
                                            if (t == 1) {
                                                snap_row_stride = (size_t) ((const char *) snap_dst->data - (const char *) snap_dst0->data);
                                            } else if ((const char *) snap_dst->data !=
                                                       (const char *) snap_dst0->data + (size_t) t * snap_row_stride) {
                                                snaps_ok = false;
                                                break;
                                            }
                                        }
                                        push_sub(base + 0); // snap_v
                                        push_sub(base + 2); // snap_cpy
                                        outs[n_out++] = base + 2;
                                    }
                                    if (snaps_ok) {
                                        after_snaps += (int) n_snaps * 3;
                                    }
                                }
                            }

                            // Case 1: Static ShortConv (SSM_CONV -> RESHAPE -> ADD -> SCALE)
                            if (snaps_ok && after_snaps + 3 < cgraph->n_nodes &&
                                cgraph->nodes[after_snaps + 0]->op == GGML_OP_SSM_CONV &&
                                cgraph->nodes[after_snaps + 1]->op == GGML_OP_RESHAPE &&
                                cgraph->nodes[after_snaps + 2]->op == GGML_OP_ADD &&
                                cgraph->nodes[after_snaps + 3]->op == GGML_OP_SCALE) {
                                const ggml_tensor * conv_out = cgraph->nodes[after_snaps + 0];
                                const ggml_tensor * conv_2d  = cgraph->nodes[after_snaps + 1];
                                const ggml_tensor * add_n    = cgraph->nodes[after_snaps + 2];
                                ggml_tensor       * scale_n  = cgraph->nodes[after_snaps + 3];
                                const float sc = ggml_get_op_params_f32(scale_n, 0);
                                const float sb = ggml_get_op_params_f32(scale_n, 1);
                                const bool st_ok =
                                    conv_out->src[0] == bx &&
                                    conv_2d->src[0] == conv_out &&
                                    ((add_n->src[0] == conv_2d && add_n->src[1] == x) ||
                                     (add_n->src[1] == conv_2d && add_n->src[0] == x)) &&
                                    scale_n->src[0] == add_n && sb == 0.0f;
                                if (st_ok && n_sub + 5 <= 160 && n_out + 1 <= 40) {
                                    push_sub(after_snaps + 0);
                                    push_sub(after_snaps + 1);
                                    push_sub(after_snaps + 2);
                                    push_sub(after_snaps + 3);
                                    // Try fusing an immediately following residual ADD (post_attn / post_mlp residual)
                                    bool fused_sconv_add = false;
                                    if (after_snaps + 4 < cgraph->n_nodes &&
                                        cgraph->nodes[after_snaps + 4]->op == GGML_OP_ADD) {
                                        ggml_tensor * add_res_n = cgraph->nodes[after_snaps + 4];
                                        const ggml_tensor * other_res =
                                            (add_res_n->src[0] == scale_n) ? add_res_n->src[1] :
                                            (add_res_n->src[1] == scale_n) ? add_res_n->src[0] : nullptr;
                                        if (other_res != nullptr) {
                                            push_sub(after_snaps + 4);
                                            outs[n_out++] = after_snaps + 4;
                                            if (ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, n_out) &&
                                                ggml_cuda_op_inkling_static_sconv(
                                                    *cuda_ctx, conv_prev, x, conv_out->src[1], sc, dst_slice, add_res_n,
                                                    snap_dst0, snap_row_stride, other_res)) {
                                                i = after_snaps + 4;
                                                fused_sconv_add = true;
                                            } else {
                                                --n_sub;
                                                --n_out;
                                            }
                                        }
                                    }
                                    if (fused_sconv_add) {
                                        continue;
                                    }
                                    outs[n_out++] = after_snaps + 3;
                                    if (ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, n_out) &&
                                        ggml_cuda_op_inkling_static_sconv(
                                            *cuda_ctx, conv_prev, x, conv_out->src[1], sc, dst_slice, scale_n,
                                            snap_dst0, snap_row_stride)) {
                                        i = after_snaps + 3;
                                        continue;
                                    }
                                }
                            }

                            // Case 2: Dynamic ShortConv (Full attention K/V: sconv_k lags -> RESHAPE -> ADD -> SCALE)
                            if (snaps_ok && after_snaps + 6 < cgraph->n_nodes &&
                                cgraph->nodes[after_snaps + 0]->op == GGML_OP_VIEW &&
                                cgraph->nodes[after_snaps + 1]->op == GGML_OP_TRANSPOSE &&
                                cgraph->nodes[after_snaps + 2]->op == GGML_OP_CONT) {
                                const int64_t       sconv_k  = d_conv + 1;
                                const ggml_tensor * static_w = nullptr;
                                const ggml_tensor * dyn_w    = nullptr;
                                const ggml_tensor * acc_node = nullptr;
                                int64_t             hd       = 0;
                                int64_t             nh_kv    = 0;
                                int                 cur_idx  = after_snaps;
                                const bool          is_bs1   = (x->ne[1] == 1);
                                bool                dyn_ok   = true;

                                for (int64_t lag = 0; lag < sconv_k && dyn_ok; ++lag) {
                                    const int need = 11 + (lag > 0 ? 1 : 0);
                                    if (cur_idx + need + 2 >= cgraph->n_nodes || n_sub + 12 >= 160) {
                                        dyn_ok = false;
                                        break;
                                    }
                                    const ggml_tensor * x_lag_T  = cgraph->nodes[cur_idx + 0];
                                    const ggml_tensor * x_lag_tr = cgraph->nodes[cur_idx + 1];
                                    const ggml_tensor * x_lag    = cgraph->nodes[cur_idx + 2];
                                    const ggml_tensor * x_lag_h  = cgraph->nodes[cur_idx + 3];
                                    const ggml_tensor * ws_v     = cgraph->nodes[cur_idx + 4];
                                    const ggml_tensor * ws_2d    = cgraph->nodes[cur_idx + 5];
                                    if (!(x_lag_T->op == GGML_OP_VIEW && x_lag_T->src[0] == bx &&
                                          x_lag_T->view_offs == (size_t) (d_conv - lag) * bx->nb[0] &&
                                          x_lag_tr->op == GGML_OP_TRANSPOSE && x_lag_tr->src[0] == x_lag_T &&
                                          x_lag->op == GGML_OP_CONT && x_lag->src[0] == x_lag_tr &&
                                          x_lag_h->op == GGML_OP_RESHAPE && x_lag_h->src[0] == x_lag &&
                                          ws_v->op == GGML_OP_VIEW && ws_2d->op == GGML_OP_RESHAPE && ws_2d->src[0] == ws_v)) {
                                        dyn_ok = false;
                                        break;
                                    }
                                    if (lag == 0) {
                                        static_w = ws_v->src[0];
                                        hd       = x_lag_h->ne[0];
                                        nh_kv    = x_lag_h->ne[1];
                                    }
                                    if (ws_v->src[0] != static_w || ws_v->view_offs != (size_t) lag * static_w->nb[1]) {
                                        dyn_ok = false;
                                        break;
                                    }
                                    push_sub(cur_idx + 0);
                                    push_sub(cur_idx + 1);
                                    push_sub(cur_idx + 2);
                                    push_sub(cur_idx + 3);

                                    const ggml_tensor * term_n = nullptr;
                                    if (is_bs1) {
                                        const ggml_tensor * ws_3d = cgraph->nodes[cur_idx + 6];
                                        const ggml_tensor * wd_v  = cgraph->nodes[cur_idx + 7];
                                        const ggml_tensor * wd_c  = cgraph->nodes[cur_idx + 8];
                                        const ggml_tensor * w_sum = cgraph->nodes[cur_idx + 9];
                                        const ggml_tensor * t_mul = cgraph->nodes[cur_idx + 10];
                                        if (!(ws_3d->op == GGML_OP_RESHAPE && ws_3d->src[0] == ws_2d &&
                                              wd_v->op == GGML_OP_VIEW &&
                                              wd_c->op == GGML_OP_CONT && wd_c->src[0] == wd_v &&
                                              w_sum->op == GGML_OP_ADD &&
                                              ((w_sum->src[0] == ws_3d && w_sum->src[1] == wd_c) ||
                                               (w_sum->src[1] == ws_3d && w_sum->src[0] == wd_c)) &&
                                              t_mul->op == GGML_OP_MUL &&
                                              ((t_mul->src[0] == x_lag_h && t_mul->src[1] == w_sum) ||
                                               (t_mul->src[1] == x_lag_h && t_mul->src[0] == w_sum)))) {
                                            dyn_ok = false;
                                            break;
                                        }
                                        if (lag == 0) {
                                            dyn_w = wd_v->src[0];
                                        }
                                        if (wd_v->src[0] != dyn_w || wd_v->view_offs != (size_t) lag * dyn_w->nb[0]) {
                                            dyn_ok = false;
                                            break;
                                        }
                                        push_sub(cur_idx + 8);
                                        push_sub(cur_idx + 9);
                                        push_sub(cur_idx + 10);
                                        term_n  = t_mul;
                                        cur_idx += 11;
                                    } else {
                                        const ggml_tensor * mul1  = cgraph->nodes[cur_idx + 6];
                                        const ggml_tensor * wd_v  = cgraph->nodes[cur_idx + 7];
                                        const ggml_tensor * wd_c  = cgraph->nodes[cur_idx + 8];
                                        const ggml_tensor * mul2  = cgraph->nodes[cur_idx + 9];
                                        const ggml_tensor * t_add = cgraph->nodes[cur_idx + 10];
                                        if (!(mul1->op == GGML_OP_MUL &&
                                              ((mul1->src[0] == x_lag_h && mul1->src[1] == ws_2d) ||
                                               (mul1->src[1] == x_lag_h && mul1->src[0] == ws_2d)) &&
                                              wd_v->op == GGML_OP_VIEW &&
                                              wd_c->op == GGML_OP_CONT && wd_c->src[0] == wd_v &&
                                              mul2->op == GGML_OP_MUL &&
                                              ((mul2->src[0] == x_lag_h && mul2->src[1] == wd_c) ||
                                               (mul2->src[1] == x_lag_h && mul2->src[0] == wd_c)) &&
                                              t_add->op == GGML_OP_ADD &&
                                              ((t_add->src[0] == mul1 && t_add->src[1] == mul2) ||
                                               (t_add->src[1] == mul1 && t_add->src[0] == mul2)))) {
                                            dyn_ok = false;
                                            break;
                                        }
                                        if (lag == 0) {
                                            dyn_w = wd_v->src[0];
                                        }
                                        if (wd_v->src[0] != dyn_w || wd_v->view_offs != (size_t) lag * dyn_w->nb[0]) {
                                            dyn_ok = false;
                                            break;
                                        }
                                        push_sub(cur_idx + 6);
                                        push_sub(cur_idx + 8);
                                        push_sub(cur_idx + 9);
                                        push_sub(cur_idx + 10);
                                        term_n  = t_add;
                                        cur_idx += 11;
                                    }
                                    if (lag == 0) {
                                        acc_node = term_n;
                                    } else {
                                        const ggml_tensor * acc_add = cgraph->nodes[cur_idx];
                                        if (!(acc_add->op == GGML_OP_ADD &&
                                              ((acc_add->src[0] == acc_node && acc_add->src[1] == term_n) ||
                                               (acc_add->src[1] == acc_node && acc_add->src[0] == term_n)))) {
                                            dyn_ok = false;
                                            break;
                                        }
                                        push_sub(cur_idx);
                                        acc_node = acc_add;
                                        cur_idx += 1;
                                    }
                                }

                                if (dyn_ok && cur_idx + 2 < cgraph->n_nodes && n_sub + 3 <= 160 && n_out + 1 <= 40) {
                                    const ggml_tensor * acc_2d  = cgraph->nodes[cur_idx + 0];
                                    const ggml_tensor * add_n   = cgraph->nodes[cur_idx + 1];
                                    ggml_tensor       * scale_n = cgraph->nodes[cur_idx + 2];
                                    const float sc = ggml_get_op_params_f32(scale_n, 0);
                                    const float sb = ggml_get_op_params_f32(scale_n, 1);
                                    const bool tail_ok =
                                        acc_2d->op == GGML_OP_RESHAPE && acc_2d->src[0] == acc_node &&
                                        add_n->op == GGML_OP_ADD &&
                                        ((add_n->src[0] == acc_2d && add_n->src[1] == x) ||
                                         (add_n->src[1] == acc_2d && add_n->src[0] == x)) &&
                                        scale_n->op == GGML_OP_SCALE && scale_n->src[0] == add_n && sb == 0.0f;
                                    if (tail_ok) {
                                        push_sub(cur_idx + 0);
                                        push_sub(cur_idx + 1);
                                        push_sub(cur_idx + 2);
                                        outs[n_out++] = cur_idx + 2;
                                        if (ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, n_out) &&
                                            ggml_cuda_op_inkling_dynamic_sconv(
                                                *cuda_ctx, conv_prev, x, static_w, dyn_w,
                                                nh_kv, hd, sc, dst_slice, scale_n,
                                                snap_dst0, snap_row_stride)) {
                                            i = cur_idx + 2;
                                            continue;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // Fused Inkling scaled QK + relpos bias + causal mask + per-token sink softmax (17 nodes -> 1 kernel).
                    // Fused Inkling bs=1 Flash-Attention Decode (22 nodes -> 1 kernel):
                    // QK^T + rel_proj @ rel_states + relpos gather/valid + mask + sink online softmax + V@P + permute + cont
                    if (node->op == GGML_OP_MUL_MAT && i + 21 < cgraph->n_nodes &&
                        cgraph->nodes[i + 1]->op  == GGML_OP_MUL_MAT &&
                        cgraph->nodes[i + 2]->op  == GGML_OP_SCALE &&
                        cgraph->nodes[i + 16]->op == GGML_OP_SOFT_MAX &&
                        cgraph->nodes[i + 19]->op == GGML_OP_MUL_MAT &&
                        cgraph->nodes[i + 20]->op == GGML_OP_PERMUTE &&
                        cgraph->nodes[i + 21]->op == GGML_OP_CONT) {
                        const int idxs20[20] = {
                            i + 0, i + 1, i + 2, i + 3, i + 4, i + 5, i + 6, i + 7, i + 8, i + 9,
                            i + 10, i + 11, i + 14, i + 15, i + 16, i + 17, i + 18, i + 19, i + 20, i + 21,
                        };
                        static const ggml_op ops20[20] = {
                            GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_TRANSPOSE, GGML_OP_CONT,
                            GGML_OP_GET_ROWS, GGML_OP_RESHAPE, GGML_OP_PERMUTE, GGML_OP_CONT, GGML_OP_MUL,
                            GGML_OP_ADD, GGML_OP_ADD, GGML_OP_CONT, GGML_OP_CONCAT, GGML_OP_SOFT_MAX,
                            GGML_OP_VIEW, GGML_OP_CONT, GGML_OP_MUL_MAT, GGML_OP_PERMUTE, GGML_OP_CONT,
                        };
                        const int out20 = i + 21;
                        if (cgraph->nodes[i + 12]->op == GGML_OP_RESHAPE &&
                            cgraph->nodes[i + 13]->op == GGML_OP_PERMUTE &&
                            ggml_can_fuse_subgraph_ext(cgraph, idxs20, 20, ops20, &out20, 1)) {
                            const ggml_tensor * kq_raw    = cgraph->nodes[i + 0];
                            const ggml_tensor * rel_lg    = cgraph->nodes[i + 1];
                            const ggml_tensor * kq_sc     = cgraph->nodes[i + 2];
                            const ggml_tensor * rel_tr    = cgraph->nodes[i + 3];
                            const ggml_tensor * rel_t     = cgraph->nodes[i + 4];
                            const ggml_tensor * pb_raw    = cgraph->nodes[i + 5];
                            const ggml_tensor * pb_4d     = cgraph->nodes[i + 6];
                            const ggml_tensor * pb_p      = cgraph->nodes[i + 7];
                            const ggml_tensor * pb_perm   = cgraph->nodes[i + 8];
                            const ggml_tensor * pos_bias  = cgraph->nodes[i + 9];
                            const ggml_tensor * kq1       = cgraph->nodes[i + 10];
                            const ggml_tensor * kq2       = cgraph->nodes[i + 11];
                            const ggml_tensor * sink_4d   = cgraph->nodes[i + 12];
                            const ggml_tensor * sink_p    = cgraph->nodes[i + 13];
                            const ggml_tensor * sink_perm = cgraph->nodes[i + 14];
                            const ggml_tensor * kq_ext    = cgraph->nodes[i + 15];
                            const ggml_tensor * probs_ext = cgraph->nodes[i + 16];
                            const ggml_tensor * probs_v   = cgraph->nodes[i + 17];
                            const ggml_tensor * probs     = cgraph->nodes[i + 18];
                            const ggml_tensor * kqv       = cgraph->nodes[i + 19];
                            const ggml_tensor * attn_p    = cgraph->nodes[i + 20];
                            ggml_tensor       * attn_out  = cgraph->nodes[i + 21];
                            const float kq_scale = ggml_get_op_params_f32(kq_sc, 0);
                            const float kq_bias  = ggml_get_op_params_f32(kq_sc, 1);
                            const int32_t cdim   = ggml_get_op_params_i32(kq_ext, 0);
                            const ggml_tensor * rv_cache = (pos_bias->src[0] == pb_perm) ? pos_bias->src[1]
                                                         : (pos_bias->src[1] == pb_perm ? pos_bias->src[0] : nullptr);
                            const ggml_tensor * kq_mask  = (kq2->src[0] == kq1) ? kq2->src[1]
                                                         : (kq2->src[1] == kq1 ? kq2->src[0] : nullptr);
                            const bool ok =
                                kq_bias == 0.0f && cdim == 0 &&
                                rv_cache != nullptr && kq_mask != nullptr &&
                                kq_sc->src[0] == kq_raw &&
                                rel_tr->src[0] == rel_lg &&
                                rel_t->src[0] == rel_tr &&
                                pb_raw->src[0] == rel_t &&
                                pb_4d->src[0] == pb_raw &&
                                pb_p->src[0] == pb_4d &&
                                pb_perm->src[0] == pb_p &&
                                ((kq1->src[0] == kq_sc && kq1->src[1] == pos_bias) ||
                                 (kq1->src[1] == kq_sc && kq1->src[0] == pos_bias)) &&
                                sink_p->src[0] == sink_4d &&
                                sink_perm->src[0] == sink_p &&
                                kq_ext->src[0] == kq2 && kq_ext->src[1] == sink_perm &&
                                probs_ext->src[0] == kq_ext &&
                                probs_v->src[0] == probs_ext && probs_v->view_offs == 0 &&
                                probs->src[0] == probs_v &&
                                kqv->src[1] == probs &&
                                attn_p->src[0] == kqv &&
                                attn_out->src[0] == attn_p;
                            if (ok && ggml_cuda_op_inkling_flash_attn_bs1(
                                    *cuda_ctx, kq_raw->src[0], kq_raw->src[1], kqv->src[0], kq_scale,
                                    rel_lg->src[0], rel_lg->src[1], pb_raw->src[1], rv_cache,
                                    kq_mask, sink_4d->src[0], attn_out)) {
                                i += 21;
                                continue;
                            }
                        }
                    }

                    // Fused BF16 MatVec + Sigmoid + Mul (3 nodes -> 1 kernel, e.g. Inkling o_gate * attn_out)
                    if (node->op == GGML_OP_MUL_MAT && node->src[0]->type == GGML_TYPE_BF16 &&
                        node->src[1]->ne[1] <= 8 && i + 2 < cgraph->n_nodes &&
                        cgraph->nodes[i + 1]->op == GGML_OP_UNARY &&
                        ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SIGMOID &&
                        cgraph->nodes[i + 2]->op == GGML_OP_MUL) {
                        static const ggml_op ops3[3] = {
                            GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL,
                        };
                        const int out3 = i + 2;
                        if (ggml_can_fuse_subgraph(cgraph, i, 3, ops3, &out3, 1)) {
                            const ggml_tensor * mm_n  = cgraph->nodes[i + 0];
                            const ggml_tensor * sig_n = cgraph->nodes[i + 1];
                            ggml_tensor       * mul_n = cgraph->nodes[i + 2];
                            if (sig_n->src[0] == mm_n && (mul_n->src[0] == sig_n || mul_n->src[1] == sig_n)) {
                                const ggml_tensor * other = (mul_n->src[0] == sig_n) ? mul_n->src[1] : mul_n->src[0];
                                if (ggml_cuda_op_bf16_matvec_sigmoid_mul(*cuda_ctx, mm_n->src[0], mm_n->src[1], other, mul_n)) {
                                    i += 2;
                                    continue;
                                }
                            }
                        }
                    }

                    // Fused Shared-Input Multi-Output MatVec (2..5 consecutive BF16/F32 MUL_MAT sharing src[1], e.g. Q+Rel+Sink+K+V)
                    if (node->op == GGML_OP_MUL_MAT && node->src[0]->type == GGML_TYPE_BF16 &&
                        node->src[1]->ne[1] <= 8 && i + 1 < cgraph->n_nodes &&
                        cgraph->nodes[i + 1]->op == GGML_OP_MUL_MAT &&
                        cgraph->nodes[i + 1]->src[1] == node->src[1]) {
                        int n_mm = 1;
                        while (n_mm < 5 && i + n_mm < cgraph->n_nodes &&
                               cgraph->nodes[i + n_mm]->op == GGML_OP_MUL_MAT &&
                               cgraph->nodes[i + n_mm]->src[1] == node->src[1] &&
                               (cgraph->nodes[i + n_mm]->src[0]->type == GGML_TYPE_BF16 ||
                                cgraph->nodes[i + n_mm]->src[0]->type == GGML_TYPE_F32)) {
                            ++n_mm;
                        }
                        if (n_mm >= 2) {
                            const ggml_tensor * ws[5];
                            ggml_tensor       * ds[5];
                            for (int p = 0; p < n_mm; ++p) {
                                ws[p] = cgraph->nodes[i + p]->src[0];
                                ds[p] = cgraph->nodes[i + p];
                            }
                            if (ggml_cuda_op_bf16_multi_matvec(*cuda_ctx, node->src[1], ws, ds, n_mm)) {
                                i += n_mm - 1;
                                continue;
                            }
                        }
                    }

                    if (node->op == GGML_OP_SCALE && i + 16 < cgraph->n_nodes &&
                        cgraph->nodes[i + 1]->op  == GGML_OP_TRANSPOSE &&
                        cgraph->nodes[i + 2]->op  == GGML_OP_CONT &&
                        cgraph->nodes[i + 3]->op  == GGML_OP_GET_ROWS &&
                        cgraph->nodes[i + 4]->op  == GGML_OP_RESHAPE &&
                        cgraph->nodes[i + 5]->op  == GGML_OP_PERMUTE &&
                        cgraph->nodes[i + 6]->op  == GGML_OP_CONT &&
                        cgraph->nodes[i + 7]->op  == GGML_OP_MUL &&
                        cgraph->nodes[i + 8]->op  == GGML_OP_ADD &&
                        cgraph->nodes[i + 9]->op  == GGML_OP_ADD &&
                        cgraph->nodes[i + 10]->op == GGML_OP_RESHAPE &&
                        cgraph->nodes[i + 11]->op == GGML_OP_PERMUTE &&
                        cgraph->nodes[i + 12]->op == GGML_OP_CONT &&
                        cgraph->nodes[i + 13]->op == GGML_OP_CONCAT &&
                        cgraph->nodes[i + 14]->op == GGML_OP_SOFT_MAX &&
                        cgraph->nodes[i + 15]->op == GGML_OP_VIEW &&
                        cgraph->nodes[i + 16]->op == GGML_OP_CONT) {
                        const int idxs14[14] = {
                            i + 0, i + 2, i + 3, i + 4, i + 5, i + 6, i + 7,
                            i + 8, i + 9, i + 12, i + 13, i + 14, i + 15, i + 16,
                        };
                        static const ggml_op ops14[14] = {
                            GGML_OP_SCALE, GGML_OP_CONT, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                            GGML_OP_PERMUTE, GGML_OP_CONT, GGML_OP_MUL, GGML_OP_ADD,
                            GGML_OP_ADD, GGML_OP_CONT, GGML_OP_CONCAT, GGML_OP_SOFT_MAX,
                            GGML_OP_VIEW, GGML_OP_CONT,
                        };
                        const int out14 = i + 16;
                        if (ggml_can_fuse_subgraph_ext(cgraph, idxs14, 14, ops14, &out14, 1)) {
                            const ggml_tensor * kq_sc      = cgraph->nodes[i + 0];
                            const ggml_tensor * rel_tr     = cgraph->nodes[i + 1];
                            const ggml_tensor * rel_t      = cgraph->nodes[i + 2];
                            const ggml_tensor * pb_raw     = cgraph->nodes[i + 3];
                            const ggml_tensor * pb_4d      = cgraph->nodes[i + 4];
                            const ggml_tensor * pb_p       = cgraph->nodes[i + 5];
                            const ggml_tensor * pb_perm    = cgraph->nodes[i + 6];
                            const ggml_tensor * pos_bias   = cgraph->nodes[i + 7];
                            const ggml_tensor * kq1        = cgraph->nodes[i + 8];
                            const ggml_tensor * kq2        = cgraph->nodes[i + 9];
                            const ggml_tensor * sink_4d    = cgraph->nodes[i + 10];
                            const ggml_tensor * sink_p     = cgraph->nodes[i + 11];
                            const ggml_tensor * sink_perm  = cgraph->nodes[i + 12];
                            const ggml_tensor * kq_ext     = cgraph->nodes[i + 13];
                            const ggml_tensor * probs_ext  = cgraph->nodes[i + 14];
                            const ggml_tensor * probs_v    = cgraph->nodes[i + 15];
                            ggml_tensor       * probs      = cgraph->nodes[i + 16];
                            const float kq_scale = ggml_get_op_params_f32(kq_sc, 0);
                            const float kq_bias  = ggml_get_op_params_f32(kq_sc, 1);
                            const int32_t cdim   = ggml_get_op_params_i32(kq_ext, 0);
                            const ggml_tensor * rv_cache = (pos_bias->src[0] == pb_perm) ? pos_bias->src[1]
                                                         : (pos_bias->src[1] == pb_perm ? pos_bias->src[0] : nullptr);
                            const ggml_tensor * kq_mask  = (kq2->src[0] == kq1) ? kq2->src[1]
                                                         : (kq2->src[1] == kq1 ? kq2->src[0] : nullptr);
                            const bool ok =
                                kq_bias == 0.0f && cdim == 0 &&
                                rv_cache != nullptr && kq_mask != nullptr &&
                                rel_t->src[0] == rel_tr &&
                                pb_raw->src[0] == rel_t &&
                                pb_4d->src[0] == pb_raw &&
                                pb_p->src[0] == pb_4d &&
                                pb_perm->src[0] == pb_p &&
                                ((kq1->src[0] == kq_sc && kq1->src[1] == pos_bias) ||
                                 (kq1->src[1] == kq_sc && kq1->src[0] == pos_bias)) &&
                                sink_p->src[0] == sink_4d &&
                                sink_perm->src[0] == sink_p &&
                                kq_ext->src[0] == kq2 && kq_ext->src[1] == sink_perm &&
                                probs_ext->src[0] == kq_ext &&
                                probs_v->src[0] == probs_ext && probs_v->view_offs == 0 &&
                                probs->src[0] == probs_v;
                            if (ok && ggml_cuda_op_inkling_relpos_sink_softmax(
                                    *cuda_ctx, kq_sc->src[0], kq_scale,
                                    rel_tr->src[0], pb_raw->src[1], rv_cache,
                                    kq_mask, sink_4d->src[0], probs)) {
                                i += 16;
                                continue;
                            }
                        }
                    }

                    // Fused Inkling BlockAttentionResidual / MessageAttentionResidual (with pre-normalized blocks):
                    // Case 1 (n_q == 1, 10 nodes):
                    //   RMS_NORM(partial) -> RESHAPE -> CONCAT(blocks_norm, p_3d, dim=1) -> MUL_MAT(q_2d, stacked)
                    //   -> SCALE -> TRANSPOSE -> CONT -> SOFT_MAX -> RESHAPE -> DSV4_MOE_WSUM(stacked, w3)
                    // Case 2 (n_q > 1, 11 nodes, DFS visits stacked_t before weights):
                    //   RMS_NORM(partial) -> RESHAPE -> CONCAT(blocks_norm, p_3d, dim=1) -> TRANSPOSE(stacked) -> CONT
                    //   -> MUL_MAT(q_2d, stacked) -> SCALE -> TRANSPOSE -> CONT -> SOFT_MAX -> MUL_MAT(stacked_t, weights)
                    if (node->op == GGML_OP_RMS_NORM && i + 9 < cgraph->n_nodes &&
                        cgraph->nodes[i + 1]->op == GGML_OP_RESHAPE &&
                        cgraph->nodes[i + 2]->op == GGML_OP_CONCAT) {
                        if (cgraph->nodes[i + 3]->op == GGML_OP_MUL_MAT &&
                            cgraph->nodes[i + 4]->op == GGML_OP_SCALE &&
                            cgraph->nodes[i + 5]->op == GGML_OP_TRANSPOSE &&
                            cgraph->nodes[i + 6]->op == GGML_OP_CONT &&
                            cgraph->nodes[i + 7]->op == GGML_OP_SOFT_MAX &&
                            cgraph->nodes[i + 8]->op == GGML_OP_RESHAPE &&
                            cgraph->nodes[i + 9]->op == GGML_OP_DSV4_MOE_WSUM) {
                            // Try fusing trailing weighted RMSNorm (12 nodes -> 1 kernel) when n_q == 1.
                            if (i + 11 < cgraph->n_nodes &&
                                cgraph->nodes[i + 10]->op == GGML_OP_RMS_NORM &&
                                cgraph->nodes[i + 11]->op == GGML_OP_MUL) {
                                static const ggml_op ops12[12] = {
                                    GGML_OP_RMS_NORM, GGML_OP_RESHAPE, GGML_OP_CONCAT, GGML_OP_MUL_MAT, GGML_OP_SCALE,
                                    GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_DSV4_MOE_WSUM,
                                    GGML_OP_RMS_NORM, GGML_OP_MUL,
                                };
                                const int out12 = i + 11;
                                if (ggml_can_fuse_subgraph(cgraph, i, 12, ops12, &out12, 1)) {
                                    const ggml_tensor * p_rn     = cgraph->nodes[i + 0];
                                    const ggml_tensor * p_3d     = cgraph->nodes[i + 1];
                                    const ggml_tensor * stacked  = cgraph->nodes[i + 2];
                                    const ggml_tensor * scores   = cgraph->nodes[i + 3];
                                    const ggml_tensor * sc_n     = cgraph->nodes[i + 4];
                                    const ggml_tensor * sc_tr    = cgraph->nodes[i + 5];
                                    const ggml_tensor * sc_t     = cgraph->nodes[i + 6];
                                    const ggml_tensor * weights  = cgraph->nodes[i + 7];
                                    const ggml_tensor * w3       = cgraph->nodes[i + 8];
                                    const ggml_tensor * out_res  = cgraph->nodes[i + 9];
                                    const ggml_tensor * rn2      = cgraph->nodes[i + 10];
                                    ggml_tensor       * mul2     = cgraph->nodes[i + 11];
                                    const ggml_tensor * norm_w   = (mul2->src[0] == rn2) ? mul2->src[1]
                                                                 : (mul2->src[1] == rn2 ? mul2->src[0] : nullptr);
                                    const int32_t cdim = ggml_get_op_params_i32(stacked, 0);
                                    const float eps    = ggml_get_op_params_f32(p_rn, 0);
                                    const float sc     = ggml_get_op_params_f32(sc_n, 0);
                                    const float sb     = ggml_get_op_params_f32(sc_n, 1);
                                    const float n_eps  = ggml_get_op_params_f32(rn2, 0);
                                    const bool ok12 =
                                        cdim == 1 && sb == 0.0f && norm_w != nullptr &&
                                        p_3d->src[0] == p_rn &&
                                        stacked->src[1] == p_3d &&
                                        scores->src[1] == stacked &&
                                        sc_n->src[0] == scores &&
                                        sc_tr->src[0] == sc_n &&
                                        sc_t->src[0] == sc_tr &&
                                        weights->src[0] == sc_t && weights->src[1] == nullptr && weights->src[2] == nullptr &&
                                        w3->src[0] == weights &&
                                        out_res->src[0] == stacked && out_res->src[1] == w3 &&
                                        rn2->src[0] == out_res;
                                    if (ok12 && ggml_cuda_op_inkling_attn_res(
                                            *cuda_ctx, stacked->src[0], p_rn->src[0], scores->src[0], eps, sc, mul2, norm_w, n_eps)) {
                                        i += 11;
                                        continue;
                                    }
                                }
                            }
                            static const ggml_op ops10[10] = {
                                GGML_OP_RMS_NORM, GGML_OP_RESHAPE, GGML_OP_CONCAT, GGML_OP_MUL_MAT, GGML_OP_SCALE,
                                GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_DSV4_MOE_WSUM,
                            };
                            const int out10 = i + 9;
                            if (ggml_can_fuse_subgraph(cgraph, i, 10, ops10, &out10, 1)) {
                                const ggml_tensor * p_rn     = cgraph->nodes[i + 0];
                                const ggml_tensor * p_3d     = cgraph->nodes[i + 1];
                                const ggml_tensor * stacked  = cgraph->nodes[i + 2];
                                const ggml_tensor * scores   = cgraph->nodes[i + 3];
                                const ggml_tensor * sc_n     = cgraph->nodes[i + 4];
                                const ggml_tensor * sc_tr    = cgraph->nodes[i + 5];
                                const ggml_tensor * sc_t     = cgraph->nodes[i + 6];
                                const ggml_tensor * weights  = cgraph->nodes[i + 7];
                                const ggml_tensor * w3       = cgraph->nodes[i + 8];
                                ggml_tensor       * out_res  = cgraph->nodes[i + 9];
                                const int32_t cdim = ggml_get_op_params_i32(stacked, 0);
                                const float eps    = ggml_get_op_params_f32(p_rn, 0);
                                const float sc     = ggml_get_op_params_f32(sc_n, 0);
                                const float sb     = ggml_get_op_params_f32(sc_n, 1);
                                const bool ok =
                                    cdim == 1 && sb == 0.0f &&
                                    p_3d->src[0] == p_rn &&
                                    stacked->src[1] == p_3d &&
                                    scores->src[1] == stacked &&
                                    sc_n->src[0] == scores &&
                                    sc_tr->src[0] == sc_n &&
                                    sc_t->src[0] == sc_tr &&
                                    weights->src[0] == sc_t && weights->src[1] == nullptr && weights->src[2] == nullptr &&
                                    w3->src[0] == weights &&
                                    out_res->src[0] == stacked && out_res->src[1] == w3;
                                if (ok && ggml_cuda_op_inkling_attn_res(
                                        *cuda_ctx, stacked->src[0], p_rn->src[0], scores->src[0], eps, sc, out_res)) {
                                    i += 9;
                                    continue;
                                }
                            }
                        } else if (i + 10 < cgraph->n_nodes &&
                                   cgraph->nodes[i + 3]->op  == GGML_OP_TRANSPOSE &&
                                   cgraph->nodes[i + 4]->op  == GGML_OP_CONT &&
                                   cgraph->nodes[i + 5]->op  == GGML_OP_MUL_MAT &&
                                   cgraph->nodes[i + 6]->op  == GGML_OP_SCALE &&
                                   cgraph->nodes[i + 7]->op  == GGML_OP_TRANSPOSE &&
                                   cgraph->nodes[i + 8]->op  == GGML_OP_CONT &&
                                   cgraph->nodes[i + 9]->op  == GGML_OP_SOFT_MAX &&
                                   cgraph->nodes[i + 10]->op == GGML_OP_MUL_MAT) {
                            static const ggml_op ops11[11] = {
                                GGML_OP_RMS_NORM, GGML_OP_RESHAPE, GGML_OP_CONCAT, GGML_OP_TRANSPOSE, GGML_OP_CONT,
                                GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_SOFT_MAX,
                                GGML_OP_MUL_MAT,
                            };
                            const int out11 = i + 10;
                            if (ggml_can_fuse_subgraph(cgraph, i, 11, ops11, &out11, 1)) {
                                const ggml_tensor * p_rn       = cgraph->nodes[i + 0];
                                const ggml_tensor * p_3d       = cgraph->nodes[i + 1];
                                const ggml_tensor * stacked    = cgraph->nodes[i + 2];
                                const ggml_tensor * stacked_tr = cgraph->nodes[i + 3];
                                const ggml_tensor * stacked_t  = cgraph->nodes[i + 4];
                                const ggml_tensor * scores     = cgraph->nodes[i + 5];
                                const ggml_tensor * sc_n       = cgraph->nodes[i + 6];
                                const ggml_tensor * sc_tr      = cgraph->nodes[i + 7];
                                const ggml_tensor * sc_t       = cgraph->nodes[i + 8];
                                const ggml_tensor * weights    = cgraph->nodes[i + 9];
                                ggml_tensor       * out_res    = cgraph->nodes[i + 10];
                                const int32_t cdim = ggml_get_op_params_i32(stacked, 0);
                                const float eps    = ggml_get_op_params_f32(p_rn, 0);
                                const float sc     = ggml_get_op_params_f32(sc_n, 0);
                                const float sb     = ggml_get_op_params_f32(sc_n, 1);
                                const bool ok =
                                    cdim == 1 && sb == 0.0f &&
                                    p_3d->src[0] == p_rn &&
                                    stacked->src[1] == p_3d &&
                                    stacked_tr->src[0] == stacked &&
                                    stacked_t->src[0] == stacked_tr &&
                                    scores->src[1] == stacked &&
                                    sc_n->src[0] == scores &&
                                    sc_tr->src[0] == sc_n &&
                                    sc_t->src[0] == sc_tr &&
                                    weights->src[0] == sc_t && weights->src[1] == nullptr && weights->src[2] == nullptr &&
                                    out_res->src[0] == stacked_t && out_res->src[1] == weights;
                                if (ok && ggml_cuda_op_inkling_attn_res(
                                        *cuda_ctx, stacked->src[0], p_rn->src[0], scores->src[0], eps, sc, out_res)) {
                                    i += 10;
                                    continue;
                                }
                            }
                        }
                    }

                    if (node->op == GGML_OP_SUPER_EXPERT_ROUTE && i + 4 < cgraph->n_nodes) {
                        int32_t se_mode = 0;
                        memcpy(&se_mode, node->op_params, sizeof(se_mode));
                        if (se_mode == 1) {
                            static const ggml_op ops5[5] = {
                                GGML_OP_SUPER_EXPERT_ROUTE,
                                GGML_OP_MUL,
                                GGML_OP_SCALE,
                                GGML_OP_MUL,
                                GGML_OP_ADD,
                            };
                            const int out5 = i + 4;
                            if (ggml_can_fuse_subgraph(cgraph, i, 5, ops5, &out5, 1)) {
                                const ggml_tensor * se_mask  = cgraph->nodes[i + 0];
                                const ggml_tensor * m_se     = cgraph->nodes[i + 1];
                                const ggml_tensor * inv_mask = cgraph->nodes[i + 2];
                                const ggml_tensor * m_low    = cgraph->nodes[i + 3];
                                ggml_tensor       * out_se   = cgraph->nodes[i + 4];
                                float sc = 0.0f, sb = 0.0f;
                                memcpy(&sc, (const float *) inv_mask->op_params + 0, sizeof(float));
                                memcpy(&sb, (const float *) inv_mask->op_params + 1, sizeof(float));
                                const ggml_tensor * y_se  = (m_se->src[0]  == se_mask)  ? m_se->src[1]  : (m_se->src[1]  == se_mask  ? m_se->src[0]  : nullptr);
                                const ggml_tensor * y_low = (m_low->src[0] == inv_mask) ? m_low->src[1] : (m_low->src[1] == inv_mask ? m_low->src[0] : nullptr);
                                const bool edges_ok =
                                    y_se != nullptr && y_low != nullptr &&
                                    inv_mask->src[0] == se_mask && sc == -1.0f && sb == 1.0f &&
                                    ((out_se->src[0] == m_se && out_se->src[1] == m_low) ||
                                     (out_se->src[1] == m_se && out_se->src[0] == m_low)) &&
                                    y_se->type == GGML_TYPE_F32 && y_low->type == GGML_TYPE_F32 && out_se->type == GGML_TYPE_F32 &&
                                    y_se->nb[0] == sizeof(float) && y_low->nb[0] == sizeof(float) && out_se->nb[0] == sizeof(float) &&
                                    ggml_are_same_shape(y_se, out_se) && ggml_are_same_shape(y_low, out_se) &&
                                    out_se->ne[3] == 1 &&
                                    se_mask->src[0]->ne[0] == out_se->ne[1] && se_mask->src[0]->ne[1] == out_se->ne[2] &&
                                    (out_se->data == y_low->data || !ggml_cuda_tensors_overlap(out_se, y_low)) &&
                                    (out_se->data == y_se->data  || !ggml_cuda_tensors_overlap(out_se, y_se)) &&
                                    !ggml_cuda_tensors_overlap(out_se, se_mask->src[0]) &&
                                    !ggml_cuda_tensors_overlap(out_se, se_mask->src[1]);
                                if (edges_ok) {
                                    ggml_cuda_op_super_expert_blend(*cuda_ctx, se_mask->src[0], se_mask->src[1], y_low, y_se, out_se);
                                    i += 4;
                                    continue;
                                }
                            }
                        }
                    }

                    if (node->op == GGML_OP_MUL && i + 3 < cgraph->n_nodes) {
                        // Pattern 3b: Fused affine residual blend when h_bias was already fused into preceding mul_mat:
                        // h * hs + (r + rb) * rs
                        static const ggml_op ops4[4] = {
                            GGML_OP_MUL,
                            GGML_OP_ADD,
                            GGML_OP_MUL,
                            GGML_OP_ADD,
                        };
                        const int out4 = i + 3;
                        if (ggml_can_fuse_subgraph(cgraph, i, 4, ops4, &out4, 1)) {
                            const ggml_tensor * m1  = cgraph->nodes[i + 0];
                            const ggml_tensor * a2  = cgraph->nodes[i + 1];
                            const ggml_tensor * m2  = cgraph->nodes[i + 2];
                            ggml_tensor       * out = cgraph->nodes[i + 3];
                            const bool out_ok = out->type == GGML_TYPE_F32 && ggml_is_contiguous(out) &&
                                                out->ne[2] == 1 && out->ne[3] == 1 &&
                                                ((out->src[0] == m1 && out->src[1] == m2) ||
                                                 (out->src[1] == m1 && out->src[0] == m2));
                            if (out_ok) {
                                auto is_vec_param = [&](const ggml_tensor * t) {
                                    return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
                                           (t->ne[0] == out->ne[0] || t->ne[0] == 1) &&
                                           t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1;
                                };
                                auto is_main_act = [&](const ggml_tensor * t) {
                                    return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
                                           ggml_are_same_shape(t, out);
                                };
                                const ggml_tensor * h  = is_main_act(m1->src[0]) ? m1->src[0] : (is_main_act(m1->src[1]) ? m1->src[1] : nullptr);
                                const ggml_tensor * hs = (h == m1->src[0]) ? m1->src[1] : m1->src[0];
                                const ggml_tensor * r  = is_main_act(a2->src[0]) ? a2->src[0] : (is_main_act(a2->src[1]) ? a2->src[1] : nullptr);
                                const ggml_tensor * rb = (r == a2->src[0]) ? a2->src[1] : a2->src[0];
                                const ggml_tensor * rs = (m2->src[0] == a2) ? m2->src[1] : (m2->src[1] == a2 ? m2->src[0] : nullptr);
                                if (h && r && is_vec_param(hs) && is_vec_param(rb) && is_vec_param(rs)) {
                                    ggml_cuda_op_affine_res_blend(*cuda_ctx, h, nullptr, hs, r, rb, rs, out);
                                    i += 3;
                                    continue;
                                }
                            }
                        }
                    }

                    if (node->op == GGML_OP_ADD && i + 4 < cgraph->n_nodes) {
                        // Pattern 3: Fused affine residual blend: (h + hb) * hs + (r + rb) * rs
                        static const ggml_op ops5[5] = {
                            GGML_OP_ADD,
                            GGML_OP_MUL,
                            GGML_OP_ADD,
                            GGML_OP_MUL,
                            GGML_OP_ADD,
                        };
                        const int out5 = i + 4;
                        if (ggml_can_fuse_subgraph(cgraph, i, 5, ops5, &out5, 1)) {
                            const ggml_tensor * a1  = cgraph->nodes[i + 0];
                            const ggml_tensor * m1  = cgraph->nodes[i + 1];
                            const ggml_tensor * a2  = cgraph->nodes[i + 2];
                            const ggml_tensor * m2  = cgraph->nodes[i + 3];
                            ggml_tensor       * out = cgraph->nodes[i + 4];
                            const bool out_ok = out->type == GGML_TYPE_F32 && ggml_is_contiguous(out) &&
                                                out->ne[2] == 1 && out->ne[3] == 1 &&
                                                ((out->src[0] == m1 && out->src[1] == m2) ||
                                                 (out->src[1] == m1 && out->src[0] == m2));
                            if (out_ok) {
                                auto is_vec_param = [&](const ggml_tensor * t) {
                                    return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
                                           (t->ne[0] == out->ne[0] || t->ne[0] == 1) &&
                                           t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1;
                                };
                                auto is_main_act = [&](const ggml_tensor * t) {
                                    return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
                                           ggml_are_same_shape(t, out);
                                };
                                const ggml_tensor * h  = is_main_act(a1->src[0]) ? a1->src[0] : (is_main_act(a1->src[1]) ? a1->src[1] : nullptr);
                                const ggml_tensor * hb = (h == a1->src[0]) ? a1->src[1] : a1->src[0];
                                const ggml_tensor * hs = (m1->src[0] == a1) ? m1->src[1] : (m1->src[1] == a1 ? m1->src[0] : nullptr);
                                const ggml_tensor * r  = is_main_act(a2->src[0]) ? a2->src[0] : (is_main_act(a2->src[1]) ? a2->src[1] : nullptr);
                                const ggml_tensor * rb = (r == a2->src[0]) ? a2->src[1] : a2->src[0];
                                const ggml_tensor * rs = (m2->src[0] == a2) ? m2->src[1] : (m2->src[1] == a2 ? m2->src[0] : nullptr);
                                if (h && r && is_vec_param(hb) && is_vec_param(hs) && is_vec_param(rb) && is_vec_param(rs)) {
                                    ggml_cuda_op_affine_res_blend(*cuda_ctx, h, hb, hs, r, rb, rs, out);
                                    i += 4;
                                    continue;
                                }
                            }
                        }
                    }

                    if (node->op == GGML_OP_GET_ROWS) {
                        // Pattern 6-CCA-QK-BS1: Fused bs=1 ZAYA CCA QK mega-kernel (51 nodes -> 1 kernel).
                        // Collapses conv_state read/update + qk_flat + qk_pad + DW/Grp F16 Conv1d + QK norm + Q RoPE.
                        if (i + 50 < cgraph->n_nodes &&
                            cgraph->nodes[i + 2]->op  == GGML_OP_CONCAT &&
                            cgraph->nodes[i + 4]->op  == GGML_OP_CONCAT &&
                            cgraph->nodes[i + 7]->op  == GGML_OP_CPY &&
                            cgraph->nodes[i + 10]->op == GGML_OP_CPY &&
                            cgraph->nodes[i + 30]->op == GGML_OP_ADD &&
                            cgraph->nodes[i + 40]->op == GGML_OP_ROPE &&
                            cgraph->nodes[i + 50]->op == GGML_OP_MUL) {
                            static const int t_idxs[44] = {
                                 0,  1,  2,  3,  4,  5,  7,
                                 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 25, 26, 27, 28, 29, 30,
                                33, 34, 35, 36, 37, 38, 39, 40,
                                41, 42, 43, 44, 45, 46, 47, 48,
                            };
                            int     idxs[45];
                            ggml_op ops[45];
                            for (int p = 0; p < 44; ++p) {
                                idxs[p] = i + t_idxs[p];
                                ops[p]  = cgraph->nodes[idxs[p]]->op;
                            }
                            idxs[44] = i + 50;
                            ops[44]  = GGML_OP_MUL;
                            const int outs3[3] = { i + 7, i + 40, i + 50 };
                            if (ggml_can_fuse_subgraph_ext(cgraph, idxs, 45, ops, outs3, 3)) {
                                const ggml_tensor * conv_rs   = cgraph->nodes[i + 0];
                                const ggml_tensor * prev_conv = cgraph->nodes[i + 1];
                                const ggml_tensor * qk_flat   = cgraph->nodes[i + 2];
                                const ggml_tensor * qk_3d     = cgraph->nodes[i + 3];
                                const ggml_tensor * qk_pad    = cgraph->nodes[i + 4];
                                const ggml_tensor * new_conv  = cgraph->nodes[i + 5];
                                ggml_tensor       * dst_conv  = cgraph->nodes[i + 6];
                                const ggml_tensor * cpy_conv  = cgraph->nodes[i + 7];
                                const ggml_tensor * w0        = cgraph->nodes[i + 8];
                                const ggml_tensor * x_dw0     = cgraph->nodes[i + 9];
                                const ggml_tensor * cast_dw   = cgraph->nodes[i + 10];
                                const ggml_tensor * tr_dw     = cgraph->nodes[i + 11];
                                const ggml_tensor * cont_dw   = cgraph->nodes[i + 12];
                                const ggml_tensor * w_dw0     = cgraph->nodes[i + 13];
                                const ggml_tensor * mul0      = cgraph->nodes[i + 14];
                                const ggml_tensor * x_dw1     = cgraph->nodes[i + 15];
                                const ggml_tensor * w_dw1     = cgraph->nodes[i + 16];
                                const ggml_tensor * mul1      = cgraph->nodes[i + 17];
                                const ggml_tensor * add_dw    = cgraph->nodes[i + 18];
                                const ggml_tensor * h_dw      = cgraph->nodes[i + 19];
                                const ggml_tensor * hd4       = cgraph->nodes[i + 20];
                                const ggml_tensor * sl0       = cgraph->nodes[i + 21];
                                const ggml_tensor * mm0       = cgraph->nodes[i + 23];
                                const ggml_tensor * w1        = cgraph->nodes[i + 24];
                                const ggml_tensor * sl1       = cgraph->nodes[i + 25];
                                const ggml_tensor * mm1       = cgraph->nodes[i + 27];
                                const ggml_tensor * add01     = cgraph->nodes[i + 28];
                                const ggml_tensor * hout      = cgraph->nodes[i + 29];
                                const ggml_tensor * h_grp     = cgraph->nodes[i + 30];
                                const ggml_tensor * q_4d      = cgraph->nodes[i + 31];
                                const ggml_tensor * k_4d      = cgraph->nodes[i + 32];
                                const ggml_tensor * add_qk    = cgraph->nodes[i + 33];
                                const ggml_tensor * sc_qk     = cgraph->nodes[i + 34];
                                const ggml_tensor * q_res     = cgraph->nodes[i + 35];
                                const ggml_tensor * q_conv_v  = cgraph->nodes[i + 36];
                                const ggml_tensor * q_conv_3d = cgraph->nodes[i + 37];
                                const ggml_tensor * add_q     = cgraph->nodes[i + 38];
                                const ggml_tensor * q_norm    = cgraph->nodes[i + 39];
                                ggml_tensor       * out_q     = cgraph->nodes[i + 40];
                                const ggml_tensor * perm_k    = cgraph->nodes[i + 41];
                                const ggml_tensor * cont_k    = cgraph->nodes[i + 42];
                                const ggml_tensor * mean_k    = cgraph->nodes[i + 43];
                                const ggml_tensor * k_res     = cgraph->nodes[i + 44];
                                const ggml_tensor * k_conv_v  = cgraph->nodes[i + 45];
                                const ggml_tensor * k_conv_3d = cgraph->nodes[i + 46];
                                const ggml_tensor * add_k     = cgraph->nodes[i + 47];
                                const ggml_tensor * k_norm    = cgraph->nodes[i + 48];
                                const ggml_tensor * qk_t_3d   = cgraph->nodes[i + 49];
                                ggml_tensor       * out_k     = cgraph->nodes[i + 50];

                                const ggml_tensor * conv_states = conv_rs->src[0];
                                const ggml_tensor * s_copy_main = conv_rs->src[1];
                                const ggml_tensor * q_proj      = qk_flat->src[0];
                                const ggml_tensor * k_proj      = qk_flat->src[1];
                                const ggml_tensor * w_dw        = cast_dw->src[0];
                                const ggml_tensor * dw_bias     = (h_dw->src[0] == add_dw) ? h_dw->src[1] : ((h_dw->src[1] == add_dw) ? h_dw->src[0] : nullptr);
                                const ggml_tensor * w_grp       = (w0->op == GGML_OP_VIEW) ? w0->src[0] : nullptr;
                                const ggml_tensor * grp_bias    = (h_grp->src[0] == hout) ? h_grp->src[1] : ((h_grp->src[1] == hout) ? h_grp->src[0] : nullptr);
                                const ggml_tensor * qk_tmp      = (qk_t_3d->op == GGML_OP_RESHAPE) ? qk_t_3d->src[0] : nullptr;
                                const ggml_tensor * inp_pos     = out_q->src[1];

                                float s_mul = 0.0f, s_bias = 0.0f, eps_q = 0.0f, eps_k = 0.0f;
                                memcpy(&s_mul,  (const float *) sc_qk->op_params + 0, sizeof(float));
                                memcpy(&s_bias, (const float *) sc_qk->op_params + 1, sizeof(float));
                                memcpy(&eps_q,  q_norm->op_params, sizeof(float));
                                memcpy(&eps_k,  k_norm->op_params, sizeof(float));
                                const int n_rot      = ((const int32_t *) out_q->op_params)[1];
                                const int rope_mode  = ((const int32_t *) out_q->op_params)[2];
                                float freq_base = 0.0f, freq_scale = 0.0f, ext_factor = 0.0f, attn_factor = 0.0f;
                                memcpy(&freq_base,   (const int32_t *) out_q->op_params + 5, sizeof(float));
                                memcpy(&freq_scale,  (const int32_t *) out_q->op_params + 6, sizeof(float));
                                memcpy(&ext_factor,  (const int32_t *) out_q->op_params + 7, sizeof(float));
                                memcpy(&attn_factor, (const int32_t *) out_q->op_params + 8, sizeof(float));

                                const bool ok =
                                    conv_states && s_copy_main && q_proj && k_proj && w_dw && w_grp && qk_tmp && inp_pos &&
                                    conv_states->type == GGML_TYPE_F32 && s_copy_main->type == GGML_TYPE_I32 && s_copy_main->ne[0] == 1 &&
                                    prev_conv->src[0] == conv_rs && qk_3d->src[0] == qk_flat &&
                                    qk_pad->src[0] == prev_conv && qk_pad->src[1] == qk_3d &&
                                    qk_pad->ne[1] == 3 && qk_pad->ne[2] == 1 &&
                                    new_conv->src[0] == qk_pad && new_conv->view_offs == qk_pad->nb[1] &&
                                    dst_conv->op == GGML_OP_VIEW && cpy_conv->src[0] == new_conv && cpy_conv->src[1] == dst_conv &&
                                    ggml_is_contiguous(dst_conv) && dst_conv->type == GGML_TYPE_F32 &&
                                    x_dw0->src[0] == qk_pad && x_dw0->view_offs == 0 &&
                                    x_dw1->src[0] == qk_pad && x_dw1->view_offs == qk_pad->nb[1] &&
                                    tr_dw->src[0] == cast_dw && cont_dw->src[0] == tr_dw &&
                                    w_dw0->src[0] == cont_dw && w_dw1->src[0] == cont_dw &&
                                    w_dw0->view_offs == 0 && w_dw1->view_offs == cont_dw->nb[1] &&
                                    ((mul0->src[0] == x_dw0 && mul0->src[1] == w_dw0) || (mul0->src[1] == x_dw0 && mul0->src[0] == w_dw0)) &&
                                    ((mul1->src[0] == x_dw1 && mul1->src[1] == w_dw1) || (mul1->src[1] == x_dw1 && mul1->src[0] == w_dw1)) &&
                                    ((add_dw->src[0] == mul0 && add_dw->src[1] == mul1) || (add_dw->src[1] == mul0 && add_dw->src[0] == mul1)) &&
                                    hd4->src[0] == h_dw && sl0->src[0] == hd4 && sl1->src[0] == hd4 &&
                                    sl0->view_offs == 0 && sl1->view_offs == hd4->nb[2] &&
                                    w0->view_offs == 0 && w1->op == GGML_OP_VIEW && w1->src[0] == w_grp && w1->view_offs == w_grp->nb[3] &&
                                    mm0->src[0] == w0 && mm1->src[0] == w1 &&
                                    ((add01->src[0] == mm0 && add01->src[1] == mm1) || (add01->src[1] == mm0 && add01->src[0] == mm1)) &&
                                    hout->src[0] == add01 &&
                                    q_4d->op == GGML_OP_RESHAPE && q_4d->src[0] == q_proj &&
                                    k_4d->op == GGML_OP_RESHAPE && k_4d->src[0] == k_proj &&
                                    add_qk->src[0] == q_4d && add_qk->src[1] == k_4d &&
                                    sc_qk->src[0] == add_qk && s_mul == 0.5f && s_bias == 0.0f &&
                                    q_res->src[0] == sc_qk && q_conv_v->src[0] == h_grp && q_conv_v->view_offs == 0 &&
                                    q_conv_3d->src[0] == q_conv_v &&
                                    ((add_q->src[0] == q_res && add_q->src[1] == q_conv_3d) || (add_q->src[1] == q_res && add_q->src[0] == q_conv_3d)) &&
                                    q_norm->src[0] == add_q && out_q->src[0] == q_norm && out_q->src[2] == nullptr &&
                                    rope_mode == GGML_ROPE_TYPE_NEOX && ext_factor == 0.0f && attn_factor == 1.0f &&
                                    perm_k->src[0] == sc_qk && cont_k->src[0] == perm_k && mean_k->src[0] == cont_k &&
                                    k_res->src[0] == mean_k && k_conv_v->src[0] == h_grp &&
                                    k_conv_v->view_offs == (size_t) (out_q->ne[0] * out_q->ne[1]) * sizeof(float) &&
                                    k_conv_3d->src[0] == k_conv_v &&
                                    ((add_k->src[0] == k_res && add_k->src[1] == k_conv_3d) || (add_k->src[1] == k_res && add_k->src[0] == k_conv_3d)) &&
                                    k_norm->src[0] == add_k &&
                                    ((out_k->src[0] == k_norm && out_k->src[1] == qk_t_3d) || (out_k->src[1] == k_norm && out_k->src[0] == qk_t_3d)) &&
                                    eps_q == eps_k &&
                                    w_dw->type == GGML_TYPE_F16 && ggml_is_contiguous(w_dw) && w_dw->ne[0] == 2 &&
                                    w_grp->type == GGML_TYPE_F16 && ggml_is_contiguous(w_grp) && w_grp->ne[3] == 2 &&
                                    !(w_dw->buffer  && ggml_backend_buft_is_cuda_split(w_dw->buffer->buft)) &&
                                    !(w_grp->buffer && ggml_backend_buft_is_cuda_split(w_grp->buffer->buft)) &&
                                    q_proj->type == GGML_TYPE_F32 && ggml_is_contiguous(q_proj) &&
                                    k_proj->type == GGML_TYPE_F32 && ggml_is_contiguous(k_proj) &&
                                    qk_tmp->type == GGML_TYPE_F32 && ggml_is_contiguous(qk_tmp) &&
                                    out_q->type == GGML_TYPE_F32 && ggml_is_contiguous(out_q) &&
                                    out_k->type == GGML_TYPE_F32 && ggml_is_contiguous(out_k);
                                if (ok && ggml_cuda_op_zaya_cca_qk_bs1(
                                        *cuda_ctx, conv_states, s_copy_main, q_proj, k_proj,
                                        w_dw, dw_bias, w_grp, grp_bias, qk_tmp, inp_pos,
                                        eps_q, n_rot, freq_base, freq_scale, dst_conv, out_q, out_k)) {
                                    i += 50;
                                    continue;
                                }
                            }
                        }

                        // Pattern 6-CCA-V-BS1: Fused bs=1 ZAYA CCA Delayed-V state read + in-place update + concat (8 nodes -> 1 kernel).
                        if (i + 7 < cgraph->n_nodes &&
                            cgraph->nodes[i + 4]->op == GGML_OP_CPY &&
                            cgraph->nodes[i + 6]->op == GGML_OP_RESHAPE &&
                            cgraph->nodes[i + 7]->op == GGML_OP_CONCAT) {
                            const int idxs4[4] = { i + 0, i + 4, i + 6, i + 7 };
                            static const ggml_op ops4[4] = {
                                GGML_OP_GET_ROWS, GGML_OP_CPY, GGML_OP_RESHAPE, GGML_OP_CONCAT,
                            };
                            const int outs2[2] = { i + 4, i + 7 };
                            if (ggml_can_fuse_subgraph_ext(cgraph, idxs4, 4, ops4, outs2, 2)) {
                                const ggml_tensor * v_rs     = cgraph->nodes[i + 0];
                                const ggml_tensor * v_del_3d = cgraph->nodes[i + 1];
                                const ggml_tensor * v_last   = cgraph->nodes[i + 2];
                                ggml_tensor       * v_dst    = cgraph->nodes[i + 3];
                                const ggml_tensor * cpy_v    = cgraph->nodes[i + 4];
                                const ggml_tensor * v_cur_3d = cgraph->nodes[i + 5];
                                const ggml_tensor * v_prev   = cgraph->nodes[i + 6];
                                ggml_tensor       * v_full   = cgraph->nodes[i + 7];
                                const int32_t concat_dim = ggml_get_op_params_i32(v_full, 0);
                                const bool ok =
                                    v_del_3d->op == GGML_OP_RESHAPE && v_last->op == GGML_OP_VIEW &&
                                    v_dst->op == GGML_OP_VIEW && v_cur_3d->op == GGML_OP_RESHAPE &&
                                    v_last->src[0] == v_del_3d && v_last->view_offs == 0 &&
                                    cpy_v->src[0] == v_last && cpy_v->src[1] == v_dst &&
                                    v_prev->src[0] == v_rs &&
                                    v_full->src[0] == v_cur_3d && v_full->src[1] == v_prev && concat_dim == 0;
                                if (ok && ggml_cuda_op_zaya_cca_v_bs1(
                                        *cuda_ctx, v_rs->src[0], v_rs->src[1],
                                        v_cur_3d->src[0], v_del_3d->src[0], v_dst, v_full)) {
                                    i += 7;
                                    continue;
                                }
                            }
                        }
                    }

                    if (node->op == GGML_OP_ADD && i + 16 < cgraph->n_nodes &&
                        cgraph->nodes[i + 1]->op == GGML_OP_SCALE &&
                        cgraph->nodes[i + 2]->op == GGML_OP_RESHAPE) {
                        // Pattern 6-QK: Fused ZAYA CCA QK residual average + conv add + QK RMSNorm + qk_temp.
                        // Collapses 11 kernels/layer (440 launches/step) into 1 kernel.
                        auto try_fuse_zaya_qk = [&](bool multi_tok) -> bool {
                            const int n_total = multi_tok ? 19 : 17;
                            if (i + n_total - 1 >= cgraph->n_nodes) {
                                return false;
                            }
                            int     idxs[16];
                            ggml_op ops[16];
                            int     n_sub = 0;
                            int     out_q_idx = 0, out_k_idx = 0;
                            const ggml_tensor * q_conv_v = nullptr;
                            const ggml_tensor * k_conv_v = nullptr;
                            const ggml_tensor * q_conv_3d = nullptr;
                            const ggml_tensor * k_conv_3d = nullptr;
                            const ggml_tensor * add_q = nullptr;
                            const ggml_tensor * add_k = nullptr;
                            const ggml_tensor * q_norm = nullptr;
                            const ggml_tensor * k_norm = nullptr;
                            const ggml_tensor * qk_t_3d = nullptr;
                            ggml_tensor       * out_q = nullptr;
                            ggml_tensor       * out_k = nullptr;
                            const ggml_tensor * perm_k = nullptr;
                            const ggml_tensor * cont_k = nullptr;
                            const ggml_tensor * mean_k = nullptr;
                            const ggml_tensor * k_res  = nullptr;

                            if (!multi_tok) {
                                const int t_idxs[12] = {
                                    i + 0, i + 1, i + 2, i + 5, i + 6,
                                    i + 7, i + 8, i + 9, i + 10, i + 13, i + 14, i + 16
                                };
                                static const ggml_op t_ops[12] = {
                                    GGML_OP_ADD, GGML_OP_SCALE, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_RMS_NORM,
                                    GGML_OP_PERMUTE, GGML_OP_CONT, GGML_OP_MEAN, GGML_OP_RESHAPE,
                                    GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL,
                                };
                                for (int p = 0; p < 12; ++p) { idxs[p] = t_idxs[p]; ops[p] = t_ops[p]; }
                                n_sub = 12;
                                out_q_idx = i + 6; out_k_idx = i + 16;
                                q_conv_v  = cgraph->nodes[i + 3];
                                q_conv_3d = cgraph->nodes[i + 4];
                                add_q     = cgraph->nodes[i + 5];
                                q_norm    = cgraph->nodes[i + 6];
                                out_q     = cgraph->nodes[i + 6];
                                perm_k    = cgraph->nodes[i + 7];
                                cont_k    = cgraph->nodes[i + 8];
                                mean_k    = cgraph->nodes[i + 9];
                                k_res     = cgraph->nodes[i + 10];
                                k_conv_v  = cgraph->nodes[i + 11];
                                k_conv_3d = cgraph->nodes[i + 12];
                                add_k     = cgraph->nodes[i + 13];
                                k_norm    = cgraph->nodes[i + 14];
                                qk_t_3d   = cgraph->nodes[i + 15];
                                out_k     = cgraph->nodes[i + 16];
                                if (q_conv_v->op != GGML_OP_VIEW || q_conv_3d->op != GGML_OP_RESHAPE ||
                                    k_conv_v->op != GGML_OP_VIEW || k_conv_3d->op != GGML_OP_RESHAPE ||
                                    qk_t_3d->op != GGML_OP_RESHAPE ||
                                    q_conv_3d->src[0] != q_conv_v || k_conv_3d->src[0] != k_conv_v) {
                                    return false;
                                }
                            } else {
                                const int t_idxs[16] = {
                                    i + 0, i + 1, i + 2, i + 4, i + 5, i + 6, i + 7,
                                    i + 8, i + 9, i + 10, i + 11, i + 13, i + 14, i + 15, i + 16, i + 18
                                };
                                static const ggml_op t_ops[16] = {
                                    GGML_OP_ADD, GGML_OP_SCALE, GGML_OP_RESHAPE, GGML_OP_CONT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_RMS_NORM,
                                    GGML_OP_PERMUTE, GGML_OP_CONT, GGML_OP_MEAN, GGML_OP_RESHAPE,
                                    GGML_OP_CONT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL,
                                };
                                for (int p = 0; p < 16; ++p) { idxs[p] = t_idxs[p]; ops[p] = t_ops[p]; }
                                n_sub = 16;
                                out_q_idx = i + 7; out_k_idx = i + 18;
                                q_conv_v  = cgraph->nodes[i + 3];
                                const ggml_tensor * q_conv_c = cgraph->nodes[i + 4];
                                q_conv_3d = cgraph->nodes[i + 5];
                                add_q     = cgraph->nodes[i + 6];
                                q_norm    = cgraph->nodes[i + 7];
                                out_q     = cgraph->nodes[i + 7];
                                perm_k    = cgraph->nodes[i + 8];
                                cont_k    = cgraph->nodes[i + 9];
                                mean_k    = cgraph->nodes[i + 10];
                                k_res     = cgraph->nodes[i + 11];
                                k_conv_v  = cgraph->nodes[i + 12];
                                const ggml_tensor * k_conv_c = cgraph->nodes[i + 13];
                                k_conv_3d = cgraph->nodes[i + 14];
                                add_k     = cgraph->nodes[i + 15];
                                k_norm    = cgraph->nodes[i + 16];
                                qk_t_3d   = cgraph->nodes[i + 17];
                                out_k     = cgraph->nodes[i + 18];
                                if (q_conv_v->op != GGML_OP_VIEW || k_conv_v->op != GGML_OP_VIEW ||
                                    qk_t_3d->op != GGML_OP_RESHAPE ||
                                    q_conv_c->src[0] != q_conv_v || q_conv_3d->src[0] != q_conv_c ||
                                    k_conv_c->src[0] != k_conv_v || k_conv_3d->src[0] != k_conv_c) {
                                    return false;
                                }
                            }

                            const int outs2[2] = { out_q_idx, out_k_idx };
                            if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs2, 2)) {
                                return false;
                            }
                            const ggml_tensor * add_qk = cgraph->nodes[i + 0];
                            const ggml_tensor * sc_qk  = cgraph->nodes[i + 1];
                            const ggml_tensor * q_res  = cgraph->nodes[i + 2];
                            const ggml_tensor * q_4d   = add_qk->src[0];
                            const ggml_tensor * k_4d   = add_qk->src[1];
                            const ggml_tensor * q_proj = (q_4d && q_4d->op == GGML_OP_RESHAPE) ? q_4d->src[0] : nullptr;
                            const ggml_tensor * k_proj = (k_4d && k_4d->op == GGML_OP_RESHAPE) ? k_4d->src[0] : nullptr;
                            const ggml_tensor * h_grp  = q_conv_v->src[0];
                            const ggml_tensor * qk_tmp = qk_t_3d->src[0];
                            float s_mul = 0.0f, s_bias = 0.0f, eps_q = 0.0f, eps_k = 0.0f;
                            memcpy(&s_mul,  (const float *) sc_qk->op_params + 0, sizeof(float));
                            memcpy(&s_bias, (const float *) sc_qk->op_params + 1, sizeof(float));
                            memcpy(&eps_q,  q_norm->op_params, sizeof(float));
                            memcpy(&eps_k,  k_norm->op_params, sizeof(float));

                            const bool ok =
                                q_proj && k_proj && h_grp && qk_tmp &&
                                k_conv_v->src[0] == h_grp &&
                                sc_qk->src[0] == add_qk && s_mul == 0.5f && s_bias == 0.0f &&
                                q_res->src[0] == sc_qk && perm_k->src[0] == sc_qk &&
                                cont_k->src[0] == perm_k && mean_k->src[0] == cont_k && k_res->src[0] == mean_k &&
                                ((add_q->src[0] == q_res && add_q->src[1] == q_conv_3d) ||
                                 (add_q->src[1] == q_res && add_q->src[0] == q_conv_3d)) &&
                                ((add_k->src[0] == k_res && add_k->src[1] == k_conv_3d) ||
                                 (add_k->src[1] == k_res && add_k->src[0] == k_conv_3d)) &&
                                q_norm->src[0] == add_q && k_norm->src[0] == add_k &&
                                ((out_k->src[0] == k_norm && out_k->src[1] == qk_t_3d) ||
                                 (out_k->src[1] == k_norm && out_k->src[0] == qk_t_3d)) &&
                                eps_q == eps_k &&
                                q_proj->type == GGML_TYPE_F32 && ggml_is_contiguous(q_proj) &&
                                k_proj->type == GGML_TYPE_F32 && ggml_is_contiguous(k_proj) &&
                                h_grp->type  == GGML_TYPE_F32 && ggml_is_contiguous(h_grp) &&
                                qk_tmp->type == GGML_TYPE_F32 && ggml_is_contiguous(qk_tmp) &&
                                out_q->type  == GGML_TYPE_F32 && ggml_is_contiguous(out_q) &&
                                out_k->type  == GGML_TYPE_F32 && ggml_is_contiguous(out_k) &&
                                (out_q->ne[0] == 128 || out_q->ne[0] == 64) &&
                                out_q->ne[0] == out_k->ne[0] &&
                                out_q->ne[2] == out_k->ne[2] && out_q->ne[3] == 1 && out_k->ne[3] == 1 &&
                                out_q->ne[1] % out_k->ne[1] == 0 &&
                                q_conv_v->view_offs == 0 &&
                                k_conv_v->view_offs == (size_t) (out_q->ne[0] * out_q->ne[1]) * sizeof(float) &&
                                h_grp->ne[0] == out_q->ne[0] * (out_q->ne[1] + out_k->ne[1]) &&
                                qk_tmp->ne[0] == out_k->ne[1] && qk_tmp->ne[1] == 1 &&
                                !ggml_cuda_tensors_overlap(out_q, q_proj) &&
                                !ggml_cuda_tensors_overlap(out_q, k_proj) &&
                                !ggml_cuda_tensors_overlap(out_q, h_grp) &&
                                !ggml_cuda_tensors_overlap(out_k, q_proj) &&
                                !ggml_cuda_tensors_overlap(out_k, k_proj) &&
                                !ggml_cuda_tensors_overlap(out_k, h_grp) &&
                                !ggml_cuda_tensors_overlap(out_q, out_k);
                            if (!ok) {
                                return false;
                            }
                            ggml_cuda_op_zaya_cca_qk_norm(*cuda_ctx, q_proj, k_proj, h_grp, qk_tmp, eps_q, out_q, out_k);
                            i += n_total - 1;
                            return true;
                        };
                        if (try_fuse_zaya_qk(true) || try_fuse_zaya_qk(false)) {
                            continue;
                        }
                    }

                    if (node->op == GGML_OP_ADD && i + 1 < cgraph->n_nodes &&
                        node->type == GGML_TYPE_F32 && ggml_is_contiguous(node)) {
                        static const ggml_op ops2_as[2] = { GGML_OP_ADD, GGML_OP_SCALE };
                        const int out2_as = i + 1;
                        if (ggml_can_fuse_subgraph(cgraph, i, 2, ops2_as, &out2_as, 1)) {
                            const ggml_tensor * a  = node->src[0];
                            const ggml_tensor * b  = node->src[1];
                            ggml_tensor       * sc = cgraph->nodes[i + 1];
                            if (sc->src[0] == node &&
                                a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 && sc->type == GGML_TYPE_F32 &&
                                ggml_is_contiguous(a) && ggml_is_contiguous(b) && ggml_is_contiguous(sc) &&
                                ggml_are_same_shape(a, sc) && ggml_are_same_shape(b, sc) &&
                                (sc->data == a->data || !ggml_cuda_tensors_overlap(sc, a)) &&
                                (sc->data == b->data || !ggml_cuda_tensors_overlap(sc, b))) {
                                ggml_cuda_op_add_scale(
                                    *cuda_ctx, a, b,
                                    ggml_get_op_params_f32(sc, 0),
                                    ggml_get_op_params_f32(sc, 1),
                                    sc);
                                i += 1;
                                continue;
                            }
                        }
                    }

                    if (node->op == GGML_OP_CPY && i + 20 < cgraph->n_nodes &&
                        cgraph->nodes[i + 1]->op == GGML_OP_TRANSPOSE &&
                        cgraph->nodes[i + 2]->op == GGML_OP_CONT &&
                        cgraph->nodes[i + 4]->op == GGML_OP_MUL &&
                        cgraph->nodes[i + 7]->op == GGML_OP_MUL &&
                        cgraph->nodes[i + 8]->op == GGML_OP_ADD &&
                        cgraph->nodes[i + 9]->op == GGML_OP_ADD &&
                        cgraph->nodes[i + 10]->op == GGML_OP_RESHAPE) {
                        // Pattern 6-DW+Grp: Fused ZAYA CCA Depthwise (d_k=2, F16) + Grouped (g_k=2, F16) Conv1d.
                        // Eliminates F16->F32 cast, transpose, 2x mul, 2x add, and intermediate h_dw buffer.
                        auto try_fuse_zaya_dw_grp = [&](bool multi_tok) -> bool {
                            const int n_total = multi_tok ? 25 : 21;
                            if (i + n_total - 1 >= cgraph->n_nodes) {
                                return false;
                            }
                            int     idxs[24];
                            ggml_op ops[24];
                            int     n_sub = 0;
                            const ggml_tensor * mm0   = nullptr;
                            const ggml_tensor * mm1   = nullptr;
                            const ggml_tensor * add01 = nullptr;
                            const ggml_tensor * hout  = nullptr;
                            ggml_tensor       * dst_n = nullptr;
                            const ggml_tensor * sl0   = cgraph->nodes[i + 11];
                            const ggml_tensor * sl1   = nullptr;
                            const ggml_tensor * w0    = nullptr;
                            const ggml_tensor * w1    = nullptr;

                            if (multi_tok) {
                                const int t_idxs[23] = {
                                    i + 0, i + 1, i + 2, i + 3, i + 4, i + 6, i + 7, i + 8, i + 9, i + 10,
                                    i + 11, i + 12, i + 13, i + 14, i + 16, i + 17, i + 18, i + 19,
                                    i + 20, i + 21, i + 22, i + 23, i + 24
                                };
                                static const ggml_op t_ops[23] = {
                                    GGML_OP_CPY, GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_VIEW, GGML_OP_MUL,
                                    GGML_OP_VIEW, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_RESHAPE,
                                    GGML_OP_VIEW, GGML_OP_PERMUTE, GGML_OP_CONT, GGML_OP_MUL_MAT,
                                    GGML_OP_VIEW, GGML_OP_PERMUTE, GGML_OP_CONT, GGML_OP_MUL_MAT,
                                    GGML_OP_ADD, GGML_OP_PERMUTE, GGML_OP_CONT, GGML_OP_RESHAPE, GGML_OP_ADD,
                                };
                                for (int p = 0; p < 23; ++p) { idxs[p] = t_idxs[p]; ops[p] = t_ops[p]; }
                                n_sub = 23;
                                mm0   = cgraph->nodes[i + 14];
                                sl1   = cgraph->nodes[i + 16];
                                mm1   = cgraph->nodes[i + 19];
                                add01 = cgraph->nodes[i + 20];
                                hout  = cgraph->nodes[i + 23];
                                dst_n = cgraph->nodes[i + 24];
                            } else {
                                const int t_idxs[19] = {
                                    i + 0, i + 1, i + 2, i + 3, i + 4, i + 6, i + 7, i + 8, i + 9, i + 10,
                                    i + 11, i + 12, i + 13, i + 15, i + 16, i + 17, i + 18, i + 19, i + 20
                                };
                                static const ggml_op t_ops[19] = {
                                    GGML_OP_CPY, GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_VIEW, GGML_OP_MUL,
                                    GGML_OP_VIEW, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_RESHAPE,
                                    GGML_OP_VIEW, GGML_OP_RESHAPE, GGML_OP_MUL_MAT,
                                    GGML_OP_VIEW, GGML_OP_RESHAPE, GGML_OP_MUL_MAT,
                                    GGML_OP_ADD, GGML_OP_RESHAPE, GGML_OP_ADD,
                                };
                                for (int p = 0; p < 19; ++p) { idxs[p] = t_idxs[p]; ops[p] = t_ops[p]; }
                                n_sub = 19;
                                mm0   = cgraph->nodes[i + 13];
                                sl1   = cgraph->nodes[i + 15];
                                mm1   = cgraph->nodes[i + 17];
                                add01 = cgraph->nodes[i + 18];
                                hout  = cgraph->nodes[i + 19];
                                dst_n = cgraph->nodes[i + 20];
                            }

                            const int out_idx = i + n_total - 1;
                            if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, &out_idx, 1)) {
                                return false;
                            }
                            const ggml_tensor * cast_dw  = cgraph->nodes[i + 0];
                            const ggml_tensor * tr_dw    = cgraph->nodes[i + 1];
                            const ggml_tensor * cont_dw  = cgraph->nodes[i + 2];
                            const ggml_tensor * w_dw0    = cgraph->nodes[i + 3];
                            const ggml_tensor * mul0     = cgraph->nodes[i + 4];
                            const ggml_tensor * x_dw1    = cgraph->nodes[i + 5];
                            const ggml_tensor * w_dw1    = cgraph->nodes[i + 6];
                            const ggml_tensor * mul1     = cgraph->nodes[i + 7];
                            const ggml_tensor * add_dw   = cgraph->nodes[i + 8];
                            const ggml_tensor * h_dw     = cgraph->nodes[i + 9];
                            const ggml_tensor * hd4      = cgraph->nodes[i + 10];

                            const ggml_tensor * x_dw0    = (mul0->src[0] == w_dw0) ? mul0->src[1] : ((mul0->src[1] == w_dw0) ? mul0->src[0] : nullptr);
                            const ggml_tensor * pad_in   = (x_dw0 && x_dw0->op == GGML_OP_VIEW) ? x_dw0->src[0] : nullptr;
                            const ggml_tensor * w_dw     = cast_dw->src[0];
                            const ggml_tensor * dw_bias  = (h_dw->src[0] == add_dw) ? h_dw->src[1] : ((h_dw->src[1] == add_dw) ? h_dw->src[0] : nullptr);
                            w0 = mm0->src[0];
                            w1 = mm1->src[0];
                            const ggml_tensor * w_grp    = (w0 && w0->op == GGML_OP_VIEW) ? w0->src[0] : nullptr;
                            const ggml_tensor * grp_bias = (dst_n->src[0] == hout) ? dst_n->src[1] : ((dst_n->src[1] == hout) ? dst_n->src[0] : nullptr);

                            const bool ok =
                                pad_in && w_dw && w_grp &&
                                x_dw1 && x_dw1->op == GGML_OP_VIEW && x_dw1->src[0] == pad_in &&
                                x_dw0->view_offs == 0 && x_dw1->view_offs == pad_in->nb[1] &&
                                tr_dw->src[0] == cast_dw && cont_dw->src[0] == tr_dw &&
                                w_dw0->src[0] == cont_dw && w_dw1->src[0] == cont_dw &&
                                w_dw0->view_offs == 0 && w_dw1->view_offs == cont_dw->nb[1] &&
                                ((mul1->src[0] == x_dw1 && mul1->src[1] == w_dw1) ||
                                 (mul1->src[1] == x_dw1 && mul1->src[0] == w_dw1)) &&
                                ((add_dw->src[0] == mul0 && add_dw->src[1] == mul1) ||
                                 (add_dw->src[1] == mul0 && add_dw->src[0] == mul1)) &&
                                hd4->src[0] == h_dw && sl0->src[0] == hd4 && sl1->src[0] == hd4 &&
                                w1 && w1->op == GGML_OP_VIEW && w1->src[0] == w_grp &&
                                ((add01->src[0] == mm0 && add01->src[1] == mm1) ||
                                 (add01->src[1] == mm0 && add01->src[0] == mm1)) &&
                                pad_in->type == GGML_TYPE_F32 && ggml_is_contiguous(pad_in) && pad_in->ne[3] == 1 &&
                                w_dw->type == GGML_TYPE_F16 && ggml_is_contiguous(w_dw) &&
                                w_dw->ne[0] == 2 && w_dw->ne[1] == pad_in->ne[0] && w_dw->ne[2] == 1 &&
                                w_grp->type == GGML_TYPE_F16 && ggml_is_contiguous(w_grp) &&
                                w_grp->ne[0] == w_grp->ne[1] && (w_grp->ne[0] == 128 || w_grp->ne[0] == 64) &&
                                w_grp->ne[3] == 2 &&
                                w0->view_offs == 0 && w1->view_offs == w_grp->nb[3] &&
                                sl0->view_offs == 0 && sl1->view_offs == hd4->nb[2] &&
                                hd4->ne[0] == w_grp->ne[0] && hd4->ne[1] == w_grp->ne[2] &&
                                sl0->ne[2] == pad_in->ne[1] - 2 && sl1->ne[2] == sl0->ne[2] &&
                                dst_n->type == GGML_TYPE_F32 && ggml_is_contiguous(dst_n) &&
                                dst_n->ne[0] == pad_in->ne[0] && dst_n->ne[1] == sl0->ne[2] * pad_in->ne[2] &&
                                (!dw_bias || (dw_bias->type == GGML_TYPE_F32 && ggml_is_contiguous(dw_bias) &&
                                              dw_bias->ne[0] == pad_in->ne[0] && dw_bias->ne[1] == 1)) &&
                                (!grp_bias || (grp_bias->type == GGML_TYPE_F32 && ggml_is_contiguous(grp_bias) &&
                                               grp_bias->ne[0] == dst_n->ne[0] && grp_bias->ne[1] == 1)) &&
                                !(w_dw->buffer  && ggml_backend_buft_is_cuda_split(w_dw->buffer->buft)) &&
                                !(w_grp->buffer && ggml_backend_buft_is_cuda_split(w_grp->buffer->buft)) &&
                                !ggml_cuda_tensors_overlap(dst_n, pad_in);
                            if (!ok) {
                                return false;
                            }
                            ggml_cuda_op_zaya_cca_conv_dw_grp(
                                *cuda_ctx, pad_in, w_dw, dw_bias, w_grp, grp_bias,
                                w_grp->ne[0], w_grp->ne[2], sl0->ne[2], dst_n);
                            i += n_total - 1;
                            return true;
                        };
                        if (try_fuse_zaya_dw_grp(true) || try_fuse_zaya_dw_grp(false)) {
                            continue;
                        }
                    }

                    if (node->op == GGML_OP_CONT && i + 11 < cgraph->n_nodes &&
                        cgraph->nodes[i + 1]->op == GGML_OP_MUL_MAT &&
                        cgraph->nodes[i + 5]->op == GGML_OP_CONT &&
                        cgraph->nodes[i + 6]->op == GGML_OP_MUL_MAT &&
                        cgraph->nodes[i + 7]->op == GGML_OP_ADD &&
                        cgraph->nodes[i + 8]->op == GGML_OP_PERMUTE &&
                        cgraph->nodes[i + 9]->op == GGML_OP_CONT &&
                        cgraph->nodes[i + 10]->op == GGML_OP_RESHAPE &&
                        cgraph->nodes[i + 11]->op == GGML_OP_ADD) {
                        // Pattern 6a: Fused ZAYA CCA grouped Conv1d (slice_tok > 1, g_k = 2, F16 weights):
                        //   CONT(p0) -> MUL_MAT(w0, h0) -> [VIEW(w1), VIEW(sl1), PERMUTE(p1)]
                        //   -> CONT(p1) -> MUL_MAT(w1, h1) -> ADD -> PERMUTE -> CONT -> RESHAPE -> ADD(bias)
                        const int idxs9[9] = { i + 0, i + 1, i + 5, i + 6, i + 7, i + 8, i + 9, i + 10, i + 11 };
                        static const ggml_op ops9c[9] = {
                            GGML_OP_CONT, GGML_OP_MUL_MAT, GGML_OP_CONT, GGML_OP_MUL_MAT,
                            GGML_OP_ADD, GGML_OP_PERMUTE, GGML_OP_CONT, GGML_OP_RESHAPE, GGML_OP_ADD,
                        };
                        const int out9c = i + 11;
                        if (ggml_can_fuse_subgraph_ext(cgraph, idxs9, 9, ops9c, &out9c, 1)) {
                            const ggml_tensor * c0    = cgraph->nodes[i + 0];
                            const ggml_tensor * mm0   = cgraph->nodes[i + 1];
                            const ggml_tensor * c1    = cgraph->nodes[i + 5];
                            const ggml_tensor * mm1   = cgraph->nodes[i + 6];
                            const ggml_tensor * add01 = cgraph->nodes[i + 7];
                            const ggml_tensor * pout  = cgraph->nodes[i + 8];
                            const ggml_tensor * cout  = cgraph->nodes[i + 9];
                            const ggml_tensor * hout  = cgraph->nodes[i + 10];
                            ggml_tensor       * dst_n = cgraph->nodes[i + 11];

                            const ggml_tensor * w0    = mm0->src[0];
                            const ggml_tensor * w1    = mm1->src[0];
                            const ggml_tensor * p0    = c0->src[0];
                            const ggml_tensor * p1    = c1->src[0];
                            const ggml_tensor * sl0   = (p0 && p0->op == GGML_OP_PERMUTE) ? p0->src[0] : nullptr;
                            const ggml_tensor * sl1   = (p1 && p1->op == GGML_OP_PERMUTE) ? p1->src[0] : nullptr;
                            const ggml_tensor * hd4   = (sl0 && sl0->op == GGML_OP_VIEW) ? sl0->src[0] : nullptr;
                            const ggml_tensor * h_dw  = (hd4 && hd4->op == GGML_OP_RESHAPE) ? hd4->src[0] : nullptr;
                            const ggml_tensor * w_grp = (w0 && w0->op == GGML_OP_VIEW) ? w0->src[0] : nullptr;
                            const ggml_tensor * bias  = (dst_n->src[0] == hout) ? dst_n->src[1] : ((dst_n->src[1] == hout) ? dst_n->src[0] : nullptr);

                            const bool ok =
                                h_dw && w_grp && sl1 && sl1->op == GGML_OP_VIEW && sl1->src[0] == hd4 &&
                                w1 && w1->op == GGML_OP_VIEW && w1->src[0] == w_grp &&
                                mm0->src[1] == c0 && mm1->src[1] == c1 &&
                                ((add01->src[0] == mm0 && add01->src[1] == mm1) ||
                                 (add01->src[1] == mm0 && add01->src[0] == mm1)) &&
                                pout->src[0] == add01 && cout->src[0] == pout && hout->src[0] == cout &&
                                h_dw->type == GGML_TYPE_F32 && ggml_is_contiguous(h_dw) && h_dw->ne[3] == 1 &&
                                w_grp->type == GGML_TYPE_F16 && ggml_is_contiguous(w_grp) &&
                                w_grp->ne[0] == w_grp->ne[1] && (w_grp->ne[0] == 128 || w_grp->ne[0] == 64) &&
                                w_grp->ne[3] == 2 &&
                                w0->view_offs == 0 && w1->view_offs == w_grp->nb[3] &&
                                sl0->view_offs == 0 && sl1->view_offs == hd4->nb[2] &&
                                hd4->ne[0] == w_grp->ne[0] && hd4->ne[1] == w_grp->ne[2] &&
                                sl0->ne[2] == h_dw->ne[1] - 1 && sl1->ne[2] == sl0->ne[2] &&
                                dst_n->type == GGML_TYPE_F32 && ggml_is_contiguous(dst_n) &&
                                dst_n->ne[0] == h_dw->ne[0] && dst_n->ne[1] == sl0->ne[2] * h_dw->ne[2] &&
                                (!bias || (bias->type == GGML_TYPE_F32 && ggml_is_contiguous(bias) &&
                                           bias->ne[0] == dst_n->ne[0] && bias->ne[1] == 1 && bias->ne[2] == 1)) &&
                                !(w_grp->buffer && ggml_backend_buft_is_cuda_split(w_grp->buffer->buft)) &&
                                !ggml_cuda_tensors_overlap(dst_n, h_dw);
                            if (ok) {
                                ggml_cuda_op_zaya_cca_conv_grp(
                                    *cuda_ctx, h_dw, w_grp, bias, w_grp->ne[0], w_grp->ne[2], sl0->ne[2], dst_n);
                                i += 11;
                                continue;
                            }
                        }
                    }

                    if (node->op == GGML_OP_MUL_MAT && i + 7 < cgraph->n_nodes &&
                        cgraph->nodes[i + 4]->op == GGML_OP_MUL_MAT &&
                        cgraph->nodes[i + 5]->op == GGML_OP_ADD &&
                        cgraph->nodes[i + 6]->op == GGML_OP_RESHAPE &&
                        cgraph->nodes[i + 7]->op == GGML_OP_ADD) {
                        // Pattern 6b: Fused ZAYA CCA grouped Conv1d (slice_tok == 1, g_k = 2, F16 weights):
                        //   MUL_MAT(w0, h0) -> [VIEW(w1), VIEW(sl1), RESHAPE(h1)] -> MUL_MAT(w1, h1) -> ADD -> RESHAPE -> ADD(bias)
                        const int idxs5[5] = { i + 0, i + 4, i + 5, i + 6, i + 7 };
                        static const ggml_op ops5c[5] = {
                            GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_ADD, GGML_OP_RESHAPE, GGML_OP_ADD,
                        };
                        const int out5c = i + 7;
                        if (ggml_can_fuse_subgraph_ext(cgraph, idxs5, 5, ops5c, &out5c, 1)) {
                            const ggml_tensor * mm0   = cgraph->nodes[i + 0];
                            const ggml_tensor * mm1   = cgraph->nodes[i + 4];
                            const ggml_tensor * add01 = cgraph->nodes[i + 5];
                            const ggml_tensor * hout  = cgraph->nodes[i + 6];
                            ggml_tensor       * dst_n = cgraph->nodes[i + 7];

                            const ggml_tensor * w0    = mm0->src[0];
                            const ggml_tensor * h0    = mm0->src[1];
                            const ggml_tensor * w1    = mm1->src[0];
                            const ggml_tensor * h1    = mm1->src[1];
                            const ggml_tensor * sl0   = (h0 && h0->op == GGML_OP_RESHAPE) ? h0->src[0] : nullptr;
                            const ggml_tensor * sl1   = (h1 && h1->op == GGML_OP_RESHAPE) ? h1->src[0] : nullptr;
                            const ggml_tensor * hd4   = (sl0 && sl0->op == GGML_OP_VIEW) ? sl0->src[0] : nullptr;
                            const ggml_tensor * h_dw  = (hd4 && hd4->op == GGML_OP_RESHAPE) ? hd4->src[0] : nullptr;
                            const ggml_tensor * w_grp = (w0 && w0->op == GGML_OP_VIEW) ? w0->src[0] : nullptr;
                            const ggml_tensor * bias  = (dst_n->src[0] == hout) ? dst_n->src[1] : ((dst_n->src[1] == hout) ? dst_n->src[0] : nullptr);

                            const bool ok =
                                h_dw && w_grp && sl1 && sl1->op == GGML_OP_VIEW && sl1->src[0] == hd4 &&
                                w1 && w1->op == GGML_OP_VIEW && w1->src[0] == w_grp &&
                                ((add01->src[0] == mm0 && add01->src[1] == mm1) ||
                                 (add01->src[1] == mm0 && add01->src[0] == mm1)) &&
                                hout->src[0] == add01 &&
                                h_dw->type == GGML_TYPE_F32 && ggml_is_contiguous(h_dw) && h_dw->ne[1] == 2 && h_dw->ne[3] == 1 &&
                                w_grp->type == GGML_TYPE_F16 && ggml_is_contiguous(w_grp) &&
                                w_grp->ne[0] == w_grp->ne[1] && (w_grp->ne[0] == 128 || w_grp->ne[0] == 64) &&
                                w_grp->ne[3] == 2 &&
                                w0->view_offs == 0 && w1->view_offs == w_grp->nb[3] &&
                                sl0->view_offs == 0 && sl1->view_offs == hd4->nb[2] &&
                                hd4->ne[0] == w_grp->ne[0] && hd4->ne[1] == w_grp->ne[2] &&
                                sl0->ne[2] == 1 && sl1->ne[2] == 1 &&
                                dst_n->type == GGML_TYPE_F32 && ggml_is_contiguous(dst_n) &&
                                dst_n->ne[0] == h_dw->ne[0] && dst_n->ne[1] == h_dw->ne[2] &&
                                (!bias || (bias->type == GGML_TYPE_F32 && ggml_is_contiguous(bias) &&
                                           bias->ne[0] == dst_n->ne[0] && bias->ne[1] == 1 && bias->ne[2] == 1)) &&
                                !(w_grp->buffer && ggml_backend_buft_is_cuda_split(w_grp->buffer->buft)) &&
                                !ggml_cuda_tensors_overlap(dst_n, h_dw);
                            if (ok) {
                                ggml_cuda_op_zaya_cca_conv_grp(
                                    *cuda_ctx, h_dw, w_grp, bias, w_grp->ne[0], w_grp->ne[2], 1, dst_n);
                                i += 7;
                                continue;
                            }
                        }
                    }

                    if (node->op == GGML_OP_MUL_MAT && i + 1 < cgraph->n_nodes) {
                        // Pattern 4-WoRes: Fused Q8_0 DP4A wo projection + 5-op affine residual blend (6 nodes -> 1 kernel).
                        // Eliminates quantize_q8_1 + mul_mat_vec_q(wo) + k_affine_res_blend_f32 (-80 launches/tok).
                        if (i + 5 < cgraph->n_nodes &&
                            node->src[0] && node->src[0]->type == GGML_TYPE_Q8_0 &&
                            !(node->src[0]->buffer && ggml_backend_buft_is_cuda_split(node->src[0]->buffer->buft)) &&
                            node->src[1] && node->src[1]->ne[1] <= 8) {
                            static const ggml_op ops6w[6] = {
                                GGML_OP_MUL_MAT, GGML_OP_ADD, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_MUL, GGML_OP_ADD,
                            };
                            const int out6w = i + 5;
                            if (ggml_can_fuse_subgraph(cgraph, i, 6, ops6w, &out6w, 1)) {
                                const ggml_tensor * mm  = cgraph->nodes[i + 0];
                                const ggml_tensor * a1  = cgraph->nodes[i + 1];
                                const ggml_tensor * m1  = cgraph->nodes[i + 2];
                                const ggml_tensor * a2  = cgraph->nodes[i + 3];
                                const ggml_tensor * m2  = cgraph->nodes[i + 4];
                                ggml_tensor       * out = cgraph->nodes[i + 5];
                                const bool out_ok = out->type == GGML_TYPE_F32 && ggml_is_contiguous(out) &&
                                                    out->ne[2] == 1 && out->ne[3] == 1 &&
                                                    ((out->src[0] == m1 && out->src[1] == m2) ||
                                                     (out->src[1] == m1 && out->src[0] == m2));
                                if (out_ok) {
                                    auto is_vec_param = [&](const ggml_tensor * t) {
                                        return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
                                               (t->ne[0] == out->ne[0] || t->ne[0] == 1) &&
                                               t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1;
                                    };
                                    auto is_main_act = [&](const ggml_tensor * t) {
                                        return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
                                               ggml_are_same_shape(t, out);
                                    };
                                    const ggml_tensor * hb = (a1->src[0] == mm) ? a1->src[1]
                                                           : (a1->src[1] == mm ? a1->src[0] : nullptr);
                                    const ggml_tensor * hs = (m1->src[0] == a1) ? m1->src[1]
                                                           : (m1->src[1] == a1 ? m1->src[0] : nullptr);
                                    const ggml_tensor * r  = is_main_act(a2->src[0]) ? a2->src[0]
                                                           : (is_main_act(a2->src[1]) ? a2->src[1] : nullptr);
                                    const ggml_tensor * rb = (r == a2->src[0]) ? a2->src[1] : a2->src[0];
                                    const ggml_tensor * rs = (m2->src[0] == a2) ? m2->src[1]
                                                           : (m2->src[1] == a2 ? m2->src[0] : nullptr);
                                    if (hb && r && is_vec_param(hb) && is_vec_param(hs) && is_vec_param(rb) && is_vec_param(rs)) {
                                        if (ggml_cuda_op_zaya_wo_res_q8_0(
                                                *cuda_ctx, mm->src[0], mm->src[1], hb, hs, r, rb, rs, out)) {
                                            i += 5;
                                            continue;
                                        }
                                    }
                                }
                            }
                        }

                        // Pattern 4: Fused ZAYA router down-projection:
                        //   4a (layers 1..39): (cur @ W^T + bias) + (prev_h * eda_scale)
                        //   4b (layer 0):       cur @ W^T + bias
                        // Replaces slow small-N F32 hipBLASLt MT16x16x8 + elementwise EDA ops.
                        auto is_zaya_down_mm = [&](const ggml_tensor * mm, const ggml_tensor * add_b, const ggml_tensor *& bias_out) -> bool {
                            const ggml_tensor * w = mm->src[0];
                            const ggml_tensor * x = mm->src[1];
                            if (!w || !x || w->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32) {
                                return false;
                            }
                            if (!ggml_is_contiguous(w) || !ggml_is_contiguous(x) ||
                                (w->buffer && ggml_backend_buft_is_cuda_split(w->buffer->buft))) {
                                return false;
                            }
                            if (w->ne[2] != 1 || w->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1 ||
                                (w->ne[0] & 3) != 0 || w->ne[1] > 512 || x->ne[1] > 4096 ||
                                ((((uintptr_t) w->data) & 15) != 0) || ((((uintptr_t) x->data) & 15) != 0)) {
                                return false;
                            }
                            const ggml_tensor * b = (add_b->src[0] == mm) ? add_b->src[1] : ((add_b->src[1] == mm) ? add_b->src[0] : nullptr);
                            if (!b || b->type != GGML_TYPE_F32 || !ggml_is_contiguous(b) ||
                                b->ne[0] != w->ne[1] || b->ne[1] != 1 || b->ne[2] != 1 || b->ne[3] != 1) {
                                return false;
                            }
                            bias_out = b;
                            return true;
                        };

                        bool fused_router_down = false;
                        if (i + 3 < cgraph->n_nodes) {
                            static const ggml_op ops4d[4] = {
                                GGML_OP_MUL_MAT,
                                GGML_OP_ADD,
                                GGML_OP_MUL,
                                GGML_OP_ADD,
                            };
                            const int out4d = i + 3;
                            if (ggml_can_fuse_subgraph(cgraph, i, 4, ops4d, &out4d, 1)) {
                                const ggml_tensor * mm      = cgraph->nodes[i + 0];
                                const ggml_tensor * add_b   = cgraph->nodes[i + 1];
                                const ggml_tensor * eda_mul = cgraph->nodes[i + 2];
                                ggml_tensor       * out     = cgraph->nodes[i + 3];
                                const ggml_tensor * bias    = nullptr;
                                if (out->type == GGML_TYPE_F32 && ggml_is_contiguous(out) &&
                                    ((out->src[0] == add_b && out->src[1] == eda_mul) ||
                                     (out->src[1] == add_b && out->src[0] == eda_mul)) &&
                                    is_zaya_down_mm(mm, add_b, bias)) {
                                    const ggml_tensor * m0 = eda_mul->src[0];
                                    const ggml_tensor * m1 = eda_mul->src[1];
                                    const ggml_tensor * prev_h = (m0 && ggml_are_same_shape(m0, out)) ? m0 : ((m1 && ggml_are_same_shape(m1, out)) ? m1 : nullptr);
                                    const ggml_tensor * eda_sc = (prev_h == m0) ? m1 : m0;
                                    if (prev_h && prev_h->type == GGML_TYPE_F32 && ggml_is_contiguous(prev_h) &&
                                        eda_sc && eda_sc->type == GGML_TYPE_F32 && ggml_is_contiguous(eda_sc) &&
                                        (eda_sc->ne[0] == out->ne[0] || eda_sc->ne[0] == 1) &&
                                        eda_sc->ne[1] == 1 && eda_sc->ne[2] == 1 && eda_sc->ne[3] == 1 &&
                                        !ggml_cuda_tensors_overlap(out, mm->src[1]) &&
                                        (out->data == prev_h->data || !ggml_cuda_tensors_overlap(out, prev_h))) {
                                        ggml_cuda_op_zaya_router_down(*cuda_ctx, mm->src[0], mm->src[1], bias, prev_h, eda_sc, out);
                                        i += 3;
                                        fused_router_down = true;
                                    }
                                }
                            }
                        }
                        if (fused_router_down) {
                            continue;
                        }
                        {
                            static const ggml_op ops2d[2] = {
                                GGML_OP_MUL_MAT,
                                GGML_OP_ADD,
                            };
                            const int out2d = i + 1;
                            if (ggml_can_fuse_subgraph(cgraph, i, 2, ops2d, &out2d, 1)) {
                                const ggml_tensor * mm   = cgraph->nodes[i + 0];
                                ggml_tensor       * out  = cgraph->nodes[i + 1];
                                const ggml_tensor * bias = nullptr;
                                if (out->type == GGML_TYPE_F32 && ggml_is_contiguous(out) &&
                                    is_zaya_down_mm(mm, out, bias) &&
                                    !ggml_cuda_tensors_overlap(out, mm->src[1])) {
                                    ggml_cuda_op_zaya_router_down(*cuda_ctx, mm->src[0], mm->src[1], bias, nullptr, nullptr, out);
                                    i += 1;
                                    continue;
                                }
                            }
                        }
                    }

                    if (node->op == GGML_OP_RMS_NORM && i + 3 < cgraph->n_nodes) {
                        // Pattern 5-NormQKV: Fused RMSNorm + 4x Q8_0 DP4A projections (wq, wk, wv_cur, wv_del).
                        // Collapses rms_norm + quantize_q8_1 + 4x mul_mat_vec_q into 1 kernel (-200 launches/tok).
                        if (i + 5 < cgraph->n_nodes &&
                            cgraph->nodes[i + 1]->op == GGML_OP_MUL &&
                            cgraph->nodes[i + 2]->op == GGML_OP_MUL_MAT &&
                            cgraph->nodes[i + 3]->op == GGML_OP_MUL_MAT &&
                            cgraph->nodes[i + 4]->op == GGML_OP_MUL_MAT &&
                            cgraph->nodes[i + 5]->op == GGML_OP_MUL_MAT) {
                            static const ggml_op ops6qkv[6] = {
                                GGML_OP_RMS_NORM, GGML_OP_MUL,
                                GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT,
                            };
                            const int outs4[4] = { i + 2, i + 3, i + 4, i + 5 };
                            if (ggml_can_fuse_subgraph(cgraph, i, 6, ops6qkv, outs4, 4)) {
                                const ggml_tensor * n_rms = cgraph->nodes[i + 0];
                                const ggml_tensor * n_mul = cgraph->nodes[i + 1];
                                ggml_tensor       * n_q   = cgraph->nodes[i + 2];
                                ggml_tensor       * n_k   = cgraph->nodes[i + 3];
                                ggml_tensor       * n_vc  = cgraph->nodes[i + 4];
                                ggml_tensor       * n_vd  = cgraph->nodes[i + 5];
                                const ggml_tensor * x      = n_rms->src[0];
                                const ggml_tensor * norm_w = (n_mul->src[0] == n_rms) ? n_mul->src[1]
                                                           : (n_mul->src[1] == n_rms ? n_mul->src[0] : nullptr);
                                const bool edges_ok =
                                    x != nullptr && norm_w != nullptr &&
                                    n_q->src[1] == n_mul && n_k->src[1] == n_mul &&
                                    n_vc->src[1] == n_mul && n_vd->src[1] == n_mul &&
                                    !(n_q->src[0]->buffer  && ggml_backend_buft_is_cuda_split(n_q->src[0]->buffer->buft)) &&
                                    !(n_k->src[0]->buffer  && ggml_backend_buft_is_cuda_split(n_k->src[0]->buffer->buft)) &&
                                    !(n_vc->src[0]->buffer && ggml_backend_buft_is_cuda_split(n_vc->src[0]->buffer->buft)) &&
                                    !(n_vd->src[0]->buffer && ggml_backend_buft_is_cuda_split(n_vd->src[0]->buffer->buft));
                                if (edges_ok) {
                                    float eps = 0.0f;
                                    memcpy(&eps, n_rms->op_params, sizeof(float));
                                    if (ggml_cuda_op_zaya_norm_qkv_q8_0(
                                            *cuda_ctx, x, norm_w, eps,
                                            n_q->src[0], n_k->src[0], n_vc->src[0], n_vd->src[0],
                                            n_q, n_k, n_vc, n_vd)) {
                                        i += 5;
                                        continue;
                                    }
                                }
                            }
                        }

                        // Pattern 5-NormRouterDown: Fused FFN RMSNorm + ZAYA router down-projection (2 outputs: norm + r_h, bs=1).
                        // Eliminates 40 rms_norm_f32_vec4 launches/tok. Guarded against router MLP's square fc1 + gelu_erf.
                        if (cgraph->nodes[i + 1]->op == GGML_OP_MUL &&
                            cgraph->nodes[i + 2]->op == GGML_OP_MUL_MAT &&
                            cgraph->nodes[i + 3]->op == GGML_OP_ADD &&
                            !(i + 4 < cgraph->n_nodes && cgraph->nodes[i + 4]->op == GGML_OP_UNARY)) {
                            const ggml_tensor * n_rms = cgraph->nodes[i + 0];
                            ggml_tensor       * n_mul = cgraph->nodes[i + 1];
                            const ggml_tensor * mm    = cgraph->nodes[i + 2];
                            const ggml_tensor * add_b = cgraph->nodes[i + 3];
                            const ggml_tensor * x      = n_rms->src[0];
                            const ggml_tensor * norm_w = (n_mul->src[0] == n_rms) ? n_mul->src[1]
                                                       : (n_mul->src[1] == n_rms ? n_mul->src[0] : nullptr);
                            const ggml_tensor * w      = mm->src[0];
                            const ggml_tensor * bias   = (add_b->src[0] == mm) ? add_b->src[1]
                                                       : (add_b->src[1] == mm ? add_b->src[0] : nullptr);
                            const bool base_ok =
                                x && norm_w && w && bias && mm->src[1] == n_mul &&
                                x->ne[1] == 1 && w->type == GGML_TYPE_F32 && w->ne[1] <= 512 && w->ne[0] > w->ne[1] &&
                                !(w->buffer && ggml_backend_buft_is_cuda_split(w->buffer->buft)) &&
                                bias->ne[0] == w->ne[1] && bias->ne[1] == 1;
                            if (base_ok) {
                                float eps = 0.0f;
                                memcpy(&eps, n_rms->op_params, sizeof(float));
                                bool fused_nrd = false;
                                if (i + 5 < cgraph->n_nodes &&
                                    cgraph->nodes[i + 4]->op == GGML_OP_MUL &&
                                    cgraph->nodes[i + 5]->op == GGML_OP_ADD) {
                                    static const ggml_op ops6rd[6] = {
                                        GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL_MAT, GGML_OP_ADD, GGML_OP_MUL, GGML_OP_ADD,
                                    };
                                    const int outs2[2] = { i + 1, i + 5 };
                                    if (ggml_can_fuse_subgraph(cgraph, i, 6, ops6rd, outs2, 2)) {
                                        const ggml_tensor * eda_mul = cgraph->nodes[i + 4];
                                        ggml_tensor       * out_rh  = cgraph->nodes[i + 5];
                                        if ((out_rh->src[0] == add_b && out_rh->src[1] == eda_mul) ||
                                            (out_rh->src[1] == add_b && out_rh->src[0] == eda_mul)) {
                                            const ggml_tensor * m0 = eda_mul->src[0];
                                            const ggml_tensor * m1 = eda_mul->src[1];
                                            const ggml_tensor * prev_h = (m0 && ggml_are_same_shape(m0, out_rh)) ? m0
                                                                       : ((m1 && ggml_are_same_shape(m1, out_rh)) ? m1 : nullptr);
                                            const ggml_tensor * eda_sc = (prev_h == m0) ? m1 : m0;
                                            if (prev_h && eda_sc && (eda_sc->ne[0] == out_rh->ne[0] || eda_sc->ne[0] == 1) &&
                                                eda_sc->ne[1] == 1 && eda_sc->ne[2] == 1 && eda_sc->ne[3] == 1) {
                                                if (ggml_cuda_op_zaya_norm_router_down(
                                                        *cuda_ctx, x, norm_w, eps, w, bias, prev_h, eda_sc, n_mul, out_rh)) {
                                                    i += 5;
                                                    fused_nrd = true;
                                                }
                                            }
                                        }
                                    }
                                }
                                if (fused_nrd) {
                                    continue;
                                }
                                {
                                    static const ggml_op ops4rd[4] = {
                                        GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL_MAT, GGML_OP_ADD,
                                    };
                                    const int outs2[2] = { i + 1, i + 3 };
                                    if (ggml_can_fuse_subgraph(cgraph, i, 4, ops4rd, outs2, 2)) {
                                        if (ggml_cuda_op_zaya_norm_router_down(
                                                *cuda_ctx, x, norm_w, eps, w, bias, nullptr, nullptr, n_mul, cgraph->nodes[i + 3])) {
                                            i += 3;
                                            continue;
                                        }
                                    }
                                }
                            }
                        }

                        // Pattern 5-TopK1: Fused ZAYA Router MLP + Softmax + BalBias + TopK(k=1) + Skip-Mask.
                        // Supports both 24-node zero-compute skip (-1 sentinel) and 22-node clamped skip (n_exp-1).
                        // Collapses 22-24 graph nodes (10+ kernels/layer, 400 launches/step) into 1 kernel.
                        if (i + 21 < cgraph->n_nodes && cgraph->nodes[i + 9]->op == GGML_OP_SOFT_MAX &&
                            cgraph->nodes[i + 12]->op == GGML_OP_ARGSORT) {
                            static const ggml_op ops24[24] = {
                                GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL_MAT, GGML_OP_ADD, GGML_OP_UNARY,
                                GGML_OP_MUL_MAT, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL_MAT,
                                GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                GGML_OP_GET_ROWS, GGML_OP_CPY, GGML_OP_SCALE, GGML_OP_CLAMP, GGML_OP_RESHAPE,
                                GGML_OP_MUL, GGML_OP_MUL, GGML_OP_SCALE, GGML_OP_ADD, GGML_OP_CPY,
                            };
                            static const ggml_op ops22[22] = {
                                GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL_MAT, GGML_OP_ADD, GGML_OP_UNARY,
                                GGML_OP_MUL_MAT, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL_MAT,
                                GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                GGML_OP_GET_ROWS, GGML_OP_CPY, GGML_OP_SCALE, GGML_OP_CLAMP, GGML_OP_RESHAPE,
                                GGML_OP_MUL, GGML_OP_CLAMP, GGML_OP_CPY,
                            };
                            const int outs24[2] = { i + 19, i + 23 };
                            const int outs22[2] = { i + 19, i + 21 };
                            const bool match24 = (i + 23 < cgraph->n_nodes) &&
                                                 ggml_can_fuse_subgraph(cgraph, i, 24, ops24, outs24, 2);
                            const bool match22 = !match24 &&
                                                 ggml_can_fuse_subgraph(cgraph, i, 22, ops22, outs22, 2);
                            if (match24 || match22) {
                                const ggml_tensor * n_rms   = cgraph->nodes[i + 0];
                                const ggml_tensor * n_mul   = cgraph->nodes[i + 1];
                                const ggml_tensor * n_fc1   = cgraph->nodes[i + 2];
                                const ggml_tensor * n_b1    = cgraph->nodes[i + 3];
                                const ggml_tensor * n_g1    = cgraph->nodes[i + 4];
                                const ggml_tensor * n_fc2   = cgraph->nodes[i + 5];
                                const ggml_tensor * n_b2    = cgraph->nodes[i + 6];
                                const ggml_tensor * n_g2    = cgraph->nodes[i + 7];
                                const ggml_tensor * n_out   = cgraph->nodes[i + 8];
                                const ggml_tensor * n_sm    = cgraph->nodes[i + 9];
                                const ggml_tensor * n_sm3   = cgraph->nodes[i + 10];
                                const ggml_tensor * n_bias  = cgraph->nodes[i + 11];
                                const ggml_tensor * n_as    = cgraph->nodes[i + 12];
                                const ggml_tensor * n_sel   = cgraph->nodes[i + 13];
                                const ggml_tensor * n_gr    = cgraph->nodes[i + 14];
                                const ggml_tensor * n_idxf  = cgraph->nodes[i + 15];
                                const ggml_tensor * n_vsc   = cgraph->nodes[i + 16];
                                const ggml_tensor * n_vcl   = cgraph->nodes[i + 17];
                                const ggml_tensor * n_vf    = cgraph->nodes[i + 18];
                                ggml_tensor       * out_w_t = cgraph->nodes[i + 19];
                                ggml_tensor       * out_i_t = cgraph->nodes[match24 ? (i + 23) : (i + 21)];

                                const ggml_tensor * x      = n_rms->src[0];
                                const ggml_tensor * norm_w = (n_mul->src[0] == n_rms) ? n_mul->src[1] : ((n_mul->src[1] == n_rms) ? n_mul->src[0] : nullptr);
                                const ggml_tensor * fc1    = (n_fc1->src[1] == n_mul) ? n_fc1->src[0] : nullptr;
                                const ggml_tensor * fc1_b  = (n_b1->src[0]  == n_fc1) ? n_b1->src[1]  : ((n_b1->src[1] == n_fc1) ? n_b1->src[0] : nullptr);
                                const ggml_tensor * fc2    = (n_g1->src[0]  == n_b1 && n_fc2->src[1] == n_g1) ? n_fc2->src[0] : nullptr;
                                const ggml_tensor * fc2_b  = (n_b2->src[0]  == n_fc2) ? n_b2->src[1]  : ((n_b2->src[1] == n_fc2) ? n_b2->src[0] : nullptr);
                                const ggml_tensor * out_w  = (n_g2->src[0]  == n_b2 && n_out->src[1] == n_g2) ? n_out->src[0] : nullptr;
                                const ggml_tensor * bal_b  = (n_bias->src[0] == n_sm) ? n_bias->src[1] : ((n_bias->src[1] == n_sm) ? n_bias->src[0] : nullptr);

                                float sc_m = 0.0f, sc_b = 0.0f, c0_min = 0.0f, c0_max = 0.0f;
                                memcpy(&sc_m,   (const float *) n_vsc->op_params + 0, sizeof(float));
                                memcpy(&sc_b,   (const float *) n_vsc->op_params + 1, sizeof(float));
                                memcpy(&c0_min, (const float *) n_vcl->op_params + 0, sizeof(float));
                                memcpy(&c0_max, (const float *) n_vcl->op_params + 1, sizeof(float));
                                int32_t sort_order = -1;
                                memcpy(&sort_order, n_as->op_params, sizeof(sort_order));

                                const int64_t d       = x ? x->ne[0] : 0;
                                const int64_t n_out_c = out_w ? out_w->ne[1] : 0;
                                bool idx_tail_ok = false;
                                if (match24) {
                                    const ggml_tensor * n_imul = cgraph->nodes[i + 20];
                                    const ggml_tensor * n_sneg = cgraph->nodes[i + 21];
                                    const ggml_tensor * n_sadd = cgraph->nodes[i + 22];
                                    float s1_m = 0.0f, s1_b = 0.0f;
                                    memcpy(&s1_m, (const float *) n_sneg->op_params + 0, sizeof(float));
                                    memcpy(&s1_b, (const float *) n_sneg->op_params + 1, sizeof(float));
                                    idx_tail_ok =
                                        ((n_imul->src[0] == n_idxf && n_imul->src[1] == n_vcl) ||
                                         (n_imul->src[1] == n_idxf && n_imul->src[0] == n_vcl)) &&
                                        n_sneg->src[0] == n_vcl && s1_m == 1.0f && s1_b == -1.0f &&
                                        ((n_sadd->src[0] == n_imul && n_sadd->src[1] == n_sneg) ||
                                         (n_sadd->src[1] == n_imul && n_sadd->src[0] == n_sneg)) &&
                                        out_i_t->src[0] == n_sadd && out_i_t->type == GGML_TYPE_I32;
                                } else {
                                    const ggml_tensor * n_icl = cgraph->nodes[i + 20];
                                    float c1_min = 0.0f, c1_max = 0.0f;
                                    memcpy(&c1_min, (const float *) n_icl->op_params + 0, sizeof(float));
                                    memcpy(&c1_max, (const float *) n_icl->op_params + 1, sizeof(float));
                                    idx_tail_ok =
                                        n_icl->src[0] == n_idxf && c1_min == 0.0f && c1_max == float(n_out_c - 2) &&
                                        out_i_t->src[0] == n_icl && out_i_t->type == GGML_TYPE_I32;
                                }

                                const bool ok =
                                    idx_tail_ok &&
                                    x && norm_w && fc1 && fc1_b && fc2 && fc2_b && out_w && bal_b &&
                                    (d == 128 || d == 256 || d == 512) &&
                                    n_out_c >= 2 && n_out_c <= WARP_SIZE &&
                                    n_sel->ne[0] == 1 && sort_order == GGML_SORT_ORDER_DESC &&
                                    n_sm->src[0] == n_out && n_sm->src[1] == nullptr && n_sm3->src[0] == n_sm &&
                                    n_as->src[0] == n_bias && n_sel->src[0] == n_as && n_sel->view_offs == 0 &&
                                    n_gr->src[0] == n_sm3 && n_gr->src[1] == n_sel &&
                                    n_idxf->src[0] == n_sel && n_idxf->type == GGML_TYPE_F32 &&
                                    n_vsc->src[0] == n_idxf && sc_m == -1.0f && sc_b == float(n_out_c - 1) &&
                                    n_vcl->src[0] == n_vsc && c0_min == 0.0f && c0_max == 1.0f &&
                                    n_vf->src[0] == n_vcl &&
                                    ((out_w_t->src[0] == n_gr && out_w_t->src[1] == n_vf) ||
                                     (out_w_t->src[1] == n_gr && out_w_t->src[0] == n_vf)) &&
                                    out_w_t->type == GGML_TYPE_F32 && ggml_is_contiguous(out_w_t) && ggml_is_contiguous(out_i_t) &&
                                    x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) &&
                                    x->ne[1] <= 4096 && x->ne[2] == 1 && x->ne[3] == 1 &&
                                    ggml_get_unary_op(n_g1) == GGML_UNARY_OP_GELU_ERF &&
                                    ggml_get_unary_op(n_g2) == GGML_UNARY_OP_GELU_ERF &&
                                    norm_w->type == GGML_TYPE_F32 && ggml_is_contiguous(norm_w) && norm_w->ne[0] == d && norm_w->ne[1] == 1 &&
                                    fc1->type == GGML_TYPE_F32 && ggml_is_contiguous(fc1) && fc1->ne[0] == d && fc1->ne[1] == d && fc1->ne[2] == 1 &&
                                    fc1_b->type == GGML_TYPE_F32 && ggml_is_contiguous(fc1_b) && fc1_b->ne[0] == d && fc1_b->ne[1] == 1 &&
                                    fc2->type == GGML_TYPE_F32 && ggml_is_contiguous(fc2) && fc2->ne[0] == d && fc2->ne[1] == d && fc2->ne[2] == 1 &&
                                    fc2_b->type == GGML_TYPE_F32 && ggml_is_contiguous(fc2_b) && fc2_b->ne[0] == d && fc2_b->ne[1] == 1 &&
                                    out_w->type == GGML_TYPE_F32 && ggml_is_contiguous(out_w) && out_w->ne[0] == d && out_w->ne[2] == 1 &&
                                    bal_b->type == GGML_TYPE_F32 && ggml_is_contiguous(bal_b) && bal_b->ne[0] == n_out_c && bal_b->ne[1] == 1 &&
                                    !(fc1->buffer && ggml_backend_buft_is_cuda_split(fc1->buffer->buft)) &&
                                    !(fc2->buffer && ggml_backend_buft_is_cuda_split(fc2->buffer->buft)) &&
                                    !(out_w->buffer && ggml_backend_buft_is_cuda_split(out_w->buffer->buft)) &&
                                    ((((uintptr_t) fc1->data)   & 15) == 0) &&
                                    ((((uintptr_t) fc2->data)   & 15) == 0) &&
                                    ((((uintptr_t) out_w->data) & 15) == 0) &&
                                    !ggml_cuda_tensors_overlap(out_w_t, x) &&
                                    !ggml_cuda_tensors_overlap(out_i_t, x) &&
                                    !ggml_cuda_tensors_overlap(out_w_t, out_i_t);
                                if (ok) {
                                    float eps = 0.0f;
                                    memcpy(&eps, n_rms->op_params, sizeof(float));
                                    ggml_cuda_op_zaya_router_mlp_topk1(
                                        *cuda_ctx, x, norm_w, eps, fc1, fc1_b, fc2, fc2_b, out_w, bal_b, out_w_t, out_i_t, match24);
                                    i += match24 ? 23 : 21;
                                    continue;
                                }
                            }
                        }

                        // Pattern 5: Fused ZAYA Router MLP:
                        //   RMS_NORM -> MUL(norm_w) -> MUL_MAT(fc1) -> ADD(fc1_b) -> GELU_ERF
                        //            -> MUL_MAT(fc2) -> ADD(fc2_b) -> GELU_ERF -> MUL_MAT(out_w)
                        static const ggml_op ops9[9] = {
                            GGML_OP_RMS_NORM,
                            GGML_OP_MUL,
                            GGML_OP_MUL_MAT,
                            GGML_OP_ADD,
                            GGML_OP_UNARY,
                            GGML_OP_MUL_MAT,
                            GGML_OP_ADD,
                            GGML_OP_UNARY,
                            GGML_OP_MUL_MAT,
                        };
                        const int out9 = i + 8;
                        if (ggml_can_fuse_subgraph(cgraph, i, 9, ops9, &out9, 1)) {
                            const ggml_tensor * n_rms  = cgraph->nodes[i + 0];
                            const ggml_tensor * n_mul  = cgraph->nodes[i + 1];
                            const ggml_tensor * n_fc1  = cgraph->nodes[i + 2];
                            const ggml_tensor * n_b1   = cgraph->nodes[i + 3];
                            const ggml_tensor * n_g1   = cgraph->nodes[i + 4];
                            const ggml_tensor * n_fc2  = cgraph->nodes[i + 5];
                            const ggml_tensor * n_b2   = cgraph->nodes[i + 6];
                            const ggml_tensor * n_g2   = cgraph->nodes[i + 7];
                            ggml_tensor       * n_out  = cgraph->nodes[i + 8];

                            const ggml_tensor * x      = n_rms->src[0];
                            const ggml_tensor * norm_w = (n_mul->src[0] == n_rms) ? n_mul->src[1] : ((n_mul->src[1] == n_rms) ? n_mul->src[0] : nullptr);
                            const ggml_tensor * fc1    = (n_fc1->src[1] == n_mul) ? n_fc1->src[0] : nullptr;
                            const ggml_tensor * fc1_b  = (n_b1->src[0]  == n_fc1) ? n_b1->src[1]  : ((n_b1->src[1] == n_fc1) ? n_b1->src[0] : nullptr);
                            const ggml_tensor * fc2    = (n_g1->src[0]  == n_b1 && n_fc2->src[1] == n_g1) ? n_fc2->src[0] : nullptr;
                            const ggml_tensor * fc2_b  = (n_b2->src[0]  == n_fc2) ? n_b2->src[1]  : ((n_b2->src[1] == n_fc2) ? n_b2->src[0] : nullptr);
                            const ggml_tensor * out_w  = (n_g2->src[0]  == n_b2 && n_out->src[1] == n_g2) ? n_out->src[0] : nullptr;

                            const int64_t d = x ? x->ne[0] : 0;
                            const bool ok =
                                x && norm_w && fc1 && fc1_b && fc2 && fc2_b && out_w &&
                                (d == 128 || d == 256 || d == 512) &&
                                x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) &&
                                x->ne[1] <= 4096 && x->ne[2] == 1 && x->ne[3] == 1 &&
                                n_out->type == GGML_TYPE_F32 && ggml_is_contiguous(n_out) &&
                                ggml_get_unary_op(n_g1) == GGML_UNARY_OP_GELU_ERF &&
                                ggml_get_unary_op(n_g2) == GGML_UNARY_OP_GELU_ERF &&
                                norm_w->type == GGML_TYPE_F32 && ggml_is_contiguous(norm_w) && norm_w->ne[0] == d && norm_w->ne[1] == 1 &&
                                fc1->type == GGML_TYPE_F32 && ggml_is_contiguous(fc1) && fc1->ne[0] == d && fc1->ne[1] == d && fc1->ne[2] == 1 &&
                                fc1_b->type == GGML_TYPE_F32 && ggml_is_contiguous(fc1_b) && fc1_b->ne[0] == d && fc1_b->ne[1] == 1 &&
                                fc2->type == GGML_TYPE_F32 && ggml_is_contiguous(fc2) && fc2->ne[0] == d && fc2->ne[1] == d && fc2->ne[2] == 1 &&
                                fc2_b->type == GGML_TYPE_F32 && ggml_is_contiguous(fc2_b) && fc2_b->ne[0] == d && fc2_b->ne[1] == 1 &&
                                out_w->type == GGML_TYPE_F32 && ggml_is_contiguous(out_w) && out_w->ne[0] == d && out_w->ne[1] <= d && out_w->ne[2] == 1 &&
                                !(fc1->buffer && ggml_backend_buft_is_cuda_split(fc1->buffer->buft)) &&
                                !(fc2->buffer && ggml_backend_buft_is_cuda_split(fc2->buffer->buft)) &&
                                !(out_w->buffer && ggml_backend_buft_is_cuda_split(out_w->buffer->buft)) &&
                                ((((uintptr_t) fc1->data)   & 15) == 0) &&
                                ((((uintptr_t) fc2->data)   & 15) == 0) &&
                                ((((uintptr_t) out_w->data) & 15) == 0) &&
                                !ggml_cuda_tensors_overlap(n_out, x);
                            if (ok) {
                                float eps = 0.0f;
                                memcpy(&eps, n_rms->op_params, sizeof(float));
                                ggml_cuda_op_zaya_router_mlp(*cuda_ctx, x, norm_w, eps, fc1, fc1_b, fc2, fc2_b, out_w, n_out);
                                i += 8;
                                continue;
                            }
                        }
                    }

                    // Fused ADD + GELU_ERF (2 kernels -> 1)
                    if (node->op == GGML_OP_ADD && i + 1 < cgraph->n_nodes &&
                        cgraph->nodes[i + 1]->op == GGML_OP_UNARY &&
                        ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_GELU_ERF) {
                        ggml_tensor * a = cgraph->nodes[i];
                        ggml_tensor * u = cgraph->nodes[i + 1];
                        if (u->src[0] == a && u->type == GGML_TYPE_F32 && ggml_is_contiguous(u) && u->ne[0] > 0 &&
                            ggml_can_fuse(cgraph, i, { GGML_OP_ADD, GGML_OP_UNARY })) {
                            const ggml_tensor * x = nullptr, * b = nullptr;
                            int b_m = -1;
                            if (a->src[0] && a->src[1] && a->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(a->src[0]) && ggml_are_same_shape(a->src[0], u)) {
                                b_m = ggml_cuda_bcast_mode_1d(a->src[1], u);
                                if (b_m >= 0) { x = a->src[0]; b = a->src[1]; }
                            } else if (a->src[0] && a->src[1] && a->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(a->src[1]) && ggml_are_same_shape(a->src[1], u)) {
                                b_m = ggml_cuda_bcast_mode_1d(a->src[0], u);
                                if (b_m >= 0) { x = a->src[1]; b = a->src[0]; }
                            }
                            if (x && b &&
                                !ggml_cuda_tensors_overlap(u, b) &&
                                (u->data == x->data || !ggml_cuda_tensors_overlap(u, x))) {
                                const int64_t total = ggml_nelements(u);
                                const int64_t blocks = (total + 255) / 256;
                                k_fused_add_gelu_erf_f32<<<(unsigned int) blocks, 256, 0, cuda_ctx->stream()>>>(
                                    (const float *) x->data, (const float *) b->data, b_m,
                                    (float *) u->data, u->ne[0], total);
                                i += 1;
                                continue;
                            }
                        }
                    }

                    // Fused MUL + ADD (FMA with 3D broadcast on b: 2 kernels -> 1)
                    if (node->op == GGML_OP_MUL && i + 1 < cgraph->n_nodes &&
                        cgraph->nodes[i + 1]->op == GGML_OP_ADD) {
                        ggml_tensor * m   = cgraph->nodes[i];
                        ggml_tensor * add = cgraph->nodes[i + 1];
                        if (add->type == GGML_TYPE_F32 && ggml_is_contiguous(add) && add->ne[3] == 1 &&
                            ggml_can_fuse(cgraph, i, { GGML_OP_MUL, GGML_OP_ADD }) &&
                            (add->src[0] == m || add->src[1] == m)) {
                            const ggml_tensor * c = (add->src[0] == m) ? add->src[1] : add->src[0];
                            if (c && c->type == GGML_TYPE_F32 && ggml_is_contiguous(c) && ggml_are_same_shape(c, add)) {
                                const ggml_tensor * a = nullptr, * b = nullptr;
                                if (m->src[0] && m->src[1] && m->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(m->src[0]) && ggml_are_same_shape(m->src[0], add) &&
                                    m->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(m->src[1]) && m->src[1]->ne[3] == 1) {
                                    a = m->src[0]; b = m->src[1];
                                } else if (m->src[0] && m->src[1] && m->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(m->src[1]) && ggml_are_same_shape(m->src[1], add) &&
                                    m->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(m->src[0]) && m->src[0]->ne[3] == 1) {
                                    a = m->src[1]; b = m->src[0];
                                }
                                if (a && b &&
                                    !ggml_cuda_tensors_overlap(add, b) &&
                                    (add->data == a->data || !ggml_cuda_tensors_overlap(add, a)) &&
                                    (add->data == c->data || !ggml_cuda_tensors_overlap(add, c)) &&
                                    b->ne[0] > 0 && b->ne[1] > 0 && b->ne[2] > 0 &&
                                    (add->ne[0] % b->ne[0] == 0) && (add->ne[1] % b->ne[1] == 0) && (add->ne[2] % b->ne[2] == 0)) {
                                    const int64_t total = ggml_nelements(add);
                                    const int64_t blocks = (total + 255) / 256;
                                    k_fused_mul_add_f32<<<(unsigned int) blocks, 256, 0, cuda_ctx->stream()>>>(
                                        (const float *) a->data, (const float *) b->data, (const float *) c->data,
                                        (float *) add->data,
                                        add->ne[0], add->ne[1],
                                        b->ne[0], b->ne[1], b->ne[2],
                                        b->ne[0], b->ne[0] * b->ne[1],
                                        total);
                                    i += 1;
                                    continue;
                                }
                            }
                        }
                    }
                    if (node->op == GGML_OP_ADD) {
                        int n_fuse = 0;
                        ggml_op ops[8];
                        std::fill(ops, ops + 8, GGML_OP_ADD);

                        for (; n_fuse <= 6; ++n_fuse){
                            if (!ggml_can_fuse(cgraph, i + n_fuse, ops + n_fuse, 2)) {
                                break;
                            }
                            if (cgraph->nodes[i + n_fuse] != cgraph->nodes[i + n_fuse + 1]->src[0]) {
                                break;
                            }
                            if (!ggml_are_same_layout(cgraph->nodes[i + n_fuse]->src[1], cgraph->nodes[i + n_fuse + 1]->src[1])) {
                                break;
                            }
                        }

                        n_fuse++;

                        if (n_fuse > 1) {
                            for (int j = 0; j < n_fuse - 1; ++j) {
                                node->src[j + 2] = cgraph->nodes[i + j + 1]->src[1];
                            }
                            cgraph->nodes[i + n_fuse - 1]->data = node->data;
                            ggml_cuda_op_fused_add(*cuda_ctx, node, n_fuse);
                            i += n_fuse - 1;

                            continue;
                        }
                    }

                    // MonoMoE Weight-Major Fused MoE Decode (Q4_K / Q8_0):
                    // MonoMoE Down+WSUM fusion: MUL_MAT_ID(down) + DSV4_MOE_WSUM (or legacy MUL+VIEW*k+ADD*(k-1))
                    if (node->op == GGML_OP_MUL_MAT_ID) {
                        // Pattern 2a: Fused Down + DSV4_MOE_WSUM
                        if (i + 1 < cgraph->n_nodes &&
                            cgraph->nodes[i + 1]->op == GGML_OP_DSV4_MOE_WSUM) {
                            static const ggml_op ops2[2] = {
                                GGML_OP_MUL_MAT_ID,
                                GGML_OP_DSV4_MOE_WSUM,
                            };
                            const int out2 = i + 1;
                            if (ggml_can_fuse_subgraph(cgraph, i, 2, ops2, &out2, 1)) {
                                const ggml_tensor * mm_dn = cgraph->nodes[i];
                                ggml_tensor       * wsum  = cgraph->nodes[i + 1];
                                const bool has_split =
                                    (mm_dn->src[0] && mm_dn->src[0]->buffer && ggml_backend_buft_is_cuda_split(mm_dn->src[0]->buffer->buft)) ||
                                    (mm_dn->src[1] && mm_dn->src[1]->buffer && ggml_backend_buft_is_cuda_split(mm_dn->src[1]->buffer->buft)) ||
                                    (mm_dn->src[2] && mm_dn->src[2]->buffer && ggml_backend_buft_is_cuda_split(mm_dn->src[2]->buffer->buft)) ||
                                    (wsum->src[1]  && wsum->src[1]->buffer  && ggml_backend_buft_is_cuda_split(wsum->src[1]->buffer->buft));
                                if (!has_split && wsum->src[0] == mm_dn && wsum->src[1] != nullptr && wsum->src[2] == nullptr &&
                                    !ggml_cuda_tensors_overlap(wsum, mm_dn->src[0]) &&
                                    !ggml_cuda_tensors_overlap(wsum, mm_dn->src[1]) &&
                                    !ggml_cuda_tensors_overlap(wsum, mm_dn->src[2]) &&
                                    !ggml_cuda_tensors_overlap(wsum, wsum->src[1]) &&
                                    ggml_cuda_op_monomoe_down_wsum(*cuda_ctx, mm_dn, wsum->src[1], wsum)) {
                                    cuda_ctx->invalidate_q8_1_if_overlaps(wsum);
                                    i += 1;
                                    continue;
                                }
                            }
                        }

                        // Pattern 2b: Fused Down + MUL(weights) + VIEW*k + ADD*(k-1) (legacy MoE weighted sum)
                        if (i + 1 < cgraph->n_nodes &&
                            cgraph->nodes[i + 1]->op == GGML_OP_MUL &&
                            node->ne[1] >= 2 && node->ne[1] <= 16) {
                            const int k = (int) node->ne[1];
                            const int total_nodes = 2 + k + (k - 1); // mm_dn + mul + k views + (k-1) adds
                            if (i + total_nodes <= cgraph->n_nodes) {
                                const ggml_tensor * mul = cgraph->nodes[i + 1];
                                const ggml_tensor * w_t = (mul->src[0] == node) ? mul->src[1]
                                                        : ((mul->src[1] == node) ? mul->src[0] : nullptr);
                                bool chain_ok = (w_t != nullptr);
                                ggml_op ops_leg[34]; // max 2 + 16 + 15 = 33
                                ops_leg[0] = GGML_OP_MUL_MAT_ID;
                                ops_leg[1] = GGML_OP_MUL;
                                for (int u = 0; u < k && chain_ok; ++u) {
                                    const ggml_tensor * vw = cgraph->nodes[i + 2 + u];
                                    ops_leg[2 + u] = GGML_OP_VIEW;
                                    if (vw->op != GGML_OP_VIEW || vw->view_src != mul ||
                                        vw->ne[0] != node->ne[0] || vw->ne[1] != node->ne[2] ||
                                        vw->ne[2] != 1 || vw->ne[3] != 1 ||
                                        vw->view_offs != (size_t) u * mul->nb[1] ||
                                        vw->nb[0] != sizeof(float) || vw->nb[1] != mul->nb[2]) {
                                        chain_ok = false;
                                    }
                                }
                                const ggml_tensor * acc_prev = chain_ok ? cgraph->nodes[i + 2] : nullptr;
                                for (int u = 1; u < k && chain_ok; ++u) {
                                    const ggml_tensor * add_u = cgraph->nodes[i + 2 + k + (u - 1)];
                                    const ggml_tensor * vw_u  = cgraph->nodes[i + 2 + u];
                                    ops_leg[2 + k + (u - 1)] = GGML_OP_ADD;
                                    if (add_u->op != GGML_OP_ADD ||
                                        !((add_u->src[0] == acc_prev && add_u->src[1] == vw_u) ||
                                          (add_u->src[1] == acc_prev && add_u->src[0] == vw_u))) {
                                        chain_ok = false;
                                    }
                                    acc_prev = add_u;
                                }
                                if (chain_ok) {
                                    const int out_leg = i + total_nodes - 1;
                                    ggml_tensor * dst_leg = cgraph->nodes[out_leg];
                                    const bool has_split =
                                        (node->src[0] && node->src[0]->buffer && ggml_backend_buft_is_cuda_split(node->src[0]->buffer->buft)) ||
                                        (node->src[1] && node->src[1]->buffer && ggml_backend_buft_is_cuda_split(node->src[1]->buffer->buft));
                                    if (!has_split &&
                                        ggml_can_fuse_subgraph(cgraph, i, total_nodes, ops_leg, &out_leg, 1) &&
                                        !ggml_cuda_tensors_overlap(dst_leg, node->src[0]) &&
                                        !ggml_cuda_tensors_overlap(dst_leg, node->src[1]) &&
                                        !ggml_cuda_tensors_overlap(dst_leg, node->src[2]) &&
                                        !ggml_cuda_tensors_overlap(dst_leg, w_t) &&
                                        ggml_cuda_op_monomoe_down_wsum(*cuda_ctx, node, w_t, dst_leg)) {
                                        cuda_ctx->invalidate_q8_1_if_overlaps(dst_leg);
                                        i += total_nodes - 1;
                                        continue;
                                    }
                                }
                            }
                        }
                    }

                    bool fused_mul_mat_vec = false;
                    int fused_node_count = 0;

                    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
                        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

                        if (ggml_cuda_can_fuse(cgraph, i, { op, bias_op, op, bias_op, GGML_OP_GLU }, {})) {
                            ggml_tensor * glu         = cgraph->nodes[i + 4];
                            ggml_tensor * gate_bias_n = glu->src[0];
                            ggml_tensor * up_bias_n   = glu->src[1];

                            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
                            ggml_tensor * gate_n      = nullptr;
                            ggml_tensor * up_n        = nullptr;

                            if (gate_bias_n->src[0] == cgraph->nodes[i] || gate_bias_n->src[1] == cgraph->nodes[i]) {
                                gate_n = cgraph->nodes[i];
                                up_n   = cgraph->nodes[i + 2];
                            } else if (gate_bias_n->src[0] == cgraph->nodes[i + 2] || gate_bias_n->src[1] == cgraph->nodes[i + 2]) {
                                gate_n = cgraph->nodes[i + 2];
                                up_n   = cgraph->nodes[i];
                            } else {
                                continue;
                            }

                            auto get_bias_tensor = [](const ggml_tensor * bias_node, const ggml_tensor * mul_node, ggml_op op_bias) {
                                if (op_bias == GGML_OP_ADD) {
                                    if (bias_node->src[0] == mul_node) {
                                        return bias_node->src[1];
                                    }
                                    if (bias_node->src[1] == mul_node) {
                                        return bias_node->src[0];
                                    }
                                    return (ggml_tensor *) nullptr;
                                }
                                GGML_ASSERT(op_bias == GGML_OP_ADD_ID);
                                GGML_ASSERT(bias_node->src[0] == mul_node);
                                return bias_node->src[1];
                            };

                            ggml_tensor * up_bias_tensor   = get_bias_tensor(up_bias_n, up_n, bias_op);
                            ggml_tensor * gate_bias_tensor = get_bias_tensor(gate_bias_n, gate_n, bias_op);

                            if (!up_bias_tensor || !gate_bias_tensor) {
                                continue;
                            }

                            // we don't support repeating adds
                            if (bias_op == GGML_OP_ADD &&
                                (!ggml_are_same_shape(gate_bias_n->src[0], gate_bias_n->src[1]) ||
                                 !ggml_are_same_shape(up_bias_n->src[0], up_bias_n->src[1]))) {
                                continue;
                            }

                            const ggml_tensor * src0 = up_n->src[0];
                            const ggml_tensor * src1 = up_n->src[1];
                            const ggml_tensor * ids  = up_n->src[2];

                            if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n)) {
                                ggml_cuda_mm_fusion_args_host fusion_data{};
                                fusion_data.gate      = gate_n->src[0];
                                fusion_data.x_bias    = up_bias_tensor;
                                fusion_data.gate_bias = gate_bias_tensor;
                                fusion_data.glu_op    = ggml_get_glu_op(glu);

                                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                                fused_mul_mat_vec = true;
                                fused_node_count = 5;
                                break;
                            }

                            if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                                ggml_cuda_mm_fusion_args_host fusion_data{};
                                fusion_data.gate      = gate_n->src[0];
                                fusion_data.x_bias    = up_bias_tensor;
                                fusion_data.gate_bias = gate_bias_tensor;
                                fusion_data.glu_op    = ggml_get_glu_op(glu);

                                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                                fused_mul_mat_vec = true;
                                fused_node_count = 5;
                                break;
                            }
                        } else if (ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {})) {
                            ggml_tensor * glu  = cgraph->nodes[i + 2];
                            ggml_tensor * gate = glu->src[0];
                            ggml_tensor * up   = glu->src[1];

                            bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1])
                                || (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);

                            if (!ok) continue;

                            const ggml_tensor * src0 = up->src[0];
                            const ggml_tensor * src1 = up->src[1];
                            const ggml_tensor * ids  = up->src[2];

                            if (ggml_cuda_should_fuse_mul_mat_vec_f(up)) {
                                ggml_cuda_mm_fusion_args_host fusion_data{};
                                fusion_data.gate   = gate->src[0];
                                fusion_data.glu_op = ggml_get_glu_op(glu);

                                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                                fused_mul_mat_vec = true;
                                fused_node_count = 3;
                                break;
                            }

                            if (ggml_cuda_should_fuse_mul_mat_vec_q(up)) {
                                ggml_cuda_mm_fusion_args_host fusion_data{};
                                fusion_data.gate   = gate->src[0];
                                fusion_data.glu_op = ggml_get_glu_op(glu);

                                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                                fused_mul_mat_vec = true;
                                fused_node_count = 3;
                                break;
                            }
                        }
                    }

                    if (fused_mul_mat_vec) {
                        i += fused_node_count - 1;
                        continue;
                    }

                    // MonoMoE multi-token (n_tok=2..4, e.g. MTP / speculative verify) fused Gate + Up + SwiGLU
                    // fallback when single-token arch-tuned mmvq fusion did not trigger.
                    if (node->op == GGML_OP_MUL_MAT_ID &&
                        i + 2 < cgraph->n_nodes &&
                        cgraph->nodes[i + 1]->op == GGML_OP_MUL_MAT_ID &&
                        cgraph->nodes[i + 2]->op == GGML_OP_GLU) {
                        static const ggml_op ops3[3] = {
                            GGML_OP_MUL_MAT_ID,
                            GGML_OP_MUL_MAT_ID,
                            GGML_OP_GLU,
                        };
                        const int out3 = i + 2;
                        if (ggml_can_fuse_subgraph(cgraph, i, 3, ops3, &out3, 1)) {
                            const ggml_tensor * m0  = cgraph->nodes[i];
                            const ggml_tensor * m1  = cgraph->nodes[i + 1];
                            ggml_tensor       * glu = cgraph->nodes[i + 2];
                            if (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU &&
                                ggml_get_op_params_i32(glu, 1) == 0 &&
                                glu->src[1] != nullptr &&
                                ((glu->src[0] == m0 && glu->src[1] == m1) ||
                                 (glu->src[0] == m1 && glu->src[1] == m0))) {
                                const ggml_tensor * gate_n = glu->src[0];
                                const ggml_tensor * up_n   = glu->src[1];
                                const bool has_split =
                                    (gate_n->src[0] && gate_n->src[0]->buffer && ggml_backend_buft_is_cuda_split(gate_n->src[0]->buffer->buft)) ||
                                    (up_n->src[0]   && up_n->src[0]->buffer   && ggml_backend_buft_is_cuda_split(up_n->src[0]->buffer->buft)) ||
                                    (gate_n->src[1] && gate_n->src[1]->buffer && ggml_backend_buft_is_cuda_split(gate_n->src[1]->buffer->buft)) ||
                                    (up_n->src[1]   && up_n->src[1]->buffer   && ggml_backend_buft_is_cuda_split(up_n->src[1]->buffer->buft)) ||
                                    (gate_n->src[2] && gate_n->src[2]->buffer && ggml_backend_buft_is_cuda_split(gate_n->src[2]->buffer->buft)) ||
                                    (up_n->src[2]   && up_n->src[2]->buffer   && ggml_backend_buft_is_cuda_split(up_n->src[2]->buffer->buft));
                                if (!has_split &&
                                    !ggml_cuda_tensors_overlap(glu, gate_n->src[0]) &&
                                    !ggml_cuda_tensors_overlap(glu, up_n->src[0]) &&
                                    !ggml_cuda_tensors_overlap(glu, gate_n->src[1]) &&
                                    !ggml_cuda_tensors_overlap(glu, gate_n->src[2]) &&
                                    !ggml_cuda_tensors_overlap(glu, up_n->src[1]) &&
                                    !ggml_cuda_tensors_overlap(glu, up_n->src[2]) &&
                                    ggml_cuda_op_monomoe_gate_up_swiglu(*cuda_ctx, gate_n, up_n, glu)) {
                                    cuda_ctx->invalidate_q8_1_if_overlaps(glu);
                                    i += 2;
                                    continue;
                                }
                            }
                        }
                    }

                    fused_mul_mat_vec = false;
                    fused_node_count = 0;

                    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
                        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

                        if (!ggml_can_fuse(cgraph, i, { op, bias_op })) {
                            continue;
                        }

                        ggml_tensor * mm_node   = cgraph->nodes[i];
                        ggml_tensor * bias_node = cgraph->nodes[i + 1];

                        ggml_tensor * bias_tensor = nullptr;
                        if (bias_op == GGML_OP_ADD) {
                            if (bias_node->src[0] == mm_node) {
                                bias_tensor = bias_node->src[1];
                            } else if (bias_node->src[1] == mm_node) {
                                bias_tensor = bias_node->src[0];
                            } else {
                                continue;
                            }
                        } else {
                            if (bias_node->src[0] != mm_node) {
                                continue;
                            }
                            bias_tensor = bias_node->src[1];
                        }

                        const ggml_tensor * src0 = mm_node->src[0];
                        const ggml_tensor * src1 = mm_node->src[1];
                        const ggml_tensor * ids  = mm_node->src[2];

                        if (bias_op == GGML_OP_ADD_ID && bias_node->src[2] != ids) {
                            continue;
                        }

                        if (bias_op == GGML_OP_ADD && !ggml_are_same_shape(bias_node->src[0], bias_node->src[1])) {
                            if (ggml_cuda_try_fuse_mul_mat_blaslt_bias(*cuda_ctx, mm_node, bias_node, bias_tensor)) {
                                fused_mul_mat_vec = true;
                                fused_node_count = 2;
                                break;
                            }
                            continue;
                        }

                        ggml_cuda_mm_fusion_args_host fusion_data{};
                        fusion_data.x_bias = bias_tensor;

                        if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node)) {
                            ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
                            fused_mul_mat_vec = true;
                            fused_node_count = 2;
                            break;
                        }

                        if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
                            ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
                            fused_mul_mat_vec = true;
                            fused_node_count = 2;
                            break;
                        }
                    }

                    if (fused_mul_mat_vec) {
                        i += fused_node_count - 1;
                        continue;
                    }

                    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD}, {})) {
                        ggml_cuda_op_rms_norm_fused_add(*cuda_ctx, node, cgraph->nodes[i+1], cgraph->nodes[i+2]);
                        i += 2;
                        continue;
                    }

                    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL}, {})) {
                        ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, cgraph->nodes[i+1]);
                        i++;
                        continue;
                    }

                    // Fused backward: MUL(grad, weight) + RMS_NORM_BACK → single kernel.
                    // Can't use ggml_can_fuse because it checks ggml_are_same_shape and
                    // ggml_node_has_n_uses==1, which may fail for backward patterns.
                    // Instead, directly check: consecutive MUL+RMS_NORM_BACK where MUL
                    // output feeds into RMS_NORM_BACK src[0].
                    if (node->op == GGML_OP_MUL && i + 1 < cgraph->n_nodes) {
                        ggml_tensor * next = cgraph->nodes[i + 1];
                        if (next->op == GGML_OP_RMS_NORM_BACK && next->src[0] == node) {
                            static int rms_fuse_count = 0;
                            if (rms_fuse_count++ < 3) {
                                GGML_LOG_WARN("FUSE: MUL+RMS_NORM_BACK at node %d (count=%d)\n", i, rms_fuse_count);
                            }
                            ggml_cuda_op_rms_norm_back_fused(*cuda_ctx, node, next);
                            i++;  // skip the RMS_NORM_BACK node
                            continue;
                        }
                    }

                    // Fused GLU backward: two GLU_BACK with same sources, same glu_op,
                    // and different grad_targets (one 0, one 1) → single kernel.
                    // TEMP: gated by LLAMA_GLU_BACK_FUSE while debugging GEGLU NaNs.
                    const char * env_glu_fuse = getenv("LLAMA_GLU_BACK_FUSE");
                    const bool glu_fuse_enabled = !env_glu_fuse || env_glu_fuse[0] != '0';
                    if (glu_fuse_enabled &&
                        i + 1 < cgraph->n_nodes &&
                        node->op == GGML_OP_GLU_BACK &&
                        cgraph->nodes[i+1]->op == GGML_OP_GLU_BACK &&
                        node->src[0] == cgraph->nodes[i+1]->src[0] &&
                        node->src[1] == cgraph->nodes[i+1]->src[1] &&
                        node->src[2] == cgraph->nodes[i+1]->src[2] &&
                        node->op_params[0] == cgraph->nodes[i+1]->op_params[0] &&
                        node->op_params[1] != cgraph->nodes[i+1]->op_params[1]) {
                        static int glu_fuse_count = 0;
                        if (glu_fuse_count++ < 3) {
                            GGML_LOG_WARN("FUSE: GLU_BACK+GLU_BACK at node %d (count=%d)\n", i, glu_fuse_count);
                        }
                        ggml_cuda_op_glu_back_fused(*cuda_ctx, node, cgraph->nodes[i+1]);
                        i++;
                        continue;
                    }

                    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_TANH })) {
                        i += 2;
                        ggml_cuda_op_softcap(*cuda_ctx, cgraph->nodes[i], node);
                        continue;
                    }
                }
#ifndef NDEBUG
                assert(node->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device));
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    if (node->src[j] != nullptr) {
                        assert(node->src[j]->buffer);
                        assert(node->src[j]->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                               ggml_backend_buft_is_cuda_split(node->src[j]->buffer->buft) || (integrated && ggml_backend_buft_is_cuda_host(node->src[j]->buffer->buft)));
                    }
                }
#else
                GGML_UNUSED(integrated);
#endif  // NDEBUG

                // RMS_NORM + VIEW + SET_ROWS fusion: we detected this triple
                // in the pre-pass and consumed the RMS_NORM + VIEW earlier.
                // At the SET_ROWS position, dispatch the fused kernel.
                if (rms_set_rows_partner[i] >= 0) {
                    ggml_tensor * rms = cgraph->nodes[rms_set_rows_partner[i]];
                    ggml_cuda_op_rms_norm_fused_set_rows(*cuda_ctx, rms, node);
                    if (!is_concurrent_event_active) {
                        try_launch_concurrent_event(node);
                    }
                    prev_i = i;
                    continue;
                }

                // PQ4_1 FFN+GEGLU fusion: dispatch at min(gate_idx, up_idx).
                // The kernel writes straight to the GLU output buffer; the
                // allocator pins it so its slot is reserved from the start.
                // Skipped matmul + GLU are marked consumed so the walker
                // won't reprocess them.
                if (pq41_ffn_geglu_gate[i] >= 0) {
                    ggml_tensor * n_gate = cgraph->nodes[pq41_ffn_geglu_gate[i]];
                    // the OTHER matmul is whichever one shares src1 with n_gate
                    // but isn't n_gate itself.  Reconstruct from the GLU node.
                    ggml_tensor * glu    = cgraph->nodes[pq41_ffn_geglu_glu[i]];
                    ggml_tensor * n_up   = (glu->src[0] == n_gate) ? glu->src[1] : glu->src[0];
                    if (ggml_cuda_mul_mat_pq4_1_ffn_geglu(*cuda_ctx, n_gate, n_up, glu)) {
                        if (!is_concurrent_event_active) {
                            try_launch_concurrent_event(node);
                        }
                        prev_i = i;
                        continue;
                    }
                    // Fusion bailed — we've already consumed the partner
                    // matmul and the GLU.  They were at positions > i, so
                    // unmarking lets the walker process them normally.
                    const int skipped_mm =
                        (pq41_ffn_geglu_gate[i] == i)
                            ? cgraph->n_nodes  // unreachable; gate is the larger index in this case
                            : pq41_ffn_geglu_gate[i];
                    // Skipped matmul position is max(gate_idx, up_idx).  We
                    // don't know up_idx directly, so clear it by finding
                    // whichever position > i still has consumed=true.
                    // Simpler: clear both nodes on the critical path.
                    for (int j = i + 1; j < cgraph->n_nodes && j <= pq41_ffn_geglu_glu[i]; j++) {
                        if (j == skipped_mm || j == pq41_ffn_geglu_glu[i]) {
                            pq41_qkv_consumed[j] = false;
                        }
                    }
                }

                // PQ4_1 QKV fusion: dispatch Q/K/V at the first (Q) node's
                // position.  Safe because ggml-alloc's pinning pass pre-
                // allocated all three outputs and marked them OUTPUT (so no
                // intermediate shares their physical slot).
                //
                // partner_v == -1 marks a 2-way group (e.g. FFN gate+up),
                // which dispatches through the same kernel with mm_v=nullptr
                // and shares the Q8_1 quantize of the activation.
                if (pq41_qkv_partner_k[i] >= 0) {
                    ggml_tensor * n_k = cgraph->nodes[pq41_qkv_partner_k[i]];
                    ggml_tensor * n_v = (pq41_qkv_partner_v[i] >= 0)
                        ? cgraph->nodes[pq41_qkv_partner_v[i]]
                        : nullptr;
                    if (ggml_cuda_mul_mat_pq4_1_qkv(*cuda_ctx, node, n_k, n_v)) {
                        if (!is_concurrent_event_active) {
                            try_launch_concurrent_event(node);
                        }
                        prev_i = i;
                        continue;
                    }
                    // Fusion bailed — let main walker handle K, V normally.
                    pq41_qkv_consumed[pq41_qkv_partner_k[i]] = false;
                    if (pq41_qkv_partner_v[i] >= 0) {
                        pq41_qkv_consumed[pq41_qkv_partner_v[i]] = false;
                    }
                }

                // Record CUDA events for per-op profiling
                if (do_profile) {
                    op_profile_entry entry;
                    entry.op = node->op;
                    entry.ne0 = node->ne[0];
                    entry.ne1 = node->ne[1];
                    entry.src0_ne0 = node->src[0] ? node->src[0]->ne[0] : 0;
                    entry.src0_ne1 = node->src[0] ? node->src[0]->ne[1] : 0;
                    CUDA_CHECK(cudaEventCreate(&entry.start));
                    CUDA_CHECK(cudaEventCreate(&entry.end));
                    CUDA_CHECK(cudaEventRecord(entry.start, cuda_ctx->stream()));
                    bool ok = ggml_cuda_compute_forward(*cuda_ctx, node);
                    CUDA_CHECK(cudaEventRecord(entry.end, cuda_ctx->stream()));
                    if (!ok) {
                        GGML_LOG_ERROR("%s: op not supported %s (%s)\n", __func__, node->name, ggml_op_name(node->op));
                    }
                    GGML_ASSERT(ok);
                    profile_entries.push_back(entry);
                } else {
                    bool ok = ggml_cuda_compute_forward(*cuda_ctx, node);
                    if (!ok) {
                        GGML_LOG_ERROR("%s: op not supported %s (%s)\n", __func__, node->name, ggml_op_name(node->op));
                    }
                    GGML_ASSERT(ok);
                }

                if (!is_concurrent_event_active) {
                    try_launch_concurrent_event(node);
               }
            }
        }

        // Process profiling results
        if (do_profile && !profile_entries.empty()) {
            CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
            profile_count++;

            // Aggregate per op type with dimension info
            struct op_stats {
                float total_ms = 0.0f;
                int count = 0;
                float max_ms = 0.0f;
                // Track the slowest instance dimensions
                int64_t slowest_ne0 = 0, slowest_ne1 = 0;
                int64_t slowest_src0_ne0 = 0, slowest_src0_ne1 = 0;
            };
            std::map<std::string, op_stats> stats;
            float total_gpu_ms = 0.0f;

            for (auto & entry : profile_entries) {
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, entry.start, entry.end));
                total_gpu_ms += ms;

                std::string key = ggml_op_name(entry.op);
                auto & s = stats[key];
                s.total_ms += ms;
                s.count++;
                if (ms > s.max_ms) {
                    s.max_ms = ms;
                    s.slowest_ne0 = entry.ne0;
                    s.slowest_ne1 = entry.ne1;
                    s.slowest_src0_ne0 = entry.src0_ne0;
                    s.slowest_src0_ne1 = entry.src0_ne1;
                }

                CUDA_CHECK(cudaEventDestroy(entry.start));
                CUDA_CHECK(cudaEventDestroy(entry.end));
            }

            // Sort by total time
            std::vector<std::pair<std::string, op_stats>> sorted_stats(stats.begin(), stats.end());
            std::sort(sorted_stats.begin(), sorted_stats.end(),
                [](const auto & a, const auto & b) { return a.second.total_ms > b.second.total_ms; });

            GGML_LOG_WARN("\n=== CUDA OP PROFILE (graph #%d, %zu ops, %.1fms total) ===\n",
                profile_count, profile_entries.size(), total_gpu_ms);
            for (const auto & [name, s] : sorted_stats) {
                if (s.total_ms < 0.1f) continue; // skip trivial ops
                GGML_LOG_WARN("  %-20s %6d calls %10.1fms total (%5.1f%%) max=%.2fms (out=[%lld,%lld] src0=[%lld,%lld])\n",
                    name.c_str(), s.count, s.total_ms, 100.0f * s.total_ms / total_gpu_ms,
                    s.max_ms, (long long)s.slowest_ne0, (long long)s.slowest_ne1,
                    (long long)s.slowest_src0_ne0, (long long)s.slowest_src0_ne1);
            }
            GGML_LOG_WARN("=== END CUDA OP PROFILE ===\n\n");
            profile_entries.clear();
        }

#ifdef USE_CUDA_GRAPH
        ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
        if (use_cuda_graph && cuda_graph_update_required && !capture_too_large) { // End CUDA graph capture
            if (graph->graph != nullptr) {
                CUDA_CHECK(cudaGraphDestroy(graph->graph));
                graph->graph = nullptr;
            }

            CUDA_CHECK(cudaStreamEndCapture(cuda_ctx->stream(), &graph->graph));
            cuda_ctx->in_graph_capture = false;
            cuda_ctx->invalidate_q8_1_cache();
            graph_evaluated_or_captured = true; // CUDA graph has been captured

            {
                std::lock_guard<std::mutex> lock(ggml_cuda_lock);
                if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
                    ggml_cuda_lock_cv.notify_all();
                }
            }

            // Size guard: a capture past the driver's upload capacity livelocks
            // in cudaGraphUpload with no error ever returned, so it has to be
            // rejected here, on node count, before anything touches it.
            size_t n_captured = 0;
            CUDA_CHECK(cudaGraphGetNodes(graph->graph, nullptr, &n_captured));
            if (n_captured > ggml_cuda_graph_max_nodes()) {
                GGML_LOG_WARN("%s: CUDA graph capture is %zu nodes, over the %zu-node upload limit; "
                              "disabling CUDA graphs for this graph and running it eagerly\n",
                              __func__, n_captured, ggml_cuda_graph_max_nodes());
                CUDA_CHECK(cudaGraphDestroy(graph->graph));
                graph->graph = nullptr;
                if (graph->instance != nullptr) {
                    CUDA_CHECK(cudaGraphExecDestroy(graph->instance));
                    graph->instance = nullptr;
                }
                graph->disable_due_to_size = true;
                capture_too_large           = true;
                graph_evaluated_or_captured = false;  // replay the nodes eagerly
            }
        } else {
            graph_evaluated_or_captured = true; // ggml graph has been directly evaluated
        }
    }

    if (use_cuda_graph && !capture_too_large) {
        ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
        bool launchable = true;

        if (graph->instance == nullptr) { // Create executable graph from captured graph.
            // A cudaGraphExec_t is a SECOND, driver-owned copy of everything the
            // capture touches, so instantiating allocates device memory that the
            // capture itself did not need. When another model has taken the free
            // VRAM since this graph was captured, this returns
            // cudaErrorMemoryAllocation -- and putting that through CUDA_CHECK
            // aborted the entire server for one render.
            const cudaError_t stat = cudaGraphInstantiate(&graph->instance, graph->graph, NULL, NULL, 0);
            if (stat == cudaErrorMemoryAllocation) {
                (void) cudaGetLastError();
                graph->instance = nullptr;
                launchable      = false;
            } else {
                CUDA_CHECK(stat);
            }
        }
        if (launchable && cuda_graph_update_required) { // Update graph executable
            launchable = ggml_cuda_graph_update_executable(cuda_ctx, graph_key);
        }
        if (launchable) {
            // Launch graph
            const cudaError_t stat = cudaGraphLaunch(graph->instance, cuda_ctx->stream());
            if (stat == cudaErrorMemoryAllocation) {
                (void) cudaGetLastError();
                launchable = false;
            } else {
                CUDA_CHECK(stat);
            }
        }

        if (!launchable) {
            // NOTHING HAS RUN AT THIS POINT. A capture records without
            // executing, and an instantiate/launch that failed to allocate ran
            // no work either -- so replaying the same nodes eagerly is correct
            // and is not a double execution. The eager path needs no second
            // copy of the graph, which is precisely the memory we could not
            // get, so it is the one path that can still succeed here.
            GGML_LOG_WARN("%s: no device memory for the CUDA graph executable; "
                          "disabling CUDA graphs for this graph and running it eagerly\n",
                          __func__);
            ggml_cuda_graph_demote_to_eager(cuda_ctx, graph_key);
            ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, /*use_cuda_graph =*/ false,
                                                 /*cuda_graph_update_required =*/ false, graph_key);
        }
#else
        GGML_UNUSED(graph_key);
        graph_evaluated_or_captured = true;
#endif  // USE_CUDA_GRAPH
    }
}

#ifdef USE_CUDA_GRAPH
// Everything this backend initialises lazily has to be initialised BEFORE a
// stream capture opens.
//
// A lazy initialiser that runs between cudaStreamBeginCapture and
// cudaStreamEndCapture is an unsafe API call. We capture in
// cudaStreamCaptureModeRelaxed, which by design lets such a call *proceed*
// rather than invalidating the capture -- so EndCapture reports success, we get
// a graph back, and no CUDA error is ever returned. Recapturing the same work
// as cudaStreamCaptureModeGlobal (the strict mode) is what names the offender:
//
//   CUDA error: the library was not initialized
//     cublasCreate_v2(&cublas_handles[device])   common.cuh  (cublas_handle)
//
// LTX-2.5 is how this surfaced. It is the first workload on this fork whose
// *first ever* cuBLAS call happens inside a graph capture: an LLM decode has
// already run ungraphed prompt processing by the time graphs kick in, so its
// cublasCreate() always landed outside a capture and this was invisible. The
// LTX-2.5 DiT goes straight from load into a captured forward.
//
// This is deliberately eager rather than a "run the first pass without
// capturing it" heuristic. The invariant we need is that no lazy initialiser
// EVER runs inside a capture, and that is easier to keep true here, next to the
// BeginCapture call, than to keep true at every present and future call site.
static void ggml_cuda_graph_init_lazy_state(ggml_backend_cuda_context * cuda_ctx) {
    // cublasCreate() allocates a device workspace and touches driver module
    // state. cublas_handle() also installs our own workspace, which stops
    // cuBLAS stream-ordered-allocating one inside the capture later.
    (void) cuda_ctx->cublas_handle();
#if defined(GGML_USE_BLASLT)
    (void) cuda_ctx->blaslt_handle();
#endif
    (void) cuda_ctx->get_q8_1_cache_buf(4ULL << 20);

    // The memory pool for this device/stream. Constructing it reserves VMM
    // address space; growing it maps physical pages. Neither belongs in a
    // capture.
    (void) cuda_ctx->pool();
}

static bool ggml_cuda_graph_set_enabled(ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (graph->graph == nullptr) {
        if (ggml_cuda_info().devices[cuda_ctx->device].cc < GGML_CUDA_CC_VOLTA) {
            if (!graph->disable_due_to_gpu_arch) {
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to GPU architecture\n", __func__);
            }
            graph->disable_due_to_gpu_arch = true;
        }
    }

    return graph->is_enabled();
}
#endif // USE_CUDA_GRAPH

static enum ggml_status ggml_backend_cuda_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    ggml_cuda_set_device(cuda_ctx->device);

    bool use_cuda_graph             = false;
    bool cuda_graph_update_required = false;
    const void * graph_key = nullptr;

#ifdef USE_CUDA_GRAPH
    graph_key = ggml_cuda_graph_get_key(cgraph);

    use_cuda_graph = ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);

    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
    if (graph->is_enabled()) {
        bool has_pool_ops = false;
        use_cuda_graph = ggml_cuda_graph_check_compability(cgraph, &has_pool_ops);

        if (use_cuda_graph) {
            cuda_graph_update_required = ggml_cuda_graph_update_required(cuda_ctx, cgraph);

            // Pool-allocating backward ops need 1 warm-up pass to populate the CUDA
            // memory pool before graph capture (cudaMalloc during capture = failure).
            // warmup_done prevents re-arming after completion (warmup_remaining returns
            // to 0 but instance is still nullptr until first capture completes).
            if (has_pool_ops && !graph->warmup_done && graph->instance == nullptr) {
                graph->warmup_remaining = 1;
                graph->warmup_done = true;
                GGML_LOG_DEBUG("%s: pool-allocating ops detected, requiring 1 warm-up pass\n", __func__);
            }

            // Defer capture during warm-up (execute without graph to populate pools)
            if (graph->warmup_remaining > 0) {
                graph->warmup_remaining--;
                use_cuda_graph = false;
                GGML_LOG_DEBUG("%s: warm-up pass (%d remaining)\n", __func__, graph->warmup_remaining);
            }

            graph->record_update(use_cuda_graph, cuda_graph_update_required);
        }
    }
#endif // USE_CUDA_GRAPH

#ifdef USE_CUDA_GRAPH
    if (use_cuda_graph && cuda_graph_update_required) {
        // Force every lazily-initialised piece of backend state into existence
        // while we are still outside the capture (see the comment on this
        // function).
        ggml_cuda_graph_init_lazy_state(cuda_ctx);

        // Start CUDA graph capture
        {
            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
        }

        CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
        cuda_ctx->in_graph_capture = true;
    }
#endif // USE_CUDA_GRAPH

    ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, cuda_graph_update_required, graph_key);

    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    CUDA_CHECK(cudaEventRecord((cudaEvent_t)event->context, cuda_ctx->stream()));
}

static void ggml_backend_cuda_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    if (ggml_backend_is_cuda(backend)) {
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), (cudaEvent_t)event->context, 0));
    } else {
#if 0
        // untested
        auto wait_fn = [](void * user_data) {
            ggml_backend_event_t event = (ggml_backend_event_t)user_data;
            ggml_backend_event_synchronize(event);
        };

        CUDA_CHECK(cudaLaunchHostFunc(cuda_ctx->stream(), wait_fn, event));
#endif
        GGML_ABORT("fatal error");
    }
}

static void ggml_backend_cuda_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

#ifdef USE_CUDA_GRAPH
    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    const bool use_cuda_graph = ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);
#else
    const bool use_cuda_graph = false;
    GGML_UNUSED(cuda_ctx);
    GGML_UNUSED(cgraph);
#endif

    static bool enable_graph_optimization = [] {
        const char * env     = getenv("GGML_CUDA_GRAPH_OPT");
        return env != nullptr && atoi(env) == 1;
    }();

    if (!enable_graph_optimization) {
        return;
    }

    ggml_cuda_stream_context & stream_context = cuda_ctx->stream_context();
    stream_context.reset();

    if (!use_cuda_graph || ggml_backend_cuda_get_device_count() != 1) {
        return;
    }

    // number of out-degrees for a particular node
    std::unordered_map<const ggml_tensor *, int> fan_out;
    // reverse mapping of node to index in the cgraph
    std::unordered_map<const ggml_tensor *, int> node_indices;

    const auto & is_noop = [](const ggml_tensor * node) -> bool {
        return ggml_is_empty(node) || node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE ||
               node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE;
    };

    const auto & depends_on = [](const ggml_tensor * dst, const ggml_tensor * src) -> bool {
        for (uint32_t s = 0; s < GGML_MAX_SRC; ++s) {
            if (dst->src[s] == src) {
                return true;
            }
        }
        // implicit dependency if they view the same tensor
        const ggml_tensor * dst2 = dst->view_src ? dst->view_src : dst;
        const ggml_tensor * src2 = src->view_src ? src->view_src : src;
        if (dst2 == src2) {
            return true;
        }
        return false;
    };

    for (int node_idx = 0; node_idx < cgraph->n_nodes; node_idx++) {
        const ggml_tensor * node = cgraph->nodes[node_idx];
        node_indices[node]       = node_idx;

        if (is_noop(node)) {
            continue;
        }
        for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
            const ggml_tensor * src = cgraph->nodes[node_idx]->src[src_idx];
            //TODO: check why nrows > 1 fails
            if (node && !is_noop(node) && ggml_nrows(node) <= 1) {
                fan_out[src] += 1;
            }
        }
    }

    // Target Q, K, V for concurrency
    // this is a more general way to find nodes which can be candidates for concurrency (although it has not been tested for anything else):
    // 1. find fan-out (fork) nodes where the same input is used at least N times (in QKV, it would be "attn-norm")
    // 2. find the join node, where 2 or more of the outputs are required (in QKV, this would "KQ" or "flash-attn")
    // 3. account for all branches from the fork to the join
    // 4. To extend lifetimes of the tensors, we interleave the branches (see below for more details)
    // 5. save the original cgraph and restore it in graph_compute, to enable fusion within streams
    // See discussion: https://github.com/ggml-org/llama.cpp/pull/16991#issuecomment-3522620030

    const int min_fan_out = 3;
    const int max_fan_out = 3;

    // store {fork_idx, join_idx}
    std::vector<std::pair<int, int>> concurrent_node_ranges;

    for (const auto & [root_node, count] : fan_out) {
        if (count >= min_fan_out && count <= max_fan_out) {
            const int root_node_idx = node_indices[root_node];

            // only optimize for attn_norm
            // TODO: make this more generic
            if (!strstr(root_node->name, "attn_norm")) {
                continue;
            }

            bool is_part_of_event = false;
            for (const auto & [start, end] : concurrent_node_ranges) {
                if (root_node_idx >= start && root_node_idx <= end) {
                    is_part_of_event = true;
                }
            }

            if (is_part_of_event) {
                continue;
            }

            std::vector<std::vector<const ggml_tensor *>> nodes_per_branch;
            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * node = cgraph->nodes[i];
                if (!is_noop(node) && depends_on(node, root_node)) {
                    nodes_per_branch.push_back({ node });
                }
            }

            GGML_ASSERT(nodes_per_branch.size() == (size_t) count);

            //find the join point
            const ggml_tensor * join_node = nullptr;

            const auto & belongs_to_branch = [&](const ggml_tensor *                      node,
                                                 const std::vector<const ggml_tensor *> & branch) -> bool {
                for (const ggml_tensor * n : branch) {
                    if (depends_on(node, n)) {
                        return true;
                    }
                }
                return false;
            };

            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * curr_node = cgraph->nodes[i];

                int num_joins = 0;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    if (belongs_to_branch(curr_node, nodes_per_branch[branch_idx])) {
                        num_joins++;
                    }
                }

                if (num_joins >= 2) {
                    join_node = curr_node;
                    break;
                }

                bool found_branch = false;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    std::vector<const ggml_tensor *> & branch_vec = nodes_per_branch[branch_idx];
                    if (belongs_to_branch(curr_node, branch_vec)) {
                        //continue accumulating
                        if (std::find(branch_vec.begin(), branch_vec.end(), curr_node) == branch_vec.end()) {
                            branch_vec.push_back(curr_node);
                        }
                        found_branch = true;
                    }
                }

                if (!found_branch && is_noop(curr_node)) {
                    // we can put it in any branch because it will be ignored
                    nodes_per_branch[0].push_back({ curr_node });
                }
            }

            if (join_node) {
                //Create ggml_cuda_concurrent_event
                ggml_cuda_concurrent_event concurrent_event(nodes_per_branch.size());
                concurrent_event.join_node = join_node;

                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    for (const ggml_tensor * n : nodes_per_branch[branch_idx]) {
                        concurrent_event.stream_mapping[n] = branch_idx + 1;
                    }
                }

                int fork_node_idx = node_indices[root_node];
                int join_node_idx = node_indices[join_node];

                int       current_branch_idx = 0;
                int       current_node_idx   = fork_node_idx + 1;
                const int n_branches         = nodes_per_branch.size();

                int total_branch_nodes = 0;
                for (std::vector<const ggml_tensor *> branch_nodes : nodes_per_branch) {
                    total_branch_nodes += branch_nodes.size();
                }

                // there are other nodes in the middle which are unaccounted for
                // usually (cpy) nodes, then ignore this fork
                if (join_node_idx - fork_node_idx - 1 != total_branch_nodes) {
                    GGML_LOG_DEBUG(
                        "Skipping %s because the number of nodes in the middle is not equal to the total number of "
                        "branch nodes %d != %d\n",
                        root_node->name, join_node_idx - fork_node_idx - 1, total_branch_nodes);
                    continue;
                }

                // Save the original order of nodes in this region before interleaving
                // This is used later to restore grouping for fusion within streams
                concurrent_event.original_order.reserve(total_branch_nodes);
                for (int i = fork_node_idx + 1; i < join_node_idx; ++i) {
                    concurrent_event.original_order.push_back(cgraph->nodes[i]);
                }

                std::unordered_map<const ggml_tensor *, ggml_cuda_concurrent_event> & concurrent_events = cuda_ctx->stream_context().concurrent_events;
                GGML_ASSERT(concurrent_events.find(root_node) == concurrent_events.end());
                concurrent_events.emplace(root_node, std::move(concurrent_event));
                GGML_LOG_DEBUG("Adding stream at node %s %p\n", root_node->name, root_node);
                concurrent_node_ranges.emplace_back(fork_node_idx, join_node_idx);

                // interleave tensors to extend lifetimes so that ggml graph doesn't recycle them
                // example transformation:
                // [attn-norm, QMul, QNorm, QRope, KMul, KNorm, KRope, VMul, attn] ->
                // [attn-norm, QMul, KMul, VMul, QNorm, VNorm, QRope, KRope, attn]
                while (current_node_idx < join_node_idx) {
                    std::vector<const ggml_tensor *> & branch_nodes = nodes_per_branch[current_branch_idx];

                    bool has_node = false;
                    for (std::vector<const ggml_tensor *> branch_node : nodes_per_branch) {
                        has_node |= branch_node.size() > 0;
                    }

                    GGML_ASSERT(has_node);

                    if (branch_nodes.empty()) {
                        current_branch_idx = (current_branch_idx + 1) % n_branches;
                        continue;
                    }

                    cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                    current_node_idx++;
                    branch_nodes.erase(branch_nodes.begin());

                    // append all empty nodes
                    while (!branch_nodes.empty() && is_noop(branch_nodes.front())) {
                        cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                        current_node_idx++;
                        branch_nodes.erase(branch_nodes.begin());
                    }

                    current_branch_idx = (current_branch_idx + 1) % n_branches;
                }
            }
        }
    }
}

static const ggml_backend_i ggml_backend_cuda_interface = {
    /* .get_name                = */ ggml_backend_cuda_get_name,
    /* .free                    = */ ggml_backend_cuda_free,
    /* .set_tensor_async        = */ ggml_backend_cuda_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_cuda_get_tensor_async,
    /* .cpy_tensor_async        = */ ggml_backend_cuda_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_cuda_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_cuda_graph_compute,
    /* .event_record            = */ ggml_backend_cuda_event_record,
    /* .event_wait              = */ ggml_backend_cuda_event_wait,
    /* .graph_optimize          = */ ggml_backend_cuda_graph_optimize,
};

static ggml_guid_t ggml_backend_cuda_guid() {
    static ggml_guid guid = { 0x2c, 0xdd, 0xe8, 0x1c, 0x65, 0xb3, 0x65, 0x73, 0x6a, 0x12, 0x88, 0x61, 0x1c, 0xc9, 0xdc, 0x25 };
    return &guid;
}

bool ggml_backend_is_cuda(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_cuda_guid());
}

int ggml_backend_cuda_get_device_count() {
    return ggml_cuda_info().device_count;
}

void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    snprintf(description, description_size, "%s", prop.name);
}

void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total) {
    ggml_cuda_set_device(device);

    CUDA_CHECK(cudaMemGetInfo(free, total));
}

bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size) {
    if (getenv("GGML_CUDA_REGISTER_HOST") == nullptr) {
        return false;
    }

#if CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA) || defined(GGML_USE_HIP)
    cudaError_t err = cudaHostRegister(buffer, size, cudaHostRegisterPortable | cudaHostRegisterReadOnly);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();

        GGML_LOG_DEBUG("%s: failed to register %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return false;
    }
    return true;
#else
    GGML_UNUSED(buffer);
    GGML_UNUSED(size);
    return false;
#endif // CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA)
}

void ggml_backend_cuda_unregister_host_buffer(void * buffer) {
    if (getenv("GGML_CUDA_REGISTER_HOST") == nullptr) {
        return;
    }

    cudaError_t err = cudaHostUnregister(buffer);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
    }
}


// backend device

struct ggml_backend_cuda_device_context {
    int device;
    std::string name;
    std::string description;
    std::string pci_bus_id;
    int op_offload_min_batch_size;
};

static const char * ggml_backend_cuda_device_get_name(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->name.c_str();
}

static const char * ggml_backend_cuda_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->description.c_str();
}

#if defined(__linux__)
// Helper function to get available memory from /proc/meminfo for UMA systems
static bool ggml_backend_cuda_get_available_uma_memory(long * available_memory_kb, long * free_swap_kb) {
    FILE * meminfo_file = nullptr;
    // 2KB buffer for reading /proc/meminfo since it does not report size info, should be enough
    const size_t BUFFER_SIZE = 2048;
    auto file_buffer = std::make_unique<char[]>(BUFFER_SIZE);
    size_t bytes_read = 0;
    long huge_tlb_total_pages = -1;
    long huge_tlb_free_pages = -1;
    long huge_tlb_page_size = -1;

    if (available_memory_kb == nullptr || free_swap_kb == nullptr) {
        return false;
    }

    meminfo_file = fopen("/proc/meminfo", "r");
    if (meminfo_file == nullptr) {
        GGML_LOG_ERROR("%s: failed to open /proc/meminfo\n", __func__);
        return false;
    }

    // Read file into buffer
    bytes_read = fread(file_buffer.get(), 1, BUFFER_SIZE - 1, meminfo_file);
    fclose(meminfo_file);

    if (bytes_read == 0) {
        GGML_LOG_ERROR("%s: failed to read from /proc/meminfo\n", __func__);
        return false;
    }
    file_buffer[bytes_read] = '\0';

    *available_memory_kb = -1;
    *free_swap_kb = -1;

    // Parse the file buffer line by line
    char * line = file_buffer.get();
    char * line_next;
    while (line < file_buffer.get() + bytes_read) {
        // Find the end of the current line
        line_next = strchr(line, '\n');
        if (line_next != nullptr) {
            *line_next = '\0';
            line_next++;
        } else {
            line_next = file_buffer.get() + bytes_read;
        }

        long value;
        if (sscanf(line, "MemAvailable: %ld kB", &value) == 1) {
            *available_memory_kb = value;
        } else if (sscanf(line, "SwapFree: %ld kB", &value) == 1) {
            *free_swap_kb = value;
        } else if (sscanf(line, "HugePages_Total: %ld", &value) == 1) {
            huge_tlb_total_pages = value;
        } else if (sscanf(line, "HugePages_Free: %ld", &value) == 1) {
            huge_tlb_free_pages = value;
        } else if (sscanf(line, "Hugepagesize: %ld kB", &value) == 1) {
            huge_tlb_page_size = value;
        }

        line = line_next;
    }

    if (huge_tlb_total_pages != 0 && huge_tlb_total_pages != -1) {
        *available_memory_kb = huge_tlb_free_pages * huge_tlb_page_size;

        // Hugetlbfs pages are not swappable.
        *free_swap_kb = 0;
    }

    GGML_LOG_DEBUG("%s: final available_memory_kb: %ld\n", __func__, *available_memory_kb);
    return true;
}
#endif // defined(__linux__)

static void ggml_backend_cuda_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemGetInfo(free, total));

// ref: https://github.com/ggml-org/llama.cpp/pull/17368
#if defined(__linux__)
    // Check if this is a UMA (Unified Memory Architecture) system
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ctx->device));

    // Check if UMA is explicitly enabled via environment variable
    bool uma_env = getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY") != nullptr;
    bool is_uma = prop.integrated > 0 || uma_env;

    if (is_uma) {
        // For UMA systems (like DGX Spark), use system memory info
        long available_memory_kb = 0;
        long free_swap_kb = 0;

        if (ggml_backend_cuda_get_available_uma_memory(&available_memory_kb, &free_swap_kb) && available_memory_kb > 0) {
            *free = (size_t)available_memory_kb * 1024;
        } else {
            GGML_LOG_ERROR("%s: /proc/meminfo reading failed, using cudaMemGetInfo\n", __func__);
        }
    }
#endif // defined(__linux__)

}

static enum ggml_backend_dev_type ggml_backend_cuda_device_get_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void ggml_backend_cuda_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;

    props->name        = ggml_backend_cuda_device_get_name(dev);
    props->description = ggml_backend_cuda_device_get_description(dev);
    props->type        = ggml_backend_cuda_device_get_type(dev);
    props->device_id   = ctx->pci_bus_id.empty() ? nullptr : ctx->pci_bus_id.c_str();
    ggml_backend_cuda_device_get_memory(dev, &props->memory_free, &props->memory_total);

    bool host_buffer = getenv("GGML_CUDA_NO_PINNED") == nullptr;
#ifdef GGML_CUDA_NO_PEER_COPY
    bool events = false;
#else
    bool events = true;
#endif

    bool is_uma = false;
#if defined(__linux__)
    {
        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, ctx->device) == cudaSuccess) {
            is_uma = prop.integrated > 0 || getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY") != nullptr;
        }
    }
#endif

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ host_buffer,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ events,
        /* .mmap_support          = */ props->type != GGML_BACKEND_DEVICE_TYPE_IGPU && !is_uma,
    };
}

static ggml_backend_t ggml_backend_cuda_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_init(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_buffer_type(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return ggml_backend_cuda_host_buffer_type();
}

// TODO: move these functions here
static bool ggml_backend_cuda_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    // split buffers can only be used with GGML_OP_MUL_MAT
    if (op->op != GGML_OP_MUL_MAT) {
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            if (op->src[i] && op->src[i]->buffer && ggml_backend_buft_is_cuda_split(op->src[i]->buffer->buft)) {
                return false;
            }
        }
    }

    // check if all the sources are allocated on this device
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op->src[i] && op->src[i]->buffer && ggml_backend_buft_is_cuda(op->src[i]->buffer->buft)) {
            ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)op->src[i]->buffer->buft->context;
            if (buft_ctx->device != dev_ctx->device) {
                return false;
            }
        }
    }

    switch (op->op) {
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_XIELU:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                case GGML_UNARY_OP_SIGN_STE:
                case GGML_UNARY_OP_MXFP4_EDEN_STE:
                    return ggml_is_contiguous(op->src[0]);
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                    return ggml_is_contiguous_1(op->src[0]);
                case GGML_GLU_OP_SWIGLU_LIMIT:
                    // split form only (ggml_swiglu_limit), F32
                    return op->src[1] != nullptr && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                           ggml_is_contiguous_1(op->src[0]) && ggml_is_contiguous_1(op->src[1]) && ggml_is_contiguous(op) &&
                           op->src[0]->nb[0] == sizeof(float) && op->src[1]->nb[0] == sizeof(float);
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU_BACK:
            {
                int32_t params[2];
                memcpy(params, op->op_params, sizeof(params));
                const enum ggml_glu_op glu_op = (enum ggml_glu_op) params[0];
                if (glu_op != GGML_GLU_OP_SWIGLU      &&
                    glu_op != GGML_GLU_OP_GEGLU       &&
                    glu_op != GGML_GLU_OP_GEGLU_ERF   &&
                    glu_op != GGML_GLU_OP_GEGLU_QUICK) {
                    return false;
                }
                return ggml_is_contiguous(op->src[0])
                    && ggml_is_contiguous(op->src[1])
                    && ggml_is_contiguous(op->src[2]);
            }
            break;
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_LORA:
        case GGML_OP_MUL_MAT_ID:
            {
                struct ggml_tensor * a = op->src[0];
                struct ggml_tensor * b = op->src[1];
                if (a->buffer && ggml_backend_buft_is_cuda_split(a->buffer->buft)) {
                    if (a->ne[2] > 1 || a->ne[3] > 1) {
                        return false;
                    }
                    // for small weight matrices the active device can end up without any rows, don't use row split in those cases
                    // this avoids some edge cases (and the performance would not be good anyways)
                    ggml_backend_cuda_split_buffer_type_context * buft_ctx = (ggml_backend_cuda_split_buffer_type_context *) a->buffer->buft->context;
                    int64_t row_low;
                    int64_t row_high;
                    get_row_split(&row_low, &row_high, a, buft_ctx->tensor_split, dev_ctx->device);
                    if (row_low == row_high) {
                        return false;
                    }
                }
                if (b->type == GGML_TYPE_F16 && a->type != GGML_TYPE_F16) {
                    return false;
                }
#ifdef GGML_USE_MUSA
                const int cc = ggml_cuda_info().devices[dev_ctx->device].cc;
                if (b->ne[2]*b->ne[3] > 1 && !ggml_is_transposed(a) && !ggml_is_transposed(b)) {
                    if (GGML_CUDA_CC_IS_QY1(cc) && op->op == GGML_OP_MUL_MAT &&
                            a->type == GGML_TYPE_F16 && b->type == GGML_TYPE_F16) {
                        return false;
                    }
                    if (GGML_CUDA_CC_IS_QY2(cc) && op->op == GGML_OP_MUL_MAT_ID &&
                            a->type == GGML_TYPE_Q2_K && b->type == GGML_TYPE_F32) {
                        return false;
                    }
                }
#endif // GGML_USE_MUSA
                switch (a->type) {
                    case GGML_TYPE_F32:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_MXFP4:
                    case GGML_TYPE_NVFP4:
                    case GGML_TYPE_NF4:
                    case GGML_TYPE_TQ3_0:
                    case GGML_TYPE_TQ4_0:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_Q8_K:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_IQ4_XS:
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_PQ3_0:
                    case GGML_TYPE_PQ4_0:
                    case GGML_TYPE_PQ4_1:
                    case GGML_TYPE_PQ5_0:
                        return true;
                    default:
                        return false;
                }
            } break;
        case GGML_OP_MUL_MAT_ID_BACK_W:
            return ggml_cuda_mul_mat_id_back_w_supported(op);
        case GGML_OP_MUL_MAT_ID_BACK_X:
            return ggml_cuda_mul_mat_id_back_x_supported(op);
        case GGML_OP_OUT_PROD:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_GET_ROWS:
            {
                switch (op->src[0]->type) {
                    case GGML_TYPE_F16:
                    case GGML_TYPE_F32:
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_I32:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_NF4:
                    case GGML_TYPE_TQ3_0:
                    case GGML_TYPE_TQ4_0:
                    case GGML_TYPE_PQ3_0:
                    case GGML_TYPE_PQ4_0:
                    case GGML_TYPE_PQ4_1:
                    case GGML_TYPE_PQ5_0:
                        return true;
                    default:
                        return false;
                }
            } break;
        case GGML_OP_GET_ROWS_BACK:
            {
                return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->ne[2] == 1 && op->ne[3] == 1;
            } break;
        case GGML_OP_SET_ROWS:
            {
                return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16 ||
                       op->type == GGML_TYPE_Q4_0 || op->type == GGML_TYPE_Q4_1 || op->type == GGML_TYPE_Q5_0 ||
                       op->type == GGML_TYPE_Q5_1 || op->type == GGML_TYPE_Q8_0 || op->type == GGML_TYPE_IQ4_NL ||
                       op->type == GGML_TYPE_TQ3_0 || op->type == GGML_TYPE_TQ4_0) &&
                       op->src[0]->type == GGML_TYPE_F32 &&
                       (op->src[1]->type == GGML_TYPE_I64 || op->src[1]->type == GGML_TYPE_I32);
            } break;
        case GGML_OP_SET:
            {
                const ggml_type t = op->type;
                return (t == GGML_TYPE_F32 || t == GGML_TYPE_I32) &&
                    t == op->src[0]->type &&
                    t == op->src[1]->type;
            } break;
        case GGML_OP_CPY:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_BF16 || src0_type == GGML_TYPE_F16) &&
                    (src1_type == GGML_TYPE_F32 || src1_type == GGML_TYPE_BF16 || src1_type == GGML_TYPE_F16)
                ) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q8_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q8_0 && (src1_type == GGML_TYPE_F32 || src1_type == GGML_TYPE_BF16 || src1_type == GGML_TYPE_F16)) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                // K-quant, IQ-quant, NF4, and TQ3_0 to F32/BF16 (used by backward pass ggml_cast for quantized weight gradients)
                if ((src0_type == GGML_TYPE_Q4_K || src0_type == GGML_TYPE_Q5_K || src0_type == GGML_TYPE_Q6_K ||
                     src0_type == GGML_TYPE_IQ4_XS || src0_type == GGML_TYPE_NF4 || src0_type == GGML_TYPE_MXFP4 ||
                     src0_type == GGML_TYPE_NVFP4 || src0_type == GGML_TYPE_TQ3_0 || src0_type == GGML_TYPE_TQ4_0) &&
                    (src1_type == GGML_TYPE_F32 || src1_type == GGML_TYPE_BF16)) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_IQ4_NL) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == src1_type && ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1])) {
                    return true;
                }
                return false;
            } break;
        case GGML_OP_DUP:
            {
                ggml_type src0_type = op->src[0]->type;
                return src0_type != GGML_TYPE_I32 && src0_type != GGML_TYPE_I16;
            } break;
        case GGML_OP_ARGMAX:
        case GGML_OP_COUNT_EQUAL:
            {
                return true;
            } break;
        case GGML_OP_REPEAT:
            {
                ggml_type src0_type = op->src[0]->type;
                return src0_type != GGML_TYPE_I32 && src0_type != GGML_TYPE_I16;
            } break;
        case GGML_OP_REPEAT_BACK:
                return op->type == GGML_TYPE_F32 && (op->src[0]->ne[2]*op->src[0]->ne[3]) <= (1 << 15);
        case GGML_OP_CONCAT:
            {
                // concat GPU kernel only supports F32 (asserts in concat.cu)
                return op->src[0]->type == GGML_TYPE_F32
                    && op->src[1]->type == GGML_TYPE_F32
                    && op->type          == GGML_TYPE_F32;
            } break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                return false;
            } break;
        case GGML_OP_SILU_BACK:
            return ggml_is_contiguous(op->src[0]) && op->src[0]->type == GGML_TYPE_F32;
            break;
        case GGML_OP_GELU_BACK:
            return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) &&
                   (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                   op->src[0]->type == op->src[1]->type;
            break;
        case GGML_OP_NORM_BACK:
            return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) &&
                   op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
            break;
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM:
        case GGML_OP_L2_NORM:
            return true;
        case GGML_OP_RMS_NORM_BACK:
            return ggml_is_contiguous(op->src[0]);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_ADD:
        case GGML_OP_ADD_SCALED:
        case GGML_OP_ADD_ID:
        case GGML_OP_ADD1:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
        case GGML_OP_SCALE:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_CLAMP:
        case GGML_OP_LOG:
            return true;
        case GGML_OP_SSM_SCAN: {
            if (op->src[3]->ne[0] == 1) {
                // Mamba2
                // (kernel only supports (d_state == 128 || d_state == 256) && d_head % 16 == 0)
                return (op->src[0]->ne[0] == 128 || op->src[0]->ne[0] == 256) && op->src[0]->ne[1] % 16 == 0;
            } else {
                // Mamba
                // (kernel only supports d_state == 16, d_head == 1, n_head % 128 == 0, n_group == 1)
                return op->src[0]->ne[0] == 16 && op->src[0]->ne[1] == 1 && op->src[0]->ne[2] % 128 == 0 && op->src[4]->ne[1] == 1;
            }
        }
        case GGML_OP_SSM_CONV: {
            // assumes d_inner % threads == 0
            return op->src[0]->ne[1] % 128 == 0;
        }
        case GGML_OP_CONT:
            return true;
        case GGML_OP_DIAG_MASK_INF:
            return true;
        case GGML_OP_SOFT_MAX:
            return true;
        case GGML_OP_SOFT_MAX_BACK: {
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));
            return max_bias == 0.0f;
        }
        case GGML_OP_ROLL:
            if(op->src[0]->type == GGML_TYPE_F32) {
                return true;
            }
            return false;
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK: {
            return op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) && ggml_is_contiguous_2(op->src[0]);
        }
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_3D:
        case GGML_OP_CONV_2D:
        case GGML_OP_CONV_2D_DW:
        case GGML_OP_CONV_TRANSPOSE_2D:
        case GGML_OP_POOL_2D:
        case GGML_OP_ACC:
            return true;
        case GGML_OP_SUM:
            return ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_TOP_K:
            return true;  // radix selection fallback for HIP when ncols > 1024
        case GGML_OP_ARGSORT:
#ifndef GGML_CUDA_USE_CUB
            return op->src[0]->ne[0] <= 1024;
#else
            return true;
#endif
        case GGML_OP_TOP_K_MASK:
            return op->type == GGML_TYPE_F32;
        case GGML_OP_SPARSE_ATTN:
            {
                const ggml_type kt = op->src[1]->type;
                const bool kv_supported = (kt == GGML_TYPE_F32 || kt == GGML_TYPE_F16 || kt == GGML_TYPE_Q4_0);
                if (!(op->src[0]->type == GGML_TYPE_F32 &&                  // Q
                      kv_supported &&                                       // K (F32, F16, or Q4_0)
                      op->src[1]->type == op->src[2]->type &&               // V must match K
                      op->src[3]->type == GGML_TYPE_I32 &&                  // indices
                      op->type == GGML_TYPE_F32)) {
                    return false;
                }
                // Q4_0 requires D_k and D_v to be QK4_0-aligned.
                if (kt == GGML_TYPE_Q4_0) {
                    if (op->src[0]->ne[0] % QK4_0 != 0) return false;
                    if (op->src[2]->ne[0] % QK4_0 != 0) return false;
                }
                // Two kernels: inline (caches all top_K in shmem) and tiled
                // (O(D_k + TILE + D_v) shmem, unbounded top_K). At least one must fit.
                const int64_t D_k   = op->src[0]->ne[0];
                const int64_t D_v   = op->src[2]->ne[0];
                const int64_t top_K = op->src[3]->ne[0];
                const size_t max_shmem = ggml_cuda_info().devices[ggml_cuda_get_device()].smpb;
                const size_t shmem_inline = (D_k + 2*top_K + 32) * sizeof(float);
                const size_t shmem_tiled  = (D_k + 256 + 256 + 32 + D_v) * sizeof(float);
                return (shmem_inline <= max_shmem) || (shmem_tiled <= max_shmem);
            }
        case GGML_OP_LITTLEBIT_MUL_MAT:
            return ggml_cuda_littlebit_mul_mat_supported(op);
        case GGML_OP_LITTLEBIT_MUL_MAT_ID:
            return ggml_cuda_littlebit_mul_mat_id_supported(op);
        case GGML_OP_LITTLEBIT_UNPACK:
            return op->src[0]->type == GGML_TYPE_I8 && op->type == GGML_TYPE_F32 &&
                   op->src[0]->ne[0] == (op->ne[0] + 7) / 8 && op->src[0]->ne[1] == op->ne[1];
        case GGML_OP_TEQUILA_MUL_MAT:
            return ggml_cuda_tequila_mul_mat_supported(op);
        case GGML_OP_TEQUILA_MUL_MAT_ID:
            return ggml_cuda_tequila_mul_mat_id_supported(op);
        case GGML_OP_BITCOS_MUL_MAT:
            return ggml_cuda_bitcos_mul_mat_supported(op);
        case GGML_OP_BITCOS_MUL_MAT_ID:
            return ggml_cuda_bitcos_mul_mat_id_supported(op);
        case GGML_OP_TUCKER_CONTRACT:
            return ggml_cuda_tucker_contract_supported(op);
        case GGML_OP_SPARSE_CSR_MUL_MAT:
            return ggml_cuda_sparse_csr_mul_mat_supported(op);
        case GGML_OP_SPARSE_CSR_MUL_MAT_ID:
            return ggml_cuda_sparse_csr_mul_mat_id_supported(op);
        case GGML_OP_SUPER_EXPERT_ROUTE:
            return ggml_cuda_super_expert_route_supported(op);
        case GGML_OP_NESTQUANT_E8_MUL_MAT:
            return ggml_cuda_nestquant_e8_mul_mat_supported(op);
        case GGML_OP_NESTQUANT_E8_MUL_MAT_ID:
            return ggml_cuda_nestquant_e8_mul_mat_id_supported(op);
        case GGML_OP_FLUTE_LUT_MUL_MAT:
            return ggml_cuda_flute_lut_mul_mat_supported(op);
        case GGML_OP_FLUTE_LUT_MUL_MAT_ID:
            return ggml_cuda_flute_lut_mul_mat_id_supported(op);
        case GGML_OP_QTIP_MUL_MAT:
            return ggml_cuda_qtip_mul_mat_supported(op);
        case GGML_OP_QTIP_MUL_MAT_ID:
            return ggml_cuda_qtip_mul_mat_id_supported(op);
        case GGML_OP_DYNAEXQ_OVERRIDE_ID:
            return ggml_cuda_dynaexq_override_supported(op);
        case GGML_OP_DSV4_ACTQ:
            return ggml_cuda_dsv4_actq_supported(op);
        case GGML_OP_DSV4_MOE_WSUM:
            return ggml_cuda_dsv4_moe_wsum_supported(op);
        case GGML_OP_DSV4_IDX_SCORE:
            return ggml_cuda_dsv4_idx_score_supported(op);
        case GGML_OP_DSV4_TOPK:
            return ggml_cuda_dsv4_topk_supported(op);
        case GGML_OP_MHC_PRE:
        case GGML_OP_MHC_POST:
            return ggml_cuda_mhc_supported(op);
        case GGML_OP_KDA_STEP:
            return ggml_cuda_kda_step_supported(op);
        case GGML_OP_KDA_CONV:
            return ggml_cuda_kda_conv_supported(op);
        case GGML_OP_DSA_IDX_REDUCE:
            return ggml_cuda_dsa_idx_reduce_supported(op);
        case GGML_OP_DSA_ATTN:
            return ggml_cuda_dsa_attn_supported(op);
        case GGML_OP_FWHT:
            return ggml_cuda_fwht_supported(op);
        case GGML_OP_SKETCH_TOPK:
            {
                if (!(op->src[0]->type == GGML_TYPE_F32 &&    // sk
                      op->src[1]->type == GGML_TYPE_F32 &&    // sq
                      op->type == GGML_TYPE_I32)) {           // indices output
                    return false;
                }
                if (op->src[2] != nullptr &&
                    op->src[2]->type != GGML_TYPE_F32 &&
                    op->src[2]->type != GGML_TYPE_F16) {
                    return false;
                }
                // Shared memory: s_sq[d_sketch] + s_count[BSZ=256] floats.
                // No K-sized shared memory — fused kernel never materializes scores.
                const int64_t d_sketch = op->src[0]->ne[0];
                const size_t  shmem    = (d_sketch + 256) * sizeof(float);
                const size_t  max_shmem = ggml_cuda_info().devices[ggml_cuda_get_device()].smpb;
                return shmem <= max_shmem;
            }
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN:
        case GGML_OP_GROUP_NORM:
            return ggml_is_contiguous(op->src[0]);
        case GGML_OP_PAD:
            // pad GPU kernel only supports F32 (asserts in pad.cu)
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_UPSCALE:
            // upscale GPU kernel only supports F32 (asserts in upscale.cu)
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ARANGE:
        case GGML_OP_TIMESTEP_EMBEDDING:
        case GGML_OP_LEAKY_RELU:
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
            return true;
        case GGML_OP_FLASH_ATTN_EXT:
            return ggml_cuda_flash_attn_ext_supported(dev_ctx->device, op);
        case GGML_OP_FLASH_ATTN_BACK: {
            // Q (src[0]) and dO (src[3]) must be F32. K (src[1]) and V (src[2]) can be F16.
            const auto kt = op->src[1]->type;
            const auto vt = op->src[2]->type;
            // The kernels also require K and V to share a type, an F32 mask, and F16 K/V only on the optimized
            // head sizes (the generic fallback kernel is F32 only); claiming more aborts the process mid-graph.
            const int64_t hd = op->src[0]->ne[0];
            const bool opt_head = hd % 4 == 0 && (hd == 64 || hd == 80 || hd == 96 || hd == 128 || hd == 168 || hd == 256);
            return op->src[0]->type == GGML_TYPE_F32 &&
                   (kt == GGML_TYPE_F32 || kt == GGML_TYPE_F16) &&
                   vt == kt &&
                   (kt == GGML_TYPE_F32 || opt_head) &&
                   (op->src[4] == nullptr || op->src[4]->type == GGML_TYPE_F32);
        }
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_TOPK_TAIL_KL:
        case GGML_OP_TOPK_TAIL_KL_BACK:
        case GGML_OP_CROSS_ENTROPY_LOSS_CHUNKED:
        case GGML_OP_CROSS_ENTROPY_LOSS_CHUNKED_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
            return true;
        case GGML_OP_OPT_STEP_EX:
            return ggml_cuda_opt_step_ex_supported(op);
        case GGML_OP_FILL:
        case GGML_OP_CUMSUM:
        case GGML_OP_TRI:
        case GGML_OP_DIAG:
            return true;
        case GGML_OP_SOLVE_TRI:
            // both kernels (the fast warp kernel and the cuBLAS trsm path) solve the LOWER triangle only; the upper solve that the SOLVE_TRI backward
            // issues for dL/dB (A^T is upper) would silently read the wrong triangle, so it must fall back to a backend that honors the flag
            return ggml_get_op_params_i32(op, 0) != 0;

        default:
            return false;
    }
}

static bool ggml_backend_cuda_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;
    const bool integrated = ggml_cuda_info().devices[dev_ctx->device].integrated;
    return (((ggml_backend_buft_is_cuda(buft) || ggml_backend_buft_is_cuda_split(buft)) && buft->device == dev) || (integrated && ggml_backend_buft_is_cuda_host(buft)));
}

static int64_t get_op_batch_size(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_GET_ROWS:
            return op->ne[1]; // Number of rows requested — offload when above min_batch threshold
        case GGML_OP_MUL_MAT:
            return op->ne[1];
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            return op->ne[2];
        default:
            return ggml_nrows(op);
    }
}

static bool ggml_backend_cuda_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    return get_op_batch_size(op) >= dev_ctx->op_offload_min_batch_size;
}

static ggml_backend_event_t ggml_backend_cuda_device_event_new(ggml_backend_dev_t dev) {
#ifdef GGML_CUDA_NO_PEER_COPY
    return nullptr;
#else
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *)dev->context;

    ggml_cuda_set_device(dev_ctx->device);

    cudaEvent_t event;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));

    return new ggml_backend_event {
        /* .device  = */ dev,
        /* .context = */ event,
    };
#endif
}

static void ggml_backend_cuda_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);

    CUDA_CHECK(cudaEventDestroy((cudaEvent_t)event->context));
    delete event;
}

static void ggml_backend_cuda_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    CUDA_CHECK(cudaEventSynchronize((cudaEvent_t)event->context));
}

static const ggml_backend_device_i ggml_backend_cuda_device_interface = {
    /* .get_name                = */ ggml_backend_cuda_device_get_name,
    /* .get_description         = */ ggml_backend_cuda_device_get_description,
    /* .get_memory              = */ ggml_backend_cuda_device_get_memory,
    /* .get_type                = */ ggml_backend_cuda_device_get_type,
    /* .get_props               = */ ggml_backend_cuda_device_get_props,
    /* .init_backend            = */ ggml_backend_cuda_device_init_backend,
    /* .get_buffer_type         = */ ggml_backend_cuda_device_get_buffer_type,
    /* .get_host_buffer_type    = */ ggml_backend_cuda_device_get_host_buffer_type,
    /* .buffer_from_host_ptr    = */ NULL,
    /* .supports_op             = */ ggml_backend_cuda_device_supports_op,
    /* .supports_buft           = */ ggml_backend_cuda_device_supports_buft,
    /* .offload_op              = */ ggml_backend_cuda_device_offload_op,
    /* .event_new               = */ ggml_backend_cuda_device_event_new,
    /* .event_free              = */ ggml_backend_cuda_device_event_free,
    /* .event_synchronize       = */ ggml_backend_cuda_device_event_synchronize,
};

// backend reg

struct ggml_backend_cuda_reg_context {
    std::vector<ggml_backend_dev_t> devices;
};

static const char * ggml_backend_cuda_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return GGML_CUDA_NAME;
}

static size_t ggml_backend_cuda_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    return ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_cuda_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return ctx->devices[index];
}

static ggml_backend_feature * ggml_backend_cuda_get_features(ggml_backend_reg_t reg) {
    static std::vector<ggml_backend_feature> features = []() {
        std::vector<ggml_backend_feature> features;
    #define _STRINGIFY(...) #__VA_ARGS__
    #define STRINGIFY(...) _STRINGIFY(__VA_ARGS__)

    #ifdef __CUDA_ARCH_LIST__
        features.push_back({ "ARCHS", STRINGIFY(__CUDA_ARCH_LIST__) });
    #endif

    #ifdef GGML_CUDA_FORCE_MMQ
        features.push_back({ "FORCE_MMQ", "1" });
    #endif

    #ifdef GGML_CUDA_FORCE_CUBLAS
        features.push_back({ "FORCE_CUBLAS", "1" });
    #endif

    #ifndef GGML_USE_VMM
        features.push_back({ "NO_VMM", "1" });
    #endif

    #ifdef GGML_CUDA_NO_PEER_COPY
        features.push_back({ "NO_PEER_COPY", "1" });
    #endif

    #ifdef GGML_CUDA_USE_GRAPHS
        features.push_back({ "USE_GRAPHS", "1" });
    #endif

    #ifdef GGML_CUDA_PEER_MAX_BATCH_SIZE
        features.push_back({ "PEER_MAX_BATCH_SIZE", STRINGIFY(GGML_CUDA_PEER_MAX_BATCH_SIZE) });
    #endif

    #ifdef GGML_CUDA_FA_ALL_QUANTS
        features.push_back({ "FA_ALL_QUANTS", "1" });
    #endif

    {
        const auto & info = ggml_cuda_info();
        for (int id = 0; id < info.device_count; ++id) {
            if (blackwell_mma_available(info.devices[id].cc)) {
                features.push_back({ "BLACKWELL_NATIVE_FP4", "1"});
                break;
            }
        }
    }

    #undef _STRINGIFY
    #undef STRINGIFY

        features.push_back({ nullptr, nullptr });

        return features;
    }();

    return features.data();

    GGML_UNUSED(reg);
}

static void * ggml_backend_cuda_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
    if (strcmp(name, "ggml_backend_split_buffer_type") == 0) {
        return (void *)ggml_backend_cuda_split_buffer_type;
    }
    if (strcmp(name, "ggml_backend_register_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_register_host_buffer;
    }
    if (strcmp(name, "ggml_backend_unregister_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_unregister_host_buffer;
    }
    if (strcmp(name, "ggml_backend_get_features") == 0) {
        return (void *)ggml_backend_cuda_get_features;
    }
    if (strcmp(name, "ggml_backend_cuda_littlebit_launch_count") == 0) {
        return (void *)ggml_cuda_littlebit_launch_count;
    }
    if (strcmp(name, "ggml_cuda_moe_skip_set_runtime") == 0) {
        return (void *)ggml_cuda_moe_skip_set_runtime;
    }
    if (strcmp(name, "ggml_cuda_moe_skip_get_generation") == 0) {
        return (void *)ggml_cuda_moe_skip_get_generation;
    }
    if (strcmp(name, "ggml_cuda_moe_skip_is_active") == 0) {
        return (void *)ggml_cuda_moe_skip_is_active;
    }
    return nullptr;
}

static const ggml_backend_reg_i ggml_backend_cuda_reg_interface = {
    /* .get_name          = */ ggml_backend_cuda_reg_get_name,
    /* .get_device_count  = */ ggml_backend_cuda_reg_get_device_count,
    /* .get_device        = */ ggml_backend_cuda_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_cuda_reg_get_proc_address,
};

// backend registry
ggml_backend_reg_t ggml_backend_cuda_reg() {
    static ggml_backend_reg reg;
    static bool initialized = false;

    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialized) {
            // Set CUDA_SCALE_LAUNCH_QUEUES before any CUDA API call to improve multi-GPU pipeline parallelism performance
            // PR: https://github.com/ggml-org/llama.cpp/pull/19042
            if (getenv("CUDA_SCALE_LAUNCH_QUEUES") == nullptr) {
#ifdef _WIN32
                _putenv_s("CUDA_SCALE_LAUNCH_QUEUES", "4x");
#else
                setenv("CUDA_SCALE_LAUNCH_QUEUES", "4x", 0); // don't overwrite if already set
#endif // _WIN32
            }

            ggml_backend_cuda_reg_context * ctx = new ggml_backend_cuda_reg_context;
            const int min_batch_size = getenv("GGML_OP_OFFLOAD_MIN_BATCH") ? atoi(getenv("GGML_OP_OFFLOAD_MIN_BATCH")) : 32;

            for (int i = 0; i < ggml_cuda_info().device_count; i++) {
                ggml_backend_cuda_device_context * dev_ctx = new ggml_backend_cuda_device_context;
                dev_ctx->device = i;
                dev_ctx->name = GGML_CUDA_NAME + std::to_string(i);

                cudaDeviceProp prop;
                CUDA_CHECK(cudaGetDeviceProperties(&prop, i));
                dev_ctx->description = prop.name;

                char pci_bus_id[16] = {};
                snprintf(pci_bus_id, sizeof(pci_bus_id), "%04x:%02x:%02x.0", prop.pciDomainID, prop.pciBusID, prop.pciDeviceID);
                dev_ctx->pci_bus_id = pci_bus_id;
                dev_ctx->op_offload_min_batch_size = min_batch_size;

                ggml_backend_dev_t dev = new ggml_backend_device {
                    /* .iface   = */ ggml_backend_cuda_device_interface,
                    /* .reg     = */ &reg,
                    /* .context = */ dev_ctx
                };
                ctx->devices.push_back(dev);
            }

            reg = ggml_backend_reg {
                /* .api_version = */ GGML_BACKEND_API_VERSION,
                /* .iface       = */ ggml_backend_cuda_reg_interface,
                /* .context     = */ ctx
            };
        }

        initialized = true;
    }

    return &reg;
}

ggml_backend_t ggml_backend_cuda_init(int device) {
    if (device < 0 || device >= ggml_backend_cuda_get_device_count()) {
        GGML_LOG_ERROR("%s: invalid device %d\n", __func__, device);
        return nullptr;
    }

    ggml_backend_cuda_context * ctx = new ggml_backend_cuda_context(device);
    if (ctx == nullptr) {
        GGML_LOG_ERROR("%s: failed to allocate context\n", __func__);
        return nullptr;
    }

    ggml_backend_t cuda_backend = new ggml_backend {
        /* .guid    = */ ggml_backend_cuda_guid(),
        /* .iface   = */ ggml_backend_cuda_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device),
        /* .context = */ ctx,
    };

    return cuda_backend;
}

GGML_BACKEND_DL_IMPL(ggml_backend_cuda_reg)
