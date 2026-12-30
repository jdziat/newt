#include "ggml-cuda.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "../ggml-opt-step.h"

#include "ggml-cuda/allreduce.cuh"
#include "ggml-cuda/blaslt.cuh"
#include "ggml-cuda/common-arch.cuh"
#include "ggml-cuda/common-context.cuh"
#include "ggml-cuda/common-launch.cuh"
#include "ggml-cuda/graph.cuh"
#include "ggml-cuda/mmid.cuh"
#include "ggml-cuda/acc.cuh"
#include "ggml-cuda/add-id.cuh"
#include "ggml-cuda/add-scaled.cuh"
#include "ggml-cuda/arange.cuh"
#include "ggml-cuda/argmax.cuh"
#include "ggml-cuda/argsort.cuh"
#include "ggml-cuda/batch-copy.cuh"
#include "ggml-cuda/binbcast.cuh"
#include "ggml-cuda/clamp.cuh"
#include "ggml-cuda/col2im-1d.cuh"
#include "ggml-cuda/concat.cuh"
#include "ggml-cuda/conv-transpose-1d.cuh"
#include "ggml-cuda/conv2d.cuh"
#include "ggml-cuda/conv2d-dw.cuh"
#include "ggml-cuda/conv2d-transpose.cuh"
#include "ggml-cuda/conv3d.cuh"
#include "ggml-cuda/convert.cuh"
#include "ggml-cuda/count-equal.cuh"
#include "ggml-cuda/cpy.cuh"
#include "ggml-cuda/cross-entropy-loss.cuh"
#include "ggml-cuda/cross-entropy-loss-chunked.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/diag.cuh"
#include "ggml-cuda/fattn.cuh"
#include "ggml-cuda/fattn-back.cuh"
#include "ggml-cuda/fattn-tq-qjl.cuh"
#include "ggml-cuda/fusion.cuh"
#include "ggml-cuda/fwht.cuh"
#include "ggml-cuda/getrows.cuh"
#include "ggml-cuda/im2col.cuh"
#include "ggml-cuda/internal-ops.cuh"
#include "ggml-cuda/mm.cuh"
#include "ggml-cuda/mmvf.cuh"
#include "ggml-cuda/mmvq-pq4_1.cuh"
#include "ggml-cuda/mmvq-pq4_2.cuh"

extern void ggml_cuda_pq4_2_moe_cache_set(int device, int32_t * ws_buf, size_t ws_cap_ints, void * tiles_buf, size_t tiles_cap_bytes);
extern void ggml_cuda_pq4_2_moe_cache_invalidate(int device);
extern void ggml_cuda_pq4_2_moe_cache_clear(int device);
extern bool ggml_cuda_mul_mat_id_pq4_2_wsum_supported(const ggml_tensor * mm_down, const ggml_tensor * weights, const ggml_tensor * dst);
extern bool ggml_cuda_mul_mat_id_pq4_2_wsum_ext(ggml_backend_cuda_context & ctx, const ggml_tensor * mm_down, const ggml_tensor * weights, const ggml_tensor * dst);

struct ggml_cuda_pq4_2_moe_cache_guard {
    int  device = -1;
    bool active = false;
    ggml_cuda_pq4_2_moe_cache_guard() = default;
    void activate(int dev, int32_t * ws_buf, size_t ws_cap_ints, void * tiles_buf, size_t tiles_cap_bytes) {
        device = dev;
        active = true;
        ggml_cuda_pq4_2_moe_cache_set(dev, ws_buf, ws_cap_ints, tiles_buf, tiles_cap_bytes);
    }
    ~ggml_cuda_pq4_2_moe_cache_guard() {
        if (active) {
            ggml_cuda_pq4_2_moe_cache_clear(device);
        }
    }
    ggml_cuda_pq4_2_moe_cache_guard(const ggml_cuda_pq4_2_moe_cache_guard &) = delete;
    ggml_cuda_pq4_2_moe_cache_guard & operator=(const ggml_cuda_pq4_2_moe_cache_guard &) = delete;
};
#include "ggml-cuda/norm.cuh"
#include "ggml-cuda/opt-step-adamw.cuh"
#include "ggml-cuda/opt-step-ex.cuh"
#include "ggml-cuda/opt-step-sgd.cuh"
#include "ggml-cuda/out-prod.cuh"
#include "ggml-cuda/mul-mat-id-back-w.cuh"
#include "ggml-cuda/mul-mat-id-back-x.cuh"
#include "ggml-cuda/pad.cuh"
#include "ggml-cuda/pool2d.cuh"
#include "ggml-cuda/pool1d.cuh"
#include "ggml-cuda/rope.cuh"
#include "ggml-cuda/roll.cuh"
#include "ggml-cuda/scale.cuh"
#include "ggml-cuda/sleep.cuh"
#include "ggml-cuda/softmax.cuh"
#include "ggml-cuda/sparse-attn.cuh"
#include "ggml-cuda/sketch-topk.cuh"
#include "ggml-cuda/ssm-conv.cuh"
#include "ggml-cuda/ssm-scan.cuh"
#include "ggml-cuda/sum.cuh"
#include "ggml-cuda/sumrows.cuh"
#include "ggml-cuda/top-k.cuh"
#include "ggml-cuda/top-k-mask.cuh"
#include "ggml-cuda/topk-moe.cuh"
#include "ggml-cuda/mean.cuh"
#include "ggml-cuda/tsembd.cuh"
#include "ggml-cuda/unary.cuh"
#include "ggml-cuda/upscale.cuh"
#include "ggml-cuda/wkv.cuh"
#include "ggml-cuda/gla.cuh"
#include "ggml-cuda/gated_delta_net.cuh"
#include "ggml-cuda/dsv4-hc.cuh"
#include "ggml-cuda/sageattn3-fp4.cuh"
#include "ggml-cuda/quartet-fp4.cuh"
#include "ggml-cuda/dspark-megakernel.cuh"

extern "C" int ggml_cuda_sageattn3_fp4_sparse_host(const ggml_sageattn3_fp4_params * host_params);
extern "C" int ggml_cuda_dspark_megakernel_walk(const ggml_dspark_megakernel_params * host_params);

// Fused StateQuant Gated DeltaNet CUDA launchers (statequant-gdn.cu, sm_80+ / sm_120 / sm_121)
void ggml_cuda_statequant_damp_int8_gdn_step(
        const float * q, const float * k, const float * v,
        const float * g_log, const float * beta, const uint8_t * head_is_fp16,
        int8_t * s_q8, uint16_t * s_scale_u16, uint16_t * s_fp16_u16,
        const uint16_t * outlier_idx, uint16_t * outlier_fp16_u16,
        float * dst_y, int H, int K, int V, int outlier_k, float scale, cudaStream_t stream);

void ggml_cuda_statequant_leap_int4_gdn_step(
        const float * q, const float * k, const float * v,
        const float * g_log, const float * beta, uint8_t * s_q4,
        uint16_t * s_gscale_u16, const void * comp_slots, float * window_f32_out,
        float * dst_y, int H, int K, int V, int n_comp, float scale, cudaStream_t stream);

bool ggml_cuda_op_gated_delta_net_statequant(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, int sq_mode);

static inline int ggml_cuda_statequant_env_mode() {
    const char * v = std::getenv("LLAMA_STATEQUANT");
    if (!v || v[0] == '\0') return 0;
    if (std::strcmp(v, "damp_int8") == 0 || std::strcmp(v, "damp") == 0 ||
        std::strcmp(v, "int8") == 0 || std::strcmp(v, "1") == 0) {
        return 1;
    }
    if (std::strcmp(v, "leap_int4") == 0 || std::strcmp(v, "leap") == 0 ||
        std::strcmp(v, "int4") == 0 || std::strcmp(v, "2") == 0) {
        return 2;
    }
    return 0;
}
#include "ggml-cuda/set.cuh"
#include "ggml-cuda/set-rows.cuh"
#include "ggml-cuda/pad_reflect_1d.cuh"
#include "ggml-cuda/solve_tri.cuh"
#include "ggml-cuda/tri.cuh"
#include "ggml-cuda/fill.cuh"
#include "ggml-cuda/littlebit.cuh"
#include "ggml-cuda/tequila.cuh"
#include "ggml-cuda/nestquant-flute.cuh"
#include "ggml-cuda/dynaexq.cuh"
#include "ggml-cuda/dsv4.cuh"
#include "ggml-cuda/monomoe.cuh"
#include "ggml-cuda/lightning-indexer.cuh"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cinttypes>
#include <climits>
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

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "ggml-backend-dl.h"
#include <nvml.h>
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static_assert(sizeof(half) == sizeof(ggml_fp16_t), "wrong fp16 size");

#define GGML_LOG_WARN_ONCE(str) \
    { static std::once_flag warn_flag; std::call_once(warn_flag, []() { GGML_LOG_WARN(str); }); }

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

// map a (possibly virtual) device id to the physical CUDA device that backs it
static int ggml_cuda_get_physical_device(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_device;
}

// this is faster on Windows
// probably because the Windows CUDA libraries forget to make this check before invoking the drivers
void ggml_cuda_set_device(int device) {
    // translate the (possibly virtual) device id to the physical CUDA device that backs it
    const int physical_device = ggml_cuda_get_physical_device(device);

    int current_device;
    CUDA_CHECK(cudaGetDevice(&current_device));

    if (physical_device == current_device) {
        return;
    }

    CUDA_CHECK(cudaSetDevice(physical_device));
}

int ggml_cuda_get_device() {
    int id;
    CUDA_CHECK(cudaGetDevice(&id));
    return id;
}

static bool ggml_cuda_env_flag(const char * name) {
    const char * env = getenv(name);
    return env != nullptr && std::atoi(env) != 0;
}

static int ggml_cuda_env_int(const char * name, int default_value) {
    const char * env = getenv(name);
    return env != nullptr ? std::atoi(env) : default_value;
}

static bool ggml_cuda_env_set(const char * name) {
    return getenv(name) != nullptr;
}

static bool ggml_cuda_unified_memory_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_ENABLE_UNIFIED_MEMORY");
    return enabled;
}

static bool ggml_cuda_pinned_memory_disabled() {
    static const bool disabled = ggml_cuda_env_flag("GGML_CUDA_NO_PINNED");
    return disabled;
}

static void * ggml_cuda_host_malloc(size_t size) {
    if (ggml_cuda_pinned_memory_disabled()) {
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

static bool ggml_cuda_register_host_enabled() {
#if defined(_WIN32) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int def = 1;
#else
    // pinning the mmap'd model hung or slowed some Linux systems (#6149), and the open kernel modules cannot pin read-only memory
    const int def = 0;
#endif
    static const bool enabled = ggml_cuda_env_int("GGML_CUDA_REGISTER_HOST", def) != 0 && !ggml_cuda_pinned_memory_disabled();
    return enabled;
}

static bool ggml_cuda_fusion_disabled() {
    static const bool disabled = ggml_cuda_env_flag("GGML_CUDA_DISABLE_FUSION");
    return disabled;
}

static bool ggml_cuda_p2p_enabled() {
    static const bool enabled = ggml_cuda_env_set("GGML_CUDA_P2P");
    return enabled;
}

bool ggml_cuda_pool_debug_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_POOL_DEBUG");
    return enabled;
}

static int ggml_cuda_op_offload_min_batch() {
    static const int min_batch = ggml_cuda_env_int("GGML_OP_OFFLOAD_MIN_BATCH", 32);
    return min_batch;
}

static cudaError_t ggml_cuda_device_malloc(void ** ptr, size_t size, int device) {
    ggml_cuda_set_device(device);
    cudaError_t err;
    if (ggml_cuda_unified_memory_enabled()) {
        err = cudaMallocManaged(ptr, size);
#if defined(GGML_USE_HIP)
        if (err == hipSuccess) {
            // hipMemAdviseSetCoarseGrain is an optional performance hint;
            // ignore errors (e.g. hipErrorInvalidValue on some APU/iGPU configs).
            (void)cudaMemAdvise(*ptr, size, hipMemAdviseSetCoarseGrain, device);
            (void)hipGetLastError(); // clear any error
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
static int ggml_cuda_parse_id(const char * devName) {
    // A list of possible Target IDs can be found under the rocclr/clr repo in device.cpp
    // these values are not stable so this is susceptible to breakage
    // https://github.com/ROCm/clr/blob/amd-staging/rocclr/device/device.cpp
    // Extract the base architecture model ("gfx908:sramecc+:xnack-" -> "908")
    std::string archName = devName;
    archName.erase(0, 3);
    archName = archName.substr(0, archName.find(':'));

    const auto hex = [](const std::string & s) { return (int) strtoul(s.c_str(), nullptr, 16); };

    int cc = 0;

    // tease out the version information
    if (archName.size() > 8) {
        // versions labeled generic use '-' as delimiter
        if (archName.compare(archName.size() - 8, 8, "-generic") == 0) {
            archName.resize(archName.size() - 8);
            const size_t sep = archName.find('-');
            cc = 0x100 * hex(archName.substr(0, sep));
            if (sep != std::string::npos) {
                cc += 0x10 * hex(archName.substr(sep + 1));
            }
        }
    } else if (archName.size() >= 3) {
        // ordinary IDs are the version in hex
        cc = hex(archName);
    }

    return GGML_CUDA_CC_OFFSET_AMD + cc;
}
#endif // defined(GGML_USE_HIP)

static ggml_cuda_device_info ggml_cuda_init() {
    ggml_cuda_device_info info = {};

    cudaError_t err = cudaGetDeviceCount(&info.physical_device_count);
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: failed to initialize " GGML_CUDA_NAME ": %s\n", __func__, cudaGetErrorString(err));
        return info;
    }

    GGML_ASSERT(info.physical_device_count <= GGML_CUDA_MAX_DEVICES);

    // by default expose exactly the physical devices; GGML_CUDA_DEVICES can request a different
    // number of (virtual) devices to emulate multi-GPU systems on a machine with fewer GPUs
    info.device_count = info.physical_device_count;

    const char * devices_env = getenv("GGML_CUDA_DEVICES");
    if (devices_env != nullptr && info.physical_device_count > 0) {
        const int requested = atoi(devices_env);
        if (requested > 0) {
            info.device_count = requested;
        } else {
            GGML_LOG_WARN("%s: ignoring invalid GGML_CUDA_DEVICES=\"%s\"\n", __func__, devices_env);
        }
    }

    if (info.device_count > GGML_CUDA_MAX_DEVICES) {
        GGML_LOG_WARN("%s: requested %d devices, clamping to GGML_CUDA_MAX_DEVICES=%d\n",
                      __func__, info.device_count, GGML_CUDA_MAX_DEVICES);
        info.device_count = GGML_CUDA_MAX_DEVICES;
    }

    // map each (virtual) device to a backing physical device (round-robin), assign each its index
    // among the (virtual) devices sharing that physical GPU, and store the per-physical share count
    int physical_share_count[GGML_CUDA_MAX_DEVICES] = {};
    GGML_ASSERT(info.device_count == 0 || info.physical_device_count > 0);
    for (int id = 0; id < info.device_count; ++id) {
        info.devices[id].physical_device = id % info.physical_device_count;
        info.devices[id].virtual_index  = physical_share_count[info.devices[id].physical_device]++;
    }

    int64_t total_vram = 0;
    for (int id = 0; id < info.physical_device_count; ++id) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, id));
        total_vram += prop.totalGlobalMem;
    }
    GGML_LOG_INFO("%s: found %d " GGML_CUDA_NAME " devices (Total VRAM: %zu MiB):\n",
                  __func__, info.physical_device_count, (size_t)(total_vram / (1024 * 1024)));
    if (info.device_count != info.physical_device_count) {
        GGML_LOG_INFO("%s: emulating %d virtual device(s) on %d physical device(s) (GGML_CUDA_DEVICES)\n",
                      __func__, info.device_count, info.physical_device_count);
    }
    total_vram = 0;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#if defined(_WIN32)
    // NVML is installed by the driver; its NVSMI directory is not added to PATH on Windows.
    dl_handle_ptr library(LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32));
    if (!library) {
        const DWORD size = GetEnvironmentVariableW(L"ProgramW6432", nullptr, 0);
        if (size > 0) {
            std::wstring path(size, L'\0');
            const DWORD length = GetEnvironmentVariableW(L"ProgramW6432", &path[0], size);
            if (length > 0 && length < size) {
                path.resize(length);
                path += L"\\NVIDIA Corporation\\NVSMI\\nvml.dll";
                if (fs::path(path).is_absolute()) {
                    library.reset(LoadLibraryExW(path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS));
                }
            }
        }
    }
#else
    dl_handle_ptr library(dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL));
#endif // defined(_WIN32)
    const auto get_symbol = [&](const char * name) {
#if defined(_WIN32)
        return library ? GetProcAddress(library.get(), name) : nullptr;
#else
        return library ? dlsym(library.get(), name) : nullptr;
#endif // defined(_WIN32)
    };
    const auto init = reinterpret_cast<decltype(&nvmlInit_v2)>(get_symbol("nvmlInit_v2"));
    const auto shutdown = reinterpret_cast<decltype(&nvmlShutdown)>(get_symbol("nvmlShutdown"));
    const auto get_device = reinterpret_cast<decltype(&nvmlDeviceGetHandleByPciBusId_v2)>(get_symbol("nvmlDeviceGetHandleByPciBusId_v2"));
    const auto get_brand = reinterpret_cast<decltype(&nvmlDeviceGetBrand)>(get_symbol("nvmlDeviceGetBrand"));
    const bool nvml_initialized = init && shutdown && get_device && get_brand && init() == NVML_SUCCESS;

    const auto should_use_fp32_acc = [&](const cudaDeviceProp & prop, const int cc) {
        if (cc == GGML_CUDA_CC_GB10) {
            return true;
        }
        if (!fast_bf16_hardware_available(cc) || !nvml_initialized) {
            return false;
        }

        // CUDA and NVML device indices can differ, e.g. with CUDA_VISIBLE_DEVICES.
        char pci_bus_id[32];
        snprintf(pci_bus_id, sizeof(pci_bus_id), "%04x:%02x:%02x.0",
                 (unsigned int) prop.pciDomainID, (unsigned int) prop.pciBusID, (unsigned int) prop.pciDeviceID);
        nvmlDevice_t device = nullptr;
        nvmlBrandType_t brand = NVML_BRAND_UNKNOWN;
        bool prefer_fp32_acc = false;
        if (get_device(pci_bus_id, &device) == NVML_SUCCESS && get_brand(device, &brand) == NVML_SUCCESS) {
            prefer_fp32_acc = brand == NVML_BRAND_QUADRO ||
                              brand == NVML_BRAND_QUADRO_RTX ||
                              brand == NVML_BRAND_NVIDIA_RTX;
        }
        return prefer_fp32_acc;
    };
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

    std::vector<std::pair<int, std::string>> turing_devices_without_mma;
    for (int id = 0; id < info.device_count; ++id) {
        const int physical_id = info.devices[id].physical_device;

        int device_vmm = 0;

#if defined(GGML_USE_VMM)
        CUdevice device;
        CU_CHECK(cuDeviceGet(&device, physical_id));
        CU_CHECK(cuDeviceGetAttribute(&device_vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device));

        if (device_vmm) {
            CUmemAllocationProp alloc_prop = {};
            alloc_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            alloc_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            alloc_prop.location.id = physical_id;
            CU_CHECK(cuMemGetAllocationGranularity(&info.devices[id].vmm_granularity, &alloc_prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
        }
#endif // defined(GGML_USE_VMM)
        info.devices[id].vmm = !!device_vmm;

        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, physical_id));

        // a virtual device owns only a share of its physical GPU's memory; report that share so the
        // logged per-device VRAM sums to the physical total above.
        GGML_ASSERT(physical_share_count[physical_id] > 0);
        info.devices[id].physical_share_count = physical_share_count[physical_id];
        const size_t device_vram = prop.totalGlobalMem / info.devices[id].physical_share_count;
        const size_t device_vram_mib = device_vram / (1024 * 1024);

        info.default_tensor_split[id] = total_vram;
        total_vram += device_vram;
        info.devices[id].integrated = false; // Temporarily disabled due to issues with corrupted output (e.g. #15034)
        info.devices[id].type       = prop.integrated ? GGML_BACKEND_DEVICE_TYPE_IGPU : GGML_BACKEND_DEVICE_TYPE_GPU;
        info.devices[id].nsm        = prop.multiProcessorCount;
        info.devices[id].smpb       = prop.sharedMemPerBlock;
        info.devices[id].warp_size  = prop.warpSize;

        int supports_coop_launch = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&supports_coop_launch, cudaDevAttrCooperativeLaunch, physical_id));
        info.devices[id].supports_cooperative_launch = !!supports_coop_launch;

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
        GGML_LOG_INFO("  Device %d: %s, %s (0x%x), VMM: %s, Wave Size: %d, VRAM: %zu MiB\n",
                      id, prop.name, prop.gcnArchName, info.devices[id].cc & 0xffff,
                      device_vmm ? "yes" : "no", prop.warpSize,
                      device_vram_mib);
#elif defined(GGML_USE_MUSA)
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = GGML_CUDA_CC_OFFSET_MTHREADS + prop.major * 0x100;
        info.devices[id].cc += prop.minor * 0x10;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
#else
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = 100*prop.major + 10*prop.minor;
        if (info.devices[id].virtual_index == 0) {
            info.devices[id].prefer_fp32_acc = should_use_fp32_acc(prop, info.devices[id].cc);
        } else {
            info.devices[id].prefer_fp32_acc = info.devices[physical_id].prefer_fp32_acc;
        }
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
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
            CUDA_CHECK(cudaSetDevice(physical_id));
            CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
        }

#endif  // defined(GGML_USE_HIP)
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (nvml_initialized) {
        (void) shutdown();
    }
    library.reset();
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

    if (ggml_cuda_highest_compiled_arch(GGML_CUDA_CC_TURING) >= GGML_CUDA_CC_TURING && !turing_devices_without_mma.empty()) {
        GGML_LOG_INFO("The following devices will have suboptimal performance due to a lack of tensor cores:\n");
        for (size_t device_pos = 0; device_pos < turing_devices_without_mma.size(); device_pos++) {
            GGML_LOG_INFO(
                "  Device %d: %s\n", turing_devices_without_mma[device_pos].first, turing_devices_without_mma[device_pos].second.c_str());
        }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 13000
        // CUDA 13 dropped compute_61, so the Pascal code can only be compiled with an older toolkit
        GGML_LOG_INFO(
            "Consider compiling with CUDA 12, -DCMAKE_CUDA_ARCHITECTURES=\"61-virtual;80-virtual\" and -DGGML_CUDA_FORCE_MMQ=ON to force the use of the Pascal code for Turing (CUDA 13 cannot compile for compute_61).\n");
#else
        GGML_LOG_INFO(
            "Consider compiling with -DCMAKE_CUDA_ARCHITECTURES=\"61-virtual;80-virtual\" and -DGGML_CUDA_FORCE_MMQ=ON to force the use of the Pascal code for Turing.\n");
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 13000
    }

    for (int id = 0; id < info.device_count; ++id) {
        info.default_tensor_split[id] /= total_vram;
    }

    // configure logging to stdout
    // CUBLAS_CHECK(cublasLoggerConfigure(1, 1, 0, nullptr));

    if (ggml_cuda_p2p_enabled()) {
        for (int id = 0; id < info.physical_device_count; ++id) {
            CUDA_CHECK(cudaSetDevice(id));
            for (int id_other = 0; id_other < info.physical_device_count; ++id_other) {
                if (id == id_other) {
                    continue;
                }
                int can_access_peer;
                CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id, id_other));
                if (can_access_peer) {
                    CUDA_CHECK(cudaDeviceEnablePeerAccess(id_other, 0));
                }
            }
        }
    }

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

    ggml_backend_cuda_context & ctx;
    int device;
    struct ggml_cuda_buffer {
        void * ptr = nullptr;
        size_t size = 0;
    };

    ggml_cuda_buffer buffer_pool[MAX_BUFFERS] = {};
    size_t pool_size = 0;

    ggml_cuda_pool_leg(ggml_backend_cuda_context & ctx, int device) :
        ctx(ctx),
        device(device) {
    }

    ~ggml_cuda_pool_leg() {
        clear_pool();
        GGML_ASSERT(pool_size == 0);
    }

    void clear_pool() {
        ggml_cuda_set_device(device);
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer & b = buffer_pool[i];
            if (b.ptr != nullptr) {
                CUDA_CHECK(cudaFree(b.ptr));
                pool_size -= b.size;
                b.ptr  = nullptr;
                b.size = 0;
            }
        }
    }

    // captured CUDA graphs can still use freed buffers, so they must be captured again
    void invalidate_cuda_graphs() {
#ifdef USE_CUDA_GRAPH
        int n_captured = 0;
        for (const auto & [key, graph] : ctx.cuda_graphs) {
            n_captured += graph->instances.size();
        }
        if (n_captured > 0) {
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: memory freed, %d captured CUDA graphs must be captured again\n", device, n_captured);
        }
        ctx.cuda_graphs.clear();
#endif // USE_CUDA_GRAPH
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
        cudaError_t err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
        if (err == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            const size_t cached_bytes = pool_size;
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: alloc of %.2f MiB failed, flushing %.2f MiB of cached buffers and retrying\n",
                           device, look_ahead_size/1024.0/1024.0, cached_bytes/1024.0/1024.0);
            CUDA_CHECK(cudaDeviceSynchronize());
            clear_pool();
            invalidate_cuda_graphs();
            err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
            if (err == cudaSuccess) {
                GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: retry succeeded\n", device);
            }
        }
        CUDA_CHECK(err);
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
        invalidate_cuda_graphs();
    }
};

// pool with virtual memory
#if defined(GGML_USE_VMM)
struct ggml_cuda_pool_vmm : public ggml_cuda_pool {
    static const size_t CUDA_POOL_VMM_MAX_SIZE = 1ull << 35; // 32 GB

    int device;
    int physical_device;
    CUdeviceptr pool_addr = 0;
    size_t pool_used = 0;
    size_t pool_size = 0;
    size_t max_size = CUDA_POOL_VMM_MAX_SIZE;
    size_t granularity;
#if defined(GGML_USE_HIP)
    std::vector<std::pair<CUdeviceptr, size_t>> mappings;
#endif

    explicit ggml_cuda_pool_vmm(int device) :
        device(device),
        physical_device(ggml_cuda_get_physical_device(device)),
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
            CU_CHECK(cuMemAddressFree(pool_addr, max_size));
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

            // reserve virtual address space (if not already reserved)
            if (pool_addr == 0) {
                CUresult err = cuMemAddressReserve(&pool_addr, max_size, 0, 0, 0);
                while (err == CUDA_ERROR_OUT_OF_MEMORY && (max_size >> 1) >= reserve_size && (max_size >> 1) >= granularity) {
                    max_size >>= 1;
                    err = cuMemAddressReserve(&pool_addr, max_size, 0, 0, 0);
                }
                CU_CHECK(err);
                if (max_size < CUDA_POOL_VMM_MAX_SIZE) {
                    GGML_LOG_WARN(GGML_CUDA_NAME " pool[%d]: reserved %.2f GiB of virtual memory instead of %.2f GiB\n",
                                  device, max_size / (1024.0 * 1024.0 * 1024.0), CUDA_POOL_VMM_MAX_SIZE / (1024.0 * 1024.0 * 1024.0));
                }
            }

            GGML_ASSERT(pool_size + reserve_size <= max_size);

            // allocate more physical memory
            CUmemAllocationProp prop = {};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = physical_device;
            CUmemGenericAllocationHandle handle;
            CU_CHECK(cuMemCreate(&handle, reserve_size, &prop, 0));

            // map at the end of the pool
            CUdeviceptr start_ptr = (CUdeviceptr)((char *)(pool_addr) + pool_size);
            CU_CHECK(cuMemMap(start_ptr, reserve_size, 0, handle, 0));
#if defined(GGML_USE_HIP)
            mappings.push_back({start_ptr, reserve_size});
#endif

            // the memory allocation handle is no longer needed after mapping
            CU_CHECK(cuMemRelease(handle));

            // VMM Bug fix for P2P access if GGML_CUDA_P2P is set, or if NCCL build
            bool use_peer_access = ggml_cuda_p2p_enabled();
#if defined(GGML_USE_NCCL)
            use_peer_access = true;
#endif // defined(GGML_USE_NCCL)

            if (use_peer_access) {
                // NCCL implicitly enables peer access (cudaDeviceEnablePeerAccess), and
                // GGML_CUDA_P2P enables it explicitly. Unlike cudaMalloc buffers, VMM
                // allocations do not become peer-accessible from that alone, so access
                // must be granted explicitly here. With virtual devices, grant access
                // on the backing *physical* devices (deduplicated, since several
                // virtual devices can map to the same physical GPU).
                std::vector<CUmemAccessDesc> access_descs;
                bool physical_seen[GGML_CUDA_MAX_DEVICES] = {};
                const int device_count = ggml_cuda_info().device_count;
                for (int id = 0; id < device_count; ++id) {
                    const int id_physical = ggml_cuda_get_physical_device(id);
                    if (id_physical != physical_device) {
                        int can_access_peer = 0;
                        CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id_physical, physical_device));
                        if (!can_access_peer) {
                            continue;
                        }
                    }
                    if (physical_seen[id_physical]) {
                        continue;
                    }
                    physical_seen[id_physical] = true;
                    CUmemAccessDesc access = {};
                    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                    access.location.id = id_physical;
                    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                    access_descs.push_back(access);
                }
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, access_descs.data(), access_descs.size()));
            } else {
                // set access for non P2P
                CUmemAccessDesc access = {};
                access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                access.location.id = physical_device;
                access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, &access, 1));
            }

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

// Debug pool for NVIDIA compute-sanitizer, e.g.
// `GGML_CUDA_POOL_DEBUG=1 compute-sanitizer --tool memcheck ./build/bin/test-backend-ops -b CUDA0`
// Allocations are exact-size and freed on release,
// allowing memcheck to catch out-of-bounds and use-after-free.
struct ggml_cuda_pool_debug : public ggml_cuda_pool {
    int device;
    size_t pool_size = 0;       // leak check (error if not zero at destruction)

    explicit ggml_cuda_pool_debug(int device) :
        device(device) {
    }

    ~ggml_cuda_pool_debug() {
        GGML_ASSERT(pool_size == 0);
    }

    void * alloc(size_t size, size_t * actual_size) override {
        void * ptr;
        CUDA_CHECK(ggml_cuda_device_malloc(&ptr, size, device));
        *actual_size = size;
        pool_size += size;
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
    }
};

std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(ggml_backend_cuda_context & ctx,
                                                                               int                         device,
                                                                               [[maybe_unused]] int        stream_no) {
    if (ggml_cuda_pool_debug_enabled()) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_debug(device));
    }
#if defined(GGML_USE_VMM)
    if (ggml_cuda_info().devices[device].vmm) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_vmm(device));
    }
#endif // defined(GGML_USE_VMM)
    return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_leg(ctx, device));
}

ggml_backend_cuda_context::ggml_backend_cuda_context(int device) :
    device(device),
    name(GGML_CUDA_NAME + std::to_string(device)),
    concurrent_stream_context(std::make_unique<ggml_cuda_stream_context>()),
    internal_async(std::make_unique<ggml_cuda_internal_async>()) {
}

#ifdef USE_CUDA_GRAPH
static size_t ggml_cuda_graph_cache_limit() {
    static const size_t limit = []() -> size_t {
        if (getenv("GGML_CUDA_DISABLE_GRAPHS") != nullptr) {
            return 0;
        }
        const char * env = getenv("LLAMA_CUDA_GRAPH_CACHE_SLOTS");
        if (env == nullptr || env[0] == '\0') {
            env = getenv("GGML_CUDA_GRAPH_CACHE_SIZE");
        }
        if (env == nullptr || env[0] == '\0') {
            return LLAMA_CUDA_GRAPH_CACHE_DEFAULT_SLOTS;
        }
        char * end = nullptr;
        const long v = std::strtol(env, &end, 10);
        if (end == env || *end != '\0') {
            return LLAMA_CUDA_GRAPH_CACHE_DEFAULT_SLOTS;
        }
        return v <= 0 ? 0 : static_cast<size_t>(v);
    }();
    return limit;
}

ggml_cuda_graph * ggml_backend_cuda_context::cuda_graph(const ggml_cuda_graph_key & key, int64_t time_now) {
    const size_t max_graphs = ggml_cuda_graph_cache_limit();

    // Ensure strictly monotonic LRU timestamps even when multiple lookups happen within the same microsecond.
    const int64_t lru_ts = time_now > last_graph_use_time ? time_now : last_graph_use_time + 1;

    if (max_graphs == 0) {
        // Legacy unbounded-by-slot mode: give cached graphs 10s after an idle period, sweep every 5s.
        if (!cuda_graphs.empty() && time_now - last_graph_use_time >= 10'000'000) {
            next_graph_eviction_time = time_now + 10'000'000;
        }
        if (time_now >= next_graph_eviction_time) {
            next_graph_eviction_time = time_now + 5'000'000;
            for (auto it = cuda_graphs.begin(); it != cuda_graphs.end(); ) {
                if (it->first != key && time_now - it->second->last_used_time >= 10'000'000) {
                    ggml_cuda_set_device(device);
                    it = cuda_graphs.erase(it);
                } else {
                    ++it;
                }
            }
        }
    }
    last_graph_use_time = lru_ts;

    auto it = cuda_graphs.find(key);
    if (it == cuda_graphs.end()) {
        if (max_graphs > 0 && cuda_graphs.size() >= max_graphs) {
            auto victim = cuda_graphs.begin();
            for (auto cur = cuda_graphs.begin(); cur != cuda_graphs.end(); ++cur) {
                if (cur->second->last_used_time < victim->second->last_used_time) {
                    victim = cur;
                }
            }
            ggml_cuda_set_device(device);
            cuda_graphs.erase(victim);
        }
        it = cuda_graphs.emplace(key, std::make_unique<ggml_cuda_graph>()).first;
    }
    it->second->last_used_time = lru_ts;
    return it->second.get();
}

bool ggml_backend_cuda_context::any_cuda_graph_enabled() const {
    for (const auto & [key, graph] : cuda_graphs) {
        if (graph && graph->is_enabled()) {
            return true;
        }
    }
    return false;
}

bool ggml_backend_cuda_context::any_cuda_graph_has_instance() const {
    for (const auto & [key, graph] : cuda_graphs) {
        if (graph && !graph->instances.empty()) {
            return true;
        }
    }
    return false;
}
#endif // USE_CUDA_GRAPH

#if defined(GGML_CUDA_USE_PDL)
bool ggml_cuda_kernel_can_use_pdl(const void * kernel) {
    static const bool env_pdl_enabled = []() {
        const char * env = getenv("GGML_CUDA_PDL");
        return env == nullptr || std::atoi(env) != 0;
    }();
    if (!env_pdl_enabled) {
        return false;
    }

    const int device = ggml_cuda_get_device();

    struct cache_key {
        int          device;
        const void * kernel;

        bool operator==(const cache_key & other) const { return device == other.device && kernel == other.kernel; }
    };

    struct cache_key_hash {
        // MurmurHash3 mixing function for better hash distribution (vs. just std::hash which in some implementations simply returns the identity)
        static size_t hash_mix(size_t x) {
            std::uint64_t       y = x;
            const std::uint64_t m = 0xe9846af9b1a615d;

            y ^= y >> 32;
            y *= m;
            y ^= y >> 32;
            y *= m;
            y ^= y >> 28;

            return static_cast<size_t>(y);
        }

        size_t operator()(const cache_key & key) const {
            // Use a nonzero seed to avoid mapping all-zero keys to zero
            size_t h = 42;
            h        = hash_mix(h + key.device);
            h        = hash_mix(h + reinterpret_cast<size_t>(key.kernel));
            return h;
        }
    };

    static std::mutex                                          cache_mutex;
    static std::unordered_map<cache_key, bool, cache_key_hash> cache;

    const cache_key             key = { device, kernel };
    std::lock_guard<std::mutex> lock(cache_mutex);
    const auto                  it = cache.find(key);
    if (it != cache.end()) {
        return it->second;
    }

    cudaFuncAttributes attr = {};
    CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel));

    // PDL device-side primitives are emitted only for PTX versions >= 90.
    // We have to guard on a loaded kernel's PTX version so a kernel forward-JIT'ed
    // from pre-Hopper PTX to a Hopper-or-newer GPU does not opt into PDL.
    const bool can_use_pdl = attr.ptxVersion >= 90;
    cache.emplace(key, can_use_pdl);
    return can_use_pdl;
}
#endif // defined(GGML_CUDA_USE_PDL)

// creating or destroying a cuBLAS/BLASLt handle while a graph is being captured in a different thread can result in a CUDA/HIP error
// this lock is used to ensure that no handle is created or destroyed while a graph is being captured

static std::mutex ggml_cuda_lock;
static std::condition_variable ggml_cuda_lock_cv;
static std::atomic<int> ggml_cuda_lock_counter;

ggml_cuda_no_capture_guard::ggml_cuda_no_capture_guard(bool enable) {
    if (enable) {
        std::unique_lock<std::mutex> lock(ggml_cuda_lock);
        ggml_cuda_lock_cv.wait(lock, []{ return ggml_cuda_lock_counter.load(std::memory_order_relaxed) == 0; });
        lock.release();
        locked = true;
    }
}

ggml_cuda_no_capture_guard::~ggml_cuda_no_capture_guard() {
    if (locked) {
        ggml_cuda_lock.unlock();
    }
}

ggml_backend_cuda_context::~ggml_backend_cuda_context() {
    std::unique_lock<std::mutex> lock(ggml_cuda_lock);
    ggml_cuda_lock_cv.wait(lock, []{ return ggml_cuda_lock_counter.load(std::memory_order_relaxed) == 0; });

#ifdef USE_CUDA_GRAPH
    if (!cuda_graphs.empty()) {
        ggml_cuda_set_device(device);
        cuda_graphs.clear();
    }
#endif // USE_CUDA_GRAPH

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
            if (cublas_handles[i][j] != nullptr) {
                CUBLAS_CHECK(cublasDestroy(cublas_handles[i][j]));
            }
            if (cublas_workspaces[i][j] != nullptr) {
                CUDA_CHECK(cudaFree(cublas_workspaces[i][j]));
            }
        }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
        if (cublaslt_handles[i] != nullptr) {
            CUBLAS_CHECK(cublasLtDestroy(cublaslt_handles[i]));
        }
#endif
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

#ifdef GGML_USE_HIP
    // hipMemcpyAsync() from pageable memory keeps the source range mapped for DMA.
    // For mmap() models this can exceed the resident memory limit and hang (ggml-org/llama.cpp#19482).
    // Stage large uploads through a 2x1 MiB pinned buffer on two streams.
    // Stream ordering synchronizes each host memcpy with its H2D DMA.

    static constexpr size_t staged_memcpy_min_bytes  = 128 * 1024 * 1024;
    static constexpr size_t staged_memcpy_chunk_size =   1 * 1024 * 1024;

    struct upload_chunk {
        void       * dst;
        const void * src;
        size_t       n;
    };

    static void upload_memcpy(void * user_data) {
        auto * c = (upload_chunk *) user_data;
        memcpy(c->dst, c->src, c->n);
    }

    std::mutex   staged_mutex;
    cudaStream_t staged_stream   = nullptr;
    char *       staged_host_buf = nullptr;

    bool memcpy_host_to_device_staged(
            char * dst, size_t stride_dst,
            const char * src, size_t stride_src,
            size_t row_size, size_t n_rows, cudaStream_t stream) {
        if (row_size == 0 || n_rows == 0) {
            return true;
        }

        std::lock_guard<std::mutex> lock(staged_mutex);

        if (staged_host_buf == nullptr) {
            staged_host_buf = (char *) ggml_cuda_host_malloc(2 * staged_memcpy_chunk_size);
            if (staged_host_buf == nullptr) {
                return false;
            }
        }

        if (staged_stream == nullptr) {
            if (cudaStreamCreateWithFlags(&staged_stream, cudaStreamNonBlocking) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
        }

        const size_t chunk_size     = std::min(row_size, staged_memcpy_chunk_size);
        const size_t chunks_per_row = (row_size + chunk_size - 1) / chunk_size;
        std::vector<upload_chunk> chunks;
        chunks.reserve(n_rows * chunks_per_row);

        cudaStream_t strm[2] = { stream, staged_stream };

        for (size_t r = 0; r < n_rows; r++) {
            for (size_t c = 0; c < chunks_per_row; c++) {
                const size_t nbytes = std::min(chunk_size, row_size - c*chunk_size);
                const int s = (r*chunks_per_row + c) % 2;
                char *    h = staged_host_buf + s*chunk_size;

                chunks.push_back({ h, src + r*stride_src + c*chunk_size, nbytes });
                CUDA_CHECK(cudaLaunchHostFunc(strm[s], upload_memcpy, &chunks.back()));
                CUDA_CHECK(cudaMemcpyAsync(dst + r*stride_dst + c*chunk_size, h, nbytes, cudaMemcpyHostToDevice, strm[s]));
            }
        }

        CUDA_CHECK(cudaStreamSynchronize(strm[0]));
        CUDA_CHECK(cudaStreamSynchronize(strm[1]));

        return true;
    }
#endif // GGML_USE_HIP

    ggml_backend_cuda_buffer_context(int device, void * dev_ptr) :
        device(device), dev_ptr(dev_ptr),
        name(GGML_CUDA_NAME + std::to_string(device)) {
    }

    ~ggml_backend_cuda_buffer_context() {
#ifdef GGML_USE_HIP
        if (staged_host_buf != nullptr) {
            CUDA_CHECK(cudaFreeHost(staged_host_buf));
        }
        if (staged_stream != nullptr) {
            CUDA_CHECK(cudaStreamDestroy(staged_stream));
        }
#endif // GGML_USE_HIP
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
            CUDA_CHECK(cudaMemsetAsync((char *)tensor->data + original_size, 0, padded_size - original_size, cudaStreamPerThread));
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        }
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemsetAsync((char *) tensor->data + offset, value, size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
#ifdef GGML_USE_HIP
    if (size >= ggml_backend_cuda_buffer_context::staged_memcpy_min_bytes &&
            ctx->memcpy_host_to_device_staged(
                (char *) tensor->data + offset, size,
                (const char *) data, size, size, 1, cudaStreamPerThread)) {
        return;
    }
#endif // GGML_USE_HIP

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

    // Use cudaMemcpyDefault to auto-detect direction - handles pinned host (CUDA_Host),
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
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDefault, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor_2d(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
#ifdef GGML_USE_HIP
    if (size*n_copies >= ggml_backend_cuda_buffer_context::staged_memcpy_min_bytes &&
            ctx->memcpy_host_to_device_staged(
                (char *) tensor->data + offset, stride_tensor,
                (const char *) data, stride_data, size, n_copies, cudaStreamPerThread)) {
        return;
    }
#endif // GGML_USE_HIP
    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor_2d(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDefault, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor_n(ggml_backend_buffer_t buffer, struct ggml_tensor * const * tensors, const void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);

    if (!ggml_cuda_pinned_memory_disabled() &&
            ggml_cuda_set_tensor_n(ctx->device, tensors, data, offsets, sizes, n_tensors)) {
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        CUDA_CHECK(cudaMemcpyAsync(
            (char *) tensors[i]->data + offsets[i],
            data[i],
            sizes[i],
            cudaMemcpyDefault,
            cudaStreamPerThread));
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor_n(ggml_backend_buffer_t buffer, const struct ggml_tensor * const * tensors, void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);

    if (!ggml_cuda_pinned_memory_disabled() &&
            ggml_cuda_get_tensor_n(ctx->device, tensors, data, offsets, sizes, n_tensors)) {
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        CUDA_CHECK(cudaMemcpyAsync(
            data[i],
            (const char *) tensors[i]->data + offsets[i],
            sizes[i],
            cudaMemcpyDefault,
            cudaStreamPerThread));
    }
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static bool ggml_backend_cuda_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (ggml_backend_buffer_is_cuda(src->buffer)) {
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src->buffer->context;
        ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)dst->buffer->context;
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(src), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(src), cudaStreamPerThread));
#endif
        }
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static bool ggml_backend_cuda_buffer_cpy_tensor_n(ggml_backend_buffer_t buffer, const struct ggml_tensor * const * srcs, struct ggml_tensor * const * dsts, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        if (!ggml_backend_buffer_is_cuda(src_buf)) {
            return false;
        }
    }

#ifdef GGML_CUDA_NO_PEER_COPY
    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src_buf->context;
        ggml_backend_cuda_buffer_context * dst_ctx_i = (ggml_backend_cuda_buffer_context *)dst_buf->context;
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx_i->device);
        if (src_physical != dst_physical) {
            return false;
        }
    }
#endif

    ggml_cuda_set_device(dst_ctx->device);

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src_buf->context;
        ggml_backend_cuda_buffer_context * dst_ctx_i = (ggml_backend_cuda_buffer_context *)dst_buf->context;
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx_i->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dsts[i]->data, srcs[i]->data, ggml_nbytes(srcs[i]), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            GGML_ABORT("peer copy not supported");
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dsts[i]->data, dst_physical, srcs[i]->data, src_physical, ggml_nbytes(srcs[i]), cudaStreamPerThread));
#endif
        }
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    return true;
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
    /* .set_tensor_2d   = */ ggml_backend_cuda_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_cuda_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_cuda_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cuda_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ ggml_backend_cuda_buffer_set_tensor_n,
    /* .get_tensor_n    = */ ggml_backend_cuda_buffer_get_tensor_n,
    /* .cpy_tensor_n    = */ ggml_backend_cuda_buffer_cpy_tensor_n,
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
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *) buft->context;

    size_t size = tensor->op == GGML_OP_FLASH_ATTN_EXT
        ? ggml_cuda_flash_attn_ext_get_alloc_size(buft_ctx->device, tensor)
        : ggml_nbytes(tensor);
    int64_t ne0 = tensor->ne[0];

    // [TAG_ALLOC_SIZE_EXPAND]
    if (ggml_is_quantized(tensor->type)) {
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            GGML_ASSERT(tensor->nb[0] == ggml_element_size(tensor));
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
    }

    return size;
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_cuda_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_cuda_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ ggml_backend_cuda_buffer_type_get_alignment,
    /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
    /* .get_alloc_size      = */ ggml_backend_cuda_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ NULL,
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

// cuda split buffer (multi-GPU -sm row tensor parallelism, including GGML_TYPE_PQ4_2)

static int64_t ggml_cuda_split_row_rounding(const ggml_tensor * tensor) {
    // Align row splits to 128 rows for PQ4_2 (QK_PQ4_2 = 128) and Blackwell MMQ tiles,
    // falling back to 64 rows on compact matrices.
    const int64_t nrows = ggml_nrows(tensor);
    return (nrows >= 256) ? 128 : 64;
}

static void ggml_cuda_get_row_split(
        int64_t * row_low,
        int64_t * row_high,
        const ggml_tensor * tensor,
        const std::array<float, GGML_CUDA_MAX_DEVICES> & tensor_split,
        int id) {
    const int64_t nrows    = ggml_nrows(tensor);
    const int64_t rounding = ggml_cuda_split_row_rounding(tensor);
    const int     n_dev    = ggml_backend_cuda_get_device_count();

    *row_low = (id == 0) ? 0 : static_cast<int64_t>(nrows * tensor_split[id]);
    *row_low -= *row_low % rounding;
    if (*row_low > nrows) {
        *row_low = nrows;
    }

    if (id == n_dev - 1) {
        *row_high = nrows;
    } else {
        *row_high = static_cast<int64_t>(nrows * tensor_split[id + 1]);
        *row_high -= *row_high % rounding;
        if (*row_high > nrows) {
            *row_high = nrows;
        }
    }
    if (*row_high < *row_low) {
        *row_high = *row_low;
    }
}

static size_t ggml_cuda_nbytes_split(const struct ggml_tensor * tensor, int64_t nrows_split) {
    static_assert(GGML_MAX_DIMS == 4, "GGML_MAX_DIMS is not 4 - update this function");
    return static_cast<size_t>(nrows_split) * ggml_row_size(tensor->type, tensor->ne[0]);
}

static size_t ggml_cuda_split_row_padding_bytes(const struct ggml_tensor * tensor) {
    const int64_t ne0 = tensor->ne[0];
    if (!ggml_is_quantized(tensor->type) || (ne0 % MATRIX_ROW_PADDING) == 0) {
        return 0;
    }
    // MATRIX_ROW_PADDING (512) is an exact multiple of QK_PQ4_2 (128) and all ggml quant block sizes.
    const int64_t pad_elems = MATRIX_ROW_PADDING - (ne0 % MATRIX_ROW_PADDING);
    const int64_t blck      = ggml_blck_size(tensor->type);
    const int64_t aligned   = ((pad_elems + blck - 1) / blck) * blck;
    return ggml_row_size(tensor->type, aligned);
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
                if (extra->data_device[id] != nullptr || extra->events[id][0] != nullptr) {
                    ggml_cuda_set_device(id);
                }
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
    ggml_backend_cuda_split_buffer_context * ctx = (ggml_backend_cuda_split_buffer_context *) buffer->context;
    delete ctx;
}

static void * ggml_backend_cuda_split_buffer_get_base(ggml_backend_buffer_t buffer) {
    // Device pointers are stored in tensor->extra; this dummy non-null base is never dereferenced.
    GGML_UNUSED(buffer);
    return (void *) 0x1000;
}

static enum ggml_status ggml_backend_cuda_split_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    GGML_ASSERT(tensor->view_src == nullptr);
    GGML_ASSERT(ggml_is_contiguous(tensor) && "split buffers only supported for contiguous tensors");

    ggml_backend_cuda_split_buffer_context * ctx = (ggml_backend_cuda_split_buffer_context *) buffer->context;
    ggml_backend_cuda_split_buffer_type_context * buft_ctx = (ggml_backend_cuda_split_buffer_type_context *) buffer->buft->context;

    const size_t pad_bytes = ggml_cuda_split_row_padding_bytes(tensor);

    ggml_tensor_extra_gpu * extra = new ggml_tensor_extra_gpu{};
    ctx->tensor_extras.push_back(extra);

    const int n_dev = ggml_backend_cuda_get_device_count();
    for (int id = 0; id < n_dev; ++id) {
        int64_t row_low = 0, row_high = 0;
        ggml_cuda_get_row_split(&row_low, &row_high, tensor, buft_ctx->tensor_split, id);

        const int64_t nrows_split = row_high - row_low;
        if (nrows_split == 0) {
            continue;
        }

        const size_t original_size = ggml_cuda_nbytes_split(tensor, nrows_split);
        const size_t alloc_size    = original_size + pad_bytes;

        ggml_cuda_set_device(id);
        char * buf = nullptr;
        cudaError_t err = ggml_cuda_device_malloc((void **) &buf, alloc_size, id);
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            GGML_LOG_ERROR("%s: allocating %.2f MiB on device %d failed: %s\n",
                    __func__, alloc_size / 1024.0 / 1024.0, id, cudaGetErrorString(err));
            return GGML_STATUS_ALLOC_FAILED;
        }

        if (alloc_size > original_size) {
            CUDA_CHECK(cudaMemset(buf + original_size, 0, alloc_size - original_size));
        }

        extra->data_device[id] = buf;
        for (int64_t is = 0; is < GGML_CUDA_MAX_STREAMS; ++is) {
            CUDA_CHECK(cudaEventCreateWithFlags(&extra->events[id][is], cudaEventDisableTiming));
        }
    }

    // Ensure main_device has sync events even if it holds 0 rows (for src1-ready signaling)
    const int main_dev = buft_ctx->main_device;
    if (main_dev >= 0 && main_dev < n_dev && extra->events[main_dev][0] == nullptr) {
        ggml_cuda_set_device(main_dev);
        for (int64_t is = 0; is < GGML_CUDA_MAX_STREAMS; ++is) {
            CUDA_CHECK(cudaEventCreateWithFlags(&extra->events[main_dev][is], cudaEventDisableTiming));
        }
    }

    tensor->extra = extra;
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_split_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(ggml_is_contiguous(tensor) && "split buffers only supported for contiguous tensors");
    if (size == 0) {
        return;
    }

    ggml_backend_cuda_split_buffer_type_context * buft_ctx = (ggml_backend_cuda_split_buffer_type_context *) buffer->buft->context;
    const size_t nb1 = tensor->nb[1];
    ggml_tensor_extra_gpu * extra = (ggml_tensor_extra_gpu *) tensor->extra;

    const int n_dev = ggml_backend_cuda_get_device_count();
    for (int id = 0; id < n_dev; ++id) {
        int64_t row_low = 0, row_high = 0;
        ggml_cuda_get_row_split(&row_low, &row_high, tensor, buft_ctx->tensor_split, id);

        const int64_t nrows_split = row_high - row_low;
        if (nrows_split == 0) {
            continue;
        }

        const size_t dev_begin = static_cast<size_t>(row_low) * nb1;
        const size_t dev_size  = ggml_cuda_nbytes_split(tensor, nrows_split);
        const size_t dev_end   = dev_begin + dev_size;
        const size_t req_begin = offset;
        const size_t req_end   = offset + size;

        const size_t cp_begin  = std::max(dev_begin, req_begin);
        const size_t cp_end    = std::min(dev_end, req_end);
        if (cp_end <= cp_begin) {
            continue;
        }

        ggml_cuda_set_device(id);
        char * dst_dev       = static_cast<char *>(extra->data_device[id]) + (cp_begin - dev_begin);
        const char * src_hst = static_cast<const char *>(data) + (cp_begin - req_begin);
        CUDA_CHECK(cudaMemcpyAsync(dst_dev, src_hst, cp_end - cp_begin, cudaMemcpyHostToDevice, cudaStreamPerThread));
    }

    for (int id = 0; id < n_dev; ++id) {
        if (extra->data_device[id] != nullptr) {
            ggml_cuda_set_device(id);
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        }
    }
}

static void ggml_backend_cuda_split_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(ggml_is_contiguous(tensor) && "split buffers only supported for contiguous tensors");
    if (size == 0) {
        return;
    }

    ggml_backend_cuda_split_buffer_type_context * buft_ctx = (ggml_backend_cuda_split_buffer_type_context *) buffer->buft->context;
    const size_t nb1 = tensor->nb[1];
    ggml_tensor_extra_gpu * extra = (ggml_tensor_extra_gpu *) tensor->extra;

    const int n_dev = ggml_backend_cuda_get_device_count();
    for (int id = 0; id < n_dev; ++id) {
        int64_t row_low = 0, row_high = 0;
        ggml_cuda_get_row_split(&row_low, &row_high, tensor, buft_ctx->tensor_split, id);

        const int64_t nrows_split = row_high - row_low;
        if (nrows_split == 0) {
            continue;
        }

        const size_t dev_begin = static_cast<size_t>(row_low) * nb1;
        const size_t dev_size  = ggml_cuda_nbytes_split(tensor, nrows_split);
        const size_t dev_end   = dev_begin + dev_size;
        const size_t req_begin = offset;
        const size_t req_end   = offset + size;

        const size_t cp_begin  = std::max(dev_begin, req_begin);
        const size_t cp_end    = std::min(dev_end, req_end);
        if (cp_end <= cp_begin) {
            continue;
        }

        ggml_cuda_set_device(id);
        const char * src_dev = static_cast<const char *>(extra->data_device[id]) + (cp_begin - dev_begin);
        char * dst_hst       = static_cast<char *>(data) + (cp_begin - req_begin);
        CUDA_CHECK(cudaMemcpyAsync(dst_hst, src_dev, cp_end - cp_begin, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    }

    for (int id = 0; id < n_dev; ++id) {
        if (extra->data_device[id] != nullptr) {
            ggml_cuda_set_device(id);
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        }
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
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ NULL,
    /* .clear           = */ ggml_backend_cuda_split_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

static const char * ggml_backend_cuda_split_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_split_buffer_type_context * ctx = (ggml_backend_cuda_split_buffer_type_context *) buft->context;
    return ctx->name.c_str();
}

static bool ggml_backend_buft_is_cuda_split(ggml_backend_buffer_type_t buft) {
    return buft != nullptr && buft->iface.get_name == ggml_backend_cuda_split_buffer_type_get_name;
}

static ggml_backend_buffer_t ggml_backend_cuda_split_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_cuda_split_buffer_context * ctx = new ggml_backend_cuda_split_buffer_context();
    return ggml_backend_buffer_init(buft, ggml_backend_cuda_split_buffer_interface, ctx, size);
}

static size_t ggml_backend_cuda_split_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return 128;
}

static size_t ggml_backend_cuda_split_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    ggml_backend_cuda_split_buffer_type_context * ctx = (ggml_backend_cuda_split_buffer_type_context *) buft->context;
    GGML_ASSERT(ggml_is_contiguous(tensor) && "split buffers only supported for contiguous tensors");

    const size_t pad_bytes = ggml_cuda_split_row_padding_bytes(tensor);
    size_t total_size = 0;

    const int n_dev = ggml_backend_cuda_get_device_count();
    for (int id = 0; id < n_dev; ++id) {
        int64_t row_low = 0, row_high = 0;
        ggml_cuda_get_row_split(&row_low, &row_high, tensor, ctx->tensor_split, id);

        const int64_t nrows_split = row_high - row_low;
        if (nrows_split == 0) {
            continue;
        }
        total_size += ggml_cuda_nbytes_split(tensor, nrows_split) + pad_bytes;
    }

    return total_size;
}

static bool ggml_backend_cuda_split_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return false;
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_split_buffer_type_interface = {
    /* .get_name         = */ ggml_backend_cuda_split_buffer_type_get_name,
    /* .alloc_buffer     = */ ggml_backend_cuda_split_buffer_type_alloc_buffer,
    /* .alloc_buffer_n   = */ NULL,
    /* .get_alignment    = */ ggml_backend_cuda_split_buffer_type_get_alignment,
    /* .get_max_size     = */ NULL,
    /* .get_alloc_size   = */ ggml_backend_cuda_split_buffer_type_get_alloc_size,
    /* .get_alloc_size_n = */ NULL,
    /* .is_host          = */ ggml_backend_cuda_split_buffer_type_is_host,
};

static ggml_backend_buffer_type_t ggml_backend_cuda_split_buffer_type(int main_device, const float * tensor_split) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    const int n_dev = ggml_backend_cuda_get_device_count();
    if (main_device < 0 || main_device >= n_dev) {
        return nullptr;
    }

    std::array<float, GGML_CUDA_MAX_DEVICES> tensor_split_arr = {};
    if (tensor_split == nullptr) {
        tensor_split_arr = ggml_cuda_info().default_tensor_split;
    } else {
        float split_sum = 0.0f;
        for (int i = 0; i < n_dev; ++i) {
            tensor_split_arr[i] = split_sum;
            split_sum += tensor_split[i];
        }
        if (split_sum > 0.0f) {
            for (int i = 0; i < n_dev; ++i) {
                tensor_split_arr[i] /= split_sum;
            }
        } else {
            tensor_split_arr = ggml_cuda_info().default_tensor_split;
        }
    }

    struct split_buft_entry {
        int main_device;
        std::array<float, GGML_CUDA_MAX_DEVICES> split;
        std::unique_ptr<ggml_backend_buffer_type> buft;
    };
    static std::vector<split_buft_entry> buft_cache;

    for (const auto & e : buft_cache) {
        if (e.main_device == main_device && e.split == tensor_split_arr) {
            return e.buft.get();
        }
    }

    auto * ctx = new ggml_backend_cuda_split_buffer_type_context{
        main_device,
        tensor_split_arr,
        GGML_CUDA_NAME + std::to_string(main_device) + "_Split",
    };

    auto buft = std::make_unique<ggml_backend_buffer_type>(ggml_backend_buffer_type{
        /* .iface   = */ ggml_backend_cuda_split_buffer_type_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), main_device),
        /* .context = */ ctx,
    });
    ggml_backend_buffer_type_t ptr = buft.get();
    buft_cache.push_back({ main_device, tensor_split_arr, std::move(buft) });
    return ptr;
}

// Multi-GPU row-split matrix multiplication supporting all CUDA weight formats including GGML_TYPE_PQ4_2.
static void ggml_cuda_op_mul_mat_split(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src0->buffer && ggml_backend_buft_is_cuda_split(src0->buffer->buft));
    GGML_ASSERT(src0->ne[2] == 1 && src0->ne[3] == 1);
    GGML_ASSERT(ggml_is_contiguous(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const auto * buft_ctx = (const ggml_backend_cuda_split_buffer_type_context *) src0->buffer->buft->context;
    auto * extra          = (ggml_tensor_extra_gpu *) src0->extra;

    const int saved_device    = ctx.device;
    const int saved_stream_no = ctx.curr_stream_no;
    const int n_dev           = ggml_backend_cuda_get_device_count();

    int src1_dev = saved_device;
    if (src1->buffer && ggml_backend_buft_is_cuda(src1->buffer->buft)) {
        src1_dev = ((ggml_backend_cuda_buffer_context *) src1->buffer->context)->device;
    }
    int dst_dev = saved_device;
    if (dst->buffer && ggml_backend_buft_is_cuda(dst->buffer->buft)) {
        dst_dev = ((ggml_backend_cuda_buffer_context *) dst->buffer->context)->device;
    }

    const int src1_phys = ggml_cuda_get_physical_device(src1_dev);
    const int dst_phys  = ggml_cuda_get_physical_device(dst_dev);

    // Ensure src1 is contiguous before peer broadcasts; record event on src1_dev stream.
    ctx.invalidate_q8_1_cache();
    ggml_cuda_set_device(src1_dev);
    cudaStream_t src1_stream = ctx.stream(src1_dev, saved_stream_no);

    ggml_cuda_pool_alloc<char> src1_contig_alloc;
    ggml_tensor src1_contig = *src1;
    const size_t src1_nbytes = ggml_nbytes(src1);
    if (!ggml_is_contiguous(src1)) {
        src1_contig.data = src1_contig_alloc.alloc(ctx.pool(src1_dev), src1_nbytes);
        src1_contig.nb[0] = ggml_type_size(src1->type);
        src1_contig.nb[1] = src1_contig.nb[0] * (src1->ne[0] / ggml_blck_size(src1->type));
        src1_contig.nb[2] = src1_contig.nb[1] * src1->ne[1];
        src1_contig.nb[3] = src1_contig.nb[2] * src1->ne[2];
        const int prev_dev = ctx.device;
        ctx.device = src1_dev;
        ggml_cuda_cpy(ctx, src1, &src1_contig);
        ctx.device = prev_dev;
    }

    cudaEvent_t src1_ready_ev = extra->events[src1_dev][0];
    if (src1_ready_ev == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&extra->events[src1_dev][0], cudaEventDisableTiming));
        src1_ready_ev = extra->events[src1_dev][0];
    }
    CUDA_CHECK(cudaEventRecord(src1_ready_ev, src1_stream));

    const int64_t ne01        = src0->ne[1];
    const int64_t n_cols      = dst->ne[1] * dst->ne[2] * dst->ne[3];
    const size_t  dst_elem_sz = ggml_type_size(dst->type);

    struct split_dev_tmp {
        ggml_cuda_pool_alloc<char> src1_buf;
        ggml_cuda_pool_alloc<char> dst_buf;
        ggml_cuda_pool_alloc<char> dst_stage_buf;
        int64_t                    row_low     = 0;
        int64_t                    nrows_split = 0;
        bool                       used        = false;
        bool                       needs_2d_scatter = false;
    };
    split_dev_tmp dev_tmp[GGML_CUDA_MAX_DEVICES];

    for (int id = 0; id < n_dev; ++id) {
        int64_t row_low = 0, row_high = 0;
        ggml_cuda_get_row_split(&row_low, &row_high, src0, buft_ctx->tensor_split, id);
        const int64_t nrows_split = row_high - row_low;
        if (nrows_split == 0) {
            continue;
        }

        dev_tmp[id].used        = true;
        dev_tmp[id].row_low     = row_low;
        dev_tmp[id].nrows_split = nrows_split;
        ggml_cuda_set_device(id);
        ctx.device         = id;
        ctx.curr_stream_no = 0;
        cudaStream_t stream_id = ctx.stream(id, 0);
        const int    id_phys   = ggml_cuda_get_physical_device(id);

        if (id != src1_dev || saved_stream_no != 0) {
            CUDA_CHECK(cudaStreamWaitEvent(stream_id, src1_ready_ev, 0));
        }

        ggml_tensor src1_dev_t = src1_contig;
        if (id != src1_dev) {
            src1_dev_t.data = dev_tmp[id].src1_buf.alloc(ctx.pool(id), src1_nbytes);
            if (id_phys == src1_phys) {
                CUDA_CHECK(cudaMemcpyAsync(src1_dev_t.data, src1_contig.data, src1_nbytes, cudaMemcpyDeviceToDevice, stream_id));
            } else {
#ifdef GGML_CUDA_NO_PEER_COPY
                std::vector<char> htmp(src1_nbytes);
                ggml_cuda_set_device(src1_dev);
                CUDA_CHECK(cudaStreamSynchronize(src1_stream));
                CUDA_CHECK(cudaMemcpy(htmp.data(), src1_contig.data, src1_nbytes, cudaMemcpyDeviceToHost));
                ggml_cuda_set_device(id);
                CUDA_CHECK(cudaMemcpyAsync(src1_dev_t.data, htmp.data(), src1_nbytes, cudaMemcpyHostToDevice, stream_id));
                CUDA_CHECK(cudaStreamSynchronize(stream_id));
#else
                CUDA_CHECK(cudaMemcpyPeerAsync(src1_dev_t.data, id_phys, src1_contig.data, src1_phys, src1_nbytes, stream_id));
#endif
            }
        }

        ggml_tensor src0_slice = *src0;
        src0_slice.ne[1] = nrows_split;
        src0_slice.nb[2] = static_cast<size_t>(nrows_split) * src0->nb[1];
        src0_slice.nb[3] = src0_slice.nb[2];
        src0_slice.data  = extra->data_device[id];
        src0_slice.extra = nullptr;

        ggml_tensor dst_slice = *dst;
        dst_slice.ne[0] = nrows_split;
        dst_slice.nb[0] = dst_elem_sz;
        dst_slice.nb[1] = static_cast<size_t>(nrows_split) * dst_elem_sz;
        dst_slice.nb[2] = dst_slice.nb[1] * static_cast<size_t>(dst->ne[1]);
        dst_slice.nb[3] = dst_slice.nb[2] * static_cast<size_t>(dst->ne[2]);
        dst_slice.src[0] = &src0_slice;
        dst_slice.src[1] = &src1_dev_t;

        const bool direct_dst = (id == dst_dev && n_cols == 1);
        const size_t dst_slice_bytes = static_cast<size_t>(nrows_split) * static_cast<size_t>(n_cols) * dst_elem_sz;
        if (direct_dst) {
            dst_slice.data = static_cast<char *>(dst->data) + static_cast<size_t>(row_low) * dst_elem_sz;
        } else {
            dst_slice.data = dev_tmp[id].dst_buf.alloc(ctx.pool(id), dst_slice_bytes);
        }

        src0_slice.buffer = nullptr;
        ctx.invalidate_q8_1_cache();
        ggml_cuda_op_mul_mat(ctx, &dst_slice);

        if (!direct_dst) {
            char * dst_target = static_cast<char *>(dst->data) + static_cast<size_t>(row_low) * dst_elem_sz;
            if (n_cols == 1) {
                if (id_phys == dst_phys) {
                    CUDA_CHECK(cudaMemcpyAsync(dst_target, dst_slice.data, dst_slice_bytes, cudaMemcpyDeviceToDevice, stream_id));
                } else {
#ifdef GGML_CUDA_NO_PEER_COPY
                    std::vector<char> htmp(dst_slice_bytes);
                    CUDA_CHECK(cudaStreamSynchronize(stream_id));
                    CUDA_CHECK(cudaMemcpy(htmp.data(), dst_slice.data, dst_slice_bytes, cudaMemcpyDeviceToHost));
                    ggml_cuda_set_device(dst_dev);
                    CUDA_CHECK(cudaMemcpy(dst_target, htmp.data(), dst_slice_bytes, cudaMemcpyHostToDevice));
                    ggml_cuda_set_device(id);
#else
                    CUDA_CHECK(cudaMemcpyPeerAsync(dst_target, dst_phys, dst_slice.data, id_phys, dst_slice_bytes, stream_id));
#endif
                }
            } else {
                const size_t row_bytes = static_cast<size_t>(nrows_split) * dst_elem_sz;
                const size_t dst_pitch = static_cast<size_t>(ne01) * dst_elem_sz;
                if (id_phys == dst_phys) {
                    CUDA_CHECK(cudaMemcpy2DAsync(
                        dst_target, dst_pitch,
                        dst_slice.data, row_bytes,
                        row_bytes, static_cast<size_t>(n_cols),
                        cudaMemcpyDeviceToDevice, stream_id));
                } else {
#ifdef GGML_CUDA_NO_PEER_COPY
                    std::vector<char> htmp(dst_slice_bytes);
                    CUDA_CHECK(cudaStreamSynchronize(stream_id));
                    CUDA_CHECK(cudaMemcpy(htmp.data(), dst_slice.data, dst_slice_bytes, cudaMemcpyDeviceToHost));
                    ggml_cuda_set_device(dst_dev);
                    CUDA_CHECK(cudaMemcpy2D(
                        dst_target, dst_pitch,
                        htmp.data(), row_bytes,
                        row_bytes, static_cast<size_t>(n_cols),
                        cudaMemcpyHostToDevice));
                    ggml_cuda_set_device(id);
#else
                    // Single contiguous peer DMA into dst_dev staging buffer, followed by D2D 2D scatter on dst_stream
                    // (portable across CUDA, HIP, and MUSA with full NVLink/PCIe P2P bandwidth).
                    char * stage_ptr = dev_tmp[id].dst_stage_buf.alloc(ctx.pool(dst_dev), dst_slice_bytes);
                    CUDA_CHECK(cudaMemcpyPeerAsync(stage_ptr, dst_phys, dst_slice.data, id_phys, dst_slice_bytes, stream_id));
                    dev_tmp[id].needs_2d_scatter = true;
#endif
                }
            }
        }

        CUDA_CHECK(cudaEventRecord(extra->events[id][0], stream_id));
    }

    ggml_cuda_set_device(dst_dev);
    cudaStream_t dst_stream = ctx.stream(dst_dev, saved_stream_no);
    for (int id = 0; id < n_dev; ++id) {
        if (!dev_tmp[id].used) {
            continue;
        }
        CUDA_CHECK(cudaStreamWaitEvent(dst_stream, extra->events[id][0], 0));
        if (dev_tmp[id].needs_2d_scatter) {
            const size_t row_bytes = static_cast<size_t>(dev_tmp[id].nrows_split) * dst_elem_sz;
            const size_t dst_pitch = static_cast<size_t>(ne01) * dst_elem_sz;
            char * dst_target = static_cast<char *>(dst->data) + static_cast<size_t>(dev_tmp[id].row_low) * dst_elem_sz;
            CUDA_CHECK(cudaMemcpy2DAsync(
                dst_target, dst_pitch,
                dev_tmp[id].dst_stage_buf.get(), row_bytes,
                row_bytes, static_cast<size_t>(n_cols),
                cudaMemcpyDeviceToDevice, dst_stream));
        }
    }

    ctx.device         = saved_device;
    ctx.curr_stream_no = saved_stream_no;
    ctx.invalidate_q8_1_cache();
    ggml_cuda_set_device(saved_device);
}

// Communication context for multi-GPU AllReduce during tensor parallelism.
//
// Created once per meta backend instance.  Resources for the selected mode
// (NCCL communicators or the internal AllReduce pipeline) are initialised
// eagerly during comm_init so any init failure surfaces at startup rather
// than mid-run.
struct ggml_backend_cuda_comm_context {
    using try_allreduce_fn = bool(*)(ggml_backend_cuda_comm_context *, struct ggml_tensor **);

    std::vector<ggml_backend_t> backends;
    std::vector<int>            dev_ids;

    // Set by the init chain (comm_init_{nccl, internal, none}) to one of
    // try_allreduce_{nccl, internal, butterfly}.  nccl needs `comms`,
    // internal needs `ar_pipeline`, butterfly needs nothing.  Per-call
    // failures return false; the meta backend's generic implementation then
    // handles that call.
    try_allreduce_fn            try_allreduce = nullptr;

    ggml_cuda_ar_pipeline *     ar_pipeline = nullptr;

    // Number of ranks in the communicator when each rank is a separate process. Zero unless
    // comm_init_rank created this context.
    int                         world_size = 0;

    // Number of ranks taking part in the reduction. For a communicator from comm_init_rank this is
    // world_size. Otherwise it is the number of backends this process holds. The NCCL reduction
    // uses it to choose the tensor size below which it reduces in F32 rather than converting to
    // BF16 first.
    size_t n_ranks() const {
        return world_size > 0 ? (size_t) world_size : backends.size();
    }

#ifdef GGML_USE_NCCL
    std::vector<ncclComm_t>     comms;
#endif // GGML_USE_NCCL

    ~ggml_backend_cuda_comm_context() {
#ifdef GGML_USE_NCCL
        for (ncclComm_t comm : comms) {
            NCCL_CHECK(ncclCommDestroy(comm));
        }
#endif // GGML_USE_NCCL
        ggml_cuda_ar_pipeline_free(ar_pipeline);
    }
};

#ifdef GGML_USE_NCCL
// AllReduce via NCCL. F32 tensors are reduced as FP32 if they are small and as BF16 if they are large
// (bandwidth-bound), then converted back to FP32. F16 and BF16 tensors are reduced in their own type.
static bool ggml_backend_cuda_comm_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    const ggml_type type = tensors[0]->type;

    ncclDataType_t nccl_type;
    switch (type) {
        case GGML_TYPE_F32:  nccl_type = ncclFloat;    break;
        case GGML_TYPE_F16:  nccl_type = ncclHalf;     break;
        case GGML_TYPE_BF16: nccl_type = ncclBfloat16; break;
        default:
            return false;
    }

    const int64_t ne = ggml_nelements(tensors[0]);
    // FIXME the input of llm_graph_context::build_in_out_ids can produce a tensor with 0 elements if n_outputs == 0
    // This then causes a crash in this function
    if (ne == 0) {
        return true;
    }

    // the reductions below read and write F32, other types take the generic implementation of the meta backend
    if (tensors[0]->type != GGML_TYPE_F32) {
        return false;
    }

    const size_t n_backends = comm_ctx->backends.size();
    const size_t n_ranks    = comm_ctx->n_ranks();

    for (size_t i = 0; i < n_backends; ++i) {
        GGML_ASSERT(tensors[i] != nullptr);
        GGML_ASSERT(tensors[i]->type == type);
        GGML_ASSERT(ggml_nelements(tensors[i]) == ne);
        GGML_ASSERT(ggml_is_contiguously_allocated(tensors[i]));
    }

    // For F16/BF16 tensors and for small F32 tensors, simply reduce them in their own type.
    // The following heuristic for how "small" a tensor should be is based on RTX 4090s connected via 16x PCIe 4.0.
    const bool small = (n_ranks <= 2 && ne < 32768) || (n_ranks == 3 && ne < 131072) || (n_ranks >= 4 && ne < 262144);
    if (type != GGML_TYPE_F32 || small) {
        for (size_t i = 0; i < n_backends; ++i) {
            if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
                ggml_cuda_set_device(cuda_ctx->device);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, ggml_nbytes(tensors[i]), cuda_ctx->stream()));
            }
        }
        NCCL_CHECK(ncclGroupStart());
        for (size_t i = 0; i < n_backends; ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
            ggml_cuda_set_device(cuda_ctx->device);
            NCCL_CHECK(ncclAllReduce(tensors[i]->data, tensors[i]->data, ne, nccl_type, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
        }
        NCCL_CHECK(ncclGroupEnd());
        return true;
    }

    // For large F32 tensors it's faster to compress them to BF16 for the reduction:
    to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
    to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);

    ggml_cuda_pool_alloc<nv_bfloat16> tmp[GGML_CUDA_MAX_DEVICES];
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        ggml_cuda_set_device(cuda_ctx->device);
        tmp[i].pool = &cuda_ctx->pool();
        tmp[i].alloc(ne);

        if (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) {
            to_bf16(tensors[i]->data, tmp[i].get(), ne, cuda_ctx->stream());
        } else {
            CUDA_CHECK(cudaMemsetAsync(tmp[i].get(), 0, ne * sizeof(nv_bfloat16), cuda_ctx->stream()));
        }
        CUDA_CHECK(cudaGetLastError());
    }

    NCCL_CHECK(ncclGroupStart());
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        ggml_cuda_set_device(cuda_ctx->device);
        NCCL_CHECK(ncclAllReduce(tmp[i].get(), tmp[i].get(), ne, ncclBfloat16, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
    }
    NCCL_CHECK(ncclGroupEnd());

    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;

        ggml_cuda_set_device(cuda_ctx->device);
        to_fp32(tmp[i].get(), (float *) tensors[i]->data, ne, cuda_ctx->stream());
        CUDA_CHECK(cudaGetLastError());
    }

    return true;
}
#endif // GGML_USE_NCCL

// Run the internal AR pipeline.  Returns false on unsupported / failed input
// -- the caller decides whether to abort (env-forced) or fall back silently.
static bool ggml_backend_cuda_comm_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    GGML_ASSERT(comm_ctx->ar_pipeline != nullptr);

    const size_t n_backends = comm_ctx->backends.size();
    GGML_ASSERT(n_backends >= 2 && n_backends <= GGML_CUDA_MAX_DEVICES);
    GGML_ASSERT(tensors[0] != nullptr);

    const int64_t   ne   = ggml_nelements(tensors[0]);
    const ggml_type type = tensors[0]->type;

    if (type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && type != GGML_TYPE_BF16) {
        GGML_LOG_DEBUG("%s: internal unsupported: type=%d\n", __func__, (int) type);
        return false;
    }

    if (ne == 0) {
        return true;
    }

    for (size_t i = 0; i < n_backends; ++i) {
        if (tensors[i] == nullptr) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] is null\n", __func__, i);
            return false;
        }
        if (ggml_nelements(tensors[i]) != ne || tensors[i]->type != type) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] ne=%" PRId64 " type=%d expected ne=%" PRId64 " type=%d\n",
                           __func__, i, ggml_nelements(tensors[i]), (int) tensors[i]->type, ne, (int) type);
            return false;
        }
        if (!ggml_is_contiguously_allocated(tensors[i])) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] is not contiguously allocated: ne=%" PRId64 " nbytes=%zu packed=%zu type=%d\n",
                           __func__, i, ne, ggml_nbytes(tensors[i]),
                           (size_t) ne * ggml_type_size(type) / ggml_blck_size(type), (int) type);
            return false;
        }
        if (((uintptr_t) tensors[i]->data & 0xF) != 0) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] data pointer is not 16-byte aligned: %p type=%d ne=%" PRId64 "\n",
                           __func__, i, tensors[i]->data, (int) type, ne);
            return false;
        }
        GGML_ASSERT((ggml_nbytes(tensors[i]) & 0xF) == 0);
    }

    return ggml_cuda_ar_allreduce(comm_ctx->ar_pipeline, comm_ctx->backends.data(), tensors);
}

// ---------------------------------------------------------------------------
// Per-call dispatch -- three variants, one per backend.  Each is set as
// comm_ctx->try_allreduce by the matching init step.  Per-call failure
// returns false; the meta backend's generic implementation handles that call.
// ---------------------------------------------------------------------------

#ifdef GGML_USE_NCCL
static bool ggml_backend_cuda_comm_try_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_nccl(comm_ctx, tensors);
}
#endif // GGML_USE_NCCL

static bool ggml_backend_cuda_comm_try_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_internal(comm_ctx, tensors);
}

static bool ggml_backend_cuda_comm_try_allreduce_butterfly(
        ggml_backend_cuda_comm_context *, struct ggml_tensor **) {
    return false;
}

static void ggml_backend_cuda_comm_free(void * comm_ctx_v) {
    if (comm_ctx_v == nullptr) {
        return;
    }
    delete static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
}

// ---------------------------------------------------------------------------
// Init -- chained nccl -> internal -> none.  Each step tries to bring up its
// resource; on failure it warns and recurses into the next step.
// ---------------------------------------------------------------------------
static void ggml_backend_cuda_comm_init_none(ggml_backend_cuda_comm_context * ret) {
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_butterfly;
}

static void ggml_backend_cuda_comm_init_internal(ggml_backend_cuda_comm_context * ret) {
    ret->ar_pipeline = ggml_cuda_ar_pipeline_init(ret->dev_ids.data(), ret->dev_ids.size());
    if (ret->ar_pipeline) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_internal;
        return;
    }

    // Clear sticky CUDA error from the failed init.
    (void) cudaGetLastError();
    GGML_LOG_WARN("internal AllReduce init failed (n_devices != 2?); "
                  "falling back to meta-backend butterfly\n");
    ggml_backend_cuda_comm_init_none(ret);
}

static void ggml_backend_cuda_comm_init_nccl(ggml_backend_cuda_comm_context * ret) {
#ifdef GGML_USE_NCCL
    // Disabling NCCL path when CUDA virtual devices are in use since NCCL requires one distinct physical GPU per rank.
    const ggml_cuda_device_info & info = ggml_cuda_info();
    if (info.device_count > info.physical_device_count) {
        GGML_LOG_WARN("NCCL disabled: virtual devices in use; "
                      "falling back to internal AllReduce\n");
        ggml_backend_cuda_comm_init_internal(ret);
        return;
    }

    const size_t n = ret->dev_ids.size();
    ret->comms.resize(n);
    ncclResult_t rc = ncclCommInitAll(ret->comms.data(), (int) n, ret->dev_ids.data());
    if (rc == ncclSuccess) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;
        return;
    }

    ret->comms.clear();
    GGML_LOG_WARN("NCCL init failed (%s); falling back to internal AllReduce\n",
                  ncclGetErrorString(rc));
#else // GGML_USE_NCCL
#ifndef GGML_USE_HIP
    GGML_LOG_WARN("NCCL not compiled in; falling back to internal AllReduce.  "
                  "Recompile with -DGGML_CUDA_NCCL=ON for best multi-GPU performance.\n");
#endif // !GGML_USE_HIP
#endif // GGML_USE_NCCL

    ggml_backend_cuda_comm_init_internal(ret);
}

// Top-level init.  Picks one of the three init paths based on
// GGML_CUDA_ALLREDUCE (or the platform default) and lets the chain handle
// any fallback.  Unrecognised env values warn and fall through to the
// platform default.
static void * ggml_backend_cuda_comm_init(ggml_backend_t * backends, size_t n_backends) {
    for (size_t i = 0; i < n_backends; i++) {
        if (!ggml_backend_is_cuda(backends[i])) {
            return nullptr;
        }
    }

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.assign(backends, backends + n_backends);
    ret->dev_ids.reserve(n_backends);
    for (size_t i = 0; i < n_backends; i++) {
        ret->dev_ids.push_back(static_cast<ggml_backend_cuda_context *>(backends[i]->context)->device);
    }

    const char * env = getenv("GGML_CUDA_ALLREDUCE");
    if (!env) {
        // Platform default: Linux uses NCCL, otherwise (generally Windows) internal
#if defined(__linux__)
        ggml_backend_cuda_comm_init_nccl(ret);
#else
        ggml_backend_cuda_comm_init_internal(ret);
#endif // defined(__linux__)
    } else {
        std::string env_str(env);
        if (env_str == "nccl") {
            ggml_backend_cuda_comm_init_nccl(ret);
        } else if (env_str == "internal") {
            ggml_backend_cuda_comm_init_internal(ret);
        } else if (env_str == "none") {
            ggml_backend_cuda_comm_init_none(ret);
        } else {
            GGML_LOG_WARN("unknown GGML_CUDA_ALLREDUCE value: %s\n", env);
            ggml_backend_cuda_comm_init_none(ret);
        }
    }

    return ret;
}

#ifdef GGML_USE_NCCL
// Builds the communicator with ncclCommInitRank, for the case where each rank is its own
// process. Blocks until all world_size ranks have joined.
static void * ggml_backend_cuda_comm_init_rank(ggml_backend_t backend, int rank, int world_size,
                                               ggml_backend_comm_bootstrap_callback bootstrap_callback, void * bootstrap_callback_data) {
    if (world_size < 1 || rank < 0 || rank >= world_size) {
        GGML_LOG_ERROR("%s: invalid rank %d for world size %d\n", __func__, rank, world_size);
        return nullptr;
    }

    // Every rank sends whether its local checks passed, and rank 0 also sends the NCCL unique id.
    // So all ranks either join together or fail together, and no rank waits in ncclCommInitRank alone.
    struct bootstrap_msg {
        uint8_t      ok;
        ncclUniqueId id;
    };
    bootstrap_msg local;
    memset(&local, 0, sizeof(local));
    local.ok = 1;

    if (!ggml_backend_is_cuda(backend)) {
        GGML_LOG_ERROR("%s: backend is not a CUDA backend\n", __func__);
        local.ok = 0;
    } else {
        // NCCL requires one distinct physical GPU per rank, see ggml_backend_cuda_comm_init_nccl.
        const ggml_cuda_device_info & info = ggml_cuda_info();
        if (info.device_count > info.physical_device_count) {
            GGML_LOG_ERROR("%s: CUDA virtual devices are in use, which NCCL does not support\n", __func__);
            local.ok = 0;
        }
    }
    if (local.ok && rank == 0) {
        const ncclResult_t rc = ncclGetUniqueId(&local.id);
        if (rc != ncclSuccess) {
            GGML_LOG_ERROR("%s: ncclGetUniqueId failed (%s)\n", __func__, ncclGetErrorString(rc));
            local.ok = 0;
        }
    }

    std::vector<bootstrap_msg> all(world_size);
    if (!bootstrap_callback(bootstrap_callback_data, &local, all.data(), sizeof(local))) {
        GGML_LOG_ERROR("%s: bootstrap exchange failed on rank %d\n", __func__, rank);
        return nullptr;
    }
    for (int i = 0; i < world_size; i++) {
        if (!all[i].ok) {
            GGML_LOG_ERROR("%s: rank %d failed its setup checks\n", __func__, i);
            return nullptr;
        }
    }

    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.push_back(backend);
    ret->dev_ids.push_back(cuda_ctx->device);
    ret->world_size = world_size;
    ret->comms.resize(1);
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;

    // On DGX Spark, NCCL picks 64 channels by default, which is slower and uses more memory than 8.
    // NCCL_MAX_CTAS still overrides this.
    ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10) {
        config.maxCTAs = 8;
    }

    ggml_cuda_set_device(cuda_ctx->device);
    const ncclResult_t rc = ncclCommInitRankConfig(&ret->comms[0], world_size, all[0].id, rank, &config);
    if (rc != ncclSuccess) {
        GGML_LOG_ERROR("%s: ncclCommInitRankConfig failed for rank %d/%d (%s)\n",
                       __func__, rank, world_size, ncclGetErrorString(rc));
        ret->comms.clear();
        delete ret;
        return nullptr;
    }

    GGML_LOG_INFO("%s: joined NCCL communicator as rank %d/%d on device %d\n",
                  __func__, rank, world_size, cuda_ctx->device);
    return ret;
}
#endif // GGML_USE_NCCL

// Top-level dispatch -- calls the function pointer chosen by comm_init.
// Returns false to let the meta-backend's butterfly run.
static bool ggml_backend_cuda_comm_allreduce_tensor(void * comm_ctx_v, struct ggml_tensor ** tensors) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    return comm_ctx->try_allreduce(comm_ctx, tensors);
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

static size_t ggml_backend_cuda_host_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    // very large pinned allocations can fail (e.g. on Windows) and fall back to pageable memory, smaller ones succeed
    return 4ull*1024*1024*1024;
}

ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type() {
    static struct ggml_backend_buffer_type ggml_backend_cuda_buffer_type_host = {
        /* .iface    = */ {
            /* .get_name            = */ ggml_backend_cuda_host_buffer_type_name,
            /* .alloc_buffer        = */ ggml_backend_cuda_host_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type()->iface.get_alignment,
            /* .get_max_size        = */ ggml_backend_cuda_host_buffer_type_get_max_size,
            /* .get_alloc_size      = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ ggml_backend_cpu_buffer_type()->iface.is_host,
        },
        /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), 0),
        /* .context  = */ nullptr,
    };

    return &ggml_backend_cuda_buffer_type_host;
}

//static bool ggml_backend_buffer_is_cuda_host(ggml_backend_buffer_t buffer) {
//    return buffer->buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
//}

static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {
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
            if (dst->src[0]->type == GGML_TYPE_PQ4_2) {
                ggml_cuda_op_get_rows_pq4_2(ctx, dst);
            } else {
                ggml_cuda_op_get_rows(ctx, dst);
            }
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
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    ggml_cuda_op_swiglu_clamp(ctx, dst);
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
            if (dst->src[0]->buffer && ggml_backend_buft_is_cuda_split(dst->src[0]->buffer->buft)) {
                ggml_cuda_op_mul_mat_split(ctx, dst);
            } else {
                ggml_cuda_op_mul_mat(ctx, dst);
            }
            break;
        case GGML_OP_MUL_MAT_ID:
            ggml_cuda_op_mul_mat(ctx, dst);
            break;
        case GGML_OP_MUL_MAT_LORA:
            ggml_cuda_mul_mat_lora(ctx, dst);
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
        case GGML_OP_CONV_3D:
            ggml_cuda_op_conv3d(ctx, dst);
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
        case GGML_OP_COL2IM_1D:
            ggml_cuda_op_col2im_1d(ctx, dst);
            break;
        case GGML_OP_POOL_2D:
            ggml_cuda_op_pool2d(ctx, dst);
            break;
        case GGML_OP_POOL_1D:
            ggml_cuda_op_pool1d(ctx, dst);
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
        case GGML_OP_TOP_K_MASK_INPLACE:
            ggml_cuda_op_top_k_mask(ctx, dst);
            break;
        case GGML_OP_ARGSORT:
            ggml_cuda_op_argsort(ctx, dst);
            break;
        case GGML_OP_FLASH_ATTN_EXT:
            ggml_cuda_flash_attn_ext(ctx, dst);
            break;
        case GGML_OP_KV_2KB_ENCODE:
            ggml_cuda_op_kv_2kb_encode(ctx, dst);
            break;
        case GGML_OP_KV_2KB_ATTN:
            ggml_cuda_op_kv_2kb_attn(ctx, dst);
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
        case GGML_OP_GATED_DELTA_NET: {
            const int sq_mode = ggml_cuda_statequant_env_mode();
            if (sq_mode != 0 && ggml_cuda_op_gated_delta_net_statequant(ctx, dst, sq_mode)) {
                break;
            }
            ggml_cuda_op_gated_delta_net(ctx, dst);
        } break;
        case GGML_OP_DSV4_HC_COMB:
            ggml_cuda_op_dsv4_hc_comb(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_PRE:
            ggml_cuda_op_dsv4_hc_pre(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_POST:
            ggml_cuda_op_dsv4_hc_post(ctx, dst);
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
        case GGML_OP_SLEEP:
            ggml_cuda_op_sleep(ctx, dst);
            break;
        case GGML_OP_LIGHTNING_INDEXER:
            ggml_cuda_lightning_indexer(ctx, dst);
            break;
        case GGML_OP_TOP_K_MASK:
            ggml_cuda_op_top_k_mask(ctx, dst);
            break;
        case GGML_OP_CUSTOM:
            if (!ggml_cuda_op_internal(ctx, dst)) {
                return false;
            }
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
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static void ggml_backend_cuda_set_tensor_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static bool ggml_backend_cuda_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    ggml_backend_buffer_t buf_src = src->view_src ? src->view_src->buffer : src->buffer;
    ggml_backend_buffer_t buf_dst = dst->view_src ? dst->view_src->buffer : dst->buffer;

    if (!ggml_backend_is_cuda(backend_src) || !ggml_backend_is_cuda(backend_dst)) {
        return false;
    }

    if (!ggml_backend_buffer_is_cuda(buf_src) || !ggml_backend_buffer_is_cuda(buf_dst)) {
        return false;
    }

    // device -> device copy
    ggml_backend_cuda_context * cuda_ctx_src = (ggml_backend_cuda_context *) backend_src->context;
    ggml_backend_cuda_context * cuda_ctx_dst = (ggml_backend_cuda_context *) backend_dst->context;

    ggml_backend_cuda_buffer_context * buf_ctx_src = (ggml_backend_cuda_buffer_context *) buf_src->context;
    ggml_backend_cuda_buffer_context * buf_ctx_dst = (ggml_backend_cuda_buffer_context *) buf_dst->context;

    if (cuda_ctx_src->device != buf_ctx_src->device || cuda_ctx_dst->device != buf_ctx_dst->device) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: backend and buffer devices do not match\n", __func__);
#endif // NDEBUG
        return false;
    }

    if (backend_src != backend_dst) {
        // the copy runs on the src stream, so it must wait for the work queued on the dst stream that still reads dst
        if (!cuda_ctx_dst->copy_event) {
            ggml_cuda_set_device(cuda_ctx_dst->device);
            CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_dst->copy_event, cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaEventRecord(cuda_ctx_dst->copy_event, cuda_ctx_dst->stream()));
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_src->stream(), cuda_ctx_dst->copy_event, 0));

        // copy on src stream
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(cuda_ctx_src->device);
        const int dst_physical = ggml_cuda_get_physical_device(cuda_ctx_dst->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(dst), cuda_ctx_src->stream()));
#endif // GGML_CUDA_NO_PEER_COPY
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

    ggml_cuda_internal_async_serve(*cuda_ctx);

    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));

    GGML_UNUSED(backend);
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_debug_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_GRAPH_DEBUG");
    return enabled;
}

static bool ggml_cuda_graph_check_compability(ggml_cgraph * cgraph) {

    bool use_cuda_graph = true;
    // Loop over nodes in GGML graph to obtain info needed for CUDA graph

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];

        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }

        // Batched dense QTIP / FLUTE prefill and verify use cuBLASLt FP16 Tensor-Core GEMM
        // (guarded on !ctx.in_graph_capture); skip graph capture when falling back to cuBLASLt.
        if (node->op == GGML_OP_QTIP_MUL_MAT && node->ne[1] >= 8) {
            use_cuda_graph = false;
            break;
        } else if (node->op == GGML_OP_FLUTE_LUT_MUL_MAT && node->ne[1] >= 4) {
            use_cuda_graph = false;
            break;
        } else if (node->op == GGML_OP_FLUTE_LUT_MUL_MAT_ID && node->ne[2] >= 8) {
            // 4-bit FLUTE MoE on sm_75+ runs a zero-sync GPU MMA kernel (use_mma_flute).
            bool zero_sync_mma = false;
#if !defined(GGML_USE_HIP)
            const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
            if (turing_mma_available(cc) && node->src[0] && node->src[3]) {
                int32_t params[3] = { 0, 0, 0 };
                memcpy(params, node->op_params, sizeof(params));
                const int32_t bits       = params[0];
                const int32_t group_size = params[1];
                const int64_t d_in       = node->src[3]->ne[0];
                const int64_t n_expert   = node->src[0]->ne[2];
                const int64_t n_pairs    = node->ne[1] * node->ne[2];
                zero_sync_mma = (bits == 4) && (n_expert <= 65535) && (n_pairs > 0) && (n_pairs <= 65535) &&
                                (group_size >= 32) && ((group_size & (group_size - 1)) == 0) &&
                                ((d_in & 127) == 0) && ((d_in % group_size) == 0);
            }
#endif
            if (!zero_sync_mma) {
                use_cuda_graph = false;
                break;
            }
        } else if (node->op == GGML_OP_QTIP_MUL_MAT_ID && node->ne[2] > 8) {
            // QTIP R=2 L=10 MoE on sm_80+ runs a zero-sync GPU MMA kernel (use_cuda_mma) up to 64 tokens.
            bool zero_sync_mma = false;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
            if (ampere_mma_available(cc) && node->src[0] && node->src[4]) {
                int32_t params[4] = { 0, 0, 0, 0 };
                memcpy(params, node->op_params, sizeof(params));
                const int32_t d_in       = params[0];
                const int32_t L          = params[1];
                const int32_t R          = params[2];
                const int32_t group_size = params[3];
                const int64_t n_tok      = node->ne[2];
                const int64_t n_expert   = node->src[0]->ne[2];
                const int64_t n_pairs    = node->ne[1] * n_tok;
                const ggml_tensor * packed_bits = node->src[0];
                const ggml_tensor * x           = node->src[4];
                const bool p_vec4_ok = ((((uintptr_t) packed_bits->data) & 15) == 0) &&
                                       ((packed_bits->nb[1] & 15) == 0) && ((packed_bits->nb[2] & 15) == 0);
                const bool x_vec4_ok = ((((uintptr_t) x->data) & 15) == 0) &&
                                       ((x->nb[1] & 15) == 0) && ((x->nb[2] & 15) == 0);
                zero_sync_mma = (R == 2) && (L == 10) && (n_tok <= 64) && (n_expert <= 65535) &&
                                (n_pairs >= n_expert * 4) &&
                                (group_size >= 64) && (group_size <= 256) && ((group_size & 63) == 0) &&
                                ((d_in & 63) == 0) && p_vec4_ok && x_vec4_ok;
            }
#endif
            if (!zero_sync_mma) {
                use_cuda_graph = false;
                break;
            }
        }

        if (node->op == GGML_OP_BITCOS_MUL_MAT_ID && node->ne[2] > 8) {
            use_cuda_graph = false;
            break;
        }

        // Recurrent state ops (SSM_SCAN / SSM_CONV) are not captured on NVIDIA CUDA.
#if !defined(GGML_USE_HIP)
        if (node->op == GGML_OP_SSM_SCAN || node->op == GGML_OP_SSM_CONV) {
            use_cuda_graph = false;
            if (ggml_cuda_graph_debug_enabled()) {
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to recurrent state op\n", __func__);
            }
        }
#else
        if (node->op == GGML_OP_MUL_MAT_ID_BACK_W) {
            use_cuda_graph = false;
            break;
        }
#endif

        // 3D conv and DynaExq host-callback ops are not captured.
        if (node->op == GGML_OP_IM2COL_3D || node->op == GGML_OP_CONV_3D || node->op == GGML_OP_DYNAEXQ_OVERRIDE_ID) {
            use_cuda_graph = false;
            if (ggml_cuda_graph_debug_enabled()) {
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to 3D conv or DynaExq host-callback op\n", __func__);
            }
        }

        if (node->src[0] && node->src[0]->buffer && ggml_backend_buft_is_cuda_split(node->src[0]->buffer->buft)) {
            // Split buffers execute across multiple devices/streams and cannot be captured in a single-device CUDA graph.
            use_cuda_graph = false;
            break;
        }

        // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
        if (node->op == GGML_OP_MUL_MAT_ID) {
            const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
            if (ggml_cuda_mul_mat_id_needs_sync(node, cc)) {
                // the mul_mat_id fallback path synchronizes the stream, so we cannot use CUDA graphs
                // ref: https://github.com/ggml-org/llama.cpp/pull/18958
                use_cuda_graph = false;
                if (ggml_cuda_graph_debug_enabled()) {
                    GGML_LOG_DEBUG("%s: disabling CUDA graphs due to MUL_MAT_ID sync fallback (src0=%s, ne2=%lld)\n",
                        __func__, ggml_type_name(node->src[0]->type), (long long)node->ne[2]);
                }
            }
        }

        // OPT_STEP_EX: ResQAdam, APOLLO, Dion, and Dion3 read the parameter header back to host
        // and synchronize the stream.
        if (node->op == GGML_OP_OPT_STEP_EX) {
            const int rule = node->op_params[GGML_OPT_STEP_OP_RULE];
            if (rule == GGML_OPT_STEP_RULE_RESQADAM || rule == GGML_OPT_STEP_RULE_APOLLO ||
                rule == GGML_OPT_STEP_RULE_DION || rule == GGML_OPT_STEP_RULE_DION3) {
                use_cuda_graph = false;
                if (ggml_cuda_graph_debug_enabled()) {
                    GGML_LOG_DEBUG("%s: disabling CUDA graphs due to OPT_STEP_EX host sync\n", __func__);
                }
            }
        }

        // TOP_K / ARGSORT: multi-row CUB DeviceSegmentedSort calls cudaStreamSynchronize internally.
        if (node->op == GGML_OP_TOP_K || node->op == GGML_OP_ARGSORT) {
#ifdef GGML_CUDA_USE_CUB
            if (node->src[0] && node->src[0]->ne[0] > 1024 && ggml_nrows(node->src[0]) > 1) {
                use_cuda_graph = false;
                if (ggml_cuda_graph_debug_enabled()) {
                    GGML_LOG_DEBUG("%s: disabling CUDA graphs due to CUB DeviceSegmentedSort host sync\n", __func__);
                }
            }
#endif
        }

        if (!use_cuda_graph) {
            break;
        }
    }

    return use_cuda_graph;
}

static ggml_cuda_graph_key ggml_cuda_graph_get_key(ggml_cgraph * cgraph) {
    ggml_cuda_graph_key key{};
    const size_t cache_limit = ggml_cuda_graph_cache_limit();
    if (cache_limit == 0) {
        key.first_node_ptr = cgraph->n_nodes > 0 ? cgraph->nodes[0] : nullptr;
    } else {
        // Structural signature: (n_nodes, n_leafs, graph_shape_hash) decoupled from transient ggml_context host addresses.
        key.first_node_ptr = reinterpret_cast<const void *>(static_cast<uintptr_t>(cgraph->n_leafs));
        key.n_nodes = cgraph->n_nodes;
    }
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ULL;
    };
    mix((static_cast<uint64_t>(static_cast<uint32_t>(cgraph->n_nodes)) << 32) |
        static_cast<uint64_t>(static_cast<uint32_t>(cgraph->n_leafs)));

    bool has_weight_anchor = false;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (!node) {
            mix(0ULL);
            continue;
        }
        mix((static_cast<uint64_t>(node->op) << 32) | static_cast<uint64_t>(node->type));
        // Always include every input tensor's op and dtype in the graph key so distinct dtypes
        // with identical byte sizes (e.g. F16 vs BF16 MUL_MAT_ID) never collide in the LRU cache.
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (const ggml_tensor * src = node->src[j]) {
                mix((static_cast<uint64_t>(j + 1) << 48) |
                    (static_cast<uint64_t>(src->op) << 24) |
                    static_cast<uint64_t>(src->type));
            }
        }

        if (cache_limit != 0 && !ggml_cuda_is_view_or_noop(node)) {
            // Only hash dimensions/strides for real compute nodes so KV-cache VIEW/PERMUTE/RESHAPE
            // growth keeps the structural graph key stable for in-place cudaGraphExecUpdate.
            mix((static_cast<uint64_t>(node->ne[0]) << 32) ^ static_cast<uint64_t>(node->ne[1]));
            mix((static_cast<uint64_t>(node->ne[2]) << 32) ^ static_cast<uint64_t>(node->ne[3]));
            mix((static_cast<uint64_t>(node->nb[0]) << 32) ^ static_cast<uint64_t>(node->nb[1]));
            mix((static_cast<uint64_t>(node->nb[2]) << 32) ^ static_cast<uint64_t>(node->nb[3]));
            static_assert(GGML_MAX_OP_PARAMS % sizeof(uint64_t) == 0, "GGML_MAX_OP_PARAMS must be 8-byte aligned");
            uint64_t params_u64[GGML_MAX_OP_PARAMS / sizeof(uint64_t)];
            memcpy(params_u64, node->op_params, sizeof(params_u64));
            for (uint64_t w : params_u64) {
                if (w != 0) {
                    mix(w);
                }
            }
            if (!has_weight_anchor && node->src[0] && node->src[0]->buffer &&
                ggml_backend_buffer_get_usage(node->src[0]->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                mix(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(node->src[0]->data)));
                has_weight_anchor = true;
            }
        }
    }
    key.shape_hash = h;
    return key;
}

static bool ggml_cuda_graph_update_required(ggml_cuda_graph * graph, ggml_cgraph * cgraph) {
    bool res = false;

    // Invalidate captured graph when MoE expert-skip runtime state changes.
    {
        static std::mutex moe_skip_gen_mutex;
        static std::unordered_map<const ggml_cuda_graph *, uint64_t> moe_skip_gens;
        const uint64_t cur_moe_skip_gen = ggml_cuda_moe_skip_get_generation();
        std::lock_guard<std::mutex> lock(moe_skip_gen_mutex);
        auto & saved = moe_skip_gens[graph];
        if (saved != cur_moe_skip_gen) {
            saved = cur_moe_skip_gen;
            res = true;
        }
    }

    if (!res &&
        cgraph->uid != 0 &&
        cgraph->uid == graph->uid) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("CUDA Graph id %zu reused\n", cgraph->uid);
        }
        GGML_ASSERT((int)graph->node_props.size() == cgraph->n_nodes);
        return false;
    }

    graph->uid = cgraph->uid;

    // Check if the graph size has changed
    if ((int)graph->node_props.size() != cgraph->n_nodes) {
        res = true;
        graph->node_props.resize(cgraph->n_nodes);
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_cuda_graph::node_properties prop = {};
        memcpy(&prop.node, cgraph->nodes[i], sizeof(ggml_tensor));

        // [TAG_CONVERT_SCRATCH] the scratch is not a src of any node, but the captured kernels use its data
        if (const ggml_tensor * scratch = ggml_cuda_convert_scratch(cgraph->nodes[i])) {
            prop.extra_data = scratch->data;
        }

        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (cgraph->nodes[i]->src[j]) {
                prop.node_src_data_ptrs[j] = cgraph->nodes[i]->src[j]->data;
                memcpy(prop.node_src_ne[j], cgraph->nodes[i]->src[j]->ne, sizeof(prop.node_src_ne[j]));
                memcpy(prop.node_src_nb[j], cgraph->nodes[i]->src[j]->nb, sizeof(prop.node_src_nb[j]));
            }
        }

        if (res || memcmp(&graph->node_props[i], &prop, sizeof(prop)) != 0) {
            graph->node_props[i] = prop;
            res = true;
        }
    }

    return res;
}

#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
static std::vector<ggml_cuda_graph_cluster> ggml_cuda_graph_get_clusters(cudaGraph_t cuda_graph, int device) {
    std::vector<ggml_cuda_graph_cluster> clusters;
    static const bool runtime_affected = [] {
        int version = 0;
        CUDA_CHECK(cudaRuntimeGetVersion(&version));
        // TODO: upper bound once fixed in the CUDA runtime
        return version >= 11080;
    }();
    if (!runtime_affected || ggml_cuda_info().devices[device].cc < GGML_CUDA_CC_HOPPER) {
        return clusters;
    }
    size_t n_nodes = 0;
    CUDA_CHECK(cudaGraphGetNodes(cuda_graph, nullptr, &n_nodes));
    std::vector<cudaGraphNode_t> nodes(n_nodes);
    CUDA_CHECK(cudaGraphGetNodes(cuda_graph, nodes.data(), &n_nodes));
    for (size_t i = 0; i < n_nodes; ++i) {
        cudaGraphNodeType type;
        CUDA_CHECK(cudaGraphNodeGetType(nodes[i], &type));
        if (type != cudaGraphNodeTypeKernel) {
            continue;
        }
        cudaLaunchAttributeValue val = {};
        CUDA_CHECK(cudaGraphKernelNodeGetAttribute(nodes[i], cudaLaunchAttributeClusterDimension, &val));
        if (val.clusterDim.x * val.clusterDim.y * val.clusterDim.z > 1) {
            clusters.push_back({ i, val.clusterDim.x, val.clusterDim.y, val.clusterDim.z });
        }
    }
    return clusters;
}
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK

// Returns true if cudaGraphExecUpdate succeeded in-place, false if re-instantiation was required.
static bool ggml_cuda_graph_update_executable(ggml_cuda_graph_instance & instance, cudaGraph_t cuda_graph, int device) {
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
    std::vector<ggml_cuda_graph_cluster> clusters = ggml_cuda_graph_get_clusters(cuda_graph, device);
    if (instance.clusters != clusters) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("%s: cluster dims changed, re-instantiating CUDA graph\n", __func__);
        }
        CUDA_CHECK(cudaGraphExecDestroy(instance));
        CUDA_CHECK(cudaGraphInstantiate(&instance.handle, cuda_graph, nullptr, nullptr, 0));
        instance.clusters = std::move(clusters);
        return false;
    }
#else
    GGML_UNUSED(device);
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK

#if CUDART_VERSION >= 12000
    cudaGraphExecUpdateResultInfo result_info;
    cudaError_t stat = cudaGraphExecUpdate(instance, cuda_graph, &result_info);
#else
    cudaGraphNode_t errorNode;
    cudaGraphExecUpdateResult result_info;
    cudaError_t stat = cudaGraphExecUpdate(instance, cuda_graph, &errorNode, &result_info);
#endif // CUDART_VERSION >= 12000

    if (stat == cudaErrorGraphExecUpdateFailure) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("%s: CUDA graph update failed\n", __func__);
        }

        // The pre-existing graph exec cannot be updated due to violated constraints
        // so instead clear error and re-instantiate
        (void)cudaGetLastError();
        CUDA_CHECK(cudaGraphExecDestroy(instance));
        instance.handle = nullptr;
        CUDA_CHECK(cudaGraphInstantiate(&instance.handle, cuda_graph, nullptr, nullptr, 0));
        return false;
    } else {
        GGML_ASSERT(stat == cudaSuccess);
        return true;
    }
}

// number of ggml nodes per CUDA graph chunk, 0 captures the whole ggml graph as one CUDA graph
static int ggml_cuda_graph_chunk_size() {
    static const int chunk_size = [] {
        const char * env = getenv("GGML_CUDA_GRAPH_CHUNK_SIZE");
        return env != nullptr ? atoi(env) : 512;
    }();
    return chunk_size;
}

// end the capture of chunk `idx`, update or create its executable and launch it
// Returns true if fresh instantiation or in-place cudaGraphExecUpdate succeeded; false if update failed and re-instantiated.
static bool ggml_cuda_graph_launch_chunk(ggml_backend_cuda_context * cuda_ctx, ggml_cuda_graph * graph, size_t idx) {
    cudaGraph_t cuda_graph = nullptr;
    CUDA_CHECK(cudaStreamEndCapture(cuda_ctx->stream(), &cuda_graph));
    cuda_ctx->in_graph_capture = false;

    bool updated_in_place = true;
    if (idx < graph->instances.size()) {
        updated_in_place = ggml_cuda_graph_update_executable(graph->instances[idx], cuda_graph, cuda_ctx->device);
    } else {
        GGML_ASSERT(idx == graph->instances.size());
        graph->instances.emplace_back();
        CUDA_CHECK(cudaGraphInstantiate(&graph->instances[idx].handle, cuda_graph, nullptr, nullptr, 0));
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
        graph->instances[idx].clusters = ggml_cuda_graph_get_clusters(cuda_graph, cuda_ctx->device);
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK
    }
    CUDA_CHECK(cudaGraphDestroy(cuda_graph));

    CUDA_CHECK(cudaGraphLaunch(graph->instances[idx], cuda_ctx->stream()));

    // the next chunk is instantiated after the host calls of this one: the runtime does not instantiate a graph while a host function waits
    ggml_cuda_internal_async_serve(*cuda_ctx);
    return updated_in_place;
}
#endif // USE_CUDA_GRAPH

// Fuse weightless RMS_NORM + VIEW + SET_ROWS into one kernel that writes
// normalised rows directly into the gathered destination buffer (V KV
// cache store in Gemma-family models).  Mirrors ggml_cuda_should_fuse_
// rope_set_rows structurally.
static bool ggml_cuda_tensors_overlap_safe(const ggml_tensor * a, const ggml_tensor * b) {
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

static void ggml_cuda_graph_evaluate_and_capture(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const bool use_cuda_graph, const bool cuda_graph_update_required, ggml_cuda_graph * graph) {
    bool graph_evaluated_or_captured = false;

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

#ifdef USE_CUDA_GRAPH
    const int         chunk_size = ggml_cuda_graph_chunk_size();
    int               chunk_end  = chunk_size;
    size_t            n_chunks   = 0;
    bool              all_updates_in_place = true;
#else
    GGML_UNUSED(graph);
#endif // USE_CUDA_GRAPH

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
                    if (!t_gate->src[0] || (t_gate->src[0]->type != GGML_TYPE_PQ4_1 && t_gate->src[0]->type != GGML_TYPE_PQ4_2)) continue;
                    if (!t_up->src[0]   || t_up->src[0]->type   != t_gate->src[0]->type) continue;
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

            // PQ4_1 MoE/dense FFN+SWIGLU fusion: keyed on the GLU node position so
            // glu->data is guaranteed live without allocator pinning. Only fuses when
            // gate and up have no other consumers in the graph and no writer overwrites
            // src1/ids between gate/up and the GLU node.
            std::vector<int> pq41_swiglu_gate(cgraph->n_nodes, -1);
            std::vector<int> pq41_swiglu_up  (cgraph->n_nodes, -1);
            if (!pq41_qkv_fuse_disabled) {
                for (int i = 0; i < cgraph->n_nodes; i++) {
                    ggml_tensor * glu = cgraph->nodes[i];
                    if (glu->op != GGML_OP_GLU)                           continue;
                    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU)       continue;
                    if (ggml_get_op_params_i32(glu, 1))                   continue;
                    if (glu->type != GGML_TYPE_F32)                       continue;
                    if (!glu->src[0] || !glu->src[1])                     continue;

                    ggml_tensor * t_gate = glu->src[0];
                    ggml_tensor * t_up   = glu->src[1];
                    const bool is_moe = (t_gate->op == GGML_OP_MUL_MAT_ID && t_up->op == GGML_OP_MUL_MAT_ID);
                    const bool is_dense = (t_gate->op == GGML_OP_MUL_MAT && t_up->op == GGML_OP_MUL_MAT);
                    if (!is_moe && !is_dense)                             continue;
                    if (!t_gate->src[0] || (t_gate->src[0]->type != GGML_TYPE_PQ4_1 && t_gate->src[0]->type != GGML_TYPE_PQ4_2)) continue;
                    if (t_gate->src[0]->buffer && ggml_backend_buft_is_cuda_split(t_gate->src[0]->buffer->buft)) continue;
                    if (!t_up->src[0]   || t_up->src[0]->type   != t_gate->src[0]->type) continue;
                    if (t_up->src[0]->buffer && ggml_backend_buft_is_cuda_split(t_up->src[0]->buffer->buft)) continue;
                    if (!t_gate->src[1] || t_gate->src[1] != t_up->src[1]) continue;
                    if (t_gate->src[1]->type != GGML_TYPE_F32)            continue;
                    if (t_gate->src[0]->ne[0] != t_up->src[0]->ne[0])     continue;
                    if (t_gate->src[0]->ne[1] != t_up->src[0]->ne[1])     continue;
                    if (is_moe) {
                        if (t_gate->src[1]->ne[1] != 1)                   continue;
                        if (!t_gate->src[2] || t_gate->src[2] != t_up->src[2]) continue;
                        const int64_t nu = t_gate->src[2]->ne[0];
                        const int dev_cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
                        const bool pq42_batched_swiglu = (t_gate->src[0]->type == GGML_TYPE_PQ4_2) &&
                            ggml_cuda_mul_mat_id_pq4_2_swiglu_supported(t_gate, t_up, glu, dev_cc);
                        if (glu->ne[2] < 1 || (!pq42_batched_swiglu && glu->ne[2] > 8 && !(glu->ne[2] <= 16 && nu == 1))) continue;
                    } else {
                        if (t_gate->src[2] || t_up->src[2])               continue;
                        if (t_gate->src[1]->ne[2] != 1 || t_gate->src[1]->ne[3] != 1) continue;
                        if (t_gate->ne[2] != 1 || t_gate->ne[3] != 1 || glu->ne[2] != 1 || glu->ne[3] != 1) continue;
                        const int64_t nt_glu = glu->ne[1];
                        const int dev_cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
                        static const bool pq42_no_mma = (getenv("GGML_PQ42_NO_MMA") != nullptr);
                        const bool pq42_dense_mma_glu = (t_gate->src[0]->type == GGML_TYPE_PQ4_2) &&
                            nt_glu >= 8 && turing_mma_available(dev_cc) && !pq42_no_mma &&
                            t_gate->src[1]->nb[0] == sizeof(float) && (t_gate->src[1]->nb[1] % sizeof(float)) == 0 &&
                            glu->nb[0] == sizeof(float) && (glu->nb[1] % sizeof(float)) == 0;
                        if (nt_glu < 1 || (nt_glu > 5 && !pq42_dense_mma_glu)) continue;
                        if (t_gate->src[1]->ne[1] != nt_glu || t_gate->ne[1] != nt_glu || t_up->ne[1] != nt_glu) continue;
                        if (t_gate->src[0]->ne[1] > 4096)                 continue;
                    }

                    int gate_idx = -1, up_idx = -1;
                    constexpr int LOOKBACK = 32;
                    const int start = std::max(0, i - LOOKBACK);
                    for (int j = i - 1; j >= start; j--) {
                        ggml_tensor * n = cgraph->nodes[j];
                        if (n == t_gate && gate_idx < 0) gate_idx = j;
                        if (n == t_up   && up_idx   < 0) up_idx   = j;
                        if (gate_idx >= 0 && up_idx >= 0) break;
                    }
                    if (gate_idx < 0 || up_idx < 0)                       continue;
                    if (pq41_qkv_consumed[gate_idx] || pq41_qkv_consumed[up_idx]) continue;
                    if ((t_gate->flags & GGML_TENSOR_FLAG_OUTPUT) || (t_up->flags & GGML_TENSOR_FLAG_OUTPUT)) continue;

                    // Verify t_gate and t_up are only consumed by glu, and nothing between
                    // min(gate_idx, up_idx) and i overwrites src1 or ids (byte-range check).
                    auto ranges_overlap = [](const ggml_tensor * a, const ggml_tensor * b) -> bool {
                        if (!a || !b || !a->data || !b->data) return false;
                        const uintptr_t a0 = (uintptr_t) a->data;
                        const uintptr_t a1 = a0 + ggml_nbytes(a);
                        const uintptr_t b0 = (uintptr_t) b->data;
                        const uintptr_t b1 = b0 + ggml_nbytes(b);
                        return a0 < b1 && b0 < a1;
                    };
                    bool safe = !ranges_overlap(glu, t_gate->src[1]) &&
                                (!is_moe || !ranges_overlap(glu, t_gate->src[2]));
                    const int first_mm = std::min(gate_idx, up_idx);
                    for (int j = first_mm + 1; j < cgraph->n_nodes && safe; j++) {
                        if (j == i) continue;
                        const ggml_tensor * n = cgraph->nodes[j];
                        for (int s = 0; s < GGML_MAX_SRC; s++) {
                            if (n->src[s] == t_gate || n->src[s] == t_up) {
                                safe = false;
                                break;
                            }
                        }
                        if (j < i && j != gate_idx && j != up_idx && !ggml_cuda_is_view_or_noop(n)) {
                            if (ranges_overlap(n, t_gate->src[1]) ||
                                (is_moe && ranges_overlap(n, t_gate->src[2]))) {
                                safe = false;
                            }
                        }
                    }
                    if (!safe) continue;

                    pq41_swiglu_gate[i]        = gate_idx;
                    pq41_swiglu_up  [i]        = up_idx;
                    pq41_qkv_consumed[gate_idx] = true;
                    pq41_qkv_consumed[up_idx]   = true;
                }
            }

            // PQ4_1 / PQ4_2 MoE down-projection (MUL_MAT_ID) + DSV4_MOE_WSUM / reduce chain fusion
            std::vector<int>                 pq41_down_wsum_mm(cgraph->n_nodes, -1);
            std::vector<int>                 pq42_down_sum_mm (cgraph->n_nodes, -1);
            std::vector<const ggml_tensor *> pq42_down_sum_w  (cgraph->n_nodes, nullptr);
            if (!pq41_qkv_fuse_disabled) {
                auto ranges_overlap = [](const ggml_tensor * a, const ggml_tensor * b) -> bool {
                    if (!a || !b || !a->data || !b->data) return false;
                    const uintptr_t a0 = (uintptr_t) a->data;
                    const uintptr_t a1 = a0 + ggml_nbytes(a);
                    const uintptr_t b0 = (uintptr_t) b->data;
                    const uintptr_t b1 = b0 + ggml_nbytes(b);
                    return a0 < b1 && b0 < a1;
                };
                for (int i = 0; i < cgraph->n_nodes; i++) {
                    ggml_tensor * wsum = cgraph->nodes[i];
                    if (wsum->op != GGML_OP_DSV4_MOE_WSUM)                    continue;
                    if (wsum->type != GGML_TYPE_F32)                          continue;
                    if (!wsum->src[0] || !wsum->src[1])                       continue;

                    ggml_tensor * mm = wsum->src[0];
                    if (mm->op != GGML_OP_MUL_MAT_ID)                         continue;
                    if (!mm->src[0] || (mm->src[0]->type != GGML_TYPE_PQ4_1 && mm->src[0]->type != GGML_TYPE_PQ4_2)) continue;
                    if (mm->src[0]->buffer && ggml_backend_buft_is_cuda_split(mm->src[0]->buffer->buft)) continue;
                    if (!mm->src[1] || mm->src[1]->type != GGML_TYPE_F32)     continue;
                    if (!mm->src[2])                                          continue;
                    const bool pq42_batched_wsum = (mm->src[0]->type == GGML_TYPE_PQ4_2) &&
                        ggml_cuda_mul_mat_id_pq4_2_wsum_supported(mm, wsum->src[1], wsum);
                    if (mm->ne[2] < 1 || (!pq42_batched_wsum && mm->ne[2] > 8)) continue;
                    if (mm->flags & GGML_TENSOR_FLAG_OUTPUT)                  continue;

                    int mm_idx = -1;
                    constexpr int LOOKBACK = 16;
                    const int start = std::max(0, i - LOOKBACK);
                    for (int j = i - 1; j >= start; j--) {
                        if (cgraph->nodes[j] == mm) { mm_idx = j; break; }
                    }
                    if (mm_idx < 0 || pq41_qkv_consumed[mm_idx])              continue;

                    bool safe = !ranges_overlap(wsum, mm->src[1]) &&
                                !ranges_overlap(wsum, mm->src[2]) &&
                                !ranges_overlap(wsum, wsum->src[1]);
                    for (int j = mm_idx + 1; j < cgraph->n_nodes && safe; j++) {
                        if (j == i) continue;
                        const ggml_tensor * n = cgraph->nodes[j];
                        for (int s = 0; s < GGML_MAX_SRC; s++) {
                            if (n->src[s] == mm) { safe = false; break; }
                        }
                        if (j < i && !ggml_cuda_is_view_or_noop(n)) {
                            if (ranges_overlap(n, mm->src[1]) || ranges_overlap(n, mm->src[2]) || ranges_overlap(n, wsum->src[1])) {
                                safe = false;
                            }
                        }
                    }
                    if (!safe) continue;

                    pq41_down_wsum_mm[i]      = mm_idx;
                    pq41_qkv_consumed[mm_idx] = true;
                }
                // 2b. PQ4_2 MoE down-projection + MUL(router_w) + VIEW_2Ds + ADD chain fusion (build_moe_ffn pattern)
                for (int i = 0; i < cgraph->n_nodes; i++) {
                    ggml_tensor * out = cgraph->nodes[i];
                    if (out->op != GGML_OP_ADD || out->type != GGML_TYPE_F32 || !ggml_is_contiguous(out)) continue;
                    if (out->ne[2] != 1 || out->ne[3] != 1 || pq41_qkv_consumed[i]) continue;
                    if (!out->src[0] || !out->src[1]) continue;

                    const ggml_tensor * sample_view = (out->src[1]->op == GGML_OP_VIEW) ? out->src[1]
                                                    : ((out->src[0]->op == GGML_OP_VIEW) ? out->src[0] : nullptr);
                    if (!sample_view || !sample_view->view_src) continue;
                    const ggml_tensor * n_mul = sample_view->view_src;
                    if (n_mul->op != GGML_OP_MUL || n_mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(n_mul)) continue;
                    if (!n_mul->src[0] || !n_mul->src[1]) continue;

                    const ggml_tensor * mm      = nullptr;
                    const ggml_tensor * weights = nullptr;
                    if (n_mul->src[0]->op == GGML_OP_MUL_MAT_ID) {
                        mm      = n_mul->src[0];
                        weights = n_mul->src[1];
                    } else if (n_mul->src[1]->op == GGML_OP_MUL_MAT_ID) {
                        mm      = n_mul->src[1];
                        weights = n_mul->src[0];
                    } else {
                        continue;
                    }
                    if (!mm->src[0] || mm->src[0]->type != GGML_TYPE_PQ4_2) continue;
                    if (mm->src[0]->buffer && ggml_backend_buft_is_cuda_split(mm->src[0]->buffer->buft)) continue;
                    if (ggml_get_src_scale(mm, 0) != nullptr || ggml_get_src_scale(mm, 1) != nullptr) continue;
                    if (!ggml_cuda_mul_mat_id_pq4_2_wsum_supported(mm, weights, out)) continue;

                    const int64_t nrows  = out->ne[0];
                    const int64_t n_tok  = out->ne[1];
                    const int64_t n_used = mm->ne[1];
                    if (n_used < 2 || n_used > 64) continue;
                    if (n_mul->ne[0] != nrows || n_mul->ne[1] != n_used || n_mul->ne[2] != n_tok || n_mul->ne[3] != 1) continue;

                    auto match_expert_view = [&](const ggml_tensor * v, int & slot_out) -> bool {
                        if (!v || v->op != GGML_OP_VIEW || v->view_src != n_mul || v->type != GGML_TYPE_F32) return false;
                        if (v->ne[0] != nrows || v->ne[1] != n_tok || v->ne[2] != 1 || v->ne[3] != 1) return false;
                        if (v->nb[0] != sizeof(float) || v->nb[1] != n_mul->nb[2]) return false;
                        if (n_mul->nb[1] == 0 || (v->view_offs % n_mul->nb[1]) != 0) return false;
                        const int64_t sl = (int64_t)(v->view_offs / n_mul->nb[1]);
                        if (sl < 0 || sl >= n_used) return false;
                        slot_out = (int)sl;
                        return true;
                    };

                    uint64_t seen_mask = 0;
                    int n_seen = 0;
                    std::vector<const ggml_tensor *> chain_adds;
                    std::vector<const ggml_tensor *> chain_views;
                    chain_adds.reserve((size_t)n_used);
                    chain_views.reserve((size_t)n_used);

                    const ggml_tensor * cur = out;
                    bool chain_ok = true;
                    while (cur != nullptr) {
                        if (cur->op != GGML_OP_ADD || cur->type != GGML_TYPE_F32 || !cur->src[0] || !cur->src[1]) {
                            chain_ok = false;
                            break;
                        }
                        if (cur != out && (cur->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                            chain_ok = false;
                            break;
                        }
                        chain_adds.push_back(cur);
                        int sl0 = -1, sl1 = -1;
                        const bool v0 = match_expert_view(cur->src[0], sl0);
                        const bool v1 = match_expert_view(cur->src[1], sl1);
                        if (v0 && v1) {
                            if (sl0 == sl1 || (seen_mask & (1ULL << sl0)) || (seen_mask & (1ULL << sl1))) {
                                chain_ok = false;
                                break;
                            }
                            seen_mask |= (1ULL << sl0) | (1ULL << sl1);
                            n_seen += 2;
                            chain_views.push_back(cur->src[0]);
                            chain_views.push_back(cur->src[1]);
                            cur = nullptr;
                        } else if (v1) {
                            if (seen_mask & (1ULL << sl1)) { chain_ok = false; break; }
                            seen_mask |= (1ULL << sl1);
                            n_seen += 1;
                            chain_views.push_back(cur->src[1]);
                            cur = cur->src[0];
                        } else if (v0) {
                            if (seen_mask & (1ULL << sl0)) { chain_ok = false; break; }
                            seen_mask |= (1ULL << sl0);
                            n_seen += 1;
                            chain_views.push_back(cur->src[0]);
                            cur = cur->src[1];
                        } else {
                            chain_ok = false;
                            break;
                        }
                        if ((int)chain_adds.size() >= n_used) {
                            chain_ok = false;
                            break;
                        }
                    }
                    const uint64_t expected_mask = (n_used == 64) ? ~0ULL : ((1ULL << n_used) - 1ULL);
                    if (!chain_ok || n_seen != n_used || seen_mask != expected_mask) continue;
                    if ((mm->flags & GGML_TENSOR_FLAG_OUTPUT) || (n_mul->flags & GGML_TENSOR_FLAG_OUTPUT)) continue;

                    const int win_start = std::max(0, i - (int)(4 * n_used + 32));
                    int mm_idx = -1, mul_idx = -1;
                    std::vector<int> inter_add_idxs;
                    inter_add_idxs.reserve(chain_adds.size());
                    for (int j = i - 1; j >= win_start; j--) {
                        const ggml_tensor * nj = cgraph->nodes[j];
                        if (nj == mm && mm_idx < 0) mm_idx = j;
                        if (nj == n_mul && mul_idx < 0) mul_idx = j;
                        for (size_t a = 1; a < chain_adds.size(); a++) {
                            if (nj == chain_adds[a]) {
                                inter_add_idxs.push_back(j);
                                break;
                            }
                        }
                    }
                    if (mm_idx < 0 || mul_idx < 0 || (int)inter_add_idxs.size() != (int)chain_adds.size() - 1) continue;
                    if (pq41_qkv_consumed[mm_idx] || pq41_qkv_consumed[mul_idx]) continue;
                    bool any_consumed = false;
                    for (int idx : inter_add_idxs) {
                        if (pq41_qkv_consumed[idx]) { any_consumed = true; break; }
                    }
                    if (any_consumed) continue;

                    auto is_internal = [&](const ggml_tensor * t) -> bool {
                        if (t == mm || t == n_mul) return true;
                        for (size_t a = 1; a < chain_adds.size(); a++) {
                            if (t == chain_adds[a]) return true;
                        }
                        for (const ggml_tensor * v : chain_views) {
                            if (t == v) return true;
                        }
                        return false;
                    };
                    auto is_in_group = [&](const ggml_tensor * t) -> bool {
                        return t == out || is_internal(t);
                    };

                    bool safe = !ranges_overlap(out, mm->src[1]) &&
                                !ranges_overlap(out, mm->src[2]) &&
                                !ranges_overlap(out, weights);
                    for (int j = mm_idx + 1; j < cgraph->n_nodes && safe; j++) {
                        const ggml_tensor * n = cgraph->nodes[j];
                        if (is_in_group(n)) continue;
                        for (int s = 0; s < GGML_MAX_SRC; s++) {
                            if (n->src[s] && is_internal(n->src[s])) { safe = false; break; }
                        }
                        if (n->view_src && is_internal(n->view_src)) { safe = false; }
                        if (j < i && !ggml_cuda_is_view_or_noop(n)) {
                            if (ranges_overlap(n, mm->src[1]) || ranges_overlap(n, mm->src[2]) || ranges_overlap(n, weights)) {
                                safe = false;
                            }
                        }
                    }
                    if (!safe) continue;

                    pq42_down_sum_mm[i]        = mm_idx;
                    pq42_down_sum_w[i]         = weights;
                    pq41_qkv_consumed[mm_idx]  = true;
                    pq41_qkv_consumed[mul_idx] = true;
                    for (int idx : inter_add_idxs) {
                        pq41_qkv_consumed[idx] = true;
                    }
                }
            }

            if (!pq41_qkv_fuse_disabled) {
                auto ranges_overlap = [](const ggml_tensor * a, const ggml_tensor * b) -> bool {
                    if (!a || !b || !a->data || !b->data) return false;
                    const uintptr_t a0 = (uintptr_t) a->data;
                    const uintptr_t a1 = a0 + ggml_nbytes(a);
                    const uintptr_t b0 = (uintptr_t) b->data;
                    const uintptr_t b1 = b0 + ggml_nbytes(b);
                    return a0 < b1 && b0 < a1;
                };
                auto qkv_partner_safe = [&](int i_q, int j_p, const ggml_tensor * n_q, const ggml_tensor * n_other, const ggml_tensor * n_p) -> bool {
                    if (ranges_overlap(n_p, n_q) || ranges_overlap(n_p, n_q->src[1])) return false;
                    if (n_other && ranges_overlap(n_p, n_other)) return false;
                    for (int m = i_q + 1; m < j_p; m++) {
                        const ggml_tensor * nm = cgraph->nodes[m];
                        if (!ggml_cuda_is_view_or_noop(nm) && ranges_overlap(nm, n_p)) return false;
                        for (int s = 0; s < GGML_MAX_SRC; s++) {
                            if (nm->src[s] && ranges_overlap(nm->src[s], n_p)) return false;
                        }
                    }
                    return true;
                };
                for (int i = 0; i < cgraph->n_nodes; i++) {
                    ggml_tensor * n_q = cgraph->nodes[i];
                    if (n_q->op != GGML_OP_MUL_MAT)                              continue;
                    if (!n_q->src[0] || (n_q->src[0]->type != GGML_TYPE_PQ4_1 && n_q->src[0]->type != GGML_TYPE_PQ4_2)) continue;
                    if (n_q->src[0]->buffer && ggml_backend_buft_is_cuda_split(n_q->src[0]->buffer->buft)) continue;
                    if (!n_q->src[1] || n_q->src[1]->type != GGML_TYPE_F32)      continue;
                    const int64_t nt_q = n_q->src[1]->ne[1];
                    if (nt_q < 1 || nt_q > 5)                                    continue;
                    if (n_q->src[1]->ne[2] != 1 || n_q->src[1]->ne[3] != 1)      continue;
                    if (n_q->src[0]->ne[2] != 1 || n_q->src[0]->ne[3] != 1)      continue;
                    if (n_q->ne[1] != nt_q || n_q->ne[2] != 1 || n_q->ne[3] != 1) continue;
                    if (n_q->src[2])                                             continue;
                    if (pq41_qkv_consumed[i])                                    continue;
                    if (pq41_ffn_geglu_gate[i] >= 0)                             continue;  // claimed by FFN+GEGLU
                    // Leave Qwen4Exp HC down (MUL_MAT + SCALE + SILU) for the dedicated HC down+silu+inject fusion.
                    if (i + 2 < cgraph->n_nodes &&
                        cgraph->nodes[i + 1]->op == GGML_OP_SCALE &&
                        cgraph->nodes[i + 1]->src[0] == n_q &&
                        cgraph->nodes[i + 2]->op == GGML_OP_UNARY &&
                        ggml_get_unary_op(cgraph->nodes[i + 2]) == GGML_UNARY_OP_SILU &&
                        cgraph->nodes[i + 2]->src[0] == cgraph->nodes[i + 1])    continue;

                    constexpr int LOOKAHEAD = 32;
                    int j_k = -1, j_v = -1;
                    const int window_end = std::min(cgraph->n_nodes, i + 1 + LOOKAHEAD);
                    for (int j = i + 1; j < window_end; j++) {
                        ggml_tensor * nn = cgraph->nodes[j];
                        if (pq41_qkv_consumed[j])                                continue;
                        if (nn->op != GGML_OP_MUL_MAT)                           continue;
                        if (!nn->src[0] || nn->src[0]->type != n_q->src[0]->type) continue;
                        if (nn->src[0]->buffer && ggml_backend_buft_is_cuda_split(nn->src[0]->buffer->buft)) continue;
                        if (nn->src[1] != n_q->src[1])                           continue;
                        if (nn->src[2])                                          continue;
                        if (nn->src[0]->ne[0] != n_q->src[0]->ne[0])             continue;
                        if (nn->src[0]->ne[2] != 1 || nn->src[0]->ne[3] != 1)    continue;
                        if (nn->ne[1] != nt_q || nn->ne[2] != 1 || nn->ne[3] != 1) continue;
                        if (j_k < 0) {
                            if (qkv_partner_safe(i, j, n_q, nullptr, nn)) {
                                j_k = j;
                            }
                        } else if (j_v < 0) {
                            if (qkv_partner_safe(i, j, n_q, cgraph->nodes[j_k], nn)) {
                                j_v = j;
                            }
                            break;
                        }
                    }
                    if (j_k < 0) continue;  // no partner at all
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
#ifdef USE_CUDA_GRAPH
                // fused nodes are skipped together, so a cut never splits a fusion
                // a concurrent region must join before its capture can end
                if (use_cuda_graph && chunk_size > 0 && i >= chunk_end && !is_concurrent_event_active && !ggml_cuda_internal_async_open(*cuda_ctx)) {
                    all_updates_in_place = ggml_cuda_graph_launch_chunk(cuda_ctx, graph, n_chunks++) && all_updates_in_place;
                    ggml_cuda_pq4_2_moe_cache_invalidate(cuda_ctx->device);
                    CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
                    cuda_ctx->in_graph_capture = true;
                    chunk_end = i + chunk_size;
                }
#endif // USE_CUDA_GRAPH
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

                prev_i = i;

                if (ggml_cuda_is_view_or_noop(node)) {
                    continue;
                }

                if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    continue;
                }

                ggml_cuda_internal_async_join(*cuda_ctx, node);

                if (!ggml_cuda_fusion_disabled()) {
                    if (node->op == GGML_OP_RMS_NORM && i + 2 < cgraph->n_nodes &&
                        cgraph->nodes[i + 1]->op == GGML_OP_VIEW &&
                        cgraph->nodes[i + 2]->op == GGML_OP_SET_ROWS) {
                        static const ggml_op ops3[3] = { GGML_OP_RMS_NORM, GGML_OP_VIEW, GGML_OP_SET_ROWS };
                        const int out3 = i + 2;
                        if (ggml_can_fuse_subgraph(cgraph, i, 3, ops3, &out3, 1) &&
                            ggml_cuda_should_fuse_rms_norm_set_rows(cgraph->nodes[i], cgraph->nodes[i + 1], cgraph->nodes[i + 2])) {
                            ggml_cuda_op_rms_norm_fused_set_rows(*cuda_ctx, cgraph->nodes[i], cgraph->nodes[i + 2]);
                            i += 2;
                            continue;
                        }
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
                                    !ggml_cuda_tensors_overlap_safe(fq_dst, pr) &&
                                    !ggml_cuda_tensors_overlap_safe(fq_dst, pl) &&
                                    !ggml_cuda_tensors_overlap_safe(fq_dst, fq_pre_scale) &&
                                    !ggml_cuda_tensors_overlap_safe(fq_dst, fq_ost_scale) &&
                                    (fq_dst->data == fq_x_in->data || !ggml_cuda_tensors_overlap_safe(fq_dst, fq_x_in));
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

                    // Fused Qwen4Exp HC down (BF16/F16/Q8_0/PQ4_1/PQ4_2) + scale + SiLU (+ optional inject projection)
                    if (node->op == GGML_OP_MUL_MAT &&
                        (node->src[0]->type == GGML_TYPE_BF16 || node->src[0]->type == GGML_TYPE_F16 ||
                         node->src[0]->type == GGML_TYPE_Q8_0 || node->src[0]->type == GGML_TYPE_PQ4_1 ||
                         node->src[0]->type == GGML_TYPE_PQ4_2) &&
                        node->src[1]->ne[1] <= 8 && i + 2 < cgraph->n_nodes &&
                        cgraph->nodes[i + 1]->op == GGML_OP_SCALE &&
                        cgraph->nodes[i + 2]->op == GGML_OP_UNARY &&
                        ggml_get_unary_op(cgraph->nodes[i + 2]) == GGML_UNARY_OP_SILU) {
                        const bool is_pq41_dn = (node->src[0]->type == GGML_TYPE_PQ4_1);
                        const bool is_pq42_dn = (node->src[0]->type == GGML_TYPE_PQ4_2);
                        bool fused_down = false;
                        if (i + 3 < cgraph->n_nodes &&
                            cgraph->nodes[i + 3]->op == GGML_OP_MUL_MAT &&
                            (is_pq42_dn
                                ? (cgraph->nodes[i + 3]->src[0]->type == GGML_TYPE_PQ4_2)
                                : is_pq41_dn
                                    ? (cgraph->nodes[i + 3]->src[0]->type == GGML_TYPE_PQ4_1)
                                    : (cgraph->nodes[i + 3]->src[0]->type == GGML_TYPE_BF16 ||
                                       cgraph->nodes[i + 3]->src[0]->type == GGML_TYPE_F16 ||
                                       cgraph->nodes[i + 3]->src[0]->type == GGML_TYPE_Q8_0)) &&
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
                                    (is_pq42_dn
                                        ? ggml_cuda_op_q4x_hc_down_silu_inject_pq4_2(
                                            *cuda_ctx, mm_dn->src[0], mm_dn->src[1],
                                            ggml_get_op_params_f32(sc, 0), silu,
                                            mm_ij->src[0], mm_ij)
                                        : is_pq41_dn
                                            ? ggml_cuda_op_q4x_hc_down_silu_inject_pq4_1(
                                                *cuda_ctx, mm_dn->src[0], mm_dn->src[1],
                                                ggml_get_op_params_f32(sc, 0), silu,
                                                mm_ij->src[0], mm_ij)
                                            : ggml_cuda_op_q4x_hc_down_silu_inject_bf16(
                                                *cuda_ctx, mm_dn->src[0], mm_dn->src[1],
                                                ggml_get_op_params_f32(sc, 0), silu,
                                                mm_ij->src[0], mm_ij))) {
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
                                (is_pq42_dn
                                    ? ggml_cuda_op_q4x_hc_down_silu_inject_pq4_2(
                                        *cuda_ctx, mm_dn->src[0], mm_dn->src[1],
                                        ggml_get_op_params_f32(sc, 0), silu,
                                        nullptr, nullptr)
                                    : is_pq41_dn
                                        ? ggml_cuda_op_q4x_hc_down_silu_inject_pq4_1(
                                            *cuda_ctx, mm_dn->src[0], mm_dn->src[1],
                                            ggml_get_op_params_f32(sc, 0), silu,
                                            nullptr, nullptr)
                                        : ggml_cuda_op_q4x_hc_down_silu_inject_bf16(
                                            *cuda_ctx, mm_dn->src[0], mm_dn->src[1],
                                            ggml_get_op_params_f32(sc, 0), silu,
                                            nullptr, nullptr))) {
                                i += 2;
                                continue;
                            }
                        }
                    }

                    // Fused Qwen4Exp HC up (BF16/F16/Q8_0/PQ4_1/PQ4_2) + SIGMOID + MUL(xn, gate) + RESHAPE + DSV4_MOE_WSUM
                    if (node->op == GGML_OP_MUL_MAT &&
                        (node->src[0]->type == GGML_TYPE_BF16 || node->src[0]->type == GGML_TYPE_F16 ||
                         node->src[0]->type == GGML_TYPE_Q8_0 || node->src[0]->type == GGML_TYPE_PQ4_1 ||
                         node->src[0]->type == GGML_TYPE_PQ4_2) &&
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
                                const bool ok_up = (mm_up->src[0]->type == GGML_TYPE_PQ4_2)
                                    ? ggml_cuda_op_q4x_hc_up_gate_mean_pq4_2(
                                        *cuda_ctx, mm_up->src[0], mm_up->src[1], xn, wsum->src[1], wsum)
                                    : (mm_up->src[0]->type == GGML_TYPE_PQ4_1)
                                        ? ggml_cuda_op_q4x_hc_up_gate_mean_pq4_1(
                                            *cuda_ctx, mm_up->src[0], mm_up->src[1], xn, wsum->src[1], wsum)
                                        : ggml_cuda_op_q4x_hc_up_gate_mean_bf16(
                                            *cuda_ctx, mm_up->src[0], mm_up->src[1], xn, wsum->src[1], wsum);
                                if (ok_up) {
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
                            if (ggml_cuda_tensors_overlap_safe(out_t, node->src[0]) ||
                                ggml_cuda_tensors_overlap_safe(out_t, node->src[1]) ||
                                ggml_cuda_tensors_overlap_safe(out_t, node->src[2]) ||
                                ggml_cuda_tensors_overlap_safe(out_t, node->src[3]) ||
                                ggml_cuda_tensors_overlap_safe(out_t, node->src[4])) {
                                return false;
                            }
                            if (node->src[5] && ggml_cuda_tensors_overlap_safe(out_t, node->src[5])) {
                                return false;
                            }
                            if (node->src[6] && ggml_cuda_tensors_overlap_safe(out_t, node->src[6])) {
                                return false;
                            }
                            if (csr_n && (ggml_cuda_tensors_overlap_safe(out_t, csr_n->src[0]) ||
                                          ggml_cuda_tensors_overlap_safe(out_t, csr_n->src[1]) ||
                                          ggml_cuda_tensors_overlap_safe(out_t, csr_n->src[2]))) {
                                return false;
                            }
                            if (bias_w && ggml_cuda_tensors_overlap_safe(out_t, bias_w)) {
                                return false;
                            }
                            if (se_ids_t && ggml_cuda_tensors_overlap_safe(out_t, se_ids_t)) {
                                return false;
                            }
                            if (se_w_t && ggml_cuda_tensors_overlap_safe(out_t, se_w_t)) {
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
                                    (out_se->data == y_low->data || !ggml_cuda_tensors_overlap_safe(out_se, y_low)) &&
                                    (out_se->data == y_se->data  || !ggml_cuda_tensors_overlap_safe(out_se, y_se)) &&
                                    !ggml_cuda_tensors_overlap_safe(out_se, se_mask->src[0]) &&
                                    !ggml_cuda_tensors_overlap_safe(out_se, se_mask->src[1]);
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
                                !ggml_cuda_tensors_overlap_safe(out_q, q_proj) &&
                                !ggml_cuda_tensors_overlap_safe(out_q, k_proj) &&
                                !ggml_cuda_tensors_overlap_safe(out_q, h_grp) &&
                                !ggml_cuda_tensors_overlap_safe(out_k, q_proj) &&
                                !ggml_cuda_tensors_overlap_safe(out_k, k_proj) &&
                                !ggml_cuda_tensors_overlap_safe(out_k, h_grp) &&
                                !ggml_cuda_tensors_overlap_safe(out_q, out_k);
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
                                (sc->data == a->data || !ggml_cuda_tensors_overlap_safe(sc, a)) &&
                                (sc->data == b->data || !ggml_cuda_tensors_overlap_safe(sc, b))) {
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
                                !ggml_cuda_tensors_overlap_safe(dst_n, pad_in);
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
                                !ggml_cuda_tensors_overlap_safe(dst_n, h_dw);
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
                                !ggml_cuda_tensors_overlap_safe(dst_n, h_dw);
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
                            if (!ggml_is_contiguous(w) || !ggml_is_contiguous(x)) {
                                return false;
                            }
                            if (w->ne[2] != 1 || w->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1 ||
                                (w->ne[0] & 3) != 0 || w->ne[1] > 512 || x->ne[1] > 32 ||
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
                                        !ggml_cuda_tensors_overlap_safe(out, mm->src[1]) &&
                                        (out->data == prev_h->data || !ggml_cuda_tensors_overlap_safe(out, prev_h))) {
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
                                    !ggml_cuda_tensors_overlap_safe(out, mm->src[1])) {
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
                                    n_vc->src[1] == n_mul && n_vd->src[1] == n_mul;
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
                                    x->ne[1] <= 32 && x->ne[2] == 1 && x->ne[3] == 1 &&
                                    ggml_get_unary_op(n_g1) == GGML_UNARY_OP_GELU_ERF &&
                                    ggml_get_unary_op(n_g2) == GGML_UNARY_OP_GELU_ERF &&
                                    norm_w->type == GGML_TYPE_F32 && ggml_is_contiguous(norm_w) && norm_w->ne[0] == d && norm_w->ne[1] == 1 &&
                                    fc1->type == GGML_TYPE_F32 && ggml_is_contiguous(fc1) && fc1->ne[0] == d && fc1->ne[1] == d && fc1->ne[2] == 1 &&
                                    fc1_b->type == GGML_TYPE_F32 && ggml_is_contiguous(fc1_b) && fc1_b->ne[0] == d && fc1_b->ne[1] == 1 &&
                                    fc2->type == GGML_TYPE_F32 && ggml_is_contiguous(fc2) && fc2->ne[0] == d && fc2->ne[1] == d && fc2->ne[2] == 1 &&
                                    fc2_b->type == GGML_TYPE_F32 && ggml_is_contiguous(fc2_b) && fc2_b->ne[0] == d && fc2_b->ne[1] == 1 &&
                                    out_w->type == GGML_TYPE_F32 && ggml_is_contiguous(out_w) && out_w->ne[0] == d && out_w->ne[2] == 1 &&
                                    bal_b->type == GGML_TYPE_F32 && ggml_is_contiguous(bal_b) && bal_b->ne[0] == n_out_c && bal_b->ne[1] == 1 &&
                                    ((((uintptr_t) fc1->data)   & 15) == 0) &&
                                    ((((uintptr_t) fc2->data)   & 15) == 0) &&
                                    ((((uintptr_t) out_w->data) & 15) == 0) &&
                                    !ggml_cuda_tensors_overlap_safe(out_w_t, x) &&
                                    !ggml_cuda_tensors_overlap_safe(out_i_t, x) &&
                                    !ggml_cuda_tensors_overlap_safe(out_w_t, out_i_t);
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
                                ((((uintptr_t) fc1->data)   & 15) == 0) &&
                                ((((uintptr_t) fc2->data)   & 15) == 0) &&
                                ((((uintptr_t) out_w->data) & 15) == 0) &&
                                !ggml_cuda_tensors_overlap_safe(n_out, x);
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
                                !ggml_cuda_tensors_overlap_safe(u, b) &&
                                (u->data == x->data || !ggml_cuda_tensors_overlap_safe(u, x))) {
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
                                    !ggml_cuda_tensors_overlap_safe(add, b) &&
                                    (add->data == a->data || !ggml_cuda_tensors_overlap_safe(add, a)) &&
                                    (add->data == c->data || !ggml_cuda_tensors_overlap_safe(add, c)) &&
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
                                if (wsum->src[0] == mm_dn && wsum->src[1] != nullptr && wsum->src[2] == nullptr &&
                                    !ggml_cuda_tensors_overlap_safe(wsum, mm_dn->src[0]) &&
                                    !ggml_cuda_tensors_overlap_safe(wsum, mm_dn->src[1]) &&
                                    !ggml_cuda_tensors_overlap_safe(wsum, mm_dn->src[2]) &&
                                    !ggml_cuda_tensors_overlap_safe(wsum, wsum->src[1]) &&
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
                                    if (
                                        ggml_can_fuse_subgraph(cgraph, i, total_nodes, ops_leg, &out_leg, 1) &&
                                        !ggml_cuda_tensors_overlap_safe(dst_leg, node->src[0]) &&
                                        !ggml_cuda_tensors_overlap_safe(dst_leg, node->src[1]) &&
                                        !ggml_cuda_tensors_overlap_safe(dst_leg, node->src[2]) &&
                                        !ggml_cuda_tensors_overlap_safe(dst_leg, w_t) &&
                                        ggml_cuda_op_monomoe_down_wsum(*cuda_ctx, node, w_t, dst_leg)) {
                                        cuda_ctx->invalidate_q8_1_if_overlaps(dst_leg);
                                        i += total_nodes - 1;
                                        continue;
                                    }
                                }
                            }
                        }
                    }

                }

                bool node_uses_split = false;
                for (int j = i; j < std::min(cgraph->n_nodes, i + 8) && !node_uses_split; ++j) {
                    const ggml_tensor * cand = cgraph->nodes[j];
                    for (int s = 0; s < GGML_MAX_SRC; ++s) {
                        if (cand->src[s] && cand->src[s]->buffer && ggml_backend_buft_is_cuda_split(cand->src[s]->buffer->buft)) {
                            node_uses_split = true;
                            break;
                        }
                    }
                }
                int nodes_to_skip = (ggml_cuda_fusion_disabled() || node_uses_split) ? 0 : ggml_cuda_try_fuse(cuda_ctx, cgraph, i);

                // only the first node of a fused group can join
                for (int j = i + 1; j <= i + nodes_to_skip; ++j) {
                    GGML_ASSERT(!ggml_cuda_internal_async_reads(*cuda_ctx, cgraph->nodes[j]));
                }

                if (nodes_to_skip != 0) {
#ifdef GGML_CUDA_DEBUG
                    const int last_fused = i + nodes_to_skip;
                    GGML_LOG_INFO("nodes_fused: %d, first: %s (%s), last: %s (%s)\n",
                            nodes_to_skip + 1, ggml_op_name(node->op), node->name,
                            ggml_op_name(cgraph->nodes[last_fused]->op), cgraph->nodes[last_fused]->name);
#endif
                    i += nodes_to_skip;
                    continue;
                }

                if (!ggml_cuda_fusion_disabled()) {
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
                                if (
                                    !ggml_cuda_tensors_overlap_safe(glu, gate_n->src[0]) &&
                                    !ggml_cuda_tensors_overlap_safe(glu, up_n->src[0]) &&
                                    !ggml_cuda_tensors_overlap_safe(glu, gate_n->src[1]) &&
                                    !ggml_cuda_tensors_overlap_safe(glu, gate_n->src[2]) &&
                                    !ggml_cuda_tensors_overlap_safe(glu, up_n->src[1]) &&
                                    !ggml_cuda_tensors_overlap_safe(glu, up_n->src[2]) &&
                                    ggml_cuda_op_monomoe_gate_up_swiglu(*cuda_ctx, gate_n, up_n, glu)) {
                                    cuda_ctx->invalidate_q8_1_if_overlaps(glu);
                                    i += 2;
                                    continue;
                                }
                            }
                        }
                    }


                    if (ggml_can_fuse(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_ADD })) {
                        ggml_tensor * mm_node   = cgraph->nodes[i];
                        ggml_tensor * bias_node = cgraph->nodes[i + 1];
                        ggml_tensor * bias_tensor = nullptr;
                        if (bias_node->src[0] == mm_node) {
                            bias_tensor = bias_node->src[1];
                        } else if (bias_node->src[1] == mm_node) {
                            bias_tensor = bias_node->src[0];
                        }
                        if (bias_tensor != nullptr &&
                            !ggml_are_same_shape(bias_node->src[0], bias_node->src[1]) &&
                            ggml_cuda_try_fuse_mul_mat_blaslt_bias(*cuda_ctx, mm_node, bias_node, bias_tensor)) {
                            i += 1;
                            continue;
                        }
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

                }
#ifndef NDEBUG
                // On integrated GPUs (APUs, e.g. RDNA3.5) the scheduler may place a
                // node's output on the host-visible buffer, which the compute path
                // handles. Allow that here, mirroring the src-tensor check below.
                assert(node->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                       (integrated && ggml_backend_buft_is_cuda_host(node->buffer->buft)));
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    if (node->src[j] != nullptr) {
                        assert(node->src[j]->buffer);
                        assert(node->src[j]->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                               ggml_backend_buft_is_cuda_split(node->src[j]->buffer->buft) ||
                               (integrated && ggml_backend_buft_is_cuda_host(node->src[j]->buffer->buft)));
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
                    const bool ffn_geglu_ok = (n_gate->src[0]->type == GGML_TYPE_PQ4_2)
                        ? ggml_cuda_mul_mat_pq4_2_ffn_geglu(*cuda_ctx, n_gate, n_up, glu)
                        : ggml_cuda_mul_mat_pq4_1_ffn_geglu(*cuda_ctx, n_gate, n_up, glu);
                    if (ffn_geglu_ok) {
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

                // PQ4_1 MoE/dense FFN+SWIGLU fusion: dispatched at the GLU node's own
                // position so glu->data is guaranteed live without allocator pinning.
                if (pq41_swiglu_gate[i] >= 0) {
                    ggml_tensor * n_gate = cgraph->nodes[pq41_swiglu_gate[i]];
                    ggml_tensor * n_up   = cgraph->nodes[pq41_swiglu_up[i]];
                    const bool is_pq42 = (n_gate->src[0]->type == GGML_TYPE_PQ4_2);
                    const bool fused_ok = (n_gate->op == GGML_OP_MUL_MAT_ID)
                        ? (is_pq42 ? ggml_cuda_mul_mat_id_pq4_2_swiglu(*cuda_ctx, n_gate, n_up, node)
                                   : ggml_cuda_mul_mat_id_pq4_1_swiglu(*cuda_ctx, n_gate, n_up, node))
                        : (is_pq42 ? ggml_cuda_mul_mat_pq4_2_ffn_geglu(*cuda_ctx, n_gate, n_up, node)
                                   : ggml_cuda_mul_mat_pq4_1_ffn_geglu(*cuda_ctx, n_gate, n_up, node));
                    if (fused_ok) {
                        if (!is_concurrent_event_active) {
                            try_launch_concurrent_event(node);
                        }
                        prev_i = i;
                        continue;
                    }
                    // Fallback: run gate and up before letting the GLU node execute.
                    GGML_ASSERT(ggml_cuda_compute_forward(*cuda_ctx, n_gate));
                    GGML_ASSERT(ggml_cuda_compute_forward(*cuda_ctx, n_up));
                }

                // PQ4_1 MoE down-projection + DSV4_MOE_WSUM fusion.
                if (pq41_down_wsum_mm[i] >= 0) {
                    ggml_tensor * n_down = cgraph->nodes[pq41_down_wsum_mm[i]];
                    const bool wsum_ok = (n_down->src[0]->type == GGML_TYPE_PQ4_2)
                        ? ggml_cuda_mul_mat_id_pq4_2_wsum(*cuda_ctx, n_down, node)
                        : ggml_cuda_mul_mat_id_pq4_1_wsum(*cuda_ctx, n_down, node);
                    if (wsum_ok) {
                        if (!is_concurrent_event_active) {
                            try_launch_concurrent_event(node);
                        }
                        prev_i = i;
                        continue;
                    }
                    GGML_ASSERT(ggml_cuda_compute_forward(*cuda_ctx, n_down));
                }

                if (pq42_down_sum_mm[i] >= 0) {
                    ggml_tensor * n_down = cgraph->nodes[pq42_down_sum_mm[i]];
                    const bool wsum_ok = ggml_cuda_mul_mat_id_pq4_2_wsum_ext(*cuda_ctx, n_down, pq42_down_sum_w[i], node);
                    GGML_ASSERT(wsum_ok);
                    if (!is_concurrent_event_active) {
                        try_launch_concurrent_event(node);
                    }
                    prev_i = i;
                    continue;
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
                    const bool qkv_ok = (node->src[0]->type == GGML_TYPE_PQ4_2)
                        ? ggml_cuda_mul_mat_pq4_2_qkv(*cuda_ctx, node, n_k, n_v)
                        : ggml_cuda_mul_mat_pq4_1_qkv(*cuda_ctx, node, n_k, n_v);
                    if (qkv_ok) {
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

            ggml_cuda_internal_async_join(*cuda_ctx, nullptr);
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
        if (use_cuda_graph && cuda_graph_update_required) { // End CUDA graph capture
            all_updates_in_place = ggml_cuda_graph_launch_chunk(cuda_ctx, graph, n_chunks++) && all_updates_in_place;
            cuda_ctx->in_graph_capture = false;
            cuda_ctx->invalidate_q8_1_cache();

            // drop the chunks left over from a longer graph
            for (size_t i = n_chunks; i < graph->instances.size(); ++i) {
                CUDA_CHECK(cudaGraphExecDestroy(graph->instances[i]));
            }
            graph->instances.resize(n_chunks);
            if (all_updates_in_place) {
                graph->consec_prop_changes = 0;
            } else {
                ++graph->consec_prop_changes;
            }
            graph_evaluated_or_captured = true; // CUDA graph has been captured

            {
                std::lock_guard<std::mutex> lock(ggml_cuda_lock);
                if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
                    ggml_cuda_lock_cv.notify_all();
                }
            }
        } else {
            graph_evaluated_or_captured = true; // ggml graph has been directly evaluated
        }
    }

    if (use_cuda_graph && !cuda_graph_update_required) {
        // the chunks were launched during capture, otherwise launch them here
        for (cudaGraphExec_t instance : graph->instances) {
            CUDA_CHECK(cudaGraphLaunch(instance, cuda_ctx->stream()));
        }
#else
        GGML_UNUSED(graph);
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

static bool ggml_cuda_graph_set_enabled(ggml_backend_cuda_context * cuda_ctx, ggml_cuda_graph * graph) {
    if (graph->instances.empty()) {
        if (ggml_cuda_info().devices[cuda_ctx->device].cc < GGML_CUDA_CC_VOLTA) {
            if (!graph->disable_due_to_gpu_arch && ggml_cuda_graph_debug_enabled()) {
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to GPU architecture\n", __func__);
            }
            graph->disable_due_to_gpu_arch = true;
        }
    }

    return graph->is_enabled();
}

static bool ggml_cuda_graph_set_enabled(ggml_backend_cuda_context * cuda_ctx, const ggml_cuda_graph_key & graph_key) {
    return ggml_cuda_graph_set_enabled(cuda_ctx, cuda_ctx->cuda_graph(graph_key));
}
#endif // USE_CUDA_GRAPH

static enum ggml_status ggml_backend_cuda_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    ggml_cuda_set_device(cuda_ctx->device);

    bool use_cuda_graph             = false;
    bool cuda_graph_update_required = false;
    ggml_cuda_graph * graph         = nullptr;

#ifdef USE_CUDA_GRAPH
    const ggml_cuda_graph_key graph_key = ggml_cuda_graph_get_key(cgraph);
    graph = cuda_ctx->cuda_graph(graph_key);

    if (ggml_cuda_graph_set_enabled(cuda_ctx, graph)) {
        // graph->uid is set only for a compatible graph (see ggml_cuda_graph_update_required), so a reused graph needs no new check
        const bool graph_reused     = cgraph->uid != 0 && cgraph->uid == graph->uid;
        const bool graph_compatible = graph_reused || ggml_cuda_graph_check_compability(cgraph);
        if (graph_compatible) {
            const bool had_prev_props     = !graph->node_props.empty();
            const bool properties_changed = ggml_cuda_graph_update_required(graph, cgraph);

            if (!graph->warmup_complete) {
                // Warmup: capture once a second identical call succeeds, or after 2 eager warmup
                // calls of the same structural graph key (handles high-batch N>=128 where n_kv
                // advances every 1-2 steps so properties_changed is true on consecutive steps).
                if (!properties_changed || (had_prev_props && ++graph->consec_prop_changes >= 2)) {
                    graph->warmup_complete = true;
                    graph->consec_prop_changes = 0;
                    if (ggml_cuda_graph_debug_enabled()) {
                        GGML_LOG_DEBUG("%s: CUDA graph warmup complete\n", __func__);
                    }
                    use_cuda_graph = true;
                    cuda_graph_update_required = true;
                }
                // else: first call or warmup in progress - execute directly (use_cuda_graph stays false)
            } else {
                // Post-warmup: normal CUDA graph operation.
                // On KV-size or buffer-pointer shifts within the same structural graph key, perform
                // an immediate in-place cudaGraphExecUpdate (~100 us). consec_prop_changes only
                // increments when cudaGraphExecUpdate actually fails and forces re-instantiation;
                // reset warmup only after 4 consecutive update failures.
                if (properties_changed) {
                    if (graph->instances.empty() || graph->consec_prop_changes < 4) {
                        use_cuda_graph = true;
                        cuda_graph_update_required = true;
                        if (ggml_cuda_graph_debug_enabled()) {
                            GGML_LOG_DEBUG("%s: CUDA graph in-place exec update on property change (fails=%d)\n", __func__, graph->consec_prop_changes);
                        }
                    } else {
                        graph->consec_prop_changes = 0;
                        graph->warmup_complete = false;
                        if (ggml_cuda_graph_debug_enabled()) {
                            GGML_LOG_DEBUG("%s: CUDA graph warmup reset after repeated update failures\n", __func__);
                        }
                    }
                } else {
                    graph->consec_prop_changes = 0;
                    use_cuda_graph = true;
                    cuda_graph_update_required = graph->instances.empty();
                }
            }
        }
    }
#endif // USE_CUDA_GRAPH

    // Graph-scoped shared ids grouping cache for PQ4_2 DP4A TILE_N=8 MoE (allocated before CUDA graph capture).
    size_t pq42_max_ws_ints    = 0;
    size_t pq42_max_tile_bytes = 0;
    if (!use_cuda_graph || cuda_graph_update_required) {
        for (int i = 0; i < cgraph->n_nodes; i++) {
            const ggml_tensor * n = cgraph->nodes[i];
            if (n->op == GGML_OP_MUL_MAT_ID && n->src[0] && n->src[0]->type == GGML_TYPE_PQ4_2 && n->src[2]) {
                const int64_t n_experts = n->src[0]->ne[2];
                const int64_t n_used    = n->src[2]->ne[0];
                const int64_t n_tok     = n->ne[2];
                const int64_t n_pairs   = n_used * n_tok;
                if (n_tok >= 8 && n_experts > 0 && n_pairs > 0 && ((n_pairs + n_experts - 1) / n_experts) <= 8) {
                    const size_t  ws_ints = (size_t)(3 * n_experts + 4) + (size_t)(4 * n_pairs);
                    const int64_t k_max   = std::min<int64_t>(n_experts, n_pairs);
                    const size_t  ntiles  = (size_t)std::max<int64_t>(1, k_max + (n_pairs - k_max) / 8);
                    pq42_max_ws_ints      = std::max(pq42_max_ws_ints, ws_ints);
                    pq42_max_tile_bytes   = std::max(pq42_max_tile_bytes, ntiles * 4 * sizeof(int32_t));
                }
            }
        }
    }
    ggml_cuda_pool_alloc<int32_t>   pq42_moe_ws_cache(cuda_ctx->pool(cuda_ctx->device));
    ggml_cuda_pool_alloc<char>      pq42_moe_tiles_cache(cuda_ctx->pool(cuda_ctx->device));
    ggml_cuda_pq4_2_moe_cache_guard pq42_moe_cache_guard;
    if (pq42_max_ws_ints > 0 && pq42_max_tile_bytes > 0) {
        int32_t * ws_ptr    = pq42_moe_ws_cache.alloc(pq42_max_ws_ints);
        char    * tiles_ptr = pq42_moe_tiles_cache.alloc(pq42_max_tile_bytes);
        pq42_moe_cache_guard.activate(cuda_ctx->device, ws_ptr, pq42_max_ws_ints, tiles_ptr, pq42_max_tile_bytes);
    }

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

    ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, cuda_graph_update_required, graph);

    // [TAG_CONVERT_SCRATCH]
    cuda_ctx->convert_scratch_clear();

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

static void ggml_backend_cuda_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    static bool enable_graph_optimization = [] {
        const char * env     = getenv("GGML_CUDA_GRAPH_OPT");
        return env != nullptr && atoi(env) == 1;
    }();

    if (!ggml_cuda_fusion_disabled()) {
        // add alloc deps for performance positive fusions. This may increase the overall compute buffer size.
        // TODO: consolidate fusion paths in graph_optimize and graph_compute
        ggml_cuda_fusion_add_alloc_deps(cuda_ctx, cgraph, params);

        // the concurrent-stream reordering can move the matmuls past the end of the scratch lifetime
        if (!enable_graph_optimization) {
            ggml_cuda_convert_add_scratch(cgraph, params);
        }
    }

#ifdef USE_CUDA_GRAPH
    const ggml_cuda_graph_key graph_key = ggml_cuda_graph_get_key(cgraph);
    const bool use_cuda_graph = ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);
#else
    const bool use_cuda_graph = false;
    GGML_UNUSED(cuda_ctx);
    GGML_UNUSED(cgraph);
#endif

    if (!enable_graph_optimization) {
        return;
    }

    ggml_cuda_stream_context & stream_context = cuda_ctx->stream_context();
    stream_context.reset();

    if (!use_cuda_graph) {
        return;
    }

    ggml_cuda_set_device(cuda_ctx->device);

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
    /* .set_tensor_2d_async     = */ ggml_backend_cuda_set_tensor_2d_async,
    /* .get_tensor_2d_async     = */ ggml_backend_cuda_get_tensor_2d_async,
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

static std::string ggml_cuda_device_description(int device) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(device)));

    const ggml_cuda_device_info & info = ggml_cuda_info();
    std::string description = prop.name;
    if (info.device_count > info.physical_device_count) {
        description += " (dev p" + std::to_string(info.devices[device].physical_device) +
                       "/v" + std::to_string(info.devices[device].virtual_index) + ")";
    }
    return description;
}

void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size) {
    snprintf(description, description_size, "%s", ggml_cuda_device_description(device).c_str());
}

static int ggml_cuda_physical_device_share_count(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_share_count;
}

void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total) {
    ggml_cuda_set_device(device);

    CUDA_CHECK(cudaMemGetInfo(free, total));

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(device);
    *free  /= share_count;
    *total /= share_count;
}

bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size) {
    if (!ggml_cuda_register_host_enabled()) {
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
    if (!ggml_cuda_register_host_enabled()) {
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
    cudaError_t err = cudaMemGetInfo(free, total);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        GGML_LOG_WARN("%s: cudaMemGetInfo failed (%s), returning 0/0\n", __func__, cudaGetErrorString(err));
        *free = 0;
        *total = 0;
        return;
    }

// ref: https://github.com/ggml-org/llama.cpp/pull/17368
#if defined(__linux__) && !defined(GGML_USE_HIP)
    // Check if this is a UMA (Unified Memory Architecture) system
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(ctx->device)));

    // Check if UMA is explicitly enabled via environment variable
    bool is_uma = prop.integrated > 0 || ggml_cuda_unified_memory_enabled();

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
#endif // defined(__linux__) && !defined(GGML_USE_HIP)

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(ctx->device);
    *free  /= share_count;
    *total /= share_count;
}

static enum ggml_backend_dev_type ggml_backend_cuda_device_get_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;

    return ggml_cuda_info().devices[ctx->device].type;
}

static void ggml_backend_cuda_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;

    props->name        = ggml_backend_cuda_device_get_name(dev);
    props->description = ggml_backend_cuda_device_get_description(dev);
    props->type        = ggml_backend_cuda_device_get_type(dev);
    props->device_id   = ctx->pci_bus_id.empty() ? nullptr : ctx->pci_bus_id.c_str();
    ggml_backend_cuda_device_get_memory(dev, &props->memory_free, &props->memory_total);

    const bool host_buffer = !ggml_cuda_pinned_memory_disabled();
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
        /* .fast_async_host_input = */ true,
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
                    if (ggml_get_unary_op(op) == GGML_UNARY_OP_XIELU &&
                            (op->src[0]->type == GGML_TYPE_BF16 || !ggml_is_contiguous(op->src[0]))) {
                        return false;
                    }
                    return op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16;
                case GGML_UNARY_OP_SIGN_STE:
                case GGML_UNARY_OP_MXFP4_EDEN_STE:
                    return ggml_is_contiguous(op->src[0]);
                default:
                    return false;
            }
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    if (op->src[0]->type == GGML_TYPE_BF16 &&
                            (ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI || ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_CLAMP)) {
                        return false;
                    }
                    if (op->src[0]->type == GGML_TYPE_F16 && ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI) {
                        return false;
                    }
                    return ggml_is_contiguous_1(op->src[0]);
                case GGML_GLU_OP_SWIGLU_LIMIT:
                    // split form only (ggml_swiglu_limit), F32
                    return op->src[1] != nullptr && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                           ggml_is_contiguous_1(op->src[0]) && ggml_is_contiguous_1(op->src[1]) && ggml_is_contiguous(op) &&
                           op->src[0]->nb[0] == sizeof(float) && op->src[1]->nb[0] == sizeof(float);
                default:
                    return false;
            }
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
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_LORA:
        case GGML_OP_MUL_MAT_ID:
            {
                struct ggml_tensor * a = op->src[0];
                struct ggml_tensor * b = op->src[1];
                if (a->buffer && ggml_backend_buft_is_cuda_split(a->buffer->buft)) {
                    if (op->op != GGML_OP_MUL_MAT || a->ne[2] > 1 || a->ne[3] > 1) {
                        return false;
                    }
                    if (ggml_get_src_scale(op, 0) != nullptr) {
                        return false;
                    }
                    ggml_backend_cuda_split_buffer_type_context * buft_ctx = (ggml_backend_cuda_split_buffer_type_context *) a->buffer->buft->context;
                    int64_t row_low = 0, row_high = 0;
                    ggml_cuda_get_row_split(&row_low, &row_high, a, buft_ctx->tensor_split, dev_ctx->device);
                    if (row_low == row_high) {
                        return false;
                    }
                }
                if (b->buffer && ggml_backend_buft_is_cuda_split(b->buffer->buft)) {
                    return false;
                }
                if (a->nb[0] != ggml_element_size(a) || b->nb[0] != ggml_element_size(b)) {
                    return false; // TODO this could in principle be implemented though currently there is no use case.
                }
                if (b->type == GGML_TYPE_F16 && a->type != GGML_TYPE_F16 && !ggml_cuda_op_mul_mat_use_fwht(op)) {
                    return false;
                }
                if (op->op == GGML_OP_MUL_MAT_ID && b->type != GGML_TYPE_F32 && b->type != GGML_TYPE_BF16) {
                    return false;
                }
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
                // the BF16 result paths are not tested on AMD and Moore Threads GPUs
                if (op->type != GGML_TYPE_F32) {
                    return false;
                }
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
                if (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_BF16) {
                    return false;
                }
                const int cc_dev = ggml_cuda_info().devices[dev_ctx->device].cc;
                // the BF16 result paths are not tested on NVIDIA GPUs below compute capability 8.0
                if (op->type == GGML_TYPE_BF16 && GGML_CUDA_CC_IS_NVIDIA(cc_dev) && cc_dev < GGML_CUDA_CC_AMPERE) {
                    return false;
                }
                const bool f32_src1_ok = GGML_CUDA_CC_IS_NVIDIA(cc_dev) && cc_dev < GGML_CUDA_CC_AMPERE;
                const enum ggml_prec prec_src1 = ggml_prec_get_src(op, 1);
                const bool fp8_id_mmvf = op->op == GGML_OP_MUL_MAT_ID &&
                    a->type == GGML_TYPE_F8_E4M3 && (b->type == GGML_TYPE_F32 || b->type == GGML_TYPE_BF16) &&
                    (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_BF16) &&
                    ggml_cuda_should_use_mmvf(a, b->type, op->type, cc_dev, ggml_cuda_info().devices[dev_ctx->device].warp_size, b->ne[2],
                        /*mul_mat_id =*/ true);
                if (prec_src1 == GGML_PREC_F32 && !fp8_id_mmvf && (op->op == GGML_OP_MUL_MAT_ID || !f32_src1_ok || a->type != GGML_TYPE_F32)) {
                    return false;
                }
                if (prec_src1 == GGML_PREC_BF16 && (op->op == GGML_OP_MUL_MAT_ID || a->type != GGML_TYPE_F32)) {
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
                            a->type == GGML_TYPE_Q2_K && (b->type == GGML_TYPE_F32 || b->type == GGML_TYPE_BF16)) {
                        return false;
                    }
                }
#endif // GGML_USE_MUSA
                switch (a->type) {
                    case GGML_TYPE_F32:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_TQ1_0:
                    case GGML_TYPE_TQ2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_MXFP4:
                    case GGML_TYPE_NVFP4:
                    case GGML_TYPE_F8_E4M3:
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
                    case GGML_TYPE_PQ4_2:
                    case GGML_TYPE_PQ5_0:
                        return true;
                    default:
                        return false;
                }
            }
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
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_NF4:
                    case GGML_TYPE_TQ3_0:
                    case GGML_TYPE_TQ4_0:
                    case GGML_TYPE_PQ3_0:
                    case GGML_TYPE_PQ4_0:
                    case GGML_TYPE_PQ4_1:
                    case GGML_TYPE_PQ4_2:
                    case GGML_TYPE_PQ5_0:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ4_XS:
                        return true;
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_MXFP4:
                    case GGML_TYPE_TQ1_0:
                    case GGML_TYPE_TQ2_0:
                        // 32-value sub-blocks, the row size does not guarantee
                        // the QK_K super-blocks the get_rows kernel iterates on
                        return op->src[0]->ne[0] % QK_K == 0;
                    default:
                        return false;
                }
            }
        case GGML_OP_GET_ROWS_BACK:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->ne[2] == 1 && op->ne[3] == 1;
        case GGML_OP_SET_ROWS:
            {
                return (
                           (
                               (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16 || op->type == GGML_TYPE_F8_E4M3 ||
                               op->type == GGML_TYPE_Q4_0 || op->type == GGML_TYPE_Q4_1 || op->type == GGML_TYPE_Q5_0 ||
                               op->type == GGML_TYPE_Q5_1 || op->type == GGML_TYPE_Q8_0 || op->type == GGML_TYPE_IQ4_NL) &&
                               (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16)
                           ) || (
                               (op->type == GGML_TYPE_TQ3_0 || op->type == GGML_TYPE_TQ4_0 ||
                               op->type == GGML_TYPE_OSCAR2 || op->type == GGML_TYPE_TQ2_QJL || op->type == GGML_TYPE_TQ3_QJL) &&
                               (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16)
                           ) || (
                               op->type == GGML_TYPE_F16 && op->src[0]->type == GGML_TYPE_F16
                           )
                       ) &&
                       (op->src[1]->type == GGML_TYPE_I64 || op->src[1]->type == GGML_TYPE_I32);
            }
        case GGML_OP_SET:
            {
                const ggml_type t = op->type;
                return (t == GGML_TYPE_F32 || t == GGML_TYPE_I32) &&
                    t == op->src[0]->type &&
                    t == op->src[1]->type;
            }
        case GGML_OP_CPY:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F8_E4M3 && src1_type == GGML_TYPE_F8_E4M3) {
                    return true;
                }
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    src1_type == GGML_TYPE_F8_E4M3) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F8_E4M3 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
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
                // K-quant, IQ-quant, NF4, MXFP4, and TQ3_0 to F32/BF16 (used by backward pass ggml_cast for quantized weight gradients)
                if ((src0_type == GGML_TYPE_Q4_K || src0_type == GGML_TYPE_Q5_K || src0_type == GGML_TYPE_Q6_K ||
                     src0_type == GGML_TYPE_IQ4_XS || src0_type == GGML_TYPE_NF4 || src0_type == GGML_TYPE_MXFP4 ||
                     src0_type == GGML_TYPE_TQ3_0) &&
                    (src1_type == GGML_TYPE_F32 || src1_type == GGML_TYPE_BF16)) {
                    return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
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
                if ((src0_type == GGML_TYPE_OSCAR2 || src0_type == GGML_TYPE_TQ2_QJL || src0_type == GGML_TYPE_TQ3_QJL) &&
                    (src1_type == src0_type || src1_type == GGML_TYPE_F16 || src1_type == GGML_TYPE_F32)) {
                    return true;
                }
                if (src0_type == src1_type && ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1])) {
                    return true;
                }
                return false;
            }
        case GGML_OP_DUP:
                return true;
        case GGML_OP_ARGMAX:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[0]->ne[0] <= INT32_MAX - 1024;
        case GGML_OP_COUNT_EQUAL:
            return op->src[0]->type == GGML_TYPE_I32 && op->src[1]->type == GGML_TYPE_I32;
        case GGML_OP_REPEAT:
            {
                // the CUDA REPEAT path only implements F32/F16/BF16; other types assert at runtime
                ggml_type src0_type = op->src[0]->type;
                return src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16;
            }
        case GGML_OP_REPEAT_BACK:
                return op->type == GGML_TYPE_F32 && (op->src[0]->ne[2]*op->src[0]->ne[3]) <= (1 << 15);
        case GGML_OP_CONCAT:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                const int32_t dim = op->op_params[0];
                return src0_type == src1_type &&
                       src0_type == op->type &&
                       (
                           (
                               ggml_is_quantized(src0_type) &&
                               (
                                   (
                                       dim == 3 &&
                                       ggml_is_contiguous(op->src[0]) &&
                                       ggml_is_contiguous(op->src[1])
                                   ) || (
                                       dim != 3 &&
                                       ggml_is_contiguous_to_3(op->src[0]) &&
                                       ggml_is_contiguous_to_3(op->src[1])
                                   )
                               ) &&
                               op->src[0]->ne[0] % ggml_blck_size(src0_type) == 0 &&
                               op->src[1]->ne[0] % ggml_blck_size(src0_type) == 0
                           ) || (
                               !ggml_is_quantized(src0_type) &&
                               ggml_blck_size(src0_type) == 1 &&
                               (
                                   ggml_type_size(src0_type) == 1 ||
                                   ggml_type_size(src0_type) == 2 ||
                                   ggml_type_size(src0_type) == 4 ||
                                   ggml_type_size(src0_type) == 8
                               )
                           )
                       );
            }
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                return false;
            }
        case GGML_OP_COL2IM_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                return (src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    op->type == src0_type &&
                    ggml_is_contiguous(op->src[0]) &&
                    ggml_is_contiguous(op);
            }
        case GGML_OP_SILU_BACK:
            return ggml_is_contiguous(op->src[0]) && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_GELU_BACK:
            return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) &&
                   (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                   op->src[0]->type == op->src[1]->type;
        case GGML_OP_NORM_BACK:
            return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) &&
                   op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_NORM:
        case GGML_OP_L2_NORM:
            return op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_RMS_NORM:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16) && op->type == op->src[0]->type &&
                   ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_RMS_NORM_BACK:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]);
        case GGML_OP_ADD_ID:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_ADD_SCALED:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_LOG:
            return true;
        case GGML_OP_SCALE:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16) && op->type == op->src[0]->type &&
                   ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_CLAMP:
            return ggml_is_contiguous_rows(op->src[0]) && (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16);
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            if (op->src[0]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_BF16 || op->type == GGML_TYPE_BF16) {
                return op->src[0]->type == GGML_TYPE_BF16 && op->type == GGML_TYPE_BF16 &&
                    (op->src[1]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_F32);
            }
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                   (op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == GGML_TYPE_F16) &&
                   (op->type         == GGML_TYPE_F32 || op->type         == GGML_TYPE_F16);
        case GGML_OP_SSM_SCAN: {
            // every input except ids is read as F32
            for (int i = 0; i < 6; ++i) {
                if (op->src[i]->type != GGML_TYPE_F32) {
                    return false;
                }
            }
            const int32_t K = ggml_get_op_params_i32(op, 0);

            if (op->src[3]->ne[0] == 1) {
                // Mamba2
                // (kernel only supports (d_state == 64 || d_state == 96 || d_state == 128 || d_state == 256) && d_head % 16 == 0)
                const int64_t d_state = op->src[0]->ne[0];
                return (d_state == 64 || d_state == 96 || d_state == 128 || d_state == 256) && op->src[0]->ne[1] % 16 == 0;
            } else {
                if (K > 1) {
                    return false;
                }

                // Mamba
                // (kernel only supports d_state == 16, d_head == 1, n_head % 128 == 0, n_group == 1)
                return op->src[0]->ne[0] == 16 && op->src[0]->ne[1] == 1 && op->src[0]->ne[2] % 128 == 0 && op->src[4]->ne[1] == 1;
            }
        }
        case GGML_OP_SSM_CONV: {
            // assumes d_inner % threads == 0
            const int32_t tree_meta = ggml_get_op_params_i32(op, 0);
            const int32_t n_tree    = tree_meta & 0xff;
            if (n_tree > 0) {
                const int32_t dil = ((tree_meta >> 8) & 0xff) > 0 ? ((tree_meta >> 8) & 0xff) : 1;
                if (n_tree != op->ne[1] || n_tree > GGML_TREE_MAX_NODES || op->src[1]->ne[0] > 16) {
                    return false;
                }
                if (op->src[0]->ne[0] < (op->src[1]->ne[0] - 1) * dil + n_tree) {
                    return false;
                }
            }
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16) && op->type == op->src[0]->type &&
                op->src[1]->type == GGML_TYPE_F32 && op->src[0]->ne[1] % 128 == 0;
        }
        case GGML_OP_CONT:
            return true;
        case GGML_OP_SOFT_MAX:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_SOFT_MAX_BACK: {
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));
            return max_bias == 0.0f && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        }
        case GGML_OP_ROLL:
            if(op->src[0]->type == GGML_TYPE_F32) {
                return true;
            }
            return false;
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK: {
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_BF16) &&
                   op->type == op->src[0]->type &&
                   op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) && ggml_is_contiguous_2(op->src[0]);
        }
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_3D:
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16) && op->src[1]->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_CONV_2D:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) && op->src[1]->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_CONV_3D:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op);
        case GGML_OP_CONV_2D_DW:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_CONV_TRANSPOSE_2D:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_POOL_1D:
        case GGML_OP_POOL_2D:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_ACC:
            // TODO: extend support like so:
            //return ggml_is_contiguous_rows(op->src[0]) && ggml_is_contiguous_rows(op->src[1]);
            return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_SUM:
            return op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguously_allocated(op->src[0]);
        case GGML_OP_TOP_K:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[0]->ne[0] <= INT_MAX;
        case GGML_OP_ARGSORT:
            if (op->src[0]->type != GGML_TYPE_F32) {
                return false;
            }
#ifndef GGML_CUDA_USE_CUB
            {
                // bitonic path: the padded row must fit in shared memory
                int64_t ncols_pad = 1;
                while (ncols_pad < op->src[0]->ne[0]) {
                    ncols_pad *= 2;
                }
                return ncols_pad * sizeof(int) <= ggml_cuda_info().devices[dev_ctx->device].smpb;
            }
#else
            return op->src[0]->ne[0] <= INT_MAX;
#endif
        case GGML_OP_TOP_K_MASK_INPLACE:
            return op->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]);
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
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_MEAN:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_GROUP_NORM:
            return op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]);
        case GGML_OP_PAD:
        case GGML_OP_TIMESTEP_EMBEDDING:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_UPSCALE:
            // upscale GPU kernel only supports F32 (asserts in upscale.cu)
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ARANGE:
            return true;
        case GGML_OP_LEAKY_RELU:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) && ggml_is_contiguous(op->src[0]);
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
            // the kernels read every input as F32
            for (int i = 0; i < GGML_MAX_SRC && op->src[i]; ++i) {
                if (op->src[i]->type != GGML_TYPE_F32) {
                    return false;
                }
            }
            return true;
        case GGML_OP_TOPK_TAIL_KL:
        case GGML_OP_TOPK_TAIL_KL_BACK:
        case GGML_OP_CROSS_ENTROPY_LOSS_CHUNKED:
        case GGML_OP_CROSS_ENTROPY_LOSS_CHUNKED_BACK:
            return true;
        case GGML_OP_OPT_STEP_EX:
            return ggml_cuda_opt_step_ex_supported(op);
        case GGML_OP_GATED_DELTA_NET: {
            if (!ggml_are_same_stride(op->src[0], op->src[1])) {
                return false;
            }
            const int32_t tree_meta = ggml_get_op_params_i32(op, 3);
            const int32_t n_tree    = tree_meta & 0xff;
            const int32_t n_rep_idx = (tree_meta >> 8) & 0xff;
            const int32_t rep_str   = (tree_meta >> 16) & 0xf;
            const int32_t eff_str   = (rep_str > 1) ? rep_str : 1;
            const int32_t K         = ggml_get_op_params_i32(op, 0);
            if (n_tree > 0) {
                const ggml_tensor * v = op->src[2];
                const ggml_tensor * g = op->src[3];
                if (v == nullptr || g == nullptr || v->ne[0] != 128 || K > 1 || g->ne[0] != 1 ||
                    n_tree != v->ne[2] || n_tree > GGML_TREE_MAX_NODES) {
                    return false;
                }
            }
            if (n_rep_idx > 0) {
                if (op->src[6] == nullptr || K != 1 || n_rep_idx > 16 || n_rep_idx * eff_str > 48) {
                    return false;
                }
            }
            return true;
        }
        case GGML_OP_DSV4_HC_COMB:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_PRE:
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_BF16) &&
                op->src[0]->type == op->type && op->src[1]->type == op->type;
        case GGML_OP_DSV4_HC_POST:
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_BF16) &&
                op->src[0]->type == op->type && op->src[1]->type == op->type && op->src[2]->type == op->type &&
                (op->src[3] == nullptr || op->src[3]->type == op->type);
        case GGML_OP_FLASH_ATTN_EXT:
            // Q is read as F32 (a BF16 Q is not supported yet)
            return op->src[0]->type == GGML_TYPE_F32 && ggml_cuda_flash_attn_ext_supported(dev_ctx->device, op);
        case GGML_OP_KV_2KB_ENCODE:
            return op->type == GGML_TYPE_I8 &&
                op->src[0]->type == GGML_TYPE_F32 &&
                (op->src[1]->type == GGML_TYPE_I32 || op->src[1]->type == GGML_TYPE_I64);
        case GGML_OP_KV_2KB_ATTN:
            return op->type == GGML_TYPE_F32 &&
                op->src[0]->type == GGML_TYPE_F32 &&
                op->src[1]->type == GGML_TYPE_I8 &&
                op->src[2]->type == GGML_TYPE_F32 &&
                op->src[3]->type == GGML_TYPE_F32 &&
                op->src[1]->ne[0] >= 18 && (op->src[1]->ne[0] % 18) == 0 &&
                op->src[2]->ne[2] > 0 && (op->src[0]->ne[2] % op->src[2]->ne[2]) == 0;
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
        case GGML_OP_FILL:
            // BF16 is needed by the generic reduction of BF16 partial sums in the meta backend (the NCCL path takes F32 only)
            return op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16;
        case GGML_OP_CUMSUM:
            // only F32 is implemented, and rows must be contiguous (same as the CPU implementation)
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) && op->nb[0] == ggml_type_size(op->type);
        case GGML_OP_TRI:
            return true;
        case GGML_OP_DIAG:
            return op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16;
        case GGML_OP_SOLVE_TRI:
            // both kernels (the fast warp kernel and the cuBLAS trsm path) solve the LOWER triangle only; the upper solve that the SOLVE_TRI backward
            // issues for dL/dB (A^T is upper) would silently read the wrong triangle, so it must fall back to a backend that honors the flag
            return ggml_get_op_params_i32(op, 0) != 0;
        case GGML_OP_LIGHTNING_INDEXER:
            return ggml_cuda_lightning_indexer_supported(dev_ctx->device, op);
        case GGML_OP_TOP_K_MASK:
            return op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32;
        case GGML_OP_CUSTOM:
            return ggml_cuda_internal_op_supported(op);
        case GGML_OP_SLEEP:
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
            return false;
#else
            return true;
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

        default:
            return false;
    }
}

static bool ggml_backend_cuda_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;
    const bool integrated = ggml_cuda_info().devices[dev_ctx->device].integrated;
    return (((ggml_backend_buft_is_cuda(buft) || ggml_backend_buft_is_cuda_split(buft)) && buft->device == dev) ||
            (integrated && ggml_backend_buft_is_cuda_host(buft)));
}

static int64_t get_op_batch_size(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_GET_ROWS:
            return 0;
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
    GGML_UNUSED(dev);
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

    #ifdef GGML_CUDA_FA_QUANTS
        features.push_back({ "FA_QUANTS", GGML_CUDA_FA_QUANTS });
    #endif

    {
        const auto & info = ggml_cuda_info();
        bool has_fp8 = false;
        bool has_fp4 = false;
        for (int id = 0; id < info.device_count; ++id) {
            has_fp8 |= fp8_mma_hardware_available(info.devices[id].cc);
            has_fp4 |= blackwell_mma_available(info.devices[id].cc);
            if (has_fp8 && has_fp4) {
                break;
            }
        }
        if (has_fp8) {
            features.push_back({ "NATIVE_FP8", "1"});
        }
        if (has_fp4) {
            features.push_back({ "BLACKWELL_NATIVE_FP4", "1"});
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
    if (strcmp(name, "ggml_backend_comm_init") == 0) {
        return (void *)ggml_backend_cuda_comm_init;
    }
    if (strcmp(name, "ggml_backend_comm_free") == 0) {
        return (void *)ggml_backend_cuda_comm_free;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_tensor;
    }
    if (strcmp(name, "ggml_backend_split_buffer_type") == 0) {
        return (void *)ggml_backend_cuda_split_buffer_type;
    }
#ifdef GGML_USE_NCCL
    if (strcmp(name, "ggml_backend_comm_init_rank") == 0) {
        return (void *)ggml_backend_cuda_comm_init_rank;
    }
#endif // GGML_USE_NCCL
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
    if (strcmp(name, "ggml_cuda_sageattn3_fp4_sparse_host") == 0) {
        return (void *)ggml_cuda_sageattn3_fp4_sparse_host;
    }
    if (strcmp(name, "ggml_cuda_quartet2_mseden_quantize_host") == 0) {
        return (void *)ggml_cuda_quartet2_mseden_quantize_host;
    }
    if (strcmp(name, "ggml_cuda_quartet2_mseden_quantize_device") == 0) {
        return (void *)ggml_cuda_quartet2_mseden_quantize_device;
    }
    if (strcmp(name, "llama_quartet2_mseden_quantize_device") == 0) {
        return (void *)llama_quartet2_mseden_quantize_device;
    }
    if (strcmp(name, "ggml_cuda_quartet2_mseden_quantize_device_typed") == 0) {
        return (void *)ggml_cuda_quartet2_mseden_quantize_device_typed;
    }
    if (strcmp(name, "ggml_cuda_quartet2_mseden_device_corr_ptr") == 0) {
        return (void *)ggml_cuda_quartet2_mseden_device_corr_ptr;
    }
    if (strcmp(name, "ggml_cuda_quartet2_mseden_device_sync") == 0) {
        return (void *)ggml_cuda_quartet2_mseden_device_sync;
    }
    if (strcmp(name, "ggml_cuda_quartet2_mseden_benchmark_device") == 0) {
        return (void *)ggml_cuda_quartet2_mseden_benchmark_device;
    }
    if (strcmp(name, "ggml_cuda_dspark_megakernel_walk") == 0) {
        return (void *)ggml_cuda_dspark_megakernel_walk;
    }
    if (strcmp(name, "ggml_cuda_dspark_megakernel_get_cache_stats") == 0) {
        return (void *)ggml_cuda_dspark_megakernel_get_cache_stats;
    }
    if (strcmp(name, "ggml_cuda_dspark_megakernel_reset_cache") == 0) {
        return (void *)ggml_cuda_dspark_megakernel_reset_cache;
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
            ggml_backend_cuda_reg_context * ctx = new ggml_backend_cuda_reg_context;
            const int min_batch_size = ggml_cuda_op_offload_min_batch();

            const ggml_cuda_device_info & info = ggml_cuda_info();
            const bool virtual_devices = info.device_count > info.physical_device_count;

            for (int i = 0; i < info.device_count; i++) {
                const int physical_id = info.devices[i].physical_device;

                ggml_backend_cuda_device_context * dev_ctx = new ggml_backend_cuda_device_context;
                dev_ctx->device = i;
                dev_ctx->name = GGML_CUDA_NAME + std::to_string(i);
                dev_ctx->description = ggml_cuda_device_description(i);

                char pci_bus_id[32] = {};
                CUDA_CHECK(cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), physical_id));
                dev_ctx->pci_bus_id = pci_bus_id;
                if (virtual_devices) {
                    // make the pci bus id unique for virtual devices
                    dev_ctx->pci_bus_id += "-v" + std::to_string(i);
                }
                for (char & c : dev_ctx->pci_bus_id) {
                    c = std::tolower(c);
                }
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
