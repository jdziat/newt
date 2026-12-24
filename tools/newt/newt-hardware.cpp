#include "newt-hardware.h"

#include "common.h"
#include "fit.h"
#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <mutex>
#include <sstream>
#include <thread>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <sys/sysctl.h>
#include <sys/types.h>
#elif defined(__linux__)
#include <sys/sysinfo.h>
#endif

namespace newt {

namespace {

std::string to_lower_ascii(std::string s) {
    for (char & c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

void ensure_llama_backend_initialized() {
    static std::once_flag once;
    std::call_once(once, []() {
        llama_backend_init();
    });
}

void detect_host_memory(uint64_t & total_bytes, uint64_t & avail_bytes) {
    total_bytes = 0;
    avail_bytes = 0;

#if defined(_WIN32)
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) {
        total_bytes = static_cast<uint64_t>(st.ullTotalPhys);
        avail_bytes = static_cast<uint64_t>(st.ullAvailPhys);
    }
#elif defined(__APPLE__)
    uint64_t memsize = 0;
    size_t len = sizeof(memsize);
    if (sysctlbyname("hw.memsize", &memsize, &len, nullptr, 0) == 0) {
        total_bytes = memsize;
    }
    vm_size_t page_size = 4096;
    mach_port_t host = mach_host_self();
    host_page_size(host, &page_size);
    vm_statistics64_data_t vm_stat{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm_stat), &count) == KERN_SUCCESS) {
        const uint64_t free_pages = static_cast<uint64_t>(vm_stat.free_count) +
                                    static_cast<uint64_t>(vm_stat.inactive_count) +
                                    static_cast<uint64_t>(vm_stat.purgeable_count);
        avail_bytes = free_pages * static_cast<uint64_t>(page_size);
    }
    if (avail_bytes == 0 || avail_bytes > total_bytes) {
        avail_bytes = (total_bytes * 7) / 10;
    }
#elif defined(__linux__)
    std::ifstream meminfo("/proc/meminfo");
    if (meminfo.is_open()) {
        std::string line;
        uint64_t mem_free_kb = 0;
        uint64_t mem_avail_kb = 0;
        while (std::getline(meminfo, line)) {
            std::istringstream iss(line);
            std::string key;
            uint64_t val = 0;
            iss >> key >> val;
            if (key == "MemTotal:") {
                total_bytes = val * 1024ULL;
            } else if (key == "MemAvailable:") {
                mem_avail_kb = val;
            } else if (key == "MemFree:") {
                mem_free_kb = val;
            }
        }
        if (mem_avail_kb > 0) {
            avail_bytes = mem_avail_kb * 1024ULL;
        } else if (mem_free_kb > 0) {
            avail_bytes = mem_free_kb * 1024ULL;
        }
    }
    if (total_bytes == 0) {
        struct sysinfo si{};
        if (sysinfo(&si) == 0) {
            total_bytes = static_cast<uint64_t>(si.totalram) * static_cast<uint64_t>(si.mem_unit);
            avail_bytes = static_cast<uint64_t>(si.freeram) * static_cast<uint64_t>(si.mem_unit);
        }
    }
#endif

    if (total_bytes == 0) {
        // Fallback so estimates never divide by zero.
        total_bytes = 8ULL * 1024ULL * 1024ULL * 1024ULL;
        avail_bytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;
    }
    if (avail_bytes == 0) {
        avail_bytes = total_bytes / 2;
    }
}

std::string detect_os_name() {
#if defined(_WIN32)
    return "Windows";
#elif defined(__APPLE__)
    return "macOS";
#elif defined(__linux__)
    return "Linux";
#else
    return "Unix";
#endif
}

std::string detect_arch_name() {
#if defined(__aarch64__) || defined(_M_ARM64)
    return "arm64";
#elif defined(__x86_64__) || defined(_M_X64)
    return "x86_64";
#elif defined(__riscv)
    return "riscv64";
#else
    return "unknown";
#endif
}

uint64_t estimate_kv_cache_bytes(const gguf_inspection & info, uint32_t ctx) {
    if (ctx == 0) {
        ctx = 4096;
    }
    if (info.n_layers > 0 && info.embedding_length > 0) {
        const uint64_t n_head = info.head_count > 0 ? info.head_count : std::max<uint32_t>(1, info.embedding_length / 128);
        const uint64_t head_dim_k = info.key_length > 0 ? info.key_length : (info.embedding_length / std::max<uint64_t>(1, n_head));
        const uint64_t head_dim_v = info.value_length > 0 ? info.value_length : head_dim_k;

        if (!info.head_count_kv_arr.empty()) {
            size_t start_l = 0;
            const size_t end_l = info.head_count_kv_arr.size();
            if (info.is_mtp_only && info.nextn_predict_layers > 0 && info.nextn_predict_layers <= end_l) {
                start_l = end_l - info.nextn_predict_layers;
            }
            uint64_t total_kv_heads = 0;
            uint64_t n_recr_layers = 0;
            for (size_t i = start_l; i < end_l; ++i) {
                if (info.head_count_kv_arr[i] > 0) {
                    total_kv_heads += info.head_count_kv_arr[i];
                } else {
                    ++n_recr_layers;
                }
            }
            const uint64_t attn_kv = total_kv_heads * (head_dim_k + head_dim_v) * 2ULL * static_cast<uint64_t>(ctx);
            uint64_t recr_state = 0;
            if (n_recr_layers > 0) {
                const uint64_t d_state = info.ssm_state_size > 0 ? info.ssm_state_size : 128ULL;
                const uint64_t d_inner = std::max<uint64_t>(info.ssm_inner_size, info.embedding_length);
                const uint64_t d_conv  = info.ssm_conv_kernel > 0 ? info.ssm_conv_kernel : 4ULL;
                const uint64_t per_recr = (d_state * d_inner + d_conv * d_inner * 3ULL) * 4ULL;
                recr_state = n_recr_layers * per_recr;
            }
            return attn_kv + recr_state;
        }

        uint64_t active_layers = info.n_layers;
        if (info.is_mtp_only && info.nextn_predict_layers > 0 && info.nextn_predict_layers < info.n_layers) {
            active_layers = info.nextn_predict_layers;
        }
        const uint64_t n_kv = info.head_count_kv > 0 ? info.head_count_kv : n_head;
        // FP16 KV cache (2 bytes per element) for K and V across active layers.
        const uint64_t per_tok = active_layers * n_kv * (head_dim_k + head_dim_v) * 2ULL;
        return per_tok * static_cast<uint64_t>(ctx);
    }
    // Heuristic fallback when metadata is incomplete: ~10% of weights at 4K ctx.
    const uint64_t base_bytes = info.total_shards_size > 0 ? info.total_shards_size : info.file_size;
    const double scale = static_cast<double>(ctx) / 4096.0;
    return static_cast<uint64_t>(static_cast<double>(base_bytes) * 0.08 * scale);
}

uint64_t estimate_compute_overhead(uint64_t model_bytes) {
    // Compute buffers, activation scratch, CUDA/Vulkan/Metal context allocations.
    const uint64_t floor_mb = 384ULL * 1024ULL * 1024ULL;
    const uint64_t cap_mb   = 1536ULL * 1024ULL * 1024ULL;
    const uint64_t scaled   = model_bytes / 12;
    return std::max(floor_mb, std::min(cap_mb, scaled));
}

double estimate_speed_tps(uint64_t model_bytes, fit_verdict v, const hardware_info & hw) {
    if (model_bytes == 0) {
        return 0.0;
    }
    const double gb = static_cast<double>(model_bytes) / (1024.0 * 1024.0 * 1024.0);
    // Conservative effective memory bandwidth (GB/s) for decode estimation.
    double eff_bw_gbs = 30.0; // typical dual-channel DDR4/DDR5 CPU
    if (v == fit_verdict::FITS_GPU) {
        if (hw.unified_memory) {
            eff_bw_gbs = 180.0; // Apple Silicon / GB10 unified memory conservative avg
        } else {
            eff_bw_gbs = 320.0; // discrete GPU conservative avg
        }
    } else if (v == fit_verdict::PARTIAL_OFFLOAD) {
        eff_bw_gbs = 55.0;
    } else if (v == fit_verdict::CPU_ONLY) {
        eff_bw_gbs = hw.cpu_physical_cores >= 16 ? 45.0 : 22.0;
    } else {
        return 0.0;
    }
    return std::max(0.5, eff_bw_gbs / std::max(0.15, gb));
}

std::string build_smaller_quant_hint(uint64_t required_bytes, uint64_t budget_bytes, const std::string & current_quant) {
    if (budget_bytes == 0) {
        return "Try a smaller parameter model or Q4_K_M / IQ4_XS quantization.";
    }
    const double ratio = static_cast<double>(budget_bytes) / static_cast<double>(std::max<uint64_t>(1, required_bytes));
    std::ostringstream oss;
    if (current_quant.find("F16") != std::string::npos || current_quant.find("BF16") != std::string::npos ||
        current_quant.find("Q8") != std::string::npos) {
        oss << "Try Q4_K_M (~50% smaller) or IQ4_XS (~55% smaller), or lower context (-c 2048).";
    } else if (ratio >= 0.65) {
        oss << "Close fit: try IQ3_M / Q3_K_M or lower context (-c 2048) with KV quantization (-ctk q8_0 -ctv q8_0).";
    } else {
        oss << "Model exceeds total memory (" << format_bytes(budget_bytes)
            << " free). Pick a smaller model size (e.g. 3B-8B Q4_K_M) or a 1-bit/2-bit quant.";
    }
    return oss.str();
}

} // namespace

hardware_info detect_hardware(bool init_backend) {
    hardware_info hw;
    hw.os_name = detect_os_name();
    hw.arch_name = detect_arch_name();
    hw.cpu_threads = static_cast<int32_t>(std::max<unsigned int>(1, std::thread::hardware_concurrency()));
    hw.cpu_physical_cores = std::max<int32_t>(1, common_cpu_get_num_physical_cores());
    detect_host_memory(hw.host_ram_total, hw.host_ram_available);

    if (init_backend) {
        ensure_llama_backend_initialized();
    }

    const size_t n_dev = ggml_backend_dev_count();
    std::vector<std::string> gpu_labels;
    std::vector<std::string> seen_gpu_ids;
    ggml_backend_reg_t first_igpu_reg = nullptr;
    bool saw_igpu = false;
    bool saw_discrete_gpu = false;

    for (size_t i = 0; i < n_dev; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!dev) {
            continue;
        }
        ggml_backend_dev_props props{};
        ggml_backend_dev_get_props(dev, &props);

        // Match src/llama.cpp device deduplication: skip multi-backend aliases
        // (e.g. ROCm0 + Vulkan0 pointing at the same physical PCI device_id)
        // so VRAM is not double-counted.
        if (props.type == GGML_BACKEND_DEVICE_TYPE_GPU && props.device_id && props.device_id[0] != '\0') {
            const std::string dev_id(props.device_id);
            if (std::find(seen_gpu_ids.begin(), seen_gpu_ids.end(), dev_id) != seen_gpu_ids.end()) {
                continue;
            }
            seen_gpu_ids.push_back(dev_id);
        } else if (props.type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
            if (first_igpu_reg != nullptr && reg != first_igpu_reg) {
                continue;
            }
            if (first_igpu_reg == nullptr) {
                first_igpu_reg = reg;
            }
        }

        hardware_device d;
        d.name = props.name ? props.name : "unknown";
        d.description = props.description ? props.description : d.name;
        d.memory_total = static_cast<uint64_t>(props.memory_total);
        d.memory_free = static_cast<uint64_t>(props.memory_free);
        d.mmap_support = props.caps.mmap_support;

        switch (props.type) {
            case GGML_BACKEND_DEVICE_TYPE_GPU:
                d.type = "GPU";
                d.is_gpu = true;
                saw_discrete_gpu = true;
                break;
            case GGML_BACKEND_DEVICE_TYPE_IGPU:
                d.type = "iGPU";
                d.is_gpu = true;
                d.is_integrated = true;
                saw_igpu = true;
                break;
            case GGML_BACKEND_DEVICE_TYPE_ACCEL:
                d.type = "Accel";
                break;
            case GGML_BACKEND_DEVICE_TYPE_CPU:
            default:
                d.type = "CPU";
                break;
        }

        if (d.is_gpu) {
            hw.total_vram += d.memory_total;
            hw.free_vram += d.memory_free > 0 ? d.memory_free : d.memory_total;
            gpu_labels.push_back(d.description + " (" + format_bytes(d.memory_total) + ")");
        }
        hw.devices.push_back(std::move(d));
    }

    // Unified memory detection (Apple Silicon Metal, Grace Blackwell GB10/GB200, integrated GPUs).
#if defined(__APPLE__) && defined(__aarch64__)
    if (hw.total_vram > 0) {
        hw.unified_memory = true;
    }
#endif
    if (saw_igpu && !saw_discrete_gpu) {
        hw.unified_memory = true;
    }
    if (!hw.unified_memory && hw.total_vram > 0 && hw.host_ram_total > 0) {
        // Check if any GPU reports non-mmap unified memory with capacity comparable to host RAM.
        for (const auto & d : hw.devices) {
            if (d.is_gpu && !d.mmap_support && d.memory_total >= (hw.host_ram_total * 6) / 10) {
                hw.unified_memory = true;
                break;
            }
        }
    }

    if (!gpu_labels.empty()) {
        std::ostringstream oss;
        for (size_t i = 0; i < gpu_labels.size(); ++i) {
            if (i > 0) {
                oss << " + ";
            }
            oss << gpu_labels[i];
        }
        hw.backend_summary = oss.str();
    } else {
        std::ostringstream oss;
        oss << "CPU (" << hw.cpu_physical_cores << " cores / " << hw.cpu_threads << " threads, "
            << format_bytes(hw.host_ram_total) << " RAM)";
        hw.backend_summary = oss.str();
    }

    return hw;
}

model_fit_report check_model_fit(
    const gguf_inspection & info,
    const hardware_info & hw,
    uint32_t target_ctx,
    bool try_llama_fit,
    const std::string & mtp_draft_path,
    uint64_t mtp_draft_bytes,
    const std::string & draft_type,
    uint64_t mmproj_bytes) {

    model_fit_report r;
    r.model_bytes = info.total_shards_size > 0 ? info.total_shards_size : info.file_size;
    r.total_layers = info.n_layers;
    r.recommended_threads = std::max<int32_t>(1, hw.cpu_physical_cores);
    const std::string arch_lower = to_lower_ascii(info.architecture);
    // High-core-count CPUs (>48 physical cores) suffer cross-CCD barrier contention on tiny
    // per-token decode ops in top-1 MoE architectures like ZAYA; cap decode threads at 48.
    if (arch_lower == "zaya" && r.recommended_threads > 48) {
        r.recommended_threads = 48;
    }

    if (target_ctx == 0) {
        target_ctx = 4096;
    }
    if (info.context_length > 0) {
        r.context_length = std::min<uint32_t>(target_ctx, info.context_length);
    } else {
        r.context_length = target_ctx;
    }

    if (!info.valid()) {
        r.verdict = fit_verdict::BROKEN_GGUF;
        r.headline = "Broken or incomplete GGUF — repair before running";
        if (!info.issues.empty()) {
            for (const auto & iss : info.issues) {
                if (iss.severity == gguf_issue_severity::ERR) {
                    r.advice = iss.message + (iss.suggestion.empty() ? "" : " (" + iss.suggestion + ")");
                    break;
                }
            }
        }
        return r;
    }

    r.kv_cache_bytes = info.is_mmproj ? 0 : estimate_kv_cache_bytes(info, r.context_length);
    r.overhead_bytes = estimate_compute_overhead(r.model_bytes);
    r.total_required_bytes = r.model_bytes + r.kv_cache_bytes + r.overhead_bytes;

    // Optional exact fit via llama_params_fit() when requested for a real local file.
    if (try_llama_fit && !info.path.empty()) {
        ensure_llama_backend_initialized();
        llama_model_params mparams = llama_model_default_params();
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = r.context_length;
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;

        std::vector<float> tensor_split(llama_max_devices(), 0.0f);
        std::vector<llama_model_tensor_buft_override> buft_overrides(llama_max_tensor_buft_overrides());
        for (auto & o : buft_overrides) {
            o.pattern = nullptr;
            o.buft = nullptr;
        }
        std::vector<size_t> margins(llama_max_devices(), 512ULL * 1024ULL * 1024ULL);

        const uint32_t min_ctx = std::min<uint32_t>(r.context_length, 2048);
        const std::vector<std::string> model_paths = { info.path };
        const common_params_fit_status status = common_fit_params(
            model_paths,
            &mparams,
            &cparams,
            tensor_split.data(),
            buft_overrides.data(),
            margins.data(),
            min_ctx,
            nullptr,
            GGML_LOG_LEVEL_NONE);

        if (status == COMMON_PARAMS_FIT_STATUS_SUCCESS) {
            r.used_llama_fit = true;
            r.context_length = cparams.n_ctx > 0 ? cparams.n_ctx : r.context_length;
            r.n_gpu_layers = mparams.n_gpu_layers;
        }
    }

    const uint64_t usable_vram = hw.free_vram > 0 ? hw.free_vram : hw.total_vram;
    const uint64_t vram_budget = usable_vram > (384ULL * 1024ULL * 1024ULL)
        ? (usable_vram - 256ULL * 1024ULL * 1024ULL)
        : (usable_vram * 85) / 100;

    // On unified memory systems, GPU VRAM and host RAM share the same pool.
    const uint64_t usable_ram = hw.host_ram_available > 0 ? hw.host_ram_available : (hw.host_ram_total * 7) / 10;
    const uint64_t ram_budget = usable_ram > (512ULL * 1024ULL * 1024ULL)
        ? (usable_ram - 512ULL * 1024ULL * 1024ULL)
        : (usable_ram * 8) / 10;
    const uint64_t combined_budget = hw.unified_memory ? std::max(vram_budget, ram_budget) : (vram_budget + ram_budget);

    if (hw.total_vram > 0) {
        r.vram_usage_pct = 100.0 * static_cast<double>(std::min(r.total_required_bytes, hw.total_vram))
                           / static_cast<double>(hw.total_vram);
    }
    if (hw.host_ram_total > 0) {
        r.ram_usage_pct = 100.0 * static_cast<double>(r.total_required_bytes)
                          / static_cast<double>(hw.host_ram_total);
    }

    const uint64_t mtp_extra_vram = (!mtp_draft_path.empty() && mtp_draft_bytes > 0)
        ? (mtp_draft_bytes + (384ULL * 1024ULL * 1024ULL))
        : 0;
    const uint64_t mmproj_extra_vram = mmproj_bytes;
    const bool has_ple = info.ple_weight_bytes > 0 && info.ple_weight_bytes < r.total_required_bytes;
    const uint64_t required_without_ple = has_ple ? (r.total_required_bytes - info.ple_weight_bytes) : r.total_required_bytes;
    const uint64_t tok_embd_offload_min = 256ULL * 1024ULL * 1024ULL;
    const bool has_large_tok_embd = info.token_embd_bytes >= tok_embd_offload_min &&
                                    info.token_embd_bytes < r.total_required_bytes;
    const uint64_t required_without_tok_embd = has_large_tok_embd
        ? (r.total_required_bytes - info.token_embd_bytes)
        : r.total_required_bytes;

    // For single-file MoE models that slightly exceed VRAM, offloading token_embd.weight +
    // a small set of MoE expert tables keeps all attention/recurrent layers on GPU and avoids
    // costly early-layer CPU graph splits.
    std::vector<uint32_t> offloaded_moe_layers;
    uint64_t selective_offload_ram = 0;
    bool selective_offload_tok_embd = false;
    if (hw.has_gpu() && !hw.unified_memory &&
        r.total_required_bytes > vram_budget &&
        r.total_required_bytes <= combined_budget &&
        !r.used_llama_fit &&
        info.split_count <= 1 &&
        info.expert_count > 0 &&
        !info.moe_expert_layer_bytes.empty() &&
        vram_budget > r.overhead_bytes + r.kv_cache_bytes) {
        const uint64_t excess = r.total_required_bytes - vram_budget;
        uint64_t saved = 0;
        if (has_large_tok_embd) {
            saved += info.token_embd_bytes;
            selective_offload_tok_embd = true;
        }
        const size_t max_offload_layers = std::max<size_t>(1, info.moe_expert_layer_bytes.size() / 2);
        for (const auto & entry : info.moe_expert_layer_bytes) {
            if (saved >= excess || offloaded_moe_layers.size() >= max_offload_layers) {
                break;
            }
            saved += entry.second;
            offloaded_moe_layers.push_back(entry.first);
        }
        if (!offloaded_moe_layers.empty() && saved >= excess && saved <= ram_budget) {
            selective_offload_ram = saved;
        } else {
            offloaded_moe_layers.clear();
            selective_offload_tok_embd = false;
        }
    }

    if (hw.has_gpu() && r.total_required_bytes <= vram_budget) {
        r.verdict = fit_verdict::FITS_GPU;
        if (!r.used_llama_fit) {
            r.n_gpu_layers = 999;
        }
        r.use_flash_attn = true;
        r.headline = "Fits fully in GPU VRAM (" + format_bytes(r.total_required_bytes) + " / "
                     + format_bytes(usable_vram) + " free)";
        r.advice = "Optimal speed: all layers offloaded to GPU with Flash Attention.";
    } else if (hw.has_gpu() && !hw.unified_memory && has_ple &&
               required_without_ple <= vram_budget && info.ple_weight_bytes <= ram_budget) {
        // Offloading only per_layer_token_embd.weight to CPU keeps all compute layers on GPU
        // (far faster than partial layer offload on 16-24 GiB GPUs).
        r.verdict = fit_verdict::FITS_GPU;
        r.offload_ple_to_cpu = true;
        r.n_gpu_layers = 999;
        r.use_flash_attn = true;
        r.headline = "Fits on GPU with PLE table in RAM (" + format_bytes(required_without_ple)
                     + " VRAM + " + format_bytes(info.ple_weight_bytes) + " RAM)";
        r.advice = "All compute layers stay on GPU; per_layer_token_embd.weight is offloaded to CPU RAM.";
    } else if (hw.has_gpu() && !hw.unified_memory && has_large_tok_embd && !r.used_llama_fit &&
               required_without_tok_embd <= vram_budget && info.token_embd_bytes <= ram_budget) {
        r.verdict = fit_verdict::FITS_GPU;
        r.cpu_tensor_overrides.push_back("token_embd\\.weight=CPU");
        r.n_gpu_layers = 999;
        r.use_flash_attn = true;
        r.headline = "Fits on GPU with embedding table in RAM (" + format_bytes(required_without_tok_embd)
                     + " VRAM + " + format_bytes(info.token_embd_bytes) + " RAM)";
        r.advice = "All compute layers stay on GPU; token_embd.weight is offloaded to CPU RAM.";
    } else if (selective_offload_ram > 0) {
        r.verdict = fit_verdict::PARTIAL_OFFLOAD;
        r.n_gpu_layers = 999;
        r.use_flash_attn = true;
        if (selective_offload_tok_embd) {
            r.cpu_tensor_overrides.push_back("token_embd\\.weight=CPU");
        }
        if (!offloaded_moe_layers.empty()) {
            std::ostringstream pat;
            pat << "blk\\.";
            if (offloaded_moe_layers.size() == 1) {
                pat << offloaded_moe_layers[0];
            } else {
                pat << "(";
                for (size_t i = 0; i < offloaded_moe_layers.size(); ++i) {
                    if (i > 0) pat << "|";
                    pat << offloaded_moe_layers[i];
                }
                pat << ")";
            }
            pat << "\\.ffn_.*_exps\\..*=CPU";
            r.cpu_tensor_overrides.push_back(pat.str());
        }
        const uint64_t gpu_bytes = r.total_required_bytes - selective_offload_ram;
        std::ostringstream oss;
        oss << "GPU compute + selective CPU expert offload (" << format_bytes(gpu_bytes)
            << " VRAM + " << format_bytes(selective_offload_ram) << " RAM, "
            << offloaded_moe_layers.size() << "/" << info.moe_expert_layer_bytes.size() << " MoE layers in RAM)";
        r.headline = oss.str();
        r.advice = "All attention/recurrent layers stay on GPU; only embedding and minimal MoE expert tables run on CPU.";
    } else if (hw.has_gpu() && !hw.unified_memory && r.total_required_bytes <= combined_budget && vram_budget > r.overhead_bytes + r.kv_cache_bytes) {
        r.verdict = fit_verdict::PARTIAL_OFFLOAD;
        const uint64_t vram_for_weights = vram_budget - (r.overhead_bytes + std::min(r.kv_cache_bytes, vram_budget / 3));
        const double frac = std::max(0.05, std::min(0.95, static_cast<double>(vram_for_weights) / static_cast<double>(std::max<uint64_t>(1, r.model_bytes))));
        if (!r.used_llama_fit) {
            if (info.n_layers > 0) {
                r.n_gpu_layers = std::max<int32_t>(1, static_cast<int32_t>(std::floor(frac * static_cast<double>(info.n_layers))));
            } else {
                r.n_gpu_layers = std::max<int32_t>(1, static_cast<int32_t>(std::floor(frac * 32.0)));
            }
        }
        r.use_flash_attn = true;
        std::ostringstream oss;
        oss << "Partial GPU offload (" << r.n_gpu_layers;
        if (info.n_layers > 0) {
            oss << "/" << info.n_layers;
        }
        oss << " layers on GPU, rest in RAM)";
        r.headline = oss.str();
        r.advice = "Runs cleanly with hybrid GPU+CPU offload. For full GPU speed, pick a smaller quant or lower -c.";
    } else if (r.total_required_bytes <= ram_budget) {
        r.verdict = fit_verdict::CPU_ONLY;
        if (!r.used_llama_fit) {
            r.n_gpu_layers = 0;
        }
        r.use_flash_attn = false;
        r.headline = "Fits in system RAM (CPU inference, " + format_bytes(r.total_required_bytes)
                     + " / " + format_bytes(usable_ram) + " free)";
        r.advice = hw.has_gpu()
            ? "Too large for VRAM headroom; running on CPU. Try a smaller quant for GPU acceleration."
            : "No GPU backend detected; running on " + std::to_string(r.recommended_threads) + " CPU cores.";
    } else {
        r.verdict = fit_verdict::WONT_FIT;
        r.n_gpu_layers = 0;
        r.use_flash_attn = false;
        r.headline = "Exceeds available memory (" + format_bytes(r.total_required_bytes)
                     + " needed, " + format_bytes(combined_budget) + " available)";
        r.advice = build_smaller_quant_hint(r.total_required_bytes, combined_budget, info.quant_label);
    }

    r.est_tok_per_sec = estimate_speed_tps(r.model_bytes, r.verdict, hw);

    // Build ready-to-use CLI flags for llama-cli / llama-server.
    r.recommended_args.push_back("-ngl");
    r.recommended_args.push_back(std::to_string(r.n_gpu_layers < 0 ? 999 : r.n_gpu_layers));
    r.recommended_args.push_back("-c");
    r.recommended_args.push_back(std::to_string(r.context_length));
    if (r.use_flash_attn) {
        r.recommended_args.push_back("-fa");
        r.recommended_args.push_back("on");
    }
    if (r.offload_ple_to_cpu) {
        r.recommended_args.push_back("-ot");
        r.recommended_args.push_back("per_layer_token_embd.weight=CPU");
    }
    for (const auto & ov : r.cpu_tensor_overrides) {
        r.recommended_args.push_back("-ot");
        r.recommended_args.push_back(ov);
    }
    if (r.verdict == fit_verdict::CPU_ONLY || r.verdict == fit_verdict::PARTIAL_OFFLOAD) {
        r.recommended_args.push_back("-t");
        r.recommended_args.push_back(std::to_string(r.recommended_threads));
    }
    if (arch_lower == "zaya") {
        r.recommended_args.push_back("--think-branch-penalty");
        r.recommended_args.push_back("1.5");
    }
    if (arch_lower == "muse-glimmer") {
        r.recommended_args.push_back("--jinja");
    }
    const bool zaya_4b_quant = (info.quant_label == "QTIP4B" || info.quant_label == "FLUTE4B");
    if (info.has_zaya_diff && !zaya_4b_quant && r.verdict == fit_verdict::FITS_GPU) {
        r.recommended_args.push_back("--spec-type");
        r.recommended_args.push_back("auto");
        r.recommended_args.push_back("--spec-draft-n-max");
        r.recommended_args.push_back("7");
        r.recommended_args.push_back("--spec-draft-p-min");
        r.recommended_args.push_back("0");
    } else if (!mtp_draft_path.empty() && r.verdict == fit_verdict::FITS_GPU) {
        uint64_t gpu_used = r.total_required_bytes;
        if (r.offload_ple_to_cpu) {
            gpu_used = required_without_ple;
        } else if (!r.cpu_tensor_overrides.empty() && has_large_tok_embd) {
            gpu_used = required_without_tok_embd;
        }
        gpu_used += mmproj_extra_vram;
        bool draft_fits = (gpu_used + mtp_extra_vram <= vram_budget);
        if (!draft_fits && !r.offload_ple_to_cpu && has_ple &&
            (required_without_ple + mmproj_extra_vram + mtp_extra_vram <= vram_budget) && info.ple_weight_bytes <= ram_budget) {
            r.offload_ple_to_cpu = true;
            r.recommended_args.push_back("-ot");
            r.recommended_args.push_back("per_layer_token_embd.weight=CPU");
            draft_fits = true;
        }
        if (draft_fits) {
            const std::string dt = to_lower_ascii(draft_type.empty() ? "mtp" : draft_type);
            r.recommended_args.push_back("--model-draft");
            r.recommended_args.push_back(mtp_draft_path);
            r.recommended_args.push_back("--spec-type");
            if (dt == "dflash2") {
                r.recommended_args.push_back("draft-dflash2");
                r.recommended_args.push_back("--spec-draft-n-max");
                r.recommended_args.push_back("15");
            } else if (dt == "dflash") {
                r.recommended_args.push_back("draft-dflash");
                r.recommended_args.push_back("--spec-draft-n-max");
                r.recommended_args.push_back("3");
            } else if (dt == "dspark") {
                r.recommended_args.push_back("draft-dspark");
                r.recommended_args.push_back("--spec-draft-n-max");
                r.recommended_args.push_back("4");
            } else if (dt == "eagle3") {
                r.recommended_args.push_back("draft-eagle3");
                r.recommended_args.push_back("--spec-draft-n-max");
                r.recommended_args.push_back("4");
            } else {
                r.recommended_args.push_back("mtp");
                r.recommended_args.push_back("--spec-draft-n-min");
                r.recommended_args.push_back("1");
                r.recommended_args.push_back("--spec-draft-n-max");
                r.recommended_args.push_back("2");
            }
            r.recommended_args.push_back("-ngld");
            r.recommended_args.push_back("99");
        }
    } else if (info.architecture == "inkling2_loop" && r.verdict == fit_verdict::FITS_GPU) {
        r.recommended_args.push_back("--spec-type");
        r.recommended_args.push_back("ngram-simple");
        r.recommended_args.push_back("--spec-ngram-simple-size-m");
        r.recommended_args.push_back("8");
    }

    return r;
}

model_fit_report estimate_fit_from_size(
    uint64_t file_bytes,
    const hardware_info & hw,
    uint32_t target_ctx) {

    gguf_inspection synth;
    synth.magic_ok = true;
    synth.version = 3;
    synth.file_size = file_bytes;
    synth.total_shards_size = file_bytes;
    synth.n_layers = 32;
    synth.context_length = std::max<uint32_t>(target_ctx, 8192);
    return check_model_fit(synth, hw, target_ctx, false);
}

std::string verdict_badge(fit_verdict v) {
    switch (v) {
        case fit_verdict::FITS_GPU:        return "✓ GPU";
        case fit_verdict::PARTIAL_OFFLOAD: return "~ Partial";
        case fit_verdict::CPU_ONLY:        return "~ CPU";
        case fit_verdict::WONT_FIT:        return "✗ Too Big";
        case fit_verdict::BROKEN_GGUF:     return "! Broken";
    }
    return "?";
}

std::string verdict_label(fit_verdict v) {
    switch (v) {
        case fit_verdict::FITS_GPU:        return "Fits GPU";
        case fit_verdict::PARTIAL_OFFLOAD: return "Partial Offload";
        case fit_verdict::CPU_ONLY:        return "CPU Only";
        case fit_verdict::WONT_FIT:        return "Won't Fit";
        case fit_verdict::BROKEN_GGUF:     return "Broken GGUF";
    }
    return "Unknown";
}

} // namespace newt
