#pragma once

#include "newt-gguf.h"

#include <cstdint>
#include <string>
#include <vector>

namespace newt {

struct hardware_device {
    std::string name;
    std::string description;
    std::string type;          // "GPU", "iGPU", "Accel", "CPU"
    uint64_t memory_total = 0;
    uint64_t memory_free = 0;
    bool mmap_support = true;
    bool is_gpu = false;
    bool is_integrated = false;
};

struct hardware_info {
    std::vector<hardware_device> devices;
    int32_t cpu_threads = 1;
    int32_t cpu_physical_cores = 1;
    uint64_t host_ram_total = 0;
    uint64_t host_ram_available = 0;
    uint64_t total_vram = 0;
    uint64_t free_vram = 0;
    bool unified_memory = false;
    std::string os_name;
    std::string arch_name;
    std::string backend_summary;

    bool has_gpu() const { return total_vram > 0; }
};

enum class fit_verdict {
    FITS_GPU,
    PARTIAL_OFFLOAD,
    CPU_ONLY,
    WONT_FIT,
    BROKEN_GGUF,
};

struct model_fit_report {
    fit_verdict verdict = fit_verdict::WONT_FIT;
    std::string headline;
    std::string advice;

    uint64_t model_bytes = 0;
    uint64_t kv_cache_bytes = 0;
    uint64_t overhead_bytes = 0;
    uint64_t total_required_bytes = 0;

    uint32_t context_length = 4096;
    int32_t n_gpu_layers = 0;   // -1 / 999 => all layers
    uint32_t total_layers = 0;
    bool use_flash_attn = true;
    bool offload_ple_to_cpu = false;
    std::vector<std::string> cpu_tensor_overrides;
    int32_t recommended_threads = 4;

    double vram_usage_pct = 0.0;
    double ram_usage_pct = 0.0;
    double est_tok_per_sec = 0.0;
    bool used_llama_fit = false;

    std::vector<std::string> recommended_args;
};

// Enumerate GGML backends, GPUs/iGPUs, host RAM, and CPU threads.
hardware_info detect_hardware(bool init_backend = true);

// Evaluate whether a local GGUF can run on the given hardware and compute optimal flags.
// If try_llama_fit is true and the GGUF is valid, runs llama_params_fit() for exact layer/ctx fitting.
model_fit_report check_model_fit(
    const gguf_inspection & info,
    const hardware_info & hw,
    uint32_t target_ctx = 4096,
    bool try_llama_fit = false,
    const std::string & mtp_draft_path = "",
    uint64_t mtp_draft_bytes = 0,
    const std::string & draft_type = "mtp",
    uint64_t mmproj_bytes = 0);

// Fast pre-download fit estimate using only file size (used in Hugging Face Discover & quant picker).
model_fit_report estimate_fit_from_size(
    uint64_t file_bytes,
    const hardware_info & hw,
    uint32_t target_ctx = 4096);

std::string verdict_badge(fit_verdict v);
std::string verdict_label(fit_verdict v);

} // namespace newt
