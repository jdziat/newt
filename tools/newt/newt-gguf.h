#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace newt {

enum class gguf_issue_severity {
    INFO,
    WARNING,
    ERR,
};

struct gguf_issue {
    gguf_issue_severity severity = gguf_issue_severity::INFO;
    std::string code;
    std::string message;
    std::string suggestion;
    bool auto_repairable = false;
};

struct gguf_tensor_record {
    std::string name;
    std::vector<int64_t> dims;
    uint32_t type = 0;
    uint64_t offset = 0;     // relative to data_offset
    uint64_t byte_size = 0;
};

struct gguf_inspection {
    std::string path;
    uint64_t file_size = 0;
    uint64_t total_shards_size = 0;

    bool magic_ok = false;
    bool big_endian = false;
    uint32_t version = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    uint64_t alignment = 32;
    bool alignment_explicit = false;
    uint64_t header_end = 0;
    uint64_t data_offset = 0;
    uint64_t expected_min_size = 0;

    // Parsed model metadata
    std::string architecture;
    std::string model_name;
    std::string base_model_name;
    std::string quant_label;
    uint32_t file_type = 0;
    bool has_file_type = false;

    uint64_t param_count = 0;
    uint32_t n_layers = 0;
    uint32_t context_length = 0;
    uint32_t embedding_length = 0;
    uint32_t vision_projection_dim = 0;
    uint32_t head_count = 0;
    uint32_t head_count_kv = 0;
    std::vector<uint32_t> head_count_kv_arr;
    uint32_t key_length = 0;
    uint32_t value_length = 0;
    uint32_t expert_count = 0;
    uint32_t expert_used_count = 0;
    uint32_t nextn_predict_layers = 0;
    uint32_t ssm_state_size = 0;
    uint32_t ssm_inner_size = 0;
    uint32_t ssm_conv_kernel = 0;
    uint32_t ssm_group_count = 0;

    bool has_chat_template = false;
    std::string chat_template;
    bool has_zaya_diff = false;
    bool is_mtp_only = false;
    bool is_mmproj = false;
    std::string draft_type; // "", "mtp", "dflash2", "dflash", "dspark", "eagle3"
    uint64_t ple_weight_bytes = 0;
    uint64_t token_embd_bytes = 0;
    std::vector<std::pair<uint32_t, uint64_t>> moe_expert_layer_bytes;

    bool is_draft_only() const { return is_mtp_only || !draft_type.empty(); }

    // Split shard info
    uint32_t split_no = 0;
    uint32_t split_count = 1;
    std::vector<std::string> shard_paths;
    std::vector<std::string> missing_shards;

    // Non-array scalar KV preview for inspector view
    std::vector<std::pair<std::string, std::string>> kv_preview;
    std::vector<gguf_tensor_record> tensors;
    std::vector<gguf_issue> issues;

    bool valid() const;
    bool has_warnings() const;
    bool has_auto_repairable() const;
};

struct gguf_repair_options {
    std::string output_path;         // empty => atomic in-place replace
    bool create_backup = true;       // keep <path>.bak when replacing in-place
    bool dry_run = false;
    bool fix_alignment = true;
    bool strip_trailing = true;
    bool fix_duplicates = true;
    bool fix_architecture = true;
    bool inject_chat_template = false;
    std::string chat_template_spec;  // "auto", "chatml", "llama3", "gemma", "mistral", "deepseek", or path to .jinja
    std::vector<std::pair<std::string, std::string>> set_kv_str;
    std::vector<std::string> remove_keys;
};

struct gguf_repair_result {
    bool ok = false;
    bool modified = false;
    std::string output_path;
    std::string backup_path;
    std::vector<std::string> actions;
    std::string error;
};

// Inspect a GGUF file safely without crashing on corrupt/truncated headers.
// If scan_weights is true, also scans sampled F32/F16/BF16 tensors for NaN/Inf.
gguf_inspection inspect_gguf(const std::string & path, bool scan_weights = false);

// Repair a GGUF file non-destructively (streaming tensor payload in 4 MiB chunks).
gguf_repair_result repair_gguf(const std::string & path, const gguf_repair_options & opts);

// Built-in clean Jinja chat template presets (for missing chat_template repair).
std::string builtin_chat_template(const std::string & arch_or_preset);

// Human-readable helpers.
std::string format_bytes(uint64_t bytes);
std::string format_params(uint64_t params);
std::string gguf_file_type_label(uint32_t file_type);
std::string gguf_tensor_type_name(uint32_t tensor_type);

// Detect split GGUF filename pattern `...-00001-of-00004.gguf`.
bool parse_split_filename(const std::string & path, std::string & prefix, uint32_t & idx_1based, uint32_t & total);

} // namespace newt
