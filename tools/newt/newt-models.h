#pragma once

#include "newt-gguf.h"
#include "newt-hardware.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace newt {

struct catalog_entry {
    std::string alias;
    std::string hf_repo;
    std::string default_quant;
    std::string size_hint;
    uint64_t approx_bytes = 0;
    std::string description;
};

struct local_model {
    std::string name;         // friendly display name
    std::string source;       // "newt", "hf-cache", "ollama", "lmstudio", "local"
    std::string path;         // absolute or resolved path to primary GGUF / shard 1
    std::string mmproj_path;  // optional paired multimodal projector GGUF
    uint64_t mmproj_bytes = 0;
    std::string mtp_draft_path; // optional paired sibling speculative draft head GGUF (MTP/DFlash2/DFlash/DSpark/Eagle3)
    uint64_t mtp_draft_bytes = 0;
    std::string draft_type;   // "", "mtp", "dflash2", "dflash", "dspark", "eagle3"
    gguf_inspection info;
    model_fit_report fit;
};

struct hf_model_summary {
    std::string repo_id;
    uint64_t downloads = 0;
    uint64_t likes = 0;
    std::string pipeline_tag;
    std::string last_modified;
};

struct hf_gguf_file {
    std::string repo_id;
    std::string filename;     // relative path inside repo
    std::string quant_label;
    uint64_t size_bytes = 0;
    uint32_t shard_count = 1;
    bool is_mmproj = false;
    bool is_draft = false;
    model_fit_report fit;
};

struct pull_result {
    bool ok = false;
    std::string local_path;
    std::string mmproj_path;
    std::string draft_path;
    std::string draft_type;
    std::string repo_id;
    std::string filename;
    std::string error;
};

// Directories managed by Newt.
std::string get_home_dir();
std::string get_newt_home_dir();
std::string get_newt_models_dir();
std::string get_newt_logs_dir();

// Curated Ollama-style short aliases (e.g. "llama3.2", "qwen3", "gemma3", "deepseek-r1").
const std::vector<catalog_entry> & builtin_catalog();

// Resolve an alias such as "qwen3", "qwen3:4b", "llama3.2:Q8_0" to "org/repo:tag".
// If spec already looks like "org/repo" or "org/repo:tag", returns it unchanged.
std::string resolve_model_alias(const std::string & spec);

// Scan Newt models dir, HF cache, Ollama manifests/blobs, LM Studio, cwd, and optional extra dirs.
std::vector<local_model> discover_local_models(
    const hardware_info & hw,
    const std::vector<std::string> & extra_dirs = {},
    bool include_default_dirs = true);

// Inspect a single local path into a local_model struct.
local_model load_local_model_info(
    const std::string & path,
    const hardware_info & hw,
    const std::string & source = "local",
    const std::string & display_name = "");

// Resolve a user query (file path, exact name, alias, or substring) against discovered models.
bool find_local_model(
    const std::string & query,
    const std::vector<local_model> & models,
    const hardware_info & hw,
    local_model & out);

// Live Hugging Face Hub GGUF search (uses common_remote_get_content; safe when offline).
std::vector<hf_model_summary> search_hf_models(
    const std::string & query,
    int limit,
    std::string & err_out);

// List GGUF files in a Hugging Face repo with pre-download hardware fit badges.
std::vector<hf_gguf_file> list_hf_ggufs(
    const std::string & repo_id,
    const hardware_info & hw,
    std::string & err_out);

// Pull a model by alias ("qwen3"), HF repo ("bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_K_M"),
// or explicit repo + filename.
pull_result pull_model(
    const std::string & spec,
    const std::string & explicit_filename = "",
    const std::string & dest_dir = "",
    const std::function<void(const std::string &)> & status_cb = nullptr);

// Remove a local GGUF model (and all sibling shards if split). Does not remove Ollama manifests.
bool remove_local_model(
    const local_model & model,
    size_t & files_removed_out,
    uint64_t & bytes_freed_out,
    std::string & err_out);

} // namespace newt
