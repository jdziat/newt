#pragma once

#include "newt-hardware.h"
#include "newt-models.h"

#include <cstdint>
#include <string>
#include <vector>

namespace newt {

struct server_record {
    int64_t pid = 0;
    std::string model_name;
    std::string model_path;
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string url;
    std::string log_path;
    std::string started_at;
    uint64_t proc_start_id = 0; // 0 means unknown (legacy state or unsupported platform); PID-reuse check is skipped
    bool alive = false;
    bool healthy = false;
};

struct bench_result {
    bool ok = false;
    double pp_tps = 0.0;      // prompt processing tokens/sec
    double tg_tps = 0.0;      // token generation tokens/sec
    std::string raw_output;
    std::string error;
};

// Locate a sibling binary (e.g. "llama-cli", "llama-server", "llama-bench", "llama-gguf-split")
// next to argv0 first, then falling back to PATH.
std::string find_sibling_binary(const std::string & argv0, const std::string & base_name);

// Cancel any active child process launched by run_process_capture (e.g. llama-bench).
void cancel_active_child();

// Run an interactive foreground process (no shell interpolation). Returns exit code.
int run_process_interactive(const std::string & exe, const std::vector<std::string> & args, std::string & err_out);

// Run a process and capture combined stdout/stderr (no shell interpolation). Returns exit code.
int run_process_capture(const std::string & exe, const std::vector<std::string> & args, std::string & output_out, std::string & err_out);

// Build llama-cli argument list for an interactive chat session.
std::vector<std::string> build_chat_args(
    const local_model & model,
    const model_fit_report & fit,
    const std::vector<std::string> & extra_args);

// Launch an interactive chat session via llama-cli with optimal hardware-fitted flags.
int run_chat(
    const std::string & argv0,
    const local_model & model,
    const model_fit_report & fit,
    const std::vector<std::string> & extra_args,
    std::string & err_out);

// Start llama-server (background daemon by default, or foreground if requested).
bool start_server(
    const std::string & argv0,
    const local_model & model,
    const model_fit_report & fit,
    const std::string & host,
    int port,
    const std::vector<std::string> & extra_args,
    bool foreground,
    server_record & out_rec,
    std::string & err_out);

// List running Newt-managed servers (updates ~/.newt/state.json and optionally probes /health).
std::vector<server_record> list_servers(bool probe_health = true);

// Stop a managed server by PID (or all managed servers if pid <= 0).
bool stop_server(int64_t pid, std::string & err_out);

// Run a quick prompt + generation benchmark via llama-bench.
bench_result run_benchmark(
    const std::string & argv0,
    const local_model & model,
    const model_fit_report & fit);

// Merge multi-part GGUF shards using sibling llama-gguf-split.
bool merge_gguf_shards(
    const std::string & argv0,
    const std::string & first_shard_path,
    const std::string & output_path,
    std::string & err_out);

// Read the last N lines of a log file for display in the TUI.
std::vector<std::string> tail_log_file(const std::string & path, size_t max_lines = 12);

} // namespace newt
