#include "fast-cache.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

#define FC_CHECK(cond)                                                               \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            std::abort();                                                            \
        }                                                                            \
    } while (0)

static void write_bytes(const fs::path & p, size_t n, char fill) {
    fs::create_directories(p.parent_path());
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    FC_CHECK(out.is_open());
    std::string chunk(n, fill);
    out.write(chunk.data(), (std::streamsize) chunk.size());
    FC_CHECK(out.good());
}

static std::string read_all(const fs::path & p) {
    std::ifstream in(p, std::ios::binary);
    FC_CHECK(in.is_open());
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

int main() {
    const fs::path root = fs::temp_directory_path() / ("llama_test_fast_cache_" + std::to_string((unsigned long long) std::hash<std::thread::id>{}(std::this_thread::get_id())));
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root, ec);

    const fs::path cfg_path  = root / "node-config" / "fast-cache.json";
    const fs::path cache_dir = root / "usb4-drive" / "llama-fast-cache";
    const fs::path src_dir   = root / "fake-nas";

#if defined(_WIN32)
    _putenv_s("LLAMA_FAST_CACHE_CONFIG", cfg_path.string().c_str());
#else
    setenv("LLAMA_FAST_CACHE_CONFIG", cfg_path.string().c_str(), 1);
#endif

    // 1. Node-local config round-trip & layering
    {
        llama_fast_cache_config cfg;
        cfg.enabled          = true;
        cfg.dir              = cache_dir.string();
        cfg.max_bytes        = 1024 * 1024;
        cfg.auto_detect      = true;
        cfg.stage_nas_models = true;
        cfg.prefer_o_direct  = true;

        std::string err;
        FC_CHECK(llama_fast_cache::save_node_config(cfg, err));
        FC_CHECK(err.empty());
        FC_CHECK(fs::exists(cfg_path));

        llama_fast_cache_config loaded;
        FC_CHECK(llama_fast_cache::load_node_config(loaded));
        FC_CHECK(loaded.enabled == true);
        FC_CHECK(loaded.dir == cfg.dir);
        FC_CHECK(loaded.max_bytes == cfg.max_bytes);
        FC_CHECK(loaded.auto_detect == true);

        // CLI override wins over node-local JSON
        const auto resolved = llama_fast_cache::resolve_initial_config(
                (root / "override").string(), 2048, false, true, true, true);
        FC_CHECK(resolved.dir == (root / "override").string());
        FC_CHECK(resolved.max_bytes == 2048);
        FC_CHECK(resolved.auto_detect == false);
    }

    // 2. Staging, cache hit, LRU eviction, split GGUFs, and subdirectories
    {
        const fs::path f1 = src_dir / "model_a.gguf";
        const fs::path f2 = src_dir / "model_b.gguf";
        const fs::path f3 = src_dir / "model_c.gguf";
        fs::create_directories(root / "usb4-drive", ec);
        write_bytes(f1, 64 * 1024, 'A');
        write_bytes(f2, 64 * 1024, 'B');
        write_bytes(f3, 64 * 1024, 'C');

        llama_fast_cache fc;
        llama_fast_cache_config cfg;
        cfg.enabled          = true;
        cfg.dir              = cache_dir.string();
        cfg.max_bytes        = 140 * 1024; // holds 2 files (128 KiB), evicts 1 when 3rd arrives
        cfg.stage_nas_models = true;
        cfg.prefer_o_direct  = true;
        fc.configure(cfg);

        auto st = fc.get_status();
        FC_CHECK(st.online);
        FC_CHECK(!st.degraded_fallback);
        FC_CHECK(!fc.s3_cache_dir().empty());
        FC_CHECK(!fc.kv_cache_dir().empty());
        FC_CHECK(fs::is_directory(fc.s3_cache_dir()));
        FC_CHECK(fs::is_directory(fc.kv_cache_dir()));

        // Force-stage f1 (miss) -> then hit
        const std::string p1_miss = fc.stage_file(f1.string(), "model", /* force_stage = */ true);
        FC_CHECK(p1_miss != f1.string());
        FC_CHECK(read_all(p1_miss) == std::string(64 * 1024, 'A'));

        const std::string p1_hit = fc.stage_file(f1.string(), "model", /* force_stage = */ true);
        FC_CHECK(p1_hit == p1_miss);
        st = fc.get_status();
        FC_CHECK(st.hits == 1);
        FC_CHECK(st.misses == 1);
        FC_CHECK(st.used_bytes == 64 * 1024);

        // Stage f2 (fits alongside f1)
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));
        const std::string p2 = fc.stage_file(f2.string(), "model", /* force_stage = */ true);
        FC_CHECK(p2 != f2.string());
        st = fc.get_status();
        FC_CHECK(st.entries.size() == 2);
        FC_CHECK(st.used_bytes == 128 * 1024);

        // Stage f3 -> must evict oldest (f1) via LRU!
        const std::string p3 = fc.stage_file(f3.string(), "model", /* force_stage = */ true);
        FC_CHECK(p3 != f3.string());
        FC_CHECK(read_all(p3) == std::string(64 * 1024, 'C'));
        st = fc.get_status();
        FC_CHECK(st.evictions >= 1);
        FC_CHECK(st.entries.size() == 2);
        FC_CHECK(st.used_bytes == 128 * 1024);
        FC_CHECK(!fs::exists(p1_miss));

        // Evict all
        std::string err;
        const int64_t freed = fc.evict_all(err);
        FC_CHECK(freed == 128 * 1024);
        FC_CHECK(fc.get_status().entries.empty());

        // Split GGUF staging: both shards staged together
        const fs::path s1 = src_dir / "qwen4-00001-of-00002.gguf";
        const fs::path s2 = src_dir / "qwen4-00002-of-00002.gguf";
        write_bytes(s1, 32 * 1024, '1');
        write_bytes(s2, 32 * 1024, '2');
        const std::string ps1 = fc.stage_file(s1.string(), "model", /* force_stage = */ true);
        FC_CHECK(ps1 != s1.string());
        FC_CHECK(fs::exists(fs::path(ps1).parent_path() / "qwen4-00002-of-00002.gguf"));
        FC_CHECK(read_all(ps1) == std::string(32 * 1024, '1'));

        // Graceful fallback when drive is unplugged / removed
        fs::remove_all(root / "usb4-drive", ec);
        st = fc.get_status();
        FC_CHECK(!st.online);
        FC_CHECK(st.degraded_fallback);
        const std::string fb = fc.stage_file(f1.string(), "model", /* force_stage = */ true);
        FC_CHECK(fb == f1.string());
    }

    // 3. Mount discovery smoke check (must not throw or crash)
    {
        const auto mounts = llama_fast_cache::discover_mounts(/* include_all_local = */ true);
        (void) mounts;
    }

    fs::remove_all(root, ec);
    std::printf("[PASS] test-fast-cache: config, staging, hit/miss, split GGUF, LRU eviction, unplug fallback\n");
    return 0;
}
