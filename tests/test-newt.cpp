#include "newt-gguf.h"
#include "newt-hardware.h"
#include "newt-models.h"
#include "tui-screen.h"

#include "ggml.h"
#include "gguf.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " — " << (msg) << "\n"; \
        ++g_failures; \
    } \
} while (0)

template <typename T>
void append_le(std::vector<uint8_t> & buf, T val) {
    uint8_t tmp[sizeof(T)];
    std::memcpy(tmp, &val, sizeof(T));
    buf.insert(buf.end(), tmp, tmp + sizeof(T));
}

template <typename T>
void append_be(std::vector<uint8_t> & buf, T val) {
    uint8_t tmp[sizeof(T)];
    std::memcpy(tmp, &val, sizeof(T));
    for (size_t i = sizeof(T); i > 0; --i) {
        buf.push_back(tmp[i - 1]);
    }
}

void append_str(std::vector<uint8_t> & buf, const std::string & s, bool be = false) {
    if (be) {
        append_be<uint64_t>(buf, static_cast<uint64_t>(s.size()));
    } else {
        append_le<uint64_t>(buf, static_cast<uint64_t>(s.size()));
    }
    buf.insert(buf.end(), s.begin(), s.end());
}

void append_kv_str(std::vector<uint8_t> & buf, const std::string & k, const std::string & v, bool be = false) {
    append_str(buf, k, be);
    if (be) append_be<uint32_t>(buf, static_cast<uint32_t>(GGUF_TYPE_STRING));
    else    append_le<uint32_t>(buf, static_cast<uint32_t>(GGUF_TYPE_STRING));
    append_str(buf, v, be);
}

void append_kv_u32(std::vector<uint8_t> & buf, const std::string & k, uint32_t v, bool be = false) {
    append_str(buf, k, be);
    if (be) {
        append_be<uint32_t>(buf, static_cast<uint32_t>(GGUF_TYPE_UINT32));
        append_be<uint32_t>(buf, v);
    } else {
        append_le<uint32_t>(buf, static_cast<uint32_t>(GGUF_TYPE_UINT32));
        append_le<uint32_t>(buf, v);
    }
}

struct synth_opts {
    bool big_endian = false;
    bool include_arch = true;
    std::string arch_prefix = "llama";
    bool include_chat_template = true;
    bool duplicate_kv = false;
    uint32_t bad_alignment = 0;
    size_t trailing_garbage = 0;
    bool truncate_payload = false;
    bool inject_nan = false;
};

std::vector<uint8_t> build_synthetic_gguf(const synth_opts & o) {
    std::vector<uint8_t> buf;
    // Magic
    buf.push_back('G'); buf.push_back('G'); buf.push_back('U'); buf.push_back('F');
    const bool be = o.big_endian;
    if (be) append_be<uint32_t>(buf, 3);
    else    append_le<uint32_t>(buf, 3);

    const uint64_t n_tensors = 1;
    uint64_t n_kv = 4; // block_count, context_length, embedding_length, file_type
    if (o.include_arch) n_kv++;
    if (o.include_chat_template) n_kv++;
    if (o.duplicate_kv) n_kv++;
    if (o.bad_alignment > 0) n_kv++;

    if (be) {
        append_be<uint64_t>(buf, n_tensors);
        append_be<uint64_t>(buf, n_kv);
    } else {
        append_le<uint64_t>(buf, n_tensors);
        append_le<uint64_t>(buf, n_kv);
    }

    if (o.include_arch) {
        append_kv_str(buf, "general.architecture", o.arch_prefix, be);
    }
    append_kv_u32(buf, o.arch_prefix + ".block_count", 32, be);
    append_kv_u32(buf, o.arch_prefix + ".context_length", 8192, be);
    append_kv_u32(buf, o.arch_prefix + ".embedding_length", 4096, be);
    append_kv_u32(buf, "general.file_type", 15, be); // Q4_K_M
    if (o.duplicate_kv) {
        append_kv_u32(buf, "general.file_type", 15, be);
    }
    if (o.include_chat_template) {
        append_kv_str(buf, "tokenizer.chat_template", "{{ bos_token }}{% for m in messages %}{{ m.content }}{% endfor %}", be);
    }
    if (o.bad_alignment > 0) {
        append_kv_u32(buf, "general.alignment", o.bad_alignment, be);
    }

    // 1 F32 tensor of 16 floats (64 bytes)
    append_str(buf, "blk.0.attn_norm.weight", be);
    if (be) {
        append_be<uint32_t>(buf, 1);                      // n_dims
        append_be<uint64_t>(buf, 16);                     // ne[0]
        append_be<uint32_t>(buf, GGML_TYPE_F32);          // type
        append_be<uint64_t>(buf, 0);                      // offset
    } else {
        append_le<uint32_t>(buf, 1);
        append_le<uint64_t>(buf, 16);
        append_le<uint32_t>(buf, GGML_TYPE_F32);
        append_le<uint64_t>(buf, 0);
    }

    // Pad to 32-byte alignment
    const size_t align = (o.bad_alignment > 0) ? o.bad_alignment : 32;
    const size_t rem = buf.size() % align;
    if (rem != 0) {
        buf.resize(buf.size() + (align - rem), 0);
    }

    // Tensor payload (16 float32 values)
    for (int i = 0; i < 16; ++i) {
        float f = static_cast<float>(i + 1) * 0.25f;
        if (o.inject_nan && i == 5) {
            f = std::numeric_limits<float>::quiet_NaN();
        }
        if (be) append_be<float>(buf, f);
        else    append_le<float>(buf, f);
    }

    if (o.truncate_payload && buf.size() > 20) {
        buf.resize(buf.size() - 20);
    }
    if (o.trailing_garbage > 0) {
        buf.resize(buf.size() + o.trailing_garbage, 0xAB);
    }
    return buf;
}

void write_bytes(const fs::path & p, const std::vector<uint8_t> & data) {
    fs::create_directories(p.parent_path());
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char *>(data.data()), static_cast<std::streamsize>(data.size()));
}

bool has_issue_code(const newt::gguf_inspection & info, const std::string & code) {
    for (const auto & iss : info.issues) {
        if (iss.code == code) {
            return true;
        }
    }
    return false;
}

void test_gguf_inspect_and_repair(const fs::path & tmp) {
    // 1. Valid GGUF
    {
        const fs::path p = tmp / "valid.gguf";
        write_bytes(p, build_synthetic_gguf(synth_opts{}));
        const auto info = newt::inspect_gguf(p.string(), true);
        CHECK(info.valid(), "valid GGUF should pass inspect_gguf");
        CHECK(info.issues.empty(), "valid GGUF should have zero issues");
        CHECK(info.architecture == "llama", "architecture should be llama");
        CHECK(info.quant_label == "Q4_K_M", "quant_label should be Q4_K_M");
        CHECK(info.n_layers == 32, "n_layers should be 32");
        CHECK(info.context_length == 8192, "context_length should be 8192");
        CHECK(info.has_chat_template, "chat_template should be detected");
    }

    // 2. Bad magic
    {
        const fs::path p = tmp / "bad-magic.gguf";
        write_bytes(p, { 'B', 'A', 'D', '!', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 });
        const auto info = newt::inspect_gguf(p.string(), false);
        CHECK(!info.valid(), "bad magic must be invalid");
        CHECK(has_issue_code(info, "BAD_MAGIC"), "should report BAD_MAGIC");
    }

    // 3. Truncated file
    {
        const fs::path p = tmp / "truncated.gguf";
        synth_opts o;
        o.truncate_payload = true;
        write_bytes(p, build_synthetic_gguf(o));
        const auto info = newt::inspect_gguf(p.string(), false);
        CHECK(!info.valid(), "truncated GGUF must be invalid");
        CHECK(has_issue_code(info, "TRUNCATED_DATA"), "should report TRUNCATED_DATA");
    }

    // 4. NaN weight detection
    {
        const fs::path p = tmp / "nan-weights.gguf";
        synth_opts o;
        o.inject_nan = true;
        write_bytes(p, build_synthetic_gguf(o));
        const auto info = newt::inspect_gguf(p.string(), true);
        CHECK(!info.valid(), "NaN weights should fail deep scan");
        CHECK(has_issue_code(info, "NAN_WEIGHTS"), "should report NAN_WEIGHTS");
    }

    // 5. Multi-issue non-destructive repair + gguf_init_from_file round-trip
    {
        const fs::path p = tmp / "damaged-fixable.gguf";
        synth_opts o;
        o.arch_prefix = "qwen2";
        o.include_arch = false;
        o.include_chat_template = false;
        o.duplicate_kv = true;
        o.trailing_garbage = 8192;
        write_bytes(p, build_synthetic_gguf(o));

        const auto before = newt::inspect_gguf(p.string(), false);
        CHECK(has_issue_code(before, "MISSING_ARCHITECTURE"), "should detect missing general.architecture");
        CHECK(has_issue_code(before, "MISSING_CHAT_TEMPLATE"), "should detect missing chat template");
        CHECK(has_issue_code(before, "DUPLICATE_KV"), "should detect duplicate KV");
        CHECK(has_issue_code(before, "TRAILING_BYTES"), "should detect trailing bytes");
        CHECK(before.has_auto_repairable(), "issues should be auto-repairable");

        newt::gguf_repair_options ro;
        ro.create_backup = true;
        ro.inject_chat_template = true;
        ro.chat_template_spec = "auto";
        ro.set_kv_str.push_back({ "general.name", "Repaired Test Model" });

        const auto res = newt::repair_gguf(p.string(), ro);
        CHECK(res.ok, "repair_gguf should succeed: " + res.error);
        CHECK(res.modified, "repair_gguf should report modified=true");
        CHECK(!res.backup_path.empty() && fs::exists(res.backup_path), "backup .bak file must exist");

        const auto after = newt::inspect_gguf(p.string(), true);
        CHECK(after.valid(), "repaired GGUF must be valid");
        CHECK(after.issues.empty(), "repaired GGUF should have zero issues");
        CHECK(after.architecture == "qwen2", "repaired architecture should be inferred as qwen2");
        CHECK(after.has_chat_template, "chat template should be injected");
        CHECK(after.model_name == "Repaired Test Model", "custom KV string should be present");

        // Verify GGML's official parser loads the repaired file cleanly!
        struct gguf_init_params gp = { true, nullptr };
        struct gguf_context * ctx = gguf_init_from_file(p.string().c_str(), gp);
        CHECK(ctx != nullptr, "gguf_init_from_file must accept repaired GGUF");
        if (ctx) {
            CHECK(gguf_get_n_tensors(ctx) == 1, "repaired GGUF should have 1 tensor");
            const int arch_id = gguf_find_key(ctx, "general.architecture");
            CHECK(arch_id >= 0 && std::string(gguf_get_val_str(ctx, arch_id)) == "qwen2", "GGML reads general.architecture == qwen2");
            const int tpl_id = gguf_find_key(ctx, "tokenizer.chat_template");
            CHECK(tpl_id >= 0, "GGML reads injected tokenizer.chat_template");
            gguf_free(ctx);
        }
    }

    // 6. Big-endian GGUF repair to little-endian
    {
        const fs::path p = tmp / "big-endian.gguf";
        synth_opts o;
        o.big_endian = true;
        write_bytes(p, build_synthetic_gguf(o));

        const auto before = newt::inspect_gguf(p.string(), false);
        CHECK(before.big_endian, "should detect big-endian GGUF");
        CHECK(has_issue_code(before, "BIG_ENDIAN"), "should report BIG_ENDIAN");

        const fs::path out_p = tmp / "converted-le.gguf";
        newt::gguf_repair_options ro;
        ro.output_path = out_p.string();
        const auto res = newt::repair_gguf(p.string(), ro);
        CHECK(res.ok && res.modified, "big-endian repair should succeed");

        const auto after = newt::inspect_gguf(out_p.string(), false);
        CHECK(after.valid() && !after.big_endian, "converted file should be valid little-endian GGUF");

        struct gguf_init_params gp = { true, nullptr };
        struct gguf_context * ctx = gguf_init_from_file(out_p.string().c_str(), gp);
        CHECK(ctx != nullptr, "gguf_init_from_file must load converted little-endian GGUF");
        if (ctx) {
            gguf_free(ctx);
        }
    }

    // 7. Missing split shard detection
    {
        const fs::path shard1 = tmp / "split-model-00001-of-00002.gguf";
        write_bytes(shard1, build_synthetic_gguf(synth_opts{}));
        const auto info = newt::inspect_gguf(shard1.string(), false);
        CHECK(info.split_count == 2, "should detect split_count == 2");
        CHECK(info.missing_shards.size() == 1, "should detect 1 missing shard");
        CHECK(has_issue_code(info, "MISSING_SHARD"), "should report MISSING_SHARD");
        CHECK(!info.valid(), "missing shard should mark model invalid");
    }
}

void test_hardware_fit() {
    newt::gguf_inspection m8b;
    m8b.magic_ok = true;
    m8b.version = 3;
    m8b.file_size = 4800ULL * 1024 * 1024;
    m8b.total_shards_size = m8b.file_size;
    m8b.n_layers = 32;
    m8b.embedding_length = 4096;
    m8b.head_count = 32;
    m8b.head_count_kv = 8;
    m8b.context_length = 8192;
    m8b.quant_label = "Q4_K_M";

    // Case A: 24 GiB discrete GPU -> FITS_GPU
    {
        newt::hardware_info hw;
        hw.total_vram = 24ULL * 1024 * 1024 * 1024;
        hw.free_vram  = 22ULL * 1024 * 1024 * 1024;
        hw.host_ram_total = 64ULL * 1024 * 1024 * 1024;
        hw.host_ram_available = 48ULL * 1024 * 1024 * 1024;
        hw.cpu_physical_cores = 16;

        const auto fit = newt::check_model_fit(m8b, hw, 4096, false);
        CHECK(fit.verdict == newt::fit_verdict::FITS_GPU, "8B Q4_K_M must fit 24 GiB GPU");
        CHECK(fit.n_gpu_layers == 999, "full offload should set -ngl 999");
        CHECK(fit.use_flash_attn, "full GPU should enable flash attention");
    }

    // Case B: 4 GiB GPU + 32 GiB RAM -> PARTIAL_OFFLOAD
    {
        newt::hardware_info hw;
        hw.total_vram = 4ULL * 1024 * 1024 * 1024;
        hw.free_vram  = 4ULL * 1024 * 1024 * 1024;
        hw.host_ram_total = 32ULL * 1024 * 1024 * 1024;
        hw.host_ram_available = 24ULL * 1024 * 1024 * 1024;
        hw.cpu_physical_cores = 8;

        const auto fit = newt::check_model_fit(m8b, hw, 4096, false);
        CHECK(fit.verdict == newt::fit_verdict::PARTIAL_OFFLOAD, "8B Q4_K_M on 4 GiB VRAM + 32 GiB RAM should be PARTIAL_OFFLOAD");
        CHECK(fit.n_gpu_layers > 0 && fit.n_gpu_layers < 32, "partial offload layers must be between 1 and 31");
    }

    // Case C: CPU-only 16 GiB RAM -> CPU_ONLY
    {
        newt::hardware_info hw;
        hw.host_ram_total = 16ULL * 1024 * 1024 * 1024;
        hw.host_ram_available = 12ULL * 1024 * 1024 * 1024;
        hw.cpu_physical_cores = 8;

        const auto fit = newt::check_model_fit(m8b, hw, 4096, false);
        CHECK(fit.verdict == newt::fit_verdict::CPU_ONLY, "8B Q4_K_M on CPU 16 GiB should be CPU_ONLY");
        CHECK(fit.n_gpu_layers == 0, "CPU_ONLY must set n_gpu_layers = 0");
    }

    // Case D: 4 GiB unified RAM -> WONT_FIT
    {
        newt::hardware_info hw;
        hw.total_vram = 4ULL * 1024 * 1024 * 1024;
        hw.free_vram  = 3ULL * 1024 * 1024 * 1024;
        hw.host_ram_total = 4ULL * 1024 * 1024 * 1024;
        hw.host_ram_available = 3ULL * 1024 * 1024 * 1024;
        hw.unified_memory = true;
        hw.cpu_physical_cores = 4;

        const auto fit = newt::check_model_fit(m8b, hw, 4096, false);
        CHECK(fit.verdict == newt::fit_verdict::WONT_FIT, "8B Q4_K_M on 4 GiB unified must be WONT_FIT");
    }

    // Case E: Broken GGUF -> BROKEN_GGUF
    {
        newt::gguf_inspection broken;
        broken.magic_ok = false;
        broken.issues.push_back({ newt::gguf_issue_severity::ERR, "BAD_MAGIC", "bad", "", false });
        newt::hardware_info hw;
        hw.host_ram_total = 64ULL * 1024 * 1024 * 1024;
        hw.host_ram_available = 64ULL * 1024 * 1024 * 1024;
        const auto fit = newt::check_model_fit(broken, hw, 4096, false);
        CHECK(fit.verdict == newt::fit_verdict::BROKEN_GGUF, "broken GGUF must yield BROKEN_GGUF verdict");
    }
}

void test_aliases_and_discovery(const fs::path & tmp) {
    CHECK(newt::resolve_model_alias("llama3.2") == "bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_K_M", "alias llama3.2");
    CHECK(newt::resolve_model_alias("qwen3:Q8_0") == "unsloth/Qwen3-8B-GGUF:Q8_0", "alias with custom quant");
    CHECK(newt::resolve_model_alias("myorg/custom-gguf:IQ4_XS") == "myorg/custom-gguf:IQ4_XS", "passthrough org/repo");

    const fs::path disc_dir = tmp / "discovery";
    const auto gguf_bytes = build_synthetic_gguf(synth_opts{});

    // Regular model + paired mmproj + complete 2-part split
    write_bytes(disc_dir / "vision" / "my-vlm.gguf", gguf_bytes);
    write_bytes(disc_dir / "vision" / "mmproj-my-vlm-f16.gguf", gguf_bytes);
    write_bytes(disc_dir / "sharded-00001-of-00002.gguf", gguf_bytes);
    write_bytes(disc_dir / "sharded-00002-of-00002.gguf", gguf_bytes);

    // Mock Ollama store
    const std::string fake_digest = "sha256:0123456789abcdef";
    write_bytes(disc_dir / "blobs" / "sha256-0123456789abcdef", gguf_bytes);
    const fs::path manifest_path = disc_dir / "manifests" / "registry.ollama.ai" / "library" / "tiny-ollama" / "latest";
    fs::create_directories(manifest_path.parent_path());
    {
        std::ofstream mf(manifest_path);
        mf << R"({"layers":[{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:0123456789abcdef"}]})";
    }

    newt::hardware_info hw;
    hw.host_ram_total = 32ULL * 1024 * 1024 * 1024;
    hw.host_ram_available = 24ULL * 1024 * 1024 * 1024;
    hw.cpu_physical_cores = 8;

    const auto models = newt::discover_local_models(hw, { disc_dir.string() }, false);
    // Expected: my-vlm (mmproj excluded as standalone, paired instead), sharded (deduped to 1), tiny-ollama:latest
    CHECK(models.size() == 3, "should discover exactly 3 logical models (got " + std::to_string(models.size()) + ")");

    bool found_vlm = false;
    bool found_ollama = false;
    bool found_sharded = false;
    for (const auto & m : models) {
        if (m.name == "my-vlm") {
            found_vlm = true;
            CHECK(!m.mmproj_path.empty(), "my-vlm should auto-pair sibling mmproj");
        } else if (m.name == "tiny-ollama:latest") {
            found_ollama = true;
            CHECK(m.source == "ollama", "tiny-ollama should have source == ollama");
        } else if (m.name == "sharded") {
            found_sharded = true;
            CHECK(m.info.split_count == 2 && m.info.missing_shards.empty(), "sharded should show 2/2 present");
        }
    }
    CHECK(found_vlm, "should find my-vlm");
    CHECK(found_ollama, "should find Ollama manifest model");
    CHECK(found_sharded, "should find deduplicated sharded model");
}

void test_tui_utf8_helpers() {
    CHECK(newt::utf8_display_width("✓ GPU") == 5, "utf8_display_width handles multi-byte symbols");
    CHECK(newt::utf8_display_width("\033[32m✓ GPU\033[0m") == 5, "utf8_display_width skips ANSI CSI escapes");
    CHECK(newt::utf8_display_width(newt::utf8_truncate("abcdefghij", 5)) == 5, "utf8_truncate clips to exact width");
    CHECK(newt::utf8_display_width(newt::utf8_pad("hi", 8)) == 8, "utf8_pad pads to exact width");
    CHECK(newt::utf8_display_width(newt::make_progress_bar(0.5, 10)) == 10, "make_progress_bar has exact column width");
}

} // namespace

int main() {
    const fs::path tmp = fs::temp_directory_path() / "newt-unit-test-tmp";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);

    test_gguf_inspect_and_repair(tmp);
    test_hardware_fit();
    test_aliases_and_discovery(tmp);
    test_tui_utf8_helpers();

    fs::remove_all(tmp, ec);

    if (g_failures == 0) {
        std::cout << "[PASS] test-newt: all assertions passed!\n";
        return 0;
    }
    std::cerr << "[FAIL] test-newt: " << g_failures << " failure(s).\n";
    return 1;
}
