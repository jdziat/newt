#include "newt-chat.h"
#include "newt-config.h"
#include "newt-gguf.h"
#include "newt-hardware.h"
#include "newt-models.h"
#include "newt-runner.h"
#include "newt-tui.h"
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

void append_kv_u32_arr(std::vector<uint8_t> & buf, const std::string & k, const std::vector<uint32_t> & vals, bool be = false) {
    append_str(buf, k, be);
    if (be) {
        append_be<uint32_t>(buf, static_cast<uint32_t>(GGUF_TYPE_ARRAY));
        append_be<uint32_t>(buf, static_cast<uint32_t>(GGUF_TYPE_UINT32));
        append_be<uint64_t>(buf, static_cast<uint64_t>(vals.size()));
        for (uint32_t v : vals) append_be<uint32_t>(buf, v);
    } else {
        append_le<uint32_t>(buf, static_cast<uint32_t>(GGUF_TYPE_ARRAY));
        append_le<uint32_t>(buf, static_cast<uint32_t>(GGUF_TYPE_UINT32));
        append_le<uint64_t>(buf, static_cast<uint64_t>(vals.size()));
        for (uint32_t v : vals) append_le<uint32_t>(buf, v);
    }
}

struct synth_opts {
    bool big_endian = false;
    bool include_arch = true;
    std::string arch_prefix = "llama";
    bool include_chat_template = true;
    bool duplicate_kv = false;
    uint32_t file_type = 15; // Q4_K_M
    uint32_t bad_alignment = 0;
    size_t trailing_garbage = 0;
    bool truncate_payload = false;
    bool inject_nan = false;
    uint32_t embedding_length = 4096;
    std::string general_type;
    std::string base_model_name;
    std::string tensor_name = "blk.0.attn_norm.weight";
    uint32_t vision_projection_dim = 0;
    uint32_t dflash_selector_rank = 0;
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
    if (!o.general_type.empty()) n_kv++;
    if (!o.base_model_name.empty()) n_kv++;
    if (o.vision_projection_dim > 0) n_kv++;
    if (o.dflash_selector_rank > 0) n_kv++;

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
    if (!o.general_type.empty()) {
        append_kv_str(buf, "general.type", o.general_type, be);
    }
    if (!o.base_model_name.empty()) {
        append_kv_str(buf, "general.base_model.0.name", o.base_model_name, be);
    }
    append_kv_u32(buf, o.arch_prefix + ".block_count", 32, be);
    append_kv_u32(buf, o.arch_prefix + ".context_length", 8192, be);
    append_kv_u32(buf, o.arch_prefix + ".embedding_length", o.embedding_length, be);
    append_kv_u32(buf, "general.file_type", o.file_type, be);
    if (o.vision_projection_dim > 0) {
        append_kv_u32(buf, "clip.vision.projection_dim", o.vision_projection_dim, be);
    }
    if (o.dflash_selector_rank > 0) {
        append_kv_u32(buf, "dflash.selector_rank", o.dflash_selector_rank, be);
    }
    if (o.duplicate_kv) {
        append_kv_u32(buf, "general.file_type", o.file_type, be);
    }
    if (o.include_chat_template) {
        append_kv_str(buf, "tokenizer.chat_template", "{{ bos_token }}{% for m in messages %}{{ m.content }}{% endfor %}", be);
    }
    if (o.bad_alignment > 0) {
        append_kv_u32(buf, "general.alignment", o.bad_alignment, be);
    }

    // 1 F32 tensor of 16 floats (64 bytes)
    append_str(buf, o.tensor_name, be);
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

    // 8. PolarQuant / custom file_type labels (PQ4_1 = 50, PTQ1_0 = 143)
    {
        synth_opts o;
        o.file_type = 50; // LLAMA_FTYPE_MOSTLY_PQ4_1
        const fs::path p = tmp / "pq4_1.gguf";
        write_bytes(p, build_synthetic_gguf(o));
        const auto info = newt::inspect_gguf(p.string(), false);
        CHECK(info.valid(), "PQ4_1 GGUF should pass inspect_gguf");
        CHECK(info.quant_label == "PQ4_1", "file_type 50 should map to PQ4_1 (got " + info.quant_label + ")");

        o.file_type = 143; // LLAMA_FTYPE_MOSTLY_PTQ1_0
        const fs::path p2 = tmp / "ptq1_0.gguf";
        write_bytes(p2, build_synthetic_gguf(o));
        const auto info2 = newt::inspect_gguf(p2.string(), false);
        CHECK(info2.quant_label == "PTQ1_0", "file_type 143 should map to PTQ1_0 (got " + info2.quant_label + ")");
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

    // Case F: Inkling2-Loop on discrete GPU -> auto-recommends ngram-simple speculative decoding
    {
        newt::gguf_inspection ink = m8b;
        ink.architecture = "inkling2_loop";
        newt::hardware_info hw;
        hw.total_vram = 24ULL * 1024 * 1024 * 1024;
        hw.free_vram  = 22ULL * 1024 * 1024 * 1024;
        hw.host_ram_total = 64ULL * 1024 * 1024 * 1024;
        hw.host_ram_available = 48ULL * 1024 * 1024 * 1024;
        hw.cpu_physical_cores = 16;

        const auto fit = newt::check_model_fit(ink, hw, 4096, false);
        CHECK(fit.verdict == newt::fit_verdict::FITS_GPU, "inkling2_loop must fit 24 GiB GPU");
        bool has_ngram_simple = false;
        for (size_t i = 0; i + 1 < fit.recommended_args.size(); ++i) {
            if (fit.recommended_args[i] == "--spec-type" && fit.recommended_args[i + 1] == "ngram-simple") {
                has_ngram_simple = true;
            }
        }
        CHECK(has_ngram_simple, "inkling2_loop GPU fit must recommend --spec-type ngram-simple");

        newt::model_launch_profile prof;
        prof.spec_mode = "ngram";
        prof.draft_max = 8;
        const auto args = prof.to_extra_args(false);
        bool prof_has_ngram_simple = false;
        bool prof_has_ngram_size_m = false;
        bool prof_has_removed_flag = false;
        for (size_t i = 0; i < args.size(); ++i) {
            if (i + 1 < args.size() && args[i] == "--spec-type" && args[i + 1] == "ngram-simple") {
                prof_has_ngram_simple = true;
            }
            if (i + 1 < args.size() && args[i] == "--spec-ngram-simple-size-m" && args[i + 1] == "8") {
                prof_has_ngram_size_m = true;
            }
            if (args[i] == "--draft-min" || args[i] == "--draft-max") {
                prof_has_removed_flag = true;
            }
        }
        CHECK(prof_has_ngram_simple, "launch profile spec_mode=ngram must emit --spec-type ngram-simple");
        CHECK(prof_has_ngram_size_m, "launch profile spec_mode=ngram must emit --spec-ngram-simple-size-m");
        CHECK(!prof_has_removed_flag, "launch profile must not emit removed --draft-min/--draft-max flags");

        newt::model_launch_profile mtp_prof;
        mtp_prof.spec_mode = "mtp";
        mtp_prof.draft_max = 3;
        const auto mtp_args = mtp_prof.to_extra_args(false);
        bool has_spec_draft_n_max = false;
        for (size_t i = 0; i < mtp_args.size(); ++i) {
            if (i + 1 < mtp_args.size() && mtp_args[i] == "--spec-draft-n-max" && mtp_args[i + 1] == "3") {
                has_spec_draft_n_max = true;
            }
            CHECK(mtp_args[i] != "--draft-max" && mtp_args[i] != "--draft-min", "mtp profile must not emit removed flags");
        }
        CHECK(has_spec_draft_n_max, "launch profile spec_mode=mtp must emit --spec-draft-n-max");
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
    CHECK(newt::utf8_display_width("日本語") == 6, "CJK characters have display width 2 each");
    CHECK(newt::utf8_display_width(newt::utf8_truncate("abcdefghij", 5)) == 5, "utf8_truncate clips to exact width");
    CHECK(newt::utf8_display_width(newt::utf8_pad("hi", 8)) == 8, "utf8_pad pads to exact width");
    CHECK(newt::utf8_display_width(newt::make_progress_bar(0.5, 10)) == 10, "make_progress_bar has exact column width");
    CHECK(newt::utf8_display_width(newt::make_subcell_bar(0.37, 16)) == 16, "make_subcell_bar has exact column width");
    CHECK(newt::utf8_display_width(newt::make_sparkline({ 10.0, 40.0, 80.0, 20.0 }, 12)) == 12, "make_sparkline has exact column width");

    const auto wrapped = newt::wrap_text_lines("hello world this is a long line for wrapping", 12);
    CHECK(wrapped.size() >= 3, "wrap_text_lines wraps long paragraphs");
    for (const auto & ln : wrapped) {
        CHECK(newt::utf8_display_width(ln) <= 12, "wrapped line must not exceed max_cols");
    }
}

void test_tui_screen_engine() {
    // 1. Escape & SGR-1006 mouse parser
    {
        newt::tui_event ev;
        CHECK(newt::parse_escape_sequence("[A", ev) && ev.key == newt::tui_key::UP, "parse UP");
        CHECK(newt::parse_escape_sequence("[Z", ev) && ev.key == newt::tui_key::SHIFT_TAB, "parse SHIFT_TAB");
        CHECK(newt::parse_escape_sequence("[5~", ev) && ev.key == newt::tui_key::PAGE_UP, "parse PAGE_UP");
        CHECK(newt::parse_escape_sequence("[6~", ev) && ev.key == newt::tui_key::PAGE_DOWN, "parse PAGE_DOWN");
        CHECK(newt::parse_escape_sequence("[3~", ev) && ev.key == newt::tui_key::DEL, "parse DEL");
        CHECK(newt::parse_escape_sequence("OP", ev) && ev.key == newt::tui_key::F1, "parse F1");

        CHECK(newt::parse_escape_sequence("[<0;15;4M", ev) &&
              ev.key == newt::tui_key::MOUSE &&
              ev.mouse_action == newt::tui_mouse_action::PRESS &&
              ev.mouse_button == 0 && ev.mouse_col == 15 && ev.mouse_row == 4, "parse SGR left click");
        CHECK(newt::parse_escape_sequence("[<64;20;10M", ev) &&
              ev.key == newt::tui_key::MOUSE &&
              ev.mouse_action == newt::tui_mouse_action::SCROLL_UP, "parse SGR scroll up");
        CHECK(newt::parse_escape_sequence("[<65;20;10M", ev) &&
              ev.key == newt::tui_key::MOUSE &&
              ev.mouse_action == newt::tui_mouse_action::SCROLL_DOWN, "parse SGR scroll down");
    }

    // 2. Virtual double-buffered diffing & TrueColor
    {
        newt::tui_screen scr;
        scr.init_virtual(60, 16, newt::color_depth::TRUECOLOR);
        scr.begin_frame();
        scr.draw_panel(1, 1, 60, 16, "Test Panel", "Right", true, false);
        scr.put_text(3, 3, 20, "Hello 日本語", { scr.palette().fg_primary, scr.palette().bg_panel, newt::ATTR_BOLD });
        // Out-of-bounds calls must be safe no-ops
        scr.put_text(-5, 999, 50, "OOB", { scr.palette().fg_primary, scr.palette().bg_panel, 0 });
        scr.flush();

        const std::string f1 = scr.last_frame_ansi();
        CHECK(f1.find("\033[?2026h") != std::string::npos, "flush must emit DEC sync begin");
        CHECK(f1.find("\033[?2026l") != std::string::npos, "flush must emit DEC sync end");
        CHECK(f1.find("\033[38;2;") != std::string::npos, "TRUECOLOR must emit 24-bit RGB SGR");
        CHECK(newt::utf8_display_width(scr.row_text(3)) == 60, "row with wide CJK must preserve exact screen width");

        // Second identical frame must emit minimal diff (zero cell updates)
        scr.begin_frame();
        scr.draw_panel(1, 1, 60, 16, "Test Panel", "Right", true, false);
        scr.put_text(3, 3, 20, "Hello 日本語", { scr.palette().fg_primary, scr.palette().bg_panel, newt::ATTR_BOLD });
        scr.flush();
        const std::string f2 = scr.last_frame_ansi();
        CHECK(f2.size() < 40, "identical second frame must produce empty diff (got " + std::to_string(f2.size()) + " bytes)");
    }

    // 3. NO_COLOR mode emits zero ANSI color codes
    {
        newt::tui_screen scr;
        scr.init_virtual(50, 14, newt::color_depth::NONE);
        scr.begin_frame();
        scr.draw_panel(1, 1, 50, 14, "NoColor", "", true, false);
        scr.flush();
        const std::string f = scr.last_frame_ansi();
        CHECK(f.find("38;2;") == std::string::npos && f.find("38;5;") == std::string::npos,
              "color_depth::NONE must not emit color escape sequences");
    }
}

void test_config_persistence(const fs::path & tmp) {
    const fs::path cfg_path = tmp / "config.json";
    newt::newt_config cfg;
    cfg.theme = "midnight";
    cfg.sort_mode = "size";
    cfg.default_port = 9090;
    cfg.show_thinking = false;
    cfg.extra_dirs = { "/data/models-a", "/data/models-b" };

    newt::model_launch_profile p;
    p.ctx_size = 32768;
    p.n_gpu_layers = 40;
    p.flash_attn = 1;
    p.spec_mode = "zaya";
    p.draft_max = 7;
    p.reasoning_budget = 2048;
    p.temperature = 0.4;
    p.port = 8088;
    cfg.model_profiles["/data/models-a/test.gguf"] = p;

    newt::bench_cache_entry b;
    b.pp_tps = 1512.4;
    b.tg_tps = 186.9;
    b.file_size = 4800000000ull;
    b.timestamp = "2026-01-01 12:00";
    cfg.bench_cache["/data/models-a/test.gguf"] = b;

    CHECK(newt::save_config(cfg, cfg_path.string()), "save_config should succeed");
    const auto loaded = newt::load_config(cfg_path.string());
    CHECK(loaded.theme == "midnight", "theme round-trip");
    CHECK(loaded.sort_mode == "size", "sort_mode round-trip");
    CHECK(loaded.default_port == 9090, "default_port round-trip");
    CHECK(!loaded.show_thinking, "show_thinking round-trip");
    CHECK(loaded.extra_dirs.size() == 2 && loaded.extra_dirs[1] == "/data/models-b", "extra_dirs round-trip");
    CHECK(loaded.model_profiles.count("/data/models-a/test.gguf") == 1, "model_profiles round-trip");
    CHECK(loaded.model_profiles.at("/data/models-a/test.gguf").ctx_size == 32768, "profile ctx_size round-trip");
    CHECK(loaded.bench_cache.count("/data/models-a/test.gguf") == 1, "bench_cache round-trip");
    CHECK(std::abs(loaded.bench_cache.at("/data/models-a/test.gguf").tg_tps - 186.9) < 0.01, "bench tg_tps round-trip");

    const auto extra = p.to_extra_args(false);
    CHECK(!extra.empty(), "to_extra_args should emit CLI overrides");
}

void test_chat_sse_and_think_parser() {
    // 1. SSE parsing
    {
        const auto d1 = newt::parse_sse_chat_line(
            R"(data: {"choices":[{"delta":{"content":"Hello","reasoning_content":"Plan"}}],"timings":{"predicted_per_second":142.5,"predicted_n":32}})");
        CHECK(d1.valid && !d1.is_done, "valid SSE delta");
        CHECK(d1.content == "Hello", "SSE content parsed");
        CHECK(d1.reasoning == "Plan", "SSE reasoning_content parsed");
        CHECK(std::abs(d1.predicted_per_second - 142.5) < 0.01 && d1.predicted_n == 32, "SSE timings parsed");

        const auto d_done = newt::parse_sse_chat_line("data: [DONE]");
        CHECK(d_done.valid && d_done.is_done, "SSE [DONE] parsed");

        const auto d_comment = newt::parse_sse_chat_line(": keepalive");
        CHECK(!d_comment.valid, "SSE comment ignored");
    }

    // 2. Inline <think> separation
    {
        std::string think, ans;
        newt::split_inline_think_tags("<think>step 1\nstep 2</think>\nFinal answer.", think, ans);
        CHECK(think == "step 1\nstep 2", "explicit <think> extracted");
        CHECK(ans == "Final answer.", "answer after </think> extracted");

        newt::split_inline_think_tags("implicit reasoning</think>\nDone!", think, ans);
        CHECK(think == "implicit reasoning", "implicit opening think extracted");
        CHECK(ans == "Done!", "answer after implicit </think> extracted");

        newt::split_inline_think_tags("No think tags at all.", think, ans);
        CHECK(think.empty() && ans == "No think tags at all.", "plain response untouched");
    }
}

void test_model_removal(const fs::path & tmp) {
    const fs::path rm_dir = tmp / "removal";
    const auto bytes = build_synthetic_gguf(synth_opts{});
    const fs::path s1 = rm_dir / "rmtest-00001-of-00002.gguf";
    const fs::path s2 = rm_dir / "rmtest-00002-of-00002.gguf";
    write_bytes(s1, bytes);
    write_bytes(s2, bytes);

    newt::hardware_info hw;
    hw.host_ram_total = 32ULL << 30;
    hw.host_ram_available = 24ULL << 30;
    const auto models = newt::discover_local_models(hw, { rm_dir.string() }, false);
    CHECK(models.size() == 1, "should discover 1 sharded model for removal");
    if (!models.empty()) {
        size_t n_rm = 0;
        uint64_t freed = 0;
        std::string err;
        CHECK(newt::remove_local_model(models[0], n_rm, freed, err), "remove_local_model should remove split shards: " + err);
        CHECK(n_rm == 2 && freed == bytes.size() * 2, "should remove both shards");
        CHECK(!fs::exists(s1) && !fs::exists(s2), "both shard files should be deleted");
    }

    // Ollama-managed models must be protected from direct file deletion
    newt::local_model ollama_m;
    ollama_m.source = "ollama";
    ollama_m.name = "test:latest";
    ollama_m.path = s1.string();
    size_t n_rm = 0;
    uint64_t freed = 0;
    std::string err;
    CHECK(!newt::remove_local_model(ollama_m, n_rm, freed, err), "ollama models must refuse direct deletion");
}

void test_headless_tui_all_views_and_sizes() {
    newt::hardware_info hw;
    hw.os_name = "Linux";
    hw.arch_name = "x86_64";
    hw.cpu_physical_cores = 16;
    hw.cpu_threads = 32;
    hw.host_ram_total = 64ULL << 30;
    hw.host_ram_available = 48ULL << 30;
    hw.total_vram = 24ULL << 30;
    hw.free_vram = 20ULL << 30;
    hw.backend_summary = "Test GPU (24.0 GiB)";
    newt::hardware_device dev;
    dev.name = "GPU0";
    dev.description = "Test GPU 24GB";
    dev.type = "GPU";
    dev.is_gpu = true;
    dev.memory_total = 24ULL << 30;
    dev.memory_free = 20ULL << 30;
    hw.devices.push_back(dev);

    newt::local_model m;
    m.name = "TestModel-8B-Q4_K_M";
    m.source = "newt";
    m.path = "/models/test-8b.gguf";
    m.info.magic_ok = true;
    m.info.version = 3;
    m.info.architecture = "llama";
    m.info.quant_label = "Q4_K_M";
    m.info.file_size = 4800ULL * 1024 * 1024;
    m.info.total_shards_size = m.info.file_size;
    m.info.param_count = 8000000000ull;
    m.info.n_layers = 32;
    m.info.context_length = 16384;
    m.info.has_chat_template = true;
    m.info.has_zaya_diff = true;
    m.info.kv_preview.push_back({ "general.architecture", "llama" });
    m.info.kv_preview.push_back({ "llama.context_length", "16384" });
    m.info.tensors.push_back({ "blk.0.attn_q.weight", { 4096, 4096 }, GGML_TYPE_Q4_K, 0, 9437184 });
    m.fit = newt::check_model_fit(m.info, hw, 8192, false);

    newt::server_record srv;
    srv.pid = 4242;
    srv.model_name = m.name;
    srv.model_path = m.path;
    srv.host = "127.0.0.1";
    srv.port = 8080;
    srv.url = "http://127.0.0.1:8080";
    srv.alive = true;
    srv.healthy = true;

    const std::vector<std::pair<int, int>> sizes = { { 60, 20 }, { 80, 24 }, { 120, 36 }, { 160, 44 } };
    for (const auto & [w, h] : sizes) {
        for (int tab = 0; tab < 5; ++tab) {
            newt::tui_preview_options opts;
            opts.width = w;
            opts.height = h;
            opts.tab = tab;
            opts.theme = static_cast<newt::tui_theme_id>(tab % 4);
            const auto res = newt::render_tui_preview(opts, hw, { m }, { srv });
            CHECK(static_cast<int>(res.rows.size()) == h, "rendered row count matches height");
            CHECK(res.rows[0].find("newt") != std::string::npos, "header contains newt brand mark");
            for (int r = 0; r < h; ++r) {
                CHECK(static_cast<int>(newt::utf8_display_width(res.rows[static_cast<size_t>(r)])) == w,
                      "row display width must match terminal width at " + std::to_string(w) + "x" + std::to_string(h) + " tab=" + std::to_string(tab));
            }
        }
    }

    // Verify Doctor KV & Tensor sub-views + all 3 power modals
    for (int sub = 0; sub < 3; ++sub) {
        newt::tui_preview_options opts;
        opts.width = 120;
        opts.height = 36;
        opts.tab = 3;
        opts.doctor_subtab = sub;
        const auto res = newt::render_tui_preview(opts, hw, { m }, { srv });
        CHECK(static_cast<int>(res.rows.size()) == 36, "doctor subtab rendered cleanly");
    }
    for (int m_i = 0; m_i < 3; ++m_i) {
        newt::tui_preview_options opts;
        opts.width = 120;
        opts.height = 36;
        opts.open_palette       = (m_i == 0);
        opts.open_launch_config = (m_i == 1);
        opts.open_help          = (m_i == 2);
        const auto res = newt::render_tui_preview(opts, hw, { m }, { srv });
        CHECK(static_cast<int>(res.rows.size()) == 36, "modal rendered cleanly");
    }
}

void test_build_chat_args() {
    newt::local_model model;
    model.path = "/tmp/model.gguf";
    model.mmproj_path = "/tmp/mmproj.gguf";

    newt::model_fit_report fit;
    fit.recommended_args = { "-ngl", "99", "-c", "8192", "-fa", "on" };

    const auto args = newt::build_chat_args(model, fit, { "-c", "4096" });
    bool has_model = false;
    bool has_mmproj = false;
    bool has_ngl = false;
    bool has_user_ctx = false;
    bool has_rec_ctx = false;
    bool has_cnv = false;
    for (size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "-cnv" || args[i] == "--conversation") {
            has_cnv = true;
        }
        if (i + 1 < args.size()) {
            if (args[i] == "-m" && args[i + 1] == model.path) has_model = true;
            if (args[i] == "-mm" && args[i + 1] == model.mmproj_path) has_mmproj = true;
            if (args[i] == "-ngl" && args[i + 1] == "99") has_ngl = true;
            if (args[i] == "-c" && args[i + 1] == "4096") has_user_ctx = true;
            if (args[i] == "-c" && args[i + 1] == "8192") has_rec_ctx = true;
        }
    }
    CHECK(has_model, "build_chat_args must include -m <model>");
    CHECK(has_mmproj, "build_chat_args must include -mm <mmproj>");
    CHECK(has_ngl, "build_chat_args must include recommended -ngl");
    CHECK(has_user_ctx && !has_rec_ctx, "build_chat_args must respect user -c override");
    CHECK(!has_cnv, "build_chat_args must not pass -cnv/--conversation to llama-cli");

    // Passing --spec-type draft-dflash2 or --spec-draft-n-max must preserve recommended --model-draft and -ngld
    {
        newt::model_fit_report dfit;
        dfit.recommended_args = {
            "-ngl", "999", "-c", "16384", "-fa", "on", "--jinja",
            "--model-draft", "/tmp/draft-dflash2.gguf",
            "--spec-type", "draft-dflash2",
            "--spec-draft-n-max", "3",
            "-ngld", "99"
        };
        const auto kept = newt::build_chat_args(model, dfit, { "--spec-draft-n-max", "5" });
        bool kept_draft = false;
        bool kept_ngld = false;
        bool kept_type = false;
        bool kept_user_nmax = false;
        bool dropped_rec_nmax = true;
        for (size_t i = 0; i + 1 < kept.size(); ++i) {
            if (kept[i] == "--model-draft" && kept[i + 1] == "/tmp/draft-dflash2.gguf") kept_draft = true;
            if (kept[i] == "-ngld" && kept[i + 1] == "99") kept_ngld = true;
            if (kept[i] == "--spec-type" && kept[i + 1] == "draft-dflash2") kept_type = true;
            if (kept[i] == "--spec-draft-n-max" && kept[i + 1] == "5") kept_user_nmax = true;
            if (kept[i] == "--spec-draft-n-max" && kept[i + 1] == "3") dropped_rec_nmax = false;
        }
        CHECK(kept_draft && kept_ngld && kept_type && kept_user_nmax && dropped_rec_nmax,
              "build_chat_args must preserve --model-draft/-ngld when overriding --spec-draft-n-max");

        const auto disabled = newt::build_chat_args(model, dfit, { "--spec-type", "none" });
        bool still_has_draft = false;
        for (const auto & a : disabled) {
            if (a == "--model-draft" || a == "-ngld") still_has_draft = true;
        }
        CHECK(!still_has_draft, "build_chat_args must drop --model-draft/-ngld when user sets --spec-type none");
    }
}

void test_muse_glimmer_and_dflash2(const fs::path & tmp) {
    const fs::path dir = tmp / "muse-glimmer";

    synth_opts base_o;
    base_o.arch_prefix = "muse-glimmer";
    base_o.embedding_length = 6656;
    base_o.base_model_name = "Muse-Glimmer-1.5-30B";
    base_o.file_type = 32; // BF16

    synth_opts dflash2_o;
    dflash2_o.arch_prefix = "dflash";
    dflash2_o.embedding_length = 6656;
    dflash2_o.base_model_name = "Muse-Glimmer-1.5-30B";
    dflash2_o.include_chat_template = false;
    dflash2_o.dflash_selector_rank = 256;
    dflash2_o.tensor_name = "selector_hidden.weight";
    dflash2_o.file_type = 7; // Q8_0

    synth_opts mmproj_o;
    mmproj_o.arch_prefix = "clip";
    mmproj_o.general_type = "mmproj";
    mmproj_o.embedding_length = 1152;
    mmproj_o.vision_projection_dim = 6656;
    mmproj_o.include_chat_template = false;
    mmproj_o.file_type = 32; // BF16

    synth_opts other_o;
    other_o.arch_prefix = "llama";
    other_o.embedding_length = 4096;

    const fs::path root_model  = dir / "Muse-Glimmer-1.5-30B-FLUTE4-RLVR.gguf";
    const fs::path bf16_s1     = dir / "BF16" / "Muse-Glimmer-1.5-30B-BF16-RLVR-00001-of-00002.gguf";
    const fs::path bf16_s2     = dir / "BF16" / "Muse-Glimmer-1.5-30B-BF16-RLVR-00002-of-00002.gguf";
    const fs::path dflash2_p   = dir / "Muse-Glimmer-1.5-30B-DFlash2-Q8_0.gguf";
    const fs::path mmproj_p    = dir / "Muse-Glimmer-1.5-30B-Vision-mmproj-BF16.gguf";
    const fs::path unrelated_p = dir / "Unrelated-8B-Q4_K_M.gguf";

    write_bytes(root_model,  build_synthetic_gguf(base_o));
    write_bytes(bf16_s1,     build_synthetic_gguf(base_o));
    write_bytes(bf16_s2,     build_synthetic_gguf(base_o));
    write_bytes(dflash2_p,   build_synthetic_gguf(dflash2_o));
    write_bytes(mmproj_p,    build_synthetic_gguf(mmproj_o));
    write_bytes(unrelated_p, build_synthetic_gguf(other_o));

    // 1. GGUF inspection classifies DFlash2 & mmproj cleanly with no MISSING_CHAT_TEMPLATE warning
    const auto d_info = newt::inspect_gguf(dflash2_p.string(), false);
    CHECK(d_info.valid(), "DFlash2 sidecar must be valid");
    CHECK(d_info.draft_type == "dflash2" && d_info.is_draft_only(), "DFlash2 must set draft_type == dflash2");
    CHECK(!has_issue_code(d_info, "MISSING_CHAT_TEMPLATE"), "DFlash2 must not warn on missing chat template");

    const auto v_info = newt::inspect_gguf(mmproj_p.string(), false);
    CHECK(v_info.valid(), "mmproj sidecar must be valid");
    CHECK(v_info.is_mmproj && v_info.vision_projection_dim == 6656, "mmproj must expose is_mmproj and vision_projection_dim");
    CHECK(!has_issue_code(v_info, "MISSING_CHAT_TEMPLATE"), "mmproj must not warn on missing chat template");

    // 2. Discovery hides sidecars and pairs root + BF16/ subdir models without cross-pairing unrelated models
    newt::hardware_info hw;
    hw.total_vram = 32ULL << 30;
    hw.free_vram  = 30ULL << 30;
    hw.host_ram_total = 128ULL << 30;
    hw.host_ram_available = 96ULL << 30;
    hw.cpu_physical_cores = 16;

    const auto models = newt::discover_local_models(hw, { dir.string() }, false);
    CHECK(models.size() == 3, "should discover 3 runnable models (FLUTE4, BF16, Unrelated; got " + std::to_string(models.size()) + ")");

    bool checked_flute = false;
    bool checked_bf16 = false;
    bool checked_unrelated = false;
    for (const auto & m : models) {
        if (m.name == "Muse-Glimmer-1.5-30B-FLUTE4-RLVR") {
            checked_flute = true;
            CHECK(m.mmproj_path == mmproj_p.string(), "FLUTE4 must auto-pair Vision mmproj");
            CHECK(m.mtp_draft_path == dflash2_p.string(), "FLUTE4 must auto-pair DFlash2 draft");
            CHECK(m.draft_type == "dflash2", "FLUTE4 draft_type must be dflash2");
        } else if (m.name == "Muse-Glimmer-1.5-30B-BF16-RLVR") {
            checked_bf16 = true;
            CHECK(m.mmproj_path == mmproj_p.string(), "BF16 subdir shards must auto-pair parent Vision mmproj");
            CHECK(m.mtp_draft_path == dflash2_p.string(), "BF16 subdir shards must auto-pair parent DFlash2 draft");
            CHECK(m.draft_type == "dflash2", "BF16 draft_type must be dflash2");
        } else if (m.name == "Unrelated-8B-Q4_K_M") {
            checked_unrelated = true;
            CHECK(m.mmproj_path.empty(), "unrelated model with different embedding_length must not pair Muse-Glimmer mmproj");
            CHECK(m.mtp_draft_path.empty(), "unrelated model with different embedding_length must not pair Muse-Glimmer DFlash2");
        }
    }
    CHECK(checked_flute && checked_bf16 && checked_unrelated, "all 3 expected models must be discovered");

    // 3. Hardware fit emits --jinja and draft-dflash2 flags when VRAM accommodates model + mmproj + draft
    newt::gguf_inspection mg;
    mg.magic_ok = true;
    mg.version = 3;
    mg.architecture = "muse-glimmer";
    mg.file_size = 18ULL << 30;
    mg.total_shards_size = mg.file_size;
    mg.n_layers = 52;
    mg.embedding_length = 6656;
    mg.head_count = 52;
    mg.head_count_kv = 4;
    mg.context_length = 1048576;

    const uint64_t draft_sz  = 3ULL << 30;
    const uint64_t mmproj_sz = 4ULL << 30;
    const auto fit_ok = newt::check_model_fit(mg, hw, 16384, false, dflash2_p.string(), draft_sz, "dflash2", mmproj_sz);
    CHECK(fit_ok.verdict == newt::fit_verdict::FITS_GPU, "Muse-Glimmer 18 GiB must fit 30 GiB VRAM");
    bool has_jinja = false, has_dflash2 = false, has_nmax15 = false, has_ngld = false;
    for (size_t i = 0; i < fit_ok.recommended_args.size(); ++i) {
        if (fit_ok.recommended_args[i] == "--jinja") has_jinja = true;
        if (i + 1 < fit_ok.recommended_args.size()) {
            if (fit_ok.recommended_args[i] == "--spec-type" && fit_ok.recommended_args[i + 1] == "draft-dflash2") has_dflash2 = true;
            if (fit_ok.recommended_args[i] == "--spec-draft-n-max" && fit_ok.recommended_args[i + 1] == "15") has_nmax15 = true;
            if (fit_ok.recommended_args[i] == "-ngld" && fit_ok.recommended_args[i + 1] == "99") has_ngld = true;
        }
    }
    CHECK(has_jinja && has_dflash2 && has_nmax15 && has_ngld, "Muse-Glimmer GPU fit must emit --jinja + draft-dflash2 flags");

    // When VRAM fits the model alone (24 GiB free) but NOT model + mmproj + draft (29+ GiB), omit speculative draft
    newt::hardware_info hw_tight = hw;
    hw_tight.free_vram = 24ULL << 30;
    const auto fit_tight = newt::check_model_fit(mg, hw_tight, 16384, false, dflash2_p.string(), draft_sz, "dflash2", mmproj_sz);
    bool tight_has_draft = false;
    for (const auto & a : fit_tight.recommended_args) {
        if (a == "--model-draft" || a == "--spec-type") tight_has_draft = true;
    }
    CHECK(!tight_has_draft, "fit must omit speculative draft when model + mmproj + draft exceeds free VRAM");

    // mmproj fit reports zero KV cache
    const auto fit_mm = newt::check_model_fit(v_info, hw, 4096, false);
    CHECK(fit_mm.kv_cache_bytes == 0, "mmproj fit must report kv_cache_bytes == 0");

    // Launch profile spec_mode=dflash2 emits --spec-type draft-dflash2
    newt::model_launch_profile p_df2;
    p_df2.spec_mode = "dflash2";
    p_df2.draft_max = 4;
    const auto df2_args = p_df2.to_extra_args(false);
    bool prof_df2 = false, prof_nmax = false;
    for (size_t i = 0; i + 1 < df2_args.size(); ++i) {
        if (df2_args[i] == "--spec-type" && df2_args[i + 1] == "draft-dflash2") prof_df2 = true;
        if (df2_args[i] == "--spec-draft-n-max" && df2_args[i + 1] == "4") prof_nmax = true;
    }
    CHECK(prof_df2 && prof_nmax, "launch profile spec_mode=dflash2 must emit --spec-type draft-dflash2 --spec-draft-n-max 4");
}

void test_nemochonk_hybrid_kv_and_selective_offload(const fs::path & tmp) {
    // 1. Build a synthetic NemoChonk-style GGUF with array attention.head_count_kv,
    //    SSM params, token_embd.weight, and a blk.3.ffn_gate_exps.weight tensor.
    std::vector<uint8_t> buf;
    buf.push_back('G'); buf.push_back('G'); buf.push_back('U'); buf.push_back('F');
    append_le<uint32_t>(buf, 3);
    append_le<uint64_t>(buf, 2);  // 2 tensors
    append_le<uint64_t>(buf, 11); // 11 KVs

    std::vector<uint32_t> kv_arr(40, 0);
    for (size_t idx : {3u, 7u, 12u, 17u, 22u, 27u, 32u, 36u}) {
        kv_arr[idx] = 1;
    }

    append_kv_str(buf, "general.architecture", "nemochonk");
    append_kv_u32(buf, "general.file_type", 32);
    append_kv_str(buf, "tokenizer.chat_template", "{{ bos_token }}");
    append_kv_u32(buf, "nemochonk.block_count", 40);
    append_kv_u32(buf, "nemochonk.context_length", 1048576);
    append_kv_u32(buf, "nemochonk.embedding_length", 3072);
    append_kv_u32(buf, "nemochonk.attention.head_count", 16);
    append_kv_u32_arr(buf, "nemochonk.attention.head_count_kv", kv_arr);
    append_kv_u32(buf, "nemochonk.attention.key_length", 256);
    append_kv_u32(buf, "nemochonk.attention.value_length", 256);
    append_kv_u32(buf, "nemochonk.ssm.state_size", 128);

    // Tensor 0: token_embd.weight [16] F32 = 64 bytes @ offset 0
    append_str(buf, "token_embd.weight");
    append_le<uint32_t>(buf, 1);
    append_le<int64_t>(buf, 16);
    append_le<uint32_t>(buf, static_cast<uint32_t>(GGML_TYPE_F32));
    append_le<uint64_t>(buf, 0);

    // Tensor 1: blk.3.ffn_gate_exps.weight [32] F32 = 128 bytes @ offset 64
    append_str(buf, "blk.3.ffn_gate_exps.weight");
    append_le<uint32_t>(buf, 1);
    append_le<int64_t>(buf, 32);
    append_le<uint32_t>(buf, static_cast<uint32_t>(GGML_TYPE_F32));
    append_le<uint64_t>(buf, 64);

    while ((buf.size() % 32) != 0) buf.push_back(0);
    buf.resize(buf.size() + 192, 0);

    const fs::path p = tmp / "nemochonk-hybrid.gguf";
    write_bytes(p, buf);

    const auto info = newt::inspect_gguf(p.string(), false);
    CHECK(info.valid(), "synthetic NemoChonk GGUF must be valid");
    CHECK(info.head_count_kv_arr.size() == 40, "head_count_kv_arr must parse 40 entries");
    CHECK(info.head_count_kv == 1, "max head_count_kv must be 1");
    CHECK(info.ssm_state_size == 128, "ssm_state_size must be 128");
    CHECK(info.token_embd_bytes == 64, "token_embd_bytes must be 64");
    CHECK(info.moe_expert_layer_bytes.size() == 1 &&
          info.moe_expert_layer_bytes[0].first == 3 &&
          info.moe_expert_layer_bytes[0].second == 128,
          "moe_expert_layer_bytes must track blk.3 expert size");

    // 2. Hybrid KV cache at ctx=16384: 8 attention layers * 1 head * 512 * 2B * 16384 = 128 MiB + ~54 MiB GDN state
    newt::hardware_info hw32;
    hw32.total_vram = 32ULL << 30;
    hw32.free_vram  = 31ULL << 30;
    hw32.host_ram_total = 128ULL << 30;
    hw32.host_ram_available = 96ULL << 30;
    hw32.cpu_physical_cores = 16;

    newt::gguf_inspection nc = info;
    nc.file_size = 34400ULL << 20; // ~33.6 GiB
    nc.total_shards_size = nc.file_size;
    nc.expert_count = 512;
    nc.expert_used_count = 10;
    nc.token_embd_bytes = 1536ULL << 20; // 1.5 GiB
    nc.moe_expert_layer_bytes.clear();
    for (uint32_t l : {3u, 4u, 5u, 7u, 8u, 9u, 10u, 12u, 13u, 14u}) {
        nc.moe_expert_layer_bytes.push_back({l, 1100ULL << 20}); // ~1.07 GiB each
    }

    const auto fit32 = newt::check_model_fit(nc, hw32, 16384, false, "/tmp/mtp.gguf", 5ULL << 30, "mtp");
    CHECK(fit32.kv_cache_bytes > (128ULL << 20) && fit32.kv_cache_bytes < (256ULL << 20),
          "NemoChonk 16K KV+GDN cache must be ~180 MiB, not 10 GiB (got " + newt::format_bytes(fit32.kv_cache_bytes) + ")");
    CHECK(fit32.verdict == newt::fit_verdict::PARTIAL_OFFLOAD, "34 GiB NemoChonk on 32 GiB GPU must be PARTIAL_OFFLOAD");
    CHECK(fit32.n_gpu_layers == 999, "selective MoE offload must keep -ngl 999");
    bool has_tok_ot = false, has_mtp = false;
    std::string moe_ot;
    for (size_t i = 0; i < fit32.recommended_args.size(); ++i) {
        if (fit32.recommended_args[i] == "--model-draft") has_mtp = true;
        if (i + 1 < fit32.recommended_args.size() && fit32.recommended_args[i] == "-ot") {
            if (fit32.recommended_args[i + 1] == "token_embd\\.weight=CPU") has_tok_ot = true;
            if (fit32.recommended_args[i + 1].find("ffn_.*_exps") != std::string::npos) moe_ot = fit32.recommended_args[i + 1];
        }
    }
    CHECK(has_tok_ot, "selective MoE offload must emit token_embd -ot override");
    CHECK(moe_ot == "blk\\.(3|4|5)\\.ffn_.*_exps\\..*=CPU",
          "selective MoE offload must emit minimal 3-layer expert prefix (got " + moe_ot + ")");
    CHECK(!has_mtp, "partial offload must not pair a 5 GiB MTP draft at the expense of trunk layers");

    // 2b. When a 384 MiB token_embd alone covers VRAM excess, classify as FITS_GPU (not PARTIAL_OFFLOAD)
    newt::gguf_inspection emb_only = nc;
    emb_only.file_size = 29400ULL << 20;
    emb_only.total_shards_size = emb_only.file_size;
    emb_only.token_embd_bytes = 384ULL << 20;
    const auto fit_emb = newt::check_model_fit(emb_only, hw32, 16384, false);
    CHECK(fit_emb.verdict == newt::fit_verdict::FITS_GPU,
          "384 MiB token_embd-only offload must classify as FITS_GPU");

    // 3. Standalone MTP (is_mtp_only=true, nextn_predict_layers=1): only blk.40 is active, giving 16 MiB at 16K ctx
    newt::gguf_inspection mtp = info;
    mtp.is_mtp_only = true;
    mtp.n_layers = 41;
    mtp.nextn_predict_layers = 1;
    mtp.head_count_kv_arr.push_back(1); // blk.40 has 1 KV head
    mtp.file_size = 4800ULL << 20;
    mtp.total_shards_size = mtp.file_size;
    const auto fit_mtp = newt::check_model_fit(mtp, hw32, 16384, false);
    CHECK(fit_mtp.kv_cache_bytes == (16ULL << 20),
          "standalone NemoChonk MTP 16K KV cache must be exactly 16 MiB (got " + newt::format_bytes(fit_mtp.kv_cache_bytes) + ")");

    // 4. On a 64 GiB GPU, NemoChonk QTIP2 fits fully in VRAM and auto-pairs MTP
    newt::hardware_info hw64 = hw32;
    hw64.total_vram = 64ULL << 30;
    hw64.free_vram  = 62ULL << 30;
    const auto fit64 = newt::check_model_fit(nc, hw64, 16384, false, "/tmp/mtp.gguf", 5ULL << 30, "mtp");
    bool has_mtp64 = false;
    for (const auto & a : fit64.recommended_args) {
        if (a == "--model-draft") has_mtp64 = true;
    }
    CHECK(fit64.verdict == newt::fit_verdict::FITS_GPU && has_mtp64,
          "NemoChonk QTIP2 on 64 GiB GPU must fit fully in VRAM and auto-pair MTP");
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
    test_tui_screen_engine();
    test_config_persistence(tmp);
    test_chat_sse_and_think_parser();
    test_model_removal(tmp);
    test_headless_tui_all_views_and_sizes();
    test_build_chat_args();
    test_muse_glimmer_and_dflash2(tmp);
    test_nemochonk_hybrid_kv_and_selective_offload(tmp);

    fs::remove_all(tmp, ec);

    if (g_failures == 0) {
        std::cout << "[PASS] test-newt: all assertions passed!\n";
        return 0;
    }
    std::cerr << "[FAIL] test-newt: " << g_failures << " failure(s).\n";
    return 1;
}
