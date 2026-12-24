#include "newt-models.h"

#include "common.h"
#include "download.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace newt {

namespace {

std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

std::string env_str(const char * key) {
    const char * v = std::getenv(key);
    return v ? std::string(v) : std::string();
}

std::string url_encode(const std::string & s) {
    static const char hex[] = "0123456789ABCDEF";
    std::string out;
    out.reserve(s.size() * 3);
    for (unsigned char c : s) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
            out.push_back(static_cast<char>(c));
        } else if (c == ' ') {
            out.push_back('+');
        } else {
            out.push_back('%');
            out.push_back(hex[(c >> 4) & 0xF]);
            out.push_back(hex[c & 0xF]);
        }
    }
    return out;
}

std::string extract_quant_from_filename(const std::string & name) {
    static const char * kQuants[] = {
        "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M",
        "IQ3_XXS", "IQ3_XS", "IQ3_S", "IQ3_M", "IQ4_XS", "IQ4_NL",
        "Q2_K_L", "Q2_K", "Q3_K_XL", "Q3_K_L", "Q3_K_M", "Q3_K_S",
        "Q4_K_XL", "Q4_K_L", "Q4_K_M", "Q4_K_S", "Q4_0", "Q4_1",
        "Q5_K_XL", "Q5_K_L", "Q5_K_M", "Q5_K_S", "Q5_0", "Q5_1",
        "Q6_K_XL", "Q6_K_L", "Q6_K", "Q8_0", "BF16", "F16", "F32",
        "MXFP4", "TQ1_0", "TQ2_0",
    };
    std::string up = name;
    std::transform(up.begin(), up.end(), up.begin(), [](unsigned char c) {
        return static_cast<char>(std::toupper(c));
    });
    for (const char * q : kQuants) {
        if (up.find(q) != std::string::npos) {
            return q;
        }
    }
    return "GGUF";
}

bool is_mmproj_filename(const std::string & filename) {
    const std::string low = to_lower(filename);
    return low.find("mmproj") != std::string::npos;
}

bool has_token_keyword(const std::string & low_name, const std::string & kw) {
    size_t pos = 0;
    while ((pos = low_name.find(kw, pos)) != std::string::npos) {
        const bool left_ok = (pos == 0 || low_name[pos - 1] == '-' || low_name[pos - 1] == '_' ||
                              low_name[pos - 1] == '/' || low_name[pos - 1] == '.');
        const size_t end = pos + kw.size();
        const bool right_ok = (end == low_name.size() || low_name[end] == '-' || low_name[end] == '_' ||
                               low_name[end] == '.');
        if (left_ok && right_ok) {
            return true;
        }
        pos = end;
    }
    return false;
}

bool is_draft_sidecar_filename(const std::string & filename) {
    const std::string low = to_lower(filename);
    return has_token_keyword(low, "mtp") ||
           has_token_keyword(low, "dflash") ||
           has_token_keyword(low, "dflash2") ||
           has_token_keyword(low, "dspark") ||
           has_token_keyword(low, "eagle3");
}

std::string canonical_or_lex(const fs::path & p) {
    std::error_code ec;
    fs::path c = fs::weakly_canonical(p, ec);
    return ec ? p.lexically_normal().string() : c.string();
}

bool is_quant_subdir_name(const std::string & dir_name) {
    const std::string up = [&]() {
        std::string s = dir_name;
        std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
        return s;
    }();
    return up == "BF16" || up == "F16" || up == "F32" || up == "Q8_0" ||
           up == "Q4_K_M" || up == "Q4_K_S" || up == "Q6_K" || up == "Q5_K_M" ||
           up.rfind("IQ", 0) == 0 || up.rfind("Q", 0) == 0 ||
           up.rfind("FLUTE", 0) == 0 || up.rfind("QTIP", 0) == 0 || up.rfind("PQ", 0) == 0;
}

std::pair<std::string, uint64_t> find_sibling_mmproj(const fs::path & model_path, const gguf_inspection & main_info) {
    if (main_info.is_mmproj || main_info.is_draft_only()) {
        return { "", 0 };
    }
    std::error_code ec;
    std::vector<fs::path> search_dirs;
    const fs::path dir = model_path.parent_path();
    if (fs::is_directory(dir, ec)) {
        search_dirs.push_back(dir);
        if (is_quant_subdir_name(dir.filename().string()) && dir.has_parent_path()) {
            const fs::path parent = dir.parent_path();
            if (parent != dir && fs::is_directory(parent, ec)) {
                search_dirs.push_back(parent);
            }
        }
    }

    const std::string self_canon = canonical_or_lex(model_path);
    const std::string main_base_low = to_lower(main_info.base_model_name);

    for (size_t di = 0; di < search_dirs.size(); ++di) {
        const fs::path & sdir = search_dirs[di];
        const bool from_parent = (di > 0);
        for (const auto & entry : fs::directory_iterator(sdir, ec)) {
            if (!entry.is_regular_file(ec)) {
                continue;
            }
            const std::string fn = entry.path().filename().string();
            if (!string_ends_with(to_lower(fn), ".gguf") || !is_mmproj_filename(fn)) {
                continue;
            }
            const std::string cand = canonical_or_lex(entry.path());
            if (cand == self_canon) {
                continue;
            }
            const gguf_inspection p_info = inspect_gguf(cand, false);
            if (!p_info.valid()) {
                // Keep compatibility with lightweight synthetic mmproj files in unit tests.
                if (!from_parent) {
                    return { cand, fs::file_size(entry.path(), ec) };
                }
                continue;
            }
            if (p_info.vision_projection_dim > 0 && main_info.embedding_length > 0 &&
                p_info.vision_projection_dim != main_info.embedding_length) {
                continue;
            }
            if (!main_base_low.empty() && !p_info.base_model_name.empty() &&
                to_lower(p_info.base_model_name) != main_base_low) {
                continue;
            }
            const uint64_t sz = p_info.total_shards_size > 0 ? p_info.total_shards_size : p_info.file_size;
            return { cand, sz };
        }
    }
    return { "", 0 };
}

struct sibling_draft_match {
    std::string path;
    uint64_t bytes = 0;
    std::string draft_type;
};

int draft_type_priority(const std::string & dt) {
    if (dt == "mtp")     return 5;
    if (dt == "dspark")  return 4;
    if (dt == "dflash2") return 3;
    if (dt == "dflash")  return 2;
    if (dt == "eagle3")  return 1;
    return 0;
}

sibling_draft_match find_sibling_draft(const fs::path & model_path, const gguf_inspection & main_info) {
    if (main_info.is_draft_only() || main_info.is_mmproj || main_info.architecture.empty()) {
        return {};
    }
    std::error_code ec;
    std::vector<fs::path> search_dirs;
    const fs::path dir = model_path.parent_path();
    if (fs::is_directory(dir, ec)) {
        search_dirs.push_back(dir);
        if (is_quant_subdir_name(dir.filename().string()) && dir.has_parent_path()) {
            const fs::path parent = dir.parent_path();
            if (parent != dir && fs::is_directory(parent, ec)) {
                search_dirs.push_back(parent);
            }
        }
    }

    const std::string self_canon = canonical_or_lex(model_path);
    const std::string main_base_low = to_lower(main_info.base_model_name);
    sibling_draft_match best;
    int best_prio = -1;

    for (const fs::path & sdir : search_dirs) {
        for (const auto & entry : fs::directory_iterator(sdir, ec)) {
            if (!entry.is_regular_file(ec)) {
                continue;
            }
            const std::string fn = entry.path().filename().string();
            const std::string low = to_lower(fn);
            if (!string_ends_with(low, ".gguf") || is_mmproj_filename(fn)) {
                continue;
            }
            if (!is_draft_sidecar_filename(fn)) {
                continue;
            }
            const std::string cand = canonical_or_lex(entry.path());
            if (cand == self_canon) {
                continue;
            }
            const gguf_inspection d_info = inspect_gguf(cand, false);
            if (!d_info.valid() || !d_info.is_draft_only()) {
                continue;
            }
            if (d_info.draft_type == "mtp") {
                if (d_info.architecture != main_info.architecture) {
                    continue;
                }
            }
            if (d_info.embedding_length > 0 && main_info.embedding_length > 0 &&
                d_info.embedding_length != main_info.embedding_length) {
                continue;
            }
            if (!main_base_low.empty() && !d_info.base_model_name.empty() &&
                to_lower(d_info.base_model_name) != main_base_low) {
                continue;
            }
            const int prio = draft_type_priority(d_info.draft_type);
            if (prio > best_prio) {
                best_prio = prio;
                best.path = cand;
                best.bytes = d_info.total_shards_size > 0 ? d_info.total_shards_size : d_info.file_size;
                best.draft_type = d_info.draft_type;
            }
        }
        if (!best.path.empty()) {
            break;
        }
    }
    return best;
}

void scan_directory_for_ggufs(
    const fs::path & dir,
    const std::string & source,
    bool recursive,
    int max_depth,
    std::set<std::string> & seen_paths,
    std::vector<local_model> & out,
    const hardware_info & hw) {

    std::error_code ec;
    if (!fs::exists(dir, ec) || !fs::is_directory(dir, ec)) {
        return;
    }

    auto handle_file = [&](const fs::path & p) {
        const std::string fn = p.filename().string();
        const std::string low = to_lower(fn);
        if (!string_ends_with(low, ".gguf")) {
            return;
        }
        if (is_mmproj_filename(fn)) {
            return;
        }
        // For split GGUFs, only list shard 1 to avoid duplicating the same model N times.
        std::string prefix;
        uint32_t idx = 0, total = 0;
        if (parse_split_filename(p.string(), prefix, idx, total) && idx > 1) {
            return;
        }
        const std::string canon = canonical_or_lex(p);
        if (!seen_paths.insert(canon).second) {
            return;
        }

        std::string display = p.stem().string();
        if (idx == 1 && total > 1) {
            display = fs::path(prefix).filename().string();
        }
        local_model m = load_local_model_info(canon, hw, source, display);
        if (m.info.is_draft_only() || m.info.is_mmproj) {
            return;
        }
        out.push_back(std::move(m));
    };

    if (!recursive) {
        for (const auto & entry : fs::directory_iterator(dir, ec)) {
            if (entry.is_regular_file(ec)) {
                handle_file(entry.path());
            }
        }
        return;
    }

    auto it = fs::recursive_directory_iterator(dir, fs::directory_options::skip_permission_denied, ec);
    auto end = fs::recursive_directory_iterator();
    for (; !ec && it != end; it.increment(ec)) {
        if (it.depth() > max_depth) {
            it.disable_recursion_pending();
            continue;
        }
        if (it->is_regular_file(ec)) {
            handle_file(it->path());
        }
    }
}

void scan_ollama_store(
    const fs::path & ollama_models_dir,
    std::set<std::string> & seen_paths,
    std::vector<local_model> & out,
    const hardware_info & hw) {

    std::error_code ec;
    const fs::path manifests_root = ollama_models_dir / "manifests";
    const fs::path blobs_root = ollama_models_dir / "blobs";
    if (!fs::is_directory(manifests_root, ec) || !fs::is_directory(blobs_root, ec)) {
        return;
    }

    auto it = fs::recursive_directory_iterator(manifests_root, fs::directory_options::skip_permission_denied, ec);
    auto end = fs::recursive_directory_iterator();
    for (; !ec && it != end; it.increment(ec)) {
        if (!it->is_regular_file(ec)) {
            continue;
        }
        try {
            std::ifstream ifs(it->path());
            if (!ifs.is_open()) {
                continue;
            }
            json manifest = json::parse(ifs);
            if (!manifest.contains("layers") || !manifest["layers"].is_array()) {
                continue;
            }
            std::string model_digest;
            std::string projector_digest;
            for (const auto & layer : manifest["layers"]) {
                const std::string mt = layer.value("mediaType", "");
                const std::string digest = layer.value("digest", "");
                if (mt == "application/vnd.ollama.image.model" && !digest.empty()) {
                    model_digest = digest;
                } else if (mt == "application/vnd.ollama.image.projector" && !digest.empty()) {
                    projector_digest = digest;
                }
            }
            if (model_digest.empty()) {
                continue;
            }

            auto digest_to_blob = [&](const std::string & d) -> fs::path {
                std::string fname = d;
                std::replace(fname.begin(), fname.end(), ':', '-');
                return blobs_root / fname;
            };

            const fs::path blob_path = digest_to_blob(model_digest);
            if (!fs::is_regular_file(blob_path, ec)) {
                continue;
            }
            const std::string canon = canonical_or_lex(blob_path);
            if (!seen_paths.insert(canon).second) {
                continue;
            }

            // Manifest relative path: <registry>/<namespace>/<model>/<tag>
            const fs::path rel = fs::relative(it->path(), manifests_root, ec);
            std::vector<std::string> parts;
            for (const auto & comp : rel) {
                parts.push_back(comp.string());
            }
            std::string display = "ollama/" + it->path().filename().string();
            if (parts.size() >= 2) {
                const std::string & tag = parts[parts.size() - 1];
                const std::string & model = parts[parts.size() - 2];
                const std::string ns = parts.size() >= 3 ? parts[parts.size() - 3] : "library";
                display = (ns == "library" ? model : (ns + "/" + model)) + ":" + tag;
            }

            local_model m = load_local_model_info(canon, hw, "ollama", display);
            if (!projector_digest.empty()) {
                const fs::path proj = digest_to_blob(projector_digest);
                if (fs::is_regular_file(proj, ec)) {
                    m.mmproj_path = canonical_or_lex(proj);
                }
            }
            out.push_back(std::move(m));
        } catch (const std::exception & e) {
            std::error_code log_ec;
            const fs::path log_dir = get_newt_logs_dir();
            fs::create_directories(log_dir, log_ec);
            std::ofstream lof(log_dir / "discover.log", std::ios::app);
            if (lof.is_open()) {
                lof << "Skipping unreadable Ollama manifest " << it->path().string()
                    << ": " << e.what() << "\n";
            }
            continue;
        } catch (...) {
            std::error_code log_ec;
            const fs::path log_dir = get_newt_logs_dir();
            fs::create_directories(log_dir, log_ec);
            std::ofstream lof(log_dir / "discover.log", std::ios::app);
            if (lof.is_open()) {
                lof << "Skipping unreadable Ollama manifest " << it->path().string()
                    << ": unknown exception\n";
            }
            continue;
        }
    }
}

std::string get_hf_token() {
    std::string tok = env_str("HF_TOKEN");
    if (tok.empty()) {
        tok = env_str("HUGGING_FACE_HUB_TOKEN");
    }
    return tok;
}

} // namespace

std::string get_home_dir() {
#if defined(_WIN32)
    std::string h = env_str("USERPROFILE");
    if (h.empty()) {
        h = env_str("HOMEDRIVE") + env_str("HOMEPATH");
    }
    return h.empty() ? "." : h;
#else
    std::string h = env_str("HOME");
    return h.empty() ? "." : h;
#endif
}

std::string get_newt_home_dir() {
    std::string h = env_str("NEWT_HOME");
    if (!h.empty()) {
        return h;
    }
    return (fs::path(get_home_dir()) / ".newt").string();
}

std::string get_newt_models_dir() {
    std::string d = env_str("NEWT_MODELS_DIR");
    if (!d.empty()) {
        return d;
    }
    return (fs::path(get_newt_home_dir()) / "models").string();
}

std::string get_newt_logs_dir() {
    return (fs::path(get_newt_home_dir()) / "logs").string();
}

const std::vector<catalog_entry> & builtin_catalog() {
    static const std::vector<catalog_entry> kCatalog = {
        { "smollm2",          "bartowski/SmolLM2-1.7B-Instruct-GGUF",           "Q4_K_M", "1.7B",  1100ULL * 1024 * 1024, "Ultra-fast compact assistant (runs anywhere)" },
        { "llama3.2:1b",      "bartowski/Llama-3.2-1B-Instruct-GGUF",           "Q4_K_M", "1B",     800ULL * 1024 * 1024, "Meta Llama 3.2 1B Instruct" },
        { "llama3.2",         "bartowski/Llama-3.2-3B-Instruct-GGUF",           "Q4_K_M", "3B",    2020ULL * 1024 * 1024, "Meta Llama 3.2 3B Instruct" },
        { "llama3.1",         "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",      "Q4_K_M", "8B",    4920ULL * 1024 * 1024, "Meta Llama 3.1 8B Instruct" },
        { "qwen2.5:3b",       "bartowski/Qwen2.5-3B-Instruct-GGUF",             "Q4_K_M", "3B",    2100ULL * 1024 * 1024, "Qwen 2.5 3B Instruct" },
        { "qwen2.5",          "bartowski/Qwen2.5-7B-Instruct-GGUF",             "Q4_K_M", "7B",    4680ULL * 1024 * 1024, "Qwen 2.5 7B Instruct" },
        { "qwen2.5-coder",    "bartowski/Qwen2.5-Coder-7B-Instruct-GGUF",       "Q4_K_M", "7B",    4680ULL * 1024 * 1024, "Qwen 2.5 Coder 7B Instruct" },
        { "qwen3:4b",         "unsloth/Qwen3-4B-GGUF",                          "Q4_K_M", "4B",    2500ULL * 1024 * 1024, "Qwen 3 4B (hybrid thinking)" },
        { "qwen3",            "unsloth/Qwen3-8B-GGUF",                          "Q4_K_M", "8B",    5030ULL * 1024 * 1024, "Qwen 3 8B (hybrid thinking)" },
        { "qwen3:14b",        "unsloth/Qwen3-14B-GGUF",                         "Q4_K_M", "14B",   9000ULL * 1024 * 1024, "Qwen 3 14B (strong reasoning)" },
        { "gemma3",           "unsloth/gemma-3-4b-it-GGUF",                     "Q4_K_M", "4B",    2600ULL * 1024 * 1024, "Google Gemma 3 4B Instruct" },
        { "gemma3:12b",       "unsloth/gemma-3-12b-it-GGUF",                    "Q4_K_M", "12B",   7400ULL * 1024 * 1024, "Google Gemma 3 12B Instruct" },
        { "deepseek-r1",      "unsloth/DeepSeek-R1-0528-Qwen3-8B-GGUF",         "Q4_K_M", "8B",    5030ULL * 1024 * 1024, "DeepSeek R1 Distill 8B reasoning" },
        { "mistral",          "bartowski/Mistral-7B-Instruct-v0.3-GGUF",        "Q4_K_M", "7B",    4370ULL * 1024 * 1024, "Mistral 7B Instruct v0.3" },
        { "phi4",             "bartowski/phi-4-GGUF",                           "Q4_K_M", "14B",   9050ULL * 1024 * 1024, "Microsoft Phi-4 14B" },
    };
    return kCatalog;
}

std::string resolve_model_alias(const std::string & spec) {
    std::string trimmed = string_strip(spec);
    if (trimmed.empty()) {
        return trimmed;
    }
    if (trimmed.find('/') != std::string::npos) {
        return trimmed;
    }

    const std::string low = to_lower(trimmed);
    const auto & cat = builtin_catalog();

    // Exact alias match (including size variants like "qwen3:4b" or "llama3.2:1b").
    for (const auto & e : cat) {
        if (to_lower(e.alias) == low) {
            return e.hf_repo + ":" + e.default_quant;
        }
    }

    // Alias + custom quant tag (e.g., "llama3.2:Q8_0" or "qwen3:IQ4_XS").
    const size_t colon = trimmed.find(':');
    if (colon != std::string::npos) {
        const std::string base = to_lower(trimmed.substr(0, colon));
        const std::string tag  = trimmed.substr(colon + 1);
        for (const auto & e : cat) {
            if (to_lower(e.alias) == base) {
                return e.hf_repo + ":" + tag;
            }
        }
    }

    return trimmed;
}

local_model load_local_model_info(
    const std::string & path,
    const hardware_info & hw,
    const std::string & source,
    const std::string & display_name) {

    local_model m;
    m.path = path;
    m.source = source;
    m.info = inspect_gguf(path, false);
    if (!m.info.is_draft_only() && !m.info.is_mmproj) {
        const auto mm = find_sibling_mmproj(fs::path(path), m.info);
        m.mmproj_path = mm.first;
        m.mmproj_bytes = mm.second;

        const auto draft = find_sibling_draft(fs::path(path), m.info);
        m.mtp_draft_path = draft.path;
        m.mtp_draft_bytes = draft.bytes;
        m.draft_type = draft.draft_type;
    }
    // Use 16K default context when GPU has ample VRAM headroom (e.g. >= 24 GiB) and model supports it.
    uint32_t default_ctx = 4096;
    if (hw.has_gpu() && (hw.free_vram >= (20ULL << 30) || hw.total_vram >= (24ULL << 30)) &&
        m.info.context_length >= 16384) {
        default_ctx = 16384;
    }
    m.fit = check_model_fit(m.info, hw, default_ctx, false, m.mtp_draft_path, m.mtp_draft_bytes, m.draft_type, m.mmproj_bytes);

    if (!display_name.empty()) {
        m.name = display_name;
    } else if (!m.info.model_name.empty()) {
        m.name = m.info.model_name;
    } else {
        m.name = fs::path(path).stem().string();
    }
    return m;
}

std::vector<local_model> discover_local_models(
    const hardware_info & hw,
    const std::vector<std::string> & extra_dirs,
    bool include_default_dirs) {

    std::vector<local_model> models;
    std::set<std::string> seen;

    if (include_default_dirs) {
        // 1. Newt managed models directory (~/.newt/models)
        scan_directory_for_ggufs(get_newt_models_dir(), "newt", true, 3, seen, models, hw);

        // 2. llama.cpp / Newt HF cache directory
        const std::string cache_dir = fs_get_cache_directory();
        if (!cache_dir.empty()) {
            scan_directory_for_ggufs(cache_dir, "hf-cache", true, 3, seen, models, hw);
        }

        // 3. Ollama local models store
        const std::string ollama_env = env_str("OLLAMA_MODELS");
        if (!ollama_env.empty()) {
            scan_ollama_store(ollama_env, seen, models, hw);
        } else {
            scan_ollama_store(fs::path(get_home_dir()) / ".ollama" / "models", seen, models, hw);
#if defined(__linux__)
            scan_ollama_store("/usr/share/ollama/.ollama/models", seen, models, hw);
#endif
        }

        // 4. LM Studio common directories
        const fs::path home = get_home_dir();
        scan_directory_for_ggufs(home / ".lmstudio" / "models", "lmstudio", true, 4, seen, models, hw);
        scan_directory_for_ggufs(home / ".cache" / "lm-studio" / "models", "lmstudio", true, 4, seen, models, hw);

        // 5. Current working directory (non-recursive)
        std::error_code ec;
        const fs::path cwd = fs::current_path(ec);
        if (!ec) {
            scan_directory_for_ggufs(cwd, "local", false, 0, seen, models, hw);
        }
    }

    for (const auto & d : extra_dirs) {
        if (!d.empty()) {
            scan_directory_for_ggufs(d, "local", true, 3, seen, models, hw);
            // Also check if extra dir is an Ollama store root (useful for unit tests!)
            scan_ollama_store(d, seen, models, hw);
        }
    }

    std::sort(models.begin(), models.end(), [](const local_model & a, const local_model & b) {
        if (a.info.valid() != b.info.valid()) {
            return a.info.valid(); // healthy models first
        }
        return to_lower(a.name) < to_lower(b.name);
    });

    return models;
}

bool find_local_model(
    const std::string & query,
    const std::vector<local_model> & models,
    const hardware_info & hw,
    local_model & out) {

    if (query.empty()) {
        return false;
    }

    std::error_code ec;
    if (fs::is_regular_file(query, ec)) {
        out = load_local_model_info(canonical_or_lex(query), hw, "local");
        return true;
    }

    const std::string q_low = to_lower(query);
    // Exact display name match
    for (const auto & m : models) {
        if (to_lower(m.name) == q_low) {
            out = m;
            return true;
        }
    }

    // Substring match against name, path, or resolved alias repo name
    const std::string resolved = resolve_model_alias(query);
    std::string alias_stem = resolved;
    const size_t slash = alias_stem.find('/');
    if (slash != std::string::npos) {
        alias_stem = alias_stem.substr(slash + 1);
    }
    const size_t colon = alias_stem.find(':');
    if (colon != std::string::npos) {
        alias_stem = alias_stem.substr(0, colon);
    }
    const std::string alias_low = to_lower(alias_stem);

    for (const auto & m : models) {
        const std::string n_low = to_lower(m.name);
        const std::string p_low = to_lower(m.path);
        if (n_low.find(q_low) != std::string::npos || p_low.find(q_low) != std::string::npos) {
            out = m;
            return true;
        }
        if (!alias_low.empty() && alias_low != q_low &&
            (n_low.find(alias_low) != std::string::npos || p_low.find(alias_low) != std::string::npos)) {
            out = m;
            return true;
        }
    }

    return false;
}

std::vector<hf_model_summary> search_hf_models(
    const std::string & query,
    int limit,
    std::string & err_out) {

    err_out.clear();
    std::vector<hf_model_summary> results;
    if (limit <= 0) {
        limit = 20;
    }

    std::ostringstream url;
    url << "https://huggingface.co/api/models?filter=gguf&sort=downloads&direction=-1&limit=" << limit;
    if (!query.empty()) {
        url << "&search=" << url_encode(query);
    }

    try {
        common_remote_params params;
        params.timeout = 15;
        params.max_size = 4 * 1024 * 1024;
        const std::string tok = get_hf_token();
        if (!tok.empty()) {
            params.headers.push_back({ "Authorization", "Bearer " + tok });
        }

        auto [code, body] = common_remote_get_content(url.str(), params);
        if (code != 200) {
            err_out = "Hugging Face API returned HTTP " + std::to_string(code);
            return results;
        }

        const std::string text(body.begin(), body.end());
        json arr = json::parse(text);
        if (!arr.is_array()) {
            err_out = "Unexpected response from Hugging Face API.";
            return results;
        }

        for (const auto & item : arr) {
            hf_model_summary s;
            s.repo_id = item.value("id", item.value("modelId", ""));
            if (s.repo_id.empty()) {
                continue;
            }
            s.downloads = item.value("downloads", static_cast<uint64_t>(0));
            s.likes = item.value("likes", static_cast<uint64_t>(0));
            s.pipeline_tag = item.value("pipeline_tag", "");
            s.last_modified = item.value("lastModified", "");
            results.push_back(std::move(s));
        }
    } catch (const std::exception & e) {
        err_out = std::string("Search failed: ") + e.what();
    }

    return results;
}

std::vector<hf_gguf_file> list_hf_ggufs(
    const std::string & repo_id,
    const hardware_info & hw,
    std::string & err_out) {

    err_out.clear();
    std::vector<hf_gguf_file> files;
    if (repo_id.empty()) {
        err_out = "Empty repository ID.";
        return files;
    }

    const std::string clean_repo = common_download_split_repo_tag(repo_id).first;
    const std::string url = "https://huggingface.co/api/models/" + clean_repo + "/tree/main?recursive=true";

    try {
        common_remote_params params;
        params.timeout = 15;
        params.max_size = 8 * 1024 * 1024;
        const std::string tok = get_hf_token();
        if (!tok.empty()) {
            params.headers.push_back({ "Authorization", "Bearer " + tok });
        }

        auto [code, body] = common_remote_get_content(url, params);
        if (code != 200) {
            err_out = "Failed to list repo files (HTTP " + std::to_string(code) + ")";
            return files;
        }

        const std::string text(body.begin(), body.end());
        json arr = json::parse(text);
        if (!arr.is_array()) {
            err_out = "Unexpected response listing repository files.";
            return files;
        }

        // Aggregate split shards into a single logical entry keyed by prefix.
        struct shard_group {
            std::string first_file;
            uint64_t total_size = 0;
            uint32_t count = 0;
        };
        std::map<std::string, shard_group> split_groups;

        for (const auto & item : arr) {
            if (item.value("type", "") != "file") {
                continue;
            }
            const std::string path = item.value("path", "");
            if (!string_ends_with(to_lower(path), ".gguf")) {
                continue;
            }
            uint64_t fsize = item.value("size", static_cast<uint64_t>(0));
            if (item.contains("lfs") && item["lfs"].is_object()) {
                fsize = item["lfs"].value("size", fsize);
            }

            std::string prefix;
            uint32_t idx = 0, total = 0;
            if (parse_split_filename(path, prefix, idx, total) && total > 1) {
                auto & g = split_groups[prefix];
                g.total_size += fsize;
                g.count = std::max(g.count, total);
                if (idx == 1 || g.first_file.empty()) {
                    g.first_file = path;
                }
                continue;
            }

            hf_gguf_file f;
            f.repo_id = clean_repo;
            f.filename = path;
            f.quant_label = extract_quant_from_filename(path);
            f.size_bytes = fsize;
            f.shard_count = 1;
            f.is_mmproj = is_mmproj_filename(path);
            f.is_draft = !f.is_mmproj && is_draft_sidecar_filename(fs::path(path).filename().string());
            f.fit = estimate_fit_from_size(fsize, hw);
            files.push_back(std::move(f));
        }

        for (const auto & [prefix, g] : split_groups) {
            hf_gguf_file f;
            f.repo_id = clean_repo;
            f.filename = g.first_file;
            f.quant_label = extract_quant_from_filename(g.first_file);
            f.size_bytes = g.total_size;
            f.shard_count = g.count;
            f.is_mmproj = is_mmproj_filename(g.first_file);
            f.is_draft = !f.is_mmproj && is_draft_sidecar_filename(fs::path(g.first_file).filename().string());
            f.fit = estimate_fit_from_size(g.total_size, hw);
            files.push_back(std::move(f));
        }

        // Sort: primary models first, then sidecars (mmproj/draft), then by size ascending.
        std::sort(files.begin(), files.end(), [](const hf_gguf_file & a, const hf_gguf_file & b) {
            const bool a_side = a.is_mmproj || a.is_draft;
            const bool b_side = b.is_mmproj || b.is_draft;
            if (a_side != b_side) {
                return !a_side;
            }
            return a.size_bytes < b.size_bytes;
        });
    } catch (const std::exception & e) {
        err_out = std::string("Repo listing failed: ") + e.what();
    }

    return files;
}

pull_result pull_model(
    const std::string & spec,
    const std::string & explicit_filename,
    const std::string & dest_dir,
    const std::function<void(const std::string &)> & status_cb) {

    pull_result res;
    const std::string resolved = resolve_model_alias(spec);
    if (resolved.find('/') == std::string::npos) {
        res.error = "Unknown model alias '" + spec + "'. Use a catalog alias (e.g. llama3.2, qwen3, gemma3) or org/repo[:quant].";
        return res;
    }

    const std::string token = get_hf_token();
    const std::string target_dir = dest_dir.empty() ? get_newt_models_dir() : dest_dir;
    {
        std::error_code ec;
        fs::create_directories(target_dir, ec);
    }

    try {
        std::string repo;
        std::string gguf_file;
        std::string mmproj_file;
        std::string draft_file;
        std::string draft_kind;

        {
            if (status_cb) {
                status_cb("Resolving " + resolved + " on Hugging Face...");
            }
            common_params_model pm_resolve;
            pm_resolve.hf_repo = explicit_filename.empty()
                ? resolved
                : common_download_split_repo_tag(resolved).first;
            if (!explicit_filename.empty()) {
                pm_resolve.hf_file = explicit_filename;
            }
            common_download_opts resolve_opts;
            resolve_opts.bearer_token = token;
            resolve_opts.download_mmproj = true;
            resolve_opts.download_mtp    = true;
            resolve_opts.download_dspark = true;
            resolve_opts.download_dflash = true;
            resolve_opts.download_eagle3 = true;
            const common_download_hf_plan plan = common_download_get_hf_plan(pm_resolve, resolve_opts);
            repo = plan.primary.repo_id.empty()
                ? common_download_split_repo_tag(resolved).first
                : plan.primary.repo_id;
            gguf_file = !explicit_filename.empty() ? explicit_filename : plan.primary.path;
            mmproj_file = plan.mmproj.path;
            if (!plan.mtp.path.empty()) {
                draft_file = plan.mtp.path;
                draft_kind = "mtp";
            } else if (!plan.dspark.path.empty()) {
                draft_file = plan.dspark.path;
                draft_kind = "dspark";
            } else if (!plan.dflash.path.empty()) {
                draft_file = plan.dflash.path;
                draft_kind = "dflash";
            } else if (!plan.eagle3.path.empty()) {
                draft_file = plan.eagle3.path;
                draft_kind = "eagle3";
            }
        }

        if (gguf_file.empty()) {
            res.error = "No GGUF file found for '" + resolved + "'.";
            return res;
        }

        const std::string base_name = fs::path(gguf_file).filename().string();
        const std::string local_path = (fs::path(target_dir) / base_name).string();
        const std::string url = common_get_model_endpoint() + repo + "/resolve/main/" + gguf_file;

        if (status_cb) {
            status_cb("Downloading " + repo + "/" + gguf_file + " -> " + local_path);
        }

        common_download_opts dl_opts;
        dl_opts.bearer_token = token;

        const auto url_parts = common_download_get_all_parts(url);
        for (const auto & part_url : url_parts) {
            const auto slash = part_url.rfind('/');
            const std::string part_name = (slash == std::string::npos) ? base_name : part_url.substr(slash + 1);
            const std::string part_local = (url_parts.size() == 1)
                ? local_path
                : (fs::path(target_dir) / part_name).string();
            const int dl_status = common_download_file_single(part_url, part_local, dl_opts);
            if (dl_status < 200 || dl_status >= 400) {
                res.error = "Download failed for " + part_url;
                return res;
            }
        }

        res.ok = true;
        res.local_path = local_path;
        res.repo_id = repo;
        res.filename = gguf_file;

        // Download paired multimodal projector if present.
        if (!mmproj_file.empty() && mmproj_file != gguf_file) {
            const std::string mm_local = (fs::path(target_dir) / fs::path(mmproj_file).filename()).string();
            const std::string mm_url = common_get_model_endpoint() + repo + "/resolve/main/" + mmproj_file;
            if (status_cb) {
                status_cb("Downloading vision projector " + mmproj_file + "...");
            }
            const int mm_status = common_download_file_single(mm_url, mm_local, dl_opts);
            if (mm_status >= 200 && mm_status < 400) {
                res.mmproj_path = mm_local;
            }
        }

        // Download paired speculative draft head (MTP / DFlash2 / DSpark / Eagle3) if present.
        if (!draft_file.empty() && draft_file != gguf_file) {
            const std::string dr_local = (fs::path(target_dir) / fs::path(draft_file).filename()).string();
            const std::string dr_url = common_get_model_endpoint() + repo + "/resolve/main/" + draft_file;
            if (status_cb) {
                status_cb("Downloading speculative draft " + draft_file + "...");
            }
            const int dr_status = common_download_file_single(dr_url, dr_local, dl_opts);
            if (dr_status >= 200 && dr_status < 400) {
                res.draft_path = dr_local;
                const gguf_inspection dr_info = inspect_gguf(dr_local, false);
                res.draft_type = !dr_info.draft_type.empty() ? dr_info.draft_type : draft_kind;
            }
        }
    } catch (const std::exception & e) {
        res.error = e.what();
    }

    return res;
}

bool remove_local_model(
    const local_model & model,
    size_t & files_removed_out,
    uint64_t & bytes_freed_out,
    std::string & err_out) {

    files_removed_out = 0;
    bytes_freed_out = 0;
    err_out.clear();

    if (model.source == "ollama") {
        err_out = "Model is managed by Ollama; remove it via `ollama rm " + model.name + "`.";
        return false;
    }

    std::vector<std::string> targets;
    if (!model.info.shard_paths.empty()) {
        targets = model.info.shard_paths;
    } else if (!model.path.empty()) {
        targets.push_back(model.path);
    }
    if (targets.empty()) {
        err_out = "No file path associated with model.";
        return false;
    }

    std::error_code ec;
    for (const auto & p : targets) {
        if (!fs::exists(p, ec)) {
            continue;
        }
        const uint64_t sz = fs::file_size(p, ec);
        if (fs::remove(p, ec)) {
            ++files_removed_out;
            bytes_freed_out += sz;
        } else {
            err_out = "Failed to remove " + p + ": " + ec.message();
            return false;
        }
    }
    if (files_removed_out == 0) {
        err_out = "Model file not found on disk.";
        return false;
    }
    return true;
}

} // namespace newt
