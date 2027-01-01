#include "newt-gguf.h"

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <regex>
#include <set>
#include <sstream>
#include <unordered_map>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace fs = std::filesystem;

namespace newt {

namespace {

inline uint16_t bswap16(uint16_t v) {
    return static_cast<uint16_t>((v >> 8) | (v << 8));
}

inline uint32_t bswap32(uint32_t v) {
    return ((v & 0x000000FFu) << 24) |
           ((v & 0x0000FF00u) << 8)  |
           ((v & 0x00FF0000u) >> 8)  |
           ((v & 0xFF000000u) >> 24);
}

inline uint64_t bswap64(uint64_t v) {
    return ((v & 0x00000000000000FFull) << 56) |
           ((v & 0x000000000000FF00ull) << 40) |
           ((v & 0x0000000000FF0000ull) << 24) |
           ((v & 0x00000000FF000000ull) << 8)  |
           ((v & 0x000000FF00000000ull) >> 8)  |
           ((v & 0x0000FF0000000000ull) >> 24) |
           ((v & 0x00FF000000000000ull) >> 40) |
           ((v & 0xFF00000000000000ull) >> 56);
}

struct bin_reader {
    std::ifstream & in;
    uint64_t file_size = 0;
    uint64_t pos = 0;
    bool swap = false;

    bool can_read(uint64_t n) const {
        return n <= file_size && pos <= file_size - n;
    }

    bool read_bytes(void * dst, uint64_t n) {
        if (!can_read(n)) {
            return false;
        }
        if (n == 0) {
            return true;
        }
        in.read(static_cast<char *>(dst), static_cast<std::streamsize>(n));
        if (!in || static_cast<uint64_t>(in.gcount()) != n) {
            return false;
        }
        pos += n;
        return true;
    }

    bool skip(uint64_t n) {
        if (!can_read(n)) {
            return false;
        }
        in.seekg(static_cast<std::streamoff>(pos + n), std::ios::beg);
        if (!in) {
            return false;
        }
        pos += n;
        return true;
    }

    bool u8(uint8_t & v) { return read_bytes(&v, 1); }
    bool i8(int8_t & v) { return read_bytes(&v, 1); }

    bool u16(uint16_t & v) {
        if (!read_bytes(&v, 2)) return false;
        if (swap) v = bswap16(v);
        return true;
    }
    bool i16(int16_t & v) {
        uint16_t tmp = 0;
        if (!u16(tmp)) return false;
        std::memcpy(&v, &tmp, 2);
        return true;
    }

    bool u32(uint32_t & v) {
        if (!read_bytes(&v, 4)) return false;
        if (swap) v = bswap32(v);
        return true;
    }
    bool i32(int32_t & v) {
        uint32_t tmp = 0;
        if (!u32(tmp)) return false;
        std::memcpy(&v, &tmp, 4);
        return true;
    }

    bool u64(uint64_t & v) {
        if (!read_bytes(&v, 8)) return false;
        if (swap) v = bswap64(v);
        return true;
    }
    bool i64(int64_t & v) {
        uint64_t tmp = 0;
        if (!u64(tmp)) return false;
        std::memcpy(&v, &tmp, 8);
        return true;
    }

    bool f32(float & v) {
        uint32_t tmp = 0;
        if (!u32(tmp)) return false;
        std::memcpy(&v, &tmp, 4);
        return true;
    }

    bool f64(double & v) {
        uint64_t tmp = 0;
        if (!u64(tmp)) return false;
        std::memcpy(&v, &tmp, 8);
        return true;
    }

    bool str(std::string & out, uint64_t max_len = 64ull * 1024 * 1024) {
        uint64_t len = 0;
        if (!u64(len)) return false;
        if (len > max_len || !can_read(len)) return false;
        out.resize(static_cast<size_t>(len));
        if (len > 0 && !read_bytes(out.data(), len)) return false;
        return true;
    }
};

struct bin_writer {
    std::ofstream & out;
    uint64_t pos = 0;

    bool write_bytes(const void * src, uint64_t n) {
        if (n == 0) return true;
        out.write(static_cast<const char *>(src), static_cast<std::streamsize>(n));
        if (!out) return false;
        pos += n;
        return true;
    }

    bool write_zeros(uint64_t n) {
        static const char zeros[4096] = {0};
        while (n > 0) {
            uint64_t chunk = std::min<uint64_t>(n, sizeof(zeros));
            if (!write_bytes(zeros, chunk)) return false;
            n -= chunk;
        }
        return true;
    }

    bool u32(uint32_t v) { return write_bytes(&v, 4); }
    bool i64(int64_t v)  { return write_bytes(&v, 8); }
    bool u64(uint64_t v) { return write_bytes(&v, 8); }
    bool str(const std::string & s) {
        return u64(static_cast<uint64_t>(s.size())) && write_bytes(s.data(), s.size());
    }
};

uint64_t align_up(uint64_t v, uint64_t alignment) {
    if (alignment <= 1) return v;
    const uint64_t rem = v % alignment;
    return rem == 0 ? v : v + (alignment - rem);
}

bool is_power_of_two(uint64_t v) {
    return v > 0 && (v & (v - 1)) == 0;
}

uint64_t gguf_scalar_size(uint32_t type) {
    switch (type) {
        case GGUF_TYPE_UINT8:
        case GGUF_TYPE_INT8:
        case GGUF_TYPE_BOOL:    return 1;
        case GGUF_TYPE_UINT16:
        case GGUF_TYPE_INT16:   return 2;
        case GGUF_TYPE_UINT32:
        case GGUF_TYPE_INT32:
        case GGUF_TYPE_FLOAT32: return 4;
        case GGUF_TYPE_UINT64:
        case GGUF_TYPE_INT64:
        case GGUF_TYPE_FLOAT64: return 8;
        default: return 0;
    }
}

// Remap legacy v1 ABI ggml_type IDs 200..209 -> GGML_TYPE_NF4 (44) .. GGML_TYPE_TQ3_QJL (53).
// Unlike llama_ftype (which places MXFP4 at 44), ggml_type places MXFP4 at 39 so 44..53 is contiguous.
static uint32_t normalize_legacy_ggml_type(uint32_t raw_type) {
    if (raw_type >= 200 && raw_type <= 209) {
        return static_cast<uint32_t>(GGML_TYPE_NF4) + (raw_type - 200);
    }
    return raw_type;
}

uint64_t compute_tensor_nbytes(const std::vector<int64_t> & dims, uint32_t raw_type, bool & type_ok) {
    type_ok = false;
    raw_type = normalize_legacy_ggml_type(raw_type);
    if (raw_type >= static_cast<uint32_t>(GGML_TYPE_COUNT)) {
        return 0;
    }
    const auto t = static_cast<ggml_type>(raw_type);
    const int64_t blck = ggml_blck_size(t);
    const size_t tsize = ggml_type_size(t);
    if (blck <= 0 || tsize == 0) {
        return 0;
    }
    if (dims.empty()) {
        type_ok = true;
        return 0;
    }
    if (dims[0] < 0 || (dims[0] % blck) != 0) {
        return 0;
    }
    uint64_t ne0_blocks = static_cast<uint64_t>(dims[0] / blck);
    uint64_t total = ne0_blocks * static_cast<uint64_t>(tsize);
    for (size_t i = 1; i < dims.size(); ++i) {
        if (dims[i] < 0) return 0;
        const uint64_t d = static_cast<uint64_t>(dims[i]);
        if (d > 0 && total > std::numeric_limits<uint64_t>::max() / d) {
            return 0;
        }
        total *= d;
    }
    type_ok = true;
    return total;
}

bool read_kv_raw(bin_reader & r, uint32_t type, std::vector<uint8_t> * raw_le_out, std::string * preview_out, uint64_t * uint_val_out, std::vector<uint32_t> * uint_arr_out = nullptr) {
    auto append_le = [&](const void * p, size_t n) {
        if (!raw_le_out) return;
        const auto * b = static_cast<const uint8_t *>(p);
        raw_le_out->insert(raw_le_out->end(), b, b + n);
    };

    switch (type) {
        case GGUF_TYPE_UINT8: {
            uint8_t v = 0; if (!r.u8(v)) return false;
            append_le(&v, 1);
            if (preview_out) *preview_out = std::to_string(v);
            if (uint_val_out) *uint_val_out = v;
            return true;
        }
        case GGUF_TYPE_INT8: {
            int8_t v = 0; if (!r.i8(v)) return false;
            append_le(&v, 1);
            if (preview_out) *preview_out = std::to_string(v);
            if (uint_val_out && v >= 0) *uint_val_out = static_cast<uint64_t>(v);
            return true;
        }
        case GGUF_TYPE_BOOL: {
            uint8_t v = 0; if (!r.u8(v)) return false;
            append_le(&v, 1);
            if (preview_out) *preview_out = v ? "true" : "false";
            return true;
        }
        case GGUF_TYPE_UINT16: {
            uint16_t v = 0; if (!r.u16(v)) return false;
            append_le(&v, 2);
            if (preview_out) *preview_out = std::to_string(v);
            if (uint_val_out) *uint_val_out = v;
            return true;
        }
        case GGUF_TYPE_INT16: {
            int16_t v = 0; if (!r.i16(v)) return false;
            append_le(&v, 2);
            if (preview_out) *preview_out = std::to_string(v);
            if (uint_val_out && v >= 0) *uint_val_out = static_cast<uint64_t>(v);
            return true;
        }
        case GGUF_TYPE_UINT32: {
            uint32_t v = 0; if (!r.u32(v)) return false;
            append_le(&v, 4);
            if (preview_out) *preview_out = std::to_string(v);
            if (uint_val_out) *uint_val_out = v;
            return true;
        }
        case GGUF_TYPE_INT32: {
            int32_t v = 0; if (!r.i32(v)) return false;
            append_le(&v, 4);
            if (preview_out) *preview_out = std::to_string(v);
            if (uint_val_out && v >= 0) *uint_val_out = static_cast<uint64_t>(v);
            return true;
        }
        case GGUF_TYPE_FLOAT32: {
            float v = 0; if (!r.f32(v)) return false;
            append_le(&v, 4);
            if (preview_out) {
                std::ostringstream oss;
                oss << v;
                *preview_out = oss.str();
            }
            return true;
        }
        case GGUF_TYPE_UINT64: {
            uint64_t v = 0; if (!r.u64(v)) return false;
            append_le(&v, 8);
            if (preview_out) *preview_out = std::to_string(v);
            if (uint_val_out) *uint_val_out = v;
            return true;
        }
        case GGUF_TYPE_INT64: {
            int64_t v = 0; if (!r.i64(v)) return false;
            append_le(&v, 8);
            if (preview_out) *preview_out = std::to_string(v);
            if (uint_val_out && v >= 0) *uint_val_out = static_cast<uint64_t>(v);
            return true;
        }
        case GGUF_TYPE_FLOAT64: {
            double v = 0; if (!r.f64(v)) return false;
            append_le(&v, 8);
            if (preview_out) {
                std::ostringstream oss;
                oss << v;
                *preview_out = oss.str();
            }
            return true;
        }
        case GGUF_TYPE_STRING: {
            std::string s;
            if (!r.str(s)) return false;
            uint64_t len = static_cast<uint64_t>(s.size());
            append_le(&len, 8);
            if (len > 0) append_le(s.data(), s.size());
            if (preview_out) *preview_out = s;
            return true;
        }
        case GGUF_TYPE_ARRAY: {
            uint32_t elem_type = 0;
            uint64_t count = 0;
            if (!r.u32(elem_type) || !r.u64(count)) return false;
            if (elem_type >= static_cast<uint32_t>(GGUF_TYPE_COUNT) || elem_type == GGUF_TYPE_ARRAY) {
                return false;
            }
            append_le(&elem_type, 4);
            append_le(&count, 8);
            if (preview_out) {
                *preview_out = "[array x" + std::to_string(count) + "]";
            }
            const uint64_t ssz = gguf_scalar_size(elem_type);
            if (ssz > 0) {
                if (count > std::numeric_limits<uint64_t>::max() / ssz) return false;
                const uint64_t total_bytes = count * ssz;
                if (!r.can_read(total_bytes)) return false;
                const bool decode_u32 = (uint_arr_out != nullptr && count <= 4096 &&
                    (elem_type == GGUF_TYPE_UINT8 || elem_type == GGUF_TYPE_INT8 ||
                     elem_type == GGUF_TYPE_UINT16 || elem_type == GGUF_TYPE_INT16 ||
                     elem_type == GGUF_TYPE_UINT32 || elem_type == GGUF_TYPE_INT32 ||
                     elem_type == GGUF_TYPE_UINT64 || elem_type == GGUF_TYPE_INT64));
                if (!raw_le_out && !decode_u32) {
                    return r.skip(total_bytes);
                }
                std::vector<uint8_t> tmp_buf;
                uint8_t * ptr = nullptr;
                if (raw_le_out) {
                    const size_t base = raw_le_out->size();
                    raw_le_out->resize(base + static_cast<size_t>(total_bytes));
                    ptr = raw_le_out->data() + base;
                } else {
                    tmp_buf.resize(static_cast<size_t>(total_bytes));
                    ptr = tmp_buf.data();
                }
                if (total_bytes > 0 && !r.read_bytes(ptr, total_bytes)) return false;
                if (r.swap && ssz > 1) {
                    for (uint64_t i = 0; i < count; ++i) {
                        std::reverse(ptr + i * ssz, ptr + (i + 1) * ssz);
                    }
                }
                if (decode_u32) {
                    uint_arr_out->clear();
                    uint_arr_out->reserve(static_cast<size_t>(count));
                    for (uint64_t i = 0; i < count; ++i) {
                        const uint8_t * e = ptr + i * ssz;
                        uint32_t v = 0;
                        switch (elem_type) {
                            case GGUF_TYPE_UINT8:  { uint8_t  x = 0; std::memcpy(&x, e, 1); v = x; break; }
                            case GGUF_TYPE_INT8:   { int8_t   x = 0; std::memcpy(&x, e, 1); v = x > 0 ? static_cast<uint32_t>(x) : 0u; break; }
                            case GGUF_TYPE_UINT16: { uint16_t x = 0; std::memcpy(&x, e, 2); v = x; break; }
                            case GGUF_TYPE_INT16:  { int16_t  x = 0; std::memcpy(&x, e, 2); v = x > 0 ? static_cast<uint32_t>(x) : 0u; break; }
                            case GGUF_TYPE_UINT32: { uint32_t x = 0; std::memcpy(&x, e, 4); v = x; break; }
                            case GGUF_TYPE_INT32:  { int32_t  x = 0; std::memcpy(&x, e, 4); v = x > 0 ? static_cast<uint32_t>(x) : 0u; break; }
                            case GGUF_TYPE_UINT64: { uint64_t x = 0; std::memcpy(&x, e, 8); v = static_cast<uint32_t>(std::min<uint64_t>(x, std::numeric_limits<uint32_t>::max())); break; }
                            case GGUF_TYPE_INT64:  { int64_t  x = 0; std::memcpy(&x, e, 8); v = x > 0 ? static_cast<uint32_t>(std::min<int64_t>(x, std::numeric_limits<uint32_t>::max())) : 0u; break; }
                            default: break;
                        }
                        uint_arr_out->push_back(v);
                    }
                }
                return true;
            }
            if (elem_type == GGUF_TYPE_STRING) {
                for (uint64_t i = 0; i < count; ++i) {
                    std::string elem;
                    if (!r.str(elem)) return false;
                    if (raw_le_out) {
                        uint64_t len = static_cast<uint64_t>(elem.size());
                        append_le(&len, 8);
                        if (len > 0) append_le(elem.data(), elem.size());
                    }
                }
                return true;
            }
            return false;
        }
        default:
            return false;
    }
}

std::string infer_arch_from_keys(const std::vector<std::string> & keys) {
    std::unordered_map<std::string, int> counts;
    for (const auto & k : keys) {
        const auto dot = k.find('.');
        if (dot == std::string::npos) continue;
        const std::string prefix = k.substr(0, dot);
        if (prefix == "general" || prefix == "tokenizer" || prefix == "split" || prefix == "quantize") continue;
        if (k.find(".block_count") != std::string::npos || k.find(".embedding_length") != std::string::npos) {
            counts[prefix] += 10;
        } else {
            counts[prefix] += 1;
        }
    }
    std::string best;
    int best_score = 0;
    for (const auto & kv : counts) {
        if (kv.second > best_score) {
            best_score = kv.second;
            best = kv.first;
        }
    }
    return best;
}

std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

bool is_f16_nan_or_inf(uint16_t h) {
    return (h & 0x7C00u) == 0x7C00u;
}

bool is_bf16_nan_or_inf(uint16_t h) {
    return (h & 0x7F80u) == 0x7F80u;
}

} // namespace

bool gguf_inspection::valid() const {
    for (const auto & iss : issues) {
        if (iss.severity == gguf_issue_severity::ERR) {
            return false;
        }
    }
    return magic_ok;
}

bool gguf_inspection::has_warnings() const {
    for (const auto & iss : issues) {
        if (iss.severity == gguf_issue_severity::WARNING) {
            return true;
        }
    }
    return false;
}

bool gguf_inspection::has_auto_repairable() const {
    for (const auto & iss : issues) {
        if (iss.auto_repairable) {
            return true;
        }
    }
    return false;
}

std::string format_bytes(uint64_t bytes) {
    static const char * units[] = {"B", "KiB", "MiB", "GiB", "TiB"};
    double v = static_cast<double>(bytes);
    size_t u = 0;
    while (v >= 1024.0 && u + 1 < 5) {
        v /= 1024.0;
        ++u;
    }
    std::ostringstream oss;
    if (u == 0) {
        oss << bytes << " B";
    } else if (v >= 100.0) {
        oss << std::fixed << std::setprecision(1) << v << " " << units[u];
    } else {
        oss << std::fixed << std::setprecision(2) << v << " " << units[u];
    }
    return oss.str();
}

std::string format_params(uint64_t params) {
    if (params == 0) return "?";
    std::ostringstream oss;
    if (params >= 1000000000ull) {
        oss << std::fixed << std::setprecision(1) << (static_cast<double>(params) / 1e9) << "B";
    } else if (params >= 1000000ull) {
        oss << std::fixed << std::setprecision(0) << (static_cast<double>(params) / 1e6) << "M";
    } else if (params >= 1000ull) {
        oss << std::fixed << std::setprecision(0) << (static_cast<double>(params) / 1e3) << "K";
    } else {
        oss << params;
    }
    return oss.str();
}

std::string gguf_file_type_label(uint32_t ft) {
    switch (ft) {
        case 0:  return "F32";
        case 1:  return "F16";
        case 2:  return "Q4_0";
        case 3:  return "Q4_1";
        case 7:  return "Q8_0";
        case 8:  return "Q5_0";
        case 9:  return "Q5_1";
        case 10: return "Q2_K";
        case 11: return "Q3_K_S";
        case 12: return "Q3_K_M";
        case 13: return "Q3_K_L";
        case 14: return "Q4_K_S";
        case 15: return "Q4_K_M";
        case 16: return "Q5_K_S";
        case 17: return "Q5_K_M";
        case 18: return "Q6_K";
        case 19: return "IQ2_XXS";
        case 20: return "IQ2_XS";
        case 21: return "Q2_K_S";
        case 22: return "IQ3_XS";
        case 23: return "IQ3_XXS";
        case 24: return "IQ1_S";
        case 25: return "IQ4_NL";
        case 26: return "IQ3_S";
        case 27: return "IQ3_M";
        case 28: return "IQ2_S";
        case 29: return "IQ2_M";
        case 30: return "IQ4_XS";
        case 31: return "IQ1_M";
        case 32: return "BF16";
        case 36: return "TQ1_0";
        case 37: return "TQ2_0";
        case 38: return "MXFP4";
        case 39: return "NVFP4";
        case 40: return "Q1_0";
        case 41: return "Q2_0";
        case 42: return "F8_E4M3";
        case 200: return "NF4";
        case 201: return "TQ3_0";
        case 202: return "TQ4_0";
        case 203: return "PQ5_0";
        case 204: return "PQ3_0";
        case 205: return "PQ4_0";
        case 206: return "PQ4_1";
        case 43: return "NF4";
        case 44: return "MXFP4";
        case 45: return "TQ3_0";
        case 46: return "TQ4_0";
        case 47: return "PQ5_0";
        case 48: return "PQ3_0";
        case 49: return "PQ4_0";
        case 50: return "PQ4_1";
        case 143: return "PTQ1_0";
        case 210: return "PQ4_2";
        default: return "TYPE_" + std::to_string(ft);
    }
}

std::string gguf_tensor_type_name(uint32_t tensor_type) {
    tensor_type = normalize_legacy_ggml_type(tensor_type);
    if (tensor_type < static_cast<uint32_t>(GGML_TYPE_COUNT)) {
        const char * name = ggml_type_name(static_cast<ggml_type>(tensor_type));
        if (name && name[0] != '\0') {
            return name;
        }
    }
    return "T" + std::to_string(tensor_type);
}

bool parse_split_filename(const std::string & path, std::string & prefix, uint32_t & idx_1based, uint32_t & total) {
    static const std::regex re(R"((.+)-(\d{5})-of-(\d{5})\.gguf$)", std::regex::icase);
    std::smatch m;
    if (!std::regex_match(path, m, re)) {
        return false;
    }
    prefix = m[1].str();
    idx_1based = static_cast<uint32_t>(std::stoul(m[2].str()));
    total = static_cast<uint32_t>(std::stoul(m[3].str()));
    return total > 1 && idx_1based >= 1 && idx_1based <= total;
}

std::string builtin_chat_template(const std::string & arch_or_preset) {
    const std::string key = to_lower(arch_or_preset);
    if (key.find("llama") != std::string::npos) {
        return "{{ bos_token }}{% for message in messages %}<|start_header_id|>{{ message['role'] }}<|end_header_id|>\n\n{{ message['content'] | trim }}<|eot_id|>{% endfor %}{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>\n\n{% endif %}";
    }
    if (key.find("gemma") != std::string::npos) {
        return "{{ bos_token }}{% for message in messages %}{% set role = 'model' if message['role'] == 'assistant' else message['role'] %}<start_of_turn>{{ role }}\n{{ message['content'] | trim }}<end_of_turn>\n{% endfor %}{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}";
    }
    if (key.find("mistral") != std::string::npos) {
        return "{{ bos_token }}{% for message in messages %}{% if message['role'] == 'user' %}[INST] {{ message['content'] | trim }} [/INST]{% elif message['role'] == 'assistant' %}{{ message['content'] | trim }}{{ eos_token }}{% endif %}{% endfor %}";
    }
    if (key.find("deepseek") != std::string::npos) {
        return "{{ bos_token }}{% for message in messages %}{% if message['role'] == 'system' %}{{ message['content'] }}{% elif message['role'] == 'user' %}<｜User｜>{{ message['content'] }}<｜Assistant｜>{% elif message['role'] == 'assistant' %}{{ message['content'] }}<｜end▁of▁sentence｜>{% endif %}{% endfor %}";
    }
    // Default universal ChatML (Qwen, SmolLM, Phi, Yi, OpenHermes, etc.)
    return "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
}

gguf_inspection inspect_gguf(const std::string & path, bool scan_weights) {
    gguf_inspection res;
    res.path = path;

    std::error_code ec;
    if (!fs::exists(path, ec) || !fs::is_regular_file(path, ec)) {
        res.issues.push_back({
            gguf_issue_severity::ERR,
            "FILE_NOT_FOUND",
            "File does not exist or is not a regular file: " + path,
            "Verify the path or pull the model with `newt pull`.",
            false
        });
        return res;
    }

    res.file_size = fs::file_size(path, ec);
    res.total_shards_size = res.file_size;

    // Check split sibling shards by filename pattern first
    std::string split_prefix;
    uint32_t split_idx = 0;
    uint32_t split_tot = 0;
    if (parse_split_filename(path, split_prefix, split_idx, split_tot)) {
        res.split_no = split_idx - 1;
        res.split_count = split_tot;
        uint64_t sum_bytes = 0;
        for (uint32_t i = 1; i <= split_tot; ++i) {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "-%05u-of-%05u.gguf", i, split_tot);
            std::string shard = split_prefix + buf;
            if (fs::exists(shard, ec)) {
                res.shard_paths.push_back(shard);
                sum_bytes += fs::file_size(shard, ec);
            } else {
                res.missing_shards.push_back(shard);
            }
        }
        res.total_shards_size = sum_bytes;
        if (!res.missing_shards.empty()) {
            res.issues.push_back({
                gguf_issue_severity::ERR,
                "MISSING_SHARD",
                "Missing " + std::to_string(res.missing_shards.size()) + " of " + std::to_string(split_tot) +
                    " split shard(s) (first missing: " + fs::path(res.missing_shards[0]).filename().string() + ")",
                "Re-download the complete model set with `newt pull <repo>`.",
                false
            });
        }
    }

    std::ifstream in(path, std::ios::binary);
    if (!in) {
        res.issues.push_back({
            gguf_issue_severity::ERR,
            "FILE_UNREADABLE",
            "Failed to open file for reading: " + path,
            "Check file permissions.",
            false
        });
        return res;
    }

    bin_reader r{in, res.file_size, 0, false};

    char magic[4] = {0, 0, 0, 0};
    if (!r.read_bytes(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
        std::string got;
        for (char c : magic) {
            got += (c >= 32 && c < 127) ? c : '.';
        }
        res.issues.push_back({
            gguf_issue_severity::ERR,
            "BAD_MAGIC",
            "Invalid GGUF magic header (expected 'GGUF', got '" + got + "')",
            "File may be an HTML error page, safetensors checkpoint, or corrupted download.",
            false
        });
        return res;
    }
    res.magic_ok = true;

    uint32_t raw_ver = 0;
    if (!r.u32(raw_ver)) {
        res.issues.push_back({
            gguf_issue_severity::ERR,
            "TRUNCATED_HEADER",
            "File truncated inside GGUF version header.",
            "Re-download the model file.",
            false
        });
        return res;
    }

    if (raw_ver == 0x02000000u || raw_ver == 0x03000000u || raw_ver == 0x01000000u) {
        res.big_endian = true;
        r.swap = true;
        res.version = bswap32(raw_ver);
        res.issues.push_back({
            gguf_issue_severity::WARNING,
            "BIG_ENDIAN",
            "GGUF file is big-endian (version " + std::to_string(res.version) + "); little-endian hosts require byte-swapping.",
            "Run `newt repair` to convert the header and metadata to little-endian.",
            true
        });
    } else {
        res.version = raw_ver;
    }

    if (res.version < 2 || res.version > 3) {
        res.issues.push_back({
            gguf_issue_severity::ERR,
            "UNSUPPORTED_VERSION",
            "Unsupported GGUF version " + std::to_string(res.version) + " (supported: v2, v3).",
            "Re-convert the model from Hugging Face with `convert_hf_to_gguf.py`.",
            false
        });
        return res;
    }

    int64_t n_tensors_i64 = 0;
    int64_t n_kv_i64 = 0;
    if (!r.i64(n_tensors_i64) || !r.i64(n_kv_i64) || n_tensors_i64 < 0 || n_kv_i64 < 0 ||
        n_tensors_i64 > 1000000 || n_kv_i64 > 1000000) {
        res.issues.push_back({
            gguf_issue_severity::ERR,
            "TRUNCATED_HEADER",
            "Invalid or truncated tensor/KV count in GGUF header.",
            "File header is corrupted; re-download the GGUF.",
            false
        });
        return res;
    }
    res.n_tensors = static_cast<uint64_t>(n_tensors_i64);
    res.n_kv = static_cast<uint64_t>(n_kv_i64);

    // Parse KV metadata
    std::set<std::string> seen_keys;
    std::vector<std::string> all_keys;
    std::unordered_map<std::string, uint64_t> uint_kvs;
    std::unordered_map<std::string, std::vector<uint32_t>> uint_arr_kvs;
    std::string general_type;
    bool found_duplicate_kv = false;
    bool has_dflash2_kv = false;

    for (uint64_t i = 0; i < res.n_kv; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!r.str(key, 65536) || !r.u32(vtype)) {
            res.issues.push_back({
                gguf_issue_severity::ERR,
                "TRUNCATED_KV",
                "File truncated while reading KV entry #" + std::to_string(i) + " of " + std::to_string(res.n_kv) + ".",
                "Re-download the GGUF file.",
                false
            });
            return res;
        }
        if (vtype >= static_cast<uint32_t>(GGUF_TYPE_COUNT)) {
            res.issues.push_back({
                gguf_issue_severity::ERR,
                "INVALID_KV_TYPE",
                "Unknown GGUF KV value type " + std::to_string(vtype) + " for key '" + key + "'.",
                "Header metadata is corrupt; re-convert or re-download.",
                false
            });
            return res;
        }
        if (!seen_keys.insert(key).second) {
            found_duplicate_kv = true;
        }
        all_keys.push_back(key);

        std::string preview;
        uint64_t uval = 0;
        const bool want_kv_arr = (vtype == GGUF_TYPE_ARRAY && key.size() > 24 &&
                                  key.compare(key.size() - 24, 24, ".attention.head_count_kv") == 0);
        std::vector<uint32_t> uarr;
        if (!read_kv_raw(r, vtype, nullptr, &preview, &uval, want_kv_arr ? &uarr : nullptr)) {
            res.issues.push_back({
                gguf_issue_severity::ERR,
                "TRUNCATED_KV",
                "File truncated inside value for KV key '" + key + "'.",
                "Re-download the GGUF file.",
                false
            });
            return res;
        }
        if (want_kv_arr && !uarr.empty()) {
            uint_arr_kvs[key] = std::move(uarr);
        }

        if (key == "general.architecture" && vtype == GGUF_TYPE_STRING) {
            res.architecture = preview;
        } else if (key == "general.type" && vtype == GGUF_TYPE_STRING) {
            general_type = preview;
        } else if (key == "general.name" && vtype == GGUF_TYPE_STRING) {
            res.model_name = preview;
        } else if (key == "general.base_model.0.name" && vtype == GGUF_TYPE_STRING) {
            res.base_model_name = preview;
        } else if (key == "general.file_type") {
            res.file_type = static_cast<uint32_t>(uval);
            res.has_file_type = true;
            res.quant_label = gguf_file_type_label(res.file_type);
        } else if (key == GGUF_KEY_GENERAL_ALIGNMENT) {
            res.alignment = uval;
            res.alignment_explicit = true;
        } else if (key == "tokenizer.chat_template" && vtype == GGUF_TYPE_STRING) {
            res.has_chat_template = !preview.empty();
            res.chat_template = preview;
        } else if (key == "split.no") {
            res.split_no = static_cast<uint32_t>(uval);
        } else if (key == "split.count") {
            if (uval > res.split_count) res.split_count = static_cast<uint32_t>(uval);
        } else if (key == "zaya.single_forward.mask_token_id" || key == "zaya.single_forward.block_size") {
            res.has_zaya_diff = true;
        } else if (key == "dflash.selector_rank" || key == "dflash.selector_top_k") {
            has_dflash2_kv = true;
        }

        if (vtype == GGUF_TYPE_UINT32 || vtype == GGUF_TYPE_INT32 ||
            vtype == GGUF_TYPE_UINT64 || vtype == GGUF_TYPE_INT64 ||
            vtype == GGUF_TYPE_UINT16 || vtype == GGUF_TYPE_UINT8) {
            uint_kvs[key] = uval;
        }

        if (res.kv_preview.size() < 512) {
            std::string short_val = preview;
            if (short_val.size() > 160) {
                short_val = short_val.substr(0, 157) + "...";
            }
            for (char & c : short_val) {
                if (c == '\n' || c == '\r' || c == '\t') c = ' ';
            }
            res.kv_preview.emplace_back(key, short_val);
        }
    }

    if (found_duplicate_kv) {
        res.issues.push_back({
            gguf_issue_severity::WARNING,
            "DUPLICATE_KV",
            "GGUF header contains duplicate metadata keys (later keys shadow earlier ones).",
            "Run `newt repair` to deduplicate metadata keys cleanly.",
            true
        });
    }

    if (res.alignment_explicit && !is_power_of_two(res.alignment)) {
        res.issues.push_back({
            gguf_issue_severity::ERR,
            "BAD_ALIGNMENT",
            "Invalid general.alignment=" + std::to_string(res.alignment) + " (must be a power of 2, usually 32).",
            "Run `newt repair` to reset alignment to 32 and repack tensors.",
            true
        });
        res.alignment = GGUF_DEFAULT_ALIGNMENT;
    }

    if (res.architecture.empty()) {
        const std::string inferred = infer_arch_from_keys(all_keys);
        res.issues.push_back({
            gguf_issue_severity::ERR,
            "MISSING_ARCHITECTURE",
            "Missing required `general.architecture` metadata key" +
                (inferred.empty() ? "." : " (inferred candidate: '" + inferred + "')."),
            "Run `newt repair` to restore `general.architecture`.",
            !inferred.empty()
        });
        if (!inferred.empty()) {
            res.architecture = inferred;
        }
    }

    // Pull architecture-prefixed dimensions
    auto get_arch_u32 = [&](const std::string & suffix) -> uint32_t {
        if (!res.architecture.empty()) {
            auto it = uint_kvs.find(res.architecture + "." + suffix);
            if (it != uint_kvs.end()) return static_cast<uint32_t>(it->second);
        }
        for (const auto & kv : uint_kvs) {
            if (kv.first.size() > suffix.size() + 1 &&
                kv.first.compare(kv.first.size() - suffix.size() - 1, suffix.size() + 1, "." + suffix) == 0) {
                return static_cast<uint32_t>(kv.second);
            }
        }
        return 0;
    };

    res.n_layers          = get_arch_u32("block_count");
    res.context_length    = get_arch_u32("context_length");
    res.embedding_length  = get_arch_u32("embedding_length");
    res.head_count        = get_arch_u32("attention.head_count");
    res.head_count_kv     = get_arch_u32("attention.head_count_kv");
    {
        auto it = !res.architecture.empty()
            ? uint_arr_kvs.find(res.architecture + ".attention.head_count_kv")
            : uint_arr_kvs.end();
        if (it == uint_arr_kvs.end() && !uint_arr_kvs.empty()) {
            it = uint_arr_kvs.begin();
        }
        if (it != uint_arr_kvs.end() && !it->second.empty()) {
            res.head_count_kv_arr = it->second;
            if (res.head_count_kv == 0) {
                uint32_t mx = 0;
                for (uint32_t v : res.head_count_kv_arr) {
                    if (v > mx) mx = v;
                }
                res.head_count_kv = mx;
            }
        }
    }
    if (res.head_count_kv == 0) res.head_count_kv = res.head_count;
    res.key_length        = get_arch_u32("attention.key_length");
    res.value_length      = get_arch_u32("attention.value_length");
    if (res.key_length == 0 && res.head_count > 0 && res.embedding_length > 0) {
        res.key_length = res.embedding_length / res.head_count;
    }
    if (res.value_length == 0) res.value_length = res.key_length;
    res.expert_count         = get_arch_u32("expert_count");
    res.expert_used_count    = get_arch_u32("expert_used_count");
    res.nextn_predict_layers = get_arch_u32("nextn_predict_layers");
    res.ssm_state_size       = get_arch_u32("ssm.state_size");
    res.ssm_inner_size       = get_arch_u32("ssm.inner_size");
    res.ssm_conv_kernel      = get_arch_u32("ssm.conv_kernel");
    res.ssm_group_count      = get_arch_u32("ssm.group_count");
    {
        auto it = uint_kvs.find("clip.vision.projection_dim");
        if (it != uint_kvs.end()) {
            res.vision_projection_dim = static_cast<uint32_t>(it->second);
        }
    }
    res.is_mmproj = (to_lower(res.architecture) == "clip" || to_lower(general_type) == "mmproj");

    // Detect Newt ultra-low-bit custom quantization formats when general.file_type is generic (F16/BF16/F32)
    if (res.quant_label.empty() || res.quant_label == "F16" || res.quant_label == "BF16" || res.quant_label == "F32") {
        uint32_t qtip_r = 0;
        uint32_t flute_bits = 0;
        bool has_qtip = false;
        bool has_flute = false;
        bool has_bitcos = false;
        for (const auto & kv : uint_kvs) {
            if (kv.first.rfind("qtip.", 0) == 0) {
                has_qtip = true;
                if (kv.first.size() > 2 && kv.first.compare(kv.first.size() - 2, 2, ".R") == 0) {
                    qtip_r = static_cast<uint32_t>(kv.second);
                }
            } else if (kv.first.rfind("flute.", 0) == 0) {
                has_flute = true;
                if (kv.first.size() > 5 && kv.first.compare(kv.first.size() - 5, 5, ".bits") == 0) {
                    flute_bits = static_cast<uint32_t>(kv.second);
                }
            } else if (kv.first.rfind("bitcos.", 0) == 0) {
                has_bitcos = true;
            }
        }
        if (has_qtip) {
            res.quant_label = qtip_r > 0 ? ("QTIP" + std::to_string(qtip_r) + "B") : "QTIP";
        } else if (has_flute) {
            res.quant_label = flute_bits > 0 ? ("FLUTE" + std::to_string(flute_bits) + "B") : "FLUTE";
        } else if (has_bitcos) {
            res.quant_label = "BITCOS";
        }
    }

    // Parse tensor info table
    res.tensors.reserve(static_cast<size_t>(res.n_tensors));
    uint64_t total_params = 0;
    std::set<std::string> seen_tensors;
    bool dup_tensor = false;
    bool misaligned = false;
    bool bad_tensor_type = false;
    bool has_trunk_blk0 = false;
    bool has_nextn_eh_proj = false;
    bool has_dflash2_selector = false;
    bool has_dspark_markov = false;
    bool has_eagle3_fc = false;
    std::map<uint32_t, uint64_t> moe_layer_bytes;

    for (uint64_t i = 0; i < res.n_tensors; ++i) {
        gguf_tensor_record tr;
        uint32_t n_dims = 0;
        if (!r.str(tr.name, 4096) || !r.u32(n_dims) || n_dims > 8) {
            res.issues.push_back({
                gguf_issue_severity::ERR,
                "TRUNCATED_TENSOR_INFO",
                "File truncated inside tensor descriptor #" + std::to_string(i) + ".",
                "Re-download the GGUF file.",
                false
            });
            return res;
        }
        tr.dims.resize(n_dims);
        uint64_t ne = n_dims > 0 ? 1 : 0;
        for (uint32_t d = 0; d < n_dims; ++d) {
            if (!r.i64(tr.dims[d]) || tr.dims[d] < 0) {
                res.issues.push_back({
                    gguf_issue_severity::ERR,
                    "INVALID_TENSOR_DIM",
                    "Invalid dimension on tensor '" + tr.name + "'.",
                    "Header tensor table is corrupt; re-download.",
                    false
                });
                return res;
            }
            const uint64_t dim_u = static_cast<uint64_t>(tr.dims[d]);
            if (dim_u > 0 && ne > std::numeric_limits<uint64_t>::max() / dim_u) {
                res.issues.push_back({
                    gguf_issue_severity::ERR,
                    "INVALID_TENSOR_DIM",
                    "Dimension product overflows uint64 on tensor '" + tr.name + "'.",
                    "Header tensor table is corrupt; re-download.",
                    false
                });
                return res;
            }
            ne *= dim_u;
        }
        if (!r.u32(tr.type) || !r.u64(tr.offset)) {
            res.issues.push_back({
                gguf_issue_severity::ERR,
                "TRUNCATED_TENSOR_INFO",
                "File truncated reading type/offset for tensor '" + tr.name + "'.",
                "Re-download the GGUF file.",
                false
            });
            return res;
        }
        bool tok = false;
        tr.byte_size = compute_tensor_nbytes(tr.dims, tr.type, tok);
        if (!tok) {
            bad_tensor_type = true;
        }
        if (res.alignment > 1 && (tr.offset % res.alignment) != 0) {
            misaligned = true;
        }
        if (!seen_tensors.insert(tr.name).second) {
            dup_tensor = true;
        }
        if (tr.name == "per_layer_token_embd.weight") {
            res.ple_weight_bytes = tr.byte_size;
        } else if (tr.name == "token_embd.weight") {
            res.token_embd_bytes = tr.byte_size;
        } else if (tr.name == "blk.0.attn_norm.weight" || tr.name == "blk.0.hc_attn_norm.weight") {
            has_trunk_blk0 = true;
        } else if (tr.name.size() >= 20 &&
                   tr.name.compare(tr.name.size() - 20, 20, "nextn.eh_proj.weight") == 0) {
            has_nextn_eh_proj = true;
        } else if (tr.name == "selector_hidden.weight" || tr.name == "selector_predecessor.weight") {
            has_dflash2_selector = true;
        } else if (tr.name.find("markov") != std::string::npos || tr.name.find("dspark") != std::string::npos) {
            has_dspark_markov = true;
        } else if (tr.name == "eagle.fc.weight" || tr.name == "fc.weight") {
            has_eagle3_fc = true;
        }
        if (tr.name.rfind("blk.", 0) == 0 &&
            tr.name.find(".ffn_") != std::string::npos &&
            tr.name.find("_exps") != std::string::npos) {
            const size_t dot2 = tr.name.find('.', 4);
            if (dot2 != std::string::npos && dot2 > 4) {
                bool digits_ok = true;
                uint32_t layer_idx = 0;
                for (size_t k = 4; k < dot2; ++k) {
                    const char ch = tr.name[k];
                    if (ch < '0' || ch > '9') {
                        digits_ok = false;
                        break;
                    }
                    layer_idx = layer_idx * 10u + static_cast<uint32_t>(ch - '0');
                }
                if (digits_ok) {
                    moe_layer_bytes[layer_idx] += tr.byte_size;
                }
            }
        }
        if (total_params > std::numeric_limits<uint64_t>::max() - ne) {
            total_params = std::numeric_limits<uint64_t>::max();
        } else {
            total_params += ne;
        }
        res.tensors.push_back(std::move(tr));
    }

    res.is_mtp_only = has_nextn_eh_proj && !has_trunk_blk0;
    for (const auto & kv : moe_layer_bytes) {
        res.moe_expert_layer_bytes.push_back(kv);
    }
    {
        const std::string arch_low = to_lower(res.architecture);
        if (arch_low == "dflash") {
            if (has_dflash2_selector || has_dflash2_kv) {
                res.draft_type = "dflash2";
            } else if (has_dspark_markov) {
                res.draft_type = "dspark";
            } else {
                res.draft_type = "dflash";
            }
        } else if (res.is_mtp_only) {
            res.draft_type = "mtp";
        } else if (arch_low == "eagle3" || (arch_low == "eagle" && has_eagle3_fc)) {
            res.draft_type = "eagle3";
        }
    }
    res.param_count = total_params;
    res.header_end = r.pos;
    res.data_offset = align_up(r.pos, res.alignment);

    if (bad_tensor_type) {
        res.issues.push_back({
            gguf_issue_severity::ERR,
            "UNKNOWN_TENSOR_TYPE",
            "One or more tensors use an unknown or incompatible ggml_type.",
            "Update Newt to the latest release or re-convert the model.",
            false
        });
    }
    if (dup_tensor) {
        res.issues.push_back({
            gguf_issue_severity::ERR,
            "DUPLICATE_TENSOR",
            "Duplicate tensor names detected in GGUF tensor table.",
            "Re-convert the model from source weights.",
            false
        });
    }
    if (misaligned) {
        res.issues.push_back({
            gguf_issue_severity::ERR,
            "MISALIGNED_TENSORS",
            "One or more tensor offsets are not aligned to general.alignment (" + std::to_string(res.alignment) + " bytes).",
            "Run `newt repair` to rewrite aligned tensor offsets cleanly.",
            true
        });
    }

    // Check tensor payload bounds & overlaps
    uint64_t max_end = res.data_offset;
    struct range_entry {
        uint64_t start;
        uint64_t end;
        std::string name;
    };
    std::vector<range_entry> ranges;
    ranges.reserve(res.tensors.size());
    for (const auto & t : res.tensors) {
        const uint64_t abs_start = res.data_offset + t.offset;
        const uint64_t abs_end   = abs_start + t.byte_size;
        if (abs_end > max_end) max_end = abs_end;
        if (t.byte_size > 0) {
            ranges.push_back({abs_start, abs_end, t.name});
        }
    }
    res.expected_min_size = max_end;

    std::sort(ranges.begin(), ranges.end(), [](const range_entry & a, const range_entry & b) {
        return a.start < b.start;
    });
    for (size_t i = 1; i < ranges.size(); ++i) {
        if (ranges[i].start < ranges[i - 1].end) {
            res.issues.push_back({
                gguf_issue_severity::ERR,
                "OVERLAPPING_TENSORS",
                "Tensor '" + ranges[i].name + "' overlaps '" + ranges[i - 1].name + "' in payload.",
                "File payload layout is corrupt; re-download or re-convert.",
                false
            });
            break;
        }
    }

    if (res.file_size < res.expected_min_size) {
        const uint64_t missing = res.expected_min_size - res.file_size;
        const double pct = res.expected_min_size > 0
            ? (100.0 * static_cast<double>(res.file_size) / static_cast<double>(res.expected_min_size))
            : 0.0;
        std::ostringstream oss;
        oss << "Truncated tensor data: file is " << format_bytes(res.file_size)
            << " (" << std::fixed << std::setprecision(1) << pct << "%), missing "
            << format_bytes(missing) << " of " << format_bytes(res.expected_min_size) << ".";
        res.issues.push_back({
            gguf_issue_severity::ERR,
            "TRUNCATED_DATA",
            oss.str(),
            "Download was interrupted. Resume or re-download with `newt pull <repo>`.",
            false
        });
    } else if (res.n_tensors > 0) {
        const uint64_t expected_aligned_end = align_up(res.expected_min_size, res.alignment);
        if (res.file_size > expected_aligned_end + 4096) {
            const uint64_t extra = res.file_size - expected_aligned_end;
            res.issues.push_back({
                gguf_issue_severity::WARNING,
                "TRAILING_BYTES",
                "File has " + format_bytes(extra) + " of unexpected trailing bytes past the end of tensor data.",
                "Run `newt repair` to strip trailing garbage safely.",
                true
            });
        }
    }

    // Check missing chat template for LLM architectures (non-diffusion, non-mmproj, non-draft)
    const std::string arch_l = to_lower(res.architecture);
    const bool is_llm_like = !arch_l.empty() && !res.is_mmproj && !res.is_draft_only() &&
                             arch_l != "clip" && arch_l != "krea2" &&
                             arch_l != "ltx2" && arch_l != "flux" && arch_l != "sd3" &&
                             arch_l != "chronos" && res.n_layers > 0;
    if (is_llm_like && !res.has_chat_template) {
        res.issues.push_back({
            gguf_issue_severity::WARNING,
            "MISSING_CHAT_TEMPLATE",
            "Missing `tokenizer.chat_template` metadata (chat formatting may fall back to raw prompt).",
            "Run `newt repair --chat-template auto` (or press `t` in TUI) to inject a clean " + res.architecture + " template.",
            true
        });
    }

    // Fallback quant label from dominant tensor type if general.file_type was absent
    if (res.quant_label.empty() && !res.tensors.empty()) {
        std::unordered_map<uint32_t, uint64_t> bytes_by_type;
        for (const auto & t : res.tensors) {
            bytes_by_type[t.type] += t.byte_size;
        }
        uint32_t dom_type = 0;
        uint64_t best_b = 0;
        for (const auto & kv : bytes_by_type) {
            if (kv.second > best_b) {
                best_b = kv.second;
                dom_type = kv.first;
            }
        }
        if (dom_type < static_cast<uint32_t>(GGML_TYPE_COUNT)) {
            res.quant_label = ggml_type_name(static_cast<ggml_type>(dom_type));
        }
    }

    // Optional NaN/Inf scan across F32/F16/BF16 tensors (bounded to first 16 MiB per tensor)
    if (scan_weights && res.file_size >= res.expected_min_size && !res.big_endian) {
        size_t nan_tensors = 0;
        std::string first_bad;
        std::vector<uint8_t> buf(256 * 1024);
        for (const auto & t : res.tensors) {
            if (t.type != GGML_TYPE_F32 && t.type != GGML_TYPE_F16 && t.type != GGML_TYPE_BF16) {
                continue;
            }
            const uint64_t to_scan = std::min<uint64_t>(t.byte_size, 16ull * 1024 * 1024);
            in.clear();
            in.seekg(static_cast<std::streamoff>(res.data_offset + t.offset), std::ios::beg);
            uint64_t scanned = 0;
            bool bad = false;
            while (scanned < to_scan && !bad) {
                const uint64_t chunk = std::min<uint64_t>(to_scan - scanned, buf.size());
                in.read(reinterpret_cast<char *>(buf.data()), static_cast<std::streamsize>(chunk));
                if (!in) break;
                if (t.type == GGML_TYPE_F32) {
                    const size_t n = static_cast<size_t>(chunk / 4);
                    for (size_t k = 0; k < n; ++k) {
                        float f = 0.0f;
                        std::memcpy(&f, buf.data() + k * 4, 4);
                        if (!std::isfinite(f)) { bad = true; break; }
                    }
                } else if (t.type == GGML_TYPE_F16) {
                    const size_t n = static_cast<size_t>(chunk / 2);
                    for (size_t k = 0; k < n; ++k) {
                        uint16_t h = 0;
                        std::memcpy(&h, buf.data() + k * 2, 2);
                        if (is_f16_nan_or_inf(h)) { bad = true; break; }
                    }
                } else if (t.type == GGML_TYPE_BF16) {
                    const size_t n = static_cast<size_t>(chunk / 2);
                    for (size_t k = 0; k < n; ++k) {
                        uint16_t h = 0;
                        std::memcpy(&h, buf.data() + k * 2, 2);
                        if (is_bf16_nan_or_inf(h)) { bad = true; break; }
                    }
                }
                scanned += chunk;
            }
            if (bad) {
                ++nan_tensors;
                if (first_bad.empty()) first_bad = t.name;
            }
        }
        if (nan_tensors > 0) {
            res.issues.push_back({
                gguf_issue_severity::ERR,
                "NAN_WEIGHTS",
                "Detected NaN/Inf values in " + std::to_string(nan_tensors) + " float tensor(s) (first: '" + first_bad + "').",
                "Weights are numerically corrupted; re-download or re-quantize from clean source.",
                false
            });
        }
    }

    return res;
}

gguf_repair_result repair_gguf(const std::string & path, const gguf_repair_options & opts) {
    gguf_repair_result result;

    const gguf_inspection info = inspect_gguf(path, false);
    if (!info.magic_ok) {
        result.error = "Cannot repair: file does not have a valid GGUF header.";
        return result;
    }
    for (const auto & iss : info.issues) {
        if (iss.severity == gguf_issue_severity::ERR && !iss.auto_repairable) {
            result.error = "Cannot auto-repair fatal issue [" + iss.code + "]: " + iss.message + " " + iss.suggestion;
            return result;
        }
    }
    if (info.file_size < info.expected_min_size) {
        result.error = "Cannot repair truncated tensor payload; re-download with `newt pull`.";
        return result;
    }

    // Re-read all raw KV entries into normalized little-endian bytes
    struct raw_kv {
        std::string key;
        uint32_t type = 0;
        std::vector<uint8_t> payload_le;
    };

    std::ifstream in(path, std::ios::binary);
    if (!in) {
        result.error = "Failed to open source GGUF: " + path;
        return result;
    }

    bin_reader r{in, info.file_size, 0, info.big_endian};
    char magic[4];
    uint32_t ver = 0;
    int64_t n_tensors = 0;
    int64_t n_kv = 0;
    if (!r.read_bytes(magic, 4) || !r.u32(ver) || !r.i64(n_tensors) || !r.i64(n_kv)) {
        result.error = "Failed to re-read GGUF header.";
        return result;
    }

    std::vector<raw_kv> kvs;
    kvs.reserve(static_cast<size_t>(n_kv));
    for (int64_t i = 0; i < n_kv; ++i) {
        raw_kv kv;
        if (!r.str(kv.key, 65536) || !r.u32(kv.type)) {
            result.error = "Failed reading KV entry #" + std::to_string(i);
            return result;
        }
        if (!read_kv_raw(r, kv.type, &kv.payload_le, nullptr, nullptr)) {
            result.error = "Failed reading KV payload for '" + kv.key + "'";
            return result;
        }
        kvs.push_back(std::move(kv));
    }

    auto set_str_kv = [&](const std::string & k, const std::string & val) {
        std::vector<uint8_t> buf;
        uint64_t len = static_cast<uint64_t>(val.size());
        buf.resize(8 + val.size());
        std::memcpy(buf.data(), &len, 8);
        if (!val.empty()) std::memcpy(buf.data() + 8, val.data(), val.size());
        bool updated = false;
        for (auto & kv : kvs) {
            if (kv.key == k) {
                kv.type = GGUF_TYPE_STRING;
                kv.payload_le = buf;
                updated = true;
            }
        }
        if (!updated) {
            kvs.push_back({k, GGUF_TYPE_STRING, std::move(buf)});
        }
    };

    auto set_u32_kv = [&](const std::string & k, uint32_t val) {
        std::vector<uint8_t> buf(4);
        std::memcpy(buf.data(), &val, 4);
        bool updated = false;
        for (auto & kv : kvs) {
            if (kv.key == k) {
                kv.type = GGUF_TYPE_UINT32;
                kv.payload_le = buf;
                updated = true;
            }
        }
        if (!updated) {
            kvs.push_back({k, GGUF_TYPE_UINT32, std::move(buf)});
        }
    };

    // 1. Deduplicate KV keys (keep last occurrence, matching gguf spec precedence)
    if (opts.fix_duplicates) {
        std::unordered_map<std::string, size_t> last_idx;
        for (size_t i = 0; i < kvs.size(); ++i) last_idx[kvs[i].key] = i;
        if (last_idx.size() < kvs.size()) {
            const size_t removed = kvs.size() - last_idx.size();
            std::vector<raw_kv> dedup;
            dedup.reserve(last_idx.size());
            for (size_t i = 0; i < kvs.size(); ++i) {
                if (last_idx[kvs[i].key] == i) dedup.push_back(std::move(kvs[i]));
            }
            kvs = std::move(dedup);
            result.actions.push_back("Deduplicated " + std::to_string(removed) + " duplicate KV key(s)");
            result.modified = true;
        }
    }

    // 2. Remove requested keys
    for (const auto & rk : opts.remove_keys) {
        auto before = kvs.size();
        kvs.erase(std::remove_if(kvs.begin(), kvs.end(), [&](const raw_kv & kv) { return kv.key == rk; }), kvs.end());
        if (kvs.size() != before) {
            result.actions.push_back("Removed KV key '" + rk + "'");
            result.modified = true;
        }
    }

    // 3. Fix missing general.architecture
    if (opts.fix_architecture && !info.architecture.empty()) {
        bool has_arch = false;
        for (const auto & kv : kvs) {
            if (kv.key == "general.architecture") { has_arch = true; break; }
        }
        if (!has_arch) {
            set_str_kv("general.architecture", info.architecture);
            result.actions.push_back("Restored missing `general.architecture` = '" + info.architecture + "'");
            result.modified = true;
        }
    }

    // 4. Fix invalid alignment
    uint64_t target_alignment = info.alignment;
    for (const auto & iss : info.issues) {
        if (iss.code == "BAD_ALIGNMENT" && opts.fix_alignment) {
            target_alignment = GGUF_DEFAULT_ALIGNMENT;
            set_u32_kv(GGUF_KEY_GENERAL_ALIGNMENT, GGUF_DEFAULT_ALIGNMENT);
            result.actions.push_back("Reset invalid `general.alignment` to 32");
            result.modified = true;
        }
        if (iss.code == "MISALIGNED_TENSORS" && opts.fix_alignment) {
            result.actions.push_back("Re-aligned tensor offsets to " + std::to_string(target_alignment) + "-byte boundary");
            result.modified = true;
        }
        if (iss.code == "TRAILING_BYTES" && opts.strip_trailing) {
            result.actions.push_back("Stripped trailing bytes past end of tensor payload");
            result.modified = true;
        }
        if (iss.code == "BIG_ENDIAN") {
            for (const auto & t : info.tensors) {
                const auto gt = static_cast<ggml_type>(t.type);
                const bool scalar_type =
                    gt == GGML_TYPE_F32 || gt == GGML_TYPE_F16 || gt == GGML_TYPE_BF16 ||
                    gt == GGML_TYPE_F64 || gt == GGML_TYPE_I8  || gt == GGML_TYPE_I16  ||
                    gt == GGML_TYPE_I32 || gt == GGML_TYPE_I64;
                if (!scalar_type) {
                    result.error = "Cannot safely convert big-endian GGUF containing quantized tensor '" + t.name +
                                   "' (block-internal scales require type-specific byte swapping).";
                    return result;
                }
            }
            result.actions.push_back("Converted GGUF header/metadata from big-endian to little-endian");
            result.modified = true;
        }
    }
    if (!is_power_of_two(target_alignment)) {
        target_alignment = GGUF_DEFAULT_ALIGNMENT;
    }

    // 5. Inject chat template if requested (or if auto-repairing a missing chat template)
    if (opts.inject_chat_template || !opts.chat_template_spec.empty()) {
        std::string tmpl;
        const std::string spec = opts.chat_template_spec.empty() ? "auto" : opts.chat_template_spec;
        std::error_code ec;
        if (spec != "auto" && fs::exists(spec, ec) && fs::is_regular_file(spec, ec)) {
            std::ifstream tf(spec);
            std::ostringstream ss;
            ss << tf.rdbuf();
            tmpl = ss.str();
        } else if (spec == "auto") {
            tmpl = builtin_chat_template(info.architecture);
        } else {
            tmpl = builtin_chat_template(spec);
        }
        if (!tmpl.empty()) {
            set_str_kv("tokenizer.chat_template", tmpl);
            result.actions.push_back("Set `tokenizer.chat_template` (" + spec + ")");
            result.modified = true;
        }
    }

    // 6. Custom string KV overrides
    for (const auto & kv : opts.set_kv_str) {
        set_str_kv(kv.first, kv.second);
        result.actions.push_back("Set `" + kv.first + "` = '" + kv.second + "'");
        result.modified = true;
    }

    if (!result.modified) {
        result.ok = true;
        result.output_path = opts.output_path.empty() ? path : opts.output_path;
        result.actions.push_back("No repair needed — GGUF is already clean.");
        return result;
    }

    if (opts.dry_run) {
        result.ok = true;
        result.output_path = opts.output_path.empty() ? path : opts.output_path;
        return result;
    }

    // Compute clean aligned tensor offsets in output
    std::vector<uint64_t> new_offsets(info.tensors.size(), 0);
    uint64_t cur_off = 0;
    for (size_t i = 0; i < info.tensors.size(); ++i) {
        cur_off = align_up(cur_off, target_alignment);
        new_offsets[i] = cur_off;
        cur_off += info.tensors[i].byte_size;
    }

    const std::string final_out = opts.output_path.empty() ? path : opts.output_path;
    const std::string tmp_out = final_out + ".newt-repair.tmp";

    {
        std::ofstream out(tmp_out, std::ios::binary | std::ios::trunc);
        if (!out) {
            result.error = "Failed to open temporary output file: " + tmp_out;
            return result;
        }
        bin_writer w{out, 0};

        // Write little-endian GGUF header (preserving v2/v3 version)
        if (!w.write_bytes("GGUF", 4) ||
            !w.u32(info.version >= 2 ? info.version : 3u) ||
            !w.i64(static_cast<int64_t>(info.tensors.size())) ||
            !w.i64(static_cast<int64_t>(kvs.size()))) {
            result.error = "Failed writing GGUF header.";
            return result;
        }

        // Write KV table
        for (const auto & kv : kvs) {
            if (!w.str(kv.key) || !w.u32(kv.type) ||
                !w.write_bytes(kv.payload_le.data(), kv.payload_le.size())) {
                result.error = "Failed writing KV entry '" + kv.key + "'.";
                return result;
            }
        }

        // Write tensor info table with clean aligned offsets
        for (size_t i = 0; i < info.tensors.size(); ++i) {
            const auto & t = info.tensors[i];
            if (!w.str(t.name) || !w.u32(static_cast<uint32_t>(t.dims.size()))) {
                result.error = "Failed writing tensor descriptor '" + t.name + "'.";
                return result;
            }
            for (int64_t d : t.dims) {
                if (!w.i64(d)) {
                    result.error = "Failed writing tensor dim for '" + t.name + "'.";
                    return result;
                }
            }
            if (!w.u32(t.type) || !w.u64(new_offsets[i])) {
                result.error = "Failed writing tensor offset for '" + t.name + "'.";
                return result;
            }
        }

        // Pad to data_offset
        const uint64_t new_data_offset = align_up(w.pos, target_alignment);
        if (!w.write_zeros(new_data_offset - w.pos)) {
            result.error = "Failed writing header alignment padding.";
            return result;
        }

        // Stream tensor payloads in 4 MiB chunks (low memory even for 100+ GB GGUFs)
        std::vector<char> chunk_buf(4 * 1024 * 1024);
        for (size_t i = 0; i < info.tensors.size(); ++i) {
            const auto & t = info.tensors[i];
            const uint64_t target_pos = new_data_offset + new_offsets[i];
            if (target_pos > w.pos) {
                if (!w.write_zeros(target_pos - w.pos)) {
                    result.error = "Failed writing tensor alignment padding.";
                    return result;
                }
            }
            in.clear();
            in.seekg(static_cast<std::streamoff>(info.data_offset + t.offset), std::ios::beg);
            uint64_t remaining = t.byte_size;
            while (remaining > 0) {
                const uint64_t n = std::min<uint64_t>(remaining, chunk_buf.size());
                in.read(chunk_buf.data(), static_cast<std::streamsize>(n));
                if (!in || static_cast<uint64_t>(in.gcount()) != n) {
                    result.error = "Unexpected EOF while streaming tensor '" + t.name + "'.";
                    return result;
                }
                if (info.big_endian) {
                    const auto gt = static_cast<ggml_type>(t.type);
                    const size_t elem_sz = (gt == GGML_TYPE_F32 || gt == GGML_TYPE_I32) ? 4
                                         : (gt == GGML_TYPE_F16 || gt == GGML_TYPE_BF16 || gt == GGML_TYPE_I16) ? 2
                                         : (gt == GGML_TYPE_F64 || gt == GGML_TYPE_I64) ? 8 : 1;
                    if (elem_sz > 1) {
                        for (uint64_t k = 0; k + elem_sz <= n; k += elem_sz) {
                            std::reverse(chunk_buf.data() + k, chunk_buf.data() + k + elem_sz);
                        }
                    }
                }
                if (!w.write_bytes(chunk_buf.data(), n)) {
                    result.error = "Disk write failed while streaming tensor '" + t.name + "'.";
                    return result;
                }
                remaining -= n;
            }
        }
        out.flush();
        if (!out) {
            result.error = "Failed flushing repaired GGUF to disk.";
            return result;
        }
    }

    in.close();

    // Verify the written file parses cleanly before swapping into place
    const gguf_inspection verify = inspect_gguf(tmp_out, false);
    if (!verify.valid()) {
        std::error_code rm_ec;
        fs::remove(tmp_out, rm_ec);
        result.error = "Post-repair verification failed; original file untouched.";
        return result;
    }

    auto atomic_replace = [](const std::string & src, const std::string & dst, std::string & err_msg) -> bool {
#if defined(_WIN32)
        const std::wstring w_src = fs::path(src).wstring();
        const std::wstring w_dst = fs::path(dst).wstring();
        if (!MoveFileExW(w_src.c_str(), w_dst.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            err_msg = "MoveFileExW failed (error " + std::to_string(GetLastError()) + ")";
            return false;
        }
        return true;
#else
        std::error_code rec;
        fs::rename(src, dst, rec);
        if (rec) {
            err_msg = rec.message();
            return false;
        }
        return true;
#endif
    };

    std::error_code ec;
    if (opts.output_path.empty()) {
        if (opts.create_backup) {
            std::string bak = path + ".bak";
            std::string bak_err;
            if (!atomic_replace(path, bak, bak_err)) {
                fs::remove(tmp_out, ec);
                result.error = "Failed to move original to backup '" + bak + "': " + bak_err;
                return result;
            }
            result.backup_path = bak;
        }
        std::string rep_err;
        if (!atomic_replace(tmp_out, path, rep_err)) {
            std::error_code rm_ec;
            fs::remove(tmp_out, rm_ec);
            result.error = "Failed to move repaired file into place: " + rep_err;
            if (!result.backup_path.empty()) {
                std::string restore_err;
                if (atomic_replace(result.backup_path, path, restore_err)) {
                    result.backup_path.clear();
                } else {
                    result.error += "; failed to restore original from backup '" + result.backup_path +
                                    "': " + restore_err;
                }
            }
            return result;
        }
    } else {
        std::string rep_err;
        if (!atomic_replace(tmp_out, final_out, rep_err)) {
            std::error_code rm_ec;
            fs::remove(tmp_out, rm_ec);
            result.error = "Failed to finalize output file '" + final_out + "': " + rep_err;
            return result;
        }
    }

    result.ok = true;
    result.output_path = final_out;
    return result;
}

} // namespace newt
