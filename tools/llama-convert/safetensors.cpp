#include "safetensors.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>

#include "nlohmann/json.hpp"

namespace fs = std::filesystem;

// ---- dtype helpers ----

size_t SafeTensorsReader::dtype_size(st_dtype dtype) {
    switch (dtype) {
        case ST_DTYPE_F64:  return 8;
        case ST_DTYPE_F32:  return 4;
        case ST_DTYPE_F16:  return 2;
        case ST_DTYPE_BF16: return 2;
        case ST_DTYPE_I64:  return 8;
        case ST_DTYPE_I32:  return 4;
        case ST_DTYPE_I16:  return 2;
        case ST_DTYPE_I8:   return 1;
        case ST_DTYPE_U8:   return 1;
        case ST_DTYPE_BOOL: return 1;
    }
    return 0;
}

st_dtype SafeTensorsReader::parse_dtype(const std::string & s) {
    if (s == "F64")  return ST_DTYPE_F64;
    if (s == "F32")  return ST_DTYPE_F32;
    if (s == "F16")  return ST_DTYPE_F16;
    if (s == "BF16") return ST_DTYPE_BF16;
    if (s == "I64")  return ST_DTYPE_I64;
    if (s == "I32")  return ST_DTYPE_I32;
    if (s == "I16")  return ST_DTYPE_I16;
    if (s == "I8")   return ST_DTYPE_I8;
    if (s == "U8")   return ST_DTYPE_U8;
    if (s == "BOOL") return ST_DTYPE_BOOL;
    return ST_DTYPE_F32; // fallback
}

int64_t SafeTensorsReader::tensor_n_elements(const st_tensor_info & info) {
    int64_t n = 1;
    for (auto d : info.shape) {
        n *= d;
    }
    return n;
}

size_t SafeTensorsReader::tensor_byte_size(const st_tensor_info & info) const {
    return (size_t)tensor_n_elements(info) * dtype_size(info.dtype);
}

// ---- construction ----

SafeTensorsReader::SafeTensorsReader(const std::string & path) {
    load_path(path);
}

SafeTensorsReader::~SafeTensorsReader() = default;

void SafeTensorsReader::load_path(const std::string & path) {
    fs::path p(path);

    if (fs::is_directory(p)) {
        // Check for index file first
        fs::path idx = p / "model.safetensors.index.json";
        if (!fs::exists(idx)) {
            idx = p / "diffusion_pytorch_model.safetensors.index.json";
        }
        if (fs::exists(idx)) {
            load_index_file(idx.string());
            return;
        }

        // Try to find numbered shards
        detect_shards(p.string(), "");
        if (!shard_paths_.empty()) {
            return;
        }

        // Fall back to first .safetensors file
        std::vector<std::string> files;
        for (auto & e : fs::directory_iterator(p)) {
            if (e.path().extension() == ".safetensors") {
                files.push_back(e.path().string());
            }
        }
        std::sort(files.begin(), files.end());
        if (files.empty()) {
            error_ = "No .safetensors files found in directory: " + path;
            return;
        }
        load_single_shard(files[0], 0);
        return;
    }

    // Check if this is an index file
    if (p.extension() == ".json" || p.string().find(".index.json") != std::string::npos) {
        load_index_file(path);
        return;
    }

    // Single file — but check for shards in same directory
    fs::path idx_path = p.parent_path() / (p.stem().string() + ".safetensors.index.json");
    if (fs::exists(idx_path)) {
        load_index_file(idx_path.string());
        return;
    }

    // Check for numbered shards
    detect_shards(p.parent_path().string(), p.stem().string());
    if (!shard_paths_.empty()) {
        return;
    }

    // Simple single file
    load_single_shard(path, 0);
}

void SafeTensorsReader::load_single_shard(const std::string & path, int shard_idx) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) {
        error_ = "Failed to open: " + path;
        return;
    }

    // Read 8-byte header size
    uint64_t header_size = 0;
    if (fread(&header_size, sizeof(header_size), 1, f) != 1) {
        error_ = "Failed to read header size: " + path;
        fclose(f);
        return;
    }

    // Sanity check (max 100MB header)
    if (header_size > 100 * 1024 * 1024) {
        error_ = "Header too large: " + std::to_string(header_size);
        fclose(f);
        return;
    }

    // Read JSON header
    std::string header_json(header_size, '\0');
    if (fread(&header_json[0], 1, header_size, f) != header_size) {
        error_ = "Failed to read JSON header: " + path;
        fclose(f);
        return;
    }
    fclose(f);

    size_t data_start = 8 + header_size;

    // Ensure shard arrays are sized
    while ((int)shard_paths_.size() <= shard_idx) {
        shard_paths_.push_back("");
        shard_data_offsets_.push_back(0);
    }
    shard_paths_[shard_idx] = path;
    shard_data_offsets_[shard_idx] = data_start;

    // Parse JSON
    nlohmann::json header;
    try {
        header = nlohmann::json::parse(header_json);
    } catch (const nlohmann::json::exception & e) {
        error_ = std::string("JSON parse error: ") + e.what();
        return;
    }

    for (auto & [key, val] : header.items()) {
        if (key == "__metadata__") {
            continue;
        }

        st_tensor_info info;
        info.name = key;
        info.dtype = parse_dtype(val.value("dtype", "F32"));
        info.shard_index = shard_idx;

        auto & offsets = val["data_offsets"];
        info.data_offset_begin = offsets[0].get<size_t>();
        info.data_offset_end   = offsets[1].get<size_t>();

        for (auto & dim : val["shape"]) {
            info.shape.push_back(dim.get<int64_t>());
        }

        tensor_names_.push_back(key);
        tensors_[key] = std::move(info);
    }
}

void SafeTensorsReader::load_index_file(const std::string & index_path) {
    FILE * f = fopen(index_path.c_str(), "rb");
    if (!f) {
        error_ = "Failed to open index: " + index_path;
        return;
    }

    fseek(f, 0, SEEK_END);
    size_t sz = ftell(f);
    rewind(f);
    std::string contents(sz, '\0');
    if (fread(&contents[0], 1, sz, f) != sz) {
        error_ = "Failed to read index: " + index_path;
        fclose(f);
        return;
    }
    fclose(f);

    nlohmann::json index;
    try {
        index = nlohmann::json::parse(contents);
    } catch (const nlohmann::json::exception & e) {
        error_ = std::string("Index JSON error: ") + e.what();
        return;
    }

    if (!index.contains("weight_map")) {
        error_ = "Index missing weight_map";
        return;
    }

    // Collect unique shard files
    std::map<std::string, int> shard_map; // filename -> shard_idx
    fs::path base_dir = fs::path(index_path).parent_path();

    for (auto & [tensor_name, shard_file] : index["weight_map"].items()) {
        std::string sfile = shard_file.get<std::string>();
        if (shard_map.find(sfile) == shard_map.end()) {
            int idx = (int)shard_map.size();
            shard_map[sfile] = idx;
        }
    }

    // Load each shard
    for (auto & [sfile, idx] : shard_map) {
        fs::path shard_path = base_dir / sfile;
        if (!fs::exists(shard_path)) {
            error_ = "Shard not found: " + shard_path.string();
            return;
        }
        load_single_shard(shard_path.string(), idx);
    }
}

void SafeTensorsReader::detect_shards(const std::string & dir, const std::string & /*stem*/) {
    // Look for patterns like "*-00001-of-*.safetensors"
    std::vector<std::string> shards;
    for (auto & e : fs::directory_iterator(dir)) {
        std::string name = e.path().filename().string();
        if (e.path().extension() == ".safetensors" &&
            name.find("-of-") != std::string::npos) {
            shards.push_back(e.path().string());
        }
    }

    if (shards.size() <= 1) {
        return; // Not sharded
    }

    std::sort(shards.begin(), shards.end());
    for (int i = 0; i < (int)shards.size(); i++) {
        load_single_shard(shards[i], i);
    }
}

// ---- tensor access ----

const st_tensor_info * SafeTensorsReader::get_info(const std::string & name) const {
    auto it = tensors_.find(name);
    return (it != tensors_.end()) ? &it->second : nullptr;
}

size_t SafeTensorsReader::read_tensor_raw(const std::string & name, void * dst, size_t dst_size) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        return 0;
    }

    const auto & info = it->second;
    size_t byte_size = info.data_offset_end - info.data_offset_begin;
    if (byte_size > dst_size) {
        return 0;
    }

    int shard = info.shard_index;
    if (shard < 0 || shard >= (int)shard_paths_.size()) {
        return 0;
    }

    FILE * f = fopen(shard_paths_[shard].c_str(), "rb");
    if (!f) {
        return 0;
    }

    size_t abs_offset = shard_data_offsets_[shard] + info.data_offset_begin;
    fseek(f, (long)abs_offset, SEEK_SET);
    size_t read = fread(dst, 1, byte_size, f);
    fclose(f);

    return read;
}
