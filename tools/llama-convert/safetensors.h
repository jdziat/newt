#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

// SafeTensors file format reader.
// Format: [8-byte header_size (LE uint64)] [JSON header] [raw tensor data]

enum st_dtype {
    ST_DTYPE_F64,
    ST_DTYPE_F32,
    ST_DTYPE_F16,
    ST_DTYPE_BF16,
    ST_DTYPE_I64,
    ST_DTYPE_I32,
    ST_DTYPE_I16,
    ST_DTYPE_I8,
    ST_DTYPE_U8,
    ST_DTYPE_BOOL,
};

struct st_tensor_info {
    std::string          name;
    st_dtype             dtype;
    std::vector<int64_t> shape;
    size_t               data_offset_begin; // relative to shard data section start
    size_t               data_offset_end;
    int                  shard_index;       // which shard file
};

class SafeTensorsReader {
public:
    // Load from a single file, a directory, or an index.json path.
    // Handles sharded models automatically.
    explicit SafeTensorsReader(const std::string & path);
    ~SafeTensorsReader();

    bool ok() const { return error_.empty() && !tensors_.empty(); }
    bool has_error() const { return !error_.empty(); }
    const std::string & error() const { return error_; }

    const std::vector<std::string> & tensor_names() const { return tensor_names_; }
    size_t n_tensors() const { return tensor_names_.size(); }

    // Get metadata for a tensor (nullptr if not found).
    const st_tensor_info * get_info(const std::string & name) const;

    // Read raw tensor bytes into dst. Returns bytes read, or 0 on error.
    // Does NOT convert types — returns raw bytes as stored in the file.
    size_t read_tensor_raw(const std::string & name, void * dst, size_t dst_size) const;

    // Compute the byte size of a tensor from its shape and dtype.
    size_t tensor_byte_size(const st_tensor_info & info) const;

    // Number of elements in a tensor.
    static int64_t tensor_n_elements(const st_tensor_info & info);

    // Bytes per element for a dtype.
    static size_t dtype_size(st_dtype dtype);

    // Parse dtype string from JSON header.
    static st_dtype parse_dtype(const std::string & s);

private:
    std::string error_;
    std::vector<std::string> shard_paths_;
    std::vector<std::string> tensor_names_;
    std::map<std::string, st_tensor_info> tensors_;

    // Per-shard: offset where data section begins (8 + header_size).
    std::vector<size_t> shard_data_offsets_;

    void load_path(const std::string & path);
    void load_single_shard(const std::string & path, int shard_idx);
    void load_index_file(const std::string & index_path);
    void detect_shards(const std::string & dir, const std::string & stem);
};
