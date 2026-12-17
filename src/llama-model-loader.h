#pragma once

#include "llama.h"

#include "llama-impl.h"
#include "llama-arch.h"
#include "llama-mmap.h"
#include "llama-tp-shard.h"

#include "ggml-cpp.h"

#include <cstddef>
#include <functional>
#include <map>
#include <stdexcept>
#include <unordered_map>

using llama_buf_map = std::unordered_map<uint32_t, ggml_backend_buffer_t>;

enum llama_fver {
    GGUF_FILE_VERSION_V1 = 1,
    GGUF_FILE_VERSION_V2 = 2,
    GGUF_FILE_VERSION_V3 = 3,
};

const char * llama_file_version_name(llama_fver version);

struct llama_model_loader {
    // Holds information on a model weight
    struct llama_tensor_weight {
        uint16_t  idx; // source file index
        size_t   offs; // tensor data offset in the original file

        ggml_tensor * tensor;

        // file == nullptr: metadata-only (tensor-parallel worker), no bounds check against a file
        llama_tensor_weight(const llama_file * file, uint16_t idx, const struct gguf_context * gguf_ctx, ggml_tensor * tensor) : idx(idx), tensor(tensor) {
            const int tensor_idx = gguf_find_tensor(gguf_ctx,  ggml_get_name(tensor));
            if (tensor_idx < 0) {
                throw std::runtime_error(format("tensor '%s' not found in the model", ggml_get_name(tensor)));
            }

            offs = gguf_get_data_offset(gguf_ctx) + gguf_get_tensor_offset(gguf_ctx, tensor_idx);
            if (offs + ggml_nbytes(tensor) < offs || (file && offs + ggml_nbytes(tensor) > file->size())) {
                throw std::runtime_error(format("tensor '%s' data is not within the file bounds, model is corrupted or incomplete", ggml_get_name(tensor)));
            }
        }
    };

    // custom comparator to sort weights more nicely by layer
    struct weight_name_comparer {
        bool operator()(const std::string & a, const std::string & b) const {
            int a_layer = -1;
            int b_layer = -1;
            sscanf(a.c_str(), "blk.%d.", &a_layer);
            sscanf(b.c_str(), "blk.%d.", &b_layer);
            if (a_layer != b_layer) {
                return a_layer < b_layer;
            }
            return a < b;
        }
    };

    static const int TENSOR_NOT_REQUIRED = 1 << 0;
    static const int TENSOR_DUPLICATED   = 1 << 1;
    static const int TENSOR_SKIP         = 1 << 2;

    int n_kv      = 0;
    int n_tensors = 0;
    int n_created = 0;

    uint64_t n_elements = 0;
    size_t   n_bytes    = 0;

    bool use_mmap = false;      // resolved: whether mmap is actually used for this load
    int8_t mmap_mode = LLAMA_MMAP_OFF; // requested llama_mmap_mode (AUTO/OFF/ON); load_tensors resolves AUTO
    bool use_direct_io = false;
    bool check_tensors;
    bool no_alloc;

    llama_files files;
    llama_ftype ftype;
    llama_fver  fver;

    llama_mmaps mappings;

    std::map<std::string, llama_tensor_weight, weight_name_comparer> weights_map;
    std::unordered_map<std::string, llama_model_kv_override> kv_overrides;
    const llama_model_tensor_buft_override * tensor_buft_overrides;

    gguf_context_ptr meta;
    std::vector<ggml_context_ptr> contexts;

    std::string arch_name;
    LLM_KV      llm_kv    = LLM_KV(LLM_ARCH_UNKNOWN);

    // Tensor parallelism (null = single process, byte-identical to the unsharded loader). Set BEFORE the
    // first create_tensor. With TP on, create_tensor still validates against the FULL shape but creates the
    // rank's SHARD; load_all_data/load_data_for read only the shard through the read path (never mmap
    // direct-map); with tp->comm and tp->stream_to_workers (rank 0) every other rank's shard is streamed to
    // that rank as it is read. Callers must also keep use_mmap off (load_tensors does).
    tp_shard_context * tp = nullptr;
    struct tp_entry {
        std::string plan_name; // name the shard was planned under (a duplicated token_embd plans as output.weight)
        tp_shard    shard;
        std::function<tp_shard(int)> plan_for_rank; // optional custom per-rank shard planner (QTIP/FLUTE/Tier-2 sub-tensors)
    };
    std::unordered_map<const ggml_tensor *, tp_entry> tp_tensors; // created tensor -> its shard
    bool tp_active() const { return tp && tp->enabled; }
    // Sends the end-of-stream marker to every worker (no-op unless streaming). False on a comm failure.
    bool tp_stream_done();
    // Worker (tp->recv_from_hub): receives every tensor rank 0 streams, by name, straight into this rank's tensors; validates the
    // name and the byte count against the shard plan, requires the end marker and that nothing is missing. Throws with a message
    // naming tensor and rank. Call once, after all load_all_data calls (the creation order of the contexts differs per rank).
    void tp_recv_all();

    size_t size_done = 0;
    size_t size_data = 0;
    std::vector<std::pair<size_t, size_t>> mmaps_used;

    llama_model_loader(
        const std::string & fname,
        std::vector<std::string> & splits, // optional, only need if the split does not follow naming scheme
        int8_t mmap_mode,                  // llama_mmap_mode: AUTO/OFF/ON (legacy bool false/true == OFF/ON)
        bool use_direct_io,
        bool check_tensors,
        bool no_alloc,
        const llama_model_kv_override * param_overrides_p,
        const llama_model_tensor_buft_override * param_tensor_buft_overrides_p,
        // Tensor-parallel worker (R7): the GGUF header [0, data_offset) held in memory replaces the file. No file is opened
        // (files holds one null entry so tensor indices keep their meaning), the tensors are filled from rank 0 over the tp comm.
        const void * meta_blob = nullptr,
        size_t       meta_size = 0);

    template<typename T>
    typename std::enable_if<std::is_integral<T>::value, bool>::type
    get_arr_n(const std::string & key, T & result, bool required = true);

    template<typename T>
    typename std::enable_if<std::is_integral<T>::value, bool>::type
    get_arr_n(enum llm_kv kid, T & result, bool required = true);

    template<typename T>
    bool get_arr(const std::string & key, std::vector<T> & result, bool required = true);

    template<typename T, size_t N_MAX>
    bool get_arr(const std::string & key, std::array<T, N_MAX> & result, bool required = true);

    template<typename T>
    bool get_arr(enum llm_kv kid, T & result, bool required = true);

    template<typename T>
    bool get_key(const std::string & key, T & result, bool required = true);

    template<typename T>
    bool get_key(enum llm_kv kid, T & result, bool required = true);

    template<typename T, size_t N_MAX>
    bool get_key_or_arr(const std::string & key, std::array<T, N_MAX> & result, uint32_t n, bool required = true);

    template<typename T>
    bool get_key_or_arr(enum llm_kv kid, T & result, uint32_t n, bool required = true);

    bool get_key_or_arr(enum llm_kv kid, uint32_t & result, bool required = true);

    std::string get_arch_name() const;

    enum llm_arch get_arch() const;

    const llama_tensor_weight * get_weight(const char * name) const;

    const llama_tensor_weight & require_weight(const char * name) const;

    struct ggml_tensor * get_tensor_meta(const char * name) const;

    struct ggml_tensor * require_tensor_meta(const std::string & name) const;

    const struct ggml_tensor * check_tensor_dims(const std::string & name, const std::vector<int64_t> & ne, bool required) const;

    struct ggml_tensor * create_tensor(struct ggml_context * ctx, const std::string & name, const std::initializer_list<int64_t> & ne, int flags = 0);
    struct ggml_tensor * create_tensor_with_plan(struct ggml_context * ctx, const std::string & name, const std::initializer_list<int64_t> & ne, int flags,
                                                 std::function<tp_shard(int)> plan_for_rank);

    // a row slice [row0, row0 + n_rows) of a fused weight already created with create_tensor (not a file tensor, so not counted)
    struct ggml_tensor * create_row_view(struct ggml_context * ctx, struct ggml_tensor * fused, const std::string & name, int64_t row0, int64_t n_rows);
    struct ggml_tensor * create_tensor_as_view(struct ggml_context * ctx, struct ggml_tensor * base, const std::string & name, const std::initializer_list<int64_t> & ne, size_t offset, bool required = true);

    void done_getting_tensors() const;

    void init_mappings(bool prefetch = true, llama_mlocks * mlock_mmaps = nullptr);

    void get_mapping_range(size_t * first, size_t * last, void ** addr, int idx, ggml_context * ctx) const;

    // for backwards compatibility, does not support ggml-backend
    void load_data_for(struct ggml_tensor * cur) const;

    // Returns false if cancelled by progress_callback
    bool load_all_data(
            struct ggml_context * ctx,
            llama_buf_map & bufs,
            llama_mlocks * lmlocks,
            llama_progress_callback progress_callback,
            void * progress_callback_user_data);

    std::string ftype_name() const;

    void print_info() const;

private:
    const tp_entry * tp_entry_of(const ggml_tensor * cur) const;
    void load_tp_shard(ggml_tensor * cur, const llama_tensor_weight & w, const tp_shard & sh, std::vector<uint8_t> & scratch) const;
    void tp_stream_one(const ggml_tensor * cur, const llama_tensor_weight & w) const;
};
