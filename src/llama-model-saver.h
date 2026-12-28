#pragma once

#include "gguf.h"
#include "llama.h"
#include "llama-arch.h"

#include <functional>
#include <string>
#include <vector>

struct llama_model_saver {
    struct gguf_context * gguf_ctx = nullptr;
    const struct llama_model * model;
    const struct LLM_KV llm_kv;

    llama_model_saver(const struct llama_model * model);
    ~llama_model_saver();

    void add_kv(enum llm_kv key, uint32_t     value);
    void add_kv(enum llm_kv key, int32_t      value);
    void add_kv(enum llm_kv key, uint64_t     value);
    void add_kv(enum llm_kv key, float        value);
    void add_kv(enum llm_kv key, bool         value);
    void add_kv(enum llm_kv key, const char * value);

    [[noreturn]]
    void add_kv(enum llm_kv key, char value); // needed to make the template below compile

    template <typename Container>
    void add_kv(enum llm_kv key, const Container & value, bool per_layer = false, bool include_nextn = true);

    void add_kv(enum llm_kv key, const std::vector<std::string> & value);

    void add_tensor(const struct ggml_tensor * tensor);

    void add_kv_from_model();

    // n_ep_experts > 0: an expert-parallel rank holds a SHARD of every routed-expert stack; the file gets the full stack (ne[2] = n_ep_experts), the data comes from `read` (save_streamed)
    void add_tensors_from_model(int64_t n_ep_experts = 0);

    void save(const std::string & path_model);

    // Like save, but the tensor data is not read from the tensors: `read(tensor, dst, nbytes)` fills one tensor's bytes at a time into a buffer of the size of the largest tensor,
    // so a model whose weights are not resident (ZeRO-3 shards, gathered one tensor at a time) is written without a full copy. False when `read` or a write fails.
    bool save_streamed(const std::string & path_model, const std::function<bool(const struct ggml_tensor *, void *, size_t)> & read, std::string * why);

    // Optional, set before save_streamed: a tensor for which `rangeable(t)` is true and that is larger than `chunk_bytes` is read and written `chunk_bytes` at a time with
    // `read_range(t, offset, dst, n)` instead of through `read` into one buffer of its own size (the 41 GB PLE table of Qwen4 would otherwise need a 41 GB buffer on rank 0).
    // `read_range` must not be a collective (only the writing rank calls it). `peak_buffer_bytes` reports the buffer the last save_streamed used.
    std::function<bool(const struct ggml_tensor *)>                                    rangeable;
    std::function<bool(const struct ggml_tensor *, size_t, void *, size_t)>            read_range;
    size_t chunk_bytes       = 0;
    size_t peak_buffer_bytes = 0;
    size_t peak_ranged_buffer_bytes = 0;   // the largest buffer demanded by a rangeable tensor (chunk_bytes when chunked, its own size when not)

    struct ggml_context * shadow_ctx = nullptr;      // the full-size stand-ins of the expert shards (EP export)
    std::vector<const struct ggml_tensor *> added;   // the tensors in the order of the file
};
