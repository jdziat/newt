#include "llama-adapter.h"

#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-tp-ops.h"
#include "llama-tp.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <atomic>
#include <cstring>
#include <memory>
#include <cassert>
#include <cerrno>
#include <random>
#include <sstream>
#include <stdexcept>

// vec

ggml_tensor * llama_adapter_cvec::tensor_for(int il) const {
    if (il < 0 || il < layer_start || il > layer_end || (size_t) il >= tensors.size()) {
        return nullptr;
    }

    return tensors[il];
}

ggml_tensor * llama_adapter_cvec::apply_to(ggml_context * ctx, ggml_tensor * cur, int  il) const {
    ggml_tensor * layer_dir = tensor_for(il);
    if (layer_dir != nullptr) {
        cur = ggml_add(ctx, cur, layer_dir);
    }

    return cur;
}

bool llama_adapter_cvec::init(const llama_model & model) {
    const auto & hparams = model.hparams;

    GGML_ASSERT(tensors.empty());
    GGML_ASSERT(ctxs.empty());
    GGML_ASSERT(bufs.empty());

    // create a context for each buffer type
    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ hparams.n_layer()*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map[buft] = ctx;
            ctxs.emplace_back(ctx);

            return ctx;
        }

        return it->second;
    };

    // make tensors
    tensors.reserve(hparams.n_layer());
    tensors.push_back(nullptr); // there's never a tensor for layer 0
    for (size_t il = 1; il < hparams.n_layer(); il++) {
        ggml_backend_buffer_type_t buft = model.select_buft(il);
        ggml_context * ctx = ctx_for_buft(buft);
        if (!ctx) {
            LLAMA_LOG_ERROR("%s: failed to allocate context for control vector\n", __func__);
            return false;
        }
        ggml_tensor * tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hparams.n_embd);
        tensors.push_back(tensor);
    }

    // allocate tensors / buffers and zero
    bufs.reserve(ctx_map.size());
    for (auto it : ctx_map) {
        ggml_backend_buffer_type_t buft = it.first;
        ggml_context * ctx = it.second;
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!buf) {
            LLAMA_LOG_ERROR("%s: failed to allocate buffer for control vector\n", __func__);
            return false;
        }
        ggml_backend_buffer_clear(buf, 0);
        bufs.emplace_back(buf);
    }

    return true;
}

bool llama_adapter_cvec::apply(
        const llama_model & model,
        const float * data,
        size_t len,
        int32_t n_embd,
        int32_t il_start,
        int32_t il_end) {
    const auto & hparams = model.hparams;

    if (data == nullptr) {
        // disable the current control vector (but leave allocated for later)
        layer_start = -1;
        layer_end   = -1;
        return true;
    }

    if (n_embd != (int) hparams.n_embd) {
        LLAMA_LOG_ERROR("%s: control vector n_embd does not match model\n", __func__);
        return false;
    }

    if (tensors.empty()) {
        if (!init(model)) {
            return false;
        }
    }

    layer_start = il_start;
    layer_end   = il_end;

    for (size_t il = 1; il < hparams.n_layer(); il++) {
        assert(tensors[il] != nullptr);

        const size_t off = n_embd * (il - 1); // buffer doesn't have data for layer 0, since it's never present
        if (off + n_embd <= len) {
            ggml_backend_tensor_set(tensors[il], data + off, 0, n_embd * ggml_element_size(tensors[il]));
        }
    }

    return true;
}

// lora

llama_adapter_lora_weight * llama_adapter_lora::get_weight(ggml_tensor * w) {
    const std::string name(w->name);

    const auto pos = ab_map.find(name);
    if (pos != ab_map.end()) {
        return &pos->second;
    }

    return nullptr;
}

static void llama_adapter_lora_init_impl(llama_model & model, FILE * file, llama_adapter_lora & adapter) {
    ggml_context * ctx_init;
    gguf_init_params meta_gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ &ctx_init,
    };

    gguf_context_ptr ctx_gguf { gguf_init_from_file_ptr(file, meta_gguf_params) };
    if (!ctx_gguf) {
        throw std::runtime_error("failed to load lora adapter from file");
    }

    ggml_context_ptr ctx { ctx_init };

    // must come after gguf_init_from_file_ptr, the llama_file constructor moves the file position
    llama_file gguf_file(file);

    // check metadata
    {
        const gguf_context * gguf_ctx = ctx_gguf.get();

        LLAMA_LOG_INFO("%s: Dumping metadata keys/values.\n", __func__);

        // get metadata as string
        for (int i = 0; i < gguf_get_n_kv(gguf_ctx); i++) {
            gguf_type type = gguf_get_kv_type(gguf_ctx, i);
            const std::string type_name =
                type == GGUF_TYPE_ARRAY
                ? format("%s[%s,%zu]", gguf_type_name(type), gguf_type_name(gguf_get_arr_type(gguf_ctx, i)), gguf_get_arr_n(gguf_ctx, i))
                : gguf_type_name(type);
            const char * name = gguf_get_key(gguf_ctx, i);
            const size_t MAX_VALUE_LEN = 40;
            const std::string value = gguf_kv_to_str(gguf_ctx, i, MAX_VALUE_LEN);

            if (type != GGUF_TYPE_ARRAY) {
                adapter.gguf_kv.emplace(name, value);
            }

            std::string print_value = value.size() > MAX_VALUE_LEN ? format("%s...", value.substr(0, MAX_VALUE_LEN - 3).c_str()) : value;
            replace_all(print_value, "\n", "\\n");

            LLAMA_LOG_INFO("%s: - kv %3d: %42s %-16s = %s\n", __func__, i, name, type_name.c_str(), print_value.c_str());
        }

        auto get_kv_str = [&](const std::string & key) -> std::string {
            int id = gguf_find_key(gguf_ctx, key.c_str());
            return id < 0 ? "" : std::string(gguf_get_val_str(gguf_ctx, id));
        };
        auto get_kv_f32 = [&](const std::string & key) -> float {
            int id = gguf_find_key(gguf_ctx, key.c_str());
            return id < 0 ? 0.0f : gguf_get_val_f32(gguf_ctx, id);
        };
        LLM_KV llm_kv = LLM_KV(LLM_ARCH_UNKNOWN);

        auto general_type = get_kv_str(llm_kv(LLM_KV_GENERAL_TYPE));
        if (general_type != "adapter") {
            throw std::runtime_error("expect general.type to be 'adapter', but got: " + general_type);
        }

        auto general_arch_str = get_kv_str(llm_kv(LLM_KV_GENERAL_ARCHITECTURE));
        auto general_arch = llm_arch_from_string(general_arch_str);
        if (general_arch != model.arch) {
            throw std::runtime_error("model arch and LoRA arch mismatch");
        }

        auto adapter_type = get_kv_str(llm_kv(LLM_KV_ADAPTER_TYPE));
        if (adapter_type != "lora") {
            throw std::runtime_error("expect adapter.type to be 'lora', but got: " + adapter_type);
        }

        adapter.alpha = get_kv_f32(llm_kv(LLM_KV_ADAPTER_LORA_ALPHA));

        // parse alora invocation sequence vector
        const auto & key = llm_kv(LLM_KV_ADAPTER_ALORA_INVOCATION_TOKENS);
        const int kid = gguf_find_key(ctx_gguf.get(), key.c_str());
        if (kid >= 0) {
            if (gguf_get_kv_type(ctx_gguf.get(), kid) != GGUF_TYPE_ARRAY) {
                throw std::runtime_error("invalid gguf type for " + key);
            }
            const auto arr_type = gguf_get_arr_type(ctx_gguf.get(), kid);
            if (arr_type != GGUF_TYPE_UINT32) {
                throw std::runtime_error("invalid gguf element type for " + key);
            }
            const size_t seq_len = gguf_get_arr_n(ctx_gguf.get(), kid);
            const void * data = gguf_get_arr_data(ctx_gguf.get(), kid);
            adapter.alora_invocation_tokens.resize(seq_len);
            std::copy(
                (const llama_token *)data,
                (const llama_token *)data + seq_len,
                adapter.alora_invocation_tokens.begin());
        }
    }

    int n_tensors = gguf_get_n_tensors(ctx_gguf.get());

    // contexts for each buffer type
    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            // add a new context
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * buft_ctx = ggml_init(params);
            if (!buft_ctx) {
                return nullptr;
            }
            ctx_map[buft] = buft_ctx;
            adapter.ctxs.emplace_back(buft_ctx);
            return buft_ctx;
        };
        return it->second;
    };

    // bundle lora_a and lora_b into pairs
    std::map<std::string, llama_adapter_lora_weight> ab_map;
    auto str_endswith = [](const std::string & str, const std::string & suffix) {
        return str.size() >= suffix.size() && str.compare(str.size()-suffix.size(), suffix.size(), suffix) == 0;
    };

    for (ggml_tensor * cur = ggml_get_first_tensor(ctx.get()); cur; cur = ggml_get_next_tensor(ctx.get(), cur)) {
        std::string name(cur->name);
        if (str_endswith(name, ".lora_a")) {
            replace_all(name, ".lora_a", "");
            if (ab_map.find(name) == ab_map.end()) {
                ab_map[name] = llama_adapter_lora_weight(cur, nullptr);
            } else {
                ab_map[name].a = cur;
            }
        } else if (str_endswith(name, ".lora_b")) {
            replace_all(name, ".lora_b", "");
            if (ab_map.find(name) == ab_map.end()) {
                ab_map[name] = llama_adapter_lora_weight(nullptr, cur);
            } else {
                ab_map[name].b = cur;
            }
        } else if (str_endswith(name, "_norm.weight")) {
            // TODO: add support for norm vector
            // for now, we don't really care because most adapters still work fine without it
            continue;
        } else {
            throw std::runtime_error("LoRA tensor '" + name + "' has unexpected suffix");
        }
    }

    // get extra buffer types of the CPU
    // TODO: a more general solution for non-CPU extra buft should be implemented in the future
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12593#pullrequestreview-2718659948
    std::vector<ggml_backend_buffer_type_t> buft_extra;
    {
        auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!cpu_dev) {
            throw std::runtime_error(format("%s: no CPU backend found", __func__));
        }
        auto * cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);

        auto ggml_backend_dev_get_extra_bufts_fn = (ggml_backend_dev_get_extra_bufts_t)
            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_dev_get_extra_bufts");

        if (ggml_backend_dev_get_extra_bufts_fn) {
            ggml_backend_buffer_type_t * extra_bufts = ggml_backend_dev_get_extra_bufts_fn(cpu_dev);
            while (extra_bufts && *extra_bufts) {
                buft_extra.emplace_back(*extra_bufts);
                ++extra_bufts;
            }
        }
    }

    // add tensors
    for (auto & it : ab_map) {
        const std::string & name = it.first;
        llama_adapter_lora_weight & w = it.second;
        bool is_token_embd = str_endswith(name, "token_embd.weight");

        if (!w.a || !w.b) {
            throw std::runtime_error("LoRA tensor pair for '" + name + "' is missing one component");
        }

        // device buft and device ctx
        const auto * model_tensor = model.get_tensor(name.c_str());
        if (!model_tensor) {
            throw std::runtime_error("LoRA tensor '" + name + "' does not exist in base model (hint: maybe wrong base model?)");
        }
        // build_lora_mm feeds a folded weight's LoRA delta the primal input, so folded matmul weights are fine;
        // a latent lookup table (token_embd, also the head when the output is tied) stores rotated rows, refuse it
        if (model.hdmd.inverse_blocks.count(name)) {
            throw std::runtime_error("LoRA tensor '" + name + "' targets a prism.hadamard latent lookup table, which is not supported");
        }

        auto * buft = ggml_backend_buffer_get_type(model_tensor->buffer);

        // do not load loras to extra buffer types (i.e. bufts for repacking) -> use the CPU in that case
        for (auto & ex : buft_extra) {
            if (ex == buft) {
                LLAMA_LOG_WARN("%s: lora for '%s' cannot use buft '%s', fallback to CPU\n", __func__, model_tensor->name, ggml_backend_buft_name(buft));

                auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
                if (!cpu_dev) {
                    throw std::runtime_error(format("%s: no CPU backend found", __func__));
                }
                buft = ggml_backend_dev_buffer_type(cpu_dev);

                break;
            }
        }

        LLAMA_LOG_DEBUG("%s: lora for '%s' -> '%s'\n", __func__, model_tensor->name, ggml_backend_buft_name(buft));

        ggml_context * dev_ctx = ctx_for_buft(buft);
        // validate tensor shape
        if (is_token_embd) {
            // expect B to be non-transposed, A and B are flipped; see llm_build_inp_embd()
            if (model_tensor->ne[0] != w.b->ne[1] || model_tensor->ne[1] != w.a->ne[1]) {
                throw std::runtime_error("tensor '" + name + "' has incorrect shape (hint: maybe wrong base model?)");
            }
        } else {
            if (model_tensor->ne[0] != w.a->ne[0] || model_tensor->ne[1] != w.b->ne[1]) {
                throw std::runtime_error("tensor '" + name + "' has incorrect shape (hint: maybe wrong base model?)");
            }
            if (w.a->ne[1] != w.b->ne[0]) {
                throw std::runtime_error("lora_a tensor is not transposed (hint: adapter from \"finetune\" example is no longer supported)");
            }
            // the expert ids of the base tensor are reused for the lora tensors, see build_lora_mm_id()
            if (model_tensor->ne[2] != w.a->ne[2] || model_tensor->ne[2] != w.b->ne[2]) {
                throw std::runtime_error("tensor '" + name + "' has incorrect expert count (hint: maybe wrong base model?)");
            }
        }

        // save tensor to adapter
        ggml_tensor * tensor_a = ggml_dup_tensor(dev_ctx, w.a);
        ggml_tensor * tensor_b = ggml_dup_tensor(dev_ctx, w.b);
        ggml_set_name(tensor_a, w.a->name);
        ggml_set_name(tensor_b, w.b->name);
        adapter.ab_map[name] = llama_adapter_lora_weight(tensor_a, tensor_b);
    }

    // allocate tensors / buffers and zero
    {
        adapter.ctxs.reserve(ctx_map.size());
        adapter.bufs.reserve(ctx_map.size());
        for (auto & it : ctx_map) {
            ggml_backend_buffer_type_t buft = it.first;
            ggml_context * ctx_dev = it.second;
            ggml_backend_buffer_ptr buf { ggml_backend_alloc_ctx_tensors_from_buft(ctx_dev, buft) };
            if (!buf) {
                throw std::runtime_error("failed to allocate buffer for lora adapter\n");
            }
            LLAMA_LOG_INFO("%s: %10s LoRA buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf.get()), ggml_backend_buffer_get_size(buf.get())/1024.0/1024.0);
            adapter.bufs.emplace_back(std::move(buf));
        }
    }

    // set tensor data
    {
        std::vector<uint8_t> read_buf;
        auto set_tensor = [&](ggml_tensor * orig, ggml_tensor * dev) {
            const size_t offs = gguf_get_data_offset(ctx_gguf.get()) + gguf_get_tensor_offset(ctx_gguf.get(), gguf_find_tensor(ctx_gguf.get(), orig->name));
            const size_t size = ggml_nbytes(orig);
            if (offs + size < offs || offs + size > gguf_file.size()) {
                throw std::runtime_error(format("LoRA tensor '%s' data is not within the file bounds, file is corrupted or incomplete", orig->name));
            }
            read_buf.resize(size);
            gguf_file.seek(offs, SEEK_SET);
            gguf_file.read_raw(read_buf.data(), size);
            ggml_backend_tensor_set(dev, read_buf.data(), 0, size);
        };
        for (auto & it : adapter.ab_map) {
            auto orig = ab_map[it.first];
            auto dev  = it.second;
            set_tensor(orig.a, dev.a);
            set_tensor(orig.b, dev.b);
        }
    }

    // register adapter with model
    model.loras.insert(&adapter);

    LLAMA_LOG_INFO("%s: loaded %zu tensors from lora file\n", __func__, adapter.ab_map.size()*2);
}

llama_adapter_lora * llama_adapter_lora_init(llama_model * model, const char * path_lora) {
    LLAMA_LOG_INFO("%s: loading lora adapter from '%s' ...\n", __func__, path_lora);

    FILE * file = ggml_fopen(path_lora, "rb");
    if (!file) {
        LLAMA_LOG_ERROR("%s: failed to open '%s': %s\n", __func__, path_lora, strerror(errno));
        return nullptr;
    }

    llama_adapter_lora * adapter = llama_adapter_lora_init_from_file_ptr(model, file);
    fclose(file);

    return adapter;
}

llama_adapter_lora * llama_adapter_lora_init_from_file_ptr(llama_model * model, FILE * file) {
    if (!file) {
        LLAMA_LOG_ERROR("%s: file is NULL\n", __func__);
        return nullptr;
    }

    llama_adapter_lora * adapter = new llama_adapter_lora(model);

    try {
        llama_adapter_lora_init_impl(*model, file, *adapter);
        return adapter;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to apply lora adapter: %s\n", __func__, err.what());

        delete adapter;
    }

    return nullptr;
}

// qwen4exp tensors a default (target-less) LoRA must not cover: see the call site in llama_adapter_lora_create_impl
bool llama_q4x_lora_default_skip(const std::string & name) {
    return name.find(".indexer.") != std::string::npos || name.find("ple_conv1d") != std::string::npos ||
           name.find(".ffn_gate_inp.") != std::string::npos || name.find("nextn") != std::string::npos;
}

bool llama_dsv4_lora_target_supported(const std::string & name) {
    static const char * const ok[] = { ".attn_q_a.", ".attn_q_b.", ".attn_kv.", ".attn_o_b.", ".ffn_gate_shexp.", ".ffn_up_shexp.", ".ffn_down_shexp.", ".compressor.wkv.", ".compressor.wgate.", ".ffn_gate_exps.", ".ffn_up_exps.", ".ffn_down_exps." };
    if (name.compare(0, 4, "blk.") != 0) {
        return false;
    }
    for (const char * s : ok) {
        if (name.find(s) != std::string::npos) {
            return true;
        }
    }
    return false;
}

llama_dsv4_lora_tp_kind llama_dsv4_lora_tp_kind_of(const std::string & name) {
    // total on purpose: an unsupported target (an adapter the training gate refuses anyway) is "replicated" here
    static const char * const col[] = { ".attn_q_b.", ".ffn_gate_shexp.", ".ffn_up_shexp.", ".ffn_gate_exps.", ".ffn_up_exps." };
    static const char * const row[] = { ".attn_o_b.", ".ffn_down_shexp.", ".ffn_down_exps." };
    for (const char * s : col) { if (name.find(s) != std::string::npos) { return LLAMA_DSV4_LORA_TP_COL; } }
    for (const char * s : row) { if (name.find(s) != std::string::npos) { return LLAMA_DSV4_LORA_TP_ROW; } }
    return LLAMA_DSV4_LORA_TP_REPLICATED;
}


// per_tensor_buft: every A / B pair goes into the buffer type its base tensor lives in (a layer-split model: the adapter of a layer sits on the layer's device,
// so no LoRA input is a cross-device copy and the optimizer state of the pair lands on that device); buft is ignored then
// dtype of the A / B tensors a NEW adapter is created with (training). F32 (default), BF16 or F16: a low precision adapter is stepped by GGML_OP_OPT_STEP_EX
// (stochastic rounding or an F32 master copy, see docs/training-optimizers.md).
static std::atomic<ggml_type> g_lora_train_dtype{GGML_TYPE_F32};

void llama_adapter_lora_set_train_dtype(enum ggml_type type) {
    if (type != GGML_TYPE_F32 && type != GGML_TYPE_BF16 && type != GGML_TYPE_F16) {
        LLAMA_LOG_ERROR("%s: adapter dtype must be f32, bf16 or f16 (got %s); keeping %s\n", __func__, ggml_type_name(type), ggml_type_name(g_lora_train_dtype.load()));
        return;
    }
    g_lora_train_dtype.store(type);
}

enum ggml_type llama_adapter_lora_get_train_dtype(void) {
    return g_lora_train_dtype.load();
}

static void lora_tensor_set_f32(ggml_tensor * t, const std::vector<float> & data) {
    std::vector<uint8_t> raw(ggml_nbytes(t));
    if (t->type == GGML_TYPE_F32) {
        memcpy(raw.data(), data.data(), raw.size());
    } else if (t->type == GGML_TYPE_BF16) {
        ggml_fp32_to_bf16_row(data.data(), (ggml_bf16_t *) raw.data(), (int64_t) data.size());
    } else {
        ggml_fp32_to_fp16_row(data.data(), (ggml_fp16_t *) raw.data(), (int64_t) data.size());
    }
    ggml_backend_tensor_set(t, raw.data(), 0, raw.size());
}

static llama_adapter_lora * llama_adapter_lora_create_impl(
        llama_model * model,
        int rank,
        float alpha,
        const char ** target_modules,
        int n_target_modules,
        ggml_backend_buffer_type_t buft,
        bool per_tensor_buft) {
    LLAMA_LOG_INFO("%s: creating lora adapter with rank=%d, alpha=%.1f\n", __func__, rank, alpha);

    if (rank <= 0) {
        LLAMA_LOG_ERROR("%s: rank must be positive, got %d\n", __func__, rank);
        return nullptr;
    }

    llama_adapter_lora * adapter = new llama_adapter_lora(model);
    adapter->alpha = (alpha <= 0.0f) ? (float) rank : alpha;

    // Use provided buffer type, or fall back to CPU
    ggml_backend_buffer_type_t alloc_buft = buft;
    if (!alloc_buft) {
        auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!cpu_dev) {
            LLAMA_LOG_ERROR("%s: no CPU backend found\n", __func__);
            delete adapter;
            return nullptr;
        }
        alloc_buft = ggml_backend_dev_buffer_type(cpu_dev);
    }

    // iterate all model tensors and find targets for LoRA
    const auto & all_tensors = llama_internal_get_tensor_map(model);

    // count matching tensors first so we can size the ggml context
    std::vector<std::pair<std::string, ggml_tensor *>> targets;
    for (const auto & it : all_tensors) {
        const std::string & name = it.first;
        ggml_tensor * tensor = it.second;

        // only target 2D weight tensors (linear layers)
        if (ggml_n_dims(tensor) < 2) {
            continue;
        }

        if (target_modules == nullptr || n_target_modules <= 0) {
            // deepseek4: its graph hooks a fixed set of projections, anything else would be an adapter that does nothing
            if (model->arch == LLM_ARCH_DEEPSEEK4) {
                if (!llama_dsv4_lora_target_supported(name)) {
                    continue;
                }
                targets.push_back({name, tensor});
                continue;
            }
            // granitemoe: the router is opt-in (--lora-targets ffn_gate_inp). An adapter on it shifts the discrete top-k choice, which the finite-difference view of the loss does
            // not see through; the default set is the attention, the routed experts and the shared expert (tests/test-granitemoe-train.cpp)
            if (model->arch == LLM_ARCH_GRANITE_MOE && name.find("ffn_gate_inp") != std::string::npos) {
                continue;
            }
            // qwen4exp: the QSA indexer only chooses which blocks are attended (a fixed, non-differentiable selection, the reference's definition) and the PLE conv kernel is a plain
            // elementwise weight: neither runs through a LoRA hook, so an adapter on them would train nothing. The router is opt-in as for granitemoe, the NextN head is not
            // part of the trunk's training graph.
            if (model->arch == LLM_ARCH_QWEN4EXP && llama_q4x_lora_default_skip(name)) {
                continue;
            }
            // default: all linear layers -- tensors with ne[1] > 1 that have "weight" but not "norm" or "embd"
            if (tensor->ne[1] <= 1) {
                continue;
            }
            if (name.find("weight") == std::string::npos) {
                continue;
            }
            if (name.find("norm") != std::string::npos) {
                continue;
            }
            if (name.find("embd") != std::string::npos) {
                continue;
            }
        } else {
            // check if tensor name matches any target module pattern
            bool matched = false;
            for (int i = 0; i < n_target_modules; i++) {
                if (name.find(target_modules[i]) != std::string::npos) {
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                continue;
            }
        }

        targets.push_back({name, tensor});
    }

    if (targets.empty()) {
        LLAMA_LOG_WARN("%s: no matching tensors found for LoRA\n", __func__);
        delete adapter;
        return nullptr;
    }

    // one ggml context + buffer per buffer type (a single one unless per_tensor_buft spreads the pairs over several devices)
    std::map<ggml_backend_buffer_type_t, std::vector<size_t>> by_buft;   // buft -> indices into targets
    for (size_t i = 0; i < targets.size(); ++i) {
        ggml_backend_buffer_type_t bt = alloc_buft;
        if (per_tensor_buft) {
            ggml_tensor * base = targets[i].second;
            ggml_backend_buffer_t bb = base->view_src ? base->view_src->buffer : base->buffer;
            if (bb) {
                bt = ggml_backend_buffer_get_type(bb);
                // a host-pointer buffer (CPU, mmap, host-pinned) takes the plain CPU type: LoRA tensors are written through ggml_backend_tensor_set
                if (ggml_backend_buft_is_host(bt)) {
                    bt = alloc_buft;
                }
            }
        }
        by_buft[bt].push_back(i);
    }

    for (const auto & grp : by_buft) {
        // 2 tensors per target: A and B
        ggml_init_params params = {
            /*.mem_size   =*/ grp.second.size() * 2 * ggml_tensor_overhead(),
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
        };
        ggml_context * ctx = ggml_init(params);
        if (!ctx) {
            LLAMA_LOG_ERROR("%s: failed to allocate ggml context for LoRA tensors\n", __func__);
            delete adapter;
            return nullptr;
        }
        adapter->ctxs.emplace_back(ctx);

        // create A/B tensor pairs
        for (size_t ti : grp.second) {
            const std::string & name = targets[ti].first;
            ggml_tensor * base_tensor = targets[ti].second;

            // A shape: [ne[0], rank] -- matches model weight input dim
            ggml_tensor * tensor_a = ggml_new_tensor_2d(ctx, g_lora_train_dtype.load(), base_tensor->ne[0], rank);
            std::string name_a = name + ".lora_a";
            ggml_set_name(tensor_a, name_a.c_str());

            // B shape: [rank, ne[1]] -- matches model weight output dim
            ggml_tensor * tensor_b = ggml_new_tensor_2d(ctx, g_lora_train_dtype.load(), rank, base_tensor->ne[1]);
            std::string name_b = name + ".lora_b";
            ggml_set_name(tensor_b, name_b.c_str());

            adapter->ab_map[name] = llama_adapter_lora_weight(tensor_a, tensor_b);
        }

        // allocate tensors on the group's buffer type
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, grp.first);
        if (!buf) {
            LLAMA_LOG_ERROR("%s: failed to allocate buffer for LoRA tensors\n", __func__);
            delete adapter;
            return nullptr;
        }
        adapter->bufs.emplace_back(buf);
    }

    // initialize tensor data: A with Kaiming uniform, B with zeros
    {
        std::mt19937 rng(42); // fixed seed for reproducibility
        const float bound = 1.0f / sqrtf((float) rank);
        std::uniform_real_distribution<float> dist(-bound, bound);
        // Tensor-parallel DeepSeek V4: one stream shared by all tensors would hand a REPLICATED A a different draw sequence on each rank (the A of a row-parallel target has a
        // different number of elements per rank, which shifts every later draw), and the replicas must start bit-identical. Every A gets its own stream seeded by the tensor name; the
        // A of a row-parallel target is a SLICE and its stream also folds in the rank (each rank draws its own slice). Without TP the original single stream is kept.
        const bool tp_seeded = model->arch == LLM_ARCH_DEEPSEEK4 && model->tp_state && model->tp_state->active();

        for (const auto & it : adapter->ab_map) {
            ggml_tensor * a = it.second.a;
            ggml_tensor * b = it.second.b;
            if (tp_seeded) {
                const bool slice = llama_dsv4_lora_tp_kind_of(it.first) == LLAMA_DSV4_LORA_TP_ROW;
                // LLAMA_LORA_INIT_SEED=N (the same on every rank) draws a different, still replica-identical A; unset or 0 keeps the historical streams
                static const uint32_t init_seed = []() { const char * e = getenv("LLAMA_LORA_INIT_SEED"); return e ? (uint32_t) strtoul(e, nullptr, 10) : 0u; }();
                rng.seed((uint32_t) (std::hash<std::string>()(it.first) ^ (slice ? 0x9E3779B9u * (uint32_t) (model->tp_state->rank + 1) : 0u) ^ (init_seed * 0x85EBCA6Bu)));
            }

            // initialize A with Kaiming uniform
            {
                const size_t n_elem = ggml_nelements(a);
                std::vector<float> data(n_elem);
                for (size_t i = 0; i < n_elem; i++) {
                    data[i] = dist(rng);
                }
                lora_tensor_set_f32(a, data);
            }

            // initialize B with zeros
            {
                const size_t n_elem = ggml_nelements(b);
                std::vector<float> data(n_elem, 0.0f);
                lora_tensor_set_f32(b, data);
            }
        }
    }

    // register adapter with model
    model->loras.insert(adapter);

    LLAMA_LOG_INFO("%s: created %zu LoRA pairs (rank=%d, alpha=%.1f)\n",
            __func__, adapter->ab_map.size(), rank, adapter->alpha);

    return adapter;
}

llama_adapter_lora * llama_adapter_lora_create(
        llama_model * model,
        int rank,
        float alpha,
        const char ** target_modules,
        int n_target_modules,
        ggml_backend_buffer_type_t buft) {
    return llama_adapter_lora_create_impl(model, rank, alpha, target_modules, n_target_modules, buft, false);
}

uint32_t llama_adapter_lora_crc32c(const llama_adapter_lora * adapter) {
    std::vector<std::string> names;
    for (const auto & kv : adapter->ab_map) {
        names.push_back(kv.first);
    }
    std::sort(names.begin(), names.end());
    uint32_t crc = 0;
    std::vector<uint8_t> buf;
    for (const auto & n : names) {
        const auto & w = adapter->ab_map.at(n);
        for (const ggml_tensor * t : { w.a, w.b }) {
            buf.resize(ggml_nbytes(t));
            ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
            crc = tp_crc32c(crc, buf.data(), buf.size());
        }
    }
    return crc;
}

llama_adapter_lora * llama_adapter_lora_create_on_devices(
        llama_model * model,
        int rank,
        float alpha,
        const char ** target_modules,
        int n_target_modules) {
    return llama_adapter_lora_create_impl(model, rank, alpha, target_modules, n_target_modules, nullptr, true);
}

bool llama_adapter_lora_save(
        const llama_adapter_lora * adapter,
        const llama_model * model,
        const char * path) {
    if (!adapter || !model || !path) {
        LLAMA_LOG_ERROR("%s: invalid arguments\n", __func__);
        return false;
    }

    LLAMA_LOG_INFO("%s: saving lora adapter to '%s' ...\n", __func__, path);

    // create GGUF context
    gguf_context * ctx_gguf = gguf_init_empty();
    if (!ctx_gguf) {
        LLAMA_LOG_ERROR("%s: failed to create GGUF context\n", __func__);
        return false;
    }

    // add required metadata for loading
    gguf_set_val_str(ctx_gguf, "general.type", "adapter");
    gguf_set_val_str(ctx_gguf, "general.architecture", model->arch_name().c_str());
    gguf_set_val_str(ctx_gguf, "adapter.type", "lora");
    gguf_set_val_f32(ctx_gguf, "adapter.lora.alpha", adapter->alpha);

    // create a ggml context for tensor metadata (no_alloc -- tensors already have data)
    const size_t n_tensors = adapter->ab_map.size() * 2;
    ggml_init_params params = {
        /*.mem_size   =*/ n_tensors * ggml_tensor_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(params);
    if (!ctx) {
        LLAMA_LOG_ERROR("%s: failed to allocate ggml context\n", __func__);
        gguf_free(ctx_gguf);
        return false;
    }

    // add tensors and their data
    std::vector<std::vector<uint8_t>> tensor_data_bufs;
    tensor_data_bufs.reserve(n_tensors);

    for (const auto & it : adapter->ab_map) {
        const std::string & base_name = it.first;
        const llama_adapter_lora_weight & w = it.second;

        // process both A and B tensors
        ggml_tensor * tensors[2] = { w.a, w.b };
        const char * suffixes[2] = { ".lora_a", ".lora_b" };

        for (int i = 0; i < 2; i++) {
            ggml_tensor * src = tensors[i];
            if (!src) {
                LLAMA_LOG_ERROR("%s: missing lora_%c tensor for '%s'\n", __func__, (i == 0 ? 'a' : 'b'), base_name.c_str());
                ggml_free(ctx);
                gguf_free(ctx_gguf);
                return false;
            }

            // create a tensor in our context with the proper name
            ggml_tensor * t = ggml_dup_tensor(ctx, src);
            std::string tensor_name = base_name + suffixes[i];
            ggml_set_name(t, tensor_name.c_str());

            // read tensor data from backend
            const size_t nbytes = ggml_nbytes(src);
            tensor_data_bufs.emplace_back(nbytes);
            ggml_backend_tensor_get(src, tensor_data_bufs.back().data(), 0, nbytes);

            // add tensor to GGUF and set its data
            gguf_add_tensor(ctx_gguf, t);
            gguf_set_tensor_data(ctx_gguf, tensor_name.c_str(), tensor_data_bufs.back().data());
        }
    }

    // write GGUF file
    bool ok = gguf_write_to_file(ctx_gguf, path, false);

    // cleanup
    ggml_free(ctx);
    gguf_free(ctx_gguf);

    if (ok) {
        LLAMA_LOG_INFO("%s: saved %zu LoRA tensors to '%s'\n", __func__, n_tensors, path);
    } else {
        LLAMA_LOG_ERROR("%s: failed to write GGUF file '%s'\n", __func__, path);
    }

    return ok;
}

int32_t llama_adapter_meta_val_str(const llama_adapter_lora * adapter, const char * key, char * buf, size_t buf_size) {
    const auto & it = adapter->gguf_kv.find(key);
    if (it == adapter->gguf_kv.end()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

int32_t llama_adapter_meta_count(const llama_adapter_lora * adapter) {
    return (int)adapter->gguf_kv.size();
}

int32_t llama_adapter_meta_key_by_index(const llama_adapter_lora * adapter, int i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)adapter->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = adapter->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->first.c_str());
}

int32_t llama_adapter_meta_val_str_by_index(const llama_adapter_lora * adapter, int32_t i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)adapter->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = adapter->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

void llama_adapter_lora_free(llama_adapter_lora * adapter) {
    if (adapter == nullptr) {
        return;
    }

    if (adapter->model != nullptr) {
        adapter->model->loras.erase(adapter);
        adapter->model = nullptr;
    }

    delete adapter;
}

uint64_t llama_adapter_get_alora_n_invocation_tokens(const struct llama_adapter_lora * adapter) {
    if (!adapter) {
        return 0;
    }
    return adapter->alora_invocation_tokens.size();
}

const llama_token * llama_adapter_get_alora_invocation_tokens(const llama_adapter_lora * adapter) {
    GGML_ASSERT(adapter);
    return adapter->alora_invocation_tokens.data();
}
