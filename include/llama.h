#ifndef LLAMA_H
#define LLAMA_H

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "ggml-opt.h"
#include "gguf.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdbool.h>

#ifdef LLAMA_SHARED
#    if defined(_WIN32) && !defined(__MINGW32__)
#        ifdef LLAMA_BUILD
#            define LLAMA_API __declspec(dllexport)
#        else
#            define LLAMA_API __declspec(dllimport)
#        endif
#    else
#        define LLAMA_API __attribute__ ((visibility ("default")))
#    endif
#else
#    define LLAMA_API
#endif

#ifdef __GNUC__
#    define DEPRECATED(func, hint) func __attribute__((deprecated(hint)))
#elif defined(_MSC_VER)
#    define DEPRECATED(func, hint) __declspec(deprecated(hint)) func
#else
#    define DEPRECATED(func, hint) func
#endif

#define LLAMA_DEFAULT_SEED 0xFFFFFFFF

#define LLAMA_TOKEN_NULL -1

#define LLAMA_FILE_MAGIC_GGLA 0x67676c61u // 'ggla'
#define LLAMA_FILE_MAGIC_GGSN 0x6767736eu // 'ggsn'
#define LLAMA_FILE_MAGIC_GGSQ 0x67677371u // 'ggsq'

#define LLAMA_SESSION_MAGIC   LLAMA_FILE_MAGIC_GGSN
#define LLAMA_SESSION_VERSION 11

#define LLAMA_STATE_SEQ_MAGIC   LLAMA_FILE_MAGIC_GGSQ
#define LLAMA_STATE_SEQ_VERSION 4

#ifdef __cplusplus
extern "C" {
#endif

    //
    // C interface
    //
    // TODO: show sample usage
    //

    struct llama_vocab;
    struct llama_model;
    struct llama_context;
    struct llama_sampler;

    typedef struct llama_memory_i * llama_memory_t;

    typedef int32_t llama_pos;
    typedef int32_t llama_token;
    typedef int32_t llama_seq_id;

    enum llama_vocab_type {
        LLAMA_VOCAB_TYPE_NONE   = 0, // For models without vocab
        LLAMA_VOCAB_TYPE_SPM    = 1, // LLaMA tokenizer based on byte-level BPE with byte fallback
        LLAMA_VOCAB_TYPE_BPE    = 2, // GPT-2 tokenizer based on byte-level BPE
        LLAMA_VOCAB_TYPE_WPM    = 3, // BERT tokenizer based on WordPiece
        LLAMA_VOCAB_TYPE_UGM    = 4, // T5 tokenizer based on Unigram
        LLAMA_VOCAB_TYPE_RWKV   = 5, // RWKV tokenizer based on greedy tokenization
        LLAMA_VOCAB_TYPE_PLAMO2 = 6, // PLaMo-2 tokenizer based on Aho-Corasick with dynamic programming
        LLAMA_VOCAB_TYPE_TEST   = 7, // Dummy tokenizer for testing: rolling hash of fixed-size chunks -> tokens, tokens -> hex
        LLAMA_VOCAB_TYPE_PLAMO3 = 8, // PLaMo-3 tokenizer with pre-segmentation and dynamic programming
    };

    enum llama_rope_type {
        LLAMA_ROPE_TYPE_NONE   = -1,
        LLAMA_ROPE_TYPE_NORM   = 0,
        LLAMA_ROPE_TYPE_NEOX   = GGML_ROPE_TYPE_NEOX,
        LLAMA_ROPE_TYPE_MROPE  = GGML_ROPE_TYPE_MROPE,
        LLAMA_ROPE_TYPE_IMROPE = GGML_ROPE_TYPE_IMROPE,
        LLAMA_ROPE_TYPE_VISION = GGML_ROPE_TYPE_VISION,
    };

    enum llama_token_type { //TODO: remove, required until per token attributes are available from GGUF file
        LLAMA_TOKEN_TYPE_UNDEFINED    = 0,
        LLAMA_TOKEN_TYPE_NORMAL       = 1,
        LLAMA_TOKEN_TYPE_UNKNOWN      = 2,
        LLAMA_TOKEN_TYPE_CONTROL      = 3,
        LLAMA_TOKEN_TYPE_USER_DEFINED = 4,
        LLAMA_TOKEN_TYPE_UNUSED       = 5,
        LLAMA_TOKEN_TYPE_BYTE         = 6,
    };

    enum llama_token_attr {
        LLAMA_TOKEN_ATTR_UNDEFINED    = 0,
        LLAMA_TOKEN_ATTR_UNKNOWN      = 1 << 0,
        LLAMA_TOKEN_ATTR_UNUSED       = 1 << 1,
        LLAMA_TOKEN_ATTR_NORMAL       = 1 << 2,
        LLAMA_TOKEN_ATTR_CONTROL      = 1 << 3,  // SPECIAL?
        LLAMA_TOKEN_ATTR_USER_DEFINED = 1 << 4,
        LLAMA_TOKEN_ATTR_BYTE         = 1 << 5,
        LLAMA_TOKEN_ATTR_NORMALIZED   = 1 << 6,
        LLAMA_TOKEN_ATTR_LSTRIP       = 1 << 7,
        LLAMA_TOKEN_ATTR_RSTRIP       = 1 << 8,
        LLAMA_TOKEN_ATTR_SINGLE_WORD  = 1 << 9,
    };

    // model file types
    enum llama_ftype {
        LLAMA_FTYPE_ALL_F32              = 0,
        LLAMA_FTYPE_MOSTLY_F16           = 1,  // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q4_0          = 2,  // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q4_1          = 3,  // except 1d tensors
        // LLAMA_FTYPE_MOSTLY_Q4_1_SOME_F16 = 4,  // tok_embeddings.weight and output.weight are F16
        // LLAMA_FTYPE_MOSTLY_Q4_2       = 5,  // support has been removed
        // LLAMA_FTYPE_MOSTLY_Q4_3       = 6,  // support has been removed
        LLAMA_FTYPE_MOSTLY_Q8_0          = 7,  // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q5_0          = 8,  // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q5_1          = 9,  // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q2_K          = 10, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q3_K_S        = 11, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q3_K_M        = 12, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q3_K_L        = 13, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q4_K_S        = 14, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q4_K_M        = 15, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q5_K_S        = 16, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q5_K_M        = 17, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q6_K          = 18, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ2_XXS       = 19, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ2_XS        = 20, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q2_K_S        = 21, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ3_XS        = 22, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ3_XXS       = 23, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ1_S         = 24, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ4_NL        = 25, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ3_S         = 26, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ3_M         = 27, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ2_S         = 28, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ2_M         = 29, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ4_XS        = 30, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ1_M         = 31, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_BF16          = 32, // except 1d tensors
        //LLAMA_FTYPE_MOSTLY_Q4_0_4_4      = 33, // removed from gguf files, use Q4_0 and runtime repack
        //LLAMA_FTYPE_MOSTLY_Q4_0_4_8      = 34, // removed from gguf files, use Q4_0 and runtime repack
        //LLAMA_FTYPE_MOSTLY_Q4_0_8_8      = 35, // removed from gguf files, use Q4_0 and runtime repack
        LLAMA_FTYPE_MOSTLY_TQ1_0         = 36, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_TQ2_0         = 37, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_MXFP4_MOE     = 38, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_NVFP4         = 39, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q1_0          = 40, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q2_0          = 41, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_F8_E4M3       = 42, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_NF4           = 43, // except 1d tensors (QLoRA NormalFloat4)
        LLAMA_FTYPE_MOSTLY_MXFP4         = 44, // all weights to MXFP4 (native Blackwell FP4)
        LLAMA_FTYPE_MOSTLY_TQ3_0         = 45, // except 1d tensors (TurboQuant 3-bit, 3.5 bpw)
        LLAMA_FTYPE_MOSTLY_TQ4_0         = 46, // except 1d tensors (TurboQuant 4-bit + Hadamard)
        LLAMA_FTYPE_MOSTLY_PQ5_0         = 47, // except 1d tensors (PolarQuant 5-bit, 5.25 bpw)
        LLAMA_FTYPE_MOSTLY_PQ3_0         = 48, // except 1d tensors (PolarQuant 3-bit, 3.25 bpw)
        LLAMA_FTYPE_MOSTLY_PQ4_0         = 49, // except 1d tensors (PolarQuant 4-bit, 4.25 bpw)
        LLAMA_FTYPE_MOSTLY_PQ4_1         = 50, // except 1d tensors (PolarQuant 4-bit, 4.125 bpw, QK=128)
        LLAMA_FTYPE_MOSTLY_PTQ1_0        = 143, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_PQ4_2         = 210, // except 1d tensors (PQ4_2 4.50 bpw, QK=256, 16B-aligned)

        LLAMA_FTYPE_GUESSED = 1024, // not specified in the model file
    };

    // Get the model file type (quantization) as a string, e.g. "Q8_0" or "Q4_K - Medium"
    LLAMA_API const char * llama_ftype_name(enum llama_ftype ftype);

    enum llama_rope_scaling_type {
        LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED = -1,
        LLAMA_ROPE_SCALING_TYPE_NONE        = 0,
        LLAMA_ROPE_SCALING_TYPE_LINEAR      = 1,
        LLAMA_ROPE_SCALING_TYPE_YARN        = 2,
        LLAMA_ROPE_SCALING_TYPE_LONGROPE    = 3,
        LLAMA_ROPE_SCALING_TYPE_MAX_VALUE   = LLAMA_ROPE_SCALING_TYPE_LONGROPE,
    };

    enum llama_pooling_type {
        LLAMA_POOLING_TYPE_UNSPECIFIED = -1,
        LLAMA_POOLING_TYPE_NONE = 0,
        LLAMA_POOLING_TYPE_MEAN = 1,
        LLAMA_POOLING_TYPE_CLS  = 2,
        LLAMA_POOLING_TYPE_LAST = 3,
        LLAMA_POOLING_TYPE_RANK = 4, // used by reranking models to attach the classification head to the graph
    };

    enum llama_attention_type {
        LLAMA_ATTENTION_TYPE_UNSPECIFIED = -1,
        LLAMA_ATTENTION_TYPE_CAUSAL      = 0,
        LLAMA_ATTENTION_TYPE_NON_CAUSAL  = 1,
    };

    enum llama_flash_attn_type {
        LLAMA_FLASH_ATTN_TYPE_AUTO     = -1,
        LLAMA_FLASH_ATTN_TYPE_DISABLED = 0,
        LLAMA_FLASH_ATTN_TYPE_ENABLED  = 1,
    };

    enum llama_loop_kv_mode {
        LLAMA_LOOP_KV_MODE_NONE          = 0,
        LLAMA_LOOP_KV_MODE_RESIDUAL_2BIT = 1,
        LLAMA_LOOP_KV_MODE_LOOP_VQ       = 2,
    };

    LLAMA_API const char * llama_flash_attn_type_name(enum llama_flash_attn_type flash_attn_type);

    enum llama_split_mode {
        LLAMA_SPLIT_MODE_NONE   = 0, // single GPU
        LLAMA_SPLIT_MODE_LAYER  = 1, // split layers and KV across GPUs
        LLAMA_SPLIT_MODE_ROW    = 2, // split layers and KV across GPUs, use tensor parallelism if supported
        LLAMA_SPLIT_MODE_TENSOR = 3,
    };

    enum llama_load_mode {
        LLAMA_LOAD_MODE_AUTO       = -1, // auto-detect based on device capabilities
        LLAMA_LOAD_MODE_NONE       =  0, // no special loading mode
        LLAMA_LOAD_MODE_MMAP       =  1, // memory map the model
        LLAMA_LOAD_MODE_MLOCK      =  2, // force system to keep model in RAM rather than swapping or compressing
        LLAMA_LOAD_MODE_MMAP_MLOCK =  3, // mmap + force system to keep model in RAM rather than swapping or compressing
        LLAMA_LOAD_MODE_DIRECT_IO  =  4, // use direct I/O if available
    };

    LLAMA_API const char * llama_load_mode_name(enum llama_load_mode load_mode);
    LLAMA_API enum llama_load_mode llama_load_mode_from_str(const char * str);

    enum llama_lazy_mode {
        LLAMA_LAZY_MODE_OFF  = 0, // always read the whole tensor up front
        LLAMA_LAZY_MODE_AUTO = 1, // lazy only for marked tensors larger than 4 GiB (requires mmap)
        LLAMA_LAZY_MODE_ON   = 2, // read the rows of tensors marked by the arch on demand (requires mmap)
    };

    enum llama_context_type {
        LLAMA_CONTEXT_TYPE_DEFAULT = 0,
        LLAMA_CONTEXT_TYPE_MTP     = 1,
    };

    // the head on the block of a DFlash draft model
    enum llama_dflash_variant {
        LLAMA_DFLASH_VARIANT_NONE     = -1, // not a DFlash draft model
        LLAMA_DFLASH_VARIANT_DFLASH   = 0,
        LLAMA_DFLASH_VARIANT_DFLASH2  = 1,
        LLAMA_DFLASH_VARIANT_DSPARK   = 2,
        LLAMA_DFLASH_VARIANT_LILICORR = 3,
    };

    // TODO: simplify (https://github.com/ggml-org/llama.cpp/pull/9294#pullrequestreview-2286561979)
    typedef struct llama_token_data {
        llama_token id; // token id
        float logit;    // log-odds of the token
        float p;        // probability of the token
    } llama_token_data;

    typedef struct llama_token_data_array {
        // TODO: consider SoA
        // NOTE: this pointer can be modified by the samplers
        llama_token_data * data;
        size_t size;
        int64_t selected; // this is the index in the data array (i.e. not the token id)
        bool sorted;      // note: do not assume the data is sorted - always check this flag
    } llama_token_data_array;

    typedef bool (*llama_progress_callback)(float progress, void * user_data);

    // Input data for llama_encode/llama_decode
    // A llama_batch object can contain input about one or many sequences
    // The provided arrays (i.e. token, embd, pos, etc.) must have size of n_tokens
    //
    // - token  : the token ids of the input (used when embd is NULL)
    // - embd   : token embeddings (i.e. float vector of size n_embd) (used when token is NULL)
    // - pos    : the positions of the respective token in the sequence
    //            (if set to NULL, the token position will be tracked automatically by llama_encode/llama_decode)
    // - seq_id : the sequence to which the respective token belongs
    //            (if set to NULL, the sequence ID will be assumed to be 0)
    // - logits : if zero, the logits (and/or the embeddings) for the respective token will not be output
    //            (if set to NULL:
    //               - if embeddings: all tokens are output
    //               - if not:        only the last token is output
    //            )
    //
    // Embeddings batches with M-RoPE positions (n_pos_per_embd = 4, the layout of tools/mtmd/mtmd-helper.cpp): the 4th position dimension is unused by
    // the rotary embedding of every model that has one (the mrope sections end in 0 or the model ignores it). qwen4exp gives it a meaning: the kind of
    // placeholder token its n-gram layer hashes for these embeddings, as the reference hashes <|image_pad|> or <|video_pad|> there.
    //
    enum { LLAMA_POS_KIND_IMAGE = 0, LLAMA_POS_KIND_VIDEO = 1 };

    // [DEPRECATED] use llama_batch_ext instead
    typedef struct llama_batch {
        int32_t n_tokens;

        llama_token  *  token;
        float        *  embd;
        llama_pos    *  pos;
        int32_t      *  n_seq_id;
        llama_seq_id ** seq_id;
        int8_t       *  logits;
    } llama_batch;

    enum llama_model_kv_override_type {
        LLAMA_KV_OVERRIDE_TYPE_INT,
        LLAMA_KV_OVERRIDE_TYPE_FLOAT,
        LLAMA_KV_OVERRIDE_TYPE_BOOL,
        LLAMA_KV_OVERRIDE_TYPE_STR,
    };

    enum llama_model_meta_key {
        LLAMA_MODEL_META_KEY_SAMPLING_SEQUENCE,
        LLAMA_MODEL_META_KEY_SAMPLING_TOP_K,
        LLAMA_MODEL_META_KEY_SAMPLING_TOP_P,
        LLAMA_MODEL_META_KEY_SAMPLING_MIN_P,
        LLAMA_MODEL_META_KEY_SAMPLING_XTC_PROBABILITY,
        LLAMA_MODEL_META_KEY_SAMPLING_XTC_THRESHOLD,
        LLAMA_MODEL_META_KEY_SAMPLING_TEMP,
        LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_LAST_N,
        LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_REPEAT,
        LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT,
        LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_TAU,
        LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_ETA,
    };

    enum llama_process_type {
        LLAMA_PROCESS_TYPE_ENCODE,
        LLAMA_PROCESS_TYPE_DECODE,
    };

    struct llama_model_kv_override {
        enum llama_model_kv_override_type tag;

        char key[128];

        union {
            int64_t val_i64;
            double  val_f64;
            bool    val_bool;
            char    val_str[128];
        };
    };

    struct llama_model_tensor_buft_override {
        const char * pattern;
        ggml_backend_buffer_type_t buft;
    };

    // Memory-mapped model loading mode. Values are chosen so that legacy callers
    // passing a plain bool still compile and keep their meaning: false -> OFF,
    // true -> ON. AUTO is the new default: mmap unless a device in the model's
    // device list reports no mmap_support (e.g. an integrated GPU, where mmap
    // duplicates the model in unified memory).
    enum llama_mmap_mode {
        LLAMA_MMAP_AUTO = -1, // mmap unless a device lacks mmap_support
        LLAMA_MMAP_OFF  =  0, // never mmap (== old `use_mmap = false`)
        LLAMA_MMAP_ON   =  1, // always mmap (== old `use_mmap = true`)
    };

    struct llama_model_params {
        // NULL-terminated list of devices to use for offloading (if NULL, all available devices are used)
        ggml_backend_dev_t * devices;

        // NULL-terminated list of buffer types to use for tensors that match a pattern
        const struct llama_model_tensor_buft_override * tensor_buft_overrides;

        int32_t n_gpu_layers; // number of layers to store in VRAM, a negative value means all layers
        enum llama_split_mode split_mode; // how to split the model across multiple GPUs
        enum llama_load_mode  load_mode;  // how to load the model

        enum llama_lazy_mode lazy_mode; // on-demand reading of tensors marked by the arch

        // the GPU that is used for the entire model when split_mode is LLAMA_SPLIT_MODE_NONE
        int32_t main_gpu;

        // proportion of the model (layers or rows) to offload to each GPU, size: llama_max_devices()
        const float * tensor_split;

        // Called with a progress value between 0.0 and 1.0. Pass NULL to disable.
        // If the provided progress_callback returns true, model loading continues.
        // If it returns false, model loading is immediately aborted.
        llama_progress_callback progress_callback;

        // context pointer passed to the progress callback
        void * progress_callback_user_data;

        // override key-value pairs of the model meta data
        const struct llama_model_kv_override * kv_overrides;

        // Keep the booleans together to avoid misalignment during copy-by-value.
        bool vocab_only;      // only load the vocabulary, no weights
        bool check_tensors;   // validate model tensor data
        bool use_extra_bufts; // use extra buffer types (used for weight repacking)
        bool no_host;         // bypass host buffer allowing extra buffers to be used
        bool no_alloc;        // only load metadata and simulate memory allocations
        bool load_mtp;        // whether to load MTP layers
        bool mmap_lazy;       // mmap without prefetch: a page of a weight is read only when something touches it (base-weight ZeRO-3 touches only the slice of each weight a rank owns)
        bool zero3_shard_load; // base-weight ZeRO-3 on a device (n_gpu_layers > 0): the weights the trainer trains stay a host mapping instead of being uploaded whole; llama_opt_set_zero then uploads only this rank's slice of each (needs load_mode mmap, llama and granite only)

        // Tensor parallelism (glm-dsa only): NULL = off. Points at a tp_model_config (src/llama-tp-ops.h); only read
        // while the model loads, except for the tp_comm it names, which must outlive the model.
        void * tp;

        // Expert parallelism (training only, see docs/expert-parallel-training.md): NULL = off. Points at an ep_model_config (src/llama-ep.h); only read while the
        // model loads. The routed expert stacks of this rank are loaded, every other tensor is replicated. Mutually exclusive with `tp`.
        void * ep;

        // DynaExq async FP8/F16 hot-expert promotion (dynaexq_budget_gb <= 0.0 = off):
        // Keeps all experts resident at 1-bit/low-bit in VRAM while asynchronously promoting hot + Super Experts
        // from pinned Host-RAM (loaded from dynaexq_hp_gguf_path) into spare VRAM on a background CUDA stream.
        double       dynaexq_budget_gb;     // VRAM hot-cache budget in GiB (<= 0.0 = disabled)
        const char * dynaexq_hp_gguf_path;  // donor GGUF (F16/BF16/Q8_0/Q4_K) for host-RAM high-precision experts
        int32_t      dynaexq_hp_dtype;      // 0 = FP8_E4M3 (default), 3 = F16
        int32_t      dynaexq_promote_top_k; // max uncached experts enqueued per token/layer (default 4)
        float        dynaexq_ewma_alpha;    // EWMA routing heat alpha (default 0.05)
    };

    struct llama_sampler_seq_config {
        llama_seq_id           seq_id;
        struct llama_sampler * sampler;
    };

    // NOTE: changing the default values of parameters marked as [EXPERIMENTAL] may cause crashes or incorrect results in certain configurations
    //       https://github.com/ggml-org/llama.cpp/pull/7544
    struct llama_context_params {
        uint32_t n_ctx;                 // text context, 0 = from model
        uint32_t n_batch;               // logical maximum batch size that can be submitted to llama_decode
        uint32_t n_ubatch;              // physical maximum batch size
        uint32_t n_seq_max;             // max number of sequences (i.e. distinct states for recurrent models)
        uint32_t n_rs_seq;              // number of recurrent-state snapshots per seq for rollback (0 = no rollback) [EXPERIMENTAL]
        uint32_t n_outputs_max;         // max outputs in a ubatch (0 = n_batch)
        uint32_t n_outputs_max_per_seq; // max outputs per sequence (0 = n_outputs_max)
        int32_t  n_threads;             // number of threads to use for generation
        int32_t  n_threads_batch;       // number of threads to use for batch processing

        enum llama_context_type      ctx_type;          // set the context type (e.g. MTP)
        enum llama_rope_scaling_type rope_scaling_type; // RoPE scaling type, from `enum llama_rope_scaling_type`
        enum llama_pooling_type      pooling_type;      // whether to pool (sum) embedding results by sequence id
        enum llama_attention_type    attention_type;    // attention type to use for embeddings
        enum llama_flash_attn_type   flash_attn_type;   // when to enable Flash Attention

        // ref: https://github.com/ggml-org/llama.cpp/pull/2054
        float    rope_freq_base;   // RoPE base frequency, 0 = from model
        float    rope_freq_scale;  // RoPE frequency scaling factor, 0 = from model
        float    yarn_ext_factor;  // YaRN extrapolation mix factor, negative = from model
        float    yarn_attn_factor; // YaRN magnitude scaling factor
        float    yarn_beta_fast;   // YaRN low correction dim
        float    yarn_beta_slow;   // YaRN high correction dim
        uint32_t yarn_orig_ctx;    // YaRN original context size

        ggml_backend_sched_eval_callback cb_eval;
        void * cb_eval_user_data;

        enum ggml_type type_k; // data type for K cache [EXPERIMENTAL]
        enum ggml_type type_v; // data type for V cache [EXPERIMENTAL]

        size_t moe_cache_size;      // device cache in bytes for the experts kept in host memory, split among the devices like the layers, 0 = disabled [EXPERIMENTAL]
        float  moe_cache_cpu_share; // share of the MoE cache misses computed on the CPU instead of uploaded, 0 = all uploaded [EXPERIMENTAL]

        // Abort callback
        // if it returns true, execution of llama_decode() will be aborted
        // currently works only with CPU execution
        ggml_abort_callback abort_callback;
        void *              abort_callback_data;

        // Phase 0 oracle retrieval: when > 0, replace full attention with
        // top-k attention on global (non-SWA) layers - keep only the K key
        // positions with the largest pre-softmax scores per query, mask the
        // rest to -inf. Forces explicit (non-FA) softmax path on global
        // layers. 0 = disabled (default).
        int32_t attn_topk_global;
        float   attn_topk_ratio; // adaptive top-K: K_eff = max(attn_topk_global, n_kv * ratio). 0 = disabled.

        // Keep the booleans together and at the end of the struct to avoid misalignment during copy-by-value.
        bool embeddings;  // if true, extract embeddings (together with logits, except for a pooling type other than NONE)
        bool offload_kqv; // offload the KQV ops (including the KV cache) to GPU
        bool no_perf;     // measure performance timings
        bool op_offload;  // offload host tensor operations to device
        bool swa_full;    // use full-size SWA cache (https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055)
                          // NOTE: setting to false when n_seq_max > 1 can cause bad performance in some cases
                          //       ref: https://github.com/ggml-org/llama.cpp/pull/13845#issuecomment-2924800573
        bool kv_unified;  // use a unified buffer across the input sequences when computing the attention
                          // try to disable when n_seq_max > 1 for improved performance when the sequences do not share a large prefix
                          // ref: https://github.com/ggml-org/llama.cpp/pull/14363

        // [EXPERIMENTAL]
        // backend sampler chain configuration (make sure the caller keeps the sampler chains alive)
        // note: the samplers must be sampler chains (i.e. use llama_sampler_chain_init)
        struct llama_sampler_seq_config * samplers;
        size_t                            n_samplers;
        // a source/target/parent context
        // can be utilized in various ways, for example by sharing results or llama_memory between 2 contexts
        struct llama_context * ctx_other;

        // speculative decoding: number of draft tokens the memory can roll back with seq_rm without re-decoding (recurrent
        // state snapshot rows; currently glm-dsa and zaya only, ignored elsewhere). 0 = disabled (default).
        uint32_t n_spec_rollback;
        // tensor parallelism (glm-dsa): build prefill ubatches (>= 128 tokens) as two half-batches whose all-reduces overlap the
        // other half's compute. Rank 0's value is authoritative (it travels in the bring-up parameters). Default off.
        bool tp_split_ubatch;
        // cross-loop KV cache compression mode for looped architectures (enum llama_loop_kv_mode:
        // 0 = NONE (default), 1 = RESIDUAL_2BIT, 2 = LOOP_VQ).
        int32_t loop_kv_mode;

        // Extreme KV-cache compression options (OSCAR / TurboQuant / DuoAttention / 2KB Token)
        // Path pointers are borrowed during llama_init_from_model() and copied into the context.
        int32_t      kv_sink;             // exact FP16 sink tokens (-1 = auto 4 for compressed KV/2KB, 0 = disabled)
        int32_t      kv_recent;           // exact FP16 recent tokens (-1 = auto 64 for compressed KV/2KB, 0 = disabled)
        const char * oscar_rot_path;      // path to calibrated .oscar per-layer orthogonal rotations
        const char * duo_attn_mask_path;  // path to DuoAttention .json per-head retrieval scores
        int32_t      duo_sink;            // DuoAttention streaming head sink tokens (default: 4)
        int32_t      duo_window;          // DuoAttention streaming head local window (default: 128)
        const char * kv_2kb_adapter_path; // path to 2KB Token .2kb cross-layer shared cache adapter
    };

    struct llama_model_tensor_override {
        const char * pattern;
        enum ggml_type type;
    };

    struct llama_model_imatrix_data {
        const char * name;
        const float * data;
        size_t size;
    };

    struct llama_model_probe_data {
        const char *   name;
        enum ggml_type type;
        double         dkl;
    };

    // model quantization parameters
    typedef struct llama_model_quantize_params {
        int32_t nthread;                                            // number of threads to use for quantizing, if <=0 will use std::thread::hardware_concurrency()
        enum llama_ftype ftype;                                     // quantize to this llama_ftype
        enum ggml_type output_tensor_type;                          // output tensor type
        enum ggml_type token_embedding_type;                        // token embeddings tensor type
        bool allow_requantize;                                      // allow quantizing non-f32/f16 tensors
        bool quantize_output_tensor;                                // quantize output.weight
        bool only_copy;                                             // only copy tensors - ftype, allow_requantize and quantize_output_tensor are ignored
        bool pure;                                                  // quantize all tensors to the default type
        bool keep_split;                                            // quantize to the same number of shards
        bool dry_run;                                               // calculate and show the final quantization size without performing quantization
        bool hadamard;                                              // apply Hadamard rotation before quantization (TurboQuant)
        const struct llama_model_imatrix_data * imatrix;            // pointer to importance matrix data
        const struct llama_model_kv_override * kv_overrides;        // pointer to kv overrides
        const struct llama_model_tensor_override * tt_overrides;    // pointer to tensor overrides
        const int32_t * prune_layers;                               // pointer to layer indices to prune
        size_t max_buf_size;                                        // max bytes of tensor rows kept in memory at once, 0 = default (8 GiB)
        const struct llama_model_imatrix_data * activations;        // pointer to activations data
        const struct llama_model_imatrix_data * statistics;         // pointer to statistics data
        const char * const * stats_schema;                          // pointer to statistics schema names
        float target_bpw;                                           // target bits per weight (bpw)
        int64_t target_size;                                        // target file size in bytes
        const char * state_file;                                    // pointer to bpw state file
        const enum ggml_type * target_exclude;                      // pointer to excluded GGML_TYPEs
        ggml_abort_callback abort_callback;                         // callback to abort quantization
        void * abort_callback_data;                                 // pointer to user data for abort_callback
        const struct llama_model_probe_data * dkl_probes;           // pointer to delta-KL
    } llama_model_quantize_params;

    typedef struct llama_logit_bias {
        llama_token token;
        float bias;
    } llama_logit_bias;

    typedef struct llama_sampler_chain_params {
        bool no_perf; // whether to measure performance timings
    } llama_sampler_chain_params;

    // used in chat template
    typedef struct llama_chat_message {
        const char * role;
        const char * content;
    } llama_chat_message;

    // lora adapter
    struct llama_adapter_lora;

    LLAMA_API const char * llama_version(void);

    // Helpers for getting default parameters
    // TODO: update API to start accepting pointers to params structs (https://github.com/ggml-org/llama.cpp/discussions/9172)
    LLAMA_API struct llama_model_params          llama_model_default_params(void);
    LLAMA_API struct llama_context_params        llama_context_default_params(void);
    LLAMA_API struct llama_sampler_chain_params  llama_sampler_chain_default_params(void);
    LLAMA_API struct llama_model_quantize_params llama_model_quantize_default_params(void);

    // Initialize the llama + ggml backend
    // Call once at the start of the program
    LLAMA_API void llama_backend_init(void);

    // Call once at the end of the program - currently only used for MPI
    LLAMA_API void llama_backend_free(void);

    // Optional: enable numa optimizations
    // TODO: deprecate and make part of llama_backend_init()
    LLAMA_API void llama_numa_init(enum ggml_numa_strategy numa);

    // Optional: an auto threadpool gets created in ggml if not passed explicitly
    LLAMA_API void llama_attach_threadpool(
            struct llama_context * ctx,
               ggml_threadpool_t   threadpool,
               ggml_threadpool_t   threadpool_batch);

    LLAMA_API void llama_detach_threadpool(struct llama_context * ctx);

    typedef void (*llama_model_set_tensor_data_t)(struct ggml_tensor * tensor, void * userdata);

    // Create a new model from GGUF metadata as well as a function to set the tensor data
    //   - tensors are created as GGML_TYPE_F32 by default,
    //     override by adding a tensor with the same name but a different name to the context
    LLAMA_API struct llama_model * llama_model_init_from_user(
                    struct gguf_context * metadata,
          llama_model_set_tensor_data_t   set_tensor_data,    // function to initialize tensor data with
                                   void * set_tensor_data_ud, // userdata for function
              struct llama_model_params   params);

    // Load a model from a file
    // If the file is split into multiple parts, the file name must follow this pattern: <name>-%05d-of-%05d.gguf
    // If the split file name does not follow this pattern, use llama_model_load_from_splits
    LLAMA_API struct llama_model * llama_model_load_from_file(
                             const char * path_model,
              struct llama_model_params   params);

    // Load a model from an open FILE pointer
    // The GGUF is read from the current position, so it can be embedded in a larger file
    // mmap needs the GGUF data section at a file offset to be aligned to the CPU tensor alignment (32 bytes)
    LLAMA_API struct llama_model * llama_model_load_from_file_ptr(
                                   FILE * file,
              struct llama_model_params   params);

    // Load a model from multiple splits (support custom naming scheme)
    // The paths must be in the correct order
    LLAMA_API struct llama_model * llama_model_load_from_splits(
                             const char ** paths,
                                 size_t    n_paths,
              struct llama_model_params    params);

    LLAMA_API void llama_model_save_to_file(
            const struct llama_model * model,
                        const char * path_model);

    LLAMA_API void llama_model_free(struct llama_model * model);

    LLAMA_API struct llama_context * llama_init_from_model(
                     struct llama_model * model,
            struct llama_context_params   params);

    // Frees all allocated memory
    LLAMA_API void llama_free(struct llama_context * ctx);

    LLAMA_API int64_t llama_time_us(void);

    LLAMA_API size_t llama_max_devices(void);
    LLAMA_API size_t llama_max_parallel_sequences(void);
    LLAMA_API size_t llama_max_tensor_buft_overrides(void);

    LLAMA_API bool llama_supports_mmap       (void);
    LLAMA_API bool llama_supports_mlock      (void);
    LLAMA_API bool llama_supports_gpu_offload(void);
    LLAMA_API bool llama_supports_rpc        (void);

    // NOTE: After creating a llama_context, it is recommended to query the actual values using these functions
    //       In some cases the requested values via llama_context_params may differ from the actual values used by the context
    //       ref: https://github.com/ggml-org/llama.cpp/pull/17046#discussion_r2503085732
    LLAMA_API uint32_t llama_n_ctx      (const struct llama_context * ctx);
    LLAMA_API uint32_t llama_n_ctx_seq  (const struct llama_context * ctx);
    LLAMA_API uint32_t llama_n_batch    (const struct llama_context * ctx);
    LLAMA_API uint32_t llama_n_ubatch   (const struct llama_context * ctx);
    LLAMA_API uint32_t llama_n_seq_max  (const struct llama_context * ctx);
    LLAMA_API uint32_t llama_n_rs_seq   (const struct llama_context * ctx);

    LLAMA_API const struct llama_model * llama_get_model   (const struct llama_context * ctx);
    LLAMA_API           llama_memory_t   llama_get_memory  (const struct llama_context * ctx);
    LLAMA_API  enum llama_pooling_type   llama_pooling_type(const struct llama_context * ctx); // TODO: rename to llama_get_pooling_type

    LLAMA_API const struct llama_vocab * llama_model_get_vocab(const struct llama_model * model);
    LLAMA_API enum llama_rope_type       llama_model_rope_type(const struct llama_model * model);

    LLAMA_API int32_t llama_model_n_ctx_train  (const struct llama_model * model);
    LLAMA_API int32_t llama_model_n_embd       (const struct llama_model * model);
    LLAMA_API int32_t llama_model_n_embd_inp   (const struct llama_model * model);
    LLAMA_API int32_t llama_model_n_embd_out   (const struct llama_model * model);
    // row width of the NextN/MTP hidden state, see llama_get_embeddings_nextn()
    LLAMA_API int32_t llama_model_n_embd_nextn (const struct llama_model * model);
    LLAMA_API int32_t llama_model_n_layer      (const struct llama_model * model);
    LLAMA_API int32_t llama_model_n_layer_nextn(const struct llama_model * model);
    LLAMA_API int32_t llama_model_n_layer_swa  (const struct llama_model * model);
    LLAMA_API int32_t llama_model_n_head       (const struct llama_model * model);
    LLAMA_API int32_t llama_model_n_head_kv    (const struct llama_model * model);
    LLAMA_API int32_t llama_model_n_swa        (const struct llama_model * model);
    LLAMA_API int32_t llama_model_n_embd_head_k(const struct llama_model * model);
    LLAMA_API bool    llama_model_is_swa       (const struct llama_model * model, int32_t il);
    LLAMA_API bool    llama_model_has_kv       (const struct llama_model * model, int32_t il);

    // Query aggregate DynaExq telemetry for a loaded model as JSON. Returns false if DynaExq is disabled.
    LLAMA_API bool llama_model_dynaexq_stats_json(
            const struct llama_model * model,
            char                     * buf,
            size_t                     buf_size);

    // Set sketch attention projection weights on a model layer (Phase 2 learned top-K).
    // wq: [n_embd_head_k, d_sketch, n_head],  wk: [n_embd_head_k, d_sketch, n_head_kv]
    // The tensors must outlive the model. Pass nullptr to clear.
    LLAMA_API void llama_model_set_sketch_attn(
            struct llama_model * model,
            int32_t il,
            struct ggml_tensor * wq,
            struct ggml_tensor * wk);

    // Returns the buffer type the model uses for layer `il`'s weights, or
    // NULL if it can't be determined. Used by sidecars (e.g. the sketch
    // attention weights) to allocate parallel tensors on the same device
    // so the scheduler doesn't split the graph at every per-ubatch use.
    LLAMA_API ggml_backend_buffer_type_t llama_model_select_buft(
            const struct llama_model * model, int32_t il);

    // Get the model's RoPE frequency scaling factor
    LLAMA_API float llama_model_rope_freq_scale_train(const struct llama_model * model);

    // Returns the number of classifier outputs (only valid for classifier models)
    // Undefined behavior for non-classifier models
    LLAMA_API uint32_t llama_model_n_cls_out(const struct llama_model * model);

    // Returns label of classifier output by index (<n_cls_out). Returns nullptr if no label provided
    LLAMA_API const char * llama_model_cls_label(const struct llama_model * model, uint32_t i);

    LLAMA_API enum llama_vocab_type llama_vocab_type(const struct llama_vocab * vocab);

    LLAMA_API int32_t llama_vocab_n_tokens(const struct llama_vocab * vocab);

    // Functions to access the model's GGUF metadata scalar values
    // - The functions return the length of the string on success, or -1 on failure
    // - The output string is always null-terminated and cleared on failure
    // - When retrieving a string, an extra byte must be allocated to account for the null terminator
    // - GGUF array values are not supported by these functions

    // Get metadata value as a string by key name
    LLAMA_API int32_t llama_model_meta_val_str(const struct llama_model * model, const char * key, char * buf, size_t buf_size);

    // Get the number of metadata key/value pairs
    LLAMA_API int32_t llama_model_meta_count(const struct llama_model * model);

    // Get sampling metadata key name. Returns nullptr if the key is invalid
    LLAMA_API const char * llama_model_meta_key_str(enum llama_model_meta_key key);

    // Get metadata key name by index
    LLAMA_API int32_t llama_model_meta_key_by_index(const struct llama_model * model, int32_t i, char * buf, size_t buf_size);

    // Get metadata value as a string by index
    LLAMA_API int32_t llama_model_meta_val_str_by_index(const struct llama_model * model, int32_t i, char * buf, size_t buf_size);

    // GGUF metadata arrays of strings
    // currently, only these keys are support:
    // - tokenizer.tts_dicts
    // - tokenizer.tts_dict.*

    // Get the number of elements, or -1 if there is no such array
    LLAMA_API int32_t llama_model_meta_arr_n(const struct llama_model * model, const char * key);

    // Get element i, owned by the model; nullptr if not found
    LLAMA_API const char * llama_model_meta_arr_str(const struct llama_model * model, const char * key, int32_t i);

    // Get a string describing the model type
    LLAMA_API int32_t llama_model_desc(const struct llama_model * model, char * buf, size_t buf_size);

    // Get the model file type (quantization), e.g. LLAMA_FTYPE_MOSTLY_Q8_0
    LLAMA_API enum llama_ftype llama_model_ftype(const struct llama_model * model);

    // Returns the total size of all the tensors in the model in bytes
    LLAMA_API uint64_t llama_model_size(const struct llama_model * model);

    // Get the default chat template. Returns nullptr if not available
    // If name is NULL, returns the default chat template
    LLAMA_API const char * llama_model_chat_template(const struct llama_model * model, const char * name);

    // Returns the total number of parameters in the model
    LLAMA_API uint64_t llama_model_n_params(const struct llama_model * model);

    // Returns true if the model contains an encoder that requires llama_encode() call
    LLAMA_API bool llama_model_has_encoder(const struct llama_model * model);

    // Returns true if the model contains a decoder that requires llama_decode() call
    LLAMA_API bool llama_model_has_decoder(const struct llama_model * model);

    // For encoder-decoder models, this function returns id of the token that must be provided
    // to the decoder to start generating output sequence. For other models, it returns -1.
    LLAMA_API llama_token llama_model_decoder_start_token(const struct llama_model * model);

    // Returns true if the model is recurrent (like Mamba, RWKV, etc.)
    LLAMA_API bool llama_model_is_recurrent(const struct llama_model * model);

    // Returns true if the model is hybrid (like Jamba, Granite, etc.)
    LLAMA_API bool llama_model_is_hybrid(const struct llama_model * model);

    // Returns true if the model is diffusion-based (like LLaDA, Dream, etc.)
    LLAMA_API bool llama_model_is_diffusion(const struct llama_model * model);

    // Returns true if the model is a glm-dsa MTP-only model (NextN layer(s) only, no trunk; convert_hf_to_gguf.py --mtp-only)
    LLAMA_API bool llama_model_is_mtp_only(const struct llama_model * model);

    // Returns 0 on success
    LLAMA_API uint32_t llama_model_quantize(
            const char * fname_inp,
            const char * fname_out,
            const llama_model_quantize_params * params);

    //
    // NextN / speculative draft model queries
    //

    // the DFlash variant the model loader picked from the head of the draft
    LLAMA_API enum llama_dflash_variant llama_model_dflash_variant(const struct llama_model * model);

    // DFlash2 selector: number of candidate tokens the draft keeps per block position from its logits
    // (the packed lattice also holds the top_k x top_k pairwise transition scores); 0 if the model has no selector head
    LLAMA_API int32_t llama_model_dflash_selector_top_k(const struct llama_model * model);

    // returns pointer to the target-model layer indices
    LLAMA_API const int32_t * llama_model_target_layer_ids  (const struct llama_model * model);
    // returns the number of extracted layers from target model
    LLAMA_API uint32_t        llama_model_target_layer_ids_n(const struct llama_model * model);

    // Attach a GPU-resident EAGLE-4 low-rank LM head (U: [d_model, rank], V: [rank_padded, n_vocab])
    // to a DFlash / DFlash2 / DFlare / DSpark draft model.
    // u_dtype: 0=F32, 1=F16; v_dtype: 0=F32, 1=F16, 2=Q8_0; top_k: 0=pure low-rank, >0=shortlist rerank.
    LLAMA_API bool llama_model_attach_lowrank_head(
            struct llama_model * model,
            const void         * u_data,
            int32_t              u_dtype,
            const void         * v_data,
            int32_t              v_dtype,
            int32_t              d_model,
            int32_t              rank,
            int32_t              n_vocab,
            int32_t              top_k);

    //
    // Adapters
    //

    // Load a LoRA adapter from file
    // The adapter is valid as long as the associated model is not freed
    LLAMA_API struct llama_adapter_lora * llama_adapter_lora_init(
            struct llama_model * model,
            const char * path_lora);

    // Load a LoRA adapter from an open FILE pointer, reading from its current position
    LLAMA_API struct llama_adapter_lora * llama_adapter_lora_init_from_file_ptr(
            struct llama_model * model,
            FILE * file);

    // Create new LoRA adapter with random initialization for training
    // target_modules: list of module name patterns to create LoRA for (NULL = all linear layers)
    // rank: LoRA rank (dimension of low-rank decomposition)
    // alpha: LoRA alpha scaling factor (if <= 0, defaults to rank)
    // buft: buffer type for LoRA tensor allocation (NULL = CPU). For training on GPU, pass the
    //        GPU buffer type to keep LoRA tensors on device and avoid CPU-GPU graph splits.
    // dtype of the A / B tensors of adapters created from now on (training): GGML_TYPE_F32 (default), GGML_TYPE_BF16 or GGML_TYPE_F16.
    // Pair with llama_opt_params::train_low_precision and master_weights (docs/training-optimizers.md).
    LLAMA_API void llama_adapter_lora_set_train_dtype(enum ggml_type type);
    LLAMA_API enum ggml_type llama_adapter_lora_get_train_dtype(void);

    LLAMA_API struct llama_adapter_lora * llama_adapter_lora_create(
            struct llama_model * model,
            int rank,
            float alpha,
            const char ** target_modules,
            int n_target_modules,
            ggml_backend_buffer_type_t buft);

    // Same, with every A/B pair placed in the buffer type of its base tensor: on a model split over several devices (layers on different GPUs) each pair sits on the
    // device of its layer, so no LoRA input crosses devices and the optimizer state of the pair lives there too.
    LLAMA_API struct llama_adapter_lora * llama_adapter_lora_create_on_devices(
            struct llama_model * model,
            int rank,
            float alpha,
            const char ** target_modules,
            int n_target_modules);

    // CRC32C of the adapter's A / B bytes in name order (a fingerprint to compare adapters across processes and runs)
    LLAMA_API uint32_t llama_adapter_lora_crc32c(const struct llama_adapter_lora * adapter);

    // Save trained LoRA adapter weights to GGUF file
    // model is needed to write general.architecture metadata required for loading
    // Returns true on success, false on failure
    LLAMA_API bool llama_adapter_lora_save(
            const struct llama_adapter_lora * adapter,
            const struct llama_model * model,
            const char * path);

    // Copy the values of a FULL adapter file (a plain LoRA GGUF written by llama_adapter_lora_save or by the tensor-parallel trainer) into an adapter made by
    // llama_adapter_lora_create*: every A / B pair of `adapter` must be in the file with the same shape (the same model, rank and targets). On failure returns
    // false and writes the reason to err. Used to start two runs (single process and tensor parallel) from the same initial adapter.
    LLAMA_API bool llama_adapter_lora_load_values(struct llama_adapter_lora * adapter, const char * path, char * err, size_t err_size);
    // Functions to access the adapter's GGUF metadata scalar values
    // - The functions return the length of the string on success, or -1 on failure
    // - The output string is always null-terminated and cleared on failure
    // - When retrieving a string, an extra byte must be allocated to account for the null terminator
    // - GGUF array values are not supported by these functions

    // Get metadata value as a string by key name
    LLAMA_API int32_t llama_adapter_meta_val_str(const struct llama_adapter_lora * adapter, const char * key, char * buf, size_t buf_size);

    // Get the number of metadata key/value pairs
    LLAMA_API int32_t llama_adapter_meta_count(const struct llama_adapter_lora * adapter);

    // Get metadata key name by index
    LLAMA_API int32_t llama_adapter_meta_key_by_index(const struct llama_adapter_lora * adapter, int32_t i, char * buf, size_t buf_size);

    // Get metadata value as a string by index
    LLAMA_API int32_t llama_adapter_meta_val_str_by_index(const struct llama_adapter_lora * adapter, int32_t i, char * buf, size_t buf_size);

    // Manually free a LoRA adapter
    // NOTE: loaded adapters that are not manually freed will be freed when the associated model is deleted
    LLAMA_API void llama_adapter_lora_free(struct llama_adapter_lora * adapter);

    // Get the invocation tokens if the current lora is an alora
    LLAMA_API uint64_t            llama_adapter_get_alora_n_invocation_tokens(const struct llama_adapter_lora * adapter);
    LLAMA_API const llama_token * llama_adapter_get_alora_invocation_tokens  (const struct llama_adapter_lora * adapter);

    // The following functions operate on a llama_context, hence the naming: llama_verb_...

    // Set LoRa adapters on the context. Will only modify if the adapters currently in context are different.
    LLAMA_API int32_t llama_set_adapters_lora(
            struct llama_context * ctx,
            struct llama_adapter_lora ** adapters,
            size_t n_adapters,
            float * scales);

    // Apply a loaded control vector to a llama_context, or if data is NULL, clear
    // the currently loaded vector.
    // n_embd should be the size of a single layer's control, and data should point
    // to an n_embd x n_layers buffer starting from layer 1.
    // il_start and il_end are the layer range the vector should apply to (both inclusive)
    // See llama_control_vector_load in common to load a control vector.
    LLAMA_API int32_t llama_set_adapter_cvec(
            struct llama_context * ctx,
                     const float * data,
                          size_t   len,
                         int32_t   n_embd,
                         int32_t   il_start,
                         int32_t   il_end);

    //
    // Memory
    //

    // Clear the memory contents
    // If data == true, the data buffers will also be cleared together with the metadata
    LLAMA_API void llama_memory_clear(
            llama_memory_t mem,
                      bool data);

    // Removes all tokens that belong to the specified sequence and have positions in [p0, p1)
    // Returns false if a partial sequence cannot be removed. Removing a whole sequence never fails
    // seq_id < 0 : match any sequence [TAG_LLAMA_SEQ_ID_NEG]
    // p0 < 0     : [0,  p1]
    // p1 < 0     : [p0, inf)
    LLAMA_API bool llama_memory_seq_rm(
            llama_memory_t mem,
              llama_seq_id seq_id,
                 llama_pos p0,
                 llama_pos p1);

    // Several tail removals in ONE call: entry i is llama_memory_seq_rm(mem, seq[i], p0[i], p1[i]), n <= 32 entries applied in order. Returns a bit mask, bit i set when
    // entry i was accepted. Under tensor parallelism this is ONE lockstep command (one round trip for any number of sequences, for the per-step rollbacks of a batch of
    // sequences); the command's result carries the per-entry verdicts AND the position range every listed sequence ends up with on each rank, so a rank whose state
    // diverged (even with the same verdicts) is named and the group aborts. 0 and a dead group when the group fails.
    LLAMA_API uint32_t llama_memory_seq_rm_multi(
            llama_memory_t mem,
      const llama_seq_id * seq_id,
         const llama_pos * p0,
         const llama_pos * p1,
                      uint32_t   n);

    // Copy all tokens that belong to the specified sequence to another sequence
    // p0 < 0 : [0,  p1]
    // p1 < 0 : [p0, inf)
    LLAMA_API void llama_memory_seq_cp(
            llama_memory_t mem,
              llama_seq_id seq_id_src,
              llama_seq_id seq_id_dst,
                 llama_pos p0,
                 llama_pos p1);

    // The shared-prefix pool's restore (Task 28, deepseek4): the prefix [0, p) of src becomes the state of the EMPTY sequence dst, so a new request whose prompt starts with
    // those p tokens prefills only the rest. Never aborts: false (nothing changed) when the memory cannot do it exactly (see llama-memory-dsv4.h: dst not empty, p above the
    // live tokens of src or below llama_memory_seq_min_truncate_pos(src), a poisoned slot) or the memory has no such restore. Under tensor parallelism it is ONE
    // lockstep command (a few bytes on the wire): every rank copies its own replicated state locally, no state crosses the network; a rank that disagrees is fatal.
    LLAMA_API bool llama_memory_seq_cp_prefix(
            llama_memory_t mem,
              llama_seq_id seq_id_src,
              llama_seq_id seq_id_dst,
                 llama_pos p);

    // Removes all tokens that do not belong to the specified sequence
    LLAMA_API void llama_memory_seq_keep(
            llama_memory_t mem,
              llama_seq_id seq_id);

    // Adds relative position "delta" to all tokens that belong to the specified sequence and have positions in [p0, p1)
    // p0 < 0 : [0,  p1]
    // p1 < 0 : [p0, inf)
    LLAMA_API void llama_memory_seq_add(
            llama_memory_t mem,
              llama_seq_id seq_id,
                 llama_pos p0,
                 llama_pos p1,
                 llama_pos delta);

    // Integer division of the positions by factor of `d > 1`
    // p0 < 0 : [0,  p1]
    // p1 < 0 : [p0, inf)
    LLAMA_API void llama_memory_seq_div(
            llama_memory_t mem,
              llama_seq_id seq_id,
                 llama_pos p0,
                 llama_pos p1,
                       int d);

    // Returns the smallest position present in the memory for the specified sequence
    // This is typically non-zero only for SWA caches
    // Note that all positions in the range [pos_min, pos_max] are guaranteed to be present in the memory
    // Return -1 if the sequence is empty
    LLAMA_API llama_pos llama_memory_seq_pos_min(
            llama_memory_t mem,
              llama_seq_id seq_id);

    // Returns the lowest position p0 for which llama_memory_seq_rm(mem, seq_id, p0, -1) is exact now (every position at or above it is exact too).
    // 0 for an ordinary KV cache (any truncation is exact). deepseek4: its rings only roll back by the rollback capacity (see llama-memory-dsv4.h): a prefix
    // reuse that diverges below this position must restore a state checkpoint or reprocess.
    LLAMA_API llama_pos llama_memory_seq_min_truncate_pos(
            llama_memory_t mem,
              llama_seq_id seq_id);

    // Returns the largest position present in the memory for the specified sequence
    // Note that all positions in the range [pos_min, pos_max] are guaranteed to be present in the memory
    // Return -1 if the sequence is empty
    LLAMA_API llama_pos llama_memory_seq_pos_max(
            llama_memory_t mem,
              llama_seq_id seq_id);

    // Check if the memory supports shifting
    LLAMA_API bool llama_memory_can_shift(llama_memory_t mem);

    // Check if the memory supports checkpoint-based rollback for speculative decoding
    // This is used by recurrent/hybrid models that cannot do partial seq_rm
    LLAMA_API bool llama_memory_supports_checkpoint(llama_memory_t mem);

    // Number of trailing tokens of the last decoded ubatch that llama_memory_seq_rm(mem, seq, p0, -1) can roll back without a
    // checkpoint or re-decode (recurrent state snapshot rows, llama_context_params::n_spec_rollback; glm-dsa). 0 = none.
    LLAMA_API int32_t llama_memory_spec_rollback_max(llama_memory_t mem);

    // true when that rollback is limited to a verify batch that is ALONE in its ubatch (recurrent snapshot rows: one sequence, 2 <= T <= n_spec + 1), so a caller
    // must not verify drafts of several slots in one batch (hybrid / recurrent memory)
    LLAMA_API bool llama_memory_spec_rollback_single_seq(llama_memory_t mem);

    // Save a checkpoint of the recurrent state for the given sequence
    // Returns an opaque handle that must be freed with llama_memory_checkpoint_free
    // Returns nullptr on failure
    LLAMA_API void * llama_memory_checkpoint_save(llama_memory_t mem, llama_seq_id seq_id);

    // Restore the recurrent state from a previously saved checkpoint
    // The checkpoint is consumed and freed by this call
    LLAMA_API void llama_memory_checkpoint_restore(llama_memory_t mem, void * checkpoint);

    // Free a checkpoint without restoring it
    LLAMA_API void llama_memory_checkpoint_free(void * checkpoint);

    // Remove tokens from attention (KV cache) layers only, without touching recurrent state
    // Used after checkpoint restore to roll back KV cache for hybrid models
    // Returns false if the memory type does not support this operation
    LLAMA_API bool llama_memory_seq_rm_attn_only(
            llama_memory_t mem,
              llama_seq_id seq_id,
                 llama_pos p0,
                 llama_pos p1);

    // Hybrid-CLS-v2 QSA / k-pool indexer memory controls
    // Returns model's indexer kpool size (e.g. 64 for Qwen4-35B-A3B, 0 if model has no k-pool indexer).
    LLAMA_API uint32_t llama_model_indexer_kpool(const struct llama_model * model);

    // Mask the given pool indices to -INFINITY in QSA attention for `seq_id` (0% ghosting on update_diff).
    // Returns true if the active memory supports native pool tombstoning (llama_memory_hybrid_idx), false otherwise.
    LLAMA_API bool llama_memory_tombstone_pools(
            llama_memory_t   mem,
            llama_seq_id     seq_id,
            const uint32_t * pool_indices,
            size_t           n_pools);

    // Clear all pool tombstones for `seq_id` (or all sequences when seq_id < 0).
    LLAMA_API void llama_memory_clear_pool_tombstones(
            llama_memory_t mem,
            llama_seq_id   seq_id);

    // Returns the number of active tombstoned pools for `seq_id`.
    LLAMA_API size_t llama_memory_get_pool_tombstone_count(
            llama_memory_t mem,
            llama_seq_id   seq_id);

    // Attach an HKV-L4 tiered KV store directory to a hybrid-idx memory (no-op returning false on other memories).
    LLAMA_API bool llama_memory_attach_hkv_l4(
            llama_memory_t mem,
            const char *   l4_dir,
            size_t         l2_budget_bytes);

    //
    // State / sessions
    //

    // Returns the *actual* size in bytes of the state
    // (logits, embedding and memory)
    // Only use when saving the state, not when restoring it, otherwise the size may be too small.
    LLAMA_API size_t llama_state_get_size(struct llama_context * ctx);

    // Copies the state to the specified destination address.
    // Destination needs to have allocated enough memory.
    // Returns the number of bytes copied
    LLAMA_API size_t llama_state_get_data(
            struct llama_context * ctx,
                         uint8_t * dst,
                          size_t   size);

    // Set the state reading from the specified address
    // Returns the number of bytes read
    LLAMA_API size_t llama_state_set_data(
            struct llama_context * ctx,
                   const uint8_t * src,
                          size_t   size);

    // Save/load session file
    LLAMA_API bool llama_state_load_file(
            struct llama_context * ctx,
                      const char * path_session,
                     llama_token * tokens_out,
                          size_t   n_token_capacity,
                          size_t * n_token_count_out);

    LLAMA_API bool llama_state_save_file(
            struct llama_context * ctx,
                      const char * path_session,
               const llama_token * tokens,
                          size_t   n_token_count);

    // Get the exact size needed to copy the state of a single sequence
    LLAMA_API size_t llama_state_seq_get_size(
            struct llama_context * ctx,
                    llama_seq_id   seq_id);

    // Copy the state of a single sequence into the specified buffer
    LLAMA_API size_t llama_state_seq_get_data(
            struct llama_context * ctx,
                         uint8_t * dst,
                          size_t   size,
                    llama_seq_id   seq_id);

    // Copy the sequence data (originally copied with `llama_state_seq_get_data`) into the specified sequence
    // Returns:
    //  - Positive: Ok
    //  - Zero: Failed to load
    LLAMA_API size_t llama_state_seq_set_data(
            struct llama_context * ctx,
                   const uint8_t * src,
                          size_t   size,
                    llama_seq_id   dest_seq_id);

    LLAMA_API size_t llama_state_seq_save_file(
            struct llama_context * ctx,
                      const char * filepath,
                    llama_seq_id   seq_id,
               const llama_token * tokens,
                          size_t   n_token_count);

    // If tokens_out is NULL, only the token count is reported through n_token_count_out and no state is loaded
    LLAMA_API size_t llama_state_seq_load_file(
            struct llama_context * ctx,
                      const char * filepath,
                    llama_seq_id   dest_seq_id,
                     llama_token * tokens_out,
                          size_t   n_token_capacity,
                          size_t * n_token_count_out);

#define LLAMA_STATE_SEQ_FLAGS_NONE 0

// for backwards-compat
#define LLAMA_STATE_SEQ_FLAGS_SWA_ONLY 1

// work only with partial states, such as SWA KV cache or recurrent cache (e.g. Mamba)
#define LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY 1

// Keeps the tensor data on device buffers (i.e. not accessible in host memory, but faster save/load).
// Getting the state for a seq_id with this flag invalidates all prior states gotten for that seq_id with this flag.
#define LLAMA_STATE_SEQ_FLAGS_ON_DEVICE 2

    typedef uint32_t llama_state_seq_flags;

    LLAMA_API size_t llama_state_seq_get_size_ext(
            struct llama_context * ctx,
                    llama_seq_id   seq_id,
           llama_state_seq_flags   flags);

    LLAMA_API size_t llama_state_seq_get_data_ext(
            struct llama_context * ctx,
                         uint8_t * dst,
                          size_t   size,
                    llama_seq_id   seq_id,
           llama_state_seq_flags   flags);

    LLAMA_API size_t llama_state_seq_set_data_ext(
            struct llama_context * ctx,
                   const uint8_t * src,
                          size_t   size,
                    llama_seq_id   dest_seq_id,
           llama_state_seq_flags   flags);

    //
    // Decoding
    //

    // Return batch for single sequence of tokens
    // The sequence ID will be fixed to 0
    // The position of the tokens will be tracked automatically by llama_decode
    //
    // NOTE: this is a helper function to facilitate transition to the new batch API - avoid using it
    //
    DEPRECATED(LLAMA_API struct llama_batch llama_batch_get_one(
                  llama_token * tokens,
                      int32_t   n_tokens),
            "use llama_batch_ext_init and llama_batch_ext_add_token instead");

    // Allocates a batch of tokens on the heap that can hold a maximum of n_tokens
    // Each token can be assigned up to n_seq_max sequence ids
    // The batch has to be freed with llama_batch_free()
    // If embd != 0, llama_batch.embd will be allocated with size of n_tokens * embd * sizeof(float)
    // Otherwise, llama_batch.token will be allocated to store n_tokens llama_token
    // The rest of the llama_batch members are allocated with size n_tokens
    // All members are left uninitialized
    DEPRECATED(LLAMA_API struct llama_batch llama_batch_init(
            int32_t n_tokens,
            int32_t embd,
            int32_t n_seq_max),
            "use llama_batch_ext_init instead");

    // Frees a batch of tokens allocated with llama_batch_init()
    DEPRECATED(LLAMA_API void llama_batch_free(struct llama_batch batch),
            "use llama_batch_ext_free instead");

    // Process a batch of tokens.
    // In contrast to llama_decode() - this call does not use KV cache.
    // For encode-decoder contexts, processes the batch using the encoder.
    // Can store the encoder output internally for later use by the decoder's cross-attention layers.
    //   0 - success
    // < 0 - error. the memory state is restored to the state before this call
    DEPRECATED(LLAMA_API int32_t llama_encode(
            struct llama_context * ctx,
              struct llama_batch   batch),
            "use llama_process with LLAMA_PROCESS_TYPE_ENCODE instead");

    // Process a batch of tokens.
    // Requires the context to have a memory.
    // For encode-decoder contexts, processes the batch using the decoder.
    // Positive return values does not mean a fatal error, but rather a warning.
    // Upon fatal-error or abort, the ubatches that managed to be been processed will remain in the memory state of the context
    //   To handle this correctly, query the memory state using llama_memory_seq_pos_min() and llama_memory_seq_pos_max()
    // Upon other return values, the memory state is restored to the state before this call
    //    0 - success
    //    1 - could not find a KV slot for the batch (try reducing the size of the batch or increase the context)
    //    2 - aborted     (processed ubatches will remain in the context's memory)
    //   -1 - invalid input batch
    // < -1 - fatal error (processed ubatches will remain in the context's memory)
    DEPRECATED(LLAMA_API int32_t llama_decode(
            struct llama_context * ctx,
              struct llama_batch   batch),
            "use llama_process with LLAMA_PROCESS_TYPE_DECODE instead");

    //
    // Extended batch API
    //

    struct llama_batch_ext;

    struct llama_embd {
        const float * data;
        size_t n_rows; // number of embedding rows in data
        size_t n_embd; // size of one row
    };

    LLAMA_API struct llama_batch_ext * llama_batch_ext_init (struct llama_context * ctx);
    LLAMA_API void                     llama_batch_ext_free (struct llama_batch_ext * batch);
    LLAMA_API void                     llama_batch_ext_clear(struct llama_batch_ext * batch);

    // Add an input token to the batch, with default values:
    //     id = LLAMA_TOKEN_NULL
    //     embd = nullptr
    //     pos = not set, the caller must set it with llama_batch_ext_set_pos()
    // Returns the batch index (>= 0)
    // On error:
    //     -1: batch is full
    //     -2: token is invalid (id == LLAMA_TOKEN_NULL or invalid embd)
    //     -3: invalid sequence id
    LLAMA_API int32_t llama_batch_ext_add      (struct llama_batch_ext * batch, llama_seq_id seq_id);

    // Add an input token to the batch, with a specified token ID or token embedding
    LLAMA_API int32_t llama_batch_ext_add_token(struct llama_batch_ext * batch, llama_seq_id seq_id, llama_token id);
    LLAMA_API int32_t llama_batch_ext_add_embd (struct llama_batch_ext * batch, llama_seq_id seq_id, struct llama_embd embd);

    // Add the token at index idx in the batch to another sequence id. The position will stays the same.
    // Note: this should be called before other _set() functions
    LLAMA_API bool llama_batch_ext_add_seq(
                                struct llama_batch_ext * batch,
                                               int32_t   idx,
                                          llama_seq_id   seq_id);

    // Set the token embedding for the token at index idx in the batch
    // use it after llama_batch_ext_add_token() to have an entry with both a token id and an embedding
    LLAMA_API bool llama_batch_ext_set_embd_token(
                                struct llama_batch_ext * batch,
                                               int32_t   idx,
                                     struct llama_embd   embd);

    // Set the "state" embedding for the token at index idx in the batch
    // "state" here means extra hidden state carried over from a previous stage, e.g.:
    //   - MTP: state from N layers of the target model
    //   - Qwen3 VL (deepstack): state from N layers of the vision encoder
    //   - LiliCorr: context embeddings for the transformers
    // Returns false if the context does not take a state embedding (MTP and LiliCorr contexts do)
    LLAMA_API bool llama_batch_ext_set_embd_state(
                                struct llama_batch_ext * batch,
                                               int32_t   idx,
                                     struct llama_embd   embd);

    // Add an entry whose embedding is row `row` of the layer input device buffer of ctx_other.
    // All entries of the batch must be of this kind. Positions are set with llama_batch_ext_set_pos(), n_pos_per_embd of them.
    // Returns the batch index (>= 0), or the llama_batch_ext_add() error codes.
    LLAMA_API int32_t llama_batch_ext_add_embd_row(struct llama_batch_ext * batch, llama_seq_id seq_id, int32_t row);

    // The state of entry idx is row `row` of the h_nextn device buffer of the context set with llama_set_ctx_state_src().
    // All entries of a batch have a state row, or none.
    LLAMA_API bool llama_batch_ext_set_embd_state_row(struct llama_batch_ext * batch, int32_t idx, int32_t row);

    // Set if output embeddings should be available for the token at index idx in the batch
    // Note: for now, this is equivalent to setting the output logits
    LLAMA_API bool llama_batch_ext_set_output_embd(
                                struct llama_batch_ext * batch,
                                               int32_t  idx,
                                                  bool  value);

    // Set output logits for the token at index idx in the batch
    // Note: for now, this is equivalent to setting the output embd
    LLAMA_API bool llama_batch_ext_set_output_logits(
                                struct llama_batch_ext * batch,
                                               int32_t  idx,
                                                  bool  value);

    // Set custom position for the token at index idx in the batch
    // For M-RoPE models:
    //     - Embedding tokens must have n_pos_per_embd positions per token, in order [t, y, x, z]; t is also the KV cache position
    //     - Text token only requires one single position per token
    LLAMA_API bool llama_batch_ext_set_pos(
                                struct llama_batch_ext * batch,
                                               int32_t   idx,
                                       const llama_pos * pos);

    // TODO: implement get_embeddings() and get_logits() for llama_batch_ext

    // Return values are the same as llama_decode()
    LLAMA_API int32_t llama_process(
                                struct llama_context * ctx,
                             enum llama_process_type   type,
                              struct llama_batch_ext * batch);

    // Set the number of threads used for decoding
    // n_threads is the number of threads used for generation (single token)
    // n_threads_batch is the number of threads used for prompt and batch processing (multiple tokens)
    LLAMA_API void llama_set_n_threads(struct llama_context * ctx, int32_t n_threads, int32_t n_threads_batch);

    // Get the number of threads used for generation of a single token.
    LLAMA_API int32_t llama_n_threads(struct llama_context * ctx);

    // Get the number of threads used for prompt and batch processing (multiple token).
    LLAMA_API int32_t llama_n_threads_batch(struct llama_context * ctx);

    // Set whether the context outputs embeddings or not
    // TODO: rename to avoid confusion with llama_get_embeddings()
    LLAMA_API void llama_set_embeddings(struct llama_context * ctx, bool embeddings);

    // Set whether to use causal attention or not
    // If set to true, the model will only attend to the past tokens
    LLAMA_API void llama_set_causal_attn(struct llama_context * ctx, bool causal_attn);

    // Returns whether the context is currently using causal attention
    LLAMA_API bool llama_get_causal_attn(const struct llama_context * ctx);

    // Inkling-2-Loop early-exit pass cap (0 = model default, 1..n_passes)
    LLAMA_API void    llama_set_inkling_max_passes(struct llama_context * ctx, int32_t max_passes);
    LLAMA_API int32_t llama_get_inkling_max_passes(const struct llama_context * ctx);

    // MoE expert usage tracking
    // Enable/disable tracking of which MoE experts are selected during inference.
    // When enabled, each call to decode() accumulates per-layer expert hit counts.
    // Zero overhead when disabled (default).
    LLAMA_API void llama_set_expert_tracking(struct llama_context * ctx, bool enable);

    // Get accumulated expert usage as a flat array.
    // Returns the number of MoE layers written. For each layer, n_expert counts are written.
    // layer_ids: output array of layer indices (caller allocates, size >= n_layers)
    // counts:    output array of per-expert counts (caller allocates, size >= n_layers * n_expert)
    // n_expert:  output, number of experts per layer
    // Returns 0 if no tracking data available.
    LLAMA_API int32_t llama_get_expert_usage(
            struct llama_context * ctx,
            int32_t * layer_ids,
            int64_t * counts,
            int32_t * n_expert);

    // Clear accumulated expert usage counts
    LLAMA_API void llama_clear_expert_usage(struct llama_context * ctx);

    // Arm or clear single-sequence speculative tree verification for the next decode batch
    // parents[u] in [-1, u-1], parents[0] == -1, n_nodes <= 32; pass n_nodes == 0 to clear
    LLAMA_API void llama_set_spec_tree(
            struct llama_context * ctx,
            const int32_t        * parents,
            int32_t                n_nodes);

    // Commit only the accepted path of nodes (path_nodes[0..n_path-1], starting at root 0)
    // from the last tree verification batch for seq_id starting at pos_start
    LLAMA_API bool llama_commit_spec_tree(
            struct llama_context * ctx,
            llama_seq_id           seq_id,
            const int32_t        * path_nodes,
            int32_t                n_path,
            llama_pos              pos_start);

    // Set abort callback
    LLAMA_API void llama_set_abort_callback(struct llama_context * ctx, ggml_abort_callback abort_callback, void * abort_callback_data);

    // Set eval callback (called for each tensor during graph compute)
    // This can be set after context creation to intercept intermediate tensor data
    LLAMA_API void llama_set_eval_callback(struct llama_context * ctx, ggml_backend_sched_eval_callback cb_eval, void * cb_eval_user_data);

    // Wait until all computations are finished
    // This is automatically done when using one of the functions below to obtain the computation results
    // and is not necessary to call it explicitly in most cases
    LLAMA_API void llama_synchronize(struct llama_context * ctx);

    // Token logits obtained from the last call to llama_decode()
    // The logits for which llama_batch.logits[i] != 0 are stored contiguously
    // in the order they have appeared in the batch.
    // Rows: number of tokens for which llama_batch.logits[i] != 0
    // Cols: n_vocab
    // TODO: deprecate in favor of llama_get_logits_ith() (ref: https://github.com/ggml-org/llama.cpp/pull/14853#issuecomment-3113143522)
    LLAMA_API float * llama_get_logits(struct llama_context * ctx);

    // Logits for the ith token. For positive indices, Equivalent to:
    // llama_get_logits(ctx) + ctx->output_ids[i]*n_vocab
    // Negative indices can be used to access logits in reverse order, -1 is the last logit.
    // returns NULL for invalid ids.
    LLAMA_API float * llama_get_logits_ith(struct llama_context * ctx, int32_t i);

    // Get all output token embeddings.
    // when pooling_type == LLAMA_POOLING_TYPE_NONE or when using a generative model,
    // the embeddings for which llama_batch.logits[i] != 0 are stored contiguously
    // in the order they have appeared in the batch.
    // shape: [n_outputs*n_embd]
    // Otherwise, returns NULL.
    // TODO: deprecate in favor of llama_get_embeddings_ith() (ref: https://github.com/ggml-org/llama.cpp/pull/14853#issuecomment-3113143522)
    LLAMA_API float * llama_get_embeddings(struct llama_context * ctx);

    // Get the embeddings for the ith token. For positive indices, Equivalent to:
    // llama_get_embeddings(ctx) + ctx->output_ids[i]*n_embd
    // Negative indices can be used to access embeddings in reverse order, -1 is the last embedding.
    // shape: [n_embd] (1-dimensional)
    // returns NULL for invalid ids.
    LLAMA_API float * llama_get_embeddings_ith(struct llama_context * ctx, int32_t i);

    // Get the embeddings for a sequence id
    // Returns NULL if pooling_type is LLAMA_POOLING_TYPE_NONE
    // when pooling_type == LLAMA_POOLING_TYPE_RANK, returns float[n_cls_out] with the rank(s) of the sequence
    // otherwise: float[n_embd] (1-dimensional)
    LLAMA_API float * llama_get_embeddings_seq(struct llama_context * ctx, llama_seq_id seq_id);

    // Get the pre-norm hidden state for the last evaluated token.
    // This is the hidden state BEFORE output_norm, used by MTP.
    // Returns pointer to float array of size n_embd, or nullptr if not available.
    // The pointer is valid until the next llama_decode call.
    LLAMA_API float * llama_get_embeddings_last(struct llama_context * ctx);

    // Per-position access to t_embd_raw (pre-norm hidden state). Valid when
    // the target arch exports t_embd_raw as a graph-output tensor (Qwen3-Next,
    // Gemma-4 at layer n_layer/4). Returns nullptr on out-of-range i or when
    // t_embd_raw is unpopulated. Used by Medusa to read the hidden at the
    // last-accepted draft position without needing the eval-callback-based
    // layer_output capture (which disables CUDA graph replay).
    LLAMA_API float * llama_get_embeddings_raw_ith(struct llama_context * ctx, int32_t i);
    LLAMA_API int32_t llama_get_embeddings_raw_n_tokens(struct llama_context * ctx);

    // Draft heads that take a hidden state next to each token (GLM-5.3 MTP: the main model's pre-norm hidden h_i with the token
    // t_{i+1}): data is [n_embd * n_tokens] F32, row j for the j-th token of the NEXT llama_decode batch (which must fit one ubatch).
    LLAMA_API void llama_set_input_hidden(struct llama_context * ctx, const float * data, int32_t n_tokens);

    // Native ZAYA1.5 self-speculative diffusion + rank-R Markov draft heads (diff_output, diff_markov_w1, diff_markov_w2).
    // Reuses the already-loaded model weights on the target backend with zero external draft model.
    struct llama_zaya_draft;
    LLAMA_API bool     llama_model_has_zaya_diff_heads(const struct llama_model * model);
    LLAMA_API uint32_t llama_model_zaya_diff_block_size(const struct llama_model * model);
    LLAMA_API int32_t  llama_model_zaya_diff_mask_token(const struct llama_model * model);
    LLAMA_API struct llama_zaya_draft * llama_zaya_draft_init(struct llama_context * ctx_tgt);
    LLAMA_API void     llama_zaya_draft_free(struct llama_zaya_draft * draft);
    LLAMA_API bool     llama_zaya_draft_is_cpu(const struct llama_zaya_draft * draft);
    // Draft up to n_draft tokens from `hidden` ([n_embd * n_hidden] F32) conditioned on `id_last`.
    // Returns number of drafted tokens written to `out_tokens`.
    LLAMA_API int32_t  llama_zaya_draft_step(
            struct llama_zaya_draft * draft,
            const float                  * hidden,
            int32_t                        n_hidden,
            llama_token               id_last,
            int32_t                        n_draft,
            float                          p_min,
            llama_token             * out_tokens);
    // Configure ZAYA1.5 Single-Forward mode for subsequent decode() calls:
    // n_verify > 0 marks the first n_verify tokens of a single-sequence batch as causal verify rows
    // and the remaining tokens as a bidirectional diffusion mask canvas (pass 0 to disable).
    LLAMA_API void     llama_set_zaya_single_forward(struct llama_context * ctx, int32_t n_verify);

    // EAGLE3: Configure layer indices whose hidden states should be captured during decode.
    // Must be called before the first decode. layer_indices is an array of n_layers layer numbers.
    // Returns 0 on success, -1 on error.
    LLAMA_API int32_t llama_set_layer_output_indices(
        struct llama_context * ctx,
        const int32_t * layer_indices,
        int32_t n_layers);

    // EAGLE3: Get the hidden state from a specific layer after the last decode.
    // layer_idx must be one of the layers set via llama_set_layer_output_indices.
    // Returns float pointer [n_embd] for the last token, or [n_embd * n_tokens] if all_tokens mode.
    // Returns nullptr if layer not configured.
    LLAMA_API float * llama_get_layer_output(
        struct llama_context * ctx,
        int32_t layer_idx);

    // Returns the number of tokens in the layer output buffer.
    // In all_tokens mode, this may differ from the batch size (e.g. for hybrid models).
    LLAMA_API int32_t llama_get_layer_output_n_tokens(
        struct llama_context * ctx,
        int32_t layer_idx);

    // Early-exit FFN skip: when set to a non-negative layer index, FFN
    // computation is skipped for all layers ABOVE that index.  Attention
    // always runs for KV cache validity.  Set to -1 to disable (full
    // forward).  Changes trigger a graph rebuild on next decode().
    LLAMA_API void llama_set_skip_ffn_above(
        struct llama_context * ctx,
        int32_t layer);

    // Set whether to capture layer outputs for ALL tokens or just the last one.
    // When true, layer_output_bufs will be [n_embd * n_tokens] after decode.
    // Default is false (last token only, for speculative decoding).
    // Set to true for feature extraction.
    LLAMA_API void llama_set_layer_output_all_tokens(
        struct llama_context * ctx,
        bool all_tokens);

    // Load a shortcut head from a medusa GGUF into the target model.
    // The shortcut MLP is then computed as a branch in the target graph,
    // producing draft logits at zero additional overhead per step.
    // Returns 0 on success, -1 on error.
    LLAMA_API int32_t llama_model_load_shortcut(
        struct llama_model * model,
        const char * shortcut_gguf_path);

    // Get shortcut head 0's logits after decode (shorthand for _ith(ctx, 0)).
    LLAMA_API float * llama_get_shortcut_logits(
        struct llama_context * ctx);

    // Get the ith shortcut head's logits after decode.  Returns a pointer to
    // [n_vocab] floats, or nullptr if head_idx is out of range or head is
    // not the primary (only the primary head computes lm_head).
    LLAMA_API float * llama_get_shortcut_logits_ith(
        struct llama_context * ctx,
        int32_t head_idx);

    // Get the ith shortcut head's hidden state after decode.  Returns a
    // pointer to [n_embd] floats.  Available for ALL heads (not just primary).
    LLAMA_API float * llama_get_shortcut_hidden_ith(
        struct llama_context * ctx,
        int32_t head_idx);

    // In-graph shortcut predictions (avoids fetching full logits to CPU).
    // Token: argmax of softmax(logits). Returns -1 if head has no logits.
    LLAMA_API int32_t llama_get_shortcut_token_ith(
        struct llama_context * ctx,
        int32_t head_idx);

    // Confidence: Herfindahl index sum(p_i^2) of softmax probabilities.
    // 1.0 = maximally confident (delta), ~0 = uniform. Returns 0 if unavailable.
    LLAMA_API float llama_get_shortcut_confidence_ith(
        struct llama_context * ctx,
        int32_t head_idx);

    // Get the number of integrated shortcut heads loaded into the model.
    LLAMA_API int32_t llama_get_n_shortcut_heads(
        const struct llama_model * model);

    // Force the context to rebuild its compute graph on the next decode.
    // Must be called after llama_model_load_shortcut() if the context
    // was already created, so the new shortcut branches are included.
    LLAMA_API void llama_context_invalidate_graph(
        struct llama_context * ctx);

    // Get the target layer index for shortcut head 0 (shorthand for _ith(model, 0)).
    LLAMA_API int32_t llama_get_shortcut_layer(
        const struct llama_model * model);

    // Get the target layer index for the ith shortcut head, or -1 if out of range.
    LLAMA_API int32_t llama_get_shortcut_layer_ith(
        const struct llama_model * model,
        int32_t head_idx);

    // Set which shortcut head computes full lm_head logits.
    //   >= 0: specific head index
    //   -1: last head (default, deepest layer = most accurate)
    //   -2: ALL heads compute logits (for cascaded early-exit)
    LLAMA_API void llama_set_shortcut_primary_head(
        struct llama_model * model,
        int32_t head_idx);

    //
    // NextN / speculative decoding API
    //

    // Set whether the context outputs nextn embeddings or not
    // If masked == true,  output the embeddings only for the tokens with batch.logits != 0
    // If masked == false, output the embeddings for all tokens in the batch regardless of batch.logits
    LLAMA_API void llama_set_embeddings_nextn(struct llama_context * ctx, bool value, bool masked);

    // Select which appended NextN block the DECODER_MTP graph runs (offset past
    // the trunk: il = n_layer() + offset). Used by the speculative NextN driver to
    // chain multiple trained NextN heads. Default 0 (first head).
    LLAMA_API void llama_set_nextn_layer_offset(struct llama_context * ctx, int32_t offset);

    // Get all nextn embeddings, mirroring llama_get_embeddings()
    LLAMA_API float * llama_get_embeddings_nextn(struct llama_context * ctx);

    // Get the nextn embeddings for the ith token, mirroring llama_get_embeddings_ith()
    LLAMA_API float * llama_get_embeddings_nextn_ith(struct llama_context * ctx, int32_t i);

    // Set whether the context outputs the input embeddings of a specific layer
    LLAMA_API void llama_set_embeddings_layer_inp(struct llama_context * ctx, uint32_t lid, bool value);

    // Get the input embeddings of a specific layer, mirroring llama_get_embeddings()
    LLAMA_API float * llama_get_embeddings_layer_inp(struct llama_context * ctx, uint32_t lid);

    // Write the enabled layer inputs to a device buffer [n_layer_inp*n_embd, n_batch] instead of host memory.
    // Row r holds the token at batch index r, layers in ascending layer id order.
    LLAMA_API void llama_set_embeddings_layer_inp_dev(struct llama_context * ctx, bool value);

    // Whether decode accepts entries added with llama_batch_ext_add_embd_row()
    // (needs a DFlash/DSpark decoder context whose ctx_other has a layer input device buffer).
    LLAMA_API bool llama_supports_embd_row(const struct llama_context * ctx);

    // Write the unmasked h_nextn rows (see llama_set_embeddings_nextn) of each decode to a device buffer
    // [n_embd_nextn, n_batch + n_seq_max] instead of host memory: row r < n_batch is the token at batch index r of the last decode,
    // row n_batch + s is free for the caller, e.g. for seq s (see llama_set_embeddings_nextn_rows()).
    // Returns false if the buffer cannot be used, the rows are then extracted to host memory.
    LLAMA_API bool llama_set_embeddings_nextn_dev(struct llama_context * ctx, bool value);

    // Copy rows of the h_nextn device buffer to or from host memory, ordered after the last decode and its readers
    LLAMA_API bool llama_get_embeddings_nextn_rows(struct llama_context * ctx, int64_t row0, int64_t n_rows, float * out);
    LLAMA_API bool llama_set_embeddings_nextn_rows(struct llama_context * ctx, int64_t row0, int64_t n_rows, const float * data);

    // Read the state rows of batches (see llama_batch_ext_set_embd_state_row()) from the h_nextn device buffer of ctx_src.
    // Returns whether decode accepts batches with state rows.
    LLAMA_API bool llama_set_ctx_state_src(struct llama_context * ctx, struct llama_context * ctx_src);

    // The paired context (llama_context_params::ctx_other), e.g. the target context of a draft context; may be nullptr
    LLAMA_API struct llama_context * llama_get_ctx_other(struct llama_context * ctx);

    //
    // backend sampling API [EXPERIMENTAL]
    // note: use only if the llama_context was created with at least one llama_sampler_seq_config
    //

    // Get the backend sampled token for the ith token.
    // With multiple outputs, sampler state advances when the token is accepted,
    // not when it is read through this function.
    // When accepting multiple outputs, accept a contiguous prefix in output order.
    // Returns LLAMA_TOKEN_NULL if no token was sampled.
    LLAMA_API llama_token llama_get_sampled_token_ith(struct llama_context * ctx, int32_t i);

    // Get the backend sampled probabilities for the ith token
    // The index matches llama_get_sampled_token_ith().
    // Returns NULL if no probabilities were generated.
    LLAMA_API float *  llama_get_sampled_probs_ith      (struct llama_context * ctx, int32_t i);
    LLAMA_API uint32_t llama_get_sampled_probs_count_ith(struct llama_context * ctx, int32_t i);

    // Get the backend sampled logits for the ith token
    // Returns NULL if no logits were sampled.
    LLAMA_API float *  llama_get_sampled_logits_ith      (struct llama_context * ctx, int32_t i);
    LLAMA_API uint32_t llama_get_sampled_logits_count_ith(struct llama_context * ctx, int32_t i);

    // Get the backend sampled candidates (token ids) for the ith token
    // These are needed to map probability/logit indices to vocab token ids.
    // Returns NULL if no candidates were sampled.
    LLAMA_API llama_token * llama_get_sampled_candidates_ith      (struct llama_context * ctx, int32_t i);
    LLAMA_API uint32_t      llama_get_sampled_candidates_count_ith(struct llama_context * ctx, int32_t i);

    //
    // Vocab
    //

    LLAMA_API const char * llama_vocab_get_text(const struct llama_vocab * vocab, llama_token token);

    LLAMA_API float llama_vocab_get_score(const struct llama_vocab * vocab, llama_token token);

    LLAMA_API enum llama_token_attr llama_vocab_get_attr(const struct llama_vocab * vocab, llama_token token);

    // Check if the token is supposed to end generation (end-of-generation, eg. EOS, EOT, etc.)
    LLAMA_API bool llama_vocab_is_eog(const struct llama_vocab * vocab, llama_token token);

    // Identify if Token Id is a control token or a render-able token
    LLAMA_API bool llama_vocab_is_control(const struct llama_vocab * vocab, llama_token token);

    // Special tokens
    LLAMA_API llama_token llama_vocab_bos(const struct llama_vocab * vocab); // beginning-of-sentence
    LLAMA_API llama_token llama_vocab_eos(const struct llama_vocab * vocab); // end-of-sentence
    LLAMA_API llama_token llama_vocab_eot(const struct llama_vocab * vocab); // end-of-turn
    LLAMA_API llama_token llama_vocab_sep(const struct llama_vocab * vocab); // sentence separator
    LLAMA_API llama_token llama_vocab_nl (const struct llama_vocab * vocab); // next-line
    LLAMA_API llama_token llama_vocab_pad(const struct llama_vocab * vocab); // padding
    LLAMA_API llama_token llama_vocab_mask(const struct llama_vocab * vocab); // mask

    LLAMA_API bool llama_vocab_get_add_bos(const struct llama_vocab * vocab);
    LLAMA_API bool llama_vocab_get_add_eos(const struct llama_vocab * vocab);
    LLAMA_API bool llama_vocab_get_add_sep(const struct llama_vocab * vocab);

    // model-specific suppress tokens (gguf key: tokenizer.ggml.suppress_tokens)
    LLAMA_API const llama_token * llama_vocab_get_suppress_tokens(const struct llama_vocab * vocab, int32_t * n_suppress_tokens);

    LLAMA_API llama_token llama_vocab_fim_pre(const struct llama_vocab * vocab);
    LLAMA_API llama_token llama_vocab_fim_suf(const struct llama_vocab * vocab);
    LLAMA_API llama_token llama_vocab_fim_mid(const struct llama_vocab * vocab);
    LLAMA_API llama_token llama_vocab_fim_pad(const struct llama_vocab * vocab);
    LLAMA_API llama_token llama_vocab_fim_rep(const struct llama_vocab * vocab);
    LLAMA_API llama_token llama_vocab_fim_sep(const struct llama_vocab * vocab);

    //
    // Tokenization
    //
    // The API is thread-safe.
    //

    /// @details Convert the provided text into tokens.
    /// @param tokens The tokens pointer must be large enough to hold the resulting tokens.
    /// @return Returns the number of tokens on success, no more than n_tokens_max
    /// @return Returns a negative number on failure - the number of tokens that would have been returned
    /// @return Returns INT32_MIN on overflow (e.g., tokenization result size exceeds int32_t limit)
    /// @param add_special Allow to add BOS and EOS tokens if model is configured to do so.
    /// @param parse_special Allow tokenizing special and/or control tokens which otherwise are not exposed and treated
    ///                      as plaintext. Does not insert a leading space.
    LLAMA_API int32_t llama_tokenize(
        const struct llama_vocab * vocab,
                      const char * text,
                         int32_t   text_len,
                     llama_token * tokens,
                         int32_t   n_tokens_max,
                            bool   add_special,
                            bool   parse_special);

    // Token Id -> Piece.
    // Uses the vocabulary in the provided context.
    // Does not write null terminator to the buffer.
    // User can skip up to 'lstrip' leading spaces before copying (useful when encoding/decoding multiple tokens with 'add_space_prefix')
    // @param special If true, special tokens are rendered in the output.
    LLAMA_API int32_t llama_token_to_piece(
              const struct llama_vocab * vocab,
                           llama_token   token,
                                  char * buf,
                               int32_t   length,
                               int32_t   lstrip,
                                  bool   special);

    /// @details Convert the provided tokens into text (inverse of llama_tokenize()).
    /// @param text The char pointer must be large enough to hold the resulting text.
    /// @return Returns the number of chars/bytes on success, no more than text_len_max.
    /// @return Returns a negative number on failure - the number of chars/bytes that would have been returned.
    /// @return Returns INT32_MIN on overflow (e.g., detokenization result size exceeds int32_t limit)
    /// @param remove_special Allow to remove BOS and EOS tokens if model is configured to do so.
    /// @param unparse_special If true, special tokens are rendered in the output.
    LLAMA_API int32_t llama_detokenize(
        const struct llama_vocab * vocab,
               const llama_token * tokens,
                         int32_t   n_tokens,
                            char * text,
                         int32_t   text_len_max,
                            bool   remove_special,
                            bool   unparse_special);

    //
    // Chat templates
    //

    /// Apply chat template. Inspired by hf apply_chat_template() on python.
    ///
    /// NOTE: This function does not use a jinja parser. It only support a pre-defined list of template. See more: https://github.com/ggml-org/llama.cpp/wiki/Templates-supported-by-llama_chat_apply_template
    /// @param tmpl A Jinja template to use for this chat.
    /// @param chat Pointer to a list of multiple llama_chat_message
    /// @param n_msg Number of llama_chat_message in this chat
    /// @param add_ass Whether to end the prompt with the token(s) that indicate the start of an assistant message.
    /// @param buf A buffer to hold the output formatted prompt. The recommended alloc size is 2 * (total number of characters of all messages)
    /// @param length The size of the allocated buffer
    /// @return The total number of bytes of the formatted prompt. If is it larger than the size of buffer, you may need to re-alloc it and then re-apply the template.
    LLAMA_API int32_t llama_chat_apply_template(
                            const char * tmpl,
       const struct llama_chat_message * chat,
                                size_t   n_msg,
                                  bool   add_ass,
                                  char * buf,
                               int32_t   length);

    // Get list of built-in chat templates
    LLAMA_API int32_t llama_chat_builtin_templates(const char ** output, size_t len);

    //
    // Sampling API
    //
    // Sample usage:
    //
    //    // prepare the sampling chain at the start
    //    auto sparams = llama_sampler_chain_default_params();
    //
    //    llama_sampler * smpl = llama_sampler_chain_init(sparams);
    //
    //    llama_sampler_chain_add(smpl, llama_sampler_init_top_k(50));
    //    llama_sampler_chain_add(smpl, llama_sampler_init_top_p(0.9, 1));
    //    llama_sampler_chain_add(smpl, llama_sampler_init_temp (0.8));
    //
    //    // typically, the chain should end with a sampler such as "greedy", "dist" or "mirostat"
    //    // this sampler will be responsible to select the actual token
    //    llama_sampler_chain_add(smpl, llama_sampler_init_dist(seed));
    //
    //    ...
    //
    //    // decoding loop:
    //    while (...) {
    //        ...
    //
    //        llama_decode(ctx, batch);
    //
    //        // sample from the logits of the last token in the batch
    //        const llama_token id = llama_sampler_sample(smpl, ctx, -1);
    //
    //        ...
    //    }
    //
    //    llama_sampler_free(smpl);
    //

    typedef void * llama_sampler_context_t;

    struct llama_sampler_data {
        struct ggml_tensor * logits;
        struct ggml_tensor * probs;
        struct ggml_tensor * sampled;
        struct ggml_tensor * candidates;
    };

    // user code can implement the interface below in order to create custom llama_sampler
    struct llama_sampler_i {
        const char *           (*name)  (const struct llama_sampler * smpl);                                 // can be NULL
        void                   (*accept)(      struct llama_sampler * smpl, llama_token token);              // can be NULL
        void                   (*apply) (      struct llama_sampler * smpl, llama_token_data_array * cur_p); // required
        void                   (*reset) (      struct llama_sampler * smpl);                                 // can be NULL
        struct llama_sampler * (*clone) (const struct llama_sampler * smpl);                                 // can be NULL if ctx is NULL
        void                   (*free)  (      struct llama_sampler * smpl);                                 // can be NULL if ctx is NULL

        // [EXPERIMENTAL]
        // backend sampling interface:

        // return true if the backend supports all ops needed by the sampler and can handle up to n_outputs_max_per_seq outputs per sequence
        // note: call once per sampler
        bool (*backend_init)(
                struct llama_sampler       * smpl,
                ggml_backend_buffer_type_t   buft,
                uint32_t                     n_outputs_max_per_seq);

        // call after .backend_apply()
        void (*backend_accept)(
                struct llama_sampler * smpl,
                struct ggml_context  * ctx,
                struct ggml_cgraph   * gf,
                struct ggml_tensor   * selected_token);

        // call after .backend_init()
        void (*backend_apply)(
                struct llama_sampler      * smpl,
                struct ggml_context       * ctx,
                struct ggml_cgraph        * gf,
                struct llama_sampler_data * data);

        // called before graph execution to set inputs for the current ubatch
        void (*backend_set_input)(struct llama_sampler * smpl);

        // called before rebuilding a sampling graph to clear any internal sampler state
        void (*backend_reset)(struct llama_sampler * smpl);

        // copy mutable state from src into dst while keeping dst's references to the current sampling graph
        // src and dst must have the same type and configuration
        void (*copy_state)(const struct llama_sampler * src, struct llama_sampler * dst);
    };

    struct llama_sampler {
        struct llama_sampler_i * iface;

        llama_sampler_context_t ctx;
    };

    // [EXPERIMENTAL]
    // attach a sampler to the context
    // note: prefer initializing the context with llama_context_params.samplers when possible
    LLAMA_API bool llama_set_sampler(struct llama_context * ctx, llama_seq_id seq_id, struct llama_sampler * smpl);

    // mirror of llama_sampler_i:
    LLAMA_API struct llama_sampler * llama_sampler_init  (      struct llama_sampler_i * iface, llama_sampler_context_t ctx);
    LLAMA_API const char *           llama_sampler_name  (const struct llama_sampler * smpl);
    LLAMA_API void                   llama_sampler_accept(      struct llama_sampler * smpl, llama_token token);
    LLAMA_API void                   llama_sampler_apply (      struct llama_sampler * smpl, llama_token_data_array * cur_p);
    LLAMA_API void                   llama_sampler_reset (      struct llama_sampler * smpl);
    LLAMA_API struct llama_sampler * llama_sampler_clone (const struct llama_sampler * smpl);
    LLAMA_API void                   llama_sampler_copy  (const struct llama_sampler * src, struct llama_sampler * dst);
    // important: do not free if the sampler has been added to a llama_sampler_chain (via llama_sampler_chain_add)
    LLAMA_API void                   llama_sampler_free  (      struct llama_sampler * smpl);

    // llama_sampler_chain
    // a type of llama_sampler that can chain multiple samplers one after another

    LLAMA_API struct llama_sampler * llama_sampler_chain_init(struct llama_sampler_chain_params params);

    // important: takes ownership of the sampler object and will free it when llama_sampler_free is called
    LLAMA_API void                   llama_sampler_chain_add(      struct llama_sampler * chain, struct llama_sampler * smpl);

    // return NULL if:
    //   - the sampler is NULL
    //   - the sampler is not a llama_sampler_chain
    //   - the index is out of bounds, unless i == -1
    //   - if i == -1, returns the chain itself (can be used to check if the sampler is a chain)
    LLAMA_API struct llama_sampler * llama_sampler_chain_get(      struct llama_sampler * chain, int32_t i);

    // the total number of samplers in the chain
    LLAMA_API int32_t                llama_sampler_chain_n  (const struct llama_sampler * chain);

    // after removing a sampler, the chain will no longer own it, and it will not be freed when the chain is freed
    LLAMA_API struct llama_sampler * llama_sampler_chain_remove(   struct llama_sampler * chain, int32_t i);

    // available samplers:

    LLAMA_API struct llama_sampler * llama_sampler_init_greedy(void);

    /// seed == LLAMA_DEFAULT_SEED to use a random seed.
    LLAMA_API struct llama_sampler * llama_sampler_init_dist(uint32_t seed);

    /// @details Top-K sampling described in academic paper "The Curious Case of Neural Text Degeneration" https://arxiv.org/abs/1904.09751
    /// Setting k <= 0 makes this a noop
    LLAMA_API struct llama_sampler * llama_sampler_init_top_k      (int32_t k);

    /// @details Nucleus sampling described in academic paper "The Curious Case of Neural Text Degeneration" https://arxiv.org/abs/1904.09751
    LLAMA_API struct llama_sampler * llama_sampler_init_top_p      (float   p, size_t min_keep);

    /// @details Minimum P sampling as described in https://github.com/ggml-org/llama.cpp/pull/3841
    LLAMA_API struct llama_sampler * llama_sampler_init_min_p      (float   p, size_t min_keep);

    /// @details Locally Typical Sampling implementation described in the paper https://arxiv.org/abs/2202.00666.
    LLAMA_API struct llama_sampler * llama_sampler_init_typical    (float   p, size_t min_keep);

    /// #details Updates the logits l_i` = l_i/t. When t <= 0.0f, the maximum logit is kept at it's original value, the rest are set to -inf
    LLAMA_API struct llama_sampler * llama_sampler_init_temp       (float   t);

    /// @details Dynamic temperature implementation (a.k.a. entropy) described in the paper https://arxiv.org/abs/2309.02772.
    LLAMA_API struct llama_sampler * llama_sampler_init_temp_ext   (float   t, float   delta, float exponent);

    /// @details XTC sampler as described in https://github.com/oobabooga/text-generation-webui/pull/6335
    LLAMA_API struct llama_sampler * llama_sampler_init_xtc        (float   p, float   t,     size_t min_keep, uint32_t seed);

    /// @details Top n sigma sampling as described in academic paper "Top-nσ: Not All Logits Are You Need" https://arxiv.org/pdf/2411.07641
    LLAMA_API struct llama_sampler * llama_sampler_init_top_n_sigma(float   n);

    /// @details Mirostat 1.0 algorithm described in the paper https://arxiv.org/abs/2007.14966. Uses tokens instead of words.
    /// @param candidates A vector of `llama_token_data` containing the candidate tokens, their probabilities (p), and log-odds (logit) for the current position in the generated text.
    /// @param tau  The target cross-entropy (or surprise) value you want to achieve for the generated text. A higher value corresponds to more surprising or less predictable text, while a lower value corresponds to less surprising or more predictable text.
    /// @param eta The learning rate used to update `mu` based on the error between the target and observed surprisal of the sampled word. A larger learning rate will cause `mu` to be updated more quickly, while a smaller learning rate will result in slower updates.
    /// @param m The number of tokens considered in the estimation of `s_hat`. This is an arbitrary value that is used to calculate `s_hat`, which in turn helps to calculate the value of `k`. In the paper, they use `m = 100`, but you can experiment with different values to see how it affects the performance of the algorithm.
    /// @param mu Maximum cross-entropy. This value is initialized to be twice the target cross-entropy (`2 * tau`) and is updated in the algorithm based on the error between the target and observed surprisal.
    LLAMA_API struct llama_sampler * llama_sampler_init_mirostat(
                             int32_t   n_vocab,
                            uint32_t   seed,
                               float   tau,
                               float   eta,
                             int32_t   m);

    /// @details Mirostat 2.0 algorithm described in the paper https://arxiv.org/abs/2007.14966. Uses tokens instead of words.
    /// @param candidates A vector of `llama_token_data` containing the candidate tokens, their probabilities (p), and log-odds (logit) for the current position in the generated text.
    /// @param tau  The target cross-entropy (or surprise) value you want to achieve for the generated text. A higher value corresponds to more surprising or less predictable text, while a lower value corresponds to less surprising or more predictable text.
    /// @param eta The learning rate used to update `mu` based on the error between the target and observed surprisal of the sampled word. A larger learning rate will cause `mu` to be updated more quickly, while a smaller learning rate will result in slower updates.
    /// @param mu Maximum cross-entropy. This value is initialized to be twice the target cross-entropy (`2 * tau`) and is updated in the algorithm based on the error between the target and observed surprisal.
    LLAMA_API struct llama_sampler * llama_sampler_init_mirostat_v2(
                            uint32_t   seed,
                               float   tau,
                               float   eta);

    /// @details Initializes a GBNF grammar, see grammars/README.md for details.
    /// @param vocab The vocabulary that this grammar will be used with.
    /// @param grammar_str The production rules for the grammar, encoded as a string. Returns an empty grammar if empty. Returns NULL if parsing of grammar_str fails.
    /// @param grammar_root The name of the start symbol for the grammar.
    LLAMA_API struct llama_sampler * llama_sampler_init_grammar(
            const struct llama_vocab * vocab,
                          const char * grammar_str,
                          const char * grammar_root);

    /// @details Lazy grammar sampler, introduced in https://github.com/ggml-org/llama.cpp/pull/9639
    /// @param trigger_patterns A list of patterns that will trigger the grammar sampler. Pattern will be matched from the start of the generation output, and grammar sampler will be fed content starting from its first match group.
    /// @param trigger_tokens A list of tokens that will trigger the grammar sampler. Grammar sampler will be fed content starting from the trigger token included.
    LLAMA_API struct llama_sampler * llama_sampler_init_grammar_lazy_patterns(
        const struct llama_vocab * vocab,
                      const char * grammar_str,
                      const char * grammar_root,
                     const char ** trigger_patterns,
                            size_t num_trigger_patterns,
               const llama_token * trigger_tokens,
                            size_t num_trigger_tokens);


    /// NOTE: Avoid using on the full vocabulary as searching for repeated tokens can become slow. For example, apply top-k or top-p sampling first.
    LLAMA_API struct llama_sampler * llama_sampler_init_penalties(
                             int32_t   n_vocab,
                             int32_t   penalty_last_n,   // last n tokens to penalize (0 = disable penalty)
                               float   penalty_repeat,   // must be > 0.0, 1.0 = disabled
                               float   penalty_freq,     // must be finite, 0.0 = disabled
                               float   penalty_present); // must be finite, 0.0 = disabled

    /// maximum number of distinct DRY sequence breakers, duplicates not counted
    /// processing each breaker scans the entire vocabulary, so the init cost is O(num_breakers x n_vocab)
    #define LLAMA_DRY_MAX_SEQ_BREAKERS 64

    /// @details No-repeat n-gram sampler. Hard-bans any token that would complete a
    /// previously-seen n-gram sequence within the window. Designed to prevent
    /// DeepSeek-OCR-2 style repetition loops.
    LLAMA_API struct llama_sampler * llama_sampler_init_no_repeat_ngram(
                             int32_t   ngram_size,
                             int32_t   window_size,
              const llama_token * whitelist,
                              size_t   n_whitelist);

    /// @details EOS ramp sampler. Gradually boosts the EOS token logit as generation
    /// progresses, creating soft pressure to stop. Prevents models from filling the
    /// max_tokens budget with hallucinated content.
    /// @param eos_token The EOS token ID to boost
    /// @param strategy  Ramp strategy (0=FRACTION, 1=ENTROPY, 2=HYBRID)
    /// @param max_tokens Total token budget (0 = disabled)
    /// @param threshold When to start ramping (0.0-1.0, fraction of max_tokens; used by FRACTION and HYBRID)
    /// @param max_boost Maximum logit boost
    /// @param entropy_threshold Entropy below which boosting activates (used by ENTROPY and HYBRID)
    /// @param entropy_smoothing EMA smoothing factor (0.0=no smoothing, 0.9=heavy; used by ENTROPY and HYBRID)
    LLAMA_API struct llama_sampler * llama_sampler_init_eos_ramp(
                         llama_token   eos_token,
                             int32_t        strategy,
                             int32_t        max_tokens,
                               float        threshold,
                               float        max_boost,
                               float        entropy_threshold,
                               float        entropy_smoothing);

    ///  @details DRY sampler, designed by p-e-w, as described in: https://github.com/oobabooga/text-generation-webui/pull/5677, porting Koboldcpp implementation authored by pi6am: https://github.com/LostRuins/koboldcpp/pull/982
    LLAMA_API struct llama_sampler * llama_sampler_init_dry(
            const struct llama_vocab *  vocab,
                               float    dry_multiplier,
                               float    dry_base,
                             int32_t    dry_allowed_length,
                             int32_t    dry_penalty_last_n, // last n tokens to penalize (0 = disable penalty)
                          const char ** seq_breakers,
                              size_t    num_breakers);

    /// adaptive-p: select tokens near a configurable target probability over time.
    ///
    /// the adaptive-p sampler transforms the token probability distribution to favor tokens
    /// that fall near a user-configurable probability target.
    ///
    /// internally, the sampler maintains an exponential moving average of the *ORIGINAL*
    /// probabilities of selected tokens at each sampling step. it uses this EMA to compute an
    /// adapted target probability at each sampling step, thus maintaining the desired target
    /// probability over time.
    ///
    /// adaptive-p selects a token ID rather than just mutating candidates, so it must be last
    /// in the sampler chain (like mirostat, dist, greedy).
    ///
    /// only mild truncation before this sampler is recommended. we suggest applying min-p
    /// before adaptive-p as the only other active sampler in the chain.
    ///
    /// @param target select tokens near this probability (valid range 0.0 to 1.0; negative = disabled)
    /// @param decay  EMA decay for adaptation; history ≈ 1/(1-decay) tokens (valid range 0.0 - 0.99)
    /// @param seed   RNG seed
    ///
    /// ref: https://github.com/ggml-org/llama.cpp/pull/17927
    ///
    LLAMA_API struct llama_sampler * llama_sampler_init_adaptive_p(
                               float   target,
                               float   decay,
                            uint32_t   seed);

    LLAMA_API struct llama_sampler * llama_sampler_init_logit_bias(
                             int32_t   n_vocab,
                             int32_t   n_logit_bias,
              const llama_logit_bias * logit_bias);

    // this sampler is meant to be used for fill-in-the-middle infilling
    // it's supposed to be used after top_k + top_p sampling
    //
    // 1. if the sum of the EOG probs times the number of candidates is higher than the sum of the other probs -> pick EOG
    // 2. combine probs of tokens that have the same prefix
    //
    // example:
    //
    // - before:
    //   "hel":   0.5
    //   "hell":  0.2
    //   "hello": 0.1
    //   "dummy": 0.1
    //
    // - after:
    //   "hel":   0.8
    //   "dummy": 0.1
    //
    // 3. discard non-EOG tokens with low prob
    // 4. if no tokens are left -> pick EOT
    //
    LLAMA_API struct llama_sampler * llama_sampler_init_infill(const struct llama_vocab * vocab);

    // Returns the seed used by the sampler if applicable, LLAMA_DEFAULT_SEED otherwise
    LLAMA_API uint32_t llama_sampler_get_seed(const struct llama_sampler * smpl);

    /// @details Sample and accept a token from the idx-th output of the last evaluation
    // For multiple outputs from one sampler, call this function in output order without gaps.
    //
    // Shorthand for:
    //    const auto * logits = llama_get_logits_ith(ctx, idx);
    //    llama_token_data_array cur_p = { ... init from logits ... };
    //    llama_sampler_apply(smpl, &cur_p);
    //    auto token = cur_p.data[cur_p.selected].id;
    //    llama_sampler_accept(smpl, token);
    //    return token;
    // Returns the sampled token
    LLAMA_API llama_token llama_sampler_sample(struct llama_sampler * smpl, struct llama_context * ctx, int32_t idx);

    // TODO: extend in the future
    //LLAMA_API void llama_decode_with_sampler(struct llama_context * ctx, struct llama_sampler * smpl, struct llama_batch batch, ...);

    //
    // Model split
    //

    /// @details Build a split GGUF final path for this chunk.
    ///          llama_split_path(split_path, sizeof(split_path), "/models/ggml-model-q4_0", 2, 4) => split_path = "/models/ggml-model-q4_0-00002-of-00004.gguf"
    //  Returns the split_path length.
    LLAMA_API int32_t llama_split_path(char * split_path, size_t maxlen, const char * path_prefix, int32_t split_no, int32_t split_count);

    /// @details Extract the path prefix from the split_path if and only if the split_no and split_count match.
    ///          llama_split_prefix(split_prefix, 64, "/models/ggml-model-q4_0-00002-of-00004.gguf", 2, 4) => split_prefix = "/models/ggml-model-q4_0"
    //  Returns the split_prefix length.
    LLAMA_API int32_t llama_split_prefix(char * split_prefix, size_t maxlen, const char * split_path, int32_t split_no, int32_t split_count);

    // Print system information
    LLAMA_API const char * llama_print_system_info(void);

    // Set callback for all future logging events.
    // If this is not called, or NULL is supplied, everything is output on stderr.
    // The logger state is global so these functions are NOT thread safe.
    LLAMA_API void llama_log_get(ggml_log_callback * log_callback, void ** user_data);
    LLAMA_API void llama_log_set(ggml_log_callback   log_callback, void *  user_data);

    //
    // Performance utils
    //
    // NOTE: Used by llama.cpp examples/tools, avoid using in third-party apps. Instead, do your own performance measurements.
    //

    struct llama_perf_context_data {
        // ms == milliseconds
        double t_start_ms;  // absolute start time
        double t_load_ms;   // time needed for loading the model
        double t_p_eval_ms; // time needed for processing the prompt
        double t_eval_ms;   // time needed for generating tokens

        int32_t n_p_eval;   // number of prompt tokens
        int32_t n_eval;     // number of generated tokens
        int32_t n_reused;   // number of times a ggml compute graph had been reused
        int32_t n_reallocs_same; // number of graph reallocations during inference with an unchanged graph size
        int32_t n_reallocs_diff; // number of graph reallocations during inference with a changed graph size
    };

    struct llama_perf_sampler_data {
        double t_sample_ms; // time needed for sampling in ms

        int32_t n_sample;   // number of sampled tokens
    };

    LLAMA_API struct llama_perf_context_data llama_perf_context      (const struct llama_context * ctx);
    LLAMA_API void                           llama_perf_context_print(const struct llama_context * ctx);
    LLAMA_API void                           llama_perf_context_reset(      struct llama_context * ctx);

    // NOTE: the following work only with samplers constructed via llama_sampler_chain_init
    LLAMA_API struct llama_perf_sampler_data llama_perf_sampler      (const struct llama_sampler * chain);
    LLAMA_API void                           llama_perf_sampler_print(const struct llama_sampler * chain);
    LLAMA_API void                           llama_perf_sampler_reset(      struct llama_sampler * chain);

    //
    // training
    //

    // function that returns whether or not a given tensor contains trainable parameters
    typedef bool (*llama_opt_param_filter)(const struct ggml_tensor * tensor, void * userdata);

    // always returns true
    LLAMA_API bool llama_opt_param_filter_all(const struct ggml_tensor * tensor, void * userdata);

    struct llama_opt_params {
        uint32_t n_ctx_train; // assumed context size post training, use context size specified in llama_context if 0

        llama_opt_param_filter param_filter; // callback for determining which tensors contain trainable parameters
        void * param_filter_ud;              // userdata for determining which tensors contain trainable parameters

        ggml_opt_get_optimizer_params get_opt_pars; // callback for calculating optimizer parameters
        void * get_opt_pars_ud;                     // userdata for calculating optimizer parameters

        enum ggml_opt_optimizer_type optimizer_type;

        bool gradient_checkpointing; // recompute intermediate activations during backward to save memory

        float max_grad_norm; // global gradient norm clipping threshold (0.0 = disabled, 1.0 = standard)

        uint32_t n_batch_attn; // batch-parallel attention: number of equal-length windows
                               // in ne[3] for independent attention computation (0 = disabled)

        // low precision trainable parameters (docs/training-optimizers.md). Zero = the defaults: F32 parameters only, no master copy.
        enum ggml_opt_master_weights master_weights; // BF16 / F16 parameters: NONE = stochastic rounding, FP32 = an F32 master copy (+4 B/param)
        uint32_t sr_seed;                            // seed of the stochastic rounding RNG (identical on every data parallel rank)
        int32_t  q8_block;                           // adamw8bit / adamw4bit quantisation block (0 = 256)
        bool     train_low_precision;                // also mark BF16 / F16 tensors accepted by param_filter as trainable (the LoRA adapter dtype is set at creation)
        bool     round_nearest;                      // BF16 / F16 without master: round to nearest instead of stochastically (comparison only)
        int32_t  resqadam_rank;                      // ResQAdam principal subspace rank r (1..1024; 0 = 32)
        bool     cautious;                           // Cautious sign-alignment update mask (arXiv:2411.16085)
    };

    // llama_opt_init throws std::runtime_error for a model / configuration it cannot train (today: arch deepseek4 outside its LoRA-only single-process
    // configuration). This asks the same question beforehand, without building anything: returns false and writes the reason (null terminated, truncated to buf_size) when
    // the training would be refused, true when it is supported. use_lora: an adapter is attached or about to be. n_ctx_train 0: the context size.
    LLAMA_API bool llama_opt_supported(const struct llama_context * lctx, uint32_t n_ctx_train, bool use_lora, char * reason, size_t reason_size);

    LLAMA_API void llama_opt_init(struct llama_context * lctx, struct llama_model * model, struct llama_opt_params lopt_params);

    // Free training optimizer state and restore the backend scheduler to inference capacity.
    // Call after training is done (or failed) to release gradient/momentum memory.
    LLAMA_API void llama_opt_cleanup(struct llama_context * lctx);

    // Get the optimizer context for direct manipulation (e.g. ggml_opt_reset after LR finder).
    LLAMA_API ggml_opt_context_t llama_opt_get_context(struct llama_context * lctx);

    // Snapshot/restore trainable parameter data (for LR finder probe-then-discard).
    // Copies all PARAM-flagged tensor data to/from CPU memory.
    // The trainable tensors (model tensors and LoRA A / B flagged as parameters), for checkpoints: writes at most `cap` pointers, returns how many exist.
    LLAMA_API int  llama_opt_trainables(struct llama_context * lctx, struct ggml_tensor ** out, int cap);
    // The next llama_opt_epoch starts at training window `idata` (one-shot): the resume point of a checkpoint taken part-way through an epoch.
    LLAMA_API void llama_opt_set_epoch_start(struct llama_context * lctx, int64_t idata);
    // The next llama_opt_epoch trains up to (not including) window `idata` only (one-shot): a part of an epoch, so that the caller can evaluate between two parts. The held-out loop (the
    // windows from idata_split on) is skipped whenever an end is set; -1 (the default) trains to idata_split and then runs the held-out windows as before.
    LLAMA_API void llama_opt_set_epoch_end(struct llama_context * lctx, int64_t idata);

    struct llama_opt_param_snapshot;
    LLAMA_API struct llama_opt_param_snapshot * llama_opt_snapshot_params(struct llama_context * lctx);
    LLAMA_API void llama_opt_restore_params(struct llama_opt_param_snapshot * snapshot);
    LLAMA_API void llama_opt_free_snapshot(struct llama_opt_param_snapshot * snapshot);

    //
    // data-parallel training across processes (see src/llama-dp.h)
    //
    // N ranks run the same model on different batches; at the end of every accumulation period their gradients are averaged over the ranks (all-reduce on the
    // tensor-parallel transport, F32 wire) before the optimizer step, so every rank applies the same step. rank 0 listens on listen_port, the other ranks
    // connect to hub ("host:port" of rank 0). llama_dp_init blocks until the whole group is connected.
    struct llama_dp;
    struct llama_dp_params {
        int32_t      rank;               // 0 .. world-1
        int32_t      world;              // number of ranks (1 = a no-op group)
        const char * hub;                // rank > 0: "host:port" of rank 0
        uint16_t     listen_port;        // rank 0: port to accept the other ranks on
        int32_t      timeout_ms;         // per collective (0 = 600000): a rank may be minutes behind
        int32_t      connect_timeout_ms; // 0 = 120000
        int32_t      param_sync;         // -1 default (verify), 0 none, 1 verify: compare a checksum of every trainable parameter across the ranks after each step, 2 broadcast rank 0's parameters
        uint64_t     generation;         // the training generation (0 = none): part of the handshake, a rank of another generation cannot join
    };
    LLAMA_API struct llama_dp * llama_dp_init(const struct llama_dp_params * params);
    LLAMA_API void                   llama_dp_free(struct llama_dp * dp);
    // Routes the ZeRO collectives (all-gather, reduce-scatter) of this group through the NCCL provider on this rank's GPU (`device` = index among the GPU devices, < 0 = the first).
    // Needs a build with LLAMA_NCCL=ON. Collective: every rank calls it. With allow_tcp_fallback an NCCL that cannot start on some rank leaves every rank on the TCP star;
    // without it that is an error (false, reason in `why`). Call before llama_opt_set_zero. See docs/multi-gpu-training.md, "Base-weight stage 3".
    LLAMA_API bool                   llama_dp_set_zero_nccl(struct llama_dp * dp, int32_t device, bool allow_tcp_fallback, char * why, size_t why_size);
    // After llama_opt_init and before the first epoch: gradients are reduced over the group. Every rank must run the same number of optimizer steps.
    LLAMA_API void llama_opt_set_dp(struct llama_context * lctx, struct llama_dp * dp);
    // ZeRO sharding on top of the data-parallel group (docs/multi-gpu-training.md, "ZeRO sharding"). Instead of llama_opt_set_dp: stage 1 shards the AdamW state,
    // stage 2 also the gradient; every rank steps only its own range of the trainable parameters and the updated parameters are all-gathered.
    // Stage 3 (FSDP) also shards the TRAINABLE parameters (the adapter tensors): they enter every graph through an in-graph all-gather and are
    // released after use. False with a reason in `why` for anything it cannot do (view / non-contiguous parameters, ...).
    LLAMA_API bool llama_opt_set_zero(struct llama_context * lctx, struct llama_dp * dp, int32_t stage, int64_t window_floats, char * why, size_t why_size);
    // optimizer-state checkpoints (collective). sharded: <path>.rank<R>of<W> per rank; else one full file written by rank 0 that any world size can load.
    LLAMA_API bool llama_opt_zero_save(struct llama_context * lctx, struct llama_dp * dp, const char * path, bool sharded, char * why, size_t why_size);
    LLAMA_API bool llama_opt_zero_load(struct llama_context * lctx, struct llama_dp * dp, const char * path, char * why, size_t why_size);
    struct llama_zero_stats {
        int32_t stage, rank, world;
        int64_t total_elems, lo, hi;
        uint64_t state_bytes, grad_persistent_bytes, grad_step_bytes;
        uint64_t param_bytes;   // trainable-parameter bytes this rank keeps resident: all (stage 1 / 2), its shards (stage 3)
        uint64_t param_bytes_device;   // of param_bytes, the bytes that sit in a device (non-host) buffer
        int64_t iter;
    };
    // Bytes this context holds, by where they live (what the context's own buffers measure: the model, the KV cache / recurrent state, the scheduler's compute buffers; the
    // optimizer's shards, state and gradients are in llama_zero_stats). Not process totals: a CUDA context, the driver's reservations and the allocator's slack are not counted.
    struct llama_device_memory {
        uint64_t device_model, device_context, device_compute;
        uint64_t host_model, host_context, host_compute;
    };
    LLAMA_API bool llama_memory_device_bytes(const struct llama_context * lctx, struct llama_device_memory * out);
    LLAMA_API bool llama_opt_zero_stats(struct llama_context * lctx, struct llama_zero_stats * out);
    // Stage 3 (collective): write the full current value of every trainable tensor back into the model's own tensors, so that saving the adapter, the checksum
    // check and any later read see the trained values. A no-op for stages 0..2.
    LLAMA_API bool llama_opt_zero_materialize(struct llama_context * lctx, struct llama_dp * dp);
    // Base-weight stage 3 (a full fine-tune whose trainable base weights are sharded, no adapter): collective. Rank 0 writes the trained model as one GGUF at `path`,
    // one tensor at a time (every trained weight is all-gathered into a buffer of its own size; the model's own tensors are never written). The other ranks write nothing.
    LLAMA_API bool llama_opt_zero_export_base(struct llama_context * lctx, struct llama_dp * dp, const char * path, char * why, size_t why_size);
    // Stage 3 prefetch (call after llama_opt_set_zero): a worker runs the graph's collectives in graph order so the gather of the next parameters overlaps the compute of
    // the current one; at most `depth` gathered parameters (and `max_staged_bytes` bytes, 0 = no byte limit) wait in staging. depth 0 = off. Same numbers either way.
    LLAMA_API void llama_opt_zero_set_prefetch(struct llama_context * lctx, int32_t depth, uint64_t max_staged_bytes);
    struct llama_zero_prefetch_stats { int64_t gathers, prefetched, wait_ns, comm_ns, staged_peak_bytes, overlap_ns; };
    LLAMA_API bool llama_opt_zero_prefetch_stats(struct llama_context * lctx, struct llama_zero_prefetch_stats * out);
    // True when this context's stage 3 shards the trainable BASE weights (no adapter): the model's own tensors are then stale after training (use the export above).
    LLAMA_API bool llama_opt_zero_base(struct llama_context * lctx);
    // True when every rank holds bit-identical trainable parameters (collective: all ranks call it). On false, why holds the reason.
    LLAMA_API bool llama_dp_check_params(struct llama_context * lctx, struct llama_dp * dp, char * why, size_t why_size);

    //
    // expert-parallel training (see src/llama-ep.h, docs/expert-parallel-training.md)
    //
    // The model was loaded with llama_model_params::ep (its routed expert stacks are this rank's shard). Attach turns the connected data-parallel group `group` into the expert-parallel
    // group (its rank and size must be the loaded EP rank and size); the training graph then sends every (token, expert) pair to the rank that owns the expert and back.
    // mode: 0 = all-to-all, 1 = all-gather + all-reduce. cap_rows: all-to-all receive capacity in rows per rank (0 = the worst case, nothing can overflow).
    // Call after llama_dp_init and before llama_opt_init builds the first graph.
    LLAMA_API bool llama_ep_attach(struct llama_model * model, struct llama_dp * group, int32_t mode, int64_t cap_rows, char * why, size_t why_size);
    // After llama_opt_init: gradients of replicated parameters are all-reduced over the group, expert-local ones are not; verify_params compares a checksum of the replicated parameters every step.
    LLAMA_API void llama_opt_set_ep(struct llama_context * lctx, bool verify_params);
    // Writes the trained model as ONE file with the full expert stacks: every rank's expert shard is gathered tensor by tensor (collective: every rank calls it, only rank 0 writes `path`,
    // peak memory is the largest single tensor). The replicated tensors come from rank 0. False with a reason when the group or the write fails.
    LLAMA_API bool llama_ep_export_model(struct llama_context * lctx, struct llama_dp * group, const char * path, char * why, size_t why_size);
    // Rows received by every EP rank since the last call, summed over the MoE layers (the load balance). Writes at most n values and returns how many it wrote (min(n, ranks)).
    LLAMA_API int32_t llama_ep_take_rows(struct llama_model * model, int64_t * rows, int32_t n);
    // Expert-kernel rows of THIS rank since the last call, summed over the MoE layers: `live` carried a real (token, slot) pair, `processed` is what the expert kernels ran over
    // (live + padding); the padded fraction is 1 - live / processed. Call before the first graph is built to select the dispatch layout: block_rows > 0 = sort-and-compact with
    // that block size (default 8, env LLAMA_EP_BLOCK_ROWS), 0 = the legacy worst-case-capacity layout.
    LLAMA_API void llama_ep_take_pad_stats(struct llama_model * model, int64_t * live, int64_t * processed);
    LLAMA_API void llama_ep_set_block_rows(struct llama_model * model, int32_t block_rows);
    // What loading this model cost this process (W13 M2/M3): bytes read from the GGUF through the read path, tensor bytes held in buffers, tensor bytes that are a read-only file mapping
    // (the frozen PLE table under EP). Any of the out pointers may be null.
    LLAMA_API void llama_model_load_cost(const struct llama_model * model, uint64_t * file_bytes_read, uint64_t * resident_bytes, uint64_t * mapped_bytes);
    // True once a collective of the expert-parallel group failed (the group is then unusable: stop and exit non-zero).
    LLAMA_API bool llama_ep_failed(const struct llama_model * model);

    LLAMA_API void llama_opt_epoch(
            struct llama_context    * lctx,
            ggml_opt_dataset_t        dataset,
            ggml_opt_result_t         result_train,
            ggml_opt_result_t         result_eval,
            int64_t                   idata_split,
            ggml_opt_epoch_callback   callback_train,
            ggml_opt_epoch_callback   callback_eval);

    //
    // embedding fine-tuning (InfoNCE on packed triplet bins)
    //

    struct llama_opt_embd_params {
        float   temperature;      // InfoNCE temperature (tau)
        int32_t n_seq_max_bin;    // padded per-bin sequence count (max over all bins)
        int32_t n_q_max;          // padded per-bin query count
        int32_t n_c_max;          // padded per-bin candidate count
    };

    // One padded bin, host memory. Array lengths are fixed by the params above;
    // tokens/seq_ids/positions have length n_ctx (the training bin size).
    struct llama_opt_embd_bin {
        const llama_token * tokens;
        const int32_t          * seq_ids;
        const int32_t          * positions;
        const int32_t          * pool_idx;    // [n_seq_max_bin]
        const int32_t          * query_idx;   // [n_q_max]
        const int32_t          * cand_idx;    // [n_c_max]
        const float            * labels;      // [n_c_max * n_q_max]
        const float            * sim_mask;    // [n_c_max * n_q_max]
        int32_t                  n_real_q;    // unpadded query count (for loss normalization)
    };

    // Initialize embedding training. `lopt_params` follows llama_opt_init
    // (params filter selects trainable tensors / LoRA); loss type is forced to SUM.
    LLAMA_API void llama_opt_embd_init(
        struct llama_context         * ctx,
        struct llama_model           * model,
        struct llama_opt_params        lopt_params,
        struct llama_opt_embd_params   embd_params);

    // Run one bin: forward + (train ? backward + optimizer step : nothing).
    // Returns loss summed over real queries in *out_loss_sum (divide by n_real_q for mean).
    // Returns false on non-finite loss or allocation failure.
    LLAMA_API bool llama_opt_embd_step(
        struct llama_context            * ctx,
        const struct llama_opt_embd_bin * bin,
        bool                                   train,
        float                                * out_loss_sum);

    // Forward-only: compute pooled, rms-normalized embeddings for every sequence in
    // the bin. out has room for n_seq_max_bin * n_embd floats (padded slots garbage).
    LLAMA_API bool llama_opt_embd_encode(
        struct llama_context            * ctx,
        const struct llama_opt_embd_bin * bin,
        float                                * out);

#ifdef __cplusplus
}
#endif

#endif // LLAMA_H
