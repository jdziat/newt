#pragma once

#include "llama-arch.h"
#include "llama-batch.h"
#include "llama-hparams.h"
#include "llama-adapter.h"
#include "llama-dsv4-dump.h"

#include <cstdint>
#include <vector>
#include <memory>
#include <set>
#include <functional>
#include <map>
#include <unordered_map>

struct ggml_cgraph;
struct ggml_context;
struct ggml_tensor;

struct llama_cparams;
struct llama_layer;

struct llama_memory_context_i;

class llama_kv_cache_context;
class llama_kv_cache_iswa_context;
class llama_memory_recurrent_context;
class llama_memory_hybrid_context;
class llama_memory_hybrid_iswa_context;

// certain models (typically multi-modal) can produce different types of graphs
enum llm_graph_type {
    LLM_GRAPH_TYPE_DEFAULT,
    LLM_GRAPH_TYPE_ENCODER,
    LLM_GRAPH_TYPE_DECODER,
};

enum llm_ffn_op_type {
    LLM_FFN_SILU,
    LLM_FFN_GELU,
    LLM_FFN_RELU,
    LLM_FFN_RELU_SQR,
    LLM_FFN_SWIGLU,
    LLM_FFN_GEGLU,
    LLM_FFN_REGLU,
    LLM_FFN_SWIGLU_OAI_MOE,
};

enum llm_ffn_gate_type {
    LLM_FFN_SEQ,
    LLM_FFN_PAR, // ffn_gate is parallel to ffn_up
};

enum llm_norm_type {
    LLM_NORM,
    LLM_NORM_RMS,
    LLM_NORM_GROUP,
};

// TODO: tmp - need something better to pass the data from the encoder to the decoder
struct llama_cross {
    // the output embeddings from the encoder as a ggml tensor
    // TODO: this needs more work to be correct, for now copy the embeddings data to host memory
    //       ref: https://github.com/ggml-org/llama.cpp/pull/11213#discussion_r1969892524
    //ggml_tensor * t_embd = nullptr;

    int64_t n_embd = 0;
    int64_t n_enc  = 0;

    // embeddings data copied to host memory (tmp)
    std::vector<float> v_embd;

    // needed to construct the cross-attention mask in the decoder
    std::vector<std::set<llama_seq_id>> seq_ids_enc;

    // not cross-attention: the per-token hidden input [n_embd * n_tokens] of a draft head (GLM-5.3 MTP), set by
    // llama_set_input_hidden() for the next decode (llm_graph_input_hidden)
    std::vector<float> v_hidden;
};

struct llm_graph_params;

//
// llm_graph_input
//

class llm_graph_input_i {
public:
    llm_graph_input_i() {
        const char * LLAMA_GRAPH_INPUT_DEBUG = getenv("LLAMA_GRAPH_INPUT_DEBUG");
        debug = LLAMA_GRAPH_INPUT_DEBUG ? atoi(LLAMA_GRAPH_INPUT_DEBUG) : 0;
    }

    virtual ~llm_graph_input_i() = default;

    virtual void set_input(const llama_ubatch * ubatch) = 0;

    // return true if the resulting input tensors using the provided graph parameters would be
    //   the same as the previous input tensors that we have currently stored in the object
    virtual bool can_reuse(const llm_graph_params & params) {
        // returning false here by default will prevent from reusing the graph if the check
        //   for the input type has not been implemented yet
        GGML_UNUSED(params);
        return false;
    }
protected:
    // env: LLAMA_GRAPH_INPUT_DEBUG
    int debug = 0;
};

using llm_graph_input_ptr = std::unique_ptr<llm_graph_input_i>;

class llm_graph_input_embd : public llm_graph_input_i {
public:
    llm_graph_input_embd(int64_t n_embd) : n_embd(n_embd) {}
    virtual ~llm_graph_input_embd() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * tokens = nullptr; // I32 [n_batch]
    ggml_tensor * embd   = nullptr; // F32 [n_embd, n_batch]

    const int64_t n_embd = 0;
};

// per-token hidden state fed to a draft head next to the token ids (GLM-5.3 MTP: the main model's last hidden), F32 [n_embd, n_tokens]
class llm_graph_input_hidden : public llm_graph_input_i {
public:
    llm_graph_input_hidden(const llama_cross * cross) : cross(cross) {}
    virtual ~llm_graph_input_hidden() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * hidden = nullptr; // F32 [n_embd, n_tokens]

    const llama_cross * cross;
};

class llm_graph_input_pos : public llm_graph_input_i {
public:
    llm_graph_input_pos(uint32_t n_pos_per_embd) : n_pos_per_embd(n_pos_per_embd) {}
    virtual ~llm_graph_input_pos() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * pos = nullptr; // I32 [n_batch]

    const uint32_t n_pos_per_embd = 1;
};

// temperature tuning, used by llama4
class llm_graph_input_attn_temp : public llm_graph_input_i {
public:
    llm_graph_input_attn_temp(uint32_t n_attn_temp_floor_scale, float f_attn_temp_scale, float f_attn_temp_offset)
        : n_attn_temp_floor_scale(n_attn_temp_floor_scale), f_attn_temp_scale(f_attn_temp_scale), f_attn_temp_offset(f_attn_temp_offset) {}
    virtual ~llm_graph_input_attn_temp() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * attn_scale = nullptr; // F32 [n_batch]

    const uint32_t n_attn_temp_floor_scale;
    const float    f_attn_temp_scale;
    const float    f_attn_temp_offset;
};

class llm_graph_input_pos_bucket : public llm_graph_input_i {
public:
    llm_graph_input_pos_bucket(const llama_hparams & hparams) : hparams(hparams) {}
    virtual ~llm_graph_input_pos_bucket() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * pos_bucket = nullptr; // I32 [n_batch, n_batch]

    const llama_hparams hparams;
};

class llm_graph_input_pos_bucket_kv : public llm_graph_input_i {
public:
    llm_graph_input_pos_bucket_kv(
            const llama_hparams & hparams,
            const llama_kv_cache_context * mctx) : hparams(hparams), mctx(mctx) {}
    virtual ~llm_graph_input_pos_bucket_kv() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * pos_bucket = nullptr; // I32 [n_kv, n_batch]

    const llama_hparams hparams;

    const llama_kv_cache_context * mctx;
};

class llm_graph_input_out_ids : public llm_graph_input_i {
public:
    llm_graph_input_out_ids(
            const llama_hparams & hparams,
            const llama_cparams & cparams,
            uint32_t n_outputs) : hparams(hparams), cparams(cparams), n_outputs(n_outputs) {}
    virtual ~llm_graph_input_out_ids() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * out_ids; // I32 [n_outputs]

    const llama_hparams hparams;
    const llama_cparams cparams;

    const uint32_t n_outputs;
};

class llm_graph_input_mean : public llm_graph_input_i {
public:
    llm_graph_input_mean(const llama_cparams & cparams) : cparams(cparams) {}
    virtual ~llm_graph_input_mean() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * mean; // F32 [n_batch, n_batch]

    const llama_cparams cparams;
};

class llm_graph_input_cls : public llm_graph_input_i {
public:
    llm_graph_input_cls(const llama_cparams & cparams, const llm_arch arch) : cparams(cparams), arch(arch) {}
    virtual ~llm_graph_input_cls() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * cls; // I32 [n_batch]

    const llama_cparams cparams;
    const llm_arch arch;
};

class llm_graph_input_rs : public llm_graph_input_i {
public:
    llm_graph_input_rs(const llama_memory_recurrent_context * mctx) : mctx(mctx) {}
    virtual ~llm_graph_input_rs() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * s_copy;  // I32 [n_rs]

    // views of s_copy, computed once per graph
    // and shared across layers which use build_rs
    ggml_tensor * s_copy_main;   // I32 [n_seqs]
    ggml_tensor * s_copy_extra;  // I32 [n_rs - n_seqs]

    const llama_memory_recurrent_context * mctx;

    // used in view offsets, need to match for valid graph reuse
    uint32_t head;
    int32_t rs_z;
    bool direct_head = false;
};

class llm_graph_input_cross_embd : public llm_graph_input_i {
public:
    llm_graph_input_cross_embd(
            const llama_cross * cross) : cross(cross) {}
    virtual ~llm_graph_input_cross_embd() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * cross_embd; // F32 [n_embd, n_outputs_enc]

    const llama_cross * cross;
};

class llm_graph_input_attn_no_cache : public llm_graph_input_i {
public:
    llm_graph_input_attn_no_cache(const llama_hparams & hparams, const llama_cparams & cparams) :
        hparams(hparams),
        cparams(cparams) {
    }
    ~llm_graph_input_attn_no_cache() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * get_kq_mask()     const { return self_kq_mask_cnv; }
    ggml_tensor * get_kq_mask_swa() const { return self_kq_mask_swa_cnv; }

    // n_tokens == n_batch
    ggml_tensor * self_kq_mask         = nullptr; // F32 [n_tokens, n_batch/n_stream, 1, n_stream]
    ggml_tensor * self_kq_mask_cnv     = nullptr; //     [n_tokens, n_batch/n_stream, 1, n_stream]
    ggml_tensor * self_kq_mask_swa     = nullptr; // F32 [n_tokens, n_batch/n_stream, 1, n_stream]
    ggml_tensor * self_kq_mask_swa_cnv = nullptr; //     [n_tokens, n_batch/n_stream, 1, n_stream]

    const llama_hparams hparams;
    const llama_cparams cparams;
};

class llm_graph_input_attn_kv : public llm_graph_input_i {
public:
    llm_graph_input_attn_kv(
            const llama_hparams & hparams,
            const llama_cparams & cparams,
            const llama_kv_cache_context * mctx) :
        hparams(hparams),
        cparams(cparams),
        mctx(mctx) {
    }
    ~llm_graph_input_attn_kv() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * get_k_idxs() const { return self_k_idxs; }
    ggml_tensor * get_v_idxs() const { return self_v_idxs; }

    ggml_tensor * get_kq_mask() const { return self_kq_mask_cnv; }

    ggml_tensor * self_k_idxs = nullptr; // I64 [n_batch]
    ggml_tensor * self_v_idxs = nullptr; // I64 [n_batch] or [n_batch*n_embd_v_gqa]

    ggml_tensor * self_kq_mask     = nullptr; // F32 [n_kv, n_batch/n_stream, 1, n_stream]
    ggml_tensor * self_kq_mask_cnv = nullptr; //     [n_kv, n_batch/n_stream, 1, n_stream]

    // note: these have to be copies because in order to be able to reuse a graph, its inputs
    //       need to carry these parameters with them. otherwise, they can point to freed
    //       llm_graph_params from a previous batch, causing stack-use-after-return
    const llama_hparams hparams;
    const llama_cparams cparams;

    const llama_kv_cache_context * mctx;
};

// V-less input for the KV cache
// ref: https://github.com/ggml-org/llama.cpp/pull/19067
class llm_graph_input_attn_k : public llm_graph_input_i {
public:
    llm_graph_input_attn_k(
            const llama_hparams & hparams,
            const llama_cparams & cparams,
            const llama_kv_cache_context * mctx) :
        hparams(hparams),
        cparams(cparams),
        mctx(mctx) {
    }
    ~llm_graph_input_attn_k() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * get_k_idxs() const { return self_k_idxs; }

    ggml_tensor * get_kq_mask() const { return self_kq_mask_cnv; }

    ggml_tensor * self_k_idxs = nullptr; // I64 [n_batch]

    ggml_tensor * self_kq_mask     = nullptr; // F32 [n_kv, n_batch/n_stream, 1, n_stream]
    ggml_tensor * self_kq_mask_cnv = nullptr; //     [n_kv, n_batch/n_stream, 1, n_stream]

    const llama_hparams hparams;
    const llama_cparams cparams;

    const llama_kv_cache_context * mctx;
};

class llm_graph_input_attn_kv_iswa : public llm_graph_input_i {
public:
    llm_graph_input_attn_kv_iswa(
            const llama_hparams & hparams,
            const llama_cparams & cparams,
            const llama_kv_cache_iswa_context * mctx) :
        hparams(hparams),
        cparams(cparams),
        mctx(mctx) {
    }
    ~llm_graph_input_attn_kv_iswa() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * get_k_idxs()     const { return self_k_idxs; }
    ggml_tensor * get_v_idxs()     const { return self_v_idxs; }
    ggml_tensor * get_k_idxs_swa() const { return self_k_idxs_swa; }
    ggml_tensor * get_v_idxs_swa() const { return self_v_idxs_swa; }

    ggml_tensor * get_kq_mask()     const { return self_kq_mask_cnv; }
    ggml_tensor * get_kq_mask_swa() const { return self_kq_mask_swa_cnv; }

    ggml_tensor * self_k_idxs     = nullptr; // I64 [n_batch]
    ggml_tensor * self_v_idxs     = nullptr; // I64 [n_batch] or [n_batch*n_embd_v_gqa]
    ggml_tensor * self_k_idxs_swa = nullptr; // I64 [n_batch]
    ggml_tensor * self_v_idxs_swa = nullptr; // I64 [n_batch] or [n_batch*n_embd_v_gqa]

    ggml_tensor * self_kq_mask         = nullptr; // F32 [n_kv, n_batch/n_stream, 1, n_stream]
    ggml_tensor * self_kq_mask_cnv     = nullptr; //     [n_kv, n_batch/n_stream, 1, n_stream]
    ggml_tensor * self_kq_mask_swa     = nullptr; // F32 [n_kv, n_batch/n_stream, 1, n_stream]
    ggml_tensor * self_kq_mask_swa_cnv = nullptr; //     [n_kv, n_batch/n_stream, 1, n_stream]

    const llama_hparams hparams;
    const llama_cparams cparams;

    const llama_kv_cache_iswa_context * mctx;
};

class llm_graph_input_attn_cross : public llm_graph_input_i {
public:
    llm_graph_input_attn_cross(const llama_cross * cross) : cross(cross) {}
    ~llm_graph_input_attn_cross() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * get_kq_mask_cross() const { return cross_kq_mask_cnv; }

    ggml_tensor * cross_kq_mask     = nullptr; // F32 [n_outputs_enc, n_batch, 1, 1]
    ggml_tensor * cross_kq_mask_cnv = nullptr; // F32 [n_outputs_enc, n_batch, 1, 1]

    const llama_cross * cross = nullptr;
};

class llm_graph_input_mem_hybrid : public llm_graph_input_i {
public:
    llm_graph_input_mem_hybrid(
            const llama_cparams & cparams,
            std::unique_ptr<llm_graph_input_attn_kv> inp_attn,
            std::unique_ptr<llm_graph_input_rs>      inp_rs,
            const llama_memory_hybrid_context *      mctx) :
        inp_attn(std::move(inp_attn)),
        inp_rs(std::move(inp_rs)),
        cparams(cparams),
        mctx(mctx) { }
    virtual ~llm_graph_input_mem_hybrid() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    std::unique_ptr<llm_graph_input_attn_kv> inp_attn;
    std::unique_ptr<llm_graph_input_rs>      inp_rs;

    llm_graph_input_attn_kv * get_attn() const { return inp_attn.get(); }
    llm_graph_input_rs      * get_recr() const { return inp_rs.get(); }

    const llama_cparams cparams;

    const llama_memory_hybrid_context * mctx;
};

class llm_graph_input_mem_hybrid_k : public llm_graph_input_i {
public:
    llm_graph_input_mem_hybrid_k(
            const llama_cparams & cparams,
            std::unique_ptr<llm_graph_input_attn_k> inp_attn,
            std::unique_ptr<llm_graph_input_rs>      inp_rs,
            const llama_memory_hybrid_context *      mctx) :
        inp_attn(std::move(inp_attn)),
        inp_rs(std::move(inp_rs)),
        cparams(cparams),
        mctx(mctx) { }
    virtual ~llm_graph_input_mem_hybrid_k() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    std::unique_ptr<llm_graph_input_attn_k> inp_attn;
    std::unique_ptr<llm_graph_input_rs>      inp_rs;

    llm_graph_input_attn_k * get_attn() const { return inp_attn.get(); }
    llm_graph_input_rs      * get_recr() const { return inp_rs.get(); }

    const llama_cparams cparams;

    const llama_memory_hybrid_context * mctx;
};

class llm_graph_input_mem_hybrid_iswa : public llm_graph_input_i {
public:
    llm_graph_input_mem_hybrid_iswa(
            const llama_cparams & cparams,
            std::unique_ptr<llm_graph_input_attn_kv_iswa> inp_attn,
            std::unique_ptr<llm_graph_input_rs>          inp_rs,
            const llama_memory_hybrid_iswa_context *     mctx) :
        inp_attn(std::move(inp_attn)),
        inp_rs(std::move(inp_rs)),
        cparams(cparams),
        mctx(mctx) { }
    virtual ~llm_graph_input_mem_hybrid_iswa() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    std::unique_ptr<llm_graph_input_attn_kv_iswa> inp_attn;
    std::unique_ptr<llm_graph_input_rs>          inp_rs;

    llm_graph_input_attn_kv_iswa * get_attn() const { return inp_attn.get(); }
    llm_graph_input_rs           * get_recr() const { return inp_rs.get(); }

    const llama_cparams cparams;

    const llama_memory_hybrid_iswa_context * mctx;
};

class llm_graph_input_sampling : public llm_graph_input_i {
public:
    llm_graph_input_sampling(std::map<llama_seq_id, llama_sampler *> samplers) :
        samplers(std::move(samplers)) { }
    virtual ~llm_graph_input_sampling() = default;

    void set_input(const llama_ubatch * ubatch) override;
    bool can_reuse(const llm_graph_params & params) override;

    std::map<llama_seq_id, llama_sampler *> samplers;
};

//
// llm_graph_result
//

// these objects deliver the result from the graph build process back to the llama_context
// note that the input tensors created for the graph are referenced here - the goal is to be able to populate their
//   specific data, by calling the set_inputs() method
// along with the input tensors, the object also provides commonly used outputs tensors, such as logits, embeddings, etc.
//   these are used by the llama_context to extact the relevant data, based on the compute parameters

// callback that allows us to apply custom logic to each tensor (e.g. ggml-alloc, offloading, etc.)
using llm_graph_cb = std::function<void(const llama_ubatch & ubatch, ggml_tensor * cur, const char * name, int il)>;

class llm_graph_result;

// LittleBit (docs/littlebit/format.md): a linear stored as binary factors instead of a dense matrix. One path is
// W = diag(h) U_sign diag(l) V_sign^T diag(g); a layer with a residual path has a second one that is summed.
struct llama_littlebit_path {
    struct ggml_tensor * u = nullptr; // I8 [ceil(r/8), d_out], packed signs
    struct ggml_tensor * v = nullptr; // I8 [ceil(r/8), d_in]
    struct ggml_tensor * h = nullptr; // F16 [d_out]
    struct ggml_tensor * g = nullptr; // F16 [d_in]
    struct ggml_tensor * l = nullptr; // F16 [r]
};

// Tequila 1.58-bit (TQ1_58) or BITCOS (~1.48 bpw) ternary linear:
//   TQ1_58: packed 5-trit-per-byte I8 stream + per-row/per-tensor scale + optional folded deadzone bias.
//   BITCOS: LSB-first presence bitmap + compacted sign stream + row_nz_off + per-row/per-tensor scale + optional folded bias.
struct llama_tequila_linear {
    struct ggml_tensor * packed = nullptr; // I8 [ceil(d_in/5), d_out] (2D) or [ceil(d_in/5), d_out, n_expert] (3D)
    struct ggml_tensor * scales = nullptr; // F16/F32 [d_out] or [1] (2D), [d_out, n_expert] or [1, n_expert] (3D)
    struct ggml_tensor * bias   = nullptr; // optional F32/F16 [d_out] (2D) or [d_out, n_expert] (3D)
    // BITCOS zero-density ternary packing (~1.48 bpw) fields (active when bitcos_bitmap != nullptr)
    struct ggml_tensor * bitcos_bitmap     = nullptr; // I8 [(d_in+7)/8, d_out] (2D) or [(d_in+7)/8, d_out, n_expert] (3D)
    struct ggml_tensor * bitcos_signs      = nullptr; // I8 [max(1, (total_nz+7)/8)]
    struct ggml_tensor * bitcos_row_nz_off = nullptr; // I32 [d_out + 1] (2D) or [d_out * n_expert + 1] (3D)
    struct ggml_tensor * bitcos_scales     = nullptr; // F16/F32 [d_out] or [1] (2D), [d_out, n_expert] or [1, n_expert] (3D)
    struct ggml_tensor * bitcos_bias       = nullptr; // optional F32/F16 [d_out] (2D) or [d_out, n_expert] (3D) (folded tequila + kbvq bias)
    int64_t              d_in   = 0;       // exact input feature dimension

    bool is_bitcos() const { return bitcos_bitmap != nullptr; }
};

// NestQuant 8D Gosset E8 nested lattice linear (E8 / q*E8, q in {2, 3, 4}) + optional SVDQuant FP16 low-rank outlier branch.
struct llama_nestquant_e8_linear {
    struct ggml_tensor * codes        = nullptr; // I8 (q=2) or I16 (q=3/4) [d_in/8, d_out(, n_expert)]
    struct ggml_tensor * scales       = nullptr; // F16 [d_in/group_size, d_out(, n_expert)]
    struct ggml_tensor * l1           = nullptr; // optional F16 [rank, d_out(, n_expert)]
    struct ggml_tensor * l2           = nullptr; // optional F16 [d_in, rank(, n_expert)]
    int32_t              q            = 4;
    int32_t              group_size   = 128;
    int64_t              d_in         = 0;
    int32_t              rank         = 0;
    int32_t              hadamard_dim = 0;
};

// FLUTE pre-expanded SRAM-LUT linear (bits in {2, 4}) + optional SVDQuant FP16 low-rank outlier branch.
struct llama_flute_linear {
    struct ggml_tensor * packed     = nullptr; // I8 [d_in/(8/bits), d_out(, n_expert)]
    struct ggml_tensor * scales     = nullptr; // F16 [d_in/group_size, d_out(, n_expert)]
    struct ggml_tensor * vec_lut    = nullptr; // F32 [256 * (8/bits)]
    struct ggml_tensor * l1         = nullptr; // optional F16 [rank, d_out(, n_expert)]
    struct ggml_tensor * l2         = nullptr; // optional F16 [d_in, rank(, n_expert)]
    int32_t              bits       = 2;
    int32_t              group_size = 128;
    int64_t              d_in       = 0;
    int32_t              rank       = 0;
};

// QTIP Viterbi bitshift trellis VQ linear.
struct llama_qtip_linear {
    struct ggml_tensor * packed_bits = nullptr; // I8 [(d_in*R+7)/8, d_out(, n_expert)]
    struct ggml_tensor * scales      = nullptr; // F16 [d_in/group_size, d_out(, n_expert)]
    struct ggml_tensor * init_states = nullptr; // I16 [d_in/group_size, d_out(, n_expert)]
    struct ggml_tensor * codebook    = nullptr; // F32 [1 << L]
    int64_t              d_in        = 0;
    int32_t              L           = 10;
    int32_t              R           = 2;
    int32_t              group_size  = 256;
};

// Cross-expert (3D [E, d_out, d_in]) and cross-layer (4D [L, E, d_out, d_in]) Tucker shared-subspace overlay.
// Computes y_tucker(x, e) = scale[e] * U_out @ C[e] @ (U_in^T @ x), where:
//   - Direct per-expert core (u_e == nullptr): core [r_in, r_out, n_expert]
//   - Factorized mode-3/4 core (u_e != nullptr): sum_{k=0}^{r_e-1} u_e[k, e] * core[:, :, k] with core [r_in, r_out, r_e]
// U_in, U_out (and optionally core) may be shared across layers in a 4D layer group (`tucker_group.{g}.{proj}.*`),
// and U_in may be shared across gate and up projections (`ffn_gu_exps.weight.tucker.u_in`).
struct llama_tucker_linear {
    struct ggml_tensor * u_in  = nullptr; // [d_in, r_in]        (F16 / Q8_0 / F32)
    struct ggml_tensor * u_out = nullptr; // [r_out, d_out]      (F16 / Q8_0 / F32)
    struct ggml_tensor * core  = nullptr; // [r_in, r_out, r_e]  (F16 / Q8_0 / Q4_K / F32)
    struct ggml_tensor * u_e   = nullptr; // optional [r_e, n_expert] (F32 / F16)
    struct ggml_tensor * scale = nullptr; // optional [n_expert]      (F32 / F16)
    int64_t              d_in  = 0;
    int64_t              d_out = 0;

    bool is_active() const { return u_in != nullptr && u_out != nullptr && core != nullptr; }
};

struct ggml_tensor * llama_build_tucker_core_id(
        struct ggml_context * ctx0,
        const llama_tucker_linear & tucker,
        struct ggml_tensor * cur,
        struct ggml_tensor * ids,
        struct ggml_tensor * z_in_cached = nullptr);

struct ggml_tensor * llama_build_tucker_mm_id(
        struct ggml_context * ctx0,
        const llama_tucker_linear & tucker,
        struct ggml_tensor * cur,
        struct ggml_tensor * ids,
        struct ggml_tensor * z_in_cached = nullptr);

using llama_tequila_map = std::unordered_map<const struct ggml_tensor *, llama_tequila_linear>;

// TD-MoE 3D Cross-Expert Tucker Decomposition (ICLR 2026):
//   W[e] ~= U_shared @ Core[e] @ V_shared^T
//   v:    [d_in,  r_in]         (row-major [r_in, d_in], projected ONCE for all active experts when cur->ne[1] == 1)
//   core: [r_in,  r_out, E]     (row-major [E, r_out, r_in], F16 / Q8_0 / Q4_K)
//   u:    [r_out, d_out]        (row-major [d_out, r_out], F16 / BF16 / F32)
struct llama_tdmoe_linear {
    struct ggml_tensor * v    = nullptr;
    struct ggml_tensor * core = nullptr;
    struct ggml_tensor * u    = nullptr;
};

// FlatQuant + OSTQuant Learnable Kronecker Affine Outlier Flattening (ICML 2025/2026):
//   x' = ost_scale * ((pl (x) pr) (ost_pre_scale * x))
//   pl: [d_l, d_l] (F32), pr: [d_r, d_r] (F32), d_l * d_r == d_in
struct llama_flatquant_ost {
    struct ggml_tensor * pl            = nullptr;
    struct ggml_tensor * pr            = nullptr;
    struct ggml_tensor * ost_scale     = nullptr;
    struct ggml_tensor * ost_pre_scale = nullptr;
};

struct llama_littlebit_linear {
    llama_littlebit_path primary;
    llama_littlebit_path residual; // residual.u == nullptr when the layer has no residual path
    llama_littlebit_path shared;   // optional cross-expert shared basis (2D single or 3D K-cluster Sub-MoE; shared.u == nullptr if absent)
    struct ggml_tensor * shared_alpha     = nullptr; // optional per-expert scalar gate [n_expert] for shared basis
    struct ggml_tensor * shared_group_ids = nullptr; // optional I32 [n_expert] mapping expert id to shared cluster id in [0, K)
    // Optional KBVQ-MoE channel-wise affine bias correction: F32/F16 [d_out] (2D) or [d_out, n_expert] (3D)
    struct ggml_tensor * bias             = nullptr;
    // Optional SpQR / Apple Super-Weights sparse CSR residual:
    //   2D: row_ptr I32 [d_out + 1], col_idx I32 [nnz], val F16/F32 [nnz]
    //   3D: row_ptr I32 [d_out * n_expert + 1] (cumulative), col_idx I32 [total_nnz], val F16/F32 [total_nnz]
    struct ggml_tensor * sparse_row_ptr   = nullptr;
    struct ggml_tensor * sparse_col_idx   = nullptr;
    struct ggml_tensor * sparse_val       = nullptr;
    // Optional intra-layer Super-Expert mixed-precision bypass (3D MoE stacks only):
    //   se_ids: I32 [n_se] expert IDs in [0, n_expert) overridden with high-precision dense se_weights
    //   se_weights: high-precision weight tensor [d_in, d_out, n_se] (Q8_0 / Q4_K / F16 / F32 / ...)
    struct ggml_tensor * se_ids           = nullptr;
    struct ggml_tensor * se_weights       = nullptr;
    // Optional Tequila 1.58-bit (TQ1_58) linear (used when primary.u == nullptr)
    llama_tequila_linear tequila;
    // Optional NestQuant E8, FLUTE SRAM-LUT, and QTIP Trellis VQ linears (used when primary.u == nullptr)
    llama_nestquant_e8_linear nestquant_e8;
    llama_flute_linear        flute;
    llama_qtip_linear         qtip;
    // Optional TD-MoE 3D Cross-Expert Tucker linear (used when primary.u == nullptr)
    llama_tdmoe_linear        tdmoe;
    // Optional FlatQuant + OSTQuant online Kronecker activation flattening (orthogonal to weight format)
    llama_flatquant_ost       flatquant;
    // Optional native GGML weight (e.g. Q4_K / Q5_K / Q6_K) when Tier-2 overlays (.se_ids/.se_weights, .lb.bias, .lb.sparse_*, .tucker.*, .fq.*)
    // are attached directly to a standard 2D/3D tensor (used when primary.u == nullptr).
    struct ggml_tensor * dense_weight     = nullptr;
    // Optional 3D/4D cross-expert & cross-layer Tucker shared-subspace branch (composable with any residual quantizer or standalone).
    llama_tucker_linear tucker;
    int act_bits = 16;                  // activation precision (GGUF key littlebit.act_bits; 16: none), plain linears only
};

// weight tensor as the layer structs hold it (a shape-only placeholder, never allocated) -> its factors
using llama_littlebit_map = std::unordered_map<const struct ggml_tensor *, llama_littlebit_linear>;

struct llm_graph_params {
    llm_arch arch = LLM_ARCH_UNKNOWN;

    llama_hparams hparams;
    llama_cparams cparams;

    llama_ubatch ubatch; // note: intentionally make a copy

    llm_graph_type gtype;

    ggml_backend_sched_t sched;
    ggml_backend_t backend_cpu;

    const llama_adapter_cvec     * cvec;
    const llama_adapter_loras    * loras;
    const llama_memory_context_i * mctx;
    const llama_cross            * cross;

    const std::vector<llama_layer> * layers = nullptr; // for sketch attention weights

    const llama_littlebit_map * littlebit = nullptr; // null or empty: every linear is dense

    std::map<llama_seq_id, llama_sampler *> samplers;

    static bool samplers_equal(
          const std::map<llama_seq_id, llama_sampler *> & lhs,
          const std::map<llama_seq_id, llama_sampler *> & rhs) {
        if (lhs.size() != rhs.size()) {
            return false;
        }
        for (const auto & [seq_id, sampler] : lhs) {
            auto it = rhs.find(seq_id);
            if (it == rhs.end() || it->second != sampler) {
                return false;
            }
        }
        return true;
    }

    uint32_t n_outputs;

    llm_graph_cb cb;

    llm_graph_result * res;

    // ZeRO stage 3: the optimizer context whose parameter shards the trainable adapter tensors are read through (ggml_opt_zero_param); null = read them directly
    struct ggml_opt_context * zero3_opt = nullptr;
    // base-weight ZeRO stage 3 (full fine-tune): the model whose trainable weight slots are replaced by their gather nodes for the lifetime of the graph context (null = the
    // base weights are read directly). Needs zero3_opt. The model is modified in place and restored by ~llm_graph_context, under one process-wide lock.
    struct llama_model * zero3_base_model = nullptr;

    // Optional standalone Tequila 1.58-bit map (note: the GGUF model loader also registers TQ1_58 layers inside `littlebit`)
    const llama_tequila_map * tequila = nullptr;

    // Optional DynaExq async FP8/F16 hot-expert promotion runtime (non-null when --dynaexq-budget-gb > 0)
    const struct llama_dynaexq_model_runtime * dynaexq = nullptr;

    // return true if the "other" params would result in a graph with the same topology as with the current params
    //   having the same topology allows us to reuse the graph in some cases
    bool allow_reuse(const llm_graph_params & other) const {
        // first check the ubatch
        bool can_reuse_ubatch =
            ubatch.equal_seqs() == other.ubatch.equal_seqs() &&
            ubatch.n_tokens     == other.ubatch.n_tokens &&
            ubatch.n_seq_tokens == other.ubatch.n_seq_tokens &&
            ubatch.n_seqs       == other.ubatch.n_seqs &&
            ubatch.n_seqs_unq   == other.ubatch.n_seqs_unq &&
            ubatch.zaya_sf_n_verify == other.ubatch.zaya_sf_n_verify &&
            (
                (!ubatch.token && !other.ubatch.token) ||
                (!ubatch.embd  && !other.ubatch.embd)
            );

        // when we split the batch using "equal_seqs" we have to verify that the participating sequences are the same
        //   the reason is because the set of attention streams would be different for different sequences
        if (can_reuse_ubatch && ubatch.equal_seqs()) {
            if (!ubatch.data || !other.ubatch.data) {
                // if the old ubatch does not own it's data, then we cannot guarantee that it is still alive, and
                //   therefore we cannot perform the sequence id check. normally should never happen
                can_reuse_ubatch = false;
            } else {
                for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                    can_reuse_ubatch &= ubatch.seq_id_unq[s] == other.ubatch.seq_id_unq[s];
                }
            }
        }

        if (!can_reuse_ubatch) {
            return false;
        }

        if (n_outputs != other.n_outputs) {
            return false;
        }

        if (!samplers_equal(samplers, other.samplers)) {
            return false;
        }

        if (samplers.size() > 0) {
            if (!ubatch.data || !other.ubatch.data) {
                return false;
            }

            // check that the outputs are the same for all samplers
            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                if (ubatch.output[i]    != other.ubatch.output[i] ||
                    ubatch.seq_id[i][0] != other.ubatch.seq_id[i][0]) {
                    return false;
                }
            }
        }

        return
            cparams.embeddings      == other.cparams.embeddings      &&
            cparams.causal_attn     == other.cparams.causal_attn     &&
            cparams.skip_ffn_above  == other.cparams.skip_ffn_above  &&
            arch  == other.arch  &&
            gtype == other.gtype &&
            cvec  == other.cvec  &&
            loras == other.loras &&
            cross == other.cross;
    }
};

class llm_graph_result {
public:
    llm_graph_result(int64_t max_nodes);

    virtual ~llm_graph_result() = default;

    ggml_tensor * get_inp_tokens()  const { return t_inp_tokens; }
    ggml_tensor * get_logits()      const { return t_logits; }
    ggml_tensor * get_embd()        const { return t_embd; }
    ggml_tensor * get_embd_raw()    const { return t_embd_raw; }
    ggml_tensor * get_embd_pooled() const { return t_embd_pooled; }

    ggml_cgraph  * get_gf()  const { return gf; }
    ggml_context * get_ctx() const { return ctx_compute.get(); }

    int64_t get_max_nodes() const;

    void reset();

    void set_inputs(const llama_ubatch * ubatch);
    void set_outputs();

    // try to update the existing graph result using the new graph parameters in order to reuse it
    // this can only be done if we determine that the resulting graph using the new graph parameters
    //   would be identical to the existing graph. in that case, we simply have to update the memory
    //   contexts of the input tensors of the graph and we can reuse it for another computation
    // return true if the graph was updated and can be reused
    bool can_reuse(const llm_graph_params & params);

    llm_graph_input_i * add_input(llm_graph_input_ptr input);

    void set_params(const llm_graph_params & params);

    // important graph nodes
    ggml_tensor * t_inp_tokens  = nullptr;
    ggml_tensor * t_inp_embd    = nullptr; // [n_embd_inp, n_tokens]
    ggml_tensor * t_logits      = nullptr;
    ggml_tensor * t_embd        = nullptr;
    ggml_tensor * t_embd_raw    = nullptr; // pre-norm hidden state (before output_norm), used by MTP
    ggml_tensor * t_dsv4_hid    = nullptr; // deepseek4 DSpark tap over EVERY ubatch row [n_target * n_embd, n_tokens] (host ring, llama_dsv4_hidden_row)
    ggml_tensor * t_embd_pooled = nullptr;

    std::map<llama_seq_id, ggml_tensor*> t_sampled_logits;
    std::map<llama_seq_id, ggml_tensor*> t_candidates;
    std::map<llama_seq_id, ggml_tensor*> t_sampled;
    std::map<llama_seq_id, ggml_tensor*> t_sampled_probs;

    // MoE expert tracking: layer index -> selected_experts tensor [n_expert_used, n_tokens] I32
    std::map<int, ggml_tensor*> t_moe_topk;

    // Shortcut head hidden states: head_index → [n_embd, n_outputs] tensor.
    // Always populated for every loaded shortcut head.
    std::map<int, ggml_tensor*> t_shortcut_hidden;

    // Shortcut head logits: head_index → [n_vocab, n_outputs] tensor.
    // Only populated for the primary head (lm_head computed).
    std::map<int, ggml_tensor*> t_shortcut_logits;

    // In-graph shortcut predictions (primary head only):
    // argmax token [n_outputs] I32, Herfindahl confidence [1, n_outputs] F32.
    std::map<int, ggml_tensor*> t_shortcut_token;
    std::map<int, ggml_tensor*> t_shortcut_confidence;

    // EAGLE3: layer output tensors for intermediate hidden state extraction
    // layer_idx -> l_out tensor [n_embd, n_tokens]
    std::map<int32_t, ggml_tensor*> t_layer_outputs;

    // deepseek4 debug dump (LLAMA_DSV4_DUMP_LAYERS, src/llama-dsv4-dump.h): graph outputs read after compute, and the target directory
    std::vector<dsv4_dump_tensor> t_dsv4_dump;
    std::string dsv4_dump_dir;
    std::string dsv4_act_sim;   // the resolved activation-simulation mode the graph was built with (dump manifest)

    std::vector<llm_graph_input_ptr> inputs;

    ggml_context_ptr ctx_compute;

    // memory buffers used to evaluate the model
    std::vector<uint8_t> buf_compute_meta;

    ggml_cgraph * gf;

    int64_t max_nodes;

private:
    // keep a copy of the previous graph parameters
    // we will use this to determine whether the graph can be reused by comparing them with the new parameters
    // note: these are updated after constructing the new graph
    llm_graph_params params;

    // env: LLAMA_GRAPH_RESULT_DEBUG
    int debug = 0;
};

using llm_graph_result_ptr = std::unique_ptr<llm_graph_result>;

//
// llm_graph_context
//

// used in build_rs to properly order writes and avoid unnecessary copies
using llm_graph_get_rows_fn = std::function<ggml_tensor * (ggml_context *, ggml_tensor * states, ggml_tensor * ids)>;

struct llm_graph_context {
    const llm_arch arch;

    // expert parallelism (src/llama-ep.h): set by an architecture builder that supports it (qwen4exp) to the model's EP state; build_moe_ffn then sends the (token, slot) rows
    // to the ranks that own their experts. Null (the default): the plain single-process MoE block.
    struct ep_state * ep = nullptr;

    const llama_hparams & hparams;
    const llama_cparams & cparams;
    const llama_ubatch  & ubatch;

    const int64_t n_embd;
    const int64_t n_layer;
    const int64_t n_rot;
    const int64_t n_ctx;       // user-specified context size (can be different from n_ctx_train)
    const int64_t n_head;
    const int64_t n_head_kv;
    const int64_t n_embd_head_k;
    const int64_t n_embd_k_gqa;
    const int64_t n_embd_head_v;
    const int64_t n_embd_v_gqa;
    const int64_t n_expert;
    const int64_t n_expert_used;

    const float freq_base;
    const float freq_scale;
    const float ext_factor;
    const float attn_factor;
    const float beta_fast;
    const float beta_slow;
    const float norm_eps;
    const float norm_rms_eps;

    const int64_t n_tokens;
    const int64_t n_outputs;
    const int32_t n_ctx_orig; // yarn

    const enum llama_pooling_type pooling_type;
    const enum llama_rope_type    rope_type;

    ggml_backend_sched_t sched;

    ggml_backend_t backend_cpu; // TODO: needed by build_attn_mha, figure out a way to remove?

    const llama_adapter_cvec     * cvec;
    const llama_adapter_loras    * loras;
    const llama_memory_context_i * mctx;
    const llama_cross            * cross;

    const std::vector<llama_layer> * layers; // for sketch attention weights

    const llama_littlebit_map * littlebit; // see llm_graph_params::littlebit
    const llama_tequila_map   * tequila;   // see llm_graph_params::tequila
    const struct llama_dynaexq_model_runtime * dynaexq; // see llm_graph_params::dynaexq

    struct ggml_opt_context * zero3_opt; // see llm_graph_params::zero3_opt
    // the tensor a trainable adapter factor is read through: itself, or (ZeRO stage 3) the gathered full tensor of its shard
    ggml_tensor * lora_w(ggml_tensor * t) const;

    // base-weight ZeRO-3: slots of the model replaced by gather nodes, with the tensor each held before (restored by the destructor)
    std::vector<std::pair<struct ggml_tensor **, struct ggml_tensor *>> zero3_base_saved;
    bool zero3_base_locked = false;
    void zero3_base_swap(struct llama_model * model);

    std::map<llama_seq_id, llama_sampler *> samplers;

    const llm_graph_cb & cb_func;

    llm_graph_result * res;

    ggml_context * ctx0 = nullptr;
    ggml_cgraph  * gf   = nullptr;

    llm_graph_context(const llm_graph_params & params);
    virtual ~llm_graph_context();

    void cb(ggml_tensor * cur, const char * name, int il) const;

    //
    // common
    //

    ggml_tensor * build_cvec(
             ggml_tensor * cur,
                     int   il) const;

    // y = W x for a LittleBit expert stack: ggml_littlebit_mul_mat_id per path, residual path added
    ggml_tensor * build_littlebit_mm_id(
            const llama_littlebit_linear & lb,
            ggml_tensor * cur,
            ggml_tensor * ids,
            bool skip_tucker = false,
            ggml_tensor * tucker_y_pre = nullptr) const;

    // y = W x for a LittleBit linear: ggml_littlebit_mul_mat per path, residual path added
    ggml_tensor * build_littlebit_mm(
            const llama_littlebit_linear & lb,
            ggml_tensor * cur) const;

    // y = W x for a Tequila 1.58-bit (TQ1_58) linear or MoE expert stack
    ggml_tensor * build_tequila_mm(
            const llama_tequila_linear & tq,
            ggml_tensor * cur) const;

    ggml_tensor * build_tequila_mm_id(
            const llama_tequila_linear & tq,
            ggml_tensor * cur,
            ggml_tensor * ids) const;

    // do mat_mul, while optionally apply lora

    ggml_tensor * build_lora_mm(
              ggml_tensor * w,
              ggml_tensor * cur) const;

    // do mat_mul_id, while optionally apply lora
    ggml_tensor * build_lora_mm_id(
              ggml_tensor * w,   // ggml_tensor * as
              ggml_tensor * cur, // ggml_tensor * b
              ggml_tensor * ids,
              bool          skip_tucker  = false,
              ggml_tensor * tucker_y_pre = nullptr) const;

    const llama_littlebit_linear * find_littlebit_linear(const ggml_tensor * w) const;

    // Pre-expand Tucker residuals for MoE gate+up (sharing U_in when gate and up point to the same u_in)
    // so downstream FLUTE/QTIP Gate+Up+SwiGLU kernels remain contiguous and fuse into a single launch.
    void build_tucker_gate_up_pre(
              ggml_tensor * up_w,
              ggml_tensor * gate_w,
              ggml_tensor * cur,
              ggml_tensor * ids,
              ggml_tensor *& y_tk_up,
              ggml_tensor *& y_tk_gate) const;

    // Hoist shared ffn_down.tucker.u_out outside the MoE weighted sum:
    // U_out @ (sum_s w_s * (1 - se_mask[s]) * z_core[s]), cutting down.u_out work by n_expert_used.
    ggml_tensor * build_tucker_down_hoist(
              ggml_tensor * down_w,
              ggml_tensor * cur,
              ggml_tensor * ids,
              ggml_tensor * weights) const;

    ggml_tensor * build_norm(
             ggml_tensor * cur,
             ggml_tensor * mw,
             ggml_tensor * mb,
           llm_norm_type   type,
                     int   il) const;

    ggml_tensor * build_ffn(
             ggml_tensor * cur,
             ggml_tensor * up,
             ggml_tensor * up_b,
             ggml_tensor * up_s,
             ggml_tensor * gate,
             ggml_tensor * gate_b,
             ggml_tensor * gate_s,
             ggml_tensor * down,
             ggml_tensor * down_b,
             ggml_tensor * down_s,
             ggml_tensor * act_scales,
         llm_ffn_op_type   type_op,
       llm_ffn_gate_type   type_gate,
                     int   il) const;

    // build MoE FFN without bias tensors
    ggml_tensor * build_moe_ffn(
             ggml_tensor * cur,
             ggml_tensor * gate_inp,
             ggml_tensor * up_exps,
             ggml_tensor * gate_exps,
             ggml_tensor * down_exps,
             ggml_tensor * exp_probs_b,
                 int64_t   n_expert,
                 int64_t   n_expert_used,
         llm_ffn_op_type   type_op,
                    bool   norm_w,
                    bool   scale_w,
                   float   w_scale,
            llama_expert_gating_func_type gating_op,
                     int   il,
             ggml_tensor * probs_in = nullptr) const;

    ggml_tensor * build_moe_ffn(
             ggml_tensor * cur,
             ggml_tensor * gate_inp,
             ggml_tensor * gate_inp_b,
             ggml_tensor * up_exps,
             ggml_tensor * up_exps_b,
             ggml_tensor * gate_exps,
             ggml_tensor * gate_exps_b,
             ggml_tensor * down_exps,
             ggml_tensor * down_exps_b,
             ggml_tensor * exp_probs_b,
                 int64_t   n_expert,
                 int64_t   n_expert_used,
         llm_ffn_op_type   type_op,
                    bool   norm_w,
                    bool   scale_w,
                   float   w_scale,
            llama_expert_gating_func_type gating_op,
                     int   il,
             ggml_tensor * probs_in = nullptr) const;

    //
    // inputs
    //

    ggml_tensor * build_inp_embd(ggml_tensor * tok_embd) const;
    ggml_tensor * build_inp_pos() const;
    ggml_tensor * build_inp_attn_scale() const;
    ggml_tensor * build_inp_out_ids() const;
    ggml_tensor * build_inp_mean() const;
    ggml_tensor * build_inp_cls() const;

    ggml_tensor * build_inp_cross_embd() const;
    ggml_tensor * build_inp_pos_bucket_enc() const;
    ggml_tensor * build_inp_pos_bucket_dec() const;
    ggml_tensor * build_pos_bias(ggml_tensor * pos_bucket, ggml_tensor * attn_rel_b) const;

    //
    // attention
    //

    ggml_tensor * build_attn_mha(
            ggml_tensor * q,       // [n_embd_head_q, n_head_q, n_tokens]
            ggml_tensor * k,       // [n_embd_head_k, n_head_k, n_tokens]
            ggml_tensor * v,       // [n_embd_head_v, n_head_v, n_tokens] (v_trans == false)
            ggml_tensor * kq_b,
            ggml_tensor * kq_mask,
            ggml_tensor * sinks,   // [n_head_q]
            ggml_tensor * v_mla,   // [n_embd_head_v_mla, n_embd_head_v, n_head_v]
                  float   kq_scale,
                    int   il) const;

    llm_graph_input_attn_no_cache * build_attn_inp_no_cache() const;

    ggml_tensor * build_attn(
            llm_graph_input_attn_no_cache * inp,
            ggml_tensor * wo,
            ggml_tensor * wo_b,
            ggml_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            ggml_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens]
            ggml_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens]
            ggml_tensor * kq_b,
            ggml_tensor * sinks, // [n_head_q]
            ggml_tensor * v_mla, // [n_embd_head_v_mla, n_embd_head_v, n_head_v]
                  float   kq_scale,
                    int   il) const;

    llm_graph_input_attn_kv * build_attn_inp_kv() const;

    ggml_tensor * build_attn(
            llm_graph_input_attn_kv * inp,
            ggml_tensor * wo,
            ggml_tensor * wo_b,
            ggml_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            ggml_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens]
            ggml_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens]
            ggml_tensor * kq_b,
            ggml_tensor * sinks, // [n_head_q]
            ggml_tensor * v_mla, // [n_embd_head_v_mla, n_embd_head_v, n_head_v] // TODO: remove
                  float   kq_scale,
                    int   il) const;

    llm_graph_input_attn_k  * build_attn_inp_k() const;

    ggml_tensor * build_attn(
            llm_graph_input_attn_k * inp,
            ggml_tensor * wo,
            ggml_tensor * wo_b,
            ggml_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            ggml_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens]
            ggml_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens]
            ggml_tensor * kq_b,
            ggml_tensor * sinks, // [n_head_q]
            ggml_tensor * v_mla, // [n_embd_head_v_mla, n_embd_head_v, n_head_v]
                  float   kq_scale,
                    int   il) const;

    llm_graph_input_attn_kv_iswa * build_attn_inp_kv_iswa() const;

    // note: if k_cur or v_cur are not provided, they will not be stored in the memory
    ggml_tensor * build_attn(
            llm_graph_input_attn_kv_iswa * inp,
            ggml_tensor * wo,
            ggml_tensor * wo_b,
            ggml_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            ggml_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens] optional
            ggml_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens] optional
            ggml_tensor * kq_b,
            ggml_tensor * sinks, // [n_head_q]
            ggml_tensor * v_mla, // [n_embd_head_v_mla, n_embd_head_v, n_head_v]
                  float   kq_scale,
                    int   il) const;

    llm_graph_input_attn_cross * build_attn_inp_cross() const;

    ggml_tensor * build_attn(
            llm_graph_input_attn_cross * inp,
            ggml_tensor * wo,
            ggml_tensor * wo_b,
            ggml_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            ggml_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens]
            ggml_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens]
            ggml_tensor * kq_b,
            ggml_tensor * sinks, // [n_head_q]
            ggml_tensor * v_mla, // [n_embd_head_v_mla, n_embd_head_v, n_head_v]
                  float   kq_scale,
                    int   il) const;

    //
    // recurrent
    //

    // TODO: move this implementation to llama_memory_recurrent.
    //       this is analogous to llama_kv_cache::cpy_k / cpy_v
    //       when moving, avoid passing `ggml_cgraph` - only pass `ggml_context`. would likely need to split the
    //         implementation in 2 separate methods. the goal is to avoid calling `ggml_build_forward_expand` in
    //         `llama_memory_recurrent`
    ggml_tensor * build_rs(
            ggml_tensor * s,
            ggml_tensor * state_copy_main,
            ggml_tensor * state_copy_extra,
                int32_t   state_size,
                int32_t   n_seqs,
               uint32_t   n_rs,
               uint32_t   rs_head,
               uint32_t   rs_size,
                int32_t   rs_zero,
            const llm_graph_get_rows_fn & get_state_rows = ggml_get_rows) const;

    llm_graph_input_rs * build_rs_inp() const;

    ggml_tensor * build_rs(
            llm_graph_input_rs * inp,
            ggml_tensor * s,
                int32_t   state_size,
                int32_t   n_seqs,
            const llm_graph_get_rows_fn & get_state_rows = ggml_get_rows) const;

    ggml_tensor * build_rwkv_token_shift_load(
        llm_graph_input_rs * inp,
        const llama_ubatch & ubatch,
                       int   il) const;

    ggml_tensor * build_rwkv_token_shift_store(
             ggml_tensor * token_shift,
      const llama_ubatch & ubatch,
                     int   il) const;
    //
    // hybrid
    //

    llm_graph_input_mem_hybrid * build_inp_mem_hybrid() const;
    llm_graph_input_mem_hybrid_k * build_inp_mem_hybrid_k() const;

    llm_graph_input_mem_hybrid_iswa * build_inp_mem_hybrid_iswa() const;

    //
    // pooling
    //

    void build_pooling(
            ggml_tensor * cls,
            ggml_tensor * cls_b,
            ggml_tensor * cls_out,
            ggml_tensor * cls_out_b) const;

    //
    // sampling (backend sampling)
    //

    void build_sampling() const;

    //
    // dense (out)
    //

    void build_dense_out(
            ggml_tensor * dense_2,
            ggml_tensor * dense_3) const;
};

// TODO: better name
int32_t llama_relative_position_bucket(llama_pos x, llama_pos y, uint64_t n_buckets, bool bidirectional);
