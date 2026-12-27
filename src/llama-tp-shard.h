#pragma once

// Tensor-parallel shard plan and shard reader.
//
// ggml shapes are [ne0 = inner/input dim, ne1 = output rows, ne2 = experts, ne3]. A tensor is
// either replicated (tp_split::NONE) or cut along ONE dimension into per-rank slices that tile
// the full tensor with no gap and no overlap. Slices along ne0 of a quantized tensor must start
// and end on block boundaries (256 for Q4_K/Q6_K, 32 for Q8_0/Q4_0, 1 for F32/F16): the plan and
// the reader both enforce this with an error naming tensor, rank, dim and block size.
//
// Sharding table (glm-dsa, 64 heads; granule = unit the shares are rounded to):
//   KDA attn_q/k/v, ssm_f_b, ssm_g_b   HEADS dim 1 (rows = heads x 128), 2-head granule -> 22/22/20 heads
//   KDA attn_output (o_proj)            HEADS dim 0 (input dim), row-parallel
//   KDA ssm_a, ssm_beta                 HEADS dim 1 (one entry per head)
//   KDA ssm_dt.bias                     HEADS dim 0 (channel = head x 128)
//   KDA ssm_conv1d_{q,k,v}              HEADS dim 2 (channel = head x 128)
//   KDA ssm_f_a, ssm_g_a, ssm_norm      replicated (shared across heads)
//   DSA attn_q_b (256/head), attn_kv_b ([k 256 | v 256] = 512/head, contiguous per head)   HEADS dim 1
//   DSA attn_output                     HEADS dim 0
//   dense ffn_gate/up (COL, dim 1), ffn_down (ROW, dim 0)             256-granule -> 4096 each
//   MoE ffn_gate/up_exps (EXPERT_FF dim 1), ffn_down_exps (EXPERT_FF dim 0)   256-granule -> 768/768/512
//   MoE shared expert ffn_*_shexp       same as dense
//   output.weight                       VOCAB dim 1
//   token_embd.weight                   rank 0 only (workers hold a one-row stub, never loaded)
//   everything else (norms, router, indexer, q_a/kv_a, mHC, exp_probs_b)   replicated
//
// deepseek4 (64 heads, o_groups 8, head_dim 512; n_group > 0):
//   attn_q_b {q_lora, n_head*hd}        HEADS dim 1, granule = one o-group of heads (8) -> 24/24/16 heads
//   attn_sink {n_head}                  HEADS dim 0, follows the heads
//   attn_o_a {n_head*hd/G, G*r}         COL dim 1 by group (r = o_lora_rank rows per group; group g reads heads g*hpg..) -> 3/3/2 groups
//   attn_o_b {G*r, n_embd}              ROW dim 0 by the same groups, row-parallel: all-reduce #1 after it
//   ffn_{gate,up,down}_{exps,shexp}     as above (2048 -> 768/768/512, MXFP4 block 32 divides the 256 granule)
//   output                              VOCAB dim 1; token_embd rank 0 only
//   hc_*, attn_q_a/attn_kv (+norms), compressor.*, indexer.*, ffn_gate_inp, ffn_gate_tid2eid, exp_probs_b, norms: replicated
//   blk.N.* with N >= n_main_layers (mtp / DSpark stages): EXCLUDED (v1 has no DSpark under TP)

#include "ggml.h"

#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <utility>
#include <vector>

class tp_comm;

struct tp_tensor_shape {
    int64_t   ne[4];
    ggml_type type;
};

enum class tp_split {
    NONE,       // replicated
    COL,        // split ne[1] (rows of the output dim)
    ROW,        // split ne[0] (input dim)
    EXPERT_FF,  // stacked experts split on the FF dim (ne[1] for gate/up, ne[0] for down)
    VOCAB,      // output head split on the vocab rows (ne[1])
    HEADS,      // split by attention head along `dim`
    EXCLUDED,   // not loaded, not created, not streamed (NextN/MTP layers under TP: v1 has no MTP under TP)
    EXPERT_E,   // expert parallelism: stacked experts cut on the EXPERT dim (ne[2]); contiguous range, or one run per expert when interleaved (llama-ep.h)
};

struct tp_shard {
    tp_split kind      = tp_split::NONE;
    int      dim       = 0;   // dimension cut (0..3); meaningless for NONE
    int64_t  begin     = 0;   // first index on `dim` (of the first run when `segs` is set)
    int64_t  count     = 0;   // number of indices on `dim` (the sum of the runs when `segs` is set)
    int64_t  full_dim  = 0;   // ne[dim] of the full tensor
    bool     absent    = false; // rank does not hold this tensor at all (token_embd on workers)
    // qwen4exp: a slice made of several runs {begin, count} on `dim`, concatenated in this order in the local tensor (the
    // group-aligned attention heads and the key-head-aligned GDN channels, see tp_q4x_geom). Empty = the one run [begin, begin + count).
    std::vector<std::pair<int64_t, int64_t>> segs;
};

// qwen4exp (Qwen3.8-Flash-Next) geometry for tp_plan_shard. Passing it selects the qwen4exp rules (and makes an unknown name throw):
//   attn_q {n_embd, n_head * 2 * head_dim} ([q | gate] per head)   HEADS dim 1 in kv groups: every rank takes the same number of
//        heads from EACH of the n_head_kv groups (24 heads, 2 kv heads, 3 ranks: heads 0-3 + 12-15 / 4-7 + 16-19 / 8-11 + 20-23),
//        so ggml's GQA broadcast (local head j -> kv head j / (n_local / n_head_kv)) stays right without a graph change
//   attn_output {n_head * head_dim, n_embd}   the same heads on dim 0 (row-parallel: all-reduce after it)
//   GDN (gdn_k_heads key heads, gdn_v_per_k value heads per key head, head dim gdn_head_dim; the converter's TILED v order:
//        v head j = rep * gdn_k_heads + k uses k head k = j % gdn_k_heads). A rank takes a contiguous range [a, a + c) of KEY heads
//        and, for every rep, the v heads rep * gdn_k_heads + [a, a + c): its local layout is again tiled (local v head j uses local
//        k head j % c), so the GDN graph runs unchanged with c key heads (16 k heads: 6/5/5, v heads 18/15/15).
//        attn_qkv / ssm_conv1d {.., q | k | v}: 2 + gdn_v_per_k runs on dim 1; attn_gate (z), ssm_beta, ssm_alpha: the v runs on
//        dim 1; ssm_a, ssm_dt.bias: the v runs on dim 0; ssm_out {v, n_embd}: the v runs on dim 0 (row-parallel)
//   ffn_{gate,up,down}_{exps,shexp}   as glm-dsa (640 -> 32 granule -> 224/224/192)
//   output                            VOCAB dim 1 in 32-row units (no block constraint on dim 1)
//   token_embd, per_layer_token_embd (the n-gram table)   rank 0 only (workers receive the embedding and the n-gram rows by broadcast)
//   hc_*, routers, norms, attn_k / attn_v (2 kv heads), indexer.*, ple_* (the n-gram layer's projections), ssm_norm: replicated
struct tp_q4x_geom {
    int n_head       = 0;
    int n_head_kv    = 0;
    int head_dim     = 0;
    int gdn_k_heads  = 0;
    int gdn_v_per_k  = 0;
    int gdn_head_dim = 0;
    // TEST HOOK (RED halves of test-qwen4exp-tp): move every rank's GDN key-head range by this many heads, clamped at the end. The
    // ranges then overlap and leave head 0 out: a wrong shard offset the logits test must catch. 0 in production.
    int test_shift_gdn = 0;
    bool replicate_attn = false; // true to replicate all attention & GDN weights across ranks (eliminates all TP_SITE_ATTN AllReduces)
    bool shexp_q256 = false;     // true when ffn_down_exps/shexp uses >=128-element quant blocks
    bool moe_ep_tp = false;      // true to shard routed experts on expert dim (EXPERT_E)
    bool is_inkling2 = false;    // true to select Inkling-2 / Inkling-2-Loop TP rules
    int  ssm_householder_count = 0; // >0 selects NemoChonk TP rules (gdn_k_heads=h, gdn_head_dim=d, gdn_v_per_k=v_head_dim)
};

// The key-head range [first, first + count) of `rank` (qwen4exp GDN) and the per-kv-group head count of each rank (attention).
// tp_plan_shard and the graph's local counts come from these two functions only.
std::vector<int64_t> tp_q4x_gdn_k_counts(const tp_q4x_geom & g, int n_ranks, const std::vector<double> & shares);
std::vector<int64_t> tp_q4x_heads_per_group(const tp_q4x_geom & g, int n_ranks, const std::vector<double> & shares);

// Distributes `total` (a multiple of `granule`) over n_ranks proportional to `shares` in whole
// granules by largest remainder (ties go to the lowest rank). Returns per-rank counts in elements;
// they sum to `total`. Empty `shares` = equal. Throws std::invalid_argument on bad input.
std::vector<int64_t> tp_split_counts(int64_t total, int n_ranks, const std::vector<double> & shares, int64_t granule);

// Head counts per rank for an n_head-head attention (the unit the head-split tensors are cut in). tp_plan_shard uses
// exactly this function for every HEADS tensor, and the graph builders use it for their local head counts, so the
// loaded tensors and the graph shapes cannot disagree.
//
// `n_group` > 0 (deepseek4: o_groups) makes the head unit one o-group, n_head / n_group heads (8 with 64 heads and 8 groups), so
// wq_b heads, attn_sink entries and the wo_a / wo_b group slices stay co-located; 0 keeps the glm-dsa granule unchanged.
int64_t              tp_head_granule(int n_head, int n_group = 0);
std::vector<int64_t> tp_head_counts(int n_head, int n_ranks, const std::vector<double> & shares, int n_group = 0);

// deepseek4: o-groups per rank (3/3/2 of 8 with equal shares). Unlike tp_head_counts this throws std::invalid_argument when a
// rank would get no group, so a bad --tp-shares fails with one clear message instead of an empty slice on some tensor.
std::vector<int64_t> tp_group_counts(int n_group, int n_ranks, const std::vector<double> & shares);

// Per-rank slice of an FF dimension (routed experts and the shared expert; 2048 -> 768/768/512 with equal shares). The granule is
// the one tp_plan_shard uses for ffn_{gate,up,down}_{exps,shexp}: 256 when `n_ff` is a multiple of 256, else 32, else 1.
int64_t              tp_ff_granule(int64_t n_ff);
std::vector<int64_t> tp_ff_counts(int64_t n_ff, int n_ranks, const std::vector<double> & shares);
std::vector<int64_t> tp_q4x_ff_counts(int64_t n_ff, int n_ranks, const std::vector<double> & shares);   // qwen4exp: like tp_ff_counts, but never leaves a rank empty when 32-blocks allow it
// deepseek4 v41: Engram embedding table row counts per rank (granule 1: num_embeddings is a sum of primes, split proportional to shares).
std::vector<int64_t> tp_engram_counts(int64_t num_embeddings, int n_ranks, const std::vector<double> & shares);

// Plans the shard of tensor `name` (GGUF name, e.g. "blk.3.ffn_down_exps.weight") for `rank`.
// n_ranks = shares.size(); one rank = everything replicated. `n_head` is the attention head count
// (64 for GLM-5.3) used to size head slices. Throws std::runtime_error on an alignment violation or
// an empty slice. Unknown names are replicated for glm-dsa (n_group == 0); with n_group > 0 (deepseek4) an unknown name THROWS ("no deepseek4 shard rule"):
// every deepseek4 tensor is either sharded by a rule or listed as replicated on purpose.
// `n_main_layers` > 0 excludes every blk.N.* tensor with N >= n_main_layers (the NextN/MTP layers,
// n_main_layers = block_count - nextn_predict_layers; deepseek4: block_count, its mtp stages are blk.n_layer+): the plan is
// tp_split::EXCLUDED on every rank.
// `n_group` > 0 selects the deepseek4 grouped-attention rules (o_groups): attn_o_a / attn_o_b are cut by group, head tensors
// by whole groups of heads. attn_o_a / attn_o_b with n_group == 0 throw (the group count is part of the plan).
// `q4x` (not null) selects the qwen4exp rules (tp_q4x_geom above); n_head / n_group are then ignored.
tp_shard tp_plan_shard(const std::string & name, const tp_tensor_shape & full, int rank, const std::vector<double> & shares,
                       ggml_type type, int n_head = 64, int n_main_layers = 0, int n_group = 0, const tp_q4x_geom * q4x = nullptr);

// Shape of the tensor this rank materialises. Absent tensors become a one-row stub.
tp_tensor_shape tp_shard_shape(const tp_shard & s, const tp_tensor_shape & full);
size_t          tp_shard_nbytes(const tp_shard & s, const tp_tensor_shape & full);

// Throws if [begin, begin+count) on `dim` of a `type` tensor is not on quantization block boundaries.
void tp_check_alignment(const std::string & name, int rank, int dim, int64_t begin, int64_t count, ggml_type type);

// Random-access byte source (a GGUF file or a memory image).
struct tp_source {
    virtual ~tp_source() = default;
    virtual void read(uint64_t off, void * dst, size_t n) = 0; // throws on failure
};

struct tp_mem_source : tp_source {
    const uint8_t * base;
    size_t          size;
    tp_mem_source(const void * b, size_t s) : base((const uint8_t *) b), size(s) {}
    void read(uint64_t off, void * dst, size_t n) override;
};

struct tp_file_source : tp_source {
    FILE * f; // not owned
    explicit tp_file_source(FILE * f_) : f(f_) {}
    void read(uint64_t off, void * dst, size_t n) override;
};

// Visits the shard's bytes in order, in pieces (a few MiB at most). The sink returns false to abort.
// `base_off` is the file offset of the full tensor's first byte. Strided slices (dim 0) read whole
// row windows and gather, so the file is read sequentially.
bool tp_visit_shard(tp_source & src, uint64_t base_off, const tp_shard & s, const tp_tensor_shape & full,
                    const std::function<bool(const void *, size_t)> & sink, const std::string & name = "", int rank = -1);

// Copies exactly the shard bytes to `dst` (tp_shard_nbytes of them). Contiguous slices are read straight
// into dst. Returns the byte count.
size_t tp_read_shard(tp_source & src, uint64_t base_off, const tp_shard & s, const tp_tensor_shape & full, void * dst,
                     const std::string & name = "", int rank = -1);

// Loader-level TP configuration. A null pointer in the loader (the default) leaves the loader
// byte-identical to the single-process path.
struct tp_shard_context {
    bool                enabled = false;
    int                 rank    = 0;
    int                 n_ranks = 1;
    std::vector<double> shares;          // empty = equal
    int                 n_head  = 0;     // 0 = 64
    int                 n_main_layers = 0; // block_count - nextn_predict_layers; 0 = no NextN layer to exclude
    int                 n_group = 0;     // deepseek4 o_groups; 0 = glm-dsa rules
    bool                has_q4x = false; // qwen4exp rules with `q4x`
    tp_q4x_geom         q4x;
    const tp_q4x_geom * q4x_ptr() const { return has_q4x ? &q4x : nullptr; }
    tp_comm *           comm    = nullptr; // rank 0 only: stream shards to the workers
    bool                stream_to_workers = false;
    // Worker (R7): tensor bytes come from rank 0 over `comm`, not from a file (see tp_model_config::meta_blob)
    bool                recv_from_hub = false;
    // Expert parallelism (llama-ep.h): rank / n_ranks above are the EP rank; only the routed expert stacks are cut (on the expert dim), everything else is replicated.
    // The tensor-parallel plan is not consulted.
    bool                ep = false;
    bool                ep_interleaved = false;
    // EP: the frozen PLE n-gram table (qwen4exp, 41 GB BF16) is a read-only FILE MAPPING shared by nothing and read by nobody but the get_rows of the PLE lookup: only the rows a step touches
    // become resident (at most 65,536 rows of 256 B for a 4096-token window), instead of 41 GB per rank
    bool                map_frozen = false;

    // shares to plan with: explicit, or equal when empty
    std::vector<double> effective_shares() const {
        return shares.empty() ? std::vector<double>(n_ranks > 0 ? n_ranks : 1, 1.0) : shares;
    }
};

// Worker side of the streaming loader: receives tensors until the sender's end marker. `alloc` returns
// the destination for `bytes` bytes (null = fail). The bytes are received straight into it (no copy).
// `idle_timeout_ms` bounds the wait for the NEXT tensor (rank 0 may be reading from a cold disk); once a
// tensor has started, each chunk must arrive within comm.set_timeout_ms (default 5 s).
bool tp_recv_tensors(tp_comm & comm, const std::function<void *(const std::string &, size_t)> & alloc, int src_rank = 0,
                     int idle_timeout_ms = 120000);
