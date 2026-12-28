#include "llama-tp-cmd.h"
#include "llama-memory-dsv4.h"

#include "llama-context.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-memory-hybrid.h"
#include "llama-model.h"
#include "llama-tp-ops.h"
#include "llama-tp-shard.h"
#include "llama-tp-train.h"

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <unordered_map>

namespace {

constexpr uint32_t CMD_MAGIC   = 0x31435054u; // "TPC1"
constexpr uint32_t REPLY_MAGIC = 0x31525054u; // "TPR1"
constexpr uint32_t BATCH_MAGIC = 0x31425054u; // "TPB1"
constexpr uint32_t BRING_MAGIC = 0x30475054u; // "TPG0"
constexpr uint32_t READY_MAGIC = 0x30445254u; // "TRD0"
constexpr const char * META_NAME = "__gguf_meta__";
constexpr uint32_t MAX_PAYLOAD = 256u << 20;

struct cmd_hdr   { uint32_t magic, op, seq, len; };
struct reply_hdr { uint32_t magic, seq, result, flags; };
static_assert(sizeof(cmd_hdr) == 16 && sizeof(reply_hdr) == 16, "command frames are 16 bytes");

constexpr uint32_t MAX_SHARES = 16;
struct bring_hdr {
    uint32_t    magic;
    uint32_t    n_ranks;
    uint32_t    n_shares;
    uint32_t    pad;
    uint64_t    meta_bytes;
    double      shares[MAX_SHARES];
    tp_ctx_wire ctx;
};
struct ready_msg {
    uint32_t magic;
    uint32_t status; // 0 ok
    char     msg[248];
};

template <typename T>
void put(std::vector<uint8_t> & o, const T & v) {
    const uint8_t * p = (const uint8_t *) &v;
    o.insert(o.end(), p, p + sizeof(T));
}

struct reader {
    const uint8_t * p;
    size_t          n;
    size_t          off = 0;
    template <typename T>
    bool get(T & v) {
        if (n - off < sizeof(T)) {
            return false;
        }
        memcpy(&v, p + off, sizeof(T));
        off += sizeof(T);
        return true;
    }
    template <typename T>
    bool get_n(std::vector<T> & v, size_t count) {
        if (count > (n - off) / sizeof(T)) {
            return false;
        }
        v.resize(count);
        if (count) {
            memcpy(v.data(), p + off, count * sizeof(T));
        }
        off += count * sizeof(T);
        return true;
    }
};

// memory object -> TP state
std::atomic<int>                                            g_n_reg{0}; // lets the non-TP path skip the lock entirely
std::mutex                                                  g_reg_mu;
std::unordered_map<llama_memory_t, tp_graph_state *>   g_reg;

} // namespace

const char * tp_cmd_name(uint32_t op) {
    switch (op) {
        case TP_CMD_PING:       return "PING";
        case TP_CMD_DECODE:     return "DECODE";
        case TP_CMD_MEM_CLEAR:  return "MEM_CLEAR";
        case TP_CMD_MEM_SEQ_RM: return "MEM_SEQ_RM";
        case TP_CMD_MEM_SEQ_RM_MULTI: return "MEM_SEQ_RM_MULTI";
        case TP_CMD_MEM_SEQ_CP_PREFIX: return "MEM_SEQ_CP_PREFIX";
        case TP_CMD_SHUTDOWN:   return "SHUTDOWN";
        case TP_CMD_MEM_SEQ_RM_ATTN: return "MEM_SEQ_RM_ATTN";
        case TP_CMD_STATE_GATHER:  return "STATE_GATHER";
        case TP_CMD_STATE_SCATTER: return "STATE_SCATTER";
        case TP_CMD_TRAIN:      return "TRAIN";
        case TP_CMD_SET_SPEC_TREE:    return "SET_SPEC_TREE";
        case TP_CMD_COMMIT_SPEC_TREE: return "COMMIT_SPEC_TREE";
        case TP_CMD_DECODE_BATCH:     return "DECODE_BATCH";
    }
    return "?";
}

// ---------------------------------------------------------------------------------------------------------------------------------
// batch serialization
// ---------------------------------------------------------------------------------------------------------------------------------
bool tp_batch_serialize(const llama_batch & b, std::vector<uint8_t> & out, std::string * err) {
    auto bad = [&](const std::string & why) {
        if (err) {
            *err = why;
        }
        return false;
    };
    if (b.embd != nullptr) {
        return bad("embedding batches are not supported under tensor parallelism");
    }
    if (b.n_tokens < 0) {
        return bad("negative n_tokens");
    }
    if (b.n_tokens > 0 && b.token == nullptr) {
        return bad("batch has no tokens");
    }
    if ((size_t) b.n_tokens > MAX_PAYLOAD / 16) {
        return bad("batch too large");
    }
    uint32_t flags = 0;
    if (b.token)    flags |= 1;
    if (b.pos)      flags |= 2;
    if (b.n_seq_id) flags |= 4;
    if (b.seq_id)   flags |= 8;
    if (b.logits)   flags |= 16;
    out.clear();
    put(out, BATCH_MAGIC);
    put(out, (int32_t) b.n_tokens);
    put(out, flags);
    const size_t n = (size_t) b.n_tokens;
    auto append = [&](const void * p, size_t bytes) {
        const uint8_t * q = (const uint8_t *) p;
        out.insert(out.end(), q, q + bytes);
    };
    if (b.token)    append(b.token, n * sizeof(llama_token));
    if (b.pos)      append(b.pos, n * sizeof(llama_pos));
    if (b.n_seq_id) append(b.n_seq_id, n * sizeof(int32_t));
    if (b.seq_id) {
        for (size_t i = 0; i < n; ++i) {
            const int ns = b.n_seq_id ? b.n_seq_id[i] : 1;
            if (ns < 0 || ns > 4096) {
                return bad("token " + std::to_string(i) + " has an invalid n_seq_id " + std::to_string(ns));
            }
            if (ns > 0 && b.seq_id[i] == nullptr) {
                return bad("token " + std::to_string(i) + " has a null seq_id array");
            }
            append(b.seq_id[i], (size_t) ns * sizeof(llama_seq_id));
        }
    }
    if (b.logits) append(b.logits, n);
    return true;
}

bool tp_batch_owned::parse(const uint8_t * data, size_t size, std::string * err) {
    auto bad = [&](const char * why) {
        if (err) {
            *err = why;
        }
        return false;
    };
    reader   r{ data, size };
    uint32_t magic = 0, flags = 0;
    int32_t  n_tokens = 0;
    if (!r.get(magic) || magic != BATCH_MAGIC) {
        return bad("bad batch magic");
    }
    if (!r.get(n_tokens) || n_tokens < 0 || (size_t) n_tokens > MAX_PAYLOAD / 16) {
        return bad("bad n_tokens");
    }
    if (!r.get(flags) || (flags & ~31u) != 0) {
        return bad("bad batch flags");
    }
    const size_t n = (size_t) n_tokens;
    b = {};
    b.n_tokens = n_tokens;
    tok.clear(); pos.clear(); n_seq.clear(); seq.clear(); seq_ptr.clear(); logits.clear();
    if ((flags & 1) && !r.get_n(tok, n))   return bad("truncated tokens");
    if ((flags & 2) && !r.get_n(pos, n))   return bad("truncated positions");
    if ((flags & 4) && !r.get_n(n_seq, n)) return bad("truncated n_seq_id");
    if (flags & 8) {
        std::vector<size_t> counts(n);
        size_t              total = 0;
        for (size_t i = 0; i < n; ++i) {
            const int64_t ns = (flags & 4) ? n_seq[i] : 1;
            if (ns < 0 || ns > 4096) {
                return bad("bad n_seq_id");
            }
            counts[i] = (size_t) ns;
            total += (size_t) ns;
        }
        if (!r.get_n(seq, total)) {
            return bad("truncated seq ids");
        }
        seq_ptr.assign(n, nullptr);
        size_t o = 0;
        for (size_t i = 0; i < n; ++i) {
            seq_ptr[i] = counts[i] ? &seq[o] : nullptr;
            o += counts[i];
        }
    }
    if ((flags & 16) && !r.get_n(logits, n)) return bad("truncated logits flags");
    if (r.off != size) {
        return bad("trailing bytes after the batch");
    }
    b.token    = (flags & 1)  ? tok.data()     : nullptr;
    b.pos      = (flags & 2)  ? pos.data()     : nullptr;
    b.n_seq_id = (flags & 4)  ? n_seq.data()   : nullptr;
    b.seq_id   = (flags & 8)  ? seq_ptr.data() : nullptr;
    b.logits   = (flags & 16) ? logits.data()  : nullptr;
    // vectors of size 0 may return null data(): keep a non-null token pointer for n_tokens == 0 (decode asserts on it)
    static llama_token dummy_tok = 0;
    if ((flags & 1) && b.token == nullptr) {
        b.token = &dummy_tok;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// context parameters
// ---------------------------------------------------------------------------------------------------------------------------------
int dsv4_act_sim_parse(const char * value);   // src/models/deepseek4.cpp (throws on a value that is not none | fp8 | fp4 | fp8+fp4)

// the mask this process resolves from LLAMA_DSV4_ACT_SIM; an unparseable value is a distinct wire value (rank 0's graph build throws on it anyway)
static uint32_t dsv4_act_sim_resolved() {
    try {
        return (uint32_t) dsv4_act_sim_parse(getenv("LLAMA_DSV4_ACT_SIM"));
    } catch (const std::exception &) {
        return DSV4_ACT_SIM_INVALID_WIRE;
    }
}

int dsv4_test_skip_ar_resolved();             // src/models/deepseek4.cpp (throws on a refused value)
static uint32_t dsv4_test_skip_ar_wire() {
    try {
        return (uint32_t) dsv4_test_skip_ar_resolved();
    } catch (const std::exception &) {
        return DSV4_ACT_SIM_INVALID_WIRE;
    }
}

tp_ctx_wire tp_ctx_wire_from(const llama_context_params & p) {
    tp_ctx_wire w{};
    w.n_ctx = p.n_ctx; w.n_batch = p.n_batch; w.n_ubatch = p.n_ubatch; w.n_seq_max = p.n_seq_max;
    w.dsv4_ms_unrolled = dsv4_ms_unrolled_from_env() ? 1u : 0u;
    w.rope_scaling_type = p.rope_scaling_type; w.pooling_type = p.pooling_type; w.attention_type = p.attention_type;
    w.flash_attn_type = p.flash_attn_type;
    w.rope_freq_base = p.rope_freq_base; w.rope_freq_scale = p.rope_freq_scale; w.yarn_ext_factor = p.yarn_ext_factor;
    w.yarn_attn_factor = p.yarn_attn_factor; w.yarn_beta_fast = p.yarn_beta_fast; w.yarn_beta_slow = p.yarn_beta_slow;
    w.yarn_orig_ctx = p.yarn_orig_ctx;
    w.type_k = p.type_k; w.type_v = p.type_v;
    w.attn_topk_global = p.attn_topk_global; w.attn_topk_ratio = p.attn_topk_ratio;
    w.flags = (p.embeddings ? 1u : 0u) | (p.offload_kqv ? 2u : 0u) | (p.no_perf ? 4u : 0u) | (p.op_offload ? 8u : 0u) |
              (p.swa_full ? 16u : 0u) | (p.kv_unified ? 32u : 0u) | (p.tp_split_ubatch ? 64u : 0u);
    w.n_spec_rollback = p.n_spec_rollback;
    w.dsv4_act_sim = dsv4_act_sim_resolved();
    w.dsv4_test_skip_ar = dsv4_test_skip_ar_wire();
    return w;
}

// deepseek4 memory geometry must be identical on every rank (the graph shape contract: window, R and the entry capacity decide every ring / entry shape).
// Rank 0's context parameters are authoritative: the worker checks what its memory really got against the wire.
std::string tp_check_dsv4_geometry(const tp_ctx_wire & w, llama_context * ctx) {
    if (!ctx || (ctx->get_model().arch != LLM_ARCH_DEEPSEEK4 && ctx->get_model().arch != LLM_ARCH_DEEPSEEK41)) {
        return "";
    }
    auto * mem = dynamic_cast<llama_memory_dsv4 *>(llama_get_memory(ctx));
    if (!mem) {
        return "tp: a deepseek4 context has no V4 memory";
    }
    uint32_t want_r = std::min<uint32_t>(w.n_spec_rollback, 4096); // the clamp of llama-context.cpp (an arbitrary cap)
    if (want_r == 0) {
        want_r = llama_memory_dsv4::DEFAULT_ROLLBACK;
    }
    if (mem->rollback() != want_r) {
        return "tp: this rank's deepseek4 memory has rollback R = " + std::to_string(mem->rollback()) + ", rank 0 uses " + std::to_string(want_r) +
               ": R must be identical on every rank (graph shapes and ring contents depend on it)";
    }
    // the fp8 KV / fp4 indexer simulations change the numbers every rank computes (the KV rows, the compressed entries, the indexer selection): not a shape, so only this check
    // sees a disagreement. Rank 0 is authoritative.
    if (dsv4_act_sim_resolved() != w.dsv4_act_sim) {
        auto name = [](uint32_t m) { return m == DSV4_ACT_SIM_INVALID_WIRE ? std::string("(unparseable)") : std::string(m == 0 ? "none" : m == 1 ? "fp8" : m == 2 ? "fp4" : "fp8+fp4"); };
        return "tp: this rank resolves LLAMA_DSV4_ACT_SIM to '" + name(dsv4_act_sim_resolved()) + "', rank 0 uses '" + name(w.dsv4_act_sim) +
               "': the activation-quantization simulation must be identical on every rank (set the same value, or none, in every rank's environment)";
    }
    if ((dsv4_ms_unrolled_from_env() ? 1u : 0u) != w.dsv4_ms_unrolled) {
        return std::string("tp: this rank's LLAMA_DSV4_MS_UNROLLED is ") + (dsv4_ms_unrolled_from_env() ? "on" : "off") + ", rank 0's is " + (w.dsv4_ms_unrolled ? "on" : "off") +
               ": the multi-sequence attention core (unrolled / batched) builds different graphs, it must be identical on every rank";
    }
    if (dsv4_test_skip_ar_wire() != w.dsv4_test_skip_ar) {
        return "tp: this rank resolves LLAMA_DSV4_TEST_SKIP_AR to " + std::to_string((int) dsv4_test_skip_ar_wire()) + ", rank 0 uses " + std::to_string((int) w.dsv4_test_skip_ar) +
               " (4294967295 = refused): the test-only all-reduce mutation must be identical on every rank";
    }
    if (mem->window() != ctx->get_model().hparams.dsv4_window) {
        return "tp: this rank's deepseek4 window ring is " + std::to_string(mem->window()) + " wide, the model's window is " +
               std::to_string(ctx->get_model().hparams.dsv4_window);
    }
    return "";
}

std::string tp_ctx_wire_apply(const tp_ctx_wire & w, llama_context_params & p) {
    std::string diff;
    auto note = [&](const char * name, double mine, double theirs) {
        if (mine != theirs) {
            diff += std::string(diff.empty() ? "" : ", ") + name + " " + std::to_string((long long) mine) + " -> " + std::to_string((long long) theirs);
        }
    };
    note("n_ctx", p.n_ctx, w.n_ctx); p.n_ctx = w.n_ctx;
    note("n_batch", p.n_batch, w.n_batch); p.n_batch = w.n_batch;
    note("n_ubatch", p.n_ubatch, w.n_ubatch); p.n_ubatch = w.n_ubatch;
    note("n_seq_max", p.n_seq_max, w.n_seq_max); p.n_seq_max = w.n_seq_max;
    note("flash_attn_type", p.flash_attn_type, w.flash_attn_type);
    note("type_k", p.type_k, w.type_k);
    note("type_v", p.type_v, w.type_v);
    note("n_spec_rollback", p.n_spec_rollback, w.n_spec_rollback);
    p.rope_scaling_type = (enum llama_rope_scaling_type) w.rope_scaling_type;
    p.pooling_type      = (enum llama_pooling_type) w.pooling_type;
    p.attention_type    = (enum llama_attention_type) w.attention_type;
    p.flash_attn_type   = (enum llama_flash_attn_type) w.flash_attn_type;
    p.rope_freq_base = w.rope_freq_base; p.rope_freq_scale = w.rope_freq_scale; p.yarn_ext_factor = w.yarn_ext_factor;
    p.yarn_attn_factor = w.yarn_attn_factor; p.yarn_beta_fast = w.yarn_beta_fast; p.yarn_beta_slow = w.yarn_beta_slow;
    p.yarn_orig_ctx = w.yarn_orig_ctx;
    p.type_k = (enum ggml_type) w.type_k; p.type_v = (enum ggml_type) w.type_v;
    p.attn_topk_global = w.attn_topk_global; p.attn_topk_ratio = w.attn_topk_ratio;
    p.embeddings = (w.flags & 1) != 0; p.offload_kqv = (w.flags & 2) != 0; p.no_perf = (w.flags & 4) != 0;
    p.op_offload = (w.flags & 8) != 0; p.swa_full = (w.flags & 16) != 0; p.kv_unified = (w.flags & 32) != 0;
    note("tp_split_ubatch", p.tp_split_ubatch, (w.flags & 64) != 0); p.tp_split_ubatch = (w.flags & 64) != 0;
    p.n_spec_rollback = w.n_spec_rollback;
    return diff;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// registry and layer accessors
// ---------------------------------------------------------------------------------------------------------------------------------
void tp_cmd_register_memory(llama_memory_t mem, tp_graph_state * st) {
    std::lock_guard<std::mutex> lk(g_reg_mu);
    g_reg[mem] = st;
    g_n_reg.store((int) g_reg.size());
}

void tp_cmd_unregister_memory(llama_memory_t mem) {
    std::lock_guard<std::mutex> lk(g_reg_mu);
    g_reg.erase(mem);
    g_n_reg.store((int) g_reg.size());
}

static tp_cmd_layer * enabled_layer(tp_graph_state * st) {
    if (!st || !st->active() || st->rank != 0 || !st->cmd || !st->cmd->enabled.load()) {
        return nullptr;
    }
    return st->cmd.get();
}

tp_cmd_layer * tp_cmd_layer_for_memory(llama_memory_t mem) {
    if (g_n_reg.load(std::memory_order_relaxed) == 0) {
        return nullptr; // no TP context in this process: single-process behaviour is untouched
    }
    tp_graph_state * st = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_reg_mu);
        auto it = g_reg.find(mem);
        if (it == g_reg.end()) {
            return nullptr;
        }
        st = it->second;
    }
    return enabled_layer(st);
}

tp_cmd_layer * tp_cmd_layer_for_context(const llama_context * ctx) {
    if (!ctx) {
        return nullptr;
    }
    return enabled_layer(ctx->get_model().tp_state.get());
}

tp_cmd_layer * tp_cmd_layer_of(const llama_model * model) {
    return model && model->tp_state ? model->tp_state->cmd.get() : nullptr;
}

bool tp_cmd_enabled(const llama_model * model) {
    return enabled_layer(model ? model->tp_state.get() : nullptr) != nullptr;
}

bool tp_cmd_enable(llama_model * model, std::string * err) {
    tp_graph_state * st = model ? model->tp_state.get() : nullptr;
    if (!st || !st->active() || !st->cmd) {
        if (err) *err = "the model was not loaded with tensor parallelism";
        return false;
    }
    if (st->rank != 0) {
        if (err) *err = "only rank 0 drives the command layer";
        return false;
    }
    st->cmd->enabled.store(true);
    if (!st->cmd->heartbeat_configured) {
        st->cmd->set_heartbeat(3000, 15000);
    } else {
        st->cmd->set_heartbeat(st->cmd->configured_interval(), st->cmd->configured_timeout());
    }
    return true;
}

bool tp_unsupported(tp_cmd_layer * layer, const char * what) {
    if (layer) {
        layer->n_unsupported++;
    }
    LLAMA_LOG_ERROR("%s is not supported under tensor parallelism (it would change rank-0-only state or return shard-partial state); the call was refused\n", what);
    return false;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// hub side: send to the workers, execute locally, compare
// ---------------------------------------------------------------------------------------------------------------------------------
namespace {

// declares the group dead (mu held): later commands fail at once, every rank's socket is shut down so the workers leave their loops
void die(tp_cmd_layer * L, const std::string & why) {
    if (!L->dead) {
        L->dead  = true;
        L->error = why;
        if (!L->shutting_down) {
            LLAMA_LOG_ERROR("tensor-parallel group failed: %s\n", why.c_str());
        }
    }
    if (L->comm) {
        L->comm->abort(why.c_str());
    }
    if (!L->shutting_down && !L->failure_notified) {
        L->failure_notified = true; // exactly once, however many commands and heartbeats fail afterwards
        if (L->on_group_failure) {
            L->on_group_failure(L->error);
        }
    }
}

int64_t steady_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Runs one command on every rank. `local` executes rank 0's share (after the workers were told). Returns rank 0's result when all
// ranks agree, TP_ERR_GROUP otherwise (or rank 0's own abort-class result when the group broke inside the command).
// Optional extras of one command: a payload per rank (index = rank, entry 0 unused; replaces `payload`) and a hook that runs right after
// rank r's reply header was read (it may read more bytes that rank sent behind the reply; false = the group dies).
struct run_opts {
    const std::vector<std::vector<uint8_t>> *   per_rank = nullptr;
    std::function<bool(int, uint32_t, std::string &)> after_reply;
};

int32_t hub_run_locked(tp_cmd_layer * L, uint32_t op, const std::vector<uint8_t> & payload, const std::function<int32_t()> & local,
                       int reply_timeout_ms, const run_opts * opts = nullptr) {
    if (L->dead) {
        LLAMA_LOG_ERROR("%s refused: the tensor-parallel group already failed (%s)\n", tp_cmd_name(op), L->error.c_str());
        return TP_ERR_GROUP;
    }
    if (!L->deferred.empty()) {
        if (op == TP_CMD_SHUTDOWN) {
            L->deferred.clear();
        } else if (op != TP_CMD_DECODE_BATCH) {
            auto ops = std::move(L->deferred);
            L->deferred.clear();
            for (const auto & d : ops) {
                const int32_t dr = hub_run_locked(L, d.op, d.payload, [&]() { return d.expected_result; }, reply_timeout_ms, nullptr);
                if (dr == TP_ERR_GROUP || L->dead) {
                    return TP_ERR_GROUP;
                }
            }
        }
    }
    tp_comm & comm = *L->comm;
    const uint32_t seq = L->seq++;
    L->n_cmds++;
    L->last_cmd_us.store(steady_us());
    for (int r = 1; r < L->n_ranks; ++r) {
        const std::vector<uint8_t> & pl = opts && opts->per_rank ? (*opts->per_rank)[(size_t) r] : payload;
        const cmd_hdr h{ CMD_MAGIC, op, seq, (uint32_t) pl.size() };
        if (!comm.send_to(r, &h, sizeof(h)) || (!pl.empty() && !comm.send_to(r, pl.data(), pl.size()))) {
            die(L, std::string("sending ") + tp_cmd_name(op) + " #" + std::to_string(seq) + " to rank " + std::to_string(r) + " failed: " + comm.last_error());
            return TP_ERR_GROUP;
        }
    }
    const int32_t r0 = local();
    // rank 0's own decode may have broken the group (a collective failed): then there is nothing left to read
    std::vector<int32_t> res((size_t) L->n_ranks, 0);
    res[0] = r0;
    bool leave = false;
    for (int r = 1; r < L->n_ranks; ++r) {
        reply_hdr rep{};
        if (!comm.recv_from(r, &rep, sizeof(rep), reply_timeout_ms)) {
            const std::string why = std::string("no reply from rank ") + std::to_string(r) + " to " + tp_cmd_name(op) + " #" + std::to_string(seq) +
                                    " (rank 0 result " + std::to_string(r0) + (op == TP_CMD_PING ? "" : "; a peer may have failed before the collective") + "): " + comm.last_error();
            die(L, why);
            return (r0 == 0 || r0 == 1 || r0 == -1) ? TP_ERR_GROUP : r0;
        }
        if (rep.magic != REPLY_MAGIC || rep.seq != seq) {
            die(L, "rank " + std::to_string(r) + " sent a malformed reply to " + tp_cmd_name(op) + " #" + std::to_string(seq));
            return TP_ERR_GROUP;
        }
        res[(size_t) r] = (int32_t) rep.result;
        leave |= (rep.flags & 1) != 0;
        if (opts && opts->after_reply) {
            std::string why;
            if (!opts->after_reply(r, rep.result, why)) {
                die(L, std::string(tp_cmd_name(op)) + " #" + std::to_string(seq) + ": " + why + ": " + comm.last_error());
                return TP_ERR_GROUP;
            }
        }
    }
    // Task 24: a DECODE that saw a non-finite all-reduce on rank 0 (the hub sees every partial and every sum) is not a disagreement: every rank failed the same
    // collective with the links intact, the graph ran on, and a worker that did not notice (a non-finite sum found in a late streamed chunk reaches the leaves as
    // data, not as an ERROR frame) returns 0 or the same code. The decode fails with TP_DECODE_NONFINITE everywhere and the group lives on; the caller clears the sequence.
    const bool nonfinite_decode = (op == TP_CMD_DECODE || op == TP_CMD_DECODE_BATCH) && r0 == TP_DECODE_NONFINITE;
    for (int r = 1; r < L->n_ranks; ++r) {
        if (nonfinite_decode && (res[(size_t) r] == 0 || res[(size_t) r] == TP_DECODE_NONFINITE)) {
            continue;
        }
        if (res[(size_t) r] != r0) {
            std::string m = std::string("ranks disagree on the result of ") + tp_cmd_name(op) + " #" + std::to_string(seq) + ":";
            for (int k = 0; k < L->n_ranks; ++k) {
                m += " rank " + std::to_string(k) + " returned " + std::to_string(res[(size_t) k]) + (k + 1 < L->n_ranks ? "," : "");
            }
            die(L, m);
            return TP_ERR_GROUP;
        }
    }
    if (leave && op != TP_CMD_SHUTDOWN) {
        die(L, "a worker left its command loop");
        return TP_ERR_GROUP;
    }
    L->last_cmd_us.store(steady_us());
    return r0;
}

int32_t hub_run(tp_cmd_layer * L, uint32_t op, const std::vector<uint8_t> & payload, const std::function<int32_t()> & local,
                const run_opts * opts = nullptr) {
    std::lock_guard<std::mutex> lk(L->mu);
    return hub_run_locked(L, op, payload, local, L->reply_timeout_ms, opts);
}

} // namespace

// ---------------------------------------------------------------------------------------------------------------------------------
// recurrent-state checkpoints (gather / scatter)
// ---------------------------------------------------------------------------------------------------------------------------------
bool tp_ckpt_enabled() {
    const char * e = getenv("LLAMA_TP_CKPT");
    if (!e) {
        return true;
    }
    std::string v(e);
    for (char & c : v) {
        c = (char) tolower((unsigned char) c);
    }
    return !(v == "0" || v == "false" || v == "off" || v == "no");
}

namespace {

// a shard travels as one command payload (scatter) and the worker refuses frames above MAX_PAYLOAD: the limits must agree
constexpr uint64_t MAX_SHARD_BYTES = MAX_PAYLOAD - 16;

// this rank's shard: the context's own partial sequence state
bool ckpt_local_get(llama_context * ctx, int32_t seq, uint32_t flags, std::vector<uint8_t> & out) {
    // test hook: LLAMA_TP_TEST_FAIL_GATHER=1 makes every rank's gather fail (an equal failure: the group stays alive and the
    // hub reports size 0), to prove the server stores no checkpoint and keeps answering. Never set in production.
    if (const char * f = getenv("LLAMA_TP_TEST_FAIL_GATHER"); f && *f && strcmp(f, "0") != 0) {
        static std::once_flag warned;
        std::call_once(warned, []() { LLAMA_LOG_WARN("tp checkpoint: LLAMA_TP_TEST_FAIL_GATHER is set, every state gather will fail (test hook)\n"); });
        return false;
    }
    ctx->synchronize();
    const size_t n = ctx->state_seq_get_size(seq, (llama_state_seq_flags) flags);
    if (n == 0 || n > MAX_SHARD_BYTES) {
        return false;
    }
    out.resize(n);
    return ctx->state_seq_get_data(seq, out.data(), n, (llama_state_seq_flags) flags) == n;
}

bool ckpt_local_set(llama_context * ctx, int32_t seq, uint32_t flags, const uint8_t * data, size_t n) {
    ctx->synchronize();
    return n > 0 && ctx->state_seq_set_data(seq, data, n, (llama_state_seq_flags) flags) == n;
}

// the attention part of a hybrid memory only; a pure recurrent memory has no attention cache to cut (always true)
bool seq_rm_attn_local(llama_memory_t mem, int32_t seq, int32_t p0, int32_t p1) {
    auto * h = dynamic_cast<llama_memory_hybrid *>(mem);
    return h ? h->seq_rm_attn_only(seq, p0, p1) : true;
}

// the blob's fixed prefix, then i64 heads[n_ranks], u64 bytes[n_ranks], then the shards
struct ckpt_fixed { uint32_t magic, version, n_ranks, flags, n_head, pad; };

// the unit of the split is the model's: glm-dsa 2-head granules, deepseek4 whole o-groups (st.n_group > 0)
std::vector<int64_t> ckpt_heads(const tp_graph_state & st) {
    if (st.has_q4x) {
        if (st.q4x.replicate_attn) {
            return std::vector<int64_t>((size_t) st.n_ranks, ((int64_t) st.q4x.n_head << 16) | st.q4x.gdn_k_heads);
        }
        // qwen4exp: each rank's state shard is its GDN key heads' recurrent rows; the label is (attention heads << 16 | GDN key heads) of the
        // rank, so a checkpoint taken under another --tp-shares (another plan) is refused at restore
        const auto a = tp_q4x_heads_per_group(st.q4x, st.n_ranks, st.shares);
        const auto k = tp_q4x_gdn_k_counts(st.q4x, st.n_ranks, st.shares);
        std::vector<int64_t> v((size_t) st.n_ranks);
        for (int r = 0; r < st.n_ranks; ++r) {
            v[(size_t) r] = (a[(size_t) r] * st.q4x.n_head_kv << 16) | k[(size_t) r];
        }
        return v;
    }
    return tp_head_counts(st.n_head, st.n_ranks, st.shares, st.n_group);
}

// deepseek4 keeps its V4 memory (window / Compressor / Indexer rings, entry arrays) REPLICATED on every rank. A PARTIAL_ONLY snapshot (the rings; the entries stay in
// memory and are guarded by the uid / epoch lineage of THIS process) is therefore every rank's own copy of the same state: the gather brings the three to rank 0 and
// the scatter hands each rank its own back, exactly the GLM collective with equal-sized "shards" (Task 14, prefix reuse). Only the server's context checkpoints
// (PARTIAL_ONLY) take this path; the whole-state flags (the prompt cache) stay refused by tp_ckpt_call.

} // namespace

std::vector<int64_t> tp_ckpt_heads(const tp_graph_state & st) { return ckpt_heads(st); }

static bool ckpt_gather_locked(tp_cmd_layer * L, llama_context * ctx, int32_t seq, uint32_t flags, std::vector<uint8_t> & blob) {
    const tp_graph_state & st = *ctx->get_model().tp_state;
    const int              n  = L->n_ranks;
    std::vector<std::vector<uint8_t>> shards((size_t) n);
    std::vector<uint8_t>              payload;
    put(payload, seq);
    put(payload, flags);
    run_opts o;
    o.after_reply = [&](int r, uint32_t result, std::string & why) {
        if (result != 1) {
            return true; // nothing follows; the disagreement (or equal failure) is handled by the result comparison
        }
        uint64_t sz = 0;
        if (!L->comm->recv_from(r, &sz, sizeof(sz), L->reply_timeout_ms) || sz == 0 || sz > MAX_SHARD_BYTES) {
            why = "rank " + std::to_string(r) + " sent a bad shard size " + std::to_string(sz);
            return false;
        }
        shards[(size_t) r].resize((size_t) sz);
        if (!L->comm->recv_from(r, shards[(size_t) r].data(), (size_t) sz, L->reply_timeout_ms)) {
            why = "lost rank " + std::to_string(r) + " while it sent its shard";
            return false;
        }
        return true;
    };
    const int32_t res = hub_run_locked(L, TP_CMD_STATE_GATHER, payload, [&]() { return ckpt_local_get(ctx, seq, flags, shards[0]) ? 1 : 0; },
                                       L->reply_timeout_ms, &o);
    if (res != 1) {
        return false;
    }
    const std::vector<int64_t> heads = ckpt_heads(st);
    const ckpt_fixed           fx{ TP_CKPT_MAGIC, TP_CKPT_VERSION, (uint32_t) n, flags, (uint32_t) st.n_head, 0 };
    blob.clear();
    put(blob, fx);
    for (int r = 0; r < n; ++r) {
        put(blob, (int64_t) heads[(size_t) r]);
    }
    for (int r = 0; r < n; ++r) {
        put(blob, (uint64_t) shards[(size_t) r].size());
    }
    for (int r = 0; r < n; ++r) {
        blob.insert(blob.end(), shards[(size_t) r].begin(), shards[(size_t) r].end());
    }
    return true;
}

size_t tp_hub_state_get_size(tp_cmd_layer * L, llama_context * ctx, int32_t seq, uint32_t flags) {
    std::lock_guard<std::mutex> lk(L->mu);
    L->gather_valid = false;
    std::vector<uint8_t> blob;
    if (L->dead || !ckpt_gather_locked(L, ctx, seq, flags, blob)) {
        return 0;
    }
    L->gather_blob   = std::move(blob);
    L->gather_seq_id = seq;
    L->gather_flags  = flags;
    // the command counter AFTER the gather (hub_run_locked already incremented it): the blob is fresh for get_data exactly while no
    // other command (any, including a heartbeat PING) has been issued since, i.e. while L->seq still has this value
    L->gather_at_cmd = L->seq;
    L->gather_valid  = true;
    return L->gather_blob.size();
}

size_t tp_hub_state_get_data(tp_cmd_layer * L, llama_context * ctx, uint8_t * dst, size_t size, int32_t seq, uint32_t flags) {
    std::lock_guard<std::mutex> lk(L->mu);
    const bool fresh = L->gather_valid && L->gather_seq_id == seq && L->gather_flags == flags && L->gather_at_cmd == L->seq;
    L->gather_valid  = false;
    if (!fresh) {
        std::vector<uint8_t> blob;
        if (L->dead || !ckpt_gather_locked(L, ctx, seq, flags, blob)) {
            return 0;
        }
        L->gather_blob = std::move(blob);
    }
    if (!dst || L->gather_blob.size() != size) {
        LLAMA_LOG_ERROR("tp checkpoint: the gathered state is %zu bytes, the caller's buffer %zu%s\n", L->gather_blob.size(), size, dst ? "" : " (null)");
        return 0;
    }
    memcpy(dst, L->gather_blob.data(), size);
    L->gather_blob.clear();
    L->gather_blob.shrink_to_fit();
    return size;
}

size_t tp_hub_state_set_data(tp_cmd_layer * L, llama_context * ctx, const uint8_t * src, size_t size, int32_t seq, uint32_t flags) {
    const tp_graph_state & st = *ctx->get_model().tp_state;
    const int              n  = L->n_ranks;
    auto bad = [&](const std::string & why) -> size_t {
        LLAMA_LOG_ERROR("tp checkpoint restore refused: %s\n", why.c_str());
        return 0;
    };
    // everything below is checked BEFORE a worker hears about it: the restore is all-or-nothing
    reader   rd{ src, size };
    ckpt_fixed fx{};
    if (!rd.get(fx) || fx.magic != TP_CKPT_MAGIC) {
        return bad("not a tensor-parallel checkpoint (bad magic)");
    }
    if (fx.version != TP_CKPT_VERSION) {
        return bad("checkpoint version " + std::to_string(fx.version) + " (this build writes " + std::to_string(TP_CKPT_VERSION) + ")");
    }
    if (fx.n_ranks != (uint32_t) n) {
        return bad("checkpoint taken with " + std::to_string(fx.n_ranks) + " ranks, this group has " + std::to_string(n));
    }
    if (fx.flags != flags) {
        return bad("checkpoint flags differ from the restore flags");
    }
    if (fx.n_head != (uint32_t) st.n_head) {
        return bad("checkpoint head count " + std::to_string(fx.n_head) + " != " + std::to_string(st.n_head));
    }
    std::vector<int64_t>  heads;
    std::vector<uint64_t> bytes;
    if (!rd.get_n(heads, (size_t) n) || !rd.get_n(bytes, (size_t) n)) {
        return bad("truncated checkpoint header");
    }
    const std::vector<int64_t> mine = ckpt_heads(st);
    for (int r = 0; r < n; ++r) {
        if (heads[(size_t) r] != mine[(size_t) r]) {
            return bad("head split differs at rank " + std::to_string(r) + " (checkpoint " + std::to_string(heads[(size_t) r]) + " heads, now " +
                       std::to_string(mine[(size_t) r]) + "): a different --tp-shares");
        }
    }
    uint64_t total = 0;
    for (int r = 0; r < n; ++r) {
        if (bytes[(size_t) r] == 0 || bytes[(size_t) r] > MAX_SHARD_BYTES) {
            return bad("shard " + std::to_string(r) + " has an impossible size");
        }
        total += bytes[(size_t) r];
    }
    if (rd.off > size || total != size - rd.off) {
        return bad("shard sizes add up to " + std::to_string(total) + " bytes, the blob holds " + std::to_string(size > rd.off ? size - rd.off : 0));
    }
    std::vector<size_t> off((size_t) n);
    size_t              o = rd.off;
    for (int r = 0; r < n; ++r) {
        off[(size_t) r] = o;
        o += (size_t) bytes[(size_t) r];
    }
    std::vector<std::vector<uint8_t>> per_rank((size_t) n);
    for (int r = 1; r < n; ++r) {
        auto & pl = per_rank[(size_t) r];
        pl.reserve(8 + (size_t) bytes[(size_t) r]);
        put(pl, seq);
        put(pl, flags);
        pl.insert(pl.end(), src + off[(size_t) r], src + off[(size_t) r] + (size_t) bytes[(size_t) r]);
    }
    run_opts o2;
    o2.per_rank = &per_rank;
    {
        std::lock_guard<std::mutex> lk(L->mu);
        L->gather_valid = false;
    }
    const int32_t res = hub_run(L, TP_CMD_STATE_SCATTER, {}, [&]() { return ckpt_local_set(ctx, seq, flags, src + off[0], (size_t) bytes[0]) ? 1 : 0; }, &o2);
    return res == 1 ? size : 0;
}

int32_t tp_hub_decode(llama_context * ctx, const llama_batch & batch) {
    tp_cmd_layer * L = tp_cmd_layer_for_context(ctx);
    if (!L) {
        return llama_decode_local(ctx, batch);
    }
    std::vector<uint8_t> dec_payload;
    std::string          err;
    if (!tp_batch_serialize(batch, dec_payload, &err)) {
        // nothing was sent: every rank is untouched, this is an ordinary invalid-batch error
        LLAMA_LOG_ERROR("%s: cannot send the batch to the tensor-parallel workers: %s\n", __func__, err.c_str());
        return -1;
    }
    std::lock_guard<std::mutex> lk(L->mu);
    if (L->deferred.empty()) {
        return hub_run_locked(L, TP_CMD_DECODE, dec_payload, [&]() { return llama_decode_local(ctx, batch); }, L->reply_timeout_ms);
    }
    std::vector<uint8_t> batch_payload;
    const uint32_t n_ops = (uint32_t) L->deferred.size();
    put(batch_payload, n_ops);
    for (const auto & d : L->deferred) {
        put(batch_payload, d.op);
        put(batch_payload, d.expected_result);
        const uint32_t slen = (uint32_t) d.payload.size();
        put(batch_payload, slen);
        batch_payload.insert(batch_payload.end(), d.payload.begin(), d.payload.end());
    }
    L->deferred.clear();
    batch_payload.insert(batch_payload.end(), dec_payload.begin(), dec_payload.end());
    return hub_run_locked(L, TP_CMD_DECODE_BATCH, batch_payload, [&]() { return llama_decode_local(ctx, batch); }, L->reply_timeout_ms);
}

void tp_hub_memory_clear(tp_cmd_layer * L, llama_memory_t mem, bool data) {
    std::vector<uint8_t> payload(1, data ? 1 : 0);
    (void) hub_run(L, TP_CMD_MEM_CLEAR, payload, [&]() { mem->clear(data); return 0; });
}

static bool flush_deferred_locked(tp_cmd_layer * L, int reply_timeout_ms) {
    if (L->deferred.empty()) {
        return true;
    }
    auto ops = std::move(L->deferred);
    L->deferred.clear();
    for (const auto & d : ops) {
        const int32_t dr = hub_run_locked(L, d.op, d.payload, [&]() { return d.expected_result; }, reply_timeout_ms, nullptr);
        if (dr == TP_ERR_GROUP || L->dead) {
            return false;
        }
    }
    return true;
}

bool tp_hub_memory_seq_rm(tp_cmd_layer * L, llama_memory_t mem, int32_t seq, int32_t p0, int32_t p1) {
    std::vector<uint8_t> payload;
    put(payload, seq);
    put(payload, p0);
    put(payload, p1);
    if (seq >= 0 && p0 >= 0 && p1 < 0) {
        const char * defer_env = getenv("LLAMA_TP_DEFER_SEQ_RM");
        const bool defer_req = defer_env && defer_env[0] == '1';
        std::lock_guard<std::mutex> lk(L->mu);
        if (!L->dead && (defer_req || !L->deferred.empty())) {
            if (L->deferred.size() >= 64 && !flush_deferred_locked(L, L->reply_timeout_ms)) {
                return false;
            }
            const int32_t ok = mem->seq_rm(seq, p0, p1) ? 1 : 0;
            L->gather_valid = false;
            L->deferred.push_back({ TP_CMD_MEM_SEQ_RM, ok, std::move(payload) });
            return ok == 1;
        }
        return hub_run_locked(L, TP_CMD_MEM_SEQ_RM, payload, [&]() { return mem->seq_rm(seq, p0, p1) ? 1 : 0; }, L->reply_timeout_ms) == 1;
    }
    const int32_t r = hub_run(L, TP_CMD_MEM_SEQ_RM, payload, [&]() { return mem->seq_rm(seq, p0, p1) ? 1 : 0; });
    return r == 1;
}

// the shared body of MEM_SEQ_RM_MULTI (rank 0 and the workers): the removals in order, then a digest of (verdict, pos_min, pos_max) of every listed entry's sequence
static int32_t seq_rm_multi_local(llama_memory_t mem, const int32_t * a, uint32_t n, uint32_t * mask_out) {
    uint32_t mask = 0;
    uint64_t h = 0xcbf29ce484222325ull;
    auto mix = [&](int64_t v) { h ^= (uint64_t) v; h *= 0x100000001b3ull; };
    for (uint32_t i = 0; i < n; ++i) {
        const bool ok = mem->seq_rm(a[3 * i], a[3 * i + 1], a[3 * i + 2]);
        mask |= (ok ? 1u : 0u) << i;
        mix(ok);
    }
    for (uint32_t i = 0; i < n; ++i) {
        mix(a[3 * i]);
        mix(mem->seq_pos_min(a[3 * i]));
        mix(mem->seq_pos_max(a[3 * i]));
    }
    if (mask_out) {
        *mask_out = mask;
    }
    return (int32_t) (h & 0x7fffffffu);   // never negative: -1 / -4 stay the error codes
}

uint32_t tp_hub_memory_seq_rm_multi(tp_cmd_layer * L, llama_memory_t mem, const int32_t * seq, const int32_t * p0, const int32_t * p1, uint32_t n) {
    if (n == 0 || n > 32) {
        return 0;   // the worker refuses such a frame as malformed: never send one
    }
    std::vector<uint8_t> payload;
    put(payload, n);
    std::vector<int32_t> a(3 * (size_t) n);
    for (uint32_t i = 0; i < n; ++i) {
        a[3 * i] = seq[i]; a[3 * i + 1] = p0[i]; a[3 * i + 2] = p1[i];
        put(payload, a[3 * i]); put(payload, a[3 * i + 1]); put(payload, a[3 * i + 2]);
    }
    uint32_t mask = 0;
    const int32_t r = hub_run(L, TP_CMD_MEM_SEQ_RM_MULTI, payload, [&]() { return seq_rm_multi_local(mem, a.data(), n, &mask); });
    return r < 0 ? 0u : mask;
}

// the shared body of MEM_SEQ_CP_PREFIX (rank 0 and the workers): bit 0 = verdict, the rest a hash of (verdict, dst position range, dst lowest exact truncation)
static int32_t seq_cp_prefix_local(llama_memory_t mem, int32_t src, int32_t dst, int32_t p) {
    const bool ok = mem->seq_cp_prefix(src, dst, p);
    uint64_t h = 0xcbf29ce484222325ull;
    auto mix = [&](int64_t v) { h ^= (uint64_t) v; h *= 0x100000001b3ull; };
    mix(ok);
    mix(mem->seq_pos_min(dst));
    mix(mem->seq_pos_max(dst));
    mix(mem->seq_min_truncate_pos(dst));
    return (int32_t) (((h & 0x3fffffffu) << 1) | (ok ? 1u : 0u));   // never negative: -1 / -4 stay the error codes
}

bool tp_hub_memory_seq_cp_prefix(tp_cmd_layer * L, llama_memory_t mem, int32_t src, int32_t dst, int32_t p) {
    std::vector<uint8_t> payload;
    put(payload, src);
    put(payload, dst);
    put(payload, p);
    const int32_t r = hub_run(L, TP_CMD_MEM_SEQ_CP_PREFIX, payload, [&]() { return seq_cp_prefix_local(mem, src, dst, p); });
    return r >= 0 && (r & 1) == 1;
}

bool tp_hub_memory_seq_rm_attn_only(tp_cmd_layer * L, llama_memory_t mem, int32_t seq, int32_t p0, int32_t p1) {
    std::vector<uint8_t> payload;
    put(payload, seq);
    put(payload, p0);
    put(payload, p1);
    const int32_t r = hub_run(L, TP_CMD_MEM_SEQ_RM_ATTN, payload, [&]() { return seq_rm_attn_local(mem, seq, p0, p1) ? 1 : 0; });
    return r == 1;
}

void tp_hub_set_spec_tree(tp_cmd_layer * L, llama_context * ctx, const int32_t * parents, int32_t n_nodes) {
    const int32_t n = (parents != nullptr && n_nodes > 0) ? n_nodes : 0;
    std::vector<uint8_t> payload;
    put(payload, n);
    for (int32_t i = 0; i < n; ++i) {
        put(payload, parents[i]);
    }
    std::lock_guard<std::mutex> lk(L->mu);
    if (L->dead) {
        return;
    }
    if (L->deferred.size() >= 64 && !flush_deferred_locked(L, L->reply_timeout_ms)) {
        return;
    }
    ctx->set_spec_tree(n > 0 ? parents : nullptr, n);
    L->gather_valid = false;
    L->deferred.push_back({ TP_CMD_SET_SPEC_TREE, 0, std::move(payload) });
}

bool tp_hub_commit_spec_tree(tp_cmd_layer * L, llama_context * ctx, int32_t seq, const int32_t * path_nodes, int32_t n_path, int32_t pos_start) {
    const int32_t n = (path_nodes != nullptr && n_path > 0) ? n_path : 0;
    std::vector<uint8_t> payload;
    put(payload, seq);
    put(payload, pos_start);
    put(payload, n);
    for (int32_t i = 0; i < n; ++i) {
        put(payload, path_nodes[i]);
    }
    std::lock_guard<std::mutex> lk(L->mu);
    if (L->dead) {
        return false;
    }
    if (L->deferred.size() >= 64 && !flush_deferred_locked(L, L->reply_timeout_ms)) {
        return false;
    }
    const int32_t ok = ctx->commit_spec_tree(seq, n > 0 ? path_nodes : nullptr, n, pos_start) ? 1 : 0;
    L->gather_valid = false;
    L->deferred.push_back({ TP_CMD_COMMIT_SPEC_TREE, ok, std::move(payload) });
    return ok == 1;
}

int32_t tp_hub_train(llama_context * ctx, const tp_train_job & job, const tp_train_hooks * hooks, tp_train_result * out) {
    tp_cmd_layer * L = tp_cmd_layer_for_context(ctx);
    if (!L) {
        if (out) {
            out->status = TP_TRAIN_REFUSED;
            out->error  = "tensor-parallel training needs the command layer of a rank-0 TP model";
        }
        return TP_TRAIN_REFUSED;
    }
    return hub_run(L, TP_CMD_TRAIN, {}, [&]() { return tp_train_run(ctx, *L->comm, &job, hooks, out); });
}

int32_t tp_hub_ping_layer(tp_cmd_layer * L) {
    return hub_run(L, TP_CMD_PING, {}, []() { return 0; });
}

int32_t tp_hub_ping(llama_model * model) {
    tp_cmd_layer * L = enabled_layer(model ? model->tp_state.get() : nullptr);
    if (!L) {
        return TP_ERR_GROUP;
    }
    return tp_hub_ping_layer(L);
}

void tp_hub_shutdown_layer(tp_cmd_layer * L) {
    L->set_heartbeat(0, 0); // no ping may follow the SHUTDOWN
    {
        std::lock_guard<std::mutex> lk(L->mu);
        if (L->dead) {
            return;
        }
        L->shutting_down = true; // an orderly shutdown is not a group failure
    }
    (void) hub_run(L, TP_CMD_SHUTDOWN, {}, []() { return 0; });
    std::lock_guard<std::mutex> lk(L->mu);
    L->dead = true; // after SHUTDOWN no command is valid
    if (L->error.empty()) {
        L->error = "shut down";
    }
}

void tp_cmd_shutdown(llama_model * model) {
    tp_cmd_layer * L = tp_cmd_layer_of(model);
    if (!L || L->rank != 0 || !L->enabled.load()) {
        return;
    }
    tp_hub_shutdown_layer(L);
}

void tp_cmd_set_failure_callback(llama_model * model, std::function<void(const std::string &)> cb) {
    if (tp_cmd_layer * L = tp_cmd_layer_of(model)) {
        std::lock_guard<std::mutex> lk(L->mu);
        L->on_group_failure = std::move(cb);
    }
}

// ---- heartbeat ------------------------------------------------------------------------------------------------------------------
tp_cmd_layer::~tp_cmd_layer() {
    hb_stop.store(true);
    hb_join();
}

void tp_cmd_layer::hb_join() {
    if (hb_thread.joinable()) {
        hb_thread.join();
    }
}

void tp_cmd_layer::set_heartbeat(int interval_ms, int timeout_ms) {
    std::lock_guard<std::mutex> lk(hb_mu);
    hb_stop.store(true);
    hb_join();
    heartbeat_configured = true;
    hb_interval_ms = interval_ms;
    hb_timeout_ms  = timeout_ms;
    if (interval_ms <= 0 || !comm || rank != 0 || !enabled.load()) {
        return; // stored; tp_cmd_enable starts the thread once the workers are in their loops
    }
    hb_stop.store(false);
    last_cmd_us.store(steady_us());
    hb_thread = std::thread([this]() { hb_loop(); });
}

void tp_cmd_layer::hb_loop() {
    const int64_t step_us = std::max<int64_t>(1000, std::min<int64_t>(20000, (int64_t) hb_interval_ms * 1000 / 4));
    while (!hb_stop.load()) {
        std::this_thread::sleep_for(std::chrono::microseconds(step_us));
        if (hb_stop.load()) {
            break;
        }
        if (steady_us() - last_cmd_us.load() < (int64_t) hb_interval_ms * 1000) {
            continue; // a command went out recently: it is its own proof of life
        }
        // same lock as every other command: a busy layer (a decode in progress) is alive by definition, skip this round
        std::unique_lock<std::mutex> lk(mu, std::try_to_lock);
        if (!lk.owns_lock() || dead) {
            continue;
        }
        if (steady_us() - last_cmd_us.load() < (int64_t) hb_interval_ms * 1000) {
            continue;
        }
        (void) hub_run_locked(this, TP_CMD_PING, {}, []() { return 0; }, hb_timeout_ms);
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// worker loop
// ---------------------------------------------------------------------------------------------------------------------------------
bool tp_worker_loop(tp_comm & comm, llama_context * ctx, const tp_worker_hooks * hooks, std::string * err, int idle_timeout_ms,
                    int first_frame_timeout_ms) {
    auto fatal = [&](const std::string & why) {
        if (err) {
            *err = why;
        }
        LLAMA_LOG_ERROR("tp worker (rank %d): %s\n", comm.rank(), why.c_str());
        comm.abort(why.c_str()); // the other ranks must stop too
        return false;
    };
    uint32_t expect = 0;
    bool     first  = true; // no real command received yet: rank 0 may still be loading its own model or waiting for slower workers
    if (first_frame_timeout_ms <= 0) {
        first_frame_timeout_ms = idle_timeout_ms;
    }
    for (;;) {
        cmd_hdr h{};
        const int wait_ms = first ? first_frame_timeout_ms : idle_timeout_ms;
        if (!comm.recv_from(0, &h, sizeof(h), wait_ms)) {
            if (first) {
                return fatal("rank 0 sent no command within the bring-up timeout (" + std::to_string(wait_ms) +
                             " ms after READY; it never finished bringing the other workers up, or the link died): " + comm.last_error());
            }
            return fatal("lost rank 0 while waiting for command #" + std::to_string(expect) + " (no frame, heartbeat PING included, for up to " +
                         std::to_string(idle_timeout_ms) + " ms; a dead hub or link): " + comm.last_error());
        }
        if (h.magic != CMD_MAGIC) {
            return fatal("bad command magic");
        }
        if (h.op == TP_CMD_KEEPALIVE) {
            continue; // bring-up keepalive: renews the wait, nothing else
        }
        first = false;
        if (h.seq != expect) {
            return fatal("command out of sequence: expected #" + std::to_string(expect) + ", got #" + std::to_string(h.seq));
        }
        if (h.len > MAX_PAYLOAD) {
            return fatal("command payload too large");
        }
        std::vector<uint8_t> payload(h.len);
        if (h.len && !comm.recv_from(0, payload.data(), payload.size(), 0)) {
            return fatal(std::string("lost rank 0 inside ") + tp_cmd_name(h.op) + " #" + std::to_string(h.seq) + ": " + comm.last_error());
        }
        expect++;
        if (hooks && hooks->before_exec) {
            hooks->before_exec(h.op, h.seq);
        }
        int32_t  result = 0;
        uint32_t flags  = 0;
        switch (h.op) {
            case TP_CMD_PING:
                break;
            case TP_CMD_DECODE: {
                tp_batch_owned owned;
                std::string    perr;
                if (!owned.parse(payload.data(), payload.size(), &perr)) {
                    return fatal("malformed DECODE batch: " + perr);
                }
                result = llama_decode_local(ctx, owned.b);
            } break;
            case TP_CMD_MEM_CLEAR:
                if (payload.size() != 1) {
                    return fatal("malformed MEM_CLEAR");
                }
                llama_get_memory(ctx)->clear(payload[0] != 0);
                break;
            case TP_CMD_MEM_SEQ_RM: {
                if (payload.size() != 12) {
                    return fatal("malformed MEM_SEQ_RM");
                }
                int32_t a[3];
                memcpy(a, payload.data(), sizeof(a));
                result = llama_get_memory(ctx)->seq_rm(a[0], a[1], a[2]) ? 1 : 0;
            } break;
            case TP_CMD_MEM_SEQ_RM_MULTI: {
                uint32_t n = 0;
                if (payload.size() < 4) {
                    return fatal("malformed MEM_SEQ_RM_MULTI");
                }
                memcpy(&n, payload.data(), 4);
                if (n == 0 || n > 32 || payload.size() != 4 + (size_t) n * 12) {
                    return fatal("malformed MEM_SEQ_RM_MULTI");
                }
                std::vector<int32_t> a(3 * (size_t) n);
                memcpy(a.data(), payload.data() + 4, (size_t) n * 12);
                result = seq_rm_multi_local(llama_get_memory(ctx), a.data(), n, nullptr);
            } break;
            case TP_CMD_MEM_SEQ_CP_PREFIX: {
                if (payload.size() != 12) {
                    return fatal("malformed MEM_SEQ_CP_PREFIX");
                }
                int32_t a[3];
                memcpy(a, payload.data(), sizeof(a));
                result = seq_cp_prefix_local(llama_get_memory(ctx), a[0], a[1], a[2]);
            } break;
            case TP_CMD_MEM_SEQ_RM_ATTN: {
                if (payload.size() != 12) {
                    return fatal("malformed MEM_SEQ_RM_ATTN");
                }
                int32_t a[3];
                memcpy(a, payload.data(), sizeof(a));
                result = seq_rm_attn_local(llama_get_memory(ctx), a[0], a[1], a[2]) ? 1 : 0;
            } break;
            case TP_CMD_SET_SPEC_TREE: {
                if (payload.size() < 4) {
                    return fatal("malformed SET_SPEC_TREE");
                }
                int32_t n = 0;
                memcpy(&n, payload.data(), 4);
                if (n < 0 || n > 32 || payload.size() != 4 + (size_t) n * 4) {
                    return fatal("malformed SET_SPEC_TREE");
                }
                std::vector<int32_t> parents((size_t) n);
                if (n > 0) {
                    memcpy(parents.data(), payload.data() + 4, (size_t) n * 4);
                }
                ctx->set_spec_tree(n > 0 ? parents.data() : nullptr, n);
                result = 0;
            } break;
            case TP_CMD_COMMIT_SPEC_TREE: {
                if (payload.size() < 12) {
                    return fatal("malformed COMMIT_SPEC_TREE");
                }
                int32_t hdr[3];
                memcpy(hdr, payload.data(), sizeof(hdr));
                const int32_t seq = hdr[0], pos_start = hdr[1], n = hdr[2];
                if (n < 0 || n > 32 || payload.size() != 12 + (size_t) n * 4) {
                    return fatal("malformed COMMIT_SPEC_TREE");
                }
                std::vector<int32_t> path((size_t) n);
                if (n > 0) {
                    memcpy(path.data(), payload.data() + 12, (size_t) n * 4);
                }
                result = ctx->commit_spec_tree(seq, n > 0 ? path.data() : nullptr, n, pos_start) ? 1 : 0;
            } break;
            case TP_CMD_DECODE_BATCH: {
                reader rd{ payload.data(), payload.size() };
                uint32_t n_ops = 0;
                if (!rd.get(n_ops) || n_ops > 64) {
                    return fatal("malformed DECODE_BATCH");
                }
                for (uint32_t i = 0; i < n_ops; ++i) {
                    uint32_t sub_op = 0, sub_len = 0;
                    int32_t  sub_exp = 0;
                    if (!rd.get(sub_op) || !rd.get(sub_exp) || !rd.get(sub_len) || sub_len > payload.size() - rd.off) {
                        return fatal("malformed DECODE_BATCH sub-op");
                    }
                    const uint8_t * sp = payload.data() + rd.off;
                    rd.off += sub_len;
                    int32_t sub_res = 0;
                    if (sub_op == TP_CMD_SET_SPEC_TREE) {
                        if (sub_len < 4) return fatal("malformed DECODE_BATCH SET_SPEC_TREE");
                        int32_t n = 0;
                        memcpy(&n, sp, 4);
                        if (n < 0 || n > 32 || sub_len != 4 + (size_t) n * 4) return fatal("malformed DECODE_BATCH SET_SPEC_TREE");
                        std::vector<int32_t> parents((size_t) n);
                        if (n > 0) memcpy(parents.data(), sp + 4, (size_t) n * 4);
                        ctx->set_spec_tree(n > 0 ? parents.data() : nullptr, n);
                        sub_res = 0;
                    } else if (sub_op == TP_CMD_COMMIT_SPEC_TREE) {
                        if (sub_len < 12) return fatal("malformed DECODE_BATCH COMMIT_SPEC_TREE");
                        int32_t hdr[3];
                        memcpy(hdr, sp, sizeof(hdr));
                        const int32_t s = hdr[0], ps = hdr[1], n = hdr[2];
                        if (n < 0 || n > 32 || sub_len != 12 + (size_t) n * 4) return fatal("malformed DECODE_BATCH COMMIT_SPEC_TREE");
                        std::vector<int32_t> path((size_t) n);
                        if (n > 0) memcpy(path.data(), sp + 12, (size_t) n * 4);
                        sub_res = ctx->commit_spec_tree(s, n > 0 ? path.data() : nullptr, n, ps) ? 1 : 0;
                    } else if (sub_op == TP_CMD_MEM_SEQ_RM) {
                        if (sub_len != 12) return fatal("malformed DECODE_BATCH MEM_SEQ_RM");
                        int32_t a[3];
                        memcpy(a, sp, sizeof(a));
                        sub_res = llama_get_memory(ctx)->seq_rm(a[0], a[1], a[2]) ? 1 : 0;
                    } else {
                        return fatal("unknown DECODE_BATCH sub-op " + std::to_string(sub_op));
                    }
                    if (sub_res != sub_exp) {
                        return fatal(std::string("DECODE_BATCH sub-op ") + tp_cmd_name(sub_op) +
                                     " diverged from rank 0: expected " + std::to_string(sub_exp) +
                                     ", got " + std::to_string(sub_res));
                    }
                }
                if (rd.off >= payload.size()) {
                    return fatal("malformed DECODE_BATCH: missing decode payload");
                }
                const size_t dec_len = payload.size() - rd.off;
                const uint8_t * dp = payload.data() + rd.off;
                tp_batch_owned owned;
                std::string    perr;
                if (!owned.parse(dp, dec_len, &perr)) {
                    return fatal("malformed DECODE_BATCH batch: " + perr);
                }
                result = llama_decode_local(ctx, owned.b);
            } break;
            case TP_CMD_STATE_GATHER: {
                if (payload.size() != 8) {
                    return fatal("malformed STATE_GATHER");
                }
                int32_t  seq_id;
                uint32_t sflags;
                memcpy(&seq_id, payload.data(), 4);
                memcpy(&sflags, payload.data() + 4, 4);
                std::vector<uint8_t> shard;
                result = ckpt_local_get(ctx, seq_id, sflags, shard) ? 1 : 0;
                if (hooks && hooks->reply_hook) {
                    result = hooks->reply_hook(h.op, h.seq, result);
                }
                const reply_hdr rep{ REPLY_MAGIC, h.seq, (uint32_t) result, 0 };
                const uint64_t  n = shard.size();
                if (!comm.send_to(0, &rep, sizeof(rep)) ||
                    (result == 1 && (!comm.send_to(0, &n, sizeof(n)) || (n && !comm.send_to(0, shard.data(), shard.size()))))) {
                    return fatal(std::string("could not reply to STATE_GATHER #") + std::to_string(h.seq) + ": " + comm.last_error());
                }
                continue; // already replied
            }
            case TP_CMD_STATE_SCATTER: {
                // seq + flags + a shard of 1 .. MAX_SHARD_BYTES bytes (the hub rejects empty and oversized shards before sending; the same
                // bound is enforced here so the worker does not depend on the hub for it)
                if (payload.size() <= 8 || payload.size() - 8 > MAX_SHARD_BYTES) {
                    return fatal("malformed STATE_SCATTER");
                }
                int32_t  seq_id;
                uint32_t sflags;
                memcpy(&seq_id, payload.data(), 4);
                memcpy(&sflags, payload.data() + 4, 4);
                result = ckpt_local_set(ctx, seq_id, sflags, payload.data() + 8, payload.size() - 8) ? 1 : 0;
            } break;
            case TP_CMD_TRAIN: {
                // a whole training run, SPMD with rank 0 (which sits in tp_train_run as its local share of this command)
                tp_train_result tr;
                result = tp_train_run(ctx, comm, nullptr, nullptr, &tr);
                if (result == TP_TRAIN_FAILED) {
                    return fatal("training failed: " + tr.error);   // the communicator is already aborted: every other rank is leaving too
                }
                if (result != TP_TRAIN_OK) {
                    LLAMA_LOG_WARN("tp worker (rank %d): training ended with status %d: %s\n", comm.rank(), result, tr.error.c_str());
                }
            } break;
            case TP_CMD_SHUTDOWN:
                flags |= 1;
                break;
            default:
                return fatal("unknown command " + std::to_string(h.op));
        }
        if (hooks && hooks->reply_hook) {
            result = hooks->reply_hook(h.op, h.seq, result);
        }
        reply_hdr rep{ REPLY_MAGIC, h.seq, (uint32_t) result, flags };
        if (!comm.send_to(0, &rep, sizeof(rep))) {
            if (h.op == TP_CMD_SHUTDOWN) {
                return true; // rank 0 may already be gone
            }
            return fatal(std::string("could not reply to ") + tp_cmd_name(h.op) + " #" + std::to_string(h.seq) + ": " + comm.last_error());
        }
        if (h.op == TP_CMD_SHUTDOWN) {
            return true;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// bring-up
// ---------------------------------------------------------------------------------------------------------------------------------
bool tp_read_gguf_meta_blob(const std::string & path, std::vector<uint8_t> & out, std::string * err) {
    auto bad = [&](const std::string & why) {
        if (err) *err = why;
        return false;
    };
    gguf_init_params ip = { /*no_alloc*/ true, /*ctx*/ nullptr };
    gguf_context *   g  = gguf_init_from_file(path.c_str(), ip);
    if (!g) {
        return bad("cannot read the GGUF header of '" + path + "'");
    }
    const size_t off = gguf_get_data_offset(g);
    int64_t      split_count = 0;
    int64_t      split_no    = 0;
    const int    k = gguf_find_key(g, "split.count");
    if (k >= 0) {
        split_count = (int64_t) gguf_get_val_u16(g, k);
    }
    const int    kn = gguf_find_key(g, "split.no");
    if (kn >= 0) {
        split_no = (int64_t) gguf_get_val_u16(g, kn);
    }
    if (split_count > 1) {
        std::vector<char> prefix(path.size() + 1, 0);
        if (!llama_split_prefix(prefix.data(), prefix.size(), path.c_str(), (int32_t) split_no, (int32_t) split_count)) {
            gguf_free(g);
            return bad("cannot derive split prefix for '" + path + "'");
        }
        gguf_context * merged = gguf_init_empty();
        gguf_set_kv(merged, g);
        gguf_remove_key(merged, "split.no");
        gguf_remove_key(merged, "split.count");
        gguf_remove_key(merged, "split.tensors.count");
        gguf_free(g);
        std::vector<ggml_context *> split_ctxs;
        split_ctxs.reserve((size_t) split_count);
        auto cleanup_splits = [&]() {
            gguf_free(merged);
            for (ggml_context * c : split_ctxs) {
                ggml_free(c);
            }
        };
        for (int64_t idx = 0; idx < split_count; ++idx) {
            std::vector<char> spath(path.size() + 64, 0);
            if (!llama_split_path(spath.data(), spath.size(), prefix.data(), (int32_t) idx, (int32_t) split_count)) {
                cleanup_splits();
                return bad("cannot build split path for split " + std::to_string(idx));
            }
            ggml_context *   gctx = nullptr;
            gguf_init_params sip  = { /*no_alloc*/ true, /*ctx*/ &gctx };
            gguf_context *   gs   = gguf_init_from_file(spath.data(), sip);
            if (!gs || !gctx) {
                if (gs)   gguf_free(gs);
                if (gctx) ggml_free(gctx);
                cleanup_splits();
                return bad("cannot read split GGUF header '" + std::string(spath.data()) + "'");
            }
            for (ggml_tensor * t = ggml_get_first_tensor(gctx); t != nullptr; t = ggml_get_next_tensor(gctx, t)) {
                gguf_add_tensor(merged, t);
            }
            gguf_free(gs);
            split_ctxs.push_back(gctx);
        }
        out.resize(gguf_get_meta_size(merged));
        gguf_get_meta_data(merged, out.data());
        cleanup_splits();
        return true;
    }
    gguf_free(g);
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) {
        return bad("cannot open '" + path + "': " + strerror(errno));
    }
    out.resize(off);
    const size_t got = fread(out.data(), 1, off, f);
    fclose(f);
    if (got != off) {
        return bad("short read of the GGUF header of '" + path + "'");
    }
    return true;
}

bool tp_hub_send_bringup(tp_comm & comm, const std::string & gguf_path, const llama_context_params & cparams, std::string * err) {
    std::vector<uint8_t> blob;
    if (!tp_read_gguf_meta_blob(gguf_path, blob, err)) {
        comm.abort("hub could not read the GGUF header");
        return false;
    }
    bring_hdr bh{};
    bh.magic = BRING_MAGIC;
    bh.n_ranks = (uint32_t) comm.n_ranks();
    const auto & sh = comm.shares();
    if (sh.size() > MAX_SHARES) {
        if (err) *err = "too many ranks";
        return false;
    }
    bh.n_shares = (uint32_t) sh.size();
    for (size_t i = 0; i < sh.size(); ++i) {
        bh.shares[i] = sh[i];
    }
    bh.meta_bytes = blob.size();
    bh.ctx        = tp_ctx_wire_from(cparams);
    for (int r = 1; r < comm.n_ranks(); ++r) {
        if (!comm.send_to(r, &bh, sizeof(bh)) || !comm.stream_tensor(r, META_NAME, blob.data(), blob.size()) || !comm.stream_end(r)) {
            if (err) *err = "sending the bring-up message to rank " + std::to_string(r) + " failed: " + comm.last_error();
            return false;
        }
    }
    LLAMA_LOG_INFO("tp hub: sent the GGUF header (%zu bytes) and the context parameters to %d worker(s)\n", blob.size(), comm.n_ranks() - 1);
    return true;
}

bool tp_hub_finish_bringup(tp_comm & comm, llama_model * model, int timeout_ms, std::string * err, int keepalive_ms) {
    const int n = comm.n_ranks();
    std::vector<bool> ready((size_t) n, false);
    int  pending = n - 1;
    auto now_ms = []() { return steady_us() / 1000; };
    const int64_t t0 = now_ms();
    int64_t last_ka  = t0;
    while (pending > 0) {
        if (now_ms() - t0 > timeout_ms) {
            if (err) *err = "timeout waiting for " + std::to_string(pending) + " worker(s) to become READY";
            return false;
        }
        for (int r = 1; r < n; ++r) {
            if (ready[(size_t) r] || !comm.poll_readable(r, 20)) {
                continue;
            }
            ready_msg m{};
            if (!comm.recv_from(r, &m, sizeof(m), 10000)) {
                if (err) *err = "no READY from rank " + std::to_string(r) + ": " + comm.last_error();
                return false;
            }
            if (m.magic != READY_MAGIC) {
                if (err) *err = "rank " + std::to_string(r) + " sent a malformed READY";
                return false;
            }
            if (m.status != 0) {
                m.msg[sizeof(m.msg) - 1] = 0;
                if (err) *err = "worker rank " + std::to_string(r) + " failed to come up: " + m.msg;
                return false;
            }
            ready[(size_t) r] = true;
            pending--;
        }
        // workers that are READY have not received a command yet: keep their bring-up wait alive while slower ones finish
        if (pending > 0 && now_ms() - last_ka >= keepalive_ms) {
            last_ka = now_ms();
            cmd_hdr ka{ CMD_MAGIC, TP_CMD_KEEPALIVE, 0, 0 };
            for (int r = 1; r < n; ++r) {
                if (ready[(size_t) r] && !comm.send_to(r, &ka, sizeof(ka))) {
                    if (err) *err = "keepalive to READY rank " + std::to_string(r) + " failed: " + comm.last_error();
                    return false;
                }
            }
        }
    }
    if (!tp_cmd_enable(model, err)) {
        return false;
    }
    // GO: the first real command of every worker; from here on the workers' idle deadline is the heartbeat deadline
    if (tp_hub_ping(model) != 0) {
        if (err) *err = "the GO ping after bring-up failed: " + comm.last_error();
        return false;
    }
    LLAMA_LOG_INFO("tp hub: all %d worker(s) are ready, lockstep command layer enabled\n", n - 1);
    return true;
}

tp_worker_session::~tp_worker_session() {
    if (ctx) {
        llama_free(ctx);
    }
    if (model) {
        llama_model_free(model);
    }
}

bool tp_worker_bringup(tp_comm & comm, const tp_worker_config & cfg, tp_worker_session & out, std::string * err) {
    auto fail = [&](const std::string & why) {
        if (err) *err = why;
        LLAMA_LOG_ERROR("tp worker (rank %d): bring-up failed: %s\n", comm.rank(), why.c_str());
        ready_msg m{};
        m.magic  = READY_MAGIC;
        m.status = 1;
        snprintf(m.msg, sizeof(m.msg), "%s", why.c_str());
        (void) comm.send_to(0, &m, sizeof(m)); // best effort: the hub may not be reading yet
        comm.abort(why.c_str());
        return false;
    };
    bring_hdr bh{};
    if (!comm.recv_from(0, &bh, sizeof(bh), cfg.bringup_timeout_ms)) {
        return fail("no bring-up message from rank 0: " + comm.last_error());
    }
    if (bh.magic != BRING_MAGIC || bh.n_shares > MAX_SHARES || bh.n_ranks != (uint32_t) comm.n_ranks()) {
        return fail("malformed bring-up message from rank 0");
    }
    std::vector<uint8_t> blob;
    {
        std::string name;
        size_t      bytes = 0;
        bool        ok = comm.recv_tensor(&name, &bytes, [&](const std::string & n, size_t b) -> void * {
            if (n != META_NAME || b != bh.meta_bytes || b == 0 || b > (1ull << 31)) {
                return nullptr;
            }
            blob.resize(b);
            return blob.data();
        }, 0, cfg.bringup_timeout_ms);
        if (!ok || name != META_NAME) {
            return fail("could not receive the GGUF metadata from rank 0: " + comm.last_error());
        }
        ok = comm.recv_tensor(&name, &bytes, [](const std::string &, size_t) -> void * { return nullptr; }, 0, cfg.bringup_timeout_ms);
        if (!ok || !name.empty()) {
            return fail("the metadata stream did not end where expected");
        }
    }
    const char * tp_local_model     = std::getenv("LLAMA_TP_LOCAL_MODEL");
    const bool   tp_use_local_model = tp_local_model && tp_local_model[0] != '\0' && tp_local_model[0] != '0';
    LLAMA_LOG_INFO("tp worker (rank %d): received the GGUF header (%zu bytes); %s\n",
            comm.rank(), blob.size(),
            tp_use_local_model ? "loading local shards from LLAMA_TP_LOCAL_MODEL" : "loading shards from rank 0");

    tp_model_config mc;
    mc.comm      = &comm;
    mc.rank      = comm.rank();
    mc.n_ranks   = comm.n_ranks();
    mc.shares.assign(bh.shares, bh.shares + bh.n_shares); // rank 0's shares are authoritative
    if (!tp_use_local_model) {
        mc.meta_blob = blob.data();
        mc.meta_size = blob.size();
    }
    llama_model_params mp = cfg.mparams;
    mp.tp        = &mc;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    out.model    = llama_model_load_from_file(tp_use_local_model ? tp_local_model : "<gguf metadata from tp rank 0>", mp);
    if (!out.model) {
        return fail("loading the model from rank 0's metadata and shards failed (see the log above)");
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_threads       = cfg.n_threads > 0 ? cfg.n_threads : cp.n_threads;
    cp.n_threads_batch = cfg.n_threads_batch > 0 ? cfg.n_threads_batch : cp.n_threads_batch;
    const std::string diff = tp_ctx_wire_apply(bh.ctx, cp);
    if (!diff.empty()) {
        LLAMA_LOG_INFO("tp worker (rank %d): using rank 0's context parameters, overriding local defaults: %s\n", comm.rank(), diff.c_str());
    }
    out.ctx = llama_init_from_model(out.model, cp);
    if (!out.ctx) {
        return fail("creating the context failed");
    }
    if (const std::string geo = tp_check_dsv4_geometry(bh.ctx, out.ctx); !geo.empty()) {
        return fail(geo);
    }
    if (cfg.test_ready_delay_ms > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(cfg.test_ready_delay_ms));
    }
    ready_msg ok{};
    ok.magic = READY_MAGIC;
    if (!comm.send_to(0, &ok, sizeof(ok))) {
        return fail("could not send READY to rank 0: " + comm.last_error());
    }
    LLAMA_LOG_INFO("tp worker (rank %d): ready (n_ctx %u, n_batch %u, n_ubatch %u)\n", comm.rank(), cp.n_ctx, cp.n_batch, cp.n_ubatch);
    return true;
}

bool tp_worker_run(tp_comm & comm, const tp_worker_config & cfg, const tp_worker_hooks * hooks, std::string * err) {
    tp_worker_session s;
    if (!tp_worker_bringup(comm, cfg, s, err)) {
        return false;
    }
    return tp_worker_loop(comm, s.ctx, hooks, err, cfg.idle_timeout_ms, cfg.bringup_timeout_ms);
}
