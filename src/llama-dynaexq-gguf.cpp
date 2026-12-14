#include "llama-dynaexq-gguf.h"

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <new>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

static_assert(
    sizeof(llama_dynaexq_override_params) <= GGML_MAX_OP_PARAMS,
    "llama_dynaexq_override_params must fit in ggml_tensor::op_params (64 bytes)");

namespace {

// =================================================================================================
// ABI-Safe Static Hook Thunks (Zero Undefined Function-Pointer Casts)
// =================================================================================================

int32_t dynaexq_thunk_acquire(
        void          * mgr,
        int32_t         layer,
        const int32_t * expert_ids,
        int32_t         n_ids,
        void         ** out_slot_ptrs,
        int32_t       * out_slot_handles) {
    return llama_dynaexq_acquire_resident_slots(
        static_cast<llama_dynaexq_manager *>(mgr),
        layer,
        expert_ids,
        n_ids,
        out_slot_ptrs,
        out_slot_handles);
}

void dynaexq_thunk_release(
        void          * mgr,
        const int32_t * slot_handles,
        int32_t         n_ids) {
    llama_dynaexq_release_slots(
        static_cast<llama_dynaexq_manager *>(mgr),
        slot_handles,
        n_ids);
}

void dynaexq_thunk_record_routing(
        void          * mgr,
        int32_t         layer,
        const int32_t * expert_ids,
        int32_t         n_ids) {
    llama_dynaexq_record_routing(
        static_cast<llama_dynaexq_manager *>(mgr),
        layer,
        expert_ids,
        n_ids);
}

const llama_dynaexq_op_hooks g_default_op_hooks = {
    /* .acquire_slots  = */ dynaexq_thunk_acquire,
    /* .release_slots  = */ dynaexq_thunk_release,
    /* .record_routing = */ dynaexq_thunk_record_routing,
};

// =================================================================================================
// Projection Name & File I/O Helpers
// =================================================================================================

std::string canonicalize_proj_name(const char * raw) {
    if (!raw || raw[0] == '\0') {
        return {};
    }
    std::string s(raw);
    const std::string suffix = ".weight";
    if (s.size() > suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0) {
        s.erase(s.size() - suffix.size());
    }
    if (s == "gate") {
        return "ffn_gate_exps";
    }
    if (s == "up") {
        return "ffn_up_exps";
    }
    if (s == "down") {
        return "ffn_down_exps";
    }
    return s;
}

std::string make_gguf_tensor_name(int32_t layer, const std::string & canonical_proj) {
    return "blk." + std::to_string(layer) + "." + canonical_proj + ".weight";
}

bool parse_moe_tensor_name(const char * name, int32_t & out_layer, std::string & out_proj) {
    if (!name) {
        return false;
    }
    std::string s(name);
    const std::string prefix = "blk.";
    const std::string suffix = ".weight";
    if (s.size() <= prefix.size() + suffix.size()) {
        return false;
    }
    if (s.compare(0, prefix.size(), prefix) != 0) {
        return false;
    }
    if (s.compare(s.size() - suffix.size(), suffix.size(), suffix) != 0) {
        return false;
    }
    const size_t dot = s.find('.', prefix.size());
    if (dot == std::string::npos || dot <= prefix.size()) {
        return false;
    }
    const std::string layer_str = s.substr(prefix.size(), dot - prefix.size());
    char * end_ptr = nullptr;
    const long parsed = std::strtol(layer_str.c_str(), &end_ptr, 10);
    if (!end_ptr || *end_ptr != '\0' || parsed < 0 || parsed > 100000) {
        return false;
    }
    const std::string proj = s.substr(dot + 1, s.size() - suffix.size() - (dot + 1));
    if (proj != "ffn_gate_exps" && proj != "ffn_up_exps" && proj != "ffn_down_exps") {
        return false;
    }
    out_layer = (int32_t) parsed;
    out_proj  = proj;
    return true;
}

bool seek_file_u64(FILE * fp, uint64_t offset) {
#if defined(_WIN32)
    return _fseeki64(fp, (int64_t) offset, SEEK_SET) == 0;
#else
    return fseeko(fp, (off_t) offset, SEEK_SET) == 0;
#endif
}

size_t compute_hp_expert_bytes(llama_dynaexq_dtype hp_dtype, int32_t d_out, int32_t d_in) {
    if (d_out <= 0 || d_in <= 0) {
        return 0;
    }
    switch (hp_dtype) {
        case LLAMA_DYNAEXQ_DTYPE_FP8_E4M3:
            return llama_dynaexq_fp8_expert_bytes(d_out, d_in);
        case LLAMA_DYNAEXQ_DTYPE_F16:
            return llama_dynaexq_f16_expert_bytes(d_out, d_in);
        case LLAMA_DYNAEXQ_DTYPE_Q8_0:
            if (d_in % ggml_blck_size(GGML_TYPE_Q8_0) != 0) {
                return 0;
            }
            return (size_t) d_out * ggml_row_size(GGML_TYPE_Q8_0, d_in);
        case LLAMA_DYNAEXQ_DTYPE_Q4_K:
            if (d_in % ggml_blck_size(GGML_TYPE_Q4_K) != 0) {
                return 0;
            }
            return (size_t) d_out * ggml_row_size(GGML_TYPE_Q4_K, d_in);
        default:
            return 0;
    }
}

size_t pack_f32_expert_to_hp(
        const float              * src_f32,
        int32_t                    d_out,
        int32_t                    d_in,
        llama_dynaexq_dtype   hp_dtype,
        void                     * dst,
        size_t                     dst_bytes) {
    if (!src_f32 || !dst || d_out <= 0 || d_in <= 0) {
        return 0;
    }
    switch (hp_dtype) {
        case LLAMA_DYNAEXQ_DTYPE_FP8_E4M3:
            return llama_dynaexq_pack_fp8_e4m3(src_f32, d_out, d_in, dst, dst_bytes);
        case LLAMA_DYNAEXQ_DTYPE_F16:
            return llama_dynaexq_pack_f16(src_f32, d_out, d_in, dst, dst_bytes);
        case LLAMA_DYNAEXQ_DTYPE_Q8_0:
        case LLAMA_DYNAEXQ_DTYPE_Q4_K: {
            const enum ggml_type gtype = (hp_dtype == LLAMA_DYNAEXQ_DTYPE_Q8_0)
                ? GGML_TYPE_Q8_0
                : GGML_TYPE_Q4_K;
            const ggml_type_traits * tr = ggml_get_type_traits(gtype);
            if (!tr || !tr->from_float_ref || d_in % tr->blck_size != 0) {
                return 0;
            }
            const size_t row_bytes = ggml_row_size(gtype, d_in);
            const size_t total     = (size_t) d_out * row_bytes;
            if (dst_bytes < total) {
                return 0;
            }
            uint8_t * out_bytes = (uint8_t *) dst;
            for (int32_t o = 0; o < d_out; ++o) {
                tr->from_float_ref(
                    src_f32 + (size_t) o * (size_t) d_in,
                    out_bytes + (size_t) o * row_bytes,
                    d_in);
            }
            return total;
        }
        default:
            return 0;
    }
}

struct file_closer {
    FILE * fp = nullptr;
    ~file_closer() {
        if (fp) {
            std::fclose(fp);
        }
    }
};

struct gguf_closer {
    gguf_context * ctx = nullptr;
    ~gguf_closer() {
        if (ctx) {
            gguf_free(ctx);
        }
    }
};

struct ggml_closer {
    ggml_context * ctx = nullptr;
    ~ggml_closer() {
        if (ctx) {
            ggml_free(ctx);
        }
    }
};

struct proj_key {
    int32_t     layer = -1;
    std::string proj;

    bool operator<(const proj_key & o) const {
        if (layer != o.layer) {
            return layer < o.layer;
        }
        return proj < o.proj;
    }
};

struct pool_key {
    std::string proj;
    int32_t     d_out    = 0;
    int32_t     d_in     = 0;
    int32_t     n_expert = 0;

    bool operator<(const pool_key & o) const {
        if (proj != o.proj) {
            return proj < o.proj;
        }
        if (d_out != o.d_out) {
            return d_out < o.d_out;
        }
        if (d_in != o.d_in) {
            return d_in < o.d_in;
        }
        return n_expert < o.n_expert;
    }
};

struct proj_record {
    int32_t              layer    = -1;
    std::string          proj;
    int32_t              d_out    = 0;
    int32_t              d_in     = 0;
    int32_t              n_expert = 0;
    std::vector<int32_t> se_ids;

    // Populated on finalize():
    int32_t pool_idx    = -1;
    int32_t local_layer = -1;
};

struct pool_entry {
    pool_key                     key;
    size_t                       expert_bytes = 0;
    size_t                       budget_bytes = 0;
    std::vector<int32_t>         model_layers;
    llama_dynaexq_manager * mgr          = nullptr;

    ~pool_entry() {
        if (mgr) {
            llama_dynaexq_free(mgr);
            mgr = nullptr;
        }
    }
};

// Fair proportional VRAM budget apportionment across projection pools:
//   1. First reserves slots for every pool's pinned Super Experts (if total budget allows).
//   2. Splits remaining budget proportionally to each pool's remaining total expert footprint.
//   3. Caps each pool at its full footprint (`n_layers * n_expert * expert_bytes`) so excess
//      budget is redistributed to larger pools rather than stranded.
std::vector<size_t> partition_vram_budget(
        size_t                        total_budget_bytes,
        const std::vector<size_t>   & expert_bytes_vec,
        const std::vector<size_t>   & max_useful_vec,
        const std::vector<size_t>   & se_min_bytes_vec) {
    const size_t n = expert_bytes_vec.size();
    std::vector<size_t> alloc(n, 0);
    if (n == 0 || total_budget_bytes == 0) {
        return alloc;
    }
    if (n == 1) {
        alloc[0] = std::min(total_budget_bytes, max_useful_vec[0]);
        return alloc;
    }

    size_t sum_max = 0;
    bool overflow = false;
    for (size_t i = 0; i < n; ++i) {
        if (max_useful_vec[i] > (size_t) -1 - sum_max) {
            overflow = true;
            break;
        }
        sum_max += max_useful_vec[i];
    }
    if (!overflow && total_budget_bytes >= sum_max) {
        return max_useful_vec;
    }

    size_t sum_se = 0;
    bool se_overflow = false;
    for (size_t i = 0; i < n; ++i) {
        if (se_min_bytes_vec[i] > (size_t) -1 - sum_se) {
            se_overflow = true;
            break;
        }
        sum_se += se_min_bytes_vec[i];
    }

    size_t rem = total_budget_bytes;
    if (!se_overflow && sum_se <= total_budget_bytes) {
        for (size_t i = 0; i < n; ++i) {
            alloc[i] = std::min(se_min_bytes_vec[i], max_useful_vec[i]);
        }
        rem = total_budget_bytes - sum_se;
    }

    // Iteratively distribute `rem` proportionally across pools with remaining capacity.
    std::vector<bool> capped(n, false);
    for (size_t round = 0; round < n && rem > 0; ++round) {
        double weight_sum = 0.0;
        for (size_t i = 0; i < n; ++i) {
            if (!capped[i] && alloc[i] < max_useful_vec[i]) {
                weight_sum += (double) (max_useful_vec[i] - alloc[i]);
            }
        }
        if (weight_sum <= 0.0) {
            break;
        }

        bool any_capped = false;
        size_t distributed = 0;
        std::vector<size_t> add(n, 0);
        for (size_t i = 0; i < n; ++i) {
            if (capped[i] || alloc[i] >= max_useful_vec[i]) {
                continue;
            }
            const size_t cap_rem = max_useful_vec[i] - alloc[i];
            const double exact   = (double) rem * ((double) cap_rem / weight_sum);
            const size_t share   = (exact >= (double) cap_rem) ? cap_rem : (size_t) std::floor(exact);
            if (share >= cap_rem) {
                add[i]     = cap_rem;
                capped[i]  = true;
                any_capped = true;
            } else {
                add[i] = share;
            }
            distributed += add[i];
        }
        for (size_t i = 0; i < n; ++i) {
            alloc[i] += add[i];
        }
        rem = (distributed <= rem) ? (rem - distributed) : 0;
        if (!any_capped) {
            // Give any tiny rounding remainder to pools that can absorb an extra slot.
            for (size_t i = 0; i < n && rem > 0; ++i) {
                if (alloc[i] < max_useful_vec[i]) {
                    const size_t take = std::min(rem, max_useful_vec[i] - alloc[i]);
                    alloc[i] += take;
                    rem      -= take;
                }
            }
            break;
        }
    }

    return alloc;
}

} // namespace

// =================================================================================================
// Public Hook & Op-Param Helpers
// =================================================================================================

const struct llama_dynaexq_op_hooks * llama_dynaexq_get_default_op_hooks(void) {
    return &g_default_op_hooks;
}

bool llama_dynaexq_pack_override_params(
        struct llama_dynaexq_manager * mgr,
        int32_t                             local_layer,
        enum llama_dynaexq_hp_dtype    hp_dtype,
        bool                                record_routing,
        void                              * op_params_out,
        size_t                              op_params_bytes) {
    if (!op_params_out || op_params_bytes < sizeof(llama_dynaexq_override_params)) {
        return false;
    }
    llama_dynaexq_override_params p{};
    p.mgr            = (void *) mgr;
    p.hooks          = &g_default_op_hooks;
    p.layer          = local_layer;
    p.hp_dtype       = (int32_t) hp_dtype;
    p.record_routing = record_routing ? 1 : 0;
    p.reserved       = 0;
    std::memcpy(op_params_out, &p, sizeof(p));
    return true;
}

// =================================================================================================
// CPU Post-Floor Hot-Expert Override
// =================================================================================================

int32_t llama_dynaexq_apply_override_cpu(
        struct llama_dynaexq_manager * mgr,
        int32_t                             layer,
        const float                       * x,
        const int32_t                     * ids,
        float                             * y_dst,
        int64_t                             d_out,
        int64_t                             d_in,
        int64_t                             n_used,
        int64_t                             n_tok,
        int64_t                             n_x,
        bool                                record_routing) {
    if (!mgr || !x || !ids || !y_dst ||
        d_out <= 0 || d_in <= 0 || n_used <= 0 || n_tok <= 0 || n_x <= 0 ||
        (n_used % n_x) != 0) {
        return -1;
    }

    const enum llama_dynaexq_hp_dtype dtype = llama_dynaexq_get_hp_dtype(mgr);
    if (dtype != LLAMA_DYNAEXQ_DTYPE_FP8_E4M3 && dtype != LLAMA_DYNAEXQ_DTYPE_F16) {
        return -1;
    }
    const size_t expected_bytes = compute_hp_expert_bytes(dtype, (int32_t) d_out, (int32_t) d_in);
    if (expected_bytes == 0 || expected_bytes > llama_dynaexq_get_expert_bytes(mgr)) {
        return -1;
    }

    const int64_t n_pairs = n_used * n_tok;
    if (n_pairs > (int64_t) INT32_MAX) {
        return -1;
    }

    std::vector<void *>  slot_ptrs((size_t) n_pairs, nullptr);
    std::vector<int32_t> slot_handles((size_t) n_pairs, -1);

    const int32_t hot_hits = llama_dynaexq_acquire_resident_slots(
        mgr, layer, ids, (int32_t) n_pairs, slot_ptrs.data(), slot_handles.data());

    if (record_routing) {
        for (int64_t t = 0; t < n_tok; ++t) {
            llama_dynaexq_record_routing(mgr, layer, ids + t * n_used, (int32_t) n_used);
        }
    }

    if (hot_hits <= 0) {
        return 0;
    }

    const bool is_cuda = llama_dynaexq_is_cuda(mgr);
    std::vector<uint8_t> host_scratch;
    if (is_cuda) {
        host_scratch.resize(expected_bytes);
    }

    int32_t replaced = 0;
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t s = 0; s < n_used; ++s) {
            const int64_t pair = t * n_used + s;
            const void * hp_ptr = slot_ptrs[(size_t) pair];
            if (!hp_ptr) {
                continue; // Cold expert: keep y_floor bit-exact.
            }
            if (is_cuda) {
                if (!llama_dynaexq_copy_slot_to_host(mgr, hp_ptr, host_scratch.data(), expected_bytes)) {
                    continue;
                }
                hp_ptr = host_scratch.data();
            }
            const int64_t ix1   = s % n_x;
            const float * x_col = x + (t * n_x + ix1) * d_in;
            float       * y_col = y_dst + (t * n_used + s) * d_out;
            if (llama_dynaexq_matvec_hp_cpu(hp_ptr, dtype, x_col, y_col, (int32_t) d_out, (int32_t) d_in)) {
                replaced++;
            }
        }
    }

    llama_dynaexq_release_slots(mgr, slot_handles.data(), (int32_t) n_pairs);
    return replaced;
}

int32_t llama_dynaexq_override_ggml_cpu(
        struct ggml_tensor       * dst,
        const struct ggml_tensor * y_floor,
        const struct ggml_tensor * x,
        const struct ggml_tensor * ids) {
    if (!dst || !y_floor || !x || !ids) {
        return -1;
    }
    if (dst->type != GGML_TYPE_F32 || y_floor->type != GGML_TYPE_F32 ||
        x->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return -1;
    }
    if (dst->nb[0] != sizeof(float) || y_floor->nb[0] != sizeof(float) || x->nb[0] != sizeof(float)) {
        return -1;
    }

    const int64_t d_out  = dst->ne[0];
    const int64_t n_used = dst->ne[1];
    const int64_t n_tok  = dst->ne[2];
    const int64_t d_in   = x->ne[0];
    const int64_t n_x    = x->ne[1];
    if (d_out <= 0 || n_used <= 0 || n_tok <= 0 || d_in <= 0 || n_x <= 0 ||
        (n_used % n_x) != 0 ||
        y_floor->ne[0] != d_out || y_floor->ne[1] != n_used || y_floor->ne[2] != n_tok ||
        x->ne[2] != n_tok || ids->ne[0] != n_used || ids->ne[1] != n_tok) {
        return -1;
    }

    // Copy y_floor -> dst when executing out-of-place so cold slots stay bit-exact.
    if (dst->data != y_floor->data) {
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t s = 0; s < n_used; ++s) {
                const char * src_row = (const char *) y_floor->data + (size_t) s * y_floor->nb[1] + (size_t) t * y_floor->nb[2];
                char       * dst_row = (char *) dst->data + (size_t) s * dst->nb[1] + (size_t) t * dst->nb[2];
                std::memcpy(dst_row, src_row, (size_t) d_out * sizeof(float));
            }
        }
    }

    llama_dynaexq_override_params params{};
    std::memcpy(&params, dst->op_params, sizeof(params));
    auto * mgr = static_cast<llama_dynaexq_manager *>(params.mgr);
    if (!mgr) {
        return 0;
    }

    const llama_dynaexq_op_hooks * hooks = params.hooks ? params.hooks : &g_default_op_hooks;
    const auto dtype = (enum llama_dynaexq_hp_dtype) params.hp_dtype;
    if (dtype != LLAMA_DYNAEXQ_DTYPE_FP8_E4M3 && dtype != LLAMA_DYNAEXQ_DTYPE_F16) {
        return -1;
    }
    const size_t expected_bytes = compute_hp_expert_bytes(dtype, (int32_t) d_out, (int32_t) d_in);
    if (expected_bytes == 0 || expected_bytes > llama_dynaexq_get_expert_bytes(mgr)) {
        return -1;
    }

    const int64_t n_pairs = n_used * n_tok;
    if (n_pairs > (int64_t) INT32_MAX) {
        return -1;
    }

    std::vector<int32_t> ids_flat((size_t) n_pairs);
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t s = 0; s < n_used; ++s) {
            const char * id_ptr = (const char *) ids->data + (size_t) s * ids->nb[0] + (size_t) t * ids->nb[1];
            int32_t e = -1;
            std::memcpy(&e, id_ptr, sizeof(e));
            ids_flat[(size_t) (t * n_used + s)] = e;
        }
    }

    std::vector<void *>  slot_ptrs((size_t) n_pairs, nullptr);
    std::vector<int32_t> slot_handles((size_t) n_pairs, -1);

    const int32_t hot_hits = hooks->acquire_slots(
        params.mgr, params.layer, ids_flat.data(), (int32_t) n_pairs, slot_ptrs.data(), slot_handles.data());

    if (params.record_routing && hooks->record_routing) {
        for (int64_t t = 0; t < n_tok; ++t) {
            hooks->record_routing(params.mgr, params.layer, ids_flat.data() + t * n_used, (int32_t) n_used);
        }
    }

    if (hot_hits <= 0) {
        return 0;
    }

    const bool is_cuda = llama_dynaexq_is_cuda(mgr);
    std::vector<uint8_t> host_scratch;
    if (is_cuda) {
        host_scratch.resize(expected_bytes);
    }

    int32_t replaced = 0;
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t s = 0; s < n_used; ++s) {
            const int64_t pair = t * n_used + s;
            const void * hp_ptr = slot_ptrs[(size_t) pair];
            if (!hp_ptr) {
                continue;
            }
            if (is_cuda) {
                if (!llama_dynaexq_copy_slot_to_host(mgr, hp_ptr, host_scratch.data(), expected_bytes)) {
                    continue;
                }
                hp_ptr = host_scratch.data();
            }
            const int64_t ix1   = s % n_x;
            const float * x_col = (const float *) ((const char *) x->data + (size_t) ix1 * x->nb[1] + (size_t) t * x->nb[2]);
            float       * y_col = (float *) ((char *) dst->data + (size_t) s * dst->nb[1] + (size_t) t * dst->nb[2]);
            if (llama_dynaexq_matvec_hp_cpu(hp_ptr, dtype, x_col, y_col, (int32_t) d_out, (int32_t) d_in)) {
                replaced++;
            }
        }
    }

    hooks->release_slots(params.mgr, slot_handles.data(), (int32_t) n_pairs);
    return replaced;
}

void llama_dynaexq_override_ggml_custom_cb(
        struct ggml_tensor       * dst,
        const struct ggml_tensor * a,
        const struct ggml_tensor * b,
        const struct ggml_tensor * c,
        int                        ith,
        int                        nth,
        void                     * userdata) {
    (void) nth;
    (void) userdata;
    if (ith != 0) {
        return;
    }
    (void) llama_dynaexq_override_ggml_cpu(dst, a, b, c);
}

// =================================================================================================
// Model-Level DynaExq Registry Implementation
// =================================================================================================

struct llama_dynaexq_model_runtime::impl {
    llama_dynaexq_model_config cfg;
    bool                            finalized      = false;
    int64_t                         loaded_experts = 0;

    std::map<proj_key, proj_record>                    projections;
    std::unordered_map<const ggml_tensor *, proj_key>  tensor_bindings;
    std::vector<std::unique_ptr<pool_entry>>           pools;

    explicit impl(const llama_dynaexq_model_config & c) : cfg(c) {}

    ~impl() {
        drain_all();
        pools.clear();
    }

    void drain_all() {
        for (auto & p : pools) {
            if (p && p->mgr) {
                llama_dynaexq_drain_promotions(p->mgr);
            }
        }
    }

    bool attach(
            int32_t         layer,
            const char    * proj_name,
            int32_t         d_out,
            int32_t         d_in,
            int32_t         n_expert,
            const int32_t * se_ids,
            int32_t         n_se) {
        if (layer < 0 || d_out <= 0 || d_in <= 0 || n_expert <= 0) {
            return false;
        }
        const std::string proj = canonicalize_proj_name(proj_name);
        if (proj.empty()) {
            return false;
        }
        if (compute_hp_expert_bytes(cfg.hp_dtype, d_out, d_in) == 0) {
            return false;
        }

        const proj_key key{ layer, proj };
        auto it = projections.find(key);
        if (it != projections.end()) {
            proj_record & rec = it->second;
            if (rec.d_out != d_out || rec.d_in != d_in || rec.n_expert != n_expert) {
                return false;
            }
            if (se_ids && n_se > 0) {
                std::set<int32_t> uniq(rec.se_ids.begin(), rec.se_ids.end());
                std::vector<int32_t> added;
                for (int32_t i = 0; i < n_se; ++i) {
                    if (se_ids[i] >= 0 && se_ids[i] < n_expert && uniq.insert(se_ids[i]).second) {
                        rec.se_ids.push_back(se_ids[i]);
                        added.push_back(se_ids[i]);
                    }
                }
                if (finalized && !added.empty() && rec.pool_idx >= 0 &&
                    rec.pool_idx < (int32_t) pools.size() && pools[(size_t) rec.pool_idx]->mgr) {
                    llama_dynaexq_pin_super_experts(
                        pools[(size_t) rec.pool_idx]->mgr,
                        rec.local_layer,
                        added.data(),
                        (int32_t) added.size());
                }
            }
            return true;
        }

        if (finalized) {
            // Do not invalidate existing managers / binding pointers after finalization.
            return false;
        }

        proj_record rec;
        rec.layer    = layer;
        rec.proj     = proj;
        rec.d_out    = d_out;
        rec.d_in     = d_in;
        rec.n_expert = n_expert;
        if (se_ids && n_se > 0) {
            std::set<int32_t> uniq;
            for (int32_t i = 0; i < n_se; ++i) {
                if (se_ids[i] >= 0 && se_ids[i] < n_expert && uniq.insert(se_ids[i]).second) {
                    rec.se_ids.push_back(se_ids[i]);
                }
            }
        }
        projections.emplace(key, std::move(rec));
        return true;
    }

    bool ensure_finalized() {
        if (finalized) {
            return true;
        }
        if (projections.empty()) {
            return false;
        }

        // Group projections into pools by (canonical_proj, d_out, d_in, n_expert).
        std::map<pool_key, int32_t> key_to_pool;
        std::vector<std::unique_ptr<pool_entry>> new_pools;
        std::vector<size_t> expert_bytes_vec;
        std::vector<size_t> max_useful_vec;
        std::vector<size_t> se_min_bytes_vec;

        for (auto & kv : projections) {
            proj_record & rec = kv.second;
            const pool_key pk{ rec.proj, rec.d_out, rec.d_in, rec.n_expert };
            auto pit = key_to_pool.find(pk);
            int32_t pidx = -1;
            if (pit == key_to_pool.end()) {
                pidx = (int32_t) new_pools.size();
                key_to_pool.emplace(pk, pidx);
                auto pe = std::make_unique<pool_entry>();
                pe->key          = pk;
                pe->expert_bytes = compute_hp_expert_bytes(cfg.hp_dtype, rec.d_out, rec.d_in);
                new_pools.push_back(std::move(pe));
                expert_bytes_vec.push_back(new_pools.back()->expert_bytes);
                max_useful_vec.push_back(0);
                se_min_bytes_vec.push_back(0);
            } else {
                pidx = pit->second;
            }
            pool_entry & pe = *new_pools[(size_t) pidx];
            rec.pool_idx    = pidx;
            rec.local_layer = (int32_t) pe.model_layers.size();
            pe.model_layers.push_back(rec.layer);

            const size_t layer_bytes = (size_t) rec.n_expert * pe.expert_bytes;
            max_useful_vec[(size_t) pidx]   += layer_bytes;
            se_min_bytes_vec[(size_t) pidx] += rec.se_ids.size() * pe.expert_bytes;
        }

        const double gb_bytes = std::max(0.0, cfg.vram_budget_gb) * (1024.0 * 1024.0 * 1024.0);
        const size_t total_budget = (size_t) std::llround(gb_bytes);
        const std::vector<size_t> budgets = partition_vram_budget(
            total_budget, expert_bytes_vec, max_useful_vec, se_min_bytes_vec);

        for (size_t i = 0; i < new_pools.size(); ++i) {
            pool_entry & pe = *new_pools[i];
            pe.budget_bytes = budgets[i];

            llama_dynaexq_params mp = llama_dynaexq_default_params();
            mp.n_layer              = (int32_t) pe.model_layers.size();
            mp.n_expert             = pe.key.n_expert;
            mp.expert_bytes         = pe.expert_bytes;
            mp.vram_budget_bytes    = pe.budget_bytes;
            mp.hp_dtype             = cfg.hp_dtype;
            mp.device_id            = cfg.device_id;
            mp.ewma_alpha           = cfg.ewma_alpha;
            mp.super_expert_bonus   = cfg.super_expert_bonus;
            mp.admission_hysteresis = cfg.admission_hysteresis;
            mp.promote_top_k        = cfg.promote_top_k;

            pe.mgr = llama_dynaexq_create(&mp);
            if (!pe.mgr) {
                return false;
            }
        }

        pools = std::move(new_pools);
        finalized = true;

        // Automatically pin every registered Super Expert.
        for (const auto & kv : projections) {
            const proj_record & rec = kv.second;
            if (!rec.se_ids.empty() && rec.pool_idx >= 0) {
                llama_dynaexq_pin_super_experts(
                    pools[(size_t) rec.pool_idx]->mgr,
                    rec.local_layer,
                    rec.se_ids.data(),
                    (int32_t) rec.se_ids.size());
            }
        }
        return true;
    }

    bool load_donor_gguf(const std::string & path_arg) {
        const std::string path = path_arg.empty() ? cfg.hp_gguf_path : path_arg;
        if (path.empty()) {
            return false;
        }

        ggml_context * raw_meta_ctx = nullptr;
        gguf_init_params gparams{};
        gparams.no_alloc = true;
        gparams.ctx      = &raw_meta_ctx;

        gguf_closer gctx{ gguf_init_from_file(path.c_str(), gparams) };
        ggml_closer mctx{ raw_meta_ctx };
        if (!gctx.ctx || !mctx.ctx) {
            return false;
        }

        // Auto-discover MoE expert stacks if the caller hasn't attached projections yet.
        if (projections.empty()) {
            const int64_t n_tensors = gguf_get_n_tensors(gctx.ctx);
            for (int64_t tid = 0; tid < n_tensors; ++tid) {
                const char * tname = gguf_get_tensor_name(gctx.ctx, tid);
                int32_t layer = -1;
                std::string proj;
                if (!parse_moe_tensor_name(tname, layer, proj)) {
                    continue;
                }
                const ggml_tensor * t = ggml_get_tensor(mctx.ctx, tname);
                if (!t || t->ne[0] <= 0 || t->ne[1] <= 0 || t->ne[2] <= 0) {
                    continue;
                }
                (void) attach(layer, proj.c_str(), (int32_t) t->ne[1], (int32_t) t->ne[0], (int32_t) t->ne[2], nullptr, 0);
            }
        }

        if (!ensure_finalized()) {
            return false;
        }

        file_closer f{ std::fopen(path.c_str(), "rb") };
        if (!f.fp) {
            return false;
        }

        const uint64_t data_offset = (uint64_t) gguf_get_data_offset(gctx.ctx);
        std::vector<uint8_t> raw_expert_buf;
        std::vector<float>   f32_expert_buf;
        std::vector<uint8_t> packed_buf;

        int64_t tensors_loaded = 0;

        for (const auto & kv : projections) {
            const proj_record & rec = kv.second;
            if (rec.pool_idx < 0 || rec.pool_idx >= (int32_t) pools.size()) {
                continue;
            }
            pool_entry & pe = *pools[(size_t) rec.pool_idx];
            if (!pe.mgr) {
                continue;
            }

            const std::string tname = make_gguf_tensor_name(rec.layer, rec.proj);
            const int64_t tid = gguf_find_tensor(gctx.ctx, tname.c_str());
            if (tid < 0) {
                continue;
            }
            const ggml_tensor * t = ggml_get_tensor(mctx.ctx, tname.c_str());
            if (!t) {
                continue;
            }
            // GGUF MoE expert stack shape: [d_in, d_out, n_expert].
            if (t->ne[0] != rec.d_in || t->ne[1] != rec.d_out || t->ne[2] != rec.n_expert) {
                return false;
            }

            const enum ggml_type ttype = t->type;
            const ggml_type_traits * traits = ggml_get_type_traits(ttype);
            if (!traits || (ttype != GGML_TYPE_F32 && traits->to_float == nullptr)) {
                return false;
            }
            if (rec.d_in % traits->blck_size != 0) {
                return false;
            }

            const size_t row_bytes        = ggml_row_size(ttype, rec.d_in);
            const size_t expert_raw_bytes = (size_t) rec.d_out * row_bytes;
            const uint64_t tensor_off     = data_offset + (uint64_t) gguf_get_tensor_offset(gctx.ctx, tid);
            if (!seek_file_u64(f.fp, tensor_off)) {
                return false;
            }

            const bool direct_raw_match =
                (cfg.hp_dtype == LLAMA_DYNAEXQ_DTYPE_F16  && ttype == GGML_TYPE_F16)  ||
                (cfg.hp_dtype == LLAMA_DYNAEXQ_DTYPE_Q8_0 && ttype == GGML_TYPE_Q8_0) ||
                (cfg.hp_dtype == LLAMA_DYNAEXQ_DTYPE_Q4_K && ttype == GGML_TYPE_Q4_K);

            raw_expert_buf.resize(expert_raw_bytes);
            if (!direct_raw_match) {
                f32_expert_buf.resize((size_t) rec.d_out * (size_t) rec.d_in);
                packed_buf.resize(pe.expert_bytes);
            }

            for (int32_t e = 0; e < rec.n_expert; ++e) {
                if (std::fread(raw_expert_buf.data(), 1, expert_raw_bytes, f.fp) != expert_raw_bytes) {
                    return false;
                }

                if (direct_raw_match) {
                    if (expert_raw_bytes != pe.expert_bytes) {
                        return false;
                    }
                    if (!llama_dynaexq_register_host_expert(
                            pe.mgr, rec.local_layer, e, raw_expert_buf.data(), expert_raw_bytes)) {
                        return false;
                    }
                } else {
                    if (ttype == GGML_TYPE_F32) {
                        std::memcpy(f32_expert_buf.data(), raw_expert_buf.data(), expert_raw_bytes);
                    } else {
                        for (int32_t o = 0; o < rec.d_out; ++o) {
                            traits->to_float(
                                raw_expert_buf.data() + (size_t) o * row_bytes,
                                f32_expert_buf.data() + (size_t) o * (size_t) rec.d_in,
                                rec.d_in);
                        }
                    }

                    const size_t n_packed = pack_f32_expert_to_hp(
                        f32_expert_buf.data(),
                        rec.d_out,
                        rec.d_in,
                        cfg.hp_dtype,
                        packed_buf.data(),
                        packed_buf.size());
                    if (n_packed == 0) {
                        return false;
                    }
                    if (!llama_dynaexq_register_host_expert(
                            pe.mgr, rec.local_layer, e, packed_buf.data(), n_packed)) {
                        return false;
                    }
                }
                loaded_experts++;
            }
            tensors_loaded++;
        }

        return tensors_loaded > 0;
    }

    bool register_f32_stack(
            int32_t       layer,
            const char  * proj_name,
            const float * w_f32,
            int32_t       n_expert,
            int32_t       d_out,
            int32_t       d_in) {
        if (!w_f32 || n_expert <= 0 || d_out <= 0 || d_in <= 0) {
            return false;
        }
        const std::string proj = canonicalize_proj_name(proj_name);
        if (proj.empty()) {
            return false;
        }
        if (projections.find(proj_key{ layer, proj }) == projections.end()) {
            if (!attach(layer, proj.c_str(), d_out, d_in, n_expert, nullptr, 0)) {
                return false;
            }
        }
        if (!ensure_finalized()) {
            return false;
        }
        auto it = projections.find(proj_key{ layer, proj });
        if (it == projections.end()) {
            return false;
        }
        const proj_record & rec = it->second;
        if (rec.d_out != d_out || rec.d_in != d_in || rec.n_expert != n_expert || rec.pool_idx < 0) {
            return false;
        }
        pool_entry & pe = *pools[(size_t) rec.pool_idx];
        std::vector<uint8_t> packed_buf(pe.expert_bytes);
        const size_t expert_elems = (size_t) d_out * (size_t) d_in;

        for (int32_t e = 0; e < n_expert; ++e) {
            const size_t n_packed = pack_f32_expert_to_hp(
                w_f32 + (size_t) e * expert_elems,
                d_out,
                d_in,
                cfg.hp_dtype,
                packed_buf.data(),
                packed_buf.size());
            if (n_packed == 0) {
                return false;
            }
            if (!llama_dynaexq_register_host_expert(
                    pe.mgr, rec.local_layer, e, packed_buf.data(), n_packed)) {
                return false;
            }
            loaded_experts++;
        }
        return true;
    }

    bool register_f32_single(
            int32_t       layer,
            const char  * proj_name,
            int32_t       expert_id,
            const float * w_f32,
            int32_t       d_out,
            int32_t       d_in) {
        if (!w_f32 || expert_id < 0 || d_out <= 0 || d_in <= 0) {
            return false;
        }
        const std::string proj = canonicalize_proj_name(proj_name);
        if (proj.empty() || !ensure_finalized()) {
            return false;
        }
        auto it = projections.find(proj_key{ layer, proj });
        if (it == projections.end()) {
            return false;
        }
        const proj_record & rec = it->second;
        if (rec.d_out != d_out || rec.d_in != d_in || expert_id >= rec.n_expert || rec.pool_idx < 0) {
            return false;
        }
        pool_entry & pe = *pools[(size_t) rec.pool_idx];
        std::vector<uint8_t> packed_buf(pe.expert_bytes);
        const size_t n_packed = pack_f32_expert_to_hp(
            w_f32, d_out, d_in, cfg.hp_dtype, packed_buf.data(), packed_buf.size());
        if (n_packed == 0) {
            return false;
        }
        if (!llama_dynaexq_register_host_expert(
                pe.mgr, rec.local_layer, expert_id, packed_buf.data(), n_packed)) {
            return false;
        }
        loaded_experts++;
        return true;
    }

    bool fill_binding(const proj_record & rec, llama_dynaexq_projection_binding * out) const {
        if (!finalized || !out || rec.pool_idx < 0 || rec.pool_idx >= (int32_t) pools.size()) {
            return false;
        }
        const pool_entry & pe = *pools[(size_t) rec.pool_idx];
        if (!pe.mgr) {
            return false;
        }
        out->mgr         = pe.mgr;
        out->local_layer = rec.local_layer;
        out->model_layer = rec.layer;
        out->d_out       = rec.d_out;
        out->d_in        = rec.d_in;
        out->n_expert    = rec.n_expert;
        out->hp_dtype    = cfg.hp_dtype;
        return true;
    }
};

// =================================================================================================
// C++ `llama_dynaexq_model_runtime` Methods
// =================================================================================================

llama_dynaexq_model_runtime::llama_dynaexq_model_runtime(const llama_dynaexq_model_config & cfg)
    : pimpl(std::make_unique<impl>(cfg)) {}

llama_dynaexq_model_runtime::~llama_dynaexq_model_runtime() = default;

llama_dynaexq_model_runtime::llama_dynaexq_model_runtime(llama_dynaexq_model_runtime &&) noexcept = default;
llama_dynaexq_model_runtime & llama_dynaexq_model_runtime::operator=(llama_dynaexq_model_runtime &&) noexcept = default;

bool llama_dynaexq_model_runtime::attach_projection(
        int32_t         layer,
        const char    * proj_name,
        int32_t         d_out,
        int32_t         d_in,
        int32_t         n_expert,
        const int32_t * se_ids,
        int32_t         n_se) {
    return pimpl && pimpl->attach(layer, proj_name, d_out, d_in, n_expert, se_ids, n_se);
}

bool llama_dynaexq_model_runtime::bind_weight_tensor(
        int32_t                    layer,
        const char               * proj_name,
        const struct ggml_tensor * weight_tensor) {
    if (!pimpl || !weight_tensor || layer < 0) {
        return false;
    }
    const std::string proj = canonicalize_proj_name(proj_name);
    if (proj.empty()) {
        return false;
    }
    const proj_key key{ layer, proj };
    if (pimpl->projections.find(key) == pimpl->projections.end()) {
        return false;
    }
    pimpl->tensor_bindings[weight_tensor] = key;
    return true;
}

bool llama_dynaexq_model_runtime::finalize() {
    return pimpl && pimpl->ensure_finalized();
}

bool llama_dynaexq_model_runtime::load_hp_gguf(const std::string & hp_gguf_path) {
    return pimpl && pimpl->load_donor_gguf(hp_gguf_path);
}

bool llama_dynaexq_model_runtime::register_f32_expert_stack(
        int32_t       layer,
        const char  * proj_name,
        const float * w_f32,
        int32_t       n_expert,
        int32_t       d_out,
        int32_t       d_in) {
    return pimpl && pimpl->register_f32_stack(layer, proj_name, w_f32, n_expert, d_out, d_in);
}

bool llama_dynaexq_model_runtime::register_f32_expert(
        int32_t       layer,
        const char  * proj_name,
        int32_t       expert_id,
        const float * w_f32,
        int32_t       d_out,
        int32_t       d_in) {
    return pimpl && pimpl->register_f32_single(layer, proj_name, expert_id, w_f32, d_out, d_in);
}

bool llama_dynaexq_model_runtime::get_binding(
        int32_t                                 layer,
        const char                            * proj_name,
        llama_dynaexq_projection_binding * out) const {
    if (!pimpl || !out || layer < 0) {
        return false;
    }
    const std::string proj = canonicalize_proj_name(proj_name);
    if (proj.empty()) {
        return false;
    }
    auto it = pimpl->projections.find(proj_key{ layer, proj });
    if (it == pimpl->projections.end()) {
        return false;
    }
    return pimpl->fill_binding(it->second, out);
}

bool llama_dynaexq_model_runtime::get_binding_by_tensor(
        const struct ggml_tensor              * weight_tensor,
        llama_dynaexq_projection_binding * out) const {
    if (!pimpl || !weight_tensor || !out) {
        return false;
    }
    auto tit = pimpl->tensor_bindings.find(weight_tensor);
    if (tit == pimpl->tensor_bindings.end()) {
        return false;
    }
    auto pit = pimpl->projections.find(tit->second);
    if (pit == pimpl->projections.end()) {
        return false;
    }
    return pimpl->fill_binding(pit->second, out);
}

bool llama_dynaexq_model_runtime::fill_op_params(
        const llama_dynaexq_projection_binding & binding,
        bool                                          record_routing,
        void                                        * op_params_out,
        size_t                                        op_params_bytes) const {
    return llama_dynaexq_pack_override_params(
        binding.mgr,
        binding.local_layer,
        binding.hp_dtype,
        record_routing,
        op_params_out,
        op_params_bytes);
}

void llama_dynaexq_model_runtime::drain_promotions() {
    if (pimpl) {
        pimpl->drain_all();
    }
}

llama_dynaexq_stats llama_dynaexq_model_runtime::aggregate_stats() const {
    llama_dynaexq_stats agg{};
    if (!pimpl) {
        return agg;
    }
    for (const auto & pe : pimpl->pools) {
        if (!pe || !pe->mgr) {
            continue;
        }
        const llama_dynaexq_stats s = llama_dynaexq_stats_get(pe->mgr);
        agg.total_lookups        += s.total_lookups;
        agg.hot_hits             += s.hot_hits;
        agg.floor_fallbacks      += s.floor_fallbacks;
        agg.promotions_completed += s.promotions_completed;
        agg.evictions            += s.evictions;
        agg.pinned_super_experts += s.pinned_super_experts;
        agg.bytes_used           += s.bytes_used;
        agg.bytes_budget         += s.bytes_budget;
    }
    agg.hit_rate = (agg.total_lookups > 0)
        ? ((double) agg.hot_hits / (double) agg.total_lookups)
        : 0.0;
    return agg;
}

void llama_dynaexq_model_runtime::reset_stats() {
    if (!pimpl) {
        return;
    }
    for (auto & pe : pimpl->pools) {
        if (pe && pe->mgr) {
            llama_dynaexq_reset_stats(pe->mgr);
        }
    }
}

size_t llama_dynaexq_model_runtime::n_pools() const {
    return pimpl ? pimpl->pools.size() : 0;
}

size_t llama_dynaexq_model_runtime::n_projections() const {
    return pimpl ? pimpl->projections.size() : 0;
}

int64_t llama_dynaexq_model_runtime::n_loaded_experts() const {
    return pimpl ? pimpl->loaded_experts : 0;
}

bool llama_dynaexq_model_runtime::is_cuda() const {
    if (!pimpl || pimpl->pools.empty()) {
        return false;
    }
    for (const auto & pe : pimpl->pools) {
        if (pe && pe->mgr && llama_dynaexq_is_cuda(pe->mgr)) {
            return true;
        }
    }
    return false;
}

const llama_dynaexq_model_config & llama_dynaexq_model_runtime::config() const {
    static const llama_dynaexq_model_config k_default{};
    return pimpl ? pimpl->cfg : k_default;
}

// =================================================================================================
// C Opaque Handle Forwarding API
// =================================================================================================

struct llama_dynaexq_model_c_config llama_dynaexq_model_c_config_default(void) {
    struct llama_dynaexq_model_c_config c{};
    c.vram_budget_gb       = 4.0;
    c.hp_dtype             = LLAMA_DYNAEXQ_DTYPE_FP8_E4M3;
    c.hp_gguf_path         = nullptr;
    c.promote_top_k        = 0;
    c.ewma_alpha           = 0.05f;
    c.device_id            = 0;
    c.super_expert_bonus   = 1000.0f;
    c.admission_hysteresis = 1.05f;
    return c;
}

struct llama_dynaexq_model_runtime * llama_dynaexq_model_runtime_create(
        const struct llama_dynaexq_model_c_config * cfg) {
    llama_dynaexq_model_config cpp_cfg;
    if (cfg) {
        cpp_cfg.vram_budget_gb       = cfg->vram_budget_gb;
        cpp_cfg.hp_dtype             = cfg->hp_dtype;
        cpp_cfg.hp_gguf_path         = cfg->hp_gguf_path ? std::string(cfg->hp_gguf_path) : std::string();
        cpp_cfg.promote_top_k        = cfg->promote_top_k;
        cpp_cfg.ewma_alpha           = cfg->ewma_alpha;
        cpp_cfg.device_id            = cfg->device_id;
        cpp_cfg.super_expert_bonus   = cfg->super_expert_bonus;
        cpp_cfg.admission_hysteresis = cfg->admission_hysteresis;
    }
    return new (std::nothrow) llama_dynaexq_model_runtime(cpp_cfg);
}

void llama_dynaexq_model_runtime_free(struct llama_dynaexq_model_runtime * rt) {
    delete rt;
}

bool llama_dynaexq_model_runtime_attach_projection(
        struct llama_dynaexq_model_runtime * rt,
        int32_t                                   layer,
        const char                              * proj_name,
        int32_t                                   d_out,
        int32_t                                   d_in,
        int32_t                                   n_expert,
        const int32_t                           * se_ids,
        int32_t                                   n_se) {
    return rt && rt->attach_projection(layer, proj_name, d_out, d_in, n_expert, se_ids, n_se);
}

bool llama_dynaexq_model_runtime_bind_tensor(
        struct llama_dynaexq_model_runtime * rt,
        int32_t                                   layer,
        const char                              * proj_name,
        const struct ggml_tensor                * weight_tensor) {
    return rt && rt->bind_weight_tensor(layer, proj_name, weight_tensor);
}

bool llama_dynaexq_model_runtime_finalize(struct llama_dynaexq_model_runtime * rt) {
    return rt && rt->finalize();
}

bool llama_dynaexq_model_runtime_load_hp_gguf(
        struct llama_dynaexq_model_runtime * rt,
        const char                              * hp_gguf_path) {
    return rt && rt->load_hp_gguf(hp_gguf_path ? std::string(hp_gguf_path) : std::string());
}

bool llama_dynaexq_model_runtime_register_f32_stack(
        struct llama_dynaexq_model_runtime * rt,
        int32_t                                   layer,
        const char                              * proj_name,
        const float                             * w_f32,
        int32_t                                   n_expert,
        int32_t                                   d_out,
        int32_t                                   d_in) {
    return rt && rt->register_f32_expert_stack(layer, proj_name, w_f32, n_expert, d_out, d_in);
}

bool llama_dynaexq_model_runtime_get_binding(
        const struct llama_dynaexq_model_runtime * rt,
        int32_t                                         layer,
        const char                                    * proj_name,
        struct llama_dynaexq_projection_binding  * out) {
    return rt && rt->get_binding(layer, proj_name, out);
}

bool llama_dynaexq_model_runtime_get_binding_by_tensor(
        const struct llama_dynaexq_model_runtime * rt,
        const struct ggml_tensor                      * weight_tensor,
        struct llama_dynaexq_projection_binding  * out) {
    return rt && rt->get_binding_by_tensor(weight_tensor, out);
}

void llama_dynaexq_model_runtime_drain(struct llama_dynaexq_model_runtime * rt) {
    if (rt) {
        rt->drain_promotions();
    }
}

struct llama_dynaexq_stats llama_dynaexq_model_runtime_stats(
        const struct llama_dynaexq_model_runtime * rt) {
    return rt ? rt->aggregate_stats() : llama_dynaexq_stats{};
}

void llama_dynaexq_model_runtime_reset_stats(struct llama_dynaexq_model_runtime * rt) {
    if (rt) {
        rt->reset_stats();
    }
}
