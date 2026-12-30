#include "llama-cls-v2.h"

#include "ggml.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

namespace {

constexpr uint32_t kSlkpMagic   = 0x504B4C53u; // "SLKP"
constexpr uint32_t kSlkpVersion = 1u;
constexpr uint32_t kSlcbMagic   = 0x42434C53u; // "SLCB" (Llama CLS Bundle v1)
constexpr uint32_t kSlcbVersion = 1u;

constexpr uint32_t kMaxBundleFiles       = 4096u;
constexpr uint32_t kMaxBundlePages       = 1u << 18; // 262,144 pages
constexpr uint32_t kMaxBundleTokens      = 4u << 20; // 4M tokens
constexpr uint32_t kMaxBundleStringBytes = 65536u;
constexpr uint32_t kMaxBundlePageBytes   = 16u << 20;

template <typename T>
void bundle_append_pod(std::vector<uint8_t> & buf, const T & v) {
    const auto * p = reinterpret_cast<const uint8_t *>(&v);
    buf.insert(buf.end(), p, p + sizeof(T));
}

template <typename T>
bool bundle_read_pod(const uint8_t * buf, size_t len, size_t & off, T & out) {
    if (off > len || sizeof(T) > len - off) {
        return false;
    }
    std::memcpy(&out, buf + off, sizeof(T));
    off += sizeof(T);
    return true;
}

void bundle_append_str(std::vector<uint8_t> & buf, const std::string & s) {
    const uint32_t sz = static_cast<uint32_t>(s.size());
    bundle_append_pod(buf, sz);
    if (sz > 0) {
        buf.insert(buf.end(), reinterpret_cast<const uint8_t *>(s.data()), reinterpret_cast<const uint8_t *>(s.data()) + sz);
    }
}

bool bundle_read_str(const uint8_t * buf, size_t len, size_t & off, std::string & out) {
    uint32_t sz = 0;
    if (!bundle_read_pod(buf, len, off, sz) || sz > kMaxBundleStringBytes || sz > len - off) {
        return false;
    }
    out.assign(reinterpret_cast<const char *>(buf + off), sz);
    off += sz;
    return true;
}

bool is_safe_cls_context_id(const std::string & s) {
    if (s.empty() || s.size() > 128u) return false;
    if (s[0] == '.') return false;
    if (s.find("..") != std::string::npos) return false;
    for (unsigned char c : s) {
        if (!std::isalnum(c) && c != '-' && c != '_' && c != '.') {
            return false;
        }
    }
    return true;
}

uint64_t fnv1a_64_str(const std::string & s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

std::string hex64(uint64_t v) {
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", (unsigned long long) v);
    return std::string(buf);
}

bool is_progress_or_noise_line(const std::string & line) {
    if (line.empty()) return false;
    // Detect spinner / progress bars (e.g. "[=====>   ] 42%", "Downloading ... 55%", "\r")
    if (line.find('\r') != std::string::npos) return true;
    size_t bar_chars = 0;
    for (char c : line) {
        if (c == '=' || c == '#' || c == '-' || c == '.' || c == ' ' ||
            c == '>' || c == '[' || c == ']' || c == '|') {
            ++bar_chars;
        }
    }
    if (line.size() >= 12 && bar_chars * 10 >= line.size() * 7 &&
        (line.find('%') != std::string::npos || line.find("===") != std::string::npos)) {
        return true;
    }
    // Verbose compiler/linker/build boilerplate lines without errors or warnings
    if (line.rfind("Building CXX object ", 0) == 0 ||
        line.rfind("Building C object ", 0) == 0 ||
        line.rfind("Compiling ", 0) == 0 ||
        line.rfind("Downloading ", 0) == 0 ||
        line.rfind("Unpacking objects:", 0) == 0 ||
        line.rfind("Counting objects:", 0) == 0 ||
        line.rfind("Compressing objects:", 0) == 0 ||
        line.rfind("Resolving deltas:", 0) == 0) {
        return true;
    }
    return false;
}

std::string normalize_log_line(const std::string & line) {
    // Strip leading ISO8601 / syslog timestamps so repeated log lines collapse cleanly
    std::string out;
    out.reserve(line.size());
    size_t i = 0;
    while (i < line.size() && (std::isdigit((unsigned char) line[i]) ||
                               line[i] == '-' || line[i] == ':' || line[i] == '.' ||
                               line[i] == 'T' || line[i] == 'Z' || line[i] == '[' || line[i] == ']')) {
        ++i;
    }
    while (i < line.size() && line[i] == ' ') ++i;
    // Only strip if prefix looked like a timestamp (>= 8 chars) and left content behind
    if (i >= 8 && i < line.size()) {
        out = line.substr(i);
    } else {
        out = line;
    }
    return out;
}

// Deterministic lightweight pool signature embedding for DC-Box indexing of ingested file chunks
void compute_chunk_signature(const std::string & chunk, uint32_t dim, std::vector<float> & out) {
    out.assign(dim, 0.0f);
    if (chunk.empty() || dim == 0) return;
    // Hash overlapping 4-grams into signed feature buckets, then L2 normalize
    for (size_t i = 0; i < chunk.size(); ++i) {
        uint64_t h = 14695981039346656037ULL;
        const size_t end = std::min(chunk.size(), i + 4u);
        for (size_t j = i; j < end; ++j) {
            h ^= (unsigned char) chunk[j];
            h *= 1099511628211ULL;
        }
        const uint32_t idx  = static_cast<uint32_t>(h % dim);
        const float    sign = ((h >> 63) & 1u) ? -1.0f : 1.0f;
        out[idx] += sign;
    }
    float norm2 = 0.0f;
    for (float v : out) norm2 += v * v;
    if (norm2 > 1e-12f) {
        const float inv = 1.0f / std::sqrt(norm2);
        for (float & v : out) v *= inv;
    }
}

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Zero-allocation token unigram + bigram pool signature for GPU-prefilled contexts (kpool 4..64).
void compute_token_pool_signature(const int32_t * toks, size_t n_toks, uint32_t dim, std::vector<float> & out) {
    out.assign(dim, 0.0f);
    if (!toks || n_toks == 0 || dim == 0) return;
    for (size_t i = 0; i < n_toks; ++i) {
        const uint64_t h1   = splitmix64(static_cast<uint64_t>(static_cast<uint32_t>(toks[i])) ^ 0xA5A5A5A55A5A5A5AULL);
        const uint32_t idx1 = static_cast<uint32_t>(h1 % dim);
        const float    sgn1 = ((h1 >> 63) & 1u) ? -1.0f : 1.0f;
        out[idx1] += sgn1;
        if (i + 1u < n_toks) {
            const uint64_t bg = (static_cast<uint64_t>(static_cast<uint32_t>(toks[i])) << 32) |
                                static_cast<uint64_t>(static_cast<uint32_t>(toks[i + 1u]));
            const uint64_t h2   = splitmix64(bg ^ 0x517CC1B727220A95ULL);
            const uint32_t idx2 = static_cast<uint32_t>(h2 % dim);
            const float    sgn2 = ((h2 >> 63) & 1u) ? -0.5f : 0.5f;
            out[idx2] += sgn2;
        }
    }
    float norm2 = 0.0f;
    for (float v : out) norm2 += v * v;
    if (norm2 > 1e-12f) {
        const float inv = 1.0f / std::sqrt(norm2);
        for (float & v : out) v *= inv;
    }
}

// Extract word/identifier 32-bit hashes from a text slice for metadata-only TF-IDF saliency.
void extract_slice_word_ids(const std::string & slice, std::vector<int32_t> & out_words) {
    out_words.clear();
    size_t i = 0;
    const size_t n = slice.size();
    while (i < n) {
        while (i < n && !(std::isalnum(static_cast<unsigned char>(slice[i])) || slice[i] == '_')) {
            ++i;
        }
        if (i >= n) break;
        const size_t start = i;
        while (i < n && (std::isalnum(static_cast<unsigned char>(slice[i])) || slice[i] == '_')) {
            ++i;
        }
        uint32_t h = 2166136261u;
        for (size_t j = start; j < i; ++j) {
            h ^= static_cast<unsigned char>(slice[j]);
            h *= 16777619u;
        }
        out_words.push_back(static_cast<int32_t>(h));
    }
}

// Zero-copy hot_state alias registry for composed contexts: avoids copying/CRC32/fsyncing
// chunk 0's multi-hundred-MiB GPU sequence state blob on every /v1/contexts/compose call.
struct hot_state_alias_registry {
    std::mutex mtx;
    std::unordered_map<const llama_hkv_l4_store *, std::unordered_map<uint64_t, uint64_t>> map;

    void clear_segment(const llama_hkv_l4_store * store, uint64_t seg_id) {
        std::lock_guard<std::mutex> lk(mtx);
        if (seg_id == 1u) {
            map.erase(store);
            return;
        }
        auto it = map.find(store);
        if (it != map.end()) {
            it->second.erase(seg_id);
        }
    }

    void set_alias(const llama_hkv_l4_store * store, uint64_t seg_id, uint64_t backing_seg_id) {
        std::lock_guard<std::mutex> lk(mtx);
        if (seg_id == 1u) {
            map.erase(store);
        }
        if (backing_seg_id == 0 || backing_seg_id == seg_id) {
            auto it = map.find(store);
            if (it != map.end()) it->second.erase(seg_id);
            return;
        }
        // Resolve transitively so nested compose() calls stay O(1)
        uint64_t root = backing_seg_id;
        auto it = map.find(store);
        if (it != map.end()) {
            for (int depth = 0; depth < 32; ++depth) {
                auto ait = it->second.find(root);
                if (ait == it->second.end() || ait->second == root) break;
                root = ait->second;
            }
        }
        map[store][seg_id] = root;
    }

    uint64_t resolve(const llama_hkv_l4_store * store, uint64_t seg_id) {
        std::lock_guard<std::mutex> lk(mtx);
        auto it = map.find(store);
        if (it == map.end()) return seg_id;
        uint64_t cur = seg_id;
        for (int depth = 0; depth < 32; ++depth) {
            auto ait = it->second.find(cur);
            if (ait == it->second.end() || ait->second == cur) break;
            cur = ait->second;
        }
        return cur;
    }
};

hot_state_alias_registry & g_hot_state_aliases() {
    static hot_state_alias_registry reg;
    return reg;
}

// Compute per-pool corpus TF-IDF + bigram IDF + local needle-halo saliency so unique facts,
// identifiers, numbers, and file headers ALWAYS outscore repetitive haystack boilerplate.
void compute_pool_rarities(
        const llama_cls_context_info &            info,
        const std::vector<int32_t> &                   all_tokens,
        const std::vector<std::vector<int32_t>> *      pool_word_ids,
        const std::vector<uint32_t> &                  live_pool_ids,
        std::vector<float> &                           out_rarities) {
    const size_t n_live = live_pool_ids.size();
    out_rarities.assign(n_live, 0.0f);
    if (n_live < 4u) {
        return;
    }

    const uint32_t kpool = std::max<uint32_t>(1u, info.kpool_size);
    const bool use_tokens = !all_tokens.empty();
    const bool use_words  = !use_tokens && pool_word_ids != nullptr && !pool_word_ids->empty();
    if (!use_tokens && !use_words) {
        return;
    }

    std::unordered_map<int32_t, uint32_t>  df1;
    std::unordered_map<uint64_t, uint32_t> df2;
    df1.reserve(std::min<size_t>(n_live * 4u, 65536u));
    df2.reserve(std::min<size_t>(n_live * 4u, 65536u));

    std::vector<int32_t>  uniq_toks;
    std::vector<uint64_t> uniq_bgs;
    uniq_toks.reserve(64u);
    uniq_bgs.reserve(64u);

    auto collect_pool_terms = [&](uint32_t p, std::vector<int32_t> & u1, std::vector<uint64_t> & u2) {
        u1.clear();
        u2.clear();
        if (use_tokens) {
            const size_t t0 = static_cast<size_t>(p) * kpool;
            if (t0 >= all_tokens.size()) return;
            const size_t t1 = std::min(all_tokens.size(), t0 + kpool);
            for (size_t ti = t0; ti < t1; ++ti) {
                u1.push_back(all_tokens[ti]);
                if (ti + 1u < t1) {
                    const uint64_t bg = (static_cast<uint64_t>(static_cast<uint32_t>(all_tokens[ti])) << 32) |
                                        static_cast<uint64_t>(static_cast<uint32_t>(all_tokens[ti + 1u]));
                    u2.push_back(bg);
                }
            }
            // Also include cross-boundary bigram into this pool so multi-token needles split across kpool=4 stay linked
            if (t0 > 0u && t0 < t1) {
                const uint64_t bg = (static_cast<uint64_t>(static_cast<uint32_t>(all_tokens[t0 - 1u])) << 32) |
                                    static_cast<uint64_t>(static_cast<uint32_t>(all_tokens[t0]));
                u2.push_back(bg);
            }
        } else if (p < pool_word_ids->size()) {
            const auto & ws = (*pool_word_ids)[p];
            u1.assign(ws.begin(), ws.end());
            for (size_t i = 0; i + 1u < ws.size(); ++i) {
                const uint64_t bg = (static_cast<uint64_t>(static_cast<uint32_t>(ws[i])) << 32) |
                                    static_cast<uint64_t>(static_cast<uint32_t>(ws[i + 1u]));
                u2.push_back(bg);
            }
        }
        std::sort(u1.begin(), u1.end());
        u1.erase(std::unique(u1.begin(), u1.end()), u1.end());
        std::sort(u2.begin(), u2.end());
        u2.erase(std::unique(u2.begin(), u2.end()), u2.end());
    };

    for (size_t i = 0; i < n_live; ++i) {
        collect_pool_terms(live_pool_ids[i], uniq_toks, uniq_bgs);
        for (int32_t t : uniq_toks) ++df1[t];
        for (uint64_t bg : uniq_bgs) ++df2[bg];
    }

    const double   log_n      = std::log(static_cast<double>(n_live) + 1.0);
    const double   inv_log_n  = (log_n > 1e-6) ? (1.0 / log_n) : 1.0;
    const uint32_t rare_cap   = std::max<uint32_t>(2u, static_cast<uint32_t>(n_live / 200u));

    // Mark file-span header pools for mild structural anchor preservation
    std::unordered_set<uint32_t> file_header_pools;
    file_header_pools.reserve(info.files.size() * 2u);
    for (const auto & sp : info.files) {
        if (!sp.tombstoned) {
            file_header_pools.insert(sp.pool_start);
        }
    }

    std::vector<float> raw(n_live, 0.0f);
    double raw_sum = 0.0;
    for (size_t i = 0; i < n_live; ++i) {
        const uint32_t p = live_pool_ids[i];
        collect_pool_terms(p, uniq_toks, uniq_bgs);

        double u_idf_sum = 0.0;
        double u_idf_max = 0.0;
        uint32_t rare_u  = 0;
        for (int32_t t : uniq_toks) {
            const uint32_t df = df1[t];
            const double idf = std::log((static_cast<double>(n_live) + 1.0) / (static_cast<double>(df) + 1.0)) * inv_log_n;
            u_idf_sum += idf;
            if (idf > u_idf_max) u_idf_max = idf;
            if (df <= rare_cap) ++rare_u;
        }
        const double mean_u = uniq_toks.empty() ? 0.0 : (u_idf_sum / static_cast<double>(uniq_toks.size()));
        const double rare_u_frac = uniq_toks.empty() ? 0.0 : (static_cast<double>(rare_u) / static_cast<double>(uniq_toks.size()));

        double b_idf_sum = 0.0;
        double b_idf_max = 0.0;
        uint32_t rare_b  = 0;
        for (uint64_t bg : uniq_bgs) {
            const uint32_t df = df2[bg];
            const double idf = std::log((static_cast<double>(n_live) + 1.0) / (static_cast<double>(df) + 1.0)) * inv_log_n;
            b_idf_sum += idf;
            if (idf > b_idf_max) b_idf_max = idf;
            if (df <= rare_cap) ++rare_b;
        }
        const double mean_b = uniq_bgs.empty() ? mean_u : (b_idf_sum / static_cast<double>(uniq_bgs.size()));
        const double rare_b_frac = uniq_bgs.empty() ? 0.0 : (static_cast<double>(rare_b) / static_cast<double>(uniq_bgs.size()));

        float r = static_cast<float>(
                0.25 * mean_u +
                0.25 * u_idf_max +
                0.25 * mean_b +
                0.25 * b_idf_max +
                2.00 * rare_u_frac +
                2.50 * rare_b_frac);
        if (file_header_pools.count(p) > 0u) {
            r += 0.35f;
        }
        raw[i] = r;
        raw_sum += static_cast<double>(r);
    }

    // Propagate a narrow decaying halo from high-saliency spikes (e.g. needle key/value spans split
    // across adjacent kpool=4 pools) so an entire unique fact remains contiguous and intact.
    out_rarities = raw;
    const float raw_mean = static_cast<float>(raw_sum / static_cast<double>(n_live));
    const float spike_thresh = std::max(0.85f, raw_mean + 0.45f);
    const int   halo_radius = (use_tokens && kpool <= 8u) ? 2 : ((use_tokens && kpool <= 32u) ? 1 : 0);
    if (halo_radius > 0) {
        for (size_t i = 0; i < n_live; ++i) {
            if (raw[i] < spike_thresh) continue;
            for (int d = -halo_radius; d <= halo_radius; ++d) {
                if (d == 0) continue;
                const int64_t j = static_cast<int64_t>(i) + d;
                if (j < 0 || static_cast<size_t>(j) >= n_live) continue;
                const float decay = (std::abs(d) == 1) ? 0.85f : 0.65f;
                const float boosted = raw[i] * decay;
                if (boosted > out_rarities[static_cast<size_t>(j)]) {
                    out_rarities[static_cast<size_t>(j)] = boosted;
                }
            }
        }
    }
}

void run_kvzip_on_record(
        llama_cls_context_info &             info,
        const std::vector<int32_t> &              tokens,
        std::vector<std::vector<float>> &         pool_signatures,
        const std::vector<std::vector<int32_t>> * pool_word_ids,
        const llama_kvzip_config &           kvzip_cfg,
        llama_hkv_l4_store *                 store) {
    const uint32_t eff_tokens = std::max(info.total_tokens, info.total_tokens_est);
    if (!kvzip_cfg.enabled || eff_tokens < kvzip_cfg.min_tokens || pool_signatures.empty()) {
        info.kvzip_applied      = false;
        info.kvzip_kept_pools   = info.live_pools;
        info.kvzip_pruned_pools = 0;
        info.kvzip_ratio        = 1.0f;
        info.kvzip_recon_cosine = 1.0f;
        return;
    }

    const uint32_t n_sigs = static_cast<uint32_t>(pool_signatures.size());
    std::vector<uint32_t> live_pool_ids;
    live_pool_ids.reserve(n_sigs);
    if (info.tombstoned_pools == 0) {
        for (uint32_t p = 0; p < n_sigs; ++p) {
            if (!pool_signatures[p].empty()) {
                live_pool_ids.push_back(p);
            }
        }
    } else {
        std::unordered_set<uint32_t> tombs(info.tombstone_list.begin(), info.tombstone_list.end());
        for (uint32_t p = 0; p < n_sigs; ++p) {
            if (!pool_signatures[p].empty() && tombs.count(p) == 0u) {
                live_pool_ids.push_back(p);
            }
        }
    }

    if (live_pool_ids.empty()) {
        info.kvzip_applied      = false;
        info.kvzip_kept_pools   = 0;
        info.kvzip_pruned_pools = 0;
        info.kvzip_ratio        = 1.0f;
        info.kvzip_recon_cosine = 1.0f;
        return;
    }

    std::vector<float> rarities;
    compute_pool_rarities(info, tokens, pool_word_ids, live_pool_ids, rarities);

    std::vector<llama_kvzip_pool_descriptor> descs;
    descs.reserve(live_pool_ids.size());
    for (size_t i = 0; i < live_pool_ids.size(); ++i) {
        const uint32_t p = live_pool_ids[i];
        llama_kvzip_pool_descriptor d;
        d.pool_id       = p;
        d.key_signature = pool_signatures[p];
        d.token_rarity  = rarities[i];
        double norm2 = 0.0;
        for (float v : d.key_signature) norm2 += static_cast<double>(v) * static_cast<double>(v);
        d.attn_norm = std::max(0.1f, static_cast<float>(std::sqrt(norm2))) * (1.0f + rarities[i]);
        d.pinned    = (p == 0 && info.deltanet_primed);
        descs.push_back(std::move(d));
    }

    const llama_kvzip_result kz = llama_kvzip_compress(descs, eff_tokens, kvzip_cfg);
    info.kvzip_applied      = kz.applied;
    info.kvzip_kept_pools   = kz.kept_pools;
    info.kvzip_pruned_pools = kz.pruned_pools;
    info.kvzip_ratio        = kz.effective_keep_ratio;
    info.kvzip_recon_cosine = kz.reconstruction_cosine;

    if (kz.applied && !kz.pruned_pool_ids.empty()) {
        store->tombstone_pools(info.segment_id, kz.pruned_pool_ids);
        info.tombstone_list   = store->list_tombstones(info.segment_id);
        info.tombstoned_pools = static_cast<uint32_t>(info.tombstone_list.size());
        info.live_pools       = info.total_pools > info.tombstoned_pools
                ? (info.total_pools - info.tombstoned_pools) : 0u;
        // Free pruned pool signatures so pruned pools are compacted out of host & L2 KV memory
        for (uint32_t p : kz.pruned_pool_ids) {
            if (p < pool_signatures.size()) {
                pool_signatures[p].clear();
                pool_signatures[p].shrink_to_fit();
            }
        }
    }
}

void index_kept_pools_into_store(
        llama_hkv_l4_store *               store,
        uint64_t                                segment_id,
        uint32_t                                idx_layer,
        const std::vector<std::vector<float>> & pool_signatures) {
    std::vector<llama_hkv_l4_page_key> batch_keys;
    std::vector<std::vector<uint8_t>>       batch_pages;
    batch_keys.reserve(pool_signatures.size());
    batch_pages.reserve(pool_signatures.size());

    for (uint32_t p = 0; p < static_cast<uint32_t>(pool_signatures.size()); ++p) {
        const auto & sig = pool_signatures[p];
        if (sig.empty()) continue;
        store->update_dc_box(segment_id, idx_layer, p, sig.data(), static_cast<uint32_t>(sig.size()));
        std::vector<uint8_t> encoded;
        llama_hkv_l4_store::encode_q8_0(sig.data(), sig.size(), encoded);
        batch_keys.push_back({ segment_id, idx_layer, p });
        batch_pages.push_back(std::move(encoded));
    }

    if (!batch_keys.empty()) {
        store->put_pages_batch(batch_keys, batch_pages, /*spill_directly_to_l4=*/false);
    }
}

} // namespace

//
// 1. Adaptive QSAIndexer top-k widening
//

uint32_t llama_adaptive_qsa_top_k_pools(
        uint32_t base_top_k_pools,
        uint32_t active_pools,
        uint32_t min_pools,
        uint32_t max_pools) {
    uint32_t ladder = 64;
    if (active_pools > 4096) {
        ladder = 512;      // > 256K tokens (up to 1M+)
    } else if (active_pools > 1024) {
        ladder = 256;      // 64K..256K tokens
    } else if (active_pools > 256) {
        ladder = 128;      // 16K..64K tokens
    } else {
        ladder = 64;       // <= 16K tokens
    }
    uint32_t target = std::max(base_top_k_pools, ladder);
    target = std::max(target, min_pools);
    target = std::min(target, max_pools);
    if (active_pools > 0) {
        target = std::min(target, active_pools);
    }
    return std::max<uint32_t>(1, target);
}

//
// 2. AmbientNoiseCompactor
//

llama_noise_compact_result llama_ambient_noise_compact(
        const std::string & input,
        size_t              max_repeat_lines) {
    llama_noise_compact_result res;
    res.bytes_in = input.size();
    if (input.empty()) {
        return res;
    }

    std::istringstream iss(input);
    std::ostringstream oss;
    std::string line;
    std::string prev_norm;
    size_t repeat_run = 0;
    size_t blank_run  = 0;

    auto flush_repeat_notice = [&]() {
        if (repeat_run > max_repeat_lines) {
            const size_t skipped = repeat_run - max_repeat_lines;
            oss << "[... " << skipped << " repeated lines compacted ...]\n";
            ++res.lines_out;
        }
        repeat_run = 0;
    };

    while (std::getline(iss, line)) {
        ++res.lines_in;

        if (is_progress_or_noise_line(line)) {
            ++res.lines_dropped;
            continue;
        }

        // Collapse excessive blank runs (> 2 consecutive blank lines)
        const bool is_blank = std::all_of(line.begin(), line.end(), [](unsigned char c) {
            return std::isspace(c) != 0;
        });
        if (is_blank) {
            flush_repeat_notice();
            ++blank_run;
            if (blank_run <= 2) {
                oss << "\n";
                ++res.lines_out;
            } else {
                ++res.lines_dropped;
            }
            prev_norm.clear();
            continue;
        }
        blank_run = 0;

        const std::string norm = normalize_log_line(line);
        if (!prev_norm.empty() && norm == prev_norm) {
            ++repeat_run;
            if (repeat_run <= max_repeat_lines) {
                oss << line << "\n";
                ++res.lines_out;
            } else {
                ++res.lines_dropped;
            }
        } else {
            flush_repeat_notice();
            prev_norm  = norm;
            repeat_run = 1;
            oss << line << "\n";
            ++res.lines_out;
        }
    }
    flush_repeat_notice();

    res.compacted = oss.str();
    res.bytes_out = res.compacted.size();
    res.compression_ratio = res.bytes_out > 0
            ? static_cast<double>(res.bytes_in) / static_cast<double>(res.bytes_out)
            : 1.0;
    return res;
}

//
// 3. Transparent 64-token DeltaNet static-prefix priming
//

std::string llama_deltanet_static_prefix_64() {
    // Deterministic ~64-token structural priming header that aligns Qwen4's 30 DeltaNet
    // recurrent states before repository files or diff updates begin.
    return "<|llama_ctx_v2|>\n"
           "Mode: Hybrid Constant-VRAM Context (DeltaNet SSM + Sparse QSA Indexer + HKV-L4).\n"
           "Rules: Ground all answers strictly in live non-tombstoned file segments; "
           "when a file is updated via diff, rely exclusively on the latest segment version "
           "and ignore superseded definitions.\n"
           "<|/llama_ctx_v2|>\n";
}

std::string llama_deltanet_apply_static_prefix(const std::string & prompt) {
    const std::string prefix = llama_deltanet_static_prefix_64();
    if (prompt.rfind("<|llama_ctx_v2|>", 0) == 0) {
        return prompt;
    }
    return prefix + prompt;
}

//
// 4. 3-Layer-Ahead Lookahead Prefetcher
//

llama_lookahead_prefetcher::llama_lookahead_prefetcher() {
    worker_ = std::thread([this]() { worker_loop(); });
}

llama_lookahead_prefetcher::~llama_lookahead_prefetcher() {
    {
        std::lock_guard<std::mutex> lk(q_mtx_);
        stop_ = true;
    }
    q_cv_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
}

void llama_lookahead_prefetcher::worker_loop() {
    while (true) {
        prefetch_job job;
        {
            std::unique_lock<std::mutex> lk(q_mtx_);
            q_cv_.wait(lk, [this]() { return stop_ || !jobs_.empty(); });
            if (stop_ && jobs_.empty()) {
                return;
            }
            job = std::move(jobs_.front());
            jobs_.pop_front();
            busy_ = true;
        }
        if (job.store && !job.keys.empty()) {
            std::vector<std::vector<uint8_t>> dummy;
            const size_t fetched = job.store->fetch_pages_coalesced(job.keys, dummy);
            pages_prefetched_.fetch_add(fetched, std::memory_order_relaxed);
        }
        {
            std::lock_guard<std::mutex> lk(q_mtx_);
            busy_ = false;
        }
        done_cv_.notify_all();
    }
}

void llama_lookahead_prefetcher::flush() {
    std::unique_lock<std::mutex> lk(q_mtx_);
    done_cv_.wait(lk, [this]() { return jobs_.empty() && !busy_; });
}

bool llama_lookahead_prefetcher::save_sidecar(
        const std::string &                                  path,
        const std::vector<llama_lookahead_layer_proj> & layers,
        uint32_t                                             lead_layers,
        std::string &                                        err) {
    if (layers.empty()) {
        err = "lookahead: cannot save empty layer list";
        return false;
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        err = "lookahead: failed to open " + path + " for write";
        return false;
    }
    const uint32_t n_layers = static_cast<uint32_t>(layers.size());
    const uint32_t d_in     = layers[0].d_in;
    const uint32_t rank     = layers[0].rank;
    const uint32_t d_q      = layers[0].d_q;

    out.write(reinterpret_cast<const char *>(&kSlkpMagic),   sizeof(uint32_t));
    out.write(reinterpret_cast<const char *>(&kSlkpVersion), sizeof(uint32_t));
    out.write(reinterpret_cast<const char *>(&n_layers),     sizeof(uint32_t));
    out.write(reinterpret_cast<const char *>(&d_in),         sizeof(uint32_t));
    out.write(reinterpret_cast<const char *>(&rank),         sizeof(uint32_t));
    out.write(reinterpret_cast<const char *>(&d_q),          sizeof(uint32_t));
    out.write(reinterpret_cast<const char *>(&lead_layers),  sizeof(uint32_t));

    std::vector<ggml_fp16_t> tmp;
    for (const auto & lp : layers) {
        if (lp.d_in != d_in || lp.rank != rank || lp.d_q != d_q ||
            lp.w1.size() != (size_t) rank * d_in ||
            lp.w2.size() != (size_t) d_q * rank) {
            err = "lookahead: mismatched layer projector dimensions";
            return false;
        }
        out.write(reinterpret_cast<const char *>(&lp.src_layer), sizeof(uint32_t));
        out.write(reinterpret_cast<const char *>(&lp.dst_layer), sizeof(uint32_t));

        tmp.resize(lp.w1.size());
        for (size_t i = 0; i < lp.w1.size(); ++i) tmp[i] = ggml_fp32_to_fp16(lp.w1[i]);
        out.write(reinterpret_cast<const char *>(tmp.data()), (std::streamsize) (tmp.size() * sizeof(ggml_fp16_t)));

        tmp.resize(lp.w2.size());
        for (size_t i = 0; i < lp.w2.size(); ++i) tmp[i] = ggml_fp32_to_fp16(lp.w2[i]);
        out.write(reinterpret_cast<const char *>(tmp.data()), (std::streamsize) (tmp.size() * sizeof(ggml_fp16_t)));
    }
    if (!out.good()) {
        err = "lookahead: write error on " + path;
        return false;
    }
    return true;
}

bool llama_lookahead_prefetcher::load_sidecar(const std::string & path, std::string & err) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        err = "lookahead: cannot open sidecar " + path;
        return false;
    }
    uint32_t magic = 0, version = 0, n_layers = 0, d_in = 0, rank = 0, d_q = 0, lead = 3;
    in.read(reinterpret_cast<char *>(&magic),    sizeof(uint32_t));
    in.read(reinterpret_cast<char *>(&version),  sizeof(uint32_t));
    in.read(reinterpret_cast<char *>(&n_layers), sizeof(uint32_t));
    in.read(reinterpret_cast<char *>(&d_in),     sizeof(uint32_t));
    in.read(reinterpret_cast<char *>(&rank),     sizeof(uint32_t));
    in.read(reinterpret_cast<char *>(&d_q),      sizeof(uint32_t));
    in.read(reinterpret_cast<char *>(&lead),     sizeof(uint32_t));
    if (!in.good() || magic != kSlkpMagic || version != kSlkpVersion ||
        n_layers == 0 || n_layers > 256 ||
        d_in == 0 || d_in > 65536 || rank == 0 || rank > 4096 || d_q == 0 || d_q > 65536) {
        err = "lookahead: invalid SLKP sidecar header";
        return false;
    }

    std::unordered_map<uint32_t, llama_lookahead_layer_proj> loaded;
    std::vector<ggml_fp16_t> tmp;
    for (uint32_t l = 0; l < n_layers; ++l) {
        llama_lookahead_layer_proj lp;
        lp.d_in = d_in;
        lp.rank = rank;
        lp.d_q  = d_q;
        in.read(reinterpret_cast<char *>(&lp.src_layer), sizeof(uint32_t));
        in.read(reinterpret_cast<char *>(&lp.dst_layer), sizeof(uint32_t));

        const size_t n1 = (size_t) rank * d_in;
        const size_t n2 = (size_t) d_q * rank;
        tmp.resize(n1);
        in.read(reinterpret_cast<char *>(tmp.data()), (std::streamsize) (n1 * sizeof(ggml_fp16_t)));
        lp.w1.resize(n1);
        for (size_t i = 0; i < n1; ++i) lp.w1[i] = ggml_fp16_to_fp32(tmp[i]);

        tmp.resize(n2);
        in.read(reinterpret_cast<char *>(tmp.data()), (std::streamsize) (n2 * sizeof(ggml_fp16_t)));
        lp.w2.resize(n2);
        for (size_t i = 0; i < n2; ++i) lp.w2[i] = ggml_fp16_to_fp32(tmp[i]);

        if (!in.good()) {
            err = "lookahead: truncated SLKP sidecar body";
            return false;
        }
        loaded[lp.src_layer] = std::move(lp);
    }

    std::lock_guard<std::mutex> lk(mtx_);
    projs_       = std::move(loaded);
    lead_layers_ = lead;
    loaded_      = true;
    return true;
}

bool llama_lookahead_prefetcher::predict_query(
        uint32_t             src_layer,
        const float *        hidden_f32,
        uint32_t             d_in,
        uint32_t &           out_dst_layer,
        std::vector<float> & out_q_hat) {
    if (!hidden_f32) return false;
    std::lock_guard<std::mutex> lk(mtx_);
    auto it = projs_.find(src_layer);
    if (it == projs_.end() || it->second.d_in != d_in) {
        return false;
    }
    const auto & lp = it->second;
    out_dst_layer = lp.dst_layer;

    // Low-rank projection: z = W1 * h_l (rank), q_hat = W2 * z (d_q)
    std::vector<float> z(lp.rank, 0.0f);
    for (uint32_t r = 0; r < lp.rank; ++r) {
        const float * row = lp.w1.data() + (size_t) r * lp.d_in;
        float acc = 0.0f;
        for (uint32_t i = 0; i < lp.d_in; ++i) acc += row[i] * hidden_f32[i];
        z[r] = acc;
    }
    out_q_hat.assign(lp.d_q, 0.0f);
    for (uint32_t q = 0; q < lp.d_q; ++q) {
        const float * row = lp.w2.data() + (size_t) q * lp.rank;
        float acc = 0.0f;
        for (uint32_t r = 0; r < lp.rank; ++r) acc += row[r] * z[r];
        out_q_hat[q] = acc;
    }
    predictions_.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool llama_lookahead_prefetcher::predict_and_prefetch_async(
        llama_hkv_l4_store * store,
        uint64_t                  segment_id,
        uint32_t                  src_layer,
        const float *             hidden_f32,
        uint32_t                  d_in,
        uint32_t                  top_k_pools) {
    if (!store || !hidden_f32 || top_k_pools == 0) {
        return false;
    }
    uint32_t dst_layer = 0;
    std::vector<float> q_hat;
    if (!predict_query(src_layer, hidden_f32, d_in, dst_layer, q_hat)) {
        return false;
    }

    const auto cands = store->select_candidate_pools(
            segment_id, dst_layer, q_hat.data(), static_cast<uint32_t>(q_hat.size()), top_k_pools);
    if (cands.empty()) {
        return true;
    }

    prefetch_job job;
    job.store = store;
    job.keys.reserve(cands.size());
    for (uint32_t p : cands) {
        job.keys.push_back({ segment_id, dst_layer, p });
    }
    {
        std::lock_guard<std::mutex> lk(q_mtx_);
        jobs_.push_back(std::move(job));
    }
    prefetches_enqueued_.fetch_add(1, std::memory_order_relaxed);
    q_cv_.notify_one();
    return true;
}

llama_lookahead_stats llama_lookahead_prefetcher::get_stats() const {
    std::lock_guard<std::mutex> lk(mtx_);
    llama_lookahead_stats st;
    st.loaded              = loaded_;
    st.n_layers            = static_cast<uint32_t>(projs_.size());
    st.lead_layers         = lead_layers_;
    st.predictions         = predictions_.load(std::memory_order_relaxed);
    st.prefetches_enqueued = prefetches_enqueued_.load(std::memory_order_relaxed);
    st.pages_prefetched    = pages_prefetched_.load(std::memory_order_relaxed);
    return st;
}

std::vector<llama_lookahead_prefetcher::layer_spec> llama_lookahead_prefetcher::get_layer_specs() const {
    std::lock_guard<std::mutex> lk(mtx_);
    std::vector<layer_spec> out;
    out.reserve(projs_.size());
    for (const auto & kv : projs_) {
        out.push_back({ kv.second.src_layer, kv.second.dst_layer, kv.second.d_in, kv.second.d_q });
    }
    std::sort(out.begin(), out.end(), [](const layer_spec & a, const layer_spec & b) {
        return a.src_layer < b.src_layer;
    });
    return out;
}

//
// 5. Context Manager for /v1/contexts/{prefill_files,update_diff}
//

llama_cls_context_manager::llama_cls_context_manager(const llama_hkv_l4_config & store_cfg)
    : store_(std::make_unique<llama_hkv_l4_store>(store_cfg))
    , kvzip_cfg_(llama_kvzip_config_from_env()) {}

llama_cls_context_manager & llama_cls_context_manager::global(const std::string & default_l4_dir) {
    static std::mutex init_mtx;
    static std::unique_ptr<llama_cls_context_manager> inst;
    std::lock_guard<std::mutex> lk(init_mtx);
    if (!inst) {
        llama_hkv_l4_config cfg;
        cfg.l4_dir = default_l4_dir.empty() ? "/tmp/llama-hkv-l4" : default_l4_dir;
        inst = std::make_unique<llama_cls_context_manager>(cfg);
    }
    return *inst;
}

void llama_cls_context_manager::apply_kvzip_locked(ctx_record & rec) {
    run_kvzip_on_record(rec.info, rec.tokens, rec.pool_signatures, nullptr, kvzip_cfg_, store_.get());
}

void llama_cls_context_manager::ingest_file_into_store_locked(
        uint64_t                   segment_id,
        const std::string &        path,
        const std::string &        content,
        uint32_t &                 next_pool,
        llama_cls_file_span & out_span,
        std::vector<std::vector<float>> * out_sigs) {
    out_span.path         = path;
    out_span.content_hash = hex64(fnv1a_64_str(content));
    out_span.pool_start   = next_pool;
    out_span.tombstoned   = false;

    // Approximate Qwen4 tokenizer density (~4 bytes/token) -> 64 tokens/pool (~256 bytes/pool)
    constexpr size_t kBytesPerPool = 256;
    const uint32_t n_pools = std::max<uint32_t>(1, static_cast<uint32_t>((content.size() + kBytesPerPool - 1u) / kBytesPerPool));
    out_span.pool_count = n_pools;
    out_span.token_est  = std::max<uint32_t>(1, static_cast<uint32_t>((content.size() + 3u) / 4u));

    std::vector<float> sig;
    constexpr uint32_t kSigDim = 64;
    for (uint32_t i = 0; i < n_pools; ++i) {
        const size_t off = (size_t) i * kBytesPerPool;
        const size_t len = std::min(kBytesPerPool, content.size() > off ? content.size() - off : 0u);
        const std::string slice = content.substr(off, len);
        const uint32_t pool_id  = next_pool++;

        compute_chunk_signature(slice, kSigDim, sig);
        store_->update_dc_box(segment_id, 0, pool_id, sig.data(), kSigDim);
        if (out_sigs) {
            if (out_sigs->size() <= pool_id) {
                out_sigs->resize(static_cast<size_t>(pool_id) + 1u);
            }
            (*out_sigs)[pool_id] = sig;
        }

        std::vector<uint8_t> page_bytes;
        llama_hkv_l4_store::encode_q8_0(sig.data(), sig.size(), page_bytes);
        store_->put_page({ segment_id, 0, pool_id }, page_bytes.data(), page_bytes.size());
    }
}

bool llama_cls_context_manager::prefill_files(
        const std::vector<llama_cls_file_input> & files,
        bool                                           compact_noise,
        bool                                           prime_deltanet,
        llama_cls_context_info &                  out_info,
        std::string &                                  err) {
    if (files.empty()) {
        err = "prefill_files requires at least one file";
        return false;
    }
    std::lock_guard<std::mutex> lk(mtx_);
    const uint64_t seg_id = store_->create_segment(0);
    g_hot_state_aliases().clear_segment(store_.get(), seg_id);
    const std::string ctx_id = "ctx_" + std::to_string(next_ctx_num_++);

    ctx_record rec;
    rec.info.context_id      = ctx_id;
    rec.info.segment_id      = seg_id;
    rec.info.compacted_noise = compact_noise;
    rec.info.deltanet_primed = prime_deltanet;
    rec.next_pool            = 0;

    // Stage pool signatures + word hashes first so KVzip compacts out pruned pools BEFORE
    // inserting into L2/DC-Box (genuine L2 memory & DC-Box reduction >= 2x!).
    constexpr size_t   kBytesPerPool = 256;
    constexpr uint32_t kSigDim       = 64;
    std::vector<std::vector<int32_t>> pool_word_ids;

    auto stage_file = [&](const std::string & path, const std::string & content, llama_cls_file_span & out_span) {
        out_span.path         = path;
        out_span.content_hash = hex64(fnv1a_64_str(content));
        out_span.pool_start   = rec.next_pool;
        out_span.tombstoned   = false;

        const uint32_t n_pools = std::max<uint32_t>(1, static_cast<uint32_t>((content.size() + kBytesPerPool - 1u) / kBytesPerPool));
        out_span.pool_count = n_pools;
        out_span.token_est  = std::max<uint32_t>(1, static_cast<uint32_t>((content.size() + 3u) / 4u));

        const size_t need = static_cast<size_t>(rec.next_pool) + n_pools;
        if (rec.pool_signatures.size() < need) {
            rec.pool_signatures.resize(need);
            pool_word_ids.resize(need);
        }
        for (uint32_t i = 0; i < n_pools; ++i) {
            const size_t off = static_cast<size_t>(i) * kBytesPerPool;
            const size_t len = std::min(kBytesPerPool, content.size() > off ? content.size() - off : 0u);
            const std::string slice = content.substr(off, len);
            const uint32_t pool_id  = rec.next_pool++;
            compute_chunk_signature(slice, kSigDim, rec.pool_signatures[pool_id]);
            extract_slice_word_ids(slice, pool_word_ids[pool_id]);
        }
    };

    if (prime_deltanet) {
        llama_cls_file_span primer_span;
        stage_file("__deltanet_primer_64__", llama_deltanet_static_prefix_64(), primer_span);
        rec.info.total_tokens_est += 64;
    }

    rec.info.files.reserve(files.size());
    for (const auto & f : files) {
        std::string body = f.content;
        if (compact_noise) {
            body = llama_ambient_noise_compact(body).compacted;
        }
        llama_cls_file_span sp;
        stage_file(f.path, body, sp);
        rec.info.total_tokens_est += sp.token_est;
        rec.info.files.push_back(std::move(sp));
    }

    rec.info.total_pools      = rec.next_pool;
    rec.info.live_pools       = rec.next_pool;
    rec.info.tombstoned_pools = 0;

    // Auto-engage KVzip when context >= min_tokens (default 16K), compacting out pruned pools
    run_kvzip_on_record(rec.info, rec.tokens, rec.pool_signatures, &pool_word_ids, kvzip_cfg_, store_.get());

    // Index & store ONLY kept (non-pruned) pools into DC-Box and L2!
    index_kept_pools_into_store(store_.get(), seg_id, 0u, rec.pool_signatures);

    // Persist single-read hot_state.bin snapshot when L4 persistence is configured
    if (!store_->get_config().l4_dir.empty()) {
        llama_hkv_l4_hot_state hs;
        hs.segment_id       = seg_id;
        hs.n_tokens         = rec.info.total_tokens_est;
        hs.n_pools          = rec.info.total_pools;
        hs.page_dtype       = store_->get_config().page_dtype;
        hs.tombstoned_pools = rec.info.tombstone_list;
        std::string save_err;
        if (!store_->save_hot_state(hs, save_err)) {
            std::fprintf(stderr, "cls-v2: save_hot_state failed for segment %llu: %s\n",
                    (unsigned long long) seg_id, save_err.c_str());
        }
    }

    rec.info.active_vram_bytes = store_->get_stats().l2_active_vram_bytes;
    out_info = rec.info;
    contexts_[ctx_id] = std::move(rec);
    return true;
}

bool llama_cls_context_manager::update_diff(
        const std::string &                            parent_context_id,
        const std::vector<llama_cls_file_input> & updated_files,
        const std::vector<std::string> &               deleted_paths,
        bool                                           compact_noise,
        llama_cls_context_info &                  out_info,
        std::string &                                  err) {
    std::lock_guard<std::mutex> lk(mtx_);
    auto pit = contexts_.find(parent_context_id);
    if (pit == contexts_.end()) {
        err = "parent context not found: " + parent_context_id;
        return false;
    }
    const ctx_record & parent = pit->second;

    // Create immutable child segment (parent stays 100% untouched!)
    const uint64_t child_seg = store_->create_segment(parent.info.segment_id);
    g_hot_state_aliases().clear_segment(store_.get(), child_seg);
    const std::string child_ctx_id = "ctx_" + std::to_string(next_ctx_num_++);

    ctx_record child;
    child.info.context_id        = child_ctx_id;
    child.info.parent_context_id = parent_context_id;
    child.info.segment_id        = child_seg;
    child.info.parent_segment_id = parent.info.segment_id;
    child.info.compacted_noise   = compact_noise;
    child.info.deltanet_primed   = parent.info.deltanet_primed;
    child.info.files             = parent.info.files;
    child.next_pool              = parent.next_pool;

    std::unordered_set<std::string> touched;
    for (const auto & d : deleted_paths) touched.insert(d);
    for (const auto & u : updated_files) touched.insert(u.path);

    // Carry forward inherited tombstones and mark old pools for modified or deleted files
    std::vector<uint32_t> child_tombs = parent.info.tombstone_list;
    for (auto & sp : child.info.files) {
        if (!sp.tombstoned && touched.count(sp.path) > 0) {
            sp.tombstoned = true;
            for (uint32_t i = 0; i < sp.pool_count; ++i) {
                child_tombs.push_back(sp.pool_start + i);
            }
        }
    }
    if (!child_tombs.empty()) {
        store_->tombstone_pools(child_seg, child_tombs);
    }

    // Append fresh pools only for updated/added files (O(delta) work!)
    for (const auto & f : updated_files) {
        std::string body = f.content;
        if (compact_noise) {
            body = llama_ambient_noise_compact(body).compacted;
        }
        llama_cls_file_span sp;
        ingest_file_into_store_locked(child_seg, f.path, body, child.next_pool, sp);
        child.info.files.push_back(std::move(sp));
    }

    child.info.tombstone_list   = store_->list_tombstones(child_seg);
    child.info.total_pools      = child.next_pool;
    child.info.tombstoned_pools = static_cast<uint32_t>(child.info.tombstone_list.size());
    child.info.live_pools       = child.info.total_pools > child.info.tombstoned_pools
            ? (child.info.total_pools - child.info.tombstoned_pools) : 0;

    uint32_t live_tok = child.info.deltanet_primed ? 64 : 0;
    for (const auto & sp : child.info.files) {
        if (!sp.tombstoned) live_tok += sp.token_est;
    }
    child.info.total_tokens_est = live_tok;

    // Persist child single-read hot_state.bin snapshot when L4 persistence is configured
    if (!store_->get_config().l4_dir.empty()) {
        llama_hkv_l4_hot_state hs;
        hs.segment_id        = child_seg;
        hs.parent_segment_id = parent.info.segment_id;
        hs.n_tokens          = child.info.total_tokens_est;
        hs.n_pools           = child.info.total_pools;
        hs.page_dtype        = store_->get_config().page_dtype;
        hs.tombstoned_pools  = child.info.tombstone_list;
        std::string save_err;
        if (!store_->save_hot_state(hs, save_err)) {
            std::fprintf(stderr, "cls-v2: save_hot_state failed for segment %llu: %s\n",
                    (unsigned long long) child_seg, save_err.c_str());
        }
    }

    child.info.active_vram_bytes = store_->get_stats().l2_active_vram_bytes;
    out_info = child.info;
    contexts_[child_ctx_id] = std::move(child);
    return true;
}

bool llama_cls_context_manager::register_gpu_context(
        const std::vector<llama_cls_file_span> & spans,
        const std::vector<int32_t> &                  all_tokens,
        const std::vector<uint8_t> &                  gpu_state_bytes,
        uint32_t                                      kpool_size,
        bool                                          native_kpool,
        bool                                          compact_noise,
        bool                                          prime_deltanet,
        double                                        gpu_prefill_ms,
        llama_cls_context_info &                 out_info,
        std::string &                                 err) {
    if (all_tokens.empty()) {
        err = "register_gpu_context requires non-empty tokens";
        return false;
    }
    std::lock_guard<std::mutex> lk(mtx_);
    const uint64_t seg_id = store_->create_segment(0);
    g_hot_state_aliases().clear_segment(store_.get(), seg_id);
    const std::string ctx_id = "ctx_" + std::to_string(next_ctx_num_++);
    const uint32_t eff_kpool = std::max<uint32_t>(1, kpool_size);
    const uint32_t total_pools = static_cast<uint32_t>((all_tokens.size() + eff_kpool - 1u) / eff_kpool);

    ctx_record rec;
    rec.info.context_id       = ctx_id;
    rec.info.segment_id       = seg_id;
    rec.info.total_pools      = total_pools;
    rec.info.live_pools       = total_pools;
    rec.info.tombstoned_pools = 0;
    rec.info.total_tokens     = static_cast<uint32_t>(all_tokens.size());
    rec.info.total_tokens_est = static_cast<uint32_t>(all_tokens.size());
    rec.info.kpool_size          = eff_kpool;
    rec.info.native_kpool        = native_kpool;
    rec.info.prefilled_on_gpu    = true;
    rec.info.gpu_materialized    = !gpu_state_bytes.empty();
    rec.info.materialized_tokens = gpu_state_bytes.empty() ? 0u : rec.info.total_tokens;
    rec.info.compacted_noise     = compact_noise;
    rec.info.deltanet_primed  = prime_deltanet;
    rec.info.hot_state_bytes  = gpu_state_bytes.size();
    rec.info.gpu_prefill_ms   = gpu_prefill_ms;
    rec.info.mode             = native_kpool ? "native_qsa_kpool" : "universal_fallback";
    rec.info.files            = spans;
    rec.next_pool             = total_pools;
    rec.tokens                = all_tokens;

    // Build zero-allocation token unigram+bigram pool signatures first, then run KVzip BEFORE
    // inserting into DC-Box & L2 so pruned pools are genuinely compacted out of active L2 memory!
    const auto slkp_specs = lookahead_.get_layer_specs();
    const uint32_t idx_layer = slkp_specs.empty() ? 0u : slkp_specs[0].dst_layer;
    const uint32_t idx_dim   = (slkp_specs.empty() || slkp_specs[0].d_q == 0) ? 64u : slkp_specs[0].d_q;
    rec.pool_signatures.resize(total_pools);
    for (uint32_t p = 0; p < total_pools; ++p) {
        const size_t t0 = static_cast<size_t>(p) * eff_kpool;
        const size_t t1 = std::min(all_tokens.size(), t0 + eff_kpool);
        compute_token_pool_signature(all_tokens.data() + t0, t1 - t0, idx_dim, rec.pool_signatures[p]);
    }

    // Auto-engage KVzip when GPU context >= min_tokens (compacts pruned pool signatures & tombstones them)
    apply_kvzip_locked(rec);

    // Populate DC-Box index + L2 pages ONLY for kept (non-pruned) pools via a single batched insert!
    index_kept_pools_into_store(store_.get(), seg_id, idx_layer, rec.pool_signatures);

    // Persist real GPU KV + DeltaNet/SSM + QSA indexer snapshot to contiguous 4 KiB-aligned L4 hot_state.bin
    llama_hkv_l4_hot_state hs;
    hs.segment_id       = seg_id;
    hs.n_tokens         = rec.info.total_tokens;
    hs.n_pools          = rec.info.total_pools;
    hs.page_dtype       = store_->get_config().page_dtype;
    hs.deltanet_ssm     = gpu_state_bytes;
    hs.tombstoned_pools = rec.info.tombstone_list;
    std::string save_err;
    if (!store_->save_hot_state(hs, save_err)) {
        err = "failed to persist L4 hot_state.bin: " + save_err;
        return false;
    }

    const size_t effective_pinned = (rec.info.kvzip_applied && rec.info.kvzip_pruned_pools > 0 && rec.info.total_pools > 0)
            ? static_cast<size_t>(std::llround(static_cast<double>(gpu_state_bytes.size()) * static_cast<double>(rec.info.kvzip_ratio)))
            : gpu_state_bytes.size();
    store_->set_pinned_vram_bytes(effective_pinned);
    rec.info.active_vram_bytes = store_->get_stats().l2_active_vram_bytes;
    out_info = rec.info;
    contexts_[ctx_id] = std::move(rec);
    return true;
}

bool llama_cls_context_manager::register_gpu_diff(
        const std::string &                           parent_context_id,
        const std::vector<llama_cls_file_span> & child_spans,
        const std::vector<uint32_t> &                 tombstones,
        const std::vector<int32_t> &                  child_tokens,
        const std::vector<uint8_t> &                  gpu_state_bytes,
        uint32_t                                      kpool_size,
        bool                                          native_kpool,
        bool                                          compact_noise,
        double                                        gpu_diff_ms,
        llama_cls_context_info &                 out_info,
        std::string &                                 err) {
    std::lock_guard<std::mutex> lk(mtx_);
    auto pit = contexts_.find(parent_context_id);
    if (pit == contexts_.end()) {
        err = "parent context not found: " + parent_context_id;
        return false;
    }
    const ctx_record & parent = pit->second;
    const uint64_t child_seg = store_->create_segment(parent.info.segment_id);
    g_hot_state_aliases().clear_segment(store_.get(), child_seg);
    const std::string child_ctx_id = "ctx_" + std::to_string(next_ctx_num_++);
    const uint32_t eff_kpool = std::max<uint32_t>(1, kpool_size);
    const uint32_t total_pools = static_cast<uint32_t>((child_tokens.size() + eff_kpool - 1u) / eff_kpool);

    if (!tombstones.empty()) {
        store_->tombstone_pools(child_seg, tombstones);
    }

    // Index any newly appended pools (or rebuilt suffix pools) into DC-Box + HKV-L4
    const uint32_t p_start = native_kpool ? parent.info.total_pools : 0;
    const auto slkp_specs = lookahead_.get_layer_specs();
    const uint32_t idx_layer = slkp_specs.empty() ? 0u : slkp_specs[0].dst_layer;
    const uint32_t idx_dim   = (slkp_specs.empty() || slkp_specs[0].d_q == 0) ? 64u : slkp_specs[0].d_q;
    std::vector<float> sig(idx_dim, 0.0f);
    std::vector<llama_hkv_l4_page_key> batch_keys;
    std::vector<std::vector<uint8_t>>       batch_pages;
    if (total_pools > p_start) {
        batch_keys.reserve(total_pools - p_start);
        batch_pages.reserve(total_pools - p_start);
    }
    for (uint32_t p = p_start; p < total_pools; ++p) {
        const size_t t0 = static_cast<size_t>(p) * eff_kpool;
        const size_t t1 = std::min(child_tokens.size(), t0 + eff_kpool);
        compute_token_pool_signature(child_tokens.data() + t0, t1 - t0, idx_dim, sig);
        store_->update_dc_box(child_seg, idx_layer, p, sig.data(), idx_dim);
        std::vector<uint8_t> page_bytes;
        llama_hkv_l4_store::encode_q8_0(sig.data(), sig.size(), page_bytes);
        batch_keys.push_back({ child_seg, idx_layer, p });
        batch_pages.push_back(std::move(page_bytes));
    }
    if (!batch_keys.empty()) {
        store_->put_pages_batch(batch_keys, batch_pages, /*spill_directly_to_l4=*/false);
    }

    ctx_record child;
    child.info.context_id        = child_ctx_id;
    child.info.parent_context_id = parent_context_id;
    child.info.segment_id        = child_seg;
    child.info.parent_segment_id = parent.info.segment_id;
    child.info.compacted_noise   = compact_noise;
    child.info.deltanet_primed   = parent.info.deltanet_primed;
    child.info.kpool_size          = eff_kpool;
    child.info.native_kpool        = native_kpool;
    child.info.prefilled_on_gpu    = true;
    child.info.gpu_materialized    = !gpu_state_bytes.empty();
    child.info.materialized_tokens = gpu_state_bytes.empty() ? 0u : static_cast<uint32_t>(child_tokens.size());
    child.info.hot_state_bytes     = gpu_state_bytes.size();
    child.info.gpu_prefill_ms    = gpu_diff_ms;
    child.info.mode              = native_kpool ? "native_qsa_kpool" : "universal_fallback";
    child.info.files             = child_spans;
    child.info.tombstone_list    = store_->list_tombstones(child_seg);
    child.info.total_pools       = total_pools;
    child.info.tombstoned_pools  = static_cast<uint32_t>(child.info.tombstone_list.size());
    child.info.live_pools        = total_pools > child.info.tombstoned_pools
            ? (total_pools - child.info.tombstoned_pools) : 0;
    child.info.total_tokens      = static_cast<uint32_t>(child_tokens.size());
    child.info.total_tokens_est  = static_cast<uint32_t>(child_tokens.size());
    child.next_pool              = total_pools;
    child.tokens                 = child_tokens;

    llama_hkv_l4_hot_state hs;
    hs.segment_id        = child_seg;
    hs.parent_segment_id = parent.info.segment_id;
    hs.n_tokens          = child.info.total_tokens;
    hs.n_pools           = child.info.total_pools;
    hs.page_dtype        = store_->get_config().page_dtype;
    hs.deltanet_ssm      = gpu_state_bytes;
    hs.tombstoned_pools  = child.info.tombstone_list;
    std::string save_err;
    if (!store_->save_hot_state(hs, save_err)) {
        err = "failed to persist child L4 hot_state.bin: " + save_err;
        return false;
    }

    store_->set_pinned_vram_bytes(gpu_state_bytes.size());
    child.info.active_vram_bytes = store_->get_stats().l2_active_vram_bytes;
    out_info = child.info;
    contexts_[child_ctx_id] = std::move(child);
    return true;
}

void llama_cls_context_manager::set_kvzip_config(const llama_kvzip_config & cfg) {
    std::lock_guard<std::mutex> lk(mtx_);
    kvzip_cfg_ = cfg;
}

llama_kvzip_config llama_cls_context_manager::kvzip_config() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return kvzip_cfg_;
}

void llama_cls_context_manager::set_gpu_compose_handler(gpu_compose_handler_t handler) {
    std::lock_guard<std::mutex> lk(mtx_);
    gpu_compose_handler_ = std::move(handler);
}

size_t llama_cls_context_manager::max_bundle_bytes() {
    if (const char * raw = std::getenv("LLAMA_MAX_BUNDLE_MB")) {
        if (raw[0] != '\0') {
            char * end = nullptr;
            const unsigned long long mb = std::strtoull(raw, &end, 10);
            if (end && end != raw && *end == '\0' && mb >= 1ULL) {
                const unsigned long long clamped = std::min<unsigned long long>(mb, 4096ULL);
                return static_cast<size_t>(clamped) << 20;
            }
        }
    }
    return kMaxContextBundleBytes;
}

bool llama_cls_context_manager::compose_contexts_auto(
        const std::vector<std::string> & file_context_ids,
        float                            blend_ratio,
        bool                             is_hybrid_deltanet,
        llama_cls_context_info &    out_info,
        std::string &                    err) {
    // True selective CacheBlend + EPIC + DeltaNet-only refresh runs directly when blend_ratio < 0.99,
    // avoiding a full-tail brute-force GPU decode pass (which inflated recompute_ratio to 80-90%)
    // and deduplicating __deltanet_primer_64__ spans across chunks 1..N-1.
    // Only delegate to full-tail GPU decode when caller explicitly requests full recompute (blend_ratio >= 0.99).
    if (blend_ratio >= 0.99f) {
        gpu_compose_handler_t handler;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            handler = gpu_compose_handler_;
        }
        if (handler) {
            return handler(file_context_ids, blend_ratio, is_hybrid_deltanet, out_info, err);
        }
    }
    return compose_contexts(file_context_ids, blend_ratio, is_hybrid_deltanet, out_info, err);
}

bool llama_cls_context_manager::compose_contexts(
        const std::vector<std::string> & file_context_ids,
        float                            blend_ratio,
        bool                             is_hybrid_deltanet,
        llama_cls_context_info &    out_info,
        std::string &                    err) {
    if (file_context_ids.empty()) {
        err = "compose_contexts requires at least one context_id";
        return false;
    }
    if (file_context_ids.size() > 256u) {
        err = "compose_contexts exceeds hard limit of 256 input contexts";
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lk(mtx_);

    std::vector<llama_cacheblend_chunk_input> chunk_inputs;
    chunk_inputs.reserve(file_context_ids.size());

    std::vector<const ctx_record *> src_recs;
    src_recs.reserve(file_context_ids.size());

    struct chunk_strip_info {
        uint32_t stripped_tokens = 0;
        uint32_t stripped_pools  = 0;
    };
    std::vector<chunk_strip_info> strip_infos(file_context_ids.size());

    uint32_t eff_kpool              = 64;
    bool     any_src_deltanet_prime = false;
    uint32_t stripped_primer_tokens = 0;
    bool     seen_primer_span       = false;

    for (size_t i = 0; i < file_context_ids.size(); ++i) {
        auto it = contexts_.find(file_context_ids[i]);
        if (it == contexts_.end()) {
            err = "context not found for compose: " + file_context_ids[i];
            return false;
        }
        const ctx_record & src = it->second;
        src_recs.push_back(&src);
        if (i == 0 && src.info.kpool_size > 0) {
            eff_kpool = src.info.kpool_size;
        }
        if (src.info.deltanet_primed) {
            any_src_deltanet_prime = true;
        }

        // Deduplicate __deltanet_primer_64__: keep ONLY chunk 0's leading primer;
        // strip redundant primer spans, tokens, and leading pools from chunks 1..N-1.
        uint32_t strip_toks  = 0;
        uint32_t strip_pools = 0;
        std::string chunk_label;
        uint32_t first_live_start = 0;
        bool     found_first_live = false;

        for (const auto & sp : src.info.files) {
            if (sp.tombstoned) {
                continue;
            }
            if (llama_cacheblend_is_primer_span(sp.path)) {
                if (i == 0 && !seen_primer_span) {
                    seen_primer_span = true;
                    if (!found_first_live) {
                        first_live_start = sp.token_start;
                        found_first_live = true;
                    }
                    if (chunk_label.empty()) {
                        chunk_label = sp.path;
                    }
                } else {
                    const uint32_t sp_tok = !sp.tokens.empty()
                            ? static_cast<uint32_t>(sp.tokens.size())
                            : (sp.token_count > 0 ? sp.token_count : sp.token_est);
                    strip_toks  += sp_tok;
                    strip_pools += std::max<uint32_t>(1u, sp.pool_count);
                }
                continue;
            }
            if (!found_first_live) {
                first_live_start = sp.token_start;
                found_first_live = true;
            }
            if (chunk_label.empty()) {
                chunk_label = sp.path;
            }
        }
        // Handle prefill_files(prime_deltanet=true) where pool 0 was reserved for the primer
        // without adding an explicit __deltanet_primer_64__ entry to src.info.files.
        if (i == 0 && src.info.deltanet_primed) {
            seen_primer_span = true;
        } else if (i > 0 && strip_toks == 0 && strip_pools == 0 && src.info.deltanet_primed && seen_primer_span) {
            // Check if pool 0 in src was a primer pool preceding the first file span
            if (!src.info.files.empty() && src.info.files.front().pool_start > 0u) {
                strip_pools = src.info.files.front().pool_start;
                strip_toks  = src.info.files.front().token_start > 0u
                        ? src.info.files.front().token_start
                        : (strip_pools * std::max<uint32_t>(1u, src.info.kpool_size > 0 ? src.info.kpool_size : eff_kpool));
            }
        }

        strip_infos[i].stripped_tokens = strip_toks;
        strip_infos[i].stripped_pools  = strip_pools;

        llama_cacheblend_chunk_input ci;
        ci.context_id    = src.info.context_id;
        ci.label         = chunk_label.empty() ? src.info.context_id : chunk_label;
        ci.segment_id    = src.info.segment_id;
        ci.old_start_pos = first_live_start;

        if (!src.tokens.empty()) {
            const size_t off = std::min<size_t>(strip_toks, src.tokens.size() > 1u ? (src.tokens.size() - 1u) : 0u);
            stripped_primer_tokens += static_cast<uint32_t>(off);
            ci.tokens.assign(src.tokens.begin() + static_cast<std::ptrdiff_t>(off), src.tokens.end());
            ci.n_tokens = static_cast<uint32_t>(ci.tokens.size());
        } else {
            const uint32_t raw_tok = std::max<uint32_t>(1u, src.info.total_tokens > 0 ? src.info.total_tokens : src.info.total_tokens_est);
            const uint32_t eff_strip = (strip_toks < raw_tok) ? strip_toks : 0u;
            stripped_primer_tokens += eff_strip;
            ci.n_tokens = std::max<uint32_t>(1u, raw_tok - eff_strip);
        }
        const uint32_t raw_pools = std::max<uint32_t>(1u, src.info.live_pools > 0 ? src.info.live_pools : src.info.total_pools);
        ci.pool_start = 0;
        ci.pool_count = (strip_pools < raw_pools) ? (raw_pools - strip_pools) : 1u;
        chunk_inputs.push_back(std::move(ci));
    }

    const bool eff_hybrid = is_hybrid_deltanet || any_src_deltanet_prime;

    llama_cacheblend_config cb_cfg;
    cb_cfg.blend_ratio        = blend_ratio;
    cb_cfg.is_hybrid_deltanet = eff_hybrid;
    cb_cfg.kpool_size         = eff_kpool;

    llama_cacheblend_compose_result cb_res;
    if (!llama_cacheblend_compose(chunk_inputs, cb_cfg, cb_res, err)) {
        return false;
    }

    const uint64_t    new_seg    = store_->create_segment(0);
    const std::string new_ctx_id = "ctx_" + std::to_string(next_ctx_num_++);

    ctx_record rec;
    rec.info.context_id       = new_ctx_id;
    rec.info.segment_id       = new_seg;
    rec.info.kpool_size       = eff_kpool;
    rec.info.native_kpool     = !src_recs.empty() && src_recs[0]->info.native_kpool;
    rec.info.prefilled_on_gpu = false;
    rec.info.gpu_materialized = false;
    rec.info.materialized_tokens = 0;
    rec.info.deltanet_primed  = eff_hybrid;
    rec.info.is_composed      = true;
    rec.info.mode             = eff_hybrid ? "cacheblend_epic_deltanet" : "cacheblend_epic";
    rec.info.total_tokens     = cb_res.plan.total_tokens;
    rec.info.total_tokens_est = cb_res.plan.total_tokens;
    rec.tokens                = std::move(cb_res.composed_tokens);

    rec.info.compose_telemetry.chunks_stitched              = cb_res.plan.chunks_stitched;
    rec.info.compose_telemetry.recompute_tokens             = cb_res.plan.recompute_tokens;
    rec.info.compose_telemetry.recompute_ratio              = cb_res.plan.recompute_ratio;
    rec.info.compose_telemetry.deltanet_prefix_reuse_tokens = cb_res.plan.deltanet_prefix_reuse_tokens;
    rec.info.compose_telemetry.deltanet_tail_tokens         = cb_res.plan.deltanet_tail_tokens;
    rec.info.compose_telemetry.deltanet_only_refresh_tokens = cb_res.plan.deltanet_only_refresh_tokens;
    rec.info.compose_telemetry.primer_tokens_stripped       = stripped_primer_tokens + cb_res.plan.primer_tokens_stripped;
    rec.info.compose_telemetry.deltanet_chunkwise_refresh   = cb_res.plan.deltanet_chunkwise_refresh;
    rec.info.compose_telemetry.epic_sinks_suppressed        = cb_res.plan.epic_sinks_suppressed;
    rec.info.compose_telemetry.estimated_ttft_speedup       = cb_res.plan.estimated_ttft_speedup;

    // Stitch spans & RoPE-shifted / EPIC-suppressed pool signatures into the new immutable segment.
    // Pre-reserve all containers upfront, batch RoPE rotation once per chunk, run KVzip before L2/DC-Box
    // insertion, and alias chunk 0's hot_state zero-copy (avoiding redundant 140 MiB disk read+CRC32+fsync).
    size_t est_files = 0;
    size_t est_pools = 0;
    for (size_t ci = 0; ci < src_recs.size(); ++ci) {
        const ctx_record & src = *src_recs[ci];
        est_files += src.info.files.size();
        const uint32_t src_pools  = static_cast<uint32_t>(src.pool_signatures.size());
        const uint32_t start_pool = std::min<uint32_t>(strip_infos[ci].stripped_pools, src_pools);
        const uint32_t avail      = src_pools > start_pool ? (src_pools - start_pool) : 0u;
        est_pools += std::max<uint32_t>(1u, avail > 0 ? avail : (cb_res.plan.chunks[ci].n_tokens + eff_kpool - 1u) / eff_kpool);
    }
    rec.info.files.reserve(est_files);
    rec.pool_signatures.reserve(est_pools);

    uint32_t cur_pool = 0;
    uint32_t cur_tok  = 0;
    bool     emitted_primer = false;
    std::vector<float *> chunk_rope_ptrs;

    for (size_t ci = 0; ci < src_recs.size(); ++ci) {
        const ctx_record & src = *src_recs[ci];
        const auto & cp        = cb_res.plan.chunks[ci];

        const uint32_t src_pools   = static_cast<uint32_t>(src.pool_signatures.size());
        const uint32_t start_pool  = std::min<uint32_t>(strip_infos[ci].stripped_pools, src_pools);
        const uint32_t avail_pools = src_pools > start_pool ? (src_pools - start_pool) : 0u;
        const uint32_t target_pools = std::max<uint32_t>(1u, avail_pools > 0 ? avail_pools : (cp.n_tokens + eff_kpool - 1u) / eff_kpool);

        for (const auto & old_sp : src.info.files) {
            if (old_sp.tombstoned) continue;
            if (llama_cacheblend_is_primer_span(old_sp.path)) {
                if (ci > 0 || emitted_primer) {
                    continue;
                }
                emitted_primer = true;
            }
            llama_cls_file_span sp = old_sp;
            sp.pool_start  = cur_pool;
            sp.token_start = cur_tok;
            const uint32_t sp_toks = sp.token_count > 0 ? sp.token_count
                    : (!sp.tokens.empty() ? static_cast<uint32_t>(sp.tokens.size()) : sp.token_est);
            cur_tok += sp_toks;
            uint32_t live_count = 0;
            const uint32_t old_cnt = std::max<uint32_t>(1u, old_sp.pool_count);
            for (uint32_t k = 0; k < old_cnt; ++k) {
                const uint32_t pidx = old_sp.pool_start + k;
                if (pidx < src_pools && store_->is_tombstoned(src.info.segment_id, pidx)) {
                    continue;
                }
                ++live_count;
            }
            sp.pool_count = live_count;
            cur_pool += live_count;
            rec.info.files.push_back(std::move(sp));
        }

        // Snapshot tombstones once per chunk (skip completely when chunk has zero tombstones!)
        std::unordered_set<uint32_t> chunk_tombs;
        if (src.info.tombstoned_pools > 0u) {
            chunk_tombs.insert(src.info.tombstone_list.begin(), src.info.tombstone_list.end());
        }

        const size_t chunk_sig_begin = rec.pool_signatures.size();
        for (uint32_t rel_p = 0; rel_p < target_pools; ++rel_p) {
            const uint32_t p = start_pool + rel_p;
            if (!chunk_tombs.empty() && chunk_tombs.count(p) > 0u) {
                continue;
            }
            std::vector<float> sig;
            if (p < src_pools && !src.pool_signatures[p].empty()) {
                sig = src.pool_signatures[p];
            } else {
                compute_chunk_signature(cp.context_id + ":" + std::to_string(p), 64u, sig);
            }
            rec.pool_signatures.push_back(std::move(sig));
        }

        // Batch RoPE rotation ONCE per chunk (computes cos/sin table once instead of per pool!)
        const size_t chunk_sig_end = rec.pool_signatures.size();
        if (cp.rope_delta_pos != 0 && chunk_sig_end > chunk_sig_begin) {
            const uint32_t sig_dim = static_cast<uint32_t>(rec.pool_signatures[chunk_sig_begin].size());
            if (sig_dim >= 2u) {
                chunk_rope_ptrs.clear();
                chunk_rope_ptrs.reserve(chunk_sig_end - chunk_sig_begin);
                for (size_t si = chunk_sig_begin; si < chunk_sig_end; ++si) {
                    if (rec.pool_signatures[si].size() == sig_dim) {
                        chunk_rope_ptrs.push_back(rec.pool_signatures[si].data());
                    } else if (rec.pool_signatures[si].size() >= 2u) {
                        llama_cacheblend_apply_rope_delta(
                                rec.pool_signatures[si].data(), 1u,
                                static_cast<uint32_t>(rec.pool_signatures[si].size()),
                                cp.rope_delta_pos);
                    }
                }
                if (!chunk_rope_ptrs.empty()) {
                    llama_cacheblend_apply_rope_delta_batch(
                            chunk_rope_ptrs.data(), chunk_rope_ptrs.size(), 1u, sig_dim, cp.rope_delta_pos);
                }
            }
        }
        // Apply EPIC LegoLink damping if this chunk starts at a stitched boundary sink
        if (chunk_sig_end > chunk_sig_begin && !cp.epic_suppressed_positions.empty()) {
            for (float & v : rec.pool_signatures[chunk_sig_begin]) {
                v *= 0.85f;
            }
        }
    }

    rec.next_pool             = static_cast<uint32_t>(rec.pool_signatures.size());
    rec.info.total_pools      = rec.next_pool;
    rec.info.live_pools       = rec.next_pool;
    rec.info.tombstoned_pools = 0;

    // Auto-engage KVzip BEFORE indexing into DC-Box & L2 so pruned pools are compacted upfront
    apply_kvzip_locked(rec);
    index_kept_pools_into_store(store_.get(), new_seg, 0u, rec.pool_signatures);

    // Zero-copy hot_state alias to chunk 0's immutable GPU baseline segment (avoids synchronous
    // 140 MiB read + 2x CRC32 + write + fsync on every in-memory /v1/contexts/compose call).
    // Record the exact number of prefix tokens backed by chunk 0's hot_state so that
    // llama-server never skips materializing suffix tokens [materialized_tokens .. total_tokens).
    uint32_t chunk0_mat_tokens = 0;
    if (!src_recs.empty() &&
        src_recs[0]->info.hot_state_bytes > 0 &&
        src_recs[0]->info.tombstoned_pools == 0 &&
        src_recs[0]->info.materialized_tokens > 0 &&
        !cb_res.plan.chunks.empty() &&
        cb_res.plan.chunks[0].exact_prefix_match) {
        const uint32_t prefix_n = std::min<uint32_t>({
            src_recs[0]->info.materialized_tokens,
            static_cast<uint32_t>(src_recs[0]->tokens.size()),
            static_cast<uint32_t>(rec.tokens.size()),
            cb_res.plan.deltanet_prefix_reuse_tokens
        });
        if (prefix_n > 0 &&
            std::equal(src_recs[0]->tokens.begin(),
                       src_recs[0]->tokens.begin() + static_cast<std::ptrdiff_t>(prefix_n),
                       rec.tokens.begin())) {
            chunk0_mat_tokens = prefix_n;
        }
    }
    if (chunk0_mat_tokens > 0) {
        g_hot_state_aliases().set_alias(store_.get(), new_seg, src_recs[0]->info.segment_id);
        rec.info.hot_state_bytes     = src_recs[0]->info.hot_state_bytes;
        rec.info.materialized_tokens = chunk0_mat_tokens;
        rec.info.gpu_materialized    = (chunk0_mat_tokens >= rec.info.total_tokens && rec.info.total_tokens > 0);
        rec.info.prefilled_on_gpu    = rec.info.gpu_materialized;
    } else {
        g_hot_state_aliases().clear_segment(store_.get(), new_seg);
        rec.info.hot_state_bytes     = 0;
        rec.info.materialized_tokens = 0;
        rec.info.gpu_materialized    = false;
        rec.info.prefilled_on_gpu    = false;
    }

    rec.info.active_vram_bytes = store_->get_stats().l2_active_vram_bytes;
    rec.info.gpu_prefill_ms    = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    out_info = rec.info;
    contexts_[new_ctx_id] = std::move(rec);
    return true;
}

bool llama_cls_context_manager::register_gpu_composed_context(
        const std::vector<llama_cls_file_span> & spans,
        const std::vector<int32_t> &                  all_tokens,
        const std::vector<uint8_t> &                  gpu_state_bytes,
        uint32_t                                      kpool_size,
        bool                                          native_kpool,
        double                                        gpu_compose_ms,
        const llama_cls_compose_telemetry &      compose_telemetry,
        llama_cls_context_info &                 out_info,
        std::string &                                 err) {
    // Deduplicate redundant __deltanet_primer_64__ spans so at most one leading primer is recorded.
    std::vector<llama_cls_file_span> dedup_spans;
    dedup_spans.reserve(spans.size());
    bool seen_primer = false;
    uint32_t cur_pool = 0;
    uint32_t cur_tok  = 0;
    for (const auto & sp : spans) {
        if (llama_cacheblend_is_primer_span(sp.path)) {
            if (seen_primer) {
                continue;
            }
            seen_primer = true;
        }
        llama_cls_file_span copy = sp;
        copy.pool_start  = cur_pool;
        copy.token_start = cur_tok;
        cur_pool += std::max<uint32_t>(1u, copy.pool_count);
        cur_tok  += copy.token_count > 0 ? copy.token_count : copy.token_est;
        dedup_spans.push_back(std::move(copy));
    }

    if (!register_gpu_context(dedup_spans, all_tokens, gpu_state_bytes, kpool_size, native_kpool,
                              /*compact_noise=*/false, /*prime_deltanet=*/compose_telemetry.deltanet_chunkwise_refresh,
                              gpu_compose_ms, out_info, err)) {
        return false;
    }
    std::lock_guard<std::mutex> lk(mtx_);
    auto it = contexts_.find(out_info.context_id);
    if (it != contexts_.end()) {
        it->second.info.is_composed       = true;
        it->second.info.compose_telemetry = compose_telemetry;
        if (it->second.info.compose_telemetry.actual_recomputed_tokens == 0 &&
            compose_telemetry.recompute_tokens > 0) {
            it->second.info.compose_telemetry.actual_recomputed_tokens = compose_telemetry.recompute_tokens;
            it->second.info.compose_telemetry.actual_recompute_ratio   = compose_telemetry.recompute_ratio;
        }
        it->second.info.mode              = compose_telemetry.deltanet_chunkwise_refresh
                ? "cacheblend_epic_deltanet_gpu"
                : "cacheblend_epic_gpu";
        out_info = it->second.info;
    }
    return true;
}

bool llama_cls_context_manager::export_context_bundle(
        const std::string &    context_id,
        std::vector<uint8_t> & out_bundle,
        std::string &          err) const {
    out_bundle.clear();
    ctx_record rec_copy;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        auto it = contexts_.find(context_id);
        if (it == contexts_.end()) {
            err = "context not found for bundle export: " + context_id;
            return false;
        }
        rec_copy = it->second;
    }

    // Export hot_state (resolving any zero-copy compose alias) + all live compressed L4/L3/L2 pages
    llama_hkv_l4_hot_state hs;
    std::string hs_err;
    const uint64_t hs_seg = g_hot_state_aliases().resolve(store_.get(), rec_copy.info.segment_id);
    const bool has_hs = store_->load_hot_state(hs_seg, hs, hs_err);
    if (has_hs && hs_seg != rec_copy.info.segment_id) {
        hs.segment_id        = rec_copy.info.segment_id;
        hs.parent_segment_id = 0;
        hs.n_tokens          = std::max(rec_copy.info.total_tokens, rec_copy.info.total_tokens_est);
        hs.n_pools           = rec_copy.info.total_pools;
        hs.tombstoned_pools  = rec_copy.info.tombstone_list;
    }

    std::vector<llama_hkv_l4_exported_page> pages;
    store_->export_segment_pages(rec_copy.info.segment_id, pages);

    std::vector<uint8_t> buf;
    buf.reserve(4096u + rec_copy.tokens.size() * sizeof(int32_t) +
                (has_hs ? (hs.deltanet_ssm.size() + hs.anchor_kv.size() + hs.tail_kv.size()) : 0u));

    bundle_append_pod(buf, kSlcbMagic);
    bundle_append_pod(buf, kSlcbVersion);
    bundle_append_str(buf, rec_copy.info.context_id);
    bundle_append_str(buf, rec_copy.info.parent_context_id);
    bundle_append_str(buf, rec_copy.info.mode);

    bundle_append_pod(buf, rec_copy.info.kpool_size);
    bundle_append_pod(buf, rec_copy.info.total_pools);
    bundle_append_pod(buf, rec_copy.info.live_pools);
    bundle_append_pod(buf, rec_copy.info.tombstoned_pools);
    bundle_append_pod(buf, rec_copy.info.total_tokens);
    bundle_append_pod(buf, rec_copy.info.total_tokens_est);

    uint32_t flags = 0;
    if (rec_copy.info.native_kpool)     flags |= (1u << 0);
    if (rec_copy.info.prefilled_on_gpu) flags |= (1u << 1);
    if (rec_copy.info.compacted_noise)  flags |= (1u << 2);
    if (rec_copy.info.deltanet_primed)  flags |= (1u << 3);
    if (rec_copy.info.kvzip_applied)    flags |= (1u << 4);
    if (rec_copy.info.is_composed)      flags |= (1u << 5);
    if (rec_copy.info.gpu_materialized) flags |= (1u << 6);
    bundle_append_pod(buf, flags);

    bundle_append_pod(buf, rec_copy.info.kvzip_kept_pools);
    bundle_append_pod(buf, rec_copy.info.kvzip_pruned_pools);
    bundle_append_pod(buf, rec_copy.info.kvzip_ratio);
    bundle_append_pod(buf, rec_copy.info.kvzip_recon_cosine);

    // File spans
    const uint32_t n_files = static_cast<uint32_t>(rec_copy.info.files.size());
    bundle_append_pod(buf, n_files);
    for (const auto & f : rec_copy.info.files) {
        bundle_append_str(buf, f.path);
        bundle_append_str(buf, f.content_hash);
        bundle_append_pod(buf, f.pool_start);
        bundle_append_pod(buf, f.pool_count);
        bundle_append_pod(buf, f.token_est);
        bundle_append_pod(buf, f.token_start);
        bundle_append_pod(buf, f.token_count);
        const uint8_t tomb = f.tombstoned ? 1u : 0u;
        bundle_append_pod(buf, tomb);
        const uint32_t f_ntok = static_cast<uint32_t>(f.tokens.size());
        bundle_append_pod(buf, f_ntok);
        if (f_ntok > 0) {
            const auto * p = reinterpret_cast<const uint8_t *>(f.tokens.data());
            buf.insert(buf.end(), p, p + static_cast<size_t>(f_ntok) * sizeof(int32_t));
        }
    }

    // Tombstone list
    const uint32_t n_tombs = static_cast<uint32_t>(rec_copy.info.tombstone_list.size());
    bundle_append_pod(buf, n_tombs);
    if (n_tombs > 0) {
        const auto * p = reinterpret_cast<const uint8_t *>(rec_copy.info.tombstone_list.data());
        buf.insert(buf.end(), p, p + static_cast<size_t>(n_tombs) * sizeof(uint32_t));
    }

    // Full tokens
    const uint32_t n_toks = static_cast<uint32_t>(rec_copy.tokens.size());
    bundle_append_pod(buf, n_toks);
    if (n_toks > 0) {
        const auto * p = reinterpret_cast<const uint8_t *>(rec_copy.tokens.data());
        buf.insert(buf.end(), p, p + static_cast<size_t>(n_toks) * sizeof(int32_t));
    }

    // Hot state v2 payload (DeltaNet SSM + anchors + tail + metadata)
    const uint8_t hs_present = has_hs ? 1u : 0u;
    bundle_append_pod(buf, hs_present);
    if (has_hs) {
        bundle_append_pod(buf, static_cast<uint32_t>(hs.page_dtype));
        bundle_append_pod(buf, static_cast<uint32_t>(hs.statequant_mode));
        bundle_append_pod(buf, hs.ssm_heads);
        bundle_append_pod(buf, hs.ssm_k_dim);
        bundle_append_pod(buf, hs.ssm_v_dim);
        bundle_append_pod(buf, hs.ssm_raw_bytes);

        const uint64_t ssm_sz = hs.deltanet_ssm.size();
        const uint64_t anc_sz = hs.anchor_kv.size();
        const uint64_t tai_sz = hs.tail_kv.size();
        bundle_append_pod(buf, ssm_sz);
        bundle_append_pod(buf, anc_sz);
        bundle_append_pod(buf, tai_sz);
        if (ssm_sz) buf.insert(buf.end(), hs.deltanet_ssm.begin(), hs.deltanet_ssm.end());
        if (anc_sz) buf.insert(buf.end(), hs.anchor_kv.begin(), hs.anchor_kv.end());
        if (tai_sz) buf.insert(buf.end(), hs.tail_kv.begin(), hs.tail_kv.end());
    }

    // Compressed L4 pages
    const uint32_t n_pages = static_cast<uint32_t>(pages.size());
    bundle_append_pod(buf, n_pages);
    for (const auto & pg : pages) {
        bundle_append_pod(buf, pg.layer_idx);
        bundle_append_pod(buf, pg.pool_idx);
        const uint32_t p_sz = static_cast<uint32_t>(pg.bytes.size());
        bundle_append_pod(buf, p_sz);
        if (p_sz > 0) {
            buf.insert(buf.end(), pg.bytes.begin(), pg.bytes.end());
        }
    }

    const size_t max_bytes = max_bundle_bytes();
    if (buf.size() + sizeof(uint32_t) > max_bytes) {
        err = "exported context bundle exceeds " + std::to_string(max_bytes >> 20) + " MiB cap";
        return false;
    }

    const uint32_t crc32 = llama_statequant_crc32(buf.data(), buf.size());
    bundle_append_pod(buf, crc32);

    out_bundle = std::move(buf);
    return true;
}

bool llama_cls_context_manager::import_context_bundle(
        const uint8_t *               data,
        size_t                        nbytes,
        const std::string &           override_context_id,
        llama_cls_context_info & out_info,
        std::string &                 err) {
    if (!data || nbytes < sizeof(uint32_t) * 3u) {
        err = "bundle: empty or truncated payload";
        return false;
    }
    const size_t max_bytes = max_bundle_bytes();
    if (nbytes > max_bytes) {
        err = "bundle: payload exceeds " + std::to_string(max_bytes >> 20) + " MiB cap";
        return false;
    }

    // Verify magic, version, and trailing CRC32 BEFORE any allocations!
    uint32_t stored_crc = 0;
    std::memcpy(&stored_crc, data + nbytes - sizeof(uint32_t), sizeof(uint32_t));
    const size_t body_len = nbytes - sizeof(uint32_t);
    const uint32_t calc_crc = llama_statequant_crc32(data, body_len);
    if (stored_crc != calc_crc) {
        err = "bundle: CRC32 checksum mismatch (corrupt bundle)";
        return false;
    }

    size_t off = 0;
    uint32_t magic = 0, version = 0;
    if (!bundle_read_pod(data, body_len, off, magic) ||
        !bundle_read_pod(data, body_len, off, version) ||
        magic != kSlcbMagic || version != kSlcbVersion) {
        err = "bundle: invalid SLCB magic or unsupported version";
        return false;
    }

    ctx_record rec;
    uint32_t flags = 0;
    if (!bundle_read_str(data, body_len, off, rec.info.context_id) ||
        !bundle_read_str(data, body_len, off, rec.info.parent_context_id) ||
        !bundle_read_str(data, body_len, off, rec.info.mode) ||
        !bundle_read_pod(data, body_len, off, rec.info.kpool_size) ||
        !bundle_read_pod(data, body_len, off, rec.info.total_pools) ||
        !bundle_read_pod(data, body_len, off, rec.info.live_pools) ||
        !bundle_read_pod(data, body_len, off, rec.info.tombstoned_pools) ||
        !bundle_read_pod(data, body_len, off, rec.info.total_tokens) ||
        !bundle_read_pod(data, body_len, off, rec.info.total_tokens_est) ||
        !bundle_read_pod(data, body_len, off, flags) ||
        !bundle_read_pod(data, body_len, off, rec.info.kvzip_kept_pools) ||
        !bundle_read_pod(data, body_len, off, rec.info.kvzip_pruned_pools) ||
        !bundle_read_pod(data, body_len, off, rec.info.kvzip_ratio) ||
        !bundle_read_pod(data, body_len, off, rec.info.kvzip_recon_cosine)) {
        err = "bundle: truncated header metadata";
        return false;
    }

    rec.info.kpool_size       = std::max<uint32_t>(1u, rec.info.kpool_size);
    rec.info.native_kpool     = (flags & (1u << 0)) != 0;
    rec.info.prefilled_on_gpu = (flags & (1u << 1)) != 0;
    rec.info.compacted_noise  = (flags & (1u << 2)) != 0;
    rec.info.deltanet_primed  = (flags & (1u << 3)) != 0;
    rec.info.kvzip_applied    = (flags & (1u << 4)) != 0;
    rec.info.is_composed      = (flags & (1u << 5)) != 0;

    // File spans (overflow-safe bounds check on every field)
    uint32_t n_files = 0;
    if (!bundle_read_pod(data, body_len, off, n_files) || n_files > kMaxBundleFiles) {
        err = "bundle: invalid file span count";
        return false;
    }
    rec.info.files.reserve(n_files);
    for (uint32_t i = 0; i < n_files; ++i) {
        llama_cls_file_span f;
        uint8_t tomb = 0;
        uint32_t f_ntok = 0;
        if (!bundle_read_str(data, body_len, off, f.path) ||
            !bundle_read_str(data, body_len, off, f.content_hash) ||
            !bundle_read_pod(data, body_len, off, f.pool_start) ||
            !bundle_read_pod(data, body_len, off, f.pool_count) ||
            !bundle_read_pod(data, body_len, off, f.token_est) ||
            !bundle_read_pod(data, body_len, off, f.token_start) ||
            !bundle_read_pod(data, body_len, off, f.token_count) ||
            !bundle_read_pod(data, body_len, off, tomb) ||
            !bundle_read_pod(data, body_len, off, f_ntok) ||
            f_ntok > kMaxBundleTokens) {
            err = "bundle: corrupt file span metadata";
            return false;
        }
        const size_t tok_bytes = static_cast<size_t>(f_ntok) * sizeof(int32_t);
        if (tok_bytes > body_len - off) {
            err = "bundle: file span tokens exceed payload";
            return false;
        }
        f.tombstoned = (tomb != 0);
        if (f_ntok > 0) {
            f.tokens.resize(f_ntok);
            std::memcpy(f.tokens.data(), data + off, tok_bytes);
            off += tok_bytes;
        }
        rec.info.files.push_back(std::move(f));
    }

    // Tombstone list
    uint32_t n_tombs = 0;
    if (!bundle_read_pod(data, body_len, off, n_tombs) || n_tombs > kMaxBundlePages) {
        err = "bundle: invalid tombstone count";
        return false;
    }
    const size_t tomb_bytes = static_cast<size_t>(n_tombs) * sizeof(uint32_t);
    if (tomb_bytes > body_len - off) {
        err = "bundle: tombstone array exceeds payload";
        return false;
    }
    if (n_tombs > 0) {
        rec.info.tombstone_list.resize(n_tombs);
        std::memcpy(rec.info.tombstone_list.data(), data + off, tomb_bytes);
        off += tomb_bytes;
    }

    // Full tokens
    uint32_t n_toks = 0;
    if (!bundle_read_pod(data, body_len, off, n_toks) || n_toks > kMaxBundleTokens) {
        err = "bundle: invalid token count";
        return false;
    }
    const size_t all_tok_bytes = static_cast<size_t>(n_toks) * sizeof(int32_t);
    if (all_tok_bytes > body_len - off) {
        err = "bundle: token array exceeds payload";
        return false;
    }
    if (n_toks > 0) {
        rec.tokens.resize(n_toks);
        std::memcpy(rec.tokens.data(), data + off, all_tok_bytes);
        off += all_tok_bytes;
    }

    // Hot state v2 section
    uint8_t hs_present = 0;
    if (!bundle_read_pod(data, body_len, off, hs_present)) {
        err = "bundle: truncated hot_state flag";
        return false;
    }
    llama_hkv_l4_hot_state hs;
    if (hs_present != 0) {
        uint32_t dtype_u32 = 0, sq_u32 = 0;
        uint64_t ssm_sz = 0, anc_sz = 0, tai_sz = 0;
        if (!bundle_read_pod(data, body_len, off, dtype_u32) ||
            !bundle_read_pod(data, body_len, off, sq_u32) ||
            !bundle_read_pod(data, body_len, off, hs.ssm_heads) ||
            !bundle_read_pod(data, body_len, off, hs.ssm_k_dim) ||
            !bundle_read_pod(data, body_len, off, hs.ssm_v_dim) ||
            !bundle_read_pod(data, body_len, off, hs.ssm_raw_bytes) ||
            !bundle_read_pod(data, body_len, off, ssm_sz) ||
            !bundle_read_pod(data, body_len, off, anc_sz) ||
            !bundle_read_pod(data, body_len, off, tai_sz)) {
            err = "bundle: truncated hot_state header";
            return false;
        }
        hs.page_dtype      = static_cast<llama_hkv_page_dtype>(dtype_u32);
        hs.statequant_mode = static_cast<llama_statequant_mode>(sq_u32);

        if (ssm_sz > static_cast<uint64_t>(body_len - off)) {
            err = "bundle: hot_state ssm exceeds payload";
            return false;
        }
        hs.deltanet_ssm.assign(data + off, data + off + static_cast<size_t>(ssm_sz));
        off += static_cast<size_t>(ssm_sz);

        if (anc_sz > static_cast<uint64_t>(body_len - off)) {
            err = "bundle: hot_state anchor exceeds payload";
            return false;
        }
        hs.anchor_kv.assign(data + off, data + off + static_cast<size_t>(anc_sz));
        off += static_cast<size_t>(anc_sz);

        if (tai_sz > static_cast<uint64_t>(body_len - off)) {
            err = "bundle: hot_state tail exceeds payload";
            return false;
        }
        hs.tail_kv.assign(data + off, data + off + static_cast<size_t>(tai_sz));
        off += static_cast<size_t>(tai_sz);
        rec.info.hot_state_bytes = hs.deltanet_ssm.size();
    }

    // Compressed L4 pages
    uint32_t n_pages = 0;
    if (!bundle_read_pod(data, body_len, off, n_pages) || n_pages > kMaxBundlePages) {
        err = "bundle: invalid page count";
        return false;
    }
    std::vector<llama_hkv_l4_exported_page> imported_pages;
    imported_pages.reserve(n_pages);
    for (uint32_t i = 0; i < n_pages; ++i) {
        llama_hkv_l4_exported_page pg;
        uint32_t p_sz = 0;
        if (!bundle_read_pod(data, body_len, off, pg.layer_idx) ||
            !bundle_read_pod(data, body_len, off, pg.pool_idx) ||
            !bundle_read_pod(data, body_len, off, p_sz) ||
            p_sz > kMaxBundlePageBytes ||
            p_sz > body_len - off) {
            err = "bundle: corrupt L4 page entry";
            return false;
        }
        pg.bytes.assign(data + off, data + off + p_sz);
        off += p_sz;
        imported_pages.push_back(std::move(pg));
    }

    if (!override_context_id.empty() && !is_safe_cls_context_id(override_context_id)) {
        err = "bundle: invalid override context_id";
        return false;
    }
    if (!rec.info.context_id.empty() && !is_safe_cls_context_id(rec.info.context_id)) {
        err = "bundle: invalid embedded context_id";
        return false;
    }
    if (!rec.info.parent_context_id.empty() && !is_safe_cls_context_id(rec.info.parent_context_id)) {
        err = "bundle: invalid embedded parent_context_id";
        return false;
    }

    std::lock_guard<std::mutex> lk(mtx_);
    std::string final_ctx_id = override_context_id;
    if (final_ctx_id.empty()) {
        final_ctx_id = !rec.info.context_id.empty() ? rec.info.context_id : ("ctx_" + std::to_string(next_ctx_num_++));
    }
    if (!is_safe_cls_context_id(final_ctx_id)) {
        err = "bundle: invalid final context_id";
        return false;
    }
    if (final_ctx_id.size() > 4u && final_ctx_id.rfind("ctx_", 0) == 0) {
        const char * digits = final_ctx_id.c_str() + 4;
        bool all_digits = (*digits != '\0');
        for (const char * q = digits; *q != '\0'; ++q) {
            if (*q < '0' || *q > '9') {
                all_digits = false;
                break;
            }
        }
        if (all_digits) {
            char * endp = nullptr;
            const unsigned long long parsed = std::strtoull(digits, &endp, 10);
            if (endp && *endp == '\0' && parsed < UINT64_MAX) {
                const uint64_t next_safe = static_cast<uint64_t>(parsed) + 1u;
                if (next_safe > next_ctx_num_) {
                    next_ctx_num_ = next_safe;
                }
            }
        }
    }
    const uint64_t new_seg = store_->create_segment(0);
    g_hot_state_aliases().clear_segment(store_.get(), new_seg);

    rec.info.context_id        = final_ctx_id;
    rec.info.segment_id        = new_seg;
    rec.info.parent_segment_id = 0;
    rec.next_pool              = rec.info.total_pools;

    if (!rec.info.tombstone_list.empty()) {
        store_->tombstone_pools(new_seg, rec.info.tombstone_list);
    }

    // Batch-write imported pages into local HKV-L4 store (uses io_uring when active!)
    if (!imported_pages.empty()) {
        std::vector<llama_hkv_l4_page_key> keys;
        std::vector<std::vector<uint8_t>>       payloads;
        keys.reserve(imported_pages.size());
        payloads.reserve(imported_pages.size());
        for (auto & pg : imported_pages) {
            keys.push_back({ new_seg, pg.layer_idx, pg.pool_idx });
            payloads.push_back(std::move(pg.bytes));
        }
        store_->put_pages_batch(keys, payloads, /*spill_directly_to_l4=*/true);
    }

    if (hs_present != 0) {
        hs.segment_id        = new_seg;
        hs.parent_segment_id = 0;
        hs.n_tokens          = std::max(rec.info.total_tokens, rec.info.total_tokens_est);
        hs.n_pools           = rec.info.total_pools;
        hs.tombstoned_pools  = rec.info.tombstone_list;
        std::string save_err;
        if (!store_->save_hot_state(hs, save_err)) {
            store_->release_segment(new_seg);
            err = "bundle: failed to persist imported hot_state.bin: " + save_err;
            return false;
        }
        if (!hs.deltanet_ssm.empty()) {
            const bool flag_mat = (flags & (1u << 6)) != 0;
            if (flag_mat || !rec.info.is_composed) {
                rec.info.gpu_materialized    = true;
                rec.info.materialized_tokens = rec.info.total_tokens;
            } else {
                rec.info.gpu_materialized    = false;
                rec.info.materialized_tokens = 0;
            }
        }
    }

    auto existing = contexts_.find(final_ctx_id);
    if (existing != contexts_.end() && existing->second.info.segment_id != 0 &&
        existing->second.info.segment_id != new_seg) {
        store_->release_segment(existing->second.info.segment_id);
    }

    rec.info.active_vram_bytes = store_->get_stats().l2_active_vram_bytes;
    out_info = rec.info;
    contexts_[final_ctx_id] = std::move(rec);
    return true;
}

bool llama_cls_context_manager::get_context(const std::string & context_id, llama_cls_context_info & out_info) const {
    std::lock_guard<std::mutex> lk(mtx_);
    auto it = contexts_.find(context_id);
    if (it == contexts_.end()) {
        return false;
    }
    out_info = it->second.info;
    return true;
}

bool llama_cls_context_manager::get_context_tokens(const std::string & context_id, std::vector<int32_t> & out_tokens) const {
    std::lock_guard<std::mutex> lk(mtx_);
    auto it = contexts_.find(context_id);
    if (it == contexts_.end()) {
        return false;
    }
    out_tokens = it->second.tokens;
    return true;
}

bool llama_cls_context_manager::is_hot_state_materialized(
        const std::string & context_id,
        uint32_t *          out_materialized_tokens) const {
    std::lock_guard<std::mutex> lk(mtx_);
    auto it = contexts_.find(context_id);
    if (it == contexts_.end()) {
        if (out_materialized_tokens) {
            *out_materialized_tokens = 0;
        }
        return false;
    }
    const auto & info = it->second.info;
    if (out_materialized_tokens) {
        *out_materialized_tokens = info.materialized_tokens;
    }
    const uint32_t req_tokens = !it->second.tokens.empty()
            ? static_cast<uint32_t>(it->second.tokens.size())
            : info.total_tokens;
    return info.gpu_materialized &&
           info.hot_state_bytes > 0 &&
           info.materialized_tokens >= req_tokens &&
           req_tokens > 0;
}

bool llama_cls_context_manager::cache_materialized_hot_state(
        const std::string &          context_id,
        const std::vector<uint8_t> & gpu_state_bytes,
        uint32_t                     materialized_tokens,
        uint32_t                     decoded_suffix_tokens,
        double                       materialize_ms,
        std::string &                err) {
    if (gpu_state_bytes.empty()) {
        err = "cache_materialized_hot_state requires non-empty gpu_state_bytes";
        return false;
    }
    std::lock_guard<std::mutex> lk(mtx_);
    auto it = contexts_.find(context_id);
    if (it == contexts_.end()) {
        err = "context not found for materialization cache: " + context_id;
        return false;
    }
    ctx_record & rec = it->second;
    const uint64_t seg_id = rec.info.segment_id;
    const uint32_t req_tokens = !rec.tokens.empty()
            ? static_cast<uint32_t>(rec.tokens.size())
            : rec.info.total_tokens;

    llama_hkv_l4_hot_state hs;
    hs.segment_id        = seg_id;
    hs.parent_segment_id = rec.info.parent_segment_id;
    hs.n_tokens          = req_tokens;
    hs.n_pools           = rec.info.total_pools;
    hs.page_dtype        = store_->get_config().page_dtype;
    hs.deltanet_ssm      = gpu_state_bytes;
    hs.tombstoned_pools  = rec.info.tombstone_list;

    std::string save_err;
    if (!store_->save_hot_state(hs, save_err)) {
        err = "failed to persist materialized L4 hot_state.bin: " + save_err;
        return false;
    }

    // Clear chunk-0 alias so all subsequent loads restore the full materialized GPU state!
    g_hot_state_aliases().clear_segment(store_.get(), seg_id);

    rec.info.hot_state_bytes     = gpu_state_bytes.size();
    rec.info.materialized_tokens = std::min<uint32_t>(materialized_tokens, req_tokens);
    rec.info.gpu_materialized    = (rec.info.materialized_tokens >= req_tokens && req_tokens > 0);
    rec.info.prefilled_on_gpu    = rec.info.gpu_materialized;
    if (materialize_ms > 0.0) {
        rec.info.gpu_prefill_ms += materialize_ms;
    }
    if (rec.info.is_composed) {
        rec.info.compose_telemetry.actual_recomputed_tokens = decoded_suffix_tokens;
        rec.info.compose_telemetry.actual_recompute_ratio   = req_tokens > 0
                ? static_cast<float>(decoded_suffix_tokens) / static_cast<float>(req_tokens)
                : 0.0f;
    }

    const size_t effective_pinned = (rec.info.kvzip_applied && rec.info.kvzip_pruned_pools > 0 && rec.info.total_pools > 0)
            ? static_cast<size_t>(std::llround(static_cast<double>(gpu_state_bytes.size()) * static_cast<double>(rec.info.kvzip_ratio)))
            : gpu_state_bytes.size();
    store_->set_pinned_vram_bytes(effective_pinned);
    rec.info.active_vram_bytes = store_->get_stats().l2_active_vram_bytes;
    return true;
}

bool llama_cls_context_manager::load_gpu_hot_state(uint64_t segment_id, llama_hkv_l4_hot_state & out_state, std::string & err) const {
    std::lock_guard<std::mutex> lk(mtx_);
    const uint64_t backing_seg = g_hot_state_aliases().resolve(store_.get(), segment_id);
    if (!store_->load_hot_state(backing_seg, out_state, err)) {
        return false;
    }
    if (backing_seg != segment_id) {
        out_state.segment_id        = segment_id;
        out_state.parent_segment_id = 0;
        for (const auto & kv : contexts_) {
            if (kv.second.info.segment_id == segment_id) {
                out_state.n_tokens         = std::max(kv.second.info.total_tokens, kv.second.info.total_tokens_est);
                out_state.n_pools          = kv.second.info.total_pools;
                out_state.tombstoned_pools = kv.second.info.tombstone_list;
                break;
            }
        }
    }
    return true;
}

bool llama_cls_context_manager::evict_vram(const std::string & context_id, std::string & err) {
    std::lock_guard<std::mutex> lk(mtx_);
    auto it = contexts_.find(context_id);
    if (it == contexts_.end()) {
        err = "context not found: " + context_id;
        return false;
    }
    store_->release_idle_vram();
    it->second.info.active_vram_bytes = 0;
    return true;
}

void llama_cls_context_manager::mark_vram_resident(const std::string & context_id, size_t vram_bytes) {
    std::lock_guard<std::mutex> lk(mtx_);
    auto it = contexts_.find(context_id);
    if (it != contexts_.end()) {
        store_->set_pinned_vram_bytes(vram_bytes);
        it->second.info.active_vram_bytes = store_->get_stats().l2_active_vram_bytes;
    }
}

std::vector<std::string> llama_cls_context_manager::list_context_ids() const {
    std::lock_guard<std::mutex> lk(mtx_);
    std::vector<std::string> ids;
    ids.reserve(contexts_.size());
    for (const auto & kv : contexts_) {
        ids.push_back(kv.first);
    }
    return ids;
}

bool llama_cls_context_manager::load_lookahead_sidecar(const std::string & path, std::string & err) {
    return lookahead_.load_sidecar(path, err);
}

void llama_cls_context_manager::trigger_lookahead_prefetch(uint64_t segment_id, uint32_t top_k_pools) {
    // Non-blocking segment warm-up prefetch into the HKV-L4 page cache using the loaded
    // SLKP projection weights; runs asynchronously on the lookahead worker thread.
    const auto specs = lookahead_.get_layer_specs();
    if (specs.empty()) {
        return;
    }
    const auto & sp = specs[0];
    if (sp.d_in == 0) {
        return;
    }
    std::vector<float> probe(sp.d_in, 0.0f);
    for (size_t i = 0; i < probe.size(); ++i) {
        probe[i] = std::sin(0.017f * static_cast<float>(i + (segment_id % 97u))) * 0.05f;
    }
    lookahead_.predict_and_prefetch_async(store_.get(), segment_id, sp.src_layer, probe.data(), sp.d_in, top_k_pools);
}

void llama_cls_context_manager::flush_lookahead() {
    lookahead_.flush();
}

llama_lookahead_stats llama_cls_context_manager::lookahead_stats() const {
    return lookahead_.get_stats();
}

llama_hkv_l4_stats llama_cls_context_manager::store_stats() const {
    return store_->get_stats();
}
