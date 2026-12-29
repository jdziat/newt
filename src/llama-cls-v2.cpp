#include "llama-cls-v2.h"

#include "ggml.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

namespace {

constexpr uint32_t kSlkpMagic   = 0x504B4C53u; // "SLKP"
constexpr uint32_t kSlkpVersion = 1u;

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
    : store_(std::make_unique<llama_hkv_l4_store>(store_cfg)) {}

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

void llama_cls_context_manager::ingest_file_into_store_locked(
        uint64_t                   segment_id,
        const std::string &        path,
        const std::string &        content,
        uint32_t &                 next_pool,
        llama_cls_file_span & out_span) {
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
    const std::string ctx_id = "ctx_" + std::to_string(next_ctx_num_++);

    ctx_record rec;
    rec.info.context_id      = ctx_id;
    rec.info.segment_id      = seg_id;
    rec.info.compacted_noise = compact_noise;
    rec.info.deltanet_primed = prime_deltanet;
    rec.next_pool            = 0;

    if (prime_deltanet) {
        // Reserve pool 0 for the 64-token DeltaNet static prefix primer
        llama_cls_file_span primer_span;
        ingest_file_into_store_locked(seg_id, "__deltanet_primer_64__",
                llama_deltanet_static_prefix_64(), rec.next_pool, primer_span);
        rec.info.total_tokens_est += 64;
    }

    for (const auto & f : files) {
        std::string body = f.content;
        if (compact_noise) {
            body = llama_ambient_noise_compact(body).compacted;
        }
        llama_cls_file_span sp;
        ingest_file_into_store_locked(seg_id, f.path, body, rec.next_pool, sp);
        rec.info.total_tokens_est += sp.token_est;
        rec.info.files.push_back(std::move(sp));
    }

    rec.info.total_pools      = rec.next_pool;
    rec.info.live_pools       = rec.next_pool;
    rec.info.tombstoned_pools = 0;

    // Persist single-read hot_state.bin snapshot when L4 persistence is configured
    if (!store_->get_config().l4_dir.empty()) {
        llama_hkv_l4_hot_state hs;
        hs.segment_id = seg_id;
        hs.n_tokens   = rec.info.total_tokens_est;
        hs.n_pools    = rec.info.total_pools;
        hs.page_dtype = store_->get_config().page_dtype;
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
    rec.info.kpool_size       = eff_kpool;
    rec.info.native_kpool     = native_kpool;
    rec.info.prefilled_on_gpu = true;
    rec.info.compacted_noise  = compact_noise;
    rec.info.deltanet_primed  = prime_deltanet;
    rec.info.hot_state_bytes  = gpu_state_bytes.size();
    rec.info.gpu_prefill_ms   = gpu_prefill_ms;
    rec.info.mode             = native_kpool ? "native_qsa_kpool" : "universal_fallback";
    rec.info.files            = spans;
    rec.next_pool             = total_pools;
    rec.tokens                = all_tokens;

    // Populate DC-Box index + L2/L3/L4 pages for each pool so DC-Box pruning & SLKP lookahead operate live
    const auto slkp_specs = lookahead_.get_layer_specs();
    const uint32_t idx_layer = slkp_specs.empty() ? 0u : slkp_specs[0].dst_layer;
    const uint32_t idx_dim   = (slkp_specs.empty() || slkp_specs[0].d_q == 0) ? 64u : slkp_specs[0].d_q;
    std::vector<float> sig(idx_dim, 0.0f);
    for (uint32_t p = 0; p < total_pools; ++p) {
        std::string tok_chunk;
        const size_t t0 = (size_t) p * eff_kpool;
        const size_t t1 = std::min(all_tokens.size(), t0 + eff_kpool);
        tok_chunk.reserve((t1 - t0) * 6u);
        for (size_t ti = t0; ti < t1; ++ti) {
            tok_chunk += std::to_string(all_tokens[ti]);
            tok_chunk.push_back(',');
        }
        compute_chunk_signature(tok_chunk, idx_dim, sig);
        store_->update_dc_box(seg_id, idx_layer, p, sig.data(), idx_dim);
        std::vector<uint8_t> page_bytes;
        llama_hkv_l4_store::encode_q8_0(sig.data(), sig.size(), page_bytes);
        store_->put_page({ seg_id, idx_layer, p }, page_bytes.data(), page_bytes.size());
    }

    // Persist real GPU KV + DeltaNet/SSM + QSA indexer snapshot to contiguous 4 KiB-aligned L4 hot_state.bin
    llama_hkv_l4_hot_state hs;
    hs.segment_id   = seg_id;
    hs.n_tokens     = rec.info.total_tokens;
    hs.n_pools      = rec.info.total_pools;
    hs.page_dtype   = store_->get_config().page_dtype;
    hs.deltanet_ssm = gpu_state_bytes;
    std::string save_err;
    if (!store_->save_hot_state(hs, save_err)) {
        err = "failed to persist L4 hot_state.bin: " + save_err;
        return false;
    }

    store_->set_pinned_vram_bytes(gpu_state_bytes.size());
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
    for (uint32_t p = p_start; p < total_pools; ++p) {
        std::string tok_chunk;
        const size_t t0 = (size_t) p * eff_kpool;
        const size_t t1 = std::min(child_tokens.size(), t0 + eff_kpool);
        tok_chunk.reserve((t1 - t0) * 6u);
        for (size_t ti = t0; ti < t1; ++ti) {
            tok_chunk += std::to_string(child_tokens[ti]);
            tok_chunk.push_back(',');
        }
        compute_chunk_signature(tok_chunk, idx_dim, sig);
        store_->update_dc_box(child_seg, idx_layer, p, sig.data(), idx_dim);
        std::vector<uint8_t> page_bytes;
        llama_hkv_l4_store::encode_q8_0(sig.data(), sig.size(), page_bytes);
        store_->put_page({ child_seg, idx_layer, p }, page_bytes.data(), page_bytes.size());
    }

    ctx_record child;
    child.info.context_id        = child_ctx_id;
    child.info.parent_context_id = parent_context_id;
    child.info.segment_id        = child_seg;
    child.info.parent_segment_id = parent.info.segment_id;
    child.info.compacted_noise   = compact_noise;
    child.info.deltanet_primed   = parent.info.deltanet_primed;
    child.info.kpool_size        = eff_kpool;
    child.info.native_kpool      = native_kpool;
    child.info.prefilled_on_gpu  = true;
    child.info.hot_state_bytes   = gpu_state_bytes.size();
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

bool llama_cls_context_manager::load_gpu_hot_state(uint64_t segment_id, llama_hkv_l4_hot_state & out_state, std::string & err) const {
    std::lock_guard<std::mutex> lk(mtx_);
    return store_->load_hot_state(segment_id, out_state, err);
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
