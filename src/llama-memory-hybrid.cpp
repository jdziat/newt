#include "llama-memory-hybrid.h"

#include "llama-impl.h"
#include "llama-io.h"
#include "llama-model.h"
#include "llama-context.h"

#include "ggml-backend.h"

#include <cstring>
#include <stdexcept>

namespace {

static constexpr uint32_t kHybridSqEnvelopeVersion = 1u;

template <typename T>
static inline void sq_append_pod(std::vector<uint8_t> & buf, const T & v) {
    const auto * p = reinterpret_cast<const uint8_t *>(&v);
    buf.insert(buf.end(), p, p + sizeof(T));
}

template <typename T>
static inline bool sq_read_pod(const uint8_t * data, size_t len, size_t & off, T & out) {
    if (off > len || sizeof(T) > len - off) return false;
    std::memcpy(&out, data + off, sizeof(T));
    off += sizeof(T);
    return true;
}

// Infers (H, K, V) for encoding only; H, K, V are stored explicitly inside the
// serialized SLSQ header so decode never re-infers them.
static bool infer_gdn_state_shape(
        const llama_hparams & hparams,
        size_t                n_floats,
        uint32_t &            out_H,
        uint32_t &            out_K,
        uint32_t &            out_V) {
    if (hparams.ssm_d_state > 0) {
        const uint32_t d = hparams.ssm_d_state;
        const size_t kv = static_cast<size_t>(d) * d;
        if (kv > 0 && (n_floats % kv) == 0) {
            out_K = d;
            out_V = d;
            out_H = static_cast<uint32_t>(n_floats / kv);
            return static_cast<size_t>(out_H) * out_K * out_V == n_floats;
        }
    }
    for (uint32_t d : { 128u, 64u, 32u, 16u }) {
        const size_t kv = static_cast<size_t>(d) * d;
        if ((n_floats % kv) == 0) {
            out_K = d;
            out_V = d;
            out_H = static_cast<uint32_t>(n_floats / kv);
            return static_cast<size_t>(out_H) * out_K * out_V == n_floats;
        }
    }
    for (uint32_t v : { 64u, 16u }) {
        if (n_floats >= v && (n_floats % v) == 0) {
            out_V = v;
            out_K = static_cast<uint32_t>(n_floats / v);
            out_H = 1u;
            return static_cast<size_t>(out_H) * out_K * out_V == n_floats;
        }
    }
    return false;
}

// Captures metadata bytes and tensor chunks from mem_recr->state_write(),
// compressing F32 recurrent state S tensors (cache_s_l*) with StateQuant.
class statequant_recr_io_writer : public llama_io_write_i {
public:
    statequant_recr_io_writer(
            const llama_hparams &                hparams,
            const llama_statequant_config & cfg)
        : hparams_(hparams), cfg_(cfg) {}

    void write(const void * src, size_t size) override {
        const auto * p = static_cast<const uint8_t *>(src);
        meta_bytes_.insert(meta_bytes_.end(), p, p + size);
        written_ += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        written_ += size;
        tensor_chunk chunk;
        chunk.raw_bytes = size;

        const bool is_s_f32 = tensor != nullptr &&
                              tensor->type == GGML_TYPE_F32 &&
                              std::strncmp(tensor->name, "cache_s_l", 9) == 0 &&
                              size >= 64u * sizeof(float) &&
                              (size % sizeof(float)) == 0;

        if (is_s_f32) {
            const size_t n_floats = size / sizeof(float);
            std::vector<float> host_f32(n_floats);
            if (tensor->buffer != nullptr) {
                ggml_backend_tensor_get(tensor, host_f32.data(), offset, size);
            } else if (tensor->data != nullptr) {
                std::memcpy(host_f32.data(), static_cast<const uint8_t *>(tensor->data) + offset, size);
            } else {
                throw std::runtime_error("statequant: cannot serialize tensor with null backing storage");
            }

            uint32_t H = 1, K = 1, V = 1;
            llama_statequant_state sq_st;
            std::vector<uint8_t> sq_blob;
            if (infer_gdn_state_shape(hparams_, n_floats, H, K, V) &&
                llama_statequant_encode(host_f32.data(), H, K, V, nullptr, cfg_, sq_st) &&
                llama_statequant_serialize(sq_st, sq_blob) &&
                sq_blob.size() < size) {
                chunk.compressed = 1;
                chunk.payload    = std::move(sq_blob);
                const auto st    = llama_statequant_get_stats(sq_st);
                raw_s_bytes_        += size;
                compressed_s_bytes_ += chunk.payload.size();
                total_heads_        += st.total_heads;
                promoted_heads_     += st.promoted_fp16_heads;
                chunks_.push_back(std::move(chunk));
                return;
            }
        }

        // Raw fallback for conv state (cache_r_l*), PLE, replay buffers, or tiny tensors
        chunk.compressed = 0;
        chunk.payload.resize(size);
        if (size > 0 && tensor != nullptr) {
            if (tensor->buffer != nullptr) {
                ggml_backend_tensor_get(tensor, chunk.payload.data(), offset, size);
            } else if (tensor->data != nullptr) {
                std::memcpy(chunk.payload.data(), static_cast<const uint8_t *>(tensor->data) + offset, size);
            } else {
                throw std::runtime_error("statequant: cannot serialize tensor with null backing storage");
            }
        }
        chunks_.push_back(std::move(chunk));
    }

    size_t n_bytes() override { return written_; }

    struct tensor_chunk {
        uint8_t              compressed = 0;
        uint64_t             raw_bytes  = 0;
        std::vector<uint8_t> payload;
    };

    const std::vector<uint8_t> &      meta_bytes() const { return meta_bytes_; }
    const std::vector<tensor_chunk> & chunks()     const { return chunks_; }
    uint64_t raw_s_bytes()        const { return raw_s_bytes_; }
    uint64_t compressed_s_bytes() const { return compressed_s_bytes_; }
    uint32_t total_heads()        const { return total_heads_; }
    uint32_t promoted_heads()     const { return promoted_heads_; }

private:
    const llama_hparams &                hparams_;
    const llama_statequant_config & cfg_;
    std::vector<uint8_t>                 meta_bytes_;
    std::vector<tensor_chunk>            chunks_;
    size_t                               written_            = 0;
    uint64_t                             raw_s_bytes_        = 0;
    uint64_t                             compressed_s_bytes_ = 0;
    uint32_t                             total_heads_        = 0;
    uint32_t                             promoted_heads_     = 0;
};

class statequant_recr_io_reader : public llama_io_read_i {
public:
    statequant_recr_io_reader(
            std::vector<uint8_t> &&                                   meta,
            std::vector<statequant_recr_io_writer::tensor_chunk> &&   chunks)
        : meta_(std::move(meta)), chunks_(std::move(chunks)) {}

    void read(void * dst, size_t size) override {
        if (meta_off_ + size > meta_.size()) {
            throw std::runtime_error("statequant: unexpected EOF in recurrent metadata");
        }
        if (size > 0) {
            std::memcpy(dst, meta_.data() + meta_off_, size);
        }
        meta_off_ += size;
        read_total_ += size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (chunk_idx_ >= chunks_.size()) {
            throw std::runtime_error("statequant: missing tensor chunk in recurrent state");
        }
        const auto & ch = chunks_[chunk_idx_++];
        if (ch.raw_bytes != size) {
            throw std::runtime_error("statequant: recurrent tensor chunk size mismatch");
        }
        read_total_ += size;

        if (ch.compressed) {
            llama_statequant_state sq_st;
            if (!llama_statequant_deserialize(ch.payload.data(), ch.payload.size(), sq_st)) {
                throw std::runtime_error("statequant: corrupt SLSQ tensor payload");
            }
            const size_t expected = static_cast<size_t>(sq_st.H) * sq_st.K * sq_st.V * sizeof(float);
            if (expected != size) {
                throw std::runtime_error("statequant: decoded tensor size mismatch");
            }
            std::vector<float> dec(expected / sizeof(float));
            if (!llama_statequant_decode(sq_st, dec.data())) {
                throw std::runtime_error("statequant: failed to decode SLSQ tensor payload");
            }
            if (tensor != nullptr) {
                if (tensor->buffer != nullptr) {
                    ggml_backend_tensor_set(tensor, dec.data(), offset, size);
                } else if (tensor->data != nullptr) {
                    std::memcpy(static_cast<uint8_t *>(tensor->data) + offset, dec.data(), size);
                }
            }
            ++decompressed_chunks_;
        } else {
            if (ch.payload.size() != size) {
                throw std::runtime_error("statequant: raw tensor chunk size mismatch");
            }
            if (size > 0 && tensor != nullptr) {
                if (tensor->buffer != nullptr) {
                    ggml_backend_tensor_set(tensor, ch.payload.data(), offset, size);
                } else if (tensor->data != nullptr) {
                    std::memcpy(static_cast<uint8_t *>(tensor->data) + offset, ch.payload.data(), size);
                }
            }
        }
    }

    size_t   n_bytes() override { return read_total_; }
    uint64_t decompressed_chunks() const { return decompressed_chunks_; }

private:
    std::vector<uint8_t>                                 meta_;
    std::vector<statequant_recr_io_writer::tensor_chunk> chunks_;
    size_t                                               meta_off_            = 0;
    size_t                                               chunk_idx_           = 0;
    size_t                                               read_total_          = 0;
    uint64_t                                             decompressed_chunks_ = 0;
};

// Replays a peeked uint32_t prefix seamlessly for legacy uncompressed recurrent state streams.
class prepend_u32_io_reader : public llama_io_read_i {
public:
    prepend_u32_io_reader(llama_io_read_i & inner, uint32_t first_u32)
        : inner_(inner) {
        std::memcpy(prefix_, &first_u32, sizeof(first_u32));
    }

    void read(void * dst, size_t size) override {
        auto * out = static_cast<uint8_t *>(dst);
        size_t rem = size;
        if (prefix_off_ < sizeof(prefix_)) {
            const size_t take = std::min(rem, sizeof(prefix_) - prefix_off_);
            std::memcpy(out, prefix_ + prefix_off_, take);
            prefix_off_ += take;
            out         += take;
            rem         -= take;
        }
        if (rem > 0) {
            inner_.read(out, rem);
        }
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        inner_.read_tensor(tensor, offset, size);
    }

    void discard() override { inner_.discard(); }

    size_t n_bytes() override { return inner_.n_bytes(); }

private:
    llama_io_read_i & inner_;
    uint8_t           prefix_[4] = {};
    size_t            prefix_off_ = 0;
};

} // namespace

//
// llama_memory_hybrid
//

llama_memory_hybrid::llama_memory_hybrid(
        const llama_model & model,
                     bool   no_alloc,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   rs_replay,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr,
                 uint32_t   n_spec,
    const llama_kv_compress_params * kv_compress) :
    hparams(model.hparams),
    mem_attn(new llama_kv_cache(
        model,
        no_alloc,
        model.hparams,
        type_k,
        type_v,
        v_trans,
        offload,
        unified,
        kv_size,
        n_seq_max,
        n_swa,
        swa_type,
        nullptr,
        filter_attn == nullptr ?
            [&](int32_t il) { return !hparams.is_recr(il); }
            : filter_attn,
        nullptr,
        nullptr,
        "",
        false,
        kv_compress
    )),
    mem_recr(new llama_memory_recurrent(
        model,
        no_alloc,
        type_r,
        type_s,
        offload,
        rs_size,
        n_seq_max,
        n_rs_seq,
        rs_replay,
        filter_recr == nullptr ?
            [&](int32_t il) { return hparams.is_recr(il); }
            : filter_recr,
        n_spec
    )),
    sq_cfg(llama_statequant_config_from_env()) {
    sq_telemetry.mode = sq_cfg.mode;
    if (sq_cfg.mode != LLAMA_STATEQUANT_OFF) {
        LLAMA_LOG_INFO("%s: StateQuant enabled (mode=%s, outlier_k=%u, promote_decay=%.4f, leap_W=%u, comp=%u)\n",
                       __func__,
                       llama_statequant_mode_name(sq_cfg.mode),
                       sq_cfg.damp_outlier_k,
                       sq_cfg.damp_promote_decay_thresh,
                       sq_cfg.leap_window_size,
                       sq_cfg.leap_compensator_slots);
    }
}

llama_memory_context_ptr llama_memory_hybrid::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    do {
        balloc.split_reset();

        // follow the recurrent pattern for creating the ubatch splits
        std::vector<llama_ubatch> ubatches;

        while (true) {
            llama_ubatch ubatch;

            if (embd_all) {
                // if all tokens are output, split by sequence
                ubatch = balloc.split_seq(n_ubatch);
            } else {
                // Use non-sequential split when KV cache is unified (needed for hellaswag/winogrande/multiple-choice)
                const bool unified = (mem_attn->get_n_stream() == 1);

                // [TAG_RECURRENT_ROLLBACK_SPLITS]
                // the trailing (1 + n_rs_seq) tokens of each seq must stay in the same ubatch
                //   so that the rollback snapshots remain valid
                const uint32_t n_rs_seq = mem_recr->n_rs_seq;

                ubatch = balloc.split_equal(n_ubatch, !unified, n_rs_seq > 0 ? n_rs_seq + 1 : 0);
            }

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        // prepare the recurrent batches first
        if (!mem_recr->prepare(ubatches)) {
            // TODO: will the recurrent cache be in an undefined context at this point?
            LLAMA_LOG_ERROR("%s: failed to prepare recurrent ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // prepare the attention cache
        auto heads_attn = mem_attn->prepare(ubatches);
        if (heads_attn.empty()) {
            LLAMA_LOG_ERROR("%s: failed to prepare attention ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        return std::make_unique<llama_memory_hybrid_context>(
                this, std::move(heads_attn), std::move(ubatches));
    } while(false);

    return std::make_unique<llama_memory_hybrid_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_memory_hybrid::init_full() {
    return std::make_unique<llama_memory_hybrid_context>(this);
}

llama_memory_context_ptr llama_memory_hybrid::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_memory_hybrid_context>(this, lctx, optimize);
}

bool llama_memory_hybrid::get_can_shift() const {
    // Shifting is trivially supported for recurrent
    return mem_attn->get_can_shift();
}

void llama_memory_hybrid::clear(bool data) {
    mem_attn->clear(data);
    mem_recr->clear(data);
}

bool llama_memory_hybrid::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // Try removing from the recurrent cache first since it may fail. If it does
    // fail, the cache will not have been mutated.
    if (!mem_recr->seq_rm(seq_id, p0, p1)) {
        return false;
    }
    return mem_attn->seq_rm(seq_id, p0, p1);
}

void llama_memory_hybrid::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    mem_attn->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    mem_recr->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

bool llama_memory_hybrid::seq_cp_prefix(llama_seq_id src, llama_seq_id dst, llama_pos p) {
    if (src == dst || src < 0 || dst < 0 || (uint32_t) src >= mem_recr->size || (uint32_t) dst >= mem_recr->size) {
        return false;
    }
    if (mem_attn->seq_pos_max(dst) >= 0 || mem_recr->seq_pos_max(dst) >= 0) {
        return false;
    }
    const llama_pos pa = mem_attn->seq_pos_max(src);
    if (pa < 0 || mem_attn->seq_pos_min(src) != 0 || mem_recr->seq_pos_max(src) != pa || p != pa + 1) {
        return false;
    }
    seq_cp(src, dst, -1, -1);
    return true;
}

void llama_memory_hybrid::seq_keep(llama_seq_id seq_id) {
    mem_attn->seq_keep(seq_id);
    mem_recr->seq_keep(seq_id);
}

void llama_memory_hybrid::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    if (!mem_attn->get_can_shift()) {
        // e.g. glm-dsa: positions are cell indices of the DSA cache. A refused no-op (callers must check can_shift) instead of the
        // K-shift abort the cache would hit at the next update
        LLAMA_LOG_ERROR("%s: this model's memory does not support position shifts (context shift); request ignored\n", __func__);
        return;
    }
    mem_attn->seq_add(seq_id, p0, p1, shift);
    mem_recr->seq_add(seq_id, p0, p1, shift);
}

void llama_memory_hybrid::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    if (!mem_attn->get_can_shift()) {
        LLAMA_LOG_ERROR("%s: this model's memory does not support position shifts (context shift); request ignored\n", __func__);
        return;
    }
    mem_attn->seq_div(seq_id, p0, p1, d);
    mem_recr->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_hybrid::seq_pos_min(llama_seq_id seq_id) const {
    // the min of the total cache is the max of the two caches' min values
    return std::max(mem_attn->seq_pos_min(seq_id), mem_recr->seq_pos_min(seq_id));
}

llama_pos llama_memory_hybrid::seq_pos_max(llama_seq_id seq_id) const {
    // the max of the total cache is the min of the two caches' max values
    return std::min(mem_attn->seq_pos_max(seq_id), mem_recr->seq_pos_max(seq_id));
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = mem_attn->memory_breakdown();
    for (const auto & buft_size : mem_recr->memory_breakdown()) {
        mb[buft_size.first] += buft_size.second;
    }
    return mb;
}

void llama_memory_hybrid::set_statequant_config(const llama_statequant_config & cfg) {
    sq_cfg            = cfg;
    sq_telemetry.mode = cfg.mode;
}

bool llama_memory_hybrid::statequant_wrap_recr_write(
        const llama_hparams &                           hparams,
        const llama_statequant_config &            cfg,
        llama_io_write_i &                              dst_io,
        const std::function<void(llama_io_write_i &)> & write_fn,
        statequant_telemetry *                          telemetry_opt) {
    statequant_recr_io_writer capture(hparams, cfg);
    write_fn(capture);

    std::vector<uint8_t> body;
    const uint64_t meta_sz   = capture.meta_bytes().size();
    const uint32_t n_chunks  = static_cast<uint32_t>(capture.chunks().size());
    body.reserve(meta_sz + 1024u);

    sq_append_pod(body, meta_sz);
    if (meta_sz > 0) {
        body.insert(body.end(), capture.meta_bytes().begin(), capture.meta_bytes().end());
    }
    sq_append_pod(body, n_chunks);
    for (const auto & ch : capture.chunks()) {
        sq_append_pod(body, ch.compressed);
        sq_append_pod(body, ch.raw_bytes);
        const uint64_t psz = ch.payload.size();
        sq_append_pod(body, psz);
        if (psz > 0) {
            body.insert(body.end(), ch.payload.begin(), ch.payload.end());
        }
    }

    const uint32_t magic    = LLAMA_STATEQUANT_MAGIC;
    const uint32_t version  = kHybridSqEnvelopeVersion;
    const uint32_t mode_u32 = static_cast<uint32_t>(cfg.mode);
    const uint64_t body_sz  = body.size();
    const uint32_t crc32    = llama_statequant_crc32(body.data(), body.size());

    dst_io.write(&magic,    sizeof(magic));
    dst_io.write(&version,  sizeof(version));
    dst_io.write(&mode_u32, sizeof(mode_u32));
    dst_io.write(&body_sz,  sizeof(body_sz));
    if (body_sz > 0) {
        dst_io.write(body.data(), body.size());
    }
    dst_io.write(&crc32,    sizeof(crc32));

    if (telemetry_opt && capture.raw_s_bytes() > 0) {
        telemetry_opt->mode                     = cfg.mode;
        telemetry_opt->states_compressed       += 1;
        telemetry_opt->raw_bytes_total         += capture.raw_s_bytes();
        telemetry_opt->compressed_bytes_total  += capture.compressed_s_bytes();
        if (capture.raw_s_bytes() > capture.compressed_s_bytes()) {
            telemetry_opt->bytes_saved_total += (capture.raw_s_bytes() - capture.compressed_s_bytes());
        }
        telemetry_opt->last_total_heads         = capture.total_heads();
        telemetry_opt->last_promoted_fp16_heads = capture.promoted_heads();
        telemetry_opt->last_compression_ratio   = (capture.compressed_s_bytes() > 0)
                ? static_cast<double>(capture.raw_s_bytes()) / static_cast<double>(capture.compressed_s_bytes())
                : 1.0;
    }
    return true;
}

bool llama_memory_hybrid::statequant_wrap_recr_read(
        llama_io_read_i &                              src_io,
        const std::function<void(llama_io_read_i &)> & read_fn,
        statequant_telemetry *                         telemetry_opt) {
    static constexpr uint64_t kMaxBodyBytes     = 4ULL << 30; // 4 GiB hard cap
    static constexpr uint32_t kMaxChunks        = 65536u;
    static constexpr uint64_t kMaxChunkRawBytes = 2ULL << 30; // 2 GiB per tensor chunk
    static constexpr size_t   kReadStepBytes    = 1ULL << 20; // 1 MiB incremental read (prevents OOM on short crafted streams)

    uint32_t first_u32 = 0;
    try {
        src_io.read(&first_u32, sizeof(first_u32));
    } catch (...) {
        return false;
    }

    if (first_u32 != LLAMA_STATEQUANT_MAGIC) {
        prepend_u32_io_reader legacy_reader(src_io, first_u32);
        read_fn(legacy_reader);
        return true;
    }

    uint32_t version = 0, mode_u32 = 0;
    uint64_t body_sz = 0;
    try {
        src_io.read(&version,  sizeof(version));
        src_io.read(&mode_u32, sizeof(mode_u32));
        src_io.read(&body_sz,  sizeof(body_sz));
    } catch (...) {
        return false;
    }

    if (version != kHybridSqEnvelopeVersion) {
        return false;
    }
    if (mode_u32 != static_cast<uint32_t>(LLAMA_STATEQUANT_DAMP_INT8) &&
        mode_u32 != static_cast<uint32_t>(LLAMA_STATEQUANT_LEAP_INT4)) {
        return false;
    }
    if (body_sz > kMaxBodyBytes) {
        return false;
    }

    // Read body incrementally in <= 1 MiB steps so a tiny crafted stream claiming a huge
    // body_sz fails cleanly on EOF before allocating multi-GiB buffers.
    std::vector<uint8_t> body;
    std::vector<uint8_t> step_buf(std::min<size_t>(static_cast<size_t>(body_sz), kReadStepBytes));
    uint64_t remaining = body_sz;
    try {
        while (remaining > 0) {
            const size_t take = static_cast<size_t>(std::min<uint64_t>(remaining, step_buf.size()));
            src_io.read(step_buf.data(), take);
            body.insert(body.end(), step_buf.data(), step_buf.data() + take);
            remaining -= take;
        }
    } catch (...) {
        return false;
    }

    uint32_t stored_crc = 0;
    try {
        src_io.read(&stored_crc, sizeof(stored_crc));
    } catch (...) {
        return false;
    }
    const uint32_t calc_crc = llama_statequant_crc32(body.data(), body.size());
    if (stored_crc != calc_crc) {
        return false;
    }

    size_t off = 0;
    uint64_t meta_sz = 0;
    if (!sq_read_pod(body.data(), body.size(), off, meta_sz) ||
        meta_sz > static_cast<uint64_t>(body.size() - off)) {
        return false;
    }
    std::vector<uint8_t> meta(body.data() + off, body.data() + off + static_cast<size_t>(meta_sz));
    off += static_cast<size_t>(meta_sz);

    uint32_t n_chunks = 0;
    // Each chunk record is at least 1 + 8 + 8 = 17 bytes
    if (!sq_read_pod(body.data(), body.size(), off, n_chunks) ||
        n_chunks > kMaxChunks ||
        static_cast<size_t>(n_chunks) * 17u > body.size() - off) {
        return false;
    }
    std::vector<statequant_recr_io_writer::tensor_chunk> chunks(n_chunks);
    for (uint32_t i = 0; i < n_chunks; ++i) {
        uint64_t psz = 0;
        if (!sq_read_pod(body.data(), body.size(), off, chunks[i].compressed) ||
            !sq_read_pod(body.data(), body.size(), off, chunks[i].raw_bytes) ||
            !sq_read_pod(body.data(), body.size(), off, psz) ||
            chunks[i].raw_bytes > kMaxChunkRawBytes ||
            psz > static_cast<uint64_t>(body.size() - off)) {
            return false;
        }
        chunks[i].payload.assign(body.data() + off, body.data() + off + static_cast<size_t>(psz));
        off += static_cast<size_t>(psz);
    }

    statequant_recr_io_reader sq_reader(std::move(meta), std::move(chunks));
    read_fn(sq_reader);

    if (telemetry_opt && sq_reader.decompressed_chunks() > 0) {
        telemetry_opt->mode                 = static_cast<llama_statequant_mode>(mode_u32);
        telemetry_opt->states_decompressed += 1;
    }
    return true;
}

void llama_memory_hybrid::state_write_recr(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    if (sq_cfg.mode == LLAMA_STATEQUANT_OFF ||
        (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) != 0 ||
        io.layout_only()) {
        mem_recr->state_write(io, seq_id, flags);
        return;
    }
    statequant_wrap_recr_write(
            hparams,
            sq_cfg,
            io,
            [&](llama_io_write_i & w) { mem_recr->state_write(w, seq_id, flags); },
            &sq_telemetry);
}

void llama_memory_hybrid::state_read_recr(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if ((flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) != 0) {
        mem_recr->state_read(io, seq_id, flags);
        return;
    }
    if (!statequant_wrap_recr_read(
            io,
            [&](llama_io_read_i & r) { mem_recr->state_read(r, seq_id, flags); },
            &sq_telemetry)) {
        throw std::runtime_error("statequant: invalid or corrupt hybrid recurrent state payload");
    }
}

void llama_memory_hybrid::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    mem_attn->state_write(io, seq_id, flags);
    state_write_recr(io, seq_id, flags);
}

void llama_memory_hybrid::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    mem_attn->state_read(io, seq_id, flags);

    try {
        state_read_recr(io, seq_id, flags);
    } catch (...) {
        // a failed restore leaves the sequence empty in both caches
        mem_attn->state_clear(seq_id);

        throw;
    }
}

llama_kv_cache * llama_memory_hybrid::get_mem_attn() const {
    return mem_attn.get();
}

llama_memory_recurrent * llama_memory_hybrid::get_mem_recr() const {
    return mem_recr.get();
}

llama_memory_hybrid::state_checkpoint
llama_memory_hybrid::checkpoint_seq(llama_seq_id seq_id) const {
    state_checkpoint cp;
    cp.recr_cp = mem_recr->checkpoint_cell(seq_id);
    return cp;
}

void llama_memory_hybrid::restore_seq(const state_checkpoint & cp) {
    mem_recr->restore_cell(cp.recr_cp);
}

bool llama_memory_hybrid::seq_rm_attn_only(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    return mem_attn->seq_rm(seq_id, p0, p1);
}

void llama_memory_hybrid::set_spec_tree(const int32_t * parents, int32_t n_nodes) {
    mem_attn->set_spec_tree(parents, n_nodes);
    mem_recr->set_spec_tree(parents, n_nodes);
}

bool llama_memory_hybrid::commit_spec_tree(llama_seq_id seq_id, const int32_t * path_nodes, int32_t n_path, llama_pos pos_start) {
    // commit recurrent first: if it refuses (shared cell or no pending state), leave attention untouched
    if (!mem_recr->commit_spec_tree(seq_id, path_nodes, n_path, pos_start)) {
        mem_attn->set_spec_tree(nullptr, 0);
        return false;
    }
    return mem_attn->commit_spec_tree(seq_id, path_nodes, n_path, pos_start);
}

llama_memory_hybrid_context::llama_memory_hybrid_context(llama_memory_status status) : status(status) {}

llama_memory_hybrid_context::llama_memory_hybrid_context(llama_memory_hybrid * mem) :
    ctx_attn(mem->get_mem_attn()->init_full()),
    ctx_recr(mem->get_mem_recr()->init_full()),
    status(llama_memory_status_combine(ctx_attn->get_status(), ctx_recr->get_status())) {
}

llama_memory_hybrid_context::llama_memory_hybrid_context(
        llama_memory_hybrid * mem,
              llama_context * lctx,
                       bool   optimize) :
    ctx_attn(mem->get_mem_attn()->init_update(lctx, optimize)),
    ctx_recr(mem->get_mem_recr()->init_update(lctx, optimize)),
    status(llama_memory_status_combine(ctx_attn->get_status(), ctx_recr->get_status())) {
}

llama_memory_hybrid_context::llama_memory_hybrid_context(
              llama_memory_hybrid * mem,
                  slot_info_vec_t   sinfos_attn,
        std::vector<llama_ubatch>   ubatches) :
    ubatches(std::move(ubatches)),
    // note: here we copy the ubatches. not sure if this is ideal
    ctx_attn(new llama_kv_cache_context(mem->get_mem_attn(), std::move(sinfos_attn), this->ubatches)),
    ctx_recr(new llama_memory_recurrent_context(mem->get_mem_recr(), this->ubatches)),
    status(llama_memory_status_combine(ctx_attn->get_status(), ctx_recr->get_status())) {
}

bool llama_memory_hybrid_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    ctx_attn->next();
    ctx_recr->next();

    if (++i_next >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_memory_hybrid_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    bool res = true;

    res = res & ctx_attn->apply();
    res = res & ctx_recr->apply();

    return res;
}

llama_memory_status llama_memory_hybrid_context::get_status() const {
    return status;
}

const llama_ubatch & llama_memory_hybrid_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);
    return ubatches[i_next];
}

const llama_kv_cache_context * llama_memory_hybrid_context::get_attn() const {
    return static_cast<const llama_kv_cache_context *>(ctx_attn.get());
}

const llama_memory_recurrent_context * llama_memory_hybrid_context::get_recr() const {
    return static_cast<const llama_memory_recurrent_context *>(ctx_recr.get());
}
