#include "llama-memory-dsv4-draft.h"

#include "llama-model.h"

#include "ggml-cpu.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>

llama_dsv4_draft::llama_dsv4_draft(const llama_model & model, uint32_t rollback, ggml_backend_t backend, int n_threads) : model_(model), rollback_(rollback) {
    const auto & hp = model.hparams;
    if (hp.dsv4_n_mtp == 0 || hp.dsv4_dspark_block_size == 0) {
        throw std::runtime_error("llama_dsv4_draft: the model has no DSpark stages");
    }
    // The stage weights live in host buffers (the CPU draft: this object's own CPU backend runs the graphs) or all in the buffers of ONE device (Task 16E: the draft on
    // the rank-0 GPU, `--model-draft ... -ngld 99`): then the graphs run through a [device, CPU] scheduler (an op the device cannot do is placed on the CPU by the
    // scheduler) and the rings are device buffers.
    ggml_backend_dev_t dev = nullptr;
    bool any_host = false;
    for (uint32_t k = 0; k < hp.dsv4_n_mtp; ++k) {
        const auto & w = model.layers[hp.n_layer() + k].dsv4;
        if (!w.wkv || !w.wkv->buffer) {
            throw std::runtime_error("llama_dsv4_draft: the DSpark stage weights are not loaded");
        }
        if (ggml_backend_buffer_is_host(w.wkv->buffer)) {
            any_host = true;
            continue;
        }
        ggml_backend_dev_t d = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(w.wkv->buffer));
        if (!d || (dev && d != dev)) {
            throw std::runtime_error("llama_dsv4_draft: the DSpark stage weights are spread over several devices");
        }
        dev = d;
    }
    if (dev && any_host) {
        throw std::runtime_error("llama_dsv4_draft: the DSpark stage weights are partly on a device, partly in host memory");
    }
    if (backend) {
        backend_ = backend;
    } else if (dev) {
        backend_ = ggml_backend_dev_init(dev, nullptr);
        if (!backend_) {
            throw std::runtime_error("llama_dsv4_draft: cannot create a backend for the device that holds the DSpark stage weights");
        }
        own_backend_ = true;
        cpu_backend_ = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(cpu_backend_, n_threads);
        ggml_backend_t bes[2] = { backend_, cpu_backend_ };
        sched_ = ggml_backend_sched_new(bes, nullptr, 2, 65536, false, false);
        if (!sched_) {
            throw std::runtime_error("llama_dsv4_draft: scheduler creation failed");
        }
    } else {
        backend_ = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(backend_, n_threads);
        own_backend_ = true;
        if (const char * e = getenv("LLAMA_DSV4_DRAFT_SCHED"); e && *e == '1') {
            // test hook: the scheduler path (the device draft's) over the CPU backend alone, so the CPU test suite covers its buffer lifetimes
            sched_ = ggml_backend_sched_new(&backend_, nullptr, 1, 65536, false, false);
            if (!sched_) {
                throw std::runtime_error("llama_dsv4_draft: scheduler creation failed");
            }
        }
    }
    slots_ = (int64_t) hp.dsv4_window + (int64_t) rollback;
    width_ = (int64_t) hp.dsv4_dspark_n_target * hp.n_embd;
    block_ = hp.dsv4_dspark_block_size;
    ggml_init_params rp = { ggml_tensor_overhead() * 16, nullptr, true };
    rctx_ = ggml_init(rp);
    st_   = dsv4_dspark_state_new(rctx_, model, slots_);
    head_dim_ = st_.ring[0]->ne[0];
    rbuf_ = ggml_backend_alloc_ctx_tensors(rctx_, backend_);
    if (!rbuf_) {
        throw std::runtime_error("llama_dsv4_draft: ring allocation failed");
    }
    bytes_ = ggml_backend_buffer_get_size(rbuf_);
    clear();
}

llama_dsv4_draft::~llama_dsv4_draft() {
    if (sched_) {
        ggml_backend_sched_free(sched_);
    }
    ggml_backend_buffer_free(rbuf_);
    ggml_free(rctx_);
    if (own_backend_) {
        ggml_backend_free(backend_);
    }
    if (cpu_backend_) {
        ggml_backend_free(cpu_backend_);
    }
}

// allocate gf's tensors (the single backend's allocator, or the scheduler on a device draft) and, once allocated, set the inputs and compute it
// `read_outputs` runs while the graph's buffers are still alive (the single-backend allocator is freed on return)
bool llama_dsv4_draft::run_graph(ggml_cgraph * gf, const std::function<void()> & set_inputs, const std::function<void()> & read_outputs) {
    if (sched_) {
        // the scheduler keeps pointers into gf's tensors (the saved src / view_src of the split graph) until it is reset: reset BEFORE the caller frees gf's context
        // (a reset at the start of the next call wrote through freed tensors: SEGV in ggml_backend_sched_reset on the first device draft of the cluster)
        bool ok = ggml_backend_sched_alloc_graph(sched_, gf);
        if (ok) {
            set_inputs();
            ok = ggml_backend_sched_graph_compute(sched_, gf) == GGML_STATUS_SUCCESS;
        }
        if (ok && read_outputs) {
            read_outputs();
        }
        ggml_backend_sched_reset(sched_);
        return ok;
    }
    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
    bool ok = ggml_gallocr_alloc_graph(galloc, gf);
    if (ok) {
        set_inputs();
        ok = ggml_backend_graph_compute(backend_, gf) == GGML_STATUS_SUCCESS;
    }
    if (ok && read_outputs) {
        read_outputs();
    }
    ggml_gallocr_free(galloc);
    return ok;
}

void llama_dsv4_draft::clear() {
    for (ggml_tensor * r : st_.ring) {
        std::vector<float> z((size_t) ggml_nelements(r), 0.0f);
        ggml_backend_tensor_set(r, z.data(), 0, z.size() * 4);
    }
    n_ = 0;
    known_lo_ = 0;
}

bool llama_dsv4_draft::seq_rm(int64_t p0) {
    if (p0 < 0) {
        p0 = 0;
    }
    if (p0 >= n_) {
        return true;
    }
    if (n_ - p0 > (int64_t) rollback_) {
        return false;       // the rows [p0 - window, p0) may be overwritten: refuse, nothing changed
    }
    n_ = p0;
    known_lo_ = std::min(known_lo_, n_);
    return true;
}

bool llama_dsv4_draft::extend(const float * rows, int64_t pos0, int64_t n) {
    if (n <= 0 || pos0 < 0) {
        return false;
    }
    if (pos0 < n_ && !seq_rm(pos0)) {
        return false;
    }
    const int64_t prev_n = n_;
    const int64_t prev_lo = known_lo_;
    const auto & hp = model_.hparams;
    ggml_init_params ip = { 256u * 1024 * 1024, nullptr, true };
    ggml_context * ctx0 = ggml_init(ip);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, 16384, false);
    ggml_tensor * mh = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, width_, n);
    ggml_set_input(mh);
    dsv4_dspark_ctx_in in = dsv4_dspark_new_ctx_inputs(ctx0, hp, n, slots_);
    dsv4_graph_ctx g{ model_, ctx0, gf };
    build_dsv4_dspark_ctx_update(g, st_, mh, in);
    const bool ok = run_graph(gf, [&]() {
        ggml_backend_tensor_set(mh, rows, 0, (size_t) n * width_ * 4);
        dsv4_dspark_set_ctx_inputs(in, slots_, pos0, n);
    });
    ggml_free(ctx0);
    if (ok) {
        // a gap (pos0 beyond the live end) leaves the positions [prev_n, pos0) unknown: everything below pos0 is dropped from what the draft may read
        known_lo_ = pos0 > prev_n || prev_n == 0 ? pos0 : prev_lo;
        n_ = pos0 + n;
        n_extend_rows += (uint64_t) n;
    }
    return ok;
}

bool llama_dsv4_draft::draft(int32_t anchor, std::vector<int32_t> & ids, std::vector<float> * conf) {
    ids.clear();
    if (n_ <= 0) {
        return false;
    }
    const auto & hp = model_.hparams;
    ggml_init_params ip = { 512u * 1024 * 1024, nullptr, true };
    ggml_context * ctx0 = ggml_init(ip);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, 65536, false);
    dsv4_dspark_draft_in in = dsv4_dspark_new_draft_inputs(ctx0, hp, slots_);
    dsv4_graph_ctx g{ model_, ctx0, gf };
    dsv4_dspark_draft_out out = build_dsv4_dspark_draft(g, st_, in);
    for (ggml_tensor * t : out.ids) {
        ggml_set_output(t);
        ggml_build_forward_expand(gf, t);
    }
    ggml_set_output(out.conf);
    ggml_build_forward_expand(gf, out.conf);
    const bool ok = run_graph(
        gf, [&]() { dsv4_dspark_set_draft_inputs(in, hp, n_ - 1, anchor, {}, slots_, known_lo_); },
        [&]() {
            for (ggml_tensor * t : out.ids) {
                int32_t v = 0;
                ggml_backend_tensor_get(t, &v, 0, 4);
                ids.push_back(v);
            }
            if (conf) {
                conf->resize((size_t) ggml_nelements(out.conf));
                ggml_backend_tensor_get(out.conf, conf->data(), 0, conf->size() * 4);
            }
        });
    if (ok) {
        n_drafts++;
    }
    ggml_free(ctx0);
    return ok;
}

bool llama_dsv4_draft::ring_row(int stage, int64_t p, std::vector<float> & out) const {
    if (stage < 0 || stage >= (int) st_.ring.size() || p < known_lo_ || p >= n_ || p < n_ - slots_) {
        return false;
    }
    out.resize((size_t) head_dim_);
    ggml_backend_tensor_get(st_.ring[stage], out.data(), (size_t) (p % slots_) * head_dim_ * 4, (size_t) head_dim_ * 4);
    return true;
}

std::vector<uint8_t> llama_dsv4_draft::state_get() const {
    std::vector<uint8_t> b;
    const int64_t hdr[4] = { n_, known_lo_, slots_, head_dim_ };
    b.insert(b.end(), (const uint8_t *) hdr, (const uint8_t *) hdr + sizeof hdr);
    for (const ggml_tensor * r : st_.ring) {
        const size_t o = b.size();
        b.resize(o + ggml_nbytes(r));
        ggml_backend_tensor_get(r, b.data() + o, 0, ggml_nbytes(r));
    }
    return b;
}

bool llama_dsv4_draft::state_set(const std::vector<uint8_t> & b) {
    int64_t hdr[4];
    if (b.size() < sizeof hdr) {
        return false;
    }
    std::memcpy(hdr, b.data(), sizeof hdr);
    size_t need = sizeof hdr;
    for (const ggml_tensor * r : st_.ring) {
        need += ggml_nbytes(r);
    }
    if (hdr[2] != slots_ || hdr[3] != head_dim_ || b.size() != need || hdr[0] < 0 || hdr[1] < 0 || hdr[1] > hdr[0]) {
        return false;
    }
    size_t o = sizeof hdr;
    for (ggml_tensor * r : st_.ring) {
        ggml_backend_tensor_set(r, b.data() + o, 0, ggml_nbytes(r));
        o += ggml_nbytes(r);
    }
    n_ = hdr[0];
    known_lo_ = hdr[1];
    return true;
}
