#include "llama-ckpt-ep.h"

#include <cstring>
#include <memory>
#include <set>

bool sckp_ep_is_expert_param(const std::string & name) { return name.find("_exps.weight") != std::string::npos; }

void sckp_ep_meta_put(std::map<std::string, std::string> & meta, int world, int64_t n_experts, bool interleaved) {
    meta["ep_world"]       = sckp_meta_i64(world);
    meta["ep_experts"]     = sckp_meta_i64(n_experts);
    meta["ep_interleaved"] = sckp_meta_i64(interleaved ? 1 : 0);
}

static bool ep_or_single(const std::string & l) { return l == "ep" || l == "replicated"; }

bool sckp_ep_wants_reshard(const sckp_manifest & m, const sckp_identity & want, bool want_interleaved) {
    if (!ep_or_single(m.id.layout) || !ep_or_single(want.layout)) { return false; }
    if (m.id.world_size != want.world_size) { return true; }
    if (m.id.layout == "ep" && want.layout == "ep") {
        int64_t il = 0;
        sckp_meta_get_i64(m.meta, "ep_interleaved", &il);   // absent in a checkpoint written before M7: contiguous
        return (il != 0) != want_interleaved;
    }
    return false;
}

bool sckp_ep_check_identity(const sckp_manifest & m, const sckp_identity & want, std::string * err) {
    auto bad = [&](const std::string & why) { if (err) *err = "refusing to resume: " + why; return false; };
    if (!ep_or_single(m.id.layout) || !ep_or_single(want.layout)) { return bad("resharding covers expert-parallel and single-process checkpoints; the checkpoint layout is '" + m.id.layout + "', this run uses '" + want.layout + "'"); }
    if (m.id.model_id != want.model_id) { return bad("the checkpoint is for a different model / trainable set (model id " + m.id.model_id.substr(0, 12) + " vs " + want.model_id.substr(0, 12) + ")"); }
    if (m.id.config_hash != want.config_hash) { return bad("the training configuration differs from the one that wrote the checkpoint (config hash " + m.id.config_hash.substr(0, 12) + " vs " + want.config_hash.substr(0, 12) + ")"); }
    return true;
}

namespace {

// number of experts of the stacks in a file (the slowest dim of the first expert stack)
bool file_expert_count(const std::string & path, int64_t * n, std::string * err) {
    sckp_file_reader r;
    if (!r.open(path, err)) { return false; }
    for (const sckp_entry & e : r.entries()) {
        if (e.name.compare(0, 6, "param.") == 0 && sckp_ep_is_expert_param(e.name) && e.shape.size() == 3) { *n = e.shape[2]; return true; }
    }
    if (err) { *err = path + " holds no routed-expert stack: there is nothing to reshard"; }
    return false;
}

} // namespace

bool sckp_ep_source_from_files(const std::vector<std::string> & files, int64_t n_experts, bool interleaved, sckp_ep_source * out, std::string * err) {
    out->files = files;
    out->lay = ep_layout{ n_experts, (int) files.size(), 0, interleaved };
    const std::string bad = out->lay.validate();
    if (!bad.empty()) { if (err) { *err = bad; } return false; }
    for (size_t r = 0; r < files.size(); ++r) {
        int64_t n = 0;
        if (!file_expert_count(files[r], &n, err)) { return false; }
        if (n != out->lay.count((int) r)) {
            if (err) { *err = files[r] + " holds " + std::to_string(n) + " experts, rank " + std::to_string(r) + " of the recorded layout (" + std::to_string(files.size()) + " ranks, " + std::to_string(n_experts) + " experts) owns " + std::to_string(out->lay.count((int) r)); }
            return false;
        }
    }
    return true;
}

bool sckp_ep_source_open(const std::string & dir, const sckp_identity & want, sckp_ep_source * out, std::string * err) {
    std::string e2;
    if (!sckp_verify(dir, &out->m, &e2)) { if (err) { *err = "refusing to resume from " + dir + ": " + e2; } return false; }
    if (!sckp_ep_check_identity(out->m, want, &e2)) { if (err) { *err = dir + ": " + e2; } return false; }
    out->dir = dir;
    std::vector<std::string> files((size_t) out->m.id.world_size);
    std::vector<bool> seen(files.size(), false);
    for (const auto & f : out->m.files) {
        if (f.rank < 0 || f.rank >= (int) files.size()) { continue; }
        files[(size_t) f.rank] = dir + "/" + f.name; seen[(size_t) f.rank] = true;
    }
    for (size_t r = 0; r < files.size(); ++r) {
        if (!seen[r]) { if (err) { *err = dir + ": the manifest lists no state file for rank " + std::to_string(r); } return false; }
    }
    int64_t ne = 0, il = 0;
    if (out->m.id.layout == "replicated") {
        if (files.size() != 1) { if (err) { *err = dir + ": a replicated checkpoint of " + std::to_string(files.size()) + " ranks cannot be resharded"; } return false; }
        if (!file_expert_count(files[0], &ne, &e2)) { if (err) { *err = dir + ": " + e2; } return false; }
    } else {
        if (!sckp_meta_get_i64(out->m.meta, "ep_experts", &ne)) {   // written before M7: the experts are the sum of the ranks' stacks
            ne = 0;
            for (const auto & f : files) { int64_t n = 0; if (!file_expert_count(f, &n, &e2)) { if (err) { *err = dir + ": " + e2; } return false; } ne += n; }
        }
        sckp_meta_get_i64(out->m.meta, "ep_interleaved", &il);
    }
    if (!sckp_ep_source_from_files(files, ne, il != 0, out, &e2)) { if (err) { *err = dir + ": " + e2; } return false; }
    return true;
}

bool sckp_ep_reshard_read(const sckp_ep_source & src, const ep_layout & target, const sckp_ep_sink & sink, int mutant, std::string * err) {
    auto fail = [&](const std::string & m) { if (err) { *err = m; } return false; };
    const std::string bad = target.validate();
    if (!bad.empty()) { return fail(bad); }
    if (target.n_expert != src.lay.n_expert) { return fail("the checkpoint has " + std::to_string(src.lay.n_expert) + " experts, this run " + std::to_string(target.n_expert)); }
    ep_layout old = src.lay, nw = target;
    if (mutant == 1) { old.interleaved = !old.interleaved; }
    if (mutant == 2) { nw.interleaved = !nw.interleaved; }
    std::vector<std::unique_ptr<sckp_file_reader>> rd;
    for (const auto & f : src.files) {
        rd.emplace_back(new sckp_file_reader());
        if (!rd.back()->open(f, err)) { return false; }
    }
    std::set<std::string> experts;
    for (const sckp_entry & e : rd[0]->entries()) {
        if (e.name.compare(0, 6, "param.") == 0 && sckp_ep_is_expert_param(e.name) && e.shape.size() == 3) { experts.insert(e.name.substr(6)); }
    }
    const int64_t n_new = nw.count(nw.rank);
    for (const sckp_entry & e : rd[0]->entries()) {
        std::string pname;
        bool expert = false, is_param = e.name.compare(0, 6, "param.") == 0;
        if (is_param) {
            pname = e.name.substr(6); expert = experts.count(pname) > 0;
        } else if (e.name.compare(0, 4, "opt.") == 0 && e.name != "opt.iter" && e.name != "opt.rng") {
            const size_t dot = e.name.rfind('.');
            if (dot != std::string::npos && dot > 4) { pname = e.name.substr(4, dot - 4); expert = experts.count(pname) > 0; }
        }
        if (!expert) {   // replicated: identical on every rank, rank 0's copy
            std::vector<uint8_t> buf((size_t) e.nbytes);
            if (!rd[0]->read(e, buf.data(), buf.size(), err) || !sink(e.name, e.dtype, e.shape, buf.data(), buf.size(), err)) { return false; }
            continue;
        }
        // the per-expert record: equal on every old rank, else the state does not follow the experts (8-bit blocks that straddle two experts)
        std::vector<const sckp_entry *> es((size_t) old.n_ranks);
        uint64_t bpe = 0;
        for (int r = 0; r < old.n_ranks; ++r) {
            es[(size_t) r] = rd[(size_t) r]->find(e.name);
            if (!es[(size_t) r]) { return fail(src.files[(size_t) r] + " has no entry " + e.name); }
            const uint64_t cnt = (uint64_t) src.lay.count(r);
            if (es[(size_t) r]->nbytes % cnt != 0) { return fail(e.name + " (" + std::to_string(es[(size_t) r]->nbytes) + " bytes for " + std::to_string(cnt) + " experts) does not hold a whole record per expert; it cannot be resharded"); }
            const uint64_t b = es[(size_t) r]->nbytes / cnt;
            if (r == 0) { bpe = b; } else if (b != bpe) { return fail(e.name + ": the record per expert differs between ranks (" + std::to_string(bpe) + " vs " + std::to_string(b) + " bytes); it cannot be resharded"); }
            if (is_param && (es[(size_t) r]->shape.size() != 3 || es[(size_t) r]->shape[2] != (int64_t) cnt)) { return fail(e.name + " does not have " + std::to_string(cnt) + " experts on rank " + std::to_string(r)); }
        }
        std::vector<uint8_t> buf((size_t) ((uint64_t) n_new * bpe));
        for (int64_t i = 0; i < n_new; ++i) {
            const int64_t g = nw.global(nw.rank, i);
            const int ro = old.owner(g);
            const int64_t li = old.local(g);
            if (li >= src.lay.count(ro)) { return fail("owner map: expert " + std::to_string(g) + " is not in rank " + std::to_string(ro) + " of the checkpoint"); }
            if (!rd[(size_t) ro]->read_range(*es[(size_t) ro], (uint64_t) li * bpe, bpe, buf.data() + (size_t) i * bpe, err)) { return false; }
        }
        std::vector<int64_t> shape = e.shape;
        if (is_param) { shape[2] = n_new; }
        else if (shape.size() == 1 && shape[0] % src.lay.count(0) == 0) { shape[0] = shape[0] / src.lay.count(0) * n_new; }
        if (!sink(e.name, e.dtype, shape, buf.data(), buf.size(), err)) { return false; }
    }
    return true;
}

bool sckp_ep_map_cursor(int64_t old_world, int64_t epoch, int64_t window, int64_t new_world, int64_t new_wpe, sckp_ep_cursor * out, std::string * why) {
    const int64_t g = window * old_world;
    if (new_world < 1 || g % new_world != 0) {
        if (why) { *why = "the checkpoint is " + std::to_string(window) + " steps into epoch " + std::to_string(epoch) + " of a world of " + std::to_string(old_world) + " ranks = " + std::to_string(g) + " windows consumed, which a world of " +
                          std::to_string(new_world) + " ranks cannot continue without skipping or repeating windows (it needs a multiple of " + std::to_string(new_world) + "); resume from a checkpoint at another step"; }
        return false;
    }
    int64_t w = g / new_world, e = epoch;
    if (w > new_wpe) { if (why) { *why = "the new world has only " + std::to_string(new_wpe) + " windows per epoch per rank but the position is " + std::to_string(w); } return false; }
    if (w == new_wpe) { ++e; w = 0; }
    out->epoch = e; out->window = w; out->step = e * new_wpe + w;
    return true;
}
