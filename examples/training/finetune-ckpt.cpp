#include "finetune-ckpt.h"

#include "llama-ckpt-opt.h"
#include "llama-ckpt-dist.h"
#include "llama-ckpt-ep.h"
#include "llama-dp.h"
#include "llama-hash.h"
#include "llama-tp.h"

#include "ggml-backend.h"

#include <sys/stat.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>

void ft_ckpt_make_identity(ft_ckpt & c, const std::string & model_file, const std::vector<std::pair<std::string, std::string>> & config, int world) {
    std::string size = "?";
    struct stat st;
    if (!model_file.empty() && stat(model_file.c_str(), &st) == 0) size = std::to_string((long long) st.st_size);
    c.id.model_id    = sal_sha256_hex(sckp_model_id(c.params, c.ep_experts) + "|model_bytes=" + size);
    c.id.config_hash = sckp_hash_config(config);
    c.id.world_size  = world;
    c.id.layout      = c.ep_experts > 0 ? "ep" : c.zero_stage > 0 ? "zero" + std::to_string(c.zero_stage) : "replicated";
}

bool ft_ckpt_save(ft_ckpt & c, int64_t step, int epoch, std::string * dir_out, std::string * err) {
    if (c.rank != 0 && c.zero_stage == 0 && c.ep_experts == 0) return true;   // data parallel: every rank holds the same parameters and optimizer state (verified every step), rank 0 writes
    const auto t0 = std::chrono::steady_clock::now();
    if (c.zero_stage > 0) {   // ZeRO: collective, every rank writes the shard of the optimizer state it owns
        llama_dp_ckpt_args a;
        a.root = c.dir; a.keep_last = c.keep_last; a.is_pinned = c.is_pinned; a.step = step; a.id = c.id; a.params = c.params; a.zero3 = c.zero_stage == 3; a.zero3_base = c.zero3_base;
        a.meta["epoch"]             = sckp_meta_i64(epoch);
        a.meta["window"]            = sckp_meta_i64(c.windows_per_epoch > 0 ? step - (int64_t) epoch * c.windows_per_epoch : 0);
        a.meta["windows_per_epoch"] = sckp_meta_i64(c.windows_per_epoch);
        a.meta["lr_step"]           = sckp_meta_i64(step);
        a.meta["opt_iter"]          = sckp_meta_i64(ggml_opt_get_iter(c.opt));
        std::string dir;
        if (!llama_dp_ckpt_save(c.opt, c.dp, a, &dir, err)) return false;
        if (c.rank == 0) {
            fprintf(stderr, "\nckpt: saved step %lld to %s (ZeRO stage %d, %.2fs)\n", (long long) step, dir.c_str(), c.zero_stage, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            if (dir_out) *dir_out = dir;
            if (c.on_saved) c.on_saved(dir);
        }
        return true;
    }
    if (c.ep_experts > 0) {   // expert parallel: collective; EVERY rank writes the state it holds (its expert shard, the replicated tensors, its optimizer state), the same-world resume reads its own file back
        sckp_dist_save_args da;
        da.root = c.dir; da.keep_last = c.keep_last; da.is_pinned = c.is_pinned; da.step = step; da.generation = c.dp->cfg.generation; da.id = c.id; da.local_files = c.local_files;
        da.meta["epoch"]             = sckp_meta_i64(epoch);
        da.meta["window"]            = sckp_meta_i64(c.windows_per_epoch > 0 ? step - (int64_t) epoch * c.windows_per_epoch : 0);
        da.meta["windows_per_epoch"] = sckp_meta_i64(c.windows_per_epoch);
        da.meta["lr_step"]           = sckp_meta_i64(step);
        da.meta["opt_iter"]          = sckp_meta_i64(ggml_opt_get_iter(c.opt));
        sckp_ep_meta_put(da.meta, c.id.world_size, c.ep_experts, c.ep_interleaved);
        da.write_rank = [&](int, sckp_file_writer & w, std::string * e) { return sckp_write_params(w, c.params, e) && sckp_write_opt_state(w, c.opt, e); };
        std::string dir;
        if (!sckp_dist_save(sckp_dist_group_tp(*c.dp->comm), da, &dir, err)) return false;
        if (c.rank == 0) {
            fprintf(stderr, "\nckpt: saved step %lld to %s (expert parallel, %.2fs)\n", (long long) step, dir.c_str(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            if (dir_out) *dir_out = dir;
            if (c.on_saved) c.on_saved(dir);
        }
        return true;
    }
    sckp_saver sv;
    sv.opt.root      = c.dir;
    sv.opt.keep_last = c.keep_last;
    sv.opt.is_pinned = c.is_pinned;
    std::map<std::string, std::string> meta;
    meta["epoch"]             = sckp_meta_i64(epoch);
    meta["window"]            = sckp_meta_i64(c.windows_per_epoch > 0 ? step - (int64_t) epoch * c.windows_per_epoch : 0);
    meta["windows_per_epoch"] = sckp_meta_i64(c.windows_per_epoch);
    meta["lr_step"]           = sckp_meta_i64(step);
    meta["opt_iter"]          = sckp_meta_i64(ggml_opt_get_iter(c.opt));
    std::vector<std::pair<int, std::function<bool(sckp_file_writer &, std::string *)>>> ranks;
    ranks.push_back({ 0, [&](sckp_file_writer & w, std::string * e) { return sckp_write_params(w, c.params, e) && sckp_write_opt_state(w, c.opt, e); } });
    std::string dir;
    if (!sv.save(step, c.id, meta, ranks, &dir, err)) return false;
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "\nckpt: saved step %lld to %s (%.2fs)\n", (long long) step, dir.c_str(), secs);
    if (dir_out) *dir_out = dir;
    if (c.on_saved) c.on_saved(dir);
    return true;
}

bool ft_ckpt_load(ft_ckpt & c, ft_resume_point * out, std::string * err) {
    std::string dir, e2;
    if (c.local_files && c.resume == "latest") {   // node-local checkpoints: the newest one whose manifest and THIS rank's file verify
        if (!sckp_find_latest_rank(c.dir, c.rank, &dir, &e2)) { if (err) *err = "--resume: " + e2; return false; }
    } else if (!sckp_resolve(c.resume, c.dir, &dir, &e2)) { if (err) *err = "--resume: " + e2; return false; }
    sckp_manifest m;
    bool resharded = false;
    {
        sckp_manifest m0;
        std::string e0;
        if (sckp_manifest_read(dir, &m0, &e0) && sckp_ep_wants_reshard(m0, c.id, c.ep_interleaved)) {   // another world size or expert layout: cut the old files again
            sckp_ep_source src;
            if (!sckp_ep_source_open(dir, c.id, &src, &e2)) { if (err) *err = e2; return false; }
            const ep_layout target{ src.lay.n_expert, c.id.world_size, c.id.world_size > 1 ? c.rank : 0, c.ep_interleaved };
            std::map<std::string, ggml_tensor *> by_name;
            for (ggml_tensor * t : c.params) by_name[ggml_get_name(t)] = t;
            std::set<std::string> got;
            auto sink = [&](const std::string & name, const std::string & dtype, const std::vector<int64_t> & shape, const void * data, size_t nb, std::string * e) {
                if (name.compare(0, 6, "param.") == 0) {
                    auto it = by_name.find(name.substr(6));
                    if (it == by_name.end()) return true;   // not a trainable tensor of this run
                    ggml_tensor * t = it->second;
                    const std::vector<int64_t> want(t->ne, t->ne + ggml_n_dims(t));
                    if (dtype != ggml_type_name(t->type) || shape != want || nb != ggml_nbytes(t)) { if (e) *e = "tensor '" + name.substr(6) + "' does not fit after resharding (checkpoint " + dtype + ", " + std::to_string(nb) + " bytes)"; return false; }
                    ggml_backend_tensor_set(t, data, 0, nb);
                    got.insert(name.substr(6));
                } else if (name == "opt.iter") {
                    int64_t it = 0; if (nb != 8) return false; memcpy(&it, data, 8); ggml_opt_state_set_iter(c.opt, it);
                } else if (name == "opt.rng") {
                    if (!ggml_opt_state_restore_rng(c.opt, (const char *) data, nb)) { if (e) *e = "opt.rng is not a valid generator state"; return false; }
                } else if (name.compare(0, 4, "opt.") == 0) {
                    ggml_opt_state_set(c.opt, name.c_str() + 4, data, nb);
                }
                return true;
            };
            if (!sckp_ep_reshard_read(src, target, sink, 0, &e2)) { if (err) *err = dir + ": " + e2; return false; }
            for (const auto & kv : by_name) if (!got.count(kv.first)) { if (err) *err = dir + ": the checkpoint has no trainable tensor '" + kv.first + "'"; return false; }
            m = src.m;
            resharded = true;
            fprintf(stderr, "ckpt: resharded %s from %d rank(s) (%s) to rank %d of %d (%s)\n", dir.c_str(), src.lay.n_ranks, src.lay.interleaved ? "interleaved" : "contiguous", target.rank, target.n_ranks, target.interleaved ? "interleaved" : "contiguous");
        }
    }
    if (resharded) {
        // the state is in place
    } else if (c.ep_experts > 0) {   // every rank loads its own file (its expert shard, the replicated tensors, its optimizer state); verifies the whole checkpoint first
        std::string mine;
        if (!(c.local_files ? sckp_dist_open_own(dir, c.id, c.rank, &m, &mine, &e2) : sckp_dist_open(dir, c.id, c.rank, &m, &mine, &e2))) { if (err) *err = e2; return false; }
        sckp_file_reader r;
        if (!r.open(mine, &e2) || !sckp_read_params(r, c.params, &e2) || !sckp_read_opt_state(r, c.opt, &e2)) { if (err) *err = dir + ": " + e2; return false; }
    } else if (c.zero_stage > 0) {   // every rank loads its own shard (and the parameters from rank 0's file); verifies the whole checkpoint first
        if (!llama_dp_ckpt_load(c.opt, c.dp, dir, c.id, c.params, &m, &e2)) { if (err) *err = e2; return false; }
    } else {
        if (!sckp_verify(dir, &m, &e2)) { if (err) *err = "refusing to resume from " + dir + ": " + e2; return false; }
        if (!sckp_check_identity(m, c.id, &e2)) { if (err) *err = dir + ": " + e2; return false; }
        sckp_file_reader r;
        const sckp_file_info * f0 = nullptr;
        for (const auto & f : m.files) if (f.rank == 0) f0 = &f;
        if (!f0) { if (err) *err = dir + ": the manifest lists no state file for rank 0"; return false; }
        if (!r.open(dir + "/" + f0->name, &e2) || !sckp_read_params(r, c.params, &e2) || !sckp_read_opt_state(r, c.opt, &e2)) { if (err) *err = dir + ": " + e2; return false; }
    }
    int64_t epoch = 0, window = 0;
    if (!sckp_meta_get_i64(m.meta, "epoch", &epoch) || !sckp_meta_get_i64(m.meta, "window", &window)) { if (err) *err = dir + ": the manifest has no epoch / window"; return false; }
    int64_t wpe = 0;
    if (resharded) {   // the windows are dealt out as step * world + rank: continue at the same global window
        sckp_ep_cursor cur;
        if (!sckp_ep_map_cursor(m.id.world_size, epoch, window, c.id.world_size, c.windows_per_epoch, &cur, &e2)) { if (err) *err = dir + ": " + e2; return false; }
        out->step = cur.step; out->epoch = (int) cur.epoch; out->window = cur.window;
        fprintf(stderr, "ckpt: resuming from %s (step %lld of a world of %d, now step %lld, epoch %d, window %lld of a world of %d)\n", dir.c_str(), (long long) m.step, m.id.world_size, (long long) cur.step, (int) cur.epoch, (long long) cur.window, c.id.world_size);
        return true;
    }
    if (sckp_meta_get_i64(m.meta, "windows_per_epoch", &wpe) && wpe != c.windows_per_epoch) {
        if (err) *err = dir + ": the checkpoint has " + std::to_string(wpe) + " training windows per epoch, this run has " + std::to_string(c.windows_per_epoch) + " (different data?)";
        return false;
    }
    out->step = m.step; out->epoch = (int) epoch; out->window = window;
    fprintf(stderr, "ckpt: resuming from %s (step %lld, epoch %d, window %lld)\n", dir.c_str(), (long long) m.step, (int) epoch, (long long) window);
    return true;
}
