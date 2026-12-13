#include "llama-ckpt-dist.h"

#include "llama-hash.h"
#include "llama-tp.h"

#include <sys/stat.h>
#ifdef _WIN32
#include <direct.h>
static inline int sckp_dist_mkdir(const char * p) { return _mkdir(p); }
#else
#include <unistd.h>
static inline int sckp_dist_mkdir(const char * p) { return mkdir(p, 0755); }
#endif

#include <cerrno>
#include <cstring>

namespace {

std::string stage_name(int64_t step, uint64_t gen) { return ".tmp-ckpt-" + std::to_string(step) + "-g" + std::to_string(gen); }
std::string rank_file_name(int rank) { char b[48]; snprintf(b, sizeof b, "state-rank%04d.sckp", rank); return b; }

// variable-length strings over the fixed-size primitives
bool send_str(const sckp_dist_group & g, const std::string & s) {
    uint64_t n = s.size();
    return g.send_to_root(&n, sizeof n) && (s.empty() || g.send_to_root(s.data(), s.size()));
}
bool recv_str(const sckp_dist_group & g, int from, std::string * s) {
    uint64_t n = 0;
    if (!g.recv_from_rank(from, &n, sizeof n) || n > (64u << 20)) return false;
    s->assign((size_t) n, '\0');
    return n == 0 || g.recv_from_rank(from, &(*s)[0], (size_t) n);
}
bool bcast_str(const sckp_dist_group & g, std::string * s) {
    uint64_t n = s->size();
    if (!g.broadcast(&n, sizeof n) || n > (64u << 20)) return false;
    if (g.rank != 0) s->assign((size_t) n, '\0');
    return n == 0 || g.broadcast(&(*s)[0], (size_t) n);
}

std::vector<std::string> split(const std::string & s, char sep) {
    std::vector<std::string> v; size_t a = 0;
    for (;;) { const size_t b = s.find(sep, a); if (b == std::string::npos) { v.push_back(s.substr(a)); return v; } v.push_back(s.substr(a, b - a)); a = b + 1; }
}

} // namespace

sckp_dist_group sckp_dist_group_tp(tp_comm & comm) {
    sckp_dist_group g;
    g.rank = comm.rank(); g.world = comm.n_ranks();
    g.send_to_root   = [&comm](const void * b, size_t n) { return comm.send_to(0, b, n); };
    g.recv_from_rank = [&comm](int from, void * b, size_t n) { return comm.recv_from(from, b, n); };
    g.broadcast      = [&comm](void * b, size_t n) { return comm.broadcast(b, n); };
    return g;
}

bool sckp_dist_save(const sckp_dist_group & g, const sckp_dist_save_args & a, std::string * out_dir, std::string * err) {
    const bool root = g.rank == 0;
    auto fail = [&](const std::string & m) { if (err) *err = "distributed checkpoint save at step " + std::to_string(a.step) + " (generation " + std::to_string(a.generation) + ", rank " + std::to_string(g.rank) + "): " + m; return false; };
    auto hook = [&](const char * ph) { return !a.hook || a.hook(g.rank, ph); };
    if (a.root.empty()) return fail("no checkpoint directory");
    const std::string stage = a.root + "/" + stage_name(a.step, a.generation);

    // 1. the coordinator sweeps the leftovers of crashed saves and opens the staging directory; everyone learns "go" or the refusal
    std::string go;
    if (root) {
        sckp_dist_mkdir(a.root.c_str());
        sckp_sweep_staging(a.root, "");
        if (sckp_dist_mkdir(stage.c_str()) != 0) go = "fail\tcannot create " + stage + ": " + strerror(errno);
        else go = "go\t" + std::to_string(a.generation) + "\t" + std::to_string(a.step);
    }
    if (g.world > 1 && !bcast_str(g, &go)) return fail("the group was lost before the files were written");
    if (a.local_files && !root && go.compare(0, 2, "go") == 0) {   // a node-local root: this node creates its own staging directory
        sckp_dist_mkdir(a.root.c_str());
        sckp_sweep_staging(a.root, "");
        if (sckp_dist_mkdir(stage.c_str()) != 0) return fail("cannot create " + stage + ": " + strerror(errno));
    }
    {
        const auto f = split(go, '\t');
        if (f[0] != "go" || f.size() != 3) return fail(f.size() > 1 ? f[1] : "the coordinator refused the save");
        if (f[1] != std::to_string(a.generation) || f[2] != std::to_string(a.step)) {
            return fail("this rank is at generation " + std::to_string(a.generation) + " step " + std::to_string(a.step) + " but the coordinator is at generation " + f[1] + " step " + f[2] + " (stale rank)");
        }
    }

    // 2. every rank stages its own file
    std::string report, werr;
    bool mine_ok = hook("staged");
    sckp_file_info fi; fi.name = rank_file_name(g.rank); fi.rank = g.rank;
    if (!mine_ok) werr = "simulated failure before the file";
    if (mine_ok) {
        sckp_file_writer w;
        if (!w.open(stage + "/" + fi.name, &werr) || !hook("writing") || !a.write_rank(g.rank, w, &werr) || !w.close(&werr)) { mine_ok = false; if (werr.empty()) werr = "simulated failure while writing"; }
    }
    if (mine_ok && !sal_sha256_file(stage + "/" + fi.name, &fi.sha256, &fi.size, &werr)) mine_ok = false;
    if (mine_ok && !hook("file_written")) { mine_ok = false; werr = "simulated failure after the file"; }
    if (mine_ok) {
        report = "ok\t" + std::to_string(a.generation) + "\t" + std::to_string(a.step) + "\t" + fi.name + "\t" + std::to_string(fi.size) + "\t" + fi.sha256;
    } else {
        for (char & c : werr) if (c == '\t' || c == '\n') c = ' ';
        report = "fail\t" + std::to_string(a.generation) + "\t" + std::to_string(a.step) + "\t" + werr;
    }

    // 3. the reports go to the coordinator, which decides
    std::string verdict;
    if (!root) {
        if (!send_str(g, report)) return fail("the group was lost while reporting the file");
        (void) hook("reported");
    } else {
        (void) hook("reported");
        std::vector<std::string> reports((size_t) g.world);
        reports[0] = report;
        bool all = true;
        for (int r = 1; r < g.world; ++r) if (!recv_str(g, r, &reports[(size_t) r])) { all = false; verdict = "fail\trank " + std::to_string(r) + " did not report (lost or hung)"; break; }
        sckp_manifest m;
        if (all) {
            m.id = a.id; m.meta = a.meta; m.meta["generation"] = std::to_string(a.generation);
            for (int r = 0; r < g.world && verdict.empty(); ++r) {
                const auto f = split(reports[(size_t) r], '\t');
                if (f[0] != "ok" || f.size() != 6) { verdict = "fail\trank " + std::to_string(r) + " could not write its state: " + (f.size() > 3 ? f[3] : std::string("malformed report")); break; }
                if (f[1] != std::to_string(a.generation) || f[2] != std::to_string(a.step)) { verdict = "fail\trank " + std::to_string(r) + " reported generation " + f[1] + " step " + f[2] + ", the coordinator is at generation " + std::to_string(a.generation) + " step " + std::to_string(a.step) + " (stale rank refused)"; break; }
                if (f[3] != rank_file_name(r)) { verdict = "fail\trank " + std::to_string(r) + " reported an unexpected file name " + f[3]; break; }
                sckp_file_info fr; fr.name = f[3]; fr.rank = r; fr.size = strtoull(f[4].c_str(), nullptr, 10); fr.sha256 = f[5];
                // the coordinator checks what is on disk, not what the rank says (node-local files: it cannot see them, the rank's own report stands)
                struct stat st;
                if (a.local_files) { if (r == 0 && (stat((stage + "/" + fr.name).c_str(), &st) != 0 || (uint64_t) st.st_size != fr.size)) { verdict = "fail\trank 0's own file is missing or has the wrong size"; break; } m.files.push_back(std::move(fr)); continue; }
                if (stat((stage + "/" + fr.name).c_str(), &st) != 0) { verdict = "fail\trank " + std::to_string(r) + "'s file " + fr.name + " is not visible to the coordinator (" + strerror(errno) + "); --ckpt-dir must be a directory shared by every rank"; break; }
                if ((uint64_t) st.st_size != fr.size) { verdict = "fail\trank " + std::to_string(r) + "'s file has " + std::to_string((long long) st.st_size) + " bytes on disk but the rank wrote " + std::to_string(fr.size); break; }
                if (a.verify_hash) {
                    std::string hex, e2; uint64_t sz = 0;
                    if (!sal_sha256_file(stage + "/" + fr.name, &hex, &sz, &e2) || hex != fr.sha256) { verdict = "fail\trank " + std::to_string(r) + "'s file does not match the hash the rank reported"; break; }
                }
                m.files.push_back(std::move(fr));
            }
        }
        std::string dir;
        if (verdict.empty() && !hook("verified")) verdict = "fail\tsimulated failure after verification";
        if (verdict.empty()) {
            sckp_save_options so;
            so.root = a.root; so.keep_last = a.keep_last; so.is_pinned = a.is_pinned;
            so.crash_hook = [&](const char * ph) { return hook(ph); };
            std::string e2;
            if (!sckp_commit_staged(so, stage, a.step, m, &dir, &e2)) { for (char & c : e2) if (c == '\t' || c == '\n') c = ' '; verdict = "fail\t" + e2; }
            else verdict = "ok\t" + dir;
        }
        if (verdict.compare(0, 4, "fail") == 0) sckp_remove_tree(stage);
    }

    // 4. everyone learns the outcome
    if (g.world > 1 && !bcast_str(g, &verdict)) return fail("the group was lost before the outcome was known");
    const auto f = split(verdict, '\t');
    const bool done = f[0] == "ok" && f.size() >= 2;
    if (a.local_files && g.world > 1) {   // node-local: the manifest travels with the outcome, each leaf publishes its own directory
        std::string mtext;
        if (root && done) { { FILE * mf = fopen((f[1] + "/manifest.json").c_str(), "rb"); if (mf) { char b[4096]; size_t k; while ((k = fread(b, 1, sizeof b, mf)) > 0) mtext.append(b, k); fclose(mf); } } }
        if (!bcast_str(g, &mtext)) return fail("the group was lost before the manifest was known");
        if (!root) {
            if (!done) { sckp_remove_tree(stage); }
            else {
                const std::string fin = a.root + "/" + sckp_dir_name(a.step);
                std::string e3;
                if (rename(stage.c_str(), fin.c_str()) != 0) return fail("cannot publish " + fin + ": " + strerror(errno));
                if (mtext.empty() || !sckp_atomic_write_file(fin + "/manifest.json", mtext, &e3)) return fail("cannot write the manifest into " + fin + ": " + e3);
                sckp_fsync_dir(a.root);
            }
        }
    }
    if (!done) return fail(f.size() > 1 ? f[1] : "failed");
    if (out_dir) *out_dir = f[1];
    return true;
}

bool sckp_dist_open(const std::string & dir, const sckp_identity & want, int rank, sckp_manifest * m, std::string * rank_file, std::string * err) {
    std::string e2;
    if (!sckp_verify(dir, m, &e2)) { if (err) *err = "refusing to resume from " + dir + ": " + e2; return false; }
    if (!sckp_check_identity(*m, want, &e2)) { if (err) *err = dir + ": " + e2; return false; }
    for (const auto & f : m->files) {
        if (f.rank == rank) { *rank_file = dir + "/" + f.name; return true; }
    }
    if (err) *err = dir + ": the manifest lists no state file for rank " + std::to_string(rank);
    return false;
}

bool sckp_verify_rank(const std::string & dir, int rank, sckp_manifest * m, std::string * err) {
    sckp_manifest mm;
    if (!sckp_manifest_read(dir, &mm, err)) return false;
    for (const auto & f : mm.files) {
        if (f.rank != rank) continue;
        std::string hex, e2; uint64_t sz = 0;
        if (!sal_sha256_file(dir + "/" + f.name, &hex, &sz, &e2)) { if (err) *err = dir + ": the state file " + f.name + " of rank " + std::to_string(rank) + " is missing or unreadable"; return false; }
        if (sz != f.size || hex != f.sha256) { if (err) *err = dir + "/" + f.name + ": size or SHA-256 differs from the manifest (the file is corrupt)"; return false; }
        if (m) *m = std::move(mm);
        return true;
    }
    if (err) *err = dir + ": the manifest lists no state file for rank " + std::to_string(rank);
    return false;
}

bool sckp_dist_open_own(const std::string & dir, const sckp_identity & want, int rank, sckp_manifest * m, std::string * rank_file, std::string * err) {
    std::string e2;
    if (!sckp_verify_rank(dir, rank, m, &e2)) { if (err) *err = "refusing to resume from " + dir + ": " + e2; return false; }
    if (!sckp_check_identity(*m, want, &e2)) { if (err) *err = dir + ": " + e2; return false; }
    for (const auto & f : m->files) { if (f.rank == rank) { *rank_file = dir + "/" + f.name; return true; } }
    return false;
}

bool sckp_find_latest_rank(const std::string & root, int rank, std::string * dir, std::string * err) {
    const auto names = sckp_list(root);
    for (auto it = names.rbegin(); it != names.rend(); ++it) {
        if (sckp_verify_rank(root + "/" + *it, rank, nullptr, nullptr)) { *dir = root + "/" + *it; return true; }
    }
    if (err) *err = "no checkpoint under " + root + " whose manifest and file for rank " + std::to_string(rank) + " verify (" + std::to_string(names.size()) + " found)";
    return false;
}
