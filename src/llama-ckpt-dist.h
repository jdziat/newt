#pragma once

// Distributed publication of one checkpoint (P3b of the robust-platform plan). Every rank stages and fsyncs ITS OWN state file for one (generation, step) in the
// SAME staging directory <root>/.tmp-ckpt-<step>-g<generation>/; the coordinator (rank 0) then checks that every rank reported a complete file of the right
// generation and step, verifies the files on disk (size, and SHA-256 unless verify_hash is off), writes manifest.json LAST and atomically renames the staging
// directory to ckpt-<step>. Nothing is visible to resume before that rename; a crash of any rank, at any phase, leaves the previous checkpoints and a staging
// directory the next save sweeps.
//
// --ckpt-dir must be one directory every rank can read and write (a shared file system): the coordinator verifies files other ranks wrote. A coordinator that
// cannot see a rank's file refuses the save with a message that says so.
//
// The transport is whatever carries rank-to-rank bytes (the tp_comm star of the TP / DP code, see sckp_dist_group_tp); the protocol only needs "leaf -> rank 0",
// "rank 0 -> leaf" and "rank 0 -> all".

#include "llama-ckpt.h"

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

class tp_comm;

struct sckp_dist_group {
    int rank  = 0;
    int world = 1;
    std::function<bool(const void * buf, size_t n)> send_to_root;       // a leaf sends exactly n bytes to rank 0
    std::function<bool(int from, void * buf, size_t n)> recv_from_rank; // rank 0 receives exactly n bytes from a leaf
    std::function<bool(void * buf, size_t n)> broadcast;                // rank 0 sends n bytes to every leaf; a leaf receives them
};

// The group of a tp_comm star (rank 0 is the hub).
sckp_dist_group sckp_dist_group_tp(tp_comm & comm);

struct sckp_dist_save_args {
    std::string root;                       // --ckpt-dir, shared by all ranks
    int         keep_last = 0;              // retention (rank 0)
    std::function<bool(const std::string &)> is_pinned;   // checkpoint names the uploader still reads
    int64_t     step = 0;
    uint64_t    generation = 0;             // the training generation (P3c-lib fencing): a rank whose generation differs from the coordinator's is refused
    sckp_identity id;
    std::map<std::string, std::string> meta;
    // fills this rank's state file
    std::function<bool(int rank, sckp_file_writer &, std::string *)> write_rank;
    bool        verify_hash = true;         // the coordinator re-hashes every file (off: size only)
    // NODE-LOCAL FILES (a cluster without a shared file system, W13 M7): every rank stages and keeps its file under ITS OWN `root` (the same path on every node, a different disk). The coordinator cannot see
    // the other ranks' files, so it trusts the size and SHA-256 each rank computed from its own file after closing it; it writes the manifest, then broadcasts it, and every rank renames its staging directory
    // to ckpt-<step> and writes manifest.json into it. A node then holds the manifest and its own file; the operator copies the other files around (ci/w13_ep_ring.py --ckpt-local) before a resume that needs them.
    bool        local_files = false;
    // TEST ONLY: called on every rank at "staged" (before any file), "writing" (the file is open, nothing in it yet), "file_written" (file closed and fsynced, not yet reported), "reported" and, on rank 0 only,
    // "verified", "manifest_written", "before_rename", "after_rename". Returning false makes that rank fail the save at that point (it still tells the group, so
    // nothing hangs); a test that wants a hard kill calls _exit itself.
    std::function<bool(int rank, const char * phase)> hook;
};

// Collective: every rank calls it with the same step / generation. Returns true on every rank only if the checkpoint was published; on failure no checkpoint
// of this step exists. *out_dir is the final directory (every rank).
bool sckp_dist_save(const sckp_dist_group & g, const sckp_dist_save_args & a, std::string * out_dir, std::string * err);

// Reads the manifest of `dir`, verifies it as a whole (every listed file) and returns this rank's state file path. Refuses a checkpoint whose identity
// differs from `want` or whose manifest lists no file for the rank.
bool sckp_dist_open(const std::string & dir, const sckp_identity & want, int rank, sckp_manifest * m, std::string * rank_file, std::string * err);

// The same for a node-local checkpoint (SaveArgs::local_files): the manifest is read and this rank's own file is checked (size and SHA-256); the other ranks' files are not required to be present.
bool sckp_dist_open_own(const std::string & dir, const sckp_identity & want, int rank, sckp_manifest * m, std::string * rank_file, std::string * err);
// Checks the manifest and the file of `rank` only (no identity).
bool sckp_verify_rank(const std::string & dir, int rank, sckp_manifest * m, std::string * err);
// The newest checkpoint under root whose manifest parses and whose file for `rank` verifies.
bool sckp_find_latest_rank(const std::string & root, int rank, std::string * dir, std::string * err);
