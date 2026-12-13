#pragma once

// Training checkpoints: a directory  <root>/ckpt-<step, 10 digits>/  holding
//   manifest.json            the commit marker, written LAST (atomically) and listing every other file with its size and SHA-256
//   state-rank<RRRR>.sckp    one container of NAMED blobs per rank: tensors (any dtype, any shape) and opaque byte blobs. Rank 0 holds the replicated state;
//                            under ZeRO / TP sharding every rank adds its own file and lists it in "shards" (the manifest names the files, nothing here depends on how
//                            the sharding is done).
//
// What a checkpoint is made of is NOT fixed by this file: trainable parameters, optimizer state (AdamW m / v, any future optimizer's tensors), the step, the LR
// schedule position, RNG states, the data-loader position are all just entries by name, so a new optimizer or dtype needs no format change.
//
// Atomicity: the directory is built as <root>/.tmp-ckpt-<step>-<pid>/ (every file written, fsync'ed, hashed while written), the manifest goes in last, the
// directory is fsync'ed and RENAMED to its final name, then the root is fsync'ed. A crash at any point leaves either the previous checkpoints untouched plus a
// .tmp-* directory (ignored, swept by the next save), or a complete new checkpoint. A checkpoint without a verifying manifest does not exist as far as resume
// is concerned.

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

struct sckp_entry {
    std::string          name;
    std::string          dtype;     // "f32", "f16", "bf16", "i32", "i64", "u8", ... free text; the loader checks it against what it expects
    std::vector<int64_t> shape;     // may be empty (a blob)
    uint64_t             nbytes = 0;
    uint64_t             offset = 0; // reader: where the payload starts in the file
};

// The identity a checkpoint must match to be resumed.
struct sckp_identity {
    std::string model_id;      // e.g. a hash of the model's tensor names + shapes (caller-defined, opaque)
    std::string config_hash;   // hash of every setting that changes the numerics (lr schedule, optimizer, rank, ...)
    int         world_size = 1;
    std::string layout;        // "replicated" | "tp" | "zero" ... free text: what the shard files mean
};

struct sckp_file_info {
    std::string name;          // file name inside the checkpoint directory
    uint64_t    size = 0;
    std::string sha256;
    int         rank = -1;     // -1: not a per-rank state file
};

struct sckp_manifest {
    int                         version = 1;
    int64_t                     step = 0;
    std::string                 created_utc;
    sckp_identity               id;
    std::map<std::string, std::string> meta;   // small scalars: "epoch", "lr_step", "data_pos", ... (strings; see the helpers below)
    std::vector<sckp_file_info> files;
};

// ---- writing ----
class sckp_file_writer {
public:
    ~sckp_file_writer();
    bool open(const std::string & path, std::string * err);
    bool add(const std::string & name, const std::string & dtype, const std::vector<int64_t> & shape, const void * data, uint64_t nbytes, std::string * err);
    bool add_blob(const std::string & name, const std::string & bytes, std::string * err) { return add(name, "blob", {}, bytes.data(), bytes.size(), err); }
    bool close(std::string * err);   // writes the footer, fsyncs, closes
    uint64_t size() const { return bytes_; }
private:
    int      fd_ = -1;
    std::string path_;
    uint64_t bytes_ = 0;
    std::vector<sckp_entry> entries_;
    bool     bad_ = false;
    bool     write_all(const void * p, size_t n, std::string * err);
};

// Called by the training loop on the process that writes. `fill` receives a writer for this rank's state file(s).
struct sckp_save_options {
    std::string   root;
    int           keep_last = 0;        // > 0: delete all but the newest K valid checkpoints after a successful save (never the one just written)
    // TEST ONLY: called with a phase name ("file_written", "manifest_written", "before_rename", "after_rename"); returning false aborts the save at that point
    // as a crash would (nothing is cleaned up, the .tmp directory stays)
    std::function<bool(const char * phase)> crash_hook;
    // checkpoint directory names ("ckpt-0000000042") that retention must not delete: the S3 uploader is still reading them
    std::function<bool(const std::string & name)> is_pinned;
};

struct sckp_saver {
    sckp_save_options opt;
    // Save one checkpoint. `files` are the per-rank state files, produced by the callbacks (rank, writer). Returns the final directory in *out_dir.
    bool save(int64_t step, const sckp_identity & id, const std::map<std::string, std::string> & meta,
              const std::vector<std::pair<int, std::function<bool(sckp_file_writer &, std::string *)>>> & ranks,
              std::string * out_dir, std::string * err);
};

// The commit point shared by the single-process saver and the distributed one: `m` lists the finished, hashed files that sit in `tmp_dir`; writes the manifest
// (atomically, LAST), renames tmp_dir to the final name, fsyncs the root and applies the retention in opt.
bool sckp_commit_staged(const sckp_save_options & opt, const std::string & tmp_dir, int64_t step, sckp_manifest & m, std::string * out_dir, std::string * err);
bool sckp_remove_tree(const std::string & path);
// Removes the leftovers of crashed saves (.tmp-ckpt-*) under root, except the one named `keep`; returns how many were removed.
int  sckp_sweep_staging(const std::string & root, const std::string & keep);

// ---- reading ----
std::string sckp_dir_name(int64_t step);
bool        sckp_manifest_read(const std::string & dir, sckp_manifest * m, std::string * err);          // parses only
bool        sckp_verify(const std::string & dir, sckp_manifest * m, std::string * err);                  // parse + size + SHA-256 of every listed file
// The newest checkpoint under root that verifies; corrupt / incomplete ones are skipped and named in *skipped.
bool        sckp_find_latest(const std::string & root, std::string * dir, std::vector<std::string> * skipped, std::string * err);
std::vector<std::string> sckp_list(const std::string & root);   // final checkpoint directory names, oldest first (verified or not)
// Resolve "latest", a checkpoint directory, or a root containing checkpoints.
bool        sckp_resolve(const std::string & spec, const std::string & default_root, std::string * dir, std::string * err);
// Refuses (with the reason) a checkpoint whose identity differs from `want`.
bool        sckp_check_identity(const sckp_manifest & m, const sckp_identity & want, std::string * err);

class sckp_file_reader {
public:
    ~sckp_file_reader();
    bool open(const std::string & path, std::string * err);   // parses the index (footer); does not hash: sckp_verify did
    const std::vector<sckp_entry> & entries() const { return entries_; }
    const sckp_entry * find(const std::string & name) const;
    bool read(const sckp_entry & e, void * dst, uint64_t cap, std::string * err);
    bool read_range(const sckp_entry & e, uint64_t off, uint64_t n, void * dst, std::string * err);   // bytes [off, off+n) of the payload
    bool read_blob(const std::string & name, std::string * out, std::string * err);
private:
    int fd_ = -1;
    std::string path_;
    std::vector<sckp_entry> entries_;
};

// meta helpers
std::string sckp_meta_i64(int64_t v);
bool        sckp_meta_get_i64(const std::map<std::string, std::string> & m, const std::string & k, int64_t * v);
bool        sckp_fsync_dir(const std::string & dir);
bool        sckp_atomic_write_file(const std::string & path, const std::string & bytes, std::string * err);   // temp + fsync + rename + fsync(dir)
std::string sckp_hash_config(const std::vector<std::pair<std::string, std::string>> & kv);                 // sha256 over "k=v\n" lines, sorted by key
