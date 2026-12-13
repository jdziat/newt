#pragma once

// Resharding of a full-weight expert-parallel checkpoint (W13 M7): the state files of a world of N_a ranks are cut again for a world of N_b ranks.
//
// What an EP checkpoint holds (examples/training/finetune-ckpt.cpp): every rank's file has "param.<name>" for every trainable tensor and "opt.<param>.<key>" for
// every optimizer state tensor, "opt.iter" and "opt.rng". A routed-expert stack (name contains "_exps.weight", ggml [k, m, E_local]) and ALL optimizer state of such a
// stack are EXPERT-LOCAL: the slowest dimension is the expert, every state tensor of every rule (AdamW m / v / master, Adafactor row / col / scratch, MeqMuon buf, NorMuon
// buf / row) holds one equal-sized record per expert, in local-expert order. Everything else is REPLICATED (identical on every rank, checked each step by
// ep_post_step) and is taken from the file of old rank 0.
//
// The cut is by GLOBAL expert id: the new rank r owns the experts target.global(r, i), i < target.count(r); expert e lives in old rank old.owner(e) at slot old.local(e).
// Each record is copied byte for byte (a ranged read of the old file): nothing is converted, nothing is summed, so the resharded state is exactly the slice of the
// gathered state. A rank reads only the bytes it owns (plus the replicated tensors).
//
// A world of one process that is not expert parallel (layout "replicated", every expert resident) is the degenerate case on either side: 3 -> 1 gathers, 1 -> 3 scatters.

#include "llama-ckpt.h"
#include "llama-ep.h"

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

// A routed-expert stack: its optimizer state follows the experts
bool sckp_ep_is_expert_param(const std::string & name);

// manifest meta written by an EP save (and by a single process save of an MoE): the layout of the files, so a loader can cut them again
//   "ep_world" (the number of ranks), "ep_experts" (the global expert count), "ep_interleaved" (0 contiguous, 1 interleaved)
void sckp_ep_meta_put(std::map<std::string, std::string> & meta, int world, int64_t n_experts, bool interleaved);

struct sckp_ep_source {
    std::string              dir;
    sckp_manifest            m;
    ep_layout                lay;     // the layout the files were written with (rank unused)
    std::vector<std::string> files;   // the state file of every old rank
};

// True when `m` (a verified or merely parsed manifest) was written by a world or an expert layout that differs from the run described by `want` / `want_interleaved`,
// and both sides are expert parallel or single process (ZeRO / TP layouts never reshard here).
bool sckp_ep_wants_reshard(const sckp_manifest & m, const sckp_identity & want, bool want_interleaved);

// The identity check of a resharded resume: the model, the trainable set and the numerics must match; the world size and the layout name ("ep" / "replicated") may differ.
bool sckp_ep_check_identity(const sckp_manifest & m, const sckp_identity & want, std::string * err);

// Verifies the checkpoint as a whole (every listed file, SHA-256), checks the identity above, reads the old layout from the manifest meta (or infers it from the files
// of a checkpoint written before M7: contiguous layout assumed) and returns the source.
bool sckp_ep_source_open(const std::string & dir, const sckp_identity & want, sckp_ep_source * out, std::string * err);
// The same for a list of per-rank files without a manifest (tests).
bool sckp_ep_source_from_files(const std::vector<std::string> & files, int64_t n_experts, bool interleaved, sckp_ep_source * out, std::string * err);

// Receives every entry of the new rank's state: "param.<name>", "opt.<name>", "opt.iter", "opt.rng", in the order of old rank 0's file.
using sckp_ep_sink = std::function<bool(const std::string & name, const std::string & dtype, const std::vector<int64_t> & shape, const void * data, size_t nbytes, std::string * err)>;

// Reads the entries the NEW rank `target.rank` of `target` holds. `mutant` is for tests: 1 = the old owner map is read as if the layout were the other one, 2 = the new rank cuts
// the other layout. Both are WRONG owner maps and must make every comparison against the gathered state fail.
bool sckp_ep_reshard_read(const sckp_ep_source & src, const ep_layout & target, const sckp_ep_sink & sink, int mutant, std::string * err);

// The data position after a change of world size. The training windows are dealt out as window k = step * world + rank, so a position of `window` steps at `old_world` ranks
// has consumed the windows [0, window * old_world) of the epoch; the new world continues at step (window * old_world) / new_world. That must be a whole number:
// otherwise the checkpoint cannot be continued without skipping or repeating windows, and this says so.
struct sckp_ep_cursor { int64_t step = 0; int64_t epoch = 0; int64_t window = 0; };
bool sckp_ep_map_cursor(int64_t old_world, int64_t epoch, int64_t window, int64_t new_world, int64_t new_windows_per_epoch, sckp_ep_cursor * out, std::string * why);
