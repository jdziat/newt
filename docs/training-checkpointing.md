# Training checkpoints and S3 backups

`llama-finetune` can save its **complete training state** periodically, resume from it so that the loss curve continues bit for bit, and copy every
checkpoint to S3-compatible object storage (S3-compatible object storagecloud Object Storage, MinIO, Ceph RGW, AWS S3) from a background thread.

Contents: [what a checkpoint is](#what-a-checkpoint-is) - [flags](#flags) - [resume](#resume) - [the format](#the-format) - [S3 backup](#s3-backup) -
[S3-compatible object storagecloud setup](#ovhcloud-object-storage-setup) - [what is verified and what is not](#what-has-been-verified-and-what-has-not) - [tests](#tests)

## What a checkpoint is

A checkpoint is a directory `ckpt-<step, 10 digits>/` under `--ckpt-dir`:

```
ckpt-0000000040/
  manifest.json            written LAST, atomically: the commit marker. Lists every other file with size + SHA-256; ends with its own SHA-256
  state-rank0000.sckp      named blobs (tensors of any dtype / shape, opaque byte blobs)
```

What is inside the state file, by name:

| entry | content |
|---|---|
| `param.<tensor name>` | every trainable tensor, raw bytes, dtype and shape recorded (F32, F16, BF16, ...) |
| `opt.<param>.m`, `opt.<param>.v` (and `.row`, `.col`, `.master`, ... for the other optimizers) | the AdamW first / second moments (whatever the optimizer lists: a new optimizer's tensors are saved by the same code) |
| `opt.iter` | the optimizer's iteration counter (AdamW bias correction) |
| `opt.rng` | the optimizer context's random generator (dataset shuffling) |
| manifest `meta` | `lr_step` (global optimizer step), `epoch`, `window` (the data-loader position inside the epoch), `windows_per_epoch`, `opt_iter` |
| manifest `identity` | `model_id` (names / dtypes / shapes of the trainable set + the model file size), `config_hash` (every setting that changes the numerics + a SHA-256 of the corpus tokens), `world_size`, `layout` |

The data order of `llama-finetune` is deterministic (sequential windows, per-rank shards under data parallelism), so the data-loader position is `(epoch, window)`.

### Atomicity

1. every file is written into `.tmp-ckpt-<step>-<pid>/`, `fsync`ed, and hashed;
2. `manifest.json` is written into it (temp file + `fsync` + rename), the directory is `fsync`ed;
3. the directory is **renamed** to `ckpt-<step>` and the parent is `fsync`ed.

A crash (or `kill -9`) at any point leaves the previous checkpoints untouched plus a `.tmp-*` directory that the next save sweeps. A directory without a verifying manifest is not
a checkpoint: `--resume latest` skips it (and says so) and takes the newest one that verifies.

## Flags

| flag | meaning |
|---|---|
| `--ckpt-dir DIR` | where the `ckpt-*` directories live |
| `--save-every N` | save after every N optimizer steps (and at the end of the run) |
| `--keep-last K` | keep the newest K local checkpoints (a checkpoint the uploader still reads is never deleted) |
| `--resume PATH\|latest` | continue from a checkpoint directory, from the newest valid one in `--ckpt-dir` (`latest`, or a bare `--resume` with `--ckpt-dir`), or from a root containing checkpoints |
| `--restore-s3 s3://BUCKET/PREFIX[/ckpt-N]` | download + verify a checkpoint into `--ckpt-dir` and resume from it |

Data parallel (`--dp-*`): every rank holds the same parameters and optimizer state (verified every step), so rank 0 writes; all ranks load the same checkpoint on resume (put
`--ckpt-dir` on a shared file system, or copy the directory to every node). Tensor parallel (`--tp N`): see below. `--ep` (expert parallel) is refused: its expert shards differ per rank.

### Tensor parallel

Under `--tp N` every checkpoint is a **sharded generic checkpoint** (layout `tp-sharded`): every rank writes its own `state-rankRRRR.sckp` holding its local adapter tensors (`local.*`) and its own optimizer state
(`opt.*`, through the same writer the single-process checkpoint uses), and rank 0's file also holds the gathered full F32 adapter (`param.*`, what an export or a non-TP resume reads). Every optimizer
(`adamw`, `sgd`, `sgdm`, `lion`, `adafactor`, `adamw8bit`), every adapter dtype (`f32`, `bf16`, `f16`) and `--master-weights fp32` therefore resume **exactly**: moments, factors, 8-bit blocks and scales,
FP32 master copies and the stochastic-rounding state are all part of the rank files. A **shared file system** (or one `--ckpt-dir` visible to every rank) is required: the ranks write into one staging directory,
each reports (ok, generation, step, file name, size, SHA-256) to rank 0, rank 0 re-reads and verifies every file, writes `manifest.json` last and renames the directory (the distributed publication protocol, `src/llama-ckpt-dist.cpp`).
A rank that fails or dies at any phase leaves the previous checkpoint as the newest complete one; the staging directory is swept by the next run.
`--resume latest|PATH`: rank 0 verifies the checkpoint and broadcasts the directory, every rank restores its own file. The legacy `--lora-init CKPT --resume` still works and says that the moments restart.
The manifest lists `world_size = N ranks` and layout `tp-sharded`; resuming with another number of ranks is refused ("resharding is not supported").

### Optimizers and dtypes (single process and data parallel)

A checkpoint stores whatever `ggml_opt_state_named_*` lists: AdamW `m` / `v`, Lion `m`, SGDM `buf`, Adafactor `row` / `col` / `scratch`, 8-bit AdamW `m_q` / `m_s` / `v_q` / `v_s`, and the F32 `master` copies of
`--master-weights fp32`, plus the step counter (`opt.iter`, which drives the bias correction and the stochastic-rounding stream) and the data-shuffling RNG. `--sr-seed`, `--master-weights`, `--adapter-dtype` and `--q8-block`
are part of the run identity: resuming with another value is refused ("configuration differs"), because the continuation would silently be a different run.
`test-ckpt-opt` and `test-train-ckpt-cli` check bit-exact resume for every optimizer x {F32, BF16 + stochastic rounding, BF16 + FP32 master} on the CPU, with the RED half (the same resume without the optimizer state differs).

### ZeRO

`--zero 1|2|3` shards the optimizer state (and, at stage 3, the parameters) over the ranks. `--ckpt-dir` / `--save-every` / `--resume` / `--restore-s3` work with it: every rank writes its own slices
(`zs.<i>` entries plus `zs.index`, `opt.iter` and the generator state) into the shared staging directory with the same publication protocol as `--tp`, rank 0 also writes the gathered adapter; the layout is `zero<stage>`.
A base-weight stage 3 run (full fine-tune, `--zero 3` without `--lora-rank`) writes `pshard.*` entries instead: every rank stores only its own shard of every parameter plus its optimizer slices, and rank 0 writes no full parameter copy; the resume stages each rank's shard before the first graph is built. A resume needs the same world size and stage (anything else is refused, naming the difference). `--zero-state-save` / `--zero-state-load` (`--zero-state-format full`) remain for moving a state between world sizes.

### Fencing, progress and abort

`--generation N` stamps a run with its generation: the data-parallel handshake carries it, a rank of an older generation is refused at the join and at every checkpoint publication (`<ckpt-dir>/generation` only moves forward).
`--progress-dir DIR` makes every rank write `g<gen>-rank<R>.progress` (step, the collective it is in, a timestamp) atomically every few seconds from its own thread, so a supervisor can tell a rank that is slow from one that is stuck.
An `abort-g<gen>` marker in that directory makes every rank abort its communicator (a group abort). This is the library side only (`src/llama-train-progress.h`); the supervisor that uses it is a later work package.
`--backup-abort-stale-hours H` aborts the unfinished multipart uploads under the backup prefix older than H hours when the uploader starts (the listing is paged over every page).

## Tests

| test | what it proves |
|---|---|
| `test-ckpt` (+ `tests/run-ckpt-mutations.sh`) | SHA-256 / HMAC / MD5 vectors, container round trip, atomic save under a crash at every phase and under a real `SIGKILL`, corruption of the manifest and of state files, identity refusals, retention; mutations of the checksum verify and the atomic rename are caught |
| `test-ckpt-opt` | bit-exact resume of every optimizer x {F32, BF16 + stochastic rounding, BF16 + FP32 master, F16 + accumulation + clipping}; resuming without the optimizer state (or with another `sr_seed`) differs (not vacuous); mismatching optimizer state is refused |
| `test-train-ckpt-cli` | `llama-finetune` end to end: equal loss at every step and a byte-identical adapter after `--resume`, also after a SIGKILL; refusals; `--keep-last` |
| `test-tp-ckpt-cli` (pairwise by default, every combination with `TP_CKPT_MATRIX=full`) | 6 optimizers x 5 dtype configs x world 2/3 resume byte-identically with the sharded checkpoint, kills of each rank at each publication phase; the same under `--tp 3` with the AdamW moments; the adapter-only resume measurably differs; optimizers / dtypes the TP checkpoint does not carry are refused |
| `test-dist-ckpt` | the ZeRO 1/2/3 and distributed-save protocol: a pairwise matrix of optimizers x dtypes x stages x world sizes by default (nightly), the full Cartesian set with `DIST_CKPT_MATRIX=full` (weekly); a kill of every rank at every phase leaves one complete verified checkpoint and a recovered resume byte-identical to the uninterrupted run; stale generations refused |
| `test-train-progress` | progress files, silence detection, generation fencing and the group abort |
| `test-s3-backup` | the injected-fault retry check against the real store (see above); skipped without the secrets file |
| `test-s3-backup` (+ `tests/run-s3-mutations.sh`) | SigV4 vectors, multipart, retries and failure injection, resume of parts, restore, async non-blocking, secrets never in logs; TLS: default policy rejects a self-signed, an untrusted-CA and a wrong-host certificate (once, not retried), accepts the CA-signed one with the CA file, `insecure` warns; redirects not followed; hostile body / slow-loris bounded; hostile listings (`..`, foreign prefixes) cannot make a restore touch anything outside its directory; mutations of ETag / hash verification, retries, part reuse, redaction, manifest order, TLS verification, redirects, body cap, deadline, restore names are caught |
| `test-train-s3-cli` | backup + restore through the real program against the fake store, remote retention, dead endpoint / wrong or missing credentials, no secret anywhere; the same over **https with a locally generated CA** (refused without `--backup-ca-file`, restore over TLS, `--backup-insecure`) |
