# Embedding fine-tuning

Newt's training server supports a second fine-tuning task type,
`task=embedding`, alongside the existing `causal_lm` task. It trains a
decoder-only model to produce better retrieval embeddings via supervised
contrastive learning (InfoNCE) on `(query, positive, negatives)` triplets,
and reports IR-style metrics (recall@1, recall@5, MRR) instead of a
next-token accuracy number.

The intended workflow is: start from a decoder model that is already usable
as an embedder via `/v1/embeddings` with `--pooling last` (e.g.
`Qwen3-Embedding-0.6B`), fine-tune it on your own triplets so it ranks your
domain's positives above your domain's hard negatives, then load the saved
GGUF and serve it the same way.

## What the feature does

1. Loads a triplet dataset (JSONL, one query/positive/negatives group per
   line).
2. Tokenizes every sequence (query, positive, each negative) independently,
   each terminated by exactly one EOS token — the same convention
   `/v1/embeddings` inference uses for last-token pooling, so train and
   serve are consistent.
3. Packs sequences into fixed-size token bins (best-fit-decreasing over
   whole `(query, positive, negatives)` groups — a group never spans two
   bins, so in-batch negatives and validation splits stay group-safe).
4. For each bin, runs the model forward, pools each sequence's last-token
   hidden state, RMS-normalizes it, and computes a temperature-scaled
   similarity matrix between queries and all candidates in the bin
   (positives + explicit negatives + optionally every other query's
   positive/negatives as in-batch negatives). The InfoNCE loss is a
   softmax cross-entropy over each query's row of that matrix, with the
   true positive as the label.
5. Backpropagates and takes an optimizer step per bin (same `ggml_opt`
   machinery as `causal_lm` training — AdamW/SGD, grad clipping, LR
   schedule, LoRA or full fine-tune).
6. If `validation_split > 0`, evaluates recall@1, recall@5, and MRR on a
   held-out set of bins after every epoch (and once, as a baseline, before
   the first epoch). Early stopping and best-checkpoint selection are keyed
   on MRR.
7. Saves the final (or best-MRR) weights as a GGUF, exactly like
   `causal_lm` jobs (LoRA adapter file, or full merged model).

## Triplet JSONL schema

One JSON object per line:

```json
{"query": "what is dollar cost averaging", "positive": "Dollar-cost averaging is a strategy of buying a fixed dollar amount of an investment on a regular schedule...", "negatives": ["A brief history of the New York Stock Exchange...", "How to change a flat tire..."]}
```

| Field | Type | Required | Notes |
|---|---|---|---|
| `query` | string | yes | Must be non-empty. |
| `positive` | string | yes | Must be non-empty. The one document that should rank first for `query`. |
| `negatives` | array of strings | no | Explicit hard negatives for this query. Omit or use `[]` to rely purely on in-batch negatives (other queries' positives/negatives in the same bin). Truncated to `max_negatives_per_query` entries if longer. |

Parse errors are 1-indexed by line number and reported as
`"<message> (line N)"` when the job fails (see Troubleshooting below).
Blank lines are skipped, but group ids still track file line numbers, so a
blank line leaves an intentional gap in group id space — this keeps error
messages' reported line numbers matching the true file lines.

## Request

`POST /v1/fine-tuning/jobs` with a JSON body. The embedding task reuses the
same endpoint and top-level shape as `causal_lm` jobs; set `"task":
"embedding"` and point `training_file` at your triplet JSONL.

### Top-level fields

| Field | Type | Default | Notes |
|---|---|---|---|
| `task` | string | `"causal_lm"` | Set to `"embedding"` for this feature. |
| `training_file` | string | — | **Required** for `task=embedding` — local path to the triplet JSONL. (`training_data` / `training_tokens`, used by plain-text `causal_lm` jobs, are not meaningful for triplets and are rejected implicitly by the missing-`training_file` check.) |
| `save_path` | string | `""` | Optional explicit output path for the saved GGUF/adapter. |

### `hyperparameters` — embedding-specific fields

| Field | Type | Default | Notes |
|---|---|---|---|
| `pooling` | string | `"last"` | **Only `"last"` is supported in v1.** Any other value is a 400. |
| `temperature` | float | `0.05` | InfoNCE softmax temperature. Must be `> 0`. Lower = sharper distribution, larger gradients per hard example. |
| `max_negatives_per_query` | int | `4` | Caps how many `negatives` entries from each JSONL line are used (extra entries are silently dropped, not an error). |
| `in_batch_negatives` | bool | `true` | When `true`, every query is also scored against every *other* group's positive/negatives in the same bin, not just its own explicit negatives. When `false`, a query only ranks its own group's candidates (see the warning in Troubleshooting for what this implies about groups with no explicit negatives). |
| `query_prefix` | string | `""` | Prepended to every query string before tokenization (e.g. `"query: "` for models trained with asymmetric prefixes). |
| `document_prefix` | string | `""` | Prepended to every positive/negative string before tokenization (e.g. `"document: "`). |

### `hyperparameters` — shared fields that matter for embedding jobs

| Field | Type | Default | Notes |
|---|---|---|---|
| `n_epochs` | int | `2` | Must be `>= 1`. |
| `learning_rate` | float | `1e-5` | Must be `> 0` unless `auto_lr` is set. For a genuine full fine-tune (F32 base model, see "v1 limitations"), `1e-5`–`5e-5` is a reasonable starting range; a full fine-tune that only trains norm scales (quantized **or F16/BF16** base model) needs a much higher LR (`~1e-2`) to move anything. |
| `validation_split` | float | `0.05` | In `[0.0, 1.0)`. Splits at **bin** granularity (groups never span bins, so a group's negatives/positive always land in the same split). With too few bins, `validation_split` may round down to 0 val bins (skipped) or up to "all but one" bin. |
| `early_stopping_patience` | int | `0` (disabled) | Epochs without a new best val MRR (`min_delta = 0.001`) before stopping. On early stop, the **best-MRR checkpoint** (which may be the pre-training baseline) is restored and saved — the job still ends `COMPLETED` with a valid artifact, it does not end `CANCELLED`. |
| `use_lora` / `lora_rank` / `lora_alpha` | bool / int / float | `false` / `16` / `0.0` | LoRA training shares the same param-filter/adapter code as `causal_lm`. **On this codebase's CPU backend, LoRA training currently crashes** (`GGML_ASSERT(nb00 == ggml_type_size(src0->type))` in a permuted-source `mul_mat`) — this is a pre-existing bug that also affects `causal_lm` LoRA jobs, not specific to embedding training. Use `use_lora=false` (full fine-tune) on CPU, or run LoRA jobs on a GPU backend where it has been exercised successfully. |
| `packing` | bool | forced `true` | Embedding jobs always pack (the design depends on packed-attention isolation between groups); any value you pass is overridden. |
| `completion_only` | bool | forced `false` | Not meaningful for embedding training (no chat template / assistant-turn masking); overridden regardless of what you pass. |
| `weight_decay`, `optimizer`, `warmup_steps`, `max_grad_norm`, `flash_attn`, `ubatch_size`, `context_length`, `auto_lr`, `gradient_checkpointing`, `free_vram` | — | see `causal_lm` docs | Same meaning as for `causal_lm` jobs. Notable defaults for embedding jobs specifically: `warmup_steps` defaults to `min(100, total_steps/10)` (not a flat 100 — a flat 100 would keep tiny embedding jobs at ~0 LR for their entire run); `max_grad_norm` defaults to `1.0` when left unset (packed training without grad clipping is a known divergence source); flash attention defaults to **disabled** for embedding jobs unless you explicitly pass `flash_attn: 1`. |

## Complete curl example

```bash
curl -s http://127.0.0.1:8080/v1/fine-tuning/jobs -d '{
  "task": "embedding",
  "training_file": "/path/to/triplets.jsonl",
  "hyperparameters": {
    "n_epochs": 2,
    "learning_rate": 2e-5,
    "temperature": 0.05,
    "validation_split": 0.1,
    "max_negatives_per_query": 4,
    "in_batch_negatives": true,
    "early_stopping_patience": 3
  }
}'
```

Response (`202`, job queued/running):

```json
{"id":"ftjob-...","object":"fine_tuning.job","status":"pending","task":"embedding", "...": "..."}
```

Poll status:

```bash
curl -s http://127.0.0.1:8080/v1/fine-tuning/jobs/ftjob-XXXX
```

Stream events (SSE):

```bash
curl -s -N http://127.0.0.1:8080/v1/fine-tuning/jobs/ftjob-XXXX/events
```

Once `status` is `"completed"`, the response includes `saved_path` pointing
at the output GGUF (or LoRA adapter). Load it and serve embeddings:

```bash
./build/bin/llama-server -m /path/to/embed-finetune-ftjob-XXXX.gguf \
  --embeddings --pooling last -c 2048 --host 127.0.0.1 --port 8080

curl -s http://127.0.0.1:8080/v1/embeddings -d '{
  "input": "what is dollar cost averaging",
  "model": "embed-finetune-ftjob-XXXX"
}'
```

## Result JSON: `retrieval_metrics`

Once at least one evaluation pass has run (baseline or post-epoch), the job
JSON gains a `retrieval_metrics` object:

```json
"retrieval_metrics": {
  "recall_at_1": 0.5625,
  "recall_at_5": 1.0,
  "mrr": 0.78125,
  "n_queries": 16,
  "best_epoch": 9,
  "best_mrr": 0.84375
}
```

| Field | Meaning |
|---|---|
| `recall_at_1` | Fraction of validation queries whose positive ranked first among all candidates in its bin. |
| `recall_at_5` | Fraction of validation queries whose positive ranked in the top 5. |
| `mrr` | Mean reciprocal rank across validation queries (`1/rank`, averaged). |
| `n_queries` | Number of validation queries the above were computed over. |
| `best_epoch` | 0-based epoch index of the checkpoint that was actually saved (the best-MRR checkpoint), or `-1` if the pre-training baseline was never beaten and got saved instead. Only present once best-checkpoint tracking has run (i.e. a validation split exists). |
| `best_mrr` | The MRR of the saved (`best_epoch`) checkpoint — always equal to `mrr` above, since `retrieval_metrics` describes exactly the weights that were saved. |

Note that `metrics.accuracy` in the top-level `metrics` object also mirrors
the latest MRR (the training dashboard plots `accuracy`; for the embedding
task that column *is* MRR, not token-prediction accuracy).

## Eval metric semantics

- **Ranking is pessimistic on ties.** A candidate's rank is
  `1 + count(other candidates with sim >= positive's sim)`. A tie with the
  positive counts against it — the positive's rank is never better than
  the number of candidates tied with or above it. This means "recall@1"
  under a tie is not credited, which errs toward under-reporting quality
  rather than over-reporting it.
- **MRR is the early-stopping and best-checkpoint metric**, not eval loss.
  Even if `eval_loss` continues to fall, a job stops (or checkpoints) based
  on MRR failing to improve by more than `min_delta = 0.001` for
  `early_stopping_patience` epochs.
- **`best_epoch = -1` means the baseline won.** Before the first optimizer
  step, an eval pass runs on the freshly-loaded (untrained) weights — this
  is the "baseline" and is itself a checkpoint candidate. If no later epoch
  beats it, the job's saved GGUF is honestly the original, untrained model
  (with a `retrieval_metrics.best_epoch = -1` marker so this is visible in
  the API response, not just inferred from a flat metrics curve).
- **Best-checkpoint selection is a snapshot/restore, not per-epoch files.**
  Whenever a validation split exists, every new best-MRR epoch's parameter
  tensors are copied to host RAM (`ggml_backend_tensor_get`); at the end
  of training (whether by early stopping or normal completion) the
  best snapshot is restored into the live model *before* the shared
  save block runs. There is no on-disk history of per-epoch checkpoints —
  only the final best one is ever materialized as a GGUF.

## The RMS-norm / temperature-folding note

The loss subgraph normalizes pooled embeddings with `ggml_rms_norm`
(epsilon `1e-6`), not `l2_norm`. `rms_norm(x) = x * sqrt(n) / ||x||` is a
uniformly-scaled L2 normalize — cosine similarity between two RMS-normed
vectors differs from true cosine similarity between their L2-normed
counterparts by a constant factor of `n_embd` (each vector picks up a
`sqrt(n_embd)` scale). That factor is folded directly into the similarity
scale: `sim = matmul(cand, query) / (temperature * n_embd)`, rather than
normalizing twice or dividing by `n_embd` in two places. `rms_norm` was
chosen over `l2_norm` specifically because it has a CUDA backward kernel
(`RMS_NORM_BACK`) — `l2_norm`'s backward does not — which keeps the whole
training step on-GPU when running on CUDA. This has no effect on the
loss value or the saved model's embeddings (inference-time cosine
similarity between the model's actual outputs is unaffected — the folding
is purely an implementation detail of how the *training* loss is scaled).

## v1 limitations

- **`pooling="last"` only.** No mean-pooling or other pooling strategies
  are supported for training (requesting anything else is a 400 at job
  creation). This must match how the model is served for
  `/v1/embeddings` — Newt's embedding inference also supports last-
  token pooling for decoder models, so this is a train/serve-consistent
  restriction, not an artificial one.
- **Decoder (causal) models only.** The loss subgraph pools a single
  "last token" position per sequence and assumes causal attention over
  a packed multi-sequence bin (the same `kv_unified` machinery LM training
  uses). Encoder-style bidirectional embedding models are out of scope.
- **Packing is forced on.** `packing=true` is set unconditionally for
  embedding jobs regardless of what the request specifies — every job
  packs multiple triplet groups per bin (up to the training context
  length), since a group must fit whole with room for at least one other
  group to get any per-bin contrastive signal (see "degenerate bin"
  below).
- **Single-node only.** Training runs entirely within one
  `llama-server` process against one model instance — there is no
  distributed / multi-GPU / multi-host embedding training path.
- **Full fine-tune only trains F32 tensors — use an F32 GGUF for a real
  full fine-tune.** `llama_set_param` only flags `GGML_TYPE_F32`
  tensors as trainable. On a quantized base model (Q8_0/Q4_K/...) *and
  also on an F16/BF16 base model*, the weight matrices are frozen and a
  "full fine-tune" request silently reduces to training just the ~hundred
  F32 RMSNorm scale vectors (a real but very limited capacity update; it
  needs a much higher learning rate, around `1e-2`, to move metrics at
  all). The non-F32-model warning fires for both quantized models
  (bytes/param < 1.9) and F16/BF16 models (2.0 bytes/param) — the
  heuristic threshold is 3.9 bytes/param, so only F32-dominant checkpoints
  land above it and skip the warning. For a genuine all-weights
  fine-tune, convert the base model with `--outtype f32`
  (`python3 convert_hf_to_gguf.py <hf-dir> --outfile model-f32.gguf
  --outtype f32`). LoRA training trains real low-rank adapters regardless
  of base-model dtype and doesn't hit this limitation — but see the CPU
  LoRA crash noted above.
- **Embedding LoRA on CUDA can hang with CUDA graphs enabled.** GPU
  validation found that `use_lora=true` embedding jobs on the CUDA backend
  livelock at the second `opt_embd_step` (CUDA graph capture over the
  LoRA-pair subgraph never signals completion; the GPU sits at 0% SM). The
  server emits: *"embedding LoRA training on CUDA is known to hang with
  CUDA graphs enabled — if this job stalls, restart the server with
  `GGML_CUDA_DISABLE_GRAPHS=1` (see docs/embedding-finetune.md)"*. Workaround:
  restart `llama-server` with `GGML_CUDA_DISABLE_GRAPHS=1` set — the
  same LoRA job then completes normally (adapter saves, metrics improve).
  **Full fine-tuning on CUDA is unaffected** — only the LoRA path with CUDA
  graphs enabled hangs. Root-causing the CUDA graph capture vs. the LoRA
  training graph is tracked as a follow-up, not fixed here.

## Troubleshooting

All error responses use the shape
`{"code": <status>, "message": "<text>", "type": "invalid_request_error"}`.
Messages below are verbatim from `tools/server/server-training.cpp`
unless noted as a runtime failure (job ends `FAILED` with `error` set,
rather than a `400` at job-creation time).

| Message | Cause | When |
|---|---|---|
| `task must be 'causal_lm' or 'embedding'` | `task` field is neither recognized value. | 400, job creation |
| `embedding task supports only pooling='last' in v1` | `hyperparameters.pooling` set to anything other than `"last"`. | 400, job creation |
| `embedding task requires 'training_file' (triplet JSONL)` | `task=embedding` but no `training_file` given (or it's empty). | 400, job creation |
| `temperature must be > 0` | `hyperparameters.temperature <= 0`. | 400, job creation |
| `<message> (line N)` (e.g. `missing or empty 'query' field (line 7)`, `malformed JSON (line 3)`, `'negatives' must be an array (line 12)`, `'negatives' entries must be strings (line 12)`, `cannot open file: <path> (line 0)`) | Triplet JSONL parse error at the given 1-indexed line. | Runtime failure, job `FAILED` |
| `group <id> has <N> tokens, exceeding bin_size <bin_size>` (**oversized-group error**) | A single `(query, positive, negatives)` group's total token count exceeds the training context length (bin size) — a group can never span two bins, so it must fit alone. Shorten the texts, reduce `max_negatives_per_query`, or raise `context_length`. | Runtime failure, job `FAILED` |
| `embedding training requires a model with an EOS token (used as the sequence terminator and pooling anchor)` | Base model's vocab has no EOS token defined. | Runtime failure, job `FAILED` |
| `no trainable bins: every packed bin was degenerate (single group, no explicit negatives)` | After skipping degenerate bins (see next row), nothing was left to train on — e.g. a tiny dataset with `in_batch_negatives=false` and no explicit negatives anywhere. | Runtime failure, job `FAILED` |
| `NaN/Inf loss or allocation failure at bin <k> (epoch N) — training stopped` (log event) and `embedding training step failed at bin <k> of epoch <N> (non-finite loss or allocation failure)` (thrown error) (**non-finite-loss failure**) | A training step produced a non-finite loss (numerical divergence, or a graph allocation failure surfacing as the same guard). Training is cancelled immediately rather than continuing. Try a lower learning rate, `max_grad_norm=1.0` (the default), or check for degenerate/duplicate text in the dataset. | Runtime failure, job `FAILED` |

### Non-fatal warnings (logged + emitted as `warn`-level events, training continues)

| Message (log form) | Cause |
|---|---|
| `full fine-tune on a non-F32 model trains norm scales only (~0.01% of params) — use an F32 GGUF or LoRA for meaningful fine-tuning` (**non-F32-model warning**) | `use_lora=false` against a base model whose average bytes/parameter is below 3.9 — this covers both quantized models (< ~1.9 bytes/param) and F16/BF16 models (2.0 bytes/param); see "v1 limitations" above. Only F32-dominant checkpoints (≈4.0 bytes/param) skip this warning. |
| `training: in_batch_negatives=false and N/M triplet groups have no explicit negatives — those queries have no contrastive signal` | With `in_batch_negatives=false`, a query only competes against its own group's candidates; a group with an empty `negatives` array then has exactly one candidate (its positive) and contributes zero gradient. |
| `training: skipped N degenerate bin(s) (< 2 groups, no explicit negatives)` (**degenerate-bin warning**) | A packed bin ended up with only one triplet group and that group had no explicit negatives — every query in the bin would trivially rank its only candidate first, giving zero loss and zero gradient. Such bins are dropped before training rather than wasting a step on them. If *every* bin is dropped this way, training fails with the `no trainable bins` error above. |
| `embedding LoRA training on CUDA is known to hang with CUDA graphs enabled — if this job stalls, restart the server with GGML_CUDA_DISABLE_GRAPHS=1 (see docs/embedding-finetune.md)` (**CUDA LoRA graph-hang warning**) | `use_lora=true` and the CUDA backend is in use (and `GGML_CUDA_DISABLE_GRAPHS` isn't already set) — GPU validation found this combination can livelock at the second `opt_embd_step` with the GPU idle at 0% SM. Full fine-tuning on CUDA is unaffected. If the job appears stuck (no progress events for several minutes), restart the server with `GGML_CUDA_DISABLE_GRAPHS=1` and re-submit; the job then completes normally. |

## Related

- InfoNCE loss subgraph: `include/llama-embed-train.h`,
  `src/llama-embed-train.cpp`
- Triplet loading / bin packing: `common/embed-train-data.{h,cpp}`
- Retrieval metrics: `common/embed-eval.{h,cpp}`
- Context-level training driver:
  `llama_opt_embd_init` / `_step` / `_encode` in
  `src/llama-context.{h,cpp}`
- Server job orchestration: `run_embedding_training` in
  `tools/server/server-training.cpp`
- PyTorch parity script: `scripts/embed-parity-test.py`
