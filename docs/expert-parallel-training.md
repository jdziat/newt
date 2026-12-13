# Expert-parallel (EP) training of MoE models (native path)

Status: design written first, then implemented in `src/llama-ep.{h,cpp}`. Section 9 lists what is and is not covered.

## 1. What EP is here

Without EP every rank holds every expert of every MoE layer. With EP over N ranks, rank r owns E_r of the E routed experts of EVERY MoE layer (gate, up, down),
and only those weights live on that rank. Everything else (embedding, attention, norms, router, shared expert, LoRA adapters) is replicated, and every rank
trains on its OWN window of the dataset, exactly like data parallelism. A token whose router selected an expert owned by another rank is sent there, computed there
and sent back. So EP is "data parallel for the dense part, sharded for the experts", the Switch / DeepSpeed-MoE arrangement.

Why: DS4 Flash is about 155 GB of routed experts. At EP=3 a rank holds about 52 GB of them; at TP=3 a rank also holds a third of every expert (the same bytes) but
needs two all-reduces per layer over the whole residual and cannot train on distinct data per rank. EP trades those all-reduces for two all-to-alls of only the
routed rows (see the table in `docs/multi-gpu-training.md`).

## 2. Partition

`ep_layout{n_expert, n_ranks, rank, interleaved}`:

- contiguous (default): the first `E mod N` ranks own `ceil(E/N)` consecutive experts, the others `floor(E/N)`. Contiguous experts are one contiguous byte range of the
  GGUF tensor `[k, m, E]`, so a loader reads a shard with one seek.
- interleaved: expert e belongs to rank `e mod N`, local index `e div N`.
- `owner(e)`, `local(e)`, `global(rank, i)`, `count(rank)` are the only places that know the mapping. E must be at least N (a rank with no expert is refused).

## 3. Forward, two modes

The router runs on every rank on its own tokens (replicated weights, so the same function). It yields `ids [K, T]` (global expert ids) and `weights [1, K, T]`.

### mode `a2a` (the target)

1. `ep_dispatch`: every (token, slot) pair is a row `[x_t, expert id]`. Pairs are ordered by (destination rank, token, slot), an all-to-all with variable split sizes
   moves them. The receiver gets rows ordered by (source rank, sender order). No capacity, no drop: the receive buffer holds `cap_rows` rows, default the worst case
   `N * T * K`. A row count above `cap_rows` (only possible with a user-chosen smaller `cap_rows`) FAILS the step, it never drops a token. Rows past the received count are
   zero padding with local id 0.
2. `ep_dispatch_ids`: the local expert index of every received row (`local(id)`), 0 for padding.
3. The local experts run once over all received rows: `mul_mat_id(local shard, rows, local ids)` for up and gate, the activation, `mul_mat_id` for down. The rows are
   independent, so every row gets the bits it would get in a single process (same kernel, same expert bytes).
4. `ep_combine`: the reverse all-to-all returns each result to the pair's origin, scattered into `[D, K, T]` in the original (slot, token) layout.
5. On the origin rank the usual `experts * weights`, sum over slots. The routing weights never leave their rank, so the router gradient is computed where the router lives.

### mode `gather` (the simple version)

`ep_gather` all-gathers the activations, ids and weights of the N ranks (`[.., N*T]`, every rank has every token). Every rank runs its local experts over ALL tokens with
non-local ids remapped to local expert 0 and the weights masked to 0, sums the weighted slot outputs, and `ep_reduce_scatter` (all-reduce + own slice) sums the partial
outputs over the ranks. It costs N times the activation traffic and computes (N-1)/N useless rows; it exists as the reference and as a fallback where an all-to-all is not wanted.

## 4. Backward

| op | forward | backward |
|---|---|---|
| `ep_dispatch` | tokens -> owner ranks | grad rows travel back to the origin, summed over the slots of a token (ascending slot) |
| `ep_combine` | results -> origin | grad rows travel to the owner of the pair |
| `ep_gather` | all-gather | all-reduce, own slice |
| `ep_reduce_scatter` | all-reduce, own slice | all-gather |

Weights and gradients of the experts stay on the owning rank: the expert weight gradient (`mul_mat_id_back_w`) or the activation gradient of frozen quantized experts
(`mul_mat_id_back_x`) is computed from the received rows, which carry the gradient of EVERY rank's loss. The routing weights multiply the combined rows on the origin rank, so
`dL/dweights` is local and the router receives its gradient there; `dL/dx` through the experts comes back through `ep_dispatch`'s backward. Nothing is recomputed.

## 5. Gradient scaling and the optimizer step

Rank r's loss is the mean over its own tokens. The loss of the group is the mean of those over the `W` ranks (`W = ep * dp`). With the per-rank loss gradients:

- replicated parameter (attention, router, shared expert, LoRA adapters): `grad = (sum over all ranks of the local gradient) / W`. Sum over the EP group first, then over the
  DP replicas: both levels use the fixed-rank-order hub sum, so every rank holds the same bits.
- LoRA adapters on the routed experts in this code base are SHARED by all experts (2-D A and B, see `build_lora_mm_id`), so they are replicated parameters; each rank's
  gradient only holds the rows routed to ITS experts, the sum over the ranks is the whole gradient. Same rule as above, nothing special.
- expert-local parameter (the expert weights themselves when trained, per-expert adapters): the owner's gradient already contains every EP rank's tokens, so there is NO all-reduce
  over the EP group. It is reduced over the DP replicas of the same shard (ranks with the same ep index) and scaled by `1/W`.

`llama_ep_reduce_grads` is a `ggml_opt_dp_fn`. Parameters are registered as expert-local by pointer (`ep_state::add_local_param`); the rest is replicated.
Optimizer state (m, v, accumulators) of an expert-local parameter lives on the rank that owns the parameter (the per-backend static contexts of the multi-GPU change),
so it is sharded too.

## 6. Checkpoint, export, load

- Replicated tensors: identical on every rank, rank 0 writes them.
- Expert-local tensors: `ep_gather_shards` concatenates the shards on rank 0 in the global expert order (contiguous layout) or re-interleaves them, into the standard
  full-shape tensor; the file is the normal adapter / weights format. `ep_shard_rows` cuts a full tensor back into a rank's shard at load (reshard to any N).

## 7. Composition

- DP x EP grid: world `W = D * N`. Rank `g` has ep index `g mod N` and replica `g div N`. Two communicators: the EP group (the N ranks of one replica) and the DP group (the D
  ranks with the same ep index). a2a runs inside the EP group. Replicated gradients: EP all-reduce then DP all-reduce. Expert-local gradients: DP all-reduce only.
- EP + TP: not implemented. The expert tensors of TP are cut on the ff dimension and the router is replicated, the EP graph needs whole experts. Combining them means a 2-D
  mesh (expert owner x ff slice) with the a2a inside each TP group; the layout is documented above but no code path exists, and the CLI refuses `--ep` with `--tp`.
- EP with layer split / GPU: the custom ops run on the CPU backend (the activations are copied to the host), like the TP collectives.

## 8. Transport and failure

The transport is the existing star `tp_comm` (rank 0 is the hub), reused read-only through `send_to`, `recv_from`, `broadcast` and `allreduce_sum_f16` (F32 wire). `ep_all_to_all_v`
exchanges the N x N byte-count matrix first (every rank then knows every rank's load), then every leaf sends its buffer to rank 0, which assembles the inboxes and sends them out.
The hub carries all the traffic (it is the bottleneck on a slow link; a mesh variant is a follow-up). Deterministic: the order of every inbox depends only on (source rank, pair order).

A failing rank (compute error, lost peer, capacity overflow, an exception) calls `tp_comm::abort`, so every peer blocked in a collective gets EOF in milliseconds. The ops that follow
see the group failed and write zeros; the optimizer hook then refuses the step, `ggml_opt` is poisoned, the trainer exits non-zero (the PR #71 pattern). A rank that hangs without dying is caught by the
collective timeout.

## 9. Scope and limits

- Implemented: partition (contiguous and interleaved, E not divisible by N), `ep_all_to_all_v`, both forward modes, backward, optimizer hooks, load balance report, DP x EP
  (library and CPU test rig; the command line exposes EP over the `--dp-*` group only), DS4 model integration (training graph, expert shard loading through the TP shard
  machinery, `llama-finetune --ep`), refusal of `--ep` on the server and chat programs and with `--tp`.
- The DS4 path trains LoRA only (the experts are frozen), so no expert-local parameter exists there; expert-local gradients and optimizer state are exercised at the ggml level
  (`test-ep-moe`). Checkpoint and export need nothing special on DS4 because the adapters are replicated and rank 0 writes them. `ep_gather_shards` (gather expert shards into the
  standard full stack on rank 0) exists and is tested by the primitive tests; it is not wired into an export because nothing trainable is sharded yet. Loading a full model
  reshards by construction (every rank reads its own byte range of the standard GGUF).
- An EP model cannot run the decode graph (it holds a shard): the CLI skips the warm-up, and the context's scheduler reserve builds a graph that is never executed. The
  training builder refuses an expert shard whose group was not attached.
- Compute in `a2a` mode is worst-case padded: a rank multiplies `cap_rows` rows through its local experts even when fewer arrived. The padding rows are exact zeros and do not change a
  result, but they cost time. A `mul_mat_id` that skips negative ids would remove it; that is a ggml kernel change on every backend and is a follow-up. `cap_rows` can be lowered
  to bound it (a step that overflows fails, it never drops).
- The all-to-all is relayed through rank 0 (star transport): rank 0's links carry all payloads. A mesh all-to-all is a follow-up.
- Not covered: EP + TP (refused), Vulkan (the custom ops are CPU callbacks; a GPU rank copies activations to the host around each all-to-all).
