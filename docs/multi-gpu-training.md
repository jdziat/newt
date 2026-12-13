# Multi-GPU and distributed training (native path)

Qwen4-35B-A3B (LoRA and full-weight `--ep`): [qwen4.md](qwen4.md).

Optimizers (lion, adafactor, 8-bit AdamW, SGD momentum) and BF16 / F16 trainable parameters with stochastic rounding: [training-optimizers.md](training-optimizers.md).

This covers the native llama training path (`llama-finetune`, `llama_opt_*`, ggml-opt), which the DS4 and dense LoRA / full fine-tune jobs use.
Section 3 covers tensor-parallel (TP) training of DeepSeek V4 through `llama-finetune` and the training server. It does not change the TP serving transport or any TP inference path.

## 1. Several GPUs in one process (layer split)

`-ngl N` puts the last N layers and the output on the GPU devices; layers are spread over the devices the scheduler sees, and the rest stay on the CPU.
The optimizer state (gradient accumulators, AdamW m and v) now lives on the same backend as its parameter. Before the fix every parameter's state was
allocated on backend 0, so the AdamW step of a parameter on another device read its momentum across a device boundary and the update silently degraded.
LoRA adapters are created on the device of the layer they adapt (`llama_adapter_lora_create_on_devices`).

    llama-finetune -m model.gguf -f data.txt -ngl 99 --lora-rank 8 --lora-out out.gguf

## 2. Data parallelism across processes or hosts

N processes, one per rank, load the same model and run the same command line plus their own rank. Rank r trains on windows r, r+N, r+2N, ... of the dataset.
Before every optimizer step the gradient accumulators are all-reduced (mean) over a TCP star on rank 0 (F32 on the wire, the hub sums in rank order, so every
rank receives the same bits). Equal-sized batches per rank give exactly the gradient of the combined batch.

    # rank 0 (listens)
    llama-finetune -m model.gguf -f data.txt --lora-rank 8 --lora-out out.gguf --dp-rank 0 --dp-world 2 --dp-port 29733
    # rank 1
    llama-finetune -m model.gguf -f data.txt --lora-rank 8 --lora-out out.gguf --dp-rank 1 --dp-world 2 --dp-hub HOST0:29733

Options:

| flag | meaning |
|---|---|
| `--dp-rank R --dp-world N` | this process is rank R of N |
| `--dp-port P` | rank 0: TCP port the others connect to |
| `--dp-hub HOST:PORT` | ranks above 0: address of rank 0 |
| `--dp-param-sync none\|verify\|broadcast` | after each step: nothing; compare a CRC32C of the trainable parameters on all ranks and fail on a mismatch (default); overwrite every rank with rank 0's parameters |
| `--dp-timeout-s S` | per collective timeout (default 600) |
| `--lora-rank/--lora-alpha/--lora-targets/--lora-out` | train a new LoRA adapter; only rank 0 saves it |
| `--loss-log FILE` | one line per optimizer step, plus `adapter crc` at the end |

Notes:

- Same hardware on every rank: the ranks stay bit-identical and `verify` (default) never fires.
- Mixed hardware (for example a CUDA rank and a CPU rank): the AdamW step differs by ulps between backends, so `verify` stops at step 1 with a message that
  names `broadcast`. Use `--dp-param-sync broadcast`; the cost is one parameter broadcast per step.
- A final check runs on every rank at the end, whatever the sync mode was.
- `-fa off` is needed on a CPU rank (the CPU backend has no FLASH_ATTN_BACK).
- Optimizer steps per epoch shrink by N (each step consumes N windows).
- Memory per rank is the same as single-process training; `--zero 1|2` (section 2.1) shards the optimizer state and the gradient.
- The ranks must see the same dataset and the same `-c`, `-epochs`, `-lr`; there is no check of the data itself.

### 2.1 ZeRO sharding (`--zero 1|2|3`)

Data parallelism above keeps the full parameters, the full gradient accumulators and the full optimizer state on every rank. `--zero` shards them over the same `--dp-*` group
(`ggml_opt_set_zero`, `src/llama-dp.cpp`; it replaces `ggml_opt_set_data_parallel`, the two are exclusive).

How it works (stages 1 and 2). All trainable parameters (graph order) are laid end to end in one flat element space of N elements. Rank r owns a contiguous range of it; the cuts are
balanced to one element for element-wise optimizers (a tensor may be cut anywhere, a range may span several tensors) and snapped to the optimizer's own unit for the others
(`ggml_opt_zero_bounds_aligned`, balanced to within one unit). Per step:

1. the gradient of this rank is reduce-scattered (mean over the ranks, summed in rank order on the hub) so every rank holds only the mean gradient of its own range;
2. the global gradient norm is the sum of the shard sums of squares (each double travels as two exact floats, summed in rank order on every rank: identical everywhere), so clipping acts on the
   FULL gradient exactly like plain data parallelism;
3. each rank runs the optimizer over its own range only, with the state of that range only (`GGML_OP_OPT_STEP_EX` on views of the owned range; the stochastic-rounding generator is
   counter-based, so it is given the GLOBAL element index and a shard draws exactly the numbers the whole tensor would);
4. the updated parameters are all-gathered; every rank holds the same bits afterwards (the owner's), which also makes mixed hardware (a CUDA rank and a CPU rank) consistent without
   `--dp-param-sync broadcast`. The param-sync mode still runs after the gather (`verify` is cheap and stays the default).

Stages:

| stage | sharded | gradient communication | notes |
|---|---|---|---|
| `--zero 0` (default) | nothing | all-reduce per step | the data-parallel path of section 2, unchanged |
| `--zero 1` | optimizer state (and the fp32 master copy) | reduce-scatter per optimizer step | the full gradient accumulators stay (the graph accumulates in them) |
| `--zero 2` | state, master copy and the gradient | reduce-scatter after EVERY micro-batch | no full accumulator exists: the gradient nodes of the backward graph are read back, reduce-scattered and added to the owned range on the host. With gradient accumulation the communication is paid per micro-batch, not per step |
| `--zero 3` | all of the above and the trainable parameters | reduce-scatter of every parameter gradient inside the backward graph | FSDP, see below |

Optimizers (all of `-opt adamw|sgd|sgdm|lion|adamw8bit|adafactor`, `docs/training-optimizers.md`) and parameter types (F32; BF16 and F16 trainable parameters with stochastic rounding or with
`--master-weights fp32`):

| optimizer | ownership unit | state sharded |
|---|---|---|
| adamw, lion, sgdm (and plain sgd, which has none) | 1 element | the moments, element for element |
| adamw8bit | the quantization block (a cut never splits a block, so block scales and the rounding of the moments are those of the whole tensor) | quantized moments and scales of the owned blocks |
| adafactor | one matrix = ne0 x ne1 elements (whole leading slices: a 3-D tensor is cut between its matrices, never inside one, because the factored row / column statistics belong to one matrix) | row, column and scratch statistics of the owned matrices |

The master copy of `--master-weights fp32` is sharded with the optimizer state. A trainable tensor smaller than its unit is simply owned by one rank; a rank that owns nothing of a tensor
skips it.

Flags: `--zero 0|1|2|3`, `--zero-state-save FILE`, `--zero-state-load FILE`, `--zero-state-format full|sharded`. `--zero` needs `--dp-world N` with N >= 2 and is refused with `--tp` and `--ep`
(replicas are the premise; TP and EP ranks hold different shards) and with trainable tensors that are views (tied storage) or are not contiguous.
Everything is also on the library: `llama_opt_set_zero`, `llama_opt_zero_save/load/stats/materialize`; at ggml level `ggml_opt_set_zero` with caller-provided collectives.

#### Stage 3 (FSDP)

The trainable parameters are sharded: each rank keeps only the shard it owns (and the optimizer state and the master copy of it). The graph reads a parameter through
`ggml_opt_zero_param(opt, ctx, w)`, which returns a gather node in place of the leaf: an all-gather custom op (`GGML_OP_CUSTOM`, run on the CPU backend, over the same `llama_dp`
collectives) that materialises the full tensor just in time in a transient buffer. The graph allocator (`ggml-alloc`) frees that buffer after the last forward reader. After
`ggml_build_backward_expand` the library inserts a SECOND gather ("regather") in front of the first backward reader, so a gathered parameter is alive around the layer that uses it,
once in the forward and once in the backward pass, and not in between. Backward of the gather node is the reduce-scatter: the gradient of the full tensor is summed over the ranks, each rank
keeps the slice it owns and that shard-shaped gradient goes to the normal optimizer step on the shard (so every optimizer, dtype and the master copy work under stage 3 exactly as in stages 1
and 2, and the global-norm clip is the same all-sum of shard norms). By default no prefetch: the gather of layer k+1 is not started while layer k computes (the ops are synchronous on the
CPU backend); `--zero-prefetch` adds a worker that runs the collectives in graph order (base-weight section below).

In the product there are two things stage 3 shards. With a LoRA adapter (`--lora-rank`, the default use) it is the adapter factors A and B (`llm_graph_context::lora_w` routes every read of them through
`ggml_opt_zero_param`); the frozen base weights stay replicated and untouched, and `--zero 3` freezes the base tensors (`--freeze-base` does the same for any `--zero` stage so the stages can be compared). Without an adapter it
shards the BASE WEIGHTS of a full fine-tune, below. After the run, `llama_opt_zero_materialize` gathers the trained adapter into the model's own tensors, so the saved adapter and the checksum check are the full ones.

#### Base-weight stage 3 (P4, full fine-tune)

Scope: `--zero 3` without `--lora-rank` on the **llama and granite architectures** (dense; the graph builders of the others were not inventoried and the context refuses them before a graph exists), weights on the CPU (`-ngl 0`) **or on a device** (CUDA validated, Vulkan implemented but not run, see "Device path" below), no adapter and no LittleBit linears in the same run. `token_embd.weight` is not trained by the trainer (an existing FIXME) and stays replicated,
as does every quantized tensor (a packed quantized weight is not trainable).

How it works.
* **One handle (P4a).** Every graph builder reads weights through `model.<slot>` or `model.layers[il].<slot>`. `llama_model::for_each_weight_slot` is the one enumeration of those slots (it also drives the trainable
  list and the stage-3 checks). While a graph context is alive, `llm_graph_context::zero3_base_swap` replaces every trainable slot by the gather node of its shard (`ggml_opt_zero_param`) and the destructor restores
  them, under one process-wide lock. Matrix products, norms, biases and the output head are all covered at once, in any architecture that reads its weights through the model struct. A tensor read from anywhere else
  is a trainable leaf outside the shard map: `ggml_opt_build` refuses that graph before anything is allocated, naming the tensor (mutant 5 of `test-zero-base`).
* **Shards (P4b).** Each trainable parameter is split over the ranks on its own (`ggml_opt_zero_bounds_aligned`, the optimizer's granule); a rank keeps only its slice, its optimizer state and its master copy. The model file is
  mapped read-only without prefetch (`llama_model_params::mmap_lazy`), so the only pages of a weight a rank touches are those of its owned slice; no full copy of a trainable weight exists in the process.
  The trainables list and the stage-3 install no longer read the weights' data. The export (`llama_opt_zero_export_base`, called by `llama-finetune` for `-o`) all-gathers one tensor at a time and rank 0
  streams the GGUF (`llama_model_saver::save_streamed`); nothing larger than the biggest tensor is held beyond the shards.
* **Collectives (P4c).** The default provider is the existing TCP star (`llama_dp`), windowed (`window_floats`, 4M floats by default: the bounded staging buffer). The in-graph gather and reduce-scatter run on the CPU backend.
  `--zero-prefetch N [--zero-prefetch-mib M]` (`ggml_opt_zero_set_prefetch`): a worker thread runs the graph's collectives in graph order, so the gather of the next parameter is staged while the current layer computes;
  at most N gathered parameters and M MiB wait in staging (one is always allowed). The collective order on the wire is the node order of the graph on every rank, so prefetch on and off give the same bits. A failure or a cancel
  finishes the in-flight collective, drops what is staged, and fails the step. Default off. The device path is under "Device path" below.
* **Checkpoints.** `--ckpt-dir` / `--save-every` / `--resume` work: every rank writes its own parameter shards (`pshard.*`) and optimizer slices, nothing is gathered, rank 0 holds no full copy; a resume needs the same world.

Measured, `test-zero-base` case `memory` (CPU, forked loopback ranks on one 32-core host, 2 threads per rank, a synthetic llama written by the test: 12 layers, embd 512, ffn 1536, vocab 1024, F32, 153,143,296
trainable bytes (`output.weight` is trained, `token_embd.weight` is not), AdamW, 4 ranks, each on its own micro-batch):

| per rank | unsharded reference (plain DP, writable copy) | base-weight ZeRO-3 (read-only lazy mapping) |
|---|---|---|
| trainable bytes resident (the optimizer's own count) | 153,143,296 | 38,285,824 (0.2500 = 1/W) |
| optimizer state (`m` + `v`) | 306,286,592 (2 x trainable, computed) | 76,571,648 (optimizer's count) |
| process RSS after load | not recorded | about 11.5 MiB |
| process RSS after the first step | not recorded | 260 to 309 MiB over the four ranks |
| peak RSS (VmHWM) | 708,628 KiB | 266,424 to 316,280 KiB over the four ranks (0.38 to 0.45 of the reference) |

At the first step, rank 0 held `RssAnon` 195.9 MiB and `RssFile` 64.4 MiB (the owned pages of the mapping); the reference held `RssAnon` 621.6 MiB. Peak RSS includes the transient gathers, the F32 full gradient of the
largest parameter and the activations, which the sharding does not reduce. These are CPU-process numbers; no per-device memory was measured on any GPU.

Numerics, same program, 2, 3 and 4 ranks, 4 steps, every rank on its own micro-batch: the loss of every step and every exported weight equal the plain-DP reference **bit for bit** (max difference 0; the star sums in the same
rank order in both modes). Through the CLI (`tests/test-zero-base-cli.py`, 2 ranks, 144 steps, `--grad-clip 0`): the loss differs from `--zero 0` by at most 5.07e-7 (the test asserts 1e-5); in one run by hand the exported
weights differed by at most 2.9e-6. `--zero-prefetch 1` gives the identical loss log and the identical exported model. Mutants: a gather served again after the update (mutant 4) moves the loss by 0.1; a base slot left
unconverted (mutant 5) aborts both ranks with the tensor named; an adapter next to trainable base weights is refused with a reason. Sharded checkpoint at step 3 of 6, new group, resume: weights identical to the
uninterrupted run (max difference 0); a rank killed inside a prefetched gather (mutant 7) makes the survivor fail the step (exit 9) and a new group resumes from the checkpoint to the identical result.

Communication, same setup (loopback, so latency is near zero and the link is not the limit; this is NOT the ring): each micro-batch moves about 3 x the trainable bytes through the hub per rank (a gather in the forward, a
re-gather in the backward, a reduce-scatter), 3 x 153 MB here (computed from the algorithm, not counted on the wire). Mean step time of 3 steps, two runs: plain DP 317 and 329 ms, ZeRO-3 in place 260 and 301 ms, ZeRO-3 with
prefetch 300 and 340 ms; run to run noise on a shared host is of the same size as these differences, and prefetch did not speed this fixture up. With prefetch, rank 0 of the timed run: 876 gathers, 238 and 242 already
staged when asked, the compute thread waited 642 and 692 ms in all while the collectives ran 827 and 900 ms (185 and 208 ms of collective time overlapped), staging peak 3,145,728 B. The gate document
(`2026-12-05-p4-gate.md`) computed about 612 GB per micro-batch through the hub for a 32B model on the ring; nothing here changes that volume, only where the bytes live.

Not done: MoE architectures and the P4d expert export; any architecture other than llama and granite; a real model of more than a few hundred MB; timings on the ring; a device gather that never touches host memory (below).

#### Device path (P4 device: shard-at-load, host-staged gather, optional NCCL)

What it is. `--zero 3` with `-ngl > 0` and no `--lora-rank` loads with `llama_model_params::zero3_shard_load` (the CLI sets it, together with a read-only lazy mapping): the trainable weights of llama and granite (F32, and BF16/F16 when `train_low_precision`; not the token embedding, rope tables or quantized tensors) are **not uploaded**. They stay a host mapping, and `ggml_opt_zero_param` uploads only this rank's slice of each, to the device the loader would have put the weight on (`ggml_opt_zero_set_shard_placement`; the context fills it from `llama_model::zero3_dev`). After each slice is uploaded its host pages are dropped with `madvise(MADV_DONTNEED)` (`ggml_opt_zero_set_shard_loaded`), so the resident set holds a few tensors' slices, not 1/W of the model. A device load without `zero3_shard_load` is refused with the cure named (it would upload every full weight to every rank); a weight kept host resident that the trainer does not train is refused by name.

The gather is **host-staged**: the gather and reduce-scatter nodes still run on the CPU backend, so each gathered tensor is built in host memory (shard copied device to host, all-gather over the TCP star, result copied host to device by the scheduler) and the gradient comes back the same way. This is the default for CUDA and Vulkan. It is correct and bit-exact against plain DP at the test sizes (below), but the full tensors cross host memory, and the host peak of a sharded rank is NOT lower than a plain rank's (table).

NCCL (optional, default off). `--zero-comm nccl` (`nccl-or-tcp`: every rank falls back to the star when NCCL cannot start anywhere; library: `llama_dp_set_zero_nccl`) routes the window of each ZeRO all-gather / reduce-scatter through the P2c NCCL provider: the window is copied to a device staging buffer, runs as an NCCL collective between the GPUs and is copied back. The gather node is still the CPU one, so this replaces the TCP star between the ranks, not the host crossing at each end. NCCL sums in its own order, so a run through NCCL is within the device tolerance of the star, not bit-equal. NCCL refuses two ranks on one device, so on a one-GPU box only the one-rank communicator runs.

A gather that stays on the device (a CUDA-side custom node so that the gathered tensor never exists in host memory) is NOT implemented: ggml-cuda has no custom-op node and the Vulkan one is TP-site specific.

Measured on an RTX PRO 6000 Blackwell (driver 610.43.02, CUDA 13.1, NCCL 2.27.5, arch 120), forked ranks sharing one GPU, `GGML_CUDA_DISABLE_GRAPHS=1`. The GPU was shared with another compute process during part of the session, so step times are not quoted as results.

| check | result |
|---|---|
| parity vs plain DP on the device, 2, 3, 4 ranks, 4 steps x 24 tokens | max loss difference 0, max exported-weight difference 0 (bit-identical) |
| 60 steps x 128 tokens, 2 ranks | CPU: 0. Device: loss up to 9.0e-5, weights up to 4.9e-5 over 13 runs (some runs exactly 0). Committed device tolerance 2e-4 (`P4_TOL`). The two graphs (plain, and sharded with its gather nodes) can pick different cuBLAS kernels, so the difference is rounding that grows with the steps, not the sharding: the stale-gather mutant is 0.101 away |
| `llama-finetune -ngl 99 --zero 3` vs `--zero 0`, 2 ranks, 144 steps | loss differs by at most 9.16e-4 (two identical runs; each mode is bit-reproducible against itself). Tolerance 2e-3. Prefetch on/off: identical loss log and identical exported model; sharded checkpoint resume from step 40: byte-identical model |
| resume, prefetch 1 and a 1-byte cap, kill in a prefetched gather (device weights) | max weight difference 0 in all; the killed group exits 9 / 137 and a new group resumes to the uninterrupted result |
| an un-sharded device load (the pre-change behaviour) | refused with the cure named; with the refusal bypassed (test mutation 8) the sharded rank measures 1.500 x the reference's device weights (the whole model plus its shard) against the 1.1/W the memory case demands, so the assertion rejects it |
| ZeRO collectives through real NCCL, one rank (device staging) | max loss and weight difference 0; 236 windows, 3,258,368 B staged each way |
| `--zero-comm nccl-or-tcp` with two ranks on one GPU | falls back to the star; identical exported model. `--zero-comm nccl` there: refused on both ranks naming `--zero-comm` |

Memory, test case `memory` on the GPU (trainable bytes are the optimizer's own count; per-process device peak is `nvidia-smi --query-compute-apps` sampled every 100 ms and includes the CUDA context):

| model, world | | device weights | device shard | device-resident trainable bytes | per-process peak device memory | host peak RSS (VmHWM) |
|---|---|---|---|---|---|---|
| 12 layers, embd 512 (153,143,296 trainable B), 4 ranks | plain DP rank | 153,143,296 | 0 | 153,143,296 | 1,270 MiB | 648,476 KiB |
| | ZeRO-3 rank (all four alike) | 0 | 38,285,824 | 38,285,824 (0.2500 = 1/W) | 830 MiB | 639,908 to 649,016 KiB (1.001 x) |
| 16 layers, embd 768 (421,628,928 trainable B), 2 ranks | plain DP rank | 421,628,928 | 0 | 421,628,928 | 2,316 MiB | 722,068 KiB |
| | ZeRO-3 rank (both alike) | 0 | 210,814,464 | 210,814,464 (0.5000 = 1/W) | 1,574 MiB | 835,552 to 847,364 KiB (1.17 x) |

The device saving is real and equals the sharding arithmetic for weights (and, in the optimizer's own counts, for the gradient accumulators and the two AdamW moments: 38.3 + 38.3 + 76.6 MB per rank against 153.1 + 153.1 + 306.3 MB). The per-process peak falls by 440 MiB (12 layers, 4 ranks) and 742 MiB (16 layers, 2 ranks). The **host** does not get smaller: the gathers are staged in host memory (the host compute buffer the context reports: 46,320 KiB and 228,492 KiB), which is why the 16-layer rank peaks 129,556 KiB above the reference's. The test asserts only that the extra host bytes are within 1.5 x that staging buffer plus 64 MiB. Peak host RSS with the lazy shard-at-load: before the pages of an uploaded slice were dropped the 12-layer sharded rank peaked at 686,060 KiB (1.058 x); with the drop 649,016 KiB (1.001 x).

Not run on any device: Vulkan (the Strix ring is off limits for this work; the code path is the same backend-agnostic one) and a model above 421 MB of trainable weights (the largest S5 fixture is 1,149,440,000 B trainable, below).

#### Rented session S5 (2026-12-06): separate GPUs per rank, NCCL with more than one rank

Setup: 4 x RTX 3090 (24 GB), 48 host cores, 251 GB RAM, driver 575.64.03, CUDA 12.4, NCCL 2.21.5, PCIe gen 1 x16 at idle reading; `nvidia-smi topo -p2p r` shows `CNS` (chipset does not support P2P) between every pair, so NCCL moved data through host shared memory. Source: `make-source.sh --full` at commit `2ebdc716f4` (the payload runs of 07:23 UTC) and `fdcd6f9d2b` (the diagnostic). Build 506 s (CUDA, arch 86, NCCL). One rank per GPU (`P4_GPU_PER_RANK=1`), `GGML_CUDA_DISABLE_GRAPHS=1`, synthetic llama fixtures written by the test, AdamW, F32. Weights live on the device (`-ngl 99`, shard-at-load). **One SKU, one host.** Raw output: `payload-steps.log` of the session (kept out of the repository).

| check | result |
|---|---|
| ZeRO-3 vs plain DP, host-staged TCP star, worlds 2, 3, 4, 4 steps (`parity`) | loss and exported weights **bit-identical** (max difference 0) at all three worlds |
| ZeRO-3 over **NCCL** vs plain DP, 4 steps (`nccl`, `P4_NCCL_WORLD`) | world 2: max loss diff 0, weight diff 0 (a two-term sum has no order). World 3: loss 9.5e-7, weights 2.09e-7. World 4: loss 9.6e-7, weights 2.2e-7. All within the 2e-5 tolerance of the case. 236 windows staged through the device on rank 0, `nccl active 1` |
| sharded checkpoint save, new process group, resume (`resume`) | identical weights and losses (max difference 0) |
| prefetch depth 1 vs off, worlds 2 and 3, byte cap 1 B depth 4, rank killed inside a prefetched gather (`prefetch`, `prefetch_kill`) | identical numbers (0); survivor fails the step (exit 9), a new group resumes to the identical result |
| P2d overlap spike (CPU toy, 24 layers, D 1024, batch 16, 2 loopback ranks on the 48-core host, 20 steps) | ring: synchronous 180.1 ms, callback overlap 141.2 ms (-21.6 %); star: 171.1 ms vs 120.9 ms (-29.4 %); overlapped gradients bit-identical to synchronous on both ranks every step |

Memory (`memory` case, 24 layers, embd 1024, ffn 2816, vocab 4096: 1,149,440,000 B trainable; per-process device memory sampled with `nvidia-smi --query-compute-apps` every 0.2 s, peak over the run):

| ranks | resident trainable bytes per GPU (the optimizer's count) | per-process peak device memory, plain DP | per-process peak device memory, ZeRO-3 | host VmHWM, worst ZeRO-3 rank vs plain DP rank |
|---|---|---|---|---|
| 4 | 287,360,000 = 0.2500 of 1,149,440,000 (1/W); optimizer state 574,720,000 per rank | 4792 MiB | **1604 MiB** (0.33) | 823,332 vs 564,308 KiB (1.459) |
| 2 | 574,720,000 = 0.5000 (1/W); optimizer state 1,149,440,000 per rank | 4792 MiB | **2646 MiB** (0.55) | 1,119,052 vs 563,832 KiB (1.985) |

The per-process peaks are matched to runs by process-id order in the sample file (plain DP group first, then the ZeRO-3 group, then the timing runs); the test prints no peak itself. The host does not shrink (the gathers are staged in host memory, 325,256 KiB staging at 4 ranks, 617,096 KiB at 2), as the device-path section states.

Step time, same fixture and GPUs, mean of the steps after the first, rank 0 (`COMM` lines of the `memory` case; one run each, **the host was otherwise idle but a rented host is not controlled, so no better than indicative**):

| ranks | plain DP | ZeRO-3 host-staged TCP, no prefetch | ZeRO-3 prefetch 1 |
|---|---|---|---|
| 4 | 4200 ms | 6552 ms (1.56x) | 8366 ms (1.99x) |
| 2 | 2512 ms | 4299 ms (1.71x) | 6035 ms (2.40x) |

On this fixture ZeRO-3 costs 1.6 to 1.7 times the step time of plain DP, and prefetch makes it worse (rank 0 at 4 ranks: 1740 gathers, 53 staged when asked, compute waited 29.7 s while collectives ran 30.5 s and only 0.86 s overlapped). The reason was not isolated; the in-graph gather runs on the CPU backend and every tensor crosses host memory twice.

Transport comparison (`timing` case, 4 layers, embd 256, ffn 768, vocab 512, 6 steps, step time in ms on rank 0; the first rows of each run, one run each, **noisy**):

| world | plain DP | ZeRO-3 TCP | ZeRO-3 NCCL | NCCL vs plain DP |
|---|---|---|---|---|
| 2 | 26.4 | 28.3 | 46.3 | exactly 0 (loss and weights) |
| 4 | 75.9 | 44.1 | 66.8 | loss 1.07e-3, weights 9.2e-4: summation-order noise, within the order-derived tolerance (resolved below) |

The 4-rank plain-DP step time varied from 60.6 to 95.4 ms across repeated runs of the same configuration, so the ordering of TCP and NCCL at world 4 is not established. NCCL was slower than TCP at world 2 (46.3 vs 28.3 ms) on this PCIe host without P2P.

**Resolved (2026-12-06, sessions S5P): NCCL parity at worlds 3 and 4 on the `timing` fixture is summation-order noise amplified by AdamW, not a wrong collective.** Evidence, all on the S5 host (4 x RTX 3090, one rank per GPU, same fixture and seeds): (1) ZeRO-3 over the TCP star with the reduce-scatter summed in ring order (the order of NCCL's ring reduce-scatter: the chunk of owner k starts at rank k+1) reproduces the NCCL result at world 4 exactly: per-step loss gaps `0 7.6e-5 7.7e-4 1.7e-4 1.1e-3 5.4e-4`, loss 1.07e-3, weights 9.19e-4, the same digits as NCCL. Two other valid orders give the same size: pairwise `(0+1)+(2+3)` loss 6.2e-4, weights 1.06e-3; reverse loss 6.5e-4, weights 5.9e-4. World 3: ring loss 1.13e-3, weights 8.5e-4 (NCCL: 1.13e-3, 8.5e-4); reverse 5.5e-4 / 6.6e-4; pairwise 0 / 0 (at three ranks `(0+1)+2` is the star's order). (2) The sums are valid: with `LLAMA_ZERO_TEST_CHECK` every reduce-scatter window of the TCP runs (228 calls, 19.7 M elements at world 4) was compared with an FP64 mean of the ranks' inputs inside the P2c bound (4 units of 2^-23 x sum|x|); the largest error was 0.30 of the bound, 1.2e-8 absolute, and every all-gather (488 calls) returned identical buffers on all ranks that kept every owner's own slice. The NCCL runs passed the same checks inside the NCCL path: world 2 (0 outside the bound, bit-identical to the star), world 3 (228 reduce-scatters, 3,509,509 of 19.7 M elements differ from the star's sum, 0 outside the bound, largest error 0.30 of the bound) and world 4 (6,097,772 elements differ from the star's sum, 0 outside the bound, 0.28 of the bound). The count at world 4 is the same as that of the TCP star in ring order, 6,097,772: NCCL's world-4 sum equals the ring order element for element in count and in the optimizer's result. (3) What amplifies it: the rounding noise of the gradient is about 1e-8, the size of AdamW's epsilon (1e-8) and of many gradient entries of this small model; where |g| is near epsilon the update `lr * m / (sqrt(v) + eps)` changes by a large fraction of `lr` (2e-3) from one ulp, once, and the weight stays shifted (the gap was flat from step 2). The weight gaps (5.9e-4 to 1.06e-3) are below one learning rate. (4) The same orders on the CPU give 1e-6 loss and 1.6e-5 to 2.7e-5 weights: the CPU gradients do not sit as close to epsilon. **Why the GPU's are more sensitive than the CPU's was not isolated.** (5) RED control: a sum that leaves the last rank out (`drop_last`) is flagged by the self-check (13.1 M elements outside the bound) and ends 0.143 in loss and 0.0158 in weights from plain DP, 600 times the valid orders' CPU gap.

What changed: the `timing` case no longer holds a transport whose sum order differs from the star's to the star's bit-exact tolerance. From world 3 it runs the TCP star in three other valid orders on the same devices (each must pass the FP64 bound and move the weights by less than one learning rate, 2e-3) and accepts NCCL if its gap is within twice the largest of those gaps (the `TIMINGTOL` line; world 4 on this host: loss 2.15e-3, weights 2.12e-3). The TCP star keeps the 2e-5 tolerance (it is bit-identical). The tolerance is derived from measured order noise on the device under test, not chosen by hand, and a wrong sum is far outside it. The new CPU case `order` (`P4_ONLY=order`) checks the hooks: valid orders pass the bound and really differ from the star, `drop_last` fails it. Test hooks (`LLAMA_ZERO_TEST_SUM_ORDER`, `LLAMA_ZERO_TEST_CHECK`) live in `src/llama-dp.cpp`; they are off unless set. **Not shown:** NCCL's order was not read from its code, it was matched by the ring emulation (identical differing-element count, identical 6-step loss trace and 3 digits of weights); a second SKU; larger models, where the sensitivity may differ.

Cost of the session (all through `ci/vast/session.py`, ledger primary `ci/vast/ledger.jsonl` of the p2c worktree): five S5 attempts, $0.00 + $0.06 + $0.13 + $0.19 + $0.15 charged against the cap ($0.53; the per-instance bills were $0.016, $0.087, $0.176 and $0.129 = $0.408, the difference is the wall-clock floor). Attempt 1: the create answered HTTP 400 (the offer was gone), no instance was made, the lane blocked until the deadline (a harness bug, fixed in #122). Attempt 2 (build failed in 7 s) and attempt 3 (build failed after 527 s: `llama-finetune` needs OpenSSL, absent from the image) were my errors: attempt 2 used a tarball built by the old checked-out `make-source.sh` (no `--full`), attempt 3 a build target the payload never runs (#125). Attempt 4 is the payload run above (payload exit 1 because of the `timing` failure); attempt 5 is the diagnostic. Campaign spend after S5: $0.67 of $50. Parity sessions S5P (three, same host, 2026-12-06): $0.14 + $0.15 + $0.15 = $0.44 (instance bills $0.125, about $0.13 and $0.055), campaign spend $1.11 of $50; every instance destroyed and every session reconciled; the first session's NCCL reduce-scatter self-check was not wired in (a missed edit) and the second's env restore dropped the self-check after the first order run, hence three.

Not run and not shown: NCCL device-to-device without host staging (this SKU has no P2P: `CNS` between every GPU pair); a second SKU; Vulkan; a model above 1.15 GB of trainable weights; timings on the ring; a CUDA graph run (`GGML_CUDA_DISABLE_GRAPHS=1` was set); the S5 CLI test (`llama-finetune` was not built on the host).

Limits. The gather and reduce-scatter nodes run on the CPU backend: on a GPU run the adapter factors transit through host memory, one gather per use in the forward and one in the
backward pass (small for LoRA; for a large trainable parameter that is a real cost). **On a device the same holds for the base weights** (see the device path above): every gathered tensor, and every gradient before its reduce-scatter, crosses host memory. The graphs must not be static. Every rank must build the same graph.

Memory per rank, N trainable elements of p bytes, W ranks (bytes):

| | plain DP | ZeRO-1 | ZeRO-2 | ZeRO-3 |
|---|---|---|---|---|
| optimizer state | s*N | s*N/W | s*N/W | s*N/W |
| gradient held between micro-batches | 4N (accumulators) | 4N | 4N/W (host) | 4N/W |
| parameters resident | pN | pN | pN | pN/W |
| parameters transient (gathered) | 0 | 0 | 0 | the tensors of one or two consecutive layers |

The gradient of ONE backward pass is still materialised in full inside the compute buffer in stages 1 and 2 (the graph produces whole parameter gradients); stage 2 only removes what is held
BETWEEN micro-batches. Under stage 3 a reduce-scatter node follows each parameter gradient immediately, so only one parameter's full gradient is alive at a time. Activations are untouched.

Measured (`test-zero --bench 4`, CPU, 4 ranks, a model of 16 residual 1024 x 1024 F32 layers plus input and output layers, 18.9M parameters, AdamW; the optimizer's own byte counts; `gathered peak`
is the most gathered parameter bytes alive at once, from the allocator's liveness over the scheduled backward graph):

| per rank | plain DP | ZeRO-1 | ZeRO-2 | ZeRO-3 |
|---|---|---|---|---|
| parameters resident | 72.0 MiB | 72.0 MiB | 72.0 MiB | 18.0 MiB (4.0x less) |
| gathered, at most at once | - | - | - | 8.0 MiB (two layers; keeping every gather from forward to backward would be 140.1 MiB) |
| **parameter peak** | 72.0 MiB | 72.0 MiB | 72.0 MiB | **26.0 MiB** (1/N + about two blocks) |
| `m` + `v` | 144.1 MiB | 36.0 MiB | 36.0 MiB | 36.0 MiB |
| gradient held between micro-batches | 72.0 MiB | 72.0 MiB | 18.0 MiB | 18.0 MiB |
| peak RSS of the rank process (VmHWM) | 820 MiB | 722 MiB | 737 MiB | 606 MiB |

The same numbers on the small test network (`test-zero`, group `stage3`, test (0g): 12 residual layers, 2, 3 and 4 ranks) are asserted: stage 3 keeps 0.500 / 0.333 / 0.249 of the
parameters resident (1/N = 0.500 / 0.333 / 0.250), the gathered peak is 2784 B of 57360 B that keeping every gather would cost, and resident + gathered stays below stage 2's all-resident
29112 B (17340 / 12488 / 10060 B).

Peak RSS (VmHWM) falls less than the arithmetic because the process also holds the test harness and the CPU backend's compute buffers; the optimizer-own bytes above are the figure to read.
An earlier stage 1 / 2 measurement on a 21.0M-parameter model: `m` + `v` 160.1 -> 40.0 MiB, gradient held 80.0 -> 20.0 MiB at ZeRO-2.

Communication per optimizer step, N elements, W ranks, star through rank 0 (F32 on the wire, the hub is the bottleneck; all-reduce on a star costs the same as below):

| | leaf sends | leaf receives | hub receives | hub sends |
|---|---|---|---|---|
| plain DP all-reduce | 4N | 4N | 4N(W-1) | 4N(W-1) |
| reduce-scatter | 4N | 4N/W | 4N(W-1) | 4N(W-1)/W |
| all-gather of the parameters | 4N/W | 4N | 4N(W-1)/W | 4N(W-1) |

So ZeRO-1 moves about the same bytes as plain DP (reduce-scatter + all-gather is an all-reduce), ZeRO-2 with `A` micro-batches per step pays the reduce-scatter A times, and ZeRO-3 pays one
all-gather per parameter use in the forward, one in the backward pass and one reduce-scatter per parameter, per micro-batch (about 1.5x the bytes of stage 1 per micro-batch, counted by
parameter bytes). Collectives run in windows of 4M floats (host staging 16 MB per buffer; the hub holds four).

Checkpoints of the optimizer state (`--zero-state-save/-load`, written at the end of the run): the file is a list of records, one per (parameter, state tensor), CRC-checked, with the
step counter and the rank world. `full` is one file from rank 0 (the whole state of every parameter) that ANY world size and ANY stage loads (each rank takes its own slices:
resharding); `sharded` writes `FILE.rank<R>of<W>` per rank and loads only into the same world size and layout, every other rank count is refused with the reason. It carries
everything the optimizer keeps: AdamW and Lion moments, SGD momentum, 8-bit quantized moments and scales, Adafactor statistics, the fp32 master copy, and the step counter (which also
continues the counter-based rounding stream). Plain SGD without momentum has no state, the file then holds the step counter only. The weights are the usual adapter / model file (under
stage 3 written after the final gather); the state of a loaded run is applied when the optimizer is built, so load before the first step.

Failure: a rank that dies or a collective that times out fails the step on every other rank (the context is finished, exit non-zero, no adapter is written), like plain data parallelism.
Under stage 3 a failed gather inside the graph cannot return a status, so it zeroes the gathered tensor, marks the context failed and the step reports GGML_STATUS_FAILED.

Validated (CPU, loopback; everything below runs in `test-zero`, `--only GROUP` runs one group):

- partition math (odd sizes, tiny and 3-D tensors, tied tensors, block and matrix alignment);
- the matrix {adamw, lion, adamw8bit, adafactor (with a 3-D tensor), sgd, sgdm} x {f32, bf16 + stochastic rounding, bf16 + fp32 master} x 2, 3 and 4 ranks x stages 1, 2 and 3, each against plain data parallelism: f32 within 3e-7 (tolerance 2e-5), bf16 with stochastic rounding bit-identical to plain DP, ranks bit-identical, global norm equal;
- the stochastic-rounding stream: at op level a shard draws bit-for-bit what the whole tensor draws, and shards that restart the element index at 0 are detected as different;
- generic checkpoints (`--ckpt-dir`, `--save-every`, `--resume`) work with every stage and under `--tp` as sharded checkpoints, see docs/training-checkpointing.md;
- checkpoints: full and sharded round trips for every optimizer and dtype under stages 1 and 3 (same world: exact continuation; full state resharded 2 -> 3 ranks: payload identical; sharded into another world: refused; a run restarted from weights alone does NOT continue the trajectory, so the state does travel; stage 1 state continues under stage 3 and the reverse, within 6e-8);
- rank death at every stage and rank (the others exit);
- mutants, each CAUGHT by the matrix: a cut through a quantization block, an Adafactor statistic split, a wrong rounding element index, a wrong shard offset, a skipped all-gather, a norm counted twice, a stale gathered parameter reused after the update;
- `llama-finetune` end to end on the tiny Granite fixture (LoRA rank 4, base frozen with `--freeze-base`, 2 and 3 ranks): `--zero 1` equals plain DP (identical loss for 45 steps), `--zero 2` and `--zero 3` equal each other and plain DP within 1.2e-7 per step, with adamw (loss within 1.2e-7 per step) and lion (the identical adapter CRC as plain DP); stage 3 save-then-resume in a new process ends with exactly the adapter CRC of the uninterrupted two-epoch run; killing a rank makes the others exit with the gather failure within the timeout and no adapter is written;
- the other suites on the same tree: `test-dp-train`, `test-opt`, `test-opt-step-ex`, `test-opt-optimizers`, `test-ep-moe`.

Validated earlier for stages 1 and 2 with AdamW on `llama-finetune` with SmolLM2-135M LoRA, 2 ranks: ranks bit-identical, losses equal to plain DP to 2e-7. Real two-process run,
rank 0 on a CUDA box (RTX PRO 6000, `-ngl 99`, under 1 GB VRAM) and rank 1 CPU-only on another host over TCP: `--zero 1` and `--zero 2` with `--dp-param-sync verify` (which plain data
parallelism cannot pass on mixed hardware) end with the identical adapter on both ranks. Stage 3 on the same mixed hardware (2026-12-05, tiny Granite LoRA fixture, rank 0 CUDA `-ngl 99` on the RTX PRO 6000, rank 1 CPU-only, loopback TCP, under 1 GB VRAM): `--zero 3` with adamw and with lion both exit 0 and end with the identical adapter CRC on both ranks, without `--dp-param-sync broadcast`; `--zero 2` against `--zero 3` on that pair differ by at most 2.3e-6 in loss over 45 steps (CUDA against CPU arithmetic).

Not validated: NCCL beyond the recorded rented-lane sessions (see the NCCL provider section; production transport is the TCP star), NVLink or any multi-GPU single-host collective, models above a few hundred MB, stage 3 of a full fine-tune of the base
weights beyond llama and granite on CPU (see above), stage 3 with `--zero-state-format sharded` across a rank death, the float rounding of a real 7B fine-tune.

## 3. Tensor-parallel LoRA training (DeepSeek V4)

One model cut over several ranks (the serving layout: the 3 ring nodes, or three processes on one box for tests). Every rank runs the SAME training step in lockstep, because
the forward and backward graphs contain collectives. Rank 0 owns everything with a side effect (corpus, log, checkpoints, the exported adapter, API status) and tells the others
what to do. Only the DeepSeek V4 LoRA configuration is supported; the library gate (`llama_opt_supported`) refuses the rest with its reason. Validated on the CPU backend
with the F32 wire.

How it works (`src/llama-tp-train.h`):

- The driver `tp_train_run` is an SPMD program. Rank 0 broadcasts the job (hyper-parameters, targets, schedule), an optional starting adapter (each rank keeps its slice) and,
  per step, one control word (RUN, CANCEL, END) with the window's tokens. Same data order, same step schedule, same optimizer parameters on every rank, no per-rank randomness.
- Replicated adapter tensors start bit-identical and receive bit-identical updates. The driver compares a CRC of them across the ranks at every checkpoint and at the end, and
  fails the run on a difference. Sliced tensors stay slices. A checkpoint gathers them on rank 0 into a plain full-shape LoRA GGUF (plus a `llama.tp_train.step` key)
  that the single-process tools load (`--lora-init`).
- Failure: a rank that fails (compute error, lost peer, exception) aborts the communicator, so every other rank returns within milliseconds. A rank that hangs without dying is
  caught by the collective timeout. The group is then gone (the TP contract): the CLI exits non-zero, the server exits through its group-failure handler. Refusals found in
  setup (a shape mismatch, a window that does not fit the micro-batch, an unsupported target) and a cancel are symmetric: every rank agrees and the group stays alive.
- Resume: `--ckpt-every N` writes `<lora-out>.ckpt` (atomically) every N steps and at the end. `--lora-init CKPT --resume` continues at the stored step. SGD resumes
  bit-exactly (tested). AdamW moments are not saved, so a resumed AdamW run is a warm restart, not the same trajectory.
- Transport: the command layer gets one new command, `TP_CMD_TRAIN` (`src/llama-tp-cmd.h`). Rank 0 sends it and every worker enters the driver until the job ends.
  `tp_comm` and every inference command are untouched. The layer is locked for the whole run.

### 3.1 Command line

Start the workers as for serving, then rank 0 is `llama-finetune` with the `--tp` flags:

    # ranks 1 and 2 (any host)
    llama-tp-worker --tp 3 --tp-rank 1 --tp-hub HOST0:39600 -ngl 0
    llama-tp-worker --tp 3 --tp-rank 2 --tp-hub HOST0:39600 -ngl 0
    # rank 0
    llama-finetune -m dsv4.gguf -f data.txt --tp 3 --tp-listen-port 39600 -c 4096 -b 4096 -ub 4096 -fa off -ngl 0 \
        --lora-rank 8 --lora-alpha 16 --lora-out out.gguf --ckpt-every 50 -epochs 2 -opt adamw -lr 1e-4 -val-split 0.05

| flag | meaning |
|---|---|
| `--tp N`, `--tp-listen-port P` | rank 0 of N, accepts the workers on P (the other `--tp-*` flags as for serving) |
| `-c T`, `-ub T` | the training window is `-c` tokens and must fit one micro-batch: `-ub` >= `-c` |
| `--lora-rank R`, `--lora-alpha A`, `--lora-targets a,b` | the new adapter (empty targets = every supported DeepSeek V4 target) |
| `--lora-out FILE` | required: the exported full adapter, written by rank 0 |
| `--lora-init FILE` | start from this full adapter instead of the random initialisation (also works single process, which is how the tests compare the two) |
| `--ckpt-every N` | resumable checkpoint `FILE.ckpt` every N steps |
| `--resume` | with `--lora-init CKPT`: continue at the step stored in the checkpoint |
| `--tp-train-timeout-s S` | longest wait of any rank for a collective during the run (default 600) |
| `--loss-log FILE` | `step N loss L` per step and the adapter CRC at the end |

SIGINT or SIGTERM on rank 0 cancels: every rank stops at the same step, `FILE` and `FILE.ckpt` hold that step, the exit code is 2 and the workers are sent home normally.
Exit codes: 0 done, 2 cancelled, 1 refused or failed. There is no validation pass under TP: windows kept out by `-val-split` are skipped.

### 3.2 Training server

`POST /v1/fine-tuning/jobs` on a `llama-server --tp N` rank 0 runs the job on every rank. Status, events and `POST .../cancel` are the usual routes. Differences from the
single-process route:

- DeepSeek V4 only, always LoRA, task `causal_lm`. Refused with a message: `packing`, `auto_lr`, `gradient_checkpointing`, `chunk_tokens`, a `context_length` larger than the
  server's `-c` or `-ub`, other architectures, and anything the library gate refuses. Sweeps stay refused.
- The window is `hyperparameters.context_length` (default the server's `-ub`, at most `-c`).
- One job at a time (HTTP 409 for a second one, no queue): the command layer is held for the whole run.
- Extra fields: `hyperparameters.checkpoint_every_steps`, `lora_init` (a full adapter file on rank 0), `resume` (continue at the step in `lora_init`), `save_path` (the export).
- A rank lost during a job takes the group down: the server exits after logging the reason and the job record is marked failed.

### 3.2b The first real ring run (2026-12-04)

Real model (155 GB `dsv4-flash-0731-q8attn-mxfp4-f16small.gguf`), 3 Strix Halo nodes, Vulkan/RADV, `LLAMA_TP_TRAIN_GPU=1`, `--tp-wire f32`, LoRA rank 8 / alpha 16 on
`attn_q_a,attn_q_b,attn_kv,attn_o_b` and the shared expert (not routed experts, see below), window 256, batch 1, AdamW, a 125 KB local text corpus (198 steps at stride 128),
`--val-split 0.1 --eval-windows 6 --eval-every 25`.

| Item | Value |
|---|---|
| Model load on the ring | about 1.5 min, GTT peak 53 / 44 / 43 GiB (rank 0 / 1 / 2) |
| Training GTT peak | 66.9 / 57.6 / 59.1 GiB, limit 112 GiB |
| Step time | 13.1 to 13.2 s steady (first step 93 s with graph build); 1376 graph splits, 1424 graph nodes on the CPU (custom TP ops, GET_ROWS_BACK, CROSS_ENTROPY) |
| Held-out loss at step 0 (base model) | 1.617 (6 windows) |
| Run 1, lr 2e-4 | train loss 0.59 to 1.3 for steps 3 to 11, diverged from step 12 (4.8, 11.5, 14), held-out 14.1 at step 25 |
| Run 2, lr 2e-5 | held-out 1.601 (step 25), 1.607 (50), 1.649 (75), then diverged from about step 88: train loss 2.3 (90), 7.0 (95), 12.2 (100), held-out 10.2 (100), 14.2 (198) |

Outcome: the ring runs end to end and the numbers above are real, but **no run produced an adapter that beats the base model**. Held-out loss moved by under 1 % (1.617 to
1.601) before a divergence that a tenfold lower learning rate only delayed, from step 12 to about step 88. The exported adapters (`run1-diverged-adapter.gguf`, `run2-adapter.gguf`) are the diverged end states and must not be used. Suspects, none yet tested: no warmup or gradient clipping at these
settings, F16/Q8 base weights with F32 LoRA through Vulkan kernels not covered by the tiny-model parity tests, the dense LoRA gradients being only about as exact as the CPU
reference (finite-difference relative error 0.9e-2 to 0.2). `llama-finetune` has no warmup or gradient-clipping option, so the next step is to add them (or check the optimizer's own clipping) and compare the first steps' gradients against the CPU path on the
6-layer model before spending ring time.

What changed to get here:

- Window 512 does not fit: the training graph needs a 31 GB Vulkan buffer per rank and the device heap is about 76 GiB with the weights in it. Window 256 is the limit (n_ctx
  rounds up to a multiple of 256, so 384 becomes 512).
- Vulkan: `MUL_MAT_ID_BACK_X` runs on the device (quantized src0 allowed in `ggml_vk_op_f32`; test-backend-ops 20/20; `MUL_MAT_ID_BACK_W` now has its own Vulkan kernel too, see "Expert-weight gradient on Vulkan" below); the LoRA fused ops
  (`MUL_MAT_LORA`, `ADD_SCALED`) have no Vulkan kernel, so `build_lora_mm` falls back to `mul_mat + scale(B(A x))` when the device lacks them (102 splits down to 18 on the
  6-layer model); the TP training adapter is created in device memory.
- All-reduce deadlock: `hub_stream32` streams sums back while a leaf is still sending, which deadlocks once a frame outgrows the socket buffers (the 132 MB logits gather,
  "send failed: Connection timed out"). Leaves now send frames above `LLAMA_TP_CONC_EL` (default 1M floats) from a thread while receiving into a separate buffer.
  `test-tp-comm` reproduces it (RED 20 s timeout, GREEN after).
- Learning-rate schedule and clipping (single process, `--dp-world` and `--tp`): `--warmup-steps N` (linear, step s runs at lr * (s+1) / N), `--lr-cosine` (cosine from `-lr` to `-lr-min`, default lr/10, over all steps after the warmup; replaces the per-epoch halving), `--grad-clip NORM` (global gradient-norm clip, default 1.0, 0 = off). Under DP and TP the norm is taken over the all-reduced gradient (sliced tensors summed over the ranks), so every rank clips identically. Note: AdamW normalises per element, so a clip bounds its update much less than it bounds SGD's (SGD: update norm <= lr * clip exactly); the warmup is the protection that matters for AdamW's first steps.
- Held-out evaluation: `--eval-windows N` / `--eval-every N` run a forward-only pass over N held-out windows at the start, every K steps and at the end (also after a cancel).
  `test-tp-train-driver` `drv_eval` checks parity with the single-process forward pass and that evaluation moves the adapter by exactly 0.
- Known wrong: **routed-expert LoRA on Vulkan**. Expert-only gradients are 7 to 17 times smaller than on CPU and expert-only training does not learn (4.63 to 4.79 vs about 2.57
  on CPU). The old F32 path (`GGML_NO_MMID_BACK_X=1`) behaves the same, so `MUL_MAT_ID_BACK_X` is not the cause; not root-caused. Do not train routed experts on Vulkan.

### 3.2c Second ring run (2026-12-04): warmup and clipping, held-out loss falls

Same ring and model, build of main with #72-#77, lr 2e-5 `--warmup-steps 20 --grad-clip 1.0`, window 256, LoRA rank 8 on attention, shared expert and compressor (no routed
experts), 301 steps, 12 held-out windows every 25 steps on a 185 KB corpus: held-out loss 1.0625 (base) to 0.9876 (25), 0.9516 (50), 0.9257 (150), 0.8998 (300), no divergence
(the first run without warmup and clipping diverged at step 88). The base value differs from 3.2b because the corpus differs. Not done: base vs adapter generations, routed-expert LoRA on the real model.


### 3.2d Windows 4 and 5 (2026-12-05): second seed, RADV BACK_W, general text

Second seed of the run-3 recipe (`--window-seed 2`, `LLAMA_LORA_INIT_SEED=2` on every rank): held-out 1.0625 to 0.8945 (run 3: 0.8998). `MUL_MAT_ID_BACK_W` on RADV GFX1151: 46/46 `test-backend-ops` cases, `test-mul-mat-id-back-w-gpu` bit-identical to the CPU, GPU 19 to 77 times faster than the CPU op at MoE shapes; the DS4-size output (8.6 GB) is unsupported on that device and falls back to the CPU. General text (wikitext-2 test slice, 24 windows): base 2.1179, adapters 1.9313 and 1.9626, top-1 flat.

### 3.3 Tests

CPU loopback with the tiny DeepSeek V4 fixtures (`DSV4_TEST_GGUF`):

- `test-tp-train-driver`: the driver on in-process ranks. TP=3 adapter == single process (tight case: 2 steps, gap 2.7e-4, tolerance 2e-3; long case: 8 steps, gap 8.7e-3,
  tolerance 2e-2; the tiny random model is chaotic, a 1e-5 nudge of the start alone moves a 2-step result by 1.4e-2), cancel + resume (bit-exact with SGD), a rank dying or
  hanging mid-run (all ranks fail within seconds, the checkpoint resumes), symmetric refusals, and the same run through the real command layer.
- `test-tp-train-cli.py`: `llama-finetune --tp 3` plus two `llama-tp-worker` processes vs the single-process CLI, SIGKILL of a worker, SIGINT, flag refusals.
  `TP_CLI_ONLY=<scenario>` runs one.
- `test-tp-train-server.py`: the same through `llama-server --tp 3` and the HTTP routes. `TP_SERVER_ONLY=<scenario>` runs one.

## 3b. Expert-parallel LoRA training (DeepSeek V4)

Full design: `docs/expert-parallel-training.md`. Each rank holds E/N of the routed experts of every MoE layer (the other tensors are replicated) and trains on its OWN
windows, so EP is also a data-parallel layout: N ranks consume N windows per optimizer step. The router runs on every rank; tokens go to the rank that owns their expert
by an all-to-all (`a2a`, default) and come back by the mirror all-to-all, where the router weights are applied. The other mode, `gather`, all-gathers the activations,
computes the local experts for every token and reduce-scatters the result. The adapters (including the ones on the expert tensors, which are shared by all experts) are
replicated: their gradients are all-reduced and divided by the number of ranks, so every rank holds bit-identical adapters. Expert weights are frozen under LoRA, so
no optimizer state is sharded today; the library supports expert-local trainable parameters (gradient not all-reduced, state on the owning rank) and tests them at the ggml level.

    # three processes, the --dp-* flags connect the group (rank 0 is the hub)
    llama-finetune -m dsv4.gguf -f data.txt --ep 3 --dp-world 3 --dp-rank 0 --dp-port 39700 -c 4096 -b 4096 -ub 4096 -fa off \
        --lora-rank 8 --lora-alpha 16 --lora-out out.gguf -epochs 2 -opt adamw -lr 1e-4
    llama-finetune ... --ep 3 --dp-world 3 --dp-rank 1 --dp-hub HOST0:39700   # and rank 2

| flag | meaning |
|---|---|
| `--ep N` | experts cut over N ranks; needs `--dp-world N` (the `--dp-*` group is the EP group), `--lora-rank`, `-fa off` on CPU |
| `--ep-layout contiguous\|interleaved` | which experts a rank owns (contiguous: expert e on rank e / ceil(E/N)-ish blocks, the first E mod N ranks get one more; interleaved: e mod N) |
| `--ep-mode a2a\|gather` | all-to-all dispatch (default) or all-gather + reduce-scatter |
| `--ep-capacity-rows R` | a2a receive capacity per rank; 0 = worst case N*T*K, nothing can overflow; a smaller R fails a step that exceeds it, it never drops tokens |

Refused with a reason: `--ep` with `--tp`, `--ep` without a matching `--dp-world`, `--ep` without `--lora-rank`, `--dp-param-sync broadcast`, and `--ep` on `llama-server`,
`llama-cli` and the completion program (a server that held a shard of the experts would route tokens to experts it does not have; the training server route is not
offered under EP). A DP x EP grid (EP groups times data-parallel replicas) works in the library and is tested on the CPU rig (2x2); it is not exposed on the command line.
The per-rank token counts (rows received by each EP rank, summed over layers) are available from `llama_ep_take_rows` and printed by the tests.

Cost: with `a2a` a rank multiplies `cap_rows` (worst case N*T*K) rows through its local experts every layer, most of them zero padding, so expert compute per rank does
not shrink with N until the `mul_mat_id` kernel skips padding (follow-up). The all-to-all is relayed through rank 0 (star transport): rank 0's link carries every payload.
What EP buys today is memory, and a different trade than TP: TP also cuts every expert 1/N but runs two all-reduces of the full residual per layer on identical data;
EP moves only the routed rows (K/N of them leave the rank on average) and gives each rank distinct data.

Memory per rank (routed experts only; attention, shared experts, router, embeddings and head are replicated under EP and sliced under TP):

| model | tensor | full | EP=3 | TP=3 |
|---|---|---|---|---|
| DS4 Flash, 155 GB file, 256 experts/layer | experts per rank per layer | 256 | 86 / 85 / 85 | 256 (each cut 1/3) |
| | routed expert bytes per rank (about 150 GB of the file) | about 150 GB | about 50 GB | about 50 GB |
| | replicated bytes per rank (attention, shared, router, embed, head: about 5 GB) | about 5 GB | about 5 GB (copy) | about 1.7 GB (slice) |
| | total weights per rank | 155 GB | about 55 GB | about 52 GB |
| tiny test model, 6 experts | EP=3 | 6 | 2 / 2 / 2 | |

(measured on the tiny fixture: expert bytes per rank 352512 x 3 = the 1057536 of the full model, exact; the DS4 line is arithmetic on the file size, not a measurement.)

### 3b.1 Tests

- `test-ep-a2a`: partition properties (E in {8,7,5,16,256}, N 1..5, both layouts), shard/unshard round trip, `all_to_all_v` bit-exact vs a single-process permutation for N=2,3,4
  over random variable splits including empty ones and a silent rank, abort of one rank fails the others in well under 5 s.
- `test-ep-moe` (ggml level, tiny MoE E=8 top-2, N=2,3,4, E not divisible by N): loss, replicated and expert-local gradients equal the single process (relative error
  3e-6 to 6e-6, tolerance 5e-5), 20-step curve gap 3e-7, replicated parameters bit-identical, expert shards equal the matching slice of the single run, the never-routed expert is
  unchanged, a 2x2 DP x EP grid, a rank dying at step 3 stops the others at step 3. `EP_TEST_MUTANT=1..5` (wrong id remap, no backward all-to-all, no replicated reduce, wrong
  combine weights, no gradient scale) each make it fail.
- `test-deepseek4-ep-train` (tiny DeepSeek V4, `DSV4_TEST_GGUF`): loading cuts exactly the expert tensors, forward loss equals the single process (gap up to 9e-5),
  one SGD step of EP=2,3,4 (a2a, contiguous and interleaved, 6 experts over 4 ranks = 2/2/1/1) and EP=2 gather equals the data-parallel full-model reference (adapter gap
  3e-6 to 1.3e-5 on a 1.2e-2 move, i.e. 3e-4 relative), adapters bit-identical across ranks, a 20-step SGD curve, a rank dying.
- `test-ep-train-cli.py`: three `llama-finetune --ep 3` processes equal the same three processes data parallel on the full model (adapter gap 6.5e-4), SIGKILL of one
  rank takes the others down in under a second, flag refusals.

## 4. Granite MoE (`granitemoe`) training

IBM Granite 3.x MoE (for example `ibm-granite/granite-3.1-1b-a400m-base`) trains through the same native path as the dense models: `llama-finetune`, LoRA or full
fine-tune, and every mode of sections 1 and 2 (layer split, data parallel). Tested by `tests/test-granitemoe-train.cpp` (CPU, and CUDA with `GRANITE_TEST_NGL=99`).

What the graph does (`src/models/granite.cpp`, `build_moe_ffn` in `src/llama-graph.cpp`), all with a backward:

- mup multipliers: `embedding_multiplier` on the token embeddings, `attention_multiplier` as the attention scale (instead of `1/sqrt(head_dim)`), `residual_multiplier` on both
  residual adds, `logits_scaling` divides the logits. The tests change each one and require train and inference graphs to move together.
- Router: softmax over all experts, top-k by `argsort`, the selected weights are gathered with `get_rows` and renormalised to sum to 1. The expert indices carry no gradient; the
  weights do, so the router matrix learns through the weights (top-k flips make the loss piecewise smooth).
- Experts: stacked tensors `ffn_{gate,up,down}_exps` through `mul_mat_id`; the optional shared expert (`ffn_*_shexp`) through the dense FFN path.
- Not covered: Granite 4 hybrid (`granitehybrid`, Mamba-2 plus MoE). `GGML_OP_SSM_SCAN` has no backward and there is no stateless training graph for the recurrent layers, so
  `llama_opt_unsupported_reason` refuses it with a message that says so. Train a `granitemoe` or dense `granite` model instead.

LoRA targets (`--lora-targets`; with no flag, every linear weight except the router): attention `attn_q attn_k attn_v attn_output`, the routed experts `ffn_gate_exps ffn_up_exps
ffn_down_exps` and, when the model has one, the shared expert `ffn_gate_shexp ffn_up_shexp ffn_down_shexp`. The router (`ffn_gate_inp`) is opt-in by name: an adapter on it shifts the
discrete top-k choice, which a finite-difference view of the loss cannot follow, so it stays out of the default. It does learn when asked (a nonzero gradient is a test). The expert
adapter is ONE A/B pair per projection that all experts of the layer share (`build_lora_mm_id`): it adapts the layer's experts jointly, it is not a per-expert LoRA.

Defects in shared code found and fixed while bringing this up (each has a RED-then-GREEN ggml-level test, and they touch every MoE or GQA model that trains):

- `GGML_OP_GET_ROWS` backward gave a ZERO gradient for a 3D source (`ggml/src/ggml.c`); the routing weights are exactly that, so the router and everything below it received no
  gradient from the weights. Now a one-hot contraction (`tests/test-get-rows-3d-grad.cpp`, `tests/test-moe-router-grad.cpp`).
- The graph allocator ran `SOFT_MAX_BACK`, `RMS_NORM_BACK` and `L2_NORM_BACK` in place on their second operand, which the kernels still read after they begin writing the output
  (`ggml/src/ggml-alloc.c`): wrong gradients of everything upstream of a softmax whose upstream gradient is a view (the router pick). Fixed in the allocator, not in the callers.
- The K and V projections received exactly zero gradient (the KV-cache write was disconnected from the attention read; fix `kv_grad_passthrough`, merged earlier from the
  embedding-finetune branch). Every LoRA trained before that fix had inert `attn_k` and `attn_v` adapters. The price is an extra copy per layer in training (the fix's commit message
  quotes about 2x slower training on KV-cache architectures, not re-measured here).
- The CUDA `GGML_OP_ACC` kernel recovered the view coordinates by successive division by the strides, which is only valid when the strides nest; the transposed V cache of
  non-flash attention (`nb1 > nb2`) is a view where they do not, so on CUDA the V gradient was wrong (attn_v group norm 3.9e-3 against 5.4e-3 on CPU). The kernel now scatters
  by source element (`ggml/src/ggml-cuda/acc.cu`). Test: `MULMAT_GRAD_GPU=1 tests/test-mul-mat-broadcast-grad` (the V-cache case: max error 1.8 before, 1.8e-3 after, where
  1e-3 is the TF32-level noise of every CUDA case).
- Flash attention in the TRAINING graph (`-fa on`) crashes in the Granite test (`GRANITE_TEST_FA=1`); not investigated. Use `-fa off` for training, as the CPU backend requires anyway.

### 4.1 Parallel runs that were checked (tiny fixture and the real 1B model)

The tiny fixture (`GRANITE_TEST_DUMP=file.gguf test-granitemoe-train`, `SHARED=1` adds the shared expert) has a single-character vocabulary so the CLI can tokenise ASCII text.

- Two data-parallel ranks on one CPU host (`--dp-world 2`, `--dp-param-sync verify`): both exit 0, the final `adapter crc` is identical on both ranks (`8b1a1c63`), `verify` checked
  the parameters after every step.
- Cross-host, mixed hardware: rank 0 on the CUDA box (`-ngl 99`), rank 1 on a CPU-only host over TCP. With `--dp-param-sync broadcast` both finish with the same adapter CRC
  (`22210873`). With `verify` the run stops at step 1 with "parameters differ across ranks ... use --dp-param-sync broadcast on mixed hardware", as documented in section 2: a
  CUDA and a CPU rank do not agree to the last bit, by design of the check it is caught and not silently accepted.
- Layer split on the real 1B model (`-ngl 12`: 12 of 25 layers on CUDA0, the rest and the KV of those layers on the CPU backend) against all layers on CUDA, 19 steps of the same data and
  settings: the per-step loss differs by at most 1.4e-2 (relative 3.4e-3), no drift. It is slow (about a minute per step: the CPU half dominates), so it is a capacity tool, not a speed one.
- CPU against CUDA on the real model, the same 19 steps: the per-step loss differs by at most 3.4e-3 (relative 7e-4), no drift.

**Expert parallelism is NOT implemented.** Data parallelism replicates all experts on every rank (the 1B model is 2.7 GB in F16; a model whose experts do not fit on one rank
cannot be trained this way). The layer split of section 1 places whole layers, experts included, on a device; it does not shard the experts of one layer across devices or hosts.
There is no all-to-all of tokens to expert owners, no expert-sharded optimizer state, and the LoRA expert adapter is shared by all experts so there is nothing per-expert to shard
today. Sharding experts would need a token dispatch/combine collective in the graph and a per-expert adapter layout; it is future work.

## 4b. Collective interface and topologies (`src/llama-collective.{h,cpp}`, plan P2a/P2b)

Everything above talks to the TCP star through `llama_dp` / `tp_comm`. The collective interface puts one object in front of the transports: `collective_group` (all-reduce, reduce-scatter,
all-gather, broadcast over F32 buffers) with capabilities, a request lifecycle and one progress thread. The star transport behind it is the existing one with the same algorithms
(`coll_star` repeats `zero_reduce_scatter` / `zero_all_gather` of `llama-dp.cpp` on `tp_comm`), so it stays the numerical reference. Nothing in `llama-dp.cpp`,
`llama-tp.cpp` or `ggml-opt.cpp` changed: the groups plug in through adapters with the signatures of `ggml_opt_zero_comm` and `ggml_opt_dp_fn`
(`coll_zero_reduce_scatter`, `coll_zero_all_gather`, `coll_zero_all_sum`, `coll_dp_reduce_grads`; `ud` = the group). A group is built on an established star communicator:
`collective_create(dp->comm.get(), cfg, &why)`. Wiring into `llama-finetune` (a `--dp-collective` flag) waits for the checkpoint work package to release those files.

| | |
|---|---|
| operations | `all_reduce(buf, n)` (sum, in place), `reduce_scatter(in, n, bounds, out)` (slice r = `[bounds[r], bounds[r+1])`, zero-length slices allowed), `all_gather(buf, n, bounds)`, `broadcast(buf, bytes, root)` |
| lifecycle | `enqueue_*` returns a `coll_request_ptr` at once; `wait(req, timeout_ms)` (a timeout leaves the request in flight); `abort(reason)` fails everything queued and in flight and shuts the links down; `generation()` (fences a stale rank: refused at `create()` and checked in every message header); `sequence()` (requests enqueued so far, checked in every header) |
| topologies | `star` (reference), `mesh` (the existing 3-rank full-mesh all-reduce, built into the star communicator with `tp_config::mesh`), `ring` (chunked reduce-scatter + all-gather), `tree` (binary reduce + broadcast), `nccl` (P2c, device buffers, default off, see below) |
| selection | `coll_topology::automatic` reads the policy table (`coll_policy_choose`); `LLAMA_COLL_TOPOLOGY=ring|tree|star|mesh` forces one for an experiment; `LLAMA_COLL_POLICY=file` replaces the table (`op world min_bytes topology` lines) |
| handshake | over the star: generation, world, forced topology and capability mask must agree on every rank (a mismatch fails `create()` on all ranks with the reason); then every rank listens on its own port, the address table travels over the star, ranks open one socket per pair |
| failure | every message header carries generation, sequence, operation, element count, step and segment; any mismatch fails the receiver at once, a failing rank shuts every socket so the others see EOF, a frozen rank is caught by the per-operation deadline (`op_timeout_ms`, default 600 s); the group is broken afterwards |
| threading | one progress thread per group executes the requests in enqueue order; the `tp_comm` under a group must not be used by anyone else while requests are in flight |

Numerics. Every topology hands every rank the same bits (a sum is reduced once and copied). The ring sums chunk c in the order c+1, c+2, ..., c, the tree sums own + left child + right child,
the star sums in rank order, so float results differ from the star by rounding only; for data that sums exactly (small integers) all topologies are bit-identical to the star, all-gather
and broadcast are pure copies. Mean scaling (`1/world`) stays with the caller, as before. The ring needs no hub: each rank sends 2(W-1)/W of the payload per all-reduce (checked by `test-collective --only bytes`),
the star hub moves 2(W-1) payloads.

### Collective topology policy (measurement matrix, 2026-12-05)

`bench-collective` (`tests/bench-collective.cpp`) times one collective, median of N repetitions after one warm-up (3 for 512 MB up to 400 for 4 KB), payload = the F32 buffer. Median milliseconds.

Measured columns:

- **loopback**: all ranks are threads of one process on a single 8-core host (CPU only, `nice 15`, no GPU touched), worlds 2, 3, 4, payload 4 KB / 1 MB / 64 MB / 512 MB, all three operations. The mesh column exists for world 3 only (the existing 3-rank all-reduce). A finer sweep (8 KB .. 512 KB) located the crossovers.
- **LAN**: two ranks across two separate hosts, world 2. The route between them is Wi-Fi (about 27 MB/s, 5-7 ms per message), so this column is a high-latency, low-bandwidth link, not a data-centre LAN. 4 KB / 1 MB / 16 MB / 64 MB (all-reduce only for 64 MB); 512 MB was not run on this link (about 40 s per repetition).
- **USB4 ring**: measured across a 3-node AMD Strix Halo USB4 point-to-point ring (see "Strix USB4 column" below).

**Loopback, all-reduce, median ms**
| world | payload | star | mesh | ring | tree | best |
|---|---|---|---|---|---|---|
| 2 | 4 KB | 0.006 | - | 0.010 | 0.009 | star |
| 2 | 1 MB | 0.151 | - | 0.082 | 0.090 | ring |
| 2 | 64 MB | 31.299 | - | 9.043 | 11.792 | ring |
| 2 | 512 MB | 209.025 | - | 77.130 | 103.982 | ring |
| 3 | 4 KB | 0.008 | 0.007 | 0.016 | 0.012 | mesh |
| 3 | 1 MB | 0.268 | 0.267 | 0.118 | 0.173 | ring |
| 3 | 64 MB | 43.682 | 43.553 | 17.170 | 26.087 | ring |
| 3 | 512 MB | 302.602 | 302.332 | 132.362 | 235.428 | ring |
| 4 | 4 KB | 0.010 | - | 0.026 | 0.017 | star |
| 4 | 1 MB | 0.371 | - | 0.137 | 0.249 | ring |
| 4 | 64 MB | 58.079 | - | 23.966 | 40.692 | ring |
| 4 | 512 MB | 399.312 | - | 185.424 | 289.925 | ring |

**Loopback, reduce-scatter, median ms**
| world | payload | star | mesh | ring | tree | best |
|---|---|---|---|---|---|---|
| 2 | 4 KB | 0.006 | - | 0.006 | 0.009 | star |
| 2 | 1 MB | 0.091 | - | 0.066 | 0.132 | ring |
| 2 | 64 MB | 40.313 | - | 24.604 | 31.429 | ring |
| 2 | 512 MB | 324.094 | - | 182.074 | 251.735 | ring |
| 3 | 4 KB | 0.007 | - | 0.010 | 0.012 | star |
| 3 | 1 MB | 0.136 | - | 0.081 | 0.186 | ring |
| 3 | 64 MB | 51.798 | - | 33.427 | 46.834 | ring |
| 3 | 512 MB | 399.922 | - | 249.599 | 363.282 | ring |
| 4 | 4 KB | 0.009 | - | 0.015 | 0.020 | star |
| 4 | 1 MB | 0.179 | - | 0.094 | 0.284 | ring |
| 4 | 64 MB | 63.878 | - | 40.812 | 66.534 | ring |
| 4 | 512 MB | 480.038 | - | 305.132 | 525.505 | ring |

**Loopback, all-gather, median ms**
| world | payload | star | mesh | ring | tree | best |
|---|---|---|---|---|---|---|
| 2 | 4 KB | 0.006 | - | 0.007 | 0.008 | star |
| 2 | 1 MB | 0.064 | - | 0.038 | 0.050 | ring |
| 2 | 64 MB | 7.539 | - | 3.474 | 6.050 | ring |
| 2 | 512 MB | 67.524 | - | 35.547 | 54.831 | ring |
| 3 | 4 KB | 0.007 | - | 0.010 | 0.012 | star |
| 3 | 1 MB | 0.102 | - | 0.055 | 0.069 | ring |
| 3 | 64 MB | 15.391 | - | 6.153 | 11.928 | ring |
| 3 | 512 MB | 118.983 | - | 61.985 | 123.573 | ring |
| 4 | 4 KB | 0.009 | - | 0.015 | 0.025 | star |
| 4 | 1 MB | 0.147 | - | 0.063 | 0.130 | ring |
| 4 | 64 MB | 22.808 | - | 9.505 | 16.055 | ring |
| 4 | 512 MB | 200.585 | - | 89.862 | 145.254 | ring |

**LAN (two hosts over Wi-Fi), all-reduce, median ms**
| world | payload | star | mesh | ring | tree | best |
|---|---|---|---|---|---|---|
| 2 | 4 KB | 7.007 | - | 6.993 | 7.005 | ring |
| 2 | 1 MB | 43.436 | - | 39.425 | 42.517 | ring |
| 2 | 16 MB | 618.949 | - | 614.032 | 620.263 | ring |
| 2 | 64 MB | 2537.725 | - | 2390.293 | 2587.791 | ring |

**LAN (two hosts over Wi-Fi), reduce-scatter, median ms**
| world | payload | star | mesh | ring | tree | best |
|---|---|---|---|---|---|---|
| 2 | 4 KB | 7.005 | - | 3.044 | 7.958 | ring |
| 2 | 1 MB | 32.061 | - | 19.830 | 43.185 | ring |
| 2 | 16 MB | 454.381 | - | 353.261 | 611.249 | ring |

**LAN (two hosts over Wi-Fi), all-gather, median ms**
| world | payload | star | mesh | ring | tree | best |
|---|---|---|---|---|---|---|
| 2 | 4 KB | 7.002 | - | 3.029 | 7.030 | ring |
| 2 | 1 MB | 33.257 | - | 18.449 | 24.897 | ring |
| 2 | 16 MB | 491.895 | - | 298.441 | 305.042 | ring |


The LAN star rows come from a first run of the same link a few minutes earlier (that run stalled at the ring group because rank 0 advertised 127.0.0.1; the star numbers were complete and are kept), so star vs ring on the LAN is two runs, not interleaved.


Reading. On loopback the ring wins from 64 KB (world 2) / 128 KB (worlds 3, 4) up, by 1.1x at the crossover, 1.8-2.7x at 1 MB, 2.4-3.5x at 64 MB and 2.2-2.7x at 512 MB (all-reduce; world 4 at 512 MB: 399 vs 185 ms); reduce-scatter and all-gather follow the same
pattern. Below the crossover the star wins: a ring pays 2(W-1) dependent hops, the star two. The tree never beat both of the others for all-reduce (it reaches 1.7x over the star at world 2, 512 KB, but the ring is
better at 1 MB and above), and it wins the broadcast only at world 4 above 64 KB (1.1-1.3x). The existing 3-rank mesh is level with the star on loopback (within 0.5 % at 1 MB and above; 14 % ahead at 4 KB, 0.007 vs 0.008 ms, which is timer-noise territory): it was built for serving latency on a link, which loopback does not model; for training payloads the ring is 2.3-2.5x faster than the mesh at 1 MB and above on world 3.
Ring is therefore NOT assumed to win on three nodes: below 128 KB it loses to the star on all three worlds.

Default policy (`coll_policy_choose`, table in `llama-collective.cpp`, asserted by `test-collective --only policy`): all-reduce uses the star below 64 KiB (world 2) or 128 KiB
(worlds 3 and up) and the ring above; reduce-scatter and all-gather use the ring from the first byte at world 2 (the LAN column: 2.3x at 4 KB; loopback: a tie of microseconds) and follow the all-reduce crossover at worlds 3 and up; broadcast uses the star except the tree at world >= 4 and >= 64 KiB. No default row selects the tree for all-reduce. The default of a deployed job stays the star:
a job opts in with a group created in `automatic` mode, and nothing in `llama-finetune` does that yet.

Caveats. Loopback measures memory copies and the kernel, not a wire: it says the ring's byte count and pipeline are sound, not what the USB4 ring does. Rented-GPU results do not transfer to the
Strix ring (plan, risk register). The LAN column is a Wi-Fi link: at world 2 every topology moves the same bytes over the one link, so all-reduce is link-bound for all of them; the ring's
advantage there is reduce-scatter / all-gather (1.3-1.8x from 1 MB, 2.3x at 4 KB where it saves a round trip of 7 ms) where the star sends the data to rank 0 and back. The USB4 column decides the production defaults; until it exists the table is the loopback
table above.

### Strix USB4 column (measured 2026-12-07)

Three CPU ranks of `bench-collective` (no GPU opened) over point-to-point USB4 links (`thunderbolt-d0/d1`, mtu 9000, ping rtt 0.45-0.60 ms average): world 2 on each of the three links, world 3 on a 3-node ring (node 0 = hub; ring links node 0–node 1, node 1–node 2, node 2–node 0; mesh leaf link node 1–node 2). Because every link is a separate subnet, each rank advertises one address per neighbour (`--advertise-by-rank`, `coll_config::advertise_by_rank`). Median ms, 3 repetitions at 512 MB, 8 at 64 MB, 100 at 1 MB, 400 at 4 KB after one warm-up; algbw = payload / median.

**World 2, point-to-point USB4 link (the other two links agree within 15 %)**
| op | payload | star | ring | tree | best |
|---|---|---|---|---|---|
| all-reduce | 4 KB | 0.042 | 0.038 | 0.036 | tree (noise) |
| all-reduce | 1 MB | 1.027 | 0.929 | 1.771 | ring |
| all-reduce | 64 MB | 94.304 | 55.296 | 105.860 | ring |
| all-reduce | 512 MB | 713.710 | 438.235 | 817.109 | ring (1.63x, 1.23 GB/s) |
| reduce-scatter | 4 KB | 0.028 | 0.021 | 0.033 | ring |
| reduce-scatter | 1 MB | 1.413 | 0.482 | 1.727 | ring |
| reduce-scatter | 512 MB | 948.320 | 412.248 | 964.006 | ring (2.3x) |
| all-gather | 4 KB | 0.029 | 0.019 | 0.028 | ring |
| all-gather | 1 MB | 1.279 | 0.431 | 0.894 | ring |
| all-gather | 512 MB | 623.024 | 216.945 | 408.926 | ring (2.9x, 2.48 GB/s) |

**World 3, 3-node USB4 ring**
| op | payload | star | mesh | ring | tree | best |
|---|---|---|---|---|---|---|
| all-reduce | 4 KB | 0.032 | 0.025 | 0.065 | 0.042 | mesh |
| all-reduce | 1 MB | 1.138 | 1.048 | 1.134 | 1.858 | mesh (within 8 %) |
| all-reduce | 64 MB | 69.478 | 70.166 | 66.083 | 189.383 | ring (5 %) |
| all-reduce | 512 MB | 532.237 | 536.962 | 530.371 | 1632.815 | tie (about 1.0 GB/s) |
| reduce-scatter | 4 KB | 0.027 | - | 0.033 | 0.040 | star |
| reduce-scatter | 1 MB | 1.304 | - | 0.583 | 1.862 | ring |
| reduce-scatter | 512 MB | 1423.837 | - | 409.021 | 1767.647 | ring (3.5x) |
| all-gather | 4 KB | 0.027 | - | 0.033 | 0.043 | star |
| all-gather | 1 MB | 1.188 | - | 0.556 | 0.924 | ring |
| all-gather | 512 MB | 1036.737 | - | 262.966 | 823.013 | ring (3.9x, 2.04 GB/s) |

Reading. The loopback table said "ring wins from 128 KB"; on USB4 that holds for reduce-scatter and all-gather (1.8-3.9x from 1 MB, ring ahead from the first byte at world 2 and below 4 KB at world 3 the star wins by 0.006 ms) but NOT for three-rank all-reduce: with the hub on the node that has both links, the star moves the same bytes as the ring and the two tie from 64 MB (1.0 GB/s both), the existing mesh also ties, and only the 4 KB all-reduce favours the mesh/star (0.025 / 0.032 ms against the ring's 0.065). The tree is the worst all-reduce at world 3 (3.1x slower at 512 MB) and the best of nothing. Absolute speed: about 1.0-1.3 GB/s all-reduce algbw and 2-2.7 GB/s for the one-direction collectives, far under the 40 Gbit/s signalling rate, i.e. the TCP stack and the host-side sum are the limit, not the wire. Consequence for the defaults: keep the table above (the crossover at 64 KiB / 128 KiB is unchanged; at world 3 the ring's all-reduce is a tie, so no row needs to change), and keep the star as the production default for plain DP all-reduce. Not measured: world 4 (there are three nodes), payloads between the four sizes, GPU buffers, and concurrent traffic from a serving group (the window stopped it).

### comm-bound-dp3 on the Strix ring (measured 2026-12-07)

Window `m1-commbound-20261207` (milestone M1, 0.11 h of its 2 h). `llama-finetune` CPU ranks (`-ngl 0 -fa off -t 16`), SmolLM2-135M converted to F32 (the Q8_0 file has no trainable weights: `FLASH_ATTN_BACK` and the weights assert), window 512, `--zero 0`, 3 ranks, 18 optimizer steps, `LLAMA_DP_TIMING=1`. The plan's "existing collective timers" are `tp_stats` in the TP communicator, which the DP path never printed; the new env switch prints per reduction the seconds in the gradient reduction (device-to-host copies, the all-reduce, scale, copies back), the seconds in the all-reduce alone and the wall clock since the first reduction. Gradient per step is 425 MB, not the plan's 540 MB (the tied embedding is one tensor).

| run | reduce s / step | step s | communication fraction | all-reduce wire only |
|---|---|---|---|---|
| 1 | 1.215 | 2.983 | 40.7 % | 37.9 % |
| 2 | 1.228 | 3.023 | 40.6 % | 37.8 % |
| 3 | 1.686 | 3.483 | 48.4 % | 46.0 % |

Median 40.7 %, which is above the 15 % overlap threshold. A loopback rehearsal of the same three ranks on one host (39 steps of pseudo-text) measured 7.1 %. All three runs ended with identical losses to the loopback run (final 1.33045).

#### Second measurement (39 optimizer steps)

Three ranks over the USB4 links, 39 optimizer steps, `-ngl 0 -t 16`, SmolLM2-135M F32, window 512, `--zero 0`. All three ranks of all three runs exited 0.

| run | reduce s / step | step s | communication fraction | all-reduce wire only |
|---|---|---|---|---|
| 1 | 0.748 | 1.465 | 51.0 % | 45.0 % |
| 2 | 0.755 | 1.466 | 51.5 % | 45.6 % |
| 3 | 0.760 | 1.468 | 51.8 % | 45.8 % |

Median 51.5 % (the 2026-12-07 run: 40.7 %, 18 steps). Measured, never gated. The step count differs (39 against 18), so the two medians are not a like-for-like comparison. Rank 0 also logs `gguf_write_to_file: failed to open file ''` (the run has no `--lora-out`, so the final save has no path) and a compute-buffer size warning (931 MiB against 99 MiB expected, `llama-context.cpp:495`); both were seen and not investigated, and the ranks trained and exited 0 regardless. Loopback rehearsal of the fixed script (39 steps, one host): 3.2 %.

### P2d overlap spike (finding)

Question: is there a hook to start a bucket's reduction before the backward graph ends? Toy: `tests/spike-collective-overlap.cpp` (not an acceptance test): a stack of dense layers with a real
`ggml_build_backward_expand` graph, one gradient bucket per layer, two loopback ranks, ring.

- **`ggml_backend_sched_set_eval_callback`: usable.** With the callback set, the scheduler computes the graph in pieces and calls the callback `ask = true` for each node (the answer says whether the caller wants to observe it)
  and `ask = false` after computing it, on the compute thread, after a `ggml_backend_synchronize`. Asking only for the gradient node of each bucket keeps every other node batched. In the callback the gradient
  tensor is complete, so `enqueue_all_reduce` on its data starts the reduction on the group's progress thread and compute continues. All 12 buckets were observed on every step, the first one (the last layer's gradient) about
  35 ms before the graph ended, and the overlapped gradients were bit-identical to the synchronous ones on both ranks for every step.
- **`ggml_backend_sched_graph_compute_async`: no hook.** It returns after the whole graph is submitted. The CPU backend has no async path (`graph_compute` is synchronous), and on a GPU backend the only completion events are at split boundaries,
  not per node. It is useful for the other half (not blocking the host while the GPU runs) but gives no signal that a given gradient is ready.
- **In-graph custom op (the ZeRO-3 pattern, E7):** works already for stage 3 (the reduce-scatter node runs inside the backward graph, synchronously on the CPU backend), but it is synchronous by construction: it blocks the compute thread for the whole collective,
  which is the thing P2d wants to avoid. It would only overlap if the node enqueued and a later node waited.
- **Splitting the backward graph into per-bucket subgraphs:** equivalent to the callback with more bookkeeping; no advantage found.

Measured (CPU, 4 compute threads, 2 loopback ranks on a shared host, ring, median of 20 steps; treat as indicative):

| shape | gradient/step | synchronous | callback overlap | change |
|---|---|---|---|---|
| 12 layers, D 768, batch 192 | 28 MB | 92.9 ms | 105.5 ms | +13.6 % (compute-bound: the observed nodes break up batched compute and the progress thread competes for cores) |
| 12 layers, D 1536, batch 8 | 113 MB | 52.9 ms | 39.9 ms | -24.6 % |
| 24 layers, D 1024, batch 16 | 101 MB | 61.5 ms | 48.7 ms | -20.8 % |

Verdict: **a hook exists (the eval callback) and it works on a host-memory backend**; the gain is real when communication is a large share of the step and negative when it is not, which is exactly the plan's P2d start condition
(communication about 15 % or more of the step on `comm-bound-dp3` over Strix TCP; measured 2026-12-07 at 40.7 %, see "comm-bound-dp3 on the Strix ring"). Costs and unknowns the P2d work package must price: each observed node costs
a backend synchronize and a graph-view launch (on CUDA this defeats graph capture for those pieces); on a device backend the gradient must be staged to the host first (or reduced by NCCL, P2c); the gradient accumulators
of `ggml_opt` add the micro-batch gradient into an accumulator node, so only the LAST micro-batch's final node of a bucket may start the reduction (accumulation boundaries); clipping and the optimizer step must wait for every request.
**P2d is not built by this work.**

### NCCL provider (P2c)

`src/llama-collective-nccl.{h,cpp}` is the provider, always compiled and **off by default**: a group uses NCCL only when `coll_config::topology == nccl`; `automatic` never selects it, and no production profile sets it (no owned node has two CUDA GPUs; there is no consumer).
The vendor calls sit behind `coll_nccl_backend`; the real backend (`llama-collective-nccl-real.cpp`, libnccl + the CUDA runtime) is compiled only with `-DLLAMA_NCCL=ON` (`cmake/nccl.cmake`; ON without nccl.h/libnccl/CUDA toolkit is a configure error, never a silent downgrade). Without it the provider reports "built without NCCL".

* **Selection and refusal.** Every rank reports whether NCCL is usable on it; the verdict (the first problem in rank order) is the same on every rank over the star, so either every rank builds a communicator or none does. The same vote follows the communicator join. A requested NCCL that cannot initialise is an error on every rank (`NCCL requested but not available ...` / `... could not initialise ...`) unless `allow_tcp_fallback` is set; that flag must be equal on every rank (the handshake refuses a mismatch), and then every rank falls back to TCP and logs it.
* **Device buffers only.** Buffers are device pointers of the rank's own device (`coll_config::cuda_device`, default the thread's current device). A host pointer fails the request ("never stages through the host") instead of being copied; `stats().host_copies` stays 0 by construction. The caller must have finished the work that produced the buffer before `enqueue` (the provider runs on its own stream). The DP/ZeRO adapters (`coll_zero_*`, `coll_dp_reduce_grads`) pass host pointers and are therefore TCP-only.
* **Mapping.** All-reduce and broadcast are single NCCL calls; reduce-scatter and all-gather with equal slices use `ncclReduceScatter`/`ncclAllGather`; uneven or zero-length slices use one `ncclReduce`/`ncclBroadcast` per non-empty slice in one NCCL group (an empty slice issues no call on any rank). Zero-count operations issue no NCCL call.
* **Bounded abort.** The progress thread polls the stream and `ncclCommGetAsyncError`; on an error, on `abort()` from any thread, or after `op_timeout_ms` it calls `ncclCommAbort` and fails the group. A killed or frozen peer is therefore detected by NCCL's own error if it reports one, else by the timeout. Initialisation is non-blocking with a deadline (`connect_timeout_ms`).
* **Without NCCL or a GPU:** `test-collective-nccl` runs the provider against a fake backend on host memory (selection, votes, fallback, all four operations on worlds 1-4 with equal/uneven/zero-length slices and every root, host-pointer refusal, bounded abort; a mutant that reduces onto the wrong root fails it). It proves the provider logic, nothing about NCCL.
* **On GPUs:** `test-collective-gpu --provider nccl --worlds 2,3,4` validates NCCL on multi-GPU hosts; `--provider tcp` rehearses the same suite on any host.

### Tests (4b)

- `test-collective` (standalone, loopback; `--only sums|exact|bounds|broadcast|lifecycle|divergence|failure|kill|tokens|policy|nccl|zero|threads|bytes`): reference sums against a double-precision sum for counts 0, 1, 2, 3, 5, 7, 8, 13, 100, 1023, 4097,
  100001 and worlds 2-4 on star/ring/tree; integer-valued data bit-identical to the star and float data bit-identical across ranks; reduce-scatter and all-gather with uneven slices, empty ranks, all data on one rank, all-empty, segments of 16 floats;
  broadcast from every root with 0, 1, 3, 1023 and 20003 bytes; request lifecycle (queue order, sequence, generation, wait deadline, abort of a queued request, a request on a broken group); mismatched count, operation, sequence, generation and forced
  topology fail on ALL ranks inside the timeout; a frozen or vanished rank in every operation on every topology gives a bounded error on the survivors; SIGKILL of a rank process mid-run; unequal scored-token counts (including a rank with zero) reproduce the
  single-process normalised gradient; the policy table; NCCL refusal; the ZeRO adapters (window-relative mean reduce-scatter, all-gather, double sum); one progress owner; ring byte count.
- RED controls: `LLAMA_COLL_TEST_MUTANT=ring_no_add|ring_ag_skip_last|tree_drop_right_child` break one step of one algorithm; `test-collective --only exact` fails for each (manifest entries with `expect: fail`).
- `COLL_TOPOLOGY=ring|tree|star test-dp-train` and `COLL_TOPOLOGY=ring test-zero [--only GROUP]` run the existing data-parallel and ZeRO 1/2/3 suites with the transport replaced by the collective group
  (ranks bit-identical, trajectories equal to the single process within the suites' own tolerances, stage-3, mutation, checkpoint and rank-death groups included).

## 5. Tests of the data-parallel and multi-device paths

- `test-opt-multi-device`: ggml level; AdamW momentum on the second device must match a single-device run (fails on the old placement).
- `test-dp-train`: forked loopback ranks vs one process on the combined batch (bit-exact), unreduced control, sync-mode behavior.
- `test-train-multi-device`: dense LoRA, dense full fine-tune and tiny DS4 LoRA, single device vs split vs CPU. Needs a GPU; `DSV4_TEST_GGUF` points at the
  tiny DS4 fixtures. `TRAIN_MD_DUMP=file.gguf` writes the dense fixture with a single-character vocabulary for CLI runs.
- `test-granitemoe-train` (label main, CPU; `GRANITE_TEST_NGL=99` runs the same checks on CUDA with a wider finite-difference bar): gate and default LoRA targets, graph against an
  independent double-precision implementation, router gradient, train graph == inference graph for every mup multiplier, slope-fit gradient check of every LoRA tensor, full
  expert-weight training, 20-step loss decrease with a flat-lr control. `GRANITE_TEST_ONLY=<substring>` runs one test; the mutation sweep needs one at a time.
- `test-get-rows-3d-grad`, `test-moe-router-grad`, `test-mul-mat-broadcast-grad`: the ggml-level checks behind the shared-code fixes of section 4. The last one also runs on a GPU
  backend with `MULMAT_GRAD_GPU=1`.

## Expert-weight gradient on Vulkan and CUDA (`GGML_OP_MUL_MAT_ID_BACK_W`)

`dW[:, j, e] = sum over (token t, slot s) with ids[s, t] == e of grad[j, s, t] * b[:, s % n_b_used, t]`. The op overwrites its result (no `+=` inside the op); a weight used twice
accumulates through the graph's `ADD`, and repeated runs into the same buffer give the same bits.

- Vulkan (`mul_mat_id_back_w_list.comp`, `mul_mat_id_back_w.comp`): three dispatches. Workgroup e counts the pairs routed to expert e, then lists them in ascending pair order
  (start offset = sum of the lower experts' counts); then one 64 x 64 tile reduction per (k tile, m tile, expert) walks that list. Every output element has one owner and is
  summed in ascending order with F32 FMAs: no atomics, deterministic, bit-identical to the CPU op on the RTX PRO 6000. b and grad may be F32 / F16 / BF16 (nine shader variants), rows
  contiguous, strides free. A result larger than `maxStorageBufferRange` (DS4: 256 experts x 4096 x 2048 floats = 8.6 GB) is bound in chunks of whole, offset-aligned expert slabs.
  `GGML_VK_NO_MMID_BACK_W=1` reports the op as unsupported again (CPU fallback; rollback switch and the "before" of the benchmarks).
- CUDA: the same expert-sorted segmented reduction, now with a 128 x 128 output tile (8 x 8 registers per thread, float4 shared-memory reads, pair offsets resolved once per
  chunk, register prefetch of the next chunk) for outputs with k and m >= 96; narrower outputs keep the 64 x 64 tile. Same reduction order as before, so the results did not change.
- Tests: `test-backend-ops -o MUL_MAT_ID_BACK_W`, `test-mul-mat-id-back-w-gpu` (also `MIDBW_BENCH=1`), `test-moe-expert-train` (end to end, `MOE_BENCH=1` for the step timing and
  scheduler split count of a 6-layer stack).
