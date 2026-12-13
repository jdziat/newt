# LittleBit for Granite MoE: design, results, limits

Implementation of the plan in `docs/littlebit/granite-moe.md` (the design note written alongside the dense Granite MoE LoRA training work). Model: `ibm-granite/granite-3.1-1b-a400m-base` (`GraniteMoeForCausalLM`, ggml arch `granitemoe`): 24 layers, hidden 1024, 16 heads / 8 KV heads, 32 routed experts with top 8, expert FFN 512, no shared expert, tied embeddings, mup multipliers (embedding 12, residual 0.22, attention 1/64, logits 1/6). Clean-room from arXiv 2506.13771 as the rest of `docs/littlebit`.

Code: `scripts/littlebit/granite_moe.py` (stacked factorization, converter, GGUF writer), `scripts/littlebit/qat_moe.py` (trainer module), 3 small hooks in `qat.py`, op `GGML_OP_LITTLEBIT_MUL_MAT_ID` (CPU, CUDA), loader and graph in `src/`. Tensor layout and op: `docs/littlebit/format.md`, "Expert stacks".

## Design

**Per-expert factors.** Each expert of `ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps` is factorized on its own: own `U, V, h, g, l` and own residual path. The three stacked tensors per layer keep one tensor per factor with a trailing expert axis, so a layer has 3 x 10 factor tensors, not 3 x 32 x 10. All experts of a stack share the rank (a stack must stay rectangular); the rank comes from the bit budget of ONE expert's shape.

**Rank and bit budget per expert** (`granite_moe.budget`, exact bit counts, residual path on, F16 scales):

| tensor | expert shape | rank at 1.0 bpw | bits per expert | bpw | MiB per layer stack (32 experts) |
|---|---|---|---|---|---|
| gate, up | 512 x 1024 | 153 | 523 968 (of 524 288 weights) | 0.9996 | 2.0 |
| down | 1024 x 512 | 153 | 523 968 | 0.9996 | 2.0 |

(Bits per expert = `2 (r (d_out + d_in) + 16 (d_out + d_in) + 16 r)` = 2 (153 x 1536 + 16 x 1536 + 2448) = 523 968; the stored file adds row padding of the rank to whole bytes, see the size table.) Attention uses the 2D rank of its own shape: q and o 1024 x 1024 rank 238, k and v 512 x 1024 rank 153.

**Per-expert versus experts sharing their input side.** The alternative that needs no new op shape is one big LittleBit linear over the experts stacked along the output axis, `(E d_out) x d_in`, which shares `V, g, l` across experts and keeps `U, h` per expert. At the same bits it gets a much larger rank (465 versus 153 for gate and up, 235 versus 153 for down). Measured on the real weights (init quality, relative Frobenius error of the reconstruction, mean over the 32 experts; `scripts/littlebit/expert_design_study.py`, layers 0, 12, 23, 1.0 bpw):

| layer, tensor | per-expert (rank 153) mean / worst | shared input (rank 465 or 235) mean / worst |
|---|---|---|
| 0 gate | 0.747 / 0.784 | 0.761 / 0.782 |
| 0 up | 0.761 / 0.799 | 0.760 / 0.815 |
| 0 down | 0.775 / 0.803 | 0.772 / 0.779 |
| 12 gate | 0.749 / 0.766 | 0.752 / 0.762 |
| 12 up | 0.762 / 0.774 | 0.756 / 0.764 |
| 12 down | 0.754 / 0.768 | 0.771 / 0.775 |
| 23 gate | 0.760 / 0.880 | 0.761 / 0.858 |
| 23 up | 0.771 / 0.852 | 0.761 / 0.816 |
| 23 down | 0.774 / 0.797 | 0.775 / 0.777 |

The two designs reconstruct equally badly at init (about 0.75 relative error either way; the sign structure, not the rank, is the limit), so there is no reconstruction reason to prefer the shared design. The per-expert design wins on the points that matter for a MoE: experts keep independent factors (the shared design forces every expert onto one sign basis and the trained model could not specialise them), the op needs only per-expert pointers (no change to the kernels' math), and the training gradient of an expert is only touched by the tokens routed to it. The shared design would store the same bytes. Per-expert factors are what is implemented; the shared variant was only measured.

**Routing in training.** The router (`block_sparse_moe.router.layer`, `ffn_gate_inp` in the GGUF) is frozen and stays dense. Reasons: it is `1024 x 32` (about 0.1 % of the weights, so quantising it saves nothing); its output decides which experts run, so a trained router would change the routing the experts were adapted to while the factors are still far from the teacher (a moving target for a straight-through estimator); with the router frozen the student routes like the teacher at the first step, and the distillation loss alone drives every expert. The load-balancing auxiliary loss is off (`output_router_logits=False`): it only regularises the router, which does not train, and the teacher is already balanced. Not tried (open): a router that trains at a lower learning rate once the experts have converged.

**Training equations.** Unchanged from `qat.md`: forward `((((x g) sign(V)) l) sign(U)^T) h` per path, SmoothSign with k = 100, `L = KL + 10 MSE(hidden states)` against the dense teacher, Adam, cosine with 2 % warm-up. The mup multipliers live in the HF forward and are untouched, so the loss sees them. Tokens arrive grouped by expert (as HF's `GraniteMoeParallelExperts`), an expert no token reached has exactly zero gradient (tested).

**Q and K row permutation (a bug found by this work).** `convert_hf_to_gguf.py` permutes the rows of `attn_q` and `attn_k` for Granite (Llama RoPE layout). The first training run read those rows as if they were HF's and trained a model that ran correctly in PyTorch but, once exported in the same row order, produced different logits in llama (perplexity 126.7 in llama against 64.8 in PyTorch for the same factors; CPU and CUDA and the dense reconstruction of the factors all agreed with each other, which located the fault in the weights and not in the op). The trainer now un-permutes q and k when reading the GGUF (`qat_moe.llama_unpermute`), trains in HF order and permutes the rows of `U` and `h` back on export (exact, since row permutation commutes with the factorisation). `littlebitify_moe` also checks every attention and expert tensor of the GGUF against the HF checkpoint and refuses a mismatch, so a GGUF with a different layout is rejected instead of silently trained. The unpermuted case does not occur for Qwen3 (its converter does not permute), which is why the 2D path never saw it.

## Verification

| layer of the stack | test | what it shows |
|---|---|---|
| op | `tests/test-littlebit-id.cpp`, CPU and `LB_TEST_BACKEND=CUDA0` | op equals an F64 per-expert reconstruction (relative 1e-4; measured 1e-6), padding bits ignored, `supports_op` rejects wrong types and expert counts |
| op, backends | `test-backend-ops -o LITTLEBIT_MUL_MAT_ID -b CUDA0` | 16 of 16: CPU vs CUDA, strided id view, residual, 16 800 pairs (several launch chunks) |
| loader + graph | `tests/test-littlebit-moe.cpp` (tiny granitemoe, 6 experts, top 2, non-trivial mup) | logits equal the dense reconstruction of the same factors: 3e-7 on CPU against a tolerance of 2e-5, 8.5e-4 on CUDA against a dense-model noise floor of 8.9e-4 |
| converter | `make_moe_fixture.py` + the same test | the Python-written GGUF loads and matches (2e-7) |
| trainer | `scripts/littlebit/test_qat_moe.py` | student forward equals the reconstruction of its factors, per-expert gradients, router frozen, Q/K layout, export bits |
| parallel | `scripts/littlebit/test_qat_moe_dist.py` | see "Parallel training" |

Mutation checks (each change made the listed tests fail, then reverted): expert index ignored in phase 1 or phase 2, activation slot not broadcast, padding bits counted, residual path zeroed (C++); every expert reads expert 0's V, scales or bits, gate and up swapped, h reversed on write, rank from the stacked shape, no SmoothSign surrogate, no q/k un-permutation, no re-permutation of U or h on export (Python); uneven-batch loss weighting dropped and a rank rebuilding the stacks with a reversed `h` (distributed).

## Parallel training

`qat.py train` under `torchrun` handles the MoE unchanged (`--parallel ddp|fsdp`, gloo or nccl). CPU gloo tests, tiny random GraniteMoe, fp32, global batch 4, 6 steps, tolerance 1e-4 of the tensor maximum (`test_qat_moe_dist.py`): world 2 equals the plain run (factors 4.7e-7, Adam moments 2.5e-6), world 3 with the uneven 1 + 1 + 2 split equals it (9.4e-6 and 9.2e-6), resume from world 2 into worlds 1 and 3 equals the uninterrupted run, FSDP equals DDP (3.1e-7 and 5.2e-6), FSDP at world 3 resumed from a DDP checkpoint equals it, and export after a distributed run writes the expert stacks. What is specific to the MoE: the per-rank batches reach different experts, so some experts have a zero gradient on some ranks; the averaged gradient must still be the global one, which the equality with the plain run checks. Dropping the uneven-batch weighting makes world 3 fail (4.7e-2), as for the dense model.

## Results (granite-3.1-1b-a400m-base, 1.0 bpw, primary + residual)

Hardware: RTX PRO 6000 Blackwell. Data: wikitext-2 raw. QAT: 1000 steps of 8 x 512 tokens (4.1 M tokens, 0.003 % of the 1 B tokens of the paper's recipe), lr 2e-4, 2 % warm-up, cosine, clip 1.0, bf16 autocast, F32 latents and scales, KL + 10 x hidden-state MSE against the dense F16 teacher, DDP world 1, 1838 s (about 2200 tokens per second). Training text: the first 24 MB of wikitext-103 train.

### Sizes

| file | bytes | note |
|---|---|---|
| dense F16 GGUF (`convert_hf_to_gguf.py`) | 2 672 659 232 (2.49 GiB) | 1.33 B parameters |
| LittleBit 1.0 bpw GGUF | 272 611 264 (260 MiB) | 9.8 x smaller; the F16 token embedding (96 MiB, tied head) and the norms and routers stay dense, so the factored part is about 160 MiB |

### Perplexity (wikitext-2 test, context 512, first 40 chunks, second half of every window scored, llama CUDA)

| model | PPL |
|---|---|
| dense F16 teacher | 7.129 (HF PyTorch bf16: 7.126 to 7.133) |
| LittleBit, Dual-SVID init, no training | 4.2e15 |
| LittleBit after QAT, run 1 (see below, export with the Q/K row bug) | 126.7 |
| LittleBit after QAT, run 2 (fixed) | 62.76 (+/- 1.89); PyTorch student on the same factors 62.87 |

Other protocols: the trainer's own validation (wikitext-2 validation, 16 sequences of 512, every token scored) 79.2 for run 2 (run 1: 81.4). Checks made on the run-1 files, before the layout fix: the F16-rounded scales (what the file holds) give 64.75 against 64.81 with F32 scales in PyTorch; the GGUF's dense reconstruction of the same factors (`granite_moe.py convert --dense-out`) runs through llama at 126.7452 against 126.7067 for the factored file (a 0.03 % difference, cause not investigated); and CPU and CUDA give the same PPL (163.5585 on both for 8 chunks of the reconstruction, against 7.97 for the dense model on those chunks). The CPU PPL of the run-2 file was not measured. The held-out figure of 3.55 quoted in `granite-moe.md` is a different text slice; on the slice used here the dense model is 7.13, and every ratio in this report is against 7.13.

Why run 2 exists: `convert_hf_to_gguf.py` writes the rows of `attn_q` and `attn_k` in the Llama RoPE layout (permuted). Run 1 read those GGUF tensors as if they were the HF weights, so the student started from scrambled q and k heads, trained anyway (its PyTorch test perplexity was 64.8), and its export (rows in the order the trainer used) did not match what llama's RoPE expects (126.7). Everything under the model (op, loader, converter, dense reconstruction equality) was correct, which is what localised it: the logits of the LittleBit file equal its own dense reconstruction in llama, but not the PyTorch student. Run 2 un-permutes on read, permutes back on export and checks every tensor against the HF checkpoint; llama and PyTorch agree (62.76 against 62.87, the rest is bf16 versus F32 accumulate and F16 scales).

### Decode and prefill speed (llama-bench, F16 attention, `-fa 0`)

| | dense F16 | LittleBit 1.0 bpw |
|---|---|---|
| CUDA pp512 (tokens/s) | 11 963 | 4 547 |
| CUDA tg128 (tokens/s) | 67.3 | 52.3 |
| CPU, 8 threads, pp16 / tg16 | 1.82 / 0.31 | 0.60 / 0.16 |

Caveat on all four speed rows: another agent's Qwen QAT job was holding 89 GB of the GPU at 100 % utilisation and 8 CPU cores were busy during the runs, so absolute values are far below what the box does alone (the dense CUDA decode is launch-bound at 67 tokens per second for a 0.4 B-active model). The ratios are indicative only. They say: no speed-up at this size. The decode step of a model this small is probably bound by launches (the LittleBit path launches 3 kernels per factor path, 2 paths, 3 expert stacks, and attention linears), not by bytes, as `format.md` measured for small matrices (not re-measured here); the memory saving (9.8 x) is the point at this scale. Prefill was 2.6 x slower because the expert op had no grouped mat-mat path; it has one now (see "Grouped prefill" below). The CPU reference kernel is scalar (no SIMD popcount or bit tricks) and is correct, not fast.

### Grouped prefill (CUDA, 2026-12-04)

The expert op sorts the (token, slot) pairs by expert and runs two grouped WMMA GEMMs (`format.md`, "Expert stacks") at or above 1536 pairs; below it the mat-vec kernels still run, so decode is unchanged. Measured on an RTX PRO 6000 under shared GPU load (so absolute numbers are low; the A/B rows ran back to back in one process each, the ratios are the finding), `llama-bench -ngl 99 -fa 0 -ub 512`, 260 MiB 1.0 bpw file made by `granite_moe.py convert` from the dense F16 GGUF (untrained SVD init; speed does not depend on the weights):

| tokens/s | mat-vec only (`GGML_CUDA_LITTLEBIT_ID=mv`) | grouped (auto) | dense F16 |
|---|---|---|---|
| pp128 | 3006 | 3017 (mat-vec path, below threshold) | 5765 |
| pp512 | 4726 | 8033 (1.70 x) | 13323 |
| pp2048 | 4647 | 7725 (1.66 x) | 13800 |
| tg128 | 59.5 | 57.6 (same code path, difference is noise) | 76.6 |

Prefill went from 2.8 x slower than dense to 1.7 x slower; decode is not changed. Sweep used for the threshold (pp, mat-vec vs grouped forced): 64 tokens 1981 / 1746, 128 tokens 3079 / 2730, 256 tokens 3958 / 4827, 512 tokens 4721 / 8016, so the crossover is between 128 and 256 tokens. A first version that ran one cuBLAS GEMM per expert from host-side counts (a stream sync and about 70 launches per op) was 3.3 x slower than the mat-vec path (1448 against 4846 tokens/s) and was replaced. What still costs: every call unpacks all experts' signs to F16 (15 MB of writes per op), the WMMA kernel reads fragments straight from global memory with no shared-memory tiling, and the attention linears use the plain op's cuBLAS path, which unpacks too.

### What quality gap remains and why

PPL 62.8 against 7.1 (8.8 x). It is a large gap and this is a proof of concept, not a usable model. Reasons, in order of how much I believe them:

1. Training budget: 4.1 M tokens against 1 B in the paper. The curve was still falling when the cosine schedule ended (val PPL 363 at step 100, 150 at 500, 88 at 800, 79 at 1000), and the first 100 steps take it from 3e15 to 364.
2. The init is poor: mean relative error of the Dual-SVID reconstruction is 0.75 for the experts and 0.7 to 0.79 for the attention linears (`conv_init.log`), so QAT has to repair almost everything. Experts of 512 x 1024 at 1 bit per weight carry a visible scale-vector overhead (0.10 bpw of the 1.0 goes to F16 scales, and the residual path doubles the sign bits per rank), which leaves rank 153.
3. Every layer is factored at the same 1.0 bpw including the first and last layers and the attention, with no mixed precision; the dense embedding and tied head (a third of the file) are what keep the file at 260 MiB.
4. The router is frozen and the experts are small: top-8 of 32 with FFN width 512, so each token's output is a sum of 8 coarse 1-bit experts; error does not average out as in a dense layer.

Not measured here (open): a longer run (the loss was still falling), a router fine-tuned at a low rate, mixed bits for attention and the last layers, LittleBit-2 ITQ init.

### What blocks scaling this to a bigger MoE (memory model)

Training memory per original weight at 1.0 bpw with the residual path: the trainable F32 latents `U, V` hold 0.9 parameters per weight (2 paths x r (d_out + d_in) with r = 153 for 524 288 weights: 470 016), so about 4 B (latent) + 4 B (gradient) + 8 B (Adam) = 16 B per factor parameter, 14.4 B per original weight, plus the bf16 teacher (2 B) and the frozen bf16 student shell (embeddings, norms, router). The measured checkpoint: `factors.pt` 4.6 GB, `train_state.pt` 9.3 GB for 1.16 B factor parameters. So a 30 B MoE needs about 30 B x 16.5 B = 500 GB for state alone, more than any one node here: FSDP across many GPUs (tested for correctness on CPU gloo, run on one GPU only) is mandatory, not optional, and the F32 latents are the cost (the 1-bit file is 1/16 of that). Other limits, measured: the per-expert Python loop in `LBExpertStack.forward` (one matmul chain per expert per layer, 32 x 72 stacks x 2 paths) is launch-bound, 2200 tokens per second on a model whose dense forward and backward would run an order of magnitude faster, and it does not scale to 128 or 256 experts without a grouped kernel (a batched `bmm` over padded per-expert token blocks, or a fused autograd function with the sign op); the SVD init takes 114 s for 1.3 B parameters with 8 threads (about 45 minutes for 30 B), and holds the dense GGUF in host memory; and inference has no Vulkan, Metal or tensor-parallel support for the expert op.


## CUDA prefill: packed-bit tile path (2026-12-04)

Granite LittleBit (random-factor file at the real shapes and ranks, 272.6 MB; kernel speed does not depend on the weight values), RTX PRO 6000, shared with another job at 100 % utilisation, so absolute numbers move 10 to 20 % between runs. Three interleaved repetitions, `llama-bench -fa 1`, tokens per second (old = `GGML_CUDA_LITTLEBIT_ID=group` + `GGML_CUDA_LITTLEBIT=gemm`, which is the behaviour of main at the time):

| test | dense F16 | before | after | after / before | after / dense |
|---|---|---|---|---|---|
| pp128 | 5377 to 6370 | 2558 to 2592 | 2835 to 3516 (mat-vec below 256 pairs, tile above; at pp128 tile alone 3860 to 4260) | 1.1 to 1.4x | 0.5 to 0.65 |
| pp512 | 12354 to 12733 | 7777 to 7920 | 10499 to 10561 | 1.35x | 0.83 |
| pp2048 | 14673 to 15512 | 7957 to 8074 | 10751 to 10805 | 1.34x | 0.71 |
| tg128 | 76 to 78 | unchanged (57.6 on main; the old column above forced cuBLAS at n = 1, ignore it) | 59 to 61 | 1.0x | 0.78 |

Dense parity is NOT reached: prefill is at 0.71 to 0.83 of dense. The expert GEMMs are now bound by the work of two small GEMMs per expert (rank 153 is padded to 192 columns, so about 20 % of phase 1's MMA work is padding) plus unpacking per block, and the plain attention linears are faster on cuBLAS than on the tile kernel (so they stay on it, see format.md). No GPU performance counters (ncu, nsys kernel traces) are permitted on this host, so the split was found by ablation: with the tile path for experts, the plain linears on cuBLAS give 10.5 k and on the tile kernel 9.0 k at pp512. Scratch the grouped path no longer allocates per call: 25 MB at pp512 and 54 MB at pp2048 per expert op (unpacked F16 signs + gathered `x * g`), against 1.3 and 5 MB of rank-wide activations now (measured at 1536 pairs: 18 MB before, 2 MB after, `test-littlebit-id`).

## R2: inference speed, baselines, bottlenecks and the optimizations (2026-12-06)

Hardware and protocol: RTX PRO 6000 Blackwell, no other compute process in any run (`nvidia-smi` sampled around every run by `scripts/littlebit/r2_bench.py`, 0 contended of 224 runs across R2a, R2b and the Qwen check), CUDA graphs off, `llama-bench -fa 1`, arms interleaved with a rotating order. Granite file: `granite_moe.py convert --bpw 1.0` of the dense F16 GGUF (untrained SVD init; speed does not depend on the weights), 260 MiB.

### R2a baseline (origin/main d66da69a89, 5 repetitions, spread at most 2 %)

| tokens/s (median) | dense F16 | LittleBit | ratio | `GGML_CUDA_LITTLEBIT_ID=group` | `=mv` |
|---|---|---|---|---|---|
| pp128 | 17464 | 10311 | 0.59 | 6364 | 7251 |
| pp512 | 33139 | 26128 | 0.79 | 18385 | 10878 |
| pp2048 | 33242 | 26233 | 0.79 | 18704 | 10881 |
| tg128 | 712 | 293 | 0.41 | 70.7 | 292.6 |

**Decode bottleneck: the number of dependent kernels, not host launch cost.** CUDA graphs on or off give the same 292 t/s. At n = 1 one LittleBit op costs 6.0 to 6.3 us (plain 1024 x 1024, expert stack top-8) against 2.2 to 2.9 us for the dense F16 op, in three small dependent kernels (phase-1 partials, reduce, phase 2), and the residual path doubles the op count (second op plus an add): 24 layers x (3 expert stacks + 4 attention linears) x 2 paths = 336 ops per token, which accounts for the 2 ms per-token gap to dense.

**Prefill bottleneck: the pair sort of the expert op, not the padded rank.** The expert op at 4096 pairs (pp512) costs 0.084 ms; skipping each part in a scratch build gives the pair sort (`mm_ids_helper`, one warp per expert, a serial scan of all pairs) 0.034 ms (41 %), phase 1 0.031 ms (37 %) and phase 2 0.017 ms (20 %). The op time is almost flat in rank (r = 128: 0.077 ms, r = 153 and r = 192: 0.084, r = 256: 0.095), so padding 153 to 192 columns is worth at most 3 to 7 % of the op, far below the 20 % of phase-1 MMA work the earlier note estimated: that work is not what the op waits on. Six expert ops per layer are 0.5 ms of the 0.82 ms LittleBit layer at pp512.

### R2b changes

* Prefill, pair sort: `lb_ids_sort` (one 256-thread block per expert, block-wide scan) replaces the shared helper for the tile path; same output order, so results are bit-identical. `GGML_CUDA_LITTLEBIT_SORT=ref` runs the shared helper (reference of the test).
* Prefill, padded rank: the tile kernel skips 16-wide fragments that start at or past the rank (phase-1 columns, phase-2 K groups). Exact: those fragments are masked or multiply exact zeros. Its own effect was not isolated (the ablation above bounds it at 3 to 7 % of the expert op).
* Decode, launches: the phase-1 slice sum and the `l` scale move into the phase-2 prologue (same fixed order, bit-identical to `lb_p1_reduce`), two launches per op instead of three, when the sum is at most 8192 loads per block. `GGML_CUDA_LITTLEBIT_FUSE=0` runs the three-kernel path.
* Decode, slice count: phase 1 split small V matrices over up to 128 slices; the cap is one slice per 4 KB of V, at least 16 (n = 1, 1024 x 1024 r 238: 16 slices 0.0044 ms against 0.0061 ms with 128; expert op 0.0065 against 0.0082 ms). A different slice count changes the fixed-order float sum, so small-shape decode results differ from before in the last bits; the op tests' tolerances cover it (all pass unchanged). Large V (4096 x 4096 r 819) is unchanged bit for bit.

### R2b result (Granite, 7 paired interleaved repetitions, spread at most 0.3 %, uncontended)

| test | base t/s | optimized t/s | paired median | optimized / dense |
|---|---|---|---|---|
| pp128 | 10310 | 10786 | +4.6 % | 0.62 |
| pp512 | 26113 | 30238 | +15.8 % | 0.91 |
| pp2048 | 26227 | 30376 | +15.8 % | 0.91 |
| tg128 | 292.7 | 330.6 | +12.9 % | 0.46 |

The gate (at least 10 % on the named bottleneck's benchmark, prefill and decode separately; no benchmark more than 5 % worse) is met. Qwen3-0.6B 1.0 bpw student, 5 repetitions: pp +0.1 / +0.0 / -0.0 %, tg128 +7.7 %. Decode is still 0.46 of dense: the remaining gap is the op count (336 dependent small ops per token); the next step would be a single kernel for both factor paths, which needs a graph-level change. Not measured: CUDA graphs on, a trained Granite file, other GPUs.
