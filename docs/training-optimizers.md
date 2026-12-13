# Optimizers and low-precision trainable parameters (native trainer)

The native trainer (`llama-finetune`, the tensor-parallel / data-parallel jobs, the training server) steps the trainable
parameters with `ggml_opt`. This page covers what was added next to AdamW and SGD:

* `--optimizer adamw | sgd | sgdm | lion | adafactor | adamw8bit | adamw4bit` (job spec / server field `optimizer`) and `--cautious` (sign-alignment update masking, 0 extra state bytes)
* trainable parameters stored in **BF16 or F16** (LoRA A/B with `--adapter-dtype`, full weights with `train_low_precision`),
  written back with **stochastic rounding** (default) or kept exact by an **FP32 master copy** (`--master-weights fp32`)
* the optimizer-state memory of every combination, reported by `ggml_opt_state_bytes` and logged by `llama-finetune`

All of it is one new op, `GGML_OP_OPT_STEP_EX` (`ggml_opt_step_ex`), in the style of `GGML_OP_OPT_STEP_ADAMW`: CPU reference
(`ggml/src/ggml-cpu/opt-step-ex.cpp`), CUDA kernels (`ggml/src/ggml-cuda/opt-step-ex.cu`), shared rounding / RNG header
(`ggml/src/ggml-opt-step.h`, compiled into both, so they round to the same bits). F32 AdamW / SGD keep the old ops and are
unchanged. **Vulkan / Metal / other backends do not implement the op** (`supports_op` is false). `ggml_opt` then refuses to start
with a clear message when the parameter lives on such a backend (a silent fallback would step a copy and the parameter would never move).
The F32-only fused LoRA kernels (`MUL_MAT_LORA`) are bypassed for a BF16 / F16 adapter: the graph uses the decomposed mul_mats.

## Flags

```
llama-finetune ... --optimizer adamw4bit --cautious --adapter-dtype bf16 [--master-weights fp32] [--sr-seed N] [--q8-block 128]
```

| flag | meaning |
|---|---|
| `--optimizer NAME` | `adamw` (default), `sgd`, `sgdm` (momentum 0.9), `lion` (betas 0.9 / 0.99), `adafactor`, `adamw8bit`, `adamw4bit` |
| `--cautious` | enable cautious sign-alignment update masking (`mask = I(u * g > 0)`, rescaled by `1 / max(mean(mask), 1e-8)`, 0 extra state bytes) |
| `--adapter-dtype f32\|bf16\|f16` | dtype of the LoRA A / B tensors of a new adapter |
| `--master-weights none\|fp32` | BF16 / F16 parameters: `none` = stochastic rounding, `fp32` = F32 master copy (+4 B/param) |
| `--sr-seed N` | seed of the rounding RNG, identical on every rank |
| `--q8-block N` | 8-bit / 4-bit AdamW block (power of two 32..1024, default 256 for 8-bit, 128 for 4-bit) |

TP / DP: the same fields travel in the job blob (`tp_train_job::optimizer / cautious / master_weights / sr_seed / adapter_dtype / q8_block`).
Training server job hyperparameters: `optimizer`, `cautious`, `master_weights`, `adapter_dtype`, `sr_seed`.
Library: `llama_opt_params::{master_weights, sr_seed, q8_block, train_low_precision, cautious}` and `llama_adapter_lora_set_train_dtype`;
`ggml_opt_params::{master_weights, sr_seed, q8_block, cautious}`.

## The rules

All rules use decoupled weight decay (`x <- x (1 - lr wd)` first) and skip / zero non-finite gradients.

| rule | state per parameter (n elements, matrix [..., R, C] = ggml ne [C, R, ...]) | update |
|---|---|---|
| adamw | `m`, `v` F32 flat: **8 n** B | Adam with bias correction |
| sgdm | `buf` F32: **4 n** B | `buf = mu buf + g; x -= lr buf` |
| lion | `m` F32: **4 n** B | `x -= lr sign(b1 m + (1-b1) g); m = b2 m + (1-b2) g` |
| adafactor | `row` [L R], `col` [L C], `scratch` [L (R+2)] F32: **4 L (2R + C + 2)** B (about 0) | factored second moment over the LAST TWO dims, one set of statistics per leading index (3-D expert tensors: each expert is its own matrix, update clipping RMS<=d per matrix), `beta2_t = 1 - t^-c` (c = `adafactor.decay`, default 0.8), no momentum, no bias correction. A 1-D tensor is a matrix with R = 1 (an unfactored second moment). |
| adamw8bit | `m_q` i8, `v_q` u8 (n padded to blocks), `m_s`, `v_s` F32 per block: **~2 n + 8 n / block** B | AdamW with block-wise 8-bit moments, `value = sign * absmax * (q / levels)^2`, stochastic rounding of the codes |
| adamw4bit | `m_q4`, `v_q4` packed 4-bit (n/2 bytes each), `m_s`, `v_s` F32 per block: **~n + 8 n / block** B (~1.06 B/param @ block 128, -86.7% vs AdamW) | ZIP-SR 4-bit AdamW (arXiv 2610.12444): 4-bit NF4 first moment + zero-inclusive 4-bit quadratic second moment with stochastic rounding in preconditioner space `phi(v) = 1 / (sqrt(v / bc2) + eps)` |
| meqmuon | `momentum` F32: **4 n** B | matrix rule (CPU and CUDA only): `B = mu B + G`; 5 Newton-Schulz steps (3.4445, -4.7750, 2.0315) on the thin side, Frobenius-normalised (eps 1e-7); row or column RMS equilibration, chosen by the coefficient of variation of the nonzero entries (rows if CV(r) >= CV(c)); `W = W (1 - lr wd) - lr rho U`. Defaults mu 0.95, rho 0.2. A zero matrix stays zero. arXiv 2609.35701 |
| normuon | `momentum` F32 n, `v` F32 L*R: **4 (n + L R)** B | matrix rule: `M = b1 M + (1-b1) G`; NS5; per-row second moment `v`; `Oh = O / (sqrt(v) + eps)`; step scale `rho lr sqrt(R C) / ||Oh||_F`. Defaults betas 0.95 / 0.95, rho 0.2. arXiv 2510.05491 |
| resqadam | `m_bf16` BF16 n, `u_sub` F32 L*R*r, `v_sub` F32 L*C*r, `mv_sub` F32 2*L*r*r: **2 n + 4 L ((R+C)r + 2r²)** B (~2.1 B/param, 71–74% less than AdamW) | matrix rule (CPU and CUDA): BF16 dense momentum `M_t`; top-`r` SVD bases `(U, V)` refreshed every `tau` steps with LDAdam statistical state transport; Adam in the `r × r` principal coordinates (`alpha_r = sqrt(R C) / r`); norm-matched `sign(M_perp)` residual update fused by momentum energy ratios `rho_par, rho_perp`. Defaults `r = 32`, `tau = 400`, betas 0.9 / 0.999. arXiv 2611.08924 |

All `GGML_OP_OPT_STEP_EX` rules also accept `cautious = true` (`--cautious`, arXiv 2411.16085): element-wise sign-alignment update masking `mask = I(u * g > 0)` rescaled by `1 / max(mean(mask), 1e-8)` with 0 extra state bytes.
| sgd | none (F32 parameter); on a BF16 / F16 parameter it runs as sgdm with momentum 0: 4 n | |

References: `scripts/littlebit/qat_opt.py` (the Python optimizer these were ported from, including the 3-D Adafactor fix of #85);
the tests check the op against an independent double-precision implementation of the same formulas.

With a master copy add **4 n** B per BF16 / F16 parameter (not for F32 parameters). `scratch` of Adafactor is a few floats per row
of workspace (the deterministic replacement of an atomic reduction); it is part of the state and of the number reported.

### Memory of a 1 B-parameter adapter / model (parameters + state, excluding gradients and activations)

| parameters | optimizer | parameter | state | total |
|---|---|---|---|---|
| F32 | adamw | 4 B | 8 B | 12 B / param |
| F32 | adamw8bit | 4 B | 2.03 B | 6.0 B |
| F32 | lion | 4 B | 4 B | 8 B |
| F32 | adafactor | 4 B | ~0 | ~4 B |
| BF16 + SR | adamw | 2 B | 8 B | 10 B |
| BF16 + SR | adamw8bit | 2 B | 2.03 B | 4.0 B |
| BF16 + SR | lion | 2 B | 4 B | 6 B |
| BF16 + SR | adafactor | 2 B | ~0 | ~2 B |
| BF16 + master | adamw | 2 B | 8 + 4 B | 14 B (more than F32: use F32 parameters instead) |
| BF16 + master | adafactor | 2 B | ~4 B | ~6 B |

A master copy only pays when the optimizer state is small (adafactor, lion, adamw8bit) AND the parameter must stay exact; with AdamW,
F32 parameters need less memory (12 B) than BF16 + master (14 B).
The gradient accumulator is F32 (4 B / param) whatever the parameter dtype and is not counted above.

## Stochastic rounding

A BF16 weight has 8 bits of mantissa: at 0.3 one ulp is 2e-3, so a learning-rate-sized update (1e-4 .. 1e-5) is far below half an ulp
and round-to-nearest returns the old weight every time (training silently stalls). Stochastic rounding rounds up with probability
`(x - lo) / (hi - lo)`, so `E[round(x)] = x` exactly: the expected trajectory is the F32 one, plus noise of at most one ulp per step.
Measured (tiny model, 300 steps, updates ~25x below one ulp, `tests/test-opt-optimizers.cpp`): displacement of the weights from
their start, F32 0.2985 / BF16 + SR 0.3140 (cosine 0.95 with the F32 displacement) / BF16 + round-to-nearest 0.0477 (Lion);
SGD momentum 0.160 / 0.174 / 0.019; AdamW 0.163 / 0.177 / 0.021 (the residual displacement of round-to-nearest is the weights near
zero, which have a finer ulp).

* BF16: add 16 random low bits to the F32 pattern and truncate (carry into the exponent is the correct round-up).
* F16: the two representable neighbours are found, the upper one is taken with probability `(x - lo) / (hi - lo)`.
* with `--master-weights fp32` the update is computed on and stored in the F32 master; the parameter is its round-to-nearest value
  (deterministic, unbiased by construction because the master keeps the residual). Export the master with `ggml_opt_param_master`
  when the exact value matters.

### The RNG: seed and step-offset scheme (reproducible across ranks)

Counter based, stateless (`ggml_opt_sr_rand` in `ggml-opt-step.h`):

```
r = mix64( mix64( (seed << 32 | salt) ^ (step * K1 + stream * K2) ) + idx * K1 ) >> 32
```

| input | value |
|---|---|
| `seed` | `--sr-seed` / `sr_seed`: the same on every rank (it is in the job spec) |
| `salt` | FNV-1a hash of the **parameter name**: independent of graph order, device and process |
| `step` | the optimizer step counter `ggml_opt_context::iter` (1-based, counts optimizer steps, not ubatches); stored with the state (`ggml_opt_get_iter` / `ggml_opt_set_iter`) so a resume continues the stream |
| `stream` | 0 rounding of the parameter, 1 / 2 rounding of the 8-bit first / second moment |
| `idx` | **global** flat element index (`elem_offset + i`); a ZeRO shard of a parameter passes its offset and draws the numbers the whole tensor would draw for those elements |

Data parallel ranks receive the same reduced gradient, so every rank evaluates the same function of the same inputs: bit-identical
parameters and state, with no communication. No atomics are used in any kernel (Adafactor and 8-bit AdamW reduce in a fixed order), so the
same inputs give the same bits on every thread count and every run (tested).

### Matrix rules (MeqMuon, NorMuon, ResQAdam) and per-parameter optimizers

A matrix rule needs a matrix: a 2-D tensor ne = [C, R] is one matrix, a 3-D tensor ne = [C, R, L] is L independent matrices (one per expert, one
slice per leading index; it equals a PyTorch `[L, R, C]` row-major tensor). Non-finite gradient entries count as 0. All threads of the CPU kernel (or the
cuBLAS calls plus fixed-order block reductions of the CUDA kernel, no atomics) work on one slice at a time, so the result does not depend on the thread count.
The CUDA path switches cuBLAS to full F32 for the GEMMs (the handle default is TF32) and restores it. Muon-plain and Nesterov are not ported. Vulkan is refused (no backward);
ZeRO with a matrix rule is refused (the matrix rules need each full `[R, C]` slice on one rank).

`ggml_opt_set_param_optimizer(opt, tensor, type)` overrides the optimizer of one parameter; the QAT layout puts the latents U, V on a matrix rule and the scale vectors h, g, l on AdamW.
Each override type has its own parameter vector; the state keys are `momentum` and `v`.

## State layout, checkpoints, ZeRO

The state is **per parameter and flat**: every state tensor is a plain 1-D tensor owned by one parameter, listed by
`ggml_opt_state_count` / `ggml_opt_state_get(index, &param, &key, &tensor)` as `"<param name>/<key>"`
(keys: `m v momentum buf row col scratch m_q m_s v_q v_s master`), with the step counter `ggml_opt_get_iter`. A checkpoint writes these tensors
and the counter; restoring (`ggml_opt_state_get` tensors + `ggml_opt_set_iter` + `ggml_opt_master_loaded`) continues bit-identically
(tested for every optimizer, with and without master copy).

Sharding (ZeRO, `--zero 1|2|3`, `docs/multi-gpu-training.md` section 2.1): AdamW, SGD momentum and Lion state is elementwise and splits like the parameter, on the flat
element range. 8-bit AdamW (block-wise absmax) is cut only on quantization-block boundaries, Adafactor (row / column statistics, per-matrix clipping) only between whole matrices
(leading slices of a 3-D tensor), so the statistics and scales of a shard are exactly those of the whole tensor. The rounding stream is given the global element index
(`elem_offset`), so a bf16 shard rounds like the whole tensor, bit for bit; the `master` copy shards with the state. The checkpoints of a sharded run (`--zero-state-save`) carry
these same state tensors as slices, full (any world size loads it) or sharded.

## Tests

| test | what it proves |
|---|---|
| `tests/test-opt-step-ex.cpp` | bf16 / f16 conversions equal ggml's (4M random + edge values); SR unbiased, RN loses the update, RNG pure; every rule vs an independent scalar reference on every backend; 3-D Adafactor == the 2-D rule per expert (scales 0.01 .. 100, an idle expert); SR mean equals the F32 update and master == F32 update for every rule x {bf16, f16}; determinism over runs, thread counts, shards; CUDA vs CPU |
| `tests/test-opt-step-ex.cpp` (matrix rules) | MeqMuon / NorMuon vs an independent double-precision reference; vs the Python implementation (`tests/data/littlebit-optstep.bin`, 8 cases, lr 7e-3, wd 0.01) at 1 and 100 steps; power mutants (rho x 1.05, wd off, lr x 1.02 all rejected); a zero-gradient expert stays put; NaN / Inf; per-expert bit-exactness; 1 vs 7 threads bit-exact; CUDA vs CPU |
| `tests/test-littlebit-qat.cpp` | `ggml_sign_ste`, native LittleBit training graph, distillation loss, 100-step toy trace vs Python (CPU: latents 7.6e-7, state 3.3e-5, losses 2.5e-7, 0 of 1344 signs differ; CUDA: one step 4e-4, loss curve 1.1e-6, 0 signs differ), three mutants rejected, bit-exact stop / resume |
| `tests/test-opt-optimizers.cpp` | tiny model with every optimizer x {F32, BF16 + SR, BF16 + master, F16 ...}: loss falls and tracks F32; state bytes equal the table above; tiny-update regime SR vs RN; two ranks bit-identical on 1 vs 4 threads; checkpoint round trip == uninterrupted run |
| `tests/test-zero.cpp` | every optimizer x {f32, bf16 + SR, bf16 + master} x 2, 3, 4 ranks x ZeRO stages 1, 2, 3 equals plain DP (SR draws bit-identical); shard-independent rounding at op level; full and sharded checkpoints, resharding and cross-stage resume; rank death; mutants (block-straddling cut, Adafactor stat split, wrong RNG index, skipped / stale gather, wrong shard offset); stage 3 memory |
| `tests/test-dp-train.cpp` with `DP_TEST_MATRIX=1` | real forked DP ranks (gradient all-reduce), every optimizer x {F32, BF16}: ranks bit-identical after every step, same trajectory as one process |

Mutation checks (each was applied, the named test failed, then reverted): SR using a constant instead of the random bits; SR with a biased
probability; Adafactor sharing expert 0's statistics; Adafactor clip over the whole tensor; Adafactor column mean over the wrong dimension;
step counter not restored; master re-seeded after a restore; seed not plumbed; position dependent salt.

## Tradeoffs in one paragraph

Lion and Adafactor are the memory options (4 B and ~0 B of state); 8-bit AdamW keeps Adam's behaviour at ~2 B. BF16 / F16 parameters
with stochastic rounding halve the parameter memory with no extra state; their noise is one ulp per step, which is why the
loss tracked F32 within a few percent in every test; use `--master-weights fp32` when the weights themselves must stay exact (long
runs, tiny learning rates, evaluating the adapter against an F32 baseline). Lion wants a 3-10x smaller learning rate than AdamW;
Adafactor ignores `beta1` / `beta2` (it has no momentum) and clips the per-matrix update RMS at 1.
