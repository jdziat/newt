# LittleBit QAT (quantization-aware training)

Clean-room from arXiv 2506.13771 (Sec. 3.1, 4.1 "Training Details", Appendix B.2, Appendix G, Table 12). The CC BY-NC reference code was not read. Code: `scripts/littlebit/qat.py`, tests: `scripts/littlebit/test_qat.py`.

## Why a PyTorch trainer and not the ggml finetune path

The in-tree trainer (`examples/training/finetune.cpp`, `llama_opt_*`) is a single-model token cross-entropy loop over `ggml_opt`. The LittleBit recipe needs (a) a teacher forward next to the student, (b) a KL loss on the logits plus an MSE on the hidden state of every layer, (c) a sign op with a tanh-derivative backward and a CUDA kernel for it, and (d) a backward for `GGML_OP_LITTLEBIT_MUL_MAT` (which today is inference only and works on packed bits, not on latent F32 factors). That is a new loss type, a new op backward on three backends and a teacher plumbing change in the opt context, none of which exists. A dedicated tool is smaller and its output goes through the existing converter and the existing C++ op, so the C++ side is still what validates the exported model. Trade-off: the trainer needs torch and the HF checkpoint, it does not run from a GGUF alone.

## What trains

Per factored linear (attention q/k/v/o, MLP gate/up/down), both paths (primary and residual): latent F32 `U` (d_out x r), `V` (d_in x r) and the scales `h`, `g`, `l` (kept F32 in training, rounded to F16 on export). Frozen: token embedding, tied output head, norms. The paper does not say whether norms and embeddings train.

Forward (Prop. 1): `Y = ((((X g) sign(V)) l) sign(U)^T) h`, summed over paths. `sign(0) = +1`, the packing convention.

SmoothSign (Appendix B.2): forward `sign(x)`, backward the derivative of `tanh(kx)`, `k * (1 - tanh(kx)^2)`, `k = 100`. The paper's text says the backward gradient is "tanh(kx)"; its Fig. 8b plots `100 (1 - tanh^2(100x))`, which is the derivative, and that is what is implemented.

Init: Dual-SVID exactly as `convert_gguf.py` (same code, `littlebit.factorize(..., latent=True)` also returns the SVD factors U', V' that become the latent factors). Step 0 therefore equals the init-only model.

## Loss and schedule

`L = KL(teacher || student) + 10 * MSE(hidden states)` (Eq. 11, lambda = 10), the MSE over the output of every decoder layer. Adam (0.9, 0.999), cosine decay with 2 % linear warm-up, sequence length 2048.

## Not specified by the paper (our choices)

- KL direction (teacher || student), temperature 1.
- MSE normalisation: plain mean over elements and layers, no per-layer scaling. Qwen3 hidden states have a few very large outlier dimensions that dominate it (see the run report for the measured scale).
- Whether the MSE targets the decoder-layer outputs or something else, and whether the final-norm output is included. We use the outputs of the decoder layers (HF `hidden_states[1:]`, the last one after the final norm).
- Batch size, weight decay (none), gradient clipping (we clip at 1.0), bf16 autocast for the matmuls with F32 latents and scales.
- Learning rate: Table 12 gives 4e-5 to 2e-4 for 1B-token runs on 1.3B-32B models; no value for a 0.6B Qwen. Chosen by a short sweep, see the report.
- Training data: the paper uses C4 plus WikiText-2 (about 1B tokens, 5 epochs). We use WikiText-2 train plus WikiText-103 train (articles of the WikiText-2 test and validation sets removed).
- K/V rank 4x for GQA models (Appendix B.3) is not applied: the ranks are those of `convert_gguf.py` at 1.0 bpw so the QAT effect is isolated.

## Export

`qat.py export --ckpt factors.pt --dense-gguf model-f16.gguf --out model-lb-qat.gguf` calls `convert_gguf.convert(..., factors_for=...)`: signs are `sign(latent)`, scales are rounded to F16, everything else (metadata, embeddings, norms, tokenizer) is copied exactly as for the init-only conversion. The file loads in the unchanged C++ loader.

## Measured result (Qwen3-0.6B, 1.0 bpw, primary + residual)

Teacher: the dense F16 model. Data: WikiText-2 train plus WikiText-103 train (124.2 M tokens; the WikiText-2 test article that also sits in WikiText-103 train was removed), 8500 steps of 4 x 2048 tokens (about 70 M tokens, 0.56 epoch), Adam, lr 2e-4 with 2 % warm-up and cosine decay, clip 1.0, bf16 autocast, 8178 s on one RTX PRO 6000. Learning rate chosen from a 400-step sweep on the same init (4e-5: val ppl 655, 1e-4: 547, 2.5e-4: 457).

| wikitext-2 test, ctx 512 | F16 teacher | init only | after QAT |
|---|---|---|---|
| llama-perplexity, first 40 chunks | 19.61 | 3.5e7 | 33.40 |
| llama-perplexity, all chunks | 21.89 | n/a | 43.77 |
| PyTorch eval, first 40 chunks | 19.58 | n/a | 33.40 |

Curve: `qat-curve-qwen3-0.6b.csv` (train loss, KL, hidden MSE every 50 steps, held-out wikitext-2 validation perplexity every 500). The exported GGUF loads in the unchanged C++ loader and reproduces the in-training forward.

## Optimizers (memory)

Question: what replaces AdamW so that larger models train in less memory, with the deployed model still the packed-sign LittleBit GGUF? Only TRAINING memory changes: the exported file depends on the factor ranks (bpw), not on the optimizer, and `export` is untouched. Code: `scripts/littlebit/qat_opt.py` (`--optimizer`, `--weight-decay`, `--fused-update`), model: `scripts/littlebit/memory_model.py`, tests: `scripts/littlebit/test_qat_opt.py` (38), `scripts/littlebit/test_qat_ed_muon.py` (error diffusion and the Muon family, 38).

### Survey (what suits sign-STE latents)

Read this as a screen, not as evidence: only the abstracts of Adam-mini (2406.16793), APOLLO (2412.05270), ResQAdam (2611.08924) and Error Diffusion (2610.34566) were fetched, the rest is from recall and search snippets; the 2026 ids are known only from this session's search.

| method (arXiv) | state per param | verdict for U, V (sign-STE latents) |
|---|---|---|
| 8-bit Adam, block-wise (2110.02861) | 2 B + block scale | implemented (`adamw8bit`); same hyperparameters as AdamW |
| Lion (2302.06675) | 4 B (one momentum) | implemented (`lion`); sign update suits sign latents; lr 3 to 10x lower than Adam |
| Adafactor (1804.04235) | row + column vectors | implemented (`adafactor`); no momentum, needs update clipping |
| LOMO / AdaLomo (2306.09782, 2310.10195) | none / factored | idea implemented as `--fused-update` (update in backward, gradient freed); AdaLomo is this plus Adafactor statistics |
| Adam-mini (2406.16793) | about 4 B | plausible, blocks for a rank-r factorisation undefined; not implemented |
| GaLore, APOLLO (2403.03507, 2412.05270) | low-rank projected | skipped: U and V are already rank r; a low-rank gradient subspace fights a sign STE (ResQAdam 2611.08924 reports GaLore degrading in QAT); APOLLO untested under STE |
| Muon (2502.16982), NorMuon (2510.05491), MeqMuon (2609.35701) | 4 B (+ one scalar per row for NorMuon) | implemented (`muon`, `normuon`, `meqmuon`): the update acts on the latent U, V, and the latent is real valued, so a sign flip is still decided by its magnitude; see "Error diffusion and the Muon family" |
| Sophia (2305.14342), Shampoo/SOAP | 8 B or more | skipped: no saving |
| SGD momentum, signSGD (1802.04434) | 4 B | skipped: Liu et al. (ICML 2021) find Adam better than SGD for binary networks |
| Bop (1906.02107) | 4 B, no latent | the principled latent-free rule, validated on CIFAR/ImageNet CNNs only; LittleBit's SmoothSign STE is not a drop-in |
| Error Diffusion (2610.34566), ResQAdam (2611.08924) | about 1 B / 71 to 74 % less | ED implemented (`ed`), see "Error diffusion and the Muon family"; ResQAdam not implemented |
| bf16 latents with stochastic rounding (2010.06192, 2502.20566) | halves latents and grads | not implemented: needs the sign latents to survive 8-bit mantissa updates; a follow-up |

Scale vectors h, g, l are a few thousand elements per layer (0.03 % of the trainable count); every recipe keeps them in full-precision AdamW, so do we (separate group, no weight decay).

### What the optimizers are here

`adamw` is `torch.optim.Adam` as always (default). The others live in `LBOpt`: `adamw8bit` stores both Adam moments as int8/uint8 block-wise codes (block 256, square-root companding, stochastic rounding seeded from (seed, parameter, step), so a resume and every rank agree; the second moment is floored so that a block with one outlier does not divide by eps); `lion` keeps one F32 momentum; `adafactor` keeps a row and a column vector (no momentum, decay `1 - t^-0.8`, update clipping at RMS 1). On a 3-D tensor (the stacked per-expert factors of a Granite MoE, `[n_expert, rows, cols]`) Adafactor factors over the last two dims and keeps the statistics and the clipping per expert (state `[E, rows]` and `[E, cols]`, 4 B x E x (rows + cols) per tensor); each expert updates exactly as the 2-D rule would on it alone. The per-expert scale vectors h, g, l (`[E, d]`) stay on adamw. A 1-D tensor keeps an unfactored second moment. `--fused-update` registers a post-accumulate hook per parameter: the update runs during backward and the gradient is freed, so peak gradient memory is one tensor instead of 4 B per parameter. It runs in one process only and cannot clip (the global norm is not known at the first update): `--clip` is ignored with a warning.

Compatibility: all four save and load by parameter name in `train_state.pt` (`optimizer` field) and resume at any world size under DDP (tested: lion, adafactor and adamw8bit equal the uninterrupted run, DDP world 2 equals plain). Resuming with a different `--optimizer` is refused. FSDP is adamw only (the factored and 8-bit states depend on the whole-parameter layout, FSDP holds flat shards): the other rules are refused with `--parallel fsdp`.

### Memory model

Terms (bytes): latents 4 per trainable parameter; gradients 4 per parameter (one tensor with `--fused-update`); optimizer state (exact, a unit test compares it with a real optimizer); frozen bf16 embedding, head and norms; bf16 teacher (0 on the GPU with `--teacher-offload`); sign(U), sign(V) copies kept for backward; activations. Trainable parameters at 1.0 bpw, primary + residual: 0.6B 419 M (222 M at 0.55), 8B 6.85 B (3.73 B), 70B-class 68.0 B (37.2 B). The factors hold 0.7 times the parameters of the dense linears, so latents, gradients and Adam state are about 16 B per factor parameter against 1 bit per weight in the packed model; that is the bottleneck.

Calibration. The optimizer-dependent terms are exact; activations are the weak part. Measured on Qwen3-0.6B, no gradient checkpointing, peak `torch.cuda.max_memory_allocated` in MiB, measured / model:

| rule | batch 1 x 256 | batch 4 x 2048 |
|---|---|---|
| adamw | 11194 / 12518 | 83131 / 83869 |
| adamw8bit | 8778 / 10141 | 80733 / 81492 |
| lion | 9572 / 10925 | 81527 / 82276 |
| adafactor | 7960 / 9338 | 79905 / 80689 |
| adafactor + fused | 6262 / n/a | 78143 / n/a |

The activation coefficient was fitted on the batch 4 x 2048 adamw point (that row is a fit, not a check). The batch 1 x 256 column is a check and over-predicts by about 1.3 GiB (12 %). Differences between optimizers are predicted to within about 100 MiB at both sizes. The gradient-checkpointed tables below were NOT measured (the runs did not use `--grad-ckpt`): their activation part is an estimate.

Training memory in GB, batch 4 x 2048, `--grad-ckpt`, bf16 teacher on the GPU, 1.0 bpw (0.55 bpw and the full 70B-class table: `python3 scripts/littlebit/memory_model.py`):

| optimizer | 0.6B | 8B | 70B-class |
|---|---|---|---|
| adamw | 44.0 | 168.3 | 1281.6 |
| adamw8bit | 41.5 | 127.4 | 875.7 |
| lion | 42.3 | 140.9 | 1009.6 |
| adafactor | 40.6 | 113.5 | 737.8 |
| adafactor + fused | 38.9 | 86.2 | 466.0 |

What dominates: at 0.6B the activations and the logits path (151936-token vocabulary, student and teacher log-softmax in F32) are about 80 % of the total, so the optimizer is a 2 to 10 % effect. From 8B on, latents, gradients and Adam state dominate; the optimizer then moves the total by 25 to 50 %. Gradients (4 B) and latents (4 B) are NOT reduced by any state-compressing optimizer; only `--fused-update` removes the gradients, and only bf16 latents (not implemented) would halve the latents.

Largest Qwen3-8B-shaped model that fits 96 GiB for training (batch 4 x 2048, grad-ckpt, 1.0 bpw; dense parameter count, model estimate, treat as plus or minus 15 %):

| optimizer | teacher on GPU | teacher offloaded |
|---|---|---|
| adamw | 4.3 B | 5.0 B |
| adamw8bit | 6.1 B | 7.3 B |
| lion | 5.4 B | 6.3 B |
| adafactor | 7.1 B | 8.9 B |
| adamw8bit + fused | 8.5 B | 11.1 B |
| adafactor + fused | 10.7 B | 16.0 B |

So on one 96 GB GPU an 8B model does not fit with any non-fused rule, and only fits fused with the teacher offloaded; a 70B-class model needs several GPUs under any rule (466 GB at best here; DDP cannot shard the latents and FSDP supports adamw only, which is the open work).

### Measured quality (Qwen3-0.6B, one RTX PRO 6000, 2026-12-04)

Recipe as above, but 1500 steps of 4 x 2048 tokens (6.1 M tokens per arm, 8 % of the 70 M tokens of the 8500-step run) with the cosine schedule shortened to 1500 steps for every arm, same Dual-SVID init, clip 1.0, bf16 autocast, no gradient checkpointing. Validation: perplexity on the first 32 sequences of 2048 tokens of the wikitext-2 validation split (not comparable to the ctx 512 test numbers above). Data: wikitext-2 train plus a wikitext-103 shard (18.5 M tokens), held-out articles removed. Learning rates from 300-step sweeps, seed 0.

300-step sweep, val ppl: adamw 1e-4 **580**, 2e-4 587, 4e-4 617; adamw8bit 1e-4 692, 2e-4 **562**, 4e-4 640; lion 5e-5 **595**, 1.5e-4 685, 4e-4 2157 (diverged); adafactor 1e-4 **643**, 3e-4 699, 1e-3 1675 (diverged). For lion and adafactor the best value sits at the edge of the grid (lower was not tried).

| optimizer (lr) | val ppl seed 0 | seed 1 | opt state | peak GPU 4 x 2048 | peak GPU 1 x 256 | s/step |
|---|---|---|---|---|---|---|
| adamw (1e-4) | 178.7 | 173.4 | 3196 MiB | 83131 MiB | 11194 MiB | 0.96 |
| adamw8bit (2e-4) | 209.6 | 197.2 | 819 MiB | 80733 MiB | 8778 MiB | 1.14 |
| lion (5e-5) | 176.5 | not run | 1604 MiB | 81527 MiB | 9572 MiB | 0.98 |
| adafactor (1e-4) | 229.7 | not run | 16 MiB | 79905 MiB | 7960 MiB | 1.02 |
| adafactor + fused (1e-4, no clip) | 382.5 | not run | 16 MiB | 78143 MiB | 6262 MiB | 1.05 |

Noise: two seeds (they change the data order only, not the init) differ by 5.3 ppl (3 %) for adamw and 12.4 (6 %) for adamw8bit, so gaps under about 10 % are not resolved. Lion equals adamw within that; adamw8bit is 14 to 17 % worse on both seeds; adafactor about 30 % worse; fused adafactor is much worse because it cannot clip (the unfused adafactor run saw gradient norms up to 1.6e5). No NaN in any run. Lion at 4e-4 and adafactor at 1e-3 diverge; the lion 1500-step run has one loss spike at the very end (step 1500 loss 212 against 122 at step 1475, gradient norm 1.45e5) that the final perplexity did not show.

What this does and does not predict. It is 6 M tokens on a 0.6B model whose memory is activation-dominated: the end-to-end peak saving is 2.4 GB (3 %) for 8-bit, 1.6 GB for lion and 3.2 GB for adafactor, and the measured state sizes match the model exactly. At 7B+ the states are the larger term, so the same quality ratios would buy 25 to 50 % of the memory; but the models are far from converged (ppl about 180 against 43.8 after 70 M tokens) and gaps can shrink or grow with longer training. A 7B sign model was not trained here, and nothing tests Lion or 8-bit under FSDP.

### Recommendation

1. The default stays `adamw` (best quality, the only rule with FSDP support).
2. For headroom at no measured quality cost: `--optimizer lion --lr 5e-5` (half the state; 176.5 against 178.7 and 173.4; one seed for lion). Risks: lr sensitivity (diverges at 8x) and the late spike.
3. For the largest state cut that still trained: `adamw8bit` (3.9x smaller state, 14 to 17 % worse perplexity at 1500 steps, AdamW hyperparameters). `adafactor` has the smallest state but the worst quality here. `--fused-update` is a memory tool for single-GPU 7B+ runs and needs a replacement for clipping before it is used for quality.
4. An optimizer alone does not make 8B fit 96 GB: gradients and F32 latents (8 of about 16 B per parameter) remain. The next levers are bf16 latents with stochastic rounding, clipping under fused update, and FSDP support for lion.

### Error diffusion and the Muon family (`--optimizer ed|muon|normuon|meqmuon`)

Papers read in full (arXiv abstracts and method sections fetched 2026-12-05; no authors' code was run):

| paper | id (confirmed to exist) | claims | not covered by the paper |
|---|---|---|---|
| Error Diffusion Replaces Latent Weights (Bonin, 2026-10-25) | 2610.34566 | sign bit + b-bit stochastic-rounding error buffer per weight, no latent weight, no moments; needs a buffer level at the flip threshold; losses close to latent-weight baselines on a binary MLP, char transformers, enwik8 and wikitext-103 (up to about 70 M parameters); a binary model trains on a CPU within 275 MB | LLM-scale pretrained models, learned low-rank scales, distillation losses, QAT of a sign-STE forward |
| MeqMuon (Shi, Wang, Li, 2026-09-28) | 2609.35701 | Muon with row and column RMS equilibration, no AdamW second moment; better convergence than AdamW/Muon in LLM pretraining | QAT, factored or sign-quantised weights |
| Monarch-Muon (Miasnikov et al., 2026-10-12) | 2610.17429 | blockwise Muon over Monarch factors; 6.89 B model: optimizer state 14.6 to 6.77 GB, step 1288 to 304 ms | dense or rank-r weights (the paper orthogonalises only Monarch blocks) |
| NorMuon (Li et al.) | 2510.05491 | per-row second moment of the orthogonalised update, rescaled to Adam's RMS; state m(n+1) | QAT |
| Dion / Dion3 (microsoft/dion README, no paper read) | n/a | low-rank orthonormalisation with error feedback for FSDP/TP-sharded matrices | matrices already of rank r |

Implemented: `muon`, `normuon`, `meqmuon` on U, V (2-D, and per expert for 3-D stacks); `ed` on the sign factors. Not implemented: Monarch-Muon (needs Monarch structure), Dion/Dion3 (their gain is compressing a large matrix before orthonormalising; the thin factors here are already cheap, and FSDP does not run these rules), MuonClip (rescales attention q/k, which this trainer does not have separately from the factors).

#### ED: what the forward sees

Algorithm 1 of the paper, per tensor and step, in flip units (weight states 2 apart, threshold 1, `g` = proxy gradient, `eta` = flip lr, cap 0.25):

    u = clamp(-eta g / s, -0.25, 0.25)        # demanded movement
    t = e + u                                  # accumulate
    F = (sign(t) != w) and (|t| >= 1)          # fire
    w = w (1 - 2F)                             # flip where F
    e = SR_b(clamp(t - 2 F sign(t), -C, C))    # carry the residual, round stochastically, C = 1

The forward uses the sign directly; there is no latent real weight. Our forward is `sign(U) sign(V)` times the scales h, g, l, so the parameter U (V) stores the sign itself as +-1 in bf16 (exact), and the scales keep training in F32 AdamW. What changes is the backward: `SmoothSign` has derivative `k(1 - tanh^2(kx))` which is 0 at |x| = 1 for k = 100, so a sign parameter would receive no gradient. The ED rule therefore needs a proxy: the factors are wrapped with `k = 0`, whose backward is the clipped identity STE (`grad * (|x| <= 1)`, the paper's proxy, 1 on +-1). The init is `sign` of the Dual-SVID factors; the latent magnitudes are discarded (the paper's "no latent"), the buffer starts stochastically rounded to the two central levels.

Deviations from the paper, stated: (1) the per-layer weight scale `s` is 1 with `--ed-norm none`, so `eta` absorbs it; `--ed-norm rms` divides by a running RMS of the gradient instead (a deviation). (2) The paper tunes `eta` with a 250-step drive probe; we swept it on 300-step runs and report the flip rate. (3) Linear decay to 0.1x is replaced by the cosine schedule of every arm. (4) Memory: the buffer is b bits per weight (bit-packed), but the sign is held in bf16 (2 B) and the gradient is bf16, so the allocated cost is 2 B + b/8 B per weight, not 1 + b bits; a 1-bit sign needs a matmul that reads packed signs.

#### Muon family: equations as implemented

Applied to the 2-D (per expert for 3-D) latent factors; scale vectors stay AdamW. `NS5(X)`: Frobenius-normalise, transpose if tall, five quintic Newton-Schulz steps with (a, b, c) = (3.4445, -4.7750, 2.0315), transpose back. A zero matrix stays zero.

| rule | update | state |
|---|---|---|
| muon | `B = mu B + G` (mu 0.95, no dampening); `W -= lr sqrt(max(1, m/n)) NS5(B)`; `--nesterov` uses `G + mu B` | B: 4 B/param |
| normuon (2510.05491 Alg. 1) | `M = b1 M + (1-b1) G`; `O = NS5(M)`; `v = b2 v + (1-b2) mean_cols(O*O)` (per row); `Oh = O / (sqrt(v) + eps)`; `W -= 0.2 lr sqrt(mn) / ||Oh||_F * Oh`; b1 = b2 = 0.95 | M: 4 B/param, v: 4 B/row |
| meqmuon (2609.35701 Alg. 1, hidden 2-D) | `B = mu B + G`; `U = NS5(B)`; `U~ = U / rowRMS(U)` if `CV(rowRMS(U)) >= CV(colRMS(U))` else `U / colRMS(U)` (CV = population std / mean over nonzero RMS values); `W -= 0.2 lr U~`; mu 0.95 | B: 4 B/param |

The paper selects row or column normalisation by comparing coefficients of variation of the orthogonalised update; this is implemented as written. Its other branches (two-sided normalisation of momentum for embeddings and head, global RMS for 1-D) are unused here (embeddings frozen, scales AdamW). Nesterov is the paper's experimental setting, off by default.

Learning rates: Muon-family updates have a different scale from Adam's (their RMS is about 0.2 lr for NorMuon and MeqMuon, Muon's is about sqrt(1/max(m,n))). `--matrix-lr` sets their lr separately from the scale vectors' AdamW lr (`--lr`).

#### Measured results (Qwen3-0.6B, 1.0 bpw, 2026-12-05, one RTX PRO 6000 shared with another job)

Setup differs from the table above and the numbers are **not comparable to it** (different data shard, and here gradient checkpointing plus `--micro-batch 1` to stay under a 25 GB cap): 1500 steps of 4 x 2048 tokens as 4 accumulated micro-batches, cosine schedule shortened to 1500 steps, validation on 32 sequences of 2048 tokens. Learning rates came from 300-step sweeps (below). Every arm is **one seed (0)**; no second seed was run, so gaps under about 10 % (the seed noise measured above) are not resolved.

1500-step runs:

| rank | optimizer (lr) | val ppl | opt state | peak GPU |
|---|---|---|---|---|
| 1 | meqmuon (7e-5) | **145** | 1604 MiB | 13851 MiB |
| 2 | normuon (7e-5) | 155.5 | 1608 MiB | 13856 MiB |
| 3 | lion (5e-5) | 181.2 | 1604 MiB | 13851 MiB |
| 4 | adamw (1e-4) | 192.6 | 3196 MiB | 15437 MiB |

The first AdamW 1500-step run was killed by SIGTERM (cause unknown, not from the experiment commands) and was rerun; the number above is the rerun.

300-step sweep, val ppl (best per optimizer in bold; all seed 0, same data): adamw 1e-4 616; muon 1e-4 654.5, 3e-4 **592**, 1e-3 655, 3e-3 775, 1e-2 1004; normuon 2.5e-5 643, 7e-5 **590**, 2e-4 606, 6e-4 641, 2e-3 1085; meqmuon 2.5e-5 630, 7e-5 **542**, 2e-4 568, 6e-4 691, 2e-3 845; ed (flip lr, no normalisation) 25 1276, 100 **1287**, 1500 1313, 6000 2069; ed 8-bit buffer 1248 to 1273; ed with rms normalisation 1376 (3e-4) to 13390 (1e-2; the 0.03 run was not completed). ED state 210 MiB (2-bit buffer, peak 10.9 GB) or 409 MiB (8-bit). Muon was swept at 300 steps only and not run at 1500 (time). 8-bit AdamW and Adafactor were not rerun in this setup; their numbers in the table above come from the other shard and stay there.

What was measured against what the papers claim:

- Muon family. MeqMuon and NorMuon beat AdamW by 25 % and 19 % at 1500 steps (single seed each), with half the optimizer state (1.6 vs 3.2 GB) and 1.6 GB lower peak. The MeqMuon paper claims better convergence than AdamW in pretraining; the direction agrees here, in a different setting (QAT of sign factors). Not verified: other seeds, longer runs, other models, and the MoE path under training (only tested for correctness).
- Lion beat AdamW by 6 % here, within seed noise; the earlier shard showed them equal.
- ED. The paper claims losses close to latent-weight baselines at up to about 70 M parameters. Here ED was far worse than AdamW at 300 steps (about 1280 vs 616) and no setting beat the frozen-sign control (flip lr 100 gave 1287, near that control; larger lr made it worse). So the paper's benefit was **not reproduced** at this scale and distillation setting. Possible causes not separated: the identity STE proxy replacing SmoothSign, the missing per-layer scale, the short schedule. ED was not run to 1500 steps.
- State bytes match the model exactly (`predict_state_bytes` equals the logged value for every arm).

Recommendation.

1. Granite LittleBit run: keep `adamw` as the safe default (the only rule with FSDP support). If the run is single-GPU or DDP, try `--optimizer meqmuon --matrix-lr 7e-5` (U, V on MeqMuon, scales on AdamW `--lr 1e-4`): best quality and half the state in this evidence, but one seed and 1500 steps, so run it on a short Granite pilot against AdamW before committing the long run. `normuon` at the same lr is the fallback.
2. Native trainer: port MeqMuon first (momentum only, 4 B per parameter, no second moment, kernels in the port spec below), NorMuon second. Do not port ED on this evidence.
3. Not recommended now: `ed` (did not train competitively), Muon without normalisation (worse than MeqMuon and NorMuon at its best lr, and its lr scale is not comparable).

#### Native port status (P6, 2026-12)

Done: the MeqMuon and NorMuon rules as `OPT_STEP_EX` rules 5 and 6 (CPU, CUDA), per-parameter optimizer override, `ggml_sign_ste` (SmoothSign with the tanh straight-through backward),
`src/llama-lbqat.h` (training linear, distillation loss, cosine schedule with 2% warm-up) and the equivalence gates of `docs/training-optimizers.md`.
Done (P6c): the full-model native trainer `llama-lbqat` (`tools/lbqat`, `src/llama-lbqat-{model,train}.h`): Qwen3-family dense GGUF in, teacher held as F16 / Q8_0 / Q4_0 / F32
(`--teacher-bits`), latents from `scripts/littlebit/export_latents.py` (`init` = Dual-SVID, `from-factors` / `to-factors` = round trip with a Python run), KL + 10 x hidden-tap MSE,
global-norm clip, cosine schedule, micro-batch 1 with accumulation, AdamW or MeqMuon on the latents, byte-identical resume (`ckpt.gguf` holds the optimizer state), export through the
unchanged loader to a LittleBit GGUF (`--export-out`, `export`), `eval`. `--act-bits` other than 16 is refused (W1Ax stays in Python); `--bpw` / `--no-residual` are checked against the latents.
Job configuration supports an optional `qat` section and capability row.

Verified: `tests/test-lbqat-train.cpp` (CPU, and CUDA0 with `LB_TEST_BACKEND=CUDA0`): teacher graph vs `llama_decode`, export parity with a flipped-sign control, accumulation == single
sequence, resume == uninterrupted, a 3-step HF/PyTorch trace of a tiny Qwen3 (AdamW and MeqMuon). Real model, Qwen3-0.6B, 2 steps on CPU vs `qat.py`: step-1 loss and gradient norm equal to 1e-5,
update cosine 0.9995 (AdamW) / 0.9996 (MeqMuon), 99.8 % / 99 % of the elements move in the same direction (element-wise maxima are dominated by sign flips of near-zero gradients).

Findings: (1) the CPU `FLASH_ATTN_BACK` kernel mapped the query head to the wrong KV head for GQA (fixed in `ggml-cpu/ops.cpp`, covered by the test). (2) The CUDA flash-attention backward
returned wrong gradients (about 100 % error) at head size 64 and 128, F16 and F32 K/V, on the RTX PRO 6000 build; head size 32 (fallback kernel) is correct. The trainer uses plain softmax
attention on a GPU (`--attn auto`), flash on the CPU. (3) CUDA graph capture of the training step aborted with "unspecified launch failure"; the tool sets `GGML_CUDA_DISABLE_GRAPHS=1` by default.

GPU gates, measured on an RTX PRO 6000 Blackwell (`GGML_CUDA_DISABLE_GRAPHS=1`, CUDA arch 120).
Gradient clipping differs in the last place: PyTorch uses `max / (norm + 1e-6)`, native `max / clamp(norm, 1e-6, 1e10)`.

**R1 (`scripts/littlebit/r1_ppl_gate.sh`, REL_TOL 0.01 unchanged): PASS.** Qwen3-0.6B W1A8 student, 1500 steps of 1 x 2048, seed 0, wikitext-2 test, ctx 512, 584 chunks.

| evaluator | ppl | rel. diff to Python A8 |
|---|---|---|
| Python A8 (`qat.py eval`; dense teacher 21.9061) | 357.4279 | - |
| C++ CPU, `-ngl 0` | 357.1801 | 0.0693 % |
| C++ CUDA, `-ngl 99` | 357.2532 | 0.0489 % |

Speed (reported, not gated; `bench-littlebit`, 3072 x 1024, r = 420, 5 interleaved reps, the A8 path is the simulated one): A16 0.0069 ms vs A8 0.0223 ms at n = 1 (3.2x slower), A16 0.0266 ms vs A8 0.1737 ms at n = 512 (6.5x slower), all reps within 1 %. The W1A8 student therefore costs quality-neutral C++ parity but no speed: there is still no integer kernel.

**P6 PPL gate (native `llama-lbqat --attn auto` vs `qat.py`): PASS on the committed criterion.** Both sides: Qwen3-0.6B, F16 teacher, 1500 steps of 1 x 2048, `--optimizer meqmuon --matrix-lr 7e-5 --lr 1e-4 --clip 1`, `--grad-ckpt`, the same Dual-SVID init (native read it through `export_latents.py from-factors`), val ppl on 32 x 2048 of wikitext-2 validation, seeds 0, 1, 2 (they change the data order only).

| seed | Python | native (softmax) |
|---|---|---|
| 0 | 300.97 | 257.60 |
| 1 | 260.86 | 262.88 |
| 2 | 303.29 | 296.65 |
| mean | 288.37 | 272.38 |

The native mean (272.38) lies inside the Python min-max (260.86 to 303.29). Read it with the noise in mind: the native mean is 5.5 % under the Python mean, the seed spread is 3 to 6 % (here the Python spread itself is 16 %), and with 3 seeds a min-max range detects only shifts larger than that; gaps under about 10 % are not resolved, so this shows no large difference, not equality. Native seed 0 with `--attn flash` (flash-attention backward fixed in PR #117): 278.87, +8.3 % against its softmax run, again inside the noise. Python seeds 1 and 2 were started with `--resume` of the seed-0 init factors (identical init, no optimizer state), Python seed 0 shared the GPU with the native seed 0 run. 

**P6e (grouped-expert host-sync stall at 700 copies, n = 512): not reproduced on an idle GPU** (no other compute process, 2 MiB used). `bench-littlebit CUDA0 lb 2048 1536 420 512 c 1 3` took 0.38 / 0.29 / 0.34 / 0.41 s wall for c = 8 / 128 / 350 / 700, 0.0270 ms per op in each case, bit-identical across reps, nowhere near the 120 s timeout.

#### Port spec for the native trainer (original text)

State per tensor (keys `<param>/<name>` in `train_state.pt`, row-major):

| rule | tensors | type | bytes |
|---|---|---|---|
| ed | `buf_packed` (b-bit level index k in [0, 2^b), value -1 + 2k/(2^b - 1), little-endian bit order), `step` (F32), `gms` (F32, rms mode only) | u8, F32 | `ceil(n b / 8) + 4` |
| muon, meqmuon | `momentum` | F32 | `4 n` |
| normuon | `momentum`, `v` (one per row) | F32 | `4 n + 4 rows` |

Kernels: (1) ED elementwise: unpack the buffer, compute `u, t, F, w`, stochastic-round with a counter-based hash of (seed, tensor, step, element) (not bit-identical to the Python `torch.Generator`; the distribution is what matters), repack. Backward on the sign is `grad * (|w| <= 1)`. (2) NS5: three GEMMs per iteration on the thin side (r x r Gram matrices), batched over experts, F32 accumulate. (3) Row and column RMS, their CV, and a Frobenius norm. Global-norm gradient clipping applies before any rule, as now.

## Multi-GPU and distributed training

`qat.py train` runs under `torchrun` with no code change; without the torchrun environment it is the unchanged single-process path (the default). Support code: `scripts/littlebit/qat_dist.py`, tests: `scripts/littlebit/test_qat_dist.py`.

```
# one node, N GPUs (NCCL on NVIDIA, RCCL on ROCm: torch calls both "nccl")
torchrun --standalone --nproc_per_node N scripts/littlebit/qat.py train --hf DIR --dense-gguf f16.gguf \
    --text train.txt --val-text valid.txt --out run/ --steps S --batch 8 --parallel ddp

# several nodes (run on every node, NODE_RANK 0..M-1; rank 0 hosts the rendezvous)
torchrun --nnodes M --node_rank R --nproc_per_node N --master_addr HOST0 --master_port 29500 \
    scripts/littlebit/qat.py train ... --out run/

# CPU, or mixed vendors (one node CUDA, one ROCm, one CPU only): gloo everywhere
... qat.py train ... --backend gloo [--device cpu]

# models whose student + teacher do not fit on one GPU
... qat.py train ... --parallel fsdp [--teacher-offload]
```

- `--batch` is the GLOBAL batch (sequences per optimizer step). Every rank derives the same global batch from `(seed, step)` and takes a disjoint contiguous slice (`rank_slice`); with a batch that is not a multiple of the world size the local loss is weighted by `W * n_local / B`, so the averaged gradient is exactly the gradient over the global batch. The batch must be at least the world size.
- Data position is a pure function of the step, so a checkpoint resumes at any world size and continues on the same rows.
- Only rank 0 logs, writes `log.jsonl`, checkpoints, and exports (`--export-out file.gguf`). Evaluation is split over ranks and all-reduced. Seeding is `--seed` on every rank (model init is deterministic and made on rank 0, then broadcast).
- Checkpoint = `factors.pt` (as before) plus `train_state.pt` (full, unsharded Adam moments by parameter name, step, batch, seed). `--resume run/factors.pt` reads both, at any world size and under either `--parallel` mode. Without `train_state.pt` Adam restarts from zero moments (a warning is printed).
- `--parallel fsdp` (FSDP1, `use_orig_params`): every LittleBit linear and every decoder layer is its own unit; student parameters, gradients, Adam state and the teacher are sharded. `--teacher-offload` puts the teacher in host memory (FSDP CPU offload; with `--parallel ddp` the layers are streamed to the GPU one at a time). Needs `nccl` on GPUs.
- The single-GPU default is untouched: `python qat.py train ...` and `torchrun --nproc_per_node 1` give identical factors (test).

Tests (`python3 scripts/littlebit/test_qat_dist.py`, CPU, gloo, fp32 tiny Qwen3, global batch 4, 6 steps, tolerance 1e-4 of the tensor maximum; measured spread is about 1e-6): sharding is disjoint and covers the batch; world 1, 2 and 3 (3 splits 1+1+2) equal the plain run in factors, Adam moments, losses and validation perplexity; resume from a world-2 checkpoint into world 1 and 3 equals the uninterrupted run (and resuming without the Adam state does not, a negative control); FSDP equals DDP; FSDP at world 3 resumed from a DDP world-2 checkpoint equals the plain run.

### Measured runs (Qwen3-0.6B, 1.0 bpw, 2026-12-03)

Single node, RTX PRO 6000 Blackwell, 30 steps, global batch 4 x 512 tokens, same Dual-SVID start (`--resume` of the init factors), same seed. GPU kernels are not bitwise deterministic and sign flips amplify that, so two plain runs already differ: the check is that the torchrun and FSDP runs fall inside the plain-vs-plain spread.

| run | step 1 loss | step 30 loss | val ppl (8 seqs) | tok/s |
|---|---|---|---|---|
| plain (A) | 1333.60 | 956.7 | 1993 | 9066 |
| plain (B) | 1333.60 | 957.0 | 2072 | 8832 |
| torchrun nproc 1, ddp | 1333.60 | 965.6 | 2057 | 8646 |
| torchrun nproc 1, ddp, teacher streamed from host | 1333.60 | 961.1 | 2130 | 8065 |
| torchrun nproc 1, fsdp | 1333.60 | 958.8 | 2063 | 5981 |
| torchrun nproc 1, fsdp, teacher CPU offload | 1333.60 | 957.8 | 2107 | 5268 |

Cross node, gloo, rank 0 on a CPU-only node (torch 2.10 CPU build), rank 1 on a CUDA GPU node over WiFi, 10 steps, global batch 4 x 128 tokens (2 + 2), against the same job in one process on the GPU:

| step | 1 | 5 | 10 | final val ppl |
|---|---|---|---|---|
| single node loss | 3849.73 | 3465.04 | 3033.04 | 5772 |
| two nodes loss | 3849.93 | 3477.99 | 3036.08 | 5533 |

KL at step 1 is 16.057 against 16.067. The distributed run took 636 s for 10 steps, 8 tokens/s overall: the CPU node (teacher plus student forward and backward) is the bottleneck and the GPU rank waits for it. Correctness, not speed, is the point of that configuration. With GPUs on every node the all-reduce carries the 419 M trainable F32 parameters (1.7 GB) per step.

Limits of what was verified: only one GPU was available, so DDP and FSDP at world size above 1 were verified on CPU/gloo only (the tests); NCCL/RCCL multi-GPU were not run. FSDP needs the output head untied from the embedding (done automatically): on CUDA the shared parameter made torch 2.10 assert from the second step; CPU does not reproduce it, so no CPU test covers it, the single-GPU FSDP run above does.

## Granite MoE (per-expert factors)

`qat.py train` detects a model with `block_sparse_moe` layers (GraniteMoeForCausalLM) and uses `scripts/littlebit/qat_moe.py`: attention q/k/v/o get the usual `LBLinear`, and each of the three expert stacks per layer (gate, up, down) becomes one `LBExpertStack` with its own factors for every expert, trained with the same loss, optimizer, DDP/FSDP, checkpoints and resume as above. The router stays frozen and dense, the mup multipliers are untouched (they live in the HF forward). `qat.py export` writes the expert stacks with `granite_moe.py` (the layout and the new op `GGML_OP_LITTLEBIT_MUL_MAT_ID` are in `format.md`), and re-applies the Llama q/k row permutation that `convert_hf_to_gguf.py` uses. Design, numbers and limits: `docs/littlebit/granite-moe-littlebit.md`. Tests: `test_granite_moe.py`, `test_qat_moe.py`, `test_qat_moe_dist.py`.

## Teacher precision, student bits per weight, sweeps (2026-12)

Code: `scripts/littlebit/teacher.py` (teacher loaders, quantizers, dequantizers), `scripts/littlebit/sweep.py` (several student bpw from one teacher), `scripts/littlebit/convert_gguf.py --teacher-bits / --rank-align`, `scripts/littlebit/granite_moe.py convert --teacher-bits / --rank-align`. Tests: `test_teacher.py`, `test_teacher_train.py`, `test_bpw.py`; C++: `test-littlebit` (bpw sweep cases) and `test-backend-ops -o LITTLEBIT_MUL_MAT` (bpw sweep and Granite expert shapes per bpw).

### What is the teacher and what is the student

Read as two independent knobs. The student is a LittleBit model whose bits per weight is `--bpw` (any value above the per-shape minimum, see below). The teacher is the frozen model the KL and hidden-state losses compare against, at a precision chosen with `--teacher-bits {4,8,16,32}`. "4-bit teacher x 1-bit student" is `--teacher-bits 4 --bpw 1.0`. The student's Dual-SVID init reads the teacher's own weights by default when the teacher is 8 or 4 bit (`--init-from teacher`; `--init-from dense` uses `--dense-gguf` instead).

| `--teacher-bits` | teacher weights | how it is loaded |
|---|---|---|
| 32 | fp32 | HF checkpoint, `torch_dtype=float32` |
| 16 | bf16 (default) or fp16 with `--teacher-fmt f16` | HF checkpoint in that dtype |
| 8 | Q8_0 fake quantization of every attention and MLP linear (block 32, F16 scale) | linears stored packed (int8 + F16 scales, 8.5 bit per weight) on the GPU, dequantized one layer at a time in the forward; norms, embeddings and head stay bf16 |
| 4 | Q4_0 fake quantization (block 32, F16 scale, 4-bit codes) | packed (4.5 bit per weight), same as above |
| `--teacher-gguf PATH` | any GGUF; its linears keep their stored type when it is Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K | the file's linears are kept packed on the GPU; other types (F16, BF16, F32, Q2_K, Q3_K, IQ*) are dequantized to bf16 on load. The stored class must match `--teacher-bits` (refused otherwise) |

Rejected with a message: `--teacher-fmt` other than bf16 unless `--teacher-bits 16`; `--teacher-gguf` with Granite MoE (use 8/4 in place); `--teacher-bits 4|8` or `--teacher-gguf` with `--teacher-offload` or `--parallel fsdp` (the packed buffers are not parameters, so streaming and FSDP sharding cannot move them; a single GPU is the supported setup); a linear whose input width is not a multiple of 32 under 4/8-bit; `--bpw` at or below 0; `--bpw` below the minimum of some linear (see below); `--rank-align` below 1. Under MoE, `--teacher-bits 4|8` fake-quantizes the expert stacks in place (bf16 storage, no memory saving).

The packed dequantizers are checked against `gguf-py` on random bytes for every type listed above (bit-exact), and the Q8_0 / Q4_0 quantizers against `gguf.quants.quantize` (bit-exact). `DequantVsGguf` in `test_teacher.py`; a mutation that doubles the Q8_0 scale fails it.

### Student bits per weight

Eq. 16/17 of Appendix D (`format.md`) define the budget. Implemented in `littlebit.py`:

* `rank_for_bpw(b, d_out, d_in, residual, align)`: the floor of Eq. 17, clamped to `[1, min(d_out, d_in)]`. `align` rounds the rank down to a multiple of `align` (default 1, the old behaviour; `--rank-align 8` removes the byte padding of the packed signs, see below).
* `min_bpw(d_out, d_in)`: Eq. 16 at rank 1. Below it no rank fits; `check_bpw` and `qat.py train` refuse it with the minimum (override: `--allow-rank1-overshoot`, the rank is then 1 and the file exceeds the target).
* `stored_bits(r, ...)`: what the GGUF stores, with each factor row padded to whole bytes (`8 * ceil(r/8)` sign bits). `total_bits` is Eq. 16 as written.

Measured on the 28 blocks of Qwen3-0.6B (7 linears per block, 440.4 M factored weights, residual on; script output, not an estimate):

| student bpw | rank q / k / gate / down (align 1) | Eq. 16 bpw | stored bpw, align 1 | stored bpw, align 8 | factor file MiB, align 8 |
|---|---|---|---|---|---|
| 2.0 | 663 / 492 / 749 / 749 | 1.9996 | 2.0072 | 1.9842 | 104.2 |
| 1.5 | 493 / 365 / 557 / 557 | 1.4983 | 1.5069 | 1.4839 | 77.9 |
| 1.0 | 323 / 238 / 366 / 366 | 0.9985 | 1.0066 | 0.9836 | 51.6 |
| 0.7 | 221 / 161 / 251 / 251 | 0.6976 | 0.7114 | 0.6885 | 36.1 |
| 0.55 | 170 / 123 / 194 / 194 | 0.5482 | 0.5649 | 0.5419 | 28.5 |
| 0.3 | 85 / 60 / 98 / 98 | 0.2978 | 0.3116 | 0.2886 | 15.2 |
| 0.1 | 18 / 9 / 22 / 22 | 0.0992 | 0.1107 | 0.0877 | 4.6 |

Reading the table: the default (align 1) keeps the rank of every earlier checkpoint, and its exported file is above the nominal bpw by the byte padding (0.7 % at 1.0 bpw, 3.9 % at 0.3, 11 % at 0.1). `--rank-align 8` never exceeds the target and gives multiples of 8. The exported size equals `stored_bits` exactly (checked in `test_bpw.py`, tolerance 1 % required, achieved here 0 %). The minimum bpw for the Qwen3-0.6B shapes is 0.044 (gate/up) to 0.066 (k/v) with the residual path; 0.1 bpw is valid for every shape. Ranks above 1 bpw follow the same formula, and the C++ kernels run every rank in this table (see Tests).

### Memory

Teacher VRAM on Qwen3-0.6B (`teacher precision N bit: resident` line of `log.jsonl`, measured on the RTX PRO 6000):

| teacher | resident parameter bytes | cuda allocated after load (teacher + student init) |
|---|---|---|
| 32 bit | 2274 MiB | 4188 MiB |
| 16 bit | 1137 MiB | 3052 MiB |
| 8 bit | 743 MiB (297 bf16 + 446 packed) | 2678 MiB |
| 4 bit (Q4_0) | 533 MiB (297 bf16 + 236 packed) | 2453 MiB |

Training peak with `--grad-ckpt`, batch 1 x 2048: 14.9 to 17.3 GB (4 bit to 32 bit teacher) on the same card (the logits of a 151936-token vocabulary dominate). The 4/8-bit teacher only saves its own linears; the rest of the peak does not move.

### Evaluation (Qwen3-0.6B, wikitext-2, one card)

Recipe: Qwen3-0.6B, 1500 steps of 1 x 2048 tokens (3.1 M tokens per run), AdamW lr 1e-4, cosine to 1500 steps, clip 1.0, bf16 autocast, `--grad-ckpt`, Dual-SVID init, wikitext-2 train plus a wikitext-103 shard (18.7 M tokens), val ppl on 32 sequences of 2048 tokens of the wikitext-2 validation split (the same split as the Optimizers section above, but batch 1 instead of 4 because 4 x 2048 needs about 80 GB and this card was shared with a 25 GB cap, so absolute values are NOT comparable with the 178.7 of that table). Init source: the teacher's own (dequantized) weights for 8 / 4 bit, the F16 GGUF for 16 / 32. Data order depends on `--seed`; the init does not.

| teacher | student bpw | val ppl seed 0 | seed 1 | teacher resident (MiB) | cuda allocated after setup (MiB) | peak training (MiB) | s/step |
|---|---|---|---|---|---|---|---|
| 32 bit | 1.0 | 317.2 | 308.4 | 2274 | 4188 | 17314 | 0.63 |
| 16 bit (bf16) | 1.0 | 333.1 | not run | 1137 | 3051 | 15473 | 0.58 |
| 8 bit (Q8_0) | 1.0 | 271.2 | 315.6 | 743 | 2678 | 15089 | 0.58 |
| 4 bit (Q4_0) | 1.0 | 306.4 | not run | 533 | 2453 | 14868 | 0.59 |
| 8 bit | 0.7 | 312.6 | not run | 743 | 2165 | 13010 | 0.59 |
| 8 bit | 0.55 | 299.1 | not run | 743 | 1905 | 12020 | 0.58 |
| 8 bit | 0.3 | 394.2 | not run | 743 | 1491 | 10320 | 0.55 |

Exported whole-model GGUF bytes (embeddings and head included, F16 as in the source): 684 097 216 at 1.0 bpw, 667 849 152 at 0.7, 659 783 360 at 0.55, 645 841 600 at 0.3. The differences between them are the factor bytes: 1.0 to 0.7 is 15.5 MiB measured against 15.5 MiB predicted by `stored_bits` (the factors alone: 52.8, 37.3, 29.7, 16.4 MiB at align 1).

What it says, and what it does not:

* The teacher precision made no resolved difference to the quality of the 1.0 bpw student. The two seeds of the same arm differ by 3 % (32 bit: 317.2 / 308.4) and by 16 % (8 bit: 271.2 / 315.6), so all of 271 to 333 (spread 20 %) sits inside what one seed can do here. The 8-bit teacher's seed-0 run (271) is the best number of the table and its seed-1 run (316) is within the 32-bit pair; the 4-bit teacher (306) is inside the same range. Two seeds per arm are not enough to rank them. "A low-bit teacher costs quality" is not supported by this run; "a low-bit teacher is better" is not either.
* The teacher's own quantization error is small next to the student's: the Dual-SVID init at 1.0 bpw reconstructs a real linear with a relative error of about 0.88 (blk.0.ffn_up of Qwen3-0.6B, exporter log), so a 0.3 % (Q8_0) or 10 % (Q4_0) teacher weight error is not the bottleneck.
* Memory: the packed teacher saves what it should (resident 2274 / 1137 / 743 / 533 MiB for 32 / 16 / 8 / 4 bit, 8.5 and 4.5 bits per linear weight plus the bf16 embedding, which is 297 MiB of the 743 and 533). The training peak moves by only 2.4 GB (32 bit to 4 bit, 17.3 to 14.9 GB), because the 151936-token logits and the student dominate at this size.
* Student bpw with the 8-bit teacher: 1.0 (271 / 316), 0.7 (313), 0.55 (299) are all inside the seed noise of each other, 0.3 is clearly worse (394). A 0.55 bpw student is as good as a 1.0 bpw one after 1500 steps, and 0.3 loses about 25 to 45 %; with one seed per point and 3 M training tokens this says nothing about convergence.
* The step-0 perplexity (4e7 to 8e7) is the init-only model: at these ranks the Dual-SVID init alone is useless, all the quality comes from the training.


### Limits

* Packed 4/8-bit teachers are fake quantizations of the HF weights (Q8_0/Q4_0 round trip, no GPTQ/AWQ calibration). The `--teacher-gguf` path uses the file's own quantization as it is.
* A packed teacher runs on one GPU only; sharded runs keep the 16/32-bit teacher.
* `--rank-align` is an option; the default is unchanged, so every earlier checkpoint and the format are unchanged.

## Student activation precision (`--act-bits`, W1Ax)

`qat.py train --act-bits {4,6,8,16}` (default 16 = unchanged) rounds, in the student forward, the input of both binary GEMMs of every LittleBit linear to the per-token absmax grid of `format.md` ("Activation bits") with a straight-through gradient (`act_quant.quantize_torch`: forward `q * s`, backward identity, in F32 whatever the autocast dtype). The checkpoint meta carries `act_bits` (a resume with another value is refused), `export` writes `littlebit.act_bits` and `littlebit.format_minor` (only when below 16), and the runtime rounds the same way: an integer kernel on the CPU (R1a) and on CUDA (R1b), no CPU fallback on CUDA for supported shapes; Vulkan falls back to the CPU. Not supported for Granite MoE (refused at train and at load). Converters: `convert_gguf.py --act-bits`.

Tests: `test_act_quant.py` (numpy reference vs an independent loop, zero rows, clamp, per-token scale, STE), `test_act_bits.py` (training forward equals the numpy inference reference within 2e-5, gradients reach every parameter, metadata round trip, resume guard), C++ `test-littlebit` (the op against a float reference with its own half-even rounding: bit exact, act 8/6/4 x odd ranks x batch, zero token; and numpy-written fixtures `make_act_fixture.py`, agreement 2.4e-7), `test-littlebit-model` check 3 (loader and graph with `lb_a8.gguf` / `lb_a4.gguf`: logits differ from A16 by 2.4e-2 and 4.5e-1 on the random fixture, prefill equals token-by-token decode exactly).

Evaluation (Qwen3-0.6B, bf16 teacher, 1.0 bpw, same recipe as the teacher table above: 1500 steps of 1 x 2048, seed 0, val ppl on 32 sequences of 2048 tokens):

| act bits | val ppl | peak training (MiB) | s/step |
|---|---|---|---|
| 16 (no rounding; the 16-bit teacher row above) | 333.1 | 15473 | 0.58 |
| 8 | 314.2 | 15466 | 0.63 |
| 6 | 305.1 | 15467 | 0.63 |
| 4 | 462.1 | 15467 | 0.62 |

W1A8 and W1A6 are inside the seed noise of W1A16 (the 16-bit and 32-bit teacher rows of the table above span 308 to 333 with one to two seeds); W1A4 is worse by about 40 % at this training length. One seed per arm. The training-time cost of the two roundings is about 8 % per step (simulated in float, no integer kernel). There is no int8 / dp4a GEMM, so no inference speedup or memory saving was measured or is claimed; the exported file is the same size (the two metadata keys only). The activation-quantized model was not evaluated in the C++ runtime on real text (only the random-weight model test and the op tests above), so the number above is the training-side perplexity (the QAT forward equals the inference reference within 2e-5, tested).


### R1: integer-activation kernels and the model-level gate

CLI spelling (checked against `qat.py`): `qat.py train --hf DIR --dense-gguf f16.gguf --teacher-bits 16 --text ... --val-text ... --act-bits 8 --steps 1500 --batch 1 --seq 2048 --grad-ckpt --lr 1e-4 --seed 0 --export-out student.gguf`, and `qat.py eval --hf DIR --text wiki.test.raw --ckpt run/factors.pt --ctx 512 --chunks 0` (the subcommand is `eval`, not `evaluate`).

Kernels: see `format.md`, "Activation bits", Runtime. The CPU kernel is bit-identical to an independent int32 reference written in the test (`test-littlebit`: A8, A6, A4 x six input modes (uniform, one spike, all values at the clamp, 1e30, 1e-30, exact ties) x six shapes with odd ranks, rank 1, 17 tokens, a zero token, three threads); the same test runs on CUDA with `LB_TEST_BACKEND=CUDA0`, where a node the device does not support fails the run (no scheduler, so no hidden CPU fallback).

Model-level gate (committed before measuring, `scripts/littlebit/r1_ppl_gate.sh`): the exported A8 student evaluated by `llama-perplexity` (ctx 512, whole wikitext-2 test) must be within **1 % relative** of the Python A8 perplexity on the same text and checkpoint. A miss is a failure of R1. Speed (interleaved A16 vs A8 `bench-littlebit` pairs, `LB_BENCH_ACT_BITS`) is reported and not gated.

## Large-MoE Two-Stage Decoupled QAT (`scripts/littlebit/moe_pipeline/`)

Monolithic FSDP QAT hits a VRAM wall on 300B+ MoE models at >= 1.0 bpw. The decoupled pipeline in `scripts/littlebit/moe_pipeline/` (generalized across `glm53`, `qwen4`, and `synthetic` via `adapters.py`) solves this with two stages plus multi-domain data and execution-based eval gates:

1. **Keep dual-path (`residual=True`) and A16 (`act_bits=16`)**: single-path double-rank loses +12.2% PPL on Qwen3-0.6B and -0.043..-0.088 cos on GLM-5.3; W1A4 collapses +84.6% PPL, while drop-in inference-only OCP MXINT8 `G=32` (`GGML_CUDA_LITTLEBIT_MXINT=moe`) delivers +21% E2E decode speedup with 0.0000 PPL loss and zero retraining.
2. **Fast initialization & low-memory cautious optimizers**:
   - `gpu_init.py`: pure-GPU batched Dual-SVID (~50x faster than scalar CPU SVD; plain Dual-SVID beats AWQ diagonal weighting by +0.100 cos on SmoothSign+SwiGLU).
   - `triton_opt.py` + `qat_opt.py --triton --cautious`: single-pass fused Triton `c_adamw8bit` (2.06 B/p, Stage 1 default) and `c_zipsr4` (1.06 B/p, Stage 2 Tier 2B default) outperform FP32 AdamW on quality, wall-clock speed (4.6-7.0x faster than eager), and memory. Scale vectors `(h, g, l)` always stay FP32.
   - `offload_opt.py` (`--cpu-optim` / `offload_master`): GPU-streamed host-offload exact FP32-master AdamW for low-LR (`~1e-5`) full-model polish where BF16 without master hits the ULP dead-zone.
3. **Stage 1 (`moe_pipeline/stage1.py`)**: sequential error-compensating layer-by-layer EP distillation streaming native BF16 or OCP FP8 (`fp8_dequant.py`) shards; advances `X_student` through actual packed 1-bit + F16 weights so layer `L+1` compensates for layer `L`, and optionally persists continuous BF16 latents (`--save-latents-dir`) for Stage 2 Tier 2B.
4. **Stage 2 (`moe_pipeline/stage2.py`)**: `--mode cache-teacher` caches sharded Top-64 exact teacher log-probs once (zero teacher VRAM during training); `--mode train-e2e` runs Tier 2A (all-layer packed-sign scale calibration) and Tier 2B (sliding-window latent polish loading continuous Stage-1 BF16 latents) under tail-preserving `topk_tail_kl_loss` + small CE anchor.
5. **Multi-domain corpus & execution eval**: `build_corpus.py` builds deduplicated multi-domain corpora (`balanced` / `code-heavy`) emitting both `.pt` and `.npy` for Python and native `llama-lbqat`. For 256-expert top-8 MoEs, target >= 50M+ total tokens (~1.5M+ tokens/expert) with chat/coding traces, and gate releases with `eval_coding_suite.py` plus native `llama-perplexity` parity (A16 vs `GGML_CUDA_LITTLEBIT_MXINT=moe`).

## GSQ and RCO (`scripts/littlebit/gsq_rco.py`)

Both **GSQ** (Gumbel-Softmax Quantization, arXiv:2604.18556) and **RCO** (Riemannian Constrained Optimization on exact budget manifolds, arXiv:2605.00649) are integrated across Python dense/MoE QAT, the two-stage MoE pipeline, GGUF repackers, and native `llama-lbqat`:

- **GSQ binary annealing (`--gsq-anneal`)**: log-ramps SmoothSign sharpness `k(t)` from `--gsq-k-start` (8.0) to `--gsq-k-end` (48.0) and (in Python `qat.py`, `moe_pipeline/stage1.py`, `moe_pipeline/stage2.py`) injects 2-class Gumbel-Softmax logistic noise `L = log(U / (1 - U))` scaled by `--gsq-noise-start` (0.012) cosine-decayed to `0.0` at `--gsq-noise-cutoff` (0.70). Native C++ `llama-lbqat` and `orchestrator` job specs (`qat.gsq_anneal`, `qat.gsq_k_start`, `qat.gsq_k_end`) run the exact log-ramped `k(t)` schedule natively.
- **GSQ scalar group quantization (`gsq_rco.gsq_scalar_quantize`)**: differentiable Gumbel-Softmax discrete grid assignment + per-group scale optimization over symmetric `b`-bit scalar grids with optional calibration Hessian proxy `X^T X`.
- **RCO exact-budget mixed-BPW schedules (`--bpw-schedule`)**: solve per-layer mixed LittleBit BPW tiers under an exact average-BPW manifold constraint via `gsq_rco.py solve-bpw --sensitivities sens.json --tiers 1.5,2.0,2.5,3.0 --budget 2.0 --out bpw_schedule.json`. Directly consumed by `qat.py train --bpw-schedule`, `export_latents.py init --bpw-schedule` (for native `llama-lbqat`), and `moe_pipeline/stage1.py --bpw-schedule`.
- **RCO exact-budget MoE expert pruning (`--rco-mask`)**: solve uniform-per-layer (GGUF-compatible) or global MoE expert pruning masks via `gsq_rco.py solve-experts --importance imp.pt --keep-per-layer 160 --out rco_mask.pt`. Passed to `moe_pipeline/stage1.py --rco-mask`, `moe_pipeline/stage2.py --rco-mask` (student only; `cache-teacher` stays unpruned), and `qwen4_moe.py repack --rco-mask` / `glm53_moe.py repack --rco-mask` to slice router weights (`ffn_gate_inp.weight`, `exp_probs_b.bias`) and update `<arch>.expert_count`.
- **Expert-frequency-weighted per-expert RCO (`--expert-bpw-schedule`)**: `gsq_rco.py solve-expert-bpw --sensitivities sens.pt --freq freq.pt --tiers 0.0,0.5,1.0,1.5,2.0 --budget 1.0 [--per-layer]` weights each expert's sensitivity by empirical router activation frequency and solves either globally or block-separably per layer (`project_gradient_per_layer` / `retraction_per_layer`).

## Advanced QAT & Compression Techniques

1. **Activation-aware / whitened Dual-SVID init (`gpu_init.py`, `moe_pipeline/stage1.py --init-whiten diag|cholesky`)**:
   - `diag` (ASVD/AWQ): scales columns by `RMS(x)^alpha` and folds `RMS(x)^-alpha` directly into LittleBit's input scale vector `g` (0 extra inference bytes/ops).
   - `cholesky` (SVD-LLM / IO-SVD): computes regularized Cholesky `L` of `H = X^T X / N`, runs SVD on `W @ L`, un-whitens right singular vectors via `L^-T` before binarization, and optionally runs exact Hessian-weighted `(h, g)` ALS (`--refine-hg 3`).
2. **Fused chunked `lm_head` + JSD / Skewed KL (`fused_losses.py`, `moe_pipeline/stage2.py`, `qat.py`)**:
   - Eliminates full `[B, T, V]` logit materialization (saving 4-16 GiB/GPU at `V=150k-250k`, `seq=4k-8k`) by computing `logits_c = hidden_c @ lm_head.T` and its exact gradients per token chunk (`--lm-head-chunk-size 1024`).
   - Supports `--loss-type kl|rkl|jsd|skew_fkl|skew_rkl` (`--jsd-beta`, `--skew-alpha`) with exact Top-K tail-bucket accounting.
3. **Cautious Lion 4/8-bit optimizers (`triton_opt.py`, `qat_opt.py`, `moe_pipeline/common.py`)**:
   - `c_lion_bf16` (2.00 B/p), `c_lion8bit` (1.02 B/p), `c_lion4bit` (0.52 B/p — 2x smaller than `c_zipsr4`, single NF4 momentum buffer `m`, no `v`), giving uniform sign-flip velocity for 1-bit GSQ logits.
4. **QuEST trust-region estimator & FWHT (`quest_hadamard.py`)**:
   - `--trust-radius 1.5` masks destabilizing STE/GSQ gradients for outlier coordinates far from the quantization boundary (`|x/s - sign(x)| > trust_radius`).
   - `fwht`, `hadamard_rotate_weight_in` (`--hadamard-block`), and offline zero-op `fold_hadamard_rmsnorm_pair` (SpinQuant/QuaRot) suppress activation/weight outliers.
5. **Cross-expert shared basis + expert residuals (`--shared-rank`, BitsMoE/MoE-SVD)**:
   - Factors a layer-shared 1-bit LittleBit basis `lb_shared` stored once per layer plus per-expert scalar gates `lb_shared.alpha [E]` and per-expert residuals (`lb`, `lb_res`). Supported end-to-end in `gpu_init.py`, `moe_pipeline`, `qwen4_moe.py` / `glm53_moe.py` repack, and C++ `llama-model.cpp` / `llama-graph.cpp` (`build_littlebit_mm_id`).
6. **Activation offloading & router-logit preservation (`act_offload.py`)**:
   - `--offload-activations` (`saved_tensors_hooks`) streams saved forward activations above `--offload-min-mb` asynchronously to pinned host RAM on a dedicated copy stream.
   - `--cache-router-logits` + `--router-kl-weight` preserves per-layer MoE router distributions `KL(softmax(z_T) || softmax(z_S))` during Stage 2 end-to-end distillation.
