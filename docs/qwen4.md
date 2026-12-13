# Qwen4-35B-A3B in Newt

Status as of 2026-12-07. This is the user guide for the one released Qwen4 checkpoint, `Qwen/Qwen4-35B-A3B` (BF16, revision 849378c8, 113.6 GB; Apache-2.0; plan section 1). Qwen4-Max, -Plus, -Flash and -27B have no open weights and are not covered.

How to read the numbers. **Unverified** marks anything nobody measured. If a number is not here, nobody has measured it.

Qwen4 runs on the `qwen4exp` architecture (plan D8; W0 found it is the same family as Qwen3.8-Flash-Next). A layer is either a gated DeltaNet (30 layers) or full attention with the QSA sparse indexer (10 layers). Every layer has 256 routed experts (8 active) and a shared expert. The model also has a per-layer n-gram embedding table (PLE, 20.5 B parameters, 41 GB in BF16) and a four-branch hyper-connection residual (plan section 2; W5).

## 1. What works, and how well

| Area | State | Evidence |
|---|---|---|
| CPU inference | Works. Q8_0: 8 to 10 t/s decode, 63 to 95 t/s prompt (16 threads) | W5 sections 1, 6 |
| CUDA inference | Works. RTX PRO 6000 (sm120), Q8_0, flash attention: decode 92.95 +- 0.44 t/s, prefill 4344 t/s (pp512) and 4366 t/s (pp2048) | W6 section 1 |
| Vulkan inference | Works. Strix Halo (RADV GFX1151), Q8_0: decode 24.38 +- 0.05 t/s; prefill 342 +- 57 t/s (pp512) and 385 +- 82 t/s (pp2048), high variance | W7 section 1 |
| Images | Works on CPU and CUDA. Vulkan vision parity was not run | W8, W8b |
| Video | Works on CPU only, through frames (section 4). No CUDA or Vulkan video run | W8d |
| Tool calls, thinking | Work. Real Q8_0 weights were tested on CPU only | W9 |
| MTP (speculative decoding) | Works, with little speed gain (section 5) | W12 |
| LoRA training | Works. CPU gradients match HF float64; real Q8_0 weights tested on CPU only | W10 |
| Full-weight training with EP | Works on the CPU and on the 3-node ring in one window; not converged, no GPU run | W13 sections 14, 15 |
| Tensor-parallel serving of the real model | **Unverified.** Only tiny fixtures were run on 3 loopback ranks | W5 section 3, plan table |
| Context window 1,048,576 | The GGUF declares it. No server run above 4,200 tokens on real weights; the 66,000-token test timed out | W9 sections 7, 8 |

### Parity against Hugging Face transformers

Reference: transformers commit `cff9901bbfb5`, float32, run one layer at a time (W5).

| Check | Result | Source |
|---|---|---|
| Converter tensor values (BF16 file, 1022 tensors) | 187/187 checks pass; the deliberately wrong variant fails 173/187 | W5 section 1 |
| Exact weights (F32), layers 0 to 3, 512 tokens | relative L2 4e-7 to 1e-6 per tensor | W5 section 1 |
| Same, 4096 tokens (QSA selects sparsely) | 4e-7 to 1.3e-5; 0 routing flips in 16,384 decisions | W5 section 1 |
| Same, CUDA, 4096 tokens | 1.2e-7 to 2.6e-5 per tensor, except layer 3 `y_attn` 5.9e-5; 0 flips | W6 section 4 |
| Same, Vulkan, 4096 tokens | 4e-7 to 5e-6, except layer 3 `y_ffn` 1.2e-3 and `resid` 2.0e-4 from one routing flip | W7 section 1 |
| Full model, 512 tokens, top-1 against HF | CPU Q8_0 92.2 %, CPU BF16 93.8 %, CUDA Q8_0 92.38 % (KL 0.0412), Vulkan Q8_0 94.34 % (KL 0.0302) | W5, W6, W7 |
| Full model, Q8_0, 4096 tokens, last 64 positions | CPU 95.3 % (KL 0.013), Vulkan 96.88 % (KL 0.0089) | W5, W7 |
| Noise floor: HF float32 against itself with 2e-4 / 2e-3 embedding noise | 96.7 % / 95.5 % top-1 | W5 section 1 |

Read the full-model rows as the noise floor of the comparison. The model has 256 experts with top-8 routing, so tiny perturbations flip expert choices and cascade through 40 layers (W5 section 5). The 92 to 95 % figure is an inference from the noise probes, not a proof that no defect below that floor exists in layers 4 to 39. Exact-weight checks beyond layer 3 were not run (W5 section 5, "Not done"). The CUDA gap at ties and the one Vulkan routing flip are attributed to float summation order (W6 section 4, W7 section 3); both are inferences from margins, not proofs.

### Greedy output is deterministic, but not identical across paths

The same prompt on CPU and CUDA diverges on 3 of 4 prompts without MTP, at near-tie positions (W12 section 3). Do not build a test that demands byte-identical output between backends, batch shapes, or MTP on and off.

## 2. Convert the model

Download `Qwen/Qwen4-35B-A3B` (the BF16 repository). The FP8 repository is a conversion source only (plan D6) and was never converted here: **unverified**.

Text model (one GGUF, no vision, no MTP):

```
python3 convert_hf_to_gguf.py /path/to/Qwen4-35B-A3B --outtype q8_0 --outfile qwen4-35b-a3b-text-q8_0.gguf
python3 convert_hf_to_gguf.py /path/to/Qwen4-35B-A3B --outtype bf16 --outfile qwen4-35b-a3b-text-bf16.gguf
```

- Measured (W5 section 1): BF16 file 111.1 GB, Q8_0 59.1 GB, 1022 tensors, 5 min 16 s for BF16 with 6.66 GB peak RSS. Q8_0 comes from the converter itself.
- **Do not run `llama-quantize` on the BF16 file.** It loads the 41 GB n-gram table as one tensor and was stopped after 15 minutes at 33 GB (W5 section 2). Convert to Q8_0 directly. Other quantization types were not tried here: **unverified**. D6 asked for Q4 GGUF after Q8_0; no Q4 file has been made or measured.
- The converter drops `mtp.*` and the vision tower from the text file by design (W5 section 2).

Vision projector (mmproj, 333 tensors):

```
python3 convert_hf_to_gguf.py /path/to/Qwen4-35B-A3B --mmproj --outtype f16 --outfile mmproj-qwen4-f16.gguf
```

F16 is what the end-to-end runs used (W8). An F32 projector is more exact (W8b, img1, float32 attention: 1.1e-4 with mmproj-f32 against 8.9e-3 with mmproj-f16), but the end-to-end server runs used F16.

MTP draft head (one NextN layer, 34 tensors, self-contained, loads only as a draft):

```
python3 convert_hf_to_gguf.py /path/to/Qwen4-35B-A3B --mtp-only --outtype q8_0 --outfile qwen4-35b-a3b-mtp-q8_0.gguf
```

Measured (W12 section 1): 2.0 GB, 13 s. The checkpoint ships 31 `mtp.*` tensors (plan D4).

Memory at load time: the file is memory mapped. The 21.8 GB n-gram table of the Q8_0 file is read row by row, and the Vulkan graph keeps the 20.7 GiB embedding tables in host memory (W7 section 1; W6 section 5).

## 3. Serve

```
llama-server -m qwen4-35b-a3b-text-q8_0.gguf --jinja -ngl 99 -fa on -c 32768 --port 8080
```

What is verified, per device (the flags above are the ones the cited runs used; the full list is `llama-server --help`):

| Device | Command shape that was run | Source |
|---|---|---|
| CPU | `-ngl 0 -t 14` (W12) or `-t 16` (W5). Real Q8_0 server tests passed on the 59 GB file | W5, W9, W12 |
| CUDA | `-ngl 99 -fa on`, `GGML_CUDA_DISABLE_GRAPHS=1` | W6, W12 |
| Vulkan | `llama-bench -ngl 99 -fa 1`; `GGML_VK_VISIBLE_DEVICES=0` | W7 |

- **CUDA graphs were disabled in every CUDA run** (W6 header, W12). Running with them on is **unverified**; the repository has an earlier case of graph capture hanging (`cuda-graph-capture-hangs`).
- Server on real weights with CUDA was not run for text (the 59 GB file does not fit the GPU host's disk): only a bench and a tiny-model smoke were (W9 section 8).
- With more than one slot the context turns off the unified KV (`kv_unified`), since the QSA blocks and the n-gram history need one stream per sequence (W9 section 6). Four concurrent requests each returned their solo output on the tiny fixture. Real-weight multi-slot throughput: **unverified**.
- **Prompt cache:** a prefix restore works through a context checkpoint. Checkpoints are made only when the prompt has at least 64 tokens before its last `min(n_batch, 512)` tokens; with the default `-b 2048` that means prompts of 576 tokens or more. Shorter prompts are re-processed each time (W9 section 5).
- A prompt that does not fit the window returns HTTP 400 and the next request is served (W9 section 7).

### Environment variables

Only variables read by the runtime are listed. Found by searching `src/`, `tools/`, `common/` and `ggml/src/` (this page's date).

| Variable | Read by | Effect |
|---|---|---|
| `LLAMA_Q4X_PREFIX_REUSE` | `tools/server/server-context.cpp` | `0` turns off the single-process prefix restore for qwen4exp (kill switch added in W9; default on) |
| `GGML_CUDA_DISABLE_GRAPHS` | ggml CUDA | `1` disables CUDA graphs; used in every CUDA run (W6, W12) |
| `GGML_CUDA_PREC_F32` | `ggml/src/ggml-cuda/common.cuh` | forces F32 GEMMs for every node, for numerics work (W10 section 6) |
| `LLAMA_VK_F32_MATMUL_F16` | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | set to disable the exact F32 matmul pipelines on Vulkan (W7 section 2) |
| `GGML_VK_VISIBLE_DEVICES` | ggml Vulkan | choose the Vulkan device (`0` in W7) |
| `MTMD_BACKEND_DEVICE`, `MTMD_DEBUG_EMBEDDINGS`, `MTMD_DEBUG_GRAPH` | `tools/mtmd` | vision backend choice and debug dumps |

Variables you will see in the docs and tests but that are **not** server settings:

- `QWEN4EXP_*` (for example `QWEN4EXP_TINY_GGUF`, `QWEN4EXP_REAL_GGUF`, `QWEN4EXP_TEST_NGL`, `QWEN4EXP_TRAIN_*`, `QWEN4EXP_LONG`): read only by the test programs and test scripts under `tests/` (counted by searching the tree; none in `src/`, `tools/` or `common/`).
- `Q4V_*` (`Q4V_FA`, `Q4V_NODES`, `Q4V_QKV`, `Q4V_TEST_*`, `Q4V_GELU_F16`): read only by the vision test and dump tools under `tests/qwen4exp/vision/` (`q4v-dump-run`). They do not change server behaviour.
- `LLAMA_Q4X_TEST_MS_RED`, `LLAMA_Q4X_TEST_MTP_RED`: deliberate breakage hooks for the RED halves of tests. Never set them when serving.
- `GGML_CPU_NO_GELU_FP16`: a build option for exactness tests (W8). The default CPU build keeps the F16 GELU table, which costs about 1e-3 on the vision tower (W8).

### Chat template, thinking, tool calls (W9)

The template `models/templates/Qwen-Qwen4-35B-A3B.jinja` is embedded in the GGUF. It renders 20 of 20 test conversations byte-equal with python jinja2 (W9 section 1).

| Request | Result |
|---|---|
| default | thinking is **on**; the answer arrives in `reasoning_content` and `content` |
| `chat_template_kwargs {"enable_thinking": false}` or `reasoning_effort: "off"` | thinking off; `content` only |
| `--reasoning-budget 0` | thinking off by default; a request can turn it on |
| `reasoning_effort: low/high/xhigh` | thinking on |
| `enable_thinking: false` with an effort other than off | HTTP 400 (the template's own conflict check) |

`llama-cli` accepts `--chat-template-kwargs` since W9 (it used to drop them).

Tool calls use the `<tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>` body. The parser matches the model's reference parser on 24 of 24 cases, whole and streamed. Parameter values follow the tool schema: a `string` parameter keeps its text exactly ("75001" stays a string); other types are decoded as JSON, with the raw text kept when conversion fails (W9 section 4). Known limits:

- Text after the last `</tool_call>` is kept as content; the reference drops it (W9 section 4).
- A grammar-forced call cannot pin a string value (W9 section 4).
- `tool_choice: "required"` while thinking is on does not combine with the open `<think>` block. Turn thinking off for forced calls (W9 section 10).

## 4. Images and video

```
llama-server -m qwen4-35b-a3b-text-q8_0.gguf --mmproj mmproj-qwen4-f16.gguf --jinja -ngl 99 -c 4096
```

- OpenAI `image_url` requests work. A Q8_0 text file with the F16 projector read a newspaper headline correctly on CPU and on CUDA (W8; W8b: image encoded in 55 ms on CUDA).
- Real tower against HF float32: 4e-6 relative L2 with the exact GELU, about 1e-3 in the default CPU build (F16 GELU table) (W8). CUDA: 1.09e-4 (1200 patches), 3.9e-5 (6392 patches), 8.9e-6 (W8b). Multimodal text logits, BF16 against HF, 317 tokens: KL 0.036; 3094 tokens: KL 0.144, against an HF-to-HF noise floor of KL 0.184 (W8).
- The tower avoids flash attention up to 8192 patches (about 1450 x 1450 pixels) because the half-precision kernel was not exact enough; above that the flash path is used and is less exact (W8c). At most 4096 image tokens by default (W8).
- **Video has no decoder in the server.** Extract frames yourself (`ffmpeg -i in.mp4 -vf fps=2 frame_%04d.png`) and send them as a content part:

```
{"type":"video_url","video_url":{"frames":[{"url":"data:image/png;base64,..."}, ...],"fps":2,"frame_indices":[0,1,2,3]}}
```

2 to 768 frames, all the same size, `fps > 0`, optional strictly increasing `frame_indices`. An `mp4` URL returns HTTP 400 with the ffmpeg hint (W8d). A 4-frame synthetic clip was described correctly on CPU. Real-text logit parity on a video prompt only reached the noise floor (top-1 84.4 %, KL 0.47, against HF with noise 84.4 %, 0.52). **Unverified:** CUDA or Vulkan video, Vulkan images, long natural clips, and any vision request above 3094 tokens (W8, W8d).
- A prefix cache with media chunks stays off (W9 section 10).
- State files saved by qwen4exp builds before the image-cell format (W8) are refused with a "regenerate it" message (W8 review follow-up).

## 5. MTP (speculative decoding)

```
llama-server -m qwen4-35b-a3b-text-q8_0.gguf --jinja -ngl 99 -fa on \
    --spec-type mtp --model-draft qwen4-35b-a3b-mtp-q8_0.gguf --draft-max 3
```

Measured on real Q8_0 weights, 4 prompts of 96 tokens, temperature 0 (W12 section 4):

| Device | Plain | MTP, draft-max 3 | Acceptance |
|---|---|---|---|
| CUDA (RTX PRO 6000) | 93.6 t/s | 98.2 t/s (+4.9 %) | 171 / 251 = 68.1 % |
| CPU (shared host, +-10 % noise) | 7.73 t/s | 7.49 t/s (no gain) | 174 / 247 = 70.4 % |

- The gain is small because a 4-token verify batch reads the union of up to 32 experts per layer instead of 8. This is not the +11 % to +53 % of the other models' MTP profiles (W12 section 4). Draft-max 2 gave +0.9 % on CUDA; draft-max 1 was the only CPU setting above plain (+10 %, inside the noise).
- Output with MTP is not token-identical to plain greedy on real weights (2 of 4 prompts on CPU, 3 of 4 on CUDA), at near-ties; the fixture tests are exact (W12 section 3). If you need identical output, leave MTP off.
- **Unverified:** Vulkan MTP, tensor-parallel MTP on real weights, MTP with the prefix reuse on real weights, CUDA graphs on, acceptance at long context (the head runs dense attention beyond 2,048 tokens) (W9 section 10, W12 section 5).
- The head's draft device can be set separately (`-devd`, as in the Qwen3.8 script); not measured for Qwen4.

## 6. Train

Everything here is `llama-finetune`. The architecture gate refuses a NextN-only GGUF, active tensor parallelism, `n_batch_attn` splits, and `ubatch < ctx` (W10 section 2): use `-c N -b N -ub N` with the same N.

### LoRA

```
llama-finetune -m qwen4-35b-a3b-text-q8_0.gguf -f data.txt -c 256 -b 256 -ub 256 -fa off -ngl 0 \
    --lora-rank 4 --lora-alpha 8 --lora-out qwen4-lora.gguf -epochs 2 -opt adamw -lr 2e-3
```

- Default LoRA targets are everything the graph hooks except the QSA indexer, the PLE conv and the router (W10 section 2). That includes the routed experts (120 LoRA tensors on the tiny fixture). `--lora-targets a,b` restricts them.
- QSA is trained with the selection fixed (decision D2): the indexer receives no gradient (W10 section 2).
- Gradients against HF float64 autograd, 1426 LoRA tensors in 24 groups: CPU worst relative L2 2.0e-4 (dense) and 2.4e-4 (sparse QSA), tolerance 2e-3. CUDA worst 2.1e-2 (median 5.7e-3), which equals a CPU run with 1e-4 relative noise injected (W10 sections 1, 6). Do not read the CUDA number as CPU-grade.
- Real weights, rank 4, 64 tokens, lr 2e-3: loss 2.9059 to 0.0525 in 6 AdamW steps on one repeated window (memorisation, not generalisation); peak RSS 60 GB; CPU only (W10 section 5). The adapter reloads into a fresh model with logits difference 0.0 (W10 section 1).
- **Unverified:** a run on real weights on CUDA or Vulkan; BF16 real-weight LoRA; loss parity against HF+PEFT over many steps and 2 seeds (plan W11, still OPEN, CTO packet row 42); routed-expert LoRA correctness on Vulkan (`MUL_MAT_ID_BACK_W` for the DS4 size is recorded as falling back to CPU, packet row 32).

### Full-weight training with expert parallelism (W13)

Each rank holds a share of the 256 experts and trains on its own window. Run one process per rank; rank 0 is the hub.

```
llama-finetune -m qwen4-35b-a3b-text-bf16.gguf -f data.txt -c 256 -b 256 -ub 256 -fa off -ngl 0 -t 16 \
    -opt adafactor -lr 1e-5 --train-low-precision --sr-seed 1 --grad-clip 1.0 --no-export \
    --ep 3 --dp-world 3 --dp-rank 0 --dp-port 29791 --dp-timeout-s 900 \
    --ckpt-dir CKPT --save-every 10 -epochs 1
llama-finetune ... --dp-rank 1 --dp-hub HOST0:29791      # and rank 2
```

This is the command the ring launcher builds (`ci/w13_ep_ring.py`). Flags:

| Flag | Meaning |
|---|---|
| `--ep N` with `--dp-world N`, `--dp-rank R`, `--dp-port` / `--dp-hub` | N ranks, experts split across them. Without `--lora-rank` this is a full-weight run, qwen4exp only (other architectures refuse it) |
| `--train-low-precision` | train the BF16 weights in place with stochastic rounding, no master copy: 2 B weight + 4 B F32 gradient accumulator + optimizer state per parameter (W13 section 15.2). `--master-weights fp32` adds an F32 master copy |
| `-opt adafactor` | recommended; the state is about 0.01 B per parameter. `adamw8bit` is 2.03 B per parameter. Adafactor stays a flag: the owner has **not** approved it as the default (W13 section 15.2). Muon-family rules do not fit a rank at N = 3 or 4 (W13 section 13.5) |
| `--no-export` | skip the final model export, which gathers every expert stack and the 41 GB PLE table on rank 0. The checkpoint is the artifact (W13 section 15.5) |
| `--ckpt-dir`, `--save-every`, `--resume latest` | every rank writes its expert shard, the replicated tensors and its optimizer state. Resume only at the same world size (W13 section 14.2) |
| `--grad-clip` | clips by the global norm over all ranks, identical on every rank (fixed in W13 M2) |
| `--ep-capacity-rows`, `--ep-layout`, `--ep-mode a2a\|gather` | expert-exchange tuning; see `docs/multi-gpu-training.md` section 3 |

The PLE table (41 GB) is frozen and memory mapped on every rank; `token_embd.weight` is trainable for qwen4exp only (W13 section 15.2). The QSA indexer is not trained.

### Memory sizing (W13 G1)

Per trainable parameter: 6.01 B with Adafactor, 8.03 B with 8-bit AdamW (W13 section 12.1). Fixed memory per rank = trainable parameters per rank times that, plus about 4.2 GB. Trainable parameters per rank are 13.55 B at N = 3 and 10.87 B at N = 4 (derived, W13 section 12.1). Activations cost 43.1 MB per token without gradient checkpointing and 12.2 MB per token with it (extrapolated from 4 and 8 layers; no 40-layer step was run: **unverified**, W13 section 12.1).

| N | Optimizer | Fixed per rank | Strix (112 GiB GTT): window with / without checkpointing | RTX PRO 6000 (96 GB): window with / without |
|---|---|---|---|---|
| 3 | Adafactor | 85.6 GB | about 2300 / 660 tokens | about 360 / 100 |
| 3 | 8-bit AdamW | 113.0 GB | about 100 / 30 | does not fit |
| 4 | Adafactor | 69.5 GB | about 3660 / 1040 | about 1680 / 475 |
| 4 | 8-bit AdamW | 91.4 GB | about 1860 / 530 | does not fit |

(W13 section 12.1.) BF16 full-weight training does not fit on any single owned node: the BF16 weights alone are 113.6 GB (plan section 7). **The measured ring peak was higher than the G1 figure:** the first 3-rank run on the ring peaked at 102.7 / 104.0 / 104.0 GB RSS per rank against the 85.6 GB estimate; the excess is counted file-backed pages of the mapped PLE table and was not split from anonymous memory (W13 section 15.2, 15.5).

What was demonstrated (all CPU):

- EP gradients against HF float64, a 4-layer, 32-expert cut of the real weights: worst relative L2 3.363e-4 (N = 1), 1.924e-4 / 2.531e-4 / 3.391e-4 (N = 2 / 3 / 4) (W13 section 14.1).
- Kill and resume, then 0 of 1022 tensors (tiny) and 0 of 113 (real cut) differ from the uninterrupted run (W13 section 14.2).
- A real 40-layer BF16 run on the 3-node ring: 4 steps, step time 378 to 379 s, loss 2.550, 3.164, 1.617, 1.456 on four different windows. **That is not a loss decrease**; none has been shown on a repeated window (W13 section 15.3). The step time was 99 % the scalar cross-entropy, which PR #160 made 52 times faster on CPU (75.8 s to 1.45 s at 256 tokens); the ring step time after that is an estimate (7 to 10 s), not a measurement (W13 section 15.6).
- Checkpoint save and resume on the ring itself: not run (no shared filesystem); shown locally at world 3 only (W13 section 15.3).
- **Unverified:** any GPU run of the EP custom ops, EP on Vulkan on a Strix rank, more than 3 ranks, a convergence run (plan W13 M6 to M8 are open).

## 7. Known defects and caveats (read before relying on it)

- Numerical noise, not a bug, limits every parity claim: expect 92 to 97 % top-1 agreement with HF (section 1).
- The CUDA gradients are 100 times noisier than the CPU's on the 40-layer random fixture (section 6).
- Real-weight serving was verified on CPU (W9) and, for speed and parity, with `llama-bench` and logit comparisons on CUDA and Vulkan (W6, W7). Real-weight CUDA or Vulkan chat serving was not run.
- Tensor-parallel serving and external orchestration: see section 8.
- A Qwen4 file needs a GGUF written by the current converter. Files written before the chunked PLE writer (W5) or the image-cell state (W8) should be regenerated.

## 8. Multi-node serving notes

Tensor-parallel serving of real Qwen4-35B-A3B weights across multiple nodes is currently **unverified** (only tiny loopback fixtures have been validated under TP).

## 9. Where to look next

- Distributed training flags: [multi-gpu-training.md](multi-gpu-training.md), [expert-parallel-training.md](expert-parallel-training.md), [training-optimizers.md](training-optimizers.md), [training-checkpointing.md](training-checkpointing.md).
- LittleBit 1-bit quantization for Qwen4: [littlebit/qwen4.md](littlebit/qwen4.md).
