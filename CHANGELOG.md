# Changelog

All notable changes to Newt are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.1.0] - 2026-12-19

### Added
- **Upstream `llama.cpp` Sync (`6e5718293`)**:
  - Synced full upstream `ggml-org/llama.cpp` through `6e5718293` while preserving all Newt quantization (LittleBit, QTIP, FLUTE, NestQuant, Tucker, FlatQuant, BitCos, TurboQuant-QJL), MoE, speculative decoding, distributed TP/EP/ZeRO training, diffusion/video/Chronos, and `newt` CLI/TUI subsystems.
  - Absorbed upstream model architectures, PEG/auto chat parsers (`common/parsers/`), Jinja engine improvements, unified `llama_process`/`llama_batch_ext` APIs, FlashAttention sparse/dequant-KV/tensor paths, Vulkan MoE fusions, and Metal 4 tensor kernels.

### Fixed
- **Apple Silicon Metal 4**:
  - Switched `littlebit_buft` weight buffer selection in `src/llama-model.cpp` to `GGML_OP_CPY` so QTIP, FLUTE, NestQuant, and LittleBit `F16` scale/weight tensors stay on `MTL0` instead of falling back to `CPU_Mapped` under upstream's tightened `GGML_OP_MUL` type check.
  - Made `ggml_graph_optimize` custom packing shape-independent (removing `ggml_is_empty` checks), fixing `rollback_bound` reallocations on `clover_moe`, `deepseek4`, `qwen35moe`, and `qwen4exp`.
  - Fixed `MUL_MAT_PREC_SRC1_BF16` (skip FP16-`src1` skinny NAX GEMM when `GGML_PREC_BF16` is requested), `FLASH_ATTN_EXT` quantized KV strides (`ns10`/`ns20`) in `ggml_metal_library_get_pipeline_flash_attn_ext_tensor_f16`, `kernel_mul_mv_q{4,6}_K_f32_add` function constants, `rope_yarn_fwd` function constants, and view-use-count hazard tracking in `encode_impl`.
- **NVIDIA CUDA & AMD ROCm HIP**:
  - Replaced an `nvcc 12.8`-miscompiled shift loop in `flash_attn_mask_to_sparse_indices` (`ggml/src/ggml-cuda/fattn.cu`) with a `uint32_t` OR-reduction, guarded `KV_min` bounds in `fattn-mma-f16.cuh`, and fixed `ARGMAX` `-INFINITY`/strides (`argmax.cu`).
  - Added `GGML_USE_HIP` `N`-chunking (`max_hip_n_chunk = 524288`) in `ggml_cuda_mul_mat_cublas` to prevent rocBLAS/hipBLASLt 16-bit grid dimension overflow for very large `N` (`2105344`).
- **AMD Vulkan & CPU**:
  - Fixed `GLU_SWIGLU_LIMIT` (6) vs `GLU_SWIGLU_CLAMP` (7) enum alignment in `mul_mat_vec_moe.comp` and added an `F32` destination guard in `ggml_vk_moe_tensors_ok` to prevent 4-byte float writes into `BF16` MoE destination tensors.
  - Delegated CPU `GGML_GLU_OP_SWIGLU_LIMIT` to `ggml_compute_forward_swiglu_clamp` for full `F32`/`F16`/`BF16` support.
- **Core, Speculative Decoding & Server**:
  - Restored `slot.state = SLOT_STATE_DONE_PROMPT` in `tools/server/server-context.cpp`, fixed `inkling2-mini` `get_k_rot()`/`get_v_rot()` sizing, fixed `zaya` concurrent `-np >= 2` `build_rs` gathered state, and fixed Newt `qwen4exp` + `--mtp-only` speculative drafting (`supports_rs_rollback()`, zero-hidden probe init, and `n_max` clamping in `common_speculative_state`).

## [1.0.0] - 2026-12-18

### Added
- **ZAYA v10 Inference — FR-Spec 32k, Zero-Compute Skip Expert & 6-bit/8-bit FLUTE/QTIP (#29)**:
  - **FR-Spec 32k vocabulary mapping (`diff_vocab_map`)**: GGUF tensor/arch/model loader support, on-device GPU mapping (`vocab_map_f32`, `w1_trimmed`, mask-token OOV fallback), `LLAMA_ZAYA_DIFF_SURV_MIN`, CPU shortlisted rollout (`zaya_draft_cpu_rollout`), and Adaptive Draft Length (`LLAMA_ZAYA_DIFF_ADL`) with zero-accept feedback in `common/speculative.cpp`.
  - **Zero-compute skip expert (`-1` sentinel)**: `LLAMA_ZAYA_SKIP_BIAS` and guarded `can_zero_compute_skip`, extended CUDA/HIP `Pattern 5-TopK1` and `k_zaya_router_mlp_topk1_f32` to fuse both 24-node zero-compute skip (`-1`) and 22-node clamped skip router subgraphs, plus `e < 0 || e >= n_expert` guards across CPU, CUDA/HIP, Metal, and Vulkan.
  - **6-bit & 8-bit FLUTE and `R=6,8` QTIP**: Full tensor loading, ggml validation, and multi-backend compute support across CPU, CUDA/HIP (`nqf_flute_{6,8}bit_gemm_kernel`, `nqf_qtip_mul_mat{_id}_r68_kernel`, MoE prefill), Metal, and Vulkan, with expanded unit tests covering `bits=2,4,6,8`, `R=2,4,6,8`, MoE fusion, and negative skip-expert sentinels.
- **ZAYA GPU Kernel Overhaul (#27)**:
  - Vectorized `uint2` FLUTE 4-bit decode, RDNA3/4 WMMA grouped prefill, wave-coalesced QTIP `R=4` decode, SVDQuant L2 fusion, and FlatQuant online Kronecker kernels across CUDA/ROCm HIP (up to `4,909 t/s` pp512 and `158–174 t/s` tg128 on RDNA4).
- **Consumer & Workstation CPU Overhaul for ZAYA (#23, #24, #25, #26, #30)**:
  - **6-bit & 8-bit FLUTE and `R=6,8` QTIP CPU SIMD (#30)**: AVX-512 zero-gather 4-ZMM `vpermt2ps` FLUTE 6-bit kernels, AVX2+FMA 6-bit/8-bit FLUTE and `R=6,8` QTIP kernels (decode, multi-token `K_TOK=2..8`, and tiled prefill) across standalone and fused MoE paths — delivering ~10× faster CPU decode on `flute_6b` (`4.7 → 47–48 t/s` on 16 threads, `37.4 t/s` on 8 threads; `43.2 / 26.4 t/s` on pure AVX2) and 2.2–2.6× faster CPU decode on `qtip_6b` (`14.8 → 31.8–38.4 t/s`).
  - **4-bit & 2-bit CPU SIMD + Fused MoE (#23, #24, #25, #26)**: AVX-512 and AVX2 `pshufb` FLUTE4, 2×256-bit QTIP4, QTIP2 `R=2` SIMD, register-tiled prefill (`nqf_cpu_run_tiled_rows_simd`), weighted MoE thread partitioning, FlatQuant CPU acceleration, and fused CPU MoE Gate+Up+SwiGLU and overlay ops.
  - **CPU speculative decoding guardrails (#24)**: Auto-disables `--spec-type zaya_diff` on CPU by default (override via `LLAMA_ZAYA_DIFF_ALLOW_CPU=1`) and adds top-K Markov shortlist rollout.
- **CI & Review Automation (#28)**:
  - Added `.nitpick.yaml`, nitpick review/autofix/fix/learn/respond workflows, Conventional Commits policy workflow, and C++ build-skip rules for docs/CI-only PRs.

### Fixed
- **Jinja2 & Chat/Tool-Calling Compatibility**:
  - Supported `**kwargs` unpacking, `dict()` builtin, chained comparisons, and `tojson(sort_keys=true)` in `common/jinja/` so DeepSeek-V4.1-Flash-1214 and other modern HuggingFace chat templates render cleanly with `--jinja`.
  - Enabled DeepSeek-V4.1-Flash `<｜DSML｜ calls>` tool recognition in `llama-server`, tightened V4.1 CSA2 batched `sh.index_k`/`comp_n_max` handling, deduplicated `LLM_TENSOR_INDEXER_K_NORM`, and polled GPU bridge errors in CPU TP callbacks.
  - Added full Inkling-2 (`COMMON_CHAT_FORMAT_INKLING2`) channel parsing (`<|content_thinking|>`/`<|content_text|>`/`<|content_invoke_tool_json|>`), tool-calling grammars, multi-turn tool args, `--reasoning-budget 0` hard-masking, and `inkling2_loop` prefix reuse.
  - Normalized Qwen4 `reasoning_effort` aliases (`thinking.type`/`reasoning.enabled`, `medium → low`), defaulted `parallel_tool_calls` to `true` per OpenAI spec, enforced `parallel_tool_calls` across XML, Granite, Seed-OSS, DeepSeek, and Qwen4 grammars, and supported OpenAI named-function `tool_choice` objects.
- **Backend, Server & Quantization Hardening**:
  - Hardened Metal `kernel_mul_mm_id_map0` against duplicate-expert slot-index overflow and updated `test-nestquant-flute-ggml` to generate distinct Top-K expert IDs (fixing Metal 4 Skinny-M NAX verification on Apple M5 Pro).
  - Fixed multi-slot (`-np >= 2`) speculative rollback failures for ZAYA, Inkling-2-Loop, and Qwen3.5 MoE by mapping single-slab fallback to row `size` for all cells, wiring per-cell snapshot slabs via `get_spec_row_base_for_cell(kv_head)`, and clearing pending `zaya_sf` drafts during concurrent multi-slot steps.
  - Fixed a use-after-free SIGSEGV in `llm_graph_input_inkling::can_reuse` by refreshing `mctx_base`/`mctx_swa` from `params.mctx` on cached graph reuse.
  - Marked batched `GGML_OP_BITCOS_MUL_MAT_ID` as pool-allocating for safe CUDA/HIP graph capture.
  - Handled `ncclInProgress` on non-blocking NCCL launches and polled before `cudaStreamQuery`.
  - Fixed radix prefix-cache KV-only leaf eviction, CPU tiny-serial op barrier safety, `qda_winq.py` quantile linear interpolation, and DeepSeek-V4.1-Flash generation prompt handling.
  - Guarded fused CPU MoE matchers against partial input/output buffer overlap (#26).
  - Skipped `llamafile_sgemm` barriers when `nth == 1` for tiny-serial determinism (#23).
  - Hardened `newt` CLI/TUI durability, process management, ZAYA CPU defaults, and resolved deep-review correctness, concurrency, and safety findings across core, backends, and server (#23).

## [0.2.0] - 2026-12-17

### Added
- **GPU MoE Decode/Prefill Kernels & Runtime Compression (#19)**:
  - **MonoMoE**: Fused Gate+Up+SwiGLU and Down+Weighted-Sum MoE decode kernels across CUDA, ROCm HIP, and Apple Metal 4.
  - **Dynamic MoE-Skip**: Training-free Top-P and Beta expert skipping with sentinel `exp_id == -1` zeroing across CPU/CUDA/HIP/Metal and portable `ggml_backend_reg_get_proc_address` GPU config propagation.
  - **Blackwell NVFP4 MoE, RDNA3/4 WMMA QTIP/FLUTE Prefill & Overlapped MoE-TP**: W4A16 NVFP4 MoE kernels (`nvfp4-moe`), ScaleSearch NVFP4 runtime, RDNA3/4 WMMA grouped QTIP `R=4` and FLUTE 4-bit prefill (preserving Tucker `add_ext` / CSR / SE bypass), and ring/direct overlapped MoE tensor-parallel reduction.
  - **Persistent MoE-Block Megakernel, Blackwell PDL & Metal 4 Skinny-M NAX**: Single-pass MoE decode megakernel with context-owned per-stream scratchpad, Metal 4 Skinny-M NAX (`n_tok = 4..32`), and TurboQuant-QJL + DuoAttention/ShadowKV runtimes.
- **Long-Context KV Attention, Serving Cache & Async Speculative Decoding (#20)**:
  - **GPU-Native FA-TurboQuant-QJL, DuoAttention & RDNA3.5 D=256 WMMA**: Fused 2/3-bit TurboQuant+QJL FlashAttention decode with in-kernel DuoAttention streaming/retrieval dispatch and RDNA3/3.5/4 D=256 split-WMMA prefill.
  - **SinkState, Hybrid RadixGraph+SuffixReplay & ST-MoE/MoE-SpeQ Prefetch**: Online low-rank recurrent state compression, 256-token hybrid radix prefix cache with SuffixReplay, and cross-layer ST-MoE + speculative draft lookahead prefetch for DynaExq.
  - **PEARL Async Overlap, P-EAGLE Parallel Drafting & ZAYA1.5 Single-Forward**: Lossless greedy/stochastic PEARL async draft-verify overlap, P-EAGLE single-pass parallel block drafting, and cached single-shot ZAYA1.5 probability rollout graphs (`--spec-type pearl|peagle`).
- **Quantization Training Pipelines & DeepSeek-V4.1-Flash-1214 (#21)**:
  - **TD-MoE, FlatQuant+OSTQuant, ScaleSearch NVFP4 & QDA+WinQ**: 3D cross-expert Tucker MoE linear (`tdmoe`), online Kronecker affine outlier flattening (`flatquant`/`ost`), and training/quantization pipelines (`scripts/littlebit/{td_moe,flatquant,nvfp4_scalesearch,qda_winq}.py`).
  - **DeepSeek-V4.1-Flash-1214 (`deepseek4`)**: Full architecture support for CSA2, pipelined mHC, Engram memory layers, QTIP/FLUTE tensor-parallel sharding, `convert_hf_to_gguf.py` conversion, Jinja chat template (`deepseek-ai-DeepSeek-V4.1-Flash.jinja`), and parity tests.
- **newt TUI & CLI (`tools/newt/`)**: Zero-dependency 5-tab TrueColor interactive TUI (**Models**, **Chat**, **Discover**, **Doctor**, **Ops**) with live streaming chat, `Ctrl+K` Command Palette, 4 persistent themes (`emerald`, `midnight`, `amber`, `mono`), non-destructive GGUF v2/v3 inspection & repair, hardware fit scoring (`--exact`, `--scan-weights`), `newt doctor`, `newt rm`, `newt bench`, managed `llama-server` lifecycle, and double-`Ctrl+C` exit guard (#7, #12, #16).
- **Inkling-2-Loop (`inkling2_loop`)**: Full recurrent-loop architecture support with BITCOS + LittleBit sparse CSR + F16 Super-Expert MoE, RDNA4 WMMA grouped BITCOS GEMMs, branchless `__constant__` LUT decode, fused MoE Gate+Up+Softcapped SwiGLU, fused Block/Message Attention Residuals, fused MessageGate M1+M2, GQA-3 Split-KV bs=1 Flash-Attention decode, fused Q/Rel/K/V prep & MoE weighted-sum ShortConv, and lossless ShortConv + ISWA speculative rollback (#9, #17).
- **ZAYA1.5 (`zaya`)**: CCA + MoE architecture, TQ1_58/QTIP (`QTIP2B`, `QTIP4B`)/FLUTE (`FLUTE4B` + SVDQuant) + SpQR/KBVQ + Super-Expert kernels, FP16 Tensor Core prefill GEMMs and fused MoE Gate+Up+SwiGLU / Down+Weighted+Residual decode kernels for both QTIP 4-bit (`R=4`) and FLUTE 4-bit (13.9× prefill and 2.3× decode speedup on RDNA4), native `<zyphra_tool_call>` XML tool-call parsing & grammar support (`COMMON_CHAT_FORMAT_ZAYA_XML`), `--think-branch-penalty` defaults in `newt`, native Single-Forward diffusion self-speculation with auto-adaptive controller, and fused CUDA/HIP/Metal/Vulkan kernels (#8, #13, #14, #18).
- **Qwen4 / QTIP / NestQuant / FLUTE / Tucker 3D/4D & Multi-Backend Kernels**: 3D cross-expert and 4D cross-layer Tucker MoE compression overlays (`scripts/littlebit/tucker_moe.py`, GGUF loader + `tucker_group.{g}` + joint Gate+Up `ffn_gu_exps` shared `U_in`, offline scale folding, real `Q8_0` factor export, single-pass `GGML_OP_TUCKER_CONTRACT` Mode 0/1 kernels across CPU, CUDA, ROCm HIP, Metal, and Vulkan, fused FLUTE/QTIP+CSR+bias+Tucker+SE+SwiGLU single-kernel dispatch, and hoisted `ffn_down` `U_out` weighted sum — delivering up to 5.07× CUDA / 3.12× Metal / 2.71× Vulkan / 2.70× ROCm prefill and 2.31× ROCm / 1.89× CUDA decode speedups), sub-group QTIP `R=2`/`R=4`, FLUTE `4b` prefill/decode fusions, single-stream KDA conv & zero-copy in-place state writes, Q8_0 Hyper-Connection projections, 11-node MoE+Shared-Expert+HC combine fusion, per-slot recurrent speculative snapshot ring, Blackwell ITS subwarp mask fix, Wave64 Top-K MoE fix, DynaExq, Metal 4 NAX fusions, and full CUDA/HIP/Vulkan shader parity (#9, #13, #15, #18).
- **Reasoning & CLI UX**: Positive `--reasoning-budget N` token caps, proper `<think>` / `</think>` termination in content-only templates and `llama-cli`, and graceful Ctrl+C shutdown (#10, #12, #16).

### Fixed
- Fixed `newt bench` to forward `-ot per_layer_token_embd.weight=CPU` when PLE CPU offload is required, forward `-t` for CPU/partial offload, surface diagnostic stderr lines on failure, and harden JSON array parsing (#22).
- Prevented `0/0` NaN device-split crashes when a GPU reports 0 free VRAM (#11).
- Fixed cross-token and cross-block `ggml_gallocr` buffer-aliasing races in `ggml_cuda_op_moe_weighted_sum` and `k_inkling_relpos_sink_softmax_f32`, plus `grid.x == 0` crashes in `ggml_cuda_mul_mat_id` when Super-Expert routing has zero active slots (#17).
- Fixed multi-sequence (`-np > 1` / `llama-server` default) `GGML_ASSERT(ggml_is_contiguous(a))` crash in `src/models/zaya.cpp` CCA convolution reshape (#18).
- Resolved all npm/WebUI, Python, and GitHub Actions Dependabot security advisories and upgraded WebUI to SvelteKit 3 / Vite 8 / Vitest 4 (#6).
- Added include guard to `ggml/src/ggml-vulkan/vulkan-shaders/rte.glsl` to prevent duplicate `RoundingModeRTE` SPIR-V execution modes with Vulkan SDK 1.4+ `glslc`.
- Fixed Vulkan RDNA4 (`gfx1201`) RADV ACO `flute_lut_mul_mat.comp` `bits=2` GPU hang/corruption (removed aliased `binding=3` SSBO view and moved `barrier()` ahead of early returns) and zero-filled `mul_mat_id` dst for `GGML_OP_SUPER_EXPERT_ROUTE` `-1` skipped slots to eliminate unfused SE blend NaNs (#18).
- Added dedicated **ROCm 7.2** release archives alongside **ROCm 6.4**, statically linked OpenSSL on macOS release binaries for zero-Homebrew relocatability, fixed container git metadata (`safe.directory`), and added Windows packaged-archive smoke tests.

## [0.1.0] - 2026-12-13

### Added
- **ggml**: LittleBit ultra-low-bit quantization & fused Track 1 / OCP MXINT8 kernels, PQ4 MMQ & Vulkan MoE token reorder kernels, ResQAdam / ZIP-SR 4-bit AdamW / Cautious Lion & AdamW optimizers, GSQ/QuEST STE ops, NPU backend scaffolding, and CUDA/ROCm/Vulkan portability fixes.
- **core**: TCP & NCCL collectives, Tensor/Expert/Data Parallelism, ZeRO-1/2/3 sharding, durable distributed checkpointing with S3-compatible backup, native LBQAT (`llama-lbqat`), speculative decoding engines (Eagle3, DFlash, DEagle, Medusa, Sketch), diffusion/video pipelines (DiT/VAE/UNet/ControlNet/Krea2/CogVideoX/LTX-2/Wan), Chronos forecasting, and expanded model architectures (Qwen4, GLM-DSA, DeepSeek-V4, Gemma4).
- **tools**: `llama-lbqat`, `llama-tp-worker`, `llama-img-diffusion`, `llama-chronos-cli`, `llama-chronos-cat-cli`, `llama-convert`, `cogvideox-render`, speculative trainers/extractors, and extended `llama-server` training/media APIs & WebUI.
- **packaging**: Relocatable binary archives installing all 22 Newt extension shared libraries with `$ORIGIN/../lib` (Linux) and `@executable_path/../lib` (macOS) RPATHs, plus self-contained Windows x64 Vulkan builds.
- **ci & docs**: GitHub Actions PR/push CI with public-hygiene scanning (`scripts/check-public-hygiene.py`), grouped Dependabot updates, 8-target multi-platform release builds (Linux x86_64/aarch64 CPU/Vulkan/CUDA 12.6 & 12.8 with `sm_120`/Blackwell GB10 support/ROCm 6.4, macOS arm64 Metal, Windows x64 Vulkan), and GitHub Pages documentation (`https://jdziat.github.io/newt/`).
