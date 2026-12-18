# Changelog

All notable changes to Newt are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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
