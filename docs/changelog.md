# Changelog

All notable changes to Newt are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-13

### Added
- **ggml**: LittleBit ultra-low-bit quantization & fused Track 1 / OCP MXINT8 kernels, PQ4 MMQ & Vulkan MoE token reorder kernels, ResQAdam / ZIP-SR 4-bit AdamW / Cautious Lion & AdamW optimizers, GSQ/QuEST STE ops, NPU backend scaffolding, and CUDA/ROCm/Vulkan portability fixes.
- **core**: TCP & NCCL collectives, Tensor/Expert/Data Parallelism, ZeRO-1/2/3 sharding, durable distributed checkpointing with S3-compatible backup, native LBQAT (`llama-lbqat`), speculative decoding engines (Eagle3, DFlash, DEagle, Medusa, Sketch), diffusion/video pipelines (DiT/VAE/UNet/ControlNet/Krea2/CogVideoX/LTX-2/Wan), Chronos forecasting, and expanded model architectures (Qwen4, GLM-DSA, DeepSeek-V4, Gemma4).
- **tools**: `llama-lbqat`, `llama-tp-worker`, `llama-img-diffusion`, `llama-chronos-cli`, `llama-chronos-cat-cli`, `llama-convert`, `cogvideox-render`, speculative trainers/extractors, and extended `llama-server` training/media APIs & WebUI.
- **packaging**: Relocatable binary archives installing all 22 Newt extension shared libraries with `$ORIGIN/../lib` (Linux) and `@executable_path/../lib` (macOS) RPATHs, plus self-contained Windows x64 Vulkan builds.
- **ci & docs**: GitHub Actions PR/push CI with public-hygiene scanning (`scripts/check-public-hygiene.py`), grouped Dependabot updates, 8-target multi-platform release builds (Linux x86_64/aarch64 CPU/Vulkan/CUDA 12.6 & 12.8 with `sm_120`/Blackwell GB10 support/ROCm 6.4, macOS arm64 Metal, Windows x64 Vulkan), and GitHub Pages documentation (`https://jdziat.github.io/newt/`).
