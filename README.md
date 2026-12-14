# Newt

[![CI](https://github.com/jdziat/newt/actions/workflows/ci.yml/badge.svg)](https://github.com/jdziat/newt/actions/workflows/ci.yml)
[![Docs](https://github.com/jdziat/newt/actions/workflows/pages.yml/badge.svg)](https://jdziat.github.io/newt/)
[![Release](https://img.shields.io/github/v/release/jdziat/newt)](https://github.com/jdziat/newt/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Documentation:** [https://jdziat.github.io/newt/](https://jdziat.github.io/newt/) · **Releases:** [GitHub Releases](https://github.com/jdziat/newt/releases)

**Newt** is an upstream-compatible fork of [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) that extends the core C/C++ inference engine with ultra-low-bit quantization and QAT, distributed multi-node inference and native training, speculative decoding toolchains, GPU backend optimizations, and multimodal diffusion & time-series engines.

Newt preserves upstream `libllama` APIs, `llama-*` binary names, and CMake targets so existing tooling works out of the box and upstream `llama.cpp` updates remain cleanly mergeable.

## Key Enhancements over Upstream `llama.cpp`

### Ultra-Low-Bit Quantization & QAT (LittleBit)
- **LittleBit & Track 1 kernels**: fused primary+residual kernels, compact schedules, cross-expert shared basis, and OCP MXINT8 (`G=32`) popcount paths across CPU, CUDA, ROCm/HIP, and Vulkan.
- **Native QAT toolchain (`llama-lbqat`)**: whitened Dual-SVID initialization, chunked JSD/skew-KL divergences, GSQ binary annealing, QuEST/FWHT rotations, per-expert RCO bit-allocation, and GGUF repackers (`docs/littlebit/`).

### GPU Backend Optimizations & Architectures
- **CUDA / Vulkan / ROCm / NPU**: Vulkan MoE token reordering & mixed KV cache, PQ4 MMQ kernels, FlashAttention backward & argsort/top-k correctness fixes, HIP portability fixes, and NPU backend scaffolding.
- **Extended model coverage**: Qwen4 (dense, MoE, PLE, vision, MTP), GLM-DSA, DeepSeek-V4, Gemma4 (ISWA/audio), and extended GGUF converters.

### Distributed Collectives, Multi-Node Serving & Native Training
- **Collectives & Parallelism**: TCP and NCCL collectives with ring/star/mesh topologies, Tensor Parallelism (`llama-tp-worker`), Expert Parallelism (EP), and Data Parallelism (DP).
- **Native training & optimizers**: ZeRO-1/2/3 sharding, durable distributed checkpointing with S3-compatible object storage backup, ResQAdam, ZIP-SR 4-bit AdamW, Cautious AdamW/Lion (8-bit/4-bit), and server-managed training jobs (`docs/multi-gpu-training.md`, `docs/training-optimizers.md`, `docs/training-checkpointing.md`).

### Speculative Decoding Toolchain
- End-to-end feature extraction, calibration, and training tools for **Eagle3** (`eagle3-extract`, `eagle3-train`), **DFlash** (`dflash-train`), **DEagle** (`deagle-train`), **Medusa** (`medusa-train`), and **Sketch** (`sketch-extract`, `sketch-train`).

### Diffusion, Video & Time-Series Engines
- Native GGML image & video diffusion (`llama-img-diffusion`, `cogvideox-render`) supporting DiT, UNet, VAE, ControlNet, PhotoMaker, TAESD, Flux, SD3, Krea2, Wan, CogVideoX, and LTX-2/2.5 (`docs/krea2.md`, `docs/ltx25-training-jobs.md`).
- Native **Chronos** time-series forecasting (`llama-chronos-cli`, `llama-chronos-cat-cli`) and extended `llama-server` REST API & WebUI.

## Quick Start

### Pre-built Releases
Download platform archives (`newt-vX.Y.Z-<platform>.tar.gz` / `.zip`) and `SHA256SUMS.txt` from the [GitHub Releases](https://github.com/jdziat/newt/releases) page:
- Linux x86_64 (CPU + Vulkan, CUDA 12.6 / 12.8, ROCm/HIP)
- Linux aarch64 (CPU, CUDA 12.8)
- macOS arm64 (Apple Silicon Metal)
- Windows x64 (CPU + Vulkan)

### Build from Source

```sh
# CPU build (Linux / macOS)
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# CUDA
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
cmake --build build -j

# Vulkan
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON
cmake --build build -j

# ROCm / HIP
HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" \
  cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON
cmake --build build -j
```

### Run

```sh
# Interactive TUI (discover models, check GPU/RAM fit, repair GGUFs, chat, serve)
./build/bin/newt

# Ollama-style CLI shortcuts
./build/bin/newt ls
./build/bin/newt pull qwen3
./build/bin/newt run qwen3
./build/bin/newt check ./model.gguf --exact
./build/bin/newt repair ./broken.gguf --chat-template auto
./build/bin/newt serve qwen3 --port 8080

# Direct llama-* binaries remain fully upstream-compatible
./build/bin/llama-cli -m model.gguf
./build/bin/llama-server -m model.gguf --port 8080
```

## Testing & Verification

```sh
# Run unit test suite
ctest --test-dir build --output-on-failure -j \
  -R "^(test-chat|test-gguf|test-littlebit|test-lbqat|test-opt-optimizers|test-tp-(guards|comm|reduce)|test-dflash2|test-dit|test-ltx2-geometry|test-lr-schedule|test-s3-backup)$"

# Run public-hygiene check
python3 scripts/check-public-hygiene.py
```

## Upstream Attribution & License

Newt is forked from [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) at commit `2634ed207` and licensed under the [MIT License](LICENSE). See [AUTHORS](AUTHORS) and [docs/build.md](docs/build.md) for upstream credits and detailed build options.
