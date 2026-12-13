---
hide:
  - toc
---

# Docker

Newt distributes pre-built standalone binaries on [GitHub Releases](releases.md) rather than pre-hosted container images. To run Newt inside containers, build images locally from the multi-stage Dockerfiles in [`.devops/`](https://github.com/jdziat/newt/tree/main/.devops).

## Prerequisites

- Docker Engine (with BuildKit enabled)
- A host directory for GGUF models (for example `/path/to/models`)
- For NVIDIA GPUs: [NVIDIA Container Toolkit](https://github.com/NVIDIA/nvidia-container-toolkit)
- For AMD GPUs (ROCm or Vulkan): host access to `/dev/kfd` and `/dev/dri`

## Available Dockerfiles & Build Targets

Every Dockerfile in [`.devops/`](https://github.com/jdziat/newt/tree/main/.devops) exposes three multi-stage targets:

| Target | Entrypoint / Contents |
|---|---|
| `server` | Minimal image containing `llama-server` and its shared libraries (recommended for API serving) |
| `light` | CLI image containing `llama-cli` and `llama-completion` |
| `full` | Full CLI + Python conversion & quantization toolchain (`convert_hf_to_gguf.py`, `llama-quantize`, etc.) |

Supported backend Dockerfiles:

| Backend | Dockerfile | Build Args / Notes |
|---|---|---|
| CPU (x86_64 / ARM64) | `.devops/cpu.Dockerfile` | Portable CPU-only build |
| NVIDIA CUDA | `.devops/cuda.Dockerfile` | `CUDA_VERSION=12.8.0`, `CUDA_DOCKER_ARCH` |
| AMD ROCm / HIP | `.devops/rocm.Dockerfile` | `AMDGPU_TARGETS` (`gfx1030`, `gfx1100`, `gfx1151`, `gfx1201`) |
| Vulkan (AMD / NVIDIA / Intel) | `.devops/vulkan.Dockerfile` | Cross-vendor GPU acceleration via Vulkan ICD |
| SYCL / CANN / MUSA | `.devops/intel.Dockerfile`, `cann.Dockerfile`, `musa.Dockerfile` | Vendor-specific toolkits |

## Build & Run

=== "CUDA (NVIDIA)"

    ```bash
    # Build the server image (adjust CUDA_VERSION / CUDA_DOCKER_ARCH for your GPU)
    docker build \
      --target server \
      --build-arg CUDA_VERSION=12.8.0 \
      -t newt:server-cuda \
      -f .devops/cuda.Dockerfile .

    # Serve a GGUF model on port 8080
    docker run --rm --gpus all \
      -v /path/to/models:/models:ro \
      -p 8080:8080 \
      newt:server-cuda \
      -m /models/model.gguf --host 0.0.0.0 --port 8080 -ngl 99
    ```

=== "ROCm (AMD)"

    ```bash
    # Build the ROCm server image
    docker build \
      --target server \
      -t newt:server-rocm \
      -f .devops/rocm.Dockerfile .

    # Run with AMD GPU device passthrough
    docker run --rm \
      --device=/dev/kfd --device=/dev/dri \
      --group-add video \
      -v /path/to/models:/models:ro \
      -p 8080:8080 \
      newt:server-rocm \
      -m /models/model.gguf --host 0.0.0.0 --port 8080 -ngl 99
    ```

=== "Vulkan"

    ```bash
    # Build the Vulkan server image
    docker build \
      --target server \
      -t newt:server-vulkan \
      -f .devops/vulkan.Dockerfile .

    # Run with DRI render node passthrough
    docker run --rm \
      --device=/dev/dri \
      -v /path/to/models:/models:ro \
      -p 8080:8080 \
      newt:server-vulkan \
      -m /models/model.gguf --host 0.0.0.0 --port 8080 -ngl 99
    ```

=== "CPU Only"

    ```bash
    # Build the CPU server or CLI image
    docker build --target server -t newt:server-cpu -f .devops/cpu.Dockerfile .
    docker build --target light  -t newt:light-cpu  -f .devops/cpu.Dockerfile .

    # Serve over HTTP
    docker run --rm \
      -v /path/to/models:/models:ro \
      -p 8080:8080 \
      newt:server-cpu \
      -m /models/model.gguf --host 0.0.0.0 --port 8080

    # Or run a one-shot CLI completion
    docker run --rm \
      -v /path/to/models:/models:ro \
      newt:light-cpu \
      -m /models/model.gguf -p "Summarize LittleBit quantization in two sentences:" -n 128
    ```

## Tips

- **Prefer standalone release archives on bare metal**: Newt's [Linux & macOS release tarballs](releases.md) bundle all core and extension shared libraries with relocatable `$ORIGIN/../lib` RPATHs, so they run directly on cloud GPUs (such as Vast.ai or DGX Spark) without Docker overhead.
- **Persistent model cache**: Mount a host cache directory (`-v ~/.cache/llama.cpp:/root/.cache/llama.cpp`) when downloading models directly from Hugging Face inside a container.
