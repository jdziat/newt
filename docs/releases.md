---
hide:
  - toc
---

# Releases & Installation

Pre-built binaries and `SHA256SUMS.txt` checksums are published on [GitHub Releases](https://github.com/jdziat/newt/releases) for every `v*` tag. The matrix below refreshes automatically from the latest GitHub Release.

## Release Matrix (<span data-release-tag>v0.2.0</span>)

<div class="newt-table-wrap">
  <table class="newt-table">
    <thead>
      <tr>
        <th>Platform</th>
        <th>Backend</th>
        <th>GPU &amp; Target Coverage</th>
        <th>Archive</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td class="newt-table__platform">Linux x86_64</td>
        <td><span class="newt-badge">CUDA 12.8</span></td>
        <td class="newt-table__target">NVIDIA Turing&ndash;Blackwell <span class="newt-table__arch">sm_75&ndash;120</span></td>
        <td><span class="newt-table__archive"><a class="newt-dl-link" data-release-asset="linux-x86_64-cuda12.8.tar.gz" href="https://github.com/jdziat/newt/releases/latest/download/newt-v0.2.0-linux-x86_64-cuda12.8.tar.gz"><span data-asset-name>newt-v0.2.0-linux-x86_64-cuda12.8.tar.gz</span> &darr;</a><span class="newt-asset-size" data-asset-size hidden></span></span></td>
      </tr>
      <tr>
        <td class="newt-table__platform">Linux x86_64</td>
        <td><span class="newt-badge">CUDA 12.6</span></td>
        <td class="newt-table__target">NVIDIA Turing&ndash;Hopper <span class="newt-table__arch">sm_75&ndash;90</span></td>
        <td><span class="newt-table__archive"><a class="newt-dl-link" data-release-asset="linux-x86_64-cuda12.6.tar.gz" href="https://github.com/jdziat/newt/releases/latest/download/newt-v0.2.0-linux-x86_64-cuda12.6.tar.gz"><span data-asset-name>newt-v0.2.0-linux-x86_64-cuda12.6.tar.gz</span> &darr;</a><span class="newt-asset-size" data-asset-size hidden></span></span></td>
      </tr>
      <tr>
        <td class="newt-table__platform">Linux ARM64</td>
        <td><span class="newt-badge">CUDA 12.8</span></td>
        <td class="newt-table__target">NVIDIA Grace / DGX Spark <span class="newt-table__arch">sm_100, sm_120</span></td>
        <td><span class="newt-table__archive"><a class="newt-dl-link" data-release-asset="linux-aarch64-cuda12.8.tar.gz" href="https://github.com/jdziat/newt/releases/latest/download/newt-v0.2.0-linux-aarch64-cuda12.8.tar.gz"><span data-asset-name>newt-v0.2.0-linux-aarch64-cuda12.8.tar.gz</span> &darr;</a><span class="newt-asset-size" data-asset-size hidden></span></span></td>
      </tr>
      <tr>
        <td class="newt-table__platform">Linux x86_64</td>
        <td><span class="newt-badge">ROCm 7.2</span></td>
        <td class="newt-table__target">AMD RDNA 2&ndash;4 &amp; Strix Halo <span class="newt-table__arch">gfx1030&ndash;1201</span></td>
        <td><span class="newt-table__archive"><a class="newt-dl-link" data-release-asset="linux-x86_64-rocm7.2.tar.gz" href="https://github.com/jdziat/newt/releases/latest/download/newt-v0.2.0-linux-x86_64-rocm7.2.tar.gz"><span data-asset-name>newt-v0.2.0-linux-x86_64-rocm7.2.tar.gz</span> &darr;</a><span class="newt-asset-size" data-asset-size hidden></span></span></td>
      </tr>
      <tr>
        <td class="newt-table__platform">Linux x86_64</td>
        <td><span class="newt-badge">ROCm 6.4</span></td>
        <td class="newt-table__target">AMD RDNA 2&ndash;4 &amp; Strix Halo <span class="newt-table__arch">gfx1030&ndash;1201</span></td>
        <td><span class="newt-table__archive"><a class="newt-dl-link" data-release-asset="linux-x86_64-rocm6.4.tar.gz" href="https://github.com/jdziat/newt/releases/latest/download/newt-v0.2.0-linux-x86_64-rocm6.4.tar.gz"><span data-asset-name>newt-v0.2.0-linux-x86_64-rocm6.4.tar.gz</span> &darr;</a><span class="newt-asset-size" data-asset-size hidden></span></span></td>
      </tr>
      <tr>
        <td class="newt-table__platform">Linux x86_64</td>
        <td><span class="newt-badge">Vulkan</span></td>
        <td class="newt-table__target">AMD, NVIDIA &amp; Intel GPUs + CPU</td>
        <td><span class="newt-table__archive"><a class="newt-dl-link" data-release-asset="linux-x86_64-vulkan.tar.gz" href="https://github.com/jdziat/newt/releases/latest/download/newt-v0.2.0-linux-x86_64-vulkan.tar.gz"><span data-asset-name>newt-v0.2.0-linux-x86_64-vulkan.tar.gz</span> &darr;</a><span class="newt-asset-size" data-asset-size hidden></span></span></td>
      </tr>
      <tr>
        <td class="newt-table__platform">Linux ARM64</td>
        <td><span class="newt-badge">CPU NEON</span></td>
        <td class="newt-table__target">ARM64 servers &amp; workstations</td>
        <td><span class="newt-table__archive"><a class="newt-dl-link" data-release-asset="linux-aarch64-cpu.tar.gz" href="https://github.com/jdziat/newt/releases/latest/download/newt-v0.2.0-linux-aarch64-cpu.tar.gz"><span data-asset-name>newt-v0.2.0-linux-aarch64-cpu.tar.gz</span> &darr;</a><span class="newt-asset-size" data-asset-size hidden></span></span></td>
      </tr>
      <tr>
        <td class="newt-table__platform">macOS ARM64</td>
        <td><span class="newt-badge">Metal</span></td>
        <td class="newt-table__target">Apple Silicon M1&ndash;M5</td>
        <td><span class="newt-table__archive"><a class="newt-dl-link" data-release-asset="macos-arm64-metal.tar.gz" href="https://github.com/jdziat/newt/releases/latest/download/newt-v0.2.0-macos-arm64-metal.tar.gz"><span data-asset-name>newt-v0.2.0-macos-arm64-metal.tar.gz</span> &darr;</a><span class="newt-asset-size" data-asset-size hidden></span></span></td>
      </tr>
      <tr>
        <td class="newt-table__platform">Windows x86_64</td>
        <td><span class="newt-badge">Vulkan</span></td>
        <td class="newt-table__target">Self-contained <code>bin/*.exe</code> + <code>*.dll</code></td>
        <td><span class="newt-table__archive"><a class="newt-dl-link" data-release-asset="windows-x64-vulkan.zip" href="https://github.com/jdziat/newt/releases/latest/download/newt-v0.2.0-windows-x64-vulkan.zip"><span data-asset-name>newt-v0.2.0-windows-x64-vulkan.zip</span> &darr;</a><span class="newt-asset-size" data-asset-size hidden></span></span></td>
      </tr>
    </tbody>
  </table>
</div>

## Verify Checksums

Every release ships with [`SHA256SUMS.txt`](https://github.com/jdziat/newt/releases/latest/download/SHA256SUMS.txt){ data-release-sha256 }:

```bash
curl -fLO https://github.com/jdziat/newt/releases/latest/download/SHA256SUMS.txt
sha256sum --ignore-missing -c SHA256SUMS.txt
```

## Relocatable Installation (No `LD_LIBRARY_PATH` Needed)

All Linux and macOS archives bundle every core and Newt extension shared library in `lib/` (`libllama`, `libggml*`, `libmtmd`, `libllama-diffusion`, `libllama-video-diffusion`, `libllama-ltx2`, `libllama-chronos`, `libllama-eagle3`, `libllama-dflash`, `libllama-deagle`, `libllama-medusa`, `libllama-mtp`, etc.) with relocatable RPATHs (`$ORIGIN/../lib` on Linux, `@executable_path/../lib` on macOS):

```bash
mkdir -p newt
tar xzf newt-v0.2.0-linux-x86_64-cuda12.8.tar.gz -C newt
./newt/bin/newt doctor
./newt/bin/newt
```

## End-to-End Validated Benchmarks

Measured directly on clean Ubuntu 24.04 Vast.ai GPU hosts using unmodified release tarballs with `LD_LIBRARY_PATH` unset (`qwen2.5-0.5b-instruct-q4_k_m.gguf`, `-ngl 99`):

| Hardware | Archive | Compute | `pp128` | `tg64` | Server API |
|---|---|---:|---:|---:|---|
| NVIDIA GB10 (DGX Spark, ARM64) | `linux-aarch64-cuda12.8` | `sm_121` | **10,638.62 t/s** | **366.27 t/s** | `/health`, `/v1/models`, `/v1/chat/completions` OK |
| NVIDIA RTX 3060 (x86_64) | `linux-x86_64-cuda12.8` | `sm_86` | **6,526.88 t/s** | **330.36 t/s** | `/health`, `/v1/models`, `/v1/chat/completions` OK |

## Runtime Dependencies

- **Linux CUDA**: NVIDIA driver compatible with CUDA 12.6+ / 12.8+ and standard OS packages (`libgomp1`, `libcurl4`, `libssl3`).
- **Linux ROCm**: ROCm 7.2 runtime (`linux-x86_64-rocm7.2`) or ROCm 6.4 runtime (`linux-x86_64-rocm6.4`) with `rocblas` and `hipblas`.
- **Linux Vulkan**: Vulkan loader + vendor ICD (`libvulkan1`).
- **macOS / Windows**: Self-contained (Windows Vulkan requires a current Vulkan GPU driver).

## Included Binaries

- **Interactive TUI & Manager**: `newt` ([TUI & CLI Guide](tui.md))
- **Inference & Serving**: `llama-cli`, `llama-server`, `llama-completion`, `llama-bench`, `llama-batched-bench`, `llama-perplexity`, `llama-tokenize`, `llama-mtmd-cli`, `llama-tts`
- **Quantization & Conversion**: `llama-quantize`, `llama-imatrix`, `llama-gguf-split`, `llama-fit-params`, `llama-lbqat`, `convert_hf_to_gguf.py`
- **Distributed & Speculative**: `llama-tp-worker`, `llama-tp-latency`, `eagle3-extract`, `eagle3-train`, `dflash-train`, `deagle-train`, `medusa-train`, `sketch-extract`, `sketch-train` (POSIX)
- **Diffusion, Video & Time-Series**: `llama-img-diffusion`, `cogvideox-render`, `llama-chronos-cli`, `llama-chronos-cat-cli`
