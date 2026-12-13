---
title: Newt — Native Inference & Training Engine
hide:
  - navigation
  - toc
---

<div class="newt-landing">

<section class="newt-hero">
  <div class="newt-hero__copy">
    <a class="newt-eyebrow" href="https://github.com/jdziat/newt/releases/latest">
      <span class="newt-eyebrow__dot" aria-hidden="true"></span>
      <span>v0.1.0 &middot; 8 platforms &middot; llama.cpp fork</span>
    </a>
    <h1 class="newt-hero__title">Native inference &amp; training, down to <span class="newt-nowrap">1-bit.</span></h1>
    <p class="newt-hero__lead">
      <strong>Newt</strong> extends <code>llama.cpp</code> with LittleBit ultra-low-bit quantization &amp; QAT, TCP/NCCL collectives and ZeRO training, multi-head speculative decoding, and native GGML diffusion, video, and Chronos-2 forecasting &mdash; preserving <code>libllama</code> APIs and <code>llama-*</code> binaries.
    </p>
    <div class="newt-hero__actions">
      <a class="newt-btn newt-btn--primary" href="https://github.com/jdziat/newt/releases/latest">Download v0.1.0</a>
      <a class="newt-btn newt-btn--secondary" href="releases/">Install &amp; Checksums</a>
      <a class="newt-btn newt-btn--ghost" href="api/">OpenAPI &rarr;</a>
    </div>
  </div>
  <div class="newt-terminal" aria-label="Verified NVIDIA GB10 benchmark output">
    <div class="newt-terminal__bar">
      <span class="newt-terminal__dots" aria-hidden="true"><span></span><span></span><span></span></span>
      <span>nvidia-gb10 &middot; aarch64 &middot; cuda 12.8</span>
    </div>
    <div class="newt-terminal__body">
      <div class="newt-terminal__line"><span class="newt-terminal__prompt">$ </span><span class="newt-terminal__cmd">./newt/bin/llama-cli --list-devices</span></div>
      <div class="newt-terminal__line"><span class="newt-terminal__dim">  CUDA0: NVIDIA GB10 (124608 MiB, sm_121)</span></div>
      <div class="newt-terminal__line">&nbsp;</div>
      <div class="newt-terminal__line"><span class="newt-terminal__prompt">$ </span><span class="newt-terminal__cmd">./newt/bin/llama-bench -m qwen2.5-0.5b.gguf -ngl 99</span></div>
      <div class="newt-terminal__line"><span class="newt-terminal__dim">  ARCHS=1000,1200 | BLACKWELL_NATIVE_FP4=1</span></div>
      <div class="newt-terminal__line">  pp128   <span class="newt-terminal__val">10,638.62 t/s</span>   <span class="newt-terminal__dim">(&plusmn; 221.24)</span></div>
      <div class="newt-terminal__line">  tg64       <span class="newt-terminal__val">366.27 t/s</span>   <span class="newt-terminal__dim">(&plusmn;   4.23)</span></div>
      <div class="newt-terminal__line">&nbsp;</div>
      <div class="newt-terminal__line"><span class="newt-terminal__prompt">$ </span><span class="newt-terminal__cmd">curl -s localhost:8080/health</span></div>
      <div class="newt-terminal__line"><span class="newt-terminal__ok">  {"status":"ok"}</span>  <span class="newt-terminal__dim"># zero LD_LIBRARY_PATH</span></div>
    </div>
  </div>
</section>

<section class="newt-metrics" aria-label="Verified build and hardware telemetry">
  <div class="newt-metric">
    <div class="newt-metric__value">8 / 8</div>
    <div class="newt-metric__label">Pre-built platform targets</div>
    <div class="newt-metric__meta">Linux CUDA 12.6/12.8, ARM64 CUDA, ROCm, Vulkan, macOS Metal, Windows x64</div>
  </div>
  <div class="newt-metric">
    <div class="newt-metric__value">10,638 t/s</div>
    <div class="newt-metric__label">GB10 prompt eval (pp128)</div>
    <div class="newt-metric__meta">Measured on Vast.ai NVIDIA GB10, qwen2.5-0.5b Q4_K_M, -ngl 99</div>
  </div>
  <div class="newt-metric">
    <div class="newt-metric__value">366 t/s</div>
    <div class="newt-metric__label">GB10 decode (tg64)</div>
    <div class="newt-metric__meta">330 t/s on x86_64 RTX 3060 (CUDA 12.8), 25/25 layers offloaded</div>
  </div>
  <div class="newt-metric">
    <div class="newt-metric__value">22 libs</div>
    <div class="newt-metric__label">Self-contained RPATH</div>
    <div class="newt-metric__meta">Extract &amp; execute directly via $ORIGIN/../lib with zero env overrides</div>
  </div>
</section>

<section class="newt-section">
  <div class="newt-section__head">
    <div>
      <div class="newt-section__kicker">Architecture</div>
      <h2 class="newt-section__title">Four native subsystems on top of upstream GGML</h2>
    </div>
    <a class="newt-section__more" href="ops/">Operator Support Matrix &rarr;</a>
  </div>
  <div class="newt-subsystems">
    <article class="newt-card">
      <div>
        <div class="newt-card__index">01 / Quantization &amp; QAT</div>
        <h3 class="newt-card__title">LittleBit &amp; Ultra-Low-Bit Kernels</h3>
        <p class="newt-card__desc">
          Fused primary+residual kernels, cross-expert shared bases, and OCP MXINT8 (<code>G=32</code>) popcount paths across CPU, CUDA, ROCm, and Vulkan. Native QAT with Dual-SVID initialization, JSD/skew-KL losses, GSQ annealing, QuEST/FWHT rotations, and per-expert RCO bit allocation.
        </p>
        <div class="newt-card__chips">
          <span class="newt-chip">llama-lbqat</span>
          <span class="newt-chip">MXINT8</span>
          <span class="newt-chip">Dual-SVID</span>
          <span class="newt-chip">PQ4 MMQ</span>
        </div>
      </div>
      <div class="newt-card__links">
        <a href="littlebit/format/">Packed Format &rarr;</a>
        <a href="littlebit/qat/">QAT Guide &rarr;</a>
        <a href="littlebit/qwen4/">Qwen4-35B-A3B &rarr;</a>
      </div>
    </article>
    <article class="newt-card">
      <div>
        <div class="newt-card__index">02 / Distributed &amp; Training</div>
        <h3 class="newt-card__title">Collectives, Parallelism &amp; Low-Bit Optimizers</h3>
        <p class="newt-card__desc">
          TCP and NCCL collectives with ring/star/mesh topologies, Tensor Parallelism, Expert Parallelism (EP), Data Parallelism (DP), ZeRO-1/2/3 sharding, S3-backed durable checkpointing, and memory-efficient optimizers (ResQAdam, ZIP-SR 4-bit AdamW, Cautious Lion/AdamW).
        </p>
        <div class="newt-card__chips">
          <span class="newt-chip">llama-tp-worker</span>
          <span class="newt-chip">ZeRO-1/2/3</span>
          <span class="newt-chip">ResQAdam</span>
          <span class="newt-chip">S3 Checkpoints</span>
        </div>
      </div>
      <div class="newt-card__links">
        <a href="multi-gpu-training/">Multi-GPU Training &rarr;</a>
        <a href="expert-parallel-training/">Expert Parallel &rarr;</a>
        <a href="training-optimizers/">Optimizers &rarr;</a>
      </div>
    </article>
    <article class="newt-card">
      <div>
        <div class="newt-card__index">03 / Speculative Decoding</div>
        <h3 class="newt-card__title">Multi-Head Draft Extraction &amp; Training</h3>
        <p class="newt-card__desc">
          Complete feature extraction, calibration, and draft-head training toolchains for Eagle3, DFlash block diffusion, DEagle hybrid heads, Medusa, and Sketch, integrated directly with <code>llama-cli</code> and <code>llama-server</code>.
        </p>
        <div class="newt-card__chips">
          <span class="newt-chip">eagle3-train</span>
          <span class="newt-chip">dflash-train</span>
          <span class="newt-chip">deagle-train</span>
          <span class="newt-chip">medusa-train</span>
        </div>
      </div>
      <div class="newt-card__links">
        <a href="speculative/">Speculative Guide &rarr;</a>
        <a href="qwen4/">Qwen4 Architecture &rarr;</a>
      </div>
    </article>
    <article class="newt-card">
      <div>
        <div class="newt-card__index">04 / Multimodal &amp; Time-Series</div>
        <h3 class="newt-card__title">Native Diffusion, Video &amp; Chronos-2</h3>
        <p class="newt-card__desc">
          GGML-native image and video diffusion pipelines supporting Flux, SD3, Krea-2, Wan, CogVideoX, and LTX-2/2.5 with LoRA/ControlNet/TAESD, plus Chronos-2 probabilistic time-series forecasting served over REST via <code>POST /v1/forecast</code>.
        </p>
        <div class="newt-card__chips">
          <span class="newt-chip">llama-img-diffusion</span>
          <span class="newt-chip">cogvideox-render</span>
          <span class="newt-chip">llama-chronos-cli</span>
        </div>
      </div>
      <div class="newt-card__links">
        <a href="krea2/">Krea-2 Image API &rarr;</a>
        <a href="ltx25-training-jobs/">LTX-2.5 Video &rarr;</a>
        <a href="chronos-forecast-hardening/">Chronos-2 &rarr;</a>
      </div>
    </article>
  </div>
</section>

</div>

<section class="newt-landing newt-section" markdown="1">
<div class="newt-section__head">
  <div>
    <div class="newt-section__kicker">Quick Start</div>
    <h2 class="newt-section__title">Extract and run in 30 seconds</h2>
  </div>
  <a class="newt-section__more" href="build/">Build from Source &rarr;</a>
</div>

=== "Linux x86_64 (CUDA 12.8)"

    ```bash
    curl -fLO https://github.com/jdziat/newt/releases/latest/download/newt-v0.1.0-linux-x86_64-cuda12.8.tar.gz
    mkdir -p newt && tar xzf newt-v0.1.0-linux-x86_64-cuda12.8.tar.gz -C newt
    ./newt/bin/llama-cli --list-devices
    ./newt/bin/llama-server -m model.gguf -ngl 99 --port 8080
    ```

=== "ARM64 DGX Spark (GB10)"

    ```bash
    curl -fLO https://github.com/jdziat/newt/releases/latest/download/newt-v0.1.0-linux-aarch64-cuda12.8.tar.gz
    mkdir -p newt && tar xzf newt-v0.1.0-linux-aarch64-cuda12.8.tar.gz -C newt
    ./newt/bin/llama-cli --list-devices
    ./newt/bin/llama-server -m model.gguf -ngl 99 --port 8080
    ```

=== "macOS Apple Silicon (Metal)"

    ```bash
    curl -fLO https://github.com/jdziat/newt/releases/latest/download/newt-v0.1.0-macos-arm64-metal.tar.gz
    mkdir -p newt && tar xzf newt-v0.1.0-macos-arm64-metal.tar.gz -C newt
    ./newt/bin/llama-cli -m model.gguf -ngl 99
    ```

=== "Windows x64 (Vulkan)"

    ```powershell
    Invoke-WebRequest -Uri "https://github.com/jdziat/newt/releases/latest/download/newt-v0.1.0-windows-x64-vulkan.zip" -OutFile newt.zip
    Expand-Archive newt.zip -DestinationPath newt
    .\newt\bin\llama-cli.exe --list-devices
    ```

=== "Build from Source"

    ```bash
    # CUDA (add -DGGML_VULKAN=ON or -DGGML_HIP=ON for Vulkan / ROCm)
    cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
    cmake --build build -j
    ```

</section>

<div class="newt-landing newt-landing--tail">
<section class="newt-section">
  <div class="newt-section__head">
    <div>
      <div class="newt-section__kicker">Pre-built Binaries</div>
      <h2 class="newt-section__title">v0.1.0 Release Matrix</h2>
    </div>
    <a class="newt-section__more" href="releases/">Full Verification &amp; SHA-256 Guide &rarr;</a>
  </div>
  <div class="newt-table-wrap">
    <table class="newt-table">
      <thead>
        <tr>
          <th>Platform</th>
          <th>Backend</th>
          <th>GPU / Target Coverage</th>
          <th>Download</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td class="newt-table__platform">Linux x86_64</td>
          <td><span class="newt-badge">CUDA 12.8</span></td>
          <td class="newt-table__mono">sm_75;80;86;89;90;100;120</td>
          <td><a class="newt-dl-link" href="https://github.com/jdziat/newt/releases/latest/download/newt-v0.1.0-linux-x86_64-cuda12.8.tar.gz">.tar.gz &darr;</a></td>
        </tr>
        <tr>
          <td class="newt-table__platform">Linux x86_64</td>
          <td><span class="newt-badge">CUDA 12.6</span></td>
          <td class="newt-table__mono">sm_75;80;86;89;90</td>
          <td><a class="newt-dl-link" href="https://github.com/jdziat/newt/releases/latest/download/newt-v0.1.0-linux-x86_64-cuda12.6.tar.gz">.tar.gz &darr;</a></td>
        </tr>
        <tr>
          <td class="newt-table__platform">Linux ARM64</td>
          <td><span class="newt-badge">CUDA 12.8</span></td>
          <td class="newt-table__mono">sm_100;120 (GB200 &amp; DGX Spark GB10)</td>
          <td><a class="newt-dl-link" href="https://github.com/jdziat/newt/releases/latest/download/newt-v0.1.0-linux-aarch64-cuda12.8.tar.gz">.tar.gz &darr;</a></td>
        </tr>
        <tr>
          <td class="newt-table__platform">Linux x86_64</td>
          <td><span class="newt-badge">ROCm 6.4</span></td>
          <td class="newt-table__mono">gfx1030;1100;1151;1201</td>
          <td><a class="newt-dl-link" href="https://github.com/jdziat/newt/releases/latest/download/newt-v0.1.0-linux-x86_64-rocm.tar.gz">.tar.gz &darr;</a></td>
        </tr>
        <tr>
          <td class="newt-table__platform">Linux x86_64</td>
          <td><span class="newt-badge">Vulkan</span></td>
          <td>AMD, NVIDIA, and Intel GPUs + CPU</td>
          <td><a class="newt-dl-link" href="https://github.com/jdziat/newt/releases/latest/download/newt-v0.1.0-linux-x86_64-vulkan.tar.gz">.tar.gz &darr;</a></td>
        </tr>
        <tr>
          <td class="newt-table__platform">Linux ARM64</td>
          <td><span class="newt-badge">CPU NEON</span></td>
          <td>ARM64 servers &amp; workstations</td>
          <td><a class="newt-dl-link" href="https://github.com/jdziat/newt/releases/latest/download/newt-v0.1.0-linux-aarch64-cpu.tar.gz">.tar.gz &darr;</a></td>
        </tr>
        <tr>
          <td class="newt-table__platform">macOS arm64</td>
          <td><span class="newt-badge">Metal</span></td>
          <td>Apple Silicon M1&ndash;M4</td>
          <td><a class="newt-dl-link" href="https://github.com/jdziat/newt/releases/latest/download/newt-v0.1.0-macos-arm64-metal.tar.gz">.tar.gz &darr;</a></td>
        </tr>
        <tr>
          <td class="newt-table__platform">Windows x64</td>
          <td><span class="newt-badge">Vulkan</span></td>
          <td>Self-contained <code>bin/*.exe</code> + <code>*.dll</code></td>
          <td><a class="newt-dl-link" href="https://github.com/jdziat/newt/releases/latest/download/newt-v0.1.0-windows-x64-vulkan.zip">.zip &darr;</a></td>
        </tr>
      </tbody>
    </table>
  </div>
</section>

</div>
