# Interactive TUI & CLI (`newt`)

**`newt`** is a zero-dependency, cross-platform interactive TUI and Ollama-style CLI built directly into Newt (`tools/newt/`). It lets you discover, check, repair, pull, chat with, serve, and benchmark GGUF models without memorizing `llama-cli` or `llama-server` flags.

It ships inside every pre-built release archive alongside `llama-cli`, `llama-server`, `llama-bench`, and `llama-gguf-split`.

## Launch the Interactive TUI

Run `newt` with no arguments to open the full-screen terminal interface:

```bash
newt
```

Navigate across the five views using `1`–`5` or `Tab` / `Shift+Tab`, open the **Command Palette** with `Ctrl+K` (or `:`), press `?` for the full shortcut overlay, and press `q` or double-`Ctrl+C` to exit cleanly:

| View | Key | What It Does |
|---|---|---|
| **Models** | `1` | Auto-discovers local GGUFs from `~/.newt/models`, Hugging Face cache, Ollama (`~/.ollama/models`), LM Studio, and `./*.gguf`. Shows live hardware fit badges (`✓ GPU`, `~ Partial`, `~ CPU`, `✗ Too Big`, `! Broken`), VRAM/RAM usage bars, and one-key Live Chat (`Enter`), Serve (`s`), Exact Fit (`f`), Inspect (`i`), Benchmark (`b`), and safe Delete (`d`). |
| **Chat** | `2` | Built-in live streaming chat inside the TUI with markdown formatting, collapsible `<think>` reasoning display, live tok/s telemetry, prompt/generation timing, and model switching without leaving the terminal. |
| **Discover** | `3` | Shows a starter catalog of popular models pre-scored against your hardware, plus live Hugging Face GGUF search (`/`). Drill into any repo (`v` or `Enter`) to pick a quantization with pre-download fit badges before pulling. |
| **Doctor** | `4` | Safely parses any GGUF header (including damaged, big-endian, or truncated files) without crashing, lists every structural error/warning, runs non-destructive repairs (`r`), chat template injection (`t`), NaN/Inf weight scanning (`w`), split-shard merging (`m`), and full environment/backend diagnostics. |
| **Ops** | `5` | Displays detected GPUs/iGPUs, unified memory status, host RAM, CPU cores, running Newt-managed `llama-server` instances with live `/health` probes, stop controls (`x` / `X`), and live server log tails. |

### Themes & Customization

Switch between 4 built-in TrueColor themes (`emerald`, `midnight`, `amber`, `mono`) from the Command Palette (`Ctrl+K`) or CLI (`newt theme midnight`); preferences persist in `~/.newt/config.json`.

## Ollama-Style CLI Commands

Every TUI capability is also available directly from your shell:

```bash
# List all discovered local models with hardware fit badges
newt ls

# Inspect detected GPUs, VRAM, Unified Memory, CPU, and RAM
newt hw

# Run full environment, binary, GPU, and library diagnostics
newt doctor

# Browse the Starter Catalog (pre-checked against your hardware) or search Hugging Face
newt search
newt search qwen3
newt search bartowski/Llama-3.2-3B-Instruct-GGUF   # inspect quant sizes & fit before pulling

# Pull or remove a model
newt pull llama3.2
newt pull qwen3:Q8_0
newt pull bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_K_M
newt rm llama3.2

# Chat immediately (auto-pulls aliases if missing, auto-fits -ngl / -c / -fa / spec presets)
newt run llama3.2

# Check if a local model fits your hardware & validate GGUF integrity
newt check ./model.gguf
newt check ./model.gguf --ctx 8192 --exact --scan-weights

# Safely repair a broken/incomplete GGUF (atomic replace + .bak backup)
newt repair ./model.gguf
newt repair ./model.gguf --chat-template auto
newt repair ./model.gguf --out ./fixed.gguf --set general.name="My Model"

# Benchmark, manage servers, or switch TUI themes
newt bench qwen3
newt serve qwen3 --port 8080
newt ps
newt stop
newt theme midnight
```

## Hardware Fit Verdicts ("Can I Run This?")

`newt check` and the TUI inspect your active GGML backends (`CUDA`, `ROCm`, `Metal`, `Vulkan`, `CPU`), free VRAM, unified memory status, and available host RAM, then combine model weight size, KV-cache footprint at the target context length, and compute overhead into a clear verdict:

| Badge | Meaning | Recommended Behavior |
|---|---|---|
| `✓ GPU` | Fits completely in GPU VRAM (or unified memory) | Offloads all layers (`-ngl 999`) with Flash Attention (`-fa on`) |
| `~ Partial` | Exceeds VRAM alone, fits in VRAM + host RAM | Computes layer offload count (`-ngl N`) and CPU threads (`-t`) |
| `~ CPU` | Runs in host RAM without GPU offload | Sets `-ngl 0` and optimal physical-core thread count |
| `✗ Too Big` | Exceeds available VRAM + host RAM | Recommends a smaller quantization (`Q4_K_M`, `IQ4_XS`) or smaller context |
| `! Broken` | GGUF failed structural integrity check | Guides you to `newt repair` or re-download |

Pass `--exact` to `newt check` (or press `f` in the TUI) to run `llama_params_fit()` directly against the model file for exact layer and context fitting.

## Non-Destructive GGUF Inspector & Repairer

`newt check` and `newt repair` use a bounds-checked raw GGUF v2/v3 parser that never crashes on corrupt headers.

**What it detects:**

- Invalid magic header, unsupported version, or big-endian byte order
- Truncated headers, KV entries, tensor descriptors, or tensor payloads (with exact percentage present)
- Missing multi-part shards (`-00001-of-00004.gguf` missing sibling shards)
- Invalid (non-power-of-two) `general.alignment`, misaligned tensor offsets, or overlapping tensor ranges
- Duplicate KV keys, duplicate tensor names, unknown `ggml_type`, or trailing garbage bytes
- Missing `general.architecture` (inferred automatically from layer KV prefixes) and missing `tokenizer.chat_template`
- Optional `--scan-weights` (`w` in TUI) check for `NaN`/`Inf` values in `F32`/`F16`/`BF16` tensors

**How repairs stay safe:**

- Streams tensor payloads in **4 MiB chunks** (handles 100+ GiB models with minimal RAM)
- Writes to a temporary file and re-verifies the repaired GGUF before touching the original
- Keeps a `<model>.gguf.bak` backup by default on in-place repairs (or writes to `--out <file>`)
- Never fabricates missing tensor weights — fatal truncation or missing shards are reported clearly with recovery steps

## Model Discovery Locations

`newt ls` and the TUI automatically discover models from:

1. `$NEWT_MODELS_DIR` or `~/.newt/models` (default destination for `newt pull`)
2. Newt / `llama.cpp` Hugging Face cache (`fs_get_cache_directory()`)
3. Local Ollama store (`$OLLAMA_MODELS` or `~/.ollama/models`, resolving manifests to blobs automatically)
4. LM Studio model folders (`~/.lmstudio/models`, `~/.cache/lm-studio/models`)
5. Current working directory (`./*.gguf`)

Split GGUF shards are deduplicated to shard 1 automatically, and sibling `mmproj*.gguf` vision projectors are paired onto their parent model.
