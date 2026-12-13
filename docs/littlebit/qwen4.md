# Qwen4-35B-A3B LittleBit in Newt

Status 2026-12-11. How to turn a trained Qwen4 LittleBit artifact into a GGUF this repo loads and scores, and the
measured result. The C++ side already supported this; the only missing piece was the converter (`scripts/littlebit/qwen4_moe.py`).

## Convert / repack

```
# dense qwen4exp GGUF (unsloth, or our own convert_hf_to_gguf.py on Qwen/Qwen4-35B-A3B), teacher tensors sourced from it:
python scripts/littlebit/qwen4_moe.py convert --in Qwen4-bf16.gguf --out Qwen4-lb.gguf --bpw 2.0
# or, keep a TRAINED artifact's factors verbatim (no re-SVD). Splits fused gate_up into ffn_gate_exps + ffn_up_exps:
python scripts/littlebit/qwen4_moe.py repack --artifact artifact.safetensors --teacher Qwen4-bf16.gguf --out Qwen4-lb.gguf
```

Experts-only: routed experts (`blk.N.ffn_{gate,up,down}_exps`) become LittleBit `.lb.*` stacks; attention (hybrid Gated
DeltaNet + sparse), router, the shared expert (`ffn_*_shexp`), the PLE n-gram table, embeddings and lm_head are copied dense.
This is the same partition the Qwen4 QAT student trained on. The loader (`src/llama-model.cpp`, `create_littlebit_linear`)
reads any `.lb.*` expert stack arch-agnostically, and `build_lora_mm_id` -> `build_littlebit_mm_id` runs the factors.

## Score

```
llama-heldout-eval -m Qwen4-lb.gguf -f heldout.txt -c 256 --windows 4 -t 200
```

## Measured (2026-12-11, same 4x256-token C4 held-out windows, one scorer)

| model                              | held-out loss | vs teacher |
|------------------------------------|---------------|------------|
| dense BF16 teacher                 | 3.141         | 1.00x      |
| LittleBit 2bpw (our trained model) | 3.548         | **1.13x**  |
| standard Q2_K (2-bit)              | 5.649         | 1.80x      |

At the same 2-bit budget LittleBit is much closer to the teacher than a standard block quant (1.13x vs 1.80x). The
PyTorch `install_artifact` route reported 1.56x for the same artifact; the native LittleBit inference path here is more
faithful, so score through this stack, not the PyTorch densify-and-score path.

## Build notes (AMD)

Two HIP bugs fixed on this branch (ggml-opt-step.h `__HIPCC__` guard; vendors/hip.h `cudaDevAttrMultiProcessorCount`).
On a box whose ROCm is a pip `_rocm_sdk_core` layout (hip-lang cmake config not found), build CPU-only:
`cmake -S . -B build -DGGML_HIP=OFF -DGGML_CUDA=OFF -G Ninja` and `apt install libssl-dev` for s3-client.
IQ2_XXS quantize needs an importance matrix (no-ops without one); Q2_K needs none. Unsloth's UD-IQ2_XXS GGUF bundles the
MTP/NextN head and is refused by the loader ("load the head with --model-draft"); quantize the trunk-only BF16 instead.
