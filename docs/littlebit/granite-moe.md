# LittleBit for Granite MoE experts: what the path needs

Status: design note. Nothing in this file is implemented for experts yet. It records what the loader, the graph and the converter would have to do so the sibling work
(`scripts/littlebit`: PyTorch QAT and converter changes, branch `feat/granite-moe-littlebit`) and the C++ side agree on one layout. The dense Granite MoE training path
this note builds on is described in `docs/multi-gpu-training.md` (section "Granite MoE") and tested by `tests/test-granitemoe-train.cpp`.

Granite 3.x MoE (`granitemoe`, for example `ibm-granite/granite-3.1-1b-a400m-base`: 24 layers, 32 experts, top 8, hidden 1024, expert FFN 512) stores each layer's experts as
three STACKED tensors, not as per-expert linears:

| GGUF tensor (dense) | ggml shape `[ne0, ne1, ne2]` | meaning |
|---|---|---|
| `blk.N.ffn_gate_exps.weight` | `[n_embd, n_ff_exp, n_expert]` | gate projection of every expert |
| `blk.N.ffn_up_exps.weight`   | `[n_embd, n_ff_exp, n_expert]` | up projection |
| `blk.N.ffn_down_exps.weight` | `[n_ff_exp, n_embd, n_expert]` | down projection |
| `blk.N.ffn_gate_inp.weight`  | `[n_embd, n_expert]` | router (2D, an ordinary linear) |

Everything else in a granitemoe block (attention q/k/v/o, the optional shared expert `ffn_{gate,up,down}_shexp`) is a 2D linear that the existing LittleBit path already
covers or can cover by widening the converter pattern (section 4). The experts are the only new problem.

## 1. Why the current path does not reach the experts

- Converter: `scripts/littlebit/convert_gguf.py`, `DEFAULT_PATTERN` matches `blk.N.(attn_q|attn_k|attn_v|attn_output|ffn_gate|ffn_up|ffn_down).weight` and the module comment says
  "Expert tensors are 3D and are not matched". A stacked tensor also has a different name (`ffn_gate_exps`), so it falls through to the plain copy: the converted file would
  still carry the dense experts, which is almost all of the parameters of a MoE (for the 1B model the routed experts are 24 x 3 x 32 x 1024 x 512 = 1.2 B of the 1.3 B parameters).
- Loader: `src/llama-model.cpp`, `create_tensor` -> `create_littlebit_linear` (around lines 3339 to 3395) only handles 2D linears: it throws
  `littlebit: '%s' is not a 2D linear` for anything else and reads `d_out, d_in` from the two dims of the placeholder.
- Graph: `src/llama-graph.cpp`, `llm_graph_context::build_lora_mm` looks the weight up in the LittleBit table (`build_littlebit_mm`). The expert matmul does not go
  through it: `build_moe_ffn` calls `build_lora_mm_id(w, cur, ids)`, which is `ggml_mul_mat_id` plus the shared LoRA adapter, with no table lookup. The existing format note
  lists this as "Not covered: `build_lora_mm_id`".
- Op: `ggml_littlebit_mul_mat` (`ggml/src/ggml.c`, CUDA `ggml/src/ggml-cuda/littlebit.cu`) is one 2D factored matmul `Y = X W^T` over a batch of columns. It has no expert-id
  input and no expert dimension.

## 2. Factor layout for a stacked expert tensor

Two designs, and the choice is a quality/size trade that the QAT experiments must make. The loader and the op can support either; the file says which with metadata.

### 2.1 Per-expert factors (recommended)

Every expert `e` is its own linear `W_e` (`d_out x d_in`) and gets its own Dual-SVID factorization with its own residual path. Stored STACKED along a new last dimension so one
tensor per factor still exists per layer and per projection (the loader and the graph then touch 3 projections x 5 factors x 2 paths per layer, not 3 x 32 x 5 x 2 tensors):

    blk.N.ffn_gate_exps.weight.lb.u_sign   I8  [ceil(r/8), d_out, n_expert]
    blk.N.ffn_gate_exps.weight.lb.v_sign   I8  [ceil(r/8), d_in,  n_expert]
    blk.N.ffn_gate_exps.weight.lb.h        F16 [d_out, n_expert]
    blk.N.ffn_gate_exps.weight.lb.g        F16 [d_in,  n_expert]
    blk.N.ffn_gate_exps.weight.lb.l        F16 [r,     n_expert]
    optional residual: blk.N.ffn_gate_exps.weight.lb_res.{u_sign,v_sign,h,g,l}, same shapes

(`ffn_up_exps` and `ffn_down_exps` the same). The rank `r` is one number per tensor (all experts of a tensor share it: the shapes must be rectangular to stack); it comes from the
bit budget of `docs/littlebit/format.md` ("Rank from the bit budget") applied to ONE expert matrix. For the 1B model an expert gate is 1024 x 512, so at 1 bit per weight
`r = (1.0 * 1024 * 512 - 32 * 1536) / (2 * 1536 + 32)` = 153.07, so `r = 153` with the residual path (`ceil(153/8)` = 20 bytes of sign bits per row).
Small matrices pay a visible overhead for the F16 scale vectors (`32 (d_out + d_in)` bits in the formula); at 512 x 1024 that is 32 x 1536 / 524288 = 0.094 bit per weight (twice that with the residual path), which the rank
formula already deducts, so the budget stays honest.

Metadata follows the existing scheme and adds the expert count: `littlebit.<name>.rank`, `littlebit.<name>.residual`, `littlebit.<name>.n_expert` (absent for 2D linears).

Quality reasoning: experts are specialised, their weight matrices are far from each other, so a shared low-rank basis would force them onto one subspace. Per-expert factors keep
what the sign/scale structure can express per expert and are what the PyTorch QAT trainer can learn expert by expert (the router already selects experts, so the straight-through
estimator sees only the selected experts' factors per token, exactly the sparsity of the dense model).

### 2.2 Shared factors across experts (cheap, probably too lossy)

One `U_sign, V_sign` pair per tensor (so the sign storage is 1/n_expert of 2.1) and per-expert `h, g, l` only:

    W_e ~ diag(h_e) U_sign diag(l_e) V_sign^T diag(g_e)

This reaches a much lower bit budget (for 32 experts the sign bits are 1/32 of 2.1) but constrains every expert to the same sign pattern, so the experts can differ only by
per-row, per-column and per-rank scales. Only worth trying if 2.1 does not fit a memory budget, and only as an ablation in the QAT experiments. The loader would see
`blk.N.ffn_gate_exps.weight.lb.u_sign` with `ne2 == 1` while `h`, `g`, `l` have `ne1 == n_expert`: that asymmetry is how a loader tells the two apart without metadata.

Recommendation: implement 2.1 first. 2.2 needs no extra op, only a different indexing in the id-aware matmul (the sign index ignores the expert id), so it can be added later.

## 3. Op: a LittleBit variant of `mul_mat_id`

A new op (or a mode of the existing one) with the semantics of `ggml_mul_mat_id` and LittleBit weights:

    ggml_littlebit_mul_mat_id(ctx, u, x, v, h, g, l, ids)    -> F32 [d_out, n_expert_used, n_tokens]

- `u`: I8 `[ceil(r/8), d_out, n_expert]`, `v`: I8 `[ceil(r/8), d_in, n_expert]`, `h` F16 `[d_out, n_expert]`, `g` F16 `[d_in, n_expert]`, `l` F16 `[r, n_expert]`.
- `x`: F32 `[d_in, n_expert_used or 1, n_tokens]` exactly as `build_moe_ffn` feeds `ggml_mul_mat_id` (the up and gate input is one activation per token with `ne1 == 1`, the down
  input has one per used expert). `ids`: I32 `[n_expert_used, n_tokens]`.
- Source count: 7 plus the residual path. `GGML_MAX_SRC` is 10 and one residual call already needs 11 sources in the 2D op, so the same rule applies: ONE call per factor path, the
  residual path is a second call added with `ggml_add` (as `build_littlebit_mm` does for 2D).
- CPU reference: loop over tokens, over used slots, expand the selected expert's factors and reuse the existing 2D routine for one column (`ggml/src/ggml-cpu/`, the
  LittleBit kernel next to `ggml_compute_forward_littlebit_mul_mat`). Correctness first: tested against an F64 dense reconstruction per expert like `tests/test-littlebit.cpp`.
- CUDA: `ggml/src/ggml-cuda/littlebit.cu` already has a mat-vec path for n <= 16 and a mat-mat path for larger n. MoE decode is the n = 1 case with 8 experts per token: launch
  the fused mat-vec kernel with the expert index as an extra grid dimension (the kernel only needs the base pointers of the selected expert's factors, i.e. `base + e * stride`).
  Prefill with many tokens per expert needs the usual MoE grouping (sort tokens by expert, run the mat-mat path per expert); the first version can run the mat-vec kernel per
  (token, slot) and accept the slowdown, since the point of the experiment is the quality of the 1-bit experts, not speed.
- `supports_op` mirrors the existing one (I8 signs, F16 scales, contiguous F32 activations, one latent vector in shared memory); Vulkan and Metal return false and fall back.
- Backward: the QAT happens in PyTorch (`scripts/littlebit/qat.py`), not through this op. The op needs no backward for inference or for a LoRA on top of frozen factors, with
  the same restriction as the 2D op: "LoRA adapters on top of a LittleBit linear" is not covered today and is a separate step.

## 4. Loader and graph changes (file and function names)

1. `src/llama-model.cpp`, lambda `create_littlebit_linear`: accept a 3D `ne` (`{d_in, d_out, n_expert}`). Read `rank` from `l->ne[0]`, `n_expert` from `l->ne[1]`, check
   `u_sign` is `[ceil(r/8), d_out, n_expert]`, create the five (ten with the residual) tensors with the expert dimension, and return a shape-only placeholder
   `ggml_new_tensor_3d(littlebit_ctx, GGML_TYPE_F16, d_in, d_out, n_expert)` registered in `llama_model::littlebit` exactly like the 2D case. The buffer-type choice
   (`littlebit_buft`) stays "the first buffer type that accepts a plain F16 vector"; the repack type must keep being skipped.
2. `src/llama-model.h`: `llama_littlebit_linear` gains `int64_t n_expert = 1` (the factor tensors already carry the dimension).
3. `src/llama-graph.cpp`:
   - `llm_graph_context::build_lora_mm_id`: before `ggml_mul_mat_id`, look the weight up in `littlebit` (the same table as `build_lora_mm`). On a hit, call the new
     `build_littlebit_mm_id(lb, cur, ids)`: reshape `cur` to the op's input shape, one `ggml_littlebit_mul_mat_id` per path, `ggml_add` for the residual, then fall through to
     the existing LoRA loop (it is added on the OUTPUT, so a LoRA on a LittleBit expert would work for free once the base matmul is the factored one; the adapter targets
     `ffn_gate_exps` etc. stay valid because they key on the placeholder tensor).
   - `build_moe_ffn` itself needs no change: it already routes every expert matmul through `build_lora_mm_id` (the up/gate/down calls and the optional router bias path).
   - The router `ffn_gate_inp` and the shared expert `ffn_*_shexp` are ordinary 2D linears served by `build_lora_mm` / `build_ffn` and need no new code, only the converter
     pattern below. Whether to factorize the router is a modelling choice: it is tiny (`n_embd x n_expert`), its precision decides which experts run, and the saving is nil.
     Recommendation: keep the router dense.
4. `scripts/littlebit/convert_gguf.py` (sibling branch): `DEFAULT_PATTERN` gains `ffn_(gate|up|down)_(exps|shexp)` (the shared expert is 2D and works with today's `littlebit.factorize`),
   and a 3D branch: for a stacked tensor, factorize each `t.data[e]` with `littlebit.factorize` and `np.stack` the results along the new last axis into the layout of section 2.1;
   write `littlebit.<name>.n_expert`. The dequantisation helper `_dequantize` already works on any shape. Granite's HF checkpoint stores the experts as `input_linear.weight`
   (gate and up fused, `[n_expert, 2 * n_ff_exp, n_embd]`) and `output_linear.weight` (`[n_expert, n_embd, n_ff_exp]`); `convert_hf_to_gguf.py` splits the fused tensor into
   `ffn_gate_exps` and `ffn_up_exps`, so the LittleBit converter should start from the GGUF, as it does today, not from the HF tensors.
5. `scripts/littlebit/qat.py` and `littlebit.py` (sibling branch): the QAT module for an expert layer is `n_expert` copies of the linear module with per-expert parameters;
   the export (`factors_for(name)` in `convert()`) returns the stacked dict. The rank formula and Dual-SVID init are unchanged per expert.
6. Tests to add with the implementation (names suggested): `tests/test-littlebit.cpp` gets a `mul_mat_id` case against an F64 per-expert reconstruction (random ids, repeated ids,
   `ne1 == 1` and `ne1 == n_used` activations, odd ranks); `tests/test-backend-ops.cpp` gets `test_littlebit_mul_mat_id` for CUDA; `tests/test-littlebit-model.cpp` gets a tiny
   `granitemoe` with random expert factors vs the dense reconstruction of the same factors (the fixture generator in `tests/test-granitemoe-train.cpp`,
   `write_tiny_granitemoe`, already writes a correct tiny checkpoint to start from).

## 5. What is already in place on the dense side (do not redo)

- `granitemoe` loads and runs in llama (`src/models/granite.cpp`, the MoE branch of `build_ffn`/`build_moe_ffn`), verified against HF on the real 1B model: held-out
  perplexity 3.5528 (llama, CUDA, F16 weights) against 3.5545 (HF, fp32), and against an independent double-precision implementation to 1e-4 on the tiny fixture.
- Training: LoRA on attention, shared expert, routed experts (`build_lora_mm_id`, one A/B pair shared by all experts) and, opt-in, the router. This is the baseline a LittleBit
  QAT result should be compared with: same data, same steps, dense experts frozen plus LoRA.
- The ggml fixes that came with it (GET_ROWS backward for a 3D source, SOFT_MAX_BACK allocator aliasing, the CUDA ACC kernel for non-nested view strides) matter for QAT
  only through the C++ trainer; the PyTorch QAT does not depend on them.

## 6. Open questions for the QAT experiments

- Per-expert rank: the same `r` for all experts is forced by stacking. If some experts are far more used than others (check the router histogram on the calibration data), a
  non-uniform rank would pay off but costs a ragged layout; start uniform.
- The mup multipliers (`embedding_multiplier`, `attention_multiplier`, `residual_multiplier`, `logits_scaling`) are model constants applied outside the linears, so the factorization
  does not touch them, but a QAT loss must be computed with them (the trainer reuses the HF forward, so it does).
- Granite 4 hybrid (Mamba-2 plus MoE) is not covered here or by the dense training path (no backward for `GGML_OP_SSM_SCAN`).
