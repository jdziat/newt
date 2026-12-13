# LittleBit packed linear format (Newt slice 1)

Status: format confirmed from arXiv 2506.13771 (Sec. 3.1-3.3, Eq. 1-10, Appendix D).
Appendix D was read through a summarising fetch, not the PDF. Re-check Eq. 16 and 17 against the PDF before any accuracy claim.
Clean-room: written from the paper's math only. The CC BY-NC 4.0 reference code was not read or copied.

## Shapes (W is d_out x d_in, applied as Y = X W^T)

| tensor | shape     | stored as     | meaning                      |
|--------|-----------|---------------|------------------------------|
| U_sign | d_out x r | 1 bit/entry   | sign(U), values in {-1,+1}   |
| V_sign | d_in x r  | 1 bit/entry   | sign(V), values in {-1,+1}   |
| h      | d_out     | F16           | row scale                    |
| g      | d_in      | F16           | column scale                 |
| l      | r         | F16           | latent scale per rank        |

Primary path: W_pri = diag(h) U_sign diag(l) V_sign^T diag(g).
Forward (Prop. 1, Eq. 5): Y = ((((X * g) V_sign) * l) U_sign^T) * h.

Residual path: the same five tensors (U_res, V_res, h_res, g_res, l_res), W = W_pri + W_res.
Init for the residual path is Dual-SVID on W - W_pri (Eq. 9-10).

Dual-SVID init (Sec. 3.2, Eq. 6-8): truncated SVD W ~ U' V'^T; U_sign = sign(U'), V_sign = sign(V'); rank-1 fits |U'| ~ h0 l_u^T and |V'| ~ g0 l_v^T; l0 = l_u (.) l_v.

## Rank from the bit budget (Appendix D, Eq. 16-17)

Total bits with residual compensation:

    bits = 2 * ( r(d_out + d_in) + 16 (d_out + d_in) + 16 r )
         = 2r(d_out + d_in) + 32(d_out + d_in) + 32r

Without residual compensation, drop the leading factor 2.

Bits per weight: b = bits / (d_out * d_in)   (Eq. 16)

Solved for rank (Eq. 17):

    r = (b * d_out * d_in - 32 (d_out + d_in)) / (2 (d_out + d_in) + 32)

Substituting Eq. 17 back into Eq. 16 returns b (checked by hand).
The residual path reuses the same r, so the factor 2 counts both paths.
Rounding: r = floor(...), clamped to [1, min(d_out, d_in)]. The rounding rule is ours, not the paper's.
Minimum: rank 1 is the smallest rank, so a bit budget below `min_bpw = total_bits(1) / (d_out d_in)` cannot be met (about 0.044 to 0.066 bpw for the Qwen3-0.6B shapes with residual). `check_bpw` refuses it; the converters take `--allow-rank1-overshoot` to clamp to rank 1 anyway.
Byte padding: the signs of each factor row are stored in whole bytes, so the file holds `8 * ceil(r/8)` sign bits per row. `stored_bits` gives the exact size; it exceeds Eq. 16 by up to 7 bits per row. `--rank-align 8` rounds the rank down to a multiple of 8 so that the stored size stays at or below the target (docs/littlebit/qat.md, Student bits per weight). The default (align 1) keeps the ranks of earlier files.

## GGUF layout (per linear layer `<name>`)

    <name>.lb.u_sign   I8 (bytes used as bits), shape [ceil(r/8), d_out]   bit k of byte j = sign of rank 8j+k (1 = +1, 0 = -1)
    <name>.lb.v_sign   I8 (bytes used as bits), shape [ceil(r/8), d_in]
    <name>.lb.h        F16 [d_out]
    <name>.lb.g        F16 [d_in]
    <name>.lb.l        F16 [r]
    optional residual: <name>.lb_res.{u_sign,v_sign,h,g,l}, same shapes

gguf-py has no U8 writer type, so packed bytes are stored as I8 with the same bit pattern.
Packing runs along the rank axis: one byte holds 8 consecutive rank entries of one row.
Layer metadata (rank r, residual flag, d_out, d_in) is carried as GGUF key/value pairs `littlebit.<name>.rank` and `littlebit.<name>.residual`.
ggml shapes are [ne0, ne1] with ne0 contiguous. Packed sign tensors use ne0 = bytes per row, ne1 = d_out or d_in.

## Op: GGML_OP_LITTLEBIT_MUL_MAT

    ggml_littlebit_mul_mat(ctx, u, x, v, h, g, l)   -> F32 [d_out, n]

Sources: u I8 [ceil(r/8), d_out], x F32 [d_in, n], v I8 [ceil(r/8), d_in], h F16, g F16, l F16.
One call is one factor path. The residual path is a second call summed with ggml_add (the op would need 11 sources, GGML_MAX_SRC is 10).
Padding bits past rank r in the last byte are ignored.

Backends:
- CPU: float path (sign bits expand to +-1), two phases split over threads with a barrier. Parallelism for n = 1 is limited to ceil(r/8) work items in phase 1.
- Vulkan: littlebit_mul_mat.comp, one workgroup per (256 output rows, batch column), rank <= 4096, batch <= 65535. Phase 1 is recomputed by every row tile. Compiled, NOT run on a GPU yet.
- CUDA (`ggml/src/ggml-cuda/littlebit.cu`): two paths, picked by batch size n (env `GGML_CUDA_LITTLEBIT=mv|gemm` forces one, for tests and benchmarks).
  - n <= 16, fused mat-vec: the packed sign bytes are streamed once per batch tile of up to 8 columns and expanded to +-1 in registers, no dense weights. Three kernels: phase 1 partials over d_in slices (g applied while staging x), a fixed-order slice reduction that applies l, phase 2 over output rows (latent vector in shared memory, h applied last). No atomics, so results are bit-identical run to run.
  - n > 16, tile path (`GGML_CUDA_LITTLEBIT=tile`; default when the cuBLAS unpack scratch `(d_in + d_out) * rank * 2` bytes exceeds 256 MiB): a WMMA tensor-core GEMM reads the PACKED sign bytes from global memory, expands them to exact +-1 F16 in a shared-memory tile and never writes F16 weights to global memory. Phase 1 `a = l (x g) V` (K = d_in, `x * g` formed while staging the activation tile, next K step prefetched into registers), phase 2 `y = h (a U^T)` (K = rank). Blocks of 64 rows x 64 columns, K step 64; phase 1 splits K over blocks when its grid would not fill the device (fixed-order reduction, no atomics, bit-identical run to run). Scratch: `n * ceil64(rank) * 2` bytes (plus the K-split partials). On the granitemoe attention shapes and on 4096 x 4096 it is 1.1x to 2x slower than the cuBLAS path below, which stays the default under the scratch limit.
  - n > 16, mat-mat (`GGML_CUDA_LITTLEBIT=gemm`): unpack U and V to exact +-1 F16 matrices in scratch, then two cuBLAS F16 GEMMs with F32 accumulation: `(x*g) V`, then `(a*l) U^T`, h in an epilogue. Only `x*g` and `a*l` are rounded to F16 (overflow above 65504, not reached by the tested shapes). The fused mat-vec kernel, simply repeated per 8 columns, is 6x slower than this at n = 512, so no fused tiled kernel was written.
  - supports_op: types as in the table above, packed bytes per row = ceil(r/8), x F32 with contiguous rows, contiguous dst, and one latent vector (rb * 32 bytes) must fit in shared memory (r up to about 3000 on a 99 KB part). Anything else falls back to the CPU.
  - The residual path is the second call plus `GGML_OP_ADD`, tested as `test_littlebit_mul_mat_res`.
  - Measured on an RTX PRO 6000 Blackwell (sm_120), rank at 1 bit per weight, F16 dense `mul_mat` of the same d_out x d_in as the baseline, weights cold (working set above L2), best of several graph runs, ms per op: 4096x14336 n=1 0.0128 (F16 0.0736), 4096x4096 n=1 0.0093 (0.0221), 2048x1536 n=1 0.0082 (0.0054), 4096x4096 n=8 0.0195 (0.0227), n=512 warm 0.059 (0.061). Small matrices are bound by the three kernel launches (about 2 us each), not by bytes. Benchmark: `tests/bench-littlebit.cpp`.
- Metal, SYCL and the rest: supports_op is false, so the scheduler falls back to the CPU.

## Expert stacks (MoE)

A MoE layer's experts are 3D tensors (`blk.N.ffn_{gate,up,down}_exps.weight`, ggml `[d_in, d_out, n_expert]`). Each expert is factorized on its own (own U, V, h, g, l and own residual path) and the factor tensors get a trailing expert dimension:

    <name>.lb.u_sign   I8 [ceil(r/8), d_out, E]     <name>.lb.v_sign   I8 [ceil(r/8), d_in, E]
    <name>.lb.h        F16 [d_out, E]               <name>.lb.g        F16 [d_in, E]        <name>.lb.l   F16 [r, E]
    optional residual: <name>.lb_res.*, same shapes (its own rank, shared by the experts of the stack)
    metadata: littlebit.<name>.rank, littlebit.<name>.residual, littlebit.<name>.n_expert

All experts of one stack share the rank (so the stack stays a dense 3D tensor); the rank comes from the bit budget of one expert's shape (`granite_moe.expert_rank`). Writer and converter: `scripts/littlebit/granite_moe.py`. Design and numbers: `docs/littlebit/granite-moe-littlebit.md`.

### Op: GGML_OP_LITTLEBIT_MUL_MAT_ID

    ggml_littlebit_mul_mat_id(ctx, u, x, v, h, g, l, ids)   -> F32 [d_out, n_used, n_tokens]

`dst[:, s, t] = LittleBit_e(x[:, s % n_x, t])` with `e = ids[s, t]`, like `ggml_mul_mat_id` with LittleBit experts. Sources: u/v/h/g/l as above (3D / 2D with the expert dimension last), x F32 `[d_in, n_x, n_tokens]` (n_x = 1 for gate/up, n_used for down; `n_used % n_x == 0`), ids I32 `[n_used, n_tokens]` (may be a strided view, as `ggml_argsort_top_k` returns). The residual path is a second call plus `GGML_OP_ADD`. Seven sources.

- CPU: the two phases of the plain op for every (slot, token) pair with that expert's factors, work items (pair, rank byte) then (pair, row), barrier in between. Ids out of range abort.
- CUDA (`littlebit.cu`), three paths. Default (`GGML_CUDA_LITTLEBIT_ID` unset or `tile`) from `LB_ID_TILE_MIN_PAIRS` (256 pairs, 32 tokens of top-8): the same sorted-by-expert layout, but each (row tile, column tile, expert) block reads that expert's packed signs straight into shared memory (the tile kernel of the plain op, grid z = expert); no unpacked F16 weights and no gathered `x * g` copy exist (scratch: the pair lists, the rank-wide `a` activations, and K-split partials). Below that the mat-vec path. `GGML_CUDA_LITTLEBIT_ID=group` is the previous unpack-to-F16 path (kept for comparison; threshold below), `mv` forces mat-vec. Previous path: below `LB_ID_GROUP_MIN_PAIRS` (1536 pairs, 192 tokens of top-8) the fused mat-vec kernels of the plain op run with one batch column per pair (NB = 1) and per-column expert pointers (`lb_column`); pairs are launched in chunks of 16384 (grid z limit). At or above it the grouped path runs: the pairs are sorted by expert with the `mm_ids_helper` of MUL_MAT_ID (pair list and per-expert bounds stay on the device, no host read-back, so the op is CUDA-graph safe), all experts' signs are unpacked once to exact +-1 F16 (padded to multiples of 16), `x * g_e` is gathered in expert order, and two WMMA kernels with grid (row tile, column tile, expert) compute `A = (x g) V_e` (epilogue: `* l_e`, F16) and `Y = A U_e^T` (epilogue: `* h_e`, scatter to the pair's output row). Tiles past an expert's count exit at once (empty and ragged experts cost nothing). Only `x * g` and `A * l` are rounded to F16 (grouped path tolerance 1e-3 of the max output in `test-littlebit-id`, measured worst 2.8e-4; the mat-vec path stays at 1e-4). `GGML_CUDA_LITTLEBIT_ID=mv|tile|group` forces a path. HIP and MUSA builds have no grouped path (mat-vec only). Same shared-memory limit on the rank as the plain op, and the expert slices must be dense. `supports_op` checks types, the expert counts of all five factor tensors, the ids stride, x strides.
- Vulkan, Metal, SYCL: `supports_op` is false, the scheduler falls back to the CPU.
- Loader: `create_tensor` of a 3D expert tensor whose dense data is missing but `<name>.lb.l` exists creates the stacked factor tensors (the expert count of `l` is checked against the model's) and a 3D placeholder; `build_lora_mm_id` turns the `mul_mat_id` into this op (per path, `ggml_add` for the residual). LoRA adapters on top of a LittleBit expert stack are not supported. Tensor parallelism of LittleBit tensors is not supported.
- Tests: `tests/test-littlebit-id.cpp` (op vs F64 reference, CPU and `LB_TEST_BACKEND=CUDA0` in both CUDA modes, routing patterns with empty experts, one hot expert and repeated experts, controls), `tests/test-backend-ops.cpp` `test_littlebit_mul_mat_id` (CPU vs CUDA, strided ids, residual, 16800-pair chunking), `tests/test-littlebit-moe.cpp` (tiny granitemoe with random per-expert factors vs dense reconstruction through the loader and graph, prefill and token-by-token, plus the Python converter fixture `make_moe_fixture.py`).

## Whole model (loader, graph, converter)

- Converter: `scripts/littlebit/convert_gguf.py --in dense.gguf --out lb.gguf --bpw B [--dense-out recon.gguf]` reads any dense GGUF from `convert_hf_to_gguf.py` (F32, F16, BF16, quantised), factorizes every `blk.N.{attn_q,attn_k,attn_v,attn_output,ffn_gate,ffn_up,ffn_down}.weight` (2D only; MoE expert tensors are not matched here, `granite_moe.py convert` does them, see "Expert stacks") with Dual-SVID plus a residual path, and copies all other tensors and all metadata unchanged (embeddings, norms, output head, tokenizer). The dense tensor `blk.N.attn_q.weight` is replaced by `blk.N.attn_q.weight.lb.{u_sign,v_sign,h,g,l}` and `.lb_res.*`.
- Loader (`src/llama-model.cpp`, `create_tensor`): when a linear's dense tensor is missing but `<name>.lb.l` exists, the factor tensors are created (rank read from the shape of `l`, checked against the packed byte counts and types) and a shape-only placeholder for the dense weight is returned and recorded in `llama_model::littlebit` (a no-alloc context, never given a buffer). Every arch that loads its linears through `create_tensor` gets this with no per-arch code. Factors go to the first buffer type of the layer's list that accepts a plain F16 vector, not the dense weight's choice: the CPU repack type claims MUL_MAT weights only and faulted on I8 data.
- Graph (`llm_graph_context::build_lora_mm`): if the weight is a key of the LittleBit table, the matmul becomes `ggml_littlebit_mul_mat` per path plus `ggml_add` for the residual. Per-arch code is untouched because attention, FFN and the output head all call `build_lora_mm`. MoE expert stacks go through `build_lora_mm_id` (see "Expert stacks"). Not covered: LoRA adapters on top of a LittleBit linear or expert stack, tensor parallelism.
- Tests: `tests/test-littlebit-model.cpp` (synthetic qwen3 with random factors vs the dense reconstruction of the same factors, plus the Python-converted fixture via `tests/test-littlebit-model-fixture.sh`).

## Tests

- scripts/littlebit/test_littlebit.py: rank formula, packing, factorizer, GGUF round trip.
- tests/test-littlebit.cpp: op vs an F64 dense reconstruction (relative tolerance 1e-4 of the max output), supports_op, and with a fixture directory argument, the Python written GGUF with both paths.
  Fixture: python3 scripts/littlebit/make_fixture.py --out DIR; test-littlebit DIR.
- tests/test-backend-ops.cpp: test_littlebit_mul_mat, n in {1, 2, 8, 512}, odd ranks. Runs against any non-CPU backend when a GPU is free: test-backend-ops test -o LITTLEBIT_MUL_MAT -b CUDA0 (also the residual add case; run it once per GGML_CUDA_LITTLEBIT=auto, mv, gemm to cover both CUDA paths at every n), or -b Vulkan0.

## Out of scope for slice 1

- Training: see docs/littlebit/qat.md (PyTorch trainer, scripts/littlebit/qat.py). Slice-1 tests use init-only Dual-SVID.
- LittleBit-2 ITQ initialisation.
- The K/V 4x rank rule for GQA. (MoE expert tensors: see "Expert stacks".)
- Metal and SYCL kernels (supports_op returns false there).

## Activation bits (format minor 1, W1Ax)

The paper (arXiv 2506.13771) does not discuss activation precision: its abstract and the full text up to Appendix C only mention weights, and the matmuls run on the model's 16-bit activations (checked 2026-12-05; Appendices D to F were not read for this point). BitNet-style W1A8 / W1A4 rounds the input of every binary GEMM to a per-token absmax grid; this format records that choice for a student trained that way.

* Metadata (optional): `littlebit.act_bits` (uint32; 16, 8, 6 or 4) and `littlebit.format_minor` (uint32, 1). A file without `littlebit.act_bits` is A16, exactly as before, and a loader that does not know the key ignores it and computes at A16 (the file then loads but does not reproduce the trained student). The converter writes the two keys only when act bits is below 16.
* Grid, per token (per column of the activation matrix) and per path (primary and residual separately), `qmax = 2^(bits-1) - 1` (127, 31, 7): `s = max|v| / qmax` (1 for an all-zero token), `q = clamp(round_half_even(v / s), -qmax, qmax)`, `v := q * s`, all in F32. It is applied at two points of Eq. 5: `t = x * g` before the V_sign GEMM, and `a = (t V) * l` before the U_sign GEMM. Reference: `scripts/littlebit/act_quant.py`; the C++ CPU kernel does the same operations in the same order.
* Runtime: `ggml_littlebit_set_act_bits(node, bits)` (op parameter of `GGML_OP_LITTLEBIT_MUL_MAT`), set by the graph builder from the key. Below 16 bits the plain op runs an INTEGER kernel (R1): per token, `t = x * g`, `s = amax / qmax` (1 for an all-zero token), int8 codes `q = clamp(half_even(t / s), -qmax, qmax)` (A6 and A4 use the int8 container with qmax 31 and 7), `acc = sum +-q` in int32 against the packed signs, then `a = ((float) acc * s_t) * l`; `a` is rounded the same way (own scale `s_a`, codes `qa`), `acc2 = sum +-qa`, `y = ((float) acc2 * s_a) * h`. The int32 sums are exact, so the result does not depend on the summation order; the CPU kernel (`ggml_compute_forward_littlebit_mul_mat`) and the CUDA kernel (`lb_int_act` in `littlebit.cu`, no CPU fallback for supported shapes) give bit-identical outputs (test-littlebit compares with `==`). Overflow bound, asserted at load (`ggml_littlebit_act_overflow_ok`) and in the kernel: `max(d_in, 8 * ceil(r / 8)) * qmax < 2^31` (A8: more than 16.9 M inputs before it matters). Vulkan keeps the CPU fallback for these nodes (the fleet glslc lacks the integer dot-product extension; unverified here). The float reference of the test suite (summation in float over the rounded values) agrees with the integer kernel to float rounding (1e-5 relative in the test), not bit for bit, because it accumulates `q * s` in float. No speedup is promised. Expert stacks (`LITTLEBIT_MUL_MAT_ID`, Granite MoE) have no activation rounding: a file with `littlebit.act_bits` below 16 and expert stacks is refused at load (test: `test-littlebit-moe`, "[1b]"), and the Granite MoE path stays at A16.

## CUDA mat-vec launches and tuning switches (R2b)

The mat-vec path (plain op at n <= 16, expert stacks below 256 pairs) launches two kernels per op: phase-1 partials, then phase 2, which sums the partials in slice order and applies `l` itself (bit-identical to the former separate reduce kernel; a third launch remains when the slice sum would exceed 8192 loads per block, i.e. large V). The slice count is capped at one per 4 KB of V (at least 16). `GGML_CUDA_LITTLEBIT_FUSE=0` runs the three-kernel path, `GGML_CUDA_LITTLEBIT_SORT=ref` runs the shared `mm_ids_helper` instead of `lb_ids_sort` in the expert tile path; both exist as references for `tests/test-littlebit-launches.cpp`, which counts launches through the CUDA backend's `ggml_backend_cuda_littlebit_launch_count` proc address. Measurements: `docs/littlebit/granite-moe-littlebit.md`, "R2".
