# GLM-5.3-Flash truncated reference fixtures

`layers4.safetensors` holds hidden states from the HF reference implementation
(`transformers.models.glm5_next.Glm5NextTextModel`) for a 4-layer truncation of
GLM-5.3-Flash: layers 0-2 KDA (`linear_attention`), layer 3 DSA
(`indexed_attention`), mlp_layer_types `dense,dense,dense,sparse` (MoE, **16 routed experts**, top-8).

## Wiring-test reduction: 16 experts

`n_routed_experts` is reduced from 288 to 16 (`num_experts_per_tok` stays 8, all other dims
unchanged). 288 random experts would be ~29 GB in F32 for layer 3 alone. The router gate
is [16, 4096] and e_score_correction_bias [16]. This is a wiring-test reduction only.

## weights4.safetensors (gitignored, ~10.8 GB)

All weights for embeddings, the 4 layers and `lm_head`, float32, under the ORIGINAL checkpoint
names (`model.language_model.*`, `lm_head.weight`): per-expert
`mlp.experts.N.{gate,up,down}_proj.weight` (N in 0..15), `mlp.shared_experts.*`, split
`self_attn.{q,k,v}_conv1d.weight`, `hc_{attn,ffn}_{fn,base,scale}`, `self_attn.{f_a_proj,f_b_proj,dt_bias,A_log}`
(HF-internal renames/fusions are inverted). HF's gate_up_proj is split as gate = first half of
dim 1, up = second half. The file is not committed (over 25 MB; listed in tests/.gitignore). Regenerate deterministically
(torch.manual_seed(0) for the model; lm_head from a separate seed-1 generator, N(0, 0.02)):

    ~/glm53-ref/bin/python tests/glm-dsa/make_reference.py --weights-only

Weights (not activations) are bit-reproducible only with the same transformers/torch versions
and CPU RNG. `test_weights_expert_names` skips when the file is absent.

## WEIGHTS ARE RANDOM, NOT REAL

The model is built with random-init weights (`torch.manual_seed(0)`, the HF
`_init_weights` defaults, float32). The released checkpoint is FP8 and layer 3 alone is
a 288-expert MoE, so loading real shards was impractical. These fixtures therefore test
**wiring and op semantics** (mHC streams, KDA/DSA/MoE math given identical weights),
NOT real-model values. A consumer loads the identical weights from `weights4.safetensors`
(see above) and compares against these activations.

## Contents (all float32)

| key | shape | meaning |
|---|---|---|
| layer0..layer3 | (16, 4, 4096) | output of each decoder layer: S x mHC streams x hidden (forward hook on the layer; batch dim squeezed) |
| final | (16, 4096) | after `hc_head` + final norm (4 streams collapsed) |

Prompt: token ids 1..16, no attention mask, no cache, eager attention.

## Config remap (known issue)

The released config.json labels DSA layers `deepseek_sparse_attention`, but the HF
modeling dispatches on `linear_attention` and `indexed_attention`. The generator remaps
`deepseek_sparse_attention` -> `indexed_attention` in `layer_types` before building the
model. The first 4 entries of `layer_types`, `mlp_layer_types`, `indexer_types` are kept,
`num_hidden_layers=4`, `linear_attn_config.kda_layers=[0,1,2]`, `full_attn_layers=[3]`;
all other dims are unchanged from the official config
(https://huggingface.co/zai-org/GLM-5.3-Flash/raw/main/config.json, `text_config`).

## Environment used

transformers 5.23.0, torch 2.15.0+cpu, safetensors 0.8.0 (CPU reference host,
`~/glm53-ref`). `causal_conv1d` and `flash-linear-attention` are NOT installed, so HF used
its reference PyTorch fallbacks for conv and `chunk_kda`. The script stubs out `torchvision`/`torchaudio`
(user-site builds there are ABI-mismatched with the CPU torch and unused by this text model).

## Regenerate

    ~/glm53-ref/bin/python tests/glm-dsa/make_reference.py --out tests/glm-dsa/fixtures/layers4.safetensors

(also writes weights4.safetensors; fetches the official config from HF; pass `--config path/to/config.json` to use a local copy; ~15 s, ~15 GB RAM, CPU).

## Test requirements

`tests/glm-dsa/test_fixture_shapes.py` hard-imports `numpy`, `safetensors` and `pytest`; if any is
missing the tests ERROR (they never skip). Run with e.g. `~/glm53-ref/bin/python -m pytest tests/glm-dsa -v`.

`weights4.names.json` (committed, small) lists the exported weight names/shapes/dtypes;
`released_names_layers_0_3.json` is the subset of the released checkpoint index (names only,
layers 0-3, experts 0-15) it is tested against. Expected differences: released `*.weight_scale_inv`
FP8 scales are not exported; routed experts 16-287, layers 4-44 and MTP layer 45 are omitted.

## Handoff to Task 3 (loader contract for the converter output)

- `blk.N.indexer.k_norm.bias` is written by the converter (the bias is real); the loader must create it:
  `create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "bias", i), {indexer_head_dim}, 0)`. Otherwise the model-loader's
  "wrong number of tensors" check rejects the GGUF.
- `hc_{attn,ffn}_{fn,base,scale}` and `indexer.kpool_ape` / `indexer.kpool_gate` are written WITHOUT a `.weight`
  suffix: create them with `tn(LLM_TENSOR_..., i)` and no suffix. All other indexer tensors and `indexer.k_norm`
  use `"weight"`. Pinned by `test_converter_output_naming_convention`.

## blocks4.safetensors (committed, ~14 MB) - block-level captures

Same truncated 16-expert seed-0 model and token ids 1..16, captured with forward hooks (nothing in
transformers is edited; `causal_conv1d_fn` and `chunk_kimi_delta_attention` are wrapped as module globals
for the run only). Batch dim squeezed, float32 unless stated. `blocks4.names.json` lists names/shapes/dtypes.
Regenerate (also rewrites layers4/weights4 bit-identical in tensor values): `make_reference.py`;
blocks only: `make_reference.py --blocks-only`.

Per layer L in 0..3 (S=16):

| key | shape | meaning |
|---|---|---|
| L.attn_in | [16,4096] | output of input_layernorm (what the attention/KDA block receives) |
| L.attn_out | [16,4096] | attention/KDA output `a`, before the mHC expand |
| L.attn_hc_pre / _post | [16,4] | mHC weights. `pre` is consumed inside HF's HyperConnection.forward, so it is recomputed in the hook with the module's own params and asserted to reproduce the collapsed input (atol 1e-5) |
| L.attn_hc_C | [16,4,4] | Sinkhorn-normalised comb matrix; expand: `X'[:,j] = post[:,j]*a + sum_i C[:,i,j]*X[:,i]` |
| L.ffn_hc_pre / _post / _C | as above | same for the ffn half |
| L.mlp_in | [16,4096] | post_attention_layernorm output |
| L.mlp_out | [16,4096] | dense MLP / MoE output (incl. shared expert for layer 3) |

Layer 3 (MoE): `3.moe_router_logits` [16,16] f32; `3.moe_topk_idx` [16,8] **int64** (HF `topk(sorted=False)`
order, paired with topk_w); `3.moe_topk_w` [16,8] f32 after sum-normalisation and x2.5; `3.shared_out` [16,4096].
Layer 3 (DSA): `3.idx_topk` [16,2051] **int32**, -1 invalid. Layout: 4 pool slots x 4 tokens (positions 0-15,
-1 where a pool is invalid for that query), then the incomplete tail (positions 16-18), then -1 padding;
-1 is therefore NOT confined to a trailing region. `3.q`,`3.k`,`3.v` [16,64,256]; `3.qr` [16,1536] (q_a_layernorm out);
`3.ckv` [16,512] (kv_a_layernorm out).
Layer 0 (KDA): `0.kda_qkv_conv` [16,24576] (depthwise conv + SiLU, q|k|v concatenated); `0.kda_g` [16,64,128]
(forget gate, = -5*sigmoid(...)); `0.kda_beta` [16,64] (sigmoid of b_proj); `0.kda_state_final` [64,128,128] f32
(forced `output_final_state=True` on the chunk call; numerically no change to the forward).
All requested keys were captured.

## dsa_t*.safetensors (committed, 0.2-4 MB) - ragged-length and reduced-budget DSA captures

Layer-3 DSA keys only (`3.attn_in`, `3.attn_out`, `3.idx_topk`, `3.qr`, `3.ckv`, `3.q`, `3.k`, `3.v`), same seed-0 weights:

| file | prompt | config |
|---|---|---|
| dsa_t1 | token ids 1..1 | official index_topk 2048 (decode-like, no complete pool: the row is the tail only) |
| dsa_t13 | 1..13 | 2048. 3 complete pools: the incomplete pool is dropped from the pool section (slots 0-11), tail starts at slot 12 |
| dsa_t17 | 1..17 | 2048. 4 pools, tail at slot 16 |
| dsa_t16_k8 | 1..16 | `index_topk = 8` (2 pools of 4 selected, width 11): queries 7.. drop tokens (5 of 16 queries attend to fewer than t+1 tokens) |

A T = 13 run is NOT a prefix slice of the T = 16 run (pool section length depends on T). Regenerate, e.g.:
`make_reference.py --config fixtures/official_config_text.json --blocks-only --dsa-only --seq 13 --blocks-out fixtures/dsa_t13.safetensors`
(`--index-topk 8` for the reduced budget). layers4/blocks4/weights4 regenerate bit-identical with the unchanged defaults.

## logits4.safetensors (committed, ~9.9 MB) - reference logits for the full-model test

One key, `logits` [16, 154880] float32: `final @ lm_head.T` for the same seed-0 model and prompt (token ids 1..16), where `final`
is the layers4 `final` (hc_head mean + final norm) and `lm_head` is the separate seed-1 N(0, 0.02) matrix that weights4 exports as
`lm_head.weight` (the GGUF `output`). `lm_head` is not part of `Glm5NextTextModel` (HF puts it in the `ForCausalLM` wrapper), so the
generator multiplies by it explicitly. Existing keys and files are untouched. Regenerate (touches only this file):

    ~/glm53-ref/bin/python tests/glm-dsa/make_reference.py --config tests/glm-dsa/fixtures/official_config_text.json --logits-only

(the default full run also rewrites it). Used by `tests/test-glm-dsa-model-graph.cpp`.

## logits_seq.safetensors (decode reference)

Last-position logits of the prompts 1..L for L = 13..17 (keys `logits_13` .. `logits_17`, each [154880], float32; same seed-0
model and seed-1 lm_head as `logits4`; `logits_16` equals the last row of `logits4`). One HF forward per length, because the
pooled indexer of a longer pass is not the shorter prompt's computation. Used by `test-glm-dsa-decode` (incremental decode and
full single passes vs HF). Regenerate:

    ~/glm53-ref/bin/python tests/glm-dsa/make_reference.py --config tests/glm-dsa/fixtures/official_config_text.json --logits-seq 17
