#!/usr/bin/env python3
"""Whole-model Python reference trace for the native QAT trainer (plan P6a / P6c): a tiny HF Qwen3 (random weights), the recipe of
scripts/littlebit/qat.py for a few steps in F32 on the CPU, with gradient accumulation, global-norm clipping, the cosine schedule,
AdamW and MeqMuon. tests/test-lbqat-train.cpp reads the directory and compares step for step.

Writes into DIR:
  dense.gguf     the teacher as a dense F32 GGUF (ggml names, no q/k permutation for qwen3), the input of the native trainer
  latents.gguf   the Dual-SVID init of the student (export_latents.py layout)
  ids.npy        int32 token ids, N_SEQ rows of SEQ tokens
  trace.gguf     F32 tensors: `<opt>/loss|kl|mse|gnorm` (one value per step), `<opt>/<param>` the parameters after the last step,
                 `step0/logits` (student logits of row 0 at init), `step0/teacher_logits`; kv `trace.rows` (the visited rows)
Run:  python3 make_model_trace.py DIR            (needs torch, transformers, gguf)
"""
import copy
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import export_latents as el  # noqa: E402
import littlebit as lb  # noqa: E402
import qat  # noqa: E402
import qat_opt as qo  # noqa: E402

N_EMBD, N_HEAD, N_HEAD_KV, HEAD_DIM, N_FF, N_LAYER, N_VOCAB = 64, 4, 2, 32, 96, 3, 50
SEQ, N_SEQ, STEPS, ACCUM = 24, 8, 3, 2
LR, MATRIX_LR, WARMUP, CLIP, LAM, BPW = 2e-3, 2e-3, 0.1, 1.0, 10.0, 1.5
ROWS = [3, 5, 0, 6, 2, 7]   # STEPS * ACCUM rows, in visit order


def build_teacher():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(7)
    cfg = Qwen3Config(vocab_size=N_VOCAB, hidden_size=N_EMBD, intermediate_size=N_FF, num_hidden_layers=N_LAYER,
                      num_attention_heads=N_HEAD, num_key_value_heads=N_HEAD_KV, head_dim=HEAD_DIM,
                      max_position_embeddings=256, rms_norm_eps=1e-6, rope_theta=10000.0, tie_word_embeddings=True,
                      attention_bias=False, use_cache=False)
    m = Qwen3ForCausalLM(cfg).float().eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "norm" in n:
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            elif "embed" in n:
                p.copy_(0.5 * torch.randn_like(p))
            else:
                p.copy_(torch.randn_like(p) / np.sqrt(p.shape[1]))
    return m


def ggml_tensors(m):
    out = {"token_embd.weight": m.model.embed_tokens.weight, "output_norm.weight": m.model.norm.weight}
    for i, L in enumerate(m.model.layers):
        out[f"blk.{i}.attn_norm.weight"] = L.input_layernorm.weight
        out[f"blk.{i}.ffn_norm.weight"] = L.post_attention_layernorm.weight
        out[f"blk.{i}.attn_q_norm.weight"] = L.self_attn.q_norm.weight
        out[f"blk.{i}.attn_k_norm.weight"] = L.self_attn.k_norm.weight
    for name, mod in m.named_modules():
        g = qat.ggml_name(name)
        if g is not None and isinstance(mod, torch.nn.Linear):
            out[g] = mod.weight
    return out


def write_dense(m, path):
    from gguf import GGUFWriter

    w = GGUFWriter(path, "qwen3")
    w.add_uint32("qwen3.block_count", N_LAYER)
    w.add_uint32("qwen3.context_length", 256)
    w.add_uint32("qwen3.embedding_length", N_EMBD)
    w.add_uint32("qwen3.feed_forward_length", N_FF)
    w.add_uint32("qwen3.attention.head_count", N_HEAD)
    w.add_uint32("qwen3.attention.head_count_kv", N_HEAD_KV)
    w.add_uint32("qwen3.attention.key_length", HEAD_DIM)
    w.add_uint32("qwen3.attention.value_length", HEAD_DIM)
    w.add_float32("qwen3.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_float32("qwen3.rope.freq_base", 10000.0)
    w.add_uint32("qwen3.vocab_size", N_VOCAB)
    w.add_string("tokenizer.ggml.model", "none")
    for n, t in ggml_tensors(m).items():
        w.add_tensor(n, t.detach().numpy().astype(np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


def student_from(teacher, dense_path):
    dense = qat._read_dense_linears(dense_path)
    s = copy.deepcopy(teacher)
    for p in s.parameters():
        p.requires_grad_(False)
    table = qat.littlebitify(s, dense, BPW, residual=True, log=lambda *_: None)
    return s, table


def run(opt_name, teacher, init_state, dense_path, ids):
    student, table = student_from(teacher, dense_path)
    for g, mod in table.items():   # the identical init for every optimizer
        mod.load_state_dict(init_state[g])
    named = [(f"{g}.{n}", p) for g, mod in sorted(table.items()) for n, p in mod.named_parameters()]
    opt = qo.build_optimizer(opt_name, named, LR, weight_decay=0.0, fused=False, seed=0, ed_lr=50.0, ed_bits=4, ed_cap=0.25,
                             ed_norm="none", nesterov=False, matrix_lr=MATRIX_LR)
    for gp in opt.param_groups:
        gp["base_lr"] = gp["lr"]
    params = [p for _, p in named]
    res = {k: [] for k in ("loss", "kl", "mse", "gnorm")}
    for step in range(STEPS):
        for gp in opt.param_groups:
            gp["lr"] = qat._lr_at(step, STEPS, gp["base_lr"], WARMUP)
        opt.zero_grad(set_to_none=True)
        lv = kv = mv = 0.0
        for mb in range(ACCUM):
            row = ROWS[step * ACCUM + mb]
            x = torch.as_tensor(ids[row * SEQ:(row + 1) * SEQ]).long()[None]
            with torch.no_grad():
                to = teacher(input_ids=x, output_hidden_states=True)
            so = student(input_ids=x, output_hidden_states=True)
            loss, parts = qat.distill_loss(so.logits, so.hidden_states[1:], to.logits, to.hidden_states[1:], lam=LAM)
            (loss / ACCUM).backward()
            lv += float(loss) / ACCUM; kv += float(parts["kl"]) / ACCUM; mv += float(parts["mse"]) / ACCUM
        gn = torch.nn.utils.clip_grad_norm_(params, CLIP)
        opt.step()
        res["loss"].append(lv); res["kl"].append(kv); res["mse"].append(mv); res["gnorm"].append(float(gn))
    final = {n: p.detach().numpy().copy() for n, p in named}
    return res, final, student


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    teacher = build_teacher()
    dense_path = os.path.join(out, "dense.gguf")
    write_dense(teacher, dense_path)
    _, table0 = student_from(teacher, dense_path)
    init_state = {g: copy.deepcopy(m.state_dict()) for g, m in table0.items()}
    el.write_latents({g: sd for g, sd in init_state.items()}, os.path.join(out, "latents.gguf"), BPW, True)
    rng = np.random.default_rng(11)
    ids = np.where(rng.random(N_SEQ * SEQ) < 0.15, rng.integers(0, N_VOCAB, N_SEQ * SEQ), (np.arange(N_SEQ * SEQ) * 7 + 3) % N_VOCAB).astype(np.int32)
    np.save(os.path.join(out, "ids.npy"), ids)

    from gguf import GGUFWriter

    w = GGUFWriter(os.path.join(out, "trace.gguf"), "lbqat-trace")
    student0, table = student_from(teacher, dense_path)
    for g, mod in table.items():
        mod.load_state_dict(init_state[g])
    x0 = torch.as_tensor(ids[:SEQ]).long()[None]
    with torch.no_grad():
        w.add_tensor("step0/logits", student0(input_ids=x0).logits[0].numpy().astype(np.float32))
        w.add_tensor("step0/teacher_logits", teacher(input_ids=x0).logits[0].numpy().astype(np.float32))
    for opt_name in ("adamw", "meqmuon"):
        res, final, _ = run(opt_name, teacher, init_state, dense_path, ids)
        print(opt_name, {k: [round(v, 5) for v in vs] for k, vs in res.items()})
        for k, vs in res.items():
            w.add_tensor(f"{opt_name}/{k}", np.asarray(vs, dtype=np.float32))
        for n, a in final.items():
            w.add_tensor(f"{opt_name}/{n}", np.ascontiguousarray(a, dtype=np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


if __name__ == "__main__":
    main()
