#!/usr/bin/env python3
"""Write a tiny random granitemoe GGUF, convert it with granite_moe.py, and keep the dense reconstruction.

Output in --out: dense-src.gguf (the random dense model), lb.gguf (LittleBit with per-expert factors), dense.gguf (F32
reconstruction of the same factors). tests/test-littlebit-moe.cpp compares the logits of lb.gguf and dense.gguf.
The dimensions match the C++ test's synthetic model.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import granite_moe  # noqa: E402

N_EMBD, N_HEAD, N_HEAD_KV, HEAD_DIM, N_FF, N_LAYER, N_VOCAB, N_EXPERT, N_USED = 64, 4, 2, 16, 32, 2, 50, 6, 2


def write_dense(path, seed=5):
    from gguf import GGUFWriter

    rng = np.random.default_rng(seed)
    w = GGUFWriter(path, "granitemoe")
    w.add_block_count(N_LAYER)
    w.add_context_length(256)
    w.add_embedding_length(N_EMBD)
    w.add_feed_forward_length(N_FF)
    w.add_expert_feed_forward_length(N_FF)
    w.add_expert_count(N_EXPERT)
    w.add_expert_used_count(N_USED)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(N_HEAD_KV)
    w.add_rope_dimension_count(HEAD_DIM)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_rope_freq_base(10000.0)
    w.add_uint32("granitemoe.vocab_size", N_VOCAB)
    w.add_embedding_scale(2.0)
    w.add_residual_scale(0.4)
    w.add_logit_scale(3.0)
    w.add_attention_scale(0.2)
    w.add_tokenizer_model("none")

    def norm(n):
        return (1.0 + 0.1 * rng.standard_normal(n)).astype(np.float32)

    def lin(*shape):
        return (0.15 * rng.standard_normal(shape)).astype(np.float16)

    w.add_tensor("token_embd.weight", (0.3 * rng.standard_normal((N_VOCAB, N_EMBD))).astype(np.float32))
    w.add_tensor("output_norm.weight", norm(N_EMBD))
    for i in range(N_LAYER):
        b = f"blk.{i}."
        w.add_tensor(b + "attn_norm.weight", norm(N_EMBD))
        w.add_tensor(b + "ffn_norm.weight", norm(N_EMBD))
        w.add_tensor(b + "attn_q.weight", lin(N_HEAD * HEAD_DIM, N_EMBD))
        w.add_tensor(b + "attn_k.weight", lin(N_HEAD_KV * HEAD_DIM, N_EMBD))
        w.add_tensor(b + "attn_v.weight", lin(N_HEAD_KV * HEAD_DIM, N_EMBD))
        w.add_tensor(b + "attn_output.weight", lin(N_EMBD, N_HEAD * HEAD_DIM))
        w.add_tensor(b + "ffn_gate_inp.weight", (rng.standard_normal((N_EXPERT, N_EMBD))).astype(np.float32))
        w.add_tensor(b + "ffn_gate_exps.weight", lin(N_EXPERT, N_FF, N_EMBD))
        w.add_tensor(b + "ffn_up_exps.weight", lin(N_EXPERT, N_FF, N_EMBD))
        w.add_tensor(b + "ffn_down_exps.weight", lin(N_EXPERT, N_EMBD, N_FF))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--bpw", type=float, default=2.0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    src = os.path.join(args.out, "dense-src.gguf")
    write_dense(src)
    st = granite_moe.convert(src, os.path.join(args.out, "lb.gguf"), args.bpw,
                             dense_out=os.path.join(args.out, "dense.gguf"), log=lambda *_: None)
    print(f"fixture in {args.out}: {st['n_factored']} tensors factorized ({st['n_stacks']} expert stacks)")


if __name__ == "__main__":
    main()
