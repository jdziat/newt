#!/usr/bin/env python3
"""Write a tiny random qwen3 GGUF, convert it with convert_gguf.py, and keep the dense reconstruction.

Output in --out: dense-src.gguf (the random dense model), lb.gguf (LittleBit), dense.gguf (F32 reconstruction of
the same factors). tests/test-littlebit-model.cpp compares the logits of lb.gguf and dense.gguf.
Dimensions match the C++ test's synthetic model (they need not, but one set is easier to read).
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert_gguf  # noqa: E402

N_EMBD, N_HEAD, N_HEAD_KV, HEAD_DIM, N_FF, N_LAYER, N_VOCAB = 64, 4, 2, 32, 96, 3, 50


def write_dense(path, seed=5):
    from gguf import GGUFWriter

    rng = np.random.default_rng(seed)
    w = GGUFWriter(path, "qwen3")
    w.add_block_count(N_LAYER)
    w.add_context_length(256)
    w.add_embedding_length(N_EMBD)
    w.add_feed_forward_length(N_FF)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(N_HEAD_KV)
    w.add_key_length(HEAD_DIM)
    w.add_value_length(HEAD_DIM)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_rope_freq_base(10000.0)
    w.add_uint32("qwen3.vocab_size", N_VOCAB)
    w.add_tokenizer_model("none")

    def norm(n):
        return (1.0 + 0.1 * rng.standard_normal(n)).astype(np.float32)

    def lin(d_out, d_in):
        return (0.15 * rng.standard_normal((d_out, d_in))).astype(np.float16)

    w.add_tensor("token_embd.weight", (0.3 * rng.standard_normal((N_VOCAB, N_EMBD))).astype(np.float32))
    w.add_tensor("output_norm.weight", norm(N_EMBD))
    for i in range(N_LAYER):
        b = f"blk.{i}."
        w.add_tensor(b + "attn_norm.weight", norm(N_EMBD))
        w.add_tensor(b + "attn_q_norm.weight", norm(HEAD_DIM))
        w.add_tensor(b + "attn_k_norm.weight", norm(HEAD_DIM))
        w.add_tensor(b + "ffn_norm.weight", norm(N_EMBD))
        w.add_tensor(b + "attn_q.weight", lin(N_HEAD * HEAD_DIM, N_EMBD))
        w.add_tensor(b + "attn_k.weight", lin(N_HEAD_KV * HEAD_DIM, N_EMBD))
        w.add_tensor(b + "attn_v.weight", lin(N_HEAD_KV * HEAD_DIM, N_EMBD))
        w.add_tensor(b + "attn_output.weight", lin(N_EMBD, N_HEAD * HEAD_DIM))
        w.add_tensor(b + "ffn_gate.weight", lin(N_FF, N_EMBD))
        w.add_tensor(b + "ffn_up.weight", lin(N_FF, N_EMBD))
        w.add_tensor(b + "ffn_down.weight", lin(N_EMBD, N_FF))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--bpw", type=float, default=2.0)
    ap.add_argument("--act-bits", action="store_true", help="also write lb_a8.gguf and lb_a4.gguf (same factors, act bits 8 / 4)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    src = os.path.join(args.out, "dense-src.gguf")
    write_dense(src)
    st = convert_gguf.convert(src, os.path.join(args.out, "lb.gguf"), args.bpw,
                              dense_out=os.path.join(args.out, "dense.gguf"), log=lambda *_: None)
    print(f"fixture in {args.out}: {st['n_factored']} linears factorized")
    if args.act_bits:  # the same factors with the activation precision recorded (format minor 1): lb_a8.gguf, lb_a4.gguf
        for bits in (8, 4):
            convert_gguf.convert(src, os.path.join(args.out, f"lb_a{bits}.gguf"), args.bpw, log=lambda *_: None, act_bits=bits)


if __name__ == "__main__":
    main()
