"""A tiny random llama GGUF (2 layers, 32-dim, byte-level vocab of 259 tokens) for the CPU tests of llama-finetune checkpointing."""
import os
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "gguf-py"))
import gguf  # noqa: E402


def make(path, seed=7, n_embd=32, n_layer=2, n_head=4, n_ff=64, n_ctx=64):
    rng = np.random.RandomState(seed)
    toks = [b"<unk>", b"<s>", b"</s>"] + [("<0x%02X>" % i).encode() for i in range(256)]
    n_vocab = len(toks)
    w = gguf.GGUFWriter(path, "llama")
    w.add_name("tiny-ckpt-test")
    w.add_context_length(n_ctx)
    w.add_embedding_length(n_embd)
    w.add_block_count(n_layer)
    w.add_feed_forward_length(n_ff)
    w.add_head_count(n_head)
    w.add_head_count_kv(n_head)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_rope_dimension_count(n_embd // n_head)
    w.add_vocab_size(n_vocab)
    w.add_tokenizer_model("llama")
    w.add_token_list(toks)
    w.add_token_scores([0.0] * n_vocab)
    w.add_token_types([gguf.TokenType.UNKNOWN, gguf.TokenType.CONTROL, gguf.TokenType.CONTROL] + [gguf.TokenType.BYTE] * 256)
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_unk_token_id(0)
    w.add_add_bos_token(True)

    def t(name, *shape, scale=0.08):
        w.add_tensor(name, (rng.randn(*shape) * scale).astype(np.float32))

    def ones(name, n):
        w.add_tensor(name, np.ones(n, dtype=np.float32))

    t("token_embd.weight", n_vocab, n_embd, scale=0.1)
    ones("output_norm.weight", n_embd)
    t("output.weight", n_vocab, n_embd, scale=0.1)
    for i in range(n_layer):
        ones("blk.%d.attn_norm.weight" % i, n_embd)
        for nm in ("attn_q", "attn_k", "attn_v", "attn_output"):
            t("blk.%d.%s.weight" % (i, nm), n_embd, n_embd)
        ones("blk.%d.ffn_norm.weight" % i, n_embd)
        t("blk.%d.ffn_gate.weight" % i, n_ff, n_embd)
        t("blk.%d.ffn_up.weight" % i, n_ff, n_embd)
        t("blk.%d.ffn_down.weight" % i, n_embd, n_ff)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def make_corpus(path, n_lines=60, seed=3):
    rng = np.random.RandomState(seed)
    words = ["alpha", "beta", "gamma", "delta", "llama", "ember", "river", "stone", "cedar", "lantern"]
    with open(path, "w") as f:
        for _ in range(n_lines):
            f.write(" ".join(words[i] for i in rng.randint(0, len(words), size=12)) + "\n")


if __name__ == "__main__":
    make(sys.argv[1])
