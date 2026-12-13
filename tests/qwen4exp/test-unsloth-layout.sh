#!/bin/sh
# The loader reads unsloth's Qwen4 layout (fused attn_qkv_gate / ssm_beta_alpha / hc_*_down_inject, tokenizer pre "qwen4"): a tiny fixture fused with
# gguf_subset.py --fuse must give exactly the held-out loss of the same fixture in our own layout.
#   usage: test-unsloth-layout.sh BIN_DIR TINY_F32.gguf
set -eu
bin=$1; src=$2; here=$(dirname "$0"); tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
yes "the quick brown fox jumps over the lazy dog 12345" | head -400 | head -c 20000 > "$tmp/data.txt"
python3 "$here/gguf_subset.py" "$src" "$tmp/plain.gguf" --layers 0-3
python3 "$here/gguf_subset.py" "$src" "$tmp/fused.gguf" --layers 0-3 --fuse --tokenizer-pre qwen4
loss() { (cd "$bin" && LD_LIBRARY_PATH=. ./llama-heldout-eval -m "$1" -f "$tmp/data.txt" -c 64 --windows 4 -t 4 2>&1 | sed -n 's/^heldout .* loss \([0-9.]*\) windows.*/\1/p'); }
a=$(loss "$tmp/plain.gguf"); b=$(loss "$tmp/fused.gguf")
[ -n "$a" ] && [ "$a" = "$b" ] || { echo "FAIL plain=$a fused=$b"; exit 1; }
echo "PASS loss $a"
