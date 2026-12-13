"""Expected token ids for test-tokenizer-0: HF `tokenizers` (the reference implementation of tokenizer.json) on a fixed prompt list.

Usage: make_tokenizer_fixtures.py TOKENIZER_JSON GGUF_PATH
  writes GGUF_PATH.inp / GGUF_PATH.out in the format tests/test-tokenizer-0.cpp reads (prompts joined by "\\n__ggml_vocab_test__\\n",
  one line of space-separated ids per prompt). The C++ harness tokenizes with parse_special=false, so special tokens are not in the prompts (the python test compares
the special-token table id by id instead).
"""
import sys
from pathlib import Path

from tokenizers import Tokenizer

PROMPTS = [
    "", " ", "Hello world", " Hello World!", "Hello, y'all! How are you?",
    "def f(x):\n    return x ** 2  # square\n",
    "for (int i = 0; i < n; ++i) { s += a[i]; }",
    "3 33 333 3333 33333 3.3 3..3 1234567890", "'ve 'RE I'll",
    "български на България",
    "我想在apple工作1314151天～", "こんにちは世界 カタカナ",
    "\U0001f680 (normal) \U0001f636‍\U0001f32b️ ✅ \U0001f999\U0001f999",
    "កាន់តែពិសេសអាច",
    "\n \n\n \n\n\n \t \t\t \t\n  \n   \n    \n     \n",
]


def main(tok_json: str, gguf_path: str):
    tok = Tokenizer.from_file(tok_json)
    outs = [" ".join(str(i) for i in tok.encode(p, add_special_tokens=False).ids) for p in PROMPTS]
    Path(gguf_path + ".inp").write_text("\n__ggml_vocab_test__\n".join(PROMPTS), encoding="utf-8")
    Path(gguf_path + ".out").write_text("\n".join(outs) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
