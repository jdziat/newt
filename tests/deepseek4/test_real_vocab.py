"""Real DeepSeek-V4 vocabulary through the C++ tokenizer vs HF `tokenizers` (needs the untracked tests/deepseek4/hf/tokenizer.json, see fetch_config.py;
SKIPs loudly without it). The converter writes a vocab-only GGUF of the real tokenizer.json, test-tokenizer-0 (parse_special=false) tokenizes a
punctuation / unicode / code / whitespace prompt set and the ids must equal the HF ones.

Run: DSV4_TOKENIZER_BIN=<build>/bin/test-tokenizer-0 [DSV4_WORK_DIR=<dir>] python -I -m pytest -rs tests/deepseek4/test_real_vocab.py
"""
from __future__ import annotations

import json
import os
import random
import shutil
import string
import struct
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "gguf-py"))
sys.path.insert(0, str(HERE))

import gguf  # noqa: E402

HF = HERE / "hf"
REAL = HF / "tokenizer.json"
BIN = os.environ.get("DSV4_TOKENIZER_BIN", "")

pytestmark = [
    pytest.mark.skipif(not REAL.exists(), reason=f"SKIP: {REAL} is missing (fetch it with the raw-resolve URL in tests/deepseek4/fetch_config.py); the real-vocab tokenizer check did NOT run"),
    pytest.mark.skipif(not BIN or not Path(BIN).exists(), reason="SKIP: DSV4_TOKENIZER_BIN (test-tokenizer-0) not set; the real-vocab tokenizer check did NOT run"),
]

# the failing cases found by the Task 8.5 review, kept verbatim
KNOWN = [" ~", "a ~b", "x ~/y", "x ~ y", "a ~/b", "see https://example.com/a#f ~/.bashrc and more", "~", "a~b", "~~ ~~", " ~ ", "x\n~y"]


def sweep() -> list[str]:
    out = []
    for c in string.punctuation:
        out += [f" {c}", f"a {c}b", f"ab{c}cd", f"{c}", f"{c}x", f"\n{c}", f"x\n{c}y", f"  {c}{c}", f" {c}\n", f"1 {c} 2"]
    out += ["", " ", "  ", "\n", "\n\n", "\t", " \t\n ", "Hello, world!", "你好，世界", "café naïve über", "български", "\U0001f600 \U0001f680",
            "こんにちは カタカナ", "12345 6789 0", "3.14159 1e-5 0x7f", "สวัสดี", "अनुच्छेद"]
    return out


def code_lines(specials: set[str], n: int = 200) -> list[str]:
    files = sorted(list((ROOT / "src").glob("*.cpp")) + list((ROOT / "tests").glob("*.cpp")) + [ROOT / "convert_hf_to_gguf.py"] + list((ROOT / "common").glob("*.cpp")))
    rng = random.Random(0)
    pool = []
    for f in files:
        for ln in f.read_text(encoding="utf-8", errors="ignore").split("\n"):
            if 3 <= len(ln) <= 160 and "\r" not in ln and "__ggml_vocab_test__" not in ln and not any(s in ln for s in specials):
                pool.append(ln)
    return rng.sample(pool, n)


@pytest.fixture(scope="module")
def vocab_gguf():
    work = Path(os.environ.get("DSV4_WORK_DIR") or ROOT / "build-dsv4-realvocab")
    shutil.rmtree(work, ignore_errors=True)
    src = work / "model"
    src.mkdir(parents=True)
    for f in ("config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json"):
        shutil.copy(HF / f, src / f)
    h = b"{}      "
    (src / "empty.safetensors").write_bytes(struct.pack("<Q", len(h)) + h)   # DeepseekV4Model insists on one safetensors file
    out = work / "real-vocab.gguf"
    r = subprocess.run([sys.executable, "-I", str(ROOT / "convert_hf_to_gguf.py"), str(src), "--vocab-only", "--outfile", str(out)], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-3000:]
    return out


def test_real_vocab_token_types(vocab_gguf):
    """Pin the token-type table of the real vocab (1277 CONTROL, 6 USER_DEFINED, 127997 NORMAL)."""
    rd = gguf.GGUFReader(str(vocab_gguf))
    types = rd.fields["tokenizer.ggml.token_type"].contents()
    counts = {t.name: int(sum(1 for x in types if x == t)) for t in (gguf.TokenType.CONTROL, gguf.TokenType.USER_DEFINED, gguf.TokenType.NORMAL)}
    assert len(types) == 129280
    assert counts == {"CONTROL": 1277, "USER_DEFINED": 6, "NORMAL": 127997}, counts
    assert rd.fields["tokenizer.ggml.pre"].contents() == "deepseek-v3"


def test_real_vocab_ids_equal_hf(vocab_gguf):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(REAL))
    specials = {a["content"] for a in json.loads(REAL.read_text(encoding="utf-8"))["added_tokens"]}
    prompts = list(dict.fromkeys(KNOWN + sweep() + code_lines(specials)))
    prompts = [p for p in prompts if not any(s in p for s in specials)]
    base = str(vocab_gguf)
    Path(base + ".inp").write_text("\n__ggml_vocab_test__\n".join(prompts), encoding="utf-8")
    Path(base + ".out").write_text("\n".join(" ".join(map(str, tok.encode(p, add_special_tokens=False).ids)) for p in prompts) + "\n", encoding="utf-8")
    r = subprocess.run([BIN, base], capture_output=True, text=True, errors="replace")
    bad = [ln for ln in (r.stdout + r.stderr).splitlines() if "failed test" in ln]
    assert r.returncode == 0 and not bad, f"{len(bad)} of {len(prompts)} prompts differ from HF; first: {bad[:12]}"
