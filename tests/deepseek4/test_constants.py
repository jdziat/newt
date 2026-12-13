"""gguf-py constants must contain every name tests/test-deepseek4-arch.cpp asserts (shared list: gguf_names.txt)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gguf-py"))

import gguf  # noqa: E402
from gguf.constants import Keys, MODEL_ARCH, MODEL_ARCH_NAMES, MODEL_TENSORS, TENSOR_NAMES  # noqa: E402

NAMES = Path(__file__).with_name("gguf_names.txt")


def _load():
    out = {"arch": set(), "kv": set(), "tensor": set()}
    for line in NAMES.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        what, name = line.split(" ", 1)
        out[what].add(name)
    return out


def test_arch_registered():
    assert MODEL_ARCH_NAMES[MODEL_ARCH.DEEPSEEK4] == "deepseek4"
    assert _load()["arch"] == {"deepseek4"}


def test_kv_keys_present():
    keys = {v.format(arch="deepseek4") for k, v in vars(Keys.DSV4).items() if not k.startswith("_")}
    want = _load()["kv"]
    assert want - keys == set(), f"missing KV keys: {sorted(want - keys)}"
    assert keys - want == set(), f"keys not in the shared list: {sorted(keys - want)}"


def test_tensor_names_present():
    got = {TENSOR_NAMES[t].replace("{bid}", "%d") for t in MODEL_TENSORS[MODEL_ARCH.DEEPSEEK4]}
    want = _load()["tensor"]
    assert want - got == set(), f"missing tensors: {sorted(want - got)}"
    assert got - want == set(), f"tensors not in the shared list: {sorted(got - want)}"


def test_tensor_names_format_for_layer_3():
    assert TENSOR_NAMES[gguf.MODEL_TENSOR.DSV4_ATTN_SINK].format(bid=3) == "blk.3.attn_sink"
