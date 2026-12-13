"""Qwen4-35B-A3B HF -> GGUF converter tests.

Qwen4-35B-A3B (HF class Qwen4MoeForConditionalGeneration, model_type qwen4_moe) is mapped onto the existing `qwen4exp` architecture
(the converter class Qwen4ExpTextModel that already converts Qwen3.8-Flash-Next). These tests use NO model weights:

  * tests/fixtures/qwen4-35b-a3b-index-names.json holds the 1466 tensor names of the real BF16 model.safetensors.index.json.
  * tests/qwen4exp/make_tiny_checkpoint.py --family qwen4 writes a checkpoint with EXACTLY those names at hidden size 64, keeping the real
    per-layer ratios (16 query / 2 KV heads of 256, GDN 4 : 8 key : value heads of 128, indexer 4 x 128, 128 PLE shards, top-8 routing)
    and the real file layout (tokenizer in tokenizer-compat/, a remote-code Qwen4Tokenizer config at the root, the compat chat template).
  * The converter runs on it in-process with modify_tensors wrapped so every HF name's outcome is recorded.

Run: python3 -m pytest tests/test_convert_qwen4.py   (needs torch, numpy, gguf-py; transformers is NOT required for the compat layout)
Tests that read the real reference files in $QWEN4_REF_DIR (treated as local reference data) skip when that directory is absent.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "gguf-py"))
sys.path.insert(0, str(ROOT))

import gguf  # noqa: E402

FIXTURE = HERE / "fixtures" / "qwen4-35b-a3b-index-names.json"
TEMPLATE = ROOT / "models" / "templates" / "Qwen-Qwen4-35B-A3B.jinja"
REAL_REF = pathlib.Path(os.environ.get("QWEN4_REF_DIR", pathlib.Path.home() / "qwen4-ref" / "bf16"))


@pytest.fixture(scope="session")
def real_names():
    d = json.loads(FIXTURE.read_text())
    assert d["n_names"] == len(d["names"]) == 1466
    return d["names"]


@pytest.fixture(scope="session")
def cvt():
    import convert_hf_to_gguf
    return convert_hf_to_gguf


def make_ck(out: pathlib.Path, family: str = "qwen4") -> pathlib.Path:
    r = subprocess.run([sys.executable, "-P", str(HERE / "qwen4exp" / "make_tiny_checkpoint.py"), str(out), "--family", family],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    return out


@pytest.fixture(scope="session")
def ck(tmp_path_factory):
    return make_ck(tmp_path_factory.mktemp("q4ck") / "ck")


def make_model(cvt, ck_dir, out):
    hparams = cvt.ModelBase.load_hparams(ck_dir, False)
    arch = cvt.get_model_architecture(hparams, cvt.ModelType.TEXT)
    model_class = cvt.ModelBase.from_model_architecture(arch, model_type=cvt.ModelType.TEXT)
    return model_class(ck_dir, gguf.LlamaFileType.ALL_F32, out, is_big_endian=False, use_temp_file=False, eager=False,
                       metadata_override=None, model_name=None, split_max_tensors=0, split_max_size=0, dry_run=False,
                       small_first_shard=False, remote_hf_model_id=None, disable_mistral_community_chat_template=False,
                       sentence_transformers_dense_modules=False)


def run_converter(cvt, ck_dir: pathlib.Path, out: pathlib.Path, record: dict | None = None, vocab_only: bool = False):
    """In-process conversion (the same construction as convert_hf_to_gguf.main) with Qwen4ExpTextModel.modify_tensors recorded."""
    import torch
    cls = cvt.Qwen4ExpTextModel
    orig = cls.modify_tensors

    def recording(self, data_torch, name, bid):
        outs = []
        for new_name, t in orig(self, data_torch, name, bid):
            outs.append(new_name)
            yield new_name, t
        if record is not None:
            record[name] = outs

    cls.modify_tensors = recording
    try:
        with torch.inference_mode():
            hparams = cvt.ModelBase.load_hparams(ck_dir, False)
            arch = cvt.get_model_architecture(hparams, cvt.ModelType.TEXT)
            model_class = cvt.ModelBase.from_model_architecture(arch, model_type=cvt.ModelType.TEXT)
            inst = model_class(ck_dir, gguf.LlamaFileType.ALL_F32, out, is_big_endian=False, use_temp_file=False, eager=False,
                               metadata_override=None, model_name=None, split_max_tensors=0, split_max_size=0, dry_run=False,
                               small_first_shard=False, remote_hf_model_id=None, disable_mistral_community_chat_template=False,
                               sentence_transformers_dense_modules=False)
            if vocab_only:
                inst.write_vocab()
            else:
                inst.write()
        return model_class
    finally:
        cls.modify_tensors = orig


@pytest.fixture(scope="session")
def converted(cvt, ck, tmp_path_factory):
    out = tmp_path_factory.mktemp("q4out") / "tiny.gguf"
    rec: dict = {}
    model_class = run_converter(cvt, ck, out, rec)
    return {"path": out, "record": rec, "model_class": model_class, "reader": gguf.GGUFReader(str(out))}


def kv(reader, key):
    return reader.fields[key].contents()


def arr(reader, key):
    return list(kv(reader, key))


# ---------------------------------------------------------------------------------------------------------------------------------
# 1. config + tensor-name mapping
# ---------------------------------------------------------------------------------------------------------------------------------

def test_tiny_checkpoint_has_exactly_the_real_index_names(ck, real_names):
    idx = json.loads((ck / "model.safetensors.index.json").read_text())["weight_map"]
    assert sorted(idx) == sorted(real_names)


def test_qwen4_architecture_name_resolves_to_the_qwen4exp_converter(cvt, converted):
    cls = cvt.ModelBase.from_model_architecture("Qwen4MoeForConditionalGeneration", model_type=cvt.ModelType.TEXT)
    assert cls is cvt.Qwen4ExpTextModel
    assert converted["model_class"] is cvt.Qwen4ExpTextModel
    # the pre-existing Qwen3.8 name still resolves to the same class
    assert cvt.ModelBase.from_model_architecture("Qwen4ExpForConditionalGeneration", model_type=cvt.ModelType.TEXT) is cls


def test_every_real_tensor_name_maps_or_is_in_the_documented_ignore_list(cvt, converted, real_names):
    rec = converted["record"]
    cls = cvt.Qwen4ExpTextModel
    assert sorted(rec) == sorted(real_names), "the converter did not see every name of the real index exactly once"
    unmapped = [n for n in real_names if not rec[n]]
    # a name that produces no GGUF tensor must be on the documented ignore list, or be a PLE shard folded into the one table
    undocumented = [n for n in unmapped if cls.hf_tensor_ignore_reason(n) is None and ".ngram_embedding.shard_" not in n]
    assert undocumented == [], f"{len(undocumented)} tensors silently dropped: {undocumented[:8]}"
    # and an ignore-listed name must really produce nothing (the list is not a no-op label)
    assert [n for n in real_names if cls.hf_tensor_ignore_reason(n) is not None and rec[n]] == []
    reasons = collections.Counter(cls.hf_tensor_ignore_reason(n) for n in real_names if cls.hf_tensor_ignore_reason(n))
    assert sorted(reasons.values()) == [3, 31, 333], reasons


def test_tensor_count_check_against_the_index(converted, real_names):
    rec, reader = converted["record"], converted["reader"]
    n_ignored = sum(1 for n in real_names if not rec[n] and ".ngram_embedding.shard_" not in n)
    shards = [n for n in real_names if ".ngram_embedding.shard_" in n]
    assert (n_ignored, len(shards)) == (367, 128)           # 31 mtp + 333 visual + 3 int64 hash constants; 128 PLE row shards
    assert not any(rec[n] for n in shards)                   # no shard flows through modify_tensors: the last one registers ONE chunked table
    assert [t.name for t in reader.tensors].count("per_layer_token_embd.weight") == 1   # with the writer (W5: written shard by shard)
    mapped = len(real_names) - n_ignored - len(shards)       # 971 one-to-one tensors
    trunk = [n for n in real_names if n.startswith("model.language_model.")]
    fused = sum(1 for n in trunk if n.endswith("mlp.experts.gate_up_proj"))                 # gate_up -> gate_exps + up_exps
    split = sum(1 for n in trunk if n.endswith("self_attn.indexer.index_qk_proj.weight"))   # one projection -> indexer q and k
    expected = mapped + 1 + fused + split
    assert expected == 1022
    assert len(reader.tensors) == expected
    names = [t.name for t in reader.tensors]
    assert len(set(names)) == len(names), "duplicate GGUF tensor names"
    # every emitted GGUF name came from some HF name's record, and nothing else was written
    produced = sorted([x for outs in rec.values() for x in outs] + ["per_layer_token_embd.weight"])
    assert produced == sorted(names)


def test_gguf_hparams_at_the_qwen4_geometry(converted):
    r = converted["reader"]
    a = "qwen4exp"
    assert kv(r, "general.architecture") == a
    # geometry that differs from Qwen3.8-Flash-Next: 40 layers, 16 query / 2 KV heads, 256 experts' ratio top-8, GDN 4 : 8 (K : V = 1 : 2)
    assert kv(r, f"{a}.block_count") == 40
    assert kv(r, f"{a}.attention.head_count") == 16
    assert kv(r, f"{a}.attention.head_count_kv") == 2
    assert kv(r, f"{a}.attention.key_length") == 256
    assert kv(r, f"{a}.expert_count") == 16
    assert kv(r, f"{a}.expert_used_count") == 8
    assert kv(r, f"{a}.full_attention_interval") == 4
    assert kv(r, f"{a}.ssm.group_count") == 4          # linear_num_key_heads
    assert kv(r, f"{a}.ssm.time_step_rank") == 8       # linear_num_value_heads
    assert kv(r, f"{a}.ssm.state_size") == 128
    assert kv(r, f"{a}.ssm.inner_size") == 8 * 128
    assert kv(r, f"{a}.hyper_connection.count") == 4
    assert kv(r, f"{a}.hyper_connection.low_rank") == 16
    assert kv(r, f"{a}.rope.dimension_count") == 64    # 256 * partial_rotary_factor 0.25
    assert list(kv(r, f"{a}.rope.dimension_sections"))[:3] == [11, 11, 10]
    ratios = list(kv(r, f"{a}.attention.compress_ratios"))
    assert ratios == [0, 0, 0, 4] * 10                 # the indexer exists on the 10 full-attention layers only
    assert kv(r, f"{a}.attention.indexer.head_count") == 4
    assert kv(r, f"{a}.attention.indexer.key_length") == 128
    assert kv(r, f"{a}.attention.indexer.top_k") == 2048
    assert kv(r, f"{a}.ple.layers") is not None and list(kv(r, f"{a}.ple.layers")) == [1]   # ple_layer_ids [2] is one-based
    assert kv(r, f"{a}.ple.image_token_id") == 11      # the top-level image_token_id survives the text_config merge


def test_ple_shards_are_concatenated_in_index_order(converted, ck):
    import numpy as np
    from safetensors import safe_open
    rd = converted["reader"]
    ple = next(t for t in rd.tensors if t.name == "per_layer_token_embd.weight")
    got = np.asarray(ple.data)
    idx = json.loads((ck / "model.safetensors.index.json").read_text())["weight_map"]
    pre = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_"
    rows = []
    for k in range(128):
        key = f"{pre}{k}.weight"
        with safe_open(str(ck / idx[key]), "pt") as f:
            rows.append(f.get_tensor(key).float().numpy())
    want = np.concatenate(rows, axis=0)
    assert got.shape == want.shape
    assert np.array_equal(got, want)


def test_converter_never_imports_the_remote_tokenizer_code(ck, converted):
    # the checkpoint root ships tokenization_qwen4.py (needs trust_remote_code); it writes this file if anything imports it
    assert not (ck / "REMOTE_CODE_RAN").exists()


# ---------------------------------------------------------------------------------------------------------------------------------
# 2. tokenizer + chat template
# ---------------------------------------------------------------------------------------------------------------------------------

def test_vocab_comes_from_tokenizer_compat_and_matches_the_root_layout_conversion(cvt, ck, converted, tmp_path):
    """The same tokenizer written in the old root layout (Qwen2Tokenizer, AutoTokenizer path) must give identical GGUF vocab KVs."""
    r = converted["reader"]
    tokens = kv(r, "tokenizer.ggml.tokens")
    assert kv(r, "tokenizer.ggml.model") == "gpt2"
    assert kv(r, "tokenizer.ggml.pre") == "qwen35"
    assert len(tokens) == 512
    assert tokens[:12] == ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>",
                           "<tool_response>", "</tool_response>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>"]
    types = arr(r, "tokenizer.ggml.token_type")
    assert types[:12] == [gguf.TokenType.CONTROL] * 12
    assert kv(r, "tokenizer.ggml.eos_token_id") == 2       # <|im_end|>
    assert kv(r, "tokenizer.ggml.padding_token_id") == 0   # <|endoftext|>
    # reference: the SAME tokenizer.json in the root layout, loaded through AutoTokenizer (the existing qwen4exp path)
    root_ck = make_ck(tmp_path / "rootck", family="qwen4exp")
    ref_out = tmp_path / "root.gguf"
    run_converter(cvt, root_ck, ref_out, vocab_only=True)
    ref = gguf.GGUFReader(str(ref_out))
    for key in ("tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.merges"):
        assert arr(r, key) == arr(ref, key), key
    for key in ("tokenizer.ggml.pre", "tokenizer.ggml.eos_token_id", "tokenizer.ggml.padding_token_id"):
        assert kv(r, key) == kv(ref, key), key


def test_chat_template_is_embedded_byte_for_byte(converted):
    tmpl = kv(converted["reader"], "tokenizer.chat_template")
    assert tmpl == TEMPLATE.read_text(encoding="utf-8")
    # the Qwen4 specifics the plan names: always-on system line, tool role, generation prompt ending in <think> without a newline
    assert "Reasoning effort is set to " in tmpl
    assert "<|im_start|>tool\\n" in tmpl
    assert "{{- '<think>' -}}" in tmpl


@pytest.mark.skipif(not (REAL_REF / "tokenizer-compat" / "tokenizer.json").is_file(), reason="W0 reference files not present")
def test_repo_template_is_the_pinned_compat_template():
    pinned = (REAL_REF / "tokenizer-compat" / "chat_template.jinja").read_bytes()
    assert hashlib.sha256(pinned).hexdigest().startswith("33d8fe1c")   # pinned reference hash
    assert TEMPLATE.read_bytes() == pinned


@pytest.mark.skipif(not (REAL_REF / "tokenizer-compat" / "tokenizer.json").is_file(), reason="W0 reference files not present")
def test_real_vocab_converts_with_the_qwen35_pre_tokenizer_hash(cvt, tmp_path):
    """vocab-only conversion of the REAL Qwen4-35B-A3B repo files (config + tokenizer-compat, no weights), no remote code."""
    out = tmp_path / "vocab.gguf"
    d = tmp_path / "realvocab"          # config + tokenizer files only: the tensors are not needed to write the vocabulary
    d.mkdir()
    shutil.copy(REAL_REF / "config.json", d / "config.json")
    shutil.copy(REAL_REF / "tokenizer_config.json", d / "tokenizer_config.json")
    shutil.copytree(REAL_REF / "tokenizer-compat", d / "tokenizer-compat")
    inst = make_model(cvt, d, out)
    inst.set_vocab()
    inst.gguf_writer.write_header_to_file(path=out)
    inst.gguf_writer.write_kv_data_to_file()
    inst.gguf_writer.close()
    rd = gguf.GGUFReader(str(out))
    tokens = kv(rd, "tokenizer.ggml.tokens")
    assert len(tokens) == 248320                              # config vocab_size, padded with [PADn] after the 248077 real ids
    assert kv(rd, "tokenizer.ggml.pre") == "qwen35"
    assert tokens[248044:248047] == ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    assert tokens[248068] == "<think>"
    types = arr(rd, "tokenizer.ggml.token_type")
    assert types[248044] == gguf.TokenType.CONTROL and types[248068] == gguf.TokenType.CONTROL
    assert types[0] == gguf.TokenType.NORMAL and types[248100] == gguf.TokenType.UNUSED
    assert len(list(kv(rd, "tokenizer.ggml.merges"))) == 247587
    assert kv(rd, "tokenizer.ggml.eos_token_id") == 248046
    assert kv(rd, "tokenizer.ggml.padding_token_id") == 248044
    assert kv(rd, "tokenizer.chat_template") == TEMPLATE.read_text(encoding="utf-8")


@pytest.mark.skipif(not (REAL_REF / "tokenizer-compat" / "tokenizer.json").is_file(), reason="W0 reference files not present")
def test_real_tokenizer_hash_is_the_one_the_converter_names_qwen35():
    """The converter's pre-tokenizer check by regex structure must agree with the hash it uses for every public Qwen3.5 vocab."""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(REAL_REF / "tokenizer-compat" / "tokenizer.json"))
    src = (ROOT / "convert_hf_to_gguf.py").read_text()
    import ast
    chktxt = next(n.value.value for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)
                  and n.targets[0].__class__ is ast.Name and n.targets[0].id == "chktxt")
    ids = tok.encode(chktxt).ids
    h = hashlib.sha256(str(ids).encode()).hexdigest()
    m = re.search(r'chkhsh == "([0-9a-f]{64})":\n(?:\s*#.*\n)*\s*res = "qwen35"', src)
    assert m and m.group(1) == h


# ---------------------------------------------------------------------------------------------------------------------------------
# 6. chunked PLE table (W5): the real table is 128 shards x 1,250,028 rows x 128 = 20.48 G elements; the converter must evaluate ONE shard at
#    a time when the writer asks for the bytes, never hold the table (82 GB as float32).
# ---------------------------------------------------------------------------------------------------------------------------------

def _convert_with_ftype(cvt, ck_dir, out, ftype, shard_hook=None):
    import torch
    with torch.inference_mode():
        hparams = cvt.ModelBase.load_hparams(ck_dir, False)
        arch = cvt.get_model_architecture(hparams, cvt.ModelType.TEXT)
        model_class = cvt.ModelBase.from_model_architecture(arch, model_type=cvt.ModelType.TEXT)
        inst = model_class(ck_dir, ftype, out, is_big_endian=False, use_temp_file=False, eager=False,
                           metadata_override=None, model_name=None, split_max_tensors=0, split_max_size=0, dry_run=False,
                           small_first_shard=False, remote_hf_model_id=None, disable_mistral_community_chat_template=False,
                           sentence_transformers_dense_modules=False)
        if shard_hook is not None:
            shard_hook(inst)
        inst.write()
    return gguf.GGUFReader(str(out))


@pytest.mark.parametrize("ftype,qt", [(gguf.LlamaFileType.MOSTLY_BF16, gguf.GGMLQuantizationType.BF16),
                                      (gguf.LlamaFileType.MOSTLY_F16, gguf.GGMLQuantizationType.F16),
                                      (gguf.LlamaFileType.ALL_F32, gguf.GGMLQuantizationType.F32),
                                      # the tiny fixture's 16-wide rows are below one Q8_0 block: F16, as ModelBase.prepare_tensors does
                                      (gguf.LlamaFileType.MOSTLY_Q8_0, gguf.GGMLQuantizationType.F16)])
def test_ple_table_is_written_shard_by_shard_in_every_output_type(cvt, ck, tmp_path, ftype, qt):
    import numpy as np
    # the table written at output type T must equal quantize(concatenate(shards), T): shard-wise quantization is exact because every
    # row (128 = 4 Q8_0 blocks) is quantized independently
    from safetensors import safe_open
    rd = _convert_with_ftype(cvt, ck, tmp_path / "t.gguf", ftype)
    ple = next(t for t in rd.tensors if t.name == "per_layer_token_embd.weight")
    assert ple.tensor_type == qt
    idx = json.loads((ck / "model.safetensors.index.json").read_text())["weight_map"]
    pre = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_"
    rows = []
    for k in range(128):
        key = f"{pre}{k}.weight"
        with safe_open(str(ck / idx[key]), "pt") as f:
            rows.append(f.get_tensor(key).float().numpy())
    want = gguf.quants.quantize(np.concatenate(rows, axis=0), qt)
    assert np.asarray(ple.data).view(np.uint8).reshape(-1).tobytes() == np.ascontiguousarray(want).view(np.uint8).reshape(-1).tobytes()


@pytest.mark.parametrize("qt", [gguf.GGMLQuantizationType.Q8_0, gguf.GGMLQuantizationType.BF16])
def test_chunked_table_at_the_real_row_width_equals_whole_table_quantization(cvt, qt, tmp_path):
    import numpy as np
    import torch
    rng = np.random.default_rng(3)
    shards = [torch.from_numpy(rng.standard_normal((5 + k, 128)).astype(np.float32) * 3) for k in range(4)]
    def dump(order):
        with open(tmp_path / "t.bin", "wb") as f:
            cvt._ChunkedRowTable(order, qt).tofile(f)
        return (tmp_path / "t.bin").read_bytes()

    t = cvt._ChunkedRowTable(shards, qt)
    got = dump(shards)
    want = gguf.quants.quantize(np.concatenate([s.numpy() for s in shards]), qt)
    assert t.nbytes == want.nbytes == len(got)
    assert got == want.tobytes()
    assert dump(shards[::-1]) != got      # RED: a different shard order is a different byte stream


def test_ple_table_never_holds_more_than_one_shard(cvt, ck, tmp_path):
    # the chunked table counts the shards it has evaluated at the same time; the whole-table path would show 128
    live = {"now": 0, "peak": 0}
    _convert_with_ftype(cvt, ck, tmp_path / "t.gguf", gguf.LlamaFileType.MOSTLY_BF16,
                        shard_hook=lambda inst: setattr(inst, "_q4x_live_probe", live))
    assert live["peak"] == 1 and live["now"] == 0, live


def test_ple_table_writer_red_a_shard_order_swap_is_caught(cvt, ck, tmp_path):
    # RED half of the byte comparison above: a writer that emits shard 1 before shard 0 produces different bytes
    import numpy as np
    good = _convert_with_ftype(cvt, ck, tmp_path / "good.gguf", gguf.LlamaFileType.MOSTLY_F16)
    orig = cvt._ChunkedRowTable.tofile

    def swapped(self, fout):
        self.shards[0], self.shards[1] = self.shards[1], self.shards[0]
        return orig(self, fout)

    cvt._ChunkedRowTable.tofile = swapped
    try:
        bad = _convert_with_ftype(cvt, ck, tmp_path / "bad.gguf", gguf.LlamaFileType.MOSTLY_F16)
    finally:
        cvt._ChunkedRowTable.tofile = orig
    g = np.asarray(next(t for t in good.tensors if t.name == "per_layer_token_embd.weight").data)
    b = np.asarray(next(t for t in bad.tensors if t.name == "per_layer_token_embd.weight").data)
    assert g.shape == b.shape and not np.array_equal(g, b)


def _lazy_shards(cvt, n):
    import numpy as np
    import torch
    rng = np.random.default_rng(5)
    shards = [cvt.LazyTorchTensor.from_eager(torch.from_numpy(rng.standard_normal((4, 128)).astype(np.float32))) for _ in range(n)]
    return shards


def test_chunked_table_releases_each_evaluated_shard(cvt, tmp_path):
    # gguf-py lazy tensors memoize their evaluated data (LazyBase._data): a table that keeps its shard list alive keeps every evaluated
    # float32 shard alive too (82 GB for the real table; the first real conversion was stopped at 43 GB resident for this reason)
    import gc
    import weakref
    shards = _lazy_shards(cvt, 6)
    refs = [weakref.ref(s) for s in shards]
    t = cvt._ChunkedRowTable(shards, gguf.GGMLQuantizationType.BF16)
    del shards
    with open(tmp_path / "t.bin", "wb") as f:
        t.tofile(f)
    gc.collect()
    assert all(r() is None for r in refs), [r() is not None for r in refs]


def test_chunked_table_release_red_keeping_the_list_is_caught(cvt, tmp_path):
    import gc
    import weakref
    shards = _lazy_shards(cvt, 6)
    refs = [weakref.ref(s) for s in shards]
    t = cvt._ChunkedRowTable(shards, gguf.GGMLQuantizationType.BF16)
    with open(tmp_path / "t.bin", "wb") as f:
        t.tofile(f)
    gc.collect()
    assert all(r() is not None for r in refs)       # `shards` is still referenced by the caller here: the check above can fail


# ---------------------------------------------------------------------------------------------------------------------------------
# W12: the MTP head file (--mtp-only). The oracle is tests/qwen4exp/make_mtp_head.py: its head GGUF is the one test-qwen4exp-mtp checks against
# the float64 reference, and it is cut out of the ordinary converter's output for a 9-layer checkpoint, so it does not share the new code path.
# ---------------------------------------------------------------------------------------------------------------------------------

def run_mtp_only(cvt, ck_dir: pathlib.Path, out: pathlib.Path, ftype=gguf.LlamaFileType.ALL_F32):
    import torch
    cls = cvt.Qwen4ExpTextModel
    cls.mtp_only = True
    try:
        with torch.inference_mode():
            hparams = cvt.ModelBase.load_hparams(ck_dir, False)
            arch = cvt.get_model_architecture(hparams, cvt.ModelType.TEXT)
            model_class = cvt.ModelBase.from_model_architecture(arch, model_type=cvt.ModelType.TEXT)
            inst = model_class(ck_dir, ftype, out, is_big_endian=False, use_temp_file=False, eager=False,
                               metadata_override=None, model_name=None, split_max_tensors=0, split_max_size=0, dry_run=False,
                               small_first_shard=False, remote_hf_model_id=None, disable_mistral_community_chat_template=False,
                               sentence_transformers_dense_modules=False)
            inst.write()
    finally:
        cls.mtp_only = False
    return gguf.GGUFReader(str(out))


def make_head_oracle(out: pathlib.Path) -> pathlib.Path:
    """make_mtp_head.py in the Qwen4 geometry: needs make_fixtures.py first (fixtures.json), the checkpoint it builds is the same as `ck`."""
    for script in ("make_fixtures.py", "make_mtp_head.py"):
        r = subprocess.run([sys.executable, "-P", str(HERE / "qwen4exp" / script), str(out), "--geometry", "qwen4"],
                           capture_output=True, text=True, cwd=ROOT)
        assert r.returncode == 0, r.stderr[-2000:]
    return out / "qwen4exp-tiny-mtp-f32.gguf"


@pytest.fixture(scope="session")
def mtp_head(cvt, tmp_path_factory):
    d = tmp_path_factory.mktemp("q4mtp")
    oracle = make_head_oracle(d / "fx")
    reader = run_mtp_only(cvt, d / "fx" / "ck", d / "head.gguf")
    return {"reader": reader, "oracle": gguf.GGUFReader(str(oracle)), "ck": d / "fx" / "ck"}


def _tensor_bytes(reader):
    return {t.name: (tuple(int(x) for x in t.shape), t.tensor_type, bytes(t.data)) for t in reader.tensors}


def test_mtp_only_head_has_exactly_the_tensors_of_the_reference_head(mtp_head):
    got, want = _tensor_bytes(mtp_head["reader"]), _tensor_bytes(mtp_head["oracle"])
    assert sorted(got) == sorted(want)
    assert [n for n in want if got[n][:2] != want[n][:2]] == []


def test_mtp_only_head_tensor_values_equal_the_reference_head(mtp_head):
    got, want = _tensor_bytes(mtp_head["reader"]), _tensor_bytes(mtp_head["oracle"])
    assert [n for n in want if got[n][2] != want[n][2]] == []


def test_mtp_only_head_metadata(mtp_head):
    r = mtp_head["reader"]
    assert kv(r, "general.architecture") == "qwen4exp"
    assert int(kv(r, "qwen4exp.block_count")) == 41           # 40 trunk layers + the head block blk.40
    assert int(kv(r, "qwen4exp.nextn_predict_layers")) == 1
    assert arr(r, "qwen4exp.attention.compress_ratios") == [0] * 41
    assert "qwen4exp.ple.layers" not in r.fields               # the head has no PLE
    for k in ("qwen4exp.hyper_connection.count", "qwen4exp.expert_count", "qwen4exp.embedding_length"):
        assert kv(r, k) == kv(mtp_head["oracle"], k)


def test_mtp_only_head_carries_no_trunk_block_and_no_output_mixer(mtp_head):
    names = [t.name for t in mtp_head["reader"].tensors]
    blocks = {int(m[1]) for n in names if (m := re.match(r"blk\.(\d+)\.", n))}
    assert blocks == {40}
    assert "per_layer_token_embd.weight" not in names
    assert not any(n.startswith(("hc_head", "output_hc")) for n in names)


def test_mtp_only_without_mtp_tensors_is_refused(cvt, ck, tmp_path):
    import torch
    import shutil as sh
    d = tmp_path / "nomtp"
    sh.copytree(ck, d)
    idx = json.loads((d / "model.safetensors.index.json").read_text())
    idx["weight_map"] = {k: v for k, v in idx["weight_map"].items() if not k.startswith("mtp.")}
    (d / "model.safetensors.index.json").write_text(json.dumps(idx))
    with pytest.raises(ValueError, match="mtp"):
        run_mtp_only(cvt, d, tmp_path / "x.gguf")


def test_text_conversion_still_drops_mtp_tensors_without_the_flag(converted):
    names = [t.name for t in converted["reader"].tensors]
    assert not any(".nextn." in n for n in names)
    assert "qwen4exp.nextn_predict_layers" not in converted["reader"].fields


def test_mtp_only_command_line_flag_is_accepted_for_qwen4exp(mtp_head, tmp_path):
    out = tmp_path / "cli-head.gguf"
    r = subprocess.run([sys.executable, "-P", str(ROOT / "convert_hf_to_gguf.py"), str(mtp_head["ck"]), "--mtp-only", "--outtype", "f32",
                        "--outfile", str(out)], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-1500:]
    assert _tensor_bytes(gguf.GGUFReader(str(out))) == _tensor_bytes(mtp_head["reader"])
