import json
from pathlib import Path

import numpy as np
import pytest
from safetensors import safe_open
from safetensors.numpy import load_file

# Hard imports above on purpose: a missing numpy/safetensors must ERROR, not skip.

FIXTURE_DIR = Path(__file__).parent / "fixtures"
LAYERS = FIXTURE_DIR / "layers4.safetensors"
EXPERT_FMT = "model.language_model.layers.3.mlp.experts.{e}.{p}.weight"


@pytest.fixture
def fixture_dir():
    return FIXTURE_DIR


def load_hidden_states(fixture_dir, layer):
    path = fixture_dir / "layers4.safetensors"
    assert path.exists(), f"fixture missing: {path} (run make_reference.py)"
    return load_file(str(path))[f"layer{layer}"]


@pytest.mark.parametrize("layer", [0, 1, 2, 3])
def test_reference_shapes(fixture_dir, layer):
    h = load_hidden_states(fixture_dir, layer=layer)
    assert h.shape == (16, 4, 4096)  # S x streams x hidden
    assert h.dtype == "float32"


@pytest.mark.parametrize("layer", [0, 1, 2, 3])
def test_reference_values(fixture_dir, layer):
    h = load_hidden_states(fixture_dir, layer=layer)
    assert np.isfinite(h).all()
    assert np.abs(h).max() > 0


def test_layers_differ(fixture_dir):
    for i in range(3):
        a = load_hidden_states(fixture_dir, i)
        b = load_hidden_states(fixture_dir, i + 1)
        assert not np.array_equal(a, b), f"layer{i} == layer{i + 1}"


def test_final(fixture_dir):
    f = load_file(str(LAYERS))["final"]
    assert f.shape == (16, 4096)
    assert f.dtype == "float32"
    assert np.isfinite(f).all()
    assert np.abs(f).max() > 0


def test_layer_types_metadata():
    with safe_open(str(LAYERS), "np") as f:
        lt = f.metadata()["layer_types"].split(",")
    assert lt == ["linear_attention"] * 3 + ["indexed_attention"]


def test_exported_names_match_released():
    """Covers the hand-written name inversion for ALL exported tensors, no weights file needed."""
    ours = json.load(open(FIXTURE_DIR / "weights4.names.json"))
    released = json.load(open(FIXTURE_DIR / "released_names_layers_0_3.json"))["names"]
    rel = set(released)
    # lm_head is not in the HF text model (exported from a seed-1 generator) but is in the release.
    missing = sorted(k for k in ours if k not in rel)
    assert not missing, f"exported names absent from released checkpoint: {missing[:10]}"
    # Every released non-FP8-scale tensor for layers 0-3 / embed / norm must be exported.
    expected = {k for k in rel if not k.endswith("weight_scale_inv")}
    not_exported = sorted(expected - set(ours))
    assert not not_exported, f"released tensors not exported: {not_exported[:10]}"
    for k, v in ours.items():
        assert v["dtype"] == "float32", k
    layers = {int(k.split(".layers.")[1].split(".")[0]) for k in ours if ".layers." in k}
    assert layers == {0, 1, 2, 3}
    assert EXPERT_FMT.format(e=16, p="gate_proj") not in ours
    assert EXPERT_FMT.format(e=15, p="gate_proj") in ours


def test_weights_expert_names():
    path = FIXTURE_DIR / "weights4.safetensors"
    if not path.exists():
        pytest.skip(f"{path} is gitignored (10 GB); regenerate with make_reference.py --weights-only")
    with safe_open(str(path), "np") as f:
        keys = set(f.keys())
    for e in (0, 15):
        for p in ("gate_proj", "up_proj", "down_proj"):
            assert EXPERT_FMT.format(e=e, p=p) in keys
    for p in ("gate_proj", "up_proj", "down_proj"):
        assert EXPERT_FMT.format(e=16, p=p) not in keys
    assert "model.language_model.embed_tokens.weight" in keys
    assert "lm_head.weight" in keys
    assert keys == set(json.load(open(FIXTURE_DIR / "weights4.names.json")))


# ---------------------------------------------------------------- block-level fixtures
BLOCKS = FIXTURE_DIR / "blocks4.safetensors"
S = 16


def _expected_block_spec():
    spec = {}
    for L in range(4):
        spec[f"{L}.attn_in"] = ((S, 4096), "float32")
        spec[f"{L}.attn_out"] = ((S, 4096), "float32")
        spec[f"{L}.mlp_in"] = ((S, 4096), "float32")
        spec[f"{L}.mlp_out"] = ((S, 4096), "float32")
        for h in ("attn", "ffn"):
            spec[f"{L}.{h}_hc_pre"] = ((S, 4), "float32")
            spec[f"{L}.{h}_hc_post"] = ((S, 4), "float32")
            spec[f"{L}.{h}_hc_C"] = ((S, 4, 4), "float32")
    spec.update({
        "3.moe_router_logits": ((S, 16), "float32"),
        "3.moe_topk_idx": ((S, 8), "int64"),
        "3.moe_topk_w": ((S, 8), "float32"),
        "3.shared_out": ((S, 4096), "float32"),
        "3.idx_topk": ((S, 2051), "int32"),
        "3.q": ((S, 64, 256), "float32"),
        "3.k": ((S, 64, 256), "float32"),
        "3.v": ((S, 64, 256), "float32"),
        "3.qr": ((S, 1536), "float32"),
        "3.ckv": ((S, 512), "float32"),
        "0.kda_qkv_conv": ((S, 24576), "float32"),
        "0.kda_g": ((S, 64, 128), "float32"),
        "0.kda_beta": ((S, 64), "float32"),
        "0.kda_state_final": ((64, 128, 128), "float32"),
    })
    return spec


@pytest.fixture(scope="module")
def blocks():
    assert BLOCKS.exists(), f"fixture missing: {BLOCKS} (run make_reference.py)"
    return load_file(str(BLOCKS))


@pytest.fixture(scope="module")
def layers():
    return load_file(str(LAYERS))


def test_blocks_keys_shapes_dtypes(blocks):
    spec = _expected_block_spec()
    assert set(blocks) == set(spec)
    for k, (shape, dtype) in spec.items():
        assert blocks[k].shape == shape, k
        assert str(blocks[k].dtype) == dtype, k


def test_blocks_finite_nonzero(blocks):
    for k, v in blocks.items():
        if v.dtype.kind == "f":
            assert np.isfinite(v).all(), k
        if k != "3.idx_topk":  # token 0 row is legitimately all -1; checked separately
            assert np.abs(v).max() > 0, k


def test_blocks_names_json_matches():
    names = json.load(open(FIXTURE_DIR / "blocks4.names.json"))
    spec = _expected_block_spec()
    assert {k: (tuple(v["shape"]), v["dtype"]) for k, v in names.items()} == spec


def _embed_streams():
    """Layer-0 input streams: embedding of ids 1..16 expanded to 4 streams (needs the weights file)."""
    path = FIXTURE_DIR / "weights4.safetensors"
    if not path.exists():
        pytest.skip("layer 0 input needs the gitignored weights4.safetensors")
    with safe_open(str(path), "np") as f:
        emb = f.get_slice("model.language_model.embed_tokens.weight")[1:17]
    return np.repeat(emb[:, None, :], 4, axis=1)


def _expand(post, C, a, X):
    # X'[:, j, :] = post[:, j] * a + sum_i C[:, i, j] * X[:, i, :]
    return post[:, :, None] * a[:, None, :] + np.einsum("sij,sid->sjd", C, X)


@pytest.mark.parametrize("L", [0, 1, 2, 3])
def test_mhc_expand_reproduces_layer_state(L, blocks, layers):
    X_in = layers[f"layer{L - 1}"] if L else _embed_streams()
    X_mid = _expand(blocks[f"{L}.attn_hc_post"], blocks[f"{L}.attn_hc_C"], blocks[f"{L}.attn_out"], X_in)
    X_out = _expand(blocks[f"{L}.ffn_hc_post"], blocks[f"{L}.ffn_hc_C"], blocks[f"{L}.mlp_out"], X_mid)
    # the attn half alone must also be self-consistent with the layer output via the ffn half
    np.testing.assert_allclose(X_out, layers[f"layer{L}"], atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("L", [0, 1, 2, 3])
def test_mhc_weights_sane(L, blocks):
    for h in ("attn", "ffn"):
        pre, post, C = (blocks[f"{L}.{h}_hc_{n}"] for n in ("pre", "post", "C"))
        assert (pre > 0).all() and (pre < 1.01).all()
        assert (post > 0).all() and (post < 2).all()
        # Sinkhorn ends on a column normalisation: columns sum to 1, rows close to 1
        np.testing.assert_allclose(C.sum(axis=-2), 1.0, atol=1e-4)
        np.testing.assert_allclose(C.sum(axis=-1), 1.0, atol=5e-2)


def test_moe_topk_weights_sum(blocks):
    w = blocks["3.moe_topk_w"]
    np.testing.assert_allclose(w.sum(axis=1), 2.5, atol=1e-4)
    idx = blocks["3.moe_topk_idx"]
    assert idx.min() >= 0 and idx.max() < 16
    assert all(len(set(r)) == 8 for r in idx.tolist())


def test_idx_topk_valid_region(blocks):
    idx = blocks["3.idx_topk"]
    for t, row in enumerate(idx):
        valid = row[row >= 0]
        # -1 marks invalid pool slots and padding; valid entries are real, causal, unique tokens
        assert (valid < S).all() and (valid <= t).all(), t
        assert len(set(valid.tolist())) == len(valid), t
        assert (row >= -1).all()
    # every token sees itself (its own pool or the appended tail), so each row has valid entries
    assert all((row >= 0).any() for row in idx)
    # layout: 4 pool slots x 4 tokens (positions 0-15, -1 for invalid pools), then the incomplete
    # tail (<= 3 tokens, positions 16-18), then -1 padding up to width 2051
    assert (idx[:, 19:] == -1).all()
    assert ((idx[:, 16:19] >= 0).sum(axis=1) <= 3).all()


def test_kda_ranges(blocks):
    g, beta = blocks["0.kda_g"], blocks["0.kda_beta"]
    assert (g < 0).all() and (g > -5.0).all()  # -5 * sigmoid(.)
    assert (beta > 0).all() and (beta < 1).all()
