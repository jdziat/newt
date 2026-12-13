"""Parity test: C++ patch_feature_context and patch_feature_future vs npz fixture.

Skips if:
  - CLI binary absent  (build-cpu/bin/llama-chronos-cli)
  - GGUF fixture absent (tests/chronos/fixtures/chronos-2.gguf)

RED state: before --dump-stages is wired the CLI will error or produce no
dump, so both patch_feature tests fail.  GREEN state: after implementing the
preprocessing in Task 2.
"""
from __future__ import annotations

import importlib.util
import pathlib
import subprocess
import sys

import numpy as np
import pytest

_ROOT          = pathlib.Path(__file__).resolve().parents[2]
_BIN           = _ROOT / "build-cpu" / "bin" / "llama-chronos-cli"
_GGUF          = _ROOT / "tests" / "chronos" / "fixtures" / "chronos-2.gguf"
_NPZ           = _ROOT / "tests" / "chronos" / "fixtures" / "univariate.npz"
_NPZ_NAN       = _ROOT / "tests" / "chronos" / "fixtures" / "nan_univariate.npz"
_NPZ_DEGEN     = _ROOT / "tests" / "chronos" / "fixtures" / "degenerate_scale.npz"
_NPZ_GROUPED   = _ROOT / "tests" / "chronos" / "fixtures" / "grouped.npz"
_PARITY        = _ROOT / "scripts" / "chronos-parity.py"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _skip_if_absent() -> None:
    reasons = []
    if not _BIN.exists():
        reasons.append(f"binary absent: {_BIN}")
    if not _GGUF.exists():
        reasons.append(f"GGUF absent: {_GGUF}")
    if reasons:
        pytest.skip("; ".join(reasons))


def _load_parity():
    spec = importlib.util.spec_from_file_location("chronos_parity", _PARITY)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def npz_path():
    """Return path to univariate.npz; regenerate it if absent."""
    _skip_if_absent()
    if not _NPZ.exists():
        cp = _load_parity()
        _NPZ.parent.mkdir(parents=True, exist_ok=True)
        cp.dump_fixture(
            "univariate",
            np.sin(np.arange(256) / 6.0).astype(np.float32),
            prediction_length=48,
            out_dir=str(_NPZ.parent),
        )
    return _NPZ


@pytest.fixture(scope="session")
def dump_dir(tmp_path_factory, npz_path):  # noqa: F811
    """Run the C++ CLI with --dump-stages and return the dump directory."""
    _skip_if_absent()
    d = tmp_path_factory.mktemp("chronos_dump_t2")

    # Write the input series: sin(arange(256)/6) one value per line
    series      = np.sin(np.arange(256) / 6.0).astype(np.float32)
    series_file = d / "series.txt"
    series_file.write_text("\n".join(str(float(v)) for v in series) + "\n")

    result = subprocess.run(
        [
            str(_BIN),
            "--model",          str(_GGUF),
            "--input",          str(series_file),
            "--horizon",        "48",
            "--context-length", "8192",
            "--dump-stages",    str(d),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, (
        f"CLI failed with exit code {result.returncode}\n"
        f"stdout:\n{result.stdout}\n"
        f"stderr:\n{result.stderr}"
    )
    return d


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def _compare_stage(stage_key: str, npz_path, dump_dir) -> dict:
    cp = _load_parity()
    return cp.compare_cpp(str(npz_path), str(dump_dir))


def test_patch_feature_context_pass(npz_path, dump_dir):
    _skip_if_absent()
    cp      = _load_parity()
    results = cp.compare_cpp(str(npz_path), str(dump_dir))
    assert "patch_feature_context" in results, "stage patch_feature_context not in dump manifest"
    r = results["patch_feature_context"]
    assert r["pass"], (
        f"patch_feature_context FAIL: "
        f"max_abs={r['max_abs']:.3e} (atol={r['atol']:.0e}), "
        f"max_rel={r['max_rel']:.3e} (rtol={r['rtol']:.0e})"
    )


def test_patch_feature_future_pass(npz_path, dump_dir):
    _skip_if_absent()
    cp      = _load_parity()
    results = cp.compare_cpp(str(npz_path), str(dump_dir))
    assert "patch_feature_future" in results, "stage patch_feature_future not in dump manifest"
    r = results["patch_feature_future"]
    assert r["pass"], (
        f"patch_feature_future FAIL: "
        f"max_abs={r['max_abs']:.3e} (atol={r['atol']:.0e}), "
        f"max_rel={r['max_rel']:.3e} (rtol={r['rtol']:.0e})"
    )


def test_input_embed_context_pass(npz_path, dump_dir):
    _skip_if_absent()
    cp      = _load_parity()
    results = cp.compare_cpp(str(npz_path), str(dump_dir))
    assert "input_embed_context" in results, "stage input_embed_context not in dump manifest"
    r = results["input_embed_context"]
    assert r["pass"], (
        f"input_embed_context FAIL: "
        f"max_abs={r['max_abs']:.3e} (atol={r['atol']:.0e}), "
        f"max_rel={r['max_rel']:.3e} (rtol={r['rtol']:.0e})"
    )


def test_input_embed_future_pass(npz_path, dump_dir):
    _skip_if_absent()
    cp      = _load_parity()
    results = cp.compare_cpp(str(npz_path), str(dump_dir))
    assert "input_embed_future" in results, "stage input_embed_future not in dump manifest"
    r = results["input_embed_future"]
    assert r["pass"], (
        f"input_embed_future FAIL: "
        f"max_abs={r['max_abs']:.3e} (atol={r['atol']:.0e}), "
        f"max_rel={r['max_rel']:.3e} (rtol={r['rtol']:.0e})"
    )


def test_block_00_time_pass(npz_path, dump_dir):
    """Task 5: block_00_time must match npz fixture at (rtol=1e-4, atol=1e-3)."""
    _skip_if_absent()
    cp      = _load_parity()
    results = cp.compare_cpp(str(npz_path), str(dump_dir))
    assert "block_00_time" in results, (
        "stage block_00_time not in dump manifest — did block 0 time attention get implemented?"
    )
    r = results["block_00_time"]
    assert r["pass"], (
        f"block_00_time FAIL: "
        f"max_abs={r['max_abs']:.3e} (atol={r['atol']:.0e}), "
        f"max_rel={r['max_rel']:.3e} (rtol={r['rtol']:.0e})"
    )


def test_block_00_group_pass(npz_path, dump_dir):
    """Task 6: block_00_group must match npz fixture at (rtol=1e-4, atol=1e-3).

    GroupSelfAttention (block 0): attends across the B/series axis.  At B=1 the
    softmax is over a single key (identity), so the result should still match
    the reference exactly (degenerate case).
    """
    _skip_if_absent()
    cp      = _load_parity()
    results = cp.compare_cpp(str(npz_path), str(dump_dir))
    assert "block_00_group" in results, (
        "stage block_00_group not in dump manifest — did block 0 group attention get implemented?"
    )
    r = results["block_00_group"]
    assert r["pass"], (
        f"block_00_group FAIL: "
        f"max_abs={r['max_abs']:.3e} (atol={r['atol']:.0e}), "
        f"max_rel={r['max_rel']:.3e} (rtol={r['rtol']:.0e})"
    )


@pytest.fixture(scope="session")
def grouped_npz():
    """Return path to grouped.npz; regenerate it if absent."""
    _skip_if_absent()
    if not _NPZ_GROUPED.exists():
        cp = _load_parity()
        _NPZ_GROUPED.parent.mkdir(parents=True, exist_ok=True)
        rng  = np.random.default_rng(0)
        base = np.sin(np.arange(256) / 6.0)
        series_list = [
            (base + 0.05 * rng.standard_normal(256)).astype(np.float32)
            for _ in range(4)
        ]
        cp.dump_fixture(
            "grouped",
            series_list,
            prediction_length=48,
            out_dir=str(_NPZ_GROUPED.parent),
            cross_learning=True,
        )
    return _NPZ_GROUPED


@pytest.fixture(scope="session")
def grouped_dump_dir(tmp_path_factory, grouped_npz):
    """Run the C++ CLI with 4 series + --cross-learning + --dump-stages."""
    _skip_if_absent()
    d = tmp_path_factory.mktemp("chronos_grouped")

    # Write the same 4 series the grouped fixture uses.
    # MUST match dump_fixture: rng seed 0, base=sin(arange(256)/6), noise 0.05*N(0,1).
    rng  = np.random.default_rng(0)
    base = np.sin(np.arange(256) / 6.0)
    series_list = [
        (base + 0.05 * rng.standard_normal(256)).astype(np.float32)
        for _ in range(4)
    ]
    inputs_file = d / "inputs.txt"
    with open(inputs_file, "w") as f:
        for ser in series_list:
            f.write(" ".join(str(float(v)) for v in ser) + "\n")

    dump_d = d / "dump"
    dump_d.mkdir()

    result = subprocess.run(
        [
            str(_BIN),
            "--model",          str(_GGUF),
            "--inputs",         str(inputs_file),
            "--horizon",        "48",
            "--context-length", "8192",
            "--cross-learning",
            "--dump-stages",    str(dump_d),
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, (
        f"Grouped CLI failed exit={result.returncode}\n"
        f"stdout:\n{result.stdout}\n"
        f"stderr:\n{result.stderr}"
    )
    return dump_d


def test_grouped_block_00_group_pass(grouped_npz, grouped_dump_dir):
    """Task 5 gate: grouped block_00_group must match at B=4, all 4 rows.

    This is the critical non-degenerate test of group attention: at B=1, the
    softmax is over a single key (identity), so a wrong permute is invisible.
    At B=4 with cross_learning=True (all group_ids=0), the 4x4 softmax is active
    and a wrong permute or wrong group_mask will cause divergence.
    """
    _skip_if_absent()
    cp      = _load_parity()
    results = cp.compare_cpp(str(grouped_npz), str(grouped_dump_dir))
    assert "block_00_group" in results, (
        "stage block_00_group not in grouped dump manifest"
    )
    r = results["block_00_group"]
    assert r["pass"], (
        f"grouped block_00_group FAIL (B=4): "
        f"worst_row={r.get('worst_row', '?')}, "
        f"max_abs={r['max_abs']:.3e} (atol={r['atol']:.0e}), "
        f"max_rel={r['max_rel']:.3e} (rtol={r['rtol']:.0e})"
    )


# ---------------------------------------------------------------------------
# Phase 3 Task 6 — grouped (B=4) all-stages gate + prediction (4,21,48)
# ---------------------------------------------------------------------------

def test_grouped_all_stages_pass(grouped_npz, grouped_dump_dir):
    """Task 6 gate: ALL grouped stages (B=4) must pass per-row at their tolerances.

    Tests every stage returned by compare_cpp for the grouped fixture, including:
    - all 36 encoder blocks (block_NN_{time,group,ffn} for NN=00..11)
    - final_norm [4, L, 768]
    - output_embed [4, nop, 336]
    - prediction (4, 21, 48) — all 4 TARGET rows pass at (rtol=2e-3, atol=2e-3)

    If 12-layer B-axis float32 accumulation pushes a deep block past the default
    atol, bump ONLY that stage's atol in _TOL_TABLE with a measured justification
    comment.  Per-row gating (via compare_cpp) guards against masking real bugs.
    """
    _skip_if_absent()
    cp      = _load_parity()
    results = cp.compare_cpp(str(grouped_npz), str(grouped_dump_dir))

    assert results, "compare_cpp returned empty results for grouped fixture"

    failures = [
        f"{key} [worst_row={r.get('worst_row', '?')}]: "
        f"max_abs={r['max_abs']:.3e} (atol={r['atol']:.0e}), "
        f"max_rel={r['max_rel']:.3e} (rtol={r['rtol']:.0e})"
        for key, r in results.items()
        if not r["pass"]
    ]
    assert not failures, (
        f"{len(failures)} grouped stage(s) FAILED:\n"
        + "\n".join(f"  {f}" for f in failures)
    )


def test_grouped_prediction_shape_and_values(grouped_npz, grouped_dump_dir):
    """Task 6 gate: grouped prediction must be shape (4,21,48) and all 4 rows pass.

    The reference fixture has prediction.shape == (4, 21, 48).
    The C++ dump must match at (rtol=2e-3, atol=2e-3) for every TARGET row.
    """
    _skip_if_absent()
    import json

    # Verify the manifest declares shape [48, 21, 4] (ggml ne0-fastest == C [4,21,48])
    manifest_path = grouped_dump_dir / "manifest.json"
    assert manifest_path.exists(), "grouped manifest.json missing"
    manifest = json.loads(manifest_path.read_text())
    stages_by_key = {s["key"]: s for s in manifest["stages"]}
    assert "prediction" in stages_by_key, (
        "prediction not in grouped manifest — TARGET-row output not yet implemented"
    )
    entry = stages_by_key["prediction"]
    assert entry["shape"] == [48, 21, 4], (
        f"grouped prediction shape wrong: expected [48,21,4], got {entry['shape']}"
    )

    # Per-row parity check
    cp      = _load_parity()
    results = cp.compare_cpp(str(grouped_npz), str(grouped_dump_dir))
    assert "prediction" in results, "prediction missing from compare_cpp results"
    r = results["prediction"]
    assert r["pass"], (
        f"grouped prediction FAIL (4,21,48): "
        f"worst_row={r.get('worst_row', '?')}, "
        f"max_abs={r['max_abs']:.3e} (atol={r['atol']:.0e}), "
        f"max_rel={r['max_rel']:.3e} (rtol={r['rtol']:.0e})"
    )


def test_block_00_ffn_pass(npz_path, dump_dir):
    """Task 7: block_00_ffn must match npz fixture at (rtol=1e-4, atol=1e-3).

    FeedForward for block 0: RMSNorm → ffn_wi (768→3072) → ReLU → ffn_wo (3072→768) → residual.
    """
    _skip_if_absent()
    cp      = _load_parity()
    results = cp.compare_cpp(str(npz_path), str(dump_dir))
    assert "block_00_ffn" in results, (
        "stage block_00_ffn not in dump manifest — FFN for block 0 not yet implemented"
    )
    r = results["block_00_ffn"]
    assert r["pass"], (
        f"block_00_ffn FAIL: "
        f"max_abs={r['max_abs']:.3e} (atol={r['atol']:.0e}), "
        f"max_rel={r['max_rel']:.3e} (rtol={r['rtol']:.0e})"
    )


@pytest.mark.parametrize("layer,sub", [
    (i, s) for i in range(12) for s in ("time", "group", "ffn")
])
def test_encoder_block_stage_pass(layer, sub, npz_path, dump_dir):
    """Task 8: all 36 encoder block stages must pass at (rtol=1e-4, atol=1e-3).

    Tests block_{00..11}_{time,group,ffn} — the full 12-layer encoder stack.
    If a specific block_NN_* fails while earlier blocks pass, this localises a
    per-layer indexing or accumulation bug at layer NN.
    """
    _skip_if_absent()
    key = f"block_{layer:02d}_{sub}"
    cp      = _load_parity()
    results = cp.compare_cpp(str(npz_path), str(dump_dir))
    assert key in results, (
        f"stage {key} not in dump manifest — encoder stack not fully implemented"
    )
    r = results[key]
    assert r["pass"], (
        f"{key} FAIL: "
        f"max_abs={r['max_abs']:.3e} (atol={r['atol']:.0e}), "
        f"max_rel={r['max_rel']:.3e} (rtol={r['rtol']:.0e})"
    )


def test_final_norm_pass(npz_path, dump_dir):
    """Task 8: final_norm must match npz fixture at (rtol=1e-4, atol=1e-3).

    The output_norm RMSNorm applied after all 12 encoder blocks.
    """
    _skip_if_absent()
    cp      = _load_parity()
    results = cp.compare_cpp(str(npz_path), str(dump_dir))
    assert "final_norm" in results, (
        "stage final_norm not in dump manifest — final RMSNorm not yet implemented"
    )
    r = results["final_norm"]
    assert r["pass"], (
        f"final_norm FAIL: "
        f"max_abs={r['max_abs']:.3e} (atol={r['atol']:.0e}), "
        f"max_rel={r['max_rel']:.3e} (rtol={r['rtol']:.0e})"
    )


def test_assembled_h_shape(tmp_path):
    """Task 4 structural gate: assembled h must be shape [768,20,1] and all-finite.

    ncp=16 (ceil(256/16)), nop=3 (ceil(48/16)), L=16+1+3=20.
    Verified via --dump-stages: reads manifest.json and assembled_h.bin.
    """
    import json

    _skip_if_absent()

    series      = np.sin(np.arange(256) / 6.0).astype(np.float32)
    series_file = tmp_path / "series.txt"
    series_file.write_text("\n".join(str(float(v)) for v in series) + "\n")

    dump_d = tmp_path / "dump_h"
    dump_d.mkdir()

    result = subprocess.run(
        [
            str(_BIN),
            "--model",       str(_GGUF),
            "--input",       str(series_file),
            "--horizon",     "48",
            "--dump-stages", str(dump_d),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, (
        f"CLI exit={result.returncode}\n"
        f"stdout:\n{result.stdout}\n"
        f"stderr:\n{result.stderr}"
    )

    manifest_path = dump_d / "manifest.json"
    assert manifest_path.exists(), "manifest.json not written"
    manifest = json.loads(manifest_path.read_text())

    stages_by_key = {s["key"]: s for s in manifest["stages"]}
    assert "assembled_h" in stages_by_key, (
        f"assembled_h not in manifest stages: {list(stages_by_key.keys())}"
    )
    entry = stages_by_key["assembled_h"]
    assert entry["shape"] == [768, 20, 1], (
        f"assembled_h shape wrong: expected [768,20,1], got {entry['shape']}"
    )

    bin_path = dump_d / entry["file"]
    assert bin_path.exists(), f"assembled_h.bin not found at {bin_path}"
    arr = np.fromfile(str(bin_path), dtype="<f4")
    assert len(arr) == 768 * 20 * 1, (
        f"assembled_h element count wrong: expected {768*20*1}, got {len(arr)}"
    )
    assert np.all(np.isfinite(arr)), "assembled_h contains non-finite values"


def test_output_embed_pass(npz_path, dump_dir):
    """Task 9: output_embed must match npz fixture at (rtol=1e-3, atol=1e-3).

    output_embed is the [336, nop, B] tensor produced by the output ResidualBlock
    (768→3072→336, bias on all three Linears) applied to the last nop tokens of
    the final_norm hidden state.  It is the direct input to the reshape that
    produces prediction_scaled.
    """
    _skip_if_absent()
    cp      = _load_parity()
    results = cp.compare_cpp(str(npz_path), str(dump_dir))
    assert "output_embed" in results, (
        "stage output_embed not in dump manifest — output head not yet implemented"
    )
    r = results["output_embed"]
    assert r["pass"], (
        f"output_embed FAIL: "
        f"max_abs={r['max_abs']:.3e} (atol={r['atol']:.0e}), "
        f"max_rel={r['max_rel']:.3e} (rtol={r['rtol']:.0e})"
    )


def test_prediction_pass(npz_path, dump_dir):
    """Task 10: prediction must match npz fixture at (rtol=2e-3, atol=2e-3).

    prediction is the final host-side output after:
      1. prediction_scaled tensor downloaded from the graph
      2. Inverse instance-norm: sinh(v) * scale + loc  (sinh FIRST then affine)
      3. Crop to horizon (no-op at 48)
    Shape: [horizon=48, 21, B=1] ggml-flat == [1, 21, 48] C-ravel.

    Passing this test means the C++ engine matches the Python reference end-to-end
    for univariate forecasting (Phase 2 gate).
    """
    _skip_if_absent()
    cp      = _load_parity()
    results = cp.compare_cpp(str(npz_path), str(dump_dir))
    assert "prediction" in results, (
        "stage prediction not in dump manifest — "
        "Task 10 (inverse instance-norm + pack) not yet implemented"
    )
    r = results["prediction"]
    assert r["pass"], (
        f"prediction FAIL: "
        f"max_abs={r['max_abs']:.3e} (atol={r['atol']:.0e}), "
        f"max_rel={r['max_rel']:.3e} (rtol={r['rtol']:.0e})"
    )


def test_all_stages_pass(npz_path, dump_dir):
    """Comprehensive gate: EVERY stage present in the dump manifest must pass its tolerance.

    This is the single catch-all that supersedes the individual per-stage tests above.
    A loop over compare_cpp() results means adding a new dump stage automatically gets
    tested here without needing a new test function.
    """
    _skip_if_absent()
    cp      = _load_parity()
    results = cp.compare_cpp(str(npz_path), str(dump_dir))

    assert results, "compare_cpp returned empty results — manifest empty or no matching npz keys"

    failures = [
        f"{key}: max_abs={r['max_abs']:.3e} (atol={r['atol']:.0e}), "
        f"max_rel={r['max_rel']:.3e} (rtol={r['rtol']:.0e})"
        for key, r in results.items()
        if not r["pass"]
    ]
    assert not failures, (
        f"{len(failures)} parity stage(s) FAILED:\n" + "\n".join(f"  {f}" for f in failures)
    )


# ---------------------------------------------------------------------------
# Phase 3 Task 10 — Parametrized catch-all across EVERY fixture
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "npz_fix,dump_fix,label",
    [
        ("npz_path",            "dump_dir",              "univariate"),
        ("nan_npz_path",        "nan_dump_dir",          "nan_univariate"),
        ("degenerate_npz_path", "degenerate_dump_dir",   "degenerate_scale"),
        ("grouped_npz",         "grouped_dump_dir",      "grouped"),
        ("covariate_npz",       "covariate_dump_dir",    "covariate_numeric"),
        ("cat_covariate_npz",   "cat_covariate_dump_dir","covariate"),
        ("two_group_npz",       "two_group_dump_dir",    "two_group"),
    ],
    ids=["univariate", "nan_univariate", "degenerate_scale", "grouped", "covariate_numeric", "covariate", "two_group"],
)
def test_all_fixtures_all_stages_pass(npz_fix, dump_fix, label, request):
    """Phase 3 Task 10 gate: catch-all across EVERY fixture and EVERY stage.

    Parametrized over all six fixtures so a future dropped or regressed stage
    cannot hide behind the per-fixture tests.  If a new fixture is added to the
    parametrize list above, this test automatically covers it.

    Fixtures and their B values:
      univariate         B=1
      nan_univariate     B=1 (NaN series — masked-softmax sentinel path)
      degenerate_scale   B=1 (constant series — eps-clamp path)
      grouped            B=4 (cross-learning — non-degenerate group attention)
      covariate_numeric  B=3 (1 TARGET + 2 numeric covariates)
      covariate          B=2 (1 TARGET + 1 categorical covariate, target-encoded)

    Runs compare_cpp over every stage in the dump manifest and asserts ALL stages
    pass at their registered tolerances (per-row gate).  If 12-layer B-axis
    float32 accumulation at B>1 genuinely pushes a deep block past the default
    atol=(1e-4), bump ONLY that stage's atol in _TOL_TABLE in chronos-parity.py
    with a measured justification comment; the per-row gate guards against masking
    a real bug.  No tolerance bump was required for any of the six fixtures at the
    time this test was added (worst observed: block_11_ffn at B=4, max_abs≈3e-5).
    """
    _skip_if_absent()
    npz_path = request.getfixturevalue(npz_fix)
    dump_dir = request.getfixturevalue(dump_fix)

    cp      = _load_parity()
    results = cp.compare_cpp(str(npz_path), str(dump_dir))

    assert results, f"compare_cpp returned empty results for fixture '{label}'"

    failures = [
        f"{key} [worst_row={r.get('worst_row', '?')}]: "
        f"max_abs={r['max_abs']:.3e} (atol={r['atol']:.0e}), "
        f"max_rel={r['max_rel']:.3e} (rtol={r['rtol']:.0e})"
        for key, r in results.items()
        if not r["pass"]
    ]
    assert not failures, (
        f"{len(failures)} '{label}' stage(s) FAILED:\n"
        + "\n".join(f"  {f}" for f in failures)
    )


def test_forecast_json_valid(tmp_path):
    """Production path: CLI with no --dump-stages must emit valid JSON to stdout.

    Checks:
    - returncode == 0
    - stdout is parseable JSON
    - top-level keys: horizon, quantile_levels, forecasts
    - forecasts[0].quantiles["0.5"] has length == horizon and all-finite values
    - forecasts[0].median has length == horizon and all-finite values
    """
    import json as _json

    _skip_if_absent()

    horizon     = 48
    series      = np.sin(np.arange(256) / 6.0).astype(np.float32)
    series_file = tmp_path / "series.txt"
    series_file.write_text("\n".join(str(float(v)) for v in series) + "\n")

    result = subprocess.run(
        [
            str(_BIN),
            "--model",          str(_GGUF),
            "--input",          str(series_file),
            "--horizon",        str(horizon),
            "--context-length", "8192",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, (
        f"CLI (no --dump-stages) failed with exit code {result.returncode}\n"
        f"stdout:\n{result.stdout}\n"
        f"stderr:\n{result.stderr}"
    )

    # stdout must be parseable JSON
    try:
        data = _json.loads(result.stdout)
    except _json.JSONDecodeError as exc:
        raise AssertionError(
            f"CLI stdout is not valid JSON: {exc}\nstdout was:\n{result.stdout[:500]}"
        ) from exc

    # top-level structure
    assert "horizon" in data,         "JSON missing 'horizon'"
    assert "quantile_levels" in data,  "JSON missing 'quantile_levels'"
    assert "forecasts" in data,        "JSON missing 'forecasts'"
    assert data["horizon"] == horizon, f"horizon mismatch: {data['horizon']} != {horizon}"
    assert len(data["forecasts"]) >= 1, "forecasts array is empty"

    fc = data["forecasts"][0]
    assert "quantiles" in fc, "forecasts[0] missing 'quantiles'"
    assert "median"    in fc, "forecasts[0] missing 'median'"

    # median length and finiteness
    median = fc["median"]
    assert len(median) == horizon, f"median length {len(median)} != horizon {horizon}"
    assert all(np.isfinite(v) for v in median), "median contains non-finite values"

    # q=0.5 array
    assert "0.5" in fc["quantiles"], (
        f"quantiles dict missing key '0.5'; keys present: {list(fc['quantiles'].keys())[:10]}"
    )
    q50 = fc["quantiles"]["0.5"]
    assert len(q50) == horizon, f"quantiles['0.5'] length {len(q50)} != horizon {horizon}"
    assert all(np.isfinite(v) for v in q50), "quantiles['0.5'] contains non-finite values"


# ---------------------------------------------------------------------------
# Item 1: Horizon bound guard — CLI must exit non-zero for horizon > 1024
# ---------------------------------------------------------------------------

def test_horizon_guard(tmp_path):
    """CLI must exit non-zero when --horizon exceeds max_output_patches*output_patch_size (1024).

    max_output_patches=64, output_patch_size=16 → max valid horizon = 1024.
    --horizon 2000 must be rejected cleanly (non-zero exit, no crash / no heap over-read).
    """
    _skip_if_absent()

    series      = np.sin(np.arange(256) / 6.0).astype(np.float32)
    series_file = tmp_path / "series.txt"
    series_file.write_text("\n".join(str(float(v)) for v in series) + "\n")

    result = subprocess.run(
        [
            str(_BIN),
            "--model",   str(_GGUF),
            "--input",   str(series_file),
            "--horizon", "2000",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode != 0, (
        f"CLI should have exited non-zero for horizon=2000 but returned 0\n"
        f"stdout:\n{result.stdout}\n"
        f"stderr:\n{result.stderr}"
    )
    # Sanity: stderr should mention the rejection (not just a crash with no message)
    combined = result.stdout + result.stderr
    assert "horizon" in combined.lower(), (
        f"Expected 'horizon' in error output for horizon=2000, got:\n{combined}"
    )


# ---------------------------------------------------------------------------
# Item 3: Non-dump parity — gating debug outputs must not change the median
# ---------------------------------------------------------------------------

def test_no_dump_parity(tmp_path):
    """Non-dump forecast must produce byte-identical median to a dump-mode run.

    Runs the CLI twice on the same input: once with --dump-stages (debug path,
    all intermediates marked as outputs), once without (production path, gallocr
    may reuse buffers).  The resulting median arrays must be exactly equal —
    gating set_output on emb_ctx/emb_fut/assembled_h/output_embed must not
    change the forward computation or the final prediction.
    """
    import json as _json

    _skip_if_absent()

    horizon     = 48
    series      = np.sin(np.arange(256) / 6.0).astype(np.float32)
    series_file = tmp_path / "series.txt"
    series_file.write_text("\n".join(str(float(v)) for v in series) + "\n")

    dump_d = tmp_path / "dump"
    dump_d.mkdir()

    common_args = [
        str(_BIN),
        "--model",          str(_GGUF),
        "--input",          str(series_file),
        "--horizon",        str(horizon),
        "--context-length", "8192",
    ]

    # Run 1: dump mode
    r_dump = subprocess.run(
        common_args + ["--dump-stages", str(dump_d)],
        capture_output=True, text=True, timeout=120,
    )
    assert r_dump.returncode == 0, (
        f"dump-mode CLI failed (rc={r_dump.returncode})\n"
        f"stdout:\n{r_dump.stdout}\nstderr:\n{r_dump.stderr}"
    )

    # Run 2: non-dump (production) mode
    r_nodump = subprocess.run(
        common_args,
        capture_output=True, text=True, timeout=120,
    )
    assert r_nodump.returncode == 0, (
        f"non-dump CLI failed (rc={r_nodump.returncode})\n"
        f"stdout:\n{r_nodump.stdout}\nstderr:\n{r_nodump.stderr}"
    )

    # Parse both JSON outputs and compare medians
    try:
        data_dump   = _json.loads(r_dump.stdout)
        data_nodump = _json.loads(r_nodump.stdout)
    except _json.JSONDecodeError as exc:
        raise AssertionError(f"JSON parse error: {exc}") from exc

    median_dump   = np.array(data_dump["forecasts"][0]["median"],   dtype=np.float32)
    median_nodump = np.array(data_nodump["forecasts"][0]["median"], dtype=np.float32)

    assert np.array_equal(median_dump, median_nodump), (
        f"dump-mode and non-dump medians differ — gating set_output changed the result!\n"
        f"max abs diff: {np.max(np.abs(median_dump - median_nodump)):.3e}\n"
        f"dump   median[:5]: {median_dump[:5]}\n"
        f"nodump median[:5]: {median_nodump[:5]}"
    )


# ---------------------------------------------------------------------------
# Phase 3 Task 2 — NaN + degenerate-scale fixtures (B=1 parity guard)
# ---------------------------------------------------------------------------

def _make_nan_series() -> np.ndarray:
    """Length-250 sine series with ~10% NaN, engineered to fire BOTH NaN paths.

    Length 250 (not a multiple of 16): pad=6 fires the NaN left-pad path.
    NaN pattern:
      - original[0..9]  = NaN: after left-pad=6, patch 0 (padded[0..15]) is
        entirely unobserved → attn_mask_1d[0]=0 → finite-sentinel MASK_SENTINEL
        is inserted into time-attention logits (masked-softmax path fires).
      - original[10::16] = NaN: ~15 more scattered NaN for ~10% total.
    Total NaN: 10 + ~15 = ~25/250 = 10%.
    """
    s = np.sin(np.arange(250) / 6.0).astype(np.float32)
    s[:10]   = np.nan   # makes patch 0 entirely unobserved
    s[10::16] = np.nan  # ~15 scattered NaN throughout
    return s


def _make_degenerate_series() -> np.ndarray:
    """Constant series (all 5.0, length 256) so instance-norm scale==0 → eps path fires."""
    return np.full(256, 5.0, dtype=np.float32)


@pytest.fixture(scope="session")
def nan_npz_path():
    """Path to nan_univariate.npz; regenerate if absent."""
    _skip_if_absent()
    if not _NPZ_NAN.exists():
        cp = _load_parity()
        _NPZ_NAN.parent.mkdir(parents=True, exist_ok=True)
        cp.dump_fixture(
            "nan_univariate",
            _make_nan_series(),
            prediction_length=48,
            out_dir=str(_NPZ_NAN.parent),
        )
    return _NPZ_NAN


@pytest.fixture(scope="session")
def degenerate_npz_path():
    """Path to degenerate_scale.npz; regenerate if absent."""
    _skip_if_absent()
    if not _NPZ_DEGEN.exists():
        cp = _load_parity()
        _NPZ_DEGEN.parent.mkdir(parents=True, exist_ok=True)
        cp.dump_fixture(
            "degenerate_scale",
            _make_degenerate_series(),
            prediction_length=48,
            out_dir=str(_NPZ_DEGEN.parent),
        )
    return _NPZ_DEGEN


@pytest.fixture(scope="session")
def nan_dump_dir(tmp_path_factory, nan_npz_path):
    """Run the C++ CLI on the NaN series with --dump-stages and return dump dir."""
    _skip_if_absent()
    d = tmp_path_factory.mktemp("chronos_dump_nan")

    series = _make_nan_series()
    series_file = d / "series_nan.txt"
    # Write "nan" (lowercase) for NaN values — strtof("nan",&p) → NaN per C99.
    series_file.write_text(
        "\n".join("nan" if np.isnan(v) else str(float(v)) for v in series) + "\n"
    )

    result = subprocess.run(
        [
            str(_BIN),
            "--model",          str(_GGUF),
            "--input",          str(series_file),
            "--horizon",        "48",
            "--context-length", "8192",
            "--dump-stages",    str(d),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, (
        f"CLI (nan series) failed with exit code {result.returncode}\n"
        f"stdout:\n{result.stdout}\n"
        f"stderr:\n{result.stderr}"
    )
    return d


@pytest.fixture(scope="session")
def degenerate_dump_dir(tmp_path_factory, degenerate_npz_path):
    """Run the C++ CLI on the constant series with --dump-stages and return dump dir."""
    _skip_if_absent()
    d = tmp_path_factory.mktemp("chronos_dump_degen")

    series = _make_degenerate_series()
    series_file = d / "series_degen.txt"
    series_file.write_text("\n".join(str(float(v)) for v in series) + "\n")

    result = subprocess.run(
        [
            str(_BIN),
            "--model",          str(_GGUF),
            "--input",          str(series_file),
            "--horizon",        "48",
            "--context-length", "8192",
            "--dump-stages",    str(d),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, (
        f"CLI (degenerate series) failed with exit code {result.returncode}\n"
        f"stdout:\n{result.stdout}\n"
        f"stderr:\n{result.stderr}"
    )
    return d


def test_nan_all_stages_pass(nan_npz_path, nan_dump_dir):
    """Phase 3 Task 2 gate: NaN fixture — all stages pass + no NaN leak in outputs.

    Exercises:
    - NaN left-padding (length 250 → pad to 256 before patchification)
    - Masked-softmax finite-sentinel (unobserved context patches get MASK_SENTINEL)
    - NaN-safe instance-norm (observed count < N)

    Confirms the finite-sentinel path fires (some attn_mask_1d entries == 0)
    and that no NaN leaks into ANY stage output.
    """
    _skip_if_absent()
    import json

    cp      = _load_parity()
    results = cp.compare_cpp(str(nan_npz_path), str(nan_dump_dir))

    assert results, "compare_cpp returned empty results for nan_univariate"

    failures = [
        f"{key} [worst_row={r.get('worst_row',0)}]: "
        f"max_abs={r['max_abs']:.3e} (atol={r['atol']:.0e}), "
        f"max_rel={r['max_rel']:.3e} (rtol={r['rtol']:.0e})"
        for key, r in results.items()
        if not r["pass"]
    ]
    assert not failures, (
        f"{len(failures)} nan_univariate stage(s) FAILED:\n"
        + "\n".join(f"  {f}" for f in failures)
    )

    # No NaN leak: every stage .bin must be all-finite after the NaN→0 substitution.
    dump_path = pathlib.Path(nan_dump_dir)
    manifest  = json.loads((dump_path / "manifest.json").read_text())
    for stage in manifest["stages"]:
        bin_path = dump_path / stage["file"]
        if not bin_path.exists():
            continue
        arr = np.fromfile(str(bin_path), dtype="<f4")
        assert np.all(np.isfinite(arr)), (
            f"nan_univariate stage '{stage['key']}' contains non-finite values "
            f"(NaN or Inf leaked through the finite-sentinel path)"
        )


def test_degenerate_all_stages_pass(degenerate_npz_path, degenerate_dump_dir):
    """Phase 3 Task 2 gate: degenerate-scale fixture — all stages pass + no NaN leak.

    Exercises:
    - instance_norm_forward: constant series → scale==0 → clamped to eps=1e-5
    - All 256 input values identical → arcsinh(0)==0 after normalisation

    Confirms the eps-clamp path fires without NaN propagation.
    """
    _skip_if_absent()
    import json

    cp      = _load_parity()
    results = cp.compare_cpp(str(degenerate_npz_path), str(degenerate_dump_dir))

    assert results, "compare_cpp returned empty results for degenerate_scale"

    failures = [
        f"{key} [worst_row={r.get('worst_row',0)}]: "
        f"max_abs={r['max_abs']:.3e} (atol={r['atol']:.0e}), "
        f"max_rel={r['max_rel']:.3e} (rtol={r['rtol']:.0e})"
        for key, r in results.items()
        if not r["pass"]
    ]
    assert not failures, (
        f"{len(failures)} degenerate_scale stage(s) FAILED:\n"
        + "\n".join(f"  {f}" for f in failures)
    )

    # No NaN leak: all stage .bin files must be all-finite.
    dump_path = pathlib.Path(degenerate_dump_dir)
    manifest  = json.loads((dump_path / "manifest.json").read_text())
    for stage in manifest["stages"]:
        bin_path = dump_path / stage["file"]
        if not bin_path.exists():
            continue
        arr = np.fromfile(str(bin_path), dtype="<f4")
        assert np.all(np.isfinite(arr)), (
            f"degenerate_scale stage '{stage['key']}' contains non-finite values "
            f"(eps-clamp path let NaN or Inf through)"
        )


# ---------------------------------------------------------------------------
# Phase 3 Task 8 — Numeric covariate fixture (B=3: 1 TARGET + 2 covariates)
# ---------------------------------------------------------------------------

_NPZ_COVARIATE = _ROOT / "tests" / "chronos" / "fixtures" / "covariate_numeric.npz"


@pytest.fixture(scope="session")
def covariate_npz():
    """Path to covariate_numeric.npz; generate via dict-based predict() if absent.

    Uses dump_covariate_fixture from chronos-parity.py:
      - 1 TARGET row  (B=0)
      - 1 PAST_COVARIATE row  'load'  (B=1)
      - 1 FUTURE_COVARIATE row  'temperature'  (B=2)
    Past covariate keys sorted alphabetically: load < temperature → row order preserved.
    The npz includes extra arrays: target_series, load_series, temperature_past,
    temperature_future — used by the C++ CLI fixture below.
    """
    _skip_if_absent()
    if not _NPZ_COVARIATE.exists():
        cp = _load_parity()
        _NPZ_COVARIATE.parent.mkdir(parents=True, exist_ok=True)
        cp.dump_covariate_fixture(
            "covariate_numeric",
            out_dir=str(_NPZ_COVARIATE.parent),
            prediction_length=48,
            history_length=256,
            seed=42,
        )
    return _NPZ_COVARIATE


@pytest.fixture(scope="session")
def covariate_dump_dir(tmp_path_factory, covariate_npz):
    """Run the C++ CLI with 3 --series entries matching the covariate_numeric npz.

    CLI invocation:
      --series target.txt:target:0
      --series load.txt:past:0
      --series temperature.txt:future:0   (2-line file: past + future values)
      --horizon 48 --context-length 8192 --dump-stages <dir>

    All three series share group_id=0, so they attend to each other via group
    attention (same group within one item — no cross_learning needed here).
    """
    _skip_if_absent()
    d = tmp_path_factory.mktemp("chronos_covariate")

    # Load the exact series arrays saved by dump_covariate_fixture
    npz = np.load(str(covariate_npz))
    target_series      = npz["target_series"]       # (256,)
    load_series        = npz["load_series"]          # (256,)
    temperature_past   = npz["temperature_past"]     # (256,)
    temperature_future = npz["temperature_future"]   # (48,)

    # Write target.txt: one line of space-separated floats
    def write_float_line(path, arr):
        path.write_text(" ".join(str(float(v)) for v in arr) + "\n")

    write_float_line(d / "target.txt", target_series)
    write_float_line(d / "load.txt", load_series)

    # temperature.txt: 2 lines (past values, then future values)
    temp_file = d / "temperature.txt"
    temp_file.write_text(
        " ".join(str(float(v)) for v in temperature_past) + "\n" +
        " ".join(str(float(v)) for v in temperature_future) + "\n"
    )

    dump_d = d / "dump"
    dump_d.mkdir()

    result = subprocess.run(
        [
            str(_BIN),
            "--model",          str(_GGUF),
            "--series",         f"{d / 'target.txt'}:target:0",
            "--series",         f"{d / 'load.txt'}:past:0",
            "--series",         f"{d / 'temperature.txt'}:future:0",
            "--horizon",        "48",
            "--context-length", "8192",
            "--dump-stages",    str(dump_d),
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, (
        f"Covariate CLI failed exit={result.returncode}\n"
        f"stdout:\n{result.stdout}\n"
        f"stderr:\n{result.stderr}"
    )
    return dump_d


def test_covariate_all_stages_pass(covariate_npz, covariate_dump_dir):
    """Task 8 gate: ALL covariate_numeric stages (B=3) must pass per-row.

    Row layout:
      row 0 — target          (future patches: value=0, mask=0)
      row 1 — load            (future patches: value=0, mask=0; PAST_COVARIATE)
      row 2 — temperature     (future patches: arcsinh-normed, mask=1; FUTURE_COVARIATE)

    Tests every stage returned by compare_cpp against the reference npz, including:
    - patch_feature_context  (B=3, ncp=16, 48) — per-row context assembly
    - patch_feature_future   (B=3, nop=3, 48)  — role-aware future fill verified here
    - all 36 encoder blocks  (B=3, L=20, 768)
    - final_norm, output_embed
    - prediction (1, 21, 48) — only the TARGET row is returned

    If patch_feature_future for row 2 mismatches, the bug is in the role-aware fill
    (arcsinh formula or loc/scale reuse); debug against the blueprint description.
    """
    _skip_if_absent()
    cp      = _load_parity()
    results = cp.compare_cpp(str(covariate_npz), str(covariate_dump_dir))

    assert results, "compare_cpp returned empty results for covariate_numeric"

    failures = [
        f"{key} [worst_row={r.get('worst_row', '?')}]: "
        f"max_abs={r['max_abs']:.3e} (atol={r['atol']:.0e}), "
        f"max_rel={r['max_rel']:.3e} (rtol={r['rtol']:.0e})"
        for key, r in results.items()
        if not r["pass"]
    ]
    assert not failures, (
        f"{len(failures)} covariate_numeric stage(s) FAILED:\n"
        + "\n".join(f"  {f}" for f in failures)
    )


def test_covariate_prediction_shape_and_values(covariate_npz, covariate_dump_dir):
    """Task 8 gate: covariate prediction must be shape (1,21,48) — TARGET row only.

    Confirms:
    1. manifest prediction shape = [48, 21, 1]  (ggml ne0-fastest = C [1,21,48])
    2. Per-row parity at (rtol=2e-3, atol=2e-3)
    3. Covariate rows (B=1,2) are DROPPED from output — result is (1,21,48) not (3,21,48)
    """
    _skip_if_absent()
    import json as _json

    manifest_path = covariate_dump_dir / "manifest.json"
    assert manifest_path.exists(), "covariate manifest.json missing"
    manifest = _json.loads(manifest_path.read_text())
    stages_by_key = {s["key"]: s for s in manifest["stages"]}

    assert "prediction" in stages_by_key, (
        "prediction not in covariate manifest — TARGET-row output not implemented"
    )
    entry = stages_by_key["prediction"]
    assert entry["shape"] == [48, 21, 1], (
        f"covariate prediction shape wrong: expected [48,21,1] (1 TARGET row), "
        f"got {entry['shape']}"
    )

    cp      = _load_parity()
    results = cp.compare_cpp(str(covariate_npz), str(covariate_dump_dir))
    assert "prediction" in results, "prediction missing from compare_cpp results"
    r = results["prediction"]
    assert r["pass"], (
        f"covariate prediction FAIL (1,21,48): "
        f"worst_row={r.get('worst_row', '?')}, "
        f"max_abs={r['max_abs']:.3e} (atol={r['atol']:.0e}), "
        f"max_rel={r['max_rel']:.3e} (rtol={r['rtol']:.0e})"
    )


# ---------------------------------------------------------------------------
# Phase 3 Task 9 — Categorical covariate fixture (B=2: 1 TARGET + 1 cat covariate)
# ---------------------------------------------------------------------------

_NPZ_CAT_COVARIATE = _ROOT / "tests" / "chronos" / "fixtures" / "covariate.npz"


@pytest.fixture(scope="session")
def cat_covariate_npz():
    """Path to covariate.npz; generate via categorical covariate fixture if absent.

    Layout (B=2):
      row 0 — target    (CHRONOS_ROLE_TARGET)
      row 1 — weekday   (CHRONOS_ROLE_FUTURE_COVARIATE; categorical → target-encoded)

    The npz includes extra arrays:
      target_series       [256]  past target values
      cat_past_encoded    [256]  Python target-encoded weekday past column
      cat_future_encoded  [48]   Python target-encoded weekday future column

    These are fed to the C++ CLI as a numeric FUTURE_COVARIATE row, bypassing
    any categorical-specific CLI path (the unit test in test_categorical.py
    proves C++ bit-parity for the encoding step).
    """
    _skip_if_absent()
    if not _NPZ_CAT_COVARIATE.exists():
        cp = _load_parity()
        _NPZ_CAT_COVARIATE.parent.mkdir(parents=True, exist_ok=True)
        cp.dump_categorical_covariate_fixture(
            "covariate",
            out_dir=str(_NPZ_CAT_COVARIATE.parent),
            prediction_length=48,
            history_length=256,
            seed=42,
        )
    return _NPZ_CAT_COVARIATE


@pytest.fixture(scope="session")
def cat_covariate_dump_dir(tmp_path_factory, cat_covariate_npz):
    """Run C++ CLI with target + target-encoded categorical covariate row.

    Mirrors the covariate_numeric pattern: the pre-encoded float32 values
    (cat_past_encoded, cat_future_encoded) are written as a 2-line file
    (past floats on line 1, future floats on line 2) and fed via --series
    with role=future (CHRONOS_ROLE_FUTURE_COVARIATE).

    CLI invocation:
      --series target.txt:target:0
      --series cat_encoded.txt:future:0
      --horizon 48 --context-length 8192 --dump-stages <dir>
    """
    _skip_if_absent()
    d = tmp_path_factory.mktemp("chronos_cat_covariate")

    npz            = np.load(str(cat_covariate_npz))
    target_series  = npz["target_series"]       # (256,)
    cat_past       = npz["cat_past_encoded"]    # (256,) float32
    cat_future     = npz["cat_future_encoded"]  # (48,)  float32

    def write_float_line(path, arr):
        path.write_text(" ".join(repr(float(v)) for v in arr) + "\n")

    write_float_line(d / "target.txt", target_series)

    # cat_encoded.txt: 2 lines (past on line 1, future on line 2)
    cat_file = d / "cat_encoded.txt"
    cat_file.write_text(
        " ".join(repr(float(v)) for v in cat_past) + "\n" +
        " ".join(repr(float(v)) for v in cat_future) + "\n"
    )

    dump_d = d / "dump"
    dump_d.mkdir()

    result = subprocess.run(
        [
            str(_BIN),
            "--model",          str(_GGUF),
            "--series",         f"{d / 'target.txt'}:target:0",
            "--series",         f"{d / 'cat_encoded.txt'}:future:0",
            "--horizon",        "48",
            "--context-length", "8192",
            "--dump-stages",    str(dump_d),
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, (
        f"Cat covariate CLI failed exit={result.returncode}\n"
        f"stdout:\n{result.stdout}\n"
        f"stderr:\n{result.stderr}"
    )
    return dump_d


def test_cat_covariate_all_stages_pass(cat_covariate_npz, cat_covariate_dump_dir):
    """Task 9 gate: ALL categorical-covariate stages (B=2) must pass per-row.

    Row layout:
      row 0 — target   (future patches: value=0, mask=0)
      row 1 — weekday  (future patches: arcsinh-normed, mask=1; FUTURE_COVARIATE)

    The weekday covariate was target-encoded to float32 by Python preprocessing.
    Bit-parity of the encoding step is validated independently by test_categorical.py.
    Here we validate that the C++ engine processes the encoded float32 covariate
    row correctly — the categorical-row patch_feature_context parity is the
    primary gate at (rtol=1e-6, atol=1e-5).

    Tests every stage returned by compare_cpp against the reference npz, including:
    - patch_feature_context  (B=2, ncp=16, 48) — key per-row gate for row 1
    - patch_feature_future   (B=2, nop=3, 48)  — role-aware fill for row 1
    - all 36 encoder blocks  (B=2, L=20, 768)
    - final_norm, output_embed
    - prediction (1, 21, 48) — only the TARGET row is returned
    """
    _skip_if_absent()
    cp      = _load_parity()
    results = cp.compare_cpp(str(cat_covariate_npz), str(cat_covariate_dump_dir))

    assert results, "compare_cpp returned empty results for categorical covariate fixture"

    failures = [
        f"{key} [worst_row={r.get('worst_row', '?')}]: "
        f"max_abs={r['max_abs']:.3e} (atol={r['atol']:.0e}), "
        f"max_rel={r['max_rel']:.3e} (rtol={r['rtol']:.0e})"
        for key, r in results.items()
        if not r["pass"]
    ]
    assert not failures, (
        f"{len(failures)} categorical-covariate stage(s) FAILED:\n"
        + "\n".join(f"  {f}" for f in failures)
    )


def test_cat_covariate_prediction_shape_and_values(cat_covariate_npz, cat_covariate_dump_dir):
    """Task 9 gate: categorical-covariate prediction must be shape (1,21,48) — TARGET only.

    Confirms:
    1. manifest prediction shape = [48, 21, 1]  (ggml ne0-fastest = C [1,21,48])
    2. Per-row parity at (rtol=2e-3, atol=2e-3)
    3. Categorical covariate row (B=1) is DROPPED — result is (1,21,48) not (2,21,48)
    """
    _skip_if_absent()
    import json as _json

    manifest_path = cat_covariate_dump_dir / "manifest.json"
    assert manifest_path.exists(), "cat covariate manifest.json missing"
    manifest = _json.loads(manifest_path.read_text())
    stages_by_key = {s["key"]: s for s in manifest["stages"]}

    assert "prediction" in stages_by_key, (
        "prediction not in cat covariate manifest — TARGET-row output not implemented"
    )
    entry = stages_by_key["prediction"]
    assert entry["shape"] == [48, 21, 1], (
        f"cat covariate prediction shape wrong: expected [48,21,1] (1 TARGET row), "
        f"got {entry['shape']}"
    )

    cp      = _load_parity()
    results = cp.compare_cpp(str(cat_covariate_npz), str(cat_covariate_dump_dir))
    assert "prediction" in results, "prediction missing from compare_cpp results"
    r = results["prediction"]
    assert r["pass"], (
        f"cat covariate prediction FAIL (1,21,48): "
        f"worst_row={r.get('worst_row', '?')}, "
        f"max_abs={r['max_abs']:.3e} (atol={r['atol']:.0e}), "
        f"max_rel={r['max_rel']:.3e} (rtol={r['rtol']:.0e})"
    )


# ---------------------------------------------------------------------------
# Phase 4 T1 — result→target-id contract (covariate precedes target in series list)
# ---------------------------------------------------------------------------

def test_target_id_with_preceding_covariate(tmp_path):
    """T1 gate: when a covariate precedes the target in --series, the forecast id
    must be the TARGET's id, not the covariate's.

    Before the fix, the CLI used req.series[s].id where s indexed the OUTPUT row
    (0-based), which gave the covariate's id when a covariate was listed first.
    After the fix, the CLI filters role==TARGET to build target_rows and uses
    req.series[target_rows[s]].id.

    Series layout:
      --series cov.txt:past:0    → series index 0, role=PAST, id="cov_0"
      --series tgt.txt:target:0  → series index 1, role=TARGET, id="tgt_1"

    The engine returns 1 target row.  The emitted forecast id must be "tgt_1",
    not "cov_0".
    """
    import json as _json

    _skip_if_absent()

    horizon = 8

    # Small finite series — enough to avoid any pre-processing errors
    series = np.sin(np.arange(64) / 6.0).astype(np.float32)

    cov_file = tmp_path / "cov.txt"
    tgt_file = tmp_path / "tgt.txt"
    cov_file.write_text("\n".join(str(float(v)) for v in series) + "\n")
    tgt_file.write_text("\n".join(str(float(v)) for v in series) + "\n")

    # cov first, then tgt — exercises the id-mapping bug
    result = subprocess.run(
        [
            str(_BIN),
            "--model",   str(_GGUF),
            "--series",  f"{cov_file}:past:0",
            "--series",  f"{tgt_file}:target:0",
            "--horizon", str(horizon),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, (
        f"CLI failed (rc={result.returncode})\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )

    data = _json.loads(result.stdout)
    assert len(data["forecasts"]) == 1, (
        f"expected 1 forecast entry (1 TARGET), got {len(data['forecasts'])}"
    )

    emitted_id = data["forecasts"][0]["id"]

    # The target file is the 2nd --series entry (index 1 in series_vec),
    # so the CLI names it "tgt_1".  The covariate would be "cov_0".
    assert emitted_id == "tgt_1", (
        f"forecast id '{emitted_id}' != 'tgt_1'; "
        f"the CLI incorrectly used the covariate id (bug: req.series[s] instead of req.series[target_rows[s]])"
    )


# ---------------------------------------------------------------------------
# Phase 4 T3 — 2-group fixture (B=4, group_ids=[0,0,1,1], ≥1 NaN series)
# ---------------------------------------------------------------------------

_NPZ_TWO_GROUP = _ROOT / "tests" / "chronos" / "fixtures" / "two_group.npz"


@pytest.fixture(scope="session")
def two_group_npz():
    """Path to two_group.npz; generate via dump_two_group_fixture if absent.

    B=4 batch:
      row 0 — target_0 (with NaN prefix, group 0)
      row 1 — cov_0    (past_covariate, group 0)
      row 2 — target_1 (group 1)
      row 3 — cov_1    (past_covariate, group 1)

    group_ids = [0, 0, 1, 1] — two distinct groups.  The group mask will have
    8 × L SENTINEL entries (out-of-group pairs: {(q,kv): group[q]!=group[kv]}).
    prediction shape = (2, 21, 48) — TARGET rows only.
    """
    _skip_if_absent()
    if not _NPZ_TWO_GROUP.exists():
        cp = _load_parity()
        _NPZ_TWO_GROUP.parent.mkdir(parents=True, exist_ok=True)
        cp.dump_two_group_fixture(
            "two_group",
            out_dir=str(_NPZ_TWO_GROUP.parent),
            prediction_length=48,
            history_length=256,
            seed=42,
        )
    return _NPZ_TWO_GROUP


@pytest.fixture(scope="session")
def two_group_dump_dir(tmp_path_factory, two_group_npz):
    """Run the C++ CLI with 4 --series entries (2 targets + 2 past covariates).

    CLI invocation:
      --series item0_target.txt:target:0   (target_0 with NaN, group=0)
      --series item0_cov.txt:past:0        (cov_0, group=0)
      --series item1_target.txt:target:1   (target_1, group=1)
      --series item1_cov.txt:past:1        (cov_1, group=1)
      --horizon 48 --context-length 8192 --dump-stages <dir>

    group_ids [0,0,1,1] come from the :GROUP field of each --series entry.
    The engine batches them in the order listed → B=4, group_ids=[0,0,1,1].
    """
    _skip_if_absent()
    d = tmp_path_factory.mktemp("chronos_two_group")

    # Load exact series from the fixture (including NaN in target0)
    npz         = np.load(str(two_group_npz), allow_pickle=False)
    target0_arr = npz["target0_series"]   # (256,) with 10 NaN
    cov0_arr    = npz["cov0_series"]      # (256,)
    target1_arr = npz["target1_series"]   # (256,)
    cov1_arr    = npz["cov1_series"]      # (256,)

    def write_floats(path, arr):
        """Write NaN as 'nan' (strtof-compatible)."""
        path.write_text(
            " ".join("nan" if np.isnan(v) else str(float(v)) for v in arr) + "\n"
        )

    write_floats(d / "item0_target.txt", target0_arr)
    write_floats(d / "item0_cov.txt",    cov0_arr)
    write_floats(d / "item1_target.txt", target1_arr)
    write_floats(d / "item1_cov.txt",    cov1_arr)

    dump_d = d / "dump"
    dump_d.mkdir()

    result = subprocess.run(
        [
            str(_BIN),
            "--model",          str(_GGUF),
            "--series",         f"{d / 'item0_target.txt'}:target:0",
            "--series",         f"{d / 'item0_cov.txt'}:past:0",
            "--series",         f"{d / 'item1_target.txt'}:target:1",
            "--series",         f"{d / 'item1_cov.txt'}:past:1",
            "--horizon",        "48",
            "--context-length", "8192",
            "--dump-stages",    str(dump_d),
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, (
        f"two_group CLI failed exit={result.returncode}\n"
        f"stdout:\n{result.stdout}\n"
        f"stderr:\n{result.stderr}"
    )
    return dump_d


def test_two_group_all_stages_pass(two_group_npz, two_group_dump_dir):
    """T3 gate: ALL two_group stages (B=4, group_ids=[0,0,1,1]) must pass per-row.

    Tests every stage returned by compare_cpp against the reference npz:
    - patch_feature_context  (B=4, ncp=16, 48)
    - patch_feature_future   (B=4, nop=3, 48)
    - all 36 encoder blocks  (B=4, L=20, 768)
    - final_norm, output_embed
    - prediction (2, 21, 48) — 2 TARGET rows (row 0 has NaN, row 2 is clean)

    Because group_ids=[0,0,1,1], rows 0+1 only attend to each other (group 0)
    and rows 2+3 only to each other (group 1).  A wrong group mask would cause
    cross-group attention and diverge from the reference at block_00_group.
    """
    _skip_if_absent()
    cp      = _load_parity()
    results = cp.compare_cpp(str(two_group_npz), str(two_group_dump_dir))

    assert results, "compare_cpp returned empty results for two_group fixture"

    failures = [
        f"{key} [worst_row={r.get('worst_row', '?')}]: "
        f"max_abs={r['max_abs']:.3e} (atol={r['atol']:.0e}), "
        f"max_rel={r['max_rel']:.3e} (rtol={r['rtol']:.0e})"
        for key, r in results.items()
        if not r["pass"]
    ]
    assert not failures, (
        f"{len(failures)} two_group stage(s) FAILED:\n"
        + "\n".join(f"  {f}" for f in failures)
    )


def test_two_group_prediction_shape(two_group_npz, two_group_dump_dir):
    """T3 gate: two_group prediction must be shape (2,21,48) — 2 TARGET rows only."""
    _skip_if_absent()
    import json as _json

    manifest_path = two_group_dump_dir / "manifest.json"
    assert manifest_path.exists(), "two_group manifest.json missing"
    manifest      = _json.loads(manifest_path.read_text())
    stages_by_key = {s["key"]: s for s in manifest["stages"]}

    assert "prediction" in stages_by_key, (
        "prediction not in two_group manifest — TARGET-row output not implemented"
    )
    entry = stages_by_key["prediction"]
    assert entry["shape"] == [48, 21, 2], (
        f"two_group prediction shape wrong: expected [48,21,2] (2 TARGET rows), "
        f"got {entry['shape']}"
    )


def test_two_group_sentinel_exercised(two_group_dump_dir, tmp_path_factory, two_group_npz):
    """T3 gate: out-of-group SENTINEL branch must be demonstrably exercised.

    Two verification strategies:

    1. Analytical: with B=4 and group_ids=[0,0,1,1] the expected group mask has
       exactly 8×L SENTINEL entries (out-of-group pairs: (q=0,kv=2), (q=0,kv=3),
       (q=1,kv=2), (q=1,kv=3), and the symmetric pairs).  We confirm ≥1 SENTINEL
       exists in the expected mask — this is always true by construction.

    2. Functional: run the SAME series with cross_learning=True (all group_ids=0,
       full cross-series attention).  The block_00_group output MUST differ between
       the two runs — proving that the different group masks change the computation.
       If block_00_group were identical, the sentinel entries would have had no effect
       and the out-of-group branch would not be truly exercised.
    """
    _skip_if_absent()

    # --- Strategy 1: analytical sentinel count ---
    B = 4
    group_ids_ref = [0, 0, 1, 1]
    SENTINEL = np.finfo(np.float32).min
    # Count cross-group (kv, q) pairs — these are SENTINEL entries per L position
    sentinel_pairs = sum(
        1 for q in range(B) for kv in range(B) if group_ids_ref[q] != group_ids_ref[kv]
    )
    assert sentinel_pairs > 0, (
        f"group_ids=[0,0,1,1] produced zero cross-group pairs — "
        f"out-of-group SENTINEL branch cannot fire"
    )
    # 8 cross-group pairs for B=4, group_ids=[0,0,1,1]
    assert sentinel_pairs == 8, (
        f"expected 8 cross-group pairs for group_ids=[0,0,1,1], got {sentinel_pairs}"
    )

    # --- Strategy 2: functional difference ---
    # Run the same 4 series with --cross-learning (all group_ids=0) and compare
    # block_00_group with the two_group dump.
    npz         = np.load(str(two_group_npz), allow_pickle=False)
    target0_arr = npz["target0_series"]
    cov0_arr    = npz["cov0_series"]
    target1_arr = npz["target1_series"]
    cov1_arr    = npz["cov1_series"]

    d_cl = tmp_path_factory.mktemp("chronos_two_group_cl")

    def write_floats(path, arr):
        path.write_text(
            " ".join("nan" if np.isnan(v) else str(float(v)) for v in arr) + "\n"
        )

    write_floats(d_cl / "item0_target.txt", target0_arr)
    write_floats(d_cl / "item0_cov.txt",    cov0_arr)
    write_floats(d_cl / "item1_target.txt", target1_arr)
    write_floats(d_cl / "item1_cov.txt",    cov1_arr)

    dump_cl = d_cl / "dump"
    dump_cl.mkdir()

    result = subprocess.run(
        [
            str(_BIN),
            "--model",          str(_GGUF),
            "--series",         f"{d_cl / 'item0_target.txt'}:target:0",
            "--series",         f"{d_cl / 'item0_cov.txt'}:past:0",
            "--series",         f"{d_cl / 'item1_target.txt'}:target:0",  # same group 0
            "--series",         f"{d_cl / 'item1_cov.txt'}:past:0",      # same group 0
            "--horizon",        "48",
            "--context-length", "8192",
            "--dump-stages",    str(dump_cl),
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, (
        f"cross-learning two_group CLI failed exit={result.returncode}\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )

    # Load block_00_group from both dumps and assert they differ
    import json as _json

    def load_stage(dump_path, key):
        manifest = _json.loads((dump_path / "manifest.json").read_text())
        for s in manifest["stages"]:
            if s["key"] == key:
                return np.fromfile(str(dump_path / s["file"]), dtype="<f4")
        raise KeyError(f"{key} not in manifest")

    grp_2group    = load_stage(two_group_dump_dir, "block_00_group")
    grp_crosslearn = load_stage(dump_cl,           "block_00_group")

    max_diff = float(np.max(np.abs(grp_2group - grp_crosslearn)))
    assert max_diff > 1e-6, (
        f"block_00_group is identical between 2-group and same-group runs "
        f"(max_diff={max_diff:.3e}); "
        f"the out-of-group SENTINEL is not affecting group attention"
    )


# ---------------------------------------------------------------------------
# T8 — Quantile interpolation bit-parity + mean field
#
# Strategy: self-referencing comparison (C++ interp vs Python interp of C++
# native-21 output) so that model-level differences do not contaminate the
# interpolation parity signal.
#
# Test level sets:
#   subset     [0.1,0.5,0.9]                — all native, expect bit-exact
#   interior   [0.025,0.075,0.333,0.666,0.975] — interp, expect max_abs < 1e-6
#   extrap     [0.0,0.001,0.999,1.0]         — flat-clamp, expect max_abs < 1e-6
#   unordered  [0.9,0.1,0.5]                — native subset, unordered, bit-exact
# ---------------------------------------------------------------------------

def _run_cli_forecast(tmp_path, series, horizon, quantile_levels=None, timeout=180):
    """Run the Chronos CLI and return the parsed JSON dict (or raise AssertionError)."""
    import json as _json

    series_file = tmp_path / "series_qtest.txt"
    series_file.write_text("\n".join(str(float(v)) for v in series) + "\n")

    cmd = [
        str(_BIN),
        "--model",          str(_GGUF),
        "--input",          str(series_file),
        "--horizon",        str(horizon),
        "--context-length", "8192",
    ]
    if quantile_levels is not None:
        cmd += ["--quantile-levels", ",".join(f"{q:.10g}" for q in quantile_levels)]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    assert result.returncode == 0, (
        f"CLI failed exit={result.returncode}\n"
        f"stderr:\n{result.stderr[:1000]}"
    )
    return _json.loads(result.stdout)


def _parse_native21_as_array(data, horizon):
    """Parse a native-21 CLI JSON output into float32 array (1, 21, H)."""
    # quantile_levels from JSON give us the order
    qls = data["quantile_levels"]   # [21]
    fc  = data["forecasts"][0]
    out = np.zeros((1, len(qls), horizon), dtype=np.float32)
    for qi, ql in enumerate(qls):
        key = f"{ql:.4g}"
        vals = fc["quantiles"][key]
        out[0, qi, :] = [v if v is not None else float("nan") for v in vals]
    return out, qls


def _py_interpolate_quantiles(native_levels, native_vals_1qh, req_levels):
    """Python reference: chronos/utils.py::interpolate_quantiles on a (1, 21, H) array.

    native_vals_1qh: shape (1, n_native, H) float32
    req_levels:      list of floats
    Returns: (1, n_req, H) float32 in request order
    """
    try:
        from chronos.utils import interpolate_quantiles as _interp_q
    except ImportError:
        pytest.skip("chronos.utils.interpolate_quantiles not available")

    import torch

    # interpolate_quantiles(query_quantile_levels, original_quantile_levels, original_values)
    # original_values shape: (..., n_native) — last dim is quantile axis.
    # Our native_vals_1qh is (1, n_native, H); reshape to (H, n_native) for the API.
    t = torch.tensor(native_vals_1qh[0].T, dtype=torch.float32)  # (H, n_native)
    native_t = torch.tensor(native_levels, dtype=torch.float32)
    query_t  = torch.tensor(req_levels,    dtype=torch.float32)
    out = _interp_q(query_t, native_t, t)   # → (H, n_req)
    return out.numpy().T[np.newaxis, :, :]  # → (1, n_req, H)


def _parse_cli_quantiles(data, req_levels, horizon):
    """Extract quantile array from a CLI output with custom quantile_levels.

    Returns (1, n_req, H) float32 in the order of req_levels.
    """
    fc  = data["forecasts"][0]
    qls = data["quantile_levels"]   # returned levels (should match req_levels)
    assert len(qls) == len(req_levels), (
        f"returned {len(qls)} levels, expected {len(req_levels)}: {qls}"
    )
    out = np.zeros((1, len(req_levels), horizon), dtype=np.float32)
    for j, ql in enumerate(qls):
        key = f"{ql:.4g}"
        vals = fc["quantiles"].get(key)
        if vals is None:
            # try other formatting
            for k in fc["quantiles"]:
                if abs(float(k) - ql) < 1e-5:
                    vals = fc["quantiles"][k]
                    break
        assert vals is not None, f"quantile key '{key}' not found in {list(fc['quantiles'].keys())}"
        out[0, j, :] = [v if v is not None else float("nan") for v in vals]
    return out


def test_quantile_mean_field(tmp_path):
    """T8: result.mean == native q=0.5 column; present in JSON output."""
    _skip_if_absent()
    import json as _json

    series  = np.sin(np.arange(256) / 6.0).astype(np.float32)
    horizon = 48

    data = _run_cli_forecast(tmp_path, series, horizon)
    fc   = data["forecasts"][0]

    # mean must be present and have the right length
    assert "mean" in fc, f"'mean' key missing from forecast; keys={list(fc.keys())}"
    mean_arr = np.array(fc["mean"], dtype=np.float32)
    assert mean_arr.shape == (horizon,), f"mean shape {mean_arr.shape} != ({horizon},)"
    assert np.all(np.isfinite(mean_arr)), "mean contains non-finite values"

    # mean must equal the native q=0.5 column exactly
    q50_arr = np.array(fc["quantiles"]["0.5"], dtype=np.float32)
    assert np.array_equal(mean_arr, q50_arr), (
        f"mean != quantiles['0.5']: max_diff={np.max(np.abs(mean_arr - q50_arr)):.3e}"
    )


def test_quantile_mean_with_custom_levels(tmp_path):
    """T8: result.mean is still the native q=0.5 column even with custom quantile_levels."""
    _skip_if_absent()

    series  = np.sin(np.arange(256) / 6.0).astype(np.float32)
    horizon = 48

    # Use levels that do NOT include 0.5 to ensure mean is independent
    req_levels = [0.1, 0.9]
    data_custom  = _run_cli_forecast(tmp_path, series, horizon, quantile_levels=req_levels)
    data_native  = _run_cli_forecast(tmp_path, series, horizon)

    fc_custom = data_custom["forecasts"][0]
    fc_native = data_native["forecasts"][0]

    assert "mean" in fc_custom, "'mean' missing from custom-level forecast"
    mean_custom = np.array(fc_custom["mean"], dtype=np.float32)
    mean_native = np.array(fc_native["mean"], dtype=np.float32)

    # mean must be identical regardless of requested levels (it's always native q=0.5)
    assert np.array_equal(mean_custom, mean_native), (
        f"mean changed with custom quantile_levels: max_diff="
        f"{np.max(np.abs(mean_custom.astype(np.float64) - mean_native.astype(np.float64))):.3e}"
    )

    # custom output must NOT have '0.5' in quantiles (it wasn't requested)
    assert "0.5" not in fc_custom.get("quantiles", {}), (
        "0.5 key appeared in quantiles even though it wasn't requested"
    )
    assert len(data_custom["quantile_levels"]) == 2


def test_quantile_subset_exact(tmp_path):
    """T8 SUBSET: native-subset levels must be bit-exact (pure index gather, no math)."""
    _skip_if_absent()

    series  = np.sin(np.arange(256) / 6.0).astype(np.float32)
    horizon = 48

    # NATIVE_21 levels (Chronos-2 model)
    NATIVE_21 = [0.01,0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,
                 0.55,0.6,0.65,0.7,0.75,0.8,0.85,0.9,0.95,0.99]

    # Run with full native-21 (no --quantile-levels flag)
    data_n21 = _run_cli_forecast(tmp_path, series, horizon)
    native_arr, native_qls = _parse_native21_as_array(data_n21, horizon)

    # Test each subset set
    subset_sets = [
        [0.1, 0.5, 0.9],              # interior subset, common default
        [0.5],                          # single median
        [0.01, 0.5, 0.99],            # including extreme native levels
        [0.9, 0.1, 0.5],              # unordered
    ]

    for req_levels in subset_sets:
        data_sub = _run_cli_forecast(tmp_path, series, horizon, quantile_levels=req_levels)
        cpp_sub  = _parse_cli_quantiles(data_sub, req_levels, horizon)  # (1, n_req, H)

        for j, q in enumerate(req_levels):
            # Find the native index for this level
            ni = next(k for k, nl in enumerate(native_qls) if abs(nl - q) < 1e-5)
            expected = native_arr[0, ni, :]     # (H,)
            actual   = cpp_sub[0, j, :]         # (H,)
            assert np.array_equal(actual, expected), (
                f"subset level {q}: not bit-exact with native-21 index {ni}\n"
                f"  max_diff={np.max(np.abs(actual.astype(np.float64)-expected.astype(np.float64))):.3e}"
            )


def test_quantile_interior_interp_parity(tmp_path):
    """T8 INTERIOR: interior non-native levels must match Python interpolate_quantiles, max_abs<1e-6.

    Comparison: C++ interp vs Python interp of THE SAME C++ native-21 output
    (self-referencing, isolates interpolation from model noise).
    """
    _skip_if_absent()
    try:
        from chronos.utils import interpolate_quantiles as _
    except ImportError:
        pytest.skip("chronos.utils not available")

    series  = np.sin(np.arange(256) / 6.0).astype(np.float32)
    horizon = 48
    NATIVE_21 = [0.01,0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,
                 0.55,0.6,0.65,0.7,0.75,0.8,0.85,0.9,0.95,0.99]

    # C++ native-21 (ground truth for self-referencing)
    data_n21  = _run_cli_forecast(tmp_path, series, horizon)
    native_arr, _ = _parse_native21_as_array(data_n21, horizon)  # (1,21,H)

    req_levels_interior = [0.025, 0.075, 0.333, 0.5, 0.666, 0.975]

    # Python reference on C++ native values
    py_ref = _py_interpolate_quantiles(NATIVE_21, native_arr, req_levels_interior)  # (1,n,H)

    # C++ interpolated
    data_interp = _run_cli_forecast(tmp_path, series, horizon, quantile_levels=req_levels_interior)
    cpp_interp  = _parse_cli_quantiles(data_interp, req_levels_interior, horizon)   # (1,n,H)

    max_abs = float(np.max(np.abs(cpp_interp.astype(np.float64) - py_ref.astype(np.float64))))
    assert max_abs < 1e-6, (
        f"interior interpolation max_abs={max_abs:.3e} (want < 1e-6). "
        f"Check -ffp-contract=off on llama-chronos-quantile.cpp"
    )


def test_quantile_extrapolation_parity(tmp_path):
    """T8 EXTRAP: out-of-native-range levels must flat-clamp; match Python, max_abs<1e-6."""
    _skip_if_absent()
    try:
        from chronos.utils import interpolate_quantiles as _
    except ImportError:
        pytest.skip("chronos.utils not available")

    series  = np.sin(np.arange(256) / 6.0).astype(np.float32)
    horizon = 48
    NATIVE_21 = [0.01,0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,
                 0.55,0.6,0.65,0.7,0.75,0.8,0.85,0.9,0.95,0.99]

    data_n21  = _run_cli_forecast(tmp_path, series, horizon)
    native_arr, _ = _parse_native21_as_array(data_n21, horizon)

    req_levels_extrap = [0.0, 0.001, 0.005, 0.995, 0.999, 1.0]

    py_ref = _py_interpolate_quantiles(NATIVE_21, native_arr, req_levels_extrap)

    # The CLI validation only rejects q outside [0,1]; 0.0 and 1.0 are allowed.
    data_extrap = _run_cli_forecast(tmp_path, series, horizon, quantile_levels=req_levels_extrap)
    cpp_extrap  = _parse_cli_quantiles(data_extrap, req_levels_extrap, horizon)

    # flat-clamp semantics: q=0.0 → v(0.01), q=1.0 → v(0.99)
    # verify clamp values match native endpoints
    q_at_0   = cpp_extrap[0, 0, :]   # q=0.0 → v(0.01)
    q_at_001 = native_arr[0, 0, :]   # native index 0 = 0.01
    assert np.array_equal(q_at_0, q_at_001), (
        f"q=0.0 not bit-exact with native q=0.01 (flat-clamp failure); "
        f"max_diff={np.max(np.abs(q_at_0 - q_at_001)):.3e}"
    )

    q_at_1   = cpp_extrap[0, 5, :]    # q=1.0 → v(0.99)
    q_at_099 = native_arr[0, 20, :]   # native index 20 = 0.99
    assert np.array_equal(q_at_1, q_at_099), (
        f"q=1.0 not bit-exact with native q=0.99 (flat-clamp failure); "
        f"max_diff={np.max(np.abs(q_at_1 - q_at_099)):.3e}"
    )

    max_abs = float(np.max(np.abs(cpp_extrap.astype(np.float64) - py_ref.astype(np.float64))))
    assert max_abs < 1e-6, (
        f"extrapolation max_abs={max_abs:.3e} (want < 1e-6)"
    )


def test_native21_parity_unchanged(npz_path, dump_dir):
    """T8 gate: native-21 prediction parity must be unchanged after T7 changes.

    Verifies that adding interpolation support did NOT alter the native-21
    output path (result.quantile_levels=NULL goes through the old code path).
    """
    _skip_if_absent()
    cp = _load_parity()
    results = cp.compare_cpp(str(npz_path), str(dump_dir))
    pred_res = results.get("prediction")
    assert pred_res is not None, "prediction stage missing from compare_cpp results"
    assert pred_res["pass"], (
        f"native-21 prediction parity REGRESSED after T7 changes: {pred_res}"
    )
