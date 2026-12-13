import importlib.util
import pathlib

import numpy as np

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_PARITY = _ROOT / "scripts" / "chronos-parity.py"


def _load_parity():
    spec = importlib.util.spec_from_file_location("chronos_parity", _PARITY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_univariate_fixture_keys_and_shapes(tmp_path):
    cp = _load_parity()
    npz = cp.dump_fixture(
        "univariate",
        np.sin(np.arange(256) / 6.0).astype(np.float32),
        prediction_length=48,
        out_dir=str(tmp_path),
    )
    # all expected keys present
    expected = {
        "patch_feature_context", "patch_feature_future",
        "input_embed_context", "input_embed_future",
        "final_norm", "output_embed", "prediction",
    }
    expected |= {f"block_{i:02d}_{s}" for i in range(12) for s in ("time", "group", "ffn")}
    assert expected <= set(npz.keys())
    # 48-dim patch feature (host-side preprocessing chain: instance-norm + arcsinh + time-encoding + mask)
    assert npz["patch_feature_context"].shape[-1] == 48
    assert npz["patch_feature_future"].shape[-1] == 48
    # context has more patches than future
    assert npz["patch_feature_context"].shape[1] > npz["patch_feature_future"].shape[1]
    # last-dim contract for 768-dim embeddings
    assert npz["input_embed_context"].shape[-1] == 768
    assert npz["input_embed_future"].shape[-1] == 768
    # context embedding has strictly more patch tokens than the future embedding
    assert npz["input_embed_context"].shape[1] > npz["input_embed_future"].shape[1]
    assert npz["block_00_time"].shape[-1] == 768
    assert npz["final_norm"].shape[-1] == 768
    assert npz["output_embed"].shape[-1] == 336
    assert npz["prediction"].shape == (1, 21, 48)
    # all finite
    for k, v in npz.items():
        assert np.isfinite(v).all(), f"non-finite values in {k}"
    # persisted to disk with the same keys
    on_disk = np.load(tmp_path / "univariate.npz")
    assert expected <= set(on_disk.files)


def test_grouped_fixture_activates_group_attention(tmp_path):
    cp = _load_parity()
    rng = np.random.default_rng(0)
    base = np.sin(np.arange(256) / 6.0)
    series = [(base + 0.05 * rng.standard_normal(256)).astype(np.float32) for _ in range(4)]
    npz = cp.dump_fixture(
        "grouped",
        series,
        prediction_length=48,
        out_dir=str(tmp_path),
        cross_learning=True,
    )
    # 4 variates share a group -> prediction has 4 rows
    assert npz["prediction"].shape == (4, 21, 48)
    # The group sublayer ran and transformed the hidden state (it is a distinct
    # sublayer from time attention, with its own residual path and o-projection,
    # so they differ even when group attention is degenerate).  The real evidence
    # of cross-series grouping is the (4,21,48) prediction shape above; a
    # stronger grouped-vs-isolated comparison is deferred to the C++ group-
    # attention phase.
    assert not np.allclose(npz["block_00_group"], npz["block_00_time"])


# ---------------------------------------------------------------------------
# Phase 3 Task 6 — fixture-integrity probe
# ---------------------------------------------------------------------------

def test_group_attention_cross_series_effect(tmp_path):
    """Fixture-integrity probe (Task 6): group attention demonstrably changes per-series values.

    Runs series 0 in ISOLATION (B=1, its own group → degenerate 1×1 softmax, no cross-
    attention) and in a GROUPED batch (B=4, all same group_id → full 4×4 softmax, cross-
    attention with 3 correlated series).  Asserts that block_00_group row 0 DIFFERS between
    the two runs.

    This proves the grouped fixture exercises real cross-series interaction, not a degenerate
    pass — locking the grouped gate as a meaningful regression guard.

    Uses the Python reference (Chronos2Pipeline) for both runs; parity already ties the
    C++ engine to the reference so this also validates the C++ path transitively.
    """
    try:
        from chronos import Chronos2Pipeline  # noqa: F401
    except ImportError:
        import pytest
        pytest.skip("chronos package not available — skipping cross-series probe")

    cp = _load_parity()

    # Reproduce the exact series used by the grouped fixture (seed=0, 4 correlated sine waves).
    rng  = np.random.default_rng(0)
    base = np.sin(np.arange(256) / 6.0)
    series_list = [
        (base + 0.05 * rng.standard_normal(256)).astype(np.float32)
        for _ in range(4)
    ]

    isolated_dir = tmp_path / "probe_isolated"
    grouped_dir  = tmp_path / "probe_grouped"
    isolated_dir.mkdir()
    grouped_dir.mkdir()

    # Isolated: series 0 alone (B=1; group_ids defaults to arange → no cross-attention)
    npz_isolated = cp.dump_fixture(
        "probe_isolated",
        series_list[0],       # single series
        prediction_length=48,
        out_dir=str(isolated_dir),
    )

    # Grouped: all 4 series together (cross_learning=True → all group_ids=0 → 4×4 softmax)
    npz_grouped = cp.dump_fixture(
        "probe_grouped",
        series_list,          # 4 series
        prediction_length=48,
        out_dir=str(grouped_dir),
        cross_learning=True,
    )

    # Extract block_00_group hidden state for series 0 in each run.
    # The reference stores shapes in PyTorch order (B, L, d_model):
    #   isolated: (1, L, 768) — row 0
    #   grouped:  (4, L, 768) — row 0 is the same series but now attended by 3 neighbours
    isolated_grp = npz_isolated["block_00_group"]  # (1, L, 768) or (L, 768)
    grouped_grp  = npz_grouped["block_00_group"]   # (4, L, 768)

    isolated_row0 = isolated_grp[0] if isolated_grp.ndim == 3 else isolated_grp
    grouped_row0  = grouped_grp[0]

    assert isolated_row0.shape == grouped_row0.shape, (
        f"Shape mismatch: isolated {isolated_row0.shape} vs grouped {grouped_row0.shape}"
    )

    # The probe: isolated ≠ grouped (the 4-way softmax changed the per-series hidden state).
    # Use a tight rtol/atol so even a tiny cross-series effect counts as different.
    max_diff = float(np.max(np.abs(isolated_row0.astype(np.float32) -
                                   grouped_row0.astype(np.float32))))
    assert not np.allclose(isolated_row0, grouped_row0, rtol=1e-5, atol=1e-5), (
        "PROBE FAILED: isolated and grouped block_00_group are allclose — "
        "group attention produced no measurable cross-series effect!\n"
        f"max_abs_diff = {max_diff:.3e}  (expected >> 1e-5 for 4 correlated sine waves)"
    )

    # Report for the record (captured by pytest -s or visible in the report).
    print(
        f"\n[probe] isolated vs grouped block_00_group: "
        f"max_abs_diff = {max_diff:.4e}  "
        f"(confirms cross-series effect is {max_diff / 1e-5:.0f}× above 1e-5 threshold)"
    )
