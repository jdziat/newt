#!/usr/bin/env python3
"""Dump per-stage Chronos-2 activations to .npz parity fixtures.

Run as a script to generate canonical fixtures:
    python scripts/chronos-parity.py --out-dir tests/chronos/fixtures

Or import and call dump_fixture() directly from tests.

NPZ key contract (consumed by C++ parity tests):
  patch_feature_context  [*, *, 48]   INPUT of first  call to input_patch_embedding (context patches)
  patch_feature_future   [*, *, 48]   INPUT of second call to input_patch_embedding (future patches)
  input_embed_context    [*, *, 768]  OUTPUT of first  call to input_patch_embedding (context patches)
  input_embed_future     [*, *, 768]  OUTPUT of second call to input_patch_embedding (future patches)
  block_{ii}_time    [*, *, 768]  for ii in 00..11  (TimeSelfAttention output)
  block_{ii}_group   [*, *, 768]  for ii in 00..11  (GroupSelfAttention output)
  block_{ii}_ffn     [*, *, 768]  for ii in 00..11  (FeedForward output)
  final_norm         [*, *, 768]
  output_embed       [*, *, 336]
  prediction         [n_variates, 21, H]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch


def _to_np(x) -> np.ndarray:
    """Convert model output to a float32 numpy array.

    Handles:
    - Plain torch.Tensor: detach + cast + to numpy directly.
    - AttentionOutput (and any other non-Tensor that supports [0]):
      TimeSelfAttention and GroupSelfAttention return an AttentionOutput
      namedtuple-like object (chronos.chronos2.layers.AttentionOutput) that
      is NOT a subclass of tuple/list but does support integer indexing.
      Its first element ([0]) is the hidden_states tensor.  We detect this
      by checking for a non-Tensor that still supports [0].
    """
    if not isinstance(x, torch.Tensor):
        # AttentionOutput / any indexable container — take element 0
        x = x[0]
    return x.detach().to(torch.float32).cpu().numpy()


def dump_covariate_fixture(
    name: str,
    out_dir: str,
    prediction_length: int = 48,
    history_length: int = 256,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Generate a numeric covariate fixture via the dict-based predict() API.

    Item layout (B=3 rows per group):
      row 0 — target          (CHRONOS_ROLE_TARGET)
      row 1 — load            (CHRONOS_ROLE_PAST_COVARIATE — past-only)
      row 2 — temperature     (CHRONOS_ROLE_FUTURE_COVARIATE — known-future)

    Row ordering is determined by preprocess._from_list_of_dicts:
      past_covariate_keys = sorted(past_covariates.keys()) = ["load", "temperature"]
      ordered = [c not in known_future] + [c in known_future]
               = ["load"] + ["temperature"]
    → B=0:target, B=1:load, B=2:temperature (matches C++ fixture ordering).

    Saved arrays
    ------------
    All standard stage keys plus:
      target_series       [history_length]  past target values
      load_series         [history_length]  past load values (past-only covariate)
      temperature_past    [history_length]  past temperature values (known-future covariate)
      temperature_future  [prediction_length] future temperature values

    These extra arrays let the C++ test reconstruct identical --series inputs.

    Uses pipe.predict() with a list-of-dicts — avoids timestamp machinery.
    The predict_df path would also work but requires pandas timestamps.
    """
    from chronos import Chronos2Pipeline

    rng = np.random.default_rng(seed)

    # Deterministic series (seeded for reproducibility)
    t_ctx = np.arange(history_length)
    t_fut = np.arange(prediction_length)

    target_series = np.sin(t_ctx / 6.0).astype(np.float32)
    load_series   = (0.5 + 0.1 * rng.standard_normal(history_length)).astype(np.float32)
    temp_past     = (20.0 + 5.0 * np.sin(t_ctx / 20.0)
                    + 0.5 * rng.standard_normal(history_length)).astype(np.float32)
    temp_future   = (20.0 + 5.0 * np.sin(t_fut / 20.0 + history_length / 20.0)
                    + 0.5 * rng.standard_normal(prediction_length)).astype(np.float32)

    # Dict-based API — preprocess._from_list_of_dicts sorts past_covariate keys,
    # giving row order: target(0), load(1=past-only), temperature(2=known-future).
    inputs = [
        {
            "target": target_series,
            "past_covariates": {
                "load":        load_series,  # past-only: NOT in future_covariates
                "temperature": temp_past,    # known-future: ALSO in future_covariates
            },
            "future_covariates": {
                "temperature": temp_future,  # future values for the known-future covariate
            },
        }
    ]

    torch.manual_seed(0)
    np.random.seed(0)  # deterministic model load

    pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2")
    model = pipe.model
    model.eval()

    captured: dict[str, np.ndarray] = {}
    handles = []

    def hook(key: str):
        def _fn(_module, _inp, out):
            captured[key] = _to_np(out)
        return _fn

    _input_embed_calls: list[np.ndarray] = []
    _input_patch_inputs: list[np.ndarray] = []

    def _input_embed_hook(_module, _inp, out):
        _input_embed_calls.append(_to_np(out))
        _input_patch_inputs.append(_to_np(_inp[0]))

    handles.append(model.input_patch_embedding.register_forward_hook(_input_embed_hook))
    handles.append(model.output_patch_embedding.register_forward_hook(hook("output_embed")))
    handles.append(model.encoder.final_layer_norm.register_forward_hook(hook("final_norm")))

    for i, blk in enumerate(model.encoder.block):
        handles.append(blk.layer[0].register_forward_hook(hook(f"block_{i:02d}_time")))
        handles.append(blk.layer[1].register_forward_hook(hook(f"block_{i:02d}_group")))
        handles.append(blk.layer[2].register_forward_hook(hook(f"block_{i:02d}_ffn")))

    try:
        with torch.no_grad():
            preds = pipe.predict(inputs, prediction_length=prediction_length)
    finally:
        for h in handles:
            h.remove()

    # Both input_patch_embedding calls captured:
    # calls[0] = context patches  (B=3, ncp, 48)
    # calls[-1] = future patches  (B=3, nop, 48)
    captured["patch_feature_context"] = _input_patch_inputs[0]
    captured["patch_feature_future"]  = _input_patch_inputs[-1]
    captured["input_embed_context"]   = _input_embed_calls[0]
    captured["input_embed_future"]    = _input_embed_calls[-1]

    # pipe.predict returns [tensor(n_targets=1, n_quantiles, H)] for our single item.
    # Concatenate over items (just 1 here) → shape (1, 21, 48).
    captured["prediction"] = np.concatenate([_to_np(p) for p in preds], axis=0)

    # Save raw series arrays so the C++ test can feed identical --series inputs.
    captured["target_series"]      = target_series
    captured["load_series"]        = load_series
    captured["temperature_past"]   = temp_past
    captured["temperature_future"] = temp_future

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    np.savez(Path(out_dir) / f"{name}.npz", **captured)
    return captured


def dump_fixture(
    name: str,
    inputs,
    prediction_length: int,
    out_dir: str,
    **predict_kwargs,
) -> dict[str, np.ndarray]:
    """Run amazon/chronos-2 on *inputs*, capture intermediates, save <out_dir>/<name>.npz.

    Parameters
    ----------
    name:
        Base name for the output file (without extension).
    inputs:
        Either a single 1-D array/tensor (univariate) or a list of 1-D
        arrays/tensors (multivariate / grouped).  A bare 1-D input is
        automatically wrapped in a list before passing to pipe.predict(),
        which requires an iterable of series.
    prediction_length:
        Number of future time steps to forecast.
    out_dir:
        Directory where <name>.npz is written.
    **predict_kwargs:
        Forwarded to pipe.predict() (e.g. cross_learning=True).

    Returns
    -------
    dict mapping NPZ key names to float32 numpy arrays.
    """
    from chronos import Chronos2Pipeline

    torch.manual_seed(0)
    np.random.seed(0)

    pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2")
    model = pipe.model
    model.eval()

    # Normalise: pipe.predict() rejects a bare 1-D tensor/array — wrap it.
    if isinstance(inputs, (np.ndarray, torch.Tensor)) and inputs.ndim == 1:
        inputs = [inputs]

    captured: dict[str, np.ndarray] = {}
    handles = []

    def hook(key: str):
        def _fn(_module, _inp, out):
            captured[key] = _to_np(out)
        return _fn

    # input_patch_embedding is called TWICE per forward pass:
    #   1st call — context patches  → output shape (*, n_context_patches, 768)
    #   2nd call — future patches   → output shape (*, n_future_patches, 768)
    # A single-key hook would keep only the last call (future), which is
    # misleading since the context embedding is the primary C++ parity target.
    # We use a stateful list hook to capture both calls as distinct keys.
    # The MODULE INPUT (inp[0]) is the 48-dim per-patch feature tensor encoding
    # the full host-side preprocessing chain (instance-norm, arcsinh, time
    # encoding, masking) — captured here so the C++ engine can validate its
    # preprocessing against it.
    _input_embed_calls: list[np.ndarray] = []
    _input_patch_inputs: list[np.ndarray] = []

    def _input_embed_hook(_module, _inp, out):
        _input_embed_calls.append(_to_np(out))
        _input_patch_inputs.append(_to_np(_inp[0]))

    handles.append(
        model.input_patch_embedding.register_forward_hook(_input_embed_hook)
    )
    handles.append(
        model.output_patch_embedding.register_forward_hook(hook("output_embed"))
    )
    handles.append(
        model.encoder.final_layer_norm.register_forward_hook(hook("final_norm"))
    )

    # Encoder blocks: layer[0]=TimeSelfAttention, layer[1]=GroupSelfAttention,
    # layer[2]=FeedForward.  The attention sublayers return AttentionOutput
    # objects; _to_np handles them via [0] indexing.
    for i, blk in enumerate(model.encoder.block):
        handles.append(
            blk.layer[0].register_forward_hook(hook(f"block_{i:02d}_time"))
        )
        handles.append(
            blk.layer[1].register_forward_hook(hook(f"block_{i:02d}_group"))
        )
        handles.append(
            blk.layer[2].register_forward_hook(hook(f"block_{i:02d}_ffn"))
        )

    try:
        with torch.no_grad():
            preds = pipe.predict(
                inputs,
                prediction_length=prediction_length,
                **predict_kwargs,
            )
    finally:
        for h in handles:
            h.remove()

    # Assign both input_patch_embedding calls captured above.
    # _input_embed_calls[0]  = context patches (first  call, more tokens)
    # _input_embed_calls[-1] = future  patches (second call, fewer tokens)
    captured["patch_feature_context"] = _input_patch_inputs[0]
    captured["patch_feature_future"] = _input_patch_inputs[-1]
    captured["input_embed_context"] = _input_embed_calls[0]
    captured["input_embed_future"] = _input_embed_calls[-1]

    # pipe.predict returns a list of tensors, one per input series.
    # Each tensor has shape (1, num_quantiles, H).  Concatenate along axis=0
    # to get (n_variates, num_quantiles, H), which satisfies both the univariate
    # contract (1, 21, 48) and the grouped contract (4, 21, 48).
    captured["prediction"] = np.concatenate(
        [_to_np(p) for p in preds], axis=0
    )

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    np.savez(Path(out_dir) / f"{name}.npz", **captured)
    return captured


# ---------------------------------------------------------------------------
# C++ dump comparator — CPU-vs-Python-reference
# ---------------------------------------------------------------------------

# Per-stage tolerance table — longest-prefix match.
# Pass condition: max_abs_err <= atol  OR  max_rel_err <= rtol.
_TOL_TABLE: list[tuple[str, float, float]] = [
    ("patch_feature_", 1e-6, 1e-5),
    ("input_embed_",   1e-5, 1e-4),
    ("block_",         1e-4, 1e-3),
    ("final_norm",     1e-4, 1e-3),
    ("output_embed",   1e-3, 1e-3),
    ("prediction",     2e-3, 2e-3),
]

# ---------------------------------------------------------------------------
# Cross-backend tolerance table — GPU vs CPU reference (dump-vs-dump).
# Separate from _TOL_TABLE; keyed by backend name (lower-case).
#
# Pass condition per row: max_abs <= atol  OR  max_rel <= rtol.
# Zero bands for patch_feature_*: host-only preprocessing — any nonzero value
# means the GPU dump was corrupted (upload/dump bug), not a rounding difference.
#
# Measured on Vulkan RADV GFX1151 (AMD Strix Halo iGPU) 2026-06-29.
# All non-pinned bands set at 3–4× worst-row measured drift.
# ---------------------------------------------------------------------------
_XTOL: dict[str, list[tuple[str, float, float]]] = {
    # Vulkan — RADV GFX1151 (AMD Strix Halo iGPU) — measured 2026-06-29.
    #
    # Worst-row drift measured across 4 fixtures (univariate/two_group/
    # covariate_numeric/allmasked_group) then set at 3-4× headroom.
    #
    # patch_feature_*  : host-only; pinned exact — any nonzero = bug.
    # input_embed_*    : max_abs=1.30e-4 (covnum) → atol=5e-4 (4×).
    #                    Large rtol because near-zero entries dominate rel.
    # block_*          : max_abs=1.52e-2 (covnum block_05_time) → atol=6e-2 (4×).
    #                    FP16 accumulation drift across 12 attention blocks.
    # final_norm       : max_abs=6.25e-3 (covnum) → atol=2.5e-2 (4×).
    # output_embed     : max_abs=2.03e-3 (covnum) → atol=8e-3 (4×).
    # prediction       : max_abs=4.31e-4 (two_group) → atol=2e-3 (<3e-3 tight).
    "vulkan": [
        ("patch_feature_", 0.0,    0.0  ),   # pinned: host-only, must be exact
        ("input_embed_",   5e-4,   20.0 ),   # atol covers all; rtol = near-zero fallback
        ("block_",         6e-2,   100.0),   # FP16 accumulation; rtol for near-zero rows
        ("final_norm",     2.5e-2, 100.0),
        ("output_embed",   8e-3,   5.0  ),
        ("prediction",     2e-3,   1.0  ),   # tight: NOT 3e-3; worst measured 4.3e-4
    ],
    # ROCm/HIP — AMD Strix Halo gfx1151 (FP32 ALU; no FP16 accumulation drift).
    # Measured across 4 fixtures (univariate/two_group/covariate_numeric/
    # allmasked_group) on 2026-06-29, then set at 4× worst-row measured drift.
    #
    # patch_feature_*  : host-only; pinned exact — any nonzero = bug.
    # input_embed_*    : max_abs=1.94e-7 (two_group/covnum) → atol=8e-7 (4×).
    #                    rtol large: near-zero entries inflate rel err.
    # block_*          : max_abs=3.05e-5 (allmasked block_09-11) → atol=1.2e-4 (4×).
    #                    FP32 is 500× tighter than Vulkan FP16 accumulation.
    # final_norm       : max_abs=4.29e-6 (two_group/allmasked) → atol=1.8e-5 (4×).
    # output_embed     : max_abs=6.56e-7 (covnum) → atol=2.7e-6 (4×).
    # prediction       : max_abs=5.96e-7 (covnum) → atol=2.5e-6 (4×). Very tight.
    "rocm": [
        ("patch_feature_", 0.0,    0.0  ),   # pinned: host-only, must be exact
        ("input_embed_",   8e-7,   50.0 ),   # atol covers all; rtol = near-zero fallback
        ("block_",         1.2e-4, 100.0),   # FP32 (gfx1151); measured 3.05e-5
        ("final_norm",     1.8e-5, 100.0),   # measured 4.29e-6 → 4×
        ("output_embed",   2.7e-6, 10.0 ),   # measured 6.56e-7 → 4×
        ("prediction",     2.5e-6, 1.0  ),   # measured 5.96e-7 → 4×; very tight
    ],
    # CUDA — RTX PRO 6000 Blackwell (CC 12.0), measured 2026-07-02 across the 4
    # fixtures with the GGML_PREC_F32 fix (chronos matmuls run true-F32 GEMMs:
    # mmf/TF32 excluded, cuBLAS math mode pinned to DEFAULT_MATH per node).
    # Bands set at ~4x worst-row measured drift, same methodology as vulkan/rocm.
    # Pre-fix TF32 numbers for reference: block_ ~1.0e-2, prediction 4.6e-4 —
    # a TF32 regression trips every band below by >100x.
    #
    # patch_feature_*  : host-only; pinned exact — any nonzero = bug.
    # input_embed_*    : max_abs=1.27e-7 → atol=8e-7 (>4x).
    # block_           : max_abs=3.05e-5 (block_03/04) → atol=1.2e-4 (4x).
    # final_norm       : max_abs=1.27e-5 → atol=5e-5 (4x).
    # output_embed     : max_abs=1.07e-6 → atol=4.5e-6 (4x).
    # prediction       : max_abs=5.36e-7 → atol=2.5e-6 (4x). Very tight.
    "cuda": [
        ("patch_feature_", 0.0,    0.0  ),   # pinned: host-only, must be exact
        ("input_embed_",   8e-7,   50.0 ),   # atol covers all; rtol = near-zero fallback
        ("block_",         1.2e-4, 100.0),   # true F32 GEMMs; measured 3.05e-5
        ("final_norm",     5e-5,   100.0),   # measured 1.27e-5 → 4x
        ("output_embed",   4.5e-6, 10.0 ),   # measured 1.07e-6 → 4x
        ("prediction",     2.5e-6, 1.0  ),   # measured 5.36e-7 → 4x; very tight
    ],
}


def _get_xtol(key: str, backend: str) -> tuple[float, float]:
    """Return (atol, rtol) for *key* from the per-backend _XTOL table.

    Uses longest-prefix match.  Falls back to (1e-3, 1e-3) if the backend
    is unknown or the key matches nothing.
    """
    table = _XTOL.get(backend.lower(), [])
    best_prefix = ""
    best_atol   = 1e-3
    best_rtol   = 1e-3
    for prefix, atol, rtol in table:
        if key.startswith(prefix) and len(prefix) > len(best_prefix):
            best_prefix = prefix
            best_atol   = atol
            best_rtol   = rtol
    return best_atol, best_rtol


def _get_tol(key: str) -> tuple[float, float]:
    """Return (rtol, atol) for *key* using longest-prefix match."""
    best_prefix: str = ""
    best_rtol: float = 1e-3
    best_atol: float = 1e-3
    for prefix, rtol, atol in _TOL_TABLE:
        if key.startswith(prefix) and len(prefix) > len(best_prefix):
            best_prefix = prefix
            best_rtol   = rtol
            best_atol   = atol
    return best_rtol, best_atol


def compare_cpp(
    npz_path: str,
    dump_dir: str,
) -> dict[str, dict]:
    """Compare C++ stage dumps against a parity npz fixture.

    Reads ``<dump_dir>/manifest.json`` (written by the C++ engine when
    ``dump_dir`` is set), loads each ``.bin`` stage as little-endian f32,
    and compares flat-ravelled against ``npz[key].astype(f32).ravel()``.

    Flat-ravel note: C-order ravel of npz shape ``(B, L, C)`` is identical
    to the ggml-native flat layout ``[C, L, B]`` (ne0=C fastest) for any B.
    No transpose is needed.

    Per-row comparison: for any stage whose reference array has ndim >= 1,
    errors are computed per row (axis 0, i.e. per-B).  ALL rows must pass
    the tolerance gate.  The worst-row index is reported on failure.  At
    B=1 this collapses to the previous flat behaviour (one row).

    Parameters
    ----------
    npz_path:
        Path to the reference ``.npz`` fixture.
    dump_dir:
        Directory written by the C++ engine (contains ``manifest.json`` +
        ``<key>.bin`` files).

    Returns
    -------
    dict mapping each stage key to::

        {
            "pass": bool,
            "max_abs": float,       # worst row max_abs
            "max_rel": float,       # worst row max_rel
            "worst_row": int,       # row index with highest max_abs
            "rtol": float,
            "atol": float,
        }

    Keys missing from the npz are silently skipped.
    """
    import json

    dump_path     = Path(dump_dir)
    manifest_path = dump_path / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest.json not found in {dump_dir}")

    with open(manifest_path) as fh:
        manifest = json.load(fh)

    npz     = np.load(npz_path)
    results: dict[str, dict] = {}

    for stage in manifest["stages"]:
        key   = stage["key"]
        fname = stage["file"]

        if key not in npz:
            # Stage not in reference — skip silently (future tasks add more)
            continue

        bin_file = dump_path / fname
        if not bin_file.exists():
            results[key] = {
                "pass": False, "max_abs": float("inf"), "max_rel": float("inf"),
                "worst_row": 0, "rtol": 0.0, "atol": 0.0,
                "error": f"bin file missing: {fname}",
            }
            print(f"  FAIL {key}: bin file missing ({fname})")
            continue

        cpp_flat = np.fromfile(bin_file, dtype="<f4")
        ref      = npz[key].astype(np.float32)
        ref_flat = ref.ravel()

        if len(cpp_flat) != len(ref_flat):
            results[key] = {
                "pass": False, "max_abs": float("inf"), "max_rel": float("inf"),
                "worst_row": 0, "rtol": 0.0, "atol": 0.0,
                "error": f"length mismatch: cpp={len(cpp_flat)} npz={len(ref_flat)}",
            }
            print(f"  FAIL {key}: length cpp={len(cpp_flat)} vs npz={len(ref_flat)}")
            continue

        rtol, atol = _get_tol(key)

        # Per-row comparison: reshape to (B, N_per_row) where B = ref.shape[0].
        # At B=1 this is identical to the previous flat comparison.
        B = ref.shape[0] if ref.ndim >= 1 else 1
        n_per_row = len(ref_flat) // B

        ref_rows = ref_flat.reshape(B, n_per_row)
        cpp_rows = cpp_flat.reshape(B, n_per_row)

        row_abs_err = np.abs(cpp_rows - ref_rows)                      # (B, N)
        row_ref_abs = np.abs(ref_rows)                                  # (B, N)
        row_rel_err = row_abs_err / np.maximum(row_ref_abs, 1e-8)      # (B, N)

        row_max_abs = row_abs_err.max(axis=1)  # (B,)
        row_max_rel = row_rel_err.max(axis=1)  # (B,)

        # Each row passes if its max_abs <= atol OR its max_rel <= rtol
        row_pass = (row_max_abs <= atol) | (row_max_rel <= rtol)  # (B,)

        passed    = bool(np.all(row_pass))
        # Report the failing row with the highest max_abs; fall back to global argmax when all pass.
        if not passed:
            worst_row = int(np.argmax(np.where(row_pass, -1, row_max_abs)))
        else:
            worst_row = int(np.argmax(row_max_abs))
        max_abs   = float(row_max_abs[worst_row])
        max_rel   = float(row_max_rel[worst_row])

        results[key] = {
            "pass":      passed,
            "max_abs":   max_abs,
            "max_rel":   max_rel,
            "worst_row": worst_row,
            "rtol":      rtol,
            "atol":      atol,
        }

        status = "PASS" if passed else "FAIL"
        row_info = f" [worst_row={worst_row}]" if B > 1 else ""
        print(
            f"  {status} {key}: "
            f"max_abs={max_abs:.3e} (atol={atol:.0e}), "
            f"max_rel={max_rel:.3e} (rtol={rtol:.0e})"
            f"{row_info}"
        )

    return results


def compare_cpp_dumps(
    ref_dir: str,
    test_dir: str,
    backend: str,
    measure: bool = False,
) -> dict[str, dict]:
    """Compare two C++ stage dump directories (CPU ref vs GPU test).

    Reads ``manifest.json`` from BOTH dirs; intersects stage keys (key missing
    in test → FAIL; shape mismatch → FAIL); loads both ``.bin`` via
    ``np.fromfile('<f4')`` (length mismatch → FAIL); splits rows on the LAST
    manifest dim (ggml ne2=B, slowest), mirroring ``compare_cpp``'s exact
    reshape; per-row ``max_abs<=atol OR max_rel<=rtol``
    (rel = abs / maximum(|ref|, 1e-8)); ALL rows must pass; reports
    ``worst_row/max_abs/max_rel`` in the same dict shape as ``compare_cpp``.

    Additionally asserts ``np.all(np.isfinite(test))`` per stage — a
    zero-tolerance finiteness predicate that bands can **never** mask.

    Parameters
    ----------
    ref_dir:
        CPU dump directory (reference).
    test_dir:
        GPU dump directory (device under test).
    backend:
        Backend name for ``_XTOL`` lookup (e.g. ``"vulkan"``).
    measure:
        If ``True`` use inf tolerance bands (always pass) — just record
        per-stage worst-row max_abs/max_rel.  Finiteness check still applies.

    Returns
    -------
    dict mapping each stage key to::

        {
            "pass":      bool,   # tol_pass AND finite
            "finite":    bool,   # np.all(np.isfinite(test_flat))
            "max_abs":   float,
            "max_rel":   float,
            "worst_row": int,
            "atol":      float,
            "rtol":      float,
        }

    Keys absent from the *test* dump are present with ``pass=False``.
    """
    import json

    ref_path  = Path(ref_dir)
    test_path = Path(test_dir)

    for d, label in [(ref_path, "ref_dir"), (test_path, "test_dir")]:
        mp = d / "manifest.json"
        if not mp.exists():
            raise FileNotFoundError(f"manifest.json not found in {label}: {d}")

    with open(ref_path  / "manifest.json") as fh:
        ref_manifest  = json.load(fh)
    with open(test_path / "manifest.json") as fh:
        test_manifest = json.load(fh)

    ref_stages  = {s["key"]: s for s in ref_manifest["stages"]}
    test_stages = {s["key"]: s for s in test_manifest["stages"]}

    results: dict[str, dict] = {}

    for key, ref_stage in ref_stages.items():
        if key not in test_stages:
            results[key] = {
                "pass": False, "finite": None,
                "max_abs": float("inf"), "max_rel": float("inf"),
                "worst_row": 0, "atol": 0.0, "rtol": 0.0,
                "error": f"key '{key}' missing from test dump",
            }
            print(f"  FAIL {key}: missing from test dump")
            continue

        test_stage = test_stages[key]

        # Shape check
        ref_shape  = ref_stage["shape"]
        test_shape = test_stage["shape"]
        if ref_shape != test_shape:
            results[key] = {
                "pass": False, "finite": None,
                "max_abs": float("inf"), "max_rel": float("inf"),
                "worst_row": 0, "atol": 0.0, "rtol": 0.0,
                "error": f"shape mismatch: ref={ref_shape} test={test_shape}",
            }
            print(f"  FAIL {key}: shape mismatch ref={ref_shape} test={test_shape}")
            continue

        ref_bin  = ref_path  / ref_stage["file"]
        test_bin = test_path / test_stage["file"]

        missing = None
        for bfile, blab in [(ref_bin, "ref"), (test_bin, "test")]:
            if not bfile.exists():
                missing = blab
                break

        if missing is not None:
            results[key] = {
                "pass": False, "finite": None,
                "max_abs": float("inf"), "max_rel": float("inf"),
                "worst_row": 0, "atol": 0.0, "rtol": 0.0,
                "error": f"{missing} bin missing",
            }
            print(f"  FAIL {key}: {missing} bin missing")
            continue

        ref_flat  = np.fromfile(ref_bin,  dtype="<f4")
        test_flat = np.fromfile(test_bin, dtype="<f4")

        n_total = 1
        for d in ref_shape:
            n_total *= d

        if len(ref_flat) != n_total or len(test_flat) != n_total:
            results[key] = {
                "pass": False, "finite": None,
                "max_abs": float("inf"), "max_rel": float("inf"),
                "worst_row": 0, "atol": 0.0, "rtol": 0.0,
                "error": (f"length mismatch: ref={len(ref_flat)} "
                          f"test={len(test_flat)} expected={n_total}"),
            }
            print(f"  FAIL {key}: length mismatch ref={len(ref_flat)} "
                  f"test={len(test_flat)} expected={n_total}")
            continue

        # Zero-tolerance finiteness predicate — bands can never mask NaN.
        finite = bool(np.all(np.isfinite(test_flat)))

        if measure:
            atol = float("inf")
            rtol = float("inf")
        else:
            atol, rtol = _get_xtol(key, backend)

        # Split rows on the LAST manifest dim (ggml ne2=B slowest).
        # ref_shape = [ne0, ne1, ne2]; B = ref_shape[-1].
        B         = ref_shape[-1]
        n_per_row = n_total // B
        ref_rows  = ref_flat.reshape(B, n_per_row)
        test_rows = test_flat.reshape(B, n_per_row)

        row_abs = np.abs(test_rows - ref_rows)
        row_ref_abs = np.abs(ref_rows)
        row_rel = row_abs / np.maximum(row_ref_abs, 1e-8)

        row_max_abs = row_abs.max(axis=1)   # (B,)
        row_max_rel = row_rel.max(axis=1)   # (B,)

        row_pass  = (row_max_abs <= atol) | (row_max_rel <= rtol)
        tol_pass  = bool(np.all(row_pass))
        passed    = tol_pass and finite

        if not tol_pass:
            worst_row = int(np.argmax(np.where(row_pass, -1.0, row_max_abs)))
        else:
            worst_row = int(np.argmax(row_max_abs))
        max_abs = float(row_max_abs[worst_row])
        max_rel = float(row_max_rel[worst_row])

        results[key] = {
            "pass":      passed,
            "finite":    finite,
            "max_abs":   max_abs,
            "max_rel":   max_rel,
            "worst_row": worst_row,
            "atol":      atol,
            "rtol":      rtol,
        }

        if measure:
            row_info = f" [worst_row={worst_row}]" if B > 1 else ""
            fin_tag  = "" if finite else " [NaN!]"
            print(
                f"  MEASURE {key}: "
                f"max_abs={max_abs:.3e}  max_rel={max_rel:.3e}"
                f"{row_info}{fin_tag}"
            )
        else:
            status   = "PASS" if passed else ("FAIL[NaN]" if not finite else "FAIL")
            row_info = f" [worst_row={worst_row}]" if B > 1 else ""
            print(
                f"  {status} {key}: "
                f"max_abs={max_abs:.3e} (atol={atol:.0e}), "
                f"max_rel={max_rel:.3e} (rtol={rtol:.0e})"
                f"{row_info}"
            )

    return results


# ---------------------------------------------------------------------------
# allmasked_group fixture
# ---------------------------------------------------------------------------

def dump_allmasked_group_fixture(
    name: str,
    out_dir: str,
    prediction_length: int = 48,
    history_length: int = 250,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Generate a 2-series same-group fixture where BOTH series have NaN patch 0.

    Layout (B=2, one group, group_ids=[0,0]):
      row 0 — target       (CHRONOS_ROLE_TARGET, NaN in original[0..9])
      row 1 — past_cov     (CHRONOS_ROLE_PAST_COVARIATE, NaN in original[0..9])

    Both series have history_length=250 (non-multiple of 16) so left-pad=6.
    Patch 0 covers padded positions [0..15]:
      [0..5]  = NaN-pad (always)
      [6..15] = original[0..9]  ← set to NaN → patch 0 entirely unobserved

    This creates a genuine multi-key fully-masked GROUP-attention softmax row:
    - attn_mask[b=0, l=0] = 0 and attn_mask[b=1, l=0] = 0
    - group_mask[l=0]: all B*B=4 entries = MASK_SENTINEL (fully masked)
    - Expected: softmax([SENTINEL, SENTINEL]) = uniform [0.5, 0.5] (finite)
    - Functional check: block_NN_group[b=0, l=0] ≈ block_NN_group[b=1, l=0]
      (both queries get the same uniform attention → identical output = mean(V))

    This fixture is REFERENCE-BACKED: PyTorch softmax([FLT_LOWEST, FLT_LOWEST])
    = [0.5, 0.5] (max-subtraction trick; FLT_LOWEST - FLT_LOWEST = 0; exp(0)=1;
    output = 1/B per key).  Both Python and C++ engines produce finite output.

    Saved arrays
    ------------
    All standard stage keys plus:
      target_series  [history_length]  includes NaN
      cov_series     [history_length]  includes NaN
      prediction     [1, 21, H]        one target → shape (1, 21, H)
    """
    from chronos import Chronos2Pipeline

    rng = np.random.default_rng(seed)
    t   = np.arange(history_length)

    # Both series: NaN in first 10 positions so patch 0 is entirely unobserved.
    target = np.sin(t / 6.0).astype(np.float32)
    target[:10] = np.nan   # original[0..9] → patch 0 all-NaN after 6-pad

    cov = (0.5 + 0.1 * rng.standard_normal(history_length)).astype(np.float32)
    cov[:10] = np.nan      # same: patch 0 all-NaN for the covariate

    # One item (one group): target + past_covariate → B=2 rows, group_ids=[0,0].
    inputs = [
        {
            "target":          target,
            "past_covariates": {"cov": cov},
        }
    ]

    torch.manual_seed(0)
    np.random.seed(0)

    pipe  = Chronos2Pipeline.from_pretrained("amazon/chronos-2")
    model = pipe.model
    model.eval()

    captured: dict[str, np.ndarray] = {}
    handles = []

    def hook(key: str):
        def _fn(_module, _inp, out):
            captured[key] = _to_np(out)
        return _fn

    _input_embed_calls: list[np.ndarray]  = []
    _input_patch_inputs: list[np.ndarray] = []

    def _input_embed_hook(_module, _inp, out):
        _input_embed_calls.append(_to_np(out))
        _input_patch_inputs.append(_to_np(_inp[0]))

    handles.append(model.input_patch_embedding.register_forward_hook(_input_embed_hook))
    handles.append(model.output_patch_embedding.register_forward_hook(hook("output_embed")))
    handles.append(model.encoder.final_layer_norm.register_forward_hook(hook("final_norm")))

    for i, blk in enumerate(model.encoder.block):
        handles.append(blk.layer[0].register_forward_hook(hook(f"block_{i:02d}_time")))
        handles.append(blk.layer[1].register_forward_hook(hook(f"block_{i:02d}_group")))
        handles.append(blk.layer[2].register_forward_hook(hook(f"block_{i:02d}_ffn")))

    try:
        with torch.no_grad():
            preds = pipe.predict(inputs, prediction_length=prediction_length)
    finally:
        for h in handles:
            h.remove()

    captured["patch_feature_context"] = _input_patch_inputs[0]
    captured["patch_feature_future"]  = _input_patch_inputs[-1]
    captured["input_embed_context"]   = _input_embed_calls[0]
    captured["input_embed_future"]    = _input_embed_calls[-1]

    # pipe.predict returns [tensor(1, n_q, H)] for one item/target → (1, 21, H)
    captured["prediction"] = np.concatenate([_to_np(p) for p in preds], axis=0)

    # Raw series for CLI reconstruction
    captured["target_series"] = target
    captured["cov_series"]    = cov

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    np.savez(Path(out_dir) / f"{name}.npz", **captured)
    return captured


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Dump Chronos-2 parity fixtures")
    ap.add_argument("--out-dir", default="tests/chronos/fixtures")
    ap.add_argument("--prediction-length", type=int, default=48)

    # C++ dump comparator mode (CPU-vs-Python reference)
    ap.add_argument(
        "--compare",
        action="store_true",
        help="Compare a C++ dump against a parity npz fixture",
    )
    ap.add_argument("--npz",  default=None, help="Path to reference .npz fixture")
    ap.add_argument("--dump", default=None, help="Path to C++ dump directory")

    # Cross-backend dump comparator mode (CPU-ref dump vs GPU-test dump)
    ap.add_argument(
        "--compare-dumps",
        action="store_true",
        help="Compare two C++ dump directories (ref vs test backend)",
    )
    ap.add_argument("--ref-dump",  default=None, help="CPU reference dump directory")
    ap.add_argument("--test-dump", default=None, help="GPU test dump directory")
    ap.add_argument(
        "--backend",
        default="vulkan",
        help="Backend name for _XTOL lookup (vulkan/rocm/cuda)",
    )
    ap.add_argument(
        "--measure",
        action="store_true",
        help="Measure mode: use inf tolerance bands, just record drift",
    )

    args = ap.parse_args()

    if args.compare:
        if not args.npz or not args.dump:
            ap.error("--compare requires --npz and --dump")
        results = compare_cpp(args.npz, args.dump)
        all_pass = all(v.get("pass", False) for v in results.values())
        raise SystemExit(0 if all_pass else 1)

    if args.compare_dumps:
        if not args.ref_dump or not args.test_dump:
            ap.error("--compare-dumps requires --ref-dump and --test-dump")
        mode = "MEASURE" if args.measure else "COMPARE"
        print(f"[{mode}] {args.ref_dump} vs {args.test_dump} (backend={args.backend})")
        results = compare_cpp_dumps(
            args.ref_dump,
            args.test_dump,
            args.backend,
            measure=args.measure,
        )
        if args.measure:
            print("\n--- Worst-row drift summary ---")
            for key, r in results.items():
                print(f"  {key}: max_abs={r['max_abs']:.3e}  max_rel={r['max_rel']:.3e}")
        all_pass = all(v.get("pass", True if args.measure else False)
                       for v in results.values())
        if not args.measure:
            print(f"\nOverall: {'PASS' if all_pass else 'FAIL'}")
        raise SystemExit(0 if (args.measure or all_pass) else 1)

    print("Generating univariate fixture …")
    dump_fixture(
        "univariate",
        np.sin(np.arange(256) / 6.0).astype(np.float32),
        prediction_length=args.prediction_length,
        out_dir=args.out_dir,
    )

    print("Generating grouped fixture …")
    rng  = np.random.default_rng(0)
    base = np.sin(np.arange(256) / 6.0)
    series = [
        (base + 0.05 * rng.standard_normal(256)).astype(np.float32)
        for _ in range(4)
    ]
    dump_fixture(
        "grouped",
        series,
        prediction_length=args.prediction_length,
        out_dir=args.out_dir,
        cross_learning=True,
    )

    print("Generating nan_univariate fixture …")
    # Length 250 (not a multiple of 16) so the NaN left-pad path fires.
    # pad = 256 - 250 = 6; ncp = ceil(250/16) = 16.
    #
    # NaN pattern designed to exercise BOTH key paths:
    #   1. NaN left-pad: fires because length=250 (pad=6 > 0).
    #   2. Finite-sentinel masked-softmax: requires patch 0 entirely unobserved.
    #      After left-pad=6, patch 0 covers padded positions [0..15]:
    #        - positions [0..5]  = NaN-pad (always)
    #        - positions [6..15] = original[0..9]
    #      → setting original[0..9] = NaN makes patch 0 all-NaN → attn_mask_1d[0]=0
    #      → MASK_SENTINEL is added to patch-0 logits in time attention.
    #
    # Total NaN: 10 (first patch) + 15 (scatter at step 16 from idx 10) = 25/250 = 10%.
    nan_series = np.sin(np.arange(250) / 6.0).astype(np.float32)
    nan_series[:10] = np.nan          # original[0..9] → entire patch 0 unobserved
    nan_series[10::16] = np.nan       # scatter ~15 more NaN throughout the series
    dump_fixture(
        "nan_univariate",
        nan_series,
        prediction_length=args.prediction_length,
        out_dir=args.out_dir,
    )

    print("Generating degenerate_scale fixture …")
    # Constant series: instance-norm produces scale==0 → clamped to eps=1e-5.
    # Length 256 (clean multiple of 16).
    degenerate_series = np.full(256, 5.0, dtype=np.float32)
    dump_fixture(
        "degenerate_scale",
        degenerate_series,
        prediction_length=args.prediction_length,
        out_dir=args.out_dir,
    )

    print("Generating covariate_numeric fixture …")
    dump_covariate_fixture(
        "covariate_numeric",
        out_dir=args.out_dir,
        prediction_length=args.prediction_length,
    )

    print("Generating covariate (categorical) fixture …")
    dump_categorical_covariate_fixture(
        "covariate",
        out_dir=args.out_dir,
        prediction_length=args.prediction_length,
    )

    print("Generating two_group fixture …")
    dump_two_group_fixture(
        "two_group",
        out_dir=args.out_dir,
        prediction_length=args.prediction_length,
    )

    print("Generating allmasked_group fixture …")
    dump_allmasked_group_fixture(
        "allmasked_group",
        out_dir=args.out_dir,
        prediction_length=args.prediction_length,
    )

    print(f"wrote fixtures to {args.out_dir}")


# ---------------------------------------------------------------------------
# Categorical covariate fixture
# ---------------------------------------------------------------------------

def dump_categorical_covariate_fixture(
    name: str,
    out_dir: str,
    prediction_length: int = 48,
    history_length: int = 256,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Generate a categorical covariate fixture via the dict-based predict() API.

    Item layout (B=2 rows per group):
      row 0 — target            (CHRONOS_ROLE_TARGET)
      row 1 — weekday           (CHRONOS_ROLE_FUTURE_COVARIATE, categorical → target-encoded)

    The weekday column cycles through ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"].
    Pandas infers categories from past values and sorts them alphabetically:
      ["Fri","Mon","Sat","Sun","Thu","Tue","Wed"]
    Target-encoding (n_targets==1) maps each (item, category) pair to a smoothed
    mean of the target series conditioned on that category.

    The fixture saves:
      All standard stage keys (patch_feature_context, input_embed_*, block_*, etc.)
      target_series       [history_length]          past target values
      cat_past_encoded    [history_length]  float32  Python target-encoded past column
      cat_future_encoded  [prediction_length] float32 Python target-encoded future column

    The C++ test reads cat_past_encoded + cat_future_encoded and feeds them as a
    FUTURE_COVARIATE numeric row to the engine (same path as temperature in
    covariate_numeric).  Because the categorical unit test (test_categorical.py)
    proves C++ bit-parity with Python, either encoding can be used; the fixture
    uses Python-encoded values so the test does not depend on the cat CLI.

    Uses pipe.predict() with a list-of-dicts (avoids timestamp machinery).
    """
    import numpy as np
    import torch
    from chronos import Chronos2Pipeline
    from chronos.chronos2.preprocess import from_list_of_dicts

    rng = np.random.default_rng(seed)

    # Deterministic target: sin wave
    t_ctx = np.arange(history_length)
    target_series = np.sin(t_ctx / 6.0).astype(np.float32)

    # Weekday categorical column: deterministic cycle
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    weekday_past   = np.array([days[i % 7] for i in range(history_length)],   dtype=object)
    weekday_future = np.array([days[(history_length + i) % 7] for i in range(prediction_length)],
                              dtype=object)

    # Dict-based API for pipe.predict()
    inputs = [
        {
            "target": target_series,
            "past_covariates": {
                "weekday": weekday_past,    # non-numeric → categorical dtype
            },
            "future_covariates": {
                "weekday": weekday_future,  # known-future categorical
            },
        }
    ]

    # --- Preprocess separately to extract encoded categorical arrays ---
    # from_list_of_dicts runs the same preprocessing as pipe.predict() internally.
    # prepared[0].context has shape (n_targets + n_covariates, history_length) = (2, history_length).
    # Row 0 = target; row 1 = target-encoded categorical past.
    # prepared[0].future_covariates has shape (2, prediction_length).
    # Row 1 = target-encoded categorical future.
    prepared = from_list_of_dicts(inputs, prediction_length=prediction_length)
    cat_past_encoded   = prepared[0]["context"][1].numpy().astype(np.float32)        # (256,)
    cat_future_encoded = prepared[0]["future_covariates"][1].numpy().astype(np.float32)  # (48,)

    # --- Hook-based stage capture via pipe.predict() ---
    torch.manual_seed(0)
    np.random.seed(0)

    pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2")
    model = pipe.model
    model.eval()

    captured: dict[str, np.ndarray] = {}
    handles = []

    def hook(key: str):
        def _fn(_module, _inp, out):
            captured[key] = _to_np(out)
        return _fn

    _input_embed_calls: list[np.ndarray] = []
    _input_patch_inputs: list[np.ndarray] = []

    def _input_embed_hook(_module, _inp, out):
        _input_embed_calls.append(_to_np(out))
        _input_patch_inputs.append(_to_np(_inp[0]))

    handles.append(model.input_patch_embedding.register_forward_hook(_input_embed_hook))
    handles.append(model.output_patch_embedding.register_forward_hook(hook("output_embed")))
    handles.append(model.encoder.final_layer_norm.register_forward_hook(hook("final_norm")))

    for i, blk in enumerate(model.encoder.block):
        handles.append(blk.layer[0].register_forward_hook(hook(f"block_{i:02d}_time")))
        handles.append(blk.layer[1].register_forward_hook(hook(f"block_{i:02d}_group")))
        handles.append(blk.layer[2].register_forward_hook(hook(f"block_{i:02d}_ffn")))

    try:
        with torch.no_grad():
            preds = pipe.predict(inputs, prediction_length=prediction_length)
    finally:
        for h in handles:
            h.remove()

    # Both input_patch_embedding calls: context (B=2, ncp, 48) and future (B=2, nop, 48)
    captured["patch_feature_context"] = _input_patch_inputs[0]
    captured["patch_feature_future"]  = _input_patch_inputs[-1]
    captured["input_embed_context"]   = _input_embed_calls[0]
    captured["input_embed_future"]    = _input_embed_calls[-1]

    # pipe.predict returns [tensor(n_targets=1, n_quantiles, H)] for our single item.
    captured["prediction"] = np.concatenate([_to_np(p) for p in preds], axis=0)

    # Extra arrays for C++ test reconstruction
    captured["target_series"]      = target_series
    captured["cat_past_encoded"]   = cat_past_encoded
    captured["cat_future_encoded"] = cat_future_encoded

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    np.savez(Path(out_dir) / f"{name}.npz", **captured)
    return captured


def dump_two_group_fixture(
    name: str,
    out_dir: str,
    prediction_length: int = 48,
    history_length: int = 256,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Generate a 2-group fixture (B=4, group_ids=[0,0,1,1]) via the dict API.

    Construction
    ------------
    Two items, each with 1 target + 1 past-covariate, routed through
    Chronos2Pipeline.predict() as a list of dicts.  This is the canonical way
    to get a true 2-group batch from the reference implementation:

        item 0 → group 0:  B=0 (target_0, with NaN), B=1 (cov_0)
        item 1 → group 1:  B=2 (target_1),           B=3 (cov_1)

    Row order within each item follows _from_list_of_dicts:
        [target] + [past_covariates (sorted alphabetically, past-only first)]
    With a single past_covariate key "cov":  [target, cov].

    NaN is introduced in target_0[:10] so the observation-gating (attn_mask_1d)
    fires for at least one series, and the group-mask out-of-group SENTINEL
    branch is exercised because group 0 and group 1 entries appear together.

    Group-mask sentinel coverage (B=4, group_ids=[0,0,1,1]):
        out-of-group pairs: {(q,kv): group[q] != group[kv]} = 8 pairs × L positions
        → host_group_mask has 8*L SENTINEL entries (non-zero).

    Saved arrays
    ------------
    All standard stage keys (patch_feature_context, input_embed_*, block_*, etc.)
    plus per-series arrays for C++ reconstruction:
        target0_series   [history_length]   B=0 — with NaN
        cov0_series      [history_length]   B=1 — past-only covariate
        target1_series   [history_length]   B=2
        cov1_series      [history_length]   B=3 — past-only covariate
        prediction shape [2, 21, 48]        — TARGET rows only (2 targets)
    """
    from chronos import Chronos2Pipeline

    rng = np.random.default_rng(seed)
    t   = np.arange(history_length)

    # Item 0: sin-wave target with NaN prefix, random covariate
    target_0 = np.sin(t / 6.0).astype(np.float32)
    target_0[:10] = np.nan   # first patch unobserved → fires observation-gating
    cov_0    = (0.5 + 0.1 * rng.standard_normal(history_length)).astype(np.float32)

    # Item 1: cos-wave target, independent covariate
    target_1 = np.cos(t / 6.0).astype(np.float32)
    cov_1    = (0.3 + 0.1 * rng.standard_normal(history_length)).astype(np.float32)

    # Dict-based API — 2 items → 2 groups; each item has 1 target + 1 past_covariate.
    # _from_list_of_dicts assigns row order per item as [target, cov] (cov is sorted,
    # here only key "cov" so trivially ["cov"]).
    inputs = [
        {
            "target": target_0,
            "past_covariates": {"cov": cov_0},
        },
        {
            "target": target_1,
            "past_covariates": {"cov": cov_1},
        },
    ]

    torch.manual_seed(0)
    np.random.seed(0)

    pipe  = Chronos2Pipeline.from_pretrained("amazon/chronos-2")
    model = pipe.model
    model.eval()

    captured: dict[str, np.ndarray] = {}
    handles = []

    def hook(key: str):
        def _fn(_module, _inp, out):
            captured[key] = _to_np(out)
        return _fn

    _input_embed_calls: list[np.ndarray]  = []
    _input_patch_inputs: list[np.ndarray] = []

    def _input_embed_hook(_module, _inp, out):
        _input_embed_calls.append(_to_np(out))
        _input_patch_inputs.append(_to_np(_inp[0]))

    handles.append(model.input_patch_embedding.register_forward_hook(_input_embed_hook))
    handles.append(model.output_patch_embedding.register_forward_hook(hook("output_embed")))
    handles.append(model.encoder.final_layer_norm.register_forward_hook(hook("final_norm")))

    for i, blk in enumerate(model.encoder.block):
        handles.append(blk.layer[0].register_forward_hook(hook(f"block_{i:02d}_time")))
        handles.append(blk.layer[1].register_forward_hook(hook(f"block_{i:02d}_group")))
        handles.append(blk.layer[2].register_forward_hook(hook(f"block_{i:02d}_ffn")))

    try:
        with torch.no_grad():
            preds = pipe.predict(inputs, prediction_length=prediction_length)
    finally:
        for h in handles:
            h.remove()

    # patch_feature_* calls: context (B=4, ncp, 48) and future (B=4, nop, 48)
    captured["patch_feature_context"] = _input_patch_inputs[0]
    captured["patch_feature_future"]  = _input_patch_inputs[-1]
    captured["input_embed_context"]   = _input_embed_calls[0]
    captured["input_embed_future"]    = _input_embed_calls[-1]

    # pipe.predict returns [tensor(1,21,H), tensor(1,21,H)] — one per item/target.
    # Concatenate → (2, 21, H).
    captured["prediction"] = np.concatenate([_to_np(p) for p in preds], axis=0)

    # Per-series arrays for C++ --series reconstruction
    captured["target0_series"] = target_0   # includes NaN
    captured["cov0_series"]    = cov_0
    captured["target1_series"] = target_1
    captured["cov1_series"]    = cov_1

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    np.savez(Path(out_dir) / f"{name}.npz", **captured)
    return captured


if __name__ == "__main__":
    main()
