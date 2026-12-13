// llama-chronos-quantile.h  —  internal header (not installed)
//
// Host-side quantile interpolation for Chronos-2, faithful port of
// chronos/utils.py::interpolate_quantiles (Apache-2.0).
//
// The implementation TU (llama-chronos-quantile.cpp) is compiled with
// -ffp-contract=off to prevent FMA fusion of `Vlo + w*(Vhi-Vlo)`, which
// would introduce a spurious ULP difference vs. torch CPU (bit-parity req.).

#pragma once

// Interpolate native Chronos-2 quantile values to an arbitrary requested
// level set.  Faithful port of chronos/utils.py::interpolate_quantiles.
//
// BRANCH A — subset fast-path (mirrors Python BRANCH A):
//   If every level in req_levels[0..n_req-1] exactly matches a native level
//   (within 5e-7), performs a pure index gather — zero float arithmetic, bit-
//   exact with the Python native-level index-gather path.
//
// BRANCH B — interpolation:
//   Padded level vector PL = [0, L[0]..L[n-1], 1] (both endpoints always added
//   for Chronos-2 since all native levels are in (0,1)).  Padded value vector
//   PV duplicates the outermost native values → flat-clamp extrapolation.
//   searchsorted right=True (std::upper_bound); weight = nan_to_num(dq/dL, 0.0f);
//   output = Vlo + w*(Vhi - Vlo).
//
// Parameters:
//   native_levels[n_native]                        ascending, all in (0,1)
//   native_vals  [n_series * n_native * horizon]   row-major (s, q, h)
//   req_levels   [n_req]                           requested levels in [0,1]
//
// Returns:
//   malloc'd float[n_series * n_req * horizon] row-major (s, j, h), or NULL on OOM.
//   Caller must free().
float * chronos_interpolate_quantiles(
    const float * native_levels, int n_native,
    const float * native_vals,   int n_series, int horizon,
    const float * req_levels,    int n_req);
