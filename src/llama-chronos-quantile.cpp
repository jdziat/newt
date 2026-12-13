// llama-chronos-quantile.cpp
//
// Host-side quantile interpolation for Chronos-2.
// Faithful C++ port of chronos/utils.py::interpolate_quantiles (Apache-2.0).
//
// IMPORTANT: This translation unit is compiled with -ffp-contract=off.
// The interpolation formula `Vlo + w*(Vhi - Vlo)` must NOT be fused into an
// FMA by the compiler.  torch CPU does NOT fuse these ops (they are separate
// add/mul/sub nodes), so contraction would introduce a spurious ULP difference
// that breaks the bit-parity requirement for interior levels.  Keeping this TU
// separate from the main engine file (which may benefit from FMA in other hot
// paths) avoids a blanket -ffp-contract=off on the whole library.

#include "llama-chronos-quantile.h"

#include <algorithm>   // std::upper_bound
#include <cmath>       // std::isnan
#include <cstdlib>     // malloc, free
#include <cstring>     // memcpy
#include <vector>

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

// Padded level vector for Chronos-2 native 21 levels (all in (0,1)):
//   PL = [0.0, L[0], L[1], ..., L[n-1], 1.0]  (size n+2)
//   PV = [V[0], V[0], V[1], ..., V[n-1], V[n-1]]  (endpoints duplicated → flat clamp)
//
// This exactly mirrors the Python:
//   if min(Lq) > 0:  prepend zeros_padding / sorted_values[:, :1]
//   if max(Lq) < 1:  append  ones_padding  / sorted_values[:, -1:]

// Interpolate a single (series, horizon-step) cell.
// PL[np]:  padded level vector (np = n_native + 2 for Chronos-2)
// vals[n]:  native quantile values for this cell
// n:        number of native levels
// pad_lo:   1 if a 0.0 was prepended (always 1 for Chronos-2)
// Qq[nr]:  requested levels
// out[nr]: interpolated output
//
// Uses right-=True searchsorted (std::upper_bound) exactly as Python does.
// w = nan_to_num((q - Llo) / (Lhi - Llo), nan=0.0)
// This function is deliberately split into a separate TU to prevent the
// compiler from contracting `Vlo + w*(Vhi-Vlo)` into an FMA.
static void interp_cell(
    const float * PL,   int np,
    const float * vals, int n,  int pad_lo,
    const float * Qq,   int nr,
    float *       out)
{
    for (int j = 0; j < nr; ++j) {
        const float q = Qq[j];

        // searchsorted(PL, q, right=True): first index where PL[idx] > q
        // std::upper_bound returns iterator to first element > q (== right=True).
        const float * it = std::upper_bound(PL, PL + np, q);
        int up = (int)(it - PL);
        if (up > np - 1) { up = np - 1; }   // clamp: mirror torch.clamp(up, max=np-1)
        const int lo = up - 1;               // lo >= 0 guaranteed: PL[0]=0.0 <= q<=1.0

        // Gather levels
        const float Llo = PL[lo];
        const float Lhi = PL[up];

        // Map padded index → native value (with endpoint duplication):
        // pad_lo: whether index 0 of PL is the duplicated-low sentinel.
        // PV[k] = vals[max(0, min(k - pad_lo, n-1))]
        auto PV = [&](int k) -> float {
            int vi = k - pad_lo;
            if (vi < 0)    { vi = 0; }
            if (vi > n-1)  { vi = n-1; }
            return vals[vi];
        };

        const float Vlo = PV(lo);
        const float Vhi = PV(up);
        const float diff = Lhi - Llo;

        // nan_to_num((q-Llo)/diff, nan=0.0): guards zero-width bin (dup adjacent levels)
        float w;
        if (diff == 0.0f) {
            w = 0.0f;
        } else {
            w = (q - Llo) / diff;
            if (std::isnan(w)) { w = 0.0f; }  // extra safety
        }

        // NOTE: must NOT be fused into FMA — see file header.
        // Split into explicit sub-expressions to prevent contraction even with
        // aggressive -O3 settings (the volatile trick is unnecessary here because
        // -ffp-contract=off is applied at TU level via CMake).
        const float delta = Vhi - Vlo;
        out[j] = Vlo + w * delta;
    }
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

float * chronos_interpolate_quantiles(
    const float * native_levels, int n_native,
    const float * native_vals,   int n_series, int horizon,
    const float * req_levels,    int n_req)
{
    if (!native_levels || n_native < 1 || !native_vals || n_series < 1 || horizon < 1
            || !req_levels || n_req < 1) {
        return nullptr;
    }

    // -----------------------------------------------------------------------
    // BRANCH A — subset fast-path (mirrors Python predict_quantiles BRANCH A):
    // if set(requested) ⊆ set(native), do pure index gather — bit-exact, no float math.
    // "Exactly equals" means a toleranced match (the native levels are stored as f32).
    // -----------------------------------------------------------------------
    // Build index map: req_levels[j] → native index (or -1 if not found)
    constexpr float LEVEL_MATCH_EPS = 5e-7f;  // < half-LSB of float32 at 0.0..1.0
    std::vector<int> idx_map(n_req, -1);
    bool is_subset = true;
    for (int j = 0; j < n_req; ++j) {
        const float q = req_levels[j];
        for (int k = 0; k < n_native; ++k) {
            if (std::fabs(native_levels[k] - q) < LEVEL_MATCH_EPS) {
                idx_map[j] = k;
                break;
            }
        }
        if (idx_map[j] < 0) { is_subset = false; break; }
    }

    const size_t out_sz = (size_t)n_series * n_req * horizon;
    float * out = (float *)malloc(out_sz * sizeof(float));
    if (!out) { return nullptr; }

    if (is_subset) {
        // Pure index gather: out[s, j, h] = native_vals[s, idx_map[j], h]
        for (int s = 0; s < n_series; ++s) {
            for (int j = 0; j < n_req; ++j) {
                const int q_src = idx_map[j];
                const float * src_row = native_vals + ((size_t)s * n_native + q_src) * horizon;
                float       * dst_row = out          + ((size_t)s * n_req    + j)     * horizon;
                memcpy(dst_row, src_row, (size_t)horizon * sizeof(float));
            }
        }
        return out;
    }

    // -----------------------------------------------------------------------
    // BRANCH B — interpolation path.
    // Build the padded level vector PL once (shared across all cells since
    // native_levels are the same for every (s, h)).
    // Chronos-2: native_levels are all in (0,1), so both pads always fire.
    // -----------------------------------------------------------------------
    const bool pad_lo = (native_levels[0]          > 0.0f);
    const bool pad_hi = (native_levels[n_native-1] < 1.0f);
    const int  np     = n_native + (pad_lo ? 1 : 0) + (pad_hi ? 1 : 0);

    std::vector<float> PL(np);
    {
        int k = 0;
        if (pad_lo) { PL[k++] = 0.0f; }
        for (int i = 0; i < n_native; ++i) { PL[k++] = native_levels[i]; }
        if (pad_hi) { PL[k++] = 1.0f; }
    }

    // Scratch buffer for one cell's native values (passed to interp_cell)
    std::vector<float> cell_vals(n_native);
    // Output buffer for one cell's interpolated values
    std::vector<float> cell_out(n_req);

    // Iterate per (series, horizon-step)
    for (int s = 0; s < n_series; ++s) {
        for (int h = 0; h < horizon; ++h) {
            // Gather native quantile values for this (s, h) cell:
            // native_vals layout: [n_series, n_native, horizon] row-major (s,q,h)
            // element (s,q,h) at index ((s*n_native)+q)*horizon + h
            for (int q = 0; q < n_native; ++q) {
                cell_vals[q] = native_vals[((size_t)s * n_native + q) * horizon + h];
            }

            interp_cell(PL.data(), np, cell_vals.data(), n_native, (int)pad_lo,
                        req_levels, n_req, cell_out.data());

            // Write to out: layout [n_series, n_req, horizon] row-major (s,j,h)
            for (int j = 0; j < n_req; ++j) {
                out[((size_t)s * n_req + j) * horizon + h] = cell_out[j];
            }
        }
    }

    return out;
}
