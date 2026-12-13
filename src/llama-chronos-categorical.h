#pragma once
// Chronos-2 categorical covariate encoder — host-side, standalone, NOT graph-wired.
//
// The graph consumes pre-encoded float32 rows; categorical→float encoding is a
// preprocessing step performed by the server/CLI before the graph is invoked.
//
// Bit-exact with chronos-forecasting/src/chronos/chronos2/preprocess.py:
//   _encode_categorical() (ordinal path) and _target_encode() (target path).
//
// The caller is responsible for:
//   - Inferring categories from PAST values only (pandas category-sort order)
//   - Computing integer codes (0..n_real-1 for real cats; n_real = NaN slot)
//   - Remapping future values onto past categories and determining the sentinel
//     (n_categories = n_real+1 for unseen-future)
// These library functions implement only the encoding arithmetic given pre-computed
// codes, so the pandas category-ordering requirement is satisfied on the caller side.
//
// chronos_cat_derive_codes (declared below) bridges the gap: given raw string
// covariate values it derives the integer codes that match pandas astype("category")
// + .cat.codes + categories.get_indexer(future), so callers no longer need Python/pandas
// to pre-compute the codes.

#include <stddef.h>

// ---------------------------------------------------------------------------
// chronos_cat_derive_codes
//
// Derive pandas-compatible integer category codes from raw string covariate values.
//
// Reproduces pandas astype("category") + .cat.codes + categories.get_indexer(future)
// bit-for-bit:
//   - categories = sorted distinct non-null PAST strings under UNSIGNED-BYTE / code-point
//     order (ByteLess: std::memcmp, NOT std::locale — pandas sort is locale-independent)
//   - past code  = index in sorted categories; NULL past entry → n_real  (NaN slot)
//   - future code: found in past categories → its index;
//                  NULL (missing)         → n_real        (NaN slot)
//                  present-but-unseen     → n_real + 1    (sentinel)
//
// past_values    array of C strings (or NULL for missing); length n_past
// n_past         number of past rows
// future_values  array of C strings (or NULL for missing); length n_future.
//                May be NULL when n_future == 0.
// n_future       number of future rows (0 = no future)
// out_past_codes   output integer buffer of length n_past
// out_future_codes output integer buffer of length n_future; NULL ok when n_future == 0
//
// Returns n_real (#distinct real categories).
// Edge cases: "" is a real category (only NULL is missing); all-NULL past → n_real=0,
// nan_slot=0, sentinel=1; the loops are still valid.
//
// ---------------------------------------------------------------------------
int chronos_cat_derive_codes(
    const char * const * past_values,   int n_past,
    const char * const * future_values, int n_future,
    int * out_past_codes,
    int * out_future_codes
);

// ---------------------------------------------------------------------------
// chronos_cat_encode_ordinal
//
// Ordinal-encode a pre-coded categorical column (reference: _encode_categorical
// with target_encode=False in preprocess.py).
//
// past_cat_codes   integer codes for each past row; values in [0, n_real]
//                  where n_real is the NaN slot (last real slot).
// n_past           number of past rows
// future_cat_codes integer codes for future rows; values in [0, n_real+1]
//                  where n_real+1 == "unseen-future" sentinel → NaN in output.
//                  May be NULL when n_future == 0.
// n_future         number of future rows (0 = no future)
// n_real           number of distinct past categories (excl. NaN slot); NaN slot = n_real.
// out_past         output float32 buffer of length n_past
// out_future       output float32 buffer of length n_future; NaN at sentinel positions.
//                  May be NULL when n_future == 0.
// ---------------------------------------------------------------------------
void chronos_cat_encode_ordinal(
    const int * past_cat_codes,
    int         n_past,
    const int * future_cat_codes,
    int         n_future,
    int         n_real,
    float *     out_past,
    float *     out_future
);

// ---------------------------------------------------------------------------
// chronos_cat_encode_target
//
// Target-encode a pre-coded categorical column (reference: _target_encode in
// preprocess.py, called from _encode_categorical with target_encode=True).
//
// Algorithm (fp64 accumulation, fp32 output — matches Python bit-for-bit):
//   item_mean[i]  = mean of finite past target values for item i
//   lookup[i,c]   = (smooth * item_mean[i] + sum_{finite (i,c)}) /
//                   (smooth + count_{finite (i,c)})
//   encoded[row]  = (float32) lookup[id[row], cat_code[row]]
//
// Slot layout (n_slots = n_categories + 1 = n_real + 2):
//   [0 .. n_real-1]  real categories
//   [n_real]         NaN slot (missing past/future → maps to its own mean)
//   [n_real+1]       unseen-future sentinel slot (always empty → lookup = item_mean)
//
// past_id_codes    item index for each past row, in [0, n_items)
// past_cat_codes   category code, in [0, n_categories)  (n_categories = n_real + 1)
// past_target      target value per past row; NaN/Inf excluded from accumulation
// n_past           number of past rows
// n_items          number of distinct items
// n_categories     = n_real + 1  (real cats + NaN slot; does NOT include sentinel)
// smooth           smoothing parameter (Chronos-2 hardcodes 1.0); fp64 to match Python reference.
// future_id_codes  item index for each future row.  NULL when n_future == 0.
// n_future         number of future rows (0 = no future)
// future_cat_codes category code for future rows, in [0, n_categories]
//                  (n_categories = sentinel → lookup returns item_mean).  NULL when n_future == 0.
// out_past         output float32 buffer of length n_past
// out_future       output float32 buffer of length n_future.  NULL when n_future == 0.
// ---------------------------------------------------------------------------
void chronos_cat_encode_target(
    const int   * past_id_codes,
    const int   * past_cat_codes,
    const float * past_target,
    int           n_past,
    int           n_items,
    int           n_categories,
    double        smooth,
    const int   * future_id_codes,
    int           n_future,
    const int   * future_cat_codes,
    float *       out_past,
    float *       out_future
);
