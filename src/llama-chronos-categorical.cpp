// Chronos-2 categorical covariate encoder — host-side, standalone, NOT graph-wired.
//
// Bit-exact with chronos-forecasting/src/chronos/chronos2/preprocess.py:
//   _encode_categorical() (ordinal path) and _target_encode() (target path).
//
// Reference source (verbatim from preprocess.py, annotated):
//
//  def _encode_categorical(past, future, target, id_codes, future_id_codes, n_series, target_encode):
//      n_real      = len(past.dtype.categories)
//      nan_slot    = n_real
//      n_categories = n_real + 1
//      past_codes  = np.where(past.cat.codes.to_numpy() < 0, nan_slot, past.cat.codes)
//      if future is not None:
//          codes = past.dtype.categories.get_indexer(future).astype(np.intp)
//          future_codes = np.where(codes < 0,
//                                  np.where(future.isna(), nan_slot, n_categories), codes)
//      if target_encode:
//          return _target_encode(target=target[0], ...)   # slices first (and only) target row
//      enc_past   = past_codes.astype(np.float32)
//      enc_future = np.where(future_codes == n_categories, np.nan, future_codes).astype(np.float32)
//      return enc_past, enc_future
//
//  def _target_encode(id_codes, cat_codes, target, n_items, n_categories,
//                     future_id_codes, future_cat_codes, smooth=1.0):
//      mask           = np.isfinite(target)
//      target_masked  = np.where(mask, target, 0.0)
//      item_sums      = np.bincount(id_codes, weights=target_masked * mask, minlength=n_items)
//      item_counts    = np.bincount(id_codes, weights=mask.astype(float), minlength=n_items)
//      item_means     = np.divide(item_sums, item_counts, out=np.zeros(n_items),
//                                 where=item_counts > 0)
//      n_slots        = n_categories + 1
//      combined_codes = id_codes * n_slots + cat_codes
//      sums           = np.bincount(combined_codes, weights=target_masked * mask,
//                                   minlength=n_items * n_slots)
//      counts         = np.bincount(combined_codes, weights=mask.astype(float),
//                                   minlength=n_items * n_slots)
//      lookup = (smooth * np.repeat(item_means, n_slots) + sums) / (smooth + counts)
//      encoded_past   = lookup[combined_codes].astype(np.float32)
//      if future_id_codes is not None and future_cat_codes is not None:
//          encoded_future = lookup[future_id_codes * n_slots + future_cat_codes].astype(np.float32)
//      return encoded_past, encoded_future
//
// Key precision note: all accumulations use float64; output is cast to float32.
// The np.bincount scan order is sequential (index 0..n-1), matching our C++ loops.

#include "llama-chronos-categorical.h"

#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// chronos_cat_derive_codes
// ---------------------------------------------------------------------------

// Explicit unsigned-byte comparator.  std::string::operator< on libstdc++ already
// uses char_traits<char>::compare = __builtin_memcmp (unsigned-byte), but we pin
// it explicitly to guard against exotic stdlib/platform variants and to make the
// intent clear.  This matches numpy/pandas str sort order exactly (Unicode code-point
// order over UTF-8 bytes, locale-independent).
struct ByteLess {
    bool operator()(const std::string & a, const std::string & b) const {
        size_t na = a.size(), nb = b.size();
        size_t n  = na < nb ? na : nb;
        int    c  = std::memcmp(a.data(), b.data(), n);
        return c < 0 || (c == 0 && na < nb);
    }
};

int chronos_cat_derive_codes(
    const char * const * past_values,   int n_past,
    const char * const * future_values, int n_future,
    int * out_past_codes,
    int * out_future_codes)
{
    // 1. Collect distinct non-NULL past strings in sorted order (ByteLess).
    //    std::map preserves insertion order per key, but we use a sorted std::map
    //    so iteration order == pandas category order.
    std::map<std::string, int, ByteLess> cat_to_code;
    // First pass: collect distinct values (no code assigned yet).
    // We build a set implicitly via the map; assign codes in a second pass.
    for (int i = 0; i < n_past; i++) {
        if (past_values[i] != nullptr) {
            cat_to_code[std::string(past_values[i])] = 0; // placeholder
        }
    }
    // Assign codes in sorted-map iteration order (== pandas category order).
    int code = 0;
    for (auto & kv : cat_to_code) {
        kv.second = code++;
    }
    const int n_real = code;   // number of distinct real categories
    const int nan_slot  = n_real;
    const int sentinel  = n_real + 1;

    // 2. Derive past codes.
    for (int i = 0; i < n_past; i++) {
        if (past_values[i] == nullptr) {
            out_past_codes[i] = nan_slot;
        } else {
            out_past_codes[i] = cat_to_code[std::string(past_values[i])];
        }
    }

    // 3. Derive future codes.
    if (out_future_codes && future_values && n_future > 0) {
        for (int i = 0; i < n_future; i++) {
            if (future_values[i] == nullptr) {
                out_future_codes[i] = nan_slot;        // missing → NaN slot
            } else {
                auto it = cat_to_code.find(std::string(future_values[i]));
                if (it != cat_to_code.end()) {
                    out_future_codes[i] = it->second;  // known category
                } else {
                    out_future_codes[i] = sentinel;    // present but unseen
                }
            }
        }
    }

    return n_real;
}

// ---------------------------------------------------------------------------
// chronos_cat_encode_ordinal
// ---------------------------------------------------------------------------

void chronos_cat_encode_ordinal(
    const int * past_cat_codes,
    int         n_past,
    const int * future_cat_codes,
    int         n_future,
    int         n_real,
    float *     out_past,
    float *     out_future)
{
    // Past codes are in [0..n_real] (n_real = NaN slot); all valid → straight cast.
    for (int i = 0; i < n_past; i++) {
        out_past[i] = (float)past_cat_codes[i];
    }

    // Future: sentinel = n_categories = n_real + 1 → emit NaN.
    // All other codes cast normally.
    const int sentinel = n_real + 1;   // == n_categories
    if (future_cat_codes && out_future) {
        for (int i = 0; i < n_future; i++) {
            out_future[i] = (future_cat_codes[i] == sentinel)
                            ? std::numeric_limits<float>::quiet_NaN()
                            : (float)future_cat_codes[i];
        }
    }
}

// ---------------------------------------------------------------------------
// chronos_cat_encode_target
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
    float *       out_future)
{
    // Slot layout per item:
    //   [0 .. n_categories-1]  real cats + NaN slot  (n_categories = n_real + 1)
    //   [n_categories]         unseen-future sentinel (always sum=0, count=0 → item_mean)
    // Total slots per item: n_slots = n_categories + 1 = n_real + 2
    const int    n_slots   = n_categories + 1;
    const double s         = smooth;
    const int    table_sz  = n_items * n_slots;

    // ------------------------------------------------------------------
    // 1. Per-item sums and counts (for item_mean)
    //    Matches: np.bincount(id_codes, weights=target_masked * mask) and
    //             np.bincount(id_codes, weights=mask.astype(float))
    // ------------------------------------------------------------------
    std::vector<double> item_sum(n_items, 0.0);
    std::vector<double> item_cnt(n_items, 0.0);
    for (int i = 0; i < n_past; i++) {
        double t = (double)past_target[i];
        if (std::isfinite(t)) {
            item_sum[past_id_codes[i]] += t;
            item_cnt[past_id_codes[i]] += 1.0;
        }
    }

    std::vector<double> item_mean(n_items, 0.0);
    for (int i = 0; i < n_items; i++) {
        // np.divide(..., out=np.zeros(n_items), where=item_counts > 0)
        if (item_cnt[i] > 0.0) {
            item_mean[i] = item_sum[i] / item_cnt[i];
        }
    }

    // ------------------------------------------------------------------
    // 2. Per-(item, category) sums and counts in n_items × n_slots table
    //    combined_code = id * n_slots + cat_code
    //    Matches: np.bincount(combined_codes, weights=target_masked * mask)
    // ------------------------------------------------------------------
    std::vector<double> pair_sum(table_sz, 0.0);
    std::vector<double> pair_cnt(table_sz, 0.0);
    for (int i = 0; i < n_past; i++) {
        double t = (double)past_target[i];
        if (std::isfinite(t)) {
            int idx = past_id_codes[i] * n_slots + past_cat_codes[i];
            pair_sum[idx] += t;
            pair_cnt[idx] += 1.0;
        }
    }

    // ------------------------------------------------------------------
    // 3. lookup table: (smooth * item_mean + pair_sum) / (smooth + pair_cnt)
    //    Matches: lookup = (smooth * np.repeat(item_means, n_slots) + sums) / (smooth + counts)
    //    The unseen-future sentinel slot (index n_categories per item) always has
    //    sum=0, count=0, so lookup[i * n_slots + n_categories] = s * item_mean[i] / s = item_mean[i].
    // ------------------------------------------------------------------
    std::vector<double> lookup(table_sz);
    for (int item = 0; item < n_items; item++) {
        double im = item_mean[item];
        for (int c = 0; c < n_slots; c++) {
            int idx   = item * n_slots + c;
            lookup[idx] = (s * im + pair_sum[idx]) / (s + pair_cnt[idx]);
        }
    }

    // ------------------------------------------------------------------
    // 4. Encode past rows
    //    Matches: encoded_past = lookup[combined_codes].astype(np.float32)
    // ------------------------------------------------------------------
    for (int i = 0; i < n_past; i++) {
        int idx    = past_id_codes[i] * n_slots + past_cat_codes[i];
        out_past[i] = (float)lookup[idx];
    }

    // ------------------------------------------------------------------
    // 5. Encode future rows (if provided)
    //    Matches: encoded_future = lookup[future_id_codes * n_slots + future_cat_codes].astype(np.float32)
    //    Unseen-future sentinel code == n_categories maps to slot n_categories per item,
    //    which has lookup = item_mean (no explicit NaN in target-encode future).
    // ------------------------------------------------------------------
    if (future_id_codes && future_cat_codes && out_future) {
        for (int i = 0; i < n_future; i++) {
            int idx      = future_id_codes[i] * n_slots + future_cat_codes[i];
            out_future[i] = (float)lookup[idx];
        }
    }
}
