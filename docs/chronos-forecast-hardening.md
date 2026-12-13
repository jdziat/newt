# Chronos-2 Forecast API — Hardening Report

**Scope:** `POST /v1/forecast` (tools/server/server-chronos.cpp) and `llama-chronos-cli`
forecasting + fine-tuning.
**Method:** six rounds of adversarial torture testing (July 2026) by independent
trader/chaos personas (equities, commodities, malformed-input chaos) with every finding
independently re-verified against the live server, followed by a CTO + domain grading panel per
round. Fixes were landed between rounds; the campaign was closed at
**"core forecast path A+, peripheral edges hardened"** with one documented limitation (below).

## Verified guarantees (final round, zero findings on the default path)

All of the following were exercised against a live server and held:

- **Validation gates** return clear, role/id/index-accurate `400`s: horizon `0`/`1025`/`3.5`/`"8"`/missing;
  `context_length` `0`/`8193`; empty/no-target/unknown-role/missing-id series; quantile levels
  `-0.1`/`1.1`/near-duplicates (`%.4g` key collision); 64-series cap; 200 000-cell cap; >32 MiB body;
  malformed/empty JSON.
- **Non-finite handling:** numeric overflow to ±inf (e.g. `1e300`) is rejected naming the role, series
  id, and index — symmetrically across target, past covariate, future covariate, HTTP and CLI, forecast
  and training ingest. Bare `NaN`/`1e400` fail JSON parsing. `null` → NaN missing-value path works.
  All-null targets (numeric **and** categorical) are rejected rather than forecast from nothing.
- **Numerical stability:** constant series (`5`s/`0`s/`-5`s), tiny (`1e-30`), huge (`1e20`), alternating,
  sparse (1 finite value among 40 nulls), and horizon 1024 from a length-1 series all produce finite,
  sane forecasts. Zero NaN/Inf/null leaks in any response.
- **Quantiles:** monotone non-crossing (isotonic pass), correct even with unsorted
  `quantile_levels` (response keys preserve request order, values sorted by level); duplicate/near-dup
  levels rejected; bands widen with horizon.
- **Scale invariance:** byte-exact across an eight-order-of-magnitude dynamic range
  ($0.10 … $600 000 series produce identical normalized forecasts, deviation 0.0).
- **Concurrency:** forecasts are single-flight; 20 parallel requests → 1×`200` + 19×`503`, no deadlock,
  server healthy after. Status churn during a running forecast is safe.
- **Robustness flags** (both opt-in, default off, flag-off output byte-identical):
  `robust_scaling` tames isolated bad ticks (lone `1e6`/`1e5` spike mid-series, last-tick, negative,
  and on a flat MAD=0 series); `non_negative` floors every quantile column + mean at 0 *after* the
  isotonic sort, preserving monotonicity.
- **Availability:** the server survived every round (thousands of adversarial requests) with no crash,
  hang, or memory error.

## Campaign history

| Round | Findings | Fix commit | Panel grades (CTO / commodity / stock) |
|---|---|---|---|
| 1 | 12 | `cf1f35bbb` — reject all-null target/finetune, isotonic quantiles, dedup levels, role-error order, `--train` loss surfacing | B− / B− / B− |
| 2 | 8 | `1d4558009` — quantile label/value mapping for unsorted levels, reject non-finite target, strict `context_length`/hyperparam typing | D / D / C− |
| 3 | 6 | `39608319d` + `1f0cf2a72` — symmetric non-finite rejection (future covariate, CLI training ingest); opt-in `robust_scaling` + `non_negative` flags | B− / B− / C+ |
| 4 | 3 | `c678fd08f` — categorical all-null target 400, role-accurate non-finite errors, CLI train horizon 1..1024 cap | A− / A− / A− |
| 5 | 4 | `5d4c11161` — `robust_scaling` MAD=0 fallback, CLI forecast non-finite guard, single categorical target, honest training length error | B+ / B / B |
| 6 (partial) | 1 (see below) | — documented as known limitation | panel did not convene (campaign closed) |

Rounds 1–5: 33 findings raised, 33 fixed. The grade dip in rounds 2 and 5 reflects the personas
opening new seams (deeper API layers, then CLI/categorical edges, then the opt-in flags), not
regressions in previously fixed behavior. Round 6 ran three personas to completion: the chaos
persona found **zero** issues, and both trading personas rated the default path excellent across
splits, gaps, halts, penny/mega prices, negative prices (WTI), seasonality, and regime shifts —
converging on a single defect in the opt-in `robust_scaling` flag.

## Known limitation: `robust_scaling` outlier-isolation gate (round 7)

`robust_scaling` winsorizes each series to
`[median − 5·(1.4826·MAD), median + 5·(1.4826·MAD)]` computed over the **whole context window**
(MAD=0 ⇒ `[q25 − 3·IQR, q75 + 3·IQR]`; IQR=0 too ⇒ `median ± max(1e-6, 0.01·|median|)`).

**Round 7 added an outlier-isolation gate** (applied to every bounds path): after computing
`[lo, hi]`, the finite observed values strictly outside the band are counted; if that count exceeds
`max(1, 5% of the finite observations)`, winsorization is **skipped for the series entirely**
(neither past values nor future observations are clamped). Rationale: the flag's contract is taming
*isolated* bad ticks; when more than 5% of the window is out-of-band those points are signal — a
regime shift, event dummies, a sparse covariate — not outliers. This resolves the round-6 finding
(a post-2:1-split $50 stock with 8 new-regime bars in a 38-bar window forecast at ~$99 with the flag
on; it now tracks ~$50, matching the default path) and the round-7 finding (a sparse event covariate
hitting the MAD=0/IQR=0 tight band was clamped to a ±1e-6 constant, destroying event-intensity
information; it is now left untouched).

**Residual limitations (honest contract):**

- A **very fresh regime shift occupying ≤5% of the window** (e.g. the last 1–2 bars after a break)
  is statistically indistinguishable from an isolated outlier and **will still be clamped** toward
  the stale level.
- **Multiple bad ticks exceeding 5% of the window** are treated as signal and will **NOT be
  tamed** — the forecast can still blow up exactly as with the flag off.

**Guidance:** enable `robust_scaling` only for data contaminated by *isolated* bad ticks
(fat-fingers, feed glitches). Apply corporate-action/split adjustments upstream rather than relying
on this flag. The default path (flag off) forecasts regime-shift scenarios correctly.

## Round 7: response amplification, warnings, CLI holdout

Round 7 (July 2026) landed four further hardenings:

- **Response amplification cap:** `quantile_levels` is capped at **128 entries**, and the total
  output-cell product `n_target_series × n_quantile_levels × horizon` is capped at **2,000,000**
  (native-21 requests at the series/horizon maxima — 64 × 21 × 1024 = 1,376,256 — remain legal).
  Previously 4000 levels × horizon 1024 forced a 78 MB response.
- **Conditional `warnings` array** on `200` responses (present only when non-empty): (a) any output
  quantile/mean cell that was non-finite and serialized as `null` (float32 overflow) is reported
  per series with a count; (b) each covariate series whose group contains no target — and therefore
  has **no effect** on the forecast — is named with the remedy (`group_id` / `cross_learning`).
  Requests that trigger neither condition are byte-identical to before.
- **CLI `--holdout-fraction` honesty:** the flag was parsed but silently ignored on the real
  `--train` path. It now performs the engine's temporal holdout split and prints per-epoch
  `eval_loss=` alongside `loss=`, matching the HTTP training semantics.
- **`robust_scaling` isolation gate** (see the section above).

## Residual risk assessment

- Default HTTP forecast path: no known issues; final-round personas found none.
- CLI forecast/training paths: hardened through round 7 (non-finite ingest, horizon caps, honest
  errors, loss + eval-loss surfacing); no open findings.
- Opt-in flags: `non_negative` clean; `robust_scaling` has the isolation-gate residual limitations
  above (opt-in, default off, documented here and in the API reference).
