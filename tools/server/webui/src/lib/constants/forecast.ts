// ── Client-side input caps (mirror server-chronos.cpp limits) ────────────────
/** Maximum forecast horizon */
export const MAX_HORIZON = 1024;
/** Maximum context length */
export const MAX_CONTEXT = 8192;
/** Maximum number of series per request */
export const MAX_SERIES = 64;
/** Maximum total cells (sum of all series value lengths × horizon) */
export const MAX_TOTAL_CELLS = 200000;
/** Maximum number of quantile levels */
export const MAX_QUANTILE_LEVELS = 21;

// ── Native 21-level quantile set ─────────────────────────────────────────────
// When quantile_levels is omitted or empty the server uses these 21 levels.
// Sorted ascending for display purposes.
export const NATIVE_21 = [
	0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75,
	0.8, 0.85, 0.9, 0.95, 0.99
] as const;
