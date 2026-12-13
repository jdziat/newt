/**
 * Quantile key helpers — match C server's %.4g formatting.
 *
 * The server stores quantile predictions in a Record keyed by
 * sprintf("%.4g", level): 4 significant digits, trailing zeros stripped.
 * e.g. 0.1 → "0.1", 0.25 → "0.25", 0.01 → "0.01", 0.99 → "0.99".
 *
 * The `quantile_levels` array in the response may carry slightly imprecise
 * float values (e.g. 0.009999999776... instead of 0.01) when the server
 * stores levels as float32. Using toPrecision(4) + parseFloat + toString
 * replicates %.4g and handles that imprecision.
 */

/**
 * Convert a quantile level number to the exact key string used by the server.
 * Equivalent to C's printf("%.4g", level): 4 significant digits, no trailing zeros.
 *
 * @example
 *   quantileKey(0.1)   → "0.1"
 *   quantileKey(0.25)  → "0.25"
 *   quantileKey(0.009999999776) → "0.01"  // float32 imprecision handled
 */
export function quantileKey(level: number): string {
	return parseFloat(level.toPrecision(4)).toString();
}

/**
 * Return the keys of a quantiles record sorted numerically (ascending).
 * Use this — not quantile_levels — as the source of truth for column lists,
 * since the keys ARE the server's canonical representation.
 *
 * @example
 *   sortedQuantileKeys({"0.5": [...], "0.1": [...], "0.9": [...]})
 *   → ["0.1", "0.5", "0.9"]
 */
export function sortedQuantileKeys(quantiles: Record<string, unknown>): string[] {
	return Object.keys(quantiles).sort((a, b) => parseFloat(a) - parseFloat(b));
}

/**
 * Format a quantile key string as a percentage label for display.
 *
 * @example
 *   quantileLabel("0.1")  → "p10"
 *   quantileLabel("0.01") → "p1"
 *   quantileLabel("0.99") → "p99"
 *   quantileLabel("0.5")  → "p50"
 */
export function quantileLabel(key: string): string {
	return `p${Math.round(parseFloat(key) * 100)}`;
}
