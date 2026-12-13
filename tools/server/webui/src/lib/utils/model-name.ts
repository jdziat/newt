/**
 * SHORTENING A MODEL NAME WITHOUT DESTROYING IT.
 *
 * `Gemma-4-E4B-Instruct-Community-Experimental-Q8_K_P` in a composer pill used
 * to tail-truncate to `Gemma-4-E4B-Instruct-Community...`, which is the least
 * informative substring available: every model on this host shares that prefix
 * and differs in the quant suffix the truncation threw away.
 *
 * Eliding the middle keeps both ends, so the family and the quant both survive.
 */
const ELLIPSIS = '…';

export function midTruncateModel(name: string, limit = 34): string {
	if (!name || name.length <= limit) return name;

	// The tail is the part that distinguishes two builds of one model, so it
	// gets the larger share of the budget it needs: a quant suffix like
	// "-UD-Q4_K_XL" or "-Q8_K_P" runs to about twelve characters.
	const tail = Math.min(14, Math.max(8, Math.floor(limit * 0.4)));
	const head = limit - tail - 1;
	if (head < 4) return name.slice(0, limit - 1) + ELLIPSIS;

	return `${name.slice(0, head)}${ELLIPSIS}${name.slice(-tail)}`;
}
