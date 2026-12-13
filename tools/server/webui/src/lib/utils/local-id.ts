/**
 * A unique id for client-side records, on every origin this UI is served from.
 *
 * `crypto.randomUUID` exists only in a SECURE CONTEXT: HTTPS, or localhost.
 * Every fleet host serves this UI over plain HTTP on a LAN address, so on the
 * machine an operator actually uses it is `undefined` and calling it throws
 * `TypeError: crypto.randomUUID is not a function`. Reported 2026-09-15 from
 * a keystroke in the chat box: the draft's `begin()` threw on every keydown,
 * so chat drafts were dead on the deployed UI while passing every test in a
 * localhost browser.
 *
 * These ids key local records (drafts, presets, saved prompts, history rows).
 * They are not security tokens and nothing authenticates with them, so the
 * fallback is time plus a per-page sequence plus randomness, which cannot
 * collide within a page and is astronomically unlikely to collide across two.
 * When the real thing is available it is used.
 */
let sequence = 0;

export function localId(prefix = 'id'): string {
	const c = globalThis.crypto;
	if (typeof c?.randomUUID === 'function') return c.randomUUID();
	const rand =
		typeof c?.getRandomValues === 'function'
			? Array.from(c.getRandomValues(new Uint8Array(8)), (b) => b.toString(16).padStart(2, '0')).join('')
			: Math.random().toString(36).slice(2) + Math.random().toString(36).slice(2);
	return `${prefix}-${Date.now().toString(36)}-${(++sequence).toString(36)}-${rand}`;
}
