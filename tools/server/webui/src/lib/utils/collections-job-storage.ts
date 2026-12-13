/**
 * Lightweight localStorage helpers for persisting the active Chronos-2 training
 * job per collection, so a page reload or navigation-away-and-back can rehydrate
 * the Monitor tab without contacting the server.
 *
 * All three helpers guard against SSR / adapter-static environments where
 * `localStorage` is not defined by checking `typeof localStorage` before access.
 * They also swallow quota / security errors so callers never have to.
 */

const KEY_PREFIX = 'chronos.collection.';
const KEY_SUFFIX = '.activeJob';

function storageKey(collectionId: string): string {
	return KEY_PREFIX + collectionId + KEY_SUFFIX;
}

/**
 * Persist a job id under the per-collection localStorage key.
 * No-op in SSR / environments where localStorage is not available.
 */
export function persistJobId(collectionId: string, jobId: string): void {
	if (typeof localStorage === 'undefined') return;
	try {
		localStorage.setItem(storageKey(collectionId), jobId);
	} catch {
		// Quota exceeded or security error — silently ignore.
	}
}

/**
 * Read back the persisted job id for a collection.
 * Returns `null` in SSR or when no job has been persisted.
 */
export function getPersistedJobId(collectionId: string): string | null {
	if (typeof localStorage === 'undefined') return null;
	try {
		return localStorage.getItem(storageKey(collectionId));
	} catch {
		return null;
	}
}

/**
 * Remove the persisted job id for a collection (e.g. once the job reaches a
 * terminal status so a stale id is not resurrected on the next mount).
 * No-op in SSR / environments where localStorage is not available.
 */
export function clearPersistedJobId(collectionId: string): void {
	if (typeof localStorage === 'undefined') return;
	try {
		localStorage.removeItem(storageKey(collectionId));
	} catch {
		// Ignore.
	}
}
