/**
 * SMALL PREVIEWS, FETCHED ONLY WHEN NEEDED AND KEPT ONCE FETCHED.
 *
 * Pages that list media (the gallery, the video pipeline) used to fetch every
 * full artifact up front: each gallery video cell downloaded its whole mp4 as
 * a blob, and the pipeline page mounted a live <video> per segment. The server
 * now serves a cached ~480px JPEG per artifact (`.../thumbnail`); this module
 * fetches one when a component asks for it (which it does only once the tile
 * is near the viewport), shares in-flight requests, and keeps the resulting
 * object URLs in a bounded cache so scrolling back or navigating between pages
 * never refetches. Versioned thumbnail URLs are also served `immutable`, so
 * the browser's HTTP cache backs this up across reloads.
 *
 * Only same-origin, relative-to-app thumbnail routes are accepted: the URL
 * often comes from a server-supplied record.
 */

const MAX_ENTRIES = 400;

const cache = new Map<string, string>(); // url -> object URL (insertion order = LRU order)
const inflight = new Map<string, Promise<string>>();

const ALLOWED = /^\.\/v1\/(videos\/generations\/[-A-Za-z0-9_]+\/thumbnail|images\/generations\/[-A-Za-z0-9_]+\/artifacts\/[0-9]\/thumbnail|video-pipelines\/checkpoints\/[-A-Za-z0-9_]+\/thumbnail)(\?v=[-A-Za-z0-9_]+)?$/;

export function isThumbnailUrl(url: string | null | undefined): url is string {
	return typeof url === 'string' && ALLOWED.test(url);
}

/** The cached object URL for `url`, if it has already been fetched. */
export function cachedThumbnail(url: string): string | undefined {
	const hit = cache.get(url);
	if (hit) {
		// Refresh recency.
		cache.delete(url);
		cache.set(url, hit);
	}
	return hit;
}

function remember(url: string, objectURL: string) {
	cache.set(url, objectURL);
	while (cache.size > MAX_ENTRIES) {
		const oldest = cache.keys().next().value as string;
		const stale = cache.get(oldest);
		cache.delete(oldest);
		if (stale) URL.revokeObjectURL(stale);
	}
}

/**
 * Fetch (or reuse) the thumbnail at `url`. Resolves to an object URL owned by
 * the cache: callers must NOT revoke it.
 */
export async function loadThumbnail(url: string): Promise<string> {
	if (!isThumbnailUrl(url)) throw new Error('Not a thumbnail address on this server.');
	const hit = cachedThumbnail(url);
	if (hit) return hit;
	const pending = inflight.get(url);
	if (pending) return pending;
	const request = (async () => {
		const absolute = new URL(url, window.location.href);
		if (absolute.origin !== window.location.origin) throw new Error('Thumbnails must come from this server.');
		const { getAuthHeaders } = await import('$lib/utils/api-headers');
		const response = await fetch(absolute.toString(), {
			headers: getAuthHeaders(),
			credentials: 'same-origin',
			redirect: 'error'
		});
		if (!response.ok) throw new Error(`Preview unavailable (HTTP ${response.status}).`);
		const blob = await response.blob();
		if (!blob.size) throw new Error('Preview unavailable.');
		const objectURL = URL.createObjectURL(blob);
		remember(url, objectURL);
		return objectURL;
	})();
	inflight.set(url, request);
	try {
		return await request;
	} finally {
		inflight.delete(url);
	}
}

/** Thumbnail route for a retained video generation. */
export function videoThumbnailUrl(id: string): string | null {
	return /^[-A-Za-z0-9_]+$/.test(id) ? `./v1/videos/generations/${id}/thumbnail` : null;
}

/** Thumbnail route for one retained image of an image generation. */
export function imageThumbnailUrl(id: string, index: number): string | null {
	return /^[-A-Za-z0-9_]+$/.test(id) && Number.isInteger(index) && index >= 0 && index <= 9
		? `./v1/images/generations/${id}/artifacts/${index}/thumbnail`
		: null;
}
