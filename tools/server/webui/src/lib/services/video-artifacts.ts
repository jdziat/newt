import type { StoredGeneration } from '$lib/types/api';

/**
 * A RETAINED CLIP, FETCHED BACK FROM THE SERVER.
 *
 * The video side of image-artifacts.ts, and it exists for the same reason: a
 * clip used to live only in the browser that rendered it (`videoData` in
 * IndexedDB), so the gallery on any other machine held a record with nothing to
 * play. The server now keeps the mp4 and serves it at one route.
 *
 * THE DESCRIPTOR IS SERVER-SUPPLIED, SO IT IS VALIDATED, NOT TRUSTED. The only
 * URL this will fetch is the exact route for this generation's own id, on this
 * origin. Anything else -- another generation's route, an absolute URL, a path
 * that climbs -- is refused before a request is made.
 */
export interface VideoArtifact {
	url: string;
	mime: string;
	bytes: number;
}

export function videoArtifact(generation: StoredGeneration): VideoArtifact | null {
	if (generation?.type !== 'video') return null;
	const artifact = (generation as unknown as { artifact?: VideoArtifact }).artifact;
	if (
		!artifact ||
		artifact.mime !== 'video/mp4' ||
		!Number.isSafeInteger(artifact.bytes) ||
		artifact.bytes <= 0 ||
		!/^[-A-Za-z0-9_]+$/.test(generation.id) ||
		artifact.url !== `./v1/videos/generations/${encodeURIComponent(generation.id)}/artifacts/0`
	)
		return null;
	return artifact;
}

export async function loadVideoArtifact(
	generation: StoredGeneration,
	signal: AbortSignal
): Promise<{ url: string; dispose: () => void }> {
	const artifact = videoArtifact(generation);
	if (!artifact) throw new Error('The retained clip has an invalid download address.');
	const url = new URL(artifact.url, window.location.href);
	if (url.origin !== window.location.origin)
		throw new Error('The retained clip must be on this server.');
	const { getAuthHeaders } = await import('$lib/utils/api-headers');
	signal.throwIfAborted();
	const response = await fetch(url.toString(), {
		headers: getAuthHeaders(),
		credentials: 'same-origin',
		redirect: 'error',
		signal
	});
	if (!response.ok) {
		if (response.status === 404 || response.status === 410)
			throw new Error('The retained clip is no longer available on this server.');
		if (response.status === 401 || response.status === 403)
			throw new Error('Sign in or update your API key to view this clip.');
		throw new Error(`Unable to load the retained clip (HTTP ${response.status}).`);
	}
	const blob = await response.blob();
	signal.throwIfAborted();
	// A SHORT READ IS A FAILURE. Handing a truncated file to <video> produces a
	// player that looks fine and stops partway, which is worse than an error.
	if (blob.size !== artifact.bytes) throw new Error('The retained clip download is incomplete.');
	const objectURL = URL.createObjectURL(blob);
	let disposed = false;
	return {
		url: objectURL,
		dispose: () => {
			if (!disposed) {
				disposed = true;
				URL.revokeObjectURL(objectURL);
			}
		}
	};
}
