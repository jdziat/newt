import type { ImageArtifact, StoredGeneration } from '$lib/types/api';

/** Accept only the descriptor for this exact generation, never arbitrary server-supplied URLs. */
export function imageArtifact(generation: StoredGeneration, index = 0): ImageArtifact | null {
	if (generation.type !== 'image' || !Array.isArray(generation.artifacts)) return null;
	const artifact = generation.artifacts.find((a) => a?.index === index);
	if (
		!artifact ||
		!Number.isSafeInteger(index) ||
		index < 0 ||
		index > 9 ||
		artifact.mime !== 'image/png' ||
		!Number.isSafeInteger(artifact.bytes) ||
		artifact.bytes <= 0 ||
		!/^[-A-Za-z0-9_]+$/.test(generation.id) ||
		artifact.url !==
			`./v1/images/generations/${encodeURIComponent(generation.id)}/artifacts/${index}`
	)
		return null;
	return artifact;
}

export async function loadImageArtifact(
	generation: StoredGeneration,
	index: number,
	signal: AbortSignal
): Promise<{ url: string; dispose: () => void }> {
	const artifact = imageArtifact(generation, index);
	if (!artifact) throw new Error('The retained image has an invalid download address.');
	const url = new URL(artifact.url, window.location.href);
	if (url.origin !== window.location.origin)
		throw new Error('The retained image must be on this server.');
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
			throw new Error('The retained image is no longer available on this server.');
		if (response.status === 401 || response.status === 403)
			throw new Error('Sign in or update your API key to view this image.');
		throw new Error(`Unable to load the retained image (HTTP ${response.status}).`);
	}
	if (response.headers.get('content-type')?.split(';')[0].trim() !== 'image/png')
		throw new Error('The server did not return a PNG image.');
	const blob = await response.blob();
	signal.throwIfAborted();
	if (blob.size !== artifact.bytes) throw new Error('The retained image download is incomplete.');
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

export function artifactMessage(generation: StoredGeneration): string {
	if (generation.retention?.status === 'pending') return 'The image is being saved on the server.';
	if (generation.retention?.status === 'failed')
		return `The image could not be retained${generation.retention.error ? ': ' + generation.retention.error : '.'}`;
	if (generation.retention?.status === 'retained') return 'The retained image is unavailable.';
	return 'Artifact not retained — settings only.';
}
