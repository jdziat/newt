import { afterEach, describe, expect, it, vi } from 'vitest';
import { imageArtifact, loadImageArtifact, artifactMessage } from '$lib/services/image-artifacts';
import { galleryPreview, hasArtifact } from '$lib/utils/gallery';
import type { StoredGeneration } from '$lib/types/api';

vi.mock('$lib/utils/api-headers', () => ({
	getAuthHeaders: () => ({ Authorization: 'Bearer test-key' })
}));
const row = (over: Partial<StoredGeneration> = {}): StoredGeneration => ({
	id: 'img-test',
	type: 'image',
	prompt: '',
	negative_prompt: '',
	size: '1x1',
	steps: 1,
	cfg_scale: 1,
	seed: 42,
	created: 1,
	retention: { status: 'retained' },
	artifacts: [
		{ index: 0, url: './v1/images/generations/img-test/artifacts/0', mime: 'image/png', bytes: 3 }
	],
	...over
});
afterEach(() => {
	vi.restoreAllMocks();
	vi.unstubAllGlobals();
});

it('recognizes retained images without browser bytes and preserves local previews', () => {
	expect(hasArtifact(row())).toBe(true);
	expect(galleryPreview(row())).toEqual({ kind: 'remote-image', src: null });
	expect(galleryPreview(row({ images: ['local'] }))).toEqual({
		kind: 'image',
		src: 'data:image/png;base64,local'
	});
});

it.each([
	'https://evil.example/image',
	'//evil.example/image',
	'./v1/images/generations/another/artifacts/0',
	'./v1/images/generations/img-test/artifacts/0?token=x',
	'./v1/images/generations/img-test/artifacts/../0',
	'./v1/images/generations/img-test/artifacts/0#x',
	'file:///tmp/image.png'
])('rejects unbound artifact URL %s', (url) => {
	const generation = row();
	generation.artifacts![0].url = url;
	expect(imageArtifact(generation)).toBeNull();
});

it('validates descriptor types and pending/missing/error explanations', () => {
	for (const artifact of [
		{ ...row().artifacts![0], bytes: 0 },
		{ ...row().artifacts![0], mime: 'image/svg+xml' },
		{ ...row().artifacts![0], index: -1 }
	])
		expect(imageArtifact(row({ artifacts: [artifact as never] }))).toBeNull();
	expect(artifactMessage(row({ retention: { status: 'pending' } }))).toContain('being saved');
	expect(artifactMessage(row({ retention: { status: 'failed', error: 'disk full' } }))).toContain(
		'disk full'
	);
});

function browser() {
	vi.stubGlobal('window', {
		location: { href: 'https://server.example/app/#/gallery', origin: 'https://server.example' }
	});
	const create = vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:owned');
	const revoke = vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
	return { create, revoke };
}

it('fetches authenticated same-origin PNG bytes, with explicit idempotent URL ownership', async () => {
	const { revoke } = browser();
	const fetcher = vi
		.fn()
		.mockResolvedValue(new Response('png', { headers: { 'content-type': 'image/png' } }));
	vi.stubGlobal('fetch', fetcher);
	const controller = new AbortController();
	const image = await loadImageArtifact(row(), 0, controller.signal);
	expect(fetcher).toHaveBeenCalledWith(
		'https://server.example/app/v1/images/generations/img-test/artifacts/0',
		{
			headers: { Authorization: 'Bearer test-key' },
			credentials: 'same-origin',
			redirect: 'error',
			signal: controller.signal
		}
	);
	expect(revoke).not.toHaveBeenCalled();
	image.dispose();
	image.dispose();
	expect(revoke).toHaveBeenCalledExactlyOnceWith('blob:owned');
});

it.each([
	[404, 'no longer available'],
	[401, 'API key'],
	[500, 'HTTP 500']
])('reports HTTP %s without creating a URL', async (status, message) => {
	const { create } = browser();
	vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response('', { status: Number(status) })));
	await expect(loadImageArtifact(row(), 0, new AbortController().signal)).rejects.toThrow(
		String(message)
	);
	expect(create).not.toHaveBeenCalled();
});

it('rejects a wrong MIME, incomplete bytes, or aborted completion before allocating URLs', async () => {
	const { create } = browser();
	vi.stubGlobal(
		'fetch',
		vi.fn().mockResolvedValue(new Response('<html>', { headers: { 'content-type': 'text/html' } }))
	);
	await expect(loadImageArtifact(row(), 0, new AbortController().signal)).rejects.toThrow('PNG');
	vi.stubGlobal(
		'fetch',
		vi.fn().mockResolvedValue(new Response('x', { headers: { 'content-type': 'image/png' } }))
	);
	await expect(loadImageArtifact(row(), 0, new AbortController().signal)).rejects.toThrow(
		'incomplete'
	);
	const controller = new AbortController();
	controller.abort();
	await expect(loadImageArtifact(row(), 0, controller.signal)).rejects.toThrow();
	expect(create).not.toHaveBeenCalled();
});
