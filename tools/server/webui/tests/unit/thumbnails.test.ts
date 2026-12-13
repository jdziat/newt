import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('$lib/utils/api-headers', () => ({ getAuthHeaders: () => ({ Authorization: 'Bearer t' }) }));

import {
	cachedThumbnail,
	imageThumbnailUrl,
	isThumbnailUrl,
	loadThumbnail,
	videoThumbnailUrl
} from '$lib/services/thumbnails';

describe('isThumbnailUrl', () => {
	it('accepts the three thumbnail routes, versioned or not', () => {
		expect(isThumbnailUrl('./v1/videos/generations/vp-1-segment-3/thumbnail')).toBe(true);
		expect(isThumbnailUrl('./v1/video-pipelines/checkpoints/vp-1-cp-0-image/thumbnail?v=1a2b')).toBe(true);
		expect(isThumbnailUrl('./v1/images/generations/img-9/artifacts/0/thumbnail')).toBe(true);
	});
	it('refuses full artifacts, absolute URLs and traversal', () => {
		expect(isThumbnailUrl('./v1/videos/generations/x/artifacts/0')).toBe(false);
		expect(isThumbnailUrl('https://evil.example/v1/videos/generations/x/thumbnail')).toBe(false);
		expect(isThumbnailUrl('./v1/videos/generations/../x/thumbnail')).toBe(false);
		expect(isThumbnailUrl(null)).toBe(false);
	});
	it('builds routes only for safe ids', () => {
		expect(videoThumbnailUrl('abc_1')).toBe('./v1/videos/generations/abc_1/thumbnail');
		expect(videoThumbnailUrl('a/b')).toBeNull();
		expect(imageThumbnailUrl('img', 2)).toBe('./v1/images/generations/img/artifacts/2/thumbnail');
		expect(imageThumbnailUrl('img', 10)).toBeNull();
	});
});

describe('loadThumbnail', () => {
	let fetchMock: ReturnType<typeof vi.fn>;
	beforeEach(() => {
		vi.stubGlobal('window', { location: { href: 'http://host:8080/#/gallery', origin: 'http://host:8080' } });
		let n = 0;
		vi.stubGlobal('URL', Object.assign(globalThis.URL, {
			createObjectURL: () => `blob:${++n}`,
			revokeObjectURL: () => {}
		}));
		fetchMock = vi.fn(async () => new Response(new Blob([new Uint8Array([1, 2, 3])]), { status: 200 }));
		vi.stubGlobal('fetch', fetchMock);
	});
	afterEach(() => vi.unstubAllGlobals());

	it('fetches once for concurrent callers and serves later calls from the cache', async () => {
		const url = './v1/videos/generations/dedupe-1/thumbnail';
		const [a, b] = await Promise.all([loadThumbnail(url), loadThumbnail(url)]);
		expect(a).toBe(b);
		expect(fetchMock).toHaveBeenCalledTimes(1);
		expect(cachedThumbnail(url)).toBe(a);
		await loadThumbnail(url);
		expect(fetchMock).toHaveBeenCalledTimes(1);
		expect(fetchMock.mock.calls[0][1].headers).toEqual({ Authorization: 'Bearer t' });
	});

	it('rejects a non-thumbnail URL without fetching', async () => {
		await expect(loadThumbnail('./v1/videos/generations/x/artifacts/0')).rejects.toThrow();
		expect(fetchMock).not.toHaveBeenCalled();
	});

	it('surfaces an HTTP failure and does not cache it', async () => {
		fetchMock.mockResolvedValueOnce(new Response('no', { status: 404 }));
		const url = './v1/videos/generations/missing-1/thumbnail';
		await expect(loadThumbnail(url)).rejects.toThrow(/404/);
		expect(cachedThumbnail(url)).toBeUndefined();
	});
});
