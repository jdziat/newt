import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { render } from 'vitest-browser-svelte';
import GalleryImage from '$lib/components/app/gallery/GalleryImage.svelte';
import GalleryDetail from '$lib/components/app/gallery/GalleryDetail.svelte';
import GalleryCompare from '$lib/components/app/gallery/GalleryCompare.svelte';
import type { StoredGeneration } from '$lib/types/api';
vi.mock('$lib/utils/api-headers', () => ({
	getAuthHeaders: () => ({ Authorization: 'Bearer artifact-test' })
}));
let png: Blob;
let fetcher: ReturnType<typeof vi.fn>;
const row = (id = 'img-remote'): StoredGeneration => ({
	id,
	type: 'image',
	prompt: id,
	negative_prompt: '',
	size: '1x1',
	steps: 1,
	cfg_scale: 1,
	seed: 42,
	created: 1,
	fromServer: true,
	retention: { status: 'retained' },
	artifacts: [
		{
			index: 0,
			url: `./v1/images/generations/${id}/artifacts/0`,
			mime: 'image/png',
			bytes: png.size
		}
	]
});
beforeEach(async () => {
	const canvas = document.createElement('canvas');
	canvas.width = canvas.height = 1;
	png = await new Promise<Blob>((resolve) => canvas.toBlob((b) => resolve(b!), 'image/png'));
	const original = window.fetch.bind(window);
	fetcher = vi.fn(async () => new Response(png, { headers: { 'content-type': 'image/png' } }));
	vi.spyOn(window, 'fetch').mockImplementation((input, init) =>
		String(input).includes('/v1/images/generations/') ? fetcher(input, init) : original(input, init)
	);
});
afterEach(() => {
	vi.restoreAllMocks();
	vi.unstubAllGlobals();
});

it('loads visible remote bytes with authentication and revokes them on unmount', async () => {
	const revoke = vi.spyOn(URL, 'revokeObjectURL');
	const screen = render(GalleryImage, { generation: row() });
	await expect
		.poll(() => screen.container.querySelector('img')?.getAttribute('src'))
		.toMatch(/^blob:/);
	expect(fetcher.mock.calls[0][1].headers.Authorization).toBe('Bearer artifact-test');
	const src = screen.container.querySelector('img')!.getAttribute('src');
	await screen.unmount();
	expect(revoke).toHaveBeenCalledWith(src);
});

it('defers offscreen grid bytes and releases them when scrolled away', async () => {
	let intersect!: (entries: { isIntersecting: boolean }[]) => void;
	vi.stubGlobal(
		'IntersectionObserver',
		class {
			constructor(callback: typeof intersect) {
				intersect = callback;
			}
			observe() {}
			disconnect() {}
		}
	);
	const revoke = vi.spyOn(URL, 'revokeObjectURL');
	const screen = render(GalleryImage, { generation: row(), lazy: true });
	await expect.poll(() => typeof intersect).toBe('function');
	expect(fetcher).not.toHaveBeenCalled();
	intersect([{ isIntersecting: true }]);
	await expect
		.poll(() => screen.container.querySelector('img')?.getAttribute('src'))
		.toMatch(/^blob:/);
	intersect([{ isIntersecting: false }]);
	await expect.poll(() => revoke.mock.calls.length).toBe(1);
	expect(screen.container.querySelector('img')).toBeNull();
});

it('keeps local base64 available without fetching remote bytes', async () => {
	const bytes = await png.arrayBuffer();
	const local = btoa(String.fromCharCode(...new Uint8Array(bytes)));
	const screen = render(GalleryImage, { generation: { ...row(), images: [local] } });
	expect(screen.container.querySelector('img')?.getAttribute('src')).toBe(
		`data:image/png;base64,${local}`
	);
	expect(fetcher).not.toHaveBeenCalled();
});

it('shows missing-server-image errors without a broken img element', async () => {
	fetcher.mockResolvedValue(new Response('', { status: 404 }));
	const screen = render(GalleryImage, { generation: row() });
	await expect.poll(() => screen.container.textContent).toContain('no longer available');
	expect(screen.container.querySelector('img')).toBeNull();
});

it('downloads the authenticated detail image from its owned Blob URL', async () => {
	const clicked: { href: string; download: string }[] = [];
	vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (
		this: HTMLAnchorElement
	) {
		clicked.push({ href: this.href, download: this.download });
	});
	const screen = render(GalleryDetail, { generation: row(), onclose: () => {}, onreuse: () => {} });
	await expect
		.poll(() => screen.container.querySelector('img')?.getAttribute('src'))
		.toMatch(/^blob:/);
	const button = screen.container.querySelector(
		'[data-testid="gallery-detail-download"]'
	) as HTMLButtonElement;
	await expect.poll(() => button.disabled).toBe(false);
	button.click();
	expect(clicked).toEqual([
		{
			href: screen.container.querySelector('img')!.getAttribute('src'),
			download: 'img-remote-0.png'
		}
	]);
});

it('compares two remote images with empty browser image storage', async () => {
	const screen = render(GalleryCompare, { a: row('img-a'), b: row('img-b'), onclose: () => {} });
	await expect.poll(() => screen.container.querySelectorAll('img[src^="blob:"]').length).toBe(2);
	expect(fetcher).toHaveBeenCalledTimes(2);
});

it('does not publish stale bytes after switching generations during a request', async () => {
	let finish!: (response: Response) => void;
	fetcher.mockImplementationOnce(
		() =>
			new Promise<Response>((resolve) => {
				finish = resolve;
			})
	);
	const screen = render(GalleryImage, { generation: row('img-old') });
	await expect.poll(() => typeof finish).toBe('function');
	await screen.rerender({ generation: row('img-new') });
	await expect
		.poll(() => screen.container.querySelector('img')?.getAttribute('src'))
		.toMatch(/^blob:/);
	const current = screen.container.querySelector('img')!.getAttribute('src');
	const create = vi.spyOn(URL, 'createObjectURL');
	finish(new Response(png, { headers: { 'content-type': 'image/png' } }));
	// Consume the stale response and promise continuations before checking ownership.
	await new Promise((resolve) => setTimeout(resolve, 20));
	expect(create).not.toHaveBeenCalled();
	expect(screen.container.querySelector('img')?.getAttribute('src')).toBe(current);
	expect(screen.container.querySelector('img')?.getAttribute('alt')).toBe('img-new');
});

it('selects another retained image in a multi-image generation and releases the prior URL', async () => {
	const generation = row();
	generation.artifacts!.push({
		...generation.artifacts![0],
		index: 1,
		url: './v1/images/generations/img-remote/artifacts/1'
	});
	const revoke = vi.spyOn(URL, 'revokeObjectURL');
	const screen = render(GalleryDetail, { generation, onclose: () => {}, onreuse: () => {} });
	await expect
		.poll(() => screen.container.querySelector('img')?.getAttribute('src'))
		.toMatch(/^blob:/);
	const prior = screen.container.querySelector('img')!.getAttribute('src');
	const select = screen.container.querySelector('select')!;
	select.value = '1';
	select.dispatchEvent(new Event('change', { bubbles: true }));
	await expect.poll(() => fetcher.mock.calls.length).toBe(2);
	expect(fetcher.mock.calls[1][0]).toContain('/artifacts/1');
	await expect
		.poll(() => screen.container.querySelector('img')?.getAttribute('src'))
		.not.toBe(prior);
	expect(revoke).toHaveBeenCalledWith(prior);
});
