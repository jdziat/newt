import { describe, expect, it } from 'vitest';
import { render } from 'vitest-browser-svelte';
import GalleryDetail from '../../src/lib/components/app/gallery/GalleryDetail.svelte';
import type { StoredGeneration } from '../../src/lib/types';

/**
 * PLAYING A CLIP FROM THE GALLERY.
 *
 * Reported: the only way to get a video playing was to put it in a Compare.
 * The detail panel was the one player and it lived in an aside marked
 * `hidden md:block`, so below that breakpoint a click showed nothing.
 */
const clip = (over: Partial<StoredGeneration> = {}): StoredGeneration =>
	({
		id: 'v1',
		type: 'video',
		prompt: 'rain on a neon street',
		status: 'done',
		createdAt: 1,
		videoData: 'AAAA',
		...over
	}) as StoredGeneration;

describe('GalleryDetail', () => {
	it('gives a clip a player with controls', async () => {
		const screen = render(GalleryDetail, {
			generation: clip(),
			onclose: () => {},
			onreuse: () => {}
		});
		const video = screen.container.querySelector<HTMLVideoElement>(
			'[data-testid="gallery-detail-video"]'
		);
		expect(video).not.toBeNull();
		expect(video!.controls).toBe(true);
	});

	it('does not autoplay unless the reader pressed play', async () => {
		const screen = render(GalleryDetail, {
			generation: clip(),
			onclose: () => {},
			onreuse: () => {}
		});
		const video = screen.container.querySelector<HTMLVideoElement>(
			'[data-testid="gallery-detail-video"]'
		);
		expect(video!.autoplay).toBe(false);
	});

	it('autoplays when it does', async () => {
		const screen = render(GalleryDetail, {
			generation: clip(),
			autoplay: true,
			onclose: () => {},
			onreuse: () => {}
		});
		const video = screen.container.querySelector<HTMLVideoElement>(
			'[data-testid="gallery-detail-video"]'
		);
		expect(video!.autoplay).toBe(true);
	});
});
