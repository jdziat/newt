import { describe, it, expect } from 'vitest';

// A GALLERY THAT ONLY SHOWS WHAT THIS BROWSER MADE IS NOT A GALLERY.
//
// Both halves of the library are server-backed now: images have had retained
// PNGs since the retention work, and clips gained a store. The grid still
// decided what to show from LOCAL bytes alone, so every row rendered on another
// machine (or after the browser's storage was cleared) was a placeholder, and a
// video row was a placeholder even when the server was holding the mp4.
//
// galleryPreview is the one function the grid and the detail panel share, so it
// is where "is there something to show" has to be answered for both storage
// locations.

const { galleryPreview } = await import('$lib/utils/gallery');

const imageRow = (extra: Record<string, unknown> = {}) =>
	({
		id: 'img-abc123',
		type: 'image',
		artifacts: [
			{ url: './v1/images/generations/img-abc123/artifacts/0', mime: 'image/png', bytes: 10, index: 0 }
		],
		...extra
	}) as never;

const videoRow = (extra: Record<string, unknown> = {}) =>
	({
		id: 'vid-abc123',
		type: 'video',
		artifact: { url: './v1/videos/generations/vid-abc123/artifacts/0', mime: 'video/mp4', bytes: 10 },
		...extra
	}) as never;

describe('what the gallery can show', () => {
	it('a retained clip is showable, even with no local bytes', () => {
		expect(galleryPreview(videoRow()).kind).toBe('remote-video');
	});

	it('local bytes still win, so nothing re-fetches what it already has', () => {
		expect(galleryPreview(videoRow({ videoData: 'bXA0' })).kind).toBe('video');
		expect(galleryPreview(imageRow({ images: ['UE5H'] })).kind).toBe('image');
	});

	it('a retained PNG is showable with no local bytes', () => {
		expect(galleryPreview(imageRow()).kind).toBe('remote-image');
	});

	it('a record with nothing behind it says so, rather than pretending', () => {
		expect(galleryPreview({ id: 'vid-x', type: 'video' } as never).kind).toBe('none');
		expect(galleryPreview({ id: 'img-x', type: 'image' } as never).kind).toBe('none');
		// and a descriptor that fails validation is not a promise either
		expect(
			galleryPreview(
				videoRow({ artifact: { url: 'https://elsewhere/clip.mp4', mime: 'video/mp4', bytes: 10 } })
			).kind
		).toBe('none');
	});
});
