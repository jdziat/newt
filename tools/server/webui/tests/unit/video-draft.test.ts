import { describe, it, expect } from 'vitest';
import {
	emptyVideoDraft,
	videoDraftAsset,
	videoDraftMetadata,
	isVideoDraft
} from '$lib/services/video-draft';
describe('video draft metadata', () => {
	it('excludes every image payload while preserving dependencies', () => {
		const image = videoDraftAsset('LARGE_BASE64_PAYLOAD', 'frame.png', 'image/png', null)!;
		const draft = {
			...emptyVideoDraft(),
			prompt: 'move right',
			source: image,
			middle: { ...image, id: 'mid' },
			end: { ...image, id: 'end' }
		};
		const metadata = videoDraftMetadata(draft);
		expect(JSON.stringify(metadata)).not.toContain('LARGE_BASE64_PAYLOAD');
		expect(metadata.source).toEqual({ ...image, data: null });
		expect(metadata.middle?.id).toBe('mid');
		expect(metadata.end?.id).toBe('end');
		expect(isVideoDraft(metadata)).toBe(true);
	});
	it('rejects malformed draft records and unsupported attachment metadata', () => {
		expect(isVideoDraft({ ...emptyVideoDraft(), frames: '33' })).toBe(false);
		expect(
			isVideoDraft({
				...emptyVideoDraft(),
				source: { id: 'a', name: 'a.svg', mime: 'image/svg+xml', data: null }
			})
		).toBe(false);
	});
	it('reuses unchanged asset identity and distinguishes new or missing files', () => {
		const asset = videoDraftAsset('first', 'frame.png', 'image/png', null)!;
		expect(videoDraftAsset('first', 'frame.png', 'image/png', asset)).toBe(asset);
		expect(videoDraftAsset('second', 'frame.png', 'image/png', asset)?.id).not.toBe(asset.id);
		expect(videoDraftAsset(null, 'missing.png', 'image/png', null)).toMatchObject({
			name: 'missing.png',
			data: null
		});
		expect(videoDraftAsset(null, '', 'image/png', asset)).toBeNull();
	});
});
