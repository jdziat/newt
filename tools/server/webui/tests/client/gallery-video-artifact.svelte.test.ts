import { describe, it, expect, vi, beforeEach } from 'vitest';

// A CLIP YOU CAN OPEN AGAIN TOMORROW.
//
// The gallery played a video from `generation.videoData` and nothing else, so a
// clip existed exactly as long as the browser that rendered it: reload on
// another machine, or after the browser's storage was cleared, and the row was
// there with nothing to play. Images already fell back to the server
// (loadImageArtifact); video had no route to fall back to, and now does.
//
// What is pinned here is the VALIDATION, because this is a URL the client
// fetches from a server-supplied field:
//
//   1. only the descriptor for THIS generation is honoured, at the exact route
//      the server publishes. A server-supplied URL pointing anywhere else is
//      refused rather than fetched.
//   2. a row with no descriptor is record-only and must say so, not render a
//      broken player.
//   3. a short read is a failure, not a truncated clip handed to <video>.

const { videoArtifact, loadVideoArtifact } = await import('$lib/services/video-artifacts');

function row(extra: Record<string, unknown> = {}) {
	return {
		id: 'vid-abc123',
		type: 'video',
		artifact: { url: './v1/videos/generations/vid-abc123/artifacts/0', mime: 'video/mp4', bytes: 12 },
		...extra
	} as never;
}

describe('opening a retained clip', () => {
	beforeEach(() => vi.restoreAllMocks());

	it('(1) accepts only this generation’s own descriptor', () => {
		expect(videoArtifact(row())).not.toBeNull();
		// another generation's route, an absolute URL elsewhere, and a path that
		// climbs out: each is a server-supplied string, and none may be fetched
		for (const url of [
			'./v1/videos/generations/vid-OTHER/artifacts/0',
			'https://example.com/clip.mp4',
			'./v1/videos/generations/vid-abc123/../../../etc/passwd',
			'./v1/images/generations/vid-abc123/artifacts/0'
		]) {
			expect(videoArtifact(row({ artifact: { url, mime: 'video/mp4', bytes: 12 } })), url).toBeNull();
		}
		// and the shape has to be right
		expect(videoArtifact(row({ artifact: { url: './v1/videos/generations/vid-abc123/artifacts/0', mime: 'video/webm', bytes: 12 } }))).toBeNull();
		expect(videoArtifact(row({ artifact: { url: './v1/videos/generations/vid-abc123/artifacts/0', mime: 'video/mp4', bytes: 0 } }))).toBeNull();
	});

	it('(2) a row with no descriptor is record-only', () => {
		expect(videoArtifact(row({ artifact: undefined }))).toBeNull();
		expect(videoArtifact({ id: 'vid-abc123', type: 'image' } as never)).toBeNull();
	});

	it('(3) a short read is a failure, not a truncated clip', async () => {
		vi.stubGlobal(
			'fetch',
			vi.fn(async () => ({
				ok: true,
				status: 200,
				headers: { get: () => 'video/mp4' },
				blob: async () => new Blob([new Uint8Array(4)], { type: 'video/mp4' })
			}))
		);
		await expect(
			loadVideoArtifact(row(), new AbortController().signal)
		).rejects.toThrow(/incomplete/i);
	});

	it('(3b) a missing clip says it is gone rather than failing obscurely', async () => {
		vi.stubGlobal(
			'fetch',
			vi.fn(async () => ({ ok: false, status: 404, headers: { get: () => null } }))
		);
		await expect(
			loadVideoArtifact(row(), new AbortController().signal)
		).rejects.toThrow(/no longer available/i);
	});
});
