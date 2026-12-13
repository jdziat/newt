import { describe, it, expect, vi } from 'vitest';
import { render } from 'vitest-browser-svelte';

// ---------------------------------------------------------------------------
// PHASE 5, P2-11 -- compare.
//
// The plan's minimum: "pick two from the gallery, view A/B with synchronized
// video playback if both are videos".
//
// THE BITE:
//   (a) Give each clip its own controls and the single transport disappears --
//       two independently-driven clips are two clips, not a comparison.
//   (b) Drop the drift correction and `syncFromA` stops pulling B back; the
//       assertion below moves A to 3 s with B at 0 s and requires B to follow.
//   (c) Show the transport for an image pair and it drives nothing.
//   (d) Render every metadata row instead of only the differing ones and the
//       "what differs" list stops being the answer to the question being asked.
// ---------------------------------------------------------------------------

vi.mock('$app/environment', () => ({ browser: true }));

import GalleryCompare from '$lib/components/app/gallery/GalleryCompare.svelte';
import type { StoredGeneration } from '$lib/types';

const flush = () => new Promise((r) => setTimeout(r, 0));

// A tiny valid mp4 is not needed: the element only has to EXIST and accept a
// currentTime, which jsdom-free real chromium does for an unloadable source.
const MP4_STUB = 'AAAAIGZ0eXBpc29tAAACAGlzb21pc28yYXZjMW1wNDE=';

function video(over: Partial<StoredGeneration> = {}): StoredGeneration {
	return {
		id: 'vid-a',
		type: 'video',
		prompt: 'a paper boat',
		negative_prompt: '',
		size: '',
		steps: 30,
		cfg_scale: 3,
		seed: 1,
		created: 1,
		videoData: MP4_STUB,
		frames: 25,
		fps: 24,
		model: 'ltx2-22b-distilled',
		...over
	};
}

function image(over: Partial<StoredGeneration> = {}): StoredGeneration {
	return {
		id: 'img-a',
		type: 'image',
		prompt: 'a red barn',
		negative_prompt: '',
		size: '512x512',
		steps: 20,
		cfg_scale: 7,
		seed: 1,
		created: 1,
		images: [
			'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=='
		],
		model: '/m/sd15.gguf',
		...over
	};
}

describe('GalleryCompare — two videos', () => {
	const a = video({ id: 'vid-a', seed: 111, steps: 30 });
	const b = video({ id: 'vid-b', seed: 222, steps: 50 });

	it('renders both panes, labelled A and B', () => {
		const screen = render(GalleryCompare, { a, b, onclose: () => {} });
		expect(screen.container.querySelector('[data-testid="compare-video-a"]')).toBeTruthy();
		expect(screen.container.querySelector('[data-testid="compare-video-b"]')).toBeTruthy();
	});

	it('offers ONE transport that drives both, not two sets of controls', () => {
		// (a) and (c).
		const screen = render(GalleryCompare, { a, b, onclose: () => {} });
		expect(screen.container.querySelector('[data-testid="gallery-compare-transport"]')).toBeTruthy();

		// B is the follower: it must not carry its own controls, or a user can
		// drive the two clips out of phase and then compare the phase.
		const follower = screen.container.querySelector(
			'[data-testid="compare-video-b"]'
		) as HTMLVideoElement;
		expect(follower.hasAttribute('controls')).toBe(false);
	});

	it('the LEADER\u2019s own controls drive both, not just the leader', async () => {
		// Phase-5 review finding 7 (LOW-MED): the follower correctly had no
		// controls, but the leader kept its NATIVE ones beside the custom
		// transport -- the most prominent affordance on the panel -- and using
		// them started A alone while B sat paused being seeked at 4 Hz, silently
		// contradicting "Playback is synchronised: one transport drives both".
		//
		// THE BITE: remove the onplay/onpause handlers and B never starts.
		const screen = render(GalleryCompare, { a, b, onclose: () => {} });
		const lead = screen.container.querySelector(
			'[data-testid="compare-video-a"]'
		) as HTMLVideoElement;
		const follow = screen.container.querySelector(
			'[data-testid="compare-video-b"]'
		) as HTMLVideoElement;

		let followerPlayed = false;
		let followerPaused = false;
		follow.play = (() => {
			followerPlayed = true;
			return Promise.resolve();
		}) as HTMLVideoElement['play'];
		follow.pause = (() => {
			followerPaused = true;
		}) as HTMLVideoElement['pause'];

		lead.dispatchEvent(new Event('play'));
		await flush();
		expect(followerPlayed, 'playing the leader must play the follower').toBe(true);

		lead.dispatchEvent(new Event('pause'));
		await flush();
		expect(followerPaused, 'pausing the leader must pause the follower').toBe(true);
	});

	it('wraps the follower into its OWN duration rather than flickering it', async () => {
		// Phase-5 review finding 10: both elements `loop`, so seeking the
		// follower past its own duration clamped to the end, wrapped to 0, and
		// repeated at ~4 Hz -- a shorter clip flickered end-to-start for the rest
		// of the longer one.
		const screen = render(GalleryCompare, { a, b, onclose: () => {} });
		const lead = screen.container.querySelector(
			'[data-testid="compare-video-a"]'
		) as HTMLVideoElement;
		const follow = screen.container.querySelector(
			'[data-testid="compare-video-b"]'
		) as HTMLVideoElement;

		Object.defineProperty(follow, 'duration', { value: 4, configurable: true });
		lead.currentTime = 9;
		follow.currentTime = 0;
		lead.dispatchEvent(new Event('timeupdate'));
		await flush();

		// 9 s into a 4 s clip is 1 s into its third pass, not "past the end".
		expect(follow.currentTime).toBeCloseTo(1, 2);
	});

	it('pulls the follower back when the leader drifts past the tolerance', async () => {
		// (b) The synchronisation itself, exercised through the real handler.
		const screen = render(GalleryCompare, { a, b, onclose: () => {} });
		const lead = screen.container.querySelector(
			'[data-testid="compare-video-a"]'
		) as HTMLVideoElement;
		const follow = screen.container.querySelector(
			'[data-testid="compare-video-b"]'
		) as HTMLVideoElement;

		// A media element with no loaded source keeps whatever currentTime is set.
		lead.currentTime = 3;
		follow.currentTime = 0;
		lead.dispatchEvent(new Event('timeupdate'));
		await flush();

		expect(Math.abs(follow.currentTime - lead.currentTime)).toBeLessThanOrEqual(0.12);
	});

	it('does NOT reseek the follower for drift inside the tolerance', async () => {
		// Seeking every frame is how synchronised playback becomes stuttering
		// playback. Only real drift is corrected.
		const screen = render(GalleryCompare, { a, b, onclose: () => {} });
		const lead = screen.container.querySelector(
			'[data-testid="compare-video-a"]'
		) as HTMLVideoElement;
		const follow = screen.container.querySelector(
			'[data-testid="compare-video-b"]'
		) as HTMLVideoElement;

		lead.currentTime = 1;
		follow.currentTime = 1.05;
		lead.dispatchEvent(new Event('timeupdate'));
		await flush();

		expect(follow.currentTime).toBeCloseTo(1.05, 3);
	});

	it('lists only the settings that DIFFER', () => {
		// (d) Both used the same prompt and cfg; only the seed and steps differ.
		const screen = render(GalleryCompare, { a, b, onclose: () => {} });
		const diff = screen.container.querySelector('[data-testid="gallery-compare-diff"]');
		expect(diff).toBeTruthy();
		const text = diff?.textContent ?? '';
		expect(text).toContain('Seed');
		expect(text).toContain('111');
		expect(text).toContain('222');
		expect(text).toContain('Steps');
		// The prompt is identical in both, so it is not part of "what differs".
		expect(text).not.toContain('a paper boat');
	});

	it('says so when nothing differs, rather than showing an empty list', () => {
		const same = video({ id: 'vid-same', created: 1 });
		const screen = render(GalleryCompare, { a: same, b: { ...same, id: 'x' }, onclose: () => {} });
		expect(
			screen.container.querySelector('[data-testid="gallery-compare-identical"]')
		).toBeTruthy();
	});
});

describe('GalleryCompare — pairs with no shared timeline', () => {
	it('shows no transport for two images', () => {
		// (c) A play/pause control over two still images drives nothing.
		const screen = render(GalleryCompare, {
			a: image({ id: 'i1' }),
			b: image({ id: 'i2' }),
			onclose: () => {}
		});
		expect(screen.container.querySelector('[data-testid="gallery-compare-transport"]')).toBeNull();
	});

	it('explains a mixed pair rather than offering a transport that cannot work', () => {
		const screen = render(GalleryCompare, { a: image(), b: video(), onclose: () => {} });
		expect(screen.container.querySelector('[data-testid="gallery-compare-transport"]')).toBeNull();
		expect(
			screen.container.querySelector('[data-testid="gallery-compare-mixed"]')?.textContent
		).toContain('no shared timeline');
	});

	it('renders a settings-only pane for a row whose artifact was not retained', () => {
		const screen = render(GalleryCompare, {
			a: video({ id: 'srv', videoData: undefined, fromServer: true }),
			b: video({ id: 'local' }),
			onclose: () => {}
		});
		expect(screen.container.textContent).toContain('Artifact not retained');
	});
});
