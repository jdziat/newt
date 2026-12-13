import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render } from 'vitest-browser-svelte';
import ImageGenerationResults from '$lib/components/app/image/ImageScreen/ImageGenerationResults.svelte';
import VideoGenerationResults from '$lib/components/app/video/VideoScreen/VideoGenerationResults.svelte';
import type { VideoGenerationStatus } from '$lib/types';

/**
 * P2-2 — RESULT-AS-STAGE, THE SUBTRACTIVE HALF.
 *
 * Both reviewers, independently, on different hosts: the rectangle where the
 * image is about to appear was showing "Create your first image" (and, before
 * Phase 2's rewrite, three shell commands) WHILE THE RENDER WAS AT 50%. The
 * onboarding copy was gated on `generations.length === 0`, which is true for
 * the whole of a user's first render -- so the one moment the empty state was
 * most wrong was the moment it was guaranteed to be showing.
 *
 * The CTO adopted only the subtraction; the additive half (full-bleed stage,
 * metadata overlay, regenerate-with-tweaks) is Phase 5.
 *
 * THE BITE: drop `isGenerating` from either component's empty-state condition
 * and the "during a render" cases below fail. Substituting a hardcoded `false`
 * for the prop passes nothing -- the during-render cases pass it as true.
 */

const RENDERING: VideoGenerationStatus = {
	is_generating: true,
	current_frame: 3,
	total_frames: 8,
	current_step: 2,
	total_steps: 4,
	progress: 0.3,
	eta_seconds: 0,
	model_loaded: true
} as unknown as VideoGenerationStatus;

beforeEach(() => {
	vi.restoreAllMocks();
});

describe('image result area', () => {
	it('shows the empty state when genuinely idle and empty — this is still wanted', async () => {
		const { container } = render(ImageGenerationResults, {
			generations: [],
			isGenerating: false
		});
		expect(container.textContent).toContain('Create your first image');
	});

	it('shows NO onboarding copy while a render is in flight', async () => {
		const { container } = render(ImageGenerationResults, {
			generations: [],
			isGenerating: true
		});
		expect(
			container.textContent,
			'the result area still offered "Create your first image" during a render'
		).not.toContain('Create your first image');
		expect(container.querySelector('[data-testid="image-empty-state"]')).toBeNull();
	});

	it('carries no CLI instructions in any state', async () => {
		for (const isGenerating of [false, true]) {
			const { container } = render(ImageGenerationResults, { generations: [], isGenerating });
			const text = container.textContent ?? '';
			expect(text, 'a shell command is in the result area').not.toContain('llama-server');
			expect(text).not.toContain('--diffusion-model');
			expect(text, 'the cut CLI cards came back').not.toContain('Recommended Models');
		}
	});
});

describe('video result area', () => {
	it('shows the empty state when idle, with nothing rendered and nothing rendering', async () => {
		const { container } = render(VideoGenerationResults, {
			generations: [],
			progress: null,
			isGenerating: false
		});
		expect(container.textContent).toContain('Create your first video');
	});

	it('shows no onboarding copy once the server reports a render', async () => {
		const { container } = render(VideoGenerationResults, {
			generations: [],
			progress: RENDERING,
			isGenerating: true
		});
		expect(container.textContent).not.toContain('Create your first video');
	});

	it('shows no onboarding copy in the GAP between Generate and the first poll', async () => {
		// `progress` is null for up to a second after the click, because it comes
		// from a 1 Hz poll of /v1/videos/status. Gating on it alone left the empty
		// state on screen after the user had already started a render.
		const { container } = render(VideoGenerationResults, {
			generations: [],
			progress: null,
			isGenerating: true
		});
		expect(
			container.textContent,
			'the empty state survived the gap between the click and the first poll'
		).not.toContain('Create your first video');
		// And the progress card is up immediately rather than after the poll.
		expect(container.querySelector('[data-testid="video-progress"]')).not.toBeNull();
	});

	it('carries no CLI instructions in any state', async () => {
		for (const [progress, isGenerating] of [
			[null, false],
			[RENDERING, true]
		] as const) {
			const { container } = render(VideoGenerationResults, {
				generations: [],
				progress,
				isGenerating
			});
			const text = container.textContent ?? '';
			expect(text).not.toContain('llama-server');
			expect(text).not.toContain('--diffusion-model');
			expect(text).not.toContain('Recommended Models');
		}
	});
});

describe('the empty state after a FAILED render and during an ADOPTED one', () => {
	// Phase 3 review, finding 10. AC 2 says "during and after a render". Both of
	// these states leave `generations` empty and `isGenerating` false, so the
	// onboarding copy came back -- on a surface that had just shown the user an
	// error, and on one watching a render another tab started.
	//
	// THE BITE: drop `suppressEmptyState` from either component's condition and
	// these fail.
	it('image: stays away when the screen is showing an error', async () => {
		const { container } = render(ImageGenerationResults, {
			generations: [],
			isGenerating: false,
			suppressEmptyState: true
		});
		expect(
			container.textContent,
			'"Create your first image" returned on a surface showing a failed render'
		).not.toContain('Create your first image');
	});

	it('video: stays away for a render adopted from another tab', async () => {
		const { container } = render(VideoGenerationResults, {
			generations: [],
			progress: null,
			isGenerating: false,
			suppressEmptyState: true
		});
		expect(container.textContent).not.toContain('Create your first video');
	});

	it('still appears on a genuinely cold surface — the state it is FOR', async () => {
		const { container } = render(ImageGenerationResults, {
			generations: [],
			isGenerating: false,
			suppressEmptyState: false
		});
		expect(container.textContent).toContain('Create your first image');
	});
});
