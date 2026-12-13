import { describe, expect, it } from 'vitest';
import { render } from 'vitest-browser-svelte';
import VideoGenerationResults from '$lib/components/app/video/VideoScreen/VideoGenerationResults.svelte';
import type { VideoGenerationStatus } from '$lib/types';

describe('video progress phases', () => {
	it('does not relabel latent/step counts as decoded frames while finishing', () => {
		const progress: VideoGenerationStatus = {
			is_generating: true,
			current_frame: 0,
			total_frames: 5,
			current_step: 2,
			total_steps: 2,
			progress: 1,
			eta_seconds: 0,
			model_loaded: true,
			frame_progress_available: false,
			phase: 'finishing'
		};
		const screen = render(VideoGenerationResults, {
			generations: [],
			progress,
			isGenerating: true
		});
		expect(screen.container.querySelector('[data-testid="video-frame-counter"]')).toBeNull();
		expect(screen.container.querySelector('[data-testid="video-phase"]')?.textContent).toContain(
			'Decoding and encoding video'
		);
		expect(
			screen.container.querySelector('[data-testid="video-step-counter"]')?.textContent
		).toContain('Step 2 / 2');
	});
	it('uses step progress alone when older servers omit the fraction', () => {
		const progress = {
			is_generating: true,
			current_frame: 2,
			total_frames: 2,
			current_step: 1,
			total_steps: 2,
			eta_seconds: 0,
			model_loaded: true,
			phase: 'denoising'
		} as VideoGenerationStatus;
		const screen = render(VideoGenerationResults, {
			generations: [],
			progress,
			isGenerating: true
		});
		expect(
			screen.container.querySelector('[data-testid="video-progress-percent"]')?.textContent
		).toBe('50%');
		expect(screen.container.querySelector('[data-testid="video-frame-counter"]')).toBeNull();
	});
});
