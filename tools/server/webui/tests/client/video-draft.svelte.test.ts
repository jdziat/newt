import { beforeEach, afterEach, describe, it, expect, vi } from 'vitest';
import { render } from 'vitest-browser-svelte';
import { tick } from 'svelte';
import VideoGenerationForm from '$lib/components/app/video/VideoScreen/VideoGenerationForm.svelte';
import { videoDraftStore, VideoDraftStore } from '$lib/stores/video-draft.svelte';
import {
	VideoDraftDB,
	emptyVideoDraft,
	videoDraftAsset,
	VIDEO_DRAFT_KEY
} from '$lib/services/video-draft';
import { videoStore } from '$lib/stores/video-generation.svelte';
import { diffusionModelsStore } from '$lib/stores/diffusion-models.svelte';
import { generationLimits } from '$lib/stores/generation-limits.svelte';

beforeEach(async () => {
	await videoDraftStore.flush();
	localStorage.removeItem(VIDEO_DRAFT_KEY);
	await VideoDraftDB.save(emptyVideoDraft());
	videoDraftStore.draft = emptyVideoDraft();
	videoDraftStore.ready = true;
	videoDraftStore.warning = null;
	diffusionModelsStore.loadedVideoModel = {
		id: 'ltx.gguf',
		path: '/ltx.gguf',
		architecture: 'ltx',
		quantization: 'F16',
		size_bytes: 1,
		category: 'video',
		status: 'loaded'
	};
	diffusionModelsStore.modelLoading = false;
	videoStore.frameConstraint = {
		min: 1,
		max: 33,
		valid: [1, 9, 17, 25, 33],
		recommended: 25,
		model_type: 'ltx'
	};
	vi.spyOn(videoStore, 'fetchFrameConstraint').mockResolvedValue(videoStore.frameConstraint);
	vi.spyOn(videoStore, 'generate').mockResolvedValue(null);
	vi.spyOn(generationLimits, 'refresh').mockResolvedValue(undefined);
});
afterEach(() => vi.restoreAllMocks());
async function settle() {
	await tick();
	await new Promise((resolve) => setTimeout(resolve, 20));
	await tick();
}
function input(c: HTMLElement, id: string, value: string) {
	const el = c.querySelector(id) as HTMLInputElement;
	el.value = value;
	el.dispatchEvent(new Event('input', { bubbles: true }));
}
const image =
	'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aS6sAAAAASUVORK5CYII=';
describe('video draft recovery', () => {
	it('keeps live assets and warns when storage fails, without writing payloads to localStorage', async () => {
		vi.spyOn(VideoDraftDB, 'save').mockRejectedValueOnce(new Error('quota'));
		videoDraftStore.update({
			...emptyVideoDraft(),
			source: videoDraftAsset(image, 'keep.png', 'image/png', null)
		});
		await videoDraftStore.flush();
		expect(videoDraftStore.draft.source?.data).toBe(image);
		expect(videoDraftStore.warning).toContain('could not be saved');
		expect(localStorage.getItem(VIDEO_DRAFT_KEY)).not.toContain(image);
	});
	it('serializes pending saves so reset cannot resurrect old attachments', async () => {
		const draft = {
			...emptyVideoDraft(),
			source: videoDraftAsset(image, 'old.png', 'image/png', null)
		};
		videoDraftStore.update(draft);
		videoDraftStore.update(emptyVideoDraft());
		await videoDraftStore.flush();
		const restored = new VideoDraftStore();
		await restored.load();
		expect(restored.draft.source).toBeNull();
		expect((await VideoDraftDB.load(draft)).source?.data).toBeNull();
	});

	it('preserves settings through navigation and all three image assets through database recovery', async () => {
		videoDraftStore.draft = {
			...emptyVideoDraft(),
			prompt: 'a character turns',
			negativePrompt: 'blur',
			frames: 33,
			fps: 12,
			steps: 30,
			seed: 42,
			showAdvanced: true,
			modelId: 'ltx.gguf',
			modelName: 'ltx.gguf',
			source: videoDraftAsset(image, 'start.png', 'image/png', null),
			middle: videoDraftAsset(image, 'middle.png', 'image/png', null),
			end: videoDraftAsset(image, 'end.png', 'image/png', null)
		};
		const first = render(VideoGenerationForm);
		await settle();
		input(first.container as HTMLElement, '#vid-prompt', 'walk toward the camera');
		await settle();
		await videoDraftStore.flush();
		first.unmount();
		const second = render(VideoGenerationForm);
		await settle();
		expect((second.container.querySelector('#vid-prompt') as HTMLTextAreaElement).value).toBe(
			'walk toward the camera'
		);
		const restored = new VideoDraftStore();
		await restored.load();
		expect(restored.draft.frames).toBe(33);
		expect(restored.draft.seed).toBe(42);
		expect(restored.draft.source?.data).toBe(image);
		expect(restored.draft.middle?.data).toBe(image);
		expect(restored.draft.end?.data).toBe(image);
		expect(localStorage.getItem(VIDEO_DRAFT_KEY)).not.toContain(image);
	});
	it('blocks missing images until explicitly removed instead of silently generating text-only', async () => {
		videoDraftStore.draft = {
			...emptyVideoDraft(),
			prompt: 'move',
			source: videoDraftAsset(null, 'lost.png', 'image/png', null)
		};
		const screen = render(VideoGenerationForm);
		await settle();
		expect(screen.container.textContent).toContain('Draft images are missing: Start: lost.png');
		const generate = Array.from(screen.container.querySelectorAll('button')).find((b) =>
			/Generate|Img2Vid/.test(b.textContent ?? '')
		)!;
		expect(generate.disabled).toBe(true);
		Array.from(screen.container.querySelectorAll('button'))
			.find((b) => b.textContent?.includes('Remove missing image dependencies'))!
			.click();
		await settle();
		expect(generate.disabled).toBe(false);
	});
	it('requires acceptance of a different loaded model and New video clears attachments/settings durably', async () => {
		videoDraftStore.draft = {
			...emptyVideoDraft(),
			prompt: 'move',
			modelId: 'other.gguf',
			modelName: 'Other model',
			source: videoDraftAsset(image, 'start.png', 'image/png', null)
		};
		const screen = render(VideoGenerationForm);
		await settle();
		expect(screen.container.textContent).toContain('This draft was prepared for Other model');
		Array.from(screen.container.querySelectorAll('button'))
			.find((b) => b.textContent?.includes('Use loaded model for this draft'))!
			.click();
		await settle();
		expect(videoDraftStore.draft.modelId).toBe('ltx.gguf');
		Array.from(screen.container.querySelectorAll('button'))
			.find((b) => b.textContent?.includes('New video'))!
			.click();
		await settle();
		await videoDraftStore.flush();
		const restored = new VideoDraftStore();
		await restored.load();
		expect(restored.draft.prompt).toBe('');
		expect(restored.draft.source).toBeNull();
		expect(restored.draft.seed).toBe(-1);
	});
	it('shows an explicit missing dependency when database assets were lost', async () => {
		const draft = {
			...emptyVideoDraft(),
			source: videoDraftAsset(image, 'lost.png', 'image/png', null)
		};
		videoDraftStore.update(draft);
		await videoDraftStore.flush();
		await VideoDraftDB.save(emptyVideoDraft());
		const restored = new VideoDraftStore();
		await restored.load();
		expect(restored.draft.source?.name).toBe('lost.png');
		expect(restored.draft.source?.data).toBeNull();
	});
});
