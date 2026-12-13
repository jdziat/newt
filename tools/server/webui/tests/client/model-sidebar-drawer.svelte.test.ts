import { describe, it, expect, vi } from 'vitest';
import { render } from 'vitest-browser-svelte';
import ModelSidebarDrawer from '$lib/components/app/diffusion/ModelSidebarDrawer.svelte';

/**
 * P2-4 — 390 px was unusable.
 *
 * Both reviewers measured it: `flex h-full` laid a fixed 288 px model sidebar
 * beside the main column at every viewport, so at 390 px the sidebar took
 * ~74% of the screen (measured on this branch's own before-pass: 287 px of
 * 390) and the prompt textarea collapsed to a width of ZERO.
 *
 * The screenshots in scratchpad `ui-phase3/` carry the layout evidence. This
 * bites the part a screenshot cannot: that the drawer is a real dialog which
 * opens, names the loaded model on its trigger, and renders the same sidebar
 * component rather than a second copy of the model controls.
 *
 * THE BITE: delete the Sheet and leave a button, and the "opens" test fails.
 * Replace the trigger's label with a static "Models" and the naming test fails.
 */

vi.mock('$lib/stores/diffusion-models.svelte', () => ({
	diffusionModelsStore: {
		loading: false,
		modelLoading: false,
		error: null,
		imageModels: [],
		videoModels: [],
		vaeModels: [],
		loraModels: [],
		controlnetModels: [],
		ipAdapterModels: [],
		loras: [],
		controlnet: null,
		ipAdapter: null,
		loadedImageModel: {
			id: 'sd15-q8_0.gguf',
			path: '/models/sd15-q8_0.gguf',
			architecture: 'sd1',
			quantization: 'Q8_0',
			size_bytes: 2_000_000_000,
			status: 'loaded'
		},
		loadedVideoModel: null,
		fetchModels: vi.fn(),
		restoreSelections: vi.fn(),
		rescanModels: vi.fn(),
		loadModel: vi.fn(),
		unloadModel: vi.fn(),
		addLora: vi.fn(),
		removeLora: vi.fn(),
		updateLoraScale: vi.fn(),
		setControlnet: vi.fn(),
		clearControlnet: vi.fn(),
		setIpAdapter: vi.fn(),
		clearIpAdapter: vi.fn()
	}
}));

describe('ModelSidebarDrawer', () => {
	it('names the loaded model on the trigger, not just "Models"', async () => {
		render(ModelSidebarDrawer, { mode: 'image' });
		const trigger = document.querySelector('[data-testid="model-drawer-trigger"]');
		expect(trigger).not.toBeNull();
		// On the narrow layout the drawer trigger is the ONLY place the current
		// selection is visible; a button reading "Models" hides it.
		expect(trigger!.textContent).toContain('sd15-q8_0');
		expect(trigger!.getAttribute('aria-label')).toContain('sd15-q8_0');
	});

	it('says so when nothing is loaded, rather than showing a blank chip', async () => {
		render(ModelSidebarDrawer, { mode: 'video' });
		const trigger = document.querySelector('[data-testid="model-drawer-trigger"]');
		expect(trigger!.textContent).toContain('Models');
		expect(trigger!.getAttribute('aria-label')).toContain('none loaded');
	});

	it('is closed until the trigger is pressed, then holds the real sidebar', async () => {
		render(ModelSidebarDrawer, { mode: 'image' });
		expect(
			document.querySelector('[data-testid="model-drawer-body"]'),
			'the drawer contents were in the document before it was opened'
		).toBeNull();

		(document.querySelector('[data-testid="model-drawer-trigger"]') as HTMLElement).click();
		await new Promise((r) => setTimeout(r, 300));

		const body = document.querySelector('[data-testid="model-drawer-body"]');
		expect(body, 'the drawer did not open').not.toBeNull();
		// The SAME component the desktop layout uses, so the two cannot drift.
		expect(
			body!.querySelector('[data-testid="diffusion-model-sidebar"]'),
			'the drawer rendered something other than the model sidebar'
		).not.toBeNull();
	});
});
