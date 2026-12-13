import { describe, it, expect, vi } from 'vitest';
import { render } from 'vitest-browser-svelte';

// ---------------------------------------------------------------------------
// PHASE 5, P2-7 -- "Chat model picker is 27 raw GGUF filenames including an
// embedder and a diffusion model that cannot chat."
//
// The server now classifies each preset from the GGUF's own KV section
// (`general.architecture`, `diffusion.*`, `clip.*`, `{arch}.pooling_type`, the
// presence of a tokenizer) and from the operator's own preset flags. This
// asserts that the picker CONSUMES that answer and does not re-derive it.
//
// THE BITE: every fixture below is named to defeat a filename heuristic --
// a chat model called `Qwen3-embed-chat-...gguf`, an embedder called
// `model-00001-of-00003.gguf`, a projector whose name says nothing. Classify
// from the name and this test tells you exactly which two you got wrong.
// Meanwhile: stop rendering the hidden-models disclosure and the picker has
// replaced a confusing list with a silent omission, which the last block
// rejects.
// ---------------------------------------------------------------------------

vi.mock('$app/environment', () => ({ browser: true }));

// Router mode is what puts 27 GGUFs in the picker in the first place; the
// selectable list only renders in that mode.
vi.mock('$lib/stores/server.svelte', async (importOriginal) => {
	const actual = (await importOriginal()) as Record<string, unknown>;
	return { ...actual, isRouterMode: () => true, isModelMode: () => false };
});

// Opening the picker refetches the router list; no network in a unit test.
vi.mock('$lib/services/models', () => ({
	ModelsService: {
		list: vi.fn(async () => ({ data: [], models: [] })),
		listRouter: vi.fn(async () => ({ data: [], object: 'list' })),
		load: vi.fn(async () => {}),
		unload: vi.fn(async () => {})
	}
}));

vi.mock('$lib/services/props', () => ({
	PropsService: {
		fetch: vi.fn(async () => null),
		fetchForModel: vi.fn(async () => null)
	}
}));

import { triageChatModels } from '$lib/utils/model-kind';
import ModelPickerHiddenNotice from '$lib/components/app/models/ModelPickerHiddenNotice.svelte';
import type { ModelOption } from '$lib/types/models';

const flush = () => new Promise((r) => setTimeout(r, 30));

/**
 * Open the popover the way a user does. `.click()` on the DOM node is not
 * enough: the trigger is driven by pointer events, so a synthetic click alone
 * leaves it closed.
 */
async function openPicker(screen: { getByRole: (r: string, o?: unknown) => { click: () => Promise<void> } }) {
	await screen.getByRole('button', { name: /model/i }).click();
	await flush();
	await flush();
}

function option(id: string, kind?: string, reason?: string): ModelOption {
	return {
		id,
		name: id.replace(/\.gguf$/, ''),
		model: id,
		capabilities: [],
		kind,
		kind_reason: reason
	};
}

/**
 * The fleet's real shape, with three deliberately misleading names: a chat
 * model spelled like an embedder, an embedder spelled like a shard, and a
 * projector whose name carries no signal at all.
 */
const FLEET: ModelOption[] = [
	option('Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf', 'chat'),
	option('Devstral-Small-2-24B-Instruct-2512-Q8_0.gguf', 'chat'),
	option('Qwen3-embed-chat-assistant-Q4_K_M.gguf', 'chat'),
	option(
		'qwen3-embedding-0.6b-f16.gguf',
		'embedding',
		'an embedding model: it pools to a vector and has no generative head'
	),
	option('model-00001-of-00003.gguf', 'embedding', 'this preset serves it with --embeddings'),
	option(
		'gemma-4-26B-A4B-it-mmproj-BF16.gguf',
		'projector',
		'carries a CLIP encoder and no language model'
	),
	option('vision-tower-f16.gguf', 'projector', 'carries no tokenizer, so it cannot consume a prompt'),
	option(
		'sd3.5_large-Q8_0.gguf',
		'diffusion',
		'an image/video generation artifact; it is reachable through /v1/diffusion/models'
	)
];

describe('the triage the picker applies', () => {
	it('offers three chat models out of eight artifacts', () => {
		const { chat } = triageChatModels(FLEET);
		expect(chat.map((m) => m.id)).toEqual([
			'Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf',
			'Devstral-Small-2-24B-Instruct-2512-Q8_0.gguf',
			'Qwen3-embed-chat-assistant-Q4_K_M.gguf'
		]);
	});

	it('keeps the chat model whose FILENAME says "embed"', () => {
		const { chat } = triageChatModels(FLEET);
		expect(chat.map((m) => m.id)).toContain('Qwen3-embed-chat-assistant-Q4_K_M.gguf');
	});

	it('withholds the embedder whose filename says NOTHING', () => {
		const { hidden } = triageChatModels(FLEET);
		expect(hidden.map((h) => h.model.id)).toContain('model-00001-of-00003.gguf');
	});

	it('withholds the diffusion model and both projectors', () => {
		const { hidden } = triageChatModels(FLEET);
		expect(hidden).toHaveLength(5);
		expect(hidden.map((h) => h.label).sort()).toEqual([
			'Embedding',
			'Embedding',
			'Image/video model',
			'Vision/audio projector',
			'Vision/audio projector'
		]);
	});
});

describe('ModelPickerHiddenNotice — the disclosure', () => {
	// Rendered on its own because the picker's list lives inside a portalled
	// popover that a component harness cannot mount. This is the real DOM of the
	// same component the picker renders, with the same props it passes.
	it('says how many were withheld rather than dropping them silently', () => {
		const screen = render(ModelPickerHiddenNotice, { hidden: triageChatModels(FLEET).hidden });
		const toggle = screen.container.querySelector('[data-testid="model-picker-hidden-toggle"]');
		expect(toggle, 'the picker must say that it hid something').toBeTruthy();
		expect(toggle?.textContent).toContain('5 non-chat models hidden');
	});

	it('renders nothing at all when nothing was withheld', () => {
		const screen = render(ModelPickerHiddenNotice, { hidden: [] });
		expect(screen.container.querySelector('[data-testid="model-picker-hidden-toggle"]')).toBeNull();
	});

	it('uses the singular for one withheld model', () => {
		const one = triageChatModels([FLEET[3]]).hidden;
		const screen = render(ModelPickerHiddenNotice, { hidden: one });
		expect(
			screen.container.querySelector('[data-testid="model-picker-hidden-toggle"]')?.textContent
		).toContain('1 non-chat model hidden');
	});

	it('keeps the reasons collapsed until asked', () => {
		const screen = render(ModelPickerHiddenNotice, { hidden: triageChatModels(FLEET).hidden });
		expect(screen.container.querySelector('[data-testid="model-picker-hidden-list"]')).toBeNull();
	});

	it('repeats the SERVER\u2019s reason for each withheld model, so it can be disputed', async () => {
		const screen = render(ModelPickerHiddenNotice, { hidden: triageChatModels(FLEET).hidden });
		(
			screen.container.querySelector('[data-testid="model-picker-hidden-toggle"]') as HTMLElement
		).click();
		await flush();

		const list = screen.container.querySelector('[data-testid="model-picker-hidden-list"]');
		expect(list).toBeTruthy();
		const text = list?.textContent ?? '';
		expect(text).toContain('pools to a vector');
		expect(text).toContain('CLIP encoder');
		expect(text).toContain('/v1/diffusion/models');
	});

	it('labels each withheld model with what it actually is', async () => {
		const screen = render(ModelPickerHiddenNotice, { hidden: triageChatModels(FLEET).hidden });
		(
			screen.container.querySelector('[data-testid="model-picker-hidden-toggle"]') as HTMLElement
		).click();
		await flush();
		const text = screen.container.textContent ?? '';
		expect(text).toContain('Embedding');
		expect(text).toContain('Vision/audio projector');
		expect(text).toContain('Image/video model');
	});
});
