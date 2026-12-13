import { describe, it, expect, vi, beforeEach } from 'vitest';

// THE ROUTER'S DEFAULT MODEL REACHES THE UI. 2026-09-15: every new chat on
// the CUDA host went to Qwen3-8B because that was the resident child; the
// operator wanted gemma-4-26B, set from the UI, not from a file on the host.
// THE BITE: drop the `default` flag handling in fetchRouterModels and the
// first case fails; drop setDefaultModel and the second does.

const settings = { default_model: null as string | null };
const setDefault = vi.fn(async (id: string | null) => {
	settings.default_model = id;
	return { ...settings };
});
const rows = () => [
	{ id: 'Qwen3-8B-UD-Q4_K_XL', object: 'model', owned_by: 'llama', created: 1, in_cache: true, path: '/m/q.gguf',
	  status: { value: 'loaded', default: settings.default_model === 'Qwen3-8B-UD-Q4_K_XL' } },
	{ id: 'gemma-4-26B-A4B-it-UD-Q4_K_XL', object: 'model', owned_by: 'llama', created: 1, in_cache: true, path: '/m/g.gguf',
	  status: { value: 'unloaded', default: settings.default_model === 'gemma-4-26B-A4B-it-UD-Q4_K_XL' } }
];

vi.mock('$lib/services/models', () => ({
	ModelsService: {
		list: vi.fn(async () => ({ object: 'list', data: rows().map((r) => ({ id: r.id, object: 'model', owned_by: 'llama', created: 1 })) })),
		listRouter: vi.fn(async () => ({ object: 'list', data: rows() })),
		getSettings: vi.fn(async () => ({ ...settings })),
		setDefaultModel: (id: string | null) => setDefault(id),
		load: vi.fn(), unload: vi.fn()
	}
}));
vi.mock('$lib/stores/server.svelte', () => ({
	serverStore: { isRouterMode: true, isModelMode: false, props: { role: 'router' }, fetch: vi.fn(async () => {}) },
	isRouterMode: () => true
}));

const { modelsStore } = await import('$lib/stores/models.svelte');

describe('the router default model', () => {
	beforeEach(() => {
		settings.default_model = null;
		setDefault.mockClear();
		modelsStore.clearSelection();
	});

	it('is read off /v1/models and selected when nothing is selected yet', async () => {
		settings.default_model = 'gemma-4-26B-A4B-it-UD-Q4_K_XL';
		await modelsStore.fetch(true);
		await modelsStore.fetchRouterModels();
		expect(modelsStore.defaultModelName).toBe('gemma-4-26B-A4B-it-UD-Q4_K_XL');
		expect(modelsStore.selectedModelName, 'a fresh session must talk to the default model').toBe('gemma-4-26B-A4B-it-UD-Q4_K_XL');
	});

	it('does not override a model the user already chose', async () => {
		settings.default_model = 'gemma-4-26B-A4B-it-UD-Q4_K_XL';
		await modelsStore.fetch(true);
		modelsStore.selectModelByName('Qwen3-8B-UD-Q4_K_XL');
		await modelsStore.fetchRouterModels();
		expect(modelsStore.selectedModelName).toBe('Qwen3-8B-UD-Q4_K_XL');
	});

	it('setDefaultModel posts to the server and re-flags the rows', async () => {
		await modelsStore.fetch(true);
		await modelsStore.fetchRouterModels();
		expect(modelsStore.defaultModelName).toBeNull();
		await modelsStore.setDefaultModel('gemma-4-26B-A4B-it-UD-Q4_K_XL');
		expect(setDefault).toHaveBeenCalledWith('gemma-4-26B-A4B-it-UD-Q4_K_XL');
		expect(modelsStore.defaultModelName).toBe('gemma-4-26B-A4B-it-UD-Q4_K_XL');
		expect(modelsStore.routerModels.find((m) => m.id === 'gemma-4-26B-A4B-it-UD-Q4_K_XL')?.status.default).toBe(true);
		expect(modelsStore.routerModels.find((m) => m.id === 'Qwen3-8B-UD-Q4_K_XL')?.status.default).toBe(false);
	});
});
