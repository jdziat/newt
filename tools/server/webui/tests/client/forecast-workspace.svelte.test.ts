import { beforeEach, describe, expect, it, vi } from 'vitest';
import { render } from 'vitest-browser-svelte';
import { page } from '@vitest/browser/context';
import { tick } from 'svelte';
import '../../src/app.css';
import ForecastWorkbench from '$lib/components/app/forecast/ForecastWorkbench/ForecastWorkbench.svelte';
import { forecastStore, forecastModelsStore } from '$lib/stores/forecast.svelte';
import { forecastWorkspace, ForecastWorkspaceStore } from '$lib/stores/forecast-workspace.svelte';
import { ForecastService } from '$lib/services/forecast';
import { emptyForecastDraft } from '$lib/services/forecast-workspace';
vi.mock('$lib/services/forecast', () => ({
	ForecastService: { forecast: vi.fn() },
	ForecastModelsService: {
		getStatus: vi.fn().mockResolvedValue({ model_loaded: true, model_path: '/chronos.gguf' }),
		load: vi.fn(),
		unload: vi.fn()
	},
	ForecastHttpError: class extends Error {}
}));
vi.mock('$lib/services/collections', () => ({
	CollectionsService: { listCollections: vi.fn().mockResolvedValue([]) },
	CollectionsHttpError: class extends Error {}
}));
vi.mock('$lib/stores/collections.svelte', () => ({
	consumePendingForecast: vi.fn().mockReturnValue(null)
}));
const request = {
	horizon: 1,
	collection: 'sales',
	series: [{ id: 'daily', role: 'target' as const, values: [1, null, 3] }]
};
const response = {
	horizon: 1,
	quantile_levels: [0.1, 0.5, 0.9],
	forecasts: [{ id: 'daily', mean: [4], quantiles: { '0.1': [3], '0.5': [4], '0.9': [5] } }],
	served_model: 'collection:sales'
};
beforeEach(async () => {
	localStorage.clear();
	forecastStore.clear();
	forecastWorkspace.runs = [];
	forecastWorkspace.replaceDraft();
	forecastModelsStore.modelLoaded = true;
	vi.mocked(ForecastService.forecast).mockReset();
	await page.viewport(1000, 800);
});
describe('forecast workspace', () => {
	it('completes and saves unique runs when plain HTTP has no randomUUID', async () => {
		const descriptor = Object.getOwnPropertyDescriptor(globalThis.crypto, 'randomUUID');
		Object.defineProperty(globalThis.crypto, 'randomUUID', {
			configurable: true,
			value: undefined
		});
		try {
			vi.mocked(ForecastService.forecast).mockResolvedValue(response);
			await forecastStore.forecast(request);
			expect(forecastStore.forecasts).toEqual(response);
			expect(forecastStore.isForecasting).toBe(false);
			expect(forecastStore.phase).toBe('done');
			await forecastStore.forecast(request);
			expect(ForecastService.forecast).toHaveBeenCalledTimes(2);
			expect(forecastWorkspace.runs).toHaveLength(2);
			expect(new Set(forecastWorkspace.runs.map((run) => run.id)).size).toBe(2);
			expect(new ForecastWorkspaceStore().runs).toHaveLength(2);
		} finally {
			if (descriptor) Object.defineProperty(globalThis.crypto, 'randomUUID', descriptor);
			else Reflect.deleteProperty(globalThis.crypto, 'randomUUID');
		}
	});

	it('releases the busy state even if optional history saving throws', async () => {
		const save = vi.spyOn(forecastWorkspace, 'saveRun').mockImplementationOnce(() => {
			throw new Error('history unavailable');
		});
		try {
			vi.mocked(ForecastService.forecast).mockResolvedValue(response);
			await forecastStore.forecast(request);
			expect(forecastStore.isForecasting).toBe(false);
			expect(forecastStore.forecasts).toEqual(response);
			expect(forecastWorkspace.storageWarning).toContain('could not be saved');
		} finally {
			save.mockRestore();
		}
	});

	it('keeps edited series through route unmount and browser storage recovery', async () => {
		const first = render(ForecastWorkbench);
		await tick();
		const input = first.container.querySelector('#series-id-input') as HTMLInputElement;
		input.value = 'weekly-demand';
		input.dispatchEvent(new Event('input', { bubbles: true }));
		const area = first.container.querySelector('textarea') as HTMLTextAreaElement;
		area.value = '1\nnull\n3';
		area.dispatchEvent(new Event('input', { bubbles: true }));
		await tick();
		first.unmount();
		const second = render(ForecastWorkbench);
		await tick();
		expect((second.container.querySelector('#series-id-input') as HTMLInputElement).value).toBe(
			'weekly-demand'
		);
		expect(new ForecastWorkspaceStore().draft.seriesValues).toEqual([1, null, 3]);
	});
	it('saves completed runs with base comparison and restores results after starting a new draft', async () => {
		forecastWorkspace.updateDraft({
			...emptyForecastDraft(),
			seriesId: 'daily',
			seriesValues: [1, null, 3],
			horizon: 1,
			selectedCollectionId: 'sales',
			compareWithBase: true
		});
		vi.mocked(ForecastService.forecast)
			.mockResolvedValueOnce(response)
			.mockResolvedValueOnce({ ...response, served_model: 'base' });
		await forecastStore.forecast(request, { compareWithBase: true });
		const restored = new ForecastWorkspaceStore();
		expect(restored.runs).toHaveLength(1);
		expect(restored.runs[0].baseResponse?.served_model).toBe('base');
		forecastStore.newDraft();
		expect(forecastStore.forecasts).toBeNull();
		expect(forecastWorkspace.draft.seriesValues).toEqual([]);
		forecastStore.openRun(restored.runs[0]);
		const view = render(ForecastWorkbench);
		await tick();
		expect(forecastStore.baseForecasts?.served_model).toBe('base');
		expect(forecastStore.lastRequest).toEqual(request);
		expect((view.container.querySelector('#series-id-input') as HTMLInputElement).value).toBe(
			'daily'
		);
		expect(view.container.querySelector('[data-testid="forecast-chart-wrapper"]')).not.toBeNull();
		forecastStore.newDraft();
		await tick();
		expect((view.container.querySelector('textarea') as HTMLTextAreaElement).value).toBe('');
	});
	it('does not save failed runs or display the previous result with new inputs', async () => {
		forecastStore.forecasts = response;
		vi.mocked(ForecastService.forecast).mockRejectedValueOnce(Error('backend failed'));
		await forecastStore.forecast(request);
		expect(forecastWorkspace.runs).toHaveLength(0);
		expect(forecastStore.forecasts).toBeNull();
	});
	it('stacks full-width controls and results at 390px without horizontal overflow', async () => {
		await page.viewport(390, 844);
		const view = render(ForecastWorkbench);
		await tick();
		const workbench = view.container.querySelector(
			'[data-testid="forecast-workbench"]'
		) as HTMLElement;
		const controls = view.container.querySelector(
			'[data-testid="forecast-sidebar"]'
		) as HTMLElement;
		expect(getComputedStyle(workbench).flexDirection).toBe('column');
		expect(controls.getBoundingClientRect().width).toBeGreaterThan(300);
		expect(workbench.scrollWidth).toBeLessThanOrEqual(390);
	});
});
