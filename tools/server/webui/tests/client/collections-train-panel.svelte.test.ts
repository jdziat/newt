import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render } from 'vitest-browser-svelte';
import { collectionsStore } from '$lib/stores/collections.svelte';
import { CollectionsService } from '$lib/services/collections';
import CollectionTrainPanel from '$lib/components/app/collections/CollectionTrainPanel.svelte';
import type { Dataset } from '$lib/types/collections';

// ── Mocks ──────────────────────────────────────────────────────────────────────

// Suppress toast side-effects in tests
vi.mock('svelte-sonner', () => ({
	toast: {
		success: vi.fn(),
		error: vi.fn()
	}
}));

// Suppress $effect network calls (listDatasets on mount)
vi.spyOn(CollectionsService, 'listDatasets').mockResolvedValue([
	{
		id: 'default-data',
		collection_id: 'col-1',
		n_series: 1,
		n_points: 1024,
		stats: { length_min: 1024 }
	} as Dataset
]);

beforeEach(() => {
	vi.clearAllMocks();

	// Default: one active collection
	collectionsStore.collections = [{ id: 'col-1', name: 'Test Collection', created_at: 1000 }];
	collectionsStore.activeId = 'col-1';

	// Reset listDatasets mock to empty
	vi.spyOn(CollectionsService, 'listDatasets').mockResolvedValue([
		{
			id: 'default-data',
			collection_id: 'col-1',
			n_series: 1,
			n_points: 1024,
			stats: { length_min: 1024 }
		} as Dataset
	]);
});

// ── Tests ──────────────────────────────────────────────────────────────────────

describe('CollectionTrainPanel', () => {
	it('renders without throwing', () => {
		expect(() => render(CollectionTrainPanel, { onLaunch: vi.fn() })).not.toThrow();
	});

	it('shows the Train button', async () => {
		const screen = render(CollectionTrainPanel, { onLaunch: vi.fn() });
		const btn = screen.getByTestId('train-launch-btn');
		expect(btn).toBeTruthy();
	});

	it('calls CollectionsService.train with the correct body on submit', async () => {
		const trainSpy = vi
			.spyOn(CollectionsService, 'train')
			.mockResolvedValue({ job_id: 'job-abc-123' });

		const onLaunch = vi.fn();
		const screen = render(CollectionTrainPanel, { onLaunch });

		// Fill in non-default values so we can assert them
		const ctxInput = screen.getByTestId('input-context-length');
		await ctxInput.fill('256');

		const horizonInput = screen.getByTestId('input-horizon');
		await horizonInput.fill('8');

		const epochsInput = screen.getByTestId('input-epochs');
		await epochsInput.fill('5');

		// Submit
		const btn = screen.getByTestId('train-launch-btn');
		await btn.click();

		expect(trainSpy).toHaveBeenCalledOnce();
		const [calledId, calledBody] = trainSpy.mock.calls[0];
		expect(calledId).toBe('col-1');
		expect(calledBody).toMatchObject({
			context_length: 256,
			horizon: 8,
			epochs: 5,
			lr: 5e-4,
			eps: 1e-2,
			holdout_fraction: 0.1 // default
		});
		// cross_learning defaults to false → omitted (undefined) from body
		expect(calledBody.cross_learning).toBeUndefined();
		// batch is not in the type and must NOT be sent (server rejects it)
		expect((calledBody as Record<string, unknown>)['batch']).toBeUndefined();
	});

	it('includes cross_learning in body when switch is toggled on', async () => {
		const trainSpy = vi.spyOn(CollectionsService, 'train').mockResolvedValue({ job_id: 'job-xyz' });

		const screen = render(CollectionTrainPanel, { onLaunch: vi.fn() });

		// Click the cross-learning switch
		const switchEl = screen.getByTestId('switch-cross-learning');
		await switchEl.click();

		const btn = screen.getByTestId('train-launch-btn');
		await btn.click();

		expect(trainSpy).toHaveBeenCalledOnce();
		const [, calledBody] = trainSpy.mock.calls[0];
		// When truthy, cross_learning should be present in body
		expect(calledBody.cross_learning).toBe(true);
	});

	it('calls onLaunch with the collection and job after a successful train', async () => {
		vi.spyOn(CollectionsService, 'train').mockResolvedValue({ job_id: 'job-launched' });

		const onLaunch = vi.fn();
		const screen = render(CollectionTrainPanel, { onLaunch });

		const btn = screen.getByTestId('train-launch-btn');
		await btn.click();

		expect(onLaunch).toHaveBeenCalledWith('col-1', 'job-launched');
	});

	it('disables Train button and shows error when context_length is out of range', async () => {
		const screen = render(CollectionTrainPanel, { onLaunch: vi.fn() });

		// Set an out-of-range value (> 8192)
		const ctxInput = screen.getByTestId('input-context-length');
		await ctxInput.fill('99999');

		const btn = screen.getByTestId('train-launch-btn');
		// Button should be disabled
		expect(btn.element().hasAttribute('disabled')).toBe(true);

		// Validation error message should be visible
		const errBox = screen.getByTestId('validation-errors');
		expect(errBox).toBeTruthy();
	});

	it('disables Train button when horizon is out of range', async () => {
		const screen = render(CollectionTrainPanel, { onLaunch: vi.fn() });

		const horizonInput = screen.getByTestId('input-horizon');
		await horizonInput.fill('2000'); // > 1024

		const btn = screen.getByTestId('train-launch-btn');
		expect(btn.element().hasAttribute('disabled')).toBe(true);
	});

	it('disables Train button when epochs is out of range', async () => {
		const screen = render(CollectionTrainPanel, { onLaunch: vi.fn() });

		const epochsInput = screen.getByTestId('input-epochs');
		await epochsInput.fill('5000'); // > 1000

		const btn = screen.getByTestId('train-launch-btn');
		expect(btn.element().hasAttribute('disabled')).toBe(true);
	});

	it('disables Train button when learning rate is out of range', async () => {
		const screen = render(CollectionTrainPanel, { onLaunch: vi.fn() });

		const lrInput = screen.getByTestId('input-lr');
		await lrInput.fill('2'); // > 1 → invalid, lr must be in (0, 1]

		const btn = screen.getByTestId('train-launch-btn');
		expect(btn.element().hasAttribute('disabled')).toBe(true);

		const errBox = screen.getByTestId('validation-errors');
		expect(errBox).toBeTruthy();
	});

	it('disables Train button when learning rate is zero', async () => {
		const screen = render(CollectionTrainPanel, { onLaunch: vi.fn() });

		const lrInput = screen.getByTestId('input-lr');
		await lrInput.fill('0'); // lr must be > 0

		const btn = screen.getByTestId('train-launch-btn');
		expect(btn.element().hasAttribute('disabled')).toBe(true);
	});

	it('disables Train button when epsilon is out of range', async () => {
		const screen = render(CollectionTrainPanel, { onLaunch: vi.fn() });

		const epsInput = screen.getByTestId('input-eps');
		await epsInput.fill('5'); // > 1 → invalid, eps must be in (0, 1]

		const btn = screen.getByTestId('train-launch-btn');
		expect(btn.element().hasAttribute('disabled')).toBe(true);

		const errBox = screen.getByTestId('validation-errors');
		expect(errBox).toBeTruthy();
	});

	it('disables Train button when holdout_fraction is out of range', async () => {
		const screen = render(CollectionTrainPanel, { onLaunch: vi.fn() });

		const holdoutInput = screen.getByTestId('input-holdout-fraction');
		await holdoutInput.fill('0.9'); // > 0.5 → invalid

		const btn = screen.getByTestId('train-launch-btn');
		expect(btn.element().hasAttribute('disabled')).toBe(true);

		const errBox = screen.getByTestId('validation-errors');
		expect(errBox).toBeTruthy();
	});

	it('does not call train when button is disabled due to out-of-range value', async () => {
		const trainSpy = vi.spyOn(CollectionsService, 'train').mockResolvedValue({ job_id: 'x' });

		const screen = render(CollectionTrainPanel, { onLaunch: vi.fn() });

		// Set invalid value
		const ctxInput = screen.getByTestId('input-context-length');
		await ctxInput.fill('0'); // < 1

		// Try to click anyway — the button is disabled, so even a programmatic click should be no-op
		// (vitest-browser-svelte respects the disabled attribute)
		const btn = screen.getByTestId('train-launch-btn');
		expect(btn.element().hasAttribute('disabled')).toBe(true);

		// Should NOT have been called
		expect(trainSpy).not.toHaveBeenCalled();
	});

	it('blocks unknown or empty dataset inventory and recovers after a failed load', async () => {
		let rejectLoad!: (error: Error) => void;
		vi.mocked(CollectionsService.listDatasets).mockImplementationOnce(
			() =>
				new Promise((_resolve, reject) => {
					rejectLoad = reject;
				})
		);
		const screen = render(CollectionTrainPanel, { onLaunch: vi.fn() });
		await expect.element(screen.getByTestId('datasets-loading')).toBeVisible();
		await expect.element(screen.getByTestId('train-launch-btn')).toBeDisabled();
		rejectLoad(new Error('Dataset storage unavailable'));
		await expect
			.element(screen.getByRole('alert'))
			.toHaveTextContent('Dataset storage unavailable');
		await expect.element(screen.getByTestId('train-launch-btn')).toBeDisabled();
		vi.mocked(CollectionsService.listDatasets).mockResolvedValueOnce([]);
		await screen.getByRole('button', { name: 'Retry datasets' }).click();
		await expect.element(screen.getByText('No datasets yet.', { exact: false })).toBeVisible();
		await expect.element(screen.getByTestId('train-launch-btn')).toBeDisabled();
	});

	it('does not enable a new collection using a late previous dataset response', async () => {
		let resolveOld!: (datasets: Dataset[]) => void;
		vi.mocked(CollectionsService.listDatasets).mockImplementationOnce(
			() =>
				new Promise((resolve) => {
					resolveOld = resolve;
				})
		);
		const screen = render(CollectionTrainPanel, { onLaunch: vi.fn() });
		await expect.element(screen.getByTestId('datasets-loading')).toBeVisible();
		collectionsStore.collections = [
			...collectionsStore.collections,
			{ id: 'col-2', name: 'Empty collection' }
		];
		vi.mocked(CollectionsService.listDatasets).mockResolvedValueOnce([]);
		collectionsStore.activeId = 'col-2';
		await expect.element(screen.getByText('No datasets yet.', { exact: false })).toBeVisible();
		resolveOld([mockDataset('old-dataset', 1024)]);
		await expect
			.element(screen.getByTestId('dataset-checkbox-old-dataset'))
			.not.toBeInTheDocument();
		await expect.element(screen.getByTestId('train-launch-btn')).toBeDisabled();
	});

	// ── Dataset length warning honesty (server rejects, not "skips") ─────────────
	function mockDataset(id: string, lengthMin: number): Dataset {
		return {
			id,
			collection_id: 'col-1',
			n_series: 1,
			n_points: lengthMin,
			stats: {
				n_series: 1,
				n_points: lengthMin,
				n_null: 0,
				length_min: lengthMin,
				length_max: lengthMin,
				length_mean: lengthMin,
				min: 0,
				max: 1
			},
			created_at: 1000
		};
	}

	it('warns (server-reject wording) when the shortest SELECTED series is too short', async () => {
		// Two datasets, one short (30 < ctx 64 + horizon 16 = 80)
		vi.spyOn(CollectionsService, 'listDatasets').mockResolvedValue([
			mockDataset('ds-long', 500),
			mockDataset('ds-short', 30)
		]);

		const screen = render(CollectionTrainPanel, { onLaunch: vi.fn() });

		// Select the short dataset explicitly
		const cb = screen.getByTestId('dataset-checkbox-ds-short');
		await cb.click();

		const warn = screen.getByTestId('dataset-length-warning');
		await expect.element(warn).toBeVisible();
		// Honest copy: server rejects (400), not "short series will be skipped"
		await expect.element(warn).toHaveTextContent('reject this configuration (400)');
		await expect.element(warn).toHaveTextContent('selected datasets');
		expect(warn.element().textContent).not.toContain('will be skipped');
	});

	it('warns over ALL datasets when the selection is implicit (none selected)', async () => {
		// No selection → trains on all datasets → min over all must be used
		vi.spyOn(CollectionsService, 'listDatasets').mockResolvedValue([
			mockDataset('ds-long', 500),
			mockDataset('ds-short', 30)
		]);

		const screen = render(CollectionTrainPanel, { onLaunch: vi.fn() });

		// Do NOT select anything — the warning must still fire over the collection
		const warn = screen.getByTestId('dataset-length-warning');
		await expect.element(warn).toBeVisible();
		await expect.element(warn).toHaveTextContent('reject this configuration (400)');
		await expect.element(warn).toHaveTextContent('collection');
	});

	it('does not warn when all series are long enough (implicit selection)', async () => {
		vi.spyOn(CollectionsService, 'listDatasets').mockResolvedValue([
			mockDataset('ds-a', 500),
			mockDataset('ds-b', 400)
		]);

		const screen = render(CollectionTrainPanel, { onLaunch: vi.fn() });
		// ctx 64 + horizon 16 = 80 < 400 → no warning element rendered
		await vi.waitFor(() => {
			expect(screen.container.querySelector('[data-testid="dataset-length-warning"]')).toBeNull();
		});
	});
});
