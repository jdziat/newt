import { beforeEach, describe, expect, it, vi } from 'vitest';
import { render } from 'vitest-browser-svelte';
import { tick } from 'svelte';
import { toast } from 'svelte-sonner';
import { collectionsStore } from '$lib/stores/collections.svelte';
import { CollectionsService } from '$lib/services/collections';
import CollectionDatasetPanel from '$lib/components/app/collections/CollectionDatasetPanel.svelte';
import type { Dataset } from '$lib/types/collections';
vi.mock('svelte-sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }));
const list = vi.spyOn(CollectionsService, 'listDatasets');
const upload = vi.spyOn(CollectionsService, 'uploadDataset');
function deferred<T>() {
	let resolve!: (value: T) => void;
	const promise = new Promise<T>((r) => {
		resolve = r;
	});
	return { promise, resolve };
}
function dataset(id: string, collection_id: string): Dataset {
	return {
		id,
		collection_id,
		n_series: 1,
		n_points: 3,
		stats: {
			n_series: 1,
			n_points: 3,
			n_null: 0,
			length_min: 3,
			length_max: 3,
			length_mean: 3,
			min: 1,
			max: 3
		}
	};
}
async function settle() {
	await tick();
	await new Promise((r) => setTimeout(r, 0));
	await tick();
}
beforeEach(() => {
	vi.clearAllMocks();
	list.mockReset().mockResolvedValue([]);
	upload.mockReset();
	collectionsStore.collections = [
		{ id: 'a', name: 'Collection A' },
		{ id: 'b', name: 'Collection B' }
	];
	collectionsStore.activeId = 'a';
});
describe('dataset request ownership', () => {
	it('ignores an older collection list arriving after the current list', async () => {
		const old = deferred<Dataset[]>();
		list.mockImplementation((id) =>
			id === 'a' ? old.promise : Promise.resolve([dataset('current', 'b')])
		);
		const screen = render(CollectionDatasetPanel);
		await settle();
		expect(list).toHaveBeenCalledTimes(1);
		collectionsStore.activeId = 'b';
		await settle();
		expect(screen.container.querySelector('[data-testid="dataset-row-current"]')).not.toBeNull();
		old.resolve([dataset('stale', 'a')]);
		await settle();
		expect(screen.container.querySelector('[data-testid="dataset-row-current"]')).not.toBeNull();
		expect(screen.container.querySelector('[data-testid="dataset-row-stale"]')).toBeNull();
		expect(list).toHaveBeenCalledTimes(2);
	});
	for (const switchCollection of [false, true]) {
		it(`retains edits made during upload, collection switch=${switchCollection}`, async () => {
			const pending = deferred<Dataset>();
			upload.mockReturnValue(pending.promise);
			const screen = render(CollectionDatasetPanel);
			await settle();
			const original = '{"id":"old","values":[1,2,3]}';
			const newer = '{"id":"new","values":[4,5,6,7]}';
			await screen.getByTestId('jsonl-textarea').fill(original);
			await screen.getByTestId('upload-btn').click();
			expect(upload).toHaveBeenCalledWith('a', original);
			if (switchCollection) collectionsStore.activeId = 'b';
			await screen.getByTestId('jsonl-textarea').fill(newer);
			await settle();
			pending.resolve(dataset('uploaded', 'a'));
			await settle();
			expect((screen.container.querySelector('textarea') as HTMLTextAreaElement).value).toBe(newer);
			expect(toast.success).toHaveBeenCalledWith(
				'Dataset uploaded to Collection A — 1 series, 3 points'
			);
			expect(list.mock.calls.filter(([id]) => id === 'a')).toHaveLength(switchCollection ? 1 : 2);
		});
	}
	it('shows a current list error with retry instead of a false empty state', async () => {
		list.mockRejectedValueOnce(new Error('Dataset storage unavailable'));
		const screen = render(CollectionDatasetPanel);
		await settle();
		expect(screen.container.querySelector('[role="alert"]')?.textContent).toContain(
			'Dataset storage unavailable'
		);
		expect(screen.container.querySelector('[data-testid="datasets-empty"]')).toBeNull();
		list.mockResolvedValue([dataset('recovered', 'a')]);
		await screen.getByRole('button', { name: 'Retry dataset list' }).click();
		await settle();
		expect(screen.container.querySelector('[data-testid="dataset-row-recovered"]')).not.toBeNull();
		expect(screen.container.querySelector('[role="alert"]')).toBeNull();
	});
});
