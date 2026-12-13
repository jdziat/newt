import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render } from 'vitest-browser-svelte';
import { collectionsStore } from '$lib/stores/collections.svelte';
import CollectionsSidebar from '$lib/components/app/collections/CollectionsSidebar/CollectionsSidebar.svelte';

// Mock onMount so it doesn't actually call refresh() hitting the network
vi.mock('svelte', async (importOriginal) => {
	const original = await importOriginal<typeof import('svelte')>();
	return {
		...original,
		onMount: (fn: () => void) => {
			// no-op in tests — avoids live network calls
			return fn;
		}
	};
});

// Patch the store before each test
beforeEach(() => {
	collectionsStore.collections = [];
	collectionsStore.activeId = null;
	collectionsStore.loading = false;
	collectionsStore.error = null;

	// Silence actual HTTP calls
	vi.spyOn(collectionsStore, 'refresh').mockResolvedValue(undefined);
	vi.spyOn(collectionsStore, 'create').mockImplementation(async (name: string) => {
		collectionsStore.collections = [
			...collectionsStore.collections,
			{ id: 'col-1', name, created_at: Date.now() / 1000 }
		];
		return 'col-1';
	});
	vi.spyOn(collectionsStore, 'remove').mockImplementation(async (id: string) => {
		collectionsStore.collections = collectionsStore.collections.filter((c) => c.id !== id);
	});
});

describe('CollectionsSidebar', () => {
	it('renders without throwing', () => {
		expect(() => render(CollectionsSidebar)).not.toThrow();
	});

	it('shows the Collections heading', async () => {
		const screen = render(CollectionsSidebar);
		const heading = screen.getByText('Collections');
		expect(heading).toBeTruthy();
	});

	it('shows the New Collection button', async () => {
		const screen = render(CollectionsSidebar);
		const btn = screen.getByTestId('new-collection-btn');
		expect(btn).toBeTruthy();
	});

	it('shows empty state when no collections', async () => {
		const screen = render(CollectionsSidebar);
		const empty = screen.getByText(/No collections yet/i);
		expect(empty).toBeTruthy();
	});

	it('renders collection list when collections exist', async () => {
		collectionsStore.collections = [
			{ id: 'col-a', name: 'My Dataset', created_at: 1000 },
			{ id: 'col-b', name: 'Another Set', created_at: 2000 }
		];
		const screen = render(CollectionsSidebar);
		const item1 = screen.getByTestId('collection-item-col-a');
		const item2 = screen.getByTestId('collection-item-col-b');
		expect(item1).toBeTruthy();
		expect(item2).toBeTruthy();
	});

	it('calls collectionsStore.create when Create is triggered with a name', async () => {
		const spy = collectionsStore.create as ReturnType<typeof vi.fn>;
		const screen = render(CollectionsSidebar);
		// Open the dialog
		const newBtn = screen.getByTestId('new-collection-btn');
		await newBtn.click();

		// Fill in the name
		const input = screen.getByTestId('new-collection-name-input');
		await input.fill('Test Collection');

		// Confirm create
		const confirmBtn = screen.getByTestId('create-collection-confirm-btn');
		await confirmBtn.click();

		expect(spy).toHaveBeenCalledWith('Test Collection');
	});

	it('calls collectionsStore.select when a collection row is clicked', async () => {
		collectionsStore.collections = [{ id: 'col-a', name: 'Alpha', created_at: 1000 }];
		const selectSpy = vi.spyOn(collectionsStore, 'select');
		const screen = render(CollectionsSidebar);

		const row = screen.getByTestId('collection-item-col-a');
		await row.click();

		expect(selectSpy).toHaveBeenCalledWith('col-a');
	});

	it('opens delete dialog when delete button is clicked', async () => {
		collectionsStore.collections = [{ id: 'col-a', name: 'Alpha', created_at: 1000 }];
		const screen = render(CollectionsSidebar);

		const deleteBtn = screen.getByTestId('delete-collection-btn-col-a');
		await deleteBtn.click();

		// After clicking delete btn, the confirm button in the alert dialog should appear
		const confirmBtn = screen.getByTestId('delete-confirm-btn');
		expect(confirmBtn).toBeTruthy();
	});

	it('calls collectionsStore.remove when delete is confirmed', async () => {
		collectionsStore.collections = [{ id: 'col-a', name: 'Alpha', created_at: 1000 }];
		const removeSpy = collectionsStore.remove as ReturnType<typeof vi.fn>;
		const screen = render(CollectionsSidebar);

		// Open the delete dialog
		const deleteBtn = screen.getByTestId('delete-collection-btn-col-a');
		await deleteBtn.click();

		// Confirm deletion
		const confirmBtn = screen.getByTestId('delete-confirm-btn');
		await confirmBtn.click();

		expect(removeSpy).toHaveBeenCalledWith('col-a');
	});
});
