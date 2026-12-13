import { CollectionsService, CollectionsHttpError } from '$lib/services/collections';
import type { Collection } from '$lib/types/collections';

// ─── Collections Store ────────────────────────────────────────────────────────

/**
 * CollectionsStore - Svelte 5 runes store for Collections CRUD state
 *
 * Single-flight pattern: concurrent refresh() / create() calls are ignored.
 * Maps CollectionsHttpError → friendly error messages for UI display.
 */
class CollectionsStore {
	collections = $state<Collection[]>([]);
	activeId = $state<string | null>(null);
	loading = $state(false);
	error = $state<string | null>(null);
	pendingForecastCollectionId = $state<string | null>(null);

	private _inflight = false;

	/** Reload the collections list from the server. Single-flight guarded. */
	async refresh(): Promise<void> {
		if (this._inflight) return;

		this._inflight = true;
		this.loading = true;
		this.error = null;

		try {
			this.collections = await CollectionsService.listCollections();
		} catch (err) {
			this.error = CollectionsStore._friendlyError(err, 'Failed to load collections');
		} finally {
			this.loading = false;
			this._inflight = false;
		}
	}

	/** Create a new collection and refresh the list on success. */
	async create(name: string, base_model?: string): Promise<string | null> {
		if (this._inflight) return null;

		this._inflight = true;
		this.loading = true;
		this.error = null;

		try {
			const { collection_id } = await CollectionsService.createCollection(name, base_model);
			await CollectionsService.listCollections().then((cols) => {
				this.collections = cols;
			});
			return collection_id;
		} catch (err) {
			this.error = CollectionsStore._friendlyError(err, 'Failed to create collection');
			return null;
		} finally {
			this.loading = false;
			this._inflight = false;
		}
	}

	/** Delete a collection and remove it from the local list. */
	async remove(id: string): Promise<void> {
		this.error = null;

		try {
			await CollectionsService.deleteCollection(id);
			this.collections = this.collections.filter((c) => c.id !== id);
			if (this.activeId === id) this.activeId = null;
		} catch (err) {
			this.error = CollectionsStore._friendlyError(err, 'Failed to delete collection');
		}
	}

	/** Set the active collection ID. */
	select(id: string | null): void {
		this.activeId = id;
	}

	/** Set the pending forecast collection ID (one-shot signal for the forecast page). */
	setPendingForecast(id: string): void {
		this.pendingForecastCollectionId = id;
	}

	/**
	 * Consume the pending forecast collection ID (one-shot).
	 * Returns the ID and resets it to null so subsequent calls return null.
	 */
	consumePendingForecast(): string | null {
		const id = this.pendingForecastCollectionId;
		this.pendingForecastCollectionId = null;
		return id;
	}

	/** Derive the active Collection object from activeId. */
	get activeCollection(): Collection | null {
		return this.collections.find((c) => c.id === this.activeId) ?? null;
	}

	// ── Private helpers ─────────────────────────────────────────────────────────

	private static _friendlyError(err: unknown, fallback: string): string {
		if (err instanceof CollectionsHttpError) {
			if (err.status === 404) return 'Collection not found';
			if (err.status === 409) return 'A collection with that name already exists';
			if (err.status === 400) return `Bad request: ${err.message}`;
			if (err.status === 503) return 'Server busy — please try again shortly';
			return err.message || fallback;
		}
		if (err instanceof Error) return err.message;
		return fallback;
	}
}

// ─── Singleton ────────────────────────────────────────────────────────────────

export const collectionsStore = new CollectionsStore();

// Accessor functions (mirror forecast.svelte.ts pattern)
export const collections = () => collectionsStore.collections;
export const activeCollection = () => collectionsStore.activeCollection;
export const isLoading = () => collectionsStore.loading;
export const collectionsError = () => collectionsStore.error;
export const activeCollectionId = () => collectionsStore.activeId;

// Pending forecast signal accessors (one-shot preselection for the forecast page)
export const setPendingForecast = (id: string) => collectionsStore.setPendingForecast(id);
export const consumePendingForecast = () => collectionsStore.consumePendingForecast();
