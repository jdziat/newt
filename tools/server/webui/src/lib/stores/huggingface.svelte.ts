import { SvelteMap, SvelteSet } from 'svelte/reactivity';
import { HuggingFaceService } from '$lib/services/huggingface';
import type {
	HFModelSearchResult,
	HFCachedModel,
	HFPullResponse,
	HFDownloadProgress
} from '$lib/types';

class HuggingFaceStore {
	// Search state
	searchResults = $state<HFModelSearchResult[]>([]);
	searchQuery = $state('');
	searching = $state(false);

	// Cached models
	cachedModels = $state<HFCachedModel[]>([]);
	loadingCached = $state(false);
	cachedError = $state<string | null>(null);
	private cachedRequestId = 0;

	// File listing per repo
	expandedRepo = $state<string | null>(null);
	repoFiles = $state(new SvelteMap<string, string[]>());
	loadingFiles = $state(new SvelteSet<string>());

	// Download state
	downloading = $state(new SvelteMap<string, boolean>());
	downloadResults = $state(new SvelteMap<string, HFPullResponse>());
	error = $state<string | null>(null);

	// Active downloads with progress
	activeDownloads = $state<HFDownloadProgress[]>([]);
	private pollInterval: ReturnType<typeof setInterval> | null = null;

	async search(query: string): Promise<void> {
		if (!query.trim()) {
			this.searchResults = [];
			this.searchQuery = '';
			return;
		}

		this.searchQuery = query;
		this.searching = true;
		this.error = null;

		try {
			this.searchResults = await HuggingFaceService.search(query);
		} catch (e) {
			this.error = e instanceof Error ? e.message : 'Search failed';
			this.searchResults = [];
		} finally {
			this.searching = false;
		}
	}

	async fetchFiles(repoId: string): Promise<void> {
		if (this.repoFiles.has(repoId)) {
			this.expandedRepo = this.expandedRepo === repoId ? null : repoId;
			return;
		}

		this.expandedRepo = repoId;
		this.loadingFiles.add(repoId);

		try {
			const files = await HuggingFaceService.getModelFiles(repoId);
			this.repoFiles.set(repoId, files);
		} catch (e) {
			this.error = e instanceof Error ? e.message : 'Failed to fetch files';
		} finally {
			this.loadingFiles.delete(repoId);
		}
	}

	async download(repoId: string, filename: string): Promise<void> {
		const key = `${repoId}/${filename}`;
		if (this.downloading.get(key)) return;

		this.downloading.set(key, true);
		this.error = null;

		try {
			await HuggingFaceService.pull(repoId, filename);
			// Start polling for progress
			this.startPolling();
		} catch (e) {
			this.error = e instanceof Error ? e.message : 'Download failed';
			this.downloading.set(key, false);
		}
	}

	async fetchCached(): Promise<void> {
		const requestId = ++this.cachedRequestId;
		this.loadingCached = true;
		this.cachedError = null;
		try {
			const models = await HuggingFaceService.listCached();
			if (requestId === this.cachedRequestId) this.cachedModels = models;
		} catch (e) {
			if (requestId === this.cachedRequestId)
				this.cachedError = e instanceof Error ? e.message : 'Could not load cached models';
		} finally {
			if (requestId === this.cachedRequestId) this.loadingCached = false;
		}
	}

	clearSearch(): void {
		this.searchResults = [];
		this.searchQuery = '';
		this.expandedRepo = null;
		this.error = null;
	}

	isFileDownloaded(repoId: string, filename: string): boolean {
		// A repo or quantization tag does not identify a file. Older cache APIs
		// omit the resolved filename, so only an exact filename ID is evidence.
		return this.cachedModels.some((m) => m.id === `${repoId}:${filename}`);
	}

	// -- Download progress polling --

	private startPolling(): void {
		if (this.pollInterval) return;
		this.pollInterval = setInterval(() => this.pollDownloads(), 2000);
		// Immediately fetch once
		this.pollDownloads();
	}

	private stopPolling(): void {
		if (this.pollInterval) {
			clearInterval(this.pollInterval);
			this.pollInterval = null;
		}
	}

	private async pollDownloads(): Promise<void> {
		try {
			this.activeDownloads = await HuggingFaceService.getDownloads();

			// Update downloading state based on active downloads
			for (const dl of this.activeDownloads) {
				const key = `${dl.repo}/${dl.file}`;

				if (dl.status === 'completed') {
					this.downloading.set(key, false);
					this.downloadResults.set(key, {
						status: 'ok',
						model: `${dl.repo}/${dl.file}`,
						repo: dl.repo,
						gguf_file: dl.file,
						local_path: dl.local_path ?? ''
					});
				} else if (dl.status === 'failed' || dl.status === 'cancelled') {
					this.downloading.set(key, false);
				}
			}

			// Stop polling if no active downloads remain
			const hasActive = this.activeDownloads.some((dl) => dl.status === 'downloading');
			if (!hasActive) {
				this.stopPolling();
				// Refresh cached models list
				await this.fetchCached();
			}
		} catch (e) {
			console.warn('Failed to poll downloads:', e);
		}
	}

	async cancelDownload(downloadId: string): Promise<void> {
		try {
			await HuggingFaceService.cancelDownload(downloadId);
			await this.pollDownloads();
		} catch (e) {
			this.error = e instanceof Error ? e.message : 'Failed to cancel download';
		}
	}

	getDownloadProgress(repoId: string, filename: string): HFDownloadProgress | undefined {
		return this.activeDownloads.find(
			(dl) => dl.repo === repoId && dl.file === filename && dl.status === 'downloading'
		);
	}
}

export const hfStore = new HuggingFaceStore();

export function hfSearchResults(): HFModelSearchResult[] {
	return hfStore.searchResults;
}

export function hfCachedModels(): HFCachedModel[] {
	return hfStore.cachedModels;
}

export function hfSearching(): boolean {
	return hfStore.searching;
}

export function hfError(): string | null {
	return hfStore.error;
}
