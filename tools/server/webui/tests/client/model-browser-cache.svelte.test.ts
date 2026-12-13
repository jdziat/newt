import { beforeEach, describe, expect, it, vi } from 'vitest';
import { render } from 'vitest-browser-svelte';
import { page } from '@vitest/browser/context';
import ModelBrowserCard from '$lib/components/app/models/ModelBrowser/ModelBrowserCard.svelte';
import ModelBrowserCached from '$lib/components/app/models/ModelBrowser/ModelBrowserCached.svelte';
import { hfStore } from '$lib/stores/huggingface.svelte';
import { HuggingFaceService } from '$lib/services/huggingface';
import type { HFCachedModel, HFModelSearchResult } from '$lib/types';

const repo = 'example/model';
const cached = (id: string): HFCachedModel => ({
	id,
	user: 'example',
	model: 'model',
	tag: 'Q4_K_M',
	size: 0,
	manifest_path: '/cache/manifest.json'
});
const list = vi.spyOn(HuggingFaceService, 'listCached');
beforeEach(() => {
	list.mockReset();
	hfStore.cachedModels = [];
	hfStore.cachedError = null;
	hfStore.loadingCached = false;
	hfStore.downloadResults.clear();
	hfStore.downloading.clear();
	hfStore.repoFiles.clear();
	hfStore.expandedRepo = null;
});

describe('cached model identity and recovery', () => {
	it('keeps other quantizations downloadable and does not infer files from a repo tag', async () => {
		hfStore.cachedModels = [cached(`${repo}:small.gguf`)];
		hfStore.expandedRepo = repo;
		hfStore.repoFiles.set(repo, ['small.gguf', 'large.gguf']);
		render(ModelBrowserCard, {
			model: { id: repo, downloads: 0, likes: 0 } as HFModelSearchResult
		});
		await expect.element(page.getByText('Downloaded', { exact: true })).toBeVisible();
		await expect.element(page.getByRole('button', { name: 'Download', exact: true })).toBeVisible();
		expect(hfStore.isFileDownloaded(repo, 'small.gguf')).toBe(true);
		expect(hfStore.isFileDownloaded(repo, 'large.gguf')).toBe(false);
		hfStore.cachedModels = [cached(`${repo}:Q4_K_M`)];
		expect(hfStore.isFileDownloaded(repo, 'small.gguf')).toBe(false);
		await expect.element(page.getByText('Downloaded', { exact: true })).not.toBeInTheDocument();
	});

	it('shows failed cache lookup instead of empty inventory and recovers on Retry', async () => {
		list.mockRejectedValueOnce(new Error('Cache service unavailable'));
		await hfStore.fetchCached();
		render(ModelBrowserCached);
		await expect.element(page.getByRole('alert')).toHaveTextContent('Cache service unavailable');
		await expect
			.element(page.getByText('No cached models', { exact: true }))
			.not.toBeInTheDocument();
		list.mockResolvedValueOnce([cached(`${repo}:small.gguf`)]);
		await page.getByRole('button', { name: 'Retry', exact: true }).click();
		await expect.element(page.getByText(`${repo}:small.gguf`, { exact: true })).toBeVisible();
		await expect.element(page.getByRole('alert')).not.toBeInTheDocument();
	});

	it('retains prior inventory on failure and ignores a stale overlapping refresh', async () => {
		hfStore.cachedModels = [cached(`${repo}:existing.gguf`)];
		let rejectOld!: (error: Error) => void;
		list.mockImplementationOnce(
			() =>
				new Promise((_resolve, reject) => {
					rejectOld = reject;
				})
		);
		const old = hfStore.fetchCached();
		list.mockResolvedValueOnce([cached(`${repo}:new.gguf`)]);
		await hfStore.fetchCached();
		rejectOld(new Error('Old request failed'));
		await old;
		expect(hfStore.cachedError).toBeNull();
		expect(hfStore.cachedModels[0].id).toBe(`${repo}:new.gguf`);
		list.mockRejectedValueOnce(new Error('Offline'));
		await hfStore.fetchCached();
		expect(hfStore.cachedModels[0].id).toBe(`${repo}:new.gguf`);
		expect(hfStore.cachedError).toBe('Offline');
	});
});
