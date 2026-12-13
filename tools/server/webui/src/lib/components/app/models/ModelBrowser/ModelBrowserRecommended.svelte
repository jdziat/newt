<script lang="ts">
	import { Download, Check, Loader2, Sparkles, TrendingUp } from '@lucide/svelte';
	import Button from '$lib/components/ui/button/button.svelte';
	import { hfStore } from '$lib/stores/huggingface.svelte';
	import { formatFileSize } from '$lib/utils/formatters';
	import {
		RECOMMENDED_MODELS,
		CATEGORY_LABELS,
		CATEGORY_ORDER,
		type RecommendedModel,
	} from '$lib/data/recommended-models';
	import { HuggingFaceService } from '$lib/services/huggingface';
	import type { HFModelSearchResult } from '$lib/types';

	// Group curated models by category
	let grouped = $derived(
		CATEGORY_ORDER.map((cat) => ({
			category: cat,
			label: CATEGORY_LABELS[cat],
			models: RECOMMENDED_MODELS.filter((m) => m.category === cat),
		})).filter((g) => g.models.length > 0)
	);

	// Trending models from HF (fetched on mount)
	let trendingModels = $state<HFModelSearchResult[]>([]);
	let loadingTrending = $state(false);

	async function fetchTrending() {
		loadingTrending = true;
		try {
			trendingModels = await HuggingFaceService.search('', 12);
		} catch {
			// Trending is optional, fail silently
		} finally {
			loadingTrending = false;
		}
	}

	$effect(() => {
		fetchTrending();
	});

	function isDownloading(model: RecommendedModel): boolean {
		return hfStore.downloading.get(`${model.repo}/${model.file}`) ?? false;
	}

	function isDownloaded(model: RecommendedModel): boolean {
		return (
			hfStore.downloadResults.has(`${model.repo}/${model.file}`) ||
			hfStore.isFileDownloaded(model.repo, model.file)
		);
	}

	function downloadModel(model: RecommendedModel) {
		hfStore.download(model.repo, model.file);
	}

	function getProgress(model: RecommendedModel) {
		return hfStore.getDownloadProgress(model.repo, model.file);
	}
</script>

<div class="space-y-8">
	<!-- Curated Models -->
	<div>
		<div class="mb-4 flex items-center gap-2">
			<Sparkles class="h-5 w-5 text-primary" />
			<h2 class="text-lg font-semibold">Recommended Models</h2>
		</div>

		{#each grouped as group}
			<div class="mb-6">
				<h3 class="mb-3 text-sm font-medium text-muted-foreground">{group.label}</h3>
				<div class="grid gap-3 sm:grid-cols-2">
					{#each group.models as model}
						<div class="rounded-lg border bg-card p-4">
							<div class="mb-2 flex items-start justify-between gap-2">
								<div class="min-w-0">
									<h4 class="font-medium">{model.displayName}</h4>
									<p class="text-xs text-muted-foreground">{model.description}</p>
								</div>
								<span class="shrink-0 rounded-full bg-muted px-2 py-0.5 text-xs">
									{formatFileSize(model.sizeBytes)}
								</span>
							</div>

							<div class="flex items-center justify-between">
								<div class="flex flex-wrap gap-1">
									{#each model.tags.slice(0, 3) as tag}
										<span class="rounded-full bg-primary/10 px-2 py-0.5 text-xs text-primary">
											{tag}
										</span>
									{/each}
								</div>

								<div class="shrink-0">
									{#if isDownloaded(model)}
										<span class="flex items-center gap-1 text-xs text-green-600 dark:text-green-400">
											<Check class="h-3.5 w-3.5" />
											Downloaded
										</span>
									{:else if isDownloading(model)}
										{@const progress = getProgress(model)}
										{#if progress && progress.bytes_total > 0}
											<div class="flex items-center gap-2">
												<div class="h-1.5 w-20 overflow-hidden rounded-full bg-muted">
													<div
														class="h-full rounded-full bg-primary transition-all duration-300"
														style="width: {Math.round(progress.progress * 100)}%"
													></div>
												</div>
												<span class="text-xs font-medium">
													{Math.round(progress.progress * 100)}%
												</span>
											</div>
										{:else}
											<Button variant="ghost" size="sm" class="h-7 px-2" disabled>
												<Loader2 class="mr-1 h-3.5 w-3.5 animate-spin" />
											</Button>
										{/if}
									{:else}
										<Button
											variant="outline"
											size="sm"
											class="h-7 px-2"
											onclick={() => downloadModel(model)}
										>
											<Download class="mr-1 h-3.5 w-3.5" />
											Download
										</Button>
									{/if}
								</div>
							</div>
						</div>
					{/each}
				</div>
			</div>
		{/each}
	</div>

	<!-- Trending Models -->
	<div>
		<div class="mb-4 flex items-center gap-2">
			<TrendingUp class="h-5 w-5 text-muted-foreground" />
			<h2 class="text-lg font-semibold">Trending on HuggingFace</h2>
		</div>

		{#if loadingTrending}
			<div class="flex items-center gap-2 py-8 text-sm text-muted-foreground">
				<Loader2 class="h-4 w-4 animate-spin" />
				Loading trending models...
			</div>
		{:else if trendingModels.length > 0}
			<div class="space-y-2">
				{#each trendingModels as model (model.id)}
					<button
						class="flex w-full items-center gap-3 rounded-lg border bg-card p-3 text-left transition-colors hover:bg-accent/30"
						onclick={() => {
							hfStore.fetchFiles(model.id);
						}}
					>
						<div class="min-w-0 flex-1">
							<p class="truncate text-sm font-medium">{model.id}</p>
							{#if model.author}
								<p class="text-xs text-muted-foreground">{model.author}</p>
							{/if}
						</div>
						<span class="text-xs text-muted-foreground">
							{model.downloads.toLocaleString()} downloads
						</span>
					</button>
				{/each}
			</div>
		{:else}
			<p class="py-8 text-center text-sm text-muted-foreground">
				Could not load trending models. Check your internet connection.
			</p>
		{/if}
	</div>
</div>
