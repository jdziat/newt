<script lang="ts">
	import { onDestroy } from 'svelte';
	import { Loader2, Play } from '@lucide/svelte';
	import { toast } from 'svelte-sonner';
	import { Switch } from '$lib/components/ui/switch';
	import { Button } from '$lib/components/ui/button';
	import { activeCollection } from '$lib/stores/collections.svelte';
	import { CollectionsService, CollectionsHttpError } from '$lib/services/collections';
	import type { CollectionTrainRequest, Dataset } from '$lib/types/collections';

	interface Props {
		/** Called with the new job_id after a successful 202 response. */
		onLaunch: (collectionId: string, jobId: string) => void;
	}
	let { onLaunch }: Props = $props();

	let active = $derived(activeCollection());

	// ── Training hyperparameters ─────────────────────────────────────────────────
	let contextLength = $state(64);
	let horizon = $state(16);
	let epochs = $state(10);
	let lr = $state(5e-4);
	let eps = $state(1e-2);
	let holdoutFraction = $state(0.1);
	let crossLearning = $state(false);

	// ── Dataset selector ─────────────────────────────────────────────────────────
	let datasets = $state<Dataset[]>([]);
	let selectedDatasetIds = $state<string[]>([]);
	let loadingDatasets = $state(false);
	let datasetError = $state('');
	let loadedCollectionId = $state<string | null>(null);
	let datasetRequestId = 0;
	onDestroy(() => {
		datasetRequestId++;
	});

	$effect(() => {
		const id = active?.id;
		datasetRequestId++;
		selectedDatasetIds = [];
		datasets = [];
		loadedCollectionId = null;
		datasetError = '';
		loadingDatasets = false;
		if (id) void loadDatasets(id);
	});

	async function loadDatasets(collectionId: string) {
		const requestId = ++datasetRequestId;
		const current = () => requestId === datasetRequestId && active?.id === collectionId;
		loadingDatasets = true;
		datasetError = '';
		loadedCollectionId = null;
		try {
			const result = await CollectionsService.listDatasets(collectionId);
			if (current()) {
				datasets = result;
				loadedCollectionId = collectionId;
				selectedDatasetIds = selectedDatasetIds.filter((id) =>
					result.some((dataset) => dataset.id === id)
				);
			}
		} catch (error) {
			if (current())
				datasetError = error instanceof Error ? error.message : 'Could not load datasets';
		} finally {
			if (current()) loadingDatasets = false;
		}
	}

	function toggleDataset(id: string) {
		if (selectedDatasetIds.includes(id)) {
			selectedDatasetIds = selectedDatasetIds.filter((d) => d !== id);
		} else {
			selectedDatasetIds = [...selectedDatasetIds, id];
		}
	}

	// ── Backend caps (mirror server 400 rules) ───────────────────────────────────
	const CAPS = {
		context_length: { min: 1, max: 8192 },
		horizon: { min: 1, max: 1024 },
		epochs: { min: 1, max: 1000 },
		holdout_fraction: { min: 0, max: 0.5 }
	} as const;

	// ── Client-side validation ───────────────────────────────────────────────────
	let validationErrors = $derived.by((): string[] => {
		const errs: string[] = [];
		if (
			!Number.isFinite(contextLength) ||
			contextLength < CAPS.context_length.min ||
			contextLength > CAPS.context_length.max
		) {
			errs.push(
				`Context length must be between ${CAPS.context_length.min} and ${CAPS.context_length.max}`
			);
		}
		if (!Number.isFinite(horizon) || horizon < CAPS.horizon.min || horizon > CAPS.horizon.max) {
			errs.push(`Horizon must be between ${CAPS.horizon.min} and ${CAPS.horizon.max}`);
		}
		if (!Number.isFinite(epochs) || epochs < CAPS.epochs.min || epochs > CAPS.epochs.max) {
			errs.push(`Epochs must be between ${CAPS.epochs.min} and ${CAPS.epochs.max}`);
		}
		if (!Number.isFinite(lr) || lr <= 0 || lr > 1) errs.push('Learning rate must be in (0, 1]');
		if (!Number.isFinite(eps) || eps <= 0 || eps > 1) errs.push('Epsilon must be in (0, 1]');
		if (
			!Number.isFinite(holdoutFraction) ||
			holdoutFraction < CAPS.holdout_fraction.min ||
			holdoutFraction > CAPS.holdout_fraction.max
		) {
			errs.push(`Holdout fraction must be between 0 and 0.5`);
		}
		return errs;
	});

	// ── Dataset length warning ───────────────────────────────────────────────────
	/**
	 * Non-blocking warning: the chosen datasets are too short for context+horizon.
	 * When no datasets are explicitly selected the request trains on ALL datasets
	 * in the collection, so the min is computed over all of them in that case.
	 * The server rejects (400) a configuration where context_length + horizon
	 * exceeds the shortest series — this warns the user before they hit that.
	 */
	let datasetLengthWarning = $derived.by((): string | null => {
		const consideredDatasets =
			selectedDatasetIds.length > 0
				? datasets.filter((d) => selectedDatasetIds.includes(d.id))
				: datasets;
		if (consideredDatasets.length === 0) return null;
		const minLength = Math.min(...consideredDatasets.map((d) => d.stats.length_min));
		const required = contextLength + horizon;
		if (required > minLength) {
			const scope = selectedDatasetIds.length > 0 ? 'selected datasets' : 'collection';
			return `Warning: context_length + horizon (${required}) exceeds the shortest series length (${minLength}) in the ${scope}. The server will reject this configuration (400).`;
		}
		return null;
	});

	// ── Launch ───────────────────────────────────────────────────────────────────
	let launching = $state(false);

	let canLaunch = $derived(
		!!active &&
			loadedCollectionId === active.id &&
			!loadingDatasets &&
			!datasetError &&
			datasets.length > 0 &&
			!launching &&
			validationErrors.length === 0
	);

	async function handleLaunch() {
		if (!canLaunch) return;
		const id = active!.id;

		const body: CollectionTrainRequest = {
			context_length: contextLength,
			horizon,
			epochs,
			lr,
			eps,
			holdout_fraction: holdoutFraction,
			cross_learning: crossLearning || undefined,
			dataset_ids: selectedDatasetIds.length > 0 ? selectedDatasetIds : undefined
		};

		launching = true;
		try {
			const { job_id } = await CollectionsService.train(id, body);
			toast.success(`Training job started — ${job_id.slice(0, 8)}…`);
			onLaunch(id, job_id);
		} catch (err) {
			if (err instanceof CollectionsHttpError && err.status === 409) {
				toast.error('A training job is already running for this collection');
			} else {
				const msg = err instanceof Error ? err.message : 'Failed to start training';
				toast.error(msg);
			}
		} finally {
			launching = false;
		}
	}
</script>

<div class="flex flex-col gap-6" data-testid="collection-train-panel">
	<!-- ── Hyperparameters card ─────────────────────────────────────────────── -->
	<div class="rounded-lg border bg-card p-4">
		<p class="mb-3 text-sm font-semibold">Hyperparameters</p>

		<div class="flex flex-col gap-3">
			<!-- context_length -->
			<div class="flex items-center gap-2">
				<label class="w-32 shrink-0 text-xs text-muted-foreground" for="ctx-len">
					Context length
				</label>
				<input
					id="ctx-len"
					type="number"
					min={CAPS.context_length.min}
					max={CAPS.context_length.max}
					step="1"
					class="w-28 rounded-md border bg-background px-2 py-1 font-mono text-xs focus:ring-1 focus:ring-ring focus:outline-none"
					bind:value={contextLength}
					data-testid="input-context-length"
				/>
				<span class="text-[10px] text-muted-foreground"
					>{CAPS.context_length.min}–{CAPS.context_length.max}</span
				>
			</div>

			<!-- horizon -->
			<div class="flex items-center gap-2">
				<label class="w-32 shrink-0 text-xs text-muted-foreground" for="horizon"> Horizon </label>
				<input
					id="horizon"
					type="number"
					min={CAPS.horizon.min}
					max={CAPS.horizon.max}
					step="1"
					class="w-28 rounded-md border bg-background px-2 py-1 font-mono text-xs focus:ring-1 focus:ring-ring focus:outline-none"
					bind:value={horizon}
					data-testid="input-horizon"
				/>
				<span class="text-[10px] text-muted-foreground">{CAPS.horizon.min}–{CAPS.horizon.max}</span>
			</div>

			<!-- epochs -->
			<div class="flex items-center gap-2">
				<label class="w-32 shrink-0 text-xs text-muted-foreground" for="epochs"> Epochs </label>
				<input
					id="epochs"
					type="number"
					min={CAPS.epochs.min}
					max={CAPS.epochs.max}
					step="1"
					class="w-28 rounded-md border bg-background px-2 py-1 font-mono text-xs focus:ring-1 focus:ring-ring focus:outline-none"
					bind:value={epochs}
					data-testid="input-epochs"
				/>
				<span class="text-[10px] text-muted-foreground">{CAPS.epochs.min}–{CAPS.epochs.max}</span>
			</div>

			<hr class="border-border/50" />

			<!-- lr -->
			<div class="flex items-center gap-2">
				<label class="w-32 shrink-0 text-xs text-muted-foreground" for="lr"> Learning rate </label>
				<input
					id="lr"
					type="number"
					min="0"
					max="1"
					step="any"
					class="w-28 rounded-md border bg-background px-2 py-1 font-mono text-xs focus:ring-1 focus:ring-ring focus:outline-none"
					bind:value={lr}
					data-testid="input-lr"
				/>
				<span class="text-[10px] text-muted-foreground">default 5e-4</span>
			</div>

			<!-- eps -->
			<div class="flex items-center gap-2">
				<label class="w-32 shrink-0 text-xs text-muted-foreground" for="eps">
					Epsilon (Adam)
				</label>
				<input
					id="eps"
					type="number"
					min="0"
					max="1"
					step="any"
					class="w-28 rounded-md border bg-background px-2 py-1 font-mono text-xs focus:ring-1 focus:ring-ring focus:outline-none"
					bind:value={eps}
					data-testid="input-eps"
				/>
				<span class="text-[10px] text-muted-foreground">default 1e-2</span>
			</div>

			<!-- holdout_fraction -->
			<div class="flex items-center gap-2">
				<label class="w-32 shrink-0 text-xs text-muted-foreground" for="holdout-fraction">
					Holdout fraction
				</label>
				<input
					id="holdout-fraction"
					type="number"
					min={CAPS.holdout_fraction.min}
					max={CAPS.holdout_fraction.max}
					step="0.01"
					class="w-28 rounded-md border bg-background px-2 py-1 font-mono text-xs focus:ring-1 focus:ring-ring focus:outline-none"
					bind:value={holdoutFraction}
					data-testid="input-holdout-fraction"
				/>
				<span class="text-[10px] text-muted-foreground">0–0.5, default 0.1</span>
			</div>

			<hr class="border-border/50" />

			<!-- cross_learning -->
			<div class="flex items-center gap-3">
				<label class="w-32 shrink-0 text-xs text-muted-foreground" for="cross-learning">
					Cross-learning
				</label>
				<Switch
					id="cross-learning"
					bind:checked={crossLearning}
					data-testid="switch-cross-learning"
				/>
				<p class="text-[10px] text-muted-foreground">
					Let series in this collection attend to each other (cross-series)
				</p>
			</div>
		</div>
	</div>

	<!-- ── Dataset selector card ────────────────────────────────────────────── -->
	{#if datasetError}
		<div role="alert" class="rounded-lg border border-destructive/30 bg-destructive/5 p-3 text-sm">
			<p>{datasetError}</p>
			<Button variant="outline" size="sm" onclick={() => active && loadDatasets(active.id)}
				>Retry datasets</Button
			>
		</div>
	{:else if loadingDatasets}
		<div class="text-xs text-muted-foreground" data-testid="datasets-loading">
			Loading datasets…
		</div>
	{:else if datasets.length > 0}
		<div class="rounded-lg border bg-card p-4">
			<p class="mb-1 text-sm font-semibold">Datasets</p>
			<p class="mb-3 text-xs text-muted-foreground">
				Leave all unchecked to train on every dataset in this collection.
			</p>

			<div class="flex flex-col gap-1.5" data-testid="dataset-selector">
				{#each datasets as ds (ds.id)}
					<label class="flex cursor-pointer items-center gap-2 text-xs">
						<input
							type="checkbox"
							class="accent-primary"
							checked={selectedDatasetIds.includes(ds.id)}
							onchange={() => toggleDataset(ds.id)}
							data-testid="dataset-checkbox-{ds.id}"
						/>
						<span class="font-mono text-[11px] text-muted-foreground">{ds.id.slice(0, 8)}…</span>
						<span class="text-muted-foreground">
							{ds.n_series} series · {ds.n_points.toLocaleString()} pts
						</span>
					</label>
				{/each}
			</div>

			<!-- Dataset length warning (non-blocking) -->
			{#if datasetLengthWarning}
				<div
					class="mt-2 rounded-md border border-amber-400/40 bg-amber-50/50 px-3 py-2 text-[11px] text-amber-700 dark:bg-amber-950/20 dark:text-amber-400"
					data-testid="dataset-length-warning"
				>
					{datasetLengthWarning}
				</div>
			{/if}
		</div>
	{:else if loadedCollectionId}
		<p class="text-sm text-muted-foreground">
			No datasets yet. Open Datasets and upload a dataset before training.
		</p>
	{/if}

	<!-- ── Validation errors + launch button ────────────────────────────────── -->
	<div class="flex flex-col gap-2">
		{#if validationErrors.length > 0}
			<div
				class="rounded-md border border-destructive/30 bg-destructive/5 px-3 py-2 text-xs text-destructive"
				data-testid="validation-errors"
			>
				<ul class="space-y-0.5">
					{#each validationErrors as err (err)}
						<li>• {err}</li>
					{/each}
				</ul>
			</div>
		{/if}

		<Button
			size="sm"
			onclick={handleLaunch}
			disabled={!canLaunch}
			class="w-full"
			data-testid="train-launch-btn"
		>
			{#if launching}
				<Loader2 class="mr-1.5 h-3.5 w-3.5 animate-spin" />
				Launching…
			{:else}
				<Play class="mr-1.5 h-3.5 w-3.5" />
				Train
			{/if}
		</Button>

		{#if !active}
			<p class="text-center text-xs text-muted-foreground">Select a collection first.</p>
		{/if}
	</div>
</div>
