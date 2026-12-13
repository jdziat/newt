<script lang="ts" module>
	let comparisonOwner: string | null = null;
</script>

<script lang="ts">
	import { onDestroy } from 'svelte';
	import { Button } from '$lib/components/ui/button';
	import { getJsonHeaders } from '$lib/utils';
	import { diffusionModelsStore } from '$lib/stores/diffusion-models.svelte';
	import { activityStore } from '$lib/stores/generation-activity.svelte';
	import { ImageGenerationService } from '$lib/services/image-generation';
	import { VideoGenerationService } from '$lib/services/video-generation';
	import { GenerationCancelService } from '$lib/services/generation-cancel';
	import {
		diffusionTraining,
		trainingTerminal,
		resolveTrainingModel,
		type ImageTrainingJob
	} from '$lib/services/diffusion-training';
	import {
		makeComparison,
		executeComparison,
		comparisonImages,
		readComparisonResponse,
		type ImageTrainingComparisonRecord
	} from '$lib/services/image-training-comparison';
	import { ImageTrainingComparisonDB as database } from '$lib/services/image-training-comparison-db';
	interface Props {
		job: ImageTrainingJob;
		artifact: string;
		prompt: string;
		seed: number;
		strength: number;
		blocked?: boolean;
	}
	let { job, artifact, prompt, seed, strength, blocked = false }: Props = $props();
	let size = $state('384x640');
	let steps = $state(28);
	let cfgScale = $state(5.5);
	let negativePrompt = $state('');
	let records = $state<ImageTrainingComparisonRecord[]>([]);
	let selectedId = $state('');
	let current = $derived(records.find((row) => row.id === selectedId));
	let running = $state(false);
	let error = $state('');
	let storageError = $state('');
	let phase = $state('');
	let progress = $state('');
	let controller: AbortController | null = null;
	let alive = true;
	let requestActive = false;
	let comparisonStarted = false;
	const disabled = $derived(
		running || blocked || !!activityStore.activeGeneration || !artifact || !prompt.trim()
	);
	$effect(() => {
		const id = job.id;
		void database
			.list(id)
			.then((rows) => {
				if (alive && job.id === id && !comparisonStarted) {
					records = rows;
					selectedId = rows[0]?.id ?? '';
				}
			})
			.catch((e) => {
				if (alive)
					storageError = `Unable to read saved comparisons: ${e instanceof Error ? e.message : String(e)}`;
			});
	});
	onDestroy(() => {
		alive = false;
		controller?.abort(new DOMException('Comparison interrupted', 'AbortError'));
	});
	function update(record: ImageTrainingComparisonRecord) {
		if (!alive) return;
		records = [record, ...records.filter((row) => row.id !== record.id)];
		selectedId = record.id;
		phase = record.status;
	}
	// Shared read services lack signals. Cancellation detaches their pending reads;
	// late settlement cannot resume generation or retain this component's ownership.
	function preflight<T>(read: () => Promise<T>, signal: AbortSignal): Promise<T> {
		signal.throwIfAborted();
		return new Promise((resolve, reject) => {
			const abort = () => reject(signal.reason ?? new DOMException('Aborted', 'AbortError'));
			signal.addEventListener('abort', abort, { once: true });
			Promise.resolve()
				.then(read)
				.then(resolve, reject)
				.finally(() => signal.removeEventListener('abort', abort));
		});
	}
	async function compare() {
		if (disabled || comparisonOwner) return;
		comparisonStarted = true;
		const chosen = {
			job: JSON.parse(JSON.stringify(job)) as ImageTrainingJob,
			artifact,
			prompt,
			seed,
			strength,
			size,
			steps,
			cfgScale,
			negativePrompt
		};
		running = true;
		error = '';
		storageError = '';
		progress = '';
		phase = 'Checking server availability';
		const token = `comparison-${Date.now()}-${Math.random()}`;
		comparisonOwner = token;
		controller = new AbortController();
		let activityStartedAt: number | undefined;
		try {
			// Inspect before a render; backend exclusivity remains authoritative if another client races us.
			const jobs = await preflight(() => diffusionTraining.jobs(), controller.signal);
			if (jobs.jobs.some((value: ImageTrainingJob) => !trainingTerminal(value.status)))
				throw new Error('Training is running. Wait for it to finish before comparing images.');
			// Status and registry can wait behind training's GPU lock: inspect jobs first.
			const [status, video] = await preflight(
				() => Promise.all([ImageGenerationService.getStatus(), VideoGenerationService.getStatus()]),
				controller.signal
			);
			if (status.is_generating || video.is_generating || activityStore.activeGeneration)
				throw new Error('Another generation is running. Wait for it to finish.');
			await preflight(() => diffusionModelsStore.fetchModels(), controller.signal);
			controller.signal.throwIfAborted();
			if (diffusionModelsStore.error) throw new Error(diffusionModelsStore.error);
			const model = resolveTrainingModel(diffusionModelsStore.imageModels, chosen.job.base_model);
			const adapter = resolveTrainingModel(diffusionModelsStore.loraModels, chosen.artifact);
			if (!model || !adapter)
				throw new Error(
					'The selected base model or checkpoint is no longer registered. Refresh the run and select an available checkpoint.'
				);
			const record = makeComparison({
				model: model.id,
				checkpoint: adapter.id,
				checkpointPath: adapter.path,
				jobId: chosen.job.id,
				prompt: chosen.prompt,
				seed: chosen.seed,
				strength: chosen.strength,
				size: chosen.size,
				steps: chosen.steps,
				cfgScale: chosen.cfgScale,
				negativePrompt: chosen.negativePrompt,
				trainingConfig: chosen.job.config
			});
			if (activityStore.activeGeneration)
				throw new Error('Another generation started while preparing this comparison.');
			activityStartedAt = Date.now();
			activityStore.setActive('image', `Comparison: ${chosen.prompt}`, {
				startedAt: activityStartedAt
			});
			await executeComparison(record, {
				signal: controller.signal,
				update,
				save: async (row) => {
					try {
						await database.save(row);
					} catch (e) {
						storageError = `Comparison could not be saved in this browser: ${e instanceof Error ? e.message : String(e)}. Download any visible results before leaving.`;
						throw e;
					}
				},
				progress: (arm, event) => {
					if (alive)
						progress = `${arm === 'base' ? 'Base model' : 'Checkpoint'}: step ${event.step}/${event.total_steps}`;
					activityStore.updateImageProgress(event);
				},
				render: async (request, signal, onProgress) => {
					requestActive = true;
					try {
						// Explicit null clears any resident adapter. Persist this exact wire object before sending it.
						const response = await fetch(new URL('./v1/images/generations', window.location.href), {
							method: 'POST',
							headers: getJsonHeaders(),
							body: JSON.stringify(request),
							signal
						});
						return await readComparisonResponse(response, onProgress);
					} finally {
						requestActive = false;
					}
				}
			});
		} catch (e) {
			if (alive) error = e instanceof Error ? e.message : String(e);
		} finally {
			if (comparisonOwner === token) comparisonOwner = null;
			if (
				activityStartedAt !== undefined &&
				activityStore.activeGeneration?.startedAt === activityStartedAt
			)
				activityStore.clearActive();
			if (alive) {
				running = false;
				phase = '';
				progress = '';
			}
			controller = null;
		}
	}
	async function stop() {
		const wasActive = requestActive;
		// Abort immediately so a finishing base request cannot advance to the checkpoint.
		controller?.abort(new DOMException('Comparison stopped', 'AbortError'));
		try {
			if (wasActive) await GenerationCancelService.cancelImage();
		} catch (e) {
			error = e instanceof Error ? e.message : String(e);
		}
	}
	function download(name: string, data: Blob) {
		const url = URL.createObjectURL(data);
		const a = document.createElement('a');
		a.href = url;
		a.download = name;
		a.click();
		setTimeout(() => URL.revokeObjectURL(url), 1000);
	}
	async function remove(id: string) {
		try {
			await database.remove(id);
			records = records.filter((row) => row.id !== id);
			selectedId = records[0]?.id ?? '';
		} catch (e) {
			storageError = e instanceof Error ? e.message : String(e);
		}
	}
</script>

<section class="mt-5 space-y-4 rounded-lg border p-4" aria-label="Checkpoint comparison">
	<h3 class="font-semibold">Compare with the base model</h3>
	<p class="text-sm text-muted-foreground">
		Uses the evaluation prompt, seed, checkpoint and strength above. Two images run one after
		another with the same settings. Review identity, pose, placement and artifacts yourself;
		completion is not a quality score.
	</p>
	<form
		class="space-y-3"
		onsubmit={(e) => {
			e.preventDefault();
			void compare();
		}}
	>
		<div class="grid gap-3 sm:grid-cols-3">
			<label
				>Comparison size<input
					bind:value={size}
					pattern="[0-9]+x[0-9]+"
					required
					disabled={running}
				/></label
			>
			<label
				>Comparison steps<input
					type="number"
					min="1"
					max="150"
					step="1"
					bind:value={steps}
					required
					disabled={running}
				/></label
			>
			<label
				>Comparison guidance<input
					type="number"
					min="0.01"
					max="30"
					step="any"
					bind:value={cfgScale}
					required
					disabled={running}
				/></label
			>
		</div>
		<label>Comparison negative prompt<input bind:value={negativePrompt} disabled={running} /></label
		>
		<div class="flex flex-wrap gap-2">
			<Button type="submit" {disabled}>Compare base and checkpoint</Button>{#if running}<Button
					type="button"
					variant="outline"
					onclick={stop}>Stop comparison</Button
				>{/if}
		</div>
	</form>
	{#if running}<p role="status" class="text-sm">{progress || phase}</p>{/if}
	{#if error}<p role="alert" class="text-sm text-destructive">{error}</p>{/if}
	{#if storageError}<p role="alert" class="text-sm text-destructive">{storageError}</p>{/if}
	{#if records.length}
		<label
			>Saved comparisons<select bind:value={selectedId} disabled={running}
				>{#each records as record (record.id)}<option value={record.id}
						>{new Date(record.created).toLocaleString()} · {record.status} · {record.adapter.request
							.lora?.name}</option
					>{/each}</select
			></label
		>
	{/if}
	{#if current}
		<p class="text-sm">
			Status: {current.status} · seed {current.base.request.seed} · {current.base.request.size} · {current
				.base.request.steps} steps · guidance {current.base.request.cfg_scale} · strength {current
				.adapter.request.lora?.scale}
		</p>
		<p class="text-sm break-words">{current.base.request.prompt}</p>
		{#if current.error}<p role="alert" class="text-sm text-destructive">{current.error}</p>{/if}
		<div class="grid gap-4 md:grid-cols-2">
			{#each ['base', 'adapter'] as arm}
				{@const value = arm === 'base' ? current.base : current.adapter}
				<figure class="min-w-0 space-y-2">
					<figcaption class="font-medium">
						{arm === 'base' ? 'Base model — no adapter' : 'Selected checkpoint'}
					</figcaption>
					{#each comparisonImages(value) as image, index}<img
							class="h-auto w-full rounded border"
							src="data:image/png;base64,{image}"
							alt="{arm === 'base'
								? 'Base model'
								: 'Selected checkpoint'} comparison result {index + 1}"
						/>{/each}
					{#if !comparisonImages(value).length}<p class="text-sm text-muted-foreground">
							{value.error || 'No image saved for this side yet.'}
						</p>{/if}
				</figure>{/each}
		</div>
		<details>
			<summary>Exact requests and training provenance</summary>
			<pre class="max-h-64 overflow-auto text-xs">{JSON.stringify(
					{
						id: current.id,
						job: current.jobId,
						checkpoint: current.checkpointPath,
						training: current.trainingConfig,
						base: current.base.request,
						adapter: current.adapter.request
					},
					null,
					2
				)}</pre>
		</details>
		<div class="flex flex-wrap gap-2">
			<Button
				variant="outline"
				onclick={() =>
					download(
						`${current!.id}.json`,
						new Blob([JSON.stringify(current, null, 2)], { type: 'application/json' })
					)}>Download comparison</Button
			><Button variant="outline" disabled={running} onclick={() => remove(current!.id)}
				>Delete saved comparison</Button
			>
		</div>
		<p class="text-xs text-muted-foreground">
			Images and exact requests are saved in this browser, including a successful first image if the
			second fails. Leaving during a render does not resume it automatically.
		</p>
	{/if}
</section>

<style>
	label {
		display: flex;
		flex-direction: column;
		gap: 0.35rem;
		font-size: 0.875rem;
		min-width: 0;
	}
	input,
	select {
		width: 100%;
		min-width: 0;
		border: 1px solid var(--border);
		border-radius: 0.375rem;
		padding: 0.5rem;
		background: var(--background);
		color: var(--foreground);
	}
</style>
