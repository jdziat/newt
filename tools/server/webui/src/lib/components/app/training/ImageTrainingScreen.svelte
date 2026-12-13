<script lang="ts">
	import { onMount } from 'svelte';
	import ImageTrainingComparison from './ImageTrainingComparison.svelte';
	import {
		readImageTrainingDraft,
		writeImageTrainingDraft,
		type ImageTrainingDraft
	} from '$lib/services/image-training-draft';
	import { Button } from '$lib/components/ui/button';
	import { DiffusionModelsService } from '$lib/services/diffusion-models';
	import { diffusionModelsStore } from '$lib/stores/diffusion-models.svelte';
	import {
		diffusionTraining as api,
		trainingTerminal,
		prepareTrainingBase,
		watchTrainingSteps,
		latestTrainingTelemetry,
		type ImageTrainingTelemetry,
		EVALUATION_KEY,
		type ImageTrainingBatch,
		type ImageTrainingJob,
		type ImageTrainingRecipe
	} from '$lib/services/diffusion-training';
	let draftReady = $state(false);
	let storageWarning = $state('');
	let batches = $state<ImageTrainingBatch[]>([]);
	let jobs = $state<ImageTrainingJob[]>([]);
	let selectedBatch = $state('');
	let model = $state('');
	let datasetName = $state('');
	let pendingUploadBatch = $state('');
	let purpose = $state('character');
	let uploads = $state<{ name: string; image: string; caption: string }[]>([]);
	let error = $state('');
	let connectionError = $state('');
	let warnings = $state<string[]>([]);
	let busy = $state(false);
	let job = $state<ImageTrainingJob | null>(null);
	let selectedJob = $state('');
	let preflight = $state<Record<string, unknown> | null>(null);
	let outputName = $state('');
	let steps = $state(200);
	let rank = $state(32);
	let alpha = $state(32);
	let learningRate = $state(0.0001);
	let resolution = $state(512);
	let batchSize = $state(1);
	let seed = $state(42);
	let dropout = $state(0.1);
	let warmup = $state<number | undefined>(undefined);
	let checkpointEvery = $state(1);
	let checkpointKeep = $state(5);
	let scope = $state<'official' | 'full' | 'attention'>('official');
	let cacheMode = $state<'fused' | 'taps'>('fused');
	let evaluationPrompt = $state('');
	let evaluationSeed = $state(42);
	let strength = $state(1);
	let artifact = $state('');
	let telemetry = $state<ImageTrainingTelemetry | null>(null);
	let stream: AbortController | null = null;
	let alive = true;
	const models = $derived(
		diffusionModelsStore.imageModels.filter((m) => /krea/i.test(m.architecture))
	);
	const selected = $derived(batches.find((b) => b.id === selectedBatch));
	const running = $derived(job !== null && !trainingTerminal(job.status));
	const latentEncoding = $derived(
		(job?.config?.effective as Record<string, unknown> | undefined)?.latent_encoding
	);
	const artifacts = $derived([
		...new Set([...(job?.checkpoints ?? []), ...(job?.output ? [job.output] : [])])
	]);
	const recipe = (): ImageTrainingRecipe => ({
		batch: selectedBatch,
		base_model: model,
		output_name: outputName,
		steps,
		rank,
		alpha,
		learning_rate: learningRate,
		batch_size: batchSize,
		resolution,
		seed,
		caption_dropout: dropout,
		checkpoint_every_epochs: checkpointEvery,
		checkpoint_keep: checkpointKeep,
		...(warmup === undefined ? {} : { warmup_steps: warmup }),
		scope,
		cache_mode: cacheMode
	});

	function snapshotDraft(): ImageTrainingDraft {
		return {
			recipe: recipe(),
			datasetName,
			purpose: purpose === 'position' ? 'position' : 'character',
			selectedJob,
			evaluationPrompt,
			evaluationSeed,
			strength
		};
	}
	function restoreDraft(draft: ImageTrainingDraft) {
		const r = draft.recipe;
		selectedBatch = r.batch ?? '';
		model = r.base_model ?? '';
		outputName = r.output_name ?? '';
		steps = r.steps ?? steps;
		rank = r.rank ?? rank;
		alpha = r.alpha ?? alpha;
		learningRate = r.learning_rate ?? learningRate;
		resolution = r.resolution ?? resolution;
		batchSize = r.batch_size ?? batchSize;
		seed = r.seed ?? seed;
		dropout = r.caption_dropout ?? dropout;
		warmup = r.warmup_steps;
		checkpointEvery = r.checkpoint_every_epochs ?? checkpointEvery;
		checkpointKeep = r.checkpoint_keep ?? checkpointKeep;
		scope = r.scope ?? scope;
		cacheMode = r.cache_mode ?? cacheMode;
		datasetName = draft.datasetName;
		purpose = draft.purpose;
		selectedJob = draft.selectedJob;
		evaluationPrompt = draft.evaluationPrompt;
		evaluationSeed = draft.evaluationSeed ?? evaluationSeed;
		strength = draft.strength ?? strength;
	}
	$effect(() => {
		if (!draftReady) return;
		const draft = snapshotDraft();
		let saved = false;
		try {
			saved = writeImageTrainingDraft(localStorage, draft);
		} catch {
			/* browser storage can be disabled */
		}
		storageWarning = saved
			? ''
			: 'Browser storage is unavailable or full. Recipe changes will be lost when this page closes.';
	});
	async function run(action: () => Promise<void>) {
		busy = true;
		error = '';
		try {
			await action();
		} catch (e) {
			error = e instanceof Error ? e.message : String(e);
		} finally {
			busy = false;
		}
	}
	async function refresh() {
		const [b, j] = await Promise.all([api.batches(), api.jobs()]);
		batches = b.batches;
		jobs = j.jobs;
		if (selectedBatch && !batches.some((b) => b.id === selectedBatch)) {
			warnings = [
				...warnings,
				'The saved dataset is no longer available on this server. Select another dataset.'
			];
			selectedBatch = '';
		}
	}
	async function selectJob(id: string) {
		selectedJob = id;
		telemetry = null;
		stream?.abort();
		stream = new AbortController();
		if (id)
			void watchTrainingSteps(id, stream.signal, (value) => {
				if (alive && selectedJob === id) telemetry = latestTrainingTelemetry(telemetry, value);
			}).catch(() => {});
		job = null;
		artifact = '';
		try {
			sessionStorage.setItem('llama:image-training-job', id);
		} catch {
			/* history remains available */
		}
		await poll();
	}
	async function poll() {
		const id = selectedJob;
		if (!id) return;
		try {
			const value = await api.job(id);
			if (alive && selectedJob === id) {
				job = value;
				jobs = jobs.map((row) => (row.id === id ? value : row));
				telemetry = latestTrainingTelemetry(telemetry, value.telemetry);
				connectionError = '';
			}
		} catch (e) {
			if (alive && selectedJob === id)
				connectionError = `Unable to refresh this job: ${e instanceof Error ? e.message : e}. Last known state is shown; reconnecting automatically.`;
		}
	}
	onMount(() => {
		alive = true;
		try {
			const saved = readImageTrainingDraft(localStorage);
			if (saved) restoreDraft(saved);
		} catch {
			/* optional storage */
		}
		draftReady = true;
		// The registry may wait for a GPU operation; monitoring must not wait for it.
		void diffusionModelsStore.fetchModels().then(() => {
			if (!alive || diffusionModelsStore.error) return;
			if (model && !models.some((m) => m.id === model)) {
				warnings = [
					...warnings,
					'The saved base model is no longer available on this server. Choose a base model.'
				];
				model = '';
				return;
			}
			if (!model) model = models.find((m) => m.status === 'loaded')?.id ?? models[0]?.id ?? '';
		});
		void run(async () => {
			await refresh();
			let id = selectedJob;
			try {
				id = sessionStorage.getItem('llama:image-training-job') ?? id;
			} catch {
				/* optional */
			}
			if (id) await selectJob(id);
		});
		let timer: ReturnType<typeof setTimeout>;
		const tick = async () => {
			await poll();
			if (alive) timer = setTimeout(tick, 2000);
		};
		timer = setTimeout(tick, 2000);
		return () => {
			alive = false;
			stream?.abort();
			clearTimeout(timer);
		};
	});
	async function filesChanged(event: Event) {
		const input = event.target as HTMLInputElement;
		const files = Array.from(input.files ?? []);
		input.value = '';
		await run(async () => {
			for (const file of files) {
				if (
					!['image/png', 'image/jpeg', 'image/webp', 'image/bmp'].includes(file.type) ||
					file.size > 12 * 1024 * 1024
				)
					throw new Error(`${file.name}: choose a PNG, JPEG, WebP or BMP smaller than 12 MB.`);
				const image = await new Promise<string>((resolve, reject) => {
					const reader = new FileReader();
					reader.onload = () => resolve(String(reader.result));
					reader.onerror = () => reject(new Error(`Cannot read ${file.name}`));
					reader.readAsDataURL(file);
				});
				uploads = [...uploads, { name: file.name, image, caption: '' }];
			}
		});
	}
	async function saveDataset() {
		await run(async () => {
			const created = pendingUploadBatch
				? { id: pendingUploadBatch }
				: await api.createBatch(datasetName);
			pendingUploadBatch = created.id;
			selectedBatch = created.id;
			warnings = [];
			// Upload singly: failures preserve completed items and leave unsent items editable.
			while (uploads.length) {
				const item = uploads[0];
				const result = await api.append(created.id, [{ image: item.image, caption: item.caption }]);
				warnings = [...warnings, ...result.warnings];
				uploads = uploads.slice(1);
			}
			pendingUploadBatch = '';
		});
		await refresh().catch(() => {});
	}
	async function launch(preprocess: boolean) {
		await run(async () => {
			await prepareTrainingBase(model, diffusionModelsStore, () =>
				DiffusionModelsService.unloadLora()
			);
			if (preprocess) preflight = await api.preprocess(recipe());
			else {
				const result = await api.launch(recipe());
				await selectJob(result.id);
				await refresh();
			}
		});
	}
	async function evaluate() {
		await run(async () => {
			if (!job || !artifact) return;
			sessionStorage.setItem(
				EVALUATION_KEY,
				JSON.stringify({
					model: job.base_model,
					adapter: artifact,
					prompt: evaluationPrompt,
					seed: evaluationSeed,
					strength
				})
			);
			window.location.hash = '/images';
		});
	}
</script>

<div class="h-full overflow-y-auto">
	<main class="mx-auto max-w-6xl space-y-6 p-4 md:p-6">
		<header class="flex flex-wrap items-start justify-between gap-3">
			<div>
				<h1 class="pl-10 text-2xl font-semibold">Image LoRA training</h1>
				<p class="text-muted-foreground">
					Prepare a dataset, train an adapter, then evaluate what it learned.
				</p>
			</div>
			<nav class="flex gap-4 text-sm">
				<a href="#/training">Text training</a><a href="#/images">Images</a>
			</nav>
		</header>
		{#if error}<p role="alert" class="rounded-lg border border-destructive p-3 text-destructive">
				{error}
			</p>{/if}
		<p class="text-sm text-muted-foreground" role="status">
			{storageWarning ||
				'Recipe and saved dataset selection are kept in this browser. Images and captions awaiting upload are not saved across reloads.'}
		</p>
		<div class="grid gap-6 lg:grid-cols-2">
			<section class="space-y-4 rounded-xl border bg-card p-5">
				<h2 class="text-lg font-semibold">1. Prepare your dataset</h2>
				<label
					>Training goal<select bind:value={purpose}
						><option value="character">Character identity</option><option value="position"
							>Pose, placement and consistency</option
						></select
					></label
				>
				<p class="text-sm text-muted-foreground">
					{purpose === 'character'
						? 'Use varied views, outfits and backgrounds. Caption the identity consistently, and describe changing details. Keep some images aside for evaluation.'
						: 'Describe pose and spatial relationships explicitly. Include varied layouts and sequences to evaluate both single-image placement and consistency across images.'}
				</p>
				<label
					>Saved dataset<select bind:value={selectedBatch}
						><option value="">Select a dataset</option>{#each batches as b}<option value={b.id}
								>{b.name} · {b.count} images</option
							>{/each}</select
					></label
				>
				{#if selected}<p class="text-sm">
						{selected.count} images · default resolution {selected.resolution_default}. Uploaded
						datasets are immutable here; create a new version to change captions.
					</p>{/if}
				<details>
					<summary class="cursor-pointer font-medium">Create dataset</summary>
					<div class="mt-3 space-y-3">
						<label
							>Dataset name<input
								bind:value={datasetName}
								placeholder="Character — varied poses v1"
							/></label
						>
						<label
							>Training images<input
								type="file"
								multiple
								accept="image/png,image/jpeg,image/webp,image/bmp"
								onchange={filesChanged}
								disabled={busy}
							/></label
						>
						{#each uploads as item, index}<div class="flex gap-3 rounded-lg border p-3">
								<img src={item.image} alt={item.name} class="h-20 w-20 rounded object-contain" />
								<div class="min-w-0 flex-1">
									<label
										>Caption for {item.name}<textarea
											bind:value={item.caption}
											rows="2"
											disabled={busy}
										></textarea></label
									><button
										type="button"
										class="text-sm underline"
										disabled={busy}
										onclick={() => (uploads = uploads.filter((_, i) => i !== index))}>Remove</button
									>
								</div>
							</div>{/each}
						<Button
							disabled={busy ||
								!datasetName.trim() ||
								!uploads.length ||
								uploads.some((i) => !i.caption.trim())}
							onclick={saveDataset}>Save dataset ({uploads.length} images)</Button
						>
						<p class="text-xs text-muted-foreground">
							Review captions before saving. Unsent images remain here after an upload error;
							partial datasets are visible in the saved list.
						</p>
					</div>
				</details>
				{#each warnings as warning}<p role="status" class="text-sm">{warning}</p>{/each}
			</section>
			<section class="space-y-4 rounded-xl border bg-card p-5">
				<h2 class="text-lg font-semibold">2. Configure training</h2>
				<form
					class="space-y-4"
					onsubmit={(e) => {
						e.preventDefault();
						void launch(false);
					}}
				>
					<label
						>Base model<select bind:value={model} required
							><option value="">Select a Krea2 model</option>{#each models as m}<option value={m.id}
									>{m.id}</option
								>{/each}</select
						></label
					>
					{#if diffusionModelsStore.loading}
						<p class="text-sm" role="status">
							Loading available models… A running generation may delay this list.
						</p>
					{:else if diffusionModelsStore.error}
						<p class="text-sm text-destructive" role="alert">{diffusionModelsStore.error}</p>
					{:else if !models.length}<p class="text-sm">
							No Krea2 model found. Add one in <a class="underline" href="#/models">Models</a>, then
							refresh this page.
						</p>{/if}
					<label
						>Adapter name<input
							bind:value={outputName}
							pattern="[a-zA-Z0-9_.-]+"
							required
							placeholder="character-pose-v1"
						/></label
					>
					<div class="grid grid-cols-2 gap-3">
						<label
							>Training steps<input
								type="number"
								min="1"
								step="1"
								bind:value={steps}
								required
							/></label
						><label
							>Learning rate<input
								type="number"
								min="0.00000001"
								max="1"
								step="any"
								bind:value={learningRate}
								required
							/></label
						><label
							>Resolution<input
								type="number"
								min="64"
								max="2048"
								step="16"
								bind:value={resolution}
								required
							/></label
						><label>Rank<input type="number" min="1" step="1" bind:value={rank} required /></label>
					</div>
					<details>
						<summary class="cursor-pointer font-medium">Advanced recipe</summary>
						<div class="mt-3 grid grid-cols-2 gap-3">
							<label
								>Alpha<input
									type="number"
									min="0.000001"
									step="any"
									bind:value={alpha}
									required
								/></label
							><label
								>Batch size<input
									type="number"
									min="1"
									step="1"
									bind:value={batchSize}
									required
								/></label
							>
							<label
								>Seed<input
									type="number"
									min="0"
									max="2147483647"
									step="1"
									bind:value={seed}
									required
								/></label
							><label
								>Caption dropout<input
									type="number"
									min="0"
									max="0.99"
									step="0.01"
									bind:value={dropout}
									required
								/></label
							>
							<label
								>Warmup steps<input
									type="number"
									min="0"
									max={steps}
									step="1"
									bind:value={warmup}
									placeholder="Server default (10%)"
								/></label
							><label
								>Checkpoint every N epochs<input
									type="number"
									min="1"
									step="1"
									bind:value={checkpointEvery}
									required
								/></label
							><label
								>Keep checkpoints (0 keeps all)<input
									type="number"
									min="0"
									step="1"
									bind:value={checkpointKeep}
									required
								/></label
							>
							<label
								>Scope<select bind:value={scope}
									><option value="official">Official targets</option><option value="full"
										>Full targets</option
									><option value="attention">Attention only (experimental)</option></select
								></label
							><label
								>Text cache<select bind:value={cacheMode}
									><option value="fused">Fused</option><option value="taps">Taps</option></select
								></label
							>
						</div>
					</details>
					<p class="text-sm text-muted-foreground">
						These are starting values, not a validated quality recipe. Training and preprocessing
						occupy the GPU. Changing the base model loads it first. Any resident LoRA is cleared
						before preprocessing or training.
					</p>
					<div class="flex flex-wrap gap-3">
						<Button
							type="button"
							variant="outline"
							disabled={busy || !selected?.ready || !model || running}
							onclick={() => launch(true)}>Preprocess dataset</Button
						><Button type="submit" disabled={busy || !selected?.ready || !model || running}
							>{busy ? 'Working…' : 'Start training'}</Button
						>
					</div>
				</form>
				{#if preflight}<details open>
						<summary>Preprocessing result</summary>
						<pre class="max-h-48 overflow-auto text-xs">{JSON.stringify(preflight, null, 2)}</pre>
					</details>{/if}
			</section>
		</div>
		<section class="space-y-4 rounded-xl border bg-card p-5">
			<div class="flex flex-wrap items-center justify-between gap-3">
				<h2 class="text-lg font-semibold">3. Monitor your run</h2>
				<Button variant="outline" disabled={busy} onclick={() => run(refresh)}
					>Refresh history</Button
				>
			</div>
			<label
				>Training run<select value={selectedJob} onchange={(e) => selectJob(e.currentTarget.value)}
					><option value="">Select a run</option>{#each jobs as j}<option value={j.id}
							>{j.output_name} · {job?.id === j.id ? job.status : j.status} · {j.id}</option
						>{/each}</select
				></label
			>
			{#if connectionError}<p role="alert">{connectionError}</p>{/if}
			{#if job}<div aria-live="polite">
					<p class="font-medium">{job.output_name} · {job.status}</p>
					<p>Step {job.step}/{job.total_steps} · epoch {job.epoch}/{job.total_epochs}</p>
					{#if job.preprocess}<p>
							Preparing images {job.preprocess.done}/{job.preprocess.total}
						</p>{/if}<progress class="w-full" max={job.total_steps || 1} value={job.step}
					></progress>
					<p class="text-sm">
						Loss {job.last_loss} · learning rate {job.last_lr}{#if job.eta_seconds >= 0}
							· approximately {Math.ceil(job.eta_seconds / 60)} min remaining{/if}
					</p>
				</div>
				{#if telemetry}<p class="text-sm">
						Gradient norm {telemetry.grad_norm.toPrecision(4)} (step {telemetry.step}) · clipping
						factor {telemetry.clip_coef.toPrecision(4)} · clipped steps {telemetry.clipped_steps}
					</p>{/if}
				{#if job.error}<p role="alert" class="text-destructive">{job.error}</p>{/if}
				{#if running}<Button
						variant="outline"
						disabled={busy}
						onclick={() =>
							run(async () => {
								await api.cancel(job!.id);
								await poll();
							})}>Cancel training</Button
					>{/if}
				<details>
					<summary>Recorded effective configuration</summary>
					<p class="text-xs">
						Image encoding: {typeof latentEncoding === 'string' ? latentEncoding : 'unknown'}
					</p>
					<pre class="max-h-64 overflow-auto text-xs">{JSON.stringify(job.config, null, 2)}</pre>
				</details>
				{#if artifacts.length}<h3 class="font-semibold">4. Evaluate an adapter</h3>
					{#if latentEncoding !== 'qwen-vae-mean-v2'}
						<p
							role="status"
							class="rounded-md border border-amber-500/50 bg-amber-500/10 p-3 text-sm"
						>
							This training run used older or unknown image encoding. Regenerate its training data
							from the original images and retrain with the updated server before evaluating
							quality. You can still compare this checkpoint to investigate a regression.
						</p>
					{/if}
					<p class="text-sm text-muted-foreground">
						A saved checkpoint is not proof of image quality. Compare against the base model with
						the same prompt and seed, and test held-out poses and compositions.
					</p>
					<form
						class="space-y-3"
						onsubmit={(e) => {
							e.preventDefault();
							void evaluate();
						}}
					>
						<label
							>Saved adapter<select bind:value={artifact} required
								><option value="">Choose a checkpoint or final adapter</option
								>{#each artifacts as path}<option value={path}>{path.split('/').pop()}</option
									>{/each}</select
							></label
						><label
							>Evaluation prompt<textarea bind:value={evaluationPrompt} required rows="2"
							></textarea></label
						>
						<div class="grid grid-cols-2 gap-3">
							<label
								>Evaluation seed<input
									type="number"
									min="0"
									max="2147483647"
									step="1"
									bind:value={evaluationSeed}
									required
								/></label
							><label
								>Adapter strength<input
									type="number"
									min="0"
									max="2"
									step="0.05"
									bind:value={strength}
									required
								/></label
							>
						</div>
						<Button type="submit" disabled={busy || running}>Evaluate in Images</Button>
					</form>
					{#key job.id}<ImageTrainingComparison
							{job}
							{artifact}
							prompt={evaluationPrompt}
							seed={evaluationSeed}
							{strength}
							blocked={busy || running}
						/>{/key}
				{/if}
			{:else}<p class="text-sm text-muted-foreground">
					Choose a run to see its server-reported progress. Training keeps running when you leave
					this page.
				</p>{/if}
		</section>
	</main>
</div>

<style>
	label {
		display: flex;
		flex-direction: column;
		gap: 0.35rem;
		font-size: 0.875rem;
	}
	input,
	select,
	textarea {
		width: 100%;
		min-width: 0;
		border: 1px solid var(--border);
		border-radius: 0.375rem;
		padding: 0.5rem;
		background: var(--background);
		color: var(--foreground);
	}
	input[type='file'] {
		font-size: 0.75rem;
	}
</style>
