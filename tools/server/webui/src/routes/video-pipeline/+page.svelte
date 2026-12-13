<svelte:head><title>Video Pipeline · Newt</title></svelte:head>
<script lang="ts">
	import { onMount } from 'svelte';
	import LazyThumbnail from '$lib/components/app/misc/LazyThumbnail.svelte';
	import LazyVideo from '$lib/components/app/misc/LazyVideo.svelte';
	import Button from '$lib/components/ui/button/button.svelte';
	import Input from '$lib/components/ui/input/input.svelte';
	import Textarea from '$lib/components/ui/textarea/textarea.svelte';
	import Label from '$lib/components/ui/label/label.svelte';
	import { VideoPipelineService, type VideoPipeline, type VideoPipelineShot, type VideoPipelineCheckpoint, type VideoPipelineSettings } from '$lib/services/video-pipeline';
	import { diffusionModelsStore } from '$lib/stores/diffusion-models.svelte';
	import { modelsStore } from '$lib/stores/models.svelte';

	type ReferenceUpload = { label: string; image_b64: string; preview: string };
	type RenderProgress = { current_step: number; total_steps: number; fraction: number; phase: string; eta_seconds?: number; generating: boolean };
	const PIPELINE_STORAGE_KEY = 'llama.video-pipeline.active';

	let description = $state('');
	let duration = $state(10);
	let fps = $state(24);
	let pipeline = $state<VideoPipeline | null>(null);
	let busy = $state(false);
	let error = $state('');
	let references = $state<ReferenceUpload[]>([]);
	let eventSource = $state<EventSource | null>(null);
	let progress = $state<VideoPipeline['progress'] | null>(null);
	let pollTimer = $state<ReturnType<typeof setInterval> | null>(null);
	let selectedShot = $state(0);
	let renderProgress = $state<RenderProgress | null>(null);
	let checkpointProgress = $state<RenderProgress | null>(null);
	let referenceInput = $state<HTMLInputElement | null>(null);
	// Model pins for the open pipeline. Kept in local state and saved on change so
	// the selects stay responsive and the server remains the source of truth.
	let settings = $state<VideoPipelineSettings>({ chat_model: '', model: '', image_lora: '', video_model: '', video_lora: '' });
	let settingsNotice = $state('');
	let savingSettings = $state(false);
	let revisionMessage = $state('');
	let revising = $state(false);

	const statusOrder = ['draft', 'planned', 'checkpointing', 'awaiting_approval', 'rendering', 'complete'] as const;
	const activeStage = $derived(pipeline ? Math.max(0, statusOrder.indexOf(pipeline.status as typeof statusOrder[number])) : 0);
	const shotsWithCheckpoints = $derived((pipeline?.shots ?? []).map((shot, index) => ({
		shot,
		index,
		checkpoints: (pipeline?.checkpoints ?? []).filter((checkpoint) => checkpoint.shot_index === index)
	})));
	const approvedCount = $derived((pipeline?.checkpoints ?? []).filter((checkpoint) => checkpoint.approval === 'approved').length);
	const nextApprovalCheckpoint = $derived((pipeline?.checkpoints ?? []).find((checkpoint) => checkpoint.approval !== 'approved') ?? null);
	const readyCount = $derived((pipeline?.checkpoints ?? []).filter((checkpoint) => checkpoint.status === 'ready').length);
	const timelineRendering = $derived(pipeline?.status === 'rendering' || pipeline?.progress?.stage === 'rendering');
	const renderDisabled = $derived(!pipeline || !pipeline.checkpoints.length || pipeline.checkpoints.some((checkpoint) => checkpoint.approval !== 'approved') || busy || timelineRendering);
	// A pipeline takes references through the EDIT route, which a text-to-image
	// model has no path for. Only offer checkpoint models that can actually edit.
	// Qwen/Flux edit models advertise `edit`; Krea-2 advertises text-to-image
	// and gains reference editing only after an in-context identity LoRA merge.
	// Keep both classes available, while the separate LoRA picker makes the
	// required adapter explicit.
	const checkpointModels = $derived(diffusionModelsStore.imageModels.filter((model) => model.capabilities?.edit || model.architecture === 'krea2'));
	const inContextLoras = $derived(diffusionModelsStore.loraModels.filter((model) => model.lora_in_context));
	const videoLoras = $derived(diffusionModelsStore.loraModels.filter((model) => model.lora_base_arch === 'ltx2.5'));
	const planMessages = $derived(pipeline?.plan_messages ?? []);
	const workflowLabel = $derived(pipeline?.workflow_id ? `${pipeline.workflow_backend === 'semanta' ? 'Semanta' : 'Local'} workflow · ${pipeline.workflow_id}` : 'Workflow not started');

	onMount(() => {
		void restorePipeline();
		void diffusionModelsStore.fetchModels();
		void modelsStore.fetch();
		const open = (event: Event) => { const id = (event as CustomEvent<{ id: string }>).detail.id; if (id) void openPipeline(id); };
		const fresh = () => { pipeline = null; description = ''; references = []; };
		document.addEventListener('video-pipeline-open', open);
		document.addEventListener('video-pipeline-new', fresh);
		return () => { eventSource?.close(); if (pollTimer) clearInterval(pollTimer); document.removeEventListener('video-pipeline-open', open); document.removeEventListener('video-pipeline-new', fresh); };
	});

	async function run(action: () => Promise<VideoPipeline>, keepBusy = true) {
		if (keepBusy) busy = true;
		error = '';
		try {
			pipeline = await action();
			syncSettings(pipeline);
			rememberPipeline(pipeline);
			watchPipeline();
		} catch (err) {
			error = err instanceof Error ? err.message : String(err);
		} finally {
			if (keepBusy) busy = false;
		}
	}

	function watchPipeline() {
		if (!pipeline) return;
		eventSource?.close();
		eventSource = VideoPipelineService.events(pipeline.id, (event) => {
			if (pipeline && (event.type === 'workflow.completed' || event.type === 'workflow.failed')) refresh();
		});
		if (pollTimer) clearInterval(pollTimer);
		pollTimer = setInterval(refresh, 1500);
	}

	async function refresh() {
		if (!pipeline) return;
		try {
			const next = await VideoPipelineService.get(pipeline.id);
			pipeline = next;
			progress = next.progress ?? null;
			rememberPipeline(next);
			if (next.status === 'rendering') await refreshRenderProgress(next);
			if (next.status === 'checkpointing') await refreshCheckpointProgress(next);
			if (['complete', 'failed', 'cancelled'].includes(next.status)) {
				eventSource?.close();
				if (pollTimer) clearInterval(pollTimer);
			}
		} catch {
			// Keep the last snapshot; a transient status read must not clear the board.
		}
	}

	function rememberPipeline(next: VideoPipeline | null) {
		if (!next) return;
		localStorage.setItem(PIPELINE_STORAGE_KEY, next.id);
	}

	async function restorePipeline() {
		try {
			const list = await VideoPipelineService.list();
			const wanted = localStorage.getItem(PIPELINE_STORAGE_KEY);
			const chosen = list.data.find((item) => item.id === wanted) ?? list.data[0];
			if (chosen) { pipeline = chosen; progress = chosen.progress ?? null; syncSettings(chosen); watchPipeline(); await refresh(); }
		} catch { /* start empty when persistence is unavailable */ }
	}

	async function openPipeline(id: string) {
		busy = true; error = '';
		try { pipeline = await VideoPipelineService.get(id); progress = pipeline.progress ?? null; syncSettings(pipeline); rememberPipeline(pipeline); watchPipeline(); await refresh(); }
		catch (err) { error = err instanceof Error ? err.message : String(err); }
		finally { busy = false; }
	}

	// Mirror the pipeline's pinned models into the selects. Empty means "use the
	// server default", which is what a pipeline created before this existed has.
	function syncSettings(next: VideoPipeline) {
		settings = {
			chat_model: next.chat_model ?? '',
			model: next.model ?? '',
			image_lora: next.image_lora ?? '',
			video_model: next.video_model ?? '',
			video_lora: next.video_lora ?? ''
		};
	}

	// Save the whole pin set on any change. The server refuses while a render or
	// checkpoint pass is running, and reports how many stills a checkpoint-model
	// change reset, which is surfaced rather than hidden.
	async function saveSettings() {
		if (!pipeline) return;
		savingSettings = true; error = ''; settingsNotice = '';
		try {
			const result = await VideoPipelineService.settings(pipeline.id, settings);
			pipeline = result.pipeline;
			syncSettings(result.pipeline);
			settingsNotice = result.checkpoints_reset > 0
				? `Checkpoint model changed — ${result.checkpoints_reset} still${result.checkpoints_reset === 1 ? '' : 's'} reset. Regenerate checkpoints.`
				: 'Pipeline models saved.';
		} catch (err) {
			error = err instanceof Error ? err.message : String(err);
		} finally {
			savingSettings = false;
		}
	}

	async function revisePlan() {
		if (!pipeline || !revisionMessage.trim()) return;
		revising = true; error = '';
		try {
			const message = revisionMessage.trim();
			pipeline = await VideoPipelineService.revisePlan(pipeline.id, message, { model: settings.chat_model || undefined });
			syncSettings(pipeline);
			revisionMessage = '';
			rememberPipeline(pipeline);
			watchPipeline();
		} catch (err) {
			error = err instanceof Error ? err.message : String(err);
		} finally {
			revising = false;
		}
	}


	async function refreshRenderProgress(active: VideoPipeline) {
		try {
			const response = await fetch('/v1/videos/status');
			if (!response.ok) return;
			const status = await response.json();
			const total = Number(status.total_steps ?? 0);
			const current = Number(status.current_step ?? 0);
			renderProgress = { current_step: current, total_steps: total, fraction: total > 0 ? Math.min(1, current / total) : 0, phase: status.phase ?? 'rendering', eta_seconds: status.eta_seconds, generating: Boolean(status.is_generating) };
			progress = { ...(active.progress ?? { stage: 'rendering', completed: 0, total: active.shots.length }), current_step: current, total_steps: total, fraction: total > 0 ? current / total : 0, phase: status.phase ?? 'rendering' };
		} catch { /* preserve last visible progress */ }
	}

	async function refreshCheckpointProgress(active: VideoPipeline) {
		try {
			const response = await fetch('/v1/images/status');
			if (!response.ok) return;
			const status = await response.json();
			const total = Number(status.total_steps ?? 0);
			const current = Number(status.current_step ?? 0);
			checkpointProgress = { current_step: current, total_steps: total, fraction: Number(status.progress ?? (total > 0 ? current / total : 0)), phase: status.is_preparing ? 'loading model' : current > 0 ? 'denoising' : 'preparing', eta_seconds: status.eta_seconds, generating: Boolean(status.is_generating) };
			progress = { ...(active.progress ?? { stage: 'checkpointing', completed: 0, total: active.checkpoints.length }), current_step: current, total_steps: total, fraction: checkpointProgress.fraction, phase: checkpointProgress.phase };
		} catch { /* retain the last real sampler snapshot */ }
	}

	function removeReference(index: number) {
		references = references.filter((_, position) => position !== index);
	}

	function nextReferenceLabel(file: File) { return file.name.replace(/\.[^.]+$/, '') || 'Reference ' + (references.length + 1); }

	async function addReferenceFile(file: File) {
		const image_b64 = await fileToBase64(file);
		references = [...references, { label: nextReferenceLabel(file), image_b64, preview: URL.createObjectURL(file) }];
	}

	async function addReferences(files: FileList | null) {
		if (!files?.length) return;
		for (const file of Array.from(files)) await addReferenceFile(file);
	}

	async function handleReferencePaste(event: ClipboardEvent) {
		const images = Array.from(event.clipboardData?.items ?? []).filter((item) => item.type.startsWith('image/')).map((item) => item.getAsFile()).filter((file): file is File => file !== null);
		if (!images.length) return;
		event.preventDefault();
		for (const image of images) await addReferenceFile(image);
	}

	async function fileToBase64(file: File) {
		const bytes = new Uint8Array(await file.arrayBuffer());
		let binary = '';
		for (const byte of bytes) binary += String.fromCharCode(byte);
		return btoa(binary);
	}

	function createPipeline() {
		return run(() => VideoPipelineService.create({
			description,
			duration_seconds: duration,
			fps,
			chat_model: settings.chat_model || undefined,
			model: settings.model || undefined,
			image_lora: settings.image_lora || undefined,
			video_model: settings.video_model || undefined,
			video_lora: settings.video_lora || undefined,
			references: references.map(({ label, image_b64 }) => ({ label, image_b64 }))
		}));
	}

	function fallbackPlan(): VideoPipelineShot[] {
		return [{
			start_seconds: 0,
			end_seconds: duration,
			prompt: description,
			negative_prompt: 'blurry, flicker, malformed motion',
			continuity: { subject: description, lighting: 'consistent', location: 'consistent' },
			checkpoint_count: Math.max(1, Math.min(4, Math.ceil(duration / 3)))
		}];
	}

	function checkpointLabel(checkpoint: VideoPipelineCheckpoint) {
		return `${checkpoint.time_seconds.toFixed(1)}s · ${checkpoint.status === 'ready' ? 'Ready' : 'Pending'}${checkpoint.approval === 'approved' ? ' · approved' : ''}`;
	}

	function timeRange(shot: VideoPipelineShot) {
		return `${shot.start_seconds.toFixed(1)}s → ${shot.end_seconds.toFixed(1)}s`;
	}
</script>

<div class="mx-auto h-full max-w-7xl space-y-8 overflow-y-auto p-6 pb-8" data-testid="video-pipeline-workbench">
	<header class="space-y-2">
		<h1 class="text-3xl font-semibold">Video Pipeline</h1>
		<p class="text-sm text-muted-foreground">Plan the story, review stills, then render a continuous sequence with persistent subject references.</p>

	</header>

	<div class="min-h-0">
		<main class="min-w-0 space-y-6">

	{#if error}
		<div class="rounded-md border border-destructive bg-destructive/10 p-3 text-sm text-destructive" role="alert">{error}</div>
	{/if}


	<ol class="grid gap-3 md:grid-cols-4" data-testid="pipeline-stages">
		{#each ['Describe', 'Storyboard', 'Checkpoints', 'Render'] as stage, index}
			<li class="rounded-md border p-3 {index <= activeStage ? 'border-primary bg-primary/5' : 'text-muted-foreground'}">
				<div class="text-xs text-muted-foreground">Step {index + 1}</div>
				<div class="font-medium">{stage}</div>
			</li>
		{/each}
	</ol>

	<section class="grid gap-6 lg:grid-cols-[1.4fr_1fr]" data-testid="pipeline-brief">
		<div class="space-y-4 rounded-lg border p-5">
			<div class="space-y-2">
				<Label for="pipeline-description">Describe the complete video</Label>
				<Textarea id="pipeline-description" bind:value={description} onpaste={handleReferencePaste} class="min-h-40" placeholder="Describe the video from beginning to end… Paste reference images here to attach them." />
			</div>
			<div class="flex flex-wrap items-end gap-4">
				<div class="space-y-1"><Label for="pipeline-duration">Duration (s)</Label><Input id="pipeline-duration" type="number" min="1" max="120" bind:value={duration} class="w-24" /></div>
				<div class="space-y-1"><Label for="pipeline-fps">FPS</Label><Input id="pipeline-fps" type="number" min="12" max="60" bind:value={fps} class="w-24" /></div>
				<div class="flex-1 space-y-1">
					<Label for="pipeline-references">Reference images (optional)</Label>
					<input bind:this={referenceInput} id="pipeline-references" type="file" accept="image/*" multiple class="hidden" onchange={(event) => addReferences(event.currentTarget.files)} />
					<div class="flex items-center gap-2">
						<Button type="button" variant="outline" onclick={() => referenceInput?.click()}>Add images</Button>
						<span class="text-xs text-muted-foreground">Paste an image directly into the description box.</span>
					</div>
				</div>
				<Button onclick={createPipeline} disabled={busy || !description.trim()}>Create pipeline</Button>
			</div>
		</div>

		<div class="space-y-3 rounded-lg border p-5">
			<h2 class="font-medium">References</h2>
			<p class="text-sm text-muted-foreground">Attach labeled subjects once. Every checkpoint and segment will see them.</p>
			{#if references.length}
				<ul class="grid grid-cols-2 gap-3">
					{#each references as reference, index (reference.preview)}
						<li class="overflow-hidden rounded-md border">
							<img src={reference.preview} alt={reference.label} class="aspect-square w-full object-cover" />
							<div class="space-y-2 p-2">
								<Input aria-label="Reference label" bind:value={reference.label} class="h-8 text-xs" />
								<div class="flex justify-end">
									<Button variant="ghost" class="h-7 px-2 text-xs" onclick={() => removeReference(index)}>Remove</Button>
								</div>
							</div>
						</li>
					{/each}
				</ul>
			{:else if pipeline?.references?.length}
				<p class="text-xs text-muted-foreground">Saved with this pipeline</p>
				<ul class="grid grid-cols-2 gap-3">
					{#each pipeline.references as reference (reference.id)}
						<li class="overflow-hidden rounded-md border">
							<div class="aspect-square w-full">
								{#if reference.thumbnail_url}
									<LazyThumbnail src={reference.thumbnail_url} alt={reference.label} class="h-full w-full object-cover" />
								{:else}
									<img src={reference.url} alt={reference.label} loading="lazy" decoding="async" class="h-full w-full object-cover" />
								{/if}
							</div>
							<div class="truncate p-2 text-xs">{reference.label}</div>
						</li>
					{/each}
				</ul>
			{:else}
				<p class="text-sm text-muted-foreground">No references attached.</p>
			{/if}
		</div>
	</section>

	{#if pipeline}
		{#if pipeline.progress}
			<div class="space-y-2 rounded-md border p-3 text-sm" data-testid="pipeline-progress" aria-live="polite">
				<div class="flex justify-between gap-3"><span class="font-medium">{pipeline.progress.stage}</span><span>Shot {pipeline.progress.completed}/{pipeline.progress.total}</span></div>
				<div class="flex flex-wrap items-center justify-between gap-2 text-xs text-muted-foreground"><span>{workflowLabel}</span><span>Durable staged workflow</span></div>
				{#if pipeline.status === 'checkpointing' && checkpointProgress}
					<div class="h-2 overflow-hidden rounded bg-muted"><div class="h-full bg-primary transition-all" style:width={Math.round(checkpointProgress.fraction * 100) + '%'}></div></div>
					<div class="text-xs text-muted-foreground">Checkpoint {pipeline.progress.completed + 1}/{pipeline.progress.total} · {checkpointProgress.phase}{checkpointProgress.total_steps ? ': step ' + checkpointProgress.current_step + '/' + checkpointProgress.total_steps : ''}{#if checkpointProgress.eta_seconds && checkpointProgress.generating} · about {Math.ceil(checkpointProgress.eta_seconds)}s remaining{/if}</div>
				{:else if pipeline.status === 'rendering' && renderProgress}
					<div class="h-2 overflow-hidden rounded bg-muted"><div class="h-full bg-primary transition-all" style:width={Math.round(renderProgress.fraction * 100) + '%'}></div></div>
					<div class="text-xs text-muted-foreground">{renderProgress.generating ? renderProgress.phase + ': step ' + renderProgress.current_step + '/' + renderProgress.total_steps : 'Preparing the next shot…'}{#if renderProgress.eta_seconds && renderProgress.generating} · about {Math.ceil(renderProgress.eta_seconds)}s remaining{/if}</div>
				{:else if pipeline.status === 'rendering'}
					<div class="text-xs text-muted-foreground">Preparing render…</div>
				{/if}
			</div>
		{/if}

		<section class="space-y-4 rounded-lg border p-5" data-testid="pipeline-storyboard">
			<header class="flex flex-wrap items-center justify-between gap-3">
				<div>
					<h2 class="font-medium">Storyboard</h2>
					<p class="text-sm text-muted-foreground">Shots are rendered as continuous clips; checkpoints guide motion inside each shot.</p>
				</div>
				<div class="flex flex-wrap gap-2">
					<Button variant="outline" onclick={() => run(() => VideoPipelineService.generatePlan(pipeline!.id))} disabled={busy || !pipeline.shots.length && pipeline.status === 'checkpointing'}>Plan with chat model</Button>
					<Button variant="outline" onclick={() => run(() => VideoPipelineService.plan(pipeline!.id, fallbackPlan()))} disabled={busy}>Use one-shot plan</Button>
					<Button onclick={() => run(() => VideoPipelineService.generateCheckpoints(pipeline!.id))} disabled={busy || !pipeline.shots.length}>Generate checkpoints</Button>
				</div>
			</header>

			<div class="space-y-3 rounded-md border bg-muted/20 p-3" data-testid="plan-chat">
				<div class="flex items-center justify-between gap-2"><div><h3 class="text-sm font-medium">Revise this plan with the chat model</h3><p class="text-xs text-muted-foreground">Describe a change in plain language. The model returns a full validated storyboard and resets checkpoints so you can review the affected stills.</p></div><span class="text-xs text-muted-foreground">{planMessages.length} messages saved</span></div>
				{#if planMessages.length}<div class="max-h-40 space-y-2 overflow-y-auto rounded border bg-background p-2">{#each planMessages as message}<div class="text-xs {message.role === 'assistant' ? 'text-muted-foreground' : ''}"><strong>{message.role === 'assistant' ? 'Planner' : 'You'}:</strong> {message.content}</div>{/each}</div>{/if}
				<div class="flex gap-2"><Textarea bind:value={revisionMessage} class="min-h-16 flex-1" placeholder="Make shot 2 a close-up; keep Yoruichi's face, hair, outfit, and lightning consistent…" disabled={revising || busy} /><Button onclick={revisePlan} disabled={revising || busy || !revisionMessage.trim()}>{revising ? 'Revising…' : 'Revise plan'}</Button></div>
			</div>

			{#if pipeline.shots.length === 0}
				<p class="text-sm text-muted-foreground">No shots yet. Generate a plan first.</p>
			{:else}
				<div class="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
					{#each shotsWithCheckpoints as { shot, index, checkpoints }}
						<article class="space-y-3 rounded-md border p-4" class:ring-2={selectedShot === index} class:ring-primary={selectedShot === index}>
							<button class="w-full text-left" onclick={() => (selectedShot = index)}>
								<div class="flex justify-between text-sm font-medium">
									<span>Shot {index + 1}</span>
									<span>{timeRange(shot)}</span>
								</div>
								<p class="mt-2 line-clamp-3 text-sm text-muted-foreground">{shot.prompt}</p>
								<div class="mt-2 text-xs text-muted-foreground">{checkpoints.length} checkpoint{checkpoints.length === 1 ? '' : 's'}</div>
							</button>
						</article>
					{/each}
				</div>
			{/if}
		</section>

		<section class="space-y-4 rounded-lg border p-5" data-testid="pipeline-checkpoints">
			<header class="flex flex-wrap items-center justify-between gap-3">
				<div>
					<h2 class="font-medium">Checkpoints</h2>
					<p class="text-sm text-muted-foreground">{readyCount}/{pipeline.checkpoints.length} ready · {approvedCount}/{pipeline.checkpoints.length} approved</p>
				</div>
				<div class="flex flex-wrap gap-2">
					<Button variant="outline" onclick={() => run(() => VideoPipelineService.generateCheckpoints(pipeline!.id))} disabled={busy || pipeline.checkpoints.length === 0}>Regenerate all</Button>
					<Button variant="destructive" onclick={() => run(() => VideoPipelineService.deleteAllCheckpoints(pipeline!.id))} disabled={busy || pipeline.checkpoints.length === 0}>Clear all images</Button>
					<Button onclick={() => { if (pipeline && nextApprovalCheckpoint) run(() => VideoPipelineService.approve(pipeline!.id, nextApprovalCheckpoint.id), true); }} disabled={busy || !nextApprovalCheckpoint}>Approve next</Button>
				</div>
			</header>
			{#if pipeline.checkpoints.length === 0}
				<p class="text-sm text-muted-foreground">Generate checkpoints after planning.</p>
			{:else}
				<div class="grid gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
					{#each pipeline.checkpoints as checkpoint (checkpoint.id)}
						<article class="overflow-hidden rounded-md border">
							{#if checkpoint.artifact_url}
								<!-- A small cached preview; the full still opens in a new tab. -->
								<a href={checkpoint.artifact_url} target="_blank" rel="noopener" class="block aspect-video w-full" title="Open full-size image">
									{#if checkpoint.thumbnail_url}
										<LazyThumbnail src={checkpoint.thumbnail_url} alt={'Checkpoint at ' + checkpoint.time_seconds + ' seconds'} class="h-full w-full object-cover" testId="pipeline-checkpoint-thumb" />
									{:else}
										<img src={checkpoint.artifact_url} alt={'Checkpoint at ' + checkpoint.time_seconds + ' seconds'} class="h-full w-full object-cover" loading="lazy" decoding="async" />
									{/if}
								</a>
							{:else}
								<div class="flex aspect-video flex-col items-center justify-center gap-2 bg-muted px-4 text-xs text-muted-foreground">
									{#if pipeline.status === 'checkpointing' && pipeline.progress?.active_checkpoint_id === checkpoint.id}
										<span>{checkpointProgress?.phase ?? 'Preparing checkpoint…'}</span>
										<div class="h-2 w-full overflow-hidden rounded bg-background"><div class="h-full bg-primary transition-all" style:width={Math.round((checkpointProgress?.fraction ?? 0) * 100) + '%'}></div></div>
										<span>{checkpointProgress?.total_steps ? 'Step ' + checkpointProgress.current_step + '/' + checkpointProgress.total_steps : 'Loading model…'}</span>
									{:else}
										<span>{checkpoint.status === 'generating' ? 'Queued for generation…' : 'Pending'}</span>
									{/if}
								</div>
							{/if}
							<div class="space-y-2 p-3">
								<div class="text-xs text-muted-foreground">{checkpointLabel(checkpoint)}</div>
								<p class="line-clamp-3 text-sm">{checkpoint.prompt}</p>
								<Button variant={checkpoint.approval === 'approved' ? 'secondary' : 'outline'} class="w-full" disabled={busy || checkpoint.approval === 'approved'} onclick={() => run(() => VideoPipelineService.approve(pipeline!.id, checkpoint.id))}>
									{checkpoint.approval === 'approved' ? 'Approved' : 'Approve'}
								</Button>
								<div class="grid grid-cols-2 gap-2">
									<Button variant="outline" size="sm" disabled={busy} onclick={() => run(() => VideoPipelineService.regenerateCheckpoint(pipeline!.id, checkpoint.id))}>Regenerate</Button>
									<Button variant="destructive" size="sm" disabled={busy} onclick={() => run(() => VideoPipelineService.deleteCheckpoint(pipeline!.id, checkpoint.id))}>Clear image</Button>
								</div>
							</div>
						</article>
					{/each}
				</div>
			{/if}
		</section>

		<section class="space-y-4 rounded-lg border p-5" data-testid="pipeline-render">
			<div class="flex flex-wrap items-center justify-between gap-3">
				<div>
					<h2 class="font-medium">Render</h2>
					<p class="text-sm text-muted-foreground">One clip per shot, stitched in timeline order.</p>
				</div>
				<div class="flex gap-2">
					<Button variant="outline" onclick={() => run(() => VideoPipelineService.render(pipeline!.id))} disabled={renderDisabled} aria-busy={timelineRendering} aria-label={timelineRendering ? 'Rendering timeline in progress' : 'Render timeline'}>
						{#if timelineRendering}
							<span class="inline-flex items-center gap-2"><span class="h-3 w-3 animate-spin rounded-full border-2 border-current border-r-transparent" aria-hidden="true"></span>Rendering timeline…</span>
						{:else}
							Render timeline
						{/if}
					</Button>
					<Button variant="outline" onclick={() => run(() => VideoPipelineService.cancel(pipeline!.id))} disabled={busy || pipeline.status !== 'rendering'}>Cancel</Button>
				</div>
			</div>

			{#if pipeline.full_video?.url}
				<!-- svelte-ignore a11y_media_has_caption -->
				<!-- preload="none": the film (tens of MB) is fetched only when played; the poster is its cached thumbnail. -->
				<video controls preload="none" poster={pipeline.full_video.thumbnail_url} src={pipeline.full_video.url} class="aspect-video w-full rounded-md bg-black" data-testid="pipeline-full-video"></video>
			{/if}

			{#if pipeline.segments.length}
				<div class="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
					{#each pipeline.segments as segment (segment.id)}
						<article class="overflow-hidden rounded-md border">
							{#if segment.artifact_url}
								<LazyVideo src={segment.artifact_url} thumbnail={segment.thumbnail_url} label={'Play segment ' + (segment.start_seconds?.toFixed(1) ?? '')} testId="pipeline-segment-video" />
							{:else}
								<div class="flex aspect-video items-center justify-center bg-muted text-sm text-muted-foreground">Rendering…</div>
							{/if}
							<div class="space-y-1 p-3 text-sm text-muted-foreground"><div>Segment {segment.start_seconds?.toFixed(1) ?? '??'}s → {segment.end_seconds?.toFixed(1) ?? '??'}s</div>{#if segment.reference_labels?.length}<div class="text-xs">Identity references used: {segment.reference_labels.join(', ')}</div>{:else if segment.reference_count}<div class="text-xs">{segment.reference_count} scene reference image{segment.reference_count === 1 ? '' : 's'} used</div>{/if}</div>
						</article>
					{/each}
				</div>
			{/if}
		</section>
	{/if}
		</main>
	</div>
</div>
