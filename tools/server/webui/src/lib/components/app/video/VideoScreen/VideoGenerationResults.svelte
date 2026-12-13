<script lang="ts">
	import { Download, Film, Sparkles, Volume2, ChevronDown, ChevronUp, Image } from '@lucide/svelte';
	import Button from '$lib/components/ui/button/button.svelte';
	import GenerationEta from '$lib/components/app/generation/GenerationEta.svelte';
	import type { VideoGeneration } from '$lib/stores/video-generation.svelte';
	import type { VideoGenerationStatus } from '$lib/types';

	// `isGenerating` is separate from `progress` ON PURPOSE (P2-2). `progress` is
	// the polled /v1/videos/status and is null until the first poll returns, so
	// gating the empty state on it alone left "Create your first video" on screen
	// for up to a second AFTER the user clicked Generate -- the same defect the
	// image surface had for the whole render, just shorter. The store knows the
	// instant the request goes out.
	let {
		generations,
		progress,
		isGenerating = false,
		suppressEmptyState = false
	}: {
		generations: VideoGeneration[];
		progress: VideoGenerationStatus | null;
		isGenerating?: boolean;
		/** See ImageGenerationResults — failed and adopted renders (review 10). */
		suppressEmptyState?: boolean;
	} = $props();

	// ── Progress (P1-5) ──────────────────────────────────────────────────────
	//
	// `/v1/videos/status` has always returned current_frame, total_frames,
	// current_step, total_steps and progress, and the store has always polled it
	// once a second -- but the endpoint took the render mutex, so for the whole
	// duration of a render it returned nothing at all and the bar sat at
	// "0% Step 0/0". Phase 1 made it answer in single-digit milliseconds
	// mid-render; this is the rendering half.
	//
	// PREFER THE SERVER'S OWN `progress`. It is computed from the same counters
	// against the same total, so recomputing it here could only ever disagree
	// with the docked bar. The local arithmetic is the fallback for a server that
	// does not send it.
	//
	let totalProgress = $derived.by(() => {
		if (!progress) return 0;
		if (typeof progress.progress === 'number') return Math.min(1, Math.max(0, progress.progress));
		return progress.total_steps > 0
			? Math.min(1, Math.max(0, progress.current_step / progress.total_steps))
			: 0;
	});
	let phaseLabel = $derived(
		progress?.phase === 'finishing'
			? 'Decoding and encoding video'
			: progress?.phase === 'denoising'
				? 'Denoising video'
				: 'Preparing video'
	);

	// Whether the server has told us anything yet. Before the first poll returns
	// there is genuinely nothing to report, and saying "Step 0/0" is a claim
	// rather than an absence.
	let hasCounters = $derived(!!progress && progress.total_steps > 0);

	let expanded = $state<Record<string, boolean>>({});

	function downloadVideo(base64: string, prompt: string) {
		const link = document.createElement('a');
		link.href = `data:video/mp4;base64,${base64}`;
		link.download = `${prompt.slice(0, 30).replace(/[^a-zA-Z0-9]/g, '_') || 'video'}.mp4`;
		link.click();
	}

	function downloadAudio(base64: string, prompt: string) {
		const link = document.createElement('a');
		link.href = `data:audio/wav;base64,${base64}`;
		link.download = `${prompt.slice(0, 30).replace(/[^a-zA-Z0-9]/g, '_') || 'video'}.wav`;
		link.click();
	}

	function createBlobUrl(base64: string, mime: string): string {
		const binary = atob(base64);
		const bytes = new Uint8Array(binary.length);
		for (let i = 0; i < binary.length; i++) {
			bytes[i] = binary.charCodeAt(i);
		}
		return URL.createObjectURL(new Blob([bytes], { type: mime }));
	}

	// ── The prompt enhancer, described honestly (P1-3) ────────────────────────
	//
	// A resident Gemma-4 rewrites a short prompt to ~190 words before the text
	// encoder sees it, and the user was told nothing. Each status gets its own
	// sentence, because they are not interchangeable: `clamped` means the caption
	// was trimmed INTO the word band, `over_band` means it is ABOVE the ceiling
	// and was accepted anyway, and `resampled` means a retry produced it -- a
	// client that renders all three as "enhanced" is exactly the silent fallback
	// the server went to the trouble of distinguishing.
	function enhancerLabel(status: string | undefined): { text: string; degraded: boolean } | null {
		switch (status) {
			case undefined:
			case 'disabled':
				return null;
			case 'unavailable':
				return {
					text: 'Prompt enhancement was requested but no enhancer is configured on this server — your prompt was used verbatim.',
					degraded: true
				};
			case 'ok':
				return { text: 'Prompt expanded by the enhancer before generating.', degraded: false };
			case 'ok_text_only':
				return {
					text: 'Prompt expanded by the enhancer — but the enhancer did NOT see your image. The caption was written blind, from your text alone.',
					degraded: true
				};
			case 'clamped':
				return {
					text: 'Prompt expanded, then trimmed at a sentence boundary to fit the model’s word band.',
					degraded: false
				};
			case 'over_band':
				return {
					text: 'Prompt expanded but is ABOVE the model’s word ceiling — no attempt landed in band and no sentence boundary allowed a trim. Quality may suffer.',
					degraded: true
				};
			case 'resampled':
				return {
					text: 'The first enhancement attempt was rejected; this caption came from a retry. A degraded result.',
					degraded: true
				};
			case 'too_short':
				return {
					text: 'The enhancer returned a caption too short to use — your prompt was used verbatim.',
					degraded: true
				};
			case 'failed':
				return {
					text: 'Prompt enhancement failed — your prompt was used verbatim.',
					degraded: true
				};
			default:
				return { text: `Prompt enhancer reported: ${status}.`, degraded: true };
		}
	}
</script>

<!-- Progress indicator -->
{#if progress?.is_generating || isGenerating}
	<div class="overflow-hidden rounded-xl border bg-card shadow-sm" data-testid="video-progress">
		<div class="p-4">
			<div class="mb-2 flex items-center justify-between text-sm">
				<span class="font-medium">
					{#if hasCounters && progress?.frame_progress_available === true && progress.total_frames > 0}
						<!--
							The moving frame counter AC 5 asks for. Sourced from
							/v1/videos/status, which answers mid-render now.
						-->
						<span data-testid="video-frame-counter" class="tabular-nums">
							Frame {Math.max(1, progress?.current_frame ?? 1)} / {progress?.total_frames ?? 0}
						</span>
					{:else}
						<span data-testid="video-phase">{phaseLabel}</span>
					{/if}
				</span>
				<span class="text-muted-foreground tabular-nums">
					{#if hasCounters}
						<span data-testid="video-step-counter">
							Step {progress?.current_step ?? 0} / {progress?.total_steps ?? 0}
						</span>
						&middot;
						<span data-testid="video-progress-percent">{Math.round(totalProgress * 100)}%</span>
					{:else}
						<!--
							NOT "0% Step 0/0". Before the first poll comes back the
							server has said nothing, and a zeroed counter reads as a
							measurement rather than as its absence. This is the state a
							whole 15-minute render used to sit in.
						-->
						waiting for the first progress report…
					{/if}
				</span>
			</div>
			<div class="h-2.5 overflow-hidden rounded-full bg-muted">
				<div
					class="h-full rounded-full bg-primary transition-all duration-300 ease-out"
					class:animate-pulse={!hasCounters}
					style="width: {Math.max(hasCounters ? 0 : 8, totalProgress * 100)}%"
				></div>
			</div>
			<!--
				P2-1. This is the surface both reviewers were looking at when they
				filed it: a Wan render here takes minutes and the bar was the only
				thing moving. The elapsed clock in particular runs off a local
				heartbeat, so it advances even across a stretch where the server
				reports no new step -- which is exactly the stretch that used to be
				indistinguishable from a hang.
			-->
			<div class="mt-2">
				<GenerationEta />
			</div>
		</div>
	</div>
{/if}

{#if generations.length > 0}
	<div class="space-y-8">
		{#each generations as generation (generation.id)}
			{@const enhancer = enhancerLabel(generation.prompt_enhancer_status)}
			{@const revisedDiffers =
				!!generation.revised_prompt &&
				generation.revised_prompt.trim() !== generation.prompt.trim()}
			<div class="space-y-3">
				<!-- Generation header -->
				<div class="flex items-start justify-between gap-4">
					<div class="min-w-0">
						<p class="text-sm font-medium">{generation.prompt}</p>
						<p class="mt-0.5 text-xs text-muted-foreground">
							<!--
								`size` IS WHAT CAME BACK (P1-4). It used to be
								`params.size ?? '512x512'` -- the request's own value, on a
								path where the server discards it -- so a card could assert
								512x512 over a clip that was 832x480. Null renders as
								"unknown size", which is honest; a number here is measured.
							-->
							<span data-testid="result-size">{generation.size ?? 'unknown size'}</span>
							&middot; {generation.frames ?? '?'}f @ {generation.fps ?? '?'}fps &middot; {generation.steps}
							steps &middot; CFG {generation.cfg_scale}
							{#if generation.image_conditioned}
								&middot; <span class="inline-flex items-center gap-1"
									><Image class="h-3 w-3" />from image</span
								>
							{/if}
						</p>
						{#if generation.requestedSize && generation.requestedSize !== generation.size}
							<p
								data-testid="size-mismatch-note"
								class="mt-1 text-xs text-amber-600 dark:text-amber-500"
							>
								{generation.sizeNote ??
									`You asked for ${generation.requestedSize}; this model renders at a fixed resolution, so the clip above is ${generation.size ?? 'a different size'}.`}
							</p>
						{/if}
					</div>
					<div class="flex shrink-0 gap-2">
						{#if generation.audio}
							<Button
								variant="outline"
								size="sm"
								aria-label="Download the soundtrack as WAV"
								onclick={() => downloadAudio(generation.audio!, generation.prompt)}
							>
								<Volume2 class="mr-2 h-4 w-4" />
								WAV
							</Button>
						{/if}
						{#if generation.videoData}
							<Button
								variant="secondary"
								size="sm"
								aria-label="Download this video as MP4"
								onclick={() => downloadVideo(generation.videoData!, generation.prompt)}
							>
								<Download class="mr-2 h-4 w-4" />
								Download
							</Button>
						{/if}
					</div>
				</div>

				<!-- ── What was actually generated from (P1-3) ──────────────── -->
				{#if enhancer || revisedDiffers}
					<div class="rounded-lg border bg-muted/20 p-3" data-testid="enhancer-panel">
						<div class="flex items-start gap-2">
							<Sparkles
								class="mt-0.5 h-3.5 w-3.5 shrink-0 {enhancer?.degraded
									? 'text-amber-600 dark:text-amber-500'
									: 'text-primary'}"
							/>
							<div class="min-w-0 flex-1">
								{#if enhancer}
									<p
										data-testid="enhancer-status"
										data-status={generation.prompt_enhancer_status}
										data-degraded={enhancer.degraded}
										class="text-xs {enhancer.degraded
											? 'text-amber-600 dark:text-amber-500'
											: 'text-muted-foreground'}"
									>
										{enhancer.text}
										{#if generation.prompt_enhanced && generation.revised_prompt}
											({generation.revised_prompt.trim().split(/\s+/).length} words)
										{/if}
									</p>
								{/if}
								{#if revisedDiffers}
									<Button
										variant="ghost"
										size="sm"
										class="mt-1 h-6 gap-1 px-1 text-xs"
										aria-expanded={!!expanded[generation.id]}
										data-testid="revised-prompt-toggle"
										onclick={() =>
											(expanded = { ...expanded, [generation.id]: !expanded[generation.id] })}
									>
										{expanded[generation.id] ? 'Hide' : 'Show'} what was generated from
										{#if expanded[generation.id]}
											<ChevronUp class="h-3 w-3" />
										{:else}
											<ChevronDown class="h-3 w-3" />
										{/if}
									</Button>
									{#if expanded[generation.id]}
										<p
											data-testid="revised-prompt"
											class="mt-1 rounded border bg-background/60 p-2 text-xs whitespace-pre-wrap text-foreground"
										>
											{generation.revised_prompt}
										</p>
									{/if}
								{/if}
							</div>
						</div>
					</div>
				{/if}

				<!-- Video player -->
				{#if generation.videoData}
					<div class="overflow-hidden rounded-xl border bg-black/5 shadow-sm dark:bg-white/5">
						<!-- svelte-ignore a11y_media_has_caption -->
						<video
							src={createBlobUrl(generation.videoData, 'video/mp4')}
							controls
							loop
							class="mx-auto max-h-[70vh] w-auto"
						>
							<track kind="captions" />
						</video>
					</div>
				{/if}

				<!-- ── Audio (P1-13) ────────────────────────────────────────────
					Reflects what the ARTIFACT contains, not what the architecture is
					assumed to produce. `audio` is absent entirely when there is no
					soundtrack, so presence is the test; `audio_in_container` says
					whether the mp4 above already carries it or whether this is the
					only way to hear it.
				-->
				{#if generation.audio}
					<div class="rounded-lg border bg-muted/20 p-3" data-testid="audio-panel">
						<p class="mb-2 flex items-center gap-1.5 text-xs font-medium text-muted-foreground">
							<Volume2 class="h-3.5 w-3.5" />
							Soundtrack
							{#if generation.audio_in_container}
								<span class="font-normal">— also muxed into the MP4 above.</span>
							{:else}
								<span class="font-normal text-amber-600 dark:text-amber-500">
									— NOT in the MP4; play or download it separately.
								</span>
							{/if}
						</p>
						<audio
							controls
							class="w-full"
							aria-label="Generated soundtrack"
							src={createBlobUrl(generation.audio, 'audio/wav')}
						></audio>
					</div>
				{/if}

				<!-- Frame strip -->
				{#if generation.frameData && generation.frameData.length > 0}
					<div class="space-y-2">
						<p class="text-xs font-medium text-muted-foreground">
							Frames ({generation.frameData.length})
						</p>
						<div class="flex gap-2 overflow-x-auto rounded-lg border bg-muted/20 p-2 pb-3">
							{#each generation.frameData as frame, i}
								<img
									src="data:image/png;base64,{frame}"
									alt="Frame {i + 1}"
									class="h-24 w-auto flex-shrink-0 rounded-lg border object-contain shadow-sm transition-transform hover:scale-105"
								/>
							{/each}
						</div>
					</div>
				{/if}
			</div>
		{/each}
	</div>
{:else if !progress?.is_generating && !isGenerating && !suppressEmptyState}
	<!-- Empty state -- ONLY when nothing is rendering. See P2-2 above. -->
	<div
		class="flex flex-col items-center justify-center rounded-xl border border-dashed bg-muted/20 py-20"
		data-testid="video-empty-state"
	>
		<div class="mx-auto mb-6 flex h-20 w-20 items-center justify-center rounded-2xl bg-primary/10">
			<Film class="h-10 w-10 text-primary" />
		</div>
		<h3 class="mb-2 text-lg font-semibold">Create your first video</h3>
		<p class="mb-6 max-w-md text-center text-sm text-muted-foreground">
			Enter a prompt above and click Generate — Ctrl+Enter is a shortcut. To animate a picture,
			attach one with “Animate an image”, or just paste it: it becomes the clip's first frame and
			your prompt describes the motion.
		</p>
	</div>
{/if}
